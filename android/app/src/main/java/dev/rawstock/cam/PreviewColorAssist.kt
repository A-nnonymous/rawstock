package dev.rawstock.cam

import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.TonemapCurve
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

internal data class HighlightMeasurement(
    val epoch: Long,
    val sessionGen: Int,
    val settingsRev: Long,
    val p990: Int,
    val p995: Int,
    val p998: Int,
    val clipFrac: Float,
    val specularBypass: Boolean,
    val sampledMs: Long
)

/**
 * Off-GL-thread bounded single-slot CPU meter worker & CAM-04 timestamp-matched VF selector.
 *
 * Architectural contracts:
 * - Never executes histogram, WB, or ETTR loops on the GL thread: copies the borrowed 64x48 RGBA
 *   buffer first, coalesces to latest-sample-only on `rawstock-meter-cpu`, and posts compact results
 *   tagged with `(epoch, settingsRev)` back to `rawstock-cam2`.
 * - Coordinates CAM-04 sensor-timestamp VF snapshot matching (`<= 33 ms`) against the paired RAW
 *   reference frame's `SENSOR_TIMESTAMP`.
 */
internal class PreviewColorAssist(
    private val camHandler: Handler,
    private val currentEpochProvider: () -> Long,
    private val currentSessionGenProvider: () -> Int,
    private val currentSettingsRevProvider: () -> Long,
    private val onPreviewWbChanged: (wbR: Float, wbG: Float, wbB: Float) -> Unit,
    private val onHighlightMeasurement: (HighlightMeasurement) -> Unit
) {
    private val workerLock = Any()
    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null
    @Volatile private var workerShutdown = false

    private fun ensureWorkerHandler(): Handler? {
        if (workerShutdown) return null
        workerHandler?.let { return it }
        synchronized(workerLock) {
            if (workerShutdown) return null
            workerHandler?.let { return it }
            val ht = HandlerThread("rawstock-meter-cpu").apply { start() }
            val h = Handler(ht.looper).apply {
                post {
                    try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
                    try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
                }
            }
            workerThread = ht
            workerHandler = h
            return h
        }
    }

    private val ettrAnalyzer = EttrAnalyzer()

    private val pendingLock = Any()
    private val copySlots = Array(2) { ByteArray(64 * 48 * 4) }
    private var writeSlotIdx = 0
    private var pendingJob: MeterJob? = null
    private val workerScheduled = AtomicBoolean(false)

    private data class MeterJob(
        val rgba: ByteArray,
        val w: Int,
        val h: Int,
        val acquiredElapsedMs: Long,
        val epoch: Long,
        val sessionGen: Int,
        val settingsRev: Long,
        val ettrGen: Long,
        val awbModeHint: String,
        val manualWbKelvin: Int,
        val manualExposure: Boolean,
        val meteringMode: MeteringMode,
        val aeAfLocked: Boolean,
        val autoEttrEnabled: Boolean,
        val hwHdrOn: Boolean,
        val inputConvertedFromSrgb: Boolean,
        val tonemapCurve: TonemapCurve?,
        val colorGains: RggbChannelVector?,
        val settled350: Boolean,
        val settled400: Boolean
    )

    private val previewAdjustLock = Any()
    private var prevWbR = 1.0f
    private var prevWbG = 1.0f
    private var prevWbB = 1.0f
    private var lastWbPreviewMs = 0L
    @Volatile private var previewAdjEpoch = 0L
    private val highlightHist = IntArray(256)
    private val prevOetfToLin = FloatArray(256) { i ->
        ColorimetryGenerated.srgbOetfToLinear(i / 255.0f)
    }

    @Volatile private var captureVfEnqueuer: (() -> Unit)? = null
    @Volatile private var bestVfSelector: ((refRawSensorTsNs: Long, maxDeltaNs: Long) -> GlZeroCopyPreview.VfToneSnapshot?)? = null

    fun setVfRingHooks(
        enqueuer: (() -> Unit)?,
        selector: ((refRawSensorTsNs: Long, maxDeltaNs: Long) -> GlZeroCopyPreview.VfToneSnapshot?)?
    ) {
        captureVfEnqueuer = enqueuer
        bestVfSelector = selector
    }

    /** CAM-04: Enqueues one narrowly-scoped GL meter-FBO snapshot on `onCaptureStarted` (works during `vkYieldActive`). */
    fun onCaptureStarted() {
        try { captureVfEnqueuer?.invoke() } catch (_: Throwable) {}
    }

    /**
     * CAM-04: Picks the closest sensor-timestamped VF snapshot strictly within the
     * unified `<= 250 ms` freshness window matching Rust `has_vf_quantiles()` (so a stale `-300 ms`
     * pre-shutter sample can never outrank a fresh `+10 ms` sample and then be rejected by Rust!).
     */
    fun matchVfSnapshotForRefFrame(
        refRawSensorTsNs: Long,
        maxDeltaNs: Long = 250_000_000L
    ): GlZeroCopyPreview.VfToneSnapshot? {
        return try {
            bestVfSelector?.invoke(refRawSensorTsNs.coerceAtLeast(0L), maxDeltaNs)
        } catch (_: Throwable) {
            null
        }
    }

    fun getLastEttrReading(): EttrReading? = ettrAnalyzer.latest()

    /** Fresh timestamped ETTR reading (`<= maxAgeMs`, default 1500 ms), returning null if stale. */
    fun getFreshEttrReading(nowMs: Long = SystemClock.elapsedRealtime(), maxAgeMs: Long = 1500L): EttrReading? {
        val snap = ettrAnalyzer.latestTimestamped() ?: return null
        val age = nowMs - snap.timestampMs
        return if (snap.timestampMs > 0L && age in 0L..maxAgeMs) snap.reading else null
    }

    /** Unified timestamped pre-shutter ETTR snapshot (`p10Vf`, `p50Vf`, `p95Vf`, `clipFrac`, `timestampMs`). */
    fun getLastEttrReadingTimestamped(): TimestampedEttrReading? = ettrAnalyzer.latestTimestamped()

    /**
     * Returns true ONLY when a fresh, valid ETTR clipping measurement (`<= maxAgeMs`) confirms
     * near-zero clipping (`clipFrac < 0.002f` and not specular-bypassed). Missing ETTR data is
     * strictly NOT zero clipping (strict state invariant).
     */
    fun isFreshZeroClipVerified(nowMs: Long = SystemClock.elapsedRealtime(), maxAgeMs: Long = 1500L): Boolean {
        val snap = ettrAnalyzer.latestTimestamped() ?: return false
        val ts = snap.timestampMs
        if (ts <= 0L || nowMs - ts > maxAgeMs || nowMs < ts) return false
        val r = snap.reading
        return !r.specularBypass && r.clipFrac < 0.002f && r.anchorLin < 0.85f
    }

    fun resetEttr() {
        ettrAnalyzer.reset()
    }

    fun resetPreviewWbScale() {
        val resetEpoch: Long
        val changed = synchronized(previewAdjustLock) {
            previewAdjEpoch++
            resetEpoch = previewAdjEpoch
            lastWbPreviewMs = 0L
            if (prevWbR != 1.0f || prevWbG != 1.0f || prevWbB != 1.0f) {
                prevWbR = 1.0f; prevWbG = 1.0f; prevWbB = 1.0f
                true
            } else {
                false
            }
        }
        // Serialize ALL WB publication onto `camHandler` strictly outside `previewAdjustLock` to
        // guarantee zero AB/BA lock inversion with `previewEvLock` AND zero stale-publication race!
        if (changed) {
            if (Looper.myLooper() == camHandler.looper) {
                onPreviewWbChanged(1.0f, 1.0f, 1.0f)
            } else {
                camHandler.post {
                    if (previewAdjEpoch == resetEpoch) {
                        onPreviewWbChanged(1.0f, 1.0f, 1.0f)
                    }
                }
            }
        }
    }

    fun currentWbScale(): Triple<Float, Float, Float> = synchronized(previewAdjustLock) {
        Triple(prevWbR, prevWbG, prevWbB)
    }

    /**
     * Called on the GL thread when an async PBO metering frame completes.
     * Copies the borrowed RGBA buffer immediately and hands off to the bounded latest-only CPU worker
     * so GL rendering NEVER blocks on histogram, WB, or ETTR loops!
     */
    fun submitMeterRgbaFromGl(
        rgba: ByteArray,
        w: Int,
        h: Int,
        acquiredElapsedMs: Long,
        snap: CameraSnapshot,
        tonemapCurve: TonemapCurve?,
        colorGains: RggbChannelVector?,
        hwHdrOn: Boolean
    ) {
        val bytes = w * h * 4
        if (w < 8 || h < 8 || bytes <= 0 || rgba.size < bytes) return
        val nowMs = SystemClock.elapsedRealtime()
        // measure true pixel acquisition age (PBO queue time), NEVER worker finish time!
        val acqMs = if (acquiredElapsedMs > 0L) acquiredElapsedMs else nowMs
        if (nowMs - acqMs > 1500L || nowMs < acqMs) return
        val settled350 = snap.hasValidAeReading &&
            (nowMs - snap.lastEvChangeMs) >= 350L &&
            (nowMs - snap.lastPreviewAeChangeMs) >= 150L &&
            (nowMs - snap.lastLensOrHdrChangeMs) >= 350L &&
            (nowMs - snap.lastZoomChangeMs) >= 180L
        if (!settled350) return
        val settled400 = (nowMs - snap.lastEvChangeMs) >= 400L && (nowMs - snap.lastLensOrHdrChangeMs) >= 400L

        val submitSessionGen = currentSessionGenProvider()
        val submitEttrGen = ettrAnalyzer.currentGeneration()
        synchronized(pendingLock) {
            var slot = copySlots[writeSlotIdx]
            if (slot.size < bytes) {
                slot = ByteArray(bytes)
                copySlots[writeSlotIdx] = slot
            }
            System.arraycopy(rgba, 0, slot, 0, bytes)
            // Keep producer writing into `writeSlotIdx` until worker dequeues & swaps the slot,
            // guaranteeing the worker's active slot is NEVER overwritten mid-read!
            pendingJob = MeterJob(
                rgba = slot,
                w = w,
                h = h,
                acquiredElapsedMs = acqMs,
                epoch = snap.epoch,
                sessionGen = submitSessionGen,
                settingsRev = snap.settingsRev,
                ettrGen = submitEttrGen,
                awbModeHint = snap.awbModeHint,
                manualWbKelvin = snap.manualWbKelvin,
                manualExposure = snap.manualExp.enabled,
                meteringMode = snap.meteringMode,
                aeAfLocked = snap.aeAfLocked,
                autoEttrEnabled = snap.autoEttrEnabled,
                hwHdrOn = hwHdrOn,
                inputConvertedFromSrgb = !snap.activeSessionIsP3,
                tonemapCurve = tonemapCurve,
                colorGains = colorGains,
                settled350 = settled350,
                settled400 = settled400
            )
        }
        if (workerScheduled.compareAndSet(false, true)) {
            val h = ensureWorkerHandler()
            if (h == null || !h.post(workerRunnable)) {
                workerScheduled.set(false)
            }
        }
    }

    private val workerRunnable = Runnable {
        while (true) {
            val job = synchronized(pendingLock) {
                val j = pendingJob
                pendingJob = null
                if (j == null) {
                    workerScheduled.set(false)
                } else {
                    writeSlotIdx = writeSlotIdx xor 1
                }
                j
            } ?: break
            try {
                processJobOnWorker(job)
            } catch (t: Throwable) {
                android.util.Log.w("RawstockColorAssist", "meter worker job failed: ${t.message}")
            }
        }
    }

    private fun isJobFresh(job: MeterJob): Boolean =
        job.epoch == currentEpochProvider() &&
            job.sessionGen == currentSessionGenProvider() &&
            job.settingsRev == currentSettingsRevProvider()

    private fun processJobOnWorker(job: MeterJob) {
        if (!isJobFresh(job)) return
        if (job.awbModeHint != "HalRaw" && job.manualWbKelvin == 0) {
            updatePreviewWbOnWorker(job)
        }
        if (job.manualExposure) return
        if (!isJobFresh(job)) return
        if (job.meteringMode == MeteringMode.HIGHLIGHT) {
            if (!job.aeAfLocked && job.settled400) {
                analyzeHighlightOnWorker(job)
            }
            return
        }
        // Always keep ETTR reading updated when Auto-ETTR is on OR when hwHdrOn so LOFIC zero-clip check is fresh!
        if (!job.autoEttrEnabled && !job.hwHdrOn) return
        val cg = job.colorGains
        val gRef = cg?.let { ((it.greenEven + it.greenOdd) * 0.5f).coerceAtLeast(0.25f) } ?: 1.0f
        val rGain = cg?.let { it.red / gRef } ?: 1.8f
        val bGain = cg?.let { it.blue / gRef } ?: 1.6f
        val pixelAgeMs = SystemClock.elapsedRealtime() - job.acquiredElapsedMs
        if (pixelAgeMs < 0L || pixelAgeMs > 1500L) return
        if (!isJobFresh(job)) return
        // P2-04: Commit atomically with the TRUE pixel acquisition timestamp (`job.acquiredElapsedMs`),
        // rechecking both generation freshness AND acquisition age so delayed worker jobs NEVER re-stamp old pixels!
        ettrAnalyzer.analyzeRgba(
            job.rgba, job.w, job.h, job.tonemapCurve, rGain, bGain, job.hwHdrOn,
            inputConvertedFromSrgb = job.inputConvertedFromSrgb,
            expectedGen = job.ettrGen,
            commitTimestampMs = job.acquiredElapsedMs,
            shouldCommit = {
                val age = SystemClock.elapsedRealtime() - job.acquiredElapsedMs
                isJobFresh(job) && age in 0L..1500L
            }
        )
    }

    private fun analyzeHighlightOnWorker(job: MeterJob) {
        val nPx = job.w * job.h
        if (nPx <= 0 || job.rgba.size < nPx * 4) return
        val hist = highlightHist
        java.util.Arrays.fill(hist, 0)
        var clipCount = 0
        for (i in 0 until nPx) {
            val base = i * 4
            val r = job.rgba[base].toInt() and 0xFF
            val g = job.rgba[base + 1].toInt() and 0xFF
            val b = job.rgba[base + 2].toInt() and 0xFF
            val m = maxOf(r, g, b)
            if (m >= 250) clipCount++
            hist[m]++
        }
        fun pct(frac: Double): Int {
            val target = (frac * nPx).toInt().coerceIn(1, nPx)
            var acc = 0
            for (bin in 0..255) {
                acc += hist[bin]
                if (acc >= target) return bin
            }
            return 255
        }
        val p990 = pct(0.990)
        val p995 = pct(0.995)
        val p998 = pct(0.998)
        val clipFrac = clipCount.toFloat() / nPx.toFloat()
        val specularBypass = p998 >= 250 && p990 < 214 && clipFrac <= 0.012f
        val meas = HighlightMeasurement(
            epoch = job.epoch,
            sessionGen = job.sessionGen,
            settingsRev = job.settingsRev,
            p990 = p990,
            p995 = p995,
            p998 = p998,
            clipFrac = clipFrac,
            specularBypass = specularBypass,
            sampledMs = SystemClock.elapsedRealtime()
        )
        camHandler.post { onHighlightMeasurement(meas) }
    }

    private fun updatePreviewWbOnWorker(job: MeterJob) {
        val mode = job.awbModeHint
        if (mode == "HalRaw" || job.manualWbKelvin in 2000..10000) {
            resetPreviewWbScale()
            return
        }
        val nowMs = SystemClock.elapsedRealtime()
        val epoch0: Long
        synchronized(previewAdjustLock) {
            if (lastWbPreviewMs != 0L && nowMs - lastWbPreviewMs < 600L && nowMs >= lastWbPreviewMs) return
            lastWbPreviewMs = nowMs
            epoch0 = previewAdjEpoch
        }
        val w = job.w
        val h = job.h
        val rgba = job.rgba
        var sumR = 0.0; var sumG = 0.0; var sumB = 0.0; var sumW = 0.0
        val stepX = (w / 32).coerceAtLeast(1)
        val stepY = (h / 24).coerceAtLeast(1)
        for (y in stepY until (h - stepY) step stepY) {
            val rowOff = y * w
            val upOff = (y - stepY) * w
            for (x in stepX until (w - stepX) step stepX) {
                val i = (rowOff + x) * 4
                val r = prevOetfToLin[rgba[i].toInt() and 0xFF]
                val g = prevOetfToLin[rgba[i + 1].toInt() and 0xFF]
                val b = prevOetfToLin[rgba[i + 2].toInt() and 0xFF]
                val mx = maxOf(r, g, b)
                if (g < 0.025f || mx > 0.90f) continue
                val u = ln((r.coerceAtLeast(1e-4f) / g).toDouble())
                val v = ln((b.coerceAtLeast(1e-4f) / g).toDouble())
                val dist2 = u * u + v * v
                if (dist2 > 0.30 * 0.30) continue
                val il = (rowOff + x - stepX) * 4
                val iu = (upOff + x) * 4
                val lg = prevOetfToLin[rgba[il + 1].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val ug = prevOetfToLin[rgba[iu + 1].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val lr = prevOetfToLin[rgba[il].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val ur = prevOetfToLin[rgba[iu].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val lb = prevOetfToLin[rgba[il + 2].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val ub = prevOetfToLin[rgba[iu + 2].toInt() and 0xFF].coerceAtLeast(1e-4f)
                val grad = abs(u - ln((lr / lg).toDouble())) +
                    abs(v - ln((lb / lg).toDouble())) +
                    abs(u - ln((ur / ug).toDouble())) +
                    abs(v - ln((ub / ug).toDouble()))
                val gi = 1.0 / (1.0 + grad * 8.0)
                val neutW = exp(-dist2 / (2.0 * 0.16 * 0.16))
                val lumaW = (g.toDouble() / 0.18).pow(0.45).coerceIn(0.35, 1.8)
                val wt = gi * neutW * lumaW
                sumR += wt * r; sumG += wt * g; sumB += wt * b; sumW += wt
            }
        }
        val nr: Float; val ng: Float; val nb: Float
        if (sumW < 2.0 || sumG <= 1e-4) {
            nr = 1.0f; ng = 1.0f; nb = 1.0f
        } else {
            val avgR = (sumR / sumW).coerceAtLeast(1e-4)
            val avgG = (sumG / sumW).coerceAtLeast(1e-4)
            val avgB = (sumB / sumW).coerceAtLeast(1e-4)
            val pull = if (mode == "NeutralAccurate") 0.78 else 0.50
            var tgtR = (avgG / avgR).pow(pull)
            var tgtB = (avgG / avgB).pow(pull)
            if (mode == "AutoSmart" || mode == "MixedLocal") {
                val cg = job.colorGains
                if (cg != null) {
                    val gAvg = ((cg.greenEven + cg.greenOdd) * 0.5f).coerceAtLeast(0.25f)
                    val rG = cg.red / gAvg
                    val bG = cg.blue / gAvg
                    val warmFrac = if (rG > 0.2f) ((bG / rG - 0.72f) / 0.75f).coerceIn(0f, 1f) else 0f
                    val maxWarmR = 1.0 + 0.055 * warmFrac
                    val minWarmB = 1.0 - 0.055 * warmFrac
                    val dispR = avgR * tgtR / avgG
                    val dispB = avgB * tgtB / avgG
                    if (dispR < maxWarmR) tgtR *= (maxWarmR / dispR.coerceAtLeast(0.5)).coerceIn(1.0, 1.055)
                    if (dispB > minWarmB) tgtB *= (minWarmB / dispB.coerceAtLeast(0.5)).coerceIn(0.945, 1.0)
                }
            }
            tgtR = tgtR.coerceIn(0.85, 1.18)
            tgtB = tgtB.coerceIn(0.85, 1.18)
            val lumNorm = (ColorimetryGenerated.P3_LUM_R * tgtR + ColorimetryGenerated.P3_LUM_G + ColorimetryGenerated.P3_LUM_B * tgtB).coerceAtLeast(0.5)
            nr = (tgtR / lumNorm).toFloat()
            ng = (1.0 / lumNorm).toFloat()
            nb = (tgtB / lumNorm).toFloat()
        }
        val publishWb: Triple<Float, Float, Float>? = synchronized(previewAdjustLock) {
            if (previewAdjEpoch != epoch0 || !isJobFresh(job)) return
            val nextR = prevWbR + 0.25f * (nr - prevWbR)
            val nextG = prevWbG + 0.25f * (ng - prevWbG)
            val nextB = prevWbB + 0.25f * (nb - prevWbB)
            if (abs(nextR - prevWbR) > 0.004f || abs(nextG - prevWbG) > 0.004f || abs(nextB - prevWbB) > 0.004f) {
                prevWbR = nextR; prevWbG = nextG; prevWbB = nextB
                Triple(prevWbR, prevWbG, prevWbB)
            } else {
                null
            }
        }
        // Serialize WB publication onto `camHandler` outside `previewAdjustLock`, re-checking both
        // `previewAdjEpoch` and `(epoch, settingsRev)` on `rawstock-cam2` so resets are strictly ordered!
        if (publishWb != null) {
            camHandler.post {
                if (previewAdjEpoch == epoch0 && isJobFresh(job)) {
                    onPreviewWbChanged(publishWb.first, publishWb.second, publishWb.third)
                }
            }
        }
    }

    fun shutdown() {
        workerShutdown = true
        synchronized(pendingLock) { pendingJob = null }
        val ht = synchronized(workerLock) {
            workerHandler = null
            workerThread.also { workerThread = null }
        }
        try { ht?.quitSafely() } catch (_: Throwable) {}
    }
}
