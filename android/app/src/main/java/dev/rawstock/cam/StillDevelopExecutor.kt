package dev.rawstock.cam

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.net.Uri
import android.os.BatteryManager
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Owns finalized shot buffers, develop permits, incremental `BurstAlignSession` worker (`PERF-03`),
 * `RadiometryBuilder`, `CAM-05` HEIC ICC+EXIF, MediaStore atomic publish, and `PROF-01`/`T1-10`
 * shot trace recording (`gpu_pass_us` and `iq_diag` preserved in BOTH JPEG and HEIC paths).
 *
 * State invariant: Once a shot is finalized, it owns its buffers until development finishes,
 * even if the camera epoch expires. Epoch rejection NEVER cancels cleanup or an already-committed save.
 */
internal class StillDevelopExecutor(
    private val context: Context,
    private val lensRegistry: LensRegistry,
    private val vendorTrials: VendorKeyTrialController,
    private val diagStore: CaptureDiagStore,
    private val burstCtrl: BurstCoordinator,
    private val gyroTracker: GyroMotionTracker,
    private val keyIsz: String,
    private val keyRemosaic: String,
    private val keyIdealRaw: String,
    private val profilerProvider: () -> HardwareProfiler?,
    private val profExecProvider: () -> ExecutorService,
    private val onBeginVulkanYield: (quietWindowMs: Long) -> Unit,
    private val onEndVulkanYield: () -> Unit,
    private val onShotProfiled: (JSONObject) -> Unit,
    private val onObservedStillWhiteLevel: (camId: String, hwHdrKey: String?, dynWl: Int) -> Unit = { _, _, _ -> },
    private val onRawBitDepthExceeded: (camId: String, dynWl: Int) -> Unit = { _, _ -> },
    private val destroyAlignSessionFn: (Long) -> Unit = { NativeBridge.destroyBurstAlignSession(it) },
    private val lutFilmFxProvider: (String) -> Pair<Float, Float> = { 0f to 0f }
) {
    private companion object {
        const val TAG = "RawstockDevelop"
        const val VK_YIELD_QUIET_NORMAL_MS = 300L
        const val VK_YIELD_QUIET_HEAVY_MS = 2000L
    }

    private fun readStickyBatteryTempC(): Double = try {
        val bi = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val t = bi?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        if (t != Int.MIN_VALUE) t / 10.0 else Double.NaN
    } catch (_: Throwable) {
        Double.NaN
    }

    private fun extractWorkloadVariant(mode: String, root: JSONObject?): String {
        val rt = root?.optJSONObject("timings")
        val iq = rt?.optJSONObject("iq_diag") ?: root?.optJSONObject("iq_diag")
        val usedF16 = rt?.optBoolean("used_f16", false) ?: false
        val monoPro = iq?.optBoolean("mono_pro_active", false) ?: false
        val dn = iq?.optBoolean("denoise_active", !monoPro) ?: !monoPro
        val mp = iq?.optBoolean("macro_pyr_active", false) ?: false
        val ldc = iq?.optBoolean("ldc_active", false) ?: false
        val outW = root?.optInt("out_w", 0) ?: 0
        val outH = root?.optInt("out_h", 0) ?: 0
        val mpBucket = when {
            outW * outH >= 32_000_000 -> "50M"
            outW * outH >= 6_000_000 -> "12M"
            else -> ""
        }
        val framesMerged = (rt?.optInt("frames_merged", 1) ?: 1).coerceAtLeast(1)
        return ThermalHeadroomCache.buildWorkloadVariant(mode, monoPro, usedF16, dn, mp, ldc, mpBucket, framesMerged)
    }

    private val captureExec = ThreadPoolExecutor(
        2, 2, 6L, TimeUnit.SECONDS,
        LinkedBlockingQueue()
    ) { r ->
        Thread({
            // Stratify background batch develop (nice +2) below interactive Camera2/GL preview (nice -4).
            try { android.os.Process.setThreadPriority(2) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-cap").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    // Single-threaded FIFO worker for PERF-03 incremental BurstAlignSession push/destroy during HAL burst window.
    private val alignExec: ExecutorService = ThreadPoolExecutor(
        1, 1, 6L, TimeUnit.SECONDS,
        LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { android.os.Process.setThreadPriority(2) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-align").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    // Lazily created 350 ms mid-shot power sampler (ONLY instantiated when HardwareProfiler is collecting!).
    @Volatile private var powerSamplerCreated = false
    private val powerSamplerExec: ScheduledThreadPoolExecutor by lazy {
        powerSamplerCreated = true
        ScheduledThreadPoolExecutor(1) { r ->
            Thread({
                try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
                try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
                r.run()
            }, "rawstock-pwr-samp").apply { isDaemon = true }
        }.apply {
            setKeepAliveTime(6L, TimeUnit.SECONDS)
            allowCoreThreadTimeOut(true)
            removeOnCancelPolicy = true
        }
    }

    private fun startMidShotPowerSampler(
        prof: HardwareProfiler?
    ): Pair<CopyOnWriteArrayList<Pair<Long, Double>>, ScheduledFuture<*>?> {
        val list = CopyOnWriteArrayList<Pair<Long, Double>>()
        if (prof == null || !prof.isCollecting()) return list to null
        val fut = try {
            powerSamplerExec.scheduleAtFixedRate({
                if (prof.isCollecting()) {
                    val p = prof.readInstantPowerMw()
                    if (p.isFinite() && p > 0.0) {
                        list.add(System.nanoTime() to p)
                    }
                }
            }, 350L, 350L, TimeUnit.MILLISECONDS)
        } catch (_: Throwable) {
            null
        }
        return list to fut
    }

    // Dedicated MediaStore pre-insert/cleanup worker so Binder IPC never blocks behind sysfs profiler reads!
    private val msIoExec: ExecutorService = ThreadPoolExecutor(
        1, 1, 6L, TimeUnit.SECONDS,
        LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-ms-io").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    private val p010PoolLock = Any()
    private val p010Pool = ArrayDeque<OffHeapBuffer>()
    private val p010PoolGen = AtomicInteger(0)

    fun getP010PoolBytes(): Int = synchronized(p010PoolLock) { p010Pool.sumOf { it.capacity } }

    fun trimP010Pool() {
        val p010ToClose = synchronized(p010PoolLock) {
            p010PoolGen.incrementAndGet()
            val list = p010Pool.toList()
            p010Pool.clear()
            list
        }
        for (b in p010ToClose) b.close()
        HeicHwEncoder.releaseWarmCodec()
    }

    private fun borrowP010Buffer(neededBytes: Int): Pair<OffHeapBuffer, Int>? {
        val gen: Int
        val evicted = mutableListOf<OffHeapBuffer>()
        val reused = synchronized(p010PoolLock) {
            gen = p010PoolGen.get()
            val reuseIdx = p010Pool.indexOfFirst { it.capacity >= neededBytes }
            if (reuseIdx >= 0) {
                p010Pool.removeAt(reuseIdx).also { it.buffer.clear() }
            } else {
                evicted.addAll(p010Pool)
                p010Pool.clear()
                null
            }
        }
        for (old in evicted) old.close()
        val buf = reused ?: OffHeapBuffer.allocate(neededBytes) ?: return null
        return buf to gen
    }

    private fun returnP010Buffer(buf: OffHeapBuffer, expectedGen: Int) {
        var keep = false
        synchronized(p010PoolLock) {
            if (expectedGen == p010PoolGen.get() && p010Pool.size < 1) {
                buf.buffer.clear()
                p010Pool.addLast(buf)
                keep = true
            }
        }
        if (!keep) buf.close()
    }

    fun computeHeicCropSize(width: Int, height: Int, digitalZoom: Float): Pair<Int, Int> {
        val wEven = width and 1.inv()
        val hEven = height and 1.inv()
        return if (digitalZoom.isFinite() && digitalZoom > 1.01f) {
            val z = digitalZoom.coerceIn(1.0f, 8.0f)
            val w16 = width and 15.inv()
            val h16 = height and 15.inv()
            val cw = (kotlin.math.round(width / z).toInt() and 15.inv()).coerceIn(minOf(64, w16), maxOf(w16, 2)) and 1.inv()
            val ch = (kotlin.math.round(height / z).toInt() and 15.inv()).coerceIn(minOf(64, h16), maxOf(h16, 2)) and 1.inv()
            cw to ch
        } else wEven to hEven
    }

    /**
     * PERF-03: Opens a native incremental `BurstAlignSession` and enqueues each strictly-paired
     * burst frame onto `alignExec` during the HAL readout window, recycling the Kotlin off-heap
     * buffer immediately once Rust unpacks & aligns it!
     */
    fun openIncrementalAlignSession(expected: Int): IncrementalBurstSession? {
        if (expected < 2) return null
        return try {
            val h = NativeBridge.createBurstAlignSession(expected)
            if (h > 0L) IncrementalBurstSession(h, expected) else null
        } catch (_: Throwable) {
            null
        }
    }

    fun enqueueIncrementalAlignFrame(
        shot: ActiveBurst,
        session: IncrementalBurstSession,
        paired: PairedShotFrame,
        frameIndex: Int,
        poolGen: Int
    ): Future<*>? {
        return try {
            val ch = lensRegistry.getCharacteristics(shot.lens.logicalId)
            val diagRecorder: ((JSONObject) -> Unit)? = if (frameIndex == 0) { d -> diagStore.record(d, profExecProvider()) } else null
            alignExec.submit {
                try {
                    if (session.consumed.get() || session.failed.get() || ch == null) return@submit
                    val baseRes = shot.baseAnchorResult ?: paired.result
                    val gyroSeed = if (frameIndex > 0 && shot.gyroSeedEnabled &&
                        !shot.lens.supportsOisStab && !shot.lens.supportsOisData &&
                        paired.result.get(CaptureResult.STATISTICS_OIS_SAMPLES).isNullOrEmpty() &&
                        shot.lens.timestampIsRealtime && gyroTracker.hasGyro() &&
                        shot.baseAnchorTimestampNs > 0L
                    ) {
                        val physSize = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                        if (physSize != null) {
                            val fExpMid = (paired.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 2L
                            val fTs = (paired.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: paired.frame.timestampNs) + fExpMid
                            gyroTracker.estimatePixelShift(
                                shot.baseAnchorTimestampNs, fTs, shot.lens.focalMm,
                                physSize.width, physSize.height,
                                paired.frame.width, paired.frame.height,
                                shot.lens.sensorOrientation,
                                isFrontCamera = shot.lens.facing == CameraCharacteristics.LENS_FACING_FRONT
                            )
                        } else null
                    } else null

                    val f = paired.frame
                    val isShort = (paired.tag?.isBase == false)
                    val radJson = RadiometryBuilder.buildJson(
                        ch, shot.lens, f.width, f.height, f.rowStride, paired.result,
                        if (frameIndex == 0) shot.vfQuantiles else null,
                        shot.paeSolution, shot.meta, shot.halZoom, shot.totalZoom,
                        shot.iszActive, shot.remosaicActive, baseRes,
                        keyIsz, keyRemosaic, vendorTrials::readBackVendorResult, diagRecorder,
                        gyroSeedShift = gyroSeed,
                        captureEpochMs = shot.captureEpochMs,
                        minimalBurstFrame = (frameIndex > 0),
                        vfGrid16x12 = if (frameIndex == 0) shot.vfGrid16x12 else null,
                        vfRgb16x12 = if (frameIndex == 0) shot.vfRgb16x12 else null,
                        vfSnapAgeMs = if (frameIndex == 0) shot.vfSnapAgeMs else -1,
                        vfPayloadAgeMs = if (frameIndex == 0) shot.vfPayloadAgeMs else -1,
                        vfSensorTsValid = if (frameIndex == 0) shot.vfSensorTsValid else false,
                        backlitPushActive = shot.backlitPushEligible && !isShort,
                        unpushedBaseExpNs = shot.unpushedBaseExpNs,
                        unpushedBaseIso = shot.unpushedBaseIso,
                        unpushedBaseBoost = shot.unpushedBaseBoost,
                        isShortFrame = isShort,
                        keyIdealRaw = keyIdealRaw,
                        onRawBitDepthExceeded = { wl -> onRawBitDepthExceeded(shot.lens.logicalId, wl) },
                        onObservedDynWhiteLevel = { wl ->
                            onObservedStillWhiteLevel(
                                shot.lens.logicalId,
                                shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" },
                                wl
                            )
                        }
                    )
                    val t0 = System.nanoTime()
                    val pushed = NativeBridge.pushBurstAlignFrame(session.handle, f.buffer, radJson)
                    session.totalPushUs += (System.nanoTime() - t0) / 1000L
                    if (pushed > 0) {
                        session.pushedCount.set(pushed)
                    } else {
                        session.failed.set(true)
                        session.firstPushError = "pushBurstAlignFrame failed ($pushed)"
                    }
                } catch (t: Throwable) {
                    session.failed.set(true)
                    session.firstPushError = t.message ?: t.javaClass.simpleName
                } finally {
                    // Recycle Kotlin OffHeapBuffer using its borrow-time poolGen immediately after Rust unpacks it!
                    burstCtrl.recycleRawBuffer(paired.frame.owned, paired.frame.poolGen)
                }
            }
        } catch (_: Throwable) {
            burstCtrl.recycleRawBuffer(paired.frame.owned, paired.frame.poolGen)
            session.failed.set(true)
            null
        }
    }

    /**
     * P1-02: Enqueues native `BurstAlignSession` destruction onto the single-threaded FIFO `rawstock-align`
     * worker so all previously queued `pushBurstAlignFrame` tasks finish recycling their `OffHeapBuffer`s
     * and Rust drops all retained unpacked Bayer frames strictly BEFORE `releaseTokenAfterDestroy`
     * returns capture admission capacity.
     */
    fun destroyIncrementalAlignSessionAsync(
        session: IncrementalBurstSession?,
        barrierFuture: Future<*>? = null,
        releaseTokenAfterDestroy: ShotAdmissionToken? = null
    ) {
        if (session == null) {
            releaseTokenAfterDestroy?.release()
            return
        }
        if (session.consumed.compareAndSet(false, true)) {
            val task = Runnable {
                try {
                    destroyAlignSessionFn(session.handle)
                } catch (_: Throwable) {
                } finally {
                    releaseTokenAfterDestroy?.release()
                }
            }
            try {
                alignExec.execute(task)
            } catch (_: Throwable) {
                // Keep destruction ordered behind any already-accepted push if alignExec is shutting down.
                try { barrierFuture?.get(2000L, TimeUnit.MILLISECONDS) } catch (_: Throwable) {}
                task.run()
            }
        } else if (releaseTokenAfterDestroy != null) {
            if (session.freedSynchronously.get()) {
                releaseTokenAfterDestroy.release()
            } else {
                // Another caller already queued destruction on FIFO `alignExec`; serialize token release behind it!
                val releaseTask = Runnable { releaseTokenAfterDestroy.release() }
                try {
                    alignExec.execute(releaseTask)
                } catch (_: Throwable) {
                    try { barrierFuture?.get(2000L, TimeUnit.MILLISECONDS) } catch (_: Throwable) {}
                    releaseTokenAfterDestroy.release()
                }
            }
        }
    }

    fun deletePreInsertedMedia(pre: PreInsertedMedia) {
        try { pre.jpgPfd?.close() } catch (_: Throwable) {}
        try { pre.dngPfd?.close() } catch (_: Throwable) {}
        try { pre.heicPfd?.close() } catch (_: Throwable) {}
        pre.jpgUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Throwable) {} }
        pre.dngUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Throwable) {} }
        pre.heicUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Throwable) {} }
    }

    fun cleanupPreInsertedMediaAsync(burst: ActiveBurst?) {
        if (burst == null) return
        burst.preInsertCancelled.set(true)
        val fut = burst.preInsertedMedia ?: return
        burst.preInsertedMedia = null
        val cleanupTask = Runnable {
            val pre = try { fut.get() } catch (_: Throwable) { null } ?: return@Runnable
            deletePreInsertedMedia(pre)
        }
        val queued = if (!msIoExec.isShutdown) {
            try { msIoExec.execute(cleanupTask); true } catch (_: Throwable) { false }
        } else false
        if (!queued) {
            try { Thread(cleanupTask, "rawstock-ms-cleanup").apply { isDaemon = true }.start() } catch (_: Throwable) {}
        }
    }

    fun preInsertMediaAsync(shot: ActiveBurst) {
        val willTryHeic = shot.useHeic10Bit && shot.expected == 1 && !shot.saveDng &&
            shot.lens.rawSize.width.toLong() * shot.lens.rawSize.height.toLong() <= 16_500_000L
        val preRot = if (shot.lens.facing == CameraCharacteristics.LENS_FACING_FRONT) {
            (shot.lens.sensorOrientation - shot.meta.rotationDeg + 360) % 360
        } else (shot.lens.sensorOrientation + shot.meta.rotationDeg) % 360
        val preSaveDng = shot.saveDng
        val preProf = shot.profiling
        val preCancelFlag = shot.preInsertCancelled
        val epochMs = shot.captureEpochMs
        val recZoom = if (willTryHeic) {
            try { JSONObject(shot.recipeJson).optDouble("digital_zoom", 1.0).toFloat() } catch (_: Exception) { 1.0f }
        } else 1.0f
        val rawW = shot.lens.rawSize.width
        val rawH = shot.lens.rawSize.height
        shot.preInsertedMedia = try {
            msIoExec.submit<PreInsertedMedia?> {
                if (preCancelFlag.get()) return@submit null
                val t0 = if (preProf) System.nanoTime() else 0L
                val base = "RWS_${SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date(epochMs))}"
                if (willTryHeic) {
                    val (cropW, cropH) = computeHeicCropSize(rawW, rawH, recZoom)
                    val needSwap = preRot == 90 || preRot == 270
                    val checkW = if (needSwap) cropH else cropW
                    val checkH = if (needSwap) cropW else cropH
                    if (!HeicHwEncoder.supportsEncodedSize(checkW, checkH) || preCancelFlag.get()) return@submit null
                    val hUri = UiDispatch.safeGet(TAG, "preInsert heic", null) {
                        context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                            put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.heic")
                            put(MediaStore.MediaColumns.MIME_TYPE, "image/heic")
                            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                            put(MediaStore.Images.Media.ORIENTATION, 0)
                            put(MediaStore.Images.Media.DATE_TAKEN, epochMs)
                            put(MediaStore.MediaColumns.WIDTH, checkW)
                            put(MediaStore.MediaColumns.HEIGHT, checkH)
                            put(MediaStore.MediaColumns.IS_PENDING, 1)
                        })
                    }
                    val hPfd = hUri?.let {
                        UiDispatch.safeGet(TAG, "preOpen heic rw", null) { context.contentResolver.openFileDescriptor(it, "rw") }
                    }
                    if (hUri != null && hPfd == null) {
                        try { context.contentResolver.delete(hUri, null, null) } catch (_: Throwable) {}
                        return@submit null
                    }
                    val insUs = if (t0 > 0L) (System.nanoTime() - t0) / 1000L else 0L
                    val res = if (hUri != null && hPfd != null) {
                        PreInsertedMedia(epochMs, base, null, null, null, null, insUs, hUri, hPfd, checkW, checkH)
                    } else null
                    if (res != null && preCancelFlag.get()) {
                        deletePreInsertedMedia(res)
                        return@submit null
                    }
                    return@submit res
                }
                val jUri = UiDispatch.safeGet(TAG, "preInsert jpg", null) {
                    context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.jpg")
                        put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                        put(MediaStore.Images.Media.ORIENTATION, preRot)
                        put(MediaStore.Images.Media.DATE_TAKEN, epochMs)
                        put(MediaStore.MediaColumns.IS_PENDING, 1)
                    })
                }
                val jPfd = jUri?.let {
                    UiDispatch.safeGet(TAG, "preOpen jpg", null) { context.contentResolver.openFileDescriptor(it, "w") }
                }
                if (jUri != null && jPfd == null) {
                    try { context.contentResolver.delete(jUri, null, null) } catch (_: Throwable) {}
                    return@submit null
                }
                var dUri: Uri? = null
                var dPfd: android.os.ParcelFileDescriptor? = null
                if (preSaveDng && jPfd != null && !preCancelFlag.get()) {
                    dUri = UiDispatch.safeGet(TAG, "preInsert dng", null) {
                        context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                            put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.dng")
                            put(MediaStore.MediaColumns.MIME_TYPE, "image/x-adobe-dng")
                            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                            put(MediaStore.Images.Media.DATE_TAKEN, epochMs)
                            put(MediaStore.MediaColumns.IS_PENDING, 1)
                        })
                    }
                    dPfd = dUri?.let {
                        UiDispatch.safeGet(TAG, "preOpen dng", null) { context.contentResolver.openFileDescriptor(it, "w") }
                    }
                    if (dUri != null && dPfd == null) {
                        try { context.contentResolver.delete(dUri, null, null) } catch (_: Throwable) {}
                        dUri = null
                    }
                }
                val insUs = if (t0 > 0L) (System.nanoTime() - t0) / 1000L else 0L
                val res = if (jUri != null && jPfd != null) PreInsertedMedia(epochMs, base, jUri, jPfd, dUri, dPfd, insUs) else null
                if (res != null && preCancelFlag.get()) {
                    deletePreInsertedMedia(res)
                    return@submit null
                }
                res
            }
        } catch (_: Throwable) { null }
    }

    /**
     * Submits a finalized shot onto `captureExec`.
     * T1-9: `onFramesCaptured(true)` has ALREADY been fired by `CaptureSequencer` when sensor
     * readout finished — hold prompt is strictly decoupled from background develop permits!
     */
    fun submitFinalizedShot(shot: ActiveBurst, poolGen: Int) {
        val submitted = try {
            captureExec.execute { processFinalizedBurst(shot, poolGen) }
            true
        } catch (e: Exception) {
            Log.w(TAG, "captureExec rejected burst: ${e.message}")
            false
        }
        if (!submitted) {
            cleanupPreInsertedMediaAsync(shot)
            recycleShotBuffersIfOwned(shot, poolGen)
            destroyIncrementalAlignSessionAsync(
                shot.alignSession,
                shot.alignBarrierFuture,
                shot.takeAdmissionToken()
            )
            shot.onDone(CaptureOutcome(JSONObject().put("ok", false).put("error", "拍摄队列繁忙").toString(), null, null, ""))
        }
    }

    private fun recycleShotBuffersIfOwned(shot: ActiveBurst, poolGen: Int) {
        // When incremental BurstAlignSession was used, each paired frame's OffHeapBuffer was already
        // recycled inside enqueueIncrementalAlignFrame(); recycle only unpaired or non-incremental buffers!
        val useIncremental = shot.alignSession != null
        val recycled = HashSet<OffHeapBuffer>()
        for (f in shot.pendingImagesByTs.values) {
            if (recycled.add(f.owned)) burstCtrl.recycleRawBuffer(f.owned, f.poolGen)
        }
        shot.pendingImagesByTs.clear()
        if (!useIncremental) {
            for (p in shot.paired) {
                if (recycled.add(p.frame.owned)) burstCtrl.recycleRawBuffer(p.frame.owned, p.frame.poolGen)
            }
        }
    }

    private fun processFinalizedBurst(shot: ActiveBurst, poolGen: Int) {
        var permitHeld = false
        var heavySr2xHeld = false
        var jpgUri: Uri? = null
        var dngUri: Uri? = null
        var jpgPfd: android.os.ParcelFileDescriptor? = null
        var dngPfd: android.os.ParcelFileDescriptor? = null
        var jpgDetached = false
        var dngDetached = false
        var succeeded = false
        var shotThrottleRatio = Double.NaN
        var outcomeDelivered = false
        var rawBuffersRecycled = false
        fun recycleRawBuffersOnce() {
            if (!rawBuffersRecycled) {
                rawBuffersRecycled = true
                recycleShotBuffersIfOwned(shot, poolGen)
            }
        }
        var statusJson = "{\"ok\":false,\"error\":\"保存异常\"}"
        var display = ""
        var heicFallbackReason: String? = null
        var deferredHeicProfile: (() -> Unit)? = null
        val prof = if (shot.meta.profilingActive) profilerProvider() else null
        var msInsertUs = 0L; var msInsertBgUs = 0L; var radJsonUs = 0L; var jniTotalMs = 0.0; var msPublishUs = 0L
        val (midPowerSamples, midPowerFuture) = startMidShotPowerSampler(prof)
        val modeEnum = CaptureMode.fromWire(shot.mode)
        val yieldQuietMs = if (modeEnum == CaptureMode.ULTRA || modeEnum == CaptureMode.SR2X) {
            VK_YIELD_QUIET_HEAVY_MS
        } else {
            VK_YIELD_QUIET_NORMAL_MS
        }

        try {
            if (!burstCtrl.acquirePermitBlocking()) {
                statusJson = "{\"ok\":false,\"error\":\"拍摄被中断\"}"
                return
            }
            permitHeld = true
            if (modeEnum.isBurst) {
                if (!burstCtrl.acquireHeavySr2xPermit()) {
                    statusJson = "{\"ok\":false,\"error\":\"${modeEnum.displayLabel}队列被中断\"}"
                    return
                }
                heavySr2xHeld = true
            }
            val ch = lensRegistry.getCharacteristics(shot.lens.logicalId)
                ?: throw IllegalStateException("无法获取镜头参数 (${shot.lens.logicalId})")

            if (modeEnum == CaptureMode.DIAG) {
                val cb = shot.onDiagFrame
                val firstPair = shot.paired.firstOrNull()
                if (firstPair != null && cb != null) {
                    val f = firstPair.frame
                    val src = f.buffer.duplicate().apply { rewind() }
                    val snap = OffHeapBuffer.allocate(src.remaining())
                    if (snap != null) {
                        var transferred = false
                        try {
                            snap.buffer.put(src).flip()
                            val radJson = RadiometryBuilder.buildJson(
                                ch, shot.lens, f.width, f.height, f.rowStride, firstPair.result, null,
                                null, shot.meta, 1.0f, 1.0f, false, false,
                                firstPair.result, keyIsz, keyRemosaic, vendorTrials::readBackVendorResult, null,
                                captureEpochMs = shot.captureEpochMs,
                                keyIdealRaw = keyIdealRaw,
                                onRawBitDepthExceeded = { wl -> onRawBitDepthExceeded(shot.lens.logicalId, wl) },
                                onObservedDynWhiteLevel = { wl ->
                                    onObservedStillWhiteLevel(
                                        shot.lens.logicalId,
                                        shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" },
                                        wl
                                    )
                                }
                            )
                            val diagToken = shot.takeAdmissionToken()
                            val diagFrame = Camera2Controller.DiagRawFrame(
                                snap.buffer, radJson, f.timestampNs, shot.lens.logicalId,
                                shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" }
                            ) {
                                try {
                                    snap.close()
                                } finally {
                                    diagToken?.release()
                                }
                            }
                            transferred = true
                            try {
                                cb(diagFrame)
                            } catch (t: Throwable) {
                                diagFrame.recycle()
                                throw t
                            }
                        } finally {
                            if (!transferred) {
                                snap.close()
                            }
                        }
                    } else {
                        cb(null)
                    }
                } else {
                    cb?.invoke(null)
                }
                succeeded = false
                return
            }

            if (shot.paired.isEmpty()) {
                throw IllegalStateException("未收到时间戳匹配的 RAW 与曝光元数据")
            }

            val diagRecorder: (JSONObject) -> Unit = { d -> diagStore.record(d, profExecProvider()) }
            val tIns0 = if (prof != null) System.nanoTime() else 0L
            var captureEpochMs = shot.captureEpochMs
            var base = "RWS_${SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date(captureEpochMs))}"
            val jpgRot = if (shot.lens.facing == CameraCharacteristics.LENS_FACING_FRONT) {
                (shot.lens.sensorOrientation - shot.meta.rotationDeg + 360) % 360
            } else (shot.lens.sensorOrientation + shot.meta.rotationDeg) % 360

            // CAM-05: Hardware ASIC 10-bit Display P3 HEIC + ISO/IEC 23008-12 EXIF 2.32 path (single-frame, JPG-only, <=16.5MP).
            if (shot.useHeic10Bit && shot.paired.size == 1 && !shot.saveDng &&
                shot.paired[0].frame.width.toLong() * shot.paired[0].frame.height.toLong() <= 16_500_000L
            ) {
                val p0 = shot.paired[0]
                val f = p0.frame
                val tRadHeic = if (prof != null) System.nanoTime() else 0L
                val radJson = RadiometryBuilder.buildJson(
                    ch, shot.lens, f.width, f.height, f.rowStride, p0.result, shot.vfQuantiles,
                    shot.paeSolution, shot.meta, shot.halZoom, shot.totalZoom, shot.iszActive, shot.remosaicActive,
                    p0.result, keyIsz, keyRemosaic, vendorTrials::readBackVendorResult, diagRecorder,
                    captureEpochMs = captureEpochMs,
                    vfGrid16x12 = shot.vfGrid16x12,
                    vfRgb16x12 = shot.vfRgb16x12,
                    vfSnapAgeMs = shot.vfSnapAgeMs,
                    vfPayloadAgeMs = shot.vfPayloadAgeMs,
                    vfSensorTsValid = shot.vfSensorTsValid,
                    backlitPushActive = shot.backlitPushEligible && (p0.tag?.isBase != false),
                    unpushedBaseExpNs = shot.unpushedBaseExpNs,
                    unpushedBaseIso = shot.unpushedBaseIso,
                    unpushedBaseBoost = shot.unpushedBaseBoost,
                    isShortFrame = (p0.tag?.isBase == false),
                    keyIdealRaw = keyIdealRaw,
                    onRawBitDepthExceeded = { wl -> onRawBitDepthExceeded(shot.lens.logicalId, wl) },
                    onObservedDynWhiteLevel = { wl ->
                        onObservedStillWhiteLevel(
                            shot.lens.logicalId,
                            shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" },
                            wl
                        )
                    }
                )
                if (tRadHeic > 0L) radJsonUs = (System.nanoTime() - tRadHeic) / 1000L
                val wEven = f.width and 1.inv()
                val hEven = f.height and 1.inv()
                val recZoom = try { JSONObject(shot.recipeJson).optDouble("digital_zoom", 1.0).toFloat() } catch (_: Exception) { 1.0f }
                val (cropW, cropH) = computeHeicCropSize(f.width, f.height, recZoom)
                val needSwap = jpgRot == 90 || jpgRot == 270
                val checkW = if (needSwap) cropH else cropW
                val checkH = if (needSwap) cropW else cropH
                if (!HeicHwEncoder.supportsEncodedSize(checkW, checkH)) {
                    cleanupPreInsertedMediaAsync(shot)
                    heicFallbackReason = "HEIC 编码器不支持尺寸 ${checkW}x${checkH}"
                    Log.w(TAG, "$heicFallbackReason, falling back to JPG")
                } else {
                    val tWaitHeic = if (prof != null) System.nanoTime() else 0L
                    val preHeic = try { shot.preInsertedMedia?.get() } catch (_: Throwable) { null }
                    var heicUri: Uri? = null
                    var heicPfd: android.os.ParcelFileDescriptor? = null
                    if (preHeic?.heicUri != null && preHeic.heicPfd != null &&
                        preHeic.heicCheckW == checkW && preHeic.heicCheckH == checkH
                    ) {
                        shot.preInsertedMedia = null
                        captureEpochMs = preHeic.captureEpochMs
                        base = preHeic.base
                        heicUri = preHeic.heicUri
                        heicPfd = preHeic.heicPfd
                        msInsertUs = if (tWaitHeic > 0L) (System.nanoTime() - tWaitHeic) / 1000L else 0L
                        msInsertBgUs = preHeic.insertUs
                    } else {
                        if (preHeic?.heicUri != null) {
                            shot.preInsertedMedia = null
                            deletePreInsertedMedia(preHeic)
                        }
                        val tInsHeic = if (prof != null) System.nanoTime() else 0L
                        heicUri = UiDispatch.safeGet(TAG, "insert heic", null) {
                            context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                                put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.heic")
                                put(MediaStore.MediaColumns.MIME_TYPE, "image/heic")
                                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                                put(MediaStore.Images.Media.ORIENTATION, 0)
                                put(MediaStore.Images.Media.DATE_TAKEN, captureEpochMs)
                                put(MediaStore.MediaColumns.WIDTH, checkW)
                                put(MediaStore.MediaColumns.HEIGHT, checkH)
                                put(MediaStore.MediaColumns.IS_PENDING, 1)
                            })
                        }
                        heicPfd = heicUri?.let {
                            UiDispatch.safeGet(TAG, "open heic fd rw", null) { context.contentResolver.openFileDescriptor(it, "rw") }
                        }
                        if (tInsHeic > 0L) msInsertUs = (System.nanoTime() - tInsHeic) / 1000L
                    }
                    if (heicUri == null || heicPfd == null) {
                        heicFallbackReason = "HEIC MediaStore 打开失败"
                        heicUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Exception) {} }
                    } else {
                        var p010Us = 0L
                        var p010Json: JSONObject? = null
                        var encRes: HeicEncodeResult? = null
                        var finalOutW = checkW
                        var finalOutH = checkH
                        try {
                            heicPfd.use { pfd ->
                                val directRes = HeicHwEncoder.encodeDirectP010ToFd(
                                    checkW, checkH, pfd, quality = 92, wideGamutP3 = true,
                                    orientationHintDeg = 0, keepWarm = true, radiometryJson = radJson
                                ) { yBuf, yOff, yStride, uvBuf, uvOff, uvStride ->
                                    val tFill0 = System.nanoTime()
                                    val respStr = UiDispatch.safeGet(TAG, "processRawToP010StridedBuf", null) {
                                        onBeginVulkanYield(yieldQuietMs)
                                        try {
                                            NativeBridge.processRawToP010StridedBuf(
                                                f.buffer, radJson, shot.recipeJson,
                                                yBuf, yOff, yStride, uvBuf, uvOff, uvStride
                                            )
                                        } finally {
                                            onEndVulkanYield()
                                        }
                                    }
                                    p010Us += (System.nanoTime() - tFill0) / 1000L
                                    val parsed = respStr?.let { try { JSONObject(it) } catch (_: Exception) { null } }
                                    p010Json = parsed
                                    parsed?.optBoolean("ok", false) == true
                                }
                                if (!directRes.directUnsupported) {
                                    encRes = directRes
                                    p010Json?.let {
                                        finalOutW = it.optInt("width", checkW)
                                        finalOutH = it.optInt("height", checkH)
                                    }
                                } else {
                                    val p010Bytes = (wEven.toLong() * hEven.toLong() + (wEven / 2).toLong() * (hEven / 2).toLong() * 2L) * 2L
                                    val p010Pair = if (p010Bytes in 1L..(96L * 1024 * 1024)) borrowP010Buffer(p010Bytes.toInt()) else null
                                    val p010Buf = p010Pair?.first
                                    val p010Gen = p010Pair?.second ?: -1
                                    try {
                                        val tP010 = System.nanoTime()
                                        val p010RespStr = p010Buf?.let { buf ->
                                            UiDispatch.safeGet(TAG, "processRawToP010Buf", null) {
                                                onBeginVulkanYield(yieldQuietMs)
                                                try {
                                                    NativeBridge.processRawToP010Buf(f.buffer, radJson, shot.recipeJson, buf.buffer)
                                                } finally {
                                                    onEndVulkanYield()
                                                }
                                            }
                                        }
                                        p010Us += (System.nanoTime() - tP010) / 1000L
                                        val parsed = p010RespStr?.let { try { JSONObject(it) } catch (_: Exception) { null } }
                                        p010Json = parsed
                                        if (p010Buf != null && parsed?.optBoolean("ok", false) == true) {
                                            val outW = parsed.optInt("width", checkW)
                                            val outH = parsed.optInt("height", checkH)
                                            finalOutW = outW
                                            finalOutH = outH
                                            if ((outW != checkW || outH != checkH) && !HeicHwEncoder.supportsEncodedSize(outW, outH)) {
                                                heicFallbackReason = "HEIC 编码器不支持尺寸 ${outW}x${outH}"
                                            } else {
                                                encRes = HeicHwEncoder.encodeP010BufferToFd(
                                                    p010Buf.buffer, outW, outH, pfd, quality = 92,
                                                    wideGamutP3 = true, orientationHintDeg = 0, keepWarm = true,
                                                    radiometryJson = radJson
                                                )
                                            }
                                        } else {
                                            heicFallbackReason = parsed?.optString("error")?.takeIf { it.isNotEmpty() } ?: "P010 缓冲输出失败"
                                        }
                                    } finally {
                                        p010Buf?.let { returnP010Buffer(it, p010Gen) }
                                    }
                                }
                            }
                        } catch (t: Throwable) {
                            heicFallbackReason = t.message ?: t.javaClass.simpleName
                            HeicHwEncoder.releaseWarmCodec()
                        }
                        val okEnc = encRes
                        val okP010 = p010Json
                        if (okEnc != null && okEnc.ok && okP010 != null) {
                            val tPubHeic = if (prof != null) System.nanoTime() else 0L
                            val clear = ContentValues().apply {
                                put(MediaStore.MediaColumns.IS_PENDING, 0)
                                put(MediaStore.Images.Media.DATE_TAKEN, captureEpochMs)
                                if (finalOutW != checkW || finalOutH != checkH) {
                                    put(MediaStore.MediaColumns.WIDTH, finalOutW)
                                    put(MediaStore.MediaColumns.HEIGHT, finalOutH)
                                }
                            }
                            val heicPubRows = UiDispatch.safeGet(TAG, "publish heic", 0) {
                                context.contentResolver.update(heicUri, clear, null, null)
                            }
                            if (tPubHeic > 0L) msPublishUs = (System.nanoTime() - tPubHeic) / 1000L
                            if (heicPubRows <= 0) {
                                heicFallbackReason = "HEIC MediaStore 发布失败 (IS_PENDING 未清除)"
                                try { context.contentResolver.delete(heicUri, null, null) } catch (_: Exception) {}
                                Log.w(TAG, "$heicFallbackReason, falling back to JPG")
                            } else {
                                // Release RAW buffers & develop permits strictly after HEIC publish succeeded
                                // (if heicPubRows <= 0 falls through to JPG, shot.paired & permits must remain intact!).
                                recycleRawBuffersOnce()
                                if (heavySr2xHeld) { burstCtrl.releaseHeavySr2xPermit(); heavySr2xHeld = false }
                                if (permitHeld) { burstCtrl.releasePermit(); permitHeld = false }
                                val appliedLut = okP010.optString("appliedLut").ifBlank { "Neutral" }
                                val appliedDrt = okP010.optString("appliedDrt").ifBlank { "Standard" }
                                val heicBaseEv = okP010.optDouble("baseEv", 0.0)
                                val heicEncUs = okEnc.elapsedMs * 1000L
                                // Preserve native `timings` (including `gpu_pass_us` and `iq_diag`!) verbatim!
                                val rustTimings = okP010.optJSONObject("timings")?.let { JSONObject(it.toString()) } ?: JSONObject()
                                val p010PackUs = rustTimings.optLong("jpeg_encode_us", 0L).coerceAtLeast(0L)
                                rustTimings.put("backend", "heic_hw")
                                    .put("p010_pack_us", p010PackUs)
                                    .put("heic_init_ms", okEnc.initMs)
                                    .put("heic_copy_ms", okEnc.copyMs)
                                    .put("heic_hw_ms", okEnc.hwEncodeMs)
                                    .put("heic_mux_ms", okEnc.muxMs)
                                    .put("heic_reuse", okEnc.reuseMode)
                                    .put("heic_copy_path", okEnc.copyPath)
                                    .put("heic_stride", okEnc.strideBytes)
                                    .put("heic_slice_h", okEnc.sliceH)
                                    .put("total_us", p010Us + heicEncUs)
                                    .put("jpeg_encode_us", heicEncUs)
                                    .put("jpeg_bytes", okEnc.bytes)
                                    .put("frames_merged", 1)
                                val j = JSONObject().put("ok", true).put("format", "heic").put("bitDepth", okEnc.bitDepth)
                                    .put("codec", okEnc.codecName).put("hwEncoder", okEnc.isHardware)
                                    .put("lut", appliedLut).put("drt", appliedDrt).put("baseEv", heicBaseEv)
                                    .put("out_w", finalOutW).put("out_h", finalOutH)
                                    .put("timings", rustTimings)
                                okP010.optJSONObject("gpu_pass_us")?.let { j.put("gpu_pass_us", it) }
                                okP010.optJSONObject("iq_diag")?.let { j.put("iq_diag", it) }
                                val jStr = j.toString()
                                outcomeDelivered = true
                                succeeded = false
                                shot.onDone(CaptureOutcome(jStr, heicUri, null, "DCIM/Rawstock/$base.heic"))
                                val heicEndNs = System.nanoTime()
                                val heicHwMs = rustTimings.optDouble("gpu_hw_pass_us", -1.0) / 1000.0
                                val heicThrottleRatio = if (heicHwMs > 0.0) {
                                    val heicVariant = extractWorkloadVariant(shot.mode, j)
                                    ThermalHeadroomCache.recordShotThermalTelemetry(
                                        shot.mode, heicHwMs, readStickyBatteryTempC(),
                                        recordBurstEvent = true, workloadVariant = heicVariant
                                    )
                                } else Double.NaN
                                if (prof != null && prof.isCollecting()) {
                                    midPowerFuture?.cancel(false)
                                    val heicJniMs = (p010Us / 1000.0) + okEnc.elapsedMs.toDouble()
                                    deferredHeicProfile = {
                                        recordShotProfile(prof, shot, jStr, msInsertUs, msInsertBgUs, radJsonUs, heicJniMs, msPublishUs, heicEndNs, midPowerSamples, heicThrottleRatio)
                                    }
                                }
                                return
                            }
                        } else {
                            heicFallbackReason = heicFallbackReason
                                ?: okP010?.optString("error")?.takeIf { it.isNotEmpty() }
                                ?: okEnc?.error
                                ?: "HEIC 硬件编码失败"
                            HeicHwEncoder.releaseWarmCodec()
                            try { context.contentResolver.delete(heicUri, null, null) } catch (_: Exception) {}
                            Log.w(TAG, "HW HEIC encode failed ($heicFallbackReason), falling back to JPG")
                        }
                    }
                }
            }

            // Acquire pre-inserted or freshly inserted MediaStore FDs for JPEG (+ optional DNG)
            val tWaitJpg = if (prof != null) System.nanoTime() else 0L
            val preMedia = try { shot.preInsertedMedia?.get() } catch (_: Throwable) { null }
            shot.preInsertedMedia = null
            if (preMedia?.jpgUri != null && preMedia.jpgPfd != null) {
                captureEpochMs = preMedia.captureEpochMs
                base = preMedia.base
                jpgUri = preMedia.jpgUri
                jpgPfd = preMedia.jpgPfd
                dngUri = preMedia.dngUri
                dngPfd = preMedia.dngPfd
                msInsertUs = if (tWaitJpg > 0L) (System.nanoTime() - tWaitJpg) / 1000L else 0L
                msInsertBgUs = preMedia.insertUs
            } else {
                // Clean up any unused pre-inserted HEIC pending row / PFD when falling back or skipping to JPG!
                preMedia?.let { deletePreInsertedMedia(it) }
                jpgUri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.jpg")
                    put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                    put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                    put(MediaStore.Images.Media.ORIENTATION, jpgRot)
                    put(MediaStore.Images.Media.DATE_TAKEN, captureEpochMs)
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }) ?: run { statusJson = "{\"ok\":false,\"error\":\"MediaStore insert failed\"}"; return }
                jpgPfd = context.contentResolver.openFileDescriptor(jpgUri!!, "w")
                    ?: run { statusJson = "{\"ok\":false,\"error\":\"openFileDescriptor failed\"}"; return }
                if (shot.saveDng) {
                    dngUri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, "$base.dng")
                        put(MediaStore.MediaColumns.MIME_TYPE, "image/x-adobe-dng")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Rawstock")
                        put(MediaStore.Images.Media.DATE_TAKEN, captureEpochMs)
                        put(MediaStore.MediaColumns.IS_PENDING, 1)
                    })
                    dngPfd = dngUri?.let { context.contentResolver.openFileDescriptor(it, "w") }
                    if (dngPfd == null) {
                        dngUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Exception) {} }
                        dngUri = null
                    }
                }
                if (tIns0 > 0L) msInsertUs = (System.nanoTime() - tIns0) / 1000L
            }

            val tRad0 = if (prof != null) System.nanoTime() else 0L
            val incSess = shot.alignSession
            if (incSess != null) {
                // Wait strictly for all incremental pushBurstAlignFrame() calls on alignExec to finish;
                // NEVER swallow interruption/execution errors or allow an incomplete burst into JNI!
                val waitErr = try {
                    shot.alignBarrierFuture?.get(15_000L, TimeUnit.MILLISECONDS)
                    null
                } catch (t: Throwable) {
                    if (t is InterruptedException) Thread.currentThread().interrupt()
                    t.message ?: t.javaClass.simpleName
                }
                val pushed = incSess.pushedCount.get()
                val expectedPushed = shot.alignEnqueuedCount.coerceAtLeast(1)
                if (waitErr != null || incSess.failed.get() || pushed <= 0 || pushed < expectedPushed) {
                    val detail = waitErr ?: incSess.firstPushError ?: "多帧增量对齐不完整 ($pushed/$expectedPushed)"
                    throw IllegalStateException(detail)
                }
                if (!incSess.consumed.compareAndSet(false, true)) {
                    throw IllegalStateException("多帧会话已释放")
                }
                val tj0 = if (prof != null) System.nanoTime() else 0L
                onBeginVulkanYield(yieldQuietMs)
                statusJson = try {
                    var dngFd = -1
                    val jpgFd: Int
                    try {
                        dngFd = dngPfd?.let { dngDetached = true; it.detachFd() } ?: -1
                        jpgFd = jpgPfd!!.let { jpgDetached = true; it.detachFd() }
                    } catch (e: Exception) {
                        if (dngFd >= 0) {
                            try { android.os.ParcelFileDescriptor.adoptFd(dngFd).close() } catch (_: Exception) {}
                        }
                        try { destroyAlignSessionFn(incSess.handle) } catch (_: Throwable) {}
                        incSess.freedSynchronously.set(true)
                        throw e
                    }
                    try {
                        NativeBridge.processRawBurstSessionFd(incSess.handle, shot.recipeJson, dngFd, jpgFd).also {
                            if (tj0 > 0L) jniTotalMs = (System.nanoTime() - tj0) / 1_000_000.0
                        }
                    } finally {
                        incSess.freedSynchronously.set(true)
                    }
                } finally {
                    onEndVulkanYield()
                }
            } else if (shot.paired.size == 1) {
                val p0 = shot.paired[0]
                val f = p0.frame
                val radJson = RadiometryBuilder.buildJson(
                    ch, shot.lens, f.width, f.height, f.rowStride, p0.result, shot.vfQuantiles,
                    shot.paeSolution, shot.meta, shot.halZoom, shot.totalZoom, shot.iszActive, shot.remosaicActive,
                    p0.result, keyIsz, keyRemosaic, vendorTrials::readBackVendorResult, diagRecorder,
                    captureEpochMs = captureEpochMs,
                    vfGrid16x12 = shot.vfGrid16x12,
                    vfRgb16x12 = shot.vfRgb16x12,
                    vfSnapAgeMs = shot.vfSnapAgeMs,
                    vfPayloadAgeMs = shot.vfPayloadAgeMs,
                    vfSensorTsValid = shot.vfSensorTsValid,
                    backlitPushActive = shot.backlitPushEligible && (p0.tag?.isBase != false),
                    unpushedBaseExpNs = shot.unpushedBaseExpNs,
                    unpushedBaseIso = shot.unpushedBaseIso,
                    unpushedBaseBoost = shot.unpushedBaseBoost,
                    isShortFrame = (p0.tag?.isBase == false),
                    keyIdealRaw = keyIdealRaw,
                    onRawBitDepthExceeded = { wl -> onRawBitDepthExceeded(shot.lens.logicalId, wl) },
                    onObservedDynWhiteLevel = { wl ->
                        onObservedStillWhiteLevel(
                            shot.lens.logicalId,
                            shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" },
                            wl
                        )
                    }
                )
                if (tRad0 > 0L) radJsonUs = (System.nanoTime() - tRad0) / 1000L
                val tj0 = if (prof != null) System.nanoTime() else 0L
                onBeginVulkanYield(yieldQuietMs)
                statusJson = try {
                    var dngFd = -1
                    val jpgFd: Int
                    try {
                        dngFd = dngPfd?.let { dngDetached = true; it.detachFd() } ?: -1
                        jpgFd = jpgPfd!!.let { jpgDetached = true; it.detachFd() }
                    } catch (e: Exception) {
                        if (dngFd >= 0) {
                            try { android.os.ParcelFileDescriptor.adoptFd(dngFd).close() } catch (_: Exception) {}
                        }
                        throw e
                    }
                    NativeBridge.processRawCaptureFd(f.buffer, radJson, shot.recipeJson, dngFd, jpgFd).also {
                        if (tj0 > 0L) jniTotalMs = (System.nanoTime() - tj0) / 1_000_000.0
                    }
                } finally {
                    onEndVulkanYield()
                }
            } else {
                // Non-incremental fallback burst path (e.g. if BurstAlignSession creation failed)
                val diagIdx = shot.paired.indices.maxByOrNull { idx ->
                    val r = shot.paired[idx].result
                    val e = (r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: shot.meta.previewExpNs).toDouble()
                    val iso = (r.get(CaptureResult.SENSOR_SENSITIVITY) ?: shot.meta.previewIso).toDouble()
                    e * iso
                } ?: 0
                val baseRes = shot.paired[diagIdx].result
                val baseExpMid = (baseRes.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 2L
                val anchorTs = (baseRes.get(CaptureResult.SENSOR_TIMESTAMP) ?: shot.paired[diagIdx].frame.timestampNs) + baseExpMid
                val allLackHalOis = shot.paired.all { it.result.get(CaptureResult.STATISTICS_OIS_SAMPLES).isNullOrEmpty() }
                val useGyroSeed = shot.gyroSeedEnabled && !shot.lens.supportsOisStab && !shot.lens.supportsOisData &&
                    allLackHalOis && shot.lens.timestampIsRealtime && gyroTracker.hasGyro()
                val isFront = shot.lens.facing == CameraCharacteristics.LENS_FACING_FRONT
                val physSize = if (useGyroSeed) ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) else null
                val rads = Array(shot.paired.size) { i ->
                    val p = shot.paired[i]
                    val f = p.frame
                    val gyroSeed = if (useGyroSeed && physSize != null && i != diagIdx) {
                        val fExpMid = (p.result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 2L
                        val fTs = (p.result.get(CaptureResult.SENSOR_TIMESTAMP) ?: f.timestampNs) + fExpMid
                        gyroTracker.estimatePixelShift(
                            anchorTs, fTs, shot.lens.focalMm, physSize.width, physSize.height,
                            f.width, f.height, shot.lens.sensorOrientation, isFrontCamera = isFront
                        )
                    } else null
                    val isShort = (p.tag?.isBase == false)
                    RadiometryBuilder.buildJson(
                        ch, shot.lens, f.width, f.height, f.rowStride, p.result,
                        if (i == diagIdx) shot.vfQuantiles else null,
                        shot.paeSolution, shot.meta, shot.halZoom, shot.totalZoom, shot.iszActive, shot.remosaicActive,
                        baseRes, keyIsz, keyRemosaic, vendorTrials::readBackVendorResult,
                        if (i == diagIdx) diagRecorder else null,
                        gyroSeedShift = gyroSeed,
                        captureEpochMs = captureEpochMs,
                        minimalBurstFrame = (i != diagIdx),
                        vfGrid16x12 = if (i == diagIdx) shot.vfGrid16x12 else null,
                        vfRgb16x12 = if (i == diagIdx) shot.vfRgb16x12 else null,
                        vfSnapAgeMs = if (i == diagIdx) shot.vfSnapAgeMs else -1,
                        vfPayloadAgeMs = if (i == diagIdx) shot.vfPayloadAgeMs else -1,
                        vfSensorTsValid = if (i == diagIdx) shot.vfSensorTsValid else false,
                        backlitPushActive = shot.backlitPushEligible && !isShort,
                        unpushedBaseExpNs = shot.unpushedBaseExpNs,
                        unpushedBaseIso = shot.unpushedBaseIso,
                        unpushedBaseBoost = shot.unpushedBaseBoost,
                        isShortFrame = isShort,
                        keyIdealRaw = keyIdealRaw,
                        onRawBitDepthExceeded = { wl -> onRawBitDepthExceeded(shot.lens.logicalId, wl) },
                        onObservedDynWhiteLevel = { wl ->
                            onObservedStillWhiteLevel(
                                shot.lens.logicalId,
                                shot.meta.hwHdrKey.takeIf { shot.meta.hwHdrActive && it != "none" },
                                wl
                            )
                        }
                    )
                }
                if (tRad0 > 0L) radJsonUs = (System.nanoTime() - tRad0) / 1000L
                val bufs = Array(shot.paired.size) { shot.paired[it].frame.buffer }
                val tj0 = if (prof != null) System.nanoTime() else 0L
                onBeginVulkanYield(yieldQuietMs)
                statusJson = try {
                    var dngFd = -1
                    val jpgFd: Int
                    try {
                        dngFd = dngPfd?.let { dngDetached = true; it.detachFd() } ?: -1
                        jpgFd = jpgPfd!!.let { jpgDetached = true; it.detachFd() }
                    } catch (e: Exception) {
                        if (dngFd >= 0) {
                            try { android.os.ParcelFileDescriptor.adoptFd(dngFd).close() } catch (_: Exception) {}
                        }
                        throw e
                    }
                    NativeBridge.processRawBurstFd(bufs, rads, shot.recipeJson, dngFd, jpgFd).also {
                        if (tj0 > 0L) jniTotalMs = (System.nanoTime() - tj0) / 1_000_000.0
                    }
                } finally {
                    onEndVulkanYield()
                }
            }
            succeeded = try { JSONObject(statusJson).optBoolean("ok", false) } catch (_: Exception) { false }
            if (succeeded) {
                try {
                    val parsedOk = JSONObject(statusJson)
                    val hwUs = parsedOk.optJSONObject("timings")?.optDouble("gpu_hw_pass_us", -1.0) ?: -1.0
                    if (hwUs > 0.0) {
                        val variant = extractWorkloadVariant(shot.mode, parsedOk)
                        shotThrottleRatio = ThermalHeadroomCache.recordShotThermalTelemetry(
                            shot.mode, hwUs / 1000.0, readStickyBatteryTempC(),
                            recordBurstEvent = true, workloadVariant = variant
                        )
                    }
                } catch (_: Exception) {}
            }
            if (succeeded && heicFallbackReason != null) {
                statusJson = try {
                    JSONObject(statusJson).put("fallbackReason", heicFallbackReason).toString()
                } catch (_: Exception) { statusJson }
            }
            display = if (dngUri != null) "DCIM/Rawstock/$base.{dng,jpg}" else "DCIM/Rawstock/$base.jpg"
        } catch (e: Exception) {
            succeeded = false
            statusJson = JSONObject().put("ok", false).put("error", e.message ?: e.javaClass.simpleName).toString()
        } finally {
            midPowerFuture?.cancel(false)
            cleanupPreInsertedMediaAsync(shot)
            if (!jpgDetached) { try { jpgPfd?.close() } catch (_: Exception) {} }
            if (!dngDetached) { try { dngPfd?.close() } catch (_: Exception) {} }
            if (succeeded) {
                // Recycle raw buffers & release develop/heavy permits BEFORE MediaStore IS_PENDING Binder IPC
                // so a queued next shot enters GPU/CPU develop immediately while this shot publishes!
                recycleRawBuffersOnce()
                if (heavySr2xHeld) { burstCtrl.releaseHeavySr2xPermit(); heavySr2xHeld = false }
                if (permitHeld) { burstCtrl.releasePermit(); permitHeld = false }
                val tPub0 = if (prof != null) System.nanoTime() else 0L
                val clear = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                val jpgPubRows = jpgUri?.let {
                    UiDispatch.safeGet(TAG, "publish jpg", 0) { context.contentResolver.update(it, clear, null, null) }
                } ?: 0
                if (tPub0 > 0L) msPublishUs = (System.nanoTime() - tPub0) / 1000L
                if (jpgPubRows <= 0) {
                    succeeded = false
                    statusJson = JSONObject().put("ok", false).put("error", "MediaStore 发布失败 (IS_PENDING 未清除)").toString()
                    jpgUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Exception) {} }
                    dngUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Exception) {} }
                    try {
                        if (!outcomeDelivered) {
                            outcomeDelivered = true
                            shot.onDone(CaptureOutcome(statusJson, null, null, ""))
                        }
                    } finally {
                        recycleRawBuffersOnce()
                        if (heavySr2xHeld) { burstCtrl.releaseHeavySr2xPermit(); heavySr2xHeld = false }
                        if (permitHeld) { burstCtrl.releasePermit(); permitHeld = false }
                        destroyIncrementalAlignSessionAsync(
                            shot.alignSession,
                            shot.alignBarrierFuture,
                            shot.takeAdmissionToken()
                        )
                    }
                } else {
                    // Publish DNG asynchronously on rawstock-ms-io so onDone fires immediately after jpgUri is visible!
                    val pendingDng = dngUri
                    if (pendingDng != null) {
                        val pubDngTask = Runnable {
                            val rows = UiDispatch.safeGet(TAG, "publish dng async", 0) {
                                context.contentResolver.update(
                                    pendingDng,
                                    ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                                    null, null
                                )
                            }
                            if (rows <= 0) {
                                try { context.contentResolver.delete(pendingDng, null, null) } catch (_: Exception) {}
                            }
                        }
                        val queued = if (!msIoExec.isShutdown) {
                            try { msIoExec.execute(pubDngTask); true } catch (_: Throwable) { false }
                        } else false
                        if (!queued) pubDngTask.run()
                    }
                    val endNs = System.nanoTime()
                    try {
                        if (!outcomeDelivered) {
                            outcomeDelivered = true
                            shot.onDone(CaptureOutcome(statusJson, jpgUri, dngUri, display))
                        }
                    } finally {
                        recycleRawBuffersOnce()
                        if (heavySr2xHeld) { burstCtrl.releaseHeavySr2xPermit(); heavySr2xHeld = false }
                        if (permitHeld) { burstCtrl.releasePermit(); permitHeld = false }
                        destroyIncrementalAlignSessionAsync(
                            shot.alignSession,
                            shot.alignBarrierFuture,
                            shot.takeAdmissionToken()
                        )
                    }
                    if (prof != null && prof.isCollecting()) {
                        recordShotProfile(prof, shot, statusJson, msInsertUs, msInsertBgUs, radJsonUs, jniTotalMs, msPublishUs, endNs, midPowerSamples, shotThrottleRatio)
                    }
                }
            } else {
                jpgUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Throwable) {} }
                dngUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Throwable) {} }
                try {
                    if (modeEnum == CaptureMode.DIAG) {
                        if (deferredHeicProfile == null) shot.onDiagFrame?.invoke(null)
                    } else if (!outcomeDelivered) {
                        outcomeDelivered = true
                        shot.onDone(CaptureOutcome(statusJson, null, null, ""))
                    }
                } finally {
                    recycleShotBuffersIfOwned(shot, poolGen)
                    if (heavySr2xHeld) { burstCtrl.releaseHeavySr2xPermit(); heavySr2xHeld = false }
                    if (permitHeld) { burstCtrl.releasePermit(); permitHeld = false }
                    destroyIncrementalAlignSessionAsync(
                        shot.alignSession,
                        shot.alignBarrierFuture,
                        shot.takeAdmissionToken()
                    )
                }
                deferredHeicProfile?.invoke()
            }
        }
    }

    private fun recordShotProfile(
        prof: HardwareProfiler,
        shot: ActiveBurst,
        statusJson: String,
        msInsertUs: Long,
        msInsertBgUs: Long,
        radJsonUs: Long,
        jniTotalMs: Double,
        msPublishUs: Long,
        endNs: Long,
        midPowerSamples: List<Pair<Long, Double>> = emptyList(),
        shotThrottleRatio: Double = Double.NaN
    ) {
        UiDispatch.safeCall(TAG, "recordShotProfile") {
            val shotPreHw = shot.preHwRef?.get()
            val e2eMs = if (shot.tapNs > 0L) (endNs - shot.tapNs) / 1_000_000.0 else 0.0
            val (pb, pc) = burstCtrl.poolStats()
            val postHw = prof.readHardwareSnapshot(
                includeThermalZones = false, rawPoolBytes = pb, rawPoolCount = pc,
                p010PoolBytes = getP010PoolBytes(), rawPoolNativeCount = burstCtrl.poolNativeCount(),
                callerKey = "postHw"
            )
            val prePwr = shotPreHw?.optJSONObject("battery")?.optDouble("powerMw", Double.NaN) ?: Double.NaN
            val postPwr = postHw.optJSONObject("battery")?.optDouble("powerMw", Double.NaN) ?: Double.NaN
            val preTemp = shotPreHw?.optJSONObject("battery")?.optDouble("tempC", Double.NaN) ?: Double.NaN
            val postTemp = postHw.optJSONObject("battery")?.optDouble("tempC", Double.NaN) ?: Double.NaN
            // Trapezoidal numerical integration across [prePwr @ tapNs, ...350 ms midSamples..., postPwr @ endNs].
            val pwrPoints = ArrayList<Pair<Long, Double>>(midPowerSamples.size + 2)
            if (shot.tapNs > 0L && prePwr.isFinite() && prePwr > 0.0) pwrPoints.add(shot.tapNs to prePwr)
            for (s in midPowerSamples) {
                if (s.second.isFinite() && s.second > 0.0 && (shot.tapNs <= 0L || s.first in shot.tapNs..endNs)) {
                    pwrPoints.add(s)
                }
            }
            if (endNs > 0L && postPwr.isFinite() && postPwr > 0.0) pwrPoints.add(endNs to postPwr)
            pwrPoints.sortBy { it.first }
            val powerSamplesCount = pwrPoints.size
            val peakPwr = pwrPoints.maxOfOrNull { it.second } ?: Double.NaN
            var trapEnergyMj = Double.NaN
            var avgPwr = when {
                prePwr.isFinite() && postPwr.isFinite() -> (prePwr + postPwr) * 0.5
                postPwr.isFinite() -> postPwr; prePwr.isFinite() -> prePwr; else -> Double.NaN
            }
            if (pwrPoints.size >= 2 && shot.tapNs > 0L && endNs > shot.tapNs) {
                var eSum = 0.0
                var tSpanSec = 0.0
                for (i in 0 until pwrPoints.lastIndex) {
                    val dtSec = (pwrPoints[i + 1].first - pwrPoints[i].first) / 1e9
                    if (dtSec > 0.0) {
                        eSum += 0.5 * (pwrPoints[i].second + pwrPoints[i + 1].second) * dtSec
                        tSpanSec += dtSec
                    }
                }
                if (tSpanSec > 0.0) {
                    avgPwr = eSum / tSpanSec
                    trapEnergyMj = avgPwr * (e2eMs / 1000.0)
                }
            } else if (avgPwr.isFinite() && e2eMs > 0.0) {
                trapEnergyMj = avgPwr * (e2eMs / 1000.0)
            }
            val preRss = shotPreHw?.optJSONObject("memory")?.optJSONObject("procStatus")?.optLong("vmRssKb", -1L) ?: -1L
            val postRss = postHw.optJSONObject("memory")?.optJSONObject("procStatus")?.optLong("vmRssKb", -1L) ?: -1L
            val parsedRoot = try { JSONObject(statusJson) } catch (_: Exception) { null }
            val rt = parsedRoot?.optJSONObject("timings")
            val workloadVariant = extractWorkloadVariant(shot.mode, parsedRoot)
            if (postTemp.isFinite()) {
                // Burst event already recorded once when JNI succeeded; update battery temp only (no double-count!).
                ThermalHeadroomCache.recordShotThermalTelemetry(
                    shot.mode, Double.NaN, postTemp,
                    recordBurstEvent = false, workloadVariant = workloadVariant
                )
            }
            val gpuThrottleRatio = if (shotThrottleRatio.isFinite() && shotThrottleRatio > 0.0) {
                shotThrottleRatio
            } else {
                ThermalHeadroomCache.latestGpuThrottleRatio()
            }
            // T1-10 / PROF-01: Preserve native `gpu_pass_us` and `iq_diag` in BOTH JPEG and HEIC shot traces!
            val gpuPassUs = rt?.optJSONObject("gpu_pass_us") ?: parsedRoot?.optJSONObject("gpu_pass_us")
            val iqDiag = rt?.optJSONObject("iq_diag") ?: parsedRoot?.optJSONObject("iq_diag")
            val trace = JSONObject().apply {
                put("tsUtc", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date()))
                prof.tagShotTrace(this)
                put("mode", shot.mode); put("workloadVariant", workloadVariant); put("lensId", shot.lens.logicalId); put("lensLabel", shot.lens.label)
                put("meteringMode", shot.meta.meteringMode)
                if (shot.activeFpsRangeStr.isNotEmpty()) put("activeFpsRange", shot.activeFpsRangeStr)
                if (shot.appliedFpsRangeStr.isNotEmpty()) put("appliedFpsRange", shot.appliedFpsRangeStr)
                put("zslDisabled", shot.zslDisabled)
                put("prefer60Fps", shot.prefer60FpsSnap)
                put("exposureFpsThrottled", shot.exposureFpsThrottledSnap)
                put("thermalFpsThrottled", shot.thermalFpsThrottledSnap)
                put("effectiveFps", shot.effectiveFpsSnap)
                if (shot.previewSizeStr.isNotEmpty()) put("previewSize", shot.previewSizeStr)
                if (shot.thermalHeadroom10sSnap.isFinite()) {
                    put("thermalHeadroom10sAtShot", Math.round(shot.thermalHeadroom10sSnap * 1000.0) / 1000.0)
                }
                if (shot.captureAeMode.isNotEmpty()) put("captureAeMode", shot.captureAeMode)
                if (shot.aeSource.isNotEmpty()) put("aeSource", shot.aeSource)
                put("evOffset", shot.meta.evOffset)
                put("aeOffReason", shot.aeOffReason)
                if (shot.afStartState.isNotEmpty()) put("afStartState", shot.afStartState)
                if (shot.afLockPath.isNotEmpty()) put("afLockPath", shot.afLockPath)
                if (gpuThrottleRatio.isFinite() && gpuThrottleRatio > 0.0) {
                    put("gpuThrottleRatio", Math.round(gpuThrottleRatio * 1000.0) / 1000.0)
                }
                if (shot.awbMode.isNotEmpty()) put("awbMode", shot.awbMode)
                put("fdOn", shot.fdOn)
                put("fdMode", shot.fdMode)
                put("subjectFocusMode", shot.subjectFocusMode)
                put("hasAfRects", shot.hasAfRects)
                put("hasAeRects", shot.hasAeRects)
                put("vfSnapAgeMs", shot.vfSnapAgeMs)
                put("vfPayloadAgeMs", shot.vfPayloadAgeMs)
                put("vfSensorTsValid", shot.vfSensorTsValid)
                if (shot.vfSelectBranch.isNotEmpty()) put("vfSelectBranch", shot.vfSelectBranch)
                put("loficConfigured", shot.loficConfigured)
                put("loficGt10Verified", shot.loficGt10Verified)
                put("loficZeroClipFresh", shot.loficZeroClipFresh)
                put("backlitPushEligible", shot.backlitPushEligible)
                if (shot.backlitPushInhibitReason.isNotEmpty()) put("backlitPushInhibitReason", shot.backlitPushInhibitReason)
                if (shot.backlitPushRequestedEv > 0f) {
                    put("backlitPushRequestedEv", Math.round(shot.backlitPushRequestedEv * 1000.0) / 1000.0)
                }
                if (shot.unpushedBaseExpNs > 0L) {
                    put("unpushedExpNs", shot.unpushedBaseExpNs)
                    put("unpushedIso", shot.unpushedBaseIso)
                }
                // Audit #2 P1-R2-2: Map Rust's `iqDiag.ref_idx` through the EXACT native
                // enqueue order (`shot.alignEnqueuedPairs` for incremental sessions where pre-base shorts
                // were deferred!) and require verified measured exposure/ISO/boost before crediting gain!
                val selRefIdx = iqDiag?.optInt("ref_idx", -1) ?: -1
                val nativeOrderedPairs = if (shot.alignSession != null && shot.alignEnqueuedPairs.isNotEmpty()) {
                    shot.alignEnqueuedPairs
                } else {
                    shot.paired
                }
                val selRefPair = if (selRefIdx in nativeOrderedPairs.indices) nativeOrderedPairs[selRefIdx] else null
                val selRefRes = selRefPair?.result ?: shot.baseAnchorResult
                val selRefIsShort = (selRefPair?.tag?.isBase == false)
                val measExpNs = selRefRes?.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                val measIso = selRefRes?.get(CaptureResult.SENSOR_SENSITIVITY)
                val measBoost = selRefRes?.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)
                val boostOk = !shot.lens.supportsPostRawBoost || measBoost != null
                val actualBaseExpNs = measExpNs ?: 0L
                val actualBaseIso = measIso ?: 0
                val actualBaseBoost = (measBoost ?: 100).coerceAtLeast(100)
                if (actualBaseExpNs > 0L) {
                    put("appliedBaseExpNs", actualBaseExpNs)
                    put("appliedBaseIso", actualBaseIso)
                    put("appliedBaseBoost", actualBaseBoost)
                    put("appliedBaseMeasuredValid", measIso != null && measIso > 0 && boostOk)
                    if (shot.backlitPushEligible && !selRefIsShort && measIso != null && measIso > 0 && boostOk &&
                        shot.unpushedBaseExpNs > 0L && shot.unpushedBaseIso > 0 &&
                        actualBaseExpNs > shot.unpushedBaseExpNs &&
                        actualBaseIso == shot.unpushedBaseIso &&
                        actualBaseBoost == shot.unpushedBaseBoost.coerceAtLeast(100)
                    ) {
                        val achEv = kotlin.math.ln(actualBaseExpNs.toDouble() / shot.unpushedBaseExpNs.toDouble()) / kotlin.math.ln(2.0)
                        put("backlitPushAchievedShutterEv", Math.round(achEv * 1000.0) / 1000.0)
                    }
                }
                if (shot.meta.afWaitMs > 0L) put("afWaitMs", shot.meta.afWaitMs)
                put("afConverged", shot.meta.afConverged)
                shot.degradationReason?.let { put("degradationReason", it) }
                shot.alignSession?.let { put("incrementalAlignPushUs", it.totalPushUs) }
                if (shot.reqPreviewFrameNum >= 0L && shot.captureStartedFrameNum >= shot.reqPreviewFrameNum) {
                    put("stillFrameDelta", shot.captureStartedFrameNum - shot.reqPreviewFrameNum)
                }
                if (shot.reqPreviewSensorTsNs > 0L && shot.captureStartedSensorTsNs >= shot.reqPreviewSensorTsNs) {
                    put("stillSensorTsDeltaMs", Math.round((shot.captureStartedSensorTsNs - shot.reqPreviewSensorTsNs) / 1e4) / 100.0)
                }
                if (shot.captureStartedSensorTsNs > 0L && shot.firstImgSensorTsNs > 0L) {
                    put("firstImgSensorTsDeltaMs", Math.round((shot.firstImgSensorTsNs - shot.captureStartedSensorTsNs) / 1e4) / 100.0)
                }
                put("rawSize", "${shot.lens.rawSize.width}x${shot.lens.rawSize.height}"); put("frames", shot.paired.size)
                put("saveDng", shot.saveDng); put("hwHdr", shot.meta.hwHdrKind); put("iszActive", shot.iszActive)
                put("halZoom", shot.halZoom.toDouble()); put("totalZoom", shot.totalZoom.toDouble())
                put("remosaicActive", shot.remosaicActive); put("paeMode", PaeProfile.badge(shot.meta.paeMode))
                shot.paeSolution?.let {
                    put("ettrActive", it.ettrActive); put("ettrShiftEv", Math.round(it.ettrShiftEv * 100.0) / 100.0)
                    put("paeEvSavedStops", Math.round(it.evSavedStops * 100.0) / 100.0)
                    put("appliedExpNs", it.shutterNs); put("appliedIso", it.iso)
                }
                put("shutterTapToReqMs", if (shot.tapNs > 0L && shot.reqSubNs >= shot.tapNs) Math.round((shot.reqSubNs - shot.tapNs) / 1e4) / 100.0 else -1.0)
                put("reqToStartMs", if (shot.reqSubNs > 0L && shot.captureStartedNs >= shot.reqSubNs) Math.round((shot.captureStartedNs - shot.reqSubNs) / 1e4) / 100.0 else -1.0)
                put("startToFirstFrameMs", if (shot.captureStartedNs > 0L && shot.firstFrameNs >= shot.captureStartedNs) Math.round((shot.firstFrameNs - shot.captureStartedNs) / 1e4) / 100.0 else -1.0)
                put("reqToFirstFrameMs", if (shot.reqSubNs > 0L && shot.firstFrameNs >= shot.reqSubNs) Math.round((shot.firstFrameNs - shot.reqSubNs) / 1e4) / 100.0 else -1.0)
                put("firstToLastFrameMs", if (shot.firstFrameNs > 0L && shot.lastFrameNs >= shot.firstFrameNs) Math.round((shot.lastFrameNs - shot.firstFrameNs) / 1e4) / 100.0 else 0.0)
                put("vfQuantileUs", shot.vfQuantUs); put("bufferCopyUs", shot.bufCopyUs)
                put("mediaStoreInsertUs", msInsertUs); put("mediaStoreInsertWaitUs", msInsertUs)
                put("mediaStoreInsertBgUs", msInsertBgUs); put("radiometryJsonUs", radJsonUs)
                put("jniTotalMs", Math.round(jniTotalMs * 100.0) / 100.0); put("mediaStorePublishUs", msPublishUs)
                put("endToEndMs", Math.round(e2eMs * 100.0) / 100.0)
                if (rt != null) {
                    val slimRt = if (gpuPassUs != null || iqDiag != null) {
                        try {
                            JSONObject(rt.toString()).apply {
                                if (gpuPassUs != null) remove("gpu_pass_us")
                                if (iqDiag != null) remove("iq_diag")
                            }
                        } catch (_: Throwable) { rt }
                    } else rt
                    put("rustTimings", slimRt)
                }
                if (gpuPassUs != null) put("gpuPassUs", gpuPassUs)
                if (iqDiag != null) put("iqDiag", iqDiag)
                try {
                    val recObj = JSONObject(shot.recipeJson)
                    val dm = recObj.optString("drt_mode")
                    if (dm.isNotEmpty()) put("drtMode", dm)
                    val ln = recObj.optString("lut_name")
                    if (ln.isNotEmpty()) put("lutName", ln)
                    if (recObj.has("prefer_hal_ccm")) put("preferHalCcm", recObj.optBoolean("prefer_hal_ccm", false))
                    val fxOn = recObj.optBoolean("enable_film_fx", true)
                    val (hal, grain) = if (ln.isNotEmpty()) lutFilmFxProvider(ln) else (0f to 0f)
                    val monoPro = iqDiag?.optBoolean("mono_pro_active", false) ?: false
                    put("enableFilmFx", fxOn)
                    put("lutFilmHalation", Math.round(hal.toDouble() * 1000.0) / 1000.0)
                    put("lutFilmGrain", Math.round(grain.toDouble() * 1000.0) / 1000.0)
                    put("filmFxActive", fxOn && !monoPro && (hal > 1e-4f || grain > 1e-4f))
                } catch (_: Exception) {}
                shot.vfQuantiles?.let { q ->
                    put("vfQuantiles", org.json.JSONArray().apply { q.forEach { put(Math.round(it * 1000.0) / 1000.0) } })
                }
                put("vfGridLen", shot.vfGrid16x12?.size ?: 0)
                put("vfRgbLen", shot.vfRgb16x12?.size ?: 0)
                if (shotPreHw != null && preRss >= 0L && postRss >= 0L) put("deltaRssMiB", Math.round((postRss - preRss) / 10.24) / 100.0)
                if (preTemp.isFinite() && postTemp.isFinite()) put("deltaBattTempC", Math.round((postTemp - preTemp) * 100.0) / 100.0)
                if (avgPwr.isFinite()) put("avgPowerMw", Math.round(avgPwr * 10.0) / 10.0)
                if (peakPwr.isFinite()) put("peakPowerMw", Math.round(peakPwr * 10.0) / 10.0)
                if (powerSamplesCount > 0) put("powerSamplesCount", powerSamplesCount)
                if (trapEnergyMj.isFinite()) put("estEnergyMj", Math.round(trapEnergyMj * 10.0) / 10.0)
                if (shotPreHw != null) put("preHw", shotPreHw)
                put("postHw", postHw)
            }
            prof.recordShotTrace(trace)
            onShotProfiled(trace)
        }
    }

    fun shutdown() {
        trimP010Pool()
        if (powerSamplerCreated) {
            try { powerSamplerExec.shutdownNow() } catch (_: Throwable) {}
        }
        try { msIoExec.shutdown() } catch (_: Throwable) {}
        try { alignExec.shutdown() } catch (_: Throwable) {}
        try { captureExec.shutdown() } catch (_: Throwable) {}
    }
}
