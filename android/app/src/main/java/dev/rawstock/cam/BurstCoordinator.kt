package dev.rawstock.cam

import android.hardware.camera2.TotalCaptureResult
import android.net.Uri
import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Future
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

internal data class CapturedFrame(
    val owned: OffHeapBuffer,
    val width: Int,
    val height: Int,
    val rowStride: Int,
    val timestampNs: Long,
    val poolGen: Int = 0
) {
    val buffer: ByteBuffer get() = owned.buffer
}

internal data class ShotRequestTag(
    val shotId: Long,
    val index: Int,
    val isBase: Boolean,
    val evRole: String
)

internal data class PairedShotFrame(
    val frame: CapturedFrame,
    val result: TotalCaptureResult,
    val tag: ShotRequestTag?
)

internal class IncrementalBurstSession(
    val handle: Long,
    val expected: Int
) {
    val consumed = AtomicBoolean(false)
    val freedSynchronously = AtomicBoolean(false)
    val failed = AtomicBoolean(false)
    val pushedCount = AtomicInteger(0)
    @Volatile var firstPushError: String? = null
    @Volatile var totalPushUs: Long = 0L
}

internal data class PreInsertedMedia(
    val captureEpochMs: Long,
    val base: String,
    val jpgUri: Uri?,
    val jpgPfd: android.os.ParcelFileDescriptor?,
    val dngUri: Uri?,
    val dngPfd: android.os.ParcelFileDescriptor?,
    val insertUs: Long,
    val heicUri: Uri? = null,
    val heicPfd: android.os.ParcelFileDescriptor? = null,
    val heicCheckW: Int = 0,
    val heicCheckH: Int = 0
)

internal class ActiveBurst(
    val shotId: Long,
    val epoch: Long,
    val mode: String,
    val expected: Int,
    val lens: LensInfo,
    val startRealtimeNs: Long,
    val recipeJson: String,
    val saveDng: Boolean,
    val useHeic10Bit: Boolean = false,
    val gyroSeedEnabled: Boolean = true,
    var vfQuantiles: FloatArray?,
    var vfGrid16x12: FloatArray? = null,
    var vfRgb16x12: FloatArray? = null,
    var vfSnapAgeMs: Int = -1,
    var vfPayloadAgeMs: Int = -1,
    var vfSensorTsValid: Boolean = false,
    var vfSelectBranch: String = "",
    val paeSolution: PaeSolution?,
    var meta: BurstMetaSnapshot,
    val halZoom: Float,
    val totalZoom: Float,
    val iszActive: Boolean,
    val remosaicActive: Boolean,
    val tapNs: Long,
    var vfQuantUs: Long,
    val profiling: Boolean,
    val preHwRef: AtomicReference<JSONObject?>?,
    val reqPreviewFrameNum: Long = -1L,
    val reqPreviewSensorTsNs: Long = 0L,
    val activeFpsRangeStr: String = "",
    val prefer60FpsSnap: Boolean = false,
    val exposureFpsThrottledSnap: Boolean = false,
    val thermalFpsThrottledSnap: Boolean = false,
    val effectiveFpsSnap: Int = 30,
    val previewSizeStr: String = "",
    val thermalHeadroom10sSnap: Float = Float.NaN,
    val zslDisabled: Boolean = false,
    val aeSource: String = "",
    val aeOffReason: String = "NONE",
    val afStartState: String = "",
    val afLockPath: String = "",
    val awbMode: String = "",
    val fdOn: Boolean = false,
    val fdMode: Int = 0,
    val subjectFocusMode: String = "OFF",
    val hasAfRects: Boolean = false,
    val hasAeRects: Boolean = false,
    val onDiagFrame: ((Camera2Controller.DiagRawFrame?) -> Unit)? = null,
    val onFramesProgress: (done: Int, total: Int) -> Unit,
    val onFramesCaptured: (ok: Boolean) -> Unit,
    val onDone: (CaptureOutcome) -> Unit
) {
    var reqSubNs: Long = 0L
    var captureStartedNs: Long = 0L
    var captureStartedFrameNum: Long = -1L
    var captureStartedSensorTsNs: Long = 0L
    var firstImgSensorTsNs: Long = 0L
    var captureAeMode: String = ""
    var appliedFpsRangeStr: String = ""
    var firstFrameNs: Long = 0L
    var lastFrameNs: Long = 0L
    var bufCopyUs: Long = 0L
    var failedFrameCount: Int = 0
    var sequenceCompleted: Boolean = false
    var degradationReason: String? = null
    var alignSession: IncrementalBurstSession? = null
    var alignBarrierFuture: Future<*>? = null
    var alignEnqueuedCount: Int = 0
    /** Exact native push-order frame list matching Rust `BurstAlignSession` indices `0..N-1`. */
    val alignEnqueuedPairs = ArrayList<PairedShotFrame>(expected)
    val deferredAlignPairs = ArrayList<Pair<PairedShotFrame, Int>>()
    @Volatile var admissionLease: ShotAdmissionToken? = null
        private set
    private val primaryAdmissionToken = AtomicReference<ShotAdmissionToken?>(null)
    var preInsertedMedia: Future<PreInsertedMedia?>? = null
    val preInsertCancelled = AtomicBoolean(false)
    val images = ArrayList<CapturedFrame>(expected)
    val results = ArrayList<TotalCaptureResult>(expected)
    val paired = ArrayList<PairedShotFrame>(expected)
    val pendingImagesByTs = LinkedHashMap<Long, CapturedFrame>()
    val pendingResultsByTs = LinkedHashMap<Long, Pair<TotalCaptureResult, ShotRequestTag?>>()
    val seenImageTs = HashSet<Long>()
    val seenResultTs = HashSet<Long>()
    val startedSensorTimestamps: MutableSet<Long> = ConcurrentHashMap.newKeySet()
    var baseAnchorResult: TotalCaptureResult? = null
    var baseAnchorTimestampNs: Long = 0L
    var captureEpochMs: Long = System.currentTimeMillis()
    var loficConfigured: Boolean = false
    var loficGt10Verified: Boolean = false
    var loficZeroClipFresh: Boolean = false
    var backlitPushEligible: Boolean = false
    var backlitPushInhibitReason: String = ""
    var backlitPushRequestedEv: Float = 0f
    var unpushedBaseExpNs: Long = 0L
    var unpushedBaseIso: Int = 0
    var unpushedBaseBoost: Int = 100

    fun attachAdmissionToken(token: ShotAdmissionToken) {
        admissionLease = token
        primaryAdmissionToken.set(token)
    }

    fun takeAdmissionToken(): ShotAdmissionToken? = primaryAdmissionToken.getAndSet(null)
}

/**
 * Reference-counted bounded admission budget token bounding total queued/in-flight native memory
 * across concurrent single-shots (<= 2) and multi-frame bursts (<= 1, ~240 MiB cap for 10-frame ULTRA)
 * while keeping viewfinder hold-prompt release decoupled from background develop completion.
 *
 * Starts with 1 primary lifecycle lease (`CaptureSequencer` -> `StillDevelopExecutor` / FIFO destroy).
 * Upstream `rawstock-raw-copy` acquires a transient lease via [tryRetain] BEFORE borrowing an `OffHeapBuffer`
 * and releases it strictly AFTER the copied buffer is handed to `onRawFrameCopied` or recycled, so
 * admission capacity can NEVER return while either `rawstock-raw-copy` or `rawstock-align`/native retains buffers.
 */
internal class ShotAdmissionToken(private val onRelease: () -> Unit) {
    private val refs = AtomicInteger(1)
    private val released = AtomicBoolean(false)

    fun tryRetain(): Boolean {
        while (true) {
            val cur = refs.get()
            if (cur <= 0) return false
            if (refs.compareAndSet(cur, cur + 1)) return true
        }
    }

    fun release() {
        while (true) {
            val cur = refs.get()
            if (cur <= 0) return
            if (refs.compareAndSet(cur, cur - 1)) {
                if (cur == 1 && released.compareAndSet(false, true)) {
                    onRelease()
                }
                return
            }
        }
    }
}

/**
 * Owns single-active burst capture state and generation-tagged direct ByteBuffer pooling.
 *
 * Fixes:
 * - Replaces 24+ loose `burst*` fields with one nullable [ActiveBurst].
 * - Generation-tagged pool prevents `captureExec` from recycling stale buffers into a cleared pool.
 * - `inFlightPermits.acquire()` executes strictly inside `try/finally` so permits can never leak.
 */
internal class BurstCoordinator {
    companion object {
        // PERF-03 incremental align recycles each OffHeapBuffer immediately after Rust unpacks it,
        // so capping the pool at 3 buffers / 96 MiB saves ~96 MiB peak & idle RSS vs 6 buffers / 192 MiB!
        const val MAX_RAW_POOL_COUNT = 3
        const val MAX_RAW_POOL_BYTES = 96L * 1024 * 1024
    }

    private val liveShotBudget = Semaphore(2, true)
    private val liveBurstBudget = Semaphore(1, true)
    private val inFlightPermits = Semaphore(2)
    private val heavySr2xPermit = Semaphore(1)

    fun isBurstAdmissionBusy(): Boolean = liveBurstBudget.availablePermits() == 0
    private val poolLock = Any()
    /**
     * Pure leaf lock serializing `burstCtrl.active` transitions (`begin`, `takeActiveForCommit`,
     * `cancelPending`) against `rawstock-raw-copy` `{ active check, lease retain, acquireNextImage() }`.
     * NEVER acquire any other lock, copy buffers, or invoke callbacks while holding `rawAcquireLock`.
     */
    val rawAcquireLock = Any()
    private val rawBufPool = ArrayDeque<OffHeapBuffer>()
    private var rawBufPoolBytes = 0
    private val poolGen = AtomicInteger(0)
    private val prewarmGen = AtomicInteger(0)
    private val cancelledTsLock = Any()
    private val cancelledTsRing = ArrayDeque<Pair<Long, Long>>()
    private val cancelledTsSet = HashSet<Pair<Long, Long>>()

    @Volatile var active: ActiveBurst? = null
        private set

    fun isBusy(): Boolean = active != null

    fun recordCancelledTimestamp(epoch: Long, sensorTimestampNs: Long) {
        if (sensorTimestampNs <= 0L) return
        synchronized(cancelledTsLock) {
            val key = epoch to sensorTimestampNs
            if (cancelledTsSet.add(key)) {
                cancelledTsRing.addLast(key)
                while (cancelledTsRing.size > 128) {
                    cancelledTsRing.removeFirstOrNull()?.let { cancelledTsSet.remove(it) }
                }
            }
        }
    }

    fun recordCancelledTimestamps(epoch: Long, timestamps: Collection<Long>) {
        if (timestamps.isEmpty()) return
        synchronized(cancelledTsLock) {
            for (ts in timestamps) {
                if (ts <= 0L) continue
                val key = epoch to ts
                if (cancelledTsSet.add(key)) {
                    cancelledTsRing.addLast(key)
                    while (cancelledTsRing.size > 128) {
                        cancelledTsRing.removeFirstOrNull()?.let { cancelledTsSet.remove(it) }
                    }
                }
            }
        }
    }

    fun isCancelledTimestamp(epoch: Long, sensorTimestampNs: Long): Boolean {
        if (sensorTimestampNs <= 0L) return false
        synchronized(cancelledTsLock) {
            return cancelledTsSet.contains(epoch to sensorTimestampNs)
        }
    }

    fun begin(burst: ActiveBurst): ActiveBurst? {
        val displaced = active?.let { cancelPending("被新拍摄替换") }
        synchronized(rawAcquireLock) {
            active = burst
        }
        return displaced
    }

    fun takeIfReady(): ActiveBurst? = synchronized(rawAcquireLock) {
        val b = active ?: return null
        if (b.paired.size < b.expected) return null
        active = null
        b
    }

    /**
     * Detaches the active burst for normal or partial commit atomically under [rawAcquireLock],
     * running optional [onDetachedUnderLock] (e.g. `markRawCopyDrainingUnderLock()`) before
     * releasing [rawAcquireLock] so no `rawstock-raw-copy` iteration can cross the commit boundary!
     */
    fun takeActiveForCommit(
        expectedShotId: Long,
        onDetachedUnderLock: (() -> Unit)? = null
    ): ActiveBurst? = synchronized(rawAcquireLock) {
        val b = active ?: return null
        if (b.shotId != expectedShotId) return null
        active = null
        onDetachedUnderLock?.invoke()
        b
    }

    fun cancelPending(
        reason: String,
        onlyShotId: Long? = null,
        onDetachedUnderLock: (() -> Unit)? = null
    ): ActiveBurst? {
        val b = synchronized(rawAcquireLock) {
            val cur = active ?: return null
            if (onlyShotId != null && cur.shotId != onlyShotId) return null
            active = null
            onDetachedUnderLock?.invoke()
            cur
        }
        val recycled = HashSet<OffHeapBuffer>()
        for (f in b.images) {
            if (recycled.add(f.owned)) recycleRawBuffer(f.owned, f.poolGen)
        }
        for (f in b.pendingImagesByTs.values) {
            if (recycled.add(f.owned)) recycleRawBuffer(f.owned, f.poolGen)
        }
        // When `alignSession != null`, every paired frame's OffHeapBuffer ownership was already
        // transferred to `rawstock-align` (`enqueueIncrementalAlignFrame` recycles it in its `finally`),
        // and the native `BurstAlignSession` still retains unpacked Bayer frames until `rawstock-align`
        // drains and destroys it. Therefore keep `b.admissionToken` attached so the caller's
        // `destroyIncrementalAlignSessionAsync(..., b.takeAdmissionToken())` releases capacity
        // strictly AFTER native reclamation completes (P1-02).
        if (b.alignSession == null) {
            for (p in b.paired) {
                if (recycled.add(p.frame.owned)) recycleRawBuffer(p.frame.owned, p.frame.poolGen)
            }
        } else {
            // Non-base pairs buffered before the first base frame were NOT handed to `rawstock-align` yet.
            for ((p, defGen) in b.deferredAlignPairs) {
                if (recycled.add(p.frame.owned)) recycleRawBuffer(p.frame.owned, defGen)
            }
        }
        b.deferredAlignPairs.clear()
        // Record every HAL-started sensor timestamp from the cancelled shot so stray RAW frames
        // arriving later can never masquerade as a successor shot's image or trigger alloc-fail abort.
        recordCancelledTimestamps(b.epoch, b.startedSensorTimestamps)
        // P1-02: NEVER release the primary admission lease inside `cancelPending()`; leave it on the
        // returned `ActiveBurst` so the caller first schedules the FIFO `rawstock-raw-copy` drain barrier
        // (retaining a barrier lease while refs >= 1) and then hands the primary lease to
        // `destroyIncrementalAlignSessionAsync(..., aborted.takeAdmissionToken())`.
        b.images.clear()
        b.pendingImagesByTs.clear()
        b.pendingResultsByTs.clear()
        b.paired.clear()
        b.results.clear()
        b.onDiagFrame?.invoke(null)
        b.onFramesCaptured(false)
        b.onDone(CaptureOutcome(JSONObject().put("ok", false).put("error", reason).toString(), null, null, ""))
        return b
    }

    /**
     * Non-blocking bounded capture admission check BEFORE reserving AF or retaining native RAW sessions.
     * Single-shots may double-buffer (up to 2 live shots); multi-frame bursts (`HDR+`/`SR2x`/`ULTRA`)
     * are strictly capped at 1 live in-flight burst (~240 MiB native ceiling) to prevent OOM on rapid tapping.
     */
    fun tryAcquireAdmission(isBurst: Boolean): ShotAdmissionToken? {
        if (isBurst) {
            if (!liveBurstBudget.tryAcquire()) return null
            if (!liveShotBudget.tryAcquire()) {
                liveBurstBudget.release()
                return null
            }
            return ShotAdmissionToken {
                liveShotBudget.release()
                liveBurstBudget.release()
            }
        }
        if (!liveShotBudget.tryAcquire()) return null
        return ShotAdmissionToken { liveShotBudget.release() }
    }

    fun poolGeneration(): Int = poolGen.get()

    fun poolStats(): Pair<Int, Int> = synchronized(poolLock) {
        rawBufPool.sumOf { it.capacity } to rawBufPool.size
    }

    fun poolNativeCount(): Int = synchronized(poolLock) {
        rawBufPool.count { it.isNativeOwned }
    }

    fun bumpPrewarmGen(): Int = prewarmGen.incrementAndGet()

    fun prewarmRawBuffer(bytes: Int) = prewarmRawPool(bytes, 1)

    fun prewarmRawPool(bytes: Int, targetCount: Int, expectedPrewarmGen: Int = prewarmGen.get(), shouldContinue: () -> Boolean = { true }) {
        val want = targetCount.coerceIn(1, MAX_RAW_POOL_COUNT)
        if (bytes <= 0 || bytes > 96 * 1024 * 1024) return
        val genBefore = poolGen.get()
        var need = synchronized(poolLock) {
            if (expectedPrewarmGen != prewarmGen.get()) return
            if (rawBufPoolBytes != 0 && rawBufPoolBytes != bytes) return
            val totalPooled = rawBufPool.sumOf { it.capacity.toLong() }
            val byCap = ((MAX_RAW_POOL_BYTES - totalPooled).coerceAtLeast(0L) / bytes.toLong()).toInt()
            minOf((want - rawBufPool.size).coerceAtLeast(0), byCap)
        }
        while (need > 0) {
            if (expectedPrewarmGen != prewarmGen.get() || genBefore != poolGen.get() || !shouldContinue()) return
            need--
            val buf = OffHeapBuffer.allocatePrefaulted(bytes) ?: break
            var keep = false
            synchronized(poolLock) {
                if (expectedPrewarmGen == prewarmGen.get() &&
                    genBefore == poolGen.get() &&
                    shouldContinue() &&
                    (rawBufPoolBytes == 0 || rawBufPoolBytes == bytes) &&
                    rawBufPool.size < MAX_RAW_POOL_COUNT &&
                    rawBufPool.sumOf { it.capacity.toLong() } + buf.capacity <= MAX_RAW_POOL_BYTES
                ) {
                    rawBufPoolBytes = bytes
                    buf.buffer.clear()
                    rawBufPool.addLast(buf)
                    keep = true
                }
            }
            if (!keep) {
                buf.close()
                break
            }
        }
    }

    fun shrinkRawPool(keepCount: Int) {
        val keep = keepCount.coerceIn(0, MAX_RAW_POOL_COUNT)
        val toClose = mutableListOf<OffHeapBuffer>()
        synchronized(poolLock) {
            // Audit #1 P1-6: ALWAYS invalidate BOTH prewarm & recycle generations on
            // every explicit shrink (even when `rawBufPool.size <= keep` because buffers are in-flight!)
            // so delayed recycles from earlier borrows can NEVER refill a deliberately trimmed pool.
            prewarmGen.incrementAndGet()
            poolGen.incrementAndGet()
            while (rawBufPool.size > keep) {
                rawBufPool.removeLastOrNull()?.let { toClose.add(it) }
            }
            if (rawBufPool.isEmpty()) rawBufPoolBytes = 0
        }
        for (b in toClose) b.close()
    }

    fun borrowRawBuffer(bytes: Int): OffHeapBuffer? {
        if (bytes <= 0 || bytes > 96 * 1024 * 1024) return null
        val evicted = mutableListOf<OffHeapBuffer>()
        val reused = synchronized(poolLock) {
            if (rawBufPoolBytes != bytes) {
                evicted.addAll(rawBufPool)
                rawBufPool.clear()
                rawBufPoolBytes = bytes
            }
            rawBufPool.removeFirstOrNull()?.also { it.buffer.clear() }
        }
        for (old in evicted) old.close()
        return reused ?: OffHeapBuffer.allocate(bytes)
    }

    fun recycleRawBuffer(buf: OffHeapBuffer, expectedGen: Int) {
        var keep = false
        synchronized(poolLock) {
            if (buf.isClosed() || rawBufPool.any { it === buf }) return
            if (expectedGen == poolGen.get()) {
                val totalPooled = rawBufPool.sumOf { it.capacity.toLong() }
                if (buf.capacity == rawBufPoolBytes &&
                    rawBufPool.size < MAX_RAW_POOL_COUNT &&
                    totalPooled + buf.capacity <= MAX_RAW_POOL_BYTES
                ) {
                    buf.buffer.clear()
                    rawBufPool.addLast(buf)
                    keep = true
                }
            }
        }
        if (!keep) buf.close()
    }

    fun clearPool() {
        val toClose = synchronized(poolLock) {
            poolGen.incrementAndGet()
            val list = rawBufPool.toList()
            rawBufPool.clear()
            rawBufPoolBytes = 0
            list
        }
        for (b in toClose) b.close()
    }

    fun tryAcquirePermit(): Boolean = inFlightPermits.tryAcquire()

    fun acquirePermitBlocking(): Boolean {
        return try {
            inFlightPermits.acquire()
            true
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        }
    }

    fun releasePermit() {
        inFlightPermits.release()
    }

    fun acquireHeavySr2xPermit(): Boolean {
        return try {
            heavySr2xPermit.acquire()
            true
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        }
    }

    fun releaseHeavySr2xPermit() {
        heavySr2xPermit.release()
    }
}
