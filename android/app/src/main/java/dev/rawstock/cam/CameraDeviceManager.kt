package dev.rawstock.cam

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

internal enum class DeviceLifecycleState { CLOSED, OPENING, CONFIGURING, PREVIEW, CLOSING }

internal data class RawCopiedFrame(
    val readerId: Long,
    val epoch: Long,
    val shotId: Long,
    val poolGen: Int,
    val lensId: String,
    val frame: CapturedFrame,
    val arrivedNs: Long,
    val copyUs: Long,
    val byteSize: Int
)

/**
 * Owns serialized Camera2 device open/close/reopen lifecycle, `onClosed()` barrier, session
 * creation (preserving `sessionParameters -> DISPLAY_P3 -> support check -> createSession`),
 * vendor trial watchdogs, and the dedicated off-`rawstock-cam2` RAW-copy ImageReader thread.
 *
 * Strictly confined to `rawstock-cam2` handler (except RAW `ImageReader` listener on `rawstock-raw-copy`).
 */
internal class CameraDeviceManager(
    private val manager: CameraManager,
    private val lensRegistry: LensRegistry,
    private val state: CameraStateStore,
    private val sessionCfg: SessionConfigurator,
    private val vendorTrials: VendorKeyTrialController,
    private val burstCtrl: BurstCoordinator,
    private val handler: Handler,
    private val executor: Executor,
    private val keyIsz: String,
    private val keyRemosaic: String,
    private val keyIdealRaw: String,
    private val onStatus: (String) -> Unit,
    private val onLensOpened: (LensInfo) -> Unit,
    private val onBeforeCreateSession: (LensInfo) -> Unit,
    private val onPreviewColorSpaceChanged: (Boolean) -> Unit,
    private val onHwHdrStatus: (String) -> Unit,
    private val onVlabStatus: (String) -> Unit,
    private val onResidualZoomChanged: (Float) -> Unit,
    private val onRawFrameCopied: (RawCopiedFrame) -> Unit,
    private val onRawAllocFailed: (readerId: Long, epoch: Long, shotId: Long, imgTs: Long, msg: String) -> Unit,
    private val onRawCopyDrainComplete: () -> Unit,
    private val onSessionConfigured: (CameraDevice, CameraCaptureSession, Surface, LensInfo) -> Unit,
    private val onBeforeCloseCleanup: (reason: String) -> Unit,
    private val onTerminalShutdownComplete: () -> Unit,
    private val computeZoomSplit: (LensInfo?, Float) -> Pair<Float, Float>
) {
    private companion object {
        const val TAG = "RawstockDevMgr"
        const val CLOSE_WATCHDOG_MS = 1800L
    }

    private val rawCopyThread = HandlerThread("rawstock-raw-copy").apply { start() }
    private val rawCopyHandler = Handler(rawCopyThread.looper).apply {
        post {
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
        }
    }

    private val readerIdGen = AtomicLong(0L)
    private val rawCopyDrainingCount = AtomicInteger(0)
    @Volatile var activeReaderId: Long = 0L
        private set
    @Volatile var ahbRawReaderActive: Boolean = false
        private set

    fun isRawCopyDraining(): Boolean = rawCopyDrainingCount.get() > 0

    /**
     * Atomically marks `rawstock-raw-copy` draining inside `burstCtrl.rawAcquireLock` at the exact instant
     * `burstCtrl.active` becomes `null`, preventing any `OnImageAvailableListener` iteration from
     * observing an unprotected gap across cancel or normal commit. Must be paired with [postRawCopyDrainBarrier].
     */
    fun markRawCopyDrainingUnderLock() {
        rawCopyDrainingCount.incrementAndGet()
    }

    /**
     * P1-02 + P2-03: Posts a FIFO drain barrier onto `rawCopyHandler` while retaining a lease on the
     * departing shot's [ShotAdmissionToken] (BEFORE primary lease release). When the final drain
     * barrier completes on `rawCopyHandler`, notifies `rawstock-cam2` via [onRawCopyDrainComplete] so
     * any deferred preview restoration (`abortCaptures()` + forced refresh) or VLAB chain runs
     * immediately without leaving the viewfinder frozen!
     */
    fun postRawCopyDrainBarrier(lease: ShotAdmissionToken?, drainAlreadyMarked: Boolean = true) {
        val retained = lease != null && lease.tryRetain()
        if (!drainAlreadyMarked) {
            rawCopyDrainingCount.incrementAndGet()
        }
        val readerSnap = rawReader
        val readerIdSnap = activeReaderId
        val barrierEpoch = state.currentEpoch()
        val barrier = Runnable {
            try {
                // Drain any already-queued leftover RAW frames strictly while `burstCtrl.active == null`.
                if (readerSnap != null) {
                    while (true) {
                        var staleTs = 0L
                        val drained = synchronized(burstCtrl.rawAcquireLock) {
                            if (readerIdSnap != activeReaderId || burstCtrl.active != null) {
                                false
                            } else {
                                val stale = try { readerSnap.acquireNextImage() } catch (_: Exception) { null }
                                if (stale == null) {
                                    false
                                } else {
                                    try {
                                        staleTs = stale.timestamp
                                    } finally {
                                        stale.close()
                                    }
                                    true
                                }
                            }
                        }
                        if (!drained) break
                        if (staleTs > 0L) burstCtrl.recordCancelledTimestamp(barrierEpoch, staleTs)
                    }
                }
            } finally {
                val rem = rawCopyDrainingCount.decrementAndGet()
                if (retained) lease?.release()
                if (rem == 0) {
                    handler.post { onRawCopyDrainComplete() }
                }
            }
        }
        val posted = try { rawCopyHandler.post(barrier) } catch (_: Throwable) { false }
        if (!posted) {
            val rem = rawCopyDrainingCount.decrementAndGet()
            if (retained) lease?.release()
            if (rem == 0) {
                handler.post { onRawCopyDrainComplete() }
            }
        }
    }

    val rawByteSizeByLens = ConcurrentHashMap<String, Int>()
    private val raw10SessionFailedIds = ConcurrentHashMap.newKeySet<String>()

    fun isRaw10SessionRejected(camId: String): Boolean = raw10SessionFailedIds.contains(camId)

    /**
     * B2 Lossless RAW format selection strictly at ImageReader / session creation time.
     * Refuses RAW10 whenever the lens ever observed >10-bit data, has a static white level >1023,
     * has an unverified HW_HDR or IdealRAW trial pending, or failed RAW10 session pre-flight.
     */
    fun resolveEffectiveRawFormat(lens: LensInfo): Int {
        val baseFmt = lens.nativeRawFormat
        if (!state.preferCompactRaw10) return baseFmt
        if (baseFmt == ImageFormat.RAW10 || !lens.raw10SupportedAtRawSize) return baseFmt
        if (raw10SessionFailedIds.contains(lens.logicalId)) return baseFmt
        val baseWl = lensRegistry.getCharacteristics(lens.logicalId)
            ?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        if (baseWl > 1023) return baseFmt
        if (vendorTrials.observedGt10BitForLens(lens.logicalId, baseWl)) return baseFmt
        if (vendorTrials.hasPendingHwHdrTrial(lens, state.hwHdrPolicy)) return baseFmt
        // Refuse RAW10 while ANY VLAB trial (ISZ, REMOSAIC, IdealRAW) is unverified
        // so a RAW10 session configure failure can never be misattributed to an unrelated vendor trial!
        if (lens.facing == CameraCharacteristics.LENS_FACING_BACK) {
            val pendingIszTrial = state.iszPolicy == 0 && lens.hasIszKey &&
                vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, keyIsz) == null
            val pendingRmTrial = state.remosaicPolicy == 1 && lens.hasRemosaicKey &&
                lens.rawSize.width.toLong() * lens.rawSize.height.toLong() > 20_000_000L &&
                vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, keyRemosaic) == null
            val pendingIdealRawTrial = state.idealRawPolicy == 1 && lens.hasIdealRawKey &&
                vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, keyIdealRaw) == null
            if (pendingIszTrial || pendingRmTrial || pendingIdealRawTrial) return baseFmt
        }
        return ImageFormat.RAW10
    }

    var deviceState: DeviceLifecycleState = DeviceLifecycleState.CLOSED
        private set
    var camera: CameraDevice? = null
        private set
    var session: CameraCaptureSession? = null
        private set
    var rawReader: ImageReader? = null
        private set
    var previewSurface: Surface? = null
        private set
    var previewReady: Boolean = false
        private set

    private var openingEpoch: Long = -1L
    private var closingDevice: CameraDevice? = null
    private var pendingOpenLens: LensInfo? = null
    private var pendingOpenRequested: Boolean = false
    private var shutdownRequested: Boolean = false
    private var openInUseRetries: Int = 0
    private var retryOpenRunnable: Runnable? = null
    private var closeWatchdogRunnable: Runnable? = null
    private var trialWatchdog: Runnable? = null

    fun cancelTrialWatchdog() {
        trialWatchdog?.let { handler.removeCallbacks(it) }
        trialWatchdog = null
    }

    private fun cancelRetryOpen() {
        retryOpenRunnable?.let { handler.removeCallbacks(it) }
        retryOpenRunnable = null
    }

    private fun cancelCloseWatchdog() {
        closeWatchdogRunnable?.let { handler.removeCallbacks(it) }
        closeWatchdogRunnable = null
    }

    /**
     * P0 Serialized Lens Open: NEVER opens a successor while an existing `CameraDevice` is still
     * open or closing. Coalesces rapid switches into `pendingOpenLens` and waits strictly for
     * identity-matched `onClosed(closingDevice)` before opening the successor!
     */
    fun requestOpen(lens: LensInfo, resetRetries: Boolean = true) {
        if (shutdownRequested) return
        if (resetRetries) openInUseRetries = 0
        cancelRetryOpen()

        when (deviceState) {
            DeviceLifecycleState.CLOSING -> {
                pendingOpenLens = lens
                pendingOpenRequested = true
            }
            DeviceLifecycleState.OPENING -> {
                // Coalesce while openCamera() is still in flight; stale onOpened(oldDev) will
                // immediately close oldDev, enter CLOSING, await onClosed(oldDev), and then open `lens`.
                pendingOpenLens = lens
                pendingOpenRequested = true
                state.bumpEpoch()
            }
            DeviceLifecycleState.CONFIGURING, DeviceLifecycleState.PREVIEW -> {
                pendingOpenLens = lens
                pendingOpenRequested = true
                beginCloseDevice("切换镜头")
            }
            DeviceLifecycleState.CLOSED -> {
                val liveDev = camera
                if (liveDev != null) {
                    pendingOpenLens = lens
                    pendingOpenRequested = true
                    beginCloseDevice("切换镜头")
                } else {
                    pendingOpenLens = null
                    pendingOpenRequested = false
                    openLensImmediate(lens)
                }
            }
        }
    }

    /**
     * NEVER increments epoch/openGen when a live device is already
     * open or opening, preventing silent callback invalidation on resume!
     */
    fun requestReopenCurrent() {
        if (shutdownRequested) return
        val lens = state.currentLens ?: return
        when (deviceState) {
            DeviceLifecycleState.CLOSED -> {
                if (camera == null) {
                    openInUseRetries = 0
                    openLensImmediate(lens)
                }
            }
            DeviceLifecycleState.CLOSING -> {
                pendingOpenLens = lens
                pendingOpenRequested = true
            }
            DeviceLifecycleState.OPENING -> {
                // If an invalidated open is still in flight (e.g. pause -> quick resume), queue
                // this lens so stale onOpened -> close -> onClosed reopens cleanly!
                if (openingEpoch != state.currentEpoch() && !pendingOpenRequested) {
                    pendingOpenLens = lens
                    pendingOpenRequested = true
                }
            }
            DeviceLifecycleState.CONFIGURING, DeviceLifecycleState.PREVIEW -> {
                // Already open: keep live epoch intact!
            }
        }
    }

    fun requestClose(reason: String = "相机已暂停", forShutdown: Boolean = false) {
        cancelRetryOpen()
        pendingOpenLens = null
        pendingOpenRequested = false
        if (forShutdown) shutdownRequested = true

        when (deviceState) {
            DeviceLifecycleState.CLOSED -> {
                val liveDev = camera
                if (liveDev != null) {
                    beginCloseDevice(reason)
                } else {
                    tearDownSessionAndReader(reason)
                    if (shutdownRequested) finishTerminalShutdown()
                }
            }
            DeviceLifecycleState.CLOSING -> {
                // Already closing; `pendingOpenRequested` is now false so `onClosed()` will stop at CLOSED
                // (or finish shutdown if `shutdownRequested == true`). Ensure watchdog is armed on shutdown.
                if (shutdownRequested && closeWatchdogRunnable == null) {
                    val dev = closingDevice
                    if (dev != null) {
                        armCloseWatchdog(dev)
                    } else {
                        deviceState = DeviceLifecycleState.CLOSED
                        finishTerminalShutdown()
                    }
                }
            }
            DeviceLifecycleState.OPENING -> {
                state.bumpEpoch()
                tearDownSessionAndReader(reason)
                // If onOpened never fires (e.g. halted by OS), schedule bounded cleanup on shutdown.
                if (shutdownRequested) {
                    cancelCloseWatchdog()
                    val wd = Runnable {
                        closeWatchdogRunnable = null
                        if (shutdownRequested) finishTerminalShutdown()
                    }
                    closeWatchdogRunnable = wd
                    handler.postDelayed(wd, CLOSE_WATCHDOG_MS)
                }
            }
            DeviceLifecycleState.CONFIGURING, DeviceLifecycleState.PREVIEW -> {
                beginCloseDevice(reason)
            }
        }
    }

    fun setPreviewSurface(surface: Surface?) {
        val prev = previewSurface
        previewSurface = surface
        if (surface == null) {
            previewReady = false
            sessionCfg.sessionGen.incrementAndGet()
            cancelTrialWatchdog()
            vendorTrials.clearAllPendingTrials()
            try { session?.close() } catch (_: Exception) {}
            session = null
            sessionCfg.configuredPreviewSize = null
            if (deviceState == DeviceLifecycleState.PREVIEW || deviceState == DeviceLifecycleState.CONFIGURING) {
                deviceState = DeviceLifecycleState.CONFIGURING
            }
            return
        }
        previewReady = true
        val dev = camera
        val rr = rawReader
        val lens = state.currentLens
        if (dev != null && rr != null && lens != null &&
            deviceState != DeviceLifecycleState.CLOSING &&
            (prev !== surface || session == null)
        ) {
            try { session?.close() } catch (_: Exception) {}
            session = null
            sessionCfg.configuredPreviewSize = null
            createSession(dev, surface, rr.surface, state.currentEpoch(), lens)
        }
    }

    fun recreateSessionForSizeChange(lens: LensInfo) {
        val dev = camera ?: return
        val ps = previewSurface ?: return
        val rr = rawReader ?: return
        if (deviceState == DeviceLifecycleState.CLOSING) return
        try { session?.close() } catch (_: Exception) {}
        session = null
        sessionCfg.configuredPreviewSize = null
        createSession(dev, ps, rr.surface, state.currentEpoch(), lens)
    }

    private fun closeRawReaderAsync(reader: ImageReader?) {
        if (reader == null) return
        if (rawReader === reader) {
            rawReader = null
            activeReaderId = readerIdGen.incrementAndGet()
        }
        // Coordinate reader closure on rawCopyHandler so no in-flight acquireNextImage() races close()!
        rawCopyHandler.post {
            try { reader.setOnImageAvailableListener(null, null) } catch (_: Throwable) {}
            try { reader.close() } catch (_: Throwable) {}
        }
    }

    private fun tearDownSessionAndReader(reason: String) {
        cancelTrialWatchdog()
        sessionCfg.sessionGen.incrementAndGet()
        sessionCfg.configuredPreviewSize = null
        vendorTrials.clearAllPendingTrials()
        onBeforeCloseCleanup(reason)
        try { session?.close() } catch (_: Exception) {}
        session = null
        closeRawReaderAsync(rawReader)
    }

    /**
     * Critical invariant: set `closingDevice = dev` BEFORE calling `dev.close`,
     * transition to `CLOSING`, and wait for identity-matched `onClosed(device)` where
     * `device === closingDevice` (NEVER filtered by new epoch or logical ID!).
     */
    private fun armCloseWatchdog(dev: CameraDevice) {
        cancelCloseWatchdog()
        val wd = Runnable {
            closeWatchdogRunnable = null
            if (closingDevice === dev) {
                Log.w(TAG, "onClosed() watchdog fired for device ${dev.id}; draining pending state")
                closingDevice = null
                deviceState = DeviceLifecycleState.CLOSED
                drainPendingOpenOrShutdown()
            }
        }
        closeWatchdogRunnable = wd
        handler.postDelayed(wd, CLOSE_WATCHDOG_MS)
    }

    private fun closeDeviceWithWatchdog(dev: CameraDevice) {
        closingDevice = dev
        deviceState = DeviceLifecycleState.CLOSING
        armCloseWatchdog(dev)
        try {
            dev.close()
        } catch (e: Exception) {
            Log.w(TAG, "CameraDevice.close() threw: ${e.message}")
            handleDeviceClosedCallback(dev)
        }
    }

    private fun beginCloseDevice(reason: String) {
        val dev = camera
        state.bumpEpoch()
        tearDownSessionAndReader(reason)
        camera = null
        if (dev == null) {
            deviceState = DeviceLifecycleState.CLOSED
            drainPendingOpenOrShutdown()
            return
        }
        closeDeviceWithWatchdog(dev)
    }

    private fun handleDeviceClosedCallback(dev: CameraDevice) {
        if (dev !== closingDevice) return
        cancelCloseWatchdog()
        closingDevice = null
        deviceState = DeviceLifecycleState.CLOSED
        drainPendingOpenOrShutdown()
    }

    private fun drainPendingOpenOrShutdown() {
        if (shutdownRequested) {
            finishTerminalShutdown()
            return
        }
        if (pendingOpenRequested) {
            val next = pendingOpenLens
            pendingOpenLens = null
            pendingOpenRequested = false
            if (next != null) {
                openLensImmediate(next)
            }
        }
    }

    private fun finishTerminalShutdown() {
        cancelRetryOpen()
        cancelCloseWatchdog()
        cancelTrialWatchdog()
        rawCopyHandler.post {
            try { rawCopyThread.quitSafely() } catch (_: Throwable) {}
        }
        onTerminalShutdownComplete()
    }

    @SuppressLint("MissingPermission")
    private fun openLensImmediate(requestedLens: LensInfo) {
        if (shutdownRequested) return
        val effRawFmt = resolveEffectiveRawFormat(requestedLens)
        val lens = if (effRawFmt == requestedLens.rawFormat) requestedLens else requestedLens.copy(rawFormat = effRawFmt)
        val epoch = state.bumpEpoch()
        openingEpoch = epoch
        deviceState = DeviceLifecycleState.OPENING
        state.currentLens = lens
        state.hasValidAeReading = false
        state.lastExposureNs = 8_333_333L
        state.lastIso = 100
        state.lastPostRawBoost = 100
        state.lastDynWhiteLevel = lensRegistry.getCharacteristics(lens.logicalId)
            ?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        state.lastColorTransform = null
        state.lastColorGains = null
        state.lastAwbState = android.hardware.camera2.CaptureResult.CONTROL_AWB_STATE_INACTIVE
        state.lastPaeSolution = null
        state.lastPreviewTonemapCurve = null
        val nowElapsed = SystemClock.elapsedRealtime()
        state.lastEvChangeMs = nowElapsed
        state.lastPreviewAeChangeMs = 0L
        state.lastLensOrHdrChangeMs = nowElapsed
        state.evOffset = state.evOffset.coerceIn(lens.evMinStep, lens.evMaxStep)
        sessionCfg.resetExposureThrottle()
        sessionCfg.updateThermalState(state.currentThermalStatus, ThermalHeadroomCache.peek())
        state.activeFpsRange = sessionCfg.chooseFpsRange(lens.logicalId, state.prefer60Fps)
        state.effectiveFps = state.activeFpsRange.upper.coerceIn(15, 60)
        state.bumpSettingsRev()
        state.publish()

        // P2-02: Dispose any superseded ImageReader before allocating a new one!
        closeRawReaderAsync(rawReader)
        // CAM-03: Right-sized ImageReader for outstanding HAL-owned images (2 large / 4 binned),
        // strictly preserving the 4-argument ImageReader (never forcing GPU-sampled usage on RAW!).
        val mp = lens.rawSize.width.toLong() * lens.rawSize.height.toLong()
        val maxImgs = if (mp > 16_000_000L) 2 else 4
        val rr = try {
            ImageReader.newInstance(lens.rawSize.width, lens.rawSize.height, lens.rawFormat, maxImgs)
        } catch (e: Exception) {
            deviceState = DeviceLifecycleState.CLOSED
            openingEpoch = -1L
            onStatus("RAW 缓冲创建失败 (${lens.rawSize.width}×${lens.rawSize.height}): ${e.message}")
            return
        }
        ahbRawReaderActive = false
        val readerId = readerIdGen.incrementAndGet()
        activeReaderId = readerId
        rawReader = rr

        // CAM-03 + P1-02: Offload RAW buffer copies to dedicated bounded `rawstock-raw-copy` thread.
        // Atomically establish active shot identity, retain `ShotAdmissionToken`, and call
        // `ImageReader.acquireNextImage()` under pure leaf `burstCtrl.rawAcquireLock` so no listener
        // iteration can ever cross cancel/commit/begin boundaries, acquire a successor's image in a
        // stale branch, or attribute an allocation failure to a successor shot!
        rr.setOnImageAvailableListener({ reader ->
            if (readerId != activeReaderId) return@setOnImageAvailableListener
            while (true) {
                var img: android.media.Image? = null
                var activeShot: ActiveBurst? = null
                var copyLease: ShotAdmissionToken? = null
                var releaseLeaseOutsideLock = false
                var discardedStale = false
                var discardedStaleTs = 0L

                synchronized(burstCtrl.rawAcquireLock) {
                    val cur = burstCtrl.active
                    if (readerId != activeReaderId || epoch != state.currentEpoch() ||
                        cur == null || cur.epoch != epoch || isRawCopyDraining()
                    ) {
                        val stale = try { reader.acquireNextImage() } catch (_: Exception) { null }
                        if (stale != null) {
                            discardedStale = true
                            try {
                                val ts = stale.timestamp
                                if (ts > 0L && cur == null) discardedStaleTs = ts
                            } finally {
                                stale.close()
                            }
                        }
                    } else {
                        val lease = cur.admissionLease
                        if (lease != null && !lease.tryRetain()) {
                            val stale = try { reader.acquireNextImage() } catch (_: Exception) { null }
                            if (stale != null) {
                                discardedStale = true
                                try {
                                    val ts = stale.timestamp
                                    if (ts > 0L) discardedStaleTs = ts
                                } finally {
                                    stale.close()
                                }
                            }
                        } else {
                            val acquired = try { reader.acquireNextImage() } catch (_: Exception) { null }
                            if (acquired == null) {
                                copyLease = lease
                                releaseLeaseOutsideLock = (lease != null)
                            } else {
                                img = acquired
                                activeShot = cur
                                copyLease = lease
                            }
                        }
                    }
                }

                if (releaseLeaseOutsideLock) {
                    copyLease?.release()
                    break
                }
                if (discardedStale) {
                    if (discardedStaleTs > 0L) burstCtrl.recordCancelledTimestamp(epoch, discardedStaleTs)
                    continue
                }
                val acquiredImg = img ?: break
                val shot = activeShot!!
                val shotId = shot.shotId
                var leaseTransferred = false
                try {
                    try {
                        val imgTs = acquiredImg.timestamp
                        if (readerId != activeReaderId || epoch != state.currentEpoch() ||
                            burstCtrl.active !== shot || isRawCopyDraining() ||
                            imgTs <= 0L || burstCtrl.isCancelledTimestamp(epoch, imgTs) ||
                            (shot.lens.timestampIsRealtime && shot.startRealtimeNs > 0L &&
                                imgTs < shot.startRealtimeNs - 50_000_000L)
                        ) {
                            // Only record cancelled timestamp when no live successor owns the reader.
                            if (imgTs > 0L && (burstCtrl.active == null || isRawCopyDraining())) {
                                burstCtrl.recordCancelledTimestamp(epoch, imgTs)
                            }
                            continue
                        }
                        val plane = acquiredImg.planes[0]
                        val src = plane.buffer.apply { rewind() }
                        val nBytes = src.remaining()
                        if (nBytes <= 0) continue
                        rawByteSizeByLens["${lens.logicalId}:${lens.rawFormat}"] = nBytes
                        val arrivedNs = System.nanoTime()
                        val poolGen = burstCtrl.poolGeneration()
                        val owned = burstCtrl.borrowRawBuffer(nBytes)
                        if (owned == null) {
                            val posted = handler.post {
                                try {
                                    onRawAllocFailed(readerId, epoch, shotId, imgTs, "RAW 缓冲分配失败 (${nBytes}B)")
                                } finally {
                                    copyLease?.release()
                                }
                            }
                            if (posted) leaseTransferred = true
                            break
                        }
                        var bufTransferred = false
                        try {
                            val tCopy = System.nanoTime()
                            owned.buffer.put(src).flip()
                            val copyUs = (System.nanoTime() - tCopy) / 1000L
                            val cf = CapturedFrame(owned, acquiredImg.width, acquiredImg.height, plane.rowStride, imgTs, poolGen)
                            val packet = RawCopiedFrame(
                                readerId = readerId,
                                epoch = epoch,
                                shotId = shotId,
                                poolGen = poolGen,
                                lensId = lens.logicalId,
                                frame = cf,
                                arrivedNs = arrivedNs,
                                copyUs = copyUs,
                                byteSize = nBytes
                            )
                            val posted = handler.post {
                                try {
                                    if (packet.readerId != activeReaderId || packet.epoch != state.currentEpoch()) {
                                        burstCtrl.recycleRawBuffer(packet.frame.owned, packet.poolGen)
                                        return@post
                                    }
                                    onRawFrameCopied(packet)
                                } finally {
                                    copyLease?.release()
                                }
                            }
                            if (posted) {
                                bufTransferred = true
                                leaseTransferred = true
                            }
                        } finally {
                            if (!bufTransferred) burstCtrl.recycleRawBuffer(owned, poolGen)
                        }
                    } finally {
                        acquiredImg.close()
                    }
                } finally {
                    if (!leaseTransferred) copyLease?.release()
                }
            }
        }, rawCopyHandler)

        try {
            manager.openCamera(lens.logicalId, object : CameraDevice.StateCallback() {
                override fun onOpened(dev: CameraDevice) {
                    val wasOpening = (epoch == openingEpoch)
                    if (wasOpening) openingEpoch = -1L
                    if (shutdownRequested || epoch != state.currentEpoch() || pendingOpenRequested) {
                        // Stale open (switch/close happened while OPENING): close its superseded reader & await onClosed(dev)!
                        if (rawReader === rr) closeRawReaderAsync(rr)
                        if (closingDevice == null && (wasOpening || deviceState == DeviceLifecycleState.OPENING)) {
                            closeDeviceWithWatchdog(dev)
                        } else {
                            try { dev.close() } catch (_: Exception) {}
                        }
                        return
                    }
                    openInUseRetries = 0
                    camera = dev
                    deviceState = DeviceLifecycleState.CONFIGURING
                    val ps = previewSurface
                    if (ps != null && rawReader === rr) {
                        createSession(dev, ps, rr.surface, epoch, lens)
                    } else {
                        onLensOpened(lens)
                    }
                }

                override fun onClosed(dev: CameraDevice) {
                    handleDeviceClosedCallback(dev)
                }

                override fun onDisconnected(dev: CameraDevice) {
                    val wasOpening = (epoch == openingEpoch)
                    if (wasOpening) openingEpoch = -1L
                    val isLive = (camera === dev) || (deviceState == DeviceLifecycleState.OPENING && wasOpening)
                    val isCurrent = (epoch == state.currentEpoch()) && !shutdownRequested
                    if (camera === dev) camera = null
                    if (isLive && isCurrent) {
                        sessionCfg.sessionGen.incrementAndGet()
                        tearDownSessionAndReader("相机连接断开")
                        onStatus("相机连接断开")
                    }
                    // Route matching device through closingDevice+watchdog so any reopen waits for onClosed(dev)!
                    if (closingDevice === dev) {
                        try { dev.close() } catch (_: Exception) { handleDeviceClosedCallback(dev) }
                    } else if (closingDevice == null && (isLive || wasOpening)) {
                        closeDeviceWithWatchdog(dev)
                    } else {
                        try { dev.close() } catch (_: Exception) {}
                    }
                }

                override fun onError(dev: CameraDevice, error: Int) {
                    val wasOpening = (epoch == openingEpoch)
                    if (wasOpening) openingEpoch = -1L
                    val isLive = (camera === dev) || (deviceState == DeviceLifecycleState.OPENING && wasOpening)
                    val isCurrent = (epoch == state.currentEpoch()) && !shutdownRequested
                    val curHw = vendorTrials.activeHwHdr
                    val curVt = vendorTrials.vlabTrialActive
                    if (camera === dev) camera = null
                    if (isLive && isCurrent) {
                        sessionCfg.sessionGen.incrementAndGet()
                        tearDownSessionAndReader("相机异常 ($error)")
                    }
                    // Establish CLOSING + closeDeviceWithWatchdog BEFORE trial fallback / retry requests reopen,
                    // so requestOpen() queues cleanly in pendingOpenLens behind onClosed(dev) without racing!
                    if (closingDevice === dev) {
                        try { dev.close() } catch (_: Exception) { handleDeviceClosedCallback(dev) }
                    } else if (closingDevice == null && (isLive || wasOpening)) {
                        closeDeviceWithWatchdog(dev)
                    } else {
                        try { dev.close() } catch (_: Exception) {}
                    }
                    if (isCurrent) {
                        val willSilentRetry = error == ERROR_CAMERA_IN_USE && openInUseRetries < 2 && previewReady
                        if (!willSilentRetry) {
                            onStatus("相机异常 ($error)")
                        }
                        val transient = error == ERROR_CAMERA_IN_USE || error == ERROR_MAX_CAMERAS_IN_USE || error == ERROR_CAMERA_DISABLED
                        when {
                            willSilentRetry -> {
                                vendorTrials.clearAllPendingTrials()
                                val delayMs = if (openInUseRetries == 0) 150L else 400L
                                openInUseRetries++
                                val retry = Runnable {
                                    retryOpenRunnable = null
                                    if (!shutdownRequested && previewReady && camera == null) {
                                        requestOpen(lens, resetRetries = false)
                                    }
                                }
                                cancelRetryOpen()
                                retryOpenRunnable = retry
                                handler.postDelayed(retry, delayMs)
                            }
                            transient -> vendorTrials.clearAllPendingTrials()
                            curHw?.trial == true -> markTrialFailedAndReopen(curHw, "device$error", epoch)
                            curVt?.trial == true -> markTrialFailedAndReopen(curVt, "device$error", epoch)
                        }
                    }
                }
            }, handler)
        } catch (e: Exception) {
            openingEpoch = -1L
            tearDownSessionAndReader("打开相机失败")
            deviceState = DeviceLifecycleState.CLOSED
            onStatus("打开相机失败: ${e.message}")
        }
    }

    fun markTrialFailedAndReopen(trial: VendorTrial, reason: String, expectedEpoch: Long) {
        if (expectedEpoch != state.currentEpoch() || shutdownRequested) return
        cancelTrialWatchdog()
        vendorTrials.markFailed(trial, reason)
        val lbl = state.currentLens?.label ?: trial.camId
        val msg = "$lbl ${trial.kind} 不可用（$reason），已自动回退"
        if (trial.bucket == TrialBucket.HW_HDR) onHwHdrStatus(msg) else onVlabStatus(msg)
        state.currentLens?.let {
            if (trial.kind == "ISZ") onResidualZoomChanged(computeZoomSplit(it, state.requestedTotalZoom).second)
            requestOpen(it)
        }
    }

    fun createSession(
        dev: CameraDevice,
        previewSurf: Surface,
        rawSurf: Surface,
        epoch: Long,
        lens: LensInfo,
        overrideSize: Size? = null,
        allowP3: Boolean = true
    ) {
        if (epoch != state.currentEpoch() || camera !== dev || deviceState == DeviceLifecycleState.CLOSING) return
        cancelTrialWatchdog()
        deviceState = DeviceLifecycleState.CONFIGURING
        state.lastPreviewFrameNumber = -1L
        state.lastPreviewSensorTsNs = 0L
        vendorTrials.resetCounters()
        vendorTrials.vlabTrialActive = null
        val sGen = sessionCfg.sessionGen.incrementAndGet()

        val choice = vendorTrials.selectHwHdr(dev, lens, state.hwHdrPolicy, onHwHdrStatus)
        vendorTrials.activeHwHdr = choice
        var allowVlabTrial = (choice?.trial != true)
        val iszChoice = vendorTrials.selectVlab(dev, lens, keyIsz, "ISZ", lens.hasIszKey, lens.iszIsSessionKey, state.iszPolicy == 0, allowVlabTrial, onVlabStatus)
        if (iszChoice?.trial == true) allowVlabTrial = false
        val remosaicEligible = state.remosaicPolicy == 1 && (lens.rawSize.width.toLong() * lens.rawSize.height.toLong() > 20_000_000L)
        val rmChoice = vendorTrials.selectVlab(dev, lens, keyRemosaic, "REMOSAIC", lens.hasRemosaicKey, lens.remosaicIsSessionKey, remosaicEligible, allowVlabTrial, onVlabStatus)
        if (rmChoice?.trial == true) allowVlabTrial = false
        val idealRawChoice = vendorTrials.selectVlab(
            dev, lens, keyIdealRaw, "IDEAL_RAW", lens.hasIdealRawKey, lens.idealRawIsSessionKey,
            state.idealRawPolicy == 1, allowVlabTrial, onVlabStatus
        )
        vendorTrials.activeIsz = iszChoice
        vendorTrials.activeRemosaic = rmChoice
        vendorTrials.activeIdealRaw = idealRawChoice
        val vt = when {
            iszChoice?.trial == true -> iszChoice
            rmChoice?.trial == true -> rmChoice
            idealRawChoice?.trial == true -> idealRawChoice
            else -> null
        }
        vendorTrials.vlabTrialActive = vt
        val hasActiveTrial = (choice?.trial == true) || (vt != null)

        val effSize = overrideSize ?: sessionCfg.desiredPreviewSize(lens, state.activeFpsRange, state.currentThermalStatus)
        sessionCfg.configuredPreviewSize = effSize
        val effLens = if (effSize == lens.previewSize) lens else lens.copy(previewSize = effSize)
        onBeforeCreateSession(effLens)

        val retrySmaller: () -> Boolean = {
            val next = sessionCfg.nextDowngradeSize(lens, effSize, persistDowngrade = !hasActiveTrial)
            if (next != null) {
                handler.post {
                    if (epoch != state.currentEpoch() || sGen != sessionCfg.sessionGen.get() || camera !== dev ||
                        previewSurface !== previewSurf || rawReader?.surface !== rawSurf
                    ) return@post
                    onStatus("预览分辨率自动回退至 ${next.width}×${next.height}")
                    createSession(dev, previewSurf, rawSurf, epoch, lens, overrideSize = next, allowP3 = allowP3)
                }
                true
            } else false
        }

        val sc = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            listOf(OutputConfiguration(previewSurf), OutputConfiguration(rawSurf)),
            executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(ses: CameraCaptureSession) {
                    if (epoch != state.currentEpoch() || sGen != sessionCfg.sessionGen.get() || camera !== dev) {
                        try { ses.close() } catch (_: Exception) {}
                        return
                    }
                    session = ses
                    deviceState = DeviceLifecycleState.PREVIEW
                    state.activeSessionIsP3 = sessionCfg.activeSessionIsP3
                    state.publish()
                    onPreviewColorSpaceChanged(sessionCfg.activeSessionIsP3)
                    try {
                        onSessionConfigured(dev, ses, previewSurf, effLens)
                        val activeTrial = choice?.takeIf { it.trial } ?: vt
                        if (activeTrial != null) {
                            val wdMs = maxOf(6000L, 16L * (state.lastExposureNs / 1_000_000L).coerceAtLeast(33L))
                            val wd = Runnable {
                                if (epoch != state.currentEpoch() || sGen != sessionCfg.sessionGen.get()) return@Runnable
                                if (!vendorTrials.hasEnoughFrames(activeTrial)) {
                                    markTrialFailedAndReopen(activeTrial, "timeout", epoch)
                                }
                            }
                            trialWatchdog = wd
                            handler.postDelayed(wd, wdMs)
                        }
                        onLensOpened(effLens)
                        val hwTag = choice?.let { if (it.trial) " · 检测${it.kind}" else " · ${it.kind}" } ?: ""
                        val iszTag = iszChoice?.let { if (it.trial) " · 探ISZ" else " · ISZ" } ?: ""
                        val rmTag = rmChoice?.let { if (it.trial) " · 探RM" else " · RM" } ?: ""
                        val irTag = idealRawChoice?.let { if (it.trial) " · 探IdealRAW" else " · IdealRAW" } ?: ""
                        val rawTag = if (effLens.rawFormat == ImageFormat.RAW10) " · RAW10" else ""
                        val oisTag = if (effLens.supportsOisStab) " · OIS" else ""
                        onStatus("${effLens.label} 就绪 (${effLens.rawSize.width}×${effLens.rawSize.height} · 预览${effLens.previewSize.width}×${effLens.previewSize.height})$oisTag$rawTag$hwTag$iszTag$rmTag$irTag")
                    } catch (e: Exception) {
                        val activeTrial = choice?.takeIf { it.trial } ?: vt
                        if (activeTrial != null) markTrialFailedAndReopen(activeTrial, "preview_req", epoch)
                        else onStatus("预览启动失败: ${e.message}")
                    }
                }

                override fun onConfigureFailed(ses: CameraCaptureSession) {
                    if (epoch != state.currentEpoch() || sGen != sessionCfg.sessionGen.get() ||
                        camera !== dev || previewSurface !== previewSurf || rawReader?.surface !== rawSurf
                    ) return
                    if (allowP3 && sessionCfg.activeSessionIsP3) {
                        handler.post {
                            if (epoch == state.currentEpoch() && sGen == sessionCfg.sessionGen.get() &&
                                camera === dev && previewSurface === previewSurf && rawReader?.surface === rawSurf
                            ) {
                                createSession(dev, previewSurf, rawSurf, epoch, lens, overrideSize = effSize, allowP3 = false)
                            }
                        }
                        return
                    }
                    // Record RAW10 session fault independently of trial state and retry in native
                    // RAW16 first before blaming an unrelated vendor key trial!
                    if (lens.rawFormat == ImageFormat.RAW10 && lens.nativeRawFormat != ImageFormat.RAW10) {
                        raw10SessionFailedIds.add(lens.logicalId)
                        onStatus("${lens.label} RAW10 会话配置失败，已自动切回 16-bit RAW")
                        requestOpen(lens.copy(rawFormat = lens.nativeRawFormat))
                        return
                    }
                    if (!hasActiveTrial && retrySmaller()) return
                    val activeTrial = choice?.takeIf { it.trial } ?: vt
                    if (activeTrial != null) markTrialFailedAndReopen(activeTrial, "configure", epoch)
                    else onStatus("相机会话配置失败")
                }
            }
        )

        // Preserve exact ordering: sessionParameters -> DISPLAY_P3 -> support check -> createCaptureSession (P3-first fallback).
        // Always seed CONTROL_AE_TARGET_FPS_RANGE in sessionParameters so CamX configures the target
        // cadence at session creation instead of stalling to reconfigure on the first repeating request.
        val hasSessionKey = (choice?.isSessionKey == true) ||
            (iszChoice?.isSessionKey == true) ||
            (rmChoice?.isSessionKey == true) ||
            (idealRawChoice?.isSessionKey == true)
        try {
            sc.setSessionParameters(dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, state.activeFpsRange)
                choice?.takeIf { it.isSessionKey }?.apply?.invoke(this)
                iszChoice?.takeIf { it.isSessionKey }?.apply?.invoke(this)
                rmChoice?.takeIf { it.isSessionKey }?.apply?.invoke(this)
                idealRawChoice?.takeIf { it.isSessionKey }?.apply?.invoke(this)
            }.build())
        } catch (_: Exception) {
            if (hasSessionKey) {
                val failTrial = choice?.takeIf { it.trial } ?: vt?.takeIf { it.isSessionKey }
                if (failTrial != null) { markTrialFailedAndReopen(failTrial, "session_param", epoch); return }
            }
        }
        val p3On = if (allowP3) sessionCfg.configureColorSpaceIfSupported(dev, sc, lens, state.displaySupportsP3) else {
            sessionCfg.activeSessionIsP3 = false; false
        }
        val activeTrial = choice?.takeIf { it.trial } ?: vt
        // Step 0: Unconditional Camera2 session pre-flight check before createCaptureSession.
        val sessionSupported = try { dev.isSessionConfigurationSupported(sc) } catch (_: Exception) { true }
        if (!sessionSupported) {
            if (p3On) {
                createSession(dev, previewSurf, rawSurf, epoch, lens, overrideSize = effSize, allowP3 = false)
                return
            }
            if (lens.rawFormat == ImageFormat.RAW10 && lens.nativeRawFormat != ImageFormat.RAW10) {
                raw10SessionFailedIds.add(lens.logicalId)
                onStatus("${lens.label} RAW10 会话不受支持，已自动切回 16-bit RAW")
                requestOpen(lens.copy(rawFormat = lens.nativeRawFormat))
                return
            }
            if (activeTrial != null) {
                markTrialFailedAndReopen(activeTrial, "unsupported", epoch)
                return
            }
            if (retrySmaller()) return
            onStatus("相机会话配置不受支持")
            return
        }
        if (activeTrial != null) {
            vendorTrials.markTrying(activeTrial)
            val msg = if (activeTrial.bucket == TrialBucket.HW_HDR) "${lens.label} 正在检测传感器硬件 HDR（${activeTrial.kind}）…"
            else "${lens.label} 正在探测 ${activeTrial.kind}…"
            if (activeTrial.bucket == TrialBucket.HW_HDR) onHwHdrStatus(msg) else onVlabStatus(msg)
        }
        try {
            dev.createCaptureSession(sc)
        } catch (e: Exception) {
            if (p3On) {
                createSession(dev, previewSurf, rawSurf, epoch, lens, overrideSize = effSize, allowP3 = false)
                return
            }
            if (lens.rawFormat == ImageFormat.RAW10 && lens.nativeRawFormat != ImageFormat.RAW10) {
                raw10SessionFailedIds.add(lens.logicalId)
                onStatus("${lens.label} RAW10 会话异常，已自动切回 16-bit RAW")
                requestOpen(lens.copy(rawFormat = lens.nativeRawFormat))
                return
            }
            if (!hasActiveTrial && retrySmaller()) return
            if (activeTrial != null) markTrialFailedAndReopen(activeTrial, "create_exc", epoch)
            else onStatus("创建会话失败: ${e.message}")
        }
    }
}
