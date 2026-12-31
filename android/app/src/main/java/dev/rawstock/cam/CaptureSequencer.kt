package dev.rawstock.cam

import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.Handler
import android.os.SystemClock
import android.util.Log
import org.json.JSONObject
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

/**
 * Owns shot admission, pre-capture AF handoff (`CAM-01`), fast `AE_ON` gate (`CAM-02`),
 * base-first `AE_OFF`-only exposure bracketing (`CAM-03`), strict `SENSOR_TIMESTAMP` 1-to-1
 * image/result pairing BEFORE finalization, bounded drain grace + graceful `N-1` partial-burst
 * commit, `CAM-04` VF snapshot matching, and incremental `BurstAlignSession` feeding (`PERF-03`).
 *
 * Strictly confined to the `rawstock-cam2` HandlerThread.
 */
internal class CaptureSequencer(
    private val state: CameraStateStore,
    private val deviceMgr: CameraDeviceManager,
    private val threeA: ThreeAController,
    private val colorAssist: PreviewColorAssist,
    private val developExec: StillDevelopExecutor,
    private val burstCtrl: BurstCoordinator,
    private val lensRegistry: LensRegistry,
    private val sessionCfg: SessionConfigurator,
    private val vendorTrials: VendorKeyTrialController,
    private val gyroTracker: GyroMotionTracker,
    private val handler: Handler,
    private val mainHandler: Handler,
    private val profilerProvider: () -> HardwareProfiler?,
    private val profExecProvider: () -> ExecutorService,
    private val previewCallbackProvider: () -> CameraCaptureSession.CaptureCallback,
    private val computeZoomSplit: (LensInfo?, Float) -> Pair<Float, Float>,
    private val computeLivePae: (LensInfo, CaptureMode, Int) -> PaeSolution,
    private val desiredFaceDetectMode: (LensInfo, Int) -> Int,
    private val applyHardwareAsics: (CaptureRequest.Builder, LensInfo, Float) -> Float,
    private val onStatus: (String) -> Unit,
    private val onPaeTelemetry: (PaeSolution?) -> Unit,
    private val onVlabStatus: (String) -> Unit,
    private val onResidualZoomChanged: (Float) -> Unit,
    private val onUpdateGyroRunState: () -> Unit,
    private val onCaptureLifecycleFinished: (keepObjectTemplate: Boolean, forceRestoreRepeating: Boolean) -> Unit,
    private val onMarkIszRuntimeFailed: (LensInfo, Float) -> Unit
) {
    private companion object {
        const val TAG = "RawstockCapSeq"
        const val RATIO_MINUS_1_25_EV = 0.4204482076 // 2^-1.25
        const val RATIO_MINUS_2_50_EV = 0.1767766953 // 2^-2.5
        const val DRAIN_GRACE_MS = 350L
    }

    private var cachedMinRawFrameDurNs = 0L
    private var cachedMinRawFrameKey = ""
    private var burstTimeoutRunnable: Runnable? = null
    private var drainGraceRunnable: Runnable? = null
    private var diagTimeoutRunnable: Runnable? = null
    private var reservedShotId: Long = -1L
    private var pendingPreAfShotId: Long = -1L
    private var pendingPreAfAbort: ((String) -> Unit)? = null

    fun isBusy(): Boolean = reservedShotId >= 0L || burstCtrl.isBusy() || deviceMgr.isRawCopyDraining()

    private fun cancelTimers() {
        burstTimeoutRunnable?.let { handler.removeCallbacks(it) }
        burstTimeoutRunnable = null
        drainGraceRunnable?.let { handler.removeCallbacks(it) }
        drainGraceRunnable = null
        diagTimeoutRunnable?.let { handler.removeCallbacks(it) }
        diagTimeoutRunnable = null
    }

    /**
     * Aborts the active shot (or pending AF wait) cleanly. Explicit cancellations NEVER become
     * partial-burst successes (strict state invariant).
     */
    fun abortActiveShot(reason: String, onlyShotId: Long? = null, drainRefresh: Boolean = true): ActiveBurst? {
        if (onlyShotId != null && reservedShotId != onlyShotId && burstCtrl.active?.shotId != onlyShotId) {
            return null
        }
        cancelTimers()
        threeA.cancelPreCaptureAf(invokeCallback = false)
        val preFail = if (pendingPreAfAbort != null && (onlyShotId == null || pendingPreAfShotId == onlyShotId)) {
            val cb = pendingPreAfAbort
            pendingPreAfAbort = null
            pendingPreAfShotId = -1L
            cb
        } else null
        if (onlyShotId == null || reservedShotId == onlyShotId) {
            reservedShotId = -1L
        }
        gyroTracker.setBurstHighRate(false)
        val aborted = burstCtrl.cancelPending(
            reason = reason,
            onlyShotId = onlyShotId,
            onDetachedUnderLock = { deviceMgr.markRawCopyDrainingUnderLock() }
        )
        if (aborted == null && preFail != null) {
            preFail(reason)
        }
        developExec.cleanupPreInsertedMediaAsync(aborted)
        if (aborted != null) {
            if (drainRefresh) {
                // P2-03: Cancel outstanding HAL requests BEFORE posting the raw-copy drain barrier
                // so a cancelled long-exposure or burst sequence stops producing frames cleanly.
                try { deviceMgr.session?.abortCaptures() } catch (_: Exception) {}
            }
            // P1-02: Retain FIFO raw-copy drain barrier lease BEFORE transferring/releasing primary lease!
            deviceMgr.postRawCopyDrainBarrier(aborted.admissionLease, drainAlreadyMarked = true)
            developExec.destroyIncrementalAlignSessionAsync(
                aborted.alignSession,
                aborted.alignBarrierFuture,
                aborted.takeAdmissionToken()
            )
        }
        if (aborted?.useHeic10Bit == true) HeicHwEncoder.releaseWarmCodec()
        if (drainRefresh) {
            onUpdateGyroRunState()
            onCaptureLifecycleFinished(true, aborted != null)
        }
        return aborted
    }

    /**
     * P1-02: Corroborates RAW allocation failure ownership against both `shotId` and HAL-started
     * sensor timestamps before aborting the active shot, ensuring a stray image from a cancelled
     * predecessor can NEVER abort a successor shot.
     */
    fun onRawAllocFailed(epoch: Long, shotId: Long, imgTs: Long, msg: String) {
        val active = burstCtrl.active ?: return
        if (epoch != state.currentEpoch() || active.epoch != epoch || active.shotId != shotId) return
        if (imgTs <= 0L || burstCtrl.isCancelledTimestamp(epoch, imgTs)) return
        if (!active.startedSensorTimestamps.contains(imgTs)) {
            Log.w(TAG, "Ignoring uncorroborated RAW alloc failure for shot=$shotId imgTs=$imgTs (started=${active.startedSensorTimestamps.size})")
            return
        }
        abortActiveShot(msg, onlyShotId = shotId, drainRefresh = true)
    }

    /** Called on `rawstock-cam2` when `rawstock-raw-copy` finishes copying a RAW frame from `ImageReader`. */
    fun onRawFrameCopied(packet: RawCopiedFrame) {
        val active = burstCtrl.active
        if (active == null || active.epoch != packet.epoch || active.shotId != packet.shotId) {
            burstCtrl.recycleRawBuffer(packet.frame.owned, packet.poolGen)
            return
        }
        val ts = packet.frame.timestampNs
        if (ts <= 0L || burstCtrl.isCancelledTimestamp(packet.epoch, ts) || !active.seenImageTs.add(ts)) {
            burstCtrl.recycleRawBuffer(packet.frame.owned, packet.poolGen)
            return
        }
        if (active.lens.timestampIsRealtime && active.startRealtimeNs > 0L && ts < active.startRealtimeNs - 50_000_000L) {
            burstCtrl.recycleRawBuffer(packet.frame.owned, packet.poolGen)
            return
        }
        if (active.profiling) {
            if (active.firstFrameNs == 0L) active.firstFrameNs = packet.arrivedNs
            active.lastFrameNs = packet.arrivedNs
            active.bufCopyUs += packet.copyUs
        }
        if (active.firstImgSensorTsNs == 0L) active.firstImgSensorTsNs = ts

        val matchingRes = active.pendingResultsByTs.remove(ts)
        if (matchingRes != null) {
            onStrictPairMatched(active, packet.frame, matchingRes.first, matchingRes.second, packet.poolGen)
        } else {
            active.pendingImagesByTs[ts] = packet.frame
        }
    }

    private fun onResultReceived(active: ActiveBurst, res: TotalCaptureResult, tag: ShotRequestTag?) {
        if (burstCtrl.active !== active) return
        val ts = res.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
        if (ts <= 0L || !active.seenResultTs.add(ts)) return
        if (active.appliedFpsRangeStr.isEmpty()) {
            res.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE)?.let {
                active.appliedFpsRangeStr = "[${it.lower},${it.upper}]"
            }
        }
        val matchingImg = active.pendingImagesByTs.remove(ts)
        if (matchingImg != null) {
            onStrictPairMatched(active, matchingImg, res, tag, matchingImg.poolGen)
        } else {
            active.pendingResultsByTs[ts] = res to tag
        }
    }

    private fun onStrictPairMatched(
        active: ActiveBurst,
        frame: CapturedFrame,
        res: TotalCaptureResult,
        tag: ShotRequestTag?,
        poolGen: Int
    ) {
        if (burstCtrl.active !== active || active.paired.size >= active.expected) {
            burstCtrl.recycleRawBuffer(frame.owned, poolGen)
            return
        }
        val pair = PairedShotFrame(frame, res, tag)
        active.paired.add(pair)
        val isBaseFrame = tag?.isBase != false

        // Anchor base radiometry & CAM-04 VF snapshot strictly on the FIRST true base-exposure frame
        // (never on a short -1.25/-2.5 EV bracket that happened to arrive out-of-order from HAL!).
        val justAnchoredBase = isBaseFrame && active.baseAnchorResult == null
        if (justAnchoredBase) {
            try {
                active.baseAnchorResult = res
                val expMid = (res.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 2L
                active.baseAnchorTimestampNs = frame.timestampNs + expMid
                if (!active.meta.manualExposure && active.mode != CaptureMode.DIAG.wireName) {
                    val tVf = if (active.profiling) System.nanoTime() else 0L
                    // unified 250 ms VF freshness window matching Rust `has_vf_quantiles`!
                    val matchedVf = colorAssist.matchVfSnapshotForRefFrame(frame.timestampNs, maxDeltaNs = 250_000_000L)
                    if (matchedVf != null) {
                        // One upfront unified 250 ms online freshness predicate before
                        // storing ANY VF payload so rejected snapshots never affect HAL curve choice!
                        val vfOnlineFresh = if (matchedVf.sensorTsValid) {
                            kotlin.math.abs(matchedVf.snapAgeMs) <= 250
                        } else {
                            matchedVf.payloadAgeMs in 0..250
                        }
                        active.vfSnapAgeMs = matchedVf.snapAgeMs
                        active.vfPayloadAgeMs = matchedVf.payloadAgeMs
                        active.vfSensorTsValid = matchedVf.sensorTsValid
                        active.vfSelectBranch = matchedVf.selectBranch
                        if (vfOnlineFresh) {
                            active.vfQuantiles = matchedVf.quantiles.takeIf { it.size == 9 || it.size == 11 || it.size == 12 }
                            active.vfGrid16x12 = matchedVf.grid16x12?.takeIf { it.size == 192 }
                            active.vfRgb16x12 = matchedVf.rgbGrid16x12?.takeIf { it.size == 576 }
                        }
                    }
                    if (tVf > 0L) active.vfQuantUs = (System.nanoTime() - tVf) / 1000L
                }
            } catch (t: Throwable) {
                if (active.alignSession != null) {
                    active.paired.remove(pair)
                    burstCtrl.recycleRawBuffer(frame.owned, poolGen)
                }
                abortActiveShot("基帧预处理失败: ${t.message}", onlyShotId = active.shotId, drainRefresh = true)
                return
            }
        }

        // PERF-03: Feed strictly-paired burst frames directly into Rust BurstAlignSession during HAL readout,
        // guaranteeing frameIndex == 0 is ALWAYS a true base frame with full LSC/tonemap/VF sync metadata!
        val incSess = active.alignSession
        if (incSess != null) {
            if (active.baseAnchorResult == null) {
                // Short bracket arrived before any base frame: hold briefly until base frame establishes anchor.
                active.deferredAlignPairs.add(pair to poolGen)
            } else {
                val frameIdx = active.alignEnqueuedCount++
                active.alignEnqueuedPairs.add(pair)
                val fut = developExec.enqueueIncrementalAlignFrame(active, incSess, pair, frameIdx, poolGen)
                if (fut != null) active.alignBarrierFuture = fut
                if (justAnchoredBase && active.deferredAlignPairs.isNotEmpty()) {
                    for ((defPair, defGen) in active.deferredAlignPairs) {
                        val defIdx = active.alignEnqueuedCount++
                        active.alignEnqueuedPairs.add(defPair)
                        val defFut = developExec.enqueueIncrementalAlignFrame(active, incSess, defPair, defIdx, defGen)
                        if (defFut != null) active.alignBarrierFuture = defFut
                    }
                    active.deferredAlignPairs.clear()
                }
            }
        }

        if (active.expected > 1) {
            active.onFramesProgress(minOf(active.paired.size, active.expected), active.expected)
        }
        if (active.paired.size >= active.expected) {
            commitActiveShot(active, degradationReason = null)
        }
    }

    private fun scheduleDrainGrace(active: ActiveBurst) {
        drainGraceRunnable?.let { handler.removeCallbacks(it) }
        val r = Runnable {
            drainGraceRunnable = null
            if (burstCtrl.active === active) {
                attemptPartialOrAbort(active, "drain_grace")
            }
        }
        drainGraceRunnable = r
        handler.postDelayed(r, DRAIN_GRACE_MS)
    }

    /**
     * CAM-03 graceful partial-burst commit (`N-1` or `>= minMergeFrames`):
     * Commits ONLY when the surviving strictly-paired set contains a usable base frame AND meets
     * the mode's merge minimum (or single-frame fallback for HDR+ when >=1 base frame survived).
     * Explicit cancellation NEVER enters this path!
     */
    private fun attemptPartialOrAbort(active: ActiveBurst, trigger: String) {
        if (burstCtrl.active !== active) return
        val modeEnum = CaptureMode.fromWire(active.mode)
        val hasUsableBase = active.paired.any { p ->
            p.tag?.isBase == true || p.tag == null
        }
        val minRequired = if (modeEnum == CaptureMode.HDR_PLUS) 1 else CaptureModePolicy.minMergeFrames(modeEnum)
        if (active.paired.size >= minRequired && hasUsableBase && modeEnum != CaptureMode.DIAG) {
            val reason = "partial_${active.paired.size}_of_${active.expected}_$trigger"
            Log.w(TAG, "Committing partial burst for shot=${active.shotId}: $reason")
            commitActiveShot(active, degradationReason = reason)
        } else {
            val errMsg = if (trigger == "timeout") "拍摄超时，请重试" else "帧配对不足 (${active.paired.size}/${active.expected})"
            val curHw = vendorTrials.activeHwHdr
            val curVt = vendorTrials.vlabTrialActive
            val curEpoch = state.currentEpoch()
            abortActiveShot(errMsg, onlyShotId = active.shotId, drainRefresh = true)
            if (trigger == "timeout") {
                if (curHw != null && curHw.trial) {
                    deviceMgr.markTrialFailedAndReopen(curHw, "still_timeout", curEpoch)
                } else if (curVt != null && curVt.trial) {
                    deviceMgr.markTrialFailedAndReopen(curVt, "still_timeout", curEpoch)
                }
            }
        }
    }

    private fun commitActiveShot(active: ActiveBurst, degradationReason: String?) {
        val shot = burstCtrl.takeActiveForCommit(
            expectedShotId = active.shotId,
            onDetachedUnderLock = { deviceMgr.markRawCopyDrainingUnderLock() }
        ) ?: return
        cancelTimers()
        reservedShotId = -1L
        shot.degradationReason = degradationReason
        if (degradationReason != null) {
            shot.meta = shot.meta.copy(degradationReason = degradationReason)
        }
        // Discard any leftover unpaired images cleanly using each frame's borrow-time generation!
        val poolGen = burstCtrl.poolGeneration()
        for (orphan in shot.pendingImagesByTs.values) {
            burstCtrl.recycleRawBuffer(orphan.owned, orphan.poolGen)
        }
        shot.pendingImagesByTs.clear()
        shot.pendingResultsByTs.clear()
        if (shot.deferredAlignPairs.isNotEmpty()) {
            for ((defPair, defGen) in shot.deferredAlignPairs) {
                burstCtrl.recycleRawBuffer(defPair.frame.owned, defGen)
            }
            shot.deferredAlignPairs.clear()
        }

        // P2 closure: Post FIFO raw-copy drain barrier on normal commit too so no stale
        // `OnImageAvailableListener` iteration can cross normal completion into a successor shot!
        deviceMgr.postRawCopyDrainBarrier(shot.admissionLease, drainAlreadyMarked = true)

        gyroTracker.setBurstHighRate(false)
        onUpdateGyroRunState()
        // T1-9: Decouple viewfinder hold-prompt release from background develop permit queue!
        shot.onFramesCaptured(true)
        onCaptureLifecycleFinished(true, false)
        developExec.submitFinalizedShot(shot, poolGen)
    }

    /**
     * Main capture entrypoint (`CAM-01` -> `CAM-02` -> `CAM-03` -> `CAM-04` -> `CAM-05`).
     * Reserves `shotId` BEFORE entering `WaitingAfLock` so a second shutter press can never race AF!
     */
    fun captureMode(
        mode: CaptureMode,
        recipeJson: String,
        saveDng: Boolean,
        useHeic10Bit: Boolean,
        onFramesProgress: (done: Int, total: Int) -> Unit,
        onFramesCaptured: (ok: Boolean) -> Unit,
        onAfWaiting: () -> Unit = {},
        onCaptureStartedUi: () -> Unit = {},
        onDone: (CaptureOutcome) -> Unit
    ) {
        val tapNs = System.nanoTime()
        val failImmediate: (String, Boolean) -> Unit = { err, admissionBusy ->
            onFramesCaptured(false)
            mainHandler.post {
                onDone(
                    CaptureOutcome(
                        JSONObject().put("ok", false).put("error", err)
                            .apply { if (admissionBusy) put("admissionBusy", true) }.toString(),
                        null, null, ""
                    )
                )
            }
        }
        val dev = deviceMgr.camera ?: run { failImmediate("相机未就绪", false); return }
        val ses = deviceMgr.session ?: run { failImmediate("会话未就绪", false); return }
        val rr = deviceMgr.rawReader ?: run { failImmediate("RAW通道未就绪", false); return }
        val lens = state.currentLens ?: run { failImmediate("未选择镜头", false); return }
        val ps = deviceMgr.previewSurface ?: run { failImmediate("预览未就绪", false); return }
        if (isBusy()) {
            onStatus("正在处理上一张...")
            failImmediate("正在处理上一张...", true)
            return
        }

        // P1-02: Reserve bounded live-shot / native-burst memory budget BEFORE entering WaitingAfLock
        // or retaining RAW sessions (<= 2 single shots, <= 1 multi-frame burst ~240 MiB cap).
        val wantBurstBudget = mode.isBurst
        val admissionToken = burstCtrl.tryAcquireAdmission(isBurst = wantBurstBudget)
        if (admissionToken == null) {
            val busyMsg = if (wantBurstBudget) "上一组多帧合成处理中，请稍候..." else "后台保存队列繁忙，请稍候..."
            onStatus(busyMsg)
            failImmediate(busyMsg, true)
            return
        }
        val failWithRelease: (String) -> Unit = { err ->
            admissionToken.release()
            failImmediate(err, false)
        }

        // Reserve shot BEFORE entering WaitingAfLock (strict state invariant).
        val shotId = state.nextShotId()
        val shotEpoch = state.currentEpoch()
        reservedShotId = shotId
        pendingPreAfShotId = shotId
        pendingPreAfAbort = failWithRelease

        threeA.beginPreCaptureAf(
            shotId = shotId,
            cam = dev,
            ses = ses,
            ps = ps,
            lens = lens,
            afFocusPriority = state.afFocusPriority,
            isBurst = mode.isBurst,
            previewCallback = previewCallbackProvider(),
            applyAsics = { applyHardwareAsics(it, lens, state.requestedTotalZoom) },
            onWaitingAf = onAfWaiting
        ) { afWaitMs, afConverged ->
            val preAbort = if (pendingPreAfShotId == shotId) {
                val cb = pendingPreAfAbort
                pendingPreAfAbort = null
                pendingPreAfShotId = -1L
                cb
            } else null
            if (preAbort == null) {
                // Already aborted/completed via abortActiveShot during WAITING_AF_LOCK; ignore late callback!
                return@beginPreCaptureAf
            }
            if (reservedShotId != shotId || shotEpoch != state.currentEpoch() ||
                deviceMgr.camera !== dev || deviceMgr.session !== ses || deviceMgr.rawReader !== rr
            ) {
                if (reservedShotId == shotId) reservedShotId = -1L
                onCaptureLifecycleFinished(true, false)
                preAbort("相机状态已变更")
                return@beginPreCaptureAf
            }
            try {
                submitAfterAfSettled(
                    shotId = shotId,
                    shotEpoch = shotEpoch,
                    dev = dev,
                    ses = ses,
                    rr = rr,
                    lens = lens,
                    mode = mode,
                    recipeJson = recipeJson,
                    saveDng = saveDng,
                    useHeic10Bit = useHeic10Bit,
                    tapNs = tapNs,
                    afWaitMs = afWaitMs,
                    afConverged = afConverged,
                    admissionToken = admissionToken,
                    onFramesProgress = onFramesProgress,
                    onFramesCaptured = onFramesCaptured,
                    onCaptureStartedUi = onCaptureStartedUi,
                    onDone = onDone
                )
            } catch (t: Throwable) {
                if (burstCtrl.active?.shotId == shotId) {
                    abortActiveShot("拍摄启动失败: ${t.message}", onlyShotId = shotId, drainRefresh = true)
                } else {
                    if (reservedShotId == shotId) reservedShotId = -1L
                    onCaptureLifecycleFinished(true, false)
                    preAbort("拍摄启动失败: ${t.message}")
                }
            }
        }
    }

    private fun submitAfterAfSettled(
        shotId: Long,
        shotEpoch: Long,
        dev: CameraDevice,
        ses: CameraCaptureSession,
        rr: android.media.ImageReader,
        lens: LensInfo,
        mode: CaptureMode,
        recipeJson: String,
        saveDng: Boolean,
        useHeic10Bit: Boolean,
        tapNs: Long,
        afWaitMs: Long,
        afConverged: Boolean,
        admissionToken: ShotAdmissionToken,
        onFramesProgress: (done: Int, total: Int) -> Unit,
        onFramesCaptured: (ok: Boolean) -> Unit,
        onCaptureStartedUi: () -> Unit,
        onDone: (CaptureOutcome) -> Unit
    ) {
        val prof = profilerProvider()?.takeIf { it.isCollecting() }
        val preHwRef = prof?.let {
            AtomicReference<JSONObject?>(null).also { ref ->
                UiDispatch.runIoSafe(profExecProvider(), TAG, "preHwSnap") {
                    val (pb, pc) = burstCtrl.poolStats()
                    ref.set(it.readHardwareSnapshot(
                        includeThermalZones = false, rawPoolBytes = pb, rawPoolCount = pc,
                        p010PoolBytes = developExec.getP010PoolBytes(), rawPoolNativeCount = burstCtrl.poolNativeCount(),
                        callerKey = "preHw"
                    ))
                }
            }
        }

        val count = CaptureModePolicy.expectedBurstCount(mode, state.currentThermalStatus, state.hdrBurstPref)
        val mExp = state.manualExp
        val nowCaptureMs = SystemClock.elapsedRealtime()
        val aeSettled = nowCaptureMs - state.lastEvChangeMs >= 250L
        // Strict stability gate for asymmetric backlit pilot includes preview AE,
        // lens/HDR transitions, and zoom changes (never relying on user EV clock alone!).
        val pilotAeSettled = state.hasValidAeReading &&
            (nowCaptureMs - state.lastEvChangeMs) >= 350L &&
            (nowCaptureMs - state.lastPreviewAeChangeMs) >= 350L &&
            (nowCaptureMs - state.lastLensOrHdrChangeMs) >= 350L &&
            (nowCaptureMs - state.lastZoomChangeMs) >= 250L
        val canUsePae = !mExp.enabled && (state.paeMode != PaeProfile.HAL_AUTO || state.autoEttrEnabled) &&
            state.hasValidAeReading && aeSettled
        val paeSol = if (canUsePae) computeLivePae(lens, mode, count) else null
        if (paeSol != null) {
            state.lastPaeSolution = paeSol
            onPaeTelemetry(paeSol)
        }

        val gyroSeedSnap = state.gyroSeedEnabled
        if (gyroSeedSnap && mode.isBurst && !lens.supportsOisStab && !lens.supportsOisData && gyroTracker.hasGyro()) {
            gyroTracker.start(handler, highRateForNonOisCapture = true)
        }

        val (plannedHalZoom, _) = computeZoomSplit(lens, state.requestedTotalZoom)
        val iszActive = vendorTrials.activeIsz?.camId == lens.logicalId && plannedHalZoom > 1.01f
        val rmActive = vendorTrials.activeRemosaic?.camId == lens.logicalId
        val idealRawActive = vendorTrials.activeIdealRaw?.let { !it.trial && it.camId == lens.logicalId } == true
        val verifiedHw = vendorTrials.activeHwHdr?.takeIf { !it.trial && it.camId == lens.logicalId }
        val ch = lensRegistry.getCharacteristics(lens.logicalId)
        val awbLockAvail = ch?.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) ?: true
        val aeLockAvail = ch?.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) ?: true
        val awbReadyToLock = awbLockAvail && (
            state.lastAwbState == CaptureResult.CONTROL_AWB_STATE_CONVERGED ||
                state.lastAwbState == CaptureResult.CONTROL_AWB_STATE_LOCKED
            )

        val baseWl = ch?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        val hwHdrGt10Verified = verifiedHw != null &&
            (vendorTrials.observedGt10Bit(lens.logicalId, verifiedHw.keyName, baseWl) ||
                state.lastDynWhiteLevel > maxOf(1023, baseWl))
        val loficZeroClipFresh = hwHdrGt10Verified && colorAssist.isFreshZeroClipVerified(nowCaptureMs)

        val effHighlightTrim = if (state.meteringMode == MeteringMode.HIGHLIGHT) state.highlightAeStepOffset else 0

        // CAM-02: remove clip-only AE_OFF bypass (`ettrClipPct >= 2.0f` alone)
        // so backlit SINGLE rooms with 0 EV ETTR pullback stay on low-latency AE_ON instead of
        // paying a ~180 ms CamX AE_OFF stall; keep legitimate severe-clipping rescue (`ettrEv <= -0.12`).
        val ettrEv = paeSol?.ettrShiftEv ?: 0f
        val ettrClipPct = paeSol?.ettrClipPct ?: 0f
        val ettrWorthStall = (ettrEv >= 0.20f) || (ettrEv <= -0.15f) || (ettrEv <= -0.12f && ettrClipPct >= 3.0f)
        val negligibleEttr = !ettrWorthStall
        val paeMatchesHalSingle = paeSol == null || paeSol.bypassed || (
            abs(paeSol.shutterNs - state.lastExposureNs) <= (state.lastExposureNs * 0.08).toLong().coerceAtLeast(1_000L) &&
                abs(paeSol.iso - state.lastIso) <= (state.lastIso * 0.08).toInt().coerceAtLeast(1) &&
                paeSol.postRawBoost == state.lastPostRawBoost
            ) || (
            paeSol.evSavedStops >= -0.05 &&
                paeSol.evSavedStops < 0.45 &&
                state.lastExposureNs <= (paeSol.safeShutterNs * 1.05).toLong() &&
                !paeSol.flickerSnapped &&
                paeSol.postRawBoost == state.lastPostRawBoost
            ) || (
            state.paeMode == PaeProfile.ACTION_FAST &&
                state.lastExposureNs <= paeSol.safeShutterNs &&
                !paeSol.flickerSnapped &&
                paeSol.postRawBoost == state.lastPostRawBoost
            )
        val settledForAeOnFast = state.hasValidAeReading && (nowCaptureMs - state.lastEvChangeMs >= 400L)
        val singleNeedsAeLock = state.aeAfLocked || state.hasTapAeRegion || state.evOffset != 0 || effHighlightTrim != 0
        val singleAeOnFast = mode == CaptureMode.SINGLE && !mExp.enabled && negligibleEttr &&
            settledForAeOnFast && paeMatchesHalSingle && (!singleNeedsAeLock || aeLockAvail)

        // Uniform-exposure burst AE_ON_LOCK (SR2x only; bracketed HDR+/ULTRA always run AE_OFF!).
        // Relaxed daylight tolerance near base ISO avoids unnecessary AE_OFF pipeline stalls on settled SR2x.
        val paeMatchesHalSr2x = paeSol == null || paeSol.bypassed || (
            abs(paeSol.shutterNs - state.lastExposureNs) <= (state.lastExposureNs * 0.15).toLong().coerceAtLeast(1_000L) &&
                abs(paeSol.iso - state.lastIso) <= (state.lastIso * 0.15).toInt().coerceAtLeast(1) &&
                paeSol.postRawBoost == state.lastPostRawBoost
            ) || (
            abs(paeSol.evSavedStops) < 0.25 &&
                paeSol.halIso <= (lens.minIso * 3).coerceAtLeast(160)
            )
        val useBurstAeOnLock = mode == CaptureMode.SR2X && aeLockAvail && !mExp.enabled && negligibleEttr &&
            settledForAeOnFast && paeMatchesHalSr2x

        val plannedAeSrc = when {
            mExp.enabled -> "MANUAL"
            singleAeOnFast -> "AE_ON_FAST"
            useBurstAeOnLock -> "AE_ON_LOCK"
            paeSol != null -> "PAE"
            (mode.isBurst || state.evOffset != 0 || effHighlightTrim != 0) && state.hasValidAeReading && aeSettled -> "LOCK_EV"
            else -> "AE_ON"
        }
        val plannedAeOffReason = when {
            mExp.enabled -> "MANUAL"
            singleAeOnFast || useBurstAeOnLock || plannedAeSrc == "AE_ON" -> "NONE"
            mode == CaptureMode.ULTRA || mode == CaptureMode.HDR_PLUS -> "BRACKET_HDR"
            ettrWorthStall && ettrEv < 0f -> "ETTR_RESCUE"
            ettrWorthStall && ettrEv > 0f -> "ETTR_PUSH"
            !settledForAeOnFast -> "AE_UNSETTLED"
            paeSol != null && !paeMatchesHalSingle -> if (mode == CaptureMode.SR2X) "SR2X_PAE" else "PAE_EV_SAVED"
            else -> "LOCK_EV"
        }

        val wantFdMode = desiredFaceDetectMode(lens, state.currentThermalStatus)
        val wantFd = wantFdMode != CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        val allowZslForShot = state.systemZslEnabled && lens.supportsZsl && mode == CaptureMode.SINGLE &&
            !mExp.enabled && (paeSol == null || singleAeOnFast) && state.evOffset == 0 && effHighlightTrim == 0

        val metaSnap = BurstMetaSnapshot(
            previewExpNs = state.lastExposureNs,
            previewIso = state.lastIso,
            previewBoost = state.lastPostRawBoost,
            tonemapCurve = state.lastPreviewTonemapCurve,
            colorTransform = state.lastColorTransform,
            colorGains = state.lastColorGains,
            manualExposure = mExp.enabled,
            evOffset = state.evOffset,
            paeMode = state.paeMode,
            hwHdrActive = verifiedHw != null,
            hwHdrKind = verifiedHw?.kind ?: "OFF",
            hwHdrKey = verifiedHw?.keyName ?: "none",
            iszActive = iszActive,
            iszValueClass = vendorTrials.activeIsz?.valueClass,
            rmActive = rmActive,
            rmValueClass = vendorTrials.activeRemosaic?.valueClass,
            idealRawActive = idealRawActive,
            idealRawValueClass = vendorTrials.activeIdealRaw?.valueClass,
            isP3 = sessionCfg.activeSessionIsP3,
            rotationDeg = state.deviceRotationDeg,
            profilingActive = (prof != null),
            meteringMode = state.meteringMode.name,
            spotLinkAf = state.spotLinkAf,
            highlightAeTrimSteps = state.highlightAeStepOffset,
            awbLocked = (state.manualWbKelvin in 2000..10000) || awbReadyToLock,
            detectedFlickerHz = state.detectedFlickerHz,
            afWaitMs = afWaitMs,
            afConverged = afConverged
        )

        val active = ActiveBurst(
            shotId = shotId,
            epoch = shotEpoch,
            mode = mode.wireName,
            expected = count,
            lens = lens,
            startRealtimeNs = SystemClock.elapsedRealtimeNanos(),
            recipeJson = recipeJson,
            saveDng = saveDng,
            useHeic10Bit = useHeic10Bit,
            gyroSeedEnabled = gyroSeedSnap,
            vfQuantiles = null,
            paeSolution = if (singleAeOnFast || useBurstAeOnLock) null else paeSol,
            meta = metaSnap,
            halZoom = plannedHalZoom,
            totalZoom = state.requestedTotalZoom,
            iszActive = iszActive,
            remosaicActive = rmActive,
            tapNs = tapNs,
            vfQuantUs = 0L,
            profiling = (prof != null),
            preHwRef = preHwRef,
            reqPreviewFrameNum = state.lastPreviewFrameNumber,
            reqPreviewSensorTsNs = state.lastPreviewSensorTsNs,
            activeFpsRangeStr = "[${state.activeFpsRange.lower},${state.activeFpsRange.upper}]",
            prefer60FpsSnap = state.prefer60Fps,
            exposureFpsThrottledSnap = sessionCfg.isExposureFpsThrottled(),
            thermalFpsThrottledSnap = sessionCfg.isThermalFpsThrottled(),
            effectiveFpsSnap = state.effectiveFps,
            previewSizeStr = sessionCfg.configuredPreviewSize?.let { "${it.width}x${it.height}" } ?: "",
            thermalHeadroom10sSnap = ThermalHeadroomCache.peek(),
            zslDisabled = lens.supportsZsl && !allowZslForShot,
            aeSource = plannedAeSrc,
            aeOffReason = plannedAeOffReason,
            afStartState = threeA.afStateName(threeA.lastAfStartState),
            afLockPath = threeA.lastAfLockPath,
            awbMode = state.awbModeHint,
            fdOn = wantFd,
            fdMode = wantFdMode,
            subjectFocusMode = state.subjectFocusMode.name,
            hasAfRects = state.activeAfRects != null,
            hasAeRects = state.activeAeRects != null,
            onFramesProgress = { d, t -> mainHandler.post { onFramesProgress(d, t) } },
            onFramesCaptured = onFramesCaptured,
            onDone = { outcome -> mainHandler.post { onDone(outcome) } }
        )
        // Register active burst BEFORE opening native incremental align session so ownership is never orphaned.
        active.loficConfigured = (verifiedHw != null)
        active.loficGt10Verified = hwHdrGt10Verified
        active.loficZeroClipFresh = loficZeroClipFresh
        active.attachAdmissionToken(admissionToken)
        burstCtrl.begin(active)?.let { displaced ->
            developExec.cleanupPreInsertedMediaAsync(displaced)
            developExec.destroyIncrementalAlignSessionAsync(
                displaced.alignSession,
                displaced.alignBarrierFuture,
                displaced.takeAdmissionToken()
            )
        }
        // PERF-03: Open incremental BurstAlignSession for multi-frame bursts so CPU alignment overlaps HAL capture!
        if (mode.isBurst && count >= 2) {
            active.alignSession = developExec.openIncrementalAlignSession(count)
        }

        val plannedExpNs = when {
            mExp.enabled -> mExp.shutterNs
            paeSol != null -> paeSol.shutterNs
            else -> state.lastExposureNs
        }
        cancelTimers()
        val timeoutRun = Runnable {
            burstTimeoutRunnable = null
            if (burstCtrl.active === active) {
                attemptPartialOrAbort(active, "timeout")
            }
        }
        burstTimeoutRunnable = timeoutRun
        handler.postDelayed(
            timeoutRun,
            (6000L + count * (plannedExpNs / 1_000_000L).coerceAtLeast(1L) + 2500L).coerceIn(6000L, 45_000L)
        )

        val holdAfAuto = threeA.shouldHoldAfModeAuto()
        val inlineCafLockFrame0 = threeA.consumeInlineCafLockTrigger() && mode.isBurst && lens.supportsAf && !holdAfAuto
        val antibandingReq = threeA.resolveAntibandingRequestMode(lens)
        val mainsHz = threeA.effectiveMainsHz()
        val nrOffSupported = ch?.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)
            ?.contains(CaptureRequest.NOISE_REDUCTION_MODE_OFF) == true
        val edgeOffSupported = ch?.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)
            ?.contains(CaptureRequest.EDGE_MODE_OFF) == true

        fun makeStillReq(
            expNs: Long?,
            iso: Int?,
            manualBoost: Int? = null,
            lockAe: Boolean = false,
            tag: ShotRequestTag,
            inlineAfStart: Boolean = false
        ): CaptureRequest {
            return dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                setTag(tag)
                addTarget(rr.surface)
                applyHardwareAsics(this, lens, state.requestedTotalZoom)
                set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, antibandingReq)
                set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON)
                if (lens.supportsOisData) set(CaptureRequest.STATISTICS_OIS_DATA_MODE, CaptureRequest.STATISTICS_OIS_DATA_MODE_ON)
                if (lens.supportsHotPixelMap) set(CaptureRequest.STATISTICS_HOT_PIXEL_MAP_MODE, true)
                // RAW-only capture bypasses ISP YUV stages; disabling NR/Edge avoids unused IPE scheduling in QTI CamX.
                if (nrOffSupported) set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
                if (edgeOffSupported) set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
                if (state.manualWbKelvin in 2000..10000) {
                    val (wbGains, wbCcm) = threeA.kelvinToWbAndCcm(state.manualWbKelvin, lens)
                    if (wbCcm != null) {
                        set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
                        set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                        set(CaptureRequest.COLOR_CORRECTION_GAINS, wbGains)
                        set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, wbCcm)
                    }
                }
                if (expNs != null && iso != null) {
                    active.captureAeMode = when (active.captureAeMode) {
                        "", "AE_OFF" -> "AE_OFF"
                        else -> "MIXED"
                    }
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    // Keep repeating preview FPS range hint on AE_OFF stills to avoid HAL stream cadence reset.
                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, state.activeFpsRange)
                    // CAM-01: Only lock AWB when available AND converged/locked (never freeze cold-start AWB!).
                    if (state.manualWbKelvin !in 2000..10000 && awbReadyToLock) {
                        set(CaptureRequest.CONTROL_AWB_LOCK, true)
                    }
                    val clampedExp = expNs.coerceIn(lens.minExposureNs, lens.maxExposureNs)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, clampedExp)
                    set(CaptureRequest.SENSOR_SENSITIVITY, iso.coerceIn(lens.minIso, lens.maxIso))
                    if (clampedExp <= 33_333_333L) {
                        val minDurKey = "${lens.logicalId}:${lens.rawFormat}:${lens.rawSize.width}x${lens.rawSize.height}"
                        if (cachedMinRawFrameKey != minDurKey) {
                            cachedMinRawFrameKey = minDurKey
                            cachedMinRawFrameDurNs = try {
                                ch?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                                    ?.getOutputMinFrameDuration(lens.rawFormat, lens.rawSize) ?: 0L
                            } catch (_: Exception) { 0L }
                        }
                        val minPaceNs = 16_666_667L
                        set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(clampedExp, minPaceNs, cachedMinRawFrameDurNs))
                    }
                    if (lens.supportsPostRawBoost) {
                        val targetBoost = when {
                            manualBoost != null -> manualBoost
                            mExp.enabled -> 100
                            else -> state.lastPostRawBoost
                        }
                        set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, targetBoost.coerceIn(lens.minPostRawBoost, lens.maxPostRawBoost))
                    }
                } else {
                    active.captureAeMode = when (active.captureAeMode) {
                        "", "AE_ON" -> "AE_ON"
                        else -> "MIXED"
                    }
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    // Keep repeating preview FPS range on AE_ON stills so HAL avoids a 7-frame stream cadence reset!
                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, state.activeFpsRange)
                    val effEv = (state.evOffset + effHighlightTrim).coerceIn(lens.evMinStep, lens.evMaxStep)
                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, effEv)
                    if ((state.aeAfLocked || lockAe) && aeLockAvail) {
                        set(CaptureRequest.CONTROL_AE_LOCK, true)
                    }
                    if (state.manualWbKelvin !in 2000..10000 && awbReadyToLock) {
                        set(CaptureRequest.CONTROL_AWB_LOCK, true)
                    }
                }
                // CAM-01 + v2.0.0: Hold acquired AF mode across every burst request; fold atomic CAF lock
                // into burst frame 0 when PASSIVE_FOCUSED (`inlineAfStart = true`) to save 33-66 ms!
                if (lens.supportsAf) {
                    set(
                        CaptureRequest.CONTROL_AF_MODE,
                        if (holdAfAuto) CaptureRequest.CONTROL_AF_MODE_AUTO
                        else CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                    )
                    set(
                        CaptureRequest.CONTROL_AF_TRIGGER,
                        if (inlineAfStart) CaptureRequest.CONTROL_AF_TRIGGER_START
                        else CaptureRequest.CONTROL_AF_TRIGGER_IDLE
                    )
                    state.activeAfRects?.let { set(CaptureRequest.CONTROL_AF_REGIONS, it) }
                }
                state.activeAeRects?.let { set(CaptureRequest.CONTROL_AE_REGIONS, it) }
                if (lens.supportsZsl) set(CaptureRequest.CONTROL_ENABLE_ZSL, allowZslForShot)
            }.build()
        }

        val cb = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureStarted(s: CameraCaptureSession, r: CaptureRequest, timestamp: Long, frameNumber: Long) {
                val b = burstCtrl.active
                if (s !== deviceMgr.session || b !== active) {
                    if (timestamp > 0L) burstCtrl.recordCancelledTimestamp(active.epoch, timestamp)
                    return
                }
                if (timestamp > 0L) b.startedSensorTimestamps.add(timestamp)
                if (b.captureStartedNs == 0L) {
                    b.captureStartedNs = System.nanoTime()
                    b.captureStartedFrameNum = frameNumber
                    b.captureStartedSensorTsNs = timestamp
                    // CAM-04 + v2.0.0: Enqueue one non-blocking GL meter-FBO readback at capture start
                    // (even in M-mode so instant preview thumbnail is available; ADRC sync stays skipped in M-mode!).
                    if (b.mode != CaptureMode.DIAG.wireName) colorAssist.onCaptureStarted()
                    mainHandler.post { onCaptureStartedUi() }
                }
            }

            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
                val b = burstCtrl.active ?: return
                if (s !== deviceMgr.session || b !== active) return
                val tag = r.tag as? ShotRequestTag
                if (tag != null && tag.shotId != active.shotId) return
                onResultReceived(b, res, tag)
            }

            override fun onCaptureSequenceCompleted(s: CameraCaptureSession, sequenceId: Int, frameNumber: Long) {
                val b = burstCtrl.active ?: return
                if (s !== deviceMgr.session || b !== active) return
                b.sequenceCompleted = true
                threeA.markDraining()
                if (b.paired.size < b.expected) {
                    scheduleDrainGrace(b)
                }
            }

            override fun onCaptureSequenceAborted(s: CameraCaptureSession, sequenceId: Int) {
                val b = burstCtrl.active ?: return
                if (s !== deviceMgr.session || b !== active) return
                Log.w(TAG, "Capture sequence aborted by HAL for shot=${b.shotId} (paired=${b.paired.size}/${b.expected}, seqId=$sequenceId)")
                b.sequenceCompleted = true
                threeA.markDraining()
                val minReq = if (mode == CaptureMode.HDR_PLUS) 1 else CaptureModePolicy.minMergeFrames(mode)
                val hasUsableBase = b.paired.any { it.tag?.isBase == true || it.tag == null }
                if (mode.isBurst && b.paired.size >= minReq && hasUsableBase) {
                    scheduleDrainGrace(b)
                } else {
                    abortActiveShot("拍摄序列被系统中止", onlyShotId = active.shotId, drainRefresh = true)
                }
            }

            override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) {
                // race fix: require exact session AND active shot identity so an old failure
                // NEVER aborts a newer shot!
                val b = burstCtrl.active ?: return
                val tag = r.tag as? ShotRequestTag
                if (s !== deviceMgr.session || b !== active || (tag != null && tag.shotId != active.shotId)) return

                b.failedFrameCount++
                val remainingPossible = (b.expected - b.failedFrameCount).coerceAtLeast(0)
                val minReq = if (mode == CaptureMode.HDR_PLUS) 1 else CaptureModePolicy.minMergeFrames(mode)
                if (mode.isBurst && remainingPossible >= minReq) {
                    // Recoverable single-frame drop inside burst: let surviving frames finish & commit N-1!
                    Log.w(TAG, "Recoverable frame failure in shot=${b.shotId} (failed=${b.failedFrameCount}/${b.expected}, reason=${failure.reason})")
                    if (b.sequenceCompleted || b.paired.size >= remainingPossible) {
                        scheduleDrainGrace(b)
                    }
                    return
                }

                val curHw = vendorTrials.activeHwHdr?.takeIf { it.camId == lens.logicalId }
                val curVt = vendorTrials.vlabTrialActive?.takeIf { it.camId == lens.logicalId }
                val curHalZ = b.halZoom
                val curEpoch = state.currentEpoch()
                abortActiveShot("拍摄失败 (${failure.reason})", onlyShotId = active.shotId, drainRefresh = true)
                if (curHw?.trial == true && failure.reason != CaptureFailure.REASON_FLUSHED) {
                    deviceMgr.markTrialFailedAndReopen(curHw, "still_${failure.reason}", curEpoch)
                } else if (curVt?.trial == true && failure.reason != CaptureFailure.REASON_FLUSHED) {
                    deviceMgr.markTrialFailedAndReopen(curVt, "still_${failure.reason}", curEpoch)
                } else if (curHalZ > 1.01f && failure.reason != CaptureFailure.REASON_FLUSHED) {
                    onMarkIszRuntimeFailed(lens, curHalZ)
                }
            }
        }

        try {
            // CAM-04 + v2.0.0: Pre-enqueue a fresh pre-LUT GL viewfinder snapshot RIGHT before HAL capture submission
            // (works in M-mode too for instant preview thumbnails; M-mode radiometry/ADRC sync remains untouched!).
            if (mode != CaptureMode.DIAG) {
                colorAssist.onCaptureStarted()
            }
            val hasValidManualBase = mExp.enabled || paeSol != null || (state.hasValidAeReading && aeSettled)
            val bExp = if (mExp.enabled) mExp.shutterNs.coerceIn(lens.minExposureNs, lens.maxExposureNs) else (paeSol?.shutterNs ?: state.lastExposureNs)
            val bIso = if (mExp.enabled) mExp.iso.coerceIn(lens.minIso, lens.maxIso) else (paeSol?.iso ?: state.lastIso)
            val bBoost = if (mExp.enabled) 100 else (paeSol?.postRawBoost ?: state.lastPostRawBoost)

            when (mode) {
                CaptureMode.ULTRA, CaptureMode.HDR_PLUS -> {
                    val reqs = ArrayList<CaptureRequest>(count)
                    if (hasValidManualBase) {
                        // CAM-03: Base-first bracketing `[base×K, -1.25 EV, -2.5 EV]`; skip `-2.5 EV` on
                        // verified LOFIC + fresh zero clipping (or 2-frame budget), reallocating to base!
                        val includeMinus25 = count >= 3 && !loficZeroClipFresh
                        val includeMinus125 = count >= 2
                        val shortCount = (if (includeMinus125) 1 else 0) + (if (includeMinus25) 1 else 0)
                        val baseRepeats = (count - shortCount).coerceAtLeast(1)

                        // R3 P1-13: Controlled opt-in asymmetric backlit photon-bracketing pilot
                        // (+0.50..+0.70 EV, shutter-only). Require genuine fresh hardware gyro readings (never
                        // accelerometer fallback or callback-time-diluted FIFO batches!) and derive `safeNsForPilot`
                        // consistently from the same verified gyro stability tier.
                        val (pilotTier, pilotGyro) = gyroTracker.gyroOnlyStabilitySnapshot()
                        val unpushedBaseTuple: Triple<Long, Int, Int> = if (!mExp.enabled && paeSol != null && paeSol.ettrActive) {
                            val unpushedPae = ProgramAeSolver.solve(
                                halExpNs = state.lastExposureNs, halIso = state.lastIso, halBoost = state.lastPostRawBoost,
                                minExpNs = lens.minExposureNs, maxExpNs = lens.maxExposureNs,
                                minIso = lens.minIso, maxIso = lens.maxIso, maxAnalogIso = lens.maxAnalogIso.coerceIn(lens.minIso, lens.maxIso),
                                supportsPostRawBoost = lens.supportsPostRawBoost,
                                minPostRawBoost = lens.minPostRawBoost, maxPostRawBoost = lens.maxPostRawBoost,
                                equivFocal35mm = lens.equivFocal35mm, totalZoom = state.requestedTotalZoom,
                                oisActive = lens.supportsOisStab, stability = pilotTier, gyroRadS = pilotGyro,
                                captureMode = mode.wireName, paeMode = state.paeMode, burstCount = count,
                                mainsHz = mainsHz, ettrEnabled = false
                            )
                            Triple(unpushedPae.shutterNs, unpushedPae.iso, unpushedPae.postRawBoost)
                        } else {
                            Triple(bExp, bIso, bBoost)
                        }
                        val (pilotUnpushedExp, pilotUnpushedIso, pilotUnpushedBoost) = unpushedBaseTuple
                        val safeNsForPilot = ProgramAeSolver.computeSafeShutterNs(
                            lens.equivFocal35mm, state.requestedTotalZoom, lens.supportsOisStab,
                            pilotTier, mode.wireName, state.paeMode, count
                        ).first.coerceIn(lens.minExposureNs, lens.maxExposureNs)
                        val backlitPlan = ProgramAeSolver.planAsymmetricBacklitPush(
                            pilotEnabled = state.asymmetricBacklitPilotEnabled,
                            autoEttrEnabled = state.autoEttrEnabled,
                            aeSettled = pilotAeSettled,
                            mode = mode,
                            manualExposure = mExp.enabled,
                            evOffset = state.evOffset,
                            meteringMode = state.meteringMode,
                            baseRepeats = baseRepeats,
                            includeMinus125 = includeMinus125,
                            includeMinus25 = includeMinus25,
                            unpushedExpNs = pilotUnpushedExp,
                            unpushedIso = pilotUnpushedIso,
                            unpushedBoost = pilotUnpushedBoost,
                            safeShutterNs = safeNsForPilot,
                            minExpNs = lens.minExposureNs,
                            maxExpNs = lens.maxExposureNs,
                            minIso = lens.minIso,
                            maxIso = lens.maxIso,
                            stability = pilotTier,
                            gyroRadS = pilotGyro,
                            mainsHz = mainsHz,
                            ettrSnap = colorAssist.getLastEttrReadingTimestamped(),
                            nowMs = nowCaptureMs
                        )
                        active.backlitPushEligible = backlitPlan.eligible
                        active.backlitPushInhibitReason = backlitPlan.inhibitReason
                        active.backlitPushRequestedEv = backlitPlan.requestedEv
                        active.unpushedBaseExpNs = backlitPlan.unpushedExpNs
                        active.unpushedBaseIso = backlitPlan.unpushedIso
                        active.unpushedBaseBoost = backlitPlan.unpushedBoost
                        val effBaseExp = if (backlitPlan.eligible) backlitPlan.pushedExpNs else bExp
                        val effBaseIso = if (backlitPlan.eligible) backlitPlan.pushedIso else bIso
                        val effBaseBoost = if (backlitPlan.eligible) backlitPlan.pushedBoost else bBoost
                        val shortAnchorExp = if (backlitPlan.eligible) backlitPlan.unpushedExpNs else bExp
                        val shortAnchorIso = if (backlitPlan.eligible) backlitPlan.unpushedIso else bIso
                        val shortAnchorBoost = if (backlitPlan.eligible) backlitPlan.unpushedBoost else bBoost

                        var reqIdx = 0
                        repeat(baseRepeats) {
                            val idxNow = reqIdx++
                            reqs.add(
                                makeStillReq(
                                    effBaseExp, effBaseIso, manualBoost = effBaseBoost,
                                    tag = ShotRequestTag(shotId, idxNow, true, if (backlitPlan.eligible) "base_pushed" else "base"),
                                    inlineAfStart = (idxNow == 0 && inlineCafLockFrame0)
                                )
                            )
                        }
                        if (includeMinus125) {
                            // Strictly anchor short frame to true UNPUSHED base exposure!
                            val (mExpNs, mIso, mBoost) = ProgramAeSolver.solveShortFrame(
                                shortAnchorExp, shortAnchorIso, shortAnchorBoost, RATIO_MINUS_1_25_EV,
                                lens.minExposureNs, lens.maxExposureNs, lens.minIso, lens.maxIso, mainsHz
                            )
                            reqs.add(makeStillReq(mExpNs, mIso, manualBoost = mBoost, tag = ShotRequestTag(shotId, reqIdx++, false, "-1.25EV")))
                        }
                        if (includeMinus25) {
                            // Strictly anchor short frame to true UNPUSHED base exposure!
                            val (sExpNs, sIso, sBoost) = ProgramAeSolver.solveShortFrame(
                                shortAnchorExp, shortAnchorIso, shortAnchorBoost, RATIO_MINUS_2_50_EV,
                                lens.minExposureNs, lens.maxExposureNs, lens.minIso, lens.maxIso, mainsHz
                            )
                            reqs.add(makeStillReq(sExpNs, sIso, manualBoost = sBoost, tag = ShotRequestTag(shotId, reqIdx++, false, "-2.5EV")))
                        }
                    } else {
                        // CAM-03: ZERO broken AE_ON `ev-6`/`ev-3` pseudo-brackets; capture uniform AE_ON!
                        repeat(count) { i ->
                            reqs.add(
                                makeStillReq(
                                    null, null, lockAe = true,
                                    tag = ShotRequestTag(shotId, i, true, "ae_on_uniform"),
                                    inlineAfStart = (i == 0 && inlineCafLockFrame0)
                                )
                            )
                        }
                    }
                    active.reqSubNs = System.nanoTime()
                    ses.captureBurst(reqs, cb, handler)
                }
                CaptureMode.SR2X -> {
                    val reqs = List(count) { i ->
                        val tag = ShotRequestTag(shotId, i, true, "sr2x_base")
                        val af0 = (i == 0 && inlineCafLockFrame0)
                        when {
                            mExp.enabled -> makeStillReq(bExp, bIso, manualBoost = 100, tag = tag, inlineAfStart = af0)
                            useBurstAeOnLock -> makeStillReq(null, null, lockAe = true, tag = tag, inlineAfStart = af0)
                            paeSol != null -> makeStillReq(paeSol.shutterNs, paeSol.iso, manualBoost = paeSol.postRawBoost, tag = tag, inlineAfStart = af0)
                            hasValidManualBase -> makeStillReq(bExp, bIso, manualBoost = bBoost, tag = tag, inlineAfStart = af0)
                            else -> makeStillReq(null, null, lockAe = true, tag = tag, inlineAfStart = af0)
                        }
                    }
                    active.reqSubNs = System.nanoTime()
                    ses.captureBurst(reqs, cb, handler)
                }
                CaptureMode.SINGLE, CaptureMode.DIAG -> {
                    val lockEv = !mExp.enabled && (state.evOffset != 0 || effHighlightTrim != 0) && hasValidManualBase
                    val tag = ShotRequestTag(shotId, 0, true, "single")
                    val req = when {
                        mExp.enabled -> makeStillReq(bExp, bIso, manualBoost = 100, tag = tag)
                        singleAeOnFast -> makeStillReq(null, null, lockAe = singleNeedsAeLock, tag = tag)
                        paeSol != null -> makeStillReq(paeSol.shutterNs, paeSol.iso, manualBoost = paeSol.postRawBoost, tag = tag)
                        lockEv -> makeStillReq(bExp, bIso, manualBoost = bBoost, tag = tag)
                        else -> makeStillReq(null, null, lockAe = singleNeedsAeLock, tag = tag)
                    }
                    active.reqSubNs = System.nanoTime()
                    ses.capture(req, cb, handler)
                    if (useHeic10Bit && count == 1 && !saveDng &&
                        lens.rawSize.width.toLong() * lens.rawSize.height.toLong() <= 16_500_000L
                    ) {
                        val preRot = if (lens.facing == CameraCharacteristics.LENS_FACING_FRONT) {
                            (lens.sensorOrientation - metaSnap.rotationDeg + 360) % 360
                        } else (lens.sensorOrientation + metaSnap.rotationDeg) % 360
                        val preZoom = try { JSONObject(recipeJson).optDouble("digital_zoom", 1.0).toFloat() } catch (_: Exception) { 1.0f }
                        val (pcw, pch) = developExec.computeHeicCropSize(lens.rawSize.width, lens.rawSize.height, preZoom)
                        val pw = if (preRot == 90 || preRot == 270) pch else pcw
                        val ph = if (preRot == 90 || preRot == 270) pcw else pch
                        HeicHwEncoder.prewarmAsync(pw, ph, quality = 92)
                    }
                }
            }
            developExec.preInsertMediaAsync(active)
        } catch (e: Exception) {
            abortActiveShot(e.message ?: "拍摄请求异常", onlyShotId = active.shotId, drainRefresh = true)
        }
    }

    /** Captures 1 raw frame strictly into memory (zero gallery clutter) for AutoTune using strict timestamp pairing. */
    fun captureDiagnosticRaw(onResult: (Camera2Controller.DiagRawFrame?) -> Unit) {
        val dev = deviceMgr.camera
        val ses = deviceMgr.session
        val rr = deviceMgr.rawReader
        val lens = state.currentLens
        if (dev == null || ses == null || rr == null || lens == null || isBusy()) {
            onResult(null)
            return
        }
        val diagAdmission = burstCtrl.tryAcquireAdmission(isBurst = false)
        if (diagAdmission == null) {
            onResult(null)
            return
        }
        val verifiedHw = vendorTrials.activeHwHdr?.takeIf { !it.trial && it.camId == lens.logicalId }
        val metaSnap = BurstMetaSnapshot(
            previewExpNs = state.lastExposureNs, previewIso = state.lastIso, previewBoost = state.lastPostRawBoost,
            tonemapCurve = state.lastPreviewTonemapCurve, colorTransform = state.lastColorTransform, colorGains = state.lastColorGains,
            manualExposure = state.manualExp.enabled, evOffset = state.evOffset, paeMode = state.paeMode,
            hwHdrActive = verifiedHw != null, hwHdrKind = verifiedHw?.kind ?: "OFF", hwHdrKey = verifiedHw?.keyName ?: "none",
            iszActive = false, iszValueClass = null, rmActive = false, rmValueClass = null,
            isP3 = sessionCfg.activeSessionIsP3, rotationDeg = state.deviceRotationDeg, profilingActive = false
        )
        val diagDone = AtomicBoolean(false)
        val deliverDiag: (Camera2Controller.DiagRawFrame?) -> Unit = { frame ->
            if (diagDone.compareAndSet(false, true)) onResult(frame)
            else frame?.recycle()
        }
        val shotId = state.nextShotId()
        val shotEpoch = state.currentEpoch()
        reservedShotId = shotId
        val active = ActiveBurst(
            shotId = shotId, epoch = shotEpoch,
            mode = CaptureMode.DIAG.wireName, expected = 1, lens = lens,
            startRealtimeNs = SystemClock.elapsedRealtimeNanos(),
            recipeJson = "{}", saveDng = false, useHeic10Bit = false, vfQuantiles = null,
            paeSolution = null, meta = metaSnap, halZoom = 1.0f, totalZoom = 1.0f,
            iszActive = false, remosaicActive = false, tapNs = System.nanoTime(), vfQuantUs = 0L,
            profiling = false, preHwRef = null,
            onDiagFrame = deliverDiag,
            onFramesProgress = { _, _ -> },
            onFramesCaptured = { ok -> if (!ok) deliverDiag(null) },
            onDone = { _ -> }
        )
        active.attachAdmissionToken(diagAdmission)
        burstCtrl.begin(active)?.let { displaced ->
            developExec.cleanupPreInsertedMediaAsync(displaced)
            developExec.destroyIncrementalAlignSessionAsync(
                displaced.alignSession,
                displaced.alignBarrierFuture,
                displaced.takeAdmissionToken()
            )
        }
        val reqTag = ShotRequestTag(shotId, 0, true, "diag")
        val req = try {
            dev.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                setTag(reqTag)
                addTarget(rr.surface)
                applyHardwareAsics(this, lens, 1.0f)
                set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON)
                if (state.hasValidAeReading) {
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, state.lastExposureNs.coerceIn(lens.minExposureNs, lens.maxExposureNs))
                    set(CaptureRequest.SENSOR_SENSITIVITY, state.lastIso.coerceIn(lens.minIso, lens.maxIso))
                }
                if (lens.supportsZsl) set(CaptureRequest.CONTROL_ENABLE_ZSL, false)
            }.build()
        } catch (_: Exception) {
            abortActiveShot("diag req failed", onlyShotId = shotId, drainRefresh = true)
            deliverDiag(null)
            return
        }
        try {
            ses.capture(req, object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureStarted(s: CameraCaptureSession, r: CaptureRequest, timestamp: Long, frameNumber: Long) {
                    if (s !== deviceMgr.session || burstCtrl.active !== active) {
                        if (timestamp > 0L) burstCtrl.recordCancelledTimestamp(active.epoch, timestamp)
                        return
                    }
                    if (timestamp > 0L) active.startedSensorTimestamps.add(timestamp)
                    if (active.captureStartedNs == 0L) {
                        active.captureStartedNs = System.nanoTime()
                    }
                }
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
                    if (s !== deviceMgr.session || burstCtrl.active !== active) return
                    onResultReceived(active, res, reqTag)
                }
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) {
                    if (s !== deviceMgr.session || burstCtrl.active !== active) return
                    abortActiveShot("diag capture failed", onlyShotId = shotId, drainRefresh = true)
                    deliverDiag(null)
                }
                override fun onCaptureSequenceAborted(s: CameraCaptureSession, sequenceId: Int) {
                    if (s !== deviceMgr.session || burstCtrl.active !== active) return
                    abortActiveShot("diag sequence aborted", onlyShotId = shotId, drainRefresh = true)
                    deliverDiag(null)
                }
            }, handler)
        } catch (_: Exception) {
            abortActiveShot("diag submit failed", onlyShotId = shotId, drainRefresh = true)
            deliverDiag(null)
            return
        }
        diagTimeoutRunnable?.let { handler.removeCallbacks(it) }
        val dtRun = Runnable {
            diagTimeoutRunnable = null
            if (!diagDone.get() && burstCtrl.active === active) {
                abortActiveShot("diag timeout", onlyShotId = shotId, drainRefresh = true)
                deliverDiag(null)
            }
        }
        diagTimeoutRunnable = dtRun
        handler.postDelayed(dtRun, 5000L)
    }
}
