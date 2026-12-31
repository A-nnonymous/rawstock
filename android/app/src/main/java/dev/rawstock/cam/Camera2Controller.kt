package dev.rawstock.cam

import android.content.ContentUris
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.*
import android.hardware.camera2.params.MeteringRectangle
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.provider.MediaStore
import android.view.Surface
import org.json.JSONObject
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import kotlin.math.abs

data class CaptureOutcome(
    val statusJson: String,
    val jpgUri: Uri?,
    val dngUri: Uri?,
    val displayPath: String
)

/**
 * Public Camera2 façade for Android Camera2 RAW device.
 *
 * Delegates cohesive responsibilities to single-owner collaborators:
 * - [CameraStateStore]: single-writer `rawstock-cam2` state & immutable published [CameraSnapshot]
 * - [CameraDeviceManager]: serialized `onClosed()` lens-switch barrier, session creation & `rawstock-raw-copy`
 * - [ThreeAController]: CAM-01 pre-capture AF state machine, T1-7 flicker, T1-8 M-mode/HIGHLIGHT/SPOT, T1-9 ISZ sync
 * - [CaptureSequencer]: CAM-02 fast AE_ON, CAM-03 base-first brackets & strict timestamp pairing, PERF-03 incremental align
 * - [StillDevelopExecutor]: decoupled background develop, CAM-05 HEIC ICC+EXIF, PROF-01/T1-10 profiling
 * - [PreviewColorAssist]: bounded off-GL-thread CPU meter worker & CAM-04 sensor-timestamp VF ring matcher
 */
class Camera2Controller(
    private val context: Context,
    private val onStatus: (String) -> Unit,
    private val onLensOpened: (LensInfo) -> Unit = {},
    private val onBeforeCreateSession: (LensInfo) -> Unit = {},
    private val onPreviewColorSpaceChanged: (Boolean) -> Unit = {},
    private val onExposureTelemetry: (Long, Int) -> Unit = { _, _ -> },
    private val onAeAfLockChanged: (Boolean) -> Unit = {},
    private val onHwHdrStatus: (String) -> Unit = {},
    private val onPaeTelemetry: (PaeSolution?) -> Unit = {},
    private val onVlabStatus: (String) -> Unit = {},
    private val onResidualZoomChanged: (Float) -> Unit = {},
    private val onShotProfiled: (JSONObject) -> Unit = {},
    private val onEttrCadenceChanged: (Int) -> Unit = {},
    private val onEffectiveFpsChanged: (Int) -> Unit = {},
    private val onPreviewAdjustChanged: (wbR: Float, wbG: Float, wbB: Float, evGain: Float) -> Unit = { _, _, _, _ -> },
    private val onSubjectBoxesChanged: (List<SubjectBox>) -> Unit = {},
    private val onTapAfResult: (focused: Boolean) -> Unit = {},
    private val lutFilmFxProvider: (String) -> Pair<Float, Float> = { 0f to 0f }
) {
    private companion object {
        const val TAG = "Rawstock2"
        const val KEY_ISZ = "org.codeaurora.qcamera3.sessionParameters.EnableInsensorZoom"
        const val KEY_REMOSAIC = "com.xiaomi.control.qcfa.isSuperRemosaic"
        const val KEY_IDEAL_RAW = "org.codeaurora.qcamera3.sessionParameters.EnableIdealRAW"
    }

    class DiagRawFrame(
        val buffer: java.nio.ByteBuffer,
        val radiometryJson: String,
        val timestampNs: Long,
        val camId: String,
        val hwHdrKey: String?,
        private val onRecycle: () -> Unit
    ) {
        fun recycle() = onRecycle()
    }

    @Volatile private var profilerRef: HardwareProfiler? = null
    @Volatile private var onBeginVulkanYield: (Long) -> Unit = {}
    @Volatile private var onEndVulkanYield: () -> Unit = {}
    @Volatile private var onInvalidateEttrCache: () -> Unit = {}

    private val appCtx = context.applicationContext ?: context
    private val manager = appCtx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val powerManager = appCtx.getSystemService(Context.POWER_SERVICE) as? PowerManager
    private val thread = HandlerThread("rawstock-cam2").apply { start() }
    private val handler = Handler(thread.looper).apply {
        post {
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
        }
    }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val executor = Executor { handler.post(it) }

    @Volatile private var profExecCreated = false
    private val profExec by lazy {
        profExecCreated = true
        java.util.concurrent.ThreadPoolExecutor(
            1, 1, 6L, java.util.concurrent.TimeUnit.SECONDS,
            java.util.concurrent.LinkedBlockingQueue()
        ) { r ->
            Thread({
                try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
                try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
                r.run()
            }, "rawstock-cam2-prof").apply { isDaemon = true }
        }.apply { allowCoreThreadTimeOut(true) }
    }

    private val gyroTracker = GyroMotionTracker(appCtx)
    private val state = CameraStateStore()
    private val vendorTrials = VendorKeyTrialController(appCtx)
    private val diagStore = CaptureDiagStore(appCtx.filesDir)
    private val lensRegistry = LensRegistry(
        manager = manager,
        keyIsz = KEY_ISZ,
        keyRemosaic = KEY_REMOSAIC,
        keyIdealRaw = KEY_IDEAL_RAW,
        hwStateProvider = { id, k -> vendorTrials.getState(TrialBucket.HW_HDR, id, k) },
        vlabStateProvider = { id, k -> vendorTrials.getState(TrialBucket.VLAB, id, k) },
        displayShortSidePx = appCtx.resources.displayMetrics.let { minOf(it.widthPixels, it.heightPixels) }
    )
    private val sessionCfg = SessionConfigurator(lensRegistry)
    private val burstCtrl = BurstCoordinator()

    private val iszRuntimeFailedIds = ConcurrentHashMap.newKeySet<String>()
    private var pendingVlabChainAfterBurst: LensInfo? = null
    private var pendingRefreshAfterBurst = false
    private var pendingForceRefreshAfterBurst = false
    private var lastAppliedFdMode = CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF

    // Preview cadence, telemetry throttle, & EV-preview gain tracking (owned by rawstock-cam2)
    private val refreshPreviewDebounced = Runnable { refreshRepeatingFps() }
    private var lastTelemetryMs = 0L
    private var lastPaeTelemetryMs = 0L
    private var lastTonemapReadMs = 0L
    private var lastColorMetaReadMs = 0L
    private var lastDynWlReadMs = 0L
    private var lastPaeEmitKey = ""
    private var lastPaeEmitMs = 0L
    private var lastReportedExpNs = -1L
    private var lastReportedIso = -1
    private var lastEttrCadenceLevel = 1
    private var steadySinceMs = 0L
    private var lastReportedEffFps = -1
    private var lastFpsSwitchMs = 0L
    private var lastThermalSampleMs = 0L
    private var pendingFpsRefresh = false
    private var gyroPausedBrightDaylight = false
    @Volatile private var fpsNotifyRunnable: Runnable? = null

    private val previewEvLock = Any()
    private var prevEvGain = 1.0f

    // Subject focus tracking state (owned by rawstock-cam2)
    private val subjectTracker = SubjectFocusTracker()
    private val objMeterBuf = ByteArray(SubjectFocusTracker.METER_W * SubjectFocusTracker.METER_H * 4)
    @Volatile private var meterRgbaCopier: ((ByteArray) -> Long)? = null
    @Volatile private var onDemandMeterGrabber: ((ByteArray) -> Long)? = null
    @Volatile private var onSubjectTemplateChanged: ((Boolean) -> Unit)? = null
    private var lastReportedTemplateActive = false
    private var tapOverrideUntilMs = 0L
    private var lastSubjectBoxEmitMs = 0L
    private var lastObjTrackNs = 0L
    private var lastObjTrackWallMs = 0L
    private var subjectBoxesShowing = false
    private var subjectEmptyFrames = 0
    private var lastSubjectClearMs = 0L
    private var anchoredObjZoom = 1.0f

    private val threeA: ThreeAController = ThreeAController(
        state = state,
        lensRegistry = lensRegistry,
        sessionCfg = sessionCfg,
        handler = handler,
        mainHandler = mainHandler,
        onTapAfResult = onTapAfResult,
        onAeAfLockChanged = onAeAfLockChanged,
        onResidualZoomChanged = onResidualZoomChanged,
        computeZoomSplit = ::computeZoomSplit,
        requestRepeatingRefresh = { force -> refreshRepeatingFps(forceSubmit = force) }
    )

    private val colorAssist: PreviewColorAssist = PreviewColorAssist(
        camHandler = handler,
        currentEpochProvider = { state.currentEpoch() },
        currentSessionGenProvider = { sessionCfg.sessionGen.get() },
        currentSettingsRevProvider = { state.currentSettingsRev() },
        onPreviewWbChanged = { r, g, b ->
            val ev = synchronized(previewEvLock) { prevEvGain }
            onPreviewAdjustChanged(r, g, b, ev)
        },
        onHighlightMeasurement = { meas -> threeA.applyHighlightMeasurement(meas) }
    )

    private val developExec: StillDevelopExecutor = StillDevelopExecutor(
        context = context,
        lensRegistry = lensRegistry,
        vendorTrials = vendorTrials,
        diagStore = diagStore,
        burstCtrl = burstCtrl,
        gyroTracker = gyroTracker,
        keyIsz = KEY_ISZ,
        keyRemosaic = KEY_REMOSAIC,
        keyIdealRaw = KEY_IDEAL_RAW,
        profilerProvider = { profilerRef },
        profExecProvider = { profExec },
        onBeginVulkanYield = { quietMs -> onBeginVulkanYield(quietMs) },
        onEndVulkanYield = { onEndVulkanYield() },
        onShotProfiled = onShotProfiled,
        onObservedStillWhiteLevel = { camId, hwKey, wl -> recordObservedRawBitDepth(camId, hwKey, wl) },
        onRawBitDepthExceeded = { camId, wl -> onRawBitDepthExceededFromWorker(camId, wl) },
        lutFilmFxProvider = lutFilmFxProvider
    )

    private val deviceMgr: CameraDeviceManager = CameraDeviceManager(
        manager = manager,
        lensRegistry = lensRegistry,
        state = state,
        sessionCfg = sessionCfg,
        vendorTrials = vendorTrials,
        burstCtrl = burstCtrl,
        handler = handler,
        executor = executor,
        keyIsz = KEY_ISZ,
        keyRemosaic = KEY_REMOSAIC,
        keyIdealRaw = KEY_IDEAL_RAW,
        onStatus = onStatus,
        onLensOpened = onLensOpened,
        onBeforeCreateSession = onBeforeCreateSession,
        onPreviewColorSpaceChanged = onPreviewColorSpaceChanged,
        onHwHdrStatus = onHwHdrStatus,
        onVlabStatus = onVlabStatus,
        onResidualZoomChanged = onResidualZoomChanged,
        onRawFrameCopied = { pkt -> sequencer.onRawFrameCopied(pkt) },
        onRawAllocFailed = { _, epoch, shotId, imgTs, msg ->
            sequencer.onRawAllocFailed(epoch, shotId, imgTs, msg)
        },
        onRawCopyDrainComplete = {
            if (!sequencer.isBusy()) updateGyroRunState()
            reconcilePendingAfterCaptureIdle()
        },
        onSessionConfigured = { dev, ses, previewSurf, effLens ->
            sequencer.abortActiveShot("会话已重建", drainRefresh = false)
            colorAssist.resetEttr()
            threeA.onLensOrSessionReset(effLens)
            state.activeAeRects = threeA.computeBaseAeRegions(effLens, null)
            if (state.aeAfLocked) {
                state.aeAfLocked = false
                onAeAfLockChanged(false)
            }
            var initialHalZoom = 1.0f
            val req = sessionCfg.buildPreviewRequest(
                dev, previewSurf, state.activeFpsRange, aeAfLocked = false,
                manualExposureEnabled = state.manualExp.enabled,
                aeMeteringRects = state.activeAeRects,
                supportsAf = effLens.supportsAf,
                antiBandingMode = threeA.resolveAntibandingRequestMode(effLens)
            ) {
                threeA.applyManualControls(it, effLens)
                initialHalZoom = applyHardwareAsics(it, effLens, state.requestedTotalZoom)
            }
            // T1-9 (v1.6.0): Sync actualHalZoom immediately to the initial repeating request's applied HAL zoom
            // so switching 5x/0.6x -> 2x ISZ never exhibits a transient 4x -> 2x double-zoom pop!
            state.actualHalZoom = initialHalZoom
            ses.setRepeatingRequest(req, previewCallback, handler)
            state.effectiveFps = state.activeFpsRange.upper.coerceIn(15, 60)
            lastAppliedFdMode = desiredFaceDetectMode(effLens, state.currentThermalStatus)
            state.publish()
            val initResZ = (state.requestedTotalZoom / initialHalZoom.coerceAtLeast(1.0f)).coerceIn(1.0f, 8.0f)
            onResidualZoomChanged(initResZ)
            updateGyroRunState()
            notifyEffectiveFps()
        },
        onBeforeCloseCleanup = { reason -> cleanControllerStateBeforeClose(reason) },
        onTerminalShutdownComplete = {
            if (profExecCreated) UiDispatch.safeCall(TAG, "profExec shutdown") { profExec.shutdown() }
            colorAssist.shutdown()
            developExec.shutdown()
            thread.quitSafely()
        },
        computeZoomSplit = ::computeZoomSplit
    )

    private val sequencer: CaptureSequencer = CaptureSequencer(
        state = state,
        deviceMgr = deviceMgr,
        threeA = threeA,
        colorAssist = colorAssist,
        developExec = developExec,
        burstCtrl = burstCtrl,
        lensRegistry = lensRegistry,
        sessionCfg = sessionCfg,
        vendorTrials = vendorTrials,
        gyroTracker = gyroTracker,
        handler = handler,
        mainHandler = mainHandler,
        profilerProvider = { profilerRef },
        profExecProvider = { profExec },
        previewCallbackProvider = { previewCallback },
        computeZoomSplit = ::computeZoomSplit,
        computeLivePae = ::computeLivePae,
        desiredFaceDetectMode = ::desiredFaceDetectMode,
        applyHardwareAsics = ::applyHardwareAsics,
        onStatus = onStatus,
        onPaeTelemetry = onPaeTelemetry,
        onVlabStatus = onVlabStatus,
        onResidualZoomChanged = onResidualZoomChanged,
        onUpdateGyroRunState = ::updateGyroRunState,
        onCaptureLifecycleFinished = { keepObj, forceRestoreRepeating ->
            val keep = keepObj && state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()
            val lens = state.currentLens
            threeA.onCaptureTerminal(
                cam = deviceMgr.camera,
                ses = deviceMgr.session,
                ps = deviceMgr.previewSurface,
                lens = lens,
                keepObjectTemplate = keep,
                previewCallback = previewCallback,
                applyAsics = { b -> if (lens != null) applyHardwareAsics(b, lens, state.requestedTotalZoom) }
            )
            if (forceRestoreRepeating) {
                pendingRefreshAfterBurst = true
                pendingForceRefreshAfterBurst = true
            }
            reconcilePendingAfterCaptureIdle()
        },
        onMarkIszRuntimeFailed = { lens, curHalZ ->
            iszRuntimeFailedIds.add(lens.logicalId)
            val wasSessionIsz = vendorTrials.activeIsz?.let { it.camId == lens.logicalId && it.isSessionKey } == true
            if (vendorTrials.activeIsz?.camId == lens.logicalId) vendorTrials.activeIsz = null
            onResidualZoomChanged(computeZoomSplit(lens, state.requestedTotalZoom).second)
            if (wasSessionIsz) deviceMgr.requestOpen(lens) else refreshRepeatingFps()
            onVlabStatus("${lens.label} ISZ ${curHalZ.toInt()}× 实拍失败，本次已回退数码变焦")
        }
    )

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        state.currentThermalStatus = status
        state.publish()
        if (deviceMgr.session == null) return@OnThermalStatusChangedListener
        val inTrial = vendorTrials.activeHwHdr?.trial == true || vendorTrials.vlabTrialActive?.trial == true
        if (!inTrial || status >= PowerManager.THERMAL_STATUS_SEVERE) {
            refreshRepeatingFps(forceSubmit = false)
        }
    }

    init {
        UiDispatch.safeCall(TAG, "thermalListener init") {
            powerManager?.let { pm ->
                val cur = pm.currentThermalStatus
                handler.post {
                    state.currentThermalStatus = cur
                    state.publish()
                }
                pm.addThermalStatusListener(executor, thermalListener)
            }
        }
    }

    // ---- External Hook Wiring ----

    fun setProfiler(p: HardwareProfiler?) { profilerRef = p }
    fun setVulkanYieldHooks(begin: (Long) -> Unit, end: () -> Unit) {
        onBeginVulkanYield = begin
        onEndVulkanYield = end
    }
    fun setEttrInvalidator(fn: () -> Unit) { onInvalidateEttrCache = fn }
    fun setMeterRgbaCopier(copier: ((ByteArray) -> Long)?) { meterRgbaCopier = copier }
    fun setOnDemandMeterGrabber(grabber: ((ByteArray) -> Long)?) { onDemandMeterGrabber = grabber }
    fun setOnSubjectTemplateChanged(cb: ((Boolean) -> Unit)?) { onSubjectTemplateChanged = cb }
    fun setVfRingHooks(
        enqueuer: (() -> Unit)?,
        selector: ((refRawSensorTsNs: Long, maxDeltaNs: Long) -> GlZeroCopyPreview.VfToneSnapshot?)?
    ) = colorAssist.setVfRingHooks(enqueuer, selector)

    // ---- Read-only Snapshot Queries (safe from any thread) ----

    fun getCurrentLens(): LensInfo? = state.snapshot.currentLens
    fun getLastExposureNs(): Long = state.snapshot.lastExposureNs
    fun getLastIso(): Int = state.snapshot.lastIso
    fun isManualExposure(): Boolean = state.snapshot.manualExp.enabled
    fun isExposureSettled(minMs: Long = 350L): Boolean = state.isExposureSettled(SystemClock.elapsedRealtime(), minMs)
    fun getLastEttrReading(): EttrReading? = colorAssist.getLastEttrReading()
    fun getLastTonemapCurve(): android.hardware.camera2.params.TonemapCurve? = state.snapshot.lastPreviewTonemapCurve
    fun getLastPaeSolution(): PaeSolution? = state.snapshot.lastPaeSolution
    fun getStabilitySnapshot(): Pair<StabilityTier, Float> = gyroTracker.stabilitySnapshot()
    fun hasGyroSensor(): Boolean = gyroTracker.hasGyro()
    fun getGyroSampleRateHz(): Float = gyroTracker.recentSampleRateHz()
    fun isAhbRawReaderActive(): Boolean = deviceMgr.ahbRawReaderActive
    fun getEffectiveFps(): Int = state.snapshot.effectiveFps
    fun getActiveFpsRangeStr(): String = state.snapshot.activeFpsRange.let { "[${it.lower},${it.upper}]" }
    fun getFpsThrottleReason(): String {
        val s = state.snapshot
        return sessionCfg.getThrottleReason(s.prefer60Fps, s.currentThermalStatus, s.activeFpsRange, s.settingsOverlayOpen)
    }
    fun isExposureFpsThrottled(): Boolean = sessionCfg.isExposureFpsThrottled()
    fun isThermalFpsThrottled(): Boolean = sessionCfg.isThermalFpsThrottled()
    fun getCachedThermalHeadroom10s(): Float = ThermalHeadroomCache.peek()
    fun getMeteringMode(): MeteringMode = state.snapshot.meteringMode
    fun getHighlightAeTrimSteps(): Int = state.snapshot.highlightAeStepOffset
    fun getDetectedFlickerHz(): Int = state.snapshot.detectedFlickerHz
    fun hasActiveObjectTemplate(): Boolean = subjectTracker.hasActiveTemplate()
    fun getRawPoolStats(): Pair<Int, Int> = burstCtrl.poolStats()
    fun getRawPoolNativeCount(): Int = burstCtrl.poolNativeCount()
    fun getP010PoolBytes(): Int = developExec.getP010PoolBytes()
    fun bumpPrewarmGen(): Int = burstCtrl.bumpPrewarmGen()
    fun shrinkRawPool(keepCount: Int = 1) = burstCtrl.shrinkRawPool(keepCount)
    fun trimP010Pool() = developExec.trimP010Pool()
    fun trimMemoryBuffers() {
        developExec.trimP010Pool()
        if (!burstCtrl.isBusy()) burstCtrl.clearPool()
    }
    fun clearCaptureDiags() = diagStore.clear(if (profExecCreated) profExec else null)
    fun expectedBurstCount(mode: String): Int =
        CaptureModePolicy.expectedBurstCount(CaptureMode.fromWire(mode), state.snapshot.currentThermalStatus, state.snapshot.hdrBurstPref)
    fun getThermalLabel(): String = when {
        state.snapshot.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> "热保护"
        state.snapshot.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE -> "降频"
        state.snapshot.currentThermalStatus >= PowerManager.THERMAL_STATUS_LIGHT -> "温升"
        else -> "热正常"
    }
    fun getVlabSummary(): JSONObject = vendorTrials.summaryJson(TrialBucket.VLAB)
    fun getHwHdrSummary(): JSONObject = vendorTrials.summaryJson(TrialBucket.HW_HDR)
    fun getHwHdrLabel(): String {
        val s = state.snapshot
        if (s.hwHdrPolicy == 2) return "关"
        val cur = vendorTrials.activeHwHdr
        if (cur != null && cur.camId == s.currentLens?.logicalId) {
            return if (cur.trial) "检测中(${cur.kind})" else cur.kind
        }
        return "多帧"
    }
    fun getIszStatusLabel(lens: LensInfo? = state.snapshot.currentLens): String {
        if (state.snapshot.iszPolicy != 0) return "关"
        if (lens == null) return "实验·开"
        if (!lens.hasIszKey) return "无此键"
        if (iszRuntimeFailedIds.contains(lens.logicalId)) return "本次回退"
        vendorTrials.activeIsz?.takeIf { it.camId == lens.logicalId }?.let {
            return if (it.trial) "检测中" else "已启用"
        }
        return statusLabelFromPref(vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_ISZ))
    }
    fun getRemosaicStatusLabel(lens: LensInfo? = state.snapshot.currentLens): String {
        if (state.snapshot.remosaicPolicy != 1) return "关"
        if (lens == null) return "实验·开"
        if (!lens.hasRemosaicKey) return "无此键"
        if (lens.rawSize.width.toLong() * lens.rawSize.height.toLong() <= 20_000_000L) return "未回读·建议关"
        vendorTrials.activeRemosaic?.takeIf { it.camId == lens.logicalId }?.let {
            return if (it.trial) "检测中" else "已启用"
        }
        return statusLabelFromPref(vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_REMOSAIC))
    }
    fun getIdealRawStatusLabel(lens: LensInfo? = state.snapshot.currentLens): String {
        if (state.snapshot.idealRawPolicy != 1) return "关"
        if (lens == null) return "实验·开"
        if (!lens.hasIdealRawKey) return "无此键"
        vendorTrials.activeIdealRaw?.takeIf { it.camId == lens.logicalId }?.let {
            return if (it.trial) "检测中" else "已启用"
        }
        return statusLabelFromPref(vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_IDEAL_RAW))
    }
    fun getCompactRaw10StatusLabel(lens: LensInfo? = state.snapshot.currentLens): String {
        if (!state.snapshot.preferCompactRaw10) return "关·RAW16"
        if (lens == null) return "开·RAW10"
        if (lens.rawFormat == ImageFormat.RAW10) return "已启用·RAW10"
        val baseWl = lensRegistry.getCharacteristics(lens.logicalId)
            ?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        return when {
            !lens.raw10SupportedAtRawSize -> "不支持·RAW16"
            deviceMgr.isRaw10SessionRejected(lens.logicalId) -> "会话回退·RAW16"
            baseWl > 1023 || vendorTrials.observedGt10BitForLens(lens.logicalId, baseWl) -> "保高光·RAW16"
            else -> "待切换·RAW16"
        }
    }
    fun observedGt10BitForLens(camId: String): Boolean {
        val baseWl = lensRegistry.getCharacteristics(camId)
            ?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        return baseWl > 1023 || vendorTrials.observedGt10BitForLens(camId, baseWl)
    }
    private fun statusLabelFromPref(st: String?): String = when {
        st == null -> "待探测"
        st.startsWith("OK") -> "已就绪"
        st.startsWith("FAILED") -> "不支持(${st.removePrefix("FAILED:")})"
        else -> st
    }
    fun isIszReadyFor(lens: LensInfo?): Boolean {
        if (state.snapshot.iszPolicy != 0 || lens == null || !lens.hasIszKey) return false
        if (lens.facing != CameraCharacteristics.LENS_FACING_BACK) return false
        if (iszRuntimeFailedIds.contains(lens.logicalId) || lens.maxZoomRatio < 1.99f) return false
        val st = vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_ISZ)
        return st != null && st.startsWith("OK_RB(")
    }
    fun computeZoomSplit(lens: LensInfo?, totalZoom: Float): Pair<Float, Float> {
        val z = totalZoom.coerceIn(1.0f, 8.0f)
        if (!isIszReadyFor(lens) || z < 1.95f) return 1.0f to z
        val maxZ = lens!!.maxZoomRatio
        val halZ = when {
            z >= 3.9f && maxZ >= 3.99f -> 4.0f
            maxZ >= 1.99f -> 2.0f
            else -> 1.0f
        }
        return halZ to (z / halZ).coerceIn(1.0f, 8.0f)
    }

    // ---- Single-Writer State Setters (all mutations posted to `rawstock-cam2`!) ----

    fun setGyroSeedEnabled(enabled: Boolean) {
        handler.post {
            state.gyroSeedEnabled = enabled
            state.publish()
            updateGyroRunState()
        }
    }

    fun setSystemZslEnabled(enabled: Boolean) {
        handler.post { state.systemZslEnabled = enabled; state.publish() }
    }

    fun setAppResumed(resumed: Boolean) {
        handler.post { state.appResumed = resumed; state.publish() }
    }

    fun setDisplaySupportsP3(supported: Boolean) {
        if (Looper.myLooper() == handler.looper) {
            state.displaySupportsP3 = supported
            state.publish()
        } else {
            handler.post { state.displaySupportsP3 = supported; state.publish() }
        }
    }

    fun setDeviceRotationDeg(deg: Int) {
        val norm = ((deg % 360) + 360) % 360
        handler.post { state.deviceRotationDeg = norm; state.publish() }
    }

    fun setCaptureModeHint(mode: String) {
        val m = CaptureMode.fromWire(mode)
        handler.post { state.captureModeHint = m; state.publish() }
    }

    fun setHdrBurstPref(pref: Int) {
        val p = pref.coerceIn(0, 2)
        handler.post { state.hdrBurstPref = p; state.publish() }
    }

    fun setAntiBandingPref(pref: AntiBandingPref) {
        handler.post {
            if (state.antiBandingPref != pref) {
                state.antiBandingPref = pref
                state.bumpSettingsRev()
                state.publish()
                refreshRepeatingFps(forceSubmit = true)
            }
        }
    }

    fun setAfFocusPriority(focusPriority: Boolean) {
        handler.post { state.afFocusPriority = focusPriority; state.publish() }
    }

    fun setAwbModeHint(mode: String) {
        handler.post {
            if (state.awbModeHint != mode) {
                state.awbModeHint = mode
                state.bumpSettingsRev()
                state.publish()
                if (mode == "HalRaw") colorAssist.resetPreviewWbScale()
                refreshRepeatingFps(forceSubmit = true)
            }
        }
    }

    fun setPrefer60Fps(enabled: Boolean) {
        handler.post {
            state.prefer60Fps = enabled
            state.publish()
            if (!enabled) sessionCfg.resetExposureThrottle()
            lastFpsSwitchMs = 0L
            pendingFpsRefresh = false
            refreshRepeatingFps(forceSubmit = true)
            if (!enabled && deviceMgr.session == null) {
                state.effectiveFps = 30
                state.publish()
                lastReportedEffFps = -1
                cancelPendingFpsNotify()
                val ep = state.currentEpoch()
                val sg = sessionCfg.sessionGen.get()
                val r = Runnable {
                    if (ep == state.currentEpoch() && sg == sessionCfg.sessionGen.get() && !state.snapshot.prefer60Fps) {
                        onEffectiveFpsChanged(30)
                    }
                }
                fpsNotifyRunnable = r
                mainHandler.post(r)
            }
        }
    }

    fun setPaeMode(mode: Int) {
        val m = mode.coerceIn(0, 3)
        handler.post {
            state.paeMode = m
            state.publish()
            updateGyroRunState()
            pushLivePaeIfAuto()
        }
    }

    fun setAutoEttrEnabled(enabled: Boolean) {
        handler.post {
            if (enabled != state.autoEttrEnabled) {
                state.autoEttrEnabled = enabled
                state.bumpSettingsRev()
                colorAssist.resetEttr()
                state.publish()
            }
            updateGyroRunState()
            pushLivePaeIfAuto()
        }
    }

    fun setMeteringMode(mode: MeteringMode) {
        handler.post {
            val prev = state.meteringMode
            state.meteringMode = mode
            if (mode != prev) {
                state.lastEvChangeMs = SystemClock.elapsedRealtime()
                state.highlightAeStepOffset = 0
                state.bumpSettingsRev()
                colorAssist.resetEttr()
                onInvalidateEttrCache()
            }
            state.currentLens?.let { lens ->
                state.activeAeRects = threeA.computeBaseAeRegions(lens)
                state.publish()
                refreshRepeatingFps(forceSubmit = true)
            } ?: state.publish()
            pushLivePaeIfAuto()
        }
    }

    fun setSpotLinkAf(linked: Boolean) {
        handler.post {
            state.spotLinkAf = linked
            state.bumpSettingsRev()
            state.currentLens?.let { lens ->
                if (state.meteringMode == MeteringMode.SPOT) {
                    state.activeAeRects = threeA.computeBaseAeRegions(lens)
                    state.publish()
                    refreshRepeatingFps(forceSubmit = true)
                    return@post
                }
            }
            state.publish()
        }
    }

    fun setSettingsOverlayOpen(open: Boolean) {
        handler.post {
            if (state.settingsOverlayOpen == open) return@post
            state.settingsOverlayOpen = open
            state.publish()
            if (open) emitSubjectBoxes(emptyList(), SystemClock.elapsedRealtime())
            updateGyroRunState()
            refreshRepeatingFps(forceSubmit = false)
        }
    }

    fun setSubjectFocusMode(mode: SubjectFocusMode) {
        handler.post {
            val prev = state.subjectFocusMode
            state.subjectFocusMode = mode
            if (prev != mode || mode == SubjectFocusMode.OFF) {
                clearSubjectTrackingState(emitEmpty = true)
                if (threeA.subjectOwnsRegions) {
                    threeA.subjectOwnsRegions = false
                    state.activeAfRects = null
                    state.currentLens?.let { state.activeAeRects = threeA.computeBaseAeRegions(it, threeA.lastTapSensorCenter) }
                }
            }
            state.bumpSettingsRev()
            state.publish()
            refreshRepeatingFps(forceSubmit = true)
        }
    }

    fun setIszPolicy(policy: Int) {
        val next = policy.coerceIn(0, 1)
        handler.post {
            if (next == state.iszPolicy) return@post
            state.iszPolicy = next
            state.publish()
            vendorTrials.clearNotified(TrialBucket.VLAB)
            iszRuntimeFailedIds.clear()
            state.currentLens?.let {
                onResidualZoomChanged(computeZoomSplit(it, state.requestedTotalZoom).second)
                deviceMgr.requestOpen(it)
            }
        }
    }

    fun setRemosaicPolicy(policy: Int) {
        val next = policy.coerceIn(0, 1)
        handler.post {
            if (next == state.remosaicPolicy) return@post
            state.remosaicPolicy = next
            state.publish()
            vendorTrials.clearNotified(TrialBucket.VLAB)
            state.currentLens?.let { deviceMgr.requestOpen(it) }
        }
    }

    fun setIdealRawPolicy(policy: Int) {
        val next = policy.coerceIn(0, 1)
        handler.post {
            if (next == state.idealRawPolicy) return@post
            state.idealRawPolicy = next
            state.publish()
            vendorTrials.clearNotified(TrialBucket.VLAB)
            state.currentLens?.let { deviceMgr.requestOpen(it) }
        }
    }

    fun setPreferCompactRaw10(prefer: Boolean) {
        handler.post {
            if (prefer == state.preferCompactRaw10) return@post
            state.preferCompactRaw10 = prefer
            state.publish()
            state.currentLens?.let { cur ->
                val targetFmt = deviceMgr.resolveEffectiveRawFormat(cur)
                if (targetFmt != cur.rawFormat) {
                    if (!sequencer.isBusy()) deviceMgr.requestOpen(cur)
                    else pendingVlabChainAfterBurst = cur
                }
            }
        }
    }

    fun setHwHdrPolicy(policy: Int) {
        val next = policy.coerceIn(0, 2)
        handler.post {
            if (next == state.hwHdrPolicy) return@post
            state.hwHdrPolicy = next
            state.publish()
            vendorTrials.clearNotified(TrialBucket.HW_HDR)
            state.currentLens?.let { deviceMgr.requestOpen(it) }
        }
    }

    fun resetVlabProbe() {
        handler.post {
            vendorTrials.resetBucket(TrialBucket.VLAB, listOf(KEY_ISZ, KEY_REMOSAIC, KEY_IDEAL_RAW))
            iszRuntimeFailedIds.clear()
            state.currentLens?.let { deviceMgr.requestOpen(it) }
        }
    }

    fun resetHwHdrProbe() {
        handler.post {
            vendorTrials.resetBucket(TrialBucket.HW_HDR)
            state.currentLens?.let { deviceMgr.requestOpen(it) }
        }
    }

    fun setDisplayZoom(totalZoom: Float) {
        val clamped = totalZoom.coerceIn(1.0f, 8.0f)
        handler.post {
            val prevZoom = state.requestedTotalZoom
            if (abs(clamped - prevZoom) > 0.02f) {
                state.lastZoomChangeMs = SystemClock.elapsedRealtime()
            }
            val prevSplit = computeZoomSplit(state.currentLens, prevZoom)
            state.requestedTotalZoom = clamped
            val nextSplit = computeZoomSplit(state.currentLens, clamped)
            val needAverageRefresh = state.meteringMode == MeteringMode.AVERAGE && prevSplit.second != nextSplit.second
            state.bumpSettingsRev()
            state.publish()
            if (state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && anchoredObjZoom > 0f &&
                abs(clamped - anchoredObjZoom) / anchoredObjZoom > 0.10f &&
                subjectTracker.hasActiveTemplate()
            ) {
                clearSubjectTrackingState(emitEmpty = true)
                if (threeA.subjectOwnsRegions) {
                    threeA.subjectOwnsRegions = false
                    state.activeAfRects = null
                    state.currentLens?.let { state.activeAeRects = threeA.computeBaseAeRegions(it, null) }
                    state.publish()
                    refreshRepeatingFps(forceSubmit = true)
                }
            }
            if (prevSplit.first != nextSplit.first || needAverageRefresh) {
                if (needAverageRefresh) {
                    state.currentLens?.let { state.activeAeRects = threeA.computeBaseAeRegions(it) }
                    state.publish()
                }
                refreshRepeatingFps(forceSubmit = true)
            }
            // T1-9: Always adjust residual digital zoom relative to current ACTUAL HAL zoom (single owner!).
            val resZ = (clamped / state.actualHalZoom.coerceAtLeast(1.0f)).coerceIn(1.0f, 8.0f)
            onResidualZoomChanged(resZ)
        }
    }

    fun setManualExposure(enabled: Boolean, shutterNs: Long, iso: Int) {
        val nextShutter = shutterNs.coerceAtLeast(100_000L)
        val nextIso = iso.coerceAtLeast(25)
        handler.post {
            val prev = state.manualExp
            if (enabled != prev.enabled || nextShutter != prev.shutterNs || nextIso != prev.iso) {
                state.lastEvChangeMs = SystemClock.elapsedRealtime()
                state.highlightAeStepOffset = 0
                state.bumpSettingsRev()
                if (enabled != prev.enabled) {
                    colorAssist.resetEttr()
                    onInvalidateEttrCache()
                }
            }
            state.manualExp = ManualExposureState(enabled, nextShutter, nextIso)
            state.publish()
            if (!enabled) {
                val resetEv = synchronized(previewEvLock) {
                    if (prevEvGain != 1.0f) {
                        prevEvGain = 1.0f
                        true
                    } else {
                        false
                    }
                }
                if (resetEv) {
                    val (r, g, b) = colorAssist.currentWbScale()
                    onPreviewAdjustChanged(r, g, b, 1.0f)
                }
            }
            updateGyroRunState()
            scheduleDebouncedPreviewRefresh()
        }
    }

    fun setManualWbKelvin(kelvin: Int) {
        val next = if (kelvin in 2000..10000) kelvin else 0
        handler.post {
            val changed = next != state.manualWbKelvin
            state.manualWbKelvin = next
            if (changed) {
                state.bumpSettingsRev()
                colorAssist.resetEttr()
                onInvalidateEttrCache()
                if (next != 0) colorAssist.resetPreviewWbScale()
            }
            state.publish()
            scheduleDebouncedPreviewRefresh()
        }
    }

    fun setEvOffset(evStep: Int) {
        handler.post {
            val lens = state.currentLens
            val clamped = if (lens != null) evStep.coerceIn(lens.evMinStep, lens.evMaxStep) else evStep
            if (clamped != state.evOffset) {
                state.lastEvChangeMs = SystemClock.elapsedRealtime()
                state.highlightAeStepOffset = 0
                state.bumpSettingsRev()
                colorAssist.resetEttr()
                onInvalidateEttrCache()
            }
            state.evOffset = clamped
            state.publish()
            scheduleDebouncedPreviewRefresh()
        }
    }

    // ---- Lifecycle & Capture Public API ----

    fun setPreviewSurface(surface: Surface?) {
        handler.post {
            if (surface == null) {
                cancelPendingFpsNotify()
                sequencer.abortActiveShot("预览已销毁", drainRefresh = false)
                threeA.onLensOrSessionReset(state.currentLens)
                clearSubjectTrackingState(emitEmpty = true)
                lastReportedEffFps = -1
                state.effectiveFps = 30
                lastFpsSwitchMs = 0L
                pendingFpsRefresh = false
                sessionCfg.resetExposureThrottle()
                if (state.aeAfLocked) {
                    state.aeAfLocked = false
                    onAeAfLockChanged(false)
                }
                state.publish()
            }
            deviceMgr.setPreviewSurface(surface)
        }
    }

    fun openLens(lens: LensInfo) {
        handler.post { deviceMgr.requestOpen(lens, resetRetries = true) }
    }

    fun reopenCurrentLens() {
        handler.post { deviceMgr.requestReopenCurrent() }
    }

    fun closeCamera() {
        handler.post { deviceMgr.requestClose("相机已暂停", forShutdown = false) }
    }

    fun shutdown() {
        gyroTracker.stop()
        UiDispatch.safeCall(TAG, "removeThermalListener") { powerManager?.removeThermalStatusListener(thermalListener) }
        cancelPendingFpsNotify()
        // Keep rawstock-cam2 looper alive through terminal close callbacks (strict state invariant).
        handler.post { deviceMgr.requestClose("应用退出", forShutdown = true) }
    }

    fun focusAt(normX: Float, normY: Float, lockAeAf: Boolean = false, digitalZoom: Float = 1.0f) {
        handler.post {
            if (threeA.isBusyForInteractiveReconfig() || sequencer.isBusy()) return@post
            val cam = deviceMgr.camera ?: return@post
            val ses = deviceMgr.session ?: return@post
            val ps = deviceMgr.previewSurface ?: return@post
            val lens = state.currentLens ?: return@post
            UiDispatch.safeCall(TAG, "focusAt") {
                val ch = lensRegistry.getCharacteristics(lens.logicalId) ?: return@safeCall
                val rect = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return@safeCall
                val z = digitalZoom.coerceAtLeast(1.0f)
                val zx = ((normX.coerceIn(0f, 1f) - 0.5f) / z + 0.5f).coerceIn(0f, 1f)
                val zy = ((normY.coerceIn(0f, 1f) - 0.5f) / z + 0.5f).coerceIn(0f, 1f)
                val mx = if (lens.facing == CameraCharacteristics.LENS_FACING_FRONT) 1f - zx else zx
                val (sx, sy) = when (lens.sensorOrientation) {
                    90 -> zy to (1f - mx); 180 -> (1f - mx) to (1f - zy); 270 -> (1f - zy) to mx
                    else -> mx to zy
                }
                val halfW = (rect.width() * 0.075f / z).toInt().coerceAtLeast(32)
                val halfH = (rect.height() * 0.075f / z).toInt().coerceAtLeast(32)
                val cx = rect.left + (sx * rect.width()).toInt()
                val cy = rect.top + (sy * rect.height()).toInt()
                val meterRect = Rect(
                    (cx - halfW).coerceIn(rect.left, rect.right - 1),
                    (cy - halfH).coerceIn(rect.top, rect.bottom - 1),
                    (cx + halfW).coerceIn(rect.left + 1, rect.right),
                    (cy + halfH).coerceIn(rect.top + 1, rect.bottom)
                )
                val mr = arrayOf(MeteringRectangle(meterRect, MeteringRectangle.METERING_WEIGHT_MAX))
                val maxAf = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
                val maxAe = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
                threeA.subjectOwnsRegions = false
                subjectEmptyFrames = 0
                if (state.subjectFocusMode != SubjectFocusMode.OFF) {
                    tapOverrideUntilMs = SystemClock.elapsedRealtime() + 3000L
                    lastObjTrackNs = 0L
                    lastObjTrackWallMs = 0L
                    if (!lockAeAf && state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT) {
                        val ts = (onDemandMeterGrabber?.invoke(objMeterBuf) ?: meterRgbaCopier?.invoke(objMeterBuf) ?: 0L)
                        if (ts > 0L) {
                            subjectTracker.anchorObjectAt(
                                normX, normY, objMeterBuf,
                                SubjectFocusTracker.METER_W, SubjectFocusTracker.METER_H
                            )
                            subjectTracker.clearThrottle()
                            lastObjTrackNs = ts
                            anchoredObjZoom = state.requestedTotalZoom.coerceAtLeast(1.0f)
                            notifySubjectTemplateIfChanged()
                        } else {
                            subjectTracker.reset()
                            notifySubjectTemplateIfChanged()
                        }
                        if (subjectBoxesShowing) emitSubjectBoxes(emptyList(), SystemClock.elapsedRealtime())
                    } else {
                        subjectTracker.reset()
                        notifySubjectTemplateIfChanged()
                        emitSubjectBoxes(emptyList(), SystemClock.elapsedRealtime())
                    }
                }
                state.bumpSettingsRev()
                colorAssist.resetEttr()
                onInvalidateEttrCache()
                val afRects = if (maxAf > 0) mr else null
                val aeRects = when {
                    maxAe <= 0 -> null
                    state.meteringMode == MeteringMode.EVALUATIVE -> mr
                    state.meteringMode == MeteringMode.SPOT -> threeA.computeBaseAeRegions(lens, sx to sy)
                    else -> threeA.computeBaseAeRegions(lens, null)
                }
                state.hasTapAeRegion = !state.manualExp.enabled && maxAe > 0 &&
                    (state.meteringMode == MeteringMode.EVALUATIVE || (state.meteringMode == MeteringMode.SPOT && state.spotLinkAf))
                if (state.hasTapAeRegion) state.lastEvChangeMs = SystemClock.elapsedRealtime()

                threeA.triggerTapFocus(
                    cam = cam, ses = ses, ps = ps, lens = lens,
                    afRects = afRects, aeRects = aeRects,
                    tapCenter = sx to sy, lockAeAf = lockAeAf,
                    previewCallback = previewCallback,
                    applyAsics = { applyHardwareAsics(it, lens, state.requestedTotalZoom) },
                    onResetContinuousAf = {
                        val keepObj = state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()
                        if (keepObj) subjectTracker.clearThrottle()
                        threeA.resetContinuousAf(
                            cam = deviceMgr.camera, ses = deviceMgr.session,
                            ps = deviceMgr.previewSurface, lens = state.currentLens,
                            keepObjectTemplate = keepObj,
                            preserveSpotCenter = true, // T1-8: Never hijack SPOT metering on 3s AF reset!
                            previewCallback = previewCallback,
                            applyAsics = { b -> state.currentLens?.let { applyHardwareAsics(b, it, state.requestedTotalZoom) } }
                        )
                    }
                )
            }
        }
    }

    fun unlockAeAf() {
        handler.post {
            if (threeA.isBusyForInteractiveReconfig()) return@post
            clearSubjectTrackingState(emitEmpty = true)
            if (state.aeAfLocked) {
                state.aeAfLocked = false
                onAeAfLockChanged(false)
            }
            threeA.resetContinuousAf(
                cam = deviceMgr.camera, ses = deviceMgr.session,
                ps = deviceMgr.previewSurface, lens = state.currentLens,
                keepObjectTemplate = false,
                preserveSpotCenter = false, // Explicit unlock resets spot center too.
                previewCallback = previewCallback,
                applyAsics = { b -> state.currentLens?.let { applyHardwareAsics(b, it, state.requestedTotalZoom) } }
            )
        }
    }

    fun captureMode(
        mode: String,
        recipeJson: String,
        saveDng: Boolean,
        useHeic10Bit: Boolean = false,
        onFramesProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
        onFramesCaptured: (ok: Boolean) -> Unit = {},
        onAfWaiting: () -> Unit = {},
        onCaptureStartedUi: () -> Unit = {},
        onDone: (CaptureOutcome) -> Unit
    ) {
        val modeEnum = CaptureMode.fromWire(mode)
        handler.post {
            sequencer.captureMode(
                mode = modeEnum,
                recipeJson = recipeJson,
                saveDng = saveDng,
                useHeic10Bit = useHeic10Bit,
                onFramesProgress = onFramesProgress,
                onFramesCaptured = onFramesCaptured,
                onAfWaiting = onAfWaiting,
                onCaptureStartedUi = onCaptureStartedUi,
                onDone = onDone
            )
        }
    }

    fun isBurstAdmissionBusy(): Boolean = burstCtrl.isBurstAdmissionBusy()

    fun cancelActiveCapture(reason: String = "已取消拍摄") {
        handler.post { sequencer.abortActiveShot(reason, drainRefresh = true) }
    }

    fun captureDiagnosticRaw(onResult: (DiagRawFrame?) -> Unit) {
        handler.post { sequencer.captureDiagnosticRaw(onResult) }
    }

    /** Called on GL thread when async PBO completes — immediately offloaded to `rawstock-meter-cpu`! */
    fun onPreviewEttrRgba(rgba: ByteArray, w: Int, h: Int, acquiredElapsedMs: Long) {
        if (sequencer.isBusy()) return
        val snap = state.snapshot
        val lens = snap.currentLens
        val hwHdrOn = lens != null && vendorTrials.activeHwHdr?.let { !it.trial && it.camId == lens.logicalId } == true
        colorAssist.submitMeterRgbaFromGl(
            rgba = rgba, w = w, h = h, acquiredElapsedMs = acquiredElapsedMs, snap = snap,
            tonemapCurve = snap.lastPreviewTonemapCurve,
            colorGains = snap.lastColorGains,
            hwHdrOn = hwHdrOn
        )
    }

    fun prewarmRawPoolForLens(
        lens: LensInfo,
        targetCount: Int = 1,
        expectedPrewarmGen: Int = burstCtrl.bumpPrewarmGen(),
        shouldContinue: () -> Boolean = { true }
    ) {
        val w = lens.rawSize.width.toLong()
        val h = lens.rawSize.height.toLong()
        val observed = deviceMgr.rawByteSizeByLens["${lens.logicalId}:${lens.rawFormat}"]?.toLong()
        val estBytes = observed ?: when (lens.rawFormat) {
            ImageFormat.RAW_SENSOR -> w * h * 2L
            ImageFormat.RAW12 -> ((w * 3L + 1L) / 2L) * h
            ImageFormat.RAW10 -> ((w * 5L + 3L) / 4L) * h
            else -> return
        }
        if (estBytes in 1L..(96L * 1024 * 1024)) {
            burstCtrl.prewarmRawPool(estBytes.toInt(), targetCount, expectedPrewarmGen, shouldContinue)
        }
    }

    fun recordObservedRawBitDepth(maxCode: Int) {
        val lens = state.snapshot.currentLens ?: return
        val hw = vendorTrials.activeHwHdr?.takeIf { !it.trial && it.camId == lens.logicalId }
        recordObservedRawBitDepth(lens.logicalId, hw?.keyName, maxCode)
    }

    fun recordObservedRawBitDepth(camId: String, hwHdrKey: String?, maxCode: Int) {
        if (maxCode <= 0) return
        // Always track bit-depth on the default RAW path (closes Step 0 observedGt10Bit gap).
        vendorTrials.recordObservedMaxCode(camId, VendorKeyTrialController.DEFAULT_BITDEPTH_KEY, maxCode)
        if (!hwHdrKey.isNullOrEmpty() && hwHdrKey != "none") {
            vendorTrials.recordObservedMaxCode(camId, hwHdrKey, maxCode)
        }
        val activeIr = vendorTrials.activeIdealRaw?.takeIf { it.camId == camId }
        if (activeIr != null) {
            vendorTrials.recordObservedMaxCode(camId, activeIr.keyName, maxCode)
        }
        if (maxCode > 1023) {
            onRawBitDepthExceededFromWorker(camId, maxCode)
        }
    }

    private fun onRawBitDepthExceededFromWorker(camId: String, dynWl: Int) {
        if (dynWl > 0) {
            vendorTrials.recordObservedMaxCode(camId, VendorKeyTrialController.DEFAULT_BITDEPTH_KEY, dynWl)
        }
        handler.post {
            val cur = state.currentLens ?: return@post
            if (cur.logicalId != camId) return@post
            if (cur.rawFormat == ImageFormat.RAW10 && cur.nativeRawFormat != ImageFormat.RAW10) {
                onStatus("${cur.label} 检测到 >10-bit 高光动态范围 (wl=$dynWl)，已自动切回 16-bit RAW 并锁定")
                if (!sequencer.isBusy()) deviceMgr.requestOpen(cur)
                else pendingVlabChainAfterBurst = cur
            }
        }
    }

    fun probeFastLenses(): List<LensInfo> = lensRegistry.probeFastLenses()
    fun probeExtendedLenses(): List<LensInfo> = lensRegistry.probeExtendedLenses()
    fun probeDeepVendorReport(): JSONObject {
        val s = state.snapshot
        return lensRegistry.probeDeepVendorReport(
            powerManager, s.hwHdrPolicy, getHwHdrSummary(), s.iszPolicy, s.remosaicPolicy, getVlabSummary(),
            s.paeMode, s.autoEttrEnabled, gyroTracker.hasGyro(), diagStore.last, diagStore.snapshot(), s.currentThermalStatus,
            sessionId = profilerRef?.sessionId ?: "",
            versionName = profilerRef?.appVersionName ?: "",
            versionCode = profilerRef?.appVersionCode ?: -1L,
            idealRawPolicy = s.idealRawPolicy,
            preferCompactRaw10 = s.preferCompactRaw10
        )
    }
    fun exportProbeJson(report: JSONObject): String =
        HardwareProfiler.writeLatestJsonExport(context, "rawstock_probe_", report).first

    fun queryLatestSavedPhotoUri(): Uri? = UiDispatch.safeGet(TAG, "queryLatestPhoto", null) {
        val projection = arrayOf(MediaStore.Images.Media._ID)
        val sel = "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ? AND ${MediaStore.MediaColumns.MIME_TYPE} IN (?, ?)"
        val args = arrayOf("%DCIM/Rawstock%", "image/jpeg", "image/heic")
        context.contentResolver.query(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, projection, sel, args,
            "${MediaStore.MediaColumns.DATE_ADDED} DESC, ${MediaStore.MediaColumns.DATE_TAKEN} DESC, ${MediaStore.Images.Media._ID} DESC"
        )?.use { c ->
            if (c.moveToFirst()) ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, c.getLong(0))
            else null
        }
    }

    // ---- Internal Helpers (Strictly `rawstock-cam2` Handler) ----

    private fun cleanControllerStateBeforeClose(reason: String) {
        gyroTracker.stop()
        colorAssist.resetEttr()
        handler.removeCallbacks(refreshPreviewDebounced)
        sequencer.abortActiveShot(reason, drainRefresh = false)
        threeA.onLensOrSessionReset(null)
        lastEttrCadenceLevel = 1
        onEttrCadenceChanged(1)
        steadySinceMs = 0L
        lastReportedEffFps = -1
        state.effectiveFps = 30
        lastFpsSwitchMs = 0L
        pendingFpsRefresh = false
        pendingVlabChainAfterBurst = null
        pendingRefreshAfterBurst = false
        pendingForceRefreshAfterBurst = false
        lastAppliedFdMode = CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        clearSubjectTrackingState(emitEmpty = true)
        synchronized(previewEvLock) { prevEvGain = 1.0f }
        colorAssist.resetPreviewWbScale()
        onPreviewAdjustChanged(1.0f, 1.0f, 1.0f, 1.0f)
        cancelPendingFpsNotify()
        sessionCfg.resetExposureThrottle()
        if (state.aeAfLocked) {
            state.aeAfLocked = false
            onAeAfLockChanged(false)
        }
        state.lastPreviewFrameNumber = -1L
        state.lastPreviewSensorTsNs = 0L
        state.publish()
        burstCtrl.clearPool()
        developExec.trimP010Pool()
    }

    private fun scheduleDebouncedPreviewRefresh(delayMs: Long = 24L) {
        handler.removeCallbacks(refreshPreviewDebounced)
        handler.postDelayed(refreshPreviewDebounced, delayMs)
    }

    private fun cancelPendingFpsNotify() {
        fpsNotifyRunnable?.let { mainHandler.removeCallbacks(it) }
        fpsNotifyRunnable = null
    }

    private fun notifyEffectiveFps() {
        val eff = state.effectiveFps
        if (eff != lastReportedEffFps) {
            lastReportedEffFps = eff
            cancelPendingFpsNotify()
            val ep = state.currentEpoch()
            val sg = sessionCfg.sessionGen.get()
            val r = Runnable {
                if (ep == state.currentEpoch() && sg == sessionCfg.sessionGen.get() && (eff <= 30 || state.snapshot.prefer60Fps)) {
                    onEffectiveFpsChanged(eff)
                }
            }
            fpsNotifyRunnable = r
            mainHandler.post(r)
        }
    }

    private fun reconcilePendingAfterCaptureIdle() {
        if (pendingVlabChainAfterBurst != null) {
            handler.post {
                val chain = pendingVlabChainAfterBurst ?: return@post
                // P2-03 + P1 drain-complete reconciliation: If still busy/draining, preserve BOTH
                // pendingVlabChainAfterBurst and pendingRefreshAfterBurst/Force until idle!
                if (sequencer.isBusy() || threeA.isBusyForInteractiveReconfig()) {
                    return@post
                }
                pendingVlabChainAfterBurst = null
                if (state.currentLens?.logicalId == chain.logicalId) {
                    pendingRefreshAfterBurst = false
                    pendingForceRefreshAfterBurst = false
                    deviceMgr.requestOpen(chain)
                } else {
                    drainPendingRefreshAfterBurst()
                }
            }
        } else {
            drainPendingRefreshAfterBurst()
        }
    }

    private fun drainPendingRefreshAfterBurst() {
        if (!pendingRefreshAfterBurst) return
        handler.post {
            if (!pendingRefreshAfterBurst) return@post
            // P2-03: Preserve pending forced preview restoration if a rapid retrigger started
            // before this runnable executed; it will execute cleanly when the active shot finishes!
            if (sequencer.isBusy() || threeA.isBusyForInteractiveReconfig()) {
                return@post
            }
            val force = pendingForceRefreshAfterBurst
            pendingRefreshAfterBurst = false
            pendingForceRefreshAfterBurst = false
            refreshRepeatingFps(forceSubmit = force)
        }
    }

    /** Single-writer ETTR cadence reconciliation triggered after UI metering/AWB/template changes. */
    fun syncPreviewEttrCadence() {
        handler.post {
            val needTrack = state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()
            val needAe = (state.autoEttrEnabled || state.meteringMode == MeteringMode.HIGHLIGHT) && !state.manualExp.enabled
            val target = when {
                !needAe && !needTrack -> 0
                needTrack && !needAe -> 1
                else -> 1
            }
            steadySinceMs = 0L
            if (target != lastEttrCadenceLevel) {
                lastEttrCadenceLevel = target
                onEttrCadenceChanged(target)
            }
        }
    }

    private fun updateGyroRunState() {
        val capturing = sequencer.isBusy()
        val idleNeedGyro = !state.manualExp.enabled && (state.paeMode != PaeProfile.HAL_AUTO || state.autoEttrEnabled)
        val needGyro = state.appResumed && deviceMgr.camera != null &&
            deviceMgr.deviceState != DeviceLifecycleState.CLOSING &&
            !state.settingsOverlayOpen && (
            (capturing && state.gyroSeedEnabled) ||
                (idleNeedGyro && !gyroPausedBrightDaylight)
            )
        if (needGyro) gyroTracker.start(handler, highRateForNonOisCapture = false)
        else gyroTracker.stop()
    }

    private fun desiredFaceDetectMode(lens: LensInfo, thermal: Int): Int {
        if (!lens.supportsFaceDetect || state.settingsOverlayOpen) return CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        if (state.subjectFocusMode != SubjectFocusMode.OFF && thermal < PowerManager.THERMAL_STATUS_SEVERE) {
            return when {
                lens.supportsFaceDetectFull -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_FULL
                lens.supportsFaceDetectSimple -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_SIMPLE
                else -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
            }
        }
        val needAwbFd = state.manualWbKelvin !in 2000..10000 &&
            (state.awbModeHint == "AutoSmart" || state.awbModeHint == "MixedLocal") &&
            thermal < PowerManager.THERMAL_STATUS_MODERATE
        return when {
            !needAwbFd -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
            lens.supportsFaceDetectSimple -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_SIMPLE
            lens.supportsFaceDetectFull -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_FULL
            else -> CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        }
    }

    private fun applyHardwareAsics(req: CaptureRequest.Builder, lens: LensInfo, totalZoom: Float): Float {
        req.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, threeA.resolveAntibandingRequestMode(lens))
        if (lens.supportsEdgeModeOff) req.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
        if (lens.supportsOisStab) req.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON)
        if (lens.supportsFaceDetect) {
            req.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, desiredFaceDetectMode(lens, state.currentThermalStatus))
        }
        vendorTrials.activeHwHdr?.takeIf { it.camId == lens.logicalId }?.let {
            UiDispatch.safeCall(TAG, "applyHwHdr") { it.apply(req) }
        }
        var appliedHalZoom = 1.0f
        vendorTrials.activeIsz?.takeIf { it.camId == lens.logicalId }?.let { isz ->
            UiDispatch.safeCall(TAG, "applyIsz") { isz.apply(req) }
            if (Build.VERSION.SDK_INT >= 30 && totalZoom >= 1.95f && isIszReadyFor(lens)) {
                val (hz, _) = computeZoomSplit(lens, totalZoom)
                if (hz > 1.01f) {
                    UiDispatch.safeCall(TAG, "applyZoomRatio") {
                        req.set(CaptureRequest.CONTROL_ZOOM_RATIO, hz)
                        appliedHalZoom = hz
                    }
                }
            }
        }
        vendorTrials.activeRemosaic?.takeIf { it.camId == lens.logicalId }?.let {
            UiDispatch.safeCall(TAG, "applyRemosaic") { it.apply(req) }
        }
        vendorTrials.activeIdealRaw?.takeIf { it.camId == lens.logicalId }?.let {
            UiDispatch.safeCall(TAG, "applyIdealRaw") { it.apply(req) }
        }
        return appliedHalZoom
    }

    private fun refreshRepeatingFps(forceSubmit: Boolean = true) {
        val lens = state.currentLens ?: return
        val cam = deviceMgr.camera ?: return
        val ses = deviceMgr.session ?: return
        val ps = deviceMgr.previewSurface ?: return
        if (sequencer.isBusy() || threeA.isBusyForInteractiveReconfig()) {
            pendingRefreshAfterBurst = true
            if (forceSubmit) pendingForceRefreshAfterBurst = true
            return
        }
        val pref60 = state.prefer60Fps && !state.settingsOverlayOpen
        val thermal = state.currentThermalStatus
        val mExp = state.manualExp
        val nowMs = SystemClock.elapsedRealtime()
        sessionCfg.updateThermalState(thermal, ThermalHeadroomCache.sample(powerManager))
        if (mExp.enabled && pref60) {
            val clampedExp = mExp.shutterNs.coerceIn(lens.minExposureNs, lens.maxExposureNs)
            sessionCfg.updateExposureState(clampedExp, nowMs, true, immediateDrop = true)
        }
        val nextRange = sessionCfg.chooseFpsRange(lens.logicalId, pref60)
        // Never tear down & recreate the CameraCaptureSession purely because Settings sheet paused 60->30fps!
        val wantSize = if (state.settingsOverlayOpen && sessionCfg.configuredPreviewSize != null) {
            sessionCfg.configuredPreviewSize!!
        } else {
            sessionCfg.desiredPreviewSize(lens, nextRange, thermal)
        }
        val wantFdMode = desiredFaceDetectMode(lens, thermal)
        if (!forceSubmit && nextRange == state.activeFpsRange && wantSize == sessionCfg.configuredPreviewSize && wantFdMode == lastAppliedFdMode) {
            return
        }
        if (deviceMgr.rawReader != null && sessionCfg.configuredPreviewSize != null && sessionCfg.configuredPreviewSize != wantSize) {
            state.activeFpsRange = nextRange
            pendingFpsRefresh = false
            if (nextRange.upper.coerceIn(15, 60) != state.effectiveFps) lastFpsSwitchMs = nowMs
            state.publish()
            deviceMgr.recreateSessionForSizeChange(lens)
            return
        }
        val prevRange = state.activeFpsRange
        UiDispatch.safeCall(TAG, "refreshRepeatingFps") {
            val req = sessionCfg.buildPreviewRequest(
                cam, ps, nextRange, state.aeAfLocked, mExp.enabled,
                afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                continuousAfWithRegions = threeA.subjectOwnsRegions,
                supportsAf = lens.supportsAf,
                forceAfAuto = threeA.shouldHoldAfModeAuto(),
                antiBandingMode = threeA.resolveAntibandingRequestMode(lens)
            ) {
                threeA.applyManualControls(it, lens)
                applyHardwareAsics(it, lens, state.requestedTotalZoom)
            }
            ses.setRepeatingRequest(req, previewCallback, handler)
            state.activeFpsRange = nextRange
            state.effectiveFps = nextRange.upper.coerceIn(15, 60)
            lastAppliedFdMode = wantFdMode
            pendingFpsRefresh = false
            if (nextRange != prevRange) lastFpsSwitchMs = nowMs
            state.publish()
            notifyEffectiveFps()
        }
    }

    private fun computeLivePae(lens: LensInfo, mode: CaptureMode, burstCount: Int): PaeSolution {
        val (tier, gyro) = gyroTracker.stabilitySnapshot()
        val ettrAllowed = state.autoEttrEnabled && state.meteringMode != MeteringMode.HIGHLIGHT
        // strictly use fresh timestamped ETTR reading (<= 1500 ms) so stale dark
        // quantiles never outlive their scene and suppress highlight rescue!
        val ettrR = if (ettrAllowed) colorAssist.getFreshEttrReading() else null
        val verifiedHw = vendorTrials.activeHwHdr?.takeIf { !it.trial && it.camId == lens.logicalId }
        val chPae = lensRegistry.getCharacteristics(lens.logicalId)
        val baseWlPae = chPae?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        val loficVerified = verifiedHw != null &&
            (vendorTrials.observedGt10Bit(lens.logicalId, verifiedHw.keyName, baseWlPae) ||
                state.lastDynWhiteLevel > maxOf(1023, baseWlPae))
        val hasShortBrackets = (mode == CaptureMode.ULTRA || mode == CaptureMode.HDR_PLUS) && burstCount >= 2
        val maxPullbackEv = ProgramAeSolver.ettrPullbackCapEv(
            mode = mode,
            hasShortBrackets = hasShortBrackets,
            loficActive = loficVerified,
            p10Vf = ettrR?.p10Vf ?: 0.25f,
            p50Vf = ettrR?.p50Vf ?: 0.45f,
            clipFrac = ettrR?.clipFrac ?: 0.0f,
            p95Vf = ettrR?.p95Vf ?: 0.70f
        )
        return ProgramAeSolver.solve(
            halExpNs = state.lastExposureNs, halIso = state.lastIso, halBoost = state.lastPostRawBoost,
            minExpNs = lens.minExposureNs, maxExpNs = lens.maxExposureNs,
            minIso = lens.minIso, maxIso = lens.maxIso, maxAnalogIso = lens.maxAnalogIso.coerceIn(lens.minIso, lens.maxIso),
            supportsPostRawBoost = lens.supportsPostRawBoost,
            minPostRawBoost = lens.minPostRawBoost, maxPostRawBoost = lens.maxPostRawBoost,
            equivFocal35mm = lens.equivFocal35mm, totalZoom = state.requestedTotalZoom,
            oisActive = lens.supportsOisStab, stability = tier, gyroRadS = gyro,
            captureMode = mode.wireName, paeMode = state.paeMode, burstCount = burstCount,
            mainsHz = threeA.effectiveMainsHz(),
            ettrEnabled = ettrAllowed && ettrR != null,
            ettrDesiredEv = ettrR?.shiftEv ?: 0f,
            ettrClipFrac = ettrR?.clipFrac ?: 0f,
            ettrSpecularBypass = ettrR?.specularBypass ?: false,
            ettrMaxPullbackEv = maxPullbackEv
        )
    }

    private fun pushLivePaeIfAuto() {
        val l = state.currentLens ?: return
        if (state.hasValidAeReading && !state.manualExp.enabled) {
            val mode = state.captureModeHint
            val count = CaptureModePolicy.expectedBurstCount(mode, state.currentThermalStatus, state.hdrBurstPref)
            val sol = computeLivePae(l, mode, count)
            state.lastPaeSolution = sol
            state.publish()
            onPaeTelemetry(sol)
        }
    }

    private fun notifySubjectTemplateIfChanged() {
        val nowActive = subjectTracker.hasActiveTemplate()
        if (nowActive != lastReportedTemplateActive) {
            lastReportedTemplateActive = nowActive
            onSubjectTemplateChanged?.invoke(nowActive)
        }
    }

    private fun clearSubjectTrackingState(emitEmpty: Boolean) {
        subjectTracker.reset()
        notifySubjectTemplateIfChanged()
        tapOverrideUntilMs = 0L
        lastObjTrackNs = 0L
        lastObjTrackWallMs = 0L
        lastSubjectBoxEmitMs = 0L
        subjectEmptyFrames = 0
        lastSubjectClearMs = 0L
        if (emitEmpty && subjectBoxesShowing) {
            subjectBoxesShowing = false
            mainHandler.post { onSubjectBoxesChanged(emptyList()) }
        }
    }

    private fun emitSubjectBoxes(boxes: List<SubjectBox>, nowMs: Long) {
        if (boxes.isEmpty()) {
            if (subjectBoxesShowing) {
                subjectBoxesShowing = false
                lastSubjectBoxEmitMs = nowMs
                mainHandler.post { onSubjectBoxesChanged(emptyList()) }
            }
            return
        }
        if (subjectBoxesShowing && nowMs - lastSubjectBoxEmitMs < 66L) return
        subjectBoxesShowing = true
        lastSubjectBoxEmitMs = nowMs
        mainHandler.post { onSubjectBoxesChanged(boxes) }
    }

    private fun canSubjectDriveAe(): Boolean =
        !state.manualExp.enabled &&
            (state.meteringMode == MeteringMode.EVALUATIVE ||
                state.meteringMode == MeteringMode.CENTER_WEIGHTED ||
                (state.meteringMode == MeteringMode.SPOT && state.spotLinkAf))

    private fun pushSubjectRegionsIfNeeded(
        ses: CameraCaptureSession,
        cam: CameraDevice,
        ps: Surface,
        lens: LensInfo,
        mr: MeteringRectangle,
        box: SubjectBox,
        nowMs: Long
    ) {
        if (threeA.isBusyForInteractiveReconfig() || sequencer.isBusy()) return
        val cx = (box.left + box.right) * 0.5f
        val cy = (box.top + box.bottom) * 0.5f
        val rw = (box.right - box.left).coerceAtLeast(0.02f)
        val rh = (box.bottom - box.top).coerceAtLeast(0.02f)
        if (!subjectTracker.shouldPushRegion(cx, cy, rw, rh, nowMs)) return
        val ch = lensRegistry.getCharacteristics(lens.logicalId) ?: return
        val maxAf = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        val maxAe = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
        val arr = arrayOf(mr)
        val nextAf = if (maxAf > 0) arr else state.activeAfRects
        val driveAe = maxAe > 0 && canSubjectDriveAe()
        val nextAe = if (driveAe) arr else state.activeAeRects
        if (maxAf <= 0 && !driveAe) return
        state.activeAfRects = nextAf
        state.activeAeRects = nextAe
        threeA.subjectOwnsRegions = true
        subjectEmptyFrames = 0
        state.publish()
        UiDispatch.safeCall(TAG, "subjectRegionUpdate") {
            val req = sessionCfg.buildPreviewRequest(
                cam, ps, state.activeFpsRange, aeAfLocked = false,
                manualExposureEnabled = state.manualExp.enabled,
                afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                continuousAfWithRegions = true, supportsAf = lens.supportsAf,
                antiBandingMode = threeA.resolveAntibandingRequestMode(lens)
            ) {
                threeA.applyManualControls(it, lens)
                applyHardwareAsics(it, lens, state.requestedTotalZoom)
            }
            ses.setRepeatingRequest(req, previewCallback, handler)
        }
    }

    private fun maybeUpdateSubjectTracking(
        ses: CameraCaptureSession,
        res: TotalCaptureResult,
        lens: LensInfo,
        nowMs: Long
    ) {
        val mode = state.subjectFocusMode
        if (mode == SubjectFocusMode.OFF) {
            if (subjectBoxesShowing) emitSubjectBoxes(emptyList(), nowMs)
            return
        }
        val cam = deviceMgr.camera ?: return
        val ps = deviceMgr.previewSurface ?: return
        if (state.aeAfLocked || sequencer.isBusy() || threeA.isBusyForInteractiveReconfig()) {
            if (state.aeAfLocked && subjectBoxesShowing) emitSubjectBoxes(emptyList(), nowMs)
            return
        }
        val ch = lensRegistry.getCharacteristics(lens.logicalId) ?: return
        val activeArray = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return
        val isFront = lens.facing == CameraCharacteristics.LENS_FACING_FRONT
        val totalZoom = state.requestedTotalZoom.coerceAtLeast(1.0f)
        val inTapOverride = nowMs < tapOverrideUntilMs
        val fdActive = desiredFaceDetectMode(lens, state.currentThermalStatus) != CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        val hasObjLock = mode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()

        var selectedMr: MeteringRectangle? = null
        var selectedBox: SubjectBox? = null
        var boxes: List<SubjectBox> = emptyList()

        if (!inTapOverride && !hasObjLock && fdActive) {
            val faces = res.get(CaptureResult.STATISTICS_FACES)
            val (faceMr, faceBoxes) = subjectTracker.selectFaces(
                faces, activeArray, lens.sensorOrientation, isFront, totalZoom
            )
            if (faceMr != null && faceBoxes.isNotEmpty()) {
                selectedMr = faceMr
                selectedBox = faceBoxes.firstOrNull { it.isPrimary } ?: faceBoxes[0]
                boxes = faceBoxes
            }
        }
        if (selectedMr == null && hasObjLock) {
            val copier = meterRgbaCopier
            if (copier != null && nowMs - lastObjTrackWallMs >= 90L) {
                val ts = copier(objMeterBuf)
                if (ts > 0L && ts != lastObjTrackNs) {
                    lastObjTrackNs = ts
                    lastObjTrackWallMs = nowMs
                    val (objMr, objBox) = subjectTracker.trackObjectFromMeter(
                        objMeterBuf, SubjectFocusTracker.METER_W, SubjectFocusTracker.METER_H,
                        activeArray, lens.sensorOrientation, isFront, totalZoom
                    )
                    if (objMr != null && objBox != null) {
                        selectedMr = objMr
                        selectedBox = objBox
                        boxes = listOf(objBox)
                    } else if (!subjectTracker.hasActiveTemplate()) {
                        notifySubjectTemplateIfChanged()
                        emitSubjectBoxes(emptyList(), nowMs)
                    }
                } else if (subjectBoxesShowing) {
                    return
                }
            } else if (subjectBoxesShowing) {
                return
            }
        }

        if (selectedMr != null && selectedBox != null) {
            subjectEmptyFrames = 0
            emitSubjectBoxes(boxes, nowMs)
            if (!inTapOverride || selectedBox.isObject) {
                pushSubjectRegionsIfNeeded(ses, cam, ps, lens, selectedMr, selectedBox, nowMs)
            }
        } else {
            emitSubjectBoxes(emptyList(), nowMs)
            if (threeA.subjectOwnsRegions && !inTapOverride) {
                subjectEmptyFrames++
                if (subjectEmptyFrames >= 3 && nowMs - lastSubjectClearMs >= 250L) {
                    threeA.subjectOwnsRegions = false
                    subjectEmptyFrames = 0
                    lastSubjectClearMs = nowMs
                    state.activeAfRects = null
                    state.activeAeRects = threeA.computeBaseAeRegions(lens, null)
                    subjectTracker.clearLastAppliedCoords(nowMs)
                    state.publish()
                    UiDispatch.safeCall(TAG, "subjectRegionClear") {
                        val req = sessionCfg.buildPreviewRequest(
                            cam, ps, state.activeFpsRange, aeAfLocked = false,
                            manualExposureEnabled = state.manualExp.enabled,
                            afMeteringRects = null, aeMeteringRects = state.activeAeRects,
                            continuousAfWithRegions = true, supportsAf = lens.supportsAf,
                            antiBandingMode = threeA.resolveAntibandingRequestMode(lens)
                        ) {
                            threeA.applyManualControls(it, lens)
                            applyHardwareAsics(it, lens, state.requestedTotalZoom)
                        }
                        ses.setRepeatingRequest(req, previewCallback, handler)
                    }
                }
            }
        }
    }

    private var previewCbErrLogged = false

    private val previewCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
            try {
                handlePreviewCompleted(s, r, res)
            } catch (t: Throwable) {
                if (!previewCbErrLogged) {
                    previewCbErrLogged = true
                    BootCrashGuard.recordNonFatal(appCtx, "previewCallback.onCaptureCompleted", t)
                }
            }
        }

        private fun handlePreviewCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
            if (s !== deviceMgr.session) return
            state.lastPreviewFrameNumber = res.frameNumber
            res.get(CaptureResult.SENSOR_TIMESTAMP)?.let { if (it > 0L) state.lastPreviewSensorTsNs = it }
            val exp = res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val iso = res.get(CaptureResult.SENSOR_SENSITIVITY)
            val nowMs = SystemClock.elapsedRealtime()
            val hadValidAe = state.hasValidAeReading
            val pubSnap = state.snapshot
            var snapDirty = false
            if (exp != null && iso != null && exp > 0L && iso > 0) {
                val prevExp = state.lastExposureNs
                val prevIso = state.lastIso
                val prevTot = prevExp.toDouble() * prevIso.toDouble()
                val curTot = exp.toDouble() * iso.toDouble()
                if (hadValidAe && prevTot > 0.0 && abs(curTot - prevTot) / prevTot > 0.10) {
                    state.lastPreviewAeChangeMs = nowMs
                }
                val pubExp = pubSnap.lastExposureNs
                val pubIso = pubSnap.lastIso
                if (!hadValidAe || pubExp <= 0L || pubIso <= 0 ||
                    abs(exp - pubExp) * 100L > pubExp * 3L ||
                    abs(iso - pubIso) * 100 > pubIso * 3
                ) {
                    snapDirty = true
                }
                state.lastExposureNs = exp
                state.lastIso = iso
                state.hasValidAeReading = true
                if ((exp != lastReportedExpNs || iso != lastReportedIso) && nowMs - lastTelemetryMs >= 300L) {
                    lastReportedExpNs = exp; lastReportedIso = iso; lastTelemetryMs = nowMs
                    onExposureTelemetry(exp, iso)
                }
            } else {
                if (exp != null && exp != pubSnap.lastExposureNs) {
                    state.lastExposureNs = exp
                    snapDirty = true
                }
                if (iso != null && iso != pubSnap.lastIso) {
                    state.lastIso = iso
                    snapDirty = true
                }
            }
            res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)?.let { boost ->
                val prevBoost = state.lastPostRawBoost
                if (hadValidAe && prevBoost > 0 && abs(boost - prevBoost) > prevBoost * 0.10) {
                    state.lastPreviewAeChangeMs = nowMs
                }
                val pubBoost = pubSnap.lastPostRawBoost
                if (pubBoost <= 0 || abs(boost - pubBoost) * 100 > pubBoost * 3) {
                    snapDirty = true
                }
                state.lastPostRawBoost = boost
            }
            val awbNow = res.get(CaptureResult.CONTROL_AWB_STATE)
            val awbStateChanged = awbNow != null && awbNow != state.lastAwbState
            if (awbNow != null) {
                state.lastAwbState = awbNow
                if (awbStateChanged) snapDirty = true
            }
            val lens = state.currentLens ?: return
            if (state.lastColorTransform == null || state.lastColorGains == null || awbStateChanged ||
                nowMs - lastColorMetaReadMs >= 1000L || state.lastPreviewAeChangeMs > lastColorMetaReadMs
            ) {
                lastColorMetaReadMs = nowMs
                res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { ct ->
                    if (ct != state.lastColorTransform) {
                        state.lastColorTransform = ct
                        snapDirty = true
                    }
                    threeA.markColorTransformLens(lens.logicalId)
                }
                res.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { cg ->
                    if (cg != state.lastColorGains) {
                        state.lastColorGains = cg
                        snapDirty = true
                    }
                }
            }
            if (state.lastPreviewTonemapCurve == null ||
                nowMs - lastTonemapReadMs >= 1000L || state.lastPreviewAeChangeMs > lastTonemapReadMs ||
                state.lastEvChangeMs > lastTonemapReadMs
            ) {
                res.get(CaptureResult.TONEMAP_CURVE)?.let { tc ->
                    if (tc != state.lastPreviewTonemapCurve) {
                        state.lastPreviewTonemapCurve = tc
                        snapDirty = true
                    }
                    lastTonemapReadMs = nowMs
                }
            }
            // Step 0 + B2: Sample SENSOR_DYNAMIC_WHITE_LEVEL (and non-trial dynBl baseline for B3 IdealRAW)
            // at 1 Hz unconditionally so >10-bit range is detected on the default path and RAW10 locks back to RAW16.
            if (nowMs - lastDynWlReadMs >= 1000L || lastDynWlReadMs == 0L) {
                lastDynWlReadMs = nowMs
                val wl = res.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                if (wl != null && wl > 0) {
                    if (wl != state.lastDynWhiteLevel) {
                        state.lastDynWhiteLevel = wl
                        snapDirty = true
                    }
                    val hwKey = vendorTrials.activeHwHdr?.takeIf { !it.trial && it.camId == lens.logicalId }?.keyName
                    if (wl > 1023 || hwKey != null) {
                        recordObservedRawBitDepth(lens.logicalId, hwKey, wl)
                    }
                }
                if (vendorTrials.activeIdealRaw == null) {
                    val blObj = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
                    val blArr = blObj?.let { floatArrayOf(it[0], it[1], it[2], it[3]) }
                    vendorTrials.recordDefaultRadiometryBaseline(lens.logicalId, wl, blArr)
                }
            }

            // Delegate 3A result processing (`CAM-01` AF, `T1-7` flicker, `T1-9` ISZ zoom feedback)
            val prevActualHalZoom = state.actualHalZoom
            threeA.onPreviewResult(res, lens, nowMs)
            if (abs(state.actualHalZoom - prevActualHalZoom) > 0.01f) {
                snapDirty = true
            }
            if (snapDirty) state.publish()

            // PT-6: Pause physical gyro in bright daylight idle (shutter <= 1/250s & ISO <= 2x base) with hysteresis;
            // capture always overrides via updateGyroRunState().
            if (!sequencer.isBusy() && state.hasValidAeReading) {
                val nextPause = if (!gyroPausedBrightDaylight) {
                    state.lastExposureNs in 1L..4_000_000L && state.lastIso in 1..(lens.minIso * 2)
                } else {
                    !(state.lastExposureNs >= 7_000_000L || state.lastIso > lens.minIso * 3)
                }
                if (nextPause != gyroPausedBrightDaylight) {
                    gyroPausedBrightDaylight = nextPause
                    updateGyroRunState()
                }
            }

            val inTrial = vendorTrials.activeHwHdr?.trial == true || vendorTrials.vlabTrialActive?.trial == true
            val mExpNow = state.manualExp
            val needManualObjTrack = state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()
            if (mExpNow.enabled && !needManualObjTrack && lastEttrCadenceLevel != 0) {
                lastEttrCadenceLevel = 0
                onEttrCadenceChanged(0)
            } else if (mExpNow.enabled && needManualObjTrack && lastEttrCadenceLevel != 1) {
                lastEttrCadenceLevel = 1
                onEttrCadenceChanged(1)
            }
            if (mExpNow.enabled) {
                val tgtSh = mExpNow.shutterNs.coerceIn(lens.minExposureNs, lens.maxExposureNs)
                val tgtIso = mExpNow.iso.coerceIn(lens.minIso, lens.maxIso)
                val reqAeMode = r.get(CaptureRequest.CONTROL_AE_MODE)
                val reqSh = r.get(CaptureRequest.SENSOR_EXPOSURE_TIME)
                val reqIso = r.get(CaptureRequest.SENSOR_SENSITIVITY)
                val reqMatches = reqAeMode == CaptureRequest.CONTROL_AE_MODE_OFF &&
                    reqSh != null && abs(reqSh - tgtSh) <= (tgtSh * 0.05).toLong().coerceAtLeast(1_000L) &&
                    (reqIso == null || reqIso == tgtIso)
                val publishGain: Float? = synchronized(previewEvLock) {
                    val wantGain = when {
                        !state.manualExp.enabled -> 1.0f
                        !reqMatches -> prevEvGain
                        exp != null && exp > 0L -> {
                            val shRatio = tgtSh.toDouble() / exp.toDouble()
                            val isoRatio = if (iso != null && iso > 0) tgtIso.toDouble() / iso.toDouble() else 1.0
                            val comb = shRatio * isoRatio
                            if (comb > 1.08 || comb < 0.92) comb.toFloat().coerceIn(0.25f, 4.0f) else 1.0f
                        }
                        else -> 1.0f
                    }
                    if (abs(wantGain - prevEvGain) > 0.03f || (wantGain == 1.0f && prevEvGain != 1.0f)) {
                        prevEvGain = wantGain
                        prevEvGain
                    } else {
                        null
                    }
                }
                if (publishGain != null) {
                    val (wr, wg, wb) = colorAssist.currentWbScale()
                    onPreviewAdjustChanged(wr, wg, wb, publishGain)
                }
            } else {
                val resetGain = synchronized(previewEvLock) {
                    if (!state.manualExp.enabled && prevEvGain != 1.0f) {
                        prevEvGain = 1.0f
                        true
                    } else {
                        false
                    }
                }
                if (resetGain) {
                    val (wr, wg, wb) = colorAssist.currentWbScale()
                    onPreviewAdjustChanged(wr, wg, wb, 1.0f)
                }
            }

            // Refresh ThermalHeadroomCache every 15s even at 30fps so proactive thermal FPS & burst stepping stay current.
            if (nowMs - lastThermalSampleMs >= 15_000L) {
                lastThermalSampleMs = nowMs
                ThermalHeadroomCache.sample(powerManager)
            }

            val effPref60 = state.prefer60Fps && !state.settingsOverlayOpen
            if (!sequencer.isBusy() && !threeA.isBusyForInteractiveReconfig() && !inTrial && !state.aeAfLocked && (state.activeAfRects == null || threeA.subjectOwnsRegions)) {
                val effExp = if (mExpNow.enabled) mExpNow.shutterNs.coerceIn(lens.minExposureNs, lens.maxExposureNs) else (exp ?: 0L)
                val expChanged = if (effPref60) {
                    sessionCfg.updateExposureState(effExp, nowMs, true, immediateDrop = mExpNow.enabled)
                } else false
                val thermalChanged = sessionCfg.updateThermalState(state.currentThermalStatus, ThermalHeadroomCache.sample(powerManager))
                if (expChanged || thermalChanged) {
                    val targetRange = sessionCfg.chooseFpsRange(lens.logicalId, effPref60)
                    pendingFpsRefresh = targetRange != state.activeFpsRange
                }
                if (pendingFpsRefresh && nowMs - lastFpsSwitchMs >= 2000L) {
                    pendingFpsRefresh = false
                    lastFpsSwitchMs = nowMs
                    refreshRepeatingFps(forceSubmit = false)
                }
            }

            val paeOrEttrActive = state.paeMode != PaeProfile.HAL_AUTO || state.autoEttrEnabled
            val meterOnlyActive = !paeOrEttrActive && (
                state.meteringMode == MeteringMode.HIGHLIGHT ||
                    state.awbModeHint != "HalRaw" ||
                    (state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate())
                )
            if (!sequencer.isBusy() && state.hasValidAeReading && !mExpNow.enabled && !state.settingsOverlayOpen && (paeOrEttrActive || meterOnlyActive) && nowMs - lastPaeTelemetryMs >= 220L) {
                lastPaeTelemetryMs = nowMs
                val sol = if (paeOrEttrActive) {
                    val mode = state.captureModeHint
                    val count = CaptureModePolicy.expectedBurstCount(mode, state.currentThermalStatus, state.hdrBurstPref)
                    computeLivePae(lens, mode, count)
                } else null
                val gyroRadS = sol?.gyroRadS ?: gyroTracker.stabilitySnapshot().second
                val highMotion = gyroRadS >= 0.08f
                val needFastMeter = state.autoEttrEnabled ||
                    state.meteringMode == MeteringMode.HIGHLIGHT ||
                    state.awbModeHint != "HalRaw" ||
                    (state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate())
                val lastInteractionMs = maxOf(state.lastEvChangeMs, state.lastPreviewAeChangeMs, state.lastLensOrHdrChangeMs)
                // PT-6 fix: when physical gyro is intentionally paused in bright daylight idle, gyroRadS is -1f;
                // treat it as calm/steady so ETTR PBO cadence cleanly backs off from 5 Hz -> 1 Hz!
                val isCalmGyro = gyroRadS in 0f..0.04f || (gyroPausedBrightDaylight && gyroRadS < 0f)
                val targetCadence = if (!needFastMeter) {
                    0
                } else when {
                    highMotion -> { steadySinceMs = 0L; 2 }
                    isCalmGyro && nowMs - lastInteractionMs >= 2500L -> {
                        if (state.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT && subjectTracker.hasActiveTemplate()) {
                            steadySinceMs = 0L; 1
                        } else {
                            if (steadySinceMs == 0L) steadySinceMs = nowMs
                            if (nowMs - steadySinceMs >= 3000L) 0 else 1
                        }
                    }
                    else -> { steadySinceMs = 0L; 1 }
                }
                if (targetCadence != lastEttrCadenceLevel) {
                    lastEttrCadenceLevel = targetCadence
                    onEttrCadenceChanged(targetCadence)
                }
                if (sol != null) {
                    val ettrTenth = kotlin.math.round(sol.ettrShiftEv * 10f).toInt()
                    val emitKey = "${sol.shutterNs}:${sol.iso}:${sol.stability.ordinal}:${sol.lowLightExtended}:${sol.ettrActive}:$ettrTenth:${sol.bypassed}"
                    if (emitKey != lastPaeEmitKey || state.lastPaeSolution == null) {
                        lastPaeEmitKey = emitKey
                        lastPaeEmitMs = nowMs
                        state.lastPaeSolution = sol
                        state.publish()
                        onPaeTelemetry(sol)
                    } else {
                        state.lastPaeSolution = sol
                    }
                }
            }

            maybeUpdateSubjectTracking(s, res, lens, nowMs)

            vendorTrials.activeHwHdr?.takeIf { it.trial }?.let { hw ->
                val ev = vendorTrials.onFrameCompleted(hw, lens, res)
                when (ev.outcome) {
                    VendorKeyTrialController.FrameOutcome.FAILED_READBACK ->
                        deviceMgr.markTrialFailedAndReopen(hw, ev.stateStr, state.currentEpoch())
                    VendorKeyTrialController.FrameOutcome.PASSED -> {
                        deviceMgr.cancelTrialWatchdog()
                        onHwHdrStatus("${lens.label} 已启用传感器硬件 HDR：${hw.kind}${ev.extraInfo}")
                        val rmEligible = state.remosaicPolicy == 1 && lens.hasRemosaicKey &&
                            lens.rawSize.width.toLong() * lens.rawSize.height.toLong() > 20_000_000L
                        val irEligible = state.idealRawPolicy == 1 && lens.hasIdealRawKey
                        val wantCompactReopen = state.preferCompactRaw10 &&
                            deviceMgr.resolveEffectiveRawFormat(lens) != lens.rawFormat
                        if ((lens.facing == CameraCharacteristics.LENS_FACING_BACK && (
                                (state.iszPolicy == 0 && lens.hasIszKey && vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_ISZ) == null) ||
                                    (rmEligible && vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_REMOSAIC) == null) ||
                                    (irEligible && vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_IDEAL_RAW) == null)
                                )) || wantCompactReopen
                        ) {
                            if (!sequencer.isBusy()) deviceMgr.requestOpen(lens) else pendingVlabChainAfterBurst = lens
                        }
                    }
                    else -> {}
                }
            }
            vendorTrials.vlabTrialActive?.takeIf { it.trial }?.let { vt ->
                val ev = vendorTrials.onFrameCompleted(vt, lens, res, lensRegistry.getCharacteristics(lens.logicalId))
                when (ev.outcome) {
                    VendorKeyTrialController.FrameOutcome.FAILED_READBACK ->
                        deviceMgr.markTrialFailedAndReopen(vt, ev.stateStr, state.currentEpoch())
                    VendorKeyTrialController.FrameOutcome.PASSED -> {
                        deviceMgr.cancelTrialWatchdog()
                        if (vt.kind == "ISZ") onResidualZoomChanged(computeZoomSplit(lens, state.requestedTotalZoom).second)
                        onVlabStatus("${lens.label} ${vt.kind} 探测通过 (${ev.stateStr}, ${ev.extraInfo})")
                        val rmEligible = state.remosaicPolicy == 1 && lens.hasRemosaicKey &&
                            lens.rawSize.width.toLong() * lens.rawSize.height.toLong() > 20_000_000L
                        val irEligible = state.idealRawPolicy == 1 && lens.hasIdealRawKey
                        val nextTrialPending = (vt.kind == "ISZ" && rmEligible &&
                            vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_REMOSAIC) == null) ||
                            ((vt.kind == "ISZ" || vt.kind == "REMOSAIC") && irEligible &&
                                vendorTrials.getState(TrialBucket.VLAB, lens.logicalId, KEY_IDEAL_RAW) == null)
                        val wantCompactReopen = state.preferCompactRaw10 &&
                            deviceMgr.resolveEffectiveRawFormat(lens) != lens.rawFormat
                        if (nextTrialPending || wantCompactReopen) {
                            if (!sequencer.isBusy()) deviceMgr.requestOpen(lens) else pendingVlabChainAfterBurst = lens
                        }
                    }
                    else -> {}
                }
            }
        }

        override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: CaptureFailure) {
            try {
                if (s !== deviceMgr.session) return
                vendorTrials.activeHwHdr?.takeIf { it.trial }?.let {
                    if (vendorTrials.onFrameFailed(it)) deviceMgr.markTrialFailedAndReopen(it, "frames", state.currentEpoch())
                    return
                }
                vendorTrials.vlabTrialActive?.takeIf { it.trial }?.let {
                    if (vendorTrials.onFrameFailed(it)) deviceMgr.markTrialFailedAndReopen(it, "frames", state.currentEpoch())
                }
            } catch (t: Throwable) {
                if (!previewCbErrLogged) {
                    previewCbErrLogged = true
                    BootCrashGuard.recordNonFatal(appCtx, "previewCallback.onCaptureFailed", t)
                }
            }
        }
    }
}
