package dev.rawstock.cam

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ln

/**
 * Pure native Android camera UI (ZERO Compose, ZERO Material3, ZERO AndroidX).
 * Delegates persistence to [CameraPrefsStore], LUT state to [LutCatalog], overlay rendering to
 * [ViewfinderOverlayView], and settings sheet layout to [SettingsSheetController].
 */
class MainActivity : Activity(), SettingsActions {
    private lateinit var surfaceView: SurfaceView
    private lateinit var lensVeilView: View
    private lateinit var overlayView: ViewfinderOverlayView
    private lateinit var cameraStateOverlay: LinearLayout
    private lateinit var cameraStateTitle: TextView
    private lateinit var cameraStateActionBtn: TextView
    private lateinit var topStack: LinearLayout
    private lateinit var topBar: LinearLayout
    private lateinit var floatingTopOverlay: LinearLayout
    private lateinit var bottomDeck: LinearLayout
    private lateinit var floatingModeCaptionBar: LinearLayout
    private lateinit var floatingModeCaption: TextView
    private lateinit var floatingAdvisorDismissBtn: TextView
    private lateinit var floatingBottomDrawer: LinearLayout
    private lateinit var filmDrawer: LinearLayout
    private lateinit var filmDrawerMonoPill: TextView
    private lateinit var filmDrawerFilmFxPill: TextView
    private lateinit var filmDrawerDrtPill: TextView
    private lateinit var filmDrawerComparePill: TextView
    private lateinit var filmTogglePill: TextView
    private lateinit var settingsSheet: SettingsSheetController
    private lateinit var brandScroll: HorizontalScrollView
    private lateinit var brandStrip: LinearLayout
    private lateinit var lutScroll: HorizontalScrollView
    private lateinit var telemetryRow1: LinearLayout
    private lateinit var telemetryRow2: LinearLayout
    private lateinit var hudText: TextView
    private lateinit var expPill: TextView
    private lateinit var meteringPill: TextView
    private lateinit var comparePill: TextView
    private lateinit var aeLockPill: TextView
    private lateinit var drtBadgePill: TextView
    private lateinit var toastPill: TextView
    private lateinit var lensStrip: LinearLayout
    private lateinit var lutStrip: LinearLayout
    private lateinit var modeStrip: LinearLayout
    private lateinit var exposureDrawer: ExposureDrawerController
    private lateinit var meteringDrawer: LinearLayout
    private val meteringModeChips = mutableListOf<Pair<MeteringMode, TextView>>()
    private lateinit var meterQuickEttrChip: TextView
    private lateinit var meterQuickZebraChip: TextView
    private lateinit var meterQuickSpotLinkChip: TextView
    private var meteringExpanded = false
    private val sceneDrAdvisor = SceneDrAdvisor()
    private val modeTabViews = mutableListOf<Pair<String, TextView>>()
    private var modePrewarmRunnable: Runnable? = null
    private lateinit var zoomBadgePill: TextView
    private lateinit var thumbFrame: FrameLayout
    private lateinit var thumbView: ImageView
    private lateinit var thumbProgressRing: ThumbProgressRingView
    private lateinit var thumbPlaceholder: TextView
    private lateinit var thumbHdrBadge: TextView
    private lateinit var shutterOuter: FrameLayout
    private lateinit var shutterInner: TextView
    private lateinit var shutterRing: ShutterRingView
    private lateinit var flipBtnWrap: FrameLayout
    private lateinit var flipBtn: TextView
    private var lastPendingThumbTapMs = 0L
    private lateinit var hdrTopPill: TextView
    private lateinit var rawTopPill: TextView
    private lateinit var timerTopPill: TextView
    private lateinit var subjectTopPill: TextView
    private lateinit var settingsTopPill: TextView
    private lateinit var profilerOverlay: LinearLayout
    private lateinit var profilerOverlayText: TextView
    private lateinit var profilerWaterfallBar: LinearLayout

    private lateinit var prefsStore: CameraPrefsStore
    private val lutCatalog = LutCatalog()
    private lateinit var profiler: HardwareProfiler
    @Volatile private var cachedDirHealth: ProfileDirMaintainer.DirHealth? = null
    private lateinit var glPreview: GlZeroCopyPreview
    private lateinit var cam: Camera2Controller
    private lateinit var orientCtrl: OrientationLevelController
    private lateinit var diagHud: DiagnosticsHudController

    private val uiHandler = Handler(Looper.getMainLooper())
    private val ioExec = java.util.concurrent.ThreadPoolExecutor(
        2, 2, 6L, java.util.concurrent.TimeUnit.SECONDS,
        java.util.concurrent.LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_LESS_FAVORABLE) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-io").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }
    // Normal-priority thread strictly for Vulkan init / AutoTune; pinned off Prime core so driver & Rayon never stall 4.07GHz!
    private val engineExec = java.util.concurrent.ThreadPoolExecutor(
        1, 1, 6L, java.util.concurrent.TimeUnit.SECONDS,
        java.util.concurrent.LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DEFAULT) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-engine").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }
    private val diagExec = java.util.concurrent.ThreadPoolExecutor(
        1, 1, 6L, java.util.concurrent.TimeUnit.SECONDS,
        java.util.concurrent.LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-diag").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }
    private val shotUi = CaptureUiCoordinator()
    private val exportProfInFlight = AtomicBoolean(false)
    private val exportProbeInFlight = AtomicBoolean(false)
    private val autoTuneInFlight = AtomicBoolean(false)
    private val f16SelfTestInFlight = AtomicBoolean(false)
    private var autoTuneDialog: AlertDialog? = null
    @Volatile private var cachedDriverStamp: String? = null
    private val appVersionName: String by lazy {
        try {
            packageManager.getPackageInfo(packageName, 0).versionName?.takeIf { it.isNotBlank() } ?: "2.3.0"
        } catch (_: Throwable) {
            "2.3.0"
        }
    }

    private fun runIdleFastTrim() {
        if (isDestroyed || isFinishing || shotUi.state.pendingSaves > 0 || autoTuneInFlight.get()) return
        val modeNow = prefs.captureMode
        val keepP010 = modeNow == "SINGLE" && prefs.useHeic10Bit
        runDiag {
            if (shotUi.state.pendingSaves != 0 || autoTuneInFlight.get()) return@runDiag
            val keepRaw = if (modeNow == "SINGLE") 1 else 2
            UiDispatch.safeCall("RawstockMain", "shrinkRawPoolFast") { cam.shrinkRawPool(keepRaw) }
            if (!keepP010) {
                UiDispatch.safeCall("RawstockMain", "trimP010PoolFast") { cam.trimP010Pool() }
            }
            UiDispatch.safeCall("RawstockMain", "releaseWarmHeicFast") { HeicHwEncoder.releaseWarmCodec() }
            if (modeNow != "SR2x" && modeNow != "ULTRA") {
                UiDispatch.safeCall("RawstockMain", "trimGpuSr2xFast") { NativeBridge.trimSr2xGpuMemory() }
            }
            if (modeNow != "HDR+" && modeNow != "ULTRA") {
                UiDispatch.safeCall("RawstockMain", "trimGpuMergeFast") { NativeBridge.trimMergeGpuMemory() }
            }
        }
    }

    private fun runIdleDeepTrim() {
        if (isDestroyed || isFinishing || shotUi.state.pendingSaves > 0 || autoTuneInFlight.get()) return
        runDiag {
            if (shotUi.state.pendingSaves != 0 || autoTuneInFlight.get()) return@runDiag
            UiDispatch.safeCall("RawstockMain", "shrinkRawPoolDeep") { cam.shrinkRawPool(1) }
            UiDispatch.safeCall("RawstockMain", "releaseWarmHeicDeep") { HeicHwEncoder.releaseWarmCodec() }
            UiDispatch.safeCall("RawstockMain", "trimIdleGpuDeep") { NativeBridge.trimIdleGpuMemory() }
            UiDispatch.safeCall("RawstockMain", "purgeNativeHeapDeep") { NativeBridge.purgeNativeHeap() }
        }
    }

    private var backLenses: List<LensInfo> = emptyList()
    private var frontLens: LensInfo? = null
    private var lastBackLens: LensInfo? = null
    @Volatile private var activeLens: LensInfo? = null
    private var surfaceAttached = false
    private var cameraOpenedOnce = false

    @Volatile private var prefs = CameraPrefState()
    private var digitalZoom = 1.0f
    private var lastLensSwitchMs = 0L
    private var lastCctK = 0
    private var gpuSupportsF16: Boolean? = null
    private var f16SelfTestVerified: Boolean? = null
    private var currentUiDeg = 0
    private var expHdrAutoReverted = false
    private var isComparingOriginal = false
    private var aeAfLocked = false
    private var activeLutIdx = 0
    private var lastZoomBadgeText = ""
    private var lastPinchIs2x = false
    private var countdownRemaining = 0
    private var countdownRunnable: Runnable? = null
    private var settingsOpen = false
    private var filmExpanded = false
    private var backCallback: Any? = null
    private var topInsetPx = 0
    private var botInsetPx = 0
    private var lastBuiltLensKey = ""
    private data class LensCellViews(val label: String, val equivMm: Int, val cell: LinearLayout, val circle: TextView, val mmText: TextView)
    private val lensCells = mutableListOf<LensCellViews>()
    private var lastBuiltLutFilterKey = ""
    private data class LutChipViews(val item: LutItem, val chip: LinearLayout, val dot: View, val label: TextView)
    private val lutChips = mutableListOf<LutChipViews>()
    private var lastBuiltBrandKey = ""
    private val brandTabViews = mutableListOf<Pair<String, TextView>>()
    private var activeCaptureStartMs = 0L
    private var activeCaptureCancellable = false
    private val hideLensVeilRunnable = Runnable { fadeOutLensVeil() }
    private val drawerInterp = DecelerateInterpolator(1.6f)

    @Volatile private var engineInitialized = false
    @Volatile private var isResumed = false
    @Volatile private var triedExpHdrThisLaunch = false
    @Volatile private var f16SelfTestAutoReverted = false
    @Volatile private var lastFps = 0f
    @Volatile private var pendingColdBootManualIso = false
    @Volatile private var pendingColdBootManualShutter = false
    private val prevCrashHarvestLatch = java.util.concurrent.CountDownLatch(1)
    private var lastAppliedDisplayFps = -1

    private var lastRenderedExpText = ""
    private var lastRenderedExpColor = 0
    private var lastRenderedExpManual = false
    private var lastAutoExpProduct = 0.0
    private var lastNonNeutralLutName = ""

    private fun scheduleIdleBaseline(resetKey: Boolean = false) {
        if (::diagHud.isInitialized) diagHud.scheduleIdleBaseline(resetKey)
    }

    private fun refreshProfilerOverlayAsync() {
        if (::diagHud.isInitialized) diagHud.refreshProfilerOverlayAsync()
    }

    private fun renderProfilerWaterfall(trace: JSONObject) {
        if (::diagHud.isInitialized && ::profilerWaterfallBar.isInitialized) diagHud.renderProfilerWaterfall(trace)
    }

    private fun refreshHud() {
        if (::diagHud.isInitialized && ::hudText.isInitialized) diagHud.refreshHud()
    }

    private val hideToastRunnable = Runnable {
        toastPill.animate().alpha(0f).setDuration(240).withEndAction {
            toastPill.visibility = View.GONE
        }.start()
    }

    companion object {
        private const val REQ_CAM = 101
        private const val REQ_OPEN_CUBE = 102
        private const val REQ_OPEN_CAL = 103
        private const val REQ_CLEAN_PROFILE_DIR = 104
        private const val REQ_IMPORT_LUT_FOLDER = 105
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        BootCrashGuard.installUncaughtHandler(applicationContext)
        super.onCreate(savedInstanceState)
        prefsStore = CameraPrefsStore(getSharedPreferences(CameraPrefsStore.PREFS_NAME, MODE_PRIVATE))
        val loaded = prefsStore.load()
        prefs = loaded.state.copy(
            manualShutterIdx = loaded.state.manualShutterIdx.coerceIn(0, CameraTheme.SHUTTER_STOPS_NS.lastIndex),
            manualIsoIdx = loaded.state.manualIsoIdx.coerceIn(0, CameraTheme.ISO_STOPS.lastIndex)
        )
        expHdrAutoReverted = loaded.expHdrAutoReverted
        runDiag {
            val report = try {
                BootCrashGuard.harvestPreviousCrash(applicationContext)
            } catch (_: Throwable) {
                null
            } finally {
                BootCrashGuard.markBootStart(applicationContext, appVersionName)
                prevCrashHarvestLatch.countDown()
            }
            if (!report.isNullOrBlank()) {
                runOnUiThread {
                    if (!isDestroyed && !isFinishing) {
                        BootCrashGuard.showCrashReportDialog(this, report)
                    }
                }
            }
        }

        profiler = HardwareProfiler(this)
        profiler.setMode(prefs.profilerMode)

        if (Build.VERSION.SDK_INT >= 28) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        if (Build.VERSION.SDK_INT >= 29) {
            window.isNavigationBarContrastEnforced = false
        }
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
            window.decorView.post {
                UiDispatch.safeCall("RawstockMain", "sysBars") {
                    window.insetsController?.setSystemBarsAppearance(
                        0,
                        WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                            WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
                    )
                }
            }
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= 26) {
            if (prefs.expHdrPreview && checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                triedExpHdrThisLaunch = true
                prefsStore.setExpHdrTrying(true, commit = true)
                window.colorMode = ActivityInfo.COLOR_MODE_HDR
            } else {
                window.colorMode = ActivityInfo.COLOR_MODE_WIDE_COLOR_GAMUT
            }
        }

        initPipelines()
        initOrientationListener()
        buildLayout()
        attachSurfaceCallbacks()
        startColdBootTasks()
    }

    private fun initPipelines() {
        glPreview = GlZeroCopyPreview(
            this,
            onFpsUpdate = { fps ->
                lastFps = fps
                if (prefs.showHud) {
                    runOnUiThread { if (prefs.showHud) refreshHud() }
                }
            },
            onStablePreviewReady = {
                if (triedExpHdrThisLaunch) {
                    triedExpHdrThisLaunch = false
                    prefsStore.setExpHdrTrying(false)
                }
            }
        )
        glPreview.setZebraThreshold(if (prefs.zebraOn) 0.96f else 0f)
        glPreview.setProfileEnabled(prefs.profilerMode != HardwareProfiler.MODE_OFF)

        diagHud = DiagnosticsHudController(
            context = this,
            uiHandler = uiHandler,
            runIo = ::runIo,
            isAlive = { !isDestroyed && !isFinishing },
            isResumed = { isResumed },
            isSettingsOpen = { settingsOpen },
            isCaptureBusy = { shotUi.state.phase == ShotPhase.CAPTURING || shotUi.state.pendingSaves > 0 },
            profilerProvider = { profiler },
            camProvider = { cam },
            glPreviewProvider = { glPreview },
            prefsProvider = { prefs },
            activeLensProvider = { activeLens },
            lastFpsProvider = { lastFps },
            isManualExpActive = ::isManualExpActive,
            awbLabelProvider = ::awbLabel,
            isMonoProActiveProvider = ::isMonoProActiveNow,
            monoDenoiseHudTagProvider = ::monoDenoiseHudTag,
            hudTextProvider = { hudText },
            overlayContainerProvider = { profilerOverlay },
            overlayTextProvider = { profilerOverlayText },
            waterfallBarProvider = { profilerWaterfallBar },
            onFastTrim = ::runIdleFastTrim,
            onDeepTrim = ::runIdleDeepTrim
        )

        cam = Camera2Controller(
            this,
            lutFilmFxProvider = { name -> lutCatalog.filmFxOf(name) },
            onStatus = { msg ->
                runOnUiThread {
                    diagHud.lastTimingText = msg
                    if (msg.contains("失败") || msg.contains("异常") || msg.contains("断开")) {
                        showCameraStateOverlay("相机暂时不可用", msg, "重新连接") {
                            hideCameraStateOverlay()
                            if (activeLens != null) cam.reopenCurrentLens() else ensurePermissionAndFastOpen()
                        }
                    }
                    refreshHud()
                }
            },
            onLensOpened = { lens ->
                val pGen = cam.bumpPrewarmGen()
                runIo {
                    if (isResumed && activeLens?.logicalId == lens.logicalId) {
                        UiDispatch.safeCall("RawstockMain", "prewarmRaw") {
                            cam.prewarmRawPoolForLens(lens, 1, pGen) {
                                isResumed && activeLens?.logicalId == lens.logicalId
                            }
                        }
                    }
                }
                glPreview.setStreamConfig(
                    lens.previewSize.width,
                    lens.previewSize.height,
                    lens.sensorOrientation,
                    lens.facing == CameraCharacteristics.LENS_FACING_FRONT
                )
                runOnUiThread {
                    hideCameraStateOverlay()
                    fadeOutLensVeil()
                    activeLens = lens
                    if (lens.facing == CameraCharacteristics.LENS_FACING_BACK) lastBackLens = lens
                    syncEvRange(lens)
                    exposureDrawer.updateState(
                        lens, cam.getLastExposureNs(), cam.getLastIso(),
                        deferApply = pendingColdBootManualIso || pendingColdBootManualShutter
                    )
                    applyZoomToPipelines(lens)
                    overlayView.imageAspect = if (lens.sensorOrientation == 90 || lens.sensorOrientation == 270) {
                        lens.previewSize.height.toFloat() / lens.previewSize.width.coerceAtLeast(1).toFloat()
                    } else {
                        lens.previewSize.width.toFloat() / lens.previewSize.height.coerceAtLeast(1).toFloat()
                    }
                    rebuildLensButtons()
                    rebuildModeTabs()
                    syncHdrControls()
                    refreshHud()
                    if (::diagHud.isInitialized) diagHud.scheduleIdleBaseline(resetKey = false)
                }
            },
            onBeforeCreateSession = { lens ->
                cam.setDisplaySupportsP3(glPreview.isDisplayP3())
                glPreview.invalidateRenderedFrame()
                glPreview.setDigitalZoom(1.0f)
                glPreview.setStreamConfig(
                    lens.previewSize.width,
                    lens.previewSize.height,
                    lens.sensorOrientation,
                    lens.facing == CameraCharacteristics.LENS_FACING_FRONT,
                    awaitMs = 60L,
                    invalidateFrame = true
                )
            },
            onPreviewColorSpaceChanged = { isP3 -> glPreview.setCameraInputIsP3(isP3) },
            onExposureTelemetry = { expNs, iso ->
                runOnUiThread {
                    if (::exposureDrawer.isInitialized) exposureDrawer.updateLiveExposure(expNs, iso)
                    if (pendingColdBootManualIso && prefs.manualExposureEnabled && prefs.manualShutterIdx == 0 && prefs.manualIsoIdx > 0) {
                        pendingColdBootManualIso = false
                        val tgtIso = CameraTheme.ISO_STOPS.getOrElse(prefs.manualIsoIdx) { iso }
                        cam.setManualExposure(true, expNs, tgtIso)
                    } else if (pendingColdBootManualShutter && prefs.manualExposureEnabled && prefs.manualShutterIdx > 0 && prefs.manualIsoIdx == 0) {
                        pendingColdBootManualShutter = false
                        val tgtSh = CameraTheme.SHUTTER_STOPS_NS.getOrElse(prefs.manualShutterIdx) { expNs }
                        cam.setManualExposure(true, tgtSh, iso)
                    }
                    if (!isManualExpActive() && expNs > 0L && iso > 0) {
                        lastAutoExpProduct = expNs.toDouble() * iso.toDouble()
                    }
                    if (isManualExpActive()) {
                        renderManualExpPill(expNs, iso)
                    } else if (prefs.paeMode == PaeProfile.HAL_AUTO && !prefs.autoEttrEnabled) {
                        val txt = "${ProgramAeSolver.formatShutterShort(expNs)} · ISO $iso"
                        applyExpPillStyle(txt, CameraTheme.INK, manualHighlight = false)
                    }
                    evaluateSceneDrAdvisor()
                    updateMeteringPill()
                }
            },
            onAeAfLockChanged = { locked ->
                runOnUiThread {
                    aeAfLocked = locked
                    aeLockPill.visibility = if (locked) View.VISIBLE else View.GONE
                    syncTelemetryRow2Visibility()
                    if (!locked) overlayView.clearFocusLock()
                }
            },
            onHwHdrStatus = { msg -> runOnUiThread { diagHud.lastTimingText = msg; showToast(msg); refreshHud() } },
            onPaeTelemetry = { sol ->
                runOnUiThread {
                    if (sol != null && !sol.bypassed && !isManualExpActive()) {
                        val sStr = ProgramAeSolver.formatShutterShort(sol.shutterNs)
                        val warn = if (sol.lowLightExtended) "·防抖" else ""
                        val ettrTag = when {
                            sol.ettrActive && abs(sol.ettrShiftEv) >= 0.05f ->
                                String.format(Locale.US, " R%+.1f", sol.ettrShiftEv)
                            sol.ettrActive -> " ETTR"
                            else -> ""
                        }
                        val txt = "$sStr · I${sol.iso} · ${sol.stability.shortLabel}$warn$ettrTag"
                        val col = if (sol.lowLightExtended) CameraTheme.ACCENT else CameraTheme.INK
                        applyExpPillStyle(txt, col, manualHighlight = false)
                        if (prefs.showHud) {
                            val halS = ProgramAeSolver.formatShutterShort(sol.halExposureNs)
                            val ettrHud = if (sol.ettrActive) {
                                String.format(
                                    Locale.US, " R%+.2fEV(c%.1f%%%s)",
                                    sol.ettrShiftEv, sol.ettrClipPct, if (sol.ettrSpecularBypass) "·高光忽略" else ""
                                )
                            } else ""
                            diagHud.lastPaeHudText = String.format(
                                Locale.US, "PAE %s/%d (HAL %s/%d %+.1fEV) %.0fmm %s %.2fr/s%s",
                                sStr, sol.iso, halS, sol.halIso, sol.evSavedStops,
                                sol.equivFocal35mm, if (sol.oisActive) "OIS" else "NO-OIS",
                                sol.gyroRadS.coerceAtLeast(0f), ettrHud
                            )
                            refreshHud()
                        }
                    }
                    evaluateSceneDrAdvisor()
                    updateMeteringPill()
                }
            },
            onVlabStatus = { msg ->
                runOnUiThread { diagHud.lastTimingText = msg; showToast(msg); settingsSheet.sync(); refreshHud() }
            },
            onResidualZoomChanged = { resZ ->
                runOnUiThread {
                    glPreview.setDigitalZoom(resZ)
                    updateZoomBadge(cam.computeZoomSplit(activeLens, digitalZoom).first)
                    updateModeCaption()
                }
            },
            onShotProfiled = { trace ->
                runOnUiThread {
                    if (prefs.profilerMode == HardwareProfiler.MODE_OVERLAY) {
                        renderProfilerWaterfall(trace)
                        refreshProfilerOverlayAsync()
                    }
                }
            },
            onEttrCadenceChanged = { lvl -> glPreview.setEttrCadenceLevel(lvl) },
            onEffectiveFpsChanged = { effFps ->
                if (isResumed && !isFinishing && !isDestroyed && (effFps <= 30 || prefs.prefer60Fps)) {
                    if (::overlayView.isInitialized) overlayView.previewEffectiveFps = effFps
                    syncDisplayFrameRate(effFps)
                    refreshHud()
                    if (settingsOpen) settingsSheet.sync()
                }
            },
            onPreviewAdjustChanged = { r, g, b, ev -> glPreview.setPreviewAdjust(r, g, b, ev) },
            onSubjectBoxesChanged = { boxes ->
                if (isResumed && !isDestroyed && !isFinishing && ::overlayView.isInitialized) {
                    overlayView.setSubjectBoxes(boxes)
                }
            },
            onTapAfResult = { focused ->
                if (isResumed && !isDestroyed && !isFinishing && ::overlayView.isInitialized) {
                    overlayView.notifyTapAfResult(focused)
                }
            }
        )
        cam.setProfiler(profiler)
        cam.setGyroSeedEnabled(prefs.enableGyroSeed)
        cam.setMeterRgbaCopier(glPreview::copyLatestMeterRgba)
        cam.setOnDemandMeterGrabber(glPreview::grabMeterRgbaOnDemand)
        cam.setOnSubjectTemplateChanged { runOnUiThread { syncEttrMeterState() } }
        cam.setVulkanYieldHooks({ quietMs -> glPreview.beginVulkanComputeYield(quietMs) }, glPreview::endVulkanComputeYield)
        cam.setEttrInvalidator(glPreview::invalidateEttrCache)
        cam.setVfRingHooks(glPreview::enqueueCaptureVfSnapshot, glPreview::selectBestVfToneSnapshot)
        cam.setPrefer60Fps(prefs.prefer60Fps)
        cam.setHwHdrPolicy(prefs.hwHdrPolicy)
        cam.setHdrBurstPref(prefs.hdrBurstPref)
        cam.setPaeMode(prefs.paeMode)
        cam.setAwbModeHint(prefs.awbMode)
        cam.setAutoEttrEnabled(prefs.autoEttrEnabled)
        cam.setAntiBandingPref(AntiBandingPref.fromCode(prefs.antiBandingPref))
        cam.setAfFocusPriority(prefs.afFocusPriority)
        cam.setMeteringMode(MeteringMode.fromCode(prefs.meteringMode))
        cam.setSpotLinkAf(prefs.spotLinkAf)
        cam.setSubjectFocusMode(SubjectFocusMode.fromCode(prefs.subjectFocusMode))
        syncEttrMeterState()
        cam.setCaptureModeHint(prefs.captureMode)
        cam.setIszPolicy(prefs.iszPolicy)
        cam.setRemosaicPolicy(prefs.remosaicPolicy)
        cam.setIdealRawPolicy(prefs.idealRawPolicy)
        cam.setPreferCompactRaw10(prefs.preferCompactRaw10)
        if (prefs.manualExposureEnabled && isManualExpActive()) {
            when {
                prefs.manualShutterIdx > 0 && prefs.manualIsoIdx > 0 -> {
                    val sh = CameraTheme.SHUTTER_STOPS_NS.getOrElse(prefs.manualShutterIdx) { cam.getLastExposureNs() }
                    val iso = CameraTheme.ISO_STOPS.getOrElse(prefs.manualIsoIdx) { cam.getLastIso() }
                    cam.setManualExposure(true, sh, iso)
                }
                prefs.manualShutterIdx > 0 -> {
                    // Defer manual-S + ISO-AUTO until first valid AE ISO reading (avoids locking ISO 100 at cold boot).
                    pendingColdBootManualShutter = true
                }
                else -> {
                    // Defer S-AUTO + manual-ISO until first valid AE exposure reading (avoids freezing 8.33ms at cold boot).
                    pendingColdBootManualIso = true
                }
            }
        }
        if (prefs.manualWbKelvin > 0) cam.setManualWbKelvin(prefs.manualWbKelvin)
    }

    private fun initOrientationListener() {
        orientCtrl = OrientationLevelController(
            context = this,
            uiHandler = uiHandler,
            isLevelEnabled = { prefs.levelOn },
            isSettingsOpen = { settingsOpen },
            onTiltChanged = { tilt, flat ->
                if (!isDestroyed && !isFinishing && ::overlayView.isInitialized) {
                    overlayView.updateTiltDegrees(tilt, flat, suppressHaptic = settingsOpen)
                }
            },
            onSnappedOrientationChanged = { snapped ->
                currentUiDeg = snapped
                cam.setDeviceRotationDeg(snapped)
                val rot = uiRotationDeg(snapped)
                uiHandler.post {
                    if (isDestroyed || isFinishing) return@post
                    if (::overlayView.isInitialized) overlayView.uiRotationDeg = rot
                    if (::thumbFrame.isInitialized) thumbFrame.animate().rotation(rot).setDuration(180).start()
                    shutterInner.animate().rotation(rot).setDuration(180).start()
                    if (::flipBtnWrap.isInitialized) flipBtnWrap.animate().rotation(rot).setDuration(180).start()
                    for (c in lensCells) {
                        c.cell.animate().rotation(rot).setDuration(180).start()
                    }
                }
            }
        )
    }

    private fun startAccelOrient() { if (::orientCtrl.isInitialized) orientCtrl.start() }
    private fun rebindAccelBatchRate(highRate: Boolean) { if (::orientCtrl.isInitialized) orientCtrl.rebindBatchRate(highRate) }
    private fun stopAccelOrient() { if (::orientCtrl.isInitialized) orientCtrl.stop() }

    private fun applyLowFrameRateHint(v: View) {
        if (Build.VERSION.SDK_INT >= 35) {
            try { v.requestedFrameRate = 30f } catch (_: Throwable) {}
        }
    }

    private fun uiRotationDeg(snapped: Int): Float =
        when (snapped) { 90 -> -90f; 270 -> 90f; else -> snapped.toFloat() }

    private fun buildLayout() {
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        surfaceView = SurfaceView(this)
        root.addView(surfaceView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))
        lensVeilView = View(this).apply {
            setBackgroundColor(Color.BLACK)
            alpha = 0f
            visibility = View.GONE
            isClickable = false
            isFocusable = false
        }
        root.addView(lensVeilView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))

        overlayView = ViewfinderOverlayView(
            this,
            onTapNormalized = { normX, normY ->
                if (settingsOpen) { toggleSettingsPanel(false); return@ViewfinderOverlayView false }
                val closedDrawer = exposureDrawer.collapseAll() || filmExpanded || meteringExpanded
                if (filmExpanded) setFilmExpanded(false)
                if (meteringExpanded) setMeteringExpanded(false)
                if (closedDrawer) return@ViewfinderOverlayView false
                if (aeAfLocked) {
                    cam.unlockAeAf()
                    overlayView.clearFocusLock()
                    showToast("已解锁 AE/AF")
                    return@ViewfinderOverlayView false
                }
                cam.focusAt(normX, normY, lockAeAf = false, digitalZoom = digitalZoom)
                overlayView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                true
            },
            onLongPressNormalized = { normX, normY ->
                if (settingsOpen) toggleSettingsPanel(false)
                cam.focusAt(normX, normY, lockAeAf = true, digitalZoom = digitalZoom)
                showToast("AE/AF 已锁定（轻点解锁）")
            },
            onPinchScale = { sf -> handleContinuousPinch(sf) },
            onEvDragStep = { d -> exposureDrawer.adjustEvByDelta(d) },
            onEvDragEnd = { savePrefs() },
            evBadgeProvider = { exposureDrawer.currentEvBadgeText() },
            evFractionProvider = { exposureDrawer.currentEvFraction() },
            evZeroFractionProvider = { exposureDrawer.zeroEvFraction() },
            onManualVerticalDragHint = {
                showToast("M 档手动曝光中（请点左上参数或 M 键调整）", 1800L)
            },
            onDoubleTap = {
                overlayView.clearFocusRing()
                if (aeAfLocked) {
                    cam.unlockAeAf()
                    overlayView.clearFocusLock()
                    showToast("已解锁 AE/AF")
                } else if (digitalZoom > 1.02f) {
                    digitalZoom = 1.0f
                    applyZoomToPipelines()
                    updateLensSelectionInPlace()
                    overlayView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    showToast("已恢复 ${activeLens?.label ?: "1×"}")
                } else {
                    cam.unlockAeAf()
                    overlayView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    showToast("已重置自动对焦")
                }
            }
        ).apply {
            showGrid = prefs.gridOn
            showLevel = prefs.levelOn
            meteringMode = MeteringMode.fromCode(prefs.meteringMode)
            spotLinkAf = prefs.spotLinkAf
            applyLowFrameRateHint(this)
        }
        root.addView(overlayView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))

        buildCameraStateOverlay(root)
        buildTopStack(root)
        buildBottomDeck(root)
        buildFloatingTopOverlay(root)
        buildFloatingModeCaption(root)
        buildFloatingBottomDrawer(root)

        toastPill = TextView(this).apply {
            visibility = View.GONE
            alpha = 0f
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.END
            elevation = dpF(20f)
            setTextColor(CameraTheme.INK_BRIGHT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            setPadding(dp(14), dp(8), dp(14), dp(8))
            background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.TOAST_BG, 18f, CameraTheme.RIM, 0.75f)
        }
        root.addView(toastPill, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.CENTER_HORIZONTAL
        ).apply {
            topMargin = dp(104)
            leftMargin = dp(20)
            rightMargin = dp(20)
        })

        settingsSheet = SettingsSheetController(this, this) { buildSettingsUiState() }
        root.addView(settingsSheet.build(), FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))

        val updateViewport = {
            val rootH = root.height
            if (::topStack.isInitialized && ::bottomDeck.isInitialized && rootH > 0 && bottomDeck.top > topStack.bottom) {
                val deckH = (rootH - bottomDeck.top).coerceAtLeast(0)
                // Fixed-geometry SurfaceView constrained strictly to [topStack.bottom .. bottomDeck.top]!
                val svLp = surfaceView.layoutParams as? FrameLayout.LayoutParams
                if (svLp != null && (svLp.topMargin != topStack.bottom || svLp.bottomMargin != deckH)) {
                    svLp.topMargin = topStack.bottom
                    svLp.bottomMargin = deckH
                    surfaceView.requestLayout()
                }
                val veilLp = lensVeilView.layoutParams as? FrameLayout.LayoutParams
                if (veilLp != null && (veilLp.topMargin != topStack.bottom || veilLp.bottomMargin != deckH)) {
                    veilLp.topMargin = topStack.bottom
                    veilLp.bottomMargin = deckH
                    lensVeilView.requestLayout()
                }
                overlayView.setViewportInsets(topStack.bottom, bottomDeck.top)
                glPreview.setViewportInsets(0, 0)
            } else if (::topStack.isInitialized && ::bottomDeck.isInitialized) {
                overlayView.setViewportInsets(topStack.bottom, bottomDeck.top)
            }
            if (::floatingTopOverlay.isInitialized && ::topStack.isInitialized) {
                val flp = floatingTopOverlay.layoutParams as? FrameLayout.LayoutParams
                val wantTop = topStack.bottom + dp(6)
                if (flp != null && flp.topMargin != wantTop) {
                    flp.topMargin = wantTop
                    floatingTopOverlay.requestLayout()
                }
            }
            if (rootH > 0 && ::bottomDeck.isInitialized && bottomDeck.top > 0) {
                val deckH = (rootH - bottomDeck.top).coerceAtLeast(0)
                if (::floatingModeCaptionBar.isInitialized) {
                    val clp = floatingModeCaptionBar.layoutParams as? FrameLayout.LayoutParams
                    val wantCapBot = deckH + dp(8)
                    if (clp != null && clp.bottomMargin != wantCapBot) {
                        clp.bottomMargin = wantCapBot
                        floatingModeCaptionBar.requestLayout()
                    }
                }
                if (::floatingBottomDrawer.isInitialized) {
                    val flp = floatingBottomDrawer.layoutParams as? FrameLayout.LayoutParams
                    val wantBot = deckH + dp(6)
                    if (flp != null && flp.bottomMargin != wantBot) {
                        flp.bottomMargin = wantBot
                        floatingBottomDrawer.requestLayout()
                    }
                }
            }
            positionToastPill()
        }
        topStack.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateViewport() }
        bottomDeck.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateViewport() }
        floatingTopOverlay.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> positionToastPill() }
        toastPill.bringToFront()

        root.setOnApplyWindowInsetsListener { _, insets ->
            val leftInset: Int
            val rightInset: Int
            if (Build.VERSION.SDK_INT >= 30) {
                val sb = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                topInsetPx = sb.top
                botInsetPx = sb.bottom
                leftInset = sb.left
                rightInset = sb.right
            } else {
                @Suppress("DEPRECATION")
                topInsetPx = insets.systemWindowInsetTop
                @Suppress("DEPRECATION")
                botInsetPx = insets.systemWindowInsetBottom
                leftInset = 0
                rightInset = 0
            }
            topBar.setPadding(leftInset + dp(10), topInsetPx + dp(6), rightInset + dp(10), dp(6))
            bottomDeck.setPadding(leftInset + dp(12), dp(8), rightInset + dp(12), botInsetPx + dp(8))
            if (::floatingTopOverlay.isInitialized) {
                (floatingTopOverlay.layoutParams as? FrameLayout.LayoutParams)?.apply {
                    leftMargin = leftInset + dp(10)
                    rightMargin = rightInset + dp(10)
                }
            }
            if (::floatingBottomDrawer.isInitialized) {
                (floatingBottomDrawer.layoutParams as? FrameLayout.LayoutParams)?.apply {
                    leftMargin = leftInset + dp(10)
                    rightMargin = rightInset + dp(10)
                }
            }
            settingsSheet.applyInsets(topInsetPx, botInsetPx)
            updateViewport()
            insets
        }

        setContentView(root)
        rebuildLutStrip()
    }

    private fun buildCameraStateOverlay(root: FrameLayout) {
        cameraStateOverlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            visibility = View.GONE
            setBackgroundColor(Color.parseColor("#E6101114"))
            setPadding(dp(28), dp(24), dp(28), dp(24))
            isClickable = true
            isFocusable = true
            elevation = dpF(8f)
        }
        cameraStateTitle = TextView(this).apply {
            text = "需要相机权限"
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK_BRIGHT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_TITLE)
            typeface = Typeface.DEFAULT_BOLD
        }
        val subtitle = TextView(this).apply {
            tag = "subtitle"
            text = "Rawstock 需要访问相机以提供零拷贝取景与 RAW 计算摄影"
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK_MUTED)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            setPadding(0, dp(8), 0, dp(18))
        }
        cameraStateActionBtn = CameraViews.pillChip(this, "授予权限", true, "相机恢复操作", 44) {}.apply {
            setPadding(dp(22), dp(10), dp(22), dp(10))
        }
        cameraStateOverlay.addView(cameraStateTitle)
        cameraStateOverlay.addView(subtitle)
        cameraStateOverlay.addView(cameraStateActionBtn)
        root.addView(cameraStateOverlay, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))
    }

    private fun showCameraStateOverlay(title: String, message: String, btnText: String, onAction: () -> Unit) {
        if (!::cameraStateOverlay.isInitialized) return
        cameraStateTitle.text = title
        (cameraStateOverlay.findViewWithTag<TextView>("subtitle"))?.text = message
        cameraStateActionBtn.text = btnText
        cameraStateActionBtn.setOnClickListener { onAction() }
        cameraStateOverlay.visibility = View.VISIBLE
    }

    private fun hideCameraStateOverlay() {
        if (::cameraStateOverlay.isInitialized && cameraStateOverlay.visibility != View.GONE) {
            cameraStateOverlay.visibility = View.GONE
        }
    }

    private fun flashLensVeil() {
        if (!::lensVeilView.isInitialized) return
        uiHandler.removeCallbacks(hideLensVeilRunnable)
        lensVeilView.animate().cancel()
        lensVeilView.visibility = View.VISIBLE
        lensVeilView.alpha = 0.52f
        uiHandler.postDelayed(hideLensVeilRunnable, 420L)
    }

    private fun fadeOutLensVeil() {
        if (!::lensVeilView.isInitialized || lensVeilView.visibility != View.VISIBLE) return
        uiHandler.removeCallbacks(hideLensVeilRunnable)
        lensVeilView.animate().alpha(0f).setDuration(150L).withEndAction {
            lensVeilView.visibility = View.GONE
        }.start()
    }

    private fun buildFloatingModeCaption(root: FrameLayout) {
        floatingModeCaptionBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            elevation = dpF(6f)
        }
        floatingModeCaption = TextView(this).apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            gravity = Gravity.CENTER
            isClickable = false
            isFocusable = false
            setTextColor(CameraTheme.INK_SUBTLE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B8101114"), 12f, CameraTheme.RIM, 0.5f)
            setOnClickListener {
                if (prefs.captureMode == "SINGLE" && sceneDrAdvisor.isActive()) {
                    sceneDrAdvisor.reset()
                    selectCaptureMode("HDR+")
                    showToast("已切换 HDR+ 宽容度融合", 1600L)
                }
            }
            setOnLongClickListener {
                if (prefs.captureMode == "SINGLE" && sceneDrAdvisor.isActive()) {
                    sceneDrAdvisor.dismiss()
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    updateModeCaption()
                    showToast("已暂停 HDR+ 建议 30 秒", 1500L)
                    true
                } else {
                    false
                }
            }
            // Keep completely touch-transparent until SceneDrAdvisor actually activates!
            isClickable = false
            isLongClickable = false
            isFocusable = false
        }
        floatingAdvisorDismissBtn = TextView(this).apply {
            text = "✕"
            gravity = Gravity.CENTER
            visibility = View.GONE
            contentDescription = "暂不提示 HDR+"
            minWidth = dp(44)
            minHeight = dp(44)
            setTextColor(CameraTheme.INK_MUTED)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#CC1A150B"), 14f, CameraTheme.RIM, 0.75f)
            setOnClickListener {
                if (prefs.captureMode == "SINGLE" && sceneDrAdvisor.isActive()) {
                    sceneDrAdvisor.dismiss()
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    updateModeCaption()
                    showToast("已暂停 HDR+ 建议 30 秒", 1500L)
                }
            }
        }
        floatingModeCaptionBar.addView(floatingModeCaption, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        floatingModeCaptionBar.addView(floatingAdvisorDismissBtn, LinearLayout.LayoutParams(
            dp(44), dp(44)
        ).apply { leftMargin = dp(6) })
        root.addView(floatingModeCaptionBar, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply {
            leftMargin = dp(16)
            rightMargin = dp(16)
            bottomMargin = dp(188)
        })
        updateModeCaption()
    }

    private fun buildTopStack(root: FrameLayout) {
        // Minimal top chrome ONLY (~40dp pills + status inset) so 3:4 viewfinder fills 100% screen width!
        topStack = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(CameraTheme.BAR_TOP_BG)
            setPadding(dp(12), dp(8), dp(12), dp(6))
            isClickable = true
            isFocusable = true
        }
        fun compactTopPill(tv: TextView): TextView = tv.apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(4), dp(6), dp(4), dp(6))
            ellipsize = TextUtils.TruncateAt.END
        }
        hdrTopPill = compactTopPill(CameraViews.pillChip(this, hdrTopLabel(), prefs.enableUltraHdr && !isHeicOverridingHdr(), "切换 UltraHDR 输出", 38) {
            onToggleUltraHdr()
        }).apply {
            setOnLongClickListener {
                if (isMonoProActiveNow()) {
                    showToast("黑白高解析固定使用 1 通道亮度增益图，关闭高解析后可切换")
                    return@setOnLongClickListener true
                }
                if (prefs.captureMode == "ULTRA") {
                    showToast("极致模式固定使用 3 通道 RGB UltraHDR")
                    return@setOnLongClickListener true
                }
                if (isHeicOverridingHdr()) {
                    showToast("单拍 HEIC10 暂不支持 UltraHDR，切回 JPG 或多帧可用")
                    return@setOnLongClickListener true
                }
                if (prefs.captureMode == "SR2x") {
                    showToast("超清 2× 固定使用亮度增益以控耗，切回单拍/HDR+/极致可切换")
                    return@setOnLongClickListener true
                }
                prefs = if (!prefs.enableUltraHdr) prefs.copy(enableUltraHdr = true)
                else prefs.copy(hdrRgbGainMap = !prefs.hdrRgbGainMap)
                syncHdrControls()
                performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                savePrefs()
                showToast(if (prefs.hdrRgbGainMap) "HDR：RGB 彩色增益" else "HDR：亮度增益（兼容）")
                true
            }
        }
        rawTopPill = compactTopPill(CameraViews.pillChip(
            this, rawTopLabel(), prefs.saveRawDng || (prefs.useHeic10Bit && isHeicOverridingHdr()), "切换 RAW / 输出格式（长按切换 HEIC）", 38
        ) {
            prefs = prefs.copy(saveRawDng = !prefs.saveRawDng)
            updateModeCaption()
            syncHdrControls()
            savePrefs()
            showToast(
                when {
                    prefs.saveRawDng -> "同时保存无损 DNG（主图 JPG）"
                    prefs.useHeic10Bit && isHeicOverridingHdr() -> "单拍 HEIC 硬件/SDR 编码"
                    prefs.useHeic10Bit -> "当前模式/镜头自动回退 JPG"
                    else -> "仅保存 JPG（极速）"
                }
            )
        }).apply {
            setOnLongClickListener {
                onToggleHeic10Bit()
                performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                true
            }
        }
        settingsTopPill = compactTopPill(CameraViews.pillChip(this, "⚙", false, "打开相机设置", 38) {
            toggleSettingsPanel(!settingsOpen)
        })
        timerTopPill = compactTopPill(CameraViews.pillChip(this, timerTopLabel(), prefs.timerSeconds > 0, "切换倒计时自拍", 38) {
            onCycleTimer()
            timerTopPill.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        })
        subjectTopPill = compactTopPill(CameraViews.pillChip(
            this, subjectTopLabel(),
            SubjectFocusMode.fromCode(prefs.subjectFocusMode) != SubjectFocusMode.OFF,
            "切换对象对焦与测光", 38
        ) {
            onCycleSubjectFocus()
            subjectTopPill.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        })
        topBar.addView(hdrTopPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.15f))
        topBar.addView(CameraViews.hSpacer(this, 4))
        topBar.addView(rawTopPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.25f))
        topBar.addView(CameraViews.hSpacer(this, 4))
        topBar.addView(timerTopPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.85f))
        topBar.addView(CameraViews.hSpacer(this, 4))
        topBar.addView(subjectTopPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.95f))
        topBar.addView(CameraViews.hSpacer(this, 4))
        topBar.addView(settingsTopPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.70f))
        topStack.addView(topBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        root.addView(topStack, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP
        ))
    }

    private fun timerTopLabel(): String = if (prefs.timerSeconds > 0) "⏱${prefs.timerSeconds}s" else "⏱"
    private fun subjectTopLabel(): String = when (SubjectFocusMode.fromCode(prefs.subjectFocusMode)) {
        SubjectFocusMode.FACE -> "◎人脸"
        SubjectFocusMode.FACE_AND_OBJECT -> "◎追踪"
        SubjectFocusMode.OFF -> "◎"
    }

    private fun syncTopQuickPills() {
        if (::timerTopPill.isInitialized) {
            timerTopPill.text = timerTopLabel()
            CameraViews.stylePillChip(this, timerTopPill, prefs.timerSeconds > 0)
        }
        if (::subjectTopPill.isInitialized) {
            val active = SubjectFocusMode.fromCode(prefs.subjectFocusMode) != SubjectFocusMode.OFF
            subjectTopPill.text = subjectTopLabel()
            CameraViews.stylePillChip(this, subjectTopPill, active)
        }
    }

    private fun buildFloatingTopOverlay(root: FrameLayout) {
        // Fixed 2-row telemetry HUD floating OVER viewfinder (0 px stolen, 44dp touch heights!).
        floatingTopOverlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            isClickable = false
            isFocusable = false
        }

        telemetryRow1 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        expPill = TextView(this).apply {
            text = "AE · ISO --"
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            isClickable = false
            isFocusable = false
            minHeight = dp(32)
            gravity = Gravity.CENTER_VERTICAL
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.MONOSPACE
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B0101114"), 14f, CameraTheme.RIM, 0.5f)
            applyLowFrameRateHint(this)
        }
        val expTouchWrap = FrameLayout(this).apply {
            minimumHeight = dp(44)
            contentDescription = "曝光参数，点击展开手动 M 档"
            isClickable = true
            isFocusable = true
            setOnClickListener { toggleManualBar() }
            addView(expPill, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.START or Gravity.CENTER_VERTICAL
            ))
        }
        meteringPill = TextView(this).apply {
            text = "${MeteringMode.fromCode(prefs.meteringMode).glyph} ${MeteringMode.fromCode(prefs.meteringMode).shortLabel}"
            maxLines = 1
            isClickable = false
            isFocusable = false
            minHeight = dp(32)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B0101114"), 14f, CameraTheme.RIM, 0.5f)
        }
        val meterTouchWrap = FrameLayout(this).apply {
            minimumHeight = dp(44)
            contentDescription = "测光方式，轻点展开快捷测光抽屉，长按快速切换"
            isClickable = true
            isFocusable = true
            setOnClickListener { toggleMeteringDrawer() }
            setOnLongClickListener {
                if (isManualExpActive()) {
                    showToast("M 档手动曝光中（点「全自动」切回自动测光）")
                } else {
                    val next = MeteringMode.fromCode((prefs.meteringMode + 1) % MeteringMode.entries.size)
                    applyMeteringMode(next, showHint = true)
                    performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                }
                true
            }
            addView(meteringPill, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.CENTER
            ))
        }
        comparePill = TextView(this).apply {
            text = "对比"
            contentDescription = "按住对比原片"
            maxLines = 1
            visibility = View.GONE
            minHeight = dp(32)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B0101114"), 14f, CameraTheme.RIM_STRONG, 0.75f)
            setOnTouchListener(buildCompareTouchListener())
        }
        val compareTouchWrap = FrameLayout(this).apply {
            minimumHeight = dp(44)
            addView(comparePill, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.END or Gravity.CENTER_VERTICAL
            ))
        }
        telemetryRow1.addView(expTouchWrap, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        telemetryRow1.addView(CameraViews.hSpacer(this, 6))
        telemetryRow1.addView(meterTouchWrap)
        updateMeteringPill()
        telemetryRow1.addView(CameraViews.hSpacer(this, 6))
        telemetryRow1.addView(compareTouchWrap)
        floatingTopOverlay.addView(telemetryRow1, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        telemetryRow2 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            visibility = View.GONE
        }
        zoomBadgePill = TextView(this).apply {
            text = "1.0×"
            contentDescription = "当前变焦倍率，点击恢复 1 倍"
            maxLines = 1
            isClickable = true
            isFocusable = true
            visibility = View.GONE
            minHeight = dp(34)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK_ON_ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.ACCENT, 14f)
            setOnClickListener {
                if (shotUi.state.phase == ShotPhase.CAPTURING) return@setOnClickListener
                digitalZoom = 1.0f
                applyZoomToPipelines()
                updateLensSelectionInPlace()
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                showToast("已恢复 ${activeLens?.label ?: "1×"}")
            }
        }
        aeLockPill = TextView(this).apply {
            text = "AE/AF 锁定 · 点击解锁"
            contentDescription = "AE 与 AF 已锁定，点击解锁"
            maxLines = 1
            visibility = View.GONE
            minHeight = dp(34)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B814161B"), 14f, CameraTheme.ACCENT, 1f)
            setOnClickListener {
                cam.unlockAeAf()
                overlayView.clearFocusLock()
                showToast("已解锁 AE/AF")
            }
        }
        drtBadgePill = TextView(this).apply {
            text = "胶片·成片"
            contentDescription = "当前成片影调模式，点击切换"
            maxLines = 1
            isClickable = true
            isFocusable = true
            visibility = View.GONE
            minHeight = dp(34)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#B814161B"), 14f, CameraTheme.ACCENT_STROKE, 0.75f)
            setOnClickListener {
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                onCycleDrt()
            }
        }
        fun row2Lp() = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { leftMargin = dp(3); rightMargin = dp(3) }
        telemetryRow2.addView(aeLockPill, row2Lp())
        telemetryRow2.addView(zoomBadgePill, row2Lp())
        telemetryRow2.addView(drtBadgePill, row2Lp())
        updateDrtBadgePill()
        floatingTopOverlay.addView(telemetryRow2, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        hudText = TextView(this).apply {
            visibility = if (prefs.showHud) View.VISIBLE else View.GONE
            maxLines = 4
            ellipsize = TextUtils.TruncateAt.END
            isClickable = false
            isFocusable = false
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.MONOSPACE
            setLineSpacing(dpF(1f), 1.0f)
            setPadding(dp(8), dp(4), dp(8), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#8A101114"), 10f)
            text = "等待预览..."
            applyLowFrameRateHint(this)
        }
        floatingTopOverlay.addView(hudText, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })

        profilerOverlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            isClickable = false
            isFocusable = false
            setPadding(dp(8), dp(4), dp(6), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#C214161B"), 10f, CameraTheme.ACCENT_STROKE, 0.75f)
            applyLowFrameRateHint(this)
        }
        val profRowInner = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.TOP
            isClickable = false
            isFocusable = false
        }
        profilerOverlayText = TextView(this).apply {
            text = "Profiler 采集中…"
            isClickable = false
            isFocusable = false
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.MONOSPACE
            setLineSpacing(dp(1).toFloat(), 1.0f)
        }
        val profCloseBtn = TextView(this).apply {
            text = "×"
            contentDescription = "收起 Profiler 悬浮窗"
            gravity = Gravity.CENTER
            minWidth = dp(32)
            minHeight = dp(32)
            setTextColor(CameraTheme.INK_MUTED)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_SUBHEAD)
            typeface = Typeface.DEFAULT_BOLD
            setOnClickListener {
                prefs = prefs.copy(profilerMode = HardwareProfiler.MODE_COLLECT)
                applyProfilerMode()
                savePrefs()
                showToast("已收起悬浮窗（保持后台采集）")
            }
        }
        profRowInner.addView(profilerOverlayText)
        profRowInner.addView(profCloseBtn)
        profilerWaterfallBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            isClickable = false
            isFocusable = false
            setPadding(0, dp(3), 0, 0)
        }
        profilerOverlay.addView(profRowInner)
        profilerOverlay.addView(profilerWaterfallBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(6)
        ))
        floatingTopOverlay.addView(profilerOverlay, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })

        root.addView(floatingTopOverlay, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP
        ).apply {
            topMargin = dp(92)
            leftMargin = dp(10)
            rightMargin = dp(10)
        })
    }

    private fun buildBottomDeck(root: FrameLayout) {
        // Sleek compact dock (~184dp + navInset) so 3:4 viewfinder fills 100% screen width with zero side pillars!
        bottomDeck = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setBackgroundColor(CameraTheme.DECK_BOT_BG)
            setPadding(dp(12), dp(8), dp(12), dp(10))
            isClickable = true
            isFocusable = true
        }

        exposureDrawer = ExposureDrawerController(
            ctx = this,
            prefsProvider = { prefs },
            onPatchPrefs = { patch ->
                prefs = prefs.copy(
                    evComp = patch.evComp ?: prefs.evComp,
                    manualExposureEnabled = patch.manualExposureEnabled ?: prefs.manualExposureEnabled,
                    manualShutterIdx = patch.manualShutterIdx ?: prefs.manualShutterIdx,
                    manualIsoIdx = patch.manualIsoIdx ?: prefs.manualIsoIdx,
                    manualWbKelvin = patch.manualWbKelvin ?: prefs.manualWbKelvin
                )
            },
            onPersistDebounced = { savePrefs() },
            onApplyExposure = { en, sh, iso ->
                pendingColdBootManualIso = false
                pendingColdBootManualShutter = false
                cam.setManualExposure(en, sh, iso)
                syncEttrMeterState()
                updateMeteringPill()
                evaluateSceneDrAdvisor()
                if (en) renderManualExpPill(sh, iso)
                else applyExpPillStyle(
                    "${ProgramAeSolver.formatShutterShort(cam.getLastExposureNs())} · ISO ${cam.getLastIso()}",
                    CameraTheme.INK,
                    manualHighlight = false
                )
            },
            onApplyWb = { k ->
                cam.setManualWbKelvin(k)
                syncEttrMeterState()
                if (settingsOpen) settingsSheet.sync()
                refreshHud()
            },
            onApplyEv = { st -> cam.setEvOffset(st) },
            onToast = { showToast(it) },
            onExpandChanged = {
                if (exposureDrawer.evExpanded || exposureDrawer.manualExpanded) {
                    filmExpanded = false
                    if (::filmDrawer.isInitialized) filmDrawer.visibility = View.GONE
                    meteringExpanded = false
                    if (::meteringDrawer.isInitialized) meteringDrawer.visibility = View.GONE
                    updateFilmTogglePill()
                    updateMeteringPill()
                }
                syncFloatingDrawerVisibility()
                syncBackCallback()
            }
        )
        exposureDrawer.build(
            onToggleManual = { toggleManualBar() },
            onToggleEv = { exposureDrawer.toggleEv() }
        )

        // Row 1: M | scrollable focal buttons | EV
        val focalRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        lensStrip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        val lensScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            addView(lensStrip)
        }
        focalRow.addView(exposureDrawer.manualTogglePill)
        focalRow.addView(lensScroll, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            leftMargin = dp(4); rightMargin = dp(4)
        })
        focalRow.addView(exposureDrawer.evTogglePill)
        bottomDeck.addView(focalRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(4) })

        // Row 2: Mode tabs (`单拍 · HDR+ · 超清 · 极致`) in horizontal scroll + collapsible Film/LUT toggle pill
        val modeAndFilmRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        modeStrip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.START or Gravity.CENTER_VERTICAL
        }
        val modeScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            addView(modeStrip)
        }
        filmTogglePill = TextView(this).apply {
            text = "原片 ▾"
            contentDescription = "展开或收起胶片模拟滤镜抽屉（长按在原片与上次滤镜间快速切换）"
            maxLines = 1
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.END
            maxWidth = dp(128)
            minHeight = dp(34)
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(9), dp(5), dp(9), dp(5))
            setOnClickListener {
                setFilmExpanded(!filmExpanded)
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            }
            setOnLongClickListener {
                toggleQuickNeutralVsLastLut()
                true
            }
        }
        updateFilmTogglePill()
        modeAndFilmRow.addView(modeScroll, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeAndFilmRow.addView(CameraViews.hSpacer(this, 6))
        modeAndFilmRow.addView(filmTogglePill, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        bottomDeck.addView(modeAndFilmRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(4) })

        // Row 3: Compact Main Action Row (Thumbnail | Dual-Ring Shutter | Camera Flip)
        val actionRow = FrameLayout(this)
        thumbFrame = FrameLayout(this).apply {
            contentDescription = "打开最近拍摄的照片"
            isClickable = true
            isFocusable = true
            setOnClickListener { openLastPhotoInGallery() }
        }
        thumbView = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            clipToOutline = true
            background = CameraTheme.ovalBg(this@MainActivity, CameraTheme.SURFACE, CameraTheme.RIM_STRONG, 1f)
            outlineProvider = android.view.ViewOutlineProvider.BACKGROUND
        }
        thumbFrame.addView(thumbView, FrameLayout.LayoutParams(dp(44), dp(44), Gravity.CENTER))
        thumbProgressRing = ThumbProgressRingView(this)
        thumbFrame.addView(thumbProgressRing, FrameLayout.LayoutParams(dp(50), dp(50), Gravity.CENTER))
        thumbPlaceholder = TextView(this).apply {
            text = "⬚"
            gravity = Gravity.CENTER
            isClickable = false
            isFocusable = false
            setTextColor(CameraTheme.INK_SUBTLE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_SUBHEAD)
        }
        thumbFrame.addView(thumbPlaceholder, FrameLayout.LayoutParams(dp(44), dp(44), Gravity.CENTER))
        thumbHdrBadge = TextView(this).apply {
            text = "HDR"
            visibility = View.GONE
            setTextColor(CameraTheme.INK_ON_ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(4), dp(1), dp(4), dp(1))
            background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.ACCENT, 5f, CameraTheme.OBSIDIAN, 1f)
        }
        thumbFrame.addView(thumbHdrBadge, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ))
        actionRow.addView(thumbFrame, FrameLayout.LayoutParams(dp(56), dp(52), Gravity.START or Gravity.CENTER_VERTICAL).apply {
            leftMargin = dp(12)
        })

        shutterOuter = FrameLayout(this).apply {
            contentDescription = "快门拍照"
            shutterRing = ShutterRingView(this@MainActivity)
            addView(shutterRing, FrameLayout.LayoutParams(dp(70), dp(70), Gravity.CENTER))
            shutterInner = TextView(this@MainActivity).apply {
                gravity = Gravity.CENTER
                setTextColor(CameraTheme.OBSIDIAN)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
                typeface = Typeface.DEFAULT_BOLD
                background = CameraTheme.ovalBg(this@MainActivity, CameraTheme.INK_BRIGHT)
            }
            addView(shutterInner, FrameLayout.LayoutParams(dp(56), dp(56), Gravity.CENTER))
            updateShutterLabel()
            setOnClickListener { triggerCapture() }
            setOnTouchListener { v, ev ->
                when (ev.action) {
                    MotionEvent.ACTION_DOWN -> v.animate().scaleX(0.92f).scaleY(0.92f).setDuration(80).start()
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> v.animate().scaleX(1f).scaleY(1f).setDuration(120).start()
                }
                false
            }
        }
        actionRow.addView(shutterOuter, FrameLayout.LayoutParams(dp(70), dp(70), Gravity.CENTER))

        flipBtn = TextView(this).apply {
            text = "⇄"
            gravity = Gravity.CENTER
            isClickable = false
            isFocusable = false
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f)
            background = CameraTheme.ovalBg(this@MainActivity, CameraTheme.SURFACE_ALT, CameraTheme.RIM_STRONG, 1f)
        }
        flipBtnWrap = FrameLayout(this).apply {
            contentDescription = "切换前后摄像头"
            isClickable = true
            isFocusable = true
            addView(flipBtn, FrameLayout.LayoutParams(dp(44), dp(44), Gravity.CENTER))
            setOnClickListener { flipCamera() }
        }
        actionRow.addView(flipBtnWrap, FrameLayout.LayoutParams(dp(52), dp(52), Gravity.END or Gravity.CENTER_VERTICAL).apply {
            rightMargin = dp(12)
        })

        bottomDeck.addView(actionRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(72)
        ))
        rebuildModeTabs()
        root.addView(bottomDeck, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM
        ))
    }

    private fun buildFloatingBottomDrawer(root: FrameLayout) {
        // Frosted floating drawer for EV, M, and Film LUT strips — NEVER squishes the 3:4 viewfinder!
        floatingBottomDrawer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            isClickable = true
            isFocusable = true
            elevation = dpF(12f)
            setPadding(dp(10), dp(4), dp(10), dp(8))
            background = CameraTheme.roundedBg(this@MainActivity, Color.parseColor("#E014161B"), 18f, CameraTheme.RIM, 0.75f)
        }
        // Compact 32x3dp grab handle with swipe-down (>=36dp) dismissal.
        val drawerHandleZone = FrameLayout(this).apply {
            isClickable = true
            contentDescription = "向下滑动收起面板"
            addView(
                View(this@MainActivity).apply {
                    background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.RIM_STRONG, 2f)
                },
                FrameLayout.LayoutParams(dp(32), dp(3), Gravity.CENTER)
            )
            var dragY0 = 0f
            setOnTouchListener { _, ev ->
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> { dragY0 = ev.rawY; true }
                    MotionEvent.ACTION_MOVE -> {
                        val dy = (ev.rawY - dragY0).coerceAtLeast(0f)
                        floatingBottomDrawer.translationY = dy * 0.7f
                        true
                    }
                    MotionEvent.ACTION_UP -> {
                        val dy = (ev.rawY - dragY0).coerceAtLeast(0f)
                        if (dy >= dpF(36f)) {
                            if (filmExpanded) setFilmExpanded(false)
                            else if (meteringExpanded) setMeteringExpanded(false)
                            else exposureDrawer.collapseAll()
                        } else {
                            floatingBottomDrawer.animate().translationY(0f).setDuration(120L).start()
                        }
                        true
                    }
                    MotionEvent.ACTION_CANCEL -> {
                        floatingBottomDrawer.animate().translationY(0f).setDuration(120L).start()
                        true
                    }
                    else -> false
                }
            }
        }
        floatingBottomDrawer.addView(drawerHandleZone, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(16)
        ))
        floatingBottomDrawer.addView(exposureDrawer.evBarContainer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        floatingBottomDrawer.addView(exposureDrawer.manualBarContainer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        // v2.0.0: 2-row inline frosted metering drawer (replaces blocking AlertDialog on viewfinder meteringPill!)
        meteringDrawer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(4), dp(2), dp(4), dp(6))
        }
        val meterModesRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        meteringModeChips.clear()
        MeteringMode.entries.forEachIndexed { idx, mode ->
            val chip = CameraViews.pillChip(
                this,
                "${mode.glyph} ${mode.shortLabel}",
                prefs.meteringMode == mode.code,
                mode.displayLabel,
                44
            ) {
                meteringDrawer.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                applyMeteringMode(mode, showHint = true)
                syncMeteringDrawerUi()
            }.apply {
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                setPadding(dp(4), dp(6), dp(4), dp(6))
            }
            meteringModeChips.add(mode to chip)
            meterModesRow.addView(chip, CameraViews.weightedLp())
            if (idx < MeteringMode.entries.lastIndex) meterModesRow.addView(CameraViews.hSpacer(this, 4))
        }
        meteringDrawer.addView(meterModesRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(6) })
        val meterQuickRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        meterQuickEttrChip = CameraViews.pillChip(
            this, "自动 ETTR", prefs.autoEttrEnabled, "自动向右曝光快捷开关", 44
        ) {
            onToggleEttr()
            syncMeteringDrawerUi()
        }.apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
        }
        meterQuickZebraChip = CameraViews.pillChip(
            this, "过曝斑马纹", prefs.zebraOn, "过曝斑马纹快捷开关", 44
        ) {
            onToggleZebra()
            syncMeteringDrawerUi()
        }.apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
        }
        meterQuickSpotLinkChip = CameraViews.pillChip(
            this, "联动对焦点", prefs.spotLinkAf, "点测光联动对焦点开关", 44
        ) {
            onToggleSpotLinkAf()
            syncMeteringDrawerUi()
        }.apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            visibility = if (prefs.meteringMode == MeteringMode.SPOT.code) View.VISIBLE else View.GONE
        }
        meterQuickRow.addView(meterQuickEttrChip, CameraViews.weightedLp())
        meterQuickRow.addView(CameraViews.hSpacer(this, 6))
        meterQuickRow.addView(meterQuickZebraChip, CameraViews.weightedLp())
        meterQuickRow.addView(meterQuickSpotLinkChip, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            leftMargin = dp(6)
        })
        meteringDrawer.addView(meterQuickRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        floatingBottomDrawer.addView(meteringDrawer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        filmDrawer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        val filmHeaderRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        brandScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            isHorizontalFadingEdgeEnabled = true
            setFadingEdgeLength(dp(16))
            minimumHeight = dp(36)
            visibility = View.GONE
        }
        brandStrip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(2), 0, dp(2), dp(4))
        }
        brandScroll.addView(brandStrip)
        filmDrawerMonoPill = TextView(this).apply {
            contentDescription = "切换黑白高解析特化管线（长按切换黑白独立降噪）"
            maxLines = 1
            isSingleLine = true
            visibility = View.GONE
            minHeight = dp(38)
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(9), dp(4), dp(9), dp(4))
            setOnClickListener {
                onToggleMonoHighAcutance()
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            }
            setOnLongClickListener {
                if (!prefs.monoHighAcutance) {
                    onToggleMonoHighAcutance()
                } else {
                    cycleMonoDenoiseLevel()
                }
                performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                true
            }
        }
        filmDrawerFilmFxPill = TextView(this).apply {
            contentDescription = "切换胶片光学质感（光晕与颗粒）"
            maxLines = 1
            isSingleLine = true
            visibility = View.GONE
            minHeight = dp(38)
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(9), dp(4), dp(9), dp(4))
            setOnClickListener {
                onToggleFilmFx()
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            }
        }
        filmDrawerDrtPill = TextView(this).apply {
            contentDescription = "切换影调引擎（标准 / 自然 / 胶片）"
            maxLines = 1
            isSingleLine = true
            minHeight = dp(38)
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(9), dp(4), dp(9), dp(4))
            setOnClickListener {
                onCycleDrt()
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            }
        }
        filmDrawerComparePill = TextView(this).apply {
            text = "对比"
            contentDescription = "按住对比原片"
            maxLines = 1
            visibility = View.GONE
            minHeight = dp(38)
            gravity = Gravity.CENTER
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(9), dp(4), dp(9), dp(4))
            background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.SURFACE_PILL, 14f, CameraTheme.RIM_STRONG, 0.75f)
            setOnTouchListener(buildCompareTouchListener())
        }
        filmHeaderRow.addView(brandScroll, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        filmHeaderRow.addView(CameraViews.hSpacer(this, 6))
        filmHeaderRow.addView(filmDrawerMonoPill, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { rightMargin = dp(5) })
        filmHeaderRow.addView(filmDrawerFilmFxPill, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { rightMargin = dp(5) })
        filmHeaderRow.addView(filmDrawerDrtPill, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        filmHeaderRow.addView(CameraViews.hSpacer(this, 5))
        filmHeaderRow.addView(filmDrawerComparePill, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        updateFilmDrawerMonoPill()
        updateFilmDrawerFilmFxPill()
        updateFilmDrawerDrtPill()
        filmDrawer.addView(filmHeaderRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        lutScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            isHorizontalFadingEdgeEnabled = true
            setFadingEdgeLength(dp(20))
            overScrollMode = View.OVER_SCROLL_ALWAYS
        }
        lutStrip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(2), dp(2), dp(2), dp(2))
        }
        lutScroll.addView(lutStrip)
        filmDrawer.addView(lutScroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        floatingBottomDrawer.addView(filmDrawer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        root.addView(floatingBottomDrawer, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM
        ).apply {
            leftMargin = dp(10)
            rightMargin = dp(10)
            bottomMargin = dp(200)
        })
    }

    private fun attachSurfaceCallbacks() {
        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                lastAppliedDisplayFps = -1
                syncDisplayFrameRate()
            }
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                if (width <= 0 || height <= 0) return
                syncDisplayFrameRate()
                if (!surfaceAttached) {
                    surfaceAttached = true
                    glPreview.attachDisplaySurface(holder.surface, width, height) { camSurf ->
                        cam.setPreviewSurface(camSurf)
                    }
                    if (engineInitialized && !glPreview.hasLutPacket()) runEngine { lutCatalog.syncPreviewOnly(glPreview) }
                } else {
                    glPreview.resizeDisplaySurface(width, height)
                }
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                surfaceAttached = false
                lastAppliedDisplayFps = -1
                cam.setPreviewSurface(null)
                glPreview.detachDisplaySurface()
            }
        })
    }

    private fun startColdBootTasks() {
        glPreview.setAdpfEnabled(prefs.adpfEnabled)
        cam.setSystemZslEnabled(prefs.systemZslEnabled)
        ensurePermissionAndFastOpen()
        val wantPolicy = prefs.f16Policy
        val wantProf = prefs.profilerMode != HardwareProfiler.MODE_OFF
        val wantLutName = prefs.lutName
        val appVer = appVersionName
        runEngine {
            // Wait for previous-crash harvest & markBootStart BEFORE entering engine init so
            // (a) BOOT_START never overwrites INIT_ENGINE_ENTER and
            // (b) any prior tombstone is decoded, exported, and posted to UI before Vulkan compiles!
            try { prevCrashHarvestLatch.await(1500L, java.util.concurrent.TimeUnit.MILLISECONDS) } catch (_: InterruptedException) {}

            if (prefsStore.isInitEngineTrying(appVer)) {
                prefsStore.setInitEngineTrying(appVer, trying = false, commit = true)
                BootCrashGuard.recordBreadcrumb(applicationContext, "INIT_ENGINE_SKIP_SAFE_MODE", persist = true)
                engineInitialized = false
                BootCrashGuard.markBootComplete(applicationContext)
            runDiag {
                try {
                    val mRes = ProfileDirMaintainer.runMaintenance(
                        applicationContext,
                        currentVersionCode = profiler.appVersionCode,
                        keepFreshCrash = BootCrashGuard.harvestedCrashThisBoot
                    )
                    if (mRes.didUpgradeSweep) {
                        profiler.trimOldVersionTraces(maxPriorVersionTraces = 10)
                    }
                    cachedDirHealth = mRes.health
                } catch (_: Throwable) {}
            }
                runOnUiThread {
                    if (isDestroyed || isFinishing) return@runOnUiThread
                    diagHud.lastTimingText = "{\"ok\":false,\"error\":\"safe_mode_after_init_crash\"}"
                    showToast("上次引擎初始化闪退，已进入安全取景模式（请复制弹窗日志）", 5000L)
                    refreshHud()
                }
                return@runEngine
            }

            BootCrashGuard.recordBreadcrumb(applicationContext, "ENGINE_START", persist = true)
            // Always start initEngineWithCache under FORCE_F32 so migrated FORCE_F16 never compiles FP16 before TRYING guard!
            try { NativeBridge.setF16Policy(F16PolicyMode.FORCE_F32.wire, false) } catch (t: Throwable) {
                BootCrashGuard.recordNonFatal(applicationContext, "setF16Policy0", t)
            }
            try { NativeBridge.setProfilerEnabled(wantProf) } catch (t: Throwable) {
                BootCrashGuard.recordNonFatal(applicationContext, "setProfilerEnabled", t)
            }
            BootCrashGuard.recordBreadcrumb(applicationContext, "INIT_ENGINE_ENTER", persist = true)
            prefsStore.setInitEngineTrying(appVer, trying = true, commit = true)
            val initInfo = try {
                NativeBridge.initEngineWithCache(cacheDir.absolutePath)
            } catch (t: Throwable) {
                BootCrashGuard.recordNonFatal(applicationContext, "initEngineWithCache", t)
                JSONObject().put("ok", false).put("error", t.message ?: t.javaClass.simpleName).toString()
            } finally {
                prefsStore.setInitEngineTrying(appVer, trying = false, commit = true)
            }
            val initOk = try { JSONObject(initInfo).optBoolean("ok", false) } catch (_: Throwable) { false }
            val initErr = try { JSONObject(initInfo).optString("error", "") } catch (_: Throwable) { "" }
            if (!initOk && initErr.isNotBlank()) {
                BootCrashGuard.recordNonFatal(applicationContext, "initEngineErr", RuntimeException(initErr))
            }
            BootCrashGuard.recordBreadcrumb(applicationContext, "INIT_ENGINE_DONE(ok=$initOk)", persist = true)
            var probedF16: Boolean? = null
            var verifiedF16Ok: Boolean? = null
            if (initOk) {
                try {
                    val gp = JSONObject(NativeBridge.getHardwareProfileJson()).optJSONObject("gpu")
                    if (gp != null && gp.has("supportsF16")) {
                        probedF16 = gp.optBoolean("supportsF16", false)
                    }
                    BootCrashGuard.recordBreadcrumb(applicationContext, "HW_PROFILE_DONE(f16=$probedF16)", persist = true)
                    // PERF-02: Driver-fingerprinted one-time ~15ms synthetic 256x192 color+Mono FP16<=1LSB self-test (fail-closed!)
                    val driverStamp = buildDriverStamp(gp)
                    cachedDriverStamp = driverStamp
                    if (probedF16 == true && wantPolicy != F16PolicyMode.FORCE_F32.wire) {
                        val crashedPreviously = prefsStore.isF16SelfTestTrying(driverStamp)
                        val cached = if (crashedPreviously) {
                            f16SelfTestAutoReverted = true
                            prefsStore.saveCachedF16SelfTest(driverStamp, passed = false, commit = true)
                            BootCrashGuard.recordBreadcrumb(applicationContext, "F16_SELFTEST_SKIP_AFTER_CRASH", persist = true)
                            false
                        } else {
                            prefsStore.getCachedF16SelfTest(driverStamp)
                        }
                        val passed = cached ?: run {
                            BootCrashGuard.recordBreadcrumb(applicationContext, "F16_SELFTEST_ENTER", persist = true)
                            prefsStore.setF16SelfTestTrying(driverStamp, trying = true, commit = true)
                            glPreview.beginVulkanComputeYield()
                            try {
                                val stJson = try { JSONObject(NativeBridge.runF16ParitySelfTest()) } catch (t: Throwable) {
                                    BootCrashGuard.recordNonFatal(applicationContext, "runF16ParitySelfTest", t)
                                    JSONObject()
                                }
                                val stErr = stJson.optString("error", "")
                                if (stErr.isNotBlank()) {
                                    BootCrashGuard.recordNonFatal(applicationContext, "f16SelfTestErr", RuntimeException(stErr))
                                }
                                val okSt = stJson.optBoolean("passed", false) && stJson.optBoolean("f16_supported", false)
                                prefsStore.saveCachedF16SelfTest(driverStamp, okSt, commit = true)
                                BootCrashGuard.recordBreadcrumb(applicationContext, "F16_SELFTEST_DONE(ok=$okSt)", persist = true)
                                okSt
                            } finally {
                                glPreview.endVulkanComputeYield()
                                prefsStore.setF16SelfTestTrying(driverStamp, trying = false, commit = true)
                            }
                        }
                        verifiedF16Ok = passed
                        val effPolicy = if (f16SelfTestAutoReverted) F16PolicyMode.FORCE_F32.wire else wantPolicy
                        NativeBridge.setF16Policy(effPolicy, passed)
                    } else {
                        verifiedF16Ok = if (probedF16 == true) prefsStore.getCachedF16SelfTest(driverStamp) else false
                        NativeBridge.setF16Policy(wantPolicy, verifiedF16Ok == true)
                    }
                } catch (t: Throwable) {
                    BootCrashGuard.recordNonFatal(applicationContext, "coldBootF16Gate", t)
                    verifiedF16Ok = false
                }
            }
            val (_, restoredIdx, restoredName) = if (initOk) {
                BootCrashGuard.recordBreadcrumb(applicationContext, "LUT_LOAD_ENTER", persist = true)
                try {
                    lutCatalog.loadAllAndRestore(assets, filesDir, wantLutName, glPreview)
                } catch (t: Throwable) {
                    BootCrashGuard.recordNonFatal(applicationContext, "lutLoadAllAndRestore", t)
                    Triple(lutCatalog.items, 0, "Neutral")
                }
            } else {
                Triple(lutCatalog.items, activeLutIdx, wantLutName)
            }
            val seqAtFinish = lutCatalog.currentSeq()
            engineInitialized = initOk
            BootCrashGuard.markBootComplete(applicationContext)
            runDiag {
                try {
                    val mRes = ProfileDirMaintainer.runMaintenance(
                        applicationContext,
                        currentVersionCode = profiler.appVersionCode,
                        keepFreshCrash = BootCrashGuard.harvestedCrashThisBoot
                    )
                    if (mRes.didUpgradeSweep) {
                        profiler.trimOldVersionTraces(maxPriorVersionTraces = 10)
                    }
                    cachedDirHealth = mRes.health
                } catch (_: Throwable) {}
            }
            runOnUiThread {
                gpuSupportsF16 = probedF16
                f16SelfTestVerified = verifiedF16Ok
                diagHud.lastTimingText = initInfo
                if (isDestroyed || isFinishing) return@runOnUiThread
                if (f16SelfTestAutoReverted && prefs.f16Policy == F16PolicyMode.FORCE_F16.wire) {
                    prefs = prefs.copy(f16Policy = F16PolicyMode.FORCE_F32.wire)
                    savePrefs()
                }
                if (initOk && lutCatalog.currentSeq() == seqAtFinish) {
                    resetCompareState()
                    prefs = prefs.copy(lutName = restoredName)
                    if (restoredName != wantLutName) {
                        savePrefs()
                    }
                    activeLutIdx = restoredIdx
                    if (restoredIdx != 0 && !restoredName.equals("Neutral", ignoreCase = true)) {
                        lastNonNeutralLutName = restoredName
                    }
                    rebuildBrandStrip()
                    rebuildLutStrip()
                    updateFilmTogglePill()
                    updateComparePill()
                    syncHdrControls()
                    scheduleModePipelinePrewarm()
                }
                if (f16SelfTestAutoReverted) {
                    f16SelfTestAutoReverted = false
                    showToast("检测到上次 FP16 自检异常，已自动锁定 FP32 安全模式", 4000L)
                } else if (expHdrAutoReverted) {
                    expHdrAutoReverted = false
                    showToast("检测到 HDR 取景窗异常，已自动回退至安全广色域")
                }
                refreshHud()
            }
        }
        runIo {
            UiDispatch.safeCall("RawstockMain", "probeHeicCap") { HeicHwEncoder.probeCapability() }
            cam.queryLatestSavedPhotoUri()?.let { loadThumbnailAsync(it, isColdBoot = true) }
        }
    }

    override fun onResume() {
        super.onResume()
        isResumed = true
        cam.setAppResumed(true)
        startAccelOrient()
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            hideCameraStateOverlay()
            if (activeLens == null) {
                ensurePermissionAndFastOpen()
            } else if (cameraOpenedOnce) {
                cam.reopenCurrentLens()
            }
        } else if (cameraOpenedOnce) {
            showPermissionRecoveryOverlay()
        }
        if (::profiler.isInitialized && prefs.profilerMode == HardwareProfiler.MODE_OVERLAY) {
            diagHud.startOverlayLoopIfNeeded()
        }
        if (::thumbProgressRing.isInitialized && shotUi.state.developingCount > 0) {
            thumbProgressRing.setPending(shotUi.state.developingCount, shotUi.state.developingHasUltra)
        }
        scheduleIdleBaseline(resetKey = true)
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        if (::settingsSheet.isInitialized) settingsSheet.updateWidth()
        if (::surfaceView.isInitialized) {
            surfaceView.post { positionToastPill() }
        }
    }

    override fun dispatchTouchEvent(ev: MotionEvent?): Boolean {
        if (ev?.actionMasked == MotionEvent.ACTION_DOWN) {
            scheduleIdleBaseline(resetKey = false)
        }
        return super.dispatchTouchEvent(ev)
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (!hasFocus) resetCompareState()
    }

    override fun onPause() {
        super.onPause()
        isResumed = false
        cam.setAppResumed(false)
        if (::diagHud.isInitialized) {
            diagHud.stopOverlayLoop()
            diagHud.cancelIdleBaseline()
        }
        cancelPendingModePrewarm()
        resetCompareState()
        cancelCountdown()
        stopAccelOrient()
        if (::exposureDrawer.isInitialized) exposureDrawer.flushPersist()
        if (shotUi.state.phase == ShotPhase.CAPTURING) {
            shotUi.cancelActive()
            cam.cancelActiveCapture("已暂停拍摄")
            if (::glPreview.isInitialized) glPreview.setEttrPausedForCapture(false)
            setShutterBusy(false, immediate = true)
            updateModeCaptionVisibility()
        }
        cam.closeCamera()
        HeicHwEncoder.releaseWarmCodec()
        if (::overlayView.isInitialized) {
            overlayView.setSubjectBoxes(emptyList())
            overlayView.clearFocusRing()
            overlayView.setCaptureHoldPrompt(null)
        }
        if (::thumbProgressRing.isInitialized) thumbProgressRing.setPending(0)
        if (::shutterRing.isInitialized) shutterRing.setBusyState(false)
        clearDisplayFrameRate()
        val rem = shotUi.state.pendingSaves
        if (rem > 0) {
            android.widget.Toast.makeText(applicationContext, "正在后台保存 ${rem} 张照片…", android.widget.Toast.LENGTH_LONG).show()
        }
    }

    override fun onStop() {
        super.onStop()
        if (shotUi.state.pendingSaves == 0 && !autoTuneInFlight.get()) {
            runDiag {
                if (isResumed || shotUi.state.pendingSaves != 0 || autoTuneInFlight.get()) return@runDiag
                UiDispatch.safeCall("RawstockMain", "trimBufs") { cam.trimMemoryBuffers() }
                UiDispatch.safeCall("RawstockMain", "trimGpu") { NativeBridge.trimGpuMemory() }
                UiDispatch.safeCall("RawstockMain", "purgeNativeHeap") { NativeBridge.purgeNativeHeap() }
            }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= TRIM_MEMORY_UI_HIDDEN && shotUi.state.pendingSaves == 0 && !autoTuneInFlight.get()) {
            runDiag {
                if (isResumed || shotUi.state.pendingSaves != 0 || autoTuneInFlight.get()) return@runDiag
                UiDispatch.safeCall("RawstockMain", "trimBufs") { cam.trimMemoryBuffers() }
                UiDispatch.safeCall("RawstockMain", "trimGpu") { NativeBridge.trimGpuMemory() }
                UiDispatch.safeCall("RawstockMain", "purgeNativeHeap") { NativeBridge.purgeNativeHeap() }
            }
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            scheduleIdleBaseline(resetKey = false)
            if (!settingsOpen && event?.repeatCount == 0) {
                if (::shutterOuter.isInitialized) {
                    shutterOuter.animate().scaleX(0.92f).scaleY(0.92f).setDuration(70L).withEndAction {
                        shutterOuter.animate().scaleX(1f).scaleY(1f).setDuration(110L).start()
                    }.start()
                }
                triggerCapture()
            }
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    // ---- Camera / Zoom / Manual helpers ----

    private fun isManualExpActive(): Boolean = prefs.manualShutterIdx > 0 || prefs.manualIsoIdx > 0
    private fun isManualAnyActive(): Boolean = isManualExpActive() || prefs.manualWbKelvin > 0

    private fun applyExpPillStyle(txt: String, textColor: Int, manualHighlight: Boolean) {
        if (!::expPill.isInitialized) return
        if (txt != lastRenderedExpText || textColor != lastRenderedExpColor || manualHighlight != lastRenderedExpManual) {
            lastRenderedExpText = txt
            lastRenderedExpColor = textColor
            lastRenderedExpManual = manualHighlight
            expPill.text = txt
            expPill.setTextColor(textColor)
            expPill.typeface = if (manualHighlight) Typeface.MONOSPACE else Typeface.MONOSPACE
            (expPill.background as? GradientDrawable)?.apply {
                setColor(if (manualHighlight) Color.parseColor("#CC1A150B") else Color.parseColor("#B0101114"))
                setStroke(
                    dpF(if (manualHighlight) 1.0f else 0.5f).toInt().coerceAtLeast(1),
                    if (manualHighlight) CameraTheme.ACCENT else CameraTheme.RIM
                )
            }
        }
    }

    private fun renderManualExpPill(expNs: Long, iso: Int) {
        val shStr = ProgramAeSolver.formatShutterShort(expNs)
        val evDev = if (lastAutoExpProduct > 0.0 && expNs > 0L && iso > 0) {
            val ratio = (expNs.toDouble() * iso.toDouble()) / lastAutoExpProduct
            if (ratio > 0.0) ln(ratio) / ln(2.0) else 0.0
        } else 0.0
        val evTag = if (abs(evDev) >= 0.1) String.format(Locale.US, " %+.1f", evDev) else ""
        applyExpPillStyle("M $shStr · I$iso$evTag", CameraTheme.ACCENT, manualHighlight = true)
    }

    private fun clearDisplayFrameRate() {
        lastAppliedDisplayFps = -1
        if (::glPreview.isInitialized) glPreview.setTargetFps(30)
        if (Build.VERSION.SDK_INT >= 30 && ::surfaceView.isInitialized && surfaceView.holder.surface.isValid) {
            UiDispatch.safeCall("RawstockMain", "clearFrameRate") {
                if (Build.VERSION.SDK_INT >= 34) {
                    surfaceView.holder.surface.clearFrameRate()
                } else {
                    surfaceView.holder.surface.setFrameRate(0f, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT)
                }
            }
        }
    }

    private fun syncDisplayFrameRate(fpsOverride: Int? = null) {
        val fps = (fpsOverride ?: if (::cam.isInitialized) cam.getEffectiveFps() else 30).coerceIn(15, 60)
        glPreview.setTargetFps(fps)
        if (Build.VERSION.SDK_INT >= 30 && ::surfaceView.isInitialized && surfaceView.holder.surface.isValid &&
            fps != lastAppliedDisplayFps
        ) {
            UiDispatch.safeCall("RawstockMain", "setFrameRate") {
                if (Build.VERSION.SDK_INT >= 31) {
                    surfaceView.holder.surface.setFrameRate(
                        fps.toFloat(),
                        Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                        Surface.CHANGE_FRAME_RATE_ONLY_IF_SEAMLESS
                    )
                } else {
                    surfaceView.holder.surface.setFrameRate(fps.toFloat(), Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE)
                }
                lastAppliedDisplayFps = fps
            }
        }
    }

    private fun baseZoomOf(lens: LensInfo?): Float = when (lens?.label) {
        "0.6×" -> 0.6f
        "5×" -> 5.0f
        else -> 1.0f
    }

    private fun applyZoomToPipelines(lens: LensInfo? = activeLens) {
        cam.setDisplayZoom(digitalZoom)
        val (halZ, _) = cam.computeZoomSplit(lens, digitalZoom)
        updateZoomBadge(halZ)
        updateModeCaption()
    }

    private fun syncTelemetryRow2Visibility() {
        if (!::telemetryRow2.isInitialized) return
        val show = (::aeLockPill.isInitialized && aeLockPill.visibility == View.VISIBLE) ||
            (::zoomBadgePill.isInitialized && zoomBadgePill.visibility == View.VISIBLE) ||
            (::drtBadgePill.isInitialized && drtBadgePill.visibility == View.VISIBLE)
        telemetryRow2.visibility = if (show) View.VISIBLE else View.GONE
    }

    private fun updateDrtBadgePill() {
        if (!::drtBadgePill.isInitialized) return
        if (lutCatalog.isLutSceneLog(prefs.lutName)) {
            drtBadgePill.text = "物理胶片"
            drtBadgePill.visibility = View.VISIBLE
        } else if (prefs.drtMode != "Standard") {
            drtBadgePill.text = "${drtLabel(prefs.drtMode)}·成片"
            drtBadgePill.visibility = View.VISIBLE
        } else {
            drtBadgePill.visibility = View.GONE
        }
        syncTelemetryRow2Visibility()
    }

    private fun updateZoomBadge(halZoom: Float = cam.computeZoomSplit(activeLens, digitalZoom).first) {
        if (digitalZoom > 1.02f) {
            val eff = if (activeLens?.facing == CameraCharacteristics.LENS_FACING_FRONT) digitalZoom
            else baseZoomOf(activeLens) * digitalZoom
            val equivMm = Math.round((activeLens?.equivFocal35mm ?: 25f) * digitalZoom).toInt()
            val modeTag = when {
                halZoom > 1.01f -> " ISZ"
                prefs.captureMode == "SR2x" || prefs.captureMode == "ULTRA" -> " SR"
                else -> " 裁切"
            }
            val nextText = String.format(Locale.US, "%.1f× · %dmm%s", eff, equivMm, modeTag)
            if (nextText != lastZoomBadgeText) {
                lastZoomBadgeText = nextText
                zoomBadgePill.text = nextText
            }
            zoomBadgePill.visibility = View.VISIBLE
        } else {
            lastZoomBadgeText = ""
            zoomBadgePill.visibility = View.GONE
        }
        syncTelemetryRow2Visibility()
        updateLensSelectionInPlace()
    }

    private fun handleContinuousPinch(scaleFactor: Float) {
        val cur = activeLens ?: return
        if (shotUi.state.phase == ShotPhase.CAPTURING) return
        if (cur.facing == CameraCharacteristics.LENS_FACING_FRONT) {
            digitalZoom = (digitalZoom * scaleFactor).coerceIn(1.0f, 4.0f)
            applyZoomToPipelines(cur)
            return
        }
        val nextEff = (baseZoomOf(cur) * digitalZoom * scaleFactor).coerceIn(0.6f, 20.0f)
        val uw = backLenses.firstOrNull { it.label == "0.6×" }
        val main = backLenses.firstOrNull { it.label == "1×" } ?: cur
        val tele = backLenses.firstOrNull { it.label == "5×" }
        // Wider pinch hysteresis (0.85/1.05, 4.6/5.2) + 300ms cooldown prevents accidental lens ping-pong.
        val uwThreshold = if (cur.label == "0.6×") 1.05f else 0.85f
        val teleThreshold = if (cur.label == "5×") 4.60f else 5.20f
        val (targetLens, newDig) = when {
            nextEff < uwThreshold && uw != null -> uw to (nextEff / 0.6f).coerceIn(1.0f, 1.75f)
            nextEff >= teleThreshold && tele != null -> tele to (nextEff / 5.0f).coerceIn(1.0f, 4.0f)
            else -> main to (nextEff / baseZoomOf(main)).coerceIn(1.0f, 5.2f)
        }
        val nowMs = android.os.SystemClock.elapsedRealtime()
        if (targetLens.logicalId != cur.logicalId && nowMs - lastLensSwitchMs >= 300L) {
            lastLensSwitchMs = nowMs
            switchOpticalLens(targetLens, newDig)
            lastPinchIs2x = targetLens.label == "1×" && newDig in 1.75f..2.6f
        } else {
            digitalZoom = newDig
            applyZoomToPipelines(cur)
            val now2x = cur.label == "1×" && newDig in 1.75f..2.6f
            if (now2x != lastPinchIs2x) {
                lastPinchIs2x = now2x
                updateLensSelectionInPlace()
            }
        }
    }

    private fun collapseAllBottomDrawers() {
        if (filmExpanded) setFilmExpanded(false)
        if (meteringExpanded) setMeteringExpanded(false)
        if (::exposureDrawer.isInitialized) exposureDrawer.collapseAll()
    }

    private fun switchOpticalLens(target: LensInfo, newDigZoom: Float = 1.0f, announce: Boolean = false) {
        if (shotUi.state.phase == ShotPhase.CAPTURING) return
        collapseAllBottomDrawers()
        resetCompareState()
        overlayView.clearFocusLock()
        flashLensVeil()
        lastLensSwitchMs = android.os.SystemClock.elapsedRealtime()
        lastAutoExpProduct = 0.0
        sceneDrAdvisor.reset()
        activeLens = target
        if (target.facing == CameraCharacteristics.LENS_FACING_BACK) lastBackLens = target
        prefs = prefs.copy(lensLabel = target.label)
        digitalZoom = newDigZoom
        cam.setDisplayZoom(newDigZoom)
        // `glPreview.setDigitalZoom(1.0f)` runs inside `onBeforeCreateSession` so the outgoing stream never flashes.
        savePrefs()
        cam.openLens(target)
        overlayView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        rebuildLensButtons()
        updateZoomBadge(1.0f)
        updateModeCaption()
        if (::diagHud.isInitialized) diagHud.scheduleIdleBaseline(resetKey = false)
        if (announce) {
            val equiv = Math.round(target.equivFocal35mm * newDigZoom).toInt()
            showToast("${target.label} · ${equiv}mm")
        }
    }

    private fun toggleManualBar() {
        exposureDrawer.updateState(activeLens, cam.getLastExposureNs(), cam.getLastIso())
        exposureDrawer.toggleManual()
    }

    private fun syncEvRange(lens: LensInfo) {
        exposureDrawer.syncEvRange(lens)
    }

    private fun syncEttrMeterState() {
        // Zero idle PBO churn in FACE_AND_OBJECT until user actually anchors an object template!
        val wantTrackMeter = prefs.subjectFocusMode == SubjectFocusMode.FACE_AND_OBJECT.code && cam.hasActiveObjectTemplate()
        val wantAeMeter = (prefs.autoEttrEnabled || prefs.meteringMode == MeteringMode.HIGHLIGHT.code) && !isManualExpActive()
        val wantWbMeter = prefs.awbMode != "HalRaw" && prefs.manualWbKelvin == 0
        // Single-writer ETTR cadence lives on Camera2Controller (rawstock-cam2) -> onEttrCadenceChanged!
        cam.syncPreviewEttrCadence()
        glPreview.setEttrMeter(wantAeMeter || wantWbMeter || wantTrackMeter) { rgba, w, h, acqMs -> cam.onPreviewEttrRgba(rgba, w, h, acqMs) }
    }

    private fun updateMeteringPill() {
        val manualActive = isManualExpActive()
        if (::overlayView.isInitialized) overlayView.manualExposureActive = manualActive
        if (!::meteringPill.isInitialized) return
        val m = MeteringMode.fromCode(prefs.meteringMode)
        if (manualActive) {
            meteringPill.text = "测光 —"
            meteringPill.alpha = 0.45f
            meteringPill.setTextColor(CameraTheme.INK_MUTED)
            (meteringPill.background as? GradientDrawable)?.apply {
                setColor(CameraTheme.SURFACE_PILL)
                setStroke(dpF(0.5f).toInt().coerceAtLeast(1), CameraTheme.RIM)
            }
        } else {
            val trimSteps = if (m == MeteringMode.HIGHLIGHT) cam.getHighlightAeTrimSteps() else 0
            val activeHighlight = meteringExpanded || m != MeteringMode.EVALUATIVE
            meteringPill.alpha = 1.0f
            meteringPill.text = if (trimSteps < 0) "${m.glyph} ${m.shortLabel} $trimSteps" else "${m.glyph} ${m.shortLabel}"
            meteringPill.setTextColor(if (activeHighlight) CameraTheme.ACCENT else CameraTheme.INK)
            (meteringPill.background as? GradientDrawable)?.apply {
                setColor(if (activeHighlight) CameraTheme.ACCENT_SOFT else CameraTheme.SURFACE_PILL)
                setStroke(
                    dpF(if (activeHighlight) 0.9f else 0.5f).toInt().coerceAtLeast(1),
                    if (activeHighlight) CameraTheme.ACCENT else CameraTheme.RIM
                )
            }
        }
    }

    private fun toggleMeteringDrawer() {
        if (isManualExpActive()) {
            showToast("M 档手动曝光中（点「全自动」切回自动测光）")
            return
        }
        setMeteringExpanded(!meteringExpanded)
    }

    private fun setMeteringExpanded(expand: Boolean) {
        meteringExpanded = expand
        if (expand) {
            if (::exposureDrawer.isInitialized) exposureDrawer.collapseAll()
            if (filmExpanded) {
                filmExpanded = false
                if (::filmDrawer.isInitialized) filmDrawer.visibility = View.GONE
                updateFilmTogglePill()
            }
            syncMeteringDrawerUi()
        }
        if (::meteringDrawer.isInitialized) {
            meteringDrawer.visibility = if (expand) View.VISIBLE else View.GONE
        }
        updateMeteringPill()
        syncFloatingDrawerVisibility()
        syncBackCallback()
    }

    private fun syncMeteringDrawerUi() {
        for ((mode, chip) in meteringModeChips) {
            CameraViews.stylePillChip(this, chip, prefs.meteringMode == mode.code)
        }
        if (::meterQuickEttrChip.isInitialized) {
            CameraViews.stylePillChip(this, meterQuickEttrChip, prefs.autoEttrEnabled)
            meterQuickEttrChip.text = if (prefs.autoEttrEnabled) "自动 ETTR · 开" else "自动 ETTR · 关"
        }
        if (::meterQuickZebraChip.isInitialized) {
            CameraViews.stylePillChip(this, meterQuickZebraChip, prefs.zebraOn)
            meterQuickZebraChip.text = if (prefs.zebraOn) "斑马纹 · 开" else "斑马纹 · 关"
        }
        if (::meterQuickSpotLinkChip.isInitialized) {
            val isSpot = prefs.meteringMode == MeteringMode.SPOT.code
            meterQuickSpotLinkChip.visibility = if (isSpot) View.VISIBLE else View.GONE
            if (isSpot) {
                CameraViews.stylePillChip(this, meterQuickSpotLinkChip, prefs.spotLinkAf)
                meterQuickSpotLinkChip.text = if (prefs.spotLinkAf) "联动对焦 · 开" else "联动对焦 · 关"
            }
        }
    }

    private fun evaluateSceneDrAdvisor() {
        val changed = sceneDrAdvisor.evaluate(
            captureMode = prefs.captureMode,
            manualExpActive = isManualExpActive(),
            ettr = cam.getLastEttrReading(),
            highlightTrimSteps = if (prefs.meteringMode == MeteringMode.HIGHLIGHT.code) cam.getHighlightAeTrimSteps() else 0,
            tonemapCurve = cam.getLastTonemapCurve(),
            monoProActive = isMonoProActiveNow()
        )
        if (changed) updateModeCaption()
    }

    private fun applyMeteringMode(mode: MeteringMode, showHint: Boolean) {
        prefs = prefs.copy(meteringMode = mode.code)
        cam.setMeteringMode(mode)
        overlayView.meteringMode = mode
        if (showHint) overlayView.showMeteringHint(mode)
        syncEttrMeterState()
        updateMeteringPill()
        settingsSheet.sync()
        savePrefs()
        val extra = if (mode == MeteringMode.SPOT && prefs.spotLinkAf) "（联动对焦点）" else ""
        showToast("测光：${mode.glyph} ${mode.displayLabel}$extra")
        refreshHud()
    }

    private fun updateManualPillStyle() {
        exposureDrawer.updateManualPillStyle()
        updateMeteringPill()
    }

    // ---- Prefs & State Sync ----

    private fun savePrefs() {
        prefsStore.saveLast(prefs)
    }

    private fun buildSettingsUiState(): SettingsUiState = SettingsUiState(
        enableUltraHdr = prefs.enableUltraHdr,
        hdrRgbGainMap = prefs.hdrRgbGainMap,
        hdrHeadroomBadge = hdrHeadroomBadge(prefs.hdrHeadroomLevel),
        hdrHeadroomHighlight = prefs.enableUltraHdr && prefs.hdrHeadroomLevel != 1,
        hdrBurstBadge = hdrBurstBadge(prefs.hdrBurstPref),
        hdrBurstHighlight = prefs.hdrBurstPref != 0,
        expHdrPreview = prefs.expHdrPreview,
        drtLabel = drtLabel(prefs.drtMode),
        drtIsStandard = prefs.drtMode == "Standard",
        awbLabel = awbLabel(prefs.awbMode),
        awbIsHalRaw = prefs.awbMode == "HalRaw",
        awbMode = prefs.awbMode,
        manualWbActive = prefs.manualWbKelvin > 0,
        denoiseBadge = denoiseBadge(prefs.denoiseLevel),
        denoiseHighlight = prefs.denoiseLevel != 1,
        monoDenoiseBadge = denoiseBadge(prefs.monoDenoiseLevel),
        monoDenoiseLevel = prefs.monoDenoiseLevel,
        hwHdrBadge = hwHdrBadge(prefs.hwHdrPolicy),
        hwHdrHighlight = prefs.hwHdrPolicy != 2,
        paeBadge = PaeProfile.badge(prefs.paeMode),
        paeHighlight = prefs.paeMode != PaeProfile.HAL_AUTO,
        autoEttrEnabled = prefs.autoEttrEnabled,
        meteringMode = MeteringMode.fromCode(prefs.meteringMode),
        spotLinkAf = prefs.spotLinkAf,
        subjectFocusMode = SubjectFocusMode.fromCode(prefs.subjectFocusMode),
        preferHalCcm = prefs.preferHalCcm,
        monoHighAcutance = prefs.monoHighAcutance,
        enableFilmFx = prefs.enableFilmFx,
        activeLutHasFilmFx = lutCatalog.hasFilmFx(prefs.lutName),
        activeLutStrictlyAchromatic = lutCatalog.isLutStrictlyAchromatic(prefs.lutName),
        activeLutName = prefs.lutName,
        activeModeLabel = CaptureMode.fromWire(prefs.captureMode).displayLabel,
        activeLutDisplay = lutCatalog.displayNameOf(prefs.lutName),
        iszBadge = cam.getIszStatusLabel(activeLens),
        iszHighlight = prefs.iszPolicy == 0,
        remosaicBadge = cam.getRemosaicStatusLabel(activeLens),
        remosaicHighlight = prefs.remosaicPolicy == 1,
        idealRawBadge = cam.getIdealRawStatusLabel(activeLens),
        idealRawHighlight = prefs.idealRawPolicy == 1,
        compactRaw10Badge = cam.getCompactRaw10StatusLabel(activeLens),
        compactRaw10Highlight = prefs.preferCompactRaw10,
        localContrastBadge = contrastBadge(prefs.localContrastLevel),
        localContrastLevel = prefs.localContrastLevel,
        gridOn = prefs.gridOn,
        levelOn = prefs.levelOn,
        zebraOn = prefs.zebraOn,
        timerBadge = timerBadge(prefs.timerSeconds),
        timerHighlight = prefs.timerSeconds > 0,
        prefer60Fps = prefs.prefer60Fps,
        effectiveFps = if (::cam.isInitialized) cam.getEffectiveFps() else 30,
        fpsThrottleReason = if (::cam.isInitialized) cam.getFpsThrottleReason() else "",
        rememberLast = prefs.rememberLast,
        showHud = prefs.showHud,
        profilerMode = prefs.profilerMode,
        maxResBadge = maxResBadge(activeLens),
        maxResHighlight = activeLens?.maxResRawSize != null,
        userLutCount = lutCatalog.items.count { it.isUserFile },
        useF16Compute = prefs.useF16Compute,
        f16Policy = F16PolicyMode.fromWire(prefs.f16Policy),
        f16SelfTestVerified = f16SelfTestVerified,
        antiBandingPref = AntiBandingPref.fromCode(prefs.antiBandingPref),
        detectedFlickerHz = if (::cam.isInitialized) cam.getDetectedFlickerHz() else 0,
        afFocusPriority = prefs.afFocusPriority,
        useHeic10Bit = prefs.useHeic10Bit,
        heicOverridesHdr = isHeicOverridingHdr(),
        heicBadgeLabel = heicBadgeLabel(),
        heicSubtitle = heicSubtitleText(),
        gpuSupportsF16 = gpuSupportsF16,
        sr2xForcesLumaGainMap = prefs.captureMode == "SR2x",
        ultraModeActive = prefs.captureMode == "ULTRA",
        saveRawDng = prefs.saveRawDng,
        drtTagText = when {
            lutCatalog.isLutSceneLog(prefs.lutName) -> "物理胶片"
            prefs.drtMode != "Standard" -> "仅成片生效"
            activeLutIdx == 0 || prefs.lutName.equals("Neutral", ignoreCase = true) -> "所见即所得"
            else -> "实时对齐"
        },
        drtTagWysiwyg = prefs.drtMode == "Standard" || lutCatalog.isLutSceneLog(prefs.lutName),
        systemZslEnabled = prefs.systemZslEnabled,
        adpfEnabled = prefs.adpfEnabled,
        profileDirBadge = cachedDirHealth?.let { h ->
            when {
                h.unownedOrphans.isNotEmpty() -> "${h.unownedOrphans.size} 旧残留"
                h.duplicateCount + h.staleCrashCount > 0 -> "待清理"
                else -> "${h.totalFiles} 文件"
            }
        } ?: "整理 ›",
        profileDirWarn = cachedDirHealth?.let { h ->
            h.unownedOrphans.isNotEmpty() || h.duplicateCount > 0 || h.staleCrashCount > 0
        } ?: false
    )

    private fun isHeicOverridingHdr(): Boolean {
        if (!heicCapLazy.supported) return false
        val rawPx = activeLens?.let { it.rawSize.width.toLong() * it.rawSize.height.toLong() } ?: 0L
        val sizeOk = rawPx == 0L || rawPx <= 16_500_000L
        return prefs.useHeic10Bit && prefs.captureMode == "SINGLE" && !prefs.saveRawDng && sizeOk
    }

    private fun syncRawTopPill() {
        if (!::rawTopPill.isInitialized) return
        rawTopPill.text = rawTopLabel()
        CameraViews.stylePillChip(this, rawTopPill, prefs.saveRawDng || (prefs.useHeic10Bit && isHeicOverridingHdr()))
    }

    private fun syncHdrControls() {
        val isUltra = prefs.captureMode == "ULTRA"
        val overridden = isHeicOverridingHdr()
        hdrTopPill.text = hdrTopLabel()
        hdrTopPill.alpha = if (overridden) 0.50f else 1.0f
        if (isUltra) {
            hdrTopPill.setTextColor(CameraTheme.OBSIDIAN)
            hdrTopPill.typeface = Typeface.DEFAULT_BOLD
            hdrTopPill.background = CameraTheme.roundedBg(this, CameraTheme.ULTRA_GOLD, 18f, CameraTheme.ULTRA_GOLD, 0.75f)
        } else {
            CameraViews.stylePillChip(this, hdrTopPill, prefs.enableUltraHdr && !overridden)
        }
        syncRawTopPill()
        syncTopQuickPills()
        updateZoomBadge()
        updateModeCaption()
        settingsSheet.sync()
    }

    private fun applyStateToUi() {
        syncHdrControls()
        cam.setHdrBurstPref(prefs.hdrBurstPref)
        overlayView.showGrid = prefs.gridOn
        overlayView.showLevel = prefs.levelOn
        val thresh = if (prefs.zebraOn) 0.96f else 0f
        glPreview.setZebraThreshold(thresh)
        updateShutterLabel()
        cam.setHwHdrPolicy(prefs.hwHdrPolicy)
        cam.setPaeMode(prefs.paeMode)
        cam.setAwbModeHint(prefs.awbMode)
        cam.setAutoEttrEnabled(prefs.autoEttrEnabled)
        cam.setAntiBandingPref(AntiBandingPref.fromCode(prefs.antiBandingPref))
        cam.setAfFocusPriority(prefs.afFocusPriority)
        cam.setGyroSeedEnabled(prefs.enableGyroSeed)
        val meterMode = MeteringMode.fromCode(prefs.meteringMode)
        cam.setMeteringMode(meterMode)
        cam.setSpotLinkAf(prefs.spotLinkAf)
        cam.setSubjectFocusMode(SubjectFocusMode.fromCode(prefs.subjectFocusMode))
        overlayView.meteringMode = meterMode
        overlayView.spotLinkAf = prefs.spotLinkAf
        updateMeteringPill()
        syncEttrMeterState()
        cam.setIszPolicy(prefs.iszPolicy)
        cam.setRemosaicPolicy(prefs.remosaicPolicy)
        cam.setIdealRawPolicy(prefs.idealRawPolicy)
        cam.setPreferCompactRaw10(prefs.preferCompactRaw10)
        cam.setSystemZslEnabled(prefs.systemZslEnabled)
        glPreview.setAdpfEnabled(prefs.adpfEnabled)
        cam.setPrefer60Fps(prefs.prefer60Fps)
        syncDisplayFrameRate()
        hudText.visibility = if (prefs.showHud) View.VISIBLE else View.GONE
        applyProfilerMode()
        activeLens?.let { syncEvRange(it) }
        rebuildModeTabs()
        updateFilmTogglePill()
        settingsSheet.sync()
        refreshHud()
    }

    // ---- SettingsActions ----

    override fun onClose() = toggleSettingsPanel(false)

    private val heicCapLazy by lazy { HeicHwEncoder.probeCapability() }

    private fun heicBadgeLabel(): String {
        val cap = heicCapLazy
        val tier = when {
            !cap.supported -> "HEIC不可用"
            cap.isHardware && cap.supportsMain10P010 -> "HEIC10"
            cap.isHardware -> "HEIC8"
            else -> "HEIC软编"
        }
        return if (!cap.supported) tier else if (isHeicOverridingHdr()) "$tier·P3" else "$tier·回退JPG"
    }

    private fun heicSubtitleText(): String {
        val cap = heicCapLazy
        return when {
            prefs.useHeic10Bit && !isHeicOverridingHdr() -> "多帧/RAW+/>16.5MP 当前已自动回退 JPG"
            !cap.supported -> "当前设备无可用 HEVC 编码器，将自动保存 JPG"
            cap.isHardware && cap.supportsMain10P010 -> "硬件 Main10 Display P3 + EXIF 2.32（不含 UltraHDR 增益图）"
            cap.isHardware -> "硬件 8-bit Display P3 + EXIF 2.32（不含 UltraHDR 增益图）"
            else -> "软编 8-bit Display P3 + EXIF 2.32（较慢）；默认推荐 JPG"
        }
    }

    private fun rawTopLabel(): String = when {
        prefs.saveRawDng -> "RAW+JPG"
        prefs.useHeic10Bit && isHeicOverridingHdr() && heicCapLazy.supported ->
            if (heicCapLazy.isHardware && heicCapLazy.supportsMain10P010) "HEIC10" else "HEIC8"
        else -> "JPG"
    }

    override fun onToggleHeic10Bit() {
        val next = !prefs.useHeic10Bit
        prefs = prefs.copy(useHeic10Bit = next)
        if (!next) {
            runDiag { UiDispatch.safeCall("RawstockMain", "trimP010Pool") { cam.trimP010Pool() } }
        }
        syncHdrControls()
        savePrefs()
        val msg = when {
            prefs.useHeic10Bit && !isHeicOverridingHdr() -> "已开启 HEIC 偏好（Display P3 + EXIF 2.32，当前多帧/RAW+/>16.5MP 仍输出 JPG）"
            prefs.useHeic10Bit -> "已开启 ${heicBadgeLabel()}（Display P3 + EXIF 2.32，不含 UltraHDR 增益图）"
            prefs.saveRawDng -> "已切回 RAW+JPG"
            prefs.captureMode == CaptureMode.SINGLE.wireName && prefs.enableUltraHdr -> "已切回 UltraHDR JPG"
            else -> "已切回 JPG"
        }
        showToast(msg)
    }

    private fun cancelPendingModePrewarm() {
        modePrewarmRunnable?.let { uiHandler.removeCallbacks(it) }
        modePrewarmRunnable = null
    }

    private fun scheduleModePipelinePrewarm() {
        cancelPendingModePrewarm()
        if (!engineInitialized || !isResumed || shotUi.state.phase != ShotPhase.IDLE ||
            shotUi.state.pendingSaves > 0 || autoTuneInFlight.get()
        ) return
        val monoPro = isMonoProActiveNow()
        val mode = prefs.captureMode
        val sr2x = mode == "SR2x" || mode == "ULTRA"
        val ultra = mode == "ULTRA"
        if (!monoPro && !sr2x && !ultra) return
        val r = Runnable {
            modePrewarmRunnable = null
            if (!engineInitialized || !isResumed || shotUi.state.phase != ShotPhase.IDLE ||
                shotUi.state.pendingSaves > 0 || autoTuneInFlight.get()
            ) return@Runnable
            runEngine {
                if (!engineInitialized || !isResumed || shotUi.state.phase != ShotPhase.IDLE ||
                    shotUi.state.pendingSaves > 0 || autoTuneInFlight.get()
                ) return@runEngine
                UiDispatch.safeCall("RawstockMain", "prewarmModePipelines") {
                    NativeBridge.prewarmModePipelines(monoPro, sr2x, ultra)
                }
            }
        }
        modePrewarmRunnable = r
        uiHandler.postDelayed(r, 1200L)
    }

    private fun buildDriverStamp(gp: JSONObject?): String = gp?.let {
        val adapter = it.optString("adapterName").ifEmpty { it.optString("name") }
        "$adapter:${it.optString("driver")}:${it.optString("driverInfo")}:${Build.FINGERPRINT}:v10"
    } ?: "${Build.FINGERPRINT}:v10"

    private fun ensureF16SelfTestAsync(onDone: (Boolean) -> Unit) {
        if (!engineInitialized || gpuSupportsF16 != true) {
            onDone(false)
            return
        }
        f16SelfTestVerified?.let {
            onDone(it)
            return
        }
        if (!f16SelfTestInFlight.compareAndSet(false, true)) return
        runEngine {
            var passed = false
            try {
                val stamp = cachedDriverStamp ?: run {
                    val gp = try { JSONObject(NativeBridge.getHardwareProfileJson()).optJSONObject("gpu") } catch (_: Throwable) { null }
                    buildDriverStamp(gp)
                }.also { cachedDriverStamp = it }
                val crashedPreviously = prefsStore.isF16SelfTestTrying(stamp)
                val cached = if (crashedPreviously) {
                    prefsStore.saveCachedF16SelfTest(stamp, passed = false, commit = true)
                    false
                } else {
                    prefsStore.getCachedF16SelfTest(stamp)
                }
                passed = cached ?: run {
                    BootCrashGuard.recordBreadcrumb(applicationContext, "F16_SELFTEST_ONDEMAND_ENTER", persist = true)
                    prefsStore.setF16SelfTestTrying(stamp, trying = true, commit = true)
                    glPreview.beginVulkanComputeYield()
                    try {
                        val stJson = try { JSONObject(NativeBridge.runF16ParitySelfTest()) } catch (t: Throwable) {
                            BootCrashGuard.recordNonFatal(applicationContext, "runF16ParitySelfTestOnDemand", t)
                            JSONObject()
                        }
                        val okSt = stJson.optBoolean("passed", false) && stJson.optBoolean("f16_supported", false)
                        prefsStore.saveCachedF16SelfTest(stamp, okSt, commit = true)
                        BootCrashGuard.recordBreadcrumb(applicationContext, "F16_SELFTEST_ONDEMAND_DONE(ok=$okSt)", persist = true)
                        okSt
                    } finally {
                        glPreview.endVulkanComputeYield()
                        prefsStore.setF16SelfTestTrying(stamp, trying = false, commit = true)
                    }
                }
            } catch (t: Throwable) {
                BootCrashGuard.recordNonFatal(applicationContext, "ensureF16SelfTestAsync", t)
                passed = false
            } finally {
                f16SelfTestInFlight.set(false)
            }
            runOnUiThread {
                f16SelfTestVerified = passed
                if (!isDestroyed && !isFinishing) onDone(passed)
            }
        }
    }

    override fun onToggleF16Compute() {
        val nextPol = F16PolicyMode.fromWire(prefs.f16Policy).next()
        val nextBool = nextPol == F16PolicyMode.FORCE_F16 ||
            (nextPol == F16PolicyMode.AUTO && f16SelfTestVerified == true)
        prefs = prefs.copy(f16Policy = nextPol.wire, useF16Compute = nextBool)
        val verified = f16SelfTestVerified == true
        runEngine { try { NativeBridge.setF16Policy(nextPol.wire, verified) } catch (_: Throwable) {} }
        settingsSheet.sync()
        savePrefs()
        if (nextPol == F16PolicyMode.AUTO && gpuSupportsF16 == true && f16SelfTestVerified == null && engineInitialized) {
            showToast("正在执行 FP16 ≤1 LSB 精度自检…")
            ensureF16SelfTestAsync { passed ->
                val curPol = F16PolicyMode.fromWire(prefs.f16Policy)
                val curBool = curPol == F16PolicyMode.FORCE_F16 || (curPol == F16PolicyMode.AUTO && passed)
                prefs = prefs.copy(useF16Compute = curBool)
                runEngine { try { NativeBridge.setF16Policy(curPol.wire, passed) } catch (_: Throwable) {} }
                settingsSheet.sync()
                savePrefs()
                if (curPol == F16PolicyMode.AUTO) {
                    showToast(if (passed) "FP16 ≤1 LSB 自检通过，已自动启用 FP16" else "FP16 自检未达标，已安全锁定 FP32")
                }
            }
            return
        }
        val msg = when {
            gpuSupportsF16 == false -> "已记录 ${nextPol.badge}（驱动未开放 SHADER_F16，运行锁定 FP32）"
            nextPol == F16PolicyMode.AUTO -> if (verified) "FP16 自动策略：已通过 ≤1 LSB 自检，全模式启用混合 FP16" else "FP16 自动策略：未通过自检，安全锁定 FP32"
            nextPol == F16PolicyMode.FORCE_F16 -> "已强制开启混合 GPU FP16（累加器/DNG 保持 FP32，异常自动回退）"
            else -> "已强制锁定 GPU FP32 模式"
        }
        showToast(msg)
    }

    override fun onCycleAntiBanding() {
        val next = AntiBandingPref.fromCode(prefs.antiBandingPref).next()
        prefs = prefs.copy(antiBandingPref = next.code)
        cam.setAntiBandingPref(next)
        settingsSheet.sync()
        savePrefs()
        refreshHud()
        showToast("抗频闪：${next.label}")
    }

    override fun onToggleAfPriority() {
        val next = !prefs.afFocusPriority
        prefs = prefs.copy(afFocusPriority = next)
        cam.setAfFocusPriority(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "对焦优先（合焦确认 ≤600ms）" else "快门优先（即时触发）")
    }

    override fun onToggleSystemZsl() {
        val next = !prefs.systemZslEnabled
        prefs = prefs.copy(systemZslEnabled = next)
        cam.setSystemZslEnabled(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "已开启系统 ZSL 实验（仅单拍 AE_ON 生效）" else "已关闭系统 ZSL")
    }

    override fun onToggleAdpf() {
        val next = !prefs.adpfEnabled
        prefs = prefs.copy(adpfEnabled = next)
        glPreview.setAdpfEnabled(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "已开启 ADPF 帧率提示" else "已关闭 ADPF（可用于 A/B 测 perfhal 锁底功耗）")
    }

    override fun onRunAutoTune() {
        toggleSettingsPanel(false)
        if (isFinishing || isDestroyed) return
        if (!autoTuneInFlight.compareAndSet(false, true)) {
            showToast("正在体检硬件，请稍候…")
            return
        }
        val progTv = TextView(this).apply {
            text = "准备开始一键硬件体检…"
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_BODY)
            setPadding(dp(20), dp(16), dp(20), dp(16))
        }
        val dlg = try {
            CameraViews.darkDialog(this)
                .setTitle("正在体检硬件与管线")
                .setView(progTv)
                .setCancelable(false)
                .show()
        } catch (_: Throwable) {
            null
        }
        autoTuneDialog = dlg
        val recipeJson = buildDevelopRecipeJson(
            drtMode = prefs.drtMode,
            captureMode = prefs.captureMode,
            enableUltraHdr = false,
            enableSuperRes2x = false,
            digitalZoom = 1.0f,
            lutName = prefs.lutName,
            monoProActive = false
        )
        runEngine {
            try {
                val res = AutoTuneEngine.runSuite(
                    context = this,
                    cam = cam,
                    profiler = profiler,
                    engineInitialized = engineInitialized,
                    recipeJson = recipeJson,
                    onBeginVulkanYield = glPreview::beginVulkanComputeYield,
                    onEndVulkanYield = glPreview::endVulkanComputeYield,
                    engineReady = { engineInitialized }
                ) { step, total, label ->
                    runOnUiThread {
                        if (!isDestroyed && !isFinishing) progTv.text = "[$step/$total] $label"
                    }
                }
                runOnUiThread {
                    try { dlg?.dismiss() } catch (_: Throwable) {}
                    if (autoTuneDialog === dlg) autoTuneDialog = null
                    if (isDestroyed || isFinishing) return@runOnUiThread
                    AutoTuneEngine.showResultDialog(this, res) { rec ->
                        // P2-05 + v1.9.0: Never bypass strict <=1 LSB startup self-test gate AND never
                        // force-lock FORCE_F32 when parity passed (AUTO stays fail-closed via :v4 self-test).
                        val keepAuto = rec.useF16Compute || rec.f16ParityPassed
                        val needSelfTest = keepAuto && gpuSupportsF16 == true && f16SelfTestVerified == null && engineInitialized
                        val strictVerified = f16SelfTestVerified == true
                        val allowAutoF16 = keepAuto && strictVerified
                        val nextPol = if (keepAuto) F16PolicyMode.AUTO.wire else F16PolicyMode.FORCE_F32.wire
                        prefs = prefs.copy(
                            useF16Compute = allowAutoF16,
                            f16Policy = nextPol,
                            useHeic10Bit = rec.useHeic10Bit,
                            preferCompactRaw10 = !rec.keepRaw16Bit,
                            enableGyroSeed = rec.enableGyroSeed
                        )
                        runEngine { try { NativeBridge.setF16Policy(nextPol, strictVerified) } catch (_: Throwable) {} }
                        applyStateToUi()
                        savePrefs()
                        if (needSelfTest) {
                            showToast("已应用推荐配置，正在执行 FP16 ≤1 LSB 自检…")
                            ensureF16SelfTestAsync { passed ->
                                val curPol = F16PolicyMode.fromWire(prefs.f16Policy)
                                if (curPol == F16PolicyMode.AUTO) {
                                    prefs = prefs.copy(useF16Compute = passed)
                                    runEngine { try { NativeBridge.setF16Policy(curPol.wire, passed) } catch (_: Throwable) {} }
                                    settingsSheet.sync()
                                    savePrefs()
                                    showToast(if (passed) "FP16 ≤1 LSB 自检通过，已自动启用 FP16" else "FP16 自检未达标，自动策略已安全回退 FP32")
                                } else {
                                    runEngine { try { NativeBridge.setF16Policy(curPol.wire, passed) } catch (_: Throwable) {} }
                                    settingsSheet.sync()
                                }
                            }
                        } else {
                            val f16Tag = when {
                                allowAutoF16 -> "自动·FP16"
                                keepAuto -> "自动·FP32"
                                else -> "FP32"
                            }
                            showToast("已应用推荐配置（FP16=$f16Tag · HEIC10=${if (rec.useHeic10Bit) "开" else "关"} · RAW=${if (rec.keepRaw16Bit) "RAW16" else "无损RAW10"} · 陀螺仪=${if (rec.enableGyroSeed) "开" else "关"}）")
                        }
                    }
                }
            } finally {
                autoTuneInFlight.set(false)
                runOnUiThread {
                    try { dlg?.dismiss() } catch (_: Throwable) {}
                    if (autoTuneDialog === dlg) autoTuneDialog = null
                }
            }
        }
    }

    override fun onToggleUltraHdr() {
        if (prefs.captureMode == "ULTRA") {
            val msg = if (isMonoProActiveNow()) {
                "极致黑白模式固定开启单通道 UltraHDR（切回其他模式可关闭）"
            } else {
                "极致模式固定开启全彩 UltraHDR（切回其他模式可关闭）"
            }
            showToast(msg)
            return
        }
        if (isHeicOverridingHdr()) {
            showToast("单拍 HEIC10 暂不支持 UltraHDR，切回 JPG 或多帧可用")
            return
        }
        prefs = prefs.copy(enableUltraHdr = !prefs.enableUltraHdr)
        syncHdrControls()
        hdrTopPill.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        savePrefs()
        showToast(if (prefs.enableUltraHdr) "UltraHDR 已开启 · ${hdrHeadroomBadge(prefs.hdrHeadroomLevel)}" else "已切至标准 SDR 输出")
    }

    override fun onToggleHdrGainMode() {
        if (isMonoProActiveNow()) {
            showToast("黑白高解析固定使用 1 通道亮度增益图，关闭高解析后可切换")
            return
        }
        if (prefs.captureMode == "ULTRA") {
            showToast("极致模式固定使用 3 通道 RGB 彩色增益以保证最强高光色彩")
            return
        }
        if (isHeicOverridingHdr() || !prefs.enableUltraHdr) {
            showToast("开启 UltraHDR JPG 后可切换增益图模式")
            return
        }
        if (prefs.captureMode == "SR2x") {
            showToast("超清 2× 固定使用亮度增益以控耗，切回单拍/HDR+/极致可切换")
            return
        }
        prefs = prefs.copy(hdrRgbGainMap = !prefs.hdrRgbGainMap)
        syncHdrControls()
        savePrefs()
        showToast(if (prefs.hdrRgbGainMap) "HDR：RGB 彩色增益" else "HDR：亮度增益（兼容）")
    }

    override fun onCycleHdrHeadroom() {
        if (prefs.captureMode == "ULTRA") {
            showToast("极致模式固定 +3.5EV 高光余量")
            return
        }
        if (isHeicOverridingHdr() || !prefs.enableUltraHdr) {
            showToast("开启 UltraHDR JPG 后可调整高光余量")
            return
        }
        prefs = prefs.copy(hdrHeadroomLevel = (prefs.hdrHeadroomLevel + 1) % 3)
        settingsSheet.sync()
        savePrefs()
        showToast("HDR 高光余量：${hdrHeadroomBadge(prefs.hdrHeadroomLevel)}")
    }

    override fun onCycleHdrBurst() {
        val next = (prefs.hdrBurstPref + 1) % 3
        prefs = prefs.copy(hdrBurstPref = next)
        cam.setHdrBurstPref(next)
        settingsSheet.sync()
        updateModeCaption()
        savePrefs()
        showToast("HDR+ 帧数：${hdrBurstBadge(next)}")
    }

    override fun onToggleExpHdrPreview() {
        val next = !prefs.expHdrPreview
        prefs = prefs.copy(expHdrPreview = next)
        if (!next) {
            triedExpHdrThisLaunch = false
            prefsStore.setExpHdrTrying(false, commit = true)
        }
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "下次启动启用实验性 HDR 取景窗（含回退保护）" else "下次启动切回安全广色域取景窗")
    }

    override fun onCycleDrt() {
        if (lutCatalog.isLutSceneLog(prefs.lutName)) {
            showToast("物理胶片内置场景线性显影曲线，无需切换影调引擎（切回其他滤镜自动恢复）")
            return
        }
        val next = when (prefs.drtMode) { "Standard" -> "OpenDrt"; "OpenDrt" -> "AgX"; else -> "Standard" }
        prefs = prefs.copy(drtMode = next)
        updateFilmTogglePill()
        settingsSheet.sync()
        savePrefs()
        val msg = if (next == "Standard") {
            "影调引擎：标准（取景与成片一致）"
        } else {
            "影调引擎：${drtLabel(next)}（仅作用于成片，取景保持直出预览）"
        }
        showToast(msg)
        refreshHud()
    }

    override fun onCycleAwb() {
        val next = when (prefs.awbMode) {
            "HalRaw" -> "AutoSmart"; "AutoSmart" -> "MixedLocal"; "MixedLocal" -> "NeutralAccurate"; else -> "HalRaw"
        }
        prefs = prefs.copy(awbMode = next)
        cam.setAwbModeHint(next)
        syncEttrMeterState()
        settingsSheet.sync()
        savePrefs()
        showToast("白平衡：${awbLabel(next)}")
        refreshHud()
    }

    override fun onTogglePreferHalCcm() {
        val next = !prefs.preferHalCcm
        prefs = prefs.copy(preferHalCcm = next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "色彩矩阵：取景对齐（贴合 Spectra，极暖光自动护底）" else "色彩矩阵：DNG 双光源标定")
        refreshHud()
    }

    private fun cycleMonoDenoiseLevel() {
        val next = when (prefs.monoDenoiseLevel) { 0 -> 2; 2 -> 1; 1 -> 3; else -> 0 }
        prefs = prefs.copy(monoDenoiseLevel = next)
        updateFilmDrawerMonoPill()
        settingsSheet.sync()
        refreshHud()
        savePrefs()
        val colorLbl = denoiseBadge(prefs.denoiseLevel)
        showToast("黑白颗粒降噪：${denoiseBadge(next)}（行条纹自动抑制独立运行；切回彩色恢复「$colorLbl」）")
    }

    override fun onCycleDenoise() {
        if (isMonoProActiveNow()) {
            cycleMonoDenoiseLevel()
            return
        }
        val next = when (prefs.denoiseLevel) { 1 -> 2; 2 -> 3; 3 -> 0; else -> 1 }
        prefs = prefs.copy(denoiseLevel = next)
        settingsSheet.sync()
        savePrefs()
        showToast("降噪：${denoiseBadge(next)}")
    }

    override fun onCycleHwHdr() {
        val next = (prefs.hwHdrPolicy + 1) % 3
        prefs = prefs.copy(hwHdrPolicy = next)
        cam.setHwHdrPolicy(next)
        settingsSheet.sync()
        savePrefs()
        showToast("传感器硬件 HDR：${hwHdrBadge(next)}")
        refreshHud()
    }

    override fun onCyclePae() {
        val next = (prefs.paeMode + 1) % 4
        prefs = prefs.copy(paeMode = next)
        cam.setPaeMode(next)
        settingsSheet.sync()
        savePrefs()
        if (next == PaeProfile.HAL_AUTO && !prefs.autoEttrEnabled) {
            diagHud.lastPaeHudText = ""
            expPill.setTextColor(CameraTheme.INK)
        }
        showToast("程序曝光：${PaeProfile.badge(next)}")
        refreshHud()
    }

    override fun onToggleEttr() {
        val next = !prefs.autoEttrEnabled
        prefs = prefs.copy(autoEttrEnabled = next)
        cam.setAutoEttrEnabled(next)
        syncEttrMeterState()
        settingsSheet.sync()
        savePrefs()
        if (!next && prefs.paeMode == PaeProfile.HAL_AUTO) {
            diagHud.lastPaeHudText = ""
            expPill.setTextColor(CameraTheme.INK)
        }
        val note = if (next && prefs.meteringMode == MeteringMode.HIGHLIGHT.code) {
            "已开启 Auto-ETTR（当前高光重点测光优先保亮部）"
        } else if (next) {
            "已开启 Auto-ETTR（向右曝光 + 自动回拉）"
        } else {
            "已关闭 Auto-ETTR"
        }
        showToast(note)
        refreshHud()
    }

    override fun onPickMeteringMode() {
        if (isManualExpActive()) {
            showToast("M 档手动曝光中（点「全自动」切回自动测光）")
            return
        }
        val cur = MeteringMode.fromCode(prefs.meteringMode)
        val modes = MeteringMode.entries
        val labels = modes.map { "${it.glyph} ${it.displayLabel}\n${it.desc}" }.toTypedArray()
        CameraViews.darkDialog(this)
            .setTitle("选择测光方式")
            .setSingleChoiceItems(labels, modes.indexOf(cur).coerceAtLeast(0)) { dlg, which ->
                dlg.dismiss()
                val chosen = modes.getOrElse(which) { MeteringMode.EVALUATIVE }
                applyMeteringMode(chosen, showHint = true)
            }
            .setNegativeButton("取消", null)
            .show()
    }

    override fun onToggleSpotLinkAf() {
        if (prefs.meteringMode != MeteringMode.SPOT.code) {
            showToast("切至点测光模式后可切换点测联动对焦点")
            return
        }
        val next = !prefs.spotLinkAf
        prefs = prefs.copy(spotLinkAf = next)
        cam.setSpotLinkAf(next)
        overlayView.spotLinkAf = next
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "点测光已联动对焦点" else "点测光已锁定画面中央")
    }

    override fun onCycleSubjectFocus() {
        val cur = SubjectFocusMode.fromCode(prefs.subjectFocusMode)
        val next = SubjectFocusMode.fromCode((cur.code + 1) % SubjectFocusMode.entries.size)
        prefs = prefs.copy(subjectFocusMode = next.code)
        cam.setSubjectFocusMode(next)
        if (next == SubjectFocusMode.OFF && ::overlayView.isInitialized) {
            overlayView.setSubjectBoxes(emptyList())
        }
        syncEttrMeterState()
        syncTopQuickPills()
        settingsSheet.sync()
        savePrefs()
        val msg = when (next) {
            SubjectFocusMode.OFF -> "对象对焦已旁路（省电零开销）"
            SubjectFocusMode.FACE -> "对象对焦：ISP 人脸 AF/AE"
            SubjectFocusMode.FACE_AND_OBJECT -> "对象对焦：人脸优先 + 点按轻量目标跟踪"
        }
        showToast(msg)
        refreshHud()
    }

    override fun onToggleIsz() {
        val next = if (prefs.iszPolicy == 0) 1 else 0
        prefs = prefs.copy(iszPolicy = next)
        cam.setIszPolicy(next)
        applyZoomToPipelines()
        settingsSheet.sync()
        savePrefs()
        showToast(if (next == 0) "已开启实验性 ISZ（未回读确认将自动回退）" else "ISZ 已关闭（2× 精准裁切与影调对齐）")
        refreshHud()
    }

    override fun onToggleRemosaic() {
        val next = if (prefs.remosaicPolicy == 1) 0 else 1
        prefs = prefs.copy(remosaicPolicy = next)
        cam.setRemosaicPolicy(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next == 1) "已开启 SuperRemosaic 探测（注意色偏与 LOFIC）" else "已关闭 SuperRemosaic")
        refreshHud()
    }

    override fun onToggleIdealRaw() {
        val next = if (prefs.idealRawPolicy == 1) 0 else 1
        prefs = prefs.copy(idealRawPolicy = next)
        cam.setIdealRawPolicy(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next == 1) "已开启 Spectra EnableIdealRAW 探测（校验动态白/黑电平，异常自动回退）" else "已关闭 Spectra EnableIdealRAW")
        refreshHud()
    }

    override fun onToggleCompactRaw10() {
        val next = !prefs.preferCompactRaw10
        prefs = prefs.copy(preferCompactRaw10 = next)
        cam.setPreferCompactRaw10(next)
        settingsSheet.sync()
        savePrefs()
        showToast(if (next) "已开启无损 RAW10 打包（检出 >10-bit 高光时自动锁回 RAW16）" else "已切回全 16-bit RAW 容器")
        refreshHud()
    }

    override fun onResetVlabProbe() {
        toggleSettingsPanel(false)
        cam.resetVlabProbe()
        settingsSheet.sync()
        showToast("正在重新探测 ISZ / SuperRemosaic / IdealRAW…")
    }

    override fun onCycleLocalContrast() {
        prefs = prefs.copy(localContrastLevel = (prefs.localContrastLevel + 1) % 3)
        settingsSheet.sync()
        savePrefs()
        showToast("微反差：${contrastBadge(prefs.localContrastLevel)}")
    }

    override fun onToggleMonoHighAcutance() {
        val wasMono = isMonoProActiveNow()
        val next = !prefs.monoHighAcutance
        prefs = prefs.copy(monoHighAcutance = next)
        val nowMono = isMonoProActiveNow()
        updateFilmTogglePill()
        syncHdrControls()
        refreshHud()
        savePrefs()
        scheduleModePipelinePrewarm()
        val origDn = denoiseBadge(prefs.denoiseLevel)
        val monoDn = denoiseBadge(prefs.monoDenoiseLevel)
        val msg = when {
            !wasMono && nowMono -> if (prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                "黑白高解析：已开启（黑白颗粒降噪：$monoDn，可在设置或长按「高解析」手动改；切回彩色恢复「$origDn」）"
            } else {
                "黑白高解析：已开启（当前滤镜生效）"
            }
            wasMono && !nowMono -> if (prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                "黑白高解析：已关闭（已恢复彩色降噪：$origDn）"
            } else {
                "黑白高解析：已关闭"
            }
            !next -> "黑白高解析：已关闭"
            else -> "黑白高解析：已开启（切换纯黑白滤镜后生效，黑白颗粒降噪默认关闭且可手动改）"
        }
        showToast(msg)
    }

    override fun onToggleFilmFx() {
        val next = !prefs.enableFilmFx
        prefs = prefs.copy(enableFilmFx = next)
        updateFilmTogglePill()
        settingsSheet.sync()
        savePrefs()
        val msg = if (next) {
            "胶片光学质感：已开启（仅对含光晕/颗粒参数的预设如 纪实扫描 800 / 街头青橙 生效）"
        } else {
            "胶片光学质感：已关闭（纯色彩 LUT 显影）"
        }
        showToast(msg)
    }

    override fun onToggleGrid() {
        prefs = prefs.copy(gridOn = !prefs.gridOn)
        overlayView.showGrid = prefs.gridOn
        settingsSheet.sync()
        savePrefs()
    }

    override fun onToggleLevel() {
        prefs = prefs.copy(levelOn = !prefs.levelOn)
        overlayView.showLevel = prefs.levelOn
        rebindAccelBatchRate(prefs.levelOn && !settingsOpen)
        settingsSheet.sync()
        savePrefs()
    }

    override fun onToggleZebra() {
        prefs = prefs.copy(zebraOn = !prefs.zebraOn)
        val t = if (prefs.zebraOn) 0.96f else 0f
        glPreview.setZebraThreshold(t)
        settingsSheet.sync()
        savePrefs()
    }

    override fun onCycleTimer() {
        val next = when (prefs.timerSeconds) { 0 -> 3; 3 -> 10; else -> 0 }
        prefs = prefs.copy(timerSeconds = next)
        updateShutterLabel()
        syncTopQuickPills()
        settingsSheet.sync()
        savePrefs()
        showToast("倒计时：${timerBadge(next)}")
    }

    override fun onToggleFps() {
        val next = !prefs.prefer60Fps
        prefs = prefs.copy(prefer60Fps = next)
        cam.setPrefer60Fps(next)
        if (!next) syncDisplayFrameRate(30)
        settingsSheet.sync()
        savePrefs()
        val toastMsg = if (next) {
            val eff = cam.getEffectiveFps()
            val reason = cam.getFpsThrottleReason()
            if (eff < 60 && reason.isNotEmpty()) "已启用智能 60fps（当前 ${eff}fps · $reason）"
            else "已启用智能 60fps（仅强光且未偏热时生效）"
        } else {
            "已切至低延迟省电 30fps"
        }
        showToast(toastMsg)
        refreshHud()
    }

    override fun onToggleRememberLast() {
        val next = !prefs.rememberLast
        prefs = prefs.copy(rememberLast = next)
        settingsSheet.sync()
        prefsStore.saveLast(prefs)
        showToast(if (next) "下次打开自动恢复上次设置" else "下次打开恢复已保存默认设置")
    }

    override fun onSaveAsDefault() {
        prefsStore.saveAsDefault(prefs)
        showToast("已将当前全部设置保存为默认")
        toggleSettingsPanel(false)
    }

    override fun onResetFactoryDefaults() {
        prefs = prefsStore.resetFactory()
        digitalZoom = 1.0f
        triedExpHdrThisLaunch = false
        resetCompareState()
        exposureDrawer.collapseAll()
        setFilmExpanded(false)
        setMeteringExpanded(false)
        applyZoomToPipelines()
        val resetPol = prefs.f16Policy
        val verified = f16SelfTestVerified == true
        runEngine { try { NativeBridge.setF16Policy(resetPol, verified) } catch (_: Throwable) {} }
        cam.unlockAeAf()
        overlayView.clearFocusLock()
        pendingColdBootManualIso = false
        pendingColdBootManualShutter = false
        cam.setManualExposure(false, 10_000_000L, 100)
        cam.setManualWbKelvin(0)
        exposureDrawer.updateState(activeLens, cam.getLastExposureNs(), cam.getLastIso())
        updateManualPillStyle()
        syncBackCallback()
        applyStateToUi()
        val targetLens = backLenses.firstOrNull { it.label == "1×" } ?: backLenses.firstOrNull()
        if (targetLens != null && activeLens?.logicalId != targetLens.logicalId) {
            switchOpticalLens(targetLens, 1.0f)
        }
        cam.setEvOffset(0)
        runEngine {
            val seq = lutCatalog.selectAndSync(0, glPreview)
            runOnUiThread {
                if (lutCatalog.currentSeq() == seq) {
                    activeLutIdx = 0
                    rebuildBrandStrip()
                    rebuildLutStrip()
                    updateFilmDrawerMonoPill()
                    syncHdrControls()
                    updateComparePill()
                }
                rebuildLensButtons()
                showToast("已恢复出厂默认设置")
            }
        }
        toggleSettingsPanel(false)
    }

    override fun onImportLut() {
        toggleSettingsPanel(false)
        openCubePicker()
    }

    override fun onImportLutFolder() {
        toggleSettingsPanel(false)
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            startActivityForResult(intent, REQ_IMPORT_LUT_FOLDER)
        } catch (_: android.content.ActivityNotFoundException) {
            showToast("未找到可用的文件夹选择器")
        }
    }

    override fun onManageUserLuts() {
        val userLuts = lutCatalog.items.filter { it.isUserFile }
        if (userLuts.isEmpty()) {
            showToast("暂无已导入的自定义滤镜")
            return
        }
        settingsSheet.showManageUserLutsDialog(userLuts) { item -> deleteCustomLut(item) }
    }

    override fun onImportCalibration() {
        toggleSettingsPanel(false)
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        try {
            startActivityForResult(intent, REQ_OPEN_CAL)
        } catch (_: android.content.ActivityNotFoundException) {
            showToast("未找到可用的文件选择器")
        }
    }

    override fun onReprobeHwHdr() {
        toggleSettingsPanel(false)
        cam.resetHwHdrProbe()
        showToast("正在重新检测当前镜头的硬件 HDR…")
    }

    override fun onExportProbeReport() {
        if (!exportProbeInFlight.compareAndSet(false, true)) {
            showToast("正在探测导出，请稍候…")
            return
        }
        toggleSettingsPanel(false)
        showToast("正在探测全量像素流与厂商参数...")
        runDiag {
            try {
                val report = cam.probeDeepVendorReport()
                val path = cam.exportProbeJson(report)
                val shortPath = path.substringAfterLast('/')
                runOnUiThread {
                    if (isDestroyed || isFinishing) return@runOnUiThread
                    diagHud.lastTimingText = "已覆盖更新 $path"
                    val staleNote = if (!report.optBoolean("lastCaptureDiagIsCurrentSession", true)) "（实拍参数为历史缓存）" else ""
                    showToast("已更新探测报告：$shortPath$staleNote")
                    refreshHud()
                }
            } catch (t: Throwable) {
                val msg = t.message ?: t.javaClass.simpleName
                runOnUiThread {
                    if (!isDestroyed && !isFinishing) showToast("探测报告导出失败：$msg")
                }
            } finally {
                exportProbeInFlight.set(false)
            }
        }
    }

    override fun onToggleHud() {
        val next = !prefs.showHud
        prefs = prefs.copy(showHud = next)
        hudText.visibility = if (next) View.VISIBLE else View.GONE
        settingsSheet.sync()
        savePrefs()
        if (next) refreshHud()
    }

    override fun onCycleProfilerMode() {
        prefs = prefs.copy(profilerMode = (prefs.profilerMode + 1) % 3)
        applyProfilerMode()
        settingsSheet.sync()
        savePrefs()
        showToast("Profiler：${HardwareProfiler.modeBadge(prefs.profilerMode)}")
    }

    override fun onExportProfilerReport() {
        if (!exportProfInFlight.compareAndSet(false, true)) {
            showToast("正在导出报告，请稍候…")
            return
        }
        val vfFpsSnap = lastFps
        val vfStatsSnap = glPreview.snapshotFrameStats()
        runDiag {
            try {
                // Capture clean hardware snapshot BEFORE any toast or Settings dismiss so GPU stays quiet!
                val (pb, pc) = cam.getRawPoolStats()
                val preHwSnap = profiler.readHardwareSnapshot(
                    includeThermalZones = true,
                    rawPoolBytes = pb,
                    rawPoolCount = pc,
                    p010PoolBytes = cam.getP010PoolBytes(),
                    rawPoolNativeCount = cam.getRawPoolNativeCount(),
                    callerKey = "export"
                )
                runOnUiThread {
                    if (!isDestroyed && !isFinishing) {
                        toggleSettingsPanel(false)
                        showToast("正在汇总硬件与性能报告...", 1200L)
                    }
                }
                val rustProf = try {
                    if (engineInitialized) NativeBridge.getHardwareProfileJson() else "{\"ok\":false}"
                } catch (_: Throwable) { "{\"ok\":false}" }
                val camRep = cam.probeDeepVendorReport()
                val report = profiler.buildFullReportJson(
                    rustProf, camRep, vfFpsSnap, vfStatsSnap, pb, pc,
                    cam.getP010PoolBytes(), cam.getRawPoolNativeCount(),
                    preCapturedHwSnap = preHwSnap
                )
                val writeRes = profiler.exportProfileJsonDetailed(report)
                val path = writeRes.displayPath
                val shortPath = path.substringAfterLast('/')
                val orphanHint = if (writeRes.unownedOrphans.isNotEmpty()) {
                    "（含 ${writeRes.unownedOrphans.size} 个旧签名残留，可在设置→维护报告目录一键清零）"
                } else ""
                cachedDirHealth = try { ProfileDirMaintainer.inspectDirHealth(applicationContext) } catch (_: Throwable) { cachedDirHealth }
                runOnUiThread {
                    if (isDestroyed || isFinishing) return@runOnUiThread
                    diagHud.lastTimingText = "已覆盖更新 $path"
                    settingsSheet.sync()
                    showToast("Profiler 报告已更新：$shortPath$orphanHint")
                    refreshHud()
                }
            } catch (t: Throwable) {
                val msg = t.message ?: t.javaClass.simpleName
                runOnUiThread {
                    if (!isDestroyed && !isFinishing) showToast("Profiler 导出失败：$msg")
                }
            } finally {
                exportProfInFlight.set(false)
            }
        }
    }

    override fun onMaintainProfileDir() {
        runDiag {
            val res = ProfileDirMaintainer.runMaintenance(
                applicationContext,
                currentVersionCode = profiler.appVersionCode,
                keepFreshCrash = false,
                forcePurgeCrashes = true
            )
            cachedDirHealth = res.health
            runOnUiThread {
                if (isDestroyed || isFinishing) return@runOnUiThread
                settingsSheet.sync()
                val orphans = res.health.unownedOrphans
                if (orphans.isEmpty()) {
                    val kb = res.health.totalBytes / 1024L
                    showToast("报告目录已整理：清理 ${res.deletedCount} 个冗余文件，当前 ${res.health.totalFiles} 个文件 (${kb} KB)")
                } else {
                    val listing = orphans.joinToString("\n") { "• $it" }
                    AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                        .setTitle("发现 ${orphans.size} 个旧签名残留文件")
                        .setMessage(
                            "以下文件归属已卸载的旧签名版本，系统限制应用直接覆盖或删除：\n\n$listing\n\n" +
                                "请点击下方按钮选择 Documents/Rawstock 目录，授权后应用将自动去重、清除旧崩溃并将最新报告规范化重命名。"
                        )
                        .setPositiveButton("授权清理 Documents/Rawstock") { _, _ ->
                            try {
                                @Suppress("DEPRECATION")
                                startActivityForResult(
                                    ProfileDirMaintainer.buildOpenRawstockTreeIntent(),
                                    REQ_CLEAN_PROFILE_DIR
                                )
                            } catch (_: Throwable) {
                                showToast("无法打开系统目录选择器")
                            }
                        }
                        .setNegativeButton("暂不清理", null)
                        .show()
                }
            }
        }
    }

    override fun onClearProfilerData() {
        profiler.clearTraces()
        if (::glPreview.isInitialized) glPreview.clearProfileFrameStats()
        cam.clearCaptureDiags()
        if (::diagHud.isInitialized) diagHud.scheduleIdleBaseline(resetKey = true)
        if (::profilerWaterfallBar.isInitialized) profilerWaterfallBar.removeAllViews()
        if (::profilerOverlayText.isInitialized) profilerOverlayText.text = "Profiler 采集中…（已记录 0 张）"
        showToast("已清空追踪记录与历史 JSON 报告")
        if (prefs.profilerMode == HardwareProfiler.MODE_OVERLAY) refreshProfilerOverlayAsync()
    }

    // ---- Label Formatters ----

    private fun drtLabel(mode: String): String = when (mode) {
        "Standard" -> "标准"
        "AgX" -> "胶片"
        else -> "自然"
    }

    private fun awbLabel(mode: String): String = when (mode) {
        "MixedLocal" -> "混合"
        "NeutralAccurate" -> "中性"
        "HalRaw" -> "原厂"
        else -> "智能"
    }

    private fun denoiseBadge(level: Int): String = when (level) {
        0 -> "关闭"; 2 -> "柔和"; 3 -> "强力"; else -> "自动"
    }

    private fun monoDenoiseHudTag(): String = when (prefs.monoDenoiseLevel) {
        0 -> "DN关"; 2 -> "DN柔"; 3 -> "DN强"; else -> "DN自"
    }

    private fun hwHdrBadge(policy: Int): String = when (policy) {
        1 -> "DCG 优先"; 2 -> "关闭"; else -> "LOFIC 优先"
    }

    private fun timerBadge(sec: Int): String = when (sec) { 3 -> "3秒"; 10 -> "10秒"; else -> "关" }
    private fun contrastBadge(level: Int): String = when (level) { 1 -> "标准"; 2 -> "浓郁"; else -> "自然" }
    private fun isMonoProActiveFor(lutName: String): Boolean =
        prefs.monoHighAcutance && lutCatalog.isLutStrictlyAchromatic(lutName)
    private fun isMonoProActiveNow(): Boolean = isMonoProActiveFor(prefs.lutName)

    private fun hdrTopLabel(): String = when {
        prefs.captureMode == "ULTRA" -> if (isMonoProActiveNow()) "HDR·黑白" else "HDR·极"
        isHeicOverridingHdr() -> "HEIC"
        !prefs.enableUltraHdr -> "SDR"
        isMonoProActiveNow() -> "HDR·黑白"
        prefs.captureMode == "SR2x" -> "HDR"
        prefs.hdrRgbGainMap -> "HDR·RGB"
        else -> "HDR"
    }
    private fun hdrHeadroomBadge(level: Int): String {
        val ev = String.format(Locale.US, "+%.1fEV", hdrHeadroomStops())
        return when (level) { 0 -> "柔和 $ev"; 2 -> "强力 $ev"; else -> "标准 $ev" }
    }
    private fun hdrHeadroomStops(captureMode: String = prefs.captureMode): Float {
        if (captureMode == "ULTRA") return 3.5f
        return when (prefs.hdrHeadroomLevel) {
            0 -> if (captureMode == "HDR+") 2.0f else 1.5f
            2 -> when (captureMode) {
                "HDR+" -> 3.5f
                "SR2x" -> 2.4f
                else -> 3.2f
            }
            else -> when (captureMode) {
                "HDR+" -> 2.8f
                "SR2x" -> 1.8f
                else -> 2.3f
            }
        }
    }
    /** Single shared DevelopRecipe JSON builder for both real capture and AutoTune (prevents schema drift). */
    private fun buildDevelopRecipeJson(
        drtMode: String,
        captureMode: String,
        enableUltraHdr: Boolean,
        enableSuperRes2x: Boolean,
        digitalZoom: Float,
        lutName: String,
        monoProActive: Boolean = isMonoProActiveNow()
    ): String {
        val p = prefs
        val isUltra = captureMode == "ULTRA"
        val isSr2x = enableSuperRes2x || isUltra
        val is5xTele = activeLens?.label == "5×"
        val isRear = activeLens?.facing != android.hardware.camera2.CameraCharacteristics.LENS_FACING_FRONT
        val localContrast = when {
            p.localContrastLevel == 1 -> 0.32
            p.localContrastLevel == 2 -> 0.44
            isUltra -> 0.25
            else -> 0.21
        }
        // Independent Mono Pro vs Color denoise preference: Mono Pro defaults to 0 (OFF) yet stays
        // user-overrideable (`p.monoDenoiseLevel`), while Color's `p.denoiseLevel` restores automatically on exit.
        val effDenoiseLevel = if (monoProActive) p.monoDenoiseLevel else p.denoiseLevel
        // Keep enable_ultrahdr for fallback UltraHDR JPG; Rust P010 ignores it when HEIC10 succeeds!
        val effectiveUltraHdr = enableUltraHdr || isUltra
        return JSONObject().apply {
            put("drt_mode", drtMode)
            put("output_space", "DisplayP3")
            put("exposure_ev", 0.0)
            put("lut_mode", JSONObject().put("DisplayReferred", "Srgb"))
            put("lut_strength", 1.0)
            put("highlight_recovery", true)
            put("enable_ultrahdr", effectiveUltraHdr)
            put("hdr_boost_stops", hdrHeadroomStops(captureMode).toDouble())
            put("jpeg_quality", if (isUltra) 98 else 95)
            put("adaptive_blend", JSONArray())
            put("local_contrast", localContrast)
            put("enable_dither", true)
            put("jpeg_subsampling_444", !isSr2x || isUltra)
            put("ultrahdr_rgb_gainmap", if (isUltra) true else (p.hdrRgbGainMap && !isSr2x))
            put("dng_lossless_jpeg", true)
            put("enable_psf_deconv", isSr2x || is5xTele || isRear)
            put("psf_strength", if (isSr2x) 0.52 else if (is5xTele) 0.46 else 0.44)
            put("enable_super_res_2x", isSr2x)
            put("enable_tca_correction", true)
            put("awb_mode", p.awbMode)
            put("enable_chroma_denoise", effDenoiseLevel != 0)
            put("denoise_strength", when (effDenoiseLevel) { 0 -> 0.0; 2 -> 0.6; 3 -> 1.5; else -> 1.0 })
            if (p.manualWbKelvin > 0) put("manual_wb_kelvin", p.manualWbKelvin.toDouble())
            put("digital_zoom", digitalZoom.toDouble())
            put("lut_name", lutName)
            put("prefer_hal_ccm", p.preferHalCcm)
            put("ultra_quality", isUltra)
            put("mono_high_acutance", p.monoHighAcutance)
            put("burst_capture", CaptureMode.fromWire(captureMode).isBurst)
            put("enable_film_fx", p.enableFilmFx)
        }.toString()
    }
    private fun hdrBurstBadge(pref: Int): String = when (pref) {
        1 -> "快速 3帧"; 2 -> "纯净 6帧"; else -> "智能温控"
    }
    private fun maxResBadge(lens: LensInfo?): String {
        if (lens == null) return "未就绪"
        val defMp = lens.rawSize.width.toDouble() * lens.rawSize.height.toDouble() / 1e6
        val defStr = String.format(Locale.US, "%.1f", defMp)
        val bestRaw = lens.maxResRawSize ?: lens.siblingMaxResRawSize
        val bestRawMp = bestRaw?.let { it.width.toDouble() * it.height.toDouble() / 1e6 } ?: 0.0
        val maxJpg = lens.maxResJpegSize
        return when {
            bestRaw != null && bestRawMp > defMp + 1.0 && (lens.supportsUltraHighRes || lens.siblingMaxResRawSize != null) -> {
                val mp = Math.round(bestRawMp).toInt()
                if (lens.maxResRawSize != null) "开放 ${mp}M RAW" else "同焦段 ${mp}M RAW"
            }
            lens.supportsUltraHighRes && maxJpg != null -> {
                val mp = Math.round(maxJpg.width.toDouble() * maxJpg.height.toDouble() / 1e6).toInt()
                "仅${defStr}M RAW (${mp}M JPG)"
            }
            else -> "默认 ${defStr}M RAW"
        }
    }

    // ---- Strips & Controls ----

    private fun setFilmExpanded(expand: Boolean) {
        filmExpanded = expand
        if (expand) {
            if (::exposureDrawer.isInitialized) exposureDrawer.collapseAll()
            if (meteringExpanded) {
                meteringExpanded = false
                if (::meteringDrawer.isInitialized) meteringDrawer.visibility = View.GONE
                updateMeteringPill()
            }
        }
        if (::filmDrawer.isInitialized) {
            filmDrawer.visibility = if (expand) View.VISIBLE else View.GONE
        }
        updateComparePill()
        syncFloatingDrawerVisibility()
        syncBackCallback()
        if (expand && ::lutScroll.isInitialized) {
            lutScroll.post { scrollSelectedLutIntoView() }
        }
    }

    private fun syncFloatingDrawerVisibility() {
        if (!::floatingBottomDrawer.isInitialized) return
        val anyOpen = filmExpanded || meteringExpanded || (::exposureDrawer.isInitialized && (exposureDrawer.evExpanded || exposureDrawer.manualExpanded))
        val shouldShow = anyOpen && !settingsOpen
        if (shouldShow) {
            if (floatingBottomDrawer.visibility != View.VISIBLE) {
                floatingBottomDrawer.visibility = View.VISIBLE
                floatingBottomDrawer.alpha = 0f
                floatingBottomDrawer.translationY = dpF(16f)
            }
            floatingBottomDrawer.animate().cancel()
            floatingBottomDrawer.animate().alpha(1f).translationY(0f).setDuration(170L).setInterpolator(drawerInterp).start()
        } else if (floatingBottomDrawer.visibility == View.VISIBLE) {
            floatingBottomDrawer.animate().cancel()
            floatingBottomDrawer.animate().alpha(0f).translationY(floatingBottomDrawer.translationY + dpF(12f)).setDuration(130L).setInterpolator(drawerInterp)
                .withEndAction {
                    val stillClosed = !(filmExpanded || meteringExpanded || (::exposureDrawer.isInitialized && (exposureDrawer.evExpanded || exposureDrawer.manualExpanded))) || settingsOpen
                    if (stillClosed) {
                        floatingBottomDrawer.visibility = View.GONE
                        floatingBottomDrawer.translationY = 0f
                    }
                }.start()
        }
        updateModeCaptionVisibility()
    }

    private fun buildCompareTouchListener(): View.OnTouchListener = View.OnTouchListener { v, ev ->
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (activeLutIdx == 0) return@OnTouchListener true
                isComparingOriginal = true
                glPreview.setComparingOriginal(true)
                styleComparePills(true)
                v.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                resetCompareState()
                true
            }
            else -> true
        }
    }

    private fun styleComparePills(comparing: Boolean) {
        val pills = listOfNotNull(
            if (::comparePill.isInitialized) comparePill else null,
            if (::filmDrawerComparePill.isInitialized) filmDrawerComparePill else null
        )
        for (p in pills) {
            p.text = if (comparing) "原片" else "对比"
            p.setTextColor(if (comparing) CameraTheme.INK_ON_ACCENT else CameraTheme.INK)
            (p.background as? GradientDrawable)?.apply {
                setColor(if (comparing) CameraTheme.ACCENT else Color.parseColor("#B0101114"))
                setStroke(
                    dpF(0.75f).toInt().coerceAtLeast(1),
                    if (comparing) CameraTheme.ACCENT else CameraTheme.RIM_STRONG
                )
            }
        }
    }

    private fun updateFilmDrawerMonoPill() {
        if (!::filmDrawerMonoPill.isInitialized) return
        val show = lutCatalog.isLutStrictlyAchromatic(prefs.lutName)
        filmDrawerMonoPill.visibility = if (show) View.VISIBLE else View.GONE
        if (!show) return
        val on = prefs.monoHighAcutance
        val dnShort = when (prefs.monoDenoiseLevel) { 2 -> "·柔"; 1 -> "·自"; 3 -> "·强"; else -> "" }
        filmDrawerMonoPill.text = if (on) "高解析$dnShort" else "高解析"
        filmDrawerMonoPill.contentDescription = if (on) {
            "黑白高解析已开启（颗粒降噪：${denoiseBadge(prefs.monoDenoiseLevel)}，行条纹自动抑制），点击关闭，长按切颗粒降噪"
        } else {
            "黑白高解析已关闭，点击开启"
        }
        filmDrawerMonoPill.setTextColor(if (on) CameraTheme.OBSIDIAN else CameraTheme.INK)
        filmDrawerMonoPill.typeface = if (on) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        filmDrawerMonoPill.background = CameraTheme.roundedBg(
            this,
            if (on) CameraTheme.ACCENT else CameraTheme.SURFACE_PILL,
            14f,
            if (on) CameraTheme.ACCENT else CameraTheme.RIM_STRONG,
            0.75f
        )
    }

    private fun updateFilmDrawerFilmFxPill() {
        if (!::filmDrawerFilmFxPill.isInitialized) return
        val show = lutCatalog.hasFilmFx(prefs.lutName) && !isMonoProActiveNow()
        filmDrawerFilmFxPill.visibility = if (show) View.VISIBLE else View.GONE
        if (!show) return
        val on = prefs.enableFilmFx
        filmDrawerFilmFxPill.text = if (on) "质感·开" else "质感·关"
        filmDrawerFilmFxPill.contentDescription = if (on) {
            "胶片光学质感已开启，点击关闭"
        } else {
            "胶片光学质感已关闭，点击开启"
        }
        filmDrawerFilmFxPill.setTextColor(if (on) CameraTheme.OBSIDIAN else CameraTheme.INK)
        filmDrawerFilmFxPill.typeface = if (on) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        filmDrawerFilmFxPill.background = CameraTheme.roundedBg(
            this,
            if (on) CameraTheme.ACCENT else CameraTheme.SURFACE_PILL,
            14f,
            if (on) CameraTheme.ACCENT else CameraTheme.RIM_STRONG,
            0.75f
        )
    }

    private fun toggleQuickNeutralVsLastLut() {
        val targetItem = if (activeLutIdx != 0) {
            lastNonNeutralLutName = prefs.lutName
            lutCatalog.items.firstOrNull { it.idx == 0 }
        } else {
            lutCatalog.items.firstOrNull { it.rawName == lastNonNeutralLutName }
                ?: lutCatalog.items.firstOrNull { it.idx != 0 }
        } ?: return
        val wasMono = isMonoProActiveNow()
        activeLutIdx = targetItem.idx
        prefs = prefs.copy(lutName = targetItem.rawName)
        isComparingOriginal = false
        glPreview.setComparingOriginal(false)
        filmTogglePill.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        savePrefs()
        runEngine {
            val seq = lutCatalog.selectAndSync(targetItem.idx, glPreview)
            runOnUiThread {
                if (!isDestroyed && !isFinishing && lutCatalog.currentSeq() == seq) {
                    val nowMono = isMonoProActiveNow()
                    updateFilmTogglePill()
                    syncHdrControls()
                    refreshHud()
                    scheduleModePipelinePrewarm()
                    val dnNote = if (wasMono != nowMono && prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                        if (nowMono) " · 黑白颗粒降噪：${denoiseBadge(prefs.monoDenoiseLevel)}"
                        else " · 恢复降噪：${denoiseBadge(prefs.denoiseLevel)}"
                    } else ""
                    showToast("快速切换：${targetItem.label}$dnNote")
                }
            }
        }
        updateLutChipsInPlace()
        rebuildBrandStrip()
        updateComparePill()
        scrollSelectedLutIntoView()
    }

    private fun updateFilmDrawerDrtPill() {
        if (!::filmDrawerDrtPill.isInitialized) return
        val isSceneLog = lutCatalog.isLutSceneLog(prefs.lutName)
        val nonStd = !isSceneLog && prefs.drtMode != "Standard"
        filmDrawerDrtPill.text = if (isSceneLog) "物理" else when (prefs.drtMode) {
            "OpenDrt" -> "自然*"
            "AgX" -> "胶片*"
            else -> "标准"
        }
        val highlight = isSceneLog || nonStd
        filmDrawerDrtPill.setTextColor(if (highlight) CameraTheme.ACCENT else CameraTheme.INK)
        filmDrawerDrtPill.typeface = if (highlight) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        filmDrawerDrtPill.background = CameraTheme.roundedBg(
            this,
            if (highlight) CameraTheme.ACCENT_SOFT else CameraTheme.SURFACE_PILL,
            14f,
            if (highlight) CameraTheme.ACCENT else CameraTheme.RIM_STRONG,
            0.75f
        )
    }

    private fun updateFilmTogglePill() {
        updateFilmDrawerMonoPill()
        updateFilmDrawerFilmFxPill()
        updateFilmDrawerDrtPill()
        updateDrtBadgePill()
        if (!::filmTogglePill.isInitialized) return
        val isNeutral = activeLutIdx == 0 || prefs.lutName.equals("Neutral", ignoreCase = true)
        val isSceneLog = lutCatalog.isLutSceneLog(prefs.lutName)
        val lbl = if (isNeutral) "原片" else lutCatalog.displayNameOf(prefs.lutName)
        val monoSuffix = if (isMonoProActiveNow()) "·Pro" else ""
        val fxSuffix = if (prefs.enableFilmFx && lutCatalog.hasFilmFx(prefs.lutName) && !isMonoProActiveNow()) "·FX" else ""
        val drtSuffix = if (isSceneLog) "" else when (prefs.drtMode) {
            "OpenDrt" -> "·自"
            "AgX" -> "·胶"
            else -> ""
        }
        val arrow = if (filmExpanded) "▴" else "▾"
        filmTogglePill.text = if (isNeutral && drtSuffix.isEmpty() && monoSuffix.isEmpty() && fxSuffix.isEmpty()) "胶片 $arrow"
        else "$lbl$monoSuffix$fxSuffix$drtSuffix $arrow"
        val highlight = filmExpanded || !isNeutral || drtSuffix.isNotEmpty() || monoSuffix.isNotEmpty() || fxSuffix.isNotEmpty()
        filmTogglePill.setTextColor(if (filmExpanded) CameraTheme.INK_ON_ACCENT else if (highlight) CameraTheme.ACCENT else CameraTheme.INK)
        filmTogglePill.typeface = if (highlight) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        val fill = when {
            filmExpanded -> CameraTheme.ACCENT
            !isNeutral || drtSuffix.isNotEmpty() || monoSuffix.isNotEmpty() || fxSuffix.isNotEmpty() -> CameraTheme.ACCENT_SOFT
            else -> CameraTheme.SURFACE_ALT
        }
        val stroke = if (highlight) CameraTheme.ACCENT else CameraTheme.RIM
        filmTogglePill.background = CameraTheme.roundedBg(this, fill, 16f, stroke, 0.75f)
    }

    private fun updateComparePill() {
        val hasLut = activeLutIdx != 0 && !prefs.lutName.equals("Neutral", ignoreCase = true)
        if (::comparePill.isInitialized) {
            // Avoid rendering two identical "对比" pills simultaneously while the film drawer is open.
            comparePill.visibility = if (hasLut && !filmExpanded) View.VISIBLE else View.GONE
        }
        if (::filmDrawerComparePill.isInitialized) {
            filmDrawerComparePill.visibility = if (hasLut) View.VISIBLE else View.GONE
        }
        if (!isComparingOriginal) {
            styleComparePills(false)
        }
        updateFilmTogglePill()
    }

    private fun resetCompareState() {
        if (isComparingOriginal) {
            isComparingOriginal = false
            glPreview.setComparingOriginal(false)
        }
        updateComparePill()
    }

    private fun updateShutterLabel() {
        val st = shotUi.state
        shutterInner.text = when {
            countdownRemaining > 0 -> "✕"
            st.phase == ShotPhase.CAPTURING && st.burstTotal > 1 -> "${st.burstDone}/${st.burstTotal}"
            st.phase == ShotPhase.CAPTURING -> "···"
            prefs.timerSeconds > 0 -> "${prefs.timerSeconds}s"
            else -> ""
        }
    }

    private fun setShutterBusy(
        busy: Boolean,
        done: Int = 0,
        total: Int = 0,
        estDurationMs: Long = 0L,
        awaitingStart: Boolean = false,
        immediate: Boolean = false
    ) {
        shutterRing.setBusyState(busy, done, total, estDurationMs, awaitingStart, immediate)
        shutterInner.alpha = if (busy) 0.72f else 1f
        updateShutterLabel()
    }

    private fun updateThumbPendingRing(pendingCount: Int, isUltra: Boolean = shotUi.state.developingHasUltra) {
        if (::thumbProgressRing.isInitialized) {
            thumbProgressRing.setPending(if (isResumed) pendingCount else 0, isUltra)
        }
        thumbView.background = CameraTheme.ovalBg(
            this, CameraTheme.SURFACE,
            if (pendingCount > 0) Color.TRANSPARENT else CameraTheme.RIM_STRONG,
            1f
        )
    }

    private fun applyThumbBadge(badge: String) {
        if (!::thumbHdrBadge.isInitialized) return
        thumbHdrBadge.text = badge
        thumbHdrBadge.visibility = if (badge.isNotEmpty()) View.VISIBLE else View.GONE
        if (badge.isNotEmpty()) {
            val isUltraBadge = badge == "极致" || badge == "RAW·极"
            thumbHdrBadge.setTextColor(if (isUltraBadge) CameraTheme.OBSIDIAN else CameraTheme.INK_ON_ACCENT)
            thumbHdrBadge.background = CameraTheme.roundedBg(
                this,
                if (isUltraBadge) CameraTheme.ULTRA_GOLD else CameraTheme.ACCENT,
                5f,
                CameraTheme.OBSIDIAN,
                1f
            )
        }
    }

    private fun ensurePermissionAndFastOpen() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAM)
            return
        }
        cameraOpenedOnce = true
        runIo {
            val fast = cam.probeFastLenses()
            val fastBack = fast.filter { it.facing == CameraCharacteristics.LENS_FACING_BACK }
            val fastFront = fast.firstOrNull { it.facing == CameraCharacteristics.LENS_FACING_FRONT }
            val initial = fast.firstOrNull { it.label == prefs.lensLabel }
                ?: fastBack.firstOrNull { it.label == "1×" }
                ?: fastBack.firstOrNull()
                ?: fastFront
            cam.setEvOffset(prefs.evComp)
            runOnUiThread {
                backLenses = fastBack
                frontLens = fastFront
                if (initial != null && activeLens == null && isResumed) {
                    activeLens = initial
                    if (initial.facing == CameraCharacteristics.LENS_FACING_BACK) lastBackLens = initial
                    cam.openLens(initial)
                }
                rebuildLensButtons()
            }
            val ext = cam.probeExtendedLenses()
            val extBack = ext.filter { it.facing == CameraCharacteristics.LENS_FACING_BACK }
            val extFront = ext.firstOrNull { it.facing == CameraCharacteristics.LENS_FACING_FRONT }
            runOnUiThread {
                if (extBack.isNotEmpty()) backLenses = extBack
                if (extFront != null) frontLens = extFront
                rebuildLensButtons()
            }
        }
    }

    private fun rebuildBrandStrip() {
        if (!::brandStrip.isInitialized || !::brandScroll.isInitialized) return
        val distinctBrands = lutCatalog.items.map { it.brand }.filter { it != "原片" }.distinct()
        if (distinctBrands.size <= 1) {
            brandScroll.visibility = View.GONE
            prefs = prefs.copy(brandFilter = "全部")
            return
        }
        val order = listOf("物理胶片", "内置", "我的")
        val tabs = listOf("全部") + order.filter { distinctBrands.contains(it) }
        if (!tabs.contains(prefs.brandFilter)) prefs = prefs.copy(brandFilter = "全部")
        val activeBrand = lutCatalog.items.firstOrNull { it.idx == activeLutIdx }?.brand ?: ""
        brandScroll.visibility = View.VISIBLE
        val brandKey = tabs.joinToString(",") { b ->
            val cnt = if (b == "全部") lutCatalog.items.size - 1 else lutCatalog.items.count { it.brand == b }
            "$b:$cnt"
        }
        if (brandKey == lastBuiltBrandKey && brandTabViews.size == tabs.size) {
            for ((brand, tv) in brandTabViews) {
                val selected = brand == prefs.brandFilter
                val count = if (brand == "全部") lutCatalog.items.size - 1 else lutCatalog.items.count { it.brand == brand }
                val hasActive = activeLutIdx != 0 && activeBrand == brand && !selected
                tv.text = when {
                    brand == "全部" -> "全部"
                    hasActive -> "$brand•"
                    else -> "$brand $count"
                }
                tv.typeface = if (selected || hasActive) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                tv.setTextColor(if (selected || hasActive) CameraTheme.ACCENT else CameraTheme.INK_MUTED)
                tv.background = if (selected) CameraTheme.roundedBg(this@MainActivity, CameraTheme.ACCENT_SOFT, 10f) else null
            }
            return
        }
        lastBuiltBrandKey = brandKey
        brandStrip.removeAllViews()
        brandTabViews.clear()
        tabs.forEachIndexed { idx, brand ->
            val selected = brand == prefs.brandFilter
            val count = if (brand == "全部") lutCatalog.items.size - 1 else lutCatalog.items.count { it.brand == brand }
            val hasActive = activeLutIdx != 0 && activeBrand == brand && !selected
            val title = when {
                brand == "全部" -> "全部"
                hasActive -> "$brand•"
                else -> "$brand $count"
            }
            val tv = TextView(this).apply {
                text = title
                contentDescription = "品牌筛选 $brand，共 $count 款"
                maxLines = 1
                isSingleLine = true
                minHeight = dp(40)
                gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                typeface = if (selected || hasActive) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setTextColor(if (selected || hasActive) CameraTheme.ACCENT else CameraTheme.INK_MUTED)
                setPadding(dp(10), dp(6), dp(10), dp(6))
                background = if (selected) CameraTheme.roundedBg(this@MainActivity, CameraTheme.ACCENT_SOFT, 10f) else null
                setOnClickListener {
                    if (prefs.brandFilter != brand) {
                        prefs = prefs.copy(brandFilter = brand)
                        savePrefs()
                        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        rebuildBrandStrip()
                        rebuildLutStrip()
                    }
                }
            }
            brandTabViews.add(brand to tv)
            brandStrip.addView(tv)
            if (idx < tabs.lastIndex) brandStrip.addView(CameraViews.hSpacer(this, 4))
        }
    }

    private fun rebuildLutStrip() {
        val visible = if (prefs.brandFilter == "全部") lutCatalog.items
        else lutCatalog.items.filter { it.idx == 0 || it.brand == prefs.brandFilter }
        val key = "${prefs.brandFilter}:${visible.joinToString(",") { "${it.idx}:${it.label}" }}"
        if (key == lastBuiltLutFilterKey && lutChips.size == visible.size) {
            updateLutChipsInPlace()
            scrollSelectedLutIntoView()
            return
        }
        lastBuiltLutFilterKey = key
        lutStrip.removeAllViews()
        lutChips.clear()
        visible.forEach { item ->
            val dot = View(this).apply {
                background = CameraTheme.ovalBg(this@MainActivity, lutCatalog.swatchColorOf(item.label, item.brand))
            }
            val labelTv = TextView(this).apply {
                text = item.label
                maxLines = 1
                isSingleLine = true
                gravity = Gravity.CENTER_VERTICAL
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            }
            val chip = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                contentDescription = if (item.isUserFile) "${item.brand} ${item.label}，长按可删除"
                else "${item.brand} ${item.label}"
                minimumHeight = dp(38)
                setPadding(dp(10), dp(6), dp(12), dp(6))
                isClickable = true
                isFocusable = true
                addView(dot, LinearLayout.LayoutParams(dp(7), dp(7)).apply { rightMargin = dp(6) })
                addView(labelTv)
                setOnClickListener {
                    val wasMono = isMonoProActiveNow()
                    activeLutIdx = item.idx
                    if (item.idx != 0) lastNonNeutralLutName = item.rawName
                    prefs = prefs.copy(lutName = item.rawName)
                    isComparingOriginal = false
                    glPreview.setComparingOriginal(false)
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    savePrefs()
                    val baseLabel = if (item.brand == "原片" || prefs.brandFilter != "全部") item.label else "${item.brand} · ${item.label}"
                    runEngine {
                        val seq = lutCatalog.selectAndSync(item.idx, glPreview)
                        runOnUiThread {
                            if (!isDestroyed && !isFinishing && lutCatalog.currentSeq() == seq) {
                                val nowMono = isMonoProActiveNow()
                                updateFilmTogglePill()
                                syncHdrControls()
                                refreshHud()
                                scheduleModePipelinePrewarm()
                                if (wasMono != nowMono && prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                                    val dnMsg = if (nowMono) {
                                        "$baseLabel · 黑白颗粒降噪：${denoiseBadge(prefs.monoDenoiseLevel)}（条纹校正独立）"
                                    } else {
                                        "$baseLabel · 已恢复彩色降噪：${denoiseBadge(prefs.denoiseLevel)}"
                                    }
                                    showToast(dnMsg)
                                }
                            }
                        }
                    }
                    updateLutChipsInPlace()
                    rebuildBrandStrip()
                    updateComparePill()
                    scrollSelectedLutIntoView()
                    if (!filmExpanded) showToast(baseLabel)
                }
                if (item.isUserFile) {
                    setOnLongClickListener {
                        performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                        CameraViews.darkDialog(this@MainActivity)
                            .setTitle("删除「${item.label}」？")
                            .setMessage("将从本地存储移除该 .cube 滤镜文件。")
                            .setPositiveButton("删除") { _, _ -> deleteCustomLut(item) }
                            .setNegativeButton("取消", null)
                            .show()
                        true
                    }
                }
            }
            lutChips.add(LutChipViews(item, chip, dot, labelTv))
            lutStrip.addView(chip)
            lutStrip.addView(CameraViews.hSpacer(this, 6))
        }
        // Subtle `+` import chip at end of LUT strip
        val addChip = TextView(this).apply {
            text = "+ 导入"
            contentDescription = "导入 .cube 滤镜"
            maxLines = 1
            isSingleLine = true
            minHeight = dp(38)
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            setTextColor(CameraTheme.ACCENT)
            setPadding(dp(11), dp(6), dp(11), dp(6))
            background = CameraTheme.roundedBg(this@MainActivity, CameraTheme.SURFACE_PILL, 16f, CameraTheme.ACCENT_STROKE, 0.75f)
            setOnClickListener { openCubePicker() }
        }
        lutStrip.addView(addChip)
        updateLutChipsInPlace()
        scrollSelectedLutIntoView()
    }

    private fun updateLutChipsInPlace() {
        for (c in lutChips) {
            val selected = c.item.idx == activeLutIdx
            c.label.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            c.label.setTextColor(if (selected) CameraTheme.INK_ON_ACCENT else CameraTheme.INK)
            c.chip.background = CameraTheme.roundedBg(
                this,
                if (selected) CameraTheme.ACCENT else CameraTheme.SURFACE_ALT,
                16f,
                if (selected) CameraTheme.ACCENT else CameraTheme.RIM,
                if (selected) 0.75f else 0.5f
            )
            val isAchromatic = lutCatalog.isLutStrictlyAchromatic(c.item.rawName)
            c.dot.background = CameraTheme.ovalBg(
                this,
                lutCatalog.swatchColorOf(c.item.label, c.item.brand),
                when {
                    selected -> CameraTheme.INK_ON_ACCENT
                    isAchromatic -> Color.parseColor("#FFD6DEE8")
                    else -> Color.TRANSPARENT
                },
                when {
                    selected -> 1.25f
                    isAchromatic -> 1.4f
                    else -> 0f
                }
            )
        }
    }

    private fun scrollSelectedLutIntoView() {
        val target = lutChips.firstOrNull { it.item.idx == activeLutIdx }?.chip ?: return
        if (::lutScroll.isInitialized) {
            lutScroll.post {
                val scrollX = ((target.left + target.right) / 2 - lutScroll.width / 2).coerceAtLeast(0)
                lutScroll.smoothScrollTo(scrollX, 0)
            }
        }
    }

    private fun openCubePicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        try {
            startActivityForResult(intent, REQ_OPEN_CUBE)
        } catch (_: android.content.ActivityNotFoundException) {
            showToast("未找到可用的文件选择器")
        }
    }

    private fun deleteCustomLut(item: LutItem) {
        val wasActive = (prefs.lutName == item.rawName || activeLutIdx == item.idx)
        val wasMono = isMonoProActiveNow()
        runEngine {
            val (ok, _, fallbackIdx) = lutCatalog.deleteUserLut(item.rawName, wasActive, glPreview)
            runOnUiThread {
                if (ok) {
                    if (wasActive && fallbackIdx >= 0) {
                        resetCompareState()
                        activeLutIdx = fallbackIdx
                        prefs = prefs.copy(lutName = "Neutral")
                        savePrefs()
                    } else {
                        lutCatalog.items.firstOrNull { it.rawName == prefs.lutName }?.let {
                            activeLutIdx = it.idx
                        }
                    }
                    val nowMono = isMonoProActiveNow()
                    rebuildBrandStrip()
                    rebuildLutStrip()
                    updateFilmTogglePill()
                    updateComparePill()
                    syncHdrControls()
                    refreshHud()
                    scheduleModePipelinePrewarm()
                    val dnNote = if (wasMono && !nowMono && prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                        "（已恢复彩色降噪：${denoiseBadge(prefs.denoiseLevel)}）"
                    } else ""
                    showToast("已删除滤镜：${item.label}$dnNote")
                }
            }
        }
    }

    private data class LensButtonSpec(val label: String, val equivMm: Int, val onClick: () -> Unit)

    private fun rebuildLensButtons() {
        settingsSheet.sync()
        val uw = backLenses.firstOrNull { it.label == "0.6×" }
        val main = backLenses.firstOrNull { it.label == "1×" }
        val tele = backLenses.firstOrNull { it.label == "5×" }
        val specs = mutableListOf<LensButtonSpec>()
        if (uw != null) {
            specs.add(LensButtonSpec("0.6×", Math.round(uw.equivFocal35mm).toInt()) {
                if (shotUi.state.phase == ShotPhase.CAPTURING) return@LensButtonSpec
                if (activeLens?.logicalId != uw.logicalId) switchOpticalLens(uw, 1.0f, announce = true)
                else { digitalZoom = 1.0f; applyZoomToPipelines(uw); updateLensSelectionInPlace(); lensStrip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
            })
        }
        if (main != null) {
            val mainMm = Math.round(main.equivFocal35mm).toInt()
            specs.add(LensButtonSpec("1×", mainMm) {
                if (shotUi.state.phase == ShotPhase.CAPTURING) return@LensButtonSpec
                if (activeLens?.logicalId != main.logicalId) switchOpticalLens(main, 1.0f, announce = true)
                else { digitalZoom = 1.0f; applyZoomToPipelines(main); updateLensSelectionInPlace(); lensStrip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
            })
            specs.add(LensButtonSpec("2×", mainMm * 2) {
                if (shotUi.state.phase == ShotPhase.CAPTURING) return@LensButtonSpec
                if (activeLens?.logicalId != main.logicalId) switchOpticalLens(main, 2.0f, announce = true)
                else { digitalZoom = 2.0f; applyZoomToPipelines(main); updateLensSelectionInPlace(); lensStrip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
            })
        }
        if (tele != null) {
            specs.add(LensButtonSpec("5×", Math.round(tele.equivFocal35mm).toInt()) {
                if (shotUi.state.phase == ShotPhase.CAPTURING) return@LensButtonSpec
                if (activeLens?.logicalId != tele.logicalId) switchOpticalLens(tele, 1.0f, announce = true)
                else { digitalZoom = 1.0f; applyZoomToPipelines(tele); updateLensSelectionInPlace(); lensStrip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
            })
        }
        val key = specs.joinToString(",") { "${it.label}:${it.equivMm}" }
        if (key == lastBuiltLensKey && lensCells.size == specs.size) {
            updateLensSelectionInPlace()
            flipBtn.alpha = if (frontLens != null && backLenses.isNotEmpty()) 1f else 0.45f
            return
        }
        lastBuiltLensKey = key
        lensStrip.removeAllViews()
        lensCells.clear()
        val rot = uiRotationDeg(currentUiDeg)
        specs.forEachIndexed { i, spec ->
            val circle = TextView(this).apply {
                text = spec.label
                gravity = Gravity.CENTER
                maxLines = 1
                isSingleLine = true
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            }
            val mmText = TextView(this).apply {
                text = "${spec.equivMm}mm"
                gravity = Gravity.CENTER
                maxLines = 1
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
            }
            val cell = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                minimumWidth = dp(44)
                minimumHeight = dp(44)
                contentDescription = "焦段 ${spec.label} 等效 ${spec.equivMm} 毫米"
                isClickable = true
                isFocusable = true
                rotation = rot
                setOnClickListener { spec.onClick() }
                addView(circle, LinearLayout.LayoutParams(dp(34), dp(34)))
                addView(mmText, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT))
            }
            lensCells.add(LensCellViews(spec.label, spec.equivMm, cell, circle, mmText))
            lensStrip.addView(cell, LinearLayout.LayoutParams(dp(44), LinearLayout.LayoutParams.WRAP_CONTENT))
            if (i < specs.lastIndex) lensStrip.addView(CameraViews.hSpacer(this, 2))
        }
        updateLensSelectionInPlace()
        flipBtn.alpha = if (frontLens != null && backLenses.isNotEmpty()) 1f else 0.45f
    }

    private fun updateLensSelectionInPlace() {
        if (lensCells.isEmpty()) return
        val curId = activeLens?.logicalId
        val main = backLenses.firstOrNull { it.label == "1×" }
        val selectedLabel = if (main != null && curId == main.logicalId && digitalZoom in 1.75f..2.6f) "2×"
        else activeLens?.label ?: ""
        val showLiveZoom = activeLens?.facing != CameraCharacteristics.LENS_FACING_FRONT && digitalZoom > 1.04f
        val liveEff = baseZoomOf(activeLens) * digitalZoom
        for (c in lensCells) {
            val selected = c.label == selectedLabel
            c.circle.text = if (selected && showLiveZoom && abs(liveEff - when (c.label) {
                    "0.6×" -> 0.6f; "2×" -> 2.0f; "5×" -> 5.0f; else -> 1.0f
                }) >= 0.08f
            ) String.format(Locale.US, "%.1f×", liveEff) else c.label
            c.circle.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            c.circle.setTextColor(if (selected) CameraTheme.INK_ON_ACCENT else CameraTheme.INK)
            c.circle.background = CameraTheme.ovalBg(
                this,
                if (selected) CameraTheme.ACCENT else CameraTheme.SURFACE_ALT,
                if (selected) CameraTheme.ACCENT else CameraTheme.RIM,
                0.75f
            )
            c.mmText.setTextColor(if (selected) CameraTheme.ACCENT else CameraTheme.INK_SUBTLE)
        }
    }

    private fun selectCaptureMode(key: String) {
        if (shotUi.state.phase == ShotPhase.CAPTURING) return
        val prevMode = prefs.captureMode
        if (key == prevMode) return
        collapseAllBottomDrawers()
        prefs = prefs.copy(captureMode = key)
        cam.setCaptureModeHint(key)
        sceneDrAdvisor.reset()
        modeStrip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        if (key == "HDR+" || key == "SR2x" || key == "ULTRA") {
            runDiag { UiDispatch.safeCall("RawstockMain", "trimP010Pool") { cam.trimP010Pool() } }
            val l = activeLens
            val want = cam.expectedBurstCount(key).coerceAtMost(2)
            val pGen = cam.bumpPrewarmGen()
            if (l != null && want > 1) {
                runDiag {
                    if (!isResumed || activeLens?.logicalId != l.logicalId || prefs.captureMode != key) return@runDiag
                    val am = getSystemService(android.app.ActivityManager::class.java)
                    val mi = android.app.ActivityManager.MemoryInfo()
                    am?.getMemoryInfo(mi)
                    val minAvailMb = if (key == "ULTRA") 2048L else 1536L
                    if (!mi.lowMemory && mi.availMem >= minAvailMb * 1024 * 1024) {
                        cam.prewarmRawPoolForLens(l, want, pGen) {
                            isResumed && activeLens?.logicalId == l.logicalId && prefs.captureMode == key
                        }
                    }
                }
            }
        }
        savePrefs()
        rebuildModeTabs()
        syncHdrControls()
        refreshHud()
        scheduleModePipelinePrewarm()
        if (::diagHud.isInitialized) diagHud.scheduleIdleBaseline(resetKey = false)
    }

    private fun rebuildModeTabs() {
        val modes = listOf("SINGLE" to "单拍", "HDR+" to "HDR+", "SR2x" to "超清", "ULTRA" to "极致")
        if (modeTabViews.size != modes.size) {
            modeStrip.removeAllViews()
            modeTabViews.clear()
            modes.forEachIndexed { i, (key, label) ->
                val tv = TextView(this).apply {
                    text = label
                    contentDescription = "拍摄模式 $label"
                    maxLines = 1
                    isSingleLine = true
                    gravity = Gravity.CENTER
                    minHeight = dp(38)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
                    setPadding(dp(7), dp(4), dp(7), dp(4))
                    background = CameraTheme.roundedBg(this@MainActivity, Color.TRANSPARENT, 12f, Color.TRANSPARENT, 0.75f)
                    setOnClickListener { selectCaptureMode(key) }
                }
                modeTabViews.add(key to tv)
                modeStrip.addView(tv)
                if (i < modes.lastIndex) modeStrip.addView(CameraViews.hSpacer(this, 4))
            }
        }
        val strokePx = dpF(0.75f).toInt().coerceAtLeast(1)
        for ((key, tv) in modeTabViews) {
            val selected = prefs.captureMode == key
            val isUltraTab = key == "ULTRA"
            tv.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            tv.setTextColor(
                when {
                    selected && isUltraTab -> CameraTheme.ULTRA_GOLD
                    selected -> CameraTheme.ACCENT
                    isUltraTab -> Color.parseColor("#CCF2CA7B")
                    else -> CameraTheme.INK_MUTED
                }
            )
            (tv.background as? GradientDrawable)?.apply {
                setColor(if (selected && isUltraTab) CameraTheme.ULTRA_GOLD_SOFT else Color.TRANSPARENT)
                setStroke(strokePx, if (selected && isUltraTab) CameraTheme.ULTRA_GOLD_STROKE else Color.TRANSPARENT)
            }
        }
        if (::shutterRing.isInitialized) {
            shutterRing.setUltraAccent(prefs.captureMode == "ULTRA")
        }
        updateModeCaption()
    }

    private fun updateModeCaptionVisibility() {
        if (!::floatingModeCaptionBar.isInitialized) return
        val drawerOpen = filmExpanded || meteringExpanded || (::exposureDrawer.isInitialized && (exposureDrawer.evExpanded || exposureDrawer.manualExpanded))
        val showAdvisor = prefs.captureMode == "SINGLE" && sceneDrAdvisor.isActive()
        val show = (prefs.captureMode != "SINGLE" || showAdvisor) && !drawerOpen && !settingsOpen && shotUi.state.phase != ShotPhase.CAPTURING
        floatingModeCaptionBar.visibility = if (show) View.VISIBLE else View.GONE
    }

    private fun updateModeCaption() {
        if (!::floatingModeCaption.isInitialized) return
        val showAdvisor = prefs.captureMode == "SINGLE" && sceneDrAdvisor.isActive()
        if (showAdvisor) {
            val hint = sceneDrAdvisor.currentHint().ifEmpty { "大光比" }
            floatingModeCaption.text = "☀ $hint · 切 HDR+ ›"
            floatingModeCaption.minHeight = dp(44)
            floatingModeCaption.isClickable = true
            floatingModeCaption.isLongClickable = true
            floatingModeCaption.isFocusable = true
            floatingModeCaption.contentDescription = "检测到$hint，点击切换 HDR+"
            floatingModeCaption.setTextColor(CameraTheme.ACCENT)
            (floatingModeCaption.background as? GradientDrawable)?.apply {
                setColor(Color.parseColor("#CC1A150B"))
                setStroke(dpF(0.85f).toInt().coerceAtLeast(1), CameraTheme.ACCENT)
            }
            if (::floatingAdvisorDismissBtn.isInitialized) floatingAdvisorDismissBtn.visibility = View.VISIBLE
            updateModeCaptionVisibility()
            return
        }
        floatingModeCaption.minHeight = 0
        floatingModeCaption.isClickable = false
        floatingModeCaption.isLongClickable = false
        floatingModeCaption.isFocusable = false
        if (::floatingAdvisorDismissBtn.isInitialized) floatingAdvisorDismissBtn.visibility = View.GONE
        val lens = activeLens
        val n = cam.expectedBurstCount(prefs.captureMode)
        val baseW = lens?.rawSize?.width ?: 4096
        val baseH = lens?.rawSize?.height ?: 3072
        val (_, resZoom) = cam.computeZoomSplit(lens, digitalZoom)
        val cropW = baseW / resZoom.toDouble()
        val cropH = baseH / resZoom.toDouble()
        val srMp = Math.round(cropW * 2.0 * cropH * 2.0 / 1e6).toInt()
        val cropNote = if (resZoom > 1.05f) "（含裁切）" else ""
        val dngNote = if (prefs.saveRawDng) {
            String.format(Locale.US, " · DNG %.1fM", baseW.toDouble() * baseH.toDouble() / 1e6)
        } else ""
        val isUltra = prefs.captureMode == "ULTRA"
        val monoPro = isMonoProActiveNow()
        val monoTag = if (monoPro) " · 黑白高解析" else ""
        floatingModeCaption.text = when (prefs.captureMode) {
            "HDR+" -> "${n}帧 · 宽容度融合$monoTag · ~1.2s"
            "SR2x" -> "${n}帧 · 2×精修$monoTag · 约${srMp}M$cropNote$dngNote · 请稳持"
            "ULTRA" -> "${n}帧包围 · 约${srMp}M$cropNote$dngNote · ${if (monoPro) "4:4:4 亮度 HDR" else "4:4:4 RGB HDR"}"
            else -> ""
        }
        floatingModeCaption.setTextColor(if (isUltra) CameraTheme.ULTRA_GOLD else CameraTheme.INK_SUBTLE)
        (floatingModeCaption.background as? GradientDrawable)?.apply {
            setColor(Color.parseColor("#BC101114"))
            setStroke(
                dpF(if (isUltra) 0.75f else 0.5f).toInt().coerceAtLeast(1),
                if (isUltra) CameraTheme.ULTRA_GOLD_STROKE else CameraTheme.RIM
            )
        }
        updateModeCaptionVisibility()
    }

    private fun flipCamera() {
        if (shotUi.state.phase == ShotPhase.CAPTURING) return
        val cur = activeLens
        if (cur?.facing == CameraCharacteristics.LENS_FACING_FRONT) {
            val target = lastBackLens ?: backLenses.firstOrNull { it.label == "1×" } ?: backLenses.firstOrNull() ?: return
            flipBtn.animate().rotationBy(180f).setDuration(260L).setInterpolator(drawerInterp).start()
            switchOpticalLens(target, 1.0f, announce = true)
        } else {
            val fl = frontLens ?: run { showToast("未检测到前置 RAW 镜头"); return }
            lastBackLens = cur
            flipBtn.animate().rotationBy(180f).setDuration(260L).setInterpolator(drawerInterp).start()
            switchOpticalLens(fl, 1.0f, announce = true)
        }
    }

    // ---- Capture Flow ----

    private fun triggerCapture() {
        if (countdownRemaining > 0) {
            cancelCountdown()
            showToast("已取消倒计时")
            return
        }
        // T1-9 (v1.6.0): Guard tap-to-cancel strictly to multi-frame bursts or long exposures (>= 250 ms)
        // after >= 350 ms elapsed so rapid shutter tapping in SINGLE mode never accidentally cancels Shot #1!
        if (shotUi.state.phase == ShotPhase.CAPTURING) {
            val elapsedMs = android.os.SystemClock.elapsedRealtime() - activeCaptureStartMs
            if (!activeCaptureCancellable || elapsedMs < 350L) return
            shotUi.cancelActive()
            cam.cancelActiveCapture("已取消当前拍摄")
            if (::glPreview.isInitialized) glPreview.setEttrPausedForCapture(false)
            overlayView.setCaptureHoldPrompt(null)
            setShutterBusy(false, immediate = true)
            updateModeCaptionVisibility()
            showToast("已取消拍摄")
            scheduleIdleBaseline(resetKey = false)
            return
        }
        if (prefs.timerSeconds > 0) startCountdown(prefs.timerSeconds) else executeActualCapture()
    }

    private fun startCountdown(seconds: Int) {
        cancelCountdown()
        countdownRemaining = seconds
        overlayView.countdownNumber = countdownRemaining
        updateShutterLabel()
        shutterOuter.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        val step = object : Runnable {
            override fun run() {
                countdownRemaining -= 1
                if (countdownRemaining <= 0) {
                    countdownRemaining = 0
                    countdownRunnable = null
                    overlayView.countdownNumber = 0
                    updateShutterLabel()
                    executeActualCapture()
                } else {
                    overlayView.countdownNumber = countdownRemaining
                    shutterOuter.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    uiHandler.postDelayed(this, 1000L)
                }
            }
        }
        countdownRunnable = step
        uiHandler.postDelayed(step, 1000L)
    }

    private fun cancelCountdown() {
        countdownRunnable?.let { uiHandler.removeCallbacks(it) }
        countdownRunnable = null
        countdownRemaining = 0
        overlayView.countdownNumber = 0
        if (::shutterInner.isInitialized) updateShutterLabel()
    }

    private fun executeActualCapture() {
        if (shotUi.state.phase == ShotPhase.CAPTURING) return
        if (::diagHud.isInitialized) diagHud.cancelIdleBaseline(resumeOverlay = true)
        // Snapshot shot metadata at tap time so changing controls mid-burst never corrupts the toast/HUD.
        val shotMode = prefs.captureMode
        val shotLutName = prefs.lutName
        val shotDrtMode = prefs.drtMode
        val shotSaveDng = prefs.saveRawDng
        val shotWasHdr = prefs.enableUltraHdr
        val shotMonoProActive = isMonoProActiveFor(shotLutName)
        val shotLens = activeLens
        val shotBaseW = shotLens?.rawSize?.width ?: 4096
        val shotBaseH = shotLens?.rawSize?.height ?: 3072
        val (shotHalZ, shotResZ) = cam.computeZoomSplit(shotLens, digitalZoom)
        val expectedFrames = cam.expectedBurstCount(shotMode)

        // Auto-collapse open bottom drawers & cancel debounced pipeline prewarm when firing shutter!
        cancelPendingModePrewarm()
        collapseAllBottomDrawers()

        val (shotSeq, startedState) = shotUi.beginShot(expectedFrames)
        if (::glPreview.isInitialized) glPreview.setEttrPausedForCapture(true)
        val shotMonochromePreview = lutCatalog.isLutStrictlyAchromatic(shotLutName)
        val shotRotDeg = currentUiDeg
        shutterOuter.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        val mExpMs = if (isManualExpActive() && prefs.manualShutterIdx > 0) {
            CameraTheme.SHUTTER_STOPS_NS.getOrElse(prefs.manualShutterIdx) { 0L } / 1_000_000L
        } else 0L
        activeCaptureStartMs = android.os.SystemClock.elapsedRealtime()
        activeCaptureCancellable = (expectedFrames > 1 || mExpMs >= 250L)

        val liveExpMs = maxOf(
            mExpMs,
            ((cam.getLastPaeSolution()?.shutterNs ?: cam.getLastExposureNs()) / 1_000_000L).coerceIn(16L, 250L)
        )
        val perFrameMs = maxOf(liveExpMs, 34L)
        val estSweepMs = when (shotMode) {
            "ULTRA", "SR2x", "HDR+" -> (perFrameMs * expectedFrames + 180L).coerceIn(320L, 6000L)
            else -> if (mExpMs >= 250L) mExpMs else 0L
        }
        setShutterBusy(true, 0, startedState.burstTotal, estSweepMs, awaitingStart = true)
        updateModeCaptionVisibility()
        // Two-stage capture choreography: ThumbProgressRingView stays quiet during sensor capture
        // and starts spinning strictly when post-capture develop begins in onFramesCaptured(true)!
        updateThumbPendingRing(startedState.developingCount, isUltra = startedState.developingHasUltra)
        val initialHoldPrompt = when {
            expectedFrames > 1 -> "请稳持 · ${expectedFrames}帧"
            mExpMs >= 250L -> "长曝光稳持中"
            else -> null
        }
        if (initialHoldPrompt != null) {
            overlayView.setCaptureHoldPrompt(initialHoldPrompt, isUltra = shotMode == "ULTRA")
        }

        val isSrMode = shotMode == "SR2x" || shotMode == "ULTRA"
        val recipe = buildDevelopRecipeJson(
            drtMode = shotDrtMode,
            captureMode = shotMode,
            enableUltraHdr = shotWasHdr || shotMode == "ULTRA",
            enableSuperRes2x = isSrMode,
            digitalZoom = shotResZ,
            lutName = shotLutName,
            monoProActive = shotMonoProActive
        )

        val thermalDrop = (shotMode == "ULTRA" && expectedFrames < 10) ||
            ((shotMode == "SR2x" || shotMode == "HDR+") && expectedFrames < 6 && prefs.hdrBurstPref != 1)
        if (thermalDrop) {
            showToast("温控降帧 · 本次采集 ${expectedFrames} 帧", 1800L)
        } else if (prefs.autoEttrEnabled && !isManualExpActive() && shotMode == "SINGLE") {
            cam.getLastPaeSolution()?.takeIf { it.ettrActive && abs(it.ettrShiftEv) >= 0.1f }?.let {
                val hint = if (it.ettrShiftEv < 0f) "压高光防过曝" else "向右提亮降噪"
                showToast(String.format(Locale.US, "ETTR %+.1fEV · %s", it.ettrShiftEv, hint), 1800L)
            }
        }
        @Suppress("UNUSED_VARIABLE")
        val _shotHalZUnused = shotHalZ

        var singleFlashFired = false
        var showedInstantPreview = false
        cam.captureMode(
            shotMode,
            recipe,
            shotSaveDng,
            useHeic10Bit = prefs.useHeic10Bit && shotMode == "SINGLE",
            onFramesProgress = { done, total ->
                shotUi.updateBurstProgress(shotSeq, done, total)?.let { st ->
                    setShutterBusy(true, st.burstDone, st.burstTotal, estSweepMs)
                }
            },
            onFramesCaptured = { ok ->
                runOnUiThread {
                    val afterCap = shotUi.onFramesCaptured(shotSeq, ok, isUltra = shotMode == "ULTRA")
                    if (afterCap != null) {
                        if (::glPreview.isInitialized) glPreview.setEttrPausedForCapture(false)
                        overlayView.setCaptureHoldPrompt(null)
                        updateThumbPendingRing(afterCap.developingCount, isUltra = afterCap.developingHasUltra)
                        if (ok) {
                            if (!singleFlashFired) {
                                overlayView.triggerFlash()
                            }
                            shutterOuter.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
                            // Instant <0.1ms preview thumbnail (monochrome & rotation matched) while develop runs!
                            if (shotUi.tryClaimInstantPreview(shotSeq)) {
                                glPreview.grabInstantPreviewBitmap(
                                    monochrome = shotMonochromePreview,
                                    deviceRotationDeg = shotRotDeg
                                )?.let { previewBmp ->
                                    showedInstantPreview = true
                                    thumbView.setImageBitmap(previewBmp)
                                    thumbView.alpha = 0.78f
                                    if (::thumbPlaceholder.isInitialized) thumbPlaceholder.visibility = View.GONE
                                    if (::thumbHdrBadge.isInitialized) thumbHdrBadge.visibility = View.GONE
                                }
                            }
                        }
                        setShutterBusy(false, immediate = !ok)
                        updateModeCaptionVisibility()
                    }
                }
            },
            onAfWaiting = {
                if (shotUi.state.phase == ShotPhase.CAPTURING && shotUi.state.activeSeq == shotSeq) {
                    overlayView.setCaptureHoldPrompt("对焦中...", isUltra = false)
                }
            },
            onCaptureStartedUi = {
                if (shotUi.state.phase == ShotPhase.CAPTURING && shotUi.state.activeSeq == shotSeq) {
                    shutterRing.onCaptureStarted(estSweepMs)
                    overlayView.setCaptureHoldPrompt(initialHoldPrompt, isUltra = shotMode == "ULTRA")
                    if (expectedFrames == 1 && !singleFlashFired) {
                        singleFlashFired = true
                        overlayView.triggerFlash()
                    }
                }
            }
        ) { outcome ->
            val parsed = shotUi.parseOutcome(outcome, lutCatalog.displayNameOf(shotLutName), shotDrtMode, shotMode)
            if (parsed.cctK > 0) lastCctK = parsed.cctK
            val uri = outcome.jpgUri
            if (parsed.ok && uri != null) {
                fun formatShotToast(bw: Int, bh: Int): String = if (isSrMode) {
                    val modeZh = if (shotMode == "ULTRA") "极致" else "超清"
                    val mpStr = if (bw > 0 && bh > 0) String.format(Locale.US, "%.1f", bw.toDouble() * bh.toDouble() / 1e6) else ""
                    val cropExpectedPx = (shotBaseW.toDouble() * shotBaseH.toDouble()) / (shotResZ.toDouble() * shotResZ.toDouble())
                    val fellBack1x = bw > 0 && bh > 0 && (bw.toDouble() * bh.toDouble()) < cropExpectedPx * 2.2
                    when {
                        parsed.framesMerged <= 1 -> "已保存（已回退单帧${if (mpStr.isNotEmpty()) " ${mpStr}M" else ""}）"
                        fellBack1x -> "已保存（已回退${if (mpStr.isNotEmpty()) " ${mpStr}M" else ""} 多帧）"
                        outcome.dngUri != null -> "已保存 RAW+JPG $modeZh${if (mpStr.isNotEmpty()) " ${mpStr}M" else ""} · ${parsed.totMs}ms"
                        else -> "已保存 $modeZh${if (mpStr.isNotEmpty()) " ${mpStr}M" else ""} · ${parsed.totMs}ms"
                    }
                } else parsed.toastMsg

                if (!isSrMode || (parsed.outW > 0 && parsed.outH > 0)) {
                    // Immediate UI completion using Rust out_w/out_h; decode crisp thumbnail asynchronously!
                    val toast = formatShotToast(parsed.outW, parsed.outH)
                    finishShotUi(
                        shotSeq, outcome, true, toast, parsed.hudSummary, parsed.badge, null,
                        isBurstShot = shotMode != "SINGLE", showedInstantPreview = showedInstantPreview,
                        thumbAsyncPending = true
                    )
                    runIo {
                        val (bmp, _, _) = decodeThumbAndBounds(uri)
                        runOnUiThread {
                            if (!isDestroyed && !isFinishing &&
                                shotUi.state.lastLoadedShotSeq == shotSeq &&
                                shotUi.state.lastPreviewShotSeq <= shotSeq
                            ) {
                                thumbView.alpha = 1f
                                if (bmp != null) {
                                    thumbView.setImageBitmap(bmp)
                                    if (::thumbPlaceholder.isInitialized) thumbPlaceholder.visibility = View.GONE
                                    thumbView.scaleX = 0.90f
                                    thumbView.scaleY = 0.90f
                                    thumbView.animate().scaleX(1f).scaleY(1f).setDuration(150L).setInterpolator(drawerInterp).start()
                                }
                            } else if (bmp != null && !bmp.isRecycled) {
                                bmp.recycle()
                            }
                        }
                    }
                } else {
                    // Fallback if out_w/out_h absent: single ioExec pass reads bounds + thumbnail together.
                    runIo {
                        val (bmp, bw, bh) = decodeThumbAndBounds(uri)
                        finishShotUi(
                            shotSeq, outcome, parsed.ok, formatShotToast(bw, bh), parsed.hudSummary, parsed.badge, bmp,
                            isBurstShot = shotMode != "SINGLE", showedInstantPreview = showedInstantPreview
                        )
                    }
                }
            } else {
                finishShotUi(
                    shotSeq, outcome, parsed.ok, parsed.toastMsg, parsed.hudSummary, parsed.badge, null,
                    admissionBusy = parsed.admissionBusy, cancelled = parsed.cancelled,
                    isBurstShot = shotMode != "SINGLE", showedInstantPreview = showedInstantPreview
                )
            }
        }
    }

    private fun finishShotUi(
        shotSeq: Int,
        outcome: CaptureOutcome,
        ok: Boolean,
        toastMsg: String,
        hudSummary: String,
        badge: String,
        bmp: Bitmap?,
        admissionBusy: Boolean = false,
        cancelled: Boolean = false,
        isBurstShot: Boolean = false,
        showedInstantPreview: Boolean = false,
        thumbAsyncPending: Boolean = false
    ) {
        runOnUiThread {
            if (isDestroyed || isFinishing) {
                if (bmp != null && !bmp.isRecycled) bmp.recycle()
                return@runOnUiThread
            }
            val wasUserCancelled = shotUi.consumeUserCancelled(shotSeq)
            val (shouldApplyThumb, st) = shotUi.finishShot(shotSeq, outcome.jpgUri, badge)
            updateThumbPendingRing(st.developingCount, isUltra = st.developingHasUltra)
            if (ok) {
                val h = if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.VIRTUAL_KEY
                shutterOuter.performHapticFeedback(h)
            } else if (!admissionBusy && !cancelled) {
                val h = if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.REJECT else HapticFeedbackConstants.LONG_PRESS
                shutterOuter.performHapticFeedback(h)
            }
            if (shouldApplyThumb) {
                if (!thumbAsyncPending || bmp != null) thumbView.alpha = 1f
                if (bmp != null) {
                    thumbView.setImageBitmap(bmp)
                    if (::thumbPlaceholder.isInitialized) thumbPlaceholder.visibility = View.GONE
                    thumbView.scaleX = 0.84f
                    thumbView.scaleY = 0.84f
                    thumbView.animate().scaleX(1f).scaleY(1f).setDuration(160L).setInterpolator(drawerInterp).start()
                }
                applyThumbBadge(st.lastBadge)
            } else if (bmp != null && !bmp.isRecycled) {
                bmp.recycle()
            } else if (!ok) {
                thumbView.alpha = 1f
                if (showedInstantPreview && shotSeq >= st.lastLoadedShotSeq) {
                    applyThumbBadge(st.lastBadge)
                    val prevUri = st.lastPhotoUri
                    if (prevUri != null) {
                        val restoreSeq = st.lastLoadedShotSeq
                        runIo {
                            val (prevBmp, _, _) = decodeThumbAndBounds(prevUri)
                            runOnUiThread {
                                if (!isDestroyed && !isFinishing && prevBmp != null && shotUi.state.lastLoadedShotSeq == restoreSeq) {
                                    thumbView.setImageBitmap(prevBmp)
                                    thumbView.alpha = 1f
                                } else if (prevBmp != null && !prevBmp.isRecycled) {
                                    prevBmp.recycle()
                                }
                            }
                        }
                    } else {
                        thumbView.setImageDrawable(null)
                        if (::thumbPlaceholder.isInitialized) thumbPlaceholder.visibility = View.VISIBLE
                    }
                }
            }
            if (st.phase == ShotPhase.IDLE) {
                if (::glPreview.isInitialized) glPreview.setEttrPausedForCapture(false)
                overlayView.setCaptureHoldPrompt(null)
                setShutterBusy(false, immediate = !ok)
                updateModeCaptionVisibility()
            }
            if (st.pendingSaves == 0) {
                if (!isResumed) {
                    runDiag {
                        if (isResumed || shotUi.state.pendingSaves != 0 || autoTuneInFlight.get()) return@runDiag
                        UiDispatch.safeCall("RawstockMain", "trimBufsBg") { cam.trimMemoryBuffers() }
                        UiDispatch.safeCall("RawstockMain", "trimGpuBg") { NativeBridge.trimGpuMemory() }
                        UiDispatch.safeCall("RawstockMain", "purgeNativeHeapBg") { NativeBridge.purgeNativeHeap() }
                    }
                } else {
                    if (isBurstShot) {
                        runDiag {
                            if (shotUi.state.pendingSaves == 0 && !autoTuneInFlight.get()) {
                                UiDispatch.safeCall("RawstockMain", "purgeNativeHeapBurst") { NativeBridge.purgeNativeHeap() }
                            }
                        }
                    }
                    // IdleLifecycleStateMachine owns non-retriggering +3.5s/+7.5s/+10s/+12s progression.
                    scheduleIdleBaseline(resetKey = false)
                }
            }
            diagHud.lastTimingText = hudSummary
            if (!(cancelled && wasUserCancelled)) {
                val finalToast = if (st.pendingSaves > 0) "$toastMsg · 队列 ${st.pendingSaves}" else toastMsg
                showToast(finalToast)
            }
            refreshHud()
        }
    }

    private fun decodeThumbAndBounds(uri: Uri): Triple<Bitmap?, Int, Int> {
        var outW = 0
        var outH = 0
        return try {
            if (Build.VERSION.SDK_INT >= 28) {
                val src = android.graphics.ImageDecoder.createSource(contentResolver, uri)
                val bmp = android.graphics.ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                    outW = info.size.width
                    outH = info.size.height
                    decoder.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
                    val maxDim = maxOf(outW, outH)
                    if (maxDim > 160) {
                        val scale = 160f / maxDim.toFloat()
                        decoder.setTargetSize(
                            (outW * scale).toInt().coerceAtLeast(1),
                            (outH * scale).toInt().coerceAtLeast(1)
                        )
                    }
                }
                Triple(bmp, outW, outH)
            } else {
                val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
                outW = opts.outWidth
                outH = opts.outHeight
                val sample = (maxOf(outW, outH) / 160).coerceAtLeast(1)
                val rawBmp = contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
                } ?: return Triple(null, outW, outH)
                val deg = try {
                    contentResolver.openInputStream(uri)?.use { ins ->
                        when (ExifInterface(ins).getAttributeInt(
                            ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                        )) {
                            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                            else -> 0f
                        }
                    } ?: 0f
                } catch (_: Exception) { 0f }
                val bmp = if (deg != 0f) {
                    val rot = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, Matrix().apply { postRotate(deg) }, true)
                    if (rot !== rawBmp) rawBmp.recycle()
                    rot
                } else rawBmp
                Triple(bmp, outW, outH)
            }
        } catch (_: Exception) {
            Triple(null, outW, outH)
        }
    }

    private fun loadThumbnailAsync(uri: Uri, isColdBoot: Boolean = false) {
        runIo {
            val (bmp, _, _) = decodeThumbAndBounds(uri)
            if (bmp == null) return@runIo
            val coldBadge = if (isColdBoot) {
                val mime = try { contentResolver.getType(uri) } catch (_: Throwable) { null }
                val isHeic = mime.equals("image/heic", ignoreCase = true) ||
                    mime.equals("image/heif", ignoreCase = true) ||
                    uri.toString().endsWith(".heic", ignoreCase = true) ||
                    uri.toString().endsWith(".heif", ignoreCase = true)
                if (isHeic) "HEIC" else ""
            } else ""
            runOnUiThread {
                if (isDestroyed || isFinishing || (isColdBoot && !shotUi.canApplyColdBootThumb())) {
                    if (!bmp.isRecycled) bmp.recycle()
                    return@runOnUiThread
                }
                if (isColdBoot) {
                    shotUi.applyColdBootThumb(uri, coldBadge)
                    if (coldBadge.isNotEmpty()) applyThumbBadge(coldBadge)
                }
                thumbView.setImageBitmap(bmp)
                if (::thumbPlaceholder.isInitialized) thumbPlaceholder.visibility = View.GONE
            }
        }
    }

    private fun openLastPhotoInGallery() {
        val st = shotUi.state
        if (st.pendingSaves > 0) {
            if (st.lastPhotoUri == null) {
                showToast("最新照片显影中…")
                return
            }
            val nowMs = android.os.SystemClock.elapsedRealtime()
            if (nowMs - lastPendingThumbTapMs > 2500L) {
                lastPendingThumbTapMs = nowMs
                showToast("最新照片显影中…（再点一次查看上一张）")
                return
            }
            lastPendingThumbTapMs = 0L
        }
        val uri = st.lastPhotoUri ?: run { showToast("暂无照片"); return }
        GalleryLauncher.openPhotoUri(this, uri) { err -> showToast(err) }
    }

    // ---- Profiler & HUD ----

    private fun applyProfilerMode() {
        val m = prefs.profilerMode
        if (::profiler.isInitialized) profiler.setMode(m)
        if (::glPreview.isInitialized) glPreview.setProfileEnabled(m != HardwareProfiler.MODE_OFF)
        if (engineInitialized) {
            try { NativeBridge.setProfilerEnabled(m != HardwareProfiler.MODE_OFF) } catch (_: Throwable) {}
        }
        if (::diagHud.isInitialized && ::profilerOverlay.isInitialized) {
            diagHud.syncOverlayVisibility()
        }
        scheduleIdleBaseline(resetKey = true)
    }

    // ---- Modal, Toast & Back ----

    private fun toggleSettingsPanel(open: Boolean) {
        settingsOpen = open
        if (::cam.isInitialized) cam.setSettingsOverlayOpen(open)
        if (open) {
            resetCompareState()
            setFilmExpanded(false)
            setMeteringExpanded(false)
            if (::overlayView.isInitialized) overlayView.setSubjectBoxes(emptyList())
        }
        rebindAccelBatchRate(prefs.levelOn && !open)
        if (::glPreview.isInitialized) glPreview.setEttrPausedForOverlay(open)
        settingsSheet.setOpen(open)
        syncFloatingDrawerVisibility()
        if (::diagHud.isInitialized) {
            if (open) diagHud.cancelIdleBaseline() else diagHud.scheduleIdleBaseline(resetKey = false)
            if (::profilerOverlay.isInitialized) diagHud.syncOverlayVisibility()
        }
        CameraViews.stylePillChip(this, settingsTopPill, open)
        positionToastPill()
        syncBackCallback()
    }

    private fun positionToastPill() {
        if (!::toastPill.isInitialized) return
        val lp = toastPill.layoutParams as? FrameLayout.LayoutParams ?: return
        val wantGravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
        val overlayBot = if (::floatingTopOverlay.isInitialized && floatingTopOverlay.bottom > 0) {
            val maxSafe = resources.displayMetrics.heightPixels / 2
            floatingTopOverlay.bottom.coerceAtMost(maxSafe.coerceAtLeast(topInsetPx + dp(240)))
        } else {
            topStack.bottom.takeIf { it > 0 } ?: (topInsetPx + dp(96))
        }
        val wantTop = if (settingsOpen) topInsetPx + dp(12) else overlayBot + dp(6)
        val wantBot = 0
        if (lp.gravity != wantGravity || lp.topMargin != wantTop || lp.bottomMargin != wantBot) {
            lp.gravity = wantGravity
            lp.topMargin = wantTop
            lp.bottomMargin = wantBot
            toastPill.post { toastPill.requestLayout() }
        }
    }

    private fun showToast(msg: String, durationMs: Long = 2200L) {
        uiHandler.removeCallbacks(hideToastRunnable)
        positionToastPill()
        toastPill.text = msg
        toastPill.visibility = View.VISIBLE
        toastPill.animate().cancel()
        toastPill.alpha = 1f
        uiHandler.postDelayed(hideToastRunnable, durationMs.coerceIn(1000L, 6000L))
    }

    private fun handleOverlayBack(): Boolean = when {
        settingsOpen -> { toggleSettingsPanel(false); true }
        filmExpanded -> { setFilmExpanded(false); true }
        meteringExpanded -> { setMeteringExpanded(false); true }
        ::exposureDrawer.isInitialized && exposureDrawer.collapseAll() -> true
        else -> false
    }

    private fun syncBackCallback() {
        if (Build.VERSION.SDK_INT >= 33) {
            val want = settingsOpen || filmExpanded || meteringExpanded || (::exposureDrawer.isInitialized && (exposureDrawer.manualExpanded || exposureDrawer.evExpanded))
            val current = backCallback as? android.window.OnBackInvokedCallback
            if (want && current == null) {
                val cb = android.window.OnBackInvokedCallback { handleOverlayBack() }
                onBackInvokedDispatcher.registerOnBackInvokedCallback(
                    android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, cb
                )
                backCallback = cb
            } else if (!want && current != null) {
                onBackInvokedDispatcher.unregisterOnBackInvokedCallback(current)
                backCallback = null
            }
        }
    }

    @Deprecated("Deprecated in Java")
    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        if (!handleOverlayBack()) super.onBackPressed()
    }

    // ---- Activity Results & Permissions ----

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        if (requestCode == REQ_OPEN_CUBE) {
            val wasMono = isMonoProActiveNow()
            runEngine {
                val title = queryDisplayName(uri) ?: "自定义滤镜"
                val res = lutCatalog.importUserCube(contentResolver, uri, title, filesDir, glPreview)
                runOnUiThread {
                    if (res.ok) {
                        resetCompareState()
                        activeLutIdx = res.activeIdx
                        prefs = prefs.copy(lutName = res.activeName, brandFilter = "我的")
                        savePrefs()
                        val nowMono = isMonoProActiveNow()
                        rebuildBrandStrip()
                        rebuildLutStrip()
                        updateFilmTogglePill()
                        updateComparePill()
                        syncHdrControls()
                        refreshHud()
                        scheduleModePipelinePrewarm()
                        val dnNote = if (wasMono != nowMono && prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                            if (nowMono) "（黑白颗粒降噪：${denoiseBadge(prefs.monoDenoiseLevel)}）"
                            else "（已恢复彩色降噪：${denoiseBadge(prefs.denoiseLevel)}）"
                        } else ""
                        showToast("已导入滤镜：${res.displayTitle}$dnNote")
                    } else if (res.errorMsg != null) {
                        showToast(res.errorMsg)
                    }
                }
            }
        } else if (requestCode == REQ_IMPORT_LUT_FOLDER) {
            val wasMono = isMonoProActiveNow()
            runEngine {
                val res = lutCatalog.importUserCubeFolder(contentResolver, uri, filesDir, glPreview)
                runOnUiThread {
                    if (res.importedCount > 0) {
                        if (res.activeIdx >= 0) {
                            resetCompareState()
                            activeLutIdx = res.activeIdx
                            prefs = prefs.copy(lutName = res.activeName, brandFilter = "我的")
                            savePrefs()
                        }
                        val nowMono = isMonoProActiveNow()
                        rebuildBrandStrip()
                        rebuildLutStrip()
                        updateFilmTogglePill()
                        updateComparePill()
                        syncHdrControls()
                        refreshHud()
                        scheduleModePipelinePrewarm()
                        val skipNote = if (res.skippedCount > 0) "（跳过 ${res.skippedCount} 个）" else ""
                        val dnNote = if (wasMono != nowMono && prefs.monoDenoiseLevel != prefs.denoiseLevel) {
                            if (nowMono) "，黑白颗粒降噪：${denoiseBadge(prefs.monoDenoiseLevel)}"
                            else "，已恢复彩色降噪：${denoiseBadge(prefs.denoiseLevel)}"
                        } else ""
                        showToast("已批量导入 ${res.importedCount} 个滤镜$skipNote$dnNote")
                    } else if (res.errorMsg != null) {
                        showToast(res.errorMsg)
                    }
                }
            }
        } else if (requestCode == REQ_OPEN_CAL) {
            val lensId = activeLens?.logicalId ?: return
            runEngine {
                val ok = try {
                    val maxCalBytes = 4 * 1024 * 1024
                    val txt = contentResolver.openInputStream(uri)?.use { stream ->
                        val buf = java.io.ByteArrayOutputStream()
                        val chunk = ByteArray(8192)
                        var total = 0
                        while (true) {
                            val n = stream.read(chunk)
                            if (n <= 0) break
                            total += n
                            if (total > maxCalBytes) throw IllegalArgumentException("校色文件过大 (>4MB)")
                            buf.write(chunk, 0, n)
                        }
                        buf.toString(Charsets.UTF_8.name())
                    } ?: ""
                    txt.isNotEmpty() && NativeBridge.loadCalibrationJson(lensId, txt)
                } catch (_: Exception) { false }
                runOnUiThread { showToast(if (ok) "已加载镜头 $lensId 校色档" else "无效的校色 JSON") }
            }
        } else if (requestCode == REQ_CLEAN_PROFILE_DIR) {
            if (!ProfileDirMaintainer.isValidRawstockTreeUri(uri)) {
                showToast("请选择 Documents/Rawstock 目录")
                return
            }
            val flags = Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            try { contentResolver.takePersistableUriPermission(uri, flags) } catch (_: Throwable) {}
            ProfileDirMaintainer.savePersistedSafTree(applicationContext, uri)
            runDiag {
                val (delCnt, renCnt) = ProfileDirMaintainer.cleanViaSafTree(
                    applicationContext,
                    uri,
                    keepFreshCrash = false,
                    purgeAll = false,
                    forcePurgeCrashes = true
                )
                val health = ProfileDirMaintainer.inspectDirHealth(applicationContext)
                cachedDirHealth = health
                runOnUiThread {
                    if (isDestroyed || isFinishing) return@runOnUiThread
                    settingsSheet.sync()
                    val kb = health.totalBytes / 1024L
                    showToast("目录清理完成：删除 $delCnt 个残留，重命名 $renCnt 个文件，当前 ${health.totalFiles} 个文件 (${kb} KB)")
                }
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? = try {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0)?.replace(Regex("(?i)\\.cube$"), "") else null
        }
    } catch (_: Exception) { null }

    private fun showPermissionRecoveryOverlay() {
        val permanentlyDenied = !shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)
        showCameraStateOverlay(
            title = "需要相机权限",
            message = if (permanentlyDenied) "请在系统应用设置中开启相机权限，以便使用零拷贝取景与 RAW 拍摄"
            else "Rawstock 需要访问相机以提供零拷贝取景与 RAW 计算摄影",
            btnText = if (permanentlyDenied) "前往系统设置" else "授予相机权限"
        ) {
            if (permanentlyDenied) {
                try {
                    startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))
                } catch (_: Exception) {
                    showToast("请前往系统设置手动开启相机权限")
                }
            } else {
                requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAM)
            }
        }
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, res: IntArray) {
        super.onRequestPermissionsResult(code, perms, res)
        if (code == REQ_CAM && res.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            hideCameraStateOverlay()
            ensurePermissionAndFastOpen()
        } else {
            cameraOpenedOnce = true
            showPermissionRecoveryOverlay()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::orientCtrl.isInitialized) orientCtrl.shutdown()
        if (::diagHud.isInitialized) {
            diagHud.stopOverlayLoop()
            diagHud.cancelIdleBaseline()
        }
        if (Build.VERSION.SDK_INT >= 33) {
            (backCallback as? android.window.OnBackInvokedCallback)?.let {
                onBackInvokedDispatcher.unregisterOnBackInvokedCallback(it)
            }
            backCallback = null
        }
        uiHandler.removeCallbacksAndMessages(null)
        try { autoTuneDialog?.dismiss() } catch (_: Throwable) {}
        autoTuneDialog = null
        if (::toastPill.isInitialized) toastPill.animate().cancel()
        if (::exposureDrawer.isInitialized) exposureDrawer.dispose()
        if (::glPreview.isInitialized) glPreview.setProfileEnabled(false)
        if (!isChangingConfigurations) {
            try { NativeBridge.setProfilerEnabled(false) } catch (_: Throwable) {}
        }
        if (::profiler.isInitialized) profiler.shutdown()
        HeicHwEncoder.releaseWarmCodec()
        cam.shutdown()
        glPreview.shutdown()
        engineExec.shutdown()
        ioExec.shutdown()
        diagExec.shutdown()
    }

    private fun runIo(block: () -> Unit) = UiDispatch.runIoSafe(ioExec, "RawstockMain", "io", block)
    private fun runEngine(block: () -> Unit) = UiDispatch.runIoSafe(engineExec, "RawstockMain", "engine", block)
    private fun runDiag(block: () -> Unit) = UiDispatch.runIoSafe(diagExec, "RawstockMain", "diag", block)
    private fun dp(v: Int): Int = CameraTheme.dp(this, v)
    private fun dpF(v: Float): Float = CameraTheme.dpF(this, v)
}
