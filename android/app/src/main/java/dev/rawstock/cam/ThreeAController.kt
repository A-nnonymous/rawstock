package dev.rawstock.cam

import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.RggbChannelVector
import android.os.Build
import android.os.Handler
import android.os.SystemClock
import android.util.Range
import android.util.Rational
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

internal enum class ThreeAPhase { PREVIEW, WAITING_AF_LOCK, CAPTURING, DRAINING }

/**
 * Owns CAM-01 pre-capture AF convergence & lock lifecycle, T1-7 hardware flicker detection +
 * manual 50/60Hz override, T1-8 M-mode consistency / cold-start Kelvin CCM / spot-metering
 * preservation / proportional HIGHLIGHT metering, and T1-9 ISZ zoom-ratio feedback.
 *
 * Strictly confined to the `rawstock-cam2` HandlerThread.
 */
internal class ThreeAController(
    private val state: CameraStateStore,
    private val lensRegistry: LensRegistry,
    private val sessionCfg: SessionConfigurator,
    private val handler: Handler,
    private val mainHandler: Handler,
    private val onTapAfResult: (Boolean) -> Unit,
    private val onAeAfLockChanged: (Boolean) -> Unit,
    private val onResidualZoomChanged: (Float) -> Unit,
    private val computeZoomSplit: (LensInfo?, Float) -> Pair<Float, Float>,
    private val requestRepeatingRefresh: (forceSubmit: Boolean) -> Unit
) {
    private companion object {
        const val TAG = "RawstockThreeA"
        const val AF_WAIT_ORDINARY_MS = 350L
        const val AF_WAIT_HARD_CEILING_MS = 600L
        const val TAP_AF_RESET_MS = 5000L
        const val FLICKER_STABLE_COUNT = 5
    }

    var phase: ThreeAPhase = ThreeAPhase.PREVIEW
        private set

    // Tagged AF trigger tracking (avoids matching stale pre-trigger preview results).
    private val afOpGen = AtomicLong(0L)
    private var tapAfOpId: Long = 0L
    private var tapAfStartFrameNumber: Long = Long.MAX_VALUE
    private var awaitingTapAfSettle = false
    private var tapAfTriggeredMs = 0L
    private var lastTapAfResetMs = 0L
    private var tapAfLockedModeActive = false
    private var lastAfFromAutoLock = false

    // Pre-capture AF convergence wait (`CAM-01`)
    private var preCapOpId: Long = 0L
    private var preCapStartFrameNumber: Long = Long.MAX_VALUE
    private var preCapStartMs: Long = 0L
    private var preCapShotId: Long = -1L
    private var preCapFocusPriority: Boolean = true
    private var preCapCallback: ((waitMs: Long, converged: Boolean) -> Unit)? = null
    private var preCapTimeoutRunnable: Runnable? = null
    private var preCapWaitingUiRunnable: Runnable? = null
    private var temporaryCaptureAfLockAuto = false
    private var temporaryCaptureAfLockCaf = false
    private var inlineCafLockPending = false
    private var watchPassiveConvergence = false
    private var watchPassiveIsBurst = false

    var lastAfState: Int = CaptureResult.CONTROL_AF_STATE_INACTIVE
        private set
    var lastAfStartState: Int = CaptureResult.CONTROL_AF_STATE_INACTIVE
        private set
    var lastAfLockPath: String = "NONE"
        private set

    fun consumeInlineCafLockTrigger(): Boolean {
        val pending = inlineCafLockPending
        inlineCafLockPending = false
        return pending
    }

    fun afStateName(st: Int): String = when (st) {
        CaptureResult.CONTROL_AF_STATE_INACTIVE -> "INACTIVE"
        CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN -> "PASSIVE_SCAN"
        CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED -> "PASSIVE_FOCUSED"
        CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN -> "ACTIVE_SCAN"
        CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED -> "FOCUSED_LOCKED"
        CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED -> "NOT_FOCUSED_LOCKED"
        CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED -> "PASSIVE_UNFOCUSED"
        else -> "STATE_$st"
    }

    // Spot/tap metering state
    var lastTapSensorCenter: Pair<Float, Float>? = null
    var subjectOwnsRegions: Boolean = false
    private var focusResetRunnable: Runnable? = null
    private var deferredFocusResetAfterCapture = false

    // Flicker state (`T1-7`)
    private var pendingFlickerHz = 0
    private var pendingFlickerStreak = 0

    // Manual Kelvin same-lens cache (`T1-8`)
    private var cachedManualWbKey = ""
    private var cachedManualWbGains: RggbChannelVector? = null
    private var cachedManualWbTransform: ColorSpaceTransform? = null
    private var lastColorTransformLensId: String = ""

    // Proportional HIGHLIGHT trim (`T1-8`)
    private var lastHighlightTrimMs = 0L
    private var lastReportedZoomHal = -1.0f

    fun isBusyForInteractiveReconfig(): Boolean = phase != ThreeAPhase.PREVIEW

    fun onLensOrSessionReset(lens: LensInfo?) {
        cancelPreCaptureAf(invokeCallback = false)
        cancelFocusResetTimer()
        awaitingTapAfSettle = false
        tapAfLockedModeActive = false
        lastAfFromAutoLock = false
        lastTapAfResetMs = 0L
        temporaryCaptureAfLockAuto = false
        temporaryCaptureAfLockCaf = false
        inlineCafLockPending = false
        watchPassiveConvergence = false
        watchPassiveIsBurst = false
        deferredFocusResetAfterCapture = false
        lastAfState = CaptureResult.CONTROL_AF_STATE_INACTIVE
        lastAfStartState = CaptureResult.CONTROL_AF_STATE_INACTIVE
        lastAfLockPath = "NONE"
        pendingFlickerHz = 0
        pendingFlickerStreak = 0
        state.detectedFlickerHz = 0
        lastTapSensorCenter = null
        subjectOwnsRegions = false
        state.hasTapAeRegion = false
        state.activeAfRects = null
        state.highlightAeStepOffset = 0
        lastHighlightTrimMs = 0L
        lastReportedZoomHal = -1.0f
        state.actualHalZoom = 1.0f
        if (lens?.logicalId != lastColorTransformLensId) {
            cachedManualWbKey = ""
            cachedManualWbGains = null
            cachedManualWbTransform = null
            lastColorTransformLensId = lens?.logicalId ?: ""
        }
        state.activeAeRects = lens?.let { computeBaseAeRegions(it, null) }
        phase = ThreeAPhase.PREVIEW
    }

    fun markColorTransformLens(lensId: String) {
        lastColorTransformLensId = lensId
    }

    fun effectiveMainsHz(): Int = when (state.antiBandingPref) {
        AntiBandingPref.HZ_50 -> 50
        AntiBandingPref.HZ_60 -> 60
        AntiBandingPref.AUTO -> when (state.detectedFlickerHz) {
            50 -> 50
            60 -> 60
            else -> ProgramAeSolver.mainsHzForLocale()
        }
    }

    fun resolveAntibandingRequestMode(lens: LensInfo): Int {
        val ch = lensRegistry.getCharacteristics(lens.logicalId)
        val avail = ch?.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES) ?: IntArray(0)
        fun pick(vararg preferred: Int): Int {
            for (m in preferred) {
                if (avail.isEmpty() || avail.contains(m)) return m
            }
            return avail.firstOrNull() ?: CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
        }
        return when (state.antiBandingPref) {
            AntiBandingPref.HZ_50 -> pick(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_50HZ,
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
            AntiBandingPref.HZ_60 -> pick(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_60HZ,
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
            AntiBandingPref.AUTO -> when (state.detectedFlickerHz) {
                50 -> pick(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_50HZ, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO)
                60 -> pick(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_60HZ, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO)
                else -> pick(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_50HZ, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_60HZ)
            }
        }
    }

    /** Computes AE regions for EVALUATIVE / CENTER_WEIGHTED / SPOT / AVERAGE / HIGHLIGHT. */
    fun computeBaseAeRegions(
        lens: LensInfo,
        tapSensorCenter: Pair<Float, Float>? = lastTapSensorCenter
    ): Array<MeteringRectangle>? {
        val ch = lensRegistry.getCharacteristics(lens.logicalId) ?: return null
        val rect = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
        val maxAe = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
        if (maxAe <= 0) return null
        val fullRect = Rect(rect.left, rect.top, rect.right, rect.bottom)
        fun centeredBox(fracW: Float, fracH: Float, cxNorm: Float = 0.5f, cyNorm: Float = 0.5f, minHalf: Int = 32): Rect {
            val hw = (rect.width() * fracW * 0.5f).toInt().coerceAtLeast(minHalf)
            val hh = (rect.height() * fracH * 0.5f).toInt().coerceAtLeast(minHalf)
            val cx = rect.left + (cxNorm.coerceIn(0f, 1f) * rect.width()).toInt()
            val cy = rect.top + (cyNorm.coerceIn(0f, 1f) * rect.height()).toInt()
            val l = (cx - hw).coerceIn(rect.left, rect.right - 2)
            val t = (cy - hh).coerceIn(rect.top, rect.bottom - 2)
            val r = (cx + hw).coerceIn(l + 1, rect.right)
            val b = (cy + hh).coerceIn(t + 1, rect.bottom)
            return Rect(l, t, r, b)
        }
        return when (state.meteringMode) {
            MeteringMode.EVALUATIVE, MeteringMode.HIGHLIGHT -> null
            MeteringMode.CENTER_WEIGHTED -> {
                val cRect = centeredBox(0.50f, 0.50f)
                if (maxAe >= 2) {
                    arrayOf(
                        MeteringRectangle(fullRect, 200),
                        MeteringRectangle(cRect, MeteringRectangle.METERING_WEIGHT_MAX)
                    )
                } else {
                    arrayOf(MeteringRectangle(cRect, MeteringRectangle.METERING_WEIGHT_MAX))
                }
            }
            MeteringMode.SPOT -> {
                val (ax, ay) = if (state.spotLinkAf && tapSensorCenter != null) tapSensorCenter else (0.5f to 0.5f)
                val d = (minOf(rect.width(), rect.height()) * 0.06f).toInt().coerceAtLeast(64)
                val hw = d / 2
                val cx = rect.left + (ax.coerceIn(0f, 1f) * rect.width()).toInt()
                val cy = rect.top + (ay.coerceIn(0f, 1f) * rect.height()).toInt()
                val l = (cx - hw).coerceIn(rect.left, rect.right - 2)
                val t = (cy - hw).coerceIn(rect.top, rect.bottom - 2)
                val r = (cx + hw).coerceIn(l + 1, rect.right)
                val b = (cy + hw).coerceIn(t + 1, rect.bottom)
                arrayOf(MeteringRectangle(Rect(l, t, r, b), MeteringRectangle.METERING_WEIGHT_MAX))
            }
            MeteringMode.AVERAGE -> {
                val (halZ, resZ) = computeZoomSplit(lens, state.requestedTotalZoom)
                val avgRect = if (halZ <= 1.01f && resZ > 1.05f) centeredBox(1f / resZ, 1f / resZ) else fullRect
                arrayOf(MeteringRectangle(avgRect, MeteringRectangle.METERING_WEIGHT_MAX))
            }
        }
    }

    /**
     * T1-8: Cold-start safe same-lens manual Kelvin `(gains, ccm)` resolution.
     * Requires a valid same-lens CCM (derived directly from that lens's DNG ColorMatrix1/2 via Rust
     * `computeManualWbTransform`, or that lens's own `lastColorTransform`). NEVER reuses another lens's CCM!
     */
    fun kelvinToWbAndCcm(kelvin: Int, lens: LensInfo): Pair<RggbChannelVector, ColorSpaceTransform?> {
        val kClamped = kelvin.coerceIn(2000, 10000)
        val cacheKey = "${lens.logicalId}:$kClamped"
        if (cacheKey == cachedManualWbKey && cachedManualWbGains != null) {
            return cachedManualWbGains!! to cachedManualWbTransform
        }
        lensRegistry.getCharacteristics(lens.logicalId)?.let { ch ->
            UiDispatch.safeCall(TAG, "computeManualWbTransform") {
                val minRad = JSONObject().apply {
                    put("width", 16); put("height", 16); put("row_stride", 32)
                    put("raw_format", "Raw16Unpacked"); put("cfa_pattern", "Gbrg")
                    put("active_crop", JSONArray(listOf(0, 0, 16, 16)))
                    put("black_level_cfa", JSONArray(listOf(64.0, 64.0, 64.0, 64.0)))
                    put("white_level_cfa", JSONArray(listOf(1023.0, 1023.0, 1023.0, 1023.0)))
                    put("ceiling_cfa", JSONArray(listOf(1023.0, 1023.0, 1023.0, 1023.0)))
                    put("as_shot_neutral", JSONArray(listOf(0.55, 1.0, 0.65)))
                    put("analog_balance", JSONArray(listOf(1.0, 1.0, 1.0)))
                    put("baseline_exposure_ev", 0.0)
                    put("color_matrix_1", RadiometryBuilder.csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)))
                    put("color_matrix_2", RadiometryBuilder.csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)))
                    ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)?.let { put("calibration_transform_1", RadiometryBuilder.csfToArray(it)) }
                    ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2)?.let { put("calibration_transform_2", RadiometryBuilder.csfToArray(it)) }
                    ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1)?.let { put("forward_matrix_1", RadiometryBuilder.csfToArray(it)) }
                    ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2)?.let { put("forward_matrix_2", RadiometryBuilder.csfToArray(it)) }
                    put("illuminant_1", ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 17)
                    put("illuminant_2", ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt() ?: 21)
                    put("lsc_grid_dims", JSONArray(listOf(1, 1)))
                    put("lsc_gains_4phase", JSONArray(listOf(1.0, 1.0, 1.0, 1.0)))
                    put("exposure_ns", 8_333_333L); put("iso", 100); put("focus_diopter", 0.0)
                    put("focal_length_mm", 5.5); put("f_number", 1.68); put("timestamp_ns", 0L)
                    put("ois_samples", JSONArray()); put("observed_vendor_hdr_bits", 0)
                    put("lens_id", lens.logicalId); put("camera_model", "Rawstock"); put("orientation", 1)
                }.toString()
                val res = NativeBridge.computeManualWbTransform(minRad, kClamped.toFloat())
                if (res != null && res.size == 13 && res.slice(0..3).all { it.isFinite() && it > 0.1f }) {
                    val gains = RggbChannelVector(res[0], res[1], res[2], res[3])
                    val ccm = if (res.slice(4..12).all { it.isFinite() && abs(it) < 8f }) {
                        val rats = Array(9) { i -> Rational(Math.round(res[4 + i] * 10000f), 10000) }
                        ColorSpaceTransform(rats)
                    } else null
                    cachedManualWbKey = cacheKey
                    cachedManualWbGains = gains
                    cachedManualWbTransform = ccm
                    return gains to ccm
                }
            }
        }
        val t = kClamped.toFloat() / 100f
        val r = if (t <= 66f) 1.0f else (1.292936186f * (t - 60f).toDouble().pow(-0.1332047592)).toFloat()
        val g = if (t <= 66f) (0.3900815787f * ln(t.coerceAtLeast(1f)) - 0.6318414437f)
        else (1.1298908609f * (t - 60f).toDouble().pow(-0.0755148492)).toFloat()
        val b = when {
            t >= 66f -> 1.0f; t <= 19f -> 0.25f
            else -> (0.5432067891f * ln((t - 10f).coerceAtLeast(1f)) - 1.1962540891f)
        }
        val gs = g.coerceAtLeast(0.25f)
        val sameLensCcm = if (lastColorTransformLensId == lens.logicalId) state.lastColorTransform else null
        return RggbChannelVector(
            (gs / r.coerceAtLeast(0.25f) * 1.85f).coerceIn(0.8f, 4.0f),
            1.0f, 1.0f,
            (gs / b.coerceAtLeast(0.25f) * 1.65f).coerceIn(0.8f, 4.0f)
        ) to sameLensCcm
    }

    /** Applies M-mode exposure (`postRawBoost = 100` where supported!) and cold-start-safe manual Kelvin WB. */
    fun applyManualControls(req: CaptureRequest.Builder, lens: LensInfo) {
        val mExp = state.manualExp
        if (mExp.enabled) {
            req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            req.set(CaptureRequest.SENSOR_EXPOSURE_TIME, mExp.shutterNs.coerceIn(lens.minExposureNs, lens.maxExposureNs))
            req.set(CaptureRequest.SENSOR_SENSITIVITY, mExp.iso.coerceIn(lens.minIso, lens.maxIso))
            // T1-8: Always pin postRawBoost = 100 in M-mode so preview/stills never inherit stale automatic boost!
            if (lens.supportsPostRawBoost) {
                req.set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, 100.coerceIn(lens.minPostRawBoost, lens.maxPostRawBoost))
            }
        } else {
            req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            val effEv = (state.evOffset + if (state.meteringMode == MeteringMode.HIGHLIGHT) state.highlightAeStepOffset else 0)
                .coerceIn(lens.evMinStep, lens.evMaxStep)
            req.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, effEv)
        }
        if (state.manualWbKelvin in 2000..10000) {
            val (wbGains, wbCcm) = kelvinToWbAndCcm(state.manualWbKelvin, lens)
            val sameLensCcm = wbCcm ?: if (lastColorTransformLensId == lens.logicalId) state.lastColorTransform else null
            if (sameLensCcm != null) {
                req.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
                req.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                req.set(CaptureRequest.COLOR_CORRECTION_GAINS, wbGains)
                req.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, sameLensCcm)
            } else {
                // Cold-start fallback before first same-lens CCM arrives: keep AWB AUTO so HAL delivers a valid CCM.
                req.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
            }
        } else {
            req.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
        }
    }

    /** Returns true when preview/still requests should stay in `AF_MODE_AUTO` to preserve an active AF lock. */
    fun shouldHoldAfModeAuto(): Boolean =
        state.aeAfLocked || tapAfLockedModeActive || temporaryCaptureAfLockAuto

    /**
     * T1-8 proportional HIGHLIGHT metering adjustment (`< 1 s` convergence, runs strictly on `rawstock-cam2`).
     * Rejects stale `(epoch, sessionGen, settingsRev)` measurements from before lens switch, session recreation, or EV change.
     */
    fun applyHighlightMeasurement(meas: HighlightMeasurement) {
        if (meas.epoch != state.currentEpoch() ||
            meas.sessionGen != sessionCfg.sessionGen.get() ||
            meas.settingsRev != state.currentSettingsRev()
        ) return
        if (state.manualExp.enabled || state.meteringMode != MeteringMode.HIGHLIGHT || state.aeAfLocked) return
        if (phase != ThreeAPhase.PREVIEW) return
        val lens = state.currentLens ?: return
        val nowMs = SystemClock.elapsedRealtime()
        if (nowMs - lastHighlightTrimMs < 200L) return

        val stepEv = lens.evStepSize.takeIf { it.isFinite() && it > 0.05f } ?: (1f / 3f)
        val minTrim = maxOf(-6, lens.evMinStep - state.evOffset).coerceAtMost(0)
        val prev = state.highlightAeStepOffset

        val next = when {
            !meas.specularBypass && (meas.clipFrac >= 0.015f || meas.p995 >= 252) -> {
                // Proportional highlight error -> EV step jump (clamped <= 3 steps/update -> < 1 s convergence).
                val overEv = when {
                    meas.clipFrac >= 0.12f -> 1.00f
                    meas.clipFrac >= 0.05f -> 0.67f
                    meas.clipFrac >= 0.025f -> 0.50f
                    else -> stepEv
                }
                val deltaSteps = (overEv / stepEv).roundToInt().coerceIn(1, 3)
                (prev - deltaSteps).coerceAtLeast(minTrim)
            }
            meas.clipFrac <= 0.002f && meas.p995 <= 232 && prev < 0 -> {
                // Smooth recovery hysteresis back toward 0 trim when highlights recede.
                val recSteps = if (meas.p995 <= 200) 2 else 1
                (prev + recSteps).coerceAtMost(0)
            }
            else -> prev
        }
        if (next != prev) {
            state.lastEvChangeMs = nowMs
            state.highlightAeStepOffset = next
            lastHighlightTrimMs = nowMs
            state.publish()
            requestRepeatingRefresh(true)
        }
    }

    /** Processes preview CaptureResult for flicker (`T1-7`), ISZ zoom feedback (`T1-9`), tap-AF, and pre-capture AF (`CAM-01`). */
    fun onPreviewResult(
        res: TotalCaptureResult,
        lens: LensInfo,
        nowMs: Long
    ) {
        // 1. Track AF state & resolve tagged tap-AF / pre-capture AF convergence (`CAM-01`)
        val afSt = res.get(CaptureResult.CONTROL_AF_STATE)
        if (afSt != null) {
            lastAfState = afSt
            if (!shouldHoldAfModeAuto() &&
                afSt != CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED &&
                afSt != CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
            ) {
                lastAfFromAutoLock = false
            }
        }

        if (phase == ThreeAPhase.WAITING_AF_LOCK && preCapCallback != null && res.frameNumber >= preCapStartFrameNumber) {
            when (afSt) {
                CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED -> finishPreCaptureAf(converged = true, nowMs = nowMs)
                CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED -> finishPreCaptureAf(converged = false, nowMs = nowMs)
                CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED -> if (watchPassiveConvergence) {
                    if (watchPassiveIsBurst) {
                        temporaryCaptureAfLockCaf = true
                        inlineCafLockPending = true
                    }
                    finishPreCaptureAf(converged = true, nowMs = nowMs)
                }
                else -> {}
            }
        }

        if (awaitingTapAfSettle && res.frameNumber >= tapAfStartFrameNumber) {
            when {
                afSt == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED -> {
                    awaitingTapAfSettle = false
                    mainHandler.post { onTapAfResult(true) }
                }
                afSt == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED -> {
                    awaitingTapAfSettle = false
                    mainHandler.post { onTapAfResult(false) }
                }
                nowMs - tapAfTriggeredMs > 1600L -> awaitingTapAfSettle = false
            }
        } else if (awaitingTapAfSettle && nowMs - tapAfTriggeredMs > 1600L) {
            awaitingTapAfSettle = false
        }

        // 2. T1-7: Hardware scene flicker detection (`STATISTICS_SCENE_FLICKER`)
        if (state.antiBandingPref == AntiBandingPref.AUTO) {
            val flicker = res.get(CaptureResult.STATISTICS_SCENE_FLICKER)
            val hz = when (flicker) {
                CaptureResult.STATISTICS_SCENE_FLICKER_50HZ -> 50
                CaptureResult.STATISTICS_SCENE_FLICKER_60HZ -> 60
                else -> 0
            }
            if (hz != 0) {
                if (hz == pendingFlickerHz) {
                    pendingFlickerStreak++
                    if (pendingFlickerStreak >= FLICKER_STABLE_COUNT && state.detectedFlickerHz != hz) {
                        state.detectedFlickerHz = hz
                        state.publish()
                        if (phase == ThreeAPhase.PREVIEW) requestRepeatingRefresh(true)
                    }
                } else {
                    pendingFlickerHz = hz
                    pendingFlickerStreak = 1
                }
            }
        }

        // 3. T1-9: ISZ zoom-pop fix — sync GlZeroCopyPreview digitalZoom directly to actual CaptureResult.CONTROL_ZOOM_RATIO!
        if (Build.VERSION.SDK_INT >= 30) {
            val halZ = try { res.get(CaptureResult.CONTROL_ZOOM_RATIO) } catch (_: Throwable) { null }
            if (halZ != null && halZ.isFinite() && halZ >= 0.99f) {
                val prevHal = lastReportedZoomHal
                state.actualHalZoom = halZ
                if (prevHal < 0f || abs(halZ - prevHal) > 0.02f) {
                    lastReportedZoomHal = halZ
                    val resZ = (state.requestedTotalZoom / halZ.coerceAtLeast(1.0f)).coerceIn(1.0f, 8.0f)
                    onResidualZoomChanged(resZ)
                }
            }
        }
    }

    /**
     * Tap-AF / Long-press AE-AF lock (`CAM-01` + `T1-8`).
     * Explicitly holds `AF_MODE_AUTO` on both repeating and one-shot START requests, tracks the
     * tagged START request's exact frameNumber, and preserves SPOT metering center on 3s AF reset!
     */
    fun triggerTapFocus(
        cam: CameraDevice,
        ses: CameraCaptureSession,
        ps: Surface,
        lens: LensInfo,
        afRects: Array<MeteringRectangle>?,
        aeRects: Array<MeteringRectangle>?,
        tapCenter: Pair<Float, Float>,
        lockAeAf: Boolean,
        previewCallback: CameraCaptureSession.CaptureCallback,
        applyAsics: (CaptureRequest.Builder) -> Unit,
        onResetContinuousAf: () -> Unit
    ) {
        cancelFocusResetTimer()
        lastTapSensorCenter = tapCenter
        state.activeAfRects = afRects
        state.activeAeRects = aeRects
        state.aeAfLocked = lockAeAf
        tapAfLockedModeActive = lens.supportsAf && afRects != null
        if (tapAfLockedModeActive || lockAeAf) lastAfFromAutoLock = true
        onAeAfLockChanged(lockAeAf)
        state.bumpSettingsRev()
        state.publish()

        UiDispatch.safeCall(TAG, "triggerTapFocus") {
            // Repeating request stays IDLE trigger with explicit AF_MODE_AUTO so acquired lock is never dropped!
            val rep = sessionCfg.buildPreviewRequest(
                cam, ps, state.activeFpsRange, aeAfLocked = lockAeAf,
                manualExposureEnabled = state.manualExp.enabled,
                afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                afTrigger = if (lens.supportsAf) CaptureRequest.CONTROL_AF_TRIGGER_IDLE else null,
                forceAfAuto = tapAfLockedModeActive || lockAeAf,
                supportsAf = lens.supportsAf
            ) {
                applyManualControls(it, lens)
                applyAsics(it)
            }
            ses.setRepeatingRequest(rep, previewCallback, handler)

            if (lens.supportsAf && afRects != null) {
                val opId = afOpGen.incrementAndGet()
                tapAfOpId = opId
                tapAfStartFrameNumber = Long.MAX_VALUE
                val trig = sessionCfg.buildPreviewRequest(
                    cam, ps, state.activeFpsRange, aeAfLocked = lockAeAf,
                    manualExposureEnabled = state.manualExp.enabled,
                    afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                    afTrigger = CaptureRequest.CONTROL_AF_TRIGGER_START,
                    forceAfAuto = true,
                    supportsAf = true
                ) {
                    applyManualControls(it, lens)
                    applyAsics(it)
                }
                ses.capture(trig, object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureStarted(s: CameraCaptureSession, r: CaptureRequest, ts: Long, frameNumber: Long) {
                        if (opId == tapAfOpId) tapAfStartFrameNumber = frameNumber
                    }
                    override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                        if (opId == tapAfOpId && tapAfStartFrameNumber == Long.MAX_VALUE) {
                            tapAfStartFrameNumber = result.frameNumber
                        }
                        previewCallback.onCaptureCompleted(s, r, result)
                    }
                }, handler)
                if (!lockAeAf) {
                    awaitingTapAfSettle = true
                    tapAfTriggeredMs = SystemClock.elapsedRealtime()
                } else {
                    awaitingTapAfSettle = false
                }
            } else {
                awaitingTapAfSettle = false
            }

            if (!lockAeAf) {
                scheduleFocusResetTimer(onResetContinuousAf)
            }
        }
    }

    private fun scheduleFocusResetTimer(action: () -> Unit) {
        cancelFocusResetTimer()
        val r = Runnable {
            focusResetRunnable = null
            if (phase != ThreeAPhase.PREVIEW) {
                // Suspend 3s reset during pre-capture AF wait / burst capture (strict state invariant).
                deferredFocusResetAfterCapture = true
                return@Runnable
            }
            action()
        }
        focusResetRunnable = r
        handler.postDelayed(r, TAP_AF_RESET_MS)
    }

    fun cancelFocusResetTimer() {
        focusResetRunnable?.let { handler.removeCallbacks(it) }
        focusResetRunnable = null
    }

    /**
     * T1-8: Resets continuous AF after tap-AF timeout WITHOUT hijacking an explicit SPOT metering
     * location (`meteringMode == SPOT && spotLinkAf` preserves `lastTapSensorCenter` & spot AE region!).
     */
    fun resetContinuousAf(
        cam: CameraDevice?,
        ses: CameraCaptureSession?,
        ps: Surface?,
        lens: LensInfo?,
        keepObjectTemplate: Boolean,
        preserveSpotCenter: Boolean,
        previewCallback: CameraCaptureSession.CaptureCallback,
        applyAsics: (CaptureRequest.Builder) -> Unit
    ) {
        cancelFocusResetTimer()
        awaitingTapAfSettle = false
        tapAfLockedModeActive = false
        deferredFocusResetAfterCapture = false
        lastTapAfResetMs = SystemClock.elapsedRealtime()
        val keepSpot = preserveSpotCenter && state.meteringMode == MeteringMode.SPOT && state.spotLinkAf && lastTapSensorCenter != null
        val hadTapAe = state.hasTapAeRegion && !state.manualExp.enabled &&
            (state.meteringMode == MeteringMode.EVALUATIVE || (state.meteringMode == MeteringMode.SPOT && state.spotLinkAf && !keepSpot))
        state.hasTapAeRegion = keepSpot
        subjectOwnsRegions = keepObjectTemplate && (state.activeAfRects != null || (hadTapAe && canSubjectDriveAe()))
        if (!keepObjectTemplate) {
            state.activeAfRects = null
            if (!keepSpot) lastTapSensorCenter = null
        }
        if (cam == null || ses == null || ps == null || lens == null) {
            state.publish()
            return
        }
        state.activeAeRects = computeBaseAeRegions(lens, if (keepObjectTemplate || keepSpot) lastTapSensorCenter else null)
        if (hadTapAe && !keepObjectTemplate && !keepSpot) {
            state.lastEvChangeMs = SystemClock.elapsedRealtime()
        }
        state.bumpSettingsRev()
        state.publish()

        UiDispatch.safeCall(TAG, "resetContinuousAf") {
            if (lens.supportsAf) {
                val cancel = sessionCfg.buildPreviewRequest(
                    cam, ps, state.activeFpsRange, aeAfLocked = false,
                    manualExposureEnabled = state.manualExp.enabled,
                    afMeteringRects = if (keepObjectTemplate) state.activeAfRects else null,
                    aeMeteringRects = state.activeAeRects,
                    afTrigger = CaptureRequest.CONTROL_AF_TRIGGER_CANCEL,
                    continuousAfWithRegions = keepObjectTemplate,
                    supportsAf = true
                ) {
                    applyManualControls(it, lens)
                    applyAsics(it)
                }
                ses.capture(cancel, previewCallback, handler)
            }
            val rep = sessionCfg.buildPreviewRequest(
                cam, ps, state.activeFpsRange, aeAfLocked = false,
                manualExposureEnabled = state.manualExp.enabled,
                afMeteringRects = if (keepObjectTemplate) state.activeAfRects else null,
                aeMeteringRects = state.activeAeRects,
                continuousAfWithRegions = keepObjectTemplate,
                supportsAf = lens.supportsAf
            ) {
                applyManualControls(it, lens)
                applyAsics(it)
            }
            ses.setRepeatingRequest(rep, previewCallback, handler)
        }
    }

    private fun canSubjectDriveAe(): Boolean =
        !state.manualExp.enabled &&
            (state.meteringMode == MeteringMode.EVALUATIVE ||
                state.meteringMode == MeteringMode.CENTER_WEIGHTED ||
                (state.meteringMode == MeteringMode.SPOT && state.spotLinkAf))

    /**
     * CAM-01 (v1.6.0): Bounded pre-capture AF convergence (`Preview -> WaitingAfLock -> Capturing`).
     * Preserves `CONTROL_AF_MODE_CONTINUOUS_PICTURE` whenever CAF is active without tap-AF regions:
     * - `PASSIVE_FOCUSED` + `SINGLE`: shoots immediately (`0 ms`, zero VCM rescan, no CAF reset!).
     * - `PASSIVE_FOCUSED` + burst (`HDR+`/`SR2x`/`ULTRA`): locks focus IN `CONTINUOUS_PICTURE` via
     *   one `AF_TRIGGER_START` (`forceAfAuto = false`), transitioning `PASSIVE_FOCUSED -> FOCUSED_LOCKED`
     *   in 1 frame (`16-33 ms`) with zero VCM sweep and unlocking cleanly via `AF_TRIGGER_CANCEL`.
     * - `PASSIVE_SCAN` in CAF: sends `AF_TRIGGER_START` in `CONTINUOUS_PICTURE` so HAL finishes its
     *   in-progress passive scan instead of resetting AF to `INACTIVE` and rescanning from scratch.
     * - Explicit tap-AF / `PASSIVE_UNFOCUSED` / `INACTIVE`: uses `AF_MODE_AUTO` + `AF_TRIGGER_START`.
     */
    fun beginPreCaptureAf(
        shotId: Long,
        cam: CameraDevice,
        ses: CameraCaptureSession,
        ps: Surface,
        lens: LensInfo,
        afFocusPriority: Boolean,
        isBurst: Boolean = false,
        previewCallback: CameraCaptureSession.CaptureCallback,
        applyAsics: (CaptureRequest.Builder) -> Unit,
        onWaitingAf: () -> Unit = {},
        onSettled: (waitMs: Long, converged: Boolean) -> Unit
    ) {
        if (focusResetRunnable != null && !state.aeAfLocked) {
            deferredFocusResetAfterCapture = true
        }
        cancelFocusResetTimer()
        lastAfStartState = lastAfState
        inlineCafLockPending = false
        watchPassiveConvergence = false
        watchPassiveIsBurst = isBurst
        if (!lens.supportsAf) {
            lastAfLockPath = "FIXED_FOCUS"
            phase = ThreeAPhase.CAPTURING
            onSettled(0L, true)
            return
        }
        // Skip wait if user already locked AE/AF or tap-AF already achieved FOCUSED_LOCKED!
        val alreadyLockedFocused = state.aeAfLocked ||
            (tapAfLockedModeActive && lastAfState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
        if (alreadyLockedFocused) {
            lastAfLockPath = "ALREADY_LOCKED"
            phase = ThreeAPhase.CAPTURING
            onSettled(0L, true)
            return
        }
        val nowAfMs = SystemClock.elapsedRealtime()
        val recentTapReset = lastTapAfResetMs > 0L && (nowAfMs - lastTapAfResetMs) in 0L..400L
        val cafFocused = lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED ||
            (lastAfState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED && !lastAfFromAutoLock && !recentTapReset)
        val passiveScanning = lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN
        val recentLensInactive = lastAfState == CaptureResult.CONTROL_AF_STATE_INACTIVE && (
            (nowAfMs - state.lastLensOrHdrChangeMs) in 0L..800L ||
                (lastTapAfResetMs > 0L && (nowAfMs - lastTapAfResetMs) in 0L..800L)
            )
        val canStayInCaf = !state.aeAfLocked && !tapAfLockedModeActive && state.activeAfRects == null

        // v1.6.0/v2.1.0 CAF fast path: when CAF is already PASSIVE_FOCUSED (or post-unlock FOCUSED_LOCKED)
        // on SINGLE or shutter-priority burst, fire immediately with 0 ms AF wait and ZERO VCM rescan!
        if (cafFocused && canStayInCaf && (!isBurst || !afFocusPriority)) {
            lastAfLockPath = "CAF_FAST_SINGLE"
            phase = ThreeAPhase.CAPTURING
            onSettled(0L, true)
            return
        }

        // v2.0.0/v2.1.0 Atomic inline CAF lock: when CAF is already focused for a focus-priority burst,
        // fold AF_TRIGGER_START directly into burst frame 0 (0 ms pre-burst stall, unlocked cleanly on terminal)!
        if (cafFocused && canStayInCaf && isBurst) {
            temporaryCaptureAfLockAuto = false
            temporaryCaptureAfLockCaf = true
            inlineCafLockPending = true
            lastAfLockPath = "INLINE_CAF_LOCK"
            phase = ThreeAPhase.CAPTURING
            onSettled(0L, true)
            return
        }

        // Stay in CONTINUOUS_PICTURE for CAF PASSIVE_SCAN or cold-start (< 800 ms) post-lens INACTIVE,
        // watching in-pipeline PASSIVE_FOCUSED while issuing a non-resetting CAF trigger.
        val stayInCaf = canStayInCaf && (passiveScanning || recentLensInactive)
        val activelyScanning = lastAfState == CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN || passiveScanning || recentLensInactive
        watchPassiveConvergence = stayInCaf
        lastAfLockPath = if (stayInCaf) {
            if (recentLensInactive) "CAF_COLD_PASSIVE" else "CAF_PASSIVE_SCAN"
        } else {
            "AUTO_TRIGGER"
        }

        phase = ThreeAPhase.WAITING_AF_LOCK
        temporaryCaptureAfLockAuto = !stayInCaf
        temporaryCaptureAfLockCaf = stayInCaf
        if (!stayInCaf) lastAfFromAutoLock = true
        val opId = afOpGen.incrementAndGet()
        preCapOpId = opId
        preCapShotId = shotId
        preCapStartFrameNumber = if (watchPassiveConvergence && state.lastPreviewFrameNumber >= 0L) {
            state.lastPreviewFrameNumber + 1L
        } else {
            Long.MAX_VALUE
        }
        preCapStartMs = SystemClock.elapsedRealtime()
        preCapFocusPriority = afFocusPriority
        preCapCallback = onSettled

        // Only surface "对焦中" cue if AF wait exceeds 80 ms (never flickers on 16-33 ms CAF locks).
        val waitUiRun = Runnable {
            if (phase == ThreeAPhase.WAITING_AF_LOCK && preCapOpId == opId) {
                mainHandler.post { onWaitingAf() }
            }
        }
        preCapWaitingUiRunnable = waitUiRun
        handler.postDelayed(waitUiRun, 80L)

        UiDispatch.safeCall(TAG, "preCaptureAfStart") {
            if (!stayInCaf) {
                // Only switch repeating preview to AF_MODE_AUTO when explicit AUTO lock is required!
                val holdRep = sessionCfg.buildPreviewRequest(
                    cam, ps, state.activeFpsRange, aeAfLocked = state.aeAfLocked,
                    manualExposureEnabled = state.manualExp.enabled,
                    afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                    afTrigger = CaptureRequest.CONTROL_AF_TRIGGER_IDLE,
                    forceAfAuto = true,
                    supportsAf = true
                ) {
                    applyManualControls(it, lens)
                    applyAsics(it)
                }
                ses.setRepeatingRequest(holdRep, previewCallback, handler)
            }

            val trig = sessionCfg.buildPreviewRequest(
                cam, ps, state.activeFpsRange, aeAfLocked = state.aeAfLocked,
                manualExposureEnabled = state.manualExp.enabled,
                afMeteringRects = state.activeAfRects, aeMeteringRects = state.activeAeRects,
                afTrigger = CaptureRequest.CONTROL_AF_TRIGGER_START,
                forceAfAuto = !stayInCaf,
                supportsAf = true
            ) {
                applyManualControls(it, lens)
                applyAsics(it)
            }
            ses.capture(trig, object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureStarted(s: CameraCaptureSession, r: CaptureRequest, ts: Long, frameNumber: Long) {
                    if (opId == preCapOpId && preCapStartFrameNumber > frameNumber) {
                        preCapStartFrameNumber = frameNumber
                    }
                }
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    if (opId == preCapOpId && preCapStartFrameNumber == Long.MAX_VALUE) {
                        preCapStartFrameNumber = result.frameNumber
                    }
                    previewCallback.onCaptureCompleted(s, r, result)
                }
            }, handler)
        }

        val deadlineMs = when {
            afFocusPriority && activelyScanning -> AF_WAIT_HARD_CEILING_MS
            else -> AF_WAIT_ORDINARY_MS
        }
        val timeout = Runnable {
            if (phase == ThreeAPhase.WAITING_AF_LOCK && preCapOpId == opId) {
                val now = SystemClock.elapsedRealtime()
                val elapsed = (now - preCapStartMs).coerceAtLeast(0L)
                // Extend once up to hard ceiling 600ms if actively scanning in focus-priority mode.
                if (afFocusPriority && elapsed < AF_WAIT_HARD_CEILING_MS - 30L &&
                    (lastAfState == CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN ||
                        lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN)
                ) {
                    val rem = (AF_WAIT_HARD_CEILING_MS - elapsed).coerceAtLeast(50L)
                    val hardRun = Runnable {
                        if (phase == ThreeAPhase.WAITING_AF_LOCK && preCapOpId == opId) {
                            finishPreCaptureAf(
                                converged = lastAfState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                                    lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED,
                                nowMs = SystemClock.elapsedRealtime()
                            )
                        }
                    }
                    preCapTimeoutRunnable = hardRun
                    handler.postDelayed(hardRun, rem)
                } else {
                    finishPreCaptureAf(
                        converged = lastAfState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                            lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED,
                        nowMs = now
                    )
                }
            }
        }
        preCapTimeoutRunnable = timeout
        handler.postDelayed(timeout, deadlineMs)
    }

    private fun finishPreCaptureAf(converged: Boolean, nowMs: Long) {
        preCapTimeoutRunnable?.let { handler.removeCallbacks(it) }
        preCapTimeoutRunnable = null
        preCapWaitingUiRunnable?.let { handler.removeCallbacks(it) }
        preCapWaitingUiRunnable = null
        val cb = preCapCallback ?: return
        preCapCallback = null
        watchPassiveConvergence = false
        val waitMs = (nowMs - preCapStartMs).coerceAtLeast(0L)
        phase = ThreeAPhase.CAPTURING
        cb(waitMs, converged)
    }

    fun cancelPreCaptureAf(invokeCallback: Boolean = false) {
        preCapTimeoutRunnable?.let { handler.removeCallbacks(it) }
        preCapTimeoutRunnable = null
        preCapWaitingUiRunnable?.let { handler.removeCallbacks(it) }
        preCapWaitingUiRunnable = null
        val cb = preCapCallback
        preCapCallback = null
        preCapOpId = 0L
        preCapShotId = -1L
        watchPassiveConvergence = false
        inlineCafLockPending = false
        if (phase == ThreeAPhase.WAITING_AF_LOCK) {
            phase = ThreeAPhase.PREVIEW
        }
        if (invokeCallback && cb != null) {
            cb((SystemClock.elapsedRealtime() - preCapStartMs).coerceAtLeast(0L), false)
        }
    }

    fun markDraining() {
        if (phase == ThreeAPhase.CAPTURING) phase = ThreeAPhase.DRAINING
    }

    /**
     * CAM-01 terminal transition: releases any temporary pre-capture AF lock via ONE `AF_TRIGGER_CANCEL`
     * without resetting CAF to `INACTIVE` when locked in `CONTINUOUS_PICTURE`, and restores continuous
     * preview when an `AF_MODE_AUTO` override or deferred tap-AF reset was active.
     */
    fun onCaptureTerminal(
        cam: CameraDevice?,
        ses: CameraCaptureSession?,
        ps: Surface?,
        lens: LensInfo?,
        keepObjectTemplate: Boolean,
        previewCallback: CameraCaptureSession.CaptureCallback,
        applyAsics: (CaptureRequest.Builder) -> Unit
    ) {
        cancelPreCaptureAf(invokeCallback = false)
        val needCancelAutoLock = temporaryCaptureAfLockAuto && !state.aeAfLocked
        val needCancelCafLock = temporaryCaptureAfLockCaf && !state.aeAfLocked
        val needDeferredReset = deferredFocusResetAfterCapture && !state.aeAfLocked
        temporaryCaptureAfLockAuto = false
        temporaryCaptureAfLockCaf = false
        inlineCafLockPending = false
        watchPassiveConvergence = false
        deferredFocusResetAfterCapture = false
        phase = ThreeAPhase.PREVIEW

        if ((needCancelAutoLock || needDeferredReset) && cam != null && ses != null && ps != null && lens != null) {
            resetContinuousAf(
                cam, ses, ps, lens,
                keepObjectTemplate = keepObjectTemplate,
                preserveSpotCenter = true,
                previewCallback = previewCallback,
                applyAsics = applyAsics
            )
        } else if (needCancelCafLock && cam != null && ses != null && ps != null && lens != null && lens.supportsAf) {
            // Release CAF focus lock cleanly in CONTINUOUS_PICTURE without switching modes or wiping focus!
            UiDispatch.safeCall(TAG, "releaseCafLock") {
                val cancel = sessionCfg.buildPreviewRequest(
                    cam, ps, state.activeFpsRange, aeAfLocked = false,
                    manualExposureEnabled = state.manualExp.enabled,
                    afMeteringRects = if (keepObjectTemplate) state.activeAfRects else null,
                    aeMeteringRects = state.activeAeRects,
                    afTrigger = CaptureRequest.CONTROL_AF_TRIGGER_CANCEL,
                    continuousAfWithRegions = keepObjectTemplate,
                    forceAfAuto = false,
                    supportsAf = true
                ) {
                    applyManualControls(it, lens)
                    applyAsics(it)
                }
                ses.capture(cancel, previewCallback, handler)
            }
        }
    }
}
