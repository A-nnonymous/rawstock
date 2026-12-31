package dev.rawstock.cam

import android.hardware.camera2.CaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.TonemapCurve
import android.os.PowerManager
import android.util.Range
import java.util.concurrent.atomic.AtomicLong

internal data class ManualExposureState(
    val enabled: Boolean = false,
    val shutterNs: Long = 10_000_000L,
    val iso: Int = 100
)

/**
 * Immutable snapshot of camera state published by [CameraStateStore] exclusively from `rawstock-cam2`.
 * All mutable arrays/regions are defensively copied on publication so background readers never race.
 */
internal data class CameraSnapshot(
    val epoch: Long = 0L,
    val settingsRev: Long = 0L,
    val currentLens: LensInfo? = null,
    val deviceRotationDeg: Int = 0,
    val captureModeHint: CaptureMode = CaptureMode.SINGLE,
    val prefer60Fps: Boolean = false,
    val effectiveFps: Int = 30,
    val activeFpsRange: Range<Int> = Range(30, 30),
    val hdrBurstPref: Int = 0,
    val currentThermalStatus: Int = PowerManager.THERMAL_STATUS_NONE,
    val evOffset: Int = 0,
    val highlightAeStepOffset: Int = 0,
    val lastEvChangeMs: Long = 0L,
    val lastPreviewAeChangeMs: Long = 0L,
    val lastLensOrHdrChangeMs: Long = 0L,
    val lastZoomChangeMs: Long = 0L,
    val hasValidAeReading: Boolean = false,
    val aeAfLocked: Boolean = false,
    val lastExposureNs: Long = 8_333_333L,
    val lastIso: Int = 100,
    val lastPostRawBoost: Int = 100,
    val lastDynWhiteLevel: Int = 1023,
    val lastAwbState: Int = CaptureResult.CONTROL_AWB_STATE_INACTIVE,
    val lastPreviewTonemapCurve: TonemapCurve? = null,
    val lastColorGains: RggbChannelVector? = null,
    val displaySupportsP3: Boolean = false,
    val activeSessionIsP3: Boolean = false,
    val manualExp: ManualExposureState = ManualExposureState(),
    val manualWbKelvin: Int = 0,
    val paeMode: Int = PaeProfile.BALANCED_LOW_ISO,
    val meteringMode: MeteringMode = MeteringMode.EVALUATIVE,
    val spotLinkAf: Boolean = true,
    val awbModeHint: String = "HalRaw",
    val autoEttrEnabled: Boolean = false,
    val asymmetricBacklitPilotEnabled: Boolean = false,
    val antiBandingPref: AntiBandingPref = AntiBandingPref.AUTO,
    val detectedFlickerHz: Int = 0,
    val afFocusPriority: Boolean = true,
    val requestedTotalZoom: Float = 1.0f,
    val actualHalZoom: Float = 1.0f,
    val hwHdrPolicy: Int = 0,
    val iszPolicy: Int = 1,
    val remosaicPolicy: Int = 0,
    val idealRawPolicy: Int = 0,
    val preferCompactRaw10: Boolean = false,
    val gyroSeedEnabled: Boolean = true,
    val systemZslEnabled: Boolean = false,
    val appResumed: Boolean = false,
    val settingsOverlayOpen: Boolean = false,
    val subjectFocusMode: SubjectFocusMode = SubjectFocusMode.OFF,
    val lastPreviewFrameNumber: Long = -1L,
    val lastPreviewSensorTsNs: Long = 0L,
    val hasTapAeRegion: Boolean = false,
    val lastPaeSolution: PaeSolution? = null,
    val activeAfRects: List<MeteringRectangle> = emptyList(),
    val activeAeRects: List<MeteringRectangle> = emptyList()
)

/**
 * Single-writer camera state store mutated strictly on the `rawstock-cam2` HandlerThread.
 * Publishes an immutable [CameraSnapshot] via `@Volatile` after every state transition.
 */
internal class CameraStateStore {
    private val epochCounter = AtomicLong(0L)
    private val settingsRevCounter = AtomicLong(0L)
    private val shotIdCounter = AtomicLong(0L)

    @Volatile
    var snapshot: CameraSnapshot = CameraSnapshot()
        private set

    // Mutable fields owned EXCLUSIVELY by `rawstock-cam2` handler thread:
    var currentLens: LensInfo? = null
    var deviceRotationDeg: Int = 0
    var captureModeHint: CaptureMode = CaptureMode.SINGLE
    var prefer60Fps: Boolean = false
    var effectiveFps: Int = 30
    var activeFpsRange: Range<Int> = Range(30, 30)
    var hdrBurstPref: Int = 0
    var currentThermalStatus: Int = PowerManager.THERMAL_STATUS_NONE
    var evOffset: Int = 0
    var highlightAeStepOffset: Int = 0
    var lastEvChangeMs: Long = 0L
    var lastPreviewAeChangeMs: Long = 0L
    var lastLensOrHdrChangeMs: Long = 0L
    var lastZoomChangeMs: Long = 0L
    var hasValidAeReading: Boolean = false
    var aeAfLocked: Boolean = false
    var lastExposureNs: Long = 8_333_333L
    var lastIso: Int = 100
    var lastPostRawBoost: Int = 100
    var lastDynWhiteLevel: Int = 1023
    var lastAwbState: Int = CaptureResult.CONTROL_AWB_STATE_INACTIVE
    var lastPreviewTonemapCurve: TonemapCurve? = null
    var lastColorTransform: ColorSpaceTransform? = null
    var lastColorGains: RggbChannelVector? = null
    var displaySupportsP3: Boolean = false
    var activeSessionIsP3: Boolean = false
    var manualExp: ManualExposureState = ManualExposureState()
    var manualWbKelvin: Int = 0
    var paeMode: Int = PaeProfile.BALANCED_LOW_ISO
    var meteringMode: MeteringMode = MeteringMode.EVALUATIVE
    var spotLinkAf: Boolean = true
    var awbModeHint: String = "HalRaw"
    var autoEttrEnabled: Boolean = false
    var asymmetricBacklitPilotEnabled: Boolean = false
    var antiBandingPref: AntiBandingPref = AntiBandingPref.AUTO
    var detectedFlickerHz: Int = 0
    var afFocusPriority: Boolean = true
    var requestedTotalZoom: Float = 1.0f
    var actualHalZoom: Float = 1.0f
    var hwHdrPolicy: Int = 0
    var iszPolicy: Int = 1
    var remosaicPolicy: Int = 0
    var idealRawPolicy: Int = 0
    var preferCompactRaw10: Boolean = false
    var gyroSeedEnabled: Boolean = true
    var systemZslEnabled: Boolean = false
    var appResumed: Boolean = false
    var settingsOverlayOpen: Boolean = false
    var subjectFocusMode: SubjectFocusMode = SubjectFocusMode.OFF
    @Volatile var lastPreviewFrameNumber: Long = -1L
    @Volatile var lastPreviewSensorTsNs: Long = 0L
    var hasTapAeRegion: Boolean = false
    var lastPaeSolution: PaeSolution? = null
    var activeAfRects: Array<MeteringRectangle>? = null
    var activeAeRects: Array<MeteringRectangle>? = null

    fun currentEpoch(): Long = epochCounter.get()
    fun bumpEpoch(): Long = epochCounter.incrementAndGet().also { publish() }

    fun currentSettingsRev(): Long = settingsRevCounter.get()
    fun bumpSettingsRev(): Long = settingsRevCounter.incrementAndGet()

    fun nextShotId(): Long = shotIdCounter.incrementAndGet()

    fun isExposureSettled(nowMs: Long, minMs: Long = 350L): Boolean {
        val s = snapshot
        return s.hasValidAeReading &&
            (nowMs - s.lastEvChangeMs) >= minMs &&
            (nowMs - s.lastPreviewAeChangeMs) >= 150L &&
            (nowMs - s.lastLensOrHdrChangeMs) >= minMs &&
            (nowMs - s.lastZoomChangeMs) >= 180L
    }

    /** Publishes an immutable [CameraSnapshot] (must be called on `rawstock-cam2`). */
    fun publish(): CameraSnapshot {
        val snap = CameraSnapshot(
            epoch = epochCounter.get(),
            settingsRev = settingsRevCounter.get(),
            currentLens = currentLens,
            deviceRotationDeg = deviceRotationDeg,
            captureModeHint = captureModeHint,
            prefer60Fps = prefer60Fps,
            effectiveFps = effectiveFps,
            activeFpsRange = activeFpsRange,
            hdrBurstPref = hdrBurstPref,
            currentThermalStatus = currentThermalStatus,
            evOffset = evOffset,
            highlightAeStepOffset = highlightAeStepOffset,
            lastEvChangeMs = lastEvChangeMs,
            lastPreviewAeChangeMs = lastPreviewAeChangeMs,
            lastLensOrHdrChangeMs = lastLensOrHdrChangeMs,
            lastZoomChangeMs = lastZoomChangeMs,
            hasValidAeReading = hasValidAeReading,
            aeAfLocked = aeAfLocked,
            lastExposureNs = lastExposureNs,
            lastIso = lastIso,
            lastPostRawBoost = lastPostRawBoost,
            lastDynWhiteLevel = lastDynWhiteLevel,
            lastAwbState = lastAwbState,
            lastPreviewTonemapCurve = lastPreviewTonemapCurve,
            lastColorGains = lastColorGains,
            displaySupportsP3 = displaySupportsP3,
            activeSessionIsP3 = activeSessionIsP3,
            manualExp = manualExp,
            manualWbKelvin = manualWbKelvin,
            paeMode = paeMode,
            meteringMode = meteringMode,
            spotLinkAf = spotLinkAf,
            awbModeHint = awbModeHint,
            autoEttrEnabled = autoEttrEnabled,
            asymmetricBacklitPilotEnabled = asymmetricBacklitPilotEnabled,
            antiBandingPref = antiBandingPref,
            detectedFlickerHz = detectedFlickerHz,
            afFocusPriority = afFocusPriority,
            requestedTotalZoom = requestedTotalZoom,
            actualHalZoom = actualHalZoom,
            hwHdrPolicy = hwHdrPolicy,
            iszPolicy = iszPolicy,
            remosaicPolicy = remosaicPolicy,
            idealRawPolicy = idealRawPolicy,
            preferCompactRaw10 = preferCompactRaw10,
            gyroSeedEnabled = gyroSeedEnabled,
            systemZslEnabled = systemZslEnabled,
            appResumed = appResumed,
            settingsOverlayOpen = settingsOverlayOpen,
            subjectFocusMode = subjectFocusMode,
            lastPreviewFrameNumber = lastPreviewFrameNumber,
            lastPreviewSensorTsNs = lastPreviewSensorTsNs,
            hasTapAeRegion = hasTapAeRegion,
            lastPaeSolution = lastPaeSolution,
            activeAfRects = activeAfRects?.toList() ?: emptyList(),
            activeAeRects = activeAeRects?.toList() ?: emptyList()
        )
        snapshot = snap
        return snap
    }
}
