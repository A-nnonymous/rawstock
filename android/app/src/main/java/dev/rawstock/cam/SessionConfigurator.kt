package dev.rawstock.cam

import android.graphics.ColorSpace
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.MeteringRectangle
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.Surface
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * Process-wide 10s rate-limited thermal headroom cache.
 * Prevents uncoordinated callers from hitting Android's rate limit (NaN) and overwriting valid hot readings.
 */
internal object ThermalHeadroomCache {
    private const val MIN_POLL_MS = 10_000L
    private const val HEAVY_WINDOW_MS = 90_000L
    @Volatile private var lastPollMs = 0L
    @Volatile private var lastValid = Float.NaN
    private val slopeLock = Any()
    private val heavyBurstTimestamps = ArrayDeque<Long>()
    private val coldGpuHwBaselineMs = HashMap<String, Double>()
    private var lastWorkloadVariant: String = ""
    @Volatile private var lastBattTempC: Double = Double.NaN
    @Volatile private var lastGpuThrottleRatio: Double = 1.0

    fun buildWorkloadVariant(
        mode: String,
        monoPro: Boolean,
        usedF16: Boolean,
        denoiseActive: Boolean,
        macroPyrActive: Boolean,
        ldcActive: Boolean = false,
        mpBucket: String = "",
        framesMerged: Int = 1
    ): String {
        val base = "$mode|${if (monoPro) "M" else "C"}|${if (usedF16) "F16" else "F32"}|dn${if (denoiseActive) 1 else 0}|mp${if (macroPyrActive) 1 else 0}|ldc${if (ldcActive) 1 else 0}"
        val resPart = if (mpBucket.isNotEmpty()) "|$mpBucket" else ""
        val framePart = if (framesMerged > 1) "|f$framesMerged" else ""
        return base + resPart + framePart
    }

    fun sample(pm: PowerManager?): Float {
        if (Build.VERSION.SDK_INT < 30 || pm == null) return lastValid
        val now = SystemClock.elapsedRealtime()
        if (lastPollMs == 0L || now - lastPollMs >= MIN_POLL_MS || now < lastPollMs) {
            synchronized(this) {
                val now2 = SystemClock.elapsedRealtime()
                if (lastPollMs == 0L || now2 - lastPollMs >= MIN_POLL_MS || now2 < lastPollMs) {
                    lastPollMs = now2
                    val hr = try { pm.getThermalHeadroom(10) } catch (_: Throwable) { Float.NaN }
                    if (hr.isFinite() && hr >= 0f) lastValid = hr
                }
            }
        }
        return lastValid
    }

    fun peek(): Float = lastValid

    fun latestGpuThrottleRatio(): Double = lastGpuThrottleRatio

    fun recordShotThermalTelemetry(
        mode: String,
        gpuHwMs: Double,
        battTempC: Double,
        recordBurstEvent: Boolean = true,
        workloadVariant: String = mode
    ): Double {
        val now = SystemClock.elapsedRealtime()
        if (battTempC.isFinite() && battTempC in 0.0..85.0) {
            lastBattTempC = battTempC
        }
        return synchronized(slopeLock) {
            if (recordBurstEvent && (mode == CaptureMode.ULTRA.wireName || mode == CaptureMode.SR2X.wireName)) {
                heavyBurstTimestamps.addLast(now)
            }
            while (heavyBurstTimestamps.isNotEmpty() && now - heavyBurstTimestamps.first() > HEAVY_WINDOW_MS) {
                heavyBurstTimestamps.removeFirst()
            }
            if (gpuHwMs.isFinite() && gpuHwMs >= 20.0) {
                val key = workloadVariant.ifEmpty { mode }
                val variantSwitched = lastWorkloadVariant.isNotEmpty() && lastWorkloadVariant != key
                lastWorkloadVariant = key
                val prev = coldGpuHwBaselineMs[key]
                val shotRatio = if (prev == null) {
                    coldGpuHwBaselineMs[key] = gpuHwMs
                    1.0
                } else {
                    val base = if (gpuHwMs < prev) {
                        coldGpuHwBaselineMs[key] = gpuHwMs
                        gpuHwMs
                    } else prev
                    val ratio = (gpuHwMs / base.coerceAtLeast(1.0)).coerceIn(0.5, 4.0)
                    if (variantSwitched && ratio < 1.05) 1.0 else ratio
                }
                lastGpuThrottleRatio = shotRatio
                shotRatio
            } else {
                lastGpuThrottleRatio
            }
        }
    }

    /**
     * Proactive GPU thermal-slope guard: triggers early cooldown (`ULTRA 10->8` frames, `30->24 fps`)
     * before hitting hard Adreno OPP frequency cliffs when thermal headroom, battery temperature,
     * heavy burst cadence, or measured GPU silicon time drift indicates sustained heat buildup.
     */
    fun isThermalSlopeElevated(hr10s: Float = lastValid): Boolean {
        val hrFinite = hr10s.isFinite() && hr10s >= 0f
        if (hrFinite && hr10s >= 0.74f) return true
        val warmBase = (hrFinite && hr10s >= 0.65f) || (lastBattTempC.isFinite() && lastBattTempC >= 38.5)
        if (!warmBase) return false
        val now = SystemClock.elapsedRealtime()
        val recentHeavy = synchronized(slopeLock) {
            while (heavyBurstTimestamps.isNotEmpty() && now - heavyBurstTimestamps.first() > HEAVY_WINDOW_MS) {
                heavyBurstTimestamps.removeFirst()
            }
            heavyBurstTimestamps.size
        }
        return recentHeavy >= 3 || lastGpuThrottleRatio >= 1.12
    }
}

/**
 * Owns Camera2 session resolution fallback state and unified preview CaptureRequest building.
 *
 * Fixes:
 * - `setEvOffset` previously wiped `CONTROL_AF_MODE` and `CONTROL_AE_LOCK`.
 * - Preview resolution downgrades are non-sticky when caused by a vendor-key trial clash.
 */
internal class SessionConfigurator(private val lensRegistry: LensRegistry) {
    val sessionGen = AtomicInteger(0)
    @Volatile var activeSessionIsP3 = false
    var configuredPreviewSize: Size? = null

    private val lowPreviewLensIds = ConcurrentHashMap.newKeySet<String>()
    private val safePreviewLensIds = ConcurrentHashMap.newKeySet<String>()

    private companion object {
        // Below 1/60s (16.67ms): catches 50Hz 1/50s (20ms) row-readout rounding (e.g. 19.985ms) where 60fps is impossible
        // yet QTI Chi keeps a 12-frame queue (+200ms shutter lag!).
        const val DROP_TO_30_EXP_NS = 16_500_000L
        // Strictly below 50Hz 1/100s (10ms) step to avoid bright 50Hz indoor oscillation between 10ms and 20ms.
        const val RECOVER_TO_60_EXP_NS = 8_500_000L
        const val RECOVER_HOLD_MS = 1_500L
        const val DROP_HOLD_MS = 250L
    }

    @Volatile private var thermalFpsThrottled = false
    @Volatile private var throttledByHeadroom = false
    // PT-4: 30 fps thermal step-down tier (0 = normal 30fps, 1 = MODERATE -> 24fps, 2 = SEVERE -> 15fps).
    @Volatile private var thermal30Tier = 0
    // Start throttled to [12,30] until bright daylight is verified so indoor cold launches avoid the 12-frame queue.
    @Volatile private var exposureFpsThrottled = true
    @Volatile private var brightSinceMs = -1L
    @Volatile private var dimSinceMs = -1L

    fun isExposureFpsThrottled(): Boolean = exposureFpsThrottled
    fun isThermalFpsThrottled(): Boolean = thermalFpsThrottled
    fun isThrottledByHeadroom(): Boolean = throttledByHeadroom

    fun resetExposureThrottle() {
        exposureFpsThrottled = true
        brightSinceMs = -1L
        dimSinceMs = -1L
    }

    fun getThrottleReason(
        prefer60Fps: Boolean,
        thermalStatus: Int,
        effectiveRange: Range<Int>,
        settingsOverlayOpen: Boolean = false
    ): String = when {
        !prefer60Fps -> when {
            effectiveRange.upper <= 15 -> "高温15"
            effectiveRange.upper <= 24 -> "温控24"
            else -> ""
        }
        effectiveRange.upper >= 60 -> ""
        effectiveRange.upper <= 15 -> "高温15"
        effectiveRange.upper <= 24 -> "温控24"
        thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT -> "温升"
        thermalFpsThrottled && throttledByHeadroom -> "热余量"
        thermalFpsThrottled -> "偏热"
        exposureFpsThrottled && brightSinceMs >= 0L -> "待稳1.5s"
        exposureFpsThrottled -> "弱光"
        settingsOverlayOpen -> ""
        else -> "上限30"
    }

    fun updateThermalState(thermalStatus: Int, thermalHeadroom10s: Float): Boolean {
        val prev = thermalFpsThrottled
        val prev30 = thermal30Tier
        val hrFinite = thermalHeadroom10s.isFinite() && thermalHeadroom10s >= 0f
        if (hrFinite && thermalHeadroom10s >= 0.65f) {
            throttledByHeadroom = true
        } else if (hrFinite && thermalHeadroom10s <= 0.50f) {
            throttledByHeadroom = false
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT || (hrFinite && thermalHeadroom10s >= 0.65f)) {
            thermalFpsThrottled = true
        } else if (thermalStatus < PowerManager.THERMAL_STATUS_LIGHT &&
            ((hrFinite && thermalHeadroom10s <= 0.50f) || (!hrFinite && !throttledByHeadroom))
        ) {
            thermalFpsThrottled = false
        }
        // PT-4 + v2.0.0 GPU thermal-slope guard: hysteresis-guarded thermal FPS stepping for default 30 fps sessions.
        val slopeElevated = ThermalHeadroomCache.isThermalSlopeElevated(thermalHeadroom10s)
        thermal30Tier = when {
            thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE || (hrFinite && thermalHeadroom10s >= 0.92f) -> 2
            thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE || (hrFinite && thermalHeadroom10s >= 0.82f) || slopeElevated ->
                if (prev30 == 2 && hrFinite && thermalHeadroom10s > 0.86f) 2 else 1
            prev30 >= 1 && hrFinite && thermalHeadroom10s > 0.62f -> 1
            else -> 0
        }
        return thermalFpsThrottled != prev || thermal30Tier != prev30
    }

    fun updateExposureState(exposureNs: Long, nowMs: Long, prefer60Fps: Boolean, immediateDrop: Boolean = false): Boolean {
        if (!prefer60Fps) {
            exposureFpsThrottled = true
            brightSinceMs = -1L
            dimSinceMs = -1L
            return false
        }
        if (exposureNs <= 0L) return false
        val prev = exposureFpsThrottled
        when {
            exposureNs >= DROP_TO_30_EXP_NS -> {
                brightSinceMs = -1L
                if (immediateDrop) {
                    dimSinceMs = -1L
                    exposureFpsThrottled = true
                } else if (dimSinceMs < 0L || nowMs < dimSinceMs) {
                    dimSinceMs = nowMs
                } else if (nowMs - dimSinceMs >= DROP_HOLD_MS) {
                    exposureFpsThrottled = true
                }
            }
            exposureNs <= RECOVER_TO_60_EXP_NS -> {
                dimSinceMs = -1L
                if (brightSinceMs < 0L || nowMs < brightSinceMs) {
                    brightSinceMs = nowMs
                } else if (nowMs - brightSinceMs >= RECOVER_HOLD_MS) {
                    exposureFpsThrottled = false
                }
            }
            else -> {
                // Deadband (8.5..16.5ms): cancel pending timers without flipping current state.
                brightSinceMs = -1L
                dimSinceMs = -1L
            }
        }
        return exposureFpsThrottled != prev
    }

    fun chooseFpsRange(logicalId: String, prefer60Fps: Boolean): Range<Int> {
        val want60 = prefer60Fps && !thermalFpsThrottled && !exposureFpsThrottled
        return try {
            val ranges = lensRegistry.getCharacteristics(logicalId)
                ?.get(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?: emptyArray()
            if (want60) {
                ranges.filter { it.lower <= 30 && it.upper == 60 }.minByOrNull { it.lower }
                    ?: ranges.filter { it.upper == 60 }.minByOrNull { it.lower }
                    ?: ranges.filter { it.upper > 60 }.minByOrNull { it.upper }
                    ?: ranges.filter { it.upper == 30 && it.lower in 10..20 }.minByOrNull { it.lower }
                    ?: Range(30, 30)
            } else {
                // PT-4: Step down 30fps preview under MODERATE (24fps) / SEVERE (15fps) thermal pressure.
                if (thermal30Tier >= 2) {
                    ranges.filter { it.upper == 15 }.minByOrNull { it.lower }
                        ?: ranges.filter { it.upper in 15..24 }.minByOrNull { it.upper }
                        ?: ranges.filter { it.upper == 30 && it.lower in 10..20 }.minByOrNull { it.lower }
                        ?: Range(30, 30)
                } else if (thermal30Tier == 1) {
                    ranges.filter { it.upper == 24 }.minByOrNull { it.lower }
                        ?: ranges.filter { it.upper == 30 && it.lower in 10..20 }.minByOrNull { it.lower }
                        ?: Range(30, 30)
                } else {
                    // Prefer variable [12,30]/[10,30]/[14,30] ranges when 60fps is off to save idle watts, queue depth & shutter lag.
                    ranges.filter { it.upper == 30 && it.lower in 10..20 }.minByOrNull { it.lower }
                        ?: ranges.filter { it.lower >= 24 && it.upper == 30 }.minByOrNull { it.lower }
                        ?: ranges.filter { it.lower <= 30 && it.upper == 30 }.minByOrNull { it.lower }
                        ?: ranges.filter { it.upper <= 30 }.maxWithOrNull(compareBy({ it.upper }, { it.lower }))
                        ?: Range(30, 30)
                }
            }
        } catch (_: Exception) {
            Range(30, 30)
        }
    }

    fun desiredPreviewSize(lens: LensInfo, fpsRange: Range<Int>, thermalStatus: Int): Size = when {
        safePreviewLensIds.contains(lens.logicalId) ||
            thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE -> lens.previewSizeSafe
        lowPreviewLensIds.contains(lens.logicalId) ||
            fpsRange.upper >= 60 -> lens.previewSize60
        else -> lens.previewSize30
    }

    /**
     * Picks the next smaller preview size when session configuration fails.
     * Records sticky downgrade only when [persistDowngrade] is true (i.e. NOT during an active vendor key trial).
     */
    fun nextDowngradeSize(lens: LensInfo, currentSize: Size, persistDowngrade: Boolean): Size? {
        val curArea = currentSize.width.toLong() * currentSize.height.toLong()
        val area60 = lens.previewSize60.width.toLong() * lens.previewSize60.height.toLong()
        val areaSafe = lens.previewSizeSafe.width.toLong() * lens.previewSizeSafe.height.toLong()
        return when {
            currentSize != lens.previewSize60 && area60 < curArea && !lowPreviewLensIds.contains(lens.logicalId) -> {
                if (persistDowngrade) lowPreviewLensIds.add(lens.logicalId)
                lens.previewSize60
            }
            currentSize != lens.previewSizeSafe && areaSafe < curArea && !safePreviewLensIds.contains(lens.logicalId) -> {
                if (persistDowngrade) safePreviewLensIds.add(lens.logicalId)
                lens.previewSizeSafe
            }
            else -> null
        }
    }

    fun configureColorSpaceIfSupported(
        dev: CameraDevice,
        sc: android.hardware.camera2.params.SessionConfiguration,
        lens: LensInfo,
        displaySupportsP3: Boolean
    ): Boolean {
        activeSessionIsP3 = false
        if (Build.VERSION.SDK_INT >= 34 && lens.supportsP3Session && displaySupportsP3) {
            try {
                sc.setColorSpace(ColorSpace.Named.DISPLAY_P3)
                if (dev.isSessionConfigurationSupported(sc)) {
                    activeSessionIsP3 = true
                } else {
                    sc.clearColorSpace()
                }
            } catch (_: Exception) {
                try { sc.clearColorSpace() } catch (_: Exception) {}
                activeSessionIsP3 = false
            }
        }
        return activeSessionIsP3
    }

    fun buildPreviewRequest(
        dev: CameraDevice,
        previewSurf: Surface,
        fpsRange: Range<Int>,
        aeAfLocked: Boolean,
        manualExposureEnabled: Boolean,
        afMeteringRects: Array<MeteringRectangle>? = null,
        aeMeteringRects: Array<MeteringRectangle>? = null,
        afTrigger: Int? = null,
        continuousAfWithRegions: Boolean = false,
        supportsAf: Boolean = true,
        forceAfAuto: Boolean = false,
        antiBandingMode: Int? = null,
        applyExtras: (CaptureRequest.Builder) -> Unit
    ): CaptureRequest {
        return dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(previewSurf)
            if (supportsAf) {
                set(
                    CaptureRequest.CONTROL_AF_MODE,
                    if (forceAfAuto || aeAfLocked || (afMeteringRects != null && !continuousAfWithRegions)) {
                        CaptureRequest.CONTROL_AF_MODE_AUTO
                    } else {
                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                    }
                )
            }
            set(CaptureRequest.CONTROL_AE_LOCK, aeAfLocked && !manualExposureEnabled)
            set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
            set(
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                antiBandingMode ?: CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO
            )
            if (supportsAf && afMeteringRects != null) {
                set(CaptureRequest.CONTROL_AF_REGIONS, afMeteringRects)
            }
            if (aeMeteringRects != null) {
                set(CaptureRequest.CONTROL_AE_REGIONS, aeMeteringRects)
            }
            if (supportsAf && afTrigger != null) {
                set(CaptureRequest.CONTROL_AF_TRIGGER, afTrigger)
            }
            applyExtras(this)
        }.build()
    }
}
