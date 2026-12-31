package dev.rawstock.cam

import android.os.PowerManager

/**
 * Strongly typed capture mode and policy table replacing scattered string comparisons
 * across Camera2, ProgramAE, UI, and Profiler paths.
 */
enum class CaptureMode(
    val wireName: String,
    val displayLabel: String,
    val isBurst: Boolean,
    val isSuperRes: Boolean,
    val forcesFp32: Boolean,
    val forcesUltraHdrRgb: Boolean,
    val forcesLumaGainMap: Boolean,
    val isInternal: Boolean = false
) {
    SINGLE(
        wireName = "SINGLE",
        displayLabel = "单拍",
        isBurst = false,
        isSuperRes = false,
        forcesFp32 = false,
        forcesUltraHdrRgb = false,
        forcesLumaGainMap = false
    ),
    HDR_PLUS(
        wireName = "HDR+",
        displayLabel = "HDR+",
        isBurst = true,
        isSuperRes = false,
        forcesFp32 = false,
        forcesUltraHdrRgb = false,
        forcesLumaGainMap = false
    ),
    SR2X(
        wireName = "SR2x",
        displayLabel = "超清",
        isBurst = true,
        isSuperRes = true,
        forcesFp32 = false,
        forcesUltraHdrRgb = false,
        forcesLumaGainMap = true
    ),
    ULTRA(
        wireName = "ULTRA",
        displayLabel = "极致",
        isBurst = true,
        isSuperRes = true,
        forcesFp32 = true,
        forcesUltraHdrRgb = true,
        forcesLumaGainMap = false
    ),
    DIAG(
        wireName = "DIAG",
        displayLabel = "诊断",
        isBurst = false,
        isSuperRes = false,
        forcesFp32 = false,
        forcesUltraHdrRgb = false,
        forcesLumaGainMap = false,
        isInternal = true
    );

    companion object {
        val USER_MODES: List<CaptureMode> = listOf(SINGLE, HDR_PLUS, SR2X, ULTRA)

        fun fromWire(raw: String?): CaptureMode = when (raw) {
            "HDR+" -> HDR_PLUS
            "SR2x" -> SR2X
            "ULTRA" -> ULTRA
            "DIAG" -> DIAG
            else -> SINGLE
        }

        fun fromUserWire(raw: String?): CaptureMode {
            val m = fromWire(raw)
            return if (m.isInternal) SINGLE else m
        }
    }
}

/** Consolidated per-mode frame budgets, exposure ceilings, and memory trim policies. */
object CaptureModePolicy {
    fun expectedBurstCount(
        mode: CaptureMode,
        thermalStatus: Int,
        hdrBurstPref: Int,
        thermalHeadroom10s: Float = ThermalHeadroomCache.peek()
    ): Int {
        val headroomWarm = (thermalHeadroom10s.isFinite() && thermalHeadroom10s >= 0.85f) ||
            ThermalHeadroomCache.isThermalSlopeElevated(thermalHeadroom10s)
        val effThermal = if (headroomWarm && thermalStatus < PowerManager.THERMAL_STATUS_MODERATE) {
            PowerManager.THERMAL_STATUS_MODERATE
        } else {
            thermalStatus
        }
        return when (mode) {
            CaptureMode.ULTRA -> when {
                effThermal >= PowerManager.THERMAL_STATUS_SEVERE -> 6
                effThermal >= PowerManager.THERMAL_STATUS_MODERATE -> 8
                else -> 10
            }
            CaptureMode.HDR_PLUS -> when (hdrBurstPref) {
                1 -> if (effThermal >= PowerManager.THERMAL_STATUS_SEVERE) 2 else 3
                2 -> when {
                    effThermal >= PowerManager.THERMAL_STATUS_SEVERE -> 2
                    effThermal >= PowerManager.THERMAL_STATUS_MODERATE -> 5
                    else -> 6
                }
                else -> when {
                    effThermal >= PowerManager.THERMAL_STATUS_SEVERE -> 2
                    effThermal >= PowerManager.THERMAL_STATUS_MODERATE -> 4
                    else -> 6
                }
            }
            CaptureMode.SR2X -> if (effThermal >= PowerManager.THERMAL_STATUS_SEVERE) 3 else 6
            CaptureMode.SINGLE, CaptureMode.DIAG -> 1
        }
    }

    fun minMergeFrames(mode: CaptureMode): Int = when (mode) {
        CaptureMode.ULTRA, CaptureMode.SR2X -> 2
        CaptureMode.HDR_PLUS -> 2
        CaptureMode.SINGLE, CaptureMode.DIAG -> 1
    }

    fun hdrHeadroomStops(mode: CaptureMode, headroomLevel: Int): Float {
        if (mode == CaptureMode.ULTRA) return 3.5f
        return when (headroomLevel) {
            0 -> if (mode == CaptureMode.HDR_PLUS) 2.0f else 1.5f
            2 -> when (mode) {
                CaptureMode.HDR_PLUS -> 3.5f
                CaptureMode.SR2X -> 2.4f
                else -> 3.2f
            }
            else -> when (mode) {
                CaptureMode.HDR_PLUS -> 2.8f
                CaptureMode.SR2X -> 1.8f
                else -> 2.3f
            }
        }
    }

    fun localContrast(mode: CaptureMode, localContrastLevel: Int): Double = when {
        localContrastLevel == 1 -> 0.32
        localContrastLevel == 2 -> 0.44
        mode == CaptureMode.ULTRA -> 0.25
        else -> 0.21
    }

    fun jpegQuality(mode: CaptureMode): Int = if (mode == CaptureMode.ULTRA) 98 else 95

    fun trimDelayMs(mode: CaptureMode): Long = when (mode) {
        CaptureMode.SINGLE, CaptureMode.DIAG -> 3_600L
        CaptureMode.ULTRA -> 8_000L
        CaptureMode.HDR_PLUS, CaptureMode.SR2X -> 8_000L
    }

    fun paeBurstCapsSec(mode: CaptureMode, stability: StabilityTier): Pair<Double, Double>? = when (mode) {
        CaptureMode.ULTRA -> {
            val perFrame = if (stability == StabilityTier.TRIPOD) 0.060 else 0.032
            val total = if (stability == StabilityTier.TRIPOD) 0.550 else 0.320
            perFrame to total
        }
        CaptureMode.SR2X -> {
            val perFrame = if (stability == StabilityTier.TRIPOD) 0.060 else 0.040
            val total = if (stability == StabilityTier.TRIPOD) 0.360 else 0.240
            perFrame to total
        }
        CaptureMode.HDR_PLUS -> {
            val perFrame = if (stability == StabilityTier.TRIPOD) 0.100 else 0.060
            val total = if (stability == StabilityTier.TRIPOD) 0.500 else 0.360
            perFrame to total
        }
        CaptureMode.SINGLE, CaptureMode.DIAG -> null
    }

    fun hardAbsCapSec(mode: CaptureMode, stability: StabilityTier, paeMode: Int): Double = when {
        mode == CaptureMode.ULTRA -> if (stability == StabilityTier.TRIPOD) 0.090 else 0.050
        mode == CaptureMode.SR2X -> if (stability == StabilityTier.TRIPOD) 0.100 else 0.060
        stability == StabilityTier.TRIPOD -> 0.250
        paeMode == PaeProfile.EXTREME_LOW_ISO -> 0.160
        else -> 0.100
    }

    fun lowLightCapNs(mode: CaptureMode, stability: StabilityTier): Long = when (mode) {
        CaptureMode.ULTRA -> if (stability == StabilityTier.TRIPOD) 90_000_000L else 50_000_000L
        CaptureMode.SR2X -> if (stability == StabilityTier.TRIPOD) 100_000_000L else 60_000_000L
        CaptureMode.HDR_PLUS -> if (stability == StabilityTier.TRIPOD) 120_000_000L else 80_000_000L
        CaptureMode.SINGLE, CaptureMode.DIAG -> if (stability == StabilityTier.TRIPOD) 250_000_000L else 125_000_000L
    }
}

/** 3-state GPU FP16 compute policy matching Rust `cam_gpu::F16Policy`. */
enum class F16PolicyMode(val wire: String, val badge: String) {
    AUTO("auto", "自动·自检"),
    FORCE_F16("force_f16", "强制 FP16"),
    FORCE_F32("force_f32", "强制 FP32");

    fun next(): F16PolicyMode = when (this) {
        AUTO -> FORCE_F16
        FORCE_F16 -> FORCE_F32
        FORCE_F32 -> AUTO
    }

    companion object {
        fun fromWire(raw: String?): F16PolicyMode = when (raw?.lowercase()) {
            "force_f16", "f16" -> FORCE_F16
            "force_f32", "f32" -> FORCE_F32
            else -> AUTO
        }
    }
}

/** Manual or automatic mains anti-banding preference (`T1-7`). */
enum class AntiBandingPref(val code: Int, val label: String) {
    AUTO(0, "自动检测"),
    HZ_50(1, "50Hz"),
    HZ_60(2, "60Hz");

    fun next(): AntiBandingPref = when (this) {
        AUTO -> HZ_50
        HZ_50 -> HZ_60
        HZ_60 -> AUTO
    }

    companion object {
        fun fromCode(code: Int): AntiBandingPref = entries.firstOrNull { it.code == code } ?: AUTO
    }
}
