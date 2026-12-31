package dev.rawstock.cam

import android.hardware.camera2.params.TonemapCurve
import java.util.Locale
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.roundToLong

enum class StabilityTier(val label: String, val shortLabel: String) {
    TRIPOD("极稳支撑", "极稳"),
    STEADY("稳持屏息", "稳"),
    HANDHELD("正常手持", "手持"),
    MOVING("移动晃动", "动")
}

enum class MeteringMode(
    val code: Int,
    val shortLabel: String,
    val displayLabel: String,
    val glyph: String,
    val desc: String
) {
    EVALUATIVE(0, "评价", "多区评价", "◎", "全画面多区域评估，兼顾明暗与主体（HAL 3A 原生）"),
    CENTER_WEIGHTED(1, "中央", "中央重点", "◉", "重点照顾画面中心约 50% 区域，适合人像与静物"),
    SPOT(2, "点测", "点测光", "⌖", "精准测量约 6% 核心小区域，可联动对焦点"),
    AVERAGE(3, "平均", "全帧平均", "▭", "全画面等权平均测光，适合光比均匀的风光/翻拍"),
    HIGHLIGHT(4, "高光", "高光重点", "☀", "闭环微调预览 EV 压制亮部死白（所见即所得，优先于正 ETTR）");

    companion object {
        fun fromCode(code: Int): MeteringMode = entries.firstOrNull { it.code == code } ?: EVALUATIVE
    }
}

object PaeProfile {
    const val BALANCED_LOW_ISO = 0  // 防抖低ISO（默认：优先压低ISO，严格保证安全快门）
    const val EXTREME_LOW_ISO = 1   // 极限低ISO（稳持/支撑时再放慢0.7EV，注意主体运动）
    const val ACTION_FAST = 2       // 抓拍防糊（收紧1.0EV快门，凝固行人/宠物）
    const val HAL_AUTO = 3          // 原厂AE（旁路程序曝光，用于A/B对比）

    fun badge(mode: Int): String = when (mode) {
        EXTREME_LOW_ISO -> "极限低ISO"
        ACTION_FAST -> "抓拍防糊"
        HAL_AUTO -> "原厂AE"
        else -> "防抖低ISO"
    }

    fun shortTag(mode: Int): String = when (mode) {
        EXTREME_LOW_ISO -> "极低ISO"
        ACTION_FAST -> "抓拍"
        HAL_AUTO -> "原厂AE"
        else -> "防抖AE"
    }
}

data class PaeSolution(
    val shutterNs: Long,
    val iso: Int,
    val postRawBoost: Int,
    val safeShutterNs: Long,
    val hardFloorNs: Long,
    val halExposureNs: Long,
    val halIso: Int,
    val halBoost: Int,
    val equivFocal35mm: Float,
    val stability: StabilityTier,
    val gyroRadS: Float,
    val oisActive: Boolean,
    val lowLightExtended: Boolean,
    val flickerSnapped: Boolean,
    val bypassed: Boolean,
    val note: String,
    val ettrActive: Boolean = false,
    val ettrShiftEv: Float = 0f,
    val ettrClipPct: Float = 0f,
    val ettrSpecularBypass: Boolean = false
) {
    val evSavedStops: Double
        get() {
            if (bypassed || halIso <= 0 || iso <= 0) return 0.0
            val halEff = halIso.toDouble() * halBoost.coerceAtLeast(1)
            val paeEff = iso.toDouble() * postRawBoost.coerceAtLeast(1)
            return ln(halEff / paeEff.coerceAtLeast(1.0)) / ln(2.0)
        }
}

data class EttrReading(
    val shiftEv: Float,
    val anchorLin: Float,
    val p990Lin: Float,
    val clipFrac: Float,
    val specularBypass: Boolean,
    val targetCeiling: Float,
    val p10Vf: Float = 0.25f,
    val p50Vf: Float = 0.45f,
    val p95Vf: Float = 0.85f
)

data class TimestampedEttrReading(
    val reading: EttrReading,
    val timestampMs: Long
)

/**
 * Controlled asymmetric backlit photon-bracketing plan for multi-frame ULTRA captures:
 * Computes a shutter-only positive base push (`+0.50..+0.70 EV`) while strictly anchoring BOTH
 * `-1.25 EV` and `-2.50 EV` short brackets to the UNPUSHED base exposure so highlight recovery is
 * never eroded. Reversible and inhibited whenever any safety/feasibility gate fails.
 */
data class AsymmetricBacklitPlan(
    val eligible: Boolean,
    val inhibitReason: String,
    val requestedEv: Float,
    val unpushedExpNs: Long,
    val unpushedIso: Int,
    val unpushedBoost: Int,
    val pushedExpNs: Long,
    val pushedIso: Int,
    val pushedBoost: Int
)

/**
 * Closed-loop pre-LUT Highlight-Anchored Auto-ETTR Analyzer.
 *
 * Uses the live Display P3 pre-LUT preview buffer (`64x48`), inverts `CaptureResult.TONEMAP_CURVE`
 * back to estimated scene-linear radiance, divides by live AWB gains to locate the true pre-WB
 * raw sensor bottleneck channel (plus P3 gamut guard), grants a small specular pinpoint budget,
 * and applies asymmetric EMA smoothing (fast highlight rescue, smooth rightward push).
 */
class EttrAnalyzer {
    private val lock = Any()
    private var generation = 0L
    private var smoothedEv = 0f
    private var lastReading: EttrReading? = null
    private var lastReadingMs = 0L
    private var cachedCurveArr: FloatArray? = null
    private val cachedLinLut = FloatArray(256)
    private val scratchLinLut = FloatArray(256)
    private val scratchHist = IntArray(256)
    private val scratchLumaHist = IntArray(256)
    private var scratchCurveArr = FloatArray(0)

    private val oetfToLin = FloatArray(256) { i ->
        ColorimetryGenerated.srgbOetfToLinear(i / 255.0f)
    }
    private val linToOetfByte1024 = IntArray(1024) { i ->
        (ColorimetryGenerated.linearToSrgbOetf(i / 1023.0f) * 255.0f + 0.5f).toInt().coerceIn(0, 255)
    }

    fun currentGeneration(): Long = synchronized(lock) { generation }

    fun reset() {
        synchronized(lock) {
            generation++
            smoothedEv = 0f
            lastReading = null
            lastReadingMs = 0L
            cachedCurveArr = null
        }
    }

    fun latest(): EttrReading? = synchronized(lock) { lastReading }

    fun latestTimestamped(): TimestampedEttrReading? = synchronized(lock) {
        lastReading?.let { TimestampedEttrReading(it, lastReadingMs) }
    }

    private fun evalInvTonemapArr(pts: FloatArray, count: Int, yTarget: Float): Float {
        if (count < 2) return yTarget
        // Flat shoulder / clipped white maps strictly to 1.0 so specular bypass & clipping work!
        if (yTarget >= 1.0f - 1e-4f) return 1.0f
        val x0 = pts[0]
        val y0 = pts[1]
        if (yTarget <= y0) return x0.coerceIn(0f, 1f)
        var prevX = x0
        var prevY = y0
        for (i in 1 until count) {
            val px = pts[i * 2]
            val py = pts[i * 2 + 1]
            if (yTarget <= py) {
                val dy = (py - prevY).coerceAtLeast(1e-6f)
                val t = ((yTarget - prevY) / dy).coerceIn(0f, 1f)
                return (prevX + (px - prevX) * t).coerceIn(0f, 1f)
            }
            prevX = px
            prevY = py
        }
        return 1.0f
    }

    fun analyzeRgba(
        rgba: ByteArray,
        w: Int,
        h: Int,
        tonemapCurve: TonemapCurve?,
        wbGainR: Float,
        wbGainB: Float,
        hwHdrActive: Boolean,
        inputConvertedFromSrgb: Boolean = false,
        expectedGen: Long? = null,
        commitTimestampMs: Long = 0L,
        shouldCommit: (() -> Boolean)? = null
    ): EttrReading? {
        val nPx = w * h
        if (nPx <= 0 || rgba.size < nPx * 4) {
            return null
        }
        // Build/reuse 256-entry OETF -> linear scene-radiance estimate with zero per-call heap allocs.
        val linLut = scratchLinLut
        val nPts = tonemapCurve?.getPointCount(TonemapCurve.CHANNEL_GREEN) ?: 0
        val hist = scratchHist
        val lumaHist = scratchLumaHist
        synchronized(lock) {
            java.util.Arrays.fill(hist, 0)
            java.util.Arrays.fill(lumaHist, 0)
            if (tonemapCurve != null && nPts >= 2) {
                val needed = nPts * 2
                if (scratchCurveArr.size < needed) scratchCurveArr = FloatArray(needed)
                tonemapCurve.copyColorCurve(TonemapCurve.CHANNEL_GREEN, scratchCurveArr, 0)
                val prev = cachedCurveArr
                var matches = prev != null && prev.size == needed
                if (matches) {
                    for (idx in 0 until needed) {
                        if (prev!![idx] != scratchCurveArr[idx]) {
                            matches = false
                            break
                        }
                    }
                }
                if (matches) {
                    System.arraycopy(cachedLinLut, 0, linLut, 0, 256)
                } else {
                    for (i in 0..255) {
                        linLut[i] = if (i == 255) 1.0f else evalInvTonemapArr(scratchCurveArr, nPts, i / 255.0f)
                    }
                    cachedCurveArr = scratchCurveArr.copyOf(needed)
                    System.arraycopy(linLut, 0, cachedLinLut, 0, 256)
                }
            } else {
                System.arraycopy(oetfToLin, 0, linLut, 0, 256)
            }

            val gR = wbGainR.takeIf { it.isFinite() && it > 0.3f }?.coerceIn(0.5f, 4.5f) ?: 1.8f
            val gB = wbGainB.takeIf { it.isFinite() && it > 0.3f }?.coerceIn(0.5f, 4.5f) ?: 1.6f
            var clipCount = 0
            val p2s = ColorimetryGenerated.P3_TO_SRGB_ROW_MAJOR

            for (i in 0 until nPx) {
                val base = i * 4
                var rb = rgba[base].toInt() and 0xFF
                var gb = rgba[base + 1].toInt() and 0xFF
                var bb = rgba[base + 2].toInt() and 0xFF
                if (inputConvertedFromSrgb) {
                    // Recover exact native camera sRGB code values before inverting Spectra's sRGB
                    // TONEMAP_CURVE, preventing Display P3 conversion from underestimating clipped red by 19%!
                    val pr = oetfToLin[rb]
                    val pg = oetfToLin[gb]
                    val pb = oetfToLin[bb]
                    val sr = (p2s[0] * pr + p2s[1] * pg + p2s[2] * pb).coerceIn(0f, 1f)
                    val sg = (p2s[3] * pr + p2s[4] * pg + p2s[5] * pb).coerceIn(0f, 1f)
                    val sb = (p2s[6] * pr + p2s[7] * pg + p2s[8] * pb).coerceIn(0f, 1f)
                    rb = linToOetfByte1024[(sr * 1023.0f + 0.5f).toInt().coerceIn(0, 1023)]
                    gb = linToOetfByte1024[(sg * 1023.0f + 0.5f).toInt().coerceIn(0, 1023)]
                    bb = linToOetfByte1024[(sb * 1023.0f + 0.5f).toInt().coerceIn(0, 1023)]
                }
                val rLin = linLut[rb]
                val gLin = linLut[gb]
                val bLin = linLut[bb]
                // Raw pre-WB sensor channel bottleneck + post-WB native gamut saturation guard
                val maxRawEst = maxOf(rLin / gR, gLin, bLin / gB)
                val maxPost = maxOf(rLin, gLin, bLin)
                if (maxRawEst >= 0.96f || maxPost >= 0.995f) clipCount++
                val hVal = maxOf(maxRawEst, maxPost * 0.90f).coerceIn(0f, 1f)
                val bin = (hVal * 255.0f + 0.5f).toInt().coerceIn(0, 255)
                hist[bin]++
                // Zero-cost OETF luma shadow percentile bin (BT.709 integer weights: 54/183/19 / 256).
                val lumaBin = ((rb * 54 + gb * 183 + bb * 19 + 128) ushr 8).coerceIn(0, 255)
                lumaHist[lumaBin]++
            }

            fun percentileFrom(hArr: IntArray, frac: Double): Float {
                val target = (frac * nPx).toInt().coerceIn(1, nPx)
                var acc = 0
                for (b in 0..255) {
                    acc += hArr[b]
                    if (acc >= target) return b / 255.0f
                }
                return 1.0f
            }

            val p10Vf = percentileFrom(lumaHist, 0.10)
            val p50Vf = percentileFrom(lumaHist, 0.50)
            val p95Vf = percentileFrom(lumaHist, 0.95)
            val p990 = percentileFrom(hist, 0.990)
            val p992 = percentileFrom(hist, 0.992)
            val p996 = percentileFrom(hist, 0.996)
            val p998 = percentileFrom(hist, 0.998)
            val clipFrac = clipCount.toFloat() / nPx.toFloat()
            val specularBypass = p998 >= 0.95f && p990 < 0.72f && clipFrac <= 0.012f
            val anchor = if (specularBypass) p992 else p996
            val targetCeiling = 0.86f
            // Tighter Spectra ADRC shoulder guard prevents over-pushing speculars into clip.
            val maxPushEv = if (hwHdrActive) 0.75f else 1.35f

            // Smooth proportional pullback ramp across clipFrac instead of hard step discontinuity.
            val rawAnchorEv = (ln(targetCeiling.toDouble() / anchor.coerceAtLeast(0.03f).toDouble()) / ln(2.0)).toFloat()
                .coerceIn(-1.0f, maxPushEv)
            val desiredEv = when {
                clipFrac >= 0.020f -> -((clipFrac - 0.008f) * 22.0f).coerceIn(0.30f, 1.0f)
                clipFrac >= 0.008f && !specularBypass -> {
                    val t = ((clipFrac - 0.008f) / 0.012f).coerceIn(0f, 1f)
                    rawAnchorEv + t * (-0.30f - rawAnchorEv)
                }
                else -> rawAnchorEv
            }

            // P2-04: Validate analyzer generation AND caller freshness strictly inside `lock`
            // BEFORE mutating `smoothedEv`, `lastReading`, or `lastReadingMs` so a concurrent reset
            // can never be overwritten by an obsolete meter job!
            if ((expectedGen != null && generation != expectedGen) || (shouldCommit != null && !shouldCommit())) {
                return null
            }

            val prev = smoothedEv
            val alpha = if (desiredEv < prev) 0.60f else 0.25f
            val cand = prev + alpha * (desiredEv - prev)
            // ±0.08 EV hysteresis deadband prevents frame-to-frame micro-oscillation near highlight thresholds.
            val smoothed = if (abs(desiredEv - prev) < 0.08f) prev else cand.coerceIn(-1.0f, maxPushEv)
            smoothedEv = smoothed
            val res = EttrReading(smoothed, anchor, p990, clipFrac, specularBypass, targetCeiling, p10Vf, p50Vf, p95Vf)
            lastReading = res
            lastReadingMs = commitTimestampMs
            return res
        }
    }
}

/**
 * Pure, hardware-grounded Program AE solver.
 *
 * Objective: minimize ISO (maximize photon SNR) while strictly respecting per-focal-length
 * handheld/OIS safe shutter speed, real-time gyroscope stability, burst motion limits,
 * regional mains anti-banding multiples, and exact exposure product invariance.
 */
object ProgramAeSolver {
    private val SIXTY_HZ_COUNTRIES = setOf("US", "CA", "MX", "TW", "PH", "BR", "SA", "KR", "CO", "PE")

    fun mainsHzForLocale(locale: Locale = Locale.getDefault()): Int {
        return if (SIXTY_HZ_COUNTRIES.contains(locale.country.uppercase(Locale.US))) 60 else 50
    }

    fun computeEquivFocal35mm(
        focalMm: Float,
        physWidthMm: Float,
        physHeightMm: Float,
        fallbackLabel: String
    ): Float {
        if (focalMm > 0.5f && physWidthMm > 1.0f && physHeightMm > 1.0f) {
            val diag = hypot(physWidthMm.toDouble(), physHeightMm.toDouble())
            if (diag > 1.0) {
                val eq = (focalMm.toDouble() * (43.2666153 / diag)).toFloat()
                if (eq.isFinite() && eq in 8f..400f) return eq
            }
        }
        return when (fallbackLabel) {
            "0.6×" -> 14.0f
            "5×" -> 115.0f
            "前置" -> 21.0f
            else -> 23.0f
        }
    }

    /**
     * Computes `(safeShutterNs, hardFloorNs)` for the effective 35mm focal length, OIS state,
     * gyroscope stability tier, capture mode (`SINGLE` | `HDR+` | `SR2x`), and user PAE profile.
     */
    fun computeSafeShutterNs(
        equivFocal35mm: Float,
        totalZoom: Float,
        oisActive: Boolean,
        stability: StabilityTier,
        captureMode: String,
        paeMode: Int,
        burstCount: Int
    ): Pair<Long, Long> {
        val fEff = (equivFocal35mm * totalZoom.coerceAtLeast(1.0f)).coerceIn(10f, 1200f)
        // Reciprocal rule with smartphone shutter-tap & high-res pixel-peeping margin: 1 / (1.35 * f_eff)
        val baseSec = 1.0 / (1.35 * fEff.toDouble())

        val oisStops = if (oisActive) {
            when (captureMode) {
                "SR2x", "ULTRA" -> when (stability) {
                    StabilityTier.TRIPOD -> 2.5
                    StabilityTier.STEADY -> 1.65
                    StabilityTier.HANDHELD -> 1.35
                    StabilityTier.MOVING -> 0.0
                }
                "HDR+" -> when (stability) {
                    StabilityTier.TRIPOD -> 2.5
                    StabilityTier.STEADY -> 1.85
                    StabilityTier.HANDHELD -> 1.35
                    StabilityTier.MOVING -> 0.0
                }
                else -> when (stability) {
                    StabilityTier.TRIPOD -> 3.0
                    StabilityTier.STEADY -> 2.2
                    StabilityTier.HANDHELD -> 1.65
                    StabilityTier.MOVING -> 0.3
                }
            }
        } else {
            when (captureMode) {
                "SR2x", "ULTRA" -> when (stability) {
                    StabilityTier.TRIPOD -> 0.7
                    StabilityTier.STEADY -> 0.0
                    StabilityTier.HANDHELD -> -0.5
                    StabilityTier.MOVING -> -1.2
                }
                "HDR+" -> when (stability) {
                    StabilityTier.TRIPOD -> 1.0
                    StabilityTier.STEADY -> 0.0
                    StabilityTier.HANDHELD -> -0.3
                    StabilityTier.MOVING -> -1.0
                }
                else -> when (stability) {
                    StabilityTier.TRIPOD -> 1.5
                    StabilityTier.STEADY -> 0.3
                    StabilityTier.HANDHELD -> 0.0
                    StabilityTier.MOVING -> -0.7
                }
            }
        }

        val profileDelta = when (paeMode) {
            PaeProfile.EXTREME_LOW_ISO -> when (stability) {
                StabilityTier.TRIPOD -> 1.0
                StabilityTier.STEADY -> 0.7
                StabilityTier.HANDHELD -> 0.3
                StabilityTier.MOVING -> 0.0
            }
            PaeProfile.ACTION_FAST -> -1.0
            else -> 0.0
        }

        var safeSec = baseSec * 2.0.pow(oisStops + profileDelta)

        // Subject-motion & handheld ceiling (prevents ultra-wide from dragging to 1/2s where people blur!)
        val motionCapSec = when (paeMode) {
            PaeProfile.EXTREME_LOW_ISO -> when (stability) {
                StabilityTier.TRIPOD -> 0.200 // 1/5s
                StabilityTier.STEADY -> 0.100 // 1/10s
                StabilityTier.HANDHELD -> 0.060 // 1/16.7s
                StabilityTier.MOVING -> 0.025 // 1/40s
            }
            PaeProfile.ACTION_FAST -> when (stability) {
                StabilityTier.TRIPOD -> 0.040 // 1/25s
                StabilityTier.STEADY -> 0.020 // 1/50s
                StabilityTier.HANDHELD -> 0.010 // 1/100s
                StabilityTier.MOVING -> 0.005 // 1/200s
            }
            else -> when (stability) {
                StabilityTier.TRIPOD -> 0.100 // 1/10s
                StabilityTier.STEADY -> 0.050 // 1/20s (exact 50Hz/100Hz multiple, rock-solid 1x/2x)
                StabilityTier.HANDHELD -> 0.040 // 1/25s
                StabilityTier.MOVING -> 0.020 // 1/50s
            }
        }
        safeSec = safeSec.coerceAtMost(motionCapSec)

        // Multi-frame burst duration & alignment sharpness ceiling
        val modeEnum = CaptureMode.fromWire(captureMode)
        CaptureModePolicy.paeBurstCapsSec(modeEnum, stability)?.let { (perFrameCap, totalCap) ->
            safeSec = safeSec.coerceAtMost(minOf(perFrameCap, totalCap / burstCount.coerceAtLeast(1)))
        }

        val extStops = when {
            stability == StabilityTier.MOVING -> 0.0
            paeMode == PaeProfile.ACTION_FAST -> 0.0
            paeMode == PaeProfile.EXTREME_LOW_ISO -> 1.0
            else -> 0.7
        }
        val hardAbsCapSec = CaptureModePolicy.hardAbsCapSec(modeEnum, stability, paeMode)
        val hardFloorSec = (safeSec * 2.0.pow(extStops)).coerceAtMost(hardAbsCapSec)

        val safeNs = (safeSec * 1e9).roundToLong().coerceAtLeast(100_000L)
        val floorNs = (hardFloorSec * 1e9).roundToLong().coerceAtLeast(safeNs)
        return safeNs to floorNs
    }

    /**
     * Quantizes shutter to a clean anti-banding multiple without sacrificing nearly a full stop of
     * photons on OIS telephoto lenses (e.g. avoids slashing 16.6 ms -> 10.0 ms on 5× OIS, preferring
     * a tiny <= 22% snap-up to 20.0 ms = 1/50 s within `maxSnapUpNs` when ISO is elevated!).
     */
    private fun maybeSnapAntiBanding(
        targetNs: Long,
        product: Double,
        minExpNs: Long,
        minIso: Int,
        maxAnalogIso: Int,
        hz: Int,
        maxSnapUpNs: Long = targetNs
    ): Long {
        val halfCycleNs = if (hz == 60) 8_333_333L else 10_000_000L
        if (targetNs < halfCycleNs || targetNs > 250_000_000L) return targetNs
        val k = floor(targetNs.toDouble() / halfCycleNs.toDouble()).toInt().coerceAtLeast(1)
        val downNs = k.toLong() * halfCycleNs
        // If already at (or within 2% of) a valid anti-banding multiple, keep it exact instead
        // of pushing e.g. 50ms -> 60ms or 100ms -> 110ms past motionCapSec!
        if (downNs >= minExpNs && targetNs - downNs <= (halfCycleNs * 0.02).toLong()) {
            return downNs
        }
        val rawIso = product / targetNs.toDouble()
        val upNs = (k + 1).toLong() * halfCycleNs
        if (upNs > targetNs && upNs <= maxSnapUpNs && rawIso >= minIso * 1.25) {
            return upNs
        }
        // Never manufacture a fake non-multiple by clamping an infeasible downNs up to minExpNs!
        if (downNs < minExpNs) return targetNs
        val snapped = downNs
        if (snapped >= targetNs) return targetNs
        val ratio = targetNs.toDouble() / snapped.toDouble()
        val snappedIso = product / snapped.toDouble()
        val maxDownRatio = if (snappedIso > minIso * 2.0) 1.35 else 1.50
        if (ratio > maxDownRatio) return targetNs
        if (snappedIso <= maxAnalogIso.toDouble() && (rawIso >= minIso * 1.08 || ratio <= 1.25)) {
            return snapped
        }
        return targetNs
    }

    /**
     * Mode-, bracket-, LOFIC-, and shadow-aware Auto-ETTR negative pullback ceiling (`<= 0 EV`).
     * P1-12:
     * - Removes both legacy `-0.15 EV` / `-0.10 EV` negative floors so backlit SINGLE rooms stay
     *   at `0.0 EV` (zero shadow crushing & zero pointless `ETTR_RESCUE` stall).
     * - Retains a bounded severe-clipping rescue (`clipFrac >= 0.08` or `p95 >= 0.96`) on unbracketed
     *   `SR2X` and `SINGLE` when highlight protection is genuinely needed without reliable short brackets.
     */
    fun ettrPullbackCapEv(
        mode: CaptureMode,
        hasShortBrackets: Boolean,
        loficActive: Boolean,
        p10Vf: Float,
        p50Vf: Float = 0.45f,
        clipFrac: Float = 0.0f,
        p95Vf: Float = 0.70f
    ): Float {
        val p10 = if (p10Vf.isFinite()) p10Vf else 0.25f
        val p50 = if (p50Vf.isFinite()) p50Vf else 0.45f
        val cf = if (clipFrac.isFinite()) clipFrac.coerceIn(0f, 1f) else 0f
        val p95 = if (p95Vf.isFinite()) p95Vf.coerceIn(0f, 1f) else 0.70f
        val u10 = ((p10 - 0.08f) / (0.22f - 0.08f)).coerceIn(0f, 1f)
        val s10 = u10 * u10 * (3f - 2f * u10)
        val u50 = ((p50 - 0.24f) / (0.42f - 0.24f)).coerceIn(0f, 1f)
        val s50 = u50 * u50 * (3f - 2f * u50)
        val q = minOf(s10, s50)
        val severeClip = (cf >= 0.08f) || (p95 >= 0.96f && cf >= 0.04f)
        if ((mode == CaptureMode.ULTRA || mode == CaptureMode.HDR_PLUS) && hasShortBrackets) {
            val baseBracketCap = if (loficActive) -0.20f else -0.35f
            return (baseBracketCap * q).coerceIn(-0.35f, 0.0f)
        }
        if (mode == CaptureMode.SR2X) {
            val baseSrCap = if (loficActive) -0.45f else -0.65f
            val rescue = if (severeClip && !loficActive) -0.35f else 0.0f
            return minOf(baseSrCap * q, rescue).coerceIn(-0.65f, 0.0f)
        }
        val baseSingleCap = if (loficActive) -0.55f else -0.70f
        val singleRescue = if (severeClip && !loficActive) -0.30f else 0.0f
        return minOf(baseSingleCap * q, singleRescue).coerceIn(-0.70f, 0.0f)
    }

    /**
     * Controlled opt-in asymmetric backlit photon-bracketing pilot (`+0.50..+0.70 EV`, shutter-only)
     * for ULTRA multi-frame captures.
     * Fails closed unless explicit pilot opt-in, Auto-ETTR, AE settle, positive non-moving gyro
     * stability, fresh pre-shutter dark+bright evidence, clean low-ISO envelope, feasible distinct
     * shorts anchored to the true UNPUSHED base, AND flicker-safe post-snap gain in `[0.50, 0.70] EV`
     * all hold simultaneously!
     */
    fun planAsymmetricBacklitPush(
        pilotEnabled: Boolean,
        autoEttrEnabled: Boolean,
        aeSettled: Boolean,
        mode: CaptureMode,
        manualExposure: Boolean,
        evOffset: Int,
        meteringMode: MeteringMode,
        baseRepeats: Int,
        includeMinus125: Boolean,
        includeMinus25: Boolean,
        unpushedExpNs: Long,
        unpushedIso: Int,
        unpushedBoost: Int,
        safeShutterNs: Long,
        minExpNs: Long,
        maxExpNs: Long,
        minIso: Int,
        maxIso: Int,
        stability: StabilityTier,
        gyroRadS: Float,
        mainsHz: Int,
        ettrSnap: TimestampedEttrReading?,
        nowMs: Long
    ): AsymmetricBacklitPlan {
        fun deny(reason: String) = AsymmetricBacklitPlan(
            eligible = false,
            inhibitReason = reason,
            requestedEv = 0f,
            unpushedExpNs = unpushedExpNs,
            unpushedIso = unpushedIso,
            unpushedBoost = unpushedBoost,
            pushedExpNs = unpushedExpNs,
            pushedIso = unpushedIso,
            pushedBoost = unpushedBoost
        )
        if (!pilotEnabled) return deny("pilot_disabled_by_default")
        if (!autoEttrEnabled) return deny("auto_ettr_off")
        if (!aeSettled) return deny("ae_unsettled")
        if (mode != CaptureMode.ULTRA) return deny("mode_not_ultra")
        if (manualExposure) return deny("manual_exposure")
        if (evOffset != 0) return deny("user_ev_offset")
        if (meteringMode == MeteringMode.HIGHLIGHT) return deny("highlight_metering")
        if (baseRepeats < 4) return deny("base_repeats_lt_4")
        if (!includeMinus125 || !includeMinus25) return deny("dual_shorts_unavailable")
        if (stability == StabilityTier.MOVING || !gyroRadS.isFinite() || gyroRadS < 0f || gyroRadS > 0.18f) {
            return deny("stability_unverified_or_moving")
        }
        if (unpushedExpNs <= 0L || unpushedIso <= 0) return deny("invalid_unpushed_base")
        if (unpushedIso > 400 || unpushedBoost > 100) return deny("outside_low_iso_envelope")
        if (ettrSnap == null) return deny("no_ettr_reading")
        val ageMs = nowMs - ettrSnap.timestampMs
        if (ettrSnap.timestampMs <= 0L || ageMs < 0L || ageMs > 1500L) return deny("stale_ettr_reading")
        val r = ettrSnap.reading
        val darkBacklit = r.p10Vf <= 0.14f && r.p50Vf <= 0.36f
        val brightHighlight = r.p95Vf >= 0.72f || r.clipFrac >= 0.015f
        if (!darkBacklit) return deny("not_dark_shadow")
        if (!brightHighlight) return deny("not_high_dr")

        // Verify both shorts anchored to the TRUE UNPUSHED base are physically feasible and distinct.
        val unpushedRawProd = unpushedExpNs.toDouble() * unpushedIso.toDouble()
        val (s1Exp, s1Iso, _) = solveShortFrame(
            unpushedExpNs, unpushedIso, unpushedBoost, 0.4204482076,
            minExpNs, maxExpNs, minIso, maxIso, mainsHz
        )
        val (s2Exp, s2Iso, _) = solveShortFrame(
            unpushedExpNs, unpushedIso, unpushedBoost, 0.1767766953,
            minExpNs, maxExpNs, minIso, maxIso, mainsHz
        )
        val r1 = (s1Exp.toDouble() * s1Iso.toDouble()) / unpushedRawProd.coerceAtLeast(1.0)
        val r2 = (s2Exp.toDouble() * s2Iso.toDouble()) / unpushedRawProd.coerceAtLeast(1.0)
        if (r1 !in 0.34..0.50 || r2 !in 0.13..0.23 || r2 >= r1 * 0.58) {
            return deny("shorts_infeasible_or_indistinct")
        }

        // Shutter-only positive push strictly in [+0.50..+0.70] EV, bounded by safe shutter & 33.3 ms ULTRA cadence.
        val darknessScore = (((0.14f - r.p10Vf) / 0.08f).coerceIn(0f, 1f) * 0.5f +
            ((0.36f - r.p50Vf) / 0.16f).coerceIn(0f, 1f) * 0.5f).coerceIn(0f, 1f)
        val desiredPushEv = (0.50f + 0.20f * darknessScore).coerceIn(0.50f, 0.70f)
        val maxPushShutterNs = minOf(safeShutterNs, 33_333_333L, maxExpNs)
        if (maxPushShutterNs <= unpushedExpNs) return deny("insufficient_shutter_headroom")
        val targetExpRaw = (unpushedExpNs.toDouble() * 2.0.pow(desiredPushEv.toDouble())).roundToLong()
            .coerceIn(unpushedExpNs, maxPushShutterNs)
        val halfCycleNs = if (mainsHz == 60) 8_333_333L else 10_000_000L
        // Strictly require integer anti-banding half-cycle multiples (`k * halfCycleNs`);
        // sub-half-cycle shutters without verified flicker-free lighting fail closed!
        if (targetExpRaw < halfCycleNs || targetExpRaw > 250_000_000L) {
            return deny("sub_halfcycle_flicker_unverified")
        }
        val kFloor = floor(targetExpRaw.toDouble() / halfCycleNs.toDouble()).toLong().coerceAtLeast(1L)
        val candidates = listOf(kFloor * halfCycleNs, (kFloor + 1L) * halfCycleNs)
            .filter { it in unpushedExpNs..maxPushShutterNs && it >= minExpNs }
            .map { cand ->
                val ev = (ln((cand.toDouble() / unpushedExpNs.toDouble()).coerceAtLeast(1.0)) / ln(2.0)).toFloat()
                cand to ev
            }
            .filter { (_, ev) -> ev in 0.50f..0.70f }
        val pushedExp = candidates.minByOrNull { (_, ev) -> abs(ev - desiredPushEv) }?.first
            ?: return deny("antibanding_grid_out_of_band")
        val achievableEv = (ln((pushedExp.toDouble() / unpushedExpNs.toDouble()).coerceAtLeast(1.0)) / ln(2.0)).toFloat()
        if (achievableEv !in 0.50f..0.70f) return deny("post_snap_ev_out_of_band")
        return AsymmetricBacklitPlan(
            eligible = true,
            inhibitReason = "",
            requestedEv = achievableEv,
            unpushedExpNs = unpushedExpNs,
            unpushedIso = unpushedIso,
            unpushedBoost = unpushedBoost,
            pushedExpNs = pushedExp,
            pushedIso = unpushedIso,
            pushedBoost = unpushedBoost
        )
    }

    fun solve(
        halExpNs: Long,
        halIso: Int,
        halBoost: Int,
        minExpNs: Long,
        maxExpNs: Long,
        minIso: Int,
        maxIso: Int,
        maxAnalogIso: Int,
        supportsPostRawBoost: Boolean,
        minPostRawBoost: Int,
        maxPostRawBoost: Int,
        equivFocal35mm: Float,
        totalZoom: Float,
        oisActive: Boolean,
        stability: StabilityTier,
        gyroRadS: Float,
        captureMode: String,
        paeMode: Int,
        burstCount: Int = 1,
        mainsHz: Int = mainsHzForLocale(),
        ettrEnabled: Boolean = false,
        ettrDesiredEv: Float = 0f,
        ettrClipFrac: Float = 0f,
        ettrSpecularBypass: Boolean = false,
        ettrMaxPullbackEv: Float = -1.0f
    ): PaeSolution {
        val pullbackFloorEv = ettrMaxPullbackEv.coerceIn(-1.0f, 0.0f)
        val safeHalExp = halExpNs.coerceIn(minExpNs, maxExpNs)
        val safeHalIso = halIso.coerceIn(minIso, maxIso)
        val safeHalBoost = halBoost.coerceAtLeast(100)
        val effMaxAnalog = maxAnalogIso.coerceIn(minIso, maxIso)
        val (safeNsRaw, floorNsRaw) = computeSafeShutterNs(
            equivFocal35mm, totalZoom, oisActive, stability, captureMode, paeMode, burstCount
        )
        val safeNs = safeNsRaw.coerceIn(minExpNs, maxExpNs)
        val floorNs = floorNsRaw.coerceIn(safeNs, maxExpNs)

        if (paeMode == PaeProfile.HAL_AUTO && !ettrEnabled) {
            return PaeSolution(
                shutterNs = safeHalExp,
                iso = safeHalIso,
                postRawBoost = safeHalBoost.coerceIn(minPostRawBoost, maxPostRawBoost),
                safeShutterNs = safeNs,
                hardFloorNs = floorNs,
                halExposureNs = safeHalExp,
                halIso = safeHalIso,
                halBoost = safeHalBoost,
                equivFocal35mm = equivFocal35mm * totalZoom.coerceAtLeast(1f),
                stability = stability,
                gyroRadS = gyroRadS,
                oisActive = oisActive,
                lowLightExtended = false,
                flickerSnapped = false,
                bypassed = true,
                note = "原厂AE"
            )
        }

        // Closed-loop Auto-ETTR on HAL_AUTO: shift HAL (exp, iso, boost) directly instead of switching to BALANCED_LOW_ISO!
        if (paeMode == PaeProfile.HAL_AUTO && ettrEnabled) {
            val halTargetProduct = safeHalExp.toDouble() * safeHalIso.toDouble() * (safeHalBoost.toDouble() / 100.0)
            val baseBoost = safeHalBoost.coerceIn(minPostRawBoost, maxPostRawBoost)
            val rawAppliedEttrEv = if (ettrDesiredEv.isFinite()) {
                if (ettrDesiredEv >= 0f) {
                    // Shutter-only positive Auto-ETTR: never raise ISO above safeHalIso just to pull back down!
                    val maxShutterBudget = maxOf(safeHalExp, safeNs)
                    val maxUsefulProduct = maxShutterBudget.toDouble() * safeHalIso.toDouble() * (baseBoost.toDouble() / 100.0)
                    val maxUsefulEv = (ln((maxUsefulProduct / halTargetProduct.coerceAtLeast(1.0)).coerceAtLeast(1.0)) / ln(2.0)).toFloat()
                    ettrDesiredEv.coerceIn(0f, minOf(2.0f, maxUsefulEv.coerceAtLeast(0f)))
                } else {
                    ettrDesiredEv.coerceIn(pullbackFloorEv, 0f)
                }
            } else 0f
            // explicit negligible-correction deadband (< 0.06 EV) avoids pointless AE_OFF stalls.
            val appliedEttrEv = if (abs(rawAppliedEttrEv) < 0.06f) 0f else rawAppliedEttrEv
            val targetProduct = halTargetProduct * 2.0.pow(appliedEttrEv.toDouble())
            val effectiveProduct = targetProduct / (baseBoost.toDouble() / 100.0)
            var chosenExp = safeHalExp
            var chosenIso = safeHalIso
            if (appliedEttrEv >= 0f) {
                val maxShutterBudget = maxOf(safeHalExp, safeNs).coerceIn(minExpNs, maxExpNs)
                val tTarget = (effectiveProduct / safeHalIso.toDouble()).roundToLong()
                chosenExp = tTarget.coerceIn(safeHalExp, maxShutterBudget)
                chosenIso = (effectiveProduct / chosenExp.toDouble()).roundToInt().coerceIn(minIso, safeHalIso)
            } else {
                val isoAtSameExp = (effectiveProduct / safeHalExp.toDouble()).roundToInt()
                if (isoAtSameExp >= minIso) {
                    chosenIso = isoAtSameExp.coerceIn(minIso, maxIso)
                    chosenExp = safeHalExp
                } else {
                    chosenIso = minIso
                    chosenExp = (effectiveProduct / minIso.toDouble()).roundToLong().coerceIn(minExpNs, safeHalExp)
                }
            }
            val achievedProduct = chosenExp.toDouble() * chosenIso.toDouble() * (baseBoost.toDouble() / 100.0)
            val actualEttrEv = (ln((achievedProduct / halTargetProduct.coerceAtLeast(1.0)).coerceAtLeast(1e-4)) / ln(2.0)).toFloat()
            val note = if (abs(actualEttrEv) >= 0.05f) {
                String.format(Locale.US, "原厂AE·R%+.1f", actualEttrEv)
            } else "原厂AE·ETTR"
            return PaeSolution(
                shutterNs = chosenExp,
                iso = chosenIso,
                postRawBoost = baseBoost,
                safeShutterNs = safeNs,
                hardFloorNs = floorNs,
                halExposureNs = safeHalExp,
                halIso = safeHalIso,
                halBoost = safeHalBoost,
                equivFocal35mm = equivFocal35mm * totalZoom.coerceAtLeast(1f),
                stability = stability,
                gyroRadS = gyroRadS,
                oisActive = oisActive,
                lowLightExtended = false,
                flickerSnapped = false,
                bypassed = false,
                note = note,
                ettrActive = true,
                ettrShiftEv = actualEttrEv,
                ettrClipPct = ettrClipFrac * 100f,
                ettrSpecularBypass = ettrSpecularBypass
            )
        }

        // Exact base exposure product: t_ns * iso * (boost / 100)
        val halTargetProduct = safeHalExp.toDouble() * safeHalIso.toDouble() * (safeHalBoost.toDouble() / 100.0)
        val baseBoost = if (supportsPostRawBoost) 100.coerceIn(minPostRawBoost, maxPostRawBoost) else 100

        // Closed-loop Auto-ETTR: shutter-only rightward push at base ISO (real photon SNR gain,
        // NEVER raising ISO above minIso just to digitally pull back down!). Highlight rescue (<0 EV) always allowed.
        var appliedEttrEv = 0f
        if (ettrEnabled && ettrDesiredEv.isFinite()) {
            val rawApplied = if (ettrDesiredEv >= 0f) {
                val maxUsefulProduct = safeNs.toDouble() * minIso.toDouble() * (baseBoost.toDouble() / 100.0)
                val maxUsefulEv = (ln((maxUsefulProduct / halTargetProduct.coerceAtLeast(1.0)).coerceAtLeast(1.0)) / ln(2.0)).toFloat()
                ettrDesiredEv.coerceIn(0f, minOf(2.0f, maxUsefulEv.coerceAtLeast(0f)))
            } else {
                // Mode-, bracket-, LOFIC-, and shadow-capped highlight rescue pullback.
                ettrDesiredEv.coerceIn(pullbackFloorEv, 0f)
            }
            // explicit negligible-correction deadband (< 0.06 EV).
            appliedEttrEv = if (abs(rawApplied) < 0.06f) 0f else rawApplied
        }
        val targetProduct = halTargetProduct * 2.0.pow(appliedEttrEv.toDouble())
        val effectiveProduct = targetProduct / (baseBoost.toDouble() / 100.0)

        // Step 1: Try native base ISO first (strict lowest-ISO photon-SNR optimum!)
        val tAtMinIso = (effectiveProduct / minIso.toDouble()).roundToLong()
        var chosenExp: Long
        var chosenIso: Int
        var chosenBoost = baseBoost
        var lowLightExtended = false
        var flickerSnapped = false

        if (tAtMinIso <= safeNs) {
            // Abundant light: lock base ISO!
            chosenIso = minIso
            chosenExp = tAtMinIso.coerceIn(minExpNs, safeNs)
            if (tAtMinIso < minExpNs) {
                // Highlight floor hit min shutter speed; nothing lower than minIso.
                chosenExp = minExpNs
            } else {
                val snapped = maybeSnapAntiBanding(chosenExp, effectiveProduct, minExpNs, minIso, effMaxAnalog, mainsHz)
                if (snapped != chosenExp) {
                    val sIso = (effectiveProduct / snapped.toDouble()).roundToInt().coerceIn(minIso, effMaxAnalog)
                    if (sIso <= (minIso * 1.25f).roundToInt()) {
                        chosenExp = snapped
                        chosenIso = sIso
                        flickerSnapped = true
                    }
                }
            }
        } else {
            // Dim scene: clamp shutter to safe limit FIRST, then raise ISO!
            val ultraCadenceCapNs = if (
                captureMode == CaptureMode.ULTRA.wireName &&
                safeNs <= 34_000_000L &&
                (effectiveProduct / 30_000_000.0) <= effMaxAnalog.toDouble() * 0.5
            ) 33_333_333L else Long.MAX_VALUE
            val maxSnapUpNs = if (oisActive && stability != StabilityTier.MOVING && paeMode != PaeProfile.ACTION_FAST) {
                minOf(floorNs, (safeNs.toDouble() * 1.28).roundToLong(), ultraCadenceCapNs)
            } else {
                safeNs
            }
            val snappedSafe = maybeSnapAntiBanding(safeNs, effectiveProduct, minExpNs, minIso, effMaxAnalog, mainsHz, maxSnapUpNs)
            if (snappedSafe != safeNs) {
                flickerSnapped = true
                chosenExp = snappedSafe
            } else {
                chosenExp = safeNs
            }
            var isoNeeded = (effectiveProduct / chosenExp.toDouble())
            // Step 2: If ISO would spill past sensor analog ceiling into digital gain,
            // allow a controlled low-light shutter extension (unless moving / action mode!),
            // preserving mains anti-banding integer half-cycles (`T1-7`).
            if (isoNeeded > effMaxAnalog.toDouble() && floorNs > chosenExp) {
                val tForAnalog = (effectiveProduct / effMaxAnalog.toDouble()).roundToLong()
                val extExp = tForAnalog.coerceIn(chosenExp, floorNs)
                if (extExp > chosenExp) {
                    val snappedExt = maybeSnapAntiBanding(extExp, effectiveProduct, chosenExp, minIso, maxIso, mainsHz, floorNs)
                    if (snappedExt > chosenExp) {
                        chosenExp = snappedExt
                        isoNeeded = effectiveProduct / chosenExp.toDouble()
                        lowLightExtended = true
                        flickerSnapped = isNearAntiBandingMultiple(chosenExp, mainsHz)
                    }
                }
            }
            chosenIso = isoNeeded.roundToInt().coerceIn(minIso, maxIso)
            // Step 3: Preserve exact exposure product if ISO capped out at maxIso.
            // Extend real shutter BEFORE raising digital postRawBoost (>100), bounded by 1.55x of the
            // focal-length-calibrated OIS floorNs so telephoto (5x = 114mm) never stretches to 125ms blur!
            val remRatio = effectiveProduct / (chosenExp.toDouble() * chosenIso.toDouble())
            val rawModeCapNs = CaptureModePolicy.lowLightCapNs(CaptureMode.fromWire(captureMode), stability)
                .coerceAtMost(maxExpNs)
            val modePerFrameCapNs = minOf(rawModeCapNs, (floorNs.toDouble() * 1.55).roundToLong())
            if (remRatio > 1.02) {
                if (stability != StabilityTier.MOVING && paeMode != PaeProfile.ACTION_FAST && chosenExp < modePerFrameCapNs) {
                    val tNeed = (effectiveProduct / chosenIso.toDouble()).roundToLong()
                    val capNs = maxOf(chosenExp, modePerFrameCapNs)
                    val extRaw = tNeed.coerceIn(chosenExp, capNs)
                    val extExp = maybeSnapAntiBanding(extRaw, effectiveProduct, chosenExp, minIso, maxIso, mainsHz, capNs)
                    if (extExp > chosenExp) {
                        chosenExp = extExp
                        lowLightExtended = true
                        flickerSnapped = isNearAntiBandingMultiple(chosenExp, mainsHz)
                    }
                }
                val remAfterExt = effectiveProduct / (chosenExp.toDouble() * chosenIso.toDouble())
                if (remAfterExt > 1.02 && supportsPostRawBoost && maxPostRawBoost > baseBoost) {
                    chosenBoost = (baseBoost.toDouble() * remAfterExt).roundToInt().coerceIn(minPostRawBoost, maxPostRawBoost)
                }
            }
            // Guard against shortening exposure below HAL AE when HAL is already near maxIso on a steady device!
            if (safeHalIso >= (maxIso * 0.8f).roundToInt() && stability <= StabilityTier.STEADY &&
                paeMode != PaeProfile.ACTION_FAST && chosenExp < safeHalExp
            ) {
                val restoredRaw = safeHalExp.coerceIn(chosenExp, maxExpNs)
                val restoredExp = maybeSnapAntiBanding(restoredRaw, targetProduct / (chosenBoost.toDouble() / 100.0), chosenExp, minIso, maxIso, mainsHz, maxExpNs)
                if (restoredExp > chosenExp) {
                    val restoredIso = (targetProduct / (restoredExp.toDouble() * (chosenBoost.toDouble() / 100.0))).roundToInt().coerceIn(minIso, maxIso)
                    chosenExp = restoredExp
                    chosenIso = restoredIso
                    lowLightExtended = true
                    flickerSnapped = isNearAntiBandingMultiple(chosenExp, mainsHz)
                }
            }
        }

        // Final micro-balance: eliminate rounding error (< 0.02 EV) when not hitting bounds.
        if (chosenIso in (minIso + 1) until maxIso && !flickerSnapped && chosenBoost == baseBoost) {
            val balancedIso = (effectiveProduct / chosenExp.toDouble()).roundToInt().coerceIn(minIso, maxIso)
            chosenIso = balancedIso
        }

        val actualEttrEv = if (ettrEnabled) {
            val achievedProduct = chosenExp.toDouble() * chosenIso.toDouble() * (chosenBoost.toDouble() / 100.0)
            (ln((achievedProduct / halTargetProduct.coerceAtLeast(1.0)).coerceAtLeast(1e-4)) / ln(2.0)).toFloat()
        } else 0f

        val note = buildString {
            append(if (oisActive) "OIS·" else "")
            append(stability.shortLabel)
            if (lowLightExtended) append("·极暗慢门")
            else if (flickerSnapped) append("·抗闪")
            if (ettrEnabled && abs(actualEttrEv) >= 0.05f) {
                append(String.format(Locale.US, "·R%+.1f", actualEttrEv))
            }
        }

        return PaeSolution(
            shutterNs = chosenExp,
            iso = chosenIso,
            postRawBoost = chosenBoost,
            safeShutterNs = safeNs,
            hardFloorNs = floorNs,
            halExposureNs = safeHalExp,
            halIso = safeHalIso,
            halBoost = safeHalBoost,
            equivFocal35mm = equivFocal35mm * totalZoom.coerceAtLeast(1f),
            stability = stability,
            gyroRadS = gyroRadS,
            oisActive = oisActive,
            lowLightExtended = lowLightExtended,
            flickerSnapped = flickerSnapped,
            bypassed = false,
            note = note,
            ettrActive = ettrEnabled,
            ettrShiftEv = actualEttrEv,
            ettrClipPct = ettrClipFrac * 100f,
            ettrSpecularBypass = ettrSpecularBypass
        )
    }

    private fun isNearAntiBandingMultiple(expNs: Long, hz: Int): Boolean {
        val halfCycleNs = if (hz == 60) 8_333_333L else 10_000_000L
        if (expNs < halfCycleNs || expNs > 250_000_000L) return false
        val k = kotlin.math.round(expNs.toDouble() / halfCycleNs.toDouble()).toLong().coerceAtLeast(1L)
        val exact = k * halfCycleNs
        return abs(expNs - exact) <= (halfCycleNs * 0.03).toLong()
    }

    /**
     * Lowest-ISO-first short frame for multi-frame HDR+ (non-LOFIC fallback):
     * lowers ISO down to `minIso` FIRST before shortening exposure, eliminating highlight shot noise,
     * and snaps feasible `>= halfCycle` exposures to mains anti-banding integer periods (`T1-7`)
     * without collapsing the intended EV separation.
     */
    fun solveShortFrame(
        baseExpNs: Long,
        baseIso: Int,
        @Suppress("UNUSED_PARAMETER") baseBoost: Int,
        ratio: Double, // e.g. 0.17678 (-2.5 EV) or 0.42045 (-1.25 EV)
        minExpNs: Long,
        maxExpNs: Long,
        minIso: Int,
        maxIso: Int,
        mainsHz: Int = mainsHzForLocale()
    ): Triple<Long, Int, Int> {
        // Strictly operate in sensor RAW exposure units (exp * iso), independent of postRawBoost,
        // so short frame NEVER inverts above base frame in burst_merge.rs (which ranks by exp * iso)!
        val safeBaseExp = baseExpNs.coerceIn(minExpNs, maxExpNs)
        val baseRawProduct = safeBaseExp.toDouble() * baseIso.toDouble()
        val clampedRatio = ratio.coerceIn(0.03, 0.9)
        val shortProduct = baseRawProduct * clampedRatio
        val tAtMinIso = (shortProduct / minIso.toDouble()).roundToLong()
        var chosenExp = if (tAtMinIso <= safeBaseExp) {
            tAtMinIso.coerceIn(minExpNs, safeBaseExp)
        } else {
            safeBaseExp
        }
        var chosenIso = (shortProduct / chosenExp.toDouble()).roundToInt().coerceIn(minIso, maxIso)

        // Anti-banding quantization (`T1-7`) when exposure >= 1 half-cycle: try nearest integer period
        // and compensate ISO within sensor limits, NEVER collapsing the intended EV separation!
        val halfCycleNs = if (mainsHz == 60) 8_333_333L else 10_000_000L
        if (chosenExp >= halfCycleNs && chosenExp <= 250_000_000L) {
            val kDown = floor(chosenExp.toDouble() / halfCycleNs.toDouble()).toLong().coerceAtLeast(1L)
            val candDown = (kDown * halfCycleNs).coerceIn(minExpNs, safeBaseExp)
            val candUp = ((kDown + 1L) * halfCycleNs).coerceIn(minExpNs, safeBaseExp)
            var bestExp = chosenExp
            var bestIso = chosenIso
            var bestErr = Double.POSITIVE_INFINITY
            for (cand in longArrayOf(candDown, candUp)) {
                if (cand < halfCycleNs || !isNearAntiBandingMultiple(cand, mainsHz)) continue
                val cIso = (shortProduct / cand.toDouble()).roundToInt().coerceIn(minIso, maxIso)
                val achievedRatio = (cand.toDouble() * cIso.toDouble()) / baseRawProduct.coerceAtLeast(1.0)
                val relErr = abs(achievedRatio - clampedRatio) / clampedRatio
                // Preserve intended EV separation strictly (never collapse toward base frame!).
                if (relErr <= 0.15 && achievedRatio < minOf(0.75, clampedRatio * 1.25)) {
                    // Prefer lower ISO when relative error is comparable
                    val score = relErr + (cIso.toDouble() / maxOf(minIso, 1).toDouble()) * 0.01
                    if (score < bestErr) {
                        bestErr = score
                        bestExp = cand
                        bestIso = cIso
                    }
                }
            }
            if (bestErr.isFinite()) {
                chosenExp = bestExp
                chosenIso = bestIso
            }
        }
        return Triple(chosenExp, chosenIso, 100)
    }

    fun formatShutterShort(ns: Long): String = when {
        ns >= 500_000_000L -> String.format(Locale.US, "%.1fs", ns / 1e9)
        else -> "1/${(1_000_000_000.0 / ns.coerceAtLeast(1L).toDouble()).roundToInt().coerceAtLeast(1)}"
    }
}
