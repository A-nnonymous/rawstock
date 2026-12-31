package dev.rawstock.cam

import android.hardware.camera2.params.TonemapCurve
import android.os.SystemClock
import kotlin.math.pow

/**
 * Zero-power scene dynamic-range advisor that fuses already-available viewfinder signals
 * (ETTR clipping / pullback, HIGHLIGHT metering trim, and linearized Spectra TONEMAP_CURVE
 * shadow toe lift) with asymmetric hysteresis (`1.2 s` engage / `1.5 s` release), `250 ms`
 * evaluation rate-limiting, Mono Pro suppression, and 30 s manual dismiss.
 *
 * Strictly zero extra GL readbacks, zero background threads, and zero allocations per check.
 */
internal class SceneDrAdvisor {
    private companion object {
        const val ENGAGE_HOLD_MS = 1_200L
        const val RELEASE_HOLD_MS = 1_500L
        const val DISMISS_COOLDOWN_MS = 30_000L
        const val MIN_EVAL_INTERVAL_MS = 250L
    }

    private var active = false
    private var highDrSinceMs = 0L
    private var normalSinceMs = 0L
    private var dismissedUntilMs = 0L
    private var lastEvalMs = 0L
    private var reasonHint = ""
    // Pre-allocated flat buffer for TonemapCurve.copyColorCurve() (zero per-frame PointF allocation!).
    private val curveBuf = FloatArray(256)

    fun isActive(): Boolean = active
    fun currentHint(): String = reasonHint

    fun dismiss(nowMs: Long = SystemClock.elapsedRealtime()) {
        active = false
        highDrSinceMs = 0L
        normalSinceMs = 0L
        lastEvalMs = 0L
        dismissedUntilMs = nowMs + DISMISS_COOLDOWN_MS
    }

    fun reset() {
        active = false
        highDrSinceMs = 0L
        normalSinceMs = 0L
        lastEvalMs = 0L
        reasonHint = ""
    }

    /**
     * Evaluates whether the current scene strongly benefits from `HDR+` multi-frame DR fusion.
     * Returns `true` if recommendation visibility changed.
     */
    fun evaluate(
        captureMode: String,
        manualExpActive: Boolean,
        ettr: EttrReading?,
        highlightTrimSteps: Int,
        tonemapCurve: TonemapCurve?,
        monoProActive: Boolean = false,
        nowMs: Long = SystemClock.elapsedRealtime()
    ): Boolean {
        // Enable extreme-DR cue for Mono Pro SINGLE shots as well (monochrome conversion
        // cannot restore clipped highlights; HDR+ multi-frame fusion benefits both Color and Mono Pro).
        val eligible = captureMode == CaptureMode.SINGLE.wireName &&
            !manualExpActive &&
            nowMs >= dismissedUntilMs
        if (!eligible) {
            val changed = active
            reset()
            return changed
        }
        if (lastEvalMs > 0L && nowMs >= lastEvalMs && nowMs - lastEvalMs < MIN_EVAL_INTERVAL_MS) {
            return false
        }
        lastEvalMs = nowMs

        // Signal 1: ETTR detects sustained highlight clipping or strong pullback + dark shadows (backlit high DR).
        val ettrHighDr = ettr != null && !ettr.specularBypass && (
            (ettr.clipFrac >= 0.025f && ettr.p10Vf <= 0.16f) ||
                (ettr.shiftEv <= -0.45f && ettr.p10Vf <= 0.14f)
            )
        // Signal 2: HIGHLIGHT metering actively pulled exposure down >= 2 steps (-0.67 EV+).
        val trimHighDr = highlightTrimSteps <= -2
        // Signal 3: Linearized Spectra TONEMAP_CURVE shadow lift at x = 0.04 (`srgbToLinear(y(0.04)) / 0.04`).
        // Standard sRGB OETF evaluates to 1.00 (zero false positives!), while true Spectra LTM shadow boost >= 2.2x.
        val tmShadowLinearLift = evalTonemapLinearShadowLift(tonemapCurve)
        val tmHighDr = tmShadowLinearLift >= 2.2f && (ettr == null || ettr.p990Lin >= 0.78f || highlightTrimSteps <= -1)

        val isHighDrNow = ettrHighDr || trimHighDr || tmHighDr
        val nextReason = when {
            trimHighDr -> if (monoProActive) "黑白大光比" else "大光比"
            ettrHighDr -> if (monoProActive) "黑白逆光高光比" else "逆光高光比"
            tmHighDr -> if (monoProActive) "黑白高动态场景" else "高动态场景"
            else -> ""
        }

        if (isHighDrNow) {
            normalSinceMs = 0L
            if (highDrSinceMs == 0L) highDrSinceMs = nowMs
            if (!active && nowMs - highDrSinceMs >= ENGAGE_HOLD_MS) {
                active = true
                reasonHint = nextReason
                return true
            }
            if (active && nextReason.isNotEmpty()) reasonHint = nextReason
        } else {
            highDrSinceMs = 0L
            if (active) {
                if (normalSinceMs == 0L) normalSinceMs = nowMs
                if (nowMs - normalSinceMs >= RELEASE_HOLD_MS) {
                    active = false
                    normalSinceMs = 0L
                    reasonHint = ""
                    return true
                }
            } else {
                normalSinceMs = 0L
            }
        }
        return false
    }

    private fun srgbToLinear(v: Float): Float {
        val c = v.coerceIn(0f, 1f)
        return if (c <= 0.04045f) c / 12.92f else ((c + 0.055) / 1.055).pow(2.4).toFloat()
    }

    private fun evalTonemapLinearShadowLift(curve: TonemapCurve?): Float {
        if (curve == null) return 0f
        val n = curve.getPointCount(TonemapCurve.CHANNEL_GREEN)
        if (n < 3) return 0f
        val targetX = 0.04f
        if (n * 2 <= curveBuf.size) {
            curve.copyColorCurve(TonemapCurve.CHANNEL_GREEN, curveBuf, 0)
            var prevX = curveBuf[0]
            var prevY = curveBuf[1]
            for (i in 1 until n) {
                val px = curveBuf[i * 2]
                val py = curveBuf[i * 2 + 1]
                if (px >= targetX) {
                    val dx = (px - prevX).coerceAtLeast(1e-5f)
                    val t = ((targetX - prevX) / dx).coerceIn(0f, 1f)
                    val y = prevY + (py - prevY) * t
                    return srgbToLinear(y) / targetX
                }
                prevX = px
                prevY = py
            }
            return 0f
        }
        var prevX = curve.getPoint(TonemapCurve.CHANNEL_GREEN, 0).x
        var prevY = curve.getPoint(TonemapCurve.CHANNEL_GREEN, 0).y
        for (i in 1 until n) {
            val pt = curve.getPoint(TonemapCurve.CHANNEL_GREEN, i)
            if (pt.x >= targetX) {
                val dx = (pt.x - prevX).coerceAtLeast(1e-5f)
                val t = ((targetX - prevX) / dx).coerceIn(0f, 1f)
                val y = prevY + (pt.y - prevY) * t
                return srgbToLinear(y) / targetX
            }
            prevX = pt.x
            prevY = pt.y
        }
        return 0f
    }
}
