package dev.rawstock.cam

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.os.SystemClock
import android.view.View
import kotlin.math.abs

/**
 * Pure-Canvas thumbnail background-develop progress ring (`View.GONE` = 0 wakeups at rest).
 * Smoothly rotates at 30 Hz while background RAW/GPU/JPEG saves are in flight, with an optional
 * top-right queue count badge when `pendingCount >= 2`.
 */
class ThumbProgressRingView(context: Context) : View(context) {
    private val strokePx = CameraTheme.dpF(context, 2.5f)
    private val badgeRPx = CameraTheme.dpF(context, 8.5f)
    private val rect = RectF()
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        color = CameraTheme.RIM
    }
    private val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        strokeCap = Paint.Cap.ROUND
        color = CameraTheme.ACCENT
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = CameraTheme.ACCENT
    }
    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_ON_ACCENT
        textAlign = Paint.Align.CENTER
        textSize = CameraTheme.spPx(context, 9.5f)
        typeface = Typeface.DEFAULT_BOLD
    }

    private var pendingCount = 0
    private var ultraAccent = false
    private var startUptimeMs = 0L

    init {
        visibility = GONE
        isClickable = false
        isFocusable = false
    }

    fun setPending(count: Int, isUltra: Boolean = false) {
        val next = count.coerceAtLeast(0)
        if (next == 0) {
            pendingCount = 0
            if (visibility != GONE) visibility = GONE
            return
        }
        val wasIdle = pendingCount == 0
        pendingCount = next
        ultraAccent = isUltra
        if (wasIdle) {
            startUptimeMs = SystemClock.uptimeMillis()
            if (Build.VERSION.SDK_INT >= 35) {
                try { requestedFrameRate = 30f } catch (_: Throwable) {}
            }
        }
        if (visibility != VISIBLE) visibility = VISIBLE
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (pendingCount <= 0) return
        val inset = strokePx * 0.5f + 1f
        val size = minOf(width, height).toFloat()
        val cx = width * 0.5f
        val cy = height * 0.5f
        val r = (size * 0.5f - inset).coerceAtLeast(4f)
        rect.set(cx - r, cy - r, cx + r, cy + r)
        val accent = if (ultraAccent) CameraTheme.ULTRA_GOLD else CameraTheme.ACCENT
        arcPaint.color = accent
        canvas.drawOval(rect, trackPaint)
        val elapsed = (SystemClock.uptimeMillis() - startUptimeMs).coerceAtLeast(0L)
        val angle = ((elapsed % 1100L) / 1100f) * 360f - 90f
        canvas.drawArc(rect, angle, 210f, false, arcPaint)
        if (pendingCount >= 2) {
            val bx = (cx + r * 0.72f).coerceAtMost(width - badgeRPx - 1f)
            val by = (cy - r * 0.72f).coerceAtLeast(badgeRPx + 1f)
            badgeBgPaint.color = accent
            badgeTextPaint.color = if (ultraAccent) CameraTheme.OBSIDIAN else CameraTheme.INK_ON_ACCENT
            canvas.drawCircle(bx, by, badgeRPx, badgeBgPaint)
            val fm = badgeTextPaint.fontMetrics
            canvas.drawText(pendingCount.toString(), bx, by - (fm.ascent + fm.descent) * 0.5f, badgeTextPaint)
        }
        postInvalidateOnAnimation()
    }
}

/**
 * Outer shutter ring with smooth interpolated burst progress arc (`1/6 -> 6/6`, `1/10 -> 10/10`)
 * and optional champagne-gold accent for flagship `极致` (`ULTRA`) mode.
 */
class ShutterRingView(context: Context) : View(context) {
    private val strokePx = CameraTheme.dpF(context, 3f)
    private val rect = RectF()
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        color = CameraTheme.INK_BRIGHT
    }
    private val progressPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        strokeCap = Paint.Cap.ROUND
        color = CameraTheme.ACCENT
    }

    private var busy = false
    private var ultraAccent = false
    private var waitingAf = false
    private var progressDone = 0
    private var progressTotal = 0
    private var displayedSweep = 0f
    private var targetSweep = 0f
    private var timedStartMs = 0L
    private var timedDurationMs = 0L
    private var lastDrawUptimeMs = 0L
    private var closingSnap = false
    private var closingStartMs = 0L
    private var closingFromSweep = 0f

    fun setUltraAccent(enabled: Boolean) {
        if (ultraAccent != enabled) {
            ultraAccent = enabled
            invalidate()
        }
    }

    /** Anchors the timed sweep clock strictly when HAL capture starts (post-AF settle). */
    fun onCaptureStarted(estDurationMs: Long = 0L) {
        if (!busy) return
        waitingAf = false
        if (estDurationMs > 0L) {
            timedDurationMs = estDurationMs
        }
        if (timedDurationMs > 0L && timedStartMs == 0L) {
            timedStartMs = SystemClock.uptimeMillis()
        }
        invalidate()
    }

    fun setBusyState(
        isBusy: Boolean,
        done: Int = 0,
        total: Int = 0,
        estDurationMs: Long = 0L,
        awaitingStart: Boolean = false,
        immediate: Boolean = false
    ) {
        val wasBusy = busy
        if (!isBusy && !wasBusy && !immediate && closingSnap) {
            return
        }
        val hadArc = wasBusy && (progressTotal > 1 || timedDurationMs > 0L) && displayedSweep >= 22f
        busy = isBusy
        progressDone = done.coerceAtLeast(0)
        progressTotal = total.coerceAtLeast(0)
        if (!isBusy) {
            waitingAf = false
            timedStartMs = 0L
            timedDurationMs = 0L
            lastDrawUptimeMs = 0L
            if (!immediate && hadArc && displayedSweep < 358f) {
                closingSnap = true
                closingStartMs = SystemClock.uptimeMillis()
                closingFromSweep = displayedSweep.coerceIn(18f, 358f)
            } else {
                closingSnap = false
                displayedSweep = 0f
                targetSweep = 0f
            }
        } else if (progressTotal > 1 || estDurationMs > 0L) {
            closingSnap = false
            if (progressDone > 0) waitingAf = false
            targetSweep = if (progressTotal > 1) {
                val frac = (progressDone.toFloat() / progressTotal.toFloat()).coerceIn(0f, 1f)
                (frac * 360f).coerceAtLeast(18f)
            } else {
                18f
            }
            if (!wasBusy) {
                displayedSweep = 18f
                lastDrawUptimeMs = 0L
                waitingAf = awaitingStart && progressDone == 0
                timedDurationMs = estDurationMs.coerceAtLeast(0L)
                timedStartMs = if (!waitingAf && estDurationMs > 0L) SystemClock.uptimeMillis() else 0L
            }
        } else {
            closingSnap = false
            waitingAf = false
            targetSweep = 360f
            displayedSweep = 360f
            timedStartMs = 0L
            timedDurationMs = 0L
            lastDrawUptimeMs = 0L
        }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val half = strokePx * 0.5f + 1f
        rect.set(half, half, width - half, height - half)
        val activeColor = if (ultraAccent) CameraTheme.ULTRA_GOLD else CameraTheme.ACCENT
        progressPaint.color = activeColor
        val nowMs = SystemClock.uptimeMillis()
        if (!busy) {
            if (closingSnap) {
                val t = ((nowMs - closingStartMs).coerceAtLeast(0L) / 110f).coerceIn(0f, 1f)
                val eased = 1f - (1f - t) * (1f - t)
                val sweep = closingFromSweep + (360f - closingFromSweep) * eased
                trackPaint.color = CameraTheme.RIM
                canvas.drawOval(rect, trackPaint)
                canvas.drawArc(rect, -90f, sweep.coerceIn(18f, 360f), false, progressPaint)
                if (t < 1f) {
                    postInvalidateOnAnimation()
                } else {
                    closingSnap = false
                    displayedSweep = 0f
                    targetSweep = 0f
                    postInvalidateOnAnimation()
                }
                return
            }
            trackPaint.color = if (ultraAccent) CameraTheme.ULTRA_GOLD else CameraTheme.INK_BRIGHT
            canvas.drawOval(rect, trackPaint)
            return
        }
        if (progressTotal > 1 || timedDurationMs > 0L) {
            trackPaint.color = CameraTheme.RIM
            canvas.drawOval(rect, trackPaint)
            if (waitingAf && progressDone == 0) {
                // Smooth breathing AF-wait cue instead of stalling at a frozen 30.6 deg wedge.
                val phase = ((nowMs % 900L) / 900.0) * Math.PI * 2.0
                val pulseSweep = (28f + 14f * ((Math.sin(phase) + 1.0) * 0.5)).toFloat()
                val startDeg = (((nowMs % 1400L) / 1400f) * 360f) - 90f
                canvas.drawArc(rect, startDeg, pulseSweep, false, progressPaint)
                postInvalidateOnAnimation()
                return
            }
            var goal = targetSweep
            if (timedDurationMs > 0L && timedStartMs > 0L) {
                val elapsed = (nowMs - timedStartMs).coerceAtLeast(0L)
                val maxTimedFrac = if (progressTotal > 1) {
                    minOf(0.94f, (progressDone + 0.85f) / progressTotal.toFloat())
                } else {
                    0.94f
                }
                val timedFrac = (elapsed.toFloat() / timedDurationMs.toFloat()).coerceIn(0f, maxTimedFrac)
                goal = maxOf(goal, timedFrac * 360f)
            }
            val dtMs = if (lastDrawUptimeMs > 0L) (nowMs - lastDrawUptimeMs).coerceIn(4L, 64L) else 16L
            lastDrawUptimeMs = nowMs
            val diff = goal - displayedSweep
            val needsAnim = if (abs(diff) > 1.0f) {
                val alpha = (1.0 - Math.exp(-dtMs / 48.0)).toFloat().coerceIn(0.12f, 0.58f)
                displayedSweep += diff * alpha
                true
            } else {
                displayedSweep = goal
                timedDurationMs > 0L && timedStartMs > 0L && goal < 338f
            }
            canvas.drawArc(rect, -90f, displayedSweep.coerceIn(18f, 360f), false, progressPaint)
            if (needsAnim) postInvalidateOnAnimation()
        } else {
            trackPaint.color = activeColor
            canvas.drawOval(rect, trackPaint)
        }
    }
}
