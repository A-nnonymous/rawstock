package dev.rawstock.cam

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.os.SystemClock
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Pure-Canvas interactive viewfinder overlay aligned to the unobstructed viewport rect
 * (`topStack.bottom .. bottomDeck.top`) with dp-scaled strokes and rings.
 */
class ViewfinderOverlayView(
    context: Context,
    private val onTapNormalized: (Float, Float) -> Boolean,
    private val onLongPressNormalized: (Float, Float) -> Unit = { _, _ -> },
    private val onPinchScale: (Float) -> Unit = {},
    private val onEvDragStep: (Int) -> Unit = {},
    private val onEvDragEnd: () -> Unit = {},
    private val evBadgeProvider: () -> String = { "" },
    private val evFractionProvider: () -> Float = { 0.5f },
    private val evZeroFractionProvider: () -> Float = { 0.5f },
    private val onDoubleTap: () -> Unit = {},
    private val onManualVerticalDragHint: () -> Unit = {}
) : View(context) {
    var showGrid = true
        set(value) { field = value; invalidate() }
    var showLevel = true
        set(value) { field = value; invalidate() }
    var countdownNumber = 0
        set(value) { field = value; invalidate() }
    var uiRotationDeg = 0f
        set(value) {
            if (abs(field - value) > 0.5f) {
                field = value
                if (countdownNumber > 0) invalidate()
            }
        }
    var previewEffectiveFps = 30
        set(value) {
            if (field != value) {
                field = value
                syncRequestedFrameRate()
            }
        }
    var imageAspect = 0.75f
        set(value) { field = value.coerceIn(0.4f, 2.5f); invalidate() }
    var manualExposureActive: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }
    var meteringMode: MeteringMode = MeteringMode.EVALUATIVE
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }
    var spotLinkAf: Boolean = true
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    /** Visible area between `topStack` and `bottomDeck` so overlays and taps never clip under bars. */
    private val viewportBounds = RectF()

    fun setViewportInsets(topPx: Int, bottomPx: Int) {
        val t = topPx.coerceAtLeast(0).toFloat()
        val b = bottomPx.coerceAtLeast(0).toFloat()
        if (abs(viewportBounds.top - t) > 0.5f || abs(viewportBounds.bottom - b) > 0.5f) {
            viewportBounds.top = t
            viewportBounds.bottom = b
            invalidate()
        }
    }

    private val focusOuterRadiusPx = CameraTheme.dpF(context, 24f)
    private val focusInnerRadiusPx = CameraTheme.dpF(context, 19f)
    private val levelStrokeIdlePx = CameraTheme.dpF(context, 1.2f)
    private val levelStrokeActivePx = CameraTheme.dpF(context, 1.8f)

    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4DECEFF3")
        strokeWidth = CameraTheme.dpF(context, 0.75f)
    }
    private val focusPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        style = Paint.Style.STROKE
        strokeWidth = CameraTheme.dpF(context, 1.75f)
    }
    private val levelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_MUTED
        strokeWidth = levelStrokeIdlePx
        strokeCap = Paint.Cap.ROUND
    }
    private val countdownBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#73101114")
        style = Paint.Style.FILL
    }
    private val countdownTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_BRIGHT
        textAlign = Paint.Align.CENTER
        textSize = CameraTheme.spPx(context, CameraTheme.SP_DISPLAY)
        typeface = Typeface.DEFAULT_BOLD
    }
    private val flashPaint = Paint().apply {
        color = CameraTheme.INK_BRIGHT
        style = Paint.Style.FILL
    }
    private val evBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CC14161B")
        style = Paint.Style.FILL
    }
    private val evBadgeStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        style = Paint.Style.STROKE
        strokeWidth = CameraTheme.dpF(context, 1.0f)
    }
    private val evBadgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        textAlign = Paint.Align.CENTER
        textSize = CameraTheme.spPx(context, CameraTheme.SP_CAPTION)
        typeface = Typeface.DEFAULT_BOLD
    }
    private val evBadgeRect = RectF()

    private val fitRect = RectF()
    private var focusX = -1f
    private var focusY = -1f
    private var focusStartMs = 0L
    private var focusLocked = false
    private var focusAfResult = 0 // 0=pending, 1=focused, -1=failed
    private var focusAfPulseStartMs = 0L
    private var captureHoldText: String? = null
    private var captureHoldUltra = false
    private val holdPillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CC101114")
        style = Paint.Style.FILL
    }
    private val holdPillStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        style = Paint.Style.STROKE
        strokeWidth = CameraTheme.dpF(context, 0.9f)
    }
    private val holdPillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_BRIGHT
        textAlign = Paint.Align.CENTER
        textSize = CameraTheme.spPx(context, CameraTheme.SP_MICRO)
        typeface = Typeface.DEFAULT_BOLD
    }
    private val holdPillRect = RectF()
    private val holdPillBottomOffPx = CameraTheme.dpF(context, 22f)
    private val holdPillPadXPx = CameraTheme.dpF(context, 12f)
    private val holdPillHalfHPx = CameraTheme.dpF(context, 13f)
    private var flashStartMs = 0L
    private var meteringHintStartMs = 0L
    private var subjectBoxes: List<SubjectBox> = emptyList()
    private val subjectPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        style = Paint.Style.STROKE
        strokeWidth = CameraTheme.dpF(context, 1.5f)
        strokeCap = Paint.Cap.ROUND
    }
    private val subjectObjColor = Color.parseColor("#FF5CE1E6")
    private val meterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_BRIGHT
        style = Paint.Style.STROKE
        strokeWidth = CameraTheme.dpF(context, 1.25f)
    }
    private val meterSpotRadiusMinPx = CameraTheme.dpF(context, 12f)
    private val meterTickPx = CameraTheme.dpF(context, 5f)
    private val meterAvgInsetPx = CameraTheme.dpF(context, 6f)
    private val meterCornerPx = CameraTheme.dpF(context, 14f)
    private val subjectSegMinPx = CameraTheme.dpF(context, 8f)
    private val evBadgeTopOffPx = CameraTheme.dpF(context, 48f)
    private val evBadgePadXPx = CameraTheme.dpF(context, 14f)
    private val evBadgeHalfHPx = CameraTheme.dpF(context, 15f)
    private val evRailHalfHPx = CameraTheme.dpF(context, 56f)
    private val evRailOffsetXPx = CameraTheme.dpF(context, 28f)
    private val evRailDotRPx = CameraTheme.dpF(context, 4.5f)
    private val evRailNotchHalfWPx = CameraTheme.dpF(context, 5.5f)
    private val evRailTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#80ECEFF3")
        strokeWidth = CameraTheme.dpF(context, 1.5f)
        strokeCap = Paint.Cap.ROUND
    }
    private val evRailNotchPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_BRIGHT
        strokeWidth = CameraTheme.dpF(context, 1.75f)
        strokeCap = Paint.Cap.ROUND
    }
    private val evRailFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        style = Paint.Style.FILL
    }
    private var lastEvDragText = ""
    private var linkedSpotNormX = -1f
    private var linkedSpotNormY = -1f

    private var smoothedTiltDeg = 0f
    private var lastDrawnTiltDeg = Float.NaN
    private var levelHasValue = false
    private var levelVisible = false
    private var levelWasSnapped = false
    private var flatLaySinceMs = 0L
    private var levelHapticArmed = true
    private var focusFadeStartMs = 0L
    private var lastAppliedReqFps = -1f

    private val focusFadeRunnable = Runnable {
        if (focusStartMs > 0L && !focusLocked) {
            focusFadeStartMs = SystemClock.uptimeMillis()
            syncRequestedFrameRate()
            invalidate()
        }
    }
    private val meteringFadeRunnable = Runnable {
        if (meteringHintStartMs > 0L) invalidate()
    }

    private fun syncRequestedFrameRate() {
        if (Build.VERSION.SDK_INT < 35) return
        val want = if (draggingEv || previewEffectiveFps > 30 || focusFadeStartMs > 0L || focusAfPulseStartMs > 0L || flashStartMs > 0L) 60f else 30f
        if (want != lastAppliedReqFps) {
            lastAppliedReqFps = want
            try { requestedFrameRate = want } catch (_: Throwable) {}
        }
    }

    private var pinchTriggered = false
    private var hadMultiTouch = false
    private var downX = 0f
    private var downY = 0f
    private var dragAccumY = 0f
    private var draggingEv = false
    private var longPressTriggered = false
    private var longPressNormX = 0.5f
    private var longPressNormY = 0.5f
    private var lastTapMs = 0L
    private var lastTapX = 0f
    private var lastTapY = 0f
    private var lastManualDragHintMs = 0L

    private val doubleTapDistPx = CameraTheme.dpF(context, 44f)
    private val dragThresholdPx = CameraTheme.dpF(context, 24f)
    private val moveCancelPx = CameraTheme.dpF(context, 14f)
    private val levelHalfSpanPx = CameraTheme.dpF(context, 55f)
    private val levelTickPx = CameraTheme.dpF(context, 14f)
    private val levelBarHalfPx = CameraTheme.dpF(context, 28f)
    private val countdownRadiusPx = CameraTheme.dpF(context, 56f)

    private val longPressRunnable = Runnable {
        if (!draggingEv && !pinchTriggered) {
            longPressTriggered = true
            focusLocked = true
            focusX = downX
            focusY = downY
            focusStartMs = 0L
            performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            onLongPressNormalized(longPressNormX, longPressNormY)
            invalidate()
        }
    }

    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
            removeCallbacks(longPressRunnable)
            pinchTriggered = false
            return true
        }

        override fun onScale(detector: ScaleGestureDetector): Boolean {
            val sf = detector.scaleFactor
            if (sf.isFinite() && sf > 0.5f && sf < 2.0f) {
                pinchTriggered = true
                onPinchScale(sf)
            }
            return true
        }
    })

    fun clearFocusLock() {
        focusLocked = false
        linkedSpotNormX = -1f
        linkedSpotNormY = -1f
        invalidate()
    }

    fun clearFocusRing() {
        removeCallbacks(focusFadeRunnable)
        focusStartMs = 0L
        focusFadeStartMs = 0L
        focusAfResult = 0
        focusAfPulseStartMs = 0L
        syncRequestedFrameRate()
        invalidate()
    }

    fun notifyTapAfResult(focused: Boolean) {
        if (focusStartMs <= 0L || focusLocked) return
        focusAfResult = if (focused) 1 else -1
        focusAfPulseStartMs = SystemClock.uptimeMillis()
        syncRequestedFrameRate()
        invalidate()
    }

    fun setCaptureHoldPrompt(text: String?, isUltra: Boolean = false) {
        if (captureHoldText == text && captureHoldUltra == isUltra) return
        captureHoldText = text
        captureHoldUltra = isUltra
        invalidate()
    }

    fun setSubjectBoxes(boxes: List<SubjectBox>) {
        if (boxes.isEmpty() && subjectBoxes.isEmpty()) return
        subjectBoxes = boxes
        invalidate()
    }

    fun triggerFlash() {
        flashStartMs = SystemClock.uptimeMillis()
        syncRequestedFrameRate()
        invalidate()
    }

    fun showMeteringHint(mode: MeteringMode) {
        meteringMode = mode
        meteringHintStartMs = SystemClock.uptimeMillis()
        removeCallbacks(meteringFadeRunnable)
        postDelayed(meteringFadeRunnable, 1150L)
        invalidate()
    }

    /**
     * Updates electronic level from low-power background `TYPE_ACCELEROMETER` tilt angle.
     * - Snaps visually to `0°` within `±1.2°` (ZERO redraws while held level!).
     * - Clears cleanly after `400 ms` of flat-lay (`|z| > 9.3 m/s²`).
     */
    fun updateTiltDegrees(rawTiltDeg: Float, flatLay: Boolean, suppressHaptic: Boolean = false) {
        val nowMs = SystemClock.uptimeMillis()
        if (flatLay) {
            if (flatLaySinceMs == 0L) flatLaySinceMs = nowMs
            if (nowMs - flatLaySinceMs >= 400L) {
                if (levelVisible) {
                    levelVisible = false
                    levelWasSnapped = false
                    lastDrawnTiltDeg = Float.NaN
                    if (showLevel) invalidate()
                }
                return
            }
        } else {
            flatLaySinceMs = 0L
        }
        val clamped = rawTiltDeg.coerceIn(-45f, 45f)
        smoothedTiltDeg = if (!levelHasValue || (!flatLay && abs(clamped) <= 1.2f)) {
            levelHasValue = true
            clamped
        } else {
            var delta = clamped - smoothedTiltDeg
            if (delta > 45f) delta -= 90f
            if (delta < -45f) delta += 90f
            smoothedTiltDeg + delta * 0.28f
        }
        val absTilt = abs(smoothedTiltDeg)
        val nowLevel = absTilt <= 1.2f
        val nowVisible = !flatLay && absTilt <= 22f
        if (showLevel && !suppressHaptic && nowLevel && levelHapticArmed) {
            levelHapticArmed = false
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        } else if (absTilt > 2.5f) {
            levelHapticArmed = true
        }
        val crossedVis = nowVisible != levelVisible
        val crossedLevel = nowLevel != levelWasSnapped
        levelVisible = nowVisible
        levelWasSnapped = nowLevel
        if (!showLevel || suppressHaptic) return
        if (crossedVis || crossedLevel) {
            lastDrawnTiltDeg = if (nowLevel) 0f else smoothedTiltDeg
            invalidate()
            return
        }
        // Visually snapped at 0° while held level -> 0 invalidations!
        if (!nowVisible || nowLevel) return
        val thresh = if (absTilt < 3.5f) 0.45f else 0.9f
        if (lastDrawnTiltDeg.isNaN() || abs(smoothedTiltDeg - lastDrawnTiltDeg) >= thresh) {
            lastDrawnTiltDeg = smoothedTiltDeg
            invalidate()
        }
    }

    fun updateRollDegrees(orientationDeg: Int, suppressHaptic: Boolean = false) {
        val norm = ((orientationDeg % 360) + 360) % 360
        val mod90 = norm % 90
        val rawTilt = (if (mod90 > 45) mod90 - 90 else mod90).toFloat()
        updateTiltDegrees(rawTilt, flatLay = false, suppressHaptic = suppressHaptic)
    }

    private fun computeFitRect() {
        val w = width.toFloat().coerceAtLeast(1f)
        val fullH = height.toFloat().coerceAtLeast(1f)
        val vTop = viewportBounds.top.coerceIn(0f, fullH - 1f)
        val vBot = if (viewportBounds.bottom > 0f) viewportBounds.bottom.coerceIn(vTop + 1f, fullH) else fullH
        val vh = (vBot - vTop).coerceAtLeast(1f)
        val va = w / vh
        val ia = imageAspect
        if (va < ia) {
            val fh = w / ia
            val top = vTop + (vh - fh) * 0.5f
            fitRect.set(0f, top, w, top + fh)
        } else {
            val fw = vh * ia
            val left = (w - fw) * 0.5f
            fitRect.set(left, vTop, left + fw, vBot)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        if (event.pointerCount > 1 || scaleDetector.isInProgress) {
            hadMultiTouch = true
            removeCallbacks(longPressRunnable)
            if (draggingEv) {
                draggingEv = false
                onEvDragEnd()
                invalidate()
            }
            return true
        }
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragAccumY = 0f
                draggingEv = false
                pinchTriggered = false
                hadMultiTouch = false
                longPressTriggered = false
                computeFitRect()
                if (fitRect.contains(downX, downY)) {
                    longPressNormX = ((downX - fitRect.left) / fitRect.width()).coerceIn(0f, 1f)
                    longPressNormY = ((downY - fitRect.top) / fitRect.height()).coerceIn(0f, 1f)
                    postDelayed(longPressRunnable, 450L)
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (hadMultiTouch || pinchTriggered) return true
                val dx = event.x - downX
                val dy = event.y - downY
                if (abs(dx) > moveCancelPx || abs(dy) > moveCancelPx) {
                    removeCallbacks(longPressRunnable)
                }
                if (!longPressTriggered && !draggingEv && abs(dy) > dragThresholdPx && abs(dy) > abs(dx)) {
                    if (evBadgeProvider().isNotEmpty()) {
                        draggingEv = true
                        dragAccumY = event.y
                        lastEvDragText = evBadgeProvider()
                        syncRequestedFrameRate()
                        invalidate()
                    } else if (manualExposureActive) {
                        val nowHint = SystemClock.uptimeMillis()
                        if (nowHint - lastManualDragHintMs >= 2500L) {
                            lastManualDragHintMs = nowHint
                            onManualVerticalDragHint()
                        }
                    }
                } else if (draggingEv) {
                    val stepPx = dragThresholdPx * 1.1f
                    val delta = dragAccumY - event.y
                    if (abs(delta) >= stepPx) {
                        val steps = (delta / stepPx).toInt()
                        if (steps != 0) {
                            dragAccumY -= steps * stepPx
                            onEvDragStep(steps)
                            val curTxt = evBadgeProvider()
                            val hitZero = (curTxt == "0.0 EV" && lastEvDragText != "0.0 EV")
                            lastEvDragText = curTxt
                            performHapticFeedback(
                                if (hitZero) HapticFeedbackConstants.VIRTUAL_KEY else HapticFeedbackConstants.CLOCK_TICK
                            )
                            invalidate()
                        }
                    }
                }
            }
            MotionEvent.ACTION_UP -> {
                removeCallbacks(longPressRunnable)
                val wasDraggingEv = draggingEv
                if (!draggingEv && !pinchTriggered && !hadMultiTouch && !longPressTriggered) {
                    computeFitRect()
                    val x = event.x
                    val y = event.y
                    if (fitRect.contains(x, y)) {
                        val nowTap = SystemClock.uptimeMillis()
                        val distOk = hypot(x - lastTapX, y - lastTapY) <= doubleTapDistPx
                        if (nowTap - lastTapMs in 40L..260L && distOk) {
                            lastTapMs = 0L
                            clearFocusRing()
                            onDoubleTap()
                        } else {
                            lastTapMs = nowTap
                            lastTapX = x
                            lastTapY = y
                            val nx = ((x - fitRect.left) / fitRect.width()).coerceIn(0f, 1f)
                            val ny = ((y - fitRect.top) / fitRect.height()).coerceIn(0f, 1f)
                            val focused = onTapNormalized(nx, ny)
                            if (focused) {
                                focusLocked = false
                                focusX = x
                                focusY = y
                                focusStartMs = nowTap
                                focusFadeStartMs = 0L
                                focusAfResult = 0
                                focusAfPulseStartMs = 0L
                                removeCallbacks(focusFadeRunnable)
                                postDelayed(focusFadeRunnable, 1130L)
                                if (meteringMode == MeteringMode.SPOT && spotLinkAf) {
                                    linkedSpotNormX = nx
                                    linkedSpotNormY = ny
                                }
                                invalidate()
                            }
                        }
                    }
                }
                draggingEv = false
                if (wasDraggingEv) {
                    syncRequestedFrameRate()
                    onEvDragEnd()
                    invalidate()
                }
            }
            MotionEvent.ACTION_CANCEL -> {
                removeCallbacks(longPressRunnable)
                val wasDraggingEv = draggingEv
                draggingEv = false
                if (wasDraggingEv) {
                    syncRequestedFrameRate()
                    onEvDragEnd()
                    invalidate()
                }
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        computeFitRect()
        val now = SystemClock.uptimeMillis()

        if (showGrid) {
            val dx = fitRect.width() / 3f
            val dy = fitRect.height() / 3f
            canvas.drawLine(fitRect.left + dx, fitRect.top, fitRect.left + dx, fitRect.bottom, gridPaint)
            canvas.drawLine(fitRect.left + 2f * dx, fitRect.top, fitRect.left + 2f * dx, fitRect.bottom, gridPaint)
            canvas.drawLine(fitRect.left, fitRect.top + dy, fitRect.right, fitRect.top + dy, gridPaint)
            canvas.drawLine(fitRect.left, fitRect.top + 2f * dy, fitRect.right, fitRect.top + 2f * dy, gridPaint)
        }

        if (showLevel && levelVisible) {
            val cx = fitRect.centerX()
            val cy = fitRect.centerY()
            val isLevel = abs(smoothedTiltDeg) <= 1.2f
            val drawDeg = if (isLevel) 0f else smoothedTiltDeg
            levelPaint.color = if (isLevel) CameraTheme.ACCENT else CameraTheme.INK_MUTED
            levelPaint.strokeWidth = if (isLevel) levelStrokeActivePx else levelStrokeIdlePx
            canvas.drawLine(cx - levelHalfSpanPx, cy, cx - levelHalfSpanPx + levelTickPx, cy, levelPaint)
            canvas.drawLine(cx + levelHalfSpanPx - levelTickPx, cy, cx + levelHalfSpanPx, cy, levelPaint)
            canvas.save()
            canvas.rotate(-drawDeg, cx, cy)
            canvas.drawLine(cx - levelBarHalfPx, cy, cx + levelBarHalfPx, cy, levelPaint)
            canvas.restore()
        }

        if (focusLocked && focusX >= 0f && focusY >= 0f) {
            focusPaint.color = CameraTheme.ACCENT
            focusPaint.alpha = 255
            canvas.drawCircle(focusX, focusY, focusOuterRadiusPx, focusPaint)
            canvas.drawCircle(focusX, focusY, focusInnerRadiusPx, focusPaint)
        } else if (focusStartMs > 0L) {
            val dt = now - focusStartMs
            val afPulseDt = if (focusAfPulseStartMs > 0L) now - focusAfPulseStartMs else -1L
            val ringColor = if (focusAfResult == -1 && afPulseDt in 0L..420L) CameraTheme.WARN else CameraTheme.ACCENT
            focusPaint.color = ringColor
            if (dt < 180L) {
                // One-shot crisp settle animation (180ms), then 0 wakeups during steady hold!
                val shrink = 1.28f - 0.28f * (dt / 180f)
                focusPaint.alpha = 255
                canvas.drawCircle(focusX, focusY, focusOuterRadiusPx * shrink, focusPaint)
                postInvalidateOnAnimation()
            } else if (focusFadeStartMs == 0L) {
                focusPaint.alpha = 235
                canvas.drawCircle(focusX, focusY, focusOuterRadiusPx, focusPaint)
                if (focusAfResult == 1 && afPulseDt in 0L..200L) {
                    val t = afPulseDt / 200f
                    focusPaint.alpha = ((1f - t) * 210f).toInt().coerceIn(0, 255)
                    canvas.drawCircle(focusX, focusY, focusInnerRadiusPx * (1.08f - 0.08f * t), focusPaint)
                    postInvalidateOnAnimation()
                } else if (focusAfResult == -1 && afPulseDt in 0L..260L) {
                    val t = afPulseDt / 260f
                    focusPaint.alpha = ((1f - t) * 235f).toInt().coerceIn(0, 255)
                    canvas.drawCircle(focusX, focusY, focusOuterRadiusPx * (1.0f + 0.14f * t), focusPaint)
                    postInvalidateOnAnimation()
                } else if (focusAfPulseStartMs > 0L) {
                    focusAfPulseStartMs = 0L
                    syncRequestedFrameRate()
                }
            } else {
                val fdt = now - focusFadeStartMs
                if (fdt < 300L) {
                    val alpha = (1f - fdt / 300f).coerceIn(0f, 1f)
                    focusPaint.alpha = (alpha * 235f).toInt()
                    canvas.drawCircle(focusX, focusY, focusOuterRadiusPx, focusPaint)
                    postInvalidateOnAnimation()
                } else {
                    focusStartMs = 0L
                    focusFadeStartMs = 0L
                    focusAfResult = 0
                    focusAfPulseStartMs = 0L
                    syncRequestedFrameRate()
                }
            }
        }

        if (subjectBoxes.isNotEmpty() && !focusLocked) {
            for (b in subjectBoxes) {
                val l = fitRect.left + b.left * fitRect.width()
                val t = fitRect.top + b.top * fitRect.height()
                val r = fitRect.left + b.right * fitRect.width()
                val bt = fitRect.top + b.bottom * fitRect.height()
                val bw = r - l
                val bh = bt - t
                val seg = minOf(
                    (minOf(bw, bh) * 0.24f).coerceAtLeast(subjectSegMinPx),
                    bw * 0.45f,
                    bh * 0.45f
                )
                subjectPaint.color = when {
                    b.isObject -> subjectObjColor
                    b.isPrimary -> CameraTheme.ACCENT
                    else -> CameraTheme.INK_BRIGHT
                }
                subjectPaint.alpha = if (b.isPrimary) 230 else 135
                canvas.drawLine(l, t, l + seg, t, subjectPaint)
                canvas.drawLine(l, t, l, t + seg, subjectPaint)
                canvas.drawLine(r, t, r - seg, t, subjectPaint)
                canvas.drawLine(r, t, r, t + seg, subjectPaint)
                canvas.drawLine(l, bt, l + seg, bt, subjectPaint)
                canvas.drawLine(l, bt, l, bt - seg, subjectPaint)
                canvas.drawLine(r, bt, r - seg, bt, subjectPaint)
                canvas.drawLine(r, bt, r, bt - seg, subjectPaint)
            }
        }

        if (countdownNumber > 0) {
            val cx = fitRect.centerX()
            val cy = fitRect.centerY()
            canvas.save()
            canvas.rotate(uiRotationDeg, cx, cy)
            canvas.drawCircle(cx, cy, countdownRadiusPx, countdownBgPaint)
            val fm = countdownTextPaint.fontMetrics
            val baseY = cy - (fm.ascent + fm.descent) * 0.5f
            canvas.drawText(countdownNumber.toString(), cx, baseY, countdownTextPaint)
            canvas.restore()
        }

        if (draggingEv) {
            val txt = evBadgeProvider()
            if (txt.isNotEmpty()) {
                // Minimalist vertical EV rail on the right edge + tactile 0.0 EV center notch + floating pill
                val railX = (fitRect.right - evRailOffsetXPx).coerceAtLeast(fitRect.centerX() + evRailOffsetXPx)
                val railCy = fitRect.centerY()
                val railTop = railCy - evRailHalfHPx
                val railBot = railCy + evRailHalfHPx
                canvas.drawLine(railX, railTop, railX, railBot, evRailTrackPaint)
                val zeroFrac = evZeroFractionProvider().coerceIn(0f, 1f)
                val zeroY = railBot - zeroFrac * (railBot - railTop)
                evRailNotchPaint.color = if (txt == "0.0 EV") CameraTheme.ACCENT else CameraTheme.INK_BRIGHT
                canvas.drawLine(railX - evRailNotchHalfWPx, zeroY, railX + evRailNotchHalfWPx, zeroY, evRailNotchPaint)
                val frac = evFractionProvider().coerceIn(0f, 1f)
                val dotY = railBot - frac * (railBot - railTop)
                canvas.drawCircle(railX, dotY, evRailDotRPx, evRailFillPaint)

                val tw = evBadgeTextPaint.measureText(txt)
                val halfW = tw * 0.5f + evBadgePadXPx
                val cx = (railX - evBadgePadXPx - halfW).coerceAtLeast(fitRect.left + halfW + evRailDotRPx)
                val cy = dotY.coerceIn(railTop, railBot)
                evBadgeRect.set(cx - halfW, cy - evBadgeHalfHPx, cx + halfW, cy + evBadgeHalfHPx)
                canvas.drawRoundRect(evBadgeRect, evBadgeHalfHPx, evBadgeHalfHPx, evBadgeBgPaint)
                canvas.drawRoundRect(evBadgeRect, evBadgeHalfHPx, evBadgeHalfHPx, evBadgeStrokePaint)
                val fm = evBadgeTextPaint.fontMetrics
                canvas.drawText(txt, cx, cy - (fm.ascent + fm.descent) * 0.5f, evBadgeTextPaint)
            }
        }

        if (meteringMode == MeteringMode.SPOT && !manualExposureActive && !focusLocked && focusStartMs == 0L) {
            val useLinked = spotLinkAf && linkedSpotNormX in 0f..1f && linkedSpotNormY in 0f..1f
            val cx = if (useLinked) fitRect.left + linkedSpotNormX * fitRect.width() else fitRect.centerX()
            val cy = if (useLinked) fitRect.top + linkedSpotNormY * fitRect.height() else fitRect.centerY()
            val r = maxOf(meterSpotRadiusMinPx, minOf(fitRect.width(), fitRect.height()) * 0.035f)
            meterPaint.color = CameraTheme.INK_BRIGHT
            meterPaint.alpha = 140
            canvas.drawCircle(cx, cy, r, meterPaint)
            canvas.drawLine(cx - r - meterTickPx, cy, cx - r + meterTickPx * 0.5f, cy, meterPaint)
            canvas.drawLine(cx + r - meterTickPx * 0.5f, cy, cx + r + meterTickPx, cy, meterPaint)
            canvas.drawLine(cx, cy - r - meterTickPx, cx, cy - r + meterTickPx * 0.5f, meterPaint)
            canvas.drawLine(cx, cy + r - meterTickPx * 0.5f, cx, cy + r + meterTickPx, meterPaint)
        }

        if (meteringHintStartMs > 0L) {
            val dt = now - meteringHintStartMs
            if (dt < 1600L) {
                val alphaF = if (dt > 1150L) ((1600L - dt) / 450f).coerceIn(0f, 1f) else 1f
                val cx = fitRect.centerX()
                val cy = fitRect.centerY()
                val minSide = minOf(fitRect.width(), fitRect.height())
                meterPaint.color = if (meteringMode == MeteringMode.HIGHLIGHT) CameraTheme.ACCENT else CameraTheme.INK_BRIGHT
                meterPaint.alpha = (alphaF * 200f).toInt().coerceIn(0, 255)
                when (meteringMode) {
                    MeteringMode.EVALUATIVE -> {
                        val l = fitRect.left + meterAvgInsetPx * 2f
                        val r = fitRect.right - meterAvgInsetPx * 2f
                        val t = fitRect.top + meterAvgInsetPx * 2f
                        val b = fitRect.bottom - meterAvgInsetPx * 2f
                        canvas.drawLine(l, t, l + meterCornerPx, t, meterPaint)
                        canvas.drawLine(l, t, l, t + meterCornerPx, meterPaint)
                        canvas.drawLine(r, t, r - meterCornerPx, t, meterPaint)
                        canvas.drawLine(r, t, r, t + meterCornerPx, meterPaint)
                        canvas.drawLine(l, b, l + meterCornerPx, b, meterPaint)
                        canvas.drawLine(l, b, l, b - meterCornerPx, meterPaint)
                        canvas.drawLine(r, b, r - meterCornerPx, b, meterPaint)
                        canvas.drawLine(r, b, r, b - meterCornerPx, meterPaint)
                    }
                    MeteringMode.CENTER_WEIGHTED -> {
                        canvas.drawCircle(cx, cy, minSide * 0.25f, meterPaint)
                        meterPaint.alpha = (alphaF * 110f).toInt().coerceIn(0, 255)
                        canvas.drawCircle(cx, cy, minSide * 0.16f, meterPaint)
                    }
                    MeteringMode.SPOT -> {
                        val r = maxOf(meterSpotRadiusMinPx, minSide * 0.035f)
                        meterPaint.color = CameraTheme.ACCENT
                        meterPaint.alpha = (alphaF * 235f).toInt().coerceIn(0, 255)
                        canvas.drawCircle(cx, cy, r, meterPaint)
                        canvas.drawCircle(cx, cy, meterAvgInsetPx * 0.35f, meterPaint)
                    }
                    MeteringMode.AVERAGE -> {
                        canvas.drawRect(
                            fitRect.left + meterAvgInsetPx,
                            fitRect.top + meterAvgInsetPx,
                            fitRect.right - meterAvgInsetPx,
                            fitRect.bottom - meterAvgInsetPx,
                            meterPaint
                        )
                    }
                    MeteringMode.HIGHLIGHT -> {
                        val l = fitRect.left + meterAvgInsetPx * 2f
                        val r = fitRect.right - meterAvgInsetPx * 2f
                        val t = fitRect.top + meterAvgInsetPx * 2f
                        canvas.drawLine(l, t, l + meterCornerPx * 1.6f, t, meterPaint)
                        canvas.drawLine(l, t, l, t + meterCornerPx, meterPaint)
                        canvas.drawLine(r, t, r - meterCornerPx * 1.6f, t, meterPaint)
                        canvas.drawLine(r, t, r, t + meterCornerPx, meterPaint)
                        canvas.drawLine(cx - meterCornerPx, t, cx + meterCornerPx, t, meterPaint)
                    }
                }
                if (dt >= 1150L) postInvalidateOnAnimation()
            } else {
                meteringHintStartMs = 0L
            }
        }

        val holdTxt = captureHoldText
        if (!holdTxt.isNullOrEmpty()) {
            val accent = if (captureHoldUltra) CameraTheme.ULTRA_GOLD else CameraTheme.ACCENT
            holdPillStrokePaint.color = accent
            holdPillTextPaint.color = accent
            val tw = holdPillTextPaint.measureText(holdTxt)
            val halfW = tw * 0.5f + holdPillPadXPx
            val cx = fitRect.centerX()
            val cy = (fitRect.bottom - holdPillBottomOffPx).coerceAtLeast(fitRect.top + holdPillHalfHPx * 2f)
            holdPillRect.set(cx - halfW, cy - holdPillHalfHPx, cx + halfW, cy + holdPillHalfHPx)
            canvas.drawRoundRect(holdPillRect, holdPillHalfHPx, holdPillHalfHPx, holdPillBgPaint)
            canvas.drawRoundRect(holdPillRect, holdPillHalfHPx, holdPillHalfHPx, holdPillStrokePaint)
            val fm = holdPillTextPaint.fontMetrics
            canvas.drawText(holdTxt, cx, cy - (fm.ascent + fm.descent) * 0.5f, holdPillTextPaint)
        }

        if (flashStartMs > 0L) {
            val dt = now - flashStartMs
            if (dt < 110L) {
                val a = ((1f - dt / 110f) * 0.55f * 255f).toInt().coerceIn(0, 255)
                flashPaint.alpha = a
                canvas.drawRect(fitRect, flashPaint)
                postInvalidateOnAnimation()
            } else {
                flashStartMs = 0L
                syncRequestedFrameRate()
            }
        }
    }
}
