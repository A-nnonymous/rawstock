package dev.rawstock.cam

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.roundToInt

/**
 * Pure-Canvas precision stop ruler (48dp touch height, vertical tick marks, amber center needle,
 * haptic `CLOCK_TICK` on every stop change) replacing generic Android `SeekBar`.
 */
internal class StopRulerView(
    context: Context,
    private val onIndexChanged: (index: Int, fromUser: Boolean) -> Unit,
    private val onTouchFinished: () -> Unit = {}
) : View(context) {
    private var maxIdx = 12
    private var curIdx = 6
    private var zeroIdx = 6
    private var majorEvery = 3

    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
    }
    private val needlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT
        strokeWidth = CameraTheme.dpF(context, 2.2f)
        strokeCap = Paint.Cap.ROUND
    }
    private val activeTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.ACCENT_STROKE
        strokeWidth = CameraTheme.dpF(context, 2.0f)
        strokeCap = Paint.Cap.ROUND
    }
    private val landmarkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = CameraTheme.INK_SUBTLE
        textAlign = Paint.Align.CENTER
        textSize = CameraTheme.spPx(context, 8.5f)
        typeface = Typeface.MONOSPACE
    }
    private val majorStrokePx = CameraTheme.dpF(context, 1.5f)
    private val minorStrokePx = CameraTheme.dpF(context, 1.0f)
    private val padXPx = CameraTheme.dpF(context, 14f)
    private val dotRadiusPx = CameraTheme.dpF(context, 3.0f)

    /** Micro stop landmarks `(index, label)` drawn below the tick rail (e.g. `-2 / 0 / +2`, `1/1000 / 1/60 / 1s`). */
    var landmarks: List<Pair<Int, String>> = emptyList()
        set(value) {
            field = value
            invalidate()
        }

    var max: Int
        get() = maxIdx
        set(value) {
            maxIdx = value.coerceAtLeast(1)
            curIdx = curIdx.coerceIn(0, maxIdx)
            invalidate()
        }

    var progress: Int
        get() = curIdx
        set(value) {
            val clamped = value.coerceIn(0, maxIdx)
            if (clamped != curIdx) {
                curIdx = clamped
                invalidate()
            }
        }

    fun configureTicks(maxIndex: Int, zeroIndex: Int, majorStep: Int = 3) {
        maxIdx = maxIndex.coerceAtLeast(1)
        zeroIdx = zeroIndex.coerceIn(0, maxIdx)
        majorEvery = majorStep.coerceAtLeast(1)
        curIdx = curIdx.coerceIn(0, maxIdx)
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val h = CameraTheme.dp(context, CameraTheme.MIN_TOUCH_DP)
        val w = MeasureSpec.getSize(widthMeasureSpec).coerceAtLeast(CameraTheme.dp(context, 120))
        setMeasuredDimension(w, resolveSize(h, heightMeasureSpec))
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                updateFromTouchX(event.x)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                updateFromTouchX(event.x)
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                onTouchFinished()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun updateFromTouchX(x: Float) {
        val usableW = (width - padXPx * 2f).coerceAtLeast(1f)
        val frac = ((x - padXPx) / usableW).coerceIn(0f, 1f)
        val next = (frac * maxIdx).roundToInt().coerceIn(0, maxIdx)
        if (next != curIdx) {
            curIdx = next
            val isDetent = next == zeroIdx || next == 0 || landmarks.any { it.first == next }
            performHapticFeedback(
                if (isDetent) HapticFeedbackConstants.VIRTUAL_KEY else HapticFeedbackConstants.CLOCK_TICK
            )
            invalidate()
            onIndexChanged(curIdx, true)
        }
    }

    var suppressTrackAtIndexZero: Boolean = false

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val usableW = (width - padXPx * 2f).coerceAtLeast(1f)
        val hasLandmarks = landmarks.isNotEmpty()
        val cy = height * if (hasLandmarks) 0.42f else 0.54f
        val curX = padXPx + (curIdx.toFloat() / maxIdx.toFloat()) * usableW
        val zeroX = padXPx + (zeroIdx.toFloat() / maxIdx.toFloat()) * usableW
        if (abs(curX - zeroX) > 2f && !(suppressTrackAtIndexZero && curIdx == 0)) {
            canvas.drawLine(zeroX, cy, curX, cy, activeTrackPaint)
        }
        val step = if (maxIdx > 28) 2 else 1
        var i = 0
        while (i <= maxIdx) {
            val x = padXPx + (i.toFloat() / maxIdx.toFloat()) * usableW
            val isZero = (i == zeroIdx)
            val isMajor = isZero || ((i - zeroIdx) % majorEvery == 0)
            val halfH = when {
                isZero -> height * 0.21f
                isMajor -> height * 0.16f
                else -> height * 0.10f
            }
            tickPaint.color = when {
                i == curIdx -> CameraTheme.ACCENT
                isZero -> CameraTheme.INK_BRIGHT
                isMajor -> CameraTheme.INK_MUTED
                else -> CameraTheme.RIM
            }
            tickPaint.strokeWidth = if (isMajor) majorStrokePx else minorStrokePx
            canvas.drawLine(x, cy - halfH, x, cy + halfH, tickPaint)
            i += step
        }
        // Always ensure endpoint, zeroIdx, and landmark ticks are drawn even when stepped by 2
        // (fixes missing odd 5200K zeroIdx=17 & 3200K landmark=7 ticks on WB 41-step ruler!).
        if (step > 1) {
            fun drawSpecialTick(idx: Int) {
                if (idx !in 0..maxIdx || idx % step == 0) return
                val x = padXPx + (idx.toFloat() / maxIdx.toFloat()) * usableW
                val isZero = (idx == zeroIdx)
                val halfH = if (isZero) height * 0.21f else height * 0.16f
                tickPaint.color = when {
                    idx == curIdx -> CameraTheme.ACCENT
                    isZero -> CameraTheme.INK_BRIGHT
                    else -> CameraTheme.INK_MUTED
                }
                tickPaint.strokeWidth = majorStrokePx
                canvas.drawLine(x, cy - halfH, x, cy + halfH, tickPaint)
            }
            drawSpecialTick(maxIdx)
            drawSpecialTick(zeroIdx)
            for ((idx, _) in landmarks) drawSpecialTick(idx)
        }
        if (hasLandmarks) {
            val labelY = height - CameraTheme.dpF(context, 4f)
            var lastRightX = Float.NEGATIVE_INFINITY
            val minGap = CameraTheme.dpF(context, 6f)
            for ((idx, text) in landmarks) {
                if (idx !in 0..maxIdx) continue
                val halfW = landmarkPaint.measureText(text) * 0.5f
                val minX = maxOf(padXPx, halfW + CameraTheme.dpF(context, 2f))
                val maxX = minOf(width - padXPx, width - halfW - CameraTheme.dpF(context, 2f)).coerceAtLeast(minX)
                val x = (padXPx + (idx.toFloat() / maxIdx.toFloat()) * usableW).coerceIn(minX, maxX)
                if (x - halfW < lastRightX + minGap) continue
                landmarkPaint.color = if (idx == curIdx) CameraTheme.ACCENT else CameraTheme.INK_SUBTLE
                canvas.drawText(text, x, labelY, landmarkPaint)
                lastRightX = x + halfW
            }
        }
        // Crisp amber needle + indicator dot at active stop.
        val needleHalf = height * 0.25f
        canvas.drawLine(curX, cy - needleHalf, curX, cy + needleHalf, needlePaint)
        canvas.drawCircle(curX, cy - needleHalf - dotRadiusPx * 0.8f, dotRadiusPx, needlePaint)
    }
}

/** Narrow 5-field exposure patch preventing drawer edits from ever clobbering unrelated prefs. */
internal data class ExposurePatch(
    val evComp: Int? = null,
    val manualExposureEnabled: Boolean? = null,
    val manualShutterIdx: Int? = null,
    val manualIsoIdx: Int? = null,
    val manualWbKelvin: Int? = null
)

/**
 * Owns EV compensation & M-mode (S / ISO / WB) drawers, lens-clamped stop lists,
 * honest M-mode locked readouts, pure-Canvas [StopRulerView], WB preset cycling, and debounced `savePrefs()`.
 *
 * State integrity (v2.0.0): reads single-source-of-truth prefs via [prefsProvider] and emits
 * narrow 5-field [ExposurePatch] updates instead of caching a forked `CameraPrefState`.
 */
internal class ExposureDrawerController(
    private val ctx: Context,
    private val prefsProvider: () -> CameraPrefState,
    private val onPatchPrefs: (ExposurePatch) -> Unit,
    private val onPersistDebounced: () -> Unit,
    private val onApplyExposure: (enabled: Boolean, shutterNs: Long, iso: Int) -> Unit,
    private val onApplyWb: (kelvin: Int) -> Unit,
    private val onApplyEv: (step: Int) -> Unit,
    private val onToast: (String) -> Unit,
    private val onExpandChanged: () -> Unit
) {
    lateinit var evBarContainer: LinearLayout
        private set
    lateinit var evValueLabel: TextView
        private set
    lateinit var evRuler: StopRulerView
        private set
    lateinit var manualBarContainer: LinearLayout
        private set
    lateinit var manualTabS: TextView
        private set
    lateinit var manualTabIso: TextView
        private set
    lateinit var manualTabWb: TextView
        private set
    lateinit var manualResetBtn: TextView
        private set
    lateinit var manualValueLabel: TextView
        private set
    lateinit var manualRuler: StopRulerView
        private set
    lateinit var manualTogglePill: TextView
        private set
    lateinit var evTogglePill: TextView
        private set

    var evExpanded = false
        private set
    var manualExpanded = false
        private set
    private var manualTab = 0 // 0=S, 1=ISO, 2=WB
    private val prefs: CameraPrefState get() = prefsProvider()
    private var activeLens: LensInfo? = null
    private var lastExpNs = 10_000_000L
    private var lastIso = 100
    private val uiHandler = Handler(Looper.getMainLooper())
    private var persistPending = false
    private val persistRunnable = Runnable {
        persistPending = false
        onPersistDebounced()
    }

    private companion object {
        val WB_PRESETS_K = intArrayOf(0, 3200, 4200, 5200, 6500)
    }

    private fun shutterCandidates(): List<Long> {
        val l = activeLens ?: return CameraTheme.SHUTTER_STOPS_NS.toList()
        return CameraTheme.SHUTTER_STOPS_NS.filterIndexed { i, v -> i == 0 || v in l.minExposureNs..l.maxExposureNs }
    }

    private fun isoCandidates(): List<Int> {
        val l = activeLens ?: return CameraTheme.ISO_STOPS.toList()
        return CameraTheme.ISO_STOPS.filterIndexed { i, v -> i == 0 || v in l.minIso..l.maxIso }
    }

    fun build(
        onToggleManual: () -> Unit,
        onToggleEv: () -> Unit
    ) {
        val dp = { v: Int -> CameraTheme.dp(ctx, v) }

        evBarContainer = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            setPadding(dp(6), dp(2), dp(6), dp(6))
        }
        evValueLabel = TextView(ctx).apply {
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            typeface = Typeface.DEFAULT_BOLD
            text = "0.0 EV"
            minWidth = dp(58)
        }
        evRuler = StopRulerView(
            ctx,
            onIndexChanged = { p, fromUser ->
                if (!fromUser) return@StopRulerView
                val lens = activeLens
                val minS = lens?.evMinStep ?: -6
                val stepSize = lens?.evStepSize ?: (1f / 3f)
                val nextEv = minS + p
                onPatchPrefs(ExposurePatch(evComp = nextEv))
                updateEvLabel(nextEv * stepSize)
                onApplyEv(nextEv)
            },
            onTouchFinished = { schedulePersist() }
        ).apply {
            contentDescription = "曝光补偿标尺"
            configureTicks(12, 6, 3)
        }
        val evReset = CameraViews.pillChip(ctx, "归零", false, "曝光补偿归零", 44) {
            val minS = activeLens?.evMinStep ?: -6
            onPatchPrefs(ExposurePatch(evComp = 0))
            evRuler.progress = -minS
            onApplyEv(0)
            updateEvLabel(0f)
            schedulePersist()
        }
        evBarContainer.addView(evValueLabel)
        evBarContainer.addView(evRuler, LinearLayout.LayoutParams(0, dp(CameraTheme.MIN_TOUCH_DP), 1f))
        evBarContainer.addView(CameraViews.hSpacer(ctx, 6))
        evBarContainer.addView(evReset)

        manualBarContainer = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(6), dp(2), dp(6), dp(6))
        }
        val mTabRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        fun compactManualTab(tv: TextView): TextView = tv.apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(dp(4), dp(6), dp(4), dp(6))
            ellipsize = TextUtils.TruncateAt.END
        }
        manualTabS = compactManualTab(CameraViews.pillChip(ctx, "S 自动", true, "手动快门速度", 44) { switchManualTab(0) })
        manualTabIso = compactManualTab(CameraViews.pillChip(ctx, "ISO 自动", false, "手动感光度", 44) { switchManualTab(1) })
        manualTabWb = compactManualTab(CameraViews.pillChip(ctx, "WB 自动", false, "手动白平衡色温（再次轻点切换预设）", 44) {
            if (manualTab == 2) {
                cycleWbPreset()
            } else {
                switchManualTab(2)
            }
        })
        manualResetBtn = compactManualTab(CameraViews.pillChip(ctx, "全自动", false, "轻点重置当前项，长按全部恢复自动", 44) {
            resetCurrentManualTab()
        }).apply {
            setOnLongClickListener {
                resetAllManual()
                performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                true
            }
        }
        mTabRow.addView(manualTabS, CameraViews.weightedLp())
        mTabRow.addView(CameraViews.hSpacer(ctx, 4))
        mTabRow.addView(manualTabIso, CameraViews.weightedLp())
        mTabRow.addView(CameraViews.hSpacer(ctx, 4))
        mTabRow.addView(manualTabWb, CameraViews.weightedLp())
        mTabRow.addView(CameraViews.hSpacer(ctx, 4))
        mTabRow.addView(manualResetBtn, CameraViews.weightedLp())
        manualBarContainer.addView(mTabRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(4) })

        val mSliderRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        manualValueLabel = TextView(ctx).apply {
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            typeface = Typeface.DEFAULT_BOLD
            text = "S AUTO"
            minWidth = dp(76)
        }
        manualRuler = StopRulerView(
            ctx,
            onIndexChanged = { p, fromUser ->
                if (!fromUser) return@StopRulerView
                when (manualTab) {
                    0 -> {
                        val list = shutterCandidates()
                        val chosen = list.getOrElse(p.coerceIn(0, list.lastIndex)) { 0L }
                        val globalIdx = if (chosen == 0L) 0 else nearestGlobalShutterIdx(chosen)
                        onPatchPrefs(ExposurePatch(manualShutterIdx = globalIdx))
                        applyManualExposureState()
                    }
                    1 -> {
                        val list = isoCandidates()
                        val chosen = list.getOrElse(p.coerceIn(0, list.lastIndex)) { 0 }
                        val globalIdx = if (chosen == 0) 0 else nearestGlobalIsoIdx(chosen)
                        onPatchPrefs(ExposurePatch(manualIsoIdx = globalIdx))
                        applyManualExposureState()
                    }
                    2 -> {
                        // Support extended 2000K..10000K range in 200K steps (41 steps + AUTO at 0).
                        val k = if (p == 0) 0 else (2000 + (p - 1) * 200).coerceIn(2000, 10000)
                        onPatchPrefs(ExposurePatch(manualWbKelvin = k))
                        onApplyWb(k)
                    }
                }
                syncManualUi()
            },
            onTouchFinished = { schedulePersist() }
        ).apply {
            contentDescription = "手动参数标尺"
            configureTicks(CameraTheme.SHUTTER_STOPS_NS.lastIndex, 0, 3)
        }
        mSliderRow.addView(manualValueLabel)
        mSliderRow.addView(manualRuler, LinearLayout.LayoutParams(0, dp(CameraTheme.MIN_TOUCH_DP), 1f))
        manualBarContainer.addView(mSliderRow)

        manualTogglePill = CameraViews.pillChip(ctx, "M", isManualAnyActive(), "手动曝光与色温 M 档", 42) {
            onToggleManual()
        }.apply { minWidth = dp(CameraTheme.MIN_TOUCH_DP) }

        evTogglePill = CameraViews.pillChip(ctx, "EV 0.0", false, "曝光补偿 EV", 42) {
            onToggleEv()
        }.apply { minWidth = dp(60) }
    }

    private fun cycleWbPreset() {
        val cur = prefs.manualWbKelvin
        val next = WB_PRESETS_K.firstOrNull { it > cur } ?: 0
        onPatchPrefs(ExposurePatch(manualWbKelvin = next))
        onApplyWb(next)
        syncManualUi()
        schedulePersist()
        manualTabWb.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        onToast(if (next == 0) "白平衡：自动" else "色温预设：${next}K")
    }

    private fun resetAllManual() {
        onPatchPrefs(
            ExposurePatch(
                manualExposureEnabled = false,
                manualShutterIdx = 0,
                manualIsoIdx = 0,
                manualWbKelvin = 0
            )
        )
        onApplyExposure(false, 10_000_000L, 100)
        onApplyWb(0)
        syncManualUi()
        syncEvPillForManualState()
        schedulePersist()
        onToast("已恢复全部自动曝光与白平衡")
    }

    fun updateState(lens: LensInfo?, aeExpNs: Long, aeIso: Int, deferApply: Boolean = false) {
        activeLens = lens
        lastExpNs = aeExpNs
        lastIso = aeIso
        // Clamp manual S/ISO indices cleanly when switching to a lens with narrower hardware bounds.
        if (lens != null && isManualExpActive()) {
            var nextShIdx = prefs.manualShutterIdx
            var nextIsoIdx = prefs.manualIsoIdx
            var clampedAny = false
            if (nextShIdx > 0) {
                val curNs = CameraTheme.SHUTTER_STOPS_NS.getOrElse(nextShIdx) { aeExpNs }
                val cands = shutterCandidates()
                val clampedNs = curNs.coerceIn(lens.minExposureNs, lens.maxExposureNs)
                if (clampedNs != curNs && cands.size > 1) {
                    val mapped = cands[nearestShutterIdxIn(cands, clampedNs)]
                    val gIdx = nearestGlobalShutterIdx(mapped)
                    if (gIdx != nextShIdx) {
                        nextShIdx = gIdx
                        clampedAny = true
                    }
                }
            }
            if (nextIsoIdx > 0) {
                val curIso = CameraTheme.ISO_STOPS.getOrElse(nextIsoIdx) { aeIso }
                val cands = isoCandidates()
                val clampedIso = curIso.coerceIn(lens.minIso, lens.maxIso)
                if (clampedIso != curIso && cands.size > 1) {
                    val mapped = cands[nearestIsoIdxIn(cands, clampedIso)]
                    val gIdx = nearestGlobalIsoIdx(mapped)
                    if (gIdx != nextIsoIdx) {
                        nextIsoIdx = gIdx
                        clampedAny = true
                    }
                }
            }
            if (clampedAny) {
                onPatchPrefs(ExposurePatch(manualShutterIdx = nextShIdx, manualIsoIdx = nextIsoIdx))
                schedulePersist()
                if (!deferApply) {
                    val sh = if (nextShIdx > 0) CameraTheme.SHUTTER_STOPS_NS.getOrElse(nextShIdx) { aeExpNs } else aeExpNs
                    val iso = if (nextIsoIdx > 0) CameraTheme.ISO_STOPS.getOrElse(nextIsoIdx) { aeIso } else aeIso
                    onApplyExposure(true, sh, iso)
                }
            }
        }
        syncEvPillForManualState()
        if (manualExpanded) syncManualUi()
    }

    fun updateLiveExposure(expNs: Long, iso: Int) {
        if (isManualExpActive()) return
        lastExpNs = expNs
        lastIso = iso
        if (manualExpanded) syncManualUi()
    }

    fun isManualExpActive(): Boolean = prefs.manualShutterIdx > 0 || prefs.manualIsoIdx > 0
    fun isManualAnyActive(): Boolean = isManualExpActive() || prefs.manualWbKelvin > 0

    fun toggleManual() {
        manualExpanded = !manualExpanded
        if (manualExpanded) {
            evExpanded = false
            evBarContainer.visibility = View.GONE
            manualBarContainer.visibility = View.VISIBLE
            syncManualUi()
        } else {
            manualBarContainer.visibility = View.GONE
        }
        updateManualPillStyle()
        onExpandChanged()
    }

    fun toggleEv() {
        if (isManualExpActive()) {
            onToast("M 档手动曝光中（点「全自动」切回 EV）")
            return
        }
        evExpanded = !evExpanded
        if (evExpanded) {
            manualExpanded = false
            manualBarContainer.visibility = View.GONE
            updateManualPillStyle()
        }
        evBarContainer.visibility = if (evExpanded) View.VISIBLE else View.GONE
        syncEvPillForManualState()
        onExpandChanged()
    }

    fun collapseAll(): Boolean {
        var changed = false
        if (manualExpanded) {
            manualExpanded = false
            manualBarContainer.visibility = View.GONE
            updateManualPillStyle()
            changed = true
        }
        if (evExpanded) {
            evExpanded = false
            evBarContainer.visibility = View.GONE
            syncEvPillForManualState()
            changed = true
        }
        if (changed) onExpandChanged()
        return changed
    }

    fun syncEvRange(lens: LensInfo) {
        activeLens = lens
        val span = (lens.evMaxStep - lens.evMinStep).coerceAtLeast(1)
        val zeroIdx = (-lens.evMinStep).coerceIn(0, span)
        val stepEv = lens.evStepSize.takeIf { it.isFinite() && it > 0.05f } ?: (1f / 3f)
        val stepsPerStop = (1f / stepEv).roundToInt().coerceAtLeast(1)
        evRuler.configureTicks(span, zeroIdx, stepsPerStop)
        evRuler.landmarks = listOf(-2, -1, 0, 1, 2).mapNotNull { stop ->
            val idx = zeroIdx + stop * stepsPerStop
            if (idx in 0..span) {
                val lbl = when {
                    stop == 0 -> "0"
                    stop > 0 -> "+$stop"
                    else -> "$stop"
                }
                idx to lbl
            } else null
        }
        val clamped = prefs.evComp.coerceIn(lens.evMinStep, lens.evMaxStep)
        if (clamped != prefs.evComp) {
            onPatchPrefs(ExposurePatch(evComp = clamped))
        }
        evRuler.progress = clamped - lens.evMinStep
        updateEvLabel(clamped * lens.evStepSize)
        syncEvPillForManualState()
    }

    fun adjustEvByDelta(deltaStep: Int) {
        if (isManualExpActive()) {
            onToast("M 档手动曝光中（点「全自动」切回 EV）")
            return
        }
        val lens = activeLens ?: return
        val next = (prefs.evComp + deltaStep).coerceIn(lens.evMinStep, lens.evMaxStep)
        if (next != prefs.evComp) {
            onPatchPrefs(ExposurePatch(evComp = next))
            evRuler.progress = next - lens.evMinStep
            onApplyEv(next)
            updateEvLabel(next * lens.evStepSize)
        }
    }

    fun schedulePersist() {
        persistPending = true
        uiHandler.removeCallbacks(persistRunnable)
        uiHandler.postDelayed(persistRunnable, 120L)
    }

    fun flushPersist() {
        uiHandler.removeCallbacks(persistRunnable)
        if (persistPending) {
            persistPending = false
            onPersistDebounced()
        }
    }

    fun currentEvBadgeText(): String {
        if (isManualExpActive()) return ""
        val stepSize = activeLens?.evStepSize ?: (1f / 3f)
        val ev = prefs.evComp * stepSize
        return if (abs(ev) < 0.05f) "0.0 EV" else String.format(Locale.US, "%+.1f EV", ev).replace("+-", "-")
    }

    fun currentEvFraction(): Float {
        val lens = activeLens ?: return 0.5f
        val span = (lens.evMaxStep - lens.evMinStep).coerceAtLeast(1)
        return ((prefs.evComp - lens.evMinStep).toFloat() / span.toFloat()).coerceIn(0f, 1f)
    }

    fun zeroEvFraction(): Float {
        val lens = activeLens ?: return 0.5f
        val span = (lens.evMaxStep - lens.evMinStep).coerceAtLeast(1)
        return ((-lens.evMinStep).toFloat() / span.toFloat()).coerceIn(0f, 1f)
    }

    private fun updateEvLabel(evFloat: Float) {
        val clean = if (abs(evFloat) < 0.05f) "0.0 EV"
        else String.format(Locale.US, "%+.1f EV", evFloat).replace("+-", "-")
        evValueLabel.text = clean
        syncEvPillForManualState()
    }

    private fun syncEvPillForManualState() {
        if (!::evTogglePill.isInitialized) return
        if (isManualExpActive()) {
            evTogglePill.text = "EV —"
            evTogglePill.alpha = 0.45f
            CameraViews.stylePillChip(ctx, evTogglePill, false)
        } else {
            val evFloat = prefs.evComp * (activeLens?.evStepSize ?: (1f / 3f))
            evTogglePill.alpha = 1.0f
            evTogglePill.text = if (abs(evFloat) < 0.05f) "EV 0.0" else String.format(Locale.US, "%+.1f EV", evFloat).replace("+-", "-")
            CameraViews.stylePillChip(ctx, evTogglePill, evExpanded || abs(evFloat) >= 0.05f)
        }
    }

    private fun resetCurrentManualTab() {
        val currentIsActive = when (manualTab) {
            0 -> prefs.manualShutterIdx > 0
            1 -> prefs.manualIsoIdx > 0
            else -> prefs.manualWbKelvin > 0
        }
        if (!currentIsActive && isManualAnyActive()) {
            resetAllManual()
            return
        }
        when (manualTab) {
            0 -> {
                onPatchPrefs(ExposurePatch(manualShutterIdx = 0))
                applyManualExposureState()
                onToast("快门已恢复自动")
            }
            1 -> {
                onPatchPrefs(ExposurePatch(manualIsoIdx = 0))
                applyManualExposureState()
                onToast("ISO 已恢复自动")
            }
            2 -> {
                onPatchPrefs(ExposurePatch(manualWbKelvin = 0))
                onApplyWb(0)
                onToast("白平衡已恢复自动")
            }
        }
        syncManualUi()
        schedulePersist()
    }

    private fun switchManualTab(tab: Int) {
        manualTab = tab
        CameraViews.stylePillChip(ctx, manualTabS, tab == 0)
        CameraViews.stylePillChip(ctx, manualTabIso, tab == 1)
        CameraViews.stylePillChip(ctx, manualTabWb, tab == 2)
        syncManualUi()
    }

    private fun applyManualExposureState() {
        val enabled = isManualExpActive()
        onPatchPrefs(ExposurePatch(manualExposureEnabled = enabled))
        val p = prefs
        val sh = if (p.manualShutterIdx > 0) CameraTheme.SHUTTER_STOPS_NS.getOrElse(p.manualShutterIdx) { lastExpNs } else lastExpNs
        val iso = if (p.manualIsoIdx > 0) CameraTheme.ISO_STOPS.getOrElse(p.manualIsoIdx) { lastIso } else lastIso
        onApplyExposure(enabled, sh, iso)
        syncEvPillForManualState()
        updateManualPillStyle()
    }

    fun syncManualUi() {
        if (!::manualRuler.isInitialized) return
        val sText = when {
            prefs.manualShutterIdx > 0 -> ProgramAeSolver.formatShutterShort(CameraTheme.SHUTTER_STOPS_NS.getOrElse(prefs.manualShutterIdx) { lastExpNs })
            prefs.manualIsoIdx > 0 -> "${ProgramAeSolver.formatShutterShort(lastExpNs)}·锁"
            else -> "S 自动"
        }
        val iText = when {
            prefs.manualIsoIdx > 0 -> {
                val isoVal = CameraTheme.ISO_STOPS.getOrElse(prefs.manualIsoIdx) { lastIso }
                if (isoVal >= 10000) "ISO$isoVal" else "ISO $isoVal"
            }
            prefs.manualShutterIdx > 0 -> "I${lastIso}·锁"
            else -> "ISO 自动"
        }
        val wText = if (prefs.manualWbKelvin <= 0) "WB 自动" else "${prefs.manualWbKelvin}K"
        manualTabS.text = sText
        manualTabIso.text = iText
        manualTabWb.text = wText
        if (::manualResetBtn.isInitialized) {
            val resetLabel = when {
                manualTab == 0 && prefs.manualShutterIdx > 0 -> "重置 S"
                manualTab == 1 && prefs.manualIsoIdx > 0 -> "重置 ISO"
                manualTab == 2 && prefs.manualWbKelvin > 0 -> "重置 WB"
                isManualAnyActive() -> "全自动"
                else -> "自动"
            }
            manualResetBtn.text = resetLabel
            manualResetBtn.alpha = if (isManualAnyActive()) 1.0f else 0.48f
        }
        manualRuler.suppressTrackAtIndexZero = (manualTab == 2)
        when (manualTab) {
            0 -> {
                val list = shutterCandidates()
                manualRuler.configureTicks(list.lastIndex.coerceAtLeast(1), 0, 3)
                manualRuler.landmarks = buildList {
                    add(0 to "AUTO")
                    listOf(1_000_000L to "1/1000", 16_666_667L to "1/60", 1_000_000_000L to "1s").forEach { (ns, lbl) ->
                        val i = nearestShutterIdxIn(list, ns)
                        if (i in 1..list.lastIndex && abs(ln(list[i].toDouble()) - ln(ns.toDouble())) < 0.25) {
                            add(i to lbl)
                        }
                    }
                }.distinctBy { it.first }.sortedBy { it.first }
                val targetNs = if (prefs.manualShutterIdx > 0) CameraTheme.SHUTTER_STOPS_NS.getOrElse(prefs.manualShutterIdx) { lastExpNs } else 0L
                val idx = if (targetNs == 0L) 0 else nearestShutterIdxIn(list, targetNs)
                manualRuler.progress = idx
                manualValueLabel.text = when {
                    targetNs > 0L -> "S ${ProgramAeSolver.formatShutterShort(targetNs)}"
                    prefs.manualIsoIdx > 0 -> "${ProgramAeSolver.formatShutterShort(lastExpNs)}·锁"
                    else -> "S AUTO"
                }
            }
            1 -> {
                val list = isoCandidates()
                manualRuler.configureTicks(list.lastIndex.coerceAtLeast(1), 0, 2)
                manualRuler.landmarks = buildList {
                    add(0 to "AUTO")
                    listOf(100 to "100", 800 to "800", 6400 to "6400").forEach { (isoTarget, lbl) ->
                        val i = nearestIsoIdxIn(list, isoTarget)
                        if (i in 1..list.lastIndex && abs(list[i] - isoTarget) <= isoTarget / 4) {
                            add(i to lbl)
                        }
                    }
                }.distinctBy { it.first }.sortedBy { it.first }
                val targetIso = if (prefs.manualIsoIdx > 0) CameraTheme.ISO_STOPS.getOrElse(prefs.manualIsoIdx) { lastIso } else 0
                val idx = if (targetIso == 0) 0 else nearestIsoIdxIn(list, targetIso)
                manualRuler.progress = idx
                manualValueLabel.text = when {
                    targetIso > 0 -> "ISO $targetIso"
                    prefs.manualShutterIdx > 0 -> "ISO ${lastIso}·锁"
                    else -> "ISO AUTO"
                }
            }
            2 -> {
                manualRuler.configureTicks(41, 17, 5) // 5200K daylight index = 17
                manualRuler.landmarks = listOf(0 to "AUTO", 7 to "3200K", 17 to "5200K", 24 to "6500K")
                manualRuler.progress = if (prefs.manualWbKelvin <= 0) 0 else ((prefs.manualWbKelvin - 2000) / 200 + 1).coerceIn(1, 41)
                manualValueLabel.text = if (prefs.manualWbKelvin <= 0) "WB AUTO" else "${prefs.manualWbKelvin}K"
            }
        }
        updateManualPillStyle()
    }

    fun updateManualPillStyle() {
        if (!::manualTogglePill.isInitialized) return
        CameraViews.stylePillChip(ctx, manualTogglePill, manualExpanded || isManualAnyActive())
    }

    private fun nearestShutterIdxIn(list: List<Long>, ns: Long): Int {
        if (list.size <= 1) return 0
        var best = 1
        var bestDiff = Double.MAX_VALUE
        val target = ln(ns.coerceAtLeast(100_000L).toDouble())
        for (i in 1..list.lastIndex) {
            val d = abs(ln(list[i].toDouble()) - target)
            if (d < bestDiff) { bestDiff = d; best = i }
        }
        return best
    }

    private fun nearestGlobalShutterIdx(ns: Long): Int =
        nearestShutterIdxIn(CameraTheme.SHUTTER_STOPS_NS.toList(), ns)

    private fun nearestIsoIdxIn(list: List<Int>, iso: Int): Int {
        if (list.size <= 1) return 0
        var best = 1
        var bestDiff = Int.MAX_VALUE
        for (i in 1..list.lastIndex) {
            val d = abs(list[i] - iso)
            if (d < bestDiff) { bestDiff = d; best = i }
        }
        return best
    }

    private fun nearestGlobalIsoIdx(iso: Int): Int =
        nearestIsoIdxIn(CameraTheme.ISO_STOPS.toList(), iso)

    fun dispose() {
        persistPending = false
        uiHandler.removeCallbacksAndMessages(null)
    }
}
