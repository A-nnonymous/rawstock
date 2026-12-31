package dev.rawstock.cam

import android.content.Context
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.util.TypedValue

/**
 * Design tokens synchronized with `docs/rawstock_icon.svg` (obsidian surfaces + `#F5B942` accent).
 * Fixed 6-step type scale and 48dp minimum interactive hit target.
 */
object CameraTheme {
    val OBSIDIAN = Color.parseColor("#FF101114")
    val SHEET_BG = Color.parseColor("#F517191F")
    val SURFACE = Color.parseColor("#FF1D2027")
    val SURFACE_ALT = Color.parseColor("#B820232A")
    val SURFACE_PILL = Color.parseColor("#991D2027")
    val BAR_TOP_BG = Color.parseColor("#94101114")
    val DECK_BOT_BG = Color.parseColor("#CF101114")
    val BACKDROP = Color.parseColor("#8C000000")

    val INK = Color.parseColor("#FFECEFF3")
    val INK_BRIGHT = Color.parseColor("#FFF5F7FA")
    val INK_MUTED = Color.parseColor("#CCAEB4BE")
    val INK_SUBTLE = Color.parseColor("#B8B8C0CC")
    val INK_ON_ACCENT = Color.parseColor("#FF101114")

    val ACCENT = Color.parseColor("#FFF5B942")
    val ACCENT_SOFT = Color.parseColor("#2EF5B942")
    val ACCENT_HEADER = Color.parseColor("#CCF5B942")
    val ACCENT_STROKE = Color.parseColor("#66F5B942")
    val ULTRA_GOLD = Color.parseColor("#FFE8C87A")
    val ULTRA_GOLD_SOFT = Color.parseColor("#33E8C87A")
    val ULTRA_GOLD_STROKE = Color.parseColor("#88E8C87A")

    val RIM = Color.parseColor("#44AEB4BE")
    val RIM_STRONG = Color.parseColor("#77ECEFF3")
    val DIVIDER = Color.parseColor("#26AEB4BE")
    val BADGE_IDLE = Color.parseColor("#26AEB4BE")
    val WARN = Color.parseColor("#FFFF9A80")
    val WARN_SOFT = Color.parseColor("#2BFF9A80")
    val TOAST_BG = Color.parseColor("#E61D2027")

    // Fixed 6-step type scale (sp)
    const val SP_MICRO = 10.5f
    const val SP_CAPTION = 12f
    const val SP_BODY = 13.5f
    const val SP_SUBHEAD = 14f
    const val SP_TITLE = 16f
    const val SP_DISPLAY = 64f

    const val MIN_TOUCH_DP = 48

    val SHUTTER_STOPS_NS = longArrayOf(
        0L, 125_000L, 250_000L, 500_000L, 1_000_000L, 2_000_000L, 4_000_000L, 8_000_000L,
        16_666_667L, 33_333_333L, 66_666_667L, 125_000_000L, 250_000_000L,
        500_000_000L, 1_000_000_000L, 2_000_000_000L
    )
    val ISO_STOPS = intArrayOf(0, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)

    fun dp(ctx: Context, v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), ctx.resources.displayMetrics).toInt()

    fun dpF(ctx: Context, v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, ctx.resources.displayMetrics)

    fun spPx(ctx: Context, v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, ctx.resources.displayMetrics)

    fun roundedBg(
        ctx: Context,
        fillColor: Int,
        radiusDp: Float = 16f,
        strokeColor: Int = 0,
        strokeDp: Float = 0f
    ): GradientDrawable = GradientDrawable().apply {
        cornerRadius = dpF(ctx, radiusDp)
        setColor(fillColor)
        if (strokeColor != 0 && strokeDp > 0f) {
            setStroke(dpF(ctx, strokeDp).toInt().coerceAtLeast(1), strokeColor)
        }
    }

    fun ovalBg(
        ctx: Context,
        fillColor: Int,
        strokeColor: Int = 0,
        strokeDp: Float = 0f
    ): GradientDrawable = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        setColor(fillColor)
        if (strokeColor != 0 && strokeDp > 0f) {
            setStroke(dpF(ctx, strokeDp).toInt().coerceAtLeast(1), strokeColor)
        }
    }
}
