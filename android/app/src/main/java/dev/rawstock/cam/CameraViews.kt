package dev.rawstock.cam

import android.app.AlertDialog
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView

data class SettingRowHandle(
    val row: LinearLayout,
    val badge: TextView,
    val titleView: TextView,
    val subtitleView: TextView?,
    val tagView: TextView?
) {
    fun updateBadge(ctx: Context, text: String, highlight: Boolean, warnTint: Boolean = false) {
        badge.text = text
        badge.setTextColor(
            when {
                warnTint -> CameraTheme.WARN
                highlight -> CameraTheme.ACCENT
                else -> CameraTheme.INK_MUTED
            }
        )
        badge.typeface = if (highlight || warnTint) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        val bg = badge.background as? GradientDrawable ?: CameraTheme.roundedBg(
            ctx, CameraTheme.BADGE_IDLE, 10f
        ).also { badge.background = it }
        bg.setColor(
            when {
                warnTint -> CameraTheme.WARN_SOFT
                highlight -> CameraTheme.ACCENT_SOFT
                else -> CameraTheme.BADGE_IDLE
            }
        )
        titleView.setTextColor(if (warnTint) CameraTheme.WARN else CameraTheme.INK)
        row.contentDescription = "${titleView.text}，$text"
    }

    fun setTag(text: String?, isWysiwyg: Boolean = false) {
        val tv = tagView ?: return
        if (text.isNullOrEmpty()) {
            tv.visibility = View.GONE
            return
        }
        tv.visibility = View.VISIBLE
        tv.text = text
        tv.setTextColor(if (isWysiwyg) CameraTheme.ACCENT else CameraTheme.INK_MUTED)
        (tv.background as? GradientDrawable)?.setColor(
            if (isWysiwyg) CameraTheme.ACCENT_SOFT else CameraTheme.BADGE_IDLE
        )
    }

    fun setEnabledState(enabled: Boolean) {
        row.isEnabled = enabled
        row.isClickable = enabled
        row.alpha = if (enabled) 1f else 0.42f
    }

    /** Soft-dimmed linked state: stays clickable so tapping explains why the control is auto-linked. */
    fun setSoftLinked(linked: Boolean) {
        row.isEnabled = true
        row.isClickable = true
        row.alpha = if (linked) 0.56f else 1f
    }
}

data class CollapsibleSectionHandle(
    val header: LinearLayout,
    val body: LinearLayout,
    val chevron: TextView,
    val titleView: TextView
)

/** Shared pure-native View builders using [CameraTheme] tokens and 48dp minimum touch targets. */
object CameraViews {
    fun darkDialog(ctx: Context): AlertDialog.Builder =
        AlertDialog.Builder(ctx, R.style.Theme_Rawstock_Dialog)

    fun pillChip(
        ctx: Context,
        text: String,
        selected: Boolean,
        contentDesc: String = text,
        minHeightDp: Int = 38,
        onClick: () -> Unit
    ): TextView = TextView(ctx).apply {
        this.text = text
        contentDescription = contentDesc
        gravity = Gravity.CENTER
        maxLines = 1
        isSingleLine = true
        minHeight = CameraTheme.dp(ctx, minHeightDp)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
        setPadding(CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 6), CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 6))
        stylePillChip(ctx, this, selected)
        setOnClickListener { onClick() }
    }

    fun stylePillChip(ctx: Context, tv: TextView, selected: Boolean) {
        tv.setTextColor(if (selected) CameraTheme.INK_ON_ACCENT else CameraTheme.INK)
        tv.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        val bg = tv.background as? GradientDrawable ?: CameraTheme.roundedBg(
            ctx, CameraTheme.SURFACE_ALT, 18f, CameraTheme.RIM, 0.75f
        ).also { tv.background = it }
        bg.setColor(if (selected) CameraTheme.ACCENT else CameraTheme.SURFACE_ALT)
        bg.setStroke(
            CameraTheme.dpF(ctx, 0.75f).toInt().coerceAtLeast(1),
            if (selected) CameraTheme.ACCENT else CameraTheme.RIM
        )
    }

    fun weightedLp(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)

    fun sectionHeader(ctx: Context, title: String): TextView =
        TextView(ctx).apply {
            text = title
            setTextColor(CameraTheme.ACCENT_HEADER)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 14), CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 4))
        }

    fun collapsibleSection(
        ctx: Context,
        title: String,
        initiallyExpanded: Boolean = false,
        onToggle: (Boolean) -> Unit = {}
    ): CollapsibleSectionHandle {
        var expanded = initiallyExpanded
        val chevron = TextView(ctx).apply {
            text = if (expanded) "收起 ▴" else "展开 ▾"
            setTextColor(CameraTheme.INK_MUTED)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
        }
        val body = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            visibility = if (expanded) View.VISIBLE else View.GONE
        }
        val titleView = TextView(ctx).apply {
            text = title
            setTextColor(CameraTheme.ACCENT_HEADER)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            typeface = Typeface.DEFAULT_BOLD
        }
        val header = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = CameraTheme.dp(ctx, CameraTheme.MIN_TOUCH_DP)
            setPadding(CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 6), CameraTheme.dp(ctx, 6))
            isClickable = true
            isFocusable = true
            contentDescription = "$title，${if (expanded) "已展开" else "已折叠"}"
            addView(titleView, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(chevron)
            setOnClickListener {
                expanded = !expanded
                body.visibility = if (expanded) View.VISIBLE else View.GONE
                chevron.text = if (expanded) "收起 ▴" else "展开 ▾"
                contentDescription = "${titleView.text}，${if (expanded) "已展开" else "已折叠"}"
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                onToggle(expanded)
            }
        }
        return CollapsibleSectionHandle(header, body, chevron, titleView)
    }

    fun settingRow(
        ctx: Context,
        title: String,
        initialBadge: String,
        highlight: Boolean = false,
        warnTint: Boolean = false,
        subtitle: String? = null,
        tagText: String? = null,
        tagWysiwyg: Boolean = false,
        confirmTitle: String? = null,
        confirmMessage: String? = null,
        confirmPositive: String = "确定",
        onClick: () -> Unit
    ): SettingRowHandle {
        val badge = TextView(ctx).apply {
            text = initialBadge
            maxLines = 1
            isSingleLine = true
            maxWidth = CameraTheme.dp(ctx, 132)
            ellipsize = TextUtils.TruncateAt.END
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_CAPTION)
            setPadding(CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 4))
            background = CameraTheme.roundedBg(ctx, CameraTheme.BADGE_IDLE, 10f)
        }
        val tagView = if (tagText != null) {
            TextView(ctx).apply {
                text = tagText
                maxLines = 1
                isSingleLine = true
                ellipsize = TextUtils.TruncateAt.END
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                setTextColor(if (tagWysiwyg) CameraTheme.ACCENT else CameraTheme.INK_MUTED)
                setPadding(CameraTheme.dp(ctx, 5), CameraTheme.dp(ctx, 1), CameraTheme.dp(ctx, 5), CameraTheme.dp(ctx, 1))
                background = CameraTheme.roundedBg(
                    ctx,
                    if (tagWysiwyg) CameraTheme.ACCENT_SOFT else CameraTheme.BADGE_IDLE,
                    6f
                )
            }
        } else null

        val titleView = TextView(ctx).apply {
            text = title
            setTextColor(if (warnTint) CameraTheme.WARN else CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_BODY)
            maxLines = 2
        }
        val titleRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(titleView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT, 0f).apply {
                weight = 0f
            })
            if (tagView != null) {
                addView(hSpacer(ctx, 6))
                addView(tagView)
            }
        }
        val subtitleView = if (!subtitle.isNullOrEmpty()) {
            TextView(ctx).apply {
                text = subtitle
                setTextColor(CameraTheme.INK_SUBTLE)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                maxLines = 3
                ellipsize = TextUtils.TruncateAt.END
                setPadding(0, CameraTheme.dp(ctx, 2), 0, 0)
            }
        } else null

        val textCol = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            addView(titleRow)
            if (subtitleView != null) addView(subtitleView)
        }
        val row = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = CameraTheme.dp(ctx, CameraTheme.MIN_TOUCH_DP)
            setPadding(CameraTheme.dp(ctx, 6), CameraTheme.dp(ctx, 8), CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 8))
            isClickable = true
            isFocusable = true
            val mask = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = CameraTheme.dpF(ctx, 10f)
                setColor(Color.WHITE)
            }
            background = RippleDrawable(ColorStateList.valueOf(0x26F2C063), null, mask)
            addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                rightMargin = CameraTheme.dp(ctx, 8)
            })
            addView(badge, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
            ))
            setOnClickListener {
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                if (confirmTitle != null && confirmMessage != null) {
                    darkDialog(ctx)
                        .setTitle(confirmTitle)
                        .setMessage(confirmMessage)
                        .setPositiveButton(confirmPositive) { _, _ -> onClick() }
                        .setNegativeButton("取消", null)
                        .show()
                } else {
                    onClick()
                }
            }
        }
        return SettingRowHandle(row, badge, titleView, subtitleView, tagView).also {
            it.updateBadge(ctx, initialBadge, highlight, warnTint)
        }
    }

    fun divider(ctx: Context): View = View(ctx).apply {
        setBackgroundColor(CameraTheme.DIVIDER)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1)
    }

    fun hSpacer(ctx: Context, dpVal: Int): View = View(ctx).apply {
        layoutParams = LinearLayout.LayoutParams(CameraTheme.dp(ctx, dpVal), 1)
    }
}
