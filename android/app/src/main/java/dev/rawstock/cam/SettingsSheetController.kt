package dev.rawstock.cam

import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

data class SettingsUiState(
    val enableUltraHdr: Boolean,
    val hdrRgbGainMap: Boolean,
    val hdrHeadroomBadge: String,
    val hdrHeadroomHighlight: Boolean,
    val hdrBurstBadge: String,
    val hdrBurstHighlight: Boolean,
    val expHdrPreview: Boolean,
    val drtLabel: String,
    val drtIsStandard: Boolean,
    val awbLabel: String,
    val awbIsHalRaw: Boolean,
    val awbMode: String = "HalRaw",
    val manualWbActive: Boolean = false,
    val denoiseBadge: String,
    val denoiseHighlight: Boolean,
    val monoDenoiseBadge: String = "关闭",
    val monoDenoiseLevel: Int = 0,
    val hwHdrBadge: String,
    val hwHdrHighlight: Boolean,
    val paeBadge: String,
    val paeHighlight: Boolean,
    val autoEttrEnabled: Boolean,
    val meteringMode: MeteringMode = MeteringMode.EVALUATIVE,
    val spotLinkAf: Boolean = true,
    val iszBadge: String,
    val iszHighlight: Boolean,
    val remosaicBadge: String,
    val remosaicHighlight: Boolean,
    val idealRawBadge: String = "关",
    val idealRawHighlight: Boolean = false,
    val compactRaw10Badge: String = "关·RAW16",
    val compactRaw10Highlight: Boolean = false,
    val localContrastBadge: String,
    val localContrastLevel: Int,
    val gridOn: Boolean,
    val levelOn: Boolean,
    val zebraOn: Boolean,
    val timerBadge: String,
    val timerHighlight: Boolean,
    val prefer60Fps: Boolean,
    val effectiveFps: Int = 30,
    val fpsThrottleReason: String = "",
    val rememberLast: Boolean,
    val showHud: Boolean,
    val profilerMode: Int,
    val maxResBadge: String,
    val maxResHighlight: Boolean,
    val userLutCount: Int,
    val useF16Compute: Boolean,
    val f16Policy: F16PolicyMode = F16PolicyMode.AUTO,
    val f16SelfTestVerified: Boolean? = null,
    val antiBandingPref: AntiBandingPref = AntiBandingPref.AUTO,
    val detectedFlickerHz: Int = 0,
    val afFocusPriority: Boolean = true,
    val useHeic10Bit: Boolean,
    val heicOverridesHdr: Boolean = false,
    val heicBadgeLabel: String = "HEIC10·P3",
    val heicSubtitle: String = "硬件 Main10 Display P3 + EXIF 2.32（不含 UltraHDR 增益图）",
    val gpuSupportsF16: Boolean? = null,
    val sr2xForcesLumaGainMap: Boolean = false,
    val ultraModeActive: Boolean = false,
    val saveRawDng: Boolean = false,
    val drtTagText: String = "所见即所得",
    val drtTagWysiwyg: Boolean = true,
    val systemZslEnabled: Boolean = false,
    val adpfEnabled: Boolean = true,
    val subjectFocusMode: SubjectFocusMode = SubjectFocusMode.OFF,
    val preferHalCcm: Boolean = true,
    val monoHighAcutance: Boolean = false,
    val enableFilmFx: Boolean = true,
    val activeLutHasFilmFx: Boolean = false,
    val activeLutStrictlyAchromatic: Boolean = false,
    val activeLutName: String = "Neutral",
    val activeModeLabel: String = "单拍",
    val activeLutDisplay: String = "原片",
    val profileDirBadge: String = "整理 ›",
    val profileDirWarn: Boolean = false
)

interface SettingsActions {
    fun onClose()
    fun onRunAutoTune()
    fun onToggleHeic10Bit()
    fun onToggleF16Compute()
    fun onToggleSystemZsl()
    fun onToggleAdpf()
    fun onCycleSubjectFocus()
    fun onToggleUltraHdr()
    fun onToggleHdrGainMode()
    fun onCycleHdrHeadroom()
    fun onCycleHdrBurst()
    fun onToggleExpHdrPreview()
    fun onCycleDrt()
    fun onCycleAwb()
    fun onTogglePreferHalCcm()
    fun onCycleDenoise()
    fun onCycleHwHdr()
    fun onCyclePae()
    fun onToggleEttr()
    fun onCycleAntiBanding()
    fun onToggleAfPriority()
    fun onPickMeteringMode()
    fun onToggleSpotLinkAf()
    fun onToggleIsz()
    fun onToggleRemosaic()
    fun onToggleIdealRaw()
    fun onToggleCompactRaw10()
    fun onResetVlabProbe()
    fun onCycleLocalContrast()
    fun onToggleMonoHighAcutance()
    fun onToggleFilmFx()
    fun onToggleGrid()
    fun onToggleLevel()
    fun onToggleZebra()
    fun onCycleTimer()
    fun onToggleFps()
    fun onToggleRememberLast()
    fun onSaveAsDefault()
    fun onResetFactoryDefaults()
    fun onImportLut()
    fun onImportLutFolder()
    fun onManageUserLuts()
    fun onImportCalibration()
    fun onReprobeHwHdr()
    fun onExportProbeReport()
    fun onToggleHud()
    fun onCycleProfilerMode()
    fun onExportProfilerReport()
    fun onMaintainProfileDir()
    fun onClearProfilerData()
}

/**
 * Modal scrollable settings sheet grouped into 4 everyday sections + 1 default-collapsed
 * `实验室与诊断` section, with plain `所见即所得` / `仅成片生效` tags and confirm dialogs.
 */
class SettingsSheetController(
    private val ctx: Context,
    private val actions: SettingsActions,
    private val stateProvider: () -> SettingsUiState
) {
    lateinit var backdrop: FrameLayout
        private set
    lateinit var card: LinearLayout
        private set
    private lateinit var scroll: ScrollView
    private lateinit var pipelineSummaryView: TextView
    private lateinit var secQualityHeader: View
    private lateinit var secExposureHeader: View
    private lateinit var secViewfinderHeader: View
    private lateinit var secImportHeader: View
    private val jumpChips = mutableListOf<TextView>()

    private lateinit var ultraHdrRow: SettingRowHandle
    private lateinit var outputFmtRow: SettingRowHandle
    private lateinit var f16Row: SettingRowHandle
    private lateinit var hdrGainRow: SettingRowHandle
    private lateinit var hdrHeadRow: SettingRowHandle
    private lateinit var hdrBurstRow: SettingRowHandle
    private lateinit var expHdrRow: SettingRowHandle
    private lateinit var drtRow: SettingRowHandle
    private lateinit var awbRow: SettingRowHandle
    private lateinit var ccmRow: SettingRowHandle
    private lateinit var denoiseRow: SettingRowHandle
    private lateinit var hwHdrRow: SettingRowHandle
    private lateinit var paeRow: SettingRowHandle
    private lateinit var ettrRow: SettingRowHandle
    private lateinit var antiBandingRow: SettingRowHandle
    private lateinit var afPriorityRow: SettingRowHandle
    private lateinit var meteringRow: SettingRowHandle
    private lateinit var spotLinkRow: SettingRowHandle
    private lateinit var iszRow: SettingRowHandle
    private lateinit var remosaicRow: SettingRowHandle
    private lateinit var idealRawRow: SettingRowHandle
    private lateinit var compactRaw10Row: SettingRowHandle
    private lateinit var contrastRow: SettingRowHandle
    private lateinit var monoAcutanceRow: SettingRowHandle
    private lateinit var filmFxRow: SettingRowHandle
    private lateinit var gridRow: SettingRowHandle
    private lateinit var levelRow: SettingRowHandle
    private lateinit var zebraRow: SettingRowHandle
    private lateinit var timerRow: SettingRowHandle
    private lateinit var fpsRow: SettingRowHandle
    private lateinit var rememberRow: SettingRowHandle
    private lateinit var manageLutRow: SettingRowHandle
    private lateinit var manageLutDivider: View
    private lateinit var hudRow: SettingRowHandle
    private lateinit var profilerRow: SettingRowHandle
    private lateinit var maintainDirRow: SettingRowHandle
    private lateinit var probeMergedRow: SettingRowHandle
    private lateinit var zslRow: SettingRowHandle
    private lateinit var adpfRow: SettingRowHandle
    private lateinit var subjectFocusRow: SettingRowHandle
    private lateinit var labSection: CollapsibleSectionHandle
    private var sheetOpenState = false
    private var botInsetPx = 0
    private var topInsetPx = 0
    private val sheetInterp = DecelerateInterpolator(1.8f)

    fun build(): FrameLayout {
        val s = stateProvider()
        backdrop = FrameLayout(ctx).apply {
            visibility = View.GONE
            alpha = 0f
            setBackgroundColor(CameraTheme.BACKDROP)
            isClickable = true
            isFocusable = true
            elevation = CameraTheme.dpF(ctx, 12f)
            setOnClickListener { actions.onClose() }
        }
        val topRad = CameraTheme.dpF(ctx, 24f)
        card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            isClickable = true
            isFocusable = true
            background = GradientDrawable().apply {
                setColor(CameraTheme.SHEET_BG)
                cornerRadii = floatArrayOf(topRad, topRad, topRad, topRad, 0f, 0f, 0f, 0f)
                setStroke(CameraTheme.dpF(ctx, 0.75f).toInt().coerceAtLeast(1), CameraTheme.RIM)
            }
        }

        // Swipe-down drag handle + header bar
        val dragZone = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            isClickable = true
        }
        val handleBar = View(ctx).apply {
            background = CameraTheme.roundedBg(ctx, CameraTheme.RIM_STRONG, 2f)
        }
        dragZone.addView(handleBar, LinearLayout.LayoutParams(CameraTheme.dp(ctx, 36), CameraTheme.dp(ctx, 4)).apply {
            topMargin = CameraTheme.dp(ctx, 10)
            bottomMargin = CameraTheme.dp(ctx, 2)
        })

        val header = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(CameraTheme.dp(ctx, 18), CameraTheme.dp(ctx, 4), CameraTheme.dp(ctx, 8), CameraTheme.dp(ctx, 8))
        }
        header.addView(TextView(ctx).apply {
            text = "相机设置"
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_TITLE)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        header.addView(TextView(ctx).apply {
            text = "下滑关闭"
            setTextColor(CameraTheme.INK_SUBTLE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { rightMargin = CameraTheme.dp(ctx, 4) })
        val closeHit = FrameLayout(ctx).apply {
            contentDescription = "关闭设置"
            isClickable = true
            isFocusable = true
            setOnClickListener { actions.onClose() }
            addView(TextView(ctx).apply {
                text = "✕"
                gravity = Gravity.CENTER
                setTextColor(CameraTheme.INK)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_SUBHEAD)
                typeface = android.graphics.Typeface.DEFAULT_BOLD
                background = CameraTheme.ovalBg(ctx, CameraTheme.BADGE_IDLE)
            }, FrameLayout.LayoutParams(CameraTheme.dp(ctx, 32), CameraTheme.dp(ctx, 32), Gravity.CENTER))
        }
        header.addView(closeHit, LinearLayout.LayoutParams(
            CameraTheme.dp(ctx, CameraTheme.MIN_TOUCH_DP),
            CameraTheme.dp(ctx, CameraTheme.MIN_TOUCH_DP)
        ))
        dragZone.addView(header, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        var dragStartY = 0f
        dragZone.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> { dragStartY = ev.rawY; true }
                MotionEvent.ACTION_MOVE -> {
                    val dy = (ev.rawY - dragStartY).coerceAtLeast(0f)
                    card.translationY = dy
                    true
                }
                MotionEvent.ACTION_UP -> {
                    val dy = (ev.rawY - dragStartY).coerceAtLeast(0f)
                    if (dy >= CameraTheme.dpF(ctx, 80f)) {
                        actions.onClose()
                    } else {
                        card.animate().translationY(0f).setDuration(140L).setInterpolator(sheetInterp).start()
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    card.animate().translationY(0f).setDuration(140L).setInterpolator(sheetInterp).start()
                    true
                }
                else -> false
            }
        }
        card.addView(dragZone, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        card.addView(CameraViews.divider(ctx))

        // v2.0.0: 1-line active pipeline summary + 5-chip Quick-Jump strip for zero-scroll orientation.
        val summaryBar = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(CameraTheme.dp(ctx, 14), CameraTheme.dp(ctx, 6), CameraTheme.dp(ctx, 14), CameraTheme.dp(ctx, 6))
        }
        pipelineSummaryView = TextView(ctx).apply {
            text = buildPipelineSummary(s)
            maxLines = 2
            isSingleLine = false
            ellipsize = android.text.TextUtils.TruncateAt.END
            setTextColor(CameraTheme.INK_MUTED)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 6), CameraTheme.dp(ctx, 10), CameraTheme.dp(ctx, 6))
            background = CameraTheme.roundedBg(ctx, CameraTheme.SURFACE_ALT, 10f, CameraTheme.RIM, 0.5f)
        }
        summaryBar.addView(pipelineSummaryView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = CameraTheme.dp(ctx, 6) })

        val jumpRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        jumpChips.clear()
        val jumpTargets = listOf(
            "画质" to { scrollToSection(secQualityHeader) },
            "曝光" to { scrollToSection(secExposureHeader) },
            "取景" to { scrollToSection(secViewfinderHeader) },
            "滤镜" to { scrollToSection(secImportHeader) },
            "实验室" to {
                if (labSection.body.visibility != View.VISIBLE) {
                    labSection.header.performClick()
                } else {
                    scrollToSection(labSection.header)
                }
            }
        )
        jumpTargets.forEachIndexed { idx, (label, onTap) ->
            val chip = CameraViews.pillChip(ctx, label, idx == 0, "跳转到$label", 42) {
                jumpChips.forEachIndexed { ci, c -> CameraViews.stylePillChip(ctx, c, ci == idx) }
                onTap()
            }.apply {
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                setPadding(CameraTheme.dp(ctx, 4), dpPad(6), CameraTheme.dp(ctx, 4), dpPad(6))
            }
            jumpChips.add(chip)
            jumpRow.addView(chip, CameraViews.weightedLp())
            if (idx < jumpTargets.lastIndex) jumpRow.addView(CameraViews.hSpacer(ctx, 5))
        }
        summaryBar.addView(jumpRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        card.addView(summaryBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        card.addView(CameraViews.divider(ctx))

        val panel = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(CameraTheme.dp(ctx, 14), CameraTheme.dp(ctx, 2), CameraTheme.dp(ctx, 14), CameraTheme.dp(ctx, 24))
        }

        // Prominent one-tap hardware benchmark & auto-tune entry (no jargon, zero gallery clutter!)
        val autoTuneRow = CameraViews.settingRow(
            ctx, "⚡ 一键硬件体检与调优", "开始 ›", highlight = true,
            subtitle = "自动实测 NPU/HTP、16-bit 位深、FP16 提速、HEIC 硬编、ISP 细节与陀螺仪"
        ) { actions.onRunAutoTune() }
        panel.addView(autoTuneRow.row)
        panel.addView(CameraViews.divider(ctx))

        // Group 1: 画质与输出
        outputFmtRow = CameraViews.settingRow(
            ctx, "输出格式",
            if (s.useHeic10Bit) s.heicBadgeLabel else "JPG",
            s.useHeic10Bit && s.heicOverridesHdr,
            subtitle = s.heicSubtitle
        ) { actions.onToggleHeic10Bit() }
        f16Row = CameraViews.settingRow(
            ctx, "GPU 半精度策略 (FP16)",
            f16BadgeFor(s),
            f16HighlightFor(s),
            subtitle = f16SubtitleFor(s)
        ) { actions.onToggleF16Compute() }
        ultraHdrRow = CameraViews.settingRow(
            ctx, "UltraHDR 输出", if (s.enableUltraHdr) "已开启" else "已关闭", s.enableUltraHdr,
            subtitle = "与顶栏 HDR 同步；写入 GainMap 供 OLED 高光提亮"
        ) { actions.onToggleUltraHdr() }
        hdrGainRow = CameraViews.settingRow(
            ctx, "HDR 增益模式", if (s.hdrRgbGainMap) "RGB 彩色" else "亮度兼容",
            s.enableUltraHdr && s.hdrRgbGainMap,
            subtitle = "RGB 保留夕阳/霓虹色相；亮度增益文件更小"
        ) { actions.onToggleHdrGainMode() }
        hdrHeadRow = CameraViews.settingRow(
            ctx, "HDR 高光余量", s.hdrHeadroomBadge, s.hdrHeadroomHighlight,
            subtitle = "单拍 +1.5/+2.3/+3.2EV；HDR+/超清 +2.0/+2.8/+3.5EV"
        ) { actions.onCycleHdrHeadroom() }
        drtRow = CameraViews.settingRow(
            ctx, "影调引擎", s.drtLabel, !s.drtIsStandard,
            tagText = s.drtTagText,
            tagWysiwyg = s.drtTagWysiwyg,
            subtitle = "标准+原片严格所见即所得；加载滤镜时自动对齐影调"
        ) { actions.onCycleDrt() }
        awbRow = CameraViews.settingRow(
            ctx, "白平衡", s.awbLabel, !s.awbIsHalRaw,
            tagText = awbTagText(s),
            tagWysiwyg = s.awbMode == "HalRaw" || s.manualWbActive
        ) { actions.onCycleAwb() }
        ccmRow = CameraViews.settingRow(
            ctx, "色彩矩阵", if (s.preferHalCcm) "取景对齐" else "DNG 标定", s.preferHalCcm,
            tagText = ccmTagText(s),
            tagWysiwyg = s.preferHalCcm && s.awbMode == "HalRaw" && !s.manualWbActive,
            subtitle = "取景对齐：贴合 Spectra 实时色彩（极暖光自动护底）；DNG 标定：双光源色卡还原"
        ) { actions.onTogglePreferHalCcm() }
        val monoActive = s.monoHighAcutance && s.activeLutStrictlyAchromatic
        denoiseRow = CameraViews.settingRow(
            ctx, "降噪", if (monoActive) "黑白·${s.monoDenoiseBadge}" else s.denoiseBadge,
            if (monoActive) s.monoDenoiseLevel != 0 else s.denoiseHighlight,
            subtitle = denoiseSubtitleFor(s)
        ) { actions.onCycleDenoise() }
        contrastRow = CameraViews.settingRow(
            ctx, "微反差", s.localContrastBadge, s.localContrastLevel > 0,
            tagText = if (s.localContrastLevel == 0) "所见即所得" else "仅成片生效",
            tagWysiwyg = s.localContrastLevel == 0
        ) { actions.onCycleLocalContrast() }
        monoAcutanceRow = CameraViews.settingRow(
            ctx, "黑白高解析", monoBadgeFor(s), monoHighlightFor(s),
            tagText = monoTagFor(s),
            tagWysiwyg = !(s.monoHighAcutance && s.activeLutStrictlyAchromatic),
            subtitle = monoSubtitleFor(s)
        ) { actions.onToggleMonoHighAcutance() }
        val (initFxBadge, initFxHi) = filmFxBadgeFor(s)
        filmFxRow = CameraViews.settingRow(
            ctx, "胶片光学质感（光晕与颗粒）", initFxBadge, initFxHi,
            tagText = "仅成片生效",
            tagWysiwyg = false,
            subtitle = "仅对含光学参数的预设（如 纪实扫描 800 / 街头青橙）生效，其余滤镜零开销"
        ) { actions.onToggleFilmFx() }

        secQualityHeader = CameraViews.sectionHeader(ctx, "画质与输出")
        panel.addView(secQualityHeader)
        panel.addView(outputFmtRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(ultraHdrRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(wrapChildRow(hdrGainRow.row)); panel.addView(CameraViews.divider(ctx))
        panel.addView(wrapChildRow(hdrHeadRow.row)); panel.addView(CameraViews.divider(ctx))
        panel.addView(drtRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(awbRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(ccmRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(denoiseRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(contrastRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(monoAcutanceRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(filmFxRow.row)

        // Group 2: 曝光与防抖
        paeRow = CameraViews.settingRow(
            ctx, "程序曝光策略", s.paeBadge, s.paeHighlight,
            subtitle = "结合等效焦距、OIS 与陀螺仪稳持度，压低 ISO 并严守安全快门"
        ) { actions.onCyclePae() }
        meteringRow = CameraViews.settingRow(
            ctx, "测光方式", "${s.meteringMode.glyph} ${s.meteringMode.displayLabel}",
            s.meteringMode != MeteringMode.EVALUATIVE,
            subtitle = s.meteringMode.desc
        ) { actions.onPickMeteringMode() }
        spotLinkRow = CameraViews.settingRow(
            ctx, "点测联动对焦点", if (s.spotLinkAf) "已开启" else "锁定中央",
            s.meteringMode == MeteringMode.SPOT && s.spotLinkAf,
            subtitle = "点测光下跟随点击对焦位置；关闭则始终测量画面正中"
        ) { actions.onToggleSpotLinkAf() }
        subjectFocusRow = CameraViews.settingRow(
            ctx, "对象对焦与测光", s.subjectFocusMode.label,
            s.subjectFocusMode != SubjectFocusMode.OFF,
            subtitle = s.subjectFocusMode.desc
        ) { actions.onCycleSubjectFocus() }
        ettrRow = CameraViews.settingRow(
            ctx, "自动向右曝光 (ETTR)", if (s.autoEttrEnabled) "已开启" else "已关闭", s.autoEttrEnabled,
            subtitle = "闭环分析高光并在安全快门内向右曝光，自动回拉影调保高光"
        ) { actions.onToggleEttr() }
        antiBandingRow = CameraViews.settingRow(
            ctx, "抗频闪 (工频)", antiBandingBadgeFor(s),
            s.antiBandingPref != AntiBandingPref.AUTO,
            subtitle = "自动使用硬件频闪检测；手动 50Hz/60Hz 同步约束慢门与 HDR+ 短帧"
        ) { actions.onCycleAntiBanding() }
        afPriorityRow = CameraViews.settingRow(
            ctx, "快门对焦策略", if (s.afFocusPriority) "对焦优先" else "快门优先",
            s.afFocusPriority,
            subtitle = "对焦优先等待合焦确认（≤600ms）；快门优先尽量即时触发"
        ) { actions.onToggleAfPriority() }
        hdrBurstRow = CameraViews.settingRow(
            ctx, "HDR+ 帧数策略", s.hdrBurstBadge, s.hdrBurstHighlight,
            subtitle = "智能温控会在机身升温时平滑减少连拍帧数"
        ) { actions.onCycleHdrBurst() }
        hwHdrRow = CameraViews.settingRow(
            ctx, "传感器硬件 HDR", s.hwHdrBadge, s.hwHdrHighlight
        ) { actions.onCycleHwHdr() }

        secExposureHeader = CameraViews.sectionHeader(ctx, "曝光与防抖")
        panel.addView(secExposureHeader)
        panel.addView(meteringRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(wrapChildRow(spotLinkRow.row)); panel.addView(CameraViews.divider(ctx))
        panel.addView(subjectFocusRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(afPriorityRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(paeRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(antiBandingRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(ettrRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(hdrBurstRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(hwHdrRow.row)

        // Group 3: 取景与习惯
        gridRow = CameraViews.settingRow(ctx, "三分线网格", if (s.gridOn) "开" else "关", s.gridOn) { actions.onToggleGrid() }
        levelRow = CameraViews.settingRow(ctx, "电子水平仪", if (s.levelOn) "开" else "关", s.levelOn) { actions.onToggleLevel() }
        zebraRow = CameraViews.settingRow(ctx, "过曝斑马纹", if (s.zebraOn) "开" else "关", s.zebraOn) { actions.onToggleZebra() }
        timerRow = CameraViews.settingRow(ctx, "倒计时自拍", s.timerBadge, s.timerHighlight) { actions.onCycleTimer() }
        fpsRow = CameraViews.settingRow(
            ctx, "取景帧率", fpsBadgeFor(s), s.prefer60Fps,
            subtitle = fpsSubtitleFor(s)
        ) { actions.onToggleFps() }
        rememberRow = CameraViews.settingRow(
            ctx, "记忆上次设置", if (s.rememberLast) "开" else "关", s.rememberLast
        ) { actions.onToggleRememberLast() }
        val saveDefRow = CameraViews.settingRow(ctx, "保存当前为默认设置", "保存 ›", highlight = true) {
            actions.onSaveAsDefault()
        }
        val resetDefRow = CameraViews.settingRow(
            ctx, "恢复出厂默认", "重置 ›", warnTint = true,
            confirmTitle = "恢复出厂默认？",
            confirmMessage = "将重置全部拍摄参数与偏好（不会删除已导入的滤镜文件）。",
            confirmPositive = "确认重置"
        ) { actions.onResetFactoryDefaults() }

        secViewfinderHeader = CameraViews.sectionHeader(ctx, "取景与习惯")
        panel.addView(secViewfinderHeader)
        panel.addView(gridRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(levelRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(zebraRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(timerRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(fpsRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(rememberRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(saveDefRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(resetDefRow.row)

        // Group 4: 导入与校准
        val importLutRow = CameraViews.settingRow(ctx, "导入 .cube 滤镜", "选择 ›") { actions.onImportLut() }
        val importLutFolderRow = CameraViews.settingRow(
            ctx, "批量导入 Look Pack 文件夹", "选择 ›",
            subtitle = "选择包含多个 .cube 的目录（最多 64 个，含 1 层子目录）"
        ) { actions.onImportLutFolder() }
        manageLutRow = CameraViews.settingRow(
            ctx, "管理已导入滤镜", if (s.userLutCount > 0) "${s.userLutCount} 个 ›" else "暂无",
            s.userLutCount > 0,
            subtitle = "也可在取景器滤镜栏长按自定义滤镜删除"
        ) { actions.onManageUserLuts() }
        val importCalRow = CameraViews.settingRow(ctx, "导入镜头校色 (.json)", "选择 ›") { actions.onImportCalibration() }

        manageLutDivider = CameraViews.divider(ctx)
        secImportHeader = CameraViews.sectionHeader(ctx, "导入与校准")
        panel.addView(secImportHeader)
        panel.addView(importLutRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(importLutFolderRow.row); panel.addView(manageLutDivider)
        panel.addView(manageLutRow.row); panel.addView(CameraViews.divider(ctx))
        panel.addView(importCalRow.row)

        // Group 5: 实验室与诊断 (DEFAULT COLLAPSED; auto-scroll into view when expanded)
        labSection = CameraViews.collapsibleSection(ctx, "实验室与诊断", initiallyExpanded = false) { expanded ->
            if (expanded && ::scroll.isInitialized) {
                scroll.post { scroll.smoothScrollTo(0, labSection.header.top) }
            }
        }
        expHdrRow = CameraViews.settingRow(
            ctx, "实验性 HDR 取景窗", if (s.expHdrPreview) "开·重启" else "关", s.expHdrPreview,
            subtitle = "HyperOS 3 默认关闭以防黑屏；异常时下次启动自动回退"
        ) { actions.onToggleExpHdrPreview() }
        iszRow = CameraViews.settingRow(
            ctx, "传感器内变焦 (ISZ)", s.iszBadge, s.iszHighlight,
            warnTint = s.iszHighlight,
            subtitle = "实验性探测 EnableInsensorZoom；多数机型 Camera2 RAW 不裁切，默认关闭以保 2× 构图与影调一致"
        ) { actions.onToggleIsz() }
        remosaicRow = CameraViews.settingRow(
            ctx, "SuperRemosaic (QCFA)", s.remosaicBadge, s.remosaicHighlight,
            warnTint = s.remosaicHighlight,
            subtitle = "实验性探测 isSuperRemosaic（进程内探测，异常或闪退后下次启动自动回退）"
        ) { actions.onToggleRemosaic() }
        idealRawRow = CameraViews.settingRow(
            ctx, "Spectra IdealRAW", s.idealRawBadge, s.idealRawHighlight,
            warnTint = s.idealRawHighlight,
            subtitle = "进程内实验性探测 EnableIdealRAW（核验动态白/黑电平，异常或闪退后下次启动自动回退）"
        ) { actions.onToggleIdealRaw() }
        compactRaw10Row = CameraViews.settingRow(
            ctx, "无损 RAW10 打包", s.compactRaw10Badge, s.compactRaw10Highlight,
            subtitle = "有效码值 ≤10-bit 时按会话启用 RAW10 节省 37.5% 内存与拷贝；检出 >10-bit 高光自动锁回 RAW16"
        ) { actions.onToggleCompactRaw10() }
        val resetVlabRow = CameraViews.settingRow(
            ctx, "重置实验室探测", "重置 ›",
            subtitle = "清除 ISZ / SuperRemosaic / IdealRAW 失败缓存并重新探测"
        ) { actions.onResetVlabProbe() }
        val reprobeHwHdrRow = CameraViews.settingRow(ctx, "重新检测硬件 HDR", "检测 ›") {
            actions.onReprobeHwHdr()
        }
        probeMergedRow = CameraViews.settingRow(
            ctx, "硬件与像素流探测", s.maxResBadge, s.maxResHighlight,
            subtitle = "探测 50M/200M RAW 与厂商参数；仅保留最新 1 份 probe JSON"
        ) { actions.onExportProbeReport() }
        hudRow = CameraViews.settingRow(ctx, "性能 HUD", if (s.showHud) "开" else "关", s.showHud) {
            actions.onToggleHud()
        }
        profilerRow = CameraViews.settingRow(
            ctx, "性能与硬件 Profiler", HardwareProfiler.modeBadge(s.profilerMode),
            s.profilerMode != HardwareProfiler.MODE_OFF,
            subtitle = "关闭时零开销；采集毫秒瀑布、功耗/热区/GPU 与最近 50 张统计"
        ) { actions.onCycleProfilerMode() }
        val exportProfRow = CameraViews.settingRow(
            ctx, "导出 Profiler 报告", "导出 ›",
            subtitle = "覆盖更新 Documents/Rawstock/rawstock_profile_latest.json"
        ) { actions.onExportProfilerReport() }
        maintainDirRow = CameraViews.settingRow(
            ctx, "维护报告目录", s.profileDirBadge, s.profileDirWarn, warnTint = s.profileDirWarn,
            subtitle = "自动去重 (1)/(2) 副本与旧崩溃；旧签名残留可授权一键清零"
        ) { actions.onMaintainProfileDir() }
        val clearProfRow = CameraViews.settingRow(
            ctx, "清除 Profiler 与报告", "清除 ›", warnTint = true,
            subtitle = "清空追踪记录、诊断缓存与全部 profile/probe/autotune/crash 报告",
            confirmTitle = "清除 Profiler 与报告？",
            confirmMessage = "将清空内存追踪记录、诊断缓存及 Documents/Rawstock 中的全部 profile/probe/autotune/crash 报告。",
            confirmPositive = "确认清除"
        ) { actions.onClearProfilerData() }

        zslRow = CameraViews.settingRow(
            ctx, "系统 ZSL 零延迟快门", if (s.systemZslEnabled) "实验·开" else "关", s.systemZslEnabled,
            subtitle = "仅单拍 AE_ON 且镜头支持时启用（多帧/PAE/手动自动回退）"
        ) { actions.onToggleSystemZsl() }
        adpfRow = CameraViews.settingRow(
            ctx, "ADPF 帧率提示", if (s.adpfEnabled) "开" else "关·省电实验", s.adpfEnabled,
            subtitle = "关闭可 A/B 实测 SM8850 perfhal/walt CPU 锁底功耗"
        ) { actions.onToggleAdpf() }
        labSection.body.apply {
            addView(f16Row.row); addView(CameraViews.divider(ctx))
            addView(compactRaw10Row.row); addView(CameraViews.divider(ctx))
            addView(expHdrRow.row); addView(CameraViews.divider(ctx))
            addView(iszRow.row); addView(CameraViews.divider(ctx))
            addView(remosaicRow.row); addView(CameraViews.divider(ctx))
            addView(idealRawRow.row); addView(CameraViews.divider(ctx))
            addView(zslRow.row); addView(CameraViews.divider(ctx))
            addView(adpfRow.row); addView(CameraViews.divider(ctx))
            addView(resetVlabRow.row); addView(CameraViews.divider(ctx))
            addView(reprobeHwHdrRow.row); addView(CameraViews.divider(ctx))
            addView(probeMergedRow.row); addView(CameraViews.divider(ctx))
            addView(hudRow.row); addView(CameraViews.divider(ctx))
            addView(profilerRow.row); addView(CameraViews.divider(ctx))
            addView(exportProfRow.row); addView(CameraViews.divider(ctx))
            addView(maintainDirRow.row); addView(CameraViews.divider(ctx))
            addView(clearProfRow.row)
        }
        panel.addView(labSection.header)
        panel.addView(labSection.body)

        scroll = ScrollView(ctx).apply {
            isVerticalScrollBarEnabled = true
            isScrollbarFadingEnabled = false
            scrollBarStyle = View.SCROLLBARS_INSIDE_OVERLAY
            isVerticalFadingEdgeEnabled = true
            setFadingEdgeLength(CameraTheme.dp(ctx, 20))
            overScrollMode = View.OVER_SCROLL_ALWAYS
            addView(panel, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT
            ))
        }
        card.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f
        ))

        val dm = ctx.resources.displayMetrics
        val sheetWidth = minOf(CameraTheme.dp(ctx, 420), dm.widthPixels)
        val sheetHeight = (dm.heightPixels * 0.80f).toInt().coerceAtLeast(CameraTheme.dp(ctx, 360))
        backdrop.addView(card, FrameLayout.LayoutParams(
            sheetWidth, sheetHeight, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ))
        sync(force = true)
        return backdrop
    }

    fun sync(force: Boolean = false) {
        if (!::ultraHdrRow.isInitialized) return
        if (!force && !sheetOpenState) return
        val s = stateProvider()
        if (::pipelineSummaryView.isInitialized) {
            pipelineSummaryView.text = buildPipelineSummary(s)
        }
        val hdrActive = (s.enableUltraHdr || s.ultraModeActive) && !s.heicOverridesHdr
        ultraHdrRow.updateBadge(
            ctx,
            when {
                s.ultraModeActive -> "极致·强开"
                s.heicOverridesHdr -> "HEIC暂不支持"
                s.enableUltraHdr -> "已开启"
                else -> "已关闭"
            },
            hdrActive
        )
        ultraHdrRow.setSoftLinked(s.heicOverridesHdr || s.ultraModeActive)
        outputFmtRow.updateBadge(
            ctx,
            if (s.useHeic10Bit) s.heicBadgeLabel else "JPG",
            s.useHeic10Bit && s.heicOverridesHdr
        )
        outputFmtRow.subtitleView?.text = s.heicSubtitle
        f16Row.updateBadge(ctx, f16BadgeFor(s), f16HighlightFor(s))
        f16Row.subtitleView?.text = f16SubtitleFor(s)
        if (::zslRow.isInitialized) zslRow.updateBadge(ctx, if (s.systemZslEnabled) "实验·开" else "关", s.systemZslEnabled)
        if (::adpfRow.isInitialized) adpfRow.updateBadge(ctx, if (s.adpfEnabled) "开" else "关·省电实验", s.adpfEnabled)
        if (::subjectFocusRow.isInitialized) {
            subjectFocusRow.updateBadge(ctx, s.subjectFocusMode.label, s.subjectFocusMode != SubjectFocusMode.OFF)
            subjectFocusRow.subtitleView?.text = s.subjectFocusMode.desc
        }
        val gainLockedByMono = hdrActive && s.monoHighAcutance && s.activeLutStrictlyAchromatic
        val gainLockedBySr2x = hdrActive && s.sr2xForcesLumaGainMap
        hdrGainRow.updateBadge(
            ctx,
            when {
                gainLockedByMono -> "黑白·亮度"
                s.ultraModeActive -> "极致·RGB"
                gainLockedBySr2x -> "SR2x·亮度"
                s.hdrRgbGainMap -> "RGB 彩色"
                else -> "亮度兼容"
            },
            hdrActive && !gainLockedByMono && (s.ultraModeActive || (!gainLockedBySr2x && s.hdrRgbGainMap))
        )
        hdrGainRow.setSoftLinked(!(hdrActive && !gainLockedByMono && !gainLockedBySr2x && !s.ultraModeActive))
        hdrHeadRow.updateBadge(
            ctx,
            if (s.ultraModeActive) "极致 +3.5EV" else s.hdrHeadroomBadge,
            hdrActive && (s.ultraModeActive || s.hdrHeadroomHighlight)
        )
        hdrHeadRow.setSoftLinked(!(hdrActive && !s.ultraModeActive))
        hdrBurstRow.updateBadge(ctx, s.hdrBurstBadge, s.hdrBurstHighlight)
        expHdrRow.updateBadge(ctx, if (s.expHdrPreview) "开·重启" else "关", s.expHdrPreview)
        drtRow.updateBadge(ctx, s.drtLabel, !s.drtIsStandard)
        drtRow.setTag(s.drtTagText, s.drtTagWysiwyg)
        awbRow.updateBadge(ctx, s.awbLabel, !s.awbIsHalRaw)
        awbRow.setTag(awbTagText(s), s.awbMode == "HalRaw" || s.manualWbActive)
        if (::ccmRow.isInitialized) {
            ccmRow.updateBadge(ctx, if (s.preferHalCcm) "取景对齐" else "DNG 标定", s.preferHalCcm)
            ccmRow.setTag(ccmTagText(s), s.preferHalCcm && s.awbMode == "HalRaw" && !s.manualWbActive)
        }
        val monoActive = s.monoHighAcutance && s.activeLutStrictlyAchromatic
        denoiseRow.updateBadge(
            ctx,
            if (monoActive) "黑白·${s.monoDenoiseBadge}" else s.denoiseBadge,
            if (monoActive) s.monoDenoiseLevel != 0 else s.denoiseHighlight
        )
        denoiseRow.subtitleView?.text = denoiseSubtitleFor(s)
        denoiseRow.setSoftLinked(false)
        hwHdrRow.updateBadge(ctx, s.hwHdrBadge, s.hwHdrHighlight)
        paeRow.updateBadge(ctx, s.paeBadge, s.paeHighlight)
        meteringRow.updateBadge(
            ctx,
            "${s.meteringMode.glyph} ${s.meteringMode.displayLabel}",
            s.meteringMode != MeteringMode.EVALUATIVE
        )
        meteringRow.subtitleView?.text = s.meteringMode.desc
        val isSpot = s.meteringMode == MeteringMode.SPOT
        spotLinkRow.updateBadge(
            ctx,
            if (!isSpot) "点测时生效" else if (s.spotLinkAf) "已开启" else "锁定中央",
            isSpot && s.spotLinkAf
        )
        spotLinkRow.setSoftLinked(!isSpot)
        ettrRow.updateBadge(ctx, if (s.autoEttrEnabled) "已开启" else "已关闭", s.autoEttrEnabled)
        if (::antiBandingRow.isInitialized) {
            antiBandingRow.updateBadge(ctx, antiBandingBadgeFor(s), s.antiBandingPref != AntiBandingPref.AUTO)
        }
        if (::afPriorityRow.isInitialized) {
            afPriorityRow.updateBadge(ctx, if (s.afFocusPriority) "对焦优先" else "快门优先", s.afFocusPriority)
        }
        iszRow.updateBadge(ctx, s.iszBadge, s.iszHighlight, warnTint = s.iszHighlight)
        val rmWarn = s.remosaicHighlight || s.remosaicBadge.contains("建议关")
        remosaicRow.updateBadge(ctx, s.remosaicBadge, s.remosaicHighlight, warnTint = rmWarn)
        remosaicRow.subtitleView?.text = if (s.remosaicBadge.contains("建议关")) {
            "12MP 合并流未确认激活，建议关闭以防待机锁底功耗"
        } else {
            "实验性探测 isSuperRemosaic（进程内探测，异常或闪退后下次启动自动回退）"
        }
        if (::idealRawRow.isInitialized) {
            idealRawRow.updateBadge(ctx, s.idealRawBadge, s.idealRawHighlight, warnTint = s.idealRawHighlight)
        }
        if (::compactRaw10Row.isInitialized) {
            compactRaw10Row.updateBadge(ctx, s.compactRaw10Badge, s.compactRaw10Highlight)
        }
        if (::labSection.isInitialized) {
            val activeLabCount = listOf(
                s.f16Policy == F16PolicyMode.FORCE_F16 && s.gpuSupportsF16 != false,
                s.compactRaw10Highlight,
                s.expHdrPreview,
                s.iszHighlight,
                s.remosaicHighlight,
                s.idealRawHighlight,
                s.systemZslEnabled,
                !s.adpfEnabled,
                s.profilerMode != HardwareProfiler.MODE_OFF
            ).count { it }
            if (activeLabCount > 0) {
                labSection.titleView.text = "实验室与诊断 · ${activeLabCount}项实验开启"
                labSection.titleView.setTextColor(CameraTheme.WARN)
            } else {
                labSection.titleView.text = "实验室与诊断"
                labSection.titleView.setTextColor(CameraTheme.ACCENT_HEADER)
            }
        }
        contrastRow.updateBadge(ctx, s.localContrastBadge, s.localContrastLevel > 0)
        contrastRow.setTag(if (s.localContrastLevel == 0) "所见即所得" else "仅成片生效", s.localContrastLevel == 0)
        if (::monoAcutanceRow.isInitialized) {
            monoAcutanceRow.updateBadge(ctx, monoBadgeFor(s), monoHighlightFor(s))
            monoAcutanceRow.setTag(monoTagFor(s), !(s.monoHighAcutance && s.activeLutStrictlyAchromatic))
            monoAcutanceRow.subtitleView?.text = monoSubtitleFor(s)
        }
        if (::filmFxRow.isInitialized) {
            val (fxBadge, fxHi) = filmFxBadgeFor(s)
            filmFxRow.updateBadge(ctx, fxBadge, fxHi)
        }
        gridRow.updateBadge(ctx, if (s.gridOn) "开" else "关", s.gridOn)
        levelRow.updateBadge(ctx, if (s.levelOn) "开" else "关", s.levelOn)
        zebraRow.updateBadge(ctx, if (s.zebraOn) "开" else "关", s.zebraOn)
        timerRow.updateBadge(ctx, s.timerBadge, s.timerHighlight)
        fpsRow.updateBadge(ctx, fpsBadgeFor(s), s.prefer60Fps)
        fpsRow.subtitleView?.text = fpsSubtitleFor(s)
        rememberRow.updateBadge(ctx, if (s.rememberLast) "开" else "关", s.rememberLast)
        val hasUserLuts = s.userLutCount > 0
        manageLutRow.row.visibility = if (hasUserLuts) View.VISIBLE else View.GONE
        if (::manageLutDivider.isInitialized) manageLutDivider.visibility = if (hasUserLuts) View.VISIBLE else View.GONE
        if (hasUserLuts) {
            manageLutRow.updateBadge(ctx, "${s.userLutCount} 个 ›", true)
            manageLutRow.setEnabledState(true)
        }
        hudRow.updateBadge(ctx, if (s.showHud) "开" else "关", s.showHud)
        profilerRow.updateBadge(ctx, HardwareProfiler.modeBadge(s.profilerMode), s.profilerMode != HardwareProfiler.MODE_OFF)
        if (::maintainDirRow.isInitialized) {
            maintainDirRow.updateBadge(ctx, s.profileDirBadge, s.profileDirWarn, warnTint = s.profileDirWarn)
        }
        probeMergedRow.updateBadge(ctx, s.maxResBadge, s.maxResHighlight)
    }

    private fun scrollToSection(target: View) {
        if (!::scroll.isInitialized) return
        scroll.post { scroll.smoothScrollTo(0, target.top.coerceAtLeast(0)) }
    }

    private fun wrapChildRow(child: View): LinearLayout {
        val dp = { v: Int -> CameraTheme.dp(ctx, v) }
        return LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), 0, 0, 0)
            val rail = View(ctx).apply {
                background = CameraTheme.roundedBg(ctx, CameraTheme.RIM_STRONG, 1f)
            }
            addView(rail, LinearLayout.LayoutParams(dp(2), dp(26)).apply {
                rightMargin = dp(8)
            })
            addView(child, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
    }

    private fun dpPad(v: Int): Int = CameraTheme.dp(ctx, v)

    private fun buildPipelineSummary(s: SettingsUiState): String {
        val monoProActive = s.monoHighAcutance && s.activeLutStrictlyAchromatic
        val fmt = when {
            s.useHeic10Bit && s.heicOverridesHdr -> s.heicBadgeLabel
            s.ultraModeActive -> if (monoProActive) "4:4:4 亮度 HDR" else "4:4:4 RGB HDR"
            s.enableUltraHdr -> if (monoProActive) "JPG·亮度 HDR" else "JPG·HDR"
            else -> "JPG"
        }
        val rawPrefix = if (s.saveRawDng) "RAW+" else ""
        val monoTag = if (monoProActive) "·黑白高解析(${s.monoDenoiseBadge})" else ""
        val fxTag = if (s.enableFilmFx && s.activeLutHasFilmFx && !monoProActive) "·胶片质感" else ""
        val precisionTag = f16BadgeFor(s)
        return "当前：${s.activeModeLabel} · $rawPrefix$fmt · ${s.activeLutDisplay}$monoTag$fxTag · ${s.meteringMode.shortLabel} · $precisionTag"
    }

    private fun filmFxBadgeFor(s: SettingsUiState): Pair<String, Boolean> {
        val monoProActive = s.monoHighAcutance && s.activeLutStrictlyAchromatic
        return when {
            !s.enableFilmFx -> "关" to false
            monoProActive -> "黑白跳过" to false
            s.activeLutHasFilmFx -> "已开启·生效" to true
            else -> "开(当前无参数)" to false
        }
    }

    private fun isTintedMonoName(name: String): Boolean {
        val lo = name.lowercase()
        return lo.contains("sepia") || lo.contains("selenium") || lo.contains("mono")
            || lo.contains("b&w") || Regex("\\bbw\\b").containsMatchIn(lo) || lo.contains("silver") || lo.contains("ortho")
            || lo.contains("noir") || lo.contains("黑白") || lo.contains("银盐")
    }

    private fun monoBadgeFor(s: SettingsUiState): String = when {
        !s.monoHighAcutance -> "关闭"
        s.activeLutStrictlyAchromatic -> "高解析生效"
        isTintedMonoName(s.activeLutName) -> "未生效·保留色调"
        else -> "等待黑白滤镜"
    }

    private fun monoHighlightFor(s: SettingsUiState): Boolean =
        s.monoHighAcutance && s.activeLutStrictlyAchromatic

    private fun monoTagFor(s: SettingsUiState): String = when {
        !s.monoHighAcutance -> "所见即所得"
        s.activeLutStrictlyAchromatic -> "仅成片生效"
        isTintedMonoName(s.activeLutName) -> "保留原色调"
        else -> "彩色原管线"
    }

    private fun denoiseSubtitleFor(s: SettingsUiState): String = when {
        s.monoHighAcutance && s.activeLutStrictlyAchromatic ->
            "黑白颗粒降噪（默认关闭，可手动覆盖）；传感器行条纹在检测到时独立自动抑制；切回彩色后自动恢复「${s.denoiseBadge}」"
        else -> "控制彩色色度与亮度降噪（单拍传感器行条纹自动抑制独立运行）；黑白高解析使用独立颗粒降噪（默认关闭）"
    }

    private fun monoSubtitleFor(s: SettingsUiState): String = when {
        !s.monoHighAcutance -> "仅在纯黑白滤镜下增强细节与微反差，默认关闭黑白颗粒降噪且支持手动覆盖（彩色不受影响）"
        s.activeLutStrictlyAchromatic -> "已对当前纯黑白滤镜启用高解析管线与单通道增益图（颗粒降噪：${s.monoDenoiseBadge}，行条纹检测时自动抑制）"
        isTintedMonoName(s.activeLutName) -> "当前滤镜含调色色偏，自动保留原管线与原色调"
        else -> "已开启，彩色滤镜保持原管线；切换纯黑白滤镜后自动生效（颗粒降噪默认关闭，可手动覆盖）"
    }

    private fun f16BadgeFor(s: SettingsUiState): String = when {
        s.gpuSupportsF16 == false -> "门控 FP32"
        s.f16Policy == F16PolicyMode.AUTO -> when (s.f16SelfTestVerified) {
            true -> "自动·FP16"
            false -> "自动·FP32"
            null -> "自动·自检"
        }
        else -> s.f16Policy.badge
    }

    private fun f16HighlightFor(s: SettingsUiState): Boolean =
        s.gpuSupportsF16 != false && (
            s.f16Policy == F16PolicyMode.FORCE_F16 ||
                (s.f16Policy == F16PolicyMode.AUTO && s.f16SelfTestVerified == true)
            )

    private fun f16SubtitleFor(s: SettingsUiState): String = when {
        s.gpuSupportsF16 == false -> "驱动未开放 SHADER_F16（运行锁定 FP32）"
        s.f16Policy == F16PolicyMode.AUTO -> "默认：按驱动指纹自检 ≤1 LSB 后全模式启用混合 FP16（累加器/DNG/陡峭黑白 LUT 保持 FP32）"
        s.f16Policy == F16PolicyMode.FORCE_F16 -> "强制开启混合 FP16（累加器与 DNG 保持 FP32，异常自动回退）"
        else -> "全部模式强制锁定 FP32 精度"
    }

    private fun antiBandingBadgeFor(s: SettingsUiState): String = when (s.antiBandingPref) {
        AntiBandingPref.AUTO -> if (s.detectedFlickerHz > 0) "自动·${s.detectedFlickerHz}Hz" else "自动检测"
        AntiBandingPref.HZ_50 -> "50Hz"
        AntiBandingPref.HZ_60 -> "60Hz"
    }

    private fun ccmTagText(s: SettingsUiState): String = when {
        !s.preferHalCcm -> "标准色卡"
        s.awbMode == "HalRaw" && !s.manualWbActive -> "所见即所得"
        else -> "矩阵对齐"
    }

    private fun awbTagText(s: SettingsUiState): String = when {
        s.manualWbActive -> "手动K"
        s.awbMode == "HalRaw" -> "所见即所得"
        s.awbMode == "MixedLocal" -> "预览·局部精修"
        else -> "实时近似预览"
    }

    private fun fpsBadgeFor(s: SettingsUiState): String = when {
        !s.prefer60Fps -> if (s.fpsThrottleReason.isNotEmpty()) "${s.effectiveFps}fps(${s.fpsThrottleReason})" else "低延迟 30fps"
        s.effectiveFps >= 60 -> "智能 60fps"
        s.fpsThrottleReason.isNotEmpty() -> "智能·${s.effectiveFps}(${s.fpsThrottleReason})"
        else -> "智能 60fps"
    }

    private fun fpsSubtitleFor(s: SettingsUiState): String = if (s.prefer60Fps) {
        "强光(≤1/120s 稳1.5s)且未偏热时升 60fps；≥1/60s 或热余量≥0.65 回退 30fps"
    } else {
        "默认推荐：避开深队列、低延迟且省电稳帧"
    }

    fun setOpen(open: Boolean) {
        if (!::backdrop.isInitialized) return
        sheetOpenState = open
        backdrop.animate().cancel()
        card.animate().cancel()
        val slideDist = (card.height.takeIf { it > 0 } ?: (ctx.resources.displayMetrics.heightPixels * 0.65f).toInt()).toFloat()
        if (open) {
            sync(force = true)
            backdrop.visibility = View.VISIBLE
            if (backdrop.alpha < 0.05f) {
                card.translationY = slideDist
            }
            backdrop.animate().alpha(1f).setDuration(180L).setInterpolator(sheetInterp).start()
            card.animate().translationY(0f).setDuration(180L).setInterpolator(sheetInterp).start()
        } else {
            backdrop.animate().alpha(0f).setDuration(160L).setInterpolator(sheetInterp).start()
            card.animate().translationY(slideDist).setDuration(160L).setInterpolator(sheetInterp)
                .withEndAction {
                    if (!sheetOpenState) {
                        backdrop.visibility = View.GONE
                        card.translationY = 0f
                    }
                }.start()
        }
    }

    fun updateWidth() {
        if (!::card.isInitialized) return
        val dm = ctx.resources.displayMetrics
        val sheetWidth = minOf(CameraTheme.dp(ctx, 420), dm.widthPixels)
        val maxH = (dm.heightPixels - topInsetPx - CameraTheme.dp(ctx, 56)).coerceAtLeast(CameraTheme.dp(ctx, 320))
        val sheetHeight = minOf((dm.heightPixels * 0.80f).toInt(), maxH)
        (card.layoutParams as FrameLayout.LayoutParams).apply {
            width = sheetWidth
            height = sheetHeight
        }
        card.requestLayout()
    }

    fun applyInsets(topInset: Int, botInset: Int) {
        if (!::card.isInitialized) return
        topInsetPx = topInset
        botInsetPx = botInset
        updateWidth()
        if (::scroll.isInitialized) {
            scroll.setPadding(0, 0, 0, botInset)
            scroll.clipToPadding = false
        }
    }

    fun showManageUserLutsDialog(userLuts: List<LutItem>, onConfirmDelete: (LutItem) -> Unit) {
        if (userLuts.isEmpty()) return
        val labels = userLuts.map { it.label }.toTypedArray()
        CameraViews.darkDialog(ctx)
            .setTitle("删除已导入滤镜")
            .setItems(labels) { _, which ->
                val target = userLuts[which]
                CameraViews.darkDialog(ctx)
                    .setTitle("删除「${target.label}」？")
                    .setMessage("将从本地存储移除该 .cube 文件。")
                    .setPositiveButton("删除") { _, _ -> onConfirmDelete(target) }
                    .setNegativeButton("取消", null)
                    .show()
            }
            .setNegativeButton("关闭", null)
            .show()
    }
}
