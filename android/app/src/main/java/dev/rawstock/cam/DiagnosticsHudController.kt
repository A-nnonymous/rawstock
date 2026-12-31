package dev.rawstock.cam

import android.content.Context
import android.graphics.Color
import android.os.Handler
import android.os.SystemClock
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import org.json.JSONObject
import java.util.Locale

internal enum class IdleLifecyclePhase {
    ACTIVE,
    FAST_TRIM,
    DEEP_TRIM,
    PRE_QUIET_SOAK,
    BASELINE_SAMPLE,
    DEEP_IDLE
}

/**
 * Owns HUD rendering, Profiler floating overlay refresh, waterfall visualization, and the unified
 * v2.0.0 `IdleLifecycleStateMachine` (`ACTIVE -> FAST_TRIM +3.5s -> DEEP_TRIM +7.5s ->
 * PRE_QUIET_SOAK +10s -> BASELINE_SAMPLE +12..13s -> DEEP_IDLE 0.5Hz`).
 *
 * Key invariant: memory trims (`FAST_TRIM` / `DEEP_TRIM`) NEVER reset `lastActivityMs`, so the
 * clean 12 s PROF-01 idle baseline lands deterministically without timer-retrigger oscillation.
 */
internal class DiagnosticsHudController(
    private val context: Context,
    private val uiHandler: Handler,
    private val runIo: (() -> Unit) -> Unit,
    private val isAlive: () -> Boolean,
    private val isResumed: () -> Boolean,
    private val isSettingsOpen: () -> Boolean,
    private val isCaptureBusy: () -> Boolean,
    private val profilerProvider: () -> HardwareProfiler,
    private val camProvider: () -> Camera2Controller,
    private val glPreviewProvider: () -> GlZeroCopyPreview,
    private val prefsProvider: () -> CameraPrefState,
    private val activeLensProvider: () -> LensInfo?,
    private val lastFpsProvider: () -> Float,
    private val isManualExpActive: () -> Boolean,
    private val awbLabelProvider: (String) -> String,
    private val hudTextProvider: () -> TextView,
    private val overlayContainerProvider: () -> LinearLayout,
    private val overlayTextProvider: () -> TextView,
    private val waterfallBarProvider: () -> LinearLayout,
    private val isMonoProActiveProvider: () -> Boolean = { false },
    private val monoDenoiseHudTagProvider: () -> String = { "DN关" },
    private val onFastTrim: () -> Unit = {},
    private val onDeepTrim: () -> Unit = {}
) {
    private companion object {
        const val FAST_TRIM_MS = 3_000L
        const val DEEP_TRIM_MS = 5_000L
        const val PRE_QUIET_SOAK_MS = 6_000L
        const val IDLE_QUIET_DELAY_MS = 7_000L
        const val IDLE_WINDOW_MS = 1_000L
        const val OVERLAY_ACTIVE_MS = 1_000L
        const val OVERLAY_DEEP_IDLE_MS = 2_000L
    }

    /**
     * Single-source-of-truth idle progression measured strictly from `lastActivityMs`.
     */
    internal class IdleLifecycleStateMachine {
        var phase: IdleLifecyclePhase = IdleLifecyclePhase.ACTIVE
            private set
        var lastActivityMs: Long = SystemClock.elapsedRealtime()
            private set
        var fastTrimRan: Boolean = false
            private set
        var deepTrimRan: Boolean = false
            private set

        fun onActivity(nowMs: Long = SystemClock.elapsedRealtime()) {
            lastActivityMs = nowMs
            phase = IdleLifecyclePhase.ACTIVE
            fastTrimRan = false
            deepTrimRan = false
        }

        fun advanceTo(next: IdleLifecyclePhase) {
            phase = next
            if (next == IdleLifecyclePhase.FAST_TRIM) fastTrimRan = true
            if (next == IdleLifecyclePhase.DEEP_TRIM) deepTrimRan = true
        }

        fun elapsedSinceActivityMs(nowMs: Long = SystemClock.elapsedRealtime()): Long =
            (nowMs - lastActivityMs).coerceAtLeast(0L)
    }

    val idleLifecycle = IdleLifecycleStateMachine()
    var lastPaeHudText: String = ""
    var lastTimingText: String = "就绪"
    private var lastRenderedHud: String = ""
    private var idleBaselineArmedKey: String = ""
    private var activeIdleWindowGen: Int = -1
    @Volatile private var hudPausedForIdleWindow: Boolean = false

    private val profilerRefreshRunnable = object : Runnable {
        override fun run() {
            if (!isAlive() || !isResumed() || prefsProvider().profilerMode != HardwareProfiler.MODE_OVERLAY) return
            if (!isSettingsOpen() && !hudPausedForIdleWindow) {
                refreshProfilerOverlayAsync()
            }
            val nextInterval = if (idleLifecycle.phase == IdleLifecyclePhase.DEEP_IDLE) {
                OVERLAY_DEEP_IDLE_MS
            } else {
                OVERLAY_ACTIVE_MS
            }
            uiHandler.postDelayed(this, nextInterval)
        }
    }

    private val fastTrimRunnable = Runnable {
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy()) return@Runnable
        if (!idleLifecycle.fastTrimRan) {
            idleLifecycle.advanceTo(IdleLifecyclePhase.FAST_TRIM)
            onFastTrim()
        }
    }

    private val deepTrimRunnable = Runnable {
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy()) return@Runnable
        if (!idleLifecycle.deepTrimRan) {
            idleLifecycle.advanceTo(IdleLifecyclePhase.DEEP_TRIM)
            // Deep trim NEVER resets idleLifecycle.lastActivityMs!
            onDeepTrim()
        }
    }

    private val preQuietSoakRunnable = Runnable {
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy()) return@Runnable
        if (prefsProvider().profilerMode == HardwareProfiler.MODE_OFF) return@Runnable
        val curKey = buildIdleKey(activeLensProvider(), camProvider(), prefsProvider())
        if (idleBaselineArmedKey == curKey) return@Runnable
        idleLifecycle.advanceTo(IdleLifecyclePhase.PRE_QUIET_SOAK)
        hudPausedForIdleWindow = true
        uiHandler.removeCallbacks(profilerRefreshRunnable)
    }

    private val deepIdleRunnable = Runnable {
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy()) return@Runnable
        if (idleLifecycle.phase != IdleLifecyclePhase.BASELINE_SAMPLE) {
            idleLifecycle.advanceTo(IdleLifecyclePhase.DEEP_IDLE)
        }
    }

    private val idleFinishRunnable = Runnable {
        val winGen = activeIdleWindowGen
        if (winGen < 0 || !isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy() ||
            prefsProvider().profilerMode == HardwareProfiler.MODE_OFF || activeLensProvider() == null
        ) {
            activeIdleWindowGen = -1
            resumeOverlayAfterIdleWindow()
            return@Runnable
        }
        val cam = camProvider()
        val lens = activeLensProvider()
        val p = prefsProvider()
        val (pb, pc) = cam.getRawPoolStats()
        val sz = lens?.previewSize?.let { "${it.width}x${it.height}" } ?: "-"
        val meta = "lens=${lens?.label ?: "-"} prev=$sz fps=${String.format(Locale.US, "%.1f", lastFpsProvider())} fpsRange=${cam.getActiveFpsRangeStr()} prefer60=${p.prefer60Fps} expThr=${cam.isExposureFpsThrottled()} thermThr=${cam.isThermalFpsThrottled()} hdr=${cam.getHwHdrLabel()} rm=${cam.getRemosaicStatusLabel(lens)} mode=${p.captureMode}"
        val key = buildIdleKey(lens, cam, p)
        profilerProvider().finishIdleBaselineAsync(
            rawPoolBytes = pb,
            rawPoolCount = pc,
            previewMeta = meta,
            p010PoolBytes = cam.getP010PoolBytes(),
            rawPoolNativeCount = cam.getRawPoolNativeCount(),
            expectedWindowGen = winGen,
            onComplete = { committed ->
                uiHandler.post {
                    // Ignore stale completions if this window was cancelled/superseded while async finish ran!
                    if (activeIdleWindowGen != winGen) return@post
                    activeIdleWindowGen = -1
                    val curP = prefsProvider()
                    val curKey = buildIdleKey(activeLensProvider(), camProvider(), curP)
                    if (committed && isAlive() && isResumed() && !isSettingsOpen() && key == curKey) {
                        idleBaselineArmedKey = key
                        idleLifecycle.advanceTo(IdleLifecyclePhase.DEEP_IDLE)
                        resumeOverlayAfterIdleWindow()
                    } else {
                        resumeOverlayAfterIdleWindow()
                        if (!committed && isAlive() && isResumed() && !isSettingsOpen() && !isCaptureBusy() &&
                            curP.profilerMode != HardwareProfiler.MODE_OFF
                        ) {
                            scheduleIdleBaseline(resetKey = false)
                        }
                    }
                }
            }
        )
    }

    private val idleSeedRunnable = Runnable {
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy() ||
            prefsProvider().profilerMode == HardwareProfiler.MODE_OFF
        ) {
            resumeOverlayAfterIdleWindow()
            return@Runnable
        }
        // PROF-01: Pause HUD overlay polling/render updates for the actual 1s measurement window!
        idleLifecycle.advanceTo(IdleLifecyclePhase.BASELINE_SAMPLE)
        hudPausedForIdleWindow = true
        uiHandler.removeCallbacks(profilerRefreshRunnable)
        uiHandler.removeCallbacks(idleFinishRunnable)
        val gen = profilerProvider().seedIdleBaselineAsync { seededGen, seeded ->
            // Chain finish strictly AFTER seed ticks/timestamp are captured on diskExec so cold
            // worker respawn latency can never compress the 1s idle delta below 750 ms; always
            // resume overlay if seeding failed or activity/settings/capture interrupted the window!
            uiHandler.post {
                if (activeIdleWindowGen != seededGen) return@post
                if (seeded && isAlive() && isResumed() && !isSettingsOpen() && !isCaptureBusy() &&
                    prefsProvider().profilerMode != HardwareProfiler.MODE_OFF
                ) {
                    uiHandler.removeCallbacks(idleFinishRunnable)
                    uiHandler.postDelayed(idleFinishRunnable, IDLE_WINDOW_MS)
                } else {
                    activeIdleWindowGen = -1
                    resumeOverlayAfterIdleWindow()
                }
            }
        }
        if (gen < 0) {
            resumeOverlayAfterIdleWindow()
            return@Runnable
        }
        activeIdleWindowGen = gen
    }

    private fun buildIdleKey(lens: LensInfo?, cam: Camera2Controller, p: CameraPrefState): String {
        val sz = lens?.previewSize?.let { "${it.width}x${it.height}" } ?: "-"
        return "lens=${lens?.label ?: "-"} prev=$sz hdr=${cam.getHwHdrLabel()} rm=${cam.getRemosaicStatusLabel(lens)} mode=${p.captureMode}"
    }

    private fun resumeOverlayAfterIdleWindow() {
        val wasPaused = hudPausedForIdleWindow
        hudPausedForIdleWindow = false
        if (wasPaused && isAlive() && isResumed() && !isSettingsOpen() &&
            prefsProvider().profilerMode == HardwareProfiler.MODE_OVERLAY
        ) {
            uiHandler.removeCallbacks(profilerRefreshRunnable)
            val delay = if (idleLifecycle.phase == IdleLifecyclePhase.DEEP_IDLE) OVERLAY_DEEP_IDLE_MS else 0L
            if (delay > 0L) uiHandler.postDelayed(profilerRefreshRunnable, delay)
            else uiHandler.post(profilerRefreshRunnable)
        }
    }

    /**
     * Cancels any active/pending idle stages, resets `lastActivityMs`, and schedules the unified
     * `FAST_TRIM (+3.5s) -> DEEP_TRIM (+7.5s) -> PRE_QUIET_SOAK (+10s) -> BASELINE_SAMPLE (+12..13s) -> DEEP_IDLE`.
     */
    fun scheduleIdleBaseline(resetKey: Boolean = false) {
        uiHandler.removeCallbacks(fastTrimRunnable)
        uiHandler.removeCallbacks(deepTrimRunnable)
        uiHandler.removeCallbacks(preQuietSoakRunnable)
        uiHandler.removeCallbacks(deepIdleRunnable)
        uiHandler.removeCallbacks(idleSeedRunnable)
        uiHandler.removeCallbacks(idleFinishRunnable)
        idleLifecycle.onActivity()
        if (activeIdleWindowGen >= 0 || hudPausedForIdleWindow) {
            activeIdleWindowGen = -1
            try { profilerProvider().invalidateIdleWindow() } catch (_: Throwable) {}
            resumeOverlayAfterIdleWindow()
        }
        if (resetKey) idleBaselineArmedKey = ""
        if (!isAlive() || !isResumed() || isSettingsOpen() || isCaptureBusy()) return
        uiHandler.postDelayed(fastTrimRunnable, FAST_TRIM_MS)
        uiHandler.postDelayed(deepTrimRunnable, DEEP_TRIM_MS)
        val p = prefsProvider()
        if (p.profilerMode == HardwareProfiler.MODE_OFF) return
        val curKey = buildIdleKey(activeLensProvider(), camProvider(), p)
        if (!resetKey && idleBaselineArmedKey == curKey) {
            // Baseline already captured for this session config; still enter DEEP_IDLE (0.5 Hz overlay) after 13s!
            uiHandler.postDelayed(deepIdleRunnable, IDLE_QUIET_DELAY_MS + IDLE_WINDOW_MS)
            return
        }
        uiHandler.postDelayed(preQuietSoakRunnable, PRE_QUIET_SOAK_MS)
        uiHandler.postDelayed(idleSeedRunnable, IDLE_QUIET_DELAY_MS)
    }

    fun cancelIdleBaseline(resumeOverlay: Boolean = false) {
        uiHandler.removeCallbacks(fastTrimRunnable)
        uiHandler.removeCallbacks(deepTrimRunnable)
        uiHandler.removeCallbacks(preQuietSoakRunnable)
        uiHandler.removeCallbacks(deepIdleRunnable)
        uiHandler.removeCallbacks(idleSeedRunnable)
        uiHandler.removeCallbacks(idleFinishRunnable)
        idleLifecycle.onActivity()
        activeIdleWindowGen = -1
        try { profilerProvider().invalidateIdleWindow() } catch (_: Throwable) {}
        if (resumeOverlay) {
            resumeOverlayAfterIdleWindow()
        } else {
            hudPausedForIdleWindow = false
        }
    }

    fun startOverlayLoopIfNeeded() {
        uiHandler.removeCallbacks(profilerRefreshRunnable)
        if (isAlive() && isResumed() && !isSettingsOpen() &&
            prefsProvider().profilerMode == HardwareProfiler.MODE_OVERLAY && !hudPausedForIdleWindow
        ) {
            uiHandler.post(profilerRefreshRunnable)
        }
    }

    fun stopOverlayLoop() {
        uiHandler.removeCallbacks(profilerRefreshRunnable)
    }

    fun syncOverlayVisibility() {
        val show = !isSettingsOpen() && prefsProvider().profilerMode == HardwareProfiler.MODE_OVERLAY
        val box = overlayContainerProvider()
        box.visibility = if (show) View.VISIBLE else View.GONE
        if (show) {
            profilerProvider().lastShotSummary?.let { renderProfilerWaterfall(it) }
            startOverlayLoopIfNeeded()
        } else {
            stopOverlayLoop()
        }
    }

    fun refreshProfilerOverlayAsync() {
        if (!isAlive() || hudPausedForIdleWindow || prefsProvider().profilerMode != HardwareProfiler.MODE_OVERLAY) return
        val prof = profilerProvider()
        val gen = prof.getClearGen()
        runIo {
            try {
                val cam = camProvider()
                val (pb, pc) = cam.getRawPoolStats()
                val hw = prof.readHardwareSnapshot(
                    includeThermalZones = false, rawPoolBytes = pb, rawPoolCount = pc,
                    p010PoolBytes = cam.getP010PoolBytes(), rawPoolNativeCount = cam.getRawPoolNativeCount(),
                    callerKey = "overlay"
                )
                val txt = prof.formatOverlayText(hw, lastFpsProvider(), glPreviewProvider().snapshotFrameStats(), prof.lastShotSummary)
                uiHandler.post {
                    if (isAlive() && !hudPausedForIdleWindow && gen == prof.getClearGen() &&
                        prefsProvider().profilerMode == HardwareProfiler.MODE_OVERLAY
                    ) {
                        overlayTextProvider().text = txt
                    }
                }
            } catch (_: Throwable) {}
        }
    }

    fun renderProfilerWaterfall(trace: JSONObject) {
        val bar = waterfallBarProvider()
        bar.removeAllViews()
        val rt = trace.optJSONObject("rustTimings")
        val hal = trace.optDouble("reqToFirstFrameMs", 0.0).let { if (it.isFinite()) it.coerceAtLeast(0.0) else 0.0 }
        val prep = ((rt?.optLong("unpack_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("prep_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("align_cpu_us", 0L)?.coerceAtLeast(0L) ?: 0L)) / 1000.0
        val gpu = ((rt?.optLong("merge_gpu_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("gpu_upload_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("pass1_gpu_us", 0L)?.coerceAtLeast(0L) ?: 0L)) / 1000.0
        val codec = ((rt?.optLong("jpeg_encode_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("dng_encode_us", 0L)?.coerceAtLeast(0L) ?: 0L)) / 1000.0
        val io = ((rt?.optLong("jpg_io_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            (rt?.optLong("dng_io_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
            trace.optLong("mediaStoreInsertUs", 0L).coerceAtLeast(0L) +
            trace.optLong("mediaStorePublishUs", 0L).coerceAtLeast(0L)) / 1000.0
        listOf(
            hal to Color.parseColor("#FF42A5F5"),
            prep to Color.parseColor("#FFFFA726"),
            gpu to Color.parseColor("#FF66BB6A"),
            codec to Color.parseColor("#FFAB47BC"),
            io to Color.parseColor("#FFEF5350")
        ).filter { it.first.isFinite() && it.first > 0.5 }.forEach { (ms, color) ->
            bar.addView(
                View(context).apply { setBackgroundColor(color) },
                LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, ms.toFloat())
            )
        }
    }

    fun refreshHud() {
        val p = prefsProvider()
        if (!p.showHud || hudPausedForIdleWindow) return
        val lens = activeLensProvider()
        val cam = camProvider()
        val lensLbl = lens?.label ?: "-"
        val gamut = if (glPreviewProvider().isDisplayP3()) "P3" else "SDR"
        val nonWysiwygTag = buildString {
            if (p.drtMode != "Standard") append(" [成片]")
            if (p.manualWbKelvin == 0) {
                when (p.awbMode) {
                    "MixedLocal" -> append(" [局部WB]")
                    "AutoSmart", "NeutralAccurate" -> append(" [近似WB]")
                }
            }
        }
        val hwTag = buildString {
            append(cam.getHwHdrLabel())
            if (p.iszPolicy == 0) append("·ISZ:${cam.getIszStatusLabel(lens)}")
            if (p.remosaicPolicy == 1) append("·RM:${cam.getRemosaicStatusLabel(lens)}")
        }
        val meterMode = MeteringMode.fromCode(p.meteringMode)
        val trimSteps = if (meterMode == MeteringMode.HIGHLIGHT) cam.getHighlightAeTrimSteps() else 0
        val meterTag = if (trimSteps < 0) "${meterMode.shortLabel}($trimSteps)" else meterMode.shortLabel
        val flickerHz = cam.getDetectedFlickerHz()
        val abPref = AntiBandingPref.fromCode(p.antiBandingPref)
        val flTag = when {
            abPref != AntiBandingPref.AUTO -> " ${abPref.label}"
            flickerHz > 0 -> " ${flickerHz}Hz"
            else -> ""
        }
        val fpsTag = run {
            val r = cam.getFpsThrottleReason()
            when {
                p.prefer60Fps && r.isNotEmpty() -> " ${cam.getActiveFpsRangeStr()}·$r"
                p.prefer60Fps -> " ${cam.getActiveFpsRangeStr()}"
                r.isNotEmpty() -> " $r"
                else -> ""
            }
        }
        val monoTag = if (isMonoProActiveProvider()) " MONO·${monoDenoiseHudTagProvider()}" else ""
        val line1 = String.format(
            Locale.US, "%s %.1ffps%s %s | %s | %s%s%s | %s%s | %s",
            lensLbl, lastFpsProvider(), fpsTag, gamut, hwTag,
            awbLabelProvider(p.awbMode), nonWysiwygTag, monoTag, meterTag, flTag, cam.getThermalLabel()
        )
        val line2 = if (lastPaeHudText.isNotEmpty() && (p.paeMode != PaeProfile.HAL_AUTO || p.autoEttrEnabled) && !isManualExpActive()) {
            lastPaeHudText
        } else {
            lastTimingText
        }
        val nextHud = "$line1\n$line2"
        if (nextHud != lastRenderedHud) {
            lastRenderedHud = nextHud
            hudTextProvider().text = nextHud
        }
    }
}
