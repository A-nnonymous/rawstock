package dev.rawstock.cam

import android.app.AlertDialog
import android.content.Context
import android.graphics.Typeface
import android.hardware.HardwareBuffer
import android.media.ImageReader
import android.os.Build
import android.util.TypedValue
import android.view.Gravity
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

data class AutoTuneItem(
    val level: String, // "ok" | "warn" | "info"
    val title: String,
    val detail: String
)

data class AutoTuneRecommendation(
    val useF16Compute: Boolean,
    val useHeic10Bit: Boolean,
    val keepRaw16Bit: Boolean,
    val enableGyroSeed: Boolean,
    val f16ParityPassed: Boolean = false
)

data class AutoTuneResult(
    val items: List<AutoTuneItem>,
    val recommendation: AutoTuneRecommendation,
    val reportPath: String,
    val rawJson: JSONObject
)

/**
 * One-tap, jargon-shielded hardware truth & tuning engine.
 * Runs controlled checks strictly in memory / `cacheDir` (zero gallery clutter), keeps ONLY
 * 1 latest compact report (`Documents/Rawstock/rawstock_autotune_latest.json`), and presents
 * actionable Chinese verdicts with a single "一键应用推荐配置" action.
 */
object AutoTuneEngine {
    private val EXTRA_ISP_KEYS = listOf(
        "org.codeaurora.qcamera3.sessionParameters.EnableIdealRAW",
        "org.codeaurora.qcamera3.sessionParameters.enableMFNR",
        "org.codeaurora.qcamera3.sessionParameters.RawCbSourceType",
        "org.codeaurora.qcamera3.sessionParameters.EnableSnapshotOnlyInsensorZoom",
        "org.codeaurora.qcamera3.sessionParameters.HDRModePreference",
        "org.codeaurora.qcamera3.sessionParameters.numHDRexposure",
        "org.codeaurora.qcamera3.sessionParameters.EnableSportHDRMode"
    )

    fun probeAhbZeroCopy(lens: LensInfo?): JSONObject {
        val out = JSONObject()
        if (lens == null) {
            return out.put("supported", false).put("reason", "lens_not_ready")
                .put("verdict_zh", "镜头未就绪，暂未探测零拷贝 AHardwareBuffer")
        }
        if (Build.VERSION.SDK_INT < 29) {
            return out.put("supported", false).put("reason", "api_below_29")
                .put("verdict_zh", "系统版本低于 API 29，走 Direct ByteBuffer")
        }
        var reader: ImageReader? = null
        return try {
            val usage = HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_CPU_READ_OFTEN
            reader = ImageReader.newInstance(lens.rawSize.width, lens.rawSize.height, lens.rawFormat, 2, usage)
            out.put("supported", true)
                .put("sessionValidated", false)
                .put("format", String.format(Locale.US, "0x%x", lens.rawFormat))
                .put("size", "${lens.rawSize.width}x${lens.rawSize.height}")
                .put("verdict_zh", "ImageReader 允许创建 AHB（仅创建探测，尚未验证会话/Vulkan 外部内存直通）")
        } catch (t: Throwable) {
            out.put("supported", false)
                .put("reason", t.message ?: t.javaClass.simpleName)
                .put("verdict_zh", "HAL 不支持 RAW AHardwareBuffer GPU 标志，自动走零分配 Direct 缓冲池")
        } finally {
            try { reader?.close() } catch (_: Throwable) {}
        }
    }

    fun runSuite(
        context: Context,
        cam: Camera2Controller,
        profiler: HardwareProfiler,
        engineInitialized: Boolean,
        recipeJson: String,
        onBeginVulkanYield: () -> Unit = {},
        onEndVulkanYield: () -> Unit = {},
        engineReady: (() -> Boolean)? = null,
        onProgress: (step: Int, total: Int, label: String) -> Unit
    ): AutoTuneResult {
        val isEngineReady = engineReady?.invoke() ?: engineInitialized
        val totalSteps = 6
        val items = mutableListOf<AutoTuneItem>()
        val root = JSONObject().apply {
            put("tsUtc", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
                timeZone = TimeZone.getTimeZone("UTC")
            }.format(Date()))
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unknown")
            put("sdkInt", Build.VERSION.SDK_INT)
        }

        // Step 1: NPU (QNN HTP) runtime probe
        onProgress(1, totalSteps, "检测 NPU (Hexagon HTP) 运行时…")
        val npuJson = try {
            if (isEngineReady) {
                JSONObject(NativeBridge.probeNpuRuntimeJson(context.applicationInfo.nativeLibraryDir, context.cacheDir.absolutePath))
            } else {
                JSONObject().put("status", "engine_not_ready").put("verdict_zh", "引擎初始化中，稍后再试")
            }
        } catch (t: Throwable) {
            JSONObject().put("status", "error").put("verdict_zh", "NPU 检测异常：${t.message}")
        }
        root.put("npu", npuJson)
        val npuStatus = npuJson.optString("status", "")
        items.add(
            AutoTuneItem(
                level = if (npuStatus.startsWith("ready")) "ok" else "info",
                title = "NPU 加速器 (QNN HTP)",
                detail = npuJson.optString("verdict_zh", "已自动回退 Adreno GPU")
            )
        )

        // Step 2: Zero-copy AHardwareBuffer RAW stream probe
        val lens = cam.getCurrentLens()
        onProgress(2, totalSteps, "检测零拷贝数据流 (AHardwareBuffer)…")
        val ahbJson = probeAhbZeroCopy(lens)
        root.put("ahbZeroCopy", ahbJson)
        items.add(
            AutoTuneItem(
                level = if (ahbJson.optBoolean("supported")) "ok" else "info",
                title = "零拷贝 RAW 通道",
                detail = ahbJson.optString("verdict_zh")
            )
        )

        // Step 3: Hardware ASIC HEIC 10-bit encoder benchmark (realistic textured 4096x3072)
        onProgress(3, totalSteps, "测速硬件 ASIC 编解码 (HEIC 10-bit 12MP)…")
        val heicJson = HeicHwEncoder.benchmarkToJson(context.cacheDir, 4096, 3072)
        root.put("heicHwEncoder", heicJson)
        val heicHwOk = heicJson.optBoolean("ok") &&
            heicJson.optBoolean("isHardware") &&
            heicJson.optInt("bitDepth") == 10 &&
            heicJson.optLong("elapsedMs", Long.MAX_VALUE) <= 500L &&
            heicJson.optLong("bytes", 0L) > 50_000L
        // Do NOT auto-switch single shots off UltraHDR JPG into slower SDR HEIC10.
        val recHeic = false
        items.add(
            AutoTuneItem(
                level = if (heicHwOk) "info" else if (heicJson.optBoolean("ok")) "info" else "warn",
                title = "硬件编码 (HEIC 10-bit)",
                detail = if (heicHwOk) {
                    "${heicJson.optString("verdict_zh")}（注：HEIC 10-bit 支持 Display P3 与 EXIF 2.32，但不含 UltraHDR 增益图；如需 10-bit 渐变与更小体积请在设置手动开启）"
                } else heicJson.optString("verdict_zh")
            )
        )

        // Query GPU caps before Step 4 so FP16 wording honestly distinguishes wgpu-hal gate vs GPU hardware.
        val rustProf = try {
            if (isEngineReady) JSONObject(NativeBridge.getHardwareProfileJson()) else JSONObject()
        } catch (_: Throwable) {
            JSONObject()
        }
        val gpuObj = rustProf.optJSONObject("gpu")
        val gpuSupportsF16 = gpuObj?.let {
            if (it.has("supportsF16")) it.optBoolean("supportsF16", false) else null
        }
        val f16GateReason = gpuObj?.optString("f16GateReason", "").orEmpty()

        // Step 4: Live 16-bit RAW bit-depth + GPU FP16 vs FP32 benchmark on a real captured frame (no gallery clutter!)
        onProgress(4, totalSteps, "抓取一帧实测 16-bit 位深与 GPU 半精度…")
        var recF16 = false
        var f16ParityOk = false
        var keepRaw16 = true
        val diagLatch = java.util.concurrent.CountDownLatch(1)
        val rawGrab = java.util.concurrent.atomic.AtomicReference<Camera2Controller.DiagRawFrame?>(null)
        val timedOut = java.util.concurrent.atomic.AtomicBoolean(false)
        cam.captureDiagnosticRaw { frame ->
            if (frame != null) {
                if (timedOut.get() || !rawGrab.compareAndSet(null, frame)) {
                    frame.recycle()
                } else if (timedOut.get()) {
                    // Race-safe reclamation if timeout flipped immediately after CAS succeeded.
                    rawGrab.getAndSet(null)?.recycle()
                }
            }
            diagLatch.countDown()
        }
        val got = try {
            diagLatch.await(8L, java.util.concurrent.TimeUnit.SECONDS)
        } catch (_: InterruptedException) {
            false
        }
        if (!got) timedOut.set(true)

        val frame = rawGrab.getAndSet(null)
        if (!got) {
            frame?.recycle()
        }
        val activeFrame = if (got) frame else null
        if (activeFrame != null && !isEngineReady) {
            activeFrame.recycle()
        }
        if (activeFrame != null && isEngineReady) {
            val frame = activeFrame
            try {
                val bitJson = JSONObject(NativeBridge.analyzeRawBitDepthJson(frame.buffer, frame.radiometryJson))
                root.put("rawBitDepth", bitJson)
                cam.recordObservedRawBitDepth(frame.camId, frame.hwHdrKey, bitJson.optInt("max_code", 0))
                val isGt10 = bitJson.optBoolean("has_true_gt10bit", false)
                val lensCanCompact10 = lens?.raw10SupportedAtRawSize == true && !cam.observedGt10BitForLens(frame.camId)
                keepRaw16 = isGt10 || !lensCanCompact10
                val rawBitDetail = if (!keepRaw16) {
                    "${bitJson.optString("verdict_zh")}（当前有效码值 ≤10-bit 且硬件支持同尺寸 RAW10，可启用无损 RAW10 节省 37.5% 内存与拷贝带宽；若遇 >10-bit 高光将自动锁回 RAW16）"
                } else {
                    bitJson.optString("verdict_zh")
                }
                items.add(
                    AutoTuneItem(
                        level = if (isGt10 || !keepRaw16) "ok" else "info",
                        title = "RAW 位深与无损打包",
                        detail = rawBitDetail
                    )
                )

                val f16Json = try {
                    onBeginVulkanYield()
                    try {
                        JSONObject(NativeBridge.benchmarkGpuF16VsF32Json(frame.buffer, frame.radiometryJson, recipeJson))
                    } finally {
                        onEndVulkanYield()
                    }
                } catch (t: Throwable) {
                    JSONObject().put("ok", false).put("error", t.message ?: t.javaClass.simpleName)
                }
                root.put("gpuF16Benchmark", f16Json)
                // Rust `F16BenchmarkReport` omits `"ok"` on success; only `CaptureErrResponse` emits `{"ok":false,"error":...}`.
                val benchOk = f16Json.optBoolean("ok", true) && !f16Json.has("error") && f16Json.has("f16_supported")
                val benchSupported = f16Json.optBoolean("f16_supported", false)
                val f16Allowed = gpuSupportsF16 != false
                val f16Speedup = f16Json.optDouble("speedup_pct", 0.0)
                val p9999Diff = f16Json.optInt("p9999_lsb_diff", -1)
                val gt2Ppm = f16Json.optDouble("gt2_lsb_ppm", -1.0)
                val psnrDb = f16Json.optDouble("psnr_db", 0.0)
                f16ParityOk = benchOk && benchSupported && f16Allowed && (
                    f16Json.optBoolean("recommended_f16", false) ||
                        (p9999Diff in 0..1 && gt2Ppm in 0.0..50.0 && psnrDb >= 48.0)
                    )
                recF16 = benchOk && benchSupported && f16Allowed &&
                    f16Json.optBoolean("recommended_f16", false) && f16Speedup >= 1.0
                val tailMetric = if (p9999Diff >= 0 && gt2Ppm >= 0.0) {
                    String.format(Locale.US, "（p99.99=%d LSB, >2LSB=%.1f ppm）", p9999Diff, gt2Ppm)
                } else ""
                val f16Detail = when {
                    !benchOk -> {
                        val err = f16Json.optString("error").ifBlank { f16Json.optString("verdict_zh", "未知错误") }
                        "FP16/FP32 实测失败，已安全保持 FP32：$err"
                    }
                    !f16Allowed || !benchSupported -> {
                        val gateNote = if (f16GateReason.isNotEmpty()) "（门控：$f16GateReason）" else ""
                        val v = f16Json.optString("verdict_zh").ifBlank { "当前 wgpu/HAL 未开放 SHADER_F16（并非硬件不支持）" }
                        "$v$gateNote（已自动锁定 FP32）"
                    }
                    else -> {
                        val baseVerdict = f16Json.optString("verdict_zh").ifBlank {
                            if (recF16) "FP16 实测达标，推荐启用" else "FP16 精度达标但单帧提速有限，保持自动策略"
                        }
                        if (tailMetric.isNotEmpty() && !baseVerdict.contains("p99.99")) "$baseVerdict$tailMetric" else baseVerdict
                    }
                }
                items.add(
                    AutoTuneItem(
                        level = if (recF16 || f16ParityOk) "ok" else if (!benchOk) "warn" else "info",
                        title = "GPU 半精度 (FP16 vs FP32)",
                        detail = f16Detail
                    )
                )
            } finally {
                frame.recycle()
            }
        } else {
            items.add(
                AutoTuneItem(
                    level = "info",
                    title = "16-bit RAW 与 GPU 测速",
                    detail = if (gpuSupportsF16 == false) {
                        "本轮未抓到诊断帧；当前 GPU 未开放 SHADER_F16，已保持 FP32"
                    } else {
                        "本轮未抓到诊断帧（请保持取景画面亮起后重试），默认保持 FP32"
                    }
                )
            )
        }

        // Step 5: Spectra ISP private keys & detail-loss safety audit
        onProgress(5, totalSteps, "审核 Spectra ISP 私有参数与细节风险…")
        val camRep = cam.probeDeepVendorReport()
        val ispAudit = JSONArray()
        val activeSessionKeys = HashSet<String>()
        val lensesArr = camRep.optJSONArray("lenses")
        if (lensesArr != null && lens != null) {
            for (i in 0 until lensesArr.length()) {
                val lo = lensesArr.optJSONObject(i) ?: continue
                if (lo.optString("id") == lens.logicalId) {
                    val sk = lo.optJSONArray("allSessionKeys")
                    if (sk != null) for (j in 0 until sk.length()) activeSessionKeys.add(sk.optString(j))
                }
            }
        }
        var exposedCount = 0
        for (k in EXTRA_ISP_KEYS) {
            val exposed = k in activeSessionKeys
            if (exposed) exposedCount++
            val shortName = k.substringAfterLast('.')
            val note = when (shortName) {
                "enableMFNR" -> "可能引入厂方空域涂抹/丢失细微纹理，默认保持关闭"
                "EnableIdealRAW" -> "可能改变线性响应，建议仅在对照实测无模糊后开启"
                "RawCbSourceType" -> "可影响 RAW 回调抽取点（传感器前/ISP后），需核对锐度"
                else -> "厂商私有可选开关，建议按需实测"
            }
            ispAudit.put(JSONObject().put("key", k).put("exposed", exposed).put("detailRiskNote", note))
        }
        root.put("spectraIspAudit", ispAudit)
        root.put("cameraProbe", camRep)
        val hwSummary = camRep.optString("hwHdrSummary", "{}")
        items.add(
            AutoTuneItem(
                level = "info",
                title = "Spectra ISP 私有能力审核",
                detail = "当前镜头暴露 $exposedCount/${EXTRA_ISP_KEYS.size} 个扩展 key；LOFIC/DCG 状态：$hwSummary（enableMFNR 默认禁用防细节涂抹）"
            )
        )
        if (cam.getRemosaicStatusLabel(lens).contains("建议关")) {
            items.add(
                AutoTuneItem(
                    level = "warn",
                    title = "SuperRemosaic (QCFA) 未回读",
                    detail = "当前镜头输出 12MP 合并 RAW，SuperRemosaic 无回读确认且可能触发平台锁底功耗；运行时已自动旁路，建议在「实验室与诊断」关闭该开关。"
                )
            )
        }

        // Step 6: Gyro-guided OIS motion readiness + compact single report write
        onProgress(6, totalSteps, "评估陀螺仪/OIS 稳定先验并生成报告…")
        val gyroHz = cam.getGyroSampleRateHz()
        val hasGyro = cam.hasGyroSensor()
        val oisStab = lens?.supportsOisStab ?: false
        val hasOisData = lens?.supportsOisData ?: false
        val gyroJson = JSONObject().apply {
            put("hasGyro", hasGyro)
            put("gyroSampleRateHz", Math.round(gyroHz * 10.0) / 10.0)
            put("oisStabSupported", oisStab)
            put("halOisDataExposed", hasOisData)
        }
        root.put("oisAndGyro", gyroJson)
        items.add(
            AutoTuneItem(
                level = if (hasGyro && oisStab) "ok" else "info",
                title = "OIS 与陀螺仪先验",
                detail = if (hasGyro) {
                    "光学防抖：${if (oisStab) "已支持" else "不支持"} · HAL OIS 采样流：${if (hasOisData) "有" else "未暴露"} · ${if (oisStab || hasOisData) "本镜头优先 OIS，无 OIS 镜头启用陀螺仪先验" else "已启用陀螺仪积分替代"} (当前 ${Math.round(gyroHz)}Hz)"
                } else {
                    "未检测到陀螺仪，仅使用图像块匹配对齐"
                }
            )
        )

        val postRustProf = try {
            if (isEngineReady) JSONObject(NativeBridge.getHardwareProfileJson()) else rustProf
        } catch (_: Throwable) {
            rustProf
        }
        root.put("gpuProfile", postRustProf)
        val (pb, pc) = cam.getRawPoolStats()
        root.put("profilerSummary", profiler.buildSummarySnapshot(rawPoolBytes = pb, rawPoolCount = pc))

        val rec = AutoTuneRecommendation(
            useF16Compute = recF16,
            useHeic10Bit = recHeic,
            keepRaw16Bit = keepRaw16,
            enableGyroSeed = hasGyro,
            f16ParityPassed = f16ParityOk
        )
        root.put("recommendation", JSONObject().apply {
            put("useF16Compute", rec.useF16Compute)
            put("f16ParityPassed", rec.f16ParityPassed)
            put("useHeic10Bit", rec.useHeic10Bit)
            put("keepRaw16Bit", rec.keepRaw16Bit)
            put("enableGyroSeed", rec.enableGyroSeed)
        })

        val (path, _) = HardwareProfiler.writeLatestJsonExport(context, "rawstock_autotune_", root)
        return AutoTuneResult(items, rec, path, root)
    }

    fun showResultDialog(
        context: Context,
        result: AutoTuneResult,
        onApply: (AutoTuneRecommendation) -> Unit
    ) {
        val body = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(CameraTheme.dp(context, 18), CameraTheme.dp(context, 10), CameraTheme.dp(context, 18), CameraTheme.dp(context, 10))
        }
        for (it in result.items) {
            val prefix = when (it.level) {
                "ok" -> "✔ "
                "warn" -> "⚠ "
                else -> "ℹ "
            }
            val color = when (it.level) {
                "ok" -> CameraTheme.ACCENT
                "warn" -> CameraTheme.WARN
                else -> CameraTheme.INK
            }
            val tvTitle = TextView(context).apply {
                text = "$prefix${it.title}"
                setTextColor(color)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_BODY)
                typeface = Typeface.DEFAULT_BOLD
            }
            val tvDetail = TextView(context).apply {
                text = it.detail
                setTextColor(CameraTheme.INK_MUTED)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
                setPadding(CameraTheme.dp(context, 16), CameraTheme.dp(context, 2), 0, CameraTheme.dp(context, 10))
            }
            body.addView(tvTitle)
            body.addView(tvDetail)
        }
        val rec = result.recommendation
        val f16Preview = when {
            rec.useF16Compute -> "自动·FP16"
            rec.f16ParityPassed -> "自动"
            else -> "FP32"
        }
        body.addView(TextView(context).apply {
            text = "推荐配置预览：GPU FP16=$f16Preview · HEIC10=${if (rec.useHeic10Bit) "开" else "关"} · RAW打包=${if (rec.keepRaw16Bit) "RAW16" else "无损RAW10"} · 陀螺仪先验=${if (rec.enableGyroSeed) "开" else "关"}"
            setTextColor(CameraTheme.ACCENT)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            setPadding(0, CameraTheme.dp(context, 4), 0, CameraTheme.dp(context, 4))
        })
        body.addView(TextView(context).apply {
            text = "已自动覆盖保存最新报告：${result.reportPath}（旧文件已清理）"
            setTextColor(CameraTheme.INK_SUBTLE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, CameraTheme.SP_MICRO)
            gravity = Gravity.START
            setPadding(0, CameraTheme.dp(context, 6), 0, 0)
        })
        val scroll = ScrollView(context).apply { addView(body) }
        CameraViews.darkDialog(context)
            .setTitle("硬件体检与自动调优结论")
            .setView(scroll)
            .setPositiveButton("一键应用推荐配置") { _, _ -> onApply(result.recommendation) }
            .setNegativeButton("关闭", null)
            .show()
    }
}
