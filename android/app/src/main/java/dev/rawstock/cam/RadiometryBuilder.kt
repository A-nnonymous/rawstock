package dev.rawstock.cam

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.TonemapCurve
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.ExecutorService
import kotlin.math.ln

internal data class BurstMetaSnapshot(
    val previewExpNs: Long,
    val previewIso: Int,
    val previewBoost: Int,
    val tonemapCurve: TonemapCurve?,
    val colorTransform: ColorSpaceTransform?,
    val colorGains: RggbChannelVector?,
    val manualExposure: Boolean,
    val evOffset: Int,
    val paeMode: Int,
    val hwHdrActive: Boolean,
    val hwHdrKind: String,
    val hwHdrKey: String,
    val iszActive: Boolean,
    val iszValueClass: Class<*>?,
    val rmActive: Boolean,
    val rmValueClass: Class<*>?,
    val idealRawActive: Boolean = false,
    val idealRawValueClass: Class<*>? = null,
    val isP3: Boolean,
    val rotationDeg: Int,
    val profilingActive: Boolean,
    val meteringMode: String = "EVALUATIVE",
    val spotLinkAf: Boolean = true,
    val highlightAeTrimSteps: Int = 0,
    val awbLocked: Boolean = false,
    val detectedFlickerHz: Int = 0,
    val afWaitMs: Long = 0L,
    val afConverged: Boolean = true,
    val degradationReason: String? = null
)

/** Thread-safe bounded ring store for recent capture diagnostics backed by [AtomicFileWriter]. */
internal class CaptureDiagStore(filesDir: File) {
    private val lock = Any()
    private val file = File(filesDir, "recent_capture_diags.json")
    @Volatile var last: JSONObject? = null
        private set

    private val recent: MutableList<JSONObject> by lazy {
        val loaded = mutableListOf<JSONObject>()
        val text = AtomicFileWriter.readTextOrNull(file)
        if (!text.isNullOrEmpty()) {
            UiDispatch.safeCall("RawstockDiag", "parse diags") {
                val arr = JSONArray(text)
                for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { loaded.add(it) }
            }
        }
        loaded
    }

    fun record(diag: JSONObject, asyncExec: ExecutorService? = null) {
        val payload = synchronized(lock) {
            last = diag
            recent.add(diag)
            while (recent.size > 8) recent.removeAt(0)
            val arr = JSONArray()
            for (item in recent) arr.put(item)
            arr.toString()
        }
        if (asyncExec != null && !asyncExec.isShutdown) {
            UiDispatch.runIoSafe(asyncExec, "RawstockDiag", "write diags") {
                synchronized(lock) { AtomicFileWriter.writeText(file, payload) }
            }
        } else {
            synchronized(lock) { AtomicFileWriter.writeText(file, payload) }
        }
    }

    fun snapshot(): JSONArray = synchronized(lock) {
        JSONArray().apply { for (item in recent) put(item) }
    }

    fun clear(exec: ExecutorService?) {
        synchronized(lock) {
            last = null
            recent.clear()
        }
        if (exec != null && !exec.isShutdown) {
            UiDispatch.runIoSafe(exec, "RawstockDiag", "clear diags") { AtomicFileWriter.deleteQuietly(file) }
        } else {
            AtomicFileWriter.deleteQuietly(file)
        }
    }
}

/** Pure radiometry JSON builder consuming cached [CameraCharacteristics] from [LensRegistry]. */
internal object RadiometryBuilder {
    fun csfToArray(t: ColorSpaceTransform?): JSONArray {
        val out = JSONArray()
        if (t == null) {
            for (r in 0..2) {
                out.put(JSONArray(listOf(if (r == 0) 1.0 else 0.0, if (r == 1) 1.0 else 0.0, if (r == 2) 1.0 else 0.0)))
            }
            return out
        }
        val elems = Array(9) { i ->
            val r = i / 3; val c = i % 3
            t.getElement(c, r).toDouble().finiteOr(if (r == c) 1.0 else 0.0)
        }
        for (r in 0..2) out.put(JSONArray(listOf(elems[r * 3], elems[r * 3 + 1], elems[r * 3 + 2])))
        return out
    }

    fun evalTonemapCurve(curve: TonemapCurve, x: Float, channel: Int = TonemapCurve.CHANNEL_GREEN): Float {
        val n = curve.getPointCount(channel)
        if (n <= 0) return x
        val p0 = curve.getPoint(channel, 0)
        if (x <= p0.x) return p0.y
        var prevX = p0.x
        var prevY = p0.y
        for (i in 1 until n) {
            val pt = curve.getPoint(channel, i)
            if (x <= pt.x) {
                val dx = (pt.x - prevX).coerceAtLeast(1e-6f)
                return prevY + (pt.y - prevY) * ((x - prevX) / dx).coerceIn(0f, 1f)
            }
            prevX = pt.x
            prevY = pt.y
        }
        return prevY
    }

    private fun srgbOetfToLinear(v: Double): Double =
        ColorimetryGenerated.srgbOetfToLinear(v.toFloat()).toDouble()

    fun buildJson(
        ch: CameraCharacteristics,
        lens: LensInfo,
        width: Int,
        height: Int,
        rowStride: Int,
        res: TotalCaptureResult,
        vfQuantiles: FloatArray?,
        shotPae: PaeSolution?,
        shotMeta: BurstMetaSnapshot,
        shotHalZoom: Float,
        shotTotalZoom: Float,
        shotIszActive: Boolean,
        shotRmActive: Boolean,
        baseResultForEttr: TotalCaptureResult,
        keyIsz: String,
        keyRemosaic: String,
        readBackVendorResult: (TotalCaptureResult, String, Class<*>?) -> String,
        onRecordDiag: ((JSONObject) -> Unit)?,
        gyroSeedShift: Pair<Float, Float>? = null,
        captureEpochMs: Long = System.currentTimeMillis(),
        minimalBurstFrame: Boolean = false,
        vfGrid16x12: FloatArray? = null,
        vfRgb16x12: FloatArray? = null,
        vfSnapAgeMs: Int = -1,
        vfPayloadAgeMs: Int = -1,
        vfSensorTsValid: Boolean = false,
        backlitPushActive: Boolean = false,
        unpushedBaseExpNs: Long = 0L,
        unpushedBaseIso: Int = 0,
        unpushedBaseBoost: Int = 100,
        isShortFrame: Boolean = false,
        keyIdealRaw: String = "",
        onRawBitDepthExceeded: ((Int) -> Unit)? = null,
        onObservedDynWhiteLevel: ((Int) -> Unit)? = null
    ): String {
        val rawFmtEnum = when (lens.rawFormat) {
            ImageFormat.RAW10 -> "Raw10Mipi"; ImageFormat.RAW12 -> "Raw12Mipi"; else -> "Raw16Unpacked"
        }
        val cfaEnum = when (lens.cfaPattern) { 1 -> "Grbg"; 2 -> "Gbrg"; 3 -> "Bggr"; else -> "Rggb" }
        val maxCode = when (lens.rawFormat) { ImageFormat.RAW10 -> 1023.0; ImageFormat.RAW12 -> 4095.0; else -> 65535.0 }
        val blObj = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
        val staticBl = ch.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
        val useDynamicBl = blObj != null && (0..3).any { blObj[it] > 0f }
        val blArr = DoubleArray(4) { i ->
            when {
                useDynamicBl -> blObj!![i].toDouble().finiteOr(64.0)
                staticBl != null -> staticBl.getOffsetForIndex(i % 2, i / 2).toDouble().finiteOr(64.0)
                else -> 64.0
            }.coerceAtLeast(0.0)
        }
        val rawDynWl = (res.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)?.toDouble()
            ?: ch.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble()
            ?: maxCode).finiteOr(maxCode).coerceAtLeast(1.0)
        onObservedDynWhiteLevel?.invoke(kotlin.math.round(rawDynWl).toInt())
        var dynWl = rawDynWl
        var rawBitDepthExceeded = false
        if (lens.rawFormat == ImageFormat.RAW10 && dynWl > 1023.5) {
            rawBitDepthExceeded = true
            android.util.Log.w(
                "RawstockRad",
                "RAW10 bit-depth exceeded on lens ${lens.logicalId}: dynWl=$rawDynWl > 1023.5; alerting guard to lock RAW16"
            )
            onRawBitDepthExceeded?.invoke(kotlin.math.ceil(rawDynWl).toInt())
            val scale = 1023.0 / dynWl; for (i in 0..3) blArr[i] *= scale; dynWl = 1023.0
        } else if (lens.rawFormat == ImageFormat.RAW12 && dynWl > 4095.5) {
            rawBitDepthExceeded = true
            android.util.Log.w(
                "RawstockRad",
                "RAW12 bit-depth exceeded on lens ${lens.logicalId}: dynWl=$rawDynWl > 4095.5; alerting guard to lock RAW16"
            )
            onRawBitDepthExceeded?.invoke(kotlin.math.ceil(rawDynWl).toInt())
            val scale = 4095.0 / dynWl; for (i in 0..3) blArr[i] *= scale; dynWl = 4095.0
        }
        val neutral = res.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
        val asn = if (neutral != null && neutral.size >= 3) {
            doubleArrayOf(
                neutral[0].toDouble().finiteOr(0.55).coerceAtLeast(1e-4),
                neutral[1].toDouble().finiteOr(1.0).coerceAtLeast(1e-4),
                neutral[2].toDouble().finiteOr(0.65).coerceAtLeast(1e-4)
            )
        } else doubleArrayOf(0.55, 1.0, 0.65)

        val cm1 = csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1))
        val cm2 = csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2))
        val cc1 = ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)?.let { csfToArray(it) }
        val cc2 = ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2)?.let { csfToArray(it) }
        val fm1 = ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1)?.let { csfToArray(it) }
        val fm2 = ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2)?.let { csfToArray(it) }
        val ill1 = ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 17
        val ill2 = ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt() ?: 21
        val postRawBoost = res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: 100
        val stillCct = res.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        val stillCcg = res.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val stillAwbOff = res.get(CaptureResult.CONTROL_AWB_MODE) == CaptureResult.CONTROL_AWB_MODE_OFF
        val stillAwbLocked = res.get(CaptureResult.CONTROL_AWB_STATE) == CaptureResult.CONTROL_AWB_STATE_LOCKED || stillAwbOff
        val previewStillAwbConsistent = when {
            stillAwbOff -> false
            shotMeta.awbLocked && stillAwbLocked -> true
            shotMeta.colorGains != null && stillCcg != null -> {
                val pg = shotMeta.colorGains
                val pG = ((pg.greenEven + pg.greenOdd) * 0.5).coerceAtLeast(1e-4)
                val sG = ((stillCcg.greenEven + stillCcg.greenOdd) * 0.5).coerceAtLeast(1e-4)
                val pRg = pg.red.toDouble() / pG
                val sRg = stillCcg.red.toDouble() / sG
                val pBg = pg.blue.toDouble() / pG
                val sBg = stillCcg.blue.toDouble() / sG
                val rDiff = kotlin.math.abs(pRg - sRg) / pRg.coerceAtLeast(1e-4)
                val bDiff = kotlin.math.abs(pBg - sBg) / pBg.coerceAtLeast(1e-4)
                rDiff < 0.10 && bDiff < 0.10
            }
            stillCcg == null && shotMeta.colorGains != null && neutral != null -> {
                val pg = shotMeta.colorGains
                val pG = ((pg.greenEven + pg.greenOdd) * 0.5).coerceAtLeast(1e-4)
                val pRg = pg.red.toDouble() / pG
                val pBg = pg.blue.toDouble() / pG
                val sRg = asn[1] / asn[0]
                val sBg = asn[1] / asn[2]
                val rDiff = kotlin.math.abs(pRg - sRg) / sRg.coerceAtLeast(1e-4)
                val bDiff = kotlin.math.abs(pBg - sBg) / sBg.coerceAtLeast(1e-4)
                rDiff < 0.10 && bDiff < 0.10
            }
            else -> false
        }
        // Always anchor to the still RAW frame's own ISO/LOFIC-calibrated `stillCct` when available
        // (avoids forcing high-ISO preview CCM onto low-ISO LOFIC still RAW, which caused +0.20 Red
        // over-saturation on SM8850!). When `vfRgb16x12` is present, Rust solves the exact closed-form
        // 3x3 Tikhonov-IRLS transfer matrix `M_sync` directly against live pre-LUT VF Display P3 RGB!
        // Evaluate ONE unified 250 ms VF freshness predicate UPFRONT before selecting
        // ANY VF-dependent field (`hasVfRgb`, `preferPreviewCcm`, `tmCurve`, `vfQuantiles`,
        // `vfGrid16x12`, `vfRgb16x12`, `previewStillEvDelta`) so a stale/rejected fallback NEVER
        // alters the render tone curve or CCM choice!
        val vfFresh = if (vfSensorTsValid) {
            (vfSnapAgeMs == -1 && vfPayloadAgeMs < 0) || kotlin.math.abs(vfSnapAgeMs) <= 250
        } else {
            vfPayloadAgeMs in 0..250
        }
        val hasVfQ = !minimalBurstFrame && vfFresh && vfQuantiles != null &&
            (vfQuantiles.size == 9 || vfQuantiles.size == 11 || vfQuantiles.size == 12)
        val hasVfRgb = hasVfQ && vfRgb16x12 != null && vfRgb16x12.size == 576
        val preferPreviewCcm = !hasVfRgb && hasVfQ && !shotMeta.manualExposure &&
            (shotMeta.colorTransform != null) && previewStillAwbConsistent && (stillCct == null)
        val chosenHalCct = if (preferPreviewCcm) shotMeta.colorTransform else (stillCct ?: shotMeta.colorTransform)
        val chosenHalCcg = if (preferPreviewCcm) (shotMeta.colorGains ?: stillCcg) else (stillCcg ?: shotMeta.colorGains)
        val halCctArr = chosenHalCct?.let { csfToArray(it) }
        val prevCctArr = shotMeta.colorTransform?.let { csfToArray(it) }
        val stillCctArr = stillCct?.let { csfToArray(it) }
        val halCcgArr = chosenHalCcg?.let { g ->
            JSONArray(listOf(
                g.red.toDouble().finiteOr(1.0), g.greenEven.toDouble().finiteOr(1.0),
                g.greenOdd.toDouble().finiteOr(1.0), g.blue.toDouble().finiteOr(1.0)
            ))
        }
        val halGainsSameFrame = (stillCcg != null) || (shotMeta.awbLocked && stillAwbLocked) ||
            (preferPreviewCcm && shotMeta.colorGains != null)

        val rgbToPhase = when (lens.cfaPattern) {
            1 -> intArrayOf(1, 0, 3, 2); 2 -> intArrayOf(2, 0, 3, 1); 3 -> intArrayOf(3, 1, 2, 0)
            else -> intArrayOf(0, 1, 2, 3)
        }
        val phaseToRgb = IntArray(4).also { for (chIdx in 0..3) it[rgbToPhase[chIdx]] = chIdx }
        val lsc = if (!minimalBurstFrame) res.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP) else null
        val lscRows = lsc?.rowCount ?: 1
        val lscCols = lsc?.columnCount ?: 1
        val lscGains = JSONArray()
        if (lsc != null && lscRows > 0 && lscCols > 0) {
            for (phase in 0..3) {
                val srcCh = phaseToRgb[phase]
                for (r in 0 until lscRows) for (c in 0 until lscCols) {
                    lscGains.put(lsc.getGainFactor(srcCh, c, r).toDouble().finiteOr(1.0).coerceIn(0.01, 64.0))
                }
            }
        } else repeat(4) { lscGains.put(1.0) }

        val activeRect = ch.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        val activeFitsRaw = activeRect != null && activeRect.top >= 0 && activeRect.left >= 0 &&
            activeRect.right <= width && activeRect.bottom <= height &&
            activeRect.top < activeRect.bottom && activeRect.left < activeRect.right
        val cropArr = if (activeFitsRaw) {
            listOf(activeRect!!.top, activeRect.left, activeRect.bottom, activeRect.right)
        } else {
            listOf(0, 0, height, width)
        }

        val npArr = JSONArray()
        val np = res.get(CaptureResult.SENSOR_NOISE_PROFILE)
        if (np != null && np.size >= 4) {
            for (i in 0..3) {
                npArr.put(JSONArray(listOf(
                    np[i].first.finiteOr(0.0).coerceAtLeast(0.0),
                    np[i].second.finiteOr(0.0).coerceAtLeast(0.0)
                )))
            }
        }
        val hpArr = JSONArray()
        res.get(CaptureResult.STATISTICS_HOT_PIXEL_MAP)?.take(128)?.forEach {
            hpArr.put(JSONArray(listOf(it.x.coerceAtLeast(0), it.y.coerceAtLeast(0))))
        }
        val rawIntrinsic = ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        // Normalize binned RAW intrinsics once at ingestion ONLY when full active-array aspect matches RAW!
        val intrinsic: FloatArray? = if (rawIntrinsic != null && rawIntrinsic.size >= 5) {
            if (activeFitsRaw) {
                rawIntrinsic
            } else if (activeRect != null && activeRect.width() > 0 && activeRect.height() > 0 && width > 0 && height > 0) {
                val sx = width.toDouble() / activeRect.width().toDouble()
                val sy = height.toDouble() / activeRect.height().toDouble()
                val ratioDiff = kotlin.math.abs((sx / sy.coerceAtLeast(1e-6)) - 1.0)
                if (sx > 0.0 && sy > 0.0 && ratioDiff <= 0.02) {
                    floatArrayOf(
                        (rawIntrinsic[0] * sx).toFloat(),
                        (rawIntrinsic[1] * sy).toFloat(),
                        (rawIntrinsic[2] * sx).toFloat(),
                        (rawIntrinsic[3] * sy).toFloat(),
                        (rawIntrinsic[4] * sx).toFloat()
                    )
                } else {
                    null
                }
            } else {
                null
            }
        } else {
            null
        }
        val distortion = if (Build.VERSION.SDK_INT >= 28) ch.get(CameraCharacteristics.LENS_DISTORTION) else null
        val oisArr = JSONArray()
        res.get(CaptureResult.STATISTICS_OIS_SAMPLES)?.forEach { s ->
            oisArr.put(JSONObject().apply {
                put("timestamp_ns", s.timestamp)
                put("shift_x", s.xshift.toDouble().finiteOr(0.0))
                put("shift_y", s.yshift.toDouble().finiteOr(0.0))
            })
        }
        if (oisArr.length() == 0 && gyroSeedShift != null) {
            val sx = gyroSeedShift.first.toDouble().finiteOr(0.0)
            val sy = gyroSeedShift.second.toDouble().finiteOr(0.0)
            if (kotlin.math.abs(sx) > 1e-4 || kotlin.math.abs(sy) > 1e-4) {
                oisArr.put(JSONObject().apply {
                    put("timestamp_ns", res.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L)
                    put("shift_x", sx)
                    put("shift_y", sy)
                })
            }
        }
        val faceRoisArr = JSONArray()
        val faces = if (!minimalBurstFrame) res.get(CaptureResult.STATISTICS_FACES) else null
        if (faces != null) {
            val distModeOff = Build.VERSION.SDK_INT < 28 ||
                (res.get(CaptureResult.DISTORTION_CORRECTION_MODE) == CaptureResult.DISTORTION_CORRECTION_MODE_OFF)
            val faceRefRect = if (distModeOff) {
                ch.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
                    ?: ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            } else {
                ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                    ?: ch.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
            }
            if (faceRefRect != null && faceRefRect.width() > 0 && faceRefRect.height() > 0) {
                val aw = faceRefRect.width().toDouble(); val ah = faceRefRect.height().toDouble()
                for (face in faces.take(8)) {
                    val b = face.bounds
                    val x0 = ((b.left - faceRefRect.left) / aw).finiteOr(0.0).coerceIn(0.0, 1.0)
                    val y0 = ((b.top - faceRefRect.top) / ah).finiteOr(0.0).coerceIn(0.0, 1.0)
                    val x1 = ((b.right - faceRefRect.left) / aw).finiteOr(1.0).coerceIn(0.0, 1.0)
                    val y1 = ((b.bottom - faceRefRect.top) / ah).finiteOr(1.0).coerceIn(0.0, 1.0)
                    if (x1 > x0 && y1 > y0) faceRoisArr.put(JSONArray(listOf(x0, y0, x1, y1)))
                }
            }
        }

        val stillTmCurve = if (!minimalBurstFrame) res.get(CaptureResult.TONEMAP_CURVE) else null
        val tmCurve = if (minimalBurstFrame) null else if (hasVfQ) (shotMeta.tonemapCurve ?: stillTmCurve) else (stillTmCurve ?: shotMeta.tonemapCurve)
        var tmY05 = -1.0; var tmY18 = -1.0; var tmY50 = -1.0
        var stillTmY05 = -1.0; var stillTmY18 = -1.0; var stillTmY50 = -1.0
        var tmRgbMaxDiff = 0.0; var halCurveEv = 0.0
        val halTmArr = JSONArray()
        if (stillTmCurve != null && stillTmCurve.getPointCount(TonemapCurve.CHANNEL_GREEN) >= 2) {
            stillTmY05 = evalTonemapCurve(stillTmCurve, 0.05f).toDouble().finiteOr(-1.0)
            stillTmY18 = evalTonemapCurve(stillTmCurve, 0.18f).toDouble().finiteOr(-1.0)
            stillTmY50 = evalTonemapCurve(stillTmCurve, 0.50f).toDouble().finiteOr(-1.0)
        }
        if (tmCurve != null && tmCurve.getPointCount(TonemapCurve.CHANNEL_GREEN) >= 2) {
            tmY05 = evalTonemapCurve(tmCurve, 0.05f).toDouble().finiteOr(-1.0)
            tmY18 = evalTonemapCurve(tmCurve, 0.18f).toDouble().finiteOr(-1.0)
            tmY50 = evalTonemapCurve(tmCurve, 0.50f).toDouble().finiteOr(-1.0)
            for (xTest in floatArrayOf(0.05f, 0.18f, 0.50f)) {
                val rV = evalTonemapCurve(tmCurve, xTest, TonemapCurve.CHANNEL_RED).toDouble()
                val gV = evalTonemapCurve(tmCurve, xTest, TonemapCurve.CHANNEL_GREEN).toDouble()
                val bV = evalTonemapCurve(tmCurve, xTest, TonemapCurve.CHANNEL_BLUE).toDouble()
                tmRgbMaxDiff = maxOf(tmRgbMaxDiff, kotlin.math.abs(rV - gV), kotlin.math.abs(bV - gV))
            }
            if (!shotMeta.manualExposure && tmY18 > 0.01) {
                halCurveEv = (ln(srgbOetfToLinear(tmY18).coerceAtLeast(1e-4) / 0.18) / ln(2.0)).finiteOr(0.0).coerceIn(-1.0, 1.5)
            }
            var prevY = 0.0
            for (i in 0..64) {
                val u = i / 64.0f
                val y = when (i) {
                    0 -> 0.0; 64 -> 1.0
                    else -> evalTonemapCurve(tmCurve, u * u).toDouble().finiteOr(prevY).coerceIn(prevY, 1.0)
                }
                halTmArr.put(y); prevY = y
            }
        }
        val measuredExpNs = res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        val measuredIso = res.get(CaptureResult.SENSOR_SENSITIVITY)
        val measuredBoost = res.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)
        // Distinguish genuine measured exposure/ISO/boost (or known fixed-unity boost
        // on devices without boost support) from missing/defaulted HAL keys!
        val boostMeasuredOk = !lens.supportsPostRawBoost || measuredBoost != null
        val exposureMeasuredValid = (measuredExpNs != null && measuredExpNs > 0L) &&
            (measuredIso != null && measuredIso > 0) &&
            boostMeasuredOk
        val stillExpNs = measuredExpNs ?: 8_333_333L
        val stillIso = measuredIso ?: 100
        val baseExp = baseResultForEttr.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: stillExpNs
        val baseIso = baseResultForEttr.get(CaptureResult.SENSOR_SENSITIVITY) ?: stillIso
        val baseBoost = baseResultForEttr.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: postRawBoost
        // Compute per-normal-frame backlit exposure pullback EVEN on minimal burst frames using THIS
        // frame's own measured exposure (Audit #2 P1-R2-1) so a lagging 1.00x frame 0 +
        // pushed 1.55x selected frame 1 without VF NEVER drops `-0.6323 EV` compensation!
        val ettrPullbackEv = if (backlitPushActive && !isShortFrame && exposureMeasuredValid &&
            unpushedBaseExpNs > 0L && unpushedBaseIso > 0
        ) {
            val anchorTot = unpushedBaseExpNs.toDouble() * unpushedBaseIso.toDouble() *
                (unpushedBaseBoost.coerceAtLeast(100) / 100.0)
            val thisTot = measuredExpNs!!.toDouble() * measuredIso!!.toDouble() *
                ((measuredBoost ?: 100).coerceAtLeast(100) / 100.0)
            (ln((thisTot / anchorTot.coerceAtLeast(1.0)).coerceAtLeast(0.1)) / ln(2.0)).finiteOr(0.0).coerceIn(-1.2, 2.5)
        } else if (!minimalBurstFrame && shotPae != null && !shotPae.bypassed && shotPae.ettrActive) {
            val anchorTot = shotPae.halExposureNs.toDouble() * shotPae.halIso.toDouble() *
                (shotPae.halBoost.coerceAtLeast(100) / 100.0)
            val baseTot = if (baseExp > 0L && baseIso > 0) baseExp.toDouble() * baseIso.toDouble() * (baseBoost.coerceAtLeast(100) / 100.0)
            else shotPae.shutterNs.toDouble() * shotPae.iso.toDouble() * (shotPae.postRawBoost.coerceAtLeast(100) / 100.0)
            (ln((baseTot / anchorTot.coerceAtLeast(1.0)).coerceAtLeast(0.1)) / ln(2.0)).finiteOr(0.0).coerceIn(-1.2, 2.5)
        } else 0.0
        // Measured shutter-only photon push strictly from THIS normal frame's verified
        // measurements (`exposureMeasuredValid == true`, matching ISO AND matching boost!).
        val backlitPushAchievedEv = if (backlitPushActive && !isShortFrame && exposureMeasuredValid &&
            unpushedBaseExpNs > 0L && unpushedBaseIso > 0 &&
            measuredExpNs!! > unpushedBaseExpNs &&
            measuredIso!! == unpushedBaseIso &&
            (measuredBoost ?: 100).coerceAtLeast(100) == unpushedBaseBoost.coerceAtLeast(100)
        ) {
            (ln(measuredExpNs.toDouble() / unpushedBaseExpNs.toDouble()) / ln(2.0)).finiteOr(0.0).coerceIn(0.0, 1.5)
        } else 0.0
        // Zero-double-compensation WYSIWYG preview->still delta:
        //   effective_baseline_ev() + preview_still_ev_delta
        //     = (halBase - ettrPullbackEv) + (log2(prevTot / baseTot) + ettrPullbackEv)
        //     = halBase + log2(prevTot / baseTot)
        // Strictly gated off in M-mode, on minimal burst frames, or when VF quantiles are missing/stale.
        val previewStillEvDelta = if (!shotMeta.manualExposure && hasVfQ &&
            shotMeta.previewExpNs > 0L && shotMeta.previewIso > 0 && baseExp > 0L && baseIso > 0
        ) {
            val prevTot = shotMeta.previewExpNs.toDouble() * shotMeta.previewIso.toDouble() *
                (shotMeta.previewBoost.coerceAtLeast(100) / 100.0)
            val baseTot = baseExp.toDouble() * baseIso.toDouble() * (baseBoost.coerceAtLeast(100) / 100.0)
            val totalStillToPrev = (ln((prevTot / baseTot.coerceAtLeast(1.0)).coerceAtLeast(0.05)) / ln(2.0)).finiteOr(0.0)
            val residual = totalStillToPrev + ettrPullbackEv
            if (kotlin.math.abs(residual) >= 0.04) residual.coerceIn(-2.0, 2.0) else 0.0
        } else 0.0
        val finalBaselineEv = if (minimalBurstFrame) {
            if (backlitPushActive && !isShortFrame && exposureMeasuredValid) -ettrPullbackEv else 0.0
        } else {
            (if (halTmArr.length() == 65) 0.0 else halCurveEv) - ettrPullbackEv
        }
        // Record explicit baseline validity so a genuinely measured `0.0 EV` selected
        // base (e.g. 20 ms against 20 ms unpushed anchor) is NEVER clobbered by a donor's pullback!
        val baselineExposureValid = !minimalBurstFrame ||
            (backlitPushActive && !isShortFrame && exposureMeasuredValid)
        val backlitPushEligible = !isShortFrame
        val ettrLiftEv = if (minimalBurstFrame) 0.0 else ((-ettrPullbackEv) + previewStillEvDelta).coerceIn(0.0, 2.5)
        val physSize = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val sensorPitchUm = if (physSize != null && width > 0 && physSize.width > 0.5f) {
            val basePitch = (physSize.width.toDouble() * 1000.0) / width.toDouble()
            val effPitch = if (shotIszActive && shotHalZoom > 1.01f) basePitch / shotHalZoom.toDouble() else basePitch
            effPitch.finiteOr(0.0).coerceIn(0.4, 8.0)
        } else 0.0
        val vfQuantArr = JSONArray().apply {
            if (hasVfQ) {
                for (v in vfQuantiles!!) put(v.toDouble().finiteOr(0.0).coerceIn(0.0, 1.0))
            }
        }
        val vfGridArr = JSONArray().apply {
            if (hasVfQ && vfGrid16x12 != null && vfGrid16x12.size == 192) {
                for (v in vfGrid16x12) put(Math.round(v.toDouble().finiteOr(0.0).coerceIn(0.0, 1.0) * 10000.0) / 10000.0)
            }
        }
        val vfRgbArr = JSONArray().apply {
            if (hasVfRgb) {
                for (v in vfRgb16x12!!) put(Math.round(v.toDouble().finiteOr(0.0).coerceIn(0.0, 1.0) * 10000.0) / 10000.0)
            }
        }
        val lscCenterCorner = JSONArray().apply {
            if (lsc != null && lscRows > 0 && lscCols > 0) {
                for (chIdx in 0..3) {
                    put(JSONArray(listOf(
                        lsc.getGainFactor(chIdx, lscCols / 2, lscRows / 2).toDouble().finiteOr(1.0),
                        lsc.getGainFactor(chIdx, 0, 0).toDouble().finiteOr(1.0)
                    )))
                }
            }
        }
        if (onRecordDiag != null) {
            onRecordDiag(JSONObject().apply {
                put("tsUtc", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date()))
                put("lensId", lens.logicalId); put("lensLabel", lens.label); put("rawFormat", rawFmtEnum)
                put("dynWl", dynWl); put("blackLevel", JSONArray(blArr.toList())); put("asShotNeutral", JSONArray(asn.toList()))
                if (rawBitDepthExceeded) {
                    put("rawBitDepthExceeded", true)
                    put("rawDynamicWhiteLevelOriginal", rawDynWl)
                }
                if (halCctArr != null) put("colorCorrectionTransform", halCctArr)
                if (prevCctArr != null) put("previewColorCorrectionTransform", prevCctArr)
                if (stillCctArr != null) put("stillColorCorrectionTransform", stillCctArr)
                if (halCcgArr != null) put("colorCorrectionGains", halCcgArr)
                put("halGainsSameFrame", halGainsSameFrame)
                put("postRawBoost", postRawBoost); put("evOffset", shotMeta.evOffset)
                put("aeCompResult", res.get(CaptureResult.CONTROL_AE_EXPOSURE_COMPENSATION) ?: 0)
                put("tonemapMode", res.get(CaptureResult.TONEMAP_MODE) ?: -1)
                put("tonemapY05", tmY05); put("tonemapY18", tmY18); put("tonemapY50", tmY50)
                put("stillTonemapY05", stillTmY05); put("stillTonemapY18", stillTmY18); put("stillTonemapY50", stillTmY50)
                put("tonemapRgbMaxDiff", tmRgbMaxDiff); put("halCurveEv", halCurveEv); put("halTmCurveLen", halTmArr.length())
                if (hasVfQ) put("vfPreLutQuantiles", vfQuantArr)
                if (vfGridArr.length() == 192) put("vfPreLutGrid16x12Len", 192)
                if (vfRgbArr.length() == 576) put("vfPreLutRgb16x12Len", 576)
                put("lscCenterCorner4Ch", lscCenterCorner)
                if (npArr.length() == 4) put("noiseProfile", npArr)
                put("previewColorSpace", if (shotMeta.isP3) "DISPLAY_P3" else "SRGB")
                put("hwHdrActive", shotMeta.hwHdrActive); put("hwHdrMode", shotMeta.hwHdrKind); put("hwHdrKey", shotMeta.hwHdrKey)
                put("manualExposure", shotMeta.manualExposure)
                put("previewExposureNs", shotMeta.previewExpNs); put("previewIso", shotMeta.previewIso)
                put("exposureNs", stillExpNs); put("iso", stillIso)
                put("frameDurationNs", res.get(CaptureResult.SENSOR_FRAME_DURATION) ?: -1L)
                put("oisModeResult", res.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE) ?: -1)
                put("scalerCropRegion", res.get(CaptureResult.SCALER_CROP_REGION)?.toShortString() ?: "null")
                put("zoomRatioResult", if (Build.VERSION.SDK_INT >= 30) {
                    try { res.get(CaptureResult.CONTROL_ZOOM_RATIO)?.toDouble()?.finiteOr(1.0) ?: -1.0 } catch (_: Exception) { -1.0 }
                } else -1.0)
                put("sensorPixelModeResult", if (Build.VERSION.SDK_INT >= 31 && lens.hasPixelModeResultKey) {
                    try { res.get(CaptureResult.SENSOR_PIXEL_MODE) ?: -1 } catch (_: Exception) { -2 }
                } else -1)
                put("iszActive", shotIszActive); put("iszTargetHalZoom", shotHalZoom.toDouble()); put("totalZoom", shotTotalZoom.toDouble())
                put("iszResultReadback", readBackVendorResult(res, keyIsz, shotMeta.iszValueClass))
                put("remosaicActive", shotRmActive)
                put("remosaicResultReadback", readBackVendorResult(res, keyRemosaic, shotMeta.rmValueClass))
                put("idealRawActive", shotMeta.idealRawActive)
                if (keyIdealRaw.isNotEmpty()) {
                    put("idealRawResultReadback", readBackVendorResult(res, keyIdealRaw, shotMeta.idealRawValueClass))
                }
                put("equivFocal35mm", lens.equivFocal35mm.toDouble())
                put("maxAnalogIso", lens.maxAnalogIso); put("cleanIsoCap", lens.cleanIsoCap)
                if (shotPae != null) {
                    put("paeMode", PaeProfile.badge(shotMeta.paeMode))
                    put("paeSafeShutterNs", shotPae.safeShutterNs); put("paeHardFloorNs", shotPae.hardFloorNs)
                    put("paeHalExpNs", shotPae.halExposureNs); put("paeHalIso", shotPae.halIso)
                    put("paeAppliedExpNs", shotPae.shutterNs); put("paeAppliedIso", shotPae.iso)
                    put("paeEvSavedStops", shotPae.evSavedStops.finiteOr(0.0))
                    put("paeStability", shotPae.stability.name); put("paeGyroRadS", shotPae.gyroRadS.toDouble().finiteOr(-1.0))
                    put("paeNote", shotPae.note); put("ettrActive", shotPae.ettrActive)
                    put("ettrShiftEv", shotPae.ettrShiftEv.toDouble().finiteOr(0.0))
                    put("ettrPullbackEv", ettrPullbackEv); put("ettrClipPct", shotPae.ettrClipPct.toDouble().finiteOr(0.0))
                    put("ettrSpecularBypass", shotPae.ettrSpecularBypass)
                }
                put("previewStillEvDelta", previewStillEvDelta)
                put("backlitPushAchievedShutterEv", backlitPushAchievedEv)
                put("meteringMode", shotMeta.meteringMode)
                put("spotLinkAf", shotMeta.spotLinkAf)
                put("highlightAeTrimSteps", shotMeta.highlightAeTrimSteps)
                put("vfSnapAgeMs", vfSnapAgeMs)
                put("vfPayloadAgeMs", vfPayloadAgeMs)
                put("vfSensorTsValid", vfSensorTsValid)
                if (shotMeta.detectedFlickerHz > 0) put("detectedFlickerHz", shotMeta.detectedFlickerHz)
                if (shotMeta.afWaitMs > 0L) put("afWaitMs", shotMeta.afWaitMs)
                put("afConverged", shotMeta.afConverged)
                shotMeta.degradationReason?.let { put("degradationReason", it) }
            })
        }
        // EXIF 2.31/2.32 DateTimeOriginal/DateTimeDigitized/DateTime are ALWAYS device local wall-clock time,
        // paired with OffsetTime* (36880/36881/36882) carrying exact local offset (e.g. "+08:00").
        val captureDate = Date(captureEpochMs)
        val localTz = TimeZone.getDefault()
        val sdf = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).apply { timeZone = localTz }
        val offMinTotal = localTz.getOffset(captureEpochMs) / 60_000
        val offSign = if (offMinTotal >= 0) "+" else "-"
        val offAbs = kotlin.math.abs(offMinTotal)
        val tzOffsetStr = String.format(Locale.US, "%s%02d:%02d", offSign, offAbs / 60, offAbs % 60)
        val subSecStr = String.format(Locale.US, "%03d", ((captureEpochMs % 1000L) + 1000L) % 1000L)
        val fNum = (res.get(CaptureResult.LENS_APERTURE) ?: 1.68f).toDouble().finiteOr(1.68)
        val focal35mm = Math.round(lens.equivFocal35mm.toDouble()).toInt().coerceIn(0, 2000)
        val lensModelStr = String.format(
            Locale.US, "%s %s %s %.2fmm f/%.2f",
            Build.MANUFACTURER, Build.MODEL, lens.label,
            lens.focalMm.toDouble().finiteOr(5.5), fNum
        ).trim()
        val jpegRot = if (lens.facing == CameraCharacteristics.LENS_FACING_FRONT) {
            (lens.sensorOrientation - shotMeta.rotationDeg + 360) % 360
        } else (lens.sensorOrientation + shotMeta.rotationDeg) % 360

        return JSONObject().apply {
            put("width", width); put("height", height); put("row_stride", rowStride)
            put("raw_format", rawFmtEnum); put("cfa_pattern", cfaEnum); put("active_crop", JSONArray(cropArr))
            put("black_level_cfa", JSONArray(blArr.toList()))
            put("white_level_cfa", JSONArray(listOf(dynWl, dynWl, dynWl, dynWl)))
            put("ceiling_cfa", JSONArray(listOf(dynWl, dynWl, dynWl, dynWl)))
            put("as_shot_neutral", JSONArray(asn.toList()))
            put("analog_balance", JSONArray(listOf(1.0, 1.0, 1.0)))
            put("baseline_exposure_ev", finalBaselineEv); put("hal_curve_ev", halCurveEv)
            put("preview_still_ev_delta", previewStillEvDelta)
            put("ettr_lift_ev", ettrLiftEv)
            if (sensorPitchUm > 0.0) put("sensor_pitch_um", sensorPitchUm)
            put("post_raw_sensitivity_boost", postRawBoost)
            put("hdr_dcg_active", shotMeta.hwHdrActive); put("hw_hdr_mode", shotMeta.hwHdrKind)
            if (halTmArr.length() == 65) put("hal_tonemap_curve", halTmArr)
            if (hasVfQ) put("vf_prelut_luma_quantiles", vfQuantArr)
            if (vfGridArr.length() == 192) put("vf_prelut_grid_16x12", vfGridArr)
            if (vfRgbArr.length() == 576) put("vf_prelut_rgb_16x12", vfRgbArr)
            put("color_matrix_1", cm1); put("color_matrix_2", cm2)
            if (cc1 != null) put("calibration_transform_1", cc1)
            if (cc2 != null) put("calibration_transform_2", cc2)
            if (halCctArr != null) put("hal_color_transform", halCctArr)
            if (halCcgArr != null) put("hal_color_gains", halCcgArr)
            put("preview_color_space", if (shotMeta.isP3) "DisplayP3" else "Srgb")
            put("hal_gains_same_frame", halGainsSameFrame)
            put("illuminant_1", ill1); put("illuminant_2", ill2)
            put("forward_matrix_1", fm1 ?: JSONObject.NULL); put("forward_matrix_2", fm2 ?: JSONObject.NULL)
            put("lsc_grid_dims", JSONArray(listOf(lscRows, lscCols))); put("lsc_gains_4phase", lscGains)
            if (npArr.length() == 4) put("noise_profile", npArr)
            put("hot_pixels", hpArr)
            if (intrinsic != null && intrinsic.size >= 5) put("lens_intrinsic", JSONArray(intrinsic.take(5).map { it.toDouble().finiteOr(0.0) }))
            if (distortion != null && distortion.size >= 5) put("lens_distortion", JSONArray(distortion.take(5).map { it.toDouble().finiteOr(0.0) }))
            put("exposure_ns", stillExpNs); put("iso", stillIso)
            put("focus_diopter", (res.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: 0f).toDouble().finiteOr(0.0))
            put("focal_length_mm", lens.focalMm.toDouble().finiteOr(5.5))
            put("f_number", fNum)
            if (focal35mm > 0) put("focal_length_35mm", focal35mm)
            if (lensModelStr.isNotEmpty()) put("lens_model", lensModelStr)
            put("vf_snap_age_ms", vfSnapAgeMs)
            put("vf_payload_age_ms", vfPayloadAgeMs)
            put("vf_sensor_ts_valid", vfSensorTsValid)
            put("exposure_measured_valid", exposureMeasuredValid)
            put("baseline_exposure_valid", baselineExposureValid)
            put("backlit_push_eligible", backlitPushEligible)
            if (backlitPushAchievedEv > 0.0) put("backlit_push_achieved_ev", backlitPushAchievedEv)
            if (backlitPushActive && !isShortFrame && exposureMeasuredValid && unpushedBaseExpNs > 0L && unpushedBaseIso > 0) {
                put("unpushed_base_exposure_ns", unpushedBaseExpNs)
                put("unpushed_base_iso", unpushedBaseIso)
                put("unpushed_base_boost", unpushedBaseBoost.coerceAtLeast(100))
            }
            put("timestamp_ns", res.get(CaptureResult.SENSOR_TIMESTAMP) ?: System.nanoTime())
            put("capture_datetime_utc", sdf.format(captureDate))
            put("capture_datetime_offset", tzOffsetStr)
            put("capture_subsec", subSecStr)
            put("ois_samples", oisArr); put("face_rois", faceRoisArr)
            put("observed_vendor_hdr_bits", 0); put("lens_id", lens.logicalId)
            put("camera_model", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("orientation", when (jpegRot) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 })
        }.toString()
    }
}
