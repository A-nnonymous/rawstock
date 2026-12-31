package dev.rawstock.cam

import android.graphics.ColorSpace
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.os.Build
import android.os.PowerManager
import android.util.Log
import android.util.Size
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

data class LensInfo(
    val logicalId: String,
    val physicalId: String?,
    val label: String,
    val facing: Int,
    val focalMm: Float,
    val rawFormat: Int,
    val nativeRawFormat: Int = rawFormat,
    val raw10SupportedAtRawSize: Boolean = false,
    val rawSize: Size,
    val hiResRawSize: Size?,
    val previewSize: Size,
    val previewSize30: Size = previewSize,
    val previewSize60: Size = previewSize,
    val previewSizeSafe: Size = previewSize60,
    val sensorOrientation: Int,
    val cfaPattern: Int,
    val supportsHdrDcg: Boolean,
    val supportsOisData: Boolean,
    val supportsHotPixelMap: Boolean,
    val minExposureNs: Long,
    val maxExposureNs: Long,
    val minIso: Int = 50,
    val maxIso: Int,
    val evStepSize: Float = 1f / 3f,
    val evMinStep: Int = -6,
    val evMaxStep: Int = 6,
    val supportsPostRawBoost: Boolean = false,
    val minPostRawBoost: Int = 100,
    val maxPostRawBoost: Int = 100,
    val supportsZsl: Boolean = false,
    val supportsOisStab: Boolean = false,
    val supportsFaceDetect: Boolean = false,
    val supportsFaceDetectSimple: Boolean = false,
    val supportsFaceDetectFull: Boolean = false,
    val isPhysicalDirect: Boolean = true,
    val hwHdrSessionKeys: List<String> = emptyList(),
    val hwHdrRequestOnlyKeys: List<String> = emptyList(),
    val hwHdrResultKeys: List<String> = emptyList(),
    val supportsP3Session: Boolean = false,
    val supportsUltraHighRes: Boolean = false,
    val pixelArrayMax: Size? = null,
    val maxResRawSize: Size? = null,
    val maxResRawFormat: Int = -1,
    val maxResJpegSize: Size? = null,
    val siblingMaxResRawSize: Size? = null,
    val physicalSizeMm: String = "none",
    val equivFocal35mm: Float = 23.0f,
    val maxAnalogIso: Int = 1600,
    val cleanIsoCap: Int = 1600,
    val maxZoomRatio: Float = 1.0f,
    val hasIszKey: Boolean = false,
    val iszIsSessionKey: Boolean = false,
    val hasIszResultKey: Boolean = false,
    val hasRemosaicKey: Boolean = false,
    val remosaicIsSessionKey: Boolean = false,
    val hasRemosaicResultKey: Boolean = false,
    val hasIdealRawKey: Boolean = false,
    val idealRawIsSessionKey: Boolean = false,
    val hasIdealRawResultKey: Boolean = false,
    val allSessionKeys: Set<String> = emptySet(),
    val hasPixelModeResultKey: Boolean = false,
    val timestampIsRealtime: Boolean = false,
    val maxAeRegions: Int = 1,
    val maxAfRegions: Int = 1,
    val supportsAf: Boolean = true,
    val supportsEdgeModeOff: Boolean = false
)

/**
 * Cached CameraCharacteristics registry with lazy JSON report generation.
 *
 * Eliminates repeated `getCameraCharacteristics()` binder IPCs on every burst frame
 * and avoids building discarded full vendor JSON reports during cold-start lens probing.
 */
class LensRegistry(
    private val manager: CameraManager,
    private val keyIsz: String,
    private val keyRemosaic: String,
    private val keyIdealRaw: String = "org.codeaurora.qcamera3.sessionParameters.EnableIdealRAW",
    private val hwStateProvider: (camId: String, keyName: String) -> String?,
    private val vlabStateProvider: (camId: String, keyName: String) -> String?,
    private val displayShortSidePx: Int = 1440
) {
    companion object {
        private const val TAG = "RawstockLensReg"
        private val HDR_KEY_REGEX = Regex("(?i)lofic|dcg")
        private val DRC_KEY_REGEX = Regex("(?i)drc|adrc|ltm|gtm|tone|lux|boost")
        private val VENDOR_CHAR_REGEX = Regex("(?i)lofic|dcg|hdr|stagger|sensorname|sensor_name|module")
        private val REMOSAIC_REGEX = Regex("(?i)remosaic|qcfa|ultra.?res|high.?res|hi.?res|200m|50m|binsize|pixel.?mode|insensor")
        private val RAW_FORMATS = intArrayOf(ImageFormat.RAW_SENSOR, ImageFormat.RAW12, ImageFormat.RAW10)
    }

    private val charCache = ConcurrentHashMap<String, CameraCharacteristics>()

    fun getCharacteristics(id: String): CameraCharacteristics? {
        charCache[id]?.let { return it }
        return try {
            manager.getCameraCharacteristics(id).also { charCache[id] = it }
        } catch (e: Exception) {
            Log.w(TAG, "getCameraCharacteristics($id) failed: ${e.message}")
            null
        }
    }

    fun clearCache() {
        charCache.clear()
    }

    fun probeFastLenses(): List<LensInfo> {
        val ids = LinkedHashSet<String>()
        val logicalIds = try { manager.cameraIdList } catch (e: Exception) {
            Log.w(TAG, "cameraIdList failed: ${e.message}")
            emptyArray()
        }
        ids.addAll(logicalIds)
        for (id in logicalIds) {
            getCharacteristics(id)?.physicalCameraIds?.let { ids.addAll(it) }
        }
        return deduplicateLenses(ids.mapNotNull { inspectCameraId(it, buildJson = false).first })
    }

    fun probeExtendedLenses(): List<LensInfo> {
        val ids = discoverCameraIds(31)
        return deduplicateLenses(ids.mapNotNull { inspectCameraId(it, buildJson = false).first })
    }

    fun probeDeepVendorReport(
        powerManager: PowerManager?,
        hwHdrPolicy: Int,
        hwHdrSummary: JSONObject,
        iszPolicy: Int,
        remosaicPolicy: Int,
        vlabSummary: JSONObject,
        paeMode: Int,
        autoEttrEnabled: Boolean,
        hasGyro: Boolean,
        lastCaptureDiag: JSONObject?,
        recentCaptureDiags: JSONArray,
        thermalStatus: Int,
        sessionId: String = "",
        versionName: String = "",
        versionCode: Long = -1L,
        idealRawPolicy: Int = 0,
        preferCompactRaw10: Boolean = false
    ): JSONObject {
        val ids = discoverCameraIds(99)
        val arr = JSONArray()
        for (id in ids) {
            inspectCameraId(id, buildJson = true).second?.let { arr.put(it) }
        }
        val hrF = ThermalHeadroomCache.sample(powerManager)
        val headroom = if (hrF.isFinite()) hrF.toDouble() else -1.0
        val npuProbe = JSONObject().apply {
            put("qnnHtpVendor", File("/vendor/lib64/libQnnHtp.so").exists())
            put("qnnHtpOdm", File("/odm/lib64/libQnnHtp.so").exists())
            put("qnnSystemVendor", File("/vendor/lib64/libQnnSystem.so").exists())
            put("nnapiSystemDeprecated", File("/system/lib64/libneuralnetworks.so").exists())
        }
        return JSONObject().apply {
            put("generatedAtUtc", java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", java.util.Locale.US).apply {
                timeZone = java.util.TimeZone.getTimeZone("UTC")
            }.format(java.util.Date()))
            if (sessionId.isNotEmpty()) put("sessionId", sessionId)
            if (versionName.isNotEmpty()) put("versionName", versionName)
            if (versionCode >= 0L) put("versionCode", versionCode)
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
            put("sdkInt", Build.VERSION.SDK_INT)
            put("hwHdrPolicy", hwHdrPolicy)
            put("hwHdrSummary", hwHdrSummary)
            put("iszPolicy", iszPolicy)
            put("remosaicPolicy", remosaicPolicy)
            put("idealRawPolicy", idealRawPolicy)
            put("preferCompactRaw10", preferCompactRaw10)
            put("vlabSummary", vlabSummary)
            put("paeMode", paeMode)
            put("paeModeLabel", PaeProfile.badge(paeMode))
            put("autoEttrEnabled", autoEttrEnabled)
            put("hasGyro", hasGyro)
            put("lastCaptureDiagIsCurrentSession", lastCaptureDiag != null)
            put("lastCaptureDiag", lastCaptureDiag ?: recentCaptureDiags.optJSONObject(recentCaptureDiags.length() - 1) ?: JSONObject.NULL)
            put("recentCaptureDiags", recentCaptureDiags)
            put("thermalStatus", thermalStatus)
            put("thermalHeadroom10s", headroom)
            put("npuRuntime", npuProbe)
            put("lenses", arr)
        }
    }

    private fun discoverCameraIds(scanLimit: Int): LinkedHashSet<String> {
        val ids = LinkedHashSet<String>()
        val logicalIds = try { manager.cameraIdList } catch (_: Exception) { emptyArray() }
        ids.addAll(logicalIds)
        for (id in logicalIds) {
            getCharacteristics(id)?.physicalCameraIds?.let { ids.addAll(it) }
        }
        for (i in 0..scanLimit) {
            val id = i.toString()
            if (!ids.contains(id)) {
                val ch = getCharacteristics(id) ?: continue
                ids.add(id)
                ids.addAll(ch.physicalCameraIds)
            }
        }
        return ids
    }

    private fun inspectCameraId(id: String, buildJson: Boolean): Pair<LensInfo?, JSONObject?> {
        val ch = getCharacteristics(id) ?: return null to null
        val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null to null
        val facing = ch.get(CameraCharacteristics.LENS_FACING) ?: CameraCharacteristics.LENS_FACING_BACK
        val orient = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val focal = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 5.5f
        val cfa = ch.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0
        val hasOisData = (ch.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES) ?: IntArray(0))
            .contains(CameraCharacteristics.STATISTICS_OIS_DATA_MODE_ON)
        val hasHotMap = (ch.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_HOT_PIXEL_MAP_MODES) ?: BooleanArray(0))
            .contains(true)
        val expRange = ch.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val isoRange = ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val evRange = ch.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
        val evStepFloat = ch.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
            ?.toFloat()?.takeIf { it > 0f } ?: (1f / 3f)
        val boostRange = ch.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE)
        val hasZsl = try {
            ch.availableCaptureRequestKeys.any { it.name == CaptureRequest.CONTROL_ENABLE_ZSL.name }
        } catch (_: Exception) { false }
        val oisStabModes = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)
        val hasOisStab = oisStabModes.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON)
        val fdModes = ch.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES) ?: IntArray(0)
        val hasFaceDetectFull = fdModes.contains(CaptureRequest.STATISTICS_FACE_DETECT_MODE_FULL)
        val hasFaceDetectSimple = fdModes.contains(CaptureRequest.STATISTICS_FACE_DETECT_MODE_SIMPLE)
        val hasFaceDetect = hasFaceDetectFull || hasFaceDetectSimple

        var chosenFmt = -1
        var chosenRaw: Size? = null
        var hiResRaw: Size? = null
        val rawReport = if (buildJson) JSONArray() else null
        for (fmt in RAW_FORMATS) {
            val sizes = try { map.getOutputSizes(fmt) } catch (_: Exception) { null } ?: continue
            for (sz in sizes) {
                val mp = sz.width.toLong() * sz.height.toLong()
                rawReport?.put(JSONObject().apply {
                    put("format", "0x" + fmt.toString(16))
                    put("width", sz.width)
                    put("height", sz.height)
                    put("mp", String.format(Locale.US, "%.1f", mp / 1e6))
                })
                if (mp > 16_000_000L && (hiResRaw == null || mp > hiResRaw!!.width.toLong() * hiResRaw!!.height.toLong())) {
                    hiResRaw = sz
                }
                if (mp <= 16_000_000L && (chosenRaw == null ||
                        (fmt == ImageFormat.RAW_SENSOR && chosenFmt != ImageFormat.RAW_SENSOR) ||
                        (fmt == ImageFormat.RAW12 && chosenFmt == ImageFormat.RAW10) ||
                        (fmt == chosenFmt && mp > chosenRaw!!.width.toLong() * chosenRaw!!.height.toLong()))) {
                    chosenFmt = fmt
                    chosenRaw = sz
                }
            }
        }
        if (chosenRaw == null && hiResRaw != null) {
            chosenRaw = hiResRaw
            chosenFmt = RAW_FORMATS.firstOrNull {
                try { map.getOutputSizes(it)?.contains(hiResRaw) == true } catch (_: Exception) { false }
            } ?: ImageFormat.RAW10
        }
        val raw10SupportedAtRawSize = chosenRaw != null && try {
            map.getOutputSizes(ImageFormat.RAW10)?.contains(chosenRaw) == true
        } catch (_: Exception) { false }

        val stSizes = map.getOutputSizes(SurfaceTexture::class.java)
            ?: map.getOutputSizes(ImageFormat.YUV_420_888)
            ?: emptyArray()
        val rawAspect = chosenRaw?.let { it.width.toDouble() / it.height.coerceAtLeast(1).toDouble() } ?: (4.0 / 3.0)
        val matchedAspect = stSizes.filter {
            kotlin.math.abs(it.width.toDouble() / it.height.coerceAtLeast(1).toDouble() - rawAspect) <= 0.025
        }.ifEmpty { stSizes.toList() }
        // Cap idle 30fps preview to display short side (>=1080 -> 1440x1080, 1.5K -> 1600x1200, 2K -> 1920x1440):
        // cuts ISP/UBWC/Adreno idle pixel work with sharp 1:1 display quality!
        val capH30 = when {
            displayShortSidePx <= 1120 -> 1080
            displayShortSidePx <= 1280 -> 1200
            else -> 1440
        }
        val capW30 = ((capH30 * 4) / 3).coerceIn(1440, 1920)
        val capArea30 = capW30.toLong() * capH30.toLong() + 80_000L
        val prevSize30 = matchedAspect.filter { sz ->
            sz.width in 1280..capW30 && sz.height in 960..capH30 &&
                sz.width.toLong() * sz.height.toLong() <= capArea30 &&
                try { map.getOutputMinFrameDuration(SurfaceTexture::class.java, sz).let { it == 0L || it <= 33_333_333L } }
                catch (_: Exception) { true }
        }.maxByOrNull { it.width.toLong() * it.height.toLong() }
            ?: matchedAspect.filter { it.width in 1000..capW30 && it.height in 700..capH30 }.maxByOrNull { it.width.toLong() * it.height.toLong() }
            ?: matchedAspect.minByOrNull { kotlin.math.abs(it.width - capW30) }
            ?: Size(1440, 1080)
        val prev30Area = prevSize30.width.toLong() * prevSize30.height.toLong()
        val capArea60 = minOf(capArea30, prev30Area)
        val prevSize60 = matchedAspect.filter { sz ->
            sz.width in 1280..capW30 && sz.height in 960..capH30 &&
                sz.width.toLong() * sz.height.toLong() <= capArea60 &&
                try { map.getOutputMinFrameDuration(SurfaceTexture::class.java, sz).let { it == 0L || it <= 16_666_667L } }
                catch (_: Exception) { true }
        }.maxByOrNull { it.width.toLong() * it.height.toLong() }
            ?: matchedAspect.filter {
                it.width in 1280..capW30 && it.height in 960..capH30 &&
                    it.width.toLong() * it.height.toLong() <= capArea60
            }.maxByOrNull { it.width.toLong() * it.height.toLong() }
            ?: matchedAspect.minByOrNull { kotlin.math.abs(it.width * it.height - prev30Area.toInt()) }
            ?: prevSize30
        val safeAreaCap = minOf(1440L * 1080L, prevSize60.width.toLong() * prevSize60.height.toLong())
        val prevSizeSafe = matchedAspect.filter { it.width <= 1440 && it.height <= 1080 && it.width.toLong() * it.height.toLong() <= safeAreaCap }
            .maxByOrNull { it.width.toLong() * it.height.toLong() } ?: prevSize60

        var supportsP3Session = false
        val colorSpacesJson = if (buildJson) JSONArray() else null
        if (Build.VERSION.SDK_INT >= 34 && chosenFmt != -1) {
            try {
                val profiles = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_COLOR_SPACE_PROFILES)
                if (profiles != null) {
                    val privSpaces = profiles.getSupportedColorSpaces(ImageFormat.PRIVATE)
                    val rawSpaces = profiles.getSupportedColorSpaces(chosenFmt)
                    if (colorSpacesJson != null) {
                        privSpaces.forEach { colorSpacesJson.put("PRIV:${it.name}") }
                        rawSpaces.forEach { colorSpacesJson.put("RAW:${it.name}") }
                    }
                    supportsP3Session = privSpaces.contains(ColorSpace.Named.DISPLAY_P3) &&
                        (rawSpaces.isEmpty() || rawSpaces.contains(ColorSpace.Named.DISPLAY_P3))
                }
            } catch (_: Exception) {}
        }

        val sessionKeys = try { ch.availableSessionKeys.map { it.name } } catch (_: Exception) { emptyList() }
        val requestKeys = try { ch.availableCaptureRequestKeys.map { it.name } } catch (_: Exception) { emptyList() }
        val resultKeys = try { ch.availableCaptureResultKeys.map { it.name } } catch (_: Exception) { emptyList() }
        val hwHdrSessionKeys = sessionKeys.filter { HDR_KEY_REGEX.containsMatchIn(it) }.distinct()
        val hwSessionSet = hwHdrSessionKeys.toSet()
        val hwHdrRequestOnlyKeys = requestKeys.filter { HDR_KEY_REGEX.containsMatchIn(it) && it !in hwSessionSet }.distinct()
        val hwHdrResultKeys = resultKeys.filter { HDR_KEY_REGEX.containsMatchIn(it) }.distinct()
        val hasDcgKey = (hwHdrSessionKeys + hwHdrRequestOnlyKeys).any { it.contains("dcg", ignoreCase = true) }

        val chosenRawMp = chosenRaw?.let { it.width.toLong() * it.height.toLong() } ?: 0L
        var supportsUltraHighRes = false
        var pixelArrayMax: Size? = null
        var activeArrayMaxStr = "none"
        var maxResRawSize: Size? = null
        var maxResRawFormat = -1
        var maxResJpegSize: Size? = null
        val maxResRawReport = if (buildJson) JSONArray() else null
        val maxResJpegReport = if (buildJson) JSONArray() else null
        val hasSensorPixelModeKey = Build.VERSION.SDK_INT >= 31 && requestKeys.contains(CaptureRequest.SENSOR_PIXEL_MODE.name)
        if (Build.VERSION.SDK_INT >= 31) {
            val caps = try { ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) } catch (_: Exception) { null } ?: IntArray(0)
            supportsUltraHighRes = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)
            pixelArrayMax = try { ch.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE_MAXIMUM_RESOLUTION) } catch (_: Exception) { null }
            activeArrayMaxStr = if (buildJson) {
                try { ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE_MAXIMUM_RESOLUTION)?.toShortString() ?: "none" }
                catch (_: Exception) { "none" }
            } else "none"
            val mapMax = try { ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION) } catch (_: Exception) { null }
            if (mapMax != null) {
                for (fmt in RAW_FORMATS) {
                    val sizes = try { mapMax.getOutputSizes(fmt) } catch (_: Exception) { null } ?: continue
                    for (sz in sizes) {
                        val mp = sz.width.toLong() * sz.height.toLong()
                        if (maxResRawReport != null) {
                            val minDurNs = try { mapMax.getOutputMinFrameDuration(fmt, sz) } catch (_: Exception) { -1L }
                            val stallNs = try { mapMax.getOutputStallDuration(fmt, sz) } catch (_: Exception) { -1L }
                            maxResRawReport.put(JSONObject().apply {
                                put("format", "0x" + fmt.toString(16))
                                put("width", sz.width)
                                put("height", sz.height)
                                put("mp", String.format(Locale.US, "%.1f", mp / 1e6))
                                put("minFrameMs", if (minDurNs >= 0) minDurNs / 1e6 else -1.0)
                                put("stallMs", if (stallNs >= 0) stallNs / 1e6 else -1.0)
                            })
                        }
                        if (supportsUltraHighRes && mp > chosenRawMp &&
                            (maxResRawSize == null || mp > maxResRawSize!!.width.toLong() * maxResRawSize!!.height.toLong())) {
                            maxResRawSize = sz
                            maxResRawFormat = fmt
                        }
                    }
                }
                val jSizes = try { mapMax.getOutputSizes(ImageFormat.JPEG) } catch (_: Exception) { null } ?: emptyArray()
                for (sz in jSizes) {
                    val mp = sz.width.toLong() * sz.height.toLong()
                    maxResJpegReport?.put(JSONObject().apply {
                        put("width", sz.width); put("height", sz.height)
                        put("mp", String.format(Locale.US, "%.1f", mp / 1e6))
                    })
                    if (supportsUltraHighRes && (maxResJpegSize == null || mp > maxResJpegSize!!.width.toLong() * maxResJpegSize!!.height.toLong())) {
                        maxResJpegSize = sz
                    }
                }
            }
        }

        val physSize = try { ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) } catch (_: Exception) { null }
        val physSizeStr = physSize?.let { String.format(Locale.US, "%.2fx%.2f", it.width, it.height) } ?: "none"
        val prelimLabel = when {
            facing == CameraCharacteristics.LENS_FACING_FRONT -> "前置"
            focal < 3.0f -> "0.6×"
            focal > 11.0f -> "5×"
            else -> "1×"
        }
        val equivFocal35 = ProgramAeSolver.computeEquivFocal35mm(focal, physSize?.width ?: 0f, physSize?.height ?: 0f, prelimLabel)
        val maxAnalogIso = try {
            ch.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY) ?: minOf(isoRange?.upper ?: 6400, 1600)
        } catch (_: Exception) { minOf(isoRange?.upper ?: 6400, 1600) }
        val cleanIsoCap = minOf(maxAnalogIso, if (prelimLabel == "1×") 3200 else 1600).coerceAtLeast(isoRange?.lower ?: 50)
        val zoomRange = if (Build.VERSION.SDK_INT >= 30) {
            try { ch.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) } catch (_: Exception) { null }
        } else null
        val maxZoomRatio = (zoomRange?.upper ?: 1.0f).coerceAtLeast(1.0f)
        val iszIsSessionKey = sessionKeys.contains(keyIsz)
        val hasIszKey = iszIsSessionKey || requestKeys.contains(keyIsz)
        val hasIszResultKey = resultKeys.contains(keyIsz)
        val remosaicIsSessionKey = sessionKeys.contains(keyRemosaic)
        val hasRemosaicKey = remosaicIsSessionKey || requestKeys.contains(keyRemosaic)
        val hasRemosaicResultKey = resultKeys.contains(keyRemosaic)
        val idealRawIsSessionKey = sessionKeys.contains(keyIdealRaw)
        val hasIdealRawKey = idealRawIsSessionKey || requestKeys.contains(keyIdealRaw)
        val hasIdealRawResultKey = resultKeys.contains(keyIdealRaw)
        val allSessionKeySet = sessionKeys.toSet()
        val hasPixelModeResultKey = Build.VERSION.SDK_INT >= 31 && resultKeys.contains(CaptureResult.SENSOR_PIXEL_MODE.name)

        val json = if (buildJson) {
            buildCameraReportJson(
                id, ch, map, facing, focal, orient, cfa, hasOisData, hasHotMap, hasDcgKey,
                hwHdrSessionKeys, hwHdrRequestOnlyKeys, hwHdrResultKeys, sessionKeys, requestKeys, resultKeys,
                rawReport!!, hiResRaw, supportsUltraHighRes, hasSensorPixelModeKey, pixelArrayMax, activeArrayMaxStr,
                maxResRawSize, maxResRawFormat, maxResJpegSize, maxResRawReport!!, maxResJpegReport!!,
                stSizes, prevSize30, prevSize60, physSizeStr, equivFocal35, zoomRange, hasOisStab, oisStabModes,
                isoRange, maxAnalogIso, cleanIsoCap, expRange, hasIszKey, iszIsSessionKey,
                hasRemosaicKey, remosaicIsSessionKey, hasIdealRawKey, idealRawIsSessionKey, raw10SupportedAtRawSize,
                colorSpacesJson!!, supportsP3Session
            )
        } else null

        val lens = if (chosenRaw != null && chosenFmt != -1) {
            LensInfo(
                logicalId = id, physicalId = null, label = prelimLabel, facing = facing, focalMm = focal,
                rawFormat = chosenFmt, nativeRawFormat = chosenFmt,
                raw10SupportedAtRawSize = raw10SupportedAtRawSize, rawSize = chosenRaw!!, hiResRawSize = hiResRaw,
                previewSize = prevSize30, previewSize30 = prevSize30, previewSize60 = prevSize60,
                previewSizeSafe = prevSizeSafe, sensorOrientation = orient, cfaPattern = cfa,
                supportsHdrDcg = hasDcgKey, supportsOisData = hasOisData, supportsHotPixelMap = hasHotMap,
                minExposureNs = expRange?.lower ?: 100_000L, maxExposureNs = expRange?.upper ?: 1_000_000_000L,
                minIso = isoRange?.lower ?: 50, maxIso = isoRange?.upper ?: 6400,
                evStepSize = evStepFloat, evMinStep = evRange?.lower ?: -6, evMaxStep = evRange?.upper ?: 6,
                supportsPostRawBoost = boostRange != null && boostRange.upper > boostRange.lower,
                minPostRawBoost = boostRange?.lower ?: 100, maxPostRawBoost = boostRange?.upper ?: 100,
                supportsZsl = hasZsl, supportsOisStab = hasOisStab,
                supportsFaceDetect = hasFaceDetect, supportsFaceDetectSimple = hasFaceDetectSimple,
                supportsFaceDetectFull = hasFaceDetectFull,
                isPhysicalDirect = ch.physicalCameraIds.isEmpty(),
                hwHdrSessionKeys = hwHdrSessionKeys, hwHdrRequestOnlyKeys = hwHdrRequestOnlyKeys,
                hwHdrResultKeys = hwHdrResultKeys, supportsP3Session = supportsP3Session,
                supportsUltraHighRes = supportsUltraHighRes, pixelArrayMax = pixelArrayMax,
                maxResRawSize = maxResRawSize, maxResRawFormat = maxResRawFormat, maxResJpegSize = maxResJpegSize,
                physicalSizeMm = physSizeStr, equivFocal35mm = equivFocal35, maxAnalogIso = maxAnalogIso,
                cleanIsoCap = cleanIsoCap, maxZoomRatio = maxZoomRatio,
                hasIszKey = hasIszKey, iszIsSessionKey = iszIsSessionKey, hasIszResultKey = hasIszResultKey,
                hasRemosaicKey = hasRemosaicKey, remosaicIsSessionKey = remosaicIsSessionKey,
                hasRemosaicResultKey = hasRemosaicResultKey,
                hasIdealRawKey = hasIdealRawKey, idealRawIsSessionKey = idealRawIsSessionKey,
                hasIdealRawResultKey = hasIdealRawResultKey,
                allSessionKeys = allSessionKeySet,
                hasPixelModeResultKey = hasPixelModeResultKey,
                timestampIsRealtime = ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME,
                maxAeRegions = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0,
                maxAfRegions = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0,
                supportsAf = (ch.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
                    ?.any { it != CaptureRequest.CONTROL_AF_MODE_OFF }
                    ?: ((ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0) > 0)),
                supportsEdgeModeOff = (ch.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0))
                    .contains(CaptureRequest.EDGE_MODE_OFF)
            )
        } else null
        return lens to json
    }

    private fun buildCameraReportJson(
        id: String, ch: CameraCharacteristics,
        map: android.hardware.camera2.params.StreamConfigurationMap,
        facing: Int, focal: Float, orient: Int, cfa: Int,
        hasOisData: Boolean, hasHotMap: Boolean, hasDcgKey: Boolean,
        hwHdrSessionKeys: List<String>, hwHdrRequestOnlyKeys: List<String>, hwHdrResultKeys: List<String>,
        sessionKeys: List<String>, requestKeys: List<String>, resultKeys: List<String>,
        rawReport: JSONArray, hiResRaw: Size?, supportsUltraHighRes: Boolean, hasSensorPixelModeKey: Boolean,
        pixelArrayMax: Size?, activeArrayMaxStr: String, maxResRawSize: Size?, maxResRawFormat: Int,
        maxResJpegSize: Size?, maxResRawReport: JSONArray, maxResJpegReport: JSONArray,
        stSizes: Array<Size>, prevSize30: Size, prevSize60: Size, physSizeStr: String,
        equivFocal35: Float, zoomRange: android.util.Range<Float>?, hasOisStab: Boolean, oisStabModes: IntArray,
        isoRange: android.util.Range<Int>?, maxAnalogIso: Int, cleanIsoCap: Int,
        expRange: android.util.Range<Long>?, hasIszKey: Boolean, iszIsSessionKey: Boolean,
        hasRemosaicKey: Boolean, remosaicIsSessionKey: Boolean,
        hasIdealRawKey: Boolean, idealRawIsSessionKey: Boolean, raw10SupportedAtRawSize: Boolean,
        colorSpacesJson: JSONArray, supportsP3Session: Boolean
    ): JSONObject {
        val hasLoficKey = (hwHdrSessionKeys + hwHdrRequestOnlyKeys).any { it.contains("lofic", ignoreCase = true) }
        val drcResultKeys = resultKeys.filter { DRC_KEY_REGEX.containsMatchIn(it) }.distinct()
        val vendorHdrChars = JSONObject()
        UiDispatch.safeCall(TAG, "vendorHdrChars") {
            for (k in ch.keys) {
                if (VENDOR_CHAR_REGEX.containsMatchIn(k.name)) {
                    vendorHdrChars.put(k.name, stringifyMeta(try { ch.get(k) } catch (_: Exception) { "<err>" }))
                }
            }
        }
        val hwStateJson = JSONObject()
        (hwHdrSessionKeys + hwHdrRequestOnlyKeys).distinct().forEach {
            hwStateJson.put(it, hwStateProvider(id, it) ?: "UNPROBED")
        }
        val vendorRemosaicKeys = JSONArray()
        val vendorRemosaicChars = JSONObject()
        UiDispatch.safeCall(TAG, "vendorRemosaicChars") {
            val allKeyNames = LinkedHashSet<String>()
            ch.keys.forEach { k ->
                if (REMOSAIC_REGEX.containsMatchIn(k.name)) {
                    allKeyNames.add("CHAR:${k.name}")
                    vendorRemosaicChars.put(k.name, stringifyMeta(try { ch.get(k) } catch (_: Exception) { "<err>" }))
                }
            }
            sessionKeys.forEach { if (REMOSAIC_REGEX.containsMatchIn(it)) allKeyNames.add("SES:$it") }
            requestKeys.forEach { if (REMOSAIC_REGEX.containsMatchIn(it)) allKeyNames.add("REQ:$it") }
            resultKeys.forEach { if (REMOSAIC_REGEX.containsMatchIn(it)) allKeyNames.add("RES:$it") }
            allKeyNames.forEach { vendorRemosaicKeys.put(it) }
        }
        val binningFactorStr = if (Build.VERSION.SDK_INT >= 35) {
            try { ch.get(CameraCharacteristics.SENSOR_INFO_BINNING_FACTOR)?.toString() ?: "none" } catch (_: Exception) { "none" }
        } else "api<35"
        val maxFrameDurNs = try { ch.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION) ?: -1L } catch (_: Exception) { -1L }
        val activeArrStr = try { ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.toShortString() ?: "none" } catch (_: Exception) { "none" }

        return JSONObject().apply {
            put("id", id)
            put("facing", if (facing == CameraCharacteristics.LENS_FACING_FRONT) "front" else "back")
            put("focalMm", focal.toDouble())
            put("sensorOrientation", orient)
            put("cfaPattern", cfa)
            put("hasOisData", hasOisData)
            put("hasHotPixelMap", hasHotMap)
            put("hasDcgSessionKey", hasDcgKey)
            put("hasLoficSessionKey", hasLoficKey)
            put("hwHdrSessionKeys", JSONArray(hwHdrSessionKeys))
            put("hwHdrRequestOnlyKeys", JSONArray(hwHdrRequestOnlyKeys))
            put("hwHdrResultKeys", JSONArray(hwHdrResultKeys))
            put("drcResultKeys", JSONArray(drcResultKeys))
            put("allSessionKeys", JSONArray(sessionKeys))
            put("vendorHdrCharacteristics", vendorHdrChars)
            put("hwHdrState", hwStateJson)
            put("hasForwardMatrix1", ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1) != null)
            put("hasForwardMatrix2", ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2) != null)
            put("illuminant1", ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: -1)
            put("illuminant2", ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt() ?: -1)
            put("colorMatrix1", RadiometryBuilder.csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)))
            put("colorMatrix2", RadiometryBuilder.csfToArray(ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)))
            ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1)?.let { put("forwardMatrix1", RadiometryBuilder.csfToArray(it)) }
            ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2)?.let { put("forwardMatrix2", RadiometryBuilder.csfToArray(it)) }
            ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)?.let { put("calibrationTransform1", RadiometryBuilder.csfToArray(it)) }
            ch.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2)?.let { put("calibrationTransform2", RadiometryBuilder.csfToArray(it)) }
            ch.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { blp ->
                put("blackLevelPattern", JSONArray(listOf(
                    blp.getOffsetForIndex(0, 0), blp.getOffsetForIndex(1, 0),
                    blp.getOffsetForIndex(0, 1), blp.getOffsetForIndex(1, 1)
                )))
            }
            ch.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.let { put("whiteLevel", it) }
            ch.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.let { r ->
                put("fpsRanges", JSONArray(r.map { "[${it.lower},${it.upper}]" }))
            }
            val intrArr = ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            val distArr = if (Build.VERSION.SDK_INT >= 28) ch.get(CameraCharacteristics.LENS_DISTORTION) else null
            put("hasIntrinsic", intrArr != null)
            put("hasDistortion", distArr != null)
            intrArr?.let { arr -> put("intrinsicCalibration", JSONArray().apply { arr.forEach { put(it.toDouble()) } }) }
            distArr?.let { arr -> put("lensDistortion", JSONArray().apply { arr.forEach { put(it.toDouble()) } }) }
            put("rawStreams", rawReport)
            put("hiResAvailable", hiResRaw?.toString() ?: "none")
            put("supportsUltraHighRes", supportsUltraHighRes)
            put("hasSensorPixelModeKey", hasSensorPixelModeKey)
            put("binningFactor", binningFactorStr)
            put("pixelArrayDefault", ch.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.toString() ?: "none")
            put("pixelArrayMax", pixelArrayMax?.toString() ?: "none")
            put("activeArrayMax", activeArrayMaxStr)
            put("maxResRawAvailable", maxResRawSize?.toString() ?: "none")
            put("maxResRawFormat", if (maxResRawFormat != -1) "0x" + maxResRawFormat.toString(16) else "none")
            put("maxResJpegAvailable", maxResJpegSize?.toString() ?: "none")
            put("maxResRawStreams", maxResRawReport)
            put("maxResJpegStreams", maxResJpegReport)
            put("vendorRemosaicKeys", vendorRemosaicKeys)
            put("vendorRemosaicChars", vendorRemosaicChars)
            put("previewSelected", "${prevSize30.width}x${prevSize30.height}")
            put("previewFallback60", "${prevSize60.width}x${prevSize60.height}")
            put("previewSizesAll", JSONArray(stSizes.sortedByDescending { it.width.toLong() * it.height.toLong() }.take(24).map { "${it.width}x${it.height}" }))
            put("yuvSizesTop", JSONArray((try { map.getOutputSizes(ImageFormat.YUV_420_888) } catch (_: Exception) { null } ?: emptyArray()).sortedByDescending { it.width.toLong() * it.height.toLong() }.take(8).map { "${it.width}x${it.height}" }))
            put("jpegSizesTop", JSONArray((try { map.getOutputSizes(ImageFormat.JPEG) } catch (_: Exception) { null } ?: emptyArray()).sortedByDescending { it.width.toLong() * it.height.toLong() }.take(8).map { "${it.width}x${it.height}" }))
            put("sensorPhysicalSizeMm", physSizeStr)
            put("equivFocal35mm", String.format(Locale.US, "%.1f", equivFocal35))
            put("activeArraySize", activeArrStr)
            put("zoomRatioRange", zoomRange?.let { "[${it.lower},${it.upper}]" } ?: "none")
            put("supportsOisStab", hasOisStab)
            put("oisStabModes", JSONArray(oisStabModes.toList()))
            put("isoRange", isoRange?.let { "[${it.lower},${it.upper}]" } ?: "none")
            put("maxAnalogIso", maxAnalogIso)
            put("cleanIsoCap", cleanIsoCap)
            put("maxAeRegions", ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0)
            put("pipelineMaxDepth", ch.get(CameraCharacteristics.REQUEST_PIPELINE_MAX_DEPTH)?.toInt() ?: -1)
            put("exposureRangeNs", expRange?.let { "[${it.lower},${it.upper}]" } ?: "none")
            put("maxFrameDurationNs", maxFrameDurNs)
            put("hasIszKey", hasIszKey)
            put("iszIsSessionKey", iszIsSessionKey)
            put("hasRemosaicKey", hasRemosaicKey)
            put("remosaicIsSessionKey", remosaicIsSessionKey)
            put("hasIdealRawKey", hasIdealRawKey)
            put("idealRawIsSessionKey", idealRawIsSessionKey)
            put("raw10SupportedAtRawSize", raw10SupportedAtRawSize)
            put("vlabState", JSONObject().apply {
                if (hasIszKey) put(keyIsz, vlabStateProvider(id, keyIsz) ?: "UNPROBED")
                if (hasRemosaicKey) put(keyRemosaic, vlabStateProvider(id, keyRemosaic) ?: "UNPROBED")
                if (hasIdealRawKey) put(keyIdealRaw, vlabStateProvider(id, keyIdealRaw) ?: "UNPROBED")
            })
            put("colorSpaceProfiles", colorSpacesJson)
            put("supportsP3Session", supportsP3Session)
            put("physicalIds", JSONArray(ch.physicalCameraIds.toList()))
        }
    }

    private fun deduplicateLenses(candidates: List<LensInfo>): List<LensInfo> {
        val backBuckets = LinkedHashMap<String, LensInfo>()
        val backSiblingMaxRes = LinkedHashMap<String, Size>()
        var bestFront: LensInfo? = null
        var frontSiblingMaxRes: Size? = null
        fun score(l: LensInfo): Long {
            val mp = l.rawSize.width.toLong() * l.rawSize.height.toLong()
            val safeCapBonus = if (mp <= 16_000_000L) 10_000_000_000L else 0L
            val fmtBonus = when (l.rawFormat) {
                ImageFormat.RAW_SENSOR -> 3_000_000_000L
                ImageFormat.RAW12 -> 2_000_000_000L
                ImageFormat.RAW10 -> 1_000_000_000L
                else -> 0L
            }
            return safeCapBonus + fmtBonus +
                (if (l.isPhysicalDirect) 500_000_000L else 0L) +
                (if (l.supportsOisData) 100_000_000L else 0L) + mp
        }
        fun pickLarger(a: Size?, b: Size?): Size? {
            if (a == null) return b
            if (b == null) return a
            return if (b.width.toLong() * b.height.toLong() > a.width.toLong() * a.height.toLong()) b else a
        }
        for (l in candidates) {
            if (l.facing == CameraCharacteristics.LENS_FACING_FRONT) {
                pickLarger(frontSiblingMaxRes, l.maxResRawSize)?.let { frontSiblingMaxRes = it }
                if (bestFront == null || score(l) > score(bestFront!!)) bestFront = l
            } else {
                pickLarger(backSiblingMaxRes[l.label], l.maxResRawSize)?.let { backSiblingMaxRes[l.label] = it }
                val cur = backBuckets[l.label]
                if (cur == null || score(l) > score(cur)) backBuckets[l.label] = l
            }
        }
        val sortedBack = backBuckets.values.map { l ->
            val sib = backSiblingMaxRes[l.label]
            if (sib != null && l.maxResRawSize == null) l.copy(siblingMaxResRawSize = sib) else l
        }.sortedBy { it.focalMm }
        val finalFront = bestFront?.let { f ->
            if (frontSiblingMaxRes != null && f.maxResRawSize == null) f.copy(siblingMaxResRawSize = frontSiblingMaxRes) else f
        }
        return if (finalFront != null) sortedBack + finalFront else sortedBack
    }
}
