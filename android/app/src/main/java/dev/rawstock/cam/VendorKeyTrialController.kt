package dev.rawstock.cam

import android.content.Context
import android.content.SharedPreferences
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import android.util.Log
import org.json.JSONObject

internal enum class TrialBucket { HW_HDR, VLAB }

internal data class VendorTrial(
    val bucket: TrialBucket,
    val camId: String,
    val keyName: String,
    val kind: String, // "LOFIC" | "DCG" | "ISZ" | "REMOSAIC"
    val isSessionKey: Boolean,
    val apply: (CaptureRequest.Builder) -> Unit,
    val valueClass: Class<*>,
    val trial: Boolean,
    val requiredFrames: Int,
    val rejectFalseReadback: Boolean
)

/**
 * Unified crash-safe vendor key trial state machine for BOTH hardware HDR (`rawstock_hwhdr`)
 * and vendor lab keys (`rawstock_vlab`). Preserves existing pref file & key format
 * `${fpHash}|${camId}|${keyName}` for backward compatibility with existing installs.
 */
internal class VendorKeyTrialController(context: Context) {
    companion object {
        private const val TAG = "RawstockVendorTrial"
        const val HW_HDR_PREFS = "rawstock_hwhdr"
        const val VLAB_PREFS = "rawstock_vlab"
        const val BITDEPTH_PREFS = "rawstock_bitdepth"
        const val DEFAULT_BITDEPTH_KEY = "_default_raw"
        private const val KEY_APP_VER_CODE = "trial_app_ver_code"
        private const val KEY_ISZ_SUFFIX = "|org.codeaurora.qcamera3.sessionParameters.EnableInsensorZoom"
        private const val KEY_IDEAL_RAW_SUFFIX = "|org.codeaurora.qcamera3.sessionParameters.EnableIdealRAW"
        const val HW_HDR_FRAMES = 10
        const val VLAB_FRAMES = 12
    }

    private val hwPrefs: SharedPreferences = context.getSharedPreferences(HW_HDR_PREFS, Context.MODE_PRIVATE)
    private val vlabPrefs: SharedPreferences = context.getSharedPreferences(VLAB_PREFS, Context.MODE_PRIVATE)
    // Dedicated persistent store for observed >10-bit RAW hardware evidence,
    // strictly isolated from HW_HDR/VLAB trial resets so `resetBucket(HW_HDR)` NEVER wipes >10-bit lockouts!
    private val bitDepthPrefs: SharedPreferences = context.getSharedPreferences(BITDEPTH_PREFS, Context.MODE_PRIVATE)
    private val fpPrefix = "${Build.FINGERPRINT.hashCode()}|"
    private val cacheLock = Any()
    private val setterCache = HashMap<String, Pair<Class<*>, (CaptureRequest.Builder) -> Unit>?>()
    private val maxObservedCodes = java.util.concurrent.ConcurrentHashMap<String, Int>()
    private val baselineDynWlByCam = java.util.concurrent.ConcurrentHashMap<String, Int>()
    private val baselineDynBlByCam = java.util.concurrent.ConcurrentHashMap<String, FloatArray>()
    private val fallbackNotified: MutableSet<String> = java.util.Collections.synchronizedSet(HashSet())

    @Volatile var activeHwHdr: VendorTrial? = null
    @Volatile var activeIsz: VendorTrial? = null
    @Volatile var activeRemosaic: VendorTrial? = null
    @Volatile var activeIdealRaw: VendorTrial? = null
    @Volatile var vlabTrialActive: VendorTrial? = null

    private var hwFrames = 0
    private var hwFailures = 0
    private var vlabFrames = 0
    private var vlabFailures = 0

    init {
        val appVerCode = try {
            val pi = context.packageManager.getPackageInfo(context.packageName, 0)
            if (Build.VERSION.SDK_INT >= 28) pi.longVersionCode else @Suppress("DEPRECATION") pi.versionCode.toLong()
        } catch (_: Throwable) {
            0L
        }
        val engineCrash = BootCrashGuard.wasLastBootEngineCrash(context)
        migrateLegacyMaxCodesToBitDepthStore()
        recoverStaleTrying(hwPrefs, appVerCode, engineCrash)
        recoverStaleTrying(vlabPrefs, appVerCode, engineCrash)
    }

    private fun migrateLegacyMaxCodesToBitDepthStore() {
        UiDispatch.safeCall(TAG, "migrateMaxCodes") {
            val legacy = hwPrefs.all.filter { (k, v) -> k.startsWith("maxcode|") && v is Int && v > 0 }
            if (legacy.isEmpty()) return@safeCall
            val bdEd = bitDepthPrefs.edit()
            val hwEd = hwPrefs.edit()
            for ((k, v) in legacy) {
                val code = v as Int
                val prev = bitDepthPrefs.getInt(k, 0)
                if (code > prev) bdEd.putInt(k, code)
                hwEd.remove(k)
            }
            bdEd.commit()
            hwEd.apply()
        }
    }

    private fun prefsOf(bucket: TrialBucket): SharedPreferences =
        if (bucket == TrialBucket.HW_HDR) hwPrefs else vlabPrefs

    private fun keyOf(camId: String, keyName: String): String = "$fpPrefix$camId|$keyName"

    fun getState(bucket: TrialBucket, camId: String, keyName: String): String? =
        prefsOf(bucket).getString(keyOf(camId, keyName), null)

    fun setStateCommit(bucket: TrialBucket, camId: String, keyName: String, state: String) {
        prefsOf(bucket).edit().putString(keyOf(camId, keyName), state).commit()
    }

    fun markTrying(trial: VendorTrial) {
        setStateCommit(trial.bucket, trial.camId, trial.keyName, "TRYING")
    }

    fun clearTryingIfPending(trial: VendorTrial?) {
        if (trial == null || !trial.trial) return
        val k = keyOf(trial.camId, trial.keyName)
        val p = prefsOf(trial.bucket)
        if (p.getString(k, null) == "TRYING") {
            p.edit().remove(k).commit()
        }
    }

    fun clearAllPendingTrials() {
        clearTryingIfPending(activeHwHdr)
        clearTryingIfPending(vlabTrialActive)
        activeHwHdr = null
        activeIsz = null
        activeRemosaic = null
        activeIdealRaw = null
        vlabTrialActive = null
        resetCounters()
    }

    fun resetCounters() {
        hwFrames = 0
        hwFailures = 0
        vlabFrames = 0
        vlabFailures = 0
    }

    fun markFailed(trial: VendorTrial, reason: String) {
        setStateCommit(trial.bucket, trial.camId, trial.keyName, "FAILED:$reason")
        if (trial.bucket == TrialBucket.HW_HDR) {
            if (activeHwHdr?.keyName == trial.keyName) activeHwHdr = null
        } else {
            if (vlabTrialActive?.keyName == trial.keyName) vlabTrialActive = null
            if (trial.kind == "ISZ" && activeIsz?.keyName == trial.keyName) activeIsz = null
            if (trial.kind == "REMOSAIC" && activeRemosaic?.keyName == trial.keyName) activeRemosaic = null
            if (trial.kind == "IDEAL_RAW" && activeIdealRaw?.keyName == trial.keyName) activeIdealRaw = null
        }
    }

    fun recordObservedMaxCode(camId: String, keyName: String, maxCode: Int) {
        if (maxCode <= 0) return
        val k = keyOf(camId, keyName)
        val prev = maxObservedCodes[k] ?: bitDepthPrefs.getInt("maxcode|$k", 0)
        if (maxCode > prev) {
            maxObservedCodes[k] = maxCode
            bitDepthPrefs.edit().putInt("maxcode|$k", maxCode).apply()
        }
    }

    fun observedGt10Bit(camId: String, keyName: String, baselineWhiteLevel: Int = 1023): Boolean {
        val k = keyOf(camId, keyName)
        val cached = maxObservedCodes[k] ?: bitDepthPrefs.getInt("maxcode|$k", 0).also { maxObservedCodes[k] = it }
        return cached > maxOf(1023, baselineWhiteLevel)
    }

    /**
     * Lens-wide >10-bit RAW guard covering default captures (`DEFAULT_BITDEPTH_KEY`), active/historical
     * HW_HDR keys, and IdealRAW trials. Stored in isolated `BITDEPTH_PREFS` so resetting HW_HDR or
     * VLAB trial caches NEVER erases proven >10-bit hardware evidence.
     */
    fun observedGt10BitForLens(camId: String, baselineWhiteLevel: Int = 1023): Boolean {
        val threshold = maxOf(1023, baselineWhiteLevel)
        val memPrefix = "$fpPrefix$camId|"
        for ((k, v) in maxObservedCodes) {
            if (k.startsWith(memPrefix) && v > threshold) return true
        }
        val prefPrefix = "maxcode|$memPrefix"
        for (store in arrayOf(bitDepthPrefs, hwPrefs)) {
            for ((k, v) in store.all) {
                if (k.startsWith(prefPrefix) && v is Int && v > threshold) {
                    maxObservedCodes[k.removePrefix("maxcode|")] = v
                    return true
                }
            }
        }
        return false
    }

    /** Records non-trial radiometric baseline (`dynWl`, `dynBl`) for fail-closed IdealRAW delta checks. */
    fun recordDefaultRadiometryBaseline(camId: String, dynWl: Int?, dynBl: FloatArray?) {
        if (dynWl != null && dynWl > 0) baselineDynWlByCam[camId] = dynWl
        if (dynBl != null && dynBl.size >= 4 && (0..3).all { dynBl[it].isFinite() && dynBl[it] >= 0f }) {
            baselineDynBlByCam[camId] = dynBl.copyOf(4)
        }
    }

    /** Returns true if opening [lens] with [policy] will enter an unverified HW_HDR trial. */
    fun hasPendingHwHdrTrial(lens: LensInfo, policy: Int): Boolean {
        if (policy == 2) return false
        val allKeys = (lens.hwHdrSessionKeys + lens.hwHdrRequestOnlyKeys).distinct()
        if (allKeys.isEmpty()) return false
        val lofic = allKeys.filter { it.contains("lofic", ignoreCase = true) }
        val dcg = allKeys.filter { it.contains("dcg", ignoreCase = true) && !it.contains("lofic", ignoreCase = true) }
        val ordered = if (policy == 1) dcg + lofic else lofic + dcg
        for (keyName in ordered) {
            val st = getState(TrialBucket.HW_HDR, lens.logicalId, keyName)
            if (st != null && st.startsWith("FAILED")) continue
            return !(st != null && st.startsWith("OK"))
        }
        return false
    }

    fun resetBucket(bucket: TrialBucket, keysToUncache: List<String> = emptyList()) {
        prefsOf(bucket).edit().clear().commit()
        synchronized(cacheLock) {
            if (bucket == TrialBucket.HW_HDR) {
                setterCache.clear()
                // Never clear `maxObservedCodes` / `bitDepthPrefs` on HW_HDR probe reset.
            } else {
                keysToUncache.forEach { k -> setterCache.keys.removeAll { it.endsWith("|$k") } }
            }
        }
        val tagPrefix = if (bucket == TrialBucket.HW_HDR) "HW|" else "VL|"
        synchronized(fallbackNotified) {
            fallbackNotified.removeAll { it.startsWith(tagPrefix) }
        }
    }

    fun clearNotified(bucket: TrialBucket) {
        val tagPrefix = if (bucket == TrialBucket.HW_HDR) "HW|" else "VL|"
        synchronized(fallbackNotified) {
            fallbackNotified.removeAll { it.startsWith(tagPrefix) }
        }
    }

    fun summaryJson(bucket: TrialBucket): JSONObject {
        val out = JSONObject()
        for ((k, v) in prefsOf(bucket).all) {
            if (k.startsWith(fpPrefix)) {
                out.put(k.removePrefix(fpPrefix), v?.toString() ?: "")
            }
        }
        return out
    }

    @Suppress("UNCHECKED_CAST")
    fun resolveSetter(
        dev: CameraDevice,
        camId: String,
        keyName: String
    ): Pair<Class<*>, (CaptureRequest.Builder) -> Unit>? {
        val cacheKey = "$camId|$keyName"
        synchronized(cacheLock) {
            if (setterCache.containsKey(cacheKey)) return setterCache[cacheKey]
        }
        val probe = try {
            dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        } catch (e: Exception) {
            Log.w(TAG, "resolveSetter($cacheKey) preview template failed: ${e.message}")
            return null
        }
        val candidates: List<Pair<Class<*>, Any>> = listOf(
            Int::class.javaObjectType to 1,
            Byte::class.javaObjectType to 1.toByte(),
            Boolean::class.javaObjectType to true,
            IntArray::class.java to intArrayOf(1),
            ByteArray::class.java to byteArrayOf(1)
        )
        for ((cls, value) in candidates) {
            try {
                val key = CaptureRequest.Key(keyName, cls as Class<Any>)
                probe.set(key, value)
                val res = cls to { b: CaptureRequest.Builder -> b.set(key, value) }
                synchronized(cacheLock) { setterCache[cacheKey] = res }
                return res
            } catch (_: Exception) {
                // Expected while probing vendor key storage type.
            }
        }
        synchronized(cacheLock) { setterCache[cacheKey] = null }
        return null
    }

    fun selectHwHdr(
        dev: CameraDevice,
        lens: LensInfo,
        policy: Int,
        onAllFailed: (String) -> Unit
    ): VendorTrial? {
        if (policy == 2) return null
        val sessionSet = lens.hwHdrSessionKeys.toSet()
        val allKeys = (lens.hwHdrSessionKeys + lens.hwHdrRequestOnlyKeys).distinct()
        if (allKeys.isEmpty()) return null
        val lofic = allKeys.filter { it.contains("lofic", ignoreCase = true) }
        val dcg = allKeys.filter { it.contains("dcg", ignoreCase = true) && !it.contains("lofic", ignoreCase = true) }
        val ordered = if (policy == 1) dcg + lofic else lofic + dcg

        var hadFailed = false
        for (keyName in ordered) {
            val st = getState(TrialBucket.HW_HDR, lens.logicalId, keyName)
            if (st != null && st.startsWith("FAILED")) {
                hadFailed = true
                continue
            }
            val resolved = resolveSetter(dev, lens.logicalId, keyName)
            if (resolved == null) {
                setStateCommit(TrialBucket.HW_HDR, lens.logicalId, keyName, "FAILED:type")
                hadFailed = true
                continue
            }
            val (cls, setter) = resolved
            val isOk = st != null && st.startsWith("OK")
            return VendorTrial(
                bucket = TrialBucket.HW_HDR,
                camId = lens.logicalId,
                keyName = keyName,
                kind = if (keyName.contains("lofic", ignoreCase = true)) "LOFIC" else "DCG",
                isSessionKey = keyName in sessionSet,
                apply = setter,
                valueClass = cls,
                trial = !isOk,
                requiredFrames = HW_HDR_FRAMES,
                rejectFalseReadback = true
            )
        }
        if (hadFailed && fallbackNotified.add("HW|${lens.logicalId}")) {
            onAllFailed("${lens.label} 无可用传感器硬件 HDR，使用多帧 HDR+")
        }
        return null
    }

    fun selectVlab(
        dev: CameraDevice,
        lens: LensInfo,
        keyName: String,
        kind: String,
        hasKey: Boolean,
        isSessionKey: Boolean,
        enabled: Boolean,
        allowTrial: Boolean,
        onTypeMismatch: (String) -> Unit
    ): VendorTrial? {
        if (!enabled || !hasKey || lens.facing != CameraCharacteristics.LENS_FACING_BACK) return null
        val st = getState(TrialBucket.VLAB, lens.logicalId, keyName)
        if (st != null && st.startsWith("FAILED")) return null
        val isOk = when (kind) {
            "ISZ" -> st != null && st.startsWith("OK_RB(")
            "IDEAL_RAW" -> st != null && (st.startsWith("OK_RB(") || st.startsWith("OK_DELTA("))
            else -> st != null && st.startsWith("OK")
        }
        if (!isOk && !allowTrial) return null
        val resolved = resolveSetter(dev, lens.logicalId, keyName)
        if (resolved == null) {
            setStateCommit(TrialBucket.VLAB, lens.logicalId, keyName, "FAILED:type")
            if (fallbackNotified.add("VL|${lens.logicalId}|$kind")) {
                onTypeMismatch("${lens.label} $kind 类型不匹配，已回退")
            }
            return null
        }
        val (cls, setter) = resolved
        return VendorTrial(
            bucket = TrialBucket.VLAB,
            camId = lens.logicalId,
            keyName = keyName,
            kind = kind,
            isSessionKey = isSessionKey,
            apply = setter,
            valueClass = cls,
            trial = !isOk,
            requiredFrames = VLAB_FRAMES,
            rejectFalseReadback = false
        )
    }

    enum class FrameOutcome { IGNORED, PENDING, PASSED, FAILED_READBACK }

    data class EvalResult(val outcome: FrameOutcome, val stateStr: String = "", val extraInfo: String = "")

    fun onFrameCompleted(
        trial: VendorTrial,
        lens: LensInfo,
        res: TotalCaptureResult,
        ch: CameraCharacteristics? = null
    ): EvalResult {
        if (!trial.trial || trial.camId != lens.logicalId) return EvalResult(FrameOutcome.IGNORED)
        val count = if (trial.bucket == TrialBucket.HW_HDR) ++hwFrames else ++vlabFrames
        if (count < trial.requiredFrames) return EvalResult(FrameOutcome.PENDING)

        return if (trial.rejectFalseReadback) {
            val rb = if (lens.hwHdrResultKeys.contains(trial.keyName)) readBackBool(res, trial) else null
            if (rb == false) {
                EvalResult(FrameOutcome.FAILED_READBACK, "ignored")
            } else {
                val stateStr = if (rb == true) "OK_READBACK:${trial.valueClass.simpleName}" else "OK:${trial.valueClass.simpleName}"
                setStateCommit(trial.bucket, trial.camId, trial.keyName, stateStr)
                activeHwHdr = trial.copy(trial = false)
                EvalResult(FrameOutcome.PASSED, stateStr, if (rb == true) "（回读确认）" else "")
            }
        } else {
            val rbStr = readBackVendorResult(res, trial.keyName, trial.valueClass)
            val isBinnedRaw = lens.rawSize.width.toLong() * lens.rawSize.height.toLong() <= 20_000_000L
            if (trial.kind == "REMOSAIC" && isBinnedRaw && rbStr == "null") {
                return EvalResult(FrameOutcome.FAILED_READBACK, "unconfirmed_binned")
            }
            if (trial.kind == "ISZ" && (rbStr == "null" || rbStr == "0" || rbStr.equals("false", ignoreCase = true))) {
                return EvalResult(FrameOutcome.FAILED_READBACK, "unconfirmed_raw")
            }
            var idealRawDeltaTag: String? = null
            if (trial.kind == "IDEAL_RAW") {
                // Fail closed on absent metadata and require either explicit positive
                // result readback OR a measurable radiometric delta vs pre-trial baseline!
                val positiveRb = lens.hasIdealRawResultKey &&
                    rbStr != "null" && rbStr != "0" && !rbStr.equals("false", ignoreCase = true)
                if (lens.hasIdealRawResultKey && !positiveRb) {
                    return EvalResult(FrameOutcome.FAILED_READBACK, "ignored")
                }
                val dynWl = res.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
                    ?: return EvalResult(FrameOutcome.FAILED_READBACK, "no_dyn_wl")
                if (dynWl < 255 || dynWl > 65535) {
                    return EvalResult(FrameOutcome.FAILED_READBACK, "bad_wl")
                }
                val dynBl = res.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
                    ?: return EvalResult(FrameOutcome.FAILED_READBACK, "no_dyn_bl")
                val wlCheck = dynWl.toFloat()
                val blValid = (0..3).all { i ->
                    val v = dynBl[i]
                    v.isFinite() && v >= 0f && v < wlCheck
                }
                if (!blValid) {
                    return EvalResult(FrameOutcome.FAILED_READBACK, "bad_bl")
                }
                recordObservedMaxCode(lens.logicalId, trial.keyName, dynWl)
                recordObservedMaxCode(lens.logicalId, DEFAULT_BITDEPTH_KEY, dynWl)
                if (!positiveRb) {
                    val baseWl = baselineDynWlByCam[lens.logicalId]
                        ?: ch?.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
                        ?: 1023
                    val baseBl = baselineDynBlByCam[lens.logicalId]
                        ?: ch?.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p ->
                            floatArrayOf(
                                p.getOffsetForIndex(0, 0).toFloat(), p.getOffsetForIndex(1, 0).toFloat(),
                                p.getOffsetForIndex(0, 1).toFloat(), p.getOffsetForIndex(1, 1).toFloat()
                            )
                        }
                    val wlChanged = dynWl != baseWl
                    val blChanged = baseBl != null && (0..3).any { kotlin.math.abs(dynBl[it] - baseBl[it]) >= 0.5f }
                    if (!wlChanged && !blChanged) {
                        return EvalResult(FrameOutcome.FAILED_READBACK, "unconfirmed_no_effect")
                    }
                    idealRawDeltaTag = "OK_DELTA(wl=$dynWl):${trial.valueClass.simpleName}"
                }
            }
            val pmStr = if (Build.VERSION.SDK_INT >= 31 && lens.hasPixelModeResultKey) {
                try { res.get(CaptureResult.SENSOR_PIXEL_MODE)?.toString() ?: "null" } catch (_: Exception) { "err" }
            } else "n/a"
            val stateStr = when {
                idealRawDeltaTag != null -> idealRawDeltaTag
                rbStr != "null" -> "OK_RB($rbStr):${trial.valueClass.simpleName}"
                else -> "OK:${trial.valueClass.simpleName}"
            }
            setStateCommit(trial.bucket, trial.camId, trial.keyName, stateStr)
            vlabTrialActive = null
            if (trial.kind == "ISZ") activeIsz = trial.copy(trial = false)
            else if (trial.kind == "REMOSAIC") activeRemosaic = trial.copy(trial = false)
            else if (trial.kind == "IDEAL_RAW") activeIdealRaw = trial.copy(trial = false)
            val extra = if (trial.kind == "IDEAL_RAW") {
                val wlStr = res.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)?.toString() ?: "static"
                "wl=$wlStr"
            } else "pm=$pmStr"
            EvalResult(FrameOutcome.PASSED, stateStr, extra)
        }
    }

    fun onFrameFailed(trial: VendorTrial): Boolean {
        if (!trial.trial) return false
        val fails = if (trial.bucket == TrialBucket.HW_HDR) ++hwFailures else ++vlabFailures
        return fails >= 3
    }

    fun hasEnoughFrames(trial: VendorTrial): Boolean =
        if (trial.bucket == TrialBucket.HW_HDR) hwFrames >= trial.requiredFrames
        else vlabFrames >= trial.requiredFrames

    @Suppress("UNCHECKED_CAST")
    fun readBackBool(res: TotalCaptureResult, trial: VendorTrial): Boolean? {
        return try {
            val key = CaptureResult.Key(trial.keyName, trial.valueClass as Class<Any>)
            val v = res.get(key) ?: return null
            when (v) {
                is Number -> v.toInt() != 0
                is Boolean -> v
                is IntArray -> v.any { it != 0 }
                is ByteArray -> v.any { it != 0.toByte() }
                else -> true
            }
        } catch (e: Exception) {
            Log.w(TAG, "readBackBool(${trial.keyName}): ${e.message}")
            null
        }
    }

    @Suppress("UNCHECKED_CAST")
    fun readBackVendorResult(res: TotalCaptureResult, keyName: String, cls: Class<*>?): String {
        val classes: List<Class<*>> = if (cls != null) listOf(cls) else listOf(
            Int::class.javaObjectType, Byte::class.javaObjectType, Boolean::class.javaObjectType,
            IntArray::class.java, ByteArray::class.java
        )
        for (c in classes) {
            try {
                val v = res.get(CaptureResult.Key(keyName, c as Class<Any>))
                if (v != null) return stringifyMeta(v)
            } catch (_: Exception) {}
        }
        return "null"
    }

    private fun recoverStaleTrying(prefs: SharedPreferences, appVerCode: Long, lastBootWasEngineCrash: Boolean) {
        UiDispatch.safeCall(TAG, "recoverStaleTrying") {
            val all = prefs.all
            val savedVer = prefs.getLong(KEY_APP_VER_CODE, 0L)
            val upgraded = appVerCode > 0L && savedVer < appVerCode
            val ed = prefs.edit()
            var dirty = false
            for ((k, v) in all) {
                if (!k.startsWith(fpPrefix)) continue
                if (upgraded && (v == "FAILED:crash" || v == "TRYING")) {
                    // Heal prior-version crash blacklists on upgrade while preserving confirmed OK & hardware FAILED:type/ignored.
                    ed.remove(k)
                    dirty = true
                } else if (upgraded && (k.endsWith(KEY_ISZ_SUFFIX) || k.endsWith(KEY_IDEAL_RAW_SUFFIX)) &&
                    v is String && v.startsWith("OK:")
                ) {
                    // Invalidate legacy unconfirmed ISZ/IdealRAW "OK:<type>" entries lacking readback/delta proof.
                    ed.remove(k)
                    dirty = true
                } else if (v == "TRYING") {
                    if (lastBootWasEngineCrash) {
                        // Do not falsely blacklist Camera2 vendor keys when the previous crash was in Vulkan/Rust init.
                        ed.remove(k)
                    } else {
                        ed.putString(k, "FAILED:crash")
                    }
                    dirty = true
                }
            }
            if (upgraded) {
                ed.putLong(KEY_APP_VER_CODE, appVerCode)
                dirty = true
            }
            if (dirty) ed.commit()
        }
    }
}
