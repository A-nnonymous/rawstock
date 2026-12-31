package dev.rawstock.cam

import android.content.SharedPreferences

/** Typed snapshot of all user-facing persisted camera settings. */
data class CameraPrefState(
    val rememberLast: Boolean = true,
    val lutName: String = "Neutral",
    val captureMode: String = "SINGLE",
    val drtMode: String = "Standard",
    val awbMode: String = "HalRaw",
    val denoiseLevel: Int = 1,
    val monoDenoiseLevel: Int = 0,
    val hwHdrPolicy: Int = 0,
    val paeMode: Int = PaeProfile.BALANCED_LOW_ISO,
    val autoEttrEnabled: Boolean = false,
    val meteringMode: Int = MeteringMode.EVALUATIVE.code,
    val spotLinkAf: Boolean = true,
    val iszPolicy: Int = 1,
    val remosaicPolicy: Int = 0,
    val idealRawPolicy: Int = 0,
    val preferCompactRaw10: Boolean = false,
    val lensLabel: String = "1×",
    val evComp: Int = 0,
    val enableUltraHdr: Boolean = true,
    val hdrRgbGainMap: Boolean = true,
    val hdrHeadroomLevel: Int = 1,
    val hdrBurstPref: Int = 0,
    val expHdrPreview: Boolean = false,
    val brandFilter: String = "全部",
    val saveRawDng: Boolean = false,
    val prefer60Fps: Boolean = false,
    val gridOn: Boolean = true,
    val levelOn: Boolean = true,
    val zebraOn: Boolean = false,
    val localContrastLevel: Int = 0,
    val timerSeconds: Int = 0,
    val showHud: Boolean = false,
    val profilerMode: Int = HardwareProfiler.MODE_OFF,
    val manualExposureEnabled: Boolean = false,
    val manualShutterIdx: Int = 0,
    val manualIsoIdx: Int = 0,
    val manualWbKelvin: Int = 0,
    val useF16Compute: Boolean = false,
    val f16Policy: String = F16PolicyMode.AUTO.wire,
    val antiBandingPref: Int = AntiBandingPref.AUTO.code,
    val afFocusPriority: Boolean = true,
    val useHeic10Bit: Boolean = false,
    val enableGyroSeed: Boolean = true,
    val systemZslEnabled: Boolean = false,
    val adpfEnabled: Boolean = true,
    val subjectFocusMode: Int = SubjectFocusMode.OFF.code,
    val preferHalCcm: Boolean = true,
    val monoHighAcutance: Boolean = false,
    val enableFilmFx: Boolean = true
)

/**
 * Single-schema SharedPreferences store for Rawstock.
 *
 * Fixes the v20 migration bug where missing `prefs_schema_v` defaulted to `1` and silently
 * clobbered user-saved `def_*` and `last_*` keys on upgrade.
 */
class CameraPrefsStore(private val prefs: SharedPreferences) {
    data class LoadResult(
        val state: CameraPrefState,
        val expHdrAutoReverted: Boolean
    )

    companion object {
        const val PREFS_NAME = "rawstock_prefs"
        const val SCHEMA_VERSION = 14
        private const val KEY_SCHEMA_VER = "prefs_schema_v"
        private const val KEY_REMEMBER_LAST = "remember_last"
        private const val KEY_EXP_HDR_TRYING = "exp_hdr_trying"
        private const val KEY_F16_SELFTEST_STAMP = "f16_selftest_driver_stamp"
        private const val KEY_F16_SELFTEST_OK = "f16_selftest_passed"
        private const val KEY_F16_SELFTEST_TRYING_STAMP = "f16_selftest_trying_stamp"
        private const val KEY_INIT_ENGINE_TRYING_VER = "init_engine_trying_ver"
        private val VALID_DRT = setOf("OpenDrt", "AgX", "Standard")
    }

    fun load(): LoadResult {
        val rememberLast = prefs.getBoolean(KEY_REMEMBER_LAST, true)
        val hasLast = prefs.getBoolean("last_initialized", false)
        val hasDef = prefs.getBoolean("def_initialized", false)
        val prefix = when {
            rememberLast && hasLast -> "last_"
            hasDef -> "def_"
            else -> ""
        }

        // Record schema version cleanly on first run without touching user keys.
        if (!prefs.contains(KEY_SCHEMA_VER)) {
            prefs.edit().putInt(KEY_SCHEMA_VER, SCHEMA_VERSION).apply()
        } else {
            val ver = prefs.getInt(KEY_SCHEMA_VER, SCHEMA_VERSION)
            if (ver < SCHEMA_VERSION) {
                val ed = prefs.edit().putInt(KEY_SCHEMA_VER, SCHEMA_VERSION)
                if (ver < 8) {
                    // Bump legacy manualShutterIdx > 0 by +1 for inserted 1/8000s (125_000 ns) at index 1.
                    for (p in listOf("", "last_", "def_")) {
                        val k = "${p}manual_shutter_idx"
                        val oldIdx = prefs.getInt(k, 0)
                        if (oldIdx > 0) {
                            ed.putInt(k, (oldIdx + 1).coerceAtMost(CameraTheme.SHUTTER_STOPS_NS.lastIndex))
                        }
                    }
                }
                if (ver < 10) {
                    // v1.7.1: Camera2 RAW_SENSOR is not cropped by EnableInsensorZoom on Xiaomi SM8850
                    // (crops YUV preview only, causing 1x uncropped output & broken 2x tone sync).
                    // Default ISZ to experimental OFF (1) across persisted profiles.
                    for (p in listOf("", "last_", "def_")) {
                        val k = "${p}isz_policy"
                        if (prefs.contains(k) && prefs.getInt(k, 1) == 0) {
                            ed.putInt(k, 1)
                        }
                    }
                }
                if (ver < 11) {
                    // v1.8.0: Recover devices locked into FORCE_F32 by v1.7.0's monochrome AutoTune
                    // chroma-SNR false rejection back to AUTO (still fail-closed via <=1 LSB self-test).
                    for (p in listOf("", "last_", "def_")) {
                        val k = "${p}f16_policy"
                        if (prefs.getString(k, null) == F16PolicyMode.FORCE_F32.wire) {
                            ed.putString(k, F16PolicyMode.AUTO.wire)
                        }
                    }
                }
                if (ver < 12) {
                    // v1.9.0: Recover devices locked into FORCE_F32 by v1.8.0 AutoTune single-shot speedup
                    // jitter back to AUTO (fail-closed via :v4 color+Mono <=1 LSB driver self-test).
                    for (p in listOf("", "last_", "def_")) {
                        val k = "${p}f16_policy"
                        if (prefs.getString(k, null) == F16PolicyMode.FORCE_F32.wire) {
                            ed.putString(k, F16PolicyMode.AUTO.wire)
                        }
                    }
                }
                ed.apply()
            }
        }

        var expHdrPreview = prefs.getBoolean("${prefix}exp_hdr_preview", false)
        var expHdrAutoReverted = false
        if (expHdrPreview && prefs.getBoolean(KEY_EXP_HDR_TRYING, false)) {
            expHdrPreview = false
            expHdrAutoReverted = true
            prefs.edit()
                .putBoolean(KEY_EXP_HDR_TRYING, false)
                .putBoolean("last_exp_hdr_preview", false)
                .putBoolean("def_exp_hdr_preview", false)
                .apply()
        }

        val capRaw = prefs.getString("${prefix}capture_mode", CaptureMode.SINGLE.wireName) ?: CaptureMode.SINGLE.wireName
        val drtRaw = prefs.getString("${prefix}drt_mode", "Standard") ?: "Standard"
        val timerRaw = prefs.getInt("${prefix}timer_seconds", 0)
        val legacyF16 = prefs.getBoolean("${prefix}use_f16_compute", false)
        val storedF16Policy = prefs.getString("${prefix}f16_policy", null)
        val resolvedF16Policy = if (storedF16Policy != null) {
            F16PolicyMode.fromWire(storedF16Policy).wire
        } else if (legacyF16) {
            F16PolicyMode.FORCE_F16.wire
        } else {
            F16PolicyMode.AUTO.wire
        }
        val state = CameraPrefState(
            rememberLast = rememberLast,
            lutName = prefs.getString("${prefix}lut_name", "Neutral") ?: "Neutral",
            captureMode = CaptureMode.fromUserWire(capRaw).wireName,
            drtMode = if (drtRaw in VALID_DRT) drtRaw else "Standard",
            awbMode = prefs.getString("${prefix}awb_mode", "HalRaw") ?: "HalRaw",
            denoiseLevel = prefs.getInt("${prefix}denoise_level", 1).coerceIn(0, 3),
            monoDenoiseLevel = prefs.getInt("${prefix}mono_denoise_level", 0).coerceIn(0, 3),
            hwHdrPolicy = prefs.getInt("${prefix}hw_hdr_policy", 0).coerceIn(0, 2),
            paeMode = prefs.getInt("${prefix}pae_mode", PaeProfile.BALANCED_LOW_ISO).coerceIn(0, 3),
            autoEttrEnabled = prefs.getBoolean("${prefix}auto_ettr", false),
            meteringMode = prefs.getInt("${prefix}metering_mode", MeteringMode.EVALUATIVE.code).coerceIn(0, MeteringMode.entries.lastIndex),
            spotLinkAf = prefs.getBoolean("${prefix}spot_link_af", true),
            iszPolicy = prefs.getInt("${prefix}isz_policy", 1).coerceIn(0, 1),
            remosaicPolicy = prefs.getInt("${prefix}remosaic_policy", 0).coerceIn(0, 1),
            idealRawPolicy = prefs.getInt("${prefix}ideal_raw_policy", 0).coerceIn(0, 1),
            preferCompactRaw10 = prefs.getBoolean("${prefix}prefer_compact_raw10", false),
            lensLabel = prefs.getString("${prefix}lens_label", "1×") ?: "1×",
            evComp = prefs.getInt("${prefix}ev_comp", 0),
            enableUltraHdr = prefs.getBoolean("${prefix}ultrahdr", true),
            hdrRgbGainMap = prefs.getBoolean("${prefix}hdr_rgb_gainmap", true),
            hdrHeadroomLevel = prefs.getInt("${prefix}hdr_headroom_level", 1).coerceIn(0, 2),
            hdrBurstPref = prefs.getInt("${prefix}hdr_burst_pref", 0).coerceIn(0, 2),
            expHdrPreview = expHdrPreview,
            brandFilter = prefs.getString("${prefix}brand_filter", "全部") ?: "全部",
            saveRawDng = prefs.getBoolean("${prefix}save_raw_dng", false),
            prefer60Fps = prefs.getBoolean("${prefix}prefer_60fps", false),
            gridOn = prefs.getBoolean("${prefix}grid_on", true),
            levelOn = prefs.getBoolean("${prefix}level_on", true),
            zebraOn = prefs.getBoolean("${prefix}zebra_on", false),
            localContrastLevel = prefs.getInt("${prefix}local_contrast", 0).coerceIn(0, 2),
            timerSeconds = if (timerRaw == 3 || timerRaw == 10) timerRaw else 0,
            showHud = prefs.getBoolean("${prefix}show_hud", false),
            profilerMode = prefs.getInt("${prefix}profiler_mode", HardwareProfiler.MODE_OFF).coerceIn(0, 2),
            manualExposureEnabled = prefs.getBoolean("${prefix}manual_exp_on", false),
            manualShutterIdx = prefs.getInt("${prefix}manual_shutter_idx", 0).coerceAtLeast(0),
            manualIsoIdx = prefs.getInt("${prefix}manual_iso_idx", 0).coerceAtLeast(0),
            manualWbKelvin = prefs.getInt("${prefix}manual_wb_kelvin", 0).coerceAtLeast(0),
            useF16Compute = legacyF16,
            f16Policy = resolvedF16Policy,
            antiBandingPref = prefs.getInt("${prefix}antibanding_pref", AntiBandingPref.AUTO.code)
                .coerceIn(0, AntiBandingPref.entries.lastIndex),
            afFocusPriority = prefs.getBoolean("${prefix}af_focus_priority", true),
            useHeic10Bit = prefs.getBoolean("${prefix}use_heic_10bit", false),
            enableGyroSeed = prefs.getBoolean("${prefix}enable_gyro_seed", true),
            systemZslEnabled = prefs.getBoolean("${prefix}system_zsl", false),
            adpfEnabled = prefs.getBoolean("${prefix}adpf_enabled", true),
            subjectFocusMode = prefs.getInt("${prefix}subject_focus_mode", SubjectFocusMode.OFF.code)
                .coerceIn(0, SubjectFocusMode.entries.lastIndex),
            preferHalCcm = prefs.getBoolean("${prefix}prefer_hal_ccm", true),
            monoHighAcutance = prefs.getBoolean("${prefix}mono_high_acutance", false),
            enableFilmFx = prefs.getBoolean("${prefix}enable_film_fx", true)
        )
        return LoadResult(state, expHdrAutoReverted)
    }

    fun saveLast(state: CameraPrefState) {
        val ed = prefs.edit()
            .putInt(KEY_SCHEMA_VER, SCHEMA_VERSION)
            .putBoolean(KEY_REMEMBER_LAST, state.rememberLast)
        writeWithPrefix(ed, "last_", state)
        ed.apply()
    }

    fun saveAsDefault(state: CameraPrefState) {
        val ed = prefs.edit()
            .putInt(KEY_SCHEMA_VER, SCHEMA_VERSION)
            .putBoolean(KEY_REMEMBER_LAST, state.rememberLast)
        writeWithPrefix(ed, "def_", state)
        writeWithPrefix(ed, "last_", state)
        ed.apply()
    }

    fun resetFactory(): CameraPrefState {
        prefs.edit().clear().putInt(KEY_SCHEMA_VER, SCHEMA_VERSION).apply()
        return CameraPrefState()
    }

    fun setExpHdrTrying(trying: Boolean, commit: Boolean = false) {
        val ed = prefs.edit().putBoolean(KEY_EXP_HDR_TRYING, trying)
        if (commit) ed.commit() else ed.apply()
    }

    fun disableExpHdrAfterFailure() {
        prefs.edit()
            .putBoolean(KEY_EXP_HDR_TRYING, false)
            .putBoolean("last_exp_hdr_preview", false)
            .putBoolean("def_exp_hdr_preview", false)
            .apply()
    }

    /** Returns persisted FP16 self-test pass/fail strictly when driver fingerprint matches; null if untested. */
    fun getCachedF16SelfTest(driverStamp: String): Boolean? {
        if (driverStamp.isBlank()) return null
        val savedStamp = prefs.getString(KEY_F16_SELFTEST_STAMP, null) ?: return null
        if (savedStamp != driverStamp) return null
        return if (prefs.contains(KEY_F16_SELFTEST_OK)) prefs.getBoolean(KEY_F16_SELFTEST_OK, false) else null
    }

    fun saveCachedF16SelfTest(driverStamp: String, passed: Boolean, commit: Boolean = false) {
        if (driverStamp.isBlank()) return
        val ed = prefs.edit()
            .putString(KEY_F16_SELFTEST_STAMP, driverStamp)
            .putBoolean(KEY_F16_SELFTEST_OK, passed)
            .remove(KEY_F16_SELFTEST_TRYING_STAMP)
        if (commit) ed.commit() else ed.apply()
    }

    /** Returns true if a previous launch died while executing the FP16 self-test on [driverStamp]. */
    fun isF16SelfTestTrying(driverStamp: String): Boolean {
        if (driverStamp.isBlank()) return false
        return prefs.getString(KEY_F16_SELFTEST_TRYING_STAMP, null) == driverStamp
    }

    fun setF16SelfTestTrying(driverStamp: String, trying: Boolean, commit: Boolean = true) {
        if (driverStamp.isBlank()) return
        val ed = prefs.edit()
        if (trying) ed.putString(KEY_F16_SELFTEST_TRYING_STAMP, driverStamp)
        else ed.remove(KEY_F16_SELFTEST_TRYING_STAMP)
        if (commit) ed.commit() else ed.apply()
    }

    /** Returns true if a previous launch of [versionName] died inside `initEngineWithCache()`. */
    fun isInitEngineTrying(versionName: String): Boolean {
        if (versionName.isBlank()) return false
        return prefs.getString(KEY_INIT_ENGINE_TRYING_VER, null) == versionName
    }

    fun setInitEngineTrying(versionName: String, trying: Boolean, commit: Boolean = true) {
        if (versionName.isBlank()) return
        val ed = prefs.edit()
        if (trying) ed.putString(KEY_INIT_ENGINE_TRYING_VER, versionName)
        else ed.remove(KEY_INIT_ENGINE_TRYING_VER)
        if (commit) ed.commit() else ed.apply()
    }

    private fun writeWithPrefix(
        ed: SharedPreferences.Editor,
        prefix: String,
        s: CameraPrefState
    ) {
        ed.putBoolean("${prefix}initialized", true)
            .putString("${prefix}lut_name", s.lutName)
            .putString("${prefix}capture_mode", s.captureMode)
            .putString("${prefix}drt_mode", s.drtMode)
            .putString("${prefix}awb_mode", s.awbMode)
            .putInt("${prefix}denoise_level", s.denoiseLevel)
            .putInt("${prefix}mono_denoise_level", s.monoDenoiseLevel)
            .putInt("${prefix}hw_hdr_policy", s.hwHdrPolicy)
            .putInt("${prefix}pae_mode", s.paeMode)
            .putBoolean("${prefix}auto_ettr", s.autoEttrEnabled)
            .putInt("${prefix}metering_mode", s.meteringMode)
            .putBoolean("${prefix}spot_link_af", s.spotLinkAf)
            .putInt("${prefix}isz_policy", s.iszPolicy)
            .putInt("${prefix}remosaic_policy", s.remosaicPolicy)
            .putInt("${prefix}ideal_raw_policy", s.idealRawPolicy)
            .putBoolean("${prefix}prefer_compact_raw10", s.preferCompactRaw10)
            .putString("${prefix}lens_label", s.lensLabel)
            .putInt("${prefix}ev_comp", s.evComp)
            .putBoolean("${prefix}ultrahdr", s.enableUltraHdr)
            .putBoolean("${prefix}hdr_rgb_gainmap", s.hdrRgbGainMap)
            .putInt("${prefix}hdr_headroom_level", s.hdrHeadroomLevel)
            .putInt("${prefix}hdr_burst_pref", s.hdrBurstPref)
            .putBoolean("${prefix}exp_hdr_preview", s.expHdrPreview)
            .putString("${prefix}brand_filter", s.brandFilter)
            .putBoolean("${prefix}save_raw_dng", s.saveRawDng)
            .putBoolean("${prefix}prefer_60fps", s.prefer60Fps)
            .putBoolean("${prefix}grid_on", s.gridOn)
            .putBoolean("${prefix}level_on", s.levelOn)
            .putBoolean("${prefix}zebra_on", s.zebraOn)
            .putInt("${prefix}local_contrast", s.localContrastLevel)
            .putInt("${prefix}timer_seconds", s.timerSeconds)
            .putBoolean("${prefix}show_hud", s.showHud)
            .putInt("${prefix}profiler_mode", s.profilerMode)
            .putBoolean("${prefix}manual_exp_on", s.manualExposureEnabled)
            .putInt("${prefix}manual_shutter_idx", s.manualShutterIdx)
            .putInt("${prefix}manual_iso_idx", s.manualIsoIdx)
            .putInt("${prefix}manual_wb_kelvin", s.manualWbKelvin)
            .putBoolean("${prefix}use_f16_compute", s.useF16Compute)
            .putString("${prefix}f16_policy", s.f16Policy)
            .putInt("${prefix}antibanding_pref", s.antiBandingPref)
            .putBoolean("${prefix}af_focus_priority", s.afFocusPriority)
            .putBoolean("${prefix}use_heic_10bit", s.useHeic10Bit)
            .putBoolean("${prefix}enable_gyro_seed", s.enableGyroSeed)
            .putBoolean("${prefix}system_zsl", s.systemZslEnabled)
            .putBoolean("${prefix}adpf_enabled", s.adpfEnabled)
            .putInt("${prefix}subject_focus_mode", s.subjectFocusMode)
            .putBoolean("${prefix}prefer_hal_ccm", s.preferHalCcm)
            .putBoolean("${prefix}mono_high_acutance", s.monoHighAcutance)
            .putBoolean("${prefix}enable_film_fx", s.enableFilmFx)
    }
}
