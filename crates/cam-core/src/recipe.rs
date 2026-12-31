use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum DrtMode {
    /// Default neutral scientific base: hue-preserving rational sigmoid + volumetric gamut compression.
    OpenDrt = 0,
    /// Filmic preset: wide-gamut inset cross-talk matrix + log2 encoding + parametric sigmoid + outset.
    AgX = 1,
    /// Neutral photographic base curve: linear 1:1 up to 0.72*peak + C1 rational shoulder,
    /// letting Display P3 .cube LUTs receive their expected full [0..1] OETF gamma range.
    Standard = 2,
}

impl Default for DrtMode {
    fn default() -> Self {
        Self::OpenDrt
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum OutputColorSpace {
    DisplayP3 = 0,
    Srgb = 1,
}

impl Default for OutputColorSpace {
    fn default() -> Self {
        Self::DisplayP3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum LogSpace {
    AppleLog = 0,
    SLog3 = 1,
    FLog2 = 2,
    Custom1D = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LutMode {
    /// Applied AFTER DRT + OETF in target display color space (compatible with 99% of .cube presets).
    DisplayReferred(OutputColorSpace),
    /// Applied in wide-gamut scene-linear after 1D Log Shaper encoding (cinema grading workflow).
    LogShaper(LogSpace),
    /// Multi-basis scene-adaptive blend across 2-3 LUTs by CCT / exposure weights.
    AdaptiveBlend,
}

impl Default for LutMode {
    fn default() -> Self {
        Self::DisplayReferred(OutputColorSpace::Srgb)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LutBlendEntry {
    pub lut_id: String,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AwbMode {
    /// Pure unmodified Android Camera2 `AsShotNeutral` (default in offline unit tests).
    #[default]
    HalRaw,
    /// Sensor-Planckian + Grayness-Index AWB fused with HAL prior & warm-ambience preservation (< 3600K).
    AutoSmart,
    /// Strict neutral sensor-Planckian + Grayness-Index AWB (zero warm bias, studio color accuracy).
    NeutralAccurate,
    /// Spatially-varying 16x12 Multi-Illuminant AWB fused directly into Pass 1 LSC grid (0.00 ms GPU cost!).
    MixedLocal,
}

/// Non-destructive develop recipe applied to preview/JPEG/UltraHDR only (never baked into DNG).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevelopRecipe {
    pub drt_mode: DrtMode,
    pub output_space: OutputColorSpace,
    pub exposure_ev: f32,
    pub lut_mode: LutMode,
    pub lut_strength: f32,
    pub highlight_recovery: bool,
    pub enable_ultrahdr: bool,
    /// HDR peak brightness in stops above SDR diffuse white (e.g. 2.5 => ~5.6x for 4500-nit OLED).
    pub hdr_boost_stops: f32,
    pub jpeg_quality: u8,
    pub adaptive_blend: Vec<LutBlendEntry>,
    /// Luminance-only Fast Local Laplacian micro-contrast strength (`0.0` = off, `0.15-0.30` = filmic).
    #[serde(default)]
    pub local_contrast: f32,
    /// Deterministic TPDF +/- 0.5 LSB dither before 8-bit quantization.
    #[serde(default)]
    pub enable_dither: bool,
    /// True = 4:4:4 full chroma JPEG, false = 4:2:0 compact JPEG.
    #[serde(default = "default_true")]
    pub jpeg_subsampling_444: bool,
    /// True = 3-channel RGB UltraHDR GainMap (vivid HDR highlights), false = 1-channel luma GainMap.
    #[serde(default = "default_true")]
    pub ultrahdr_rgb_gainmap: bool,
    /// True = ITU-T.81 Lossless JPEG DNG (`Compression = 7`), false = uncompressed 16-bit DNG.
    #[serde(default = "default_true")]
    pub dng_lossless_jpeg: bool,
    /// Enables post-merge SNR-damped Airy PSF diffraction deconvolution.
    #[serde(default)]
    pub enable_psf_deconv: bool,
    /// Strength of PSF diffraction deconvolution (0.0..=1.0).
    #[serde(default = "default_psf_strength")]
    pub psf_strength: f32,
    /// Enables OIS-seeded 2x Gather Anisotropic Gaussian Kernel Super-Resolution on bursts.
    #[serde(default)]
    pub enable_super_res_2x: bool,
    /// Enables focus-dependent radial TCA correction when polynomial is non-identity.
    #[serde(default = "default_true")]
    pub enable_tca_correction: bool,
    /// White balance solver mode (defaults to `HalRaw` for deterministic offline parity tests).
    #[serde(default)]
    pub awb_mode: AwbMode,
    /// ISO-adaptive luminance-preserving opponent-chroma bilateral denoiser (shadow blotch removal).
    #[serde(default)]
    pub enable_chroma_denoise: bool,
    /// User denoising scale (`0.0` = off, `0.6` = soft, `1.0` = auto, `1.5` = strong).
    #[serde(default = "default_denoise_strength")]
    pub denoise_strength: f32,
    /// Optional manual white balance color temperature in Kelvin (`1800..=15000`).
    #[serde(default)]
    pub manual_wb_kelvin: Option<f32>,
    /// Center-crop digital zoom factor applied to JPEG/UltraHDR output (`1.0` = none, DNG stays full RAW).
    #[serde(default = "default_one")]
    pub digital_zoom: f32,
    /// Explicit LUT title override (eliminates async `setActiveLut` races between viewfinder and capture).
    #[serde(default)]
    pub lut_name: Option<String>,
    /// Align capture CCM to Spectra ISP live `COLOR_CORRECTION_TRANSFORM` when well-conditioned
    /// (smoothly falls back to dual-illuminant DNG CCM on pathological warm matrices).
    #[serde(default)]
    pub prefer_hal_ccm: bool,
    /// Flagship `ULTRA` (`极致`) mode: forces full FP32 compute, HDR short-frame SR2x gather,
    /// 2-pass 7-tap Airy PSF + 2-scale clarity, archival 4:4:4 Q98 + RGB Yuv444 GainMap.
    #[serde(default)]
    pub ultra_quality: bool,
    /// Opt-in Monochrome High-Acutance Pipeline ("Rawstock Mono Pro").
    /// Activates ONLY when `true`, `lut_strength == 1.0`, and the resolved 3D LUT is strictly
    /// achromatic (`r == g == b` on every grid point, non-identity). Bit-exact 0-LSB no-op otherwise.
    #[serde(default)]
    pub mono_high_acutance: bool,
    /// Explicit multi-frame burst acquisition provenance: true whenever the shot was
    /// captured in a burst mode (`HDR+` / `ULTRA`), ensuring partial-burst single-survivor fallbacks
    /// never activate native-SINGLE-only physical row banding or SINGLE shadow denoise stages.
    #[serde(default)]
    pub burst_capture: bool,
    /// Opt-in physical film optical FX (scene-linear anti-halation scatter + organic dye-cloud grain).
    /// Strictly self-describing: only activates when the resolved `.cube` declares `# rawstock_film_fx:`.
    #[serde(default = "default_true")]
    pub enable_film_fx: bool,
}

fn default_true() -> bool {
    true
}

fn default_psf_strength() -> f32 {
    0.35
}

fn default_denoise_strength() -> f32 {
    1.0
}

fn default_one() -> f32 {
    1.0
}

impl Default for DevelopRecipe {
    fn default() -> Self {
        Self {
            drt_mode: DrtMode::OpenDrt,
            output_space: OutputColorSpace::DisplayP3,
            exposure_ev: 0.0,
            lut_mode: LutMode::DisplayReferred(OutputColorSpace::Srgb),
            lut_strength: 1.0,
            highlight_recovery: true,
            enable_ultrahdr: false,
            hdr_boost_stops: 2.3,
            jpeg_quality: 95,
            adaptive_blend: Vec::new(),
            local_contrast: 0.0,
            enable_dither: false,
            jpeg_subsampling_444: true,
            ultrahdr_rgb_gainmap: true,
            dng_lossless_jpeg: true,
            enable_psf_deconv: false,
            psf_strength: 0.35,
            enable_super_res_2x: false,
            enable_tca_correction: true,
            awb_mode: AwbMode::HalRaw,
            enable_chroma_denoise: false,
            denoise_strength: 1.0,
            manual_wb_kelvin: None,
            digital_zoom: 1.0,
            lut_name: None,
            prefer_hal_ccm: false,
            ultra_quality: false,
            mono_high_acutance: false,
            burst_capture: false,
            enable_film_fx: true,
        }
    }
}

/// Non-destructive receipt recorded into DNG XMP Tag 700.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LutReceipt {
    pub name: String,
    pub sha256: String,
    pub mode: LutMode,
    pub strength: f32,
}

/// Per-stage GPU hardware timestamp breakdown (populated only when profiler is enabled).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuPassTimings {
    #[serde(default)]
    pub pass1_us: u64,
    #[serde(default)]
    pub optics_warp_us: u64,
    #[serde(default)]
    pub optics_denoise_us: u64,
    #[serde(default)]
    pub optics_denoise_step1_us: u64,
    #[serde(default)]
    pub optics_denoise_s2_us: u64,
    #[serde(default)]
    pub optics_denoise_s4_us: u64,
    #[serde(default)]
    pub optics_macro_pyr_us: u64,
    #[serde(default)]
    pub optics_macro_down_us: u64,
    #[serde(default)]
    pub optics_macro_atrous_us: u64,
    #[serde(default)]
    pub optics_macro_jbu_us: u64,
    #[serde(default)]
    pub optics_lc_psf_us: u64,
    #[serde(default)]
    pub optics_lc_only_us: u64,
    #[serde(default)]
    pub optics_psf_pass2_us: u64,
    #[serde(default)]
    pub pass2_us: u64,
    #[serde(default)]
    pub merge_us: u64,
    #[serde(default)]
    pub ts_overflow_count: u32,
}

/// First-principles IQ diagnostic metrics emitted into Profiler/Diag JSON (zero overhead on hot path).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IqDiagMetrics {
    #[serde(default)]
    pub m_sync_applied: bool,
    #[serde(default)]
    pub m_sync_det: f32,
    #[serde(default)]
    pub m_sync_diag: [f32; 3],
    #[serde(default)]
    pub adrc_rmse: f32,
    #[serde(default)]
    pub adrc_corr: f32,
    #[serde(default)]
    pub vf_ltm_corr: f32,
    #[serde(default)]
    pub vf_ltm_strength: f32,
    #[serde(default)]
    pub gr_gb_imbalance: f32,
    #[serde(default)]
    pub ref_idx: u32,
    #[serde(default)]
    pub ref_sharpness: f32,
    #[serde(default)]
    pub vf_snap_age_ms: i32,
    #[serde(default)]
    pub vf_payload_age_ms: i32,
    #[serde(default)]
    pub vf_sensor_ts_valid: bool,
    #[serde(default)]
    pub blind_tca_red_px: f32,
    #[serde(default)]
    pub blind_tca_blue_px: f32,
    #[serde(default)]
    pub ldc_active: bool,
    #[serde(default)]
    pub fcs_active: bool,
    #[serde(default)]
    pub f16_policy: String,
    #[serde(default)]
    pub mono_pro_active: bool,
    #[serde(default)]
    pub macro_pyr_active: bool,
    #[serde(default)]
    pub macro_requested: bool,
    #[serde(default)]
    pub macro_drop_reason: String,
    #[serde(default)]
    pub halo_requested: u32,
    #[serde(default)]
    pub halo_applied: u32,
    #[serde(default)]
    pub shadow_occupancy: f32,
    #[serde(default)]
    pub shadow_display_sigma: f32,
    #[serde(default)]
    pub denoise_active: bool,
    #[serde(default)]
    pub tile_cols: u8,
    #[serde(default)]
    pub row_banding_mode: String,
    #[serde(default)]
    pub row_banding_rms_dn: f32,
    #[serde(default)]
    pub row_banding_max_dn: f32,
    #[serde(default)]
    pub row_banding_eligible_row_pct: f32,
    #[serde(default)]
    pub row_banding_confidence: f32,
    #[serde(default)]
    pub row_banding_capped_pct: f32,
    #[serde(default)]
    pub row_banding_est_us: u64,
    #[serde(default)]
    pub row_banding_r_band: f32,
    #[serde(default)]
    pub row_banding_cov_eo: f32,
    #[serde(default)]
    pub row_banding_var_null: f32,
    #[serde(default)]
    pub row_banding_mmse_gain: f32,
    #[serde(default)]
    pub row_banding_active_frac: f32,
    #[serde(default)]
    pub row_banding_top_conc: f32,
    #[serde(default)]
    pub row_banding_sign_balance: f32,
    #[serde(default)]
    pub row_banding_global_periodic: bool,
    #[serde(default)]
    pub row_banding_global_lag_hit: u16,
    #[serde(default)]
    pub pipeline_path: String,
    #[serde(default)]
    pub align_cache_hit: bool,
    #[serde(default)]
    pub stitch_quads_admitted: u32,
    #[serde(default)]
    pub stitch_quads_processed: u32,
    #[serde(default)]
    pub stitch_shorts_used: u32,
    #[serde(default)]
    pub raw_clip_pct_by_phase: [f32; 4],
    #[serde(default)]
    pub stitched_clip_pct_by_phase: [f32; 4],
    #[serde(default)]
    pub short_cal_nom_ratio: f32,
    #[serde(default)]
    pub short_cal_emp_ratio: f32,
    #[serde(default)]
    pub short_cal_support: u32,
    #[serde(default)]
    pub short_cal_mad: f32,
    #[serde(default)]
    pub short_cal_fallback: String,
}

/// Per-capture performance telemetry (performance-aware by design).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerfTimings {
    pub unpack_us: u64,
    pub pass1_gpu_us: u64,
    pub pass2_gpu_us: u64,
    pub dng_encode_us: u64,
    pub jpeg_encode_us: u64,
    pub total_us: u64,
    pub backend: String,
    pub used_f16: bool,
    #[serde(default)]
    pub merge_gpu_us: u64,
    #[serde(default)]
    pub laplacian_gpu_us: u64,
    #[serde(default)]
    pub optics_gpu_us: u64,
    #[serde(default)]
    pub dng_bytes: u64,
    #[serde(default)]
    pub jpeg_bytes: u64,
    #[serde(default)]
    pub frames_merged: u32,
    #[serde(default)]
    pub hdr_headroom_stops: f32,
    #[serde(default)]
    pub estimated_cct_k: u32,
    #[serde(default)]
    pub adrc_shadow_gain: f32,
    #[serde(default)]
    pub adrc_exp_scale: f32,
    // Granular v20 profiler fields (zero overhead when profiler is off)
    #[serde(default)]
    pub mutex_wait_us: u64,
    #[serde(default)]
    pub prep_us: u64,
    #[serde(default)]
    pub align_cpu_us: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub plan_cpu_us: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub finish_cpu_us: u64,
    #[serde(default)]
    pub gpu_upload_us: u64,
    #[serde(default)]
    pub gpu_submit_wait_us: u64,
    #[serde(default)]
    pub gpu_readback_copy_us: u64,
    #[serde(default)]
    pub gpu_hw_pass_us: u64,
    #[serde(default)]
    pub jpg_io_us: u64,
    #[serde(default)]
    pub dng_io_us: u64,
    #[serde(default)]
    pub stripe_count: u32,
    #[serde(default)]
    pub arena_bytes: u64,
    #[serde(default)]
    pub rss_kb: u64,
    #[serde(default)]
    pub rss_hwm_kb: u64,
    #[serde(default)]
    pub threads: u32,
    #[serde(default)]
    pub cpu_tmp_bytes: u64,
    #[serde(default)]
    pub gpu_pass_us: GpuPassTimings,
    #[serde(default)]
    pub iq_diag: IqDiagMetrics,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

impl PerfTimings {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}
