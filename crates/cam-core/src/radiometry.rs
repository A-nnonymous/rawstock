use crate::OutputColorSpace;
use serde::{Deserialize, Serialize};

/// Bayer CFA pattern matching Android Camera2 `SENSOR_INFO_COLOR_FILTER_ARRANGEMENT`.
/// Color indices: 0 = R, 1 = G (Gr or Gb), 2 = B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CfaPattern {
    Rggb = 0,
    Grbg = 1,
    Gbrg = 2,
    Bggr = 3,
}

impl CfaPattern {
    pub fn from_camera2_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Rggb),
            1 => Some(Self::Grbg),
            2 => Some(Self::Gbrg),
            3 => Some(Self::Bggr),
            _ => None,
        }
    }

    /// Returns 0=R, 1=G, 2=B for pixel coordinate (x, y).
    #[inline]
    pub fn color_at(self, x: u32, y: u32) -> u8 {
        self.dng_bytes()[self.phase_at(x, y)]
    }

    /// Returns 2x2 CFA phase index in row-major order: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1).
    #[inline]
    pub fn phase_at(self, x: u32, y: u32) -> usize {
        (((y & 1) << 1) | (x & 1)) as usize
    }

    /// DNG CFAPattern bytes (Tag 33422): 0=Red, 1=Green, 2=Blue.
    #[inline]
    pub const fn dng_bytes(self) -> [u8; 4] {
        match self {
            Self::Rggb => [0, 1, 1, 2],
            Self::Grbg => [1, 0, 2, 1],
            Self::Gbrg => [1, 2, 0, 1],
            Self::Bggr => [2, 1, 1, 0],
        }
    }

    /// Returns the phase index (0..4) for `[Red, Green_even (y%2==0), Green_odd (y%2==1), Blue]`
    /// matching Android Camera2 `RggbChannelVector` / `LensShadingMap` channel ordering.
    pub const fn rgb_phases(self) -> [usize; 4] {
        match self {
            Self::Rggb => [0, 1, 2, 3], // R=(0,0), Geven=(1,0), Godd=(0,1), B=(1,1)
            Self::Grbg => [1, 0, 3, 2], // R=(1,0), Geven=(0,0), Godd=(1,1), B=(0,1)
            Self::Gbrg => [2, 0, 3, 1], // R=(0,1), Geven=(0,0), Godd=(1,1), B=(1,0)
            Self::Bggr => [3, 1, 2, 0], // R=(1,1), Geven=(1,0), Godd=(0,1), B=(0,0)
        }
    }

    /// Remaps Android Camera2 `LensShadingMap` planes ordered `[R, Geven, Godd, B]`
    /// into spatial 2x2 CFA phase order `[(0,0), (1,0), (0,1), (1,1)]`.
    pub fn map_rggb_channels_to_phases(self, rggb_planes: &[f32], plane_len: usize) -> Vec<f32> {
        let mut out = vec![1.0f32; 4 * plane_len];
        if rggb_planes.len() < 4 * plane_len {
            return out;
        }
        let phases = self.rgb_phases();
        for ch in 0..4 {
            let dst_phase = phases[ch];
            let src = &rggb_planes[ch * plane_len..(ch + 1) * plane_len];
            let dst = &mut out[dst_phase * plane_len..(dst_phase + 1) * plane_len];
            dst.copy_from_slice(src);
        }
        out
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RawFormat {
    Raw10Mipi = 0,
    Raw12Mipi = 1,
    Raw16Unpacked = 2,
}

impl RawFormat {
    pub fn from_camera2_format(fmt: i32) -> Option<Self> {
        match fmt {
            0x25 => Some(Self::Raw10Mipi),     // ImageFormat.RAW10
            0x26 => Some(Self::Raw12Mipi),     // ImageFormat.RAW12
            0x20 => Some(Self::Raw16Unpacked), // ImageFormat.RAW_SENSOR
            _ => None,
        }
    }

    pub fn min_row_bytes(self, width: u32) -> usize {
        let w = width as usize;
        match self {
            Self::Raw10Mipi => (w / 4) * 5 + (w % 4).div_ceil(1) + if w % 4 > 0 { 1 } else { 0 },
            Self::Raw12Mipi => (w / 2) * 3 + if w % 2 > 0 { 2 } else { 0 },
            Self::Raw16Unpacked => w * 2,
        }
    }

    /// Width-aware single-sample packed MIPI RAW10/RAW12/RAW16 decoder (SSOT,):
    /// Decodes compact final partial groups identically to `cam_raw_io::unpack_raw` and Pass 1 WGSL
    /// (`b + (width & 3)` for RAW10 tail, `b + 1` for RAW12 tail — never reading trailing row padding!).
    #[inline]
    pub fn unpack_sample(self, packed: &[u8], x: usize, y: usize, width: usize, row_stride: usize) -> f32 {
        let rb = y * row_stride;
        match self {
            Self::Raw10Mipi => {
                let full_px = (width >> 2) << 2;
                if x < full_px {
                    let b = rb + (x >> 2) * 5;
                    let rem = x & 3;
                    let msb = packed.get(b + rem).copied().unwrap_or(0) as u32;
                    let lsb = packed.get(b + 4).copied().unwrap_or(0) as u32;
                    ((msb << 2) | ((lsb >> (rem * 2)) & 3)) as f32
                } else {
                    let tail_rem = width & 3;
                    let b = rb + (full_px >> 2) * 5;
                    let rem = x - full_px;
                    let msb = packed.get(b + rem).copied().unwrap_or(0) as u32;
                    let lsb = packed.get(b + tail_rem).copied().unwrap_or(0) as u32;
                    ((msb << 2) | ((lsb >> (rem * 2)) & 3)) as f32
                }
            }
            Self::Raw12Mipi => {
                let full_px = (width >> 1) << 1;
                if x < full_px {
                    let b = rb + (x >> 1) * 3;
                    let rem = x & 1;
                    let msb = packed.get(b + rem).copied().unwrap_or(0) as u32;
                    let lsb = packed.get(b + 2).copied().unwrap_or(0) as u32;
                    ((msb << 4) | ((lsb >> (rem * 4)) & 0xF)) as f32
                } else {
                    let b = rb + (full_px >> 1) * 3;
                    let msb = packed.get(b).copied().unwrap_or(0) as u32;
                    let lsb = packed.get(b + 1).copied().unwrap_or(0) as u32;
                    ((msb << 4) | (lsb & 0xF)) as f32
                }
            }
            Self::Raw16Unpacked => {
                let b = rb + x * 2;
                let lo = packed.get(b).copied().unwrap_or(0);
                let hi = packed.get(b + 1).copied().unwrap_or(0);
                u16::from_le_bytes([lo, hi]) as f32
            }
        }
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn max_sensor_code(self) -> u16 {
        match self {
            Self::Raw10Mipi => 1023,
            Self::Raw12Mipi => 4095,
            Self::Raw16Unpacked => 65535,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct OisSample {
    pub timestamp_ns: i64,
    pub shift_x: f32,
    pub shift_y: f32,
}

/// Unified Capture + ISP per-frame radiometric and optical metadata contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameRadiometry {
    pub width: u32,
    pub height: u32,
    pub row_stride: u32,
    pub raw_format: RawFormat,
    pub cfa_pattern: CfaPattern,
    /// [top, left, bottom, right] active sensor region.
    pub active_crop: [u32; 4],
    /// 2x2 CFA phase black levels in row-major order [(0,0), (1,0), (0,1), (1,1)].
    pub black_level_cfa: [f32; 4],
    /// 2x2 CFA phase white levels in sensor DN.
    pub white_level_cfa: [f32; 4],
    /// Conservative per-phase saturation ceiling used BEFORE LSC & WB for highlight recovery.
    pub ceiling_cfa: [f32; 4],
    /// DNG Tag 50728 AsShotNeutral (inverse WB multipliers, normalized so G=1.0).
    pub as_shot_neutral: [f64; 3],
    /// DNG Tag 50727 AnalogBalance.
    pub analog_balance: [f64; 3],
    /// DNG Tag 50730 BaselineExposure in EV.
    pub baseline_exposure_ev: f32,
    /// DNG Tag 50721 ColorMatrix1 (XYZ D50 -> Camera).
    pub color_matrix_1: [[f64; 3]; 3],
    /// DNG Tag 50722 ColorMatrix2 (XYZ D50 -> Camera).
    pub color_matrix_2: [[f64; 3]; 3],
    /// DNG Tag 50778 CalibrationIlluminant1 (17 = StdA 2856K).
    pub illuminant_1: u16,
    /// DNG Tag 50779 CalibrationIlluminant2 (21 = D65 6504K).
    pub illuminant_2: u16,
    /// Optional DNG Tag 50964 ForwardMatrix1 (must pass fake-HAL guard).
    pub forward_matrix_1: Option<[[f64; 3]; 3]>,
    /// Optional DNG Tag 50965 ForwardMatrix2 (must pass fake-HAL guard).
    pub forward_matrix_2: Option<[[f64; 3]; 3]>,
    /// LensShadingMap dimensions [rows, cols].
    pub lsc_grid_dims: [u16; 2],
    /// LensShadingMap gains stored as 4 contiguous planes of length `rows * cols`
    /// ordered by CFA phase [(0,0), (1,0), (0,1), (1,1)].
    pub lsc_gains_4phase: Vec<f32>,
    pub exposure_ns: u64,
    pub iso: u32,
    pub focus_diopter: f32,
    pub focal_length_mm: f32,
    pub f_number: f32,
    pub timestamp_ns: i64,
    pub ois_samples: Vec<OisSample>,
    pub observed_vendor_hdr_bits: u32,
    pub lens_id: String,
    pub camera_model: String,
    pub orientation: u16,
    /// Per-CFA `[S_i, O_i]` noise profile from Android `SENSOR_NOISE_PROFILE` (`Var = S*x + O`).
    #[serde(default)]
    pub noise_profile: [[f64; 2]; 4],
    /// Hot/bad pixel coordinates `[x, y]` from `STATISTICS_HOT_PIXEL_MAP`.
    #[serde(default)]
    pub hot_pixels: Vec<[u32; 2]>,
    /// Android `CONTROL_POST_RAW_SENSITIVITY_BOOST` (100 = 0 EV, 200 = +1 EV, etc.).
    #[serde(default = "default_post_raw_boost")]
    pub post_raw_sensitivity_boost: u32,
    /// Optional Android `LENS_INTRINSIC_CALIBRATION` `[f_x, f_y, c_x, c_y, s]`.
    #[serde(default)]
    pub lens_intrinsic: Option<[f32; 5]>,
    /// Optional Android `LENS_DISTORTION` `[k1, k2, k3, k4, k5]`.
    #[serde(default)]
    pub lens_distortion: Option<[f32; 5]>,
    /// Radial TCA polynomial for Red channel: `r' = r * (c0 + c1*r^2 + c2*r^4)`.
    #[serde(default = "default_identity_poly")]
    pub tca_red_poly: [f64; 3],
    /// Radial TCA polynomial for Blue channel: `r' = r * (c0 + c1*r^2 + c2*r^4)`.
    #[serde(default = "default_identity_poly")]
    pub tca_blue_poly: [f64; 3],
    /// Capture wall-clock timestamp formatted for EXIF (`"YYYY:MM:DD HH:MM:SS"` in device local timezone).
    /// Retained field name `capture_datetime_utc` for JSON wire backward compatibility.
    #[serde(default)]
    pub capture_datetime_utc: String,
    /// Optional EXIF 2.31 local timezone offset (`"+08:00"`, `"-05:00"`, etc.) for OffsetTime* (36880/36881/36882).
    #[serde(default)]
    pub capture_datetime_offset: String,
    /// True when single-exposure sensor hardware HDR (LOFIC or DCG) was active for this frame.
    #[serde(default)]
    pub hdr_dcg_active: bool,
    /// Active single-exposure sensor hardware HDR mode (`"LOFIC"`, `"DCG"`, or `"OFF"`/empty).
    #[serde(default)]
    pub hw_hdr_mode: String,
    /// Normalized `[x0, y0, x1, y1]` (`0..1`) face ROIs from Spectra ISP hardware face detection ASIC.
    #[serde(default)]
    pub face_rois: Vec<[f32; 4]>,
    /// Optional 65-sample `sqrt`-spaced (`x_i = (i/64)^2`) HAL `CaptureResult.TONEMAP_CURVE`
    /// mapping `[0..1]` linear -> `[0..1]` OETF for exact WYSIWYG viewfinder parity in `DrtMode::Standard`.
    #[serde(default)]
    pub hal_tonemap_curve: Vec<f32>,
    /// Optional 12-percentile `[p02, p05, p10..p90, p95]` (or legacy 9/11-pt) pre-LUT
    /// Display P3 luminance OETF quantiles sampled from the live Spectra ISP viewfinder at shutter
    /// press for exact black-level, highlight & ADRC/LTM WYSIWYG sync.
    #[serde(default)]
    pub vf_prelut_luma_quantiles: Vec<f32>,
    /// Optional 192-element (`16×12`, row-major `gy * 16 + gx`) pre-LUT Display P3 OETF spatial
    /// luminance grid sampled from the live viewfinder in RAW sensor-crop `(u, v)` orientation.
    #[serde(default)]
    pub vf_prelut_grid_16x12: Vec<f32>,
    /// Optional 576-element (`16×12×3`, interleaved RGB, row-major `(gy * 16 + gx) * 3 + c`)
    /// pre-LUT Display P3 OETF spatial RGB grid sampled from the live viewfinder in RAW sensor-crop
    /// `(u, v)` orientation for closed-form Tikhonov-IRLS 3×3 linear color alignment (`M_sync`).
    #[serde(default)]
    pub vf_prelut_rgb_16x12: Vec<f32>,
    /// Optional DNG Tag 50723 CameraCalibration1 (Android `SENSOR_CALIBRATION_TRANSFORM1`).
    #[serde(default)]
    pub calibration_transform_1: Option<[[f64; 3]; 3]>,
    /// Optional DNG Tag 50724 CameraCalibration2 (Android `SENSOR_CALIBRATION_TRANSFORM2`).
    #[serde(default)]
    pub calibration_transform_2: Option<[[f64; 3]; 3]>,
    /// Optional live Spectra ISP `CaptureResult.COLOR_CORRECTION_TRANSFORM` (WB'd sensor -> linear sRGB).
    #[serde(default)]
    pub hal_color_transform: Option<[[f64; 3]; 3]>,
    /// Optional live Spectra ISP `CaptureResult.COLOR_CORRECTION_GAINS` `[R, Geven, Godd, B]`.
    #[serde(default)]
    pub hal_color_gains: Option<[f32; 4]>,
    /// Optional fallback midtone EV implied by `TONEMAP_CURVE` when a non-HAL DRT (`OpenDrt`/`AgX`) runs without VF quantiles.
    #[serde(default)]
    pub hal_curve_ev: f32,
    /// Optional log2 exposure delta `log2((prev_exp*prev_iso*prev_boost)/(still_exp*still_iso*still_boost))`
    /// between the live viewfinder frame and still RAW frame.
    #[serde(default)]
    pub preview_still_ev_delta: f32,
    /// Optional physical sensor pixel pitch in micrometers (`sensorPhysicalSizeMm * 1000 / activeArrayWidth`).
    /// When `<= 0.0`, optics fall back to focal-length heuristic (`1.28 µm` tele, `2.00 µm` wide).
    #[serde(default)]
    pub sensor_pitch_um: f32,
    /// Optional positive digital shadow lift (EV) caused by negative `ettr_pullback_ev` being
    /// restored in Pass 2 so denoise variance scales with the true displayed noise floor.
    #[serde(default)]
    pub ettr_lift_ev: f32,
    /// Color space of the live Camera2 preview stream (`Srgb` vs `DisplayP3`) so Pass 2 applies
    /// per-channel HAL tonemapping in the exact same working space as Spectra ISP.
    #[serde(default)]
    pub preview_color_space: Option<OutputColorSpace>,
    /// True when `hal_color_gains` came from the same frame (or AWB-locked sequence) as
    /// `as_shot_neutral`, making differential gain folding algebraically exact.
    #[serde(default = "default_true")]
    pub hal_gains_same_frame: bool,
    /// Optional absolute mired shift (`|1e6/cct_solved - 1e6/cct_hal|`) populated when custom AWB
    /// overrides `as_shot_neutral`, letting CCM selection cleanly switch to calibrated DNG matrices
    /// whenever the solved illuminant diverges significantly (`> 80 mired`) from HAL's CCM.
    #[serde(default)]
    pub awb_cct_delta_mired: f32,
    /// Optional signed age in milliseconds (`vf_timestamp - raw_timestamp`, or magnitude for legacy)
    /// of the viewfinder snapshot attached to this frame (`-1` when unspecified/offline; `|age| > 250 ms` gates ADRC/LTM).
    #[serde(default = "default_neg_one")]
    pub vf_snap_age_ms: i32,
    /// Optional monotonic acquisition age in milliseconds of the sampled VF payload (`-1` when unknown).
    #[serde(default = "default_neg_one")]
    pub vf_payload_age_ms: i32,
    /// True when `vf_snap_age_ms` came from a valid Camera2 sensor timestamp (false when unknown; never silently 0).
    #[serde(default = "default_true")]
    pub vf_sensor_ts_valid: bool,
    /// Physically measured shutter-only photon push in EV (`log2(t_achieved / t_unpushed)`) when
    /// asymmetric backlit bracketing is active (`0.0` otherwise). Strictly separate from `wysiwyg_baseline_ev`.
    #[serde(default)]
    pub backlit_push_achieved_ev: f32,
    /// Optional unpushed base exposure time (ns) when asymmetric backlit bracketing is active,
    /// allowing burst reference reselection to recompute exact measured shutter-only photon gain
    /// directly from the selected reference frame's delivered `(exposure_ns, iso, post_raw_sensitivity_boost)`.
    #[serde(default)]
    pub unpushed_base_exposure_ns: u64,
    /// Optional unpushed base ISO corresponding to `unpushed_base_exposure_ns`.
    #[serde(default)]
    pub unpushed_base_iso: u32,
    /// Optional unpushed base `CONTROL_POST_RAW_SENSITIVITY_BOOST` corresponding to `unpushed_base_exposure_ns`.
    #[serde(default = "default_post_raw_boost")]
    pub unpushed_base_boost: u32,
    /// True when `(exposure_ns, iso, post_raw_sensitivity_boost)` are all genuinely measured by HAL
    /// (or known fixed-unity on devices without boost); false if ANY fell back to a default placeholder
    ///.
    #[serde(default = "default_true")]
    pub exposure_measured_valid: bool,
    /// True when `baseline_exposure_ev` was explicitly computed/measured for THIS frame (even when its
    /// numeric value is `0.0`, e.g. an unpushed 20 ms base against a 20 ms anchor), preventing burst
    /// metadata inheritance from clobbering a valid selected `0.0` baseline with a donor's pullback!
    #[serde(default)]
    pub baseline_exposure_valid: bool,
    /// True when this frame's capture request role is eligible for backlit shutter-push photon credit
    /// (`false` for explicitly requested short brackets, even if HAL lagged and delivered normal shutter).
    #[serde(default = "default_true")]
    pub backlit_push_eligible: bool,
    /// Optional 35mm-equivalent focal length in mm for EXIF `FocalLengthIn35mmFilm` (Tag 41989).
    #[serde(default)]
    pub focal_length_35mm: u16,
    /// Optional lens model descriptor for EXIF `LensModel` (Tag 42036).
    #[serde(default)]
    pub lens_model: String,
    /// Optional fractional second digits (e.g. `"042"`, no decimal point) for EXIF `SubSecTime*` (37521/37522).
    #[serde(default)]
    pub capture_subsec: String,
}

fn default_neg_one() -> i32 {
    -1
}

fn default_true() -> bool {
    true
}

fn default_post_raw_boost() -> u32 {
    100
}

fn default_identity_poly() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}

/// Detects bogus placeholder `ForwardMatrix` values often emitted by Android HAL `DngCreator`
/// (e.g. identity matrix, zero matrix, or baked sRGB/P3-to-XYZ D50 matrix).
/// Delegates directly to `cam-colorimetry` single source of truth.
#[inline]
pub fn is_placeholder_forward_matrix(m: &[[f64; 3]; 3]) -> bool {
    cam_colorimetry::is_placeholder_forward_matrix(m)
}

impl FrameRadiometry {
    /// Returns `true` when `vf_prelut_luma_quantiles` carries valid 9-pt (`[p10..p90]`),
    /// 11-pt (`[p02, p05, p10..p90]`), or 12-pt (`[p02, p05, p10..p90, p95]`) viewfinder quantiles
    /// AND the viewfinder snapshot satisfies the unified 250 ms freshness contract:
    /// - Online sensor-timestamped (`vf_sensor_ts_valid == true` and `vf_payload_age_ms >= 0`):
    ///   `|vf_snap_age_ms| <= 250` (a true `-1 ms` pre-shutter delta is valid and never collides
    ///   with the legacy offline sentinel!).
    /// - Legacy/offline fixture (`vf_sensor_ts_valid == true`, `vf_snap_age_ms == -1`, `vf_payload_age_ms < 0`):
    ///   accepted for backward compatibility with offline unit fixtures.
    /// - Monotonic fallback (`vf_sensor_ts_valid == false`): requires bounded `vf_payload_age_ms in 0..=250`.
    #[inline]
    pub fn has_vf_quantiles(&self) -> bool {
        if !matches!(self.vf_prelut_luma_quantiles.len(), 9 | 11 | 12) {
            return false;
        }
        if self.vf_sensor_ts_valid {
            if self.vf_snap_age_ms == -1 && self.vf_payload_age_ms < 0 {
                true
            } else {
                self.vf_snap_age_ms.unsigned_abs() <= 250
            }
        } else {
            (0..=250).contains(&self.vf_payload_age_ms)
        }
    }

    /// Measured shutter-only photon collection multiplier `k = 2^backlit_push_achieved_ev` (`>= 1.0`).
    /// Strictly reflects verified sensor exposure increase (never conflated with `wysiwyg_baseline_ev`).
    #[inline]
    pub fn achieved_shutter_photon_gain(&self) -> f32 {
        if self.backlit_push_achieved_ev.is_finite() && self.backlit_push_achieved_ev > 0.0 {
            2.0_f32.powf(self.backlit_push_achieved_ev.clamp(0.0, 1.5))
        } else {
            1.0
        }
    }

    /// Returns WB multipliers [r_gain, g_gain, b_gain] normalized so G = 1.0.
    pub fn wb_gains(&self) -> [f32; 3] {
        let nr = self.as_shot_neutral[0].max(1e-6);
        let ng = self.as_shot_neutral[1].max(1e-6);
        let nb = self.as_shot_neutral[2].max(1e-6);
        [(ng / nr) as f32, 1.0, (ng / nb) as f32]
    }

    /// Combines `baseline_exposure_ev` with `CONTROL_POST_RAW_SENSITIVITY_BOOST` in EV.
    pub fn effective_baseline_ev(&self) -> f32 {
        let boost = (self.post_raw_sensitivity_boost.max(1) as f32) / 100.0;
        self.baseline_exposure_ev + boost.log2()
    }

    /// Linear digital boost factor `>= 1.0` from `CONTROL_POST_RAW_SENSITIVITY_BOOST`
    /// (`100` -> `1.0`, `200` -> `2.0`, clamped to `[1.0, 8.0]`). Exact no-op when `<= 100`.
    #[inline]
    pub fn post_raw_boost_gain(&self) -> f32 {
        ((self.post_raw_sensitivity_boost.max(100) as f32) / 100.0).clamp(1.0, 8.0)
    }

    /// Non-negative post-RAW digital boost in EV (`0.0` when `post_raw_sensitivity_boost <= 100`).
    #[inline]
    pub fn post_raw_boost_ev(&self) -> f32 {
        self.post_raw_boost_gain().log2().max(0.0)
    }

    /// Combines `effective_baseline_ev()` with non-ETTR `preview_still_ev_delta` (rendering-only
    /// WYSIWYG alignment — never written into DNG `BaselineExposure` Tag 50730).
    pub fn wysiwyg_baseline_ev(&self) -> f32 {
        let delta = if self.preview_still_ev_delta.is_finite() {
            self.preview_still_ev_delta.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        self.effective_baseline_ev() + delta
    }

    /// Returns measured sensor pixel pitch in micrometers when populated, otherwise focal-length heuristic
    /// calibrated for mobile multi-sensor baselines (`1x = 2.00 µm` binned, `5x = 1.28 µm`).
    pub fn effective_pixel_pitch_um(&self) -> f32 {
        if self.sensor_pitch_um.is_finite() && self.sensor_pitch_um > 0.3 && self.sensor_pitch_um < 20.0 {
            self.sensor_pitch_um
        } else if self.focal_length_mm > 11.0 {
            1.28
        } else {
            2.00
        }
    }

    /// Returns non-negative digital shadow lift EV (clamped to `[0, 2.5]`) applied by ETTR pullback.
    pub fn effective_ettr_lift_ev(&self) -> f32 {
        if self.ettr_lift_ev.is_finite() {
            self.ettr_lift_ev.clamp(0.0, 2.5)
        } else {
            0.0
        }
    }

    /// Returns measured `SENSOR_NOISE_PROFILE` if valid, otherwise a physically scaled ISO fallback.
    /// Floors any individual zero/tiny CFA phase (e.g. front-camera R read-noise `0.0`) to `0.25×`
    /// the mean of valid phases so burst/SR2x dark-pixel variance never collapses to `1e-7`.
    pub fn effective_noise_profile(&self) -> [[f64; 2]; 4] {
        let gain = (self.iso.max(50) as f64) / 100.0;
        let s_fb = 1.4e-4 * gain;
        let o_fb = 2.5e-6 * gain * gain;
        let has_valid = self
            .noise_profile
            .iter()
            .any(|p| p[0].is_finite() && p[1].is_finite() && (p[0] > 0.0 || p[1] > 0.0));
        if !has_valid {
            return [[s_fb, o_fb]; 4];
        }
        let (mut sum_s, mut cnt_s) = (0.0f64, 0u32);
        let (mut sum_o, mut cnt_o) = (0.0f64, 0u32);
        for p in &self.noise_profile {
            if p[0].is_finite() && p[0] > 0.0 {
                sum_s += p[0];
                cnt_s += 1;
            }
            if p[1].is_finite() && p[1] > 0.0 {
                sum_o += p[1];
                cnt_o += 1;
            }
        }
        let s_floor = if cnt_s > 0 { 0.25 * (sum_s / cnt_s as f64) } else { s_fb };
        let o_floor = if cnt_o > 0 { 0.25 * (sum_o / cnt_o as f64) } else { o_fb };
        let mut out = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let s = self.noise_profile[i][0];
            let o = self.noise_profile[i][1];
            out[i][0] = if s.is_finite() && s >= s_floor { s } else { s_floor };
            out[i][1] = if o.is_finite() && o >= o_floor { o } else { o_floor };
        }
        out
    }

    /// Returns Green-channel `(S_green, O_green)` noise profile averaged across both Green CFA phases.
    pub fn green_noise_profile(&self) -> (f64, f64) {
        let np = self.effective_noise_profile();
        let phases = self.cfa_pattern.rgb_phases();
        let g0 = phases[1];
        let g1 = phases[2];
        (0.5 * (np[g0][0] + np[g1][0]), 0.5 * (np[g0][1] + np[g1][1]))
    }

    /// Returns `(g_center, g_corner)` average Green-phase LSC gains for radial noise-variance scaling.
    pub fn lsc_center_corner_gains(&self) -> (f32, f32) {
        if !self.has_valid_lsc() {
            return (1.0, 1.0);
        }
        let phases = self.cfa_pattern.rgb_phases();
        let g0 = phases[1];
        let g1 = phases[2];
        let center = 0.5 * (self.sample_lsc(g0, 0.5, 0.5) + self.sample_lsc(g1, 0.5, 0.5));
        let mut corner = center;
        for (u, v) in [(0.0f32, 0.0f32), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let gc = 0.5 * (self.sample_lsc(g0, u, v) + self.sample_lsc(g1, u, v));
            corner = corner.max(gc);
        }
        (center.clamp(0.5, 16.0), corner.clamp(center.max(0.5), 16.0))
    }

    pub fn has_valid_lsc(&self) -> bool {
        let rows = self.lsc_grid_dims[0] as usize;
        let cols = self.lsc_grid_dims[1] as usize;
        if rows == 0 || cols == 0 {
            return false;
        }
        let expected = 4 * rows * cols;
        self.lsc_gains_4phase.len() == expected
            && self
                .lsc_gains_4phase
                .iter()
                .all(|&g| g.is_finite() && g > 0.0 && g <= 64.0)
    }

    /// Bilinear sample of the 4-phase LSC map at normalized coordinate (u, v) in [0, 1].
    pub fn sample_lsc(&self, phase: usize, u: f32, v: f32) -> f32 {
        if !self.has_valid_lsc() || phase >= 4 {
            return 1.0;
        }
        let rows = self.lsc_grid_dims[0] as usize;
        let cols = self.lsc_grid_dims[1] as usize;
        let base = phase * rows * cols;
        let gx = (u.clamp(0.0, 1.0) * (cols.saturating_sub(1)) as f32).min((cols - 1) as f32);
        let gy = (v.clamp(0.0, 1.0) * (rows.saturating_sub(1)) as f32).min((rows - 1) as f32);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(cols - 1);
        let y1 = (y0 + 1).min(rows - 1);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let g00 = self.lsc_gains_4phase[base + y0 * cols + x0];
        let g10 = self.lsc_gains_4phase[base + y0 * cols + x1];
        let g01 = self.lsc_gains_4phase[base + y1 * cols + x0];
        let g11 = self.lsc_gains_4phase[base + y1 * cols + x1];
        let top = g00 + (g10 - g00) * fx;
        let bot = g01 + (g11 - g01) * fx;
        top + (bot - top) * fy
    }

    /// Applies a per-lens measured `CameraCalibrationProfile` (CM1/2, FM1/2, BL offset, focus-interpolated TCA).
    pub fn apply_calibration(&mut self, prof: &crate::CameraCalibrationProfile) {
        self.illuminant_1 = prof.illuminant_1;
        self.illuminant_2 = prof.illuminant_2;
        self.color_matrix_1 = prof.color_matrix_1;
        self.color_matrix_2 = prof.color_matrix_2;
        if prof.forward_matrix_1.is_some() {
            self.forward_matrix_1 = prof.forward_matrix_1;
        }
        if prof.forward_matrix_2.is_some() {
            self.forward_matrix_2 = prof.forward_matrix_2;
        }
        for i in 0..4 {
            self.black_level_cfa[i] = (self.black_level_cfa[i] + prof.black_level_offset_cfa[i]).max(0.0);
        }
        if !prof.tca_radial.is_empty() {
            let mut entries = prof.tca_radial.clone();
            entries.sort_by(|a, b| {
                a.focus_diopter
                    .partial_cmp(&b.focus_diopter)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let d = self.focus_diopter;
            if d <= entries[0].focus_diopter || entries.len() == 1 {
                self.tca_red_poly = entries[0].red_poly;
                self.tca_blue_poly = entries[0].blue_poly;
            } else if d >= entries[entries.len() - 1].focus_diopter {
                let last = &entries[entries.len() - 1];
                self.tca_red_poly = last.red_poly;
                self.tca_blue_poly = last.blue_poly;
            } else {
                for w in entries.windows(2) {
                    if d >= w[0].focus_diopter && d <= w[1].focus_diopter {
                        let span = (w[1].focus_diopter - w[0].focus_diopter).max(1e-6);
                        let t = ((d - w[0].focus_diopter) / span).clamp(0.0, 1.0) as f64;
                        for k in 0..3 {
                            self.tca_red_poly[k] =
                                w[0].red_poly[k] + (w[1].red_poly[k] - w[0].red_poly[k]) * t;
                            self.tca_blue_poly[k] =
                                w[0].blue_poly[k] + (w[1].blue_poly[k] - w[0].blue_poly[k]) * t;
                        }
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfa_pattern_bytes_and_phases() {
        assert_eq!(CfaPattern::Rggb.dng_bytes(), [0, 1, 1, 2]);
        assert_eq!(CfaPattern::Bggr.color_at(0, 0), 2);
        assert_eq!(CfaPattern::Bggr.color_at(1, 1), 0);
        assert_eq!(CfaPattern::Grbg.color_at(1, 0), 0);
        assert_eq!(CfaPattern::Gbrg.color_at(1, 0), 2);
    }

    #[test]
    fn lsc_bilinear_works() {
        let rad = FrameRadiometry {
            width: 16,
            height: 16,
            row_stride: 32,
            raw_format: RawFormat::Raw16Unpacked,
            cfa_pattern: CfaPattern::Rggb,
            active_crop: [0, 0, 16, 16],
            black_level_cfa: [64.0; 4],
            white_level_cfa: [1023.0; 4],
            ceiling_cfa: [1023.0; 4],
            as_shot_neutral: [0.5, 1.0, 0.625],
            analog_balance: [1.0, 1.0, 1.0],
            baseline_exposure_ev: 0.0,
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            color_matrix_2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            illuminant_1: 17,
            illuminant_2: 21,
            forward_matrix_1: None,
            forward_matrix_2: None,
            lsc_grid_dims: [2, 2],
            lsc_gains_4phase: vec![
                1.0, 2.0, 3.0, 4.0, // p0
                1.0, 1.0, 1.0, 1.0, // p1
                1.0, 1.0, 1.0, 1.0, // p2
                1.0, 1.0, 1.0, 1.0, // p3
            ],
            exposure_ns: 10_000_000,
            iso: 100,
            focus_diopter: 0.0,
            focal_length_mm: 5.5,
            f_number: 1.68,
            timestamp_ns: 0,
            ois_samples: Vec::new(),
            observed_vendor_hdr_bits: 0,
            lens_id: "0".into(),
            camera_model: "Rawstock Test Camera".into(),
            orientation: 1,
            noise_profile: [[0.0; 2]; 4],
            hot_pixels: Vec::new(),
            post_raw_sensitivity_boost: 100,
            lens_intrinsic: None,
            lens_distortion: None,
            tca_red_poly: [1.0, 0.0, 0.0],
            tca_blue_poly: [1.0, 0.0, 0.0],
            capture_datetime_utc: String::new(),
            capture_datetime_offset: String::new(),
            hdr_dcg_active: false,
            hw_hdr_mode: String::new(),
            face_rois: Vec::new(),
            hal_tonemap_curve: Vec::new(),
            vf_prelut_luma_quantiles: Vec::new(),
            vf_prelut_grid_16x12: Vec::new(),
            vf_prelut_rgb_16x12: Vec::new(),
            calibration_transform_1: None,
            calibration_transform_2: None,
            hal_color_transform: None,
            hal_color_gains: None,
            hal_curve_ev: 0.0,
            preview_still_ev_delta: 0.0,
            sensor_pitch_um: 0.0,
            ettr_lift_ev: 0.0,
            preview_color_space: None,
            hal_gains_same_frame: true,
            awb_cct_delta_mired: 0.0,
            vf_snap_age_ms: -1,
            vf_payload_age_ms: -1,
            vf_sensor_ts_valid: true,
            backlit_push_achieved_ev: 0.0,
            unpushed_base_exposure_ns: 0,
            unpushed_base_iso: 0,
            unpushed_base_boost: 100,
            exposure_measured_valid: true,
            baseline_exposure_valid: false,
            backlit_push_eligible: true,
            focal_length_35mm: 0,
            lens_model: String::new(),
            capture_subsec: String::new(),
        };
        assert!((rad.sample_lsc(0, 0.5, 0.5) - 2.5).abs() < 1e-5);
        let gains = rad.wb_gains();
        assert!((gains[0] - 2.0).abs() < 1e-5);
        assert!((gains[2] - 1.6).abs() < 1e-5);
    }

    #[test]
    fn lsc_channel_remap_all_cfa_patterns() {
        let rggb = [1.1f32, 1.2, 1.3, 1.4]; // R, Geven (y=0), Godd (y=1), B
        let p_rggb = CfaPattern::Rggb.map_rggb_channels_to_phases(&rggb, 1);
        assert_eq!(p_rggb, [1.1, 1.2, 1.3, 1.4]);
        let p_grbg = CfaPattern::Grbg.map_rggb_channels_to_phases(&rggb, 1);
        assert_eq!(p_grbg, [1.2, 1.1, 1.4, 1.3]);
        let p_gbrg = CfaPattern::Gbrg.map_rggb_channels_to_phases(&rggb, 1);
        assert_eq!(p_gbrg, [1.2, 1.4, 1.1, 1.3]);
        let p_bggr = CfaPattern::Bggr.map_rggb_channels_to_phases(&rggb, 1);
        assert_eq!(p_bggr, [1.4, 1.2, 1.3, 1.1]);
        // Verify mapped phase values match CFA color AND Geven (row 0) vs Godd (row 1) for every pattern!
        for cfa in [CfaPattern::Rggb, CfaPattern::Grbg, CfaPattern::Gbrg, CfaPattern::Bggr] {
            let m = cfa.map_rggb_channels_to_phases(&rggb, 1);
            for y in 0..2 {
                for x in 0..2 {
                    let ph = cfa.phase_at(x, y);
                    let col = cfa.color_at(x, y);
                    if col == 0 {
                        assert_eq!(m[ph], 1.1, "{cfa:?} R mismatch at ({x},{y})");
                    } else if col == 2 {
                        assert_eq!(m[ph], 1.4, "{cfa:?} B mismatch at ({x},{y})");
                    } else if y == 0 {
                        assert_eq!(m[ph], 1.2, "{cfa:?} Geven mismatch at ({x},{y})");
                    } else {
                        assert_eq!(m[ph], 1.3, "{cfa:?} Godd mismatch at ({x},{y})");
                    }
                }
            }
        }
    }

    #[test]
    fn effective_noise_profile_floors_zero_phase_and_preserves_valid_4phase() {
        let mut rad = FrameRadiometry {
            width: 64,
            height: 64,
            row_stride: 128,
            raw_format: RawFormat::Raw16Unpacked,
            cfa_pattern: CfaPattern::Gbrg,
            black_level_cfa: [64.0; 4],
            white_level_cfa: [1023.0; 4],
            ceiling_cfa: [1023.0; 4],
            analog_balance: [1.0; 3],
            as_shot_neutral: [0.5, 1.0, 0.6],
            baseline_exposure_ev: 0.0,
            active_crop: [0, 0, 64, 64],
            illuminant_1: 17,
            illuminant_2: 21,
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            color_matrix_2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            forward_matrix_1: None,
            forward_matrix_2: None,
            lsc_grid_dims: [1, 1],
            lsc_gains_4phase: vec![1.0; 4],
            exposure_ns: 10_000_000,
            iso: 400,
            focus_diopter: 0.0,
            focal_length_mm: 5.5,
            f_number: 1.68,
            timestamp_ns: 0,
            ois_samples: Vec::new(),
            observed_vendor_hdr_bits: 0,
            lens_id: "1".into(),
            camera_model: "Rawstock Test Camera".into(),
            orientation: 1,
            // Front camera defect: phase 0 read noise O == 0.0 while phases 1..3 are valid.
            noise_profile: [
                [2.0e-4, 0.0],
                [2.2e-4, 4.0e-6],
                [2.1e-4, 4.4e-6],
                [2.3e-4, 3.6e-6],
            ],
            hot_pixels: Vec::new(),
            post_raw_sensitivity_boost: 100,
            lens_intrinsic: None,
            lens_distortion: None,
            tca_red_poly: [1.0, 0.0, 0.0],
            tca_blue_poly: [1.0, 0.0, 0.0],
            capture_datetime_utc: String::new(),
            capture_datetime_offset: String::new(),
            hdr_dcg_active: false,
            hw_hdr_mode: String::new(),
            face_rois: Vec::new(),
            hal_tonemap_curve: Vec::new(),
            vf_prelut_luma_quantiles: Vec::new(),
            vf_prelut_grid_16x12: Vec::new(),
            vf_prelut_rgb_16x12: Vec::new(),
            calibration_transform_1: None,
            calibration_transform_2: None,
            hal_color_transform: None,
            hal_color_gains: None,
            hal_curve_ev: 0.0,
            preview_still_ev_delta: 0.0,
            sensor_pitch_um: 0.0,
            ettr_lift_ev: 0.0,
            preview_color_space: None,
            hal_gains_same_frame: true,
            awb_cct_delta_mired: 0.0,
            vf_snap_age_ms: -1,
            vf_payload_age_ms: -1,
            vf_sensor_ts_valid: true,
            backlit_push_achieved_ev: 0.0,
            unpushed_base_exposure_ns: 0,
            unpushed_base_iso: 0,
            unpushed_base_boost: 100,
            exposure_measured_valid: true,
            baseline_exposure_valid: false,
            backlit_push_eligible: true,
            focal_length_35mm: 0,
            lens_model: String::new(),
            capture_subsec: String::new(),
        };
        let eff = rad.effective_noise_profile();
        // Mean nonzero O across phases 1..3 is 4.0e-6 -> 0.25x floor = 1.0e-6.
        assert!((eff[0][1] - 1.0e-6).abs() < 1e-12, "phase 0 zero read noise not floored: {:?}", eff[0]);
        assert!((eff[1][1] - 4.0e-6).abs() < 1e-12);
        assert!((eff[2][1] - 4.4e-6).abs() < 1e-12);
        assert!((eff[3][1] - 3.6e-6).abs() < 1e-12);

        // Valid rear 4-phase sensor must pass through untouched.
        rad.noise_profile[0][1] = 3.8e-6;
        let rear = rad.effective_noise_profile();
        assert_eq!(rear, rad.noise_profile);
    }

    #[test]
    fn v220_r2_vf_freshness_contract_signed_neg1_and_stale_mono() {
        let mut rad = FrameRadiometry {
            width: 64, height: 64, row_stride: 128,
            raw_format: RawFormat::Raw16Unpacked, cfa_pattern: CfaPattern::Rggb,
            active_crop: [0, 0, 64, 64], black_level_cfa: [64.0; 4], white_level_cfa: [1023.0; 4],
            ceiling_cfa: [1023.0; 4], as_shot_neutral: [0.5, 1.0, 0.5], analog_balance: [1.0; 3],
            baseline_exposure_ev: 0.0, color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            color_matrix_2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            illuminant_1: 17, illuminant_2: 21, forward_matrix_1: None, forward_matrix_2: None,
            lsc_grid_dims: [1, 1], lsc_gains_4phase: vec![1.0; 4], noise_profile: [[1e-4, 1e-5]; 4],
            hot_pixels: Vec::new(), post_raw_sensitivity_boost: 100, lens_intrinsic: None,
            lens_distortion: None, tca_red_poly: [1.0, 0.0, 0.0], tca_blue_poly: [1.0, 0.0, 0.0],
            exposure_ns: 10_000_000, iso: 100, focus_diopter: 0.0, focal_length_mm: 5.5,
            f_number: 1.8, timestamp_ns: 0, ois_samples: Vec::new(), observed_vendor_hdr_bits: 0,
            lens_id: "0".into(), camera_model: "Rawstock".into(), orientation: 1,
            capture_datetime_utc: String::new(), capture_datetime_offset: String::new(),
            hdr_dcg_active: false, hw_hdr_mode: String::new(), face_rois: Vec::new(),
            hal_tonemap_curve: Vec::new(), vf_prelut_luma_quantiles: vec![0.1; 12],
            vf_prelut_grid_16x12: Vec::new(), vf_prelut_rgb_16x12: Vec::new(),
            calibration_transform_1: None, calibration_transform_2: None,
            hal_color_transform: None, hal_color_gains: None, hal_curve_ev: 0.0,
            preview_still_ev_delta: 0.0, sensor_pitch_um: 0.0, ettr_lift_ev: 0.0,
            preview_color_space: None, hal_gains_same_frame: true, awb_cct_delta_mired: 0.0,
            vf_snap_age_ms: -1, vf_payload_age_ms: -1, vf_sensor_ts_valid: true,
            backlit_push_achieved_ev: 0.0, unpushed_base_exposure_ns: 0,
            unpushed_base_iso: 0, unpushed_base_boost: 100, exposure_measured_valid: true,
            baseline_exposure_valid: false, backlit_push_eligible: true,
            focal_length_35mm: 0, lens_model: String::new(), capture_subsec: String::new(),
        };
        // 1. Offline/legacy fixture (`ts_valid=true, snap=-1, payload=-1`) -> valid!
        assert!(rad.has_vf_quantiles());
        // 2. Online true pre-shutter `-1 ms` match -> valid (no sentinel collision!)
        rad.vf_sensor_ts_valid = true;
        rad.vf_snap_age_ms = -1;
        rad.vf_payload_age_ms = 12;
        assert!(rad.has_vf_quantiles());
        // 3. Online stale sensor match (`-300 ms`) -> rejected!
        rad.vf_snap_age_ms = -300;
        assert!(!rad.has_vf_quantiles());
        // 4. Online fresh `ring_mono_fallback` (`ts_valid=false, payload=40`) -> valid!
        rad.vf_sensor_ts_valid = false;
        rad.vf_snap_age_ms = -1;
        rad.vf_payload_age_ms = 40;
        assert!(rad.has_vf_quantiles());
        // 5. Online STALE `ring_mono_fallback` (`ts_valid=false, payload=500`) -> REJECTED!
        rad.vf_payload_age_ms = 500;
        assert!(!rad.has_vf_quantiles());
        // 6. Non-anchor frame (`ts_valid=false, payload=-1`) -> REJECTED!
        rad.vf_payload_age_ms = -1;
        assert!(!rad.has_vf_quantiles());
    }
}
