//! Single source of truth for cross-crate color/HDR constants and JNI JSON wire contracts.

use cam_colorimetry::{
    DisplayP3, Srgb, ColorPrimaries, DISPLAY_P3_TO_SRGB_F64, SRGB_TO_DISPLAY_P3_F64,
};
use crate::recipe::PerfTimings;
use crate::OutputColorSpace;
use serde::{Deserialize, Serialize};

/// Display P3 (SMPTE EG 432-1) relative luminance coefficients (derived from `cam-colorimetry`).
pub const P3_LUM: [f32; 3] = DisplayP3::LUMA_WEIGHTS_F32;

/// sRGB / BT.709 relative luminance coefficients (derived from `cam-colorimetry`).
pub const SRGB_LUM: [f32; 3] = Srgb::LUMA_WEIGHTS_F32;

/// ISO 21496-1 GainMap numerical offset epsilon (`1/256`) shared by CPU, WGSL & JPEG metadata.
pub const HDR_GAINMAP_OFFSET: f32 = 1.0 / 256.0;

/// Exact linear sRGB (D65) -> linear Display P3 (D65) 3x3 matrix (derived from `cam-colorimetry`).
pub const SRGB_TO_DISPLAY_P3_LINEAR: [[f64; 3]; 3] = SRGB_TO_DISPLAY_P3_F64;

/// Exact linear Display P3 (D65) -> linear sRGB (D65) 3x3 matrix (derived from `cam-colorimetry`).
pub const DISPLAY_P3_TO_SRGB_LINEAR: [[f64; 3]; 3] = DISPLAY_P3_TO_SRGB_F64;

#[inline]
pub const fn lum_weights_for_space(space: OutputColorSpace) -> [f32; 3] {
    match space {
        OutputColorSpace::DisplayP3 => P3_LUM,
        OutputColorSpace::Srgb => SRGB_LUM,
    }
}

/// Typed success payload returned over JNI by `processRawCaptureFd` / `processRawBurstFd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureOkResponse {
    pub ok: bool,
    pub timings: PerfTimings,
    pub lut: String,
    pub drt: String,
    #[serde(rename = "baseEv")]
    pub base_ev: f32,
    #[serde(default)]
    pub out_w: u32,
    #[serde(default)]
    pub out_h: u32,
}

impl CaptureOkResponse {
    pub fn new(timings: PerfTimings, lut: String, drt: String, base_ev: f32) -> Self {
        Self { ok: true, timings, lut, drt, base_ev, out_w: 0, out_h: 0 }
    }

    pub fn with_dims(mut self, out_w: u32, out_h: u32) -> Self {
        self.out_w = out_w;
        self.out_h = out_h;
        self
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| r#"{"ok":false,"error":"serialize"}"#.into())
    }
}

/// Typed error payload returned over JNI by capture entrypoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureErrResponse {
    pub ok: bool,
    pub error: String,
}

impl CaptureErrResponse {
    pub fn new(error: impl Into<String>) -> Self {
        Self { ok: false, error: error.into() }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| r#"{"ok":false,"error":"serialize"}"#.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DevelopRecipe, DrtMode, FrameRadiometry, LutMode};

    #[test]
    fn golden_json_contracts_roundtrip_and_match_android_keys() {
        let mut t = PerfTimings::default();
        t.backend = "Vulkan (Adreno 840)".into();
        t.frames_merged = 6;
        t.hdr_headroom_stops = 2.0;
        let ok_json = CaptureOkResponse::new(t, "Amber".into(), "Standard".into(), -0.25).to_json();
        let val: serde_json::Value = serde_json::from_str(&ok_json).expect("valid ok json");
        assert_eq!(val["ok"], true);
        assert_eq!(val["lut"], "Amber");
        assert_eq!(val["drt"], "Standard");
        assert_eq!(val["baseEv"], -0.25);
        assert_eq!(val["timings"]["frames_merged"], 6);
        assert_eq!(val["timings"]["hdr_headroom_stops"], 2.0);
        let parsed: CaptureOkResponse = serde_json::from_str(&ok_json).expect("roundtrip ok");
        assert_eq!(parsed.base_ev, -0.25);

        let err_json = CaptureErrResponse::new("boom").to_json();
        let ev: serde_json::Value = serde_json::from_str(&err_json).expect("valid err json");
        assert_eq!(ev["ok"], false);
        assert_eq!(ev["error"], "boom");

        // Verify minimal recipe payload emitted by Android deserializes cleanly with defaults.
        let minimal_recipe = r#"{
            "drt_mode":"Standard",
            "output_space":"DisplayP3",
            "exposure_ev":0.0,
            "lut_mode":{"DisplayReferred":"DisplayP3"},
            "lut_strength":1.0,
            "highlight_recovery":true,
            "enable_ultrahdr":true,
            "hdr_boost_stops":2.0,
            "jpeg_quality":95,
            "adaptive_blend":[]
        }"#;
        let rec: DevelopRecipe = serde_json::from_str(minimal_recipe).expect("minimal recipe");
        assert_eq!(rec.drt_mode, DrtMode::Standard);
        assert_eq!(rec.lut_mode, LutMode::DisplayReferred(OutputColorSpace::DisplayP3));
        assert_eq!(DevelopRecipe::default().lut_mode, LutMode::DisplayReferred(OutputColorSpace::Srgb));
        assert!(rec.enable_tca_correction);
        assert_eq!(rec.digital_zoom, 1.0);

        // Verify minimal radiometry JSON keys emitted by Camera2Controller parse cleanly.
        let minimal_rad = r#"{
            "width":64,"height":64,"row_stride":128,
            "raw_format":"Raw16Unpacked","cfa_pattern":"Rggb",
            "active_crop":[0,0,64,64],
            "black_level_cfa":[64.0,64.0,64.0,64.0],
            "white_level_cfa":[4095.0,4095.0,4095.0,4095.0],
            "ceiling_cfa":[4095.0,4095.0,4095.0,4095.0],
            "as_shot_neutral":[0.5,1.0,0.625],
            "analog_balance":[1.0,1.0,1.0],
            "baseline_exposure_ev":0.0,
            "color_matrix_1":[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],
            "color_matrix_2":[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],
            "illuminant_1":17,"illuminant_2":21,
            "forward_matrix_1":null,"forward_matrix_2":null,
            "lsc_grid_dims":[1,1],"lsc_gains_4phase":[1.0,1.0,1.0,1.0],
            "exposure_ns":10000000,"iso":100,
            "focus_diopter":0.0,"focal_length_mm":5.5,"f_number":1.68,
            "timestamp_ns":0,"ois_samples":[],"observed_vendor_hdr_bits":0,
            "lens_id":"0","camera_model":"Rawstock Test Camera","orientation":1
        }"#;
        let rad_back: FrameRadiometry = serde_json::from_str(minimal_rad).expect("rad parse");
        assert_eq!(rad_back.width, 64);
    }

    #[test]
    fn p3_and_srgb_matrices_are_inverses() {
        for r in 0..3 {
            for c in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += SRGB_TO_DISPLAY_P3_LINEAR[r][k] * DISPLAY_P3_TO_SRGB_LINEAR[k][c];
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-6, "mismatch at ({r},{c}): {sum}");
            }
        }
    }
}
