use crate::radiometry::CfaPattern;
use serde::{Deserialize, Serialize};

/// Hot-loadable per-sensor calibration profile (JSON).
/// Example camera IDs:
/// - `example_main_23mm` (200MP ISOCELL HP5, 1/1.56", f/1.68, OIS)
/// - `example_tele_5x`   (50MP ISOCELL JN5, 5x periscope, f/3.0, OIS)
/// - `example_uw` (50MP OV50M ultra-wide, f/2.4)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraCalibrationProfile {
    pub camera_id: String,
    pub cfa_pattern: CfaPattern,
    pub illuminant_1: u16,
    pub illuminant_2: u16,
    pub color_matrix_1: [[f64; 3]; 3],
    pub color_matrix_2: [[f64; 3]; 3],
    pub forward_matrix_1: Option<[[f64; 3]; 3]>,
    pub forward_matrix_2: Option<[[f64; 3]; 3]>,
    pub black_level_offset_cfa: [f32; 4],
    pub tca_radial: Vec<FocusTcaEntry>,
    pub noise_profile: Vec<IsoNoiseModel>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusTcaEntry {
    pub focus_diopter: f32,
    pub red_poly: [f64; 3],
    pub blue_poly: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsoNoiseModel {
    pub iso: u32,
    pub shot: [f32; 4],
    pub read: [f32; 4],
    pub row_noise: [f32; 4],
}

impl CameraCalibrationProfile {
    /// Parses a JSON profile from disk content.
    pub fn from_json(s: &str) -> crate::CamResult<Self> {
        serde_json::from_str(s).map_err(|e| crate::CamError::Parse(e.to_string()))
    }

    pub fn to_json_pretty(&self) -> crate::CamResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| crate::CamError::Encode(e.to_string()))
    }
}
