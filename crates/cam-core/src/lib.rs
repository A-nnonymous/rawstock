#![forbid(unsafe_code)]

pub mod calibration;
pub mod contracts;
pub mod radiometry;
pub mod recipe;

pub use calibration::{CameraCalibrationProfile, FocusTcaEntry, IsoNoiseModel};
pub use contracts::{
    lum_weights_for_space, CaptureErrResponse, CaptureOkResponse, DISPLAY_P3_TO_SRGB_LINEAR,
    HDR_GAINMAP_OFFSET, P3_LUM, SRGB_LUM, SRGB_TO_DISPLAY_P3_LINEAR,
};
pub use radiometry::{
    is_placeholder_forward_matrix, CfaPattern, FrameRadiometry, OisSample, RawFormat,
};
pub use recipe::{
    AwbMode, DevelopRecipe, DrtMode, GpuPassTimings, IqDiagMetrics, LogSpace, LutBlendEntry,
    LutMode, LutReceipt, OutputColorSpace, PerfTimings,
};

#[derive(Debug, thiserror::Error)]
pub enum CamError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("unsupported format: {0}")]
    Unsupported(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("gpu error: {0}")]
    Gpu(String),
    #[error("encode error: {0}")]
    Encode(String),
}

pub type CamResult<T> = Result<T, CamError>;
