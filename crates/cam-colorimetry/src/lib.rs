#![forbid(unsafe_code)]
//! `cam-colorimetry`: Standalone, zero-`unsafe`, single source of truth for all colorimetry,
//! primaries, whitepoints, chromatic adaptation, transfer functions, monotone splines, DRTs,
//! gamut mapping, Lab/CIEDE2000, container color tags, and cross-language constant parity.

pub mod codegen;
pub mod container;
pub mod drt;
pub mod gamut;
pub mod lab;
pub mod primaries;
pub mod spline;
pub mod transfer;
pub mod types;
pub mod whitepoint;

pub use container::{
    build_icc_v4_profile, icc_colorants_s15f16, is_placeholder_forward_matrix,
    is_valid_calibrated_forward_matrix, is_valid_forward_matrix_pair, CicpNclx, YcbcrMatrix,
};
pub use drt::{
    apply_agx_linear, apply_luma_schlick_linear, apply_opendrt_linear, apply_standard_hal_linear,
    apply_standard_linear, hdr_coherent_tone_scale, schlick_bias, schlick_bias_inv,
    smooth_midgray_bias_g, tpdf_dither_lsb, AGX_INSET_F32, AGX_INSET_F64, AGX_OUTSET_F32,
    AGX_OUTSET_F64,
};
pub use gamut::{
    compress_gamut_aces_rgc, compress_gamut_linear, project_to_gamut_const_luma,
    project_to_gamut_const_luma_raw, project_to_gamut_const_luma_space, GAMUT_COMPRESS_TH,
    GAMUT_COMPRESS_TH_F32,
};
pub use lab::{delta_e_2000, linear_rgb_to_lab, xyz_to_lab, CIE_EPSILON, CIE_KAPPA_DIV_116};
pub use primaries::{
    convert_matrix_f64, derive_rgb_to_xyz, rgb_to_xyz_d50_icc_f64, xyz_d50_icc_to_rgb_f64,
    ColorPrimaries, DisplayP3, GamutSpace, ProPhoto, Rec2020, SGamut3, SGamut3Cine, Srgb, VGamut,
    DISPLAY_P3_TO_PROPHOTO_F64, DISPLAY_P3_TO_REC2020_F64, DISPLAY_P3_TO_SGAMUT3_CINE_F64,
    DISPLAY_P3_TO_SRGB_F32, DISPLAY_P3_TO_SRGB_F64, DISPLAY_P3_TO_VGAMUT_F64,
    DISPLAY_P3_TO_XYZ_D50_ICC, PROPHOTO_TO_DISPLAY_P3_F64, SRGB_TO_DISPLAY_P3_F32,
    SRGB_TO_DISPLAY_P3_F64, SRGB_TO_REC2020_F64, SRGB_TO_SGAMUT3_CINE_F64, SRGB_TO_XYZ_D50_ICC,
    XYZ_D50_ICC_TO_DISPLAY_P3, XYZ_D50_ICC_TO_SRGB,
};
pub use spline::{eval_sqrt65_gain_ratio, eval_sqrt65_gain_safe, MonotoneSpline1D};
pub use transfer::{
    apple_log_decode_f64, apple_log_encode_f64, flog2_decode_f64, flog2_encode_f64,
    linear_to_srgb_oetf, linear_to_srgb_oetf_ext, slog3_decode_f64, slog3_encode_f64,
    srgb_eotf_pos_f64, srgb_oetf_pos_f64, srgb_oetf_to_linear, srgb_oetf_to_linear_ext,
    vlog_decode_f64, vlog_encode_f64, ExtendedRangePolicy, TransferFunction, APPLE_LOG_BETA,
    APPLE_LOG_C, APPLE_LOG_DELTA, APPLE_LOG_GAMMA, APPLE_LOG_R0, APPLE_LOG_RT, BT709_ALPHA,
    BT709_BETA, MIDGRAY_LINEAR, MIDGRAY_SRGB_OETF, SRGB_A, SRGB_GAMMA, SRGB_SLOPE, SRGB_U0,
    SRGB_X0,
};
pub use types::{sanitize_f32, sanitize_f64, EncodedRgb, Lab, LinearRgb, Mat3, Xyz};
pub use whitepoint::{
    cat_matrix_f64, cat_matrix_safe_f64, inv3_f64, inv3_f64_const, mat3_mul_f64, mat3_to_f32,
    mat3_vec_f64, CatMethod, D50Astm, D50Icc, D65, WhitePoint, Xy, BRADFORD_D50_ICC_TO_D65,
    BRADFORD_D65_TO_D50_ICC, M_BRADFORD, M_BRADFORD_INV, M_CAT16, M_CAT16_INV,
};
