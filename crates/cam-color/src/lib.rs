#![forbid(unsafe_code)]

pub mod adrc;
pub mod awb;
pub mod burst_merge;
pub mod ccm;
pub mod drt;
pub mod film_fx;
pub mod highlights;
pub mod laplacian;
pub mod mono;
pub mod optics;
pub mod pipeline;
pub mod rcd;
pub mod row_banding;

pub use adrc::{
    adrc_denoise_lift_ev, apply_adrc_ltm_luma_ratio, apply_adrc_ltm_spatial, apply_adrc_luma_ratio,
    effective_ltm_strength, effective_meso_strength, eval_adrc_linear, eval_adrc_lut,
    eval_adrc_target_gray, fit_viewfinder_adrc_luma, fit_viewfinder_adrc_to_hal_curve,
    fit_viewfinder_scalar_ev, fold_color_sync_into_ccm, is_steep_hal_curve,
    resolve_pass2_tone_sync, resolve_pass2_tone_sync_for_lut, resolve_pass2_tone_sync_full,
    resolve_pass2_tone_sync_v2, resolve_pass2_tone_sync_v3, resolve_pass2_tone_sync_v4,
    resolve_pass2_tone_sync_with_fallback, sample_raw_rgb_quantiles_cam_rgb,
    sample_raw_rgb_quantiles_linear, sample_raw_rgb_quantiles_packed,
    sample_raw_scene_stats_cam_rgb, sample_raw_scene_stats_linear,
    sample_raw_scene_stats_linear_with_row_bias, sample_raw_scene_stats_packed,
    sample_raw_scene_stats_packed_with_row_bias,
    scale_y_grid_by_msync, solve_vf_color_sync_matrix, solve_vf_color_sync_matrix_v2,
    weber_fechner_max_gain, AdrcFit, AdrcNoiseBudget, BilateralLtmGrid, RawSceneStats,
    VfSpatialLtmGrid, LTM_H, LTM_LEN, LTM_LOG2_MIN, LTM_LOG2_SPAN, LTM_W, LTM_Z, VF_LTM_H,
    VF_LTM_LEN, VF_LTM_W,
};
pub use awb::{
    solve_awb_from_linear_bayer, solve_awb_from_linear_bayer_with_sat,
    solve_awb_from_linear_bayer_with_sat_zoom, solve_awb_from_packed, solve_awb_from_packed_zoom,
    AwbResult,
};
pub use burst_merge::{
    align_burst_tiles, effective_burst_temporal_strength, merge_burst_dct_wiener,
    prepare_burst_hdr_base, prepare_burst_hdr_base_lazy, BurstAlignSession, BurstFrame,
    BurstMergeConfig, BurstMergeResult, BurstPrepared, OwnedBurstFrame, TileShift, TileShiftField,
};
pub use ccm::{
    camera_luma_weights, camera_srgb_ccm_for_cct, camera_to_output_linear,
    camera_to_output_linear_for_mode, camera_to_output_linear_for_recipe, delta_e_2000,
    estimate_cct_robertson, interpolate_color_matrix, is_valid_calibrated_forward_matrix,
    is_valid_hal_color_transform, linear_rgb_to_lab, mat3_inv, mat3_mul, mat3_vec,
    planckian_xyz_for_cct, resolve_ccm_for_recipe, sensor_neutral_for_cct,
    uses_hal_live_ccm_for_recipe, ResolvedCcm, DISPLAY_P3_TO_SRGB_LINEAR, SRGB_TO_DISPLAY_P3_LINEAR,
};
pub use drt::{
    apply_agx_linear, apply_agx_linear_for_space, apply_drt_linear, apply_drt_linear_for_space,
    apply_drt_pixel, apply_hal_tonemap_per_channel, apply_hal_tonemap_per_channel_ext_srgb_raw,
    apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear,
    apply_hal_tonemap_per_channel_ext_srgb_to_p3_oetf, apply_lut_bias_luma, apply_opendrt_linear,
    apply_opendrt_linear_for_space, apply_standard_hal_linear, apply_standard_hal_linear_for_space,
    apply_standard_linear, apply_standard_linear_for_space, compress_gamut_linear,
    convert_oetf_p3_to_srgb, convert_oetf_srgb_to_p3, derive_gainmap_byte, derive_gainmap_stops_luma,
    derive_gainmap_stops_luma_for_space, derive_gainmap_stops_luma_for_space_gated,
    derive_gainmap_stops_rgb, derive_gainmap_stops_rgb_for_space,
    derive_gainmap_stops_rgb_for_space_gated, downsample_gainmap_4x4, downsample_gainmap_4x4_for_space,
    eval_hal_tonemap_sqrt65, has_non_identity_lut, linear_to_oetf, lum_weights, oetf_to_linear,
    prepare_hal_tonemap_sqrt65, prepare_lut_input_from_linear, project_to_gamut_const_luma,
    smooth_p3_to_srgb_linear, tpdf_dither, AGX_INSET, AGX_OUTSET, HDR_GAINMAP_OFFSET,
};
pub use film_fx::{
    apply_film_grain_oetf, build_film_halation_grid_64x48, film_grain_scale,
    pack_halation_into_ltm_pairs, sample_halation_grid_64x48, HALATION_H, HALATION_LEN,
    HALATION_PACKED_OFFSET, HALATION_PACKED_TOTAL_PAIRS, HALATION_W,
};
pub use highlights::{
    apply_inpaint_opposed, apply_inpaint_opposed_with_rim, apply_inpaint_opposed_with_rim_grid,
    compute_highlight_rim_chroma, compute_highlight_rim_grid,
    estimate_bayer_rim_chroma_from_linear, estimate_bayer_rim_chroma_from_linear_u8,
    estimate_bayer_rim_chroma_from_packed, estimate_bayer_rim_grid_from_linear,
    estimate_bayer_rim_grid_from_linear_u8, estimate_bayer_rim_grid_from_packed,
    pre_lsc_saturation_confidence, SpatialHighlightRim, RIM_H, RIM_LEN, RIM_W,
};
pub use laplacian::{
    apply_local_laplacian_luma, apply_local_laplacian_luma_damped,
    apply_local_laplacian_luma_damped_with_lsc,
};
pub use mono::{
    apply_mono_detail_pass_with_lsc, apply_mono_warp_with_aux, compute_mono_cfa_hf_residual,
    resolve_mono_detail_params, super_res_gather_2x_mono, MonoDetailParams, MONO_AUX_INVALID,
    MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_DENOISE_CLAMP,
};
pub use optics::{
    apply_atrous_vst_chroma_step, apply_atrous_vst_denoise_step, apply_atrous_vst_denoise_step_ex,
    apply_atrous_vst_denoise_step_v2, apply_atrous_vst_denoise_step_v3,
    apply_bilateral_chroma_denoise, apply_bilateral_chroma_luma_denoise_step,
    apply_bilateral_chroma_luma_denoise_step_ex, apply_chroma_macro_pyramid,
    apply_chroma_macro_pyramid_localized, apply_chroma_macro_pyramid_localized_v2,
    apply_fcs_and_loca_5x5_step, apply_ldc_and_radial_tca, apply_optics_lc_psf_pass_with_lsc,
    apply_optics_lc_psf_pass_with_lsc_jac, apply_optics_lc_psf_pass_with_lsc_step,
    apply_psf_deconvolution, apply_psf_deconvolution_with_lsc, apply_radial_tca,
    atrous_chroma_octave_decay, build_airy_psf_5x5, build_airy_psf_7x7,
    build_sr2x_effective_psf_7x7,
    compute_auto_chroma_denoise_strength, compute_auto_denoise_strengths,
    compute_auto_denoise_strengths_full, compute_auto_denoise_strengths_with_lift,
    compute_auto_denoise_strengths_with_lift_for_mode, compute_ccm_chroma_var_scale,
    compute_ccm_chroma_var_scales,
    compute_effective_burst_n, compute_effective_burst_n_for_mode,
    compute_effective_chroma_burst_n_for_mode, compute_effective_chroma_denoise_sigma,
    compute_effective_denoise_sigma, compute_effective_denoise_sigma_with_lift,
    compute_effective_denoise_sigma_with_lift_for_mode, compute_wiener_floor_strength,
    compute_wiener_floor_strength_full, compute_wiener_floor_strength_n,
    compute_wiener_floor_strength_n_with_lift, compute_wiener_floor_strength_n_with_lift_for_mode,
    effective_psf_strength, effective_shadow_jacobian_for_boost,
    estimate_blind_radial_tca_from_linear,
    estimate_blind_radial_tca_from_packed, is_identity_tca,
    macro_pyr_octave_decay, resolve_ldc_params, resolve_macro_pyr_wb_and_decay_scale,
    shadow_jac_envelope, should_enable_atrous_step8,
    should_enable_atrous_step8_n, should_enable_atrous_step8_n_with_lift,
    should_enable_atrous_step8_n_with_lift_for_mode, should_enable_macro_chroma_pyr,
    should_enable_macro_chroma_pyr_with_shadow, should_enable_macro_chroma_pyr_mode,
    compute_shadow_display_chroma_sigma,
    estimate_shadow_occupancy,
    super_res_gather_2x, BlindTcaResult, LdcParams,
};
pub use pipeline::{
    develop_cpu, develop_cpu_from_camera_rgb, develop_cpu_from_camera_rgb_mono_n,
    develop_cpu_from_camera_rgb_n, develop_cpu_linear_bayer, develop_cpu_linear_bayer_ex,
    develop_cpu_linear_bayer_n,
    CpuDevelopOutput,
};
pub use rcd::{
    apply_gr_gb_lsc_balance, demosaic_rcd, demosaic_rcd_dual, demosaic_rcd_dual_with_lsc,
    demosaic_rcd_with_noise, demosaic_rcd_with_noise_and_wb, equilibrate_gr_gb_with_lsc,
    measure_gr_gb_imbalance_linear, measure_gr_gb_imbalance_packed,
    suppress_dynamic_hot_pixels_linear, suppress_dynamic_hot_pixels_with_lsc, suppress_hot_pixels,
};
pub use row_banding::{
    apply_row_banding_linear, estimate_row_banding_from_linear, estimate_row_banding_from_packed,
    estimate_row_banding_from_u16, estimate_row_banding_from_u16_strided, row_banding_dark_weight,
    RowBandingProfile, ROW_BAND_DARK_HI,
    ROW_BAND_DARK_LO,
};
