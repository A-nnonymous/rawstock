use crate::adrc::{resolve_pass2_tone_sync_v4, AdrcNoiseBudget};
use crate::awb::solve_awb_from_linear_bayer_with_sat_zoom;
use crate::ccm::{mat3_vec, resolve_ccm_for_recipe, sensor_neutral_for_cct};
use crate::drt::{
    adrc_denoise_lift_ev, apply_adrc_ltm_spatial, apply_drt_linear_for_space,
    apply_hal_tonemap_per_channel, apply_hal_tonemap_per_channel_ext_srgb_raw,
    apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear, apply_standard_hal_linear_for_space,
    convert_oetf_p3_to_srgb, convert_oetf_srgb_to_p3, derive_gainmap_stops_luma_for_space_gated,
    derive_gainmap_stops_rgb_for_space_gated, downsample_gainmap_4x4_for_space,
    effective_ltm_strength, effective_meso_strength, fold_color_sync_into_ccm, linear_to_oetf,
    oetf_to_linear, prepare_lut_input_from_linear, project_to_gamut_const_luma,
    sample_raw_scene_stats_cam_rgb, sample_raw_scene_stats_linear,
    tpdf_dither, AdrcFit, BilateralLtmGrid, RawSceneStats, VfSpatialLtmGrid,
};
use crate::film_fx::{
    apply_film_grain_oetf, build_film_halation_grid_64x48, film_grain_scale,
    sample_halation_grid_64x48,
};
use crate::highlights::{
    apply_inpaint_opposed_with_rim_grid, estimate_bayer_rim_grid_from_linear,
    pre_lsc_saturation_confidence,
};
use crate::mono::{
    apply_mono_detail_pass_with_lsc, apply_mono_warp_with_aux, compute_mono_cfa_hf_residual,
    resolve_mono_detail_params, MONO_DELTA_EV_DENOISE_CLAMP,
};
use crate::optics::{
    apply_atrous_vst_denoise_step_v2, apply_atrous_vst_denoise_step_v3,
    apply_fcs_and_loca_5x5_step, apply_ldc_and_radial_tca, apply_optics_lc_psf_pass_with_lsc_jac,
    compute_auto_denoise_strengths_full, compute_ccm_chroma_var_scale,
    compute_ccm_chroma_var_scales, compute_effective_burst_n,
    compute_effective_chroma_burst_n_for_mode, compute_wiener_floor_strength_full,
    estimate_blind_radial_tca_from_linear, estimate_shadow_occupancy, is_identity_tca,
    resolve_ldc_params, resolve_macro_pyr_wb_and_decay_scale,
};
use crate::rcd::{
    demosaic_rcd_dual_with_lsc, equilibrate_gr_gb_with_lsc, suppress_dynamic_hot_pixels_with_lsc,
    suppress_hot_pixels,
};
use crate::row_banding::{apply_row_banding_linear, estimate_row_banding_from_linear};
use cam_core::{AwbMode, DevelopRecipe, DrtMode, FrameRadiometry, LutMode, OutputColorSpace};
use cam_lut::{apply_log_shaper_from_space, is_mono_high_acutance_active, sample_tetrahedral, Lut3D};

pub struct CpuDevelopOutput {
    pub rgb8: Vec<u8>,
    pub gainmap_luma: Vec<u8>,
    pub gm_width: u32,
    pub gm_height: u32,
    pub gm_channels: u8,
    /// Linear camera RGB after RCD + Inpaint Opposed (used by GPU parity tests).
    pub pass1_rgb: Vec<[f32; 3]>,
}

/// Full f32 CPU Golden Oracle matching `cam-gpu` Pass 1 + Optional Local Laplacian/Optics + Pass 2.
pub fn develop_cpu(
    bayer_u16: &[u16],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
) -> CpuDevelopOutput {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let mut norm_bayer = vec![0.0f32; w * h];
    let mut sat_mask = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let phase = rad.cfa_pattern.phase_at(x as u32, y as u32);
            let bl = rad.black_level_cfa[phase];
            let wl = rad.white_level_cfa[phase];
            let ceil = rad.ceiling_cfa[phase];
            let dn = bayer_u16[i] as f32;
            // Record pre-LSC/WB saturation strictly BEFORE gains!
            sat_mask[i] = pre_lsc_saturation_confidence(dn, bl, ceil);
            // Preserve signed zero-mean dark noise through RCD + À-Trous (clamped >= 0 at Pass 2 entry)
            // so high-ISO deep shadows suffer zero half-normal magenta pedestal!
            norm_bayer[i] = (dn - bl) / (wl - bl).max(1.0);
        }
    }
    develop_cpu_linear_bayer_ex(&mut norm_bayer, &sat_mask, rad, recipe, lut, 1, !recipe.burst_capture)
}

/// Develops a pre-normalized (pre-LSC/WB) linear Bayer image (values may exceed `1.0` for HDR bursts!).
pub fn develop_cpu_linear_bayer(
    linear_bayer: &mut [f32],
    sat_mask: &[f32],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
) -> CpuDevelopOutput {
    develop_cpu_linear_bayer_n(linear_bayer, sat_mask, rad, recipe, lut, 1)
}

/// Burst-aware linear Bayer develop (`normal_frames_merged` excludes short HDR frames).
pub fn develop_cpu_linear_bayer_n(
    linear_bayer: &mut [f32],
    sat_mask: &[f32],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    normal_frames_merged: u32,
) -> CpuDevelopOutput {
    develop_cpu_linear_bayer_ex(
        linear_bayer,
        sat_mask,
        rad,
        recipe,
        lut,
        normal_frames_merged,
        normal_frames_merged <= 1 && !recipe.burst_capture,
    )
}

/// Burst- and provenance-aware linear Bayer develop:
/// `is_native_single` distinguishes a true unmerged SINGLE shot from a multi-frame burst fallback
/// (such as `1 normal + 2 shorts` where `normal_frames_merged == 1`), strictly isolating SINGLE-only
/// physical row banding and shadow-localized denoise from all burst paths.
#[allow(clippy::too_many_arguments)]
pub fn develop_cpu_linear_bayer_ex(
    linear_bayer: &mut [f32],
    sat_mask: &[f32],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    normal_frames_merged: u32,
    is_native_single: bool,
) -> CpuDevelopOutput {
    let is_native_single = is_native_single && !recipe.burst_capture;
    let mut owned_rad;
    let rad = if let Some(k) = recipe
        .manual_wb_kelvin
        .filter(|&k| k.is_finite() && (1800.0..=15000.0).contains(&k))
    {
        owned_rad = rad.clone();
        owned_rad.as_shot_neutral = sensor_neutral_for_cct(&owned_rad, k as f64);
        &owned_rad
    } else if recipe.awb_mode != AwbMode::HalRaw {
        owned_rad = rad.clone();
        let _ = solve_awb_from_linear_bayer_with_sat_zoom(
            linear_bayer,
            None,
            &mut owned_rad,
            recipe.awb_mode,
            recipe.digital_zoom,
        );
        &owned_rad
    } else {
        rad
    };
    let mut blind_tca_rad;
    let rad = if recipe.enable_tca_correction
        && is_identity_tca(rad.tca_red_poly)
        && is_identity_tca(rad.tca_blue_poly)
        && rad.width >= 256
        && rad.height >= 256
    {
        if let Some(btca) = estimate_blind_radial_tca_from_linear(linear_bayer, rad) {
            blind_tca_rad = rad.clone();
            blind_tca_rad.tca_red_poly = btca.red_poly;
            blind_tca_rad.tca_blue_poly = btca.blue_poly;
            &blind_tca_rad
        } else {
            rad
        }
    } else {
        rad
    };
    let w = rad.width as usize;
    let h = rad.height as usize;
    let wb = rad.wb_gains();
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;

    // SINGLE-first calibrated 1D physical row-banding suppression:
    // Runs strictly in physical sensor space before LSC/WB/demosaic ONLY on genuine native SINGLE
    // captures (never on burst fallbacks like 1+2 HDR+!), leaving original `sat_mask` untouched.
    if is_native_single && normal_frames_merged <= 1 {
        let rb_prof = estimate_row_banding_from_linear(linear_bayer, rad);
        if rb_prof.applied {
            apply_row_banding_linear(linear_bayer, rad.width, rad.height, &rb_prof);
        }
    }

    suppress_hot_pixels(linear_bayer, rad.width, rad.height, &rad.hot_pixels);

    let mut scaled_bayer = vec![0.0f32; w * h];
    for y in 0..h {
        let v = y as f32 * inv_h;
        for x in 0..w {
            let i = y * w + x;
            let phase = rad.cfa_pattern.phase_at(x as u32, y as u32);
            let lsc = rad.sample_lsc(phase, x as f32 * inv_w, v);
            let c_idx = rad.cfa_pattern.color_at(x as u32, y as u32) as usize;
            scaled_bayer[i] = linear_bayer[i] * lsc * wb[c_idx];
        }
    }

    let ccm_pre = resolve_ccm_for_recipe(rad, recipe, recipe.output_space);
    let raw_stats_pre = if rad.has_vf_quantiles()
        || !rad.face_rois.is_empty()
        || cam_lut::is_film_halation_active(recipe, lut)
    {
        let base_ev_gain = 2.0_f32.powf(recipe.exposure_ev + rad.wysiwyg_baseline_ev());
        Some(sample_raw_scene_stats_linear(
            linear_bayer,
            rad,
            ccm_pre.display_ccm_p3,
            base_ev_gain,
            recipe.digital_zoom,
            OutputColorSpace::DisplayP3,
        ))
    } else {
        None
    };

    let (g_ns, g_no) = rad.green_noise_profile();
    let eff_n_pre = compute_effective_burst_n(normal_frames_merged).max(1.0);
    let strength_pre = recipe.lut_strength.clamp(0.0, 1.0);
    let has_active_lut_pre = lut.is_some_and(|l| l.size >= 2 && !l.is_identity()) && strength_pre > 0.0;
    let bypass_hal_pre = has_active_lut_pre && matches!(recipe.lut_mode, LutMode::LogShaper(_));
    let preview_space_pre = rad.preview_color_space.unwrap_or(OutputColorSpace::Srgb);
    let allow_color_sync_pre =
        recipe.prefer_hal_ccm && recipe.awb_mode == AwbMode::HalRaw && recipe.manual_wb_kelvin.is_none();
    let vf_q_slice: &[f32] = if rad.has_vf_quantiles() {
        &rad.vf_prelut_luma_quantiles
    } else {
        &[]
    };
    let noise_budget_pre = Some(AdrcNoiseBudget::from_radiometry(rad, normal_frames_merged, false));
    let pre_sync = resolve_pass2_tone_sync_v4(
        recipe.drt_mode,
        recipe.output_space,
        preview_space_pre,
        &rad.hal_tonemap_curve,
        vf_q_slice,
        &rad.vf_prelut_grid_16x12,
        &rad.vf_prelut_rgb_16x12,
        allow_color_sync_pre,
        raw_stats_pre.as_ref(),
        rad.hal_curve_ev,
        bypass_hal_pre,
        noise_budget_pre,
    );
    let ccm_pre_eff = if let Some(m_sync_p3) = pre_sync.3 {
        fold_color_sync_into_ccm(ccm_pre.display_ccm, m_sync_p3, recipe.output_space)
    } else {
        ccm_pre.display_ccm
    };
    let ccm_var_scale_pre =
        compute_ccm_chroma_var_scale(ccm_pre_eff, crate::lum_weights(recipe.output_space));
    let (cd_s_pre, _) = compute_auto_denoise_strengths_full(
        rad,
        recipe.enable_chroma_denoise,
        recipe.denoise_strength,
        normal_frames_merged,
        0.0,
        false,
        ccm_var_scale_pre,
    );
    let mono_active = is_mono_high_acutance_active(recipe, lut);
    let direct_iso = if mono_active {
        recipe.enable_chroma_denoise && recipe.denoise_strength >= 0.80 && cd_s_pre >= 0.65
    } else {
        recipe.enable_chroma_denoise && cd_s_pre >= 0.45
    };
    let rcd_ns = (g_ns as f32) / eff_n_pre;
    let rcd_no = (g_no as f32) / eff_n_pre;
    let mut sat_work = sat_mask.to_vec();
    // Merged bursts (n > 1) already ran dynamic hot-pixel suppression per frame in burst_merge
    // before temporal Wiener shrinkage; skip Pass 1 double-suppression (matches GPU raw_format != 4u).
    if normal_frames_merged <= 1 {
        suppress_dynamic_hot_pixels_with_lsc(
            &mut scaled_bayer,
            if sat_work.len() == w * h { Some(&mut sat_work) } else { None },
            rad.width,
            rad.height,
            rad.cfa_pattern,
            rcd_ns,
            rcd_no,
            wb,
            |x, y| {
                let phase = rad.cfa_pattern.phase_at(x, y);
                rad.sample_lsc(phase, x as f32 * inv_w, y as f32 * inv_h)
            },
        );
    }
    equilibrate_gr_gb_with_lsc(
        &mut scaled_bayer,
        if sat_work.len() == w * h { Some(&sat_work) } else { None },
        rad.width,
        rad.height,
        rad.cfa_pattern,
        rcd_ns,
        rcd_no,
        |x, y| {
            let phase = rad.cfa_pattern.phase_at(x, y);
            rad.sample_lsc(phase, x as f32 * inv_w, y as f32 * inv_h)
        },
    );
    let mut rgb = demosaic_rcd_dual_with_lsc(
        &scaled_bayer,
        rad.width,
        rad.height,
        rad.cfa_pattern,
        rcd_ns,
        rcd_no,
        wb,
        direct_iso,
        |x, y| {
            let phase = rad.cfa_pattern.phase_at(x, y);
            rad.sample_lsc(phase, x as f32 * inv_w, y as f32 * inv_h)
        },
    );

    let mono_aux_opt = if mono_active {
        let np = rad.effective_noise_profile();
        let ns_ph = [
            (np[0][0] as f32) / eff_n_pre,
            (np[1][0] as f32) / eff_n_pre,
            (np[2][0] as f32) / eff_n_pre,
            (np[3][0] as f32) / eff_n_pre,
        ];
        let no_ph = [
            (np[0][1] as f32) / eff_n_pre,
            (np[1][1] as f32) / eff_n_pre,
            (np[2][1] as f32) / eff_n_pre,
            (np[3][1] as f32) / eff_n_pre,
        ];
        Some(compute_mono_cfa_hf_residual(
            &scaled_bayer,
            &rgb,
            &sat_work,
            rad.width,
            rad.height,
            rad.cfa_pattern,
            wb,
            ns_ph,
            no_ph,
            rcd_ns,
            rcd_no,
            ccm_pre.sensor_cam_lum,
            |x, y| {
                let phase = rad.cfa_pattern.phase_at(x, y);
                rad.sample_lsc(phase, x as f32 * inv_w, y as f32 * inv_h)
            },
        ))
    } else {
        None
    };

    if recipe.highlight_recovery {
        // Use original `sat_mask` for 8x6 spatial rim estimation (matches GPU pre-Stage-1a rim
        // estimation and prevents sampling uncleaned saturated hot pixels from `linear_bayer`).
        let rim_grid = estimate_bayer_rim_grid_from_linear(linear_bayer, sat_mask, rad);
        apply_inpaint_opposed_with_rim_grid(&mut rgb, &sat_work, rad.width, rad.height, rad.cfa_pattern, &rim_grid);
    }

    if let Some(mut mono_aux) = mono_aux_opt {
        return develop_cpu_from_camera_rgb_mono_with_stats(
            &mut rgb,
            &mut mono_aux,
            false,
            rad,
            recipe,
            lut,
            raw_stats_pre,
            Some(pre_sync),
            normal_frames_merged,
        );
    }

    develop_cpu_from_camera_rgb_with_stats(
        &mut rgb, rad, recipe, lut, raw_stats_pre, Some(pre_sync), normal_frames_merged, is_native_single,
    )
}

/// Completes Pass 1.5 (Laplacian / Optics) + Pass 2 (Unclipped CCM -> DRT -> 3-Mode LUT -> Coherent GainMap).
pub fn develop_cpu_from_camera_rgb(
    rgb: &mut [[f32; 3]],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
) -> CpuDevelopOutput {
    develop_cpu_from_camera_rgb_with_stats(rgb, rad, recipe, lut, None, None, 1, !recipe.burst_capture)
}

/// Burst-aware pre-demosaiced RGB develop (`normal_frames_merged` excludes short HDR frames).
pub fn develop_cpu_from_camera_rgb_n(
    rgb: &mut [[f32; 3]],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    normal_frames_merged: u32,
) -> CpuDevelopOutput {
    if is_mono_high_acutance_active(recipe, lut) {
        let mut aux = vec![0.0f32; rgb.len()];
        return develop_cpu_from_camera_rgb_mono_with_stats(
            rgb, &mut aux, false, rad, recipe, lut, None, None, normal_frames_merged,
        );
    }
    develop_cpu_from_camera_rgb_with_stats(
        rgb, rad, recipe, lut, None, None, normal_frames_merged, normal_frames_merged <= 1 && !recipe.burst_capture,
    )
}

/// Opt-in Mono Pro CPU golden oracle from pre-reconstructed linear camera RGB + `.w` aux channel
/// (`is_sr = false`: `aux` is `delta_raw`; `is_sr = true`: `aux` is `q_cov`).
#[allow(clippy::too_many_arguments)]
pub fn develop_cpu_from_camera_rgb_mono_n(
    rgb: &mut [[f32; 3]],
    aux: &mut [f32],
    is_sr: bool,
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    normal_frames_merged: u32,
) -> CpuDevelopOutput {
    if !is_mono_high_acutance_active(recipe, lut) {
        return develop_cpu_from_camera_rgb_with_stats(
            rgb, rad, recipe, lut, None, None, normal_frames_merged, normal_frames_merged <= 1 && !is_sr && !recipe.burst_capture,
        );
    }
    develop_cpu_from_camera_rgb_mono_with_stats(
        rgb, aux, is_sr, rad, recipe, lut, None, None, normal_frames_merged,
    )
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn develop_cpu_from_camera_rgb_mono_with_stats(
    rgb: &mut [[f32; 3]],
    aux: &mut [f32],
    is_sr: bool,
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    raw_stats_override: Option<RawSceneStats>,
    pre_sync_override: Option<(
        Option<[f32; 65]>,
        AdrcFit,
        VfSpatialLtmGrid,
        Option<[[f32; 3]; 3]>,
        Option<BilateralLtmGrid>,
    )>,
    normal_frames_merged: u32,
) -> CpuDevelopOutput {
    let w = rad.width as usize;
    let h = rad.height as usize;

    let ccm_res = resolve_ccm_for_recipe(rad, recipe, recipe.output_space);
    let mut ccm = ccm_res.display_ccm;
    let cam_lum = ccm_res.sensor_cam_lum;
    let (lsc_center, lsc_corner) = rad.lsc_center_corner_gains();
    let (g_noise_s, g_noise_o) = rad.green_noise_profile();

    let base_ev = recipe.exposure_ev + rad.wysiwyg_baseline_ev();
    let base_ev_gain = 2.0_f32.powf(base_ev);
    let raw_stats = if rad.has_vf_quantiles() || !rad.face_rois.is_empty() {
        raw_stats_override.or_else(|| {
            Some(sample_raw_scene_stats_cam_rgb(
                rgb,
                rad.width,
                rad.height,
                ccm_res.display_ccm_p3,
                base_ev_gain,
                recipe.digital_zoom,
                OutputColorSpace::DisplayP3,
            ))
        })
    } else {
        None
    };

    // MonoWarp: LDC + radial TCA on RGB and safe sentinel-preserving aux warp.
    if recipe.enable_tca_correction {
        let ldc = resolve_ldc_params(rad, rad.tca_red_poly, rad.tca_blue_poly);
        apply_mono_warp_with_aux(
            rgb,
            aux,
            rad.width,
            rad.height,
            rad.tca_red_poly,
            rad.tca_blue_poly,
            ldc.as_ref(),
        );
    }

    let strength = recipe.lut_strength.clamp(0.0, 1.0);
    let has_active_lut = lut.is_some_and(|l| l.size >= 2 && !l.is_identity()) && strength > 0.0;
    let bypass_hal_curve = has_active_lut && matches!(recipe.lut_mode, LutMode::LogShaper(_));
    let preview_space = rad.preview_color_space.unwrap_or(OutputColorSpace::Srgb);
    let allow_color_sync =
        recipe.prefer_hal_ccm && recipe.awb_mode == AwbMode::HalRaw && recipe.manual_wb_kelvin.is_none();
    let vf_q_slice: &[f32] = if rad.has_vf_quantiles() {
        &rad.vf_prelut_luma_quantiles
    } else {
        &[]
    };
    let (hal_tm, adrc_fit, vf_spatial, m_sync_opt, synced_ltm_opt) =
        pre_sync_override.unwrap_or_else(|| {
            let nb = Some(AdrcNoiseBudget::from_radiometry(rad, normal_frames_merged, is_sr));
            resolve_pass2_tone_sync_v4(
                recipe.drt_mode,
                recipe.output_space,
                preview_space,
                &rad.hal_tonemap_curve,
                vf_q_slice,
                &rad.vf_prelut_grid_16x12,
                &rad.vf_prelut_rgb_16x12,
                allow_color_sync,
                raw_stats.as_ref(),
                rad.hal_curve_ev,
                bypass_hal_curve,
                nb,
            )
        });
    if let Some(m_sync_p3) = m_sync_opt {
        ccm = fold_color_sync_into_ccm(ccm, m_sync_p3, recipe.output_space);
    }

    let eff_n = crate::optics::compute_effective_burst_n_for_mode(normal_frames_merged, is_sr).max(1.0);
    let noise_s = (g_noise_s as f32) / eff_n;
    let noise_o = (g_noise_o as f32) / eff_n;
    let has_raw_stats = raw_stats.is_some();
    let y_grid_ref: Vec<f32> = raw_stats
        .as_ref()
        .map(|s| crate::adrc::scale_y_grid_by_msync(s, m_sync_opt, OutputColorSpace::DisplayP3))
        .unwrap_or_default();
    let mut ltm_grid = synced_ltm_opt
        .or_else(|| raw_stats.map(|s| s.ltm_grid))
        .unwrap_or_default();
    ltm_grid.strength = if rad.has_vf_quantiles() {
        effective_ltm_strength(&adrc_fit, &vf_spatial)
    } else {
        0.0
    };
    ltm_grid.meso_strength = if rad.has_vf_quantiles() {
        effective_meso_strength(recipe.local_contrast, has_raw_stats)
    } else {
        0.0
    };
    let boost_g = rad.post_raw_boost_gain();
    let boost_ev = rad.post_raw_boost_ev();
    ltm_grid.noise_floor_y = (noise_s * boost_g * 0.02 + noise_o * boost_g * boost_g).max(1e-7).sqrt();
    ltm_grid.bake_spatial_gains(
        &y_grid_ref,
        &adrc_fit,
        &vf_spatial,
        &rad.face_rois,
        recipe.digital_zoom,
    );

    // MonoDetail: skips VST denoise, FCS/LoCA, Wiener floor, Macro Chroma Pyramid, and ULTRA 2nd PSF.
    let adrc_lift_ev = adrc_denoise_lift_ev(adrc_fit);
    let mono_lift_ev = adrc_lift_ev + boost_ev;
    let (eff_shadow_jac, eff_shadow_knee_y) = crate::optics::effective_shadow_jacobian_for_boost(
        adrc_fit.shadow_jac,
        adrc_fit.shadow_knee_y,
        boost_g,
    );
    let psf_lift_g = (0.5 * mono_lift_ev.clamp(0.0, 3.0)).exp2();
    let psf_s = if recipe.enable_psf_deconv {
        crate::optics::effective_psf_strength(
            recipe.psf_strength,
            noise_s * psf_lift_g,
            noise_o * psf_lift_g * psf_lift_g,
        )
    } else {
        0.0
    };
    let base_pitch = rad.effective_pixel_pitch_um();
    let eff_pitch = if is_sr { base_pitch * 0.5 } else { base_pitch };
    let mono_detail_params = resolve_mono_detail_params(
        normal_frames_merged,
        is_sr,
        recipe.ultra_quality,
        recipe.local_contrast,
        noise_s,
        noise_o,
        lsc_center,
        mono_lift_ev,
        recipe.enable_chroma_denoise,
        recipe.denoise_strength,
    )
    .with_shadow_jacobian(eff_shadow_jac, eff_shadow_knee_y);
    let delta_ev = apply_mono_detail_pass_with_lsc(
        rgb,
        aux,
        rad.width,
        rad.height,
        mono_detail_params,
        rad.f_number,
        eff_pitch,
        psf_s,
        noise_s,
        noise_o,
        cam_lum,
        [lsc_center, lsc_corner],
    );

    let pass1_rgb = rgb.to_vec();

    let ccm64 = [
        [ccm[0][0] as f64, ccm[0][1] as f64, ccm[0][2] as f64],
        [ccm[1][0] as f64, ccm[1][1] as f64, ccm[1][2] as f64],
        [ccm[2][0] as f64, ccm[2][1] as f64, ccm[2][2] as f64],
    ];
    let total_ev = base_ev + adrc_fit.extra_ev;
    let ev_gain = 2.0_f32.powf(total_ev);
    let hdr_peak = 2.0_f32.powf(recipe.hdr_boost_stops.max(0.5));
    let lut_bias_g = match (lut, recipe.lut_mode) {
        (Some(l), LutMode::DisplayReferred(_)) | (Some(l), LutMode::AdaptiveBlend) => {
            l.midgray_oetf_bias_g()
        }
        _ => 1.0,
    };
    let effective_lut_space = match (lut, recipe.lut_mode) {
        (Some(l), LutMode::DisplayReferred(_)) | (Some(l), LutMode::AdaptiveBlend) => {
            l.effective_space()
        }
        _ => recipe.output_space,
    };
    let convert_out_to_lut = recipe.output_space != effective_lut_space
        && !matches!(recipe.lut_mode, LutMode::LogShaper(_));
    let no_bias = !(0.1..0.999).contains(&lut_bias_g);
    let no_conv = !convert_out_to_lut;
    let need_base_oetf =
        !has_active_lut || (!matches!(recipe.lut_mode, LutMode::LogShaper(_)) && no_bias && no_conv);
    let use_hal_branch =
        recipe.drt_mode == DrtMode::Standard && hal_tm.is_some() && !bypass_hal_curve;
    let use_hal_ext_srgb = use_hal_branch
        && preview_space == OutputColorSpace::Srgb
        && recipe.output_space == OutputColorSpace::DisplayP3;
    let direct_ext_srgb_lut = use_hal_ext_srgb
        && has_active_lut
        && !matches!(recipe.lut_mode, LutMode::LogShaper(_))
        && convert_out_to_lut;

    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let zoom_f = if recipe.digital_zoom.is_finite() {
        recipe.digital_zoom.clamp(1.0, 8.0)
    } else {
        1.0
    };
    let ltm_active = ltm_grid.strength > 1e-4 || ltm_grid.meso_strength > 1e-4 || ltm_grid.has_spatial_gain;
    let vf_sp_active = vf_spatial.strength > 1e-4 && !ltm_grid.has_spatial_gain;
    let spatial_active = ltm_active || vf_sp_active;

    let ultrahdr_active =
        recipe.enable_ultrahdr && recipe.hdr_boost_stops.is_finite() && recipe.hdr_boost_stops > 0.0;
    let mut rgb8 = Vec::with_capacity(w * h * 3);
    let mut full_gm_stops = if ultrahdr_active { vec![[0.0f32; 3]; w * h] } else { Vec::new() };

    for y in 0..h {
        let v_ltm = ((y as f32 * inv_h - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
        for x in 0..w {
            let i = y * w + x;
            let p = [rgb[i][0].max(0.0), rgb[i][1].max(0.0), rgb[i][2].max(0.0)];
            let out_lin64 = mat3_vec(ccm64, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let exposed_raw = [
                out_lin64[0] as f32 * ev_gain,
                out_lin64[1] as f32 * ev_gain,
                out_lin64[2] as f32 * ev_gain,
            ];
            let exposed_base = if spatial_active {
                let u_ltm = ((x as f32 * inv_w - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
                apply_adrc_ltm_spatial(
                    exposed_raw,
                    &adrc_fit,
                    if ltm_active { Some(&ltm_grid) } else { None },
                    if vf_sp_active { Some(&vf_spatial) } else { None },
                    u_ltm,
                    v_ltm,
                    recipe.output_space,
                )
            } else {
                apply_adrc_ltm_spatial(exposed_raw, &adrc_fit, None, None, 0.5, 0.5, recipe.output_space)
            };

            // Inject linear exposure residual AFTER ADRC/LTM and BEFORE DRT + 3D LUT!
            let dev = delta_ev[i].clamp(-MONO_DELTA_EV_DENOISE_CLAMP, MONO_DELTA_EV_DENOISE_CLAMP);
            let gain_ev = dev.exp2();
            let exposed = [
                exposed_base[0] * gain_ev,
                exposed_base[1] * gain_ev,
                exposed_base[2] * gain_ev,
            ];

            let (base, sdr_base_lin, sdr_drt_lin, ext_srgb_opt) = if use_hal_branch {
                let tm = hal_tm.as_ref().unwrap();
                let sdr_drt = apply_standard_hal_linear_for_space(exposed, 1.0, recipe.output_space);
                if use_hal_ext_srgb {
                    if direct_ext_srgb_lut {
                        let ext_s = apply_hal_tonemap_per_channel_ext_srgb_raw(sdr_drt, tm);
                        ([0.0; 3], [0.0; 3], sdr_drt, Some(ext_s))
                    } else {
                        let p3_lin = apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear(sdr_drt, tm);
                        let b = if need_base_oetf {
                            [
                                linear_to_oetf(p3_lin[0], OutputColorSpace::DisplayP3),
                                linear_to_oetf(p3_lin[1], OutputColorSpace::DisplayP3),
                                linear_to_oetf(p3_lin[2], OutputColorSpace::DisplayP3),
                            ]
                        } else {
                            [0.0; 3]
                        };
                        (b, p3_lin, sdr_drt, None)
                    }
                } else {
                    let b = apply_hal_tonemap_per_channel(sdr_drt, tm);
                    let blin = if !no_bias || !no_conv {
                        [
                            oetf_to_linear(b[0], recipe.output_space),
                            oetf_to_linear(b[1], recipe.output_space),
                            oetf_to_linear(b[2], recipe.output_space),
                        ]
                    } else {
                        [0.0; 3]
                    };
                    (b, blin, sdr_drt, None)
                }
            } else {
                let sdr_drt = apply_drt_linear_for_space(exposed, recipe.drt_mode, 1.0, recipe.output_space);
                let b = if need_base_oetf {
                    [
                        linear_to_oetf(sdr_drt[0], recipe.output_space),
                        linear_to_oetf(sdr_drt[1], recipe.output_space),
                        linear_to_oetf(sdr_drt[2], recipe.output_space),
                    ]
                } else {
                    [0.0; 3]
                };
                (b, sdr_drt, sdr_drt, None)
            };

            // Strictly achromatic 3D tetrahedral LUT -> scalar mono value (exact R==G==B!).
            let mono_val = match (lut, recipe.lut_mode) {
                (Some(l), LutMode::LogShaper(log_space)) => {
                    let sh = apply_log_shaper_from_space(
                        exposed,
                        recipe.output_space,
                        log_space,
                        l.shaper_1d.as_ref(),
                    );
                    sample_tetrahedral(l, sh)[0]
                }
                (Some(l), _) => {
                    if let Some(ext_s) = ext_srgb_opt {
                        let s_proj = project_to_gamut_const_luma(ext_s, 1.0, OutputColorSpace::Srgb);
                        let lut_in = prepare_lut_input_from_linear(
                            s_proj,
                            lut_bias_g,
                            false,
                            OutputColorSpace::Srgb,
                        );
                        // For strictly neutral gray (r==g==b), sRGB<->P3 OETF conversion is exact identity!
                        sample_tetrahedral(l, lut_in)[0]
                    } else {
                        let lut_in = if no_bias && no_conv {
                            base
                        } else {
                            prepare_lut_input_from_linear(
                                sdr_base_lin,
                                lut_bias_g,
                                convert_out_to_lut,
                                recipe.output_space,
                            )
                        };
                        sample_tetrahedral(l, lut_in)[0]
                    }
                }
                _ => base[0],
            };

            // Shared single-channel TPDF dither -> guaranteed exact R == G == B!
            let d0 = if recipe.enable_dither { tpdf_dither(x as u32, y as u32, 0) } else { 0.0 };
            let q8 = (mono_val.clamp(0.0, 1.0) * 255.0 + d0).round().clamp(0.0, 255.0) as u8;
            rgb8.push(q8);
            rgb8.push(q8);
            rgb8.push(q8);

            if ultrahdr_active {
                let lw = crate::lum_weights(recipe.output_space);
                let sdr_y = lw[0] * sdr_drt_lin[0] + lw[1] * sdr_drt_lin[1] + lw[2] * sdr_drt_lin[2];
                let sdr_peak = sdr_drt_lin[0].max(sdr_drt_lin[1]).max(sdr_drt_lin[2]);
                if 0.45 * sdr_y + 0.55 * sdr_peak > 0.55 {
                    let use_hal = recipe.drt_mode == DrtMode::Standard && hal_tm.is_some() && !bypass_hal_curve;
                    let pre_drt_lin = if adrc_fit.applied || spatial_active {
                        let pre_in = [
                            exposed_raw[0] * gain_ev,
                            exposed_raw[1] * gain_ev,
                            exposed_raw[2] * gain_ev,
                        ];
                        if use_hal {
                            apply_standard_hal_linear_for_space(pre_in, 1.0, recipe.output_space)
                        } else {
                            apply_drt_linear_for_space(pre_in, recipe.drt_mode, 1.0, recipe.output_space)
                        }
                    } else {
                        sdr_drt_lin
                    };
                    let gate_lin = [
                        sdr_drt_lin[0].min(pre_drt_lin[0]),
                        sdr_drt_lin[1].min(pre_drt_lin[1]),
                        sdr_drt_lin[2].min(pre_drt_lin[2]),
                    ];
                    let hdr_drt_lin = if use_hal {
                        apply_standard_hal_linear_for_space(exposed, hdr_peak, recipe.output_space)
                    } else {
                        apply_drt_linear_for_space(exposed, recipe.drt_mode, hdr_peak, recipe.output_space)
                    };
                    let m_lin = oetf_to_linear(mono_val.clamp(0.0, 1.0), recipe.output_space);
                    let s = derive_gainmap_stops_luma_for_space_gated(
                        sdr_drt_lin,
                        hdr_drt_lin,
                        [m_lin, m_lin, m_lin],
                        gate_lin,
                        recipe.hdr_boost_stops,
                        recipe.output_space,
                    );
                    full_gm_stops[i] = [s, s, s];
                }
            }
        }
    }

    // Mono Pro ALWAYS uses 1-channel Luma GainMap (even in ULTRA)!
    let (gainmap_luma, gm_w, gm_h) = if ultrahdr_active {
        downsample_gainmap_4x4_for_space(
            &full_gm_stops,
            rad.width,
            rad.height,
            recipe.hdr_boost_stops,
            false,
            recipe.output_space,
        )
    } else {
        (Vec::new(), 0, 0)
    };

    CpuDevelopOutput {
        rgb8,
        gainmap_luma,
        gm_width: gm_w,
        gm_height: gm_h,
        gm_channels: 1,
        pass1_rgb,
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn develop_cpu_from_camera_rgb_with_stats(
    rgb: &mut [[f32; 3]],
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    lut: Option<&Lut3D>,
    raw_stats_override: Option<RawSceneStats>,
    pre_sync_override: Option<(
        Option<[f32; 65]>,
        AdrcFit,
        VfSpatialLtmGrid,
        Option<[[f32; 3]; 3]>,
        Option<BilateralLtmGrid>,
    )>,
    normal_frames_merged: u32,
    is_native_single: bool,
) -> CpuDevelopOutput {
    let w = rad.width as usize;
    let h = rad.height as usize;

    let ccm_res = resolve_ccm_for_recipe(rad, recipe, recipe.output_space);
    let mut ccm = ccm_res.display_ccm;
    let cam_lum = ccm_res.sensor_cam_lum;
    let (lsc_center, lsc_corner) = rad.lsc_center_corner_gains();
    let (g_noise_s, g_noise_o) = rad.green_noise_profile();

    let base_ev = recipe.exposure_ev + rad.wysiwyg_baseline_ev();
    let base_ev_gain = 2.0_f32.powf(base_ev);
    let raw_stats = if rad.has_vf_quantiles()
        || !rad.face_rois.is_empty()
        || cam_lut::is_film_halation_active(recipe, lut)
    {
        raw_stats_override.or_else(|| {
            // `vf_prelut_luma_quantiles` are ALWAYS computed in Display P3 by GlZeroCopyPreview;
            // sample raw quantiles in Display P3 using `display_ccm_p3` even when output_space == Srgb!
            Some(sample_raw_scene_stats_cam_rgb(
                rgb,
                rad.width,
                rad.height,
                ccm_res.display_ccm_p3,
                base_ev_gain,
                recipe.digital_zoom,
                OutputColorSpace::DisplayP3,
            ))
        })
    } else {
        None
    };
    if recipe.enable_tca_correction {
        let ldc = resolve_ldc_params(rad, rad.tca_red_poly, rad.tca_blue_poly);
        apply_ldc_and_radial_tca(
            rgb,
            rad.width,
            rad.height,
            rad.tca_red_poly,
            rad.tca_blue_poly,
            ldc.as_ref(),
        );
    }
    let strength = recipe.lut_strength.clamp(0.0, 1.0);
    let has_active_lut = lut.is_some_and(|l| l.size >= 2 && !l.is_identity()) && strength > 0.0;
    let bypass_hal_curve = has_active_lut && matches!(recipe.lut_mode, LutMode::LogShaper(_));
    let preview_space = rad.preview_color_space.unwrap_or(OutputColorSpace::Srgb);
    let allow_color_sync =
        recipe.prefer_hal_ccm && recipe.awb_mode == AwbMode::HalRaw && recipe.manual_wb_kelvin.is_none();
    let vf_q_slice: &[f32] = if rad.has_vf_quantiles() {
        &rad.vf_prelut_luma_quantiles
    } else {
        &[]
    };
    let (hal_tm, adrc_fit, vf_spatial, m_sync_opt, synced_ltm_opt) =
        pre_sync_override.unwrap_or_else(|| {
            let nb = Some(AdrcNoiseBudget::from_radiometry(rad, normal_frames_merged, false));
            resolve_pass2_tone_sync_v4(
                recipe.drt_mode,
                recipe.output_space,
                preview_space,
                &rad.hal_tonemap_curve,
                vf_q_slice,
                &rad.vf_prelut_grid_16x12,
                &rad.vf_prelut_rgb_16x12,
                allow_color_sync,
                raw_stats.as_ref(),
                rad.hal_curve_ev,
                bypass_hal_curve,
                nb,
            )
        });
    if let Some(m_sync_p3) = m_sync_opt {
        ccm = fold_color_sync_into_ccm(ccm, m_sync_p3, recipe.output_space);
    }
    let adrc_lift_ev = adrc_denoise_lift_ev(adrc_fit);
    let eff_n = compute_effective_burst_n(normal_frames_merged);
    let chroma_eff_n = compute_effective_chroma_burst_n_for_mode(normal_frames_merged, false);
    let (ccm_var_scale, ccm_u_asym, ccm_v_asym) =
        compute_ccm_chroma_var_scales(ccm, crate::lum_weights(recipe.output_space));
    let chroma_var_boost = ((eff_n / chroma_eff_n.max(1.0)) * ccm_var_scale).max(1.0);
    let noise_s = (g_noise_s as f32) / eff_n;
    let noise_o = (g_noise_o as f32) / eff_n;
    let chroma_noise_s = noise_s * chroma_var_boost;
    let chroma_noise_o = noise_o * chroma_var_boost;
    let has_raw_stats = raw_stats.is_some();
    let eff_hal = cam_lut::effective_film_halation(recipe, lut);
    let eff_grain = cam_lut::effective_film_grain(recipe, lut);
    let grain_scale = film_grain_scale(rad.width);
    let halation_grid = build_film_halation_grid_64x48(
        raw_stats.as_ref(),
        m_sync_opt,
        &adrc_fit,
        2.0_f32.powf(adrc_fit.extra_ev),
        eff_hal,
        recipe.output_space,
    );
    let lw_out_fx = crate::lum_weights(recipe.output_space);
    let y_grid_ref: Vec<f32> = raw_stats
        .as_ref()
        .map(|s| crate::adrc::scale_y_grid_by_msync(s, m_sync_opt, OutputColorSpace::DisplayP3))
        .unwrap_or_default();
    let mut ltm_grid = synced_ltm_opt
        .or_else(|| raw_stats.map(|s| s.ltm_grid))
        .unwrap_or_default();
    ltm_grid.strength = if rad.has_vf_quantiles() {
        effective_ltm_strength(&adrc_fit, &vf_spatial)
    } else {
        0.0
    };
    ltm_grid.meso_strength = if rad.has_vf_quantiles() {
        effective_meso_strength(recipe.local_contrast, has_raw_stats)
    } else {
        0.0
    };
    let boost_g = rad.post_raw_boost_gain();
    let boost_ev = rad.post_raw_boost_ev();
    let (eff_shadow_jac, eff_shadow_knee_y) = crate::optics::effective_shadow_jacobian_for_boost(
        adrc_fit.shadow_jac,
        adrc_fit.shadow_knee_y,
        boost_g,
    );
    ltm_grid.noise_floor_y = (noise_s * boost_g * 0.02 + noise_o * boost_g * boost_g).max(1e-7).sqrt();
    ltm_grid.bake_spatial_gains(
        &y_grid_ref,
        &adrc_fit,
        &vf_spatial,
        &rad.face_rois,
        recipe.digital_zoom,
    );
    let (cd_s, mut ld_s) = compute_auto_denoise_strengths_full(
        rad, recipe.enable_chroma_denoise, recipe.denoise_strength, normal_frames_merged,
        adrc_lift_ev, false, ccm_var_scale,
    );
    if recipe.ultra_quality {
        let eff_ultra_iso = (rad.iso as f32) * boost_g * adrc_lift_ev.clamp(0.0, 2.5).exp2();
        ld_s = if eff_ultra_iso < 800.0 { 0.0 } else { ld_s.min(0.25) };
    }
    let fcs_loca_active = recipe.enable_tca_correction;
    let user_dn_scale = if recipe.enable_chroma_denoise {
        recipe.denoise_strength.clamp(0.0, 1.5)
    } else {
        0.0
    };
    let shadow_luma_active =
        user_dn_scale > 1e-4 && (eff_shadow_jac > 1.01 || lsc_corner > 2.5);
    if cd_s > 1e-4 || ld_s > 1e-4 || shadow_luma_active {
        let wb = rad.wb_gains();
        let lsc_cc = [lsc_center, lsc_corner];
        // Use unmodified display-referred `(adrc_fit.shadow_jac, adrc_fit.shadow_knee_y)` against
        // post-boost synchronized `y_grid_ref` so `post_raw_boost_gain` is never double-counted!
        let sh_occ = estimate_shadow_occupancy(
            rad,
            if y_grid_ref.is_empty() { None } else { Some(&y_grid_ref) },
            adrc_fit.shadow_jac,
            adrc_fit.shadow_knee_y,
        );
        let (macro_pyr_raw, macro_shadow_only, sh_disp_sigma) =
            crate::optics::should_enable_macro_chroma_pyr_mode(
                rad, cd_s, normal_frames_merged, adrc_lift_ev, false, ccm_var_scale,
                adrc_fit.shadow_jac, sh_occ, is_native_single && !recipe.ultra_quality,
            );
        let macro_pyr = rad.width >= 8 && rad.height >= 8 && macro_pyr_raw;
        let wiener_floor = compute_wiener_floor_strength_full(
            rad, recipe.denoise_strength, normal_frames_merged, adrc_lift_ev, false, ccm_var_scale,
        );
        // Joint VST sparse 9-tap À-Trous (1 -> 2 -> 4) + fused step=1 FCS & 5x5 LoCA + shadow-localized luma + pure-chroma guided macro pyramid!
        apply_atrous_vst_denoise_step_v3(
            rgb, rad.width, rad.height, noise_s, noise_o, wb, 4.8, chroma_var_boost,
            cd_s, ld_s, 1, true, 0.0, cam_lum, lsc_cc, fcs_loca_active,
            eff_shadow_jac, eff_shadow_knee_y, user_dn_scale,
        );
        let ld2 = if recipe.ultra_quality { 0.0 } else { ld_s * 0.35 };
        let ld4 = 0.0;
        // step=2 shadow-only luma strictly gated on genuine native SINGLE Color!
        let step2_u_scale = if is_native_single && normal_frames_merged <= 1 && !recipe.ultra_quality {
            user_dn_scale
        } else {
            0.0
        };
        apply_atrous_vst_denoise_step_v3(
            rgb, rad.width, rad.height, noise_s, noise_o, wb, 3.2, chroma_var_boost,
            cd_s * 0.98, ld2, 2, false, 0.0, cam_lum, lsc_cc, false,
            eff_shadow_jac, eff_shadow_knee_y, step2_u_scale,
        );
        // When macro is shadow-only localized (`macro_shadow_only == true`), retain step=4's Wiener floor
        // so bright pixels stay 100% identical to pre-v2.2.0 and pass `0.0` floor into shadow-only macro!
        let step4_wf = if macro_pyr && !macro_shadow_only { 0.0 } else { wiener_floor };
        apply_atrous_vst_denoise_step_v2(
            rgb, rad.width, rad.height, noise_s, noise_o, wb, 2.6, chroma_var_boost,
            cd_s * 0.95, ld4, 4, false, step4_wf, cam_lum, lsc_cc, false,
        );
        if macro_pyr {
            // Pure-chroma edge-aware macro pyramid (ds=2 -> 31x31 px field, 0.0 luma drift!).
            let sh_macro_cs = if is_native_single && normal_frames_merged <= 1 && !recipe.ultra_quality
                && adrc_fit.shadow_jac >= 1.5 && user_dn_scale > 1e-4
            {
                let t_sig = ((sh_disp_sigma - 0.014) / 0.036).clamp(0.0, 1.0);
                (t_sig * t_sig * (3.0 - 2.0 * t_sig) * 0.65 * user_dn_scale).clamp(0.0, 0.85)
            } else {
                0.0
            };
            let eff_macro_cs = cd_s.max(sh_macro_cs);
            let macro_wf = if macro_shadow_only { 0.0 } else { wiener_floor };
            let macro_knee = if macro_shadow_only { eff_shadow_knee_y } else { 0.0 };
            let (pyr_wb, pyr_decay_scale) =
                resolve_macro_pyr_wb_and_decay_scale(wb, ccm_u_asym, ccm_v_asym);
            crate::optics::apply_chroma_macro_pyramid_localized_v2(
                rgb, rad.width, rad.height, 2, noise_s, noise_o, chroma_noise_s, chroma_noise_o,
                pyr_wb, eff_macro_cs, macro_wf, cam_lum, lsc_cc, macro_knee, pyr_decay_scale,
            );
        }
    } else if fcs_loca_active {
        apply_fcs_and_loca_5x5_step(rgb, rad.width, rad.height, noise_s, noise_o, cam_lum);
    }
    let psf_lift_g = (0.5 * (adrc_lift_ev.max(0.0) + boost_ev).clamp(0.0, 3.0)).exp2();
    let psf_s = if recipe.enable_psf_deconv {
        crate::optics::effective_psf_strength(
            recipe.psf_strength,
            noise_s * psf_lift_g,
            noise_o * psf_lift_g * psf_lift_g,
        )
    } else {
        0.0
    };
    let ultra_two_pass_psf = recipe.ultra_quality && psf_s > 1e-4;
    let pitch = rad.effective_pixel_pitch_um();
    let lsc_cc = [lsc_center, lsc_corner];
    if ultra_two_pass_psf {
        apply_optics_lc_psf_pass_with_lsc_jac(
            rgb, rad.width, rad.height, recipe.local_contrast, rad.f_number, pitch,
            psf_s * 0.60, noise_s, noise_o, cam_lum, lsc_cc, 3,
            eff_shadow_jac, eff_shadow_knee_y,
        );
        apply_optics_lc_psf_pass_with_lsc_jac(
            rgb, rad.width, rad.height, 0.0, rad.f_number, pitch,
            psf_s * 0.55, noise_s, noise_o, cam_lum, lsc_cc, 3,
            eff_shadow_jac, eff_shadow_knee_y,
        );
    } else if recipe.local_contrast.abs() > 1e-4 || psf_s > 1e-4 {
        apply_optics_lc_psf_pass_with_lsc_jac(
            rgb, rad.width, rad.height, recipe.local_contrast, rad.f_number, pitch,
            psf_s, noise_s, noise_o, cam_lum, lsc_cc, 3,
            eff_shadow_jac, eff_shadow_knee_y,
        );
    }

    let pass1_rgb = rgb.to_vec();

    let ccm64 = [
        [ccm[0][0] as f64, ccm[0][1] as f64, ccm[0][2] as f64],
        [ccm[1][0] as f64, ccm[1][1] as f64, ccm[1][2] as f64],
        [ccm[2][0] as f64, ccm[2][1] as f64, ccm[2][2] as f64],
    ];
    let total_ev = base_ev + adrc_fit.extra_ev;
    let ev_gain = 2.0_f32.powf(total_ev);
    let hdr_peak = 2.0_f32.powf(recipe.hdr_boost_stops.max(0.5));
    let lut_bias_g = match (lut, recipe.lut_mode) {
        (Some(l), LutMode::DisplayReferred(_)) | (Some(l), LutMode::AdaptiveBlend) => {
            l.midgray_oetf_bias_g()
        }
        _ => 1.0,
    };
    let effective_lut_space = match (lut, recipe.lut_mode) {
        (Some(l), LutMode::DisplayReferred(_)) | (Some(l), LutMode::AdaptiveBlend) => {
            l.effective_space()
        }
        _ => recipe.output_space,
    };
    let convert_out_to_lut = recipe.output_space != effective_lut_space
        && !matches!(recipe.lut_mode, LutMode::LogShaper(_));

    let no_bias = !(0.1..0.999).contains(&lut_bias_g);
    let no_conv = !convert_out_to_lut;
    let partial_lut = has_active_lut && strength < 0.999;
    let need_base_oetf =
        !has_active_lut || partial_lut || (!matches!(recipe.lut_mode, LutMode::LogShaper(_)) && no_bias && no_conv);
    let use_hal_branch =
        recipe.drt_mode == DrtMode::Standard && hal_tm.is_some() && !bypass_hal_curve;
    let use_hal_ext_srgb = use_hal_branch
        && preview_space == OutputColorSpace::Srgb
        && recipe.output_space == OutputColorSpace::DisplayP3;
    let direct_ext_srgb_lut = use_hal_ext_srgb
        && has_active_lut
        && !matches!(recipe.lut_mode, LutMode::LogShaper(_))
        && convert_out_to_lut;

    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let zoom_f = if recipe.digital_zoom.is_finite() {
        recipe.digital_zoom.clamp(1.0, 8.0)
    } else {
        1.0
    };
    let ltm_active = ltm_grid.strength > 1e-4 || ltm_grid.meso_strength > 1e-4 || ltm_grid.has_spatial_gain;
    let vf_sp_active = vf_spatial.strength > 1e-4 && !ltm_grid.has_spatial_gain;
    let spatial_active = ltm_active || vf_sp_active;

    let ultrahdr_active = recipe.enable_ultrahdr && recipe.hdr_boost_stops.is_finite() && recipe.hdr_boost_stops > 0.0;
    let mut rgb8 = Vec::with_capacity(w * h * 3);
    let mut full_gm_stops = if ultrahdr_active { vec![[0.0f32; 3]; w * h] } else { Vec::new() };

    for y in 0..h {
        let v_ltm = ((y as f32 * inv_h - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
        for x in 0..w {
            let i = y * w + x;
            // Clamp signed zero-mean dark noise ONLY at Pass 2 entry (post-RCD & post-À-Trous)!
            let p = [rgb[i][0].max(0.0), rgb[i][1].max(0.0), rgb[i][2].max(0.0)];
            // Keep UNCLIPPED wide-gamut linear RGB entering chromaticity-preserving ADRC & DRT!
            let out_lin64 = mat3_vec(ccm64, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let exposed_raw = [
                out_lin64[0] as f32 * ev_gain,
                out_lin64[1] as f32 * ev_gain,
                out_lin64[2] as f32 * ev_gain,
            ];
            let u_ltm = ((x as f32 * inv_w - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
            let exposed_adrc = if spatial_active {
                apply_adrc_ltm_spatial(
                    exposed_raw,
                    &adrc_fit,
                    if ltm_active { Some(&ltm_grid) } else { None },
                    if vf_sp_active { Some(&vf_spatial) } else { None },
                    u_ltm,
                    v_ltm,
                    recipe.output_space,
                )
            } else {
                apply_adrc_ltm_spatial(exposed_raw, &adrc_fit, None, None, 0.5, 0.5, recipe.output_space)
            };
            let exposed = if let Some(ref hgrid) = halation_grid {
                let h = sample_halation_grid_64x48(hgrid, u_ltm, v_ltm);
                [exposed_adrc[0] + h[0], exposed_adrc[1] + h[1], exposed_adrc[2] + h[2]]
            } else {
                exposed_adrc
            };

            let (base, sdr_base_lin, sdr_drt_lin, ext_srgb_opt) = if use_hal_branch {
                let tm = hal_tm.as_ref().unwrap();
                let sdr_drt = apply_standard_hal_linear_for_space(exposed, 1.0, recipe.output_space);
                if use_hal_ext_srgb {
                    if direct_ext_srgb_lut {
                        // Fast zero-roundtrip path for sRGB LUTs (Leica M9, Ricoh GR, user .cube):
                        // P3 -> ext-sRGB -> per-channel HAL_TM -> sRGB LUT -> P3!
                        let ext_s = apply_hal_tonemap_per_channel_ext_srgb_raw(sdr_drt, tm);
                        let (b, blin) = if partial_lut {
                            let p = mat3_vec(
                                crate::SRGB_TO_DISPLAY_P3_LINEAR,
                                [ext_s[0] as f64, ext_s[1] as f64, ext_s[2] as f64],
                            );
                            let p3_lin = project_to_gamut_const_luma(
                                [p[0] as f32, p[1] as f32, p[2] as f32],
                                1.0,
                                OutputColorSpace::DisplayP3,
                            );
                            (
                                [
                                    linear_to_oetf(p3_lin[0], OutputColorSpace::DisplayP3),
                                    linear_to_oetf(p3_lin[1], OutputColorSpace::DisplayP3),
                                    linear_to_oetf(p3_lin[2], OutputColorSpace::DisplayP3),
                                ],
                                p3_lin,
                            )
                        } else {
                            ([0.0; 3], [0.0; 3])
                        };
                        (b, blin, sdr_drt, Some(ext_s))
                    } else {
                        let p3_lin = apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear(sdr_drt, tm);
                        let b = if need_base_oetf {
                            [
                                linear_to_oetf(p3_lin[0], OutputColorSpace::DisplayP3),
                                linear_to_oetf(p3_lin[1], OutputColorSpace::DisplayP3),
                                linear_to_oetf(p3_lin[2], OutputColorSpace::DisplayP3),
                            ]
                        } else {
                            [0.0; 3]
                        };
                        (b, p3_lin, sdr_drt, None)
                    }
                } else {
                    let b = apply_hal_tonemap_per_channel(sdr_drt, tm);
                    let blin = if !no_bias || !no_conv {
                        [
                            oetf_to_linear(b[0], recipe.output_space),
                            oetf_to_linear(b[1], recipe.output_space),
                            oetf_to_linear(b[2], recipe.output_space),
                        ]
                    } else {
                        [0.0; 3]
                    };
                    (b, blin, sdr_drt, None)
                }
            } else {
                let sdr_drt = apply_drt_linear_for_space(exposed, recipe.drt_mode, 1.0, recipe.output_space);
                let b = if need_base_oetf {
                    [
                        linear_to_oetf(sdr_drt[0], recipe.output_space),
                        linear_to_oetf(sdr_drt[1], recipe.output_space),
                        linear_to_oetf(sdr_drt[2], recipe.output_space),
                    ]
                } else {
                    [0.0; 3]
                };
                (b, sdr_drt, sdr_drt, None)
            };

            let mut final_rgb = if !has_active_lut {
                base
            } else {
                let graded = match (lut, recipe.lut_mode) {
                    (Some(l), LutMode::LogShaper(log_space)) => {
                        // Mode B: convert working primaries -> log space's canonical cinema gamut
                        // (`Rec2020` / `SGamut3Cine`) and preserve AppleLog's negative toe `r0`!
                        let sh = apply_log_shaper_from_space(
                            exposed,
                            recipe.output_space,
                            log_space,
                            l.shaper_1d.as_ref(),
                        );
                        sample_tetrahedral(l, sh)
                    }
                    (Some(l), _) => {
                        if let Some(ext_s) = ext_srgb_opt {
                            let s_proj = project_to_gamut_const_luma(ext_s, 1.0, OutputColorSpace::Srgb);
                            let lut_in = prepare_lut_input_from_linear(
                                s_proj,
                                lut_bias_g,
                                false,
                                OutputColorSpace::Srgb,
                            );
                            convert_oetf_srgb_to_p3(sample_tetrahedral(l, lut_in))
                        } else {
                            let lut_in = if no_bias && no_conv {
                                base
                            } else {
                                prepare_lut_input_from_linear(
                                    sdr_base_lin,
                                    lut_bias_g,
                                    convert_out_to_lut,
                                    recipe.output_space,
                                )
                            };
                            let graded_raw = sample_tetrahedral(l, lut_in);
                            if convert_out_to_lut {
                                if recipe.output_space == OutputColorSpace::DisplayP3 {
                                    convert_oetf_srgb_to_p3(graded_raw)
                                } else {
                                    convert_oetf_p3_to_srgb(graded_raw)
                                }
                            } else {
                                graded_raw
                            }
                        }
                    }
                    _ => base,
                };
                if partial_lut {
                    [
                        base[0] + (graded[0] - base[0]) * strength,
                        base[1] + (graded[1] - base[1]) * strength,
                        base[2] + (graded[2] - base[2]) * strength,
                    ]
                } else {
                    graded
                }
            };

            let final_rgb_pre_grain = final_rgb;
            if eff_grain > 1e-5 {
                final_rgb = apply_film_grain_oetf(
                    final_rgb,
                    x as u32,
                    y as u32,
                    eff_grain,
                    grain_scale,
                    lw_out_fx,
                );
            }

            let d0 = if recipe.enable_dither { tpdf_dither(x as u32, y as u32, 0) } else { 0.0 };
            let d1 = if recipe.enable_dither { tpdf_dither(x as u32, y as u32, 1) } else { 0.0 };
            let d2 = if recipe.enable_dither { tpdf_dither(x as u32, y as u32, 2) } else { 0.0 };
            rgb8.push((final_rgb[0].clamp(0.0, 1.0) * 255.0 + d0).round().clamp(0.0, 255.0) as u8);
            rgb8.push((final_rgb[1].clamp(0.0, 1.0) * 255.0 + d1).round().clamp(0.0, 255.0) as u8);
            rgb8.push((final_rgb[2].clamp(0.0, 1.0) * 255.0 + d2).round().clamp(0.0, 255.0) as u8);

            if ultrahdr_active {
                // LUT-aware coherent HDR GainMap computed in post-ADRC domain matching SDR DRT curve 1:1;
                // gate anchored to min(post-ADRC, pre-ADRC) so ADRC shadow/midtone lifts never trigger false glow.
                let lw = crate::lum_weights(recipe.output_space);
                let sdr_y = lw[0] * sdr_drt_lin[0] + lw[1] * sdr_drt_lin[1] + lw[2] * sdr_drt_lin[2];
                let sdr_peak = sdr_drt_lin[0].max(sdr_drt_lin[1]).max(sdr_drt_lin[2]);
                if 0.45 * sdr_y + 0.55 * sdr_peak > 0.55 {
                    let use_hal = recipe.drt_mode == DrtMode::Standard && hal_tm.is_some() && !bypass_hal_curve;
                    let pre_drt_lin = if adrc_fit.applied || spatial_active {
                        if use_hal {
                            apply_standard_hal_linear_for_space(exposed_raw, 1.0, recipe.output_space)
                        } else {
                            apply_drt_linear_for_space(exposed_raw, recipe.drt_mode, 1.0, recipe.output_space)
                        }
                    } else {
                        sdr_drt_lin
                    };
                    let gate_lin = [
                        sdr_drt_lin[0].min(pre_drt_lin[0]),
                        sdr_drt_lin[1].min(pre_drt_lin[1]),
                        sdr_drt_lin[2].min(pre_drt_lin[2]),
                    ];
                    let hdr_drt_lin = if use_hal {
                        apply_standard_hal_linear_for_space(exposed, hdr_peak, recipe.output_space)
                    } else {
                        apply_drt_linear_for_space(exposed, recipe.drt_mode, hdr_peak, recipe.output_space)
                    };
                    let sdr_final_lin = if has_active_lut || use_hal_branch {
                        [
                            oetf_to_linear(final_rgb_pre_grain[0], recipe.output_space),
                            oetf_to_linear(final_rgb_pre_grain[1], recipe.output_space),
                            oetf_to_linear(final_rgb_pre_grain[2], recipe.output_space),
                        ]
                    } else {
                        sdr_base_lin
                    };
                    full_gm_stops[i] = if recipe.ultrahdr_rgb_gainmap {
                        derive_gainmap_stops_rgb_for_space_gated(
                            sdr_drt_lin,
                            hdr_drt_lin,
                            sdr_final_lin,
                            gate_lin,
                            recipe.hdr_boost_stops,
                            recipe.output_space,
                        )
                    } else {
                        let s = derive_gainmap_stops_luma_for_space_gated(
                            sdr_drt_lin,
                            hdr_drt_lin,
                            sdr_final_lin,
                            gate_lin,
                            recipe.hdr_boost_stops,
                            recipe.output_space,
                        );
                        [s, s, s]
                    };
                }
            }
        }
    }

    let (gainmap_luma, gm_w, gm_h) = if ultrahdr_active {
        downsample_gainmap_4x4_for_space(
            &full_gm_stops,
            rad.width,
            rad.height,
            recipe.hdr_boost_stops,
            recipe.ultrahdr_rgb_gainmap,
            recipe.output_space,
        )
    } else {
        (Vec::new(), 0, 0)
    };

    CpuDevelopOutput {
        rgb8,
        gainmap_luma,
        gm_width: gm_w,
        gm_height: gm_h,
        gm_channels: if recipe.ultrahdr_rgb_gainmap { 3 } else { 1 },
        pass1_rgb,
    }
}
