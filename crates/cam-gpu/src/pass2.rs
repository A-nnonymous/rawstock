//! Shared Pass 2 color/DRT/LUT/GainMap uniform builder, LUT buffer cache, and WB override helpers.

use bytemuck::{Pod, Zeroable};
use cam_color::{
    build_film_halation_grid_64x48, compute_effective_burst_n_for_mode, effective_ltm_strength,
    effective_meso_strength, film_grain_scale, fold_color_sync_into_ccm, lum_weights,
    pack_halation_into_ltm_pairs, resolve_ccm_for_recipe, resolve_pass2_tone_sync_v4,
    sensor_neutral_for_cct, AdrcFit, AdrcNoiseBudget, RawSceneStats,
};
use cam_core::{
    AwbMode, DevelopRecipe, DrtMode, FrameRadiometry, LutMode, OutputColorSpace,
};
use cam_lut::{pack_r16f, pack_rgba16f, Lut3D};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Pass2Uniform {
    pub width: u32,
    pub height: u32,
    pub stripe_y: u32,
    pub stripe_h: u32,
    pub gm_width: u32,
    pub gm_height: u32,
    pub drt_mode: u32,
    pub lut_mode: u32,
    pub log_space: u32,
    pub lut_size: u32,
    pub enable_dither: u32,
    pub gm_rgb_mode: u32,
    pub exposure_gain: f32,
    pub lut_strength: f32,
    pub hdr_boost_stops: f32,
    pub has_hal_tm: u32,
    pub ccm_r: [f32; 4],
    pub ccm_g: [f32; 4],
    pub ccm_b: [f32; 4],
    pub domain_min: [f32; 4],
    pub domain_max: [f32; 4],
    pub adrc_params: [f32; 4],
    pub lum_weights: [f32; 4],
    pub drt_hoist: [f32; 4],
    pub shaper_min: [f32; 4],
    pub shaper_max: [f32; 4],
    pub hal_tm: [[f32; 4]; 17],
    pub adrc_lut: [[f32; 4]; 17],
    /// Film optical FX: `.x = halation_active`, `.y = grain_strength`, `.z = grain_scale`, `.w = 0`.
    pub film_fx: [f32; 4],
}

pub struct Pass2Config {
    pub width: u32,
    pub height: u32,
    pub gm_w: u32,
    pub gm_h: u32,
    pub gm_bytes: u64,
    pub ultrahdr_active: bool,
    pub mono_active: bool,
    pub gm_rgb_mode: u32,
    pub drt_mode: u32,
    pub lut_mode_u32: u32,
    pub log_space_u32: u32,
    pub lut_size: u32,
    pub enable_dither: u32,
    pub exposure_gain: f32,
    pub lut_strength: f32,
    pub hdr_boost_stops: f32,
    pub hdr_max_stops: f32,
    pub hdr_peak_linear: f32,
    pub has_hal_tm: u32,
    pub hal_tm_packed: [[f32; 4]; 17],
    pub adrc_lut_packed: [[f32; 4]; 17],
    /// `32×24×8` (`6,144 × vec2<f32> = 48 KiB`) paired `[base_log_y, spatial_gain]` storage data.
    pub ltm_grid_pairs: Option<Vec<[f32; 2]>>,
    /// Post-`M_sync` synchronized `64×48` Display-P3 linear luminance grid matching CPU `y_grid_ref`.
    pub synced_y_grid: Vec<f32>,
    pub has_spatial_gain: bool,
    pub vf_spatial_strength: f32,
    pub vf_spatial_corr: f32,
    pub m_sync_p3: Option<[[f32; 3]; 3]>,
    pub vf_snap_age_ms: i32,
    pub vf_payload_age_ms: i32,
    pub vf_sensor_ts_valid: bool,
    pub meso_strength: f32,
    pub ccm: [[f32; 3]; 3],
    pub cam_lum: [f32; 3],
    pub lut_conv: f32,
    pub dom_min: [f32; 3],
    pub dom_max: [f32; 3],
    pub shaper_min: [f32; 3],
    pub shaper_max: [f32; 3],
    pub shaper_len: u32,
    pub lut_bias_g: f32,
    pub adrc_fit: AdrcFit,
    pub adrc_vec: [f32; 4],
    pub lw_out: [f32; 3],
    pub sdr_s_p: f32,
    pub inv_w_m1: f32,
    pub inv_h_m1: f32,
    pub is_srgb_working: f32,
    pub film_fx_vec: [f32; 4],
}

impl Pass2Config {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        width: u32,
        height: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        raw_stats: Option<&RawSceneStats>,
        normal_frames_merged: u32,
        is_sr2x: bool,
    ) -> Self {
        Self::build_with_output(
            width,
            height,
            rad,
            recipe,
            lut,
            raw_stats,
            normal_frames_merged,
            is_sr2x,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_output(
        width: u32,
        height: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        raw_stats: Option<&RawSceneStats>,
        normal_frames_merged: u32,
        is_sr2x: bool,
        output_rgb10a2: bool,
    ) -> Self {
        let mono_active = cam_lut::is_mono_high_acutance_active(recipe, lut);
        let eff_gm_rgb = recipe.ultrahdr_rgb_gainmap && !mono_active;
        let ultrahdr_active = recipe.enable_ultrahdr
            && recipe.hdr_boost_stops.is_finite()
            && recipe.hdr_boost_stops > 0.0;
        let gm_w = (width / 4).max(1);
        let gm_h = (height / 4).max(1);
        let gm_bytes: u64 = if eff_gm_rgb {
            (gm_w as usize * gm_h as usize * 4) as u64
        } else {
            (((gm_w as usize * gm_h as usize) + 3) & !3) as u64
        };
        let ccm_res = resolve_ccm_for_recipe(rad, recipe, recipe.output_space);
        let mut ccm = ccm_res.display_ccm;
        let cam_lum = ccm_res.sensor_cam_lum;
        let lw_out = lum_weights(recipe.output_space);
        let lut_conv = lut_convert_mode(recipe.output_space, lut, recipe.lut_mode);
        let strength = recipe.lut_strength.clamp(0.0, 1.0);
        let has_active_lut = lut.is_some_and(|l| l.size >= 2 && !l.is_identity()) && strength > 0.0;
        let (lut_mode_u32, log_space_u32) = match recipe.lut_mode {
            LutMode::DisplayReferred(_) => (0u32, 0u32),
            LutMode::LogShaper(ls) => {
                let has_1d = ls == cam_core::LogSpace::Custom1D
                    && lut.is_some_and(|l| l.shaper_1d.as_ref().is_some_and(|s| s.data.len() >= 2));
                (1u32, if has_1d { 4u32 } else { ls as u32 })
            }
            LutMode::AdaptiveBlend => (2u32, 0u32),
        };
        let (dom_min, dom_max, shaper_min, shaper_max, shaper_len, lut_size, lut_bias_g) = if has_active_lut {
            let l = lut.unwrap();
            let g = if lut_mode_u32 != 1u32 { l.midgray_oetf_bias_g() } else { 1.0 };
            if log_space_u32 == 4u32 {
                if let Some(sh) = l.shaper_1d.as_ref() {
                    (l.domain_min, l.domain_max, sh.domain_min, sh.domain_max, sh.data.len() as u32, l.size as u32, 1.0)
                } else {
                    (l.domain_min, l.domain_max, [0.0; 3], [1.0; 3], 0, l.size as u32, g)
                }
            } else {
                (l.domain_min, l.domain_max, [0.0; 3], [1.0; 3], 0, l.size as u32, g)
            }
        } else {
            ([0.0; 3], [1.0; 3], [0.0; 3], [1.0; 3], 0, 0, 1.0)
        };
        let base_ev = recipe.exposure_ev + rad.wysiwyg_baseline_ev();
        let bypass_hal_curve = has_active_lut && lut_mode_u32 == 1u32;
        let preview_space = rad.preview_color_space.unwrap_or(OutputColorSpace::Srgb);
        let allow_color_sync =
            recipe.prefer_hal_ccm && recipe.awb_mode == AwbMode::HalRaw && recipe.manual_wb_kelvin.is_none();
        let vf_q_slice: &[f32] = if rad.has_vf_quantiles() {
            &rad.vf_prelut_luma_quantiles
        } else {
            &[]
        };
        let noise_budget = Some(AdrcNoiseBudget::from_radiometry(rad, normal_frames_merged, is_sr2x));
        let (hal_curve_opt, adrc_fit, vf_spatial, m_sync_opt, synced_ltm_opt) = resolve_pass2_tone_sync_v4(
            recipe.drt_mode,
            recipe.output_space,
            preview_space,
            &rad.hal_tonemap_curve,
            vf_q_slice,
            &rad.vf_prelut_grid_16x12,
            &rad.vf_prelut_rgb_16x12,
            allow_color_sync,
            raw_stats,
            rad.hal_curve_ev,
            bypass_hal_curve,
            noise_budget,
        );
        if let Some(m_sync_p3) = m_sync_opt {
            ccm = fold_color_sync_into_ccm(ccm, m_sync_p3, recipe.output_space);
        }
        let total_ev = base_ev + adrc_fit.extra_ev;
        let exposure_gain = 2.0_f32.powf(total_ev);
        let hdr_max_stops = if ultrahdr_active { recipe.hdr_boost_stops.max(0.5) } else { 0.0 };
        let hdr_peak_linear = if ultrahdr_active { 2.0_f32.powf(hdr_max_stops) } else { 1.0 };
        let sdr_s_p = compute_drt_s_p(recipe.drt_mode, 1.0);
        let hal_mode_code = if preview_space == OutputColorSpace::Srgb
            && recipe.output_space == OutputColorSpace::DisplayP3
        {
            3u32
        } else {
            2u32
        };
        let (has_hal_tm, hal_tm_packed) = pack_hal_tm_opt_code(hal_curve_opt, hal_mode_code);
        let adrc_lut_packed = adrc_fit.pack_lut_vec4();
        let ltm_strength = if rad.has_vf_quantiles() && raw_stats.is_some() {
            effective_ltm_strength(&adrc_fit, &vf_spatial)
        } else {
            0.0
        };
        let meso_strength = if rad.has_vf_quantiles() {
            effective_meso_strength(recipe.local_contrast, raw_stats.is_some())
        } else {
            0.0
        };
        let mut ltm_grid = synced_ltm_opt
            .or_else(|| raw_stats.map(|s| s.ltm_grid.clone()))
            .unwrap_or_default();
        let y_grid_owned = raw_stats
            .map(|s| cam_color::scale_y_grid_by_msync(s, m_sync_opt, OutputColorSpace::DisplayP3))
            .unwrap_or_default();
        ltm_grid.bake_spatial_gains(
            &y_grid_owned,
            &adrc_fit,
            &vf_spatial,
            &rad.face_rois,
            recipe.digital_zoom,
        );
        let has_spatial_gain = ltm_grid.has_spatial_gain;
        let mut ltm_grid_pairs = if ltm_strength > 1e-4 || meso_strength > 1e-4 || has_spatial_gain {
            Some(ltm_grid.pack_vec2_pairs())
        } else {
            None
        };
        let eff_hal = if mono_active { 0.0 } else { cam_lut::effective_film_halation(recipe, lut) };
        let eff_grain = if mono_active { 0.0 } else { cam_lut::effective_film_grain(recipe, lut) };
        let hal_grid_opt = build_film_halation_grid_64x48(
            raw_stats,
            m_sync_opt,
            &adrc_fit,
            2.0_f32.powf(adrc_fit.extra_ev),
            eff_hal,
            recipe.output_space,
        );
        let halation_active = hal_grid_opt.is_some();
        if let Some(ref hgrid) = hal_grid_opt {
            ltm_grid_pairs = Some(pack_halation_into_ltm_pairs(ltm_grid_pairs, hgrid));
        }
        let film_fx_vec = [
            if halation_active { 1.0 } else { 0.0 },
            eff_grain,
            film_grain_scale(width),
            0.0,
        ];
        let vf_spatial_strength = vf_spatial.strength;
        let vf_spatial_corr = vf_spatial.correlation;
        let eff_n = compute_effective_burst_n_for_mode(normal_frames_merged, is_sr2x).max(1.0);
        let (g_ns, g_no) = rad.green_noise_profile();
        let boost_g = rad.post_raw_boost_gain();
        let ltm_noise_floor_y =
            (((g_ns as f32 * boost_g) / eff_n) * 0.02 + ((g_no as f32 * boost_g * boost_g) / eff_n))
                .max(1e-7)
                .sqrt();
        let zoom_f = if recipe.digital_zoom.is_finite() {
            recipe.digital_zoom.clamp(1.0, 8.0)
        } else {
            1.0
        };
        let adrc_vec = [
            ltm_strength,
            ltm_noise_floor_y,
            zoom_f,
            if adrc_fit.applied {
                2.0
            } else if ltm_strength > 1e-4 || meso_strength > 1e-4 || has_spatial_gain {
                1.0
            } else {
                0.0
            },
        ];
        Self {
            width,
            height,
            gm_w,
            gm_h,
            gm_bytes,
            ultrahdr_active,
            mono_active,
            gm_rgb_mode: u32::from(eff_gm_rgb),
            drt_mode: recipe.drt_mode as u32,
            lut_mode_u32,
            log_space_u32,
            lut_size,
            enable_dither: u32::from(recipe.enable_dither) | if output_rgb10a2 { 2u32 } else { 0u32 },
            exposure_gain,
            lut_strength: strength,
            hdr_boost_stops: if ultrahdr_active { recipe.hdr_boost_stops } else { 0.0 },
            hdr_max_stops,
            hdr_peak_linear,
            has_hal_tm,
            hal_tm_packed,
            adrc_lut_packed,
            ltm_grid_pairs,
            synced_y_grid: y_grid_owned,
            has_spatial_gain,
            vf_spatial_strength,
            vf_spatial_corr,
            m_sync_p3: m_sync_opt,
            vf_snap_age_ms: rad.vf_snap_age_ms,
            vf_payload_age_ms: rad.vf_payload_age_ms,
            vf_sensor_ts_valid: rad.vf_sensor_ts_valid,
            meso_strength,
            ccm,
            cam_lum,
            lut_conv,
            dom_min,
            dom_max,
            shaper_min,
            shaper_max,
            shaper_len,
            lut_bias_g,
            adrc_fit,
            adrc_vec,
            lw_out,
            sdr_s_p,
            inv_w_m1: 1.0 / width.saturating_sub(1).max(1) as f32,
            inv_h_m1: 1.0 / height.saturating_sub(1).max(1) as f32,
            is_srgb_working: if recipe.output_space == OutputColorSpace::Srgb { 1.0 } else { 0.0 },
            film_fx_vec,
        }
    }

    #[inline]
    pub fn applied_stops(&self) -> f32 {
        if self.ultrahdr_active { self.hdr_max_stops } else { 0.0 }
    }

    #[inline]
    pub fn stripe_uniform(&self, stripe_y: u32, sh: u32, top_halo: u32) -> Pass2Uniform {
        self.tile_uniform(stripe_y, sh, top_halo, 0, self.width, 0, self.width)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn tile_uniform(
        &self,
        stripe_y: u32,
        sh: u32,
        top_halo: u32,
        tile_x: u32,
        tile_w: u32,
        left_halo: u32,
        src_stride: u32,
    ) -> Pass2Uniform {
        let mut hal_tm = self.hal_tm_packed;
        hal_tm[16][3] = self.meso_strength;
        let mut adrc_lut = self.adrc_lut_packed;
        adrc_lut[16][1] = left_halo as f32;
        adrc_lut[16][2] = src_stride as f32;
        adrc_lut[16][3] = if self.has_spatial_gain { 1.0 } else { 0.0 };
        Pass2Uniform {
            width: self.width,
            height: self.height,
            stripe_y,
            stripe_h: sh,
            gm_width: self.gm_w,
            gm_height: self.gm_h,
            drt_mode: self.drt_mode,
            lut_mode: self.lut_mode_u32,
            log_space: self.log_space_u32,
            lut_size: self.lut_size,
            enable_dither: self.enable_dither,
            gm_rgb_mode: self.gm_rgb_mode,
            exposure_gain: self.exposure_gain,
            lut_strength: self.lut_strength,
            hdr_boost_stops: self.hdr_boost_stops,
            has_hal_tm: self.has_hal_tm,
            ccm_r: [self.ccm[0][0], self.ccm[0][1], self.ccm[0][2], top_halo as f32],
            ccm_g: [self.ccm[1][0], self.ccm[1][1], self.ccm[1][2], self.lut_conv],
            ccm_b: [self.ccm[2][0], self.ccm[2][1], self.ccm[2][2], self.hdr_peak_linear],
            domain_min: [self.dom_min[0], self.dom_min[1], self.dom_min[2], self.lut_bias_g],
            domain_max: [
                self.dom_max[0],
                self.dom_max[1],
                self.dom_max[2],
                if self.hdr_max_stops > 0.0 { 1.0 / self.hdr_max_stops } else { 0.0 },
            ],
            adrc_params: self.adrc_vec,
            lum_weights: [self.lw_out[0], self.lw_out[1], self.lw_out[2], self.sdr_s_p],
            drt_hoist: [tile_x as f32, self.inv_w_m1, self.inv_h_m1, self.is_srgb_working],
            shaper_min: [self.shaper_min[0], self.shaper_min[1], self.shaper_min[2], self.shaper_len as f32],
            shaper_max: [self.shaper_max[0], self.shaper_max[1], self.shaper_max[2], tile_w as f32],
            hal_tm,
            adrc_lut,
            film_fx: self.film_fx_vec,
        }
    }
}

pub fn pack_hal_tm_opt_code(curve_opt: Option<[f32; 65]>, mode_code: u32) -> (u32, [[f32; 4]; 17]) {
    let mut packed = [[0.0f32; 4]; 17];
    if let Some(curve) = curve_opt {
        for (i, &v) in curve.iter().enumerate() {
            packed[i >> 2][i & 3] = v;
        }
        // Perf P1-3: Hoist linear endpoint y64 and C1 highlight slope s1 into unused hal_tm[16].y/.z!
        let y63 = cam_color::oetf_to_linear(curve[63], OutputColorSpace::Srgb);
        let y64 = cam_color::oetf_to_linear(curve[64], OutputColorSpace::Srgb);
        let s1 = ((y64 - y63) * 32.0).clamp(0.25, 2.0);
        packed[16][1] = y64;
        packed[16][2] = s1;
        (mode_code, packed)
    } else {
        (0, packed)
    }
}

pub fn pack_hal_tm_opt_mode(curve_opt: Option<[f32; 65]>, per_channel: bool) -> (u32, [[f32; 4]; 17]) {
    pack_hal_tm_opt_code(curve_opt, if per_channel { 2 } else { 1 })
}

pub fn pack_hal_tm_opt(curve_opt: Option<[f32; 65]>) -> (u32, [[f32; 4]; 17]) {
    pack_hal_tm_opt_code(curve_opt, 2)
}

pub fn compute_drt_s_p(drt_mode: DrtMode, peak: f32) -> f32 {
    let p_peak = peak.max(0.25);
    let mid = 0.18f32;
    match drt_mode {
        DrtMode::OpenDrt => {
            let m_fl = (mid * mid) / (mid + 0.008);
            m_fl.powf(1.28) * ((p_peak - mid).max(0.05) / mid)
        }
        DrtMode::AgX => {
            let m_fl = (mid * mid) / (mid + 0.005);
            m_fl.powf(1.32) * ((p_peak - mid).max(0.05) / mid)
        }
        DrtMode::Standard => 0.0,
    }
}

pub fn lut_convert_mode(output_space: OutputColorSpace, lut: Option<&Lut3D>, lut_mode: LutMode) -> f32 {
    if matches!(lut_mode, LutMode::LogShaper(_)) {
        return 0.0;
    }
    let effective_lut_space = match (lut, lut_mode) {
        (Some(l), LutMode::DisplayReferred(_)) | (Some(l), LutMode::AdaptiveBlend) => {
            l.effective_space()
        }
        _ => output_space,
    };
    match (output_space, effective_lut_space) {
        (OutputColorSpace::DisplayP3, OutputColorSpace::Srgb) => 1.0,
        (OutputColorSpace::Srgb, OutputColorSpace::DisplayP3) => -1.0,
        _ => 0.0,
    }
}

/// Applies manual Kelvin WB override or AWB solver to a cloned `FrameRadiometry`.
pub fn apply_wb_override<F>(rad: &FrameRadiometry, recipe: &DevelopRecipe, solve_awb: F) -> (FrameRadiometry, u32)
where
    F: FnOnce(&mut FrameRadiometry) -> u32,
{
    let mut eff = rad.clone();
    let cct = if let Some(k) = recipe
        .manual_wb_kelvin
        .filter(|&k| k.is_finite() && (1800.0..=15000.0).contains(&k))
    {
        eff.as_shot_neutral = sensor_neutral_for_cct(&eff, k as f64);
        k.round() as u32
    } else if recipe.awb_mode != AwbMode::HalRaw {
        solve_awb(&mut eff)
    } else {
        let (_, k) = cam_color::interpolate_color_matrix(&eff);
        if k.is_finite() && (1500.0..=20000.0).contains(&k) {
            k.round() as u32
        } else {
            0
        }
    };
    (eff, cct)
}

/// Uploads the active 3D LUT as a `Rgba16Float` (or 4x smaller `R16Float` for Mono Pro strictly
/// achromatic LUTs where `pass2_mono_drt_lut` reads `.x` only) `TextureView`, cached by SHA-256 + mode.
pub fn ensure_lut_tex(
    slot: &mut Option<(wgpu::Texture, wgpu::TextureView, u64, String)>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lut: Option<&Lut3D>,
    mono_r16: bool,
) -> wgpu::TextureView {
    let use_r16 = mono_r16 && lut.is_some();
    let lut_key = match lut {
        Some(l) if use_r16 => format!("{}|r16", l.sha256),
        Some(l) => l.sha256.clone(),
        None => "__none__".into(),
    };
    if slot.as_ref().map(|(_, _, _, key)| key != &lut_key).unwrap_or(true) {
        let (s, bytes, format, bpp, lbl) = if let Some(l) = lut {
            if use_r16 {
                (l.size as u32, pack_r16f(l), wgpu::TextureFormat::R16Float, 2u32, "lut-3d-r16f")
            } else {
                (l.size as u32, pack_rgba16f(l), wgpu::TextureFormat::Rgba16Float, 8u32, "lut-3d-rgba16f")
            }
        } else {
            (1u32, vec![0u8; 8], wgpu::TextureFormat::Rgba16Float, 8u32, "lut-3d-rgba16f")
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(lbl),
            size: wgpu::Extent3d { width: s, height: s, depth_or_array_layers: s },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D3),
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(s * bpp),
                rows_per_image: Some(s),
            },
            wgpu::Extent3d { width: s, height: s, depth_or_array_layers: s },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        *slot = Some((tex, view, bytes.len() as u64, lut_key));
    }
    slot.as_ref().unwrap().1.clone()
}

/// Uploads any `.cube` `shaper_1d` table (`Vec<[f32; 3]>`) as a `vec4<f32>` storage buffer cached
/// by LUT SHA-256, giving 0.0 LSB exact CPU↔GPU parity for `LogShaper(Custom1D)` with zero folding!
pub fn ensure_shaper_1d_buf(
    slot: &mut Option<(wgpu::Buffer, u64, String)>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dummy: &wgpu::Buffer,
    lut: Option<&Lut3D>,
    active: bool,
) -> wgpu::Buffer {
    if !active {
        return dummy.clone();
    }
    let Some(l) = lut else { return dummy.clone(); };
    let Some(sh) = l.shaper_1d.as_ref().filter(|s| s.data.len() >= 2) else {
        return dummy.clone();
    };
    if slot.as_ref().map(|(_, _, key)| key != &l.sha256).unwrap_or(true) {
        let mut packed = Vec::with_capacity(sh.data.len());
        for &[r, g, b] in &sh.data {
            packed.push([r, g, b, 0.0f32]);
        }
        let bytes = bytemuck::cast_slice(&packed);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lut-shaper-1d"),
            size: bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, bytes);
        *slot = Some((buf, bytes.len() as u64, l.sha256.clone()));
    }
    slot.as_ref().unwrap().0.clone()
}
