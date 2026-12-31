//! Optics/denoise/tiling planner and Pass 1 / Optics / Chroma Pyramid GPU uniform structures.

use bytemuck::{Pod, Zeroable};
use cam_color::{
    build_airy_psf_7x7, build_sr2x_effective_psf_7x7, compute_auto_denoise_strengths_full,
    compute_effective_burst_n_for_mode, compute_effective_chroma_burst_n_for_mode,
    compute_wiener_floor_strength_full, is_identity_tca, macro_pyr_octave_decay,
    resolve_ldc_params, resolve_mono_detail_params, LdcParams,
    MonoDetailParams,
};
use cam_core::{DevelopRecipe, FrameRadiometry};

/// Exact HPM stripe working-set budgets & guards (`v2.3.0` A1: compile-time `SOLVER <= GUARD` invariant
/// prevents raising the solver above `ldc_over_budget` and silently dropping `macro_pyr`).
pub(crate) const HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES: usize = 24 * 1024 * 1024;
pub(crate) const HPM_SINGLE_12MP_GUARD_BYTES: u64 = 24 * 1024 * 1024;
pub(crate) const HPM_DEFAULT_GUARD_BYTES: u64 = 18 * 1024 * 1024;
const _: () = assert!((HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES as u64) <= HPM_SINGLE_12MP_GUARD_BYTES);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Pass1Uniform {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) row_stride: u32,
    pub(crate) raw_format: u32,
    pub(crate) cfa_pattern: u32,
    pub(crate) lsc_rows: u32,
    pub(crate) lsc_cols: u32,
    pub(crate) stripe_y: u32,
    pub(crate) stripe_h: u32,
    pub(crate) highlight_rec: u32,
    pub(crate) has_sat_mask: u32,
    pub(crate) has_global_rim: u32,
    pub(crate) black_level: [f32; 4],
    pub(crate) white_level: [f32; 4],
    pub(crate) ceiling: [f32; 4],
    pub(crate) wb_gains: [f32; 4],
    pub(crate) global_rim: [f32; 4],
    pub(crate) rim_grid: [[f32; 4]; 24],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MonoPass1Uniform {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) row_stride: u32,
    pub(crate) raw_format: u32,
    pub(crate) cfa_pattern: u32,
    pub(crate) lsc_rows: u32,
    pub(crate) lsc_cols: u32,
    pub(crate) stripe_y: u32,
    pub(crate) stripe_h: u32,
    pub(crate) highlight_rec: u32,
    pub(crate) has_sat_mask: u32,
    pub(crate) has_global_rim: u32,
    pub(crate) black_level: [f32; 4],
    pub(crate) white_level: [f32; 4],
    pub(crate) ceiling: [f32; 4],
    pub(crate) wb_gains: [f32; 4],
    pub(crate) global_rim: [f32; 4],
    pub(crate) rim_grid: [[f32; 4]; 24],
    pub(crate) noise_s_phase: [f32; 4],
    pub(crate) noise_o_phase: [f32; 4],
    pub(crate) cam_lum: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct OpticsUniform {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stripe_y: u32,
    pub(crate) stripe_h: u32,
    pub(crate) out_y_off: u32,
    pub(crate) out_y_h: u32,
    pub(crate) local_contrast: f32,
    pub(crate) psf_strength: f32,
    pub(crate) luma_denoise: f32,
    pub(crate) noise_var: f32,
    pub(crate) tca_enable: u32,
    pub(crate) chroma_denoise: f32,
    pub(crate) denoise_step: u32,
    pub(crate) denoise_flags: u32,
    pub(crate) pad0: u32,
    pub(crate) pad1: u32,
    pub(crate) tca_red: [f32; 4],
    pub(crate) tca_blue: [f32; 4],
    pub(crate) denoise_params: [f32; 4],
    pub(crate) cam_lum_lsc: [f32; 4],
    pub(crate) lsc_extra: [f32; 4],
    pub(crate) ldc_k: [f32; 4],      // [k1, k2, k3, k4]
    pub(crate) ldc_intr0: [f32; 4],  // [k5, fx, fy, cx]
    pub(crate) ldc_intr1: [f32; 4],  // [cy, s, ldc_scale, ldc_enable]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ChromaPyrUniform {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) ext_x0: u32,
    pub(crate) ext_w: u32,
    pub(crate) stripe_y: u32,
    pub(crate) stripe_h: u32,
    pub(crate) out_y_off: u32,
    pub(crate) out_y_h: u32,
    pub(crate) coarse_w: u32,
    pub(crate) coarse_h: u32,
    pub(crate) ds: u32,
    pub(crate) step: u32,
    pub(crate) chroma_strength: f32,
    pub(crate) c_mult: f32,
    pub(crate) wiener_floor: f32,
    pub(crate) shadow_knee_y: f32,
    pub(crate) noise_params: [f32; 4],
    pub(crate) cam_lum_lsc: [f32; 4],
    pub(crate) lsc_wb_decay: [f32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpticsStageKind {
    Tca,
    DenoiseStep1,
    DenoiseAtrous,
    ChromaMacroPyr,
    LcPsf,
    PsfOnly,
    MonoWarp,
    MonoDetail,
}

pub(crate) enum OpticsStagePayload {
    Standard(OpticsUniform),
    MacroPyr {
        unis: [ChromaPyrUniform; 5],
        coarse_w: u32,
        coarse_h: u32,
    },
}

pub(crate) struct OpticsPlanStep {
    pub(crate) kind: OpticsStageKind,
    pub(crate) payload: OpticsStagePayload,
    pub(crate) out_y_h: u32,
}

pub(crate) struct OpticsConfig {
    pub(crate) mono_mode: bool,
    pub(crate) mono_detail: MonoDetailParams,
    pub(crate) need_denoise: bool,
    pub(crate) shadow_luma_active: bool,
    pub(crate) shadow_jac: f32,
    pub(crate) shadow_knee_y: f32,
    pub(crate) user_denoise_scale: f32,
    pub(crate) fcs_loca_active: bool,
    pub(crate) use_macro_pyr: bool,
    pub(crate) macro_shadow_only: bool,
    pub(crate) is_native_single: bool,
    pub(crate) macro_requested: bool,
    pub(crate) macro_drop_reason: &'static str,
    pub(crate) halo_requested: u32,
    pub(crate) shadow_occupancy: f32,
    pub(crate) shadow_display_sigma: f32,
    pub(crate) macro_pyr_ds: u32,
    pub(crate) need_lc_psf: bool,
    pub(crate) ultra_quality: bool,
    pub(crate) ultra_two_pass_psf: bool,
    pub(crate) tca_active: bool,
    pub(crate) ldc_active: bool,
    pub(crate) ldc: Option<LdcParams>,
    pub(crate) chroma_s: f32,
    pub(crate) macro_chroma_s: f32,
    pub(crate) pre_lift_chroma_s: f32,
    pub(crate) luma_s: f32,
    pub(crate) wiener_floor: f32,
    pub(crate) noise_s: f32,
    pub(crate) noise_o: f32,
    pub(crate) chroma_var_boost: f32,
    pub(crate) ccm_u_asym: f32,
    pub(crate) ccm_v_asym: f32,
    pub(crate) chroma_noise_s: f32,
    pub(crate) chroma_noise_o: f32,
    pub(crate) noise_var: f32,
    pub(crate) psf_s: f32,
    pub(crate) psf_w1d: [f32; 4],
    pub(crate) local_contrast: f32,
    pub(crate) wb: [f32; 3],
    pub(crate) lsc_center: f32,
    pub(crate) lsc_corner: f32,
    pub(crate) tca_red: [f64; 3],
    pub(crate) tca_blue: [f64; 3],
    pub(crate) base_halo: u32,
    pub(crate) halo: u32,
    pub(crate) tile_core_w: u32,
    pub(crate) n_tx: usize,
    pub(crate) stripe_core_max_h: u32,
    pub(crate) stripe_px: usize,
    pub(crate) pyr_max_px: usize,
    pub(crate) sdr_max_px: usize,
    pub(crate) n_stages: usize,
    pub(crate) pyr_stage_idx: Option<usize>,
}

impl OpticsConfig {
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn build(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale, 2048, false, 1.0, 0.06,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn build_mono_jac(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        mono_mode: bool,
        shadow_jac: f32,
        shadow_knee_y: f32,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale, 2048, mono_mode, shadow_jac, shadow_knee_y,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn build_mono(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        mono_mode: bool,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale, 2048, mono_mode, 1.0, 0.06,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn build_with_tile_cap(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        max_tile_w: u32,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale, max_tile_w, false, 1.0, 0.06,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn build_with_tile_cap_mono(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        max_tile_w: u32,
        mono_mode: bool,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale, max_tile_w, mono_mode, 1.0, 0.06,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_tile_cap_mono_jac(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        max_tile_w: u32,
        mono_mode: bool,
        shadow_jac: f32,
        shadow_knee_y: f32,
    ) -> Self {
        Self::build_with_tile_cap_mono_jac_occ(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale,
            max_tile_w, mono_mode, shadow_jac, shadow_knee_y, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_tile_cap_mono_jac_occ(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        max_tile_w: u32,
        mono_mode: bool,
        shadow_jac: f32,
        shadow_knee_y: f32,
        raw_y_grid_16x12: Option<&[f32]>,
    ) -> Self {
        Self::build_full(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev, ccm_var_scale,
            max_tile_w, mono_mode, shadow_jac, shadow_knee_y, raw_y_grid_16x12,
            normal_frames_merged <= 1 && !sr2x_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_full(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_var_scale: f32,
        max_tile_w: u32,
        mono_mode: bool,
        display_shadow_jac: f32,
        display_shadow_knee_y: f32,
        synced_y_grid: Option<&[f32]>,
        is_native_single: bool,
    ) -> Self {
        Self::build_full_with_ccm_scales(
            w, h, rad, recipe, normal_frames_merged, sr2x_mode, extra_lift_ev,
            (ccm_var_scale, 1.0, 1.0), max_tile_w, mono_mode, display_shadow_jac,
            display_shadow_knee_y, synced_y_grid, is_native_single,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_full_with_ccm_scales(
        w: u32,
        h: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        normal_frames_merged: u32,
        sr2x_mode: bool,
        extra_lift_ev: f32,
        ccm_scales: (f32, f32, f32),
        max_tile_w: u32,
        mono_mode: bool,
        display_shadow_jac: f32,
        display_shadow_knee_y: f32,
        synced_y_grid: Option<&[f32]>,
        is_native_single: bool,
    ) -> Self {
        let (ccm_var_scale, ccm_u_asym, ccm_v_asym) = ccm_scales;
        let boost_g = rad.post_raw_boost_gain();
        let boost_ev = rad.post_raw_boost_ev();
        let (shadow_jac, shadow_knee_y) = cam_color::effective_shadow_jacobian_for_boost(
            display_shadow_jac,
            display_shadow_knee_y,
            boost_g,
        );
        let eff_n = compute_effective_burst_n_for_mode(normal_frames_merged, sr2x_mode);
        let chroma_eff_n = compute_effective_chroma_burst_n_for_mode(normal_frames_merged, sr2x_mode);
        let ccm_s = if ccm_var_scale.is_finite() { ccm_var_scale.clamp(1.0, 2.2) } else { 1.0 };
        let chroma_var_boost = ((eff_n / chroma_eff_n.max(1.0)) * ccm_s).max(1.0);
        let (pre_lift_chroma_s, _) = compute_auto_denoise_strengths_full(
            rad,
            recipe.enable_chroma_denoise,
            recipe.denoise_strength,
            normal_frames_merged,
            0.0,
            sr2x_mode,
            ccm_s,
        );
        let (chroma_s, mut luma_s) = compute_auto_denoise_strengths_full(
            rad,
            recipe.enable_chroma_denoise,
            recipe.denoise_strength,
            normal_frames_merged,
            extra_lift_ev,
            sr2x_mode,
            ccm_s,
        );
        if recipe.ultra_quality {
            // Account for net ADRC/ETTR + post-RAW digital boost so high-DR low-ISO LOFIC ULTRA
            // captures retain gentle noise-gated luma denoise while daylight stays 0.0.
            let eff_ultra_iso = (rad.iso as f32) * boost_g * extra_lift_ev.clamp(0.0, 2.5).exp2();
            luma_s = if eff_ultra_iso < 800.0 { 0.0 } else { luma_s.min(0.25) };
        }
        let (lsc_center, lsc_corner) = rad.lsc_center_corner_gains();
        let user_denoise_scale = if !mono_mode && recipe.enable_chroma_denoise {
            recipe.denoise_strength.clamp(0.0, 1.5)
        } else {
            0.0
        };
        let shadow_luma_active =
            !mono_mode && user_denoise_scale > 1e-4 && (shadow_jac > 1.01 || lsc_corner > 2.5);
        let need_denoise = if mono_mode { false } else { chroma_s > 1e-4 || luma_s > 1e-4 };
        let fcs_loca_active = if mono_mode { false } else { recipe.enable_tca_correction };
        let macro_pyr_ds: u32 = if sr2x_mode { 4 } else { 2 };
        // Use unmodified display-referred `(display_shadow_jac, display_shadow_knee_y)` against
        // post-`M_sync` post-boost `synced_y_grid` (matches CPU `pipeline.rs` 1:1, zero double-count!).
        let shadow_occupancy = cam_color::estimate_shadow_occupancy(
            rad, synced_y_grid, display_shadow_jac, display_shadow_knee_y,
        );
        let (macro_gate, macro_shadow_only, shadow_display_sigma) =
            cam_color::should_enable_macro_chroma_pyr_mode(
                rad, chroma_s, normal_frames_merged, extra_lift_ev, sr2x_mode, ccm_s,
                display_shadow_jac, shadow_occupancy, is_native_single && !recipe.ultra_quality,
            );
        let macro_requested = !mono_mode
            && need_denoise
            && w >= macro_pyr_ds * 4
            && h >= macro_pyr_ds * 4
            && macro_gate;
        let mut use_macro_pyr = macro_requested;
        let mut macro_drop_reason: &'static str = if macro_requested { "" } else { "not_requested" };
        let wiener_floor = if !mono_mode && need_denoise {
            compute_wiener_floor_strength_full(
                rad, recipe.denoise_strength, normal_frames_merged, extra_lift_ev, sr2x_mode, ccm_s,
            )
        } else {
            0.0
        };
        let (g_ns_p, g_no_p) = rad.green_noise_profile();
        let psf_lift_g = (0.5 * (extra_lift_ev.max(0.0) + boost_ev).clamp(0.0, 3.0)).exp2();
        let psf_noise_s = ((g_ns_p as f32) / eff_n.max(1.0)) * psf_lift_g;
        let psf_noise_o = ((g_no_p as f32) / eff_n.max(1.0)) * psf_lift_g * psf_lift_g;
        let psf_s = if recipe.enable_psf_deconv {
            cam_color::effective_psf_strength(recipe.psf_strength, psf_noise_s, psf_noise_o)
        } else {
            0.0
        };
        let ultra_two_pass_psf = !mono_mode && recipe.ultra_quality && psf_s > 1e-4;
        let need_lc_psf = if mono_mode {
            true
        } else {
            recipe.local_contrast.abs() > 1e-4 || psf_s > 1e-4
        };
        let mut tca_active = recipe.enable_tca_correction
            && (!is_identity_tca(rad.tca_red_poly) || !is_identity_tca(rad.tca_blue_poly));
        let mut ldc = if recipe.enable_tca_correction {
            resolve_ldc_params(rad, rad.tca_red_poly, rad.tca_blue_poly)
        } else {
            None
        };
        // v2.0.0: Tight per-tile Brown-Conrady source bboxes eliminate the old `min(1024)` cap on
        // 0.6x ultrawide 50MP (`n_tx: 8 -> 5`, `-15.5%` extended pixels, 0-LSB exact inside 18 MiB HPM!).
        let eff_max_tile_w = max_tile_w;
        let (tile_core_w, n_tx) = if sr2x_mode && w > eff_max_tile_w {
            let cap = (eff_max_tile_w & !15).max(32);
            let min_ntx = w.div_ceil(cap).clamp(2, 8) as usize;
            let mut best_tw = cap;
            let mut best_ntx = min_ntx;
            let mut best_score = f64::INFINITY;
            for cand_ntx in min_ntx..=8usize {
                let tw = ((w.div_ceil(cand_ntx as u32) + 15) & !15).clamp(32, cap);
                let actual_ntx = w.div_ceil(tw) as usize;
                let d = compute_stripe_dims_2d_exact(
                    w, h, tw, actual_ntx, need_denoise, shadow_luma_active, fcs_loca_active,
                    use_macro_pyr, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
                    tca_active, ldc.as_ref(), rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
                );
                let n_stripes = h.div_ceil(d.stripe_core_max_h.max(1)) as f64;
                let score = d.total_ext_px * (1.0 + 0.012 * n_stripes);
                if score < best_score {
                    best_score = score;
                    best_tw = tw;
                    best_ntx = actual_ntx;
                }
            }
            (best_tw, best_ntx)
        } else {
            (w, 1)
        };
        let mut dims = compute_stripe_dims_2d_exact(
            w, h, tile_core_w, n_tx, need_denoise, shadow_luma_active, fcs_loca_active,
            use_macro_pyr, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
            tca_active, ldc.as_ref(), rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
        );
        let halo_requested = dims.halo;
        // Exact working set per pixel: inter_a (8B) + inter_b (8B) + pyr_a/b (2*8 / ds^2 -> +1B @ ds=4, +4B @ ds=2).
        let mut bpp_est: u64 = if use_macro_pyr { if macro_pyr_ds >= 4 { 18 } else { 20 } } else { 16 };
        let hpm_guard_bytes: u64 = if !sr2x_mode && n_tx <= 1 && (w as u64).saturating_mul(h as u64) >= 2_000_000 {
            HPM_SINGLE_12MP_GUARD_BYTES
        } else {
            HPM_DEFAULT_GUARD_BYTES
        };
        let ldc_over_budget = |d: &StripeDims2D, bpp: u64| -> bool {
            (d.max_tile_px as u64).saturating_mul(bpp) > hpm_guard_bytes
                || (d.stripe_core_max_h < h
                    && (d.stripe_core_max_h < 32
                        || d.stripe_ext_max_h > d.stripe_core_max_h.saturating_mul(8)))
        };
        if ldc.is_some() && use_macro_pyr && ldc_over_budget(&dims, bpp_est) {
            let d_no_pyr = compute_stripe_dims_2d_exact(
                w, h, tile_core_w, n_tx, need_denoise, shadow_luma_active, fcs_loca_active,
                false, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
                tca_active, ldc.as_ref(), rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
            );
            if !ldc_over_budget(&d_no_pyr, 16) {
                log::info!(
                    "dropping optional macro chroma pyramid at {w}x{h} (n_tx={n_tx}) so stripe-local LDC fits inside {} MiB HPM",
                    hpm_guard_bytes / (1024 * 1024)
                );
                use_macro_pyr = false;
                macro_drop_reason = "hpm_ldc_budget";
                bpp_est = 16;
                dims = d_no_pyr;
            }
        }
        if ldc.is_some() && ldc_over_budget(&dims, bpp_est) {
            log::warn!(
                "disabling stripe-local LDC at {w}x{h} (sr2x={sr2x_mode}, ext={}x{}) to stay inside {} MiB HPM",
                dims.max_ext_w, dims.stripe_ext_max_h, hpm_guard_bytes / (1024 * 1024)
            );
            ldc = None;
            dims = compute_stripe_dims_2d_exact(
                w, h, tile_core_w, n_tx, need_denoise, shadow_luma_active, fcs_loca_active,
                use_macro_pyr, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
                tca_active, None, rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
            );
        }
        if tca_active
            && ldc.is_none()
            && ((dims.max_tile_px as u64).saturating_mul(bpp_est) > hpm_guard_bytes
                || (dims.stripe_core_max_h < h
                    && (dims.stripe_core_max_h < 48
                        || dims.stripe_ext_max_h > dims.stripe_core_max_h.saturating_mul(3))))
        {
            log::warn!(
                "disabling stripe-local TCA at {w}x{h} (sr2x={sr2x_mode}, ext={}x{}) to stay inside {} MiB HPM",
                dims.max_ext_w, dims.stripe_ext_max_h, hpm_guard_bytes / (1024 * 1024)
            );
            tca_active = false;
            dims = compute_stripe_dims_2d_exact(
                w, h, tile_core_w, n_tx, need_denoise, shadow_luma_active, fcs_loca_active,
                use_macro_pyr, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
                false, None, rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
            );
        }
        if use_macro_pyr
            && n_tx == 1
            && ((dims.max_tile_px as u64).saturating_mul(bpp_est) > hpm_guard_bytes
                || (dims.stripe_core_max_h < h
                    && (dims.stripe_core_max_h < 48
                        || dims.stripe_ext_max_h > dims.stripe_core_max_h.saturating_mul(3))))
        {
            log::warn!(
                "disabling 1D macro chroma pyramid at {w}x{h} (ext={}x{}, core_h={}) to prevent stripe collapse / HPM spill",
                dims.max_ext_w, dims.stripe_ext_max_h, dims.stripe_core_max_h
            );
            use_macro_pyr = false;
            macro_drop_reason = "hpm_1d_stripe_budget";
            dims = compute_stripe_dims_2d_exact(
                w, h, tile_core_w, n_tx, need_denoise, shadow_luma_active, fcs_loca_active,
                false, macro_pyr_ds, need_lc_psf, ultra_two_pass_psf,
                tca_active, ldc.as_ref(), rad.tca_red_poly, rad.tca_blue_poly, sr2x_mode,
            );
        }
        let base_pitch = rad.effective_pixel_pitch_um();
        let (_, psf_w1d, _) = if sr2x_mode {
            build_sr2x_effective_psf_7x7(
                rad.f_number,
                base_pitch * 0.5,
                if recipe.ultra_quality { 10 } else { 6 },
            )
        } else {
            build_airy_psf_7x7(rad.f_number, base_pitch)
        };
        let (g_noise_s, g_noise_o) = rad.green_noise_profile();
        let noise_s = (g_noise_s as f32) / eff_n;
        let noise_o = (g_noise_o as f32) / eff_n;
        let chroma_noise_s = noise_s * chroma_var_boost;
        let chroma_noise_o = noise_o * chroma_var_boost;
        let mono_detail = resolve_mono_detail_params(
            normal_frames_merged,
            sr2x_mode,
            recipe.ultra_quality,
            recipe.local_contrast,
            noise_s,
            noise_o,
            lsc_center,
            extra_lift_ev.max(0.0) + boost_ev,
            recipe.enable_chroma_denoise,
            recipe.denoise_strength,
        )
        .with_shadow_jacobian(shadow_jac, shadow_knee_y);
        let lc_stages = if ultra_two_pass_psf { 2 } else { usize::from(need_lc_psf) };
        let ldc_active = ldc.is_some();
        let tca_ldc_stage = usize::from(tca_active || ldc_active);
        let pyr_stage_idx = if use_macro_pyr {
            Some(tca_ldc_stage + 3)
        } else {
            None
        };
        let dn_stages = if need_denoise {
            if use_macro_pyr { 4 } else { 3 }
        } else if fcs_loca_active || shadow_luma_active {
            1
        } else {
            0
        };
        let n_stages = tca_ldc_stage + dn_stages + lc_stages;
        let pyr_max_px = if use_macro_pyr { dims.pyr_max_px } else { 0 };
        let sh_macro_cs = if is_native_single && !sr2x_mode && normal_frames_merged <= 1
            && !recipe.ultra_quality && display_shadow_jac >= 1.5 && user_denoise_scale > 1e-4
        {
            let t_sig = ((shadow_display_sigma - 0.014) / 0.036).clamp(0.0, 1.0);
            (t_sig * t_sig * (3.0 - 2.0 * t_sig) * 0.65 * user_denoise_scale).clamp(0.0, 0.85)
        } else {
            0.0
        };
        let macro_chroma_s = chroma_s.max(sh_macro_cs);
        Self {
            mono_mode,
            mono_detail,
            need_denoise,
            shadow_luma_active,
            shadow_jac,
            shadow_knee_y,
            user_denoise_scale,
            fcs_loca_active,
            use_macro_pyr,
            macro_shadow_only: use_macro_pyr && macro_shadow_only,
            is_native_single: is_native_single && !sr2x_mode && normal_frames_merged <= 1,
            macro_requested,
            macro_drop_reason,
            halo_requested,
            shadow_occupancy,
            shadow_display_sigma,
            macro_pyr_ds,
            need_lc_psf,
            ultra_quality: recipe.ultra_quality,
            ultra_two_pass_psf,
            tca_active,
            ldc_active,
            ldc,
            chroma_s,
            macro_chroma_s,
            pre_lift_chroma_s,
            luma_s,
            wiener_floor,
            noise_s,
            noise_o,
            chroma_var_boost,
            ccm_u_asym,
            ccm_v_asym,
            chroma_noise_s,
            chroma_noise_o,
            noise_var: noise_s * 0.18 + noise_o,
            psf_s,
            psf_w1d,
            local_contrast: recipe.local_contrast,
            wb: rad.wb_gains(),
            lsc_center,
            lsc_corner,
            tca_red: rad.tca_red_poly,
            tca_blue: rad.tca_blue_poly,
            base_halo: dims.base_halo,
            halo: dims.halo,
            tile_core_w,
            n_tx,
            stripe_core_max_h: dims.stripe_core_max_h,
            stripe_px: dims.max_tile_px,
            pyr_max_px,
            sdr_max_px: (w as usize) * (dims.stripe_core_max_h as usize),
            n_stages,
            pyr_stage_idx,
        }
    }

    /// Tight per-stripe `(ext_y0, ext_y1)` source span for `stripe_y .. stripe_y + sh`.
    /// When LDC/TCA is active, evaluates exact Brown-Conrady + TCA bounds so center stripes avoid
    /// paying corner distortion halos (`0-LSB` exact, `ext_y0` 16-row aligned).
    pub(crate) fn stripe_y_bounds(&self, w: u32, h: u32, stripe_y: u32, sh: u32) -> (u32, u32) {
        if !self.ldc_active && !self.tca_active {
            let ext_y0 = stripe_y.saturating_sub(self.halo) & !15;
            let ext_y1 = ((stripe_y + sh + self.halo + 3) & !3).min(h);
            return (ext_y0, ext_y1);
        }
        let (_, _, ey0, ey1) = compute_tight_warp_bounds(
            w, h, 0, w, stripe_y, sh, self.base_halo, self.tca_active, self.ldc.as_ref(),
            self.tca_red, self.tca_blue,
        );
        (ey0, ey1)
    }

    /// Tight per-tile `(ext_x0, ext_w, left_halo)` for horizontal tile `[core_x0 .. core_x0 + core_w)`
    /// inside stripe `[stripe_y .. stripe_y + sh)` (`ext_x0` 16-px aligned).
    pub(crate) fn tile_x_bounds(
        &self,
        w: u32,
        h: u32,
        core_x0: u32,
        core_w: u32,
        stripe_y: u32,
        sh: u32,
    ) -> (u32, u32, u32) {
        if self.n_tx <= 1 {
            return (0, w, 0);
        }
        if !self.ldc_active && !self.tca_active {
            let ext_x0 = core_x0.saturating_sub(self.halo) & !15;
            let ext_x1 = ((core_x0 + core_w + self.halo + 3) & !3).min(w);
            return (ext_x0, ext_x1 - ext_x0, core_x0 - ext_x0);
        }
        let (ex0, ex1, _, _) = compute_tight_warp_bounds(
            w, h, core_x0, core_w, stripe_y, sh, self.base_halo, self.tca_active, self.ldc.as_ref(),
            self.tca_red, self.tca_blue,
        );
        (ex0, ex1 - ex0, core_x0 - ex0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_plan(
        &self,
        w: u32,
        h: u32,
        ext_y0: u32,
        ext_h: u32,
        top_halo: u32,
        sh: u32,
        cam_lum: [f32; 3],
    ) -> Vec<OpticsPlanStep> {
        self.build_plan_tile(w, h, 0, w, ext_y0, ext_h, top_halo, sh, cam_lum)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_plan_tile(
        &self,
        w: u32,
        h: u32,
        ext_x0: u32,
        ext_w: u32,
        ext_y0: u32,
        ext_h: u32,
        top_halo: u32,
        sh: u32,
        cam_lum: [f32; 3],
    ) -> Vec<OpticsPlanStep> {
        let mut plan = Vec::with_capacity(self.n_stages);
        let wr_g = self.wb[0].max(0.5);
        let wb_g = self.wb[2].max(0.5);
        let lc_tail = if self.ultra_two_pass_psf {
            12u32
        } else if self.need_lc_psf {
            6u32
        } else {
            0u32
        };
        let pyr_margin: u32 = if self.use_macro_pyr { 9 * self.macro_pyr_ds - 1 } else { 0 };
        let dn_radius: u32 = if self.need_denoise {
            (if self.fcs_loca_active { 8 } else { 7 }) + pyr_margin
        } else if self.fcs_loca_active {
            2
        } else if self.shadow_luma_active {
            1
        } else {
            0
        };
        let tile_pad0 = ext_x0;
        let tile_pad1 = if ext_w < w || ext_x0 > 0 { ext_w } else { 0 };
        let (ldc_k, ldc_intr0, ldc_intr1) = if let Some(lp) = self.ldc {
            (
                [lp.k[0], lp.k[1], lp.k[2], lp.k[3]],
                [lp.k[4], lp.fx, lp.fy, lp.cx],
                [lp.cy, lp.s, lp.ldc_scale, 1.0],
            )
        } else {
            ([0.0; 4], [0.0; 4], [0.0, 0.0, 1.0, 0.0])
        };

        if self.mono_mode {
            if self.tca_active || self.ldc_active {
                let rem = 6u32;
                let out_y0 = top_halo.saturating_sub(rem);
                let out_y_h = (top_halo + sh + rem).min(ext_h).saturating_sub(out_y0);
                let tca_bits = u32::from(self.tca_active) | (u32::from(self.ldc_active) << 1);
                plan.push(OpticsPlanStep {
                    kind: OpticsStageKind::MonoWarp,
                    payload: OpticsStagePayload::Standard(OpticsUniform {
                        width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                        out_y_off: out_y0, out_y_h,
                        local_contrast: 0.0, psf_strength: 0.0, luma_denoise: 0.0,
                        noise_var: self.noise_var, tca_enable: tca_bits, chroma_denoise: 0.0,
                        denoise_step: 1, denoise_flags: 16, pad0: tile_pad0, pad1: tile_pad1,
                        tca_red: [self.tca_red[0] as f32, self.tca_red[1] as f32, self.tca_red[2] as f32, 0.0],
                        tca_blue: [self.tca_blue[0] as f32, self.tca_blue[1] as f32, self.tca_blue[2] as f32, 0.0],
                        denoise_params: [self.noise_s, self.noise_o, 6.0, 0.0],
                        cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                        lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.0],
                        ldc_k, ldc_intr0, ldc_intr1,
                    }),
                    out_y_h,
                });
            }
            let md = self.mono_detail;
            let md_flags = (md.mode_id & 3u32)
                | (u32::from(md.is_sr) << 2)
                | (u32::from(self.psf_s > 1e-4) << 3);
            plan.push(OpticsPlanStep {
                kind: OpticsStageKind::MonoDetail,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: top_halo, out_y_h: sh,
                    local_contrast: self.local_contrast, psf_strength: self.psf_s,
                    luma_denoise: 0.0, noise_var: self.noise_var,
                    tca_enable: 0, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: md_flags, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: self.psf_w1d,
                    tca_blue: [md.a1, md.a2, md.lam1, md.lam2],
                    denoise_params: [self.noise_s, self.noise_o, 0.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 0.0],
                    ldc_k: [md.tau1, md.tau2, md.eta, md.beta_max],
                    ldc_intr0: [md.eta_meso, md.dn_ev_cap, md.raw_damp, md.lift_g],
                    ldc_intr1: [self.shadow_jac, self.shadow_knee_y, 0.0, 0.0],
                }),
                out_y_h: sh,
            });
            return plan;
        }

        if self.tca_active || self.ldc_active {
            let rem = dn_radius + lc_tail;
            let out_y0 = top_halo.saturating_sub(rem);
            let out_y_h = (top_halo + sh + rem).min(ext_h).saturating_sub(out_y0);
            let tca_bits = u32::from(self.tca_active) | (u32::from(self.ldc_active) << 1);
            plan.push(OpticsPlanStep {
                kind: OpticsStageKind::Tca,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: out_y0, out_y_h,
                    local_contrast: 0.0, psf_strength: 0.0, luma_denoise: 0.0,
                    noise_var: self.noise_var, tca_enable: tca_bits, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: 16, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: [self.tca_red[0] as f32, self.tca_red[1] as f32, self.tca_red[2] as f32, 0.0],
                    tca_blue: [self.tca_blue[0] as f32, self.tca_blue[1] as f32, self.tca_blue[2] as f32, 0.0],
                    denoise_params: [self.noise_s, self.noise_o, 6.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.0],
                    ldc_k, ldc_intr0, ldc_intr1,
                }),
                out_y_h,
            });
        }

        if self.need_denoise {
            let steps: &[(u32, f32, f32, f32, f32, f32)] = &[
                (1, 4.8, 9.0, 1.00, 1.00, 2.5),
                (2, 3.2, 7.0, 0.98, 0.35, 1.5),
                (4, 2.6, 6.0, 0.95, 0.00, 1.2),
            ];
            for (i, &(st, c_mult, yl_mult, cs_mul, ls_mul, yl_luma_mult)) in steps.iter().enumerate() {
                let rem: u32 = steps[i + 1..].iter().map(|s| s.0).sum::<u32>() + pyr_margin + lc_tail;
                let out_y0 = top_halo.saturating_sub(rem);
                let out_y_h = (top_halo + sh + rem).min(ext_h).saturating_sub(out_y0);
                let is_first = i == 0;
                // Keep step=4 Wiener floor intact on bright regions when macro is shadow-only localized!
                let is_last_denoise = i + 1 == steps.len() && (!self.use_macro_pyr || self.macro_shadow_only);
                let flags = 4u32
                    | u32::from(is_first)
                    | (u32::from(is_last_denoise) << 1)
                    | (u32::from(is_first && self.fcs_loca_active) << 6);
                let eff_ls = if self.ultra_quality && st >= 2 { 0.0 } else { self.luma_s * ls_mul };
                let step_kind = if is_first {
                    OpticsStageKind::DenoiseStep1
                } else {
                    OpticsStageKind::DenoiseAtrous
                };
                let step_sh_k = if is_first {
                    [self.shadow_jac, self.shadow_knee_y, self.user_denoise_scale, 0.0]
                } else if st == 2 && self.is_native_single && !self.ultra_quality {
                    // strictly native SINGLE Color step=2 shadow-only luma!
                    [self.shadow_jac, self.shadow_knee_y, self.user_denoise_scale, 0.0]
                } else {
                    [0.0; 4]
                };
                plan.push(OpticsPlanStep {
                    kind: step_kind,
                    payload: OpticsStagePayload::Standard(OpticsUniform {
                        width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                        out_y_off: out_y0, out_y_h,
                        local_contrast: 0.0, psf_strength: 0.0,
                        luma_denoise: eff_ls, noise_var: self.noise_var,
                        tca_enable: 0, chroma_denoise: self.chroma_s * cs_mul,
                        denoise_step: st, denoise_flags: flags, pad0: tile_pad0, pad1: tile_pad1,
                        tca_red: [1.0, 0.0, 0.0, self.chroma_var_boost],
                        tca_blue: [1.0, 0.0, 0.0, c_mult],
                        denoise_params: [
                            self.noise_s, self.noise_o, yl_mult,
                            if is_last_denoise { self.wiener_floor } else { 0.0 },
                        ],
                        cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                        lsc_extra: [self.lsc_corner, wr_g, wb_g, yl_luma_mult],
                        ldc_k: step_sh_k, ldc_intr0: [0.0; 4], ldc_intr1: [0.0; 4],
                    }),
                    out_y_h,
                });
            }

            if self.use_macro_pyr {
                let ds = self.macro_pyr_ds;
                let coarse_w = ext_w.div_ceil(ds);
                let coarse_h = ext_h.div_ceil(ds);
                let jbu_y0 = top_halo.saturating_sub(lc_tail);
                let jbu_y_h = (top_halo + sh + lc_tail).min(ext_h).saturating_sub(jbu_y0);
                let noise_params = [self.noise_s, self.noise_o, self.chroma_noise_s, self.chroma_noise_o];
                let cam_lum_lsc = [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center];
                let eff_macro_cs = self.macro_chroma_s;
                let cs_pyr_base = (eff_macro_cs * 1.04).clamp(0.0, 1.0);
                let macro_knee = if self.macro_shadow_only { self.shadow_knee_y } else { 0.0 };
                let macro_wf = if self.macro_shadow_only { 0.0 } else { self.wiener_floor };
                let (pyr_wb, pyr_decay_raw) = cam_color::resolve_macro_pyr_wb_and_decay_scale(
                    self.wb,
                    self.ccm_u_asym,
                    self.ccm_v_asym,
                );
                let pyr_decay_scale = pyr_decay_raw.clamp(0.5, 2.0);
                let pyr_wr_g = pyr_wb[0].max(0.5);
                let pyr_wb_g = pyr_wb[2].max(0.5);
                let mk_pyr = |step: u32, cs: f32, c_mult: f32, wiener: f32, decay: f32, knee: f32| ChromaPyrUniform {
                    width: w, height: h, ext_x0, ext_w, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: jbu_y0, out_y_h: jbu_y_h, coarse_w, coarse_h, ds, step,
                    chroma_strength: cs, c_mult, wiener_floor: wiener, shadow_knee_y: knee,
                    noise_params, cam_lum_lsc,
                    lsc_wb_decay: [self.lsc_corner, pyr_wr_g, pyr_wb_g, decay],
                };
                let unis = [
                    mk_pyr(1, eff_macro_cs, 1.0, 0.0, 1.0, 0.0),
                    mk_pyr(1, (cs_pyr_base * 0.98).clamp(0.0, 1.0), 5.2, 0.0, macro_pyr_octave_decay(1, ds) * pyr_decay_scale, 0.0),
                    mk_pyr(2, (cs_pyr_base * 0.95).clamp(0.0, 1.0), 4.4, 0.0, macro_pyr_octave_decay(2, ds) * pyr_decay_scale, 0.0),
                    mk_pyr(4, (cs_pyr_base * 0.92).clamp(0.0, 1.0), 3.8, 0.0, macro_pyr_octave_decay(4, ds) * pyr_decay_scale, 0.0),
                    mk_pyr(1, eff_macro_cs, 6.0, macro_wf, 1.0, macro_knee),
                ];
                plan.push(OpticsPlanStep {
                    kind: OpticsStageKind::ChromaMacroPyr,
                    payload: OpticsStagePayload::MacroPyr { unis, coarse_w, coarse_h },
                    out_y_h: jbu_y_h,
                });
            }
        } else if self.fcs_loca_active || self.shadow_luma_active {
            // Lightweight step=1 FCS + 5x5 LoCA and/or shadow-localized luma pass for low-ISO daylight captures!
            let out_y0 = top_halo.saturating_sub(lc_tail);
            let out_y_h = (top_halo + sh + lc_tail).min(ext_h).saturating_sub(out_y0);
            let step1_flags = 4u32 | (u32::from(self.fcs_loca_active) << 6);
            let step1_sh_k = if self.shadow_luma_active {
                [self.shadow_jac, self.shadow_knee_y, self.user_denoise_scale, 0.0]
            } else {
                [1.0, 0.06, 0.0, 0.0]
            };
            plan.push(OpticsPlanStep {
                kind: OpticsStageKind::DenoiseStep1,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: out_y0, out_y_h,
                    local_contrast: 0.0, psf_strength: 0.0,
                    luma_denoise: 0.0, noise_var: self.noise_var,
                    tca_enable: 0, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: step1_flags, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: [1.0, 0.0, 0.0, 1.0],
                    tca_blue: [1.0, 0.0, 0.0, 4.8],
                    denoise_params: [self.noise_s, self.noise_o, 9.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.5],
                    ldc_k: step1_sh_k, ldc_intr0: [0.0; 4], ldc_intr1: [0.0; 4],
                }),
                out_y_h,
            });
        }

        let lc_sh_k = [self.shadow_jac, self.shadow_knee_y, 0.0, 0.0];
        if self.ultra_two_pass_psf {
            let out_y0 = top_halo.saturating_sub(6);
            let out_y_h = (top_halo + sh + 6).min(ext_h).saturating_sub(out_y0);
            let pass1_kind = if self.local_contrast.abs() > 1e-4 {
                OpticsStageKind::LcPsf
            } else {
                OpticsStageKind::PsfOnly
            };
            plan.push(OpticsPlanStep {
                kind: pass1_kind,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: out_y0, out_y_h,
                    local_contrast: self.local_contrast, psf_strength: self.psf_s * 0.60,
                    luma_denoise: 0.0, noise_var: self.noise_var,
                    tca_enable: 0, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: 8, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: self.psf_w1d,
                    tca_blue: [1.0, 0.0, 0.0, 1.0],
                    denoise_params: [self.noise_s, self.noise_o, 6.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.0],
                    ldc_k: lc_sh_k, ldc_intr0: [0.0; 4], ldc_intr1: [0.0; 4],
                }),
                out_y_h,
            });
            plan.push(OpticsPlanStep {
                kind: OpticsStageKind::PsfOnly,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: top_halo, out_y_h: sh,
                    local_contrast: 0.0, psf_strength: self.psf_s * 0.55,
                    luma_denoise: 0.0, noise_var: self.noise_var,
                    tca_enable: 0, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: 8, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: self.psf_w1d,
                    tca_blue: [1.0, 0.0, 0.0, 1.0],
                    denoise_params: [self.noise_s, self.noise_o, 6.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.0],
                    ldc_k: lc_sh_k, ldc_intr0: [0.0; 4], ldc_intr1: [0.0; 4],
                }),
                out_y_h: sh,
            });
        } else if self.need_lc_psf {
            let single_kind = if self.local_contrast.abs() > 1e-4 {
                OpticsStageKind::LcPsf
            } else {
                OpticsStageKind::PsfOnly
            };
            plan.push(OpticsPlanStep {
                kind: single_kind,
                payload: OpticsStagePayload::Standard(OpticsUniform {
                    width: w, height: h, stripe_y: ext_y0, stripe_h: ext_h,
                    out_y_off: top_halo, out_y_h: sh,
                    local_contrast: self.local_contrast, psf_strength: self.psf_s,
                    luma_denoise: 0.0, noise_var: self.noise_var,
                    tca_enable: 0, chroma_denoise: 0.0,
                    denoise_step: 1, denoise_flags: 8, pad0: tile_pad0, pad1: tile_pad1,
                    tca_red: self.psf_w1d,
                    tca_blue: [1.0, 0.0, 0.0, 1.0],
                    denoise_params: [self.noise_s, self.noise_o, 6.0, 0.0],
                    cam_lum_lsc: [cam_lum[0], cam_lum[1], cam_lum[2], self.lsc_center],
                    lsc_extra: [self.lsc_corner, wr_g, wb_g, 2.0],
                    ldc_k: lc_sh_k, ldc_intr0: [0.0; 4], ldc_intr1: [0.0; 4],
                }),
                out_y_h: sh,
            });
        }

        plan
    }
}

pub(crate) fn zoom_y_range(h: u32, zoom: f32) -> Option<(u32, u32)> {
    if !zoom.is_finite() || zoom <= 1.01 {
        return None;
    }
    let z = zoom.clamp(1.0, 8.0);
    let ch = (((h as f32 / z).round() as u32) & !3).clamp(64.min(h), h);
    let y0 = ((h - ch) / 2) & !3;
    let ys = y0.saturating_sub(16) & !15;
    let ye = (y0 + ch + 16).min(h);
    if ys > 0 || ye < h { Some((ys, ye)) } else { None }
}

pub(crate) fn compute_tca_halo(dim: u32, red: [f64; 3], blue: [f64; 3]) -> u32 {
    let c = (dim.saturating_sub(1)) as f64 * 0.5;
    let mut max_shift = 0.0f64;
    for &r2 in &[0.25f64, 0.5, 0.75, 1.0] {
        let r4 = r2 * r2;
        let sr = red[0] + red[1] * r2 + red[2] * r4;
        let sb = blue[0] + blue[1] * r2 + blue[2] * r4;
        let d = c * r2.sqrt();
        max_shift = max_shift.max((d * (sr - 1.0)).abs()).max((d * (sb - 1.0)).abs());
    }
    ((max_shift.ceil() as u32) + 2).clamp(2, 24)
}

/// Translation-invariant parallel full-image IEEE-754 log2-histogram p999 peak sampler:
/// Scans **100% of image sites** (`vals_src[..w*h]`, including odd trailing rows, zero row-skipping!)
/// using a **fixed-population** monotone 512-bin exponent+mantissa index (`32` bins/octave across
/// `[-6, +10)` EV, `<= 0.031 EV` step, zero `log2()` transcendental calls -> `< 0.6 ms` on 12.5 MP).
/// Every finite site (including `v <= 0.0`, binned into bin `0`) stays in the denominator so raising
/// dark/zero background pixels can NEVER shrink the reported p999 peak!
pub fn robust_p999_peak_2d(vals_src: &[f32], width: u32, height: u32) -> f32 {
    use rayon::prelude::*;
    let w = width as usize;
    let h = height as usize;
    let n = w.saturating_mul(h);
    if n == 0 || vals_src.len() < n {
        return robust_p999_peak(vals_src);
    }
    const BINS: usize = 512;
    const BASE_KEY: u32 = 121u32 * 32u32; // 2^-6.0 == 0.015625 (exp=121, mant=0)
    let (hist, total) = vals_src[..n]
        .par_chunks(65536)
        .fold(
            || ([0u64; BINS], 0u64),
            |(mut h_acc, mut cnt), chunk| {
                for &v in chunk {
                    if v.is_finite() {
                        let idx = if v > 0.0 {
                            let key = v.to_bits() >> 18;
                            (key.saturating_sub(BASE_KEY) as usize).min(BINS - 1)
                        } else {
                            0
                        };
                        h_acc[idx] += 1;
                        cnt += 1;
                    }
                }
                (h_acc, cnt)
            },
        )
        .reduce(
            || ([0u64; BINS], 0u64),
            |(mut a, ca), (b, cb)| {
                for i in 0..BINS {
                    a[i] += b[i];
                }
                (a, ca + cb)
            },
        );
    if total == 0 {
        return 0.0;
    }
    let target = (total.saturating_sub(1) * 999) / 1000;
    let mut cum = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        cum += c;
        if cum > target {
            let bits = (BASE_KEY + i as u32) << 18;
            return f32::from_bits(bits);
        }
    }
    f32::from_bits((BASE_KEY + (BINS - 1) as u32) << 18)
}

/// Monotone rendering-domain UltraHDR headroom resolver:
/// Scales unfloored sensor-domain `base_peak` into rendering domain via shared
/// `ev_scale = 2^(recipe.exposure_ev + rad.wysiwyg_baseline_ev())`, then computes a strictly
/// continuous, monotonically non-decreasing headroom in `[1.5, min(3.5, recipe.hdr_boost_stops)]`
/// with **zero discontinuity** across `short_frames_contributed = 0 -> 1` and shared across
/// HDR+, SR2x, packed partial bursts, and JNI 1x fallbacks!
pub fn resolve_hdr_boost_stops(
    recipe: &DevelopRecipe,
    base_peak: f32,
    _short_frames_contributed: usize,
    ev_scale: f32,
) -> f32 {
    if !recipe.enable_ultrahdr || !recipe.hdr_boost_stops.is_finite() || recipe.hdr_boost_stops <= 0.0 {
        return recipe.hdr_boost_stops;
    }
    let norm_peak = (base_peak.max(0.0) * ev_scale.clamp(0.125, 8.0)).max(1.0);
    norm_peak.log2().clamp(1.5, 3.5).min(recipe.hdr_boost_stops)
}

pub(crate) fn robust_p999_peak(vals_src: &[f32]) -> f32 {
    let n = vals_src.len();
    let stride = ((n / 4096).max(1)) | 1; // Odd coprime stride avoids power-of-two column aliasing
    let mut vals: Vec<f32> = Vec::with_capacity(n / stride + 1);
    let mut idx = 0usize;
    while idx < n {
        let v = vals_src[idx];
        if v.is_finite() {
            vals.push(v.max(0.0));
        }
        idx += stride;
    }
    if vals.is_empty() {
        1.0
    } else {
        let q = ((vals.len() - 1) * 999) / 1000;
        vals.select_nth_unstable_by(q, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        vals[q].max(1.0)
    }
}

pub(crate) struct StripeDims2D {
    pub(crate) base_halo: u32,
    pub(crate) halo: u32,
    pub(crate) stripe_core_max_h: u32,
    pub(crate) stripe_ext_max_h: u32,
    pub(crate) max_ext_w: u32,
    pub(crate) max_tile_px: usize,
    pub(crate) pyr_max_px: usize,
    pub(crate) total_ext_px: f64,
}

/// Computes the exact tight source bounding box `(ext_x0, ext_x1, ext_y0, ext_y1)` required so
/// every destination pixel in `[core_x0 - base_halo .. core_x0 + core_w + base_halo) x
/// [core_y0 - base_halo .. core_y0 + core_h + base_halo)` has 100% bit-exact bilinear Brown-Conrady
/// LDC + radial TCA source coverage with zero clamping artifacts (`ext_x0` & `ext_y0` 16-aligned).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tight_warp_bounds(
    w: u32,
    h: u32,
    core_x0: u32,
    core_w: u32,
    core_y0: u32,
    core_h: u32,
    base_halo: u32,
    tca_active: bool,
    ldc: Option<&LdcParams>,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
) -> (u32, u32, u32, u32) {
    let full_x = core_x0 == 0 && core_w >= w;
    let dx0 = if full_x { 0 } else { core_x0.saturating_sub(base_halo) };
    let dx1 = if full_x { w } else { (core_x0 + core_w + base_halo).min(w) };
    let dy0 = core_y0.saturating_sub(base_halo);
    let dy1 = (core_y0 + core_h + base_halo).min(h);
    if ldc.is_none() && !tca_active {
        let ex0 = if full_x { 0 } else { dx0 & !15 };
        let ey0 = dy0 & !15;
        return (ex0, dx1.max(ex0 + 1).min(w), ey0, dy1.max(ey0 + 1).min(h));
    }

    let dx_max_f = dx1.saturating_sub(1) as f32;
    let dy_max_f = dy1.saturating_sub(1) as f32;
    let mut sx_min = dx0 as f32;
    let mut sx_max = dx_max_f;
    let mut sy_min = dy0 as f32;
    let mut sy_max = dy_max_f;

    let cx_f = (w.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (h.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let tr = [tca_red[0] as f32, tca_red[1] as f32, tca_red[2] as f32];
    let tb = [tca_blue[0] as f32, tca_blue[1] as f32, tca_blue[2] as f32];
    let mut eval_pt = |xg: f32, yg: f32| {
        let mut gx_src = xg;
        let mut gy_src = yg;
        if let Some(lp) = ldc {
            let xs = lp.cx + (gx_src - lp.cx) * lp.ldc_scale;
            let ys = lp.cy + (gy_src - lp.cy) * lp.ldc_scale;
            let yi = (ys - lp.cy) / lp.fy;
            let xi = (xs - lp.cx - lp.s * yi) / lp.fx;
            let r2 = xi * xi + yi * yi;
            let rad = 1.0 + r2 * (lp.k[0] + r2 * (lp.k[1] + r2 * lp.k[2]));
            let xc = xi * rad + lp.k[3] * (2.0 * xi * yi) + lp.k[4] * (r2 + 2.0 * xi * xi);
            let yc = yi * rad + lp.k[4] * (2.0 * xi * yi) + lp.k[3] * (r2 + 2.0 * yi * yi);
            gx_src = lp.fx * xc + lp.s * yc + lp.cx;
            gy_src = lp.fy * yc + lp.cy;
            sx_min = sx_min.min(gx_src);
            sx_max = sx_max.max(gx_src);
            sy_min = sy_min.min(gy_src);
            sy_max = sy_max.max(gy_src);
        }
        if tca_active {
            let dxf = gx_src - cx_f;
            let dyf = gy_src - cy_f;
            let r2 = ((dxf * dxf + dyf * dyf) * inv_r2_max).clamp(0.0, 1.0);
            let r4 = r2 * r2;
            let sr = tr[0] + tr[1] * r2 + tr[2] * r4;
            let sb = tb[0] + tb[1] * r2 + tb[2] * r4;
            let rx = cx_f + dxf * sr;
            let ry = cy_f + dyf * sr;
            let bx = cx_f + dxf * sb;
            let by = cy_f + dyf * sb;
            sx_min = sx_min.min(rx).min(bx);
            sx_max = sx_max.max(rx).max(bx);
            sy_min = sy_min.min(ry).min(by);
            sy_max = sy_max.max(ry).max(by);
        }
    };

    // Sample all 4 perimeter edges (step 16 px) + optical-axis cross-lines so radial/tangential extrema are enclosed.
    let mut x = dx0;
    loop {
        eval_pt(x as f32, dy0 as f32);
        eval_pt(x as f32, dy_max_f);
        if x + 1 >= dx1 { break; }
        x = (x + 16).min(dx1 - 1);
    }
    let mut y = dy0;
    loop {
        eval_pt(dx0 as f32, y as f32);
        eval_pt(dx_max_f, y as f32);
        if y + 1 >= dy1 { break; }
        y = (y + 16).min(dy1 - 1);
    }
    let opt_cx = ldc.map_or(cx_f, |lp| lp.cx).clamp(dx0 as f32, dx_max_f);
    let opt_cy = ldc.map_or(cy_f, |lp| lp.cy).clamp(dy0 as f32, dy_max_f);
    let mut x2 = dx0;
    loop {
        eval_pt(x2 as f32, opt_cy);
        if x2 + 1 >= dx1 { break; }
        x2 = (x2 + 32).min(dx1 - 1);
    }
    let mut y2 = dy0;
    loop {
        eval_pt(opt_cx, y2 as f32);
        if y2 + 1 >= dy1 { break; }
        y2 = (y2 + 32).min(dy1 - 1);
    }
    // Coarse 5x5 interior sample grid encloses non-monotonic mustache distortion (k0 < 0, k1 > 0).
    let span_x = (dx_max_f - dx0 as f32).max(0.0);
    let span_y = (dy_max_f - dy0 as f32).max(0.0);
    for iy in 1..4u32 {
        let py = dy0 as f32 + span_y * (iy as f32 * 0.25);
        for ix in 1..4u32 {
            let px = dx0 as f32 + span_x * (ix as f32 * 0.25);
            eval_pt(px, py);
        }
    }

    // +3 px bilinear/curvature guard on each side; align starts down to 16-px WG boundaries and
    // ends up to 4-px coarse macro-pyramid boundaries so 2D HPM tiling + LDC + chroma_macro_pyr is 0-LSB exact.
    let ex0 = if full_x {
        0
    } else {
        ((sx_min - 3.0).floor().max(0.0) as u32).min(dx0) & !15
    };
    let ex1 = if full_x {
        w
    } else {
        (((sx_max + 4.0).ceil().max(dx1 as f32) as u32 + 3) & !3).min(w)
    };
    let ey0 = ((sy_min - 3.0).floor().max(0.0) as u32).min(dy0) & !15;
    let ey1 = (((sy_max + 4.0).ceil().max(dy1 as f32) as u32 + 3) & !3).min(h);
    (ex0, ex1.max(ex0 + 1).min(w), ey0, ey1.max(ey0 + 1).min(h))
}

#[allow(clippy::too_many_arguments)]
fn measure_tight_grid(
    w: u32,
    h: u32,
    tile_core_w: u32,
    n_tx: usize,
    core_h: u32,
    base_halo: u32,
    macro_pyr_ds: u32,
    tca_active: bool,
    ldc: Option<&LdcParams>,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
) -> (u32, u32, usize, usize, f64) {
    let mut max_ext_w = 0u32;
    let mut max_ext_h = 0u32;
    let mut max_tile_px = 0usize;
    let mut max_pyr_px = 0usize;
    let mut total_ext_px = 0.0f64;

    // 1. Scan EVERY 16-row aligned stripe start `sy` across the full frame (including final tail)
    // so arbitrary digital-zoom `y_start` alignments NEVER exceed allocated `max_tile_px`/`max_pyr_px`!
    let max_sy = h.saturating_sub(core_h);
    let mut probe_sy = 0u32;
    loop {
        let sh = (h - probe_sy).min(core_h);
        let (_, _, ey0, ey1) = compute_tight_warp_bounds(
            w, h, 0, w, probe_sy, sh, base_halo, tca_active, ldc, tca_red, tca_blue,
        );
        let eh = ey1 - ey0;
        max_ext_h = max_ext_h.max(eh);
        if n_tx <= 1 {
            max_ext_w = w;
            max_tile_px = max_tile_px.max((w as usize) * (eh as usize));
            max_pyr_px = max_pyr_px.max(
                (w.div_ceil(macro_pyr_ds) as usize) * (eh.div_ceil(macro_pyr_ds) as usize),
            );
        } else {
            for ti in 0..n_tx {
                let cx0 = (ti as u32) * tile_core_w;
                if cx0 >= w { break; }
                let cw = (w - cx0).min(tile_core_w);
                let (ex0, ex1, _, _) = compute_tight_warp_bounds(
                    w, h, cx0, cw, probe_sy, sh, base_halo, tca_active, ldc, tca_red, tca_blue,
                );
                let ew = ex1 - ex0;
                max_ext_w = max_ext_w.max(ew);
                max_tile_px = max_tile_px.max((ew as usize) * (eh as usize));
                max_pyr_px = max_pyr_px.max(
                    (ew.div_ceil(macro_pyr_ds) as usize) * (eh.div_ceil(macro_pyr_ds) as usize),
                );
            }
        }
        if probe_sy >= max_sy { break; }
        probe_sy = (probe_sy + 16).min(max_sy);
    }

    // 2. Measure total extended pixel work across the canonical uncropped stripe partition.
    let mut sy = 0u32;
    while sy < h {
        let sh = (h - sy).min(core_h);
        let (_, _, ey0, ey1) = compute_tight_warp_bounds(
            w, h, 0, w, sy, sh, base_halo, tca_active, ldc, tca_red, tca_blue,
        );
        let eh = ey1 - ey0;
        if n_tx <= 1 {
            total_ext_px += (w as f64) * (eh as f64);
        } else {
            for ti in 0..n_tx {
                let cx0 = (ti as u32) * tile_core_w;
                if cx0 >= w { break; }
                let cw = (w - cx0).min(tile_core_w);
                let (ex0, ex1, _, _) = compute_tight_warp_bounds(
                    w, h, cx0, cw, sy, sh, base_halo, tca_active, ldc, tca_red, tca_blue,
                );
                total_ext_px += ((ex1 - ex0) as f64) * (eh as f64);
            }
        }
        sy += sh;
    }
    (max_ext_w, max_ext_h, max_tile_px, max_pyr_px, total_ext_px)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_stripe_dims_2d_exact(
    w: u32,
    h: u32,
    tile_core_w: u32,
    n_tx: usize,
    need_denoise: bool,
    shadow_luma_active: bool,
    fcs_loca_active: bool,
    use_macro_pyr: bool,
    macro_pyr_ds: u32,
    need_lc_psf: bool,
    ultra_two_pass_psf: bool,
    tca_active: bool,
    ldc: Option<&LdcParams>,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
    sr2x_mode: bool,
) -> StripeDims2D {
    let dn_radius: u32 = if need_denoise {
        let base_dn = if fcs_loca_active { 8 } else { 7 };
        if use_macro_pyr { 9 * macro_pyr_ds - 1 + base_dn } else { base_dn }
    } else if fcs_loca_active {
        2
    } else if shadow_luma_active {
        1
    } else {
        0
    };
    let lc_tail: u32 = if ultra_two_pass_psf {
        12
    } else if need_lc_psf {
        6
    } else {
        0
    };
    let base_halo = dn_radius + lc_tail;
    let warp_halo: u32 = if let Some(lp) = ldc {
        if n_tx > 1 {
            lp.max_shift_y.max(lp.max_shift_x)
        } else {
            lp.max_shift_y
        }
    } else if tca_active {
        compute_tca_halo(w.max(h), tca_red, tca_blue)
    } else {
        0
    };
    let halo: u32 = if warp_halo > 0 {
        (base_halo + warp_halo + 1) & !1
    } else if base_halo > 0 {
        (base_halo + 1) & !1
    } else {
        0
    };

    // When LDC or TCA is active, solve `stripe_core_max_h` directly against exact tight per-tile
    // Brown-Conrady/TCA source bounding boxes so center tiles/stripes pay 0 corner distortion halo!
    if ldc.is_some() || tca_active {
        let hpm_bpp: usize = if use_macro_pyr {
            if macro_pyr_ds >= 4 { 18 } else { 20 }
        } else {
            16
        };
        let (hpm_budget, max_core_cap, min_core) = if n_tx > 1 && sr2x_mode {
            let max_sdr = ((17usize * 1024 * 1024) / (w as usize * 4).max(1)).min(512) as u32;
            (17_408 * 1024usize, (max_sdr & !15).max(32).min(h), 32u32)
        } else if sr2x_mode {
            (16usize * 1024 * 1024, 512u32.min(h), if w > 10922 { 64 } else { 48 })
        } else if (w as u64).saturating_mul(h as u64) >= 2_000_000 {
            let b = if use_macro_pyr {
                if n_tx <= 1 {
                    HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES
                } else {
                    14_336 * 1024usize
                }
            } else if ldc.is_some() {
                18 * 1024 * 1024usize
            } else {
                17_408 * 1024usize
            };
            (b, 512u32.min(h), if w > 10922 { 32 } else { 48 })
        } else {
            (12usize * 1024 * 1024, h, 32u32.min(h))
        };

        // v2.3.0 A2: Build the complete unbounded 16-row candidate grid matching
        // the original linear descent (never truncating `min_core` even when `max_core_cap = h > 656`)
        // and binary-search (~5 calls instead of ~30) while ALWAYS sizing `StripeDims2D` directly
        // from `measure_tight_grid` at the accepted `cand_h`.
        let est_cands = ((max_core_cap.saturating_sub(min_core)) / 16 + 2) as usize;
        let mut cands_desc = Vec::with_capacity(est_cands);
        let mut cur_h = max_core_cap;
        loop {
            cands_desc.push(cur_h);
            if cur_h <= min_core {
                break;
            }
            let next_h = if cur_h > min_core + 16 { (cur_h - 16) & !15 } else { min_core };
            let next_c = next_h.max(min_core);
            if next_c >= cur_h {
                break;
            }
            cur_h = next_c;
        }
        // Reverse into ascending order `[min_core, ..., max_core_cap]`.
        cands_desc.reverse();
        let cands = &cands_desc;
        debug_assert_eq!(cands.first().copied(), Some(min_core.min(max_core_cap)));

        let eval_cand = |ch: u32| -> (bool, StripeDims2D) {
            let (mw, mh, mpx, mpyr, tot) = measure_tight_grid(
                w, h, tile_core_w, n_tx, ch, base_halo, macro_pyr_ds,
                tca_active, ldc, tca_red, tca_blue,
            );
            let fits = mpx.saturating_mul(hpm_bpp) <= hpm_budget;
            let dims = StripeDims2D {
                base_halo,
                halo,
                stripe_core_max_h: ch,
                stripe_ext_max_h: mh,
                max_ext_w: mw,
                max_tile_px: mpx,
                pyr_max_px: mpyr,
                total_ext_px: tot,
            };
            (fits, dims)
        };

        // Fast path: check `max_core_cap` first (1 call when the full cap fits).
        let top_idx = cands.len().saturating_sub(1);
        let (top_fits, top_dims) = eval_cand(cands[top_idx]);
        if top_fits || top_idx == 0 {
            return top_dims;
        }

        // Binary search `[0 .. top_idx)` for the largest fitting candidate; fall back to `cands[0]` (`min_core`).
        let mut lo = 0usize;
        let mut hi = top_idx; // exclusive upper bound known NOT to fit
        let mut best: Option<StripeDims2D> = None;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (fits, dims) = eval_cand(cands[mid]);
            if fits {
                best = Some(dims);
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if let Some(d) = best {
            return d;
        }
        return eval_cand(cands[0]).1;
    }

    // Audit #1 P0-1: Account for BOTH top 16-row alignment (`& !15`) AND bottom 4-row alignment
    // (`(y1 + 3) & !3`) in `stripe_y_bounds` / `tile_x_bounds` so `!ldc && !tca` stripes with
    // `halo % 4 == 2` (`halo = 14` or `30`) NEVER overflow `inter_a` / `inter_b` / `pyr_*`!
    let align_pad: u32 = ((16 - (halo & 15)) & 15) + ((4 - (halo & 3)) & 3);
    let max_ext_w = if n_tx > 1 {
        (tile_core_w + 2 * halo + align_pad).min(w)
    } else {
        w
    };
    if n_tx > 1 && sr2x_mode {
        let hpm_bpp = if use_macro_pyr { 18usize } else { 16usize };
        let hpm_budget = 17_408 * 1024usize;
        let max_ext_h_hpm = hpm_budget / (max_ext_w as usize * hpm_bpp).max(1);
        let max_core_h_sdr = ((17usize * 1024 * 1024) / (w as usize * 4).max(1)).min(512);
        let avail_core_h = max_ext_h_hpm
            .saturating_sub(2 * halo as usize + align_pad as usize)
            .min(max_core_h_sdr);
        let stripe_core_max_h = ((avail_core_h / 16) * 16).max(32).min(h as usize) as u32;
        let ext_max_h = (stripe_core_max_h + 2 * halo + align_pad).min(h);
        let n_stripes = h.div_ceil(stripe_core_max_h.max(1)) as f64;
        return StripeDims2D {
            base_halo,
            halo,
            stripe_core_max_h,
            stripe_ext_max_h: ext_max_h,
            max_ext_w,
            max_tile_px: (max_ext_w as usize) * (ext_max_h as usize),
            pyr_max_px: (max_ext_w.div_ceil(macro_pyr_ds) as usize) * (ext_max_h.div_ceil(macro_pyr_ds) as usize),
            total_ext_px: (n_tx as f64) * n_stripes * (max_ext_w as f64) * (ext_max_h as f64),
        };
    }
    let px_count = (w as u64).saturating_mul(h as u64);
    let (target_stripe_bytes, bpp, min_rows) = if sr2x_mode {
        (
            16usize * 1024 * 1024,
            if use_macro_pyr { 18usize } else { 16usize },
            if w > 10922 { 64usize } else { 48usize },
        )
    } else if px_count >= 2_000_000 {
        let budget = if use_macro_pyr {
            // 9.5 MiB at 8 B/px == 23.75 MiB at 20 B/px <= HPM_SINGLE_12MP_GUARD_BYTES (24 MiB),
            // keeping `!ldc && !tca` backlit SINGLE at ~14-15 stripes instead of collapsing to 24!
            9_728 * 1024usize
        } else {
            8_704 * 1024usize
        };
        (budget, 8usize, if w > 10922 { 32usize } else { 48usize })
    } else {
        (6usize * 1024 * 1024, 8usize, if w > 10922 { 32usize } else { 48usize })
    };
    let max_rows = (target_stripe_bytes / (max_ext_w as usize * bpp).max(1)).max(min_rows);
    let stripe_buf_max_h = ((max_rows / 16) * 16).max(min_rows).min(h as usize) as u32;
    let stripe_core_max_h = if stripe_buf_max_h >= h {
        h
    } else if halo > 0 && stripe_buf_max_h > 2 * halo + align_pad {
        (((stripe_buf_max_h - 2 * halo - align_pad) / 16) * 16).max(16)
    } else if halo > 0 && h > 2 * halo {
        16
    } else {
        stripe_buf_max_h
    };
    let ext_max_h = (stripe_core_max_h + 2 * halo + align_pad).min(h);
    let n_stripes = h.div_ceil(stripe_core_max_h.max(1)) as f64;
    StripeDims2D {
        base_halo,
        halo,
        stripe_core_max_h,
        stripe_ext_max_h: ext_max_h,
        max_ext_w,
        max_tile_px: (max_ext_w as usize) * (ext_max_h as usize),
        pyr_max_px: (max_ext_w.div_ceil(macro_pyr_ds) as usize) * (ext_max_h.div_ceil(macro_pyr_ds) as usize),
        total_ext_px: (n_tx as f64) * n_stripes * (max_ext_w as f64) * (ext_max_h as f64),
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn compute_stripe_dims_2d(
    w: u32,
    h: u32,
    tile_core_w: u32,
    n_tx: usize,
    need_denoise: bool,
    fcs_loca_active: bool,
    use_macro_pyr: bool,
    macro_pyr_ds: u32,
    need_lc_psf: bool,
    ultra_two_pass_psf: bool,
    tca_active: bool,
    ldc: Option<&LdcParams>,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
    sr2x_mode: bool,
) -> (u32, u32, u32, u32) {
    let d = compute_stripe_dims_2d_exact(
        w, h, tile_core_w, n_tx, need_denoise, false, fcs_loca_active, use_macro_pyr,
        macro_pyr_ds, need_lc_psf, ultra_two_pass_psf, tca_active, ldc, tca_red, tca_blue, sr2x_mode,
    );
    (d.halo, d.stripe_core_max_h, d.stripe_ext_max_h, d.max_ext_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v160_ultrawide_06x_ldc_stays_active_in_12mp_and_50mp_2d_hpm() {
        let mut rad = cam_fixtures::default_radiometry(
            4096, 3072, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
        );
        rad.iso = 800;
        rad.noise_profile = [[8.0e-4, 4.0e-5]; 4];
        // Realistic 18mm-eq 0.6x ultrawide barrel distortion (k1 = -0.09, k2 = 0.02)
        rad.lens_intrinsic = Some([2850.0, 2850.0, 2048.0, 1536.0, 0.0]);
        rad.lens_distortion = Some([-0.09, 0.02, 0.0, 0.0, 0.0]);
        let mut recipe = DevelopRecipe::default();
        recipe.enable_tca_correction = true;
        recipe.enable_chroma_denoise = true;
        recipe.enable_psf_deconv = true;
        recipe.local_contrast = 0.20;

        let cfg12 = OpticsConfig::build(4096, 3072, &rad, &recipe, 1, false, 0.0, 1.15);
        assert!(
            cfg12.ldc_active,
            "12MP 0.6x ultrawide LDC must stay active (not dropped!) under 18 MiB HPM budget"
        );
        assert!(
            cfg12.stripe_core_max_h >= 64,
            "12MP 0.6x LDC stripe_core_max_h collapsed unexpectedly: {}",
            cfg12.stripe_core_max_h
        );

        let mut rad50 = rad.clone();
        rad50.width = 8192;
        rad50.height = 6144;
        rad50.active_crop = [0, 0, 6144, 8192];
        rad50.lens_intrinsic = Some([5700.0, 5700.0, 4096.0, 3072.0, 0.0]);
        let mut recipe_u = recipe.clone();
        recipe_u.ultra_quality = true;
        let cfg50 = OpticsConfig::build(8192, 6144, &rad50, &recipe_u, 9, true, 0.0, 1.15);
        assert!(
            cfg50.ldc_active,
            "50MP ULTRA 0.6x ultrawide LDC must stay active under 2D HPM tiling (n_tx={}, core_h={})",
            cfg50.n_tx, cfg50.stripe_core_max_h
        );

        // Verify 5x high-ISO 12MP (with macro_pyr, no LDC) achieves <= 19 stripes (core_h >= 160)!
        let mut rad_5x = rad.clone();
        rad_5x.iso = 1250;
        rad_5x.noise_profile = [[1.25e-3, 5.0e-5]; 4];
        rad_5x.lens_intrinsic = None;
        rad_5x.lens_distortion = None;
        let cfg_5x = OpticsConfig::build(4096, 3072, &rad_5x, &recipe, 1, false, 0.0, 1.45);
        assert!(
            cfg_5x.use_macro_pyr && cfg_5x.stripe_core_max_h >= 160,
            "12MP 5x macro_pyr should stay <= 19 stripes (core_h >= 160), got pyr={} core_h={}",
            cfg_5x.use_macro_pyr, cfg_5x.stripe_core_max_h
        );

        // v1.9.0: 5x Color ULTRA (8160x6144 with macro_pyr) optimal 2D HPM tile solver must collapse
        // 39 stripes -> <= 12 stripes (core_h >= 512) while keeping every tile inside 17 MiB HPM!
        let mut rad_5x_u = rad_5x.clone();
        rad_5x_u.width = 8160;
        rad_5x_u.height = 6144;
        rad_5x_u.active_crop = [0, 0, 6144, 8160];
        let cfg_5x_u = OpticsConfig::build(8160, 6144, &rad_5x_u, &recipe_u, 9, true, 0.0, 1.45);
        let n_stripes_5x_u = 6144u32.div_ceil(cfg_5x_u.stripe_core_max_h);
        assert!(
            cfg_5x_u.use_macro_pyr && n_stripes_5x_u <= 12 && cfg_5x_u.n_tx <= 8,
            "5x Color ULTRA 2D HPM solver should use <= 12 stripes, got n_stripes={n_stripes_5x_u} (n_tx={}, core_h={})",
            cfg_5x_u.n_tx, cfg_5x_u.stripe_core_max_h
        );
    }

    #[test]
    fn v220_2d_peak_anti_aliasing_continuous_hdr_headroom_and_shadow_macro_plan() {
        // Gate 21B: b exact 4096x3072 off-column 256x128 bright window test!
        let (w, h) = (512u32, 384u32);
        let mut buf = vec![0.20f32; (w * h) as usize];
        for y in 12..28u32 {
            for x in 62..94u32 {
                buf[(y * w + x) as usize] = 4.25;
            }
        }
        let pk2d = robust_p999_peak_2d(&buf, w, h);
        assert!(pk2d >= 4.0, "2D phase-stratified p999 peak missed bright window: {pk2d}");

        // Gate 21B: Continuous UltraHDR headroom across norm_peak = 1.199 / 1.200 / 1.201 (no hard jump at 1.2!).
        let mut recipe = DevelopRecipe::default();
        recipe.enable_ultrahdr = true;
        recipe.hdr_boost_stops = 3.5;
        let s_lo = resolve_hdr_boost_stops(&recipe, 1.199, 1, 1.0);
        let s_mid = resolve_hdr_boost_stops(&recipe, 1.200, 1, 1.0);
        let s_hi = resolve_hdr_boost_stops(&recipe, 1.201, 1, 1.0);
        assert!(
            (s_hi - s_lo).abs() < 0.02 && (s_mid - s_lo).abs() < 0.01,
            "HDR headroom jump near 1.2: {s_lo} / {s_mid} / {s_hi}"
        );

        // Gate 21F: Shadow-aware macro activates on backlit SINGLE Color, stays OFF on daylight & low-ISO ULTRA!
        let mut rad = cam_fixtures::default_radiometry(
            4096, 3072, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
        );
        rad.iso = 100;
        rad.noise_profile = [[5.5e-5, 1.2e-5]; 4];
        recipe.enable_chroma_denoise = true;
        recipe.denoise_strength = 1.0;
        let dark_grid = vec![0.025f32; 64 * 48];
        let cfg_backlit_single = OpticsConfig::build_with_tile_cap_mono_jac_occ(
            4096, 3072, &rad, &recipe, 1, false, 0.0, 1.35, 2048, false, 4.5, 0.09, Some(&dark_grid),
        );
        assert!(
            cfg_backlit_single.macro_requested && cfg_backlit_single.use_macro_pyr,
            "Backlit SINGLE Color should enable shadow-aware macro pyr: req={} use={} sigma={} occ={}",
            cfg_backlit_single.macro_requested,
            cfg_backlit_single.use_macro_pyr,
            cfg_backlit_single.shadow_display_sigma,
            cfg_backlit_single.shadow_occupancy
        );
        let cfg_daylight_single = OpticsConfig::build_with_tile_cap_mono_jac_occ(
            4096, 3072, &rad, &recipe, 1, false, 0.0, 1.35, 2048, false, 1.0, 0.06, None,
        );
        assert!(!cfg_daylight_single.use_macro_pyr, "Daylight SINGLE must keep macro pyr OFF");
        let mut recipe_u = recipe.clone();
        recipe_u.ultra_quality = true;
        let cfg_ultra = OpticsConfig::build_with_tile_cap_mono_jac_occ(
            8192, 6144, &rad, &recipe_u, 9, true, 0.0, 1.35, 2048, false, 4.5, 0.09, Some(&dark_grid),
        );
        assert!(!cfg_ultra.use_macro_pyr, "Low-ISO 9-frame ULTRA must NOT trigger shadow macro pyr");
    }

    #[test]
    fn v220_r2_p0_1_stripe_align_pad_and_p1_06_translated_p999_and_monotone_hdr() {
        // 1. Audit #1 P0-1: `!ldc && !tca` multi-stripe & 2D-tile bounds MUST never exceed allocated
        // `max_ext_w`, `stripe_ext_max_h`, `max_tile_px`, or `pyr_max_px` when `halo % 4 == 2` (`14` / `30`)!
        let mut rad = cam_fixtures::default_radiometry(
            4096, 3072, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
        );
        rad.iso = 1600;
        rad.noise_profile = [[5.5e-4, 1.2e-4]; 4];
        let mut recipe = DevelopRecipe::default();
        recipe.enable_tca_correction = false; // forces `!ldc && !tca` path!
        recipe.enable_chroma_denoise = true;
        recipe.denoise_strength = 1.0;
        recipe.enable_psf_deconv = true;
        recipe.local_contrast = 0.2;
        for &(w, h, sr2x, max_tw) in &[(4096u32, 3072u32, false, 2048u32), (8192, 6144, true, 2048)] {
            rad.width = w;
            rad.height = h;
            let opt = OpticsConfig::build_full(
                w, h, &rad, &recipe, if sr2x { 4 } else { 1 }, sr2x, 0.0, 1.35, max_tw, false,
                3.5, 0.08, None, !sr2x,
            );
            let mut sy = 0u32;
            while sy < h {
                let sh = opt.stripe_core_max_h.min(h - sy);
                let (ey0, ey1) = opt.stripe_y_bounds(w, h, sy, sh);
                let ext_h = ey1 - ey0;
                for tx in 0..opt.n_tx {
                    let cx0 = (tx as u32) * opt.tile_core_w;
                    let cw = opt.tile_core_w.min(w - cx0);
                    let (_ex0, ext_w, _) = opt.tile_x_bounds(w, h, cx0, cw, sy, sh);
                    assert!(
                        (ext_w as usize) * (ext_h as usize) <= opt.stripe_px,
                        "P0-1 GPU stripe overflow at {w}x{h} halo={} sy={sy} tx={tx}: {}x{} > {}",
                        opt.halo, ext_w, ext_h, opt.stripe_px
                    );
                    if opt.use_macro_pyr {
                        let pyr_px = (ext_w.div_ceil(opt.macro_pyr_ds) as usize)
                            * (ext_h.div_ceil(opt.macro_pyr_ds) as usize);
                        assert!(
                            pyr_px <= opt.pyr_max_px,
                            "P0-1 GPU macro pyr overflow at {w}x{h} halo={} sy={sy} tx={tx}: {pyr_px} > {}",
                            opt.halo, opt.pyr_max_px
                        );
                    }
                }
                sy += sh;
            }
        }

        // 2. exact counterexample: `32x1024` bright patch at 3.0 on 0.4 field (0.26% > p999 tail)
        // translated across `(4,100)`, `(48,100)`, `(17,250)` + `1024x32` horizontal strip!
        let (pw, ph) = (4096u32, 3072u32);
        let mut img = vec![0.4f32; (pw * ph) as usize];
        for &(ox, oy, rw, rh) in &[
            (4usize, 100usize, 32usize, 1024usize),
            (48, 100, 32, 1024),
            (17, 250, 32, 1024),
            (200, 19, 1024, 32),
        ] {
            for y in oy..(oy + rh) {
                let row = y * pw as usize;
                for x in ox..(ox + rw) {
                    img[row + x] = 3.0;
                }
            }
            let pk = robust_p999_peak_2d(&img, pw, ph);
            assert!(
                pk >= 2.85 && pk <= 3.15,
                "P1-06 translation-aliased p999 peak at ({ox},{oy},{rw}x{rh}): got {pk}"
            );
            for y in oy..(oy + rh) {
                let row = y * pw as usize;
                for x in ox..(ox + rw) {
                    img[row + x] = 0.4;
                }
            }
        }
        // Round 2 P1-06 exact 2-row translation counterexample (`rows 100..101 & 108..109`
        // vs `rows 102..103 & 110..111`, 13,224 bright pixels at 6.0 on 4096x3072!):
        let mut pks = [0.0f32; 2];
        for (ti, &shift) in [0usize, 2usize].iter().enumerate() {
            for &r0 in &[100usize + shift, 108usize + shift] {
                for dy in 0..2 {
                    let row = (r0 + dy) * pw as usize;
                    for x in 0..3306usize {
                        img[row + x] = 6.0;
                    }
                }
            }
            pks[ti] = robust_p999_peak_2d(&img, pw, ph);
            for &r0 in &[100usize + shift, 108usize + shift] {
                for dy in 0..2 {
                    let row = (r0 + dy) * pw as usize;
                    for x in 0..3306usize {
                        img[row + x] = 0.4;
                    }
                }
            }
        }
        assert!(
            (pks[0] - pks[1]).abs() < 1e-4 && pks[0] > 5.5,
            "P1-06 2-row translation changed p999 peak: shift0={} shift2={}",
            pks[0], pks[1]
        );

        // 3. Monotone rendering-domain `resolve_hdr_boost_stops` (zero dip AND zero 0->1 contributor cliff!):
        let mut r_hdr = DevelopRecipe::default();
        r_hdr.enable_ultrahdr = true;
        r_hdr.hdr_boost_stops = 3.5;
        let s0 = resolve_hdr_boost_stops(&r_hdr, 0.4, 0, 1.0);
        let s1 = resolve_hdr_boost_stops(&r_hdr, 0.4, 1, 1.0);
        assert!(
            (s0 - s1).abs() < 1e-6,
            "P1-06 0->1 short-contributor cliff on low-peak scene: s0={s0} s1={s1}"
        );
        let mut prev_s = 0.0f32;
        for step in 5..=160u32 {
            let norm_pk = step as f32 * 0.1;
            let s = resolve_hdr_boost_stops(&r_hdr, norm_pk, 1, 1.0);
            assert!(
                s + 1e-6 >= prev_s,
                "resolve_hdr_boost_stops non-monotonic dip at norm_pk={norm_pk}: {prev_s} -> {s}"
            );
            prev_s = s;
        }

        // 4. Round 3 P1-06 fixed-population zero-background monotonicity sweep:
        //    Upper half has 12,000 sites at 6.0 (rest 0.4), lower half moves from 0.0 -> 1/959 -> 0.2.
        //    The reported p999 peak MUST remain monotonically non-decreasing (NEVER drop 6 -> 0.4!).
        let mut z_img = vec![0.4f32; (pw * ph) as usize];
        for i in 0..12_000usize {
            z_img[i] = 6.0;
        }
        let half = (pw as usize) * (ph as usize / 2);
        let mut prev_zpk = 0.0f32;
        for &bg in &[-0.01f32, 0.0, 1.0 / 959.0, 0.05, 0.20] {
            for px in &mut z_img[half..] {
                *px = bg;
            }
            let pk = robust_p999_peak_2d(&z_img, pw, ph);
            assert!(
                pk + 1e-6 >= prev_zpk,
                "R4 P1-06 zero-background percentile drop at bg={bg}: {prev_zpk} -> {pk}"
            );
            prev_zpk = pk;
        }
    }

    #[test]
    fn v230_a1_a2_hpm_24mib_guard_and_binary_search_roi_containment() {
        // A1: 4096x3072 SINGLE with macro_pyr active (both LDC off and LDC on) must NOT collapse to 39 stripes
        // or silently drop macro_pyr against an 18 MiB guard!
        let mut rad = cam_fixtures::default_radiometry(
            4096, 3072, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
        );
        rad.iso = 800;
        rad.noise_profile = [[1.5e-4, 1.5e-5]; 4];
        rad.tca_red_poly = [1.0, 0.0003, 0.0];
        let mut rec = DevelopRecipe::default();
        rec.enable_chroma_denoise = true;
        rec.enable_tca_correction = true;
        rec.denoise_strength = 1.0;

        for &(ldc_on, k1, max_stripes, tag) in &[
            (false, 0.0f32, 16u32, "1x_tca_mp"),
            (true, -0.025f32, 16u32, "06x_sm8850_mp"),
            (true, -0.08f32, 24u32, "06x_extreme_mp"),
        ] {
            let mut r = rad.clone();
            if ldc_on {
                r.lens_intrinsic = Some([2850.0, 2850.0, 2048.0, 1536.0, 0.0]);
                r.lens_distortion = Some([k1, 0.01, 0.0, 0.0, 0.0]);
            }
            let opt = OpticsConfig::build_full(
                4096, 3072, &r, &rec, 1, false, 1.5, 1.5, 2048, false, 2.2, 0.08, None, true,
            );
            assert!(opt.use_macro_pyr, "A1({tag}): macro_pyr dropped unexpectedly (reason={})", opt.macro_drop_reason);
            assert!(opt.macro_drop_reason.is_empty(), "A1({tag}): macro_drop_reason should be empty, got {}", opt.macro_drop_reason);
            let stripes = 3072u32.div_ceil(opt.stripe_core_max_h);
            assert!(
                stripes <= max_stripes,
                "A1({tag}): 12MP mp=1 collapsed to {stripes} stripes > {max_stripes} (core_h={})",
                opt.stripe_core_max_h
            );
            let bpp = if opt.macro_pyr_ds >= 4 { 18u64 } else { 20u64 };
            assert!(
                (opt.stripe_px as u64) * bpp <= HPM_SINGLE_12MP_GUARD_BYTES,
                "A1: solver accepted stripe_px*bpp > HPM_SINGLE_12MP_GUARD_BYTES"
            );
            // A2 ROI containment: assert exact 0-slack containment against `stripe_px`.
            let ext_max_h = (opt.stripe_px / 4096usize) as u32;
            for y0 in [0u32, 16, 48, 512, 1536, 3072 - opt.stripe_core_max_h] {
                let sh = (3072 - y0).min(opt.stripe_core_max_h);
                let (ey0, ey1) = opt.stripe_y_bounds(4096, 3072, y0, sh);
                let eh = ey1 - ey0;
                assert!(
                    eh <= ext_max_h && (eh as usize) * 4096 <= opt.stripe_px,
                    "A2 ROI containment violated at y0={y0}: eh={eh}, ext_max_h={ext_max_h}, stripe_px={}",
                    opt.stripe_px
                );
            }
        }

        // Sub-2 MP tall frame (`2048x900`, `h > 656` -> >40 candidates) MUST NOT truncate `min_core`,
        // must fit inside the 12 MiB budget, and must preserve `use_macro_pyr` + `ldc_active`!
        {
            let mut r_sub = cam_fixtures::default_radiometry(
                2048, 900, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
            );
            r_sub.iso = 1600;
            r_sub.noise_profile = [[4.0e-4, 4.0e-5]; 4];
            r_sub.lens_intrinsic = Some([1400.0, 1400.0, 1024.0, 450.0, 0.0]);
            r_sub.lens_distortion = Some([-0.08, 0.01, 0.0, 0.0, 0.0]);
            let opt_sub = OpticsConfig::build_full(
                2048, 900, &r_sub, &rec, 1, false, 1.5, 1.5, 2048, false, 2.2, 0.08, None, true,
            );
            assert!(opt_sub.use_macro_pyr && opt_sub.ldc_active,
                "P1-02: sub-2MP 2048x900 must keep macro_pyr & LDC (drop={})", opt_sub.macro_drop_reason);
            let bpp = if opt_sub.macro_pyr_ds >= 4 { 18usize } else { 20usize };
            assert!(
                opt_sub.stripe_px * bpp <= 12 * 1024 * 1024,
                "P1-02: sub-2MP 2048x900 exceeded 12 MiB budget: {} B (core_h={})",
                opt_sub.stripe_px * bpp,
                opt_sub.stripe_core_max_h
            );
        }

        // Verify mp=0 and mono stripe counts remain unchanged (no unintended regression on non-macro paths).
        let mut r_clean = rad.clone();
        r_clean.iso = 50;
        r_clean.noise_profile = [[1.5e-5, 1.0e-6]; 4];
        r_clean.tca_red_poly = [1.0, 0.0, 0.0];
        let opt_no_mp = OpticsConfig::build_full(
            4096, 3072, &r_clean, &rec, 1, false, 0.0, 1.0, 2048, false, 1.0, 0.06, None, true,
        );
        assert!(!opt_no_mp.use_macro_pyr);
        assert_eq!(3072u32.div_ceil(opt_no_mp.stripe_core_max_h), 13);

        // A2: Verify binary search matches exhaustive linear first-fit AND `fits(cand_h)`
        // monotonicity across barrel, pincushion, moustache, and sub-2MP tall fields.
        for &(fw, fh, k1, k2, budget, max_cap, min_c, label) in &[
            (4096u32, 3072u32, -0.10f32, 0.02f32, HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES as usize, 512u32, 48u32, "barrel_12mp"),
            (4096u32, 3072u32, 0.08f32, -0.01f32, HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES as usize, 512u32, 48u32, "pincushion_12mp"),
            (4096u32, 3072u32, -0.12f32, 0.09f32, HPM_SINGLE_12MP_SOLVER_BUDGET_BYTES as usize, 512u32, 48u32, "moustache_12mp"),
            (2048u32, 900u32, -0.08f32, 0.01f32, 12 * 1024 * 1024, 900u32, 32u32, "sub2mp_tall"),
        ] {
            let mut r_d = cam_fixtures::default_radiometry(
                fw, fh, cam_core::CfaPattern::Gbrg, cam_core::RawFormat::Raw16Unpacked,
            );
            r_d.lens_intrinsic = Some([(fw as f32) * 0.55, (fw as f32) * 0.55, (fw as f32) * 0.5, (fh as f32) * 0.5, 0.0]);
            r_d.lens_distortion = Some([k1, k2, 0.0, 0.0, 0.0]);
            let lp = resolve_ldc_params(&r_d, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect(label);
            let d = compute_stripe_dims_2d_exact(
                fw, fh, fw, 1, true, false, true, true, 2, true, false,
                false, Some(&lp), [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], false,
            );
            let (_, mh_check, mpx_check, mpyr_check, _) = measure_tight_grid(
                fw, fh, fw, 1, d.stripe_core_max_h, d.base_halo, 2,
                false, Some(&lp), [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            );
            assert_eq!(d.stripe_ext_max_h, mh_check, "A2 {label} ext_h mismatch");
            assert_eq!(d.max_tile_px, mpx_check, "A2 {label} max_tile_px mismatch");
            assert_eq!(d.pyr_max_px, mpyr_check, "A2 {label} pyr_max_px mismatch");
            // Exhaustive linear descent oracle: verify exact first-fit parity & monotonicity!
            let mut cur = max_cap.min(fh);
            let mut linear_core = min_c.min(fh);
            let mut seen_fit = false;
            loop {
                let (_, _, mpx, _, _) = measure_tight_grid(
                    fw, fh, fw, 1, cur, d.base_halo, 2,
                    false, Some(&lp), [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                );
                let fits = mpx.saturating_mul(20) <= budget;
                if fits && !seen_fit {
                    linear_core = cur;
                    seen_fit = true;
                }
                if cur <= min_c.min(fh) {
                    break;
                }
                let next_h = if cur > min_c.min(fh) + 16 { (cur - 16) & !15 } else { min_c.min(fh) };
                let next_c = next_h.max(min_c.min(fh));
                if next_c >= cur { break; }
                cur = next_c;
            }
            assert_eq!(
                d.stripe_core_max_h, linear_core,
                "A2 {label} binary search core_h={} diverged from linear first-fit oracle={linear_core}",
                d.stripe_core_max_h
            );
        }
    }
}
