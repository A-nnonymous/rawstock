//! Opt-in Monochrome High-Acutance Pipeline ("Rawstock Mono Pro") — CPU Golden Oracle & Shared Parameters.
//!
//! Strictly `#![forbid(unsafe_code)]` (inherited from `cam-color`).
//! Architecture:
//! - Preserves complete camera linear RGB through Pass 1 / SR2x / MonoWarp / MonoDetail so
//!   `CCM + M_sync + ADRC + BilateralLtmGrid + 3D Tetrahedral LUT` remain 100% faithful to
//!   color-selective monochrome LUTs (e.g., `spectral_deep_silver_mono_p3.cube`, `Rawstock Ortho Mono`).
//! - Carries per-pixel auxiliary data in the 4th FP16 lane (`.w` on GPU, `Vec<f32>` on CPU):
//!   - 1x SINGLE / HDR+: CFA-aware regularized HF residual `delta_raw in [-0.20, +0.20]`.
//!   - 2x SR2x / ULTRA: coverage confidence `q_cov in [0.0, 1.0]`.
//!   - Clipped / opposed-recovered / invalid pixels: sentinel `MONO_AUX_INVALID = -2.0`.
//! - MonoDetail resolves all optical enhancement (2-level À-trous + single damped Airy RL +
//!   high-ISO fine shrinkage + 2% local dynamic range overshoot clamp) into a finite, clamped
//!   exposure residual `delta_ev in [-0.20, +0.20]` injected in Pass 2 AFTER ADRC/LTM and
//!   BEFORE DRT + 3D LUT.

use crate::burst_merge::{BurstFrame, TileShiftField};
use crate::highlights::SpatialHighlightRim;
use crate::optics::{build_airy_psf_7x7, build_sr2x_effective_psf_7x7, LdcParams};
use cam_core::{CfaPattern, FrameRadiometry};
use rayon::prelude::*;

/// Sentinel stored in the `.w` aux channel for clipped / opposed-recovered / invalid pixels.
/// Chosen well outside `[-0.20, +0.20]` (1x `delta_raw`) and `[0.0, 1.0]` (2x `q_cov`), and
/// exact in IEEE-754 binary16 (`-2.0_f16`). Any bilinear neighborhood containing `< -1.0`
/// propagates `MONO_AUX_INVALID` without interpolating the sentinel into valid values.
pub const MONO_AUX_INVALID: f32 = -2.0;

/// Maximum magnitude of positive sharpening exposure residual `delta_boost` injected before DRT/LUT (in EV).
pub const MONO_DELTA_EV_CLAMP: f32 = 0.26;

/// Maximum magnitude of inward Mono Pro denoise exposure shrinkage `delta_ev` (in EV).
pub const MONO_DELTA_EV_DENOISE_CLAMP: f32 = 0.50;

/// Single-source-of-truth MonoDetail calibration parameters shared by CPU golden oracle & GPU.
#[derive(Debug, Clone, Copy)]
pub struct MonoDetailParams {
    /// Mode ID: `0 = SINGLE`, `1 = HDR+`, `2 = SR2x`, `3 = ULTRA`.
    pub mode_id: u32,
    /// True for 2x SR2x/ULTRA (`.w` carries `q_cov`), false for 1x SINGLE/HDR+ (`.w` carries `delta_raw`).
    pub is_sr: bool,
    /// Fine À-trous micro-contrast gain `a_1`.
    pub a1: f32,
    /// Meso À-trous micro-contrast gain `a_2`.
    pub a2: f32,
    /// Fine À-trous noise-gating factor `lambda_1`.
    pub lam1: f32,
    /// Meso À-trous noise-gating factor `lambda_2`.
    pub lam2: f32,
    /// Fine À-trous Gaussian amplitude roll-off `tau_1` (EV).
    pub tau1: f32,
    /// Meso À-trous Gaussian amplitude roll-off `tau_2` (EV).
    pub tau2: f32,
    /// High-ISO fine-band noise shrinkage `eta in [0.0, 0.85]` (`0.0` when Mono denoise OFF).
    pub eta: f32,
    /// High-ISO meso-band noise shrinkage `eta_meso in [0.0, 0.68]` (`0.0` when Mono denoise OFF).
    pub eta_meso: f32,
    /// Maximum inward noise-shrinkage clamp `dn_ev_cap in [0.20, 0.50]` EV.
    pub dn_ev_cap: f32,
    /// Attenuation factor for 1x CFA HF `delta_raw` when Mono denoise is ON (`1.0` when OFF).
    pub raw_damp: f32,
    /// ADRC shadow lift factor `2^(0.5 * extra_lift_ev)` for ADRC-aware `q_dark` shadow gating.
    pub lift_g: f32,
    /// High-ISO flat-region luma-preserving chroma stabilization ceiling `beta_max in [0.0, 0.92]`.
    pub beta_max: f32,
    /// Peak ADRC display-slope shadow noise Jacobian `J_rel in [1.0, 6.0]` (`1.0` = neutral).
    pub shadow_jac: f32,
    /// Upper linear luminance knee `y in [0.03, 0.12]` above which `J_eff == 1.0`.
    pub shadow_knee_y: f32,
}

impl MonoDetailParams {
    #[inline]
    pub fn with_shadow_jacobian(mut self, shadow_jac: f32, shadow_knee_y: f32) -> Self {
        self.shadow_jac = shadow_jac.clamp(1.0, 6.0);
        self.shadow_knee_y = shadow_knee_y.clamp(0.03, 0.12);
        self
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Resolves mode-specific MonoDetail calibration parameters identically for CPU and GPU.
/// Supports default-OFF + user-overrideable Mono Pro denoising (`enable_denoise`, `denoise_strength`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_mono_detail_params(
    normal_frames_merged: u32,
    sr2x_mode: bool,
    ultra_quality: bool,
    local_contrast: f32,
    noise_s: f32,
    noise_o: f32,
    lsc_center: f32,
    extra_lift_ev: f32,
    enable_denoise: bool,
    denoise_strength: f32,
) -> MonoDetailParams {
    let (mode_id, base_a1, base_a2, lam1, lam2, tau1, tau2) = if ultra_quality {
        (3u32, 0.45f32, 0.32f32, 1.5f32, 1.0f32, 0.30f32, 0.45f32)
    } else if sr2x_mode {
        (2u32, 0.40f32, 0.28f32, 1.8f32, 1.2f32, 0.30f32, 0.45f32)
    } else if normal_frames_merged > 1 {
        (1u32, 0.40f32, 0.24f32, 2.0f32, 1.3f32, 0.30f32, 0.45f32)
    } else {
        (0u32, 0.36f32, 0.22f32, 2.5f32, 1.5f32, 0.30f32, 0.45f32)
    };
    let lc_mod = if local_contrast.is_finite() {
        (1.0 + 0.8 * local_contrast).clamp(0.65, 1.30)
    } else {
        1.0
    };
    let g_c = lsc_center.max(1.0);
    let lift_g = (0.5 * extra_lift_ev.clamp(0.0, 3.0)).exp2();
    let luma_eff_n = crate::optics::compute_effective_burst_n_for_mode(normal_frames_merged, sr2x_mode).max(1.0);
    let chroma_eff_n = crate::optics::compute_effective_chroma_burst_n_for_mode(normal_frames_merged, sr2x_mode).max(1.0);
    let chroma_var_ratio = (luma_eff_n / chroma_eff_n).max(1.0);
    let luma_var_mid = (noise_s * 0.18 * g_c * lift_g + noise_o * g_c * g_c * lift_g * lift_g).max(0.0);
    let sigma_mid = luma_var_mid.sqrt();
    // Sparse R/B (25% CFA each) accumulate up to ~2.76x less independent variance reduction on SR2x
    // bursts than dense Green; calibrate luma-preserving chroma anti-mottle (`beta_max`) against
    // `sigma_chroma_mid` while leaving luminance `eta`/`eta_meso` strictly bound to `sigma_mid`.
    let sigma_chroma_mid = (luma_var_mid * chroma_var_ratio).sqrt();
    let dn_scale = if enable_denoise {
        if denoise_strength.is_finite() {
            denoise_strength.clamp(0.0, 1.5)
        } else {
            1.0
        }
    } else {
        0.0
    };
    let s_fine = smoothstep(0.005, 0.024, sigma_mid);
    let s_meso = smoothstep(0.008, 0.030, sigma_mid);
    let lam_scale = (1.0 + 0.35 * (lift_g - 1.0).clamp(0.0, 1.5)) * (1.0 + 0.25 * dn_scale * s_fine);
    let (eta, eta_meso, dn_ev_cap, raw_damp, beta_max) = if dn_scale <= 1e-4 {
        // Mono Pro default-OFF: zero luma shrinkage so natural film grain & micro-texture stay 100% raw;
        // retain only mild extreme-ISO luma-preserving chroma anti-mottle for color-selective B&W LUTs.
        (
            0.0f32,
            0.0f32,
            MONO_DELTA_EV_CLAMP,
            1.0f32,
            0.50 * smoothstep(0.009, 0.026, sigma_chroma_mid),
        )
    } else {
        (
            (0.58 * dn_scale * s_fine).clamp(0.0, 0.85),
            (0.42 * dn_scale * s_meso).clamp(0.0, 0.68),
            (MONO_DELTA_EV_CLAMP + 0.20 * dn_scale * s_fine)
                .clamp(MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_DENOISE_CLAMP),
            (1.0 - 0.45 * (dn_scale / 1.5) * s_fine).clamp(0.35, 1.0),
            (0.85 * (0.65 + 0.35 * dn_scale) * smoothstep(0.006, 0.024, sigma_chroma_mid)).clamp(0.0, 0.92),
        )
    };
    MonoDetailParams {
        mode_id,
        is_sr: sr2x_mode,
        a1: base_a1 * lc_mod,
        a2: base_a2 * lc_mod,
        lam1: lam1 * lam_scale,
        lam2: lam2 * lam_scale,
        tau1,
        tau2,
        eta,
        eta_meso,
        dn_ev_cap,
        raw_damp,
        lift_g,
        beta_max,
        shadow_jac: 1.0,
        shadow_knee_y: 0.06,
    }
}

/// Computes CFA-aware regularized high-frequency residual `delta_raw` (in EV) per pixel from
/// the equilibrated/scaled Bayer mosaic (`scaled_bayer`) and pre-Opposed RCD RGB (`rcd_rgb`).
///
/// Matches `pass1_mono_rcd.wgsl` / `pass1_mono_rcd_f16.wgsl` bit-for-bit:
/// - 3x3 binomial low-pass on `rcd_rgb` (`P_bar`, `Y_bar`, `C_bar`).
/// - Per-phase radiation-domain noise variance `V_c = (S_c * g_c * max(C_bar, 0) + O_c * g_c^2) / eff_n`.
/// - Bounded cross-channel gain `k_c = clamp(Y_bar * max(C_bar, 0) / (C_bar^2 + 9*V_c + 1e-12), 0, 1.5)`.
/// - 5-fold confidence gating: SNR `q_n`, HF signal `q_h`, chromaticity smoothness `q_chi`,
///   CFA checkerboard phase guard `q_phase`, and 3x3 saturation mask `q_sat`.
/// - Clipped/saturated 3x3 neighborhoods emit `MONO_AUX_INVALID = -2.0`.
#[allow(clippy::too_many_arguments)]
pub fn compute_mono_cfa_hf_residual<F>(
    scaled_bayer: &[f32],
    rcd_rgb: &[[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    wb: [f32; 3],
    noise_s_phase: [f32; 4],
    noise_o_phase: [f32; 4],
    rcd_ns_g: f32,
    rcd_no_g: f32,
    cam_lum: [f32; 3],
    sample_lsc: F,
) -> Vec<f32>
where
    F: Fn(u32, u32) -> f32 + Sync,
{
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || scaled_bayer.len() < w * h || rcd_rgb.len() < w * h {
        return vec![0.0; w * h];
    }
    let has_sat = sat_mask.len() >= w * h;
    let mirror = |i: i32, lim: i32| -> usize {
        if lim <= 1 {
            return 0;
        }
        let mut v = i;
        if v < 0 {
            v = -v;
        }
        if v >= lim {
            v = 2 * (lim - 1) - v;
        }
        v.clamp(0, lim - 1) as usize
    };
    let lum_of = |p: [f32; 3]| -> f32 {
        cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2]
    };
    let chi_of = |p: [f32; 3]| -> [f32; 3] {
        let r = p[0].max(0.0);
        let g = p[1].max(0.0);
        let b = p[2].max(0.0);
        let inv = 1.0 / (r + g + b + 1e-4);
        [r * inv, g * inv, b * inv]
    };

    let mut out = vec![0.0f32; w * h];
    let wi = w as i32;
    let hi = h as i32;

    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        for (x, slot) in row.iter_mut().enumerate() {
            let xi = x as i32;
            let idx = y * w + x;

            // 3x3 saturation check: any clipped/opposed-recovered pixel emits sentinel `-2.0`.
            if has_sat {
                let mut sat_max = 0.0f32;
                for dy in -1..=1 {
                    let ny = mirror(yi + dy, hi);
                    for dx in -1..=1 {
                        let nx = mirror(xi + dx, wi);
                        sat_max = sat_max.max(sat_mask[ny * w + nx]);
                    }
                }
                if sat_max > 1e-4 {
                    *slot = MONO_AUX_INVALID;
                    continue;
                }
            }

            let p = rcd_rgb[idx];
            let y_c = lum_of(p);
            if !y_c.is_finite() || y_c <= 1e-4 {
                *slot = 0.0;
                continue;
            }

            // 3x3 binomial low-pass on rcd_rgb + 3x3 max chromaticity difference E_chi.
            let chi_c = chi_of(p);
            let mut p_bar = [0.0f32; 3];
            let mut e_chi = 0.0f32;
            for dy in -1..=1 {
                let ny = mirror(yi + dy, hi);
                let wy = if dy == 0 { 2.0f32 } else { 1.0f32 };
                for dx in -1..=1 {
                    let nx = mirror(xi + dx, wi);
                    let wt = wy * if dx == 0 { 2.0f32 } else { 1.0f32 };
                    let q = rcd_rgb[ny * w + nx];
                    p_bar[0] += wt * q[0];
                    p_bar[1] += wt * q[1];
                    p_bar[2] += wt * q[2];
                    let chi_n = chi_of(q);
                    let dc = (chi_n[0] - chi_c[0])
                        .abs()
                        .max((chi_n[1] - chi_c[1]).abs())
                        .max((chi_n[2] - chi_c[2]).abs());
                    e_chi = e_chi.max(dc);
                }
            }
            p_bar[0] *= 0.0625;
            p_bar[1] *= 0.0625;
            p_bar[2] *= 0.0625;
            let y_bar = lum_of(p_bar).max(0.0);

            // CFA phase & radiation-domain per-phase variance V_c.
            let ph = cfa.phase_at(x as u32, y as u32);
            let ch = cfa.color_at(x as u32, y as u32) as usize;
            let lsc_c = sample_lsc(x as u32, y as u32).max(1e-4);
            let g_c = (wb[ch] * lsc_c).max(1e-4);
            let c_bar = p_bar[ch];
            let c_bar_pos = c_bar.max(0.0);
            let v_c = (noise_s_phase[ph] * g_c * c_bar_pos + noise_o_phase[ph] * g_c * g_c).max(0.0);
            let inv_sig_c = 1.0 / (v_c + 1e-12).sqrt();

            // Bounded regularized cross-channel HF estimate H_c vs RCD HF H_0.
            let x_c = scaled_bayer[idx];
            let k_c = ((y_bar * c_bar_pos) / (c_bar * c_bar + 9.0 * v_c + 1e-12)).clamp(0.0, 1.5);
            let h_c = k_c * (x_c - c_bar);
            let h_0 = y_c - y_bar;
            if h_c * h_0 <= 0.0 {
                *slot = 0.0;
                continue;
            }

            // CFA checkerboard phase guard (A_2 / (A_1 + 3*sigma_Y + 1e-5)).
            let y_l1 = lum_of(rcd_rgb[y * w + mirror(xi - 1, wi)]);
            let y_r1 = lum_of(rcd_rgb[y * w + mirror(xi + 1, wi)]);
            let y_u1 = lum_of(rcd_rgb[mirror(yi - 1, hi) * w + x]);
            let y_d1 = lum_of(rcd_rgb[mirror(yi + 1, hi) * w + x]);
            let a1 = (y_l1 - y_c)
                .abs()
                .max((y_r1 - y_c).abs())
                .max((y_u1 - y_c).abs())
                .max((y_d1 - y_c).abs());

            let y_l2 = lum_of(rcd_rgb[y * w + mirror(xi - 2, wi)]);
            let y_r2 = lum_of(rcd_rgb[y * w + mirror(xi + 2, wi)]);
            let y_u2 = lum_of(rcd_rgb[mirror(yi - 2, hi) * w + x]);
            let y_d2 = lum_of(rcd_rgb[mirror(yi + 2, hi) * w + x]);
            let a2 = (y_l2 - y_c)
                .abs()
                .max((y_r2 - y_c).abs())
                .max((y_u2 - y_c).abs())
                .max((y_d2 - y_c).abs());

            let g_g = (wb[1] * lsc_c).max(1e-4);
            let sigma_y = (rcd_ns_g * g_g * y_c.max(0.0) + rcd_no_g * g_g * g_g)
                .max(1e-12)
                .sqrt();
            let q_phase = smoothstep(0.25, 0.75, a2 / (a1 + 3.0 * sigma_y + 1e-5));
            let q_chi = 1.0 - smoothstep(0.025, 0.10, e_chi);
            let q_n = smoothstep(4.0, 10.0, c_bar_pos * inv_sig_c);
            let q_h = smoothstep(1.5, 3.5, (x_c - c_bar).abs() * inv_sig_c);
            let q = q_n * q_h * q_chi * q_phase;

            let alpha_c = if ch == 1 { 0.60f32 } else { 0.35f32 };
            let cap = 0.06 * y_c;
            let delta_y = alpha_c * q * (h_c - h_0).clamp(-cap, cap);
            let ratio = (1.0 + delta_y / y_c.max(1e-4)).max(0.5);
            *slot = ratio.log2().clamp(-MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP);
        }
    });

    out
}

/// CPU golden oracle for `mono_warp`: applies LDC + radial TCA to `rgb` identically to
/// `apply_ldc_and_radial_tca`, and warps the `.w` auxiliary channel at the green/geometry
/// reference coordinate with strict sentinel propagation (any neighbor `< -1.0` -> `MONO_AUX_INVALID`).
pub fn apply_mono_warp_with_aux(
    rgb: &mut [[f32; 3]],
    aux: &mut [f32],
    width: u32,
    height: u32,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
    ldc: Option<&LdcParams>,
) {
    let w = width as usize;
    let h = height as usize;
    let tca_active = !crate::optics::is_identity_tca(tca_red) || !crate::optics::is_identity_tca(tca_blue);
    if (!tca_active && ldc.is_none()) || w < 2 || h < 2 || rgb.len() < w * h || aux.len() < w * h {
        return;
    }
    // RGB warp matches existing color path 1:1.
    crate::optics::apply_ldc_and_radial_tca(rgb, width, height, tca_red, tca_blue, ldc);

    // Aux channel warp: if only radial TCA is active (no LDC), green/geometry coords are identity!
    let Some(lp) = ldc else {
        return;
    };
    let src_aux = aux.to_vec();
    let fx = lp.fx;
    let fy = lp.fy;
    let cx = lp.cx;
    let cy = lp.cy;
    let s = lp.s;
    let k = lp.k;
    let inv_fx = 1.0 / fx.max(1e-6);
    let inv_fy = 1.0 / fy.max(1e-6);
    let ldc_scale = lp.ldc_scale;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;

    aux.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy_n = (y as f32 - cy) * ldc_scale;
        let yn = dy_n * inv_fy;
        for (x, slot) in row.iter_mut().enumerate() {
            let dx_n = (x as f32 - cx) * ldc_scale;
            let xn = (dx_n - s * yn) * inv_fx;
            let r2 = xn * xn + yn * yn;
            let rad_s = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
            let xd = xn * rad_s + 2.0 * k[3] * xn * yn + k[4] * (r2 + 2.0 * xn * xn);
            let yd = yn * rad_s + k[3] * (r2 + 2.0 * yn * yn) + 2.0 * k[4] * xn * yn;
            let gx = (fx * xd + s * yd + cx).clamp(0.0, max_x);
            let gy = (fy * yd + cy).clamp(0.0, max_y);

            let x0 = (gx.floor() as usize).min(w - 1);
            let y0 = (gy.floor() as usize).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let w00 = src_aux[y0 * w + x0];
            let w10 = src_aux[y0 * w + x1];
            let w01 = src_aux[y1 * w + x0];
            let w11 = src_aux[y1 * w + x1];
            if w00 < -1.0 || w10 < -1.0 || w01 < -1.0 || w11 < -1.0 {
                *slot = MONO_AUX_INVALID;
            } else {
                let tx = gx - x0 as f32;
                let ty = gy - y0 as f32;
                let top = w00 + (w10 - w00) * tx;
                let bot = w01 + (w11 - w01) * tx;
                *slot = top + (bot - top) * ty;
            }
        }
    });
}

fn convolve_5_dilated_sep_mono(src: &[f32], w: usize, h: usize, step: usize) -> Vec<f32> {
    const W0: f32 = 0.32935464;
    const W1: f32 = 0.24096100;
    const W2: f32 = 0.09436168;
    let s1 = step as isize;
    let s2 = (step * 2) as isize;
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let xi = x as isize;
            let xm2 = (xi - s2).clamp(0, wm1) as usize;
            let xm1 = (xi - s1).clamp(0, wm1) as usize;
            let xp1 = (xi + s1).clamp(0, wm1) as usize;
            let xp2 = (xi + s2).clamp(0, wm1) as usize;
            row[x] = W2 * (src[base + xm2] + src[base + xp2])
                + W1 * (src[base + xm1] + src[base + xp1])
                + W0 * src[base + x];
        }
    });
    let mut dst = vec![0.0f32; w * h];
    dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        let ym2 = (yi - s2).clamp(0, hm1) as usize * w;
        let ym1 = (yi - s1).clamp(0, hm1) as usize * w;
        let y0 = y * w;
        let yp1 = (yi + s1).clamp(0, hm1) as usize * w;
        let yp2 = (yi + s2).clamp(0, hm1) as usize * w;
        for x in 0..w {
            row[x] = W2 * (tmp[ym2 + x] + tmp[yp2 + x])
                + W1 * (tmp[ym1 + x] + tmp[yp1 + x])
                + W0 * tmp[y0 + x];
        }
    });
    dst
}

fn convolve_7x7_sep_mono(src: &[f32], w: usize, h: usize, w1d: &[f32; 4]) -> Vec<f32> {
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let xi = x as isize;
            let xm3 = (xi - 3).clamp(0, wm1) as usize;
            let xm2 = (xi - 2).clamp(0, wm1) as usize;
            let xm1 = (xi - 1).clamp(0, wm1) as usize;
            let xp1 = (xi + 1).clamp(0, wm1) as usize;
            let xp2 = (xi + 2).clamp(0, wm1) as usize;
            let xp3 = (xi + 3).clamp(0, wm1) as usize;
            row[x] = w1d[3] * (src[base + xm3] + src[base + xp3])
                + w1d[2] * (src[base + xm2] + src[base + xp2])
                + w1d[1] * (src[base + xm1] + src[base + xp1])
                + w1d[0] * src[base + x];
        }
    });
    let mut dst = vec![0.0f32; w * h];
    dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        let ym3 = (yi - 3).clamp(0, hm1) as usize * w;
        let ym2 = (yi - 2).clamp(0, hm1) as usize * w;
        let ym1 = (yi - 1).clamp(0, hm1) as usize * w;
        let y0 = y * w;
        let yp1 = (yi + 1).clamp(0, hm1) as usize * w;
        let yp2 = (yi + 2).clamp(0, hm1) as usize * w;
        let yp3 = (yi + 3).clamp(0, hm1) as usize * w;
        for x in 0..w {
            row[x] = w1d[3] * (tmp[ym3 + x] + tmp[yp3 + x])
                + w1d[2] * (tmp[ym2 + x] + tmp[yp2 + x])
                + w1d[1] * (tmp[ym1 + x] + tmp[yp1 + x])
                + w1d[0] * tmp[y0 + x];
        }
    });
    dst
}

/// CPU golden oracle for `mono_detail`: single-pass monochrome micro-contrast (2-level À-trous)
/// + single damped Airy RL + high-ISO fine shrinkage + optional flat-area luma-preserving chroma
/// stabilization + 2% local dynamic range overshoot clamp.
///
/// Updates `rgb` in-place (mild high-ISO flat-area chroma stabilization only, `dot(cam_lum, P)` preserved)
/// and returns per-pixel `delta_ev` (`[-0.20, +0.20]`) ready for Pass 2 exposure injection.
#[allow(clippy::too_many_arguments)]
pub fn apply_mono_detail_pass_with_lsc(
    rgb: &mut [[f32; 3]],
    aux_in: &[f32],
    width: u32,
    height: u32,
    params: MonoDetailParams,
    f_number: f32,
    pixel_pitch_um: f32,
    psf_strength: f32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    if w < 6 || h < 6 || rgb.len() < w * h {
        return vec![0.0; w * h];
    }
    let cx_f = (w.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (h.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let g_center = lsc_cc[0].max(0.5);
    let g_corner = lsc_cc[1].max(g_center);

    let y_all: Vec<f32> = rgb
        .iter()
        .map(|p| (cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2]).max(1e-4))
        .collect();
    let log_y: Vec<f32> = y_all.iter().map(|&y| (y + 1e-4).log2()).collect();
    let mean_fine = convolve_5_dilated_sep_mono(&log_y, w, h, 1);
    let mean_wide = convolve_5_dilated_sep_mono(&mean_fine, w, h, 2);

    let psf_s = psf_strength.clamp(0.0, 1.0);
    let do_psf = psf_s > 1e-4;
    let rl_corr_all = if do_psf {
        let (_, w1d, _) = if params.is_sr {
            build_sr2x_effective_psf_7x7(f_number, pixel_pitch_um, if params.mode_id == 3 { 10 } else { 6 })
        } else {
            build_airy_psf_7x7(f_number, pixel_pitch_um)
        };
        let y_blur = convolve_7x7_sep_mono(&y_all, w, h, &w1d);
        let mut ratio = vec![1.0f32; w * h];
        ratio.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let dy_f = y as f32 - cy_f;
            for x in 0..w {
                let i = y * w + x;
                let dx_f = x as f32 - cx_f;
                let r2 = ((dx_f * dx_f + dy_f * dy_f) * inv_r2_max).clamp(0.0, 1.0);
                let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
                let lsc2 = lsc_est * lsc_est;
                let y0 = y_all[i];
                let (_, j_eff) = crate::optics::shadow_jac_envelope(y0, params.shadow_jac, params.shadow_knee_y);
                let j2 = j_eff * j_eff;
                let k_damp = ((lsc_est * noise_s * y0 + lsc2 * noise_o) * (6.0 * j2)).max(1e-5);
                let y0_2 = y0 * y0;
                let hdr_t = ((1.25 - y0) * 2.5).clamp(0.0, 1.0);
                let hdr_damp = hdr_t * hdr_t * (3.0 - 2.0 * hdr_t);
                let damp = (y0_2 / (y0_2 + k_damp)) * hdr_damp;
                let ratio_raw = (y0 / y_blur[i].max(1e-4)).clamp(0.5, 2.0);
                row[x] = 1.0 + (ratio_raw - 1.0) * damp;
            }
        });
        convolve_7x7_sep_mono(&ratio, w, h, &w1d)
    } else {
        Vec::new()
    };

    const INV_LN2_SQ: f32 = 2.08136898; // 1 / (ln 2)^2
    const K1_NOISE_GAIN: f32 = 0.84182;
    const K2_NOISE_GAIN: f32 = 0.0445;
    let inv_2tau1_sq = 1.0 / (2.0 * params.tau1 * params.tau1).max(1e-6);
    let inv_2tau2_sq = 1.0 / (2.0 * params.tau2 * params.tau2).max(1e-6);

    let src_rgb = rgb.to_vec();
    let mut delta_ev_out = vec![0.0f32; w * h];

    let chi_of = |p: [f32; 3]| -> [f32; 3] {
        let r = p[0].max(0.0);
        let g = p[1].max(0.0);
        let b = p[2].max(0.0);
        let inv = 1.0 / (r + g + b + 1e-4);
        [r * inv, g * inv, b * inv]
    };

    rgb.par_chunks_mut(w)
        .zip(delta_ev_out.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (rgb_row, dev_row))| {
            let dy_f = y as f32 - cy_f;
            let nb_step: usize = if params.is_sr { 2 } else { 1 };
            let y_nb = [y.saturating_sub(nb_step), y, (y + nb_step).min(h - 1)];
            let (cm_lo, cm_hi, sm_cap) = if params.is_sr {
                (0.78f32, 1.30f32, 0.72f32)
            } else {
                (0.80f32, 1.25f32, 0.60f32)
            };
            let (qhi_lo, qhi_hi) = if params.mode_id >= 1 {
                (1.50f32, 2.50f32)
            } else {
                (0.95f32, 1.35f32)
            };
            let lift_g = params.lift_g.max(1.0);
            let dn_cap = params.dn_ev_cap.clamp(MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_DENOISE_CLAMP);
            for x in 0..w {
                let i = y * w + x;
                let dx_f = x as f32 - cx_f;
                let r2 = ((dx_f * dx_f + dy_f * dy_f) * inv_r2_max).clamp(0.0, 1.0);
                let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
                let lsc2 = lsc_est * lsc_est;
                let y0 = y_all[i];
                let ly0 = log_y[i];

                // 2-level À-trous separate fine / meso detail bands (Jacobian-damped in lifted shadows!).
                let d1 = ly0 - mean_fine[i];
                let d2 = mean_fine[i] - mean_wide[i];
                let (_, j_eff) = crate::optics::shadow_jac_envelope(y0, params.shadow_jac, params.shadow_knee_y);
                let var_y = ((lsc_est * noise_s * y0 + lsc2 * noise_o) * (j_eff * j_eff)).max(1e-9);
                let y_off = (y0 + 1e-4).max(1e-4);
                let sig_l_sq = (var_y / (y_off * y_off)) * INV_LN2_SQ;
                let sig_l1_sq = (K1_NOISE_GAIN * sig_l_sq).max(1e-8);
                let sig_l2_sq = (K2_NOISE_GAIN * sig_l_sq).max(1e-8);
                let d1_sq = d1 * d1;
                let d2_sq = d2 * d2;
                let w1 = d1_sq / (d1_sq + params.lam1 * sig_l1_sq + 1e-8);
                let w2 = d2_sq / (d2_sq + params.lam2 * sig_l2_sq + 1e-8);
                let a1_amp = (-d1_sq * inv_2tau1_sq).exp();
                let a2_amp = (-d2_sq * inv_2tau2_sq).exp();
                let delta_lc = params.a1 * w1 * a1_amp * d1 + params.a2 * w2 * a2_amp * d2;
                let delta_dn = -(params.eta * (1.0 - w1) * d1 + params.eta_meso * (1.0 - w2) * d2);

                // Single damped Airy + SR2x-effective RL deconvolution.
                let delta_psf = if do_psf {
                    let c_m = rl_corr_all[i].clamp(cm_lo, cm_hi);
                    let s_m = (psf_s * (1.0 + 0.28 * r2)).min(sm_cap);
                    (1.0 + s_m * (c_m - 1.0)).max(0.5).log2()
                } else {
                    0.0
                };

                // Safety gating from `.w` aux channel (1x delta_raw or 2x q_cov; sentinel < -1.0 disables boost).
                let aux = aux_in.get(i).copied().unwrap_or(if params.is_sr { 1.0 } else { 0.0 });
                let is_invalid = !aux.is_finite() || aux < -1.0;
                let snr_y = y0 / var_y.sqrt().max(1e-6);
                let q_dark = smoothstep(0.002, 0.015, y0 * lift_g) * smoothstep(2.5, 6.0, snr_y);
                let q_hi = 1.0 - smoothstep(qhi_lo, qhi_hi, y0);
                let (delta_raw, q_safe) = if is_invalid {
                    (0.0, 0.0)
                } else if params.is_sr {
                    (0.0, aux.clamp(0.0, 1.0) * q_dark * q_hi)
                } else {
                    (
                        aux.clamp(-MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP) * params.raw_damp,
                        q_dark * q_hi,
                    )
                };

                let delta_boost = (q_safe * (delta_raw + delta_lc + delta_psf))
                    .clamp(-MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP);
                let delta_dn_c = delta_dn.clamp(-dn_cap, dn_cap);
                let delta_tot = (delta_boost + delta_dn_c).clamp(-dn_cap, dn_cap);

                // Physical-scale 9-tap overshoot clamp (`±1` sensor px = `±1` px on 1x, `±2` px on 2x SR2x/ULTRA)
                // tightened to 2% of local dynamic range D_Y.
                let x_nb = [x.saturating_sub(nb_step), x, (x + nb_step).min(w - 1)];
                let mut nb_min = y0;
                let mut nb_max = y0;
                for &ny in &y_nb {
                    let row_off = ny * w;
                    for &nx in &x_nb {
                        let nv = y_all[row_off + nx];
                        nb_min = nb_min.min(nv);
                        nb_max = nb_max.max(nv);
                    }
                }
                let dy_range = nb_max - nb_min;
                let y_target = y0 * delta_tot.exp2();
                let y_prime = y_target.clamp((nb_min - 0.02 * dy_range).max(1e-4), nb_max + 0.02 * dy_range);
                let dev = ((y_prime + 1e-4) / (y0 + 1e-4))
                    .log2()
                    .clamp(-dn_cap, dn_cap);
                dev_row[x] = if dev.is_finite() { dev } else { 0.0 };

                // Optional high-ISO luma-preserving sparse 5x5 (step=2, 9-tap) flat-region chroma
                // stabilization across independent Bayer quads (beta_max == 0 at low ISO).
                let p_c = src_rgb[i];
                if params.beta_max > 1e-4 && !is_invalid && y0 > 0.003 {
                    let chi_c = chi_of(p_c);
                    let mut c_grad = 0.0f32;
                    let mut p_avg = [0.0f32; 3];
                    for dy in [-2isize, 0, 2] {
                        let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        let wy = if dy == 0 { 2.0f32 } else { 1.0f32 };
                        for dx in [-2isize, 0, 2] {
                            let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                            let wt = wy * if dx == 0 { 2.0f32 } else { 1.0f32 };
                            let q = src_rgb[ny * w + nx];
                            p_avg[0] += wt * q[0];
                            p_avg[1] += wt * q[1];
                            p_avg[2] += wt * q[2];
                            if dy == 0 || dx == 0 {
                                let chi_n = chi_of(q);
                                c_grad = c_grad.max(
                                    (chi_n[0] - chi_c[0])
                                        .abs()
                                        .max((chi_n[1] - chi_c[1]).abs())
                                        .max((chi_n[2] - chi_c[2]).abs()),
                                );
                            }
                        }
                    }
                    // Noise-normalized chromaticity flatness gate (keeps color edges sharp at all ISOs!).
                    let chi_sig = var_y.sqrt() / y0.max(0.01);
                    let q_flat_c = 1.0 - smoothstep(0.025 + 1.8 * chi_sig, 0.09 + 4.5 * chi_sig, c_grad);
                    let beta = params.beta_max * (1.0 - w1) * q_flat_c;
                    if beta > 1e-4 {
                        p_avg[0] *= 0.0625;
                        p_avg[1] *= 0.0625;
                        p_avg[2] *= 0.0625;
                        let y_avg = cam_lum[0] * p_avg[0] + cam_lum[1] * p_avg[1] + cam_lum[2] * p_avg[2];
                        if y_avg > 1e-4 {
                            let scale = (y0 / y_avg).clamp(0.5, 2.0);
                            rgb_row[x] = [
                                p_c[0] + beta * (p_avg[0] * scale - p_c[0]),
                                p_c[1] + beta * (p_avg[1] * scale - p_c[1]),
                                p_c[2] + beta * (p_avg[2] * scale - p_c[2]),
                            ];
                        } else {
                            rgb_row[x] = p_c;
                        }
                    } else {
                        rgb_row[x] = p_c;
                    }
                } else {
                    rgb_row[x] = p_c;
                }
            }
        });

    delta_ev_out
}

/// GPU-isomorphic CPU golden oracle for `sr2x_gather_aniso_mono`:
/// Reproduces exact 2x2 output-quad shared structure tensor, `n_src >= 7` branch, reliable-region
/// transverse kernel tightening `sig_across_m = max(0.38, sig_across * (1 - 0.06 * q_pre))`,
/// 4-phase accumulation with `z2_quad` ghost rejection, `fast_exp_neg8u` cutoff `u <= 0.489003`,
/// green-guided `rb_floor`, coverage confidence `q_cov` in `.w`, and Opposed highlight recovery.
#[allow(clippy::too_many_arguments)]
pub fn super_res_gather_2x_mono(
    frames: &[BurstFrame<'_>],
    shifts: &[TileShiftField],
    ref_idx: usize,
    ref_sat_mask: Option<&[f32]>,
    rim_grid: Option<&SpatialHighlightRim>,
    normal_frames_merged: u32,
) -> (Vec<[f32; 3]>, Vec<f32>, u32, u32) {
    let ref_rad = frames[ref_idx].rad;
    let w = ref_rad.width as usize;
    let h = ref_rad.height as usize;
    let ow = w * 2;
    let oh = h * 2;
    let cfa = ref_rad.cfa_pattern;
    let wb = ref_rad.wb_gains();
    let exposure_of = |r: &FrameRadiometry| -> f64 {
        (r.exposure_ns.max(1) as f64) * (r.iso.max(1) as f64)
    };
    let ref_exp = exposure_of(ref_rad);
    let inv_w = 1.0 / (ref_rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (ref_rad.height.saturating_sub(1).max(1)) as f32;

    // Pre-normalize raw frames in linear pre-LSC/WB units (matching GPU `sr2x_gather_aniso`).
    let mut ref_raw = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let ph = cfa.phase_at(x as u32, y as u32);
            let bl = ref_rad.black_level_cfa[ph];
            let wl = ref_rad.white_level_cfa[ph];
            ref_raw[y * w + x] = (frames[ref_idx].bayer_u16[y * w + x] as f32 - bl) / (wl - bl).max(1.0);
        }
    }

    // Build source list: ref frame first, then up to 9 other frames (matches GPU n_src <= 10).
    let mut src_indices = vec![ref_idx];
    for i in 0..frames.len() {
        if i != ref_idx && src_indices.len() < 10 {
            src_indices.push(i);
        }
    }
    let n_src = src_indices.len();

    let src_data: Vec<(Vec<f32>, f32, f32, [f32; 4], [f32; 4], usize)> = src_indices
        .iter()
        .map(|&fi| {
            let f = &frames[fi];
            let ratio = (exposure_of(f.rad) / ref_exp).max(1e-4) as f32;
            let inv_r2 = 1.0 / (ratio * ratio);
            let np = f.rad.effective_noise_profile();
            let ns = [np[0][0] as f32, np[1][0] as f32, np[2][0] as f32, np[3][0] as f32];
            let no = [np[0][1] as f32, np[1][1] as f32, np[2][1] as f32, np[3][1] as f32];
            let mut lin = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let ph = f.rad.cfa_pattern.phase_at(x as u32, y as u32);
                    let bl = f.rad.black_level_cfa[ph];
                    let wl = f.rad.white_level_cfa[ph];
                    lin[y * w + x] = (f.bayer_u16[y * w + x] as f32 - bl) / (wl - bl).max(1.0);
                }
            }
            (lin, ratio, inv_r2, ns, no, fi)
        })
        .collect();

    let quad_rgb_at = |qx_a: usize, qy_a: usize, lsc_q: [f32; 4]| -> [f32; 3] {
        let mut r = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut g_cnt = 0.0f32;
        let mut b = 0.0f32;
        for dy in 0..=1usize {
            let sy = (qy_a + dy).min(h - 1);
            for dx in 0..=1usize {
                let sx = (qx_a + dx).min(w - 1);
                let ph = ((sy & 1) << 1) | (sx & 1);
                let ch = cfa.color_at(sx as u32, sy as u32) as usize;
                let v = ref_raw[sy * w + sx] * lsc_q[ph] * wb[ch];
                match ch {
                    0 => r = v,
                    1 => {
                        g_sum += v;
                        g_cnt += 1.0;
                    }
                    _ => b = v,
                }
            }
        }
        [r, g_sum / g_cnt.max(1.0), b]
    };

    let ref_np = ref_rad.effective_noise_profile();
    let ref_ns = [
        ref_np[0][0] as f32,
        ref_np[1][0] as f32,
        ref_np[2][0] as f32,
        ref_np[3][0] as f32,
    ];
    let ref_no = [
        ref_np[0][1] as f32,
        ref_np[1][1] as f32,
        ref_np[2][1] as f32,
        ref_np[3][1] as f32,
    ];

    // Precompute Bayer-quad green tone-compressed luminance & structure tensor (matches GPU exactly!).
    let mut ref_g_tc = vec![0.0f32; w * h];
    for y in 0..h {
        let qy_a = (y & !1).min(h.saturating_sub(2));
        let v_l = (qy_a as f32 + 0.5) * inv_h;
        for x in 0..w {
            let qx_a = (x & !1).min(w.saturating_sub(2));
            let u_l = (qx_a as f32 + 0.5) * inv_w;
            let lsc_q = [
                ref_rad.sample_lsc(0, u_l, v_l),
                ref_rad.sample_lsc(1, u_l, v_l),
                ref_rad.sample_lsc(2, u_l, v_l),
                ref_rad.sample_lsc(3, u_l, v_l),
            ];
            let g = quad_rgb_at(qx_a, qy_a, lsc_q)[1].max(0.0);
            ref_g_tc[y * w + x] = g / (1.0 + g);
        }
    }
    let mut j_raw = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let ym2 = y.saturating_sub(2);
        let yp2 = (y + 2).min(h - 1);
        for x in 0..w {
            let xm2 = x.saturating_sub(2);
            let xp2 = (x + 2).min(w - 1);
            let gx = (ref_g_tc[y * w + xp2] - ref_g_tc[y * w + xm2]) * 0.25;
            let gy = (ref_g_tc[yp2 * w + x] - ref_g_tc[ym2 * w + x]) * 0.25;
            j_raw[y * w + x] = [gx * gx, gy * gy, gx * gy];
        }
    }

    let fast_exp_neg8u = |u: f32| -> f32 {
        let mut p = ((-0.1301195_f32 * u + 0.4889292) * u - 0.9988787) * u + 0.9999812;
        p = p * p;
        p = p * p;
        p * p
    };

    let chi_of = |p: [f32; 3]| -> [f32; 3] {
        let r = p[0].max(0.0);
        let g = p[1].max(0.0);
        let b = p[2].max(0.0);
        let inv = 1.0 / (r + g + b + 1e-4);
        [r * inv, g * inv, b * inv]
    };

    let q_n_norm = smoothstep(3.0, 6.0, normal_frames_merged.max(1) as f32);
    let rb_floor = if n_src >= 7 { 0.45f32 } else { 0.35f32 };
    let inv_rb_floor = 1.0 / rb_floor;
    let tile_px = shifts.first().map_or(32, |s| s.tile_px.max(1)) as f32;
    let inv_tp = 1.0 / tile_px;

    let mut out_rgb = vec![[0.0f32; 3]; ow * oh];
    let mut out_aux = vec![0.0f32; ow * oh];

    out_rgb
        .par_chunks_mut(ow)
        .zip(out_aux.par_chunks_mut(ow))
        .enumerate()
        .for_each(|(oy, (rgb_row, aux_row))| {
            let src_y = (oy as f32 * 0.5 - 0.25).max(0.0);
            let iy0 = ((src_y + 0.5) as usize).min(h - 1);
            let qy_c = ((oy >> 1) as usize).min(h - 1);
            let qy_a = (qy_c & !1).min(h.saturating_sub(2));

            for ox in 0..ow {
                let src_x = (ox as f32 * 0.5 - 0.25).max(0.0);
                let ix0 = ((src_x + 0.5) as usize).min(w - 1);
                let qx_c = ((ox >> 1) as usize).min(w - 1);
                let qx_a = (qx_c & !1).min(w.saturating_sub(2));

                let u_l = (qx_c as f32 + 0.5) * inv_w;
                let v_l = (qy_c as f32 + 0.5) * inv_h;
                let lsc_q = [
                    ref_rad.sample_lsc(0, u_l, v_l),
                    ref_rad.sample_lsc(1, u_l, v_l),
                    ref_rad.sample_lsc(2, u_l, v_l),
                    ref_rad.sample_lsc(3, u_l, v_l),
                ];
                let mut g_lw4 = [1.0f32; 4];
                let mut ref_raw4 = [0.0f32; 4];
                let mut ref_var4 = [1e-6f32; 4];
                for dy in 0..=1usize {
                    let sy = (qy_a + dy).min(h - 1);
                    for dx in 0..=1usize {
                        let sx = (qx_a + dx).min(w - 1);
                        let ph = ((sy & 1) << 1) | (sx & 1);
                        let ch = cfa.color_at(sx as u32, sy as u32) as usize;
                        g_lw4[ph] = (lsc_q[ph] * wb[ch]).max(1e-4);
                        ref_raw4[ph] = ref_raw[sy * w + sx];
                        let rp = ref_raw4[ph].max(0.0);
                        let hl_t = ((rp - 0.88) * 12.5).clamp(0.0, 1.0);
                        let hdr_boost = 1.0 + 15.0 * hl_t * hl_t * (3.0 - 2.0 * hl_t);
                        ref_var4[ph] = ((ref_ns[ph] * rp + ref_no[ph]) * hdr_boost)
                            .max(1e-6 / (g_lw4[ph] * g_lw4[ph]));
                    }
                }
                let ref_c = quad_rgb_at(qx_a, qy_a, lsc_q);

                // 3x3 binomial smoothed structure tensor at quad center (qx_c, qy_c).
                let mut sxx = 0.0f32;
                let mut syy = 0.0f32;
                let mut sxy = 0.0f32;
                for dy in -1isize..=1 {
                    let ny = (qy_c as isize + dy).clamp(0, h as isize - 1) as usize;
                    let wy = if dy == 0 { 2.0f32 } else { 1.0f32 };
                    for dx in -1isize..=1 {
                        let nx = (qx_c as isize + dx).clamp(0, w as isize - 1) as usize;
                        let wt = wy * if dx == 0 { 2.0f32 } else { 1.0f32 };
                        let jv = j_raw[ny * w + nx];
                        sxx += wt * jv[0];
                        syy += wt * jv[1];
                        sxy += wt * jv[2];
                    }
                }
                let jxx = sxx * 0.0625;
                let jyy = syy * 0.0625;
                let jxy = sxy * 0.0625;
                let tr = jxx + jyy;
                let half_diff = 0.5 * (jxx - jyy);
                let disc = (half_diff * half_diff + jxy * jxy).sqrt();
                let l1 = tr * 0.5 + disc;
                let l2 = (tr * 0.5 - disc).max(0.0);
                let g_pos = ref_c[1].max(0.0);
                let g_den = 1.0 + g_pos;
                let g_den2 = g_den * g_den;
                let g_is_xw = cfa.color_at(0, 0) == 1;
                let g_lsc = if g_is_xw { 0.5 * (lsc_q[0] + lsc_q[3]) } else { 0.5 * (lsc_q[1] + lsc_q[2]) };
                let g_ns_v = if g_is_xw { 0.5 * (ref_ns[0] + ref_ns[3]) } else { 0.5 * (ref_ns[1] + ref_ns[2]) };
                let g_no_v = if g_is_xw { 0.5 * (ref_no[0] + ref_no[3]) } else { 0.5 * (ref_no[1] + ref_no[2]) };
                let g_var_lin = (g_ns_v * g_pos * g_lsc + g_no_v * g_lsc * g_lsc) * wb[1] * wb[1];
                let var_g_tc = g_var_lin / (g_den2 * g_den2);
                let aniso_floor = (1.5e-3f32).max(18.0 * var_g_tc);
                let aniso = ((l1 - l2) / (l1 + l2 + aniso_floor)).clamp(0.0, 0.90);
                let (ex, ey) = if jxx >= jyy { (half_diff + disc, jxy) } else { (jxy, -half_diff + disc) };
                let elen = (ex * ex + ey * ey).sqrt();
                let (cos_t, sin_t) = if elen > 1e-12 {
                    (ex / elen, ey / elen)
                } else if jxx < jyy {
                    (0.0, 1.0)
                } else {
                    (1.0, 0.0)
                };

                // Mono reliable-region tightening gate `q_pre`.
                let q_aniso = smoothstep(0.25, 0.65, aniso);
                let q_snr = smoothstep(4.0, 10.0, g_pos / (g_var_lin + 1e-12).sqrt());
                let chi_c = chi_of(ref_c);
                let mut e_chi = 0.0f32;
                for (qnx, qny) in [
                    (qx_a.saturating_sub(2), qy_a),
                    ((qx_a + 2).min(w.saturating_sub(2)), qy_a),
                    (qx_a, qy_a.saturating_sub(2)),
                    (qx_a, (qy_a + 2).min(h.saturating_sub(2))),
                ] {
                    let qq = quad_rgb_at(qnx, qny, lsc_q);
                    let cn = chi_of(qq);
                    e_chi = e_chi.max(
                        (cn[0] - chi_c[0])
                            .abs()
                            .max((cn[1] - chi_c[1]).abs())
                            .max((cn[2] - chi_c[2]).abs()),
                    );
                }
                let q_chi = 1.0 - smoothstep(0.025, 0.10, e_chi);
                let mut max_shift_grad = 0.0f32;
                for &(_, _, _, _, _, fi) in &src_data {
                    let sf = &shifts[fi];
                    let sc = sf.cols.max(1);
                    let sr = sf.rows.max(1);
                    let fx = (qx_c as f32 * inv_tp - 0.5).clamp(0.0, (sc - 1) as f32);
                    let fy = (qy_c as f32 * inv_tp - 0.5).clamp(0.0, (sr - 1) as f32);
                    let sx0 = fx.floor() as usize;
                    let sy0 = fy.floor() as usize;
                    let sx1 = (sx0 + 1).min(sc - 1);
                    let sy1 = (sy0 + 1).min(sr - 1);
                    let s00 = sf.shifts[sy0 * sc + sx0];
                    let s10 = sf.shifts[sy0 * sc + sx1];
                    let s01 = sf.shifts[sy1 * sc + sx0];
                    let d1 = ((s10.dx - s00.dx).powi(2) + (s10.dy - s00.dy).powi(2)).sqrt();
                    let d2 = ((s01.dx - s00.dx).powi(2) + (s01.dy - s00.dy).powi(2)).sqrt();
                    max_shift_grad = max_shift_grad.max(d1.max(d2));
                }
                let q_motion = 1.0 - smoothstep(0.35, 1.25, max_shift_grad);
                let q_pre = q_n_norm * q_aniso * q_chi * q_snr * q_motion;

                let sig_across_base = if n_src >= 7 { 0.41f32 } else { 0.50f32 } - 0.06 * aniso;
                let sig_across = (sig_across_base * (1.0 - 0.08 * q_pre)).max(0.35);
                let sig_along = 0.56 + 0.26 * aniso;
                let inv_a2_u = 0.0625 / (sig_across * sig_across);
                let inv_l2_u = 0.0625 / (sig_along * sig_along);
                let c2 = cos_t * cos_t;
                let s2 = sin_t * sin_t;
                let m_xx = c2 * inv_a2_u + s2 * inv_l2_u;
                let m_yy = s2 * inv_a2_u + c2 * inv_l2_u;
                let m_2xy = 2.0 * cos_t * sin_t * (inv_a2_u - inv_l2_u);
                let local_scale2 = (ref_c[1] * ref_c[1]).max(1e-4);

                let mut inv_ref_var4 = [0.0f32; 4];
                let mut inv_g_lw4 = [0.0f32; 4];
                let mut inv_g2_4 = [0.0f32; 4];
                let mut floor_raw4 = [0.0f32; 4];
                let mut ls2_inv_g2_4 = [0.0f32; 4];
                for ph in 0..4 {
                    inv_ref_var4[ph] = 1.0 / ref_var4[ph];
                    inv_g_lw4[ph] = 1.0 / g_lw4[ph].max(1e-4);
                    inv_g2_4[ph] = inv_g_lw4[ph] * inv_g_lw4[ph];
                    floor_raw4[ph] = 1e-6 * inv_g2_4[ph];
                    ls2_inv_g2_4[ph] = 0.015 * local_scale2 * inv_g2_4[ph];
                }

                let mut acc4 = [0.0f32; 4];
                let mut wsum4 = [0.0f32; 4];
                for (si, (lin, ratio, inv_r2, ns, no, fi)) in src_data.iter().enumerate() {
                    let sh = shifts[*fi].sample(src_x, src_y);
                    let cx = src_x + sh.dx;
                    let cy = src_y + sh.dy;
                    let cx_i = (cx + 0.5).floor() as isize;
                    let cy_i = (cy + 0.5).floor() as isize;
                    let is_ref = si == 0;
                    let is_short = !is_ref && *ratio < 0.80;

                    if is_ref {
                        for dy in -1isize..=1 {
                            let sy_i = cy_i + dy;
                            if sy_i < 0 || sy_i >= h as isize {
                                continue;
                            }
                            let fdy = sy_i as f32 - cy;
                            let row_c = m_yy * fdy * fdy;
                            let row_l = m_2xy * fdy;
                            for dx in -1isize..=1 {
                                let sx_i = cx_i + dx;
                                if sx_i < 0 || sx_i >= w as isize {
                                    continue;
                                }
                                let fdx = sx_i as f32 - cx;
                                let u = fdx * (m_xx * fdx + row_l) + row_c;
                                if u > 0.489003 {
                                    continue;
                                }
                                let ph = ((sy_i as usize & 1) << 1) | (sx_i as usize & 1);
                                let raw = lin[sy_i as usize * w + sx_i as usize];
                                // Reference frame never applies self-ghost rejection (matches GPU sr2x_gather_aniso_mono).
                                let w_k = fast_exp_neg8u(u) * inv_ref_var4[ph];
                                acc4[ph] += w_k * raw;
                                wsum4[ph] += w_k;
                            }
                        }
                    } else if is_short {
                        let inv_r = 1.0 / *ratio;
                        for dy in -1isize..=1 {
                            let sy_i = cy_i + dy;
                            if sy_i < 0 || sy_i >= h as isize {
                                continue;
                            }
                            let fdy = sy_i as f32 - cy;
                            let row_c = m_yy * fdy * fdy;
                            let row_l = m_2xy * fdy;
                            for dx in -1isize..=1 {
                                let sx_i = cx_i + dx;
                                if sx_i < 0 || sx_i >= w as isize {
                                    continue;
                                }
                                let fdx = sx_i as f32 - cx;
                                let u = fdx * (m_xx * fdx + row_l) + row_c;
                                if u > 0.489003 {
                                    continue;
                                }
                                let ph = ((sy_i as usize & 1) << 1) | (sx_i as usize & 1);
                                if ref_raw4[ph] <= 0.72 {
                                    continue;
                                }
                                let raw_s = lin[sy_i as usize * w + sx_i as usize];
                                if raw_s > 0.96 {
                                    continue;
                                }
                                let raw = raw_s * inv_r;
                                let var_s = ((ns[ph] * raw_s.max(0.0) + no[ph]) * *inv_r2).max(floor_raw4[ph]);
                                let hl_w = smoothstep(0.72, 0.96, ref_raw4[ph]);
                                let w_k = fast_exp_neg8u(u) * hl_w / var_s;
                                acc4[ph] += w_k * raw;
                                wsum4[ph] += w_k;
                            }
                        }
                    } else {
                        let mut inv_var4 = [0.0f32; 4];
                        let mut inv_gden4 = [0.0f32; 4];
                        for ph in 0..4 {
                            let rp = ref_raw4[ph].max(0.0);
                            let v = ((ns[ph] * rp * *ratio + no[ph]) * *inv_r2).max(floor_raw4[ph]);
                            let var_diff = v + ref_var4[ph];
                            inv_var4[ph] = 1.0 / v;
                            inv_gden4[ph] = 1.0 / (var_diff * 6.0 + ls2_inv_g2_4[ph] + 4.0e-6 * inv_g2_4[ph]);
                        }
                        let raw_clip = 0.96 / *ratio;
                        let mut z2_sum = 0.0f32;
                        let mut z2_cnt = 0.0f32;
                        for dy in -1isize..=1 {
                            let sy_i = cy_i + dy;
                            if sy_i < 0 || sy_i >= h as isize {
                                continue;
                            }
                            for dx in -1isize..=1 {
                                let sx_i = cx_i + dx;
                                if sx_i < 0 || sx_i >= w as isize {
                                    continue;
                                }
                                let ph = ((sy_i as usize & 1) << 1) | (sx_i as usize & 1);
                                if ref_raw4[ph] > raw_clip {
                                    continue;
                                }
                                let raw = lin[sy_i as usize * w + sx_i as usize] / *ratio;
                                if raw > raw_clip {
                                    continue;
                                }
                                let rd = raw - ref_raw4[ph];
                                z2_sum += (rd * rd) * inv_gden4[ph];
                                z2_cnt += 1.0;
                            }
                        }
                        if z2_cnt > 0.0 {
                            let z2_quad = 0.85 * (z2_sum / z2_cnt);
                            for dy in -1isize..=1 {
                                let sy_i = cy_i + dy;
                                if sy_i < 0 || sy_i >= h as isize {
                                    continue;
                                }
                                let fdy = sy_i as f32 - cy;
                                let row_c = m_yy * fdy * fdy;
                                let row_l = m_2xy * fdy;
                                for dx in -1isize..=1 {
                                    let sx_i = cx_i + dx;
                                    if sx_i < 0 || sx_i >= w as isize {
                                        continue;
                                    }
                                    let fdx = sx_i as f32 - cx;
                                    let u = fdx * (m_xx * fdx + row_l) + row_c;
                                    if u > 0.489003 {
                                        continue;
                                    }
                                    let ph = ((sy_i as usize & 1) << 1) | (sx_i as usize & 1);
                                    if ref_raw4[ph] > raw_clip {
                                        continue;
                                    }
                                    let raw = lin[sy_i as usize * w + sx_i as usize] / *ratio;
                                    if raw > raw_clip {
                                        continue;
                                    }
                                    let rd = raw - ref_raw4[ph];
                                    let z2 = (rd * rd) * inv_gden4[ph];
                                    let w_k = (fast_exp_neg8u(u) * inv_var4[ph]) / (1.0 + z2.max(z2_quad));
                                    acc4[ph] += w_k * raw;
                                    wsum4[ph] += w_k;
                                }
                            }
                        }
                    }
                }

                let mut eff_n = [0.0f32; 3];
                let mut acc = [0.0f32; 3];
                let mut wsum = [0.0f32; 3];
                for ph in 0..4 {
                    let eff_ph = wsum4[ph] / inv_ref_var4[ph].max(1e-6);
                    let ch = cfa.color_at((ph & 1) as u32, (ph >> 1) as u32) as usize;
                    acc[ch] += acc4[ph] * inv_g_lw4[ph];
                    wsum[ch] += wsum4[ph] * inv_g2_4[ph];
                    eff_n[ch] += eff_ph;
                }
                let g_out = if wsum[1] > 1e-7 { acc[1] / wsum[1] } else { ref_c[1] };
                let mut r_out = if wsum[0] > 1e-7 { acc[0] / wsum[0] } else { ref_c[0] };
                let mut b_out = if wsum[2] > 1e-7 { acc[2] / wsum[2] } else { ref_c[2] };
                if eff_n[1] > 0.25 {
                    if eff_n[0] < rb_floor {
                        let a_r = (eff_n[0] * inv_rb_floor).clamp(0.0, 1.0);
                        let g_r = (g_out + (ref_c[0] - ref_c[1])).max(0.0);
                        r_out = g_r + (r_out - g_r) * a_r;
                    }
                    if eff_n[2] < rb_floor {
                        let a_b = (eff_n[2] * inv_rb_floor).clamp(0.0, 1.0);
                        let g_b = (g_out + (ref_c[2] - ref_c[1])).max(0.0);
                        b_out = g_b + (b_out - g_b) * a_b;
                    }
                }
                let mut p = [r_out, g_out, b_out];

                // Single calibrated coverage confidence q_cov (removes double R/B Bayer pitch penalty!).
                let mut aux_val = smoothstep(0.20, 0.70, eff_n[0].min(eff_n[2]))
                    * smoothstep(0.40, 1.20, eff_n[1]);

                if let Some(sat) = ref_sat_mask {
                    if sat.len() >= w * h {
                        let c0 = cfa.color_at(ix0 as u32, iy0 as u32);
                        let s_own = sat[iy0 * w + ix0];
                        let mut s_r = if c0 == 0 { s_own } else { 0.0 };
                        let mut s_g = if c0 == 1 { s_own } else { 0.0 };
                        let mut s_b = if c0 == 2 { s_own } else { 0.0 };
                        for dy in -1isize..=1 {
                            let sy = (iy0 as isize + dy).clamp(0, h as isize - 1) as usize;
                            for dx in -1isize..=1 {
                                let sx = (ix0 as isize + dx).clamp(0, w as isize - 1) as usize;
                                let sm = sat[sy * w + sx];
                                if sm > 1e-4 {
                                    let nc = cfa.color_at(sx as u32, sy as u32);
                                    if nc != c0 {
                                        if nc == 0 {
                                            s_r = s_r.max(sm);
                                        } else if nc == 1 {
                                            s_g = s_g.max(sm);
                                        } else {
                                            s_b = s_b.max(sm);
                                        }
                                    }
                                }
                            }
                        }
                        let conf = s_r.max(s_g).max(s_b);
                        if conf > 1e-4 {
                            aux_val = MONO_AUX_INVALID;
                            let peak = p[0].max(p[1]).max(p[2]);
                            let _ = (rim_grid, inv_w, inv_h);
                            let (g_hi, g_lo, s_lo) = if p[0] >= p[2] { (p[0], p[2], s_b) } else { (p[2], p[0], s_r) };
                            let w_lo = (1.0 - s_lo).clamp(0.0, 1.0);
                            let g_from_rb = (g_hi + w_lo * g_lo) / (1.0 + w_lo);
                            let est_g0 = p[1].max(g_from_rb * s_g + p[1] * (1.0 - s_g));
                            let est_r = p[0].max(est_g0 * s_r + p[0] * (1.0 - s_r));
                            let est_b = p[2].max(est_g0 * s_b + p[2] * (1.0 - s_b));
                            let est_g = est_g0;
                            let rec_peak = est_r.max(est_g).max(est_b).max(peak);
                            let rec_min = est_r.min(est_g).min(est_b).max(0.0);
                            let min_clip = s_r.min(s_g).min(s_b);
                            let mid_clip = (s_r + s_g + s_b - min_clip - conf).clamp(0.0, 1.0);
                            let w_all = (min_clip * min_clip).clamp(0.0, 1.0);
                            let nt_min = ((rec_min - 0.35) / 0.30).clamp(0.0, 1.0);
                            let w_mid = (0.55 * mid_clip * mid_clip * (nt_min * nt_min * (3.0 - 2.0 * nt_min))).clamp(0.0, 0.55);
                            let neutral_cap = rec_peak.min(rec_min * 1.22);
                            let rec = [
                                (est_r + (rec_peak - est_r) * w_all).max(est_r + (neutral_cap - est_r).max(0.0) * (w_mid * s_r)),
                                (est_g + (rec_peak - est_g) * w_all).max(est_g + (neutral_cap - est_g).max(0.0) * (w_mid * s_g)),
                                (est_b + (rec_peak - est_b) * w_all).max(est_b + (neutral_cap - est_b).max(0.0) * (w_mid * s_b)),
                            ];
                            p = [
                                p[0] + (rec[0] - p[0]) * conf,
                                p[1] + (rec[1] - p[1]) * conf,
                                p[2] + (rec[2] - p[2]) * conf,
                            ];
                            let sg_t = ((s_g - 0.15) / 0.50).clamp(0.0, 1.0);
                            let hi_t = ((p[1] - 0.55) / 0.30).clamp(0.0, 1.0);
                            let w_hi_g = (sg_t * sg_t * (3.0 - 2.0 * sg_t)) * (hi_t * hi_t * (3.0 - 2.0 * hi_t));
                            if w_hi_g > 1e-4 {
                                let rb_min = p[0].min(p[2]);
                                if rb_min > p[1] {
                                    p[1] += (rb_min - p[1]) * (w_hi_g * 0.85);
                                }
                            }
                        }
                    }
                }

                rgb_row[ox] = p;
                aux_row[ox] = aux_val;
            }
        });

    (out_rgb, out_aux, ow as u32, oh as u32)
}
