//! SOTA Chromaticity-Preserving Viewfinder ADRC & Edge-Aware 2D Bilateral-Grid LTM (`adrc.rs`).
//!
//! Architecture (Apple Photonic Engine / Google HDR+ / Spectra IPE):
//! - Strictly decouples **Stage A: Chromaticity-Preserving Dynamic Range Compression** in
//!   scene-linear light (`adrc_lut` + optional 2D `BilateralLtmGrid`) from **Stage B: Per-Channel
//!   ISP Display Transfer (`HAL_TM`)** in display-referred space.
//! - Uses a strictly-monotonic 65-pt `sqrt`-spaced `adrc_lut` fitted via weighted PAVA + gentle
//!   log-gain smoothing + Fritsch-Carlson monotone PCHIP + bounded linear black-floor toe +
//!   slope-1.0 HDR specular continuation (`x > 1.0`).
//! - Never silently drops Spectra's per-channel `HAL_TM` to sRGB OETF on indoor/LTM scenes,
//!   eliminating the -41% chroma collapse exposed by Hasselblad HNCS and Leica M9 Color.
//! - Runs a 1-pass fixed-point Jensen residual refinement over a `32×24` subsampled linear RGB
//!   grid (`< 0.08 ms` CPU) to eliminate colorful-scene Jensen bias, and builds a full-frame
//!   `16×12×8` (6 KiB) Bilateral LTM Grid (`< 0.15 ms` CPU) with zero GPU stripe seams.

use crate::ccm::{
    mat3_inv, mat3_mul, mat3_vec, DISPLAY_P3_TO_SRGB_LINEAR, SRGB_TO_DISPLAY_P3_LINEAR,
};
use crate::drt::{
    apply_drt_linear_for_space, apply_hal_tonemap_per_channel,
    apply_hal_tonemap_per_channel_ext_srgb_to_p3_oetf, apply_standard_hal_linear_for_space,
    eval_hal_tonemap_sqrt65, linear_to_oetf, lum_weights, oetf_to_linear,
    prepare_hal_tonemap_sqrt65,
};
use cam_core::{DrtMode, FrameRadiometry, OutputColorSpace, RawFormat};
use rayon::prelude::*;

pub const LTM_W: usize = 32;
pub const LTM_H: usize = 24;
pub const LTM_Z: usize = 8;
pub const LTM_LEN: usize = LTM_W * LTM_H * LTM_Z; // 6,144 voxels (24 KiB base + 24 KiB spatial_gain = 48 KiB storage)
pub const VF_LTM_W: usize = 16;
pub const VF_LTM_H: usize = 12;
pub const VF_LTM_LEN: usize = VF_LTM_W * VF_LTM_H; // 192 f32 (Android 16x12 VF grid)
pub const LTM_LOG2_MIN: f32 = -10.0;
pub const LTM_LOG2_SPAN: f32 = 13.0; // [-10.0, +3.0] — covers full 8.0x HDR highlight range without ceiling clipping!
pub const ADRC_MAX_SHADOW_GAIN: f32 = 24.0;

/// Full-frame `16×12` edge-aware 2D Viewfinder Spatial LTM Gain Map (768 B, zero GPU stripe seams).
/// Captures Spectra ISP's 2D spatial illumination redistribution (lifting backlit shadow regions
/// while holding back overhead-lit surfaces) gated by Pearson spatial correlation (`r in 0.72..0.88`)
/// and smooth black-floor + HDR-highlight protection so true blacks stay locked at `0.0` and
/// specular HDR headroom stays 100% untouched.
#[derive(Debug, Clone)]
pub struct VfSpatialLtmGrid {
    /// Multiplicative scene-linear spatial gain `[0.68, 1.45]` indexed as `y * 16 + x`.
    pub gain_16x12: [f32; VF_LTM_LEN],
    /// Effective blend strength `[0.0, 0.78]` (correlation-gated; `0.0` = disabled).
    pub strength: f32,
    /// Measured Pearson spatial correlation `r in [-1, 1]` between RAW and viewfinder grids.
    pub correlation: f32,
}

impl Default for VfSpatialLtmGrid {
    fn default() -> Self {
        Self {
            gain_16x12: [1.0; VF_LTM_LEN],
            strength: 0.0,
            correlation: 0.0,
        }
    }
}

impl VfSpatialLtmGrid {
    /// Builds a correlation-gated, edge-aware `16×12` spatial LTM gain map comparing our `64×48`
    /// linear RAW luminance grid (after global 1D `adrc_fit`) against the live viewfinder's
    /// `16×12` pre-LUT Display P3 OETF grid in RAW sensor-crop orientation (`< 0.04 ms` CPU).
    pub fn build(
        raw_y_grid_64x48: &[f32],
        vf_oetf_16x12: &[f32],
        fit: &AdrcFit,
        drt_mode: DrtMode,
        base_hal: Option<&[f32; 65]>,
        space: OutputColorSpace,
    ) -> Self {
        if raw_y_grid_64x48.len() != 64 * 48 || vf_oetf_16x12.len() != VF_LTM_LEN {
            return Self::default();
        }
        if !vf_oetf_16x12.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
            return Self::default();
        }
        let mut raw_lin = [0.0f32; VF_LTM_LEN];
        let mut pred_oetf = [0.0f32; VF_LTM_LEN];
        let mut sum_p = 0.0f64;
        let mut sum_v = 0.0f64;
        for cy in 0..VF_LTM_H {
            for cx in 0..VF_LTM_W {
                let mut acc_raw = 0.0f32;
                let mut acc_disp_lin = 0.0f32;
                for dy in 0..4 {
                    let row = (cy * 4 + dy) * 64 + cx * 4;
                    for dx in 0..4 {
                        let yv = raw_y_grid_64x48[row + dx].max(0.0);
                        acc_raw += yv;
                        // Apply ADRC + target curve PER SUBPIXEL before averaging display-linear
                        // (exact Jensen-free match to GlZeroCopyPreview.kt's cellSum[idx] += yDrv!).
                        let xa = eval_adrc_lut(yv, &fit.adrc_lut);
                        let sub_oetf = eval_adrc_target_gray(xa, drt_mode, base_hal, space);
                        acc_disp_lin += oetf_to_linear(sub_oetf, space);
                    }
                }
                let r_lin = (acc_raw * (1.0 / 16.0)).max(0.0);
                let idx = cy * VF_LTM_W + cx;
                raw_lin[idx] = r_lin;
                let p = linear_to_oetf((acc_disp_lin * (1.0 / 16.0)).clamp(0.0, 1.0), space);
                pred_oetf[idx] = p;
                sum_p += p as f64;
                sum_v += vf_oetf_16x12[idx] as f64;
            }
        }
        let n = VF_LTM_LEN as f64;
        let mean_p = sum_p / n;
        let mean_v = sum_v / n;
        let (mut cov, mut var_p, mut var_v) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..VF_LTM_LEN {
            let dp = pred_oetf[i] as f64 - mean_p;
            let dv = vf_oetf_16x12[i] as f64 - mean_v;
            cov += dp * dv;
            var_p += dp * dp;
            var_v += dv * dv;
        }
        let std_p = (var_p / n).sqrt();
        let std_v = (var_v / n).sqrt();
        if std_p < 0.008 || std_v < 0.008 {
            return Self::default();
        }
        let r = (cov / (var_p * var_v).sqrt().max(1e-12)).clamp(-1.0, 1.0) as f32;
        if std_p < 0.03 || std_v < 0.03 {
            return Self {
                correlation: r,
                ..Self::default()
            };
        }
        // Genuine backlit 2D LTM intentionally redistributes regional illumination (lowering r to
        // ~0.82..0.92), whereas camera whip or orientation mismatch drops r below ~0.65.
        let corr_w = ((r - 0.72) / 0.16).clamp(0.0, 1.0);
        if corr_w <= 1e-3 {
            return Self {
                correlation: r,
                ..Self::default()
            };
        }

        let mut log_g = [0.0f32; VF_LTM_LEN];
        let mut weights = [0.0f32; VF_LTM_LEN];
        let mut raw_log = [0.0f32; VF_LTM_LEN];
        let mut sum_w = 0.0f32;
        let mut sum_wlg = 0.0f32;
        for i in 0..VF_LTM_LEN {
            // Invert Jensen-consistent `pred_oetf[i]` so high-contrast cells (e.g. bright icons on
            // dark screen) never inject false spatial LTM halos into `log_g`.
            let y_adrc = invert_adrc_target_gray(pred_oetf[i], drt_mode, base_hal, space).max(1e-5);
            raw_log[i] = raw_lin[i].max(1e-4).log2();
            let vf_v = vf_oetf_16x12[i].clamp(0.0, 1.0);
            let w_dark = ((y_adrc - 0.006) / 0.012).clamp(0.0, 1.0)
                * ((vf_v - 0.04) / 0.05).clamp(0.0, 1.0);
            // AgX/OpenDrt compress highlights asymptotically near ~0.86-0.90 OETF; lower cutoff to 0.83
            // so inverting bright viewfinder cells never injects spurious spatial-LTM highlight gain!
            let hi_cut = if drt_mode == DrtMode::Standard { 0.94f32 } else { 0.83f32 };
            let w_hi = ((hi_cut - vf_v) / 0.08).clamp(0.0, 1.0);
            let w = w_dark * w_hi;
            if w > 1e-3 {
                let y_vf = invert_adrc_target_gray(vf_v, drt_mode, base_hal, space).max(1e-5);
                let lg = (y_vf / y_adrc).log2().clamp(-0.60, 0.60);
                log_g[i] = lg;
                weights[i] = w;
                sum_w += w;
                sum_wlg += w * lg;
            }
        }
        if sum_w < 16.0 {
            return Self {
                correlation: r,
                ..Self::default()
            };
        }
        let mean_lg = sum_wlg / sum_w;
        for i in 0..VF_LTM_LEN {
            if weights[i] > 1e-3 {
                log_g[i] = (log_g[i] - mean_lg).clamp(-0.60, 0.60);
            }
        }

        // Two edge-aware 3x3 bilateral diffusion passes guided by raw_log (sigma = 1.6 stops)
        // to smoothly fill dark/clipped cells and prevent cross-edge bright->dark halos.
        let inv_2s2 = 1.0f32 / (2.0 * 1.6 * 1.6);
        let k3 = [1.0f32, 2.0, 1.0];
        for _ in 0..2 {
            let mut next_lg = [0.0f32; VF_LTM_LEN];
            let mut next_w = [0.0f32; VF_LTM_LEN];
            for y in 0..VF_LTM_H {
                for x in 0..VF_LTM_W {
                    let c_idx = y * VF_LTM_W + x;
                    let lc = raw_log[c_idx];
                    let mut num = 0.0f32;
                    let mut den = 0.0f32;
                    let mut ksum = 0.0f32;
                    for dy in -1i32..=1 {
                        let yy = (y as i32 + dy).clamp(0, VF_LTM_H as i32 - 1) as usize;
                        let ky = k3[(dy + 1) as usize];
                        for dx in -1i32..=1 {
                            let xx = (x as i32 + dx).clamp(0, VF_LTM_W as i32 - 1) as usize;
                            let q_idx = yy * VF_LTM_W + xx;
                            let dl = raw_log[q_idx] - lc;
                            let kr = (-dl * dl * inv_2s2).exp();
                            let kw = ky * k3[(dx + 1) as usize] * kr;
                            ksum += kw;
                            let wq = kw * weights[q_idx];
                            num += wq * log_g[q_idx];
                            den += wq;
                        }
                    }
                    if den > 1e-4 {
                        next_lg[c_idx] = (num / den).clamp(-0.56, 0.56);
                        next_w[c_idx] = (den / ksum.max(1e-4)).clamp(0.0, 1.0);
                    }
                }
            }
            log_g = next_lg;
            weights = next_w;
        }

        // Final zero-mean re-centering so global median exposure stays anchored to adrc_lut.
        let (mut sw2, mut slg2) = (0.0f32, 0.0f32);
        for i in 0..VF_LTM_LEN {
            sw2 += weights[i];
            slg2 += weights[i] * log_g[i];
        }
        let bias = if sw2 > 1e-4 { slg2 / sw2 } else { 0.0 };
        let mut gain_16x12 = [1.0f32; VF_LTM_LEN];
        let mut max_dev = 0.0f32;
        for i in 0..VF_LTM_LEN {
            let g = if weights[i] > 1e-3 {
                (log_g[i] - bias).clamp(-0.56, 0.56).exp2().clamp(0.68, 1.45)
            } else {
                1.0
            };
            gain_16x12[i] = g;
            max_dev = max_dev.max((g - 1.0).abs());
        }
        if max_dev < 0.04 {
            return Self {
                gain_16x12: [1.0; VF_LTM_LEN],
                strength: 0.0,
                correlation: r,
            };
        }
        Self {
            gain_16x12,
            strength: (0.78 * corr_w).clamp(0.0, 0.78),
            correlation: r,
        }
    }

    /// Bilinear lookup of the `16×12` spatial LTM gain at normalized `(u, v) in [0, 1]^2`.
    /// Matches WGSL `sample_vf_spatial_gain` bit-for-bit.
    #[inline]
    pub fn sample_gain(&self, u: f32, v: f32) -> f32 {
        let fx = u.clamp(0.0, 1.0) * (VF_LTM_W - 1) as f32;
        let fy = v.clamp(0.0, 1.0) * (VF_LTM_H - 1) as f32;
        let x0 = (fx.floor() as usize).min(VF_LTM_W - 1);
        let y0 = (fy.floor() as usize).min(VF_LTM_H - 1);
        let x1 = (x0 + 1).min(VF_LTM_W - 1);
        let y1 = (y0 + 1).min(VF_LTM_H - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = self.gain_16x12[y0 * VF_LTM_W + x0];
        let c10 = self.gain_16x12[y0 * VF_LTM_W + x1];
        let c01 = self.gain_16x12[y1 * VF_LTM_W + x0];
        let c11 = self.gain_16x12[y1 * VF_LTM_W + x1];
        let c0 = c00 + (c10 - c00) * tx;
        let c1 = c01 + (c11 - c01) * tx;
        c0 + (c1 - c0) * ty
    }

    /// Packs `gain_16x12` into `[[f32; 4]; 48]` uniform blocks (`768 B`).
    pub fn pack_vec4(&self) -> [[f32; 4]; 48] {
        let mut out = [[1.0f32; 4]; 48];
        for (i, &v) in self.gain_16x12.iter().enumerate() {
            out[i >> 2][i & 3] = v;
        }
        out
    }
}

/// Shared CPU + GPU effective `BilateralLtmGrid` strength: smoothly damps ADRC local-contrast
/// restoration when `VfSpatialLtmGrid` is already redistributing 2D macro illumination.
#[inline]
pub fn effective_ltm_strength(fit: &AdrcFit, vf_spatial: &VfSpatialLtmGrid) -> f32 {
    let base = BilateralLtmGrid::auto_strength_for_adrc(fit);
    if vf_spatial.strength > 1e-4 {
        base * (1.0 - 0.55 * vf_spatial.strength).max(0.25)
    } else {
        base
    }
}

/// Shared CPU + GPU edge-aware bilateral meso-contrast strength (`±48..96 px`, via `BilateralLtmGrid`),
/// strictly proportional to `recipe.local_contrast` (`0.0` when disabled so offline/test colorimetry
/// stays 100% untouched).
#[inline]
pub fn effective_meso_strength(local_contrast: f32, has_raw_stats: bool) -> f32 {
    if !has_raw_stats || !local_contrast.is_finite() || local_contrast <= 1e-4 {
        return 0.0;
    }
    (local_contrast * 0.35).clamp(0.0, 0.16)
}

/// Zero-allocation tie-safe Spearman rank correlation over 192 (`16×12`) cells (`< 0.015 ms`).
/// Strictly invariant to any monotonic nonlinear ADRC/LOFIC/HAL_TM tone compression while still
/// rejecting camera whip, orientation flip, or FOV mismatch cleanly.
fn spearman_rank_corr_192(a: &[f64; VF_LTM_LEN], b: &[f64; VF_LTM_LEN]) -> f64 {
    fn compute_ranks(vals: &[f64; VF_LTM_LEN]) -> [f64; VF_LTM_LEN] {
        let mut order = [0usize; VF_LTM_LEN];
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
        let mut ranks = [0.0f64; VF_LTM_LEN];
        let mut i = 0usize;
        while i < VF_LTM_LEN {
            let mut j = i + 1;
            let v0 = vals[order[i]];
            while j < VF_LTM_LEN && (vals[order[j]] - v0).abs() <= 1e-12 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + j - 1) as f64);
            for k in i..j {
                ranks[order[k]] = avg_rank;
            }
            i = j;
        }
        ranks
    }
    let ra = compute_ranks(a);
    let rb = compute_ranks(b);
    let nf = VF_LTM_LEN as f64;
    let mean = 0.5 * ((VF_LTM_LEN - 1) as f64);
    let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..VF_LTM_LEN {
        let da = ra[i] - mean;
        let db = rb[i] - mean;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if denom <= 1e-12 || (va / nf).sqrt() < 1e-3 || (vb / nf).sqrt() < 1e-3 {
        return 0.0;
    }
    (cov / denom).clamp(-1.0, 1.0)
}

/// Closed-form Tikhonov-regularized IRLS `3×3` linear color transfer matrix `M_sync` in Display P3
/// linear space bridging still-RAW linear RGB (`raw_rgb_16x12`) to the live viewfinder's pre-LUT
/// Display P3 RGB (`vf_rgb_oetf_16x12`, 576 floats).
///
/// First-principles properties:
/// - **Strictly orthogonal to exposure/LTM**: normalizes every cell to unit luminance (`P3_LUM = 1.0`)
///   before solving so `M_sync` learns ONLY chromaticity/WB-tint/hue/saturation (including Spectra
///   IPE's closed-source downstream 3D-LUT/SCE) and NEVER fights ADRC/LTM over brightness.
/// - **Exact inverse of `HAL_TM`**: requires Spectra's `HAL_TM` and inverts it per-channel in the
///   preview's true working space (`SRGB` vs `DisplayP3`) so `M_sync` folds straight into
///   `CCM_final = M_sync * CCM_base` at **0.0 ms GPU overhead and 0 extra uniforms**.
/// - **Scale-invariant Tikhonov prior (`λ = 0.035 * sum_w`) + neutral white-point prior when scene
///   lacks gray patches + 1-pass Huber IRLS + correlation gate (`r ∈ 0.76..0.90`) + matrix invariants**:
///   prevents dominant-hue scenes (red flower / sunset / wood wall) from tinting neutral whites,
///   locks unexcited axes to identity on monochrome walls, and rejects camera whip.
/// Closed-form Tikhonov-regularized IRLS `3×3` linear color transfer matrix `M_sync` in Display P3
/// linear space bridging still-RAW linear RGB (`raw_rgb_16x12`) to the live viewfinder's pre-LUT
/// Display P3 RGB (`vf_rgb_oetf_16x12`, 576 floats), with Jensen-unbiased intra-cell homogeneity
/// gating (`raw_y_grid_64x48`), midtone-safe linear chromaticity window `[0.14, 0.82]`, and
/// exact white-point + luminance-preserving volume-conserving determinant regularization.
#[allow(clippy::too_many_arguments)]
pub fn solve_vf_color_sync_matrix_v2(
    raw_rgb_16x12: &[[f32; 3]],
    vf_rgb_oetf_16x12: &[f32],
    vf_hal: Option<&[f32; 65]>,
    preview_space: OutputColorSpace,
    raw_y_grid_64x48: Option<&[f32]>,
    drt_mode: DrtMode,
) -> Option<([[f32; 3]; 3], f32)> {
    let tm = vf_hal?;
    if raw_rgb_16x12.len() != VF_LTM_LEN || vf_rgb_oetf_16x12.len() != VF_LTM_LEN * 3 {
        return None;
    }
    if !vf_rgb_oetf_16x12.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
        return None;
    }
    let lw = lum_weights(OutputColorSpace::DisplayP3);
    let lw64 = [lw[0] as f64, lw[1] as f64, lw[2] as f64];

    // 1. Check spatial luminance correlation first (rejects rapid camera whip / orientation mismatch).
    let mut raw_y = [0.0f64; VF_LTM_LEN];
    let mut vf_y = [0.0f64; VF_LTM_LEN];
    let (mut sum_r, mut sum_v) = (0.0f64, 0.0f64);
    for i in 0..VF_LTM_LEN {
        let xr = raw_rgb_16x12[i];
        let yr = (lw[0] * xr[0] + lw[1] * xr[1] + lw[2] * xr[2]).max(0.0);
        let ry_oetf = linear_to_oetf(yr.min(1.0), OutputColorSpace::DisplayP3) as f64;
        let o3 = i * 3;
        let vr = oetf_to_linear(vf_rgb_oetf_16x12[o3], OutputColorSpace::DisplayP3);
        let vg = oetf_to_linear(vf_rgb_oetf_16x12[o3 + 1], OutputColorSpace::DisplayP3);
        let vb = oetf_to_linear(vf_rgb_oetf_16x12[o3 + 2], OutputColorSpace::DisplayP3);
        let vy_oetf = linear_to_oetf((lw[0] * vr + lw[1] * vg + lw[2] * vb).clamp(0.0, 1.0), OutputColorSpace::DisplayP3) as f64;
        raw_y[i] = ry_oetf;
        vf_y[i] = vy_oetf;
        sum_r += ry_oetf;
        sum_v += vy_oetf;
    }
    let n = VF_LTM_LEN as f64;
    let mean_r = sum_r / n;
    let mean_v = sum_v / n;
    let (mut cov, mut var_r, mut var_v) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..VF_LTM_LEN {
        let dr = raw_y[i] - mean_r;
        let dv = vf_y[i] - mean_v;
        cov += dr * dv;
        var_r += dr * dr;
        var_v += dv * dv;
    }
    let corr = if (var_r / n).sqrt() >= 0.02 && (var_v / n).sqrt() >= 0.02 {
        let pearson = (cov / (var_r * var_v).sqrt().max(1e-12)).clamp(-1.0, 1.0);
        let spearman = spearman_rank_corr_192(&raw_y, &vf_y);
        pearson.max(spearman) as f32
    } else {
        0.90f32
    };
    let corr_w = ((corr - 0.76) / 0.14).clamp(0.0, 1.0);
    if corr_w <= 1e-3 {
        return None;
    }

    let invert_hal_ch = |oetf_v: f32, tm: &[f32; 65]| -> f32 {
        let tgt = oetf_v.clamp(0.0, 0.998);
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if eval_hal_tonemap_sqrt65(mid, tm) < tgt {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    // 2. Build unit-luminance normalized pairs across homogeneous midtone cells (eliminates
    // concave-curve Jensen averaging bias & Spectra shadow/highlight desaturation leakage).
    let has_y_grid = raw_y_grid_64x48.is_some_and(|g| g.len() == 64 * 48);
    let mut xs = Vec::with_capacity(VF_LTM_LEN);
    let mut ts = Vec::with_capacity(VF_LTM_LEN);
    let mut ws = Vec::with_capacity(VF_LTM_LEN);
    let mut is_neut = Vec::with_capacity(VF_LTM_LEN);

    for i in 0..VF_LTM_LEN {
        let o3 = i * 3;
        let vf_o = [
            vf_rgb_oetf_16x12[o3],
            vf_rgb_oetf_16x12[o3 + 1],
            vf_rgb_oetf_16x12[o3 + 2],
        ];
        let vf_min = vf_o[0].min(vf_o[1]).min(vf_o[2]);
        let vf_max = vf_o[0].max(vf_o[1]).max(vf_o[2]);
        // Keep Spectra ISP's chroma-linear window [0.14, 0.91] (includes light-gray keycaps &
        // bright neutral walls while rejecting hard-clipped highlights above 0.91).
        if vf_min < 0.14 || vf_max > 0.91 {
            continue;
        }
        let w_hom = if has_y_grid {
            let yg = raw_y_grid_64x48.unwrap();
            let cy = i / VF_LTM_W;
            let cx = i % VF_LTM_W;
            let mut logs = [0.0f32; 16];
            let mut mean_l = 0.0f32;
            let mut k = 0usize;
            for dy in 0..4 {
                let row = (cy * 4 + dy) * 64 + cx * 4;
                for dx in 0..4 {
                    let lv = yg[row + dx].max(1e-4).log2();
                    logs[k] = lv;
                    mean_l += lv;
                    k += 1;
                }
            }
            mean_l *= 1.0 / 16.0;
            let mut var_l = 0.0f32;
            for &lv in &logs {
                let d = lv - mean_l;
                var_l += d * d;
            }
            let sigma_log = (var_l * (1.0 / 16.0)).sqrt();
            if sigma_log > 0.55 {
                continue;
            }
            (-(sigma_log * sigma_log) / 0.12).exp()
        } else {
            1.0f32
        };

        let xr = raw_rgb_16x12[i];
        if xr[0] < 0.002 || xr[1] < 0.002 || xr[2] < 0.002 || xr[0].max(xr[1]).max(xr[2]) > 1.25 {
            continue;
        }
        let y_x = (lw64[0] * xr[0] as f64 + lw64[1] * xr[1] as f64 + lw64[2] * xr[2] as f64).max(0.0);
        if y_x < 0.006 {
            continue;
        }

        let t_lin: [f64; 3] = if preview_space == OutputColorSpace::Srgb {
            let p3_l = [
                oetf_to_linear(vf_o[0], OutputColorSpace::DisplayP3) as f64,
                oetf_to_linear(vf_o[1], OutputColorSpace::DisplayP3) as f64,
                oetf_to_linear(vf_o[2], OutputColorSpace::DisplayP3) as f64,
            ];
            let s_l = mat3_vec(DISPLAY_P3_TO_SRGB_LINEAR, p3_l);
            if s_l[0] < 0.002 || s_l[1] < 0.002 || s_l[2] < 0.002 || s_l[0] > 0.96 || s_l[1] > 0.96 || s_l[2] > 0.96 {
                continue;
            }
            let s_o = [
                linear_to_oetf(s_l[0] as f32, OutputColorSpace::Srgb),
                linear_to_oetf(s_l[1] as f32, OutputColorSpace::Srgb),
                linear_to_oetf(s_l[2] as f32, OutputColorSpace::Srgb),
            ];
            let pre_s = [
                invert_hal_ch(s_o[0], tm) as f64,
                invert_hal_ch(s_o[1], tm) as f64,
                invert_hal_ch(s_o[2], tm) as f64,
            ];
            mat3_vec(SRGB_TO_DISPLAY_P3_LINEAR, pre_s)
        } else {
            [
                invert_hal_ch(vf_o[0], tm) as f64,
                invert_hal_ch(vf_o[1], tm) as f64,
                invert_hal_ch(vf_o[2], tm) as f64,
            ]
        };

        let y_t = (lw64[0] * t_lin[0] + lw64[1] * t_lin[1] + lw64[2] * t_lin[2]).max(0.0);
        if y_t < 0.006 {
            continue;
        }
        let x_u = [xr[0] as f64 / y_x, xr[1] as f64 / y_x, xr[2] as f64 / y_x];
        let t_u = [t_lin[0] / y_t, t_lin[1] / y_t, t_lin[2] / y_t];
        let d_col = ((x_u[0] - t_u[0]).powi(2) + (x_u[1] - t_u[1]).powi(2) + (x_u[2] - t_u[2]).powi(2)).sqrt();
        if d_col > 0.65 {
            continue;
        }
        let w_mid = ((vf_min - 0.14) / 0.10).clamp(0.15, 1.0) * ((0.91 - vf_max) / 0.11).clamp(0.15, 1.0);
        let sat = ((vf_max - vf_min) / vf_max.max(1e-4)).clamp(0.0, 1.0);
        // Saturation-safe bell weight: moderate/neutral cells stay locally linear across R/G/B.
        let w_sat = 1.0 / (1.0 + 2.0 * sat * sat);
        let w_cell = (w_mid * w_sat * w_hom) as f64;
        xs.push(x_u);
        ts.push(t_u);
        ws.push(w_cell);
        is_neut.push(sat < 0.22);
    }

    if xs.len() < 12 {
        return None;
    }

    let solve_ridge = |weights: &[f64]| -> Option<[[f64; 3]; 3]> {
        let mut sum_w = 0.0f64;
        let mut w_neut = 0.0f64;
        for (k, &w) in weights.iter().enumerate() {
            sum_w += w;
            if is_neut[k] {
                w_neut += w;
            }
        }
        if sum_w < 3.0 {
            return None;
        }
        let lambda = 0.035 * sum_w;
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [[0.0f64; 3]; 3];
        for k in 0..xs.len() {
            let w = weights[k];
            let x = xs[k];
            let t = ts[k];
            for r in 0..3 {
                for c in 0..3 {
                    a[r][c] += w * x[r] * x[c];
                    b[r][c] += w * t[r] * x[c];
                }
            }
        }
        let target_neut = 0.20 * sum_w;
        if w_neut < target_neut {
            let w_prior = (target_neut - w_neut) * 2.5;
            for r in 0..3 {
                for c in 0..3 {
                    a[r][c] += w_prior;
                    b[r][c] += w_prior;
                }
            }
        }
        for d in 0..3 {
            a[d][d] += lambda;
            b[d][d] += lambda;
        }
        let a_inv = mat3_inv(a)?;
        let mut m = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] = b[r][0] * a_inv[0][c] + b[r][1] * a_inv[1][c] + b[r][2] * a_inv[2][c];
            }
        }
        Some(m)
    };

    let m0 = solve_ridge(&ws)?;
    let mut ws_irls = ws.clone();
    for k in 0..xs.len() {
        let pred = mat3_vec(m0, xs[k]);
        let err = ((pred[0] - ts[k][0]).powi(2) + (pred[1] - ts[k][1]).powi(2) + (pred[2] - ts[k][2]).powi(2)).sqrt();
        if err > 0.06 {
            ws_irls[k] *= 0.06 / err;
        }
    }
    let m1 = solve_ridge(&ws_irls).unwrap_or(m0);

    let (mut err_id, mut err_m) = (0.0f64, 0.0f64);
    for k in 0..xs.len() {
        let w = ws_irls[k];
        let d0 = (xs[k][0] - ts[k][0]).powi(2) + (xs[k][1] - ts[k][1]).powi(2) + (xs[k][2] - ts[k][2]).powi(2);
        let p = mat3_vec(m1, xs[k]);
        let d1 = (p[0] - ts[k][0]).powi(2) + (p[1] - ts[k][1]).powi(2) + (p[2] - ts[k][2]).powi(2);
        err_id += w * d0;
        err_m += w * d1;
    }
    if err_m >= err_id * 0.97 {
        return None;
    }

    let det3 = |m: [[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let det = det3(m1);
    if !det.is_finite() || !(0.85..=1.18).contains(&det) {
        return None;
    }
    let mut max_dev = 0.0f64;
    for r in 0..3 {
        if !m1[r][r].is_finite() || !(0.86..=1.16).contains(&m1[r][r]) {
            return None;
        }
        for c in 0..3 {
            if !m1[r][c].is_finite() {
                return None;
            }
            let id = if r == c { 1.0 } else { 0.0 };
            max_dev = max_dev.max((m1[r][c] - id).abs());
        }
    }
    if max_dev > 0.30 || max_dev < 0.008 {
        return None;
    }
    let white = mat3_vec(m1, [1.0, 1.0, 1.0]);
    let w_lum = lw64[0] * white[0] + lw64[1] * white[1] + lw64[2] * white[2];
    if !w_lum.is_finite() || w_lum <= 0.5 {
        return None;
    }
    let w_rg = white[0] / white[1].max(1e-6);
    let w_bg = white[2] / white[1].max(1e-6);
    if !(0.88..=1.14).contains(&w_rg) || !(0.88..=1.14).contains(&w_bg) {
        return None;
    }

    // Smoothly blend by spatial correlation weight & normalize neutral luminance to exact 1.0!
    let cw = corr_w as f64;
    let mut m_blend = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let id = if r == c { 1.0 } else { 0.0 };
            m_blend[r][c] = id * (1.0 - cw) + m1[r][c] * cw;
        }
    }
    let wb_out = mat3_vec(m_blend, [1.0, 1.0, 1.0]);
    let wb_lum = (lw64[0] * wb_out[0] + lw64[1] * wb_out[1] + lw64[2] * wb_out[2]).max(1e-6);
    let inv_wl = 1.0 / wb_lum;
    let mut m_scaled = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m_scaled[r][c] = m_blend[r][c] * inv_wl;
        }
    }
    // Enforce strict chromatic-only luminance invariance (`w^T M_sync = w^T`) via exact rank-1
    // projection `M' = M_s + 1 * (w^T - w^T M_s)`.
    let mut m_proj = [[0.0f64; 3]; 3];
    for c in 0..3 {
        let col_lum = lw64[0] * m_scaled[0][c] + lw64[1] * m_scaled[1][c] + lw64[2] * m_scaled[2][c];
        let delta_c = lw64[c] - col_lum;
        for r in 0..3 {
            m_proj[r][c] = m_scaled[r][c] + delta_c;
        }
    }

    // Exact white-point & luminance-preserving volume-conserving regularization:
    // For `d = M_proj * 1 - 1`, `w^T d = 0`, so `M_wb = I + d * w^T` has `det(M_wb) = 1 + w^T d = 1.0`,
    // `w^T M_wb = w^T`, and `M_wb * 1 = M_proj * 1`. Blending `M(t) = M_wb + t*(M_proj - M_wb)`
    // clamps gamut-volume shrinkage without shifting white point or luminance by a single bit!
    let mut det_proj = det3(m_proj);
    if !det_proj.is_finite() || !(0.85..=1.18).contains(&det_proj) {
        return None;
    }
    let (det_lo, det_hi) = if drt_mode == DrtMode::Standard {
        (0.92f64, 1.08f64)
    } else {
        (0.95f64, 1.05f64)
    };
    if det_proj < det_lo || det_proj > det_hi {
        let wp = mat3_vec(m_proj, [1.0, 1.0, 1.0]);
        let d_wp = [wp[0] - 1.0, wp[1] - 1.0, wp[2] - 1.0];
        let mut m_wb = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                m_wb[r][c] = (if r == c { 1.0 } else { 0.0 }) + d_wp[r] * lw64[c];
            }
        }
        let target_det = det_proj.clamp(det_lo, det_hi);
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let mix_mat = |t: f64| -> [[f64; 3]; 3] {
            let mut out = [[0.0f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = m_wb[r][c] + t * (m_proj[r][c] - m_wb[r][c]);
                }
            }
            out
        };
        for _ in 0..18 {
            let mid = 0.5 * (lo + hi);
            let dm = det3(mix_mat(mid));
            if (det_proj < target_det && dm >= target_det) || (det_proj > target_det && dm <= target_det) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        m_proj = mix_mat(lo);
        det_proj = det3(m_proj);
        if !det_proj.is_finite() || !(0.88..=1.15).contains(&det_proj) {
            return None;
        }
    }
    let mut m_f32 = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m_f32[r][c] = m_proj[r][c] as f32;
        }
    }
    Some((m_f32, corr))
}

/// Backwards-compatible wrapper around `solve_vf_color_sync_matrix_v2`.
#[allow(clippy::too_many_arguments)]
pub fn solve_vf_color_sync_matrix(
    raw_rgb_16x12: &[[f32; 3]],
    vf_rgb_oetf_16x12: &[f32],
    vf_hal: Option<&[f32; 65]>,
    preview_space: OutputColorSpace,
) -> Option<([[f32; 3]; 3], f32)> {
    solve_vf_color_sync_matrix_v2(
        raw_rgb_16x12,
        vf_rgb_oetf_16x12,
        vf_hal,
        preview_space,
        None,
        DrtMode::Standard,
    )
}

/// Applies Display P3 `m_sync` cleanly to an existing `display_ccm` in either `DisplayP3` or `Srgb`.
pub fn fold_color_sync_into_ccm(
    ccm_out: [[f32; 3]; 3],
    m_sync_p3: [[f32; 3]; 3],
    space: OutputColorSpace,
) -> [[f32; 3]; 3] {
    let to64 = |m: [[f32; 3]; 3]| {
        [
            [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
            [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
            [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
        ]
    };
    let m64 = to64(m_sync_p3);
    let c64 = to64(ccm_out);
    let res = match space {
        OutputColorSpace::DisplayP3 => mat3_mul(m64, c64),
        OutputColorSpace::Srgb => {
            // Exact conjugate similarity transform: P3->sRGB * M_P3 * sRGB->P3 * CCM_sRGB
            let m_srgb = mat3_mul(DISPLAY_P3_TO_SRGB_LINEAR, mat3_mul(m64, SRGB_TO_DISPLAY_P3_LINEAR));
            mat3_mul(m_srgb, c64)
        }
    };
    [
        [res[0][0] as f32, res[0][1] as f32, res[0][2] as f32],
        [res[1][0] as f32, res[1][1] as f32, res[1][2] as f32],
        [res[2][0] as f32, res[2][1] as f32, res[2][2] as f32],
    ]
}

/// Full-frame `32×24×8` edge-aware Bilateral Grid for Local Tone Mapping (48 KiB GPU storage
/// carrying paired `[base_log_y, spatial_gain]` per voxel, zero GPU stripe seams).
/// Unifies ADRC local-contrast restoration, bilateral meso-contrast, edge-stopped `VfSpatialLtmGrid`
/// (eliminating bright-sky silhouette halos around backlit subjects), and backlit `face_rois` boost.
#[derive(Debug, Clone)]
pub struct BilateralLtmGrid {
    /// Smoothed local base `log2(Y)` indexed as `(z * LTM_H + y) * LTM_W + x` (len `LTM_LEN`).
    pub base_log_y: Vec<f32>,
    /// Edge-stopped spatial linear gain (`[0.68, 1.55]`, `1.0` neutral) unifying `VfSpatialLtmGrid`
    /// and backlit `face_rois` boost (`<= +0.45 EV`) per `(x, y, z)` luminance slice!
    pub spatial_gain: Vec<f32>,
    /// True when `spatial_gain` has non-identity modulation baked in.
    pub has_spatial_gain: bool,
    /// Local-contrast restoration blend `[0.0, 0.45]`; `0.0` disables ADRC LTM restoration.
    pub strength: f32,
    /// Edge-aware bilateral meso-contrast (`±48..96 px`) blend `[0.0, 0.24]`; `0.0` disables meso-contrast.
    pub meso_strength: f32,
    /// Luminance noise floor (`sqrt(noise_s*0.02 + noise_o)`) for SNR-damped dark-shadow gating.
    pub noise_floor_y: f32,
}

impl Default for BilateralLtmGrid {
    fn default() -> Self {
        let mut base_log_y = vec![0.0f32; LTM_LEN];
        for z in 0..LTM_Z {
            let log_v = LTM_LOG2_MIN + (z as f32 / (LTM_Z - 1) as f32) * LTM_LOG2_SPAN;
            for y in 0..LTM_H {
                for x in 0..LTM_W {
                    base_log_y[(z * LTM_H + y) * LTM_W + x] = log_v;
                }
            }
        }
        Self {
            base_log_y,
            spatial_gain: vec![1.0f32; LTM_LEN],
            has_spatial_gain: false,
            strength: 0.0,
            meso_strength: 0.0,
            noise_floor_y: 0.004,
        }
    }
}

fn bilateral_grid_blur_3d(src: &[f32], dst: &mut [f32]) {
    let mut tmp1 = vec![0.0f32; LTM_LEN];
    for z in 0..LTM_Z {
        for y in 0..LTM_H {
            let row = (z * LTM_H + y) * LTM_W;
            for x in 0..LTM_W {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(LTM_W - 1);
                tmp1[row + x] = 0.25 * src[row + xm] + 0.5 * src[row + x] + 0.25 * src[row + xp];
            }
        }
    }
    let mut tmp2 = vec![0.0f32; LTM_LEN];
    for z in 0..LTM_Z {
        for y in 0..LTM_H {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(LTM_H - 1);
            let r0 = (z * LTM_H + ym) * LTM_W;
            let r1 = (z * LTM_H + y) * LTM_W;
            let r2 = (z * LTM_H + yp) * LTM_W;
            for x in 0..LTM_W {
                tmp2[r1 + x] = 0.25 * tmp1[r0 + x] + 0.5 * tmp1[r1 + x] + 0.25 * tmp1[r2 + x];
            }
        }
    }
    for z in 0..LTM_Z {
        let zm = z.saturating_sub(1);
        let zp = (z + 1).min(LTM_Z - 1);
        for y in 0..LTM_H {
            let r0 = (zm * LTM_H + y) * LTM_W;
            let r1 = (z * LTM_H + y) * LTM_W;
            let r2 = (zp * LTM_H + y) * LTM_W;
            for x in 0..LTM_W {
                dst[r1 + x] = 0.25 * tmp2[r0 + x] + 0.5 * tmp2[r1 + x] + 0.25 * tmp2[r2 + x];
            }
        }
    }
}

impl BilateralLtmGrid {
    /// Builds a full-frame `32×24×8` Bilateral LTM Grid from a `gw×gh` grid of linear luminance drivers
    /// (`0.85*Y + 0.15*max_c`) in `< 0.15 ms` on CPU.
    pub fn build_from_grid(y_grid: &[f32], gw: usize, gh: usize) -> Self {
        if gw < 2 || gh < 2 || y_grid.len() < gw * gh {
            return Self::default();
        }
        let mut sum_val = vec![0.0f32; LTM_LEN];
        let mut sum_w = vec![0.0f32; LTM_LEN];
        let inv_gw = (LTM_W - 1) as f32 / (gw - 1) as f32;
        let inv_gh = (LTM_H - 1) as f32 / (gh - 1) as f32;
        let inv_span = (LTM_Z - 1) as f32 / LTM_LOG2_SPAN;

        for gy in 0..gh {
            let fy = gy as f32 * inv_gh;
            let y0 = (fy.floor() as usize).min(LTM_H - 1);
            let y1 = (y0 + 1).min(LTM_H - 1);
            let wy1 = fy - y0 as f32;
            let wy0 = 1.0 - wy1;
            for gx in 0..gw {
                let yv = y_grid[gy * gw + gx].max(1e-4);
                let log_y = yv.log2().clamp(LTM_LOG2_MIN, LTM_LOG2_MIN + LTM_LOG2_SPAN);
                let fx = gx as f32 * inv_gw;
                let x0 = (fx.floor() as usize).min(LTM_W - 1);
                let x1 = (x0 + 1).min(LTM_W - 1);
                let wx1 = fx - x0 as f32;
                let wx0 = 1.0 - wx1;

                let fz = ((log_y - LTM_LOG2_MIN) * inv_span).clamp(0.0, (LTM_Z - 1) as f32);
                let z0 = (fz.floor() as usize).min(LTM_Z - 1);
                let z1 = (z0 + 1).min(LTM_Z - 1);
                let wz1 = fz - z0 as f32;
                let wz0 = 1.0 - wz1;

                let xs = [(x0, wx0), (x1, wx1)];
                let ys = [(y0, wy0), (y1, wy1)];
                let zs = [(z0, wz0), (z1, wz1)];
                for &(zz, wz) in &zs {
                    for &(yy, wy) in &ys {
                        let w_yz = wy * wz;
                        let row = (zz * LTM_H + yy) * LTM_W;
                        for &(xx, wx) in &xs {
                            let w = wx * w_yz;
                            let idx = row + xx;
                            sum_val[idx] += w * log_y;
                            sum_w[idx] += w;
                        }
                    }
                }
            }
        }

        // Two separable [1, 2, 1] / 4 passes across X, Y, and Z for smooth edge-aware local base.
        let mut v_buf = vec![0.0f32; LTM_LEN];
        let mut w_buf = vec![0.0f32; LTM_LEN];
        bilateral_grid_blur_3d(&sum_val, &mut v_buf);
        bilateral_grid_blur_3d(&sum_w, &mut w_buf);
        bilateral_grid_blur_3d(&v_buf, &mut sum_val);
        bilateral_grid_blur_3d(&w_buf, &mut sum_w);

        let mut base_log_y = vec![0.0f32; LTM_LEN];
        for z in 0..LTM_Z {
            let z_center = LTM_LOG2_MIN + (z as f32 / (LTM_Z - 1) as f32) * LTM_LOG2_SPAN;
            for y in 0..LTM_H {
                let row = (z * LTM_H + y) * LTM_W;
                for x in 0..LTM_W {
                    let idx = row + x;
                    let w = sum_w[idx];
                    base_log_y[idx] = if w > 1e-4 {
                        (sum_val[idx] / w).clamp(LTM_LOG2_MIN, LTM_LOG2_MIN + LTM_LOG2_SPAN)
                    } else {
                        z_center
                    };
                }
            }
        }
        Self {
            base_log_y,
            spatial_gain: vec![1.0f32; LTM_LEN],
            has_spatial_gain: false,
            strength: 0.0,
            meso_strength: 0.0,
            noise_floor_y: 0.004,
        }
    }

    /// Folds BOTH edge-stopped `VfSpatialLtmGrid` AND subtle backlit `face_rois` LTM boost
    /// (`<= +0.45 EV`, strictly shadow/midtone gated) into the `32×24×8` `(x, y, z)` bilateral grid.
    /// Operating in `(x, y, z)` luminance slices stops dark foreground lift from bleeding across
    /// bright sky edges (zero silhouette halos!).
    pub fn bake_spatial_gains(
        &mut self,
        y_grid_64x48: &[f32],
        fit: &AdrcFit,
        vf_spatial: &VfSpatialLtmGrid,
        face_rois: &[[f32; 4]],
        digital_zoom: f32,
    ) {
        if self.spatial_gain.len() != LTM_LEN {
            self.spatial_gain = vec![1.0f32; LTM_LEN];
        } else {
            self.spatial_gain.fill(1.0);
        }
        self.has_spatial_gain = false;
        let has_grid = y_grid_64x48.len() == 64 * 48;
        let has_vf = vf_spatial.strength > 1e-4;
        let has_faces = !face_rois.is_empty() && has_grid;
        if !has_vf && !has_faces {
            return;
        }

        // 1. Edge-stopped VfSpatialLtmGrid splat-blur into (x, y, z) luminance slices:
        if has_vf && has_grid {
            let mut cell_log_y = [0.0f32; VF_LTM_LEN];
            for cy in 0..VF_LTM_H {
                for cx in 0..VF_LTM_W {
                    let mut acc = 0.0f32;
                    for dy in 0..4 {
                        let row = (cy * 4 + dy) * 64 + cx * 4;
                        acc += y_grid_64x48[row]
                            + y_grid_64x48[row + 1]
                            + y_grid_64x48[row + 2]
                            + y_grid_64x48[row + 3];
                    }
                    cell_log_y[cy * VF_LTM_W + cx] = (acc * (1.0 / 16.0)).max(1e-4).log2();
                }
            }
            let mut sum_lg = vec![0.0f32; LTM_LEN];
            let mut sum_w = vec![0.0f32; LTM_LEN];
            let inv_gw = (LTM_W - 1) as f32 / 63.0;
            let inv_gh = (LTM_H - 1) as f32 / 47.0;
            let inv_span = (LTM_Z - 1) as f32 / LTM_LOG2_SPAN;
            let inv_2s2 = 1.0f32 / (2.0 * 2.2 * 2.2);

            for gy in 0..48usize {
                let v = gy as f32 / 47.0;
                let fy = gy as f32 * inv_gh;
                let y0 = (fy.floor() as usize).min(LTM_H - 1);
                let y1 = (y0 + 1).min(LTM_H - 1);
                let wy1 = fy - y0 as f32;
                let wy0 = 1.0 - wy1;
                let cy = gy >> 2;
                for gx in 0..64usize {
                    let u = gx as f32 / 63.0;
                    let yv = y_grid_64x48[gy * 64 + gx].max(1e-4);
                    let log_y = yv.log2().clamp(LTM_LOG2_MIN, LTM_LOG2_MIN + LTM_LOG2_SPAN);
                    let dl = log_y - cell_log_y[cy * VF_LTM_W + (gx >> 2)];
                    let w_range = (-dl * dl * inv_2s2).exp();
                    let g_raw = vf_spatial.sample_gain(u, v);
                    let g_eff = (1.0 + (g_raw - 1.0) * vf_spatial.strength).clamp(0.68, 1.48);
                    let lg = g_eff.log2();

                    let fx = gx as f32 * inv_gw;
                    let x0 = (fx.floor() as usize).min(LTM_W - 1);
                    let x1 = (x0 + 1).min(LTM_W - 1);
                    let wx1 = fx - x0 as f32;
                    let wx0 = 1.0 - wx1;

                    let fz = ((log_y - LTM_LOG2_MIN) * inv_span).clamp(0.0, (LTM_Z - 1) as f32);
                    let z0 = (fz.floor() as usize).min(LTM_Z - 1);
                    let z1 = (z0 + 1).min(LTM_Z - 1);
                    let wz1 = fz - z0 as f32;
                    let wz0 = 1.0 - wz1;

                    // In-range pixels splat cell's VF log-gain; cross-edge outliers (e.g. bright sky
                    // behind dark subject) splat a weak 0.0 anchor so lateral sky voxels win cleanly!
                    let val_lg = lg * w_range;
                    let w_tot = w_range + (1.0 - w_range) * 0.35;
                    let xs = [(x0, wx0), (x1, wx1)];
                    let ys = [(y0, wy0), (y1, wy1)];
                    let zs = [(z0, wz0), (z1, wz1)];
                    for &(zz, wz) in &zs {
                        for &(yy, wy) in &ys {
                            let w_yz = wy * wz;
                            let row = (zz * LTM_H + yy) * LTM_W;
                            for &(xx, wx) in &xs {
                                let w = wx * w_yz;
                                let idx = row + xx;
                                sum_lg[idx] += w * val_lg;
                                sum_w[idx] += w * w_tot;
                            }
                        }
                    }
                }
            }
            let mut lg_b = vec![0.0f32; LTM_LEN];
            let mut w_b = vec![0.0f32; LTM_LEN];
            bilateral_grid_blur_3d(&sum_lg, &mut lg_b);
            bilateral_grid_blur_3d(&sum_w, &mut w_b);
            bilateral_grid_blur_3d(&lg_b, &mut sum_lg);
            bilateral_grid_blur_3d(&w_b, &mut sum_w);
            for z in 0..LTM_Z {
                for y in 0..LTM_H {
                    let row = (z * LTM_H + y) * LTM_W;
                    let v = y as f32 / (LTM_H - 1) as f32;
                    for x in 0..LTM_W {
                        let idx = row + x;
                        let g = if sum_w[idx] > 1e-4 {
                            (sum_lg[idx] / sum_w[idx]).exp2().clamp(0.68, 1.48)
                        } else {
                            let u = x as f32 / (LTM_W - 1) as f32;
                            (1.0 + (vf_spatial.sample_gain(u, v) - 1.0) * vf_spatial.strength * 0.5)
                                .clamp(0.68, 1.48)
                        };
                        self.spatial_gain[idx] = g;
                    }
                }
            }
            self.has_spatial_gain = true;
        } else if has_vf {
            // Fallback when y_grid_64x48 is unavailable (unit tests): broadcast 2D VF gain cleanly.
            for z in 0..LTM_Z {
                for y in 0..LTM_H {
                    let v = y as f32 / (LTM_H - 1) as f32;
                    let row = (z * LTM_H + y) * LTM_W;
                    for x in 0..LTM_W {
                        let u = x as f32 / (LTM_W - 1) as f32;
                        let g = (1.0 + (vf_spatial.sample_gain(u, v) - 1.0) * vf_spatial.strength)
                            .clamp(0.68, 1.48);
                        self.spatial_gain[row + x] = g;
                    }
                }
            }
            self.has_spatial_gain = true;
        }

        // 2. Subtle backlit-face LTM lift (<= +0.45 EV, strictly shadow/midtone & z-slice gated):
        if has_faces {
            let mut sorted_y = y_grid_64x48.to_vec();
            sorted_y.sort_by(|a, b| a.total_cmp(b));
            let y_scene_p75 = sorted_y[(sorted_y.len() * 3) / 4].max(1e-4);
            let zoom_f = if digital_zoom.is_finite() {
                digital_zoom.clamp(1.0, 8.0)
            } else {
                1.0
            };

            let mut face_ev_grid = vec![0.0f32; LTM_LEN];
            let mut any_face_boost = false;
            for roi in face_rois {
                if !roi.iter().all(|v| v.is_finite()) {
                    continue;
                }
                // Map normalized full-frame face ROI into the zoom-cropped [0,1]^2 LTM space.
                let x0 = ((roi[0].min(roi[2]) - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
                let x1 = ((roi[0].max(roi[2]) - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
                let y0 = ((roi[1].min(roi[3]) - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
                let y1 = ((roi[1].max(roi[3]) - 0.5) * zoom_f + 0.5).clamp(0.0, 1.0);
                let fw = x1 - x0;
                let fh = y1 - y0;
                if fw < 0.03 || fh < 0.03 {
                    continue;
                }
                let gx0 = ((x0 * 63.0).floor() as usize).min(63);
                let gx1 = ((x1 * 63.0).ceil() as usize).min(63);
                let gy0 = ((y0 * 47.0).floor() as usize).min(47);
                let gy1 = ((y1 * 47.0).ceil() as usize).min(47);
                let (mut sum_y, mut cnt) = (0.0f64, 0u32);
                for gy in gy0..=gy1 {
                    let row = gy * 64;
                    for gx in gx0..=gx1 {
                        let yv = y_grid_64x48[row + gx];
                        if yv > 1e-4 {
                            sum_y += yv as f64;
                            cnt += 1;
                        }
                    }
                }
                if cnt == 0 {
                    continue;
                }
                let y_face = (sum_y / cnt as f64) as f32;
                let y_face_adrc = if fit.applied {
                    eval_adrc_lut(y_face, &fit.adrc_lut)
                } else {
                    y_face
                };
                // Only lift genuinely backlit shadow/dark-midtone faces (never blow out well-lit skin!).
                if !(0.008..0.16).contains(&y_face_adrc) || y_scene_p75 <= y_face * 1.45 {
                    continue;
                }
                let bl_t = ((y_scene_p75 / y_face.max(1e-4) - 1.45) / 1.55).clamp(0.0, 1.0);
                let deficit_ev = (0.16 / y_face_adrc).log2().clamp(0.0, 0.90);
                let raw_boost_ev = (deficit_ev * 0.50 * bl_t).clamp(0.0, 0.45);
                let cx = 0.5 * (x0 + x1);
                let cy = 0.5 * (y0 + y1);
                let existing_g = self.sample_voxel(cx, cy, y_face).1;
                let existing_ev = existing_g.max(0.5).log2().max(0.0);
                let extra_ev = (raw_boost_ev - existing_ev).clamp(0.0, 0.45);
                if extra_ev < 0.03 {
                    continue;
                }
                any_face_boost = true;
                let rx = (0.65 * fw).max(0.04);
                let ry = (0.65 * fh).max(0.04);
                let face_log_y = y_face.max(1e-4).log2();
                let inv_2sz2 = 1.0f32 / (2.0 * 1.6 * 1.6);
                for z in 0..LTM_Z {
                    let z_log = LTM_LOG2_MIN + (z as f32 / (LTM_Z - 1) as f32) * LTM_LOG2_SPAN;
                    let dz = z_log - face_log_y;
                    // Extra highlight damping above midtones (z_log > -1.0 -> linear Y > 0.5)
                    let wz = (-dz * dz * inv_2sz2).exp() * ((-((z_log + 1.0).max(0.0)) * 2.0).exp());
                    if wz < 1e-3 {
                        continue;
                    }
                    for y in 0..LTM_H {
                        let v = y as f32 / (LTM_H - 1) as f32;
                        let dy = (v - cy) / ry;
                        if dy.abs() > 2.2 {
                            continue;
                        }
                        let row = (z * LTM_H + y) * LTM_W;
                        for x in 0..LTM_W {
                            let u = x as f32 / (LTM_W - 1) as f32;
                            let dx = (u - cx) / rx;
                            let d2 = dx * dx + dy * dy;
                            if d2 < 4.8 {
                                let w_xy = (-0.5 * d2).exp();
                                let ev = extra_ev * w_xy * wz;
                                let slot = &mut face_ev_grid[row + x];
                                if ev > *slot {
                                    *slot = ev;
                                }
                            }
                        }
                    }
                }
            }
            if any_face_boost {
                for i in 0..LTM_LEN {
                    if face_ev_grid[i] > 1e-4 {
                        self.spatial_gain[i] =
                            (self.spatial_gain[i] * face_ev_grid[i].min(0.45).exp2()).clamp(0.68, 1.55);
                    }
                }
                self.has_spatial_gain = true;
            }
        }
    }

    /// Trilinear lookup of `(base_log_y, spatial_gain)` at normalized `(u, v) in [0, 1]^2`
    /// and pixel `y_drv`. Matches WGSL `sample_ltm_voxel` bit-for-bit!
    #[inline]
    pub fn sample_voxel(&self, u: f32, v: f32, y_drv: f32) -> (f32, f32) {
        let log_y = y_drv.max(1e-4).log2().clamp(LTM_LOG2_MIN, LTM_LOG2_MIN + LTM_LOG2_SPAN);
        let fx = u.clamp(0.0, 1.0) * (LTM_W - 1) as f32;
        let fy = v.clamp(0.0, 1.0) * (LTM_H - 1) as f32;
        let fz = ((log_y - LTM_LOG2_MIN) / LTM_LOG2_SPAN) * (LTM_Z - 1) as f32;
        let x0 = (fx.floor() as usize).min(LTM_W - 1);
        let y0 = (fy.floor() as usize).min(LTM_H - 1);
        let z0 = (fz.floor() as usize).min(LTM_Z - 1);
        let x1 = (x0 + 1).min(LTM_W - 1);
        let y1 = (y0 + 1).min(LTM_H - 1);
        let z1 = (z0 + 1).min(LTM_Z - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let idx = |x: usize, y: usize, z: usize| (z * LTM_H + y) * LTM_W + x;
        let i000 = idx(x0, y0, z0);
        let i100 = idx(x1, y0, z0);
        let i010 = idx(x0, y1, z0);
        let i110 = idx(x1, y1, z0);
        let i001 = idx(x0, y0, z1);
        let i101 = idx(x1, y0, z1);
        let i011 = idx(x0, y1, z1);
        let i111 = idx(x1, y1, z1);

        let trilin = |arr: &[f32]| -> f32 {
            let c00 = arr[i000] + (arr[i100] - arr[i000]) * tx;
            let c10 = arr[i010] + (arr[i110] - arr[i010]) * tx;
            let c01 = arr[i001] + (arr[i101] - arr[i001]) * tx;
            let c11 = arr[i011] + (arr[i111] - arr[i011]) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            c0 + (c1 - c0) * tz
        };
        let base = trilin(&self.base_log_y);
        let sp = if self.has_spatial_gain && self.spatial_gain.len() == LTM_LEN {
            trilin(&self.spatial_gain)
        } else {
            1.0
        };
        (base, sp)
    }

    /// Trilinear lookup of the smoothed local base `log2(Y)` at normalized `(u, v) in [0, 1]^2`
    /// and pixel `y_drv`. Matches WGSL `sample_ltm_voxel().x` bit-for-bit.
    #[inline]
    pub fn sample_base_log_y(&self, u: f32, v: f32, y_drv: f32) -> f32 {
        self.sample_voxel(u, v, y_drv).0
    }

    /// Packs `(base_log_y, spatial_gain)` pairs into `Vec<[f32; 2]>` (`48 KiB`) for Pass 2 GPU storage.
    pub fn pack_vec2_pairs(&self) -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(LTM_LEN);
        let has_sp = self.has_spatial_gain && self.spatial_gain.len() == LTM_LEN;
        for i in 0..LTM_LEN {
            let b = self.base_log_y.get(i).copied().unwrap_or(0.0);
            let s = if has_sp { self.spatial_gain[i] } else { 1.0 };
            out.push([b, s]);
        }
        out
    }

    /// Computes automatic LTM local-contrast restoration strength directly from `adrc_fit`'s
    /// log-domain compression slope across `[0.025, 0.18]`. Returns `0.0` whenever ADRC is
    /// near-identity so crisp daylight scenes pay zero overhead.
    pub fn auto_strength_for_adrc(fit: &AdrcFit) -> f32 {
        if !fit.applied {
            return 0.0;
        }
        let y_lo = eval_adrc_lut(0.025, &fit.adrc_lut).max(1e-5);
        let y_hi = eval_adrc_lut(0.18, &fit.adrc_lut).max(y_lo + 1e-5);
        let slope_log = (y_hi / y_lo).log2() / (0.18f32 / 0.025f32).log2();
        if slope_log >= 0.88 {
            0.0
        } else {
            ((0.88 - slope_log) / 0.40).clamp(0.0, 1.0) * 0.45
        }
    }
}

/// Physical sensor noise budget passed to ADRC for closed-form Weber-Fechner shadow lift capping
/// and read-noise-coupled flare-toe stabilization.
#[derive(Debug, Clone, Copy)]
pub struct AdrcNoiseBudget {
    pub noise_s: f32,
    pub noise_o: f32,
    pub lsc_typ: f32,
    pub n_eff: f32,
}

impl AdrcNoiseBudget {
    #[inline]
    pub fn from_radiometry(
        rad: &FrameRadiometry,
        normal_frames_merged: u32,
        is_sr2x: bool,
    ) -> Self {
        let (gs, go) = rad.green_noise_profile();
        let (g_center, g_corner) = rad.lsc_center_corner_gains();
        // Typical mid-frame LSC gain (30% toward corner) for shadow-lift SNR budgeting.
        let lsc_typ = (g_center + 0.30 * (g_corner - g_center)).clamp(1.0, 4.0);
        let n_eff = crate::optics::compute_effective_burst_n_for_mode(normal_frames_merged, is_sr2x).max(1.0);
        // Exposure-domain transformation y = a*x => Var(y) = a*S*y + a^2*O:
        // post-RAW digital boost amplifies variance (a = boost_g), while verified shutter-only
        // backlit photon push divides normalized variance (a = boost_g / k_photons).
        let a_scale = rad.post_raw_boost_gain() / rad.achieved_shutter_photon_gain().max(1.0);
        Self {
            noise_s: (gs as f32).max(0.0) * a_scale,
            noise_o: (go as f32).max(0.0) * a_scale * a_scale,
            lsc_typ,
            n_eff,
        }
    }
}

/// Closed-form Weber-Fechner sensor-noise shadow gain ceiling: enforces display-referred
/// pre-denoise 1-sigma noise `sigma_u <= 18/255` through the active target tone curve
/// (`HAL_TM` / `AgX` / `OpenDRT` / `Standard`) while never choking neutral `HAL_TM` inversion.
#[inline]
pub fn weber_fechner_max_gain_for_target(
    r: f32,
    b: AdrcNoiseBudget,
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> f32 {
    let rp = r.max(1e-5);
    let n_eff = b.n_eff.max(1.0);
    let lsc = b.lsc_typ.clamp(1.0, 4.0);
    let sigma_r = ((b.noise_s * lsc * rp + b.noise_o * lsc * lsc) / n_eff).max(1e-11).sqrt();
    // Pre-denoise 1-sigma display budget (~18/255 -> <= ~5-6 LSB post-3x spatial denoise in deep shadows).
    const SIGMA_BUDGET: f32 = 18.0 / 255.0;
    let eval_spread = |g: f32| -> f32 {
        let hi = eval_adrc_target_gray((g * (rp + sigma_r)).min(16.0), drt_mode, base_hal, space);
        let lo = eval_adrc_target_gray((g * (rp - sigma_r).max(0.0)).min(16.0), drt_mode, base_hal, space);
        0.5 * (hi - lo).abs()
    };
    // Never choke gain below what's needed to undo a steep HAL curve back to unity sRGB OETF.
    let g_floor = if drt_mode == DrtMode::Standard && base_hal.is_some_and(is_steep_hal_curve) {
        let u_unity = linear_to_oetf(rp.min(1.0), space);
        (invert_adrc_target_gray(u_unity, drt_mode, base_hal, space) / rp).clamp(1.0, ADRC_MAX_SHADOW_GAIN)
    } else {
        1.0
    };
    if eval_spread(g_floor) >= SIGMA_BUDGET {
        return g_floor;
    }
    // Because target DRT shoulders compress slope toward 0 at high luminance, `eval_spread(g)` is
    // unimodal: sweep 16 log-spaced gains upward from `g_floor` to locate the FIRST crossing above
    // `SIGMA_BUDGET`, then bisect strictly inside `[prev_ok, first_exceed]` (eliminates shoulder cliff!).
    const SWEEP_STEPS: usize = 16;
    let ratio = (ADRC_MAX_SHADOW_GAIN / g_floor).max(1.0);
    let mut prev_ok = g_floor;
    let mut first_exceed: Option<f32> = None;
    for s in 1..=SWEEP_STEPS {
        let t = s as f32 / SWEEP_STEPS as f32;
        let g_cand = (g_floor * ratio.powf(t)).clamp(g_floor, ADRC_MAX_SHADOW_GAIN);
        if eval_spread(g_cand) > SIGMA_BUDGET {
            first_exceed = Some(g_cand);
            break;
        }
        prev_ok = g_cand;
    }
    let Some(mut hi) = first_exceed else {
        return ADRC_MAX_SHADOW_GAIN;
    };
    let mut lo = prev_ok;
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        if eval_spread(mid) <= SIGMA_BUDGET {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.clamp(g_floor, ADRC_MAX_SHADOW_GAIN)
}

/// Closed-form canonical-OETF Weber-Fechner shadow gain ceiling (helper / unit-test API).
#[inline]
pub fn weber_fechner_max_gain(r: f32, b: AdrcNoiseBudget) -> f32 {
    weber_fechner_max_gain_for_target(r, b, DrtMode::Standard, None, OutputColorSpace::DisplayP3)
}

/// Fitted strictly-monotonic 65-pt `sqrt`-spaced ADRC curve matching live Spectra ISP viewfinder
/// quantiles to scene-linear RAW without ever sacrificing per-channel `HAL_TM` chromaticity.
#[derive(Debug, Clone, Copy)]
pub struct AdrcFit {
    /// 65-pt `sqrt`-spaced linear->linear LUT (`x_i = (i/64)^2`, `adrc_lut[0] == 0.0`).
    /// For `x > 1.0`, continues with exact slope `1.0` (`adrc_lut[64] + (x - 1.0)`), preserving
    /// 100% of UltraHDR specular headroom!
    pub adrc_lut: [f32; 65],
    pub applied: bool,
    pub extra_ev: f32,
    /// True NET displayed shadow lift EV at `x = 0.05` (used by Pass 1.5 denoise scaling so
    /// preserving steep per-channel `HAL_TM` never over-denoises normal indoor captures!).
    pub net_shadow_lift_ev: f32,
    /// Peak display-referred differential noise Jacobian `J_rel(y)` over shadows `y in [0.004, 0.04]`
    /// relative to canonical OETF (`1.0` = neutral, up to `6.0` under heavy shadow lift).
    pub shadow_jac: f32,
    /// Upper linear luminance knee `y in [0.03, 0.12]` where `J_rel(y) >= 1.15` (midtones above
    /// `shadow_knee_y` see `J_eff == 1.0`, zero daylight detail softening!).
    pub shadow_knee_y: f32,
    /// Final fit RMSE in 8-bit OETF LSB against viewfinder quantiles.
    pub rmse_lsb: f32,
    /// Post-ADRC spatial Pearson correlation measured against the `16×12` viewfinder grid (`0.0` if unavailable).
    pub spatial_corr: f32,
    /// Summary diagnostics for telemetry & tests:
    pub k_exp: f32,    // adrc_lut[64] (gain at x = 1.0)
    pub g_shadow: f32, // adrc_lut(0.05) / 0.05 (pre-DRT gain at x = 0.05)
    pub x0: f32,       // 0.05 (reference shadow knot)
}

impl Default for AdrcFit {
    fn default() -> Self {
        Self::identity(0.0)
    }
}

impl AdrcFit {
    pub fn identity(extra_ev: f32) -> Self {
        let mut adrc_lut = [0.0f32; 65];
        for (i, slot) in adrc_lut.iter_mut().enumerate() {
            let u = i as f32 / 64.0;
            *slot = u * u;
        }
        Self {
            adrc_lut,
            applied: false,
            extra_ev,
            net_shadow_lift_ev: if extra_ev.is_finite() && extra_ev > 0.0 {
                (extra_ev * 0.50).clamp(0.0, 1.0)
            } else {
                0.0
            },
            shadow_jac: 1.0,
            shadow_knee_y: 0.06,
            rmse_lsb: 0.0,
            spatial_corr: 0.0,
            k_exp: 1.0,
            g_shadow: 1.0,
            x0: 0.05,
        }
    }

    /// Packs `adrc_lut` into `[[f32; 4]; 17]` uniform blocks (identical layout to `hal_tm`).
    pub fn pack_lut_vec4(&self) -> [[f32; 4]; 17] {
        let mut packed = [[0.0f32; 4]; 17];
        for (i, &v) in self.adrc_lut.iter().enumerate() {
            packed[i >> 2][i & 3] = v;
        }
        packed
    }
}

/// Evaluates a 65-pt `sqrt`-spaced linear->linear ADRC LUT via `cam-colorimetry`:
/// - Linear segment 0 (`x <= 1/4096`) -> ZERO `1/sqrt(x)` black-floor noise explosion!
/// - Exact C1 highlight continuation at `x = 1.0`.
/// Matches WGSL `eval_adrc_lut` bit-for-bit.
#[inline]
pub fn eval_adrc_lut(x: f32, lut: &[f32; 65]) -> f32 {
    cam_colorimetry::eval_sqrt65_gain_safe(x, lut)
}

/// Legacy analytic rational curve retained for synthetic test fixtures & compatibility.
#[inline]
pub fn eval_adrc_linear(x: f32, k_exp: f32, g_shadow: f32, x0: f32) -> f32 {
    let xs = (x * k_exp).max(0.0);
    if (g_shadow - 1.0).abs() < 1e-4 || xs >= 1.0 {
        return xs;
    }
    let om = 1.0 - xs;
    xs * (1.0 + (g_shadow - 1.0) * x0 * (om * om) / (xs + x0).max(1e-5))
}

/// Applies chromaticity-preserving luminance-ratio ADRC + optional 2D Bilateral-Grid LTM +
/// optional correlation-gated 2D Viewfinder Spatial LTM, keeping `R:G:B` ratios 100% invariant
/// and locking deep blacks (`y_adrc <= 0.004`) and HDR speculars (`y_adrc >= 1.40`) untouched!
/// Matches WGSL `apply_adrc_ltm_luma_ratio` bit-for-bit.
#[inline]
pub fn apply_adrc_ltm_spatial(
    rgb: [f32; 3],
    fit: &AdrcFit,
    ltm_opt: Option<&BilateralLtmGrid>,
    vf_spatial_opt: Option<&VfSpatialLtmGrid>,
    u: f32,
    v: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    let ltm_use = ltm_opt.filter(|g| g.strength > 1e-4 || g.meso_strength > 1e-4 || g.has_spatial_gain);
    let vf_sp_fallback = if ltm_use.is_some_and(|g| g.has_spatial_gain) {
        None
    } else {
        vf_spatial_opt.filter(|g| g.strength > 1e-4)
    };
    if !fit.applied && vf_sp_fallback.is_none() && ltm_use.is_none() {
        return rgb;
    }
    let lw = lum_weights(space);
    let y_in = (lw[0] * rgb[0] + lw[1] * rgb[1] + lw[2] * rgb[2]).max(0.0);
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]).max(0.0);
    let y_drv = 0.85 * y_in + 0.15 * max_c;
    // Safe bounded gain ratio down to x = 0.0 (segment 0 is strictly linear, zero 1e-6 cliff!).
    // When 1D ADRC is identity (`!fit.applied`), use exact `1.0` to avoid sqrt-grid chord bias!
    let g_px = if fit.applied {
        cam_colorimetry::eval_sqrt65_gain_ratio(y_drv, &fit.adrc_lut)
    } else {
        1.0
    };
    let mut sc = g_px;
    if let Some(ltm) = ltm_use {
        let (base_log, sp_gain) = ltm.sample_voxel(u, v, y_drv);
        let snr_w = y_drv / (y_drv + 6.0 * ltm.noise_floor_y.max(1e-4));
        if ltm.strength > 1e-4 {
            let y_base = base_log.exp2().clamp(1e-5, 8.0);
            let g_base = if fit.applied {
                cam_colorimetry::eval_sqrt65_gain_ratio(y_base, &fit.adrc_lut)
            } else {
                1.0
            };
            let ratio = (g_base / g_px.max(1e-5)).clamp(0.65, 1.55);
            sc = g_px * (1.0 + (ratio - 1.0) * ltm.strength * snr_w);
        }
        if ltm.meso_strength > 1e-4 {
            let y_adrc_m = y_drv * g_px;
            let tbm = ((y_adrc_m - 0.004) / 0.021).clamp(0.0, 1.0);
            let w_bm = tbm * tbm * (3.0 - 2.0 * tbm);
            let thm = ((y_adrc_m - 0.72) / 0.58).clamp(0.0, 1.0);
            let w_hm = 1.0 - thm * thm * (3.0 - 2.0 * thm);
            let log_y = y_drv.max(1e-4).log2().clamp(LTM_LOG2_MIN, LTM_LOG2_MIN + LTM_LOG2_SPAN);
            let det = (log_y - base_log).clamp(-1.8, 1.8);
            let gate = (-det * det * 1.5).exp();
            let m_meso = (det * ltm.meso_strength * gate * w_bm * w_hm * snr_w)
                .exp2()
                .clamp(0.84, 1.20);
            sc *= m_meso;
        }
        if ltm.has_spatial_gain {
            let y_adrc = y_drv * g_px;
            let tb = ((y_adrc - 0.004) / 0.021).clamp(0.0, 1.0);
            let w_black = tb * tb * (3.0 - 2.0 * tb);
            let th = ((y_adrc - 0.75) / 0.65).clamp(0.0, 1.0);
            let w_hi = 1.0 - th * th * (3.0 - 2.0 * th);
            let m_sp = (1.0 + (sp_gain - 1.0) * w_black * w_hi).clamp(0.68, 1.55);
            sc *= m_sp;
        }
    }
    if let Some(sp) = vf_sp_fallback {
        let y_adrc = y_drv * g_px;
        let tb = ((y_adrc - 0.004) / 0.021).clamp(0.0, 1.0);
        let w_black = tb * tb * (3.0 - 2.0 * tb);
        let th = ((y_adrc - 0.75) / 0.65).clamp(0.0, 1.0);
        let w_hi = 1.0 - th * th * (3.0 - 2.0 * th);
        let g_sp = sp.sample_gain(u, v);
        let m_sp = (1.0 + (g_sp - 1.0) * sp.strength * w_black * w_hi).clamp(0.68, 1.48);
        sc *= m_sp;
    }
    [rgb[0] * sc, rgb[1] * sc, rgb[2] * sc]
}

/// Applies chromaticity-preserving luminance-ratio ADRC (and optional 2D Bilateral-Grid LTM
/// when `ltm_opt` is `Some` with `strength > 0`), keeping `R:G:B` ratios 100% invariant!
#[inline]
pub fn apply_adrc_ltm_luma_ratio(
    rgb: [f32; 3],
    fit: &AdrcFit,
    ltm_opt: Option<(&BilateralLtmGrid, f32, f32)>,
    space: OutputColorSpace,
) -> [f32; 3] {
    match ltm_opt {
        Some((ltm, u, v)) => apply_adrc_ltm_spatial(rgb, fit, Some(ltm), None, u, v, space),
        None => apply_adrc_ltm_spatial(rgb, fit, None, None, 0.5, 0.5, space),
    }
}

/// Applies chromaticity-preserving luminance-ratio global ADRC (`exposed *= adrc_lut(y_drv) / y_drv`).
#[inline]
pub fn apply_adrc_luma_ratio(rgb: [f32; 3], fit: AdrcFit, space: OutputColorSpace) -> [f32; 3] {
    apply_adrc_ltm_luma_ratio(rgb, &fit, None, space)
}

/// Returns `true` when a HAL `TONEMAP_CURVE` crushes shadows/midtones relative to sRGB OETF
/// (e.g., SM8850's `0.05 -> 0.122 [-1.86 EV]`, `0.18 -> 0.407 [-0.39 EV]`).
#[inline]
pub fn is_steep_hal_curve(tm: &[f32; 65]) -> bool {
    eval_hal_tonemap_sqrt65(0.05, tm) < 0.18 || eval_hal_tonemap_sqrt65(0.18, tm) < 0.43
}

/// Damped effective NET displayed shadow-lift EV from an `AdrcFit` for Pass 1.5 noise-aware
/// chroma/luma denoise scaling. Measures net post-target shadow lift (NOT pre-HAL raw ADRC gain)
/// so keeping Spectra's steep per-channel `HAL_TM` never over-denoises normal indoor scenes!
#[inline]
pub fn adrc_denoise_lift_ev(fit: AdrcFit) -> f32 {
    if !fit.applied {
        return if fit.extra_ev.is_finite() && fit.extra_ev > 0.0 {
            (fit.extra_ev * 0.50).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    fit.net_shadow_lift_ev.clamp(0.0, 2.0)
}

/// Fast neutral-gray scalar target evaluator matching CPU + WGSL DRT + HAL curve bit-for-bit.
#[inline]
pub fn eval_adrc_target_gray(
    ya: f32,
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> f32 {
    let c = ya.max(0.0);
    if drt_mode == DrtMode::Standard {
        if let Some(tm) = base_hal {
            let sdr = if c <= 0.90 {
                c
            } else {
                let t = c - 0.90;
                0.90 + 0.10 * (t / (t + 0.10))
            }
            .min(1.0);
            return eval_hal_tonemap_sqrt65(sdr, tm);
        }
        let sdr = if c <= 0.72 {
            c
        } else {
            let t = c - 0.72;
            0.72 + 0.28 * (t / (t + 0.28))
        }
        .min(1.0);
        return linear_to_oetf(sdr, space);
    }
    let sdr = if c <= 1e-7 {
        0.0
    } else if drt_mode == DrtMode::OpenDrt {
        cam_colorimetry::hdr_coherent_tone_scale(c, 1.0, 1.28, 0.008)
    } else {
        cam_colorimetry::hdr_coherent_tone_scale(c, 1.0, 1.32, 0.005)
    };
    linear_to_oetf(sdr, space)
}

/// Strictly inverts `eval_adrc_target_gray(x, ...)` via 32-step binary search (`< 1e-7` exact) over `[0, 16]`.
fn invert_adrc_target_gray(
    target_oetf: f32,
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> f32 {
    let tgt = target_oetf.clamp(0.0, 0.995);
    let mut lo = 0.0f32;
    let mut hi = 16.0f32;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if eval_adrc_target_gray(mid, drt_mode, base_hal, space) < tgt {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Evaluates a Fritsch-Carlson monotone cubic Hermite (PCHIP) spline at `u` over strictly increasing `xs`.
fn eval_pchip(xs: &[f32], ys: &[f32], ds: &[f32], u: f32) -> f32 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if u <= xs[0] {
        return ys[0];
    }
    if u >= xs[n - 1] {
        return ys[n - 1];
    }
    let mut i = 0usize;
    while i + 1 < n && u > xs[i + 1] {
        i += 1;
    }
    let i = i.min(n - 2);
    let h = (xs[i + 1] - xs[i]).max(1e-6);
    let t = ((u - xs[i]) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * ys[i] + h10 * h * ds[i] + h01 * ys[i + 1] + h11 * h * ds[i + 1]
}

/// Computes Fritsch-Carlson monotone Hermite tangents ensuring zero overshoot or local non-monotonicity.
fn compute_pchip_tangents(xs: &[f32], ys: &[f32]) -> Vec<f32> {
    let n = xs.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut h = vec![0.0f32; n - 1];
    let mut delta = vec![0.0f32; n - 1];
    for i in 0..(n - 1) {
        h[i] = (xs[i + 1] - xs[i]).max(1e-6);
        delta[i] = ((ys[i + 1] - ys[i]) / h[i]).max(0.0);
    }
    let mut d = vec![0.0f32; n];
    if n == 2 {
        d[0] = delta[0];
        d[1] = delta[0];
        return d;
    }
    // Interior points: weighted harmonic mean (Fritsch-Butland 1984)
    for i in 1..(n - 1) {
        if delta[i - 1] <= 1e-7 || delta[i] <= 1e-7 {
            d[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }
    // Endpoint tangents (one-sided shape-preserving)
    let mut d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
    if d0 < 0.0 {
        d0 = 0.0;
    } else if d0 > 3.0 * delta[0] {
        d0 = 3.0 * delta[0];
    }
    d[0] = d0;
    let m = n - 2;
    let mut dn = ((2.0 * h[m] + h[m - 1]) * delta[m] - h[m] * delta[m - 1]) / (h[m] + h[m - 1]);
    if dn < 0.0 {
        dn = 0.0;
    } else if dn > 3.0 * delta[m] {
        dn = 3.0 * delta[m];
    }
    d[n - 1] = dn;
    d
}

/// Symmetric filmic-toe preservation for AgX/OpenDRT (exact fixed point at 18% mid-gray):
/// prevents `inv_drt(vf < 0.45)` from inverting AgX's filmic toe and amplifying shadow black floor
/// + noise Jacobian by 2.8x–4.5x while leaving `y_d >= 0.18` (midtones/highlights/ColorChecker)
/// 0.000 LSB untouched!
#[inline]
fn target_linear_for_adrc_knot(
    v: f32,
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> f32 {
    let y_inv = invert_adrc_target_gray(v, drt_mode, base_hal, space);
    if drt_mode == DrtMode::Standard {
        return y_inv;
    }
    let y_d = oetf_to_linear(v.clamp(0.0, 1.0), space);
    if y_d < 0.18 && y_d > 1e-6 && y_inv > 1e-6 {
        let t = (1.0 - y_d / 0.18).clamp(0.0, 1.0);
        let w_toe = 0.55 * t * t;
        y_d.powf(w_toe) * y_inv.powf(1.0 - w_toe)
    } else {
        y_inv
    }
}

/// Exact finite-difference display-referred shadow noise Jacobian summary `(shadow_jac, shadow_knee_y)`
/// comparing `d/dy OETF(DRT(ADRC(y)))` against canonical `d/dy OETF(y)` across `y in [0.004, 0.12]`.
fn compute_shadow_jacobian_summary(
    adrc_lut: &[f32; 65],
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> (f32, f32) {
    let mut peak_jac = 1.0f32;
    let mut knee_y = 0.05f32;
    const SAMPLES: [f32; 9] = [0.004, 0.008, 0.014, 0.022, 0.032, 0.045, 0.065, 0.090, 0.120];
    for &y in &SAMPLES {
        let dy = (y * 0.12).max(0.0005);
        let y_lo = (y - dy).max(1e-5);
        let y_hi = y + dy;
        let f_lo = eval_adrc_target_gray(eval_adrc_lut(y_lo, adrc_lut), drt_mode, base_hal, space);
        let f_hi = eval_adrc_target_gray(eval_adrc_lut(y_hi, adrc_lut), drt_mode, base_hal, space);
        let c_lo = linear_to_oetf(y_lo, space);
        let c_hi = linear_to_oetf(y_hi, space);
        let j_rel = ((f_hi - f_lo).abs() / (c_hi - c_lo).abs().max(1e-6)).clamp(1.0, 6.0);
        if y <= 0.045 {
            peak_jac = peak_jac.max(j_rel);
        }
        if j_rel >= 1.15 && y >= 0.03 {
            knee_y = knee_y.max(y);
        }
    }
    (peak_jac.clamp(1.0, 6.0), knee_y.clamp(0.03, 0.12))
}

/// Core 1D PAVA + black/highlight-anchored PCHIP + C1 filmic flare-toe fitter producing a
/// strictly-monotonic 65-pt `sqrt`-spaced `adrc_lut`. Supports 12-pt (`[p02, p05, p10..p90, p95]`),
/// 11-pt (`[p02, p05, p10..p90]`), and legacy 9-pt (`[p10..p90]`) quantile pairs.
fn fit_adrc_lut_from_slices(
    raw_q: &[f32],
    vf_q: &[f32],
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
    noise_budget: Option<AdrcNoiseBudget>,
) -> Option<AdrcFit> {
    let n = raw_q.len();
    if !matches!(n, 9 | 11 | 12) || vf_q.len() != n {
        return None;
    }
    let has_dark = n >= 11;
    let has_p95 = n == 12;
    let main_start = if has_dark { 2 } else { 0 };
    let main_end = if has_p95 { 11 } else { n };
    let weights_12: [f32; 12] = [1.35, 1.25, 1.1, 1.1, 1.2, 1.3, 1.4, 1.3, 1.2, 1.0, 0.95, 1.15];
    let weights_11: [f32; 11] = [1.35, 1.25, 1.1, 1.1, 1.2, 1.3, 1.4, 1.3, 1.2, 1.0, 0.9];
    let weights_9: [f32; 9] = [1.1, 1.1, 1.2, 1.3, 1.4, 1.3, 1.2, 1.0, 0.9];

    // Require >= 3 valid main quantiles (p10..p90) so pitch-black/lens-cap scenes safely fall back!
    let mut main_valid = 0usize;
    let mut p95_accepted = false;
    let mut pts: Vec<(f32, f32, f32, f32, bool)> = Vec::with_capacity(n); // (r, v_oetf, y_inv, w, dark_anchor)
    for i in 0..n {
        let r = raw_q[i];
        let v = vf_q[i];
        let w = match n {
            12 => weights_12[i],
            11 => weights_11[i],
            _ => weights_9[i],
        };
        if i < main_start {
            if r.is_finite()
                && v.is_finite()
                && (0.00025..=0.92).contains(&r)
                && (0.0..=0.96).contains(&v)
            {
                let y_inv = target_linear_for_adrc_knot(v, drt_mode, base_hal, space);
                let is_dark_anchor = (i == 0 && v <= 0.080) || v <= 0.025;
                pts.push((r, v, y_inv, w, is_dark_anchor));
            }
        } else if i >= main_end {
            if r.is_finite()
                && v.is_finite()
                && (0.01..=0.98).contains(&r)
                && (0.05..=0.985).contains(&v)
            {
                let y_inv = target_linear_for_adrc_knot(v, drt_mode, base_hal, space);
                pts.push((r, v, y_inv, w, false));
                p95_accepted = true;
            }
        } else if r.is_finite()
            && v.is_finite()
            && (0.001..=0.92).contains(&r)
            && (0.015..=0.96).contains(&v)
        {
            let y_inv = target_linear_for_adrc_knot(v, drt_mode, base_hal, space);
            pts.push((r, v, y_inv, w, false));
            main_valid += 1;
        }
    }
    if main_valid < 3 {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Merge near-duplicate r values (weighted average) so knots stay strictly spaced.
    let mut merged: Vec<(f32, f32, f32, f32, bool)> = Vec::with_capacity(pts.len());
    for (r, v, y, w, is_dark) in pts {
        if let Some(last) = merged.last_mut() {
            if (r - last.0).abs() < 1.5e-4 {
                let tw = last.3 + w;
                last.0 = (last.0 * last.3 + r * w) / tw;
                last.1 = (last.1 * last.3 + v * w) / tw;
                last.2 = (last.2 * last.3 + y * w) / tw;
                last.3 = tw;
                last.4 = last.4 || is_dark;
                continue;
            }
        }
        merged.push((r, v, y, w, is_dark));
    }
    if merged.len() < 2 {
        return None;
    }

    // Check baseline identity RMSE and p02 black-anchor baseline error before fitting.
    let mut base_err = 0.0f32;
    let mut w_tot = 0.0f32;
    let mut black_base_err = 0.0f32;
    for &(r, v, _, w, is_dark) in &merged {
        let d = eval_adrc_target_gray(r, drt_mode, base_hal, space) - v;
        base_err += w * d * d;
        w_tot += w;
        if is_dark {
            black_base_err = black_base_err.max(d.abs());
        }
    }
    let base_rmse = (base_err / w_tot.max(1e-6)).sqrt();

    // Weighted PAVA (Pool Adjacent Violators Algorithm) enforcing exact monotonicity on y_inv.
    let mut blocks: Vec<(usize, usize, f32, f32)> = Vec::with_capacity(merged.len());
    for (idx, &(_, _, y, w, _)) in merged.iter().enumerate() {
        blocks.push((idx, idx + 1, y, w));
        while blocks.len() >= 2 {
            let nb = blocks.len();
            if blocks[nb - 2].2 > blocks[nb - 1].2 {
                let b = blocks.pop().unwrap();
                let a = blocks.last_mut().unwrap();
                let tw = a.3 + b.3;
                a.2 = (a.2 * a.3 + b.2 * b.3) / tw.max(1e-6);
                a.3 = tw;
                a.1 = b.1;
            } else {
                break;
            }
        }
    }
    let m = merged.len();
    let mut rs = Vec::with_capacity(m);
    let mut ys = Vec::with_capacity(m);
    let mut vs = Vec::with_capacity(m);
    let mut dark_flags = Vec::with_capacity(m);
    for (s, e, y_blk, _) in blocks {
        for item in &merged[s..e] {
            rs.push(item.0);
            vs.push(item.1);
            ys.push(y_blk);
            dark_flags.push(item.4);
        }
    }

    // Allow deep black-point attenuation (down to -6.5 stops) for dark anchors (`v <= 0.080`)
    // so optical veiling glare / black-floor pedestal maps cleanly to viewfinder black, while
    // pinning dark anchors so midtone lift never diffuses downward into blacks.
    // Restrict log-gain smoothing to a single gentle pass (0.03) ONLY between closely spaced knots
    // (`|d log2(r)| < 0.65`) so real viewfinder S-curves (p05/p10 vs p75/p95) stay crisp!
    let log_r: Vec<f32> = rs.iter().map(|&r| r.max(1e-6).log2()).collect();
    let mut ell: Vec<f32> = (0..m)
        .map(|i| {
            let min_log_g = if dark_flags[i] || vs[i] <= 0.080 { -6.5 } else { -2.5 };
            let max_g = if let Some(b) = noise_budget {
                weber_fechner_max_gain_for_target(rs[i], b, drt_mode, base_hal, space)
            } else {
                ADRC_MAX_SHADOW_GAIN
            };
            (ys[i].max(1e-5) / rs[i]).log2().clamp(min_log_g, max_g.log2())
        })
        .collect();
    let pin_black = !dark_flags.is_empty() && dark_flags[0] && vs[0] <= 0.080;
    if m >= 3 {
        let mut next = ell.clone();
        for i in 0..m {
            if pin_black && i == 0 {
                next[0] = ell[0];
                continue;
            }
            let dl = if i > 0 { (log_r[i] - log_r[i - 1]).abs() } else { 10.0 };
            let dr = if i + 1 < m { (log_r[i + 1] - log_r[i]).abs() } else { 10.0 };
            let wl = if i > 0 && !(pin_black && i == 1) && dl < 0.65 {
                0.03 * (-dl * 1.5).exp()
            } else {
                0.0
            };
            let wr = if i + 1 < m && dr < 0.65 {
                0.03 * (-dr * 1.5).exp()
            } else {
                0.0
            };
            let wc = 1.0 - wl - wr;
            let vl = if i > 0 { ell[i - 1] } else { 0.0 };
            let vr = if i + 1 < m { ell[i + 1] } else { 0.0 };
            next[i] = wl * vl + wc * ell[i] + wr * vr;
        }
        ell.copy_from_slice(&next);
    }
    for i in 0..m {
        let hi_knot_cap = if drt_mode == DrtMode::Standard {
            4.0
        } else {
            // Preserve AgX/OpenDRT filmic highlight rolloff: prevent inv_drt(vf_q >= 0.88) from
            // pre-boosting highlights up to 2.3x-4.0x and cancelling the filmic shoulder!
            1.14 + 0.03 * rs[i].clamp(0.0, 1.0)
        };
        ys[i] = (rs[i] * ell[i].exp2()).clamp(1e-6, hi_knot_cap);
    }
    if pin_black && vs[0] <= 0.004 {
        let y_cap = invert_adrc_target_gray(0.004, drt_mode, base_hal, space).max(1e-5);
        ys[0] = ys[0].min(y_cap);
    }
    // Enforce minimum positive linear slope across knots so midtone contrast never collapses,
    // using a gentler 0.02 minimum slope between pinned black anchor (p02) and p05.
    for i in 1..m {
        let min_s = if i == 1 && pin_black {
            0.02
        } else if drt_mode != DrtMode::Standard && ys[i - 1] >= 1.05 {
            0.02
        } else {
            0.10
        };
        let min_y = ys[i - 1] + min_s * (rs[i] - rs[i - 1]);
        if ys[i] < min_y {
            ys[i] = min_y;
        }
        if drt_mode != DrtMode::Standard {
            let max_y = (1.18 - 0.02 * (1.0 - rs[i].clamp(0.0, 1.0))).max(ys[i - 1]);
            ys[i] = ys[i].min(max_y);
        }
    }

    // Build PCHIP knots in u = sqrt(x) domain from r_0 to 1.0, with C1 filmic power-toe on [0, r_0]
    // whenever shadows are being lifted on a scene that actually contains dark shadows!
    let r_first = rs[0];
    let y_first = ys[0];
    let r_last = rs[m - 1];
    let y_last = ys[m - 1];
    // Only extrapolate slope from p95 when p95 actually passed validation AND lies in the true
    // upper highlight range (r_last >= 0.45), capping y_one at 1.0 unless y_last >= 0.92 so
    // midtone shadow-lift slopes on night/backlit scenes NEVER blow out top-5% highlights!
    let mut y_one = if p95_accepted && m >= 2 && r_last >= 0.45 && (r_last - rs[m - 2]) > 0.02 {
        let s_hi = ((y_last - ys[m - 2]) / (r_last - rs[m - 2])).clamp(0.55, 1.45);
        // Preserve AgX/OpenDRT filmic highlight rolloff instead of inverting their shoulder up to 1.60x.
        let hi_cap = if y_last >= 0.92 {
            if drt_mode == DrtMode::Standard { 1.60 } else { 1.18 }
        } else {
            1.0
        };
        (y_last + s_hi * (1.0 - r_last)).clamp(0.72, hi_cap)
    } else if y_last >= 0.95 {
        let hi_cap = if drt_mode == DrtMode::Standard { 1.60 } else { 1.18 };
        (y_last + (1.0 - r_last)).min(hi_cap)
    } else if y_last >= r_last {
        1.0
    } else {
        (y_last + (1.0 - r_last) * 1.05).clamp(0.72, 1.0)
    };
    let min_tail_s = if drt_mode != DrtMode::Standard && y_last >= 1.12 { 0.03 } else { 0.10 };
    y_one = y_one.max(y_last + min_tail_s * (1.0 - r_last));
    if drt_mode != DrtMode::Standard {
        y_one = y_one.min(1.18).max(y_last);
    }

    let mut us = Vec::with_capacity(m + 1);
    let mut knot_ys = Vec::with_capacity(m + 1);
    for i in 0..m {
        us.push(rs[i].sqrt());
        knot_ys.push(ys[i]);
    }
    if r_last < 0.995 {
        us.push(1.0);
        knot_ys.push(y_one);
    } else if let Some(last_y) = knot_ys.last_mut() {
        *last_y = y_one;
    }
    let mut ds = compute_pchip_tangents(&us, &knot_ys);
    let s_secant = (y_first / r_first.max(1e-5)).clamp(0.005, ADRC_MAX_SHADOW_GAIN);
    // Smooth ACES/OpenDRT filmic flare toe on [0, r_first] whenever lifting dark shadows:
    //   y(x) = s_secant * x * (x / (x + beta)) * ((r_first + beta) / r_first)
    // Leaves mid-shadows (x = 0.05) 98%+ intact while driving dy/dx -> 0 at x -> 0 so high-ISO
    // black-floor noise is NEVER amplified, and leaves bright/foggy scenes (vs[0] > 0.14) untouched!
    let use_flare_toe = s_secant > 1.25 && vs[0] <= 0.14;
    let read_beta = noise_budget.map_or(0.0f32, |b| {
        let lsc = b.lsc_typ.clamp(1.0, 4.0);
        6.0 * ((b.noise_o * lsc * lsc) / b.n_eff.max(1.0)).max(0.0).sqrt()
    });
    let beta_flare = if use_flare_toe {
        (0.0025 * (s_secant - 1.0).clamp(0.0, 2.0)).max(read_beta).min(0.025)
    } else {
        0.0
    };
    if !ds.is_empty() && !us.is_empty() {
        let dy_dx_first = if use_flare_toe {
            s_secant * (1.0 + beta_flare / (r_first + beta_flare).max(1e-5))
        } else {
            s_secant
        };
        let u_toe_slope = 2.0 * dy_dx_first * us[0];
        ds[0] = ds[0].min(u_toe_slope * 1.15);
    }

    // Bake strictly-monotonic 65-pt sqrt-spaced ADRC LUT.
    let mut adrc_lut = [0.0f32; 65];
    let mut prev = 0.0f32;
    let mut max_dev = 0.0f32;
    for (i, slot) in adrc_lut.iter_mut().enumerate() {
        let u = i as f32 / 64.0;
        let x = u * u;
        let val = if i == 0 {
            0.0
        } else if x <= r_first {
            if use_flare_toe {
                s_secant * x * (x / (x + beta_flare)) * ((r_first + beta_flare) / r_first.max(1e-6))
            } else {
                s_secant * x
            }
        } else {
            eval_pchip(&us, &knot_ys, &ds, u)
        };
        let clamped = val.max(prev);
        *slot = clamped;
        prev = clamped;
        max_dev = max_dev.max((clamped - x).abs());
    }
    adrc_lut[0] = 0.0;

    let mut fit_err = 0.0f32;
    for &(r, v, _, w, _) in &merged {
        let xa = eval_adrc_lut(r, &adrc_lut);
        let d = eval_adrc_target_gray(xa, drt_mode, base_hal, space) - v;
        fit_err += w * d * d;
    }
    let fit_rmse = (fit_err / w_tot.max(1e-6)).sqrt();

    if base_rmse < 0.008 && max_dev < 0.015 && (!pin_black || black_base_err < 0.012) {
        let mut id = AdrcFit::identity(0.0);
        id.rmse_lsb = base_rmse * 255.0;
        return Some(id);
    }

    // Compute true NET displayed shadow lift at x = 0.05 through the active target curve!
    let xa05 = eval_adrc_lut(0.05, &adrc_lut);
    let oetf05 = eval_adrc_target_gray(xa05, drt_mode, base_hal, space);
    let lin05 = oetf_to_linear(oetf05, space);
    let g_net05 = (lin05 / 0.05).max(1.0);
    let hal_jac_ev = if base_hal.is_some_and(is_steep_hal_curve) && g_net05 > 1.15 {
        0.15
    } else {
        0.0
    };
    let net_shadow_lift_ev = (g_net05.log2() * 0.50 + hal_jac_ev).clamp(0.0, 2.0);

    let (shadow_jac, shadow_knee_y) =
        compute_shadow_jacobian_summary(&adrc_lut, drt_mode, base_hal, space);

    Some(AdrcFit {
        adrc_lut,
        applied: true,
        extra_ev: 0.0,
        net_shadow_lift_ev,
        shadow_jac,
        shadow_knee_y,
        rmse_lsb: fit_rmse * 255.0,
        spatial_corr: 0.0,
        k_exp: adrc_lut[64],
        g_shadow: xa05 / 0.05,
        x0: 0.05,
    })
}

fn fit_adrc_lut_from_pairs(
    raw_q: &[f32; 9],
    vf_q: &[f32; 9],
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> Option<AdrcFit> {
    fit_adrc_lut_from_slices(raw_q, vf_q, drt_mode, base_hal, space, None)
}

/// Fits chromaticity-preserving 65-pt `sqrt`-spaced `AdrcFit` matching live viewfinder quantiles.
pub fn fit_viewfinder_adrc_luma(
    raw_q: &[f32; 9],
    vf_q: &[f32; 9],
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
) -> AdrcFit {
    fit_adrc_lut_from_pairs(raw_q, vf_q, drt_mode, base_hal, space)
        .unwrap_or_else(|| AdrcFit::identity(0.0))
}

/// Up-to-2-pass fixed-point Jensen residual refinement over `32×24` (`768 px`) subsampled linear
/// P3 RGB samples (`< 0.14 ms` CPU): simulates the exact per-channel HAL tonemap OR AgX/OpenDrt
/// curve with strict monotonic RMSE guard on every pass!
#[allow(clippy::too_many_arguments)]
fn refine_adrc_jensen_1pass_slices(
    initial: AdrcFit,
    raw_q: &[f32],
    vf_q: &[f32],
    samples_32x24: &[[f32; 3]],
    drt_mode: DrtMode,
    base_hal: Option<&[f32; 65]>,
    space: OutputColorSpace,
    preview_space: OutputColorSpace,
    noise_budget: Option<AdrcNoiseBudget>,
) -> AdrcFit {
    let n = raw_q.len();
    if !initial.applied || samples_32x24.len() < 64 || !matches!(n, 9 | 11 | 12) || vf_q.len() != n {
        return initial;
    }
    if drt_mode == DrtMode::Standard && base_hal.is_none() {
        return initial;
    }
    let has_dark = n >= 11;
    let has_p95 = n == 12;
    let main_start = if has_dark { 2 } else { 0 };
    let main_end = if has_p95 { 11 } else { n };
    let use_ext_srgb = preview_space == OutputColorSpace::Srgb && space == OutputColorSpace::DisplayP3;
    let lw = lum_weights(space);
    let sim_pixel = |c: [f32; 3], fit: &AdrcFit| -> f32 {
        let exp = apply_adrc_ltm_luma_ratio(c, fit, None, space);
        let oetf = if drt_mode == DrtMode::Standard {
            let tm = base_hal.unwrap();
            let sdr = apply_standard_hal_linear_for_space(exp, 1.0, space);
            if use_ext_srgb {
                apply_hal_tonemap_per_channel_ext_srgb_to_p3_oetf(sdr, tm)
            } else {
                apply_hal_tonemap_per_channel(sdr, tm)
            }
        } else {
            let sdr = apply_drt_linear_for_space(exp, drt_mode, 1.0, space);
            [
                linear_to_oetf(sdr[0], space),
                linear_to_oetf(sdr[1], space),
                linear_to_oetf(sdr[2], space),
            ]
        };
        let r = oetf_to_linear(oetf[0], space);
        let g = oetf_to_linear(oetf[1], space);
        let b = oetf_to_linear(oetf[2], space);
        let y = (lw[0] * r + lw[1] * g + lw[2] * b).max(0.0);
        let mx = r.max(g).max(b).max(0.0);
        linear_to_oetf(0.85 * y + 0.15 * mx, space)
    };
    fn slice_from_q12(q12: &[f32; 12], n: usize) -> &[f32] {
        match n {
            12 => &q12[..],
            11 => &q12[0..11],
            _ => &q12[2..11],
        }
    }
    let vf_hi_cap = if drt_mode == DrtMode::Standard { 0.96f32 } else { 0.84f32 };
    let vf_p95_cap = if drt_mode == DrtMode::Standard { 0.985f32 } else { 0.84f32 };
    let is_valid_idx = |i: usize| -> bool {
        if i < main_start {
            (0.00025..=0.92).contains(&raw_q[i]) && (0.0..=vf_hi_cap).contains(&vf_q[i])
        } else if i >= main_end {
            (0.01..=0.98).contains(&raw_q[i]) && (0.05..=vf_p95_cap).contains(&vf_q[i])
        } else {
            (0.001..=0.92).contains(&raw_q[i]) && (0.015..=vf_hi_cap).contains(&vf_q[i])
        }
    };

    let step_damp = if drt_mode == DrtMode::Standard { 0.85f32 } else { 0.65f32 };
    let mut sim_vals = Vec::with_capacity(samples_32x24.len());
    let mut cur = initial;
    // Use toe-preserved goal below v = 0.45 on AgX/OpenDRT so Jensen refinement never fights back
    // against filmic toe preservation!
    let vf_goal: Vec<f32> = vf_q
        .iter()
        .map(|&v| {
            if drt_mode != DrtMode::Standard && v < 0.45 {
                let y_t = target_linear_for_adrc_knot(v, drt_mode, base_hal, space);
                eval_adrc_target_gray(y_t, drt_mode, base_hal, space)
            } else {
                v
            }
        })
        .collect();
    let mut vf_target = vf_q.to_vec();

    for &c in samples_32x24 {
        sim_vals.push(sim_pixel(c, &cur));
    }
    let mut cur_q12 = quantiles_12(&mut sim_vals);
    let mut cur_rmse = {
        let s = slice_from_q12(&cur_q12, n);
        let (mut err, mut cnt) = (0.0f32, 0.0f32);
        for i in 0..n {
            if is_valid_idx(i) {
                let d = vf_goal[i] - s[i];
                err += d * d;
                cnt += 1.0;
            }
        }
        if cnt < 3.0 {
            return initial;
        }
        (err / cnt).sqrt()
    };
    cur.rmse_lsb = cur_rmse * 255.0;

    for pass in 0..2 {
        if cur_rmse < 0.0025 {
            break;
        }
        let s = slice_from_q12(&cur_q12, n);
        let damp = if pass == 0 { step_damp } else { step_damp * 0.75 };
        for i in 0..n {
            if is_valid_idx(i) {
                let d = vf_goal[i] - s[i];
                let lo = if i < main_start { 0.0 } else if i >= main_end { 0.05 } else { 0.015 };
                let hi = if i >= main_end { 0.985 } else { 0.96 };
                vf_target[i] = (vf_target[i] + d * damp).clamp(lo, hi);
            }
        }
        let Some(mut cand) =
            fit_adrc_lut_from_slices(raw_q, &vf_target, drt_mode, base_hal, space, noise_budget)
        else {
            break;
        };
        sim_vals.clear();
        for &c in samples_32x24 {
            sim_vals.push(sim_pixel(c, &cand));
        }
        let cand_q12 = quantiles_12(&mut sim_vals);
        let s2 = slice_from_q12(&cand_q12, n);
        let (mut err_after, mut cnt) = (0.0f32, 0.0f32);
        for i in 0..n {
            if is_valid_idx(i) {
                let d = vf_goal[i] - s2[i];
                err_after += d * d;
                cnt += 1.0;
            }
        }
        let rmse_after = (err_after / cnt.max(1.0)).sqrt();
        if rmse_after < cur_rmse - 1e-4 {
            cand.rmse_lsb = rmse_after * 255.0;
            cur = cand;
            cur_q12 = cand_q12;
            cur_rmse = rmse_after;
        } else {
            break;
        }
    }
    cur
}

/// Complete scene statistics sampled in a single `< 0.15 ms` pass over a `64×48` grid:
/// - 9-percentile `[p10..p90]`, 11-percentile `[p02, p05, p10..p90]`, AND 12-percentile
///   `[p02, p05, p10..p90, p95]` linear luminance quantiles
/// - `64×48` linear luminance grid for correlation-gated 2D Viewfinder Spatial LTM
/// - `16×12` linear Display P3 RGB cell means for closed-form 3×3 Tikhonov-IRLS Color Sync (`M_sync`)
/// - `32×24` (`768`) subsampled linear RGB pixels for 2-pass fixed-point Jensen refinement
/// - Full-frame `16×12×8` Bilateral LTM Grid (zero GPU stripe seams).
#[derive(Debug, Clone)]
pub struct RawSceneStats {
    pub quantiles: [f32; 9],
    pub quantiles_11: [f32; 11],
    pub quantiles_12: [f32; 12],
    pub y_grid_64x48: Vec<f32>,
    pub rgb_grid_64x48: Vec<[f32; 3]>,
    /// Cell-wide top-2 average specular probe RGB (immune to single hot pixels; preserves ADRC/LTM invariance).
    pub peak_grid_64x48: Vec<[f32; 3]>,
    pub rgb_grid_16x12: Vec<[f32; 3]>,
    pub samples_32x24: Vec<[f32; 3]>,
    pub ltm_grid: BilateralLtmGrid,
}

#[inline]
fn top2_avg_rgb(probes: &[[f32; 3]; 5]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let mut hi1 = 0.0f32;
        let mut hi2 = 0.0f32;
        for p in probes {
            let v = if p[ch].is_finite() { p[ch].max(0.0) } else { 0.0 };
            if v >= hi1 {
                hi2 = hi1;
                hi1 = v;
            } else if v > hi2 {
                hi2 = v;
            }
        }
        out[ch] = 0.5 * (hi1 + hi2);
    }
    out
}

struct AdrcRowResult {
    y_row: Vec<f32>,
    rgb_row: Vec<[f32; 3]>,
    peak_row: Vec<[f32; 3]>,
    cell_rgb: Vec<[f32; 3]>,
    s32: Vec<[f32; 3]>,
    keep_s32: bool,
}

#[inline]
fn unpack_raw_sample(packed: &[u8], x: usize, y: usize, width: usize, stride: usize, fmt: RawFormat) -> f32 {
    let rb = y * stride;
    match fmt {
        RawFormat::Raw10Mipi => {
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
        RawFormat::Raw12Mipi => {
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
        RawFormat::Raw16Unpacked => {
            let b = rb + x * 2;
            let lo = packed.get(b).copied().unwrap_or(0);
            let hi = packed.get(b + 1).copied().unwrap_or(0);
            u16::from_le_bytes([lo, hi]) as f32
        }
    }
}

fn quantiles_12(samples: &mut [f32]) -> [f32; 12] {
    if samples.is_empty() {
        return [0.0; 12];
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    const PCTS: [f32; 12] = [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95];
    let mut out = [0.0f32; 12];
    for (k, slot) in out.iter_mut().enumerate() {
        let idx = ((PCTS[k] * (n - 1) as f32).round() as usize).min(n - 1);
        *slot = samples[idx];
    }
    out
}

#[inline]
fn quantiles_11_from_12(q12: &[f32; 12]) -> [f32; 11] {
    let mut out = [0.0f32; 11];
    out.copy_from_slice(&q12[0..11]);
    out
}

#[inline]
fn quantiles_9_from_12(q12: &[f32; 12]) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    out.copy_from_slice(&q12[2..11]);
    out
}

fn empty_raw_scene_stats() -> RawSceneStats {
    RawSceneStats {
        quantiles: [0.0; 9],
        quantiles_11: [0.0; 11],
        quantiles_12: [0.0; 12],
        y_grid_64x48: Vec::new(),
        rgb_grid_64x48: Vec::new(),
        peak_grid_64x48: Vec::new(),
        rgb_grid_16x12: Vec::new(),
        samples_32x24: Vec::new(),
        ltm_grid: BilateralLtmGrid::default(),
    }
}

fn zoom_crop_bounds(w: usize, h: usize, digital_zoom: f32) -> (usize, usize, usize, usize) {
    let z = if digital_zoom.is_finite() { digital_zoom.clamp(1.0, 8.0) } else { 1.0 };
    if z <= 1.01 {
        return (0, 0, w, h);
    }
    let cw = ((w as f32 / z).round() as usize).clamp(4.min(w), w);
    let ch = ((h as f32 / z).round() as usize).clamp(4.min(h), h);
    let x0 = (w - cw) / 2;
    let y0 = (h - ch) / 2;
    (x0, y0, cw, ch)
}

/// Samples full `RawSceneStats` (`64×48` signed `4×4` Bayer patch average -> 12/11/9-pt quantiles +
/// `16×12` RGB cell grid + `32×24` RGB samples + `16×12×8` Bilateral LTM Grid) directly from
/// packed MIPI RAW10/12/16 in `< 0.15 ms`.
/// Signed `4×4` averaging BEFORE `>= 0` clamp eliminates high-ISO half-normal black-floor bias!
pub fn sample_raw_scene_stats_packed(
    packed: &[u8],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
    space: OutputColorSpace,
) -> RawSceneStats {
    sample_raw_scene_stats_packed_with_row_bias(packed, rad, ccm, ev_gain, digital_zoom, space, None)
}

/// Packed raw scene-stats sampler with optional SINGLE-frame physical row-banding bias (`2 * height`
/// interleaved `[even_x, odd_x]`) applied identically to CPU `apply_row_banding_linear`.
pub fn sample_raw_scene_stats_packed_with_row_bias(
    packed: &[u8],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
    space: OutputColorSpace,
    row_bias: Option<&[f32]>,
) -> RawSceneStats {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let stride = rad.row_stride as usize;
    if w < 4 || h < 4 || stride == 0 {
        return empty_raw_scene_stats();
    }
    let active_bias = row_bias.filter(|b| b.len() >= h * 2);
    let (x0, y0, cw, ch) = zoom_crop_bounds(w, h, digital_zoom);
    let wb = rad.wb_gains();
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let lw = lum_weights(space);
    let ccm64 = [
        [ccm[0][0] as f64, ccm[0][1] as f64, ccm[0][2] as f64],
        [ccm[1][0] as f64, ccm[1][1] as f64, ccm[1][2] as f64],
        [ccm[2][0] as f64, ccm[2][1] as f64, ccm[2][2] as f64],
    ];
    let patch = if cw >= 1024 && ch >= 1024 {
        8usize
    } else if cw >= 512 && ch >= 512 {
        4usize
    } else {
        2usize
    };
    let inv_rb = 1.0 / ((patch / 2) * (patch / 2)) as f32;
    let inv_g = 0.5 * inv_rb;
    const GW: usize = 64;
    const GH: usize = 48;
    let row_results: Vec<Box<AdrcRowResult>> = (0..GH)
        .into_par_iter()
        .map(|gy| {
            let qy = ((y0 + (gy * ch.saturating_sub(patch)) / (GH - 1)) & !1).min(h - patch);
            let cell_y0 = y0 + (gy * ch) / GH;
            let cell_y1 = (y0 + ((gy + 1) * ch) / GH).max(cell_y0 + 2).min(h);
            let cell_h = cell_y1 - cell_y0;
            let mut y_row = vec![0.0f32; GW];
            let mut rgb_row = vec![[0.0f32; 3]; GW];
            let mut peak_row = vec![[0.0f32; 3]; GW];
            let mut cell_rgb = vec![[0.0f32; 3]; VF_LTM_W];
            let mut s32 = vec![[0.0f32; 3]; GW / 2];
            let keep_s32 = (gy & 1) == 0;
            for gx in 0..GW {
                let qx = ((x0 + (gx * cw.saturating_sub(patch)) / (GW - 1)) & !1).min(w - patch);
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for dy in 0..patch {
                    let sy = qy + dy;
                    let vf = sy as f32 * inv_h;
                    for dx in 0..patch {
                        let sx = qx + dx;
                        let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                        let col = rad.cfa_pattern.color_at(sx as u32, sy as u32) as usize;
                        let dn = unpack_raw_sample(packed, sx, sy, w, stride, rad.raw_format);
                        let bl = rad.black_level_cfa[ph];
                        let wl = rad.white_level_cfa[ph];
                        let mut lin = (dn - bl) / (wl - bl).max(1.0);
                        if let Some(rb) = active_bias {
                            let b_val = rb[sy * 2 + (sx & 1)];
                            if b_val != 0.0 {
                                let wt = crate::row_banding::row_banding_dark_weight(lin);
                                if wt > 0.0 {
                                    lin -= wt * b_val;
                                }
                            }
                        }
                        let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, vf);
                        let val = lin * lsc * wb[col];
                        match col {
                            0 => r += val,
                            1 => g += val,
                            _ => b += val,
                        }
                    }
                }
                // Keep patch mean signed through CCM to eliminate high-ISO half-normal black-floor bias!
                let p_cam = [
                    (r * inv_rb) as f64,
                    (g * inv_g) as f64,
                    (b * inv_rb) as f64,
                ];
                let out = mat3_vec(ccm64, p_cam);
                let c = [
                    out[0] as f32 * ev_gain,
                    out[1] as f32 * ev_gain,
                    out[2] as f32 * ev_gain,
                ];
                let c_pos = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
                rgb_row[gx] = c_pos;
                let cell_x0 = x0 + (gx * cw) / GW;
                let cell_x1 = (x0 + ((gx + 1) * cw) / GW).max(cell_x0 + 2).min(w);
                let cell_w = cell_x1 - cell_x0;
                let mut probes = [c_pos; 5];
                let qcoords = [
                    ((cell_x0 + cell_w / 4) & !1, (cell_y0 + cell_h / 4) & !1),
                    ((cell_x0 + (cell_w * 3) / 4) & !1, (cell_y0 + cell_h / 4) & !1),
                    ((cell_x0 + cell_w / 4) & !1, (cell_y0 + (cell_h * 3) / 4) & !1),
                    ((cell_x0 + (cell_w * 3) / 4) & !1, (cell_y0 + (cell_h * 3) / 4) & !1),
                ];
                for (pi, &(px0, py0)) in qcoords.iter().enumerate() {
                    let px = px0.min(w - 2);
                    let py = py0.min(h - 2);
                    let (mut qr, mut qg, mut qb) = (0.0f32, 0.0f32, 0.0f32);
                    for dy in 0..2 {
                        let sy = py + dy;
                        let vf = sy as f32 * inv_h;
                        for dx in 0..2 {
                            let sx = px + dx;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32) as usize;
                            let dn = unpack_raw_sample(packed, sx, sy, w, stride, rad.raw_format);
                            let bl = rad.black_level_cfa[ph];
                            let wl = rad.white_level_cfa[ph];
                            let mut lin = (dn - bl) / (wl - bl).max(1.0);
                            if let Some(rb) = active_bias {
                                let b_val = rb[sy * 2 + (sx & 1)];
                                if b_val != 0.0 {
                                    let wt = crate::row_banding::row_banding_dark_weight(lin);
                                    if wt > 0.0 {
                                        lin -= wt * b_val;
                                    }
                                }
                            }
                            let val = lin * rad.sample_lsc(ph, sx as f32 * inv_w, vf) * wb[col];
                            match col {
                                0 => qr += val,
                                1 => qg += val,
                                _ => qb += val,
                            }
                        }
                    }
                    let qout = mat3_vec(ccm64, [qr as f64, (0.5 * qg) as f64, qb as f64]);
                    probes[pi + 1] = [
                        (qout[0] as f32 * ev_gain).max(0.0),
                        (qout[1] as f32 * ev_gain).max(0.0),
                        (qout[2] as f32 * ev_gain).max(0.0),
                    ];
                }
                peak_row[gx] = top2_avg_rgb(&probes);
                let cx = gx >> 2;
                cell_rgb[cx][0] += c[0];
                cell_rgb[cx][1] += c[1];
                cell_rgb[cx][2] += c[2];
                let y_in = (lw[0] * c[0] + lw[1] * c[1] + lw[2] * c[2]).max(0.0);
                let max_c = c[0].max(c[1]).max(c[2]).max(0.0);
                y_row[gx] = 0.85 * y_in + 0.15 * max_c;
                if keep_s32 && (gx & 1) == 0 {
                    s32[gx >> 1] = c;
                }
            }
            Box::new(AdrcRowResult {
                y_row,
                rgb_row,
                peak_row,
                cell_rgb,
                s32,
                keep_s32,
            })
        })
        .collect();
    let mut y_grid = Vec::with_capacity(GW * GH);
    let mut rgb_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut peak_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut rgb_grid_16x12 = vec![[0.0f32; 3]; VF_LTM_LEN];
    let mut samples_32x24 = Vec::with_capacity((GW / 2) * (GH / 2));
    for (gy, row) in row_results.into_iter().enumerate() {
        y_grid.extend_from_slice(&row.y_row);
        rgb_grid_64x48.extend_from_slice(&row.rgb_row);
        peak_grid_64x48.extend_from_slice(&row.peak_row);
        let cell_row = (gy >> 2) * VF_LTM_W;
        for cx in 0..VF_LTM_W {
            rgb_grid_16x12[cell_row + cx][0] += row.cell_rgb[cx][0];
            rgb_grid_16x12[cell_row + cx][1] += row.cell_rgb[cx][1];
            rgb_grid_16x12[cell_row + cx][2] += row.cell_rgb[cx][2];
        }
        if row.keep_s32 {
            samples_32x24.extend_from_slice(&row.s32);
        }
    }
    for cell in &mut rgb_grid_16x12 {
        cell[0] = (cell[0] * (1.0 / 16.0)).max(0.0);
        cell[1] = (cell[1] * (1.0 / 16.0)).max(0.0);
        cell[2] = (cell[2] * (1.0 / 16.0)).max(0.0);
    }
    let ltm_grid = BilateralLtmGrid::build_from_grid(&y_grid, GW, GH);
    let y_grid_64x48 = y_grid.clone();
    let quantiles_12 = quantiles_12(&mut y_grid);
    let quantiles_11 = quantiles_11_from_12(&quantiles_12);
    let quantiles = quantiles_9_from_12(&quantiles_12);
    RawSceneStats { quantiles, quantiles_11, quantiles_12, y_grid_64x48, rgb_grid_64x48, peak_grid_64x48, rgb_grid_16x12, samples_32x24, ltm_grid }
}

/// Samples full `RawSceneStats` from pre-normalized signed linear Bayer `f32` in `< 0.15 ms`.
pub fn sample_raw_scene_stats_linear(
    linear_bayer: &[f32],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
    space: OutputColorSpace,
) -> RawSceneStats {
    sample_raw_scene_stats_linear_with_row_bias(linear_bayer, rad, ccm, ev_gain, digital_zoom, space, None)
}

/// Linear Bayer scene-stats sampler with optional SINGLE-frame physical row-banding bias (`2 * height`
/// interleaved `[even_x, odd_x]`) applied identically to CPU `apply_row_banding_linear`.
pub fn sample_raw_scene_stats_linear_with_row_bias(
    linear_bayer: &[f32],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
    space: OutputColorSpace,
    row_bias: Option<&[f32]>,
) -> RawSceneStats {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if w < 4 || h < 4 || linear_bayer.len() < w * h {
        return empty_raw_scene_stats();
    }
    let active_bias = row_bias.filter(|b| b.len() >= h * 2);
    let (x0, y0, cw, ch) = zoom_crop_bounds(w, h, digital_zoom);
    let wb = rad.wb_gains();
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let lw = lum_weights(space);
    let ccm64 = [
        [ccm[0][0] as f64, ccm[0][1] as f64, ccm[0][2] as f64],
        [ccm[1][0] as f64, ccm[1][1] as f64, ccm[1][2] as f64],
        [ccm[2][0] as f64, ccm[2][1] as f64, ccm[2][2] as f64],
    ];
    let patch = if cw >= 1024 && ch >= 1024 {
        8usize
    } else if cw >= 512 && ch >= 512 {
        4usize
    } else {
        2usize
    };
    let inv_rb = 1.0 / ((patch / 2) * (patch / 2)) as f32;
    let inv_g = 0.5 * inv_rb;
    const GW: usize = 64;
    const GH: usize = 48;
    let row_results: Vec<Box<AdrcRowResult>> = (0..GH)
        .into_par_iter()
        .map(|gy| {
            let qy = ((y0 + (gy * ch.saturating_sub(patch)) / (GH - 1)) & !1).min(h - patch);
            let cell_y0 = y0 + (gy * ch) / GH;
            let cell_y1 = (y0 + ((gy + 1) * ch) / GH).max(cell_y0 + 2).min(h);
            let cell_h = cell_y1 - cell_y0;
            let mut y_row = vec![0.0f32; GW];
            let mut rgb_row = vec![[0.0f32; 3]; GW];
            let mut peak_row = vec![[0.0f32; 3]; GW];
            let mut cell_rgb = vec![[0.0f32; 3]; VF_LTM_W];
            let mut s32 = vec![[0.0f32; 3]; GW / 2];
            let keep_s32 = (gy & 1) == 0;
            for gx in 0..GW {
                let qx = ((x0 + (gx * cw.saturating_sub(patch)) / (GW - 1)) & !1).min(w - patch);
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for dy in 0..patch {
                    let sy = qy + dy;
                    let vf = sy as f32 * inv_h;
                    for dx in 0..patch {
                        let sx = qx + dx;
                        let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                        let col = rad.cfa_pattern.color_at(sx as u32, sy as u32) as usize;
                        let mut lin = linear_bayer[sy * w + sx];
                        if let Some(rb) = active_bias {
                            let b_val = rb[sy * 2 + (sx & 1)];
                            if b_val != 0.0 {
                                let wt = crate::row_banding::row_banding_dark_weight(lin);
                                if wt > 0.0 {
                                    lin -= wt * b_val;
                                }
                            }
                        }
                        let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, vf);
                        let val = lin * lsc * wb[col];
                        match col {
                            0 => r += val,
                            1 => g += val,
                            _ => b += val,
                        }
                    }
                }
                let p_cam = [
                    (r * inv_rb) as f64,
                    (g * inv_g) as f64,
                    (b * inv_rb) as f64,
                ];
                let out = mat3_vec(ccm64, p_cam);
                let c = [
                    out[0] as f32 * ev_gain,
                    out[1] as f32 * ev_gain,
                    out[2] as f32 * ev_gain,
                ];
                let c_pos = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
                rgb_row[gx] = c_pos;
                let cell_x0 = x0 + (gx * cw) / GW;
                let cell_x1 = (x0 + ((gx + 1) * cw) / GW).max(cell_x0 + 2).min(w);
                let cell_w = cell_x1 - cell_x0;
                let mut probes = [c_pos; 5];
                let qcoords = [
                    ((cell_x0 + cell_w / 4) & !1, (cell_y0 + cell_h / 4) & !1),
                    ((cell_x0 + (cell_w * 3) / 4) & !1, (cell_y0 + cell_h / 4) & !1),
                    ((cell_x0 + cell_w / 4) & !1, (cell_y0 + (cell_h * 3) / 4) & !1),
                    ((cell_x0 + (cell_w * 3) / 4) & !1, (cell_y0 + (cell_h * 3) / 4) & !1),
                ];
                for (pi, &(px0, py0)) in qcoords.iter().enumerate() {
                    let px = px0.min(w - 2);
                    let py = py0.min(h - 2);
                    let (mut qr, mut qg, mut qb) = (0.0f32, 0.0f32, 0.0f32);
                    for dy in 0..2 {
                        let sy = py + dy;
                        let vf = sy as f32 * inv_h;
                        for dx in 0..2 {
                            let sx = px + dx;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32) as usize;
                            let mut lin = linear_bayer[sy * w + sx];
                            if let Some(rb) = active_bias {
                                let b_val = rb[sy * 2 + (sx & 1)];
                                if b_val != 0.0 {
                                    let wt = crate::row_banding::row_banding_dark_weight(lin);
                                    if wt > 0.0 {
                                        lin -= wt * b_val;
                                    }
                                }
                            }
                            let val = lin * rad.sample_lsc(ph, sx as f32 * inv_w, vf) * wb[col];
                            match col {
                                0 => qr += val,
                                1 => qg += val,
                                _ => qb += val,
                            }
                        }
                    }
                    let qout = mat3_vec(ccm64, [qr as f64, (0.5 * qg) as f64, qb as f64]);
                    probes[pi + 1] = [
                        (qout[0] as f32 * ev_gain).max(0.0),
                        (qout[1] as f32 * ev_gain).max(0.0),
                        (qout[2] as f32 * ev_gain).max(0.0),
                    ];
                }
                peak_row[gx] = top2_avg_rgb(&probes);
                let cx = gx >> 2;
                cell_rgb[cx][0] += c[0];
                cell_rgb[cx][1] += c[1];
                cell_rgb[cx][2] += c[2];
                let y_in = (lw[0] * c[0] + lw[1] * c[1] + lw[2] * c[2]).max(0.0);
                let max_c = c[0].max(c[1]).max(c[2]).max(0.0);
                y_row[gx] = 0.85 * y_in + 0.15 * max_c;
                if keep_s32 && (gx & 1) == 0 {
                    s32[gx >> 1] = c;
                }
            }
            Box::new(AdrcRowResult {
                y_row,
                rgb_row,
                peak_row,
                cell_rgb,
                s32,
                keep_s32,
            })
        })
        .collect();
    let mut y_grid = Vec::with_capacity(GW * GH);
    let mut rgb_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut peak_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut rgb_grid_16x12 = vec![[0.0f32; 3]; VF_LTM_LEN];
    let mut samples_32x24 = Vec::with_capacity((GW / 2) * (GH / 2));
    for (gy, row) in row_results.into_iter().enumerate() {
        y_grid.extend_from_slice(&row.y_row);
        rgb_grid_64x48.extend_from_slice(&row.rgb_row);
        peak_grid_64x48.extend_from_slice(&row.peak_row);
        let cell_row = (gy >> 2) * VF_LTM_W;
        for cx in 0..VF_LTM_W {
            rgb_grid_16x12[cell_row + cx][0] += row.cell_rgb[cx][0];
            rgb_grid_16x12[cell_row + cx][1] += row.cell_rgb[cx][1];
            rgb_grid_16x12[cell_row + cx][2] += row.cell_rgb[cx][2];
        }
        if row.keep_s32 {
            samples_32x24.extend_from_slice(&row.s32);
        }
    }
    for cell in &mut rgb_grid_16x12 {
        cell[0] = (cell[0] * (1.0 / 16.0)).max(0.0);
        cell[1] = (cell[1] * (1.0 / 16.0)).max(0.0);
        cell[2] = (cell[2] * (1.0 / 16.0)).max(0.0);
    }
    let ltm_grid = BilateralLtmGrid::build_from_grid(&y_grid, GW, GH);
    let y_grid_64x48 = y_grid.clone();
    let quantiles_12 = quantiles_12(&mut y_grid);
    let quantiles_11 = quantiles_11_from_12(&quantiles_12);
    let quantiles = quantiles_9_from_12(&quantiles_12);
    RawSceneStats { quantiles, quantiles_11, quantiles_12, y_grid_64x48, rgb_grid_64x48, peak_grid_64x48, rgb_grid_16x12, samples_32x24, ltm_grid }
}

/// Samples full `RawSceneStats` from already-demosaiced camera RGB in `< 0.15 ms`.
pub fn sample_raw_scene_stats_cam_rgb(
    camera_rgb: &[[f32; 3]],
    w: u32,
    h: u32,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
    space: OutputColorSpace,
) -> RawSceneStats {
    let wu = w as usize;
    let hu = h as usize;
    if wu < 2 || hu < 2 || camera_rgb.len() < wu * hu {
        return empty_raw_scene_stats();
    }
    let (x0, y0, cw, ch) = zoom_crop_bounds(wu, hu, digital_zoom);
    let lw = lum_weights(space);
    let ccm64 = [
        [ccm[0][0] as f64, ccm[0][1] as f64, ccm[0][2] as f64],
        [ccm[1][0] as f64, ccm[1][1] as f64, ccm[1][2] as f64],
        [ccm[2][0] as f64, ccm[2][1] as f64, ccm[2][2] as f64],
    ];
    const GW: usize = 64;
    const GH: usize = 48;
    let mut y_grid = Vec::with_capacity(GW * GH);
    let mut rgb_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut peak_grid_64x48 = Vec::with_capacity(GW * GH);
    let mut rgb_grid_16x12 = vec![[0.0f32; 3]; VF_LTM_LEN];
    let mut samples_32x24 = Vec::with_capacity((GW / 2) * (GH / 2));
    for gy in 0..GH {
        let sy = (y0 + (gy * ch.saturating_sub(2)) / (GH - 1)).min(hu - 2);
        let cell_y0 = y0 + (gy * ch) / GH;
        let cell_y1 = (y0 + ((gy + 1) * ch) / GH).max(cell_y0 + 1).min(hu);
        let cell_h = cell_y1 - cell_y0;
        let cell_row = (gy >> 2) * VF_LTM_W;
        for gx in 0..GW {
            let sx = (x0 + (gx * cw.saturating_sub(2)) / (GW - 1)).min(wu - 2);
            let p00 = camera_rgb[sy * wu + sx];
            let p10 = camera_rgb[sy * wu + sx + 1];
            let p01 = camera_rgb[(sy + 1) * wu + sx];
            let p11 = camera_rgb[(sy + 1) * wu + sx + 1];
            let p0 = [
                (0.25 * (p00[0] + p10[0] + p01[0] + p11[0])).max(0.0) as f64,
                (0.25 * (p00[1] + p10[1] + p01[1] + p11[1])).max(0.0) as f64,
                (0.25 * (p00[2] + p10[2] + p01[2] + p11[2])).max(0.0) as f64,
            ];
            let out = mat3_vec(ccm64, p0);
            let c = [
                out[0] as f32 * ev_gain,
                out[1] as f32 * ev_gain,
                out[2] as f32 * ev_gain,
            ];
            let c_pos = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
            rgb_grid_64x48.push(c_pos);
            let cell_x0 = x0 + (gx * cw) / GW;
            let cell_x1 = (x0 + ((gx + 1) * cw) / GW).max(cell_x0 + 1).min(wu);
            let cell_w = cell_x1 - cell_x0;
            let mut probes = [c_pos; 5];
            let qcoords = [
                ((cell_x0 + cell_w / 4).min(wu - 1), (cell_y0 + cell_h / 4).min(hu - 1)),
                ((cell_x0 + (cell_w * 3) / 4).min(wu - 1), (cell_y0 + cell_h / 4).min(hu - 1)),
                ((cell_x0 + cell_w / 4).min(wu - 1), (cell_y0 + (cell_h * 3) / 4).min(hu - 1)),
                ((cell_x0 + (cell_w * 3) / 4).min(wu - 1), (cell_y0 + (cell_h * 3) / 4).min(hu - 1)),
            ];
            for (pi, &(px, py)) in qcoords.iter().enumerate() {
                let qp = camera_rgb[py * wu + px];
                let qo = mat3_vec(ccm64, [qp[0].max(0.0) as f64, qp[1].max(0.0) as f64, qp[2].max(0.0) as f64]);
                probes[pi + 1] = [
                    (qo[0] as f32 * ev_gain).max(0.0),
                    (qo[1] as f32 * ev_gain).max(0.0),
                    (qo[2] as f32 * ev_gain).max(0.0),
                ];
            }
            peak_grid_64x48.push(top2_avg_rgb(&probes));
            let ci = cell_row + (gx >> 2);
            rgb_grid_16x12[ci][0] += c[0].max(0.0);
            rgb_grid_16x12[ci][1] += c[1].max(0.0);
            rgb_grid_16x12[ci][2] += c[2].max(0.0);
            let y_in = (lw[0] * c[0] + lw[1] * c[1] + lw[2] * c[2]).max(0.0);
            let max_c = c[0].max(c[1]).max(c[2]).max(0.0);
            y_grid.push(0.85 * y_in + 0.15 * max_c);
            if (gx & 1) == 0 && (gy & 1) == 0 {
                samples_32x24.push(c);
            }
        }
    }
    for cell in &mut rgb_grid_16x12 {
        cell[0] *= 1.0 / 16.0;
        cell[1] *= 1.0 / 16.0;
        cell[2] *= 1.0 / 16.0;
    }
    let ltm_grid = BilateralLtmGrid::build_from_grid(&y_grid, GW, GH);
    let y_grid_64x48 = y_grid.clone();
    let quantiles_12 = quantiles_12(&mut y_grid);
    let quantiles_11 = quantiles_11_from_12(&quantiles_12);
    let quantiles = quantiles_9_from_12(&quantiles_12);
    RawSceneStats { quantiles, quantiles_11, quantiles_12, y_grid_64x48, rgb_grid_64x48, peak_grid_64x48, rgb_grid_16x12, samples_32x24, ltm_grid }
}

/// Fast 64x48 Display P3 quantile sampler directly from packed MIPI RAW10/12/16.
pub fn sample_raw_rgb_quantiles_packed(
    packed: &[u8],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
) -> [f32; 9] {
    sample_raw_scene_stats_packed(packed, rad, ccm, ev_gain, digital_zoom, OutputColorSpace::DisplayP3)
        .quantiles
}

/// Fast 64x48 Display P3 quantile sampler from pre-normalized linear Bayer `f32`.
pub fn sample_raw_rgb_quantiles_linear(
    linear_bayer: &[f32],
    rad: &FrameRadiometry,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
) -> [f32; 9] {
    sample_raw_scene_stats_linear(linear_bayer, rad, ccm, ev_gain, digital_zoom, OutputColorSpace::DisplayP3)
        .quantiles
}

/// Fast 64x48 Display P3 quantile sampler from already-demosaiced camera RGB.
pub fn sample_raw_rgb_quantiles_cam_rgb(
    camera_rgb: &[[f32; 3]],
    w: u32,
    h: u32,
    ccm: [[f32; 3]; 3],
    ev_gain: f32,
    digital_zoom: f32,
) -> [f32; 9] {
    sample_raw_scene_stats_cam_rgb(camera_rgb, w, h, ccm, ev_gain, digital_zoom, OutputColorSpace::DisplayP3)
        .quantiles
}

/// Applies per-cell `M_sync` luminance scaling onto `stats.y_grid_64x48` so `BilateralLtmGrid::bake_spatial_gains`
/// consumes the exact post-`M_sync` luminance field used to fit `vf_spatial` (0-bit CPU/GPU parity).
pub fn scale_y_grid_by_msync(
    stats: &RawSceneStats,
    m_sync: Option<[[f32; 3]; 3]>,
    space: OutputColorSpace,
) -> Vec<f32> {
    if stats.y_grid_64x48.len() != 64 * 48 {
        return stats.y_grid_64x48.clone();
    }
    let Some(m) = m_sync else {
        return stats.y_grid_64x48.clone();
    };
    if stats.rgb_grid_16x12.len() != VF_LTM_LEN {
        return stats.y_grid_64x48.clone();
    }
    let lw = lum_weights(space);
    let m64 = [
        [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
        [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
        [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
    ];
    let mut cell_scale = [1.0f32; VF_LTM_LEN];
    for (ci, &xr) in stats.rgb_grid_16x12.iter().enumerate() {
        let y0 = (lw[0] * xr[0] + lw[1] * xr[1] + lw[2] * xr[2]).max(0.0);
        let mx0 = xr[0].max(xr[1]).max(xr[2]).max(0.0);
        let d0 = 0.85 * y0 + 0.15 * mx0;
        if d0 > 1e-4 {
            let o = mat3_vec(m64, [xr[0] as f64, xr[1] as f64, xr[2] as f64]);
            let c1 = [o[0] as f32, o[1] as f32, o[2] as f32];
            let y1 = (lw[0] * c1[0] + lw[1] * c1[1] + lw[2] * c1[2]).max(0.0);
            let mx1 = c1[0].max(c1[1]).max(c1[2]).max(0.0);
            let d1 = 0.85 * y1 + 0.15 * mx1;
            cell_scale[ci] = (d1 / d0).clamp(0.80, 1.25);
        }
    }
    let mut yg = Vec::with_capacity(64 * 48);
    for gy in 0..48usize {
        let crow = (gy >> 2) * VF_LTM_W;
        let row = gy * 64;
        for gx in 0..64usize {
            yg.push(stats.y_grid_64x48[row + gx] * cell_scale[crow + (gx >> 2)]);
        }
    }
    yg
}

/// Full Pass 2 tone & linear-color sync resolver v3 producing:
/// - `Option<[f32; 65]>` HAL `TONEMAP_CURVE` (**ALWAYS preserved** in `DrtMode::Standard` whenever
///   `vf_quantiles` are valid and `!bypass_hal_curve`)
/// - `AdrcFit` (65-pt black+highlight-anchored PAVA+PCHIP `adrc_lut` from 12/11/9-pt quantiles +
///   2-pass fixed-point Jensen refinement, fitted strictly AFTER `M_sync` so tone & color stay orthogonal!)
/// - `VfSpatialLtmGrid` (correlation-gated, edge-aware `16×12` 2D viewfinder spatial LTM map)
/// - `Option<[[f32; 3]; 3]>` Display P3 linear color transfer `M_sync` (solved closed-form via
///   Tikhonov-IRLS from `vf_rgb_16x12`, folded into `CCM_final = M_sync * CCM_base` at 0 ms GPU cost!)
/// - `Option<BilateralLtmGrid>` rebuilt from post-`M_sync` `y_grid_64x48` whenever `M_sync` fires so
///   Pass 2 `meso_strength` and ADRC LTM stay 100% zero-bias on flat chromatic surfaces!
/// Full Pass 2 tone & linear-color sync resolver v4 adding closed-form Weber-Fechner sensor-noise
/// shadow lift budgeting (`noise_budget`), symmetric AgX/OpenDRT filmic-toe preservation,
/// exact display-slope shadow Jacobian summary, and Jensen-unbiased volume-preserving `M_sync`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn resolve_pass2_tone_sync_v4(
    drt_mode: DrtMode,
    _space: OutputColorSpace,
    preview_space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    vf_grid_16x12: &[f32],
    vf_rgb_16x12: &[f32],
    allow_color_sync: bool,
    raw_stats: Option<&RawSceneStats>,
    hal_curve_fallback_ev: f32,
    bypass_hal_curve: bool,
    noise_budget: Option<AdrcNoiseBudget>,
) -> (Option<[f32; 65]>, AdrcFit, VfSpatialLtmGrid, Option<[[f32; 3]; 3]>, Option<BilateralLtmGrid>) {
    let base_hal = prepare_hal_tonemap_sqrt65(hal_curve_src);
    let vf_ok = matches!(vf_quantiles.len(), 9 | 11 | 12)
        && vf_quantiles.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v));

    let hal_out = if drt_mode == DrtMode::Standard && !bypass_hal_curve {
        base_hal
    } else {
        None
    };

    let safe_no_vf_fallback = || {
        let safe_hal = hal_out.filter(|tm| !is_steep_hal_curve(tm));
        let extra_ev = if safe_hal.is_none()
            && hal_curve_fallback_ev.is_finite()
            && hal_curve_fallback_ev > 0.02
        {
            hal_curve_fallback_ev.clamp(0.0, 1.5)
        } else {
            0.0
        };
        (safe_hal, AdrcFit::identity(extra_ev), VfSpatialLtmGrid::default(), None, None)
    };

    if !vf_ok {
        return safe_no_vf_fallback();
    }
    let Some(stats) = raw_stats else {
        return safe_no_vf_fallback();
    };
    let stats_space = OutputColorSpace::DisplayP3;

    // 1. Solve orthogonal unit-luminance 3x3 linear Color Sync M_sync FIRST with 64x48 homogeneity
    // gate + volume-conserving determinant regularization.
    let m_sync_p3 = if allow_color_sync
        && stats.rgb_grid_16x12.len() == VF_LTM_LEN
        && vf_rgb_16x12.len() == VF_LTM_LEN * 3
    {
        let yg_opt = (stats.y_grid_64x48.len() == 64 * 48).then_some(stats.y_grid_64x48.as_slice());
        solve_vf_color_sync_matrix_v2(
            &stats.rgb_grid_16x12,
            vf_rgb_16x12,
            base_hal.as_ref(),
            preview_space,
            yg_opt,
            drt_mode,
        )
        .map(|(m, _)| m)
    } else {
        None
    };

    // Transform raw stats by M_sync when active (exact post-M_sync 32x24 RGB + cell-scaled 64x48 Y).
    let synced_samples: Vec<[f32; 3]>;
    let synced_y_grid: Vec<f32>;
    let synced_q12: [f32; 12];
    let synced_q11: [f32; 11];
    let synced_q9: [f32; 9];
    let (raw_slice, samples_ref, y_grid_ref): (&[f32], &[[f32; 3]], &[f32]) =
        if let Some(m) = m_sync_p3 {
            let lw = lum_weights(stats_space);
            let m64 = [
                [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
                [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
                [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
            ];
            synced_samples = stats
                .samples_32x24
                .iter()
                .map(|&c| {
                    let o = mat3_vec(m64, [c[0] as f64, c[1] as f64, c[2] as f64]);
                    [o[0] as f32, o[1] as f32, o[2] as f32]
                })
                .collect();
            let mut cell_scale = [1.0f32; VF_LTM_LEN];
            for (ci, &xr) in stats.rgb_grid_16x12.iter().enumerate() {
                let y0 = (lw[0] * xr[0] + lw[1] * xr[1] + lw[2] * xr[2]).max(0.0);
                let mx0 = xr[0].max(xr[1]).max(xr[2]).max(0.0);
                let d0 = 0.85 * y0 + 0.15 * mx0;
                if d0 > 1e-4 {
                    let o = mat3_vec(m64, [xr[0] as f64, xr[1] as f64, xr[2] as f64]);
                    let c1 = [o[0] as f32, o[1] as f32, o[2] as f32];
                    let y1 = (lw[0] * c1[0] + lw[1] * c1[1] + lw[2] * c1[2]).max(0.0);
                    let mx1 = c1[0].max(c1[1]).max(c1[2]).max(0.0);
                    let d1 = 0.85 * y1 + 0.15 * mx1;
                    cell_scale[ci] = (d1 / d0).clamp(0.80, 1.25);
                }
            }
            if stats.y_grid_64x48.len() == 64 * 48 {
                let mut yg = Vec::with_capacity(64 * 48);
                for gy in 0..48usize {
                    let crow = (gy >> 2) * VF_LTM_W;
                    let row = gy * 64;
                    for gx in 0..64usize {
                        yg.push(stats.y_grid_64x48[row + gx] * cell_scale[crow + (gx >> 2)]);
                    }
                }
                let mut sort_buf = yg.clone();
                synced_q12 = quantiles_12(&mut sort_buf);
                synced_y_grid = yg;
            } else {
                let mut sort_buf: Vec<f32> = synced_samples
                    .iter()
                    .map(|&c| {
                        let y1 = (lw[0] * c[0] + lw[1] * c[1] + lw[2] * c[2]).max(0.0);
                        let mx1 = c[0].max(c[1]).max(c[2]).max(0.0);
                        0.85 * y1 + 0.15 * mx1
                    })
                    .collect();
                synced_q12 = quantiles_12(&mut sort_buf);
                synced_y_grid = Vec::new();
            }
            synced_q11 = quantiles_11_from_12(&synced_q12);
            synced_q9 = quantiles_9_from_12(&synced_q12);
            let rs: &[f32] = match vf_quantiles.len() {
                12 => &synced_q12,
                11 => &synced_q11,
                _ => &synced_q9,
            };
            (rs, &synced_samples, &synced_y_grid)
        } else {
            let rs: &[f32] = match vf_quantiles.len() {
                12 => &stats.quantiles_12,
                11 => &stats.quantiles_11,
                _ => &stats.quantiles,
            };
            (rs, &stats.samples_32x24, &stats.y_grid_64x48)
        };

    // Fit 1D ADRC curve FIRST (< 0.04 ms) so the CAM-04 spatial correspondence gate can evaluate
    // POST-ADRC display OETF alignment alongside monotone-invariant Spearman rank correlation.
    // Pre-ADRC linear Pearson falsely drops below 0.55 on static high-DR LOFIC scenes (e.g. bright
    // monitor + dark room under SM8850's steep HAL_TM), causing a -2.5 EV dark fallback cliff!
    let Some(fit) = fit_adrc_lut_from_slices(
        raw_slice, vf_quantiles, drt_mode, hal_out.as_ref(), stats_space, noise_budget,
    ) else {
        return safe_no_vf_fallback();
    };

    // CAM-04 spatial correspondence gate: require max(post-ADRC Pearson, Spearman rank) >= 0.55
    // before trusting VF quantiles for 12-pt ADRC / M_sync / 2D Spatial LTM.
    // - Static high-DR scenes: post-ADRC Pearson & Spearman both stay high (0.72..0.98) even under
    //   5x-10x LOFIC shadow lift + bright self-luminous monitor highlights.
    // - Genuine camera whip / orientation swap: both post-ADRC Pearson & Spearman drop < 0.55.
    let mut gate_corr = 0.0f32;
    if vf_grid_16x12.len() == VF_LTM_LEN
        && y_grid_ref.len() == 64 * 48
        && vf_grid_16x12.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        let mut pred_oetf = [0.0f64; VF_LTM_LEN];
        let mut vf_cells = [0.0f64; VF_LTM_LEN];
        let (mut sum_p, mut sum_v) = (0.0f64, 0.0f64);
        for cy in 0..VF_LTM_H {
            for cx in 0..VF_LTM_W {
                let mut acc_disp_lin = 0.0f32;
                for dy in 0..4 {
                    let row = (cy * 4 + dy) * 64 + cx * 4;
                    for dx in 0..4 {
                        let yv = y_grid_ref[row + dx].max(0.0);
                        // Exact Jensen-free subpixel order matching GlZeroCopyPreview.kt:
                        // apply ADRC + target curve per subpixel BEFORE display-linear cell averaging!
                        let xa = eval_adrc_lut(yv, &fit.adrc_lut);
                        let sub_oetf = eval_adrc_target_gray(xa, drt_mode, hal_out.as_ref(), stats_space);
                        acc_disp_lin += oetf_to_linear(sub_oetf, stats_space);
                    }
                }
                let po = linear_to_oetf((acc_disp_lin * (1.0 / 16.0)).clamp(0.0, 1.0), stats_space) as f64;
                let idx = cy * VF_LTM_W + cx;
                pred_oetf[idx] = po;
                vf_cells[idx] = vf_grid_16x12[idx] as f64;
                sum_p += po;
                sum_v += vf_cells[idx];
            }
        }
        let nf = VF_LTM_LEN as f64;
        let mp = sum_p / nf;
        let mv = sum_v / nf;
        let (mut cov, mut vp, mut vv) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..VF_LTM_LEN {
            let dp = pred_oetf[i] - mp;
            let dv = vf_cells[i] - mv;
            cov += dp * dv;
            vp += dp * dp;
            vv += dv * dv;
        }
        let std_p = (vp / nf).sqrt();
        let std_v = (vv / nf).sqrt();
        if std_p >= 0.008 && std_v >= 0.008 {
            let corr_post = (cov / (vp * vv).sqrt().max(1e-12)).clamp(-1.0, 1.0);
            gate_corr = corr_post as f32;
            if std_p >= 0.03 && std_v >= 0.03 {
                let corr_spearman = spearman_rank_corr_192(&pred_oetf, &vf_cells);
                if corr_post.max(corr_spearman) < 0.55 {
                    return safe_no_vf_fallback();
                }
            }
        }
    }
    let mut fit = if samples_ref.len() >= 64 {
        refine_adrc_jensen_1pass_slices(
            fit, raw_slice, vf_quantiles, samples_ref, drt_mode, hal_out.as_ref(),
            stats_space, preview_space, noise_budget,
        )
    } else {
        fit
    };
    let vf_spatial = if vf_grid_16x12.len() == VF_LTM_LEN && y_grid_ref.len() == 64 * 48 {
        VfSpatialLtmGrid::build(
            y_grid_ref, vf_grid_16x12, &fit, drt_mode, hal_out.as_ref(), stats_space,
        )
    } else {
        VfSpatialLtmGrid::default()
    };
    fit.spatial_corr = if vf_spatial.correlation.abs() > 1e-6 {
        vf_spatial.correlation
    } else {
        gate_corr
    };
    let synced_ltm = if m_sync_p3.is_some() && y_grid_ref.len() == 64 * 48 {
        Some(BilateralLtmGrid::build_from_grid(y_grid_ref, 64, 48))
    } else {
        None
    };
    (hal_out, fit, vf_spatial, m_sync_p3, synced_ltm)
}

/// Full Pass 2 tone & linear-color sync resolver v3 (compat wrapper calling v4 without noise cap).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn resolve_pass2_tone_sync_v3(
    drt_mode: DrtMode,
    space: OutputColorSpace,
    preview_space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    vf_grid_16x12: &[f32],
    vf_rgb_16x12: &[f32],
    allow_color_sync: bool,
    raw_stats: Option<&RawSceneStats>,
    hal_curve_fallback_ev: f32,
    bypass_hal_curve: bool,
) -> (Option<[f32; 65]>, AdrcFit, VfSpatialLtmGrid, Option<[[f32; 3]; 3]>, Option<BilateralLtmGrid>) {
    resolve_pass2_tone_sync_v4(
        drt_mode,
        space,
        preview_space,
        hal_curve_src,
        vf_quantiles,
        vf_grid_16x12,
        vf_rgb_16x12,
        allow_color_sync,
        raw_stats,
        hal_curve_fallback_ev,
        bypass_hal_curve,
        None,
    )
}

/// Full Pass 2 tone-sync resolver v2 (compat wrapper delegating to `resolve_pass2_tone_sync_v3`
/// without `M_sync`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_pass2_tone_sync_v2(
    drt_mode: DrtMode,
    space: OutputColorSpace,
    preview_space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    vf_grid_16x12: &[f32],
    raw_stats: Option<&RawSceneStats>,
    hal_curve_fallback_ev: f32,
    bypass_hal_curve: bool,
) -> (Option<[f32; 65]>, AdrcFit, VfSpatialLtmGrid) {
    let (h, f, s, _, _) = resolve_pass2_tone_sync_v3(
        drt_mode,
        space,
        preview_space,
        hal_curve_src,
        vf_quantiles,
        vf_grid_16x12,
        &[],
        false,
        raw_stats,
        hal_curve_fallback_ev,
        bypass_hal_curve,
    );
    (h, f, s)
}

/// Full Pass 2 tone-sync resolver (backwards-compatible 9-pt signature; delegates to shared fitter).
#[allow(clippy::too_many_arguments)]
pub fn resolve_pass2_tone_sync_full(
    drt_mode: DrtMode,
    _space: OutputColorSpace,
    preview_space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    raw_quantiles: Option<[f32; 9]>,
    samples_32x24: Option<&[[f32; 3]]>,
    hal_curve_fallback_ev: f32,
    bypass_hal_curve: bool,
) -> (Option<[f32; 65]>, AdrcFit) {
    let base_hal = prepare_hal_tonemap_sqrt65(hal_curve_src);
    let vf_arr: Option<[f32; 9]> = if vf_quantiles.len() == 9
        && vf_quantiles.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        let mut a = [0.0f32; 9];
        a.copy_from_slice(vf_quantiles);
        Some(a)
    } else if matches!(vf_quantiles.len(), 11 | 12)
        && vf_quantiles.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        let mut a = [0.0f32; 9];
        a.copy_from_slice(&vf_quantiles[2..11]);
        Some(a)
    } else {
        None
    };

    let hal_out = if drt_mode == DrtMode::Standard && !bypass_hal_curve {
        base_hal
    } else {
        None
    };

    let safe_no_vf_fallback = || {
        let safe_hal = hal_out.filter(|tm| !is_steep_hal_curve(tm));
        let extra_ev = if safe_hal.is_none()
            && hal_curve_fallback_ev.is_finite()
            && hal_curve_fallback_ev > 0.02
        {
            hal_curve_fallback_ev.clamp(0.0, 1.5)
        } else {
            0.0
        };
        (safe_hal, AdrcFit::identity(extra_ev))
    };

    match (vf_arr, raw_quantiles) {
        (Some(vfq), Some(rawq)) => {
            let stats_space = OutputColorSpace::DisplayP3;
            let Some(fit) = fit_adrc_lut_from_pairs(&rawq, &vfq, drt_mode, hal_out.as_ref(), stats_space)
            else {
                return safe_no_vf_fallback();
            };
            let fit = if let Some(samples) = samples_32x24 {
                refine_adrc_jensen_1pass_slices(
                    fit, &rawq, &vfq, samples, drt_mode, hal_out.as_ref(), stats_space, preview_space, None,
                )
            } else {
                fit
            };
            (hal_out, fit)
        }
        _ => safe_no_vf_fallback(),
    }
}

/// Shared CPU + GPU resolver (compat signature forwarding to [`resolve_pass2_tone_sync_full`]).
pub fn resolve_pass2_tone_sync_for_lut(
    drt_mode: DrtMode,
    space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    raw_quantiles: Option<[f32; 9]>,
    hal_curve_fallback_ev: f32,
    bypass_hal_curve: bool,
) -> (Option<[f32; 65]>, AdrcFit) {
    resolve_pass2_tone_sync_full(
        drt_mode,
        space,
        OutputColorSpace::Srgb,
        hal_curve_src,
        vf_quantiles,
        raw_quantiles,
        None,
        hal_curve_fallback_ev,
        bypass_hal_curve,
    )
}

/// Backwards-compatible wrapper with `bypass_hal_curve = false`.
pub fn resolve_pass2_tone_sync_with_fallback(
    drt_mode: DrtMode,
    space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    raw_quantiles: Option<[f32; 9]>,
    hal_curve_fallback_ev: f32,
) -> (Option<[f32; 65]>, AdrcFit) {
    resolve_pass2_tone_sync_for_lut(
        drt_mode,
        space,
        hal_curve_src,
        vf_quantiles,
        raw_quantiles,
        hal_curve_fallback_ev,
        false,
    )
}

/// Backwards-compatible wrapper with `hal_curve_fallback_ev = 0.0`.
pub fn resolve_pass2_tone_sync(
    drt_mode: DrtMode,
    space: OutputColorSpace,
    hal_curve_src: &[f32],
    vf_quantiles: &[f32],
    raw_quantiles: Option<[f32; 9]>,
) -> (Option<[f32; 65]>, AdrcFit) {
    resolve_pass2_tone_sync_with_fallback(drt_mode, space, hal_curve_src, vf_quantiles, raw_quantiles, 0.0)
}

/// Legacy wrapper composing fitted `adrc_lut` onto `base_curve` for tests.
pub fn fit_viewfinder_adrc_to_hal_curve(
    base_curve: &[f32; 65],
    raw_q: &[f32; 9],
    vf_q: &[f32; 9],
) -> ([f32; 65], AdrcFit) {
    let fit = fit_viewfinder_adrc_luma(
        raw_q,
        vf_q,
        DrtMode::Standard,
        Some(base_curve),
        OutputColorSpace::DisplayP3,
    );
    if !fit.applied {
        return (*base_curve, fit);
    }
    let mut composed = [0.0f32; 65];
    let mut prev = 0.0f32;
    for (i, slot) in composed.iter_mut().enumerate() {
        let u = i as f32 / 64.0;
        let x = u * u;
        let xa = eval_adrc_lut(x, &fit.adrc_lut);
        let sdr = apply_standard_hal_linear_for_space([xa, xa, xa], 1.0, OutputColorSpace::DisplayP3)[1];
        let y = eval_hal_tonemap_sqrt65(sdr, base_curve);
        let clamped = y.clamp(prev, 1.0);
        *slot = clamped;
        prev = clamped;
    }
    composed[0] = 0.0;
    composed[64] = 1.0;
    (composed, fit)
}

/// Legacy scalar EV wrapper delegated to full 65-pt ADRC LUT fit.
pub fn fit_viewfinder_scalar_ev(
    raw_q: &[f32; 9],
    vf_q: &[f32; 9],
    drt_mode: DrtMode,
    space: OutputColorSpace,
) -> AdrcFit {
    fit_viewfinder_adrc_luma(raw_q, vf_q, drt_mode, None, space)
}
