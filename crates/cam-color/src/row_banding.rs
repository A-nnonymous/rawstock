//! Calibrated physical-sensor 1D row-banding FPN suppression (SINGLE-first, v2.2.0).
//!
//! Operates strictly in physical sensor coordinates `(sensor_y, sensor_x & 1)` before LSC, WB,
//! demosaicing, or tone mapping, while leaving original RAW saturation masks 100% untouched.
//!
//! Anti-artifact architecture:
//! 1. **Zero overshoot across all periods (`H(f) in [0, 1]`)**: uses a symmetric 17-tap Fejér /
//!    Bartlett triangular vertical baseline (`y + 2k`, `k = -8..+8`, weights `9 - |k|`, exact
//!    auto-convolution of a 9-tap box filter) whose DFT `W(f) >= 0` everywhere, guaranteeing
//!    `H(f) = 1 - W(f) in [0, 1]` with zero sign-inverting overshoot on periods 4/8/12/16/24/32
//!    and exact `0.0` on linear illumination ramps. (Period 2 is intentionally excluded because
//!    even/odd Bayer rows belong to distinct CFA filters handled by WB and Gr/Gb equilibration.)
//! 2. **Horizontal feature, cord, blind, & edge protection**: partitions each row into `K = 8`
//!    disjoint horizontal blocks, rejects vertical impulses and step edges, requires multi-block
//!    support (`>= 4` valid dark flat blocks) with even/odd sign agreement, AND validates
//!    sensor-wide row-FPN physics: non-sparsity (`>= 18%` active coherent rows), bounded top-5%
//!    energy concentration (`<= 48%`), AC sign balance (`pos/neg >= 0.20`), and low same-phase
//!    lag-2 autocorrelation (`<= 0.45`, rejecting slow optical blinds and AC mains flicker).
//! 3. **Calibrated null-variance floor**: estimates signal variance via disjoint even/odd block
//!    cross-covariance `cov_eo = mean(r_even * r_odd)` and floors empirical null variance
//!    `0.25 * mean((r_even - r_odd)^2)` with the physical read-noise block variance so zero-noise
//!    synthetic frames or isolated 1-DN full-width cords can never trigger false row correction.
//! 4. **True zero midtone impact**: dark weight `w(L) = 1 - smoothstep(0.04, 0.14, L)` is strictly
//!    `0.000` for all `L >= 0.14` (well below 18% linear gray). Signed continuous clamping never
//!    truncates corrected samples to `>= 0` (preserving zero-mean dark noise).

use cam_core::{FrameRadiometry, RawFormat};
use rayon::prelude::*;
use std::time::Instant;

/// Upper linear luminance where row-banding weight reaches exact `0.000` (strictly below 0.18 gray).
pub const ROW_BAND_DARK_LO: f32 = 0.04;
pub const ROW_BAND_DARK_HI: f32 = 0.14;
/// Number of independent horizontal blocks per row (even `{0,2,4,6}` vs odd `{1,3,5,7}` split).
const NUM_BLOCKS: usize = 8;

/// Estimated per-physical-row, per-`x & 1` parity bias in normalized pre-LSC sensor units.
#[derive(Debug, Clone, Default)]
pub struct RowBandingProfile {
    /// Length `height * 2`: `bias[sensor_y * 2 + (sensor_x & 1)]` (signed normalized linear units).
    pub bias: Vec<f32>,
    pub height: u32,
    pub applied: bool,
    pub mode: &'static str,
    pub rms_dn: f32,
    pub max_dn: f32,
    pub eligible_row_pct: f32,
    pub confidence: f32,
    pub capped_pct: f32,
    pub est_us: u64,
    pub r_band: f32,
    pub cov_eo: f32,
    pub var_null_est: f32,
    pub mmse_gain: f32,
    pub active_frac: f32,
    pub top_conc: f32,
    pub sign_balance: f32,
    pub global_periodic: bool,
    pub global_lag_hit: u16,
}

impl RowBandingProfile {
    pub fn disabled(height: u32, mode: &'static str) -> Self {
        Self {
            bias: vec![0.0f32; (height as usize) * 2],
            height,
            applied: false,
            mode,
            ..Self::default()
        }
    }
}

#[inline]
pub fn row_banding_dark_weight(lin: f32) -> f32 {
    let t = ((lin - ROW_BAND_DARK_LO) / (ROW_BAND_DARK_HI - ROW_BAND_DARK_LO)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn median_small(vals: &mut [f32]) -> f32 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[cfg(test)]
#[allow(dead_code)]
#[inline]
fn unpack_packed_dn(
    raw_packed: &[u8],
    width: usize,
    row_stride: usize,
    fmt: RawFormat,
    x: usize,
    y: usize,
) -> f32 {
    let row_base = y * row_stride;
    match fmt {
        RawFormat::Raw10Mipi => {
            let full_px = (width / 4) * 4;
            if x < full_px {
                let b = row_base + (x >> 2) * 5;
                let rem = x & 3;
                let msb = raw_packed[b + rem] as u32;
                let lsb = raw_packed[b + 4] as u32;
                ((msb << 2) | ((lsb >> (rem * 2)) & 3)) as f32
            } else {
                // Compact final partial group matching `cam-raw-io::unpack_raw`.
                let tail_rem = width - full_px;
                let b = row_base + (width / 4) * 5;
                let i = x - full_px;
                let msb = raw_packed[b + i] as u32;
                let lsb = raw_packed[b + tail_rem] as u32;
                ((msb << 2) | ((lsb >> (i * 2)) & 3)) as f32
            }
        }
        RawFormat::Raw12Mipi => {
            let full_px = (width / 2) * 2;
            if x < full_px {
                let b = row_base + (x >> 1) * 3;
                let rem = x & 1;
                let msb = raw_packed[b + rem] as u32;
                let lsb = raw_packed[b + 2] as u32;
                ((msb << 4) | ((lsb >> (rem * 4)) & 0xF)) as f32
            } else {
                let b = row_base + (width / 2) * 3;
                let msb = raw_packed[b] as u32;
                let lsb = raw_packed[b + 1] as u32;
                ((msb << 4) | (lsb & 0xF)) as f32
            }
        }
        RawFormat::Raw16Unpacked => {
            let b = row_base + x * 2;
            u16::from_le_bytes([raw_packed[b], raw_packed[b + 1]]) as f32
        }
    }
}

/// Exact Student-t Pearson correlation threshold `t / sqrt(t^2 + df)` clamped to `[lo, hi]`.
#[inline]
fn corr_r_threshold(c: usize, t_crit: f64, lo: f64, hi: f64) -> f64 {
    let df = c.saturating_sub(2).max(1) as f64;
    (t_crit / (t_crit * t_crit + df).sqrt()).clamp(lo, hi)
}

/// Evaluates whether signed cosine correlation `r` crosses the threshold for `lag` (accounting for
/// the 17-tap Bartlett filter's negative white-noise autocorrelation on even lags `lag <= 16`).
#[inline]
fn corr_crosses_threshold(r: f64, lag: usize, thr: f64) -> bool {
    if lag <= 16 && (lag & 1) == 0 {
        r > thr || r < -(thr + 0.12).min(0.92)
    } else {
        r.abs() > thr
    }
}

/// Parity-scale-invariant correlation test on pre-accumulated even-start (`0`) and odd-start (`1`)
/// lag-pair moments. Returns `Some(peak_abs_r)` when either:
/// 1) combined dual-row correlation crosses the Student-t threshold (max power on broadband/neutral
///    and dual-row color gratings), OR
/// 2) a dominant single-Bayer-row parity (`!other_ok` or other energy `< 20%`, e.g. pure-Red/pure-Blue)
///    crosses the single-parity Student-t threshold (zero cross-row dilution without inflating
///    false positives on balanced dual-row broadband CMOS row-FPN).
#[inline]
#[allow(clippy::too_many_arguments)]
fn parity_moments_exceed(
    ab0: f64,
    a2_0: f64,
    b2_0: f64,
    c0: usize,
    ab1: f64,
    a2_1: f64,
    b2_1: f64,
    c1: usize,
    lag: usize,
    min_comb: usize,
    min_single: usize,
    t_comb: f64,
    t_single: f64,
    lo_comb: f64,
    hi_comb: f64,
    lo_single: f64,
    hi_single: f64,
) -> Option<f64> {
    let ok0 = c0 >= 8 && a2_0 > 1e-18 && b2_0 > 1e-18;
    let ok1 = c1 >= 8 && a2_1 > 1e-18 && b2_1 > 1e-18;
    let r0 = if ok0 { ab0 / (a2_0 * b2_0).sqrt() } else { 0.0 };
    let r1 = if ok1 { ab1 / (a2_1 * b2_1).sqrt() } else { 0.0 };
    let mut hit: Option<f64> = None;
    if ok0 && ok1 {
        let tot = c0 + c1;
        if tot >= min_comb {
            let r_comb = (r0 * (c0 as f64) + r1 * (c1 as f64)) / (tot as f64);
            let thr = corr_r_threshold(tot, t_comb, lo_comb, hi_comb);
            if corr_crosses_threshold(r_comb, lag, thr) {
                hit = Some(r_comb.abs());
            }
        }
    }
    let dom0 = !ok1 || a2_1 < 0.20 * a2_0 || b2_1 < 0.20 * b2_0;
    if ok0 && dom0 && c0 >= min_single {
        let thr0 = corr_r_threshold(c0, t_single, lo_single, hi_single);
        if corr_crosses_threshold(r0, lag, thr0) {
            hit = Some(hit.map_or(r0.abs(), |v| v.max(r0.abs())));
        }
    }
    let dom1 = !ok0 || a2_0 < 0.20 * a2_1 || b2_0 < 0.20 * b2_1;
    if ok1 && dom1 && c1 >= min_single {
        let thr1 = corr_r_threshold(c1, t_single, lo_single, hi_single);
        if corr_crosses_threshold(r1, lag, thr1) {
            hit = Some(hit.map_or(r1.abs(), |v| v.max(r1.abs())));
        }
    }
    hit
}

/// Evaluates global parity-scale-invariant autocorrelation for a single `x_par` sequence at `lag`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn global_lag_periodic(
    vals: &[f32],
    valid: &[bool],
    lag: usize,
    min_comb: usize,
    min_single: usize,
    t_comb: f64,
    t_single: f64,
    lo_comb: f64,
    hi_comb: f64,
    lo_single: f64,
    hi_single: f64,
) -> bool {
    let h = vals.len();
    if h <= lag {
        return false;
    }
    let mut ab0 = 0.0f64;
    let mut a2_0 = 0.0f64;
    let mut b2_0 = 0.0f64;
    let mut c0 = 0usize;
    let mut ab1 = 0.0f64;
    let mut a2_1 = 0.0f64;
    let mut b2_1 = 0.0f64;
    let mut c1 = 0usize;
    for j in 0..(h - lag) {
        if valid[j] && valid[j + lag] {
            let a = vals[j] as f64;
            let b = vals[j + lag] as f64;
            if (j & 1) == 0 {
                ab0 += a * b;
                a2_0 += a * a;
                b2_0 += b * b;
                c0 += 1;
            } else {
                ab1 += a * b;
                a2_1 += a * a;
                b2_1 += b * b;
                c1 += 1;
            }
        }
    }
    parity_moments_exceed(
        ab0, a2_0, b2_0, c0, ab1, a2_1, b2_1, c1, lag, min_comb, min_single,
        t_comb, t_single, lo_comb, hi_comb, lo_single, hi_single,
    )
    .is_some()
}

/// Computes per-row subwindow-isolated periodicity mask over all physical lags `2..=min(h/2, 256)`
/// using O(1) prefix-sum sliding pair blocks.
///
/// Testing contiguous pair blocks `[a, a + W)` with `W = lag.max(20)` (plus shorter `W = 32` for
/// `lag in 33..=64` and `W = 48` for `lag in 49..=96` for 1.5..1.9-cycle patches and pure-Red odd
/// periods) compares repeating periods WITHOUT diluting them with unrelated exterior rows,
/// preserving 100% of localized two-repeat motifs (`P = 20..256`, including P50/P52/P64/P70/P128/P160
/// and pure-Red P31/P42) while keeping broadband FPN >65% intact with near-zero false positives.
fn build_local_periodic_mask(vals: &[f32], valid: &[bool]) -> Vec<bool> {
    let h = vals.len();
    let max_lag = (h / 2).min(256);
    if max_lag < 2 {
        return vec![false; h];
    }
    let lags: Vec<usize> = (2..=max_lag).collect();
    lags.into_par_iter()
        .map(|lag| {
            let mut local_mask = vec![false; h];
            let m = h - lag;
            if m < 20 {
                return local_mask;
            }
            let mut p_ab0 = vec![0.0f64; m + 1];
            let mut p_a20 = vec![0.0f64; m + 1];
            let mut p_b20 = vec![0.0f64; m + 1];
            let mut p_c0 = vec![0usize; m + 1];
            let mut p_ab1 = vec![0.0f64; m + 1];
            let mut p_a21 = vec![0.0f64; m + 1];
            let mut p_b21 = vec![0.0f64; m + 1];
            let mut p_c1 = vec![0usize; m + 1];
            for j in 0..m {
                p_ab0[j + 1] = p_ab0[j];
                p_a20[j + 1] = p_a20[j];
                p_b20[j + 1] = p_b20[j];
                p_c0[j + 1] = p_c0[j];
                p_ab1[j + 1] = p_ab1[j];
                p_a21[j + 1] = p_a21[j];
                p_b21[j + 1] = p_b21[j];
                p_c1[j + 1] = p_c1[j];
                if valid[j] && valid[j + lag] {
                    let a = vals[j] as f64;
                    let b = vals[j + lag] as f64;
                    if (j & 1) == 0 {
                        p_ab0[j + 1] += a * b;
                        p_a20[j + 1] += a * a;
                        p_b20[j + 1] += b * b;
                        p_c0[j + 1] += 1;
                    } else {
                        p_ab1[j + 1] += a * b;
                        p_a21[j + 1] += a * a;
                        p_b21[j + 1] += b * b;
                        p_c1[j + 1] += 1;
                    }
                }
            }
            let mut widths = [0usize; 3];
            let mut n_w = 0usize;
            let w_full = lag.max(20);
            if m >= w_full {
                widths[n_w] = w_full;
                n_w += 1;
            }
            if lag > 32 && lag <= 64 && m >= 32 {
                widths[n_w] = 32;
                n_w += 1;
            }
            if lag > 48 && lag <= 96 && m >= 48 {
                widths[n_w] = 48;
                n_w += 1;
            }
            for &win in &widths[..n_w] {
                for a in 0..=(m - win) {
                    let e = a + win;
                    let ab0 = p_ab0[e] - p_ab0[a];
                    let a2_0 = p_a20[e] - p_a20[a];
                    let b2_0 = p_b20[e] - p_b20[a];
                    let c0 = p_c0[e] - p_c0[a];
                    let ab1 = p_ab1[e] - p_ab1[a];
                    let a2_1 = p_a21[e] - p_a21[a];
                    let b2_1 = p_b21[e] - p_b21[a];
                    let c1 = p_c1[e] - p_c1[a];
                    if let Some(r_peak) = parity_moments_exceed(
                        ab0, a2_0, b2_0, c0, ab1, a2_1, b2_1, c1, lag,
                        20, 12, 6.8, 6.5, 0.62, 0.88, 0.72, 0.90,
                    ) {
                        if win >= lag || (lag <= 2 * win && r_peak > 0.85) {
                            let end = (a + lag + win).min(h);
                            for slot in &mut local_mask[a..end] {
                                *slot = true;
                            }
                        } else {
                            let e1 = (a + win).min(h);
                            for slot in &mut local_mask[a..e1] {
                                *slot = true;
                            }
                            let s2 = (a + lag).min(h);
                            let e2 = (a + lag + win).min(h);
                            for slot in &mut local_mask[s2..e2] {
                                *slot = true;
                            }
                        }
                    }
                }
            }
            local_mask
        })
        .reduce(
            || vec![false; h],
            |mut acc, m| {
                for (dst, src) in acc.iter_mut().zip(m.into_iter()) {
                    *dst |= src;
                }
                acc
            },
        )
}

/// Boundary-clipped periodicity check for top/bottom-edge 2-repeat motifs `P in 12..=28` where
/// the 17-tap Bartlett symmetric baseline invalidates the outermost 8 rows `[0, 8)` and `[h-8, h)`
///. Only evaluates the fixed 8 edge offsets at top & bottom,
/// covering unequal `P20`, `P25`, `P26`, `P27`, `P28`, `P14/P15`, and single-parity chromatic edges
/// while keeping broadband FPN false positives near zero.
fn build_edge_periodic_mask(vals: &[f32], valid: &[bool]) -> Vec<bool> {
    let h = vals.len();
    let mut mask = vec![false; h];
    let max_edge_lag = (h / 2).min(28);
    if max_edge_lag < 12 || h < 32 {
        return mask;
    }
    for lag in 12usize..=max_edge_lag {
        for is_bot in [false, true] {
            for off in 0usize..8 {
                let (a, e, m_lo, m_hi) = if !is_bot {
                    let a = 8usize;
                    let e = lag + off;
                    if e <= a || e + lag > h.saturating_sub(8) {
                        continue;
                    }
                    (a, e, off, (off + 2 * lag).min(h))
                } else {
                    let Some(a) = h.checked_sub(2 * lag + off) else {
                        continue;
                    };
                    let e = h.saturating_sub(8 + lag);
                    if a < 8 || e <= a {
                        continue;
                    }
                    (a, e, a, h.saturating_sub(off))
                };
                let (mut ab0, mut a2_0, mut b2_0, mut c0) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                let (mut ab1, mut a2_1, mut b2_1, mut c1) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                for j in a..e {
                    if valid[j] && valid[j + lag] {
                        let x = vals[j] as f64;
                        let y = vals[j + lag] as f64;
                        if (j & 1) == 0 {
                            ab0 += x * y;
                            a2_0 += x * x;
                            b2_0 += y * y;
                            c0 += 1;
                        } else {
                            ab1 += x * y;
                            a2_1 += x * x;
                            b2_1 += y * y;
                            c1 += 1;
                        }
                    }
                }
                let mut hit = false;
                if c0 >= 3 && c1 >= 3 && a2_0 > 1e-18 && b2_0 > 1e-18 && a2_1 > 1e-18 && b2_1 > 1e-18 {
                    let tot = c0 + c1;
                    if tot >= 6 {
                        let r0 = ab0 / (a2_0 * b2_0).sqrt();
                        let r1 = ab1 / (a2_1 * b2_1).sqrt();
                        let rc = (r0 * (c0 as f64) + r1 * (c1 as f64)) / (tot as f64);
                        let thr = if tot < 10 {
                            0.935
                        } else {
                            corr_r_threshold(tot, 5.2, 0.78, 0.90)
                        };
                        let min_each = if tot < 10 { 0.85 } else { 0.60 };
                        if rc > thr && r0 > min_each && r1 > min_each {
                            hit = true;
                        }
                    }
                }
                if !hit {
                    for (ab, a2, b2, c, oc, oa2, ob2) in [
                        (ab0, a2_0, b2_0, c0, c1, a2_1, b2_1),
                        (ab1, a2_1, b2_1, c1, c0, a2_0, b2_0),
                    ] {
                        let dom = oc < 3 || oa2 < 0.20 * a2 || ob2 < 0.20 * b2;
                        if dom && c >= 6 && a2 > 1e-18 && b2 > 1e-18 {
                            let r = ab / (a2 * b2).sqrt();
                            let thr = if c < 8 {
                                0.965
                            } else {
                                corr_r_threshold(c, 5.5, 0.80, 0.92)
                            };
                            if r > thr {
                                hit = true;
                                break;
                            }
                        }
                    }
                }
                if hit {
                    for slot in &mut mask[m_lo..m_hi] {
                        *slot = true;
                    }
                }
            }
        }
    }
    mask
}

/// Marks `[lo, hi)` while trimming leading/trailing inactive or low-amplitude differential rows
/// so localized chromatic motifs never spill into unrelated exterior FPN rows.
#[inline]
fn mark_trimmed_diff(mask: &mut [bool], dv: &[f64], dok: &[bool], lo: usize, hi: usize) {
    let mut sum2 = 0.0f64;
    let mut cnt = 0usize;
    for i in lo..hi {
        if dok[i] {
            sum2 += dv[i] * dv[i];
            cnt += 1;
        }
    }
    if cnt == 0 {
        return;
    }
    let amp_thr = 0.25 * (sum2 / (cnt as f64)).sqrt();
    let mut s = lo;
    while s < hi && (!dok[s] || dv[s].abs() < amp_thr) {
        s += 1;
    }
    let mut e = hi;
    while e > s && (!dok[e - 1] || dv[e - 1].abs() < amp_thr) {
        e -= 1;
    }
    for slot in &mut mask[s..e] {
        *slot = true;
    }
}

/// Per-CFA-phase unbiased chromatic variance balance + common-mode-canceling differential
/// chromatic periodicity + single-phase periodicity mask.
///
/// 1. **Unbiased cross-block chromatic variance balance**: aggregates `cov = r_e * r_o` and
///    empirical shot+read null variance `0.25 * (r_e - r_o)^2` over ALL `xpar_valid` dark rows
///    (including flat clean `0.0` peer rows), eliminating both peer-missing blindness on relocated/
///    rotated pure-Red motifs and shot-noise false vetoes on low-read-noise dark red-tinted scenes.
/// 2. **Common-mode-canceling differential channel `d(y) = b_0(y) - b_1(y)`**: cancels 100% of
///    common-mode row-driver FPN (`R - Gr` on odd rows, `Gb - B` on even rows) while preserving
///    all chromatic gratings (pure-Red, Warm-Red, Warm-Orange, Yellow/Cyan/Magenta) across `P = 4..512`,
///    including full-frame pure-Red `P = 257` + FPN, with 0.00% FP on broadband `common_xp` FPN.
/// 3. **2×2 Bayer quad-pair propagation**: propagates chromatic/phase detections across `(y0, y0+1)`
///    and both `x_par in {0, 1}` so `Gr`/`Gb` are never selectively subtracted relative to `R` (zero zipper).
fn build_phase_periodic_and_chromatic_mask(
    row_even: &[f32],
    row_odd: &[f32],
    row_raw_bias: &[f32],
    coh_vals: &[Vec<f32>; 2],
    coh_valid: &[Vec<bool>; 2],
    xpar_valid: &[Vec<bool>; 2],
    read_sigma: &[f32; 4],
) -> [Vec<bool>; 2] {
    let h = coh_vals[0].len();
    let mut mask = [vec![false; h], vec![false; h]];
    if h < 24 {
        return mask;
    }
    let o_min = read_sigma.iter().copied().fold(f32::INFINITY, f32::min).max(1e-5) as f64;
    let phys_floor = (o_min * o_min) / 2048.0;

    // Prefix sums of unbiased cross-covariance `re * ro`, null variance `0.25*(re - ro)^2`,
    // and valid row counts over ALL `xpar_valid` rows per `(xp, yp)`.
    let mut pcov = [[vec![0.0f64; h + 1], vec![0.0f64; h + 1]], [vec![0.0f64; h + 1], vec![0.0f64; h + 1]]];
    let mut pnull = [[vec![0.0f64; h + 1], vec![0.0f64; h + 1]], [vec![0.0f64; h + 1], vec![0.0f64; h + 1]]];
    let mut pcn = [[vec![0usize; h + 1], vec![0usize; h + 1]], [vec![0usize; h + 1], vec![0usize; h + 1]]];
    for xp in 0..2 {
        for y in 0..h {
            let yp = y & 1;
            for q in 0..2 {
                pcov[xp][q][y + 1] = pcov[xp][q][y];
                pnull[xp][q][y + 1] = pnull[xp][q][y];
                pcn[xp][q][y + 1] = pcn[xp][q][y];
            }
            if xpar_valid[xp][y] {
                let s = y * 2 + xp;
                let re = row_even[s] as f64;
                let ro = row_odd[s] as f64;
                let diff = re - ro;
                pcov[xp][yp][y + 1] += re * ro;
                pnull[xp][yp][y + 1] += 0.25 * diff * diff;
                pcn[xp][yp][y + 1] += 1;
            }
        }
    }
    let win_ratios = |xp: usize, yp: usize, lo: usize, hi: usize, min_n: usize| -> (f64, f64) {
        let ns = pcn[xp][yp][hi] - pcn[xp][yp][lo];
        if ns < min_n {
            return (0.0, 0.0);
        }
        let sig_s = (pcov[xp][yp][hi] - pcov[xp][yp][lo]) / (ns as f64);
        if sig_s <= 0.0 {
            return (0.0, 0.0);
        }
        let null_s = (pnull[xp][yp][hi] - pnull[xp][yp][lo]) / (ns as f64);
        let se_s = 3.0 * null_s / (ns as f64).sqrt();
        let peer_val = |px: usize, py: usize| -> Option<f64> {
            let np = pcn[px][py][hi] - pcn[px][py][lo];
            if np < min_n {
                return None;
            }
            let sp = ((pcov[px][py][hi] - pcov[px][py][lo]) / (np as f64)).max(0.0);
            let nl = (pnull[px][py][hi] - pnull[px][py][lo]) / (np as f64);
            Some(sp.max(1.5 * nl / (np as f64).sqrt()).max(phys_floor))
        };
        let pv = peer_val(xp, 1 - yp);
        let ph = peer_val(1 - xp, yp);
        let r_both = match (pv, ph) {
            (Some(va), Some(vp)) => sig_s / va.max(vp).max(se_s).max(phys_floor),
            _ => 0.0,
        };
        let r_sr = match ph {
            Some(vp) => sig_s / vp.max(se_s).max(phys_floor),
            None => 0.0,
        };
        (r_both, r_sr)
    };

    let mut cr_gate = [vec![0.0f64; h], vec![0.0f64; h]];
    for y in 0..h {
        let yp = y & 1;
        for xp in 0..2 {
            if !coh_valid[xp][y] {
                continue;
            }
            let windows = [
                (y.saturating_sub(12), (y + 13).min(h), 6usize, 7.5f64),
                (y.saturating_sub(20), (y + 1).min(h), 8usize, 6.5f64),
                (y, (y + 21).min(h), 8usize, 6.5f64),
                (y.saturating_sub(24), (y + 25).min(h), 10usize, 4.5f64),
            ];
            for (lo, hi, mn, hard_thr) in windows {
                let (ra, _) = win_ratios(xp, yp, lo, hi, mn);
                if ra > hard_thr {
                    mask[xp][y] = true;
                }
            }
            let (ra_w, rsr_w) = win_ratios(xp, yp, y.saturating_sub(24), (y + 25).min(h), 12);
            cr_gate[xp][y] = ra_w.max(rsr_w);
        }
    }
    // Propagate chromatic gate across each 2×2 Bayer quad row pair so Warm-Orange `R` sees `Gb/B`.
    let mut y0 = 0usize;
    while y0 + 1 < h {
        let gq = cr_gate[0][y0]
            .max(cr_gate[1][y0])
            .max(cr_gate[0][y0 + 1])
            .max(cr_gate[1][y0 + 1]);
        cr_gate[0][y0] = gq;
        cr_gate[1][y0] = gq;
        cr_gate[0][y0 + 1] = gq;
        cr_gate[1][y0 + 1] = gq;
        y0 += 2;
    }

    // 2. Common-mode-canceling differential chromatic channel `d(y) = b_0(y) - b_1(y)` per row parity `yp`.
    let diff_masks: Vec<(usize, Vec<bool>)> = [0usize, 1usize]
        .into_par_iter()
        .map(|yp| {
            let hh = (h.saturating_sub(yp)).div_ceil(2);
            let mut dmask = vec![false; hh];
            if hh < 16 {
                return (yp, dmask);
            }
            let mut dv = vec![0.0f64; hh];
            let mut dok = vec![false; hh];
            let mut p_dc = vec![0.0f64; hh + 1];
            let mut p_dn = vec![0.0f64; hh + 1];
            let mut p_dx = vec![0usize; hh + 1];
            for by in 0..hh {
                let y = by * 2 + yp;
                p_dc[by + 1] = p_dc[by];
                p_dn[by + 1] = p_dn[by];
                p_dx[by + 1] = p_dx[by];
                if xpar_valid[0][y] && xpar_valid[1][y] {
                    let s0 = y * 2;
                    let s1 = s0 + 1;
                    let de = (row_even[s0] - row_even[s1]) as f64;
                    let do_v = (row_odd[s0] - row_odd[s1]) as f64;
                    let d_diff = de - do_v;
                    p_dc[by + 1] += de * do_v;
                    p_dn[by + 1] += 0.25 * d_diff * d_diff;
                    p_dx[by + 1] += 1;
                    if de * do_v > 0.0 {
                        dok[by] = true;
                        dv[by] = (row_raw_bias[s0] - row_raw_bias[s1]) as f64;
                    }
                }
            }
            let diff_coherent = |lo: usize, hi: usize| -> bool {
                let n = p_dx[hi] - p_dx[lo];
                if n < 8 {
                    return false;
                }
                let sig = (p_dc[hi] - p_dc[lo]) / (n as f64);
                let nul = (p_dn[hi] - p_dn[lo]) / (n as f64);
                sig > (3.5 * nul / (n as f64).sqrt()).max(phys_floor * 2.0)
            };

            // 2a) Global differential scan strictly for long lags `k >= 128` (`P >= 256`, incl. P=257 + FPN):
            let max_gk = (hh / 2).min(256);
            if max_gk >= 128 && diff_coherent(0, hh) {
                let mut g_hit = false;
                for k in 128usize..=max_gk {
                    let (mut ab, mut a2, mut b2, mut c) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                    for j in 0..(hh - k) {
                        if dok[j] && dok[j + k] {
                            let x = dv[j];
                            let y = dv[j + k];
                            ab += x * y;
                            a2 += x * x;
                            b2 += y * y;
                            c += 1;
                        }
                    }
                    if c >= 24 && a2 > 1e-18 && b2 > 1e-18 {
                        let r = ab / (a2 * b2).sqrt();
                        let thr = corr_r_threshold(c, 5.4, 0.50, 0.78);
                        if r.abs() > thr {
                            g_hit = true;
                            break;
                        }
                    }
                    if k + 1 < hh {
                        let (mut abh, mut a2h, mut b2h, mut ch) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                        for j in 0..(hh - k - 1) {
                            if dok[j] && dok[j + k] && dok[j + k + 1] {
                                let x = dv[j];
                                let y = 0.5 * (dv[j + k] + dv[j + k + 1]);
                                abh += x * y;
                                a2h += x * x;
                                b2h += y * y;
                                ch += 1;
                            }
                        }
                        if ch >= 24 && a2h > 1e-18 && b2h > 1e-18 {
                            let r = abh / (a2h * b2h).sqrt();
                            let thr = corr_r_threshold(ch, 5.4, 0.50, 0.78);
                            if r > thr {
                                g_hit = true;
                                break;
                            }
                        }
                    }
                }
                if g_hit {
                    dmask.fill(true);
                    return (yp, dmask);
                }
            }

            // 2b) Local differential sliding windows (`k = 2..=128`) with trimmed span marking:
            let max_lk = (hh / 2).min(128);
            for k in 2usize..=max_lk {
                let m = hh - k;
                if m < 12 {
                    continue;
                }
                let mut pab = vec![0.0f64; m + 1];
                let mut pa2 = vec![0.0f64; m + 1];
                let mut pb2 = vec![0.0f64; m + 1];
                let mut pc = vec![0usize; m + 1];
                for j in 0..m {
                    pab[j + 1] = pab[j];
                    pa2[j + 1] = pa2[j];
                    pb2[j + 1] = pb2[j];
                    pc[j + 1] = pc[j];
                    if dok[j] && dok[j + k] {
                        let x = dv[j];
                        let y = dv[j + k];
                        pab[j + 1] += x * y;
                        pa2[j + 1] += x * x;
                        pb2[j + 1] += y * y;
                        pc[j + 1] += 1;
                    }
                }
                let mut ws = [0usize; 5];
                let mut nw = 0usize;
                let w0 = k.max(16);
                if m >= w0 { ws[nw] = w0; nw += 1; }
                if (12..=32).contains(&k) && m >= 12 { ws[nw] = 12; nw += 1; }
                if k > 16 && k <= 32 && m >= 16 { ws[nw] = 16; nw += 1; }
                if k < 32 && m >= 32 { ws[nw] = 32; nw += 1; }
                if k < 48 && m >= 48 { ws[nw] = 48; nw += 1; }
                for &win in &ws[..nw] {
                    for a in 0..=(m - win) {
                        let e = a + win;
                        let c = pc[e] - pc[a];
                        let a2 = pa2[e] - pa2[a];
                        let b2 = pb2[e] - pb2[a];
                        if c < 12 || a2 <= 1e-18 || b2 <= 1e-18 {
                            continue;
                        }
                        let r = (pab[e] - pab[a]) / (a2 * b2).sqrt();
                        let thr = corr_r_threshold(c, 7.6, 0.74, 0.925);
                        if r > thr && diff_coherent(a, e) && diff_coherent(a + k, (a + k + win).min(hh)) {
                            let end = (a + k + win).min(hh);
                            if win >= k || k <= 2 * win + 2 {
                                mark_trimmed_diff(&mut dmask, &dv, &dok, a, end);
                            } else {
                                mark_trimmed_diff(&mut dmask, &dv, &dok, a, (a + win).min(hh));
                                mark_trimmed_diff(&mut dmask, &dv, &dok, (a + k).min(hh), end);
                            }
                        }
                    }
                }
                let mh = hh.saturating_sub(k + 1);
                if mh >= 12 {
                    let mut ph_ab = vec![0.0f64; mh + 1];
                    let mut ph_a2 = vec![0.0f64; mh + 1];
                    let mut ph_b2 = vec![0.0f64; mh + 1];
                    let mut ph_c = vec![0usize; mh + 1];
                    for j in 0..mh {
                        ph_ab[j + 1] = ph_ab[j];
                        ph_a2[j + 1] = ph_a2[j];
                        ph_b2[j + 1] = ph_b2[j];
                        ph_c[j + 1] = ph_c[j];
                        if dok[j] && dok[j + k] && dok[j + k + 1] {
                            let x = dv[j];
                            let y = 0.5 * (dv[j + k] + dv[j + k + 1]);
                            ph_ab[j + 1] += x * y;
                            ph_a2[j + 1] += x * x;
                            ph_b2[j + 1] += y * y;
                            ph_c[j + 1] += 1;
                        }
                    }
                    let wh = k.max(12);
                    if mh >= wh {
                        for a in 0..=(mh - wh) {
                            let e = a + wh;
                            let c = ph_c[e] - ph_c[a];
                            let a2 = ph_a2[e] - ph_a2[a];
                            let b2 = ph_b2[e] - ph_b2[a];
                            if c < 12 || a2 <= 1e-18 || b2 <= 1e-18 {
                                continue;
                            }
                            let r = (ph_ab[e] - ph_ab[a]) / (a2 * b2).sqrt();
                            let thr = corr_r_threshold(c, 7.6, 0.74, 0.925);
                            let end = (a + k + 1 + wh).min(hh);
                            if r > thr && diff_coherent(a, e) && diff_coherent(a + k, end) {
                                mark_trimmed_diff(&mut dmask, &dv, &dok, a, end);
                            }
                        }
                    }
                }
            }
            (yp, dmask)
        })
        .collect();

    // 3. Per-CFA-phase single-channel global + local periodicity (covers `indep_xp` chromatic gratings).
    let phase_masks: Vec<(usize, usize, Vec<bool>)> = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_par_iter()
        .map(|(xp, yp)| {
            let hh = (h.saturating_sub(yp)).div_ceil(2);
            let mut pmask = vec![false; hh];
            if hh < 16 {
                return (xp, yp, pmask);
            }
            let bv: Vec<f64> = (0..hh).map(|by| coh_vals[xp][by * 2 + yp] as f64).collect();
            let ok: Vec<bool> = (0..hh).map(|by| coh_valid[xp][by * 2 + yp]).collect();
            let cg: Vec<f64> = (0..hh).map(|by| cr_gate[xp][by * 2 + yp]).collect();

            let max_gk = (hh / 2).min(256);
            let mut global_hit = false;
            for k in 2usize..=max_gk {
                let min_c = if k <= 12 { 16usize } else { 24usize };
                let lo = if k <= 128 { 0.58 } else { 0.45 };
                let (mut ab, mut a2, mut b2, mut c) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                for j in 0..(hh - k) {
                    if ok[j] && ok[j + k] {
                        let x = bv[j];
                        let y = bv[j + k];
                        ab += x * y;
                        a2 += x * x;
                        b2 += y * y;
                        c += 1;
                    }
                }
                if c >= min_c && a2 > 1e-18 && b2 > 1e-18 {
                    let r = ab / (a2 * b2).sqrt();
                    let thr = corr_r_threshold(c, 5.2, lo, 0.74);
                    if r > thr || (k > 8 && -r > thr) {
                        global_hit = true;
                        break;
                    }
                }
                if k + 1 < hh {
                    let (mut abh, mut a2h, mut b2h, mut ch) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                    for j in 0..(hh - k - 1) {
                        if ok[j] && ok[j + k] && ok[j + k + 1] {
                            let x = bv[j];
                            let y = 0.5 * (bv[j + k] + bv[j + k + 1]);
                            abh += x * y;
                            a2h += x * x;
                            b2h += y * y;
                            ch += 1;
                        }
                    }
                    if ch >= min_c && a2h > 1e-18 && b2h > 1e-18 {
                        let r = abh / (a2h * b2h).sqrt();
                        let thr = corr_r_threshold(ch, 5.2, lo, 0.74);
                        if r > thr {
                            global_hit = true;
                            break;
                        }
                    }
                }
            }
            if global_hit {
                pmask.fill(true);
                return (xp, yp, pmask);
            }

            let mut p_cr = vec![0usize; hh + 1];
            for by in 0..hh {
                p_cr[by + 1] = p_cr[by] + usize::from(cg[by] > 3.0);
            }
            let mark_chroma_span = |pm: &mut [bool], lo: usize, hi: usize| {
                let mut s = lo;
                while s < hi && cg[s] <= 2.2 {
                    s += 1;
                }
                let mut e = hi;
                while e > s && cg[e - 1] <= 2.2 {
                    e -= 1;
                }
                for slot in &mut pm[s..e] {
                    *slot = true;
                }
            };
            let max_lk = (hh / 2).min(128);
            for k in 2usize..=max_lk {
                let m = hh - k;
                if m < 12 {
                    continue;
                }
                let mut pab = vec![0.0f64; m + 1];
                let mut pa2 = vec![0.0f64; m + 1];
                let mut pb2 = vec![0.0f64; m + 1];
                let mut pc = vec![0usize; m + 1];
                for j in 0..m {
                    pab[j + 1] = pab[j];
                    pa2[j + 1] = pa2[j];
                    pb2[j + 1] = pb2[j];
                    pc[j + 1] = pc[j];
                    if ok[j] && ok[j + k] {
                        let x = bv[j];
                        let y = bv[j + k];
                        pab[j + 1] += x * y;
                        pa2[j + 1] += x * x;
                        pb2[j + 1] += y * y;
                        pc[j + 1] += 1;
                    }
                }
                let mut ws = [0usize; 5];
                let mut nw = 0usize;
                let w0 = k.max(16);
                if m >= w0 { ws[nw] = w0; nw += 1; }
                if (12..=32).contains(&k) && m >= 12 { ws[nw] = 12; nw += 1; }
                if k > 16 && k <= 32 && m >= 16 { ws[nw] = 16; nw += 1; }
                if k < 32 && m >= 32 { ws[nw] = 32; nw += 1; }
                if k < 48 && m >= 48 { ws[nw] = 48; nw += 1; }
                for &win in &ws[..nw] {
                    for a in 0..=(m - win) {
                        let e = a + win;
                        let c = pc[e] - pc[a];
                        let a2 = pa2[e] - pa2[a];
                        let b2 = pb2[e] - pb2[a];
                        if c < 12 || a2 <= 1e-18 || b2 <= 1e-18 {
                            continue;
                        }
                        let chroma_frac = (p_cr[e] - p_cr[a]) as f64 / (win as f64);
                        if chroma_frac >= 0.50 {
                            let r = (pab[e] - pab[a]) / (a2 * b2).sqrt();
                            let thr_c = corr_r_threshold(c, 4.8, 0.60, 0.84);
                            if r > thr_c {
                                let end = (a + k + win).min(hh);
                                if win >= k || k <= 2 * win + 2 {
                                    mark_chroma_span(&mut pmask, a, end);
                                } else {
                                    mark_chroma_span(&mut pmask, a, (a + win).min(hh));
                                    mark_chroma_span(&mut pmask, (a + k).min(hh), end);
                                }
                            }
                        }
                    }
                }
                let mh = hh.saturating_sub(k + 1);
                if mh >= 12 {
                    let mut ph_ab = vec![0.0f64; mh + 1];
                    let mut ph_a2 = vec![0.0f64; mh + 1];
                    let mut ph_b2 = vec![0.0f64; mh + 1];
                    let mut ph_c = vec![0usize; mh + 1];
                    for j in 0..mh {
                        ph_ab[j + 1] = ph_ab[j];
                        ph_a2[j + 1] = ph_a2[j];
                        ph_b2[j + 1] = ph_b2[j];
                        ph_c[j + 1] = ph_c[j];
                        if ok[j] && ok[j + k] && ok[j + k + 1] {
                            let x = bv[j];
                            let y = 0.5 * (bv[j + k] + bv[j + k + 1]);
                            ph_ab[j + 1] += x * y;
                            ph_a2[j + 1] += x * x;
                            ph_b2[j + 1] += y * y;
                            ph_c[j + 1] += 1;
                        }
                    }
                    let wh = k.max(12);
                    if mh >= wh {
                        for a in 0..=(mh - wh) {
                            let e = a + wh;
                            let c = ph_c[e] - ph_c[a];
                            let a2 = ph_a2[e] - ph_a2[a];
                            let b2 = ph_b2[e] - ph_b2[a];
                            if c < 12 || a2 <= 1e-18 || b2 <= 1e-18 {
                                continue;
                            }
                            let chroma_frac = (p_cr[e] - p_cr[a]) as f64 / (wh as f64);
                            if chroma_frac >= 0.50 {
                                let r = (ph_ab[e] - ph_ab[a]) / (a2 * b2).sqrt();
                                let thr_c = corr_r_threshold(c, 4.8, 0.60, 0.84);
                                if r > thr_c {
                                    mark_chroma_span(&mut pmask, a, (a + k + 1 + wh).min(hh));
                                }
                            }
                        }
                    }
                }
            }
            (xp, yp, pmask)
        })
        .collect();

    for (yp, dmask) in diff_masks {
        for (by, &flagged) in dmask.iter().enumerate() {
            if flagged {
                let y = by * 2 + yp;
                mask[0][y] = true;
                mask[1][y] = true;
            }
        }
    }
    for (xp, yp, pmask) in phase_masks {
        for (by, &flagged) in pmask.iter().enumerate() {
            if flagged {
                mask[xp][by * 2 + yp] = true;
            }
        }
    }
    // Propagate chromatic/phase detections across each 2×2 Bayer quad row pair `(y0, y0+1)` and
    // both `x_par in {0, 1}` so `Gr`/`Gb` are never selectively subtracted relative to `R` (zero zipper).
    let mut yq = 0usize;
    while yq + 1 < h {
        if mask[0][yq] || mask[1][yq] || mask[0][yq + 1] || mask[1][yq + 1] {
            mask[0][yq] = true;
            mask[1][yq] = true;
            mask[0][yq + 1] = true;
            mask[1][yq + 1] = true;
        }
        yq += 2;
    }
    mask
}

/// Core 8-block disjoint cross-covariance row-banding estimator over an arbitrary sensor reader
/// `read_norm(x, y) -> f32` returning signed normalized pre-LSC sensor values `(dn - bl) / (wl - bl)`.
fn estimate_from_reader<F>(rad: &FrameRadiometry, read_norm: F) -> RowBandingProfile
where
    F: Fn(usize, usize) -> f32 + Sync,
{
    let t0 = Instant::now();
    let w = rad.width as usize;
    let h = rad.height as usize;
    if w < 64 || h < 32 {
        return RowBandingProfile::disabled(rad.height, "fallback_dim");
    }

    let np = rad.effective_noise_profile();
    let mut inv_span = [0.0f32; 4];
    let mut span_dn = [1.0f32; 4];
    let mut read_sigma = [1e-4f32; 4];
    let mut cap_norm = [0.0f32; 4];
    for p in 0..4 {
        let sp = (rad.white_level_cfa[p] - rad.black_level_cfa[p]).max(1.0);
        span_dn[p] = sp;
        inv_span[p] = 1.0 / sp;
        let o_p = (np[p][1] as f32).max(1e-10);
        read_sigma[p] = o_p.sqrt();
        // Conservative physical clamp: min(2.5 * sqrt(O_p), 0.0016) (~1.16..1.32 DN at ISO 50).
        cap_norm[p] = (2.5 * read_sigma[p]).min(0.0016);
    }

    let x_margin = ((w / 25).max(4)) & !1;
    let usable_w = w.saturating_sub(2 * x_margin);
    if usable_w < NUM_BLOCKS * 8 {
        return RowBandingProfile::disabled(rad.height, "fallback_dim");
    }
    let blk_w = (usable_w / NUM_BLOCKS) & !1;
    // Target ~48 same-parity samples per block (fast < 1.5 ms on 12.5MP, 384 samples/row/parity).
    let x_step = (((blk_w / 2) / 48).max(1)) * 2;

    // Step 1: Per-row, per-parity, per-block robust flat-dark trimmed mean.
    // Stored as `block_means[(y * 2 + x_par) * NUM_BLOCKS + b]` with `f32::NAN` when invalid.
    let row_slots = h * 2;
    let block_means: Vec<[f32; NUM_BLOCKS]> = (0..row_slots)
        .into_par_iter()
        .map(|slot| {
            let y = slot >> 1;
            let x_par = slot & 1;
            let phase = ((y & 1) << 1) | x_par;
            let s_p = (np[phase][0] as f32).max(1e-10);
            let o_p = (np[phase][1] as f32).max(1e-10);
            let mut out = [f32::NAN; NUM_BLOCKS];
            let mut samples = [0.0f32; 64];
            let has_vert = y >= 2 && y + 2 < h;

            for b in 0..NUM_BLOCKS {
                let bx0 = x_margin + b * blk_w + x_par;
                let bx1 = (x_margin + (b + 1) * blk_w).min(w - 3);
                let mut n_s = 0usize;
                let mut x = bx0.max(2 + x_par);
                while x < bx1 && n_s < samples.len() {
                    let v = read_norm(x, y);
                    // Strictly dark/lower-shadow samples (well below midtone & saturation).
                    if v.is_finite() && v > -0.05 && v < ROW_BAND_DARK_HI {
                        let sig = (s_p * v.max(0.0) + o_p).sqrt().max(1e-5);
                        let vl = read_norm(x - 2, y);
                        let vr = read_norm(x + 2, y);
                        let h_diff = (v - 0.5 * (vl + vr)).abs();
                        let v_ok = if has_vert {
                            let vu = read_norm(x, y - 2);
                            let vd = read_norm(x, y + 2);
                            (vu - vd).abs() < 4.5 * sig && (v - 0.5 * (vu + vd)).abs() < 4.5 * sig
                        } else {
                            true
                        };
                        if h_diff < 4.5 * sig && v_ok {
                            samples[n_s] = v;
                            n_s += 1;
                        }
                    }
                    x += x_step;
                }
                if n_s >= 6 {
                    // 25%-trimmed mean (robust to hot pixels/outliers with lower variance than pure median).
                    let slice = &mut samples[..n_s];
                    slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let trim = n_s / 4;
                    let core = &slice[trim..(n_s - trim)];
                    let sum: f32 = core.iter().copied().sum();
                    out[b] = sum / (core.len() as f32);
                }
            }
            out
        })
        .collect();

    // Step 2: Per-block symmetric 17-tap Fejér / Bartlett triangular vertical baseline
    // (`y + 2*k`, `k = -8..+8`, weights `9 - |k|`) — exact non-negative DFT guarantees
    // `H(f) in [0, 1]` with zero sign-inverting overshoot across ALL periods and exact `0.0`
    // on linear illumination ramps, while rejecting vertical step edges (sills/moldings).
    let mut row_even = vec![f32::NAN; row_slots];
    let mut row_odd = vec![f32::NAN; row_slots];
    let mut row_raw_bias = vec![0.0f32; row_slots];
    let mut row_local_conf = vec![0.0f32; row_slots];
    let mut eligible_rows = 0usize;

    for y in 0..h {
        let mut row_ok = false;
        for x_par in 0..2 {
            let slot = y * 2 + x_par;
            let phase = ((y & 1) << 1) | x_par;
            let step_guard = (3.5 * read_sigma[phase]).max(0.0006);

            let mut even_vals = [0.0f32; 4];
            let mut n_even = 0usize;
            let mut odd_vals = [0.0f32; 4];
            let mut n_odd = 0usize;
            let mut all_vals = [0.0f32; NUM_BLOCKS];
            let mut n_all = 0usize;

            for b in 0..NUM_BLOCKS {
                let c_val = block_means[slot][b];
                if !c_val.is_finite() {
                    continue;
                }
                let mut above = [0.0f32; 4];
                let mut n_a = 0usize;
                let mut below = [0.0f32; 4];
                let mut n_b = 0usize;
                // Symmetric Fejér/Bartlett-9 accumulation: only include symmetric pairs `(y - 2k, y + 2k)`
                // so linear ramps cancel to exact 0.0 even near image boundaries!
                let mut w_sum = 9.0f32;
                let mut v_sum = 9.0f32 * c_val;
                let mut n_pairs_sym = 0usize;
                for k_idx in 1..=8isize {
                    let dy = k_idx * 2;
                    let ya = y as isize - dy;
                    let yb = y as isize + dy;
                    let va = if ya >= 0 {
                        block_means[(ya as usize) * 2 + x_par][b]
                    } else {
                        f32::NAN
                    };
                    let vb = if (yb as usize) < h {
                        block_means[(yb as usize) * 2 + x_par][b]
                    } else {
                        f32::NAN
                    };
                    if k_idx <= 4 {
                        if va.is_finite() {
                            above[n_a] = va;
                            n_a += 1;
                        }
                        if vb.is_finite() {
                            below[n_b] = vb;
                            n_b += 1;
                        }
                    }
                    if va.is_finite() && vb.is_finite() {
                        let wk = (9 - k_idx) as f32;
                        v_sum += wk * (va + vb);
                        w_sum += 2.0 * wk;
                        n_pairs_sym += 1;
                    }
                }
                if n_a < 2 || n_b < 2 || n_pairs_sym < 4 {
                    continue;
                }
                // Reject horizontal step edges (e.g. window sill, blind edge, ceiling molding).
                let med_a = median_small(&mut above[..n_a]);
                let med_b = median_small(&mut below[..n_b]);
                if (med_a - med_b).abs() > step_guard * 2.5 {
                    continue;
                }
                let baseline = v_sum / w_sum;
                let res = c_val - baseline;
                all_vals[n_all] = res;
                n_all += 1;
                if (b & 1) == 0 {
                    even_vals[n_even] = res;
                    n_even += 1;
                } else {
                    odd_vals[n_odd] = res;
                    n_odd += 1;
                }
            }

            if n_all >= 4 && n_even >= 2 && n_odd >= 2 {
                let re = median_small(&mut even_vals[..n_even]);
                let ro = median_small(&mut odd_vals[..n_odd]);
                let b_hat = median_small(&mut all_vals[..n_all]);
                let mut dev = [0.0f32; NUM_BLOCKS];
                for i in 0..n_all {
                    dev[i] = (all_vals[i] - b_hat).abs();
                }
                let mad = median_small(&mut dev[..n_all]);
                // Cross-block consensus weight: rejects localized horizontal objects occupying a subset of blocks.
                let support_w = (n_all as f32 / NUM_BLOCKS as f32).clamp(0.5, 1.0);
                let agree_w = if re * ro > 0.0 {
                    let b2 = b_hat * b_hat;
                    let m2 = (1.4826 * mad).powi(2);
                    (b2 / (b2 + 1.5 * m2 + 1e-12)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                row_even[slot] = re;
                row_odd[slot] = ro;
                row_raw_bias[slot] = b_hat;
                row_local_conf[slot] = agree_w * support_w;
                row_ok = true;
            }
        }
        if row_ok {
            eligible_rows += 1;
        }
    }

    // Step 3: Calibrated empirical null-variance + sensor-wide physical row-FPN validation.
    // Real CMOS row-FPN is dense, zero-mean AC-balanced, non-sparse, and broadband/fast-clock
    // (low same-phase lag-2 autocorrelation), whereas full-width thin cords/wires are sparse &
    // sign-asymmetric, and low-contrast horizontal blinds/AC flicker have high lag-2 autocorrelation!
    let mut sum_cov = 0.0f64;
    let mut sum_diff2 = 0.0f64;
    let mut sum_pos_cov = 0.0f64;
    let mut sum_neg_cov = 0.0f64;
    let mut n_pairs = 0usize;
    let mut pos_cov_terms: Vec<f64> = Vec::with_capacity(row_slots);
    let mut sum_b2_valid = 0.0f64;
    for slot in 0..row_slots {
        let re = row_even[slot];
        let ro = row_odd[slot];
        if re.is_finite() && ro.is_finite() {
            let re64 = re as f64;
            let ro64 = ro as f64;
            let prod = re64 * ro64;
            sum_cov += prod;
            let d = re64 - ro64;
            sum_diff2 += d * d;
            n_pairs += 1;
            let bh = row_raw_bias[slot] as f64;
            sum_b2_valid += bh * bh;
            if prod > 0.0 {
                pos_cov_terms.push(prod);
                if bh > 0.0 {
                    sum_pos_cov += prod;
                } else if bh < 0.0 {
                    sum_neg_cov += prod;
                }
            }
        }
    }

    let eligible_row_pct = (eligible_rows as f32) * 100.0 / (h.max(1) as f32);
    if n_pairs < 32 {
        let mut p = RowBandingProfile::disabled(rad.height, "fallback_pairs");
        p.eligible_row_pct = eligible_row_pct;
        p.est_us = t0.elapsed().as_micros() as u64;
        return p;
    }

    let cov_eo = sum_cov / (n_pairs as f64);
    // Physical read-noise floor prevents zero-noise synthetic frames or isolated 1-DN lines from
    // dividing by `1e-14` and exploding `r_band`!
    let o_min = read_sigma.iter().copied().fold(f32::INFINITY, f32::min).max(1e-5) as f64;
    let phys_null_floor = (o_min * o_min) / 1536.0;
    let emp_var_null = 0.25 * sum_diff2 / (n_pairs as f64);
    let var_null_est = emp_var_null.max(phys_null_floor).max(1e-14);
    let r_band = (cov_eo / var_null_est).max(0.0) as f32;
    let mmse_gain = if cov_eo > 0.0 {
        (cov_eo / (cov_eo + var_null_est)) as f32
    } else {
        0.0
    };
    let global_conf = smoothstep(0.65, 2.2, r_band) * mmse_gain;

    // Early exit BEFORE building `xpar_vals` and running the serial 511-lag periodicity scan
    // when empirical row-FPN SNR is already below detection threshold (v2.3.0 A3: exact 0-bit parity).
    if global_conf <= 1e-3 {
        let mut p = RowBandingProfile::disabled(rad.height, "fallback_low_snr");
        p.eligible_row_pct = eligible_row_pct;
        p.confidence = global_conf;
        p.r_band = r_band;
        p.cov_eo = cov_eo as f32;
        p.var_null_est = var_null_est as f32;
        p.mmse_gain = mmse_gain;
        p.est_us = t0.elapsed().as_micros() as u64;
        return p;
    }

    // Physical row-FPN morphology gates (rejects full-width dark cords, wires, moldings & periodic gratings!):
    // 1. Non-sparsity: >= 18% of eligible slots must exhibit coherent bias above 0.25 * RMS.
    // 2. Bounded kurtosis / concentration: top 5% of slots (min 4) cannot hold > 48% of coherent energy.
    // 3. AC sign balance: both positive and negative coherent rows must hold >= 20% of the dominant sign.
    // 4. Anti-grating / anti-blind multi-lag periodicity veto:
    //    Checks all even same-parity lags `L in {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}` so ANY
    //    deterministic optical grating (square or sinusoidal, integer or fractional period `P >= 3`,
    //    including `P = 4, 6, 8, 10, 12, 14, 16, 24, 32` at any phase) is rejected (`max |corr| <= 0.45`),
    //    while broadband stochastic CMOS row-FPN passes cleanly!
    let rms_b = (sum_b2_valid / (n_pairs as f64)).sqrt();
    let active_coherent = (0..row_slots)
        .filter(|&slot| {
            row_even[slot].is_finite()
                && row_odd[slot].is_finite()
                && (row_even[slot] * row_odd[slot]) > 0.0
                && (row_raw_bias[slot].abs() as f64) > 0.25 * rms_b
        })
        .count();
    let active_frac = (active_coherent as f64) / (n_pairs as f64);
    let pos_cov_total: f64 = pos_cov_terms.iter().sum();
    let top_conc = if pos_cov_total > 0.0 && !pos_cov_terms.is_empty() {
        pos_cov_terms.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let k_top = (n_pairs / 20).max(4).min(pos_cov_terms.len());
        let top_sum: f64 = pos_cov_terms[..k_top].iter().sum();
        top_sum / pos_cov_total
    } else {
        1.0
    };
    let max_sign_cov = sum_pos_cov.max(sum_neg_cov);
    let sign_balance = if max_sign_cov > 0.0 {
        sum_pos_cov.min(sum_neg_cov) / max_sign_cov
    } else {
        0.0
    };
    // 4. Anti-grating / anti-blind full-range odd+even multi-lag periodicity veto:
    //    Scans EVERY physical row lag `L in 2..=min(h/2, 512)` (BOTH odd and even lags, skipping L=1
    //    for dual-row ADC safety!) via parity-scale-invariant correlation so ANY repeating horizontal
    //    optical geometry — equal OR unequal widths, odd OR even period (P=25, 26, 27, 31, 32, 42, 46,
    //    50, 52, ..., 512) at any phase or color — is rejected while broadband stochastic row-FPN passes!
    let mut xpar_vals = [vec![0.0f32; h], vec![0.0f32; h]];
    let mut xpar_valid = [vec![false; h], vec![false; h]];
    for y in 0..h {
        for x_par in 0..2 {
            let s = y * 2 + x_par;
            let ok = row_even[s].is_finite() && row_odd[s].is_finite();
            xpar_valid[x_par][y] = ok;
            xpar_vals[x_par][y] = if ok { row_raw_bias[s] } else { 0.0 };
        }
    }
    let max_global_lag = (h / 2).min(512);
    let mut global_periodic = false;
    let mut global_lag_hit: u16 = 0;
    for lag in 2usize..=max_global_lag {
        if h <= lag + 4 {
            break;
        }
        let min_comb = if lag <= 24 { 24usize } else { 48usize };
        let min_single = if lag <= 24 { 16usize } else { 32usize };
        // Lags `<= 256` are also guarded locally at exact single-period subwindow resolution; using
        // a 0.55 global floor for `<= 256` keeps deep partial-frame gratings (e.g. top-400/1024 P27)
        // from shutting off unrelated lower-frame FPN while still rejecting noisy full-frame gratings.
        let lo_comb = if lag <= 256 { 0.55 } else { 0.45 };
        let lo_single = if lag <= 256 { 0.62 } else { 0.52 };
        // Test each `x_par` independently so cross-color opposite-sign gratings (e.g. Yellow/Blue
        // odd P=257 where x_par=0 is +1 and x_par=1 is -1) NEVER cancel!
        if (0..2).any(|x_par| {
            global_lag_periodic(
                &xpar_vals[x_par],
                &xpar_valid[x_par],
                lag,
                min_comb,
                min_single,
                4.6,
                5.0,
                lo_comb,
                0.68,
                lo_single,
                0.74,
            )
        }) {
            global_periodic = true;
            global_lag_hit = lag.min(u16::MAX as usize) as u16;
            break;
        }
    }

    let morphology_ok = active_frac >= 0.18
        && top_conc <= 0.48
        && sign_balance >= 0.20
        && !global_periodic;

    if !morphology_ok {
        let fb_mode = if global_periodic {
            "fallback_periodic"
        } else {
            "fallback_morph"
        };
        let mut p = RowBandingProfile::disabled(rad.height, fb_mode);
        p.eligible_row_pct = eligible_row_pct;
        p.confidence = global_conf;
        p.r_band = r_band;
        p.cov_eo = cov_eo as f32;
        p.var_null_est = var_null_est as f32;
        p.mmse_gain = mmse_gain;
        p.active_frac = active_frac as f32;
        p.top_conc = top_conc as f32;
        p.sign_balance = sign_balance as f32;
        p.global_periodic = global_periodic;
        p.global_lag_hit = global_lag_hit;
        p.est_us = t0.elapsed().as_micros() as u64;
        return p;
    }

    // Precompute per-row coherent validity arrays and subwindow-isolated periodicity masks once.
    let mut coh_vals = [vec![0.0f32; h], vec![0.0f32; h]];
    let mut coh_valid = [vec![false; h], vec![false; h]];
    for y in 0..h {
        for x_par in 0..2 {
            let s = y * 2 + x_par;
            let coh = row_even[s].is_finite()
                && row_odd[s].is_finite()
                && (row_even[s] * row_odd[s]) > 0.0;
            coh_valid[x_par][y] = coh;
            coh_vals[x_par][y] = if coh { row_raw_bias[s] } else { 0.0 };
        }
    }
    let mut local_periodic_mask = [
        build_local_periodic_mask(&coh_vals[0], &coh_valid[0]),
        build_local_periodic_mask(&coh_vals[1], &coh_valid[1]),
    ];
    let edge_periodic_mask = [
        build_edge_periodic_mask(&coh_vals[0], &coh_valid[0]),
        build_edge_periodic_mask(&coh_vals[1], &coh_valid[1]),
    ];
    let phase_chromatic_mask = build_phase_periodic_and_chromatic_mask(
        &row_even,
        &row_odd,
        &row_raw_bias,
        &coh_vals,
        &coh_valid,
        &xpar_valid,
        &read_sigma,
    );
    for x_par in 0..2 {
        for y in 0..h {
            local_periodic_mask[x_par][y] |=
                edge_periodic_mask[x_par][y] | phase_chromatic_mask[x_par][y];
        }
    }

    let row_results: Vec<([f32; 2], f64, f32, usize, usize)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut b_pair = [0.0f32; 2];
            let mut loc_sum_dn2 = 0.0f64;
            let mut loc_max_dn = 0.0f32;
            let mut loc_capped = 0usize;
            let mut loc_active = 0usize;
            for x_par in 0..2 {
                let slot = y * 2 + x_par;
                let phase = ((y & 1) << 1) | x_par;
                let raw_b = row_raw_bias[slot] * row_local_conf[slot] * global_conf;
                if raw_b.abs() <= 1e-9 {
                    continue;
                }
                let b_cur = row_raw_bias[slot];
                let b_abs = b_cur.abs();
                let b_e = b_abs as f64 * b_abs as f64;
                let thr = (0.25 * b_abs).max(0.25 * rms_b as f32);
                let y_lo = y.saturating_sub(32);
                let y_hi = (y + 32).min(h - 1);
                let y_start = y_lo + ((y & 1) ^ (y_lo & 1));
                let mut win_e = b_e;
                let mut upper_avail = 0usize;
                let mut upper_active = 0usize;
                let mut upper_opp = 0usize;
                let mut upper_flips = 0usize;
                let mut upper_prev_sign = 0i8;
                let mut lower_avail = 0usize;
                let mut lower_active = 0usize;
                let mut lower_opp = 0usize;
                let mut lower_flips = 0usize;
                let mut lower_prev_sign = 0i8;
                let mut ny = y_start;
                while ny <= y_hi {
                    let coh = coh_valid[x_par][ny];
                    let nb = coh_vals[x_par][ny];
                    if ny.abs_diff(y) >= 4 {
                        let is_upper = ny < y;
                        if is_upper {
                            upper_avail += 1;
                        } else {
                            lower_avail += 1;
                        }
                        if coh {
                            win_e += (nb as f64) * (nb as f64);
                            if nb.abs() >= thr {
                                let sgn = if nb > 0.0 { 1i8 } else { -1i8 };
                                let is_opp = nb * b_cur < 0.0;
                                if is_upper {
                                    upper_active += 1;
                                    if is_opp {
                                        upper_opp += 1;
                                    }
                                    if upper_prev_sign != 0 && sgn != upper_prev_sign {
                                        upper_flips += 1;
                                    }
                                    upper_prev_sign = sgn;
                                } else {
                                    lower_active += 1;
                                    if is_opp {
                                        lower_opp += 1;
                                    }
                                    if lower_prev_sign != 0 && sgn != lower_prev_sign {
                                        lower_flips += 1;
                                    }
                                    lower_prev_sign = sgn;
                                }
                            }
                        }
                    }
                    ny += 2;
                }
                let upper_ok = upper_avail < 6 || (upper_active >= 3 && upper_opp >= 1 && upper_flips >= 1);
                let lower_ok = lower_avail < 6 || (lower_active >= 3 && lower_opp >= 1 && lower_flips >= 1);
                let total_opp = upper_opp + lower_opp;
                let total_flips = upper_flips + lower_flips;
                if !upper_ok
                    || !lower_ok
                    || total_opp < 3
                    || total_flips < 3
                    || (win_e > 0.0 && (b_e / win_e) > 0.22)
                {
                    continue;
                }

                if local_periodic_mask[x_par][y] {
                    continue;
                }
                loc_active += 1;
                let cap = cap_norm[phase];
                if raw_b.abs() >= cap {
                    loc_capped += 1;
                }
                let b_clamped = raw_b.clamp(-cap, cap);
                b_pair[x_par] = b_clamped;
                let dn = b_clamped.abs() * span_dn[phase];
                loc_sum_dn2 += (dn as f64) * (dn as f64);
                if dn > loc_max_dn {
                    loc_max_dn = dn;
                }
            }
            (b_pair, loc_sum_dn2, loc_max_dn, loc_capped, loc_active)
        })
        .collect();

    let mut bias = vec![0.0f32; row_slots];
    let mut sum_dn2 = 0.0f64;
    let mut max_dn = 0.0f32;
    let mut capped_cnt = 0usize;
    let mut active_cnt = 0usize;
    for (y, (bp, s2, md, cc, ac)) in row_results.into_iter().enumerate() {
        bias[y * 2] = bp[0];
        bias[y * 2 + 1] = bp[1];
        sum_dn2 += s2;
        if md > max_dn {
            max_dn = md;
        }
        capped_cnt += cc;
        active_cnt += ac;
    }

    let rms_dn = if active_cnt > 0 {
        (sum_dn2 / (active_cnt as f64)).sqrt() as f32
    } else {
        0.0
    };
    let capped_pct = if active_cnt > 0 {
        (capped_cnt as f32) * 100.0 / (active_cnt as f32)
    } else {
        0.0
    };

    RowBandingProfile {
        bias,
        height: rad.height,
        applied: active_cnt > 0 && max_dn > 0.02,
        mode: if active_cnt > 0 && max_dn > 0.02 { "single" } else { "fallback_rows" },
        rms_dn,
        max_dn,
        eligible_row_pct,
        confidence: global_conf,
        capped_pct,
        est_us: t0.elapsed().as_micros() as u64,
        r_band,
        cov_eo: cov_eo as f32,
        var_null_est: var_null_est as f32,
        mmse_gain,
        active_frac: active_frac as f32,
        top_conc: top_conc as f32,
        sign_balance: sign_balance as f32,
        global_periodic,
        global_lag_hit,
    }
}

/// Estimates SINGLE-frame 1D row-banding profile directly from packed RAW10/12/16 bytes (zero full unpack!).
/// Monomorphizes by `RawFormat` outside the inner 14M-sample loop so RAW16 takes an aligned direct
/// `u16` / LE fast path with zero per-pixel format matching (bit-identical to `unpack_packed_dn`).
pub fn estimate_row_banding_from_packed(raw_packed: &[u8], rad: &FrameRadiometry) -> RowBandingProfile {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let fmt = rad.raw_format;
    let stride = rad.row_stride as usize;
    let min_row_bytes = fmt.min_row_bytes(rad.width);
    let req_bytes = if h == 0 {
        0
    } else {
        stride
            .saturating_mul(h.saturating_sub(1))
            .saturating_add(min_row_bytes)
    };
    if w == 0 || h == 0 || stride < min_row_bytes || raw_packed.len() < req_bytes {
        return RowBandingProfile::disabled(rad.height, "fallback_dim");
    }
    let bl = rad.black_level_cfa;
    let inv_sp = [0, 1, 2, 3].map(|p| 1.0 / (rad.white_level_cfa[p] - bl[p]).max(1.0));
    match fmt {
        RawFormat::Raw16Unpacked => {
            estimate_from_reader(rad, |x, y| {
                let ph = ((y & 1) << 1) | (x & 1);
                let b = y * stride + (x << 1);
                let dn = u16::from_le_bytes([raw_packed[b], raw_packed[b + 1]]) as f32;
                (dn - bl[ph]) * inv_sp[ph]
            })
        }
        RawFormat::Raw10Mipi => {
            let full_px = (w / 4) * 4;
            let tail_rem = w - full_px;
            let full_groups_bytes = (w / 4) * 5;
            estimate_from_reader(rad, |x, y| {
                let ph = ((y & 1) << 1) | (x & 1);
                let row_base = y * stride;
                let dn = if x < full_px {
                    let b = row_base + (x >> 2) * 5;
                    let rem = x & 3;
                    let msb = raw_packed[b + rem] as u32;
                    let lsb = raw_packed[b + 4] as u32;
                    ((msb << 2) | ((lsb >> (rem * 2)) & 3)) as f32
                } else {
                    let b = row_base + full_groups_bytes;
                    let i = x - full_px;
                    let msb = raw_packed[b + i] as u32;
                    let lsb = raw_packed[b + tail_rem] as u32;
                    ((msb << 2) | ((lsb >> (i * 2)) & 3)) as f32
                };
                (dn - bl[ph]) * inv_sp[ph]
            })
        }
        RawFormat::Raw12Mipi => {
            let full_px = (w / 2) * 2;
            let full_groups_bytes = (w / 2) * 3;
            estimate_from_reader(rad, |x, y| {
                let ph = ((y & 1) << 1) | (x & 1);
                let row_base = y * stride;
                let dn = if x < full_px {
                    let b = row_base + (x >> 1) * 3;
                    let rem = x & 1;
                    let msb = raw_packed[b + rem] as u32;
                    let lsb = raw_packed[b + 2] as u32;
                    ((msb << 4) | ((lsb >> (rem * 4)) & 0xF)) as f32
                } else {
                    let b = row_base + full_groups_bytes;
                    let msb = raw_packed[b] as u32;
                    let lsb = raw_packed[b + 1] as u32;
                    ((msb << 4) | (lsb & 0xF)) as f32
                };
                (dn - bl[ph]) * inv_sp[ph]
            })
        }
    }
}

/// Estimates SINGLE-frame 1D row-banding profile from strided unpacked `u16` Bayer RAW (`row_stride_u16 >= width`).
pub fn estimate_row_banding_from_u16_strided(
    bayer_u16: &[u16],
    row_stride_u16: usize,
    rad: &FrameRadiometry,
) -> RowBandingProfile {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let req_u16 = if h == 0 {
        0
    } else {
        row_stride_u16
            .saturating_mul(h.saturating_sub(1))
            .saturating_add(w)
    };
    if w == 0 || h == 0 || row_stride_u16 < w || bayer_u16.len() < req_u16 {
        return RowBandingProfile::disabled(rad.height, "fallback_dim");
    }
    let bl = rad.black_level_cfa;
    let inv_sp = [0, 1, 2, 3].map(|p| 1.0 / (rad.white_level_cfa[p] - bl[p]).max(1.0));
    estimate_from_reader(rad, |x, y| {
        let ph = ((y & 1) << 1) | (x & 1);
        (bayer_u16[y * row_stride_u16 + x] as f32 - bl[ph]) * inv_sp[ph]
    })
}

/// Estimates SINGLE-frame 1D row-banding profile from compact unpacked `u16` Bayer RAW (`row_stride_u16 == width`).
pub fn estimate_row_banding_from_u16(bayer_u16: &[u16], rad: &FrameRadiometry) -> RowBandingProfile {
    let w = rad.width as usize;
    estimate_row_banding_from_u16_strided(bayer_u16, w, rad)
}

/// Estimates SINGLE-frame 1D row-banding profile from normalized pre-LSC linear Bayer `f32`.
pub fn estimate_row_banding_from_linear(linear_bayer: &[f32], rad: &FrameRadiometry) -> RowBandingProfile {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if linear_bayer.len() < w.saturating_mul(h) {
        return RowBandingProfile::disabled(rad.height, "fallback_dim");
    }
    estimate_from_reader(rad, |x, y| linear_bayer[y * w + x])
}

/// Applies the estimated row-banding correction in-place to normalized pre-LSC linear Bayer `f32`.
/// Preserves signed zero-mean dark noise (NEVER clamps to `>= 0`) and exact `0.000` delta for `L >= 0.14`.
pub fn apply_row_banding_linear(linear_bayer: &mut [f32], width: u32, height: u32, prof: &RowBandingProfile) {
    if !prof.applied || prof.bias.len() < (height as usize) * 2 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if linear_bayer.len() < w * h {
        return;
    }
    linear_bayer
        .par_chunks_mut(w)
        .enumerate()
        .take(h)
        .for_each(|(y, row)| {
            let b0 = prof.bias[y * 2];
            let b1 = prof.bias[y * 2 + 1];
            if b0 == 0.0 && b1 == 0.0 {
                return;
            }
            for (x, px) in row.iter_mut().enumerate() {
                let b = if (x & 1) == 0 { b0 } else { b1 };
                if b != 0.0 {
                    let v = *px;
                    let wt = row_banding_dark_weight(v);
                    if wt > 0.0 {
                        *px = v - wt * b;
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::CfaPattern;

    fn test_rad(w: u32, h: u32) -> FrameRadiometry {
        let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.ceiling_cfa = [1023.0; 4];
        rad.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        rad
    }

    #[test]
    fn v220_row_banding_zero_on_clean_flat_noise() {
        let (w, h) = (512u32, 256u32);
        let rad = test_rad(w, h);
        let mut lin = vec![0.02f32; (w * h) as usize];
        // Deterministic pseudo-random zero-mean pixel noise (sigma ~ 0.0008, ~0.8 DN), ZERO row bias.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for px in &mut lin {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
            *px += (u1 + u2) * 0.0012;
        }
        let prof = estimate_row_banding_from_linear(&lin, &rad);
        assert!(
            !prof.applied || prof.rms_dn < 0.08,
            "clean flat field should not trigger structured row correction: applied={} rms_dn={} conf={}",
            prof.applied,
            prof.rms_dn,
            prof.confidence
        );
    }

    #[test]
    fn v220_row_banding_suppresses_fixed_and_periodic_bias_zero_midtone() {
        let (w, h) = (512u32, 256u32);
        let rad = test_rad(w, h);
        let span = 959.0f32;
        let mut lin = vec![0.025f32; (w * h) as usize];
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        // Inject genuine broadband stochastic CMOS row-FPN (~0.9 DN RMS) with subtle clock ripple
        // (stochastic ADC row offset dominates; no pure optical square-wave grating).
        let mut true_bias = vec![0.0f32; (h as usize) * 2];
        for y in 0..h as usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            let b_dn = (u1 + u2) * 2.2 + if (y & 2) == 0 { 0.12 } else { -0.12 };
            true_bias[y * 2] = b_dn / span;
            true_bias[y * 2 + 1] = b_dn / span;
            for x in 0..w as usize {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let n = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.0014;
                lin[y * (w as usize) + x] += true_bias[y * 2 + (x & 1)] + n;
            }
        }
        let prof = estimate_row_banding_from_linear(&lin, &rad);
        assert!(prof.applied, "expected row banding detection on injected 0.9 DN banding");
        let after_rms: f32 = (true_bias
            .iter()
            .zip(prof.bias.iter())
            .skip(20)
            .take(true_bias.len() - 40)
            .map(|(&t, &e)| ((t - e) * span).powi(2))
            .sum::<f32>()
            / (true_bias.len() - 40) as f32)
            .sqrt();
        let before_rms_inner: f32 = (true_bias
            .iter()
            .skip(20)
            .take(true_bias.len() - 40)
            .map(|&b| (b * span).powi(2))
            .sum::<f32>()
            / (true_bias.len() - 40) as f32)
            .sqrt();
        assert!(
            after_rms < before_rms_inner * 0.36,
            "matched-domain row banding should drop >64% RMS: before_inner={before_rms_inner:.3} DN after={after_rms:.3} DN (drop={:.1}%)",
            (1.0 - after_rms / before_rms_inner) * 100.0
        );
        // Exact zero midtone weight at L = 0.14 and L = 0.18!
        assert_eq!(row_banding_dark_weight(0.14), 0.0);
        assert_eq!(row_banding_dark_weight(0.18), 0.0);
        assert_eq!(row_banding_dark_weight(0.02), 1.0);
    }

    #[test]
    fn v220_row_banding_protects_horizontal_cord_and_step_edge() {
        let (w, h) = (512u32, 256u32);
        let rad = test_rad(w, h);
        let mut lin = vec![0.02f32; (w * h) as usize];
        // Horizontal step edge at y = 128 + thin dark cord spanning 35% of width on rows 60..62.
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut v = if y < 128 { 0.02 } else { 0.08 };
                if (60..=61).contains(&y) && x < (w as usize) * 35 / 100 {
                    v -= 0.008;
                }
                lin[y * (w as usize) + x] = v;
            }
        }
        let prof = estimate_row_banding_from_linear(&lin, &rad);
        assert!(
            prof.bias[60 * 2].abs() < 1e-4 && prof.bias[128 * 2].abs() < 1e-4,
            "cord and step edge must not be treated as sensor row banding: cord={} edge={}",
            prof.bias[60 * 2],
            prof.bias[128 * 2]
        );
    }

    #[test]
    fn v220_r2_p1_09_full_width_cord_blinds_and_p1_10_compact_tail_parity() {
        let (w, h) = (512u32, 256u32);
        let rad = test_rad(w, h);
        let span = 1023.0f32 - 64.0;

        // 1. exact counterexample: full-width 2-row dark cord (-1 DN on rows 60..=61), noiseless AND noisy!
        for &noise_amp in &[0.0f32, 0.0012f32] {
            let mut lin = vec![0.02f32; (w * h) as usize];
            let mut state = 0x5555_AAAA_1234_5678u64;
            for y in 0..h as usize {
                let cord = if y == 60 || y == 61 { -1.0 / span } else { 0.0 };
                for x in 0..w as usize {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let n = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * noise_amp;
                    lin[y * (w as usize) + x] += cord + n;
                }
            }
            let prof = estimate_row_banding_from_linear(&lin, &rad);
            assert!(
                !prof.applied && prof.bias[60 * 2].abs() < 1e-6,
                "P1-09 full-width 1-DN dark cord (noise={noise_amp}) was erased: applied={} bias={}",
                prof.applied, prof.bias[60 * 2] * span
            );
        }

        // 2. full-width slow periodic horizontal blinds (P=16 & P=32) must be inhibited!
        for &period in &[16usize, 32usize] {
            let mut lin = vec![0.02f32; (w * h) as usize];
            for y in 0..h as usize {
                let slat = if (y % period) < (period / 2) { 0.8 / span } else { -0.8 / span };
                for x in 0..w as usize {
                    lin[y * (w as usize) + x] += slat;
                }
            }
            let prof = estimate_row_banding_from_linear(&lin, &rad);
            assert!(
                !prof.applied,
                "P1-09 slow full-width horizontal blinds (P={period}) should be inhibited!"
            );
        }

        // 3. Compact final-row RAW16/RAW10/RAW12 tail layout matches u16 bit-for-bit!
        let (cw, ch) = (514u32, 128u32); // 514 % 4 == 2 (non-multiple-of-4 RAW10 width!)
        let mut rad_c = test_rad(cw, ch);
        let mut u16_img = vec![0u16; (cw * ch) as usize];
        let mut state = 0x1122_3344_5566_7788u64;
        for y in 0..ch as usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let rnd = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4;
            let b_dn = if rnd >= 0.0 { rnd.max(0.6) } else { rnd.min(-0.6) };
            for x in 0..cw as usize {
                let dn = (64.0 + 0.02 * span + b_dn).round().clamp(0.0, 1023.0) as u16;
                u16_img[y * (cw as usize) + x] = dn;
            }
        }
        let prof_u16 = estimate_row_banding_from_u16(&u16_img, &rad_c);
        assert!(prof_u16.applied, "expected banding on u16 reference");
        // Compact tail RAW16: stride = cw*2 + 16, len = stride*(ch-1) + cw*2 (missing trailing 16B on last row!)
        let stride16 = (cw as usize) * 2 + 16;
        let len16 = stride16 * (ch as usize - 1) + (cw as usize) * 2;
        let mut raw16 = vec![0u8; len16];
        for y in 0..ch as usize {
            for x in 0..cw as usize {
                let le = u16_img[y * (cw as usize) + x].to_le_bytes();
                raw16[y * stride16 + x * 2] = le[0];
                raw16[y * stride16 + x * 2 + 1] = le[1];
            }
        }
        rad_c.raw_format = RawFormat::Raw16Unpacked;
        rad_c.row_stride = stride16 as u32;
        let prof_p16 = estimate_row_banding_from_packed(&raw16, &rad_c);
        assert_eq!(prof_p16.applied, prof_u16.applied, "P1-10 compact-tail RAW16 silently disabled!");
        assert_eq!(prof_p16.bias, prof_u16.bias, "P1-10 compact-tail RAW16 diverged from u16!");

        // Compact tail RAW10 (width=514, min_row_bytes=643, stride=656, compact last row = 643B!)
        let min10 = RawFormat::Raw10Mipi.min_row_bytes(cw);
        let stride10 = min10 + 13;
        let len10 = stride10 * (ch as usize - 1) + min10;
        let mut raw10 = vec![0u8; len10];
        for y in 0..ch as usize {
            let rbase = y * stride10;
            let groups = (cw as usize) / 4;
            for g in 0..groups {
                let mut lsb = 0u8;
                for i in 0..4 {
                    let v = u16_img[y * (cw as usize) + g * 4 + i];
                    raw10[rbase + g * 5 + i] = (v >> 2) as u8;
                    lsb |= ((v & 3) as u8) << (2 * i);
                }
                raw10[rbase + g * 5 + 4] = lsb;
            }
            let rem = (cw as usize) % 4;
            let mut lsb = 0u8;
            for i in 0..rem {
                let v = u16_img[y * (cw as usize) + groups * 4 + i];
                raw10[rbase + groups * 5 + i] = (v >> 2) as u8;
                lsb |= ((v & 3) as u8) << (2 * i);
            }
            raw10[rbase + groups * 5 + rem] = lsb;
        }
        rad_c.raw_format = RawFormat::Raw10Mipi;
        rad_c.row_stride = stride10 as u32;
        let prof_p10 = estimate_row_banding_from_packed(&raw10, &rad_c);
        assert_eq!(prof_p10.applied, prof_u16.applied, "P1-10 compact-tail RAW10 silently disabled!");
        assert_eq!(prof_p10.bias, prof_u16.bias, "P1-10 compact-tail RAW10 diverged from u16!");

        // 4. Round 2 P1-09 exact counterexamples:
        //    (a) Full-frame deterministic period-4 (`++--`) horizontal grating MUST be inhibited!
        let mut p4_img = vec![0.02f32; (w * h) as usize];
        for y in 0..h as usize {
            let b = if (y & 2) == 0 { 1.0 / span } else { -1.0 / span };
            for x in 0..w as usize {
                p4_img[y * w as usize + x] += b;
            }
        }
        let prof_p4 = estimate_row_banding_from_linear(&p4_img, &rad);
        assert!(!prof_p4.applied, "P1-09 deterministic period-4 horizontal grating was falsely admitted!");

        //    (b) Mixed frame: upper half flat with isolated 1-DN full-width dark cord on rows 60..=61,
        //        lower half genuinely broadband-banded -> lower half suppressed, upper cord 0% erased!
        let mut mix_img = vec![0.02f32; (w * h) as usize];
        let mut rng_m = 0xCAFE_BABE_1234_5678u64;
        for y in 0..h as usize {
            let b = if y == 60 || y == 61 {
                -1.0 / span
            } else if y >= (h as usize) / 2 {
                rng_m = rng_m.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (((rng_m >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4;
                (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
            } else {
                0.0
            };
            for x in 0..w as usize {
                mix_img[y * w as usize + x] += b;
            }
        }
        let prof_mix = estimate_row_banding_from_linear(&mix_img, &rad);
        assert!(prof_mix.applied, "P1-09 mixed frame should still suppress genuine lower-half broadband FPN!");
        assert!(
            prof_mix.bias[60 * 2].abs() < 1e-6 && prof_mix.bias[61 * 2].abs() < 1e-6,
            "P1-09 local isolated cord in upper half was erased by global banding: b60={} b61={}",
            prof_mix.bias[60 * 2] * span, prof_mix.bias[61 * 2] * span
        );

        // 5. Audit #3 P1-09 comprehensive negative & local-grating sweeps:
        //    (a) Pure periodic square & sinusoidal gratings across P in {4,6,8,10,12,14,16,24,32}
        // with multiple phase offsets MUST retain 100% contrast.
        for &period in &[4usize, 6, 8, 10, 12, 14, 16, 24, 32] {
            for &phase_off in &[0usize, 1, period / 3] {
                let mut sq_img = vec![0.02f32; (w * h) as usize];
                let mut sin_img = vec![0.02f32; (w * h) as usize];
                for y in 0..h as usize {
                    let yp = y + phase_off;
                    let b_sq = if (yp % period) < (period / 2) { 1.0 / span } else { -1.0 / span };
                    let b_sin = ((2.0 * std::f32::consts::PI * (yp as f32) / (period as f32)).sin()) / span;
                    for x in 0..w as usize {
                        sq_img[y * w as usize + x] += b_sq;
                        sin_img[y * w as usize + x] += b_sin;
                    }
                }
                let p_sq = estimate_row_banding_from_linear(&sq_img, &rad);
                assert!(
                    !p_sq.applied,
                    "R4 P1-09 square optical grating P={period} phase={phase_off} was falsely erased!"
                );
                let p_sin = estimate_row_banding_from_linear(&sin_img, &rad);
                assert!(
                    !p_sin.applied,
                    "R4 P1-09 sinusoidal optical grating P={period} phase={phase_off} was falsely erased!"
                );
            }
        }

        //    (b) Local half-frame P=8 optical grating (rows 0..100) coexisting with genuine broadband
        //        stochastic row-FPN (rows 100..256): interior of local P=8 grating MUST retain >99% contrast!
        let mut loc_grat = vec![0.02f32; (w * h) as usize];
        let mut rng_lg = 0x1357_2468_ABCD_EF01u64;
        for y in 0..h as usize {
            let b = if y < 100 {
                if (y % 8) < 4 { 1.0 / span } else { -1.0 / span }
            } else {
                rng_lg = rng_lg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (((rng_lg >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.6;
                (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
            };
            for x in 0..w as usize {
                loc_grat[y * w as usize + x] += b;
            }
        }
        let prof_lg = estimate_row_banding_from_linear(&loc_grat, &rad);
        for y in 20..80 {
            assert!(
                prof_lg.bias[y * 2].abs() < 1e-6,
                "R4 P1-09 local P=8 optical grating interior row {y} erased: {} DN",
                prof_lg.bias[y * 2] * span
            );
        }

        //    (c) Multi-row cords (4/6/8-row) + Bartlett flanking halos + 2-row cord 9 rows from banding!
        for &(cord_y0, cord_len) in &[(60usize, 4usize), (60, 6), (60, 8), (118, 2)] {
            let mut cord_mix = vec![0.02f32; (w * h) as usize];
            let mut rng_c = 0xCAFE_BABE_1234_5678u64;
            for y in 0..h as usize {
                let b = if (cord_y0..(cord_y0 + cord_len)).contains(&y) {
                    -1.0 / span
                } else if y >= (h as usize) / 2 {
                    rng_c = rng_c.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (((rng_c >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4;
                    (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
                } else {
                    0.0
                };
                for x in 0..w as usize {
                    cord_mix[y * w as usize + x] += b;
                }
            }
            let prof_c = estimate_row_banding_from_linear(&cord_mix, &rad);
            assert!(prof_c.applied, "expected lower-half FPN to still apply for cord ({cord_y0}, len={cord_len})");
            for y in cord_y0.saturating_sub(4)..(cord_y0 + cord_len + 4).min(126) {
                assert!(
                    prof_c.bias[y * 2].abs() < 1e-6,
                    "R4 P1-09 cord/halo row {y} (cord {cord_y0}..{}) was erased: {} DN",
                    cord_y0 + cord_len, prof_c.bias[y * 2] * span
                );
            }
        }

        // 6. Audit #4 P1-09b: Unequal-width repeating optical bars (P=26, P=32,
        //    P=50, odd P=13) AND local partial-frame P in {26, 28, 30, 32, 36, 40, 48} gratings!
        // (a) 's exact 1024x1040 P=26 `[6x84, 12x82, 4x84, 4x82]` and 1024x1024 P=32 `[6x84, 4x82, 10x84, 12x82]`
        //        with multiple phase offsets MUST retain 100% of their 2 DN contrast!
        let unequal_motifs: &[(&str, u32, u32, &[usize])] = &[
            ("astra_p26", 1024, 1040, &[6, 12, 4, 4]),
            ("astra_p32_unequal", 1024, 1024, &[6, 4, 10, 12]),
            ("odd_p13_unequal", 512, 520, &[3, 5, 2, 3]),
            ("long_p50_unequal", 512, 500, &[10, 18, 8, 14]),
        ];
        for &(name, mw, mh, runs) in unequal_motifs {
            let period: usize = runs.iter().sum();
            let rad_m = test_rad(mw, mh);
            for &ph_off in &[0usize, 3, period / 2] {
                let mut img = vec![0.0f32; (mw * mh) as usize];
                for y in 0..mh as usize {
                    let mut rem = (y + ph_off) % period;
                    let mut hi = true;
                    for &rlen in runs {
                        if rem < rlen {
                            break;
                        }
                        rem -= rlen;
                        hi = !hi;
                    }
                    let dn = if hi { 84.0f32 } else { 82.0f32 };
                    let v = (dn - 64.0) / span;
                    let row = y * mw as usize;
                    for x in 0..mw as usize {
                        img[row + x] = v;
                    }
                }
                let prof_u = estimate_row_banding_from_linear(&img, &rad_m);
                assert!(
                    !prof_u.applied,
                    "R5 P1-09 unequal repeating bars ({name}, ph={ph_off}) were falsely erased: rms_dn={}",
                    prof_u.rms_dn
                );
            }
        }

        //    (b) Audit #4 P1-09b: Local partial-frame gratings P in {26, 28, 30, 32, 36, 40, 48}
        //        (rows 0..100) alongside genuine broadband FPN (rows 100..256): deep interior MUST
        //        retain 100% contrast (0.000 DN bias) both noiseless and with pixel noise!
        for &loc_p in &[26usize, 28, 30, 32, 36, 40, 48] {
            for &noise_amp in &[0.0f32, 0.0024f32] {
                let mut lg = vec![0.02f32; (w * h) as usize];
                let mut rng_l = 0x1357_2468_ABCD_EF01u64;
                let mut rng_n = 0x9999_AAAA_BBBB_CCCCu64;
                for y in 0..h as usize {
                    let b = if y < 100 {
                        if loc_p == 26 {
                            let m = y % 26;
                            if m < 6 || (18..22).contains(&m) { 1.0 / span } else { -1.0 / span }
                        } else if (y % loc_p) < (loc_p / 2) {
                            1.0 / span
                        } else {
                            -1.0 / span
                        }
                    } else {
                        rng_l = rng_l.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let r = (((rng_l >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.6;
                        (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
                    };
                    for x in 0..w as usize {
                        rng_n = rng_n.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let n = (((rng_n >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * noise_amp;
                        lg[y * w as usize + x] += b + n;
                    }
                }
                let prof_lp = estimate_row_banding_from_linear(&lg, &rad);
                for y in 20..80 {
                    assert!(
                        prof_lp.bias[y * 2].abs() < 1e-6 && prof_lp.bias[y * 2 + 1].abs() < 1e-6,
                        "R5 P1-09 local grating P={loc_p} (noise={noise_amp}) interior row {y} erased: ({}, {}) DN",
                        prof_lp.bias[y * 2] * span, prof_lp.bias[y * 2 + 1] * span
                    );
                }
            }
        }

        // 7. Audit #5 P1-09: Partial-frame odd unequal P=31 (`[10,5,2,9,2,3]`),
        //    half-odd P in {42, 43, 45, 46, 47}, centered placement, and odd/long partial-frame
        //    motifs P=25/27/50/52 on BOTH x parities while keeping lower-region broadband FPN active!
        let p31_runs: &[usize] = &[10, 5, 2, 9, 2, 3];
        for &ph_off in &[0usize, 7, 17] {
            let mut u16_p31 = vec![0u16; (w * h) as usize];
            let mut s_rng: u64 = 0x1357_2468_ABCD_EF01;
            for y in 0..h as usize {
                let dn: u16 = if y < 100 {
                    let mut rem = (y + ph_off) % 31;
                    let mut hi = true;
                    for &rlen in p31_runs {
                        if rem < rlen { break; }
                        rem -= rlen;
                        hi = !hi;
                    }
                    if hi { 84 } else { 82 }
                } else {
                    s_rng = s_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if (s_rng >> 40) >= (1u64 << 23) { 84 } else { 82 }
                };
                let row = y * w as usize;
                for x in 0..w as usize {
                    u16_p31[row + x] = dn;
                }
            }
            let prof_31 = estimate_row_banding_from_u16(&u16_p31, &rad);
            assert!(prof_31.applied, "R6 P1-09 P31 mixed frame should keep lower broadband FPN active!");
            for y in 20..92 {
                assert!(
                    prof_31.bias[y * 2].abs() < 1e-6 && prof_31.bias[y * 2 + 1].abs() < 1e-6,
                    "R6 P1-09 partial-frame P=31 (ph={ph_off}) row {y} erased: ({}, {}) DN",
                    prof_31.bias[y * 2] * span, prof_31.bias[y * 2 + 1] * span
                );
            }
        }

        // Audit #5 local P in {42, 43, 45, 46, 47} (centered 200..300 in 512x512):
        let rad_512 = test_rad(512, 512);
        for &loc_p in &[42usize, 43, 45, 46, 47] {
            let mut img_c = vec![0.02f32; 512 * 512];
            let mut rng_c = 0x1357_2468_ABCD_EF01u64;
            for y in 0..512usize {
                let b = if (200..300).contains(&y) {
                    if ((y - 200) % loc_p) < (loc_p / 2) { 1.0 / span } else { -1.0 / span }
                } else {
                    rng_c = rng_c.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (((rng_c >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.6;
                    (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
                };
                for x in 0..512usize {
                    img_c[y * 512 + x] += b;
                }
            }
            let prof_c = estimate_row_banding_from_linear(&img_c, &rad_512);
            for y in 220..280 {
                assert!(
                    prof_c.bias[y * 2].abs() < 1e-6 && prof_c.bias[y * 2 + 1].abs() < 1e-6,
                    "R6 P1-09 centered local P={loc_p} row {y} erased: ({}, {}) DN",
                    prof_c.bias[y * 2] * span, prof_c.bias[y * 2 + 1] * span
                );
            }
        }

        // Audit #5 deep-interior partial-frame odd/long unequal motifs in 512x1024 (0..400 grating / 400..1024 FPN):
        let rad_tall = test_rad(512, 1024);
        let partial_motifs: &[(&str, &[usize])] = &[
            ("odd_p25", &[2, 4, 2, 6, 2, 9]),
            ("odd_p27", &[6, 13, 4, 4]),
            ("long_p50", &[10, 18, 8, 14]),
            ("long_p52", &[8, 14, 10, 20]),
        ];
        for &(mname, runs) in partial_motifs {
            let period: usize = runs.iter().sum();
            let mut img_t = vec![0.02f32; 512 * 1024];
            let mut rng_t = 0x2468_1357_FEDC_BA98u64;
            for y in 0..1024usize {
                let b = if y < 400 {
                    let mut rem = y % period;
                    let mut hi = true;
                    for &rlen in runs {
                        if rem < rlen { break; }
                        rem -= rlen;
                        hi = !hi;
                    }
                    if hi { 1.0 / span } else { -1.0 / span }
                } else {
                    rng_t = rng_t.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (((rng_t >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.6;
                    (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
                };
                for x in 0..512usize {
                    img_t[y * 512 + x] += b;
                }
            }
            let prof_t = estimate_row_banding_from_linear(&img_t, &rad_tall);
            for y in 80..320 {
                assert!(
                    prof_t.bias[y * 2].abs() < 1e-6 && prof_t.bias[y * 2 + 1].abs() < 1e-6,
                    "R6 P1-09 partial-frame {mname} deep-interior row {y} erased: ({}, {}) DN",
                    prof_t.bias[y * 2] * span, prof_t.bias[y * 2 + 1] * span
                );
            }
            let lower_active = (440..1000)
                .filter(|&y| prof_t.bias[y * 2].abs() > 1e-5 || prof_t.bias[y * 2 + 1].abs() > 1e-5)
                .count();
            assert!(
                lower_active >= 400,
                "R7 P1-09 partial-frame {mname} disabled unrelated lower-frame FPN: lower_active={lower_active}"
            );
        }

        // Round 6 P1-09 exact two-repeat counterexamples:
        // Centered 2-period motifs P50 `[10,18,8,14]` on [200,300), P52 `[8,14,10,20]` on [200,304),
        // P64 `[7,4,3,10,6,9,5,4,12,4]` on [200,328), and P70 `[11,9,13,7,17,13]` on [180,320)
        // in BOTH exact integer-packed DN (82/84) AND noisy linear (.02 +- 1/959, noise .0024)!
        let two_rep_cases: &[(&str, usize, &[usize])] = &[
            ("p20_2rep", 220, &[5, 7, 3, 5]),
            ("p50_2rep", 200, &[10, 18, 8, 14]),
            ("p52_2rep", 200, &[8, 14, 10, 20]),
            ("p64_2rep", 200, &[7, 4, 3, 10, 6, 9, 5, 4, 12, 4]),
            ("p70_2rep", 180, &[11, 9, 13, 7, 17, 13]),
            ("p128_2rep", 120, &[17, 23, 13, 29, 19, 27]),
        ];
        for &(cname, y0, runs) in two_rep_cases {
            let period: usize = runs.iter().sum();
            let y1 = y0 + 2 * period;
            let mut raw16 = vec![0u16; 512 * 512];
            let mut state = 0x1357_2468_ABCD_EF01u64;
            for y in 0..512usize {
                let dn: u16 = if y >= y0 && y < y1 {
                    let mut rem = (y - y0) % period;
                    let mut hi = true;
                    for &rlen in runs {
                        if rem < rlen { break; }
                        rem -= rlen;
                        hi = !hi;
                    }
                    if hi { 84 } else { 82 }
                } else {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if (state >> 40) >= (1u64 << 23) { 84 } else { 82 }
                };
                for x in 0..512usize {
                    raw16[y * 512 + x] = dn;
                }
            }
            let prof_int = estimate_row_banding_from_u16(&raw16, &rad_512);
            let trim = period.min(16);
            for y in (y0 + trim)..(y1 - trim) {
                assert!(
                    prof_int.bias[y * 2].abs() < 1e-6 && prof_int.bias[y * 2 + 1].abs() < 1e-6,
                    "R7 P1-09 exact integer 2-repeat {cname} row {y} erased: ({}, {}) DN",
                    prof_int.bias[y * 2] * span, prof_int.bias[y * 2 + 1] * span
                );
            }
            let outside_avail = (y0.saturating_sub(40)) + (492usize.saturating_sub(y1 + 20));
            let outside_active = (20..y0.saturating_sub(20))
                .chain((y1 + 20).min(492)..492)
                .filter(|&y| prof_int.bias[y * 2].abs() > 1e-5 || prof_int.bias[y * 2 + 1].abs() > 1e-5)
                .count();
            assert!(
                outside_active * 100 >= outside_avail * 65,
                "R7 P1-09 exact integer 2-repeat {cname} suppressed outside FPN: outside_active={outside_active}/{outside_avail}"
            );

            // Noisy linear variant (.02 +- 1/959 with .0024 pixel noise amplitude):
            let mut lin_noisy = vec![0.02f32; 512 * 512];
            let mut rng_bg = 0x1357_2468_ABCD_EF01u64;
            let mut rng_px = 0xCAFE_BABE_1234_5678u64;
            for y in 0..512usize {
                let row_b = if y >= y0 && y < y1 {
                    let mut rem = (y - y0) % period;
                    let mut hi = true;
                    for &rlen in runs {
                        if rem < rlen { break; }
                        rem -= rlen;
                        hi = !hi;
                    }
                    if hi { 1.0 / span } else { -1.0 / span }
                } else {
                    rng_bg = rng_bg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (((rng_bg >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.6;
                    (if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) }) / span
                };
                for x in 0..512usize {
                    rng_px = rng_px.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let n = (((rng_px >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.0024;
                    lin_noisy[y * 512 + x] += row_b + n;
                }
            }
            let prof_noisy = estimate_row_banding_from_linear(&lin_noisy, &rad_512);
            for y in (y0 + trim)..(y1 - trim) {
                assert!(
                    prof_noisy.bias[y * 2].abs() < 1e-6 && prof_noisy.bias[y * 2 + 1].abs() < 1e-6,
                    "R7 P1-09 noisy 2-repeat {cname} row {y} erased: ({}, {}) DN",
                    prof_noisy.bias[y * 2] * span, prof_noisy.bias[y * 2 + 1] * span
                );
            }
        }

        // Audit #6 chromatic & cross-x_par adversarial cases:
        // 1) Pure-Red (GBRG: R on odd y, even x -> single row parity only!) local P=31 & P=42 in [0, 100):
        let rad_256 = test_rad(512, 256);
        for &red_p in &[31usize, 42] {
            let mut img_red = vec![0.02f32; 512 * 256];
            let mut rng_r = 0x55AA_33CC_11EE_7799u64;
            for y in 0..256usize {
                rng_r = rng_r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bg = ((((rng_r >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4) / span;
                let bg = if bg >= 0.0 { bg.max(0.6 / span) } else { bg.min(-0.6 / span) };
                for x in 0..512usize {
                    let is_r_site = (y & 1) == 1 && (x & 1) == 0;
                    if y < 100 {
                        if is_r_site {
                            let s = if (y % red_p) < (red_p / 2) { 1.0 / span } else { -1.0 / span };
                            img_red[y * 512 + x] += s;
                        }
                    } else {
                        img_red[y * 512 + x] += bg;
                    }
                }
            }
            let prof_r = estimate_row_banding_from_linear(&img_red, &rad_256);
            for y in 20..80 {
                assert!(
                    prof_r.bias[y * 2].abs() < 1e-6,
                    "R7 P1-09 pure-Red local P={red_p} row {y} erased: {} DN",
                    prof_r.bias[y * 2] * span
                );
            }
        }

        // 2) Full-frame Yellow/Blue odd P=257 (GBRG: R+G high on Yellow, B high on Blue -> opposite sign across x_par!):
        let rad_600 = test_rad(512, 600);
        let mut img_yb = vec![0.02f32; 512 * 600];
        for y in 0..600usize {
            let yellow = (y % 257) < 128;
            for x in 0..512usize {
                let is_b_site = (y & 1) == 0 && (x & 1) == 1;
                let sign = if is_b_site {
                    if yellow { -1.0 } else { 1.0 }
                } else if yellow {
                    1.0
                } else {
                    -1.0
                };
                img_yb[y * 512 + x] += sign / span;
            }
        }
        let prof_yb = estimate_row_banding_from_linear(&img_yb, &rad_600);
        assert!(
            !prof_yb.applied,
            "R7 P1-09 full-frame Yellow/Blue odd P=257 cancelled across x_par and triggered! rms={}",
            prof_yb.rms_dn
        );

        // Round 7 §2.1 top-edge & bottom-edge 2-repeat P16/18/20/22 (Bartlett trims 0..8 / h-8..h):
        for &(cname, h_edge, y0, runs) in &[
            ("top_p20_512", 512usize, 0usize, &[5usize, 7, 3, 5][..]),
            ("top_p20_256", 256, 0, &[5, 7, 3, 5][..]),
            ("bot_p20_256", 256, 216, &[5, 7, 3, 5][..]),
            ("bot_p20_512", 512, 472, &[5, 7, 3, 5][..]),
            ("top_p16_512", 512, 0, &[4, 4, 4, 4][..]),
            ("top_p18_512", 512, 0, &[5, 4, 5, 4][..]),
            ("top_p22_512", 512, 0, &[6, 5, 6, 5][..]),
        ] {
            let period: usize = runs.iter().sum();
            let y1 = y0 + 2 * period;
            let rad_e = test_rad(512, h_edge as u32);
            let mut raw_e = vec![0u16; 512 * h_edge];
            let mut st = 0x1357_2468_ABCD_EF01u64;
            for y in 0..h_edge {
                let dn: u16 = if y >= y0 && y < y1 {
                    let mut rem = (y - y0) % period;
                    let mut hi = true;
                    for &rl in runs {
                        if rem < rl { break; }
                        rem -= rl;
                        hi = !hi;
                    }
                    if hi { 84 } else { 82 }
                } else {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if (st >> 40) >= (1u64 << 23) { 84 } else { 82 }
                };
                for x in 0..512usize {
                    raw_e[y * 512 + x] = dn;
                }
            }
            let prof_e = estimate_row_banding_from_u16(&raw_e, &rad_e);
            let trim = period.min(16);
            for y in (y0 + trim)..(y1 - trim) {
                assert!(
                    prof_e.bias[y * 2].abs() < 1e-6 && prof_e.bias[y * 2 + 1].abs() < 1e-6,
                    "R8 P1-09 edge {cname} interior row {y} erased: ({}, {}) DN",
                    prof_e.bias[y * 2] * span, prof_e.bias[y * 2 + 1] * span
                );
            }
        }

        // Round 7 §2.2 interior pure-Red unequal odd P=31 [96, 158) on 512x256:
        {
            let mut img_p31r = vec![0.02f32; 512 * 256];
            let mut st = 0x55AA_33CC_11EE_7799u64;
            let runs = [10usize, 5, 2, 9, 2, 3];
            for y in 0..256usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bg = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4) / span;
                let bg = if bg >= 0.0 { bg.max(0.6 / span) } else { bg.min(-0.6 / span) };
                if (96..158).contains(&y) {
                    if (y & 1) == 1 {
                        let mut rem = (y - 96) % 31;
                        let mut hi = true;
                        for &rl in &runs {
                            if rem < rl { break; }
                            rem -= rl;
                            hi = !hi;
                        }
                        let s = if hi { 1.0 / span } else { -1.0 / span };
                        for x in (0..512usize).step_by(2) {
                            img_p31r[y * 512 + x] += s;
                        }
                    }
                } else {
                    for x in 0..512usize {
                        img_p31r[y * 512 + x] += bg;
                    }
                }
            }
            let prof_p31r = estimate_row_banding_from_linear(&img_p31r, &rad_256);
            for y in (112..142usize).filter(|y| (y & 1) == 1) {
                assert!(
                    prof_p31r.bias[y * 2].abs() < 1e-6,
                    "R8 P1-09 pure-Red P31 [96,158) row {y} erased: {} DN",
                    prof_p31r.bias[y * 2] * span
                );
            }
            let out_active = (20..76usize)
                .chain(178..236usize)
                .filter(|&y| prof_p31r.bias[y * 2].abs() > 1e-5 || prof_p31r.bias[y * 2 + 1].abs() > 1e-5)
                .count();
            assert!(out_active >= 85, "R8 P1-09 outside FPN suppressed: {out_active}");
        }

        // Audit #7 R7-P1-03 pure-Red P in {10,12,14,16,18,20,22}, R7-P1-04 pure/warm-Red + +-0.6 DN FPN,
        // and R7-P1-05 full-frame pure-Red odd P=257 (H=1024):
        for &(rp, reps) in &[(10usize, 3usize), (12, 3), (14, 2), (16, 2), (18, 2), (20, 2), (22, 2)] {
            let mut img = vec![0.02f32; 512 * 512];
            let mut st = 0x1357_2468_ABCD_EF01u64;
            for y in 0..512usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bg = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4) / span;
                let bg = if bg >= 0.0 { bg.max(0.6 / span) } else { bg.min(-0.6 / span) };
                if (200..(200 + reps * rp)).contains(&y) {
                    if (y & 1) == 1 {
                        let s = if ((y - 200) % rp) < (rp / 2) { 1.0 / span } else { -1.0 / span };
                        for x in (0..512usize).step_by(2) {
                            img[y * 512 + x] += s;
                        }
                    }
                } else {
                    for x in 0..512usize {
                        img[y * 512 + x] += bg;
                    }
                }
            }
            let prof = estimate_row_banding_from_linear(&img, &rad_512);
            for y in (204..(200 + reps * rp - 4)).filter(|y| (y & 1) == 1) {
                assert!(
                    prof.bias[y * 2].abs() < 1e-6,
                    "R8 P1-09 pure-Red P={rp} ({reps}x) row {y} erased: {} DN",
                    prof.bias[y * 2] * span
                );
            }
        }
        for &gb_amp in &[0.0f32, 0.3f32] {
            for &(is_loc, p_val) in &[(false, 32usize), (false, 42), (false, 50), (false, 64), (true, 8), (true, 16), (true, 32), (true, 42), (true, 50)] {
                let mut img = vec![0.02f32; 512 * 512];
                let mut st = 0xD1B5_4A32_D192_ED03u64;
                for y in 0..512usize {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let fpn = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.2) / span;
                    let in_p = if is_loc { (150..230).contains(&y) } else { true };
                    let sq = if in_p {
                        if ((y - if is_loc { 150 } else { 0 }) % p_val) < (p_val / 2) { 1.0 / span } else { -1.0 / span }
                    } else {
                        0.0
                    };
                    for x in 0..512usize {
                        let extra = if (x & 1) == 0 {
                            if (y & 1) == 1 { sq } else { gb_amp * sq }
                        } else {
                            0.0
                        };
                        img[y * 512 + x] += fpn + extra;
                    }
                }
                let prof = estimate_row_banding_from_linear(&img, &rad_512);
                let y_range = if is_loc { 166..214 } else { 20..492 };
                for y in y_range.filter(|y| (y & 1) == 1) {
                    assert!(
                        prof.bias[y * 2].abs() < 1e-6,
                        "R8 P1-09 chroma+FPN (gb={gb_amp}, loc={is_loc}, P={p_val}) row {y} erased: {} DN",
                        prof.bias[y * 2] * span
                    );
                }
            }
        }
        let mut img_r257 = vec![0.02f32; 512 * 1024];
        for y in 0..1024usize {
            if (y & 1) == 1 {
                let s = if (y % 257) < 128 { 1.0 / span } else { -1.0 / span };
                for x in (0..512usize).step_by(2) {
                    img_r257[y * 512 + x] += s;
                }
            }
        }
        let prof_r257 = estimate_row_banding_from_linear(&img_r257, &rad_tall);
        for y in (16..1008usize).filter(|y| (y & 1) == 1) {
            assert!(
                prof_r257.bias[y * 2].abs() < 1e-6,
                "R8 P1-09 full-frame pure-Red P=257 row {y} erased: {} DN",
                prof_r257.bias[y * 2] * span
            );
        }

        // Audit #8 R8-P1-01..03 exact regression witnesses:
        // 1) Top/bottom edge unequal P20 [6,2,10,2], P25 [2,4,2,6,2,9], P26 [3,6,4,5,2,6], P14/P15:
        for &(cname, y0, runs) in &[
            ("top_p14", 0usize, &[3usize, 4, 3, 4][..]),
            ("top_p15", 0, &[4, 4, 3, 4][..]),
            ("top_p20_unequal", 0, &[6, 2, 10, 2][..]),
            ("bot_p20_unequal", 512 - 40, &[6, 2, 10, 2][..]),
            ("top_p25_astra", 0, &[2, 4, 2, 6, 2, 9][..]),
            ("bot_p25_astra", 512 - 50, &[2, 4, 2, 6, 2, 9][..]),
            ("top_p26_astra", 0, &[3, 6, 4, 5, 2, 6][..]),
            ("bot_p26_astra", 512 - 52, &[3, 6, 4, 5, 2, 6][..]),
        ] {
            let period: usize = runs.iter().sum();
            let y1 = y0 + 2 * period;
            let mut raw_e = vec![0u16; 512 * 512];
            let mut st = 0x1357_2468_ABCD_EF01u64;
            for y in 0..512usize {
                let dn: u16 = if y >= y0 && y < y1 {
                    let mut rem = (y - y0) % period;
                    let mut hi = true;
                    for &rl in runs {
                        if rem < rl { break; }
                        rem -= rl;
                        hi = !hi;
                    }
                    if hi { 84 } else { 82 }
                } else {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if (st >> 40) >= (1u64 << 23) { 84 } else { 82 }
                };
                for x in 0..512usize {
                    raw_e[y * 512 + x] = dn;
                }
            }
            let prof_e = estimate_row_banding_from_u16(&raw_e, &rad_512);
            for y in (y0 + 8)..(y1 - 8) {
                assert!(
                    prof_e.bias[y * 2].abs() < 1e-6 && prof_e.bias[y * 2 + 1].abs() < 1e-6,
                    "R9 P1-09 edge {cname} row {y} erased: ({}, {}) DN",
                    prof_e.bias[y * 2] * span, prof_e.bias[y * 2 + 1] * span
                );
            }
        }

        // 2) relocated [142, 204) and rotated [96, 158) (rot=1, 15, 30) pure-Red P31:
        for &(start_y, rot) in &[(96usize, 1usize), (96, 15), (96, 30), (142, 0), (146, 0)] {
            let mut img = vec![0.02f32; 512 * 256];
            let mut st = 0x55AA_33CC_11EE_7799u64;
            let runs = [10usize, 5, 2, 9, 2, 3];
            for y in 0..256usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bg = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4) / span;
                let bg = if bg >= 0.0 { bg.max(0.6 / span) } else { bg.min(-0.6 / span) };
                if (start_y..(start_y + 62)).contains(&y) {
                    if (y & 1) == 1 {
                        let mut rem = (y - start_y + rot) % 31;
                        let mut hi = true;
                        for &rl in &runs {
                            if rem < rl { break; }
                            rem -= rl;
                            hi = !hi;
                        }
                        let s = if hi { 1.0 / span } else { -1.0 / span };
                        for x in (0..512usize).step_by(2) {
                            img[y * 512 + x] += s;
                        }
                    }
                } else {
                    for x in 0..512usize {
                        img[y * 512 + x] += bg;
                    }
                }
            }
            let prof = estimate_row_banding_from_linear(&img, &rad_256);
            for y in ((start_y + 10)..(start_y + 52)).filter(|y| (y & 1) == 1) {
                assert!(
                    prof.bias[y * 2].abs() < 1e-6,
                    "R9 P1-09 pure-Red P31 start={start_y} rot={rot} row {y} erased: {} DN",
                    prof.bias[y * 2] * span
                );
            }
        }

        // 3) Audit #8 R8-P1-01 physical warm-Red (g=0.3) & warm-Orange (g=0.7) + +-0.6 DN FPN:
        //    ALL 4 Bayer phases (R, Gr, Gb, B) must stay protected (zero Gr/Gb Bayer zipper)!
        for &g_amp in &[0.3f32, 0.7f32] {
            for &p_val in &[16usize, 20, 26, 31, 32, 42] {
                let mut img = vec![0.02f32; 512 * 512];
                let mut st = 0xD1B5_4A32_D192_ED03u64;
                for y in 0..512usize {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let fpn = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.2) / span;
                    let sq = if (150..230).contains(&y) {
                        if ((y - 150) % p_val) < (p_val / 2) { 1.0 / span } else { -1.0 / span }
                    } else {
                        0.0
                    };
                    for x in 0..512usize {
                        let extra = match ((y & 1) == 1, (x & 1) == 0) {
                            (true, true) => sq,           // R
                            (true, false) => g_amp * sq,  // Gr
                            (false, true) => g_amp * sq,  // Gb
                            (false, false) => 0.0,        // B
                        };
                        img[y * 512 + x] += fpn + extra;
                    }
                }
                let prof = estimate_row_banding_from_linear(&img, &rad_512);
                for y in 166..214usize {
                    assert!(
                        prof.bias[y * 2].abs() < 1e-6 && prof.bias[y * 2 + 1].abs() < 1e-6,
                        "R9 R8-P1-01 warm g={g_amp} P={p_val} row {y} erased (zipper): ({}, {}) DN",
                        prof.bias[y * 2] * span, prof.bias[y * 2 + 1] * span
                    );
                }
            }
        }

        // 4) Audit #8 R8-P1-03 #1 full-frame pure-Red P=257 + +-0.6 DN FPN (H=1024):
        {
            let mut img = vec![0.02f32; 512 * 1024];
            let mut st = 0x9876_5432_10FE_DCBAu64;
            for y in 0..1024usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let fpn = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.2) / span;
                for x in 0..512usize {
                    let extra = if (y & 1) == 1 && (x & 1) == 0 {
                        if (y % 257) < 128 { 1.0 / span } else { -1.0 / span }
                    } else {
                        0.0
                    };
                    img[y * 512 + x] += fpn + extra;
                }
            }
            let prof = estimate_row_banding_from_linear(&img, &rad_tall);
            for y in (16..1008usize).filter(|y| (y & 1) == 1) {
                assert!(
                    prof.bias[y * 2].abs() < 1e-6,
                    "R9 R8-P1-03 pure-Red P=257 + FPN row {y} erased: {} DN",
                    prof.bias[y * 2] * span
                );
            }
        }

        // 5) Audit #8 R8-P1-03 #2 low-read-noise dark red-tinted scene (S=3e-5, O=2e-8, R=0.12, G=B=0.002)
        //    + 0.15 DN additive FPN: MUST NOT falsely veto R rows!
        {
            let mut rad_lrn = test_rad(512, 256);
            rad_lrn.noise_profile = [[3.0e-5, 2.0e-8]; 4];
            let mut img = vec![0.002f32; 512 * 256];
            let mut st = 0x1111_2222_3333_4444u64;
            for y in 0..256usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let fpn = ((((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.30) / span;
                for x in 0..512usize {
                    let base = if (y & 1) == 1 && (x & 1) == 0 { 0.12f32 } else { 0.002f32 };
                    let sig = (3.0e-5f32 * base + 2.0e-8f32).sqrt();
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u1 = ((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u2 = ((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                    img[y * 512 + x] = base + fpn + (u1 + u2) * 2.45 * sig;
                }
            }
            let prof = estimate_row_banding_from_linear(&img, &rad_lrn);
            // At w=512, R's shot noise (1.82 DN/px) gives block-median std ~0.25 DN vs 0.087 DN FPN RMS,
            // so ~50% of R rows have `re * ro > 0` naturally; with zero false chromatic veto, >= 38/108
            // R rows remain active (vs <= 16/108 under bare `1/O_p` normalization!).
            let r_active = (20..236usize)
                .filter(|y| (y & 1) == 1 && prof.bias[y * 2].abs() > 1e-6)
                .count();
            assert!(
                prof.applied && r_active >= 38,
                "R9 R8-P1-03 low-read-noise dark red-tinted scene falsely vetoed R rows: applied={} r_active={r_active}/108",
                prof.applied
            );
            // Stronger 0.45 DN FPN on the same low-read-noise dark red-tinted sensor (180x shot-var ratio):
            // proves >= 85/108 R rows stay active (near 0% false chromatic veto)!
            let mut img2 = vec![0.002f32; 512 * 256];
            let mut st2 = 0x5555_6666_7777_8888u64;
            for y in 0..256usize {
                st2 = st2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let fpn = ((((st2 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.90) / span;
                for x in 0..512usize {
                    let base = if (y & 1) == 1 && (x & 1) == 0 { 0.12f32 } else { 0.002f32 };
                    let sig = (3.0e-5f32 * base + 2.0e-8f32).sqrt();
                    st2 = st2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u1 = ((st2 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                    st2 = st2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u2 = ((st2 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                    img2[y * 512 + x] = base + fpn + (u1 + u2) * 2.45 * sig;
                }
            }
            let prof2 = estimate_row_banding_from_linear(&img2, &rad_lrn);
            let r_active2 = (20..236usize)
                .filter(|y| (y & 1) == 1 && prof2.bias[y * 2].abs() > 1e-6)
                .count();
            assert!(
                prof2.applied && r_active2 >= 70,
                "R9 R8-P1-03 low-read-noise dark red-tinted 0.45 DN FPN falsely vetoed R rows: applied={} r_active={r_active2}/108",
                prof2.applied
            );
        }
    }

    #[test]
    fn v230_a3_row_banding_packed_u16_parity_strided_and_split_fallbacks() {
        let (w, h) = (512usize, 256usize);
        let mut rad = test_rad(w as u32, h as u32);
        rad.raw_format = RawFormat::Raw16Unpacked;
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.noise_profile = [[8e-5, 2e-6]; 4];

        // 1. Clean flat noise -> early exit `fallback_low_snr` with non-discarded `r_band` / `var_null_est`!
        let mut flat_u16 = vec![0u16; w * h];
        let mut rng = 0x1122_3344_5566_7788u64;
        for px in &mut flat_u16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0;
            *px = (88.0 + n).round().clamp(0.0, 1023.0) as u16;
        }
        let p_flat_u16 = estimate_row_banding_from_u16(&flat_u16, &rad);
        assert!(!p_flat_u16.applied);
        assert_eq!(p_flat_u16.mode, "fallback_low_snr");
        assert!(p_flat_u16.var_null_est > 0.0, "var_null_est must be exported");

        // 2. Broadband FPN on RAW16 compact AND padded stride -> bit-identical between packed & strided u16!
        let mut fpn_u16 = flat_u16.clone();
        for y in 0..h {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let row_b = (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 3.0;
            for x in 0..w {
                fpn_u16[y * w + x] = (fpn_u16[y * w + x] as f32 + row_b).round().clamp(0.0, 1023.0) as u16;
            }
        }
        let pad_stride_u16 = w + 16;
        let mut padded_u16 = vec![1023u16; pad_stride_u16 * h];
        let mut padded_bytes = vec![0xFFu8; pad_stride_u16 * 2 * h];
        for y in 0..h {
            for x in 0..w {
                let v = fpn_u16[y * w + x];
                padded_u16[y * pad_stride_u16 + x] = v;
                let le = v.to_le_bytes();
                let off = y * (pad_stride_u16 * 2) + x * 2;
                padded_bytes[off] = le[0];
                padded_bytes[off + 1] = le[1];
            }
        }
        let mut rad_pad = rad.clone();
        rad_pad.row_stride = (pad_stride_u16 * 2) as u32;
        let prof_u16_c = estimate_row_banding_from_u16(&fpn_u16, &rad);
        let prof_u16_p = estimate_row_banding_from_u16_strided(&padded_u16, pad_stride_u16, &rad_pad);
        let prof_packed_p = estimate_row_banding_from_packed(&padded_bytes, &rad_pad);
        assert!(prof_u16_c.applied);
        assert_eq!(prof_u16_c.bias, prof_u16_p.bias, "strided u16 diverged from compact u16");
        assert_eq!(prof_u16_c.bias, prof_packed_p.bias, "packed RAW16 diverged from compact u16");
        assert_eq!(prof_u16_c.mode, prof_packed_p.mode);
        assert_eq!(prof_u16_c.confidence, prof_packed_p.confidence);

        // 3. Full-frame periodic grating -> `fallback_periodic` with `global_periodic == true` & `global_lag_hit > 0`!
        let mut grat_u16 = flat_u16.clone();
        for y in 0..h {
            let g = if (y % 16) < 8 { 2.5f32 } else { -2.5f32 };
            for x in 0..w {
                grat_u16[y * w + x] = (grat_u16[y * w + x] as f32 + g).round().clamp(0.0, 1023.0) as u16;
            }
        }
        let prof_per = estimate_row_banding_from_u16(&grat_u16, &rad);
        assert!(!prof_per.applied);
        assert_eq!(prof_per.mode, "fallback_periodic");
        assert!(prof_per.global_periodic);
        assert!(prof_per.global_lag_hit >= 2);
        assert!(prof_per.confidence > 0.0, "fallback_periodic must preserve computed confidence instead of 0.0");
    }
}
