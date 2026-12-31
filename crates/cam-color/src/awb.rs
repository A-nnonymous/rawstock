//! Sensor-Native Planckian + Grayness-Index + Spatially-Varying Mixed-Illuminant RAW AWB.
//!
//! Zero external ML weights, `#![forbid(unsafe_code)]`, `< 0.15 ms` on Oryon V3:
//! 1. **CCMNet-style Sensor Planckian Projection**: projects 27 Planckian / CIE D-illuminant
//!    temperatures (2200K..12000K) through this camera's interpolated `ColorMatrix1/2` into
//!    sensor log-chromaticity `(u = ln(R/G), v = ln(B/G))`.
//! 2. **Grayness-Index (GI) + Locus Voting**: samples a 64x48 LSC-corrected quad grid directly
//!    from packed MIPI RAW10/12/16 (or linear HDR Bayer), suppressing saturated foliage/sky/neon
//!    pixels that fall far off the Planckian locus.
//! 3. **MixedLocal Zero-Cost Fusion**: builds a smoothed 12x16 spatial `(du, dv)` deviation field
//!    and folds `exp(-du)` / `exp(-dv)` directly into `rad.lsc_gains_4phase` so Pass 1 executes
//!    multi-illuminant WB at **0.00 ms extra GPU time and 0 extra bindings** while DNG stays raw.

use crate::ccm::{illuminant_kelvin, mat3_inv, mat3_mul, mat3_vec, planckian_xyz_for_cct};
use cam_core::{AwbMode, FrameRadiometry, RawFormat};

const GRID_W: usize = 64;
const GRID_H: usize = 48;
const LOCAL_COLS: usize = 16;
const LOCAL_ROWS: usize = 12;
const LOCUS_SAMPLES: usize = 27;
const LOCUS_SIGMA: f64 = 0.11;
const MAX_LOCAL_LOG_DEV: f64 = 0.24; // ~0.78x..1.27x linear (±450 mireds max, zero blotches!)

#[derive(Debug, Clone, Copy)]
pub struct AwbResult {
    pub as_shot_neutral: [f64; 3],
    pub estimated_cct_k: u32,
    pub local_wb_applied: bool,
}

#[derive(Clone, Copy)]
struct LocusPoint {
    cct: f64,
    u: f64, // ln(R/G) of sensor neutral under this illuminant
    v: f64, // ln(B/G) of sensor neutral under this illuminant
}

#[derive(Clone, Copy, Default)]
struct QuadSample {
    r: f64,
    g: f64,
    b: f64,
    valid: bool,
}

fn mat3_lerp(a: [[f64; 3]; 3], b: [[f64; 3]; 3], frac: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] + frac * (b[r][c] - a[r][c]);
        }
    }
    out
}

fn sanitize_cc(m: Option<[[f64; 3]; 3]>) -> [[f64; 3]; 3] {
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let Some(c) = m else { return id };
    if c.iter().flatten().all(|v| v.is_finite()) && mat3_inv(c).is_some() {
        c
    } else {
        id
    }
}

fn build_sensor_planckian_locus(rad: &FrameRadiometry) -> [LocusPoint; LOCUS_SAMPLES] {
    let t1 = illuminant_kelvin(rad.illuminant_1);
    let t2 = illuminant_kelvin(rad.illuminant_2);
    let cc1 = sanitize_cc(rad.calibration_transform_1);
    let cc2 = sanitize_cc(rad.calibration_transform_2.or(rad.calibration_transform_1));
    let (cc_lo, cm_lo, t_lo, cc_hi, cm_hi, t_hi) = if t1 <= t2 {
        (cc1, rad.color_matrix_1, t1, cc2, rad.color_matrix_2, t2)
    } else {
        (cc2, rad.color_matrix_2, t2, cc1, rad.color_matrix_1, t1)
    };
    let ab = [
        rad.analog_balance[0].max(1e-6),
        rad.analog_balance[1].max(1e-6),
        rad.analog_balance[2].max(1e-6),
    ];
    let mut pts = [LocusPoint { cct: 5500.0, u: -0.5, v: -0.5 }; LOCUS_SAMPLES];
    let lo_mired = 1.0 / 12000.0_f64;
    let hi_mired = 1.0 / 1800.0_f64;
    for (i, slot) in pts.iter_mut().enumerate() {
        let f = i as f64 / (LOCUS_SAMPLES - 1) as f64;
        let mired = hi_mired + f * (lo_mired - hi_mired);
        let cct = 1.0 / mired;
        let denom = (1.0 / t_hi - 1.0 / t_lo).min(-1e-9);
        let frac = ((1.0 / cct - 1.0 / t_lo) / denom).clamp(0.0, 1.0);
        // DNG Spec §6: interpolate CC and CM separately in mired space before multiplying lerp(CC)*lerp(CM).
        let cm = mat3_mul(mat3_lerp(cc_lo, cc_hi, frac), mat3_lerp(cm_lo, cm_hi, frac));
        // Smoothstepped Kang (<=4500K) -> CIE D-series (>=5500K): zero 4000K jump AND exact D65 daylight!
        let xyz = planckian_xyz_for_cct(cct);
        let raw_cam = mat3_vec(cm, xyz);
        let r = (raw_cam[0] * ab[0]).max(1e-6);
        let g = (raw_cam[1] * ab[1]).max(1e-6);
        let b = (raw_cam[2] * ab[2]).max(1e-6);
        *slot = LocusPoint {
            cct,
            u: (r / g).ln(),
            v: (b / g).ln(),
        };
    }
    pts
}

fn nearest_on_locus(u: f64, v: f64, locus: &[LocusPoint; LOCUS_SAMPLES]) -> (f64, f64, f64, f64) {
    let mut best_d2 = f64::INFINITY;
    let mut best_cct = 5500.0;
    let mut best_u = u;
    let mut best_v = v;
    for seg in locus.windows(2) {
        let ax = seg[0].u;
        let ay = seg[0].v;
        let bx = seg[1].u;
        let by = seg[1].v;
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let t = if len2 > 1e-12 {
            (((u - ax) * abx + (v - ay) * aby) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + t * abx;
        let py = ay + t * aby;
        let d2 = (u - px) * (u - px) + (v - py) * (v - py);
        if d2 < best_d2 {
            best_d2 = d2;
            best_u = px;
            best_v = py;
            // Interpolate linearly in mired space for physical accuracy
            let m0 = 1.0 / seg[0].cct;
            let m1 = 1.0 / seg[1].cct;
            best_cct = 1.0 / (m0 + t * (m1 - m0));
        }
    }
    (best_d2.sqrt(), best_u, best_v, best_cct)
}

#[inline]
fn unpack_one_raw(packed: &[u8], x: usize, y: usize, width: usize, row_stride: usize, format: RawFormat) -> f32 {
    format.unpack_sample(packed, x, y, width, row_stride)
}

fn estimate_cct_from_neutral(asn: [f64; 3], locus: &[LocusPoint; LOCUS_SAMPLES]) -> u32 {
    let u = (asn[0].max(1e-6) / asn[1].max(1e-6)).ln();
    let v = (asn[2].max(1e-6) / asn[1].max(1e-6)).ln();
    let (_, _, _, cct) = nearest_on_locus(u, v, locus);
    cct.round().clamp(1800.0, 15000.0) as u32
}

fn solve_from_quads(
    quads: &[QuadSample],
    rad: &mut FrameRadiometry,
    mode: AwbMode,
    roi_norm: (f64, f64, f64, f64),
) -> AwbResult {
    let (roi_u0, roi_v0, roi_u_span, roi_v_span) = (
        roi_norm.0.clamp(0.0, 1.0),
        roi_norm.1.clamp(0.0, 1.0),
        roi_norm.2.max(1e-4),
        roi_norm.3.max(1e-4),
    );
    let locus = build_sensor_planckian_locus(rad);
    let hal_asn = [
        rad.as_shot_neutral[0].max(1e-4),
        rad.as_shot_neutral[1].max(1e-4),
        rad.as_shot_neutral[2].max(1e-4),
    ];
    let hal_cct = estimate_cct_from_neutral(hal_asn, &locus);

    if mode == AwbMode::HalRaw {
        return AwbResult {
            as_shot_neutral: hal_asn,
            estimated_cct_k: hal_cct,
            local_wb_applied: false,
        };
    }

    let u_hal = (hal_asn[0] / hal_asn[1]).ln();
    let v_hal = (hal_asn[2] / hal_asn[1]).ln();

    // Grayness-Index (local log-chroma smoothness across neighbor quads) + Planckian locus vote.
    let inv_2s2 = 1.0 / (2.0 * LOCUS_SIGMA * LOCUS_SIGMA);
    let mut sum_w = 0.0f64;
    let mut sum_u = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut valid_votes = 0u32;

    let mut local_sum_du = vec![0.0f64; LOCAL_COLS * LOCAL_ROWS];
    let mut local_sum_dv = vec![0.0f64; LOCAL_COLS * LOCAL_ROWS];
    let mut local_sum_w = vec![0.0f64; LOCAL_COLS * LOCAL_ROWS];

    let mut u_grid = vec![0.0f64; GRID_W * GRID_H];
    let mut v_grid = vec![0.0f64; GRID_W * GRID_H];
    let mut w_grid = vec![0.0f64; GRID_W * GRID_H];

    // Normalize bright-neutral weighting to the scene p70 green luminance (not hardcoded 0.18)
    // so night scenes aren't pinned at 0.15 while a tiny warm streetlight dominates 33x.
    let mut g_vals: Vec<f64> = quads.iter().filter(|q| q.valid).map(|q| q.g).collect();
    let scene_g_ref = if g_vals.len() >= 16 {
        g_vals.sort_by(|a, b| a.total_cmp(b));
        g_vals[(g_vals.len() * 7) / 10].clamp(0.03, 0.70)
    } else {
        0.18
    };

    for gy in 0..GRID_H {
        for gx in 0..GRID_W {
            let idx = gy * GRID_W + gx;
            let q = quads[idx];
            if !q.valid {
                continue;
            }
            let u = (q.r / q.g).ln();
            let v = (q.b / q.g).ln();
            u_grid[idx] = u;
            v_grid[idx] = v;

            // Measure local log-chroma gradient magnitude (smooth surfaces yield reliable illuminant samples).
            let mut grad_sum = 0.0f64;
            let mut grad_cnt = 0.0f64;
            if gx + 1 < GRID_W && quads[idx + 1].valid {
                let nq = quads[idx + 1];
                let nu = (nq.r / nq.g).ln();
                let nv = (nq.b / nq.g).ln();
                grad_sum += ((nu - u).powi(2) + (nv - v).powi(2)).sqrt();
                grad_cnt += 1.0;
            }
            if gy + 1 < GRID_H && quads[idx + GRID_W].valid {
                let nq = quads[idx + GRID_W];
                let nu = (nq.r / nq.g).ln();
                let nv = (nq.b / nq.g).ln();
                grad_sum += ((nu - u).powi(2) + (nv - v).powi(2)).sqrt();
                grad_cnt += 1.0;
            }
            let mean_grad = if grad_cnt > 0.0 { grad_sum / grad_cnt } else { 0.08 };
            let gi_score = (1.0 / (1.0 + mean_grad * 12.0)).clamp(0.05, 1.0);

            let (d_locus, _, _, _) = nearest_on_locus(u, v, &locus);
            let locus_w = (-(d_locus * d_locus) * inv_2s2).exp();
            // Balanced bright-neutral weighting normalized to scene p70 luminance (prevents cool screens/LEDs
            // from dominating warm neutral walls 20x while still rejecting dark wood floors).
            let luma_w = (q.g / scene_g_ref).powf(0.80).clamp(0.30, 2.5);
            // Soft HAL-prior Gaussian gate (floor 0.12): suppresses warm wood far from scene illuminant
            // while still allowing clean recovery if HAL prior is strongly biased with no matching neutrals.
            let d_hal2 = (u - u_hal).powi(2) + (v - v_hal).powi(2);
            let hal_prior_w = 0.12 + 0.88 * (-d_hal2 / (2.0 * 0.26 * 0.26)).exp();
            // Down-weight samples inside Spectra ISP hardware face ROIs so warm portrait skin never cools AWB!
            let nx = roi_u0 + roi_u_span * (gx as f64 / (GRID_W - 1).max(1) as f64);
            let ny = roi_v0 + roi_v_span * (gy as f64 / (GRID_H - 1).max(1) as f64);
            let in_face = rad.face_rois.iter().any(|r| {
                nx >= r[0] as f64 && nx <= r[2] as f64 && ny >= r[1] as f64 && ny <= r[3] as f64
            });
            let face_w = if in_face { 0.15 } else { 1.0 };
            let wt = gi_score * locus_w * luma_w * hal_prior_w * face_w;
            if d_locus < 0.18 {
                w_grid[idx] = wt;
                sum_w += wt;
                sum_u += wt * u;
                sum_v += wt * v;
                valid_votes += 1;
            }
        }
    }

    let (u_meas, v_meas, u_solved, v_solved, cct_solved) = if valid_votes >= 24 && sum_w > 1e-4 {
        let u_raw = sum_u / sum_w;
        let v_raw = sum_v / sum_w;
        // Project onto continuous sensor Planckian locus (<= ±0.06 duv: SM8850 LED is ~0.048 on Kang locus,
        // while strong fluorescent spikes stay suppressed!).
        let (d_perp, pu, pv, _) = nearest_on_locus(u_raw, v_raw, &locus);
        let (u_proj, v_proj) = if d_perp > 0.06 {
            let s = 0.06 / d_perp;
            (pu + (u_raw - pu) * s, pv + (v_raw - pv) * s)
        } else {
            (u_raw, v_raw)
        };
        let (_, _, _, proj_cct) = nearest_on_locus(u_proj, v_proj, &locus);
        // Perceptually uniform mired-space HAL disagreement (30 mired deadband, uniform from 2000K..12000K!).
        let proj_mired = 1_000_000.0 / proj_cct.max(1800.0);
        let hal_mired = 1_000_000.0 / (hal_cct.max(1800) as f64);
        let hal_disagree_mired = ((proj_mired - hal_mired).abs() - 30.0).max(0.0);
        // Continuous vote-confidence ramp eliminates discrete jumps at 64/160 votes and
        // lets >=160 clean neutrals overcome a poisoned HAL prior smoothly.
        let vote_t = ((valid_votes as f64 - 48.0) / 112.0).clamp(0.0, 1.0);
        let relax = match mode {
            AwbMode::NeutralAccurate => {
                let r_tgt = 1.0 / (1.0 + hal_disagree_mired / 55.0);
                1.0 + vote_t * (r_tgt - 1.0)
            }
            AwbMode::AutoSmart | AwbMode::MixedLocal => {
                let base_relax = 1.0 / (1.0 + hal_disagree_mired / 65.0);
                let r_tgt = base_relax.max(0.45 * (1.0 - vote_t));
                1.0 + vote_t * (r_tgt - 1.0)
            }
            AwbMode::HalRaw => 1.0,
        };
        let hal_weight = match mode {
            AwbMode::NeutralAccurate => 0.20 * relax,
            AwbMode::AutoSmart | AwbMode::MixedLocal => 0.55 * relax,
            AwbMode::HalRaw => 1.0,
        };
        let u_m = u_proj * (1.0 - hal_weight) + u_hal * hal_weight;
        let v_m = v_proj * (1.0 - hal_weight) + v_hal * hal_weight;
        let mut uf = u_m;
        let mut vf = v_m;
        let (_, puf, pvf, measured_cct) = nearest_on_locus(uf, vf, &locus);

        // Smooth C1 warm-ambience preservation for AutoSmart/MixedLocal across 1800..4800K:
        // zero shift >= 4800K, gentle -26 mired shift peaking near 3600K (~+3.5% R / -3.5% B @ 4000K),
        // smoothly rising to ~-40 mired toward tungsten/candlelight (no deadband or <1942K cliff!).
        if matches!(mode, AwbMode::AutoSmart | AwbMode::MixedLocal) && measured_cct < 4800.0 {
            let cur_mired = 1.0 / measured_cct.max(1800.0);
            let led_t = ((4800.0 - measured_cct) / 1200.0).clamp(0.0, 1.0);
            let led_smooth = led_t * led_t * (3.0 - 2.0 * led_t);
            let low_t = ((3600.0 - measured_cct) / 1200.0).clamp(0.0, 1.0);
            let low_smooth = low_t * low_t * (3.0 - 2.0 * low_t);
            let shift_mired = 26e-6 * led_smooth + 16e-6 * low_smooth;
            let tgt_cct = (1.0 / (cur_mired - shift_mired).max(1.0 / 12000.0)).clamp(1800.0, 12000.0);
            let cm_approx = locus
                .windows(2)
                .find(|w| (w[0].cct >= tgt_cct && w[1].cct <= tgt_cct) || (w[0].cct <= tgt_cct && w[1].cct >= tgt_cct))
                .map(|w| {
                    let span = (1.0 / w[1].cct - 1.0 / w[0].cct).abs().max(1e-9);
                    let t = ((1.0 / tgt_cct - 1.0 / w[0].cct).abs() / span).clamp(0.0, 1.0);
                    (
                        w[0].u + (w[1].u - w[0].u) * t,
                        w[0].v + (w[1].v - w[0].v) * t,
                    )
                });
            if let Some((uw, vw)) = cm_approx {
                let du_perp = uf - puf;
                let dv_perp = vf - pvf;
                uf = uw + du_perp;
                vf = vw + dv_perp;
            }
        }
        (u_m, v_m, uf, vf, measured_cct.round().clamp(1800.0, 15000.0) as u32)
    } else {
        (u_hal, v_hal, u_hal, v_hal, hal_cct)
    };

    let final_asn = [u_solved.exp().clamp(0.15, 2.5), 1.0, v_solved.exp().clamp(0.15, 2.5)];
    rad.as_shot_neutral = final_asn;
    let m_hal = 1_000_000.0 / (hal_cct.max(1800) as f64);
    let m_sol = 1_000_000.0 / (cct_solved.max(1800) as f64);
    rad.awb_cct_delta_mired = (m_sol - m_hal).abs() as f32;

    let mut local_wb_applied = false;
    if mode == AwbMode::MixedLocal && valid_votes >= 32 {
        // Populate 12x16 spatial deviation field `(du_local, dv_local)` relative to global WB,
        // guarding low-luma warm wood/wall surfaces and face regions from over-neutralization.
        for gy in 0..GRID_H {
            let cy = (gy * LOCAL_ROWS) / GRID_H;
            let ny = roi_v0 + roi_v_span * ((gy as f64 + 0.5) / GRID_H as f64);
            for gx in 0..GRID_W {
                let idx = gy * GRID_W + gx;
                let wt = w_grid[idx];
                if wt <= 1e-4 {
                    continue;
                }
                let q = quads[idx];
                if !q.valid || q.g < 0.08 {
                    continue;
                }
                let nx = roi_u0 + roi_u_span * ((gx as f64 + 0.5) / GRID_W as f64);
                let near_face = rad.face_rois.iter().any(|r| {
                    nx >= (r[0] as f64 - 0.04) && nx <= (r[2] as f64 + 0.04)
                        && ny >= (r[1] as f64 - 0.04) && ny <= (r[3] as f64 + 0.04)
                });
                if near_face {
                    continue;
                }
                let luma_conf = ((q.g - 0.08) / 0.16).clamp(0.25, 1.0);
                let eff_wt = wt * luma_conf;
                let cx = (gx * LOCAL_COLS) / GRID_W;
                let ci = cy * LOCAL_COLS + cx;
                // Measure spatial deviations relative to unshifted measured illuminant so MixedLocal
                // does not cancel out its own warm-ambience shift on neutral walls!
                let du = (u_grid[idx] - u_meas).clamp(-0.35, 0.35);
                let dv = (v_grid[idx] - v_meas).clamp(-0.35, 0.35);
                local_sum_du[ci] += eff_wt * du;
                local_sum_dv[ci] += eff_wt * dv;
                local_sum_w[ci] += eff_wt;
            }
        }

        // Smooth confidence-weighted spatial diffusion (4 iterations, shrinks low-conf cells to 0).
        let n_cells = LOCAL_COLS * LOCAL_ROWS;
        let mut du_map = vec![0.0f64; n_cells];
        let mut dv_map = vec![0.0f64; n_cells];
        let mut conf = vec![0.0f64; n_cells];
        for i in 0..n_cells {
            if local_sum_w[i] > 0.0 {
                // Shrink cells with few gray samples smoothly toward global WB (0 deviation).
                let c = (local_sum_w[i] / (local_sum_w[i] + 4.5)).clamp(0.0, 1.0);
                du_map[i] = (local_sum_du[i] / local_sum_w[i]) * c;
                dv_map[i] = (local_sum_dv[i] / local_sum_w[i]) * c;
                conf[i] = c;
            }
        }
        let mut next_u = vec![0.0f64; n_cells];
        let mut next_v = vec![0.0f64; n_cells];
        for _ in 0..4 {
            for r in 0..LOCAL_ROWS {
                for c in 0..LOCAL_COLS {
                    let mut su = 0.0;
                    let mut sv = 0.0;
                    let mut sw = 0.0;
                    for dy in -1i32..=1 {
                        let nr = (r as i32 + dy).clamp(0, LOCAL_ROWS as i32 - 1) as usize;
                        for dx in -1i32..=1 {
                            let nc = (c as i32 + dx).clamp(0, LOCAL_COLS as i32 - 1) as usize;
                            let ni = nr * LOCAL_COLS + nc;
                            let k = if dx == 0 && dy == 0 { 4.0 } else if dx == 0 || dy == 0 { 2.0 } else { 1.0 };
                            let wt = k * (0.25 + conf[ni]);
                            su += wt * du_map[ni];
                            sv += wt * dv_map[ni];
                            sw += wt;
                        }
                    }
                    let i = r * LOCAL_COLS + c;
                    next_u[i] = (su / sw.max(1e-6)).clamp(-MAX_LOCAL_LOG_DEV, MAX_LOCAL_LOG_DEV);
                    next_v[i] = (sv / sw.max(1e-6)).clamp(-MAX_LOCAL_LOG_DEV, MAX_LOCAL_LOG_DEV);
                }
            }
            std::mem::swap(&mut du_map, &mut next_u);
            std::mem::swap(&mut dv_map, &mut next_v);
        }

        // Only mutate LSC grid if meaningful spatial illuminant spread exists (> 0.02 log units).
        let max_dev = du_map
            .iter()
            .zip(dv_map.iter())
            .map(|(a, b)| a.abs().max(b.abs()))
            .fold(0.0f64, f64::max);
        if max_dev > 0.02 {
            let out_rows = (rad.lsc_grid_dims[0] as usize).max(LOCAL_ROWS);
            let out_cols = (rad.lsc_grid_dims[1] as usize).max(LOCAL_COLS);
            let mut new_lsc = vec![1.0f32; 4 * out_rows * out_cols];
            let cfa_bytes = rad.cfa_pattern.dng_bytes();
            let inv_r = 1.0 / out_rows.saturating_sub(1).max(1) as f32;
            let inv_c = 1.0 / out_cols.saturating_sub(1).max(1) as f32;

            let inv_roi_u = (1.0 / roi_u_span) as f32;
            let inv_roi_v = (1.0 / roi_v_span) as f32;
            let roi_u0_f = roi_u0 as f32;
            let roi_v0_f = roi_v0 as f32;

            for phase in 0..4usize {
                let col_ch = cfa_bytes[phase];
                for r in 0..out_rows {
                    let v = r as f32 * inv_r;
                    let v_roi = ((v - roi_v0_f) * inv_roi_v).clamp(0.0, 1.0);
                    let ly = (v_roi * (LOCAL_ROWS - 1) as f32).clamp(0.0, (LOCAL_ROWS - 1) as f32);
                    let y0 = ly.floor() as usize;
                    let y1 = (y0 + 1).min(LOCAL_ROWS - 1);
                    let fy = (ly - y0 as f32) as f64;
                    for c in 0..out_cols {
                        let u = c as f32 * inv_c;
                        let base_g = rad.sample_lsc(phase, u, v);
                        let wb_mul = if col_ch == 0 || col_ch == 2 {
                            let u_roi = ((u - roi_u0_f) * inv_roi_u).clamp(0.0, 1.0);
                            let lx = (u_roi * (LOCAL_COLS - 1) as f32).clamp(0.0, (LOCAL_COLS - 1) as f32);
                            let x0 = lx.floor() as usize;
                            let x1 = (x0 + 1).min(LOCAL_COLS - 1);
                            let fx = (lx - x0 as f32) as f64;
                            let m = if col_ch == 0 { &du_map } else { &dv_map };
                            let d00 = m[y0 * LOCAL_COLS + x0];
                            let d10 = m[y0 * LOCAL_COLS + x1];
                            let d01 = m[y1 * LOCAL_COLS + x0];
                            let d11 = m[y1 * LOCAL_COLS + x1];
                            let dev = (d00 * (1.0 - fx) + d10 * fx) * (1.0 - fy)
                                + (d01 * (1.0 - fx) + d11 * fx) * fy;
                            (-dev).exp() as f32
                        } else {
                            1.0f32
                        };
                        new_lsc[phase * out_rows * out_cols + r * out_cols + c] =
                            (base_g * wb_mul).clamp(0.1, 64.0);
                    }
                }
            }
            rad.lsc_grid_dims = [out_rows as u16, out_cols as u16];
            rad.lsc_gains_4phase = new_lsc;
            local_wb_applied = true;
        }
    }

    AwbResult {
        as_shot_neutral: final_asn,
        estimated_cct_k: cct_solved,
        local_wb_applied,
    }
}

#[inline]
fn awb_quad_bounds(w: usize, h: usize, digital_zoom: f32) -> (usize, usize, usize, usize) {
    let q_cols = w / 2;
    let q_rows = h / 2;
    let z = if digital_zoom.is_finite() {
        digital_zoom.clamp(1.0, 8.0)
    } else {
        1.0
    };
    if z <= 1.01 || q_cols < 8 || q_rows < 8 {
        return (0, 0, q_cols.saturating_sub(1), q_rows.saturating_sub(1));
    }
    let cw = ((q_cols as f32 / z).round() as usize).clamp(4, q_cols);
    let ch = ((q_rows as f32 / z).round() as usize).clamp(4, q_rows);
    let x0 = (q_cols - cw) / 2;
    let y0 = (q_rows - ch) / 2;
    (x0, y0, cw.saturating_sub(1), ch.saturating_sub(1))
}

/// Fast zero-unpack sensor-native AWB operating on packed MIPI RAW10/12/16 bytes.
/// Mutates `rad.as_shot_neutral` (and `rad.lsc_gains_4phase` in `MixedLocal` mode) — keep an
/// unmodified clone of `rad` when writing DNG!
pub fn solve_awb_from_packed(
    raw_packed: &[u8],
    rad: &mut FrameRadiometry,
    mode: AwbMode,
) -> AwbResult {
    solve_awb_from_packed_zoom(raw_packed, rad, mode, 1.0)
}

/// Zoom-ROI-aware packed RAW AWB solver: restricts the 64x48 Bayer quad grid to the visible
/// `digital_zoom` center crop while keeping full-frame LSC coordinates exact.
pub fn solve_awb_from_packed_zoom(
    raw_packed: &[u8],
    rad: &mut FrameRadiometry,
    mode: AwbMode,
    digital_zoom: f32,
) -> AwbResult {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let stride = rad.row_stride as usize;
    if w < 4 || h < 4 || stride == 0 || mode == AwbMode::HalRaw {
        return solve_from_quads(&[], rad, AwbMode::HalRaw, (0.0, 0.0, 1.0, 1.0));
    }
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let mut quads = vec![QuadSample::default(); GRID_W * GRID_H];
    let (qx_start, qy_start, qx_span, qy_span) = awb_quad_bounds(w, h, digital_zoom);
    let roi_norm = (
        (qx_start * 2) as f64 * inv_w as f64,
        (qy_start * 2) as f64 * inv_h as f64,
        ((qx_span * 2).max(2) as f64 * inv_w as f64).clamp(1e-4, 1.0),
        ((qy_span * 2).max(2) as f64 * inv_h as f64).clamp(1e-4, 1.0),
    );

    for gy in 0..GRID_H {
        let qy0 = (qy_start + (gy * qy_span) / (GRID_H - 1).max(1)) * 2;
        for gx in 0..GRID_W {
            let qx0 = (qx_start + (gx * qx_span) / (GRID_W - 1).max(1)) * 2;
            // Average a 2x2 patch of Bayer quads (4x4 pixels) per cell to eliminate high-ISO Jensen bias!
            let mut r_sum = 0.0f64;
            let mut g_sum = 0.0f64;
            let mut b_sum = 0.0f64;
            let mut n_q = 0u32;
            let py_end = if qy0 + 3 < h { 2 } else { 1 };
            let px_end = if qx0 + 3 < w { 2 } else { 1 };
            for pdy in 0..py_end {
                for pdx in 0..px_end {
                    let qx = qx0 + pdx * 2;
                    let qy = qy0 + pdy * 2;
                    let mut r = 0.0f64;
                    let mut g = 0.0f64;
                    let mut b = 0.0f64;
                    let mut ok = true;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = qx + dx;
                            let sy = qy + dy;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32);
                            let dn = unpack_one_raw(raw_packed, sx, sy, w, stride, rad.raw_format);
                            let bl = rad.black_level_cfa[ph];
                            let wl = rad.white_level_cfa[ph];
                            let raw_n = ((dn - bl) / (wl - bl).max(1.0)) as f64;
                            // Reject only saturated highlights per pixel; gate dark floor AFTER
                            // 2x2 quad averaging to prevent high-ISO tungsten truncation bias!
                            if raw_n > 0.94 {
                                ok = false;
                            }
                            let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, sy as f32 * inv_h) as f64;
                            let val = raw_n * lsc;
                            match col {
                                0 => r = val,
                                1 => g += 0.5 * val,
                                _ => b = val,
                            }
                        }
                    }
                    if ok {
                        r_sum += r;
                        g_sum += g;
                        b_sum += b;
                        n_q += 1;
                    }
                }
            }
            if n_q > 0 {
                let inv_n = 1.0 / n_q as f64;
                let ra = r_sum * inv_n;
                let ga = g_sum * inv_n;
                let ba = b_sum * inv_n;
                if ga >= 0.015 && ra > 0.003 && ba > 0.003 {
                    quads[gy * GRID_W + gx] = QuadSample {
                        r: ra,
                        g: ga,
                        b: ba,
                        valid: true,
                    };
                }
            }
        }
    }
    solve_from_quads(&quads, rad, mode, roi_norm)
}

/// Fast sensor-native AWB operating on pre-merged linear Bayer `f32` (for HDR+ bursts!).
pub fn solve_awb_from_linear_bayer(
    linear_bayer: &[f32],
    rad: &mut FrameRadiometry,
    mode: AwbMode,
) -> AwbResult {
    solve_awb_from_linear_bayer_with_sat(linear_bayer, None, rad, mode)
}

/// Linear-Bayer AWB solver that optionally accepts a per-pixel `merged_sat` (`0..=255`) mask so
/// HDR+ / ULTRA bursts with short-frame highlight recovery retain valid unclipped whites `> 0.94`!
pub fn solve_awb_from_linear_bayer_with_sat(
    linear_bayer: &[f32],
    merged_sat: Option<&[u8]>,
    rad: &mut FrameRadiometry,
    mode: AwbMode,
) -> AwbResult {
    solve_awb_from_linear_bayer_with_sat_zoom(linear_bayer, merged_sat, rad, mode, 1.0)
}

/// Zoom-ROI-aware linear-Bayer AWB solver matching `zoom_crop_bounds` for 2x-8x digital zoom.
pub fn solve_awb_from_linear_bayer_with_sat_zoom(
    linear_bayer: &[f32],
    merged_sat: Option<&[u8]>,
    rad: &mut FrameRadiometry,
    mode: AwbMode,
    digital_zoom: f32,
) -> AwbResult {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if w < 4 || h < 4 || linear_bayer.len() < w * h || mode == AwbMode::HalRaw {
        return solve_from_quads(&[], rad, AwbMode::HalRaw, (0.0, 0.0, 1.0, 1.0));
    }
    let sat_ok = merged_sat.filter(|s| s.len() >= w * h);
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let mut quads = vec![QuadSample::default(); GRID_W * GRID_H];
    let (qx_start, qy_start, qx_span, qy_span) = awb_quad_bounds(w, h, digital_zoom);
    let roi_norm = (
        (qx_start * 2) as f64 * inv_w as f64,
        (qy_start * 2) as f64 * inv_h as f64,
        ((qx_span * 2).max(2) as f64 * inv_w as f64).clamp(1e-4, 1.0),
        ((qy_span * 2).max(2) as f64 * inv_h as f64).clamp(1e-4, 1.0),
    );

    for gy in 0..GRID_H {
        let qy0 = (qy_start + (gy * qy_span) / (GRID_H - 1).max(1)) * 2;
        for gx in 0..GRID_W {
            let qx0 = (qx_start + (gx * qx_span) / (GRID_W - 1).max(1)) * 2;
            let mut r_sum = 0.0f64;
            let mut g_sum = 0.0f64;
            let mut b_sum = 0.0f64;
            let mut n_q = 0u32;
            let py_end = if qy0 + 3 < h { 2 } else { 1 };
            let px_end = if qx0 + 3 < w { 2 } else { 1 };
            for pdy in 0..py_end {
                for pdx in 0..px_end {
                    let qx = qx0 + pdx * 2;
                    let qy = qy0 + pdy * 2;
                    let mut r = 0.0f64;
                    let mut g = 0.0f64;
                    let mut b = 0.0f64;
                    let mut ok = true;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = qx + dx;
                            let sy = qy + dy;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32);
                            let idx = sy * w + sx;
                            let raw_n = linear_bayer[idx] as f64;
                            if let Some(sat) = sat_ok {
                                if sat[idx] > 12 {
                                    ok = false;
                                }
                            } else if raw_n > 0.94 {
                                ok = false;
                            }
                            let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, sy as f32 * inv_h) as f64;
                            let val = raw_n * lsc;
                            match col {
                                0 => r = val,
                                1 => g += 0.5 * val,
                                _ => b = val,
                            }
                        }
                    }
                    if ok {
                        r_sum += r;
                        g_sum += g;
                        b_sum += b;
                        n_q += 1;
                    }
                }
            }
            if n_q > 0 {
                let inv_n = 1.0 / n_q as f64;
                let ra = r_sum * inv_n;
                let ga = g_sum * inv_n;
                let ba = b_sum * inv_n;
                if ga >= 0.015 && ra > 0.003 && ba > 0.003 {
                    quads[gy * GRID_W + gx] = QuadSample {
                        r: ra,
                        g: ga,
                        b: ba,
                        valid: true,
                    };
                }
            }
        }
    }
    solve_from_quads(&quads, rad, mode, roi_norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::{CfaPattern, RawFormat};
    use cam_fixtures::default_radiometry;

    fn neutral_for_cct(rad: &FrameRadiometry, cct_k: f64) -> [f64; 3] {
        let t1 = illuminant_kelvin(rad.illuminant_1);
        let t2 = illuminant_kelvin(rad.illuminant_2);
        let (m_lo, t_lo, m_hi, t_hi) = if t1 <= t2 {
            (rad.color_matrix_1, t1, rad.color_matrix_2, t2)
        } else {
            (rad.color_matrix_2, t2, rad.color_matrix_1, t1)
        };
        let denom = (1.0 / t_hi - 1.0 / t_lo).min(-1e-9);
        let frac = ((1.0 / cct_k - 1.0 / t_lo) / denom).clamp(0.0, 1.0);
        let cm = mat3_lerp(m_lo, m_hi, frac);
        let raw = mat3_vec(cm, planckian_xyz_for_cct(cct_k));
        let g = raw[1].max(1e-6);
        [raw[0] / g, 1.0, raw[2] / g]
    }

    #[test]
    fn planckian_projection_matches_d65_and_tungsten_ccm() {
        let rad = default_radiometry(128, 96, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let locus = build_sensor_planckian_locus(&rad);
        let n_d65 = neutral_for_cct(&rad, 6504.0);
        let n_a = neutral_for_cct(&rad, 2856.0);
        let cct_d65 = estimate_cct_from_neutral(n_d65, &locus);
        let cct_a = estimate_cct_from_neutral(n_a, &locus);
        assert!((cct_d65 as i32 - 6504).abs() < 120, "D65 CCT off: {cct_d65}");
        assert!((cct_a as i32 - 2856).abs() < 120, "StdA CCT off: {cct_a}");
    }

    #[test]
    fn grayness_index_rejects_dominant_green_foliage_bias() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let true_n = neutral_for_cct(&rad, 2856.0);
        // Deliberately poison HAL prior toward neutral D50 daylight
        rad.as_shot_neutral = neutral_for_cct(&rad, 5000.0);

        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = rad.cfa_pattern.color_at(x, y);
                let is_gray = x >= 100; // ~22% gray wall, ~78% saturated green foliage!
                let refl = if is_gray {
                    [0.35, 0.35, 0.35]
                } else {
                    [0.10, 0.45, 0.08]
                };
                let val = refl[col as usize] * true_n[col as usize] as f32;
                bayer[(y * w + x) as usize] = val;
            }
        }
        let res = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::NeutralAccurate);
        assert!(
            (res.estimated_cct_k as i32 - 2856).abs() < 400,
            "foliage biased tungsten AWB: got {}K (expected ~2856K)",
            res.estimated_cct_k
        );
    }

    #[test]
    fn mixed_local_awb_separates_warm_left_and_cool_right_illuminants() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let warm_n = neutral_for_cct(&rad, 2856.0);
        let cool_n = neutral_for_cct(&rad, 6504.0);
        rad.as_shot_neutral = neutral_for_cct(&rad, 4500.0);

        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let n = if x < w / 2 { warm_n } else { cool_n };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (0.32 * n[col]) as f32;
            }
        }
        let res = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::MixedLocal);
        assert!(res.local_wb_applied, "MixedLocal should populate spatial WB into LSC grid");
        let rows = rad.lsc_grid_dims[0] as usize;
        let cols = rad.lsc_grid_dims[1] as usize;
        assert!(rows >= 12 && cols >= 16);
        let r_left = rad.sample_lsc(0, 0.1, 0.5);
        let b_left = rad.sample_lsc(3, 0.1, 0.5);
        let r_right = rad.sample_lsc(0, 0.9, 0.5);
        let b_right = rad.sample_lsc(3, 0.9, 0.5);
        // Left (warm) has excess red & weak blue -> requires LOWER R gain / HIGHER B gain than right (cool)!
        assert!(
            r_left / b_left < r_right / b_right - 0.15,
            "local WB failed to separate warm/cool halves: L(R/B)={:.3}, R(R/B)={:.3}",
            r_left / b_left,
            r_right / b_right
        );
    }

    #[test]
    fn face_roi_prevents_portrait_skin_overcooling() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let d55_n = neutral_for_cct(&rad, 5500.0);
        rad.as_shot_neutral = d55_n;
        // Simulate a close-up portrait: 65% warm skin ROI on the left, 35% neutral gray background on the right.
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let is_face = x < (w * 65) / 100;
                let refl = if is_face { [0.58, 0.42, 0.30] } else { [0.35, 0.35, 0.35] };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (refl[col] * d55_n[col] as f32).clamp(0.0, 1.0);
            }
        }
        let mut rad_no_face = rad.clone();
        let res_no_face = solve_awb_from_linear_bayer(&bayer, &mut rad_no_face, AwbMode::NeutralAccurate);

        rad.face_rois = vec![[0.0, 0.0, 0.65, 1.0]];
        let res_face = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::NeutralAccurate);
        let err_no_face = (res_no_face.estimated_cct_k as i32 - 5500).abs();
        let err_face = (res_face.estimated_cct_k as i32 - 5500).abs();
        assert!(
            err_face < err_no_face,
            "face ROI protection did not improve daylight accuracy: no_face={}K, with_face={}K",
            res_no_face.estimated_cct_k,
            res_face.estimated_cct_k
        );
    }

    #[test]
    fn warm_wood_furniture_does_not_hijack_daylight_neutral_awb() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        let d55_n = neutral_for_cct(&rad, 5500.0);
        rad.as_shot_neutral = d55_n;
        // 35% bright white wall (0.78), 35% dark wood floor (0.20, 0.10, 0.04), 30% orange cabinet (0.45, 0.12, 0.02)
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let refl = if x < (w * 35) / 100 {
                    [0.78, 0.78, 0.78]
                } else if x < (w * 70) / 100 {
                    [0.20, 0.10, 0.04]
                } else {
                    [0.45, 0.12, 0.02]
                };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (refl[col] * d55_n[col] as f32).clamp(0.0, 1.0);
            }
        }
        let res = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::NeutralAccurate);
        assert!(
            res.estimated_cct_k >= 5100 && res.estimated_cct_k <= 5850,
            "warm wood hijacked 5500K NeutralAccurate AWB: got {}K",
            res.estimated_cct_k
        );
    }

    #[test]
    fn autosmart_preserves_sm8850_4000k_led_tint_and_warmth_while_neutral_stays_strict() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        // Real SM8850 Lens 0 D65/A matrices from report_v37 probe.
        rad.illuminant_1 = 21;
        rad.illuminant_2 = 17;
        rad.color_matrix_1 = [
            [0.6953125, -0.15625, -0.1015625],
            [-0.5859375, 1.5, 0.046875],
            [-0.2265625, 0.4296875, 0.4375],
        ];
        rad.color_matrix_2 = [
            [1.0859375, -0.4296875, -0.1328125],
            [-0.6953125, 1.71875, 0.125],
            [-0.1171875, 0.25, 0.7734375],
        ];
        rad.calibration_transform_1 = Some([[0.9765625, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.984375]]);
        rad.calibration_transform_2 = rad.calibration_transform_1;
        // Real diag[7] LED white point (d_perp ~0.048 on continuous Kang locus vs old 0.093 w/ D-series jump).
        let led_asn = [0.4931640625, 1.0, 0.595703125];
        rad.as_shot_neutral = led_asn;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (0.35 * led_asn[col]) as f32;
            }
        }
        let mut r_auto = rad.clone();
        let res_auto = solve_awb_from_linear_bayer(&bayer, &mut r_auto, AwbMode::AutoSmart);
        let mut r_neut = rad.clone();
        let _res_neut = solve_awb_from_linear_bayer(&bayer, &mut r_neut, AwbMode::NeutralAccurate);
        let wb_r_auto = 1.0 / res_auto.as_shot_neutral[0];
        let wb_b_auto = 1.0 / res_auto.as_shot_neutral[2];
        let wb_r_neut = 1.0 / r_neut.as_shot_neutral[0];
        let wb_b_neut = 1.0 / r_neut.as_shot_neutral[2];
        let wb_b_hal = 1.0 / led_asn[2];
        // AutoSmart must be gently warmer than NeutralAccurate (higher R gain, lower B gain)
        // and must NOT blow up blue gain vs HAL under SM8850 off-locus LEDs!
        assert!(wb_r_auto > wb_r_neut && wb_b_auto < wb_b_neut, "AutoSmart should stay warmer than NeutralAccurate: auto=({wb_r_auto:.3},{wb_b_auto:.3}) vs neut=({wb_r_neut:.3},{wb_b_neut:.3})");
        assert!(wb_b_auto <= wb_b_hal * 1.02, "AutoSmart cooled LED scene vs HAL: wb_b_auto={wb_b_auto:.3} vs hal={wb_b_hal:.3}");
    }

    #[test]
    fn mixed_local_uniform_warm_room_does_not_cancel_warmth() {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let warm_n = neutral_for_cct(&rad, 3200.0);
        rad.as_shot_neutral = warm_n;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (0.32 * warm_n[col]) as f32;
            }
        }
        let res = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::MixedLocal);
        assert!(!res.local_wb_applied, "uniform 3200K room should not trigger self-cancelling MixedLocal grid!");
    }

    #[test]
    fn mixed_local_awb_zoom_aligns_spatial_wb_to_center_crop() {
        let (w, h) = (256u32, 192u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let warm_n = neutral_for_cct(&rad, 3000.0);
        let cool_n = neutral_for_cct(&rad, 7000.0);
        let mid_n = neutral_for_cct(&rad, 4800.0);
        rad.as_shot_neutral = mid_n;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        // Center 2x crop is x in [64..192); left half of crop ([64..128)) is warm 3000K,
        // right half of crop ([128..192)) is cool 7000K; outer borders are inverted so an
        // unmapped LSC grid would fail spatial alignment inside the center crop.
        for y in 0..h {
            for x in 0..w {
                let in_crop = x >= w / 4 && x < (w * 3) / 4 && y >= h / 4 && y < (h * 3) / 4;
                let n = if in_crop {
                    if x < w / 2 { warm_n } else { cool_n }
                } else if x < w / 2 {
                    cool_n
                } else {
                    warm_n
                };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (0.35 * n[col]) as f32;
            }
        }
        let res = solve_awb_from_linear_bayer_with_sat_zoom(&bayer, None, &mut rad, AwbMode::MixedLocal, 2.0);
        assert!(res.local_wb_applied, "MixedLocal at 2x zoom should detect split illuminant inside center crop");
        // Sample baked LSC R-channel (phase 0 in RGGB) at left-of-crop (u=0.30) vs right-of-crop (u=0.70):
        // Left-of-crop is warm (higher R/G -> lower R WB gain), right-of-crop is cool (lower R/G -> higher R WB gain).
        let lsc_r_left = rad.sample_lsc(0, 0.30, 0.50);
        let lsc_r_right = rad.sample_lsc(0, 0.70, 0.50);
        assert!(
            lsc_r_right > lsc_r_left * 1.06,
            "2x zoom MixedLocal LSC must align inside [0.25..0.75] crop: left={lsc_r_left:.4}, right={lsc_r_right:.4}"
        );
    }
}
