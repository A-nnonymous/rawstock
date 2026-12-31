use crate::burst_merge::{BurstFrame, TileShiftField};
use cam_core::{CfaPattern, FrameRadiometry, P3_LUM};
use rayon::prelude::*;

#[inline]
pub fn is_identity_tca(poly: [f64; 3]) -> bool {
    (poly[0] - 1.0).abs() < 1e-6 && poly[1].abs() < 1e-6 && poly[2].abs() < 1e-6
}

/// Resolved Brown-Conrady `LENS_DISTORTION` + `LENS_INTRINSIC_CALIBRATION` parameters in output
/// pixel coordinates, with zoom-to-fill `ldc_scale <= 1.0` and dense-grid nonlinear halo bounds.
#[derive(Debug, Clone, Copy)]
pub struct LdcParams {
    pub k: [f32; 5],
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub s: f32,
    pub ldc_scale: f32,
    pub max_shift_x: u32,
    pub max_shift_y: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BlindTcaResult {
    pub red_poly: [f64; 3],
    pub blue_poly: [f64; 3],
    pub red_corner_px: f32,
    pub blue_corner_px: f32,
}

#[inline]
fn eval_ldc_distorted(
    x: f64,
    y: f64,
    k: [f64; 5],
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    s: f64,
    scale: f64,
) -> (f64, f64) {
    let xs = cx + (x - cx) * scale;
    let ys = cy + (y - cy) * scale;
    let yi = (ys - cy) / fy;
    let xi = (xs - cx - s * yi) / fx;
    let r2 = xi * xi + yi * yi;
    let radial = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
    let xc = xi * radial + k[3] * (2.0 * xi * yi) + k[4] * (r2 + 2.0 * xi * xi);
    let yc = yi * radial + k[4] * (2.0 * xi * yi) + k[3] * (r2 + 2.0 * yi * yi);
    (fx * xc + s * yc + cx, fy * yc + cy)
}

#[inline]
fn eval_tca_on_point(
    gx: f64,
    gy: f64,
    cx_img: f64,
    cy_img: f64,
    inv_r2_max: f64,
    poly: [f64; 3],
) -> (f64, f64) {
    let dx = gx - cx_img;
    let dy = gy - cy_img;
    let r2 = ((dx * dx + dy * dy) * inv_r2_max).clamp(0.0, 1.0);
    let sr = poly[0] + poly[1] * r2 + poly[2] * r2 * r2;
    (cx_img + dx * sr, cy_img + dy * sr)
}

/// Resolves validated official Android Camera2 Brown-Conrady `LENS_DISTORTION` + `LENS_INTRINSIC_CALIBRATION`
/// parameters in output `(rad.width, rad.height)` coordinates, solving zoom-to-fill `ldc_scale <= 1.0`
/// across all 3 color channels and computing exact dense-grid nonlinear halo bounds.
pub fn resolve_ldc_params(
    rad: &FrameRadiometry,
    tca_red: [f64; 3],
    tca_blue: [f64; 3],
) -> Option<LdcParams> {
    let intr = rad.lens_intrinsic?;
    let dist = rad.lens_distortion?;
    let w = rad.width as f64;
    let h = rad.height as f64;
    if w < 32.0 || h < 32.0 {
        return None;
    }
    if !intr.iter().all(|v| v.is_finite()) || !dist.iter().all(|v| v.is_finite()) {
        return None;
    }
    let k = [dist[0] as f64, dist[1] as f64, dist[2] as f64, dist[3] as f64, dist[4] as f64];
    let k_mag = k[0].abs() + k[1].abs() + k[2].abs() + k[3].abs() + k[4].abs();
    if k_mag < 1e-5
        || k[0].abs() > 0.85
        || k[1].abs() > 1.25
        || k[2].abs() > 1.25
        || k[3].abs() > 0.15
        || k[4].abs() > 0.15
    {
        return None;
    }
    // Per official Android Camera2 CameraCharacteristics#LENS_INTRINSIC_CALIBRATION:
    // (cx, cy) is relative to the top-left (ac_x0, ac_y0) of PRE_CORRECTION_ACTIVE_ARRAY_SIZE,
    // and pixel (x, y) has its center at (x + 0.5, y + 0.5). Our CPU/WGSL integer-index samplers
    // operate directly on the uncropped [0..w, 0..h] buffer, so optical center is:
    //   cx_idx = ac_x0 + intr[2] - 0.5,  cy_idx = ac_y0 + intr[3] - 0.5
    // with original (fx, fy, skew) — no spurious w/ac_w active-area stretch!
    let ac = rad.active_crop;
    let (ac_x0, ac_y0, ac_w, ac_h) = if ac[2] > ac[0]
        && ac[3] > ac[1]
        && ac[2] <= rad.height
        && ac[3] <= rad.width
    {
        (ac[1] as f64, ac[0] as f64, (ac[3] - ac[1]) as f64, (ac[2] - ac[0]) as f64)
    } else {
        (0.0, 0.0, w, h)
    };
    let fx = intr[0] as f64;
    let fy = intr[1] as f64;
    let cx_rel = intr[2] as f64;
    let cy_rel = intr[3] as f64;
    let s = intr[4] as f64;
    if fx < 10.0
        || fy < 10.0
        || cx_rel <= 0.0
        || cx_rel >= ac_w
        || cy_rel <= 0.0
        || cy_rel >= ac_h
    {
        return None;
    }
    let cx = ac_x0 + cx_rel - 0.5;
    let cy = ac_y0 + cy_rel - 0.5;
    if cx <= 0.0 || cx >= w - 1.0 || cy <= 0.0 || cy >= h - 1.0 {
        return None;
    }

    let cx_img = (w - 1.0) * 0.5;
    let cy_img = (h - 1.0) * 0.5;
    let inv_r2_max = 1.0 / (cx_img * cx_img + cy_img * cy_img).max(1.0);
    let has_tca = !is_identity_tca(tca_red) || !is_identity_tca(tca_blue);

    let all_edges_in_bounds = |scale: f64| -> bool {
        let check_pt = |x: f64, y: f64| -> bool {
            let (gx, gy) = eval_ldc_distorted(x, y, k, fx, fy, cx, cy, s, scale);
            if gx < 0.0 || gx > w - 1.0 || gy < 0.0 || gy > h - 1.0 {
                return false;
            }
            if has_tca {
                let (rx, ry) = eval_tca_on_point(gx, gy, cx_img, cy_img, inv_r2_max, tca_red);
                if rx < 0.0 || rx > w - 1.0 || ry < 0.0 || ry > h - 1.0 {
                    return false;
                }
                let (bx, by) = eval_tca_on_point(gx, gy, cx_img, cy_img, inv_r2_max, tca_blue);
                if bx < 0.0 || bx > w - 1.0 || by < 0.0 || by > h - 1.0 {
                    return false;
                }
            }
            true
        };
        const N: usize = 48;
        for i in 0..=N {
            let t = i as f64 / N as f64;
            let px = t * (w - 1.0);
            let py = t * (h - 1.0);
            if !check_pt(px, 0.0)
                || !check_pt(px, h - 1.0)
                || !check_pt(0.0, py)
                || !check_pt(w - 1.0, py)
            {
                return false;
            }
        }
        true
    };

    let ldc_scale = if all_edges_in_bounds(1.0) {
        1.0
    } else {
        let mut lo = 0.72f64;
        let mut hi = 1.0f64;
        if !all_edges_in_bounds(lo) {
            // Extreme fisheye distortion outside safe zoom-to-fill range; disable cleanly.
            return None;
        }
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if all_edges_in_bounds(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };

    // Dense 33x33 nonlinear displacement bounding across all 3 channels (never rely on 4 corners only!).
    let mut max_dx = 0.0f64;
    let mut max_dy = 0.0f64;
    const G: usize = 32;
    for iy in 0..=G {
        let y = (iy as f64 / G as f64) * (h - 1.0);
        for ix in 0..=G {
            let x = (ix as f64 / G as f64) * (w - 1.0);
            let (gx, gy) = eval_ldc_distorted(x, y, k, fx, fy, cx, cy, s, ldc_scale);
            max_dx = max_dx.max((gx - x).abs());
            max_dy = max_dy.max((gy - y).abs());
            if has_tca {
                let (rx, ry) = eval_tca_on_point(gx, gy, cx_img, cy_img, inv_r2_max, tca_red);
                let (bx, by) = eval_tca_on_point(gx, gy, cx_img, cy_img, inv_r2_max, tca_blue);
                max_dx = max_dx.max((rx - x).abs()).max((bx - x).abs());
                max_dy = max_dy.max((ry - y).abs()).max((by - y).abs());
            }
        }
    }
    if !max_dx.is_finite() || !max_dy.is_finite() || (max_dx < 0.05 && max_dy < 0.05) {
        return None;
    }

    Some(LdcParams {
        k: dist,
        fx: fx as f32,
        fy: fy as f32,
        cx: cx as f32,
        cy: cy as f32,
        s: s as f32,
        ldc_scale: ldc_scale as f32,
        max_shift_x: (max_dx.ceil() as u32) + 2,
        max_shift_y: (max_dy.ceil() as u32) + 2,
    })
}

#[inline]
fn sample_bilinear_ch(src: &[[f32; 3]], w: usize, h: usize, ch: usize, x: f32, y: f32) -> f32 {
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let v00 = src[y0 * w + x0][ch];
    let v10 = src[y0 * w + x1][ch];
    let v01 = src[y1 * w + x0][ch];
    let v11 = src[y1 * w + x1][ch];
    (v00 + (v10 - v00) * fx) * (1.0 - fy) + (v01 + (v11 - v01) * fx) * fy
}

/// Fused Brown-Conrady `LENS_DISTORTION` (LDC) + radial TCA correction matching GPU `optics_tca` 1:1.
pub fn apply_ldc_and_radial_tca(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    red_poly: [f64; 3],
    blue_poly: [f64; 3],
    ldc: Option<&LdcParams>,
) {
    let has_tca = !is_identity_tca(red_poly) || !is_identity_tca(blue_poly);
    let has_ldc = ldc.is_some();
    if !has_tca && !has_ldc {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if w < 2 || h < 2 || rgb.len() < w * h {
        return;
    }
    let snap = rgb.to_vec();
    let cx_img = (w - 1) as f32 * 0.5;
    let cy_img = (h - 1) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_img * cx_img + cy_img * cy_img).max(1.0);
    let rp = [red_poly[0] as f32, red_poly[1] as f32, red_poly[2] as f32];
    let bp = [blue_poly[0] as f32, blue_poly[1] as f32, blue_poly[2] as f32];

    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yf = y as f32;
        for x in 0..w {
            let xf = x as f32;
            let (gx, gy) = if let Some(lp) = ldc {
                let xs = lp.cx + (xf - lp.cx) * lp.ldc_scale;
                let ys = lp.cy + (yf - lp.cy) * lp.ldc_scale;
                let yi = (ys - lp.cy) / lp.fy;
                let xi = (xs - lp.cx - lp.s * yi) / lp.fx;
                let r2 = xi * xi + yi * yi;
                let rad = 1.0 + r2 * (lp.k[0] + r2 * (lp.k[1] + r2 * lp.k[2]));
                let xc = xi * rad + lp.k[3] * (2.0 * xi * yi) + lp.k[4] * (r2 + 2.0 * xi * xi);
                let yc = yi * rad + lp.k[4] * (2.0 * xi * yi) + lp.k[3] * (r2 + 2.0 * yi * yi);
                (lp.fx * xc + lp.s * yc + lp.cx, lp.fy * yc + lp.cy)
            } else {
                (xf, yf)
            };
            let g_val = if has_ldc {
                sample_bilinear_ch(&snap, w, h, 1, gx, gy)
            } else {
                row[x][1]
            };
            let (rx, ry, bx, by) = if has_tca {
                let dx = gx - cx_img;
                let dy = gy - cy_img;
                let r2 = ((dx * dx + dy * dy) * inv_r2_max).clamp(0.0, 1.0);
                let r4 = r2 * r2;
                let sr = rp[0] + rp[1] * r2 + rp[2] * r4;
                let sb = bp[0] + bp[1] * r2 + bp[2] * r4;
                (cx_img + dx * sr, cy_img + dy * sr, cx_img + dx * sb, cy_img + dy * sb)
            } else {
                (gx, gy, gx, gy)
            };
            let r_val = sample_bilinear_ch(&snap, w, h, 0, rx, ry);
            let b_val = sample_bilinear_ch(&snap, w, h, 2, bx, by);
            row[x] = [r_val, g_val, b_val];
        }
    });
}

/// Focus-dependent radial Transverse Chromatic Aberration (TCA) correction.
/// Remaps R and B channels radially around the optical center using `r' = r * (c0 + c1*r^2 + c2*r^4)`.
pub fn apply_radial_tca(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    red_poly: [f64; 3],
    blue_poly: [f64; 3],
) {
    apply_ldc_and_radial_tca(rgb, width, height, red_poly, blue_poly, None);
}

#[inline]
fn solve_3x3_f64(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for i in 0..3 {
        let mut piv = i;
        for r in (i + 1)..3 {
            if a[r][i].abs() > a[piv][i].abs() {
                piv = r;
            }
        }
        if !(a[piv][i].abs() >= 1e-12) {
            return None;
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let inv = 1.0 / a[i][i];
        for c in i..3 {
            a[i][c] *= inv;
        }
        b[i] *= inv;
        for r in 0..3 {
            if r == i {
                continue;
            }
            let f = a[r][i];
            for c in i..3 {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    Some(b)
}

/// Noise-adaptive optical Airy PSF deconvolution damping: preserves 1.0x full optical
/// sharpening on clean low-ISO captures (`sigma_mid <= 0.005`) and tapers smoothly down to
/// `0.58x` at high-ISO shot noise (`sigma_mid >= 0.013`, e.g. 5x tele ISO 725-1098) so
/// two-pass ULTRA deconvolution never amplifies residual high-ISO luma grain.
pub fn effective_psf_strength(base_psf: f32, noise_s: f32, noise_o: f32) -> f32 {
    if !base_psf.is_finite() || base_psf <= 1e-4 {
        return 0.0;
    }
    let sigma_mid = (noise_s.max(0.0) * 0.18 + noise_o.max(0.0)).sqrt();
    let t = ((sigma_mid - 0.005) / (0.013 - 0.005)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    base_psf * (1.0 - 0.42 * smooth)
}

fn solve_blind_radial_tca_from_sampler(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    wb: [f32; 3],
    sample_lin: impl Fn(usize, usize) -> f32 + Sync,
) -> Option<BlindTcaResult> {
    if width < 256 || height < 256 {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let cx = (w - 1) as f64 * 0.5;
    let cy = (h - 1) as f64 * 0.5;
    let r_max = (cx * cx + cy * cy).sqrt().max(1.0);

    // True `r_max` outer-annulus + 4-corner diagonal rays (`r_norm in [0.50, 0.92]`) so 4:3 sensors
    // actually sample the outer corners where lateral chromatic aberration is strongest!
    const P: usize = 24;
    const HALF: usize = P / 2;
    let min_x = (HALF + 4) as f64;
    let max_x = (w - HALF - 4) as f64;
    let min_y = (HALF + 4) as f64;
    let max_y = (h - HALF - 4) as f64;
    let mut candidates: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(48);
    let mut push_cand = |px_f: f64, py_f: f64| {
        if px_f < min_x || px_f > max_x || py_f < min_y || py_f > max_y {
            return;
        }
        let px = px_f.round() as usize;
        let py = py_f.round() as usize;
        if candidates
            .iter()
            .any(|&(ex, ey, _, _, _)| ex.abs_diff(px) < HALF && ey.abs_diff(py) < HALF)
        {
            return;
        }
        let dx = px as f64 - cx;
        let dy = py as f64 - cy;
        let r_px = (dx * dx + dy * dy).sqrt();
        let r_norm = r_px / r_max;
        if (0.48..=0.92).contains(&r_norm) {
            candidates.push((px, py, dx / r_px, dy / r_px, r_norm));
        }
    };
    let rings: [(f64, usize, f64); 3] = [
        (0.54, 12, 0.0),
        (0.68, 12, std::f64::consts::PI / 12.0),
        (0.80, 16, 0.0),
    ];
    for &(rn, n_ang, phase_off) in &rings {
        for k in 0..n_ang {
            let ang = phase_off + (k as f64) * std::f64::consts::TAU / (n_ang as f64);
            push_cand(cx + rn * r_max * ang.cos(), cy + rn * r_max * ang.sin());
        }
    }
    let diag_ang = cy.atan2(cx);
    let corner_angles = [
        diag_ang,
        std::f64::consts::PI - diag_ang,
        -diag_ang,
        -std::f64::consts::PI + diag_ang,
    ];
    for &ang in &corner_angles {
        for &rn in &[0.86f64, 0.90f64] {
            push_cand(cx + rn * r_max * ang.cos(), cy + rn * r_max * ang.sin());
        }
    }

    // Score and estimate radial shift (R vs G, B vs G) per patch.
    let mut patch_obs: Vec<(f64, f64, f64, Option<(f64, f64)>, Option<(f64, f64)>)> = candidates
        .par_iter()
        .filter_map(|&(px, py, erx, ery, r_norm)| {
            let x0 = px - HALF;
            let y0 = py - HALF;
            // Extract 24x24 LSC+WB-scaled linear Bayer patch
            let mut raw = [[0.0f32; P]; P];
            let mut sat_cnt = 0usize;
            for j in 0..P {
                let sy = y0 + j;
                for i in 0..P {
                    let sx = x0 + i;
                    let col = cfa.color_at(sx as u32, sy as u32) as usize;
                    let lv = sample_lin(sx, sy);
                    if lv > 0.92 {
                        sat_cnt += 1;
                    }
                    raw[j][i] = (lv * wb[col]).max(0.0);
                }
            }
            if sat_cnt > (P * P) / 3 {
                return None;
            }
            // Symmetric centered bilinear RGB on [1..P-1)^2 (zero half-pixel phase bias!)
            let mut r_p = [[0.0f32; P]; P];
            let mut g_p = [[0.0f32; P]; P];
            let mut b_p = [[0.0f32; P]; P];
            for j in 1..(P - 1) {
                let sy = (y0 + j) as u32;
                for i in 1..(P - 1) {
                    let sx = (x0 + i) as u32;
                    let col = cfa.color_at(sx, sy);
                    if col == 1 {
                        let ch_h = cfa.color_at(sx ^ 1, sy);
                        let ph = 0.5 * (raw[j][i - 1] + raw[j][i + 1]);
                        let pv = 0.5 * (raw[j - 1][i] + raw[j + 1][i]);
                        g_p[j][i] = raw[j][i];
                        if ch_h == 0 {
                            r_p[j][i] = ph;
                            b_p[j][i] = pv;
                        } else {
                            r_p[j][i] = pv;
                            b_p[j][i] = ph;
                        }
                    } else {
                        let g = 0.25 * (raw[j][i - 1] + raw[j][i + 1] + raw[j - 1][i] + raw[j + 1][i]);
                        let d = 0.25
                            * (raw[j - 1][i - 1]
                                + raw[j - 1][i + 1]
                                + raw[j + 1][i - 1]
                                + raw[j + 1][i + 1]);
                        g_p[j][i] = g;
                        if col == 0 {
                            r_p[j][i] = raw[j][i];
                            b_p[j][i] = d;
                        } else {
                            r_p[j][i] = d;
                            b_p[j][i] = raw[j][i];
                        }
                    }
                }
            }
            // Compute brightness-normalized radial green gradient energy inside [4..P-4)^2
            let mut g_sum = 0.0f64;
            let mut g_cnt = 0.0f64;
            let mut g_rad = [[0.0f32; P]; P];
            for j in 4..(P - 4) {
                for i in 4..(P - 4) {
                    let gx = 0.5 * (g_p[j][i + 1] - g_p[j][i - 1]);
                    let gy = 0.5 * (g_p[j + 1][i] - g_p[j - 1][i]);
                    g_rad[j][i] = gx * erx as f32 + gy * ery as f32;
                    g_sum += g_p[j][i] as f64;
                    g_cnt += 1.0;
                }
            }
            let g_scale = (g_sum / g_cnt.max(1.0)).max(0.05);
            let inv_gs2 = 1.0 / (g_scale * g_scale);
            let mut grad_energy = 0.0f64;
            for j in 4..(P - 4) {
                for i in 4..(P - 4) {
                    let gr = g_rad[j][i] as f64;
                    grad_energy += gr * gr * inv_gs2;
                }
            }
            if grad_energy < 0.02 {
                return None;
            }

            let sample_patch = |plane: &[[f32; P]; P], fx: f64, fy: f64| -> f64 {
                let cx_p = fx.clamp(1.0, (P - 2) as f64);
                let cy_p = fy.clamp(1.0, (P - 2) as f64);
                let ix = cx_p.floor() as usize;
                let iy = cy_p.floor() as usize;
                let ix1 = (ix + 1).min(P - 2);
                let iy1 = (iy + 1).min(P - 2);
                let dx = cx_p - ix as f64;
                let dy = cy_p - iy as f64;
                let v00 = plane[iy][ix] as f64;
                let v10 = plane[iy][ix1] as f64;
                let v01 = plane[iy1][ix] as f64;
                let v11 = plane[iy1][ix1] as f64;
                (v00 + (v10 - v00) * dx) * (1.0 - dy) + (v01 + (v11 - v01) * dx) * dy
            };

            let est_channel = |plane: &[[f32; P]; P]| -> Option<(f64, f64)> {
                let mut delta = 0.0f64;
                let mut last_a = 1.0f64;
                for _iter in 0..4 {
                    let mut ata = [[0.0f64; 3]; 3];
                    let mut atb = [0.0f64; 3];
                    let mut n_px = 0usize;
                    for j in 5..(P - 5) {
                        for i in 5..(P - 5) {
                            let gv = g_p[j][i] as f64;
                            if gv < 0.01 || gv > 0.92 {
                                continue;
                            }
                            let gr = g_rad[j][i] as f64;
                            let cv = sample_patch(plane, i as f64 + delta * erx, j as f64 + delta * ery);
                            // Weight toward brightness-normalized radial edges while keeping DC conditioned
                            let wt = 0.02 + (gr * gr * inv_gs2) * 30.0;
                            let row = [gv, 1.0, gr];
                            for r in 0..3 {
                                for c in 0..3 {
                                    ata[r][c] += wt * row[r] * row[c];
                                }
                                atb[r] += wt * row[r] * cv;
                            }
                            n_px += 1;
                        }
                    }
                    if n_px < 32 {
                        return None;
                    }
                    ata[0][0] += 1e-6;
                    ata[1][1] += 1e-6;
                    ata[2][2] += 1e-6;
                    let sol = solve_3x3_f64(ata, atb)?;
                    let a = sol[0];
                    if !a.is_finite() || a < 0.15 || a > 6.0 {
                        return None;
                    }
                    // Since cv = plane(x + delta*er) ≈ a*G(x) + b - (delta_true - delta)*a*G'(x),
                    // the least-squares coefficient sol[2] equals -(delta_true - delta)*a, so
                    // the Gauss-Newton update step is d_step = -sol[2] / a!
                    let d_step = (-sol[2] / a).clamp(-1.5, 1.5);
                    delta = (delta + d_step).clamp(-3.5, 3.5);
                    last_a = a;
                    if d_step.abs() < 1e-3 {
                        break;
                    }
                }
                // Single-pass post-warp Pearson correlation between shifted channel and G
                let mut sum_g = 0.0f64;
                let mut sum_c = 0.0f64;
                let mut sum_gg = 0.0f64;
                let mut sum_cc = 0.0f64;
                let mut sum_gc = 0.0f64;
                let mut cnt = 0.0f64;
                for j in 5..(P - 5) {
                    for i in 5..(P - 5) {
                        let gv = g_p[j][i] as f64;
                        if gv < 0.01 || gv > 0.92 {
                            continue;
                        }
                        let cv = sample_patch(plane, i as f64 + delta * erx, j as f64 + delta * ery);
                        sum_g += gv;
                        sum_c += cv;
                        sum_gg += gv * gv;
                        sum_cc += cv * cv;
                        sum_gc += gv * cv;
                        cnt += 1.0;
                    }
                }
                if cnt < 32.0 {
                    return None;
                }
                let inv_cnt = 1.0 / cnt;
                let sgg = (sum_gg - sum_g * sum_g * inv_cnt).max(0.0);
                let scc = (sum_cc - sum_c * sum_c * inv_cnt).max(0.0);
                let sgc = sum_gc - sum_g * sum_c * inv_cnt;
                let corr = sgc / (sgg * scc).sqrt().max(1e-12);
                if corr >= 0.70 && last_a.is_finite() {
                    Some((delta, corr))
                } else {
                    None
                }
            };

            let x_lin = r_max * r_norm;
            let x_cub = x_lin * r_norm * r_norm;
            Some((grad_energy, x_lin, x_cub, est_channel(&r_p), est_channel(&b_p)))
        })
        .collect();

    if patch_obs.len() < 6 {
        return None;
    }
    patch_obs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    patch_obs.truncate(16);

    let fit_huber = |extract: fn(&(f64, f64, f64, Option<(f64, f64)>, Option<(f64, f64)>)) -> Option<(f64, f64)>| -> Option<(f64, f64, f32)> {
        let pts: Vec<(f64, f64, f64, f64)> = patch_obs
            .iter()
            .filter_map(|p| extract(p).map(|(d, corr)| (p.1, p.2, d, corr)))
            .collect();
        if pts.len() < 6 {
            return None;
        }
        // Fit 2-parameter linear+cubic model `delta = d0 * (r_max*r_n) + c1 * (r_max*r_n^3)`
        // via Huber-IRLS with mild ridge regularization on d0/c1 so both pure-cubic and mixed
        // linear+cubic real multi-element lateral CA converge cleanly without collinear blowup.
        let mut d0 = 0.0f64;
        let mut ratios: Vec<f64> = pts.iter().map(|&(_, xc, d, _)| d / xc.max(1.0)).collect();
        ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut c1 = ratios[ratios.len() / 2];
        let huber_delta = 0.25f64;
        let r_span = pts.iter().map(|p| p.0).fold(0.0f64, f64::max)
            - pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let use_two_param = pts.len() >= 8 && r_span >= 0.14 * r_max;
        for _ in 0..5 {
            if use_two_param {
                let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for &(xl, xc, d, corr) in &pts {
                    let pred = d0 * xl + c1 * xc;
                    let r = (d - pred).abs();
                    let w_h = if r <= huber_delta { 1.0 } else { huber_delta / r };
                    let wt = w_h * corr;
                    a00 += wt * xl * xl;
                    a01 += wt * xl * xc;
                    a11 += wt * xc * xc;
                    b0 += wt * xl * d;
                    b1 += wt * xc * d;
                }
                // Ridge prior gently stabilizes near-collinear radii.
                let reg = 1e-2 * r_max * r_max;
                a00 += reg;
                a11 += reg;
                let det = a00 * a11 - a01 * a01;
                if det.abs() <= 1e-12 {
                    return None;
                }
                d0 = (a11 * b0 - a01 * b1) / det;
                c1 = (-a01 * b0 + a00 * b1) / det;
            } else {
                let (mut num, mut den) = (0.0, 0.0);
                for &(_, xc, d, corr) in &pts {
                    let r = (d - c1 * xc).abs();
                    let w_h = if r <= huber_delta { 1.0 } else { huber_delta / r };
                    let wt = w_h * corr;
                    num += wt * xc * d;
                    den += wt * xc * xc;
                }
                if den <= 1e-12 {
                    return None;
                }
                d0 = 0.0;
                c1 = num / den;
            }
        }
        let mut inliers = 0usize;
        let mut ss_tot = 0.0f64;
        let mut ss_res = 0.0f64;
        for &(xl, xc, d, _) in &pts {
            let res = d - (d0 * xl + c1 * xc);
            if res.abs() <= 0.40 {
                inliers += 1;
                ss_tot += d * d;
                ss_res += res * res;
            }
        }
        if inliers < 6 {
            return None;
        }
        let corner_px = (d0 + c1) * r_max;
        if corner_px.abs() < 0.25 || corner_px.abs() > 3.0 {
            return None;
        }
        let explained = (1.0 - ss_res / ss_tot.max(1e-9)).max(0.0).sqrt();
        if explained < 0.70 {
            return None;
        }
        Some((1.0 + d0, c1, corner_px as f32))
    };

    let red_fit = fit_huber(|p| p.3);
    let blue_fit = fit_huber(|p| p.4);
    if red_fit.is_none() && blue_fit.is_none() {
        return None;
    }
    let (c0_r, c1_r, r_px) = red_fit.unwrap_or((1.0, 0.0, 0.0));
    let (c0_b, c1_b, b_px) = blue_fit.unwrap_or((1.0, 0.0, 0.0));
    Some(BlindTcaResult {
        red_poly: [c0_r, c1_r, 0.0],
        blue_poly: [c0_b, c1_b, 0.0],
        red_corner_px: r_px,
        blue_corner_px: b_px,
    })
}

/// Blind 16-patch outer-annulus Huber-IRLS radial TCA estimator on linear pre-LSC Bayer (`< 1.5 ms`).
pub fn estimate_blind_radial_tca_from_linear(
    linear_bayer: &[f32],
    rad: &FrameRadiometry,
) -> Option<BlindTcaResult> {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if linear_bayer.len() < w * h {
        return None;
    }
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    solve_blind_radial_tca_from_sampler(rad.width, rad.height, rad.cfa_pattern, rad.wb_gains(), |x, y| {
        let ph = ((y & 1) << 1) | (x & 1);
        let lsc = rad.sample_lsc(ph, x as f32 * inv_w, y as f32 * inv_h);
        linear_bayer[y * w + x] * lsc
    })
}

/// Zero-unpack blind 16-patch Huber-IRLS radial TCA estimator directly on packed RAW10/12/16 bytes.
pub fn estimate_blind_radial_tca_from_packed(
    raw_packed: &[u8],
    rad: &FrameRadiometry,
) -> Option<BlindTcaResult> {
    let stride = rad.row_stride as usize;
    if stride == 0 {
        return None;
    }
    let bl = rad.black_level_cfa;
    let inv_sp = [0, 1, 2, 3].map(|p| 1.0 / (rad.white_level_cfa[p] - bl[p]).max(1.0));
    let fmt = rad.raw_format;
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let w = rad.width as usize;
    solve_blind_radial_tca_from_sampler(rad.width, rad.height, rad.cfa_pattern, rad.wb_gains(), |x, y| {
        let dn = fmt.unpack_sample(raw_packed, x, y, w, stride);
        let ph = ((y & 1) << 1) | (x & 1);
        let lsc = rad.sample_lsc(ph, x as f32 * inv_w, y as f32 * inv_h);
        (dn - bl[ph]) * inv_sp[ph] * lsc
    })
}

/// Builds a normalized 5x5 Gaussian approximation of the physical optical Airy diffraction +
/// pixel-aperture + Bayer CFA MTF PSF (`sigma = hypot(0.45*0.55*f/pitch, 0.42)`).
pub fn build_airy_psf_5x5(f_number: f32, pixel_pitch_um: f32) -> ([[f32; 5]; 5], f32) {
    let pitch = pixel_pitch_um.max(0.4);
    let sigma_airy = (0.45 * 0.55 * f_number.max(1.0)) / pitch;
    let sigma = (sigma_airy * sigma_airy + 0.42 * 0.42).sqrt().clamp(0.45, 1.35);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k = [[0.0f32; 5]; 5];
    let mut sum = 0.0f32;
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            let v = (-(dx * dx + dy * dy) as f32 * inv_2s2).exp();
            k[(dy + 2) as usize][(dx + 2) as usize] = v;
            sum += v;
        }
    }
    let inv = 1.0 / sum.max(1e-6);
    for row in &mut k {
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    (k, sigma)
}

/// Builds a normalized 7x7 (`±3 px`) effective SR2x/ULTRA composite PSF combining optical Airy
/// diffraction (`eff_pitch_um = base_pitch_um * 0.5`) in quadrature with the SR2x anisotropic
/// gather splat kernel (`sigma_gather_out ≈ 0.88..1.00` output px), capped at `1.38 px` so 7×7
/// truncation never induces ringing. Fixes both Color ULTRA and Mono Pro ULTRA sharpness with zero
/// edits to frozen color shaders!
pub fn build_sr2x_effective_psf_7x7(
    f_number: f32,
    eff_pitch_um: f32,
    n_frames: u32,
) -> ([[f32; 7]; 7], [f32; 4], f32) {
    let (_, _, sigma_airy) = build_airy_psf_7x7(f_number, eff_pitch_um);
    let sigma_gather = if n_frames >= 7 { 0.88f32 } else { 1.00f32 };
    let sigma = (sigma_airy * sigma_airy + sigma_gather * sigma_gather)
        .sqrt()
        .clamp(0.55, 1.38);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma).max(1e-4);
    let mut w1d = [0.0f32; 4];
    for d in 0..4usize {
        w1d[d] = (-(d as f32) * (d as f32) * inv2s2).exp();
    }
    let norm1d = w1d[0] + 2.0 * (w1d[1] + w1d[2] + w1d[3]);
    for v in &mut w1d {
        *v /= norm1d;
    }
    let mut k = [[0.0f32; 7]; 7];
    for dy in -3i32..=3 {
        let wy = w1d[dy.unsigned_abs() as usize];
        for dx in -3i32..=3 {
            k[(dy + 3) as usize][(dx + 3) as usize] = wy * w1d[dx.unsigned_abs() as usize];
        }
    }
    (k, w1d, sigma)
}

/// Builds a normalized 7x7 (`±3 px`, `2.6σ` coverage even on 5× SR2x telephoto) Airy PSF kernel
/// and its 4 symmetric 1D weights `[w0, w1, w2, w3]` plus physical sigma.
pub fn build_airy_psf_7x7(f_number: f32, pixel_pitch_um: f32) -> ([[f32; 7]; 7], [f32; 4], f32) {
    let (_, sigma) = build_airy_psf_5x5(f_number, pixel_pitch_um);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma).max(1e-4);
    let mut w1d = [0.0f32; 4];
    for d in 0..4usize {
        w1d[d] = (-(d as f32) * (d as f32) * inv2s2).exp();
    }
    let norm1d = w1d[0] + 2.0 * (w1d[1] + w1d[2] + w1d[3]);
    for v in &mut w1d {
        *v /= norm1d;
    }
    let mut k = [[0.0f32; 7]; 7];
    for dy in -3i32..=3 {
        let wy = w1d[dy.unsigned_abs() as usize];
        for dx in -3i32..=3 {
            k[(dy + 3) as usize][(dx + 3) as usize] = wy * w1d[dx.unsigned_abs() as usize];
        }
    }
    (k, w1d, sigma)
}

fn convolve_7x7_sep(src: &[f32], w: usize, h: usize, w1d: &[f32; 4]) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let srow = &src[y * w..(y + 1) * w];
        let wm1 = w as i32 - 1;
        for x in 0..w {
            let xi = x as i32;
            let xm3 = srow[(xi - 3).clamp(0, wm1) as usize];
            let xm2 = srow[(xi - 2).clamp(0, wm1) as usize];
            let xm1 = srow[(xi - 1).clamp(0, wm1) as usize];
            let x0 = srow[x];
            let xp1 = srow[(xi + 1).clamp(0, wm1) as usize];
            let xp2 = srow[(xi + 2).clamp(0, wm1) as usize];
            let xp3 = srow[(xi + 3).clamp(0, wm1) as usize];
            row[x] = w1d[0] * x0 + w1d[1] * (xm1 + xp1) + w1d[2] * (xm2 + xp2) + w1d[3] * (xm3 + xp3);
        }
    });
    let mut out = vec![0.0f32; w * h];
    let hm1 = h as i32 - 1;
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        let rm3 = &tmp[(yi - 3).clamp(0, hm1) as usize * w..];
        let rm2 = &tmp[(yi - 2).clamp(0, hm1) as usize * w..];
        let rm1 = &tmp[(yi - 1).clamp(0, hm1) as usize * w..];
        let r0 = &tmp[y * w..];
        let rp1 = &tmp[(yi + 1).clamp(0, hm1) as usize * w..];
        let rp2 = &tmp[(yi + 2).clamp(0, hm1) as usize * w..];
        let rp3 = &tmp[(yi + 3).clamp(0, hm1) as usize * w..];
        for x in 0..w {
            row[x] = w1d[0] * r0[x]
                + w1d[1] * (rm1[x] + rp1[x])
                + w1d[2] * (rm2[x] + rp2[x])
                + w1d[3] * (rm3[x] + rp3[x]);
        }
    });
    out
}

/// Post-merge SNR-damped luminance-ratio Richardson-Lucy PSF diffraction deconvolution.
/// Recovers real optical MTF lost to diffraction (especially 5x telephoto f/3.0 Airy disk)
/// while suppressing noise amplification in low-SNR shadows and preventing HDR edge ringing halos.
/// Noise-damped Richardson-Lucy 7-tap Airy PSF deconvolution using sensor-space `cam_lum` and
/// radial LSC noise scaling `[g_center, g_corner]` (matches GPU `local_laplacian_optics.wgsl`).
#[allow(clippy::too_many_arguments)]
pub fn apply_psf_deconvolution_with_lsc(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    f_number: f32,
    pixel_pitch_um: f32,
    noise_s: f32,
    noise_o: f32,
    strength: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
) {
    let st = strength.clamp(0.0, 1.0);
    if st < 1e-4 || width < 6 || height < 6 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let (_, w1d, _sigma) = build_airy_psf_7x7(f_number, pixel_pitch_um);
    let eps = 1e-5_f32;
    let cx_f = (w.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (h.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let g_center = lsc_cc[0].max(0.5);
    let g_corner = lsc_cc[1].max(g_center);

    let y_orig: Vec<f32> = rgb
        .iter()
        .map(|p| (cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2]).max(eps))
        .collect();
    let mut est = y_orig.clone();

    for _iter in 0..2 {
        let blurred = convolve_7x7_sep(&est, w, h, &w1d);
        let mut ratio = vec![1.0f32; w * h];
        for i in 0..(w * h) {
            let y = i / w;
            let x = i - y * w;
            let dx = x as f32 - cx_f;
            let dy = y as f32 - cy_f;
            let r2 = ((dx * dx + dy * dy) * inv_r2_max).clamp(0.0, 1.0);
            let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
            let k_damp = ((lsc_est * noise_s * y_orig[i] + lsc_est * lsc_est * noise_o) * 6.0).max(1e-5);
            let r = (y_orig[i] / blurred[i].max(eps)).clamp(0.5, 2.0);
            // Local SNR damping + HDR specular-edge damp (prevents dark ringing halos around 3.5-stop highlights!)
            let snr2 = (y_orig[i] * y_orig[i]) / k_damp;
            let hdr_t = ((1.25 - y_orig[i]) / 0.40).clamp(0.0, 1.0);
            let hdr_damp = hdr_t * hdr_t * (3.0 - 2.0 * hdr_t);
            let damp = (snr2 / (snr2 + 1.0)) * hdr_damp;
            ratio[i] = 1.0 + (r - 1.0) * damp;
        }
        let corr = convolve_7x7_sep(&ratio, w, h, &w1d);
        for i in 0..(w * h) {
            let y = i / w;
            let x = i - y * w;
            let mut nb_min = y_orig[i];
            let mut nb_max = y_orig[i];
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let v = y_orig[ny * w + nx];
                    nb_min = nb_min.min(v);
                    nb_max = nb_max.max(v);
                }
            }
            // Local neighborhood overshoot clamp prevents specular ringing halos!
            est[i] = (est[i] * corr[i]).clamp((nb_min * 0.95).max(eps), nb_max * 1.05 + eps);
        }
    }

    for i in 0..(w * h) {
        let y = i / w;
        let x = i - y * w;
        let dx = x as f32 - cx_f;
        let dy = y as f32 - cy_f;
        let r2 = ((dx * dx + dy * dy) * inv_r2_max).clamp(0.0, 1.0);
        let st_eff = (st * (1.0 + 0.28 * r2)).clamp(0.0, 1.0);
        let gain = (est[i] / y_orig[i]).clamp(0.6, 1.65);
        let blended = 1.0 + (gain - 1.0) * st_eff;
        rgb[i][0] = (rgb[i][0] * blended).max(0.0);
        rgb[i][1] = (rgb[i][1] * blended).max(0.0);
        rgb[i][2] = (rgb[i][2] * blended).max(0.0);
    }
}

fn convolve_5_dilated_sep(src: &[f32], w: usize, h: usize, step: i32) -> Vec<f32> {
    const W0: f32 = 0.32935464;
    const W1: f32 = 0.24096100;
    const W2: f32 = 0.09436168;
    let wm1 = w as i32 - 1;
    let hm1 = h as i32 - 1;
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let srow = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as i32;
            let xm2 = srow[(xi - 2 * step).clamp(0, wm1) as usize];
            let xm1 = srow[(xi - step).clamp(0, wm1) as usize];
            let x0 = srow[x];
            let xp1 = srow[(xi + step).clamp(0, wm1) as usize];
            let xp2 = srow[(xi + 2 * step).clamp(0, wm1) as usize];
            row[x] = W2 * (xm2 + xp2) + W1 * (xm1 + xp1) + W0 * x0;
        }
    });
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        let rm2 = &tmp[(yi - 2 * step).clamp(0, hm1) as usize * w..];
        let rm1 = &tmp[(yi - step).clamp(0, hm1) as usize * w..];
        let r0 = &tmp[y * w..];
        let rp1 = &tmp[(yi + step).clamp(0, hm1) as usize * w..];
        let rp2 = &tmp[(yi + 2 * step).clamp(0, hm1) as usize * w..];
        for x in 0..w {
            row[x] = W2 * (rm2[x] + rp2[x]) + W1 * (rm1[x] + rp1[x]) + W0 * r0[x];
        }
    });
    out
}

/// CPU twin of GPU `optics_lc_psf` (2-scale `5×5` + dilated `step=3 ±6 px` or `step=4 ±8 px`
/// log-luma clarity combined with 1-pass 7-tap SNR/HDR-damped Richardson-Lucy Airy PSF) for exact
/// `<= 1 LSB` CPU↔GPU parity across standard, SR2x, and `ULTRA` 2-pass optics pipelines.
#[allow(clippy::too_many_arguments)]
pub fn apply_optics_lc_psf_pass_with_lsc(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    local_contrast: f32,
    f_number: f32,
    pixel_pitch_um: f32,
    psf_strength: f32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
) {
    apply_optics_lc_psf_pass_with_lsc_step(
        rgb, width, height, local_contrast, f_number, pixel_pitch_um, psf_strength,
        noise_s, noise_o, cam_lum, lsc_cc, 3,
    );
}

/// Smooth per-pixel shadow Jacobian envelope `(w_sh, j_eff)` matching WGSL bit-for-bit:
/// returns `(0.0, 1.0)` on all midtones/highlights `y >= shadow_knee_y` (zero daylight softening!).
#[inline]
pub fn shadow_jac_envelope(y0: f32, shadow_jac: f32, shadow_knee_y: f32) -> (f32, f32) {
    if shadow_jac <= 1.01 {
        return (0.0, 1.0);
    }
    let knee = shadow_knee_y.clamp(0.03, 0.12);
    let t = ((knee - y0.max(0.0)) / (knee - 0.004).max(0.01)).clamp(0.0, 1.0);
    let w_sh = t * t * (3.0 - 2.0 * t);
    let j_eff = 1.0 + (shadow_jac.clamp(1.0, 6.0) - 1.0) * w_sh;
    (w_sh, j_eff)
}

/// Adjusts display-referred `(shadow_jac, shadow_knee_y)` from post-boost linear space back to
/// pre-boost Pass 1.5 sensor-linear space when `CONTROL_POST_RAW_SENSITIVITY_BOOST > 100`.
/// Exact no-op when `post_raw_boost_gain <= 1.0001`.
#[inline]
pub fn effective_shadow_jacobian_for_boost(
    shadow_jac: f32,
    shadow_knee_y: f32,
    post_raw_boost_gain: f32,
) -> (f32, f32) {
    let j = if shadow_jac.is_finite() { shadow_jac.clamp(1.0, 6.0) } else { 1.0 };
    let k = if shadow_knee_y.is_finite() { shadow_knee_y.clamp(0.03, 0.12) } else { 0.06 };
    if !post_raw_boost_gain.is_finite() || post_raw_boost_gain <= 1.0001 {
        return (j, k);
    }
    let bg = post_raw_boost_gain.clamp(1.0, 8.0);
    let j_eff = (j * bg.powf(0.45)).clamp(1.0, 6.0);
    let k_eff = (k / bg).clamp(0.03, 0.12);
    (j_eff, k_eff)
}

#[allow(clippy::too_many_arguments)]
pub fn apply_optics_lc_psf_pass_with_lsc_step(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    local_contrast: f32,
    f_number: f32,
    pixel_pitch_um: f32,
    psf_strength: f32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
    wide_step: i32,
) {
    apply_optics_lc_psf_pass_with_lsc_jac(
        rgb, width, height, local_contrast, f_number, pixel_pitch_um, psf_strength,
        noise_s, noise_o, cam_lum, lsc_cc, wide_step, 1.0, 0.06,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn apply_optics_lc_psf_pass_with_lsc_jac(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    local_contrast: f32,
    f_number: f32,
    pixel_pitch_um: f32,
    psf_strength: f32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
    wide_step: i32,
    shadow_jac: f32,
    shadow_knee_y: f32,
) {
    let do_lc = local_contrast.abs() > 1e-4;
    let psf_s = psf_strength.clamp(0.0, 1.0);
    let do_psf = psf_s > 1e-4;
    if (!do_lc && !do_psf) || width < 6 || height < 6 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let cx_f = (w.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (h.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let g_center = lsc_cc[0].max(0.5);
    let g_corner = lsc_cc[1].max(g_center);

    let y_all: Vec<f32> = rgb
        .iter()
        .map(|p| (cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2]).max(1e-4))
        .collect();
    let mut y_out = y_all.clone();

    if do_lc {
        // True 2-level À-trous wavelet cascade (step=1 -> step=2 on mean_fine): strictly unimodal
        // 13-tap (±6 px, σ=2.40 px) kernel with ZERO comb aliasing or frequency-notch halos!
        let _ = wide_step;
        let log_y: Vec<f32> = y_all.iter().map(|&y| (y + 1e-4).log2()).collect();
        let mean_fine = convolve_5_dilated_sep(&log_y, w, h, 1);
        let mean_wide = convolve_5_dilated_sep(&mean_fine, w, h, 2);
        y_out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let dy_f = y as f32 - cy_f;
            for x in 0..w {
                let i = y * w + x;
                let dx_f = x as f32 - cx_f;
                let r2 = ((dx_f * dx_f + dy_f * dy_f) * inv_r2_max).clamp(0.0, 1.0);
                let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
                let lsc2 = lsc_est * lsc_est;
                let y0 = y_all[i];
                let ly0 = log_y[i];
                let (_, j_eff) = shadow_jac_envelope(y0, shadow_jac, shadow_knee_y);
                let j2 = j_eff * j_eff;
                let det = 0.35 * (ly0 - mean_fine[i]) + 0.65 * (ly0 - mean_wide[i]);
                let gate = (-(det * det) * 3.5622103_f32).exp2();
                let lc_var = ((lsc_est * noise_s * y0 + lsc2 * noise_o) * j2).max(1e-7);
                let lc_damp = (y0 * y0) / (y0 * y0 + (lc_var * 18.0).max(1e-5));
                let lc_ht = ((y0 - 0.85) * 1.3333334).clamp(0.0, 1.0);
                let lc_hdr_damp = 1.0 - 0.75 * (lc_ht * lc_ht * (3.0 - 2.0 * lc_ht));
                let l_new = ly0 + det * local_contrast * gate * lc_damp * lc_hdr_damp;
                row[x] = (l_new.exp2() - 1e-4).max(1e-4);
            }
        });
    }

    if do_psf {
        let (_, w1d, _) = build_airy_psf_7x7(f_number, pixel_pitch_um);
        let y_blur = convolve_7x7_sep(&y_all, w, h, &w1d);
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
                let (_, j_eff) = shadow_jac_envelope(y0, shadow_jac, shadow_knee_y);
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
        let corr = convolve_7x7_sep(&ratio, w, h, &w1d);
        y_out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let dy_f = y as f32 - cy_f;
            let y0_n = y.saturating_sub(1);
            let y1_n = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let dx_f = x as f32 - cx_f;
                let r2 = ((dx_f * dx_f + dy_f * dy_f) * inv_r2_max).clamp(0.0, 1.0);
                let psf_eff = (psf_s * (1.0 + 0.28 * r2)).clamp(0.0, 1.0);
                let y0 = y_all[i];
                let gain_psf = corr[i].clamp(0.6, 1.65);
                let x0_n = x.saturating_sub(1);
                let x1_n = (x + 1).min(w - 1);
                let mut nb_min = y0;
                let mut nb_max = y0;
                for ny in y0_n..=y1_n {
                    for nx in x0_n..=x1_n {
                        let nv = y_all[ny * w + nx];
                        nb_min = nb_min.min(nv);
                        nb_max = nb_max.max(nv);
                    }
                }
                let dy_range = nb_max - nb_min;
                let y_psf_c = (y0 * gain_psf)
                    .clamp((nb_min - 0.025 * dy_range).max(1e-4), nb_max + 0.025 * dy_range + 1e-4);
                row[x] *= 1.0 + (y_psf_c / y0.max(1e-4) - 1.0) * psf_eff;
            }
        });
    }

    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let i = y * w + x;
            let y0 = y_all[i];
            let gain = (y_out[i] / y0.max(1e-4)).clamp(0.25, 4.0);
            let t_d = (y0 / 0.002).clamp(0.0, 1.0);
            let w_d = t_d * t_d * (3.0 - 2.0 * t_d);
            let gain_s = 1.0 + (gain - 1.0) * w_d;
            row[x][0] *= gain_s;
            row[x][1] *= gain_s;
            row[x][2] *= gain_s;
        }
    });
}

/// Legacy flat-variance wrapper preserving public API.
pub fn apply_psf_deconvolution(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    f_number: f32,
    pixel_pitch_um: f32,
    noise_var: f32,
    strength: f32,
) {
    apply_psf_deconvolution_with_lsc(
        rgb,
        width,
        height,
        f_number,
        pixel_pitch_um,
        0.0,
        noise_var.max(1e-7),
        strength,
        P3_LUM,
        [1.0, 1.0],
    );
}

/// Wave C: OIS-seeded **Gather Anisotropic Gaussian Kernel 2x Handheld Super-Resolution**.
/// Directly reconstructs a `2*W x 2*H` linear camera RGB grid from aligned multi-frame Bayer
/// photosites (oriented along local edge tangent via 2x2 structure tensor, bypassing demosaic!).
pub fn super_res_gather_2x(
    frames: &[BurstFrame<'_>],
    shifts: &[TileShiftField],
    ref_idx: usize,
) -> (Vec<[f32; 3]>, u32, u32) {
    let ref_rad = frames[ref_idx].rad;
    let w = ref_rad.width as usize;
    let h = ref_rad.height as usize;
    let ow = w * 2;
    let oh = h * 2;
    let cfa = ref_rad.cfa_pattern;
    let wb = ref_rad.wb_gains();
    let exposure_of = |r: &cam_core::FrameRadiometry| -> f64 {
        (r.exposure_ns.max(1) as f64) * (r.iso.max(1) as f64)
    };
    let ref_exp = exposure_of(ref_rad);

    // Pre-normalize frames into white-balanced linear camera units with LSC (signed until final clamp!)
    let inv_w = 1.0 / (ref_rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (ref_rad.height.saturating_sub(1).max(1)) as f32;
    let norm_frames: Vec<(Vec<f32>, f32, [[f64; 2]; 4], CfaPattern)> = frames
        .iter()
        .map(|f| {
            let ratio = (exposure_of(f.rad) / ref_exp).max(1e-4) as f32;
            let inv_r = 1.0 / ratio;
            let mut lin = vec![0.0f32; w * h];
            for y in 0..h {
                let v = y as f32 * inv_h;
                for x in 0..w {
                    let i = y * w + x;
                    let ph = f.rad.cfa_pattern.phase_at(x as u32, y as u32);
                    let col = f.rad.cfa_pattern.color_at(x as u32, y as u32) as usize;
                    let bl = f.rad.black_level_cfa[ph];
                    let wl = f.rad.white_level_cfa[ph];
                    let lsc = f.rad.sample_lsc(ph, x as f32 * inv_w, v);
                        let raw_lin = ((f.bayer_u16[i] as f32 - bl) / (wl - bl).max(1.0)) * inv_r;
                        let g_lw = lsc * wb[col];
                        lin[i] = raw_lin * g_lw;
                }
            }
            (lin, ratio, f.rad.effective_noise_profile(), f.rad.cfa_pattern)
        })
        .collect();

    // Clean 2x2 Bayer-quad RGB and Green-proxy luminance arrays for artifact-free structure tensor
    // and same-channel ghost rejection (eliminates false ghost rejection on saturated colors!).
    let mut ref_rgb = vec![[0.0f32; 3]; w * h];
    let mut ref_lum = vec![0.0f32; w * h];
    let ref_lin = &norm_frames[ref_idx].0;
    for y in 0..h {
        let qy0 = (y & !1).min(h.saturating_sub(2));
        let qy1 = (qy0 + 1).min(h - 1);
        for x in 0..w {
            let qx0 = (x & !1).min(w.saturating_sub(2));
            let qx1 = (qx0 + 1).min(w - 1);
            let mut r = 0.0f32;
            let mut g_sum = 0.0f32;
            let mut g_cnt = 0.0f32;
            let mut b = 0.0f32;
            for (sy, sx) in [(qy0, qx0), (qy0, qx1), (qy1, qx0), (qy1, qx1)] {
                let val = ref_lin[sy * w + sx];
                match cfa.color_at(sx as u32, sy as u32) {
                    0 => r = val,
                    1 => {
                        g_sum += val;
                        g_cnt += 1.0;
                    }
                    _ => b = val,
                }
            }
            let g = if g_cnt > 0.0 { g_sum / g_cnt } else { 0.0 };
            ref_rgb[y * w + x] = [r, g, b];
            ref_lum[y * w + x] = g;
        }
    }

    // Precompute centered 2-px-spaced structure tensor components on Bayer-quad luminance,
    // then 3x3-smooth (jxx, jyy, jxy) so rank-1 single-pixel noise cannot form directional worms!
    let mut jxx_raw = vec![0.0f32; w * h];
    let mut jyy_raw = vec![0.0f32; w * h];
    let mut jxy_raw = vec![0.0f32; w * h];
    for y in 0..h {
        let ym2 = y.saturating_sub(2);
        let yp2 = (y + 2).min(h - 1);
        for x in 0..w {
            let xm2 = x.saturating_sub(2);
            let xp2 = (x + 2).min(w - 1);
            let gx = (ref_lum[y * w + xp2] - ref_lum[y * w + xm2]) * 0.25;
            let gy = (ref_lum[yp2 * w + x] - ref_lum[ym2 * w + x]) * 0.25;
            let idx = y * w + x;
            jxx_raw[idx] = gx * gx;
            jyy_raw[idx] = gy * gy;
            jxy_raw[idx] = gx * gy;
        }
    }
    let mut j_smooth = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sxx = 0.0f32;
            let mut syy = 0.0f32;
            let mut sxy = 0.0f32;
            let mut sw = 0.0f32;
            for dy in -1i32..=1 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                let wy = if dy == 0 { 2.0f32 } else { 1.0f32 };
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let wx = if dx == 0 { 2.0f32 } else { 1.0f32 };
                    let wt = wx * wy;
                    let ni = ny * w + nx;
                    sxx += wt * jxx_raw[ni];
                    syy += wt * jyy_raw[ni];
                    sxy += wt * jxy_raw[ni];
                    sw += wt;
                }
            }
            let inv = 1.0 / sw.max(1e-6);
            j_smooth[y * w + x] = [sxx * inv, syy * inv, sxy * inv];
        }
    }

    let out_inv_w = 1.0 / (ref_rad.width.saturating_sub(1).max(1)) as f32;
    let out_inv_h = 1.0 / (ref_rad.height.saturating_sub(1).max(1)) as f32;
    let mut out = vec![[0.0f32; 3]; ow * oh];
    out.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
        let src_y = (oy as f32 * 0.5 - 0.25).max(0.0);
        let iy = ((src_y + 0.5) as usize).min(h - 1);
        for ox in 0..ow {
            let src_x = (ox as f32 * 0.5 - 0.25).max(0.0);
            let ix = ((src_x + 0.5) as usize).min(w - 1);

            // Smoothed 2x2 structure tensor + algebraic eigenvector (zero trig!)
            let [jxx, jyy, jxy] = j_smooth[iy * w + ix];
            let tr = jxx + jyy;
            let half_diff = 0.5 * (jxx - jyy);
            let disc = (half_diff * half_diff + jxy * jxy).sqrt();
            let l1 = tr * 0.5 + disc;
            let l2 = (tr * 0.5 - disc).max(0.0);
            let aniso = ((l1 - l2) / (l1 + l2 + 1.5e-3)).clamp(0.0, 0.90);
            let (ex, ey) = if jxx >= jyy {
                (half_diff + disc, jxy)
            } else {
                (jxy, -half_diff + disc)
            };
            let elen = (ex * ex + ey * ey).sqrt();
            let (cos_t, sin_t) = if elen > 1e-12 {
                (ex / elen, ey / elen)
            } else if jxx >= jyy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };

            // Narrow across edge (floored >= 0.48 so 2-px R/B photosites never starve diagonally).
            let sig_across = 0.54 - 0.06 * aniso;
            let sig_along = 0.56 + 0.26 * aniso;
            let inv_a2 = 1.0 / (2.0 * sig_across * sig_across);
            let inv_l2 = 1.0 / (2.0 * sig_along * sig_along);

            let mut acc = [0.0f32; 3];
            let mut wsum = [0.0f32; 3];
            let ref_rgb_center = ref_rgb[iy * w + ix];

            for (k, (lin, ratio, np, fcfa)) in norm_frames.iter().enumerate() {
                let sh = shifts[k].sample(src_x, src_y);
                let cx = src_x + sh.dx;
                let cy = src_y + sh.dy;
                let x0 = (cx - 1.5).ceil().max(0.0) as usize;
                let x1 = ((cx + 1.5).floor() as usize).min(w - 1);
                let y0 = (cy - 1.5).ceil().max(0.0) as usize;
                let y1 = ((cy + 1.5).floor() as usize).min(h - 1);
                let inv_r2 = 1.0 / (*ratio * *ratio);
                for sy in y0..=y1 {
                    let dy = sy as f32 - cy;
                    let v_lsc = sy as f32 * out_inv_h;
                    for sx in x0..=x1 {
                        let dx = sx as f32 - cx;
                        let u_edge = dx * cos_t + dy * sin_t;
                        let v_tang = -dx * sin_t + dy * cos_t;
                        let k_spatial = (-(u_edge * u_edge * inv_a2 + v_tang * v_tang * inv_l2)).exp();
                        if k_spatial < 0.02 {
                            continue;
                        }
                        let val = lin[sy * w + sx];
                        let ph = fcfa.phase_at(sx as u32, sy as u32);
                        let ch = fcfa.color_at(sx as u32, sy as u32) as usize;
                        let g_lw = frames[k].rad.sample_lsc(ph, sx as f32 * out_inv_w, v_lsc) * wb[ch];
                        let g2 = g_lw * g_lw;
                        let ref_c = ref_rgb_center[ch];
                        let raw_lin = (val / g_lw.max(1e-4) * *ratio).max(0.0);
                        if k != ref_idx && (ref_c > 0.96 * g_lw || raw_lin > 0.96) {
                            continue;
                        }
                        let ref_raw_lin = (ref_c / g_lw.max(1e-4) * *ratio).max(0.0);
                        let var = ((np[ph][0] * ref_raw_lin as f64 + np[ph][1]).max(1e-6) as f32 * g2 * inv_r2).max(1e-6);
                        let ref_np = frames[ref_idx].rad.effective_noise_profile();
                        let ref_var = ((ref_np[ph][0] * (ref_c / g_lw.max(1e-4)).max(0.0) as f64 + ref_np[ph][1]).max(1e-6) as f32 * g2).max(1e-6);
                        let var_diff = var + ref_var;
                        // Exact two-sample residual variance + physical shadow noise floor (25x sharper dark motion rejection!).
                        let diff = (val - ref_c).abs();
                        let k_ghost = 1.0 / (1.0 + (diff * diff) / (var_diff * 6.0 + 0.015 * ref_rgb_center[1] * ref_rgb_center[1] + 4.0e-6 * g2));
                        // Cramér-Rao optimal 1/var_s weighting evaluated at local center variance (no edge-darkening bias!).
                        let wt = k_spatial * k_ghost / var;
                        acc[ch] += wt * val;
                        wsum[ch] += wt;
                    }
                }
            }
            for ch in 0..3 {
                row[ox][ch] = if wsum[ch] > 1e-7 {
                    acc[ch] / wsum[ch]
                } else {
                    ref_rgb_center[ch]
                };
            }
        }
    });
    (out, ow as u32, oh as u32)
}

/// Mode-aware post-merge effective green midtone noise std (`0.18` reflectance).
/// When `is_sr2x == true`, accounts for SR2x's anisotropic 3x3 spatial+temporal Gaussian gather
/// variance reduction (`compute_effective_burst_n_for_mode`) so SR2x denoise is accurately calibrated
/// instead of overestimating variance by 3.6x-7.7x!
#[inline]
pub fn compute_effective_denoise_sigma_with_lift_for_mode(
    rad: &cam_core::FrameRadiometry,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
) -> f32 {
    let eff_n = compute_effective_burst_n_for_mode(normal_frames_merged, is_sr2x).max(1.0);
    let (gs, go) = rad.green_noise_profile();
    let (_, g_corner) = rad.lsc_center_corner_gains();
    let lsc_eff = (g_corner / 3.2).clamp(1.0, 2.0);
    let lift_ev = (rad.effective_ettr_lift_ev() + rad.post_raw_boost_ev() + extra_lift_ev.max(0.0)).clamp(0.0, 3.0);
    let lift_gain = 2.0_f32.powf(lift_ev);
    let lifted_var = (gs as f32 / eff_n) * 0.18 * lift_gain * lsc_eff
        + (go as f32 / eff_n) * lift_gain * lift_gain * lsc_eff * lsc_eff;
    lifted_var.max(0.0).sqrt()
}

/// Computes post-merge, post-ETTR/ADRC-lift effective green midtone noise std (`0.18` reflectance),
/// incorporating excess corner LSC variance only on extreme-vignette lenses (`g_corner > 3.2×`, e.g.
/// front `6.29×` lens) while leaving standard rear lenses (`<= 3.2×`) 100% untouched.
#[inline]
pub fn compute_effective_denoise_sigma_with_lift(
    rad: &cam_core::FrameRadiometry,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
) -> f32 {
    compute_effective_denoise_sigma_with_lift_for_mode(rad, normal_frames_merged, extra_lift_ev, false)
}

/// Computes post-merge, post-ETTR-lift effective green midtone noise std (`0.18` reflectance).
#[inline]
pub fn compute_effective_denoise_sigma(
    rad: &cam_core::FrameRadiometry,
    normal_frames_merged: u32,
) -> f32 {
    compute_effective_denoise_sigma_with_lift(rad, normal_frames_merged, 0.0)
}

/// Physically calibrated effective sample count for **luminance / PSF** variance scaling:
/// - Standard burst merge (`is_sr2x == false`): conservative `1 + 0.45*(N-1)` ghost-safe factor.
/// - Anisotropic SR2x gather (`is_sr2x == true`): accounts for both temporal accumulation and 3x3
///   inverse-variance spatial Gaussian gather (`(1 + 0.85*(N-1)) * 1.65`) on dense Green (50% CFA).
#[inline]
pub fn compute_effective_burst_n_for_mode(normal_frames_merged: u32, is_sr2x: bool) -> f32 {
    let extra = normal_frames_merged.saturating_sub(1) as f32;
    if is_sr2x {
        (1.0 + 0.85 * extra) * 1.65
    } else {
        1.0 + 0.45 * extra
    }
}

/// Physically calibrated effective sample count for **opponent chroma** variance scaling.
/// Unlike Green (50% CFA), Red/Blue each occupy only 25% of Bayer photosites (spaced 4 px apart
/// on a 2x SR2x grid) and experience strong low-frequency spatial correlation under handheld OIS
/// + anisotropic gather; capping effective independent chroma variance reduction at `4.2x` prevents
/// 3x-4x chroma variance underestimation on 50MP 5x telephoto ULTRA bursts while keeping luma untouched!
#[inline]
pub fn compute_effective_chroma_burst_n_for_mode(normal_frames_merged: u32, is_sr2x: bool) -> f32 {
    let extra = normal_frames_merged.saturating_sub(1) as f32;
    if is_sr2x {
        (1.0 + 0.45 * extra).min(4.2)
    } else {
        1.0 + 0.45 * extra
    }
}

/// Analytical per-opponent chroma noise-variance amplification of `display_ccm` in `output_space`,
/// returning `(iso_scale, u_asym, v_asym)` normalized to 1x main daylight baseline
/// (`U_REF = 2.41`, `V_REF = 2.94`, sum `5.35`).
/// Warm tungsten CCMs elevate the Blue-minus-Y row norm disproportionately; exposing `(u_asym, v_asym)`
/// lets the macro chroma pyramid target `V = B - Y` (`Cb`) blotches without touching 1x daylight.
#[inline]
pub fn compute_ccm_chroma_var_scales(
    display_ccm: [[f32; 3]; 3],
    out_lum: [f32; 3],
) -> (f32, f32, f32) {
    let mut y_row = [0.0f32; 3];
    for j in 0..3 {
        y_row[j] = out_lum[0] * display_ccm[0][j]
            + out_lum[1] * display_ccm[1][j]
            + out_lum[2] * display_ccm[2][j];
    }
    let mut u_norm2 = 0.0f32;
    let mut v_norm2 = 0.0f32;
    for j in 0..3 {
        let du = display_ccm[0][j] - y_row[j];
        let dv = display_ccm[2][j] - y_row[j];
        u_norm2 += du * du;
        v_norm2 += dv * dv;
    }
    if !u_norm2.is_finite() || !v_norm2.is_finite() {
        return (1.0, 1.0, 1.0);
    }
    // Conservative 1x daylight row-norm references (actual ccm_1x gives u_norm2=2.071, v_norm2=2.944, sum=5.015;
    // keeping U_REF=2.41 / sum=5.35 preserves exact v2.4.0 baseline scaling and only under-estimates u_asym).
    const U_REF: f32 = 2.41;
    const V_REF: f32 = 2.94;
    let iso = ((u_norm2 + v_norm2) / 5.35).clamp(1.0, 2.2);
    let u_asym = ((u_norm2 / U_REF) / iso).clamp(1.0, 1.8);
    let v_asym = ((v_norm2 / V_REF) / iso).clamp(1.0, 2.2);
    (iso, u_asym, v_asym)
}

/// Analytical opponent-chroma noise-variance amplification of `display_ccm` in `output_space`,
/// normalized to 1x main baseline (`5.35`, where scale == `1.00`).
/// High-cross-talk telephoto/UW/front and warm tungsten CCMs amplify residual camera-space `(U, V)`
/// blotches by up to `~2.2x` variance before LUT grading; factoring this exact matrix trace calibrates
/// camera-space chroma denoising without altering 1x daylight behavior.
#[inline]
pub fn compute_ccm_chroma_var_scale(display_ccm: [[f32; 3]; 3], out_lum: [f32; 3]) -> f32 {
    compute_ccm_chroma_var_scales(display_ccm, out_lum).0
}

/// Single-source-of-truth macro chroma pyramid WB/variance & octave decay calibration.
/// Strictly identity (`(wb_gains, 1.0)`) when `wb_b <= 1.85` AND `u_asym = v_asym = 1.0`;
/// applies `sqrt(u_asym)`/`sqrt(v_asym)` for elevated-cross-talk CCMs and smoothly elevates
/// `V = B - Y` (`Cb`) variance modeling and coarse octave decay under warm tungsten illumination
/// (`wb_b -> 3.00`, ~2750 K) to suppress `8-32 px` chroma blotches without editing WGSL shaders.
#[inline]
pub fn resolve_macro_pyr_wb_and_decay_scale(
    wb_gains: [f32; 3],
    u_asym: f32,
    v_asym: f32,
) -> ([f32; 3], f32) {
    let wr = wb_gains[0].max(0.5);
    let wb = wb_gains[2].max(0.5);
    let warm_t = ((wb - 1.85) / 1.15).clamp(0.0, 1.0);
    let u_a = if u_asym.is_finite() { u_asym } else { 1.0 };
    let v_a = if v_asym.is_finite() { v_asym } else { 1.0 };
    let u_k = u_a.max(1.0).sqrt().clamp(1.0, 1.45);
    let v_k = (v_a.max(1.0).sqrt() * (1.0 + 0.42 * warm_t)).clamp(1.0, 1.85);
    let decay_boost = 1.0 + 0.35 * warm_t;
    ([wr * u_k, wb_gains[1], wb * v_k], decay_boost)
}

/// Decoupled post-merge effective **chroma** noise std (`0.18` reflectance), using sparse-R/B
/// `compute_effective_chroma_burst_n_for_mode` and `ccm_var_scale` (leaving luma/PSF sigma untouched!).
#[inline]
pub fn compute_effective_chroma_denoise_sigma(
    rad: &cam_core::FrameRadiometry,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
) -> f32 {
    let eff_n = compute_effective_chroma_burst_n_for_mode(normal_frames_merged, is_sr2x).max(1.0);
    let ccm_s = if ccm_var_scale.is_finite() { ccm_var_scale.clamp(1.0, 2.2) } else { 1.0 };
    let (gs, go) = rad.green_noise_profile();
    let (_, g_corner) = rad.lsc_center_corner_gains();
    let lsc_eff = (g_corner / 3.2).clamp(1.0, 2.0);
    let lift_ev = (rad.effective_ettr_lift_ev() + rad.post_raw_boost_ev() + extra_lift_ev.max(0.0)).clamp(0.0, 3.0);
    let lift_gain = 2.0_f32.powf(lift_ev);
    let lifted_var = ((gs as f32 / eff_n) * 0.18 * lift_gain * lsc_eff
        + (go as f32 / eff_n) * lift_gain * lift_gain * lsc_eff * lsc_eff)
        * ccm_s;
    lifted_var.max(0.0).sqrt()
}

/// Mode + CCM-aware Pareto-optimal `(chroma_strength, luma_strength)`:
/// - `chroma_strength` tracks sparse-R/B `chroma_eff_n` + `ccm_var_scale`.
/// - `luma_strength` strictly tracks `luma_eff_n` (`compute_effective_burst_n_for_mode`) so 50MP
///   luminance micro-texture is never over-smoothed!
#[inline]
pub fn compute_auto_denoise_strengths_full(
    rad: &cam_core::FrameRadiometry,
    enable: bool,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
) -> (f32, f32) {
    if !enable || user_scale <= 1e-4 {
        return (0.0, 0.0);
    }
    let sigma_l =
        compute_effective_denoise_sigma_with_lift_for_mode(rad, normal_frames_merged, extra_lift_ev, is_sr2x);
    let sigma_c = compute_effective_chroma_denoise_sigma(
        rad, normal_frames_merged, extra_lift_ev, is_sr2x, ccm_var_scale,
    );
    let log_lo = 0.003_f32.log2();
    let log_span = 0.035_f32.log2() - log_lo;
    let sig_t_c = ((sigma_c.max(1e-4).log2() - log_lo) / log_span).clamp(0.0, 1.0);
    let sig_t_l = ((sigma_l.max(1e-4).log2() - log_lo) / log_span).clamp(0.0, 1.0);
    let chroma_s = ((0.55 + 0.45 * sig_t_c) * user_scale).clamp(0.0, 1.0);
    let luma_gate = ((sigma_l - 0.0055) / 0.0065).clamp(0.0, 1.0);
    let luma_s = ((0.14 + 0.56 * sig_t_l) * luma_gate * user_scale).clamp(0.0, 0.72);
    (chroma_s, luma_s)
}

/// Mode-aware Pareto-optimal `(chroma_strength, luma_strength)` for joint VST À-Trous denoising.
#[inline]
pub fn compute_auto_denoise_strengths_with_lift_for_mode(
    rad: &cam_core::FrameRadiometry,
    enable: bool,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
) -> (f32, f32) {
    compute_auto_denoise_strengths_full(
        rad, enable, user_scale, normal_frames_merged, extra_lift_ev, is_sr2x, 1.0,
    )
}

/// Computes noise-aware Pareto-optimal strengths `(chroma_strength, luma_strength)` for
/// joint VST À-Trous chroma + edge-preserving luminance denoising, factoring optional damped ADRC lift.
#[inline]
pub fn compute_auto_denoise_strengths_with_lift(
    rad: &cam_core::FrameRadiometry,
    enable: bool,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
) -> (f32, f32) {
    compute_auto_denoise_strengths_with_lift_for_mode(
        rad, enable, user_scale, normal_frames_merged, extra_lift_ev, false,
    )
}

/// Computes noise-aware Pareto-optimal strengths `(chroma_strength, luma_strength)` for
/// joint VST À-Trous chroma + edge-preserving luminance denoising.
#[inline]
pub fn compute_auto_denoise_strengths(
    rad: &cam_core::FrameRadiometry,
    enable: bool,
    user_scale: f32,
    normal_frames_merged: u32,
) -> (f32, f32) {
    compute_auto_denoise_strengths_with_lift(rad, enable, user_scale, normal_frames_merged, 0.0)
}

/// Conservative ghost-safe effective frame count for post-burst-merge variance scaling.
/// Pass ONLY normal-exposure merged frame count (`1 + normal_indices.len()`), excluding short HDR frames!
#[inline]
pub fn compute_effective_burst_n(normal_frames_merged: u32) -> f32 {
    compute_effective_burst_n_for_mode(normal_frames_merged, false)
}

/// Display-referred lifted-shadow chroma noise std at `y = 0.015`.
/// Uses actual ADRC `shadow_jac`, CCM chroma variance multiplier, LSC corner gain, conservative
/// chroma sample count `N_c`, and verified shutter-only photon gain (`achieved_shutter_photon_gain`,
/// never conflated with `wysiwyg_baseline_ev` or double-counted with `adrc_lift_ev`).
#[inline]
pub fn compute_shadow_display_chroma_sigma(
    rad: &cam_core::FrameRadiometry,
    normal_frames_merged: u32,
    is_sr2x: bool,
    ccm_var_scale: f32,
    shadow_jac: f32,
) -> f32 {
    let eff_n = compute_effective_chroma_burst_n_for_mode(normal_frames_merged, is_sr2x).max(1.0);
    let ccm_s = if ccm_var_scale.is_finite() { ccm_var_scale.clamp(1.0, 2.2) } else { 1.0 };
    let (gs, go) = rad.green_noise_profile();
    let (_, g_corner) = rad.lsc_center_corner_gains();
    let lsc_eff = (g_corner / 3.2).clamp(1.0, 2.0);
    let a_scale = (rad.post_raw_boost_gain() * 2.0_f32.powf(rad.effective_ettr_lift_ev()))
        / rad.achieved_shutter_photon_gain().max(1.0);
    let y_sh = 0.015_f32;
    let var_sh = ((gs as f32 / eff_n) * a_scale * y_sh * lsc_eff
        + (go as f32 / eff_n) * a_scale * a_scale * lsc_eff * lsc_eff)
        * ccm_s;
    let j_eff = if shadow_jac.is_finite() { shadow_jac.clamp(1.0, 6.0) } else { 1.0 };
    // Exact OETF derivative convention matching optics_denoise_step1.wgsl: 2.4 * y^(7/12).
    let oetf_denom = 2.4 * y_sh.powf(7.0 / 12.0);
    (j_eff * var_sh.max(0.0).sqrt()) / oetf_denom
}

/// Estimates fraction `[0, 1]` of the scene occupying lifted shadow luminance (`y < shadow_knee_y`)
/// from fresh VF quantiles or raw `16x12` scene stats so bright scenes without real shadows never
/// pay for macro chroma pyramid processing.
#[inline]
pub fn estimate_shadow_occupancy(
    rad: &cam_core::FrameRadiometry,
    raw_y_grid_16x12: Option<&[f32]>,
    shadow_jac: f32,
    shadow_knee_y: f32,
) -> f32 {
    if let Some(grid) = raw_y_grid_16x12 {
        if !grid.is_empty() {
            let knee = shadow_knee_y.clamp(0.04, 0.14);
            let cnt = grid.iter().filter(|&&y| y.is_finite() && y < knee).count();
            return (cnt as f32) / (grid.len() as f32);
        }
    }
    if rad.has_vf_quantiles() {
        // 12-pt: [p02,p05,p10,p20,p30,...]; 11-pt: [p02,p05,p10,p20,...]; 9-pt: [p10,p20,...]
        let q = &rad.vf_prelut_luma_quantiles;
        let (p10, p20, p30) = match q.len() {
            11 | 12 => (q[2], q[3], q[4]),
            9 => (q[0], q[1], q[2]),
            _ => (1.0, 1.0, 1.0),
        };
        if p30 <= 0.36 {
            return 0.35;
        }
        if p20 <= 0.34 {
            return 0.22;
        }
        if p10 <= 0.28 {
            return 0.12;
        }
        return 0.02;
    }
    // Offline/synthetic fallback: only assume shadow occupancy when ADRC actually requests strong shadow lift.
    if shadow_jac.is_finite() && shadow_jac >= 1.8 {
        0.20
    } else {
        0.0
    }
}

/// Shadow-aware gate for the pure-chroma edge-aware macro pyramid:
/// Returns `(enabled, shadow_only, sh_sigma)`:
/// - `mid_hit` preserves the established full-frame midtone criterion (`shadow_only = false`).
/// - `sh_hit` fires ONLY on genuine native SINGLE Color (`is_native_single && !is_sr2x && normal_frames_merged <= 1`)
///   and sets `shadow_only = true` when `mid_hit == false` so the macro pyramid localizes strictly
///   to lifted shadows (`y < 1.45 * shadow_knee_y`, exact `0.000` bright-region chroma delta!).
/// Always pass **unmodified display-referred** `display_shadow_jac` (before `post_raw_boost_gain` scaling)
/// so `post_raw_boost_gain` is never double-counted with `a_scale`.
#[inline]
pub fn should_enable_macro_chroma_pyr_mode(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
    display_shadow_jac: f32,
    shadow_occupancy: f32,
    is_native_single: bool,
) -> (bool, bool, f32) {
    let sh_sigma = compute_shadow_display_chroma_sigma(
        rad, normal_frames_merged, is_sr2x, ccm_var_scale, display_shadow_jac,
    );
    if chroma_strength <= 1e-4 {
        return (false, false, sh_sigma);
    }
    let mid_thresh = if is_sr2x { 0.0055 } else { 0.008 };
    let mid_hit = chroma_strength >= 0.35
        && compute_effective_chroma_denoise_sigma(
            rad, normal_frames_merged, extra_lift_ev, is_sr2x, ccm_var_scale,
        ) >= mid_thresh;
    let sh_hit = is_native_single
        && !is_sr2x
        && normal_frames_merged <= 1
        && display_shadow_jac >= 1.5
        && shadow_occupancy >= 0.08
        && sh_sigma >= 0.016;
    (mid_hit || sh_hit, !mid_hit && sh_hit, sh_sigma)
}

#[inline]
pub fn should_enable_macro_chroma_pyr_with_shadow(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
    shadow_jac: f32,
    shadow_occupancy: f32,
) -> (bool, f32) {
    let (en, _, sig) = should_enable_macro_chroma_pyr_mode(
        rad, chroma_strength, normal_frames_merged, extra_lift_ev, is_sr2x,
        ccm_var_scale, shadow_jac, shadow_occupancy, normal_frames_merged <= 1 && !is_sr2x,
    );
    (en, sig)
}

/// Gate for the pure-chroma edge-aware macro pyramid (`ds = 4` on 50MP SR2x = 61×61 px field,
/// `ds = 2` on 12MP = 31×31 px field). Replaces slow full-res `step = 8` with zero luminance drift!
#[inline]
pub fn should_enable_macro_chroma_pyr(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
) -> bool {
    let thresh = if is_sr2x { 0.0055 } else { 0.008 };
    chroma_strength >= 0.35
        && compute_effective_chroma_denoise_sigma(
            rad, normal_frames_merged, extra_lift_ev, is_sr2x, ccm_var_scale,
        ) >= thresh
}

/// Mode-aware gate for the 4th À-Trous octave (`step = 8`, 31×31 receptive field).
#[inline]
pub fn should_enable_atrous_step8_n_with_lift_for_mode(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
) -> bool {
    should_enable_macro_chroma_pyr(rad, chroma_strength, normal_frames_merged, extra_lift_ev, is_sr2x, 1.0)
}

/// Enables the 4th À-Trous octave (`step = 8`, 31×31 receptive field) only when post-merge,
/// post-ETTR/ADRC effective noise std warrants macro blotch removal (`sigma >= 0.008`).
#[inline]
pub fn should_enable_atrous_step8_n_with_lift(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
) -> bool {
    should_enable_atrous_step8_n_with_lift_for_mode(
        rad, chroma_strength, normal_frames_merged, extra_lift_ev, false,
    )
}

/// Enables the 4th À-Trous octave (`step = 8`, 31×31 receptive field) only when post-merge,
/// post-ETTR effective noise std warrants macro blotch removal (`sigma >= 0.008`).
#[inline]
pub fn should_enable_atrous_step8_n(
    rad: &cam_core::FrameRadiometry,
    chroma_strength: f32,
    normal_frames_merged: u32,
) -> bool {
    should_enable_atrous_step8_n_with_lift(rad, chroma_strength, normal_frames_merged, 0.0)
}

/// Legacy single-frame wrapper for `should_enable_atrous_step8_n`.
#[inline]
pub fn should_enable_atrous_step8(rad: &cam_core::FrameRadiometry, chroma_strength: f32) -> bool {
    should_enable_atrous_step8_n(rad, chroma_strength, 1)
}

/// Mode + CCM-aware strength for final-pass MMSE Wiener read-noise-floor chroma shrinkage.
#[inline]
pub fn compute_wiener_floor_strength_full(
    rad: &cam_core::FrameRadiometry,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
    ccm_var_scale: f32,
) -> f32 {
    let sigma = compute_effective_chroma_denoise_sigma(
        rad, normal_frames_merged, extra_lift_ev, is_sr2x, ccm_var_scale,
    );
    let sig_t = ((sigma.max(1e-4).log2() - 0.003_f32.log2()) / (0.035_f32.log2() - 0.003_f32.log2()))
        .clamp(0.0, 1.0);
    (0.25 + 0.75 * sig_t) * user_scale.clamp(0.0, 1.5)
}

/// Mode-aware strength for final-pass MMSE Wiener read-noise-floor chroma shrinkage.
#[inline]
pub fn compute_wiener_floor_strength_n_with_lift_for_mode(
    rad: &cam_core::FrameRadiometry,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
    is_sr2x: bool,
) -> f32 {
    compute_wiener_floor_strength_full(
        rad, user_scale, normal_frames_merged, extra_lift_ev, is_sr2x, 1.0,
    )
}

/// Noise-scaled strength for final-pass MMSE Wiener read-noise-floor chroma shrinkage,
/// factoring optional damped ADRC shadow lift.
#[inline]
pub fn compute_wiener_floor_strength_n_with_lift(
    rad: &cam_core::FrameRadiometry,
    user_scale: f32,
    normal_frames_merged: u32,
    extra_lift_ev: f32,
) -> f32 {
    compute_wiener_floor_strength_n_with_lift_for_mode(
        rad, user_scale, normal_frames_merged, extra_lift_ev, false,
    )
}

/// Noise-scaled strength for final-pass MMSE Wiener read-noise-floor chroma shrinkage.
#[inline]
pub fn compute_wiener_floor_strength_n(
    rad: &cam_core::FrameRadiometry,
    user_scale: f32,
    normal_frames_merged: u32,
) -> f32 {
    compute_wiener_floor_strength_n_with_lift(rad, user_scale, normal_frames_merged, 0.0)
}

/// Legacy single-frame wrapper for `compute_wiener_floor_strength_n`.
#[inline]
pub fn compute_wiener_floor_strength(rad: &cam_core::FrameRadiometry, user_scale: f32) -> f32 {
    compute_wiener_floor_strength_n(rad, user_scale, 1)
}

/// Octave residual chroma variance decay factor accounting for RCD correlation & prior À-Trous passes.
#[inline]
pub fn atrous_chroma_octave_decay(step: i32) -> f32 {
    match step {
        1 => 0.95,
        2 => 0.70,
        4 => 0.45,
        _ => 0.22,
    }
}

/// Coarse pyramid octave decay factor for post-`step=1,2,4` macro chroma blotches (`step = 1, 2, 4`).
/// - `ds == 2` (12MP): prior full-res `step = 1,2,4` (`±7 px`) already covered up to `3.5` coarse px,
///   so residual variance decays faster (`0.55 -> 0.42 -> 0.30`), preserving `16 px` ISO 12800 pastel features.
/// - `ds == 4` (50MP SR2x): prior full-res `step = 1,2,4` only reached `1.75` coarse px, so `16-32 px`
///   correlated chroma waves arrive largely unattenuated (`0.85 -> 0.75 -> 0.65`) and get crushed cleanly!
#[inline]
pub fn macro_pyr_octave_decay(step: i32, ds: u32) -> f32 {
    if ds >= 4 {
        match step {
            1 => 0.85,
            2 => 0.75,
            _ => 0.65,
        }
    } else {
        match step {
            1 => 0.55,
            2 => 0.42,
            _ => 0.30,
        }
    }
}

/// Backwards-compatible wrapper returning only the chroma denoise strength.
#[inline]
pub fn compute_auto_chroma_denoise_strength(rad: &cam_core::FrameRadiometry, enable: bool) -> f32 {
    compute_auto_denoise_strengths(rad, enable, 1.0, 1).0
}

/// Extended VST À-Trous pass with decoupled `chroma_var_boost` (`>= 1.0`, factoring sparse-R/B
/// `luma_eff_n / chroma_eff_n` and `ccm_var_scale`) plus optional fused `step=1` FCS + 5x5 LoCA.
/// Matches `local_laplacian_optics.wgsl` 1:1.
#[allow(clippy::too_many_arguments)]
pub fn apply_atrous_vst_denoise_step_v2(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_gains: [f32; 3],
    chroma_var_mult: f32,
    chroma_var_boost: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
    fcs_loca_enable: bool,
) {
    apply_atrous_vst_denoise_step_v3(
        rgb, width, height, noise_s, noise_o, wb_gains, chroma_var_mult, chroma_var_boost,
        chroma_strength, luma_strength, step, outlier_guard, wiener_floor, cam_lum,
        lsc_center_corner, fcs_loca_enable, 1.0, 0.06, 0.0,
    );
}

/// First-principles joint VST À-Trous denoise with shadow- & corner-localized luma denoise
/// driven by exact ADRC display-slope Jacobian `(shadow_jac, shadow_knee_y)` + true `lsc_est`:
/// midtones & highlights keep `luma_eff == luma_strength` (`0.0` at ISO 50!), while lifted shadows
/// and extreme-LSC corners receive surgical edge-preserving GAT luma smoothing.
#[allow(clippy::too_many_arguments)]
pub fn apply_atrous_vst_denoise_step_v3(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_gains: [f32; 3],
    chroma_var_mult: f32,
    chroma_var_boost: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
    fcs_loca_enable: bool,
    shadow_jac: f32,
    shadow_knee_y: f32,
    user_denoise_scale: f32,
) {
    let cs = chroma_strength.clamp(0.0, 1.0);
    let ls = luma_strength.clamp(0.0, 1.0);
    let st = step.max(1);
    let u_scale = user_denoise_scale.clamp(0.0, 1.5);
    let shadow_luma_enabled = u_scale > 1e-4
        && ((st == 1 && (shadow_jac > 1.01 || lsc_center_corner[1] > 2.5))
            || (st == 2 && shadow_jac > 1.05));
    if cs <= 1e-4 && ls <= 1e-4 && !shadow_luma_enabled {
        if fcs_loca_enable && st == 1 {
            apply_fcs_and_loca_5x5_step(rgb, width, height, noise_s, noise_o, cam_lum);
        }
        return;
    }
    if width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if rgb.len() < w * h {
        return;
    }
    let wr_g = wb_gains[0].max(0.5);
    let wb_g = wb_gains[2].max(0.5);
    let c_mult = chroma_var_mult.max(0.25);
    let c_boost = chroma_var_boost.max(1.0);
    let c_ns = noise_s * c_boost;
    let c_no = noise_o * c_boost;
    let s_oct = atrous_chroma_octave_decay(st);
    // Physically calibrated post-3/4-octave À-Trous residual chroma variance fraction
    // (old 0.18/0.20 overestimated residual variance by 10x-35x, crushing high-ISO object chroma!).
    let wiener_oct = if st >= 8 { 0.025f32 } else { 0.055f32 };
    let yl_mult = match st {
        1 => 9.0f32,
        2 => 7.0f32,
        4 => 6.0f32,
        _ => 5.0f32,
    };
    let yl_luma_mult = match st {
        1 => 2.5f32,
        2 => 1.5f32,
        4 => 1.2f32,
        _ => 1.0f32,
    };
    let snap = rgb.to_vec();
    let lum_r = cam_lum[0];
    let lum_g = cam_lum[1];
    let lum_b = cam_lum[2];
    let inv_wg = 1.0 / lum_g.max(1e-4);
    let wr2 = lum_r * lum_r;
    let wg2 = lum_g * lum_g;
    let wb2 = lum_b * lum_b;
    let om_wr = 1.0 - lum_r;
    let om_wb = 1.0 - lum_b;
    let om_wr2 = om_wr * om_wr;
    let om_wb2 = om_wb * om_wb;
    let y_shot_scale = (wr2 * wr_g + wg2 + wb2 * wb_g) * 1.35;
    let y_read_scale = (wr2 * wr_g * wr_g + wg2 + wb2 * wb_g * wb_g) * 1.35;

    let cx = (width.saturating_sub(1)) as f32 * 0.5;
    let cy = (height.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx * cx + cy * cy).max(1.0);
    let g_center = lsc_center_corner[0].max(0.5);
    let g_corner = lsc_center_corner[1].max(g_center);

    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy_c = y as f32 - cy;
        for x in 0..w {
            let p0 = snap[y * w + x];
            let y0 = lum_r * p0[0] + lum_g * p0[1] + lum_b * p0[2];
            let y0_p = y0.max(0.0);
            let r0_p = p0[0].max(0.0);
            let g0_p = p0[1].max(0.0);
            let b0_p = p0[2].max(0.0);
            let u0 = p0[0] - y0;
            let v0 = p0[2] - y0;

            let dx_c = x as f32 - cx;
            let r2 = ((dx_c * dx_c + dy_c * dy_c) * inv_r2_max).clamp(0.0, 1.0);
            let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
            let lsc2 = lsc_est * lsc_est;

            // Per-channel post-WB/post-LSC shot + read variance (accurate on saturated colors!),
            // scaled strictly for chroma covariance by `chroma_var_boost` (leaving luma edge-stop exact!).
            let var_r = (lsc_est * wr_g * c_ns * r0_p + lsc2 * (wr_g * wr_g) * c_no).max(1e-7);
            let var_g = (lsc_est * c_ns * g0_p + lsc2 * c_no).max(1e-7);
            let var_b = (lsc_est * wb_g * c_ns * b0_p + lsc2 * (wb_g * wb_g) * c_no).max(1e-7);

            // Exact 2x2 covariance of (U = R-Y, V = B-Y) scaled by octave decay!
            let var_u_raw = (om_wr2 * var_r + wg2 * var_g + wb2 * var_b).max(1e-8);
            let var_v_raw = (wr2 * var_r + wg2 * var_g + om_wb2 * var_b).max(1e-8);
            let cov_uv_raw = -lum_r * om_wr * var_r + wg2 * var_g - lum_b * om_wb * var_b;
            let var_u = var_u_raw * s_oct;
            let var_v = var_v_raw * s_oct;
            let cov_uv = cov_uv_raw * s_oct;
            let c_scale = (2.0 * c_mult).max(0.5);
            let su = (var_u * c_scale + 1.0e-6).max(1e-6);
            let sv = (var_v * c_scale + 1.0e-6).max(1e-6);
            let sc = cov_uv * c_scale;
            let det_s = (su * sv - sc * sc).max(su * sv * 0.15).max(1e-12);
            let inv_det_s = 1.0 / det_s;
            let i00 = sv * inv_det_s;
            let i11 = su * inv_det_s;
            let i01 = -sc * inv_det_s;

            // Zero-sqrt algebraic GAT variance with 1.35x luminance smoothing margin!
            let alpha_y = lsc_est * noise_s * y_shot_scale;
            let sig2_y = lsc2 * noise_o * y_read_scale;
            let s_adj = sig2_y + 0.375 * alpha_y * alpha_y;
            let v0_y = (alpha_y * y0_p + s_adj).max(1e-7);

            // Surgical shadow- & corner-localized luma denoise:
            // - step == 1: shadow + extreme-LSC corner localized (`region_w = max(w_sh, w_corner)`).
            // - step == 2 (SINGLE color only; caller sets user_denoise_scale = 0 on ULTRA/Mono):
            //   strictly shadow-only (`w_sh`, NEVER corner!) so midtones/highlights/bright corners
            // have exact 0.000 LSB delta.
            let ls_px = if shadow_luma_enabled {
                let (w_sh, j_eff) = shadow_jac_envelope(y0_p, shadow_jac, shadow_knee_y);
                let region_w = if st == 1 {
                    let t_c = ((lsc_est - 2.5) / 2.0).clamp(0.0, 1.0);
                    let w_corner = t_c * t_c * (3.0 - 2.0 * t_c);
                    w_sh.max(w_corner)
                } else {
                    w_sh
                };
                if region_w > 1e-4 {
                    let y_pow = y0_p.max(0.004).powf(7.0 / 12.0);
                    let sigma_disp = j_eff * v0_y.sqrt() / (2.4 * y_pow);
                    if st == 1 {
                        let t_s = ((sigma_disp - 0.007) / 0.015).clamp(0.0, 1.0);
                        let l_sh = t_s * t_s * (3.0 - 2.0 * t_s) * 0.48 * region_w * u_scale;
                        ls.max(l_sh.min(0.65))
                    } else {
                        let t_s = ((sigma_disp - 0.009) / 0.017).clamp(0.0, 1.0);
                        let l_sh = t_s * t_s * (3.0 - 2.0 * t_s) * 0.28 * region_w * u_scale;
                        ls.max(l_sh.min(0.36))
                    }
                } else {
                    ls
                }
            } else {
                ls
            };

            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut wsum_c = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut wsum_y = 0.0f32;

            if outlier_guard && cs > 1e-4 {
                // Winsorize opponent chroma ONLY (never winsorize luminance — preserves 1px stars, catchlights & text!).
                let mut nb_y = [0.0f32; 9];
                let mut nb_u = [0.0f32; 9];
                let mut nb_v = [0.0f32; 9];
                let mut u_min1 = 1e9f32;
                let mut u_min2 = 1e9f32;
                let mut u_max1 = -1e9f32;
                let mut u_max2 = -1e9f32;
                let mut v_min1 = 1e9f32;
                let mut v_min2 = 1e9f32;
                let mut v_max1 = -1e9f32;
                let mut v_max2 = -1e9f32;
                let mut idx = 0usize;
                for oy in -1i32..=1 {
                    let ny = (y as i32 + oy * st).clamp(0, h as i32 - 1) as usize;
                    for ox in -1i32..=1 {
                        let nx = (x as i32 + ox * st).clamp(0, w as i32 - 1) as usize;
                        let q = snap[ny * w + nx];
                        let yq = lum_r * q[0] + lum_g * q[1] + lum_b * q[2];
                        let uq = q[0] - yq;
                        let vq = q[2] - yq;
                        nb_y[idx] = yq;
                        nb_u[idx] = uq;
                        nb_v[idx] = vq;
                        if uq < u_min1 { u_min2 = u_min1; u_min1 = uq; }
                        else if uq < u_min2 { u_min2 = uq; }
                        if uq > u_max1 { u_max2 = u_max1; u_max1 = uq; }
                        else if uq > u_max2 { u_max2 = uq; }
                        if vq < v_min1 { v_min2 = v_min1; v_min1 = vq; }
                        else if vq < v_min2 { v_min2 = vq; }
                        if vq > v_max1 { v_max2 = v_max1; v_max1 = vq; }
                        else if vq > v_max2 { v_max2 = vq; }
                        idx += 1;
                    }
                }
                let u_ref = if u_min2 <= u_max2 { u0.clamp(u_min2, u_max2) } else { u0 };
                let v_ref = if v_min2 <= v_max2 { v0.clamp(v_min2, v_max2) } else { v0 };
                const BSPLINE: [f32; 9] = [1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0];
                for i in 0..9 {
                    let yq = nb_y[i];
                    let yqp = yq.max(0.0);
                    let vq_y = (alpha_y * yqp + s_adj).max(1e-7);
                    // True signed difference eliminates deep-shadow black-level bias (`yq < 0` vs `y0 < 0`)!
                    let dy = yq - y0;
                    let dy2 = dy * dy;
                    let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * v0_y.min(vq_y);
                    let e_y = dy2 / (2.0 * (yl_mult * var_y_pair + 5.0e-7).max(1e-6));
                    let du = nb_u[i] - u_ref;
                    let dv = nb_v[i] - v_ref;
                    let e_c = (i00 * du * du + 2.0 * i01 * du * dv + i11 * dv * dv).max(0.0);
                    let e = e_y + e_c;
                    let tc = 1.0 + e * (0.5 + 0.125 * e);
                    let wc = BSPLINE[i] / (tc * tc);
                    sum_u += wc * nb_u[i];
                    sum_v += wc * nb_v[i];
                    wsum_c += wc;
                    if ls_px > 1e-4 {
                        let el = dy2 / (2.0 * (yl_luma_mult * var_y_pair + 5.0e-7).max(1e-6));
                        let tl = 1.0 + el * (0.5 + 0.125 * el);
                        let wy = BSPLINE[i] / (tl * tl);
                        sum_y += wy * yq;
                        wsum_y += wy;
                    }
                }
            } else {
                const BSPLINE: [[f32; 3]; 3] = [
                    [1.0, 2.0, 1.0],
                    [2.0, 4.0, 2.0],
                    [1.0, 2.0, 1.0],
                ];
                for oy in -1i32..=1 {
                    let ny = (y as i32 + oy * st).clamp(0, h as i32 - 1) as usize;
                    for ox in -1i32..=1 {
                        let nx = (x as i32 + ox * st).clamp(0, w as i32 - 1) as usize;
                        let q = snap[ny * w + nx];
                        let yq = lum_r * q[0] + lum_g * q[1] + lum_b * q[2];
                        let yqp = yq.max(0.0);
                        let vq_y = (alpha_y * yqp + s_adj).max(1e-7);
                        let dy = yq - y0;
                        let dy2 = dy * dy;
                        let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * v0_y.min(vq_y);
                        let kb = BSPLINE[(oy + 1) as usize][(ox + 1) as usize];
                        if cs > 1e-4 {
                            let uq = q[0] - yq;
                            let vq_c = q[2] - yq;
                            let e_y = dy2 / (2.0 * (yl_mult * var_y_pair + 5.0e-7).max(1e-6));
                            let du = uq - u0;
                            let dv = vq_c - v0;
                            let e_c = (i00 * du * du + 2.0 * i01 * du * dv + i11 * dv * dv).max(0.0);
                            let e = e_y + e_c;
                            let tc = 1.0 + e * (0.5 + 0.125 * e);
                            let wc = kb / (tc * tc);
                            sum_u += wc * uq;
                            sum_v += wc * vq_c;
                            wsum_c += wc;
                        }
                        if ls_px > 1e-4 {
                            let el = dy2 / (2.0 * (yl_luma_mult * var_y_pair + 5.0e-7).max(1e-6));
                            let tl = 1.0 + el * (0.5 + 0.125 * el);
                            let wy = kb / (tl * tl);
                            sum_y += wy * yq;
                            wsum_y += wy;
                        }
                    }
                }
            }

            let mut u_f = if cs > 1e-4 {
                u0 + (sum_u / wsum_c.max(1e-6) - u0) * cs
            } else {
                u0
            };
            let mut v_f = if cs > 1e-4 {
                v0 + (sum_v / wsum_c.max(1e-6) - v0) * cs
            } else {
                v0
            };
            let y_f = if ls_px > 1e-4 {
                y0 + (sum_y / wsum_y.max(1e-6) - y0) * ls_px
            } else {
                y0
            };

            if cs > 1e-4 && wiener_floor > 1e-4 {
                let r_f = y_f + u_f;
                let g_f = y_f - (lum_r * u_f + lum_b * v_f) * inv_wg;
                let b_f = y_f + v_f;
                // Gate shadow floor strictly against POST-À-Trous smoothed variance of the dominant channel
                // (`9 * var_max_c * wiener_oct`), so only pixels genuinely buried in deep read-noise floor
                // shrink toward monochrome while indoor colored objects (Y >= 0.015) retain >=95% chroma!
                let (max_c, var_max_c) = if r_f >= g_f && r_f >= b_f {
                    (r_f.max(0.0), var_r)
                } else if b_f >= g_f {
                    (b_f.max(0.0), var_b)
                } else {
                    (g_f.max(0.0), var_g)
                };
                let sh_snr2 = (max_c * max_c) / (9.0 * var_max_c * wiener_oct).max(1e-8);
                let floor_w = 1.0 / (1.0 + sh_snr2 * sh_snr2);
                // Residual post-à-trous chroma covariance from unclamped base variance * wiener_oct!
                let wu = (var_u_raw * wiener_oct).max(1e-8);
                let wv = (var_v_raw * wiener_oct).max(1e-8);
                let wc_uv = cov_uv_raw * wiener_oct;
                let wdet = (wu * wv - wc_uv * wc_uv).max(wu * wv * 0.15).max(1e-14);
                let c2_norm = ((wv * u_f * u_f - 2.0 * wc_uv * u_f * v_f + wu * v_f * v_f) / wdet).max(0.0);
                let wiener_k = c2_norm / (c2_norm + 1.2 * wiener_floor);
                let w_gain = 1.0 + (wiener_k - 1.0) * (floor_w * cs);
                u_f *= w_gain;
                v_f *= w_gain;
            }

            let mut r_new = y_f + u_f;
            let mut g_new = y_f - (lum_r * u_f + lum_b * v_f) * inv_wg;
            let mut b_new = y_f + v_f;
            if fcs_loca_enable && st == 1 {
                let out_f = apply_fcs_and_loca_pixel(
                    &snap, w, h, x, y, [r_new, g_new, b_new], noise_s, noise_o, cam_lum,
                );
                r_new = out_f[0];
                g_new = out_f[1];
                b_new = out_f[2];
            }
            // Preserve signed zero-mean dark noise across À-Trous octaves (clamped >= 0 at Pass 2 entry)
            // so high-ISO deep shadows suffer zero half-normal magenta pedestal!
            row[x] = [r_new, g_new, b_new];
        }
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_fcs_and_loca_pixel(
    snap: &[[f32; 3]],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    mut rgb: [f32; 3],
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
) -> [f32; 3] {
    let wm1 = w as i32 - 1;
    let hm1 = h as i32 - 1;
    let xi = x as i32;
    let yi = y as i32;
    let at = |ox: i32, oy: i32| -> [f32; 3] {
        let nx = (xi + ox).clamp(0, wm1) as usize;
        let ny = (yi + oy).clamp(0, hm1) as usize;
        snap[ny * w + nx]
    };

    // 1. Edge-normal 2-px-bracket + Nyquist-alternation False-Color Suppression (FCS):
    //    luminance G stays 100% untouched!
    let q_l2 = at(-2, 0);
    let q_l1 = at(-1, 0);
    let q_r1 = at(1, 0);
    let q_r2 = at(2, 0);
    let q_u2 = at(0, -2);
    let q_u1 = at(0, -1);
    let q_d1 = at(0, 1);
    let q_d2 = at(0, 2);
    let gh1 = (q_l1[1] - q_r1[1]).abs();
    let gh2 = (rgb[1] - 0.5 * (q_l1[1] + q_r1[1])).abs() * 2.0;
    let gh = gh1.max(gh2);
    let gv1 = (q_u1[1] - q_d1[1]).abs();
    let gv2 = (rgb[1] - 0.5 * (q_u1[1] + q_d1[1])).abs() * 2.0;
    let gv = gv1.max(gv2);
    let wh = (gh * gh) / (gh * gh + gv * gv + 1e-8);
    let g_ref = rgb[1]
        .max(0.0)
        .max(q_l1[1].max(q_r1[1]).max(q_u1[1].max(q_d1[1])))
        .max(0.02);
    let g_noise_floor = 4.0 * (noise_s * rgb[1].max(0.0) + noise_o).max(0.0).sqrt();
    let edge_norm_g = (gh.max(gv) - g_noise_floor).max(0.0) / g_ref;
    let t_fcs = ((edge_norm_g - 0.10) / 0.25).clamp(0.0, 1.0);
    let w_fcs = t_fcs * t_fcs * (3.0 - 2.0 * t_fcs) * 0.85;
    if w_fcs > 1e-4 {
        let dr_c = rgb[0] - rgb[1];
        let db_c = rgb[2] - rgb[1];
        let dr_l2 = q_l2[0] - q_l2[1];
        let db_l2 = q_l2[2] - q_l2[1];
        let dr_r2 = q_r2[0] - q_r2[1];
        let db_r2 = q_r2[2] - q_r2[1];
        let dr_u2 = q_u2[0] - q_u2[1];
        let db_u2 = q_u2[2] - q_u2[1];
        let dr_d2 = q_d2[0] - q_d2[1];
        let db_d2 = q_d2[2] - q_d2[1];
        let dr_h = dr_c.clamp(dr_l2.min(dr_r2), dr_l2.max(dr_r2));
        let db_h = db_c.clamp(db_l2.min(db_r2), db_l2.max(db_r2));
        let dr_v = dr_c.clamp(dr_u2.min(dr_d2), dr_u2.max(dr_d2));
        let db_v = db_c.clamp(db_u2.min(db_d2), db_u2.max(db_d2));
        let mut dr_t = dr_v + (dr_h - dr_v) * wh;
        let mut db_t = db_v + (db_h - db_v) * wh;
        let d_cl = rgb[1] - q_l1[1];
        let d_cr = rgb[1] - q_r1[1];
        let d_l2l = q_l2[1] - q_l1[1];
        let d_r2r = q_r2[1] - q_r1[1];
        let alt_h = if (d_cl * d_cr > 0.0) && (d_cl * d_l2l > 0.0) && (d_cr * d_r2r > 0.0) {
            d_cl.abs().min(d_cr.abs()).min(d_l2l.abs()).min(d_r2r.abs())
        } else {
            0.0
        };
        let d_cu = rgb[1] - q_u1[1];
        let d_cd = rgb[1] - q_d1[1];
        let d_u2u = q_u2[1] - q_u1[1];
        let d_d2d = q_d2[1] - q_d1[1];
        let alt_v = if (d_cu * d_cd > 0.0) && (d_cu * d_u2u > 0.0) && (d_cd * d_d2d > 0.0) {
            d_cu.abs().min(d_cd.abs()).min(d_u2u.abs()).min(d_d2d.abs())
        } else {
            0.0
        };
        let alt_norm = (alt_h.max(alt_v) - g_noise_floor).max(0.0) / g_ref;
        let t_nyq = ((alt_norm - 0.08) / 0.22).clamp(0.0, 1.0);
        let w_nyq = t_nyq * t_nyq * (3.0 - 2.0 * t_nyq);
        dr_t *= 1.0 - w_nyq;
        db_t *= 1.0 - w_nyq;
        rgb[0] = rgb[1] + (dr_c + (dr_t - dr_c) * w_fcs);
        rgb[2] = rgb[1] + (db_c + (db_t - db_c) * w_fcs);
    }

    // 2. 5x5 Contrast-Gated + Neutral-Bright-Gated Purple & Green LoCA (constant dot(rgb, cam_lum)!).
    let mut min5_y = 1e9f32;
    let mut max5_y = -1e9f32;
    let mut q_max = [0.0f32; 3];
    for oy in -2i32..=2 {
        let ny = (yi + oy).clamp(0, hm1) as usize;
        let row_s = &snap[ny * w..];
        for ox in -2i32..=2 {
            let nx = (xi + ox).clamp(0, wm1) as usize;
            let q = row_s[nx];
            let yq = cam_lum[0] * q[0] + cam_lum[1] * q[1] + cam_lum[2] * q[2];
            min5_y = min5_y.min(yq.max(0.0));
            if yq > max5_y {
                max5_y = yq;
                q_max = q;
            }
        }
    }
    let contrast = max5_y / min5_y.max(1e-4);
    let y_cur = cam_lum[0] * rgb[0] + cam_lum[1] * rgb[1] + cam_lum[2] * rgb[2];
    if contrast > 3.5 && max5_y > 0.12 && y_cur < max5_y * 0.85 {
        let q_hi = q_max[0].max(q_max[1]).max(q_max[2]);
        let q_lo = q_max[0].min(q_max[1]).min(q_max[2]);
        let q_chroma = (q_hi - q_lo) / max5_y.max(1e-4);
        let t_n = ((0.35 - q_chroma) / 0.15).clamp(0.0, 1.0);
        let w_neut = t_n * t_n * (3.0 - 2.0 * t_n);
        let t_b = ((max5_y - 0.12) / 0.18).clamp(0.0, 1.0);
        let w_bright = t_b * t_b * (3.0 - 2.0 * t_b);
        let w_base = w_neut * w_bright;
        if w_base > 1e-4 {
            let inv_lum_sum = 1.0 / (cam_lum[0] + cam_lum[1] + cam_lum[2]).max(1e-4);
            let p_exc = (rgb[0] - rgb[1]).min(rgb[2] - rgb[1]);
            if p_exc > 0.015 {
                let t_p = ((contrast - 3.5) / 2.5).clamp(0.0, 1.0);
                let w_cp = t_p * t_p * (3.0 - 2.0 * t_p) * w_base;
                let fringe_p = ((p_exc - 0.015) / (y_cur.max(0.05) + p_exc)).clamp(0.0, 1.0);
                let pull_p = (w_cp * fringe_p * 0.72).clamp(0.0, 0.72);
                let neut = y_cur * inv_lum_sum;
                rgb[0] += (neut - rgb[0]) * pull_p;
                rgb[1] += (neut - rgb[1]) * pull_p;
                rgb[2] += (neut - rgb[2]) * pull_p;
            }
            if contrast > 4.5 {
                let g_exc = rgb[1] - rgb[0].max(rgb[2]);
                if g_exc > 0.018 {
                    let y_c2 = cam_lum[0] * rgb[0] + cam_lum[1] * rgb[1] + cam_lum[2] * rgb[2];
                    let t_g = ((contrast - 4.5) / 3.0).clamp(0.0, 1.0);
                    let w_cg = t_g * t_g * (3.0 - 2.0 * t_g) * w_base;
                    let fringe_g = ((g_exc - 0.018) / (y_c2.max(0.05) + g_exc)).clamp(0.0, 1.0);
                    let pull_g = (w_cg * fringe_g * 0.65).clamp(0.0, 0.65);
                    let neut = y_c2 * inv_lum_sum;
                    rgb[0] += (neut - rgb[0]) * pull_g;
                    rgb[1] += (neut - rgb[1]) * pull_g;
                    rgb[2] += (neut - rgb[2]) * pull_g;
                }
            }
        }
    }
    rgb
}

/// Standalone lightweight `step=1` FCS + 5x5 contrast-gated Purple/Green LoCA pass (runs even when
/// `chroma_strength == 0 && luma_strength == 0`, e.g. ISO 50-170 daylight Bayer captures).
pub fn apply_fcs_and_loca_5x5_step(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
) {
    if width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if rgb.len() < w * h {
        return;
    }
    let snap = rgb.to_vec();
    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = apply_fcs_and_loca_pixel(&snap, w, h, x, y, snap[y * w + x], noise_s, noise_o, cam_lum);
        }
    });
}

/// Backwards-compatible wrapper (`fcs_loca_enable = false`) around `apply_atrous_vst_denoise_step_v2`.
#[allow(clippy::too_many_arguments)]
pub fn apply_atrous_vst_denoise_step_ex(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_gains: [f32; 3],
    chroma_var_mult: f32,
    chroma_var_boost: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
) {
    apply_atrous_vst_denoise_step_v2(
        rgb, width, height, noise_s, noise_o, wb_gains, chroma_var_mult, chroma_var_boost,
        chroma_strength, luma_strength, step, outlier_guard, wiener_floor, cam_lum,
        lsc_center_corner, false,
    );
}

/// Backwards-compatible wrapper (`chroma_var_boost = 1.0`) around `apply_atrous_vst_denoise_step_ex`.
#[allow(clippy::too_many_arguments)]
pub fn apply_atrous_vst_denoise_step(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_gains: [f32; 3],
    chroma_var_mult: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
) {
    apply_atrous_vst_denoise_step_ex(
        rgb, width, height, noise_s, noise_o, wb_gains, chroma_var_mult, 1.0, chroma_strength,
        luma_strength, step, outlier_guard, wiener_floor, cam_lum, lsc_center_corner,
    );
}

/// Chroma-only wrapper (`luma_strength = 0.0`) around `apply_atrous_vst_denoise_step`.
#[allow(clippy::too_many_arguments)]
pub fn apply_atrous_vst_chroma_step(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_gains: [f32; 3],
    chroma_var_mult: f32,
    chroma_strength: f32,
    step: i32,
    outlier_guard: bool,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
) {
    apply_atrous_vst_denoise_step(
        rgb, width, height, noise_s, noise_o, wb_gains, chroma_var_mult, chroma_strength, 0.0,
        step, outlier_guard, wiener_floor, cam_lum, lsc_center_corner,
    );
}

/// Pure-Chroma Edge-Aware Guided Bilateral Pyramid (CPU Golden Oracle matching `chroma_macro_pyr.wgsl` 1:1):
/// 1. `pyr_down`: `ds × ds` (`ds = 4` on 50MP SR2x, `ds = 2` on 12MP) block summary `(Y_mean, U_mean, V_mean, Y_range)`.
/// 2. `pyr_atrous` × 3 passes (`step = 1, 2, 4` on coarse grid): 9-tap B-spline bilateral chroma filter with
///    exact 2×2 `Σ_UV^-1` covariance (`chroma_noise_s/o`), tight luminance edge-stop (`luma_noise_s/o`), and
///    mixed-edge cell guard (`Y_range`). Covers `61×61 px` on 50MP (`31×31 px` on 12MP) macro chroma waves!
/// 3. `pyr_jbu`: Edge-aware Joint Bilateral Residual Upsampling + fused final `wiener_floor` shadow shrinkage.
///    Mathematically preserves exact full-res luminance `Y` (`0.0` drift), zero color bleed, zero saturation loss!
#[allow(clippy::too_many_arguments)]
pub fn apply_chroma_macro_pyramid(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    ds: u32,
    luma_noise_s: f32,
    luma_noise_o: f32,
    chroma_noise_s: f32,
    chroma_noise_o: f32,
    wb_gains: [f32; 3],
    chroma_strength: f32,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
) {
    apply_chroma_macro_pyramid_localized(
        rgb, width, height, ds, luma_noise_s, luma_noise_o, chroma_noise_s, chroma_noise_o,
        wb_gains, chroma_strength, wiener_floor, cam_lum, lsc_center_corner, 0.0,
    );
}

/// Shadow-localized variant of `apply_chroma_macro_pyramid`:
/// When `shadow_knee_y > 0.0` (shadow-only activation on low-ISO lifted SINGLE shots), multiplies
/// the JBU chroma blend by `w_sh = 1 - smoothstep(0.55 * knee, 1.45 * knee, max(y0, 0))` so bright
/// and midtone regions retain exact `0.000` chroma delta! When `<= 0.0`, identical to full-frame macro.
#[allow(clippy::too_many_arguments)]
pub fn apply_chroma_macro_pyramid_localized(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    ds: u32,
    luma_noise_s: f32,
    luma_noise_o: f32,
    chroma_noise_s: f32,
    chroma_noise_o: f32,
    wb_gains: [f32; 3],
    chroma_strength: f32,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
    shadow_knee_y: f32,
) {
    apply_chroma_macro_pyramid_localized_v2(
        rgb, width, height, ds, luma_noise_s, luma_noise_o, chroma_noise_s, chroma_noise_o,
        wb_gains, chroma_strength, wiener_floor, cam_lum, lsc_center_corner, shadow_knee_y, 1.0,
    );
}

/// Extended localized macro chroma pyramid with explicit coarse `octave_decay_scale`
/// (matching `ChromaPyrUniform.lsc_wb_decay.w` on GPU 1:1).
#[allow(clippy::too_many_arguments)]
pub fn apply_chroma_macro_pyramid_localized_v2(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    ds: u32,
    luma_noise_s: f32,
    luma_noise_o: f32,
    chroma_noise_s: f32,
    chroma_noise_o: f32,
    wb_gains: [f32; 3],
    chroma_strength: f32,
    wiener_floor: f32,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
    shadow_knee_y: f32,
    octave_decay_scale: f32,
) {
    let cs_base = chroma_strength.clamp(0.0, 1.0);
    if cs_base <= 1e-4 || width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if rgb.len() < w * h {
        return;
    }
    let ds = if ds >= 4 { 4usize } else { 2usize };
    let cw = w.div_ceil(ds);
    let ch = h.div_ceil(ds);
    let lum_r = cam_lum[0];
    let lum_g = cam_lum[1];
    let lum_b = cam_lum[2];
    let inv_wg = 1.0 / lum_g.max(1e-4);
    let wr2 = lum_r * lum_r;
    let wg2 = lum_g * lum_g;
    let wb2 = lum_b * lum_b;
    let om_wr = 1.0 - lum_r;
    let om_wb = 1.0 - lum_b;
    let om_wr2 = om_wr * om_wr;
    let om_wb2 = om_wb * om_wb;
    let wr_g = wb_gains[0].max(0.5);
    let wb_g = wb_gains[2].max(0.5);
    let y_shot_scale = (wr2 * wr_g + wg2 + wb2 * wb_g) * 1.35;
    let y_read_scale = (wr2 * wr_g * wr_g + wg2 + wb2 * wb_g * wb_g) * 1.35;
    let cx_f = (width.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (height.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let g_center = lsc_center_corner[0].max(0.5);
    let g_corner = lsc_center_corner[1].max(g_center);

    // Stage 1: ds x ds block downsample -> (Y_mean, U_mean, V_mean, Y_range)
    let inv_n = 1.0 / (ds * ds) as f32;
    let mut pyr_orig = vec![[0.0f32; 4]; cw * ch];
    pyr_orig.par_chunks_mut(cw).enumerate().for_each(|(cy, row)| {
        let by0 = cy * ds;
        for cx in 0..cw {
            let bx0 = cx * ds;
            let mut sum_y = 0.0f32;
            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut y_min = 1e9f32;
            let mut y_max = -1e9f32;
            for dy in 0..ds {
                let py = (by0 + dy).min(h - 1);
                let roff = py * w;
                for dx in 0..ds {
                    let px = (bx0 + dx).min(w - 1);
                    let p = rgb[roff + px];
                    let yv = lum_r * p[0] + lum_g * p[1] + lum_b * p[2];
                    sum_y += yv;
                    sum_u += p[0] - yv;
                    sum_v += p[2] - yv;
                    if yv < y_min { y_min = yv; }
                    if yv > y_max { y_max = yv; }
                }
            }
            row[cx] = [
                (sum_y * inv_n).clamp(-1.0, 65000.0),
                (sum_u * inv_n).clamp(-65000.0, 65000.0),
                (sum_v * inv_n).clamp(-65000.0, 65000.0),
                (y_max - y_min).clamp(0.0, 65000.0),
            ];
        }
    });

    // Stage 2: 3 coarse octaves (step = 1, 2, 4) of pure-chroma 9-tap B-spline bilateral filtering
    let mut pyr_a = pyr_orig.clone();
    let mut pyr_b = vec![[0.0f32; 4]; cw * ch];
    let inv_ds = 1.0 / ds as f32;
    let f_half = (ds - 1) as f32 * 0.5;
    const BSPLINE: [[f32; 3]; 3] = [
        [1.0, 2.0, 1.0],
        [2.0, 4.0, 2.0],
        [1.0, 2.0, 1.0],
    ];
    let stages: [(i32, f32, f32); 3] = [
        (1, 5.2, 0.98),
        (2, 4.4, 0.95),
        (4, 3.8, 0.92),
    ];
    let cs_pyr_base = (cs_base * 1.04).clamp(0.0, 1.0);
    for (idx, &(st, c_mult, cs_mul)) in stages.iter().enumerate() {
        let (src_p, dst_p): (&[[f32; 4]], &mut [[f32; 4]]) = if idx % 2 == 0 {
            (&pyr_a, &mut pyr_b)
        } else {
            (&pyr_b, &mut pyr_a)
        };
        let cs = (cs_pyr_base * cs_mul).clamp(0.0, 1.0);
        let s_oct = macro_pyr_octave_decay(st, ds as u32) * octave_decay_scale.clamp(0.5, 2.0);
        let c_scale = (2.0 * c_mult).max(0.5);
        dst_p.par_chunks_mut(cw).enumerate().for_each(|(cy, row)| {
            let yg = (cy * ds) as f32 + f_half;
            let dy_c = yg - cy_f;
            for cx in 0..cw {
                let c0 = src_p[cy * cw + cx];
                let (y0, u0, v0, yr0) = (c0[0], c0[1], c0[2], c0[3]);
                let xg = (cx * ds) as f32 + f_half;
                let dx_c = xg - cx_f;
                let r2 = ((dx_c * dx_c + dy_c * dy_c) * inv_r2_max).clamp(0.0, 1.0);
                let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
                let lsc2 = lsc_est * lsc_est;

                let r0_p = (y0 + u0).max(0.0);
                let g0_p = (y0 - (lum_r * u0 + lum_b * v0) * inv_wg).max(0.0);
                let b0_p = (y0 + v0).max(0.0);
                let var_r = (lsc_est * wr_g * chroma_noise_s * r0_p + lsc2 * (wr_g * wr_g) * chroma_noise_o).max(1e-7);
                let var_g = (lsc_est * chroma_noise_s * g0_p + lsc2 * chroma_noise_o).max(1e-7);
                let var_b = (lsc_est * wb_g * chroma_noise_s * b0_p + lsc2 * (wb_g * wb_g) * chroma_noise_o).max(1e-7);
                let var_u = (om_wr2 * var_r + wg2 * var_g + wb2 * var_b).max(1e-8) * s_oct;
                let var_v = (wr2 * var_r + wg2 * var_g + om_wb2 * var_b).max(1e-8) * s_oct;
                let cov_uv = (-lum_r * om_wr * var_r + wg2 * var_g - lum_b * om_wb * var_b) * s_oct;
                let su = (var_u * c_scale + 1.0e-6).max(1e-6);
                let sv = (var_v * c_scale + 1.0e-6).max(1e-6);
                let sc = cov_uv * c_scale;
                let det_s = (su * sv - sc * sc).max(su * sv * 0.15).max(1e-12);
                let inv_det_s = 1.0 / det_s;
                let i00 = sv * inv_det_s;
                let i11 = su * inv_det_s;
                let i01 = -sc * inv_det_s;

                let alpha_y = lsc_est * luma_noise_s * y_shot_scale * inv_ds;
                let sig2_y = lsc2 * luma_noise_o * y_read_scale * inv_ds;
                let s_adj = sig2_y + 0.375 * alpha_y * alpha_y;
                let v0_y = (alpha_y * y0.max(0.0) + s_adj).max(1e-7);

                let mut sum_u = 4.0 * u0;
                let mut sum_v = 4.0 * v0;
                let mut wsum = 4.0f32;
                for oy in -1i32..=1 {
                    let ny = (cy as i32 + oy * st).clamp(0, ch as i32 - 1) as usize;
                    for ox in -1i32..=1 {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let nx = (cx as i32 + ox * st).clamp(0, cw as i32 - 1) as usize;
                        let q = src_p[ny * cw + nx];
                        let yq = q[0];
                        let vq_y = (alpha_y * yq.max(0.0) + s_adj).max(1e-7);
                        let dy = yq - y0;
                        let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * v0_y.min(vq_y);
                        let e_y = (dy * dy) / (2.0 * (7.0 * var_y_pair + 1.0e-6).max(1e-6));
                        let drng = (q[3] - yr0).max(0.0);
                        let e_mix = (drng * drng) / (2.0 * (18.0 * var_y_pair + 4.0e-5).max(1e-5));
                        let du = q[1] - u0;
                        let dv = q[2] - v0;
                        let e_c = (i00 * du * du + 2.0 * i01 * du * dv + i11 * dv * dv).max(0.0);
                        let e = e_y + e_mix + e_c;
                        let tc = 1.0 + e * (0.5 + 0.125 * e);
                        let wc = BSPLINE[(oy + 1) as usize][(ox + 1) as usize] / (tc * tc);
                        sum_u += wc * q[1];
                        sum_v += wc * q[2];
                        wsum += wc;
                    }
                }
                let u_f = u0 + (sum_u / wsum.max(1e-6) - u0) * cs;
                let v_f = v0 + (sum_v / wsum.max(1e-6) - v0) * cs;
                row[cx] = [
                    y0,
                    u_f.clamp(-65000.0, 65000.0),
                    v_f.clamp(-65000.0, 65000.0),
                    yr0,
                ];
            }
        });
    }
    // 3 stages (idx 0, 1, 2): final denoised pyramid is in `pyr_b`!
    let pyr_den = &pyr_b;

    // Stage 3: Full-res Edge-Aware Joint Bilateral Residual Upsampling (JBU) + fused final Wiener shadow floor
    let f_ds = ds as f32;
    let wiener_oct = 0.022f32;
    let cw_m1 = cw as i32 - 1;
    let ch_m1 = ch as i32 - 1;
    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy_c = y as f32 - cy_f;
        let fy = (y as f32 - f_half) / f_ds;
        let cy0 = fy.floor() as i32;
        let ty = fy - cy0 as f32;
        for x in 0..w {
            let p0 = row[x];
            let y0 = lum_r * p0[0] + lum_g * p0[1] + lum_b * p0[2];
            let u0 = p0[0] - y0;
            let v0 = p0[2] - y0;

            let dx_c = x as f32 - cx_f;
            let r2 = ((dx_c * dx_c + dy_c * dy_c) * inv_r2_max).clamp(0.0, 1.0);
            let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
            let lsc2 = lsc_est * lsc_est;

            let var_y_hi = (lsc_est * luma_noise_s * y_shot_scale * y0.max(0.0)
                + lsc2 * luma_noise_o * y_read_scale)
                .max(1e-7);
            let var_r = (lsc_est * wr_g * chroma_noise_s * p0[0].max(0.0) + lsc2 * (wr_g * wr_g) * chroma_noise_o).max(1e-7);
            let var_g = (lsc_est * chroma_noise_s * p0[1].max(0.0) + lsc2 * chroma_noise_o).max(1e-7);
            let var_b = (lsc_est * wb_g * chroma_noise_s * p0[2].max(0.0) + lsc2 * (wb_g * wb_g) * chroma_noise_o).max(1e-7);
            let var_u_raw = (om_wr2 * var_r + wg2 * var_g + wb2 * var_b).max(1e-8);
            let var_v_raw = (wr2 * var_r + wg2 * var_g + om_wb2 * var_b).max(1e-8);
            let cov_uv_raw = -lum_r * om_wr * var_r + wg2 * var_g - lum_b * om_wb * var_b;

            let c_scale_jbu = 6.0f32;
            let su = (var_u_raw * c_scale_jbu + 2.0e-6).max(1e-6);
            let sv = (var_v_raw * c_scale_jbu + 2.0e-6).max(1e-6);
            let sc = cov_uv_raw * c_scale_jbu;
            let det_s = (su * sv - sc * sc).max(su * sv * 0.15).max(1e-12);
            let inv_det_s = 1.0 / det_s;
            let i00 = sv * inv_det_s;
            let i11 = su * inv_det_s;
            let i01 = -sc * inv_det_s;

            let fx = (x as f32 - f_half) / f_ds;
            let cx0 = fx.floor() as i32;
            let tx = fx - cx0 as f32;

            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut wsum = 0.0f32;
            let mut wsum_flat = 0.0f32;
            for iy in 0..=1i32 {
                let wy = if iy == 1 { ty } else { 1.0 - ty };
                let cy_t = (cy0 + iy).clamp(0, ch_m1) as usize;
                let row_c = cy_t * cw;
                for ix in 0..=1i32 {
                    let wx = if ix == 1 { tx } else { 1.0 - tx };
                    let cx_t = (cx0 + ix).clamp(0, cw_m1) as usize;
                    let c_idx = row_c + cx_t;
                    let orig_c = pyr_orig[c_idx];
                    let den_c = pyr_den[c_idx];
                    let w_sp = wx * wy;
                    // Floor w_flat at 1e-3 (1000:1 flat-vs-edge preference) so 3.5-stop HDR speculars
                    // (Y_range = 10..30+) never underflow wsum_flat / break partition-of-unity!
                    let w_flat = (1.0 / (1.0 + (orig_c[3] * orig_c[3]) / (16.0 * var_y_hi + 1.0e-4).max(1e-5))).max(1e-3);
                    let wf = w_sp * w_flat;
                    wsum_flat += wf;
                    let dy = orig_c[0] - y0;
                    let e_y = (dy * dy) / (2.0 * (10.0 * var_y_hi + 2.0e-6).max(1e-6));
                    let duo = orig_c[1] - u0;
                    let dvo = orig_c[2] - v0;
                    let e_c = (i00 * duo * duo + 2.0 * i01 * duo * dvo + i11 * dvo * dvo).max(0.0);
                    let e = e_y + e_c;
                    let t = 1.0 + e * (0.5 + 0.125 * e);
                    let w_tap = wf / (t * t);
                    sum_u += w_tap * den_c[1];
                    sum_v += w_tap * den_c[2];
                    wsum += w_tap;
                }
            }
            let has_w = wsum > 1e-12 && wsum_flat > 1e-12;
            let avg_aff = if has_w { wsum / wsum_flat } else { 0.0 };
            // `pyr_atrous` already blended with `chroma_strength`; ramp JBU blend smoothly to 1.0 by `cs >= 0.5`
            // so `cs_base` is never double-damped while preserving continuous identity as `cs_base -> 0`.
            let jbu_s = (cs_base * 2.0).clamp(0.0, 1.0);
            let w_sh_loc = if shadow_knee_y > 1e-4 {
                let t_sh = ((y0.max(0.0) - shadow_knee_y * 0.55) / (shadow_knee_y * 0.90).max(1e-4)).clamp(0.0, 1.0);
                1.0 - t_sh * t_sh * (3.0 - 2.0 * t_sh)
            } else {
                1.0
            };
            let conf = (avg_aff * 2.5).clamp(0.0, 1.0) * jbu_s * w_sh_loc;
            let u_jbu = if has_w { sum_u / wsum } else { u0 };
            let v_jbu = if has_w { sum_v / wsum } else { v0 };
            let mut u_f = u0 + (u_jbu - u0) * conf;
            let mut v_f = v0 + (v_jbu - v0) * conf;

            if wiener_floor > 1e-4 {
                let r_f = y0 + u_f;
                let g_f = y0 - (lum_r * u_f + lum_b * v_f) * inv_wg;
                let b_f = y0 + v_f;
                let (max_c, var_max_c) = if r_f >= g_f && r_f >= b_f {
                    (r_f.max(0.0), var_r)
                } else if b_f >= g_f {
                    (b_f.max(0.0), var_b)
                } else {
                    (g_f.max(0.0), var_g)
                };
                let sh_snr2 = (max_c * max_c) / (9.0 * var_max_c * wiener_oct).max(1e-8);
                let floor_w = 1.0 / (1.0 + sh_snr2 * sh_snr2);
                let wu = (var_u_raw * wiener_oct).max(1e-8);
                let wv = (var_v_raw * wiener_oct).max(1e-8);
                let wc_uv = cov_uv_raw * wiener_oct;
                let wdet = (wu * wv - wc_uv * wc_uv).max(wu * wv * 0.15).max(1e-14);
                let c2_norm = ((wv * u_f * u_f - 2.0 * wc_uv * u_f * v_f + wu * v_f * v_f) / wdet).max(0.0);
                let wiener_k = c2_norm / (c2_norm + 1.2 * wiener_floor);
                let w_gain = 1.0 + (wiener_k - 1.0) * (floor_w * cs_base);
                u_f *= w_gain;
                v_f *= w_gain;
            }

            let g_new = y0 - (lum_r * u_f + lum_b * v_f) * inv_wg;
            row[x] = [y0 + u_f, g_new, y0 + v_f];
        }
    });
}

/// One dilated 5x5 pass of signal-dependent post-WB/post-LSC opponent-chroma (`Co=R-G, Cg=B-G`)
/// + edge-preserving luminance bilateral denoising (legacy helper retained for API compatibility).
#[allow(clippy::too_many_arguments)]
pub fn apply_bilateral_chroma_luma_denoise_step_ex(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_shot: f32,
    wb_read: f32,
    chroma_var_mult: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
    cam_lum: [f32; 3],
    lsc_center_corner: [f32; 2],
) {
    let cs = chroma_strength.clamp(0.0, 1.0);
    let ls = luma_strength.clamp(0.0, 1.0);
    if (cs <= 1e-4 && ls <= 1e-4) || width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if rgb.len() < w * h {
        return;
    }
    let st = step.max(1);
    let wb_s = wb_shot.max(1.0);
    let wb_r = wb_read.max(1.0);
    let c_mult = chroma_var_mult.max(0.25);
    let yl_mult = match st {
        1 => 9.0f32,
        2 => 7.0f32,
        _ => 6.0f32,
    };
    let snap = rgb.to_vec();
    let lum_r = cam_lum[0];
    let lum_g = cam_lum[1];
    let lum_b = cam_lum[2];
    let cx = (width.saturating_sub(1)) as f32 * 0.5;
    let cy = (height.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx * cx + cy * cy).max(1.0);
    let g_center = lsc_center_corner[0].max(0.5);
    let g_corner = lsc_center_corner[1].max(g_center);

    rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy_c = y as f32 - cy;
        for x in 0..w {
            let p0 = snap[y * w + x];
            let y0 = lum_r * p0[0] + lum_g * p0[1] + lum_b * p0[2];
            let co0 = p0[0] - p0[1];
            let cg0 = p0[2] - p0[1];

            let (co_ref, cg_ref) = if outlier_guard && cs > 1e-4 {
                let mut co_min1 = 1e9f32;
                let mut co_min2 = 1e9f32;
                let mut co_max1 = -1e9f32;
                let mut co_max2 = -1e9f32;
                let mut cg_min1 = 1e9f32;
                let mut cg_min2 = 1e9f32;
                let mut cg_max1 = -1e9f32;
                let mut cg_max2 = -1e9f32;
                for dy in -1i32..=1 {
                    let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let q = snap[ny * w + nx];
                        let qco = q[0] - q[1];
                        let qcg = q[2] - q[1];
                        if qco < co_min1 {
                            co_min2 = co_min1;
                            co_min1 = qco;
                        } else if qco < co_min2 {
                            co_min2 = qco;
                        }
                        if qco > co_max1 {
                            co_max2 = co_max1;
                            co_max1 = qco;
                        } else if qco > co_max2 {
                            co_max2 = qco;
                        }
                        if qcg < cg_min1 {
                            cg_min2 = cg_min1;
                            cg_min1 = qcg;
                        } else if qcg < cg_min2 {
                            cg_min2 = qcg;
                        }
                        if qcg > cg_max1 {
                            cg_max2 = cg_max1;
                            cg_max1 = qcg;
                        } else if qcg > cg_max2 {
                            cg_max2 = qcg;
                        }
                    }
                }
                (co0.clamp(co_min2, co_max2), cg0.clamp(cg_min2, cg_max2))
            } else {
                (co0, cg0)
            };

            let dx_c = x as f32 - cx;
            let r2 = ((dx_c * dx_c + dy_c * dy_c) * inv_r2_max).clamp(0.0, 1.0);
            let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
            let lsc2 = lsc_est * lsc_est;
            let var_y = (lsc_est * noise_s * y0.max(0.0) + lsc2 * noise_o).max(1e-6);
            let var_c = (lsc_est * wb_s * noise_s * y0.max(0.0) + lsc2 * wb_r * noise_o).max(1e-6);
            let inv_2yl = 1.0 / (2.0 * (yl_mult * var_y + 8.0e-5).max(1e-6));
            let inv_2yc = 1.0 / (2.0 * (c_mult * var_c + 2.5e-4).max(1e-6));
            let inv_2yl_luma = 1.0 / (2.0 * (3.5 * var_y + 4.0e-5).max(1e-6));

            let mut sum_co = 0.0f32;
            let mut sum_cg = 0.0f32;
            let mut wsum_c = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut wsum_y = 0.0f32;
            for dy in -2i32..=2 {
                let ny = (y as i32 + dy * st).clamp(0, h as i32 - 1) as usize;
                for dx in -2i32..=2 {
                    let nx = (x as i32 + dx * st).clamp(0, w as i32 - 1) as usize;
                    let q = snap[ny * w + nx];
                    let yq = lum_r * q[0] + lum_g * q[1] + lum_b * q[2];
                    let coq = q[0] - q[1];
                    let cgq = q[2] - q[1];
                    let d2 = (dx * dx + dy * dy) as f32;
                    let dyl = yq - y0;
                    let dco = coq - co_ref;
                    let dcg = cgq - cg_ref;
                    if cs > 1e-4 {
                        let wc = (-d2 / 5.5).exp()
                            * (-(dyl * dyl) * inv_2yl).exp()
                            * (-(dco * dco + dcg * dcg) * inv_2yc).exp();
                        sum_co += wc * coq;
                        sum_cg += wc * cgq;
                        wsum_c += wc;
                    }
                    if ls > 1e-4 {
                        let wy = (-d2 / 3.5).exp() * (-(dyl * dyl) * inv_2yl_luma).exp();
                        sum_y += wy * yq;
                        wsum_y += wy;
                    }
                }
            }
            let co_f = if cs > 1e-4 {
                co0 + (sum_co / wsum_c.max(1e-6) - co0) * cs
            } else {
                co0
            };
            let cg_f = if cs > 1e-4 {
                cg0 + (sum_cg / wsum_c.max(1e-6) - cg0) * cs
            } else {
                cg0
            };
            let y_f = if ls > 1e-4 {
                y0 + (sum_y / wsum_y.max(1e-6) - y0) * ls
            } else {
                y0
            };
            let g_new = y_f - lum_r * co_f - lum_b * cg_f;
            let r_new = g_new + co_f;
            let b_new = g_new + cg_f;
            row[x] = [r_new.max(0.0), g_new.max(0.0), b_new.max(0.0)];
        }
    });
}

/// Backwards-compatible wrapper with default Display P3 luminance weights and unit LSC.
#[allow(clippy::too_many_arguments)]
pub fn apply_bilateral_chroma_luma_denoise_step(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_s: f32,
    noise_o: f32,
    wb_shot: f32,
    wb_read: f32,
    chroma_var_mult: f32,
    chroma_strength: f32,
    luma_strength: f32,
    step: i32,
    outlier_guard: bool,
) {
    apply_bilateral_chroma_luma_denoise_step_ex(
        rgb,
        width,
        height,
        noise_s,
        noise_o,
        wb_shot,
        wb_read,
        chroma_var_mult,
        chroma_strength,
        luma_strength,
        step,
        outlier_guard,
        [0.22897, 0.69174, 0.07929],
        [1.0, 1.0],
    );
}

/// 5x5 luminance-preserving bilateral opponent-chroma `(Co = R-G, Cg = B-G)` denoiser.
/// Kept as a clean convenience wrapper for chroma-only tests & tools.
pub fn apply_bilateral_chroma_denoise(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    noise_var: f32,
    strength: f32,
) {
    apply_bilateral_chroma_luma_denoise_step(
        rgb, width, height, 0.0, noise_var, 4.0, 6.0, 4.5, strength, 0.0, 1, true,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::burst_merge::TileShift;
    use cam_core::RawFormat;
    use cam_fixtures::default_radiometry;

    #[test]
    fn bilateral_chroma_denoise_kills_color_speckles_preserving_luma() {
        let (w, h) = (32u32, 32u32);
        let mut img = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
        let lum = |p: [f32; 3]| 0.22897 * p[0] + 0.69174 * p[1] + 0.07929 * p[2];
        let mut lum_before = vec![0.0f32; (w * h) as usize];
        let mut var_before = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let s = if ((x + y) & 1) == 0 { 0.06f32 } else { -0.06f32 };
                // Zero-luminance red/blue opponent chroma noise
                let r = 0.25 + s * 0.69;
                let b = 0.25 + s * 0.69;
                let g = 0.25 - s * (0.22897 + 0.07929) * 0.69 / 0.69174;
                let p = [r, g, b];
                let i = (y * w + x) as usize;
                img[i] = p;
                lum_before[i] = lum(p);
                var_before += (p[0] - p[1]).powi(2) + (p[2] - p[1]).powi(2);
            }
        }
        apply_bilateral_chroma_denoise(&mut img, w, h, 2.0e-3, 1.0);
        let mut var_after = 0.0f32;
        let mut max_dl = 0.0f32;
        for i in 0..(w * h) as usize {
            var_after += (img[i][0] - img[i][1]).powi(2) + (img[i][2] - img[i][1]).powi(2);
            max_dl = max_dl.max((lum(img[i]) - lum_before[i]).abs());
        }
        assert!(
            var_after < var_before * 0.4,
            "chroma variance not suppressed enough: {var_before:.4} -> {var_after:.4}"
        );
        assert!(max_dl < 1e-4, "luminance drifted by {max_dl}");
    }

    #[test]
    fn atrous_vst_chroma_kills_macro_blotches_with_zero_luma_drift() {
        let (w, h) = (64u32, 64u32);
        let cam_lum = [0.22897f32, 0.69174, 0.07929];
        let lum = |p: [f32; 3]| cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2];
        let inv_wg = 1.0 / cam_lum[1];
        let mut blotch = vec![[0.12f32, 0.12, 0.12]; (w * h) as usize];
        let mut lum_before = vec![0.0f32; (w * h) as usize];
        let mut vb = 0.0f32;
        // 8x8 macro purple/green chroma blotches + crisp monochrome luminance grain (must stay intact!)
        for y in 0..h {
            for x in 0..w {
                let grain = if ((x * 7 + y * 13) & 1) == 0 { 0.020f32 } else { -0.020f32 };
                let s = if (((x / 4) + (y / 4)) & 1) == 0 { 0.045f32 } else { -0.045f32 };
                let yv = 0.12 + grain;
                let u = s;
                let v = s;
                let p = [yv + u, yv - (cam_lum[0] * u + cam_lum[2] * v) * inv_wg, yv + v];
                let i = (y * w + x) as usize;
                blotch[i] = p;
                lum_before[i] = lum(p);
                vb += (p[0] - yv).powi(2) + (p[2] - yv).powi(2);
            }
        }
        let wb = [1.85f32, 1.0, 1.65];
        apply_atrous_vst_chroma_step(&mut blotch, w, h, 8e-4, 2e-4, wb, 11.0, 0.99, 1, true, 0.0, cam_lum, [1.0, 1.25]);
        apply_atrous_vst_chroma_step(&mut blotch, w, h, 8e-4, 2e-4, wb, 11.0, 0.97, 2, false, 0.0, cam_lum, [1.0, 1.25]);
        apply_atrous_vst_chroma_step(&mut blotch, w, h, 8e-4, 2e-4, wb, 11.0, 0.94, 4, false, 0.0, cam_lum, [1.0, 1.25]);
        apply_atrous_vst_chroma_step(&mut blotch, w, h, 8e-4, 2e-4, wb, 11.0, 0.91, 8, false, 0.85, cam_lum, [1.0, 1.25]);

        let mut va = 0.0f32;
        let mut max_dl = 0.0f32;
        for i in 0..(w * h) as usize {
            let yv = lum(blotch[i]);
            va += (blotch[i][0] - yv).powi(2) + (blotch[i][2] - yv).powi(2);
            max_dl = max_dl.max((yv - lum_before[i]).abs());
        }
        let drop_db = 10.0 * (vb / va.max(1e-12)).log10();
        assert!(drop_db > 14.0, "expected >14 dB macro chroma suppression, got {drop_db:.2} dB ({vb:.4} -> {va:.4})");
        assert!(max_dl < 1e-5, "luminance grain drifted by {max_dl:.7}");

        // Equiluminant real red/gray sharp edge MUST survive > 90%!
        let mut cedge = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
        for y in 0..h {
            for x in (w / 2)..w {
                let u = 0.42f32;
                let v = -0.08f32;
                cedge[(y * w + x) as usize] = [0.25 + u, 0.25 - (cam_lum[0] * u + cam_lum[2] * v) * inv_wg, 0.25 + v];
            }
        }
        let u_edge_before = cedge[(32 * w + 32) as usize][0] - lum(cedge[(32 * w + 32) as usize]);
        apply_atrous_vst_chroma_step(&mut cedge, w, h, 8e-4, 2e-4, wb, 18.0, 0.99, 1, true, 0.0, cam_lum, [1.0, 1.0]);
        apply_atrous_vst_chroma_step(&mut cedge, w, h, 8e-4, 2e-4, wb, 12.0, 0.97, 2, false, 0.0, cam_lum, [1.0, 1.0]);
        let u_edge_after = cedge[(32 * w + 32) as usize][0] - lum(cedge[(32 * w + 32) as usize]);
        assert!(
            u_edge_after > u_edge_before * 0.90,
            "equiluminant red edge bled: {u_edge_before:.3} -> {u_edge_after:.3}"
        );

        // Deep shadow read-noise floor converges toward pure monochrome while dark saturated blue neon survives!
        let mut floor_img = vec![[0.012f32, 0.004, 0.012]; (w * h) as usize];
        for y in 0..16 {
            for x in 0..16 {
                floor_img[(y * w + x) as usize] = [0.002, 0.005, 0.085];
            }
        }
        apply_atrous_vst_chroma_step(&mut floor_img, w, h, 6e-4, 2e-4, wb, 8.0, 0.95, 4, false, 0.9, cam_lum, [1.0, 1.0]);
        let sh_px = floor_img[(48 * w + 48) as usize];
        let sh_y = lum(sh_px);
        let sh_chroma = (sh_px[0] - sh_y).abs() + (sh_px[2] - sh_y).abs();
        assert!(sh_chroma < 0.010, "shadow magenta fog not shrunk: {sh_px:?}");
        let neon_px = floor_img[(8 * w + 8) as usize];
        assert!(neon_px[2] > 0.075, "saturated dark blue neon crushed by Wiener floor: {neon_px:?}");
    }

    #[test]
    fn multiscale_denoise_kills_macro_chroma_blotches_and_preserves_edges() {
        let (w, h) = (48u32, 48u32);
        let mut blotch = vec![[0.20f32, 0.20, 0.20]; (w * h) as usize];
        let mut vb = 0.0f32;
        // 4x4 macro purple/green chroma blotches
        for y in 0..h {
            for x in 0..w {
                let s = if (((x / 2) + (y / 2)) & 1) == 0 { 0.05f32 } else { -0.05f32 };
                let p = [0.20 + s, 0.20 - s * 0.44, 0.20 + s];
                blotch[(y * w + x) as usize] = p;
                vb += (p[0] - p[1]).powi(2) + (p[2] - p[1]).powi(2);
            }
        }
        apply_bilateral_chroma_luma_denoise_step(&mut blotch, w, h, 8e-4, 2e-4, 8.0, 16.0, 4.5, 0.96, 0.0, 1, true);
        apply_bilateral_chroma_luma_denoise_step(&mut blotch, w, h, 8e-4, 2e-4, 8.0, 16.0, 2.2, 0.94, 0.0, 2, false);
        apply_bilateral_chroma_luma_denoise_step(&mut blotch, w, h, 8e-4, 2e-4, 8.0, 16.0, 1.2, 0.90, 0.0, 4, false);
        let va: f32 = blotch.iter().map(|p| (p[0] - p[1]).powi(2) + (p[2] - p[1]).powi(2)).sum();
        assert!(va < vb * 0.15, "macro chroma blotch not suppressed: {vb:.4} -> {va:.4}");

        // Sharp step edge with fine luminance noise
        let mut edge = vec![[0.15f32, 0.15, 0.15]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let base = if x >= w / 2 { 0.75f32 } else { 0.15f32 };
                let n = if ((x + y) & 1) == 0 { 0.025f32 } else { -0.025f32 };
                let v = base + n;
                edge[(y * w + x) as usize] = [v, v, v];
            }
        }
        let step_before = (edge[(24 * w + 24) as usize][1] - edge[(24 * w + 23) as usize][1]).abs();
        apply_bilateral_chroma_luma_denoise_step(&mut edge, w, h, 1.5e-3, 4e-4, 8.0, 12.0, 4.5, 0.0, 0.75, 1, false);
        let step_after = (edge[(24 * w + 24) as usize][1] - edge[(24 * w + 23) as usize][1]).abs();
        assert!(step_after > step_before * 0.85, "edge softened: {step_before:.3} -> {step_after:.3}");
        let edge_ref = &edge;
        let flat_var: f32 = (4..18)
            .flat_map(|y| (4..18).map(move |x| (edge_ref[(y * w + x) as usize][1] - 0.15).powi(2)))
            .sum::<f32>()
            / (14 * 14) as f32;
        assert!(flat_var < 0.025 * 0.025 * 0.35, "luma noise not suppressed: var={flat_var:.6}");
    }

    #[test]
    fn airy_psf_and_deconvolution_sharpens_edge_without_explosion() {
        let (k, sigma) = build_airy_psf_5x5(3.0, 1.28);
        assert!(sigma > 0.5 && sigma < 1.2, "unexpected 5x JN5 sigma={sigma}");
        let sum: f32 = k.iter().flatten().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        let (w, h) = (32u32, 32u32);
        let mut img = vec![[0.1f32, 0.1, 0.1]; (w * h) as usize];
        for y in 0..h {
            for x in 16..w {
                img[(y * w + x) as usize] = [0.8, 0.8, 0.8];
            }
        }
        // Soften with 7x7 Airy PSF first
        let (_, w1d, _) = build_airy_psf_7x7(3.0, 1.28);
        let y_only: Vec<f32> = img.iter().map(|p| p[1]).collect();
        let blur = convolve_7x7_sep(&y_only, w as usize, h as usize, &w1d);
        for i in 0..img.len() {
            img[i] = [blur[i], blur[i], blur[i]];
        }
        let grad_before = (img[(16 * w + 16) as usize][1] - img[(16 * w + 15) as usize][1]).abs();
        apply_psf_deconvolution(&mut img, w, h, 3.0, 1.28, 1e-5, 0.7);
        let grad_after = (img[(16 * w + 16) as usize][1] - img[(16 * w + 15) as usize][1]).abs();
        assert!(grad_after > grad_before, "PSF deconv failed to sharpen: {grad_before} -> {grad_after}");
        assert!(img.iter().all(|p| p[0].is_finite() && p[0] <= 1.5));
    }

    #[test]
    fn super_res_2x_doubles_dimensions_cleanly() {
        let (w, h) = (24u32, 24u32);
        let rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        let b: Vec<u16> = (0..(w * h))
            .map(|i| {
                let x = i % w;
                let y = i / w;
                if (x + y) % 4 < 2 { 300 } else { 700 }
            })
            .collect();
        let frames = vec![BurstFrame { bayer_u16: &b, rad: &rad }, BurstFrame { bayer_u16: &b, rad: &rad }];
        let field = TileShiftField { cols: 1, rows: 1, tile_px: 32, shifts: vec![TileShift::default()] };
        let (sr, sw, sh) = super_res_gather_2x(&frames, &[field.clone(), field], 0);
        assert_eq!((sw, sh), (48, 48));
        assert_eq!(sr.len(), 48 * 48);
        assert!(sr.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    }

    #[test]
    fn sr2x_applies_lsc_and_preserves_saturated_red_without_false_ghost_rejection() {
        let (w, h) = (24u32, 24u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.ceiling_cfa = [1023.0; 4];
        rad.as_shot_neutral = [1.0, 1.0, 1.0];
        rad.lsc_grid_dims = [2, 2];
        // Corner at (0,0) has 2.0x LSC gain; opposite corner (1,1) has 1.0x gain.
        rad.lsc_gains_4phase = vec![
            2.0, 1.0, 1.0, 1.0,
            2.0, 1.0, 1.0, 1.0,
            2.0, 1.0, 1.0, 1.0,
            2.0, 1.0, 1.0, 1.0,
        ];
        let span = 1023.0 - 64.0;
        let mut b_vig = vec![0u16; (w * h) as usize];
        for y in 0..h {
            let v = y as f32 / (h - 1) as f32;
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let ph = rad.cfa_pattern.phase_at(x, y);
                let lsc = rad.sample_lsc(ph, u, v);
                let dn = (64.0 + (0.5 / lsc) * span).round() as u16;
                b_vig[(y * w + x) as usize] = dn;
            }
        }
        let field = TileShiftField { cols: 1, rows: 1, tile_px: 32, shifts: vec![TileShift::default()] };
        let frames_v = vec![BurstFrame { bayer_u16: &b_vig, rad: &rad }, BurstFrame { bayer_u16: &b_vig, rad: &rad }];
        let (sr_v, sw, sh) = super_res_gather_2x(&frames_v, &[field.clone(), field.clone()], 0);
        let c0 = sr_v[2 * sw as usize + 2][1];
        let c1 = sr_v[((sh - 3) * sw + (sw - 3)) as usize][1];
        assert!((c0 - 0.5).abs() < 0.05 && (c1 - 0.5).abs() < 0.05, "LSC not flat: corner={c0:.3} opp={c1:.3}");

        // Saturated pure-red test: R=0.80, G=0.05, B=0.05 with flat LSC
        rad.lsc_gains_4phase = vec![1.0; 16];
        let mut b_red = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let sig = match rad.cfa_pattern.color_at(x, y) {
                    0 => 0.80f32,
                    _ => 0.05f32,
                };
                b_red[(y * w + x) as usize] = (64.0 + sig * span).round() as u16;
            }
        }
        let frames_r = vec![BurstFrame { bayer_u16: &b_red, rad: &rad }, BurstFrame { bayer_u16: &b_red, rad: &rad }];
        let (sr_r, _, _) = super_res_gather_2x(&frames_r, &[field.clone(), field], 0);
        let p = sr_r[(sh / 2 * sw + sw / 2) as usize];
        assert!(p[0] / p[1].max(1e-4) > 10.0, "saturated red collapsed: {p:?}");
    }

    #[test]
    fn front_cam_lsc_lifts_denoise_sigma_while_rear_1x_stays_exact() {
        let mut rad = default_radiometry(64, 64, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad.noise_profile = [[8.0e-5, 2.0e-6]; 4];
        rad.lsc_grid_dims = [3, 3];
        // Rear 1x real SM8850 green corner gain is ~2.98x (<= 3.2x threshold) -> lsc_eff == 1.0.
        rad.lsc_gains_4phase = vec![1.0; 4 * 9];
        let set_corners = |r: &mut cam_core::FrameRadiometry, g_corner: f32| {
            r.lsc_gains_4phase = vec![1.0; 4 * 9];
            for ph in 0..4 {
                for &(gy, gx) in &[(0usize, 0usize), (0, 2), (2, 0), (2, 2)] {
                    r.lsc_gains_4phase[ph * 9 + gy * 3 + gx] = g_corner;
                }
            }
        };
        set_corners(&mut rad, 1.0);
        let s_flat = compute_effective_denoise_sigma_with_lift(&rad, 1, 0.0);
        set_corners(&mut rad, 3.00);
        let s_rear = compute_effective_denoise_sigma_with_lift(&rad, 1, 0.0);
        assert!(
            (s_rear - s_flat).abs() < 1e-7,
            "rear 1x 3.00x LSC must not alter sigma: flat={s_flat} rear={s_rear}"
        );
        // Front camera real SM8850 corner gain is 6.29x -> lsc_eff = 6.29 / 3.2 = 1.965625
        // (shot noise scales linearly with lsc_eff, read noise scales quadratically with lsc_eff^2).
        set_corners(&mut rad, 6.29);
        let s_front = compute_effective_denoise_sigma_with_lift(&rad, 1, 0.0);
        let lsc_eff = 6.29f32 / 3.2;
        let expected_ratio = ((lsc_eff * 8.0e-5 * 0.18 + lsc_eff * lsc_eff * 2.0e-6)
            / (8.0e-5 * 0.18 + 2.0e-6))
            .sqrt();
        assert!(
            ((s_front / s_flat) - expected_ratio).abs() < 1e-4,
            "front 6.29x LSC sigma ratio mismatch: got={} expected={expected_ratio}",
            s_front / s_flat
        );
    }

    #[test]
    fn macro_chroma_pyramid_50mp_kills_16_32px_blotches_with_zero_luma_loss_and_edge_preservation() {
        let (w, h) = (128u32, 128u32);
        let cam_lum = [0.22897f32, 0.69174, 0.07929];
        let lum = |p: [f32; 3]| cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2];
        let inv_wg = 1.0 / cam_lum[1];
        let mut img = vec![[0.20f32, 0.20, 0.20]; (w * h) as usize];
        let mut lum_before = vec![0.0f32; (w * h) as usize];
        // Left half (x < 64): gray wall with 16-32px sinusoidal magenta/green macro blotch + 1px monochrome grain!
        // Right half (x >= 64): sharp equiluminant saturated red patch (must keep >=96% saturation & <5% edge bleed!).
        // Also embed a 1px saturated blue thread at y = 32, x in 12..52 (must survive untouched!).
        let mut vb = 0.0f32;
        let mut cnt_wall = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let grain = if ((x + y) & 1) == 0 { 0.018f32 } else { -0.018f32 };
                let yv = 0.20 + grain;
                let (u, v) = if x >= 64 {
                    (0.36f32, -0.08f32)
                } else if y == 32 && (12..52).contains(&x) {
                    (-0.04f32, 0.42f32)
                } else {
                    let wave16 = ((x as f32 * std::f32::consts::TAU / 16.0).sin()
                        * (y as f32 * std::f32::consts::TAU / 16.0).cos())
                        * 0.022;
                    let wave32 = ((x as f32 * std::f32::consts::TAU / 32.0).cos()
                        * (y as f32 * std::f32::consts::TAU / 32.0).sin())
                        * 0.018;
                    let blotch = wave16 + wave32;
                    (blotch, blotch)
                };
                let p = [yv + u, yv - (cam_lum[0] * u + cam_lum[2] * v) * inv_wg, yv + v];
                let i = (y * w + x) as usize;
                img[i] = p;
                lum_before[i] = lum(p);
                if (8..56).contains(&x) && (64..120).contains(&y) {
                    vb += u * u + v * v;
                    cnt_wall += 1.0;
                }
            }
        }
        let wb = [1.85f32, 1.0, 1.75];
        // Realistic 5x tele ISO 1250 ULTRA (N=9): luma_eff_n=12.87, chroma_eff_n=4.2, ccm_scale=1.35 -> boost=4.14
        let luma_ns = 1.25e-3 / 12.87;
        let luma_no = 5.0e-5 / 12.87;
        let chroma_ns = (1.25e-3 / 4.2) * 1.35;
        let chroma_no = (5.0e-5 / 4.2) * 1.35;
        apply_chroma_macro_pyramid(
            &mut img, w, h, 4, luma_ns, luma_no, chroma_ns, chroma_no,
            wb, 0.90, 0.70, cam_lum, [1.0, 1.3],
        );

        let mut va = 0.0f32;
        let mut max_dl = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let yv = lum(img[i]);
                max_dl = max_dl.max((yv - lum_before[i]).abs());
                if (8..56).contains(&x) && (64..120).contains(&y) {
                    let u = img[i][0] - yv;
                    let v = img[i][2] - yv;
                    va += u * u + v * v;
                }
            }
        }
        let drop_db = 10.0 * ((vb / cnt_wall) / (va / cnt_wall).max(1e-12)).log10();
        assert!(drop_db >= 14.0, "50MP 16-32px macro blotch drop expected >=14 dB, got {drop_db:.2} dB");
        assert!(max_dl < 1e-5, "macro chroma pyramid MUST have 0 luminance drift, got {max_dl:.7}");

        // Sharp equiluminant red edge at x=64 & uniform red interior at x=96
        let edge_px = img[(90 * w + 64) as usize];
        let u_edge = edge_px[0] - lum(edge_px);
        assert!(u_edge > 0.36 * 0.95, "equiluminant red edge bled: u={u_edge:.4} vs 0.36");
        let int_px = img[(90 * w + 96) as usize];
        let u_int = int_px[0] - lum(int_px);
        assert!(u_int > 0.36 * 0.98, "uniform red desaturated: u={u_int:.4} vs 0.36");

        // 1px blue thread at (32, 32) must survive untouched (>95% chroma kept!)
        let thread_px = img[(32 * w + 32) as usize];
        let v_thread = thread_px[2] - lum(thread_px);
        assert!(v_thread > 0.42 * 0.95, "1px colored thread lost saturation: v={v_thread:.4} vs 0.42");

        // Subtle pastel pink/gray equiluminant edge (du = 0.11) must preserve >=88% edge step!
        let mut pastel = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
        for y in 0..h {
            for x in (w / 2)..w {
                let u = 0.11f32;
                let v = 0.03f32;
                pastel[(y * w + x) as usize] = [0.25 + u, 0.25 - (cam_lum[0] * u + cam_lum[2] * v) * inv_wg, 0.25 + v];
            }
        }
        apply_chroma_macro_pyramid(
            &mut pastel, w, h, 4, luma_ns, luma_no, chroma_ns, chroma_no,
            wb, 0.90, 0.70, cam_lum, [1.0, 1.0],
        );
        let p_edge = pastel[(64 * w + 64) as usize];
        let u_pastel = p_edge[0] - lum(p_edge);
        assert!(u_pastel > 0.11 * 0.88, "subtle pastel edge bled: u={u_pastel:.4} vs 0.11");

        // HDR 3.5-stop specular boundary (Y_range = 25.0) must NEVER desaturate adjacent colored pixels!
        let mut hdr_img = vec![[0.65f32, 0.25, 0.20]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                if (x & 3) == 0 && (y & 3) == 0 {
                    hdr_img[(y * w + x) as usize] = [25.0, 25.0, 25.0];
                }
            }
        }
        let u_hdr_before = hdr_img[(64 * w + 65) as usize][0] - lum(hdr_img[(64 * w + 65) as usize]);
        apply_chroma_macro_pyramid(
            &mut hdr_img, w, h, 4, luma_ns, luma_no, chroma_ns, chroma_no,
            wb, 0.95, 0.70, cam_lum, [1.0, 1.0],
        );
        let u_hdr_after = hdr_img[(64 * w + 65) as usize][0] - lum(hdr_img[(64 * w + 65) as usize]);
        assert!(
            u_hdr_after > u_hdr_before * 0.96,
            "HDR specular Y_range=25 desaturated adjacent colored pixel: {u_hdr_before:.4} -> {u_hdr_after:.4}"
        );
    }

    #[test]
    fn tele_5x_iso1250_ultra_enables_macro_pyr_while_daylight_stays_off() {
        let mut rad = default_radiometry(128, 128, CfaPattern::Bggr, RawFormat::Raw12Mipi);
        // Example Lens 0 (1x) vs Lens 4 (5x tele) Display P3 CCMs:
        let ccm_1x = [
            [1.339, -0.193, -0.146],
            [-0.088, 1.170, -0.082],
            [0.068, -0.376, 1.308],
        ];
        let ccm_5x = [
            [1.360, -0.155, -0.205],
            [-0.145, 1.380, -0.235],
            [-0.044, -0.448, 1.492],
        ];
        let p3_lum = [0.2289746f32, 0.6917385, 0.0792869];
        let s_1x = compute_ccm_chroma_var_scale(ccm_1x, p3_lum);
        let s_5x = compute_ccm_chroma_var_scale(ccm_5x, p3_lum);
        assert!((s_1x - 1.0).abs() < 0.05, "1x baseline CCM scale should be ~1.0, got {s_1x}");
        assert!(s_5x >= 1.25 && s_5x <= 2.2, "5x tele CCM scale expected >=1.25, got {s_5x}");
        assert!(compute_effective_chroma_burst_n_for_mode(9, true) <= 4.201);
        assert!(compute_effective_burst_n_for_mode(9, true) > 12.0);

        // 5x tele ISO 1250 ULTRA (N=9 normal frames)
        rad.iso = 1250;
        rad.noise_profile = [[1.25e-3, 5.0e-5]; 4];
        let (cs_hi, _) = compute_auto_denoise_strengths_full(&rad, true, 1.0, 9, 0.0, true, s_5x);
        assert!(
            should_enable_macro_chroma_pyr(&rad, cs_hi, 9, 0.0, true, s_5x),
            "5x ISO 1250 ULTRA must activate macro chroma pyramid (cs={cs_hi:.3}, s_5x={s_5x:.3})"
        );

        // Daylight ISO 50 50MP ULTRA (N=9) must stay OFF (0 ms overhead!)
        rad.iso = 50;
        rad.noise_profile = [[5.0e-5, 2.0e-6]; 4];
        let (cs_lo, _) = compute_auto_denoise_strengths_full(&rad, true, 1.0, 9, 0.0, true, s_1x);
        assert!(
            !should_enable_macro_chroma_pyr(&rad, cs_lo, 9, 0.0, true, s_1x),
            "daylight ISO 50 50MP must keep macro pyramid OFF (cs={cs_lo:.3})"
        );
    }

    #[test]
    fn v160_effective_psf_strength_damps_high_iso_and_blind_tca_fits_cubic() {
        // Clean ISO 50 (sigma_mid <= 0.005) retains full 1.0x PSF strength; noisy 5x ISO 1098 tapers to 0.58x.
        let psf_clean = effective_psf_strength(0.50, 5.0e-5, 2.0e-6);
        let psf_noisy = effective_psf_strength(0.50, 1.2e-3, 6.0e-5);
        assert!((psf_clean - 0.50).abs() < 1e-5, "clean ISO should keep 1.0x PSF, got {psf_clean}");
        assert!(
            (psf_noisy - 0.50 * 0.58).abs() < 0.02,
            "noisy 5x ISO should damp PSF toward 0.58x (0.29), got {psf_noisy}"
        );

        // Blind radial TCA 2-parameter (linear + cubic) recovery on a 400x300 outer-annulus target.
        let (w, h) = (400u32, 300u32);
        let cfa = CfaPattern::Rggb;
        let cx = (w - 1) as f64 * 0.5;
        let cy = (h - 1) as f64 * 0.5;
        let r_max = (cx * cx + cy * cy).sqrt();
        // Simulate lens TCA: R_obs(x) = G(cx + dx / (1 + d0 + c1*rn^2)) so correcting R_obs requires
        // sampling at x_src = cx + dx * (1 + d0 + c1*rn^2) (positive poly for R, negative for B).
        let sample_edge = |x: f64, y: f64, scale_d0: f64, scale_c1: f64| -> f32 {
            let dx = x - cx;
            let dy = y - cy;
            let r = (dx * dx + dy * dy).sqrt();
            let rn = (r / r_max).clamp(0.0, 1.0);
            let inv_s = 1.0 / (1.0 + scale_d0 + scale_c1 * rn * rn);
            let sx = cx + dx * inv_s;
            let sy = cy + dy * inv_s;
            let sr = ((sx - cx).hypot(sy - cy) * 0.35).sin();
            (0.45 + 0.35 * (sr * 3.0).tanh()) as f32
        };
        let res = solve_blind_radial_tca_from_sampler(w, h, cfa, [1.0, 1.0, 1.0], |x, y| {
            let xf = x as f64;
            let yf = y as f64;
            match cfa.color_at(x as u32, y as u32) {
                0 => sample_edge(xf, yf, 0.0015, 0.0040),
                2 => sample_edge(xf, yf, -0.0010, -0.0030),
                _ => sample_edge(xf, yf, 0.0, 0.0),
            }
        })
        .expect("blind radial TCA solver should converge on high-contrast radial ring target");
        let pr = res.red_poly;
        let pb = res.blue_poly;
        // Check total corner shift at r_norm = 0.85 matches ground truth closely!
        let r_test = 0.85f64;
        let r_fit = (pr[0] - 1.0) + pr[1] * r_test * r_test;
        let r_gt = 0.0015 + 0.0040 * r_test * r_test;
        let b_fit = (pb[0] - 1.0) + pb[1] * r_test * r_test;
        let b_gt = -0.0010 - 0.0030 * r_test * r_test;
        assert!(
            (r_fit - r_gt).abs() < 0.0015 && (b_fit - b_gt).abs() < 0.0015,
            "blind 2-param radial TCA mismatch at r=0.85: R={r_fit:.5} (gt {r_gt:.5}, poly={pr:?}), B={b_fit:.5} (gt {b_gt:.5}, poly={pb:?})"
        );
    }

    #[test]
    fn v210_post_raw_boost_noise_budget_and_mono_beta_max_and_dark_stats_bias() {
        use crate::adrc::{sample_raw_scene_stats_linear, AdrcNoiseBudget, VfSpatialLtmGrid};
        use crate::mono::resolve_mono_detail_params;
        use cam_core::{CfaPattern, DrtMode, OutputColorSpace, RawFormat};

        // 1. post_raw_sensitivity_boost == 100 is an exact no-op; boost == 200 scales noise_s by 2x,
        //    noise_o by 4x, increases effective denoise sigma, and lifts shadow_jac cleanly.
        let mut rad100 = cam_fixtures::default_radiometry(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad100.iso = 1600;
        rad100.post_raw_sensitivity_boost = 100;
        rad100.noise_profile = [[8.0e-4, 2.0e-5]; 4];
        let mut rad200 = rad100.clone();
        rad200.post_raw_sensitivity_boost = 200;

        assert!((rad100.post_raw_boost_gain() - 1.0).abs() < 1e-6);
        assert!(rad100.post_raw_boost_ev().abs() < 1e-6);
        assert!((rad200.post_raw_boost_gain() - 2.0).abs() < 1e-6);
        assert!((rad200.post_raw_boost_ev() - 1.0).abs() < 1e-6);

        let nb100 = AdrcNoiseBudget::from_radiometry(&rad100, 1, false);
        let nb200 = AdrcNoiseBudget::from_radiometry(&rad200, 1, false);
        assert!((nb200.noise_s / nb100.noise_s - 2.0).abs() < 1e-4);
        assert!((nb200.noise_o / nb100.noise_o - 4.0).abs() < 1e-4);

        let sig100 = compute_effective_denoise_sigma_with_lift_for_mode(&rad100, 1, 0.0, false);
        let sig200 = compute_effective_denoise_sigma_with_lift_for_mode(&rad200, 1, 0.0, false);
        assert!(sig200 > sig100 * 1.35, "boost=200 must raise effective sigma: {sig100:.5} -> {sig200:.5}");

        let (j100, k100) = effective_shadow_jacobian_for_boost(1.5, 0.08, rad100.post_raw_boost_gain());
        assert!((j100 - 1.5).abs() < 1e-6 && (k100 - 0.08).abs() < 1e-6);
        let (j200, k200) = effective_shadow_jacobian_for_boost(1.5, 0.08, rad200.post_raw_boost_gain());
        assert!(j200 > j100 * 1.30 && k200 < k100);

        // 2. Mono Pro default-OFF (enable_denoise=false) keeps eta/eta_meso==0.0 while activating
        //    sparse-R/B chroma anti-mottle (`beta_max > 0`) on high-ISO 5x ULTRA bursts (`N=8`),
        //    and staying strictly `beta_max == 0.0` at clean ISO 100 daylight.
        let eff_n_sr = compute_effective_burst_n_for_mode(8, true);
        let md_hi = resolve_mono_detail_params(
            8, true, true, 0.0,
            2.4e-3 / eff_n_sr, 8.0e-5 / eff_n_sr, 1.15, 0.0, false, 1.0,
        );
        assert_eq!(md_hi.eta, 0.0);
        assert_eq!(md_hi.eta_meso, 0.0);
        assert!(md_hi.beta_max > 0.02, "expected non-zero sparse-R/B beta_max on 5x ISO 4000 ULTRA, got {}", md_hi.beta_max);

        let md_lo = resolve_mono_detail_params(
            1, false, false, 0.0,
            1.4e-4, 2.5e-6, 1.0, 0.0, false, 1.0,
        );
        assert_eq!(md_lo.beta_max, 0.0, "clean ISO 100 daylight must keep beta_max == 0");

        // 3. Signed pre-CCM patch averaging + 8x8 patch at >=1024 keeps high-ISO dark floor bias minimal.
        let (w, h) = (1024u32, 1024u32);
        let rad_dark = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let mut lin = vec![0.0f32; (w * h) as usize];
        let mut seed = 0x517cc1b7u64;
        for px in &mut lin {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0; // uniform [-1, 1], mean 0
            *px = 0.005 + 0.015 * u;
        }
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let stats = sample_raw_scene_stats_linear(&lin, &rad_dark, id, 1.0, 1.0, OutputColorSpace::DisplayP3);
        let p50 = stats.quantiles_12[6];
        assert!(
            (p50 - 0.005).abs() < 0.0025,
            "8x8 signed patch stats must suppress dark noise rectification bias: p50={p50:.5} (true 0.005)"
        );

        // 4. VfSpatialLtmGrid reports true Pearson r even on low-contrast scenes (0.008 <= std < 0.03)
        //    while keeping 2D spatial LTM strength strictly 0.0.
        let raw_64x48: Vec<f32> = (0..(64 * 48))
            .map(|i| 0.14 + 0.025 * ((i % 64) as f32 / 63.0))
            .collect();
        let vf_16x12: Vec<f32> = (0..(16 * 12))
            .map(|i| {
                let x = (i % 16) as f32 / 15.0;
                crate::drt::linear_to_oetf(0.14 + 0.025 * x, OutputColorSpace::DisplayP3)
            })
            .collect();
        let fit = crate::adrc::AdrcFit::identity(0.0);
        let sp = VfSpatialLtmGrid::build(&raw_64x48, &vf_16x12, &fit, DrtMode::Standard, None, OutputColorSpace::DisplayP3);
        assert!(sp.correlation > 0.95, "low-contrast scene must still report true correlation r, got {}", sp.correlation);
        assert_eq!(sp.strength, 0.0, "low-contrast scene (std < 0.03) must keep spatial LTM strength == 0.0");
    }

    #[test]
    fn v250_tungsten_2747k_anisotropic_macro_pyr_crushes_cb_preserves_edges_and_daylight() {
        // 1. Exact 1x daylight baseline must stay identity (0% change vs v2.4.1).
        let ccm_1x_daylight = [
            [1.339, -0.193, -0.146],
            [-0.088, 1.170, -0.082],
            [0.068, -0.376, 1.308],
        ];
        let p3_lum = [0.2289746f32, 0.6917385, 0.0792869];
        let (iso_d, u_d, v_d) = compute_ccm_chroma_var_scales(ccm_1x_daylight, p3_lum);
        assert!((iso_d - 1.0).abs() < 0.05 && (u_d - 1.0).abs() < 0.05 && (v_d - 1.0).abs() < 0.05,
            "1x daylight CCM scales must stay ~1.0: ({iso_d:.3}, {u_d:.3}, {v_d:.3})");
        let (wb_id, dec_id) = resolve_macro_pyr_wb_and_decay_scale([1.9, 1.0, 1.55], 1.0, 1.0);
        assert_eq!(wb_id, [1.9, 1.0, 1.55]);
        assert_eq!(dec_id, 1.0);

        // 2. Warm 2747K tungsten CCM with elevated blue row norm separates V (Cb) from U (Cr).
        let ccm_2747k = [
            [1.22, -0.12, -0.10],
            [-0.14, 1.24, -0.10],
            [0.18, -0.92, 1.74],
        ];
        let (iso_t, u_t, v_t) = compute_ccm_chroma_var_scales(ccm_2747k, p3_lum);
        assert!(v_t > 1.15 && u_t <= 1.05,
            "2747K tungsten CCM should elevate v_asym specifically: ({iso_t:.3}, {u_t:.3}, {v_t:.3})");
        let wb_2747 = [1.42, 1.0, 3.05];
        let (pyr_wb, pyr_dec) = resolve_macro_pyr_wb_and_decay_scale(wb_2747, u_t, v_t);
        assert!(pyr_wb[2] > wb_2747[2] * 1.45 && pyr_dec > 1.30,
            "2747K tungsten macro_pyr should scale wb_b and octave decay: wb={pyr_wb:?}, dec={pyr_dec:.3}");

        // 3. Synthetic 128x128 2747K ISO 6400 flat wall with tungsten-amplified 12-22px Cb blotches
        //    whose amplitude sits in the isotropic-rejection gap (~1.5-2.5 sigma of unboosted V variance):
        //    anisotropic macro_pyr must reduce 8x8-block V std >= 20% vs isotropic baseline with 0.0 Y drift.
        let (w, h) = (128u32, 128u32);
        let base_y = 0.12f32;
        let mut wall_iso = vec![[base_y, base_y, base_y]; (w * h) as usize];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let fx = x as f32;
                let fy = y as f32;
                let wave_v = 0.068 * (fx * 0.42).sin() * (fy * 0.36).cos()
                    + 0.042 * ((fx - fy) * 0.31).sin();
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let n = (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.012;
                let v = wave_v + n;
                let g = base_y - (p3_lum[2] * v) / p3_lum[1];
                wall_iso[y * w as usize + x] = [base_y, g, base_y + v];
            }
        }
        let mut wall_aniso = wall_iso.clone();
        let orig_luma: Vec<f32> = wall_iso
            .iter()
            .map(|p| p3_lum[0] * p[0] + p3_lum[1] * p[1] + p3_lum[2] * p[2])
            .collect();
        let (ns, no) = (4.0e-4f32, 1.5e-5f32);
        apply_chroma_macro_pyramid_localized_v2(
            &mut wall_iso, w, h, 2, ns, no, ns * iso_t, no * iso_t, wb_2747, 0.90, 0.70, p3_lum, [1.0, 1.5], 0.0, 1.0,
        );
        apply_chroma_macro_pyramid_localized_v2(
            &mut wall_aniso, w, h, 2, ns, no, ns * iso_t, no * iso_t, pyr_wb, 0.90, 0.70, p3_lum, [1.0, 1.5], 0.0, pyr_dec,
        );
        let blk_v_std = |buf: &[[f32; 3]]| -> f32 {
            let mut vals = Vec::new();
            for by in 0..(h as usize / 8) {
                for bx in 0..(w as usize / 8) {
                    let mut sv = 0.0f32;
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let p = buf[(by * 8 + dy) * w as usize + (bx * 8 + dx)];
                            let y = p3_lum[0] * p[0] + p3_lum[1] * p[1] + p3_lum[2] * p[2];
                            sv += p[2] - y;
                        }
                    }
                    vals.push(sv / 64.0);
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            (vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32).sqrt()
        };
        let std_iso = blk_v_std(&wall_iso);
        let std_aniso = blk_v_std(&wall_aniso);
        let reduction = 1.0 - (std_aniso / std_iso.max(1e-6));
        assert!(
            reduction >= 0.20,
            "anisotropic 2747K macro_pyr should cut 8x8 V macro std >=20% vs iso: iso={std_iso:.5}, aniso={std_aniso:.5} ({:.1}%)",
            reduction * 100.0
        );
        let max_y_drift = wall_aniso
            .iter()
            .zip(orig_luma.iter())
            .map(|(p, &y0)| ((p3_lum[0] * p[0] + p3_lum[1] * p[1] + p3_lum[2] * p[2]) - y0).abs())
            .fold(0.0f32, f32::max);
        assert!(max_y_drift < 1e-5, "macro_pyr must preserve luminance Y (drift={max_y_drift})");

        // 4. Isoluminant blue/yellow step edge bleed guard (< 0.008 linear 3 px past edge).
        let mut edge = vec![[0.0f32; 3]; (w * h) as usize];
        let y_e = 0.20f32;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let (u, v) = if x < 64 { (0.04, -0.10) } else { (-0.06, 0.14) };
                let g = y_e - (p3_lum[0] * u + p3_lum[2] * v) / p3_lum[1];
                edge[y * w as usize + x] = [y_e + u, g, y_e + v];
            }
        }
        let edge_orig = edge.clone();
        apply_chroma_macro_pyramid_localized_v2(
            &mut edge, w, h, 2, ns, no, ns * iso_t, no * iso_t, pyr_wb, 0.90, 0.70, p3_lum, [1.2, 2.8], 0.0, pyr_dec,
        );
        let mut max_bleed = 0.0f32;
        for y in 16..112usize {
            for x in [58usize, 59, 60, 67, 68, 69] {
                let a = edge[y * w as usize + x];
                let b = edge_orig[y * w as usize + x];
                max_bleed = max_bleed.max((a[0] - b[0]).abs().max((a[2] - b[2]).abs()));
            }
        }
        assert!(
            max_bleed < 0.008,
            "anisotropic 2747K macro_pyr bled across isoluminant edge: max_bleed={max_bleed:.5}"
        );

        // 5. Combined luminance + chroma step edge under boosted warm pyr_wb: distinct chroma on each
        //    side verifies the Y edge-stop genuinely prevents cross-edge chroma bleed (non-vacuous).
        let mut y_edge = vec![[0.0f32; 3]; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let (yy, u_c, v_c) = if x < 64 {
                    (0.06f32, 0.04f32, -0.08f32)
                } else {
                    (0.48f32, -0.05f32, 0.12f32)
                };
                let g = yy - (p3_lum[0] * u_c + p3_lum[2] * v_c) / p3_lum[1];
                y_edge[y * w as usize + x] = [yy + u_c, g, yy + v_c];
            }
        }
        let y_edge_orig = y_edge.clone();
        apply_chroma_macro_pyramid_localized_v2(
            &mut y_edge, w, h, 2, ns, no, ns * iso_t, no * iso_t, pyr_wb, 0.90, 0.70, p3_lum, [1.0, 1.5], 0.0, pyr_dec,
        );
        let mut max_y_step_cdiff = 0.0f32;
        for y in 16..112usize {
            for x in [58usize, 59, 60, 67, 68, 69] {
                let a = y_edge[y * w as usize + x];
                let b = y_edge_orig[y * w as usize + x];
                max_y_step_cdiff = max_y_step_cdiff.max((a[0] - b[0]).abs().max((a[2] - b[2]).abs()));
            }
        }
        assert!(
            max_y_step_cdiff < 0.005,
            "anisotropic 2747K macro_pyr perturbed chroma across luminance step: {max_y_step_cdiff:.5}"
        );
    }
}
