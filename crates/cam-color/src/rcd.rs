use cam_core::{CfaPattern, FrameRadiometry, RawFormat};
use rayon::prelude::*;

#[inline]
fn mirror_coord(i: i32, limit: i32) -> usize {
    if limit <= 1 {
        return 0;
    }
    let mut v = i;
    if v < 0 {
        v = -v;
    }
    if v >= limit {
        v = 2 * (limit - 1) - v;
    }
    v.clamp(0, limit - 1) as usize
}

/// Replaces known hot/bad photosites with the median of their 4 nearest same-color neighbors
/// before demosaicing so impulse noise cannot bleed into RCD gradients.
pub fn suppress_hot_pixels(bayer: &mut [f32], width: u32, height: u32, hot_pixels: &[[u32; 2]]) {
    if hot_pixels.is_empty() {
        return;
    }
    let w = width as usize;
    let wi = width as i32;
    let hi = height as i32;
    let mut updates = Vec::with_capacity(hot_pixels.len());
    for &[px, py] in hot_pixels {
        if px >= width || py >= height {
            continue;
        }
        let x = px as i32;
        let y = py as i32;
        let mut s = [
            bayer[mirror_coord(y, hi) * w + mirror_coord(x - 2, wi)],
            bayer[mirror_coord(y, hi) * w + mirror_coord(x + 2, wi)],
            bayer[mirror_coord(y - 2, hi) * w + mirror_coord(x, wi)],
            bayer[mirror_coord(y + 2, hi) * w + mirror_coord(x, wi)],
        ];
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        updates.push(((py as usize) * w + (px as usize), 0.5 * (s[1] + s[2])));
    }
    for (idx, val) in updates {
        bayer[idx] = val;
    }
}

/// Branchless exact 2nd-largest and 2nd-smallest of 4 values (5 min/max ops each, all 24 permutations).
#[inline]
fn second_hi_lo_4(a: f32, b: f32, c: f32, d: f32) -> (f32, f32) {
    let ca_hi = a.max(b);
    let ca_lo = a.min(b);
    let cb_hi = c.max(d);
    let cb_lo = c.min(d);
    let hi_min = ca_hi.min(cb_hi);
    let lo_max = ca_lo.max(cb_lo);
    (hi_min.max(lo_max), hi_min.min(lo_max))
}

/// Evaluates the noise-calibrated dynamic Bayer hot/cold impulse detector on a single pixel.
/// - Branchless streaming order statistics over 8 same-CFA neighbors `n[0..4]` (inner) + `n[4..8]` (outer).
/// - Strictly WB-equalized 4-neighbor cross-CFA optical-PSF guard capped at `cross_ceil` preserves
///   clipped white highlights at any WB (including tungsten `wb_b >= 3.0`) and diffraction-limited stars
///   without false optical support on neutral midtone gray walls or dead Green pixels.
/// - Same-CFA radial PSF skirt guard (`in_lo2` vs `out_m2`) preserves pure monochromatic colored LEDs/stars.
/// - Cold/dead detector uses `lo1` + WB-equalized `cross_lo1` guard so 2x2 black dots and 1px wires survive.
#[inline]
fn detect_dynamic_hot_pixel_lazy<F: FnOnce() -> [f32; 4]>(
    p0: f32,
    n: [f32; 8],
    cross_wb_fn: F,
    cross_ceil: f32,
    wb_ratio: f32,
    ns: f32,
    no: f32,
    g_eff: f32,
) -> Option<f32> {
    let mut m1 = n[0].max(n[1]);
    let mut m2 = n[0].min(n[1]);
    let mut lo1 = m2;
    let mut lo2 = m1;
    let mut sum = n[0] + n[1];
    for &v in &n[2..] {
        m2 = m2.max(m1.min(v));
        m1 = m1.max(v);
        lo2 = lo2.min(lo1.max(v));
        lo1 = lo1.min(v);
        sum += v;
    }
    let med4 = (sum - m1 - m2 - lo1 - lo2) * 0.25;
    if !med4.is_finite() || !p0.is_finite() {
        return None;
    }
    let bg = med4.max(0.0);
    let sigma2 = (ns * bg * g_eff + no * g_eff * g_eff).max(1e-8);

    // Squared inequality fast-path: bit-exact to `sqrt(sigma2)` while skipping 99.99% of sqrt & cross_wb!
    let d_hot1 = p0 - m1.max(0.0) * 1.45;
    let d_hot2 = p0 - m2.max(0.0) * 1.65;
    let is_hot_1x1 = d_hot1 > 0.0 && d_hot1 * d_hot1 > 23.04 * sigma2;
    let is_hot_1x2 = d_hot2 > 0.0 && d_hot2 * d_hot2 > 30.25 * sigma2;
    if is_hot_1x1 || is_hot_1x2 {
        let sigma = sigma2.sqrt();
        let cross_wb = cross_wb_fn();
        let (cross_m2_wb, _) = second_hi_lo_4(cross_wb[0], cross_wb[1], cross_wb[2], cross_wb[3]);
        let (_, in_lo2) = second_hi_lo_4(n[0], n[1], n[2], n[3]);
        let (out_m2, _) = second_hi_lo_4(n[4], n[5], n[6], n[7]);
        let p0_cap = p0.min(bg.max(cross_ceil));
        let optical_support = ((cross_m2_wb > (bg + 0.30 * (p0_cap - bg).max(0.0)))
            && (cross_m2_wb > (bg + 2.0 * sigma * wb_ratio)))
            || (in_lo2 > (out_m2.max(0.0) * 1.35 + 3.5 * sigma));
        if !optical_support {
            return Some(med4);
        }
        return None;
    }
    let d_cold = lo1 - p0;
    let is_cold = lo1 > 0.0
        && lo1 * lo1 > 42.25 * sigma2
        && p0 < lo1 * 0.35
        && d_cold > 0.0
        && d_cold * d_cold > 30.25 * sigma2;
    if is_cold {
        let sigma = sigma2.sqrt();
        let cross_wb = cross_wb_fn();
        let cross_lo1_wb = cross_wb[0].min(cross_wb[1]).min(cross_wb[2].min(cross_wb[3]));
        let dark_support = cross_lo1_wb < (bg - 0.50 * (bg - p0).max(0.0)).min(bg - 3.0 * sigma);
        if !dark_support {
            return Some(med4);
        }
    }
    None
}

#[inline]
fn detect_dynamic_hot_pixel(
    p0: f32,
    n: [f32; 8],
    cross_wb: [f32; 4],
    cross_ceil: f32,
    wb_ratio: f32,
    ns: f32,
    no: f32,
    g_eff: f32,
) -> Option<f32> {
    detect_dynamic_hot_pixel_lazy(p0, n, || cross_wb, cross_ceil, wb_ratio, ns, no, g_eff)
}

/// Noise-calibrated dynamic Bayer impulse / hot-pixel suppressor in LSC*WB-scaled Bayer space.
/// Matches GPU `pass1_raw_rcd_opposed*.wgsl` Stage 1a mathematically:
/// - Kills isolated 1x1 and 1x2 high-ISO thermal dark-current hot pixels (even 100%-saturated ones!)
///   and isolated 1x1 dead black photosites, replacing them with the 4-middle interquartile mean of
///   the 8 same-CFA neighbors and clearing `sat_mask[i] = 0.0`.
/// - Preserves real optical point sources (stars, monochromatic LEDs, tungsten-WB clipped speculars),
///   2x2 black dots, 1px bright/dark lines, sharp edges, and natural ISO 12800 Gaussian grain.
/// - Direct calls with `noise_s <= 0 && noise_o <= 0` are a no-op.
pub fn suppress_dynamic_hot_pixels_with_lsc(
    scaled_bayer: &mut [f32],
    sat_mask: Option<&mut [f32]>,
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    wb: [f32; 3],
    lsc_at: impl Fn(u32, u32) -> f32 + Sync,
) {
    let ns = noise_s.max(0.0);
    let no = noise_o.max(0.0);
    if (ns <= 0.0 && no <= 0.0) || width < 5 || height < 5 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if scaled_bayer.len() < w * h {
        return;
    }
    let wi = width as i32;
    let hi = height as i32;
    let src = scaled_bayer.to_vec();
    let at = |x: i32, y: i32| -> f32 { src[mirror_coord(y, hi) * w + mirror_coord(x, wi)] };
    let wb_min = wb[0].min(wb[1]).min(wb[2]).max(1e-4);

    let mut replaced = vec![0u8; w * h];
    scaled_bayer
        .par_chunks_mut(w)
        .zip(replaced.par_chunks_mut(w))
        .enumerate()
        .for_each(|(yu, (row, rep_row))| {
            let y = yu as i32;
            for xu in 0..w {
                let x = xu as i32;
                let p0 = at(x, y);
                let col = cfa.color_at(xu as u32, yu as u32);
                let n = if col == 1 {
                    [
                        at(x - 1, y - 1),
                        at(x + 1, y - 1),
                        at(x - 1, y + 1),
                        at(x + 1, y + 1),
                        at(x - 2, y),
                        at(x + 2, y),
                        at(x, y - 2),
                        at(x, y + 2),
                    ]
                } else {
                    [
                        at(x - 2, y),
                        at(x + 2, y),
                        at(x, y - 2),
                        at(x, y + 2),
                        at(x - 2, y - 2),
                        at(x + 2, y - 2),
                        at(x - 2, y + 2),
                        at(x + 2, y + 2),
                    ]
                };
                let cross_wb = [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)];
                let wb0 = wb[col as usize].max(1e-4);
                let lsc_g = lsc_at(xu as u32, yu as u32).max(1e-4);
                let g_eff = wb0 * lsc_g;
                let cross_ceil = lsc_g * wb_min;
                let wb_ratio = wb_min / wb0;
                if let Some(med4) = detect_dynamic_hot_pixel(
                    p0,
                    n,
                    cross_wb,
                    cross_ceil,
                    wb_ratio,
                    ns,
                    no,
                    g_eff,
                ) {
                    row[xu] = med4;
                    rep_row[xu] = 1;
                }
            }
        });

    if let Some(sat) = sat_mask {
        if sat.len() >= w * h {
            for i in 0..(w * h) {
                if replaced[i] != 0 {
                    sat[i] = 0.0;
                }
            }
        }
    }
}

/// Pre-LSC/WB linear-Bayer variant used by `burst_merge` (HDR+ and SR2x reference/short frames)
/// so stationary sensor hot pixels are removed BEFORE temporal Wiener shrinkage / ghost rejection.
/// Returns the sparse list of detected `[x, y]` hot/dead pixel coordinates so zero-copy GPU burst
/// paths can patch identical stationary sensor coordinates in non-reference `u16` frames.
pub fn suppress_dynamic_hot_pixels_linear(
    linear_bayer: &mut [f32],
    sat_mask_u8: Option<&mut [u8]>,
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    wb: [f32; 3],
    lin_ceil: f32,
) -> Vec<[u32; 2]> {
    let ns = noise_s.max(0.0);
    let no = noise_o.max(0.0);
    if (ns <= 0.0 && no <= 0.0) || width < 5 || height < 5 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    if linear_bayer.len() < w * h {
        return Vec::new();
    }
    let wi = width as i32;
    let hi = height as i32;
    let wb_min = wb[0].min(wb[1]).min(wb[2]).max(1e-4);
    let ceil_s = lin_ceil.max(1e-4);
    let wb_safe = [wb[0].max(1e-4), wb[1].max(1e-4), wb[2].max(1e-4)];

    // Pass 1: zero-clone read-only parallel sparse row scan with branchless interior fast path
    // (<0.01% hit rate -> saves 63-126 MiB RAM and eliminates mirror_coord branches on 99.8% of pixels!).
    let hits: Vec<(usize, f32, u32, u32)> = {
        let src: &[f32] = linear_bayer;
        let at = |x: i32, y: i32| -> f32 { src[mirror_coord(y, hi) * w + mirror_coord(x, wi)] };
        (0..h)
            .into_par_iter()
            .flat_map(|yu| {
                let y = yu as i32;
                let mut row_hits = Vec::new();
                let y_interior = yu >= 2 && yu + 2 < h;
                if y_interior {
                    let rm2 = (yu - 2) * w;
                    let rm1 = (yu - 1) * w;
                    let r0 = yu * w;
                    let rp1 = (yu + 1) * w;
                    let rp2 = (yu + 2) * w;
                    let py = (yu as u32) & 1;
                    let c_even = cfa.color_at(0, py);
                    let c_odd = cfa.color_at(1, py);
                    let c_row_adj = [cfa.color_at(0, py ^ 1) as usize, cfa.color_at(1, py ^ 1) as usize];
                    // Left border xu in 0..2
                    for xu in 0..2 {
                        let x = xu as i32;
                        let p0 = src[r0 + xu];
                        let col = if (xu & 1) == 0 { c_even } else { c_odd };
                        let n = if col == 1 {
                            [
                                at(x - 1, y - 1), at(x + 1, y - 1), at(x - 1, y + 1), at(x + 1, y + 1),
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                            ]
                        } else {
                            [
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                                at(x - 2, y - 2), at(x + 2, y - 2), at(x - 2, y + 2), at(x + 2, y + 2),
                            ]
                        };
                        let wb0 = wb_safe[col as usize];
                        let wb_ratio = wb_min / wb0;
                        let cross_ceil = ceil_s * wb_ratio;
                        let cross_wb_fn = || {
                            let c_wb = |nx: i32, ny: i32| -> f32 {
                                let mx = mirror_coord(nx, wi) as u32;
                                let my = mirror_coord(ny, hi) as u32;
                                let nc = cfa.color_at(mx, my) as usize;
                                at(nx, ny) * (wb_safe[nc] / wb0)
                            };
                            [c_wb(x - 1, y), c_wb(x + 1, y), c_wb(x, y - 1), c_wb(x, y + 1)]
                        };
                        if let Some(med4) = detect_dynamic_hot_pixel_lazy(
                            p0, n, cross_wb_fn, cross_ceil, wb_ratio, ns, no, 1.0,
                        ) {
                            row_hits.push((r0 + xu, med4, xu as u32, yu as u32));
                        }
                    }
                    // Branchless interior: xu in 2..(w - 2)
                    let wb_e = wb_safe[c_even as usize];
                    let wb_o = wb_safe[c_odd as usize];
                    let wbr_e = wb_min / wb_e;
                    let wbr_o = wb_min / wb_o;
                    let cc_e = ceil_s * wbr_e;
                    let cc_o = ceil_s * wbr_o;
                    let h_ratio_e = wb_o / wb_e;
                    let h_ratio_o = wb_e / wb_o;
                    let v_ratio_e = wb_safe[c_row_adj[0]] / wb_e;
                    let v_ratio_o = wb_safe[c_row_adj[1]] / wb_o;
                    // Bit-exact 4-neighbor early-out lower bounds (since g_eff = 1.0 => sigma2 >= no.max(1e-8)):
                    // skips outer 4 loads + 8-element order-stat on >99% of pixels with 0-bit difference!
                    let sig_floor = no.max(1e-8).sqrt() * 0.9999;
                    let hot1_floor = 4.8 * sig_floor;
                    let hot2_floor = 5.5 * sig_floor;
                    let cold_floor = 6.5 * sig_floor;
                    for xu in 2..(w - 2) {
                        let p0 = src[r0 + xu];
                        let is_odd = (xu & 1) != 0;
                        let col = if is_odd { c_odd } else { c_even };
                        let (a, b, c, d) = if col == 1 {
                            (src[rm1 + xu - 1], src[rm1 + xu + 1], src[rp1 + xu - 1], src[rp1 + xu + 1])
                        } else {
                            (src[r0 + xu - 2], src[r0 + xu + 2], src[rm2 + xu], src[rp2 + xu])
                        };
                        let hi0 = a.max(b);
                        let lo0 = a.min(b);
                        let hi1 = c.max(d);
                        let lo1_p = c.min(d);
                        let m1_in = hi0.max(hi1);
                        let m2_in = hi0.min(hi1).max(lo0.max(lo1_p));
                        let lo1_in = lo0.min(lo1_p);
                        let hot_bound = (m1_in.max(0.0) * 1.45 + hot1_floor)
                            .min(m2_in.max(0.0) * 1.65 + hot2_floor);
                        if !(p0 > hot_bound) && !(lo1_in > cold_floor && p0 < lo1_in * 0.35) {
                            continue;
                        }
                        let n = if col == 1 {
                            [a, b, c, d, src[r0 + xu - 2], src[r0 + xu + 2], src[rm2 + xu], src[rp2 + xu]]
                        } else {
                            [
                                a, b, c, d,
                                src[rm2 + xu - 2], src[rm2 + xu + 2], src[rp2 + xu - 2], src[rp2 + xu + 2],
                            ]
                        };
                        let (wb_ratio, cross_ceil, hr, vr) = if is_odd {
                            (wbr_o, cc_o, h_ratio_o, v_ratio_o)
                        } else {
                            (wbr_e, cc_e, h_ratio_e, v_ratio_e)
                        };
                        let cross_wb_fn = || {
                            [
                                src[r0 + xu - 1] * hr,
                                src[r0 + xu + 1] * hr,
                                src[rm1 + xu] * vr,
                                src[rp1 + xu] * vr,
                            ]
                        };
                        if let Some(med4) = detect_dynamic_hot_pixel_lazy(
                            p0, n, cross_wb_fn, cross_ceil, wb_ratio, ns, no, 1.0,
                        ) {
                            row_hits.push((r0 + xu, med4, xu as u32, yu as u32));
                        }
                    }
                    // Right border xu in (w - 2)..w
                    for xu in (w - 2)..w {
                        let x = xu as i32;
                        let p0 = src[r0 + xu];
                        let col = if (xu & 1) == 0 { c_even } else { c_odd };
                        let n = if col == 1 {
                            [
                                at(x - 1, y - 1), at(x + 1, y - 1), at(x - 1, y + 1), at(x + 1, y + 1),
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                            ]
                        } else {
                            [
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                                at(x - 2, y - 2), at(x + 2, y - 2), at(x - 2, y + 2), at(x + 2, y + 2),
                            ]
                        };
                        let wb0 = wb_safe[col as usize];
                        let wb_ratio = wb_min / wb0;
                        let cross_ceil = ceil_s * wb_ratio;
                        let cross_wb_fn = || {
                            let c_wb = |nx: i32, ny: i32| -> f32 {
                                let mx = mirror_coord(nx, wi) as u32;
                                let my = mirror_coord(ny, hi) as u32;
                                let nc = cfa.color_at(mx, my) as usize;
                                at(nx, ny) * (wb_safe[nc] / wb0)
                            };
                            [c_wb(x - 1, y), c_wb(x + 1, y), c_wb(x, y - 1), c_wb(x, y + 1)]
                        };
                        if let Some(med4) = detect_dynamic_hot_pixel_lazy(
                            p0, n, cross_wb_fn, cross_ceil, wb_ratio, ns, no, 1.0,
                        ) {
                            row_hits.push((r0 + xu, med4, xu as u32, yu as u32));
                        }
                    }
                } else {
                    for xu in 0..w {
                        let x = xu as i32;
                        let p0 = src[yu * w + xu];
                        let col = cfa.color_at(xu as u32, yu as u32);
                        let n = if col == 1 {
                            [
                                at(x - 1, y - 1), at(x + 1, y - 1), at(x - 1, y + 1), at(x + 1, y + 1),
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                            ]
                        } else {
                            [
                                at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2),
                                at(x - 2, y - 2), at(x + 2, y - 2), at(x - 2, y + 2), at(x + 2, y + 2),
                            ]
                        };
                        let wb0 = wb_safe[col as usize];
                        let wb_ratio = wb_min / wb0;
                        let cross_ceil = ceil_s * wb_ratio;
                        let cross_wb_fn = || {
                            let c_wb = |nx: i32, ny: i32| -> f32 {
                                let mx = mirror_coord(nx, wi) as u32;
                                let my = mirror_coord(ny, hi) as u32;
                                let nc = cfa.color_at(mx, my) as usize;
                                at(nx, ny) * (wb_safe[nc] / wb0)
                            };
                            [c_wb(x - 1, y), c_wb(x + 1, y), c_wb(x, y - 1), c_wb(x, y + 1)]
                        };
                        if let Some(med4) = detect_dynamic_hot_pixel_lazy(
                            p0, n, cross_wb_fn, cross_ceil, wb_ratio, ns, no, 1.0,
                        ) {
                            row_hits.push((yu * w + xu, med4, xu as u32, yu as u32));
                        }
                    }
                }
                row_hits
            })
            .collect()
    };

    let mut coords = Vec::with_capacity(hits.len());
    if let Some(sat) = sat_mask_u8 {
        let has_sat = sat.len() >= w * h;
        for &(idx, med4, xu, yu) in &hits {
            linear_bayer[idx] = med4;
            if has_sat {
                sat[idx] = 0;
            }
            coords.push([xu, yu]);
        }
    } else {
        for &(idx, med4, xu, yu) in &hits {
            linear_bayer[idx] = med4;
            coords.push([xu, yu]);
        }
    }
    coords
}

#[inline]
fn unpack_one_raw_dn(packed: &[u8], x: usize, y: usize, width: usize, row_stride: usize, format: RawFormat) -> f32 {
    format.unpack_sample(packed, x, y, width, row_stride)
}

/// Measures global flat-region Gr/Gb green-channel imbalance `(mean(Gr) - mean(Gb)) / (0.5*(mean(Gr) + mean(Gb)))`
/// from a linear pre-LSC Bayer buffer (`< 0.1 ms` on 12.6MP). Returns `0.0` when balanced or insufficient flat quads.
pub fn measure_gr_gb_imbalance_linear(linear_bayer: &[f32], width: u32, height: u32, cfa: CfaPattern) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w < 6 || h < 6 || linear_bayer.len() < w * h {
        return 0.0;
    }
    let phases = cfa.rgb_phases();
    let g0 = phases[1];
    let g1 = phases[2];
    let (x0_o, y0_o) = (g0 & 1, g0 >> 1);
    let (x1_o, y1_o) = (g1 & 1, g1 >> 1);
    let step = ((w / 64).max(2)) & !1;
    let mut sum_gr = 0.0f64;
    let mut sum_gb = 0.0f64;
    let mut cnt = 0u64;
    let mut y = 2usize;
    while y + 3 < h {
        let mut x = 2usize;
        while x + 3 < w {
            let gr = linear_bayer[(y + y0_o) * w + (x + x0_o)];
            let gb = linear_bayer[(y + y1_o) * w + (x + x1_o)];
            let gr_r = linear_bayer[(y + y0_o) * w + (x + 2 + x0_o)];
            let gr_d = linear_bayer[(y + 2 + y0_o) * w + (x + x0_o)];
            if gr.is_finite() && gb.is_finite() && gr > 0.04 && gr < 0.85 && gb > 0.04 && gb < 0.85 {
                let gm = 0.5 * (gr + gb);
                let flat = (gr_r - gr).abs() < 0.08 * gm && (gr_d - gr).abs() < 0.08 * gm;
                let rel = (gr - gb).abs() / gm.max(1e-4);
                if flat && rel < 0.12 {
                    sum_gr += gr as f64;
                    sum_gb += gb as f64;
                    cnt += 1;
                }
            }
            x += step;
        }
        y += step;
    }
    if cnt < 32 {
        return 0.0;
    }
    let m_gr = sum_gr / cnt as f64;
    let m_gb = sum_gb / cnt as f64;
    let denom = (0.5 * (m_gr + m_gb)).max(1e-4);
    ((m_gr - m_gb) / denom).clamp(-0.12, 0.12) as f32
}

/// Zero-unpack global flat-region Gr/Gb imbalance measurement directly over packed RAW10/12/16 bytes.
pub fn measure_gr_gb_imbalance_packed(raw_packed: &[u8], rad: &FrameRadiometry) -> f32 {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let stride = rad.row_stride as usize;
    if w < 6 || h < 6 || stride == 0 {
        return 0.0;
    }
    let phases = rad.cfa_pattern.rgb_phases();
    let g0 = phases[1];
    let g1 = phases[2];
    let (x0_o, y0_o) = (g0 & 1, g0 >> 1);
    let (x1_o, y1_o) = (g1 & 1, g1 >> 1);
    let bl0 = rad.black_level_cfa[g0];
    let inv0 = 1.0 / (rad.white_level_cfa[g0] - bl0).max(1.0);
    let bl1 = rad.black_level_cfa[g1];
    let inv1 = 1.0 / (rad.white_level_cfa[g1] - bl1).max(1.0);
    let step = ((w / 64).max(2)) & !1;
    let mut sum_gr = 0.0f64;
    let mut sum_gb = 0.0f64;
    let mut cnt = 0u64;
    let mut y = 2usize;
    while y + 3 < h {
        let mut x = 2usize;
        while x + 3 < w {
            let gr = (unpack_one_raw_dn(raw_packed, x + x0_o, y + y0_o, w, stride, rad.raw_format) - bl0) * inv0;
            let gb = (unpack_one_raw_dn(raw_packed, x + x1_o, y + y1_o, w, stride, rad.raw_format) - bl1) * inv1;
            if gr > 0.04 && gr < 0.85 && gb > 0.04 && gb < 0.85 {
                let gr_r = (unpack_one_raw_dn(raw_packed, x + 2 + x0_o, y + y0_o, w, stride, rad.raw_format) - bl0) * inv0;
                let gr_d = (unpack_one_raw_dn(raw_packed, x + x0_o, y + 2 + y0_o, w, stride, rad.raw_format) - bl0) * inv0;
                let gm = 0.5 * (gr + gb);
                let flat = (gr_r - gr).abs() < 0.08 * gm && (gr_d - gr).abs() < 0.08 * gm;
                let rel = (gr - gb).abs() / gm.max(1e-4);
                if flat && rel < 0.12 {
                    sum_gr += gr as f64;
                    sum_gb += gb as f64;
                    cnt += 1;
                }
            }
            x += step;
        }
        y += step;
    }
    if cnt < 32 {
        return 0.0;
    }
    let m_gr = sum_gr / cnt as f64;
    let m_gb = sum_gb / cnt as f64;
    let denom = (0.5 * (m_gr + m_gb)).max(1e-4);
    ((m_gr - m_gb) / denom).clamp(-0.12, 0.12) as f32
}

/// Applies gentle `[0.95, 1.05]` Gr/Gb plane balancing onto `rad.lsc_gains_4phase` for SR2x gather.
pub fn apply_gr_gb_lsc_balance(rad: &mut FrameRadiometry, imbalance: f32) {
    if !imbalance.is_finite() || imbalance.abs() < 0.004 || imbalance.abs() > 0.12 {
        return;
    }
    if !rad.has_valid_lsc() {
        rad.lsc_grid_dims = [1, 1];
        rad.lsc_gains_4phase = vec![1.0f32; 4];
    }
    let rows = rad.lsc_grid_dims[0] as usize;
    let cols = rad.lsc_grid_dims[1] as usize;
    let plane_len = rows * cols;
    let phases = rad.cfa_pattern.rgb_phases();
    let g_gr = (1.0 / (1.0 + 0.5 * imbalance)).clamp(0.95, 1.05);
    let g_gb = (1.0 / (1.0 - 0.5 * imbalance)).clamp(0.95, 1.05);
    let p_gr = phases[1];
    let p_gb = phases[2];
    for v in &mut rad.lsc_gains_4phase[p_gr * plane_len..(p_gr + 1) * plane_len] {
        *v = (*v * g_gr).clamp(0.01, 64.0);
    }
    for v in &mut rad.lsc_gains_4phase[p_gb * plane_len..(p_gb + 1) * plane_len] {
        *v = (*v * g_gb).clamp(0.01, 64.0);
    }
}

/// Local adaptive Gr/Gb green-channel equilibration in LSC*WB-scaled Bayer space.
/// Matches GPU `pass1_raw_rcd_opposed*.wgsl` Stage 1a-bis bit-for-bit:
/// - Eliminates 2-4% Gr/Gb oblique-ray crosstalk mazes in flat/smooth regions while keeping
///   balanced flat patches, clipped highlights, and 1-px high-contrast edges 100% untouched.
#[allow(clippy::too_many_arguments)]
pub fn equilibrate_gr_gb_with_lsc(
    scaled_bayer: &mut [f32],
    sat_mask: Option<&[f32]>,
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    lsc_at: impl Fn(u32, u32) -> f32 + Sync,
) {
    if width < 5 || height < 5 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if scaled_bayer.len() < w * h {
        return;
    }
    let wi = width as i32;
    let hi = height as i32;
    let ns = noise_s.max(0.0);
    let no = noise_o.max(0.0);
    let src = scaled_bayer.to_vec();
    let at = |x: i32, y: i32| -> f32 { src[mirror_coord(y, hi) * w + mirror_coord(x, wi)] };
    let sat_ok = sat_mask.is_some_and(|s| s.len() >= w * h);

    scaled_bayer
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(yu, row)| {
            let y = yu as i32;
            for xu in 0..w {
                if cfa.color_at(xu as u32, yu as u32) != 1 {
                    continue;
                }
                if sat_ok && sat_mask.unwrap()[yu * w + xu] > 0.05 {
                    continue;
                }
                let x = xu as i32;
                let p0 = at(x, y);
                let s0 = at(x - 2, y);
                let s1 = at(x + 2, y);
                let s2 = at(x, y - 2);
                let s3 = at(x, y + 2);
                let o0 = at(x - 1, y - 1);
                let o1 = at(x + 1, y - 1);
                let o2 = at(x - 1, y + 1);
                let o3 = at(x + 1, y + 1);

                let g_same = 0.25 * (s0 + s1 + s2 + s3);
                let g_opp = 0.25 * (o0 + o1 + o2 + o3);
                let sum_g = (g_same + g_opp).max(1e-4);
                let d_gb = g_opp - g_same;
                let rel = d_gb.abs() / sum_g;
                if rel >= 0.10 {
                    continue;
                }
                let t_rel = ((0.10 - rel) / 0.06).clamp(0.0, 1.0);
                let g_rel = t_rel * t_rel * (3.0 - 2.0 * t_rel);

                let min_s = p0.min(s0.min(s1).min(s2.min(s3)));
                let max_s = p0.max(s0.max(s1).max(s2.max(s3)));
                let min_o = o0.min(o1).min(o2.min(o3));
                let max_o = o0.max(o1).max(o2.max(o3));
                let spread = (max_s - min_s).max(max_o - min_o);

                let lsc_g = lsc_at(xu as u32, yu as u32).max(1e-4);
                let g_mid = (0.5 * sum_g).max(0.0);
                let sigma = (ns * g_mid * lsc_g + no * lsc_g * lsc_g).max(1e-10).sqrt();
                let denom = (0.18 * sum_g + 4.0 * sigma).max(1e-4);
                let r_sp = spread / denom;
                let w_flat = g_rel * (-(r_sp * r_sp)).exp();
                let max_delta = 0.06 * g_mid;
                let delta = (0.5 * d_gb * w_flat).clamp(-max_delta, max_delta);
                row[xu] = p0 + delta;
            }
        });
}

/// Clean-room full 4-direction LPF-guided Ratio-Corrected Demosaicing (RCD).
/// Mirrors `pass1_raw_rcd_opposed.wgsl` and `pass1_raw_rcd_opposed_f16.wgsl` mathematically:
/// 1. 3x3 Bayer-balanced luminance low-pass filter (LPF)
/// 2. H/V directional ratio-corrected Green reconstruction (eliminates zippering & false color)
/// 3. 4-direction P/Q diagonal + H/V curvature-weighted `(C - G)` chroma reconstruction.
pub fn demosaic_rcd(bayer: &[f32], width: u32, height: u32, cfa: CfaPattern) -> Vec<[f32; 3]> {
    demosaic_rcd_with_noise(bayer, width, height, cfa, 0.0, 0.0)
}

/// Noise-aware RCD demosaic: scales directional gradient floor `eps` with `(noise_s * l0 + noise_o)`
/// so high-ISO shadows never lock onto random noise directions, and damps additive high-pass green
/// injection on extreme saturated neon ratios.
pub fn demosaic_rcd_with_noise(
    bayer: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
) -> Vec<[f32; 3]> {
    demosaic_rcd_with_noise_and_wb(bayer, width, height, cfa, noise_s, noise_o, [1.0, 1.0, 1.0])
}

/// Noise- and white-balance-aware RCD + LMMSE/VNG4 local-variance Dual Demosaic matching GPU
/// `pass1_raw_rcd_opposed` (`dir_eps` and blend thresholds scaled by `wb[c]`).
/// When `noise_s == 0 && noise_o == 0`, behaves identically to pure RCD with zero edge softening.
pub fn demosaic_rcd_with_noise_and_wb(
    bayer: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    wb: [f32; 3],
) -> Vec<[f32; 3]> {
    demosaic_rcd_dual(bayer, width, height, cfa, noise_s, noise_o, wb, false)
}

/// CD-aware Dual Demosaic: when `direct_iso == true` (paired with downstream opponent chroma
/// denoise, the camera default), flat noisy patches use pure `G_avg` + direct VNG4 R/B averages
/// to eliminate R/B->G noise bleed (~-60% post-CD G/Y variance vs pure RCD). When
/// `direct_iso == false`, uses ratio-corrected `r_iso` + color-difference VNG4 so un-denoised
/// `(R-G)/(B-G)` stays controlled while still cutting luma/G variance.
pub fn demosaic_rcd_dual(
    bayer: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    wb: [f32; 3],
    direct_iso: bool,
) -> Vec<[f32; 3]> {
    demosaic_rcd_dual_with_lsc(bayer, width, height, cfa, noise_s, noise_o, wb, direct_iso, |_, _| 1.0)
}

/// LSC-aware Dual Demosaic matching GPU `pass1_raw_rcd_opposed` (`lsc_at(x, y)` scales shot/read
/// noise variance by `lsc * wb` / `(lsc * wb)^2` so noisy high-ISO corners stay artifact-free).
pub fn demosaic_rcd_dual_with_lsc(
    bayer: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    noise_s: f32,
    noise_o: f32,
    wb: [f32; 3],
    direct_iso: bool,
    lsc_at: impl Fn(u32, u32) -> f32 + Sync,
) -> Vec<[f32; 3]> {
    let w = width as usize;
    let h = height as usize;
    let wi = width as i32;
    let hi = height as i32;
    let at = |x: i32, y: i32| -> f32 {
        bayer[mirror_coord(y, hi) * w + mirror_coord(x, wi)]
    };

    // Pass 0: Bayer-balanced 3x3 LPF for ratio correction (exact mirror of GPU tile LPF).
    let mut lpf = vec![0.0f32; w * h];
    lpf.par_chunks_mut(w).enumerate().for_each(|(yu, row)| {
        let y = yu as i32;
        for xu in 0..w {
            let x = xu as i32;
            let p0 = at(x, y);
            let card = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1);
            let diag = at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1);
            row[xu] = (0.25 * p0 + 0.125 * card + 0.0625 * diag).max(0.0);
        }
    });
    let lat = |x: i32, y: i32| -> f32 {
        lpf[mirror_coord(y, hi) * w + mirror_coord(x, wi)]
    };

    // Pass A: LPF-guided ratio-corrected directional Green reconstruction.
    let mut green = vec![0.0f32; w * h];
    green.par_chunks_mut(w).enumerate().for_each(|(yu, row)| {
        let y = yu as i32;
        for xu in 0..w {
            let x = xu as i32;
            let col = cfa.color_at(xu as u32, yu as u32);
            if col == 1 {
                row[xu] = at(x, y);
                continue;
            }
            let eps = 1e-5_f32;
            let p0 = at(x, y);
            let l0_raw = lat(x, y);
            let l0 = l0_raw.max(eps);
            let ns = noise_s.max(0.0);
            let no = noise_o.max(0.0);
            let lsc_g = lsc_at(xu as u32, yu as u32).max(1e-4);
            let g_eff = wb[col as usize].max(1e-4) * lsc_g;
            let dir_eps = eps + (ns * l0 * g_eff + no * g_eff * g_eff) * 2.5;

            let gx_m1 = at(x - 1, y);
            let gx_p1 = at(x + 1, y);
            let gy_m1 = at(x, y - 1);
            let gy_p1 = at(x, y + 1);
            let px_m2 = at(x - 2, y);
            let px_p2 = at(x + 2, y);
            let py_m2 = at(x, y - 2);
            let py_p2 = at(x, y + 2);

            // LPF-guided directional ratios with additive eps floor (converges to 1.0 in deep shadows)
            let lh_avg = lat(x - 1, y) + lat(x + 1, y);
            let lv_avg = lat(x, y - 1) + lat(x, y + 1);
            let rh = ((2.0 * l0_raw + eps) / (lh_avg + eps)).clamp(0.5, 2.0);
            let rv = ((2.0 * l0_raw + eps) / (lv_avg + eps)).clamp(0.5, 2.0);
            // Damp additive (p0 - lp) on extreme saturated neon ratios to avoid fake green bleed.
            let p0_pos = p0.max(0.0);
            let chroma_ext = (p0_pos / l0.max(1e-4)).max(l0 / p0_pos.max(1e-4));
            let hp_damp = 1.0 / (1.0 + (chroma_ext - 1.8).max(0.0) * 1.5);

            let lp_h = (px_m2 + px_p2 + 2.0 * p0) * 0.25;
            let lp_v = (py_m2 + py_p2 + 2.0 * p0) * 0.25;
            let gh_est = 0.5 * (gx_m1 + gx_p1) * rh + 0.5 * hp_damp * (p0 - lp_h);
            let gv_est = 0.5 * (gy_m1 + gy_p1) * rv + 0.5 * hp_damp * (p0 - lp_v);

            // Second-order + cross-row/col + diagonal-assisted directional gradients
            let dh = (px_m2 - 2.0 * p0 + px_p2).abs()
                + (gx_m1 - gx_p1).abs()
                + 0.5
                    * ((at(x - 2, y - 1) - 2.0 * gy_m1 + at(x + 2, y - 1)).abs()
                        + (at(x - 2, y + 1) - 2.0 * gy_p1 + at(x + 2, y + 1)).abs())
                + 0.5
                    * ((at(x - 1, y - 1) - at(x + 1, y - 1)).abs()
                        + (at(x - 1, y + 1) - at(x + 1, y + 1)).abs());
            let dv = (py_m2 - 2.0 * p0 + py_p2).abs()
                + (gy_m1 - gy_p1).abs()
                + 0.5
                    * ((at(x - 1, y - 2) - 2.0 * gx_m1 + at(x - 1, y + 2)).abs()
                        + (at(x + 1, y - 2) - 2.0 * gx_p1 + at(x + 1, y + 2)).abs())
                + 0.5
                    * ((at(x - 1, y - 1) - at(x - 1, y + 1)).abs()
                        + (at(x + 1, y - 1) - at(x + 1, y + 1)).abs());

            // Ratio-corrected discrimination weight (noise-scaled floor suppresses shadow maze!)
            let vh = dir_eps + dh * dh;
            let vv = dir_eps + dv * dv;
            let wh = vv / (vh + vv);
            let wv = 1.0 - wh;
            let g_rcd = wh * gh_est + wv * gv_est;
            if ns > 0.0 || no > 0.0 {
                // Local-variance Dual Demosaic (Stage A): blend 4-neighbor ratio-corrected LMMSE
                // green in flat noisy regions (E[0.5*(dh^2+dv^2)] ~= 42*sigma^2) while keeping
                // 100% pure directional RCD on edges.
                let sigma2 = ns * l0 * g_eff + no * g_eff * g_eff;
                let t_lo = 35.0 * sigma2;
                let t_hi = 220.0 * sigma2;
                let e_edge = 0.5 * (dh * dh + dv * dv);
                let u_edge = ((e_edge - t_lo) / (t_hi - t_lo).max(1e-12)).clamp(0.0, 1.0);
                let alpha_edge = u_edge * u_edge * (3.0 - 2.0 * u_edge);
                let r_iso = if direct_iso {
                    1.0
                } else {
                    ((4.0 * l0_raw + eps) / (lh_avg + lv_avg + eps)).clamp(0.5, 2.0)
                };
                let g_iso = 0.25 * (gx_m1 + gx_p1 + gy_m1 + gy_p1) * r_iso;
                row[xu] = g_iso + (g_rcd - g_iso) * alpha_edge;
            } else {
                row[xu] = g_rcd.max(0.0);
            }
        }
    });

    let gat = |x: i32, y: i32| -> f32 {
        green[mirror_coord(y, hi) * w + mirror_coord(x, wi)]
    };

    // Pass B: 4-direction P/Q diagonal + H/V curvature-weighted (C - G) reconstruction
    // with noise-aware VNG4-style isotropic color-difference blending in flat noisy regions.
    let ns = noise_s.max(0.0);
    let no = noise_o.max(0.0);
    let has_noise = ns > 0.0 || no > 0.0;
    let mut rgb = vec![[0.0f32; 3]; w * h];
    rgb.par_chunks_mut(w).enumerate().for_each(|(yu, row)| {
        let y = yu as i32;
        for xu in 0..w {
            let x = xu as i32;
            let c = cfa.color_at(xu as u32, yu as u32);
            let g = green[yu * w + xu];
            let eps = 1e-5_f32;
            if c == 1 {
                let ch_x = cfa.color_at((xu ^ 1) as u32, yu as u32);
                let gl = gat(x - 1, y);
                let gr = gat(x + 1, y);
                let gu = gat(x, y - 1);
                let gd = gat(x, y + 1);
                let rl = at(x - 1, y);
                let rr = at(x + 1, y);
                let ru = at(x, y - 1);
                let rd = at(x, y + 1);
                let l_diff = rl - gl;
                let r_diff = rr - gr;
                let u_diff = ru - gu;
                let d_diff = rd - gd;
                // Directional weights along H and V edges using luminance continuity.
                // Scale directional floor physically by local noise variance (fixes shadow-edge color zippering!).
                let sig2_g = if has_noise {
                    let g_s = g.max(eps);
                    let lsc_c = lsc_at(xu as u32, yu as u32).max(1e-4);
                    ns * g_s * lsc_c + no * lsc_c * lsc_c
                } else {
                    0.0
                };
                let floor_g = if has_noise { (2.0 * sig2_g).max(1e-7) } else { 1e-7 };
                let dl = (gl - g).abs() + eps;
                let dr = (gr - g).abs() + eps;
                let du = (gu - g).abs() + eps;
                let dd = (gd - g).abs() + eps;
                let dl2 = dl * dl + floor_g;
                let dr2 = dr * dr + floor_g;
                let du2 = du * du + floor_g;
                let dd2 = dd * dd + floor_g;
                let mut c_h = g + (dr2 * l_diff + dl2 * r_diff) / (dl2 + dr2);
                let mut c_v = g + (dd2 * u_diff + du2 * d_diff) / (du2 + dd2);
                if has_noise {
                    // Green-site gate measures (gl - g) / (gu - g), so scale strictly by green LSC variance
                    // (NOT wb_h/wb_v) to prevent false red/blue fringes on neutral edges under warm WB.
                    let dgl = gl - g;
                    let dgr = gr - g;
                    let dgu = gu - g;
                    let dgd = gd - g;
                    let eh = dgl * dgl + dgr * dgr;
                    let ev = dgu * dgu + dgd * dgd;
                    let uh = ((eh - 10.0 * sig2_g) / (40.0 * sig2_g).max(1e-12)).clamp(0.0, 1.0);
                    let uv = ((ev - 10.0 * sig2_g) / (40.0 * sig2_g).max(1e-12)).clamp(0.0, 1.0);
                    let ah = uh * uh * (3.0 - 2.0 * uh);
                    let av = uv * uv * (3.0 - 2.0 * uv);
                    let ch_iso = if direct_iso {
                        0.5 * (rl + rr)
                    } else {
                        g + 0.5 * (l_diff + r_diff)
                    };
                    let cv_iso = if direct_iso {
                        0.5 * (ru + rd)
                    } else {
                        g + 0.5 * (u_diff + d_diff)
                    };
                    c_h = ch_iso + (c_h - ch_iso) * ah;
                    c_v = cv_iso + (c_v - cv_iso) * av;
                } else {
                    c_h = c_h.max(0.0);
                    c_v = c_v.max(0.0);
                }
                if ch_x == 0 {
                    row[xu] = [c_h, g, c_v];
                } else {
                    row[xu] = [c_v, g, c_h];
                }
            } else {
                // Red or Blue site: P (NW-SE) vs Q (NE-SW) diagonal gradient + G curvature discrimination
                let gnw = gat(x - 1, y - 1);
                let gne = gat(x + 1, y - 1);
                let gsw = gat(x - 1, y + 1);
                let gse = gat(x + 1, y + 1);
                let rnw = at(x - 1, y - 1);
                let rne = at(x + 1, y - 1);
                let rsw = at(x - 1, y + 1);
                let rse = at(x + 1, y + 1);
                let nw = rnw - gnw;
                let ne = rne - gne;
                let sw = rsw - gsw;
                let se = rse - gse;
                let dp = (nw - se).abs() + 0.5 * (gnw - 2.0 * g + gse).abs();
                let dq = (ne - sw).abs() + 0.5 * (gne - 2.0 * g + gsw).abs();
                let vp = eps + dp * dp;
                let vq = eps + dq * dq;
                let wp = vq / (vp + vq);
                let wq = 1.0 - wp;
                let opp_diff = wp * 0.5 * (nw + se) + wq * 0.5 * (ne + sw);
                let mut opp = g + opp_diff;
                if has_noise {
                    let lsc_c = lsc_at(xu as u32, yu as u32).max(1e-4);
                    let opp_eff = wb[(2 - c) as usize].max(1e-4) * lsc_c;
                    let sig2_opp = ns * g.max(eps) * opp_eff + no * opp_eff * opp_eff;
                    let e_diag = 0.5 * (dp * dp + dq * dq);
                    let ud = ((e_diag - 10.0 * sig2_opp) / (50.0 * sig2_opp).max(1e-12)).clamp(0.0, 1.0);
                    let ad = ud * ud * (3.0 - 2.0 * ud);
                    let opp_iso = if direct_iso {
                        0.25 * (rnw + rne + rsw + rse)
                    } else {
                        g + 0.25 * (nw + se + ne + sw)
                    };
                    opp = opp_iso + (opp - opp_iso) * ad;
                } else {
                    opp = opp.max(0.0);
                }
                let own = at(x, y);
                if c == 0 {
                    row[xu] = [own, g, opp];
                } else {
                    row[xu] = [opp, g, own];
                }
            }
        }
    });
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_rng(seed: &mut u64) -> f32 {
        // xorshift64* -> approximate Gaussian via sum of 6 uniforms - 3 (variance = 0.5) * sqrt(2)
        let mut s = 0.0f32;
        for _ in 0..6 {
            let mut x = *seed;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *seed = x;
            let u = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            s += u;
        }
        (s - 3.0) * std::f32::consts::SQRT_2
    }

    #[test]
    fn dual_demosaic_zero_noise_preserves_crisp_edges() {
        let (w, h) = (64u32, 64u32);
        let cfa = CfaPattern::Rggb;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        // Sharp step edges (vertical, horizontal, diagonal) + checkerboard fine texture.
        for y in 0..h {
            for x in 0..w {
                let col = cfa.color_at(x, y);
                let base = if x < 24 {
                    0.08
                } else if y < 24 {
                    0.65
                } else if x + y > 88 {
                    0.82
                } else if ((x + y) & 1) == 0 {
                    0.45
                } else {
                    0.18
                };
                let gain = match col {
                    0 => 1.15,
                    1 => 1.0,
                    _ => 0.85,
                };
                bayer[(y * w + x) as usize] = base * gain;
            }
        }
        let pure = demosaic_rcd(&bayer, w, h, cfa);
        let dual_zero = demosaic_rcd_with_noise_and_wb(&bayer, w, h, cfa, 0.0, 0.0, [2.1, 1.0, 1.7]);
        let mut max_err = 0.0f32;
        for (a, b) in pure.iter().zip(dual_zero.iter()) {
            for c in 0..3 {
                max_err = max_err.max((a[c] - b[c]).abs());
            }
        }
        assert!(
            max_err <= 1e-6,
            "zero-noise Dual Demosaic must stay identical to pure RCD on crisp edges, max_err={max_err}"
        );
    }

    #[test]
    fn dual_demosaic_high_iso_flat_reduces_variance_vs_pure_rcd() {
        let (w, h) = (96u32, 96u32);
        let cfa = CfaPattern::Rggb;
        let wb = [2.0f32, 1.0, 1.6];
        let base = 0.14f32;
        let ns = 4.0e-4f32;
        let no = 1.5e-4f32;
        let mut seed = 0x5EED_CAFE_BABE_1234u64;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = cfa.color_at(x, y);
                let g_wb = wb[col as usize];
                let sigma = (ns * base * g_wb + no * g_wb * g_wb).sqrt();
                bayer[(y * w + x) as usize] = (base + simple_rng(&mut seed) * sigma).max(0.0);
            }
        }
        let pure = demosaic_rcd_dual(&bayer, w, h, cfa, 0.0, 0.0, wb, false);
        let dual_cd = demosaic_rcd_dual(&bayer, w, h, cfa, ns, no, wb, false);
        let dual_dir = demosaic_rcd_dual(&bayer, w, h, cfa, ns, no, wb, true);

        let stats = |img: &[[f32; 3]]| -> ([f64; 3], [f64; 3], f64, f64, f64) {
            let mut sum = [0.0f64; 3];
            let mut sum_y = 0.0f64;
            let mut sum_rb_opp = [0.0f64; 2];
            let mut n_g = 0.0f64;
            let mut n_r = 0.0f64;
            let mut n_b = 0.0f64;
            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    let p = img[(y * w + x) as usize];
                    let col = cfa.color_at(x, y);
                    if col != 1 {
                        sum[1] += p[1] as f64;
                        n_g += 1.0;
                    }
                    if col == 2 {
                        sum_rb_opp[0] += p[0] as f64;
                        n_b += 1.0;
                    }
                    if col == 0 {
                        sum_rb_opp[1] += p[2] as f64;
                        n_r += 1.0;
                    }
                    sum[0] += p[0] as f64;
                    sum[2] += p[2] as f64;
                    sum_y += (0.25 * p[0] + 0.5 * p[1] + 0.25 * p[2]) as f64;
                }
            }
            let total = ((h - 8) * (w - 8)) as f64;
            let mean = [sum[0] / total, sum[1] / n_g, sum[2] / total];
            let mean_y = sum_y / total;
            let m_ropp = sum_rb_opp[0] / n_b;
            let m_bopp = sum_rb_opp[1] / n_r;
            let mut var = [0.0f64; 3];
            let mut var_y = 0.0f64;
            let mut v_ropp = 0.0f64;
            let mut v_bopp = 0.0f64;
            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    let p = img[(y * w + x) as usize];
                    let col = cfa.color_at(x, y);
                    if col != 1 {
                        let d = p[1] as f64 - mean[1];
                        var[1] += d * d;
                    }
                    if col == 2 {
                        let d = p[0] as f64 - m_ropp;
                        v_ropp += d * d;
                    }
                    if col == 0 {
                        let d = p[2] as f64 - m_bopp;
                        v_bopp += d * d;
                    }
                    let dr = p[0] as f64 - mean[0];
                    let db = p[2] as f64 - mean[2];
                    let dy = (0.25 * p[0] + 0.5 * p[1] + 0.25 * p[2]) as f64 - mean_y;
                    var[0] += dr * dr;
                    var[2] += db * db;
                    var_y += dy * dy;
                }
            }
            (
                mean,
                [var[0] / total, var[1] / n_g, var[2] / total],
                var_y / total,
                v_ropp / n_b,
                v_bopp / n_r,
            )
        };

        let (m_pure, v_pure, y_pure, ropp_pure, bopp_pure) = stats(&pure);
        let (m_cd, v_cd, y_cd, ropp_cd, bopp_cd) = stats(&dual_cd);
        let (m_dir, v_dir, y_dir, ropp_dir, bopp_dir) = stats(&dual_dir);
        assert!(
            v_cd[1] < v_pure[1] * 0.60 && ropp_cd < ropp_pure * 0.80 && bopp_cd < bopp_pure * 0.70,
            "color-diff Dual Demosaic variance check failed: pure=({v_pure:?}, ropp={ropp_pure:.3e}, bopp={bopp_pure:.3e}) cd=({v_cd:?}, ropp={ropp_cd:.3e}, bopp={bopp_cd:.3e})"
        );
        assert!(
            y_cd < y_pure * 0.80,
            "expected >=20% luma variance drop (cd mode): pure={y_pure:.3e}, cd={y_cd:.3e}"
        );
        assert!(
            v_dir[1] < v_pure[1] * 0.42
                && v_dir[0] < v_pure[0] * 0.92
                && v_dir[2] < v_pure[2] * 0.85
                && ropp_dir < ropp_pure * 0.72
                && bopp_dir < bopp_pure * 0.62
                && y_dir < y_pure * 0.55,
            "direct-iso Dual Demosaic variance check failed: pure=({v_pure:?}, Y={y_pure:.3e}) dir=({v_dir:?}, Y={y_dir:.3e}, ropp={ropp_dir:.3e}, bopp={bopp_dir:.3e})"
        );
        for c in 0..3 {
            assert!(
                (m_cd[c] - m_pure[c]).abs() < 0.005 && (m_dir[c] - m_pure[c]).abs() < 0.005,
                "unbiased mean violated on channel {c}: pure={:.5}, cd={:.5}, dir={:.5}",
                m_pure[c],
                m_cd[c],
                m_dir[c]
            );
        }
        eprintln!(
            "Dual Demosaic ISO1600 flat: G@RB -{:.1}% (cd) / -{:.1}% (dir) | Y -{:.1}% (cd) / -{:.1}% (dir) | R@B -{:.1}%/-{:.1}% | B@R -{:.1}%/-{:.1}%",
            (1.0 - v_cd[1] / v_pure[1]) * 100.0,
            (1.0 - v_dir[1] / v_pure[1]) * 100.0,
            (1.0 - y_cd / y_pure) * 100.0,
            (1.0 - y_dir / y_pure) * 100.0,
            (1.0 - ropp_cd / ropp_pure) * 100.0,
            (1.0 - ropp_dir / ropp_pure) * 100.0,
            (1.0 - bopp_cd / bopp_pure) * 100.0,
            (1.0 - bopp_dir / bopp_pure) * 100.0,
        );
    }

    #[test]
    fn dynamic_hot_pixel_kills_1x1_and_1x2_iso12800_spikes_and_clears_sat() {
        let (w, h) = (64u32, 64u32);
        let cfa = CfaPattern::Rggb;
        let wb_hi = [2.5f32, 1.0, 1.8];
        let ns = 1.6e-3f32;
        let no = 4.0e-5f32;
        let bg = 0.015f32;
        let mut bayer = vec![bg; (w * h) as usize];
        let mut sat = vec![0.0f32; (w * h) as usize];

        // 1x1 isolated hot pixels on R(16,16), G(25,16), B(33,17) including 100%-saturated R!
        bayer[(16 * w + 16) as usize] = 1.80;
        sat[(16 * w + 16) as usize] = 1.0;
        bayer[(16 * w + 25) as usize] = 0.65;
        bayer[(17 * w + 33) as usize] = 0.90;

        // 1x2 adjacent cross-CFA hot pair (R+G at (20,30) & (21,30))
        bayer[(30 * w + 20) as usize] = 0.70;
        bayer[(30 * w + 21) as usize] = 0.55;

        // 1x2 diagonal same-CFA G+G hot pair at (41,40) & (42,41)
        bayer[(40 * w + 41) as usize] = 0.50;
        bayer[(41 * w + 42) as usize] = 0.48;

        // Dead cold pixels on bright neutral patch (rows 48..60): BOTH R(18,54) AND G(19,54)!
        // Plus 100%-saturated Red hot pixel on midtone gray patch (rows 48..60, cols 34..54, bg=0.45)
        // under high daylight WB [2.5, 1.0, 1.8] (regression guard for cross-WB baseline parity!).
        for y in 48..60 {
            for x in 10..26 {
                bayer[(y * w + x) as usize] = 0.50;
            }
            for x in 34..54 {
                bayer[(y * w + x) as usize] = 0.45;
            }
        }
        bayer[(54 * w + 18) as usize] = 0.0; // Dead R
        bayer[(54 * w + 23) as usize] = 0.0; // Dead G (odd x, even y -> G)
        bayer[(54 * w + 44) as usize] = 2.50; // 100%-sat hot R on midtone 0.45 wall
        sat[(54 * w + 44) as usize] = 1.0;

        suppress_dynamic_hot_pixels_with_lsc(
            &mut bayer,
            Some(&mut sat),
            w,
            h,
            cfa,
            ns,
            no,
            wb_hi,
            |_, _| 1.0,
        );

        for &(px, py, expect) in &[
            (16u32, 16u32, bg),
            (25, 16, bg),
            (33, 17, bg),
            (20, 30, bg),
            (21, 30, bg),
            (41, 40, bg),
            (42, 41, bg),
            (18, 54, 0.50),
            (23, 54, 0.50),
            (44, 54, 0.45),
        ] {
            let v = bayer[(py * w + px) as usize];
            assert!(
                (v - expect).abs() < 0.01,
                "defect at ({px},{py}) not suppressed: got {v:.4}, expected {expect:.4}"
            );
        }
        assert_eq!(sat[(16 * w + 16) as usize], 0.0, "saturated hot pixel must clear sat_mask");
        assert_eq!(sat[(54 * w + 44) as usize], 0.0, "midtone saturated hot R must clear sat_mask");
    }

    #[test]
    fn dynamic_hot_pixel_preserves_optical_star_and_1px_lines() {
        let (w, h) = (64u32, 64u32);
        let cfa = CfaPattern::Rggb;
        let wb = [2.0f32, 1.0, 1.6];
        let ns = 8.0e-4f32;
        let no = 2.0e-5f32;
        let mut bayer = vec![0.01f32; (w * h) as usize];

        // 1. Diffraction-limited optical point star (sigma_psf = 1.0 px) centered at (20, 20)
        for y in 16..=24 {
            for x in 16..=24 {
                let r2 = ((x as f32 - 20.0).powi(2) + (y as f32 - 20.0).powi(2)) as f32;
                bayer[(y * w + x) as usize] = 0.01 + 0.95 * (-0.5 * r2).exp();
            }
        }
        // 2. Crisp 1px bright horizontal wire at y = 40
        for x in 8..56 {
            bayer[(40 * w + x) as usize] = 0.85;
        }
        // 3. Crisp 1px dark hairline on bright background at y = 52
        for y in 46..58 {
            for x in 8..56 {
                bayer[(y * w + x) as usize] = 0.65;
            }
        }
        for x in 8..56 {
            bayer[(52 * w + x) as usize] = 0.02;
        }

        let before = bayer.clone();
        suppress_dynamic_hot_pixels_with_lsc(&mut bayer, None, w, h, cfa, ns, no, wb, |_, _| 1.0);

        assert_eq!(bayer[(20 * w + 20) as usize], before[(20 * w + 20) as usize], "optical star peak clipped!");
        assert_eq!(bayer[(40 * w + 32) as usize], before[(40 * w + 32) as usize], "1px bright wire clipped!");
        assert_eq!(bayer[(52 * w + 32) as usize], before[(52 * w + 32) as usize], "1px dark hairline erased!");

        // 4. Tungsten WB (wb_b = 3.2) clipped 3x3 white specular glint centered on B(19, 19)
        let wb_tung = [1.4f32, 1.0, 3.2];
        let mut tb = vec![0.02f32; (w * h) as usize];
        let mut tsat = vec![0.0f32; (w * h) as usize];
        for y in 18..=20 {
            for x in 18..=20 {
                let col = cfa.color_at(x, y) as usize;
                tb[(y * w + x) as usize] = 1.0 * wb_tung[col];
                tsat[(y * w + x) as usize] = 1.0;
            }
        }
        // 5. Pure monochromatic Red optical LED (G = B = bg, sigma = 1.0 px) centered on R(44, 20)
        for y in 16..=24 {
            for x in 40..=48 {
                if cfa.color_at(x, y) == 0 {
                    let r2 = ((x as f32 - 44.0).powi(2) + (y as f32 - 20.0).powi(2)) as f32;
                    tb[(y * w + x) as usize] = 0.02 + 1.4 * (-0.5 * r2).exp();
                }
            }
        }
        // 6. 2x2 black dot + 26.5-deg sloped 1px dark wire on bright background (rows 34..60)
        for y in 34..60 {
            for x in 6..58 {
                tb[(y * w + x) as usize] = 0.65;
            }
        }
        for dy in 0..2 {
            for dx in 0..2 {
                tb[((42 + dy) * w + (20 + dx)) as usize] = 0.01;
            }
        }
        for dx in 0..24u32 {
            let x = 28 + dx;
            let y = 40 + dx / 2;
            tb[(y * w + x) as usize] = 0.01;
        }
        let tb_before = tb.clone();
        suppress_dynamic_hot_pixels_with_lsc(
            &mut tb,
            Some(&mut tsat),
            w,
            h,
            cfa,
            ns,
            no,
            wb_tung,
            |_, _| 1.0,
        );
        assert_eq!(tb[(19 * w + 19) as usize], tb_before[(19 * w + 19) as usize], "tungsten clipped specular wiped!");
        assert_eq!(tsat[(19 * w + 19) as usize], 1.0, "tungsten clipped specular sat_mask cleared!");
        assert_eq!(tb[(20 * w + 44) as usize], tb_before[(20 * w + 44) as usize], "pure red optical LED decapitated!");
        for dy in 0..2 {
            for dx in 0..2 {
                assert_eq!(
                    tb[((42 + dy) * w + (20 + dx)) as usize],
                    0.01,
                    "2x2 black dot pixel ({dx},{dy}) erased!"
                );
            }
        }
        for dx in 4..20u32 {
            let x = 28 + dx;
            let y = 40 + dx / 2;
            assert_eq!(tb[(y * w + x) as usize], 0.01, "26.5-deg dark wire erased at ({x},{y})!");
        }
    }

    #[test]
    fn dynamic_hot_pixel_preserves_natural_iso12800_gaussian_grain() {
        let (w, h) = (96u32, 96u32);
        let cfa = CfaPattern::Rggb;
        let wb = [2.0f32, 1.0, 1.6];
        let ns = 1.6e-3f32;
        let no = 5.0e-5f32;
        let base = 0.08f32;
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = cfa.color_at(x, y);
                let g_wb = wb[col as usize];
                let sigma = (ns * base * g_wb + no * g_wb * g_wb).sqrt();
                bayer[(y * w + x) as usize] = base + simple_rng(&mut seed) * sigma;
            }
        }
        let before = bayer.clone();
        suppress_dynamic_hot_pixels_with_lsc(&mut bayer, None, w, h, cfa, ns, no, wb, |_, _| 1.0);
        let changed = bayer
            .iter()
            .zip(before.iter())
            .filter(|(a, b)| (*a - *b).abs() > 1e-7)
            .count();
        let frac = changed as f64 / bayer.len() as f64;
        assert!(
            frac < 0.001,
            "too many false positives on pure ISO12800 Gaussian grain: {changed}/{} ({:.3}%)",
            bayer.len(),
            frac * 100.0
        );
    }
}
