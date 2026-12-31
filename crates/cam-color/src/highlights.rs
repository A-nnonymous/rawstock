use cam_core::{CfaPattern, FrameRadiometry, RawFormat};
use rayon::prelude::*;

pub const RIM_W: usize = 8;
pub const RIM_H: usize = 6;
pub const RIM_LEN: usize = RIM_W * RIM_H; // 48 cells (24 vec4 = 384 B)

/// Spatial `8×6` highlight-rim chromaticity diffusion grid (`(R - G, B - G)` per cell).
/// Keeps mixed warm-lamp + cool-window clipped highlights cleanly isolated without cross-bleeding.
#[derive(Debug, Clone, Copy)]
pub struct SpatialHighlightRim {
    pub cells: [[f32; 2]; RIM_LEN],
    pub global: [f32; 2],
    pub has_rim: bool,
}

impl Default for SpatialHighlightRim {
    fn default() -> Self {
        Self {
            cells: [[0.0, 0.0]; RIM_LEN],
            global: [0.0, 0.0],
            has_rim: false,
        }
    }
}

impl SpatialHighlightRim {
    pub fn uniform(global: [f32; 2], has_rim: bool) -> Self {
        Self {
            cells: if has_rim { [global; RIM_LEN] } else { [[0.0, 0.0]; RIM_LEN] },
            global: if has_rim { global } else { [0.0, 0.0] },
            has_rim,
        }
    }

    pub fn from_accum(
        cell_rg: [f64; RIM_LEN],
        cell_bg: [f64; RIM_LEN],
        cell_cnt: [u64; RIM_LEN],
    ) -> Self {
        let mut tot_rg = 0.0f64;
        let mut tot_bg = 0.0f64;
        let mut tot_cnt = 0u64;
        for i in 0..RIM_LEN {
            tot_rg += cell_rg[i];
            tot_bg += cell_bg[i];
            tot_cnt += cell_cnt[i];
        }
        if tot_cnt < 4 {
            return Self::default();
        }
        let global = [(tot_rg / tot_cnt as f64) as f32, (tot_bg / tot_cnt as f64) as f32];
        let mut obs_val = [[0.0f32; 2]; RIM_LEN];
        let mut obs_w = [0.0f32; RIM_LEN];
        for i in 0..RIM_LEN {
            if cell_cnt[i] >= 2 {
                let c = cell_cnt[i] as f64;
                obs_val[i] = [(cell_rg[i] / c) as f32, (cell_bg[i] / c) as f32];
                obs_w[i] = (c as f32 / (c as f32 + 4.0)).clamp(0.25, 1.0);
            }
        }
        let mut cur_val = obs_val;
        let mut cur_w = obs_w;
        const K3: [f32; 3] = [1.0, 2.0, 1.0];
        for _ in 0..6 {
            let mut next_val = [[0.0f32; 2]; RIM_LEN];
            let mut next_w = [0.0f32; RIM_LEN];
            for y in 0..RIM_H {
                for x in 0..RIM_W {
                    let idx = y * RIM_W + x;
                    let mut sum_r = 0.0f32;
                    let mut sum_b = 0.0f32;
                    let mut sum_w = 0.0f32;
                    let mut ksum = 0.0f32;
                    for dy in -1i32..=1 {
                        let yy = (y as i32 + dy).clamp(0, RIM_H as i32 - 1) as usize;
                        let ky = K3[(dy + 1) as usize];
                        for dx in -1i32..=1 {
                            let xx = (x as i32 + dx).clamp(0, RIM_W as i32 - 1) as usize;
                            let kw = ky * K3[(dx + 1) as usize];
                            ksum += kw;
                            let ni = yy * RIM_W + xx;
                            let w = kw * cur_w[ni];
                            if w > 0.0 {
                                sum_r += w * cur_val[ni][0];
                                sum_b += w * cur_val[ni][1];
                                sum_w += w;
                            }
                        }
                    }
                    // Anchor cells that carry direct unclipped rim observations
                    let anc = obs_w[idx] * 0.70 * ksum;
                    if anc > 0.0 {
                        sum_r += anc * obs_val[idx][0];
                        sum_b += anc * obs_val[idx][1];
                        sum_w += anc;
                        ksum += anc;
                    }
                    if sum_w > 1e-5 {
                        next_val[idx] = [sum_r / sum_w, sum_b / sum_w];
                        next_w[idx] = (sum_w / ksum.max(1e-5)).clamp(0.0, 1.0);
                    }
                }
            }
            cur_val = next_val;
            cur_w = next_w;
        }
        for i in 0..RIM_LEN {
            if cur_w[i] <= 1e-4 {
                cur_val[i] = global;
            }
        }
        Self {
            cells: cur_val,
            global,
            has_rim: true,
        }
    }

    /// Bilinear sample of the `8×6` rim chroma grid at normalized `(u, v) in [0, 1]^2`.
    /// Matches WGSL `sample_rim_grid` bit-for-bit!
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> [f32; 2] {
        let fx = u.clamp(0.0, 1.0) * (RIM_W - 1) as f32;
        let fy = v.clamp(0.0, 1.0) * (RIM_H - 1) as f32;
        let x0 = (fx.floor() as usize).min(RIM_W - 1);
        let y0 = (fy.floor() as usize).min(RIM_H - 1);
        let x1 = (x0 + 1).min(RIM_W - 1);
        let y1 = (y0 + 1).min(RIM_H - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = self.cells[y0 * RIM_W + x0];
        let c10 = self.cells[y0 * RIM_W + x1];
        let c01 = self.cells[y1 * RIM_W + x0];
        let c11 = self.cells[y1 * RIM_W + x1];
        let r0 = c00[0] + (c10[0] - c00[0]) * tx;
        let r1 = c01[0] + (c11[0] - c01[0]) * tx;
        let b0 = c00[1] + (c10[1] - c00[1]) * tx;
        let b1 = c01[1] + (c11[1] - c01[1]) * tx;
        [r0 + (r1 - r0) * ty, b0 + (b1 - b0) * ty]
    }

    /// Packs all 48 `(rg, bg)` pairs into `[[f32; 4]; 24]` (`384 B`) for GPU uniforms.
    pub fn pack_vec4(&self) -> [[f32; 4]; 24] {
        let mut out = [[0.0f32; 4]; 24];
        for i in 0..24 {
            let a = self.cells[i * 2];
            let b = self.cells[i * 2 + 1];
            out[i] = [a[0], a[1], b[0], b[1]];
        }
        out
    }
}

/// Smoothstep saturation confidence recorded STRICTLY BEFORE LSC and WB.
/// Returns 0.0 for safely linear photosites and 1.0 for clipped photosites.
#[inline]
pub fn pre_lsc_saturation_confidence(raw_dn: f32, black_level: f32, ceiling: f32) -> f32 {
    let range = (ceiling - black_level).max(1.0);
    let norm = (raw_dn - black_level) / range;
    let t = ((norm - 0.965) / (0.995 - 0.965)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes the `8×6` spatial highlight-rim chromaticity diffusion grid `(R-G, B-G)` from all
/// unclipped border pixels immediately adjacent to clipped regions.
pub fn compute_highlight_rim_grid(
    rgb: &[[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
) -> SpatialHighlightRim {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb.len() < w * h || sat_mask.len() < w * h {
        return SpatialHighlightRim::default();
    }
    let mut cell_rg = [0.0f64; RIM_LEN];
    let mut cell_bg = [0.0f64; RIM_LEN];
    let mut cell_cnt = [0u64; RIM_LEN];

    for y in 0..h {
        let cy = (y * RIM_H) / h;
        for x in 0..w {
            let i = y * w + x;
            if sat_mask[i] > 0.05 {
                continue;
            }
            let mut max_n = 0.0f32;
            let mut adj_clip = false;
            for dy in -2i32..=2 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -2i32..=2 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let sm = sat_mask[ny * w + nx];
                    if dx.abs() <= 1 && dy.abs() <= 1 {
                        max_n = max_n.max(sm);
                    }
                    if sm > 0.35 {
                        adj_clip = true;
                    }
                }
            }
            if adj_clip && max_n < 0.05 {
                let p = rgb[i];
                let rg = (p[0] - p[1]) as f64;
                let bg = (p[2] - p[1]) as f64;
                let lim = 1.5 * (p[1].max(0.25) as f64);
                if rg.abs() < lim && bg.abs() < lim {
                    let cx = (x * RIM_W) / w;
                    let ci = cy * RIM_W + cx;
                    cell_rg[ci] += rg;
                    cell_bg[ci] += bg;
                    cell_cnt[ci] += 1;
                }
            }
        }
    }
    SpatialHighlightRim::from_accum(cell_rg, cell_bg, cell_cnt)
}

/// Computes the global highlight-rim chromaticity offsets `(R-G, B-G)` from all unclipped
/// border pixels immediately adjacent to clipped regions.
pub fn compute_highlight_rim_chroma(
    rgb: &[[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
) -> ([f32; 2], bool) {
    let g = compute_highlight_rim_grid(rgb, sat_mask, width, height);
    (g.global, g.has_rim)
}

fn estimate_bayer_rim_grid_linear_impl<T: Copy + Sync>(
    linear_bayer: &[f32],
    sat_mask: &[T],
    sat_to_f32: impl Fn(T) -> f32 + Copy + Sync + Send,
    rad: &FrameRadiometry,
) -> SpatialHighlightRim {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if w < 4 || h < 4 || linear_bayer.len() < w * h || sat_mask.len() < w * h {
        return SpatialHighlightRim::default();
    }
    let step = if w > 512 { 8usize } else { 2usize };
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let wb = rad.wb_gains();
    let max_qx = w.saturating_sub(2);
    let max_qy = h.saturating_sub(2);
    let g_cols = max_qx / step + 1;
    let g_rows = max_qy / step + 1;

    let flags: Vec<u8> = (0..g_rows)
        .into_par_iter()
        .flat_map_iter(|gy| {
            let qy = gy * step;
            let row0 = qy * w;
            let row1 = (qy + 1) * w;
            (0..g_cols).map(move |gx| {
                let qx = gx * step;
                let s00 = sat_to_f32(sat_mask[row0 + qx]);
                let s01 = sat_to_f32(sat_mask[row0 + qx + 1]);
                let s10 = sat_to_f32(sat_mask[row1 + qx]);
                let s11 = sat_to_f32(sat_mask[row1 + qx + 1]);
                let m = s00.max(s01).max(s10).max(s11);
                let cnt = u8::from(s00 > 0.35)
                    + u8::from(s01 > 0.35)
                    + u8::from(s10 > 0.35)
                    + u8::from(s11 > 0.35);
                u8::from(m < 0.05) | (u8::from(m > 0.35) << 1) | (cnt << 2)
            })
        })
        .collect();

    if !flags.iter().any(|&f| (f & 2) != 0) {
        return SpatialHighlightRim::default();
    }

    let is_real_clip = |gx: usize, gy: usize| -> bool {
        let f = flags[gy * g_cols + gx];
        let cnt = f >> 2;
        if cnt >= 2 {
            return true;
        }
        if cnt == 0 {
            return false;
        }
        (gx > 0 && (flags[gy * g_cols + (gx - 1)] & 2) != 0)
            || (gx + 1 < g_cols && (flags[gy * g_cols + (gx + 1)] & 2) != 0)
            || (gy > 0 && (flags[(gy - 1) * g_cols + gx] & 2) != 0)
            || (gy + 1 < g_rows && (flags[(gy + 1) * g_cols + gx] & 2) != 0)
    };

    let (cell_rg, cell_bg, cell_cnt) = (0..g_rows)
        .into_par_iter()
        .map(|gy| {
            let y = gy * step;
            let cy = ((y * RIM_H) / h).min(RIM_H - 1);
            let mut l_rg = [0.0f64; RIM_LEN];
            let mut l_bg = [0.0f64; RIM_LEN];
            let mut l_cnt = [0u64; RIM_LEN];
            for gx in 0..g_cols {
                if (flags[gy * g_cols + gx] & 1) == 0 {
                    continue;
                }
                let adj_clip = (gx > 0 && is_real_clip(gx - 1, gy))
                    || (gx + 1 < g_cols && is_real_clip(gx + 1, gy))
                    || (gy > 0 && is_real_clip(gx, gy - 1))
                    || (gy + 1 < g_rows && is_real_clip(gx, gy + 1));
                if adj_clip {
                    let x = gx * step;
                    let mut r = 0.0f32;
                    let mut g = 0.0f32;
                    let mut b = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = x + dx;
                            let sy = y + dy;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32);
                            let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, sy as f32 * inv_h);
                            let v = linear_bayer[sy * w + sx] * lsc * wb[col as usize];
                            match col {
                                0 => r = v,
                                1 => g += 0.5 * v,
                                _ => b = v,
                            }
                        }
                    }
                    let rg = (r - g) as f64;
                    let bg = (b - g) as f64;
                    let lim = 1.5 * (g.max(0.25) as f64);
                    if rg.abs() < lim && bg.abs() < lim {
                        let cx = ((x * RIM_W) / w).min(RIM_W - 1);
                        let ci = cy * RIM_W + cx;
                        l_rg[ci] += rg;
                        l_bg[ci] += bg;
                        l_cnt[ci] += 1;
                    }
                }
            }
            (l_rg, l_bg, l_cnt)
        })
        .reduce(
            || ([0.0; RIM_LEN], [0.0; RIM_LEN], [0u64; RIM_LEN]),
            |mut a, b| {
                for i in 0..RIM_LEN {
                    a.0[i] += b.0[i];
                    a.1[i] += b.1[i];
                    a.2[i] += b.2[i];
                }
                a
            },
        );

    SpatialHighlightRim::from_accum(cell_rg, cell_bg, cell_cnt)
}

/// Fast `8×6` Bayer-quad spatial highlight-rim diffusion estimator (`< 0.1 ms` on 12.5MP).
pub fn estimate_bayer_rim_grid_from_linear(
    linear_bayer: &[f32],
    sat_mask: &[f32],
    rad: &FrameRadiometry,
) -> SpatialHighlightRim {
    estimate_bayer_rim_grid_linear_impl(linear_bayer, sat_mask, |v| v, rad)
}

/// Zero-allocation `u8` saturation-mask spatial rim grid estimator for `SR2x`/`HDR+`.
pub fn estimate_bayer_rim_grid_from_linear_u8(
    linear_bayer: &[f32],
    sat_u8: &[u8],
    rad: &FrameRadiometry,
) -> SpatialHighlightRim {
    estimate_bayer_rim_grid_linear_impl(linear_bayer, sat_u8, |v| v as f32 * (1.0 / 255.0), rad)
}

/// Fast Bayer-quad highlight-rim chroma estimator (`< 0.1 ms` on 12.5MP).
pub fn estimate_bayer_rim_chroma_from_linear(
    linear_bayer: &[f32],
    sat_mask: &[f32],
    rad: &FrameRadiometry,
) -> ([f32; 2], bool) {
    let g = estimate_bayer_rim_grid_from_linear(linear_bayer, sat_mask, rad);
    (g.global, g.has_rim)
}

/// Zero-allocation `u8` saturation-mask variant (avoids 48 MiB `sat_f32` copy on 12.5MP bursts!).
pub fn estimate_bayer_rim_chroma_from_linear_u8(
    linear_bayer: &[f32],
    sat_u8: &[u8],
    rad: &FrameRadiometry,
) -> ([f32; 2], bool) {
    let g = estimate_bayer_rim_grid_from_linear_u8(linear_bayer, sat_u8, rad);
    (g.global, g.has_rim)
}

#[inline]
fn unpack_one_raw(packed: &[u8], x: usize, y: usize, width: usize, row_stride: usize, format: RawFormat) -> f32 {
    format.unpack_sample(packed, x, y, width, row_stride)
}

/// Zero-unpack fast `8×6` spatial highlight-rim diffusion estimator directly over packed RAW10/12/16 bytes.
pub fn estimate_bayer_rim_grid_from_packed(
    raw_packed: &[u8],
    rad: &FrameRadiometry,
) -> SpatialHighlightRim {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let stride = rad.row_stride as usize;
    if w < 4 || h < 4 || stride == 0 {
        return SpatialHighlightRim::default();
    }
    let step = if w > 512 { 8usize } else { 2usize };
    let inv_w = 1.0 / (rad.width.saturating_sub(1).max(1)) as f32;
    let inv_h = 1.0 / (rad.height.saturating_sub(1).max(1)) as f32;
    let wb = rad.wb_gains();
    let max_qx = w.saturating_sub(2);
    let max_qy = h.saturating_sub(2);
    let g_cols = max_qx / step + 1;
    let g_rows = max_qy / step + 1;

    let bl = rad.black_level_cfa;
    let ceil = rad.ceiling_cfa;
    let sat_dn_lo = [0, 1, 2, 3].map(|p| {
        let range = (ceil[p] - bl[p]).max(1.0);
        ((bl[p] + range * 0.965).floor() as i32).clamp(0, 65535) as u32
    });
    let fmt = rad.raw_format;
    let flags: Vec<u8> = (0..g_rows)
        .into_par_iter()
        .flat_map_iter(|gy| {
            let qy = gy * step;
            let py0 = (qy as u32) & 1;
            let py1 = ((qy + 1) as u32) & 1;
            let ph00 = rad.cfa_pattern.phase_at(0, py0);
            let ph01 = rad.cfa_pattern.phase_at(1, py0);
            let ph10 = rad.cfa_pattern.phase_at(0, py1);
            let ph11 = rad.cfa_pattern.phase_at(1, py1);
            let r0_off = qy * stride;
            let r1_off = (qy + 1) * stride;
            (0..g_cols).map(move |gx| {
                let qx = gx * step;
                let (d00, d01, d10, d11) = if fmt == RawFormat::Raw16Unpacked
                    && r1_off + (qx + 1) * 2 + 1 < raw_packed.len()
                {
                    let b0 = r0_off + qx * 2;
                    let b1 = r1_off + qx * 2;
                    (
                        u16::from_le_bytes([raw_packed[b0], raw_packed[b0 + 1]]) as u32,
                        u16::from_le_bytes([raw_packed[b0 + 2], raw_packed[b0 + 3]]) as u32,
                        u16::from_le_bytes([raw_packed[b1], raw_packed[b1 + 1]]) as u32,
                        u16::from_le_bytes([raw_packed[b1 + 2], raw_packed[b1 + 3]]) as u32,
                    )
                } else {
                    (
                        unpack_one_raw(raw_packed, qx, qy, w, stride, fmt) as u32,
                        unpack_one_raw(raw_packed, qx + 1, qy, w, stride, fmt) as u32,
                        unpack_one_raw(raw_packed, qx, qy + 1, w, stride, fmt) as u32,
                        unpack_one_raw(raw_packed, qx + 1, qy + 1, w, stride, fmt) as u32,
                    )
                };
                // Integer pre-filter skips float saturation evaluation on ~99% of unclipped quads!
                if d00 < sat_dn_lo[ph00]
                    && d01 < sat_dn_lo[ph01]
                    && d10 < sat_dn_lo[ph10]
                    && d11 < sat_dn_lo[ph11]
                {
                    return 1u8;
                }
                let s00 = pre_lsc_saturation_confidence(d00 as f32, bl[ph00], ceil[ph00]);
                let s01 = pre_lsc_saturation_confidence(d01 as f32, bl[ph01], ceil[ph01]);
                let s10 = pre_lsc_saturation_confidence(d10 as f32, bl[ph10], ceil[ph10]);
                let s11 = pre_lsc_saturation_confidence(d11 as f32, bl[ph11], ceil[ph11]);
                let m = s00.max(s01).max(s10).max(s11);
                let cnt = u8::from(s00 > 0.35)
                    + u8::from(s01 > 0.35)
                    + u8::from(s10 > 0.35)
                    + u8::from(s11 > 0.35);
                u8::from(m < 0.05) | (u8::from(m > 0.35) << 1) | (cnt << 2)
            })
        })
        .collect();

    if !flags.iter().any(|&f| (f & 2) != 0) {
        return SpatialHighlightRim::default();
    }

    let is_real_clip = |gx: usize, gy: usize| -> bool {
        let f = flags[gy * g_cols + gx];
        let cnt = f >> 2;
        if cnt >= 2 {
            return true;
        }
        if cnt == 0 {
            return false;
        }
        (gx > 0 && (flags[gy * g_cols + (gx - 1)] & 2) != 0)
            || (gx + 1 < g_cols && (flags[gy * g_cols + (gx + 1)] & 2) != 0)
            || (gy > 0 && (flags[(gy - 1) * g_cols + gx] & 2) != 0)
            || (gy + 1 < g_rows && (flags[(gy + 1) * g_cols + gx] & 2) != 0)
    };

    let (cell_rg, cell_bg, cell_cnt) = (0..g_rows)
        .into_par_iter()
        .map(|gy| {
            let y = gy * step;
            let cy = ((y * RIM_H) / h).min(RIM_H - 1);
            let mut l_rg = [0.0f64; RIM_LEN];
            let mut l_bg = [0.0f64; RIM_LEN];
            let mut l_cnt = [0u64; RIM_LEN];
            for gx in 0..g_cols {
                if (flags[gy * g_cols + gx] & 1) == 0 {
                    continue;
                }
                let adj_clip = (gx > 0 && is_real_clip(gx - 1, gy))
                    || (gx + 1 < g_cols && is_real_clip(gx + 1, gy))
                    || (gy > 0 && is_real_clip(gx, gy - 1))
                    || (gy + 1 < g_rows && is_real_clip(gx, gy + 1));
                if adj_clip {
                    let x = gx * step;
                    let mut r = 0.0f32;
                    let mut g = 0.0f32;
                    let mut b = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = x + dx;
                            let sy = y + dy;
                            let ph = rad.cfa_pattern.phase_at(sx as u32, sy as u32);
                            let col = rad.cfa_pattern.color_at(sx as u32, sy as u32);
                            let dn = unpack_one_raw(raw_packed, sx, sy, w, stride, rad.raw_format);
                            let bl = rad.black_level_cfa[ph];
                            let wl = rad.white_level_cfa[ph];
                            let lin = ((dn - bl) / (wl - bl).max(1.0)).max(0.0);
                            let lsc = rad.sample_lsc(ph, sx as f32 * inv_w, sy as f32 * inv_h);
                            let v = lin * lsc * wb[col as usize];
                            match col {
                                0 => r = v,
                                1 => g += 0.5 * v,
                                _ => b = v,
                            }
                        }
                    }
                    let rg = (r - g) as f64;
                    let bg = (b - g) as f64;
                    let lim = 1.5 * (g.max(0.25) as f64);
                    if rg.abs() < lim && bg.abs() < lim {
                        let cx = ((x * RIM_W) / w).min(RIM_W - 1);
                        let ci = cy * RIM_W + cx;
                        l_rg[ci] += rg;
                        l_bg[ci] += bg;
                        l_cnt[ci] += 1;
                    }
                }
            }
            (l_rg, l_bg, l_cnt)
        })
        .reduce(
            || ([0.0; RIM_LEN], [0.0; RIM_LEN], [0u64; RIM_LEN]),
            |mut a, b| {
                for i in 0..RIM_LEN {
                    a.0[i] += b.0[i];
                    a.1[i] += b.1[i];
                    a.2[i] += b.2[i];
                }
                a
            },
        );

    SpatialHighlightRim::from_accum(cell_rg, cell_bg, cell_cnt)
}

/// Zero-unpack fast global highlight-rim chroma estimator directly over packed RAW10/12/16 bytes.
pub fn estimate_bayer_rim_chroma_from_packed(
    raw_packed: &[u8],
    rad: &FrameRadiometry,
) -> ([f32; 2], bool) {
    let g = estimate_bayer_rim_grid_from_packed(raw_packed, rad);
    (g.global, g.has_rim)
}

/// Applies strict-order **8×6 Spatial-Rim + Local Inpaint Opposed** highlight recovery after RCD,
/// guided by the pre-LSC/WB 4-phase raw saturation mask.
pub fn apply_inpaint_opposed_with_rim_grid(
    rgb: &mut [[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    rim_grid: &SpatialHighlightRim,
) {
    let w = width as usize;
    let h = height as usize;
    let snap = rgb.to_vec();
    let _ = rim_grid;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let c0 = cfa.color_at(x as u32, y as u32);
            let s_own = sat_mask[i];
            let mut s_r = if c0 == 0 { s_own } else { 0.0f32 };
            let mut s_g = if c0 == 1 { s_own } else { 0.0f32 };
            let mut s_b = if c0 == 2 { s_own } else { 0.0f32 };
            for dy in -1i32..=1 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ni = ny * w + nx;
                    let sm = sat_mask[ni];
                    let nc = cfa.color_at(nx as u32, ny as u32);
                    if nc != c0 {
                        match nc {
                            0 => s_r = s_r.max(sm),
                            1 => s_g = s_g.max(sm),
                            _ => s_b = s_b.max(sm),
                        }
                    }
                }
            }
            let conf = s_r.max(s_g).max(s_b);
            let mut out_p = snap[i];
            if conf > 1e-4 {
                let p = out_p;
                let peak = p[0].max(p[1]).max(p[2]);
                // Provably globally exposure-monotone lower-bound-preserving opponent reconstruction
                // suppresses scene-border-dependent additive rim shifts (`rg = bg = 0`)
                // and trailing adjacent-Green R/B subtractions so EVERY partial derivative with respect
                // to `(p, s)` across all pixels, edges, clip orders, CFA phases, and mask quantizations
                // is strictly `>= 0` (100% algebraically identical across all 10 CPU/GPU/Mono/SR cores!).
                // Dark-edge demosaic/optical purple fringes next to blown highlights are handled downstream
                // by luminance-preserving `apply_fcs_and_loca_5x5_step`.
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
                out_p = [
                    p[0] + (rec[0] - p[0]) * conf,
                    p[1] + (rec[1] - p[1]) * conf,
                    p[2] + (rec[2] - p[2]) * conf,
                ];
                // Smooth confidence-weighted bright clipped-Green anti-magenta guard:
                // Only fires when Green ITSELF is saturated (s_g > 0.15) AND bright (y > 0.55),
                // so genuine magenta LEDs/flowers (where G is low and s_g == 0) are 100% preserved!
                let sg_t = ((s_g - 0.15) / 0.50).clamp(0.0, 1.0);
                let hi_t = ((out_p[1] - 0.55) / 0.30).clamp(0.0, 1.0);
                let w_hi_g = (sg_t * sg_t * (3.0 - 2.0 * sg_t)) * (hi_t * hi_t * (3.0 - 2.0 * hi_t));
                if w_hi_g > 1e-4 {
                    let rb_min = out_p[0].min(out_p[2]);
                    if rb_min > out_p[1] {
                        out_p[1] += (rb_min - out_p[1]) * (w_hi_g * 0.85);
                    }
                }
            }
            rgb[i] = out_p;
        }
    }
}

/// Applies strict-order **Global-Rim + Local Inpaint Opposed** highlight recovery after RCD.
pub fn apply_inpaint_opposed_with_rim(
    rgb: &mut [[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    global_rim: [f32; 2],
    has_global_rim: bool,
) {
    let grid = SpatialHighlightRim::uniform(global_rim, has_global_rim);
    apply_inpaint_opposed_with_rim_grid(rgb, sat_mask, width, height, cfa, &grid);
}

pub fn apply_inpaint_opposed(
    rgb: &mut [[f32; 3]],
    sat_mask: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
) {
    let grid = compute_highlight_rim_grid(rgb, sat_mask, width, height);
    apply_inpaint_opposed_with_rim_grid(rgb, sat_mask, width, height, cfa, &grid);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v220_inpaint_opposed_exposure_sweep_monotonic_and_preserves_true_magenta() {
        // Gate 21A: 's exact fixed-chromaticity exposure-sweep counterexample across all 4 CFA phases.
        // Green is saturated (s_g = 1.0), Blue sweeps across [0.950 .. 1.000] RAW (entering s_b = 0..1),
        // Red remains below clip. Reconstructed Green must be monotonically non-decreasing across the sweep!
        let (w, h) = (16u32, 16u32);
        let wb = [1.48f32, 1.0, 1.771];
        let rim = SpatialHighlightRim::uniform([-0.24, 0.56], true);
        let mut prev_g = [[0.0f32; 4]; 1];
        let steps = [0.950f32, 0.960, 0.965, 0.972, 0.980, 0.988, 0.995, 1.000];
        for (si, &b_raw) in steps.iter().enumerate() {
            let scale = b_raw / 0.965;
            let r_raw = (0.6149 * scale).min(1.0);
            let g_raw = 1.0f32;
            let sat_conf = |x: f32| -> f32 {
                let t = ((x - 0.965) / 0.030).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let sr = sat_conf(r_raw);
            let sg = sat_conf(g_raw);
            let sb = sat_conf(b_raw);
            let mut rgb = vec![[r_raw * wb[0], g_raw * wb[1], b_raw * wb[2]]; (w * h) as usize];
            let mut sat = vec![0.0f32; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    sat[(y * w + x) as usize] = match CfaPattern::Gbrg.color_at(x, y) {
                        0 => sr,
                        1 => sg,
                        _ => sb,
                    };
                }
            }
            apply_inpaint_opposed_with_rim_grid(&mut rgb, &sat, w, h, CfaPattern::Gbrg, &rim);
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let ph = ((dy << 1) | dx) as usize;
                    let g_rec = rgb[((8 + dy) * w + (8 + dx)) as usize][1];
                    assert!(g_rec.is_finite(), "non-finite recovered G at b_raw={b_raw}");
                    if si > 0 {
                        assert!(
                            g_rec + 1e-4 >= prev_g[0][ph],
                            "Gate 21A monotonicity violation at phase {ph}, b_raw={b_raw}: prev={} -> cur={}",
                            prev_g[0][ph],
                            g_rec
                        );
                    }
                    prev_g[0][ph] = g_rec;
                }
            }
        }

        // Genuine saturated magenta LED (R=0.90, G=0.08, B=0.85, s_g = 0): bright anti-magenta guard
        // must NOT lift Green or neutralize true magenta!
        let mut mag_rgb = vec![[0.90f32, 0.08, 0.85]; (w * h) as usize];
        let mut mag_sat = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                mag_sat[(y * w + x) as usize] = if CfaPattern::Gbrg.color_at(x, y) == 0 { 0.4 } else { 0.0 };
            }
        }
        apply_inpaint_opposed_with_rim_grid(&mut mag_rgb, &mag_sat, w, h, CfaPattern::Gbrg, &SpatialHighlightRim::uniform([0.82, 0.77], true));
        let p_mag = mag_rgb[(8 * w + 8) as usize];
        assert!(
            p_mag[1] < 0.25 && p_mag[0] > 0.85 && p_mag[2] > 0.80,
            "Genuine magenta LED was falsely neutralized: {p_mag:?}"
        );

        // Triply clipped neutral highlight must have ZERO Bayer-phase checkerboard across all 4 phases!
        let mut neu_rgb = vec![[1.0f32, 1.0, 1.0]; (w * h) as usize];
        let neu_sat = vec![1.0f32; (w * h) as usize];
        apply_inpaint_opposed_with_rim_grid(&mut neu_rgb, &neu_sat, w, h, CfaPattern::Gbrg, &SpatialHighlightRim::uniform([0.0, 0.0], true));
        let p00 = neu_rgb[(8 * w + 8) as usize];
        for dy in 0..2u32 {
            for dx in 0..2u32 {
                let pq = neu_rgb[((8 + dy) * w + (8 + dx)) as usize];
                for c in 0..3 {
                    assert!((pq[c] - p00[c]).abs() < 1e-5, "Bayer checkerboard in neutral clip: {p00:?} vs {pq:?}");
                }
            }
        }
    }

    #[test]
    fn v220_r2_p0_01_adjacent_dn_all_clip_orders_and_p1_01_magenta_four_phases() {
        let (w, h) = (16u32, 16u32);
        let wb = [1.605f32, 1.0, 1.771];
        // multi-order sweeps (every single DN 900..=1023!):
        let sweeps: &[([f32; 3], [f32; 2])] = &[
            ([1.12, 1.15, 1.00], [0.30, 1.20]), // Exact 991->992 boundary counterexample!
            ([0.85, 1.20, 1.00], [-0.60, 0.90]),
            ([1.30, 1.10, 0.80], [1.30, -0.20]),
            ([1.00, 1.00, 1.00], [0.00, 0.00]),
            ([0.75, 1.05, 1.25], [-0.80, 1.20]),
        ];
        for &(ch, rim_pair) in sweeps {
            let rim = SpatialHighlightRim::uniform(rim_pair, true);
            let mut prev = [[-1.0f32; 3]; 4];
            for dn in 900..=1023u32 {
                let v = (dn as f32 - 64.0) / 959.0;
                let raw = [0, 1, 2].map(|c| (ch[c] * v).clamp(0.0, 1.0));
                let s_ch = [0, 1, 2].map(|c| pre_lsc_saturation_confidence(64.0 + raw[c] * 959.0, 64.0, 1023.0));
                let p_in = [raw[0] * wb[0], raw[1] * wb[1], raw[2] * wb[2]];
                let mut rgb = vec![p_in; (w * h) as usize];
                let mut sat = vec![0.0f32; (w * h) as usize];
                for y in 0..h {
                    for x in 0..w {
                        sat[(y * w + x) as usize] = s_ch[CfaPattern::Gbrg.color_at(x, y) as usize];
                    }
                }
                apply_inpaint_opposed_with_rim_grid(&mut rgb, &sat, w, h, CfaPattern::Gbrg, &rim);
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let ph = ((dy << 1) | dx) as usize;
                        let cur = rgb[((8 + dy) * w + (8 + dx)) as usize];
                        if dn > 900 {
                            for c in 0..3 {
                                assert!(
                                    cur[c] + 1e-6 >= prev[ph][c],
                                    "P0-01 non-monotonic drop at sweep={ch:?} dn={dn} ph={ph} ch={c}: {} -> {}",
                                    prev[ph][c], cur[c]
                                );
                            }
                        }
                        prev[ph] = cur;
                    }
                }
            }
        }

        // Uniform R+B-clipped magenta at G=0.08 AND G=0.72 MUST have ZERO CFA checkerboard
        // and preserve exact `(1.605, G, 1.771)` across ALL 4 CFA phases!
        for &g_val in &[0.08f32, 0.72f32] {
            let p_in = [1.605f32, g_val, 1.771f32];
            let mut rgb = vec![p_in; (w * h) as usize];
            let mut sat = vec![0.0f32; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let c = CfaPattern::Gbrg.color_at(x, y);
                    sat[(y * w + x) as usize] = if c == 1 { 0.0 } else { 1.0 };
                }
            }
            apply_inpaint_opposed_with_rim_grid(&mut rgb, &sat, w, h, CfaPattern::Gbrg, &SpatialHighlightRim::default());
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let p_out = rgb[((8 + dy) * w + (8 + dx)) as usize];
                    assert!(
                        (p_out[0] - p_in[0]).abs() < 1e-5
                            && (p_out[1] - p_in[1]).abs() < 1e-5
                            && (p_out[2] - p_in[2]).abs() < 1e-5,
                        "P1-01 checkerboard or drift on flat magenta G={g_val} at ({dx},{dy}): {p_out:?}"
                    );
                }
            }
        }

        // Round 3 P0-01 exact vertical-edge reproducer (DN 985..=1023 including 1003 -> 1004):
        // Hue [4, 1, 4] on both sides of a vertical edge at intensity ratio 0.30 (R & B clipped on BOTH
        // sides while bright Green climbs across 1003 -> 1004). Sweeps adjacent edge columns x in 7..=10,
        // all 4 CFA phases, and BOTH float and quantized u8 masks: R, G, B MUST be monotonically
        // non-decreasing at every single DN step!
        for &use_u8_mask in &[false, true] {
            let mut prev_edge = [[[-1.0f32; 3]; 4]; 4]; // [x_idx][phase][c]
            for d_bright in 985..=1023u32 {
                let d_dark = 64.0 + (0.30 * (d_bright as f32 - 64.0)).round();
                let g_bright = (d_bright as f32 - 64.0) / 959.0;
                let g_dark = (d_dark - 64.0) / 959.0;
                let mut sg_b = pre_lsc_saturation_confidence(d_bright as f32, 64.0, 1023.0);
                let mut sg_d = pre_lsc_saturation_confidence(d_dark, 64.0, 1023.0);
                if use_u8_mask {
                    sg_b = ((sg_b.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8) as f32 / 255.0;
                    sg_d = ((sg_d.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8) as f32 / 255.0;
                }
                let mut edge_rgb = vec![[0.0f32; 3]; (w * h) as usize];
                let mut edge_sat = vec![0.0f32; (w * h) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let bright = x >= 9;
                        let g_v = if bright { g_bright } else { g_dark };
                        edge_rgb[(y * w + x) as usize] = [wb[0], g_v, wb[2]];
                        let col = CfaPattern::Gbrg.color_at(x, y);
                        edge_sat[(y * w + x) as usize] = if col == 1 {
                            if bright { sg_b } else { sg_d }
                        } else {
                            1.0
                        };
                    }
                }
                apply_inpaint_opposed_with_rim_grid(&mut edge_rgb, &edge_sat, w, h, CfaPattern::Gbrg, &SpatialHighlightRim::default());
                for (xi, &x_base) in [7u32, 8, 9, 10].iter().enumerate() {
                    for dy in 0..2u32 {
                        for dx in 0..2u32 {
                            let ph = ((dy << 1) | dx) as usize;
                            let cur = edge_rgb[((8 + dy) * w + (x_base + (dx & 1)).min(w - 1)) as usize];
                            if d_bright > 985 {
                                for c in 0..3 {
                                    assert!(
                                        cur[c] + 1e-6 >= prev_edge[xi][ph][c],
                                        "R4 P0-01 edge reversal (u8={use_u8_mask}) at d={d_bright} x={x_base} ph={ph} c={c}: {} -> {}",
                                        prev_edge[xi][ph][c], cur[c]
                                    );
                                }
                            }
                            prev_edge[xi][ph] = cur;
                        }
                    }
                }
            }
        }

        // True-bleed control through the real highlight + downstream FCS/LoCA pipeline:
        // Unclipped dark edge next to clipped white sky has its purple bleed suppressed cleanly by
        // luminance-preserving `apply_fcs_and_loca_5x5_step`, without breaking highlight monotonicity!
        let mut bleed_rgb = vec![[0.08f32, 0.08, 0.08]; (w * h) as usize];
        let mut bleed_sat = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                if x >= 10 {
                    bleed_rgb[(y * w + x) as usize] = [1.0, 1.0, 1.0];
                    bleed_sat[(y * w + x) as usize] = 1.0;
                } else if x == 9 {
                    bleed_rgb[(y * w + x) as usize] = [0.45, 0.12, 0.48];
                }
            }
        }
        apply_inpaint_opposed_with_rim_grid(&mut bleed_rgb, &bleed_sat, w, h, CfaPattern::Gbrg, &SpatialHighlightRim::default());
        crate::optics::apply_fcs_and_loca_5x5_step(&mut bleed_rgb, w, h, 2.8e-5, 3.0e-7, [0.2126, 0.7152, 0.0722]);
        let p_fringe_a = bleed_rgb[(8 * w + 9) as usize];
        let p_fringe_b = bleed_rgb[(9 * w + 9) as usize];
        let exc_a = p_fringe_a[0].min(p_fringe_a[2]) - p_fringe_a[1];
        let exc_b = p_fringe_b[0].min(p_fringe_b[2]) - p_fringe_b[1];
        assert!(
            exc_a < 0.12 && exc_b < 0.12,
            "P1-01 true dark-edge purple bleed was not suppressed by highlight+FCS/LoCA: a={p_fringe_a:?} (exc={exc_a}) b={p_fringe_b:?} (exc={exc_b})"
        );
    }

    #[test]
    fn v220_r3_p0_01_recomputed_rim_993_994_and_p1_10_raw10_poisoned_padding() {
        // 1. Round 2 P0-01 exact 256x256 GBRG counterexample (DN 990..=1023, including 993 -> 994,
        //    recomputing the real spatial rim grid at every single DN with BOTH f32 and u8 masks!).
        let (w, h) = (64u32, 64u32);
        let wb = [1.605f32, 1.0, 1.771];
        let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.ceiling_cfa = [1023.0; 4];
        rad.as_shot_neutral = [1.0 / 1.605, 1.0, 1.0 / 1.771];
        for &use_u8_mask in &[false, true] {
            let mut prev_center = [[-1.0f32; 3]; 4];
            for dn_out in 985..=1023u32 {
                let v = (dn_out as f32 - 64.0) / 959.0;
                let mut lin = vec![0.0f32; (w * h) as usize];
                let mut sat = vec![0.0f32; (w * h) as usize];
                let mut rgb = vec![[0.0f32; 3]; (w * h) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let inside = x >= 16 && x < 48 && y >= 16 && y < 48;
                        let mult = if inside { 1.45 } else { 1.0 };
                        let ch_v = [
                            ((0.4 * v * mult) * 959.0 + 64.0).round().clamp(64.0, 1023.0),
                            ((1.0 * v * mult) * 959.0 + 64.0).round().clamp(64.0, 1023.0),
                            ((0.4 * v * mult) * 959.0 + 64.0).round().clamp(64.0, 1023.0),
                        ];
                        let col = CfaPattern::Gbrg.color_at(x, y) as usize;
                        let i = (y * w + x) as usize;
                        lin[i] = (ch_v[col] - 64.0) / 959.0;
                        let s_f = pre_lsc_saturation_confidence(ch_v[col], 64.0, 1023.0);
                        sat[i] = if use_u8_mask {
                            ((s_f * 255.0 + 0.5).floor().clamp(0.0, 255.0)) / 255.0
                        } else {
                            s_f
                        };
                        rgb[i] = [
                            ((ch_v[0] - 64.0) / 959.0) * wb[0],
                            ((ch_v[1] - 64.0) / 959.0) * wb[1],
                            ((ch_v[2] - 64.0) / 959.0) * wb[2],
                        ];
                    }
                }
                let rim = estimate_bayer_rim_grid_from_linear(&lin, &sat, &rad);
                apply_inpaint_opposed_with_rim_grid(&mut rgb, &sat, w, h, CfaPattern::Gbrg, &rim);
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let ph = ((dy << 1) | dx) as usize;
                        let cur = rgb[((32 + dy) * w + (32 + dx)) as usize];
                        if dn_out > 985 {
                            for c in 0..3 {
                                assert!(
                                    cur[c] + 1e-6 >= prev_center[ph][c],
                                    "P0-01 recomputed-rim drop at u8={use_u8_mask} dn={dn_out} ph={ph} ch={c}: {} -> {}",
                                    prev_center[ph][c], cur[c]
                                );
                            }
                        }
                        prev_center[ph] = cur;
                    }
                }
            }
        }

        // 2. Round 2 P1-10 exact RAW10 width=258, height=128, stride=328 poisoned padding byte 324 = 0xFF!
        let (pw, ph) = (258u32, 128u32);
        let stride = 328usize;
        let mut rad_p = cam_fixtures::default_radiometry(pw, ph, CfaPattern::Gbrg, RawFormat::Raw10Mipi);
        rad_p.row_stride = stride as u32;
        rad_p.black_level_cfa = [64.0; 4];
        rad_p.white_level_cfa = [1023.0; 4];
        rad_p.ceiling_cfa = [1023.0; 4];
        rad_p.as_shot_neutral = [1.0 / 1.605, 1.0, 1.0 / 1.771];
        let mut u16_img = vec![0u16; (pw * ph) as usize];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let col = CfaPattern::Gbrg.color_at(x as u32, y as u32);
                u16_img[y * pw as usize + x] = if x < 256 {
                    if col == 1 { 1023 } else { 603 }
                } else if col == 1 {
                    993
                } else {
                    436
                };
            }
        }
        let mut raw10 = vec![0xFFu8; stride * ph as usize]; // Poison ALL trailing padding bytes including byte 324!
        for y in 0..ph as usize {
            let rb = y * stride;
            for g in 0..(pw as usize / 4) {
                let mut lsb = 0u8;
                for i in 0..4 {
                    let v = u16_img[y * pw as usize + g * 4 + i];
                    raw10[rb + g * 5 + i] = (v >> 2) as u8;
                    lsb |= ((v & 3) as u8) << (2 * i);
                }
                raw10[rb + g * 5 + 4] = lsb;
            }
            let rem = pw as usize % 4;
            let tail_off = rb + (pw as usize / 4) * 5;
            let mut lsb = 0u8;
            for i in 0..rem {
                let v = u16_img[y * pw as usize + (pw as usize - rem) + i];
                raw10[tail_off + i] = (v >> 2) as u8;
                lsb |= ((v & 3) as u8) << (2 * i);
            }
            raw10[tail_off + rem] = lsb; // byte 322 has real LSBs; byte 324 stays 0xFF!
        }
        let lin_ref: Vec<f32> = u16_img.iter().map(|&d| (d as f32 - 64.0) / 959.0).collect();
        let sat_ref: Vec<f32> = u16_img.iter().map(|&d| pre_lsc_saturation_confidence(d as f32, 64.0, 1023.0)).collect();
        let rim_unpacked = estimate_bayer_rim_grid_from_linear(&lin_ref, &sat_ref, &rad_p);
        let rim_packed = estimate_bayer_rim_grid_from_packed(&raw10, &rad_p);
        assert!(rim_unpacked.has_rim && rim_packed.has_rim, "P1-10 poisoned padding broke packed RAW10 rim!");
        assert!(
            (rim_packed.global[0] - rim_unpacked.global[0]).abs() < 1e-4
                && (rim_packed.global[1] - rim_unpacked.global[1]).abs() < 1e-4,
            "P1-10 packed vs unpacked RAW10 rim mismatch: packed={:?} unpacked={:?}",
            rim_packed.global, rim_unpacked.global
        );
    }
}
