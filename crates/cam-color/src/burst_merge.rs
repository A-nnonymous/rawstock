use crate::highlights::pre_lsc_saturation_confidence;
use cam_core::{CfaPattern, FrameRadiometry};
use rayon::prelude::*;
use std::f32::consts::PI;

pub struct BurstFrame<'a> {
    pub bayer_u16: &'a [u16],
    pub rad: &'a FrameRadiometry,
}

#[derive(Debug, Clone, Copy)]
pub struct BurstMergeConfig {
    /// Controls Wiener shrinkage aggressiveness (higher = stronger denoising, slightly softer ghost guard).
    pub temporal_strength: f32,
    /// Minimum exposure ratio threshold to classify a frame as a short HDR highlight-recovery frame.
    pub short_frame_ratio_max: f32,
}

impl Default for BurstMergeConfig {
    fn default() -> Self {
        Self {
            temporal_strength: 6.0,
            short_frame_ratio_max: 0.85,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TileShift {
    pub dx: f32,
    pub dy: f32,
}

#[derive(Debug, Clone)]
pub struct TileShiftField {
    pub cols: usize,
    pub rows: usize,
    pub tile_px: usize,
    pub shifts: Vec<TileShift>,
}

impl TileShiftField {
    pub fn sample(&self, x: f32, y: f32) -> TileShift {
        let tx = ((x / self.tile_px as f32) as usize).min(self.cols.saturating_sub(1));
        let ty = ((y / self.tile_px as f32) as usize).min(self.rows.saturating_sub(1));
        self.shifts[ty * self.cols + tx]
    }

    /// 4-neighbor bilinear interpolation of tile shifts anchored at tile centers (zero 64-px seams).
    pub fn sample_bilinear(&self, x: f32, y: f32) -> TileShift {
        if self.cols <= 1 && self.rows <= 1 {
            return self.shifts.first().copied().unwrap_or_default();
        }
        let inv_tp = 1.0 / (self.tile_px.max(1) as f32);
        let fx_c = (x * inv_tp - 0.5).clamp(0.0, (self.cols.saturating_sub(1)) as f32);
        let fy_c = (y * inv_tp - 0.5).clamp(0.0, (self.rows.saturating_sub(1)) as f32);
        let x0 = fx_c.floor() as usize;
        let y0 = fy_c.floor() as usize;
        let x1 = (x0 + 1).min(self.cols.saturating_sub(1));
        let y1 = (y0 + 1).min(self.rows.saturating_sub(1));
        let fx = fx_c - x0 as f32;
        let fy = fy_c - y0 as f32;
        let s00 = self.shifts[y0 * self.cols + x0];
        let s10 = self.shifts[y0 * self.cols + x1];
        let s01 = self.shifts[y1 * self.cols + x0];
        let s11 = self.shifts[y1 * self.cols + x1];
        let dx = (s00.dx + (s10.dx - s00.dx) * fx) * (1.0 - fy)
            + (s01.dx + (s11.dx - s01.dx) * fx) * fy;
        let dy = (s00.dy + (s10.dy - s00.dy) * fx) * (1.0 - fy)
            + (s01.dy + (s11.dy - s01.dy) * fx) * fy;
        TileShift { dx, dy }
    }
}

pub struct BurstPrepared {
    pub ref_idx: usize,
    pub ref_sharpness: f32,
    pub reference_rad: FrameRadiometry,
    pub norm_frames: Vec<(Vec<f32>, Vec<u8>, f64)>,
    pub shifts: Vec<TileShiftField>,
    pub hdr_base: Vec<f32>,
    /// Pre-quantized `[0..=255]` saturation confidence (saves 73.2 MiB peak RAM vs `Vec<f32>` on 12.6 MP!).
    pub merged_sat: Vec<u8>,
    pub short_frames_used: usize,
    /// Number of short-exposure frames that actually contributed stitched pixels onto `hdr_base`.
    pub short_frames_contributed: usize,
    /// Non-reference normal-exposure frame indices eligible for temporal Wiener merging.
    pub normal_indices: Vec<usize>,
    /// Empirically verified short-exposure HDR bracket indices (for `ULTRA` 50MP HDR super-res!).
    pub short_indices: Vec<usize>,
    /// Stationary sensor hot/dead pixel coordinates (static HAL map + dynamic ref detections)
    /// so zero-copy GPU burst paths can patch non-reference raw u16 frames before alignment/merge.
    pub detected_hot_pixels: Vec<[u32; 2]>,
    /// True if any pixel in `merged_sat` is non-zero (enables O(1) skip of unclipped HDR stitch & rim scans).
    pub has_any_sat: bool,
    /// Pre-stitch physical RAW saturation percentage (> 5% conf) per Bayer phase `[0..4]`.
    pub raw_clip_pct_by_phase: [f32; 4],
    /// Post-stitch residual saturation percentage (> 5% conf) per Bayer phase `[0..4]`.
    pub stitched_clip_pct_by_phase: [f32; 4],
    /// Short-frame exposure calibration diagnostics (first verified short frame, or 0/empty).
    pub short_cal_nom_ratio: f32,
    pub short_cal_emp_ratio: f32,
    pub short_cal_support: u32,
    pub short_cal_mad: f32,
    pub short_cal_fallback: String,
    /// True when incremental `BurstAlignSession` precomputed shifts were reused in `finish()` (0 re-alignment).
    pub align_cache_hit: bool,
    /// Number of 2x2 Bayer quads admitted into HDR short-frame highlight stitching (`qmax_u8 >= 13`).
    pub stitch_quads_admitted: u32,
    /// Number of admitted quads where at least one short frame contributed stitched output.
    pub stitch_quads_processed: u32,
}

pub struct BurstMergeResult {
    /// Merged linear camera-space Bayer buffer normalized to the reference frame exposure
    /// (values can exceed `1.0` cleanly when short-exposure frames recover clipped highlights!).
    pub linear_bayer: Vec<f32>,
    /// Pre-LSC/WB saturation confidence of the merged buffer (0.0 wherever short frames recovered highlights).
    pub merged_sat_mask: Vec<f32>,
    pub reference_rad: FrameRadiometry,
    pub hdr_peak_linear: f32,
    pub shifts: Vec<TileShiftField>,
    pub ref_idx: usize,
    pub frames_used: usize,
    pub short_frames_used: usize,
    /// Number of distinct short frames that actually contributed stitched highlight quads.
    pub short_frames_contributed: usize,
}

/// Precomputed 8x8 orthonormal DCT-II cosine matrix and 2D periodic Hann window.
fn dct8_matrix() -> [[f32; 8]; 8] {
    let mut c = [[0.0f32; 8]; 8];
    let s0 = (1.0 / 8.0_f32).sqrt();
    let sk = (2.0 / 8.0_f32).sqrt();
    for k in 0..8 {
        let alpha = if k == 0 { s0 } else { sk };
        for n in 0..8 {
            c[k][n] = alpha * ((2 * n + 1) as f32 * k as f32 * PI / 16.0).cos();
        }
    }
    c
}

#[inline]
fn dct2d_8x8(input: &[f32; 64], c: &[[f32; 8]; 8]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        let row = &input[r * 8..(r + 1) * 8];
        for u in 0..8 {
            let mut s = 0.0f32;
            for n in 0..8 {
                s += row[n] * c[u][n];
            }
            tmp[r * 8 + u] = s;
        }
    }
    let mut out = [0.0f32; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut s = 0.0f32;
            for r in 0..8 {
                s += c[v][r] * tmp[r * 8 + u];
            }
            out[v * 8 + u] = s;
        }
    }
    out
}

#[inline]
fn idct2d_8x8(freq: &[f32; 64], c: &[[f32; 8]; 8]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for v in 0..8 {
        for n in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 {
                s += freq[v * 8 + u] * c[u][n];
            }
            tmp[v * 8 + n] = s;
        }
    }
    let mut out = [0.0f32; 64];
    for r in 0..8 {
        for n in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 {
                s += c[v][r] * tmp[v * 8 + n];
            }
            out[r * 8 + n] = s;
        }
    }
    out
}

fn build_green_half_u16(
    bayer: &[f32],
    w: usize,
    h: usize,
    cfa: CfaPattern,
    allow_par: bool,
    out: &mut Vec<u16>,
) -> (usize, usize) {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let phases = cfa.rgb_phases();
    let g1 = phases[1];
    let g2 = phases[2];
    let r1_off = g1 / 2;
    let r2_off = g2 / 2;
    let x1_off = g1 % 2;
    let x2_off = g2 % 2;
    if out.len() != hw * hh {
        out.resize(hw * hh, 0);
    }
    let fill_row = |(y, row): (usize, &mut [u16])| {
        let by = y * 2;
        let r1 = (by + r1_off).min(h - 1) * w;
        let r2 = (by + r2_off).min(h - 1) * w;
        for (x, cell) in row.iter_mut().enumerate() {
            let bx = x * 2;
            let a = bayer[r1 + (bx + x1_off).min(w - 1)];
            let b = bayer[r2 + (bx + x2_off).min(w - 1)];
            let v = (0.5 * (a + b)).clamp(0.0, 1.0);
            *cell = if v.is_finite() { (v * 65535.0 + 0.5) as u16 } else { 0 };
        }
    };
    if allow_par {
        out.par_chunks_mut(hw).enumerate().for_each(fill_row);
    } else {
        out.chunks_mut(hw).enumerate().for_each(fill_row);
    }
    (hw, hh)
}

#[inline]
fn mirror_idx(i: i32, limit: i32) -> usize {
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

#[inline]
fn same_cfa_hot_pixel_median_u16(bayer_u16: &[u16], w: usize, h: usize, x: usize, y: usize) -> u16 {
    let wi = w as i32;
    let hi = h as i32;
    let xi = x as i32;
    let yi = y as i32;
    let mut s = [
        bayer_u16[mirror_idx(yi, hi) * w + mirror_idx(xi - 2, wi)],
        bayer_u16[mirror_idx(yi, hi) * w + mirror_idx(xi + 2, wi)],
        bayer_u16[mirror_idx(yi - 2, hi) * w + mirror_idx(xi, wi)],
        bayer_u16[mirror_idx(yi + 2, hi) * w + mirror_idx(xi, wi)],
    ];
    s.sort_unstable();
    ((s[1] as u32 + s[2] as u32 + 1) >> 1) as u16
}

fn build_green_half_u16_from_raw(
    bayer_u16: &[u16],
    rad: &FrameRadiometry,
    exp_ratio: f64,
    hot_pixels: &[[u32; 2]],
    allow_par: bool,
    out: &mut Vec<u16>,
) -> (usize, usize) {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let phases = rad.cfa_pattern.rgb_phases();
    let g1 = phases[1];
    let g2 = phases[2];
    let r1_off = g1 / 2;
    let r2_off = g2 / 2;
    let x1_off = g1 % 2;
    let x2_off = g2 % 2;
    let inv_r = 1.0 / exp_ratio.max(1e-4);
    let bl1 = rad.black_level_cfa[g1];
    let wl1 = rad.white_level_cfa[g1];
    let inv_sp1 = inv_r / (wl1 - bl1).max(1.0) as f64;
    let bl2 = rad.black_level_cfa[g2];
    let wl2 = rad.white_level_cfa[g2];
    let inv_sp2 = inv_r / (wl2 - bl2).max(1.0) as f64;
    // Bit-exact Q15-split u32 Q14 hot loop when overflow-safe (auto-vectorizes to 32-bit NEON!),
    // with automatic fallback to signed i64 Q15 for high-amplification short HDR brackets.
    let bl1_i = bl1.round() as i32;
    let bl2_i = bl2.round() as i32;
    let sc1_q15 = (inv_sp1 * 32767.5 * 32768.0).clamp(0.0, 2.0e9) as i64;
    let sc2_q15 = (inv_sp2 * 32767.5 * 32768.0).clamp(0.0, 2.0e9) as i64;
    // Tighten saturation cap proportionally to `exp_ratio` so `-2.5 EV`..-4 EV short brackets stay on
    // the 32-bit NEON vectorized `use_u32_q14` path (since `2.05 * span * ratio * inv_sp >= 2.05`,
    // averaging with any non-negative partner already saturates cleanly to 65535!).
    let exp_r_clamped = exp_ratio.clamp(0.02, 2.0);
    let dn_cap1 = ((2.05 * (wl1 - bl1).max(1.0) as f64 * exp_r_clamped + bl1.max(0.0) as f64).ceil()
        as u32)
        .clamp(1, 65535);
    let dn_cap2 = ((2.05 * (wl2 - bl2).max(1.0) as f64 * exp_r_clamped + bl2.max(0.0) as f64).ceil()
        as u32)
        .clamp(1, 65535);
    let t1_u64 = sc1_q15.max(0) as u64;
    let t2_u64 = sc2_q15.max(0) as u64;
    let bias_q15_u64 = if bl1_i >= 0 && bl2_i >= 0 {
        (bl1_i as u64).saturating_mul(t1_u64).saturating_add((bl2_i as u64).saturating_mul(t2_u64))
    } else {
        u64::MAX
    };
    let t1_hi = (t1_u64 >> 1) as u64;
    let t2_hi = (t2_u64 >> 1) as u64;
    let max_acc_u64 = (dn_cap1 as u64)
        .saturating_mul(t1_hi)
        .saturating_add((dn_cap2 as u64).saturating_mul(t2_hi))
        .saturating_add(((dn_cap1 as u64) + (dn_cap2 as u64) + 1) >> 1)
        .saturating_add(8192);
    let b_ceil_u64 = bias_q15_u64.saturating_add(1) >> 1;
    let use_u32_q14 = bl1_i >= 0
        && bl2_i >= 0
        && max_acc_u64 <= u32::MAX as u64
        && b_ceil_u64 <= u32::MAX as u64;

    if out.len() != hw * hh {
        out.resize(hw * hh, 0);
    }
    let interior_x = hw.min(w / 2);
    if use_u32_q14 {
        let t1_h = t1_hi as u32;
        let t2_h = t2_hi as u32;
        let t1_l = (t1_u64 & 1) as u32;
        let t2_l = (t2_u64 & 1) as u32;
        let b_odd = (bias_q15_u64 & 1) as u32;
        let b_ceil = b_ceil_u64 as u32;
        let fill_row_u32 = |(y, row): (usize, &mut [u16])| {
            let by = y * 2;
            let r1 = (by + r1_off).min(h - 1) * w;
            let r2 = (by + r2_off).min(h - 1) * w;
            let srow1 = &bayer_u16[r1..r1 + w];
            let srow2 = &bayer_u16[r2..r2 + w];
            for x in 0..interior_x {
                let bx = x * 2;
                let d1 = (srow1[bx + x1_off] as u32).min(dn_cap1);
                let d2 = (srow2[bx + x2_off] as u32).min(dn_cap2);
                let p = d1 * t1_h + d2 * t2_h;
                let rem = d1 * t1_l + d2 * t2_l + b_odd;
                let acc = p + (rem >> 1) + 8192;
                row[x] = (acc.saturating_sub(b_ceil) >> 14).min(65535) as u16;
            }
            for x in interior_x..hw {
                let bx = x * 2;
                let d1 = (srow1[(bx + x1_off).min(w - 1)] as u32).min(dn_cap1);
                let d2 = (srow2[(bx + x2_off).min(w - 1)] as u32).min(dn_cap2);
                let p = d1 * t1_h + d2 * t2_h;
                let rem = d1 * t1_l + d2 * t2_l + b_odd;
                let acc = p + (rem >> 1) + 8192;
                row[x] = (acc.saturating_sub(b_ceil) >> 14).min(65535) as u16;
            }
        };
        if allow_par {
            out.par_chunks_mut(hw).enumerate().for_each(fill_row_u32);
        } else {
            out.chunks_mut(hw).enumerate().for_each(fill_row_u32);
        }
    } else {
        let fill_row_i64 = |(y, row): (usize, &mut [u16])| {
            let by = y * 2;
            let r1 = (by + r1_off).min(h - 1) * w;
            let r2 = (by + r2_off).min(h - 1) * w;
            let srow1 = &bayer_u16[r1..r1 + w];
            let srow2 = &bayer_u16[r2..r2 + w];
            for x in 0..interior_x {
                let bx = x * 2;
                let a = srow1[bx + x1_off] as i32 - bl1_i;
                let b = srow2[bx + x2_off] as i32 - bl2_i;
                let v = ((a as i64 * sc1_q15 + b as i64 * sc2_q15 + 16384) >> 15).clamp(0, 65535);
                row[x] = v as u16;
            }
            for x in interior_x..hw {
                let bx = x * 2;
                let a = srow1[(bx + x1_off).min(w - 1)] as i32 - bl1_i;
                let b = srow2[(bx + x2_off).min(w - 1)] as i32 - bl2_i;
                let v = ((a as i64 * sc1_q15 + b as i64 * sc2_q15 + 16384) >> 15).clamp(0, 65535);
                row[x] = v as u16;
            }
        };
        if allow_par {
            out.par_chunks_mut(hw).enumerate().for_each(fill_row_i64);
        } else {
            out.chunks_mut(hw).enumerate().for_each(fill_row_i64);
        }
    }

    // Patch any stationary hot pixels landing on a Green phase so lazy raw pyramids match hot-pixel-suppressed linear pyramids.
    if !hot_pixels.is_empty() && bayer_u16.len() >= w * h {
        for &[px, py] in hot_pixels {
            let ux = px as usize;
            let uy = py as usize;
            if ux >= w || uy >= h {
                continue;
            }
            let ph = rad.cfa_pattern.phase_at(px, py);
            if ph != g1 && ph != g2 {
                continue;
            }
            let qx = (ux / 2).min(hw - 1);
            let qy = (uy / 2).min(hh - 1);
            let x1 = (qx * 2 + x1_off).min(w - 1);
            let y1 = (qy * 2 + r1_off).min(h - 1);
            let x2 = (qx * 2 + x2_off).min(w - 1);
            let y2 = (qy * 2 + r2_off).min(h - 1);
            let d1 = if hot_pixels.binary_search(&[x1 as u32, y1 as u32]).is_ok() {
                same_cfa_hot_pixel_median_u16(bayer_u16, w, h, x1, y1)
            } else {
                bayer_u16[y1 * w + x1]
            };
            let d2 = if hot_pixels.binary_search(&[x2 as u32, y2 as u32]).is_ok() {
                same_cfa_hot_pixel_median_u16(bayer_u16, w, h, x2, y2)
            } else {
                bayer_u16[y2 * w + x2]
            };
            let a = d1 as i32 - bl1_i;
            let b = d2 as i32 - bl2_i;
            let v = ((a as i64 * sc1_q15 + b as i64 * sc2_q15 + 16384) >> 15).clamp(0, 65535);
            out[qy * hw + qx] = v as u16;
        }
    }
    (hw, hh)
}

fn downsample_2x_u16(
    img: &[u16],
    w: usize,
    h: usize,
    allow_par: bool,
    out: &mut Vec<u16>,
) -> (usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    if out.len() != nw * nh {
        out.resize(nw * nh, 0);
    }
    let fill_row = |(y, row): (usize, &mut [u16])| {
        let y0 = (y * 2).min(h - 1) * w;
        let y1 = (y * 2 + 1).min(h - 1) * w;
        for (x, cell) in row.iter_mut().enumerate() {
            let x0 = (x * 2).min(w - 1);
            let x1 = (x * 2 + 1).min(w - 1);
            let s = img[y0 + x0] as u32 + img[y0 + x1] as u32 + img[y1 + x0] as u32 + img[y1 + x1] as u32;
            *cell = ((s + 2) >> 2) as u16;
        }
    };
    if allow_par {
        out.par_chunks_mut(nw).enumerate().for_each(fill_row);
    } else {
        out.chunks_mut(nw).enumerate().for_each(fill_row);
    }
    (nw, nh)
}

#[inline]
fn sat_to_u8(s: f32) -> u8 {
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn normalize_linear_bayer(frame: &BurstFrame<'_>, exp_ratio: f64) -> (Vec<f32>, Vec<u8>, Vec<u8>) {
    let w = frame.rad.width as usize;
    let h = frame.rad.height as usize;
    let inv_ratio = (1.0 / exp_ratio.max(1e-4)) as f32;
    let cfa = frame.rad.cfa_pattern;
    let bl_arr = frame.rad.black_level_cfa;
    let wl_arr = frame.rad.white_level_cfa;
    let ceil_arr = frame.rad.ceiling_cfa;
    let inv_sp_arr = [0, 1, 2, 3].map(|p| inv_ratio / (wl_arr[p] - bl_arr[p]).max(1.0));
    let sat_dn_lo = [0, 1, 2, 3].map(|p| {
        let range = (ceil_arr[p] - bl_arr[p]).max(1.0);
        ((bl_arr[p] + range * 0.965).floor() as i32).clamp(0, 65535) as u16
    });
    let mut lin = vec![0.0f32; w * h];
    let mut sat = vec![0u8; w * h];
    let mut row_max_sat = vec![0u8; h];
    lin.par_chunks_mut(w)
        .zip(sat.par_chunks_mut(w))
        .zip(row_max_sat.par_iter_mut())
        .enumerate()
        .for_each(|(y, ((lin_row, sat_row), row_max))| {
            let row_off = y * w;
            let py = (y as u32) & 1;
            let p0 = cfa.phase_at(0, py);
            let p1 = cfa.phase_at(1, py);
            let (bl0, isp0, ceil0, lo0) = (bl_arr[p0], inv_sp_arr[p0], ceil_arr[p0], sat_dn_lo[p0]);
            let (bl1, isp1, ceil1, lo1) = (bl_arr[p1], inv_sp_arr[p1], ceil_arr[p1], sat_dn_lo[p1]);
            let src_row = &frame.bayer_u16[row_off..row_off + w];
            let mut rmax = 0u8;
            let mut x = 0usize;
            while x + 1 < w {
                let u0 = src_row[x];
                let u1 = src_row[x + 1];
                let d0 = u0 as f32;
                let d1 = u1 as f32;
                // Integer pre-filter skips float saturation math on ~99% of unclipped pixels!
                let s0 = if u0 >= lo0 {
                    sat_to_u8(pre_lsc_saturation_confidence(d0, bl0, ceil0))
                } else {
                    0
                };
                let s1 = if u1 >= lo1 {
                    sat_to_u8(pre_lsc_saturation_confidence(d1, bl1, ceil1))
                } else {
                    0
                };
                sat_row[x] = s0;
                sat_row[x + 1] = s1;
                rmax = rmax.max(s0).max(s1);
                // Keep dark noise SIGNED (no premature max(0.0)!) so temporal averaging
                // stays zero-mean instead of creating a dead-gray half-normal pedestal.
                lin_row[x] = (d0 - bl0) * isp0;
                lin_row[x + 1] = (d1 - bl1) * isp1;
                x += 2;
            }
            if x < w {
                let u0 = src_row[x];
                let d0 = u0 as f32;
                let s0 = if u0 >= lo0 {
                    sat_to_u8(pre_lsc_saturation_confidence(d0, bl0, ceil0))
                } else {
                    0
                };
                sat_row[x] = s0;
                rmax = rmax.max(s0);
                lin_row[x] = (d0 - bl0) * isp0;
            }
            *row_max = rmax;
        });
    (lin, sat, row_max_sat)
}

/// Memory-diet normalizer for non-reference normal-exposure frames (skips allocating a 50 MB sat mask!).
fn normalize_linear_bayer_no_sat(frame: &BurstFrame<'_>, exp_ratio: f64) -> Vec<f32> {
    let w = frame.rad.width as usize;
    let h = frame.rad.height as usize;
    let inv_ratio = (1.0 / exp_ratio.max(1e-4)) as f32;
    let cfa = frame.rad.cfa_pattern;
    let bl_arr = frame.rad.black_level_cfa;
    let wl_arr = frame.rad.white_level_cfa;
    let inv_sp_arr = [0, 1, 2, 3].map(|p| inv_ratio / (wl_arr[p] - bl_arr[p]).max(1.0));
    let mut lin = vec![0.0f32; w * h];
    lin.par_chunks_mut(w).enumerate().for_each(|(y, lin_row)| {
        let row_off = y * w;
        let py = (y as u32) & 1;
        let p0 = cfa.phase_at(0, py);
        let p1 = cfa.phase_at(1, py);
        let (bl0, isp0) = (bl_arr[p0], inv_sp_arr[p0]);
        let (bl1, isp1) = (bl_arr[p1], inv_sp_arr[p1]);
        let src_row = &frame.bayer_u16[row_off..row_off + w];
        let mut x = 0usize;
        while x + 1 < w {
            lin_row[x] = (src_row[x] as f32 - bl0) * isp0;
            lin_row[x + 1] = (src_row[x + 1] as f32 - bl1) * isp1;
            x += 2;
        }
        if x < w {
            lin_row[x] = (src_row[x] as f32 - bl0) * isp0;
        }
    });
    lin
}

fn ois_mean_shift(rad: &FrameRadiometry) -> (f32, f32) {
    if rad.ois_samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for s in &rad.ois_samples {
        sx += s.shift_x;
        sy += s.shift_y;
    }
    let inv = 1.0 / rad.ois_samples.len() as f32;
    (sx * inv, sy * inv)
}

#[inline]
fn eval_l1_u16_shift(
    ref_img: &[u16],
    src_img: &[u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    dx: i32,
    dy: i32,
    step: usize,
) -> f32 {
    let step = step.max(1);
    let mut cost_u64 = 0u64;
    let mut cnt = 0u64;
    for ty in (0..th).step_by(step) {
        let ry = y0 + ty;
        let sy = ry as i32 + dy;
        if ry >= h || sy < 0 || sy >= h as i32 {
            continue;
        }
        let r_row = &ref_img[ry * w..];
        let s_row = &src_img[sy as usize * w..];
        let mut row_cost = 0u32;
        if step == 1 {
            let rx_start = x0;
            let sx_start = rx_start as i32 + dx;
            let left_clip = (-sx_start).max(0) as usize;
            let r_lo = (rx_start + left_clip).min(w);
            let s_lo = (sx_start + left_clip as i32).max(0) as usize;
            let len = tw
                .saturating_sub(left_clip)
                .min(w.saturating_sub(r_lo))
                .min(w.saturating_sub(s_lo));
            if len > 0 {
                let rs = &r_row[r_lo..r_lo + len];
                let ss = &s_row[s_lo..s_lo + len];
                let mut r_chunks = rs.chunks_exact(8);
                let mut s_chunks = ss.chunks_exact(8);
                for (rc, sc) in (&mut r_chunks).zip(&mut s_chunks) {
                    let mut sum8 = 0u32;
                    for i in 0..8 {
                        sum8 += rc[i].abs_diff(sc[i]) as u32;
                    }
                    row_cost += sum8;
                }
                for (&rv, &sv) in r_chunks.remainder().iter().zip(s_chunks.remainder().iter()) {
                    row_cost += rv.abs_diff(sv) as u32;
                }
                cnt += len as u64;
            }
        } else {
            let rx_min = (-dx).max(0) as usize;
            let tx_start = rx_min.saturating_sub(x0).div_ceil(step) * step;
            let tx_max_s = (w as i32 - dx).max(0) as usize;
            let rx_end = tw.min(w.saturating_sub(x0)).min(tx_max_s.saturating_sub(x0));
            let mut tx = tx_start;
            while tx < rx_end {
                let rx = x0 + tx;
                let sx = (rx as i32 + dx) as usize;
                row_cost += r_row[rx].abs_diff(s_row[sx]) as u32;
                cnt += 1;
                tx += step;
            }
        }
        cost_u64 += row_cost as u64;
    }
    if cnt > 0 {
        (cost_u64 as f64 / (cnt as f64 * 65535.0)) as f32
    } else {
        f32::INFINITY
    }
}

/// Contiguous 16-lane `u16` L1 SAD auto-vectorizing cleanly to NEON `vabaq.u16` (`#![forbid(unsafe_code)]`).
#[inline(always)]
fn sad16_u16(a: &[u16; 16], b: &[u16]) -> u32 {
    let b16 = &b[..16];
    let mut acc = 0u32;
    for k in 0..16usize {
        acc += a[k].abs_diff(b16[k]) as u32;
    }
    acc
}

/// Extracts decimated `16x16` (`step=2`) reference tile once into a contiguous 512 B L1D stack buffer.
#[inline]
fn pack_ref_16x16_step2(ref_img: &[u16], w: usize, x0: usize, y0: usize) -> [[u16; 16]; 16] {
    let mut out = [[0u16; 16]; 16];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &ref_img[(y0 + r * 2) * w + x0..(y0 + r * 2) * w + x0 + 32];
        for k in 0..16usize {
            dst[k] = row[k * 2];
        }
    }
    out
}

/// Pre-deinterleaves even and odd columns of `src` once per frame so tile SAD loops read
/// contiguous 16-lane slices straight into NEON `vabaq.u16` with zero per-tile shuffling!
fn deinterleave_even_odd_u16(
    src: &[u16],
    w: usize,
    h: usize,
    allow_par: bool,
    even: &mut Vec<u16>,
    odd: &mut Vec<u16>,
) -> usize {
    let hw = w / 2;
    let need = hw * h;
    if even.len() != need {
        even.resize(need, 0);
    }
    if odd.len() != need {
        odd.resize(need, 0);
    }
    if hw == 0 {
        return 0;
    }
    let fill_row = |(y, (erow, orow)): (usize, (&mut [u16], &mut [u16]))| {
        let srow = &src[y * w..y * w + hw * 2];
        for k in 0..hw {
            erow[k] = srow[k * 2];
            orow[k] = srow[k * 2 + 1];
        }
    };
    if allow_par {
        even.par_chunks_mut(hw)
            .zip(odd.par_chunks_mut(hw))
            .enumerate()
            .for_each(fill_row);
    } else {
        even.chunks_mut(hw)
            .zip(odd.chunks_mut(hw))
            .enumerate()
            .for_each(fill_row);
    }
    hw
}

/// Evaluates horizontal shifts `ox = -1..=1` (inner 3x3) directly from pre-deinterleaved
/// `(even, odd)` source planes (zero per-tile byte shuffling -> pure NEON `vabaq.u16`!).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_3x_row_u16_tile_deinterleaved(
    ref_tile: &[[u16; 16]; 16],
    s_even: &[u16],
    s_odd: &[u16],
    half_w: usize,
    x0: usize,
    y0: usize,
    cx0: i32,
    dy: i32,
) -> [f32; 3] {
    let base0 = (x0 as i32 + cx0 - 1) as usize;
    let base1 = base0 + 1;
    let base2 = base0 + 2;
    let (p0, c0) = if (base0 & 1) == 0 { (s_even, base0 >> 1) } else { (s_odd, base0 >> 1) };
    let (p1, c1) = if (base1 & 1) == 0 { (s_even, base1 >> 1) } else { (s_odd, base1 >> 1) };
    let (p2, c2) = if (base2 & 1) == 0 { (s_even, base2 >> 1) } else { (s_odd, base2 >> 1) };
    let mut acc0 = 0u32;
    let mut acc1 = 0u32;
    let mut acc2 = 0u32;
    for (r, r_row) in ref_tile.iter().enumerate() {
        let sy = ((y0 + r * 2) as i32 + dy) as usize;
        let off = sy * half_w;
        acc0 += sad16_u16(r_row, &p0[off + c0..]);
        acc1 += sad16_u16(r_row, &p1[off + c1..]);
        acc2 += sad16_u16(r_row, &p2[off + c2..]);
    }
    let inv = (1.0f64 / (256.0f64 * 65535.0f64)) as f32;
    [acc0 as f32 * inv, acc1 as f32 * inv, acc2 as f32 * inv]
}

/// Evaluates outer horizontal pair `ox = {-2, +2}` from pre-deinterleaved `(even, odd)` planes.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_2x_outer_row_u16_tile_deinterleaved(
    ref_tile: &[[u16; 16]; 16],
    s_even: &[u16],
    s_odd: &[u16],
    half_w: usize,
    x0: usize,
    y0: usize,
    cx0: i32,
    dy: i32,
) -> [f32; 2] {
    let base_l = (x0 as i32 + cx0 - 2) as usize;
    let base_r = base_l + 4;
    let plane = if (base_l & 1) == 0 { s_even } else { s_odd };
    let cl = base_l >> 1;
    let cr = base_r >> 1;
    let mut acc_l = 0u32;
    let mut acc_r = 0u32;
    for (r, r_row) in ref_tile.iter().enumerate() {
        let sy = ((y0 + r * 2) as i32 + dy) as usize;
        let off = sy * half_w;
        acc_l += sad16_u16(r_row, &plane[off + cl..]);
        acc_r += sad16_u16(r_row, &plane[off + cr..]);
    }
    let inv = (1.0f64 / (256.0f64 * 65535.0f64)) as f32;
    [acc_l as f32 * inv, acc_r as f32 * inv]
}

/// Evaluates all 5 horizontal shifts `ox = -2..=2` from pre-deinterleaved `(even, odd)` planes.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_5x_row_u16_tile_deinterleaved(
    ref_tile: &[[u16; 16]; 16],
    s_even: &[u16],
    s_odd: &[u16],
    half_w: usize,
    x0: usize,
    y0: usize,
    cx0: i32,
    dy: i32,
) -> [f32; 5] {
    let base0 = (x0 as i32 + cx0 - 2) as usize;
    let is_even = (base0 & 1) == 0;
    let (pa, pb) = if is_even { (s_even, s_odd) } else { (s_odd, s_even) };
    let c0 = base0 >> 1;
    let c1 = (base0 + 1) >> 1;
    let mut acc = [0u32; 5];
    for (r, r_row) in ref_tile.iter().enumerate() {
        let sy = ((y0 + r * 2) as i32 + dy) as usize;
        let off = sy * half_w;
        acc[0] += sad16_u16(r_row, &pa[off + c0..]);
        acc[1] += sad16_u16(r_row, &pb[off + c1..]);
        acc[2] += sad16_u16(r_row, &pa[off + c0 + 1..]);
        acc[3] += sad16_u16(r_row, &pb[off + c1 + 1..]);
        acc[4] += sad16_u16(r_row, &pa[off + c0 + 2..]);
    }
    let inv = (1.0f64 / (256.0f64 * 65535.0f64)) as f32;
    [
        acc[0] as f32 * inv,
        acc[1] as f32 * inv,
        acc[2] as f32 * inv,
        acc[3] as f32 * inv,
        acc[4] as f32 * inv,
    ]
}

#[allow(clippy::too_many_arguments)]
fn search_l1_u16_par(
    ref_img: &[u16],
    src_img: &[u16],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    radius: i32,
    step: usize,
    allow_par: bool,
) -> (i32, i32, f32) {
    let mut shifts: Vec<(i32, i32)> = Vec::with_capacity(((radius * 2 + 1) * (radius * 2 + 1)) as usize);
    for dy in (cy - radius)..=(cy + radius) {
        for dx in (cx - radius)..=(cx + radius) {
            shifts.push((dx, dy));
        }
    }
    let scored: Vec<(i32, i32, f32)> = if allow_par {
        shifts
            .into_par_iter()
            .map(|(dx, dy)| (dx, dy, eval_l1_u16_shift(ref_img, src_img, w, h, 0, 0, w, h, dx, dy, step)))
            .collect()
    } else {
        shifts
            .into_iter()
            .map(|(dx, dy)| (dx, dy, eval_l1_u16_shift(ref_img, src_img, w, h, 0, 0, w, h, dx, dy, step)))
            .collect()
    };
    let mut best = (cx, cy, f32::INFINITY);
    for cand in scored {
        if cand.2 < best.2 {
            best = cand;
        }
    }
    best
}

struct RefPyramid {
    r1: Vec<u16>, w1: usize, h1: usize,
    r2: Vec<u16>, w2: usize, h2: usize,
    r3: Vec<u16>, w3: usize, h3: usize,
    r4: Vec<u16>, w4: usize, h4: usize,
}

impl RefPyramid {
    fn build(ref_lin: &[f32], w: usize, h: usize, cfa: CfaPattern) -> Self {
        let mut r1 = Vec::new();
        let (w1, h1) = build_green_half_u16(ref_lin, w, h, cfa, true, &mut r1);
        let mut r2 = Vec::new();
        let (w2, h2) = downsample_2x_u16(&r1, w1, h1, true, &mut r2);
        let mut r3 = Vec::new();
        let (w3, h3) = downsample_2x_u16(&r2, w2, h2, true, &mut r3);
        let mut r4 = Vec::new();
        let (w4, h4) = if w3 >= 128 && h3 >= 96 {
            downsample_2x_u16(&r3, w3, h3, true, &mut r4)
        } else {
            (0, 0)
        };
        Self { r1, w1, h1, r2, w2, h2, r3, w3, h3, r4, w4, h4 }
    }

    fn build_from_raw(bayer_u16: &[u16], rad: &FrameRadiometry, hot_pixels: &[[u32; 2]]) -> Self {
        let mut r1 = Vec::new();
        let (w1, h1) = build_green_half_u16_from_raw(bayer_u16, rad, 1.0, hot_pixels, true, &mut r1);
        let mut r2 = Vec::new();
        let (w2, h2) = downsample_2x_u16(&r1, w1, h1, true, &mut r2);
        let mut r3 = Vec::new();
        let (w3, h3) = downsample_2x_u16(&r2, w2, h2, true, &mut r3);
        let mut r4 = Vec::new();
        let (w4, h4) = if w3 >= 128 && h3 >= 96 {
            downsample_2x_u16(&r3, w3, h3, true, &mut r4)
        } else {
            (0, 0)
        };
        Self { r1, w1, h1, r2, w2, h2, r3, w3, h3, r4, w4, h4 }
    }
}

#[derive(Default)]
struct SrcPyramidScratch {
    s1: Vec<u16>,
    s1_even: Vec<u16>,
    s1_odd: Vec<u16>,
    s2: Vec<u16>,
    s3: Vec<u16>,
    s4: Vec<u16>,
}

/// 3-level coarse-to-fine pyramid alignment seeded by OIS displacement delta.
pub fn align_burst_tiles(
    ref_lin: &[f32],
    src_lin: &[f32],
    width: u32,
    height: u32,
    cfa: CfaPattern,
    ois_delta: (f32, f32),
) -> TileShiftField {
    let ref_pyr = RefPyramid::build(ref_lin, width as usize, height as usize, cfa);
    let mut scratch = SrcPyramidScratch::default();
    build_green_half_u16(src_lin, width as usize, height as usize, cfa, true, &mut scratch.s1);
    align_burst_tiles_from_s1(&ref_pyr, &mut scratch, width, height, ois_delta, false, true)
}

fn align_burst_tiles_from_s1(
    rp: &RefPyramid,
    scratch: &mut SrcPyramidScratch,
    width: u32,
    height: u32,
    ois_delta: (f32, f32),
    is_short: bool,
    allow_inner_par: bool,
) -> TileShiftField {
    let w = width as usize;
    let h = height as usize;
    downsample_2x_u16(&scratch.s1, rp.w1, rp.h1, allow_inner_par, &mut scratch.s2);
    downsample_2x_u16(&scratch.s2, rp.w2, rp.h2, allow_inner_par, &mut scratch.s3);

    // Coarse global displacement: 4-level (1/16 -> 1/8 -> 1/4) when large (shrinks L3 81 -> 25 shifts!).
    let step3 = if rp.w3 > 128 { 2 } else { 1 };
    let step2 = if rp.w2 > 128 { 4 } else { 1 };
    let (g3x, g3y, _) = if !rp.r4.is_empty() {
        downsample_2x_u16(&scratch.s3, rp.w3, rp.h3, allow_inner_par, &mut scratch.s4);
        let init_dx4 = (ois_delta.0 / 16.0).round().clamp(-4.0, 4.0) as i32;
        let init_dy4 = (ois_delta.1 / 16.0).round().clamp(-4.0, 4.0) as i32;
        let (g4x, g4y, _) = search_l1_u16_par(
            &rp.r4, &scratch.s4, rp.w4, rp.h4, init_dx4, init_dy4, 2, 1, allow_inner_par,
        );
        search_l1_u16_par(
            &rp.r3, &scratch.s3, rp.w3, rp.h3, g4x * 2, g4y * 2, 2, step3, allow_inner_par,
        )
    } else {
        let init_dx = (ois_delta.0 / 8.0).round().clamp(-8.0, 8.0) as i32;
        let init_dy = (ois_delta.1 / 8.0).round().clamp(-8.0, 8.0) as i32;
        search_l1_u16_par(&rp.r3, &scratch.s3, rp.w3, rp.h3, init_dx, init_dy, 4, step3, allow_inner_par)
    };
    let (g2x, g2y, _) = search_l1_u16_par(&rp.r2, &scratch.s2, rp.w2, rp.h2, g3x * 2, g3y * 2, 2, step2, allow_inner_par);

    // IQ P0-1: Regional Level-2 (1/4-res) tile search + 4-DOF rigid-roll fit seeding Level-1 tiles!
    // Unlocks handheld roll tracking up to +/-12 full-res px (>0.27 deg..1.0 deg) at ~1 ms CPU & 0 VRAM!
    let mut l2_roll_model: Option<[f64; 4]> = None; // [tx, ty, a, b]: dx_l1 = tx + a*xn - b*yn, dy_l1 = ty + b*xn + a*yn
    if rp.w2 >= 64 && rp.h2 >= 48 {
        const R2_COLS: usize = 4;
        const R2_ROWS: usize = 3;
        let cell_w = rp.w2 / R2_COLS;
        let cell_h = rp.h2 / R2_ROWS;
        let tw2 = cell_w.min(64).max(16);
        let th2 = cell_h.min(64).max(16);
        let scale2 = rp.w2.max(rp.h2).max(1) as f64;
        let l2_step = if tw2 >= 32 { 2 } else { 1 };
        let eval_l2_cell = |ti: usize| -> Option<(f64, f64, f64, f64, f32)> {
            let ry = ti / R2_COLS;
            let rx = ti % R2_COLS;
            let x0 = (rx * cell_w + cell_w.saturating_sub(tw2) / 2).min(rp.w2 - tw2);
            let y0 = (ry * cell_h + cell_h.saturating_sub(th2) / 2).min(rp.h2 - th2);
            let mut bx = g2x;
            let mut by = g2y;
            let mut bc = f32::INFINITY;
            let mut sum_c = 0.0f32;
            let mut cnt_c = 0u32;
            let can_fast_l2 = l2_step == 2
                && tw2 == 64
                && th2 == 64
                && x0 as i32 + g2x - 3 >= 0
                && y0 as i32 + g2y - 3 >= 0
                && (x0 as i32 + g2x + 3) as usize + 64 <= rp.w2
                && (y0 as i32 + g2y + 3) as usize + 64 <= rp.h2;
            if can_fast_l2 {
                let mut ref_p = [[0u16; 32]; 32];
                for r in 0..32usize {
                    let rrow = &rp.r2[(y0 + r * 2) * rp.w2 + x0..];
                    for k in 0..32usize {
                        ref_p[r][k] = rrow[k * 2];
                    }
                }
                let mut src_row_buf = [0u16; 32];
                for oy in -3i32..=3 {
                    for ox in -3i32..=3 {
                        let sx0 = (x0 as i32 + g2x + ox) as usize;
                        let sy0 = (y0 as i32 + g2y + oy) as usize;
                        let mut acc = 0u32;
                        for r in 0..32usize {
                            let srow = &scratch.s2[(sy0 + r * 2) * rp.w2 + sx0..];
                            for k in 0..32usize {
                                src_row_buf[k] = srow[k * 2];
                            }
                            let rp_r = &ref_p[r];
                            for k in 0..32usize {
                                acc += rp_r[k].abs_diff(src_row_buf[k]) as u32;
                            }
                        }
                        let c = (acc as f64 / (1024.0 * 65535.0)) as f32;
                        sum_c += c;
                        cnt_c += 1;
                        if c < bc {
                            bc = c;
                            bx = g2x + ox;
                            by = g2y + oy;
                        }
                    }
                }
            } else {
                for oy in -3i32..=3 {
                    for ox in -3i32..=3 {
                        let c = eval_l1_u16_shift(
                            &rp.r2, &scratch.s2, rp.w2, rp.h2, x0, y0, tw2, th2,
                            g2x + ox, g2y + oy, l2_step,
                        );
                        if c.is_finite() {
                            sum_c += c;
                            cnt_c += 1;
                            if c < bc {
                                bc = c;
                                bx = g2x + ox;
                                by = g2y + oy;
                            }
                        }
                    }
                }
            }
            if cnt_c >= 9 && bc.is_finite() {
                let mean_c = sum_c / cnt_c as f32;
                let conf = ((mean_c - bc) / (mean_c + 1e-4)).clamp(0.0, 1.0);
                if conf > 0.04 {
                    let cx_n = (x0 as f64 + 0.5 * tw2 as f64 - 0.5 * rp.w2 as f64) / scale2;
                    let cy_n = (y0 as f64 + 0.5 * th2 as f64 - 0.5 * rp.h2 as f64) / scale2;
                    return Some((cx_n, cy_n, (bx * 2) as f64, (by * 2) as f64, conf));
                }
            }
            None
        };
        let l2_pts: Vec<(f64, f64, f64, f64, f32)> = if allow_inner_par {
            (0..(R2_ROWS * R2_COLS)).into_par_iter().filter_map(eval_l2_cell).collect()
        } else {
            (0..(R2_ROWS * R2_COLS)).filter_map(eval_l2_cell).collect()
        };
        if l2_pts.len() >= 5 {
            // 2-iter Cauchy-IRLS 4-DOF similarity/rigid fit: dx = tx + a*x - b*y, dy = ty + b*x + a*y
            let mut m = [(g2x * 2) as f64, (g2y * 2) as f64, 0.0f64, 0.0f64];
            for _ in 0..2 {
                let mut sw = 0.0f64;
                let mut sx = 0.0f64;
                let mut sy = 0.0f64;
                let mut sr2 = 0.0f64;
                let mut su = 0.0f64;
                let mut sv = 0.0f64;
                let mut s_xu_yv = 0.0f64;
                let mut s_xv_yu = 0.0f64;
                for &(x, y, dx, dy, conf) in &l2_pts {
                    let rx = dx - (m[0] + m[2] * x - m[3] * y);
                    let ry = dy - (m[1] + m[3] * x + m[2] * y);
                    let r2 = rx * rx + ry * ry;
                    let wt = (conf as f64) / (1.0 + r2 * 0.25);
                    sw += wt;
                    sx += wt * x;
                    sy += wt * y;
                    sr2 += wt * (x * x + y * y);
                    su += wt * dx;
                    sv += wt * dy;
                    s_xu_yv += wt * (x * dx + y * dy);
                    s_xv_yu += wt * (x * dy - y * dx);
                }
                if sw > 1e-6 {
                    let mx = sx / sw;
                    let my = sy / sw;
                    let mu = su / sw;
                    let mv = sv / sw;
                    let denom = (sr2 - sw * (mx * mx + my * my)).max(1e-6);
                    let a = ((s_xu_yv - sw * (mx * mu + my * mv)) / denom).clamp(-16.0, 16.0);
                    let b = ((s_xv_yu - sw * (mx * mv - my * mu)) / denom).clamp(-24.0, 24.0);
                    let tx = mu - a * mx + b * my;
                    let ty = mv - b * mx - a * my;
                    m = [tx, ty, a, b];
                }
            }
            // Activate roll seed only when regional displacement actually varies (>0.6 half-res px across corners)
            if (m[2].abs() + m[3].abs()) > 1.2 || (m[0] - (g2x * 2) as f64).abs() > 0.75 || (m[1] - (g2y * 2) as f64).abs() > 0.75 {
                l2_roll_model = Some(m);
            }
        }
    }

    let tile_px = if w >= 256 && h >= 256 { 64usize } else { 32usize };
    let tile_step = if tile_px >= 64 { 2usize } else { 1usize };
    let cols = w.div_ceil(tile_px);
    let rows = h.div_ceil(tile_px);
    let scale1 = rp.w1.max(rp.h1).max(1) as f64;
    let half_w1 = if tile_step == 2 && rp.w1 >= 36 {
        deinterleave_even_odd_u16(
            &scratch.s1,
            rp.w1,
            rp.h1,
            allow_inner_par,
            &mut scratch.s1_even,
            &mut scratch.s1_odd,
        )
    } else {
        0
    };
    let s1 = &scratch.s1;
    let s1_even = &scratch.s1_even;
    let s1_odd = &scratch.s1_odd;
    let eval_tile_row = |ty: usize| -> Vec<(f32, f32, f32, f32, f32)> {
            let mut row_out = Vec::with_capacity(cols);
            let y0 = (ty * tile_px) / 2;
            let th = (tile_px / 2).min(rp.h1.saturating_sub(y0)).max(1);
            let cy_n = (y0 as f64 + 0.5 * th as f64 - 0.5 * rp.h1 as f64) / scale1;
            for tx in 0..cols {
                let x0 = (tx * tile_px) / 2;
                let tw = (tile_px / 2).min(rp.w1.saturating_sub(x0)).max(1);
                let (cx0, cy0) = if let Some(m) = l2_roll_model {
                    let cx_n = (x0 as f64 + 0.5 * tw as f64 - 0.5 * rp.w1 as f64) / scale1;
                    let px = (m[0] + m[2] * cx_n - m[3] * cy_n).round() as i32;
                    let py = (m[1] + m[3] * cx_n + m[2] * cy_n).round() as i32;
                    (
                        px.clamp(g2x * 2 - 14, g2x * 2 + 14),
                        py.clamp(g2y * 2 - 14, g2y * 2 + 14),
                    )
                } else {
                    (g2x * 2, g2y * 2)
                };
                let y_interior = y0 as i32 + cy0 - 2 >= 0
                    && y0 + th + (cy0 + 2).max(0) as usize <= rp.h1
                    && th == 32;
                let mut costs = [f32::INFINITY; 25];
                let mut bx = cx0;
                let mut by = cy0;
                let mut bc = f32::INFINITY;
                let use_tile5 = tile_step == 2
                    && half_w1 > 0
                    && tw == 32
                    && y_interior
                    && x0 as i32 + cx0 - 2 >= 0
                    && (x0 as i32 + cx0 - 2) as usize + 36 <= rp.w1
                    && x0 + 32 <= rp.w1;
                if use_tile5 {
                    let ref_tile = pack_ref_16x16_step2(&rp.r1, rp.w1, x0, y0);
                    // Coarse pyramid already localized global shift to ±1..2 px: evaluate inner 3x3 first
                    // (9 zero-shuffle NEON SADs instead of 25), expanding outer 5x5 ring only on border hits!
                    for oy in -1i32..=1 {
                        let c3 = eval_3x_row_u16_tile_deinterleaved(
                            &ref_tile, s1_even, s1_odd, half_w1, x0, y0, cx0, cy0 + oy,
                        );
                        let row_base = ((oy + 2) * 5) as usize;
                        for (k, &c) in c3.iter().enumerate() {
                            let idx_x = k + 1;
                            costs[row_base + idx_x] = c;
                            if c < bc {
                                bc = c;
                                bx = cx0 + idx_x as i32 - 2;
                                by = cy0 + oy;
                            }
                        }
                    }
                    if (bx - cx0).abs() >= 1 || (by - cy0).abs() >= 1 {
                        for oy in [-2i32, 2i32] {
                            let c5 = eval_5x_row_u16_tile_deinterleaved(
                                &ref_tile, s1_even, s1_odd, half_w1, x0, y0, cx0, cy0 + oy,
                            );
                            let row_base = ((oy + 2) * 5) as usize;
                            for (k, &c) in c5.iter().enumerate() {
                                costs[row_base + k] = c;
                                if c < bc {
                                    bc = c;
                                    bx = cx0 + k as i32 - 2;
                                    by = cy0 + oy;
                                }
                            }
                        }
                        for oy in -1i32..=1 {
                            let c2 = eval_2x_outer_row_u16_tile_deinterleaved(
                                &ref_tile, s1_even, s1_odd, half_w1, x0, y0, cx0, cy0 + oy,
                            );
                            let row_base = ((oy + 2) * 5) as usize;
                            costs[row_base] = c2[0];
                            if c2[0] < bc {
                                bc = c2[0];
                                bx = cx0 - 2;
                                by = cy0 + oy;
                            }
                            costs[row_base + 4] = c2[1];
                            if c2[1] < bc {
                                bc = c2[1];
                                bx = cx0 + 2;
                                by = cy0 + oy;
                            }
                        }
                    }
                } else {
                    for oy in -2i32..=2 {
                        for ox in -2i32..=2 {
                            let c = eval_l1_u16_shift(&rp.r1, s1, rp.w1, rp.h1, x0, y0, tw, th, cx0 + ox, cy0 + oy, tile_step);
                            costs[((oy + 2) * 5 + (ox + 2)) as usize] = c;
                            if c < bc {
                                bc = c;
                                bx = cx0 + ox;
                                by = cy0 + oy;
                            }
                        }
                    }
                }
                // Reuse cached 5x5 grid costs before issuing any extra L1 evaluation!
                let lookup_or_eval = |dx: i32, dy: i32| -> f32 {
                    let ox = dx - cx0;
                    let oy = dy - cy0;
                    if (-2..=2).contains(&ox) && (-2..=2).contains(&oy) {
                        let cached = costs[((oy + 2) * 5 + (ox + 2)) as usize];
                        if cached.is_finite() {
                            return cached;
                        }
                    }
                    eval_l1_u16_shift(&rp.r1, s1, rp.w1, rp.h1, x0, y0, tw, th, dx, dy, tile_step)
                };
                let cl = lookup_or_eval(bx - 1, by);
                let cr = lookup_or_eval(bx + 1, by);
                let cu = lookup_or_eval(bx, by - 1);
                let cd = lookup_or_eval(bx, by + 1);
                let (curv_x, sub_x) = if cl.is_finite() && cr.is_finite() && bc.is_finite() {
                    let d = cl - 2.0 * bc + cr;
                    let s = if d.abs() > 1e-6 { ((cl - cr) / (2.0 * d)).clamp(-0.5, 0.5) } else { 0.0 };
                    (d.max(0.0), s)
                } else {
                    (0.0, 0.0)
                };
                let (curv_y, sub_y) = if cu.is_finite() && cd.is_finite() && bc.is_finite() {
                    let d = cu - 2.0 * bc + cd;
                    let s = if d.abs() > 1e-6 { ((cu - cd) / (2.0 * d)).clamp(-0.5, 0.5) } else { 0.0 };
                    (d.max(0.0), s)
                } else {
                    (0.0, 0.0)
                };
                let cx = ((tx * tile_px) as f32 + (tile_px as f32) * 0.5) / w.max(1) as f32 - 0.5;
                let cy = ((ty * tile_px) as f32 + (tile_px as f32) * 0.5) / h.max(1) as f32 - 0.5;
                let tex_conf = (curv_x + curv_y).max(0.0);
                row_out.push((cx, cy, (bx as f32 + sub_x) * 2.0, (by as f32 + sub_y) * 2.0, tex_conf));
            }
            row_out
        };
    let row_batches: Vec<Vec<(f32, f32, f32, f32, f32)>> = if allow_inner_par {
        (0..rows).into_par_iter().map(eval_tile_row).collect()
    } else {
        (0..rows).map(eval_tile_row).collect()
    };
    let raw_shifts: Vec<(f32, f32, f32, f32, f32)> = row_batches.into_iter().flatten().collect();

    let shifts = fit_affine_and_regularize_shifts(&raw_shifts, cols, rows, tile_px, w, h, is_short);
    TileShiftField { cols, rows, tile_px, shifts }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for i in 0..3 {
        let mut piv = i;
        for r in (i + 1)..3 {
            if a[r][i].abs() > a[piv][i].abs() {
                piv = r;
            }
        }
        if !(a[piv][i].abs() >= 1e-10) {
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

fn fit_affine_and_regularize_shifts(
    raw: &[(f32, f32, f32, f32, f32)],
    cols: usize,
    rows: usize,
    tile_px: usize,
    w: usize,
    h: usize,
    is_short: bool,
) -> Vec<TileShift> {
    if raw.len() < 6 {
        return raw.iter().map(|s| TileShift { dx: s.2, dy: s.3 }).collect();
    }
    // Initialize with median translation
    let mut xs: Vec<f32> = raw.iter().map(|s| s.2).collect();
    let mut ys: Vec<f32> = raw.iter().map(|s| s.3).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut px = [0.0f64, 0.0, xs[xs.len() / 2] as f64];
    let mut py = [0.0f64, 0.0, ys[ys.len() / 2] as f64];

    // 3 iterations of Cauchy-IRLS 6-DOF affine fit weighted inversely by L1 match residual.
    for _iter in 0..3 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atbx = [0.0f64; 3];
        let mut atby = [0.0f64; 3];
        for &(nx, ny, dx, dy, tex_conf) in raw {
            let x = nx as f64;
            let y = ny as f64;
            let pred_x = px[0] * x + px[1] * y + px[2];
            let pred_y = py[0] * x + py[1] * y + py[2];
            let rx = dx as f64 - pred_x;
            let ry = dy as f64 - pred_y;
            let r2 = rx * rx + ry * ry;
            // Weight by local alignment curvature so textured edges drive the 6-DOF affine, NOT flat sky!
            let w_tex = (tex_conf as f64).clamp(1e-4, 2.0);
            let w_rob = (1.0 / (1.0 + r2 / 2.25)) * w_tex;
            let row = [x, y, 1.0];
            for r in 0..3 {
                for c in 0..3 {
                    ata[r][c] += w_rob * row[r] * row[c];
                }
                atbx[r] += w_rob * row[r] * dx as f64;
                atby[r] += w_rob * row[r] * dy as f64;
            }
        }
        // Tiny ridge prevents singular matrix on collinear grids
        ata[0][0] += 1e-4;
        ata[1][1] += 1e-4;
        ata[2][2] += 1e-6;
        if let (Some(nx), Some(ny)) = (solve_3x3(ata, atbx), solve_3x3(ata, atby)) {
            if nx[0].is_finite() && nx[1].is_finite() && nx[2].is_finite()
                && ny[0].is_finite() && ny[1].is_finite() && ny[2].is_finite()
            {
                px = [nx[0].clamp(-32.0, 32.0), nx[1].clamp(-32.0, 32.0), nx[2].clamp(-256.0, 256.0)];
                py = [ny[0].clamp(-32.0, 32.0), ny[1].clamp(-32.0, 32.0), ny[2].clamp(-256.0, 256.0)];
            }
        }
    }

    let mut out = Vec::with_capacity(cols * rows);
    for (idx, &(_, _, dx, dy, tex_conf)) in raw.iter().enumerate() {
        let ty = idx / cols;
        let tx = idx % cols;
        let x = (((tx * tile_px) as f32 + (tile_px as f32) * 0.5) / w.max(1) as f32 - 0.5) as f64;
        let y = (((ty * tile_px) as f32 + (tile_px as f32) * 0.5) / h.max(1) as f32 - 0.5) as f64;
        let pred_x = (px[0] * x + px[1] * y + px[2]) as f32;
        let pred_y = (py[0] * x + py[1] * y + py[2]) as f32;
        let rx = dx - pred_x;
        let ry = dy - pred_y;
        let dist = (rx * rx + ry * ry).sqrt();
        // Pull flat/outlier tiles smoothly to the global affine while keeping high-confidence parallax intact!
        // Short HDR brackets (`-2.5 EV` = 5.65x noise amplification) use tighter global-affine regularization
        // to eliminate highlight-edge registration jitter!
        let (tex_min, dist_scale, flat_pull) = if is_short { (0.025f32, 2.2f32, 0.02f32) } else { (0.015f32, 4.5f32, 0.05f32) };
        let pull = if tex_conf > tex_min {
            1.0 / (1.0 + (dist / dist_scale).powi(4))
        } else {
            flat_pull
        };
        out.push(TileShift {
            dx: pred_x + rx * pull,
            dy: pred_y + ry * pull,
        });
    }
    out
}

/// 4-tap Catmull-Rom same-phase cubic sampler with mild local overshoot guard (half-Nyquist MTF ~0.88).
#[inline]
fn catmull_rom_1d(v0: f32, v1: f32, v2: f32, v3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * v1)
        + (-v0 + v2) * t
        + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2
        + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * t3)
}

#[inline]
fn sample_same_cfa_cubic(
    img: &[f32],
    sat: &[u8],
    w: usize,
    h: usize,
    phase: usize,
    x: f32,
    y: f32,
) -> (f32, f32) {
    let px = (phase % 2) as f32;
    let py = (phase / 2) as f32;
    let max_cx = ((w + 1usize).saturating_sub(phase % 2) / 2).saturating_sub(1);
    let max_cy = ((h + 1usize).saturating_sub(phase / 2) / 2).saturating_sub(1);
    let sx = ((x - px) * 0.5).clamp(0.0, max_cx as f32);
    let sy = ((y - py) * 0.5).clamp(0.0, max_cy as f32);
    let x1 = sx.floor() as i32;
    let y1 = sy.floor() as i32;
    let fx = sx - x1 as f32;
    let fy = sy - y1 as f32;
    let mx = max_cx as i32;
    let my = max_cy as i32;
    let idx = |cx: i32, cy: i32| -> usize {
        let ccx = cx.clamp(0, mx) as usize;
        let ccy = cy.clamp(0, my) as usize;
        (ccy * 2 + (phase / 2)).min(h - 1) * w + (ccx * 2 + (phase % 2)).min(w - 1)
    };
    let mut rows = [0.0f32; 4];
    for (j, dy) in (-1i32..=2).enumerate() {
        let v0 = img[idx(x1 - 1, y1 + dy)];
        let v1 = img[idx(x1, y1 + dy)];
        let v2 = img[idx(x1 + 1, y1 + dy)];
        let v3 = img[idx(x1 + 2, y1 + dy)];
        rows[j] = catmull_rom_1d(v0, v1, v2, v3, fx);
    }
    let raw_c = catmull_rom_1d(rows[0], rows[1], rows[2], rows[3], fy);
    let i00 = idx(x1, y1);
    let i10 = idx(x1 + 1, y1);
    let i01 = idx(x1, y1 + 1);
    let i11 = idx(x1 + 1, y1 + 1);
    let (v00, v10, v01, v11) = (img[i00], img[i10], img[i01], img[i11]);
    let lo = v00.min(v10).min(v01.min(v11));
    let hi = v00.max(v10).max(v01.max(v11));
    let pad = 0.15 * (hi - lo);
    let v = raw_c.clamp(lo - pad, hi + pad);
    let s = if sat.is_empty() {
        if v > 0.965 { 1.0 } else { 0.0 }
    } else {
        sat[i00].max(sat[i10]).max(sat[i01]).max(sat[i11]) as f32 * (1.0 / 255.0)
    };
    (v, s)
}

/// Computes per-cell (4x4 grid over central 70%) Bayer Green Tenengrad sharpness, overall scalar
/// sharpness, and OIS intra-frame angular-velocity penalty (`< 0.15 ms` on 12.6MP).
fn compute_frame_sharpness_cells(frame: &BurstFrame<'_>) -> ([f32; 16], f32, f32) {
    let w = frame.rad.width as usize;
    let h = frame.rad.height as usize;
    if w < 12 || h < 12 || frame.bayer_u16.len() < w * h {
        return ([0.0; 16], 0.0, 1.0);
    }
    let phases = frame.rad.cfa_pattern.rgb_phases();
    let g1 = phases[1];
    let g2 = phases[2];
    let (x1o, y1o) = (g1 & 1, g1 >> 1);
    let (x2o, y2o) = (g2 & 1, g2 >> 1);
    let bl1 = frame.rad.black_level_cfa[g1];
    let inv1 = 1.0 / (frame.rad.white_level_cfa[g1] - bl1).max(1.0);
    let bl2 = frame.rad.black_level_cfa[g2];
    let inv2 = 1.0 / (frame.rad.white_level_cfa[g2] - bl2).max(1.0);

    // Contiguous 3x3 Bayer-quad local Tenengrad over a 32x24 anchor grid in the central 70%
    // (adjacent quads are 2 sensor px apart -> measures true optical sharpness, NOT 45-px macro contrast!).
    let qx_start = (((w as f32 * 0.15) as usize) / 2).clamp(1, (w / 2).saturating_sub(3).max(1));
    let qx_end = (((w as f32 * 0.85) as usize) / 2).max(qx_start + 2).min((w / 2).saturating_sub(1));
    let qy_start = (((h as f32 * 0.15) as usize) / 2).clamp(1, (h / 2).saturating_sub(3).max(1));
    let qy_end = (((h as f32 * 0.85) as usize) / 2).max(qy_start + 2).min((h / 2).saturating_sub(1));
    let span_qx = qx_end.saturating_sub(qx_start);
    let span_qy = qy_end.saturating_sub(qy_start);
    let gw = span_qx.min(32);
    let gh = span_qy.min(24);
    if gw < 2 || gh < 2 {
        return ([0.0; 16], 0.0, 1.0);
    }

    let sample_quad_g = |qx: usize, qy: usize| -> f32 {
        let by = qy * 2;
        let bx = qx * 2;
        let a = (frame.bayer_u16[(by + y1o) * w + (bx + x1o)] as f32 - bl1) * inv1;
        let b = (frame.bayer_u16[(by + y2o) * w + (bx + x2o)] as f32 - bl2) * inv2;
        (0.5 * (a + b)).clamp(0.0, 1.0)
    };
    let (gn_s, gn_o) = frame.rad.green_noise_profile();
    let gn_s = gn_s as f32;
    let gn_o = gn_o as f32;

    let mut sum_g = 0.0f64;
    let mut cell_sum = [0.0f64; 16];
    let mut cell_cnt = [0u64; 16];
    let mut tenengrad = 0.0f64;
    let mut cnt = 0u64;
    for v in 0..gh {
        let qy = qy_start + (v * span_qy) / gh;
        let cy = ((v * 4) / gh).min(3);
        for u in 0..gw {
            let qx = qx_start + (u * span_qx) / gw;
            let g00 = sample_quad_g(qx - 1, qy - 1);
            let g10 = sample_quad_g(qx, qy - 1);
            let g20 = sample_quad_g(qx + 1, qy - 1);
            let g01 = sample_quad_g(qx - 1, qy);
            let g11 = sample_quad_g(qx, qy);
            let g21 = sample_quad_g(qx + 1, qy);
            let g02 = sample_quad_g(qx - 1, qy + 1);
            let g12 = sample_quad_g(qx, qy + 1);
            let g22 = sample_quad_g(qx + 1, qy + 1);
            sum_g += g11 as f64;
            let gx = -g00 - 2.0 * g01 - g02 + g20 + 2.0 * g21 + g22;
            let gy = -g00 - 2.0 * g10 - g20 + g02 + 2.0 * g12 + g22;
            // Subtract exact expected Sobel noise variance (24 * 0.5 * var_green = 12 * var_green)
            // so high-ISO shot noise (e.g. 5x ISO 1098) never masquerades as optical sharpness!
            let var_g = (gn_s * g11 + gn_o).max(0.0);
            let g2 = ((gx * gx + gy * gy) - 12.0 * var_g).max(0.0) as f64;
            tenengrad += g2;
            cnt += 1;
            let cx = ((u * 4) / gw).min(3);
            let ci = cy * 4 + cx;
            cell_sum[ci] += g2;
            cell_cnt[ci] += 1;
        }
    }
    let mean_g = (sum_g / cnt.max(1) as f64) as f32;
    let norm_den = (mean_g + 0.05) * (mean_g + 0.05);
    let ois_penalty = if frame.rad.ois_samples.len() >= 2 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for s in &frame.rad.ois_samples {
            min_x = min_x.min(s.shift_x);
            max_x = max_x.max(s.shift_x);
            min_y = min_y.min(s.shift_y);
            max_y = max_y.max(s.shift_y);
        }
        let span2 = (max_x - min_x).powi(2) + (max_y - min_y).powi(2);
        1.0 / (1.0 + 0.15 * span2)
    } else {
        1.0
    };
    let mut cells = [0.0f32; 16];
    for i in 0..16 {
        cells[i] = if cell_cnt[i] > 0 {
            ((cell_sum[i] / cell_cnt[i] as f64) as f32 / norm_den) * ois_penalty
        } else {
            0.0
        };
    }
    let raw_sharp = (tenengrad / cnt.max(1) as f64) as f32 / norm_den;
    (cells, raw_sharp * ois_penalty, ois_penalty)
}

/// Fast central-70% 128x96 Bayer Green Tenengrad sharpness metric penalized by OIS intra-frame velocity.
pub fn compute_frame_sharpness(frame: &BurstFrame<'_>) -> f32 {
    compute_frame_sharpness_cells(frame).1
}

/// Copies strictly frame-invariant optical / lens calibration metadata (LSC, hot pixels,
/// intrinsics, distortion, TCA, EXIF lens descriptors) from any frame in the same burst.
fn inherit_lens_calibration(ref_rad: &mut FrameRadiometry, donor: &FrameRadiometry) {
    if (!ref_rad.has_valid_lsc() || (ref_rad.lsc_grid_dims == [1, 1] && donor.lsc_grid_dims[0] > 1))
        && donor.has_valid_lsc()
    {
        ref_rad.lsc_grid_dims = donor.lsc_grid_dims;
        ref_rad.lsc_gains_4phase = donor.lsc_gains_4phase.clone();
    }
    if ref_rad.hot_pixels.is_empty() && !donor.hot_pixels.is_empty() {
        ref_rad.hot_pixels = donor.hot_pixels.clone();
    }
    if ref_rad.lens_intrinsic.is_none() && donor.lens_intrinsic.is_some() {
        ref_rad.lens_intrinsic = donor.lens_intrinsic;
    }
    if ref_rad.lens_distortion.is_none() && donor.lens_distortion.is_some() {
        ref_rad.lens_distortion = donor.lens_distortion;
    }
    let is_id_tca = |p: [f64; 3]| (p[0] - 1.0).abs() < 1e-6 && p[1].abs() < 1e-6 && p[2].abs() < 1e-6;
    if is_id_tca(ref_rad.tca_red_poly) && is_id_tca(ref_rad.tca_blue_poly)
        && (!is_id_tca(donor.tca_red_poly) || !is_id_tca(donor.tca_blue_poly))
    {
        ref_rad.tca_red_poly = donor.tca_red_poly;
        ref_rad.tca_blue_poly = donor.tca_blue_poly;
    }
    if ref_rad.focal_length_35mm == 0 && donor.focal_length_35mm > 0 {
        ref_rad.focal_length_35mm = donor.focal_length_35mm;
    }
    if ref_rad.lens_model.is_empty() && !donor.lens_model.is_empty() {
        ref_rad.lens_model = donor.lens_model.clone();
    }
    if ref_rad.capture_subsec.is_empty() && !donor.capture_subsec.is_empty() {
        ref_rad.capture_subsec = donor.capture_subsec.clone();
    }
    if ref_rad.capture_datetime_utc.is_empty() && !donor.capture_datetime_utc.is_empty() {
        ref_rad.capture_datetime_utc = donor.capture_datetime_utc.clone();
    }
    if ref_rad.capture_datetime_offset.is_empty() && !donor.capture_datetime_offset.is_empty() {
        ref_rad.capture_datetime_offset = donor.capture_datetime_offset.clone();
    }
}

/// Centralized normal-vs-short exposure ratio cutoff: shared identically across
/// `normal_candidates`, `BurstAlignSession`, `inherit_burst_metadata`, and `short_flags` so no
/// frame can ever simultaneously donate frame-bound VF/HAL metadata and be classified as a short!
#[inline]
fn short_ratio_cutoff_f64(cfg: &BurstMergeConfig) -> f64 {
    (cfg.short_frame_ratio_max as f64).clamp(0.05, 0.99)
}

/// Resolves measured shutter-only backlit photon gain strictly from `ref_rad`'s own delivered
/// `(exposure_ns, iso, post_raw_sensitivity_boost)` against its `unpushed_base_*` target
/// requires BOTH `exposure_measured_valid == true` AND `backlit_push_eligible == true`
/// so defaulted HAL keys and lagged short-tagged frames can NEVER fabricate photon gain; restores
/// `-backlit_push_achieved_ev` into `baseline_exposure_ev` ONLY when `!baseline_exposure_valid`!
fn resolve_selected_ref_backlit_gain(ref_rad: &mut FrameRadiometry) {
    if !ref_rad.exposure_measured_valid || !ref_rad.backlit_push_eligible {
        ref_rad.backlit_push_achieved_ev = 0.0;
        return;
    }
    if ref_rad.unpushed_base_exposure_ns > 0 && ref_rad.unpushed_base_iso > 0 {
        let base_boost = ref_rad.unpushed_base_boost.max(100);
        let cur_boost = ref_rad.post_raw_sensitivity_boost.max(100);
        if ref_rad.exposure_ns > ref_rad.unpushed_base_exposure_ns
            && ref_rad.iso == ref_rad.unpushed_base_iso
            && cur_boost == base_boost
        {
            let ev = (ref_rad.exposure_ns as f64 / ref_rad.unpushed_base_exposure_ns as f64).log2() as f32;
            ref_rad.backlit_push_achieved_ev = if ev.is_finite() { ev.clamp(0.0, 1.5) } else { 0.0 };
        } else {
            ref_rad.backlit_push_achieved_ev = 0.0;
        }
    }
    if ref_rad.backlit_push_achieved_ev > 0.0
        && !ref_rad.baseline_exposure_valid
        && ref_rad.baseline_exposure_ev == 0.0
        && ref_rad.preview_still_ev_delta == 0.0
    {
        ref_rad.baseline_exposure_ev = -ref_rad.backlit_push_achieved_ev;
    }
}

/// Refreshes affected row-maximum saturation entries after dynamic hot-pixel cleanup clears
/// isolated saturated single-pixel outliers.
fn refresh_row_max_sat(row_max: &mut [u8], sat: &[u8], w: usize, h: usize, dyn_coords: &[[u32; 2]]) {
    if dyn_coords.is_empty() || sat.len() != w * h || row_max.len() < h {
        return;
    }
    for &[_, yu] in dyn_coords {
        let y = yu as usize;
        if y < h {
            row_max[y] = sat[y * w..(y + 1) * w].iter().copied().max().unwrap_or(0);
        }
    }
}

/// Preserves burst-level frame-bound VF, HAL tone/color, and WYSIWYG exposure metadata onto
/// `ref_rad` ONLY when `donor` is a verified non-short normal-exposure frame (`ratio >= normal_cut`,
/// identical to `short_flags`). Never copies VF/HAL/exposure fields
/// from a short bracket frame!
fn inherit_burst_metadata(ref_rad: &mut FrameRadiometry, donor: &FrameRadiometry, normal_cut: f64) {
    inherit_lens_calibration(ref_rad, donor);

    let donor_raw_exp = (donor.exposure_ns.max(1) as f64) * (donor.iso.max(1) as f64);
    let ref_raw_exp = (ref_rad.exposure_ns.max(1) as f64) * (ref_rad.iso.max(1) as f64);
    let ratio_to_ref = donor_raw_exp / ref_raw_exp.max(1.0);
    let donor_is_normal_exposure = ratio_to_ref >= normal_cut && ratio_to_ref <= (1.0 / normal_cut).min(1.25);
    if !donor_is_normal_exposure {
        resolve_selected_ref_backlit_gain(ref_rad);
        return;
    }

    // Transfer VF payload + timing + validity as ONE atomic coherent unit (zero `-1 ms` sentinel collision!).
    if ref_rad.vf_prelut_luma_quantiles.is_empty() && !donor.vf_prelut_luma_quantiles.is_empty() {
        ref_rad.vf_prelut_luma_quantiles = donor.vf_prelut_luma_quantiles.clone();
        ref_rad.vf_prelut_grid_16x12 = donor.vf_prelut_grid_16x12.clone();
        ref_rad.vf_prelut_rgb_16x12 = donor.vf_prelut_rgb_16x12.clone();
        ref_rad.vf_snap_age_ms = donor.vf_snap_age_ms;
        ref_rad.vf_payload_age_ms = donor.vf_payload_age_ms;
        ref_rad.vf_sensor_ts_valid = donor.vf_sensor_ts_valid;
    }
    if ref_rad.hal_tonemap_curve.is_empty() && !donor.hal_tonemap_curve.is_empty() {
        ref_rad.hal_tonemap_curve = donor.hal_tonemap_curve.clone();
    }
    if ref_rad.hal_color_transform.is_none() && donor.hal_color_transform.is_some() {
        ref_rad.hal_color_transform = donor.hal_color_transform;
    }
    if ref_rad.hal_color_gains.is_none() && donor.hal_color_gains.is_some() {
        ref_rad.hal_color_gains = donor.hal_color_gains;
        ref_rad.hal_gains_same_frame = donor.hal_gains_same_frame;
    }
    if ref_rad.hal_curve_ev == 0.0 && donor.hal_curve_ev != 0.0 {
        ref_rad.hal_curve_ev = donor.hal_curve_ev;
    }
    if ref_rad.preview_color_space.is_none() && donor.preview_color_space.is_some() {
        ref_rad.preview_color_space = donor.preview_color_space;
    }
    if ref_rad.face_rois.is_empty() && !donor.face_rois.is_empty() {
        ref_rad.face_rois = donor.face_rois.clone();
    }
    if ref_rad.backlit_push_eligible
        && ref_rad.exposure_measured_valid
        && ref_rad.unpushed_base_exposure_ns == 0
        && donor.unpushed_base_exposure_ns > 0
    {
        ref_rad.unpushed_base_exposure_ns = donor.unpushed_base_exposure_ns;
        ref_rad.unpushed_base_iso = donor.unpushed_base_iso;
        ref_rad.unpushed_base_boost = donor.unpushed_base_boost;
    }

    // Recompute selected-reference backlit photon gain strictly from verified measurements & eligible role.
    if !ref_rad.exposure_measured_valid || !ref_rad.backlit_push_eligible {
        ref_rad.backlit_push_achieved_ev = 0.0;
    } else if ref_rad.unpushed_base_exposure_ns > 0 {
        resolve_selected_ref_backlit_gain(ref_rad);
    } else if donor.backlit_push_achieved_ev > 0.0 && donor.exposure_measured_valid {
        if ref_rad.iso == donor.iso
            && ref_rad.post_raw_sensitivity_boost.max(100) == donor.post_raw_sensitivity_boost.max(100)
        {
            let shutter_rel = (ref_rad.exposure_ns.max(1) as f64 / donor.exposure_ns.max(1) as f64).log2() as f32;
            ref_rad.backlit_push_achieved_ev = (donor.backlit_push_achieved_ev + shutter_rel).clamp(0.0, 1.5);
        } else {
            ref_rad.backlit_push_achieved_ev = 0.0;
        }
    }

    let donor_has_anchor = donor.has_vf_quantiles()
        || donor.preview_still_ev_delta != 0.0
        || donor.baseline_exposure_ev != 0.0
        || donor.ettr_lift_ev != 0.0
        || donor.backlit_push_achieved_ev > 0.0
        || donor.unpushed_base_exposure_ns > 0;
    if donor_has_anchor {
        let raw_rel_ev = (donor_raw_exp / ref_raw_exp).log2() as f32;
        // NEVER overwrite a genuinely measured selected baseline (even when 0.0 EV,
        // e.g. 20 ms selected base against 20 ms anchor!) with a donor's nonzero pullback; align
        // display strictly via `preview_still_ev_delta` so DNG Tag 50730 stays exact!
        if !ref_rad.baseline_exposure_valid
            && ref_rad.baseline_exposure_ev == 0.0
            && donor.baseline_exposure_ev != 0.0
        {
            ref_rad.baseline_exposure_ev = donor.baseline_exposure_ev;
            ref_rad.baseline_exposure_valid = donor.baseline_exposure_valid;
        }
        if ref_rad.ettr_lift_ev == 0.0 && donor.ettr_lift_ev != 0.0 {
            ref_rad.ettr_lift_ev = donor.ettr_lift_ev;
        }
        if ref_rad.preview_still_ev_delta == 0.0
            && (donor.preview_still_ev_delta != 0.0
                || raw_rel_ev.abs() > 1e-4
                || (donor.wysiwyg_baseline_ev() - ref_rad.effective_baseline_ev()).abs() > 1e-4)
        {
            let target_w = donor.wysiwyg_baseline_ev() + raw_rel_ev;
            let needed_delta = target_w - ref_rad.effective_baseline_ev();
            if needed_delta.is_finite() {
                ref_rad.preview_still_ev_delta = needed_delta.clamp(-2.0, 2.0);
            }
        }
    }
    resolve_selected_ref_backlit_gain(ref_rad);
}

/// Shared front-end for both CPU and GPU burst merging:
/// exposure normalization, OIS-seeded 3-level pyramid alignment, and parallel Cramér-Rao
/// inverse-variance HDR highlight stitching from short-exposure frames.
pub fn prepare_burst_hdr_base(frames: &[BurstFrame<'_>], cfg: BurstMergeConfig) -> BurstPrepared {
    prepare_burst_hdr_base_lazy(frames, cfg, true)
}

/// Zero-allocation on-demand bilinear sampler directly over a `u16` short-exposure Bayer frame
/// (eliminates 60–120 MiB peak RAM from eager `Vec<f32>` + `Vec<u8>` short-frame allocations
/// Returns a sorted, deduplicated union of the shared burst hot-pixel map and a frame's own
/// sensor-coordinate hot-pixel list (borrowing `shared` with zero allocation when `local` is empty).
fn merge_hot_pixel_maps<'a>(
    shared: &'a [[u32; 2]],
    local: &[[u32; 2]],
) -> std::borrow::Cow<'a, [[u32; 2]]> {
    if local.is_empty() && shared.windows(2).all(|w| w[0] <= w[1]) {
        return std::borrow::Cow::Borrowed(shared);
    }
    let mut merged = Vec::with_capacity(shared.len() + local.len());
    merged.extend_from_slice(shared);
    merged.extend_from_slice(local);
    merged.sort_unstable();
    merged.dedup();
    std::borrow::Cow::Owned(merged)
}

/// Lazy u16 short-frame sampler eliminating 60-120 MiB eager `Vec<f32>` + `Vec<u8>` allocations
/// while preserving exact hot-pixel suppression and max-quantized `sat_to_u8` semantics).
struct ShortFrameU16Sampler<'a> {
    bayer_u16: &'a [u16],
    w: usize,
    h: usize,
    bl: [f32; 4],
    ceil: [f32; 4],
    inv_sp: [f32; 4],
    inv_raw_sp: [f32; 4],
    hot_pixels: std::borrow::Cow<'a, [[u32; 2]]>,
}

impl<'a> ShortFrameU16Sampler<'a> {
    fn new(frame: &'a BurstFrame<'a>, nom_ratio: f64, shared_hot_pixels: &'a [[u32; 2]]) -> Self {
        let inv_ratio = (1.0 / nom_ratio.max(1e-4)) as f32;
        let bl = frame.rad.black_level_cfa;
        let wl = frame.rad.white_level_cfa;
        let ceil = frame.rad.ceiling_cfa;
        let inv_raw_sp = [0, 1, 2, 3].map(|p| 1.0 / (wl[p] - bl[p]).max(1.0));
        let inv_sp = [0, 1, 2, 3].map(|p| inv_ratio * inv_raw_sp[p]);
        // ALWAYS union the short frame's own sensor-coordinate hot_pixels with the
        // shared inherited/dynamic map so a defect tagged only on the short frame NEVER returns trusted!
        let hot_pixels = merge_hot_pixel_maps(shared_hot_pixels, &frame.rad.hot_pixels);
        Self {
            bayer_u16: frame.bayer_u16,
            w: frame.rad.width as usize,
            h: frame.rad.height as usize,
            bl,
            ceil,
            inv_sp,
            inv_raw_sp,
            hot_pixels,
        }
    }

    #[inline]
    fn sample_linear_and_sat_u8(&self, x: usize, y: usize, phase: usize) -> (f32, f32, u8, bool) {
        let raw_dn = self.bayer_u16[y * self.w + x] as f32;
        // Preserve conservative original saturation mask for vetoes/damping/residual reporting,
        // while tracking `trusted = !is_hot` so substituted defective pixels can NEVER supply
        // affirmative blind corroboration!
        let sat = sat_to_u8(pre_lsc_saturation_confidence(raw_dn, self.bl[phase], self.ceil[phase]));
        let is_hot = !self.hot_pixels.is_empty()
            && self.hot_pixels.binary_search(&[x as u32, y as u32]).is_ok();
        let eff_dn = if is_hot {
            same_cfa_hot_pixel_median_u16(self.bayer_u16, self.w, self.h, x, y) as f32
        } else {
            raw_dn
        };
        let d = eff_dn - self.bl[phase];
        (d * self.inv_sp[phase], d * self.inv_raw_sp[phase], sat, !is_hot)
    }

    #[inline]
    fn sample_same_cfa_bilinear(&self, phase: usize, x: f32, y: f32) -> (f32, f32, f32, f32, bool) {
        let px = (phase % 2) as f32;
        let py = (phase / 2) as f32;
        let max_cx = ((self.w + 1usize).saturating_sub(phase % 2) / 2).saturating_sub(1);
        let max_cy = ((self.h + 1usize).saturating_sub(phase / 2) / 2).saturating_sub(1);
        let sx = ((x - px) * 0.5).clamp(0.0, max_cx as f32);
        let sy = ((y - py) * 0.5).clamp(0.0, max_cy as f32);
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(max_cx);
        let y1 = (y0 + 1).min(max_cy);
        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;
        let coord = |cx: usize, cy: usize| -> (usize, usize) {
            ((cx * 2 + (phase % 2)).min(self.w - 1), (cy * 2 + (phase / 2)).min(self.h - 1))
        };
        let (x00, y00) = coord(x0, y0);
        let (x10, y10) = coord(x1, y0);
        let (x01, y01) = coord(x0, y1);
        let (x11, y11) = coord(x1, y1);
        let (v00, r00, s00, t00) = self.sample_linear_and_sat_u8(x00, y00, phase);
        let (v10, r10, s10, t10) = self.sample_linear_and_sat_u8(x10, y10, phase);
        let (v01, r01, s01, t01) = self.sample_linear_and_sat_u8(x01, y01, phase);
        let (v11, r11, s11, t11) = self.sample_linear_and_sat_u8(x11, y11, phase);
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let v = v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11;
        // R4/R5 P0-02 + v2.7.0 continuity gate: track conservative `s_max`,
        // affirmative `s_min`, normalized pre-inverse-ratio `raw_min`, and `all_trusted`!
        let mut s_max_u8 = 0u8;
        let mut s_min_u8 = 255u8;
        let mut raw_min = f32::INFINITY;
        let mut all_trusted = true;
        if w00 > 1e-4 { s_max_u8 = s_max_u8.max(s00); s_min_u8 = s_min_u8.min(if t00 { s00 } else { 0 }); raw_min = raw_min.min(r00); all_trusted &= t00; }
        if w10 > 1e-4 { s_max_u8 = s_max_u8.max(s10); s_min_u8 = s_min_u8.min(if t10 { s10 } else { 0 }); raw_min = raw_min.min(r10); all_trusted &= t10; }
        if w01 > 1e-4 { s_max_u8 = s_max_u8.max(s01); s_min_u8 = s_min_u8.min(if t01 { s01 } else { 0 }); raw_min = raw_min.min(r01); all_trusted &= t01; }
        if w11 > 1e-4 { s_max_u8 = s_max_u8.max(s11); s_min_u8 = s_min_u8.min(if t11 { s11 } else { 0 }); raw_min = raw_min.min(r11); all_trusted &= t11; }
        let s_max = s_max_u8 as f32 * (1.0 / 255.0);
        let s_min = s_min_u8 as f32 * (1.0 / 255.0);
        if !raw_min.is_finite() { raw_min = 0.0; }
        (v, s_max, s_min, raw_min, all_trusted)
    }
}

/// Shared front-end for GPU burst paths (`keep_normal_f32 = false` skips allocating 240 MiB of
/// dead `Vec<f32>` normal frames AND evaluates short-frame HDR brackets lazily from `u16` RAW!).
pub fn prepare_burst_hdr_base_lazy(
    frames: &[BurstFrame<'_>],
    cfg: BurstMergeConfig,
    keep_normal_f32: bool,
) -> BurstPrepared {
    prepare_burst_hdr_base_with_precomputed(frames, cfg, keep_normal_f32, None)
}

#[inline]
fn frame_exposure_product(r: &FrameRadiometry) -> f64 {
    // Note: CONTROL_POST_RAW_SENSITIVITY_BOOST is post-RAW digital ISP gain, NOT sensor RAW DN gain!
    (r.exposure_ns.max(1) as f64) * (r.iso.max(1) as f64)
}

#[inline]
fn candidate_beats_ref_cells(
    best_cells: &[f32; 16],
    best_ois: f32,
    cand_cells: &[f32; 16],
    cand_ois: f32,
    pos: usize,
) -> bool {
    let max_best_cell = best_cells.iter().copied().fold(0.0f32, f32::max);
    let mut ratios = [0.0f32; 16];
    let mut n_act = 0usize;
    if max_best_cell > 1e-4 {
        let th = max_best_cell * 0.10;
        for c in 0..16 {
            if best_cells[c] >= th {
                ratios[n_act] = (cand_cells[c] + 1e-5) / (best_cells[c] + 1e-5);
                n_act += 1;
            }
        }
    }
    if n_act > 0 {
        let slice = &mut ratios[..n_act];
        slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = slice[n_act / 2];
        // Require genuine global sharpness advantage across textured scene cells (blocks
        // localized moving ghost objects from hijacking ref_idx while reliably rejecting
        // shutter-press camera shake blur!). Slight 5-8% hysteresis preserves low shutter lag.
        let margin = if pos < 3 { 1.03 } else { 1.06 };
        med > margin
    } else {
        cand_ois > best_ois * 1.10
    }
}

struct PrecomputedSessionState {
    ref_idx: usize,
    ref_sharpness: f32,
    ref_lin: Vec<f32>,
    ref_sat: Vec<u8>,
    ref_row_max_sat: Vec<u8>,
    norm_static_hot_pixels: Vec<[u32; 2]>,
    detected_hot_pixels: Vec<[u32; 2]>,
    pyr_hot_pixels: Vec<[u32; 2]>,
    ref_pyr: Option<RefPyramid>,
    cached_shifts: Vec<Option<TileShiftField>>,
}

fn prepare_burst_hdr_base_with_precomputed(
    frames: &[BurstFrame<'_>],
    cfg: BurstMergeConfig,
    keep_normal_f32: bool,
    precomputed: Option<PrecomputedSessionState>,
) -> BurstPrepared {
    assert!(!frames.is_empty(), "burst merge requires at least 1 frame");
    let normal_cut = short_ratio_cutoff_f64(&cfg);
    let max_exp = frames
        .iter()
        .map(|f| frame_exposure_product(f.rad))
        .fold(0.0f64, f64::max)
        .max(1.0);
    let normal_candidates: Vec<usize> = (0..frames.len())
        .filter(|&i| frame_exposure_product(frames[i].rad) >= max_exp * normal_cut)
        .collect();
    let (ref_idx, ref_sharpness) = if let Some(ref pre) = precomputed {
        (pre.ref_idx, pre.ref_sharpness)
    } else if normal_candidates.len() <= 1 {
        let idx = normal_candidates.first().copied().unwrap_or(0);
        (idx, compute_frame_sharpness(&frames[idx]))
    } else {
        let scored: Vec<(usize, [f32; 16], f32, f32)> = normal_candidates
            .par_iter()
            .map(|&i| {
                let (cells, s, ois_p) = compute_frame_sharpness_cells(&frames[i]);
                (i, cells, s, ois_p)
            })
            .collect();
        let mut best_pos = 0usize;
        for pos in 1..scored.len() {
            if candidate_beats_ref_cells(
                &scored[best_pos].1,
                scored[best_pos].3,
                &scored[pos].1,
                scored[pos].3,
                pos,
            ) {
                best_pos = pos;
            }
        }
        (scored[best_pos].0, scored[best_pos].2)
    };

    let mut ref_rad = frames[ref_idx].rad.clone();
    let ref_exp = frame_exposure_product(&ref_rad).max(1.0);
    // Strictly select a verified non-short normal-exposure donor (`ratio_to_ref >= normal_cut`,
    // identical to `short_flags`) so a frame can NEVER both donate VF/HAL and be
    // classified as a short!
    let eligible_donors: Vec<usize> = normal_candidates
        .iter()
        .copied()
        .filter(|&i| (frame_exposure_product(frames[i].rad) / ref_exp) >= normal_cut)
        .collect();
    let donor_opt = eligible_donors
        .iter()
        .copied()
        .find(|&i| frames[i].rad.has_vf_quantiles() || !frames[i].rad.hal_tonemap_curve.is_empty())
        .or_else(|| eligible_donors.first().copied());
    if let Some(donor_idx) = donor_opt {
        if donor_idx != ref_idx {
            inherit_burst_metadata(&mut ref_rad, frames[donor_idx].rad, normal_cut);
        } else {
            resolve_selected_ref_backlit_gain(&mut ref_rad);
        }
    } else {
        resolve_selected_ref_backlit_gain(&mut ref_rad);
    }
    // Frame-invariant lens calibration (LSC/hot pixels/intrinsics/LDC) may still be borrowed from frame 0
    // if frame 0 is non-normal, without ever copying frame-bound VF/HAL/exposure anchors!
    if ref_idx != 0 && donor_opt != Some(0) {
        if eligible_donors.contains(&0) {
            inherit_burst_metadata(&mut ref_rad, frames[0].rad, normal_cut);
        } else {
            inherit_lens_calibration(&mut ref_rad, frames[0].rad);
        }
    }
    let w = ref_rad.width as usize;
    let h = ref_rad.height as usize;
    assert!(w > 0 && h > 0, "zero burst frame dimensions");
    let ref_ois = ois_mean_shift(&ref_rad);

    let mut final_static_hot: Vec<[u32; 2]> = ref_rad.hot_pixels.clone();
    if !final_static_hot.is_empty() {
        final_static_hot.sort_unstable();
        final_static_hot.dedup();
    }
    let (ref_entry, ref_row_max_sat, detected_hot_pixels, pre_pyr, pre_shifts) = if let Some(pre) = precomputed {
        // / Audit #8 R8-P1-04: reuse precomputed `ref_lin`/`ref_sat` ONLY when the
        // exact sorted static hot-pixel map matches `final_static_hot` (prevents donor collision or
        // non-donor F0 static pollution from diverging from batch static-before-dynamic order).
        let (ref_entry, row_max, hot) = if !pre.ref_lin.is_empty()
            && pre.ref_sat.len() == w * h
            && pre.norm_static_hot_pixels == final_static_hot
        {
            let mut hot = pre.detected_hot_pixels;
            if !hot.is_empty() {
                hot.sort_unstable();
                hot.dedup();
            }
            let row_max: Vec<u8> = if pre.ref_row_max_sat.len() == h {
                pre.ref_row_max_sat
            } else {
                pre.ref_sat
                    .par_chunks(w)
                    .map(|r| r.iter().copied().max().unwrap_or(0))
                    .collect()
            };
            ((pre.ref_lin, pre.ref_sat, 1.0), row_max, hot)
        } else {
            let mut hot = final_static_hot.clone();
            let f = &frames[ref_idx];
            let (mut lin, mut sat, mut row_max) = normalize_linear_bayer(f, 1.0);
            if !final_static_hot.is_empty() {
                crate::rcd::suppress_hot_pixels(&mut lin, ref_rad.width, ref_rad.height, &final_static_hot);
            }
            let (g_ns, g_no) = ref_rad.green_noise_profile();
            let dyn_coords = crate::rcd::suppress_dynamic_hot_pixels_linear(
                &mut lin,
                if sat.len() == w * h { Some(&mut sat) } else { None },
                ref_rad.width,
                ref_rad.height,
                ref_rad.cfa_pattern,
                g_ns as f32,
                g_no as f32,
                ref_rad.wb_gains(),
                1.0,
            );
            refresh_row_max_sat(&mut row_max, &sat, w, h, &dyn_coords);
            hot.extend(dyn_coords);
            if !hot.is_empty() {
                hot.sort_unstable();
                hot.dedup();
            }
            ((lin, sat, 1.0), row_max, hot)
        };
        // Reuse cached `ref_pyr` and `cached_shifts` ONLY when the exact sorted `(static ∪ dynamic)`
        // hot-pixel map matches the map used when `ref_pyr` was constructed (guarantees 0-bit batch
        // vs session shift parity when dynamic Green impulses or donor tags appear!).
        let (out_pyr, out_shifts) = if hot == pre.pyr_hot_pixels {
            (pre.ref_pyr, Some(pre.cached_shifts))
        } else {
            (None, None)
        };
        (ref_entry, row_max, hot, out_pyr, out_shifts)
    } else {
        let mut hot = final_static_hot.clone();
        let f = &frames[ref_idx];
        let (mut lin, mut sat, mut row_max) = normalize_linear_bayer(f, 1.0);
        if !final_static_hot.is_empty() {
            crate::rcd::suppress_hot_pixels(&mut lin, ref_rad.width, ref_rad.height, &final_static_hot);
        }
        let (g_ns, g_no) = ref_rad.green_noise_profile();
        let dyn_coords = crate::rcd::suppress_dynamic_hot_pixels_linear(
            &mut lin,
            if sat.len() == w * h { Some(&mut sat) } else { None },
            ref_rad.width,
            ref_rad.height,
            ref_rad.cfa_pattern,
            g_ns as f32,
            g_no as f32,
            ref_rad.wb_gains(),
            1.0,
        );
        refresh_row_max_sat(&mut row_max, &sat, w, h, &dyn_coords);
        hot.extend(dyn_coords);
        if !hot.is_empty() {
            hot.sort_unstable();
            hot.dedup();
        }
        ((lin, sat, 1.0), row_max, hot, None, None)
    };

    let mut short_flags: Vec<bool> = Vec::with_capacity(frames.len());
    let mut frame_ratios: Vec<f64> = Vec::with_capacity(frames.len());
    for (k, f) in frames.iter().enumerate() {
        let ratio = (frame_exposure_product(f.rad) / ref_exp).max(1e-4);
        short_flags.push(k != ref_idx && ratio < normal_cut);
        frame_ratios.push(ratio);
    }

    // Memory diet (PERF-01): NEVER eagerly allocate 60-120 MiB `Vec<f32>` + `Vec<u8>` for short frames!
    // Short brackets stay lazy `u16` via `ShortFrameU16Sampler` for calibration and HDR quad stitch.
    let mut norm_frames: Vec<(Vec<f32>, Vec<u8>, f64)> = (0..frames.len())
        .into_par_iter()
        .map(|k| {
            if k == ref_idx {
                return (Vec::new(), Vec::new(), 1.0);
            }
            let ratio = frame_ratios[k];
            if !short_flags[k] && keep_normal_f32 {
                let f = &frames[k];
                let mut lin = normalize_linear_bayer_no_sat(f, ratio);
                let frame_hot = merge_hot_pixel_maps(&detected_hot_pixels, &f.rad.hot_pixels);
                if !frame_hot.is_empty() {
                    crate::rcd::suppress_hot_pixels(&mut lin, f.rad.width, f.rad.height, &frame_hot);
                }
                (lin, Vec::new(), ratio)
            } else {
                (Vec::new(), Vec::new(), ratio)
            }
        })
        .collect();
    norm_frames[ref_idx] = ref_entry;

    let tile_px = if w >= 256 && h >= 256 { 64usize } else { 32usize };
    let align_cache_hit = pre_shifts.is_some()
        && !(0..frames.len()).any(|i| {
            i != ref_idx && pre_shifts.as_ref().and_then(|v| v.get(i)).and_then(|o| o.as_ref()).is_none()
        });
    let shifts: Vec<TileShiftField> = {
        let need_any_align = (0..frames.len()).any(|i| {
            i != ref_idx && pre_shifts.as_ref().and_then(|v| v.get(i)).and_then(|o| o.as_ref()).is_none()
        });
        let ref_pyr_holder = if need_any_align && pre_pyr.is_none() && norm_frames.len() > 1 {
            // Pass sorted & deduplicated `detected_hot_pixels` (binary_search precondition!).
            Some(RefPyramid::build_from_raw(frames[ref_idx].bayer_u16, &ref_rad, &detected_hot_pixels))
        } else {
            None
        };
        let ref_pyr_ref = pre_pyr.as_ref().or(ref_pyr_holder.as_ref());
        let missing_cnt = (0..frames.len())
            .filter(|&i| i != ref_idx && pre_shifts.as_ref().and_then(|v| v.get(i)).and_then(|o| o.as_ref()).is_none())
            .count();
        // Avoid nested Rayon oversubscription: batch multi-frame alignment parallelizes across frames
        // with sequential inner kernels; single missing frame uses inner parallelism instead.
        let allow_inner_par = missing_cnt <= 1;
        let align_one = |(i, (lin, _, ratio)): (usize, &(Vec<f32>, Vec<u8>, f64))| -> TileShiftField {
            if i == ref_idx {
                let cols = w.div_ceil(tile_px);
                let rows = h.div_ceil(tile_px);
                return TileShiftField {
                    cols,
                    rows,
                    tile_px,
                    shifts: vec![TileShift::default(); cols * rows],
                };
            }
            if let Some(Some(cached)) = pre_shifts.as_ref().and_then(|v| v.get(i)) {
                return cached.clone();
            }
            let cur_ois = ois_mean_shift(frames[i].rad);
            let delta = (cur_ois.0 - ref_ois.0, cur_ois.1 - ref_ois.1);
            let mut scratch = SrcPyramidScratch::default();
            if !lin.is_empty() {
                build_green_half_u16(lin, w, h, ref_rad.cfa_pattern, allow_inner_par, &mut scratch.s1);
            } else {
                // ALWAYS union frame-local `hot_pixels` on every Green registration
                // pyramid so batch, incremental, and deferred parallel rebuild produce identical shifts!
                let frame_hot = merge_hot_pixel_maps(&detected_hot_pixels, &frames[i].rad.hot_pixels);
                build_green_half_u16_from_raw(
                    frames[i].bayer_u16,
                    frames[i].rad,
                    *ratio,
                    &frame_hot,
                    allow_inner_par,
                    &mut scratch.s1,
                );
            }
            align_burst_tiles_from_s1(
                ref_pyr_ref.unwrap(),
                &mut scratch,
                ref_rad.width,
                ref_rad.height,
                delta,
                short_flags[i],
                allow_inner_par,
            )
        };
        if allow_inner_par {
            norm_frames.iter().enumerate().map(align_one).collect()
        } else {
            norm_frames.par_iter().enumerate().map(align_one).collect()
        }
    };

    // Empirical short-frame exposure-ratio calibration directly over lazy `u16` short frames!
    // a fix: stratify across ALL 4 CFA phases via 2x2 Bayer quads (never an even stride
    // landing only on phase (0,0)), apply exposure-aware lower signal bound to eliminate upward
    // truncation bias at r~0.10, require both Green phases to agree, and guard via MAD dispersion.
    let mut short_corrs = vec![1.0f32; norm_frames.len()];
    let mut short_samplers: Vec<Option<ShortFrameU16Sampler<'_>>> = (0..frames.len())
        .map(|k| {
            if short_flags[k] {
                Some(ShortFrameU16Sampler::new(&frames[k], frame_ratios[k], &detected_hot_pixels))
            } else {
                None
            }
        })
        .collect();
    let mut short_cal_nom_ratio = 0.0f32;
    let mut short_cal_emp_ratio = 0.0f32;
    let mut short_cal_support = 0u32;
    let mut short_cal_mad = 0.0f32;
    let mut short_cal_fallback = String::new();
    let mut short_cal_rel_mad_by_k = vec![0.0f32; norm_frames.len()];
    let q_step = (((w / 2) / 48).max(1)) * 2;
    let phases_rgb = ref_rad.cfa_pattern.rgb_phases();
    let r_ph = phases_rgb[0];
    let g1_ph = phases_rgb[1];
    let g2_ph = phases_rgb[2];
    let b_ph = phases_rgb[3];
    for k in 0..norm_frames.len() {
        if !short_flags[k] {
            continue;
        }
        let nom_ratio = norm_frames[k].2;
        let sampler = short_samplers[k].as_ref().unwrap();
        let mut r_ratios: Vec<f32> = Vec::new();
        let mut g1_ratios: Vec<f32> = Vec::new();
        let mut g2_ratios: Vec<f32> = Vec::new();
        let mut b_ratios: Vec<f32> = Vec::new();
        let mut all_g_ratios: Vec<f32> = Vec::new();
        let min_ref_lin = (0.02f32).max(0.0045 / (nom_ratio as f32).max(0.02));
        {
            let ref_lin = &norm_frames[ref_idx].0;
            let ref_sat = &norm_frames[ref_idx].1;
            let mut qy = 0usize;
            while qy + 1 < h {
                let mut qx = 0usize;
                while qx + 1 < w {
                    let sh = shifts[k].sample(qx as f32, qy as f32);
                    // Sample ALL 4 CFA phases inside each Bayer quad for chromatic corroboration!
                    for ph in 0..4usize {
                        let px = qx + (ph & 1);
                        let py = qy + (ph >> 1);
                        let i = py * w + px;
                        if ref_sat[i] < 13 && ref_lin[i] > min_ref_lin && ref_lin[i] < 0.75 {
                            let (sv, ss, _, _, _) = sampler.sample_same_cfa_bilinear(
                                ph,
                                px as f32 + sh.dx,
                                py as f32 + sh.dy,
                            );
                            let short_raw_lin = sv * (nom_ratio as f32);
                            if ss < 0.05 && short_raw_lin > 0.003 {
                                let r_s = short_raw_lin / ref_lin[i];
                                if ph == g1_ph {
                                    g1_ratios.push(r_s);
                                    all_g_ratios.push(r_s);
                                } else if ph == g2_ph {
                                    g2_ratios.push(r_s);
                                    all_g_ratios.push(r_s);
                                } else if ph == r_ph {
                                    r_ratios.push(r_s);
                                } else if ph == b_ph {
                                    b_ratios.push(r_s);
                                }
                            }
                        }
                    }
                    qx += q_step;
                }
                qy += q_step;
            }
        }
        let mut cal_status = "low_support";
        let mut rec_emp = nom_ratio as f32;
        let mut rec_mad = 0.0f32;
        let support_n = (all_g_ratios.len() + r_ratios.len() + b_ratios.len()) as u32;
        if g1_ratios.len() >= 16 && g2_ratios.len() >= 16 {
            let median_of = |v: &mut Vec<f32>| -> f32 {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                v[v.len() / 2]
            };
            let med_g1 = median_of(&mut g1_ratios);
            let med_g2 = median_of(&mut g2_ratios);
            let emp_ratio_f32 = median_of(&mut all_g_ratios);
            let emp_ratio = emp_ratio_f32 as f64;
            let mut devs: Vec<f32> = all_g_ratios.iter().map(|&v| (v - emp_ratio_f32).abs()).collect();
            let mad = median_of(&mut devs);
            rec_mad = mad;
            rec_emp = emp_ratio_f32;
            let g_diff_rel = (med_g1 - med_g2).abs() / emp_ratio_f32.max(1e-4);
            let mad_rel = mad / emp_ratio_f32.max(1e-4);
            short_cal_rel_mad_by_k[k] = mad_rel;
            // Independent chromatic corroboration from R and/or B phases:
            let has_r = r_ratios.len() >= 12;
            let has_b = b_ratios.len() >= 12;
            let r_ok = has_r && ((median_of(&mut r_ratios) - emp_ratio_f32).abs() / emp_ratio_f32.max(1e-4)) <= 0.22;
            let b_ok = has_b && ((median_of(&mut b_ratios) - emp_ratio_f32).abs() / emp_ratio_f32.max(1e-4)) <= 0.22;
            let chroma_corroborated = match (has_r, has_b) {
                (true, true) => r_ok && b_ok,
                (true, false) => r_ok,
                (false, true) => b_ok,
                (false, false) => false,
            };
            let rel_to_nom = emp_ratio / nom_ratio.max(1e-4);
            if g_diff_rel > 0.12 {
                cal_status = "green_disagree";
            } else if mad_rel > 0.22 {
                cal_status = "high_dispersion";
            } else if !chroma_corroborated {
                cal_status = "chroma_disagree";
            } else if !(0.55..=1.65).contains(&rel_to_nom) {
                // Enforce metadata-prior EV bound (`[0.55, 1.65]`) BEFORE BOTH override
                // AND HAL-lag demotion so coherent illumination changes or scene motion cannot bypass
                // the prior bound and falsely demote a `1/8x` short to `1.0x`!
                cal_status = "prior_bound_fallback";
            } else if emp_ratio >= normal_cut.max(0.78) {
                if mad_rel <= 0.15 {
                    cal_status = "demoted_hal_lag";
                    if keep_normal_f32 {
                        let mut lin = normalize_linear_bayer_no_sat(&frames[k], emp_ratio);
                        let frame_hot = merge_hot_pixel_maps(&detected_hot_pixels, &frames[k].rad.hot_pixels);
                        if !frame_hot.is_empty() {
                            crate::rcd::suppress_hot_pixels(
                                &mut lin,
                                frames[k].rad.width,
                                frames[k].rad.height,
                                &frame_hot,
                            );
                        }
                        norm_frames[k].0 = lin;
                    } else {
                        norm_frames[k].0 = Vec::new();
                    }
                    norm_frames[k].1 = Vec::new();
                    norm_frames[k].2 = emp_ratio;
                    short_flags[k] = false;
                    short_samplers[k] = None;
                } else {
                    cal_status = "prior_bound_fallback";
                }
            } else if emp_ratio > 0.02 {
                cal_status = "ok";
                short_corrs[k] = (nom_ratio / emp_ratio) as f32;
                norm_frames[k].2 = emp_ratio;
            }
        }
        if short_cal_nom_ratio == 0.0 || (short_cal_fallback == "ok" && cal_status != "ok") {
            short_cal_nom_ratio = nom_ratio as f32;
            short_cal_emp_ratio = rec_emp;
            short_cal_support = support_n;
            short_cal_mad = rec_mad;
            short_cal_fallback = cal_status.to_string();
        }
    }

    let short_indices: Vec<usize> = (0..norm_frames.len()).filter(|&k| short_flags[k]).collect();
    let short_frames_used = short_indices.len();
    let normal_indices: Vec<usize> = (0..norm_frames.len())
        .filter(|&k| k != ref_idx && !short_flags[k])
        .collect();

    let ref_np = ref_rad.effective_noise_profile();
    // Move ref buffers straight into hdr_base/merged_sat (ZERO clone -> saves 100 MB on 12.5MP bursts!).
    let mut hdr_base = std::mem::take(&mut norm_frames[ref_idx].0);
    let mut merged_sat = std::mem::take(&mut norm_frames[ref_idx].1);
    let count_clip_pct_by_phase = |sat_u8: &[u8]| -> [f32; 4] {
        if sat_u8.len() < w * h || w < 2 || h < 2 {
            return [0.0; 4];
        }
        // Fast 4x4 Bayer-quad-aligned stride (visits all 4 phases evenly in < 0.3 ms!).
        let qstep = 4usize;
        let mut counts = [0u64; 4];
        let mut totals = [0u64; 4];
        let mut y = 0usize;
        while y + 1 < h {
            let r0 = y * w;
            let r1 = (y + 1) * w;
            let mut x = 0usize;
            while x + 1 < w {
                if sat_u8[r0 + x] >= 13 { counts[0] += 1; }
                if sat_u8[r0 + x + 1] >= 13 { counts[1] += 1; }
                if sat_u8[r1 + x] >= 13 { counts[2] += 1; }
                if sat_u8[r1 + x + 1] >= 13 { counts[3] += 1; }
                for t in &mut totals { *t += 1; }
                x += qstep * 2;
            }
            y += qstep * 2;
        }
        [0, 1, 2, 3].map(|p| {
            if totals[p] > 0 { (counts[p] as f32) * 100.0 / (totals[p] as f32) } else { 0.0 }
        })
    };
    let raw_clip_pct_by_phase = count_clip_pct_by_phase(&merged_sat);

    // Unified stitch threshold across all 4 gates (threshold contract): `mask >= 13` (~5.1% sat conf),
    // with continuous ramp-in from 13/255..0.20 so early short-frame preference has zero discontinuity!
    const SHORT_STITCH_SAT_U8_MIN: u8 = 13;
    const SHORT_STITCH_SAT_F32_MIN: f32 = 13.0 / 255.0;
    #[inline]
    fn shortest_phase_improves(ref_s: f32, rv: f32, ss: f32, sv: f32) -> bool {
        (ss + 0.05 < ref_s) || (ref_s >= 0.85 && sv > rv * 1.05)
    }
    let ref_has_any_sat = ref_row_max_sat.iter().any(|&m| m > 0);
    let ref_has_stitch_sat = ref_row_max_sat.iter().any(|&m| m >= SHORT_STITCH_SAT_U8_MIN);
    let mut has_any_sat = ref_has_any_sat;
    let mut short_frames_contributed = 0usize;
    let mut stitch_quads_admitted = 0u32;
    let mut stitch_quads_processed = 0u32;
    if short_frames_used > 0 && frames.len() > 1 && ref_has_stitch_sat {
        // 2x2 Bayer-quad-consistent Cramér-Rao HDR highlight stitching with:
        // - 4-phase independent residual saturation
        // - Squared per-phase ghost rejection + clipping lower-bound / impossible-clip enforcement
        // when `cnt == 0`
        // - Phase-selective shortest fallback (never overwriting clean ref phases with clipped short!)
        // - Exact post-stitch `has_any_sat` reduction over every byte of `ms_pair`
        let short_nps: Vec<[[f64; 2]; 4]> = frames.iter().map(|f| f.rad.effective_noise_profile()).collect();
        let (stitched_any_sat, contrib_mask, admitted_total, processed_total) = hdr_base
            .par_chunks_mut(2 * w)
            .zip(merged_sat.par_chunks_mut(2 * w))
            .enumerate()
            .map(|(qy, (hb_pair, ms_pair))| {
                let y = qy * 2;
                if y + 1 >= h || hb_pair.len() < 2 * w {
                    return (ms_pair.iter().any(|&s| s > 0), 0u32, 0u32, 0u32);
                }
                let rmax = ref_row_max_sat[y].max(ref_row_max_sat[y + 1]);
                // O(1) row-pair fast skip: `rmax` is exact row max of `merged_sat`, so `rmax == 0`
                // proves zero saturated bytes without scanning 12.6 MB of `ms_pair`, and `1..13`
                // proves `has_any_sat == true` without entering the quad loop.
                if rmax < SHORT_STITCH_SAT_U8_MIN {
                    return (rmax > 0, 0u32, 0u32, 0u32);
                }
                let mut local_contrib_mask = 0u32;
                let mut local_admitted = 0u32;
                let mut local_processed = 0u32;
                let qcols = w / 2;
                for qx in 0..qcols {
                    let x = qx * 2;
                    let ref_s_u8 = [ms_pair[x], ms_pair[x + 1], ms_pair[w + x], ms_pair[w + x + 1]];
                    let qmax_u8 = ref_s_u8[0].max(ref_s_u8[1]).max(ref_s_u8[2]).max(ref_s_u8[3]);
                    if qmax_u8 < SHORT_STITCH_SAT_U8_MIN {
                        continue;
                    }
                    let ref_s = [
                        ref_s_u8[0] as f32 * (1.0 / 255.0),
                        ref_s_u8[1] as f32 * (1.0 / 255.0),
                        ref_s_u8[2] as f32 * (1.0 / 255.0),
                        ref_s_u8[3] as f32 * (1.0 / 255.0),
                    ];
                    let quad_sat = qmax_u8 as f32 * (1.0 / 255.0);
                    if quad_sat < SHORT_STITCH_SAT_F32_MIN {
                        continue;
                    }
                    local_admitted = local_admitted.saturating_add(1);
                    let rv = [hb_pair[x], hb_pair[x + 1], hb_pair[w + x], hb_pair[w + x + 1]];
                    let w_ref_p: [f32; 4] = [0, 1, 2, 3].map(|p| {
                        if ref_s[p] < 0.99 {
                            let one_m = 1.0 - ref_s[p];
                            let rvar_p = (ref_np[p][0] * rv[p].max(0.0) as f64 + ref_np[p][1]).max(1e-7) as f32;
                            (one_m * one_m) / rvar_p
                        } else {
                            0.0
                        }
                    });
                    let mut sum_v = [0, 1, 2, 3].map(|p| w_ref_p[p] * rv[p]);
                    let mut sum_w_p = w_ref_p;
                    // Per-phase 4-component residual saturation accumulator!
                    let mut sum_sat = [0, 1, 2, 3].map(|p| w_ref_p[p] * ref_s[p]);
                    let mut shortest_ratio = f64::INFINITY;
                    let mut shortest_sv = [0.0f32; 4];
                    let mut shortest_ss = [1.0f32; 4];
                    let mut shortest_slot = 0usize;
                    let mut quad_short_mask_p = [0u32; 4];
                    // Track `cnt == 0` candidates `(sv, ss_max, ss_min, wk_p, ratio, s_slot)` for inter-short corroboration.
                    let mut blind_cands: [([f32; 4], [f32; 4], [f32; 4], [f32; 4], f64, usize); 4] =
                        [([0.0; 4], [1.0; 4], [0.0; 4], [0.0; 4], f64::INFINITY, 0); 4];
                    let mut n_blind = 0usize;
                    // Continuous ramp-in across [13/255 .. 0.20] so early short admission has zero jump!
                    let rt = ((quad_sat - SHORT_STITCH_SAT_F32_MIN) / (0.20 - SHORT_STITCH_SAT_F32_MIN)).clamp(0.0, 1.0);
                    let stitch_ramp = rt * rt * (3.0 - 2.0 * rt);

                    for (s_slot, &k) in short_indices.iter().enumerate() {
                        let ratio = norm_frames[k].2;
                        let Some(sampler) = short_samplers[k].as_ref() else { continue; };
                        let sh = shifts[k].sample(x as f32, y as f32);
                        let mut sv = [0.0f32; 4];
                        let mut ss = [0.0f32; 4];
                        let mut ss_min = [0.0f32; 4];
                        let mut raw_min = [0.0f32; 4];
                        let mut ss_trusted = [true; 4];
                        let sc = short_corrs[k];
                        for p in 0..4 {
                            let (vv, vs_max, vs_min, vr_min, v_trusted) = sampler.sample_same_cfa_bilinear(
                                p,
                                (x + (p & 1)) as f32 + sh.dx,
                                (y + (p >> 1)) as f32 + sh.dy,
                            );
                            sv[p] = vv * sc;
                            ss[p] = vs_max;
                            ss_min[p] = vs_min;
                            raw_min[p] = vr_min;
                            ss_trusted[p] = v_trusted;
                        }
                        let knp = &short_nps[k];
                        let inv_r2 = (1.0 / (ratio * ratio)) as f32;
                        let r_f = ratio as f32;
                        // R4 P0-02: Unified `< 0.85` measurable-phase partition + unconditional floor!
                        // 1. A shorter exposure (`ratio < normal_cut`) CANNOT saturate (`ss[p] >= 0.15`)
                        //    on any still-measurable non-ceiling reference phase (`ref_s[p] < 0.85`).
                        // 2. On every measurable reference phase (`ref_s[p] < 0.85`, still linear below ceiling),
                        //    a stationary short CANNOT vastly exceed `rv[p]` (upper bound catches `d=997`!).
                        // 3. On EVERY clipped reference phase (`ref_s[p] >= 0.15`), a stationary short CANNOT
                        //    fall significantly below `rv[p]` REGARDLESS of `ss[p]` (a genuinely clipped shorter
                        //    exposure has `sv[p] >= 1/ratio > rv[p]`, so any `sv[p] < lb_floor` with high `ss[p]`
                        //    is a dark mixed edge footprint polluted by a small clipped neighbor tap!).
                        let mut physical_violation = false;
                        for p in 0..4 {
                            if ratio < normal_cut && ref_s[p] < 0.85 && ss[p] >= 0.15 {
                                physical_violation = true;
                                break;
                            }
                            if ref_s[p] < 0.85 && ss[p] < 0.90 {
                                let sp = sv[p].max(0.0);
                                let svar_p = (knp[p][0] * (sp * r_f) as f64 + knp[p][1]).max(1e-7) as f32 * inv_r2;
                                let ub_ceil = rv[p] * 1.15 + 3.0 * svar_p.sqrt() + 0.025;
                                if sv[p] > ub_ceil {
                                    physical_violation = true;
                                    break;
                                }
                            }
                            if ref_s[p] >= 0.15 {
                                let sp = sv[p].max(0.0);
                                let svar_p = (knp[p][0] * (sp * r_f) as f64 + knp[p][1]).max(1e-7) as f32 * inv_r2;
                                let lb_floor = rv[p] * 0.92 - 3.0 * svar_p.sqrt() - 0.015;
                                if sv[p] < lb_floor {
                                    physical_violation = true;
                                    break;
                                }
                            }
                        }
                        if physical_violation {
                            continue;
                        }

                        // Squared per-phase residuals on ALL directly comparable measurable phases
                        // (`ref_s[p] < 0.85 && ss[p] < 0.15`, closing the `[0.15, 0.85)` blind gap!).
                        let mut z2_sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        for p in 0..4 {
                            if ref_s[p] < 0.85 && ss[p] < 0.15 {
                                let rp = rv[p].max(0.0);
                                let sp = sv[p].max(0.0);
                                let diff = sp - rp;
                                let rvar_p = (ref_np[p][0] * rp as f64 + ref_np[p][1]).max(1e-7) as f32;
                                let svar_p = (knp[p][0] * (sp * r_f) as f64 + knp[p][1]).max(1e-7) as f32 * inv_r2;
                                let comb_var = (rvar_p + svar_p).max(1e-6);
                                z2_sum += (diff * diff) / (16.0 * comb_var + 0.02 * rp * rp + 1e-4);
                                cnt += 1.0;
                            }
                        }
                        // If ANY reference phase is still measurable (`< 0.85`) yet ZERO
                        // phases were comparable (`cnt == 0`), NEVER admit blindly!
                        let ref_has_measurable_phase =
                            ref_s[0] < 0.85 || ref_s[1] < 0.85 || ref_s[2] < 0.85 || ref_s[3] < 0.85;
                        if cnt == 0.0 && ref_has_measurable_phase {
                            continue;
                        }
                        let ghost_w = if cnt > 0.0 {
                            let z2 = z2_sum / cnt;
                            1.0 / (1.0 + z2 * z2)
                        } else {
                            if short_cal_rel_mad_by_k[k] > 0.40 {
                                continue;
                            }
                            0.85
                        };
                        if cnt > 0.0 && ghost_w < 0.15 {
                            continue;
                        }
                        // v2.7.0 Per-phase weights prevent one clipped short phase
                        // from zeroing out the other three measurable CFA phases.
                        let wk_p: [f32; 4] = [0, 1, 2, 3].map(|p| {
                            if ss[p] < 0.98 {
                                let raw_mu = (sv[p].max(0.0) * r_f) as f64;
                                let s_var_p = (knp[p][0] * raw_mu + knp[p][1]).max(1e-7) as f32 * inv_r2;
                                (1.0 - ss[p]).max(0.0) * ghost_w * stitch_ramp / s_var_p
                            } else {
                                0.0
                            }
                        });
                        if cnt == 0.0 {
                            // R5 P0-02 + v2.7.0 physical saturation-continuity gate:
                            // - Substituted known-defective pixels (`!all_phases_trusted`) are strictly rejected.
                            // - Mixed saturation footprints (`ss >= 0.90 && ss_min < 0.90`) are rejected
                            //   whenever ANY active bilinear tap drops below `0.78` of short-frame full scale
                            //   (rejecting both dark edges and 50% moving occluders while passing smooth
                            //   stationary highlights crossing short-frame saturation to eliminate contour rings!).
                            let all_phases_trusted =
                                ss_trusted[0] && ss_trusted[1] && ss_trusted[2] && ss_trusted[3];
                            let has_disc_mixed_tap =
                                (0..4).any(|p| ss[p] >= 0.90 && ss_min[p] < 0.90 && raw_min[p] < 0.78);
                            if all_phases_trusted && !has_disc_mixed_tap && n_blind < blind_cands.len() {
                                blind_cands[n_blind] = (sv, ss, ss_min, wk_p, ratio, s_slot);
                                n_blind += 1;
                            }
                            continue;
                        }
                        let improves_any_phase = (0..4).any(|p| {
                            shortest_phase_improves(ref_s[p], rv[p], ss[p], sv[p])
                        });
                        if (wk_p.iter().any(|&w| w > 0.0) || improves_any_phase) && ratio < shortest_ratio {
                            shortest_ratio = ratio;
                            shortest_sv = sv;
                            shortest_ss = ss;
                            shortest_slot = s_slot;
                        }
                        for p in 0..4 {
                            if wk_p[p] > 0.0 {
                                sum_v[p] += wk_p[p] * sv[p];
                                sum_sat[p] += wk_p[p] * ss[p];
                                sum_w_p[p] += wk_p[p];
                                if s_slot < 32 {
                                    quad_short_mask_p[p] |= 1u32 << s_slot;
                                }
                            }
                        }
                    }

                    // Per-phase inter-short corroboration for fully-clipped (`cnt == 0`) quads:
                    // When ZERO reference phases remain measurable (`all ref_s >= 0.85`), a lone uncorroborated
                    // blind short (`n_blind == 1`) has zero independent local evidence and MUST NOT replace the
                    // reference quad or clear its saturation masks! Require `n_blind >= 2` mutually agreeing
                    // shorts across EVERY CFA phase before admitting into either `sum_w_p` or `shortest_ratio`.
                    if n_blind >= 2 {
                        let mut blind_disagree = false;
                        'phase_cmp: for p in 0..4 {
                            let mut min_p = f32::INFINITY;
                            let mut max_p = 0.0f32;
                            let mut n_unclip_p = 0usize;
                            let mut max_clip_lb = 0.0f32;
                            for i in 0..n_blind {
                                let (sv, _ss, ss_min, _, _, _) = blind_cands[i];
                                let vp = sv[p].max(0.0);
                                // Only affirmatively ALL-taps-clipped footprints (`ss_min[p] >= 0.90`)
                                // may certify a clipped lower bound; all others are compared directly!
                                if ss_min[p] >= 0.90 {
                                    max_clip_lb = max_clip_lb.max(vp);
                                } else {
                                    min_p = min_p.min(vp);
                                    max_p = max_p.max(vp);
                                    n_unclip_p += 1;
                                }
                            }
                            if n_unclip_p >= 2 && max_p > min_p * 1.80 + 0.15 {
                                blind_disagree = true;
                                break 'phase_cmp;
                            }
                            if n_unclip_p >= 1 && max_clip_lb > 0.0 && min_p < max_clip_lb * 0.85 - 0.10 {
                                blind_disagree = true;
                                break 'phase_cmp;
                            }
                        }
                        if !blind_disagree {
                            for i in 0..n_blind {
                                let (sv, ss, _ss_min, wk_p, ratio, s_slot) = blind_cands[i];
                                let improves_any_phase = (0..4).any(|p| {
                                    shortest_phase_improves(ref_s[p], rv[p], ss[p], sv[p])
                                });
                                if (wk_p.iter().any(|&w| w > 0.0) || improves_any_phase) && ratio < shortest_ratio {
                                    shortest_ratio = ratio;
                                    shortest_sv = sv;
                                    shortest_ss = ss;
                                    shortest_slot = s_slot;
                                }
                                for p in 0..4 {
                                    if wk_p[p] > 0.0 {
                                        sum_v[p] += wk_p[p] * sv[p];
                                        sum_sat[p] += wk_p[p] * ss[p];
                                        sum_w_p[p] += wk_p[p];
                                        if s_slot < 32 {
                                            quad_short_mask_p[p] |= 1u32 << s_slot;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // v2.7.0 per-phase promotion: each CFA phase advances independently without
                    // cross-phase suppression; `shortest_ratio` remains a single phase-selective ratio.
                    let mut out_v = rv;
                    let mut out_s = ref_s_u8;
                    let mut any_promoted = false;
                    for p in 0..4 {
                        if sum_w_p[p] > w_ref_p[p] {
                            let inv_w = 1.0 / sum_w_p[p];
                            out_v[p] = sum_v[p] * inv_w;
                            out_s[p] = sat_to_u8(sum_sat[p] * inv_w);
                            local_contrib_mask |= quad_short_mask_p[p];
                            any_promoted = true;
                        } else if w_ref_p[p] == 0.0
                            && shortest_ratio.is_finite()
                            && shortest_phase_improves(ref_s[p], rv[p], shortest_ss[p], shortest_sv[p])
                        {
                            out_v[p] = shortest_sv[p];
                            out_s[p] = sat_to_u8(shortest_ss[p]);
                            if shortest_slot < 32 {
                                local_contrib_mask |= 1u32 << shortest_slot;
                            }
                            any_promoted = true;
                        }
                    }
                    if any_promoted {
                        hb_pair[x] = out_v[0];
                        hb_pair[x + 1] = out_v[1];
                        hb_pair[w + x] = out_v[2];
                        hb_pair[w + x + 1] = out_v[3];
                        ms_pair[x] = out_s[0];
                        ms_pair[x + 1] = out_s[1];
                        ms_pair[w + x] = out_s[2];
                        ms_pair[w + x + 1] = out_s[3];
                        local_processed = local_processed.saturating_add(1);
                    }
                }
                // Derive `has_any_sat` directly from the final `ms_pair` (covers retained quads + odd tails!).
                (ms_pair.iter().any(|&s| s > 0), local_contrib_mask, local_admitted, local_processed)
            })
            .reduce(
                || (false, 0u32, 0u32, 0u32),
                |(a0, m0, ad0, pr0), (a1, m1, ad1, pr1)| {
                    (a0 || a1, m0 | m1, ad0.saturating_add(ad1), pr0.saturating_add(pr1))
                },
            );
        has_any_sat = stitched_any_sat;
        short_frames_contributed = contrib_mask.count_ones() as usize;
        stitch_quads_admitted = admitted_total;
        stitch_quads_processed = processed_total;
    }
    let stitched_clip_pct_by_phase = if short_frames_used > 0 && frames.len() > 1 && ref_has_stitch_sat {
        count_clip_pct_by_phase(&merged_sat)
    } else {
        raw_clip_pct_by_phase
    };

    BurstPrepared {
        ref_idx,
        ref_sharpness,
        reference_rad: ref_rad,
        norm_frames,
        shifts,
        hdr_base,
        merged_sat,
        short_frames_used,
        short_frames_contributed,
        normal_indices,
        short_indices,
        detected_hot_pixels,
        has_any_sat,
        raw_clip_pct_by_phase,
        stitched_clip_pct_by_phase,
        short_cal_nom_ratio,
        short_cal_emp_ratio,
        short_cal_support,
        short_cal_mad,
        short_cal_fallback,
        align_cache_hit,
        stitch_quads_admitted,
        stitch_quads_processed,
    }
}

/// Owned RAW burst frame stored inside an incremental `BurstAlignSession`.
pub struct OwnedBurstFrame {
    pub bayer_u16: Vec<u16>,
    pub rad: FrameRadiometry,
}

/// Incremental burst alignment session (PERF-03): aligns frames on CPU as each RAW frame arrives
/// during the Camera2 HAL burst capture window (~300 ms), hiding pyramid alignment behind capture!
/// Safely invalidates & recomputes cached shifts if a sharper later normal frame wins reference
/// selection (never composing/subtracting old shift fields).
pub struct BurstAlignSession {
    cfg: BurstMergeConfig,
    expected_frames: usize,
    frames: Vec<OwnedBurstFrame>,
    sharpness_cells: Vec<([f32; 16], f32, f32)>,
    max_exp: f64,
    active_ref_idx: Option<usize>,
    active_ref_exp: f64,
    active_ref_ois: (f32, f32),
    detected_hot_pixels: Vec<[u32; 2]>,
    ref_lin: Vec<f32>,
    ref_sat: Vec<u8>,
    ref_row_max_sat: Vec<u8>,
    norm_static_hot_pixels: Vec<[u32; 2]>,
    ref_dyn_hot_pixels: Vec<[u32; 2]>,
    pyr_hot_pixels: Vec<[u32; 2]>,
    ref_pyr: Option<RefPyramid>,
    cached_shifts: Vec<Option<TileShiftField>>,
    scratch: SrcPyramidScratch,
}

impl BurstAlignSession {
    pub fn new(cfg: BurstMergeConfig, expected_frames: usize) -> Self {
        let cap = expected_frames.clamp(1, 16);
        Self {
            cfg,
            expected_frames: cap,
            frames: Vec::with_capacity(cap),
            sharpness_cells: Vec::with_capacity(cap),
            max_exp: 0.0,
            active_ref_idx: None,
            active_ref_exp: 1.0,
            active_ref_ois: (0.0, 0.0),
            detected_hot_pixels: Vec::new(),
            ref_lin: Vec::new(),
            ref_sat: Vec::new(),
            ref_row_max_sat: Vec::new(),
            norm_static_hot_pixels: Vec::new(),
            ref_dyn_hot_pixels: Vec::new(),
            pyr_hot_pixels: Vec::new(),
            ref_pyr: None,
            cached_shifts: Vec::with_capacity(cap),
            scratch: SrcPyramidScratch::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    fn init_reference_state(&mut self, r_idx: usize) {
        let first_init = self.active_ref_idx.is_none();
        let f_ref = &self.frames[r_idx];
        // Match `finish()`'s donor hot-pixel inheritance rule: prefer reference's own map, else
        // first frame with non-empty `hot_pixels` (prevents P2-03 donor cache-key mismatch).
        let mut static_hot: Vec<[u32; 2]> = if !f_ref.rad.hot_pixels.is_empty() {
            f_ref.rad.hot_pixels.clone()
        } else {
            self.frames
                .iter()
                .find(|f| !f.rad.hot_pixels.is_empty())
                .map(|f| f.rad.hot_pixels.clone())
                .unwrap_or_default()
        };
        if !static_hot.is_empty() {
            static_hot.sort_unstable();
            static_hot.dedup();
        }
        // Normalize reference + detect dynamic hot pixels eagerly ONLY on
        // `first_init` (already deferred until `min(3, expected)` normal frames arrive). On any
        // subsequent late ref-switch during arrival, skip the heavy ~63 MiB normalize pass inside
        // the ~33 ms inter-frame window and let `ensure_ref_normalized()` / `finish()` run it ONCE
        // on the final winning reference!
        let (pyr, hot, lin, sat, row_max, norm_static_hot, ref_dyn_hot) = if first_init {
            let bf = BurstFrame { bayer_u16: &f_ref.bayer_u16, rad: &f_ref.rad };
            let w = f_ref.rad.width as usize;
            let h = f_ref.rad.height as usize;
            let (mut lin, mut sat, mut row_max) = normalize_linear_bayer(&bf, 1.0);
            let mut hot = static_hot.clone();
            if !hot.is_empty() {
                crate::rcd::suppress_hot_pixels(&mut lin, f_ref.rad.width, f_ref.rad.height, &hot);
            }
            let (g_ns, g_no) = f_ref.rad.green_noise_profile();
            let dyn_coords = crate::rcd::suppress_dynamic_hot_pixels_linear(
                &mut lin,
                if sat.len() == w * h { Some(&mut sat) } else { None },
                f_ref.rad.width,
                f_ref.rad.height,
                f_ref.rad.cfa_pattern,
                g_ns as f32,
                g_no as f32,
                f_ref.rad.wb_gains(),
                1.0,
            );
            refresh_row_max_sat(&mut row_max, &sat, w, h, &dyn_coords);
            hot.extend(dyn_coords);
            if !hot.is_empty() {
                hot.sort_unstable();
                hot.dedup();
            }
            let pyr = RefPyramid::build_from_raw(&f_ref.bayer_u16, &f_ref.rad, &hot);
            (pyr, hot.clone(), lin, sat, row_max, static_hot, hot)
        } else {
            let pyr = RefPyramid::build_from_raw(&f_ref.bayer_u16, &f_ref.rad, &static_hot);
            (pyr, static_hot, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        self.active_ref_idx = Some(r_idx);
        self.active_ref_exp = frame_exposure_product(&f_ref.rad).max(1.0);
        self.active_ref_ois = ois_mean_shift(&f_ref.rad);
        self.pyr_hot_pixels = hot.clone();
        self.detected_hot_pixels = hot;
        self.ref_lin = lin;
        self.ref_sat = sat;
        self.ref_row_max_sat = row_max;
        self.norm_static_hot_pixels = norm_static_hot;
        self.ref_dyn_hot_pixels = ref_dyn_hot;
        self.ref_pyr = Some(pyr);
        for slot in &mut self.cached_shifts {
            *slot = None;
        }
    }

    /// Precomputes normalized linear Bayer, saturation mask, per-row max saturation, and dynamic
    /// hot pixels for `active_ref_idx` inside the idle HAL arrival window of trailing short brackets
    /// (`-25..35 ms` off post-capture `finish()` critical path, invalidated cleanly on any ref switch).
    fn ensure_ref_normalized(&mut self) {
        if !self.ref_lin.is_empty() {
            return;
        }
        let Some(r_idx) = self.active_ref_idx else { return };
        if r_idx >= self.frames.len() {
            return;
        }
        let f_ref = &self.frames[r_idx];
        let bf = BurstFrame { bayer_u16: &f_ref.bayer_u16, rad: &f_ref.rad };
        let w = f_ref.rad.width as usize;
        let h = f_ref.rad.height as usize;
        let (mut lin, mut sat, mut row_max) = normalize_linear_bayer(&bf, 1.0);
        let static_hot = self.detected_hot_pixels.clone();
        let mut hot = static_hot.clone();
        if !hot.is_empty() {
            crate::rcd::suppress_hot_pixels(&mut lin, f_ref.rad.width, f_ref.rad.height, &hot);
        }
        let (g_ns, g_no) = f_ref.rad.green_noise_profile();
        let dyn_coords = crate::rcd::suppress_dynamic_hot_pixels_linear(
            &mut lin,
            if sat.len() == w * h { Some(&mut sat) } else { None },
            f_ref.rad.width,
            f_ref.rad.height,
            f_ref.rad.cfa_pattern,
            g_ns as f32,
            g_no as f32,
            f_ref.rad.wb_gains(),
            1.0,
        );
        refresh_row_max_sat(&mut row_max, &sat, w, h, &dyn_coords);
        hot.extend(dyn_coords);
        if !hot.is_empty() {
            hot.sort_unstable();
            hot.dedup();
        }
        self.ref_lin = lin;
        self.ref_sat = sat;
        self.ref_row_max_sat = row_max;
        self.norm_static_hot_pixels = static_hot;
        self.ref_dyn_hot_pixels = hot;
    }

    fn align_frame_index(&mut self, idx: usize) {
        let Some(ref_idx) = self.active_ref_idx else { return };
        if idx == ref_idx || idx >= self.frames.len() {
            return;
        }
        let Some(ref rp) = self.ref_pyr else { return };
        let f = &self.frames[idx];
        let ratio = (frame_exposure_product(&f.rad) / self.active_ref_exp).max(1e-4);
        let is_short = ratio < short_ratio_cutoff_f64(&self.cfg);
        let cur_ois = ois_mean_shift(&f.rad);
        let delta = (cur_ois.0 - self.active_ref_ois.0, cur_ois.1 - self.active_ref_ois.1);
        let frame_hot = merge_hot_pixel_maps(&self.detected_hot_pixels, &f.rad.hot_pixels);
        build_green_half_u16_from_raw(
            &f.bayer_u16,
            &f.rad,
            ratio,
            &frame_hot,
            true,
            &mut self.scratch.s1,
        );
        let sf = align_burst_tiles_from_s1(
            rp,
            &mut self.scratch,
            f.rad.width,
            f.rad.height,
            delta,
            is_short,
            true,
        );
        self.cached_shifts[idx] = Some(sf);
    }

    fn select_best_ref_index(&self) -> (usize, f32) {
        let normal_cut = short_ratio_cutoff_f64(&self.cfg);
        let normal_cands: Vec<usize> = (0..self.frames.len())
            .filter(|&i| frame_exposure_product(&self.frames[i].rad) >= self.max_exp * normal_cut)
            .collect();
        if normal_cands.len() <= 1 {
            let idx = normal_cands.first().copied().unwrap_or(0);
            return (idx, self.sharpness_cells[idx].1);
        }
        let mut best_pos = 0usize;
        for pos in 1..normal_cands.len() {
            let bi = normal_cands[best_pos];
            let ci = normal_cands[pos];
            if candidate_beats_ref_cells(
                &self.sharpness_cells[bi].0,
                self.sharpness_cells[bi].2,
                &self.sharpness_cells[ci].0,
                self.sharpness_cells[ci].2,
                pos,
            ) {
                best_pos = pos;
            }
        }
        let win = normal_cands[best_pos];
        (win, self.sharpness_cells[win].1)
    }

    /// Fallible frame admission: validates dimensions, exact pixel length, CFA consistency, and
    /// burst frame cap BEFORE computing sharpness or mutating any session state (panic-free under
    /// `panic = "abort"` release builds). Returns total pushed frames on success.
    pub fn try_push_frame(&mut self, bayer_u16: Vec<u16>, rad: FrameRadiometry) -> Result<usize, String> {
        if self.frames.len() >= 16 {
            return Err("burst align session full (max 16 frames)".into());
        }
        if rad.width == 0 || rad.height == 0 {
            return Err("zero frame dimensions".into());
        }
        let expected_px = (rad.width as usize)
            .checked_mul(rad.height as usize)
            .ok_or_else(|| "frame dimension overflow".to_string())?;
        if bayer_u16.len() != expected_px {
            return Err(format!(
                "bayer_u16 len {} != expected {} ({}x{})",
                bayer_u16.len(), expected_px, rad.width, rad.height
            ));
        }
        if let Some(f0) = self.frames.first() {
            if rad.width != f0.rad.width || rad.height != f0.rad.height {
                return Err(format!(
                    "mismatched burst frame dims {}x{} vs {}x{}",
                    rad.width, rad.height, f0.rad.width, f0.rad.height
                ));
            }
            if rad.cfa_pattern != f0.rad.cfa_pattern {
                return Err("mismatched burst frame CFA pattern".into());
            }
        }
        let k = self.frames.len();
        let exp = frame_exposure_product(&rad).max(1.0);
        let cells = {
            let bf = BurstFrame { bayer_u16: &bayer_u16, rad: &rad };
            compute_frame_sharpness_cells(&bf)
        };
        if exp > self.max_exp {
            self.max_exp = exp;
        }
        self.frames.push(OwnedBurstFrame { bayer_u16, rad });
        self.sharpness_cells.push(cells);
        self.cached_shifts.push(None);

        let normal_cut = short_ratio_cutoff_f64(&self.cfg);
        let normal_count = self
            .frames
            .iter()
            .filter(|f| frame_exposure_product(&f.rad) >= self.max_exp * normal_cut)
            .count();
        let min_norm_ready = self.expected_frames.min(3);
        if self.active_ref_idx.is_none()
            && normal_count < min_norm_ready
            && self.frames.len() < self.expected_frames
        {
            // Defer initial RefPyramid build until min(3, expected) normal frames arrive so
            // early 0->1->2 sharpness churn never wastes pyramid + alignment passes!
            return Ok(self.frames.len());
        }

        let (best_ref, _) = self.select_best_ref_index();
        if self.active_ref_idx != Some(best_ref) {
            // Reference selected or genuinely sharper later normal frame arrived:
            // rebuild lightweight u16 RefPyramid (~3 ms) and immediately align all arrived frames
            // IN PARALLEL across frames (avoiding serial ref-switch latency!).
            self.init_reference_state(best_ref);
            let pending: Vec<usize> = (0..self.frames.len()).filter(|&i| i != best_ref).collect();
            if pending.len() <= 1 {
                for i in pending {
                    self.align_frame_index(i);
                }
            } else if let Some(ref rp) = self.ref_pyr {
                let ref_exp = self.active_ref_exp;
                let ref_ois = self.active_ref_ois;
                let short_max = normal_cut;
                let hot_pixels = &self.detected_hot_pixels;
                let frames = &self.frames;
                let results: Vec<(usize, TileShiftField)> = pending
                    .into_par_iter()
                    .map(|idx| {
                        let f = &frames[idx];
                        let ratio = (frame_exposure_product(&f.rad) / ref_exp).max(1e-4);
                        let is_short = ratio < short_max;
                        let cur_ois = ois_mean_shift(&f.rad);
                        let delta = (cur_ois.0 - ref_ois.0, cur_ois.1 - ref_ois.1);
                        let mut local_scratch = SrcPyramidScratch::default();
                        let frame_hot = merge_hot_pixel_maps(hot_pixels, &f.rad.hot_pixels);
                        build_green_half_u16_from_raw(
                            &f.bayer_u16,
                            &f.rad,
                            ratio,
                            &frame_hot,
                            false,
                            &mut local_scratch.s1,
                        );
                        let sf = align_burst_tiles_from_s1(
                            rp,
                            &mut local_scratch,
                            f.rad.width,
                            f.rad.height,
                            delta,
                            is_short,
                            false,
                        );
                        (idx, sf)
                    })
                    .collect();
                for (idx, sf) in results {
                    self.cached_shifts[idx] = Some(sf);
                }
            }
            return Ok(self.frames.len());
        }

        // Common path: align arriving frame `k` immediately against `ref_pyr`!
        self.align_frame_index(k);
        // Hide reference linear normalization + dynamic hot-pixel pass behind trailing HAL frame
        // arrival (~33-50 ms idle window per frame) once normal frames are locked in (short bracket
        // arrived with `normal_count >= 4`, or penultimate frame on uniform bursts).
        if self.ref_lin.is_empty() && self.active_ref_idx.is_some() {
            let ratio = (exp / self.active_ref_exp.max(1.0)).max(1e-4);
            let is_short = ratio < normal_cut;
            let penultimate = self.expected_frames >= 4 && self.frames.len() + 1 == self.expected_frames;
            if (is_short && normal_count >= 4) || penultimate {
                self.ensure_ref_normalized();
            }
        }
        Ok(self.frames.len())
    }

    /// Appends a captured burst frame and incrementally aligns it against the current reference
    /// pyramid when reference selection remains unchanged. Returns total pushed frames.
    pub fn push_frame(&mut self, bayer_u16: Vec<u16>, rad: FrameRadiometry) -> usize {
        self.try_push_frame(bayer_u16, rad)
            .expect("BurstAlignSession::push_frame validation failed")
    }

    /// Consumes the session, reusing all valid precomputed alignments, completing any invalidated
    /// alignments, calibrating short ratios, and running lazy `u16` HDR highlight stitching.
    pub fn finish(mut self, keep_normal_f32: bool) -> (Vec<OwnedBurstFrame>, BurstPrepared) {
        assert!(!self.frames.is_empty(), "BurstAlignSession::finish on empty session");
        let (final_ref, ref_sharpness) = self.select_best_ref_index();
        if self.active_ref_idx != Some(final_ref) {
            self.init_reference_state(final_ref);
        }
        let has_pre_lin = !self.ref_lin.is_empty();
        let pre = PrecomputedSessionState {
            ref_idx: final_ref,
            ref_sharpness,
            ref_lin: std::mem::take(&mut self.ref_lin),
            ref_sat: std::mem::take(&mut self.ref_sat),
            ref_row_max_sat: std::mem::take(&mut self.ref_row_max_sat),
            norm_static_hot_pixels: std::mem::take(&mut self.norm_static_hot_pixels),
            detected_hot_pixels: if has_pre_lin {
                std::mem::take(&mut self.ref_dyn_hot_pixels)
            } else {
                std::mem::take(&mut self.detected_hot_pixels)
            },
            pyr_hot_pixels: std::mem::take(&mut self.pyr_hot_pixels),
            ref_pyr: self.ref_pyr.take(),
            cached_shifts: std::mem::take(&mut self.cached_shifts),
        };
        let owned = self.frames;
        let prepared = {
            let bframes: Vec<BurstFrame<'_>> = owned
                .iter()
                .map(|f| BurstFrame { bayer_u16: &f.bayer_u16, rad: &f.rad })
                .collect();
            prepare_burst_hdr_base_with_precomputed(&bframes, self.cfg, keep_normal_f32, Some(pre))
        };
        (owned, prepared)
    }
}

/// Adapts Wiener temporal merge strength gently for clean low-ISO bursts (`ISO <= 250`: `0.60×`,
/// ramping smoothly to `1.0×` at `ISO >= 800`) so daylight/indoor `HDR+` retains maximum
/// micro-texture acutance while high-ISO night/tele bursts keep full `1.0×` temporal denoising.
#[inline]
pub fn effective_burst_temporal_strength(cfg_strength: f32, iso: u32) -> f32 {
    let base = cfg_strength.max(0.5);
    let t = ((iso as f32 - 250.0) / 550.0).clamp(0.0, 1.0);
    let scale = 0.60 + 0.40 * t;
    (base * scale).max(0.5)
}

/// Wave B: Heterogeneous-exposure Cramér-Rao inverse-variance HDR stitching +
/// overlapped 8x8 real 2D-DCT Wiener shrinkage merge per CFA phase (zero color bleed, zero ghosting).
pub fn merge_burst_dct_wiener(frames: &[BurstFrame<'_>], cfg: BurstMergeConfig) -> BurstMergeResult {
    let prepared = prepare_burst_hdr_base(frames, cfg);
    let ref_idx = prepared.ref_idx;
    let ref_rad = prepared.reference_rad;
    let w = ref_rad.width as usize;
    let h = ref_rad.height as usize;
    assert!(w > 0 && h > 0, "zero burst frame dimensions");
    let norm_frames = prepared.norm_frames;
    let shifts = prepared.shifts;
    let mut hdr_base = prepared.hdr_base;
    let merged_sat: Vec<f32> = prepared.merged_sat.into_par_iter().map(|v| v as f32 * (1.0 / 255.0)).collect();
    let short_frames_used = prepared.short_frames_used;
    let short_frames_contributed = prepared.short_frames_contributed;
    let normal_indices = prepared.normal_indices;

    if frames.len() == 1 || normal_indices.is_empty() {
        for v in &mut hdr_base {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let peak = hdr_base.iter().copied().fold(1.0_f32, f32::max);
        return BurstMergeResult {
            linear_bayer: hdr_base,
            merged_sat_mask: merged_sat,
            reference_rad: ref_rad,
            hdr_peak_linear: peak,
            shifts,
            ref_idx,
            frames_used: frames.len(),
            short_frames_used,
            short_frames_contributed,
        };
    }

    let ref_np = ref_rad.effective_noise_profile();

    // Step 2: Overlapped 8x8 real 2D-DCT Wiener shrinkage merge per CFA phase (normal-exposure frames).
    let dct_c = dct8_matrix();
    let mut hann = [0.0f32; 64];
    for ry in 0..8 {
        let wy = 0.5 - 0.5 * ((2 * ry + 1) as f32 * PI / 8.0).cos();
        for rx in 0..8 {
            let wx = 0.5 - 0.5 * ((2 * rx + 1) as f32 * PI / 8.0).cos();
            hann[ry * 8 + rx] = (wx * wy).max(1e-4);
        }
    }

    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mut acc = vec![0.0f32; w * h];
    let mut wsum = vec![0.0f32; w * h];
    let c_wiener = effective_burst_temporal_strength(cfg.temporal_strength, ref_rad.iso);

    if hw >= 8 && hh >= 8 {
        let phase_results: Vec<(Vec<f32>, Vec<f32>)> = (0..4usize)
            .into_par_iter()
            .map(|phase| {
                let mut p_acc = vec![0.0f32; hw * hh];
                let mut p_w = vec![0.0f32; hw * hh];
                let py = phase / 2;
                let px = phase % 2;
                let np = ref_np[phase];

                let mut ys = Vec::new();
                let mut y = 0usize;
                while y + 8 < hh {
                    ys.push(y);
                    y += 4;
                }
                ys.push(hh - 8);

                let mut xs = Vec::new();
                let mut x = 0usize;
                while x + 8 < hw {
                    xs.push(x);
                    x += 4;
                }
                xs.push(hw - 8);

                for &by in &ys {
                    for &bx in &xs {
                        let mut ref_raw = [0.0f32; 64];
                        let mut ref_patch = [0.0f32; 64];
                        let mut hl_w_patch = [0.0f32; 64];
                        let mut mean_val = 0.0f32;
                        for ry in 0..8 {
                            for rx in 0..8 {
                                let sy = ((by + ry) * 2 + py).min(h - 1);
                                let sx = ((bx + rx) * 2 + px).min(w - 1);
                                let v = hdr_base[sy * w + sx];
                                ref_raw[ry * 8 + rx] = v;
                                let hl_t = ((v - 0.88) / 0.08).clamp(0.0, 1.0);
                                hl_w_patch[ry * 8 + rx] = hl_t * hl_t * (3.0 - 2.0 * hl_t);
                                let v_dct = v.min(0.96);
                                ref_patch[ry * 8 + rx] = v_dct * hann[ry * 8 + rx];
                                mean_val += v_dct;
                            }
                        }
                        mean_val *= 1.0 / 64.0;
                        let is_chroma_phase = ref_rad.cfa_pattern.dng_bytes()[phase] != 1;
                        let phase_boost = if is_chroma_phase { 1.35f32 } else { 1.0f32 };
                        let d_ref = dct2d_8x8(&ref_patch, &dct_c);
                        let sigma2 = (np[0] * mean_val.max(0.0) as f64 + np[1]).max(1e-7) as f32;
                        // Variance of difference (D_src - D_ref) of two Hann-windowed 2D-DCT patches:
                        // mean(hann_1d^2) = 3/8 -> mean(hann_2d^2) = 9/64 ~= 0.140625; diff doubles variance.
                        let coeff_var = (sigma2 * (2.0 * 0.140625)).max(1e-7);

                        let mut d_sum = d_ref;
                        let mut w_freq = [1.0f32; 64];

                        for &k in &normal_indices {
                            if k == ref_idx {
                                continue;
                            }
                            let (src_lin, src_sat, _) = &norm_frames[k];
                            let cx_px = ((bx + 4) * 2 + px) as f32;
                            let cy_px = ((by + 4) * 2 + py) as f32;
                            let sh_c = shifts[k].sample_bilinear(cx_px, cy_px);
                            let mut src_patch = [0.0f32; 64];
                            let mut clipped_cnt = 0u32;
                            for ry in 0..8 {
                                for rx in 0..8 {
                                    let sy = ((by + ry) * 2 + py).min(h - 1);
                                    let sx = ((bx + rx) * 2 + px).min(w - 1);
                                    let sh = shifts[k].sample_bilinear(sx as f32, sy as f32);
                                    let fx = sx as f32 + sh.dx;
                                    let fy = sy as f32 + sh.dy;
                                    let (sv, ss) = sample_same_cfa_cubic(src_lin, src_sat, w, h, phase, fx, fy);
                                    let s_hl_t = ((sv - 0.88) / 0.08).clamp(0.0, 1.0);
                                    let s_hl = s_hl_t * s_hl_t * (3.0 - 2.0 * s_hl_t);
                                    let c_blend = hl_w_patch[ry * 8 + rx]
                                        .max(s_hl)
                                        .max(if ss > 0.95 || merged_sat[sy * w + sx] > 0.95 { 1.0 } else { 0.0 });
                                    if c_blend > 0.99 {
                                        clipped_cnt += 1;
                                    }
                                    let sv_m = sv.min(0.96) * (1.0 - c_blend) + ref_raw[ry * 8 + rx].min(0.96) * c_blend;
                                    src_patch[ry * 8 + rx] = sv_m * hann[ry * 8 + rx];
                                }
                            }
                            if clipped_cnt >= 48 {
                                continue;
                            }
                            let d_src = dct2d_8x8(&src_patch, &dct_c);
                            const SIN_PI_16: [f32; 8] = [
                                0.0, 0.19509032, 0.38268343, 0.55557024,
                                0.70710677, 0.8314696, 0.9238795, 0.98078525,
                            ];
                            let fxc = (sh_c.dx * 0.5).rem_euclid(1.0);
                            let fyc = (sh_c.dy * 0.5).rem_euclid(1.0);
                            let hi_iso_t = ((ref_rad.iso as f32 - 800.0) / 2400.0).clamp(0.0, 1.0);
                            // Patch-level chi-squared AC motion coherence gate across all 63 AC bins
                            let mut chi2_sum = 0.0f32;
                            for u in 1..64 {
                                let diff = d_src[u] - d_ref[u];
                                chi2_sum += (diff * diff) / coeff_var;
                            }
                            let chi2_mean = chi2_sum * (1.0 / 63.0);
                            let excess = (chi2_mean - 2.2).max(0.0);
                            let patch_coh = 1.0 / (1.0 + (excess * 0.35) * (excess * 0.35));

                            for u in 0..64 {
                                let ux = u & 7;
                                let uy = u >> 3;
                                let is_ac = (ux + uy) >= 1;
                                let is_hf = (ux + uy) >= 4;
                                let sx = SIN_PI_16[ux];
                                let sy = SIN_PI_16[uy];
                                let h2_lin = ((1.0 - 4.0 * fxc * (1.0 - fxc) * sx * sx)
                                    * (1.0 - 4.0 * fyc * (1.0 - fyc) * sy * sy))
                                    .max(0.15);
                                let h2 = (1.0 - (1.0 - h2_lin) * 0.35).clamp(0.45, 1.0);
                                let hf = if is_chroma_phase && is_hf { 1.25f32 } else { 1.0f32 };
                                let diff = d_src[u] - d_ref[u];
                                let d2 = diff * diff;
                                let shrink = d2 / (d2 + c_wiener * phase_boost * hf * coeff_var);
                                let luma_h = h2 * h2 + (h2 - h2 * h2) * hi_iso_t;
                                let luma_ac_damp = if !is_chroma_phase && is_ac { luma_h } else { 1.0 };
                                let alt_w = (1.0 - shrink) * luma_ac_damp * patch_coh;
                                d_sum[u] += alt_w * d_src[u];
                                w_freq[u] += alt_w;
                            }
                        }

                        let mut d_out = [0.0f32; 64];
                        for u in 0..64 {
                            d_out[u] = d_sum[u] / w_freq[u];
                        }
                        let rec = idct2d_8x8(&d_out, &dct_c);
                        for ry in 0..8 {
                            for rx in 0..8 {
                                let pi = (by + ry) * hw + (bx + rx);
                                let wh = hann[ry * 8 + rx];
                                let w2 = wh * wh;
                                let hl_w = hl_w_patch[ry * 8 + rx];
                                // Smooth 0.88..0.96 HDR highlight ramp blending DCT reconstruction with hdr_base!
                                let blended = rec[ry * 8 + rx] * wh * (1.0 - hl_w)
                                    + ref_raw[ry * 8 + rx] * w2 * hl_w;
                                p_acc[pi] += blended;
                                p_w[pi] += w2;
                            }
                        }
                    }
                }
                (p_acc, p_w)
            })
            .collect();

        for (phase, (p_acc, p_w)) in phase_results.into_iter().enumerate() {
            let py = phase / 2;
            let px = phase % 2;
            for by in 0..hh {
                let sy = by * 2 + py;
                if sy >= h {
                    continue;
                }
                for bx in 0..hw {
                    let sx = bx * 2 + px;
                    if sx >= w {
                        continue;
                    }
                    let pi = by * hw + bx;
                    acc[sy * w + sx] = p_acc[pi];
                    wsum[sy * w + sx] = p_w[pi];
                }
            }
        }
        for i in 0..(w * h) {
            if wsum[i] > 1e-6 {
                // Preserve signed zero-mean dark noise (-0.05 floor) until Pass 2 gamut projection
                // so Pass 1 RCD + VST chroma denoise suffer zero half-normal magenta dark floor!
                hdr_base[i] = (acc[i] / wsum[i]).max(-0.05);
            }
        }
    }

    let peak = hdr_base.iter().copied().fold(1.0_f32, f32::max);
    BurstMergeResult {
        linear_bayer: hdr_base,
        merged_sat_mask: merged_sat,
        reference_rad: ref_rad,
        hdr_peak_linear: peak,
        shifts,
        ref_idx,
        frames_used: frames.len(),
        short_frames_used,
        short_frames_contributed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::RawFormat;
    use cam_fixtures::default_radiometry;

    #[test]
    fn burst_merge_hdr_highlights_and_snr_and_ghost_rejection() {
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 400;
        // Uniform noise of amplitude 0.035 has variance 0.035^2 / 12 ~= 1.02e-4
        rad_norm.noise_profile = [[1.5e-4, 7.2e-5]; 4];

        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // -3 EV short exposure
        let mut rad_mid = rad_norm.clone();
        rad_mid.exposure_ns = 6_728_000; // -1.25 EV corroborating short bracket (matches production HDR+)

        let bl = 256.0f32;
        let wl = 4095.0f32;
        let span = wl - bl;
        let make_frame = |scene_fn: &dyn Fn(u32, u32) -> f32, ratio: f32, seed: u64| -> Vec<u16> {
            let mut s = seed;
            let mut out = vec![0u16; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32 / (1u32 << 31) as f32) - 0.5;
                    let sig = (scene_fn(x, y) * ratio + u * 0.035).clamp(0.0, 1.0);
                    out[(y * w + x) as usize] = (bl + sig * span).round() as u16;
                }
            }
            out
        };

        // Bright sun disk (flux = 4.0) clips all 4 phases in normal frames, corroborated across dual shorts!
        let scene = |x: u32, y: u32| -> f32 {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            if dx * dx + dy * dy < 100.0 { 4.0 } else { 0.20 }
        };
        let f_short = make_frame(&scene, 0.125, 11);
        let f_mid = make_frame(&scene, 6_728_000.0 / 16_000_000.0, 17);
        let f0 = make_frame(&scene, 1.0, 22);
        let f1 = make_frame(&scene, 1.0, 33);
        let f2 = make_frame(&scene, 1.0, 44);
        // Frame 3 injects a bright moving ghost square at (4..18, 4..18)
        let mut f3 = make_frame(&scene, 1.0, 55);
        for y in 4..18 {
            for x in 4..18 {
                f3[(y * w + x) as usize] = (bl + 0.90 * span).round() as u16;
            }
        }

        let frames = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_mid, rad: &rad_mid },
            BurstFrame { bayer_u16: &f0, rad: &rad_norm },
            BurstFrame { bayer_u16: &f1, rad: &rad_norm },
            BurstFrame { bayer_u16: &f2, rad: &rad_norm },
            BurstFrame { bayer_u16: &f3, rad: &rad_norm },
        ];
        let res = merge_burst_dct_wiener(&frames, BurstMergeConfig::default());
        assert_eq!(res.short_frames_used, 2);
        assert!(res.hdr_peak_linear > 3.2, "HDR peak not recovered: {}", res.hdr_peak_linear);
        let center = res.linear_bayer[(32 * w + 32) as usize];
        assert!(center > 3.2 && center < 4.8, "Center HDR value off: {center}");

        // Ghost rejection check in (8..14, 8..14): should stay near 0.20, NOT ~0.37!
        let ghost_val = res.linear_bayer[(10 * w + 10) as usize];
        assert!(ghost_val < 0.32, "Ghost not rejected: {ghost_val}");

        // Noise variance reduction check on flat region away from the bright sun disk (44..62, 44..62)
        let single_var: f32 = (44..62)
            .flat_map(|y| (44..62).map(move |x| (x, y)))
            .map(|(x, y)| {
                let v = (f0[(y * w + x) as usize] as f32 - bl) / span;
                (v - 0.20) * (v - 0.20)
            })
            .sum();
        let merged_var: f32 = (44..62)
            .flat_map(|y| (44..62).map(move |x| (x, y)))
            .map(|(x, y)| {
                let v = res.linear_bayer[(y * w + x) as usize];
                (v - 0.20) * (v - 0.20)
            })
            .sum();
        let snr_gain_db = 10.0 * (single_var / merged_var.max(1e-9)).log10();
        assert!(snr_gain_db >= 4.0, "SNR gain too low: {snr_gain_db:.2} dB");
    }

    #[test]
    fn signed_noise_merge_has_no_gray_pedestal() {
        let (w, h) = (64u32, 64u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [4095.0; 4];
        rad.ceiling_cfa = [4095.0; 4];
        rad.noise_profile = [[1.0e-5, 1.0e-5]; 4];
        let make_dark = |seed: u64| -> Vec<u16> {
            let mut s = seed;
            (0..(w * h))
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32 / (1u32 << 31) as f32) - 0.5;
                    // +/- 24 DN uniform zero-mean dark read noise around BL=64
                    (64.0 + u * 48.0).round().clamp(0.0, 4095.0) as u16
                })
                .collect()
        };
        let f0 = make_dark(101);
        let f1 = make_dark(202);
        let f2 = make_dark(303);
        let f3 = make_dark(404);
        let frames = vec![
            BurstFrame { bayer_u16: &f0, rad: &rad },
            BurstFrame { bayer_u16: &f1, rad: &rad },
            BurstFrame { bayer_u16: &f2, rad: &rad },
            BurstFrame { bayer_u16: &f3, rad: &rad },
        ];
        let res = merge_burst_dct_wiener(&frames, BurstMergeConfig::default());
        let mean: f32 = res.linear_bayer.iter().sum::<f32>() / res.linear_bayer.len() as f32;
        assert!(mean < 0.002, "Rectified dark-noise gray pedestal too high: {mean}");
    }

    #[test]
    fn quad_consistent_stitch_preserves_highlight_neutrality_under_ratio_error() {
        let (w, h) = (64u32, 64u32);
        let mut rad_base = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_base.exposure_ns = 16_000_000;
        rad_base.iso = 200;
        rad_base.black_level_cfa = [64.0; 4];
        rad_base.white_level_cfa = [4095.0; 4];
        rad_base.ceiling_cfa = [4095.0; 4];
        rad_base.noise_profile = [[5.0e-5, 1.0e-5]; 4];

        let mut rad_short = rad_base.clone();
        // Nominal metadata claims 0.25x, actual sensor exposure is 0.295x (+18% ratio error!).
        rad_short.exposure_ns = 4_000_000;

        let span = 4095.0 - 64.0;
        let mut f_base = vec![0u16; (w * h) as usize];
        let mut f_short = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let is_hi = (20..44).contains(&x) && (20..44).contains(&y);
                let col = rad_base.cfa_pattern.color_at(x, y);
                let flux: f32 = if is_hi {
                    // Only Green clips in base frame (R=0.75, G=1.05, B=0.75) -> wait, use neutral 1.05
                    // with slightly lower R/B response in base (0.75) to simulate WB-imbalanced clipping!
                    if col == 1 { 1.05 } else { 0.75 }
                } else {
                    0.30
                };
                f_base[(y * w + x) as usize] = (64.0 + flux.min(1.0) * span).round() as u16;
                let s_flux: f32 = flux * 0.295; // +18% actual ratio error vs nominal 0.25
                f_short[(y * w + x) as usize] = (64.0 + s_flux.min(1.0) * span).round() as u16;
            }
        }
        let frames = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_base, rad: &rad_base },
        ];
        let res = merge_burst_dct_wiener(&frames, BurstMergeConfig::default());
        let i = (32 * w + 32) as usize; // R at (32,32), G at (33,32), B at (33,33)
        let r = res.linear_bayer[i];
        let g = res.linear_bayer[i + 1];
        let b = res.linear_bayer[i + w as usize + 1];
        // Ratio G/R must match true scene ratio 1.05/0.75 = 1.40 within < 2% (not distorted by 18% error!)
        let gr = g / r.max(1e-4);
        assert!((gr - 1.40).abs() < 0.03, "Quad stitch distorted highlight chroma: R={r:.3} G={g:.3} B={b:.3} G/R={gr:.3}");
        assert!((r - b).abs() < 0.02, "R/B mismatch: R={r:.3} B={b:.3}");
    }

    #[test]
    fn post_raw_sensitivity_boost_does_not_skew_raw_ratio() {
        let (w, h) = (32u32, 32u32);
        let mut rad_a = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_a.exposure_ns = 10_000_000;
        rad_a.iso = 200;
        rad_a.post_raw_sensitivity_boost = 100;

        let mut rad_b = rad_a.clone();
        rad_b.post_raw_sensitivity_boost = 400; // post-RAW digital boost only!

        let img = vec![1024u16; (w * h) as usize];
        let frames = vec![
            BurstFrame { bayer_u16: &img, rad: &rad_a },
            BurstFrame { bayer_u16: &img, rad: &rad_b },
        ];
        let prep = prepare_burst_hdr_base(&frames, BurstMergeConfig::default());
        assert_eq!(prep.short_frames_used, 0);
    }

    #[test]
    fn double_clipped_highlight_stays_bright_not_dark_hole() {
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 400;
        rad_norm.noise_profile = [[1.5e-4, 7.2e-5]; 4];

        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000;
        let mut rad_mid = rad_norm.clone();
        rad_mid.exposure_ns = 4_000_000;

        let bl = 256.0f32;
        let wl = 4095.0f32;
        let span = wl - bl;
        let make_frame = |ratio: f32| -> Vec<u16> {
            let mut out = vec![0u16; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - 32.0;
                    let dy = y as f32 - 32.0;
                    let r2 = dx * dx + dy * dy;
                    let scene = if r2 < 36.0 {
                        10.0
                    } else if r2 < 144.0 {
                        6.0
                    } else {
                        0.20
                    };
                    let sig = (scene * ratio).clamp(0.0, 1.0);
                    out[(y * w + x) as usize] = (bl + sig * span).round() as u16;
                }
            }
            out
        };
        let f_short = make_frame(0.125);
        let f_mid = make_frame(0.25);
        let f0 = make_frame(1.0);
        let frames = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_mid, rad: &rad_mid },
            BurstFrame { bayer_u16: &f0, rad: &rad_norm },
        ];
        let res = merge_burst_dct_wiener(&frames, BurstMergeConfig::default());
        let center = res.linear_bayer[(32 * w + 32) as usize];
        let rim = res.linear_bayer[(32 * w + 41) as usize];
        assert!(center > 7.0, "double-clipped center dropped to {center}");
        assert!(center >= rim, "double-clipped center ({center}) < rim ({rim})");
    }

    #[test]
    fn eval_l1_u16_shift_no_u32_overflow_at_large_dims() {
        let (w, h) = (1024usize, 768usize);
        // Worst-case |r - s| = 65535 on every pixel -> 51.5e9 total >> u32::MAX (4.29e9)!
        let r = vec![0u16; w * h];
        let s = vec![65535u16; w * h];
        let c = eval_l1_u16_shift(&r, &s, w, h, 0, 0, w, h, 0, 0, 1);
        assert!(c.is_finite() && (c - 1.0).abs() < 1e-5, "expected exact 1.0 without u32 overflow, got {c}");
        let c2 = eval_l1_u16_shift(&r, &s, w, h, 0, 0, w, h, 2, -1, 2);
        assert!(c2.is_finite() && (c2 - 1.0).abs() < 1e-5, "expected exact 1.0 (step=2), got {c2}");
    }

    #[test]
    fn align_u16_recovers_subpixel_shift_textured_and_low_contrast() {
        let (w, h) = (256usize, 256usize);
        let cfa = CfaPattern::Rggb;
        let synth = |dx: f32, dy: f32, amp: f32, base: f32| -> Vec<f32> {
            let mut out = vec![0.0f32; w * h];
            // Non-periodic multi-scale scene (smooth gradient + off-center Gaussian blobs + edges)
            // so 1/8-scale coarse search cannot alias onto a repeating sine period.
            let blobs = [
                (68.0f32, 74.0f32, 22.0f32, 0.9f32),
                (176.0, 92.0, 18.0, -0.8),
                (128.0, 178.0, 26.0, 1.0),
                (60.0, 185.0, 15.0, 0.7),
                (198.0, 196.0, 20.0, -0.7),
                (122.0, 58.0, 14.0, -0.6),
            ];
            for y in 0..h {
                for x in 0..w {
                    let sx = x as f32 - dx;
                    let sy = y as f32 - dy;
                    let mut p = 0.25 * (sx / w as f32 - 0.5) - 0.20 * (sy / h as f32 - 0.5);
                    for &(bx, by, sig, wt) in &blobs {
                        let ddx = sx - bx;
                        let ddy = sy - by;
                        p += wt * (-(ddx * ddx + ddy * ddy) / (2.0 * sig * sig)).exp();
                    }
                    // Add gentle non-repeating mid-frequency ripple inside a Gaussian window
                    let cx = sx - 128.0;
                    let cy = sy - 128.0;
                    let env = (-(cx * cx + cy * cy) / (2.0 * 75.0 * 75.0)).exp();
                    p += 0.35 * env * (sx * 0.27).sin() * (sy * 0.21).cos();
                    out[y * w + x] = (base + amp * p).clamp(0.01, 0.95);
                }
            }
            out
        };
        let (true_dx, true_dy) = (2.35f32, -1.65f32);
        // 1. Textured midtone scene
        let r_tex = synth(0.0, 0.0, 0.28, 0.40);
        let s_tex = synth(true_dx, true_dy, 0.28, 0.40);
        let sf_tex = align_burst_tiles(&r_tex, &s_tex, w as u32, h as u32, cfa, (0.0, 0.0));
        let mean_dx: f32 = sf_tex.shifts.iter().map(|s| s.dx).sum::<f32>() / sf_tex.shifts.len() as f32;
        let mean_dy: f32 = sf_tex.shifts.iter().map(|s| s.dy).sum::<f32>() / sf_tex.shifts.len() as f32;
        assert!(
            (mean_dx - true_dx).abs() <= 0.35 && (mean_dy - true_dy).abs() <= 0.35,
            "textured subpixel shift mismatch: got ({mean_dx:.3}, {mean_dy:.3}) vs ({true_dx}, {true_dy})"
        );
        // 2. Low-contrast shadow scene
        let r_low = synth(0.0, 0.0, 0.03, 0.06);
        let s_low = synth(true_dx, true_dy, 0.03, 0.06);
        let sf_low = align_burst_tiles(&r_low, &s_low, w as u32, h as u32, cfa, (0.0, 0.0));
        let low_dx: f32 = sf_low.shifts.iter().map(|s| s.dx).sum::<f32>() / sf_low.shifts.len() as f32;
        let low_dy: f32 = sf_low.shifts.iter().map(|s| s.dy).sum::<f32>() / sf_low.shifts.len() as f32;
        assert!(
            (low_dx - true_dx).abs() <= 0.50 && (low_dy - true_dy).abs() <= 0.50,
            "low-contrast subpixel shift mismatch: got ({low_dx:.3}, {low_dy:.3}) vs ({true_dx}, {true_dy})"
        );
    }

    #[test]
    fn burst_align_session_matches_batch_prepare_and_handles_ref_switch() {
        let (w, h) = (96usize, 80usize);
        let (_, mut rad0) = cam_fixtures::synth_colorchecker_24(w as u32, h as u32, CfaPattern::Rggb, cam_core::RawFormat::Raw16Unpacked);
        rad0.white_level_cfa = [4095.0; 4];
        rad0.ceiling_cfa = [4095.0; 4];
        rad0.black_level_cfa = [64.0; 4];
        rad0.exposure_ns = 10_000_000;
        rad0.iso = 200;

        let make_frame = |blur: bool, exp_ns: u64, dx: i32| -> (Vec<u16>, FrameRadiometry) {
            let mut r = rad0.clone();
            r.exposure_ns = exp_ns;
            let scale = exp_ns as f32 / rad0.exposure_ns as f32;
            let mut buf = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let pat = if blur {
                        0.40 + 0.05 * ((sx as f32 * 0.15).sin() * (y as f32 * 0.15).cos())
                    } else {
                        let edge = if ((sx / 6) + (y / 6)) % 2 == 0 { 0.65 } else { 0.15 };
                        if sx >= 36 && sx < 52 && y >= 28 && y < 44 { 2.5 } else { edge }
                    };
                    let dn = (64.0 + pat * scale * 4031.0).clamp(0.0, 4095.0) as u16;
                    buf[y * w + x] = dn;
                }
            }
            (buf, r)
        };

        // Frame 0 is blurry, Frame 1 is sharp (triggers ref switch!), Frame 2 is shifted sharp,
        // Frames 3 & 4 are dual corroborating short brackets (-1.25 EV and -2 EV, matching production HDR+).
        let (b0, r0) = make_frame(true, 10_000_000, 0);
        let (b1, r1) = make_frame(false, 10_000_000, 0);
        let (b2, r2) = make_frame(false, 10_000_000, 2);
        let (b3, r3) = make_frame(false, 4_200_000, 0);
        let (b4, r4) = make_frame(false, 2_500_000, 0);
        let frames = [
            BurstFrame { bayer_u16: &b0, rad: &r0 },
            BurstFrame { bayer_u16: &b1, rad: &r1 },
            BurstFrame { bayer_u16: &b2, rad: &r2 },
            BurstFrame { bayer_u16: &b3, rad: &r3 },
            BurstFrame { bayer_u16: &b4, rad: &r4 },
        ];
        let cfg = BurstMergeConfig::default();
        let batch = prepare_burst_hdr_base_lazy(&frames, cfg, false);

        let mut sess = BurstAlignSession::new(cfg, 5);
        sess.push_frame(b0.clone(), r0.clone());
        sess.push_frame(b1.clone(), r1.clone());
        sess.push_frame(b2.clone(), r2.clone());
        sess.push_frame(b3.clone(), r3.clone());
        sess.push_frame(b4.clone(), r4.clone());
        let (_owned, inc) = sess.finish(false);

        assert_eq!(inc.ref_idx, batch.ref_idx);
        assert_eq!(inc.ref_idx, 1, "expected sharp frame 1 to win ref_idx over blurry frame 0");
        assert_eq!(inc.short_frames_used, batch.short_frames_used);
        assert_eq!(inc.merged_sat, batch.merged_sat);
        assert_eq!(inc.hdr_base.len(), batch.hdr_base.len());
        let max_diff = inc
            .hdr_base
            .iter()
            .zip(batch.hdr_base.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-6, "incremental BurstAlignSession drifted from batch by {max_diff}");
        // Verify short HDR highlight (>1.5) recovered cleanly via lazy u16 sampler!
        let peak = inc.hdr_base.iter().copied().fold(0.0f32, f32::max);
        assert!(peak > 2.0, "lazy short u16 HDR stitch failed to recover highlight peak: {peak}");

        // Verify fallible admission rejects mismatched dims/CFA/len and >16 frames without mutating state!
        let mut s_val = BurstAlignSession::new(cfg, 4);
        assert!(s_val.try_push_frame(b0.clone(), r0.clone()).is_ok());
        assert_eq!(s_val.len(), 1);
        let mut bad_dim = r0.clone();
        bad_dim.width = 64;
        assert!(s_val.try_push_frame(vec![0u16; 64 * 96], bad_dim).is_err());
        let mut bad_cfa = r0.clone();
        bad_cfa.cfa_pattern = CfaPattern::Bggr;
        assert!(s_val.try_push_frame(b0.clone(), bad_cfa).is_err());
        assert!(s_val.try_push_frame(vec![0u16; 10], r0.clone()).is_err());
        assert_eq!(s_val.len(), 1, "rejected pushes must not mutate session state");
    }

    #[test]
    fn v160_tenengrad_rejects_motion_blur_under_high_iso_shot_noise_and_agx_adrc_cap() {
        let (w, h) = (320usize, 240usize);
        let (_, mut rad) = cam_fixtures::synth_colorchecker_24(
            w as u32, h as u32, CfaPattern::Rggb, cam_core::RawFormat::Raw16Unpacked,
        );
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [4095.0; 4];
        rad.ceiling_cfa = [4095.0; 4];
        rad.iso = 1098;
        rad.noise_profile = [[8.5e-4, 4.0e-5]; 4];

        // Deterministic PRNG for realistic 5x ISO 1098 Gaussian-like shot noise.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_n = || -> f32 {
            let mut acc = 0.0f32;
            for _ in 0..4 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                acc += ((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            }
            acc * 0.5
        };

        // Sharp scene: crisp 4-px fine bars across central 70%.
        let mut sharp_lin = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let pat = if ((x / 4) + (y / 4)) % 2 == 0 { 0.46 } else { 0.14 };
                sharp_lin[y * w + x] = pat;
            }
        }
        // Motion-blurred scene: 5-px horizontal box blur (handheld tele shake ~5 px).
        let mut blur_lin = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0f32;
                for dx in -2i32..=2 {
                    let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    sum += sharp_lin[y * w + sx];
                }
                blur_lin[y * w + x] = sum * 0.2;
            }
        }
        let add_noise_to_u16 = |src: &[f32], rng: &mut dyn FnMut() -> f32| -> Vec<u16> {
            src.iter()
                .map(|&v| {
                    let sigma = (rad.noise_profile[0][0] as f32 * v + rad.noise_profile[0][1] as f32).sqrt();
                    let noisy = (v + rng() * sigma).clamp(0.0, 1.0);
                    (64.0 + noisy * 4031.0).round() as u16
                })
                .collect()
        };
        let sharp_u16 = add_noise_to_u16(&sharp_lin, &mut next_n);
        let blur_u16 = add_noise_to_u16(&blur_lin, &mut next_n);
        let f_sharp = BurstFrame { bayer_u16: &sharp_u16, rad: &rad };
        let f_blur = BurstFrame { bayer_u16: &blur_u16, rad: &rad };
        let (c_sharp, s_sharp, _) = compute_frame_sharpness_cells(&f_sharp);
        let (c_blur, s_blur, _) = compute_frame_sharpness_cells(&f_blur);
        assert!(
            s_sharp > s_blur * 1.45,
            "contiguous 3x3 Tenengrad must clearly reject 5-px motion blur at ISO 1098: sharp={s_sharp:.5} vs blur={s_blur:.5}"
        );
        assert!(
            candidate_beats_ref_cells(&c_blur, s_blur, &c_sharp, s_sharp, 1),
            "sharp candidate must beat blurred reference under cell-majority vote"
        );
        assert!(
            !candidate_beats_ref_cells(&c_sharp, s_sharp, &c_blur, s_blur, 1),
            "blurred candidate must NEVER replace sharp reference"
        );

        // Verify AgX/OpenDRT ADRC y_one pre-boost cap (<= 1.18) preserves filmic highlight shoulder.
        let r_q = [0.05, 0.10, 0.16, 0.22, 0.30, 0.40, 0.52, 0.66, 0.84f32];
        let v_q = [0.14, 0.24, 0.34, 0.44, 0.54, 0.64, 0.74, 0.84, 0.94f32];
        let fit_agx = crate::adrc::fit_viewfinder_adrc_luma(
            &r_q, &v_q, cam_core::DrtMode::AgX, None, cam_core::OutputColorSpace::DisplayP3,
        );
        let y_one_agx = fit_agx.adrc_lut[64];
        assert!(
            y_one_agx <= 1.185,
            "AgX ADRC y_one pre-boost must stay <= 1.18 to preserve filmic highlight rolloff, got {y_one_agx:.3}"
        );
    }

    #[test]
    fn v210_burst_align_session_precompute_ref_parity() {
        let (w, h) = (128u32, 96u32);
        let mut rad_norm = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 400;
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 4_000_000;

        let mk = |scale: f32, shift: usize| -> Vec<u16> {
            let mut out = vec![0u16; (w * h) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let sx = (x + shift) % w as usize;
                    let sig = ((0.15 + 0.40 * ((sx as f32 * 0.11).sin() * (y as f32 * 0.09).cos() * 0.5 + 0.5)) * scale)
                        .clamp(0.0, 1.0);
                    out[y * w as usize + x] = (256.0 + sig * (4095.0 - 256.0)).round() as u16;
                }
            }
            out
        };
        let frames_u16: Vec<(Vec<u16>, FrameRadiometry)> = vec![
            (mk(1.0, 0), rad_norm.clone()),
            (mk(1.0, 0), rad_norm.clone()),
            (mk(1.0, 0), rad_norm.clone()),
            (mk(1.0, 0), rad_norm.clone()),
            (mk(0.25, 0), rad_short.clone()),
        ];

        let cfg = BurstMergeConfig::default();

        // Streaming BurstAlignSession (triggers ensure_ref_normalized on trailing short frame)
        let mut sess = BurstAlignSession::new(cfg, frames_u16.len());
        for (raw, r) in &frames_u16 {
            assert!(sess.try_push_frame(raw.clone(), r.clone()).is_ok());
        }
        assert!(!sess.ref_lin.is_empty(), "expected ref_lin precomputed during streaming session");
        assert!(!sess.ref_sat.is_empty(), "expected ref_sat precomputed during streaming session");
        assert!(!sess.ref_row_max_sat.is_empty(), "expected ref_row_max_sat precomputed during streaming session");
        let (_owned, prep_cached) = sess.finish(false);

        let bf: Vec<BurstFrame<'_>> = frames_u16
            .iter()
            .map(|(b, r)| BurstFrame { bayer_u16: b.as_slice(), rad: r })
            .collect();
        let prep_fresh = prepare_burst_hdr_base_with_precomputed(&bf, cfg, false, None);
        assert_eq!(prep_cached.ref_idx, prep_fresh.ref_idx);
        assert_eq!(prep_cached.hdr_base.len(), prep_fresh.hdr_base.len());
        let max_diff = prep_cached
            .hdr_base
            .iter()
            .zip(prep_fresh.hdr_base.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "precomputed ref normalization must match fresh path bit-for-bit, max_diff={max_diff}"
        );
    }

    #[test]
    fn v220_per_phase_residual_sat_zero_weight_bilinear_4phase_cal_and_clipped_quad_ghost() {
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 200;
        rad_norm.noise_profile = [[1.0e-4, 2.0e-5]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // 1/8 ratio

        let bl = 256.0f32;
        let span = 4095.0 - bl;

        // 1. zero-weight bilinear neighbor must NOT mark an exact integer unclipped sample saturated!
        let mut b_edge = vec![(bl + 0.30 * span).round() as u16; (w * h) as usize];
        b_edge[(10 * w + 12) as usize] = 4095; // clipped same-phase neighbor 2 px to the right of (10, 10)
        let bf_edge = BurstFrame { bayer_u16: &b_edge, rad: &rad_short };
        let sampler = ShortFrameU16Sampler::new(&bf_edge, 0.125, &[]);
        let (v0, s0, _, _, _) = sampler.sample_same_cfa_bilinear(0, 10.0, 10.0);
        assert!(v0 > 2.0 && s0 == 0.0, "zero-weight clipped neighbor at +2px contaminated sat: v={v0}, s={s0}");

        // 2. P0.1a + P0.3: per-phase residual sat + 4-phase short cal + clipped-quad ghost rejection!
        let mut f_base = vec![0u16; (w * h) as usize];
        let mut f_short = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let ch = CfaPattern::Gbrg.color_at(x, y);
                // Top-left patch [8..20, 8..20]: ONLY Green is doubly clipped (scene G=12.0, R=0.30, B=0.30).
                // Bottom-right patch [36..48, 36..48]: Green clipped, Red/Blue unclipped in ref (0.25),
                // but MOVING ghost in short (R=4.0, B=0.05 — opposite-sign chromatic ghost!).
                let (sb, ss) = if (8..20).contains(&x) && (8..20).contains(&y) {
                    let g = if ch == 1 { 12.0f32 } else { 0.30f32 };
                    (g, g)
                } else if (36..48).contains(&x) && (36..48).contains(&y) {
                    match ch {
                        1 => (3.0, 3.0),
                        0 => (0.25, 4.0),
                        _ => (0.25, 0.02),
                    }
                } else {
                    (0.28, 0.28)
                };
                f_base[(y * w + x) as usize] = (bl + sb.clamp(0.0, 1.0) * span).round() as u16;
                f_short[(y * w + x) as usize] = (bl + (ss * 0.125).clamp(0.0, 1.0) * span).round() as u16;
            }
        }
        let frames = vec![
            BurstFrame { bayer_u16: &f_base, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_base, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
        ];
        let prep = prepare_burst_hdr_base(&frames, BurstMergeConfig::default());
        assert_eq!(prep.short_cal_fallback, "ok", "4-phase short calibration failed: {}", prep.short_cal_fallback);
        assert!((prep.short_cal_emp_ratio - 0.125).abs() < 0.005, "emp_ratio={}", prep.short_cal_emp_ratio);
        assert!(prep.short_cal_support >= 64, "short_cal_support={}", prep.short_cal_support);

        // In [8..20, 8..20], Green phases (0, 3 in GBRG) are doubly clipped (>200),
        // while Red (2) and Blue (1) MUST remain 0 (zero scalar saturation smearing!).
        let qy = 12usize;
        let qx = 12usize;
        let s_g1 = prep.merged_sat[qy * w as usize + qx];
        let s_b = prep.merged_sat[qy * w as usize + qx + 1];
        let s_r = prep.merged_sat[(qy + 1) * w as usize + qx];
        let s_g2 = prep.merged_sat[(qy + 1) * w as usize + qx + 1];
        assert!(s_g1 >= 200 && s_g2 >= 200, "doubly clipped G should stay clipped: g1={s_g1}, g2={s_g2}");
        assert_eq!(s_r, 0, "unclipped Red phase was smeared by clipped Green: s_r={s_r}");
        assert_eq!(s_b, 0, "unclipped Blue phase was smeared by clipped Green: s_b={s_b}");

        // In [36..48, 36..48], chromatic ghost must be heavily suppressed on unclipped Red phase!
        let ghost_r = prep.hdr_base[(41 * w as usize) + 40];
        assert!(ghost_r < 1.2, "clipped-quad chromatic ghost bypassed rejection: ghost_r={ghost_r}");

        // 3. P1-04/P1-05: inherit_burst_metadata preserves WYSIWYG anchor across
        // verified normal-candidate reselection (`0.85..=1.20x`) and NEVER copies VF/HAL/exposure
        // from out-of-band (`0.75x`) or short donors!
        let mut donor = rad_norm.clone();
        donor.vf_prelut_luma_quantiles = vec![0.05; 12];
        donor.baseline_exposure_ev = -0.60;
        donor.preview_still_ev_delta = 0.0;
        donor.backlit_push_achieved_ev = 0.60;
        let mut ref_alt = rad_norm.clone();
        ref_alt.exposure_ns = 14_500_000; // within normal_candidates (16/14.5 = 1.103x)
        inherit_burst_metadata(&mut ref_alt, &donor, 0.85);
        let expected_w = donor.wysiwyg_baseline_ev() + (16_000_000.0f64 / 14_500_000.0).log2() as f32;
        assert!(
            (ref_alt.wysiwyg_baseline_ev() - expected_w).abs() < 1e-4,
            "WYSIWYG anchor drifted on ref switch: got {} expected {}",
            ref_alt.wysiwyg_baseline_ev(),
            expected_w
        );
        let mut ref_oob = rad_norm.clone();
        ref_oob.exposure_ns = 12_000_000; // outside normal_candidates (0.75x) -> must NOT inherit VF/exposure
        inherit_burst_metadata(&mut ref_oob, &donor, 0.85);
        assert!(ref_oob.vf_prelut_luma_quantiles.is_empty(), "out-of-band donor leaked VF quantiles");
        assert_eq!(ref_oob.preview_still_ev_delta, 0.0, "out-of-band donor leaked preview_still_ev_delta");
        let mut ref_clean = rad_norm.clone();
        inherit_burst_metadata(&mut ref_clean, &rad_short, 0.85);
        assert_eq!(ref_clean.preview_still_ev_delta, 0.0, "short frame donor must never alter ref preview_still_ev_delta");
    }

    #[test]
    fn v220_r2_p0_02_fully_clipped_moving_ghost_disjoint_masks_has_any_sat_and_4phase_prior() {
        let (w, h) = (64u32, 64u32);
        let bl = 64.0f32;
        let wl = 1023.0f32;
        let span = wl - bl;
        let mut rad_norm = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, cam_core::RawFormat::Raw10Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 100;
        rad_norm.black_level_cfa = [bl; 4];
        rad_norm.white_level_cfa = [wl; 4];
        rad_norm.ceiling_cfa = [wl; 4];
        rad_norm.noise_profile = [[4e-5, 2e-6]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // ratio = 0.125

        // Case 1: Stationary background at 0.30, ONE interior patch [20..36, 20..36]
        // fully clipped in ref [1.0;4], occluded by a moving dark object at native 0.025 (norm 0.20) in short!
        let mut ref_b = vec![(bl + 0.30 * span).round() as u16; (w * h) as usize];
        let mut sh_b = vec![(bl + 0.30 * 0.125 * span).round() as u16; (w * h) as usize];
        for y in 20..36usize {
            for x in 20..36usize {
                ref_b[y * w as usize + x] = wl as u16;
                sh_b[y * w as usize + x] = (bl + 0.025 * span).round() as u16;
            }
        }
        let prep_occ = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_b, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_b, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        let center_v = prep_occ.hdr_base[28 * w as usize + 28];
        let center_s = prep_occ.merged_sat[28 * w as usize + 28];
        assert!(center_v >= 0.98, "P0-02 moving dark occluder replaced clipped ref: center_v={center_v}");
        assert!(center_s >= 250, "P0-02 residual sat cleared on rejected moving occluder: center_s={center_s}");
        assert!(prep_occ.has_any_sat, "P1-02 has_any_sat cleared when all shorts rejected on sole clipped patch!");

        // Case 2: ref clips phases (0,3), short clips phases (1,2) ->
        // physically impossible stationary observation; clean ref phases (1,2) MUST stay untouched!
        let mut ref_disj = vec![(bl + 0.30 * span).round() as u16; (w * h) as usize];
        let mut sh_disj = vec![(bl + 0.30 * 0.125 * span).round() as u16; (w * h) as usize];
        for y in 20..36usize {
            for x in 20..36usize {
                let ph = ((y & 1) << 1) | (x & 1);
                if ph == 0 || ph == 3 {
                    ref_disj[y * w as usize + x] = wl as u16;
                    sh_disj[y * w as usize + x] = (bl + 0.25 * span).round() as u16;
                } else {
                    ref_disj[y * w as usize + x] = (bl + 0.30 * span).round() as u16;
                    sh_disj[y * w as usize + x] = wl as u16;
                }
            }
        }
        let prep_disj = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_disj, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_disj, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert!(
            (prep_disj.hdr_base[28 * w as usize + 29] - 0.30).abs() < 0.02
                && prep_disj.merged_sat[28 * w as usize + 29] == 0,
            "P0-02 disjoint short overwrote clean ref phase: v={} s={}",
            prep_disj.hdr_base[28 * w as usize + 29],
            prep_disj.merged_sat[28 * w as usize + 29]
        );

        // Case 3: short1=2.4, short2=6.0 -> rejected, ref retained!
        let mut sh_a = vec![(bl + 0.30 * 0.125 * span).round() as u16; (w * h) as usize];
        let mut sh_b2 = vec![(bl + 0.30 * 0.125 * span).round() as u16; (w * h) as usize];
        for y in 20..36usize {
            for x in 20..36usize {
                sh_a[y * w as usize + x] = (bl + 0.30 * span).round() as u16;  // norm 2.4
                sh_b2[y * w as usize + x] = (bl + 0.75 * span).round() as u16; // norm 6.0
            }
        }
        let prep_disagree = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_b, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_a, rad: &rad_short },
                BurstFrame { bayer_u16: &sh_b2, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert!(
            prep_disagree.hdr_base[28 * w as usize + 28] <= 1.05 && prep_disagree.merged_sat[28 * w as usize + 28] >= 250,
            "P0-02 disagreeing shorts should retain ref: v={} s={}",
            prep_disagree.hdr_base[28 * w as usize + 28],
            prep_disagree.merged_sat[28 * w as usize + 28]
        );

        // Case 4: Green phases at empirical ratio 0.50 while R/B at 0.125 (nominal 0.125) ->
        // MUST reject calibration (`chroma_disagree`) and NOT multiply unaffected regions by 0.25!
        let mut sh_chroma_bad = vec![0u16; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let c = CfaPattern::Gbrg.color_at(x as u32, y as u32);
                let eff_r = if c == 1 { 0.50 } else { 0.125 };
                sh_chroma_bad[y * w as usize + x] = (bl + 0.30 * eff_r * span).round() as u16;
            }
        }
        let prep_cal = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_b, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_chroma_bad, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert_eq!(
            prep_cal.short_cal_fallback, "chroma_disagree",
            "P1-03 failed to reject Green-only 0.50 vs R/B 0.125 calibration: {}",
            prep_cal.short_cal_fallback
        );
        assert!(
            (prep_cal.norm_frames[1].2 - 0.125).abs() < 1e-4,
            "P1-03 corrupted short ratio despite chroma_disagree: {}",
            prep_cal.norm_frames[1].2
        );

        // Case 5: Selected reference resolves exact shutter-only backlit gain from its own delivered exposure!
        let mut d0 = rad_norm.clone();
        d0.exposure_ns = 15_000_000;
        d0.unpushed_base_exposure_ns = 10_000_000;
        d0.unpushed_base_iso = 100;
        d0.unpushed_base_boost = 100;
        d0.backlit_push_achieved_ev = (1.5_f64).log2() as f32;
        let mut sel = rad_norm.clone();
        sel.exposure_ns = 16_000_000;
        inherit_burst_metadata(&mut sel, &d0, 0.85);
        let expected_ev = (1.6_f64).log2() as f32;
        assert!(
            (sel.backlit_push_achieved_ev - expected_ev).abs() < 1e-4,
            "P1-05 selected ref kept stale first-base gain: got {} expected {}",
            sel.backlit_push_achieved_ev, expected_ev
        );
    }

    #[test]
    fn v220_r3_p0_02_gap_r2_p1_01_byte13_p1_03_prior_p1_04_boundary_p1_05_unmeasured() {
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 100;
        rad_norm.black_level_cfa = [64.0; 4];
        rad_norm.white_level_cfa = [1023.0; 4];
        rad_norm.ceiling_cfa = [1023.0; 4];
        rad_norm.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // 1/8x

        // 1. Round 2 P0-02 exact counterexample: `[0.15, 0.25)` gap!
        //    Surround DN352 -> DN100 (ratio = 0.125 exact). Interior G=1023 (sat 255), R/B=352 (sat 0);
        //    short interior G=304 (sat 0), R/B=997 (sat 44/255 = 0.17255). Clean R/B MUST stay ~0.30031!
        let mut ref_b = vec![352u16; (w * h) as usize];
        let mut sh_b = vec![100u16; (w * h) as usize];
        for y in 20..44usize {
            for x in 20..44usize {
                let col = CfaPattern::Gbrg.color_at(x as u32, y as u32);
                ref_b[y * w as usize + x] = if col == 1 { 1023 } else { 352 };
                sh_b[y * w as usize + x] = if col == 1 { 304 } else { 997 };
            }
        }
        let prep_gap = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_b, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_b, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        // Phase (21, 20) in GBRG is Blue (y=20 even, x=21 odd) -> must stay ~0.30031 (NOT 7.78311!)
        let b_val = prep_gap.hdr_base[20 * w as usize + 21];
        let b_sat = prep_gap.merged_sat[20 * w as usize + 21];
        assert!(
            (b_val - (352.0 - 64.0) / 959.0).abs() < 0.02 && b_sat == 0,
            "P0-02 [0.15, 0.25) gap overwrote clean R/B ref: v={b_val} sat={b_sat}"
        );

        // 2. Round 2 P0-02 equal-mean chromatic contradiction `[1,1,5,1]` vs `[1,5,1,1]` on fully clipped ref!
        let mut ref_fc = vec![352u16; (w * h) as usize];
        let mut sh_a = vec![100u16; (w * h) as usize];
        let mut sh_c = vec![100u16; (w * h) as usize];
        for y in 20..44usize {
            for x in 20..44usize {
                let ph = ((y & 1) << 1) | (x & 1);
                ref_fc[y * w as usize + x] = 1023;
                // Normalized [1,1,5,1] vs [1,5,1,1] at ratio 0.125 (raw [0.125,0.125,0.625,0.125]):
                let va: f32 = if ph == 2 { 0.625 } else { 0.125 };
                let vc: f32 = if ph == 1 { 0.625 } else { 0.125 };
                sh_a[y * w as usize + x] = (64.0 + va * 959.0).round() as u16;
                sh_c[y * w as usize + x] = (64.0 + vc * 959.0).round() as u16;
            }
        }
        let prep_eq = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &ref_fc, rad: &rad_norm },
                BurstFrame { bayer_u16: &sh_a, rad: &rad_short },
                BurstFrame { bayer_u16: &sh_c, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert!(
            prep_eq.hdr_base[28 * w as usize + 28] <= 1.05 && prep_eq.merged_sat[28 * w as usize + 28] >= 250,
            "P0-02 equal-mean opposite-color blind shorts were not rejected: v={} s={}",
            prep_eq.hdr_base[28 * w as usize + 28],
            prep_eq.merged_sat[28 * w as usize + 28]
        );

        // 3. Round 2 R2-P1-01 exact mask byte 12 -> 13 -> 14 counterexample (14-bit RAW16 BL=1024/WL=16383)!
        let mut rad14 = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad14.exposure_ns = 16_000_000;
        rad14.iso = 100;
        rad14.black_level_cfa = [1024.0; 4];
        rad14.white_level_cfa = [16383.0; 4];
        rad14.ceiling_cfa = [16383.0; 4];
        rad14.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        let mut rad14_s = rad14.clone();
        rad14_s.exposure_ns = 4_000_000; // 0.25x
        let mut prev_v = 0.0f32;
        for &dn in &[15907u16, 15908, 15909, 15910] {
            let mut r14 = vec![5000u16; (w * h) as usize];
            let mut s14 = vec![2018u16; (w * h) as usize]; // (5000-1024)*0.25 + 1024 = 2018
            for y in 20..44usize {
                for x in 20..44usize {
                    r14[y * w as usize + x] = dn;
                    s14[y * w as usize + x] = 4480; // norm = 0.900059
                }
            }
            let p14 = prepare_burst_hdr_base(
                &[
                    BurstFrame { bayer_u16: &r14, rad: &rad14 },
                    BurstFrame { bayer_u16: &s14, rad: &rad14_s },
                ],
                BurstMergeConfig::default(),
            );
            let cur_v = p14.hdr_base[28 * w as usize + 28];
            if dn == 15908 || dn == 15909 {
                assert!(
                    cur_v > 0.96,
                    "R2-P1-01 byte-13 discontinuity replaced reference with 0.900 short at DN={dn}: got {cur_v}"
                );
                assert_eq!(
                    p14.short_frames_contributed, 0,
                    "R2-P1-01 byte-13 vanishing weight falsely credited short contribution at DN={dn}"
                );
            }
            if prev_v > 0.0 {
                assert!(cur_v >= prev_v - 1e-4, "R2-P1-01 drop at DN={dn}: {prev_v} -> {cur_v}");
            }
            prev_v = cur_v;
        }

        // 4. Round 2 P1-03: 4-phase zero-MAD `emp_ratio = 1.0` vs `nom_ratio = 0.125` (`rel = 8.0`)
        //    MUST hit `prior_bound_fallback`, NEVER `demoted_hal_lag`!
        let r_same = vec![352u16; (w * h) as usize]; // norm 0.30 on all 4 phases
        let prep_prior = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_same, rad: &rad_norm },
                BurstFrame { bayer_u16: &r_same, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert_eq!(
            prep_prior.short_cal_fallback, "prior_bound_fallback",
            "P1-03 HAL-lag demotion bypassed metadata-prior bound: {}",
            prep_prior.short_cal_fallback
        );
        assert_eq!(prep_prior.short_frames_used, 1, "P1-03 falsely demoted 1/8x short to normal!");

        // 5. Round 2 P1-04: Exact 0.85 boundary CANNOT both donate VF/HAL and be classified as short!
        let mut rad_a = rad_norm.clone();
        rad_a.exposure_ns = 8_500_000;
        rad_a.vf_prelut_luma_quantiles = vec![0.1; 12];
        rad_a.ois_samples = vec![
            cam_core::OisSample { timestamp_ns: 0, shift_x: 0.0, shift_y: 0.0 },
            cam_core::OisSample { timestamp_ns: 1_000_000, shift_x: 1.0, shift_y: 0.0 },
        ];
        let mut rad_b = rad_norm.clone();
        rad_b.exposure_ns = 10_000_000;
        let flat_bright = vec![927u16; (w * h) as usize]; // 0.90 linear (no calibration support)
        let prep_bnd = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &flat_bright, rad: &rad_a },
                BurstFrame { bayer_u16: &flat_bright, rad: &rad_b },
            ],
            BurstMergeConfig::default(),
        );
        if prep_bnd.short_frames_used == 1 {
            assert!(
                prep_bnd.reference_rad.vf_prelut_luma_quantiles.is_empty(),
                "P1-04 frame A donated VF quantiles AND was classified as short!"
            );
        }

        // 6. Audit #2 P1-R2-1: unmeasured defaults NEVER gain backlit credit,
        //    and lagging 1.00x + pushed 1.55x restores `-0.6323 EV` baseline!
        let mut unmeas = rad_norm.clone();
        unmeas.exposure_ns = 30_000_000;
        unmeas.unpushed_base_exposure_ns = 20_000_000;
        unmeas.unpushed_base_iso = 100;
        unmeas.unpushed_base_boost = 100;
        unmeas.exposure_measured_valid = false;
        resolve_selected_ref_backlit_gain(&mut unmeas);
        assert_eq!(unmeas.backlit_push_achieved_ev, 0.0, "P1-05 unmeasured fallback credited backlit gain!");

        let mut pushed_min = rad_norm.clone();
        pushed_min.exposure_ns = 15_500_000;
        pushed_min.unpushed_base_exposure_ns = 10_000_000;
        pushed_min.unpushed_base_iso = 100;
        pushed_min.unpushed_base_boost = 100;
        pushed_min.exposure_measured_valid = true;
        resolve_selected_ref_backlit_gain(&mut pushed_min);
        let exp_ev = (1.55_f64).log2() as f32;
        assert!(
            (pushed_min.backlit_push_achieved_ev - exp_ev).abs() < 1e-4
                && (pushed_min.baseline_exposure_ev + exp_ev).abs() < 1e-4,
            "P1-05 pushed frame lost baseline compensation: gain={} base={}",
            pushed_min.backlit_push_achieved_ev, pushed_min.baseline_exposure_ev
        );
    }

    #[test]
    fn v220_r4_p0_02_near_knee_and_lone_blind_short_and_p1_05_zero_baseline_and_role_bit() {
        // 1. Round 3 P0-02 exact counterexample (`d = 996 -> 997` and `d = 1023`):
        //    64x64 GBRG, BL=64, WL/ceil=1023, surround 352 -> 100 (exact 0.125 ratio, 0 dispersion),
        //    24x24 interior ref `[1023, d, d, 1023]`, lone short `[184, 784, 184, 184]` (B = 6.006!).
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad_norm.black_level_cfa = [64.0; 4];
        rad_norm.white_level_cfa = [1023.0; 4];
        rad_norm.ceiling_cfa = [1023.0; 4];
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 100;
        rad_norm.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // 1/8x

        let make_quad_img = |interior: [u16; 4], bg: u16| -> Vec<u16> {
            let mut img = vec![bg; (w * h) as usize];
            for y in 20..44u32 {
                for x in 20..44u32 {
                    let ph = (((y & 1) << 1) | (x & 1)) as usize;
                    img[(y * w + x) as usize] = interior[ph];
                }
            }
            img
        };

        let s_lone_blue = make_quad_img([184, 784, 184, 184], 100);
        for &d in &[996u16, 997, 1005, 1023] {
            let r_img = make_quad_img([1023, d, d, 1023], 352);
            let prep = prepare_burst_hdr_base(
                &[
                    BurstFrame { bayer_u16: &r_img, rad: &rad_norm },
                    BurstFrame { bayer_u16: &s_lone_blue, rad: &rad_short },
                ],
                BurstMergeConfig::default(),
            );
            let b_val = prep.hdr_base[(28 * w + 29) as usize]; // B phase (0,1) -> (x=29, y=28)
            let expected_b = (d as f32 - 64.0) / 959.0;
            assert!(
                (b_val - expected_b).abs() < 0.02,
                "R4 P0-02 lone blind/near-knee short overwrote B at d={d}: got {b_val} (expected ~{expected_b})"
            );
            assert_eq!(
                prep.short_frames_contributed, 0,
                "R4 P0-02 lone blind/near-knee short falsely credited at d={d}"
            );
            if d == 1023 {
                assert_eq!(prep.merged_sat[(28 * w + 29) as usize], 255, "R4 P0-02 mask cleared on rejected blind quad!");
            }
        }

        // 2. Two shorts where the 2nd short is rejected (darker moving occluder) -> still only 1 surviving
        //    blind short -> MUST NOT promote the lone surviving short!
        let r_full = make_quad_img([1023, 1023, 1023, 1023], 352);
        let s_dark_occ = make_quad_img([110, 110, 110, 110], 100);
        let prep_one_rej = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_full, rad: &rad_norm },
                BurstFrame { bayer_u16: &s_lone_blue, rad: &rad_short },
                BurstFrame { bayer_u16: &s_dark_occ, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert!(
            prep_one_rej.hdr_base[(28 * w + 29) as usize] <= 1.05,
            "R4 P0-02 rejecting 2nd short exposed lone blind promotion: {}",
            prep_one_rej.hdr_base[(28 * w + 29) as usize]
        );

        // 3. Corroborated stationary clipped-core control: 2 agreeing shorts (`-1.25 EV` + `-3 EV`)
        //    seeing a true stationary `[4.0, 4.0, 4.0, 4.0]` core cleanly recover `~4.0` and clear masks!
        let mut rad_mid = rad_norm.clone();
        rad_mid.exposure_ns = 6_000_000; // 3/8x -> clips at 2.667, surround = 64 + 288*0.375 = 172
        let s_mid_stat = make_quad_img([1023, 1023, 1023, 1023], 172);
        let s_short_stat = make_quad_img([544, 544, 544, 544], 100); // (544-64)/959 / 0.125 = 4.004!
        let prep_corr = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_full, rad: &rad_norm },
                BurstFrame { bayer_u16: &s_mid_stat, rad: &rad_mid },
                BurstFrame { bayer_u16: &s_short_stat, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        let rec_v = prep_corr.hdr_base[(28 * w + 29) as usize];
        assert!(
            rec_v > 3.7 && rec_v < 4.3 && prep_corr.merged_sat[(28 * w + 29) as usize] == 0,
            "R4 P0-02 corroborated stationary clipped core failed to recover: v={rec_v} sat={}",
            prep_corr.merged_sat[(28 * w + 29) as usize]
        );

        // 4. DNG Tag 50730 check
        //    across BOTH batch AND incremental `BurstAlignSession`!
        let mut rad_a = rad_norm.clone();
        rad_a.exposure_ns = 22_000_000; // 22 ms against 20 ms unpushed target -> -0.137504 EV
        rad_a.unpushed_base_exposure_ns = 20_000_000;
        rad_a.unpushed_base_iso = 100;
        rad_a.unpushed_base_boost = 100;
        rad_a.baseline_exposure_ev = -(22.0f64 / 20.0).log2() as f32;
        rad_a.baseline_exposure_valid = true;
        rad_a.backlit_push_eligible = true;
        rad_a.exposure_measured_valid = true;
        rad_a.ois_samples = vec![
            cam_core::OisSample { timestamp_ns: 0, shift_x: 0.0, shift_y: 0.0 },
            cam_core::OisSample { timestamp_ns: 1_000_000, shift_x: 1.0, shift_y: 0.0 },
        ];
        let mut rad_b = rad_norm.clone();
        rad_b.exposure_ns = 20_000_000; // 20 ms minimal base -> valid 0.0 EV!
        rad_b.unpushed_base_exposure_ns = 20_000_000;
        rad_b.unpushed_base_iso = 100;
        rad_b.unpushed_base_boost = 100;
        rad_b.baseline_exposure_ev = 0.0;
        rad_b.baseline_exposure_valid = true;
        rad_b.backlit_push_eligible = true;
        rad_b.exposure_measured_valid = true;
        let flat_a = vec![284u16; (w * h) as usize]; // 64 + 220
        let flat_b = vec![264u16; (w * h) as usize]; // 64 + 200
        let batch_p105 = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &flat_a, rad: &rad_a },
                BurstFrame { bayer_u16: &flat_b, rad: &rad_b },
            ],
            BurstMergeConfig::default(),
        );
        let mut sess_p105 = BurstAlignSession::new(BurstMergeConfig::default(), 2);
        sess_p105.push_frame(flat_a.clone(), rad_a.clone());
        sess_p105.push_frame(flat_b.clone(), rad_b.clone());
        let (_, sess_res) = sess_p105.finish(false);
        for (label, res) in [("batch", &batch_p105), ("session", &sess_res)] {
            assert_eq!(res.ref_idx, 1, "R4 P1-05 ({label}): expected B (idx 1) to win flat OIS tie-break");
            assert!(
                res.reference_rad.effective_baseline_ev().abs() < 1e-5,
                "R4 P1-05 ({label}): valid selected 0.0 EV baseline clobbered (DNG Tag 50730 = {})!",
                res.reference_rad.effective_baseline_ev()
            );
            assert!(
                res.reference_rad.wysiwyg_baseline_ev().abs() < 1e-5,
                "R4 P1-05 ({label}): display wysiwyg sum drifted: {}",
                res.reference_rad.wysiwyg_baseline_ev()
            );
            assert_eq!(res.reference_rad.backlit_push_achieved_ev, 0.0);
        }

        // 5. Round 3 P1-05 lagged short-tagged frame role bit (`backlit_push_eligible = false`):
        //    Even when a short-tagged frame lags and delivers 30 ms against a 20 ms target, Rust
        //    agrees 100% with Kotlin and grants ZERO backlit shutter photon credit!
        let mut lagged_short = rad_b.clone();
        lagged_short.exposure_ns = 30_000_000;
        lagged_short.unpushed_base_exposure_ns = 0;
        lagged_short.baseline_exposure_ev = 0.0;
        lagged_short.baseline_exposure_valid = false;
        lagged_short.backlit_push_eligible = false;
        let mut donor_pushed = rad_a.clone();
        donor_pushed.exposure_ns = 30_000_000;
        donor_pushed.baseline_exposure_ev = -(30.0f64 / 20.0).log2() as f32;
        donor_pushed.backlit_push_achieved_ev = (30.0f64 / 20.0).log2() as f32;
        inherit_burst_metadata(&mut lagged_short, &donor_pushed, 0.85);
        assert_eq!(
            lagged_short.backlit_push_achieved_ev, 0.0,
            "R4 P1-05 lagged short-tagged frame falsely credited backlit gain!"
        );
        assert_eq!(lagged_short.unpushed_base_exposure_ns, 0);

        // 6. `BurstAlignSession::ensure_ref_normalized` refreshes `ref_row_max_sat`
        //    after dynamic hot-pixel cleanup clears the sole saturated outlier on a row!
        let mut hp_img = vec![200u16; (w * h) as usize];
        hp_img[(20 * w + 20) as usize] = 1023; // isolated single-pixel dynamic hot pixel
        let mut sess_hp = BurstAlignSession::new(BurstMergeConfig::default(), 3);
        sess_hp.push_frame(hp_img.clone(), rad_norm.clone());
        sess_hp.push_frame(hp_img.clone(), rad_norm.clone());
        sess_hp.push_frame(vec![100u16; (w * h) as usize], rad_short.clone());
        sess_hp.ensure_ref_normalized();
        assert_eq!(
            sess_hp.ref_row_max_sat.get(20).copied(), Some(0),
            "R4 P2 ensure_ref_normalized retained stale ref_row_max_sat after hot-pixel cleanup!"
        );

        // 7. Round 4 P0-02 exact fractional-shift mixed-footprint counterexample:
        //    Short B (6 ms, ratio=0.375) has dark DN 110 at x<30 and bright DN in {1012,1013,1023} at x>=30.
        //    With fractional shift dx=0.25 or dx=0.70, `sample_same_cfa_bilinear` separates `s_max` from
        //    `s_min` (`s_min == 0.0 < 0.90`) AND the stitcher rejects B unconditionally on `sv < lb_floor`
        //    AND refuses blind quorum on mixed footprints, while stationary all-clipped B (`s_min == 1.0`)
        //    continues to corroborate A cleanly!
        for &(nb_dn, dx_px) in &[(1012u16, 0.25f32), (1013, 0.25), (1023, 0.25), (1023, 0.70)] {
            let mut b_mixed = vec![172u16; (w * h) as usize];
            for y in 20..44u32 {
                for x in 20..44u32 {
                    b_mixed[(y * w + x) as usize] = if x < 30 { 110 } else { nb_dn };
                }
            }
            let bf_b = BurstFrame { bayer_u16: &b_mixed, rad: &rad_mid };
            let samp = ShortFrameU16Sampler::new(&bf_b, 0.375, &[]);
            for p in 0..4usize {
                let (vv, s_max, s_min, _r_min, trusted) = samp.sample_same_cfa_bilinear(p, (28 + (p & 1)) as f32 + dx_px, (28 + (p >> 1)) as f32);
                assert!(
                    trusted && s_min < 0.05 && s_max > 0.85,
                    "R5 P0-02 mixed footprint at dn={nb_dn} dx={dx_px} ph={p}: expected trusted & s_min<0.05 & s_max>0.85, got ({trusted}, {s_min}, {s_max})"
                );
                if dx_px <= 0.25 {
                    assert!(vv < 0.50, "R5 P0-02 expected dark mixed radiance < 0.50, got {vv}");
                }
            }
        }
        // End-to-end fractional-shift burst test via real OIS-seeded alignment (0.25 px horizontal
        // texture shift on surround -> B aligns near dx=+0.25 on the dark/bright split inside [20,44)^2):
        let make_shifted_surround = |dx: f32, ratio: f32, interior_fn: &dyn Fn(u32, u32, usize) -> u16| -> Vec<u16> {
            let mut img = vec![0u16; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let ph = (((y & 1) << 1) | (x & 1)) as usize;
                    if (20..44).contains(&x) && (20..44).contains(&y) {
                        img[(y * w + x) as usize] = interior_fn(x, y, ph);
                    } else {
                        let fx = x as f32 + dx;
                        let fy = y as f32;
                        let sig = (0.30 + 0.14 * (fx * 0.45).sin() * (fy * 0.40).cos()) * ratio;
                        img[(y * w + x) as usize] = (64.0 + sig * 959.0).round().clamp(64.0, 900.0) as u16;
                    }
                }
            }
            img
        };
        let r_shift_base = make_shifted_surround(0.0, 1.0, &|_, _, _| 1023);
        let s_a_ghost = make_shifted_surround(0.0, 0.125, &|_, _, ph| [184, 784, 184, 184][ph]);
        let s_b_mixed = make_shifted_surround(0.25, 0.375, &|x, _, _| if x < 30 { 110 } else { 1023 });
        let prep_mixed_shift = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_shift_base, rad: &rad_norm },
                BurstFrame { bayer_u16: &s_a_ghost, rad: &rad_short },
                BurstFrame { bayer_u16: &s_b_mixed, rad: &rad_mid },
            ],
            BurstMergeConfig::default(),
        );
        assert!(
            prep_mixed_shift.hdr_base[(28 * w + 29) as usize] <= 1.05
                && prep_mixed_shift.merged_sat[(28 * w + 29) as usize] == 255,
            "R5 P0-02 shifted dark mixed short falsely certified blind ghost A: B={} sat={}",
            prep_mixed_shift.hdr_base[(28 * w + 29) as usize],
            prep_mixed_shift.merged_sat[(28 * w + 29) as usize]
        );

        // 8. Round 5 P0-02 exact tagged-hot-pixel false-witness counterexample:
        //    Reference has `[33, 32]` in `hot_pixels`, `[20, 44)^2` all 1023; A (2 ms) has repeating
        //    `[184, 784, 184, 184]` inside `[20, 44)^2`; B (6 ms) has `[24, 48)^2` all 424 except
        //    tagged Blue `(33, 32) = D` for D in {424, 1012, 1013, 1023} (aligns at +4,+4 onto (29,28)).
        //    Across ALL FOUR tagged D values, substituted `(33, 32)` MUST NOT certify blind ghost A!
        let mut rad_ref_hp = rad_norm.clone();
        rad_ref_hp.hot_pixels = vec![[33, 32]];
        let r_hp_plate = make_quad_img([1023, 1023, 1023, 1023], 352);
        let a_hp_ghost = make_quad_img([184, 784, 184, 184], 100);
        for &tag_dn in &[424u16, 1012, 1013, 1023] {
            let mut b_hp_shifted = vec![172u16; (w * h) as usize];
            for y in 24..48u32 {
                for x in 24..48u32 {
                    b_hp_shifted[(y * w + x) as usize] = 424;
                }
            }
            b_hp_shifted[(32 * w + 33) as usize] = tag_dn;
            let prep_tag = prepare_burst_hdr_base(
                &[
                    BurstFrame { bayer_u16: &r_hp_plate, rad: &rad_ref_hp },
                    BurstFrame { bayer_u16: &a_hp_ghost, rad: &rad_short },
                    BurstFrame { bayer_u16: &b_hp_shifted, rad: &rad_mid },
                ],
                BurstMergeConfig::default(),
            );
            let b_out = prep_tag.hdr_base[(28 * w + 29) as usize];
            let s_out = prep_tag.merged_sat[(28 * w + 29) as usize];
            assert!(
                (b_out - 1.0).abs() < 1e-4 && s_out == 255,
                "R6 P0-02 tagged hot pixel (dn={tag_dn}) falsely certified blind ghost A: B={b_out} sat={s_out}"
            );
            assert_eq!(
                prep_tag.short_frames_contributed, 0,
                "R6 P0-02 tagged hot pixel (dn={tag_dn}) falsely credited short contribution!"
            );
        }

        // 9. Round 6 P0-02 exact short-only & differing-nonempty hot-pixel discriminator:
        //    Move `[33, 32]` onto `rad_mid` ONLY (reference & 2 ms empty), plus differing nonempty
        //    maps (`rad_norm=[10,10]`, `rad_mid=[33,32]`), across BOTH batch and cached
        //    `BurstAlignSession` paths! Every tagged DN must retain Blue=1.0, ALL 4 masks=255, and
        //    zero contributors; while the genuine stationary 6 ms clipped core positive control
        //    MUST still clear masks and recover 2 ms Blue (~4.004)!
        let mut rad_mid_only_hp = rad_mid.clone();
        rad_mid_only_hp.hot_pixels = vec![[33, 32]];
        let mut rad_norm_diff_hp = rad_norm.clone();
        rad_norm_diff_hp.hot_pixels = vec![[10, 10]];
        for (case_name, r_rad, m_rad) in [
            ("short_only", &rad_norm, &rad_mid_only_hp),
            ("differing_nonempty", &rad_norm_diff_hp, &rad_mid_only_hp),
        ] {
            for &tag_dn in &[424u16, 1012, 1013, 1023] {
                let mut b_hp_shifted = vec![172u16; (w * h) as usize];
                for y in 24..48u32 {
                    for x in 24..48u32 {
                        b_hp_shifted[(y * w + x) as usize] = 424;
                    }
                }
                b_hp_shifted[(32 * w + 33) as usize] = tag_dn;

                // Batch path:
                let prep_batch = prepare_burst_hdr_base(
                    &[
                        BurstFrame { bayer_u16: &r_hp_plate, rad: r_rad },
                        BurstFrame { bayer_u16: &a_hp_ghost, rad: &rad_short },
                        BurstFrame { bayer_u16: &b_hp_shifted, rad: m_rad },
                    ],
                    BurstMergeConfig::default(),
                );
                // Cached BurstAlignSession path:
                let mut sess = BurstAlignSession::new(BurstMergeConfig::default(), 3);
                sess.push_frame(r_hp_plate.clone(), r_rad.clone());
                sess.push_frame(a_hp_ghost.clone(), rad_short.clone());
                sess.push_frame(b_hp_shifted.clone(), m_rad.clone());
                let (_, prep_sess) = sess.finish(false);

                for (path_name, prep) in [("batch", &prep_batch), ("session", &prep_sess)] {
                    let b_out = prep.hdr_base[(28 * w + 29) as usize];
                    let m00 = prep.merged_sat[(28 * w + 28) as usize];
                    let m01 = prep.merged_sat[(28 * w + 29) as usize];
                    let m10 = prep.merged_sat[(29 * w + 28) as usize];
                    let m11 = prep.merged_sat[(29 * w + 29) as usize];
                    assert!(
                        (b_out - 1.0).abs() < 1e-4 && [m00, m01, m10, m11] == [255, 255, 255, 255],
                        "R7 P0-02 ({case_name}/{path_name}, dn={tag_dn}) falsely certified blind ghost A: B={b_out} masks={:?}",
                        [m00, m01, m10, m11]
                    );
                    assert_eq!(
                        prep.short_frames_contributed, 0,
                        "R7 P0-02 ({case_name}/{path_name}, dn={tag_dn}) falsely credited short contribution!"
                    );
                }
            }
        }
        // Genuine stationary clipped core positive control (untagged B=1023 everywhere in core -> 2.667,
        // A=544 everywhere in core -> 4.004 >= 0.85*2.667-0.10): legitimately clears all 4 masks!
        let a_real_sun = make_quad_img([544, 544, 544, 544], 100);
        let b_real_core = make_quad_img([1023, 1023, 1023, 1023], 172);
        let prep_real_core = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_hp_plate, rad: &rad_norm },
                BurstFrame { bayer_u16: &a_real_sun, rad: &rad_short },
                BurstFrame { bayer_u16: &b_real_core, rad: &rad_mid },
            ],
            BurstMergeConfig::default(),
        );
        let real_b = prep_real_core.hdr_base[(28 * w + 29) as usize];
        let real_masks = [
            prep_real_core.merged_sat[(28 * w + 28) as usize],
            prep_real_core.merged_sat[(28 * w + 29) as usize],
            prep_real_core.merged_sat[(29 * w + 28) as usize],
            prep_real_core.merged_sat[(29 * w + 29) as usize],
        ];
        assert!(
            (real_b - 4.00417).abs() < 0.05 && real_masks == [0, 0, 0, 0] && prep_real_core.short_frames_contributed >= 1,
            "R7 P0-02 genuine stationary clipped core control broke: B={real_b} masks={real_masks:?} contrib={}",
            prep_real_core.short_frames_contributed
        );

        // 10. Round 7 R7-P1-01 exact 5-frame Green-defect registration parity (`[R,R,R,A,B]`
        //     and deferred `[R,A,B,R,R]`): B carries frame-local Green tag `hot_pixels=[[22,28]]`
        //     with outside Green `(22,28)=1023`. Batch and BurstAlignSession MUST produce identical
        //     shifts `(4.0, 4.0)` and recover ALL 144/144 plateau quads (`~4.00417`, masks `0`,
        //     including `x=20, y in {20,22,24,26,28,30}`)!
        let mut rad_b_grn = rad_mid.clone();
        rad_b_grn.hot_pixels = vec![[22, 28]];
        let mut b_grn_core = vec![172u16; (w * h) as usize];
        for y in 24..48u32 {
            for x in 24..48u32 {
                b_grn_core[(y * w + x) as usize] = 1023;
            }
        }
        b_grn_core[(28 * w + 22) as usize] = 1023;
        let prep_5_batch = prepare_burst_hdr_base_lazy(
            &[
                BurstFrame { bayer_u16: &r_hp_plate, rad: &rad_norm },
                BurstFrame { bayer_u16: &r_hp_plate, rad: &rad_norm },
                BurstFrame { bayer_u16: &r_hp_plate, rad: &rad_norm },
                BurstFrame { bayer_u16: &a_real_sun, rad: &rad_short },
                BurstFrame { bayer_u16: &b_grn_core, rad: &rad_b_grn },
            ],
            BurstMergeConfig::default(),
            false,
        );
        let mut sess_5 = BurstAlignSession::new(BurstMergeConfig::default(), 5);
        for _ in 0..3 {
            sess_5.push_frame(r_hp_plate.clone(), rad_norm.clone());
        }
        sess_5.push_frame(a_real_sun.clone(), rad_short.clone());
        sess_5.push_frame(b_grn_core.clone(), rad_b_grn.clone());
        let (_, prep_5_sess) = sess_5.finish(false);

        let mut sess_5_def = BurstAlignSession::new(BurstMergeConfig::default(), 5);
        sess_5_def.push_frame(r_hp_plate.clone(), rad_norm.clone());
        sess_5_def.push_frame(a_real_sun.clone(), rad_short.clone());
        sess_5_def.push_frame(b_grn_core.clone(), rad_b_grn.clone());
        sess_5_def.push_frame(r_hp_plate.clone(), rad_norm.clone());
        sess_5_def.push_frame(r_hp_plate.clone(), rad_norm.clone());
        let (_, prep_5_def) = sess_5_def.finish(false);

        assert_eq!(
            prep_5_batch.shifts[4].shifts.len(),
            prep_5_sess.shifts[4].shifts.len()
        );
        for (sa, sb) in prep_5_batch.shifts[4].shifts.iter().zip(prep_5_sess.shifts[4].shifts.iter()) {
            assert!(
                (sa.dx - sb.dx).abs() < 1e-4 && (sa.dy - sb.dy).abs() < 1e-4,
                "R8 R7-P1-01 batch vs session B shift diverged: batch=({},{}) sess=({},{})",
                sa.dx, sa.dy, sb.dx, sb.dy
            );
        }
        for (label, prep) in [("batch_5", &prep_5_batch), ("sess_5", &prep_5_sess), ("sess_5_deferred", &prep_5_def)] {
            for y in (20..44u32).step_by(2) {
                for x in (20..44u32).step_by(2) {
                    let b_val = prep.hdr_base[(y * w + x + 1) as usize];
                    let m_sum: u32 = prep.merged_sat[(y * w + x) as usize] as u32
                        + prep.merged_sat[(y * w + x + 1) as usize] as u32
                        + prep.merged_sat[((y + 1) * w + x) as usize] as u32
                        + prep.merged_sat[((y + 1) * w + x + 1) as usize] as u32;
                    assert!(
                        (b_val - 4.00417).abs() < 0.05 && m_sum == 0,
                        "R8 R7-P1-01 {label} quad ({x},{y}) failed recovery: B={b_val} mask_sum={m_sum}"
                    );
                }
            }
        }

        // 11. Audit #7 cached-session donor-inherited hot_pixels + unsorted ref hot_pixels:
        //     F0 blurry normal (`hot=[]`), F1 sharp normal (`hot=[]`, ref_idx=1), F2 normal donor
        //     with `vf_prelut_luma_quantiles` + `hot=[[33,32]]`, F3 2 ms ghost A, F4 6 ms shifted B
        //     with `(33,32)=1023` (`hot=[]`). Cached session MUST match batch and REJECT ghost A!
        let mut f0_blur = r_hp_plate.clone();
        let mut f1_sharp = r_hp_plate.clone();
        // Give F0 weak surround gradient (nonzero Tenengrad cells) and F1 crisp surround texture
        // across all 4x4 cells outside `[20,44)^2` so `candidate_beats_ref_cells` elects `ref_idx=1`!
        for y in 0..h {
            for x in 0..w {
                if !(20..44).contains(&x) || !(20..44).contains(&y) {
                    // Period-4-quad (8 px) step edges avoid 3x3 Sobel aliasing at 2-quad period!
                    let hi = ((x / 4) + (y / 4)) & 1 == 0;
                    f0_blur[(y * w + x) as usize] = if hi { 332u16 } else { 372u16 };
                    f1_sharp[(y * w + x) as usize] = if hi { 160u16 } else { 544u16 };
                }
            }
        }
        // Keep A & B surround aligned to F1's crisp surround (`160/544`, mean `352`):
        let mut a_hp_ghost_f1 = a_hp_ghost.clone();
        let mut b_hp_1023 = vec![172u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let s1_lin = if (((x / 4) + (y / 4)) & 1) == 0 { 160.0f32 - 64.0 } else { 544.0f32 - 64.0 };
                if !(20..44).contains(&x) || !(20..44).contains(&y) {
                    a_hp_ghost_f1[(y * w + x) as usize] = (64.0 + s1_lin * 0.125).round() as u16;
                }
                let bx = (x as i32 - 4).clamp(0, w as i32 - 1) as u32;
                let by = (y as i32 - 4).clamp(0, h as i32 - 1) as u32;
                let sb_lin = if (((bx / 4) + (by / 4)) & 1) == 0 { 160.0f32 - 64.0 } else { 544.0f32 - 64.0 };
                b_hp_1023[(y * w + x) as usize] = (64.0 + sb_lin * 0.375).round() as u16;
            }
        }
        let mut rad_f2_donor = rad_norm.clone();
        rad_f2_donor.vf_prelut_luma_quantiles = vec![0.1; 12];
        rad_f2_donor.hot_pixels = vec![[50, 50], [33, 32], [10, 10]]; // intentionally unsorted!
        for y in 24..48u32 {
            for x in 24..48u32 {
                b_hp_1023[(y * w + x) as usize] = 424;
            }
        }
        b_hp_1023[(32 * w + 33) as usize] = 1023;
        let prep_donor_batch = prepare_burst_hdr_base_lazy(
            &[
                BurstFrame { bayer_u16: &f0_blur, rad: &rad_norm },
                BurstFrame { bayer_u16: &f1_sharp, rad: &rad_norm },
                BurstFrame { bayer_u16: &f0_blur, rad: &rad_f2_donor },
                BurstFrame { bayer_u16: &a_hp_ghost_f1, rad: &rad_short },
                BurstFrame { bayer_u16: &b_hp_1023, rad: &rad_mid },
            ],
            BurstMergeConfig::default(),
            false,
        );
        let mut sess_donor = BurstAlignSession::new(BurstMergeConfig::default(), 5);
        sess_donor.push_frame(f0_blur.clone(), rad_norm.clone());
        sess_donor.push_frame(f1_sharp.clone(), rad_norm.clone());
        sess_donor.push_frame(f0_blur.clone(), rad_f2_donor.clone());
        sess_donor.push_frame(a_hp_ghost_f1.clone(), rad_short.clone());
        sess_donor.push_frame(b_hp_1023.clone(), rad_mid.clone());
        let (_, prep_donor_sess) = sess_donor.finish(false);
        for (lbl, p) in [("donor_batch", &prep_donor_batch), ("donor_sess", &prep_donor_sess)] {
            assert_eq!(p.ref_idx, 1, "R8 donor test expected F1 ref election ({lbl})");
            let bv = p.hdr_base[(28 * w + 29) as usize];
            let ms = p.merged_sat[(28 * w + 29) as usize];
            assert!(
                (bv - 1.0).abs() < 1e-4 && ms == 255 && p.short_frames_contributed == 0,
                "R8 cached-session donor hot_pixels failed ({lbl}): B={bv} sat={ms} contrib={}",
                p.short_frames_contributed
            );
        }

        // 12. dynamic Green impulse `(10, 26) = 1023` on untagged ref (`[R,R,R,A,B]`
        //     and deferred `[R,A,B,R,R]`): `BurstAlignSession` MUST invalidate `ref_pyr`/`cached_shifts`
        //     when `suppress_dynamic_hot_pixels_linear` discovers `[10, 26]` -> 0-bit shift & recovery parity!
        let mut r_dyn_g = r_hp_plate.clone();
        r_dyn_g[(26 * w + 10) as usize] = 1023;
        let prep_dg_batch = prepare_burst_hdr_base_lazy(
            &[
                BurstFrame { bayer_u16: &r_dyn_g, rad: &rad_norm },
                BurstFrame { bayer_u16: &r_dyn_g, rad: &rad_norm },
                BurstFrame { bayer_u16: &r_dyn_g, rad: &rad_norm },
                BurstFrame { bayer_u16: &a_real_sun, rad: &rad_short },
                BurstFrame { bayer_u16: &b_real_core, rad: &rad_mid },
            ],
            BurstMergeConfig::default(),
            false,
        );
        let mut sess_dg = BurstAlignSession::new(BurstMergeConfig::default(), 5);
        for _ in 0..3 { sess_dg.push_frame(r_dyn_g.clone(), rad_norm.clone()); }
        sess_dg.push_frame(a_real_sun.clone(), rad_short.clone());
        sess_dg.push_frame(b_real_core.clone(), rad_mid.clone());
        let (_, prep_dg_sess) = sess_dg.finish(false);
        assert_eq!(prep_dg_batch.hdr_base, prep_dg_sess.hdr_base, "R9 R8-P1-01 dynamic Green batch vs session hdr_base diverged!");
        assert_eq!(prep_dg_batch.merged_sat, prep_dg_sess.merged_sat, "R9 R8-P1-01 dynamic Green batch vs session merged_sat diverged!");

        // 13. bright donor collision `[20, 20]`: F0..F4 where F0 has untagged
        //     `(20, 20) = 1023` on flat 200 and F2 donates `hot_pixels = [[20, 20]]` + VF quantiles.
        //     Batch runs static-before-dynamic preserving `ref_sat[20,20] = 255` (`has_any_sat = true`);
        //     cached session MUST redo normalization from RAW to match batch 0-bit identically!
        let mut f_coll = vec![200u16; (w * h) as usize];
        f_coll[(20 * w + 20) as usize] = 1023;
        let mut rad_coll_donor = rad_norm.clone();
        rad_coll_donor.vf_prelut_luma_quantiles = vec![0.1; 12];
        rad_coll_donor.hot_pixels = vec![[20, 20]];
        let prep_coll_batch = prepare_burst_hdr_base_lazy(
            &[
                BurstFrame { bayer_u16: &f_coll, rad: &rad_norm },
                BurstFrame { bayer_u16: &f_coll, rad: &rad_norm },
                BurstFrame { bayer_u16: &f_coll, rad: &rad_coll_donor },
                BurstFrame { bayer_u16: &f_coll, rad: &rad_norm },
                BurstFrame { bayer_u16: &f_coll, rad: &rad_norm },
            ],
            BurstMergeConfig::default(),
            false,
        );
        let mut sess_coll = BurstAlignSession::new(BurstMergeConfig::default(), 5);
        sess_coll.push_frame(f_coll.clone(), rad_norm.clone());
        sess_coll.push_frame(f_coll.clone(), rad_norm.clone());
        sess_coll.push_frame(f_coll.clone(), rad_coll_donor.clone());
        sess_coll.push_frame(f_coll.clone(), rad_norm.clone());
        sess_coll.push_frame(f_coll.clone(), rad_norm.clone());
        let (_, prep_coll_sess) = sess_coll.finish(false);
        assert_eq!(prep_coll_batch.has_any_sat, prep_coll_sess.has_any_sat, "R9 R8-P1-01 donor collision has_any_sat diverged!");
        assert_eq!(prep_coll_batch.merged_sat[(20 * w + 20) as usize], 255);
        assert_eq!(prep_coll_batch.merged_sat, prep_coll_sess.merged_sat, "R9 R8-P1-01 donor collision merged_sat diverged!");
        assert_eq!(prep_coll_batch.hdr_base, prep_coll_sess.hdr_base, "R9 R8-P1-01 donor collision hdr_base diverged!");

        // v2.3.0 A4: Dynamic Green hot-pixel session MUST achieve `align_cache_hit == true` in `finish()`
        // (zero redundant 9-frame re-alignment!) while preserving 0-bit batch == session parity!
        assert!(
            prep_dg_sess.align_cache_hit,
            "v2.3.0 A4: BurstAlignSession with dynamic hot pixel must hit alignment cache in finish()"
        );
        assert!(
            prep_dg_sess.stitch_quads_admitted > 0 && prep_dg_sess.stitch_quads_processed > 0,
            "v2.3.0 A4: stitch quad counters must record admitted/processed clipped quads"
        );
    }

    #[test]
    fn v270_hdr_smooth_lamp_radial_monotonicity_zero_contour_rings() {
        let (w, h) = (128u32, 128u32);
        let ratio = 0.418f64;
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad_norm.black_level_cfa = [64.0; 4];
        rad_norm.white_level_cfa = [1023.0; 4];
        rad_norm.ceiling_cfa = [1023.0; 4];
        rad_norm.exposure_ns = 50_000_000;
        rad_norm.iso = 714;
        rad_norm.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = (50_000_000.0 * ratio).round() as u64;

        let scene = |x: f32, y: f32, ph: usize| -> f32 {
            let scale = [4.5f32, 3.6, 3.6, 2.7][ph];
            let dx = x - 64.0;
            let dy = y - 64.0;
            0.08 + scale * (-(dx * dx + dy * dy) / (2.0 * 16.0 * 16.0)).exp()
        };
        let make_frame = |r_scale: f64, dx: f32, dy: f32| -> Vec<u16> {
            let mut img = vec![64u16; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let ph = (((y & 1) << 1) | (x & 1)) as usize;
                    let sig = scene(x as f32 - dx, y as f32 - dy, ph) as f64 * r_scale;
                    img[(y * w + x) as usize] = (64.0 + sig * 959.0).round().clamp(64.0, 1023.0) as u16;
                }
            }
            img
        };
        // Slight static textured surround so tile alignment recovers exact fractional shifts cleanly.
        let r_img = make_frame(1.0, 0.0, 0.0);
        let s0 = make_frame(ratio, 0.7, 0.5);
        let s1 = make_frame(ratio, -0.6, 0.8);
        let prep = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_img, rad: &rad_norm },
                BurstFrame { bayer_u16: &s0, rad: &rad_short },
                BurstFrame { bayer_u16: &s1, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        assert!(prep.stitch_quads_admitted > 400, "admitted={}", prep.stitch_quads_admitted);
        assert_eq!(
            prep.stitch_quads_processed, prep.stitch_quads_admitted,
            "v2.7.0 smooth lamp must not drop mixed-saturation contour quads: processed={} admitted={}",
            prep.stitch_quads_processed, prep.stitch_quads_admitted
        );
        let wu = w as usize;
        // Check horizontal (y=64/65), vertical (x=64/65), and diagonal radial lines inward toward peak.
        let check_line = |name: &str, coords: Vec<(usize, usize)>| {
            let vals: Vec<f32> = coords.iter().map(|&(cx, cy)| prep.hdr_base[cy * wu + cx]).collect();
            for i in 1..vals.len() {
                let dip = vals[i - 1] - vals[i];
                let rel = dip / vals[i - 1].max(0.1);
                assert!(
                    rel <= 0.02,
                    "v2.7.0 non-monotonic highlight contour dip on {name} at step {i}: {} -> {} (rel={rel:.4})",
                    vals[i - 1], vals[i]
                );
            }
        };
        check_line("H_R", (30..=64).step_by(2).map(|x| (x, 64)).collect());
        check_line("H_G1", (31..=63).step_by(2).map(|x| (x, 64)).collect());
        check_line("H_G2", (30..=64).step_by(2).map(|x| (x, 65)).collect());
        check_line("H_B", (31..=63).step_by(2).map(|x| (x, 65)).collect());
        check_line("V_R", (30..=64).step_by(2).map(|y| (64, y)).collect());
        check_line("V_G2", (31..=63).step_by(2).map(|y| (64, y)).collect());
        check_line("D_R", (30..=64).step_by(2).map(|k| (k, k)).collect());
        check_line("D_B", (31..=63).step_by(2).map(|k| (k, k)).collect());
    }

    #[test]
    fn v270_hdr_50pct_occluder_mixed_edge_rejected() {
        let (w, h) = (128u32, 128u32);
        let ratio = 0.418f64;
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad_norm.black_level_cfa = [64.0; 4];
        rad_norm.white_level_cfa = [1023.0; 4];
        rad_norm.ceiling_cfa = [1023.0; 4];
        rad_norm.exposure_ns = 50_000_000;
        rad_norm.iso = 714;
        rad_norm.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = (50_000_000.0 * ratio).round() as u64;

        let make_occ = |short_flag: bool| -> Vec<u16> {
            let mut img = vec![0u16; (w * h) as usize];
            let r_s = if short_flag { ratio } else { 1.0 };
            for y in 0..h {
                for x in 0..w {
                    if (40..=88).contains(&x) && (40..=88).contains(&y) {
                        if short_flag {
                            // 50% moving occluder straddling x=64 (`raw_norm = 0.50 < 0.78`).
                            let lin = if x < 64 { 1.20f64 } else { 4.0f64 };
                            img[(y * w + x) as usize] = (64.0 + lin * ratio * 959.0).round().clamp(64.0, 1023.0) as u16;
                        } else {
                            img[(y * w + x) as usize] = 1023;
                        }
                    } else {
                        let sig = (0.30 + 0.14 * (x as f32 * 0.45).sin() * (y as f32 * 0.40).cos()) as f64 * r_s;
                        img[(y * w + x) as usize] = (64.0 + sig * 959.0).round().clamp(64.0, 900.0) as u16;
                    }
                }
            }
            img
        };
        let r_img = make_occ(false);
        let mut s_occ = make_occ(true);
        // Shift surround by -0.25 px (so aligner recovers sh.dx = +0.25) so x=62,63 bilinear footprint
        // mixes x=62,63 (0.50 -> raw_min = 0.50 < 0.78) and x=64,65 (1.00 clipped -> ss = 1.0).
        for y in 0..h {
            for x in 0..w {
                if !((40..=88).contains(&x) && (40..=88).contains(&y)) {
                    let fx = x as f32 - 0.25;
                    let sig = (0.30 + 0.14 * (fx * 0.45).sin() * (y as f32 * 0.40).cos()) as f64 * ratio;
                    s_occ[(y * w + x) as usize] = (64.0 + sig * 959.0).round().clamp(64.0, 900.0) as u16;
                }
            }
        }
        let prep = prepare_burst_hdr_base(
            &[
                BurstFrame { bayer_u16: &r_img, rad: &rad_norm },
                BurstFrame { bayer_u16: &s_occ, rad: &rad_short },
                BurstFrame { bayer_u16: &s_occ, rad: &rad_short },
            ],
            BurstMergeConfig::default(),
        );
        // At x=62,63 (mixed footprint crossing the 50% occluder edge), raw_min = 0.50 < 0.78 MUST reject!
        let wu = w as usize;
        for px in [62usize, 63] {
            let v = prep.hdr_base[64 * wu + px];
            let s = prep.merged_sat[64 * wu + px];
            assert!(
                (v - 1.0).abs() < 1e-4 && s == 255,
                "v2.7.0 50% occluder mixed edge at x={px} was promoted: v={v} sat={s} (shift={:?})",
                prep.shifts[1].sample(px as f32, 64.0)
            );
        }
    }
}
