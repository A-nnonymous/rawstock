//! Semi-planar 10-bit `P010` YUV420 packer for Android hardware `MediaCodec` (`video/hevc` Main10)
//! -> `MediaMuxer(MUXER_OUTPUT_FORMAT_HEIF)` 10-bit `.heic` encoding.
//!
//! Layout (`COLOR_FormatYUVP010` / `P010`):
//! - Y plane: `w * h` little-endian `u16`, 10-bit value in upper bits (`y10 << 6`).
//! - UV plane: `(w / 2) * (h / 2)` interleaved `(u10 << 6, v10 << 6)` little-endian `u16` pairs.
//! Requires even `width` and `height`.
//! Uses ONLY spec-valid ITU-T H.273 `YcbcrMatrix` (`Bt709` for sRGB & Display P3, `Bt2020` for Rec.2020).

use cam_colorimetry::{linear_to_srgb_oetf, srgb_oetf_to_linear, YcbcrMatrix};
use rayon::prelude::*;
use std::sync::OnceLock;

struct LinearOetfLuts {
    /// Exact Q16 integer linear values (`0..=65535`) for 10-bit sRGB OETF codes (`0..=1023`).
    to_lin_10_u16: [u16; 1024],
    /// Exact Q16 integer linear values (`0..=65535`) for 8-bit sRGB OETF codes (`0..=255`).
    to_lin_8_u16: [u16; 256],
    /// Direct 10-bit OETF table for the steep shadow toe (`lin_u16 in 0..2048`, 0-LSB exact).
    oetf_shadow_10: [u16; 2048],
    /// Direct 10-bit OETF table for midtones & highlights (`lin_u16 >> 4`, linear interp, <= 0.5 LSB).
    oetf_main_10: [u16; 4097],
    /// Direct 8-bit OETF table for shadows (`lin_u16 in 0..2048`).
    oetf_shadow_8: [u8; 2048],
    /// Direct 8-bit OETF table for midtones & highlights (`lin_u16 >> 4`).
    oetf_main_8: [u8; 4097],
}

fn linear_oetf_luts() -> &'static LinearOetfLuts {
    static LUTS: OnceLock<LinearOetfLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut to_lin_10_u16 = [0u16; 1024];
        for (i, slot) in to_lin_10_u16.iter_mut().enumerate() {
            let lin = srgb_oetf_to_linear(i as f32 * (1.0 / 1023.0));
            *slot = (lin * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        }
        let mut to_lin_8_u16 = [0u16; 256];
        for (i, slot) in to_lin_8_u16.iter_mut().enumerate() {
            let lin = srgb_oetf_to_linear(i as f32 * (1.0 / 255.0));
            *slot = (lin * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        }
        let mut oetf_shadow_10 = [0u16; 2048];
        let mut oetf_shadow_8 = [0u8; 2048];
        for i in 0..2048usize {
            let o = linear_to_srgb_oetf(i as f32 * (1.0 / 65535.0));
            oetf_shadow_10[i] = (o * 1023.0 + 0.5).clamp(0.0, 1023.0) as u16;
            oetf_shadow_8[i] = (o * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        let mut oetf_main_10 = [0u16; 4097];
        let mut oetf_main_8 = [0u8; 4097];
        for i in 0..=4096usize {
            let x = ((i * 16).min(65535)) as f32 * (1.0 / 65535.0);
            let o = linear_to_srgb_oetf(x);
            oetf_main_10[i] = (o * 1023.0 + 0.5).clamp(0.0, 1023.0) as u16;
            oetf_main_8[i] = (o * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        LinearOetfLuts {
            to_lin_10_u16,
            to_lin_8_u16,
            oetf_shadow_10,
            oetf_main_10,
            oetf_shadow_8,
            oetf_main_8,
        }
    })
}

#[inline(always)]
fn lin_u16_to_oetf_10(luts: &LinearOetfLuts, lin_u16: u32) -> i32 {
    if lin_u16 < 2048 {
        luts.oetf_shadow_10[lin_u16 as usize] as i32
    } else {
        let clamped = lin_u16.min(65535);
        let idx = (clamped >> 4) as usize;
        let frac = clamped & 15;
        let y0 = luts.oetf_main_10[idx] as u32;
        let y1 = luts.oetf_main_10[idx + 1] as u32;
        ((y0 * (16 - frac) + y1 * frac + 8) >> 4) as i32
    }
}

#[inline(always)]
fn lin_u16_to_oetf_8(luts: &LinearOetfLuts, lin_u16: u32) -> i32 {
    if lin_u16 < 2048 {
        luts.oetf_shadow_8[lin_u16 as usize] as i32
    } else {
        let clamped = lin_u16.min(65535);
        let idx = (clamped >> 4) as usize;
        let frac = clamped & 15;
        let y0 = luts.oetf_main_8[idx] as u32;
        let y1 = luts.oetf_main_8[idx + 1] as u32;
        ((y0 * (16 - frac) + y1 * frac + 8) >> 4) as i32
    }
}

/// Cosited symmetric `[1, 2, 1]/4` horizontal x `[1, 1]/2` vertical linear-light chroma filter
/// centered on even destination column `dx0` (ITU-T H.265 Type-0 siting, zero `+0.25 px` shift
/// and zero dark gamma-averaging fringe across saturated color boundaries).
/// Pure integer 2-level LUT path (zero `f32`, zero `sqrt()`, `<= 0.5 LSB` @ 10-bit).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_chroma_linear_10(
    luts: &LinearOetfLuts,
    l0: (i32, i32, i32),
    c0: (i32, i32, i32),
    r0: (i32, i32, i32),
    l1: (i32, i32, i32),
    c1: (i32, i32, i32),
    r1: (i32, i32, i32),
) -> (i32, i32, i32) {
    let t = &luts.to_lin_10_u16;
    let rl = (t[l0.0 as usize] as u32
        + ((t[c0.0 as usize] as u32) << 1)
        + t[r0.0 as usize] as u32
        + t[l1.0 as usize] as u32
        + ((t[c1.0 as usize] as u32) << 1)
        + t[r1.0 as usize] as u32
        + 4)
        >> 3;
    let gl = (t[l0.1 as usize] as u32
        + ((t[c0.1 as usize] as u32) << 1)
        + t[r0.1 as usize] as u32
        + t[l1.1 as usize] as u32
        + ((t[c1.1 as usize] as u32) << 1)
        + t[r1.1 as usize] as u32
        + 4)
        >> 3;
    let bl = (t[l0.2 as usize] as u32
        + ((t[c0.2 as usize] as u32) << 1)
        + t[r0.2 as usize] as u32
        + t[l1.2 as usize] as u32
        + ((t[c1.2 as usize] as u32) << 1)
        + t[r1.2 as usize] as u32
        + 4)
        >> 3;
    (
        lin_u16_to_oetf_10(luts, rl),
        lin_u16_to_oetf_10(luts, gl),
        lin_u16_to_oetf_10(luts, bl),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_chroma_linear_8(
    luts: &LinearOetfLuts,
    l0: (i32, i32, i32),
    c0: (i32, i32, i32),
    r0: (i32, i32, i32),
    l1: (i32, i32, i32),
    c1: (i32, i32, i32),
    r1: (i32, i32, i32),
) -> (i32, i32, i32) {
    let t = &luts.to_lin_8_u16;
    let rl = (t[l0.0 as usize] as u32
        + ((t[c0.0 as usize] as u32) << 1)
        + t[r0.0 as usize] as u32
        + t[l1.0 as usize] as u32
        + ((t[c1.0 as usize] as u32) << 1)
        + t[r1.0 as usize] as u32
        + 4)
        >> 3;
    let gl = (t[l0.1 as usize] as u32
        + ((t[c0.1 as usize] as u32) << 1)
        + t[r0.1 as usize] as u32
        + t[l1.1 as usize] as u32
        + ((t[c1.1 as usize] as u32) << 1)
        + t[r1.1 as usize] as u32
        + 4)
        >> 3;
    let bl = (t[l0.2 as usize] as u32
        + ((t[c0.2 as usize] as u32) << 1)
        + t[r0.2 as usize] as u32
        + t[l1.2 as usize] as u32
        + ((t[c1.2 as usize] as u32) << 1)
        + t[r1.2 as usize] as u32
        + 4)
        >> 3;
    (
        lin_u16_to_oetf_8(luts, rl),
        lin_u16_to_oetf_8(luts, gl),
        lin_u16_to_oetf_8(luts, bl),
    )
}

/// Deduplicated Q15 `i32` 3x3 fixed-point YCbCr matrix shared across all P010 packing paths.
/// Enables 4-lane NEON `i32` auto-vectorization (3 MACs/channel, zero `i64` arithmetic, `< 0.02 LSB` error).
#[derive(Clone, Copy)]
struct P010Coeffs {
    yr: i32,
    yg: i32,
    yb: i32,
    y_off: i32,
    ur: i32,
    ug: i32,
    ub: i32,
    vr: i32,
    vg: i32,
    vb: i32,
    c_off: i32,
}

impl P010Coeffs {
    #[inline]
    fn new(matrix: YcbcrMatrix, full_range: bool, max_input: f64) -> Self {
        let [kr, kg, kb] = matrix.kr_kg_kb();
        let y_scale = if full_range { 1023.0 } else { 876.0 } / max_input;
        let c_range = if full_range { 1023.0 } else { 896.0 };
        let cb_scale = c_range / (2.0 * (1.0 - kb) * max_input);
        let cr_scale = c_range / (2.0 * (1.0 - kr) * max_input);
        const Q: f64 = 32768.0; // Q15: max |coeff|*1023*8 < 1.9e8 << i32::MAX
        let yr = (kr * y_scale * Q).round() as i32;
        let yg = (kg * y_scale * Q).round() as i32;
        let yb = (kb * y_scale * Q).round() as i32;
        let y_off = if full_range { 16384 } else { (64 << 15) + 16384 };
        let ur = (-kr * cb_scale * Q).round() as i32;
        let ug = (-kg * cb_scale * Q).round() as i32;
        let ub = ((1.0 - kb) * cb_scale * Q).round() as i32;
        let vr = ((1.0 - kr) * cr_scale * Q).round() as i32;
        let vg = (-kg * cr_scale * Q).round() as i32;
        let vb = (-kb * cr_scale * Q).round() as i32;
        let c_off = (512 << 15) + 16384;
        Self { yr, yg, yb, y_off, ur, ug, ub, vr, vg, vb, c_off }
    }

    #[inline(always)]
    fn y10_shifted(self, r: i32, g: i32, b: i32) -> u16 {
        (((self.yr * r + self.yg * g + self.yb * b + self.y_off) >> 15).clamp(0, 1023) as u16) << 6
    }

    #[inline(always)]
    fn uv10_shifted(self, r: i32, g: i32, b: i32) -> (u16, u16) {
        let u10 = (((self.ur * r + self.ug * g + self.ub * b + self.c_off) >> 15).clamp(0, 1023)) as u16;
        let v10 = (((self.vr * r + self.vg * g + self.vb * b + self.c_off) >> 15).clamp(0, 1023)) as u16;
        (u10 << 6, v10 << 6)
    }
}

#[inline(always)]
fn unpack_rgb10a2_i32(w: u32) -> (i32, i32, i32) {
    ((w & 0x3FF) as i32, ((w >> 10) & 0x3FF) as i32, ((w >> 20) & 0x3FF) as i32)
}

/// Encodes sRGB/P3 non-linear RGB (`0..=255`) into limited/full-range `P010` (Rayon parallel).
pub fn pack_rgb8_to_p010(
    rgb8: &[u8],
    width: u32,
    height: u32,
    matrix: YcbcrMatrix,
    full_range: bool,
) -> (Vec<u8>, u32, u32) {
    let w = (width & !1) as usize;
    let h = (height & !1) as usize;
    if w == 0 || h == 0 || rgb8.len() < (width as usize * height as usize * 3) {
        return (Vec::new(), 0, 0);
    }
    let coeffs = P010Coeffs::new(matrix, full_range, 255.0);
    let luts = linear_oetf_luts();
    let y_bytes = w * h * 2;
    let total = y_bytes + (w / 2) * (h / 2) * 4;
    let mut out = vec![0u8; total];
    let src_w = width as usize;
    let half_w = w / 2;
    let (y_plane, uv_plane) = out.split_at_mut(y_bytes);
    y_plane
        .par_chunks_mut(w * 4)
        .zip(uv_plane.par_chunks_mut(w * 2))
        .enumerate()
        .for_each(|(uy, (y_rows, uv_row))| {
            let y0 = uy * 2 * src_w * 3;
            let y1 = y0 + src_w * 3;
            let (y_row0, y_row1) = y_rows.split_at_mut(w * 2);
            for ux in 0..half_w {
                let x0 = ux * 6;
                let xm = (ux * 2).saturating_sub(1) * 3;
                let l0 = (rgb8[y0 + xm] as i32, rgb8[y0 + xm + 1] as i32, rgb8[y0 + xm + 2] as i32);
                let l1 = (rgb8[y1 + xm] as i32, rgb8[y1 + xm + 1] as i32, rgb8[y1 + xm + 2] as i32);
                let (r00, g00, b00) = (rgb8[y0 + x0] as i32, rgb8[y0 + x0 + 1] as i32, rgb8[y0 + x0 + 2] as i32);
                let (r01, g01, b01) = (rgb8[y0 + x0 + 3] as i32, rgb8[y0 + x0 + 4] as i32, rgb8[y0 + x0 + 5] as i32);
                let (r10, g10, b10) = (rgb8[y1 + x0] as i32, rgb8[y1 + x0 + 1] as i32, rgb8[y1 + x0 + 2] as i32);
                let (r11, g11, b11) = (rgb8[y1 + x0 + 3] as i32, rgb8[y1 + x0 + 4] as i32, rgb8[y1 + x0 + 5] as i32);
                let a0 = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                let b0 = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                y_row0[ux * 4..ux * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);
                let a1 = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                let b1 = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                y_row1[ux * 4..ux * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);
                // Symmetric cosited [1, 2, 1]/4 horizontal x [1, 1]/2 vertical in linear light
                let (ra, ga, ba) = filter_chroma_linear_8(
                    luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                );
                let (u_s, v_s) = coeffs.uv10_shifted(ra, ga, ba);
                let ub = u_s.to_le_bytes();
                let vb = v_s.to_le_bytes();
                uv_row[ux * 4..ux * 4 + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
            }
        });
    (out, w as u32, h as u32)
}

/// Single-pass Rayon-parallelized fixed-point packer writing `P010` directly into a caller-supplied
/// slice (e.g. reusable DirectByteBuffer — zero 37.7 MiB Java heap copy!).
/// Returns `(aligned_w, aligned_h, bytes_written)`.
pub fn pack_rgb10_to_p010_into(
    rgb10: &[u16],
    width: u32,
    height: u32,
    matrix: YcbcrMatrix,
    full_range: bool,
    out: &mut [u8],
) -> (u32, u32, usize) {
    let w = (width & !1) as usize;
    let h = (height & !1) as usize;
    let y_bytes = w * h * 2;
    let uv_bytes = (w / 2) * (h / 2) * 4;
    let total = y_bytes + uv_bytes;
    if w == 0
        || h == 0
        || rgb10.len() < (width as usize * height as usize * 3)
        || out.len() < total
    {
        return (0, 0, 0);
    }
    let coeffs = P010Coeffs::new(matrix, full_range, 1023.0);
    let luts = linear_oetf_luts();
    let src_w = width as usize;
    let half_w = w / 2;

    let (y_plane, uv_plane) = out[..total].split_at_mut(y_bytes);
    y_plane
        .par_chunks_mut(w * 2 * 2)
        .zip(uv_plane.par_chunks_mut(w * 2))
        .enumerate()
        .for_each(|(uy, (y_rows, uv_row))| {
            let y0 = uy * 2 * src_w * 3;
            let y1 = y0 + src_w * 3;
            let (y_row0, y_row1) = y_rows.split_at_mut(w * 2);
            let r_pair0 = &rgb10[y0..y0 + w * 3];
            let r_pair1 = &rgb10[y1..y1 + w * 3];
            let mut y0_it = y_row0.chunks_exact_mut(4);
            let mut y1_it = y_row1.chunks_exact_mut(4);
            let mut uv_it = uv_row.chunks_exact_mut(4);
            for ux in 0..half_w {
                let xm = (ux * 2).saturating_sub(1) * 3;
                let l0 = (r_pair0[xm].min(1023) as i32, r_pair0[xm + 1].min(1023) as i32, r_pair0[xm + 2].min(1023) as i32);
                let l1 = (r_pair1[xm].min(1023) as i32, r_pair1[xm + 1].min(1023) as i32, r_pair1[xm + 2].min(1023) as i32);
                let p0 = &r_pair0[ux * 6..ux * 6 + 6];
                let p1 = &r_pair1[ux * 6..ux * 6 + 6];
                let r00 = p0[0].min(1023) as i32;
                let g00 = p0[1].min(1023) as i32;
                let b00 = p0[2].min(1023) as i32;
                let r01 = p0[3].min(1023) as i32;
                let g01 = p0[4].min(1023) as i32;
                let b01 = p0[5].min(1023) as i32;
                let r10 = p1[0].min(1023) as i32;
                let g10 = p1[1].min(1023) as i32;
                let b10 = p1[2].min(1023) as i32;
                let r11 = p1[3].min(1023) as i32;
                let g11 = p1[4].min(1023) as i32;
                let b11 = p1[5].min(1023) as i32;

                if let Some(d0) = y0_it.next() {
                    let a = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                    let b = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                    d0.copy_from_slice(&[a[0], a[1], b[0], b[1]]);
                }
                if let Some(d1) = y1_it.next() {
                    let a = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                    let b = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                    d1.copy_from_slice(&[a[0], a[1], b[0], b[1]]);
                }

                let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(
                    luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                );
                let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                if let Some(duv) = uv_it.next() {
                    let ub = u_s.to_le_bytes();
                    let vb = v_s.to_le_bytes();
                    duv.copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                }
            }
        });
    (w as u32, h as u32, total)
}

/// Single-pass Rayon-parallelized, L1D-cache-tiled `P010` packer with physical EXIF rotation:
/// - `1` (or other): `0°` (`dw = w, dh = h`) — fast row-streaming path
/// - `6`: `90° CW` (`dw = h, dh = w`, `src(dy, h - 1 - dx)`)
/// - `3`: `180°` (`dw = w, dh = h`, `src(w - 1 - dx, h - 1 - dy)`)
/// - `8`: `270° CW / 90° CCW` (`dw = h, dh = w`, `src(w - 1 - dy, dx)`)
pub fn pack_rgb10_to_p010_into_oriented(
    rgb10: &[u16],
    width: u32,
    height: u32,
    exif_orientation: u16,
    matrix: YcbcrMatrix,
    full_range: bool,
    out: &mut [u8],
) -> (u32, u32, usize) {
    if !matches!(exif_orientation, 3 | 6 | 8) {
        return pack_rgb10_to_p010_into(rgb10, width, height, matrix, full_range, out);
    }
    let sw = (width & !1) as usize;
    let sh = (height & !1) as usize;
    let (dw, dh) = if exif_orientation == 6 || exif_orientation == 8 {
        (sh, sw)
    } else {
        (sw, sh)
    };
    let Some(y_bytes) = dw.checked_mul(dh).and_then(|v| v.checked_mul(2)) else {
        return (0, 0, 0);
    };
    let Some(uv_bytes) = (dw / 2).checked_mul(dh / 2).and_then(|v| v.checked_mul(4)) else {
        return (0, 0, 0);
    };
    let Some(total) = y_bytes.checked_add(uv_bytes) else {
        return (0, 0, 0);
    };
    let Some(min_src) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(3))
    else {
        return (0, 0, 0);
    };
    if sw == 0 || sh == 0 || rgb10.len() < min_src || out.len() < total {
        return (0, 0, 0);
    }
    let coeffs = P010Coeffs::new(matrix, full_range, 1023.0);
    let luts = linear_oetf_luts();
    let src_w = width as usize;
    let half_dw = dw / 2;

    const TILE_UV: usize = 16;
    let y_tile_bytes = dw * 4 * TILE_UV;
    let uv_tile_bytes = dw * 2 * TILE_UV;
    let (y_plane, uv_plane) = out[..total].split_at_mut(y_bytes);

    y_plane
        .par_chunks_mut(y_tile_bytes)
        .zip(uv_plane.par_chunks_mut(uv_tile_bytes))
        .enumerate()
        .for_each(|(tile_y, (y_strip, uv_strip))| {
            let uy_base = tile_y * TILE_UV;
            let strip_uv_rows = uv_strip.len() / (dw * 2);
            let read_src = |sx: usize, sy: usize| -> (i32, i32, i32) {
                let off = (sy * src_w + sx) * 3;
                (
                    rgb10[off].min(1023) as i32,
                    rgb10[off + 1].min(1023) as i32,
                    rgb10[off + 2].min(1023) as i32,
                )
            };

            let mut ux_base = 0usize;
            while ux_base < half_dw {
                let ux_end = (ux_base + TILE_UV).min(half_dw);
                for local_uy in 0..strip_uv_rows {
                    let uy = uy_base + local_uy;
                    let dy0 = uy * 2;
                    let y0_row_off = (local_uy * 2) * (dw * 2);
                    let y1_row_off = y0_row_off + dw * 2;
                    let uv_row_off = local_uy * (dw * 2);
                    for ux in ux_base..ux_end {
                        let dx0 = ux * 2;
                        let dx_m = dx0.saturating_sub(1);
                        let (l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11)) =
                            match exif_orientation {
                                6 => (
                                    read_src(dy0, sh - 1 - dx_m),
                                    read_src(dy0, sh - 1 - dx0),
                                    read_src(dy0, sh - 2 - dx0),
                                    read_src(dy0 + 1, sh - 1 - dx_m),
                                    read_src(dy0 + 1, sh - 1 - dx0),
                                    read_src(dy0 + 1, sh - 2 - dx0),
                                ),
                                8 => (
                                    read_src(sw - 1 - dy0, dx_m),
                                    read_src(sw - 1 - dy0, dx0),
                                    read_src(sw - 1 - dy0, dx0 + 1),
                                    read_src(sw - 2 - dy0, dx_m),
                                    read_src(sw - 2 - dy0, dx0),
                                    read_src(sw - 2 - dy0, dx0 + 1),
                                ),
                                _ => (
                                    read_src(sw - 1 - dx_m, sh - 1 - dy0),
                                    read_src(sw - 1 - dx0, sh - 1 - dy0),
                                    read_src(sw - 2 - dx0, sh - 1 - dy0),
                                    read_src(sw - 1 - dx_m, sh - 2 - dy0),
                                    read_src(sw - 1 - dx0, sh - 2 - dy0),
                                    read_src(sw - 2 - dx0, sh - 2 - dy0),
                                ),
                            };

                        let d0 = y0_row_off + ux * 4;
                        let a0 = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                        let b0 = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                        y_strip[d0..d0 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                        let d1 = y1_row_off + ux * 4;
                        let a1 = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                        let b1 = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                        y_strip[d1..d1 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                        // Symmetric cosited [1,2,1]/4 horizontal x [1,1]/2 vertical in linear light
                        let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(
                            luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                        );
                        let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                        let duv = uv_row_off + ux * 4;
                        let ub = u_s.to_le_bytes();
                        let vb = v_s.to_le_bytes();
                        uv_strip[duv..duv + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                    }
                }
                ux_base += TILE_UV;
            }
        });
    (dw as u32, dh as u32, total)
}

/// Computes the 16-px macroblock-aligned even crop rectangle `(x0, y0, crop_w, crop_h)`
/// for HEVC Main10 `P010` encoding (matches Kotlin `Camera2Controller` size pre-check 1:1).
pub fn compute_heic_crop_rect(width: u32, height: u32, digital_zoom: f32) -> (u32, u32, u32, u32) {
    if digital_zoom.is_finite() && digital_zoom > 1.01 {
        let z = digital_zoom.clamp(1.0, 8.0);
        let w16 = width & !15;
        let h16 = height & !15;
        let cw = ((((width as f32 / z).round() as u32) & !15).clamp(64.min(w16), w16.max(2))) & !1;
        let ch = ((((height as f32 / z).round() as u32) & !15).clamp(64.min(h16), h16.max(2))) & !1;
        let x0 = ((width.saturating_sub(cw)) / 2) & !1;
        let y0 = ((height.saturating_sub(ch)) / 2) & !1;
        (x0, y0, cw, ch)
    } else {
        (0, 0, width & !1, height & !1)
    }
}

/// Destination plane descriptors for fused striped `RGB10A2 -> P010` direct-to-MediaCodec writes.
pub struct P010PlaneTarget<'a> {
    pub y_plane: &'a mut [u8],
    pub y_stride: usize,
    pub uv_plane: &'a mut [u8],
    pub uv_stride: usize,
    pub out_w: u32,
    pub out_h: u32,
    pub exif_orientation: u16,
    pub crop_x0: u32,
    pub crop_y0: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub matrix: YcbcrMatrix,
    pub full_range: bool,
    /// Internal 1-2 row seam cache (<= 32 KiB) making rotated (`orient 6 | 8`) striped cosited
    /// `[1,2,1]/4` chroma filtering 0-LSB bit-exact across GPU stripe boundaries.
    pub seam_cy: usize,
    pub seam_row_a: Vec<u32>,
    pub seam_row_b: Vec<u32>,
}

/// Converts a single GPU `RGB10A2` stripe (`[stripe_y .. stripe_y + stripe_h)`) directly into
/// strided, physically-rotated `P010` Y & UV planes (zero intermediate `rgb10` or `p010` buffer!).
pub fn pack_rgb10a2_stripe_into_p010(
    rgb10a2_bytes: &[u8],
    full_w: u32,
    stripe_y: u32,
    stripe_h: u32,
    target: &mut P010PlaneTarget<'_>,
) {
    let sw = (target.crop_w & !1) as usize;
    let sh = (target.crop_h & !1) as usize;
    let dw = target.out_w as usize;
    let dh = target.out_h as usize;
    let fw = full_w as usize;
    let s_h = stripe_h as usize;
    if sw == 0
        || sh == 0
        || dw == 0
        || dh == 0
        || fw == 0
        || s_h == 0
        || target.y_stride < dw * 2
        || target.uv_stride < dw * 2
        || target.y_plane.len() < dh * target.y_stride
        || target.uv_plane.len() < (dh / 2) * target.uv_stride
        || rgb10a2_bytes.len() < fw.saturating_mul(s_h).saturating_mul(4)
    {
        return;
    }

    let crop_x0 = (target.crop_x0 & !1) as usize;
    let crop_y0 = (target.crop_y0 & !1) as usize;
    if crop_x0 + sw > fw {
        return;
    }

    let sy_start = (stripe_y as usize).max(crop_y0);
    let sy_end = (stripe_y as usize + s_h).min(crop_y0 + sh);
    if sy_end <= sy_start {
        return;
    }
    let cy_start = (sy_start - crop_y0 + 1) & !1;
    let cy_end = (sy_end - crop_y0) & !1;
    if cy_end <= cy_start {
        return;
    }

    let coeffs = P010Coeffs::new(target.matrix, target.full_range, 1023.0);
    let luts = linear_oetf_luts();

    let read_px = |sx: usize, ry: usize| -> (i32, i32, i32) {
        let off = (ry * fw + sx) * 4;
        let w = u32::from_le_bytes([
            rgb10a2_bytes[off],
            rgb10a2_bytes[off + 1],
            rgb10a2_bytes[off + 2],
            rgb10a2_bytes[off + 3],
        ]);
        unpack_rgb10a2_i32(w)
    };

    let y_stride = target.y_stride;
    let uv_stride = target.uv_stride;
    let stripe_y0 = stripe_y as usize;

    match target.exif_orientation {
        6 | 8 => {
            if dw != sh || dh != sw {
                return;
            }
            let orient = target.exif_orientation;
            let (ux_start, ux_end) = if orient == 6 {
                ((sh - cy_end) / 2, (sh - cy_start) / 2)
            } else {
                (cy_start / 2, cy_end / 2)
            };
            const TILE_UV: usize = 16; // 32 destination pixels high x 32 destination pixels wide
            let y_tile_bytes = y_stride * 2 * TILE_UV;
            let uv_tile_bytes = uv_stride * TILE_UV;
            let y_active = &mut target.y_plane[..dh * y_stride];
            let uv_active = &mut target.uv_plane[..(dh / 2) * uv_stride];

            // For orient 6, patch the single deferred boundary UV column from the previous stripe
            // now that its `dx - 1` neighbor (`y = cy_start`, row 0 of this stripe) has arrived!
            if orient == 6
                && cy_start > 0
                && target.seam_cy == cy_start
                && target.seam_row_a.len() == sw
                && target.seam_row_b.len() == sw
            {
                let seam_ux = (sh - cy_start) / 2;
                let next_ry = crop_y0 + cy_start - stripe_y0;
                let next_off = (next_ry * fw + crop_x0) * 4;
                let next_bytes = &rgb10a2_bytes[next_off..next_off + sw * 4];
                for uy in 0..(dh / 2) {
                    let c0 = uy * 2;
                    let c1 = uy * 2 + 1;
                    let l0 = unpack_rgb10a2_i32(u32::from_le_bytes(next_bytes[c0 * 4..c0 * 4 + 4].try_into().unwrap()));
                    let l1 = unpack_rgb10a2_i32(u32::from_le_bytes(next_bytes[c1 * 4..c1 * 4 + 4].try_into().unwrap()));
                    let c0_px = unpack_rgb10a2_i32(target.seam_row_b[c0]);
                    let c1_px = unpack_rgb10a2_i32(target.seam_row_b[c1]);
                    let r0_px = unpack_rgb10a2_i32(target.seam_row_a[c0]);
                    let r1_px = unpack_rgb10a2_i32(target.seam_row_a[c1]);
                    let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(luts, l0, c0_px, r0_px, l1, c1_px, r1_px);
                    let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                    let ub = u_s.to_le_bytes();
                    let vb = v_s.to_le_bytes();
                    let duv = uy * uv_stride + seam_ux * 4;
                    uv_active[duv..duv + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                }
            }

            let prev_row_o8: Option<&[u32]> = if orient == 8
                && cy_start > 0
                && target.seam_cy == cy_start
                && target.seam_row_a.len() == sw
            {
                Some(target.seam_row_a.as_slice())
            } else {
                None
            };

            y_active
                .par_chunks_mut(y_tile_bytes)
                .zip(uv_active.par_chunks_mut(uv_tile_bytes))
                .enumerate()
                .for_each(|(tile_y, (y_strip, uv_strip))| {
                    let uy_base = tile_y * TILE_UV;
                    let strip_uv_rows = uv_strip.len() / uv_stride;
                    let strip_dy_px = strip_uv_rows * 2; // <= 32
                    let mut tile_u32 = [[0u32; 32]; 33]; // +1 neighbor row for cosited [1,2,1]/4
                    let mut y_buf0 = [0u8; 64];
                    let mut y_buf1 = [0u8; 64];
                    let mut uv_buf = [0u8; 64];

                    let mut ux_base = ux_start;
                    while ux_base < ux_end {
                        let ux_blk_end = (ux_base + TILE_UV).min(ux_end);
                        let blk_uv = ux_blk_end - ux_base;
                        let blk_dx_px = blk_uv * 2; // <= 32

                        let sx_min = if orient == 6 {
                            crop_x0 + uy_base * 2
                        } else {
                            crop_x0 + sw - uy_base * 2 - strip_dy_px
                        };
                        let ry_min = if orient == 6 {
                            crop_y0 + sh - ux_blk_end * 2 - stripe_y0
                        } else {
                            crop_y0 + ux_base * 2 - stripe_y0
                        };
                        // Load 1 neighbor row on the `dx - 1` side (using seam cache for orient 8 at ry_min == 0!)
                        let use_cached_o8 = orient == 8 && ux_base > 0 && ry_min == 0 && prev_row_o8.is_some();
                        let (load_ry_start, load_rows, row_base_off) = if orient == 6 {
                            let extra_hi = usize::from(
                                ux_base > 0 && ry_min + blk_dx_px < s_h && ry_min + blk_dx_px + stripe_y0 < crop_y0 + sh,
                            );
                            (ry_min, blk_dx_px + extra_hi, 0usize)
                        } else if use_cached_o8 {
                            (0usize, blk_dx_px, 1usize)
                        } else {
                            let extra_lo = usize::from(
                                ux_base > 0 && ry_min > 0 && ry_min + stripe_y0 > crop_y0,
                            );
                            (ry_min - extra_lo, blk_dx_px + extra_lo, extra_lo)
                        };
                        if use_cached_o8 {
                            let cached = prev_row_o8.unwrap();
                            let local_sx = sx_min - crop_x0;
                            tile_u32[0][..strip_dy_px].copy_from_slice(&cached[local_sx..local_sx + strip_dy_px]);
                            for r_i in 0..load_rows {
                                let row_off = ((load_ry_start + r_i) * fw + sx_min) * 4;
                                let row_bytes = &rgb10a2_bytes[row_off..row_off + strip_dy_px * 4];
                                for (c_i, ch) in row_bytes.chunks_exact(4).enumerate() {
                                    tile_u32[r_i + 1][c_i] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                }
                            }
                        } else {
                            for r_i in 0..load_rows {
                                let row_off = ((load_ry_start + r_i) * fw + sx_min) * 4;
                                let row_bytes = &rgb10a2_bytes[row_off..row_off + strip_dy_px * 4];
                                for (c_i, ch) in row_bytes.chunks_exact(4).enumerate() {
                                    tile_u32[r_i][c_i] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                }
                            }
                        }

                        for local_uy in 0..strip_uv_rows {
                            let (c0, c1) = if orient == 6 {
                                (local_uy * 2, local_uy * 2 + 1)
                            } else {
                                (strip_dy_px - 1 - local_uy * 2, strip_dy_px - 2 - local_uy * 2)
                            };
                            for k in 0..blk_uv {
                                let (rm_i, r0_i, r1_i) = if orient == 6 {
                                    let r0 = blk_dx_px - 1 - k * 2;
                                    let r1 = blk_dx_px - 2 - k * 2;
                                    let rm = if r0 + 1 < load_rows { r0 + 1 } else { r0 };
                                    (rm, r0, r1)
                                } else {
                                    let r0 = row_base_off + k * 2;
                                    let r1 = row_base_off + k * 2 + 1;
                                    let rm = r0.saturating_sub(1);
                                    (rm, r0, r1)
                                };
                                let l0 = unpack_rgb10a2_i32(tile_u32[rm_i][c0]);
                                let (r00, g00, b00) = unpack_rgb10a2_i32(tile_u32[r0_i][c0]);
                                let (r01, g01, b01) = unpack_rgb10a2_i32(tile_u32[r1_i][c0]);
                                let l1 = unpack_rgb10a2_i32(tile_u32[rm_i][c1]);
                                let (r10, g10, b10) = unpack_rgb10a2_i32(tile_u32[r0_i][c1]);
                                let (r11, g11, b11) = unpack_rgb10a2_i32(tile_u32[r1_i][c1]);

                                let a0 = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                                let b0 = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                                y_buf0[k * 4..k * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                                let a1 = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                                let b1 = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                                y_buf1[k * 4..k * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                                let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(
                                    luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                                );
                                let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                                let ub = u_s.to_le_bytes();
                                let vb = v_s.to_le_bytes();
                                uv_buf[k * 4..k * 4 + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                            }
                            let n_bytes = blk_uv * 4;
                            let y0_off = (local_uy * 2) * y_stride + ux_base * 4;
                            let y1_off = y0_off + y_stride;
                            let uv_off = local_uy * uv_stride + ux_base * 4;
                            y_strip[y0_off..y0_off + n_bytes].copy_from_slice(&y_buf0[..n_bytes]);
                            y_strip[y1_off..y1_off + n_bytes].copy_from_slice(&y_buf1[..n_bytes]);
                            uv_strip[uv_off..uv_off + n_bytes].copy_from_slice(&uv_buf[..n_bytes]);
                        }
                        ux_base += TILE_UV;
                    }
                });

            // Save trailing boundary row(s) of this stripe for the next stripe's exact cosited seam!
            if cy_end < sh && cy_end >= 2 {
                let copy_row = |src_ry: usize, dst: &mut Vec<u32>| {
                    dst.resize(sw, 0);
                    let row_off = (src_ry * fw + crop_x0) * 4;
                    let row_bytes = &rgb10a2_bytes[row_off..row_off + sw * 4];
                    for (dst_slot, ch) in dst.iter_mut().zip(row_bytes.chunks_exact(4)) {
                        *dst_slot = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                };
                if orient == 8 {
                    copy_row(crop_y0 + cy_end - 1 - stripe_y0, &mut target.seam_row_a);
                } else {
                    copy_row(crop_y0 + cy_end - 2 - stripe_y0, &mut target.seam_row_a);
                    copy_row(crop_y0 + cy_end - 1 - stripe_y0, &mut target.seam_row_b);
                }
                target.seam_cy = cy_end;
            }
        }
        3 => {
            if dw != sw || dh != sh {
                return;
            }
            let dy_start = sh - cy_end;
            let dy_end = sh - cy_start;
            let half_dw = dw / 2;
            let y_band = &mut target.y_plane[dy_start * y_stride..dy_end * y_stride];
            let uv_band = &mut target.uv_plane[(dy_start / 2) * uv_stride..(dy_end / 2) * uv_stride];
            y_band
                .par_chunks_mut(y_stride * 2)
                .zip(uv_band.par_chunks_mut(uv_stride))
                .enumerate()
                .for_each(|(local_uy, (y_rows, uv_row))| {
                    let dy0 = dy_start + local_uy * 2;
                    let cy0 = sh - 1 - dy0;
                    let ry0 = crop_y0 + cy0 - stripe_y0;
                    let ry1 = ry0 - 1;
                    let (y_row0, y_row1) = y_rows.split_at_mut(y_stride);
                    for ux in 0..half_dw {
                        let dx0 = ux * 2;
                        let dx_m = dx0.saturating_sub(1);
                        let sx_m = crop_x0 + sw - 1 - dx_m;
                        let sx0 = crop_x0 + sw - 1 - dx0;
                        let sx1 = sx0 - 1;
                        let l0 = read_px(sx_m, ry0);
                        let (r00, g00, b00) = read_px(sx0, ry0);
                        let (r01, g01, b01) = read_px(sx1, ry0);
                        let l1 = read_px(sx_m, ry1);
                        let (r10, g10, b10) = read_px(sx0, ry1);
                        let (r11, g11, b11) = read_px(sx1, ry1);

                        let a0 = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                        let b0 = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                        y_row0[ux * 4..ux * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                        let a1 = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                        let b1 = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                        y_row1[ux * 4..ux * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                        let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(
                            luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                        );
                        let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                        let ub = u_s.to_le_bytes();
                        let vb = v_s.to_le_bytes();
                        uv_row[ux * 4..ux * 4 + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                    }
                });
        }
        _ => {
            if dw != sw || dh != sh {
                return;
            }
            let dy_start = cy_start;
            let dy_end = cy_end;
            let half_dw = dw / 2;
            let y_band = &mut target.y_plane[dy_start * y_stride..dy_end * y_stride];
            let uv_band = &mut target.uv_plane[(dy_start / 2) * uv_stride..(dy_end / 2) * uv_stride];
            y_band
                .par_chunks_mut(y_stride * 2)
                .zip(uv_band.par_chunks_mut(uv_stride))
                .enumerate()
                .for_each(|(local_uy, (y_rows, uv_row))| {
                    let dy0 = dy_start + local_uy * 2;
                    let ry0 = crop_y0 + dy0 - stripe_y0;
                    let ry1 = ry0 + 1;
                    let (y_row0, y_row1) = y_rows.split_at_mut(y_stride);
                    for ux in 0..half_dw {
                        let sx0 = crop_x0 + ux * 2;
                        let sx_m = crop_x0 + (ux * 2).saturating_sub(1);
                        let sx1 = sx0 + 1;
                        let l0 = read_px(sx_m, ry0);
                        let (r00, g00, b00) = read_px(sx0, ry0);
                        let (r01, g01, b01) = read_px(sx1, ry0);
                        let l1 = read_px(sx_m, ry1);
                        let (r10, g10, b10) = read_px(sx0, ry1);
                        let (r11, g11, b11) = read_px(sx1, ry1);

                        let a0 = coeffs.y10_shifted(r00, g00, b00).to_le_bytes();
                        let b0 = coeffs.y10_shifted(r01, g01, b01).to_le_bytes();
                        y_row0[ux * 4..ux * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                        let a1 = coeffs.y10_shifted(r10, g10, b10).to_le_bytes();
                        let b1 = coeffs.y10_shifted(r11, g11, b11).to_le_bytes();
                        y_row1[ux * 4..ux * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                        let (r_avg, g_avg, b_avg) = filter_chroma_linear_10(
                            luts, l0, (r00, g00, b00), (r01, g01, b01), l1, (r10, g10, b10), (r11, g11, b11),
                        );
                        let (u_s, v_s) = coeffs.uv10_shifted(r_avg, g_avg, b_avg);
                        let ub = u_s.to_le_bytes();
                        let vb = v_s.to_le_bytes();
                        uv_row[ux * 4..ux * 4 + 4].copy_from_slice(&[ub[0], ub[1], vb[0], vb[1]]);
                    }
                });
        }
    }
}

/// Fast-path strictly monochrome (`R10 == G10 == B10`) striped `RGB10A2 -> P010` packer:
/// bypasses RGB->YUV matrix multiplication and linear-light cosited chroma filtering, writing
/// exact `Y10 = 64 + round(876 * q10 / 1023)` (or full-range `q10`) and strictly neutral
/// `U10 = V10 = 512` (`0x8000` shifted) across all 4 physical rotations (`orient 1/3/6/8`).
/// Caller contract: stripes must be even-aligned (`stripe_y % 2 == 0` and intermediate
/// `stripe_h % 2 == 0`, matching `run_striped_compute_sink`) so 4:2:0 rows never straddle boundaries.
pub fn pack_mono_rgb10a2_stripe_into_p010(
    rgb10a2_bytes: &[u8],
    full_w: u32,
    stripe_y: u32,
    stripe_h: u32,
    target: &mut P010PlaneTarget<'_>,
) {
    let sw = (target.crop_w & !1) as usize;
    let sh = (target.crop_h & !1) as usize;
    let dw = target.out_w as usize;
    let dh = target.out_h as usize;
    let fw = full_w as usize;
    let s_h = stripe_h as usize;
    if sw == 0
        || sh == 0
        || dw == 0
        || dh == 0
        || fw == 0
        || s_h == 0
        || target.y_stride < dw * 2
        || target.uv_stride < dw * 2
        || target.y_plane.len() < dh * target.y_stride
        || target.uv_plane.len() < (dh / 2) * target.uv_stride
        || rgb10a2_bytes.len() < fw.saturating_mul(s_h).saturating_mul(4)
    {
        return;
    }
    let crop_x0 = (target.crop_x0 & !1) as usize;
    let crop_y0 = (target.crop_y0 & !1) as usize;
    if crop_x0 + sw > fw {
        return;
    }
    let sy_start = (stripe_y as usize).max(crop_y0);
    let sy_end = (stripe_y as usize + s_h).min(crop_y0 + sh);
    if sy_end <= sy_start {
        return;
    }
    let cy_start = (sy_start - crop_y0 + 1) & !1;
    let cy_end = (sy_end - crop_y0) & !1;
    if cy_end <= cy_start {
        return;
    }

    let mut y_lut = [0u16; 1024];
    for (q, slot) in y_lut.iter_mut().enumerate() {
        let y10 = if target.full_range {
            q as u16
        } else {
            (64 + ((876 * q + 511) / 1023)) as u16
        };
        *slot = y10 << 6;
    }
    const NEUTRAL_UV: [u8; 4] = [0x00, 0x80, 0x00, 0x80]; // (512u16 << 6).to_le_bytes() x2

    let read_q10 = |sx: usize, ry: usize| -> usize {
        let off = (ry * fw + sx) * 4;
        let w = u32::from_le_bytes([
            rgb10a2_bytes[off],
            rgb10a2_bytes[off + 1],
            rgb10a2_bytes[off + 2],
            rgb10a2_bytes[off + 3],
        ]);
        (w & 0x3FF) as usize
    };

    let y_stride = target.y_stride;
    let uv_stride = target.uv_stride;
    let stripe_y0 = stripe_y as usize;

    match target.exif_orientation {
        6 | 8 => {
            if dw != sh || dh != sw {
                return;
            }
            let orient = target.exif_orientation;
            let (ux_start, ux_end) = if orient == 6 {
                ((sh - cy_end) / 2, (sh - cy_start) / 2)
            } else {
                (cy_start / 2, cy_end / 2)
            };
            const TILE_UV: usize = 16;
            let y_tile_bytes = y_stride * 2 * TILE_UV;
            let uv_tile_bytes = uv_stride * TILE_UV;
            let y_active = &mut target.y_plane[..dh * y_stride];
            let uv_active = &mut target.uv_plane[..(dh / 2) * uv_stride];
            y_active
                .par_chunks_mut(y_tile_bytes)
                .zip(uv_active.par_chunks_mut(uv_tile_bytes))
                .enumerate()
                .for_each(|(ty, (y_strip, uv_strip))| {
                    let uy0 = ty * TILE_UV;
                    let uy_count = ((dh / 2) - uy0).min(TILE_UV);
                    for luy in 0..uy_count {
                        let uy = uy0 + luy;
                        let dy0 = uy * 2;
                        let y0_row_off = luy * 2 * y_stride;
                        let y1_row_off = (luy * 2 + 1) * y_stride;
                        let uv_row_off = luy * uv_stride;
                        for ux in ux_start..ux_end {
                            let dx0 = ux * 2;
                            let (q00, q01, q10, q11) = if orient == 6 {
                                // dst(dx, dy) = src(dy, sh - 1 - dx)
                                let ry0 = crop_y0 + (sh - 1 - dx0) - stripe_y0;
                                let ry1 = ry0 - 1;
                                let sx0 = crop_x0 + dy0;
                                let sx1 = sx0 + 1;
                                (
                                    read_q10(sx0, ry0),
                                    read_q10(sx0, ry1),
                                    read_q10(sx1, ry0),
                                    read_q10(sx1, ry1),
                                )
                            } else {
                                // dst(dx, dy) = src(sw - 1 - dy, dx)
                                let ry0 = crop_y0 + dx0 - stripe_y0;
                                let ry1 = ry0 + 1;
                                let sx0 = crop_x0 + sw - 1 - dy0;
                                let sx1 = sx0 - 1;
                                (
                                    read_q10(sx0, ry0),
                                    read_q10(sx0, ry1),
                                    read_q10(sx1, ry0),
                                    read_q10(sx1, ry1),
                                )
                            };
                            let a0 = y_lut[q00].to_le_bytes();
                            let b0 = y_lut[q01].to_le_bytes();
                            let d0 = y0_row_off + ux * 4;
                            y_strip[d0..d0 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                            let a1 = y_lut[q10].to_le_bytes();
                            let b1 = y_lut[q11].to_le_bytes();
                            let d1 = y1_row_off + ux * 4;
                            y_strip[d1..d1 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                            let duv = uv_row_off + ux * 4;
                            uv_strip[duv..duv + 4].copy_from_slice(&NEUTRAL_UV);
                        }
                    }
                });
        }
        3 => {
            if dw != sw || dh != sh {
                return;
            }
            let dy_start = sh - cy_end;
            let dy_end = sh - cy_start;
            let half_dw = dw / 2;
            let y_band = &mut target.y_plane[dy_start * y_stride..dy_end * y_stride];
            let uv_band = &mut target.uv_plane[(dy_start / 2) * uv_stride..(dy_end / 2) * uv_stride];
            y_band
                .par_chunks_mut(y_stride * 2)
                .zip(uv_band.par_chunks_mut(uv_stride))
                .enumerate()
                .for_each(|(local_uy, (y_rows, uv_row))| {
                    let dy0 = dy_start + local_uy * 2;
                    let cy0 = sh - 1 - dy0;
                    let ry0 = crop_y0 + cy0 - stripe_y0;
                    let ry1 = ry0 - 1;
                    let (y_row0, y_row1) = y_rows.split_at_mut(y_stride);
                    for ux in 0..half_dw {
                        let sx0 = crop_x0 + sw - 1 - ux * 2;
                        let sx1 = sx0 - 1;
                        let a0 = y_lut[read_q10(sx0, ry0)].to_le_bytes();
                        let b0 = y_lut[read_q10(sx1, ry0)].to_le_bytes();
                        y_row0[ux * 4..ux * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                        let a1 = y_lut[read_q10(sx0, ry1)].to_le_bytes();
                        let b1 = y_lut[read_q10(sx1, ry1)].to_le_bytes();
                        y_row1[ux * 4..ux * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                        uv_row[ux * 4..ux * 4 + 4].copy_from_slice(&NEUTRAL_UV);
                    }
                });
        }
        _ => {
            if dw != sw || dh != sh {
                return;
            }
            let dy_start = cy_start;
            let dy_end = cy_end;
            let half_dw = dw / 2;
            let y_band = &mut target.y_plane[dy_start * y_stride..dy_end * y_stride];
            let uv_band = &mut target.uv_plane[(dy_start / 2) * uv_stride..(dy_end / 2) * uv_stride];
            y_band
                .par_chunks_mut(y_stride * 2)
                .zip(uv_band.par_chunks_mut(uv_stride))
                .enumerate()
                .for_each(|(local_uy, (y_rows, uv_row))| {
                    let dy0 = dy_start + local_uy * 2;
                    let ry0 = crop_y0 + dy0 - stripe_y0;
                    let ry1 = ry0 + 1;
                    let (y_row0, y_row1) = y_rows.split_at_mut(y_stride);
                    for ux in 0..half_dw {
                        let sx0 = crop_x0 + ux * 2;
                        let sx1 = sx0 + 1;
                        let a0 = y_lut[read_q10(sx0, ry0)].to_le_bytes();
                        let b0 = y_lut[read_q10(sx1, ry0)].to_le_bytes();
                        y_row0[ux * 4..ux * 4 + 4].copy_from_slice(&[a0[0], a0[1], b0[0], b0[1]]);

                        let a1 = y_lut[read_q10(sx0, ry1)].to_le_bytes();
                        let b1 = y_lut[read_q10(sx1, ry1)].to_le_bytes();
                        y_row1[ux * 4..ux * 4 + 4].copy_from_slice(&[a1[0], a1[1], b1[0], b1[1]]);

                        uv_row[ux * 4..ux * 4 + 4].copy_from_slice(&NEUTRAL_UV);
                    }
                });
        }
    }
}

/// Packs true 10-bit RGB (`0..=1023` per channel, 3 `u16`s per pixel) into `P010` with zero 8-bit loss!
pub fn pack_rgb10_to_p010(
    rgb10: &[u16],
    width: u32,
    height: u32,
    matrix: YcbcrMatrix,
    full_range: bool,
) -> (Vec<u8>, u32, u32) {
    let w = (width & !1) as usize;
    let h = (height & !1) as usize;
    if w == 0 || h == 0 || rgb10.len() < (width as usize * height as usize * 3) {
        return (Vec::new(), 0, 0);
    }
    let total = (w * h + (w / 2) * (h / 2) * 2) * 2;
    let mut out = vec![0u8; total];
    let (aw, ah, _) = pack_rgb10_to_p010_into(rgb10, width, height, matrix, full_range, &mut out);
    (out, aw, ah)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p010_neutral_and_dimensions_match_spec() {
        let rgb8 = vec![128u8; 6 * 4 * 3];
        let (p010, aw, ah) = pack_rgb8_to_p010(&rgb8, 6, 4, YcbcrMatrix::Bt709, false);
        assert_eq!((aw, ah), (6, 4));
        assert_eq!(p010.len(), (6 * 4 + 3 * 2 * 2) * 2);
        let u = u16::from_le_bytes([p010[48], p010[49]]) >> 6;
        let v = u16::from_le_bytes([p010[50], p010[51]]) >> 6;
        assert!((u as i32 - 512).abs() <= 1);
        assert!((v as i32 - 512).abs() <= 1);

        let rgb10 = vec![512u16; 6 * 4 * 3];
        let (p010_hi, _, _) = pack_rgb10_to_p010(&rgb10, 6, 4, YcbcrMatrix::Bt709, true);
        let y_hi = u16::from_le_bytes([p010_hi[0], p010_hi[1]]) >> 6;
        assert!((y_hi as i32 - 512).abs() <= 1);

        // Verify saturated RGB8/RGB10 stay within <= 1 LSB of exact ITU-R BT.709 / BT.2020 f64 reference.
        for mat in [YcbcrMatrix::Bt709, YcbcrMatrix::Bt2020] {
            let lw = mat.kr_kg_kb();
            for (r, g, b) in [(255u8, 0u8, 0u8), (0, 255, 0), (0, 0, 255), (200, 130, 75)] {
                let mut rgb8_s = Vec::with_capacity(2 * 2 * 3);
                for _ in 0..4 {
                    rgb8_s.extend_from_slice(&[r, g, b]);
                }
                let (p8, _, _) = pack_rgb8_to_p010(&rgb8_s, 2, 2, mat, false);
                let y_got = (u16::from_le_bytes([p8[0], p8[1]]) >> 6) as f64;
                let u_got = (u16::from_le_bytes([p8[8], p8[9]]) >> 6) as f64;
                let v_got = (u16::from_le_bytes([p8[10], p8[11]]) >> 6) as f64;
                let y_norm = (lw[0] * r as f64 + lw[1] * g as f64 + lw[2] * b as f64) / 255.0;
                let y_exp = 64.0 + 876.0 * y_norm;
                let u_exp = 512.0 + 896.0 * ((b as f64 / 255.0) - y_norm) / (2.0 * (1.0 - lw[2]));
                let v_exp = 512.0 + 896.0 * ((r as f64 / 255.0) - y_norm) / (2.0 * (1.0 - lw[0]));
                assert!((y_got - y_exp).abs() <= 1.0, "{mat:?} rgb8 y drift: got {y_got}, exp {y_exp}");
                assert!((u_got - u_exp).abs() <= 1.0, "{mat:?} rgb8 u drift: got {u_got}, exp {u_exp}");
                assert!((v_got - v_exp).abs() <= 1.0, "{mat:?} rgb8 v drift: got {v_got}, exp {v_exp}");
            }
            for (r, g, b) in [(1023u16, 0u16, 0u16), (0, 1023, 0), (0, 0, 1023), (801, 513, 297)] {
                let mut rgb10_s = Vec::with_capacity(2 * 2 * 3);
                for _ in 0..4 {
                    rgb10_s.extend_from_slice(&[r, g, b]);
                }
                let (p10, _, _) = pack_rgb10_to_p010(&rgb10_s, 2, 2, mat, false);
                let y_got = (u16::from_le_bytes([p10[0], p10[1]]) >> 6) as f64;
                let u_got = (u16::from_le_bytes([p10[8], p10[9]]) >> 6) as f64;
                let v_got = (u16::from_le_bytes([p10[10], p10[11]]) >> 6) as f64;
                let y_norm = (lw[0] * r as f64 + lw[1] * g as f64 + lw[2] * b as f64) / 1023.0;
                let y_exp = 64.0 + 876.0 * y_norm;
                let u_exp = 512.0 + 896.0 * ((b as f64 / 1023.0) - y_norm) / (2.0 * (1.0 - lw[2]));
                let v_exp = 512.0 + 896.0 * ((r as f64 / 1023.0) - y_norm) / (2.0 * (1.0 - lw[0]));
                assert!((y_got - y_exp).abs() <= 1.0, "{mat:?} rgb10 y drift: got {y_got}, exp {y_exp}");
                assert!((u_got - u_exp).abs() <= 1.0, "{mat:?} rgb10 u drift: got {u_got}, exp {u_exp}");
                assert!((v_got - v_exp).abs() <= 1.0, "{mat:?} rgb10 v drift: got {v_got}, exp {v_exp}");
            }
        }
    }

    #[test]
    fn p010_oriented_physical_rotations_match_exact_geometry_and_chroma() {
        for (w, h) in [(7u32, 5u32), (74u32, 50u32)] {
            let sw = (w & !1) as usize;
            let sh = (h & !1) as usize;
            let mut rgb10 = vec![0u16; (w as usize) * (h as usize) * 3];
            for sy in 0..h as usize {
                for sx in 0..w as usize {
                    let off = (sy * w as usize + sx) * 3;
                    rgb10[off] = ((sx * 13 + sy * 3) % 900 + 60) as u16;
                    rgb10[off + 1] = ((sy * 17 + sx * 5) % 900 + 60) as u16;
                    rgb10[off + 2] = (((sx + sy * 2) * 11) % 900 + 60) as u16;
                }
            }

            for orient in [1u16, 6u16, 3u16, 8u16] {
                let (exp_dw, exp_dh) = if orient == 6 || orient == 8 { (sh, sw) } else { (sw, sh) };
                let mut rot_rgb10 = vec![0u16; exp_dw * exp_dh * 3];
                for dy in 0..exp_dh {
                    for dx in 0..exp_dw {
                        let (sx, sy) = match orient {
                            6 => (dy, sh - 1 - dx),
                            3 => (sw - 1 - dx, sh - 1 - dy),
                            8 => (sw - 1 - dy, dx),
                            _ => (dx, dy),
                        };
                        let s_off = (sy * w as usize + sx) * 3;
                        let d_off = (dy * exp_dw + dx) * 3;
                        rot_rgb10[d_off..d_off + 3].copy_from_slice(&rgb10[s_off..s_off + 3]);
                    }
                }
                let expected_bytes = (exp_dw * exp_dh + (exp_dw / 2) * (exp_dh / 2) * 2) * 2;
                let mut ref_p010 = vec![0u8; expected_bytes];
                let (rw, rh, rn) = pack_rgb10_to_p010_into(
                    &rot_rgb10, exp_dw as u32, exp_dh as u32, YcbcrMatrix::Bt709, false, &mut ref_p010,
                );
                let mut got_p010 = vec![0u8; expected_bytes];
                let (gw, gh, gn) = pack_rgb10_to_p010_into_oriented(
                    &rgb10, w, h, orient, YcbcrMatrix::Bt709, false, &mut got_p010,
                );
                assert_eq!((gw, gh, gn), (rw, rh, rn), "dim/len mismatch for {w}x{h} orient={orient}");
                assert_eq!(got_p010, ref_p010, "bit-exact P010 mismatch for {w}x{h} orient={orient}");
            }
        }
    }

    #[test]
    fn p010_fused_striped_rgb10a2_matches_oracle_across_rotations_crop_and_stride() {
        let (w, h) = (96u32, 80u32);
        let mut rgb10 = vec![0u16; (w as usize) * (h as usize) * 3];
        let mut rgb10a2_full = vec![0u8; (w as usize) * (h as usize) * 4];
        for sy in 0..h as usize {
            for sx in 0..w as usize {
                let r = ((sx * 19 + sy * 7) % 950 + 30) as u16;
                let g = ((sy * 23 + sx * 11) % 950 + 30) as u16;
                let b = (((sx * 3 + sy * 5) * 13) % 950 + 30) as u16;
                let o3 = (sy * w as usize + sx) * 3;
                rgb10[o3] = r;
                rgb10[o3 + 1] = g;
                rgb10[o3 + 2] = b;
                let packed = (r as u32) | ((g as u32) << 10) | ((b as u32) << 20) | (3u32 << 30);
                let o4 = (sy * w as usize + sx) * 4;
                rgb10a2_full[o4..o4 + 4].copy_from_slice(&packed.to_le_bytes());
            }
        }

        for zoom in [1.0f32, 1.45f32] {
            let (cx0, cy0, cw, ch) = compute_heic_crop_rect(w, h, zoom);
            let mut cropped_rgb10 = vec![0u16; (cw as usize) * (ch as usize) * 3];
            for r in 0..ch as usize {
                let s = ((cy0 as usize + r) * w as usize + cx0 as usize) * 3;
                let d = r * cw as usize * 3;
                cropped_rgb10[d..d + cw as usize * 3].copy_from_slice(&rgb10[s..s + cw as usize * 3]);
            }
            for orient in [1u16, 3u16, 6u16, 8u16] {
                let (dw, dh) = if orient == 6 || orient == 8 { (ch, cw) } else { (cw, ch) };
                let tight_y = (dw * dh * 2) as usize;
                let tight_uv = ((dw / 2) * (dh / 2) * 4) as usize;
                let mut oracle = vec![0u8; tight_y + tight_uv];
                let (ow, oh, on) = pack_rgb10_to_p010_into_oriented(
                    &cropped_rgb10, cw, ch, orient, YcbcrMatrix::Bt709, false, &mut oracle,
                );
                assert_eq!((ow, oh, on), (dw, dh, tight_y + tight_uv));

                let y_stride = (dw as usize) * 2 + 64;
                let uv_stride = (dw as usize) * 2 + 128;
                let slice_h = (dh as usize) + 16;
                let mut y_buf = vec![0xAAu8; slice_h * y_stride];
                let mut uv_buf = vec![0x55u8; (dh as usize / 2) * uv_stride];
                let mut target = P010PlaneTarget {
                    y_plane: &mut y_buf,
                    y_stride,
                    uv_plane: &mut uv_buf,
                    uv_stride,
                    out_w: dw,
                    out_h: dh,
                    exif_orientation: orient,
                    crop_x0: cx0,
                    crop_y0: cy0,
                    crop_w: cw,
                    crop_h: ch,
                    matrix: YcbcrMatrix::Bt709,
                    full_range: false,
                    seam_cy: 0,
                    seam_row_a: Vec::new(),
                    seam_row_b: Vec::new(),
                };
                let mut sy = 0u32;
                while sy < h {
                    let sh = (h - sy).min(16);
                    let start = (sy as usize) * (w as usize) * 4;
                    let end = ((sy + sh) as usize) * (w as usize) * 4;
                    pack_rgb10a2_stripe_into_p010(&rgb10a2_full[start..end], w, sy, sh, &mut target);
                    sy += sh;
                }
                for y in 0..dh as usize {
                    let row_got = &y_buf[y * y_stride..y * y_stride + (dw as usize) * 2];
                    let row_exp = &oracle[y * (dw as usize) * 2..(y + 1) * (dw as usize) * 2];
                    assert_eq!(row_got, row_exp, "Y row {y} mismatch (zoom={zoom} orient={orient})");
                }
                for uy in 0..(dh as usize / 2) {
                    let row_got = &uv_buf[uy * uv_stride..uy * uv_stride + (dw as usize) * 2];
                    let row_exp = &oracle[tight_y + uy * (dw as usize) * 2..tight_y + (uy + 1) * (dw as usize) * 2];
                    assert_eq!(
                        row_got, row_exp,
                        "UV full-frame bit-exact mismatch uy={uy} (zoom={zoom} orient={orient})"
                    );
                }
            }
        }
    }

    #[test]
    fn p010_linear_cosited_121_chroma_avoids_gamma_fringe_and_half_pixel_shift() {
        // Vertical sharp red-on-black step at x = 2:
        // x=0,1 are pure black (0,0,0), x=2,3 are pure red (1023,0,0).
        // For chroma sample ux=1 (centered at x=2):
        //   - naive 2x2 sRGB average of (x=2, x=3) would treat x=2..3 as 100% red (shifted +0.5 px right!).
        //   - cosited [1,2,1]/4 in linear light blends 0.25*lin(0) + 0.50*lin(1) + 0.25*lin(1) = 0.75 linear,
        //     which in sRGB OETF is ~0.881 -> 901/1023 (brighter & physically exact vs naive sRGB 0.75 -> 767).
        let (w, h) = (6u32, 2u32);
        let mut rgb10 = vec![0u16; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 2..w as usize {
                rgb10[(y * w as usize + x) * 3] = 1023;
            }
        }
        let (p010, aw, ah) = pack_rgb10_to_p010(&rgb10, w, h, YcbcrMatrix::Bt709, false);
        assert_eq!((aw, ah), (6, 2));
        let uv_off = (w * h * 2) as usize;
        // ux=1 (col 2, right on the edge): cosited [1,2,1]/4 gives 0.75 linear R
        let v_edge = (u16::from_le_bytes([p010[uv_off + 6], p010[uv_off + 7]]) >> 6) as f64;
        let r_lin_75_oetf = 1.055 * 0.75_f64.powf(1.0 / 2.4) - 0.055; // ~0.8808
        let lw = YcbcrMatrix::Bt709.kr_kg_kb();
        let y_lin = lw[0] * r_lin_75_oetf;
        let v_exp = 512.0 + 896.0 * (r_lin_75_oetf - y_lin) / (2.0 * (1.0 - lw[0]));
        assert!(
            (v_edge - v_exp).abs() <= 2.0,
            "cosited linear [1,2,1]/4 edge V mismatch: got {v_edge}, expected {v_exp:.2}"
        );
        // ux=0 (col 0, black side): taps are [x=0(black), x=0(black), x=1(black)] -> neutral 512
        let v_black = (u16::from_le_bytes([p010[uv_off + 2], p010[uv_off + 3]]) >> 6) as i32;
        assert!((v_black - 512).abs() <= 1, "black side should remain neutral, got {v_black}");
        // ux=2 (col 4, interior red): taps are [x=3, x=4, x=5] all pure red -> matches saturated V
        let v_red = (u16::from_le_bytes([p010[uv_off + 10], p010[uv_off + 11]]) >> 6) as f64;
        let v_red_exp = 512.0 + 896.0 * (1.0 - lw[0]) / (2.0 * (1.0 - lw[0])); // 960
        assert!((v_red - v_red_exp).abs() <= 1.0, "interior red V mismatch: got {v_red}, exp {v_red_exp}");
    }

    #[test]
    fn v160_p010_integer_oetf_lut_matches_f32_across_all_65536_codes() {
        let luts = linear_oetf_luts();
        let mut max_err = 0i32;
        for q in 0..=65535u32 {
            let x = q as f32 * (1.0 / 65535.0);
            let ref_oetf = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            let ref_10 = (ref_oetf * 1023.0 + 0.5).floor().clamp(0.0, 1023.0) as i32;
            let got_10 = lin_u16_to_oetf_10(luts, q);
            max_err = max_err.max((got_10 - ref_10).abs());
        }
        assert!(
            max_err <= 1,
            "P010 Q16 integer 2-level OETF LUT exceeded 1 LSB @ 10-bit: max_err={max_err}"
        );
    }
}
