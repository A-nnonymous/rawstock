#![forbid(unsafe_code)]
//! First-principles physical film optical FX (`film_fx.rs`).
//!
//! Strictly opt-in and self-describing: only runs when the active `.cube` LUT declares
//! `# rawstock_film_fx: halation=<f> grain=<f>` AND `DevelopRecipe::enable_film_fx == true`.
//! - **Scene-Linear Anti-Halation Scatter**: dual-scale separable Gaussian scatter on the
//!   `64×48` scene-linear RGB grid (zero GPU stripe seams, packed into the upper half of
//!   `@binding(6) ltm_grid_buf` at offset `LTM_LEN = 6144` so `pass2_bgl` stays at 5 storage bindings).
//! - **Resolution-Normalized Organic ISO 800 Dye-Cloud Grain**: deterministic uint32 lattice
//!   hash (exact CPU/GPU/FP16 parity) applied in post-LUT Display P3 OETF space right before
//!   TPDF dither and after UltraHDR `sdr_fin_lin` capture so the `4×4` GainMap stays grain-free.

use crate::adrc::{eval_adrc_lut, AdrcFit, RawSceneStats, LTM_LEN};
use crate::ccm::{mat3_vec, DISPLAY_P3_TO_SRGB_LINEAR};
use crate::drt::lum_weights;
use cam_core::OutputColorSpace;

pub const HALATION_W: usize = 64;
pub const HALATION_H: usize = 48;
pub const HALATION_LEN: usize = HALATION_W * HALATION_H; // 3,072 RGB cells
pub const HALATION_PACKED_OFFSET: usize = LTM_LEN; // 6,144 vec2<f32> entries (48 KiB LTM)
pub const HALATION_PACKED_TOTAL_PAIRS: usize = LTM_LEN + HALATION_LEN * 2; // 12,288 vec2<f32> (96 KiB)

const HALATION_THRESH_R: f32 = 0.88;
const HALATION_THRESH_Y: f32 = 0.92;
const GRAIN_AMP_SCALE: f32 = 0.048;

const GAUSS_5: [f32; 5] = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];

#[inline]
fn soft_excess(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        0.0
    } else {
        x / (1.0 + 0.15 * x)
    }
}

#[inline]
fn soft_cap(v: f32) -> f32 {
    if v <= 0.0 || !v.is_finite() {
        0.0
    } else {
        v / (1.0 + 3.5 * v)
    }
}

fn blur_h(src: &[f32], dst: &mut [f32], dilation: usize) {
    let w = HALATION_W as isize;
    let d = dilation as isize;
    for y in 0..HALATION_H {
        let row = y * HALATION_W;
        for x in 0..HALATION_W {
            let mut acc = 0.0f32;
            for (k, &wt) in GAUSS_5.iter().enumerate() {
                let xx = (x as isize + (k as isize - 2) * d).clamp(0, w - 1) as usize;
                acc += wt * src[row + xx];
            }
            dst[row + x] = acc;
        }
    }
}

fn blur_v(src: &[f32], dst: &mut [f32], dilation: usize) {
    let h = HALATION_H as isize;
    let d = dilation as isize;
    for y in 0..HALATION_H {
        for x in 0..HALATION_W {
            let mut acc = 0.0f32;
            for (k, &wt) in GAUSS_5.iter().enumerate() {
                let yy = (y as isize + (k as isize - 2) * d).clamp(0, h - 1) as usize;
                acc += wt * src[yy * HALATION_W + x];
            }
            dst[y * HALATION_W + x] = acc;
        }
    }
}

fn separable_blur(buf: &mut [f32], tmp: &mut [f32], dilation: usize) {
    blur_h(buf, tmp, dilation);
    blur_v(tmp, buf, dilation);
}

/// Builds a full-frame `64×48` scene-linear anti-halation scatter field matching Pass 2's
/// `exposed_adrc` space (`M_sync` -> `extra_ev_gain` -> global ADRC curve -> working space).
/// Returns `None` when `halation_strength <= 1e-4` or `raw_stats` lacks `rgb_grid_64x48`.
pub fn build_film_halation_grid_64x48(
    raw_stats: Option<&RawSceneStats>,
    m_sync_p3: Option<[[f32; 3]; 3]>,
    adrc_fit: &AdrcFit,
    extra_ev_gain: f32,
    halation_strength: f32,
    output_space: OutputColorSpace,
) -> Option<Vec<[f32; 3]>> {
    if !halation_strength.is_finite() || halation_strength <= 1e-4 {
        return None;
    }
    let stats = raw_stats?;
    let src_grid = if stats.peak_grid_64x48.len() == HALATION_LEN {
        &stats.peak_grid_64x48
    } else {
        &stats.rgb_grid_64x48
    };
    if src_grid.len() != HALATION_LEN {
        return None;
    }
    let hs = halation_strength.clamp(0.0, 1.0);
    let ev_g = if extra_ev_gain.is_finite() && extra_ev_gain > 0.0 {
        extra_ev_gain
    } else {
        1.0
    };
    let lw_p3 = lum_weights(OutputColorSpace::DisplayP3);
    let lw_out = lum_weights(output_space);
    let m64 = m_sync_p3.map(|m| {
        [
            [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
            [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
            [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
        ]
    });
    let p3_to_srgb = DISPLAY_P3_TO_SRGB_LINEAR;

    let mut inner = vec![0.0f32; HALATION_LEN];
    let mut outer = vec![0.0f32; HALATION_LEN];
    let mut tmp = vec![0.0f32; HALATION_LEN];

    for (i, &cell) in src_grid.iter().enumerate() {
        let mut p = if let Some(m) = m64 {
            let v = mat3_vec(m, [cell[0] as f64, cell[1] as f64, cell[2] as f64]);
            [(v[0] as f32).max(0.0), (v[1] as f32).max(0.0), (v[2] as f32).max(0.0)]
        } else {
            [cell[0].max(0.0), cell[1].max(0.0), cell[2].max(0.0)]
        };
        p = [p[0] * ev_g, p[1] * ev_g, p[2] * ev_g];
        if adrc_fit.applied {
            let y_in = (lw_p3[0] * p[0] + lw_p3[1] * p[1] + lw_p3[2] * p[2]).max(0.0);
            let max_c = p[0].max(p[1]).max(p[2]).max(0.0);
            let y_ref = 0.85 * y_in + 0.15 * max_c;
            let sc = if y_ref <= 0.000244140625 {
                (adrc_fit.adrc_lut[0] * 4096.0).max(0.0)
            } else {
                eval_adrc_lut(y_ref, &adrc_fit.adrc_lut) / y_ref
            };
            p = [p[0] * sc, p[1] * sc, p[2] * sc];
        }
        let c_out = if output_space == OutputColorSpace::Srgb {
            let s = mat3_vec(p3_to_srgb, [p[0] as f64, p[1] as f64, p[2] as f64]);
            [(s[0] as f32).max(0.0), (s[1] as f32).max(0.0), (s[2] as f32).max(0.0)]
        } else {
            p
        };
        let y_out = (lw_out[0] * c_out[0] + lw_out[1] * c_out[1] + lw_out[2] * c_out[2]).max(0.0);
        let e_r = soft_excess(c_out[0] - HALATION_THRESH_R);
        let e_y = soft_excess(y_out - HALATION_THRESH_Y);
        inner[i] = 0.50 * e_y + 0.50 * e_r;
        outer[i] = 0.75 * e_r + 0.25 * e_y;
    }

    // Early exit when no specular highlight exceeds threshold (`<= 0.85` R and `<= 0.90` Y).
    let mut any_pos = false;
    for i in 0..HALATION_LEN {
        if inner[i] > 0.0 || outer[i] > 0.0 {
            any_pos = true;
            break;
        }
    }
    if !any_pos {
        return Some(vec![[0.0; 3]; HALATION_LEN]);
    }

    // Tight warm-ivory inner scatter (~sigma 0.9 cells = ~1.4% frame width).
    separable_blur(&mut inner, &mut tmp, 1);
    // Wide crimson-amber anti-halation outer wing (~sigma 2.0 cells, avoiding 40x impulse decay).
    separable_blur(&mut outer, &mut tmp, 1);
    separable_blur(&mut outer, &mut tmp, 2);

    let mut out = Vec::with_capacity(HALATION_LEN);
    for i in 0..HALATION_LEN {
        let wi = inner[i] * 0.85 * hs;
        let wo = outer[i] * 1.65 * hs;
        out.push([
            soft_cap(wi * 1.00 + wo * 1.00),
            soft_cap(wi * 0.68 + wo * 0.20),
            soft_cap(wi * 0.36 + wo * 0.03),
        ]);
    }
    Some(out)
}

/// Packs optional `LTM_LEN` bilateral-grid pairs + `HALATION_LEN` RGB scatter cells into a
/// single `12,288 × vec2<f32>` (`96 KiB`) array bound to `@binding(6) ltm_grid_buf`.
pub fn pack_halation_into_ltm_pairs(
    ltm_pairs: Option<Vec<[f32; 2]>>,
    halation_grid: &[[f32; 3]],
) -> Vec<[f32; 2]> {
    let mut packed = vec![[0.0f32; 2]; HALATION_PACKED_TOTAL_PAIRS];
    if let Some(src) = ltm_pairs {
        let n = src.len().min(LTM_LEN);
        packed[..n].copy_from_slice(&src[..n]);
    }
    let n_hal = halation_grid.len().min(HALATION_LEN);
    for i in 0..n_hal {
        let [r, g, b] = halation_grid[i];
        let base = HALATION_PACKED_OFFSET + i * 2;
        packed[base] = [r, g];
        packed[base + 1] = [b, 0.0];
    }
    packed
}

/// Bilinear sampler on the `64×48` scene-linear halation grid matching WGSL bit-for-bit.
#[inline]
pub fn sample_halation_grid_64x48(grid: &[[f32; 3]], u: f32, v: f32) -> [f32; 3] {
    if grid.len() < HALATION_LEN {
        return [0.0; 3];
    }
    let fx = u.clamp(0.0, 1.0) * (HALATION_W as f32 - 1.0);
    let fy = v.clamp(0.0, 1.0) * (HALATION_H as f32 - 1.0);
    let x0 = (fx.floor() as usize).min(HALATION_W - 1);
    let y0 = (fy.floor() as usize).min(HALATION_H - 1);
    let x1 = (x0 + 1).min(HALATION_W - 1);
    let y1 = (y0 + 1).min(HALATION_H - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = grid[y0 * HALATION_W + x0];
    let c10 = grid[y0 * HALATION_W + x1];
    let c01 = grid[y1 * HALATION_W + x0];
    let c11 = grid[y1 * HALATION_W + x1];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let a = c00[k] + (c10[k] - c00[k]) * tx;
        let b = c01[k] + (c11[k] - c01[k]) * tx;
        out[k] = a + (b - a) * ty;
    }
    out
}

/// Resolution-normalized dye-cloud lattice step (`2.0` at 12 MP, `3.0` at 50 MP).
#[inline]
pub fn film_grain_scale(width: u32) -> f32 {
    ((width as f32 / 2400.0).round()).max(1.0)
}

/// Deterministic integer hash mapped to `[-1.0, +1.0]` matching WGSL `grain_hash_signed`.
#[inline]
fn grain_hash_signed(gx: u32, gy: u32, seed: u32) -> f32 {
    let mut h = gx
        .wrapping_mul(374_761_393)
        .wrapping_add(gy.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let u = ((h ^ (h >> 16)) & 0xFFFF) as f32 * (1.0 / 65_536.0);
    u * 2.0 - 1.0
}

#[inline]
fn grain_lattice_bilinear(px: f32, py: f32, seed: u32) -> f32 {
    let gx0 = px.floor().max(0.0) as u32;
    let gy0 = py.floor().max(0.0) as u32;
    let tx = px - px.floor();
    let ty = py - py.floor();
    let v00 = grain_hash_signed(gx0, gy0, seed);
    let v10 = grain_hash_signed(gx0.wrapping_add(1), gy0, seed);
    let v01 = grain_hash_signed(gx0, gy0.wrapping_add(1), seed);
    let v11 = grain_hash_signed(gx0.wrapping_add(1), gy0.wrapping_add(1), seed);
    let a = v00 + (v10 - v00) * tx;
    let b = v01 + (v11 - v01) * tx;
    a + (b - a) * ty
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Applies resolution-normalized organic ISO 800 dye-cloud grain in Display P3 OETF space.
/// Tapers cleanly to `0.0` in pure black shadows (`Y <= 0.03`) and pure speculars (`Y >= 1.0`).
#[inline]
pub fn apply_film_grain_oetf(
    rgb: [f32; 3],
    x: u32,
    y: u32,
    strength: f32,
    scale: f32,
    lw: [f32; 3],
) -> [f32; 3] {
    if strength <= 1e-5 {
        return rgb;
    }
    let lum = (lw[0] * rgb[0] + lw[1] * rgb[1] + lw[2] * rgb[2]).clamp(0.0, 1.0);
    let w_g = 4.0 * lum * (1.0 - lum) * smoothstep(0.03, 0.14, lum);
    if w_g <= 1e-6 {
        return rgb;
    }
    let inv_s = 1.0 / scale.max(1.0);
    let sx = x as f32 * inv_s;
    let sy = y as f32 * inv_s;
    let g_luma = 0.70 * grain_lattice_bilinear(sx, sy, 11) + 0.30 * grain_hash_signed(x, y, 23);
    let g_r = 0.70 * grain_lattice_bilinear(sx, sy, 37) + 0.30 * grain_hash_signed(x, y, 41);
    let g_g = 0.70 * grain_lattice_bilinear(sx, sy, 53) + 0.30 * grain_hash_signed(x, y, 59);
    let g_b = 0.70 * grain_lattice_bilinear(sx, sy, 71) + 0.30 * grain_hash_signed(x, y, 73);
    let amp = strength * GRAIN_AMP_SCALE * w_g;
    [
        (rgb[0] + amp * (0.85 * g_luma + 0.15 * g_r)).clamp(0.0, 1.0),
        (rgb[1] + amp * (0.85 * g_luma + 0.15 * g_g)).clamp(0.0, 1.0),
        (rgb[2] + amp * (0.85 * g_luma + 0.15 * g_b)).clamp(0.0, 1.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adrc::BilateralLtmGrid;

    fn make_stats(fill: [f32; 3], hotspot: Option<(usize, usize, [f32; 3])>) -> RawSceneStats {
        let mut rgb_grid_64x48 = vec![fill; HALATION_LEN];
        if let Some((hx, hy, val)) = hotspot {
            rgb_grid_64x48[hy * HALATION_W + hx] = val;
        }
        let peak_grid_64x48 = rgb_grid_64x48.clone();
        RawSceneStats {
            quantiles: [0.18; 9],
            quantiles_11: [0.18; 11],
            quantiles_12: [0.18; 12],
            y_grid_64x48: vec![0.18; HALATION_LEN],
            rgb_grid_64x48,
            peak_grid_64x48,
            rgb_grid_16x12: vec![fill; 16 * 12],
            samples_32x24: vec![fill; 32 * 24],
            ltm_grid: BilateralLtmGrid::default(),
        }
    }

    #[test]
    fn halation_is_zero_on_diffuse_white_and_warm_red_amber_on_speculars() {
        let adrc = AdrcFit::default();
        let diffuse = make_stats([0.85, 0.85, 0.85], None);
        let grid_d = build_film_halation_grid_64x48(
            Some(&diffuse),
            None,
            &adrc,
            1.0,
            0.32,
            OutputColorSpace::DisplayP3,
        )
        .unwrap();
        assert!(
            grid_d.iter().all(|&[r, g, b]| r == 0.0 && g == 0.0 && b == 0.0),
            "diffuse white <= 0.85 must produce zero halation"
        );

        let spec = make_stats([0.12, 0.12, 0.12], Some((32, 24, [2.4, 2.4, 2.4])));
        let grid_s = build_film_halation_grid_64x48(
            Some(&spec),
            None,
            &adrc,
            1.0,
            0.32,
            OutputColorSpace::DisplayP3,
        )
        .unwrap();
        let c = grid_s[24 * HALATION_W + 32];
        let near = grid_s[24 * HALATION_W + 34];
        let far = grid_s[24 * HALATION_W + 40];
        assert!(c[0] > c[1] && c[1] > c[2] && c[0] >= 0.04, "narrow 2.4x lamp glow too weak or wrong hue: {c:?}");
        assert!(near[0] > far[0] && near[0] > 0.0, "expected radial decay: near={near:?} far={far:?}");
        assert!(
            near[0] > near[1] * 1.5 && near[1] > near[2],
            "outer anti-halation wing must be crimson-amber: {near:?}"
        );

        let full_sky = make_stats([4.0, 4.0, 4.0], None);
        let grid_sky = build_film_halation_grid_64x48(
            Some(&full_sky),
            None,
            &adrc,
            1.0,
            0.32,
            OutputColorSpace::DisplayP3,
        )
        .unwrap();
        assert!(
            grid_sky[24 * HALATION_W + 32][0] <= 0.30,
            "full-frame 4.0 sky halation exceeded soft cap: {:?}",
            grid_sky[24 * HALATION_W + 32]
        );
    }

    #[test]
    fn grain_tapers_to_zero_at_pure_black_and_white_and_scales_with_resolution() {
        let lw = lum_weights(OutputColorSpace::DisplayP3);
        assert_eq!(film_grain_scale(2000), 1.0);
        assert_eq!(film_grain_scale(4096), 2.0);
        assert_eq!(film_grain_scale(8192), 3.0);

        for (x, y) in [(17, 29), (123, 456), (999, 13)] {
            assert_eq!(apply_film_grain_oetf([0.0, 0.0, 0.0], x, y, 0.22, 2.0, lw), [0.0, 0.0, 0.0]);
            assert_eq!(apply_film_grain_oetf([0.02, 0.02, 0.02], x, y, 0.22, 2.0, lw), [0.02, 0.02, 0.02]);
            assert_eq!(apply_film_grain_oetf([1.0, 1.0, 1.0], x, y, 0.22, 2.0, lw), [1.0, 1.0, 1.0]);
        }

        let mut acc = 0.0f64;
        let mut acc2 = 0.0f64;
        let n = 64 * 64;
        for y in 0..64u32 {
            for x in 0..64u32 {
                let o = apply_film_grain_oetf([0.5, 0.5, 0.5], x, y, 0.22, 2.0, lw);
                let d = o[1] as f64 - 0.5;
                acc += d;
                acc2 += d * d;
            }
        }
        let mean = acc / n as f64;
        let std = (acc2 / n as f64 - mean * mean).max(0.0).sqrt();
        assert!(std > 0.002 && std < 0.015, "midtone grain std out of ISO 800 range: {std:.5}");
        assert!(mean.abs() < 0.002, "midtone grain mean biased: {mean:.5}");
    }
}
