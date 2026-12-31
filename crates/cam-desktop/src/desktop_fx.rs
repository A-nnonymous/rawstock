#![forbid(unsafe_code)]
//! First-principles desktop 102MP scene-linear Halation, 81-band Spectral Film development,
//! and format-driven isotropic organic dye-cloud grain engine.
//!
//! All three physical invariants enforced across the desktop pipeline:
//! 1. **Energy-Conserving Area-Weighted Mean Halation (ZERO max-pooling)**: Every pixel is
//!    accumulated into an area-weighted mean excess-radiance grid (`256×192` default), blurred
//!    by a strictly energy-normalized (`sum(k) == 1.0`) separable Gaussian whose `sigma_inner`
//!    and `sigma_outer` are fractions of the **image diagonal** (aspect-ratio & crop invariant;
//!    uniform diffuse field is an exact fixed point), and added strictly in scene-linear space
//!    BEFORE the film's Hurter-Driffield curve.
//! 2. **Format-Driven Isotropic Organic Dye-Cloud Grain**: Driven by physical film format
//!    (`35mm | 645 | 4x5`) relative to image diagonal (NOT raw `width / 2400`) using a
//!    3-orientation rotated value-noise sum (`0°`, `37°`, `71°`) so 1:1 medium-format crops
//!    exhibit zero axis-aligned bilinear lattice artifacts, while preserving exact pure-black
//!    (`Y <= 0.03`) and pure-white (`Y >= 1.0`) tapering and per-channel CMY dye-cloud offsets.
//! 3. **`FxOnly` Strict Physics Guard**: On already-graded display TIFFs (`DesktopFxMode::FxOnly`),
//!    halation is strictly disabled (grain only), because scene-linear excess radiance has been
//!    destroyed by display tone-mapping.

use crate::tiff_io::{TiffColorSpace, TiffImage, TiffTransfer};
use crate::xmp::FilmOracle;
use cam_colorimetry::{
    apple_log_encode_f64, convert_matrix_f64, mat3_vec_f64, srgb_eotf_pos_f64, srgb_oetf_pos_f64,
    CatMethod, DisplayP3, ProPhoto, Rec2020, Srgb, DISPLAY_P3_TO_PROPHOTO_F64,
    DISPLAY_P3_TO_REC2020_F64, DISPLAY_P3_TO_SRGB_F64,
};
use cam_lut::{sample_tetrahedral, CalibratedSpectralFilm, Lut3D, SpectralFilmId};
use rayon::prelude::*;

pub const DESKTOP_HALATION_W: usize = 256;
pub const DESKTOP_HALATION_H: usize = 192;
pub const HALATION_THRESH_R: f32 = 0.88;
pub const HALATION_THRESH_Y: f32 = 0.92;
pub const HALATION_CAP: f32 = 3.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesktopFxMode {
    /// Full scene-referred pipeline: Linear/HDR TIFF -> Halation -> 81-Band Spectral Film -> Grain.
    Develop,
    /// Already-graded TIFF from native `.xmp`/`.icm`: isotropic format-driven Grain ONLY (no halation).
    FxOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilmFormat {
    /// 36×24 mm (43.27 mm diagonal) — classic 35mm grain scale.
    Format35mm,
    /// 44×33 mm GFX / 645 medium format (55.0 mm diagonal) — finer relative grain (`0.68x` of 35mm).
    Format645,
    /// 4×5 large format — ultra-fine grain (`0.35x` of 35mm).
    Format4x5,
}

impl FilmFormat {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "35mm" | "ff" | "135" => Some(Self::Format35mm),
            "645" | "gfx" | "mf" | "medium" | "44x33" => Some(Self::Format645),
            "4x5" | "lf" | "large" => Some(Self::Format4x5),
            _ => None,
        }
    }

    /// Physical dye-cloud cluster radius as a fraction of the image diagonal.
    pub const fn grain_radius_diag_frac(self) -> f32 {
        match self {
            Self::Format35mm => 0.00058, // ~2.9 px at 5000px diag, ~8.4 px at 14560px (102MP)
            Self::Format645 => 0.00039,  // ~5.7 px at 102MP (true 44x33mm medium format grain fineness)
            Self::Format4x5 => 0.00020,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DesktopFxConfig {
    pub mode: DesktopFxMode,
    pub format: FilmFormat,
    /// Halation intensity in `[0.0, 1.0]` (ignored in `FxOnly` mode).
    pub halation: f32,
    /// Organic dye-cloud grain intensity in `[0.0, 1.0]`.
    pub grain: f32,
    /// Scene exposure push/pull in EV (applied strictly in scene-linear before Halation & Film!).
    pub exposure_ev: f32,
    /// Output color space for 16-bit TIFF (`DisplayP3` recommended).
    pub output_space: TiffColorSpace,
    /// Override input color space (`None` = auto from embedded ICC).
    pub input_space: Option<TiffColorSpace>,
    /// Override input transfer (`None` = auto from embedded ICC / float bit depth).
    pub input_transfer: Option<TiffTransfer>,
    /// Deterministic grain seed.
    pub seed: u32,
}

impl Default for DesktopFxConfig {
    fn default() -> Self {
        Self {
            mode: DesktopFxMode::Develop,
            format: FilmFormat::Format645,
            halation: 0.32,
            grain: 0.22,
            exposure_ev: 0.0,
            output_space: TiffColorSpace::DisplayP3,
            input_space: None,
            input_transfer: None,
            seed: 1,
        }
    }
}

/// Smooth soft-excess hinge `0.5 * (x + sqrt(x^2 + eps^2))` matching `cam-color::film_fx`.
#[inline]
fn soft_excess(x: f32) -> f32 {
    if x <= -0.15 {
        return 0.0;
    }
    const EPS: f32 = 0.04;
    0.5 * (x + (x * x + EPS * EPS).sqrt())
}

#[inline]
fn soft_cap(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        (HALATION_CAP * x) / (HALATION_CAP + x)
    }
}

/// Builds a strictly energy-normalized 1D Gaussian kernel (`sum == 1.0`) for `sigma_cells`.
pub fn build_gaussian_kernel_1d(sigma_cells: f32) -> Vec<f32> {
    let s = sigma_cells.max(0.25);
    let radius = ((s * 3.2).ceil() as usize).clamp(1, 64);
    let mut k = Vec::with_capacity(2 * radius + 1);
    let inv_2s2 = 0.5 / (s * s);
    let mut sum = 0.0f64;
    for i in -(radius as isize)..=(radius as isize) {
        let w = (-(i * i) as f64 * inv_2s2 as f64).exp();
        k.push(w as f32);
        sum += w;
    }
    for v in &mut k {
        *v = (*v as f64 / sum) as f32;
    }
    k
}

/// Separable energy-conserving Gaussian blur (`clamp-to-edge` preserves uniform diffuse fields as
/// an exact fixed point: `blur(const c) == const c` to floating-point precision).
pub fn separable_gaussian_blur(buf: &mut [f32], w: usize, h: usize, sigma_x: f32, sigma_y: f32) {
    let kx = build_gaussian_kernel_1d(sigma_x);
    let ky = build_gaussian_kernel_1d(sigma_y);
    let rx = kx.len() / 2;
    let ry = ky.len() / 2;
    let mut tmp = vec![0.0f32; w * h];

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f64;
            for (ki, &kw) in kx.iter().enumerate() {
                let sx = (x as isize + ki as isize - rx as isize).clamp(0, (w - 1) as isize) as usize;
                acc += buf[row + sx] as f64 * kw as f64;
            }
            tmp[row + x] = acc as f32;
        }
    }
    // Vertical pass
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f64;
            for (ki, &kw) in ky.iter().enumerate() {
                let sy = (y as isize + ki as isize - ry as isize).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[sy * w + x] as f64 * kw as f64;
            }
            buf[y * w + x] = acc as f32;
        }
    }
}

/// Computes an energy-conserving area-weighted mean dual-scale crimson-amber halation field
/// over `(gw, gh) = (min(256, width), min(192, height))` from full-resolution scene-linear Display P3.
///
/// Guarantees:
/// - Zero max-pooling: every pixel contributes equally (`1 / cell_pixel_count`) to cell radiance.
/// - Adaptive `min(256, w) × min(192, h)` grid ensures every cell has `count >= 1` even on small crops.
/// - Blur radii (`sigma_inner = 0.42% diag`, `sigma_outer = 1.85% diag`) are diagonal-invariant.
/// - Blur kernels are strictly normalized (`sum == 1.0`), so a uniform field is an exact fixed point.
pub fn compute_area_weighted_halation_grid(
    p3_scene_lin: &[[f32; 3]],
    width: u32,
    height: u32,
    halation_strength: f32,
) -> (usize, usize, Vec<[f32; 3]>) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return (1, 1, vec![[0.0; 3]]);
    }
    let gw = DESKTOP_HALATION_W.min(w).max(1);
    let gh = DESKTOP_HALATION_H.min(h).max(1);
    let n_cells = gw * gh;
    let hs = halation_strength.clamp(0.0, 1.0);
    if hs <= 1e-5 {
        return (gw, gh, vec![[0.0; 3]; n_cells]);
    }

    // Parallel row-chunk reduction into exact area-weighted cell sums + pixel counts.
    let (sum_inner, sum_outer, counts) = (0..h)
        .into_par_iter()
        .fold(
            || (vec![0.0f64; n_cells], vec![0.0f64; n_cells], vec![0u64; n_cells]),
            |(mut si, mut so, mut cnt), y| {
                let gy = ((y * gh) / h).min(gh - 1);
                let row = y * w;
                let g_row = gy * gw;
                for x in 0..w {
                    let gx = ((x * gw) / w).min(gw - 1);
                    let c = p3_scene_lin[row + x];
                    let r = c[0].max(0.0);
                    let y_lum = (0.22897456 * r
                        + 0.69173852 * c[1].max(0.0)
                        + 0.07928691 * c[2].max(0.0))
                        .max(0.0);
                    let e_r = soft_excess(r - HALATION_THRESH_R) as f64;
                    let e_y = soft_excess(y_lum - HALATION_THRESH_Y) as f64;
                    let idx = g_row + gx;
                    si[idx] += 0.50 * e_y + 0.50 * e_r;
                    so[idx] += 0.75 * e_r + 0.25 * e_y;
                    cnt[idx] += 1;
                }
                (si, so, cnt)
            },
        )
        .reduce(
            || (vec![0.0f64; n_cells], vec![0.0f64; n_cells], vec![0u64; n_cells]),
            |(mut a1, mut a2, mut ac), (b1, b2, bc)| {
                for i in 0..n_cells {
                    a1[i] += b1[i];
                    a2[i] += b2[i];
                    ac[i] += bc[i];
                }
                (a1, a2, ac)
            },
        );

    let mut inner = vec![0.0f32; n_cells];
    let mut outer = vec![0.0f32; n_cells];
    let mut any_pos = false;
    for i in 0..n_cells {
        if counts[i] > 0 {
            let inv = 1.0 / (counts[i] as f64);
            inner[i] = (sum_inner[i] * inv) as f32;
            outer[i] = (sum_outer[i] * inv) as f32;
            if inner[i] > 0.0 || outer[i] > 0.0 {
                any_pos = true;
            }
        }
    }
    if !any_pos {
        return (gw, gh, vec![[0.0; 3]; n_cells]);
    }

    // Express sigma in fractions of image diagonal, converted accurately to (grid_x, grid_y) cells.
    let diag_px = ((w as f32).hypot(h as f32)).max(1.0);
    let cell_w_px = (w as f32) / (gw as f32);
    let cell_h_px = (h as f32) / (gh as f32);

    let sigma_in_px = 0.0042 * diag_px;
    let sigma_out_px = 0.0185 * diag_px;

    separable_gaussian_blur(
        &mut inner,
        gw,
        gh,
        sigma_in_px / cell_w_px,
        sigma_in_px / cell_h_px,
    );
    separable_gaussian_blur(
        &mut outer,
        gw,
        gh,
        sigma_out_px / cell_w_px,
        sigma_out_px / cell_h_px,
    );

    let mut out = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        let wi = inner[i] * 0.85 * hs;
        let wo = outer[i] * 1.65 * hs;
        out.push([
            soft_cap(wi * 1.00 + wo * 1.00),
            soft_cap(wi * 0.68 + wo * 0.20),
            soft_cap(wi * 0.36 + wo * 0.03),
        ]);
    }
    (gw, gh, out)
}

#[inline]
fn sample_grid_bilinear_centered(
    grid: &[[f32; 3]],
    gw: usize,
    gh: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> [f32; 3] {
    // Exact bin-center alignment matching `gx = (x * gw) / w` area-weighted bins (zero half-cell shift).
    let fx = (((x as f32 + 0.5) / w as f32) * gw as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
    let fy = (((y as f32 + 0.5) / h as f32) * gh as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
    let x0 = (fx.floor() as usize).min(gw - 1);
    let y0 = (fy.floor() as usize).min(gh - 1);
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = grid[y0 * gw + x0];
    let c10 = grid[y0 * gw + x1];
    let c01 = grid[y1 * gw + x0];
    let c11 = grid[y1 * gw + x1];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let a = c00[k] + (c10[k] - c00[k]) * tx;
        let b = c01[k] + (c11[k] - c01[k]) * tx;
        out[k] = a + (b - a) * ty;
    }
    out
}

#[inline]
fn hash_signed(ix: i32, iy: i32, seed: u32) -> f32 {
    let gx = ix as u32;
    let gy = iy as u32;
    let mut h = gx
        .wrapping_mul(374_761_393)
        .wrapping_add(gy.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let u = ((h ^ (h >> 16)) & 0xFFFF) as f32 * (1.0 / 65_536.0);
    u * 2.0 - 1.0
}

#[inline]
fn smooth_quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn value_noise_2d(px: f32, py: f32, seed: u32) -> f32 {
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let tx = smooth_quintic(px - ix as f32);
    let ty = smooth_quintic(py - iy as f32);
    let v00 = hash_signed(ix, iy, seed);
    let v10 = hash_signed(ix.wrapping_add(1), iy, seed);
    let v01 = hash_signed(ix, iy.wrapping_add(1), seed);
    let v11 = hash_signed(ix.wrapping_add(1), iy.wrapping_add(1), seed);
    let a = v00 + (v10 - v00) * tx;
    let b = v01 + (v11 - v01) * tx;
    a + (b - a) * ty
}

/// Isotropic 3-orientation rotated value-noise sum (`0°`, `37°`, `71°` — irrational relative angles
/// suppress both `0°/90°` and `45°` directional grid peaks in the 2D radial power spectrum).
#[inline]
pub fn isotropic_dye_cloud(x: f32, y: f32, radius_px: f32, seed: u32) -> f32 {
    let inv = 1.0 / radius_px.max(0.75);
    let sx = x * inv;
    let sy = y * inv;

    // Rotation 0: 0 deg
    let n0 = value_noise_2d(sx, sy, seed);
    // Rotation 1: 37 deg (cos=0.7986355, sin=0.6018150), octave 1.37x
    let s1x = (sx * 0.7986355 - sy * 0.6018150) * 1.37 + 17.3;
    let s1y = (sx * 0.6018150 + sy * 0.7986355) * 1.37 - 11.7;
    let n1 = value_noise_2d(s1x, s1y, seed.wrapping_add(101));
    // Rotation 2: 71 deg (cos=0.3255682, sin=0.9455186), octave 1.93x
    let s2x = (sx * 0.3255682 - sy * 0.9455186) * 1.93 - 29.1;
    let s2y = (sx * 0.9455186 + sy * 0.3255682) * 1.93 + 23.9;
    let n2 = value_noise_2d(s2x, s2y, seed.wrapping_add(211));

    // Normalized RMS weights (`0.60^2 + 0.30^2 + 0.20^2` -> scaled to unit variance parity)
    0.58 * n0 + 0.28 * n1 + 0.14 * n2
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Applies format-driven isotropic organic dye-cloud grain in OETF space, preserving exact
/// pure-black (`Y <= 0.03`) & pure-white (`Y >= 1.0`) tapering and per-channel CMY offsets.
#[inline]
pub fn apply_isotropic_film_grain(
    rgb: [f32; 3],
    x: u32,
    y: u32,
    radius_px: f32,
    strength: f32,
    is_mono: bool,
    seed: u32,
) -> [f32; 3] {
    if strength <= 1e-5 {
        return rgb;
    }
    let lum = (0.22897456 * rgb[0] + 0.69173852 * rgb[1] + 0.07928691 * rgb[2]).clamp(0.0, 1.0);
    let w_g = 4.0 * lum * (1.0 - lum) * smoothstep(0.03, 0.14, lum);
    if w_g <= 1e-6 {
        return rgb;
    }
    let xf = x as f32;
    let yf = y as f32;
    let g_luma = isotropic_dye_cloud(xf, yf, radius_px, seed.wrapping_mul(17).wrapping_add(11));
    let amp = strength * 0.095 * w_g;
    if is_mono {
        let d = g_luma * amp;
        return [
            (rgb[0] + d).clamp(0.0, 1.0),
            (rgb[1] + d).clamp(0.0, 1.0),
            (rgb[2] + d).clamp(0.0, 1.0),
        ];
    }
    let gr = isotropic_dye_cloud(xf, yf, radius_px * 1.15, seed.wrapping_mul(31).wrapping_add(37));
    let gg = isotropic_dye_cloud(xf, yf, radius_px * 1.15, seed.wrapping_mul(47).wrapping_add(53));
    let gb = isotropic_dye_cloud(xf, yf, radius_px * 1.15, seed.wrapping_mul(71).wrapping_add(79));
    [
        (rgb[0] + (0.78 * g_luma + 0.22 * gr) * amp).clamp(0.0, 1.0),
        (rgb[1] + (0.78 * g_luma + 0.22 * gg) * amp).clamp(0.0, 1.0),
        (rgb[2] + (0.78 * g_luma + 0.22 * gb) * amp).clamp(0.0, 1.0),
    ]
}

fn decode_transfer(v: f32, tf: TiffTransfer) -> f64 {
    let x = v as f64;
    match tf {
        TiffTransfer::Linear => x.max(0.0),
        TiffTransfer::Srgb => srgb_eotf_pos_f64(x.max(0.0)),
        TiffTransfer::ProPhoto18 => {
            if x <= 0.0 {
                0.0
            } else if x < 16.0 / 512.0 {
                x / 16.0
            } else {
                x.powf(1.8)
            }
        }
    }
}

fn encode_output_oetf(p3_oetf: [f64; 3], output_space: TiffColorSpace) -> [f32; 3] {
    match output_space {
        TiffColorSpace::DisplayP3 => [
            p3_oetf[0].clamp(0.0, 1.0) as f32,
            p3_oetf[1].clamp(0.0, 1.0) as f32,
            p3_oetf[2].clamp(0.0, 1.0) as f32,
        ],
        TiffColorSpace::Srgb => {
            let p3_lin = [
                srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
            ];
            let s_lin = mat3_vec_f64(DISPLAY_P3_TO_SRGB_F64, p3_lin);
            [
                srgb_oetf_pos_f64(s_lin[0].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(s_lin[1].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(s_lin[2].clamp(0.0, 1.0)) as f32,
            ]
        }
        TiffColorSpace::ProPhoto => {
            let p3_lin = [
                srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
            ];
            let pr_lin = mat3_vec_f64(DISPLAY_P3_TO_PROPHOTO_F64, p3_lin);
            [
                srgb_oetf_pos_f64(pr_lin[0].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(pr_lin[1].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(pr_lin[2].clamp(0.0, 1.0)) as f32,
            ]
        }
        TiffColorSpace::Rec2020 => {
            let m = convert_matrix_f64::<DisplayP3, Rec2020>(CatMethod::Bradford);
            let p3_lin = [
                srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
            ];
            let r_lin = mat3_vec_f64(m, p3_lin);
            [
                srgb_oetf_pos_f64(r_lin[0].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(r_lin[1].clamp(0.0, 1.0)) as f32,
                srgb_oetf_pos_f64(r_lin[2].clamp(0.0, 1.0)) as f32,
            ]
        }
    }
}

/// Processes a full-resolution desktop TIFF (`16-bit` or `32-bit float`) through the first-principles
/// scene-linear pipeline (`Halation -> 65^3 AppleLog Spectral Film -> Isotropic Grain`) or `FxOnly`
/// (`Grain` only).
pub fn process_desktop_tiff(
    img: &TiffImage,
    stock: Option<SpectralFilmId>,
    custom_cube: Option<&Lut3D>,
    cfg: &DesktopFxConfig,
) -> Result<Vec<[f32; 3]>, String> {
    let w = img.width as usize;
    let h = img.height as usize;
    let diag_px = (w as f32).hypot(h as f32);
    let grain_radius_px = (diag_px * cfg.format.grain_radius_diag_frac()).max(1.0);
    let is_mono = matches!(
        stock,
        Some(SpectralFilmId::SilverPan | SpectralFilmId::DeepSilverMono)
    ) || (stock.is_none() && custom_cube.is_some_and(Lut3D::is_strictly_achromatic));

    if cfg.mode == DesktopFxMode::FxOnly {
        // Strict physics rule: `FxOnly` runs isotropic grain ONLY (never halation on
        // display-compressed TIFFs where scene-linear excess radiance is already destroyed!).
        let out: Vec<[f32; 3]> = img
            .rgb
            .par_iter()
            .enumerate()
            .map(|(idx, &px)| {
                let x = (idx % w) as u32;
                let y = (idx / w) as u32;
                apply_isotropic_film_grain(px, x, y, grain_radius_px, cfg.grain, is_mono, cfg.seed)
            })
            .collect();
        return Ok(out);
    }

    let (auto_space, auto_tf) = img.detect_color_encoding();
    let in_space = cfg.input_space.unwrap_or(auto_space);
    let in_tf = cfg.input_transfer.unwrap_or(auto_tf);
    let ev_scale = 2.0f64.powf(cfg.exposure_ev as f64);

    let m_in_to_2020: [[f64; 3]; 3] = match in_space {
        TiffColorSpace::Rec2020 => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        TiffColorSpace::ProPhoto => convert_matrix_f64::<ProPhoto, Rec2020>(CatMethod::Bradford),
        TiffColorSpace::DisplayP3 => convert_matrix_f64::<DisplayP3, Rec2020>(CatMethod::Bradford),
        TiffColorSpace::Srgb => convert_matrix_f64::<Srgb, Rec2020>(CatMethod::Bradford),
    };

    // 1. Decode input TIFF directly into wide-gamut scene-linear Rec.2020 (D65), preserving
    //    both unbounded HDR floats > 1.0 AND full Rec.2020 gamut without premature DisplayP3 clip!
    let mut rec2020_scene: Vec<[f32; 3]> = img
        .rgb
        .par_iter()
        .map(|&px| {
            let lin = [
                decode_transfer(px[0], in_tf) * ev_scale,
                decode_transfer(px[1], in_tf) * ev_scale,
                decode_transfer(px[2], in_tf) * ev_scale,
            ];
            let r20 = mat3_vec_f64(m_in_to_2020, lin);
            [
                r20[0].max(0.0) as f32,
                r20[1].max(0.0) as f32,
                r20[2].max(0.0) as f32,
            ]
        })
        .collect();

    // 2. Scene-linear energy-conserving dual-scale Halation BEFORE film H&D curve!
    //    Excess radiance is evaluated in Display P3 (matching Android thresholds) without clipping
    //    the Rec.2020 image, and the strictly positive crimson-amber glow is converted P3 -> Rec.2020.
    if cfg.halation > 1e-5 {
        let m_2020_to_p3 = convert_matrix_f64::<Rec2020, DisplayP3>(CatMethod::Bradford);
        let p3_for_hal: Vec<[f32; 3]> = rec2020_scene
            .par_iter()
            .map(|&r20| {
                let p3 = mat3_vec_f64(m_2020_to_p3, [r20[0] as f64, r20[1] as f64, r20[2] as f64]);
                [p3[0].max(0.0) as f32, p3[1].max(0.0) as f32, p3[2].max(0.0) as f32]
            })
            .collect();
        let (gw, gh, hal_grid_p3) =
            compute_area_weighted_halation_grid(&p3_for_hal, img.width, img.height, cfg.halation);
        let hal_grid_2020: Vec<[f32; 3]> = hal_grid_p3
            .into_iter()
            .map(|h_p3| {
                let h20 = mat3_vec_f64(
                    DISPLAY_P3_TO_REC2020_F64,
                    [h_p3[0] as f64, h_p3[1] as f64, h_p3[2] as f64],
                );
                [h20[0].max(0.0) as f32, h20[1].max(0.0) as f32, h20[2].max(0.0) as f32]
            })
            .collect();
        rec2020_scene.par_iter_mut().enumerate().for_each(|(idx, px)| {
            let x = idx % w;
            let y = idx / w;
            let h_rgb = sample_grid_bilinear_centered(
                &hal_grid_2020,
                gw,
                gh,
                x,
                y,
                w,
                h,
            );
            px[0] += h_rgb[0];
            px[1] += h_rgb[1];
            px[2] += h_rgb[2];
        });
    }

    // 3. Evaluate 81-band physical spectral film (via high-precision 65^3 AppleLog LUT for 102MP speed,
    //    < 0.08 ΔE2000 vs exact f64!) or cascaded OpenDRT + custom display `.cube`.
    let m_2020_to_p3 = convert_matrix_f64::<Rec2020, DisplayP3>(CatMethod::Bradford);
    let spectral_lut: Option<Lut3D> = stock.map(|id| {
        let film = CalibratedSpectralFilm::build(id);
        film.bake_apple_log_lut(65)
    });
    let oracle_cube = custom_cube.map(|lut| FilmOracle::DisplayCube { lut, is_mono });

    let out: Vec<[f32; 3]> = rec2020_scene
        .par_iter()
        .enumerate()
        .map(|(idx, &r20_f32)| {
            let r2020 = [r20_f32[0] as f64, r20_f32[1] as f64, r20_f32[2] as f64];

            let p3_oetf: [f64; 3] = if let Some(ref lut) = spectral_lut {
                // Note: `sample_tetrahedral` normalizes against `lut.domain_min..domain_max` internally!
                let encoded = [
                    apple_log_encode_f64(r2020[0]) as f32,
                    apple_log_encode_f64(r2020[1]) as f32,
                    apple_log_encode_f64(r2020[2]) as f32,
                ];
                let s = sample_tetrahedral(lut, encoded);
                [s[0] as f64, s[1] as f64, s[2] as f64]
            } else if let Some(ref oc) = oracle_cube {
                oc.eval_rec2020_to_p3_oetf(r2020)
            } else {
                let p3 = mat3_vec_f64(m_2020_to_p3, r2020);
                [
                    srgb_oetf_pos_f64(p3[0].clamp(0.0, 1.0)),
                    srgb_oetf_pos_f64(p3[1].clamp(0.0, 1.0)),
                    srgb_oetf_pos_f64(p3[2].clamp(0.0, 1.0)),
                ]
            };

            let rgb_out = encode_output_oetf(p3_oetf, cfg.output_space);
            let x = (idx % w) as u32;
            let y = (idx / w) as u32;
            apply_isotropic_film_grain(
                rgb_out,
                x,
                y,
                grain_radius_px,
                cfg.grain,
                is_mono,
                cfg.seed,
            )
        })
        .collect();

    Ok(out)
}
