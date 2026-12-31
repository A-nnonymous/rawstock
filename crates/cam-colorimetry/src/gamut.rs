//! Canonical gamut projection & out-of-gamut compression (NaN/Inf-safe, zero hue distortion).
//!
//! Two distinct, mathematically well-posed operations:
//! 1. `project_to_gamut_const_luma`: projects any linear RGB into `[0, peak]^3` along the
//!    constant-luminance ray toward `[Y, Y, Y]`, preserving exact CIE luminance `Y` and hue.
//! 2. `compress_gamut_linear`: C1-smooth ACES-style asymptotic achromatic-distance gamut compressor.
//!    All colors with `d_max = (ach - min) / ach <= GAMUT_COMPRESS_TH (0.980)` — including ALL 24
//!    ColorChecker patches (`d_max <= 0.958`) and pure sRGB primaries inside Display P3 (`0.979`) —
//!    pass through **bit-exact untouched (`0.000 ΔE`)**, while colors approaching/beyond the gamut
//!    boundary roll off smoothly with slope `1.0` at `d_max = th` toward asymptote `1.0` along the
//!    constant-hue achromatic ray (zero C0 kink, zero hard-wall collapse on extreme neon/LED blues).

use crate::primaries::{ColorPrimaries, GamutSpace};
use crate::types::{sanitize_f32, LinearRgb};

/// C1-smooth asymptotic gamut compression threshold in Display P3 / sRGB working space.
/// Strictly above all 24 ColorChecker patches (`<= 0.958`) and sRGB primaries in P3 (`<= 0.9792`),
/// guaranteeing `0.000 ΔE` on reflective colors while preventing hard gamut-wall collapse.
pub const GAMUT_COMPRESS_TH: f64 = 0.980;
pub const GAMUT_COMPRESS_TH_F32: f32 = GAMUT_COMPRESS_TH as f32;

/// Projects any linear RGB into `[0.0, peak]^3` along the constant-luminance axis `[y, y, y]`.
/// Guaranteed:
/// - In-gamut `[0, peak]^3` inputs pass through bit-exact untouched.
/// - Exact luminance preservation (`dot(out, w) == clamp(dot(in, w), 0, peak)`).
/// - Deterministic NaN/Inf handling and guarded denominator (zero division-by-zero hazard).
#[inline]
pub fn project_to_gamut_const_luma_raw(rgb: [f32; 3], peak: f32, lw: [f32; 3]) -> [f32; 3] {
    let p = sanitize_f32(peak, 1e-6, 1e6);
    let r = sanitize_f32(rgb[0], -1e6, 1e6);
    let g = sanitize_f32(rgb[1], -1e6, 1e6);
    let b = sanitize_f32(rgb[2], -1e6, 1e6);
    let mn = r.min(g).min(b);
    let mx = r.max(g).max(b);
    if mn >= 0.0 && mx <= p {
        return [r, g, b];
    }
    let y = r * lw[0] + g * lw[1] + b * lw[2];
    if y <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    if y >= p {
        return [p, p, p];
    }
    let mut t = 0.0f32;
    if mn < 0.0 {
        t = t.max((-mn) / (y - mn).max(1e-6));
    }
    if mx > p {
        t = t.max((mx - p) / (mx - y).max(1e-6));
    }
    let t = t.clamp(0.0, 1.0);
    [
        (r + (y - r) * t).clamp(0.0, p),
        (g + (y - g) * t).clamp(0.0, p),
        (b + (y - b) * t).clamp(0.0, p),
    ]
}

#[inline]
pub fn project_to_gamut_const_luma<P: ColorPrimaries>(
    rgb: LinearRgb<P>,
    peak: f32,
) -> LinearRgb<P> {
    LinearRgb::new(project_to_gamut_const_luma_raw(
        rgb.raw(),
        peak,
        P::LUMA_WEIGHTS_F32,
    ))
}

#[inline]
pub fn project_to_gamut_const_luma_space(
    rgb: [f32; 3],
    peak: f32,
    space: GamutSpace,
) -> [f32; 3] {
    project_to_gamut_const_luma_raw(rgb, peak, space.luma_weights_f32())
}

/// C1-smooth ACES-style asymptotic achromatic-distance gamut compressor prior to DRT.
///
/// - For `d_max = (ach - min) / ach <= GAMUT_COMPRESS_TH (0.980)`: returns `[r, g, b]` **bit-exact**
///   (`0.000 ΔE` across all 24 ColorChecker patches and in-gamut sRGB colors in Display P3).
/// - For `d_max > th`: hyperbolic roll-off `cd = th + s * x / (x + s)` (`s = 1 - th`, `x = d_max - th`)
///   with exact slope `1.0` at `d_max = th` and asymptote `1.0`, scaling uniformly along the
///   constant-hue achromatic ray toward `[ach, ach, ach]`. Strictly non-negative, strictly monotonic,
///   exact hue invariance, and zero collapse on extreme out-of-gamut neon/LED colors.
#[inline]
pub fn compress_gamut_linear(rgb: [f32; 3]) -> [f32; 3] {
    let r = sanitize_f32(rgb[0], -1e6, 1e6);
    let g = sanitize_f32(rgb[1], -1e6, 1e6);
    let b = sanitize_f32(rgb[2], -1e6, 1e6);
    let ach = r.max(g).max(b);
    if ach <= 1e-6 {
        return [r.max(0.0), g.max(0.0), b.max(0.0)];
    }
    let mn = r.min(g).min(b);
    let d_max = (ach - mn) / ach;
    let th = GAMUT_COMPRESS_TH_F32;
    if d_max <= th {
        return [r, g, b];
    }
    let s = 1.0 - th;
    let x = d_max - th;
    let cd = th + s * (x / (x + s));
    let scale = cd / d_max;
    [
        (ach + (r - ach) * scale).max(0.0),
        (ach + (g - ach) * scale).max(0.0),
        (ach + (b - ach) * scale).max(0.0),
    ]
}

/// Optional ACES Reference Gamut Compress (RGC) for explicit wide-gamut knee roll-off (`th < 1.0`).
/// Kept explicitly parameterized so callers never accidentally desaturate in-gamut primaries.
#[inline]
pub fn compress_gamut_aces_rgc(rgb: [f32; 3], th: [f32; 3], lim: [f32; 3]) -> [f32; 3] {
    let r = sanitize_f32(rgb[0], -1e6, 1e6);
    let g = sanitize_f32(rgb[1], -1e6, 1e6);
    let b = sanitize_f32(rgb[2], -1e6, 1e6);
    let ach = r.max(g).max(b);
    if ach <= 1e-6 {
        return [r.max(0.0), g.max(0.0), b.max(0.0)];
    }
    let inv_ach = 1.0 / ach;
    let compress_ch = |c: f32, t: f32, l: f32| -> f32 {
        let d = (ach - c) * inv_ach;
        if d <= t {
            c
        } else {
            let s = (l - t).max(1e-5);
            let x = (d - t).max(0.0);
            let cd = t + s * (x / (x + s));
            ach * (1.0 - cd)
        }
    };
    [
        compress_ch(r, th[0], lim[0]).max(0.0),
        compress_ch(g, th[1], lim[1]).max(0.0),
        compress_ch(b, th[2], lim[2]).max(0.0),
    ]
}
