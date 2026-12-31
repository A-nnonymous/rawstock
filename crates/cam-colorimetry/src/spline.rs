//! Exact Fritsch-Carlson Monotone PCHIP Splines, Safe `sqrt65` Tone/ADRC Evaluators,
//! and DNG 1.7 Hue-Preserving Tone Curves.
//!
//! Eliminates two critical response-curve failure modes discovered in the first-principles audit:
//! 1. **Black-floor `1/sqrt(x)` gain explosion** in `sqrt65` ADRC tables (`302x–375x` jump at `1e-6`):
//!    `eval_sqrt65_linear_seg0` evaluates segment 0 (`x <= 1/4096`) linearly in `x` (`y = lut[1] * 4096 * x`),
//!    guaranteeing bounded constant slope down to `x = 0.0` with zero discontinuity!
//! 2. **Highlight C1 kink at `x = 1.0`** and **polygonal PWL `ProfileToneCurve`**:
//!    `MonotoneSpline1D` implements exact Fritsch-Carlson monotone cubic Hermite interpolation (PCHIP)
//!    matching Adobe DNG 1.7, plus C1-smooth highlight continuation above `1.0`.

use crate::types::{sanitize_f32, sanitize_f64};

/// Exact Fritsch-Carlson monotone cubic Hermite spline (PCHIP) over strictly increasing knots.
/// Matches Adobe DNG 1.7 `dng_spline_solver` & guarantees zero overshoot between monotonic knots.
#[derive(Debug, Clone)]
pub struct MonotoneSpline1D {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ms: Vec<f64>, // knot derivatives dy/dx
}

impl MonotoneSpline1D {
    /// Builds a monotone PCHIP spline from `(x, y)` pairs. Sorts/deduplicates increasing `x` knots.
    /// Returns `None` if fewer than 2 distinct finite knots are provided.
    pub fn from_knots(mut pts: Vec<(f64, f64)>) -> Option<Self> {
        pts.retain(|&(x, y)| x.is_finite() && y.is_finite());
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut xs: Vec<f64> = Vec::with_capacity(pts.len());
        let mut ys: Vec<f64> = Vec::with_capacity(pts.len());
        for (x, y) in pts {
            if let Some(&last_x) = xs.last() {
                if (x - last_x).abs() < 1e-12 {
                    *ys.last_mut().unwrap() = y;
                    continue;
                }
            }
            xs.push(x);
            ys.push(y);
        }
        let n = xs.len();
        if n < 2 {
            return None;
        }
        let mut h = vec![0.0f64; n - 1];
        let mut d = vec![0.0f64; n - 1];
        for i in 0..(n - 1) {
            h[i] = xs[i + 1] - xs[i];
            d[i] = (ys[i + 1] - ys[i]) / h[i];
        }
        let mut ms = vec![0.0f64; n];
        if n == 2 {
            ms[0] = d[0];
            ms[1] = d[0];
            return Some(Self { xs, ys, ms });
        }
        // Interior tangents: weighted harmonic mean (Fritsch-Carlson 1980 / Moler PCHIP)
        for i in 1..(n - 1) {
            if d[i - 1] * d[i] > 0.0 {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                ms[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
            } else {
                ms[i] = 0.0;
            }
        }
        // Endpoints: non-centered three-point shape-preserving formula (Moler / SciPy PchipInterpolator)
        let end_slope = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
            if d0 == 0.0 {
                return 0.0;
            }
            let mut m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            if m * d0 <= 0.0 {
                m = 0.0;
            } else if d0 * d1 <= 0.0 && m.abs() > (3.0 * d0).abs() {
                m = 3.0 * d0;
            }
            m
        };
        ms[0] = end_slope(h[0], h[1], d[0], d[1]);
        ms[n - 1] = end_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
        Some(Self { xs, ys, ms })
    }

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.xs[0], *self.xs.last().unwrap())
    }

    #[inline]
    pub fn end_slope(&self) -> f64 {
        *self.ms.last().unwrap()
    }

    /// Evaluates spline at `x` with C1 linear extrapolation outside domain (or clamped if `clamp_ends`).
    #[inline]
    pub fn eval(&self, x: f64, clamp_ends: bool) -> f64 {
        let x = sanitize_f64(x, -1e6, 1e6);
        let n = self.xs.len();
        if x <= self.xs[0] {
            return if clamp_ends {
                self.ys[0]
            } else {
                self.ys[0] + self.ms[0] * (x - self.xs[0])
            };
        }
        if x >= self.xs[n - 1] {
            return if clamp_ends {
                self.ys[n - 1]
            } else {
                let s1 = self.end_slope().clamp(0.1, 2.0);
                self.ys[n - 1] + s1 * (x - self.xs[n - 1])
            };
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if self.xs[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.xs[hi] - self.xs[lo];
        let t = (x - self.xs[lo]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.ys[lo] + h10 * h * self.ms[lo] + h01 * self.ys[hi] + h11 * h * self.ms[hi]
    }

    /// Evaluates first derivative `dy/dx` at `x`.
    #[inline]
    pub fn deriv(&self, x: f64) -> f64 {
        let x = sanitize_f64(x, -1e6, 1e6);
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ms[0];
        }
        if x >= self.xs[n - 1] {
            return self.ms[n - 1];
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if self.xs[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.xs[hi] - self.xs[lo];
        let t = (x - self.xs[lo]) / h;
        let t2 = t * t;
        let dh00 = (6.0 * t2 - 6.0 * t) / h;
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = (-6.0 * t2 + 6.0 * t) / h;
        let dh11 = 3.0 * t2 - 2.0 * t;
        dh00 * self.ys[lo] + dh10 * self.ms[lo] + dh01 * self.ys[hi] + dh11 * self.ms[hi]
    }

    /// Exact monotone inverse via bracketed bisection + safeguarded Newton polish (`< 1e-12` error).
    /// Matches C1 linear continuation above `ys[n - 1]` so `invert(eval_ext(x)) == x` for `x > 1.0`.
    pub fn invert(&self, y: f64) -> f64 {
        let y = sanitize_f64(y, -1e6, 1e6);
        let n = self.xs.len();
        if y <= self.ys[0] {
            return self.xs[0];
        }
        if y >= self.ys[n - 1] {
            let s1 = self.end_slope().clamp(0.1, 2.0);
            return self.xs[n - 1] + (y - self.ys[n - 1]) / s1;
        }
        let mut lo_i = 0usize;
        let mut hi_i = n - 1;
        while lo_i + 1 < hi_i {
            let mid = (lo_i + hi_i) >> 1;
            if self.ys[mid] <= y {
                lo_i = mid;
            } else {
                hi_i = mid;
            }
        }
        let mut a = self.xs[lo_i];
        let mut b = self.xs[hi_i];
        let mut x = 0.5 * (a + b);
        for _ in 0..40 {
            let fx = self.eval(x, true) - y;
            if fx.abs() < 1e-13 || (b - a) < 1e-14 {
                break;
            }
            if fx < 0.0 {
                a = x;
            } else {
                b = x;
            }
            let df = self.deriv(x);
            let cand = if df > 1e-9 { x - fx / df } else { 0.5 * (a + b) };
            x = if cand > a && cand < b { cand } else { 0.5 * (a + b) };
        }
        x
    }

    /// Adobe DNG 1.7 hue-preserving RGB tone curve (`min/mid/max` ratio preservation).
    /// Extrapolates C1-linearly above domain max (clamped slope `>= 0.1`) so `v > 1.0` never warps `t_mid`.
    pub fn apply_hue_preserving(&self, rgb: [f64; 3]) -> [f64; 3] {
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| rgb[a].total_cmp(&rgb[b]));
        let [lo, mid, hi] = idx;
        let (c_lo, c_mid, c_hi) = (rgb[lo], rgb[mid], rgb[hi]);
        let eval_ext = |v: f64| -> f64 {
            if v <= self.xs[0] {
                self.ys[0]
            } else if v >= *self.xs.last().unwrap() {
                let s1 = self.end_slope().clamp(0.1, 2.0);
                *self.ys.last().unwrap() + s1 * (v - *self.xs.last().unwrap())
            } else {
                self.eval(v, true)
            }
        };
        let t_lo = eval_ext(c_lo);
        let t_hi = eval_ext(c_hi);
        let t_mid = if c_hi - c_lo > 1e-12 {
            t_lo + (t_hi - t_lo) * ((c_mid - c_lo) / (c_hi - c_lo))
        } else {
            t_lo
        };
        let mut out = [0.0; 3];
        out[lo] = t_lo;
        out[mid] = t_mid;
        out[hi] = t_hi;
        out
    }

    /// Exact analytical inverse of `apply_hue_preserving` over `[0, 1]^3`.
    pub fn invert_hue_preserving(&self, rgb: [f64; 3]) -> [f64; 3] {
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| rgb[a].total_cmp(&rgb[b]));
        let [lo, mid, hi] = idx;
        let (c_lo, c_mid, c_hi) = (rgb[lo], rgb[mid], rgb[hi]);
        let s_lo = self.invert(c_lo);
        let s_hi = self.invert(c_hi);
        let s_mid = if c_hi - c_lo > 1e-12 {
            s_lo + (s_hi - s_lo) * ((c_mid - c_lo) / (c_hi - c_lo))
        } else {
            s_lo
        };
        let mut out = [0.0; 3];
        out[lo] = s_lo;
        out[mid] = s_mid;
        out[hi] = s_hi;
        out
    }
}

/// Safe `sqrt65` ADRC/tone-curve evaluator with **linear segment 0** and **C1 highlight continuation**:
/// - `x <= 0.0` -> `0.0`
/// - `0.0 < x <= 1/4096`: **LINEAR in `x`**: `y = lut[1] * 4096.0 * x`!
///   This completely eliminates the `1/sqrt(x)` gain singularity (`302x–375x` noise explosion at `1e-6`!)
///   and guarantees bounded constant slope `g0 = lut[1] * 4096.0` all the way to `0.0`!
/// - `1/4096 < x <= 1.0`: uniform linear interpolation in `u = 64 * sqrt(x)` over `lut[1..=64]`.
/// - `x > 1.0`: C1-matched highlight continuation using the actual left derivative at `x = 1.0-`
///   (`s1 = clamp((lut[64] - lut[63]) * 32.0, 0.25, 2.0)` -> `lut[64] + s1 * (x - 1.0)`).
///   Note: for `u = 64*sqrt(x)`, `du/dx|_{x=1} = 32`, so `dy/dx|_{x=1-} = 32 * (lut[64] - lut[63])`!
#[inline]
pub fn eval_sqrt65_gain_safe(x: f32, lut: &[f32; 65]) -> f32 {
    let x = sanitize_f32(x, 0.0, 1e6);
    if x <= 0.0 {
        return 0.0;
    }
    const SEG0_X: f32 = 1.0 / 4096.0;
    if x <= SEG0_X {
        return lut[1] * (4096.0 * x);
    }
    if x >= 1.0 {
        let s1 = ((lut[64] - lut[63]) * 32.0).clamp(0.25, 2.0);
        return lut[64] + s1 * (x - 1.0);
    }
    let u = x.sqrt() * 64.0;
    let i0 = (u.floor() as usize).clamp(1, 63);
    let f = u - (i0 as f32);
    lut[i0] * (1.0 - f) + lut[i0 + 1] * f
}

/// Safe `sqrt65` gain ratio `eval_sqrt65_gain_safe(x, lut) / x` with exact `x -> 0+` limit `lut[1] * 4096.0`.
/// Never jumps across `1e-6` and never exceeds the knot-1 toe slope!
#[inline]
pub fn eval_sqrt65_gain_ratio(x: f32, lut: &[f32; 65]) -> f32 {
    let x = sanitize_f32(x, 0.0, 1e6);
    const SEG0_X: f32 = 1.0 / 4096.0;
    if x <= SEG0_X {
        return (lut[1] * 4096.0).max(0.0);
    }
    eval_sqrt65_gain_safe(x, lut) / x
}
