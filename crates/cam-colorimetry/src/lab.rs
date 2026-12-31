//! Exact CIE 1976 L*a*b* and CIEDE2000 (Sharma et al. 2005) color difference.
//!
//! Uses exact rational CIE constants `epsilon = 216/24389 = (6/29)^3` and
//! `kappa_div_116 = 841/108 = (1/3)*(29/6)^2` (zero step discontinuity at `t = epsilon`),
//! and matches each `GamutSpace`'s exact native whitepoint so `rgb_to_lab([1,1,1]) == [100, 0, 0]`.

use crate::primaries::GamutSpace;
use crate::whitepoint::mat3_vec_f64;

/// Exact CIE Lab piecewise constants (zero C0/C1 discontinuity at `CIE_EPSILON`).
pub const CIE_EPSILON: f64 = 216.0 / 24389.0; // (6/29)^3 = 0.008856451679035631
pub const CIE_KAPPA_DIV_116: f64 = 841.0 / 108.0; // (1/3)*(29/6)^2 = 7.787037037037037
pub const CIE_OFFSET: f64 = 16.0 / 116.0; // 4/29

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > CIE_EPSILON {
        t.cbrt()
    } else {
        CIE_KAPPA_DIV_116 * t + CIE_OFFSET
    }
}

/// Converts CIE XYZ to CIE L*a*b* relative to `ref_white_xyz` (`Y = 1.0`).
#[inline]
pub fn xyz_to_lab(xyz: [f64; 3], ref_white_xyz: [f64; 3]) -> [f64; 3] {
    let fx = lab_f(xyz[0] / ref_white_xyz[0]);
    let fy = lab_f(xyz[1] / ref_white_xyz[1]);
    let fz = lab_f(xyz[2] / ref_white_xyz[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Converts linear RGB in `space` to CIE L*a*b* relative to `space`'s exact whitepoint.
/// Guaranteed: `linear_rgb_to_lab([1.0, 1.0, 1.0], space) == [100.0, 0.0, 0.0]` to `< 1e-12`!
#[inline]
pub fn linear_rgb_to_lab(rgb: [f64; 3], space: GamutSpace) -> [f64; 3] {
    let xyz = mat3_vec_f64(space.rgb_to_xyz_f64(), rgb);
    xyz_to_lab(xyz, space.white_xyz())
}

/// Exact CIEDE2000 perceptual color difference (`kL = kC = kH = 1.0`, Sharma et al. 2005).
pub fn delta_e_2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);
    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + 25.0f64.powi(7))).sqrt());
    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = a1p.hypot(b1);
    let c2p = a2p.hypot(b2);
    let hp = |ap: f64, b: f64| -> f64 {
        if ap.abs() < 1e-12 && b.abs() < 1e-12 {
            0.0
        } else {
            let deg = b.atan2(ap).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    };
    let h1p = hp(a1p, b1);
    let h2p = hp(a2p, b2);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp = if c1p * c2p < 1e-12 {
        0.0
    } else {
        let dh = h2p - h1p;
        if dh.abs() <= 180.0 {
            dh
        } else if dh > 180.0 {
            dh - 360.0
        } else {
            dh + 360.0
        }
    };
    let d_big_hp = 2.0 * (c1p * c2p).sqrt() * (0.5 * dhp).to_radians().sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1p + c2p);
    let h_bar_p = if c1p * c2p < 1e-12 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * (h1p + h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-((h_bar_p - 275.0) / 25.0).powi(2)).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let r_c = 2.0 * (c_bar_p7 / (c_bar_p7 + 25.0f64.powi(7))).sqrt();
    let lm50_sq = (l_bar_p - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * lm50_sq) / (20.0 + lm50_sq).sqrt();
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let tl = dlp / s_l;
    let tc = dcp / s_c;
    let th = d_big_hp / s_h;
    (tl * tl + tc * tc + th * th + r_t * tc * th).max(0.0).sqrt()
}
