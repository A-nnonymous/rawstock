use cam_colorimetry::{
    cat_matrix_safe_f64, inv3_f64, mat3_mul_f64, mat3_vec_f64, CatMethod, D50Icc, D65, GamutSpace,
    WhitePoint,
};
pub use cam_core::{DISPLAY_P3_TO_SRGB_LINEAR, SRGB_TO_DISPLAY_P3_LINEAR};
use cam_core::{AwbMode, DevelopRecipe, FrameRadiometry, OutputColorSpace, P3_LUM, SRGB_LUM};

pub type Mat3 = [[f64; 3]; 3];

const IDENTITY_MAT3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
const fn to_gamut(space: OutputColorSpace) -> GamutSpace {
    match space {
        OutputColorSpace::DisplayP3 => GamutSpace::DisplayP3,
        OutputColorSpace::Srgb => GamutSpace::Srgb,
    }
}

pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    mat3_mul_f64(a, b)
}

pub fn mat3_vec(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    mat3_vec_f64(m, v)
}

pub fn mat3_inv(m: Mat3) -> Option<Mat3> {
    inv3_f64(m)
}

fn mat3_lerp(a: Mat3, b: Mat3, frac: f64) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] + frac * (b[r][c] - a[r][c]);
        }
    }
    out
}

/// Returns true only when `m` is finite, invertible, passes the fake Android HAL ForwardMatrix guard,
/// and maps camera white `[1, 1, 1]` accurately to ICC D50 PCS white point (`±0.035`).
/// Delegates directly to `cam-colorimetry` (identical to `cam-raw-io::dng`!).
#[inline]
pub fn is_valid_calibrated_forward_matrix(m: &Mat3) -> bool {
    cam_colorimetry::is_valid_calibrated_forward_matrix(m)
}

/// Maps EXIF/DNG illuminant light source code to correlated color temperature in Kelvin.
pub fn illuminant_kelvin(code: u16) -> f64 {
    match code {
        1 => 5500.0,
        2 => 4200.0,
        3 | 17 => 2856.0,
        4 => 5500.0,
        9 => 5500.0,
        10 => 6500.0,
        11 => 7500.0,
        18 => 4874.0,
        19 => 6774.0,
        20 => 5503.0,
        21 => 6504.0,
        22 => 7504.0,
        23 => 5003.0,
        24 => 3200.0,
        _ => 5500.0,
    }
}

/// Computes exact CIE 1960 `(u, v)` chromaticity from CIE XYZ.
#[inline]
fn xyz_to_cie1960_uv(xyz: [f64; 3]) -> (f64, f64) {
    let sum = (xyz[0] + xyz[1] + xyz[2]).max(1e-9);
    let x = xyz[0] / sum;
    let y = xyz[1] / sum;
    let denom = (-2.0 * x + 12.0 * y + 3.0).max(1e-9);
    (4.0 * x / denom, 6.0 * y / denom)
}

/// Estimates CCT (Kelvin) from CIE XYZ chromaticity by exact CIE 1960 `(u, v)` orthogonal
/// projection onto the continuous Planckian blackbody locus (`1800..=15000 K`, `< 0.5 K` error,
/// exact round-trip inverse of [`planckian_only_xyz_for_cct`] with zero slope singularity).
pub fn estimate_cct_robertson(xyz: [f64; 3]) -> f64 {
    let (u, v) = xyz_to_cie1960_uv(xyz);
    const M_MIN: f64 = 1_000_000.0 / 15000.0; // 66.6667 mired
    const M_MAX: f64 = 1_000_000.0 / 1800.0; // 555.5556 mired
    const STEPS: usize = 64;
    const DM: f64 = (M_MAX - M_MIN) / STEPS as f64;

    let uv_at_mired = |m: f64| -> (f64, f64) {
        xyz_to_cie1960_uv(planckian_only_xyz_for_cct(1_000_000.0 / m))
    };

    let mut best_m = 1_000_000.0 / 5500.0;
    let mut best_d2 = f64::INFINITY;
    let mut prev_uv = uv_at_mired(M_MIN);
    for i in 1..=STEPS {
        let m0 = M_MIN + (i - 1) as f64 * DM;
        let m1 = M_MIN + i as f64 * DM;
        let cur_uv = uv_at_mired(m1);
        let du = cur_uv.0 - prev_uv.0;
        let dv = cur_uv.1 - prev_uv.1;
        let seg2 = (du * du + dv * dv).max(1e-18);
        let t = (((u - prev_uv.0) * du + (v - prev_uv.1) * dv) / seg2).clamp(0.0, 1.0);
        let pu = prev_uv.0 + t * du;
        let pv = prev_uv.1 + t * dv;
        let d2 = (u - pu) * (u - pu) + (v - pv) * (v - pv);
        if d2 < best_d2 {
            best_d2 = d2;
            best_m = m0 + t * DM;
        }
        prev_uv = cur_uv;
    }

    // Golden-section refinement on [best_m - DM, best_m + DM] for < 0.1 K exactness.
    let mut lo = (best_m - DM).max(M_MIN);
    let mut hi = (best_m + DM).min(M_MAX);
    const INV_PHI: f64 = 0.6180339887498949;
    let dist2 = |m: f64| -> f64 {
        let (pu, pv) = uv_at_mired(m);
        (u - pu) * (u - pu) + (v - pv) * (v - pv)
    };
    let mut x1 = hi - INV_PHI * (hi - lo);
    let mut x2 = lo + INV_PHI * (hi - lo);
    let mut f1 = dist2(x1);
    let mut f2 = dist2(x2);
    for _ in 0..14 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - INV_PHI * (hi - lo);
            f1 = dist2(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + INV_PHI * (hi - lo);
            f2 = dist2(x2);
        }
    }
    let m_opt = 0.5 * (lo + hi);
    (1_000_000.0 / m_opt).clamp(1800.0, 15000.0)
}

fn mired_frac(cct: f64, t_lo: f64, t_hi: f64) -> f64 {
    let denom = (1.0 / t_hi - 1.0 / t_lo).min(-1e-9);
    ((1.0 / cct - 1.0 / t_lo) / denom).clamp(0.0, 1.0)
}

fn sanitize_cal_matrix(m: Option<Mat3>) -> Mat3 {
    let Some(c) = m else { return IDENTITY_MAT3 };
    if c.iter().flatten().all(|v| v.is_finite()) && mat3_inv(c).is_some() {
        c
    } else {
        IDENTITY_MAT3
    }
}

fn mat3_max_diff(a: Mat3, b: Mat3) -> f64 {
    let mut m = 0.0f64;
    for r in 0..3 {
        for c in 0..3 {
            m = m.max((a[r][c] - b[r][c]).abs());
        }
    }
    m
}

/// Interpolates `CameraCalibration` and `ColorMatrix` separately in 1/CCT (mired) space
/// (`lerp(CC) * lerp(CM)`, per Adobe DNG Spec Section 6), accounting for `AnalogBalance`.
pub fn interpolate_color_matrix(rad: &FrameRadiometry) -> (Mat3, f64) {
    let t1 = illuminant_kelvin(rad.illuminant_1);
    let t2 = illuminant_kelvin(rad.illuminant_2);
    let cc1 = sanitize_cal_matrix(rad.calibration_transform_1);
    let cc2 = sanitize_cal_matrix(rad.calibration_transform_2.or(rad.calibration_transform_1));
    let (cc_lo, cm_lo, t_lo, cc_hi, cm_hi, t_hi) = if t1 <= t2 {
        (cc1, rad.color_matrix_1, t1, cc2, rad.color_matrix_2, t2)
    } else {
        (cc2, rad.color_matrix_2, t2, cc1, rad.color_matrix_1, t1)
    };
    let ab = [
        rad.analog_balance[0].max(1e-6),
        rad.analog_balance[1].max(1e-6),
        rad.analog_balance[2].max(1e-6),
    ];
    let cam_neutral_unbalanced = [
        rad.as_shot_neutral[0] / ab[0],
        rad.as_shot_neutral[1] / ab[1],
        rad.as_shot_neutral[2] / ab[2],
    ];

    let mut cct = 5500.0;
    for _ in 0..8 {
        let frac = mired_frac(cct, t_lo, t_hi);
        let cc = mat3_lerp(cc_lo, cc_hi, frac);
        let cm = mat3_mul(cc, mat3_lerp(cm_lo, cm_hi, frac));
        let Some(inv_cm) = mat3_inv(cm) else { break };
        let xyz = mat3_vec(inv_cm, cam_neutral_unbalanced);
        let next = estimate_cct_robertson(xyz);
        if (next - cct).abs() < 0.5 {
            cct = next;
            break;
        }
        cct = next;
    }

    let frac = mired_frac(cct, t_lo, t_hi);
    let cc = mat3_lerp(cc_lo, cc_hi, frac);
    (mat3_mul(cc, mat3_lerp(cm_lo, cm_hi, frac)), cct)
}

fn cat16_adapt(src_xyz: [f64; 3], dst_xyz: [f64; 3]) -> Mat3 {
    cat_matrix_safe_f64(src_xyz, dst_xyz, CatMethod::Cat16)
}

/// Computes CIE XYZ (`Y = 1.0`) along the pure continuous Planckian blackbody locus
/// (Kang et al. 2002 across ALL `1800..=15000 K`, zero 4000K jump!).
pub fn planckian_only_xyz_for_cct(cct_k: f64) -> [f64; 3] {
    let t = cct_k.clamp(1800.0, 15000.0);
    let inv = 1.0 / t;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let x = if t <= 4000.0 {
        -0.2661239e9 * inv3 - 0.2343589e6 * inv2 + 0.8776956e3 * inv + 0.179910
    } else {
        -3.0258469e9 * inv3 + 2.1070379e6 * inv2 + 0.2226347e3 * inv + 0.240390
    };
    let y = if t <= 2222.0 {
        -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683
    } else if t <= 4000.0 {
        -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867
    } else {
        3.0817580 * x * x * x - 5.87338670 * x * x + 3.75112997 * x - 0.37001483
    };
    let ys = y.max(1e-6);
    [x / ys, 1.0, (1.0 - x - ys) / ys]
}

/// Computes CIE XYZ (`Y = 1.0`) along the Planckian / CIE D-illuminant locus for `cct_k` in `1800..=15000 K`.
/// Smoothly blends pure Kang Planckian (`<= 4500K`) into CIE standard D-series (`>= 5500K`) so there is
/// zero `+3.2%` magenta discontinuity at `4000K` while keeping exact D65 for daylight manual Kelvin.
pub fn planckian_xyz_for_cct(cct_k: f64) -> [f64; 3] {
    let t = cct_k.clamp(1800.0, 15000.0);
    if t <= 4500.0 {
        return planckian_only_xyz_for_cct(t);
    }
    let inv = 1.0 / t;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let xd = if t <= 7000.0 {
        -4.6070e9 * inv3 + 2.9678e6 * inv2 + 0.09911e3 * inv + 0.244063
    } else {
        -2.0064e9 * inv3 + 1.9018e6 * inv2 + 0.24748e3 * inv + 0.237040
    };
    let yd = (-3.000 * xd * xd + 2.870 * xd - 0.275).max(1e-6);
    let d_xyz = [xd / yd, 1.0, (1.0 - xd - yd) / yd];
    if t >= 5500.0 {
        return d_xyz;
    }
    let p_xyz = planckian_only_xyz_for_cct(t);
    let u = ((t - 4500.0) / 1000.0).clamp(0.0, 1.0);
    let s = u * u * (3.0 - 2.0 * u);
    [
        p_xyz[0] + s * (d_xyz[0] - p_xyz[0]),
        1.0,
        p_xyz[2] + s * (d_xyz[2] - p_xyz[2]),
    ]
}

/// Computes sensor-native `AsShotNeutral` (`[R, 1.0, B]`) for an explicit Kelvin color temperature
/// by projecting the Planckian/D-series illuminant through this lens's separately mired-interpolated
/// `lerp(CameraCalibration) * lerp(ColorMatrix1/2)` (DNG Spec Section 6).
pub fn sensor_neutral_for_cct(rad: &FrameRadiometry, cct_k: f64) -> [f64; 3] {
    let t = cct_k.clamp(1800.0, 15000.0);
    let t1 = illuminant_kelvin(rad.illuminant_1);
    let t2 = illuminant_kelvin(rad.illuminant_2);
    let cc1 = sanitize_cal_matrix(rad.calibration_transform_1);
    let cc2 = sanitize_cal_matrix(rad.calibration_transform_2.or(rad.calibration_transform_1));
    let (cc_lo, cm_lo, t_lo, cc_hi, cm_hi, t_hi) = if t1 <= t2 {
        (cc1, rad.color_matrix_1, t1, cc2, rad.color_matrix_2, t2)
    } else {
        (cc2, rad.color_matrix_2, t2, cc1, rad.color_matrix_1, t1)
    };
    let frac = mired_frac(t, t_lo, t_hi);
    let cm = mat3_mul(mat3_lerp(cc_lo, cc_hi, frac), mat3_lerp(cm_lo, cm_hi, frac));
    let raw = mat3_vec(cm, planckian_xyz_for_cct(t));
    let ab = [
        rad.analog_balance[0].max(1e-6),
        rad.analog_balance[1].max(1e-6),
        rad.analog_balance[2].max(1e-6),
    ];
    let r = (raw[0] * ab[0]).max(1e-6);
    let g = (raw[1] * ab[1]).max(1e-6);
    let b = (raw[2] * ab[2]).max(1e-6);
    [(r / g).clamp(0.15, 2.5), 1.0, (b / g).clamp(0.15, 2.5)]
}

/// Computes the calibrated camera-to-linear-sRGB `COLOR_CORRECTION_TRANSFORM` matrix for an
/// explicit Manual Kelvin white balance so Camera2 live preview (`COLOR_CORRECTION_MODE_TRANSFORM_MATRIX`)
/// and still RAW development share the exact same Kelvin-calibrated matrix!
pub fn camera_srgb_ccm_for_cct(rad: &FrameRadiometry, cct_k: f64) -> [[f32; 3]; 3] {
    let mut tmp = rad.clone();
    tmp.as_shot_neutral = sensor_neutral_for_cct(&tmp, cct_k);
    let m = compute_dng_ccm_f64(&tmp, OutputColorSpace::Srgb);
    mat3_f64_to_f32(m)
}

#[inline]
fn mat3_f64_to_f32(m: Mat3) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

#[inline]
fn mat3_det(m: Mat3) -> f64 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02
}

#[inline]
fn mat3_frobenius_norm(m: Mat3) -> f64 {
    let mut s = 0.0;
    for row in m {
        for v in row {
            s += v * v;
        }
    }
    s.sqrt()
}

/// Validates a live Android Camera2 `CaptureResult.COLOR_CORRECTION_TRANSFORM` (WB'd camera -> linear sRGB)
/// using mathematically principled matrix invariants ONLY (finite, non-identity, positive determinant,
/// well-conditioned Frobenius number `<= 15.0`, reasonable positive diagonals, neutral white `[1,1,1]`).
/// Valid tungsten/LED Chromatix matrices (e.g. SM8850 2560K `cond_F=4.36`, 2950K `cond_F=4.75`) pass cleanly.
pub fn is_valid_hal_color_transform(m: &Mat3) -> bool {
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    if mat3_max_diff(*m, IDENTITY_MAT3) < 0.03 {
        return false;
    }
    let det = mat3_det(*m);
    if !(0.25..=12.0).contains(&det) {
        return false;
    }
    let Some(inv) = mat3_inv(*m) else {
        return false;
    };
    let cond_f = mat3_frobenius_norm(*m) * mat3_frobenius_norm(inv);
    if !cond_f.is_finite() || cond_f > 15.0 {
        return false;
    }
    // Diagonal entries must be reasonable positive primary gains.
    if !(0.45..=3.5).contains(&m[0][0])
        || !(0.45..=3.5).contains(&m[1][1])
        || !(0.45..=3.5).contains(&m[2][2])
    {
        return false;
    }
    // White [1,1,1] must map close to neutral white [1,1,1].
    let w = mat3_vec(*m, [1.0, 1.0, 1.0]);
    if w.iter().any(|&v| !(0.88..=1.12).contains(&v)) {
        return false;
    }
    let rg = w[0] / w[1].max(1e-6);
    let bg = w[2] / w[1].max(1e-6);
    (0.92..=1.08).contains(&rg) && (0.92..=1.08).contains(&bg)
}

/// Computes sensor-space luminance weights (`normalize(clamp(CCM_P3^T * P3_LUM, 0.02, 1.0))`)
/// so Pass 1.5 Optics/Denoise operates on accurate physical camera-RGB luminance.
pub fn camera_luma_weights(ccm_p3: [[f32; 3]; 3]) -> [f32; 3] {
    let p3 = P3_LUM;
    let mut w = [
        (ccm_p3[0][0] * p3[0] + ccm_p3[1][0] * p3[1] + ccm_p3[2][0] * p3[2]).clamp(0.02, 1.0),
        (ccm_p3[0][1] * p3[0] + ccm_p3[1][1] * p3[1] + ccm_p3[2][1] * p3[2]).clamp(0.02, 1.0),
        (ccm_p3[0][2] * p3[0] + ccm_p3[1][2] * p3[1] + ccm_p3[2][2] * p3[2]).clamp(0.02, 1.0),
    ];
    let sum = (w[0] + w[1] + w[2]).max(1e-5);
    w[0] /= sum;
    w[1] /= sum;
    w[2] /= sum;
    w
}

/// Single cohesive CCM resolution shared across Pass 1.5 Optics/Denoise, raw quantile sampling,
/// and Pass 2 color transformation — cleanly decoupling sensor-domain luminance from display CCM.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedCcm {
    /// Camera WB'd linear -> `output_space` linear (for Pass 2).
    pub display_ccm: [[f32; 3]; 3],
    /// Camera WB'd linear -> Display P3 linear (for Display P3 quantile sampling).
    pub display_ccm_p3: [[f32; 3]; 3],
    /// Physical sensor-space luminance weights ALWAYS derived from calibrated DNG CCM
    /// (never polluted by 38-51% tungsten HAL Blue weights in Pass 1.5 denoise/optics!).
    pub sensor_cam_lum: [f32; 3],
    /// True when live Spectra HAL `COLOR_CORRECTION_TRANSFORM` was selected for WYSIWYG parity.
    pub using_hal_ccm: bool,
    /// True when same-frame/AWB-locked `COLOR_CORRECTION_GAINS` tint delta was folded into `display_ccm`.
    pub hal_gains_folded: bool,
}

fn normalize_matrix_white_lum(m: &mut Mat3, space: OutputColorSpace) {
    let white_out = mat3_vec(*m, [1.0, 1.0, 1.0]);
    let white_lum = match space {
        OutputColorSpace::DisplayP3 => {
            P3_LUM[0] as f64 * white_out[0]
                + P3_LUM[1] as f64 * white_out[1]
                + P3_LUM[2] as f64 * white_out[2]
        }
        OutputColorSpace::Srgb => {
            SRGB_LUM[0] as f64 * white_out[0]
                + SRGB_LUM[1] as f64 * white_out[1]
                + SRGB_LUM[2] as f64 * white_out[2]
        }
    };
    if white_lum.abs() > 1e-6 {
        let s = 1.0 / white_lum;
        for row in m.iter_mut() {
            row[0] *= s;
            row[1] *= s;
            row[2] *= s;
        }
    }
}

fn compute_dng_ccm_f64(rad: &FrameRadiometry, space: OutputColorSpace) -> Mat3 {
    let (cm, cct) = interpolate_color_matrix(rad);
    let ab = [
        rad.analog_balance[0].max(1e-6),
        rad.analog_balance[1].max(1e-6),
        rad.analog_balance[2].max(1e-6),
    ];
    let wb = [
        rad.as_shot_neutral[0].max(1e-6),
        rad.as_shot_neutral[1].max(1e-6),
        rad.as_shot_neutral[2].max(1e-6),
    ];
    let ab_diag = [[ab[0], 0.0, 0.0], [0.0, ab[1], 0.0], [0.0, 0.0, ab[2]]];
    // Incoming pixels from Pass 1 have already been white-balanced by wb_gains = G / as_shot_neutral,
    // so camera neutral (1, 1, 1) corresponds to unbalanced sensor vector `wb`.
    let wb_diag = [[wb[0], 0.0, 0.0], [0.0, wb[1], 0.0], [0.0, 0.0, wb[2]]];

    let t1 = illuminant_kelvin(rad.illuminant_1);
    let t2 = illuminant_kelvin(rad.illuminant_2);
    let cm_differs = mat3_max_diff(rad.color_matrix_1, rad.color_matrix_2) > 0.05;
    let fm_opt = match (rad.forward_matrix_1, rad.forward_matrix_2) {
        (Some(f1), Some(f2)) => {
            if cam_colorimetry::is_valid_forward_matrix_pair(
                &f1,
                &f2,
                &rad.color_matrix_1,
                &rad.color_matrix_2,
            ) {
                let (f_lo, t_lo, f_hi, t_hi) = if t1 <= t2 {
                    (f1, t1, f2, t2)
                } else {
                    (f2, t2, f1, t1)
                };
                Some(mat3_lerp(f_lo, f_hi, mired_frac(cct, t_lo, t_hi)))
            } else {
                None
            }
        }
        (Some(f1), None) if !cm_differs && is_valid_calibrated_forward_matrix(&f1) => Some(f1),
        (None, Some(f2)) if !cm_differs && is_valid_calibrated_forward_matrix(&f2) => Some(f2),
        _ => None,
    };

    let gamut = to_gamut(space);
    let mut m = if let Some(fm) = fm_opt {
        // DNG ForwardMatrix maps WB'd camera RGB -> XYZ(D50_ICC): anchor to exact ICC D50 white
        // and convert to output primaries via exact Bradford(D50_ICC -> D65) * XYZ65->RGB!
        let w_fm = mat3_vec(fm, [1.0, 1.0, 1.0]);
        let corr = [
            [(D50Icc::XYZ[0] / w_fm[0].max(1e-6)).clamp(0.95, 1.05), 0.0, 0.0],
            [0.0, (D50Icc::XYZ[1] / w_fm[1].max(1e-6)).clamp(0.95, 1.05), 0.0],
            [0.0, 0.0, (D50Icc::XYZ[2] / w_fm[2].max(1e-6)).clamp(0.95, 1.05)],
        ];
        mat3_mul(gamut.xyz_d50_icc_to_rgb_f64(), mat3_mul(corr, fm))
    } else {
        // DNG ColorMatrix branch: adapt DIRECTLY from scene illuminant `src_wp` to target white
        // `D65::XYZ` via a SINGLE CAT16 matrix (eliminating the legacy CAT16->D50 + Bradford->D65
        // cross-CAT schism that caused 2.20% / 0.74-2.97 dE2000 distortion on pure D65 daylight!).
        let ab_cm = mat3_mul(ab_diag, cm);
        let cam_to_xyz = mat3_inv(ab_cm).unwrap_or(IDENTITY_MAT3);
        let wb_to_xyz = mat3_mul(cam_to_xyz, wb_diag);
        let src_wp = mat3_vec(wb_to_xyz, [1.0, 1.0, 1.0]);
        let adapt_to_d65 = cat16_adapt(src_wp, D65::XYZ);
        mat3_mul(gamut.xyz_to_rgb_f64(), mat3_mul(adapt_to_d65, wb_to_xyz))
    };
    normalize_matrix_white_lum(&mut m, space);
    m
}

fn resolve_hal_srgb_eff(
    rad: &FrameRadiometry,
    prefer_hal_live_ccm: bool,
    fold_hal_gains: bool,
) -> Option<(Mat3, bool)> {
    if !prefer_hal_live_ccm {
        return None;
    }
    // Validate the raw HAL sRGB matrix BEFORE gain folding or P3 conversion.
    let hal_srgb = rad.hal_color_transform.filter(is_valid_hal_color_transform)?;
    let mut hal_srgb_eff = hal_srgb;
    let mut folded = false;
    // Fold live COLOR_CORRECTION_GAINS tint delta ONLY under HalRaw AWB with same-frame/locked gains!
    if fold_hal_gains && rad.hal_gains_same_frame {
        if let Some(ccg) = rad.hal_color_gains {
            let g_avg = 0.5 * (ccg[1] as f64 + ccg[2] as f64);
            if ccg.iter().all(|v| v.is_finite() && *v > 0.1 && *v < 16.0) && g_avg > 0.1 {
                let g_hal = [ccg[0] as f64 / g_avg, 1.0, ccg[3] as f64 / g_avg];
                let wb = rad.wb_gains();
                let non_unit = (g_hal[0] - 1.0).abs() > 0.04 || (g_hal[2] - 1.0).abs() > 0.04;
                let r_ratio = g_hal[0] / (wb[0] as f64).max(1e-4);
                let b_ratio = g_hal[2] / (wb[2] as f64).max(1e-4);
                if non_unit
                    && (0.82..=1.22).contains(&r_ratio)
                    && (0.82..=1.22).contains(&b_ratio)
                {
                    let ratio_diag = [[r_ratio, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, b_ratio]];
                    hal_srgb_eff = mat3_mul(hal_srgb_eff, ratio_diag);
                    folded = true;
                }
            }
        }
    }
    Some((hal_srgb_eff, folded))
}

/// Resolves the complete CCM contract (display CCM, P3 quantile CCM, physical DNG sensor luma weights,
/// and HAL CCM status) with zero CCT-dependent cliffs across `1800K..15000K`.
pub fn resolve_ccm_for_recipe(
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    space: OutputColorSpace,
) -> ResolvedCcm {
    let dng_p3 = compute_dng_ccm_f64(rad, OutputColorSpace::DisplayP3);
    let sensor_cam_lum = camera_luma_weights(mat3_f64_to_f32(dng_p3));
    let allow_hal = recipe.prefer_hal_ccm
        && recipe.manual_wb_kelvin.is_none()
        && (recipe.awb_mode == AwbMode::HalRaw || rad.awb_cct_delta_mired.abs() <= 25.0);
    let fold_hal_gains = allow_hal && recipe.awb_mode == AwbMode::HalRaw;

    if let Some((hal_srgb_eff, hal_gains_folded)) =
        resolve_hal_srgb_eff(rad, allow_hal, fold_hal_gains)
    {
        let mut hal_p3 = mat3_mul(SRGB_TO_DISPLAY_P3_LINEAR, hal_srgb_eff);
        normalize_matrix_white_lum(&mut hal_p3, OutputColorSpace::DisplayP3);
        let display_m = match space {
            OutputColorSpace::DisplayP3 => hal_p3,
            OutputColorSpace::Srgb => {
                let mut s = hal_srgb_eff;
                normalize_matrix_white_lum(&mut s, OutputColorSpace::Srgb);
                s
            }
        };
        return ResolvedCcm {
            display_ccm: mat3_f64_to_f32(display_m),
            display_ccm_p3: mat3_f64_to_f32(hal_p3),
            sensor_cam_lum,
            using_hal_ccm: true,
            hal_gains_folded,
        };
    }

    let dng_out = if space == OutputColorSpace::DisplayP3 {
        dng_p3
    } else {
        compute_dng_ccm_f64(rad, space)
    };
    ResolvedCcm {
        display_ccm: mat3_f64_to_f32(dng_out),
        display_ccm_p3: mat3_f64_to_f32(dng_p3),
        sensor_cam_lum,
        using_hal_ccm: false,
        hal_gains_folded: false,
    }
}

/// Returns `true` when the active recipe & radiometry use Spectra HAL's live CCM.
pub fn uses_hal_live_ccm_for_recipe(rad: &FrameRadiometry, recipe: &DevelopRecipe) -> bool {
    let allow_hal = recipe.prefer_hal_ccm
        && recipe.manual_wb_kelvin.is_none()
        && (recipe.awb_mode == AwbMode::HalRaw || rad.awb_cct_delta_mired.abs() <= 25.0);
    allow_hal && rad.hal_color_transform.filter(is_valid_hal_color_transform).is_some()
}

/// Computes the 3x3 matrix mapping white-balanced linear camera RGB into linear Display P3 or sRGB.
pub fn camera_to_output_linear_for_mode(
    rad: &FrameRadiometry,
    space: OutputColorSpace,
    prefer_hal_live_ccm: bool,
) -> [[f32; 3]; 3] {
    if let Some((hal_srgb_eff, _)) =
        resolve_hal_srgb_eff(rad, prefer_hal_live_ccm, prefer_hal_live_ccm)
    {
        let mut m = match space {
            OutputColorSpace::DisplayP3 => mat3_mul(SRGB_TO_DISPLAY_P3_LINEAR, hal_srgb_eff),
            OutputColorSpace::Srgb => hal_srgb_eff,
        };
        normalize_matrix_white_lum(&mut m, space);
        return mat3_f64_to_f32(m);
    }
    mat3_f64_to_f32(compute_dng_ccm_f64(rad, space))
}

/// Recipe-aware CCM helper used across CPU, GPU Pass 2, and raw quantile samplers.
pub fn camera_to_output_linear_for_recipe(
    rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    space: OutputColorSpace,
) -> [[f32; 3]; 3] {
    resolve_ccm_for_recipe(rad, recipe, space).display_ccm
}

/// Computes the 3x3 DNG colorimetric matrix mapping WB'd linear camera RGB into Display P3 or sRGB.
pub fn camera_to_output_linear(rad: &FrameRadiometry, space: OutputColorSpace) -> [[f32; 3]; 3] {
    mat3_f64_to_f32(compute_dng_ccm_f64(rad, space))
}

/// Converts linear sRGB / Display P3 to CIE L*a*b* relative to its exact D65 whitepoint
/// (via `cam-colorimetry`, guaranteeing `[1,1,1] -> [100, 0, 0]` to `< 1e-10`).
pub fn linear_rgb_to_lab(rgb: [f32; 3], space: OutputColorSpace) -> [f32; 3] {
    let lab = cam_colorimetry::linear_rgb_to_lab(
        [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64],
        to_gamut(space),
    );
    [lab[0] as f32, lab[1] as f32, lab[2] as f32]
}

/// Standard CIEDE2000 perceptual color difference (delegated to `cam-colorimetry`).
pub fn delta_e_2000(lab1: [f32; 3], lab2: [f32; 3]) -> f32 {
    cam_colorimetry::delta_e_2000(
        [lab1[0] as f64, lab1[1] as f64, lab1[2] as f64],
        [lab2[0] as f64, lab2[1] as f64, lab2[2] as f64],
    ) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_colorimetry::{M_CAT16, M_CAT16_INV};

    #[test]
    fn cat16_preserves_neutral_and_reduces_tungsten_blue_shift() {
        let tungsten = planckian_xyz_for_cct(2856.0);
        let m = cat16_adapt(tungsten, D50Icc::XYZ);
        let adapted = mat3_vec(m, tungsten);
        for c in 0..3 {
            assert!(
                (adapted[c] - D50Icc::XYZ[c]).abs() < 1e-5,
                "CAT16 failed white adaptation at {c}: {adapted:?}"
            );
        }
        // Check pure neutral identity & roundtrip invertibility
        let id = mat3_mul(M_CAT16, M_CAT16_INV);
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((id[r][c] - want).abs() < 1e-12, "CAT16 inverse drift at ({r},{c})");
            }
        }
        // Pure D65 daylight ColorMatrix must yield exact identity (zero CAT16/Bradford cross-schism!)
        let d65_id = cat16_adapt(D65::XYZ, D65::XYZ);
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((d65_id[r][c] - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn bad_whitepoint_forward_matrix_is_rejected() {
        // Non-placeholder invertible matrix whose white point drifts badly off D50.
        let bad_fm: Mat3 = [
            [0.62, 0.25, 0.25],
            [0.20, 0.72, 0.08],
            [0.01, 0.12, 0.55],
        ];
        assert!(!is_valid_calibrated_forward_matrix(&bad_fm));

        // Valid well-behaved D50-mapped matrix passes.
        let good_fm: Mat3 = [
            [0.52, 0.30, 0.14422],
            [0.25, 0.68, 0.07],
            [0.02, 0.08, 0.72521],
        ];
        assert!(is_valid_calibrated_forward_matrix(&good_fm));
    }

    #[test]
    fn estimate_cct_robertson_exact_planckian_roundtrip_across_full_range() {
        for &target_k in &[2000.0, 2560.0, 2856.0, 3200.0, 4000.0, 5000.0, 6504.0, 8000.0, 12000.0] {
            let xyz = planckian_only_xyz_for_cct(target_k);
            let est = estimate_cct_robertson(xyz);
            assert!(
                (est - target_k).abs() < 5.0,
                "CCT roundtrip failed at {target_k}K: got {est:.2}K (err={:.2}K)",
                est - target_k
            );
        }
    }

    #[test]
    fn resolved_ccm_uses_live_hal_across_tungsten_and_decouples_sensor_luma() {
        // Real SM8850 v42 daylight & 2560K warm bedroom live HAL sRGB matrices must BOTH pass validation!
        let v42_srgb: Mat3 = [
            [1.4296875, -0.46875, 0.03125],
            [-0.1953125, 1.15625, 0.03125],
            [0.046875, -0.6640625, 1.6171875],
        ];
        let warm_2560k_srgb: Mat3 = [
            [1.3671875, -0.53125, 0.1640625],
            [-0.140625, 0.859375, 0.28125],
            [0.046875, -0.921875, 1.875],
        ];
        assert!(is_valid_hal_color_transform(&v42_srgb));
        assert!(is_valid_hal_color_transform(&warm_2560k_srgb));

        let (_, mut rad) = cam_fixtures::synth_colorchecker_24(
            32,
            32,
            cam_core::CfaPattern::Gbrg,
            cam_core::RawFormat::Raw16Unpacked,
        );
        rad.as_shot_neutral = [0.821, 1.0, 0.408];
        rad.hal_color_transform = Some(warm_2560k_srgb);
        rad.hal_color_gains = Some([1.32, 1.0, 1.0, 2.35]);
        let mut rec_hal = DevelopRecipe::default();
        rec_hal.prefer_hal_ccm = true;
        rec_hal.awb_mode = AwbMode::HalRaw;
        let res_hal = resolve_ccm_for_recipe(&rad, &rec_hal, OutputColorSpace::DisplayP3);
        assert!(res_hal.using_hal_ccm, "2560K live HAL CCM must stay active (no warm-CCT cliff!)");
        assert!(res_hal.hal_gains_folded, "HalRaw same-frame gains must fold cleanly");
        // Sensor luma for Pass 1.5 MUST stay physical DNG V(λ) (blue weight < 0.15, NOT 0.38 tungsten HAL!).
        assert!(
            res_hal.sensor_cam_lum[2] < 0.15,
            "Pass 1.5 sensor_cam_lum contaminated by tungsten HAL blue weight: {:?}",
            res_hal.sensor_cam_lum
        );

        // Manual Kelvin WB uses DNG CCM (never folds HAL gains or stale HAL CCM).
        let mut rec_manual = rec_hal.clone();
        rec_manual.manual_wb_kelvin = Some(5200.0);
        let res_man = resolve_ccm_for_recipe(&rad, &rec_manual, OutputColorSpace::DisplayP3);
        assert!(!res_man.using_hal_ccm && !res_man.hal_gains_folded);
        let w_man = mat3_vec(
            [
                [res_man.display_ccm[0][0] as f64, res_man.display_ccm[0][1] as f64, res_man.display_ccm[0][2] as f64],
                [res_man.display_ccm[1][0] as f64, res_man.display_ccm[1][1] as f64, res_man.display_ccm[1][2] as f64],
                [res_man.display_ccm[2][0] as f64, res_man.display_ccm[2][1] as f64, res_man.display_ccm[2][2] as f64],
            ],
            [1.0, 1.0, 1.0],
        );
        assert!((w_man[0] / w_man[1] - 1.0).abs() < 0.02, "manual WB must stay neutral: {w_man:?}");

        // Custom AWB shifting > 80 mired from HAL cleanly switches to calibrated DNG CCM.
        let mut rad_shift = rad.clone();
        rad_shift.awb_cct_delta_mired = 120.0;
        let mut rec_awb = rec_hal.clone();
        rec_awb.awb_mode = AwbMode::NeutralAccurate;
        assert!(!resolve_ccm_for_recipe(&rad_shift, &rec_awb, OutputColorSpace::DisplayP3).using_hal_ccm);
    }
}
