//! Canonical CIE whitepoints and Chromatic Adaptation Transforms (CAT16 & Bradford).
//!
//! Single source of truth: every whitepoint and adaptation matrix is derived in `f64` from
//! exact standard definitions, preventing ASTM-vs-ICC D50 schisms and CAT16-vs-Bradford
//! cross-composition errors.

/// Exact CIE xy chromaticity coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xy {
    pub x: f64,
    pub y: f64,
}

impl Xy {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Converts xy chromaticity to CIE XYZ normalized to `Y = 1.0`.
    pub const fn to_xyz_y1(self) -> [f64; 3] {
        [self.x / self.y, 1.0, (1.0 - self.x - self.y) / self.y]
    }
}

/// Marker trait for a compile-time CIE reference illuminant / whitepoint.
pub trait WhitePoint: Copy + 'static {
    const NAME: &'static str;
    /// Reference CIE XYZ normalized to `Y = 1.0`.
    const XYZ: [f64; 3];
    /// Reference CIE xy chromaticity.
    const XY: Xy;
}

/// CIE Standard Illuminant D65 (`x = 0.3127, y = 0.3290`, IEC 61966-2-1 / ITU-R BT.709 / SMPTE EG 432-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct D65;

impl WhitePoint for D65 {
    const NAME: &'static str = "D65";
    const XY: Xy = Xy::new(0.3127, 0.3290);
    // Exact xy -> XYZ: [0.3127/0.3290, 1.0, 0.3583/0.3290] = [0.9504559270516716, 1.0, 1.0890577507598784]
    const XYZ: [f64; 3] = Self::XY.to_xyz_y1();
}

/// ICC v4.3 PCS Illuminant D50 (exact `s15Fixed16Number` `[0x0000F6D6, 0x00010000, 0x0000D32D]`).
/// Used by ICC.1:2010 profiles (`wtpt`, `chad`, `r/g/bXYZ`) and Adobe DNG `ForwardMatrix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct D50Icc;

impl WhitePoint for D50Icc {
    const NAME: &'static str = "D50_ICC";
    const XYZ: [f64; 3] = [
        0x0000_F6D6 as f64 / 65536.0, // 0.964202880859375
        1.0,
        0x0000_D32D as f64 / 65536.0, // 0.8249053955078125
    ];
    const XY: Xy = {
        let s = Self::XYZ[0] + Self::XYZ[1] + Self::XYZ[2];
        Xy::new(Self::XYZ[0] / s, Self::XYZ[1] / s)
    };
}

/// ASTM E308-01 D50 (`[0.96422, 1.0, 0.82521]`) — provided explicitly for legacy interop only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct D50Astm;

impl WhitePoint for D50Astm {
    const NAME: &'static str = "D50_ASTM";
    const XYZ: [f64; 3] = [0.96422, 1.0, 0.82521];
    const XY: Xy = {
        let s = Self::XYZ[0] + Self::XYZ[1] + Self::XYZ[2];
        Xy::new(Self::XYZ[0] / s, Self::XYZ[1] / s)
    };
}

/// Chromatic Adaptation Transform method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatMethod {
    /// Li et al. (2017) CAT16 — modern CAM16 perceptual cone-response transform.
    Cat16,
    /// Lam (1985) Bradford — mandatory for ICC v4.3 `chad` & Adobe DNG PCS adaptation.
    Bradford,
}

/// Exact CAT16 XYZ -> LMS matrix (Li et al. 2017).
pub const M_CAT16: [[f64; 3]; 3] = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

/// Exact Bradford XYZ -> LMS matrix (ICC.1:2010 Annex E).
pub const M_BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

pub const M_CAT16_INV: [[f64; 3]; 3] = inv3_f64_const(M_CAT16);
pub const M_BRADFORD_INV: [[f64; 3]; 3] = inv3_f64_const(M_BRADFORD);

/// Exact `const fn` 3x3 matrix multiplication in `f64`.
pub const fn mat3_mul_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            c += 1;
        }
        r += 1;
    }
    out
}

/// Exact `const fn` 3x3 matrix-vector product in `f64`.
pub const fn mat3_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Exact `const fn` 3x3 matrix inverse in `f64` (panics at compile time if singular).
pub const fn inv3_f64_const(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c02 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c10 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c20 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c21 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c10 + m[0][2] * c20;
    assert!(det > 1e-15 || det < -1e-15, "singular 3x3 matrix in cam-colorimetry");
    let inv = 1.0 / det;
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [c10 * inv, c11 * inv, c12 * inv],
        [c20 * inv, c21 * inv, c22 * inv],
    ]
}

/// Fallible runtime 3x3 inverse in `f64`.
#[inline]
pub fn inv3_f64(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c02 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c10 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c20 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c21 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c10 + m[0][2] * c20;
    if !det.is_finite() || det.abs() < 1e-15 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [c00 * inv, c01 * inv, c02 * inv],
        [c10 * inv, c11 * inv, c12 * inv],
        [c20 * inv, c21 * inv, c22 * inv],
    ])
}

const fn abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

/// Computes the exact 3x3 von Kries chromatic adaptation matrix `M^-1 * diag(dst_lms / src_lms) * M`
/// in `f64` for any `(src_xyz, dst_xyz)` and `CatMethod`. Returns exact identity when `src == dst`.
pub const fn cat_matrix_f64(src_xyz: [f64; 3], dst_xyz: [f64; 3], method: CatMethod) -> [[f64; 3]; 3] {
    if abs_f64(src_xyz[0] - dst_xyz[0]) < 1e-15
        && abs_f64(src_xyz[1] - dst_xyz[1]) < 1e-15
        && abs_f64(src_xyz[2] - dst_xyz[2]) < 1e-15
    {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (m, m_inv) = match method {
        CatMethod::Cat16 => (M_CAT16, M_CAT16_INV),
        CatMethod::Bradford => (M_BRADFORD, M_BRADFORD_INV),
    };
    let s = mat3_vec_f64(m, src_xyz);
    let d = mat3_vec_f64(m, dst_xyz);
    let diag = [
        [d[0] / s[0], 0.0, 0.0],
        [0.0, d[1] / s[1], 0.0],
        [0.0, 0.0, d[2] / s[2]],
    ];
    mat3_mul_f64(m_inv, mat3_mul_f64(diag, m))
}

/// Runtime safe chromatic adaptation matrix with minimum cone-response floor (`1e-6`).
#[inline]
pub fn cat_matrix_safe_f64(src_xyz: [f64; 3], dst_xyz: [f64; 3], method: CatMethod) -> [[f64; 3]; 3] {
    if (src_xyz[0] - dst_xyz[0]).abs() < 1e-12
        && (src_xyz[1] - dst_xyz[1]).abs() < 1e-12
        && (src_xyz[2] - dst_xyz[2]).abs() < 1e-12
    {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (m, m_inv) = match method {
        CatMethod::Cat16 => (M_CAT16, M_CAT16_INV),
        CatMethod::Bradford => (M_BRADFORD, M_BRADFORD_INV),
    };
    let s = mat3_vec_f64(m, src_xyz);
    let d = mat3_vec_f64(m, dst_xyz);
    let diag = [
        [d[0] / s[0].max(1e-6), 0.0, 0.0],
        [0.0, d[1] / s[1].max(1e-6), 0.0],
        [0.0, 0.0, d[2] / s[2].max(1e-6)],
    ];
    mat3_mul_f64(m_inv, mat3_mul_f64(diag, m))
}

/// Converts `[[f64; 3]; 3]` to `[[f32; 3]; 3]`.
pub const fn mat3_to_f32(m: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

/// Exact Bradford `D65 -> D50_ICC` chromatic adaptation matrix (used in ICC `chad` tag).
pub const BRADFORD_D65_TO_D50_ICC: [[f64; 3]; 3] =
    cat_matrix_f64(D65::XYZ, D50Icc::XYZ, CatMethod::Bradford);

/// Exact Bradford `D50_ICC -> D65` chromatic adaptation matrix.
pub const BRADFORD_D50_ICC_TO_D65: [[f64; 3]; 3] =
    cat_matrix_f64(D50Icc::XYZ, D65::XYZ, CatMethod::Bradford);
