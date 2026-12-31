//! Canonical RGB color primaries & `const fn` derivation of every RGB ↔ XYZ, RGB ↔ RGB,
//! and luminance-weight matrix in `f64` from fundamental CIE 1931 xy chromaticities.
//!
//! Zero hand-typed derived matrices exist anywhere in this module: `luma_weights` is ALWAYS
//! row 1 of `rgb_to_xyz`, and same-whitepoint conversions NEVER invoke a CAT matrix.

use crate::whitepoint::{
    cat_matrix_f64, inv3_f64_const, mat3_mul_f64, mat3_to_f32, mat3_vec_f64, CatMethod, D50Icc,
    D65, WhitePoint, Xy,
};

/// Fundamental CIE 1931 xy primary set + reference whitepoint.
pub trait ColorPrimaries: Copy + 'static {
    const NAME: &'static str;
    type White: WhitePoint;
    const RED: Xy;
    const GREEN: Xy;
    const BLUE: Xy;

    /// Exact `RGB -> XYZ(Self::White)` matrix derived from `(RED, GREEN, BLUE, White::XYZ)`.
    const RGB_TO_XYZ: [[f64; 3]; 3] =
        derive_rgb_to_xyz(Self::RED, Self::GREEN, Self::BLUE, Self::White::XYZ);

    /// Exact `XYZ(Self::White) -> RGB` inverse matrix.
    const XYZ_TO_RGB: [[f64; 3]; 3] = inv3_f64_const(Self::RGB_TO_XYZ);

    /// Exact CIE luminance weights (`Y` row of `RGB_TO_XYZ`). Guaranteed to sum to `1.0`.
    const LUMA_WEIGHTS_F64: [f64; 3] = Self::RGB_TO_XYZ[1];

    /// `f32` CIE luminance weights derived directly from `LUMA_WEIGHTS_F64`.
    const LUMA_WEIGHTS_F32: [f32; 3] = [
        Self::LUMA_WEIGHTS_F64[0] as f32,
        Self::LUMA_WEIGHTS_F64[1] as f32,
        Self::LUMA_WEIGHTS_F64[2] as f32,
    ];
}

/// Derives exact `RGB -> XYZ(white_xyz)` from CIE xy primaries and `white_xyz` (`Y = 1.0`).
pub const fn derive_rgb_to_xyz(r: Xy, g: Xy, b: Xy, white_xyz: [f64; 3]) -> [[f64; 3]; 3] {
    let rx = r.to_xyz_y1();
    let gx = g.to_xyz_y1();
    let bx = b.to_xyz_y1();
    let m = [
        [rx[0], gx[0], bx[0]],
        [rx[1], gx[1], bx[1]],
        [rx[2], gx[2], bx[2]],
    ];
    let s = mat3_vec_f64(inv3_f64_const(m), white_xyz);
    [
        [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
        [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
        [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
    ]
}

/// Exact `const fn` conversion matrix `Src -> Dst` in `f64`.
/// Automatically skips chromatic adaptation when `Src::White == Dst::White`!
pub const fn convert_matrix_f64<Src: ColorPrimaries, Dst: ColorPrimaries>(
    cat: CatMethod,
) -> [[f64; 3]; 3] {
    let adapt = cat_matrix_f64(Src::White::XYZ, Dst::White::XYZ, cat);
    mat3_mul_f64(Dst::XYZ_TO_RGB, mat3_mul_f64(adapt, Src::RGB_TO_XYZ))
}

/// Exact `const fn` `XYZ(D50_ICC) -> LinearRgb<Dst>` using Bradford adaptation (Adobe DNG / ICC PCS).
pub const fn xyz_d50_icc_to_rgb_f64<Dst: ColorPrimaries>() -> [[f64; 3]; 3] {
    let adapt = cat_matrix_f64(D50Icc::XYZ, Dst::White::XYZ, CatMethod::Bradford);
    mat3_mul_f64(Dst::XYZ_TO_RGB, adapt)
}

/// Exact `const fn` `LinearRgb<Src> -> XYZ(D50_ICC)` using Bradford adaptation (ICC `r/g/bXYZ` tags).
pub const fn rgb_to_xyz_d50_icc_f64<Src: ColorPrimaries>() -> [[f64; 3]; 3] {
    let adapt = cat_matrix_f64(Src::White::XYZ, D50Icc::XYZ, CatMethod::Bradford);
    mat3_mul_f64(adapt, Src::RGB_TO_XYZ)
}

/// IEC 61966-2-1 sRGB / ITU-R BT.709 primaries (D65).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Srgb;
impl ColorPrimaries for Srgb {
    const NAME: &'static str = "sRGB";
    type White = D65;
    const RED: Xy = Xy::new(0.640, 0.330);
    const GREEN: Xy = Xy::new(0.300, 0.600);
    const BLUE: Xy = Xy::new(0.150, 0.060);
}

/// SMPTE EG 432-1 / Apple Display P3 primaries (D65).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayP3;
impl ColorPrimaries for DisplayP3 {
    const NAME: &'static str = "DisplayP3";
    type White = D65;
    const RED: Xy = Xy::new(0.680, 0.320);
    const GREEN: Xy = Xy::new(0.265, 0.690);
    const BLUE: Xy = Xy::new(0.150, 0.060);
}

/// ITU-R BT.2020 / Apple Log / Fujifilm F-Gamut primaries (D65).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rec2020;
impl ColorPrimaries for Rec2020 {
    const NAME: &'static str = "Rec2020";
    type White = D65;
    const RED: Xy = Xy::new(0.708, 0.292);
    const GREEN: Xy = Xy::new(0.170, 0.797);
    const BLUE: Xy = Xy::new(0.131, 0.046);
}

/// Sony S-Gamut3.Cine primaries (D65, paired with S-Log3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SGamut3Cine;
impl ColorPrimaries for SGamut3Cine {
    const NAME: &'static str = "SGamut3Cine";
    type White = D65;
    const RED: Xy = Xy::new(0.766, 0.275);
    const GREEN: Xy = Xy::new(0.225, 0.800);
    const BLUE: Xy = Xy::new(0.089, -0.087);
}

/// Sony S-Gamut3 primaries (D65, paired with S-Log3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SGamut3;
impl ColorPrimaries for SGamut3 {
    const NAME: &'static str = "SGamut3";
    type White = D65;
    const RED: Xy = Xy::new(0.730, 0.280);
    const GREEN: Xy = Xy::new(0.140, 0.855);
    const BLUE: Xy = Xy::new(0.100, -0.050);
}

/// Panasonic V-Gamut primaries (D65, paired with V-Log / Leica L-Log).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VGamut;
impl ColorPrimaries for VGamut {
    const NAME: &'static str = "VGamut";
    type White = D65;
    const RED: Xy = Xy::new(0.730, 0.280);
    const GREEN: Xy = Xy::new(0.165, 0.840);
    const BLUE: Xy = Xy::new(0.100, -0.030);
}

/// ISO 22028-2 ProPhoto / ROMM RGB primaries adapted to ICC PCS `D50Icc` (Adobe DNG / ACR working space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProPhoto;
impl ColorPrimaries for ProPhoto {
    const NAME: &'static str = "ProPhoto";
    type White = D50Icc;
    const RED: Xy = Xy::new(0.7347, 0.2653);
    const GREEN: Xy = Xy::new(0.1596, 0.8404);
    const BLUE: Xy = Xy::new(0.0366, 0.0001);
}

/// Runtime enum identifying an RGB color gamut / primary space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GamutSpace {
    Srgb,
    DisplayP3,
    Rec2020,
    SGamut3Cine,
    SGamut3,
    VGamut,
    ProPhoto,
}

impl GamutSpace {
    #[inline]
    pub const fn luma_weights_f64(self) -> [f64; 3] {
        match self {
            Self::Srgb => Srgb::LUMA_WEIGHTS_F64,
            Self::DisplayP3 => DisplayP3::LUMA_WEIGHTS_F64,
            Self::Rec2020 => Rec2020::LUMA_WEIGHTS_F64,
            Self::SGamut3Cine => SGamut3Cine::LUMA_WEIGHTS_F64,
            Self::SGamut3 => SGamut3::LUMA_WEIGHTS_F64,
            Self::VGamut => VGamut::LUMA_WEIGHTS_F64,
            Self::ProPhoto => ProPhoto::LUMA_WEIGHTS_F64,
        }
    }

    #[inline]
    pub const fn luma_weights_f32(self) -> [f32; 3] {
        match self {
            Self::Srgb => Srgb::LUMA_WEIGHTS_F32,
            Self::DisplayP3 => DisplayP3::LUMA_WEIGHTS_F32,
            Self::Rec2020 => Rec2020::LUMA_WEIGHTS_F32,
            Self::SGamut3Cine => SGamut3Cine::LUMA_WEIGHTS_F32,
            Self::SGamut3 => SGamut3::LUMA_WEIGHTS_F32,
            Self::VGamut => VGamut::LUMA_WEIGHTS_F32,
            Self::ProPhoto => ProPhoto::LUMA_WEIGHTS_F32,
        }
    }

    #[inline]
    pub const fn rgb_to_xyz_f64(self) -> [[f64; 3]; 3] {
        match self {
            Self::Srgb => Srgb::RGB_TO_XYZ,
            Self::DisplayP3 => DisplayP3::RGB_TO_XYZ,
            Self::Rec2020 => Rec2020::RGB_TO_XYZ,
            Self::SGamut3Cine => SGamut3Cine::RGB_TO_XYZ,
            Self::SGamut3 => SGamut3::RGB_TO_XYZ,
            Self::VGamut => VGamut::RGB_TO_XYZ,
            Self::ProPhoto => ProPhoto::RGB_TO_XYZ,
        }
    }

    #[inline]
    pub const fn xyz_to_rgb_f64(self) -> [[f64; 3]; 3] {
        match self {
            Self::Srgb => Srgb::XYZ_TO_RGB,
            Self::DisplayP3 => DisplayP3::XYZ_TO_RGB,
            Self::Rec2020 => Rec2020::XYZ_TO_RGB,
            Self::SGamut3Cine => SGamut3Cine::XYZ_TO_RGB,
            Self::SGamut3 => SGamut3::XYZ_TO_RGB,
            Self::VGamut => VGamut::XYZ_TO_RGB,
            Self::ProPhoto => ProPhoto::XYZ_TO_RGB,
        }
    }

    #[inline]
    pub const fn white_xyz(self) -> [f64; 3] {
        match self {
            Self::ProPhoto => D50Icc::XYZ,
            _ => D65::XYZ,
        }
    }

    #[inline]
    pub const fn xyz_d50_icc_to_rgb_f64(self) -> [[f64; 3]; 3] {
        match self {
            Self::Srgb => XYZ_D50_ICC_TO_SRGB,
            Self::DisplayP3 => XYZ_D50_ICC_TO_DISPLAY_P3,
            Self::Rec2020 => xyz_d50_icc_to_rgb_f64::<Rec2020>(),
            Self::SGamut3Cine => xyz_d50_icc_to_rgb_f64::<SGamut3Cine>(),
            Self::SGamut3 => xyz_d50_icc_to_rgb_f64::<SGamut3>(),
            Self::VGamut => xyz_d50_icc_to_rgb_f64::<VGamut>(),
            Self::ProPhoto => ProPhoto::XYZ_TO_RGB,
        }
    }

    #[inline]
    pub const fn convert_to_f64(self, dst: GamutSpace, cat: CatMethod) -> [[f64; 3]; 3] {
        if self as u8 == dst as u8 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let adapt = cat_matrix_f64(self.white_xyz(), dst.white_xyz(), cat);
        mat3_mul_f64(dst.xyz_to_rgb_f64(), mat3_mul_f64(adapt, self.rgb_to_xyz_f64()))
    }

    #[inline]
    pub const fn convert_to_f32(self, dst: GamutSpace, cat: CatMethod) -> [[f32; 3]; 3] {
        mat3_to_f32(self.convert_to_f64(dst, cat))
    }
}

// Canonical pre-computed matrices (all derived at compile time from exact xy primaries!)
pub const DISPLAY_P3_TO_SRGB_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<DisplayP3, Srgb>(CatMethod::Bradford);
pub const SRGB_TO_DISPLAY_P3_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<Srgb, DisplayP3>(CatMethod::Bradford);
pub const DISPLAY_P3_TO_SRGB_F32: [[f32; 3]; 3] = mat3_to_f32(DISPLAY_P3_TO_SRGB_F64);
pub const SRGB_TO_DISPLAY_P3_F32: [[f32; 3]; 3] = mat3_to_f32(SRGB_TO_DISPLAY_P3_F64);

pub const DISPLAY_P3_TO_REC2020_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<DisplayP3, Rec2020>(CatMethod::Bradford);
pub const SRGB_TO_REC2020_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<Srgb, Rec2020>(CatMethod::Bradford);
pub const DISPLAY_P3_TO_SGAMUT3_CINE_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<DisplayP3, SGamut3Cine>(CatMethod::Bradford);
pub const SRGB_TO_SGAMUT3_CINE_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<Srgb, SGamut3Cine>(CatMethod::Bradford);
pub const DISPLAY_P3_TO_VGAMUT_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<DisplayP3, VGamut>(CatMethod::Bradford);
pub const DISPLAY_P3_TO_PROPHOTO_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<DisplayP3, ProPhoto>(CatMethod::Bradford);
pub const PROPHOTO_TO_DISPLAY_P3_F64: [[f64; 3]; 3] =
    convert_matrix_f64::<ProPhoto, DisplayP3>(CatMethod::Bradford);

pub const XYZ_D50_ICC_TO_SRGB: [[f64; 3]; 3] = xyz_d50_icc_to_rgb_f64::<Srgb>();
pub const XYZ_D50_ICC_TO_DISPLAY_P3: [[f64; 3]; 3] = xyz_d50_icc_to_rgb_f64::<DisplayP3>();
pub const SRGB_TO_XYZ_D50_ICC: [[f64; 3]; 3] = rgb_to_xyz_d50_icc_f64::<Srgb>();
pub const DISPLAY_P3_TO_XYZ_D50_ICC: [[f64; 3]; 3] = rgb_to_xyz_d50_icc_f64::<DisplayP3>();
