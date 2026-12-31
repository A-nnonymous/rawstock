//! Zero-cost phantom-typed color values and matrices (`#[repr(transparent)]`).
//!
//! Prevents silent space confusions at compile time:
//! - Cannot dot `EncodedRgb` with linear `LumaWeights`
//! - Cannot feed `LinearRgb<DisplayP3>` into `Rec2020`-only log encoders without `.convert_to()`
//! - Cannot compose `Mat3<A, B>` with `Mat3<C, D>` unless `B == C`

use core::marker::PhantomData;

use crate::primaries::{convert_matrix_f64, ColorPrimaries};
use crate::whitepoint::{mat3_mul_f64, mat3_to_f32, CatMethod, WhitePoint};

/// Sanitizes non-finite `f32` values deterministically (`NaN -> 0.0`, `±Inf` clamped).
#[inline]
pub fn sanitize_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else if v.is_nan() {
        0.0
    } else if v.is_sign_positive() {
        hi
    } else {
        lo
    }
}

/// Sanitizes non-finite `f64` values deterministically (`NaN -> 0.0`, `±Inf` clamped).
#[inline]
pub fn sanitize_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else if v.is_nan() {
        0.0
    } else if v.is_sign_positive() {
        hi
    } else {
        lo
    }
}

/// Scene- or display-linear RGB tagged with its compile-time `ColorPrimaries`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearRgb<P: ColorPrimaries>(pub [f32; 3], PhantomData<P>);

impl<P: ColorPrimaries> LinearRgb<P> {
    #[inline]
    pub const fn new(rgb: [f32; 3]) -> Self {
        Self(rgb, PhantomData)
    }

    #[inline]
    pub const fn raw(self) -> [f32; 3] {
        self.0
    }

    /// Exact CIE linear luminance `Y = dot(rgb, P::LUMA_WEIGHTS_F32)`.
    #[inline]
    pub fn luma(self) -> f32 {
        let w = P::LUMA_WEIGHTS_F32;
        self.0[0] * w[0] + self.0[1] * w[1] + self.0[2] * w[2]
    }

    /// Converts linearly into another primary set `Dst` using compile-time exact `f64` matrix.
    #[inline]
    pub fn convert_to<Dst: ColorPrimaries>(self, cat: CatMethod) -> LinearRgb<Dst> {
        let m = mat3_to_f32(convert_matrix_f64::<P, Dst>(cat));
        LinearRgb::new([
            m[0][0] * self.0[0] + m[0][1] * self.0[1] + m[0][2] * self.0[2],
            m[1][0] * self.0[0] + m[1][1] * self.0[1] + m[1][2] * self.0[2],
            m[2][0] * self.0[0] + m[2][1] * self.0[1] + m[2][2] * self.0[2],
        ])
    }

    /// Converts linearly to CIE `Xyz<P::White>`.
    #[inline]
    pub fn to_xyz(self) -> Xyz<P::White> {
        let m = P::RGB_TO_XYZ;
        let [r, g, b] = [self.0[0] as f64, self.0[1] as f64, self.0[2] as f64];
        Xyz::new([
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
        ])
    }
}

/// Non-linear (OETF / log / gamma) encoded RGB tagged with primaries `P` and transfer marker `T`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncodedRgb<P: ColorPrimaries, T: Copy + 'static>(pub [f32; 3], PhantomData<(P, T)>);

impl<P: ColorPrimaries, T: Copy + 'static> EncodedRgb<P, T> {
    #[inline]
    pub const fn new(rgb: [f32; 3]) -> Self {
        Self(rgb, PhantomData)
    }

    #[inline]
    pub const fn raw(self) -> [f32; 3] {
        self.0
    }
}

/// CIE 1931 XYZ tristimulus values tagged with their reference illuminant `W`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xyz<W: WhitePoint>(pub [f64; 3], PhantomData<W>);

impl<W: WhitePoint> Xyz<W> {
    #[inline]
    pub const fn new(xyz: [f64; 3]) -> Self {
        Self(xyz, PhantomData)
    }

    #[inline]
    pub const fn raw(self) -> [f64; 3] {
        self.0
    }

    #[inline]
    pub fn adapt_to<Dst: WhitePoint>(self, method: CatMethod) -> Xyz<Dst> {
        let m = crate::whitepoint::cat_matrix_f64(W::XYZ, Dst::XYZ, method);
        Xyz::new([
            m[0][0] * self.0[0] + m[0][1] * self.0[1] + m[0][2] * self.0[2],
            m[1][0] * self.0[0] + m[1][1] * self.0[1] + m[1][2] * self.0[2],
            m[2][0] * self.0[0] + m[2][1] * self.0[1] + m[2][2] * self.0[2],
        ])
    }
}

/// CIE 1976 L*a*b* coordinates tagged with their reference whitepoint `W`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lab<W: WhitePoint>(pub [f64; 3], PhantomData<W>);

impl<W: WhitePoint> Lab<W> {
    #[inline]
    pub const fn new(lab: [f64; 3]) -> Self {
        Self(lab, PhantomData)
    }

    #[inline]
    pub const fn raw(self) -> [f64; 3] {
        self.0
    }
}

/// Compile-time typed 3x3 transform matrix from `Src` to `Dst`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3<Src, Dst>(pub [[f64; 3]; 3], PhantomData<(Src, Dst)>);

impl<Src, Dst> Mat3<Src, Dst> {
    #[inline]
    pub const fn new(m: [[f64; 3]; 3]) -> Self {
        Self(m, PhantomData)
    }

    #[inline]
    pub const fn raw_f64(self) -> [[f64; 3]; 3] {
        self.0
    }

    #[inline]
    pub const fn raw_f32(self) -> [[f32; 3]; 3] {
        mat3_to_f32(self.0)
    }

    /// Composes `self: Mid -> Dst` after `rhs: Src -> Mid` -> `Src -> Dst`.
    #[inline]
    pub const fn then<Next>(self, next: Mat3<Dst, Next>) -> Mat3<Src, Next> {
        Mat3::new(mat3_mul_f64(next.0, self.0))
    }
}
