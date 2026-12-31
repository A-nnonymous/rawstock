#![forbid(unsafe_code)]
//! Camera colorimetry registry (DNG `ColorMatrix2` D65 -> exact `XYZ_D50` & `Rec.2020_D65`).
//!
//! Default matrices are 45 integer D65 `XYZ_D50 -> CameraRaw` calibration constants sourced from
//! public LibRaw `adobe_coeff` tables (scaled by `1e-4`, LGPL-2.1/CDDL reference; see repo root
//! `NOTICE` for disclosure). Callers targeting custom sensors can replace them at runtime via
//! [`CameraSpec::override_color_matrix`], [`CameraSpec::from_dcp_file`], `--override-color-matrix`,
//! or `--from-dcp`.
//!
//! Camera model strings (e.g. `Fujifilm GFX 100 II`, `Nikon D5300`) are nominative identifiers
//! used solely for EXIF/DNG/Capture One profile matching. Rawstock is not affiliated with or
//! endorsed by any camera manufacturer.

use cam_colorimetry::{
    inv3_f64, mat3_mul_f64, mat3_vec_f64, ColorPrimaries, D50Icc, Rec2020, WhitePoint,
    BRADFORD_D50_ICC_TO_D65,
};
use std::borrow::Cow;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraId {
    /// FUJIFILM GFX100 II (also shares exact CFA `ColorMatrix2` with GFX100S II & GFX100RF).
    Gfx100II,
    /// FUJIFILM GFX100S II (separate `UniqueCameraModelRestriction` string for ACR/LrC).
    Gfx100SII,
    /// FUJIFILM GFX100RF.
    Gfx100RF,
    /// FUJIFILM GFX100 / GFX100S (older IMX461 CFA generation).
    Gfx100S,
    /// NIKON D5300 (APS-C 24MP 14-bit NEF, IMX193 sensor).
    NikonD5300,
    /// Custom camera loaded from `--from-dcp` or `--camera-model` + `--override-color-matrix`.
    Custom,
}

#[derive(Debug, Clone)]
pub struct CameraSpec {
    pub id: CameraId,
    pub slug: Cow<'static, str>,
    pub display_name: Cow<'static, str>,
    /// Exact Adobe DNG `UniqueCameraModelRestriction` string (must match EXIF/RAF/NEF model).
    pub unique_camera_model: Cow<'static, str>,
    /// Capture One `FilmCurve` linear response identifier.
    pub c1_linear_curve: Cow<'static, str>,
    /// D65 `ColorMatrix2`: `XYZ_D50 -> CameraRaw` (public LibRaw `adobe_coeff`, `1e-4` units).
    pub color_matrix_d65_i32: [i32; 9],
}

impl CameraId {
    pub const ALL: [Self; 5] = [
        Self::Gfx100II,
        Self::Gfx100SII,
        Self::Gfx100RF,
        Self::Gfx100S,
        Self::NikonD5300,
    ];

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gfx100ii" | "gfx100-ii" | "gfx100_ii" => Some(Self::Gfx100II),
            "gfx100sii" | "gfx100s-ii" | "gfx100s_ii" => Some(Self::Gfx100SII),
            "gfx100rf" | "gfx100-rf" => Some(Self::Gfx100RF),
            "gfx100s" | "gfx100" => Some(Self::Gfx100S),
            "d5300" | "nikond5300" | "nikon-d5300" | "nikon_d5300" => Some(Self::NikonD5300),
            _ => None,
        }
    }

    pub fn spec(self) -> CameraSpec {
        match self {
            Self::Gfx100II => CameraSpec {
                id: self,
                slug: Cow::Borrowed("gfx100ii"),
                display_name: Cow::Borrowed("GFX100 II"),
                unique_camera_model: Cow::Borrowed("Fujifilm GFX 100 II"),
                c1_linear_curve: Cow::Borrowed("FujiGFX100II-Linear Response.fcrv"),
                color_matrix_d65_i32: [12806, -5779, -1110, -3546, 11507, 2318, -177, 996, 5715],
            },
            Self::Gfx100SII => CameraSpec {
                id: self,
                slug: Cow::Borrowed("gfx100sii"),
                display_name: Cow::Borrowed("GFX100S II"),
                unique_camera_model: Cow::Borrowed("Fujifilm GFX 100S II"),
                c1_linear_curve: Cow::Borrowed("FujiGFX100SII-Linear Response.fcrv"),
                color_matrix_d65_i32: [12806, -5779, -1110, -3546, 11507, 2318, -177, 996, 5715],
            },
            Self::Gfx100RF => CameraSpec {
                id: self,
                slug: Cow::Borrowed("gfx100rf"),
                display_name: Cow::Borrowed("GFX100RF"),
                unique_camera_model: Cow::Borrowed("Fujifilm GFX 100RF"),
                c1_linear_curve: Cow::Borrowed("FujiGFX100RF-Linear Response.fcrv"),
                color_matrix_d65_i32: [12806, -5779, -1110, -3546, 11507, 2318, -177, 996, 5715],
            },
            Self::Gfx100S => CameraSpec {
                id: self,
                slug: Cow::Borrowed("gfx100s"),
                display_name: Cow::Borrowed("GFX100S"),
                unique_camera_model: Cow::Borrowed("Fujifilm GFX 100S"),
                c1_linear_curve: Cow::Borrowed("FujiGFX100S-Linear Response.fcrv"),
                color_matrix_d65_i32: [16212, -8423, -1583, -4336, 12583, 1937, -195, 726, 6199],
            },
            Self::NikonD5300 => CameraSpec {
                id: self,
                slug: Cow::Borrowed("d5300"),
                display_name: Cow::Borrowed("Nikon D5300"),
                unique_camera_model: Cow::Borrowed("Nikon D5300"),
                c1_linear_curve: Cow::Borrowed("NikonD5300-Linear Response.fcrv"),
                color_matrix_d65_i32: [6988, -1384, -714, -5631, 13410, 2447, -1485, 2204, 7318],
            },
            Self::Custom => CameraSpec {
                id: Self::Custom,
                slug: Cow::Borrowed("custom"),
                display_name: Cow::Borrowed("Custom Camera"),
                unique_camera_model: Cow::Borrowed("Custom Camera"),
                c1_linear_curve: Cow::Borrowed("Custom-Linear Response.fcrv"),
                color_matrix_d65_i32: [10000, 0, 0, 0, 10000, 0, 0, 0, 10000],
            },
        }
    }
}

fn slugify_camera_model(model: &str) -> String {
    let mut s = String::with_capacity(model.len());
    for ch in model.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "custom_camera".to_string()
    } else {
        trimmed.to_string()
    }
}

fn c1_curve_from_model(model: &str) -> String {
    let compact: String = model
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if compact.is_empty() {
        "Custom-Linear Response.fcrv".to_string()
    } else {
        format!("{compact}-Linear Response.fcrv")
    }
}

impl CameraSpec {
    /// Returns a copy of this specification using caller-supplied D65 `ColorMatrix2` integer
    /// coefficients (`XYZ_D50 -> CameraRaw`, `1e-4` units).
    pub fn override_color_matrix(&self, color_matrix_d65_i32: [i32; 9]) -> Self {
        let mut out = self.clone();
        out.color_matrix_d65_i32 = color_matrix_d65_i32;
        out
    }

    /// Returns a copy of this specification with an explicit Adobe `UniqueCameraModelRestriction`
    /// string and optional directory slug.
    pub fn override_camera_model(&self, unique_camera_model: &str, slug: Option<&str>) -> Self {
        let model_trimmed = unique_camera_model.trim();
        let slug_str = slug
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(slugify_camera_model)
            .unwrap_or_else(|| slugify_camera_model(model_trimmed));
        let mut out = self.clone();
        out.id = CameraId::Custom;
        out.slug = Cow::Owned(slug_str);
        out.display_name = Cow::Owned(model_trimmed.to_string());
        out.unique_camera_model = Cow::Owned(model_trimmed.to_string());
        out.c1_linear_curve = Cow::Owned(c1_curve_from_model(model_trimmed));
        out
    }

    /// Reads exact `UniqueCameraModelRestriction` (Tag `50708`) and D65 `ColorMatrix`
    /// (Tag `50722` when `CalibrationIlluminant2 == 21`, else Tag `50721`) directly from an
    /// existing Adobe `.dcp` camera profile file (e.g. `<Camera> Adobe Standard.dcp`).
    pub fn from_dcp_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read DCP {}: {e}", path.display()))?;
        Self::from_dcp_bytes(&bytes)
    }

    /// Parses exact `UniqueCameraModelRestriction` and D65 `ColorMatrix` from `.dcp` bytes.
    pub fn from_dcp_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("DCP file too short".into());
        }
        let le = match &bytes[0..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err("invalid DCP byte order header".into()),
        };
        let rd16 = |off: usize| -> Result<u16, String> {
            let s: [u8; 2] = bytes
                .get(off..off + 2)
                .ok_or_else(|| "DCP EOF reading u16".to_string())?
                .try_into()
                .unwrap();
            Ok(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
        };
        let rd32 = |off: usize| -> Result<u32, String> {
            let s: [u8; 4] = bytes
                .get(off..off + 4)
                .ok_or_else(|| "DCP EOF reading u32".to_string())?
                .try_into()
                .unwrap();
            Ok(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
        };
        let rdi32 = |off: usize| -> Result<i32, String> { Ok(rd32(off)? as i32) };
        let magic = rd16(2)?;
        if magic != 0x4352 && magic != 42 {
            return Err(format!("unexpected DCP/TIFF magic: 0x{magic:04X}"));
        }
        let ifd_off = rd32(4)? as usize;
        let n_entries = rd16(ifd_off)? as usize;

        let mut model: Option<String> = None;
        let mut cm1: Option<[i32; 9]> = None;
        let mut cm2: Option<[i32; 9]> = None;
        let mut illum1: u16 = 0;
        let mut illum2: u16 = 0;

        let read_cm = |val_off: usize| -> Result<[i32; 9], String> {
            let ptr = rd32(val_off)? as usize;
            let mut m = [0i32; 9];
            for k in 0..9 {
                let num = rdi32(ptr + k * 8)?;
                let den = rdi32(ptr + k * 8 + 4)?;
                if den == 0 {
                    return Err("zero denominator in DCP ColorMatrix".into());
                }
                m[k] = ((num as f64 / den as f64) * 10000.0).round() as i32;
            }
            Ok(m)
        };

        for i in 0..n_entries {
            let e = ifd_off + 2 + i * 12;
            let tag = rd16(e)?;
            let count = rd32(e + 4)? as usize;
            let val_off = e + 8;
            match tag {
                50708 => {
                    let base = if count <= 4 { val_off } else { rd32(val_off)? as usize };
                    let raw = bytes
                        .get(base..base + count)
                        .ok_or_else(|| "DCP UniqueCameraModel out of bounds".to_string())?;
                    let s = String::from_utf8_lossy(raw)
                        .trim_end_matches('\0')
                        .trim()
                        .to_string();
                    if !s.is_empty() {
                        model = Some(s);
                    }
                }
                50721 if count == 9 => cm1 = Some(read_cm(val_off)?),
                50722 if count == 9 => cm2 = Some(read_cm(val_off)?),
                50778 => illum1 = rd16(val_off)?,
                50779 => illum2 = rd16(val_off)?,
                _ => {}
            }
        }

        let unique_model = model.ok_or("DCP missing UniqueCameraModelRestriction (tag 50708)")?;
        let matrix = if illum2 == 21 {
            cm2.or(cm1)
        } else if illum1 == 21 {
            cm1.or(cm2)
        } else {
            cm2.or(cm1)
        }
        .ok_or("DCP missing ColorMatrix1/ColorMatrix2 (tags 50721/50722)")?;

        let spec = CameraId::Custom
            .spec()
            .override_camera_model(&unique_model, None)
            .override_color_matrix(matrix);
        // Verify matrix is invertible before accepting.
        if inv3_f64(spec.color_matrix_d65()).is_none() {
            return Err("DCP ColorMatrix is singular (non-invertible)".into());
        }
        Ok(spec)
    }

    /// `ColorMatrix2` as `3x3` `f64` (`XYZ_D50 -> CameraRaw`).
    pub fn color_matrix_d65(&self) -> [[f64; 3]; 3] {
        let m = self.color_matrix_d65_i32;
        [
            [m[0] as f64 / 10000.0, m[1] as f64 / 10000.0, m[2] as f64 / 10000.0],
            [m[3] as f64 / 10000.0, m[4] as f64 / 10000.0, m[5] as f64 / 10000.0],
            [m[6] as f64 / 10000.0, m[7] as f64 / 10000.0, m[8] as f64 / 10000.0],
        ]
    }

    /// Exact DNG `ForwardMatrix2`: maps white-balanced camera RGB (`[1, 1, 1]` = neutral)
    /// to `PCS XYZ_D50` (`D50Icc`), satisfying `FM2 * [1, 1, 1] == D50Icc::XYZ` to `1e-15`.
    pub fn forward_matrix_d65(&self) -> [[f64; 3]; 3] {
        let cm2 = self.color_matrix_d65();
        let cam_neutral = mat3_vec_f64(cm2, D50Icc::XYZ);
        let cm2_inv = inv3_f64(cm2).expect("ColorMatrix2 must be invertible");
        let diag_n = [
            [cam_neutral[0], 0.0, 0.0],
            [0.0, cam_neutral[1], 0.0],
            [0.0, 0.0, cam_neutral[2]],
        ];
        mat3_mul_f64(cm2_inv, diag_n)
    }

    /// Exact white-balanced linear Camera RGB -> linear `Rec.2020 (D65)` matrix.
    /// Satisfies `M * [1, 1, 1] == [1, 1, 1]` to `1e-15`.
    pub fn wb_camera_to_rec2020_d65(&self) -> [[f64; 3]; 3] {
        let fm2 = self.forward_matrix_d65();
        let cam_to_xyz65 = mat3_mul_f64(BRADFORD_D50_ICC_TO_D65, fm2);
        mat3_mul_f64(Rec2020::XYZ_TO_RGB, cam_to_xyz65)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_matrices_preserve_neutral_white_to_1e12() {
        for id in CameraId::ALL {
            let spec = id.spec();
            let fm2 = spec.forward_matrix_d65();
            let xyz50 = mat3_vec_f64(fm2, [1.0, 1.0, 1.0]);
            for c in 0..3 {
                assert!(
                    (xyz50[c] - D50Icc::XYZ[c]).abs() < 1e-12,
                    "{:?} FM2 D50 drift on ch {c}: {} vs {}",
                    id,
                    xyz50[c],
                    D50Icc::XYZ[c]
                );
            }
            let to_2020 = spec.wb_camera_to_rec2020_d65();
            let r2020 = mat3_vec_f64(to_2020, [1.0, 1.0, 1.0]);
            for c in 0..3 {
                assert!(
                    (r2020[c] - 1.0).abs() < 1e-12,
                    "{:?} Rec2020 neutral drift on ch {c}: {}",
                    id,
                    r2020[c]
                );
            }
        }
    }

    #[test]
    fn override_color_matrix_preserves_neutral_white_to_1e12() {
        let custom = [14000, -6100, -1300, -3900, 12100, 1800, -250, 1100, 6200];
        let spec = CameraId::Gfx100II.spec().override_color_matrix(custom);
        assert_eq!(spec.color_matrix_d65_i32, custom);
        let xyz50 = mat3_vec_f64(spec.forward_matrix_d65(), [1.0, 1.0, 1.0]);
        let r2020 = mat3_vec_f64(spec.wb_camera_to_rec2020_d65(), [1.0, 1.0, 1.0]);
        for c in 0..3 {
            assert!((xyz50[c] - D50Icc::XYZ[c]).abs() < 1e-12);
            assert!((r2020[c] - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn from_dcp_bytes_roundtrips_model_and_color_matrix() {
        use crate::dcp::{build_linear_dcp, HeadroomMode};
        let orig = CameraId::NikonD5300.spec();
        let dcp = build_linear_dcp(&orig, HeadroomMode::HighLat4Ev);
        let parsed = CameraSpec::from_dcp_bytes(&dcp).expect("parse generated DCP");
        assert_eq!(parsed.unique_camera_model, orig.unique_camera_model);
        assert_eq!(parsed.color_matrix_d65_i32, orig.color_matrix_d65_i32);
        assert_eq!(parsed.slug, "nikon_d5300");
        let r2020 = mat3_vec_f64(parsed.wb_camera_to_rec2020_d65(), [1.0, 1.0, 1.0]);
        for c in 0..3 {
            assert!((r2020[c] - 1.0).abs() < 1e-12);
        }
    }
}
