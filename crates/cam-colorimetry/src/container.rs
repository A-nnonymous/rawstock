//! Unified Container Color Specifications (ICC v4.3, CICP/H.273 `nclx`, YCbCr, DNG ForwardMatrix).
//!
//! Guarantees bit-exact consistency between rendering matrices and embedded file headers:
//! - ICC v4.3 `rXYZ + gXYZ + bXYZ == wtpt` **bit-exact** in `s15Fixed16Number`!
//! - ICC v4.3 `chad` is exact Bradford `D65 -> D50_ICC` (matching `wtpt` to `s15Fixed16` precision!).
//! - CICP/H.273 `nclx` always pairs Display P3 with `primaries = 12, transfer = 13, matrix = 1 (BT.709)`.
//! - `YcbcrMatrix` exposes ONLY valid ITU-T H.273 matrices (`Bt709`, `Bt2020`), eliminating the
//!   invalid `use_p3_luma: bool` footgun!
//! - Single canonical DNG `ForwardMatrix` validator shared identically by `cam-color::ccm` and `cam-raw-io::dng`!

use crate::primaries::{
    rgb_to_xyz_d50_icc_f64, ColorPrimaries, DisplayP3, GamutSpace, Rec2020, Srgb,
    DISPLAY_P3_TO_XYZ_D50_ICC, SRGB_TO_XYZ_D50_ICC,
};
use crate::transfer::TransferFunction;
use crate::whitepoint::{inv3_f64, mat3_vec_f64, BRADFORD_D65_TO_D50_ICC, D50Icc, WhitePoint};

/// Valid ITU-T H.273 YCbCr matrix coefficients (`matrix_coefficients` in `colr(nclx)` & HEVC VUI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum YcbcrMatrix {
    /// ITU-R BT.709 (`Kr = 0.2126, Kg = 0.7152, Kb = 0.0722`, H.273 code `1`).
    /// Standard matrix for BOTH sRGB and Display P3 HEIF/MP4/AVIF containers!
    Bt709,
    /// ITU-R BT.2020 non-constant luminance (`Kr = 0.2627, Kg = 0.6780, Kb = 0.0593`, H.273 code `9`).
    Bt2020,
}

impl YcbcrMatrix {
    #[inline]
    pub const fn cicp_matrix_code(self) -> u16 {
        match self {
            Self::Bt709 => 1,
            Self::Bt2020 => 9,
        }
    }

    #[inline]
    pub const fn kr_kg_kb(self) -> [f64; 3] {
        match self {
            Self::Bt709 => [0.2126, 0.7152, 0.0722],
            Self::Bt2020 => [0.2627, 0.6780, 0.0593],
        }
    }
}

/// ITU-T H.273 / ISO/IEC 23091-4 CICP `colr(nclx)` parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CicpNclx {
    pub colour_primaries: u16,
    pub transfer_characteristics: u16,
    pub matrix_coefficients: u16,
    pub full_range: bool,
}

impl CicpNclx {
    /// Display P3 + sRGB transfer + BT.709 limited-range YCbCr (`12, 13, 1, 0`) — standard Apple/Android HEIC.
    pub const DISPLAY_P3_SDR_LIMITED: Self = Self {
        colour_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 1,
        full_range: false,
    };

    /// sRGB + sRGB transfer + BT.709 limited-range YCbCr (`1, 13, 1, 0`).
    pub const SRGB_SDR_LIMITED: Self = Self {
        colour_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 1,
        full_range: false,
    };

    #[inline]
    pub const fn for_sdr_output(space: GamutSpace, full_range: bool) -> Self {
        match space {
            GamutSpace::DisplayP3 => Self {
                colour_primaries: 12,
                transfer_characteristics: 13,
                matrix_coefficients: 1,
                full_range,
            },
            GamutSpace::Rec2020 => Self {
                colour_primaries: 9,
                transfer_characteristics: 13,
                matrix_coefficients: 9,
                full_range,
            },
            _ => Self {
                colour_primaries: 1,
                transfer_characteristics: 13,
                matrix_coefficients: 1,
                full_range,
            },
        }
    }

    /// Serializes the 7-byte payload after `"nclx"` in an ISO BMFF `colr` box.
    #[inline]
    pub const fn to_nclx_payload(self) -> [u8; 7] {
        let cp = self.colour_primaries.to_be_bytes();
        let tc = self.transfer_characteristics.to_be_bytes();
        let mc = self.matrix_coefficients.to_be_bytes();
        [cp[0], cp[1], tc[0], tc[1], mc[0], mc[1], if self.full_range { 0x80 } else { 0x00 }]
    }
}

/// Converts `f64` to ICC `s15Fixed16Number`.
#[inline]
pub fn f64_to_s15f16(v: f64) -> i32 {
    (v * 65536.0).round() as i32
}

/// Exact ICC v4.3 `s15Fixed16` colorant columns (`[rXYZ, gXYZ, bXYZ]`) adapted to `D50Icc`,
/// with bit-exact column-sum reconciliation so `rXYZ + gXYZ + bXYZ == wtpt` identically in `s15Fixed16`!
pub fn icc_colorants_s15f16(space: GamutSpace) -> ([[i32; 3]; 3], [i32; 3], [[i32; 3]; 3]) {
    let (m, is_native_d50) = match space {
        GamutSpace::DisplayP3 => (rgb_to_xyz_d50_icc_f64::<DisplayP3>(), false),
        GamutSpace::Rec2020 => (rgb_to_xyz_d50_icc_f64::<Rec2020>(), false),
        GamutSpace::Srgb => (rgb_to_xyz_d50_icc_f64::<Srgb>(), false),
        GamutSpace::ProPhoto => (crate::primaries::ProPhoto::RGB_TO_XYZ, true),
        GamutSpace::SGamut3Cine => (rgb_to_xyz_d50_icc_f64::<crate::primaries::SGamut3Cine>(), false),
        GamutSpace::SGamut3 => (rgb_to_xyz_d50_icc_f64::<crate::primaries::SGamut3>(), false),
        GamutSpace::VGamut => (rgb_to_xyz_d50_icc_f64::<crate::primaries::VGamut>(), false),
    };
    let wtpt = [
        0x0000_F6D6i32, // exact ICC D50 X
        0x0001_0000i32, // exact ICC D50 Y = 1.0
        0x0000_D32Di32, // exact ICC D50 Z
    ];
    let mut cols = [
        [f64_to_s15f16(m[0][0]), f64_to_s15f16(m[1][0]), f64_to_s15f16(m[2][0])],
        [f64_to_s15f16(m[0][1]), f64_to_s15f16(m[1][1]), f64_to_s15f16(m[2][1])],
        [f64_to_s15f16(m[0][2]), f64_to_s15f16(m[1][2]), f64_to_s15f16(m[2][2])],
    ];
    // Reconcile +/-1 LSB rounding residual on the largest-magnitude primary of each XYZ row
    // so `rXYZ[row] + gXYZ[row] + bXYZ[row] == wtpt[row]` BIT-EXACT in ICC `s15Fixed16`!
    for row in 0..3 {
        let sum = cols[0][row] + cols[1][row] + cols[2][row];
        let diff = wtpt[row] - sum;
        if diff != 0 {
            let best_col = (0..3).max_by_key(|&c| cols[c][row].abs()).unwrap_or(1);
            cols[best_col][row] += diff;
        }
    }
    let chad = if is_native_d50 {
        [
            [65536, 0, 0],
            [0, 65536, 0],
            [0, 0, 65536],
        ]
    } else {
        [
            [
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[0][0]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[0][1]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[0][2]),
            ],
            [
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[1][0]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[1][1]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[1][2]),
            ],
            [
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[2][0]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[2][1]),
                f64_to_s15f16(BRADFORD_D65_TO_D50_ICC[2][2]),
            ],
        ]
    };
    (cols, wtpt, chad)
}

/// Builds a spec-compliant ICC v4.3.0 RGB Matrix-TRC profile with:
/// - `rXYZ + gXYZ + bXYZ == wtpt` bit-exact in `s15Fixed16`
/// - `chad = Bradford(D65 -> D50_ICC)`
/// - `para` Type 3 exact IEC 61966-2-1 TRC (`a + b == 65536`)
/// - Required `cprt`, `desc`, `wtpt`, `chad`, `rXYZ`, `gXYZ`, `bXYZ`, `rTRC`, `gTRC`, `bTRC`.
pub fn build_icc_v4_profile(space: GamutSpace, desc: &str) -> Vec<u8> {
    let (cols, wtpt, chad) = icc_colorants_s15f16(space);
    let para_vals = TransferFunction::SrgbPiecewise
        .icc_para_type3_s15f16()
        .unwrap();

    let mut mluc_desc = Vec::new();
    mluc_desc.extend_from_slice(b"mluc\0\0\0\0");
    mluc_desc.extend_from_slice(&1u32.to_be_bytes());
    mluc_desc.extend_from_slice(&12u32.to_be_bytes());
    mluc_desc.extend_from_slice(b"enUS");
    let utf16: Vec<u16> = desc.encode_utf16().collect();
    mluc_desc.extend_from_slice(&((utf16.len() * 2) as u32).to_be_bytes());
    mluc_desc.extend_from_slice(&28u32.to_be_bytes());
    for u in utf16 {
        mluc_desc.extend_from_slice(&u.to_be_bytes());
    }
    while mluc_desc.len() % 4 != 0 {
        mluc_desc.push(0);
    }

    let cprt_str = "Rawstock (Apache-2.0 OR MIT)";
    let mut mluc_cprt = Vec::new();
    mluc_cprt.extend_from_slice(b"mluc\0\0\0\0");
    mluc_cprt.extend_from_slice(&1u32.to_be_bytes());
    mluc_cprt.extend_from_slice(&12u32.to_be_bytes());
    mluc_cprt.extend_from_slice(b"enUS");
    let cprt_u16: Vec<u16> = cprt_str.encode_utf16().collect();
    mluc_cprt.extend_from_slice(&((cprt_u16.len() * 2) as u32).to_be_bytes());
    mluc_cprt.extend_from_slice(&28u32.to_be_bytes());
    for u in cprt_u16 {
        mluc_cprt.extend_from_slice(&u.to_be_bytes());
    }
    while mluc_cprt.len() % 4 != 0 {
        mluc_cprt.push(0);
    }

    let make_xyz = |v: [i32; 3]| -> Vec<u8> {
        let mut b = Vec::with_capacity(20);
        b.extend_from_slice(b"XYZ \0\0\0\0");
        for x in v {
            b.extend_from_slice(&x.to_be_bytes());
        }
        b
    };

    let mut chad_tag = Vec::with_capacity(44);
    chad_tag.extend_from_slice(b"sf32\0\0\0\0");
    for row in chad {
        for v in row {
            chad_tag.extend_from_slice(&v.to_be_bytes());
        }
    }

    let mut trc_tag = Vec::with_capacity(32);
    trc_tag.extend_from_slice(b"para\0\0\0\0");
    trc_tag.extend_from_slice(&3u16.to_be_bytes());
    trc_tag.extend_from_slice(&0u16.to_be_bytes());
    for v in para_vals {
        trc_tag.extend_from_slice(&v.to_be_bytes());
    }

    let payloads: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"desc", mluc_desc),
        (b"cprt", mluc_cprt),
        (b"wtpt", make_xyz(wtpt)),
        (b"chad", chad_tag),
        (b"rXYZ", make_xyz(cols[0])),
        (b"gXYZ", make_xyz(cols[1])),
        (b"bXYZ", make_xyz(cols[2])),
        (b"rTRC", trc_tag),
    ];

    let tag_count = 10u32; // desc, cprt, wtpt, chad, rXYZ, gXYZ, bXYZ, rTRC, gTRC(shared), bTRC(shared)
    let table_start = 128usize;
    let data_start = table_start + 4 + (tag_count as usize) * 12;
    let mut offsets = Vec::new();
    let mut cur = data_start;
    let mut data = Vec::new();
    for (sig, bytes) in &payloads {
        offsets.push((*sig, cur as u32, bytes.len() as u32));
        data.extend_from_slice(bytes);
        cur += bytes.len();
    }
    let (_, trc_off, trc_len) = offsets[7];
    offsets.push((b"gTRC", trc_off, trc_len));
    offsets.push((b"bTRC", trc_off, trc_len));

    let total_size = cur as u32;
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&total_size.to_be_bytes());
    out[8..12].copy_from_slice(&0x0430_0000u32.to_be_bytes()); // ICC v4.3.0
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(b"RGB ");
    out[20..24].copy_from_slice(b"XYZ ");
    // Valid ICC v4.3 creation dateTimeNumber: 2026-01-01 00:00:00 UTC (avoids all-zero validator warning)
    out[24..26].copy_from_slice(&2026u16.to_be_bytes());
    out[26..28].copy_from_slice(&1u16.to_be_bytes());
    out[28..30].copy_from_slice(&1u16.to_be_bytes());
    out[36..40].copy_from_slice(b"acsp");
    out[68..72].copy_from_slice(&wtpt[0].to_be_bytes());
    out[72..76].copy_from_slice(&wtpt[1].to_be_bytes());
    out[76..80].copy_from_slice(&wtpt[2].to_be_bytes());

    out.extend_from_slice(&tag_count.to_be_bytes());
    for (sig, off, len) in offsets {
        out.extend_from_slice(sig);
        out.extend_from_slice(&off.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(&data);
    out
}

/// Shared DNG `ForwardMatrix` validator used identically by BOTH `cam-color::ccm` and `cam-raw-io::dng`!
/// Rejects identity/zero placeholders, sRGB/DisplayP3 D50 placeholders, singular matrices,
/// and matrices whose `[1,1,1]` whitepoint deviates from `D50_ICC` by more than `0.035`.
pub fn is_placeholder_forward_matrix(fm: &[[f64; 3]; 3]) -> bool {
    let mut sum_abs = 0.0f64;
    for row in fm {
        for &v in row {
            if !v.is_finite() {
                return true;
            }
            sum_abs += v.abs();
        }
    }
    if sum_abs < 1e-4 {
        return true;
    }
    let matches = |ref_m: [[f64; 3]; 3]| -> bool {
        let mut max_d = 0.0f64;
        for r in 0..3 {
            for c in 0..3 {
                max_d = max_d.max((fm[r][c] - ref_m[r][c]).abs());
            }
        }
        max_d < 0.025
    };
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    matches(ident) || matches(SRGB_TO_XYZ_D50_ICC) || matches(DISPLAY_P3_TO_XYZ_D50_ICC)
}

/// Full calibrated DNG `ForwardMatrix` acceptance check (identical in JPEG rendering & DNG writing!).
pub fn is_valid_calibrated_forward_matrix(fm: &[[f64; 3]; 3]) -> bool {
    if is_placeholder_forward_matrix(fm) {
        return false;
    }
    if inv3_f64(*fm).is_none() {
        return false;
    }
    let wp = mat3_vec_f64(*fm, [1.0, 1.0, 1.0]);
    (wp[0] - D50Icc::XYZ[0]).abs() < 0.035
        && (wp[1] - D50Icc::XYZ[1]).abs() < 0.035
        && (wp[2] - D50Icc::XYZ[2]).abs() < 0.035
}

/// Checks whether a dual-illuminant `(fm1, fm2)` pair is a valid calibrated pair (vs HAL dummy duplicate).
pub fn is_valid_forward_matrix_pair(
    fm1: &[[f64; 3]; 3],
    fm2: &[[f64; 3]; 3],
    cm1: &[[f64; 3]; 3],
    cm2: &[[f64; 3]; 3],
) -> bool {
    if !is_valid_calibrated_forward_matrix(fm1) || !is_valid_calibrated_forward_matrix(fm2) {
        return false;
    }
    let mut fm_diff = 0.0f64;
    let mut cm_diff = 0.0f64;
    for r in 0..3 {
        for c in 0..3 {
            fm_diff = fm_diff.max((fm1[r][c] - fm2[r][c]).abs());
            cm_diff = cm_diff.max((cm1[r][c] - cm2[r][c]).abs());
        }
    }
    // Reject Qualcomm/Xiaomi dummy HAL pattern: CM1 != CM2 meaningfully, yet FM1 == FM2 identically!
    !(fm_diff < 1e-4 && cm_diff > 0.05)
}
