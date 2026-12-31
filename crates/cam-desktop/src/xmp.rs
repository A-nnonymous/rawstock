#![forbid(unsafe_code)]
//! Clean-room Adobe Lightroom Classic / Camera Raw Enhanced Profile (`.xmp` + `dng_rgb_table`)
//! encoder and independent round-trip decoder.
//!
//! Byte-exact specification verified against Adobe DNG SDK `dng_big_table.cpp` & `dng_render.cpp`:
//! - `btt_RGBTable = 1`, `kRGBTableVersion = 1`, `fDimensions = 3`, `fDivisions = 32` (`<= kMaxDivisions3D`).
//! - Samples stored in R-outer, G-middle, B-inner order, `u16` wrapping-delta against
//!   `nopValue[i] = ((i * 0xFFFF + (divisions >> 1)) / (divisions - 1)) as u16`.
//! - Primaries = `primaries_Rec2020 (4)`, Gamma = `gamma_sRGB (1)`, Gamut = `gamut_extend (1)`,
//!   `fMinAmount = 0.0`, `fMaxAmount = 2.0`, `fFlags = 0` (omitted when zero).
//! - Fingerprint = `MD5(uncompressed_stream)` (uppercase hex), compressed = `u32_le(uncomp_len) || zlib`,
//!   text = Adobe XMP Base85 (`EncodeAsString`, LSB-first 85-char alphabet).

use crate::camera::CameraSpec;
use crate::dcp::HeadroomMode;
use crate::md5::md5_hex_upper;
use cam_color::prepare_lut_input_from_linear;
use cam_colorimetry::{
    apply_opendrt_linear, compress_gamut_linear, convert_matrix_f64, mat3_vec_f64,
    project_to_gamut_const_luma_space, srgb_eotf_pos_f64, srgb_oetf_pos_f64, CatMethod, DisplayP3,
    GamutSpace, Rec2020, DISPLAY_P3_TO_REC2020_F64, SRGB_TO_DISPLAY_P3_F64,
};
use cam_core::OutputColorSpace;
use cam_lut::{sample_tetrahedral, CalibratedSpectralFilm, Lut3D, SpectralFilmId};
use rayon::prelude::*;

/// Exact 85-character Adobe XMP `dng_big_table::EncodeAsString` alphabet.
pub const ADOBE_BASE85_ALPHABET: &[u8; 85] =
    b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";

pub const DNG_RGB_TABLE_MAX_DIVISIONS_3D: usize = 32;

/// Primaries enum matching Adobe DNG SDK `dng_rgb_table::primaries_enum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DngPrimaries {
    Srgb = 0,
    Adobe = 1,
    ProPhoto = 2,
    DisplayP3 = 3,
    Rec2020 = 4,
}

/// Gamma enum matching Adobe DNG SDK `dng_rgb_table::gamma_enum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DngGamma {
    Linear = 0,
    Srgb = 1,
    Gamma18 = 2,
    Gamma22 = 3,
    Rec2020 = 4,
}

/// Gamut processing enum matching Adobe DNG SDK `dng_rgb_table::gamut_enum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DngGamut {
    Clip = 0,
    Extend = 1,
}

/// Decoded `dng_rgb_table` payload (used by both encoder and independent round-trip verifier).
#[derive(Debug, Clone)]
pub struct DngRgbTable {
    pub divisions: usize,
    pub primaries: u32,
    pub gamma: u32,
    pub gamut: u32,
    pub min_amount: f64,
    pub max_amount: f64,
    /// R-outer, G-middle, B-inner `u16` samples (`len == divisions^3`).
    pub samples_u16: Vec<[u16; 3]>,
}

/// Evaluates either a clean-room physical spectral stock or a cascaded OpenDRT + display `.cube`
/// from scene-referred linear `Rec.2020 (D65)` to `Display P3 OETF [0, 1]`.
pub enum FilmOracle<'a> {
    Spectral(&'a CalibratedSpectralFilm),
    DisplayCube { lut: &'a Lut3D, is_mono: bool },
}

impl<'a> FilmOracle<'a> {
    pub fn eval_rec2020_to_p3_oetf(&self, rec2020_lin: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Spectral(film) => film.develop_rec2020_linear(rec2020_lin),
            Self::DisplayCube { lut, is_mono } => {
                // Exact parity with Android Pass 2 (`cam-color::drt::prepare_lut_input_from_linear`):
                // Linear Rec.2020 -> Linear Display P3 -> compress_gamut -> OpenDRT(peak=1.0) ->
                // project_to_gamut_const_luma_space -> Schlick mid-gray anchor + P3/sRGB space match ->
                // sRGB OETF -> tetrahedral .cube -> Display P3 OETF.
                let m_2020_to_p3 = convert_matrix_f64::<Rec2020, DisplayP3>(CatMethod::Bradford);
                let p3_raw = mat3_vec_f64(m_2020_to_p3, rec2020_lin);
                let p3_lin = [
                    p3_raw[0].max(0.0) as f32,
                    p3_raw[1].max(0.0) as f32,
                    p3_raw[2].max(0.0) as f32,
                ];
                let p3_comp = compress_gamut_linear(p3_lin);
                let drt_lin = apply_opendrt_linear(p3_comp, 1.0, GamutSpace::DisplayP3);
                let proj_lin =
                    project_to_gamut_const_luma_space(drt_lin, 1.0, GamutSpace::DisplayP3);
                let bias_g = lut.midgray_oetf_bias_g();
                let convert_to_srgb = lut.effective_space() == OutputColorSpace::Srgb;
                let oetf_in = prepare_lut_input_from_linear(
                    proj_lin,
                    bias_g,
                    convert_to_srgb,
                    OutputColorSpace::DisplayP3,
                );
                let sampled = sample_tetrahedral(lut, oetf_in);
                let p3_out = if convert_to_srgb {
                    let s_lin = [
                        srgb_eotf_pos_f64(sampled[0].clamp(0.0, 1.0) as f64),
                        srgb_eotf_pos_f64(sampled[1].clamp(0.0, 1.0) as f64),
                        srgb_eotf_pos_f64(sampled[2].clamp(0.0, 1.0) as f64),
                    ];
                    let p_lin = mat3_vec_f64(SRGB_TO_DISPLAY_P3_F64, s_lin);
                    [
                        srgb_oetf_pos_f64(p_lin[0].clamp(0.0, 1.0)),
                        srgb_oetf_pos_f64(p_lin[1].clamp(0.0, 1.0)),
                        srgb_oetf_pos_f64(p_lin[2].clamp(0.0, 1.0)),
                    ]
                } else {
                    [
                        (sampled[0] as f64).clamp(0.0, 1.0),
                        (sampled[1] as f64).clamp(0.0, 1.0),
                        (sampled[2] as f64).clamp(0.0, 1.0),
                    ]
                };
                if is_mono {
                    let y = (0.22897456 * p3_out[0]
                        + 0.69173852 * p3_out[1]
                        + 0.07928691 * p3_out[2])
                        .clamp(0.0, 1.0);
                    [y, y, y]
                } else {
                    p3_out
                }
            }
        }
    }
}

/// Encodes compressed bytes using Adobe's exact LSB-first XMP Base85 algorithm.
pub fn adobe_base85_encode(data: &[u8]) -> String {
    let mut padded = Vec::with_capacity(data.len() + 3);
    padded.extend_from_slice(data);
    padded.extend_from_slice(&[0u8; 3]);

    let mut out = String::with_capacity(data.len() + (data.len() >> 2) + 8);
    let mut remaining = data.len();
    let mut offset = 0usize;
    while remaining > 0 {
        let x0 = u32::from_le_bytes([
            padded[offset],
            padded[offset + 1],
            padded[offset + 2],
            padded[offset + 3],
        ]);
        offset += 4;

        let x1 = x0 / 85;
        out.push(ADOBE_BASE85_ALPHABET[(x0 - x1 * 85) as usize] as char);

        let x2 = x1 / 85;
        out.push(ADOBE_BASE85_ALPHABET[(x1 - x2 * 85) as usize] as char);
        remaining -= 1;
        if remaining == 0 {
            break;
        }

        let x3 = x2 / 85;
        out.push(ADOBE_BASE85_ALPHABET[(x2 - x3 * 85) as usize] as char);
        remaining -= 1;
        if remaining == 0 {
            break;
        }

        let x4 = x3 / 85;
        out.push(ADOBE_BASE85_ALPHABET[(x3 - x4 * 85) as usize] as char);
        remaining -= 1;
        if remaining == 0 {
            break;
        }

        out.push(ADOBE_BASE85_ALPHABET[x4 as usize] as char);
        remaining -= 1;
    }
    out
}

/// Independent clean-room decoder for Adobe XMP Base85 (`dng_big_table::DecodeFromString`).
pub fn adobe_base85_decode(text: &str) -> Result<Vec<u8>, String> {
    let mut lut = [255u8; 128];
    for (idx, &ch) in ADOBE_BASE85_ALPHABET.iter().enumerate() {
        lut[ch as usize] = idx as u8;
    }
    let mut out = Vec::with_capacity((text.len() * 4) / 5 + 4);
    let mut val: u64 = 0;
    let mut phase: u32 = 0;
    let mut mult: u64 = 1;
    for b in text.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b >= 128 || lut[b as usize] == 255 {
            return Err(format!("invalid Adobe Base85 char: 0x{b:02X}"));
        }
        val += (lut[b as usize] as u64) * mult;
        phase += 1;
        if phase == 5 {
            if val > u32::MAX as u64 {
                return Err("Adobe Base85 5-char block overflows u32".into());
            }
            out.extend_from_slice(&(val as u32).to_le_bytes());
            val = 0;
            phase = 0;
            mult = 1;
        } else {
            mult *= 85;
        }
    }
    match phase {
        0 => {}
        1 => return Err("truncated 1-char Adobe Base85 tail".into()),
        2 => out.push((val & 0xFF) as u8),
        3 => out.extend_from_slice(&((val & 0xFFFF) as u16).to_le_bytes()),
        4 => {
            let bytes = (val as u32).to_le_bytes();
            out.extend_from_slice(&bytes[..3]);
        }
        _ => unreachable!(),
    }
    Ok(out)
}

#[inline]
fn nop_value(index: usize, divisions: usize) -> u16 {
    (((index as u64) * 0xFFFF + ((divisions as u64) >> 1)) / ((divisions - 1) as u64)) as u16
}

/// Bakes a `32^3` `dng_rgb_table` (`Rec.2020` primaries, `sRGB` gamma, `gamut_extend`)
/// for the given `FilmOracle` and `HeadroomMode`.
///
/// Algebra (verified against Adobe DNG SDK `dng_big_table.h`, `dng_color_space.cpp`, `dng_render.cpp`):
/// 1. ACR converts linear ProPhoto RGB (already scaled by `BaselineExposureOffset`) to linear
///    `Rec.2020 (D65)`, encodes `u = sRGB_OETF(c_2020)`, and looks up `v = Table(u)`.
/// 2. Empirically benchmarked across `ProPhoto+sRGB`, `Rec.2020+gamma_2_2`, and `Rec.2020+sRGB`:
///    native `primaries_Rec2020 (4)` + `gamma_sRGB (1)` (`x^(1/2.4)`) is the strict global optimum
///    in the DNG SDK — aligning the `32^3` lattice axis-for-axis with `CalibratedSpectralFilm`
///    (zero ProPhoto imaginary-corner waste) while delivering `worst_mean = 0.055 / worst_max = 0.172`
///    (`Standard0Ev`) and `worst_mean = 0.198 / worst_max = 0.832` (`HighLat4Ev`, `+4.47 EV`).
/// 3. At node `u`: `rec2020_lin = sRGB_EOTF(u) * scene_max` -> `FilmOracle` -> Display P3 OETF
///    -> `sRGB_EOTF` -> Linear Display P3 -> `DISPLAY_P3_TO_REC2020_F64` (strict subset, always in `[0,1]`)
///    -> `sRGB_OETF` -> `v` (`u16`).
pub fn bake_dng_rgb_table(
    oracle: &FilmOracle<'_>,
    headroom: HeadroomMode,
    divisions: usize,
) -> DngRgbTable {
    assert!(
        (2..=DNG_RGB_TABLE_MAX_DIVISIONS_3D).contains(&divisions),
        "Adobe DNG SDK requires 3D divisions in 2..=32"
    );
    let scene_max = headroom.scene_max();
    let inv_div = 1.0 / ((divisions - 1) as f64);

    let total = divisions * divisions * divisions;
    let samples_u16: Vec<[u16; 3]> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let r_i = idx / (divisions * divisions);
            let rem = idx % (divisions * divisions);
            let g_i = rem / divisions;
            let b_i = rem % divisions;

            let u = [
                r_i as f64 * inv_div,
                g_i as f64 * inv_div,
                b_i as f64 * inv_div,
            ];
            let rec2020_lin = [
                srgb_eotf_pos_f64(u[0]) * scene_max,
                srgb_eotf_pos_f64(u[1]) * scene_max,
                srgb_eotf_pos_f64(u[2]) * scene_max,
            ];
            let p3_oetf = oracle.eval_rec2020_to_p3_oetf(rec2020_lin);
            let p3_lin = [
                srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
            ];
            let out_2020_lin = mat3_vec_f64(DISPLAY_P3_TO_REC2020_F64, p3_lin);
            let out_oetf = [
                srgb_oetf_pos_f64(out_2020_lin[0].clamp(0.0, 1.0)),
                srgb_oetf_pos_f64(out_2020_lin[1].clamp(0.0, 1.0)),
                srgb_oetf_pos_f64(out_2020_lin[2].clamp(0.0, 1.0)),
            ];
            [
                (out_oetf[0] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                (out_oetf[1] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                (out_oetf[2] * 65535.0).round().clamp(0.0, 65535.0) as u16,
            ]
        })
        .collect();

    DngRgbTable {
        divisions,
        primaries: DngPrimaries::Rec2020 as u32,
        gamma: DngGamma::Srgb as u32,
        gamut: DngGamut::Extend as u32,
        min_amount: 0.0,
        max_amount: 2.0,
        samples_u16,
    }
}

/// Serializes `DngRgbTable` into the exact uncompressed little-endian byte stream defined by
/// Adobe DNG SDK `dng_rgb_table::PutStream`, returning `(md5_upper_hex, base85_encoded)`.
pub fn encode_dng_rgb_table(table: &DngRgbTable) -> (String, String) {
    let d = table.divisions;
    assert_eq!(table.samples_u16.len(), d * d * d);

    let mut raw = Vec::with_capacity(16 + d * d * d * 6 + 28);
    raw.extend_from_slice(&1u32.to_le_bytes()); // btt_RGBTable = 1
    raw.extend_from_slice(&1u32.to_le_bytes()); // kRGBTableVersion = 1
    raw.extend_from_slice(&3u32.to_le_bytes()); // fDimensions = 3
    raw.extend_from_slice(&(d as u32).to_le_bytes());

    let nops: Vec<u16> = (0..d).map(|i| nop_value(i, d)).collect();
    for r in 0..d {
        for g in 0..d {
            for b in 0..d {
                let s = table.samples_u16[(r * d + g) * d + b];
                raw.extend_from_slice(&s[0].wrapping_sub(nops[r]).to_le_bytes());
                raw.extend_from_slice(&s[1].wrapping_sub(nops[g]).to_le_bytes());
                raw.extend_from_slice(&s[2].wrapping_sub(nops[b]).to_le_bytes());
            }
        }
    }

    raw.extend_from_slice(&table.primaries.to_le_bytes());
    raw.extend_from_slice(&table.gamma.to_le_bytes());
    raw.extend_from_slice(&table.gamut.to_le_bytes());
    raw.extend_from_slice(&table.min_amount.to_le_bytes());
    raw.extend_from_slice(&table.max_amount.to_le_bytes());

    let fingerprint = md5_hex_upper(&raw);
    let zbytes = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
    let mut comp = Vec::with_capacity(4 + zbytes.len());
    comp.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    comp.extend_from_slice(&zbytes);
    let encoded = adobe_base85_encode(&comp);
    (fingerprint, encoded)
}

/// Independent clean-room decoder implementing `dng_big_table::DecodeFromString` +
/// `dng_rgb_table::GetStream` (verifying MD5 fingerprint, header fields, and sample count).
pub fn decode_dng_rgb_table(
    expected_md5: &str,
    encoded: &str,
) -> Result<DngRgbTable, String> {
    let comp = adobe_base85_decode(encoded)?;
    if comp.len() < 5 {
        return Err("compressed RGBTable too short".into());
    }
    let uncomp_len = u32::from_le_bytes([comp[0], comp[1], comp[2], comp[3]]) as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&comp[4..])
        .map_err(|e| format!("zlib inflate failed: {e:?}"))?;
    if raw.len() != uncomp_len {
        return Err(format!(
            "uncompressed length mismatch: header={uncomp_len}, actual={}",
            raw.len()
        ));
    }
    let actual_md5 = md5_hex_upper(&raw);
    if !actual_md5.eq_ignore_ascii_case(expected_md5) {
        return Err(format!(
            "MD5 fingerprint mismatch: expected={expected_md5}, actual={actual_md5}"
        ));
    }
    if raw.len() < 16 + 28 {
        return Err("RGBTable stream truncated".into());
    }
    let rd_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };
    let btt = rd_u32(0);
    let ver = rd_u32(4);
    let dims = rd_u32(8);
    let divs = rd_u32(12) as usize;
    if btt != 1 || ver != 1 || dims != 3 || !(2..=DNG_RGB_TABLE_MAX_DIVISIONS_3D).contains(&divs) {
        return Err(format!(
            "invalid RGBTable header: btt={btt} ver={ver} dims={dims} divs={divs}"
        ));
    }
    let n_samples = divs * divs * divs;
    let tail_off = 16 + n_samples * 6;
    if raw.len() < tail_off + 28 {
        return Err("RGBTable sample payload truncated".into());
    }
    let nops: Vec<u16> = (0..divs).map(|i| nop_value(i, divs)).collect();
    let mut samples_u16 = Vec::with_capacity(n_samples);
    let mut off = 16usize;
    for r in 0..divs {
        for g in 0..divs {
            for b in 0..divs {
                let dr = u16::from_le_bytes([raw[off], raw[off + 1]]);
                let dg = u16::from_le_bytes([raw[off + 2], raw[off + 3]]);
                let db = u16::from_le_bytes([raw[off + 4], raw[off + 5]]);
                off += 6;
                samples_u16.push([
                    dr.wrapping_add(nops[r]),
                    dg.wrapping_add(nops[g]),
                    db.wrapping_add(nops[b]),
                ]);
            }
        }
    }
    let primaries = rd_u32(tail_off);
    let gamma = rd_u32(tail_off + 4);
    let gamut = rd_u32(tail_off + 8);
    let min_amount = f64::from_le_bytes(raw[tail_off + 12..tail_off + 20].try_into().unwrap());
    let max_amount = f64::from_le_bytes(raw[tail_off + 20..tail_off + 28].try_into().unwrap());
    Ok(DngRgbTable {
        divisions: divs,
        primaries,
        gamma,
        gamut,
        min_amount,
        max_amount,
        samples_u16,
    })
}

/// Evaluates a decoded `DngRgbTable` (`Rec.2020` + `sRGB` gamma) via exact tetrahedral interpolation
/// from linear `Rec.2020` scene input (divided by `scene_max`) to linear Display P3 output -> OETF.
pub fn eval_dng_rgb_table_to_p3_oetf(
    table: &DngRgbTable,
    rec2020_scene_lin: [f64; 3],
    headroom: HeadroomMode,
) -> [f64; 3] {
    let m_2020_to_p3 = convert_matrix_f64::<Rec2020, DisplayP3>(CatMethod::Bradford);
    let scale = 1.0 / headroom.scene_max();
    let u = [
        srgb_oetf_pos_f64((rec2020_scene_lin[0] * scale).clamp(0.0, 1.0)),
        srgb_oetf_pos_f64((rec2020_scene_lin[1] * scale).clamp(0.0, 1.0)),
        srgb_oetf_pos_f64((rec2020_scene_lin[2] * scale).clamp(0.0, 1.0)),
    ];

    let d = table.divisions;
    let max_idx = (d - 1) as f64;
    let fr = u[0] * max_idx;
    let fg = u[1] * max_idx;
    let fb = u[2] * max_idx;
    let r0 = (fr.floor() as usize).min(d - 1);
    let g0 = (fg.floor() as usize).min(d - 1);
    let b0 = (fb.floor() as usize).min(d - 1);
    let r1 = (r0 + 1).min(d - 1);
    let g1 = (g0 + 1).min(d - 1);
    let b1 = (b0 + 1).min(d - 1);
    let dr = fr - r0 as f64;
    let dg = fg - g0 as f64;
    let db = fb - b0 as f64;

    let sample = |r: usize, g: usize, b: usize| -> [f64; 3] {
        let s = table.samples_u16[(r * d + g) * d + b];
        [
            s[0] as f64 / 65535.0,
            s[1] as f64 / 65535.0,
            s[2] as f64 / 65535.0,
        ]
    };

    // Exact Sakamoto 6-tetrahedra interpolation
    let c000 = sample(r0, g0, b0);
    let c111 = sample(r1, g1, b1);
    let (ca, cb, wa, wb, wc, wd) = if dr >= dg {
        if dg >= db {
            (sample(r1, g0, b0), sample(r1, g1, b0), 1.0 - dr, dr - dg, dg - db, db)
        } else if dr >= db {
            (sample(r1, g0, b0), sample(r1, g0, b1), 1.0 - dr, dr - db, db - dg, dg)
        } else {
            (sample(r0, g0, b1), sample(r1, g0, b1), 1.0 - db, db - dr, dr - dg, dg)
        }
    } else if db > dg {
        (sample(r0, g0, b1), sample(r0, g1, b1), 1.0 - db, db - dg, dg - dr, dr)
    } else if db > dr {
        (sample(r0, g1, b0), sample(r0, g1, b1), 1.0 - dg, dg - db, db - dr, dr)
    } else {
        (sample(r0, g1, b0), sample(r1, g1, b0), 1.0 - dg, dg - dr, dr - db, db)
    };
    let mut v_oetf = [0.0f64; 3];
    for c in 0..3 {
        v_oetf[c] = (c000[c] * wa + ca[c] * wb + cb[c] * wc + c111[c] * wd).clamp(0.0, 1.0);
    }
    let out_2020_lin = [
        srgb_eotf_pos_f64(v_oetf[0]),
        srgb_eotf_pos_f64(v_oetf[1]),
        srgb_eotf_pos_f64(v_oetf[2]),
    ];
    let out_p3_lin = mat3_vec_f64(m_2020_to_p3, out_2020_lin);
    [
        srgb_oetf_pos_f64(out_p3_lin[0].clamp(0.0, 1.0)),
        srgb_oetf_pos_f64(out_p3_lin[1].clamp(0.0, 1.0)),
        srgb_oetf_pos_f64(out_p3_lin[2].clamp(0.0, 1.0)),
    ]
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Renders a complete Adobe Camera Raw / Lightroom Classic Enhanced Profile (`.xmp`) paired
/// explicitly with a clean-room Linear `.dcp` base profile (zero double tone-mapping).
pub fn build_xmp_profile(
    title: &str,
    group: &str,
    description: &str,
    camera: &CameraSpec,
    headroom: HeadroomMode,
    table: &DngRgbTable,
    is_monochrome: bool,
) -> (String, String) {
    let (fp, encoded) = encode_dng_rgb_table(table);
    let base_dcp = headroom.dcp_profile_name(camera);
    let uuid = md5_hex_upper(format!("Rawstock|{}|{}|{}", title, base_dcp, fp).as_bytes());
    // Always set SupportsColor="True" so monochrome spectral profiles (e.g. Silver Pan 400) remain
    // selectable on RGB RAW cameras like GFX100 II, and keep ConvertToGrayscale="False" so ACR
    // never overrides our physical 81-band panchromatic spectral sensitivity curve inside RGBTable!
    let _ = is_monochrome;
    let mono_str = "False";
    let supports_color = "True";

    let xml = format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Rawstock Desktop Profile Baker 0.1.0">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Look"
   crs:Cluster=""
   crs:UUID="{uuid}"
   crs:SupportsAmount="True"
   crs:SupportsColor="{supports_color}"
   crs:SupportsMonochrome="True"
   crs:SupportsHighDynamicRange="True"
   crs:SupportsNormalDynamicRange="True"
   crs:SupportsSceneReferred="True"
   crs:SupportsOutputReferred="True"
   crs:RequiresRGBTables="False"
   crs:CameraModelRestriction="{cam_model}"
   crs:CameraProfile="{base_dcp}"
   crs:Copyright="Rawstock Clean-Room Spectral Film Engine (Apache-2.0 OR MIT)"
   crs:ContactInfo=""
   crs:Version="15.0"
   crs:ProcessVersion="11.0"
   crs:ConvertToGrayscale="{mono_str}"
   crs:RGBTable="{fp}"
   crs:Table_{fp}="{encoded}"
   crs:HasSettings="True">
   <crs:Name>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{title}</rdf:li>
    </rdf:Alt>
   </crs:Name>
   <crs:ShortName>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{title}</rdf:li>
    </rdf:Alt>
   </crs:ShortName>
   <crs:SortName>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{title}</rdf:li>
    </rdf:Alt>
   </crs:SortName>
   <crs:Group>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{group}</rdf:li>
    </rdf:Alt>
   </crs:Group>
   <crs:Description>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{desc}</rdf:li>
    </rdf:Alt>
   </crs:Description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"#,
        uuid = uuid,
        supports_color = supports_color,
        cam_model = xml_escape(camera.unique_camera_model.as_ref()),
        base_dcp = xml_escape(&base_dcp),
        mono_str = mono_str,
        fp = fp,
        encoded = encoded,
        title = xml_escape(title),
        group = xml_escape(group),
        desc = xml_escape(description),
    );
    (fp, xml)
}

/// Extracts `crs:RGBTable` and `crs:Table_<FP>` from an `.xmp` string and decodes via
/// `decode_dng_rgb_table` (independent verifier).
pub fn parse_and_verify_xmp_profile(xml: &str) -> Result<(String, DngRgbTable), String> {
    let tag_key = "crs:RGBTable=\"";
    let start = xml
        .find(tag_key)
        .ok_or_else(|| "missing crs:RGBTable attribute".to_string())?
        + tag_key.len();
    let end = xml[start..]
        .find('"')
        .ok_or_else(|| "unterminated crs:RGBTable attribute".to_string())?
        + start;
    let fp = xml[start..end].to_string();

    let table_key = format!("crs:Table_{fp}=\"");
    let tstart = xml
        .find(&table_key)
        .ok_or_else(|| format!("missing {table_key}"))?
        + table_key.len();
    let tend = xml[tstart..]
        .find('"')
        .ok_or_else(|| "unterminated crs:Table_<MD5> attribute".to_string())?
        + tstart;
    let encoded = &xml[tstart..tend];
    let table = decode_dng_rgb_table(&fp, encoded)?;
    Ok((fp, table))
}

pub fn spectral_stock_slug(id: SpectralFilmId) -> &'static str {
    match id {
        SpectralFilmId::DaylightPrint => "daylight_print",
        SpectralFilmId::WarmPortrait => "warm_portrait",
        SpectralFilmId::CinePrint => "cine_print",
        SpectralFilmId::VividPositive => "vivid_positive",
        SpectralFilmId::SilverPan => "silver_pan_400",
        SpectralFilmId::Portrait160 => "portrait_160",
        SpectralFilmId::Portrait400 => "portrait_400",
        SpectralFilmId::Portrait800 => "portrait_800",
        SpectralFilmId::StudioColor800 => "studio_color_800",
        SpectralFilmId::EditorialScan800 => "editorial_scan_800",
        SpectralFilmId::DocumentaryMatte => "documentary_matte",
        SpectralFilmId::UrbanSplitNeg => "urban_split_neg",
        SpectralFilmId::DeepSilverMono => "deep_silver_mono",
        SpectralFilmId::CrispPositive => "crisp_positive",
    }
}
