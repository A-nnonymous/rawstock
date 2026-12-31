#![forbid(unsafe_code)]
//! Clean-room Capture One Camera Input ICC v2.4 Profile (`.icm`, `A2B0` `lut16Type` / `mft2`)
//! and `.costyle` XML generator + independent ICC `mft2` evaluator.
//!
//! First-principles design invariants:
//! - **ICC v2.4 (`0x02400000`) `scnr` Input Profile** with **`PCS = XYZ `** (`u1Fixed15Number`,
//!   `0 .. 1.99997`) -> avoids v4 input-profile rejections in Capture One AND completely eliminates
//!   v2 `Lab` `±128` chroma clipping on saturated film colors.
//! - **Shared `apple_log_encode_f64` 1D Input Shaper (4096 entries)** followed by a **`33^3` 16-bit
//!   CLUT** -> shares optimal constant-stops-per-node layout with Android `.cube` across both toe
//!   and shoulder!
//! - Two Capture One `Linear Response` variants:
//!   - `Standard0Ev`: `scene_max = 1.0` (`0 EV` parity with Capture One Exposure, `+2.47 EV` shoulder).
//!   - `HighLat4Ev`: `scene_max = 4.0` (`-2 EV` Exposure in `.costyle`, `+4.47 EV` shoulder for 102MP GFX100 II).

use crate::camera::CameraSpec;
use crate::dcp::HeadroomMode;
use crate::md5::md5_hex_upper;
use crate::xmp::FilmOracle;
use cam_colorimetry::{
    apple_log_decode_f64, apple_log_encode_f64, mat3_vec_f64, srgb_eotf_pos_f64, srgb_oetf_pos_f64,
    DISPLAY_P3_TO_XYZ_D50_ICC, XYZ_D50_ICC_TO_DISPLAY_P3,
};
use rayon::prelude::*;

pub const ICC_SHAPER_ENTRIES: usize = 4096;
pub const ICC_CLUT_GRID: usize = 33;

/// Normalized `apple_log` shaper `[0, 1] -> [0, 1]` covering linear `[0, scene_max]`.
#[inline]
pub fn shaper_encode(lin_norm: f64, scene_max: f64) -> f64 {
    let al_min = apple_log_encode_f64(0.0);
    let al_max = apple_log_encode_f64(scene_max);
    let al = apple_log_encode_f64((lin_norm.clamp(0.0, 1.0)) * scene_max);
    ((al - al_min) / (al_max - al_min)).clamp(0.0, 1.0)
}

/// Exact inverse of `shaper_encode`, returning scene-linear value in `[0, scene_max]`.
#[inline]
pub fn shaper_decode_to_scene(u: f64, scene_max: f64) -> f64 {
    let al_min = apple_log_encode_f64(0.0);
    let al_max = apple_log_encode_f64(scene_max);
    let al = al_min + u.clamp(0.0, 1.0) * (al_max - al_min);
    apple_log_decode_f64(al).max(0.0)
}

#[inline]
fn f64_to_u1f15(v: f64) -> u16 {
    (v.clamp(0.0, 65535.0 / 32768.0) * 32768.0).round().clamp(0.0, 65535.0) as u16
}

#[inline]
fn u1f15_to_f64(v: u16) -> f64 {
    (v as f64) / 32768.0
}

fn push_tag_desc_v2(text: &str) -> Vec<u8> {
    let ascii = text.as_bytes();
    let count = (ascii.len() + 1) as u32;
    let mut b = Vec::with_capacity(12 + ascii.len() + 1 + 80);
    b.extend_from_slice(b"desc");
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&count.to_be_bytes());
    b.extend_from_slice(ascii);
    b.push(0);
    // Unicode language code (4) + Unicode count (4)
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    // ScriptCode code (2) + count (1) + 67-byte padded Macintosh description
    b.extend_from_slice(&0u16.to_be_bytes());
    b.push(0);
    b.extend_from_slice(&[0u8; 67]);
    b
}

fn push_tag_text_v2(text: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + text.len() + 1);
    b.extend_from_slice(b"text");
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(text.as_bytes());
    b.push(0);
    b
}

/// Linear identity ICC v2 `curv` tag (`count = 0` means exact `y = x` gamma 1.0 per ICC.1:2001-04).
fn push_tag_linear_curv() -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    b.extend_from_slice(b"curv");
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes()); // count = 0 -> identity curve
    b
}

fn push_tag_wtpt_d50() -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    b.extend_from_slice(b"XYZ ");
    b.extend_from_slice(&0u32.to_be_bytes());
    // Exact ICC D50 PCS whitepoint in s15Fixed16Number
    b.extend_from_slice(&0x0000_F6D6u32.to_be_bytes());
    b.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    b.extend_from_slice(&0x0000_D32Du32.to_be_bytes());
    b
}

/// Builds a complete ICC v2.4 `scnr` Camera Input Profile (`.icm`) with `PCS = XYZ ` and
/// `A2B0` `lut16Type` (`mft2`): 4096-entry `apple_log` input shaper + `33^3` 16-bit CLUT.
pub fn build_c1_input_icc(
    description: &str,
    camera: &CameraSpec,
    oracle: &FilmOracle<'_>,
    headroom: HeadroomMode,
) -> Vec<u8> {
    let scene_max = headroom.scene_max();
    let m_cam_to_2020 = camera.wb_camera_to_rec2020_d65();

    // 1. 4096-entry 1D input shaper table (identical across R/G/B)
    let mut shaper_u16 = Vec::with_capacity(ICC_SHAPER_ENTRIES);
    let inv_n = 1.0 / ((ICC_SHAPER_ENTRIES - 1) as f64);
    for i in 0..ICC_SHAPER_ENTRIES {
        let s = shaper_encode(i as f64 * inv_n, scene_max);
        shaper_u16.push((s * 65535.0).round().clamp(0.0, 65535.0) as u16);
    }

    // 2. 33^3 16-bit CLUT in ICC standard R-outer, G-middle, B-inner order -> XYZ_D50 u1Fixed15
    let g = ICC_CLUT_GRID;
    let inv_g = 1.0 / ((g - 1) as f64);
    let clut_entries: Vec<[u16; 3]> = (0..(g * g * g))
        .into_par_iter()
        .map(|idx| {
            let r_i = idx / (g * g);
            let rem = idx % (g * g);
            let g_i = rem / g;
            let b_i = rem % g;

            let cam_lin = [
                shaper_decode_to_scene(r_i as f64 * inv_g, scene_max),
                shaper_decode_to_scene(g_i as f64 * inv_g, scene_max),
                shaper_decode_to_scene(b_i as f64 * inv_g, scene_max),
            ];
            let rec2020_raw = mat3_vec_f64(m_cam_to_2020, cam_lin);
            let rec2020_lin = [
                rec2020_raw[0].max(0.0),
                rec2020_raw[1].max(0.0),
                rec2020_raw[2].max(0.0),
            ];
            let p3_oetf = oracle.eval_rec2020_to_p3_oetf(rec2020_lin);
            let p3_lin = [
                srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
                srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
            ];
            let xyz50 = mat3_vec_f64(DISPLAY_P3_TO_XYZ_D50_ICC, p3_lin);
            [
                f64_to_u1f15(xyz50[0]),
                f64_to_u1f15(xyz50[1]),
                f64_to_u1f15(xyz50[2]),
            ]
        })
        .collect();

    // 3. Serialize `mft2` (`lut16Type`) A2B0 tag
    let mut a2b0 = Vec::with_capacity(
        52 + 3 * ICC_SHAPER_ENTRIES * 2 + g * g * g * 6 + 3 * 2 * 2,
    );
    a2b0.extend_from_slice(b"mft2");
    a2b0.extend_from_slice(&0u32.to_be_bytes()); // reserved
    a2b0.push(3); // input channels
    a2b0.push(3); // output channels
    a2b0.push(g as u8); // CLUT grid points
    a2b0.push(0); // padding
    // 3x3 identity matrix in s15Fixed16Number (ignored by ICC CMM for RGB input, required by spec)
    let id_mat: [i32; 9] = [65536, 0, 0, 0, 65536, 0, 0, 0, 65536];
    for e in id_mat {
        a2b0.extend_from_slice(&e.to_be_bytes());
    }
    a2b0.extend_from_slice(&(ICC_SHAPER_ENTRIES as u16).to_be_bytes()); // input table entries
    a2b0.extend_from_slice(&2u16.to_be_bytes()); // output table entries (identity)
    // Input tables: 3 channels x 4096 u16 BE
    for _ch in 0..3 {
        for &v in &shaper_u16 {
            a2b0.extend_from_slice(&v.to_be_bytes());
        }
    }
    // CLUT: 33^3 x 3 u16 BE
    for c in &clut_entries {
        a2b0.extend_from_slice(&c[0].to_be_bytes());
        a2b0.extend_from_slice(&c[1].to_be_bytes());
        a2b0.extend_from_slice(&c[2].to_be_bytes());
    }
    // Output tables: 3 channels x 2 identity entries [0, 65535]
    for _ch in 0..3 {
        a2b0.extend_from_slice(&0u16.to_be_bytes());
        a2b0.extend_from_slice(&0xFFFFu16.to_be_bytes());
    }

    // 4. Assemble ICC v2.4 header + alphabetically sorted tag table (ICC.1:2001-04 + Apple ColorSync strict compliance).
    //    Includes exact camera ForwardMatrix1 fallback colorants (`rXYZ/gXYZ/bXYZ`, bit-exact sum == wtpt)
    //    and identity `curv` TRCs (`rTRC/gTRC/bTRC`) required by macOS ColorSync / `sips --verify` on 3-ch `scnr`
    //    profiles; ICC CMMs (Capture One & ColorSync) give strict precedence to `A2B0` (`mft2`)!
    let fm1 = camera.forward_matrix_d65();
    let wtpt_s15: [i32; 3] = [0x0000_F6D6, 0x0001_0000, 0x0000_D32D];
    let mut cols_s15 = [
        [
            (fm1[0][0] * 65536.0).round() as i32,
            (fm1[1][0] * 65536.0).round() as i32,
            (fm1[2][0] * 65536.0).round() as i32,
        ],
        [
            (fm1[0][1] * 65536.0).round() as i32,
            (fm1[1][1] * 65536.0).round() as i32,
            (fm1[2][1] * 65536.0).round() as i32,
        ],
        [
            (fm1[0][2] * 65536.0).round() as i32,
            (fm1[1][2] * 65536.0).round() as i32,
            (fm1[2][2] * 65536.0).round() as i32,
        ],
    ];
    // Bit-exact reconciliation so rXYZ + gXYZ + bXYZ == wtpt identically in s15Fixed16 (zero ColorSync drift!)
    for row in 0..3 {
        let sum = cols_s15[0][row] + cols_s15[1][row] + cols_s15[2][row];
        cols_s15[1][row] += wtpt_s15[row] - sum;
    }
    let xyz_from_s15 = |v: [i32; 3]| -> Vec<u8> {
        let mut b = Vec::with_capacity(20);
        b.extend_from_slice(b"XYZ ");
        b.extend_from_slice(&0u32.to_be_bytes());
        for x in v {
            b.extend_from_slice(&x.to_be_bytes());
        }
        b
    };
    let lin_curv = push_tag_linear_curv();
    let tags: [([u8; 4], Vec<u8>); 10] = [
        (*b"A2B0", a2b0),
        (*b"bTRC", lin_curv.clone()),
        (*b"bXYZ", xyz_from_s15(cols_s15[2])),
        (*b"cprt", push_tag_text_v2("Rawstock Clean-Room Spectral Film Engine (Apache-2.0 OR MIT)")),
        (*b"desc", push_tag_desc_v2(description)),
        (*b"gTRC", lin_curv.clone()),
        (*b"gXYZ", xyz_from_s15(cols_s15[1])),
        (*b"rTRC", lin_curv),
        (*b"rXYZ", xyz_from_s15(cols_s15[0])),
        (*b"wtpt", push_tag_wtpt_d50()),
    ];

    let tag_table_bytes = 4 + tags.len() * 12;
    let mut data_offset = 128 + tag_table_bytes;
    data_offset = (data_offset + 3) & !3;

    let mut offsets = Vec::with_capacity(tags.len());
    let mut body = Vec::new();
    for (_sig, payload) in &tags {
        while (data_offset + body.len()) % 4 != 0 {
            body.push(0);
        }
        offsets.push((data_offset + body.len()) as u32);
        body.extend_from_slice(payload);
    }
    while (data_offset + body.len()) % 4 != 0 {
        body.push(0);
    }
    let total_size = (data_offset + body.len()) as u32;

    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&total_size.to_be_bytes());
    icc[4..8].copy_from_slice(b"RWST"); // preferred CMM
    icc[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes()); // ICC v2.4.0
    icc[12..16].copy_from_slice(b"scnr"); // Input Device Profile
    icc[16..20].copy_from_slice(b"RGB "); // Data colour space
    icc[20..24].copy_from_slice(b"XYZ "); // PCS = XYZ (no +-128 Lab clipping!)
    // Date/time: 2026-12-30 00:00:00 UTC
    icc[24..26].copy_from_slice(&2026u16.to_be_bytes());
    icc[26..28].copy_from_slice(&12u16.to_be_bytes());
    icc[28..30].copy_from_slice(&30u16.to_be_bytes());
    icc[36..40].copy_from_slice(b"acsp"); // Profile file signature
    icc[40..44].copy_from_slice(b"APPL"); // Primary platform
    // Rendering intent = 1 (Relative Colorimetric)
    icc[64..68].copy_from_slice(&1u32.to_be_bytes());
    // PCS illuminant = D50
    icc[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    icc[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    icc[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    icc[80..84].copy_from_slice(b"RWST");

    // Append tag table + body
    icc.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    for (idx, (sig, payload)) in tags.iter().enumerate() {
        icc.extend_from_slice(sig);
        icc.extend_from_slice(&offsets[idx].to_be_bytes());
        icc.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    }
    while icc.len() < data_offset {
        icc.push(0);
    }
    icc.extend_from_slice(&body);
    // Strict ICC v2.4.0 compliance: bytes 84..128 remain zeroed (Profile ID was introduced in v4).
    icc
}

/// Independent clean-room evaluator for our generated ICC v2 `mft2` `PCS = XYZ` profile.
/// Evaluates `wb_cam_rgb_norm ∈ [0, 1]^3 -> XYZ_D50 -> Display P3 OETF` via exact 1D shaper
/// interpolation + Sakamoto tetrahedral CLUT interpolation.
pub fn eval_c1_icc_mft2_to_p3_oetf(icc: &[u8], wb_cam_norm: [f64; 3]) -> Result<[f64; 3], String> {
    if icc.len() < 132 || &icc[36..40] != b"acsp" {
        return Err("invalid ICC header".into());
    }
    if &icc[12..16] != b"scnr" || &icc[20..24] != b"XYZ " {
        return Err("expected scnr RGB->XYZ ICC profile".into());
    }
    let tag_count = u32::from_be_bytes(icc[128..132].try_into().unwrap()) as usize;
    let mut a2b0_slice: Option<&[u8]> = None;
    for i in 0..tag_count {
        let base = 132 + i * 12;
        if &icc[base..base + 4] == b"A2B0" {
            let off = u32::from_be_bytes(icc[base + 4..base + 8].try_into().unwrap()) as usize;
            let sz = u32::from_be_bytes(icc[base + 8..base + 12].try_into().unwrap()) as usize;
            a2b0_slice = Some(&icc[off..off + sz]);
            break;
        }
    }
    let t = a2b0_slice.ok_or_else(|| "missing A2B0 tag".to_string())?;
    if &t[0..4] != b"mft2" {
        return Err("A2B0 is not mft2".into());
    }
    let in_ch = t[8] as usize;
    let out_ch = t[9] as usize;
    let grid = t[10] as usize;
    if in_ch != 3 || out_ch != 3 {
        return Err("expected 3x3 mft2".into());
    }
    let in_ent = u16::from_be_bytes([t[48], t[49]]) as usize;
    let _out_ent = u16::from_be_bytes([t[50], t[51]]) as usize;

    let in_tbl_off = 52usize;
    let clut_off = in_tbl_off + 3 * in_ent * 2;

    // 1. 1D input shaper interpolation
    let mut u = [0.0f64; 3];
    for ch in 0..3 {
        let x = wb_cam_norm[ch].clamp(0.0, 1.0) * (in_ent - 1) as f64;
        let i0 = (x.floor() as usize).min(in_ent - 1);
        let i1 = (i0 + 1).min(in_ent - 1);
        let frac = x - i0 as f64;
        let base = in_tbl_off + ch * in_ent * 2;
        let v0 = u16::from_be_bytes([t[base + i0 * 2], t[base + i0 * 2 + 1]]) as f64 / 65535.0;
        let v1 = u16::from_be_bytes([t[base + i1 * 2], t[base + i1 * 2 + 1]]) as f64 / 65535.0;
        u[ch] = v0 + (v1 - v0) * frac;
    }

    // 2. 3D CLUT tetrahedral interpolation -> XYZ_D50
    let max_i = (grid - 1) as f64;
    let fr = u[0] * max_i;
    let fg = u[1] * max_i;
    let fb = u[2] * max_i;
    let r0 = (fr.floor() as usize).min(grid - 1);
    let g0 = (fg.floor() as usize).min(grid - 1);
    let b0 = (fb.floor() as usize).min(grid - 1);
    let r1 = (r0 + 1).min(grid - 1);
    let g1 = (g0 + 1).min(grid - 1);
    let b1 = (b0 + 1).min(grid - 1);
    let dr = fr - r0 as f64;
    let dg = fg - g0 as f64;
    let db = fb - b0 as f64;

    let sample = |r: usize, g: usize, b: usize| -> [f64; 3] {
        let off = clut_off + ((r * grid + g) * grid + b) * 6;
        [
            u1f15_to_f64(u16::from_be_bytes([t[off], t[off + 1]])),
            u1f15_to_f64(u16::from_be_bytes([t[off + 2], t[off + 3]])),
            u1f15_to_f64(u16::from_be_bytes([t[off + 4], t[off + 5]])),
        ]
    };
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
    let mut xyz50 = [0.0f64; 3];
    for c in 0..3 {
        xyz50[c] = c000[c] * wa + ca[c] * wb + cb[c] * wc + c111[c] * wd;
    }
    let p3_lin = mat3_vec_f64(XYZ_D50_ICC_TO_DISPLAY_P3, xyz50);
    Ok([
        srgb_oetf_pos_f64(p3_lin[0].clamp(0.0, 1.0)),
        srgb_oetf_pos_f64(p3_lin[1].clamp(0.0, 1.0)),
        srgb_oetf_pos_f64(p3_lin[2].clamp(0.0, 1.0)),
    ])
}

/// Optional Capture One `Silver Rich` (`FilmGrainType = 2`) grain parameters.
#[derive(Debug, Clone, Copy)]
pub struct C1GrainPreset {
    pub amount: f32,
    pub granularity: f32,
}

/// Generates a Capture One `.costyle` XML file binding the custom `.icm` profile,
/// `Linear Response` curve, matching exposure offset (`0` or `-2` for High-Latitude), and optional grain.
pub fn build_c1_costyle(
    style_name: &str,
    icc_filename: &str,
    camera: &CameraSpec,
    headroom: HeadroomMode,
    grain: Option<C1GrainPreset>,
) -> String {
    let raw_uuid = md5_hex_upper(format!("C1Style|{}|{}", style_name, icc_filename).as_bytes());
    let uuid = format!(
        "{}-{}-{}-{}-{}",
        &raw_uuid[0..8],
        &raw_uuid[8..12],
        &raw_uuid[12..16],
        &raw_uuid[16..20],
        &raw_uuid[20..32]
    );
    let exposure_str = headroom.costyle_exposure_str();

    let mut entries = vec![
        format!("\t<E K=\"Exposure\" V=\"{exposure_str}\" />"),
        format!("\t<E K=\"FilmCurve\" V=\"{}\" />", camera.c1_linear_curve),
        format!("\t<E K=\"ICCProfile\" V=\"{icc_filename}\" />"),
        format!("\t<E K=\"Name\" V=\"{style_name}\" />"),
        "\t<E K=\"StyleSource\" V=\"Styles\" />".to_string(),
        format!("\t<E K=\"UUID\" V=\"{uuid}\" />"),
    ];
    if let Some(g) = grain {
        entries.push(format!("\t<E K=\"FilmGrainAmount\" V=\"{:.1}\" />", g.amount));
        entries.push("\t<E K=\"FilmGrainDensity\" V=\"0\" />".to_string());
        entries.push(format!(
            "\t<E K=\"FilmGrainGranularity\" V=\"{:.1}\" />",
            g.granularity
        ));
        entries.push("\t<E K=\"FilmGrainType\" V=\"2\" />".to_string()); // 2 = Silver Rich
    }
    entries.sort();

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<SL Engine=\"1300\">\n{}\n</SL>\n",
        entries.join("\n")
    )
}
