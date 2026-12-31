#![forbid(unsafe_code)]
//! Clean-room Adobe DNG Camera Profile (`.dcp`) generator (`II` + `0x4352` TIFF container).
//!
//! Architectural guarantees verified directly against official Adobe DNG SDK C++ source
//! (`dng_camera_profile.cpp`, `dng_color_spec.cpp`, `dng_shared.cpp`, `dng_render.cpp`):
//! - Emits required **`ColorMatrix1` (50721) + `CalibrationIlluminant1` (50778 = D65) +
//!   `ForwardMatrix1` (50964)** so `dng_camera_profile::IsValid(3)` returns `true` cleanly and
//!   `dng_camera_profile::NormalizeForwardMatrix` is an exact identity (`FM1 * [1,1,1] == D50Icc`).
//! - **`ProfileToneCurve` (50940) = `[(0.0, 0.0), (1.0, 1.0)]`** (strictly linear identity ->
//!   `DoBaselineRGBTone` has ZERO hidden S-curve and ZERO hue-preserving RGBTone bend).
//! - **`DefaultBlackRender` (51110) = `1` (`None`)** disables Adobe auto-black subtraction so the
//!   physical film toe is never pre-crushed.
//! - **`BaselineExposureOffset` (51109, `SRATIONAL`)** shifts scene-referred linear RAW exposure
//!   in Lightroom Classic / Camera Raw Process Version 11 (`0.0 EV` for `Standard0Ev`, `-2.0 EV`
//!   for `HighLat4Ev` preserving `+4.47 EV` highlight headroom above 18% middle gray).

use crate::camera::CameraSpec;

const TIFF_ASCII: u16 = 2;
const TIFF_SHORT: u16 = 3;
const TIFF_LONG: u16 = 4;
const TIFF_SRATIONAL: u16 = 10;
const TIFF_FLOAT: u16 = 11;

const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
const TAG_COLOR_MATRIX_1: u16 = 50721;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
const TAG_PROFILE_NAME: u16 = 50936;
const TAG_PROFILE_TONE_CURVE: u16 = 50940;
const TAG_PROFILE_EMBED_POLICY: u16 = 50941;
const TAG_PROFILE_COPYRIGHT: u16 = 50942;
const TAG_FORWARD_MATRIX_1: u16 = 50964;
const TAG_PROFILE_LOOK_TABLE_ENCODING: u16 = 51108;
const TAG_BASELINE_EXPOSURE_OFFSET: u16 = 51109;
const TAG_DEFAULT_BLACK_RENDER: u16 = 51110;

/// Scene-linear ceiling encoded into `[0.0, 1.0]` linear ProPhoto / Camera RGB by the paired
/// Linear `.dcp` (`BaselineExposureOffset`) or Capture One `.costyle` (`Exposure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadroomMode {
    /// Standard `0 EV` linear (`scene_max = 1.0`, `+2.47 EV` above 18% middle gray, max shadow LUT density).
    Standard0Ev,
    /// High-Latitude (`-2.0 EV` offset -> `scene_max = 4.0`, `+4.47 EV` above 18% middle gray; recommended GFX100 II).
    HighLat4Ev,
    /// Full Spectral Shoulder (`-3.4 EV` offset -> `scene_max = 2^3.4 ≈ 10.556`, `+5.87 EV` above 18% middle gray).
    UltraLat6Ev,
}

impl HeadroomMode {
    /// Exact `BaselineExposureOffset` in hundredths of an EV (`SRATIONAL` numerator with denom 100).
    pub const fn baseline_offset_centiev(self) -> i32 {
        match self {
            Self::Standard0Ev => 0,
            Self::HighLat4Ev => -200,
            Self::UltraLat6Ev => -340,
        }
    }

    pub const fn costyle_exposure_str(self) -> &'static str {
        match self {
            Self::Standard0Ev => "0",
            Self::HighLat4Ev => "-2",
            Self::UltraLat6Ev => "-3.4",
        }
    }

    /// Exact scene-linear ceiling corresponding to `2^(-baseline_offset_ev)`.
    pub fn scene_max(self) -> f64 {
        match self {
            Self::Standard0Ev => 1.0,
            Self::HighLat4Ev => 4.0,
            Self::UltraLat6Ev => 2.0f64.powf(3.4),
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Standard0Ev => "std_0ev",
            Self::HighLat4Ev => "highlat_4ev",
            Self::UltraLat6Ev => "ultralat_6ev",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard0Ev => "0EV",
            Self::HighLat4Ev => "HighLat +4.5EV",
            Self::UltraLat6Ev => "FullShoulder +5.9EV",
        }
    }

    pub fn dcp_profile_name(self, cam: &CameraSpec) -> String {
        format!("Rawstock Linear {} ({})", self.label(), cam.display_name)
    }

    pub fn dcp_file_name(self, cam: &CameraSpec) -> String {
        format!("Rawstock_Linear_{}_{}.dcp", cam.slug, self.slug())
    }
}

struct IfdEntry {
    tag: u16,
    typ: u16,
    count: u32,
    payload: Vec<u8>,
}

fn push_srational_mat3(m: &[[f64; 3]; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 * 8);
    let denom: i32 = 1_000_000;
    for row in m {
        for &v in row {
            let num = (v * denom as f64).round() as i32;
            out.extend_from_slice(&num.to_le_bytes());
            out.extend_from_slice(&denom.to_le_bytes());
        }
    }
    out
}

fn push_srational(num: i32, den: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&num.to_le_bytes());
    out.extend_from_slice(&den.to_le_bytes());
    out
}

fn push_ascii(s: &str) -> Vec<u8> {
    let mut out = s.as_bytes().to_vec();
    out.push(0);
    out
}

/// Builds a strictly linear clean-room Adobe `.dcp` camera profile for `cam` & `headroom`.
pub fn build_linear_dcp(cam: &CameraSpec, headroom: HeadroomMode) -> Vec<u8> {
    let cm1 = cam.color_matrix_d65();
    // Unscaled ForwardMatrix1 so `FM1 * [1,1,1] == D50Icc` (exact identity under DNG SDK NormalizeForwardMatrix).
    let fm1 = cam.forward_matrix_d65();

    let profile_name = headroom.dcp_profile_name(cam);
    let model_bytes = push_ascii(cam.unique_camera_model.as_ref());
    let name_bytes = push_ascii(&profile_name);
    let cprt_bytes = push_ascii("Rawstock Clean-Room Linear Base (Apache-2.0 OR MIT)");

    // Strict linear identity ProfileToneCurve: [(0.0, 0.0), (1.0, 1.0)] (4 x f32 LE).
    let mut tone_bytes = Vec::with_capacity(16);
    for v in [0.0f32, 0.0f32, 1.0f32, 1.0f32] {
        tone_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut entries = vec![
        IfdEntry {
            tag: TAG_UNIQUE_CAMERA_MODEL,
            typ: TIFF_ASCII,
            count: model_bytes.len() as u32,
            payload: model_bytes,
        },
        IfdEntry {
            tag: TAG_COLOR_MATRIX_1,
            typ: TIFF_SRATIONAL,
            count: 9,
            payload: push_srational_mat3(&cm1),
        },
        IfdEntry {
            tag: TAG_CALIBRATION_ILLUMINANT_1,
            typ: TIFF_SHORT,
            count: 1,
            payload: 21u16.to_le_bytes().to_vec(), // D65
        },
        IfdEntry {
            tag: TAG_PROFILE_NAME,
            typ: TIFF_ASCII,
            count: name_bytes.len() as u32,
            payload: name_bytes,
        },
        IfdEntry {
            tag: TAG_PROFILE_TONE_CURVE,
            typ: TIFF_FLOAT,
            count: 4,
            payload: tone_bytes,
        },
        IfdEntry {
            tag: TAG_PROFILE_EMBED_POLICY,
            typ: TIFF_LONG,
            count: 1,
            payload: 0u32.to_le_bytes().to_vec(), // pepAllowCopying
        },
        IfdEntry {
            tag: TAG_PROFILE_COPYRIGHT,
            typ: TIFF_ASCII,
            count: cprt_bytes.len() as u32,
            payload: cprt_bytes,
        },
        IfdEntry {
            tag: TAG_FORWARD_MATRIX_1,
            typ: TIFF_SRATIONAL,
            count: 9,
            payload: push_srational_mat3(&fm1),
        },
        IfdEntry {
            tag: TAG_PROFILE_LOOK_TABLE_ENCODING,
            typ: TIFF_LONG,
            count: 1,
            payload: 0u32.to_le_bytes().to_vec(), // encoding_Linear
        },
        IfdEntry {
            tag: TAG_BASELINE_EXPOSURE_OFFSET,
            typ: TIFF_SRATIONAL,
            count: 1,
            payload: push_srational(headroom.baseline_offset_centiev(), 100),
        },
        IfdEntry {
            tag: TAG_DEFAULT_BLACK_RENDER,
            typ: TIFF_LONG,
            count: 1,
            payload: 1u32.to_le_bytes().to_vec(), // defaultBlackRender_None
        },
    ];
    entries.sort_by_key(|e| e.tag);

    let ifd_offset: u32 = 8;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let data_offset = (ifd_offset as usize + ifd_size + 3) & !3;

    let mut out = Vec::with_capacity(data_offset + 512);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&0x4352u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    let mut ext_data = Vec::new();
    for e in &entries {
        out.extend_from_slice(&e.tag.to_le_bytes());
        out.extend_from_slice(&e.typ.to_le_bytes());
        out.extend_from_slice(&e.count.to_le_bytes());
        if e.payload.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..e.payload.len()].copy_from_slice(&e.payload);
            out.extend_from_slice(&inline);
        } else {
            while (data_offset + ext_data.len()) % 4 != 0 {
                ext_data.push(0);
            }
            let off = (data_offset + ext_data.len()) as u32;
            out.extend_from_slice(&off.to_le_bytes());
            ext_data.extend_from_slice(&e.payload);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < data_offset {
        out.push(0);
    }
    out.extend_from_slice(&ext_data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::CameraId;

    #[test]
    fn dcp_has_valid_header_required_cm1_fm1_offset_and_linear_tone_curve() {
        let cam = CameraId::Gfx100II.spec();
        let bytes = build_linear_dcp(&cam, HeadroomMode::HighLat4Ev);
        assert_eq!(&bytes[0..2], b"II");
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0x4352);
        let ifd_off = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        assert_eq!(ifd_off, 8);
        let n = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!(n, 11);
        let mut prev_tag = 0u16;
        let mut saw_cm1 = false;
        let mut saw_fm1 = false;
        let mut saw_beo = false;
        let mut saw_dbr = false;
        for i in 0..n {
            let off = 10 + i * 12;
            let tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            assert!(tag > prev_tag, "DCP IFD tags must be strictly ascending");
            prev_tag = tag;
            match tag {
                TAG_COLOR_MATRIX_1 => saw_cm1 = true,
                TAG_FORWARD_MATRIX_1 => saw_fm1 = true,
                TAG_BASELINE_EXPOSURE_OFFSET => {
                    saw_beo = true;
                    let ptr = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
                    let num = i32::from_le_bytes(bytes[ptr..ptr + 4].try_into().unwrap());
                    let den = i32::from_le_bytes(bytes[ptr + 4..ptr + 8].try_into().unwrap());
                    assert_eq!((num, den), (-200, 100));
                }
                TAG_DEFAULT_BLACK_RENDER => {
                    saw_dbr = true;
                    let val = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
                    assert_eq!(val, 1);
                }
                TAG_PROFILE_TONE_CURVE => {
                    let ptr = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
                    let pts: Vec<f32> = (0..4)
                        .map(|k| {
                            let p = ptr + k * 4;
                            f32::from_le_bytes(bytes[p..p + 4].try_into().unwrap())
                        })
                        .collect();
                    assert_eq!(pts, vec![0.0, 0.0, 1.0, 1.0]);
                }
                _ => {}
            }
        }
        assert!(saw_cm1 && saw_fm1 && saw_beo && saw_dbr);
    }
}
