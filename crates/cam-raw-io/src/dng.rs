use crate::jpeg::{resolve_exif_focal_35mm, resolve_exif_lens_model, sanitize_exif_subsec};
use crate::ljpeg::encode_bayer_strip_ljpeg;
use cam_core::{
    CamError, CamResult, DrtMode, FrameRadiometry, LutReceipt,
    PerfTimings,
};
use half::f16;
use rayon::prelude::*;

const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SRATIONAL: u16 = 10;
const TYPE_DOUBLE: u16 = 12;

fn to_rational(v: f64, denom: u32) -> (u32, u32) {
    let n = (v.max(0.0) * denom as f64).round().clamp(0.0, u32::MAX as f64) as u32;
    (n, denom)
}

fn to_srational(v: f64, denom: i32) -> (i32, i32) {
    let n = (v * denom as f64).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    (n, denom)
}

fn encode_matrix_srational(m: &[[f64; 3]; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(9 * 8);
    for row in m {
        for &v in row {
            let (n, d) = to_srational(v, 10_000);
            b.extend_from_slice(&n.to_le_bytes());
            b.extend_from_slice(&d.to_le_bytes());
        }
    }
    b
}

/// Encodes DNG 1.4+ `OpcodeList1` (Tag 51008) containing Opcode 5 (`FixBadPixelsList`).
/// Strictly BIG-ENDIAN per Adobe DNG specification.
pub fn encode_opcode_list1_bad_pixels(rad: &FrameRadiometry) -> Option<Vec<u8>> {
    if rad.hot_pixels.is_empty() {
        return None;
    }
    let count = rad.hot_pixels.len() as u32;
    let param_len = 4 + 4 + 4 + count * 8;
    let mut out = Vec::with_capacity(4 + 16 + param_len as usize);
    out.extend_from_slice(&1u32.to_be_bytes()); // 1 opcode
    out.extend_from_slice(&5u32.to_be_bytes()); // Opcode 5 = FixBadPixelsList
    out.extend_from_slice(&0x0103_0000u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // flags
    out.extend_from_slice(&param_len.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // BayerPhase = 0 (top-left)
    out.extend_from_slice(&count.to_be_bytes()); // BadPointCount
    out.extend_from_slice(&0u32.to_be_bytes()); // BadRectCount
    for &[x, y] in &rad.hot_pixels {
        out.extend_from_slice(&y.to_be_bytes());
        out.extend_from_slice(&x.to_be_bytes());
    }
    Some(out)
}

/// Encodes DNG 1.4+ `OpcodeList2` (Tag 51009) containing 4 Opcode 9 (`GainMap`) entries.
/// Strictly BIG-ENDIAN per Adobe DNG specification.
pub fn encode_opcode_list2_gainmap(rad: &FrameRadiometry) -> Option<Vec<u8>> {
    if !rad.has_valid_lsc() {
        return None;
    }
    let rows = rad.lsc_grid_dims[0] as usize;
    let cols = rad.lsc_grid_dims[1] as usize;
    if rows <= 1 && cols <= 1 && rad.lsc_gains_4phase.iter().all(|&g| (g - 1.0).abs() < 1e-4) {
        return None;
    }
    let plane_len = rows * cols;
    let spacing_v = if rows > 1 { 1.0 / (rows - 1) as f64 } else { 1.0 };
    let spacing_h = if cols > 1 { 1.0 / (cols - 1) as f64 } else { 1.0 };

    let mut out = Vec::with_capacity(4 + 4 * (16 + 76 + plane_len * 4));
    out.extend_from_slice(&4u32.to_be_bytes());
    for p in 0..4u32 {
        let top = p / 2;
        let left = p % 2;
        let param_len = 76u32 + (plane_len as u32) * 4;
        out.extend_from_slice(&9u32.to_be_bytes()); // Opcode 9 = GainMap
        out.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&param_len.to_be_bytes());
        out.extend_from_slice(&top.to_be_bytes());
        out.extend_from_slice(&left.to_be_bytes());
        out.extend_from_slice(&rad.height.to_be_bytes());
        out.extend_from_slice(&rad.width.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes()); // plane
        out.extend_from_slice(&1u32.to_be_bytes()); // planes
        out.extend_from_slice(&2u32.to_be_bytes()); // row_pitch
        out.extend_from_slice(&2u32.to_be_bytes()); // col_pitch
        out.extend_from_slice(&(rows as u32).to_be_bytes());
        out.extend_from_slice(&(cols as u32).to_be_bytes());
        out.extend_from_slice(&spacing_v.to_be_bytes());
        out.extend_from_slice(&spacing_h.to_be_bytes());
        out.extend_from_slice(&0.0f64.to_be_bytes());
        out.extend_from_slice(&0.0f64.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        let base = p as usize * plane_len;
        for &g in &rad.lsc_gains_4phase[base..base + plane_len] {
            out.extend_from_slice(&g.clamp(1e-3, 64.0).to_be_bytes());
        }
    }
    Some(out)
}

fn active_area_dims(rad: &FrameRadiometry) -> (u32, u32, u32, u32) {
    let top = rad.active_crop[0].min(rad.height.saturating_sub(1));
    let left = rad.active_crop[1].min(rad.width.saturating_sub(1));
    let bottom = rad.active_crop[2].clamp(top + 1, rad.height.max(1));
    let right = rad.active_crop[3].clamp(left + 1, rad.width.max(1));
    (top, left, right - left, bottom - top)
}

fn push_warp_rectilinear_opcode(
    out: &mut Vec<u8>,
    planes: &[[f64; 6]],
    cx_norm: f64,
    cy_norm: f64,
    optional: bool,
) {
    let n_planes = planes.len() as u32;
    let param_len = 4u32 + n_planes * 48 + 16;
    out.extend_from_slice(&1u32.to_be_bytes()); // Opcode 1 = WarpRectilinear
    out.extend_from_slice(&0x0103_0000u32.to_be_bytes()); // DNG 1.3+
    out.extend_from_slice(&u32::from(optional).to_be_bytes()); // flags: 1 = optional
    out.extend_from_slice(&param_len.to_be_bytes());
    out.extend_from_slice(&n_planes.to_be_bytes());
    for p in planes {
        for &c in p {
            out.extend_from_slice(&c.to_be_bytes());
        }
    }
    out.extend_from_slice(&cx_norm.to_be_bytes());
    out.extend_from_slice(&cy_norm.to_be_bytes());
}

/// Encodes DNG 1.4+ `OpcodeList3` (Tag `51022`) containing big-endian `WarpRectilinear` (Opcode 1)
/// entries for radial TCA (`tca_red_poly` / `tca_blue_poly`) and/or Android Camera2 Brown-Conrady
/// `LENS_DISTORTION` + `LENS_INTRINSIC_CALIBRATION`.
/// When both TCA and LDC are active, emits two sequential opcodes (3-plane TCA followed by shared
/// LDC) so coordinate transforms compose cleanly without corrupting polynomial degrees.
pub fn encode_opcode_list3_warp(rad: &FrameRadiometry) -> Option<Vec<u8>> {
    let is_id = |p: [f64; 3]| (p[0] - 1.0).abs() < 1e-6 && p[1].abs() < 1e-6 && p[2].abs() < 1e-6;
    let has_tca = !is_id(rad.tca_red_poly) || !is_id(rad.tca_blue_poly);

    let (_top, _left, act_w, act_h) = active_area_dims(rad);
    let w_f = act_w as f64;
    let h_f = act_h as f64;

    // Validate Android Camera2 isotropic Brown-Conrady LDC parameters before emitting Opcode 1.
    // Per CameraCharacteristics#LENS_INTRINSIC_CALIBRATION, (cx, cy) is ALREADY relative to the
    // top-left of PRE_CORRECTION_ACTIVE_ARRAY_SIZE (`ActiveArea`), so never subtract (left, top).
    let ldc_params: Option<([f64; 6], f64, f64)> =
        if let (Some(k), Some(intr)) = (rad.lens_distortion, rad.lens_intrinsic) {
            let any_k = k.iter().any(|&v| v.is_finite() && v.abs() > 1e-6);
            let all_fin = k.iter().all(|v| v.is_finite()) && intr.iter().all(|v| v.is_finite());
            let k_bounds_ok = k[0].abs() <= 0.85
                && k[1].abs() <= 1.25
                && k[2].abs() <= 1.25
                && k[3].abs() <= 0.15
                && k[4].abs() <= 0.15;
            let fx = intr[0] as f64;
            let fy = intr[1] as f64;
            let cx = intr[2] as f64;
            let cy = intr[3] as f64;
            let skew = intr[4] as f64;
            let f_avg = 0.5 * (fx + fy);
            if any_k
                && all_fin
                && k_bounds_ok
                && fx > 50.0
                && fy > 50.0
                && (fx - fy).abs() <= 0.03 * f_avg
                && skew.abs() <= 0.02 * f_avg
                && cx > 0.0
                && cx < w_f
                && cy > 0.0
                && cy < h_f
            {
                // Per Adobe DNG 1.4 spec: m = max distance from optical center to active-image corners
                let m = cx.max(w_f - cx).hypot(cy.max(h_f - cy));
                let a = m / f_avg;
                let a2 = a * a;
                let kr1 = (k[0] as f64) * a2;
                let kr2 = (k[1] as f64) * a2 * a2;
                let kr3 = (k[2] as f64) * a2 * a2 * a2;
                // Tangential terms scale with FIRST power of `a = m / f`!
                let kt0 = (k[3] as f64) * a;
                let kt1 = (k[4] as f64) * a;
                Some(([1.0, kr1, kr2, kr3, kt0, kt1], cx / w_f, cy / h_f))
            } else {
                None
            }
        } else {
            None
        };

    let op_count = u32::from(has_tca) + u32::from(ldc_params.is_some());
    if op_count == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(4 + (op_count as usize) * 184);
    out.extend_from_slice(&op_count.to_be_bytes());

    if has_tca {
        // At center (0.5, 0.5), m_center = 0.5 * hypot(W, H) == D so q = (m_center / D)^2 == 1.0
        let planes = [
            [rad.tca_red_poly[0], rad.tca_red_poly[1], rad.tca_red_poly[2], 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [rad.tca_blue_poly[0], rad.tca_blue_poly[1], rad.tca_blue_poly[2], 0.0, 0.0, 0.0],
        ];
        push_warp_rectilinear_opcode(&mut out, &planes, 0.5, 0.5, true);
    }
    if let Some((coeff, cx_n, cy_n)) = ldc_params {
        let planes = [coeff, coeff, coeff];
        push_warp_rectilinear_opcode(&mut out, &planes, cx_n, cy_n, true);
    }
    Some(out)
}

/// Backwards-compatible alias for `encode_opcode_list3_warp`.
pub fn encode_opcode_list3_tca(rad: &FrameRadiometry) -> Option<Vec<u8>> {
    encode_opcode_list3_warp(rad)
}

fn build_xmp(
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    is_hdr_linear: bool,
) -> Vec<u8> {
    let lut_xml = if let Some(l) = lut {
        let name = l.name.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;");
        format!(
            "rawstock:LutName=\"{name}\" rawstock:LutSha256=\"{}\" rawstock:LutStrength=\"{:.3}\" ",
            l.sha256, l.strength
        )
    } else {
        String::new()
    };
    let timing_xml = if let Some(t) = timings {
        format!(
            "rawstock:Backend=\"{}\" rawstock:TotalUs=\"{}\" rawstock:Pass1GpuUs=\"{}\" rawstock:Pass2GpuUs=\"{}\" rawstock:UsedF16=\"{}\" rawstock:FramesMerged=\"{}\" rawstock:HdrHeadroomStops=\"{:.2}\"",
            t.backend, t.total_us, t.pass1_gpu_us, t.pass2_gpu_us, t.used_f16, t.frames_merged, t.hdr_headroom_stops
        )
    } else {
        String::new()
    };
    format!(
        "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\
<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
<rdf:Description rdf:about=\"\" xmlns:rawstock=\"https://rawstock.local/ns/1.0/\" \
xmlns:exif=\"http://ns.adobe.com/exif/1.0/\" \
exif:ISOSpeedRatings=\"{}\" rawstock:LensId=\"{}\" rawstock:Drt=\"{:?}\" \
rawstock:HdrLinearMerged=\"{is_hdr_linear}\" rawstock:DcgActive=\"{}\" rawstock:HwHdrMode=\"{}\" \
rawstock:NonDestructive=\"true\" {lut_xml}{timing_xml}/>\
</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>",
        rad.iso, rad.lens_id, drt, rad.hdr_dcg_active, rad.hw_hdr_mode
    )
    .into_bytes()
}

struct IfdEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    data: Vec<u8>,
}

fn push_u16(entries: &mut Vec<IfdEntry>, tag: u16, vals: &[u16]) {
    let mut data = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    entries.push(IfdEntry { tag, field_type: TYPE_SHORT, count: vals.len() as u32, data });
}

fn push_u32(entries: &mut Vec<IfdEntry>, tag: u16, vals: &[u32]) {
    let mut data = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    entries.push(IfdEntry { tag, field_type: TYPE_LONG, count: vals.len() as u32, data });
}

fn push_ascii(entries: &mut Vec<IfdEntry>, tag: u16, s: &str) {
    let mut data = s.as_bytes().to_vec();
    data.push(0);
    entries.push(IfdEntry { tag, field_type: TYPE_ASCII, count: data.len() as u32, data });
}

fn serialize_sub_ifd(mut entries: Vec<IfdEntry>, base_offset: u32) -> Vec<u8> {
    entries.sort_by_key(|e| e.tag);
    let ifd_size = 2 + (entries.len() as u32) * 12 + 4;
    let mut extra_cursor = base_offset + ifd_size;
    let mut extra = Vec::new();
    let mut offsets = Vec::with_capacity(entries.len());
    for e in &entries {
        if e.data.len() <= 4 {
            offsets.push(None);
        } else {
            if extra.len() % 2 != 0 {
                extra.push(0);
                extra_cursor += 1;
            }
            offsets.push(Some(extra_cursor));
            extra.extend_from_slice(&e.data);
            extra_cursor += e.data.len() as u32;
        }
    }
    let mut out = Vec::with_capacity((ifd_size as usize) + extra.len());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (e, off) in entries.iter().zip(offsets.iter()) {
        out.extend_from_slice(&e.tag.to_le_bytes());
        out.extend_from_slice(&e.field_type.to_le_bytes());
        out.extend_from_slice(&e.count.to_le_bytes());
        if let Some(val_off) = off {
            out.extend_from_slice(&val_off.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..e.data.len()].copy_from_slice(&e.data);
            out.extend_from_slice(&inline);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&extra);
    out
}

fn build_exif_entries(rad: &FrameRadiometry) -> Vec<IfdEntry> {
    let mut e = Vec::new();
    // 33434 ExposureTime (RATIONAL)
    let exp_s = rad.exposure_ns as f64 / 1_000_000_000.0;
    let (en, ed) = to_rational(exp_s, 1_000_000);
    e.push(IfdEntry {
        tag: 33434,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [en.to_le_bytes(), ed.to_le_bytes()].concat(),
    });
    // 33437 FNumber (RATIONAL)
    let (fn_n, fn_d) = to_rational(rad.f_number as f64, 100);
    e.push(IfdEntry {
        tag: 33437,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [fn_n.to_le_bytes(), fn_d.to_le_bytes()].concat(),
    });
    // 34855 ISOSpeedRatings (SHORT)
    push_u16(&mut e, 34855, &[rad.iso.clamp(1, 65535) as u16]);
    // 36864 ExifVersion "0232"
    e.push(IfdEntry {
        tag: 36864,
        field_type: TYPE_UNDEFINED,
        count: 4,
        data: b"0232".to_vec(),
    });
    // 36867 DateTimeOriginal & 36868 DateTimeDigitized (device local wall-clock time)
    let dt = if rad.capture_datetime_utc.is_empty() {
        "2026:12:22 17:30:00"
    } else {
        rad.capture_datetime_utc.as_str()
    };
    push_ascii(&mut e, 36867, dt);
    push_ascii(&mut e, 36868, dt);
    // 36880/36881/36882 EXIF 2.31 OffsetTime* (e.g. "+08:00")
    if !rad.capture_datetime_offset.is_empty() {
        let off = rad.capture_datetime_offset.as_str();
        push_ascii(&mut e, 36880, off);
        push_ascii(&mut e, 36881, off);
        push_ascii(&mut e, 36882, off);
    }
    // 37386 FocalLength (RATIONAL)
    let (fl_n, fl_d) = to_rational(rad.focal_length_mm as f64, 100);
    e.push(IfdEntry {
        tag: 37386,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [fl_n.to_le_bytes(), fl_d.to_le_bytes()].concat(),
    });
    // 37521/37522 SubSecTimeOriginal / SubSecTimeDigitized (EXIF 2.32 fractional digits only)
    if let Some(ss) = sanitize_exif_subsec(&rad.capture_subsec) {
        push_ascii(&mut e, 37521, ss);
        push_ascii(&mut e, 37522, ss);
    }
    // 41989 FocalLengthIn35mmFilm (SHORT)
    let fl35 = resolve_exif_focal_35mm(rad);
    if fl35 > 0 {
        push_u16(&mut e, 41989, &[fl35]);
    }
    // 42036 LensModel (ASCII)
    let lens_model = resolve_exif_lens_model(rad);
    if !lens_model.is_empty() {
        push_ascii(&mut e, 42036, &lens_model);
    }
    e.sort_by_key(|x| x.tag);
    e
}

/// Writes a canonical 16-bit scene-linear Bayer DNG 1.4 container (defaults to Lossless JPEG
/// `Compression = 7` multi-strip Rayon compression — 0 bit loss, ~40-55% smaller than raw 16-bit).
pub fn write_bayer_dng(
    bayer_u16: &[u16],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
) -> CamResult<Vec<u8>> {
    write_bayer_dng_with_options(bayer_u16, rad, drt, lut_receipt, timings, true, false)
}

/// Full-control DNG 1.4 writer supporting both Lossless JPEG (`Compression = 7`) and uncompressed
/// (`Compression = 1`), EXIF Sub-IFD (`34665`), `NoiseProfile` (`51041`), and `OpcodeList1/2/3`.
/// Streams a complete DNG 1.4 TIFF/CFA image directly to `writer` without concatenating all
/// strips into an extra contiguous `Vec<u8>` (-12..70 MiB peak RSS on 12.6MP/50MP captures!).
/// Returns total bytes written.
#[allow(clippy::too_many_arguments)]
pub fn write_bayer_dng_to_writer<W: std::io::Write>(
    writer: &mut W,
    bayer_u16: &[u16],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    lossless_jpeg: bool,
    is_hdr_linear: bool,
) -> CamResult<u64> {
    let expected = (rad.width as usize)
        .checked_mul(rad.height as usize)
        .ok_or_else(|| CamError::InvalidArgument("DNG pixel count overflow".into()))?;
    if bayer_u16.len() != expected {
        return Err(CamError::InvalidArgument(format!(
            "DNG pixel buffer length {}, expected {expected}",
            bayer_u16.len()
        )));
    }

    let w = rad.width as usize;
    let h = rad.height as usize;
    let use_ljpeg = lossless_jpeg && w >= 2 && w % 2 == 0;
    let rows_per_strip = if use_ljpeg { 64usize.min(h) } else { h };

    let precision_bits: u8 = {
        let max_wl = rad.white_level_cfa.iter().copied().fold(0.0f32, f32::max);
        if max_wl <= 1023.5 {
            10
        } else if max_wl <= 4095.5 {
            12
        } else if max_wl <= 16383.5 {
            14
        } else {
            16
        }
    };

    let strips: Vec<Vec<u8>> = if use_ljpeg {
        let num_strips = h.div_ceil(rows_per_strip);
        (0..num_strips)
            .into_par_iter()
            .map(|si| {
                let y0 = si * rows_per_strip;
                let sh = (h - y0).min(rows_per_strip);
                let slice = &bayer_u16[y0 * w..(y0 + sh) * w];
                encode_bayer_strip_ljpeg(slice, w, sh, precision_bits)
            })
            .collect::<CamResult<Vec<_>>>()?
    } else {
        Vec::new()
    };

    let strip_byte_counts: Vec<u32> = if use_ljpeg {
        strips.iter().map(|s| s.len() as u32).collect()
    } else {
        vec![(expected * 2) as u32]
    };
    let total_pixel_bytes: usize = if use_ljpeg {
        strips.iter().map(Vec::len).sum()
    } else {
        expected * 2
    };
    let num_strips_total = strip_byte_counts.len();

    let mut entries = Vec::<IfdEntry>::new();
    push_u32(&mut entries, 254, &[0]); // NewSubfileType
    push_u32(&mut entries, 256, &[rad.width]);
    push_u32(&mut entries, 257, &[rad.height]);
    push_u16(&mut entries, 258, &[16]); // BitsPerSample
    push_u16(&mut entries, 259, &[if use_ljpeg { 7 } else { 1 }]); // Compression: 7=LJPEG, 1=None
    push_u16(&mut entries, 262, &[32803]); // PhotometricInterpretation: CFA
    push_ascii(&mut entries, 271, "REDMI");
    push_ascii(&mut entries, 272, &rad.camera_model);
    // Tag 273 StripOffsets placeholder (patched once layout computed)
    let placeholder_offsets = vec![0u32; num_strips_total];
    push_u32(&mut entries, 273, &placeholder_offsets);
    push_u16(&mut entries, 274, &[rad.orientation.clamp(1, 8)]);
    push_u16(&mut entries, 277, &[1]); // SamplesPerPixel
    push_u32(&mut entries, 278, &[rows_per_strip as u32]);
    push_u32(&mut entries, 279, &strip_byte_counts);
    push_u16(&mut entries, 284, &[1]); // PlanarConfiguration: Chunky
    push_ascii(&mut entries, 305, concat!("rawstock ", env!("CARGO_PKG_VERSION")));
    let dt_ifd0 = if rad.capture_datetime_utc.is_empty() {
        "2026:12:22 17:30:00"
    } else {
        rad.capture_datetime_utc.as_str()
    };
    push_ascii(&mut entries, 306, dt_ifd0);

    // Tag 700 XMP metadata
    let xmp = build_xmp(rad, drt, lut_receipt, timings, is_hdr_linear);
    entries.push(IfdEntry { tag: 700, field_type: TYPE_BYTE, count: xmp.len() as u32, data: xmp });

    // Tag 33421/33422 CFA Geometry
    push_u16(&mut entries, 33421, &[2, 2]);
    entries.push(IfdEntry {
        tag: 33422,
        field_type: TYPE_BYTE,
        count: 4,
        data: rad.cfa_pattern.dng_bytes().to_vec(),
    });

    // Tag 34665 EXIF Sub-IFD placeholder (patched once layout offset is known)
    entries.push(IfdEntry {
        tag: 34665,
        field_type: TYPE_LONG,
        count: 1,
        data: 0u32.to_le_bytes().to_vec(),
    });

    // DNG Version 1.4.0.0
    entries.push(IfdEntry { tag: 50706, field_type: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] });
    entries.push(IfdEntry { tag: 50707, field_type: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] });
    push_ascii(&mut entries, 50708, &format!("{} {}", rad.camera_model, rad.lens_id));

    // BlackLevel (50713/50714) & WhiteLevel (50717)
    push_u16(&mut entries, 50713, &[2, 2]);
    let mut bl_data = Vec::with_capacity(32);
    for &bl in &rad.black_level_cfa {
        let (n, d) = to_rational(bl as f64, 1000);
        bl_data.extend_from_slice(&n.to_le_bytes());
        bl_data.extend_from_slice(&d.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50714, field_type: TYPE_RATIONAL, count: 4, data: bl_data });
    let max_wl = rad
        .white_level_cfa
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .round()
        .clamp(1.0, 65535.0) as u32;
    push_u32(&mut entries, 50717, &[max_wl]);

    // DefaultCropOrigin (50719) & DefaultCropSize (50720) — relative to ActiveArea (50829)
    let (_, _, act_w, act_h) = active_area_dims(rad);
    push_u32(&mut entries, 50719, &[0, 0]);
    push_u32(&mut entries, 50720, &[act_w, act_h]);

    // ColorMatrix1/2 (50721/50722)
    entries.push(IfdEntry {
        tag: 50721,
        field_type: TYPE_SRATIONAL,
        count: 9,
        data: encode_matrix_srational(&rad.color_matrix_1),
    });
    entries.push(IfdEntry {
        tag: 50722,
        field_type: TYPE_SRATIONAL,
        count: 9,
        data: encode_matrix_srational(&rad.color_matrix_2),
    });

    // CameraCalibration1/2 (50723/50724) when provided by Android SENSOR_CALIBRATION_TRANSFORM1/2
    if let Some(cc1) = &rad.calibration_transform_1 {
        entries.push(IfdEntry {
            tag: 50723,
            field_type: TYPE_SRATIONAL,
            count: 9,
            data: encode_matrix_srational(cc1),
        });
    }
    if let Some(cc2) = &rad.calibration_transform_2 {
        entries.push(IfdEntry {
            tag: 50724,
            field_type: TYPE_SRATIONAL,
            count: 9,
            data: encode_matrix_srational(cc2),
        });
    }

    // AnalogBalance (50727) & AsShotNeutral (50728)
    let mut ab_data = Vec::with_capacity(24);
    for &v in &rad.analog_balance {
        let (n, d) = to_rational(v, 10_000);
        ab_data.extend_from_slice(&n.to_le_bytes());
        ab_data.extend_from_slice(&d.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50727, field_type: TYPE_RATIONAL, count: 3, data: ab_data });

    let mut asn_data = Vec::with_capacity(24);
    for &v in &rad.as_shot_neutral {
        let (n, d) = to_rational(v, 1_000_000);
        asn_data.extend_from_slice(&n.to_le_bytes());
        asn_data.extend_from_slice(&d.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50728, field_type: TYPE_RATIONAL, count: 3, data: asn_data });

    // BaselineExposure (50730) including CONTROL_POST_RAW_SENSITIVITY_BOOST!
    let (be_n, be_d) = to_srational(rad.effective_baseline_ev() as f64, 1000);
    entries.push(IfdEntry {
        tag: 50730,
        field_type: TYPE_SRATIONAL,
        count: 1,
        data: [be_n.to_le_bytes(), be_d.to_le_bytes()].concat(),
    });
    // BaselineNoise (50731) — relative baseline noise rational (1/1 nominal; detailed model in NoiseProfile 51041)
    entries.push(IfdEntry {
        tag: 50731,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [1u32.to_le_bytes(), 1u32.to_le_bytes()].concat(),
    });

    push_u16(&mut entries, 50778, &[rad.illuminant_1]);
    push_u16(&mut entries, 50779, &[rad.illuminant_2]);
    push_u32(&mut entries, 50829, &rad.active_crop);

    // Canonical DNG ForwardMatrix validation shared identically with `cam-color::ccm`:
    // rejects identity/sRGB/P3 placeholders, singular/bad-D50 matrices, and HAL duplicate FM1 == FM2.
    match (&rad.forward_matrix_1, &rad.forward_matrix_2) {
        (Some(fm1), Some(fm2)) => {
            if cam_colorimetry::is_valid_forward_matrix_pair(
                fm1,
                fm2,
                &rad.color_matrix_1,
                &rad.color_matrix_2,
            ) {
                entries.push(IfdEntry {
                    tag: 50964,
                    field_type: TYPE_SRATIONAL,
                    count: 9,
                    data: encode_matrix_srational(fm1),
                });
                entries.push(IfdEntry {
                    tag: 50965,
                    field_type: TYPE_SRATIONAL,
                    count: 9,
                    data: encode_matrix_srational(fm2),
                });
            }
        }
        (Some(fm1), None) => {
            if cam_colorimetry::is_valid_calibrated_forward_matrix(fm1) {
                entries.push(IfdEntry {
                    tag: 50964,
                    field_type: TYPE_SRATIONAL,
                    count: 9,
                    data: encode_matrix_srational(fm1),
                });
            }
        }
        (None, Some(fm2)) => {
            if cam_colorimetry::is_valid_calibrated_forward_matrix(fm2) {
                entries.push(IfdEntry {
                    tag: 50965,
                    field_type: TYPE_SRATIONAL,
                    count: 9,
                    data: encode_matrix_srational(fm2),
                });
            }
        }
        (None, None) => {}
    }

    // OpcodeList1 (51008) — bad pixel fix
    if let Some(op1) = encode_opcode_list1_bad_pixels(rad) {
        entries.push(IfdEntry { tag: 51008, field_type: TYPE_UNDEFINED, count: op1.len() as u32, data: op1 });
    }
    // OpcodeList2 (51009) — big-endian GainMap
    if let Some(op2) = encode_opcode_list2_gainmap(rad) {
        entries.push(IfdEntry { tag: 51009, field_type: TYPE_UNDEFINED, count: op2.len() as u32, data: op2 });
    }
    // OpcodeList3 (51022) — radial TCA & Brown-Conrady LDC WarpRectilinear
    if let Some(op3) = encode_opcode_list3_warp(rad) {
        entries.push(IfdEntry { tag: 51022, field_type: TYPE_UNDEFINED, count: op3.len() as u32, data: op3 });
    }

    // NoiseProfile (51041) — DNG 1.4 spec: 2 * ColorPlanes (6 doubles) in [R, G, B] plane order!
    let np = rad.effective_noise_profile();
    let phases = rad.cfa_pattern.rgb_phases();
    let r_np = np[phases[0]];
    let g_np = [
        0.5 * (np[phases[1]][0] + np[phases[2]][0]),
        0.5 * (np[phases[1]][1] + np[phases[2]][1]),
    ];
    let b_np = np[phases[3]];
    let mut np_bytes = Vec::with_capacity(48);
    for pair in [r_np, g_np, b_np] {
        np_bytes.extend_from_slice(&pair[0].to_le_bytes());
        np_bytes.extend_from_slice(&pair[1].to_le_bytes());
    }
    entries.push(IfdEntry { tag: 51041, field_type: TYPE_DOUBLE, count: 6, data: np_bytes });

    entries.sort_by_key(|e| e.tag);

    let ifd_offset: u32 = 8;
    let ifd_size = 2 + (entries.len() as u32) * 12 + 4;
    let mut extra_cursor = ifd_offset + ifd_size;
    let mut extra_bytes = Vec::<u8>::new();
    let mut resolved_offsets = Vec::with_capacity(entries.len());
    let mut strip_offsets_extra_pos = None;

    for e in &entries {
        if e.data.len() <= 4 {
            resolved_offsets.push(None);
        } else {
            if extra_bytes.len() % 2 != 0 {
                extra_bytes.push(0);
                extra_cursor += 1;
            }
            if e.tag == 273 {
                strip_offsets_extra_pos = Some(extra_bytes.len());
            }
            resolved_offsets.push(Some(extra_cursor));
            extra_bytes.extend_from_slice(&e.data);
            extra_cursor += e.data.len() as u32;
        }
    }

    // Align and serialize EXIF Sub-IFD immediately after primary extra bytes
    let exif_pad = (4 - (extra_cursor % 4)) % 4;
    extra_bytes.resize(extra_bytes.len() + exif_pad as usize, 0);
    extra_cursor += exif_pad;
    let exif_ifd_offset = extra_cursor;
    let exif_ifd_bytes = serialize_sub_ifd(build_exif_entries(rad), exif_ifd_offset);
    extra_bytes.extend_from_slice(&exif_ifd_bytes);
    extra_cursor += exif_ifd_bytes.len() as u32;

    // Align strip payload start to 4 bytes
    let strip_pad = (4 - (extra_cursor % 4)) % 4;
    extra_bytes.resize(extra_bytes.len() + strip_pad as usize, 0);
    let first_strip_offset = extra_cursor + strip_pad;

    let mut actual_strip_offsets = Vec::with_capacity(num_strips_total);
    let mut cursor = first_strip_offset;
    for &cnt in &strip_byte_counts {
        actual_strip_offsets.push(cursor);
        cursor += cnt;
    }

    // Patch StripOffsets array in extra_bytes if multi-strip
    if let Some(pos) = strip_offsets_extra_pos {
        for (i, &off) in actual_strip_offsets.iter().enumerate() {
            extra_bytes[pos + i * 4..pos + i * 4 + 4].copy_from_slice(&off.to_le_bytes());
        }
    }

    let mut header = Vec::with_capacity(first_strip_offset as usize);
    header.extend_from_slice(b"II");
    header.extend_from_slice(&42u16.to_le_bytes());
    header.extend_from_slice(&ifd_offset.to_le_bytes());
    header.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    for (e, off) in entries.iter().zip(resolved_offsets.iter()) {
        header.extend_from_slice(&e.tag.to_le_bytes());
        header.extend_from_slice(&e.field_type.to_le_bytes());
        header.extend_from_slice(&e.count.to_le_bytes());
        if e.tag == 273 && num_strips_total == 1 {
            header.extend_from_slice(&actual_strip_offsets[0].to_le_bytes());
        } else if e.tag == 34665 {
            header.extend_from_slice(&exif_ifd_offset.to_le_bytes());
        } else if let Some(val_off) = off {
            header.extend_from_slice(&val_off.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..e.data.len()].copy_from_slice(&e.data);
            header.extend_from_slice(&inline);
        }
    }
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&extra_bytes);

    let io_err = |e: std::io::Error| CamError::Encode(format!("dng write: {e}"));
    writer.write_all(&header).map_err(io_err)?;
    if use_ljpeg {
        for s in &strips {
            writer.write_all(s).map_err(io_err)?;
        }
    } else {
        // Stream uncompressed 16-bit LE Bayer rows without allocating a full-frame byte copy!
        let mut row_buf = Vec::with_capacity(w * 2);
        for y in 0..h {
            row_buf.clear();
            for &p in &bayer_u16[y * w..(y + 1) * w] {
                row_buf.extend_from_slice(&p.to_le_bytes());
            }
            writer.write_all(&row_buf).map_err(io_err)?;
        }
    }
    Ok((first_strip_offset as usize + total_pixel_bytes) as u64)
}

#[allow(clippy::too_many_arguments)]
pub fn write_bayer_dng_with_options(
    bayer_u16: &[u16],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    lossless_jpeg: bool,
    is_hdr_linear: bool,
) -> CamResult<Vec<u8>> {
    let est = (rad.width as usize).saturating_mul(rad.height as usize);
    let mut out = Vec::with_capacity(est.min(32 * 1024 * 1024));
    write_bayer_dng_to_writer(&mut out, bayer_u16, rad, drt, lut_receipt, timings, lossless_jpeg, is_hdr_linear)?;
    Ok(out)
}

/// Encodes one row of single-sample IEEE 754 FP16 values using Adobe TIFF Technical Note 3
/// **Predictor 3** (MSB-first byte-plane shuffle followed by row-wide mod-256 horizontal diff).
pub fn encode_fp16_predictor3_row(samples: &[f32], out: &mut Vec<u8>) {
    let w = samples.len();
    if w == 0 {
        return;
    }
    let start = out.len();
    out.resize(start + w * 2, 0);
    let row = &mut out[start..start + w * 2];
    // 1. Rearrange into MSB plane [0..w] followed by LSB plane [w..2*w]
    for (i, &v) in samples.iter().enumerate() {
        let safe = if v.is_finite() { v.clamp(0.0, 65504.0) } else { 0.0 };
        let le = f16::from_f32(safe).to_le_bytes();
        row[i] = le[1];     // MSB
        row[w + i] = le[0]; // LSB
    }
    // 2. Modulo-256 horizontal differencing across the entire shuffled row (in reverse to work in-place)
    for i in (1..(w * 2)).rev() {
        row[i] = row[i].wrapping_sub(row[i - 1]);
    }
}

/// Streams a true IEEE 754 FP16 Deflate DNG 1.4 (`SampleFormat = 3`, `BitsPerSample = 16`,
/// `Compression = 8` zlib RFC 1950, `Predictor = 3` FloatingPoint, `WhiteLevel = 1`,
/// `LinearResponseLimit = 1/1`) preserving full floating-point shadow precision for >14-stop
/// HDR bursts (`hdr_max > 4.0`).
#[allow(clippy::too_many_arguments)]
pub fn write_hdr_fp16_deflate_bayer_dng_to_writer<W: std::io::Write>(
    writer: &mut W,
    bayer_f32: &[f32],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    normal_frames_merged: u32,
) -> CamResult<u64> {
    let expected = (rad.width as usize)
        .checked_mul(rad.height as usize)
        .ok_or_else(|| CamError::InvalidArgument("FP16 DNG pixel count overflow".into()))?;
    if bayer_f32.len() != expected {
        return Err(CamError::InvalidArgument(format!(
            "FP16 DNG pixel buffer length {}, expected {expected}",
            bayer_f32.len()
        )));
    }
    let w = rad.width as usize;
    let h = rad.height as usize;
    let hdr_max = bayer_f32
        .par_iter()
        .copied()
        .filter(|v| v.is_finite())
        .reduce(|| 1.0_f32, f32::max)
        .clamp(1.0, 64.0);
    let inv_h = 1.0 / hdr_max;

    let mut hdr_rad = rad.clone();
    hdr_rad.black_level_cfa = [0.0; 4];
    hdr_rad.white_level_cfa = [1.0; 4];
    hdr_rad.ceiling_cfa = [1.0; 4];
    hdr_rad.baseline_exposure_ev += hdr_max.log2();
    let eff_n = (1.0 + 0.45 * normal_frames_merged.saturating_sub(1) as f64).max(1.0);
    let inv_s = 1.0 / (eff_n * hdr_max as f64);
    let inv_o = 1.0 / (eff_n * (hdr_max as f64) * (hdr_max as f64));
    let np = hdr_rad.effective_noise_profile();
    hdr_rad.noise_profile = [
        [np[0][0] * inv_s, np[0][1] * inv_o],
        [np[1][0] * inv_s, np[1][1] * inv_o],
        [np[2][0] * inv_s, np[2][1] * inv_o],
        [np[3][0] * inv_s, np[3][1] * inv_o],
    ];

    let rows_per_strip = 64usize.min(h.max(1));
    let num_strips = h.div_ceil(rows_per_strip);
    let strips: Vec<Vec<u8>> = (0..num_strips)
        .into_par_iter()
        .map(|si| {
            let y0 = si * rows_per_strip;
            let sh = (h - y0).min(rows_per_strip);
            let mut raw_strip = Vec::with_capacity(sh * w * 2);
            let mut norm_row = vec![0.0f32; w];
            for ry in 0..sh {
                let src = &bayer_f32[(y0 + ry) * w..(y0 + ry + 1) * w];
                for (dst, &v) in norm_row.iter_mut().zip(src.iter()) {
                    *dst = if v.is_finite() {
                        (v.clamp(0.0, hdr_max) * inv_h).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
                encode_fp16_predictor3_row(&norm_row, &mut raw_strip);
            }
            miniz_oxide::deflate::compress_to_vec_zlib(&raw_strip, 6)
        })
        .collect();

    let strip_byte_counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();
    let total_pixel_bytes: usize = strips.iter().map(Vec::len).sum();
    let num_strips_total = strip_byte_counts.len();

    let mut entries = Vec::<IfdEntry>::new();
    push_u32(&mut entries, 254, &[0]); // NewSubfileType
    push_u32(&mut entries, 256, &[hdr_rad.width]);
    push_u32(&mut entries, 257, &[hdr_rad.height]);
    push_u16(&mut entries, 258, &[16]); // BitsPerSample = 16 (IEEE FP16)
    push_u16(&mut entries, 259, &[8]);  // Compression = 8 (Adobe Deflate, zlib RFC 1950)
    push_u16(&mut entries, 262, &[32803]); // PhotometricInterpretation = CFA
    push_ascii(&mut entries, 271, "REDMI");
    push_ascii(&mut entries, 272, &hdr_rad.camera_model);
    push_u32(&mut entries, 273, &vec![0u32; num_strips_total]); // StripOffsets placeholder
    push_u16(&mut entries, 274, &[hdr_rad.orientation.clamp(1, 8)]);
    push_u16(&mut entries, 277, &[1]); // SamplesPerPixel
    push_u32(&mut entries, 278, &[rows_per_strip as u32]);
    push_u32(&mut entries, 279, &strip_byte_counts);
    push_u16(&mut entries, 284, &[1]); // PlanarConfiguration
    push_ascii(&mut entries, 305, concat!("rawstock ", env!("CARGO_PKG_VERSION")));
    let dt_ifd0 = if hdr_rad.capture_datetime_utc.is_empty() {
        "2026:12:22 17:30:00"
    } else {
        hdr_rad.capture_datetime_utc.as_str()
    };
    push_ascii(&mut entries, 306, dt_ifd0);
    push_u16(&mut entries, 317, &[3]); // Predictor = 3 (FloatingPoint horizontal differencing)
    push_u16(&mut entries, 339, &[3]); // SampleFormat = 3 (IEEEFP)

    let xmp = build_xmp(&hdr_rad, drt, lut_receipt, timings, true);
    entries.push(IfdEntry { tag: 700, field_type: TYPE_BYTE, count: xmp.len() as u32, data: xmp });
    push_u16(&mut entries, 33421, &[2, 2]);
    entries.push(IfdEntry {
        tag: 33422,
        field_type: TYPE_BYTE,
        count: 4,
        data: hdr_rad.cfa_pattern.dng_bytes().to_vec(),
    });
    entries.push(IfdEntry {
        tag: 34665,
        field_type: TYPE_LONG,
        count: 1,
        data: 0u32.to_le_bytes().to_vec(),
    });
    entries.push(IfdEntry { tag: 50706, field_type: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] });
    entries.push(IfdEntry { tag: 50707, field_type: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] });
    push_ascii(&mut entries, 50708, &format!("{} {}", hdr_rad.camera_model, hdr_rad.lens_id));
    push_u16(&mut entries, 50713, &[2, 2]);
    let mut bl_data = Vec::with_capacity(32);
    for _ in 0..4 {
        bl_data.extend_from_slice(&0u32.to_le_bytes());
        bl_data.extend_from_slice(&1u32.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50714, field_type: TYPE_RATIONAL, count: 4, data: bl_data });
    push_u32(&mut entries, 50717, &[1]); // WhiteLevel = 1 (normalized IEEE FP16 [0, 1])

    let (_, _, act_w, act_h) = active_area_dims(&hdr_rad);
    push_u32(&mut entries, 50719, &[0, 0]);
    push_u32(&mut entries, 50720, &[act_w, act_h]);

    entries.push(IfdEntry {
        tag: 50721,
        field_type: TYPE_SRATIONAL,
        count: 9,
        data: encode_matrix_srational(&hdr_rad.color_matrix_1),
    });
    entries.push(IfdEntry {
        tag: 50722,
        field_type: TYPE_SRATIONAL,
        count: 9,
        data: encode_matrix_srational(&hdr_rad.color_matrix_2),
    });
    if let Some(cc1) = &hdr_rad.calibration_transform_1 {
        entries.push(IfdEntry {
            tag: 50723,
            field_type: TYPE_SRATIONAL,
            count: 9,
            data: encode_matrix_srational(cc1),
        });
    }
    if let Some(cc2) = &hdr_rad.calibration_transform_2 {
        entries.push(IfdEntry {
            tag: 50724,
            field_type: TYPE_SRATIONAL,
            count: 9,
            data: encode_matrix_srational(cc2),
        });
    }
    let mut ab_data = Vec::with_capacity(24);
    for &v in &hdr_rad.analog_balance {
        let (n, d) = to_rational(v, 10_000);
        ab_data.extend_from_slice(&n.to_le_bytes());
        ab_data.extend_from_slice(&d.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50727, field_type: TYPE_RATIONAL, count: 3, data: ab_data });
    let mut asn_data = Vec::with_capacity(24);
    for &v in &hdr_rad.as_shot_neutral {
        let (n, d) = to_rational(v, 1_000_000);
        asn_data.extend_from_slice(&n.to_le_bytes());
        asn_data.extend_from_slice(&d.to_le_bytes());
    }
    entries.push(IfdEntry { tag: 50728, field_type: TYPE_RATIONAL, count: 3, data: asn_data });
    let (be_n, be_d) = to_srational(hdr_rad.effective_baseline_ev() as f64, 1000);
    entries.push(IfdEntry {
        tag: 50730,
        field_type: TYPE_SRATIONAL,
        count: 1,
        data: [be_n.to_le_bytes(), be_d.to_le_bytes()].concat(),
    });
    entries.push(IfdEntry {
        tag: 50731,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [1u32.to_le_bytes(), 1u32.to_le_bytes()].concat(),
    });
    // LinearResponseLimit (50734) = 1/1 (strictly linear through normalized WhiteLevel = 1)
    entries.push(IfdEntry {
        tag: 50734,
        field_type: TYPE_RATIONAL,
        count: 1,
        data: [1u32.to_le_bytes(), 1u32.to_le_bytes()].concat(),
    });
    push_u16(&mut entries, 50778, &[hdr_rad.illuminant_1]);
    push_u16(&mut entries, 50779, &[hdr_rad.illuminant_2]);
    push_u32(&mut entries, 50829, &hdr_rad.active_crop);

    match (&hdr_rad.forward_matrix_1, &hdr_rad.forward_matrix_2) {
        (Some(fm1), Some(fm2)) => {
            if cam_colorimetry::is_valid_forward_matrix_pair(
                fm1, fm2, &hdr_rad.color_matrix_1, &hdr_rad.color_matrix_2,
            ) {
                entries.push(IfdEntry { tag: 50964, field_type: TYPE_SRATIONAL, count: 9, data: encode_matrix_srational(fm1) });
                entries.push(IfdEntry { tag: 50965, field_type: TYPE_SRATIONAL, count: 9, data: encode_matrix_srational(fm2) });
            }
        }
        (Some(fm1), None) => {
            if cam_colorimetry::is_valid_calibrated_forward_matrix(fm1) {
                entries.push(IfdEntry { tag: 50964, field_type: TYPE_SRATIONAL, count: 9, data: encode_matrix_srational(fm1) });
            }
        }
        (None, Some(fm2)) => {
            if cam_colorimetry::is_valid_calibrated_forward_matrix(fm2) {
                entries.push(IfdEntry { tag: 50965, field_type: TYPE_SRATIONAL, count: 9, data: encode_matrix_srational(fm2) });
            }
        }
        (None, None) => {}
    }

    if let Some(op1) = encode_opcode_list1_bad_pixels(&hdr_rad) {
        entries.push(IfdEntry { tag: 51008, field_type: TYPE_UNDEFINED, count: op1.len() as u32, data: op1 });
    }
    if let Some(op2) = encode_opcode_list2_gainmap(&hdr_rad) {
        entries.push(IfdEntry { tag: 51009, field_type: TYPE_UNDEFINED, count: op2.len() as u32, data: op2 });
    }
    if let Some(op3) = encode_opcode_list3_warp(&hdr_rad) {
        entries.push(IfdEntry { tag: 51022, field_type: TYPE_UNDEFINED, count: op3.len() as u32, data: op3 });
    }
    let np_eff = hdr_rad.effective_noise_profile();
    let phases = hdr_rad.cfa_pattern.rgb_phases();
    let r_np = np_eff[phases[0]];
    let g_np = [
        0.5 * (np_eff[phases[1]][0] + np_eff[phases[2]][0]),
        0.5 * (np_eff[phases[1]][1] + np_eff[phases[2]][1]),
    ];
    let b_np = np_eff[phases[3]];
    let mut np_bytes = Vec::with_capacity(48);
    for pair in [r_np, g_np, b_np] {
        np_bytes.extend_from_slice(&pair[0].to_le_bytes());
        np_bytes.extend_from_slice(&pair[1].to_le_bytes());
    }
    entries.push(IfdEntry { tag: 51041, field_type: TYPE_DOUBLE, count: 6, data: np_bytes });
    entries.sort_by_key(|e| e.tag);

    let ifd_offset: u32 = 8;
    let ifd_size = 2 + (entries.len() as u32) * 12 + 4;
    let mut extra_cursor = ifd_offset + ifd_size;
    let mut extra_bytes = Vec::<u8>::new();
    let mut resolved_offsets = Vec::with_capacity(entries.len());
    let mut strip_offsets_extra_pos = None;
    for e in &entries {
        if e.data.len() <= 4 {
            resolved_offsets.push(None);
        } else {
            if extra_bytes.len() % 2 != 0 {
                extra_bytes.push(0);
                extra_cursor += 1;
            }
            if e.tag == 273 {
                strip_offsets_extra_pos = Some(extra_bytes.len());
            }
            resolved_offsets.push(Some(extra_cursor));
            extra_bytes.extend_from_slice(&e.data);
            extra_cursor += e.data.len() as u32;
        }
    }
    let exif_pad = (4 - (extra_cursor % 4)) % 4;
    extra_bytes.resize(extra_bytes.len() + exif_pad as usize, 0);
    extra_cursor += exif_pad;
    let exif_ifd_offset = extra_cursor;
    let exif_ifd_bytes = serialize_sub_ifd(build_exif_entries(&hdr_rad), exif_ifd_offset);
    extra_bytes.extend_from_slice(&exif_ifd_bytes);
    extra_cursor += exif_ifd_bytes.len() as u32;

    let strip_pad = (4 - (extra_cursor % 4)) % 4;
    extra_bytes.resize(extra_bytes.len() + strip_pad as usize, 0);
    let first_strip_offset = extra_cursor + strip_pad;

    let mut actual_strip_offsets = Vec::with_capacity(num_strips_total);
    let mut cursor = first_strip_offset;
    for &cnt in &strip_byte_counts {
        actual_strip_offsets.push(cursor);
        cursor += cnt;
    }
    if let Some(pos) = strip_offsets_extra_pos {
        for (i, &off) in actual_strip_offsets.iter().enumerate() {
            extra_bytes[pos + i * 4..pos + i * 4 + 4].copy_from_slice(&off.to_le_bytes());
        }
    }

    let mut header = Vec::with_capacity(first_strip_offset as usize);
    header.extend_from_slice(b"II");
    header.extend_from_slice(&42u16.to_le_bytes());
    header.extend_from_slice(&ifd_offset.to_le_bytes());
    header.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (e, off) in entries.iter().zip(resolved_offsets.iter()) {
        header.extend_from_slice(&e.tag.to_le_bytes());
        header.extend_from_slice(&e.field_type.to_le_bytes());
        header.extend_from_slice(&e.count.to_le_bytes());
        if e.tag == 273 && num_strips_total == 1 {
            header.extend_from_slice(&actual_strip_offsets[0].to_le_bytes());
        } else if e.tag == 34665 {
            header.extend_from_slice(&exif_ifd_offset.to_le_bytes());
        } else if let Some(val_off) = off {
            header.extend_from_slice(&val_off.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..e.data.len()].copy_from_slice(&e.data);
            header.extend_from_slice(&inline);
        }
    }
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&extra_bytes);

    let io_err = |e: std::io::Error| CamError::Encode(format!("fp16 dng write: {e}"));
    writer.write_all(&header).map_err(io_err)?;
    for s in &strips {
        writer.write_all(s).map_err(io_err)?;
    }
    Ok((first_strip_offset as usize + total_pixel_bytes) as u64)
}

/// Streams a true >14-stop linear HDR merged Bayer DNG directly to `writer`, returning
/// total bytes written. Automatically upgrades to IEEE 754 FP16 Predictor-3 Deflate DNG 1.4
/// when `hdr_peak_linear > 4.0` to preserve full shadow precision without u16 quantization crush!
#[allow(clippy::too_many_arguments)]
pub fn write_hdr_linear_bayer_dng_to_writer<W: std::io::Write>(
    writer: &mut W,
    bayer_f32: &[f32],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    lossless_jpeg: bool,
    normal_frames_merged: u32,
) -> CamResult<u64> {
    let hdr_max = bayer_f32
        .par_iter()
        .copied()
        .filter(|v| v.is_finite())
        .reduce(|| 1.0_f32, f32::max)
        .clamp(1.0, 64.0);
    if hdr_max > 4.0 {
        return write_hdr_fp16_deflate_bayer_dng_to_writer(
            writer, bayer_f32, rad, drt, lut_receipt, timings, normal_frames_merged,
        );
    }
    let inv = 65535.0 / hdr_max;
    let q: Vec<u16> = bayer_f32
        .par_iter()
        .map(|&v| (v.max(0.0) * inv).round().clamp(0.0, 65535.0) as u16)
        .collect();
    let mut hdr_rad = rad.clone();
    hdr_rad.black_level_cfa = [0.0; 4];
    hdr_rad.white_level_cfa = [65535.0; 4];
    hdr_rad.ceiling_cfa = [65535.0; 4];
    hdr_rad.baseline_exposure_ev += hdr_max.log2();
    let eff_n = (1.0 + 0.45 * normal_frames_merged.saturating_sub(1) as f64).max(1.0);
    let inv_s = 1.0 / (eff_n * hdr_max as f64);
    let inv_o = 1.0 / (eff_n * (hdr_max as f64) * (hdr_max as f64));
    let np = hdr_rad.effective_noise_profile();
    hdr_rad.noise_profile = [
        [np[0][0] * inv_s, np[0][1] * inv_o],
        [np[1][0] * inv_s, np[1][1] * inv_o],
        [np[2][0] * inv_s, np[2][1] * inv_o],
        [np[3][0] * inv_s, np[3][1] * inv_o],
    ];
    write_bayer_dng_to_writer(writer, &q, &hdr_rad, drt, lut_receipt, timings, lossless_jpeg, true)
}

/// Writes a true 16-bit >14-stop linear HDR merged Bayer DNG from Wave B `merge_burst_dct_wiener`
/// by storing `hdr_max = max(1.0, peak_linear)` in `BaselineExposure (50730)` and properly scaling
/// `NoiseProfile (51041)` by `1 / (eff_n * hdr_max)` (shot) and `1 / (eff_n * hdr_max^2)` (read).
pub fn write_hdr_linear_bayer_dng_n(
    bayer_f32: &[f32],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    lossless_jpeg: bool,
    normal_frames_merged: u32,
) -> CamResult<Vec<u8>> {
    let mut out = Vec::with_capacity((rad.width as usize * rad.height as usize).min(32 * 1024 * 1024));
    write_hdr_linear_bayer_dng_to_writer(
        &mut out, bayer_f32, rad, drt, lut_receipt, timings, lossless_jpeg, normal_frames_merged,
    )?;
    Ok(out)
}

/// Legacy wrapper preserving the existing API (`normal_frames_merged = 1`).
pub fn write_hdr_linear_bayer_dng(
    bayer_f32: &[f32],
    rad: &FrameRadiometry,
    drt: DrtMode,
    lut_receipt: Option<&LutReceipt>,
    timings: Option<&PerfTimings>,
    lossless_jpeg: bool,
) -> CamResult<Vec<u8>> {
    write_hdr_linear_bayer_dng_n(bayer_f32, rad, drt, lut_receipt, timings, lossless_jpeg, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::{CfaPattern, RawFormat};
    use cam_fixtures::synth_colorchecker_24;

    #[test]
    fn dng_contains_exif_noise_profile_opcodes_and_ljpeg() {
        let (b, mut rad) = synth_colorchecker_24(128, 64, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        rad.post_raw_sensitivity_boost = 200; // +1 EV
        rad.hot_pixels = vec![[10, 12], [20, 22]];
        rad.tca_red_poly = [1.001, 0.002, 0.0];
        let dng = write_bayer_dng(&b, &rad, DrtMode::OpenDrt, None, None).unwrap();
        let uncomp = write_bayer_dng_with_options(&b, &rad, DrtMode::OpenDrt, None, None, false, false).unwrap();
        assert!(dng.len() < uncomp.len(), "LJPEG DNG should shrink ({} vs {})", dng.len(), uncomp.len());
        // Parse primary IFD tag IDs strictly ascending & verify required tags exist
        let count = u16::from_le_bytes([dng[8], dng[9]]) as usize;
        let mut tags = Vec::with_capacity(count);
        for i in 0..count {
            let off = 10 + i * 12;
            tags.push(u16::from_le_bytes([dng[off], dng[off + 1]]));
        }
        assert!(tags.windows(2).all(|w| w[0] < w[1]), "IFD tags not strictly ascending: {tags:?}");
        for req in [259u16, 306, 34665, 50730, 51008, 51022, 51041] {
            assert!(tags.contains(&req), "missing required DNG tag {req}");
        }
        assert!(dng.windows(6).any(|w| w == b"+08:00"), "missing EXIF 2.31 local timezone OffsetTime in DNG");

        // Streaming writer must match Vec wrapper byte-for-byte (both LJPEG and uncompressed).
        let mut streamed_ljpeg = Vec::new();
        let n_lj = write_bayer_dng_to_writer(&mut streamed_ljpeg, &b, &rad, DrtMode::OpenDrt, None, None, true, false).unwrap();
        assert_eq!(n_lj as usize, streamed_ljpeg.len());
        assert_eq!(streamed_ljpeg, dng);

        let mut streamed_raw = Vec::new();
        let n_raw = write_bayer_dng_to_writer(&mut streamed_raw, &b, &rad, DrtMode::OpenDrt, None, None, false, false).unwrap();
        assert_eq!(n_raw as usize, streamed_raw.len());
        assert_eq!(streamed_raw, uncomp);

        let hdr_lin: Vec<f32> = b.iter().map(|&v| v as f32 / 512.0).collect();
        let hdr_vec = write_hdr_linear_bayer_dng_n(&hdr_lin, &rad, DrtMode::Standard, None, None, true, 4).unwrap();
        let mut hdr_stream = Vec::new();
        let n_hdr = write_hdr_linear_bayer_dng_to_writer(&mut hdr_stream, &hdr_lin, &rad, DrtMode::Standard, None, None, true, 4).unwrap();
        assert_eq!(n_hdr as usize, hdr_stream.len());
        assert_eq!(hdr_stream, hdr_vec);
    }

    #[test]
    fn fp16_predictor3_golden_vector_and_hdr_deflate_dng_roundtrip() {
        // Exact Adobe TIFF Tech Note 3 / DNG 1.4 Predictor 3 golden vector for [1.0, 2.0, 0.5, 8.0]
        // FP16 BE bytes: 1.0=3C00, 2.0=4000, 0.5=3800, 8.0=4800
        // Shuffled planes: [3C, 40, 38, 48, 00, 00, 00, 00]
        // Row-wide horizontal mod-256 diff: [3C, 04, F8, 10, B8, 00, 00, 00]
        let mut enc = Vec::new();
        encode_fp16_predictor3_row(&[1.0, 2.0, 0.5, 8.0], &mut enc);
        assert_eq!(enc, vec![0x3C, 0x04, 0xF8, 0x10, 0xB8, 0x00, 0x00, 0x00]);

        // Full >14-stop HDR FP16 Deflate DNG 1.4 round-trip (hdr_max = 8.0 > 4.0 triggers FP16!)
        let (b, mut rad) = synth_colorchecker_24(64, 48, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        rad.focal_length_35mm = 23;
        rad.lens_model = "23mm f/1.67".into();
        rad.capture_subsec = "456".into();
        rad.tca_red_poly = [1.001, 0.002, 0.0];
        rad.lens_distortion = Some([0.02, -0.01, 0.003, 0.0004, -0.0002]);
        rad.lens_intrinsic = Some([1200.0, 1200.0, 32.0, 24.0, 0.0]);
        let base_ev = rad.effective_baseline_ev();

        let mut hdr_lin: Vec<f32> = b.iter().map(|&v| v as f32 / 1024.0).collect();
        hdr_lin[0] = 0.00025; // deep shadow
        hdr_lin[1] = 8.0;     // +3 EV highlight peak -> triggers FP16 Deflate DNG 1.4!

        let dng = write_hdr_linear_bayer_dng_n(&hdr_lin, &rad, DrtMode::OpenDrt, None, None, true, 4).unwrap();
        let count = u16::from_le_bytes([dng[8], dng[9]]) as usize;
        let find_tag = |tag_id: u16| -> Option<(u16, u32, [u8; 4])> {
            for i in 0..count {
                let off = 10 + i * 12;
                let t = u16::from_le_bytes([dng[off], dng[off + 1]]);
                if t == tag_id {
                    let ft = u16::from_le_bytes([dng[off + 2], dng[off + 3]]);
                    let cnt = u32::from_le_bytes([dng[off + 4], dng[off + 5], dng[off + 6], dng[off + 7]]);
                    let val = [dng[off + 8], dng[off + 9], dng[off + 10], dng[off + 11]];
                    return Some((ft, cnt, val));
                }
            }
            None
        };
        let u16_inline = |t| u16::from_le_bytes([find_tag(t).unwrap().2[0], find_tag(t).unwrap().2[1]]);
        let u32_inline = |t| u32::from_le_bytes(find_tag(t).unwrap().2);
        assert_eq!(u16_inline(258), 16, "BitsPerSample must be 16");
        assert_eq!(u16_inline(259), 8, "Compression must be 8 (Deflate)");
        assert_eq!(u16_inline(317), 3, "Predictor must be 3 (IEEE FP horizontal diff)");
        assert_eq!(u16_inline(339), 3, "SampleFormat must be 3 (IEEEFP)");
        assert_eq!(u32_inline(50717), 1, "WhiteLevel must be 1 for normalized FP16");
        assert!(find_tag(50719).is_some(), "DefaultCropOrigin (50719) missing");
        assert!(find_tag(50720).is_some(), "DefaultCropSize (50720) missing");
        assert!(find_tag(50731).is_some(), "BaselineNoise (50731) missing");
        assert!(find_tag(50734).is_some(), "LinearResponseLimit (50734) missing");

        // Verify BaselineExposure increased by log2(8.0) = +3.0 EV
        let be_off = u32_inline(50730) as usize;
        let be_n = i32::from_le_bytes(dng[be_off..be_off + 4].try_into().unwrap());
        let be_d = i32::from_le_bytes(dng[be_off + 4..be_off + 8].try_into().unwrap());
        let be_val = be_n as f32 / be_d as f32;
        assert!((be_val - (base_ev + 3.0)).abs() < 0.01, "BaselineExposure got {be_val}, exp {}", base_ev + 3.0);

        // Verify OpcodeList3 (51022) contains 2 sequential WarpRectilinear opcodes (TCA + LDC)
        let (_, op3_len, op3_val) = find_tag(51022).expect("OpcodeList3 (51022) missing");
        let op3_off = u32::from_le_bytes(op3_val) as usize;
        let op3 = &dng[op3_off..op3_off + op3_len as usize];
        let op_count = u32::from_be_bytes(op3[0..4].try_into().unwrap());
        assert_eq!(op_count, 2, "expected 2 sequential WarpRectilinear opcodes (TCA + LDC)");
        let op1_id = u32::from_be_bytes(op3[4..8].try_into().unwrap());
        let op1_plen = u32::from_be_bytes(op3[16..20].try_into().unwrap()) as usize;
        let op2_id = u32::from_be_bytes(op3[20 + op1_plen..24 + op1_plen].try_into().unwrap());
        assert_eq!(op1_id, 1, "first opcode must be WarpRectilinear (id=1)");
        assert_eq!(op2_id, 1, "second opcode must be WarpRectilinear (id=1)");

        // Verify EXIF Sub-IFD contains 2.32 tags (37521, 37522, 41989, 42036)
        let exif_off = u32_inline(34665) as usize;
        let exif_cnt = u16::from_le_bytes([dng[exif_off], dng[exif_off + 1]]) as usize;
        let mut exif_tags = Vec::with_capacity(exif_cnt);
        for i in 0..exif_cnt {
            let e = exif_off + 2 + i * 12;
            exif_tags.push(u16::from_le_bytes([dng[e], dng[e + 1]]));
        }
        assert!(exif_tags.windows(2).all(|w| w[0] < w[1]), "EXIF Sub-IFD not sorted: {exif_tags:?}");
        for req in [37521u16, 37522, 41989, 42036] {
            assert!(exif_tags.contains(&req), "missing EXIF 2.32 tag {req} in DNG");
        }

        // Inflate strip 0, invert Predictor 3 row-wide diff & unshuffle FP16 bytes, verify lossless recovery!
        let (_, strip_cnt, strip_off_raw) = find_tag(273).unwrap();
        let (_, _, strip_len_raw) = find_tag(279).unwrap();
        let (s0_off, s0_len) = if strip_cnt == 1 {
            (u32::from_le_bytes(strip_off_raw) as usize, u32::from_le_bytes(strip_len_raw) as usize)
        } else {
            let oo = u32::from_le_bytes(strip_off_raw) as usize;
            let lo = u32::from_le_bytes(strip_len_raw) as usize;
            (
                u32::from_le_bytes(dng[oo..oo + 4].try_into().unwrap()) as usize,
                u32::from_le_bytes(dng[lo..lo + 4].try_into().unwrap()) as usize,
            )
        };
        let mut raw_strip = miniz_oxide::inflate::decompress_to_vec_zlib(&dng[s0_off..s0_off + s0_len])
            .expect("zlib inflate of FP16 DNG strip 0 failed");
        let w = 64usize;
        assert_eq!(raw_strip.len() % (w * 2), 0);
        // Undo row-wide mod-256 prefix sum on row 0
        let row0 = &mut raw_strip[..w * 2];
        for i in 1..row0.len() {
            row0[i] = row0[i].wrapping_add(row0[i - 1]);
        }
        let px0 = half::f16::from_be_bytes([row0[0], row0[w]]).to_f32() * 8.0;
        let px1 = half::f16::from_be_bytes([row0[1], row0[w + 1]]).to_f32() * 8.0;
        assert!((px0 - 0.00025).abs() < 1e-5, "deep shadow FP16 decode drift: {px0}");
        assert!((px1 - 8.0).abs() < 1e-3, "8.0 highlight FP16 decode drift: {px1}");
    }

    #[test]
    fn dng_opcode_list3_respects_nonzero_active_area_origin_and_rejects_out_of_bounds_ldc() {
        let (_, mut rad) = synth_colorchecker_24(120, 100, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad.active_crop = [10, 12, 90, 108]; // top=10, left=12, act_h=80, act_w=96
        rad.tca_red_poly = [1.0, 0.002, 0.0];
        rad.tca_blue_poly = [1.0, -0.001, 0.0];
        // Camera2 LENS_INTRINSIC_CALIBRATION: (cx, cy) is ALREADY relative to ActiveArea top-left!
        rad.lens_intrinsic = Some([80.0, 80.0, 48.0, 40.0, 0.0]);
        rad.lens_distortion = Some([-0.08, 0.02, 0.0, 0.0, 0.0]);
        let op = encode_opcode_list3_warp(&rad).expect("expected TCA + LDC");
        assert_eq!(u32::from_be_bytes(op[0..4].try_into().unwrap()), 2);
        // Second opcode starts after op1 (16-byte header + op1_plen)
        let op1_plen = u32::from_be_bytes(op[16..20].try_into().unwrap()) as usize;
        let op2_params = &op[20 + op1_plen + 16..];
        let cx_norm = f64::from_be_bytes(op2_params[4 + 18 * 8..4 + 19 * 8].try_into().unwrap());
        let cy_norm = f64::from_be_bytes(op2_params[4 + 19 * 8..4 + 20 * 8].try_into().unwrap());
        assert!((cx_norm - 0.5).abs() < 1e-9, "ActiveArea origin was double-subtracted: cx_norm={cx_norm}");
        assert!((cy_norm - 0.5).abs() < 1e-9, "ActiveArea origin was double-subtracted: cy_norm={cy_norm}");

        // Out-of-bounds unscaled intrinsic (e.g. 50MP intrinsic on 12MP RAW) must reject LDC while keeping TCA!
        rad.lens_intrinsic = Some([160.0, 160.0, 120.0, 90.0, 0.0]);
        let op_tca_only = encode_opcode_list3_warp(&rad).expect("valid TCA must still be emitted");
        assert_eq!(u32::from_be_bytes(op_tca_only[0..4].try_into().unwrap()), 1, "out-of-bounds LDC must be rejected");
    }
}
