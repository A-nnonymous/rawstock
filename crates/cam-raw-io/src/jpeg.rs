use cam_core::{CamError, CamResult, FrameRadiometry, OutputColorSpace};
use jpeg_rusturbo::{ChromaSubsampling, JpegEncoder, StreamingBandEncoder};
use std::io::{Seek, SeekFrom, Write};
use ultrahdr_rs::metadata::{
    iso21496::create_version_only_iso_app2,
    mpf::create_mpf_header,
    xmp::{build_gainmap_metadata_markers, create_xmp_app1_marker, generate_primary_xmp},
};
use ultrahdr_rs::{GainMapEncodingFormat, GainMapMetadata};

const HDR_GAINMAP_OFFSET: f64 = cam_core::HDR_GAINMAP_OFFSET as f64;

/// Encodes a 1-channel (luma), 3-channel (RGB 4:4:4), or 4-channel (RGBA -> 3-ch RGB 4:4:4 via
/// direct 2-MCU NEON path with zero RGBA->RGB unpack copy!) UltraHDR GainMap JPEG using
/// Rayon-parallel row-DRI (`restart_interval = mcus_x`) across all cores in L1 cache.
fn encode_gainmap_jpeg_bytes(
    gainmap_bytes: &[u8],
    gm_width: u32,
    gm_height: u32,
    gm_channels: u8,
) -> CamResult<Vec<u8>> {
    let mut gm_jpeg =
        Vec::with_capacity(((gm_width as usize * gm_height as usize) / 2).max(16 * 1024));
    if gm_channels == 4 {
        // Direct RGBA 2-MCU NEON 4:4:4 fast path: avoids 9.4 MiB RGBA->RGB unpack copy on 50MP ULTRA!
        let mut enc = StreamingBandEncoder::new(gm_width, gm_height, 90, ChromaSubsampling::Yuv444)
            .map_err(|e| CamError::Encode(format!("gainmap RGBA init: {e}")))?;
        enc.push_rgba_band(gainmap_bytes, gm_width, 0, gm_height)
            .map_err(|e| CamError::Encode(format!("gainmap RGBA push: {e}")))?;
        enc.finish_to_writer(&mut gm_jpeg)
            .map_err(|e| CamError::Encode(format!("gainmap RGBA finish: {e}")))?;
        return Ok(gm_jpeg);
    }
    let gm_q = if gm_channels == 3 { 90 } else { 82 };
    let mut gm_enc = JpegEncoder::new_with_quality(&mut gm_jpeg, gm_q);
    gm_enc.set_threads(0);
    let mcus_x = gm_width.div_ceil(8);
    if mcus_x <= u16::MAX as u32 && gm_height >= 32 {
        gm_enc.set_restart_interval(mcus_x as u16);
    }
    match gm_channels {
        3 => {
            // Full 4:4:4 RGB GainMap eliminates 1/8-res HDR chroma halos around neon/LED highlights.
            gm_enc.set_subsampling(ChromaSubsampling::Yuv444);
            gm_enc
                .encode_rgb(gainmap_bytes, gm_width, gm_height)
                .map_err(|e| CamError::Encode(format!("gainmap RGB encode: {e}")))?;
        }
        1 => {
            gm_enc
                .encode_grayscale(gainmap_bytes, gm_width, gm_height)
                .map_err(|e| CamError::Encode(format!("gainmap gray encode: {e}")))?;
        }
        other => {
            return Err(CamError::InvalidArgument(format!(
                "unsupported UltraHDR gainmap channel count: {other} (expected 1, 3, or 4)"
            )));
        }
    }
    Ok(gm_jpeg)
}

fn pad_primary_xmp_to_len(xmp: String, target_len: usize) -> Option<String> {
    if xmp.len() > target_len {
        return None;
    }
    let pad = target_len - xmp.len();
    if pad == 0 {
        return Some(xmp);
    }
    if let Some(pos) = xmp.rfind("</x:xmpmeta>") {
        let mut out = String::with_capacity(target_len);
        out.push_str(&xmp[..pos]);
        out.extend(std::iter::repeat(' ').take(pad));
        out.push_str(&xmp[pos..]);
        Some(out)
    } else {
        let mut out = xmp;
        out.extend(std::iter::repeat(' ').take(pad));
        Some(out)
    }
}

fn build_com_padding_marker(total_len: usize) -> Option<Vec<u8>> {
    if total_len < 4 || total_len - 2 > u16::MAX as usize {
        return None;
    }
    let mut buf = vec![b' '; total_len];
    buf[0] = 0xFF;
    buf[1] = 0xFE;
    let payload_len = (total_len - 2) as u16;
    let be = payload_len.to_be_bytes();
    buf[2] = be[0];
    buf[3] = be[1];
    Some(buf)
}

/// Builds a spec-exact ICC v4.3 Display P3 profile via `cam-colorimetry`
/// (`rXYZ + gXYZ + bXYZ == wtpt` bit-exact in `s15Fixed16`, `chad = Bradford(D65->D50_ICC)`, `para` Type 3).
pub fn build_display_p3_icc() -> Vec<u8> {
    cam_colorimetry::build_icc_v4_profile(cam_colorimetry::GamutSpace::DisplayP3, "Display P3")
}

/// Builds a spec-exact ICC v4.3 sRGB profile via `cam-colorimetry`
/// (`rXYZ + gXYZ + bXYZ == wtpt` bit-exact in `s15Fixed16`, `chad = Bradford(D65->D50_ICC)`, `para` Type 3).
pub fn build_srgb_icc() -> Vec<u8> {
    cam_colorimetry::build_icc_v4_profile(cam_colorimetry::GamutSpace::Srgb, "sRGB IEC61966-2.1")
}

struct ExifEntry {
    tag: u16,
    ty: u16,
    count: u32,
    data: Vec<u8>,
}

fn push_ascii(e: &mut Vec<ExifEntry>, tag: u16, s: &str) {
    let mut data = s.as_bytes().to_vec();
    data.push(0);
    e.push(ExifEntry { tag, ty: 2, count: data.len() as u32, data });
}

fn push_short(e: &mut Vec<ExifEntry>, tag: u16, v: u16) {
    e.push(ExifEntry { tag, ty: 3, count: 1, data: v.to_le_bytes().to_vec() });
}

fn push_rat(e: &mut Vec<ExifEntry>, tag: u16, v: f64, denom: u32) {
    let n = (v.max(0.0) * denom as f64).round().clamp(0.0, u32::MAX as f64) as u32;
    let mut d = Vec::with_capacity(8);
    d.extend_from_slice(&n.to_le_bytes());
    d.extend_from_slice(&denom.to_le_bytes());
    e.push(ExifEntry { tag, ty: 5, count: 1, data: d });
}

fn write_ifd(mut entries: Vec<ExifEntry>, base_off: u32) -> Vec<u8> {
    entries.sort_by_key(|x| x.tag);
    let ifd_size = 2 + (entries.len() as u32) * 12 + 4;
    let mut cursor = base_off + ifd_size;
    let mut extra = Vec::new();
    let mut offs = Vec::with_capacity(entries.len());
    for ent in &entries {
        if ent.data.len() <= 4 {
            offs.push(None);
        } else {
            if extra.len() % 2 != 0 {
                extra.push(0);
                cursor += 1;
            }
            offs.push(Some(cursor));
            extra.extend_from_slice(&ent.data);
            cursor += ent.data.len() as u32;
        }
    }
    let mut out = Vec::with_capacity(ifd_size as usize + extra.len());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (ent, off) in entries.iter().zip(offs.iter()) {
        out.extend_from_slice(&ent.tag.to_le_bytes());
        out.extend_from_slice(&ent.ty.to_le_bytes());
        out.extend_from_slice(&ent.count.to_le_bytes());
        if let Some(o) = off {
            out.extend_from_slice(&o.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..ent.data.len()].copy_from_slice(&ent.data);
            out.extend_from_slice(&inline);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&extra);
    out
}

/// Resolves EXIF 2.32 `FocalLengthIn35mmFilm` (Tag 41989): returns explicit `focal_length_35mm`
/// when set, or derives it from `focal_length_mm`, `sensor_pitch_um`, and active dimensions.
pub fn resolve_exif_focal_35mm(rad: &FrameRadiometry) -> u16 {
    if rad.focal_length_35mm > 0 {
        return rad.focal_length_35mm;
    }
    if rad.focal_length_mm > 0.0
        && rad.sensor_pitch_um.is_finite()
        && rad.sensor_pitch_um > 0.3
        && rad.width > 0
        && rad.height > 0
    {
        let diag_mm = ((rad.width as f64).hypot(rad.height as f64)) * (rad.sensor_pitch_um as f64) * 1e-3;
        if diag_mm > 0.5 {
            // Full-frame 36mm x 24mm diagonal = 43.2666 mm
            return ((rad.focal_length_mm as f64) * 43.266_615 / diag_mm)
                .round()
                .clamp(1.0, 2000.0) as u16;
        }
    }
    0
}

/// Resolves EXIF 2.32 `LensModel` (Tag 42036): uses explicit `lens_model` when provided, or
/// synthesizes a clean descriptive string from camera model + focal length + f-number.
pub fn resolve_exif_lens_model(rad: &FrameRadiometry) -> String {
    let trimmed = rad.lens_model.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    if rad.focal_length_mm > 0.0 && rad.f_number > 0.0 {
        format!("{} {:.2}mm f/{:.2}", rad.camera_model.trim(), rad.focal_length_mm, rad.f_number)
    } else {
        String::new()
    }
}

/// Sanitizes EXIF 2.32 `SubSecTime*` (Tags 37521/37522): fractional digits only, leading zeros preserved.
pub fn sanitize_exif_subsec(raw: &str) -> Option<&str> {
    let s = raw.trim();
    if !s.is_empty() && s.len() <= 9 && s.bytes().all(|b| b.is_ascii_digit()) {
        Some(s)
    } else {
        None
    }
}

/// Builds a raw TIFF EXIF blob (WITHOUT `Exif\0\0` prefix — `jpeg-rusturbo::set_exif` prepends it).
pub fn build_exif_tiff(rad: &FrameRadiometry) -> Vec<u8> {
    build_exif_tiff_for_space(rad, OutputColorSpace::DisplayP3)
}

/// Builds a raw TIFF EXIF 2.32 blob with `Orientation = 1` for physically rotated 10-bit HEIC.
pub fn build_heic_exif_tiff(rad: &FrameRadiometry, color_space: OutputColorSpace) -> Vec<u8> {
    let mut heic_rad = rad.clone();
    heic_rad.orientation = 1;
    build_exif_tiff_for_space(&heic_rad, color_space)
}

pub fn build_exif_tiff_for_space(rad: &FrameRadiometry, color_space: OutputColorSpace) -> Vec<u8> {
    let mut ifd0 = Vec::new();
    let dt = if rad.capture_datetime_utc.is_empty() {
        "2026:12:22 17:30:00"
    } else {
        rad.capture_datetime_utc.as_str()
    };
    push_ascii(&mut ifd0, 271, "REDMI");
    push_ascii(&mut ifd0, 272, &rad.camera_model);
    push_short(&mut ifd0, 274, rad.orientation.clamp(1, 8));
    push_ascii(&mut ifd0, 305, concat!("rawstock ", env!("CARGO_PKG_VERSION")));
    push_ascii(&mut ifd0, 306, dt);
    // Placeholder for ExifIFD pointer (34665)
    ifd0.push(ExifEntry { tag: 34665, ty: 4, count: 1, data: 0u32.to_le_bytes().to_vec() });

    let mut sub = Vec::new();
    push_rat(&mut sub, 33434, rad.exposure_ns as f64 / 1_000_000_000.0, 1_000_000);
    push_rat(&mut sub, 33437, rad.f_number as f64, 100);
    push_short(&mut sub, 34855, rad.iso.clamp(1, 65535) as u16);
    sub.push(ExifEntry { tag: 36864, ty: 7, count: 4, data: b"0232".to_vec() });
    push_ascii(&mut sub, 36867, dt);
    push_ascii(&mut sub, 36868, dt);
    if !rad.capture_datetime_offset.is_empty() {
        let off = rad.capture_datetime_offset.as_str();
        push_ascii(&mut sub, 36880, off);
        push_ascii(&mut sub, 36881, off);
        push_ascii(&mut sub, 36882, off);
    }
    push_rat(&mut sub, 37386, rad.focal_length_mm as f64, 100);
    if let Some(ss) = sanitize_exif_subsec(&rad.capture_subsec) {
        push_ascii(&mut sub, 37521, ss); // SubSecTimeOriginal
        push_ascii(&mut sub, 37522, ss); // SubSecTimeDigitized
    }
    // EXIF ColorSpace: 1 = sRGB, 0xFFFF = Uncalibrated (Display P3 ICC carries exact gamut)
    let exif_cs: u16 = match color_space {
        OutputColorSpace::Srgb => 1,
        OutputColorSpace::DisplayP3 => 0xFFFF,
    };
    push_short(&mut sub, 40961, exif_cs);
    let fl35 = resolve_exif_focal_35mm(rad);
    if fl35 > 0 {
        push_short(&mut sub, 41989, fl35); // FocalLengthIn35mmFilm
    }
    let lens_model = resolve_exif_lens_model(rad);
    if !lens_model.is_empty() {
        push_ascii(&mut sub, 42036, &lens_model); // LensModel
    }
    sub.sort_by_key(|x| x.tag);

    ifd0.sort_by_key(|x| x.tag);
    let ifd0_off = 8u32;
    let ifd0_bytes_placeholder = write_ifd(ifd0.iter().map(|e| ExifEntry { tag: e.tag, ty: e.ty, count: e.count, data: e.data.clone() }).collect(), ifd0_off);
    let sub_off = ifd0_off + ifd0_bytes_placeholder.len() as u32;
    let sub_bytes = write_ifd(sub, sub_off);

    // Patch ExifIFD offset inside ifd0
    for ent in &mut ifd0 {
        if ent.tag == 34665 {
            ent.data = sub_off.to_le_bytes().to_vec();
        }
    }
    let ifd0_bytes = write_ifd(ifd0, ifd0_off);

    let mut out = Vec::with_capacity(8 + ifd0_bytes.len() + sub_bytes.len());
    out.extend_from_slice(b"II*\0");
    out.extend_from_slice(&ifd0_off.to_le_bytes());
    out.extend_from_slice(&ifd0_bytes);
    out.extend_from_slice(&sub_bytes);
    out
}

struct CountingWriter<'a, W: std::io::Write> {
    inner: &'a mut W,
    written: u64,
}

impl<W: std::io::Write> std::io::Write for CountingWriter<'_, W> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Fast SIMD/NEON multi-threaded JPEG encoder streaming directly to `writer`, returning bytes written
/// (eliminates full-file `Vec<u8>` allocation on non-HDR 12.6MP/50MP captures!).
#[allow(clippy::too_many_arguments)]
pub fn encode_jpeg_to_writer<W: std::io::Write>(
    writer: &mut W,
    rgb8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    color_space: OutputColorSpace,
    subsampling_444: bool,
    exif_rad: Option<&FrameRadiometry>,
    embed_icc: bool,
) -> CamResult<u64> {
    let mut cw = CountingWriter { inner: writer, written: 0 };
    let mut enc = JpegEncoder::new_with_quality(&mut cw, quality.clamp(1, 100));
    // Reuse the ambient global Rayon pool (`0`) instead of allocating/dropping a private pool per shot.
    enc.set_threads(0);
    enc.set_subsampling(if subsampling_444 {
        ChromaSubsampling::Yuv444
    } else {
        ChromaSubsampling::Yuv420
    });
    if let Some(rad) = exif_rad {
        enc.set_exif(Some(build_exif_tiff_for_space(rad, color_space)));
    }
    if embed_icc {
        static P3_ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        static SRGB_ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        match color_space {
            OutputColorSpace::DisplayP3 => {
                enc.set_icc_profile(Some(P3_ICC.get_or_init(build_display_p3_icc).clone()))
            }
            OutputColorSpace::Srgb => {
                enc.set_icc_profile(Some(SRGB_ICC.get_or_init(build_srgb_icc).clone()))
            }
        }
    }
    enc.encode_rgb(rgb8, width, height)
        .map_err(|e| CamError::Encode(e.to_string()))?;
    Ok(cw.written)
}

/// Fast SIMD/NEON multi-threaded JPEG encoder using `jpeg-rusturbo` (MIT OR Apache-2.0).
#[allow(clippy::too_many_arguments)]
pub fn encode_jpeg_with_options(
    rgb8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    color_space: OutputColorSpace,
    subsampling_444: bool,
    exif_rad: Option<&FrameRadiometry>,
    embed_icc: bool,
) -> CamResult<Vec<u8>> {
    let est_bytes = ((width as usize * height as usize) / if subsampling_444 { 3 } else { 5 }).max(64 * 1024);
    let mut raw_jpeg = Vec::with_capacity(est_bytes);
    encode_jpeg_to_writer(
        &mut raw_jpeg, rgb8, width, height, quality, color_space, subsampling_444, exif_rad, embed_icc,
    )?;
    Ok(raw_jpeg)
}

/// Convenience wrapper for SDR JPEG with Display P3 ICC profile and default 4:4:4 subsampling.
pub fn encode_jpeg(
    rgb8: &[u8],
    width: u16,
    height: u16,
    quality: u8,
    color_space: OutputColorSpace,
) -> CamResult<Vec<u8>> {
    encode_jpeg_with_options(
        rgb8,
        width as u32,
        height as u32,
        quality,
        color_space,
        true,
        None,
        true,
    )
}

/// Finds the byte offset immediately after `SOI`, `APP0 (JFIF)`, `APP1 (EXIF)`, and `APP2 (ICC_PROFILE)`
/// so UltraHDR XMP/ISO/MPF markers never displace JFIF/EXIF/ICC from the head of the JPEG stream.
fn find_ultrahdr_insert_offset(jpeg: &[u8]) -> usize {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return 2.min(jpeg.len());
    }
    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            break;
        }
        let mut mpos = pos + 1;
        while mpos < jpeg.len() && jpeg[mpos] == 0xFF {
            mpos += 1;
        }
        if mpos + 2 >= jpeg.len() {
            break;
        }
        let marker = jpeg[mpos];
        if matches!(marker, 0xE0 | 0xE1 | 0xE2) {
            let seg_len = u16::from_be_bytes([jpeg[mpos + 1], jpeg[mpos + 2]]) as usize;
            if seg_len < 2 || mpos + 1 + seg_len > jpeg.len() {
                break;
            }
            pos = mpos + 1 + seg_len;
        } else {
            break;
        }
    }
    pos
}

/// Full-control ISO 21496-1 + Adobe XMP `hdrgm:` UltraHDR JPEG encoder.
/// Directly assembles the UltraHDR container with our spec-exact ICC v4.3 Display P3 / sRGB profile
/// (bypassing `ultrahdr-rs`/`moxcms 0.8.2`'s broken `cicp=(11,13,1,0)` and corrupt `chad` tags!)
/// and preserves textbook `SOI -> APP0(JFIF) -> APP1(EXIF) -> APP2(ICC) -> APP1(XMP) -> APP2(ISO) -> APP2(MPF)` ordering.
/// Encodes UltraHDR JPEG and streams all segments directly to `writer`, returning total bytes written
/// (eliminates the ~13 MiB concatenation copy on 48 MP SR2x captures!).
#[allow(clippy::too_many_arguments)]
pub fn encode_ultrahdr_jpeg_to_writer<W: std::io::Write>(
    writer: &mut W,
    sdr_rgb8: &[u8],
    width: u32,
    height: u32,
    gainmap_bytes: &[u8],
    gm_width: u32,
    gm_height: u32,
    gm_channels: u8,
    max_boost_stops: f32,
    quality: u8,
    color_space: OutputColorSpace,
    subsampling_444: bool,
    exif_rad: Option<&FrameRadiometry>,
) -> CamResult<u64> {
    let (base_res, gm_res) = rayon::join(
        || encode_jpeg_with_options(
            sdr_rgb8, width, height, quality, color_space, subsampling_444, exif_rad, true,
        ),
        || encode_gainmap_jpeg_bytes(gainmap_bytes, gm_width, gm_height, gm_channels),
    );
    let base_sdr = base_res?;
    let gm_jpeg = gm_res?;

    let max_s = (max_boost_stops.max(0.5)) as f64;
    let mut metadata = GainMapMetadata::new();
    metadata.gain_map_max = [max_s; 3];
    metadata.gain_map_min = [0.0; 3];
    metadata.gamma = [1.0; 3];
    metadata.base_offset = [HDR_GAINMAP_OFFSET; 3];
    metadata.alternate_offset = [HDR_GAINMAP_OFFSET; 3];
    metadata.base_hdr_headroom = 0.0;
    metadata.alternate_hdr_headroom = max_s;
    metadata.use_base_color_space = true;
    metadata.backward_direction = false;

    let metadata_markers = build_gainmap_metadata_markers(&metadata, GainMapEncodingFormat::Both);
    let gm_ins = find_ultrahdr_insert_offset(&gm_jpeg);
    let extra_gm: usize = metadata_markers.iter().map(|m| m.len()).sum();
    let gainmap_total_len = gm_jpeg.len() + extra_gm;

    let primary_xmp = generate_primary_xmp(gainmap_total_len);
    let primary_xmp_marker = create_xmp_app1_marker(&primary_xmp);
    let iso_version_marker = create_version_only_iso_app2();

    let ins_pos = find_ultrahdr_insert_offset(&base_sdr);
    let mpf_insert_pos = ins_pos + primary_xmp_marker.len() + iso_version_marker.len();
    let mpf_est_len = create_mpf_header(0, 0, Some(mpf_insert_pos)).len();
    let primary_with_mpf_len =
        base_sdr.len() + primary_xmp_marker.len() + iso_version_marker.len() + mpf_est_len;
    let mpf_marker = create_mpf_header(
        primary_with_mpf_len,
        gainmap_total_len,
        Some(mpf_insert_pos),
    );
    if mpf_marker.len() != mpf_est_len {
        return Err(CamError::Encode("MPF header length mismatch".into()));
    }

    let io_err = |e: std::io::Error| CamError::Encode(format!("ultrahdr write: {e}"));
    writer.write_all(&base_sdr[..ins_pos]).map_err(io_err)?;
    writer.write_all(&primary_xmp_marker).map_err(io_err)?;
    writer.write_all(&iso_version_marker).map_err(io_err)?;
    writer.write_all(&mpf_marker).map_err(io_err)?;
    writer.write_all(&base_sdr[ins_pos..]).map_err(io_err)?;
    writer.write_all(&gm_jpeg[..gm_ins]).map_err(io_err)?;
    for marker in &metadata_markers {
        writer.write_all(marker).map_err(io_err)?;
    }
    writer.write_all(&gm_jpeg[gm_ins..]).map_err(io_err)?;
    Ok((primary_with_mpf_len + gainmap_total_len) as u64)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ultrahdr_jpeg_with_options(
    sdr_rgb8: &[u8],
    width: u32,
    height: u32,
    gainmap_bytes: &[u8],
    gm_width: u32,
    gm_height: u32,
    gm_channels: u8,
    max_boost_stops: f32,
    quality: u8,
    color_space: OutputColorSpace,
    subsampling_444: bool,
    exif_rad: Option<&FrameRadiometry>,
) -> CamResult<Vec<u8>> {
    let mut out = Vec::with_capacity(((width as usize * height as usize) / if subsampling_444 { 3 } else { 5 }).max(64 * 1024));
    encode_ultrahdr_jpeg_to_writer(
        &mut out,
        sdr_rgb8,
        width,
        height,
        gainmap_bytes,
        gm_width,
        gm_height,
        gm_channels,
        max_boost_stops,
        quality,
        color_space,
        subsampling_444,
        exif_rad,
    )?;
    Ok(out)
}

struct AsyncStreamingFileSink {
    tx: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    handle: Option<std::thread::JoinHandle<Result<(std::fs::File, u64), String>>>,
    uhdr_patch_pos: u64,
    reserved_uhdr_len: usize,
    target_xml_len: usize,
    mpf_insert_pos: usize,
    mpf_est_len: usize,
    iso_version_marker: Vec<u8>,
}

impl Drop for AsyncStreamingFileSink {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[allow(dead_code)]
struct AsyncBandMsg {
    buf: Vec<u8>,
    full_width: u32,
    take_h: u32,
    mono: bool,
}

struct AsyncBandWorker {
    tx: Option<std::sync::mpsc::SyncSender<AsyncBandMsg>>,
    #[allow(dead_code)]
    recycle_rx: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    handle: Option<std::thread::JoinHandle<CamResult<StreamingBandEncoder>>>,
}

impl AsyncBandWorker {
    fn join_encoder(mut self) -> CamResult<StreamingBandEncoder> {
        drop(self.tx.take());
        match self.handle.take() {
            Some(h) => h
                .join()
                .unwrap_or_else(|_| Err(CamError::Encode("async jpeg band worker panicked".into()))),
            None => Err(CamError::Encode("async jpeg band worker already joined".into())),
        }
    }
}

impl Drop for AsyncBandWorker {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Streaming parallel-DRI JPEG encoder accepting GPU RGBA8 stripe bands incrementally
/// (0 full-frame RGB8 buffer, 0 302 MiB `[i16; 64]` matrix, 6-core parallel NEON FDCT + Huffman!).
/// Optionally attaches a seekable output `std::fs::File` to stream compressed scan chunks to
/// FUSE/UFS in the background during GPU striping, then seek-back patches fixed-width padded
/// UltraHDR XMP + ISO + MPF markers at finish time (or keeps the pre-seeded valid `COM` marker on SDR).
/// Note: `band_worker` MUST be declared BEFORE `sink` so Drop always closes & joins `rawstock-jpg-enc`
/// (dropping its `io_tx` clone) before `sink` joins `rawstock-jpg-io` (zero deadlock on early drop!).
pub struct StreamedJpegBandEncoder {
    band_worker: Option<AsyncBandWorker>,
    inner: Option<StreamingBandEncoder>,
    crop_x0: u32,
    crop_y0: u32,
    crop_w: u32,
    crop_h: u32,
    sink: Option<AsyncStreamingFileSink>,
}

impl StreamedJpegBandEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        full_width: u32,
        full_height: u32,
        crop_x0: u32,
        crop_y0: u32,
        crop_w: u32,
        crop_h: u32,
        quality: u8,
        color_space: OutputColorSpace,
        subsampling_444: bool,
        exif_rad: Option<&FrameRadiometry>,
        embed_icc: bool,
    ) -> CamResult<Self> {
        let _ = (full_width, full_height);
        let sub = if subsampling_444 {
            ChromaSubsampling::Yuv444
        } else {
            ChromaSubsampling::Yuv420
        };
        let mut inner = StreamingBandEncoder::new(crop_w, crop_h, quality.clamp(1, 100), sub)
            .map_err(|e| CamError::Encode(e.to_string()))?;
        if let Some(rad) = exif_rad {
            let mut exif_r = rad.clone();
            exif_r.width = crop_w;
            exif_r.height = crop_h;
            inner.set_exif(Some(build_exif_tiff_for_space(&exif_r, color_space)));
        }
        if embed_icc {
            static P3_ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            static SRGB_ICC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            match color_space {
                OutputColorSpace::DisplayP3 => {
                    inner.set_icc_profile(Some(P3_ICC.get_or_init(build_display_p3_icc).clone()))
                }
                OutputColorSpace::Srgb => {
                    inner.set_icc_profile(Some(SRGB_ICC.get_or_init(build_srgb_icc).clone()))
                }
            }
        }
        Ok(Self {
            band_worker: None,
            inner: Some(inner),
            crop_x0,
            crop_y0,
            crop_h,
            crop_w,
            sink: None,
        })
    }

    /// Attaches a seekable output file so compressed JPEG scan chunks stream to disk in a
    /// background I/O thread during GPU striping (overlapping FUSE/UFS latency with GPU work).
    /// When `reserve_ultrahdr == true`, also attaches a bounded 1-in-flight async band encoder
    /// thread (`rawstock-jpg-enc`) so the final GPU stripe's JPEG encode overlaps with GainMap readback
    /// and GainMap JPEG encoding (`-8..10 ms`).
    /// Must be called after `set_exif_rad` (if any) and before pushing stripes.
    /// Returns `Err(file)` unchanged if the file is not seekable or starts at a non-zero offset,
    /// allowing seamless fallback to the in-memory path.
    pub fn try_attach_streaming_file(
        &mut self,
        mut file: std::fs::File,
        reserve_ultrahdr: bool,
    ) -> Result<(), std::fs::File> {
        if self.sink.is_some() {
            return Err(file);
        }
        let Ok(pos) = file.stream_position() else {
            return Err(file);
        };
        if pos != 0 {
            return Err(file);
        }
        let Some(inner_ref) = self.inner.as_mut() else {
            return Err(file);
        };
        inner_ref.shrink_scan_capacity_for_streaming();
        let Ok((head, body)) = inner_ref.build_headers_for_streaming() else {
            return Err(file);
        };

        let mut target_xml_len = 0usize;
        let mut mpf_insert_pos = 0usize;
        let mut mpf_est_len = 0usize;
        let mut iso_version_marker = Vec::new();
        let mut reserved_uhdr_len = 0usize;
        let placeholder = if reserve_ultrahdr {
            let probe_len = generate_primary_xmp(999_999_999).len();
            target_xml_len = probe_len + 32;
            let Some(probe_xmp) = pad_primary_xmp_to_len(generate_primary_xmp(0), target_xml_len) else {
                return Err(file);
            };
            let xmp_marker = create_xmp_app1_marker(&probe_xmp);
            iso_version_marker = create_version_only_iso_app2();
            mpf_insert_pos = head.len() + xmp_marker.len() + iso_version_marker.len();
            mpf_est_len = create_mpf_header(0, 0, Some(mpf_insert_pos)).len();
            reserved_uhdr_len = xmp_marker.len() + iso_version_marker.len() + mpf_est_len;
            let Some(com) = build_com_padding_marker(reserved_uhdr_len) else {
                return Err(file);
            };
            com
        } else {
            Vec::new()
        };

        let mut prefix = Vec::with_capacity(head.len() + placeholder.len() + body.len());
        prefix.extend_from_slice(&head);
        prefix.extend_from_slice(&placeholder);
        prefix.extend_from_slice(&body);

        let file_slot = std::sync::Arc::new(std::sync::Mutex::new(Some(file)));
        let file_slot_w = std::sync::Arc::clone(&file_slot);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
        let handle = match std::thread::Builder::new()
            .name("rawstock-jpg-io".into())
            .spawn(move || -> Result<(std::fs::File, u64), String> {
                let f = file_slot_w
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .ok_or_else(|| "streamed jpg file missing".to_string())?;
                let mut bw = std::io::BufWriter::with_capacity(256 * 1024, f);
                let mut total = 0u64;
                while let Ok(chunk) = rx.recv() {
                    if !chunk.is_empty() {
                        bw.write_all(&chunk).map_err(|e| format!("streamed jpg write: {e}"))?;
                        total += chunk.len() as u64;
                    }
                }
                bw.flush().map_err(|e| format!("streamed jpg flush: {e}"))?;
                let inner_file = bw.into_inner().map_err(|e| format!("streamed jpg into_inner: {e}"))?;
                Ok((inner_file, total))
            }) {
            Ok(h) => h,
            Err(_) => {
                let recovered = file_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                return match recovered {
                    Some(f) => Err(f),
                    None => unreachable!("spawn failed before worker took file"),
                };
            }
        };
        if tx.send(prefix).is_err() {
            drop(tx);
            let joined = handle.join().ok().and_then(|r| r.ok()).map(|(f, _)| f);
            let recovered = joined.or_else(|| file_slot.lock().unwrap_or_else(|e| e.into_inner()).take());
            return match recovered {
                Some(mut f) => {
                    let _ = f.seek(SeekFrom::Start(0));
                    let _ = f.set_len(0);
                    Err(f)
                }
                None => unreachable!("worker exited without returning file"),
            };
        }
        // Stripes `0..N-2` encode synchronously directly from mapped GPU `sdr_rbs` (already 100%
        // hidden behind the next GPU stripe with ZERO bounce copy, ZERO extra RSS, and ZERO Rayon
        // contention against `prepare_band`). Only the final stripe (`ov_end >= y_end`) on UltraHDR
        // streams spawns a one-shot `rawstock-jpg-enc` worker so it overlaps with GainMap readback & encode.
        self.sink = Some(AsyncStreamingFileSink {
            tx: Some(tx),
            handle: Some(handle),
            uhdr_patch_pos: head.len() as u64,
            reserved_uhdr_len,
            target_xml_len,
            mpf_insert_pos,
            mpf_est_len,
            iso_version_marker,
        });
        Ok(())
    }

    /// Returns true if an async streaming file sink is currently attached.
    #[inline]
    pub fn has_streaming_file(&self) -> bool {
        self.sink.is_some()
    }

    /// Aborts an attached streaming file sink, rewinding and truncating the file to 0 bytes
    /// so callers can cleanly execute a fallback write path.
    pub fn abort_streaming_file(mut self) -> Option<std::fs::File> {
        // Join band_worker FIRST so its cloned `io_tx` drops before joining `rawstock-jpg-io`!
        if let Some(bw) = self.band_worker.take() {
            let _ = bw.join_encoder();
        }
        let mut sink = self.sink.take()?;
        drop(sink.tx.take());
        let handle = sink.handle.take()?;
        if let Ok(Ok((mut file, _))) = handle.join() {
            let _ = file.seek(SeekFrom::Start(0));
            let _ = file.set_len(0);
            Some(file)
        } else {
            None
        }
    }

    fn flush_chunk_to_sink(&mut self) -> CamResult<()> {
        if let Some(sink) = self.sink.as_ref() {
            let chunk = self
                .inner
                .as_mut()
                .ok_or_else(|| CamError::Encode("jpeg encoder missing".into()))?
                .take_scan_bytes();
            if !chunk.is_empty() {
                if let Some(tx) = sink.tx.as_ref() {
                    tx.send(chunk)
                        .map_err(|_| CamError::Encode("streamed jpg writer channel closed".into()))?;
                }
            }
        }
        Ok(())
    }

    /// Updates EXIF metadata before `finish_*` (e.g. once burst reference frame is selected).
    pub fn set_exif_rad(&mut self, rad: &FrameRadiometry, color_space: OutputColorSpace) {
        if let Some(inner) = self.inner.as_mut() {
            let mut exif_r = rad.clone();
            exif_r.width = self.crop_w;
            exif_r.height = self.crop_h;
            inner.set_exif(Some(build_exif_tiff_for_space(&exif_r, color_space)));
        }
    }

    fn push_rgba_band_impl(
        &mut self,
        rgba: &[u8],
        full_width: u32,
        stripe_y: u32,
        stripe_h: u32,
        mono: bool,
    ) -> CamResult<()> {
        let y_end = self.crop_y0 + self.crop_h;
        let ov_start = stripe_y.max(self.crop_y0);
        let ov_end = (stripe_y + stripe_h).min(y_end);
        if ov_start >= ov_end {
            return Ok(());
        }
        let local_y0 = (ov_start - stripe_y) as usize;
        let take_h = ov_end - ov_start;
        let row_bytes = full_width as usize * 4;
        let slice = &rgba[local_y0 * row_bytes..(local_y0 + take_h as usize) * row_bytes];
        if let Some(worker) = self.band_worker.take() {
            // Reclaim any prior one-shot worker before pushing an unexpected follow-up stripe.
            self.inner = Some(worker.join_encoder()?);
        }
        // Final stripe on an UltraHDR streaming file: offload ONLY this stripe onto a one-shot
        // `rawstock-jpg-enc` thread so its parallel JPEG encode overlaps with GainMap readback & encode
        // without causing Rayon contention or 185 MiB bounce copies on stripes `0..N-2`.
        let is_final_uhdr_stripe = ov_end >= y_end
            && self.sink.as_ref().is_some_and(|s| s.reserved_uhdr_len > 0 && s.tx.is_some());
        if is_final_uhdr_stripe {
            if let (Some(enc_owned), Some(io_tx)) = (
                self.inner.take(),
                self.sink.as_ref().and_then(|s| s.tx.as_ref().cloned()),
            ) {
                let crop_x0 = self.crop_x0;
                let buf = slice.to_vec();
                let enc_slot = std::sync::Arc::new(std::sync::Mutex::new(Some(enc_owned)));
                let enc_slot_w = std::sync::Arc::clone(&enc_slot);
                match std::thread::Builder::new().name("rawstock-jpg-enc".into()).spawn(move || -> CamResult<StreamingBandEncoder> {
                    let mut enc = enc_slot_w
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                        .ok_or_else(|| CamError::Encode("async jpeg band encoder missing".into()))?;
                    let res = if mono {
                        enc.push_mono_rgba_band(&buf, full_width, crop_x0, take_h)
                    } else {
                        enc.push_rgba_band(&buf, full_width, crop_x0, take_h)
                    };
                    drop(buf);
                    res.map_err(|e| CamError::Encode(e.to_string()))?;
                    let chunk = enc.take_scan_bytes();
                    if !chunk.is_empty() && io_tx.send(chunk).is_err() {
                        return Err(CamError::Encode("streamed jpg writer channel closed".into()));
                    }
                    Ok(enc)
                }) {
                    Ok(bh) => {
                        self.band_worker = Some(AsyncBandWorker {
                            tx: None,
                            recycle_rx: None,
                            handle: Some(bh),
                        });
                        return Ok(());
                    }
                    Err(_) => {
                        self.inner = enc_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                    }
                }
            }
        }
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| CamError::Encode("jpeg encoder missing".into()))?;
        if mono {
            inner
                .push_mono_rgba_band(slice, full_width, self.crop_x0, take_h)
                .map_err(|e| CamError::Encode(e.to_string()))?;
        } else {
            inner
                .push_rgba_band(slice, full_width, self.crop_x0, take_h)
                .map_err(|e| CamError::Encode(e.to_string()))?;
        }
        self.flush_chunk_to_sink()
    }

    /// Feeds one mapped GPU RGBA8 stripe `[stripe_y .. stripe_y + stripe_h)` directly into
    /// parallel DRI JPEG encoding, slicing `[crop_y0 .. crop_y0 + crop_h)` and `[crop_x0 .. crop_x0 + crop_w)` inline.
    pub fn push_gpu_rgba_stripe(
        &mut self,
        rgba: &[u8],
        full_width: u32,
        stripe_y: u32,
        stripe_h: u32,
    ) -> CamResult<()> {
        self.push_rgba_band_impl(rgba, full_width, stripe_y, stripe_h, false)
    }

    /// Feeds one strictly monochrome (`R == G == B`) mapped GPU RGBA8 stripe into compliant
    /// 3-component YCbCr JPEG while bypassing RGB->YCbCr conversion & Cb/Cr FDCT/quantization.
    pub fn push_mono_gpu_rgba_stripe(
        &mut self,
        rgba: &[u8],
        full_width: u32,
        stripe_y: u32,
        stripe_h: u32,
    ) -> CamResult<()> {
        self.push_rgba_band_impl(rgba, full_width, stripe_y, stripe_h, true)
    }

    /// Completes an attached async-file stream: closes `rawstock-jpg-enc` so its in-flight final stripe
    /// finishes and streams to `rawstock-jpg-io` concurrently while the caller thread runs parallel
    /// row-DRI GainMap encoding (never joining OS threads inside `rayon::join`, avoiding Rayon
    /// work-stealing stack-inversion deadlocks), appends the GainMap JPEG, and seek-back patches
    /// the fixed-width padded UltraHDR XMP + ISO + MPF markers in-place (0 full-file RAM buffer!).
    /// Returns `(total_bytes_written, gm_encode_and_tail_us, patch_and_flush_io_us)`.
    pub fn finish_streaming_file(
        mut self,
        ultrahdr: Option<(&[u8], u32, u32, u8, f32)>,
    ) -> CamResult<(u64, u64, u64)> {
        // Keep `sink` declared BEFORE `band_worker` so even on an unexpected unwind,
        // `band_worker` drops & joins `rawstock-jpg-enc` (dropping its `io_tx` clone) before `sink`
        // drops & joins `rawstock-jpg-io`.
        let mut sink = self
            .sink
            .take()
            .ok_or_else(|| CamError::InvalidArgument("no streaming file attached".into()))?;
        let t_enc = std::time::Instant::now();
        let inner_opt = self.inner.take();
        let mut band_worker = self.band_worker.take();

        // NEVER join `rawstock-jpg-enc` or `rawstock-jpg-io` inside `rayon::join`!
        // `rawstock-jpg-enc` dispatches parallel `into_par_iter()` chunks onto the global Rayon pool;
        // blocking a Rayon worker in `pthread_join(rawstock-jpg-enc)` triggers an AB-BA work-stealing
        // stack-inversion deadlock whenever that worker holds an unfinished `rawstock-jpg-enc` frame.
        // Closing `bw.tx` (or flushing the tail directly when `band_worker` is absent) lets the
        // background OS threads run concurrently while this non-Rayon caller thread encodes the
        // GainMap JPEG with every Rayon worker free.
        let mut send_err = false;
        let mut tail_err: Option<CamError> = None;

        if let Some(ref mut bw) = band_worker {
            drop(bw.tx.take());
        } else {
            let enc_res = inner_opt.ok_or_else(|| CamError::Encode("jpeg encoder missing".into()));
            tail_err = match enc_res.and_then(|inner| {
                inner
                    .finish_streaming_tail()
                    .map_err(|e| CamError::Encode(e.to_string()))
            }) {
                Ok(tail) => {
                    if let Some(tx) = sink.tx.take() {
                        if !tail.is_empty() && tx.send(tail).is_err() {
                            send_err = true;
                        }
                        drop(tx);
                    }
                    None
                }
                Err(e) => {
                    drop(sink.tx.take());
                    Some(e)
                }
            };
        }

        // Run GainMap JPEG encoding directly on the caller thread (outside `rayon::join`),
        // overlapping cleanly with `rawstock-jpg-enc` and `rawstock-jpg-io`.
        let gm_res: CamResult<Option<(Vec<u8>, f32)>> =
            if let Some((gm_bytes, gw, gh, gm_ch, max_stops)) = ultrahdr {
                encode_gainmap_jpeg_bytes(gm_bytes, gw, gh, gm_ch)
                    .map(|gm_jpeg| Some((gm_jpeg, max_stops)))
            } else {
                Ok(None)
            };

        if let Some(bw) = band_worker {
            let enc_res = bw.join_encoder();
            tail_err = match enc_res.and_then(|inner| {
                inner
                    .finish_streaming_tail()
                    .map_err(|e| CamError::Encode(e.to_string()))
            }) {
                Ok(tail) => {
                    if let Some(tx) = sink.tx.take() {
                        if !tail.is_empty() && tx.send(tail).is_err() {
                            send_err = true;
                        }
                        drop(tx);
                    }
                    None
                }
                Err(e) => {
                    drop(sink.tx.take());
                    Some(e)
                }
            };
        }

        let join_res = match sink.handle.take() {
            Some(h) => h
                .join()
                .unwrap_or_else(|_| Err("streamed jpg io thread panicked".into()))
                .map_err(CamError::Encode),
            None => Err(CamError::Encode("missing streamed jpg io thread".into())),
        };
        // Propagate the true worker I/O error first (so ENOSPC/EIO is never masked by send_err),
        // then band/tail encoding error, then fallback send error, then GainMap error.
        let (mut file, primary_len) = join_res?;
        if let Some(e) = tail_err {
            return Err(e);
        }
        if send_err {
            return Err(CamError::Encode("streamed jpg writer closed on tail".into()));
        }
        let gm_opt = gm_res?;
        let enc_us = t_enc.elapsed().as_micros() as u64;

        let t_io = std::time::Instant::now();
        let Some((gm_jpeg, max_boost_stops)) = gm_opt else {
            // SDR-only: placeholder (if any) was already seeded as a valid JPEG COM segment!
            return Ok((primary_len, enc_us, t_io.elapsed().as_micros() as u64));
        };
        if sink.reserved_uhdr_len == 0 {
            return Err(CamError::InvalidArgument(
                "UltraHDR requested on non-UltraHDR streaming file sink".into(),
            ));
        }

        let max_s = (max_boost_stops.max(0.5)) as f64;
        let mut metadata = GainMapMetadata::new();
        metadata.gain_map_max = [max_s; 3];
        metadata.gain_map_min = [0.0; 3];
        metadata.gamma = [1.0; 3];
        metadata.base_offset = [HDR_GAINMAP_OFFSET; 3];
        metadata.alternate_offset = [HDR_GAINMAP_OFFSET; 3];
        metadata.base_hdr_headroom = 0.0;
        metadata.alternate_hdr_headroom = max_s;
        metadata.use_base_color_space = true;
        metadata.backward_direction = false;

        let metadata_markers = build_gainmap_metadata_markers(&metadata, GainMapEncodingFormat::Both);
        let gm_ins = find_ultrahdr_insert_offset(&gm_jpeg);
        let extra_gm: usize = metadata_markers.iter().map(|m| m.len()).sum();
        let gainmap_total_len = gm_jpeg.len() + extra_gm;

        let primary_xmp = pad_primary_xmp_to_len(
            generate_primary_xmp(gainmap_total_len),
            sink.target_xml_len,
        )
        .ok_or_else(|| CamError::Encode("padded UltraHDR XMP overflowed reservation".into()))?;
        let primary_xmp_marker = create_xmp_app1_marker(&primary_xmp);
        let mpf_marker = create_mpf_header(
            primary_len as usize,
            gainmap_total_len,
            Some(sink.mpf_insert_pos),
        );
        if mpf_marker.len() != sink.mpf_est_len {
            return Err(CamError::Encode("streamed MPF header length mismatch".into()));
        }
        let patch_len = primary_xmp_marker.len() + sink.iso_version_marker.len() + mpf_marker.len();
        if patch_len != sink.reserved_uhdr_len {
            return Err(CamError::Encode(format!(
                "streamed UltraHDR patch length mismatch: {patch_len} != {}",
                sink.reserved_uhdr_len
            )));
        }

        let io_err = |e: std::io::Error| CamError::Encode(format!("streamed ultrahdr file write: {e}"));
        {
            let mut bw = std::io::BufWriter::with_capacity(256 * 1024, &mut file);
            bw.write_all(&gm_jpeg[..gm_ins]).map_err(io_err)?;
            for marker in &metadata_markers {
                bw.write_all(marker).map_err(io_err)?;
            }
            bw.write_all(&gm_jpeg[gm_ins..]).map_err(io_err)?;
            bw.flush().map_err(io_err)?;
        }
        let mut patch_buf = Vec::with_capacity(patch_len);
        patch_buf.extend_from_slice(&primary_xmp_marker);
        patch_buf.extend_from_slice(&sink.iso_version_marker);
        patch_buf.extend_from_slice(&mpf_marker);
        file.seek(SeekFrom::Start(sink.uhdr_patch_pos)).map_err(io_err)?;
        file.write_all(&patch_buf).map_err(io_err)?;
        file.seek(SeekFrom::End(0)).map_err(io_err)?;
        Ok((
            primary_len + gainmap_total_len as u64,
            enc_us,
            t_io.elapsed().as_micros() as u64,
        ))
    }

    /// Finishes as a standard SDR JPEG directly to `writer` (0 full-file copy!).
    pub fn finish_sdr_to_writer<W: std::io::Write>(mut self, writer: &mut W) -> CamResult<u64> {
        let inner = if let Some(bw) = self.band_worker.take() {
            bw.join_encoder()?
        } else {
            self.inner
                .take()
                .ok_or_else(|| CamError::Encode("jpeg encoder missing".into()))?
        };
        inner
            .finish_to_writer(writer)
            .map_err(|e| CamError::Encode(e.to_string()))
    }

    /// Finishes as an ISO 21496-1 + Adobe XMP UltraHDR JPEG directly to `writer` (0 full-file copy!).
    pub fn finish_ultrahdr_to_writer<W: std::io::Write>(
        mut self,
        writer: &mut W,
        gainmap_bytes: &[u8],
        gm_width: u32,
        gm_height: u32,
        gm_channels: u8,
        max_boost_stops: f32,
    ) -> CamResult<u64> {
        let band_worker = self.band_worker.take();
        let inner_opt = self.inner.take();
        let (split_res, gm_res) = if let Some(mut bw) = band_worker {
            // Never join `rawstock-jpg-enc` inside `rayon::join` (avoids Rayon work-stealing deadlock).
            drop(bw.tx.take());
            let gm_res = encode_gainmap_jpeg_bytes(gainmap_bytes, gm_width, gm_height, gm_channels);
            let split_res = bw
                .join_encoder()
                .and_then(|inner| inner.finish_split().map_err(|e| CamError::Encode(e.to_string())));
            (split_res, gm_res)
        } else {
            rayon::join(
                || -> CamResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
                    let inner = inner_opt
                        .ok_or_else(|| CamError::Encode("jpeg encoder missing".into()))?;
                    inner.finish_split().map_err(|e| CamError::Encode(e.to_string()))
                },
                || encode_gainmap_jpeg_bytes(gainmap_bytes, gm_width, gm_height, gm_channels),
            )
        };
        let (head, body, scan) = split_res?;
        let gm_jpeg = gm_res?;

        let max_s = (max_boost_stops.max(0.5)) as f64;
        let mut metadata = GainMapMetadata::new();
        metadata.gain_map_max = [max_s; 3];
        metadata.gain_map_min = [0.0; 3];
        metadata.gamma = [1.0; 3];
        metadata.base_offset = [HDR_GAINMAP_OFFSET; 3];
        metadata.alternate_offset = [HDR_GAINMAP_OFFSET; 3];
        metadata.base_hdr_headroom = 0.0;
        metadata.alternate_hdr_headroom = max_s;
        metadata.use_base_color_space = true;
        metadata.backward_direction = false;

        let metadata_markers = build_gainmap_metadata_markers(&metadata, GainMapEncodingFormat::Both);
        let gm_ins = find_ultrahdr_insert_offset(&gm_jpeg);
        let extra_gm: usize = metadata_markers.iter().map(|m| m.len()).sum();
        let gainmap_total_len = gm_jpeg.len() + extra_gm;

        let primary_xmp = generate_primary_xmp(gainmap_total_len);
        let primary_xmp_marker = create_xmp_app1_marker(&primary_xmp);
        let iso_version_marker = create_version_only_iso_app2();

        let base_sdr_len = head.len() + body.len() + scan.len();
        let mpf_insert_pos = head.len() + primary_xmp_marker.len() + iso_version_marker.len();
        let mpf_est_len = create_mpf_header(0, 0, Some(mpf_insert_pos)).len();
        let primary_with_mpf_len =
            base_sdr_len + primary_xmp_marker.len() + iso_version_marker.len() + mpf_est_len;
        let mpf_marker = create_mpf_header(
            primary_with_mpf_len,
            gainmap_total_len,
            Some(mpf_insert_pos),
        );
        if mpf_marker.len() != mpf_est_len {
            return Err(CamError::Encode("MPF header length mismatch".into()));
        }

        let io_err = |e: std::io::Error| CamError::Encode(format!("streamed ultrahdr write: {e}"));
        writer.write_all(&head).map_err(io_err)?;
        writer.write_all(&primary_xmp_marker).map_err(io_err)?;
        writer.write_all(&iso_version_marker).map_err(io_err)?;
        writer.write_all(&mpf_marker).map_err(io_err)?;
        writer.write_all(&body).map_err(io_err)?;
        writer.write_all(&scan).map_err(io_err)?;
        writer.write_all(&gm_jpeg[..gm_ins]).map_err(io_err)?;
        for marker in &metadata_markers {
            writer.write_all(marker).map_err(io_err)?;
        }
        writer.write_all(&gm_jpeg[gm_ins..]).map_err(io_err)?;
        Ok((primary_with_mpf_len + gainmap_total_len) as u64)
    }
}

/// Convenience wrapper for 1-channel UltraHDR JPEG.
pub fn encode_ultrahdr_jpeg(
    sdr_rgb8: &[u8],
    width: u16,
    height: u16,
    gainmap_luma: &[u8],
    gm_width: u16,
    gm_height: u16,
    max_boost_stops: f32,
    quality: u8,
    color_space: OutputColorSpace,
) -> CamResult<Vec<u8>> {
    encode_ultrahdr_jpeg_with_options(
        sdr_rgb8,
        width as u32,
        height as u32,
        gainmap_luma,
        gm_width as u32,
        gm_height as u32,
        1,
        max_boost_stops,
        quality,
        color_space,
        true,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::{CfaPattern, RawFormat};
    use cam_fixtures::default_radiometry;
    use ultrahdr_rs::Decoder;

    #[test]
    fn icc_v4_display_p3_contains_cprt_para_type3_and_valid_chad_wtpt() {
        let icc = build_display_p3_icc();
        assert_eq!(&icc[8..12], &[4, 0x30, 0, 0]);
        assert!(icc.windows(4).any(|w| w == b"cprt"), "missing mandatory ICC v4.3 cprt tag");
        assert!(icc.windows(4).any(|w| w == b"para"), "missing exact para TRC");
        assert!(icc.windows(4).any(|w| w == b"chad"), "missing Bradford chad tag");
        assert!(!icc.windows(4).any(|w| w == b"cicp"), "must not emit broken moxcms cicp tag");
        // Verify chad * D65 == D50 PCS white point and wtpt == D50!
        let tag_count = u32::from_be_bytes(icc[128..132].try_into().unwrap()) as usize;
        let read_s15f16 = |off: usize| -> f64 {
            i32::from_be_bytes(icc[off..off + 4].try_into().unwrap()) as f64 / 65536.0
        };
        let mut found_wtpt = false;
        let mut found_chad = false;
        for i in 0..tag_count {
            let base = 132 + i * 12;
            let sig = &icc[base..base + 4];
            let off = u32::from_be_bytes(icc[base + 4..base + 8].try_into().unwrap()) as usize;
            if sig == b"wtpt" {
                found_wtpt = true;
                assert!((read_s15f16(off + 8) - 0.964203).abs() < 1e-4);
                assert!((read_s15f16(off + 12) - 1.0).abs() < 1e-4);
                assert!((read_s15f16(off + 16) - 0.824905).abs() < 1e-4);
            } else if sig == b"chad" {
                found_chad = true;
                let mut m = [0.0f64; 9];
                for k in 0..9 {
                    m[k] = read_s15f16(off + 8 + k * 4);
                }
                let d65 = [0.95047, 1.0, 1.08883];
                let x = m[0] * d65[0] + m[1] * d65[1] + m[2] * d65[2];
                let y = m[3] * d65[0] + m[4] * d65[1] + m[5] * d65[2];
                let z = m[6] * d65[0] + m[7] * d65[1] + m[8] * d65[2];
                assert!((x - 0.9642).abs() < 1e-3, "bad chad*D65 X={x}");
                assert!((y - 1.0000).abs() < 1e-3, "bad chad*D65 Y={y}");
                assert!((z - 0.8249).abs() < 1e-3, "bad chad*D65 Z={z}");
            }
        }
        assert!(found_wtpt && found_chad);
    }

    #[test]
    fn ultrahdr_roundtrip_decode_luma_and_rgb_with_exif_and_exact_icc() {
        let (w, h) = (128u32, 128u32);
        let (gw, gh) = (32u32, 32u32);
        let sdr = vec![180u8; (w * h * 3) as usize];
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        rad.orientation = 6;
        rad.iso = 320;
        let expected_icc = build_display_p3_icc();

        for ch in [1u8, 3u8] {
            let gm = vec![128u8; (gw * gh * ch as u32) as usize];
            let uhdr = encode_ultrahdr_jpeg_with_options(
                &sdr, w, h, &gm, gw, gh, ch, 2.5, 95, OutputColorSpace::DisplayP3, true, Some(&rad),
            )
            .unwrap();
            // JFIF APP0 must stay immediately after SOI (offset 2), never displaced by MPF/XMP!
            assert_eq!(&uhdr[0..4], &[0xFF, 0xD8, 0xFF, 0xE0], "APP0 JFIF displaced from byte 2");
            let dec = Decoder::new(&uhdr).expect("ultrahdr-rs Decoder must parse output cleanly");
            assert!(dec.is_ultrahdr(), "not detected as UltraHDR for ch={ch}");
            let meta = dec.metadata().expect("metadata missing");
            assert!((meta.alternate_hdr_headroom - 2.5).abs() < 0.01);
            assert!(dec.gainmap_jpeg().is_some(), "missing gainmap JPEG");
            let primary = dec.primary_jpeg().expect("missing primary JPEG");
            // Ensure EXIF survived container assembly and sits before XMP
            let exif_pos = primary.windows(6).position(|s| s == b"Exif\0\0").expect("EXIF APP1 missing");
            let xmp_pos = primary.windows(4).position(|s| s == b"http").expect("XMP APP1 missing");
            assert!(exif_pos < xmp_pos, "EXIF must precede XMP");
            let embedded_icc = dec.icc_profile().expect("Display P3 ICC missing");
            assert_eq!(
                embedded_icc.as_slice(),
                expected_icc.as_slice(),
                "UltraHDR must embed our exact Display P3 ICC (never corrupt moxcms ICC!)"
            );
        }

        // Streaming non-HDR JPEG must match Vec wrapper byte-for-byte and carry EXIF 2.31 OffsetTime.
        let vec_jpg = encode_jpeg_with_options(
            &sdr, w, h, 95, OutputColorSpace::DisplayP3, true, Some(&rad), true,
        ).unwrap();
        assert!(vec_jpg.windows(6).any(|s| s == b"+08:00"), "missing EXIF OffsetTime +08:00 in JPEG");
        let mut stream_jpg = Vec::new();
        let n_jpg = encode_jpeg_to_writer(
            &mut stream_jpg, &sdr, w, h, 95, OutputColorSpace::DisplayP3, true, Some(&rad), true,
        ).unwrap();
        assert_eq!(n_jpg as usize, stream_jpg.len());
        assert_eq!(stream_jpg, vec_jpg);
    }

    #[test]
    fn streamed_dri_jpeg_and_ultrahdr_roundtrip_exact_across_444_420_and_crop() {
        let fw = 128u32;
        let fh = 96u32;
        let mut rgba = vec![0u8; (fw * fh * 4) as usize];
        for y in 0..fh {
            for x in 0..fw {
                let i = ((y * fw + x) * 4) as usize;
                rgba[i] = ((x * 2) % 256) as u8;
                rgba[i + 1] = ((y * 3) % 256) as u8;
                rgba[i + 2] = (((x + y) * 2) % 256) as u8;
                rgba[i + 3] = 255;
            }
        }
        let rad = default_radiometry(fw, fh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        for &sub444 in &[true, false] {
            for &(cx0, cy0, cw, ch) in &[(0u32, 0u32, fw, fh), (16u32, 12u32, 92u32, 68u32)] {
                let mut enc = StreamedJpegBandEncoder::new(
                    fw, fh, cx0, cy0, cw, ch, if sub444 { 98 } else { 95 },
                    OutputColorSpace::DisplayP3, sub444, Some(&rad), true,
                ).unwrap();
                // Push uneven non-MCU-aligned stripes (19, 29, 23, 25 = 96) to stress carry_rgb!
                let mut y = 0u32;
                for &sh in &[19u32, 29u32, 23u32, 25u32] {
                    let row_b = fw as usize * 4;
                    enc.push_gpu_rgba_stripe(
                        &rgba[y as usize * row_b..(y + sh) as usize * row_b],
                        fw, y, sh,
                    ).unwrap();
                    y += sh;
                }
                let gw = cw.div_ceil(4);
                let gh = ch.div_ceil(4);
                let gm = vec![140u8; (gw * gh * 3) as usize];
                let mut uhdr = Vec::new();
                let written = enc.finish_ultrahdr_to_writer(&mut uhdr, &gm, gw, gh, 3, 3.5).unwrap();
                assert_eq!(written as usize, uhdr.len());
                let dec = Decoder::new(&uhdr).expect("ultrahdr-rs Decoder failed on streamed DRI JPEG");
                assert!(dec.is_ultrahdr());
                let primary = dec.primary_jpeg().expect("missing primary");
                let rgb_dec = jpeg_rusturbo::decode::decode(primary, jpeg_rusturbo::PixelFormat::Rgb)
                    .expect("DRI JPEG decode failed");
                assert_eq!(rgb_dec.len(), (cw * ch * 3) as usize);
                // Compare against reference non-streamed JpegEncoder with matching DRI (0 LSB exact match!)
                let mut ref_rgb = Vec::with_capacity((cw * ch * 3) as usize);
                for py in 0..ch {
                    for px in 0..cw {
                        let si = (((cy0 + py) * fw + (cx0 + px)) * 4) as usize;
                        ref_rgb.extend_from_slice(&rgba[si..si + 3]);
                    }
                }
                let mut ref_jpg = Vec::new();
                let mut ref_enc = JpegEncoder::new_with_quality(&mut ref_jpg, if sub444 { 98 } else { 95 });
                ref_enc.set_subsampling(if sub444 { ChromaSubsampling::Yuv444 } else { ChromaSubsampling::Yuv420 });
                let mcu_w = if sub444 { 8u32 } else { 16u32 };
                ref_enc.set_restart_interval(cw.div_ceil(mcu_w) as u16);
                ref_enc.encode_rgb(&ref_rgb, cw, ch).unwrap();
                let ref_dec = jpeg_rusturbo::decode::decode(&ref_jpg, jpeg_rusturbo::PixelFormat::Rgb).unwrap();
                assert_eq!(
                    rgb_dec, ref_dec,
                    "streamed DRI JPEG must decode BIT-EXACT to reference JpegEncoder (sub444={sub444}, crop={cw}x{ch})"
                );
            }
        }
    }

    #[test]
    fn v160_streamed_rgba_444_aligned_fast_path_and_ff_swar_bit_exact() {
        // Exercises direct RGBA8 4:4:4 zero-copy fast path (`carry_h == 0`, 2-MCU NEON pair)
        // AND SWAR 4-byte 0xFF Huffman stuffing across odd crop dims and extreme contrast edges.
        let fw = 144u32;
        let fh = 80u32;
        let mut rgba = vec![0u8; (fw * fh * 4) as usize];
        for y in 0..fh {
            for x in 0..fw {
                let i = ((y * fw + x) * 4) as usize;
                let hi = ((x ^ y) & 1) == 0;
                rgba[i] = if hi { 255 } else { ((x * 7) % 256) as u8 };
                rgba[i + 1] = if (x & 3) == 0 { 255 } else { ((y * 11) % 256) as u8 };
                rgba[i + 2] = if (y & 2) == 0 { 0 } else { 255 };
                rgba[i + 3] = 255;
            }
        }
        let rad = default_radiometry(fw, fh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        for &(cx0, cy0, cw, ch) in &[(0u32, 0u32, fw, fh), (6u32, 0u32, 133u32, 73u32)] {
            let mut enc = StreamedJpegBandEncoder::new(
                fw, fh, cx0, cy0, cw, ch, 98,
                OutputColorSpace::DisplayP3, true, Some(&rad), true,
            ).unwrap();
            // Push MCU-aligned (16-row) bands so carry_h == 0 zero-copy RGBA8 4:4:4 fast path fires!
            let mut y = 0u32;
            while y < fh {
                let sh = (fh - y).min(16);
                let row_b = fw as usize * 4;
                enc.push_gpu_rgba_stripe(
                    &rgba[y as usize * row_b..(y + sh) as usize * row_b],
                    fw, y, sh,
                ).unwrap();
                y += sh;
            }
            let mut streamed = Vec::new();
            enc.finish_sdr_to_writer(&mut streamed).unwrap();
            let got_rgb = jpeg_rusturbo::decode::decode(&streamed, jpeg_rusturbo::PixelFormat::Rgb)
                .expect("4:4:4 fast-path JPEG decode failed");

            let mut ref_rgb = Vec::with_capacity((cw * ch * 3) as usize);
            for py in 0..ch {
                for px in 0..cw {
                    let si = (((cy0 + py) * fw + (cx0 + px)) * 4) as usize;
                    ref_rgb.extend_from_slice(&rgba[si..si + 3]);
                }
            }
            let mut ref_jpg = Vec::new();
            let mut ref_enc = JpegEncoder::new_with_quality(&mut ref_jpg, 98);
            ref_enc.set_subsampling(ChromaSubsampling::Yuv444);
            ref_enc.set_restart_interval(cw.div_ceil(8) as u16);
            ref_enc.encode_rgb(&ref_rgb, cw, ch).unwrap();
            let ref_dec = jpeg_rusturbo::decode::decode(&ref_jpg, jpeg_rusturbo::PixelFormat::Rgb).unwrap();
            assert_eq!(
                got_rgb, ref_dec,
                "4:4:4 direct RGBA8 fast path + SWAR bit writer must match reference BIT-EXACT ({cw}x{ch})"
            );
        }
    }

    #[test]
    fn v190_async_seek_back_streaming_file_ultrahdr_and_sdr_fallback_roundtrip() {
        let fw = 128u32;
        let fh = 96u32;
        let mut rgba = vec![0u8; (fw * fh * 4) as usize];
        for y in 0..fh {
            for x in 0..fw {
                let i = ((y * fw + x) * 4) as usize;
                let v = (((x * 5 + y * 3) % 240) + 8) as u8;
                rgba[i] = v;
                rgba[i + 1] = v;
                rgba[i + 2] = v;
                rgba[i + 3] = 255;
            }
        }
        let rad = default_radiometry(fw, fh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let tmp_dir = std::env::temp_dir();

        // 1. UltraHDR seek-back padded-XMP roundtrip (3-ch RGB, 4-ch direct RGBA 2-MCU NEON, & 1-ch Mono parallel DRI GainMap!)
        for (tag, mono, gm_ch) in [
            ("color_rgb_gm", false, 3u8),
            ("color_rgba_direct_gm", false, 4u8),
            ("mono_luma_gm", true, 1u8),
        ] {
            let p = tmp_dir.join(format!("rawstock_stream_{tag}_{}.jpg", std::process::id()));
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&p)
                .unwrap();
            let mut enc = StreamedJpegBandEncoder::new(
                fw, fh, 0, 0, fw, fh, 98, OutputColorSpace::DisplayP3, true, Some(&rad), true,
            )
            .unwrap();
            enc.try_attach_streaming_file(f, true).expect("attach seekable temp file");
            let row_b = fw as usize * 4;
            for sy in (0..fh).step_by(32) {
                let sh = (fh - sy).min(32);
                let sl = &rgba[sy as usize * row_b..(sy + sh) as usize * row_b];
                if mono {
                    enc.push_mono_gpu_rgba_stripe(sl, fw, sy, sh).unwrap();
                } else {
                    enc.push_gpu_rgba_stripe(sl, fw, sy, sh).unwrap();
                }
            }
            let gw = 32u32;
            let gh = 32u32; // >= 32 exercises parallel row-DRI on both 1-ch and 3-ch GainMap!
            let gm = vec![150u8; (gw * gh * gm_ch as u32) as usize];
            let (written, _enc_us, _io_us) = enc
                .finish_streaming_file(Some((&gm, gw, gh, gm_ch, 2.8)))
                .unwrap();
            let bytes = std::fs::read(&p).unwrap();
            let _ = std::fs::remove_file(&p);
            assert_eq!(written as usize, bytes.len(), "{tag}: written count mismatch");
            let dec = Decoder::new(&bytes).expect("ultrahdr-rs Decoder failed on seek-back streamed UltraHDR");
            assert!(dec.is_ultrahdr(), "{tag}: expected valid UltraHDR");
            let meta = dec.metadata().expect("metadata");
            assert!((meta.alternate_hdr_headroom - 2.8).abs() < 0.05);
            let primary = dec.primary_jpeg().expect("primary");
            let decoded = jpeg_rusturbo::decode::decode(primary, jpeg_rusturbo::PixelFormat::Rgb).unwrap();
            assert_eq!(decoded.len(), (fw * fh * 3) as usize);
        }

        // 2. SDR fallback when UltraHDR placeholder was pre-reserved (must remain valid SDR JPEG, is_ultrahdr=false!)
        let p_sdr = tmp_dir.join(format!("rawstock_stream_sdr_fb_{}.jpg", std::process::id()));
        let f_sdr = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&p_sdr)
            .unwrap();
        let mut enc_sdr = StreamedJpegBandEncoder::new(
            fw, fh, 0, 0, fw, fh, 95, OutputColorSpace::DisplayP3, true, Some(&rad), true,
        )
        .unwrap();
        enc_sdr.try_attach_streaming_file(f_sdr, true).expect("attach sdr fallback file");
        enc_sdr.push_gpu_rgba_stripe(&rgba, fw, 0, fh).unwrap();
        let (written_sdr, _, _) = enc_sdr.finish_streaming_file(None).unwrap();
        let sdr_bytes = std::fs::read(&p_sdr).unwrap();
        let _ = std::fs::remove_file(&p_sdr);
        assert_eq!(written_sdr as usize, sdr_bytes.len());
        let dec_sdr = Decoder::new(&sdr_bytes).expect("Decoder on COM-padded SDR");
        assert!(!dec_sdr.is_ultrahdr(), "SDR fallback with COM padding must NOT report is_ultrahdr");
        let rgb_sdr = jpeg_rusturbo::decode::decode(&sdr_bytes, jpeg_rusturbo::PixelFormat::Rgb).unwrap();
        assert_eq!(rgb_sdr.len(), (fw * fh * 3) as usize);
    }

    #[test]
    fn v201_async_band_worker_no_rayon_stack_inversion_deadlock() {
        // Multi-chunk stripes (sh=256 => 32 MCU rows => 8 Rayon chunks >= 2) force `rawstock-jpg-enc`
        // into parallel `into_par_iter()` on the global Rayon pool right as `finish_streaming_file`
        // starts GainMap encoding. Prior to v2.0.1, joining `rawstock-jpg-enc` inside `rayon::join`
        // triggered an AB-BA work-stealing stack-inversion deadlock, especially on Mono Pro (1-ch GM).
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        std::thread::spawn(move || {
            let run = (|| -> Result<(), String> {
                let fw = 2048u32;
                let fh = 512u32;
                let sh = 256u32;
                let row_b = fw as usize * 4;
                let mut stripe = vec![0u8; sh as usize * row_b];
                for y in 0..sh {
                    for x in 0..fw {
                        let i = y as usize * row_b + x as usize * 4;
                        let v = (((x * 3 + y * 7) % 240) + 8) as u8;
                        stripe[i] = v;
                        stripe[i + 1] = v;
                        stripe[i + 2] = v;
                        stripe[i + 3] = 255;
                    }
                }
                let gw = 512u32;
                let gh = 128u32;
                let gm_luma = vec![144u8; (gw * gh) as usize];
                let gm_rgba = vec![144u8; (gw * gh * 4) as usize];
                let rad = default_radiometry(fw, fh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
                let tmp_dir = std::env::temp_dir();

                for iter in 0..24u32 {
                    let mono = (iter % 2) == 0;
                    let p = tmp_dir.join(format!(
                        "rawstock_deadlock_reg_{}_{}.jpg",
                        std::process::id(),
                        iter
                    ));
                    let f = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(&p)
                        .map_err(|e| format!("open temp: {e}"))?;
                    let mut enc = StreamedJpegBandEncoder::new(
                        fw,
                        fh,
                        0,
                        0,
                        fw,
                        fh,
                        95,
                        OutputColorSpace::DisplayP3,
                        true,
                        Some(&rad),
                        true,
                    )
                    .map_err(|e| format!("new enc: {e}"))?;
                    enc.try_attach_streaming_file(f, true)
                        .map_err(|_| "attach streaming file failed".to_string())?;
                    for sy in (0..fh).step_by(sh as usize) {
                        if mono {
                            enc.push_mono_gpu_rgba_stripe(&stripe, fw, sy, sh)
                                .map_err(|e| format!("push mono: {e}"))?;
                        } else {
                            enc.push_gpu_rgba_stripe(&stripe, fw, sy, sh)
                                .map_err(|e| format!("push color: {e}"))?;
                        }
                    }
                    let uhdr_arg = if iter == 23 {
                        None
                    } else if mono {
                        Some((gm_luma.as_slice(), gw, gh, 1u8, 2.5f32))
                    } else {
                        Some((gm_rgba.as_slice(), gw, gh, 4u8, 2.5f32))
                    };
                    let (written, _, _) = enc
                        .finish_streaming_file(uhdr_arg)
                        .map_err(|e| format!("finish iter {iter}: {e}"))?;
                    if iter >= 21 {
                        let bytes = std::fs::read(&p).map_err(|e| format!("read: {e}"))?;
                        if written as usize != bytes.len() {
                            return Err(format!("iter {iter}: len mismatch {written} != {}", bytes.len()));
                        }
                        let dec = Decoder::new(&bytes).map_err(|e| format!("decode iter {iter}: {e}"))?;
                        let want_uhdr = uhdr_arg.is_some();
                        if dec.is_ultrahdr() != want_uhdr {
                            return Err(format!("iter {iter}: is_ultrahdr mismatch"));
                        }
                    }
                    let _ = std::fs::remove_file(&p);
                }
                Ok(())
            })();
            let _ = done_tx.send(run);
        });
        match done_rx.recv_timeout(std::time::Duration::from_secs(20)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => panic!("v2.0.1 async band worker regression failed: {e}"),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                panic!("DEADLOCK DETECTED: AsyncBandWorker + Rayon finish_streaming_file timed out after 20s")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("v2.0.1 regression worker thread panicked unexpectedly")
            }
        }
    }
}
