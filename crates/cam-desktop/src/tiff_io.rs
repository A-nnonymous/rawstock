#![forbid(unsafe_code)]
//! Pure-Rust `#![forbid(unsafe_code)]` 16-bit Unsigned & 32-bit IEEE Float RGB TIFF reader/writer.
//!
//! Supports:
//! - Little-Endian (`II`) and Big-Endian (`MM`) TIFFs exported from Lightroom Classic & Capture One.
//! - Uncompressed (`Compression = 1`) and Deflate/ZIP (`Compression = 8` / `32946`), including
//!   TIFF horizontal differencing (`Predictor = 2`) for 16-bit unsigned streams.
//! - 16-bit unsigned integer (`SampleFormat = 1`, `BitsPerSample = 16`) and 32-bit IEEE float
//!   (`SampleFormat = 3`, `BitsPerSample = 32` — preserves full `+6 EV` scene-linear HDR highlights!).
//! - Embedded ICC Profile tag (`34675`) inspection for automatic input space/transfer detection,
//!   and exact ICC v4.3 embedding on output via `cam_colorimetry::build_icc_v4_profile`.

use cam_colorimetry::{build_icc_v4_profile, icc_colorants_s15f16, GamutSpace};

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_IMAGE_DESCRIPTION: u16 = 270;
const TAG_MAKE: u16 = 271;
const TAG_MODEL: u16 = 272;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_ORIENTATION: u16 = 274;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_X_RESOLUTION: u16 = 282;
const TAG_Y_RESOLUTION: u16 = 283;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_RESOLUTION_UNIT: u16 = 296;
const TAG_SOFTWARE: u16 = 305;
const TAG_DATE_TIME: u16 = 306;
const TAG_ARTIST: u16 = 315;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_XMP: u16 = 700;
const TAG_COPYRIGHT: u16 = 33432;
const TAG_IPTC: u16 = 33723;
const TAG_EXIF_IFD: u16 = 34665;
const TAG_ICC_PROFILE: u16 = 34675;
const TAG_GPS_IFD: u16 = 34853;
const EXIF_TAG_MAKER_NOTE: u16 = 37500;
const EXIF_TAG_INTEROP_IFD: u16 = 40965;

const PRESERVED_TOP_TAGS: &[u16] = &[
    TAG_IMAGE_DESCRIPTION,
    TAG_MAKE,
    TAG_MODEL,
    TAG_ORIENTATION,
    TAG_X_RESOLUTION,
    TAG_Y_RESOLUTION,
    TAG_RESOLUTION_UNIT,
    TAG_SOFTWARE,
    TAG_DATE_TIME,
    TAG_ARTIST,
    TAG_XMP,
    TAG_COPYRIGHT,
    TAG_IPTC,
];

/// Endian-normalized (`II` little-endian) raw TIFF tag preserved across develop / edit-in-place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiffRawTag {
    pub tag: u16,
    pub typ: u16,
    pub count: u32,
    pub payload: Vec<u8>,
}

/// Preserved photographic metadata (XMP, EXIF sub-IFD, GPS sub-IFD, IPTC, Orientation, DPI).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TiffMetadata {
    pub top_tags: Vec<TiffRawTag>,
    pub exif_tags: Vec<TiffRawTag>,
    pub gps_tags: Vec<TiffRawTag>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiffColorSpace {
    ProPhoto,
    DisplayP3,
    Rec2020,
    Srgb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiffTransfer {
    Linear,
    Srgb,
    ProPhoto18,
}

#[derive(Debug, Clone)]
pub struct TiffImage {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub is_float: bool,
    /// Interleaved RGB `f32` (`[0, 1]` for 16-bit integer TIFFs, unbounded scene-linear for 32-bit float).
    pub rgb: Vec<[f32; 3]>,
    pub embedded_icc: Option<Vec<u8>>,
    pub metadata: TiffMetadata,
}

impl TiffImage {
    /// Heuristically detects `(TiffColorSpace, TiffTransfer)` from the embedded ICC profile tag
    /// (falling back to ProPhoto / Linear for 32-bit float or Display P3 / sRGB for 16-bit).
    pub fn detect_color_encoding(&self) -> (TiffColorSpace, TiffTransfer) {
        if let Some(icc) = &self.embedded_icc {
            // Strip NUL bytes so both ICC v2 ASCII `desc` and ICC v4 UTF-16BE `mluc` match cleanly!
            let stripped: Vec<u8> = icc.iter().copied().filter(|&b| b != 0).collect();
            let ascii = String::from_utf8_lossy(&stripped).to_ascii_lowercase();
            let space = if ascii.contains("prophoto") || ascii.contains("romm") {
                TiffColorSpace::ProPhoto
            } else if ascii.contains("display p3") || ascii.contains("dci-p3") || ascii.contains("p3") {
                TiffColorSpace::DisplayP3
            } else if ascii.contains("2020") {
                TiffColorSpace::Rec2020
            } else if ascii.contains("srgb") {
                TiffColorSpace::Srgb
            } else if self.is_float {
                TiffColorSpace::ProPhoto
            } else {
                TiffColorSpace::DisplayP3
            };
            let transfer = if self.is_float || ascii.contains("linear") {
                TiffTransfer::Linear
            } else if space == TiffColorSpace::ProPhoto && !ascii.contains("srgb") {
                TiffTransfer::ProPhoto18
            } else {
                TiffTransfer::Srgb
            };
            return (space, transfer);
        }
        if self.is_float {
            (TiffColorSpace::ProPhoto, TiffTransfer::Linear)
        } else {
            (TiffColorSpace::DisplayP3, TiffTransfer::Srgb)
        }
    }
}

fn rd16(b: &[u8], off: usize, le: bool) -> Result<u16, String> {
    let s: [u8; 2] = b
        .get(off..off + 2)
        .ok_or_else(|| "TIFF EOF reading u16".to_string())?
        .try_into()
        .unwrap();
    Ok(if le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
}

fn rd32(b: &[u8], off: usize, le: bool) -> Result<u32, String> {
    let s: [u8; 4] = b
        .get(off..off + 4)
        .ok_or_else(|| "TIFF EOF reading u32".to_string())?
        .try_into()
        .unwrap();
    Ok(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
}

fn read_u32_array(b: &[u8], typ: u16, count: usize, val_off: usize, le: bool) -> Result<Vec<u32>, String> {
    let elem_sz = match typ {
        3 => 2usize,
        4 => 4usize,
        _ => return Err(format!("unsupported TIFF integer array type {typ}")),
    };
    let total_bytes = count * elem_sz;
    let base = if total_bytes <= 4 {
        val_off
    } else {
        rd32(b, val_off, le)? as usize
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let v = if typ == 3 {
            rd16(b, base + i * 2, le)? as u32
        } else {
            rd32(b, base + i * 4, le)?
        };
        out.push(v);
    }
    Ok(out)
}

fn tiff_type_elem_size(typ: u16) -> Option<usize> {
    match typ {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 => Some(4),
        5 | 10 | 12 => Some(8),
        _ => None,
    }
}

fn read_normalized_raw_tag(
    b: &[u8],
    tag: u16,
    typ: u16,
    count: usize,
    val_off: usize,
    le: bool,
) -> Option<TiffRawTag> {
    let elem_sz = tiff_type_elem_size(typ)?;
    let total_bytes = count.checked_mul(elem_sz)?;
    if total_bytes == 0 || total_bytes > 16 * 1024 * 1024 {
        return None;
    }
    let base = if total_bytes <= 4 {
        val_off
    } else {
        rd32(b, val_off, le).ok()? as usize
    };
    let end = base.checked_add(total_bytes)?;
    let slice = b.get(base..end)?;
    let mut payload = slice.to_vec();
    if !le {
        match typ {
            3 | 8 => {
                for ch in payload.chunks_exact_mut(2) {
                    ch.reverse();
                }
            }
            4 | 9 | 11 => {
                for ch in payload.chunks_exact_mut(4) {
                    ch.reverse();
                }
            }
            5 | 10 => {
                for ch in payload.chunks_exact_mut(8) {
                    ch[0..4].reverse();
                    ch[4..8].reverse();
                }
            }
            12 => {
                for ch in payload.chunks_exact_mut(8) {
                    ch.reverse();
                }
            }
            _ => {}
        }
    }
    Some(TiffRawTag {
        tag,
        typ,
        count: count as u32,
        payload,
    })
}

fn read_sub_ifd_tags(b: &[u8], ifd_off: usize, le: bool, skip_tags: &[u16]) -> Vec<TiffRawTag> {
    let Ok(n_entries) = rd16(b, ifd_off, le) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..(n_entries as usize) {
        let e = ifd_off + 2 + i * 12;
        let Ok(tag) = rd16(b, e, le) else {
            break;
        };
        if skip_tags.contains(&tag) {
            continue;
        }
        let Ok(typ) = rd16(b, e + 2, le) else {
            break;
        };
        let Ok(count) = rd32(b, e + 4, le) else {
            break;
        };
        if let Some(raw) = read_normalized_raw_tag(b, tag, typ, count as usize, e + 8, le) {
            out.push(raw);
        }
    }
    out.sort_by_key(|t| t.tag);
    out
}

/// Decodes TIFF 6.0 LZW (`Compression = 5`, MSB-first, early-change 9..=12-bit codes).
fn decode_tiff_lzw(input: &[u8]) -> Result<Vec<u8>, String> {
    const CLEAR: u16 = 256;
    const EOI: u16 = 257;
    const MAX_TABLE: usize = 4096;

    let mut bit_pos: usize = 0;
    let total_bits = input.len().saturating_mul(8);
    let read_code = |bit_pos: &mut usize, width: u32| -> Option<u16> {
        let w = width as usize;
        if *bit_pos + w > total_bits {
            return None;
        }
        let mut val: u32 = 0;
        for _ in 0..w {
            let byte = input[*bit_pos >> 3];
            let bit = 7 - (*bit_pos & 7);
            val = (val << 1) | (((byte >> bit) & 1) as u32);
            *bit_pos += 1;
        }
        Some(val as u16)
    };

    let mut prefix = [0u16; MAX_TABLE];
    let mut suffix = [0u8; MAX_TABLE];
    let mut first_byte = [0u8; MAX_TABLE];
    for i in 0..256u16 {
        suffix[i as usize] = i as u8;
        first_byte[i as usize] = i as u8;
    }

    let mut next_code: usize = 258;
    let mut code_bits: u32 = 9;
    let mut old_code: Option<u16> = None;
    let mut out = Vec::with_capacity(input.len().saturating_mul(2));
    let mut stack = Vec::with_capacity(1024);

    while let Some(code) = read_code(&mut bit_pos, code_bits) {
        if code == EOI {
            break;
        }
        if code == CLEAR {
            next_code = 258;
            code_bits = 9;
            old_code = None;
            continue;
        }
        let c = code as usize;
        if old_code.is_none() {
            if c >= 256 {
                return Err(format!("TIFF LZW initial code {c} out of literal range"));
            }
            out.push(c as u8);
            old_code = Some(code);
            continue;
        }
        let prev = old_code.unwrap() as usize;
        stack.clear();
        let entry_first = if c < next_code {
            let mut cur = c;
            while cur >= 258 {
                stack.push(suffix[cur]);
                cur = prefix[cur] as usize;
                if stack.len() > MAX_TABLE {
                    return Err("TIFF LZW dictionary cycle".into());
                }
            }
            stack.push(cur as u8);
            first_byte[c]
        } else if c == next_code {
            let k = first_byte[prev];
            stack.push(k);
            let mut cur = prev;
            while cur >= 258 {
                stack.push(suffix[cur]);
                cur = prefix[cur] as usize;
                if stack.len() > MAX_TABLE {
                    return Err("TIFF LZW dictionary cycle".into());
                }
            }
            stack.push(cur as u8);
            k
        } else {
            return Err(format!("TIFF LZW invalid code {c} >= next_code {next_code}"));
        };

        for &b in stack.iter().rev() {
            out.push(b);
        }

        if next_code < MAX_TABLE {
            prefix[next_code] = prev as u16;
            suffix[next_code] = entry_first;
            first_byte[next_code] = first_byte[prev];
            next_code += 1;
            // TIFF 6.0 early-change bit-width promotion
            if (next_code == 511 || next_code == 1023 || next_code == 2047) && code_bits < 12 {
                code_bits += 1;
            }
        }
        old_code = Some(code);
    }
    Ok(out)
}

/// Decodes a 16-bit unsigned or 32-bit float RGB TIFF (Chunky PlanarConfig=1).
pub fn read_tiff(bytes: &[u8]) -> Result<TiffImage, String> {
    if bytes.len() < 8 {
        return Err("file too short to be TIFF".into());
    }
    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err("invalid TIFF byte-order header".into()),
    };
    let magic = rd16(bytes, 2, le)?;
    if magic != 42 {
        return Err(format!("unsupported TIFF magic {magic} (BigTIFF not yet supported)"));
    }
    let ifd_off = rd32(bytes, 4, le)? as usize;
    let n_entries = rd16(bytes, ifd_off, le)? as usize;

    let mut width = 0u32;
    let mut height = 0u32;
    let mut bps = 16u16;
    let mut compression = 1u16;
    let mut photometric = 2u16;
    let mut spp = 3u16;
    let mut rows_per_strip = u32::MAX;
    let mut planar = 1u16;
    let mut predictor = 1u16;
    let mut sample_format = 1u16;
    let mut strip_offsets: Vec<u32> = Vec::new();
    let mut strip_counts: Vec<u32> = Vec::new();
    let mut tile_width: u32 = 0;
    let mut tile_length: u32 = 0;
    let mut tile_offsets: Vec<u32> = Vec::new();
    let mut tile_counts: Vec<u32> = Vec::new();
    let mut embedded_icc: Option<Vec<u8>> = None;
    let mut metadata = TiffMetadata::default();

    for i in 0..n_entries {
        let e = ifd_off + 2 + i * 12;
        let tag = rd16(bytes, e, le)?;
        let typ = rd16(bytes, e + 2, le)?;
        let count = rd32(bytes, e + 4, le)? as usize;
        let val_off = e + 8;

        match tag {
            TAG_IMAGE_WIDTH => width = read_u32_array(bytes, typ, 1, val_off, le)?[0],
            TAG_IMAGE_LENGTH => height = read_u32_array(bytes, typ, 1, val_off, le)?[0],
            TAG_BITS_PER_SAMPLE => bps = read_u32_array(bytes, typ, count.min(4), val_off, le)?[0] as u16,
            TAG_COMPRESSION => compression = read_u32_array(bytes, typ, 1, val_off, le)?[0] as u16,
            TAG_PHOTOMETRIC => photometric = read_u32_array(bytes, typ, 1, val_off, le)?[0] as u16,
            TAG_SAMPLES_PER_PIXEL => spp = read_u32_array(bytes, typ, 1, val_off, le)?[0] as u16,
            TAG_ROWS_PER_STRIP => rows_per_strip = read_u32_array(bytes, typ, 1, val_off, le)?[0],
            TAG_PLANAR_CONFIG => planar = read_u32_array(bytes, typ, 1, val_off, le)?[0] as u16,
            TAG_PREDICTOR => predictor = read_u32_array(bytes, typ, 1, val_off, le)?[0] as u16,
            TAG_SAMPLE_FORMAT => sample_format = read_u32_array(bytes, typ, count.min(4), val_off, le)?[0] as u16,
            TAG_STRIP_OFFSETS => strip_offsets = read_u32_array(bytes, typ, count, val_off, le)?,
            TAG_STRIP_BYTE_COUNTS => strip_counts = read_u32_array(bytes, typ, count, val_off, le)?,
            TAG_TILE_WIDTH => tile_width = read_u32_array(bytes, typ, 1, val_off, le)?[0],
            TAG_TILE_LENGTH => tile_length = read_u32_array(bytes, typ, 1, val_off, le)?[0],
            TAG_TILE_OFFSETS => tile_offsets = read_u32_array(bytes, typ, count, val_off, le)?,
            TAG_TILE_BYTE_COUNTS => tile_counts = read_u32_array(bytes, typ, count, val_off, le)?,
            TAG_ICC_PROFILE => {
                if count > 0 {
                    let off = if count <= 4 { val_off } else { rd32(bytes, val_off, le)? as usize };
                    let slice = bytes
                        .get(off..off + count)
                        .ok_or_else(|| "ICC profile tag out of bounds".to_string())?;
                    embedded_icc = Some(slice.to_vec());
                }
            }
            TAG_EXIF_IFD => {
                if let Ok(arr) = read_u32_array(bytes, typ, 1, val_off, le) {
                    metadata.exif_tags = read_sub_ifd_tags(
                        bytes,
                        arr[0] as usize,
                        le,
                        &[EXIF_TAG_MAKER_NOTE, EXIF_TAG_INTEROP_IFD],
                    );
                }
            }
            TAG_GPS_IFD => {
                if let Ok(arr) = read_u32_array(bytes, typ, 1, val_off, le) {
                    metadata.gps_tags = read_sub_ifd_tags(bytes, arr[0] as usize, le, &[]);
                }
            }
            other if PRESERVED_TOP_TAGS.contains(&other) => {
                if let Some(raw) = read_normalized_raw_tag(bytes, tag, typ, count, val_off, le) {
                    metadata.top_tags.push(raw);
                }
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 {
        return Err("TIFF has zero dimensions".into());
    }
    if photometric != 2 || spp != 3 || planar != 1 {
        return Err(format!(
            "unsupported TIFF pixel layout: photometric={photometric} spp={spp} planar={planar} (need chunky RGB)"
        ));
    }
    let is_float = sample_format == 3;
    if !((!is_float && bps == 16) || (is_float && bps == 32)) {
        return Err(format!(
            "unsupported TIFF bit depth / sample format: bps={bps} sample_format={sample_format} (need 16-bit uint or 32-bit float)"
        ));
    }
    let is_tiled = !tile_offsets.is_empty() || tile_width > 0 || tile_length > 0;
    let n_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "TIFF dimensions overflow usize".to_string())?;

    let decode_block = |raw_block: &[u8]| -> Result<Vec<u8>, String> {
        match compression {
            1 => Ok(raw_block.to_vec()),
            5 => decode_tiff_lzw(raw_block),
            8 | 32946 => miniz_oxide::inflate::decompress_to_vec_zlib(raw_block)
                .map_err(|e| format!("TIFF deflate inflate failed: {e:?}")),
            other => Err(format!("unsupported TIFF compression={other}")),
        }
    };

    let mut rgb = if is_tiled {
        if tile_width == 0 || tile_length == 0 {
            return Err(format!(
                "invalid tiled TIFF header: TileWidth={tile_width}, TileLength={tile_length}"
            ));
        }
        let tiles_across = width.div_ceil(tile_width) as usize;
        let tiles_down = height.div_ceil(tile_length) as usize;
        let expected_tiles = tiles_across
            .checked_mul(tiles_down)
            .ok_or_else(|| "tiled TIFF grid overflow".to_string())?;
        if tile_offsets.len() != tile_counts.len() || tile_offsets.len() != expected_tiles {
            return Err(format!(
                "tiled TIFF offset/count mismatch: got {}/{} tiles, expected {} ({}x{} tiles of {}x{})",
                tile_offsets.len(),
                tile_counts.len(),
                expected_tiles,
                tiles_across,
                tiles_down,
                tile_width,
                tile_length
            ));
        }
        let mut img_rgb = vec![[0.0f32; 3]; n_pixels];
        let tw = tile_width as usize;
        let th = tile_length as usize;
        let w_us = width as usize;
        let h_us = height as usize;

        for (t_idx, (&off, &cnt)) in tile_offsets.iter().zip(tile_counts.iter()).enumerate() {
            let start = off as usize;
            let end = start
                .checked_add(cnt as usize)
                .ok_or_else(|| "TIFF tile offset overflow".to_string())?;
            let raw_tile = bytes
                .get(start..end)
                .ok_or_else(|| "TIFF tile out of bounds".to_string())?;
            let tile_bytes = decode_block(raw_tile)?;
            let tx_idx = t_idx % tiles_across;
            let ty_idx = t_idx / tiles_across;
            let x0 = tx_idx * tw;
            let y0 = ty_idx * th;
            let valid_w = tw.min(w_us.saturating_sub(x0));
            let valid_h = th.min(h_us.saturating_sub(y0));

            if !is_float {
                let row_bytes = tw * 6;
                if tile_bytes.len() < th * row_bytes {
                    return Err("16-bit tiled TIFF payload shorter than expected".into());
                }
                for r in 0..valid_h {
                    let row_slice = &tile_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let mut prev = [0u16; 3];
                    let dst_row = (y0 + r) * w_us + x0;
                    for x in 0..valid_w {
                        let o = x * 6;
                        let mut c = [
                            rd16(row_slice, o, le)?,
                            rd16(row_slice, o + 2, le)?,
                            rd16(row_slice, o + 4, le)?,
                        ];
                        if predictor == 2 {
                            for k in 0..3 {
                                c[k] = c[k].wrapping_add(prev[k]);
                                prev[k] = c[k];
                            }
                        } else if predictor != 1 {
                            return Err(format!("unsupported 16-bit TIFF predictor={predictor}"));
                        }
                        img_rgb[dst_row + x] = [
                            c[0] as f32 / 65535.0,
                            c[1] as f32 / 65535.0,
                            c[2] as f32 / 65535.0,
                        ];
                    }
                }
            } else {
                if predictor != 1 {
                    return Err(format!("unsupported 32-bit float TIFF predictor={predictor}"));
                }
                let row_bytes = tw * 12;
                if tile_bytes.len() < th * row_bytes {
                    return Err("32-bit float tiled TIFF payload shorter than expected".into());
                }
                for r in 0..valid_h {
                    let row_slice = &tile_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let dst_row = (y0 + r) * w_us + x0;
                    for x in 0..valid_w {
                        let o = x * 12;
                        img_rgb[dst_row + x] = [
                            f32::from_bits(rd32(row_slice, o, le)?),
                            f32::from_bits(rd32(row_slice, o + 4, le)?),
                            f32::from_bits(rd32(row_slice, o + 8, le)?),
                        ];
                    }
                }
            }
        }
        img_rgb
    } else {
        if strip_offsets.len() != strip_counts.len() || strip_offsets.is_empty() {
            return Err("missing TIFF strip offsets/byte counts".into());
        }
        if rows_per_strip == u32::MAX {
            rows_per_strip = height;
        }
        let mut img_rgb = Vec::with_capacity(n_pixels);
        let mut row_cursor = 0u32;

        for (&off, &cnt) in strip_offsets.iter().zip(strip_counts.iter()) {
            let start = off as usize;
            let end = start
                .checked_add(cnt as usize)
                .ok_or_else(|| "TIFF strip offset overflow".to_string())?;
            let raw_strip = bytes
                .get(start..end)
                .ok_or_else(|| "TIFF strip out of bounds".to_string())?;
            let strip_bytes = decode_block(raw_strip)?;

            let strip_rows = rows_per_strip.min(height - row_cursor) as usize;
            if !is_float {
                let row_bytes = (width as usize) * 6;
                if strip_bytes.len() < strip_rows * row_bytes {
                    return Err("16-bit TIFF strip shorter than expected".into());
                }
                for r in 0..strip_rows {
                    let row_slice = &strip_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let mut prev = [0u16; 3];
                    for x in 0..(width as usize) {
                        let o = x * 6;
                        let mut c = [
                            rd16(row_slice, o, le)?,
                            rd16(row_slice, o + 2, le)?,
                            rd16(row_slice, o + 4, le)?,
                        ];
                        if predictor == 2 {
                            for k in 0..3 {
                                c[k] = c[k].wrapping_add(prev[k]);
                                prev[k] = c[k];
                            }
                        } else if predictor != 1 {
                            return Err(format!("unsupported 16-bit TIFF predictor={predictor}"));
                        }
                        img_rgb.push([
                            c[0] as f32 / 65535.0,
                            c[1] as f32 / 65535.0,
                            c[2] as f32 / 65535.0,
                        ]);
                    }
                }
            } else {
                if predictor != 1 {
                    return Err(format!("unsupported 32-bit float TIFF predictor={predictor}"));
                }
                let row_bytes = (width as usize) * 12;
                if strip_bytes.len() < strip_rows * row_bytes {
                    return Err("32-bit float TIFF strip shorter than expected".into());
                }
                for r in 0..strip_rows {
                    let row_slice = &strip_bytes[r * row_bytes..(r + 1) * row_bytes];
                    for x in 0..(width as usize) {
                        let o = x * 12;
                        let f = [
                            f32::from_bits(rd32(row_slice, o, le)?),
                            f32::from_bits(rd32(row_slice, o + 4, le)?),
                            f32::from_bits(rd32(row_slice, o + 8, le)?),
                        ];
                        img_rgb.push(f);
                    }
                }
            }
            row_cursor += strip_rows as u32;
        }
        img_rgb
    };
    if rgb.len() != n_pixels {
        rgb.truncate(n_pixels);
    }

    Ok(TiffImage {
        width,
        height,
        bits_per_sample: bps,
        is_float,
        rgb,
        embedded_icc,
        metadata,
    })
}

fn append_sub_ifd(ext_start: usize, ext_data: &mut Vec<u8>, tags: &[TiffRawTag]) -> u32 {
    let mut sorted: Vec<&TiffRawTag> = tags.iter().collect();
    sorted.sort_by_key(|t| t.tag);
    while (ext_start + ext_data.len()) % 4 != 0 {
        ext_data.push(0);
    }
    let sub_ifd_off = (ext_start + ext_data.len()) as u32;
    let table_len = 2 + sorted.len() * 12 + 4;
    let table_start = ext_data.len();
    ext_data.resize(table_start + table_len, 0);

    let mut value_ptrs = Vec::with_capacity(sorted.len());
    for t in &sorted {
        if t.payload.len() <= 4 {
            value_ptrs.push(None);
        } else {
            while (ext_start + ext_data.len()) % 4 != 0 {
                ext_data.push(0);
            }
            let ptr = (ext_start + ext_data.len()) as u32;
            ext_data.extend_from_slice(&t.payload);
            value_ptrs.push(Some(ptr));
        }
    }

    ext_data[table_start..table_start + 2].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (idx, t) in sorted.iter().enumerate() {
        let pos = table_start + 2 + idx * 12;
        ext_data[pos..pos + 2].copy_from_slice(&t.tag.to_le_bytes());
        ext_data[pos + 2..pos + 4].copy_from_slice(&t.typ.to_le_bytes());
        ext_data[pos + 4..pos + 8].copy_from_slice(&t.count.to_le_bytes());
        if let Some(ptr) = value_ptrs[idx] {
            ext_data[pos + 8..pos + 12].copy_from_slice(&ptr.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..t.payload.len()].copy_from_slice(&t.payload);
            ext_data[pos + 8..pos + 12].copy_from_slice(&inline);
        }
    }
    // Trailing next-IFD pointer is already zeroed.
    sub_ifd_off
}

/// Writes an uncompressed 16-bit RGB TIFF (`II` little-endian) with an embedded exact ICC v4.3
/// profile (`cam_colorimetry::build_icc_v4_profile`), natively readable by Lightroom Classic,
/// Capture One, Photoshop, and macOS ColorSync / `sips`.
pub fn write_tiff_16bit(
    width: u32,
    height: u32,
    rgb_oetf: &[[f32; 3]],
    output_space: TiffColorSpace,
    transfer: TiffTransfer,
) -> Vec<u8> {
    write_tiff_16bit_with_metadata(width, height, rgb_oetf, output_space, transfer, None)
}

/// Same as [`write_tiff_16bit`], additionally preserving photographic metadata (XMP, EXIF sub-IFD,
/// GPS sub-IFD, IPTC, Orientation, resolution tags) from a source [`TiffImage`].
pub fn write_tiff_16bit_with_metadata(
    width: u32,
    height: u32,
    rgb_oetf: &[[f32; 3]],
    output_space: TiffColorSpace,
    transfer: TiffTransfer,
    metadata: Option<&TiffMetadata>,
) -> Vec<u8> {
    assert_eq!(rgb_oetf.len(), (width as usize) * (height as usize));

    let (gamut, desc) = match output_space {
        TiffColorSpace::DisplayP3 => (GamutSpace::DisplayP3, "Rawstock Display P3"),
        TiffColorSpace::ProPhoto => (GamutSpace::ProPhoto, "Rawstock ProPhoto sRGB-TRC"),
        TiffColorSpace::Rec2020 => (GamutSpace::Rec2020, "Rawstock Rec.2020 sRGB-TRC"),
        TiffColorSpace::Srgb => (GamutSpace::Srgb, "Rawstock sRGB"),
    };
    let _ = transfer;
    let icc = build_icc_v4_profile(gamut, desc);

    let pixel_bytes_len = rgb_oetf.len() * 6;
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (TAG_IMAGE_WIDTH, 4, 1, width.to_le_bytes().to_vec()),
        (TAG_IMAGE_LENGTH, 4, 1, height.to_le_bytes().to_vec()),
        (
            TAG_BITS_PER_SAMPLE,
            3,
            3,
            [16u16, 16, 16].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (TAG_COMPRESSION, 3, 1, 1u16.to_le_bytes().to_vec()),
        (TAG_PHOTOMETRIC, 3, 1, 2u16.to_le_bytes().to_vec()),
        (TAG_STRIP_OFFSETS, 4, 1, vec![0u8; 4]), // patched below
        (TAG_SAMPLES_PER_PIXEL, 3, 1, 3u16.to_le_bytes().to_vec()),
        (TAG_ROWS_PER_STRIP, 4, 1, height.to_le_bytes().to_vec()),
        (
            TAG_STRIP_BYTE_COUNTS,
            4,
            1,
            (pixel_bytes_len as u32).to_le_bytes().to_vec(),
        ),
        (TAG_PLANAR_CONFIG, 3, 1, 1u16.to_le_bytes().to_vec()),
        (
            TAG_SAMPLE_FORMAT,
            3,
            3,
            [1u16, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (TAG_ICC_PROFILE, 7, icc.len() as u32, icc),
    ];

    let has_exif = metadata.is_some_and(|m| !m.exif_tags.is_empty());
    let has_gps = metadata.is_some_and(|m| !m.gps_tags.is_empty());
    if let Some(meta) = metadata {
        for raw in &meta.top_tags {
            if !entries.iter().any(|e| e.0 == raw.tag) {
                entries.push((raw.tag, raw.typ, raw.count, raw.payload.clone()));
            }
        }
        if has_exif {
            entries.push((TAG_EXIF_IFD, 4, 1, vec![0u8; 4])); // patched below
        }
        if has_gps {
            entries.push((TAG_GPS_IFD, 4, 1, vec![0u8; 4])); // patched below
        }
    }
    entries.sort_by_key(|e| e.0);

    let ifd_off = 8usize;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let ext_start = (ifd_off + ifd_size + 3) & !3;

    let mut ext_data = Vec::new();
    let mut entry_ptrs = Vec::with_capacity(entries.len());
    for (_tag, _typ, _cnt, payload) in &entries {
        if payload.len() <= 4 {
            entry_ptrs.push(None);
        } else {
            while (ext_start + ext_data.len()) % 4 != 0 {
                ext_data.push(0);
            }
            entry_ptrs.push(Some((ext_start + ext_data.len()) as u32));
            ext_data.extend_from_slice(payload);
        }
    }
    let exif_ptr = if has_exif {
        Some(append_sub_ifd(ext_start, &mut ext_data, &metadata.unwrap().exif_tags))
    } else {
        None
    };
    let gps_ptr = if has_gps {
        Some(append_sub_ifd(ext_start, &mut ext_data, &metadata.unwrap().gps_tags))
    } else {
        None
    };
    while (ext_start + ext_data.len()) % 4 != 0 {
        ext_data.push(0);
    }
    let pixel_offset = (ext_start + ext_data.len()) as u32;

    let mut out = Vec::with_capacity(pixel_offset as usize + pixel_bytes_len);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd_off as u32).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    for (idx, (tag, typ, cnt, payload)) in entries.iter().enumerate() {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        if *tag == TAG_STRIP_OFFSETS {
            out.extend_from_slice(&pixel_offset.to_le_bytes());
        } else if *tag == TAG_EXIF_IFD {
            out.extend_from_slice(&exif_ptr.unwrap_or(0).to_le_bytes());
        } else if *tag == TAG_GPS_IFD {
            out.extend_from_slice(&gps_ptr.unwrap_or(0).to_le_bytes());
        } else if let Some(ptr) = entry_ptrs[idx] {
            out.extend_from_slice(&ptr.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(payload);
            out.extend_from_slice(&inline);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < ext_start {
        out.push(0);
    }
    out.extend_from_slice(&ext_data);
    debug_assert_eq!(out.len(), pixel_offset as usize);

    for px in rgb_oetf {
        for &c in px {
            let u = (c.clamp(0.0, 1.0) * 65535.0).round() as u16;
            out.extend_from_slice(&u.to_le_bytes());
        }
    }
    out
}

/// Builds a spec-compliant ICC v4.3.0 RGB Matrix-TRC profile with an exact linear gamma 1.0
/// (`curv` count = 0) TRC for 32-bit float scene-linear TIFFs so third-party viewers (Photoshop,
/// Lightroom Classic, Preview) never apply an unintended sRGB TRC to linear float pixels.
pub fn build_linear_icc_v4_profile(space: GamutSpace, desc: &str) -> Vec<u8> {
    let (cols, wtpt, chad) = icc_colorants_s15f16(space);
    let make_mluc = |text: &str| -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"mluc\0\0\0\0");
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&12u32.to_be_bytes());
        b.extend_from_slice(b"enUS");
        let utf16: Vec<u16> = text.encode_utf16().collect();
        b.extend_from_slice(&((utf16.len() * 2) as u32).to_be_bytes());
        b.extend_from_slice(&28u32.to_be_bytes());
        for u in utf16 {
            b.extend_from_slice(&u.to_be_bytes());
        }
        while b.len() % 4 != 0 {
            b.push(0);
        }
        b
    };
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
    // Exact identity gamma 1.0 TRC (`curv` with count = 0)
    let mut lin_trc = Vec::with_capacity(12);
    lin_trc.extend_from_slice(b"curv\0\0\0\0");
    lin_trc.extend_from_slice(&0u32.to_be_bytes());

    let tags: [(&[u8; 4], Vec<u8>); 10] = [
        (b"bTRC", lin_trc.clone()),
        (b"bXYZ", make_xyz(cols[2])),
        (b"chad", chad_tag),
        (b"cprt", make_mluc("Rawstock (Apache-2.0 OR MIT)")),
        (b"desc", make_mluc(desc)),
        (b"gTRC", lin_trc.clone()),
        (b"gXYZ", make_xyz(cols[1])),
        (b"rTRC", lin_trc),
        (b"rXYZ", make_xyz(cols[0])),
        (b"wtpt", make_xyz(wtpt)),
    ];
    let header_and_table = 128 + 4 + tags.len() * 12;
    let data_start = (header_and_table + 3) & !3;
    let mut body = Vec::new();
    let mut offsets = Vec::with_capacity(tags.len());
    for (_, payload) in &tags {
        while (data_start + body.len()) % 4 != 0 {
            body.push(0);
        }
        offsets.push((data_start + body.len()) as u32);
        body.extend_from_slice(payload);
    }
    while (data_start + body.len()) % 4 != 0 {
        body.push(0);
    }
    let total_size = (data_start + body.len()) as u32;
    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&total_size.to_be_bytes());
    icc[4..8].copy_from_slice(b"RWST");
    icc[8..12].copy_from_slice(&0x0430_0000u32.to_be_bytes()); // ICC v4.3.0
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    icc[40..44].copy_from_slice(b"APPL");
    icc[64..68].copy_from_slice(&1u32.to_be_bytes());
    icc[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    icc[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    icc[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    icc.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    for (idx, (sig, payload)) in tags.iter().enumerate() {
        icc.extend_from_slice(*sig);
        icc.extend_from_slice(&offsets[idx].to_be_bytes());
        icc.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    }
    while icc.len() < data_start {
        icc.push(0);
    }
    icc.extend_from_slice(&body);
    icc
}

/// Writes an uncompressed 32-bit IEEE float RGB TIFF (`SampleFormat = 3`) with an exact linear
/// gamma 1.0 ICC v4.3 profile for HDR unit testing and scene-linear interchange.
pub fn write_tiff_32f(width: u32, height: u32, rgb_lin: &[[f32; 3]], space: TiffColorSpace) -> Vec<u8> {
    assert_eq!(rgb_lin.len(), (width as usize) * (height as usize));
    let (gamut, desc) = match space {
        TiffColorSpace::DisplayP3 => (GamutSpace::DisplayP3, "Rawstock Display P3 Linear"),
        TiffColorSpace::ProPhoto => (GamutSpace::ProPhoto, "Rawstock ProPhoto Linear"),
        TiffColorSpace::Rec2020 => (GamutSpace::Rec2020, "Rawstock Rec.2020 Linear"),
        TiffColorSpace::Srgb => (GamutSpace::Srgb, "Rawstock sRGB Linear"),
    };
    let icc = build_linear_icc_v4_profile(gamut, desc);
    let pixel_bytes_len = rgb_lin.len() * 12;
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (TAG_IMAGE_WIDTH, 4, 1, width.to_le_bytes().to_vec()),
        (TAG_IMAGE_LENGTH, 4, 1, height.to_le_bytes().to_vec()),
        (
            TAG_BITS_PER_SAMPLE,
            3,
            3,
            [32u16, 32, 32].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (TAG_COMPRESSION, 3, 1, 1u16.to_le_bytes().to_vec()),
        (TAG_PHOTOMETRIC, 3, 1, 2u16.to_le_bytes().to_vec()),
        (TAG_STRIP_OFFSETS, 4, 1, vec![0u8; 4]),
        (TAG_SAMPLES_PER_PIXEL, 3, 1, 3u16.to_le_bytes().to_vec()),
        (TAG_ROWS_PER_STRIP, 4, 1, height.to_le_bytes().to_vec()),
        (
            TAG_STRIP_BYTE_COUNTS,
            4,
            1,
            (pixel_bytes_len as u32).to_le_bytes().to_vec(),
        ),
        (TAG_PLANAR_CONFIG, 3, 1, 1u16.to_le_bytes().to_vec()),
        (
            TAG_SAMPLE_FORMAT,
            3,
            3,
            [3u16, 3, 3].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (TAG_ICC_PROFILE, 7, icc.len() as u32, icc),
    ];
    entries.sort_by_key(|e| e.0);

    let ifd_off = 8usize;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let ext_start = (ifd_off + ifd_size + 3) & !3;

    let mut ext_data = Vec::new();
    let mut entry_ptrs = Vec::with_capacity(entries.len());
    for (_tag, _typ, _cnt, payload) in &entries {
        if payload.len() <= 4 {
            entry_ptrs.push(None);
        } else {
            while (ext_start + ext_data.len()) % 4 != 0 {
                ext_data.push(0);
            }
            entry_ptrs.push(Some((ext_start + ext_data.len()) as u32));
            ext_data.extend_from_slice(payload);
        }
    }
    while (ext_start + ext_data.len()) % 4 != 0 {
        ext_data.push(0);
    }
    let pixel_offset = (ext_start + ext_data.len()) as u32;

    let mut out = Vec::with_capacity(pixel_offset as usize + pixel_bytes_len);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd_off as u32).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (idx, (tag, typ, cnt, payload)) in entries.iter().enumerate() {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        if *tag == TAG_STRIP_OFFSETS {
            out.extend_from_slice(&pixel_offset.to_le_bytes());
        } else if let Some(ptr) = entry_ptrs[idx] {
            out.extend_from_slice(&ptr.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(payload);
            out.extend_from_slice(&inline);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < ext_start {
        out.push(0);
    }
    out.extend_from_slice(&ext_data);
    for px in rgb_lin {
        for &c in px {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}
