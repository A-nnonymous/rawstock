use cam_core::{CamError, CamResult, RawFormat};
use rayon::prelude::*;

/// Unpacks MIPI RAW10, MIPI RAW12, or unpacked 16-bit Bayer frames into contiguous `Vec<u16>`.
/// Parallelized across CPU cores via Rayon; handles arbitrary Android Camera2 `row_stride` padding.
/// Uses `vec![0u16; n]` (`calloc` demand-zero pages on large frames, avoiding eager userspace memset)
/// while keeping `#![forbid(unsafe_code)]`.
pub fn unpack_raw(
    packed: &[u8],
    width: u32,
    height: u32,
    row_stride: u32,
    format: RawFormat,
) -> CamResult<Vec<u16>> {
    if width == 0 || height == 0 {
        return Err(CamError::InvalidArgument("zero image dimensions".into()));
    }
    let w = width as usize;
    let h = height as usize;
    let stride = row_stride as usize;
    let min_row = format.min_row_bytes(width);
    if stride < min_row {
        return Err(CamError::InvalidArgument(format!(
            "row_stride {stride} smaller than minimum {min_row} for width {width}"
        )));
    }
    let required = stride
        .checked_mul(h.saturating_sub(1))
        .and_then(|v| v.checked_add(min_row))
        .ok_or_else(|| CamError::InvalidArgument("buffer size overflow".into()))?;
    if packed.len() < required {
        return Err(CamError::InvalidArgument(format!(
            "raw buffer too small: got {}, need >= {required}",
            packed.len()
        )));
    }

    let n_px = w
        .checked_mul(h)
        .ok_or_else(|| CamError::InvalidArgument("pixel count overflow".into()))?;
    let mut out: Vec<u16> = vec![0u16; n_px];
    match format {
        RawFormat::Raw10Mipi => {
            out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
                let src = &packed[y * stride..];
                let groups = w / 4;
                for (g, c) in src[..groups * 5].chunks_exact(5).enumerate() {
                    let lsb = c[4] as u16;
                    let base = g * 4;
                    dst[base] = ((c[0] as u16) << 2) | (lsb & 0x03);
                    dst[base + 1] = ((c[1] as u16) << 2) | ((lsb >> 2) & 0x03);
                    dst[base + 2] = ((c[2] as u16) << 2) | ((lsb >> 4) & 0x03);
                    dst[base + 3] = ((c[3] as u16) << 2) | ((lsb >> 6) & 0x03);
                }
                let rem = w % 4;
                if rem > 0 {
                    let b = groups * 5;
                    let lsb = src[b + rem] as u16;
                    for i in 0..rem {
                        dst[groups * 4 + i] =
                            ((src[b + i] as u16) << 2) | ((lsb >> (2 * i)) & 0x03);
                    }
                }
            });
        }
        RawFormat::Raw12Mipi => {
            out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
                let src = &packed[y * stride..];
                let groups = w / 2;
                for (g, c) in src[..groups * 3].chunks_exact(3).enumerate() {
                    let lsb = c[2] as u16;
                    let base = g * 2;
                    dst[base] = ((c[0] as u16) << 4) | (lsb & 0x0F);
                    dst[base + 1] = ((c[1] as u16) << 4) | ((lsb >> 4) & 0x0F);
                }
                if w % 2 == 1 {
                    let b = groups * 3;
                    let lsb = src[b + 1] as u16;
                    dst[groups * 2] = ((src[b] as u16) << 4) | (lsb & 0x0F);
                }
            });
        }
        RawFormat::Raw16Unpacked => {
            out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
                let src = &packed[y * stride..y * stride + w * 2];
                #[cfg(target_endian = "little")]
                {
                    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
                    dst_bytes.copy_from_slice(src);
                }
                #[cfg(not(target_endian = "little"))]
                for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    *d = u16::from_le_bytes([c[0], c[1]]);
                }
            });
        }
    }
    Ok(out)
}
