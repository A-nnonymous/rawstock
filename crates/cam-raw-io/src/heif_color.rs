//! Clean-room ISO/IEC 23008-12 (HEIF) Display P3 ICC v4.3 (`colr` `prof` + `nclx`) and
//! EXIF 2.32 (`Exif` item + `iinf`/`infe` + `iref`/`cdsc` + full `iloc` relocation) box patcher.
//!
//! Android's `MediaMuxer(MUXER_OUTPUT_FORMAT_HEIF)` writes `ftyp` + `mdat` + `meta(hdlr, iloc,
//! iinf, pitm, iprp(ipco(hvcC, ispe), ipma))` without any `colr` or `Exif` item.
//! This module injects:
//! 1. Canonical ISO/IEC 23008-12 `colr(prof)` Display P3 ICC v4.3 + `colr(nclx: 12,13,1,0)`.
//! 2. Standard ISO/IEC 23008-12 `Exif` metadata item (`BE32(6) || "Exif\0\0" || EXIF 2.32 TIFF`)
//!    in a separate explicitly-sized trailing `mdat` (`construction_method = 0`), with full
//!    parsed `iloc` relocation, monotonic width/version promotion, `iinf`/`infe` (v2/v3), and
//!    `iref`/`cdsc` (v0/v1) referencing the primary item (`pitm`).

use crate::jpeg::build_display_p3_icc;
use cam_colorimetry::CicpNclx;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy)]
struct BoxSpan {
    start: usize,
    hdr_len: usize,
    end: usize,
    btype: [u8; 4],
    size_zero: bool,
}

fn read_u16_be(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn read_u32_be(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_be(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn parse_box(buf: &[u8], pos: usize, limit: usize) -> Option<BoxSpan> {
    if pos + 8 > limit || limit > buf.len() {
        return None;
    }
    let raw_size = read_u32_be(buf, pos)? as usize;
    let btype = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
    let (size, hdr_len, size_zero) = if raw_size == 1 {
        let ext = usize::try_from(read_u64_be(buf, pos + 8)?).ok()?;
        (ext, 16, false)
    } else if raw_size == 0 {
        (limit - pos, 8, true)
    } else {
        (raw_size, 8, false)
    };
    if size < hdr_len || pos.checked_add(size)? > limit {
        return None;
    }
    Some(BoxSpan { start: pos, hdr_len, end: pos + size, btype, size_zero })
}

fn list_children(buf: &[u8], start: usize, end: usize) -> Option<Vec<BoxSpan>> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos < end {
        let sp = parse_box(buf, pos, end)?;
        out.push(sp);
        pos = sp.end;
    }
    Some(out)
}

fn build_box_with_type(btype: &[u8; 4], body: &[u8]) -> Option<Vec<u8>> {
    let total_u64 = 8u64.checked_add(body.len() as u64)?;
    if total_u64 <= u32::MAX as u64 {
        let mut out = Vec::with_capacity(total_u64 as usize);
        out.extend_from_slice(&(total_u64 as u32).to_be_bytes());
        out.extend_from_slice(btype);
        out.extend_from_slice(body);
        Some(out)
    } else {
        let ext_u64 = 16u64.checked_add(body.len() as u64)?;
        let mut out = Vec::with_capacity(usize::try_from(ext_u64).ok()?);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(btype);
        out.extend_from_slice(&ext_u64.to_be_bytes());
        out.extend_from_slice(body);
        Some(out)
    }
}

fn box_encoded_len(body_len: usize) -> Option<usize> {
    let t = 8u64.checked_add(body_len as u64)?;
    if t <= u32::MAX as u64 {
        usize::try_from(t).ok()
    } else {
        usize::try_from(16u64.checked_add(body_len as u64)?).ok()
    }
}

fn parse_pitm_id(pitm: &[u8]) -> Option<u32> {
    if pitm.len() < 6 {
        return None;
    }
    let version = pitm[0];
    if version == 0 {
        read_u16_be(pitm, 4).map(u32::from)
    } else {
        read_u32_be(pitm, 4)
    }
}

/// Builds an ISO/IEC 23008-12 `colr` box carrying an unrestricted ICC profile (`prof`).
fn build_colr_prof_box(icc: &[u8]) -> Vec<u8> {
    let total = 8 + 4 + icc.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(b"colr");
    out.extend_from_slice(b"prof");
    out.extend_from_slice(icc);
    out
}

/// Builds a 19-byte ISO/IEC 23008-12 `colr(nclx)` box from canonical `CicpNclx`.
fn build_colr_nclx_box(cicp: CicpNclx) -> [u8; 19] {
    let mut out = [0u8; 19];
    out[0..4].copy_from_slice(&19u32.to_be_bytes());
    out[4..8].copy_from_slice(b"colr");
    out[8..12].copy_from_slice(b"nclx");
    out[12..19].copy_from_slice(&cicp.to_nclx_payload());
    out
}

/// Builds the ISO/IEC 23008-12 §A.2.1 `Exif` item payload using `BE32(6) || "Exif\0\0" || TIFF`
/// for universal interoperability across Android `ExifInterface`, Apple ImageIO, `libheif`, and ExifTool.
fn build_heif_exif_payload(exif_tiff: &[u8]) -> Option<Vec<u8>> {
    if exif_tiff.len() < 8 {
        return None;
    }
    let magic = &exif_tiff[0..4];
    if magic != b"II*\0" && magic != b"MM\0*" {
        return None;
    }
    let mut payload = Vec::with_capacity(10 + exif_tiff.len());
    payload.extend_from_slice(&6u32.to_be_bytes()); // exif_tiff_header_offset = 6 (bytes before TIFF header)
    payload.extend_from_slice(b"Exif\0\0");
    payload.extend_from_slice(exif_tiff);
    Some(payload)
}

/// Rewrites an `ipma` FullBox payload for `primary_item_id`: removes any property indices in
/// `remove_prop_indices` strictly from `primary_item_id` (leaving all other items untouched),
/// and appends any `new_prop_indices` (1-based, non-essential) to `primary_item_id`.
fn patch_ipma_box(
    ipma_box: &[u8],
    primary_item_id: u32,
    remove_prop_indices: &HashSet<u16>,
    new_prop_indices: &[u16],
) -> Option<Vec<u8>> {
    let sp = parse_box(ipma_box, 0, ipma_box.len())?;
    if &sp.btype != b"ipma" || (remove_prop_indices.is_empty() && new_prop_indices.is_empty()) {
        return None;
    }
    let payload = &ipma_box[sp.hdr_len..sp.end];
    if payload.len() < 8 {
        return None;
    }
    let version = payload[0];
    let flags = ((payload[1] as u32) << 16) | ((payload[2] as u32) << 8) | (payload[3] as u32);
    let large_idx = (flags & 1) != 0;
    for &idx in new_prop_indices {
        if large_idx {
            if idx > 0x7FFF {
                return None;
            }
        } else if idx > 127 {
            return None;
        }
    }
    let entry_count = read_u32_be(payload, 4)? as usize;
    let mut pos = 8usize;
    let mut new_payload = Vec::with_capacity(payload.len() + 8 + new_prop_indices.len() * 2);
    new_payload.extend_from_slice(&payload[..8]);
    let mut appended = false;

    for _ in 0..entry_count {
        let item_id = if version < 1 {
            let v = read_u16_be(payload, pos)? as u32;
            new_payload.extend_from_slice(&payload[pos..pos + 2]);
            pos += 2;
            v
        } else {
            let v = read_u32_be(payload, pos)?;
            new_payload.extend_from_slice(&payload[pos..pos + 4]);
            pos += 4;
            v
        };
        let assoc_count = *payload.get(pos)? as usize;
        pos += 1;
        let bytes_per_assoc = if large_idx { 2 } else { 1 };
        let assoc_bytes = assoc_count.checked_mul(bytes_per_assoc)?;
        let assoc_slice = payload.get(pos..pos + assoc_bytes)?;
        pos += assoc_bytes;

        if item_id == primary_item_id {
            let mut kept_entries: Vec<u16> = Vec::with_capacity(assoc_count);
            for i in 0..assoc_count {
                let raw = if large_idx {
                    read_u16_be(assoc_slice, i * 2)?
                } else {
                    assoc_slice[i] as u16
                };
                let prop_idx = if large_idx { raw & 0x7FFF } else { raw & 0x7F };
                if !remove_prop_indices.contains(&prop_idx) {
                    kept_entries.push(raw);
                }
            }
            let extra = if !appended { new_prop_indices } else { &[] };
            let total_assoc = kept_entries.len().checked_add(extra.len())?;
            if total_assoc > 255 {
                return None;
            }
            new_payload.push(total_assoc as u8);
            for raw in kept_entries {
                if large_idx {
                    new_payload.extend_from_slice(&raw.to_be_bytes());
                } else {
                    new_payload.push(raw as u8);
                }
            }
            for &idx in extra {
                if large_idx {
                    new_payload.extend_from_slice(&(idx & 0x7FFF).to_be_bytes());
                } else {
                    new_payload.push((idx as u8) & 0x7F);
                }
            }
            appended = true;
        } else {
            new_payload.push(assoc_count as u8);
            new_payload.extend_from_slice(assoc_slice);
        }
    }

    if pos != payload.len() {
        return None;
    }
    if !appended && !new_prop_indices.is_empty() {
        let new_cnt = (entry_count as u32).checked_add(1)?;
        new_payload[4..8].copy_from_slice(&new_cnt.to_be_bytes());
        if version < 1 {
            let id16 = u16::try_from(primary_item_id).ok()?;
            new_payload.extend_from_slice(&id16.to_be_bytes());
        } else {
            new_payload.extend_from_slice(&primary_item_id.to_be_bytes());
        }
        new_payload.push(new_prop_indices.len() as u8);
        for &idx in new_prop_indices {
            if large_idx {
                new_payload.extend_from_slice(&(idx & 0x7FFF).to_be_bytes());
            } else {
                new_payload.push((idx as u8) & 0x7F);
            }
        }
    }
    build_box_with_type(b"ipma", &new_payload)
}

/// Parses an `ipma` box into `(primary_props, other_props)` — 1-based property index sets
/// associated with `primary_item_id` vs any non-primary item.
fn item_prop_associations(ipma_box: &[u8], primary_item_id: u32) -> Option<(HashSet<u16>, HashSet<u16>)> {
    let sp = parse_box(ipma_box, 0, ipma_box.len())?;
    if &sp.btype != b"ipma" {
        return None;
    }
    let payload = &ipma_box[sp.hdr_len..sp.end];
    if payload.len() < 8 {
        return None;
    }
    let version = payload[0];
    let flags = ((payload[1] as u32) << 16) | ((payload[2] as u32) << 8) | (payload[3] as u32);
    let large_idx = (flags & 1) != 0;
    let entry_count = read_u32_be(payload, 4)? as usize;
    let mut pos = 8usize;
    let mut primary = HashSet::new();
    let mut other = HashSet::new();
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            let v = read_u16_be(payload, pos)? as u32;
            pos += 2;
            v
        } else {
            let v = read_u32_be(payload, pos)?;
            pos += 4;
            v
        };
        let assoc_count = *payload.get(pos)? as usize;
        pos += 1;
        for _ in 0..assoc_count {
            let prop_idx = if large_idx {
                let v = read_u16_be(payload, pos)? & 0x7FFF;
                pos += 2;
                v
            } else {
                let v = (*payload.get(pos)? & 0x7F) as u16;
                pos += 1;
                v
            };
            if prop_idx > 0 {
                if item_id == primary_item_id {
                    primary.insert(prop_idx);
                } else {
                    other.insert(prop_idx);
                }
            }
        }
    }
    if pos != payload.len() {
        return None;
    }
    Some((primary, other))
}

/// Returns the 1-based property indices associated with `primary_item_id` inside an `ipma` box.
#[cfg(test)]
fn primary_item_prop_indices(ipma_box: &[u8], primary_item_id: u32) -> Option<Vec<u16>> {
    let (primary, _) = item_prop_associations(ipma_box, primary_item_id)?;
    let mut v: Vec<u16> = primary.into_iter().collect();
    v.sort_unstable();
    Some(v)
}

/// Checks whether an `ipma` box already contains at least one entry for `primary_item_id`.
fn ipma_contains_item(ipma_box: &[u8], primary_item_id: u32) -> Option<bool> {
    let sp = parse_box(ipma_box, 0, ipma_box.len())?;
    if &sp.btype != b"ipma" {
        return None;
    }
    let payload = &ipma_box[sp.hdr_len..sp.end];
    if payload.len() < 8 {
        return None;
    }
    let version = payload[0];
    let flags = ((payload[1] as u32) << 16) | ((payload[2] as u32) << 8) | (payload[3] as u32);
    let large_idx = (flags & 1) != 0;
    let entry_count = read_u32_be(payload, 4)? as usize;
    let mut pos = 8usize;
    let mut found = false;
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            let v = read_u16_be(payload, pos)? as u32;
            pos += 2;
            v
        } else {
            let v = read_u32_be(payload, pos)?;
            pos += 4;
            v
        };
        let assoc_count = *payload.get(pos)? as usize;
        pos += 1;
        let bytes_per_assoc = if large_idx { 2 } else { 1 };
        pos = pos.checked_add(assoc_count.checked_mul(bytes_per_assoc)?)?;
        if pos > payload.len() {
            return None;
        }
        if item_id == primary_item_id {
            found = true;
        }
    }
    if pos != payload.len() {
        return None;
    }
    Some(found)
}

/// Patches an `iprp` box inside `meta` so that `primary_id` strictly associates the exact
/// requested `colr(prof)` (`icc_bytes`) and (when `rewrite_nclx_to_p3` is true) canonical
/// Display P3 `colr(nclx: 12,13,1,0)`.
///
/// - Inspects ALL `ipma` boxes inside `iprp` (ISO/IEC 23008-12 allows multiple `ipma` boxes)
///   when computing `(primary_props, other_props)` and detaching stale primary `colr` indices.
/// - Any foreign or malformed existing `colr(prof|rICC)` on `primary_id` is detached from
///   `primary_id` across every `ipma` box (leaving its box intact in `ipco` so auxiliary items
///   and 1-based indices remain valid) and replaced with the requested `colr(prof)`.
/// - Auxiliary-only or shared `colr(nclx)` boxes (including across multiple `ipma` boxes) are
///   NEVER overwritten in-place; only a primary-exclusive `nclx` may be rewritten in-place, while
///   shared or absent primary `nclx` receives a dedicated Display P3 `colr(nclx)` box associated
///   strictly with `primary_id`.
/// - Returns `Ok(None)` ONLY when `primary_id` ALREADY associates the exact requested ICC
///   (and Display P3 `nclx` if requested) with zero conflicting primary `colr` properties.
fn try_patch_iprp_with_icc(
    meta_box: &[u8],
    iprp_sp: BoxSpan,
    primary_id: u32,
    icc_bytes: &[u8],
    rewrite_nclx_to_p3: bool,
) -> Result<Option<Vec<u8>>, ()> {
    if icc_bytes.len() < 128 {
        return Err(());
    }
    let iprp_children = list_children(meta_box, iprp_sp.start + iprp_sp.hdr_len, iprp_sp.end).ok_or(())?;
    let ipco_sp = *iprp_children.iter().find(|c| &c.btype == b"ipco").ok_or(())?;
    let ipma_spans: Vec<BoxSpan> = iprp_children.iter().copied().filter(|c| &c.btype == b"ipma").collect();
    if ipma_spans.is_empty() {
        return Err(());
    }
    let props = list_children(meta_box, ipco_sp.start + ipco_sp.hdr_len, ipco_sp.end).ok_or(())?;
    let mut primary_props = HashSet::<u16>::new();
    let mut other_props = HashSet::<u16>::new();
    for sp in &ipma_spans {
        let (p_set, o_set) = item_prop_associations(&meta_box[sp.start..sp.end], primary_id).ok_or(())?;
        primary_props.extend(p_set);
        other_props.extend(o_set);
    }

    let colr_prof_box = build_colr_prof_box(icc_bytes);
    let p3_nclx_box = build_colr_nclx_box(CicpNclx::DISPLAY_P3_SDR_LIMITED);

    let mut has_exact_primary_prof = false;
    let mut has_exact_primary_nclx = false;
    let mut rewrite_inplace_nclx_idx: Option<u16> = None;
    let mut detach_primary_props = HashSet::<u16>::new();

    for (idx0, p) in props.iter().enumerate() {
        let prop_idx = u16::try_from(idx0 + 1).map_err(|_| ())?;
        if !primary_props.contains(&prop_idx) || &p.btype != b"colr" {
            continue;
        }
        let payload_start = p.start + p.hdr_len;
        if p.end - payload_start < 4 {
            return Err(());
        }
        let ct = &meta_box[payload_start..payload_start + 4];
        let body = &meta_box[payload_start + 4..p.end];
        if ct == b"prof" || ct == b"rICC" {
            if ct == b"prof" && body == icc_bytes && !has_exact_primary_prof {
                has_exact_primary_prof = true;
            } else {
                // Foreign, malformed, or duplicate primary ICC: detach from primary_id cleanly.
                detach_primary_props.insert(prop_idx);
            }
        } else if ct == b"nclx" && rewrite_nclx_to_p3 {
            let p_slice = &meta_box[p.start..p.end];
            if p_slice == p3_nclx_box.as_slice() && !has_exact_primary_nclx {
                has_exact_primary_nclx = true;
            } else if !has_exact_primary_nclx
                && rewrite_inplace_nclx_idx.is_none()
                && !other_props.contains(&prop_idx)
                && p.hdr_len == 8
                && (p.end - p.start == 18 || p.end - p.start == 19)
            {
                // Primary-exclusive `nclx` across ALL `ipma` boxes: safe to rewrite in-place.
                rewrite_inplace_nclx_idx = Some(prop_idx);
                has_exact_primary_nclx = true;
            } else {
                // Shared with auxiliary item (in same or another `ipma`) or duplicate non-P3 nclx.
                detach_primary_props.insert(prop_idx);
            }
        }
    }

    let need_append_nclx = rewrite_nclx_to_p3 && !has_exact_primary_nclx;
    let need_append_prof = !has_exact_primary_prof;
    if !need_append_nclx
        && !need_append_prof
        && rewrite_inplace_nclx_idx.is_none()
        && detach_primary_props.is_empty()
    {
        return Ok(None);
    }

    let mut ipco_body = Vec::with_capacity((ipco_sp.end - ipco_sp.start) + colr_prof_box.len() + 24);
    for (idx0, p) in props.iter().enumerate() {
        let prop_idx = (idx0 + 1) as u16;
        if rewrite_inplace_nclx_idx == Some(prop_idx) {
            ipco_body.extend_from_slice(&p3_nclx_box);
        } else {
            ipco_body.extend_from_slice(&meta_box[p.start..p.end]);
        }
    }

    let mut new_indices = Vec::with_capacity(2);
    let mut next_idx = props.len();
    if need_append_nclx {
        ipco_body.extend_from_slice(&p3_nclx_box);
        next_idx = next_idx.checked_add(1).ok_or(())?;
        new_indices.push(u16::try_from(next_idx).map_err(|_| ())?);
    }
    if need_append_prof {
        ipco_body.extend_from_slice(&colr_prof_box);
        next_idx = next_idx.checked_add(1).ok_or(())?;
        new_indices.push(u16::try_from(next_idx).map_err(|_| ())?);
    }

    let new_ipco = build_box_with_type(b"ipco", &ipco_body).ok_or(())?;

    // Choose which `ipma` receives `new_indices` (prefer the first `ipma` that already references
    // `primary_id` and can encode `new_indices`; otherwise any `ipma` that can encode them), and
    // detach any `detach_primary_props` from EVERY `ipma` box that references `primary_id`!
    let mut patched_ipmas: Vec<(usize, Vec<u8>)> = Vec::with_capacity(ipma_spans.len());
    let mut appended_new_indices = new_indices.is_empty();
    let mut preferred_append_start: Option<usize> = None;
    if !appended_new_indices {
        for sp in &ipma_spans {
            let slice = &meta_box[sp.start..sp.end];
            if ipma_contains_item(slice, primary_id).ok_or(())?
                && patch_ipma_box(slice, primary_id, &detach_primary_props, &new_indices).is_some()
            {
                preferred_append_start = Some(sp.start);
                break;
            }
        }
        if preferred_append_start.is_none() {
            for sp in &ipma_spans {
                let slice = &meta_box[sp.start..sp.end];
                if patch_ipma_box(slice, primary_id, &detach_primary_props, &new_indices).is_some() {
                    preferred_append_start = Some(sp.start);
                    break;
                }
            }
        }
        if preferred_append_start.is_none() {
            return Err(());
        }
    }

    for sp in &ipma_spans {
        let slice = &meta_box[sp.start..sp.end];
        let is_append_target = preferred_append_start == Some(sp.start);
        let add_slice: &[u16] = if is_append_target { &new_indices } else { &[] };
        let has_primary = ipma_contains_item(slice, primary_id).ok_or(())?;
        let need_detach = has_primary && !detach_primary_props.is_empty();
        if is_append_target || need_detach {
            let updated = patch_ipma_box(slice, primary_id, &detach_primary_props, add_slice).ok_or(())?;
            patched_ipmas.push((sp.start, updated));
            if is_append_target {
                appended_new_indices = true;
            }
        }
    }
    if !appended_new_indices {
        return Err(());
    }

    let mut new_iprp_body = Vec::with_capacity(
        (iprp_sp.end - iprp_sp.start - iprp_sp.hdr_len) + colr_prof_box.len() + 32,
    );
    for child in &iprp_children {
        if child.start == ipco_sp.start {
            new_iprp_body.extend_from_slice(&new_ipco);
        } else if let Some((_, updated)) = patched_ipmas.iter().find(|(s, _)| *s == child.start) {
            new_iprp_body.extend_from_slice(updated);
        } else {
            new_iprp_body.extend_from_slice(&meta_box[child.start..child.end]);
        }
    }
    Ok(Some(build_box_with_type(b"iprp", &new_iprp_body).ok_or(())?))
}

#[derive(Debug, Clone)]
struct ParsedIinf {
    version: u8,
    flags: [u8; 3],
    entries: Vec<Vec<u8>>, // raw infe boxes
    item_ids: Vec<u32>,
    exif_item_ids: Vec<u32>,
}

fn parse_iinf_box(iinf_box: &[u8]) -> Option<ParsedIinf> {
    let sp = parse_box(iinf_box, 0, iinf_box.len())?;
    if &sp.btype != b"iinf" {
        return None;
    }
    let payload = &iinf_box[sp.hdr_len..sp.end];
    if payload.len() < 6 {
        return None;
    }
    let version = payload[0];
    let flags = [payload[1], payload[2], payload[3]];
    let (entry_count, mut pos) = if version == 0 {
        (read_u16_be(payload, 4)? as usize, 6usize)
    } else {
        (read_u32_be(payload, 4)? as usize, 8usize)
    };
    let mut entries = Vec::with_capacity(entry_count);
    let mut item_ids = Vec::with_capacity(entry_count);
    let mut exif_item_ids = Vec::new();
    for _ in 0..entry_count {
        let inf = parse_box(payload, pos, payload.len())?;
        if &inf.btype != b"infe" {
            return None;
        }
        let ip = &payload[inf.start + inf.hdr_len..inf.end];
        if ip.len() < 6 {
            return None;
        }
        let inf_ver = ip[0];
        let (id, item_type) = match inf_ver {
            0 | 1 => (read_u16_be(ip, 4)? as u32, None),
            2 => {
                if ip.len() < 12 {
                    return None;
                }
                let id = read_u16_be(ip, 4)? as u32;
                let it = [ip[8], ip[9], ip[10], ip[11]];
                (id, Some(it))
            }
            3 => {
                if ip.len() < 14 {
                    return None;
                }
                let id = read_u32_be(ip, 4)?;
                let it = [ip[10], ip[11], ip[12], ip[13]];
                (id, Some(it))
            }
            _ => return None,
        };
        item_ids.push(id);
        if item_type == Some(*b"Exif") {
            exif_item_ids.push(id);
        }
        entries.push(payload[inf.start..inf.end].to_vec());
        pos = inf.end;
    }
    if pos != payload.len() {
        return None;
    }
    Some(ParsedIinf { version, flags, entries, item_ids, exif_item_ids })
}

fn build_infe_exif_box(exif_id: u32) -> Vec<u8> {
    if exif_id <= u16::MAX as u32 {
        // 21-byte infe v2 (flags = 0, item_protection_index = 0, item_type = "Exif", item_name = "\0")
        let mut out = Vec::with_capacity(21);
        out.extend_from_slice(&21u32.to_be_bytes());
        out.extend_from_slice(b"infe");
        out.extend_from_slice(&[2, 0, 0, 0]);
        out.extend_from_slice(&(exif_id as u16).to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(b"Exif");
        out.push(0);
        out
    } else {
        // 23-byte infe v3 (u32 item_id)
        let mut out = Vec::with_capacity(23);
        out.extend_from_slice(&23u32.to_be_bytes());
        out.extend_from_slice(b"infe");
        out.extend_from_slice(&[3, 0, 0, 0]);
        out.extend_from_slice(&exif_id.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(b"Exif");
        out.push(0);
        out
    }
}

fn serialize_iinf_box(iinf: &ParsedIinf) -> Option<Vec<u8>> {
    let count = iinf.entries.len();
    let ver = if iinf.version >= 1 || count > u16::MAX as usize { 1u8 } else { 0u8 };
    let extra_len: usize = iinf.entries.iter().map(Vec::len).sum();
    let mut body = Vec::with_capacity(8 + extra_len);
    body.push(ver);
    body.extend_from_slice(&iinf.flags);
    if ver == 0 {
        body.extend_from_slice(&(count as u16).to_be_bytes());
    } else {
        body.extend_from_slice(&(u32::try_from(count).ok()?).to_be_bytes());
    }
    for ent in &iinf.entries {
        body.extend_from_slice(ent);
    }
    build_box_with_type(b"iinf", &body)
}

#[derive(Debug, Clone)]
struct IrefEntry {
    ref_type: [u8; 4],
    from_id: u32,
    to_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
struct ParsedIref {
    version: u8,
    flags: [u8; 3],
    refs: Vec<IrefEntry>,
}

fn parse_iref_box(iref_box: &[u8]) -> Option<ParsedIref> {
    let sp = parse_box(iref_box, 0, iref_box.len())?;
    if &sp.btype != b"iref" {
        return None;
    }
    let payload = &iref_box[sp.hdr_len..sp.end];
    if payload.len() < 4 {
        return None;
    }
    let version = payload[0];
    if version > 1 {
        return None;
    }
    let flags = [payload[1], payload[2], payload[3]];
    let children = list_children(payload, 4, payload.len())?;
    let mut refs = Vec::with_capacity(children.len());
    for ch in children {
        let cp = &payload[ch.start + ch.hdr_len..ch.end];
        let mut pos = 0usize;
        let from_id = if version == 0 {
            let v = read_u16_be(cp, pos)? as u32;
            pos += 2;
            v
        } else {
            let v = read_u32_be(cp, pos)?;
            pos += 4;
            v
        };
        let ref_count = read_u16_be(cp, pos)? as usize;
        pos += 2;
        let mut to_ids = Vec::with_capacity(ref_count);
        for _ in 0..ref_count {
            let tid = if version == 0 {
                let v = read_u16_be(cp, pos)? as u32;
                pos += 2;
                v
            } else {
                let v = read_u32_be(cp, pos)?;
                pos += 4;
                v
            };
            to_ids.push(tid);
        }
        if pos != cp.len() {
            return None;
        }
        refs.push(IrefEntry { ref_type: ch.btype, from_id, to_ids });
    }
    Some(ParsedIref { version, flags, refs })
}

fn serialize_iref_box(iref: &ParsedIref) -> Option<Vec<u8>> {
    let mut need_v1 = iref.version >= 1;
    for r in &iref.refs {
        if r.from_id > u16::MAX as u32 || r.to_ids.iter().any(|&t| t > u16::MAX as u32) {
            need_v1 = true;
            break;
        }
    }
    let ver = u8::from(need_v1);
    let mut body = Vec::new();
    body.push(ver);
    body.extend_from_slice(&iref.flags);
    for r in &iref.refs {
        let cnt = u16::try_from(r.to_ids.len()).ok()?;
        let mut child_body = Vec::new();
        if ver == 0 {
            child_body.extend_from_slice(&(r.from_id as u16).to_be_bytes());
            child_body.extend_from_slice(&cnt.to_be_bytes());
            for &t in &r.to_ids {
                child_body.extend_from_slice(&(t as u16).to_be_bytes());
            }
        } else {
            child_body.extend_from_slice(&r.from_id.to_be_bytes());
            child_body.extend_from_slice(&cnt.to_be_bytes());
            for &t in &r.to_ids {
                child_body.extend_from_slice(&t.to_be_bytes());
            }
        }
        body.extend_from_slice(&build_box_with_type(&r.ref_type, &child_body)?);
    }
    build_box_with_type(b"iref", &body)
}

#[derive(Debug, Clone)]
struct IlocExtent {
    index: u64,
    offset: u64,
    length: u64,
}

#[derive(Debug, Clone)]
struct IlocItem {
    item_id: u32,
    construction_method: u16,
    dref_idx: u16,
    base_offset: u64,
    extents: Vec<IlocExtent>,
}

#[derive(Debug, Clone)]
struct ParsedIloc {
    version: u8,
    flags: [u8; 3],
    offset_size: u8,
    length_size: u8,
    base_offset_size: u8,
    index_size: u8,
    items: Vec<IlocItem>,
}

fn read_var_u64(slice: &[u8], off: usize, width: u8) -> Option<u64> {
    match width {
        0 => Some(0),
        4 => Some(read_u32_be(slice, off)? as u64),
        8 => read_u64_be(slice, off),
        _ => None,
    }
}

fn write_var_u64(out: &mut Vec<u8>, val: u64, width: u8) -> Option<()> {
    match width {
        0 => {
            if val == 0 {
                Some(())
            } else {
                None
            }
        }
        4 => {
            let v32 = u32::try_from(val).ok()?;
            out.extend_from_slice(&v32.to_be_bytes());
            Some(())
        }
        8 => {
            out.extend_from_slice(&val.to_be_bytes());
            Some(())
        }
        _ => None,
    }
}

fn parse_iloc_box(iloc_box: &[u8]) -> Option<ParsedIloc> {
    let sp = parse_box(iloc_box, 0, iloc_box.len())?;
    if &sp.btype != b"iloc" {
        return None;
    }
    let payload = &iloc_box[sp.hdr_len..sp.end];
    if payload.len() < 8 {
        return None;
    }
    let version = payload[0];
    if version > 2 {
        return None;
    }
    let flags = [payload[1], payload[2], payload[3]];
    let offset_size = payload[4] >> 4;
    let length_size = payload[4] & 0x0F;
    let base_offset_size = payload[5] >> 4;
    let index_size = if version == 1 || version == 2 { payload[5] & 0x0F } else { 0 };
    if ![0, 4, 8].contains(&offset_size)
        || ![0, 4, 8].contains(&length_size)
        || ![0, 4, 8].contains(&base_offset_size)
        || ![0, 4, 8].contains(&index_size)
    {
        return None;
    }
    let mut pos = 6usize;
    let item_count = if version < 2 {
        let v = read_u16_be(payload, pos)? as usize;
        pos += 2;
        v
    } else {
        let v = read_u32_be(payload, pos)? as usize;
        pos += 4;
        v
    };
    let mut items = Vec::with_capacity(item_count);
    for _ in 0..item_count {
        let item_id = if version < 2 {
            let v = read_u16_be(payload, pos)? as u32;
            pos += 2;
            v
        } else {
            let v = read_u32_be(payload, pos)?;
            pos += 4;
            v
        };
        let construction_method = if version == 1 || version == 2 {
            let cm = read_u16_be(payload, pos)? & 0x0F;
            pos += 2;
            cm
        } else {
            0
        };
        let dref_idx = read_u16_be(payload, pos)?;
        pos += 2;
        let base_offset = read_var_u64(payload, pos, base_offset_size)?;
        pos = pos.checked_add(base_offset_size as usize)?;
        let extent_count = read_u16_be(payload, pos)? as usize;
        pos += 2;
        let mut extents = Vec::with_capacity(extent_count);
        for _ in 0..extent_count {
            let index = read_var_u64(payload, pos, index_size)?;
            pos = pos.checked_add(index_size as usize)?;
            let offset = read_var_u64(payload, pos, offset_size)?;
            pos = pos.checked_add(offset_size as usize)?;
            let length = read_var_u64(payload, pos, length_size)?;
            pos = pos.checked_add(length_size as usize)?;
            if pos > payload.len() {
                return None;
            }
            extents.push(IlocExtent { index, offset, length });
        }
        items.push(IlocItem {
            item_id,
            construction_method,
            dref_idx,
            base_offset,
            extents,
        });
    }
    if pos != payload.len() {
        return None;
    }
    Some(ParsedIloc {
        version,
        flags,
        offset_size,
        length_size,
        base_offset_size,
        index_size,
        items,
    })
}

fn serialize_iloc_box(iloc: &ParsedIloc) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    body.push(iloc.version);
    body.extend_from_slice(&iloc.flags);
    body.push((iloc.offset_size << 4) | (iloc.length_size & 0x0F));
    let idx_nibble = if iloc.version == 1 || iloc.version == 2 {
        iloc.index_size & 0x0F
    } else {
        0
    };
    body.push((iloc.base_offset_size << 4) | idx_nibble);
    if iloc.version < 2 {
        body.extend_from_slice(&(u16::try_from(iloc.items.len()).ok()?).to_be_bytes());
    } else {
        body.extend_from_slice(&(u32::try_from(iloc.items.len()).ok()?).to_be_bytes());
    }
    for item in &iloc.items {
        if iloc.version < 2 {
            body.extend_from_slice(&(u16::try_from(item.item_id).ok()?).to_be_bytes());
        } else {
            body.extend_from_slice(&item.item_id.to_be_bytes());
        }
        if iloc.version == 1 || iloc.version == 2 {
            body.extend_from_slice(&(item.construction_method & 0x0F).to_be_bytes());
        }
        body.extend_from_slice(&item.dref_idx.to_be_bytes());
        write_var_u64(&mut body, item.base_offset, iloc.base_offset_size)?;
        body.extend_from_slice(&(u16::try_from(item.extents.len()).ok()?).to_be_bytes());
        for ext in &item.extents {
            if iloc.version == 1 || iloc.version == 2 {
                write_var_u64(&mut body, ext.index, iloc.index_size)?;
            }
            write_var_u64(&mut body, ext.offset, iloc.offset_size)?;
            write_var_u64(&mut body, ext.length, iloc.length_size)?;
        }
    }
    build_box_with_type(b"iloc", &body)
}

/// Core layout engine patching `meta` with Display P3 ICC (`colr`) and/or ISO/IEC 23008-12 `Exif`
/// item in a trailing `mdat` box, solving exact `iloc` relocation and width promotion via a
/// monotonic fixpoint loop (zero circularity, handles front/trailing `meta` & multi-`mdat`).
fn build_patched_meta_and_exif_mdat(
    meta_box: &[u8],
    meta_old_start: u64,
    meta_old_end: u64,
    orig_eof_for_exif: u64,
    icc_bytes: Option<&[u8]>,
    rewrite_nclx_to_p3: bool,
    exif_tiff: Option<&[u8]>,
) -> Option<(Vec<u8>, Option<Vec<u8>>, i64)> {
    let meta = parse_box(meta_box, 0, meta_box.len())?;
    if &meta.btype != b"meta" || meta.end != meta_box.len() {
        return None;
    }
    let full_hdr_end = meta.hdr_len.checked_add(4)?;
    if full_hdr_end > meta.end {
        return None;
    }
    let meta_children = list_children(meta_box, full_hdr_end, meta.end)?;
    let pitm_sp = *meta_children.iter().find(|c| &c.btype == b"pitm")?;
    let primary_id = parse_pitm_id(&meta_box[pitm_sp.start + pitm_sp.hdr_len..pitm_sp.end])?;

    let mut changed = false;

    // 1. Optional ICC / nclx patch inside `iprp` (fail-closed when ICC requested and `iprp` missing!)
    let mut patched_iprp: Option<Vec<u8>> = None;
    let iprp_sp_opt = meta_children.iter().find(|c| &c.btype == b"iprp").copied();
    if let Some(icc) = icc_bytes {
        let iprp_sp = iprp_sp_opt?;
        match try_patch_iprp_with_icc(meta_box, iprp_sp, primary_id, icc, rewrite_nclx_to_p3) {
            Ok(Some(new_iprp)) => {
                patched_iprp = Some(new_iprp);
                changed = true;
            }
            Ok(None) => {}
            Err(()) => return None,
        }
    }

    // 2. Parse existing `iloc`, `iinf`, `iref`
    let iloc_sp_opt = meta_children.iter().find(|c| &c.btype == b"iloc").copied();
    let iinf_sp_opt = meta_children.iter().find(|c| &c.btype == b"iinf").copied();
    let iref_sp_opt = meta_children.iter().find(|c| &c.btype == b"iref").copied();

    let orig_iloc = match iloc_sp_opt {
        Some(sp) => Some(parse_iloc_box(&meta_box[sp.start..sp.end])?),
        None => None,
    };
    let mut parsed_iinf = match iinf_sp_opt {
        Some(sp) => Some(parse_iinf_box(&meta_box[sp.start..sp.end])?),
        None => None,
    };
    let mut parsed_iref = match iref_sp_opt {
        Some(sp) => Some(parse_iref_box(&meta_box[sp.start..sp.end])?),
        None => None,
    };

    // 3. Optional EXIF item preparation (idempotent per primary item!)
    let mut exif_mdat: Option<Vec<u8>> = None;
    let mut exif_payload_len = 0u64;
    let mut exif_mdat_hdr_len = 8u64;
    let mut new_exif_id: Option<u32> = None;

    if let Some(tiff) = exif_tiff {
        let payload = build_heif_exif_payload(tiff)?;
        let already_has_primary_exif = match (&parsed_iinf, &parsed_iref) {
            (Some(ii), Some(ir)) => ir.refs.iter().any(|r| {
                &r.ref_type == b"cdsc"
                    && ii.exif_item_ids.contains(&r.from_id)
                    && r.to_ids.contains(&primary_id)
            }),
            _ => false,
        };
        if !already_has_primary_exif {
            // Require existing `iloc` so we can accurately place the EXIF item without breaking primary item
            let iloc_ref = orig_iloc.as_ref()?;
            // Reject implicit zero-length file-local extents before appending trailing mdat
            if iloc_ref.length_size == 0
                && iloc_ref
                    .items
                    .iter()
                    .any(|it| it.construction_method == 0 && it.dref_idx == 0 && !it.extents.is_empty())
            {
                return None;
            }
            let mut used_ids = HashSet::<u32>::new();
            used_ids.insert(primary_id);
            for it in &iloc_ref.items {
                used_ids.insert(it.item_id);
            }
            if let Some(ref ii) = parsed_iinf {
                for &id in &ii.item_ids {
                    used_ids.insert(id);
                }
            }
            if let Some(ref ir) = parsed_iref {
                for r in &ir.refs {
                    used_ids.insert(r.from_id);
                    for &t in &r.to_ids {
                        used_ids.insert(t);
                    }
                }
            }
            let exif_id = (1u32..=u32::MAX).find(|id| !used_ids.contains(id))?;
            let mut ii = parsed_iinf.take().unwrap_or(ParsedIinf {
                version: 0,
                flags: [0, 0, 0],
                entries: Vec::new(),
                item_ids: Vec::new(),
                exif_item_ids: Vec::new(),
            });
            ii.entries.push(build_infe_exif_box(exif_id));
            ii.item_ids.push(exif_id);
            ii.exif_item_ids.push(exif_id);
            parsed_iinf = Some(ii);

            let mut ir = parsed_iref.take().unwrap_or(ParsedIref {
                version: 0,
                flags: [0, 0, 0],
                refs: Vec::new(),
            });
            ir.refs.push(IrefEntry {
                ref_type: *b"cdsc",
                from_id: exif_id,
                to_ids: vec![primary_id],
            });
            parsed_iref = Some(ir);

            exif_payload_len = payload.len() as u64;
            let mdat_box = build_box_with_type(b"mdat", &payload)?;
            exif_mdat_hdr_len = (mdat_box.len() - payload.len()) as u64;
            exif_mdat = Some(mdat_box);
            new_exif_id = Some(exif_id);
            changed = true;
        }
    }

    if !changed {
        return None;
    }

    let new_iinf_bytes = match (&parsed_iinf, new_exif_id) {
        (Some(ii), Some(_)) => Some(serialize_iinf_box(ii)?),
        _ => None,
    };
    let new_iref_bytes = match (&parsed_iref, new_exif_id) {
        (Some(ir), Some(_)) => Some(serialize_iref_box(ir)?),
        _ => None,
    };

    // Precompute non-iloc child byte count inside `meta`
    let mut non_iloc_body_len = 4usize; // meta FullBox version+flags
    let mut replaced_iinf = false;
    let mut replaced_iref = false;
    for child in &meta_children {
        if iloc_sp_opt.is_some_and(|s| s.start == child.start) {
            continue;
        } else if iprp_sp_opt.is_some_and(|s| s.start == child.start) && patched_iprp.is_some() {
            non_iloc_body_len = non_iloc_body_len.checked_add(patched_iprp.as_ref().unwrap().len())?;
        } else if iinf_sp_opt.is_some_and(|s| s.start == child.start) && new_iinf_bytes.is_some() {
            non_iloc_body_len = non_iloc_body_len.checked_add(new_iinf_bytes.as_ref().unwrap().len())?;
            replaced_iinf = true;
        } else if iref_sp_opt.is_some_and(|s| s.start == child.start) && new_iref_bytes.is_some() {
            non_iloc_body_len = non_iloc_body_len.checked_add(new_iref_bytes.as_ref().unwrap().len())?;
            replaced_iref = true;
        } else {
            non_iloc_body_len = non_iloc_body_len.checked_add(child.end - child.start)?;
        }
    }
    if !replaced_iinf {
        if let Some(ref b) = new_iinf_bytes {
            non_iloc_body_len = non_iloc_body_len.checked_add(b.len())?;
        }
    }
    if !replaced_iref {
        if let Some(ref b) = new_iref_bytes {
            non_iloc_body_len = non_iloc_body_len.checked_add(b.len())?;
        }
    }

    // 4. Solve exact `iloc` relocation + width promotion via monotonic fixpoint loop
    let old_meta_len = meta_box.len() as i64;
    let (final_iloc_bytes, final_delta) = if let Some(ref base_iloc) = orig_iloc {
        // Validate existing extents do not overlap the `meta` box itself
        for it in &base_iloc.items {
            if it.construction_method == 0 && it.dref_idx == 0 {
                for ext in &it.extents {
                    let s = it.base_offset.checked_add(ext.offset)?;
                    let e = s.checked_add(ext.length)?;
                    if !(e <= meta_old_start || s >= meta_old_end) {
                        return None;
                    }
                }
            }
        }
        let mut ver = base_iloc.version;
        let mut off_sz = base_iloc.offset_size;
        let mut len_sz = base_iloc.length_size;
        let mut base_sz = base_iloc.base_offset_size;
        let idx_sz = base_iloc.index_size;

        if let Some(eid) = new_exif_id {
            if eid > u16::MAX as u32 || base_iloc.items.len() + 1 > u16::MAX as usize {
                ver = 2;
            }
            if off_sz == 0 && base_sz == 0 {
                off_sz = 4;
            }
            if len_sz == 0 {
                len_sz = 4;
            }
        }

        let mut solved: Option<(Vec<u8>, i64)> = None;
        for _ in 0..5 {
            // Check whether existing file-local extents shifting requires offset_size > 0
            let mut work = ParsedIloc {
                version: ver,
                flags: base_iloc.flags,
                offset_size: off_sz,
                length_size: len_sz,
                base_offset_size: base_sz,
                index_size: idx_sz,
                items: base_iloc.items.clone(),
            };
            if let Some(eid) = new_exif_id {
                work.items.push(IlocItem {
                    item_id: eid,
                    construction_method: 0,
                    dref_idx: 0,
                    base_offset: 0,
                    extents: vec![IlocExtent { index: 0, offset: 0, length: exif_payload_len }],
                });
            }
            // Compute provisional iloc serialized byte length (independent of concrete numeric values!)
            let prov_iloc_len = {
                let mut body_len = 6usize + if ver < 2 { 2 } else { 4 };
                for it in &work.items {
                    body_len += if ver < 2 { 2 } else { 4 };
                    if ver == 1 || ver == 2 {
                        body_len += 2;
                    }
                    body_len += 2 + (base_sz as usize) + 2;
                    let ext_stride = (if ver == 1 || ver == 2 { idx_sz as usize } else { 0 })
                        + (off_sz as usize)
                        + (len_sz as usize);
                    body_len += it.extents.len() * ext_stride;
                }
                box_encoded_len(body_len)?
            };
            let new_meta_len = box_encoded_len(non_iloc_body_len.checked_add(prov_iloc_len)?)?;
            let delta = new_meta_len as i64 - old_meta_len;

            // Relocate existing items & check width overflows
            let mut promoted = false;
            let orig_item_cnt = base_iloc.items.len();
            for it in &mut work.items[..orig_item_cnt] {
                if it.construction_method != 0 || it.dref_idx != 0 {
                    continue;
                }
                let shift_base = base_sz > 0 && it.base_offset >= meta_old_end;
                if shift_base {
                    let next_b = u64::try_from((it.base_offset as i128).checked_add(delta as i128)?).ok()?;
                    if base_sz == 4 && next_b > u32::MAX as u64 {
                        base_sz = 8;
                        promoted = true;
                    }
                    it.base_offset = next_b;
                }
                for ext in &mut it.extents {
                    if !shift_base {
                        let abs_s = it.base_offset.checked_add(ext.offset)?;
                        if abs_s >= meta_old_end {
                            if off_sz == 0 {
                                off_sz = 4;
                                promoted = true;
                            } else {
                                let next_o = u64::try_from((ext.offset as i128).checked_add(delta as i128)?).ok()?;
                                if off_sz == 4 && next_o > u32::MAX as u64 {
                                    off_sz = 8;
                                    promoted = true;
                                }
                                ext.offset = next_o;
                            }
                        }
                    }
                }
            }

            // Fill final EXIF extent offset (never relocated a second time!)
            if new_exif_id.is_some() {
                let exif_mdat_start = u64::try_from((orig_eof_for_exif as i128).checked_add(delta as i128)?).ok()?;
                let exif_abs_off = exif_mdat_start.checked_add(exif_mdat_hdr_len)?;
                let exif_item = work.items.last_mut().unwrap();
                if off_sz > 0 {
                    exif_item.base_offset = 0;
                    exif_item.extents[0].offset = exif_abs_off;
                    if off_sz == 4 && exif_abs_off > u32::MAX as u64 {
                        off_sz = 8;
                        promoted = true;
                    }
                } else {
                    exif_item.base_offset = exif_abs_off;
                    exif_item.extents[0].offset = 0;
                    if base_sz == 4 && exif_abs_off > u32::MAX as u64 {
                        base_sz = 8;
                        promoted = true;
                    }
                }
                if len_sz == 4 && exif_payload_len > u32::MAX as u64 {
                    len_sz = 8;
                    promoted = true;
                }
            }

            if !promoted {
                let ser = serialize_iloc_box(&work)?;
                debug_assert_eq!(ser.len(), prov_iloc_len);
                solved = Some((ser, delta));
                break;
            }
        }
        let (ser, d) = solved?;
        (Some(ser), d)
    } else {
        let new_meta_len = box_encoded_len(non_iloc_body_len)?;
        (None, new_meta_len as i64 - old_meta_len)
    };

    // 5. Assemble final `meta` box once with final exact child boxes
    let mut new_meta_body = Vec::with_capacity(non_iloc_body_len + final_iloc_bytes.as_ref().map_or(0, Vec::len));
    new_meta_body.extend_from_slice(&meta_box[meta.hdr_len..full_hdr_end]);
    let mut wrote_iinf = false;
    let mut wrote_iref = false;
    for child in &meta_children {
        if iloc_sp_opt.is_some_and(|s| s.start == child.start) && final_iloc_bytes.is_some() {
            new_meta_body.extend_from_slice(final_iloc_bytes.as_ref().unwrap());
        } else if iprp_sp_opt.is_some_and(|s| s.start == child.start) && patched_iprp.is_some() {
            new_meta_body.extend_from_slice(patched_iprp.as_ref().unwrap());
        } else if iinf_sp_opt.is_some_and(|s| s.start == child.start) && new_iinf_bytes.is_some() {
            new_meta_body.extend_from_slice(new_iinf_bytes.as_ref().unwrap());
            wrote_iinf = true;
        } else if iref_sp_opt.is_some_and(|s| s.start == child.start) && new_iref_bytes.is_some() {
            new_meta_body.extend_from_slice(new_iref_bytes.as_ref().unwrap());
            wrote_iref = true;
        } else {
            new_meta_body.extend_from_slice(&meta_box[child.start..child.end]);
        }
    }
    if !wrote_iinf {
        if let Some(ref b) = new_iinf_bytes {
            new_meta_body.extend_from_slice(b);
        }
    }
    if !wrote_iref {
        if let Some(ref b) = new_iref_bytes {
            new_meta_body.extend_from_slice(b);
        }
    }
    let new_meta = build_box_with_type(b"meta", &new_meta_body)?;
    debug_assert_eq!(new_meta.len() as i64 - old_meta_len, final_delta);
    Some((new_meta, exif_mdat, final_delta))
}

/// Patches a single top-level HEIF `meta` box to embed Display P3 ICC v4.3 (`colr` `prof`) +
/// matching `colr(nclx: 12,13,1,0)`. Safe for tail-patching when `meta` sits at EOF without EXIF.
pub fn patch_heif_meta_with_display_p3_icc(meta_box: &[u8]) -> Option<Vec<u8>> {
    let icc = build_display_p3_icc();
    let (new_meta, _, _) =
        build_patched_meta_and_exif_mdat(meta_box, 0, meta_box.len() as u64, meta_box.len() as u64, Some(&icc), true, None)?;
    Some(new_meta)
}

/// Patches a HEIF `meta` box with an arbitrary ICC profile blob inside a `colr` (`prof`) box.
pub fn patch_heif_meta_with_icc(meta_box: &[u8], icc_bytes: &[u8]) -> Option<Vec<u8>> {
    let (new_meta, _, _) =
        build_patched_meta_and_exif_mdat(meta_box, 0, meta_box.len() as u64, meta_box.len() as u64, Some(icc_bytes), false, None)?;
    Some(new_meta)
}

/// Zero-copy tail patcher for trailing-`meta` HEIC files (e.g. Android `MediaMuxer` output where
/// `meta` sits at `meta_file_offset .. EOF`): embeds Display P3 ICC + `nclx` AND optional EXIF 2.32
/// item (`BE32(6) || "Exif\0\0" || TIFF` in an appended trailing `mdat`), returning the exact
/// `patched_meta || mdat_exif` replacement tail to overwrite starting at `meta_file_offset`!
pub fn patch_heif_tail_with_display_p3_icc_and_exif(
    meta_box: &[u8],
    meta_file_offset: u64,
    exif_tiff: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let icc = build_display_p3_icc();
    let meta_end = meta_file_offset.checked_add(meta_box.len() as u64)?;
    let (new_meta, exif_mdat, _) = build_patched_meta_and_exif_mdat(
        meta_box,
        meta_file_offset,
        meta_end,
        meta_end,
        Some(&icc),
        true,
        exif_tiff,
    )?;
    let mut out = Vec::with_capacity(new_meta.len() + exif_mdat.as_ref().map_or(0, Vec::len));
    out.extend_from_slice(&new_meta);
    if let Some(md) = exif_mdat {
        out.extend_from_slice(&md);
    }
    Some(out)
}

/// Injects Display P3 ICC v4.3 (`colr` `prof`) + matching `colr(nclx: 12,13,1,0)` + optional
/// ISO/IEC 23008-12 `Exif` metadata item into a complete HEIF/HEIC byte buffer.
/// Handles trailing `meta`, front `meta`, multi-`mdat`, extended-size boxes, terminal size-0 boxes,
/// and `iloc` width/version promotion cleanly with zero circular offset dependencies.
pub fn inject_heif_display_p3_icc_and_exif(
    file_bytes: &[u8],
    exif_tiff: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let top = list_children(file_bytes, 0, file_bytes.len())?;
    let meta_sp = *top.iter().find(|b| &b.btype == b"meta")?;
    let icc = build_display_p3_icc();

    // If the terminal top-level box is a non-`meta` size-0 box and we are appending `mdat_exif`,
    // rewrite its size field to explicit length (in-place if <= u32::MAX, else fail cleanly).
    let last_box = *top.last()?;
    let mut fix_last_size_zero: Option<(usize, u32)> = None;
    if exif_tiff.is_some() && last_box.size_zero && last_box.start != meta_sp.start {
        let explicit = u32::try_from(last_box.end - last_box.start).ok()?;
        fix_last_size_zero = Some((last_box.start, explicit));
    }

    let (patched_meta, exif_mdat, delta) = build_patched_meta_and_exif_mdat(
        &file_bytes[meta_sp.start..meta_sp.end],
        meta_sp.start as u64,
        meta_sp.end as u64,
        file_bytes.len() as u64,
        Some(&icc),
        true,
        exif_tiff,
    )?;

    let out_len = usize::try_from(file_bytes.len() as i64 + delta).ok()?
        .checked_add(exif_mdat.as_ref().map_or(0, Vec::len))?;
    let mut out = Vec::with_capacity(out_len);
    out.extend_from_slice(&file_bytes[..meta_sp.start]);
    out.extend_from_slice(&patched_meta);
    out.extend_from_slice(&file_bytes[meta_sp.end..]);
    if let Some((orig_pos, explicit_sz)) = fix_last_size_zero {
        let new_pos = if orig_pos >= meta_sp.end {
            usize::try_from(orig_pos as i64 + delta).ok()?
        } else {
            orig_pos
        };
        out[new_pos..new_pos + 4].copy_from_slice(&explicit_sz.to_be_bytes());
    }
    if let Some(md) = exif_mdat {
        out.extend_from_slice(&md);
    }
    Some(out)
}

/// Injects Display P3 ICC v4.3 (`colr` `prof`) + matching `colr(nclx: 12,13,1,0)` into a complete
/// HEIF/HEIC byte buffer (without EXIF). Returns `None` if already tagged or malformed.
pub fn inject_heif_display_p3_icc(file_bytes: &[u8]) -> Option<Vec<u8>> {
    inject_heif_display_p3_icc_and_exif(file_bytes, None)
}

/// Extracts the primary item's EXIF TIFF payload (`"II*\0..."` or `"MM\0*..."`) from a HEIF/HEIC
/// container by resolving `pitm` -> `iref(cdsc)` -> `iinf(infe Exif)` -> `iloc` extents.
pub fn extract_heif_primary_exif_tiff(file_bytes: &[u8]) -> Option<Vec<u8>> {
    let top = list_children(file_bytes, 0, file_bytes.len())?;
    let meta_sp = *top.iter().find(|b| &b.btype == b"meta")?;
    let full_hdr_end = meta_sp.start.checked_add(meta_sp.hdr_len)?.checked_add(4)?;
    let mc = list_children(file_bytes, full_hdr_end, meta_sp.end)?;
    let pitm_sp = *mc.iter().find(|c| &c.btype == b"pitm")?;
    let primary_id = parse_pitm_id(&file_bytes[pitm_sp.start + pitm_sp.hdr_len..pitm_sp.end])?;
    let iinf_sp = *mc.iter().find(|c| &c.btype == b"iinf")?;
    let iref_sp = *mc.iter().find(|c| &c.btype == b"iref")?;
    let iloc_sp = *mc.iter().find(|c| &c.btype == b"iloc")?;

    let iinf = parse_iinf_box(&file_bytes[iinf_sp.start..iinf_sp.end])?;
    let iref = parse_iref_box(&file_bytes[iref_sp.start..iref_sp.end])?;
    let iloc = parse_iloc_box(&file_bytes[iloc_sp.start..iloc_sp.end])?;

    let exif_id = iref
        .refs
        .iter()
        .find(|r| {
            &r.ref_type == b"cdsc"
                && iinf.exif_item_ids.contains(&r.from_id)
                && r.to_ids.contains(&primary_id)
        })?
        .from_id;
    let item = iloc.items.iter().find(|it| it.item_id == exif_id)?;
    if item.construction_method != 0 || item.dref_idx != 0 || item.extents.is_empty() {
        return None;
    }
    let mut raw = Vec::new();
    for ext in &item.extents {
        let start = usize::try_from(item.base_offset.checked_add(ext.offset)?).ok()?;
        let len = usize::try_from(ext.length).ok()?;
        let end = start.checked_add(len)?;
        raw.extend_from_slice(file_bytes.get(start..end)?);
    }
    if raw.len() < 12 {
        return None;
    }
    let tiff_off = read_u32_be(&raw, 0)? as usize;
    let tiff_start = 4usize.checked_add(tiff_off)?;
    let tiff = raw.get(tiff_start..)?;
    if tiff.len() >= 8 && (&tiff[0..4] == b"II*\0" || &tiff[0..4] == b"MM\0*") {
        Some(tiff.to_vec())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg::build_heic_exif_tiff;
    use cam_core::{CfaPattern, OutputColorSpace, RawFormat};
    use cam_fixtures::default_radiometry;

    fn mk_box(btype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = (8 + payload.len()) as u32;
        let mut v = Vec::with_capacity(len as usize);
        v.extend_from_slice(&len.to_be_bytes());
        v.extend_from_slice(btype);
        v.extend_from_slice(payload);
        v
    }

    fn build_synthetic_heic(meta_before_mdat: bool) -> Vec<u8> {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat = mk_box(b"mdat", &[0xAAu8; 64]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let pitm = mk_box(b"pitm", &[0, 0, 0, 0, 0, 1]); // v0, primary_id=1
        // iinf v0, 1 entry: infe v2 id=1 type="hvc1"
        let infe1 = mk_box(b"infe", &[2, 0, 0, 0, 0, 1, 0, 0, b'h', b'v', b'c', b'1', 0]);
        let mut iinf_p = vec![0, 0, 0, 0, 0, 1];
        iinf_p.extend_from_slice(&infe1);
        let iinf = mk_box(b"iinf", &iinf_p);

        let hvcc = mk_box(b"hvcC", &[0u8; 32]);
        let ispe = mk_box(b"ispe", &[0, 0, 0, 0, 0, 0, 0x10, 0x00, 0, 0, 0x0C, 0x00]);
        let mut ipco_body = Vec::new();
        ipco_body.extend_from_slice(&hvcc);
        ipco_body.extend_from_slice(&ispe);
        let ipco = mk_box(b"ipco", &ipco_body);
        let ipma = mk_box(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 2, 0x81, 0x02]);
        let mut iprp_body = Vec::new();
        iprp_body.extend_from_slice(&ipco);
        iprp_body.extend_from_slice(&ipma);
        let iprp = mk_box(b"iprp", &iprp_body);
        let mdat_data_off = if meta_before_mdat { 0u32 } else { (ftyp.len() + 8) as u32 };
        let build_meta = |off: u32| {
            let mut iloc_p = vec![0, 0, 0, 0, 0x44, 0x00, 0, 1, 0, 1, 0, 0, 0, 1];
            iloc_p.extend_from_slice(&off.to_be_bytes());
            iloc_p.extend_from_slice(&64u32.to_be_bytes());
            let iloc = mk_box(b"iloc", &iloc_p);
            let mut mb = vec![0u8; 4];
            mb.extend_from_slice(&hdlr);
            mb.extend_from_slice(&iloc);
            mb.extend_from_slice(&iinf);
            mb.extend_from_slice(&pitm);
            mb.extend_from_slice(&iprp);
            mk_box(b"meta", &mb)
        };
        let mut file = Vec::new();
        file.extend_from_slice(&ftyp);
        if meta_before_mdat {
            let tmp = build_meta(0);
            let real_off = (ftyp.len() + tmp.len() + 8) as u32;
            file.extend_from_slice(&build_meta(real_off));
            file.extend_from_slice(&mdat);
        } else {
            file.extend_from_slice(&mdat);
            file.extend_from_slice(&build_meta(mdat_data_off));
        }
        file
    }

    #[test]
    fn injects_display_p3_colr_prof_and_is_idempotent() {
        for meta_first in [false, true] {
            let orig = build_synthetic_heic(meta_first);
            let patched = inject_heif_display_p3_icc(&orig).expect("inject P3 ICC");
            assert!(inject_heif_display_p3_icc(&patched).is_none());

            let top = list_children(&patched, 0, patched.len()).expect("top boxes");
            let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
            let mdat_sp = top.iter().find(|b| &b.btype == b"mdat").unwrap();
            let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();
            let iloc_sp = mc.iter().find(|b| &b.btype == b"iloc").unwrap();
            let iloc = parse_iloc_box(&patched[iloc_sp.start..iloc_sp.end]).unwrap();
            assert_eq!(iloc.items[0].extents[0].offset as usize, mdat_sp.start + 8);

            let iprp_sp = mc.iter().find(|b| &b.btype == b"iprp").unwrap();
            let ic = list_children(&patched, iprp_sp.start + 8, iprp_sp.end).unwrap();
            let ipco_sp = ic.iter().find(|b| &b.btype == b"ipco").unwrap();
            let props = list_children(&patched, ipco_sp.start + 8, ipco_sp.end).unwrap();
            assert_eq!(props.len(), 4);
            assert_eq!(&patched[props[2].start + 8..props[2].start + 12], b"nclx");
            assert_eq!(&patched[props[3].start + 8..props[3].start + 12], b"prof");
            assert_eq!(&patched[props[3].start + 12..props[3].end], build_display_p3_icc().as_slice());
        }
    }

    #[test]
    fn injects_exif_item_roundtrip_and_zero_copy_tail_patch_and_idempotency() {
        let mut rad = default_radiometry(4096, 3072, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        rad.orientation = 6; // HEIC EXIF must force Orientation = 1
        rad.focal_length_35mm = 23;
        rad.lens_model = "Rawstock Test 23mm f/1.68".into();
        rad.capture_subsec = "007".into();
        let tiff = build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3);

        for meta_first in [false, true] {
            let orig = build_synthetic_heic(meta_first);
            let patched = inject_heif_display_p3_icc_and_exif(&orig, Some(&tiff))
                .expect("inject P3 ICC + EXIF");
            // Idempotent: second call with both ICC & EXIF present returns None
            assert!(inject_heif_display_p3_icc_and_exif(&patched, Some(&tiff)).is_none());

            // Verify image mdat bytes remain intact at relocated iloc offset
            let top = list_children(&patched, 0, patched.len()).unwrap();
            let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
            let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();
            let iloc_sp = mc.iter().find(|b| &b.btype == b"iloc").unwrap();
            let iloc = parse_iloc_box(&patched[iloc_sp.start..iloc_sp.end]).unwrap();
            let img_item = iloc.items.iter().find(|it| it.item_id == 1).unwrap();
            let img_off = (img_item.base_offset + img_item.extents[0].offset) as usize;
            assert_eq!(&patched[img_off..img_off + 64], &[0xAAu8; 64]);

            // Verify round-trip EXIF extraction matches exact TIFF bytes and contains EXIF 2.32 tags
            let extracted = extract_heif_primary_exif_tiff(&patched).expect("extract EXIF");
            assert_eq!(extracted, tiff);
            assert!(extracted.windows(b"007\0".len()).any(|w| w == b"007\0"));
            assert!(extracted.windows(b"23mm f/1.68".len()).any(|w| w == b"23mm f/1.68"));

            // Verify zero-copy tail patch matches full-file patch byte-for-byte when meta is at EOF
            if !meta_first {
                let top_orig = list_children(&orig, 0, orig.len()).unwrap();
                let m0 = top_orig.iter().find(|b| &b.btype == b"meta").unwrap();
                let tail = patch_heif_tail_with_display_p3_icc_and_exif(
                    &orig[m0.start..m0.end],
                    m0.start as u64,
                    Some(&tiff),
                )
                .expect("tail patch");
                let mut assembled = orig[..m0.start].to_vec();
                assembled.extend_from_slice(&tail);
                assert_eq!(assembled, patched, "zero-copy tail patch must equal full-file patch");
            }
        }
    }

    #[test]
    fn rewrites_nclx_to_p3_and_handles_ipma_v1_and_multi_mdat_iloc() {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat1 = mk_box(b"mdat", &[0x11u8; 32]);
        let mdat2 = mk_box(b"mdat", &[0x22u8; 48]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let mut pitm_p = vec![1, 0, 0, 0];
        pitm_p.extend_from_slice(&70_000u32.to_be_bytes());
        let pitm = mk_box(b"pitm", &pitm_p);

        let hvcc = mk_box(b"hvcC", &[0u8; 16]);
        let nclx = mk_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0x00]);
        let mut ipco_body = Vec::new();
        ipco_body.extend_from_slice(&hvcc);
        ipco_body.extend_from_slice(&nclx);
        let ipco = mk_box(b"ipco", &ipco_body);

        let mut ipma_p = vec![1, 0, 0, 1, 0, 0, 0, 1];
        ipma_p.extend_from_slice(&70_000u32.to_be_bytes());
        ipma_p.push(2);
        ipma_p.extend_from_slice(&0x8001u16.to_be_bytes());
        ipma_p.extend_from_slice(&0x0002u16.to_be_bytes());
        let ipma = mk_box(b"ipma", &ipma_p);
        let mut iprp_body = Vec::new();
        iprp_body.extend_from_slice(&ipco);
        iprp_body.extend_from_slice(&ipma);
        let iprp = mk_box(b"iprp", &iprp_body);

        let mdat1_off = (ftyp.len() + 8) as u32;
        let build_meta = |mdat2_off: u32| {
            let mut iloc_p = vec![1, 0, 0, 0, 0x44, 0x40, 0, 3];
            for (id, dref, base_off, ext_len) in [
                (1u16, 0u16, mdat1_off, 32u32),
                (2u16, 0u16, mdat2_off, 48u32),
                (3u16, 1u16, mdat2_off, 48u32),
            ] {
                iloc_p.extend_from_slice(&id.to_be_bytes());
                iloc_p.extend_from_slice(&0u16.to_be_bytes());
                iloc_p.extend_from_slice(&dref.to_be_bytes());
                iloc_p.extend_from_slice(&base_off.to_be_bytes());
                iloc_p.extend_from_slice(&1u16.to_be_bytes());
                iloc_p.extend_from_slice(&0u32.to_be_bytes());
                iloc_p.extend_from_slice(&ext_len.to_be_bytes());
            }
            let iloc = mk_box(b"iloc", &iloc_p);
            let mut mb = vec![0u8; 4];
            mb.extend_from_slice(&hdlr);
            mb.extend_from_slice(&iloc);
            mb.extend_from_slice(&pitm);
            mb.extend_from_slice(&iprp);
            mk_box(b"meta", &mb)
        };
        let meta_tmp = build_meta(0);
        let mdat2_off_orig = (ftyp.len() + mdat1.len() + meta_tmp.len() + 8) as u32;
        let mut orig = Vec::new();
        orig.extend_from_slice(&ftyp);
        orig.extend_from_slice(&mdat1);
        orig.extend_from_slice(&build_meta(mdat2_off_orig));
        orig.extend_from_slice(&mdat2);

        let rad = default_radiometry(128, 96, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        let tiff = build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3);
        let patched = inject_heif_display_p3_icc_and_exif(&orig, Some(&tiff))
            .expect("patch multi-mdat HEIC + EXIF with primary_id=70000");

        let top = list_children(&patched, 0, patched.len()).unwrap();
        let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
        let mdat2_sp = top.iter().filter(|b| &b.btype == b"mdat").nth(1).unwrap();
        let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();

        let iloc_sp = mc.iter().find(|c| &c.btype == b"iloc").unwrap();
        let iloc = parse_iloc_box(&patched[iloc_sp.start..iloc_sp.end]).unwrap();
        assert_eq!(iloc.items[0].base_offset, mdat1_off as u64, "pre-meta mdat1 must NOT shift");
        assert_eq!(iloc.items[1].base_offset as usize, mdat2_sp.start + 8, "post-meta mdat2 MUST shift");
        assert_eq!(iloc.items[2].base_offset, mdat2_off_orig as u64, "external dref=1 must NOT shift");

        let extracted = extract_heif_primary_exif_tiff(&patched).expect("extract EXIF with v1 iref");
        assert_eq!(extracted, tiff);
    }

    #[test]
    fn iloc_offset_size_zero_addresses_exif_via_base_offset() {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat = mk_box(b"mdat", &[0x55u8; 32]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let pitm = mk_box(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let hvcc = mk_box(b"hvcC", &[0u8; 16]);
        let ipco = mk_box(b"ipco", &hvcc);
        let ipma = mk_box(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0x81]);
        let mut iprp_b = Vec::new();
        iprp_b.extend_from_slice(&ipco);
        iprp_b.extend_from_slice(&ipma);
        let iprp = mk_box(b"iprp", &iprp_b);
        // iloc v0: offset_size=0, length_size=4, base_offset_size=4
        let mut iloc_p = vec![0, 0, 0, 0, 0x04, 0x40, 0, 1, 0, 1, 0, 0];
        iloc_p.extend_from_slice(&((ftyp.len() + 8) as u32).to_be_bytes());
        iloc_p.extend_from_slice(&1u16.to_be_bytes());
        iloc_p.extend_from_slice(&32u32.to_be_bytes());
        let iloc = mk_box(b"iloc", &iloc_p);
        let mut mb = vec![0u8; 4];
        mb.extend_from_slice(&hdlr);
        mb.extend_from_slice(&iloc);
        mb.extend_from_slice(&pitm);
        mb.extend_from_slice(&iprp);
        let meta = mk_box(b"meta", &mb);
        let mut orig = Vec::new();
        orig.extend_from_slice(&ftyp);
        orig.extend_from_slice(&mdat);
        orig.extend_from_slice(&meta);

        let rad = default_radiometry(64, 64, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        let tiff = build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3);
        let patched = inject_heif_display_p3_icc_and_exif(&orig, Some(&tiff)).unwrap();
        let extracted = extract_heif_primary_exif_tiff(&patched).expect("offset_size=0 EXIF extract");
        assert_eq!(extracted, tiff);
    }

    #[test]
    fn non_primary_icc_does_not_suppress_primary_injection_and_missing_iprp_fails_closed() {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat = mk_box(b"mdat", &[0x55u8; 32]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let pitm = mk_box(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let hvcc = mk_box(b"hvcC", &[0u8; 16]);
        // Prop 2 is a colr(prof) associated ONLY with auxiliary item_id=2 (NOT primary item_id=1!)
        let aux_colr = build_colr_prof_box(&[0u8; 128]);
        let mut ipco_b = Vec::new();
        ipco_b.extend_from_slice(&hvcc);
        ipco_b.extend_from_slice(&aux_colr);
        let ipco = mk_box(b"ipco", &ipco_b);
        // ipma v0: entry 0 = item 1 -> [prop 1]; entry 1 = item 2 -> [prop 2]
        let ipma = mk_box(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 1, 0x81, 0, 2, 1, 0x02]);
        let mut iprp_b = Vec::new();
        iprp_b.extend_from_slice(&ipco);
        iprp_b.extend_from_slice(&ipma);
        let iprp = mk_box(b"iprp", &iprp_b);
        let mut iloc_p = vec![0, 0, 0, 0, 0x44, 0x00, 0, 1, 0, 1, 0, 0];
        iloc_p.extend_from_slice(&1u16.to_be_bytes());
        iloc_p.extend_from_slice(&((ftyp.len() + 8) as u32).to_be_bytes());
        iloc_p.extend_from_slice(&32u32.to_be_bytes());
        let iloc = mk_box(b"iloc", &iloc_p);
        let mut mb = vec![0u8; 4];
        mb.extend_from_slice(&hdlr);
        mb.extend_from_slice(&iloc);
        mb.extend_from_slice(&pitm);
        mb.extend_from_slice(&iprp);
        let meta = mk_box(b"meta", &mb);
        let mut orig = Vec::new();
        orig.extend_from_slice(&ftyp);
        orig.extend_from_slice(&mdat);
        orig.extend_from_slice(&meta);

        let rad = default_radiometry(64, 64, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        let tiff = build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3);
        let patched = inject_heif_display_p3_icc_and_exif(&orig, Some(&tiff))
            .expect("must inject Display P3 ICC onto primary item even when aux item has ICC");
        let top = list_children(&patched, 0, patched.len()).unwrap();
        let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
        let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();
        let iprp_sp = mc.iter().find(|b| &b.btype == b"iprp").unwrap();
        let iprp_c = list_children(&patched, iprp_sp.start + 8, iprp_sp.end).unwrap();
        let ipco_sp = iprp_c.iter().find(|b| &b.btype == b"ipco").unwrap();
        let ipma_sp = iprp_c.iter().find(|b| &b.btype == b"ipma").unwrap();
        let props = list_children(&patched, ipco_sp.start + 8, ipco_sp.end).unwrap();
        let primary_props = primary_item_prop_indices(&patched[ipma_sp.start..ipma_sp.end], 1).unwrap();
        let primary_has_prof = props.iter().enumerate().any(|(i, p)| {
            primary_props.contains(&((i + 1) as u16))
                && &p.btype == b"colr"
                && &patched[p.start + p.hdr_len..p.start + p.hdr_len + 4] == b"prof"
        });
        assert!(primary_has_prof, "primary item 1 must have Display P3 colr(prof) associated in ipma");

        // Missing iprp must fail-closed (None) even when EXIF is requested!
        let mut mb_no_iprp = vec![0u8; 4];
        mb_no_iprp.extend_from_slice(&hdlr);
        mb_no_iprp.extend_from_slice(&iloc);
        mb_no_iprp.extend_from_slice(&pitm);
        let meta_no_iprp = mk_box(b"meta", &mb_no_iprp);
        let mut orig_no_iprp = Vec::new();
        orig_no_iprp.extend_from_slice(&ftyp);
        orig_no_iprp.extend_from_slice(&mdat);
        orig_no_iprp.extend_from_slice(&meta_no_iprp);
        assert!(
            inject_heif_display_p3_icc_and_exif(&orig_no_iprp, Some(&tiff)).is_none(),
            "missing iprp must fail-closed when Display P3 ICC injection is requested"
        );
    }

    #[test]
    fn foreign_primary_icc_replaced_and_auxiliary_or_shared_nclx_isolated() {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat = mk_box(b"mdat", &[0x77u8; 32]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let pitm = mk_box(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let hvcc = mk_box(b"hvcC", &[0u8; 16]);
        // Prop 2: foreign/malformed colr(rICC) associated with primary item 1
        let foreign_ricc = mk_box(b"colr", &[b'r', b'I', b'C', b'C', 0, 0, 0, 0]);
        // Prop 3: BT.709 colr(nclx) associated ONLY with auxiliary item 2
        let aux_bt709_nclx = mk_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0x00]);
        // Prop 4: BT.709 colr(nclx) SHARED between primary item 1 and auxiliary item 2
        let shared_bt709_nclx = mk_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0x00]);
        let mut ipco_b = Vec::new();
        ipco_b.extend_from_slice(&hvcc);
        ipco_b.extend_from_slice(&foreign_ricc);
        ipco_b.extend_from_slice(&aux_bt709_nclx);
        ipco_b.extend_from_slice(&shared_bt709_nclx);
        let ipco = mk_box(b"ipco", &ipco_b);
        // ipma v0: item 1 -> [1, 2, 4]; item 2 -> [3, 4]
        let ipma = mk_box(
            b"ipma",
            &[0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 3, 0x81, 0x02, 0x04, 0, 2, 2, 0x03, 0x04],
        );
        let mut iprp_b = Vec::new();
        iprp_b.extend_from_slice(&ipco);
        iprp_b.extend_from_slice(&ipma);
        let iprp = mk_box(b"iprp", &iprp_b);
        let mut iloc_p = vec![0, 0, 0, 0, 0x44, 0x00, 0, 1, 0, 1, 0, 0];
        iloc_p.extend_from_slice(&1u16.to_be_bytes());
        iloc_p.extend_from_slice(&((ftyp.len() + 8) as u32).to_be_bytes());
        iloc_p.extend_from_slice(&32u32.to_be_bytes());
        let iloc = mk_box(b"iloc", &iloc_p);
        let mut mb = vec![0u8; 4];
        mb.extend_from_slice(&hdlr);
        mb.extend_from_slice(&iloc);
        mb.extend_from_slice(&pitm);
        mb.extend_from_slice(&iprp);
        let meta = mk_box(b"meta", &mb);
        let mut orig = Vec::new();
        orig.extend_from_slice(&ftyp);
        orig.extend_from_slice(&mdat);
        orig.extend_from_slice(&meta);

        let rad = default_radiometry(64, 64, CfaPattern::Rggb, RawFormat::Raw10Mipi);
        let tiff = build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3);
        let patched = inject_heif_display_p3_icc_and_exif(&orig, Some(&tiff))
            .expect("must replace foreign primary ICC and add dedicated primary P3 nclx");
        assert!(
            inject_heif_display_p3_icc_and_exif(&patched, Some(&tiff)).is_none(),
            "second pass must be strictly idempotent once primary has exact Display P3 prof+nclx and EXIF"
        );

        let top = list_children(&patched, 0, patched.len()).unwrap();
        let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
        let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();
        let iprp_sp = mc.iter().find(|b| &b.btype == b"iprp").unwrap();
        let iprp_c = list_children(&patched, iprp_sp.start + 8, iprp_sp.end).unwrap();
        let ipco_sp = iprp_c.iter().find(|b| &b.btype == b"ipco").unwrap();
        let ipma_sp = iprp_c.iter().find(|b| &b.btype == b"ipma").unwrap();
        let props = list_children(&patched, ipco_sp.start + 8, ipco_sp.end).unwrap();
        let (primary_props, other_props) =
            item_prop_associations(&patched[ipma_sp.start..ipma_sp.end], 1).unwrap();

        // Auxiliary item 2 MUST retain original untouched BT.709 nclx at props 3 and 4!
        assert!(other_props.contains(&3) && other_props.contains(&4));
        assert_eq!(&patched[props[2].start..props[2].end], aux_bt709_nclx.as_slice());
        assert_eq!(&patched[props[3].start..props[3].end], shared_bt709_nclx.as_slice());

        // Primary item 1 MUST have detached foreign prop 2 and shared BT.709 prop 4!
        assert!(!primary_props.contains(&2), "foreign rICC must be detached from primary item");
        assert!(!primary_props.contains(&4), "shared BT.709 nclx must be detached from primary item");

        // Primary item 1 MUST associate ONLY canonical Display P3 nclx and exact Display P3 prof!
        let expected_p3_nclx = build_colr_nclx_box(CicpNclx::DISPLAY_P3_SDR_LIMITED);
        let expected_p3_icc = build_display_p3_icc();
        let mut p1_prof_count = 0usize;
        let mut p1_nclx_count = 0usize;
        for &idx in &primary_props {
            let p = props[(idx - 1) as usize];
            if &p.btype == b"colr" {
                let ct = &patched[p.start + p.hdr_len..p.start + p.hdr_len + 4];
                if ct == b"prof" {
                    assert_eq!(&patched[p.start + p.hdr_len + 4..p.end], expected_p3_icc.as_slice());
                    p1_prof_count += 1;
                } else if ct == b"nclx" {
                    assert_eq!(&patched[p.start..p.end], expected_p3_nclx.as_slice());
                    p1_nclx_count += 1;
                } else {
                    panic!("unexpected primary colr type: {:?}", ct);
                }
            }
        }
        assert_eq!(p1_prof_count, 1, "primary item must have exactly one Display P3 prof");
        assert_eq!(p1_nclx_count, 1, "primary item must have exactly one Display P3 nclx");
    }

    #[test]
    fn multi_ipma_auxiliary_nclx_is_preserved_and_primary_gets_dedicated_p3() {
        let ftyp = mk_box(b"ftyp", b"heic\0\0\0\0mif1heic");
        let mdat = mk_box(b"mdat", &[0x88u8; 32]);
        let hdlr = mk_box(b"hdlr", &[0u8; 25]);
        let pitm = mk_box(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let hvcc = mk_box(b"hvcC", &[0u8; 16]);
        // Prop 2 is a BT.709 colr(nclx) referenced by item 1 in ipma #1 AND by item 2 in ipma #2!
        let shared_bt709_nclx = mk_box(b"colr", &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1, 0x00]);
        let mut ipco_b = Vec::new();
        ipco_b.extend_from_slice(&hvcc);
        ipco_b.extend_from_slice(&shared_bt709_nclx);
        let ipco = mk_box(b"ipco", &ipco_b);
        // Two distinct ipma boxes inside iprp:
        let ipma1 = mk_box(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 2, 0x81, 0x02]);
        let ipma2 = mk_box(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 1, 0x02]);
        let mut iprp_b = Vec::new();
        iprp_b.extend_from_slice(&ipco);
        iprp_b.extend_from_slice(&ipma1);
        iprp_b.extend_from_slice(&ipma2);
        let iprp = mk_box(b"iprp", &iprp_b);
        let mut iloc_p = vec![0, 0, 0, 0, 0x44, 0x00, 0, 1, 0, 1, 0, 0];
        iloc_p.extend_from_slice(&1u16.to_be_bytes());
        iloc_p.extend_from_slice(&((ftyp.len() + 8) as u32).to_be_bytes());
        iloc_p.extend_from_slice(&32u32.to_be_bytes());
        let iloc = mk_box(b"iloc", &iloc_p);
        let mut mb = vec![0u8; 4];
        mb.extend_from_slice(&hdlr);
        mb.extend_from_slice(&iloc);
        mb.extend_from_slice(&pitm);
        mb.extend_from_slice(&iprp);
        let meta = mk_box(b"meta", &mb);
        let mut orig = Vec::new();
        orig.extend_from_slice(&ftyp);
        orig.extend_from_slice(&mdat);
        orig.extend_from_slice(&meta);

        let patched = inject_heif_display_p3_icc(&orig).expect("patch multi-ipma HEIC");
        assert!(inject_heif_display_p3_icc(&patched).is_none(), "second pass must be idempotent");

        let top = list_children(&patched, 0, patched.len()).unwrap();
        let meta_sp = top.iter().find(|b| &b.btype == b"meta").unwrap();
        let mc = list_children(&patched, meta_sp.start + 12, meta_sp.end).unwrap();
        let iprp_sp = mc.iter().find(|b| &b.btype == b"iprp").unwrap();
        let iprp_c = list_children(&patched, iprp_sp.start + 8, iprp_sp.end).unwrap();
        let ipco_sp = iprp_c.iter().find(|b| &b.btype == b"ipco").unwrap();
        let props = list_children(&patched, ipco_sp.start + 8, ipco_sp.end).unwrap();
        let mut primary_props = HashSet::new();
        let mut other_props = HashSet::new();
        for sp in iprp_c.iter().filter(|c| &c.btype == b"ipma") {
            let (p, o) = item_prop_associations(&patched[sp.start..sp.end], 1).unwrap();
            primary_props.extend(p);
            other_props.extend(o);
        }

        // Prop 2 (referenced by item 2 in ipma #2) MUST remain untouched BT.709!
        assert!(other_props.contains(&2));
        assert_eq!(&patched[props[1].start..props[1].end], shared_bt709_nclx.as_slice());
        // Item 1 MUST have detached prop 2 and acquired dedicated Display P3 nclx + prof!
        assert!(!primary_props.contains(&2));
        let expected_p3_nclx = build_colr_nclx_box(CicpNclx::DISPLAY_P3_SDR_LIMITED);
        let expected_p3_icc = build_display_p3_icc();
        assert!(primary_props.iter().any(|&i| &patched[props[(i - 1) as usize].start..props[(i - 1) as usize].end] == expected_p3_nclx.as_slice()));
        assert!(primary_props.iter().any(|&i| {
            let p = props[(i - 1) as usize];
            &p.btype == b"colr" && &patched[p.start + p.hdr_len..p.start + p.hdr_len + 4] == b"prof"
                && &patched[p.start + p.hdr_len + 4..p.end] == expected_p3_icc.as_slice()
        }));
    }
}
