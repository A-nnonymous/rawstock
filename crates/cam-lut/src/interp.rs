use crate::cube::{Lut1D, Lut3D};
use cam_colorimetry::{
    apple_log_encode_f64, apply_luma_schlick_linear, flog2_encode_f64, linear_to_srgb_oetf,
    project_to_gamut_const_luma_space, slog3_encode_f64, srgb_oetf_to_linear, CatMethod,
    GamutSpace,
};
use cam_core::{CamError, CamResult, LogSpace, OutputColorSpace};
use half::f16;
use sha2::{Digest, Sha256};

#[inline]
fn to_gamut(space: OutputColorSpace) -> GamutSpace {
    match space {
        OutputColorSpace::DisplayP3 => GamutSpace::DisplayP3,
        OutputColorSpace::Srgb => GamutSpace::Srgb,
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn sample_1d(shaper: &Lut1D, rgb: [f32; 3]) -> [f32; 3] {
    let last = (shaper.size - 1) as f32;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let denom = (shaper.domain_max[c] - shaper.domain_min[c]).max(1e-6);
        let u = ((rgb[c] - shaper.domain_min[c]) / denom).clamp(0.0, 1.0) * last;
        let i0 = u.floor() as usize;
        let i1 = (i0 + 1).min(shaper.size - 1);
        let f = u - i0 as f32;
        out[c] = shaper.data[i0][c] + (shaper.data[i1][c] - shaper.data[i0][c]) * f;
    }
    out
}

/// Converts linear RGB from `src_space` (`DisplayP3` / `Srgb`) into `log_space`'s canonical
/// cinema primary gamut (`Rec2020` for `AppleLog`/`FLog2`, `SGamut3Cine` for `SLog3`) and applies
/// the exact log shaper — preserving `AppleLog`'s negative toe `[APPLE_LOG_R0, 0.0)` without clamping!
pub fn apply_log_shaper_from_space(
    linear_rgb: [f32; 3],
    src_space: OutputColorSpace,
    log_space: LogSpace,
    custom_1d: Option<&Lut1D>,
) -> [f32; 3] {
    let target_gamut = match log_space {
        LogSpace::AppleLog | LogSpace::FLog2 => Some(GamutSpace::Rec2020),
        LogSpace::SLog3 => Some(GamutSpace::SGamut3Cine),
        LogSpace::Custom1D => None,
    };
    let rgb = if let Some(dst) = target_gamut {
        let m = to_gamut(src_space).convert_to_f32(dst, CatMethod::Bradford);
        [
            m[0][0] * linear_rgb[0] + m[0][1] * linear_rgb[1] + m[0][2] * linear_rgb[2],
            m[1][0] * linear_rgb[0] + m[1][1] * linear_rgb[1] + m[1][2] * linear_rgb[2],
            m[2][0] * linear_rgb[0] + m[2][1] * linear_rgb[1] + m[2][2] * linear_rgb[2],
        ]
    } else {
        linear_rgb
    };
    apply_log_shaper(rgb, log_space, custom_1d)
}

/// Applies Mode B Log Shaper encoding (maps scene-linear values already in the log profile's
/// native primaries into `[0, 1]`). Delegates exact curves to `cam-colorimetry`.
pub fn apply_log_shaper(linear_rgb: [f32; 3], log_space: LogSpace, custom_1d: Option<&Lut1D>) -> [f32; 3] {
    if log_space == LogSpace::Custom1D {
        if let Some(s) = custom_1d {
            return sample_1d(s, linear_rgb);
        }
    }
    let encode = |x: f32| -> f32 {
        match log_space {
            LogSpace::AppleLog => apple_log_encode_f64(x as f64) as f32,
            LogSpace::SLog3 => slog3_encode_f64(x as f64) as f32,
            LogSpace::FLog2 => flog2_encode_f64(x as f64) as f32,
            LogSpace::Custom1D => (x.max(0.0).powf(1.0 / 2.2)).clamp(0.0, 1.0),
        }
    };
    [encode(linear_rgb[0]), encode(linear_rgb[1]), encode(linear_rgb[2])]
}

/// Folds an optional `.cube` `LUT_1D_SIZE` shaper directly into a GPU-uploadable 3D LUT
/// over the shaper's input range (`shaper.domain_min .. shaper.domain_max`), giving bit-exact
/// `Custom1D` parity between CPU and GPU Pass 2 without an extra GPU texture binding!
pub fn fold_custom_1d_shaper(lut: &Lut3D) -> Lut3D {
    let Some(shaper) = lut.shaper_1d.as_ref() else {
        return lut.clone();
    };
    let size = lut.size.clamp(2, 65);
    let denom = (size - 1) as f32;
    let mut data = Vec::with_capacity(size * size * size);
    let mut hasher = Sha256::new();
    hasher.update(lut.sha256.as_bytes());
    hasher.update(b":folded1d");
    for b in 0..size {
        let bv = shaper.domain_min[2] + (b as f32 / denom) * (shaper.domain_max[2] - shaper.domain_min[2]);
        for g in 0..size {
            let gv = shaper.domain_min[1] + (g as f32 / denom) * (shaper.domain_max[1] - shaper.domain_min[1]);
            for r in 0..size {
                let rv = shaper.domain_min[0] + (r as f32 / denom) * (shaper.domain_max[0] - shaper.domain_min[0]);
                let shaped = sample_1d(shaper, [rv, gv, bv]);
                let out = sample_tetrahedral(lut, shaped);
                for &v in &out {
                    hasher.update(v.to_le_bytes());
                }
                data.push(out);
            }
        }
    }
    Lut3D {
        title: lut.title.clone(),
        size,
        domain_min: shaper.domain_min,
        domain_max: shaper.domain_max,
        detected_space: lut.detected_space,
        detected_log_space: None,
        shaper_1d: None,
        data,
        sha256: format!("{:x}", hasher.finalize()),
        preserve_curve: lut.preserve_curve,
        anchor_midgray: lut.anchor_midgray,
        film_halation: lut.film_halation,
        film_grain: lut.film_grain,
    }
}

#[inline]
fn normalize_coord(lut: &Lut3D, rgb: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let denom = (lut.domain_max[c] - lut.domain_min[c]).max(1e-6);
        out[c] = ((rgb[c] - lut.domain_min[c]) / denom).clamp(0.0, 1.0);
    }
    out
}

#[inline]
fn fetch(lut: &Lut3D, r: usize, g: usize, b: usize) -> [f32; 3] {
    lut.data[(b * lut.size + g) * lut.size + r]
}

/// Exact 6-tetrahedra Tetrahedral interpolation (4 lookups + 3 FMAs, preserves neutral gray axis).
pub fn sample_tetrahedral(lut: &Lut3D, rgb: [f32; 3]) -> [f32; 3] {
    let uvw = normalize_coord(lut, rgb);
    let max_idx = lut.size - 1;
    let s = max_idx as f32;
    let rf = uvw[0] * s;
    let gf = uvw[1] * s;
    let bf = uvw[2] * s;
    let r0 = (rf.floor() as usize).min(max_idx);
    let g0 = (gf.floor() as usize).min(max_idx);
    let b0 = (bf.floor() as usize).min(max_idx);
    let r1 = (r0 + 1).min(max_idx);
    let g1 = (g0 + 1).min(max_idx);
    let b1 = (b0 + 1).min(max_idx);
    let dr = rf - r0 as f32;
    let dg = gf - g0 as f32;
    let db = bf - b0 as f32;

    let c000 = fetch(lut, r0, g0, b0);
    let c111 = fetch(lut, r1, g1, b1);

    let (ca, cb, wa, wb, wc) = if dr >= dg {
        if dg >= db {
            (fetch(lut, r1, g0, b0), fetch(lut, r1, g1, b0), dr, dg, db)
        } else if dr >= db {
            (fetch(lut, r1, g0, b0), fetch(lut, r1, g0, b1), dr, db, dg)
        } else {
            (fetch(lut, r0, g0, b1), fetch(lut, r1, g0, b1), db, dr, dg)
        }
    } else if db >= dg {
        (fetch(lut, r0, g0, b1), fetch(lut, r0, g1, b1), db, dg, dr)
    } else if db >= dr {
        (fetch(lut, r0, g1, b0), fetch(lut, r0, g1, b1), dg, db, dr)
    } else {
        (fetch(lut, r0, g1, b0), fetch(lut, r1, g1, b0), dg, dr, db)
    };

    // Exact 3-FMA tetrahedral form matching WGSL pass2 shader
    [
        c000[0] + wa * (ca[0] - c000[0]) + wb * (cb[0] - ca[0]) + wc * (c111[0] - cb[0]),
        c000[1] + wa * (ca[1] - c000[1]) + wb * (cb[1] - ca[1]) + wc * (c111[1] - cb[1]),
        c000[2] + wa * (ca[2] - c000[2]) + wb * (cb[2] - ca[2]) + wc * (c111[2] - cb[2]),
    ]
}

/// Standard trilinear interpolation (matches GPU hardware `texture_3d` preview sampling).
pub fn sample_trilinear(lut: &Lut3D, rgb: [f32; 3]) -> [f32; 3] {
    let uvw = normalize_coord(lut, rgb);
    let max_idx = lut.size - 1;
    let s = max_idx as f32;
    let rf = uvw[0] * s;
    let gf = uvw[1] * s;
    let bf = uvw[2] * s;
    let r0 = (rf.floor() as usize).min(max_idx);
    let g0 = (gf.floor() as usize).min(max_idx);
    let b0 = (bf.floor() as usize).min(max_idx);
    let r1 = (r0 + 1).min(max_idx);
    let g1 = (g0 + 1).min(max_idx);
    let b1 = (b0 + 1).min(max_idx);
    let dr = rf - r0 as f32;
    let dg = gf - g0 as f32;
    let db = bf - b0 as f32;

    let c00 = lerp3(fetch(lut, r0, g0, b0), fetch(lut, r1, g0, b0), dr);
    let c10 = lerp3(fetch(lut, r0, g1, b0), fetch(lut, r1, g1, b0), dr);
    let c01 = lerp3(fetch(lut, r0, g0, b1), fetch(lut, r1, g0, b1), dr);
    let c11 = lerp3(fetch(lut, r0, g1, b1), fetch(lut, r1, g1, b1), dr);
    lerp3(lerp3(c00, c10, dg), lerp3(c01, c11, dg), db)
}

#[inline]
fn srgb_oetf_to_lin(v: f32) -> f32 {
    srgb_oetf_to_linear(v)
}

#[inline]
fn lin_to_srgb_oetf(v: f32) -> f32 {
    linear_to_srgb_oetf(v)
}

#[inline]
fn project_to_gamut_const_luma(c: [f32; 3], space: cam_core::OutputColorSpace) -> [f32; 3] {
    project_to_gamut_const_luma_space(c, 1.0, to_gamut(space))
}

#[inline]
fn apply_schlick_luma_bias_lin(lin: [f32; 3], g: f32, space: cam_core::OutputColorSpace) -> [f32; 3] {
    apply_luma_schlick_linear(lin, g, to_gamut(space))
}

#[inline]
fn convert_lin_space(lin: [f32; 3], from: cam_core::OutputColorSpace, to: cam_core::OutputColorSpace) -> [f32; 3] {
    if from == to {
        return lin;
    }
    let l = [lin[0] as f64, lin[1] as f64, lin[2] as f64];
    let m = match (from, to) {
        (cam_core::OutputColorSpace::DisplayP3, cam_core::OutputColorSpace::Srgb) => {
            cam_core::DISPLAY_P3_TO_SRGB_LINEAR
        }
        (cam_core::OutputColorSpace::Srgb, cam_core::OutputColorSpace::DisplayP3) => {
            cam_core::SRGB_TO_DISPLAY_P3_LINEAR
        }
        _ => return lin,
    };
    let conv = [
        (m[0][0] * l[0] + m[0][1] * l[1] + m[0][2] * l[2]) as f32,
        (m[1][0] * l[0] + m[1][1] * l[1] + m[1][2] * l[2]) as f32,
        (m[2][0] * l[0] + m[2][1] * l[1] + m[2][2] * l[2]) as f32,
    ];
    project_to_gamut_const_luma(conv, to)
}

#[inline]
fn convert_oetf_space(rgb: [f32; 3], from: cam_core::OutputColorSpace, to: cam_core::OutputColorSpace) -> [f32; 3] {
    if from == to {
        return rgb;
    }
    let lin = [
        srgb_oetf_to_lin(rgb[0]),
        srgb_oetf_to_lin(rgb[1]),
        srgb_oetf_to_lin(rgb[2]),
    ];
    let conv = convert_lin_space(lin, from, to);
    [
        lin_to_srgb_oetf(conv[0]),
        lin_to_srgb_oetf(conv[1]),
        lin_to_srgb_oetf(conv[2]),
    ]
}

/// Mode C: Multi-basis scene-adaptive blend of 2..N LUTs (resamples via tetrahedral if sizes differ,
/// folds each LUT's opt-in Schlick mid-gray anchor cleanly before blending, and unifies mixed
/// Display P3 / sRGB LUT spaces via constant-luminance gamut projection).
pub fn blend_luts(inputs: &[(&Lut3D, f32)], target_size: usize, title: &str) -> CamResult<Lut3D> {
    if inputs.is_empty() {
        return Err(CamError::InvalidArgument("blend_luts requires at least one LUT".into()));
    }
    let w_sum: f32 = inputs.iter().map(|(_, w)| (*w).max(0.0)).sum();
    if w_sum <= 1e-6 {
        return Ok(inputs[0].0.clone());
    }
    // Unify to DisplayP3 if any active input is DisplayP3, otherwise Srgb.
    let target_space = if inputs
        .iter()
        .any(|(l, w)| *w > 0.0 && l.effective_space() == cam_core::OutputColorSpace::DisplayP3)
    {
        cam_core::OutputColorSpace::DisplayP3
    } else {
        cam_core::OutputColorSpace::Srgb
    };
    let biases: Vec<f32> = inputs.iter().map(|(l, _)| l.midgray_oetf_bias_g()).collect();
    let size = target_size.clamp(2, 65);
    let denom = (size - 1) as f32;
    let mut data = vec![[0.0f32; 3]; size * size * size];
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let rgb = [r as f32 / denom, g as f32 / denom, b as f32 / denom];
                let rgb_lin = [
                    srgb_oetf_to_lin(rgb[0]),
                    srgb_oetf_to_lin(rgb[1]),
                    srgb_oetf_to_lin(rgb[2]),
                ];
                let mut acc = [0.0f32; 3];
                for (idx, &(lut, w)) in inputs.iter().enumerate() {
                    let wn = w.max(0.0) / w_sum;
                    if wn == 0.0 {
                        continue;
                    }
                    let lut_space = lut.effective_space();
                    let bias_g = biases[idx];
                    let has_bias = (0.1..0.999).contains(&bias_g);
                    let non_default_dom = lut.domain_min != [0.0; 3] || lut.domain_max != [1.0; 3];
                    let s = if lut_space == target_space
                        && lut.size == size
                        && !non_default_dom
                        && !has_bias
                    {
                        lut.data[(b * size + g) * size + r]
                    } else {
                        // Match prepare_lut_input_from_linear order: apply Schlick bias in target_space,
                        // then constant-luminance gamut projection to lut_space.
                        let mut in_lin = rgb_lin;
                        if has_bias {
                            in_lin = apply_schlick_luma_bias_lin(in_lin, bias_g, target_space);
                        }
                        in_lin = convert_lin_space(in_lin, target_space, lut_space);
                        let in_c = [
                            lin_to_srgb_oetf(in_lin[0]),
                            lin_to_srgb_oetf(in_lin[1]),
                            lin_to_srgb_oetf(in_lin[2]),
                        ];
                        let out_c = sample_tetrahedral(lut, in_c);
                        convert_oetf_space(out_c, lut_space, target_space)
                    };
                    acc[0] += s[0] * wn;
                    acc[1] += s[1] * wn;
                    acc[2] += s[2] * wn;
                }
                data[(b * size + g) * size + r] = acc;
            }
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    for &(lut, w) in inputs {
        if w > 0.0 {
            hasher.update(lut.sha256.as_bytes());
            hasher.update(w.to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    let hex16: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
    Ok(Lut3D {
        title: title.to_string(),
        size,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        detected_space: Some(target_space),
        detected_log_space: None,
        shaper_1d: None,
        data,
        sha256: format!("blend-{hex16}"),
        // Each input's Schlick bias has already been folded accurately into the blended table.
        preserve_curve: true,
        anchor_midgray: false,
        film_halation: 0.0,
        film_grain: 0.0,
    })
}

/// Packs a 3D LUT into tightly packed `Rgba16Float` bytes (32^3 = 256 KiB, 33^3 = ~281 KiB)
/// for Adreno L2 / texture_3d hardware sampling.
pub fn pack_rgba16f(lut: &Lut3D) -> Vec<u8> {
    let one = f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut out = Vec::with_capacity(lut.data.len() * 8);
    for p in &lut.data {
        out.extend_from_slice(&f16::from_f32(p[0]).to_bits().to_le_bytes());
        out.extend_from_slice(&f16::from_f32(p[1]).to_bits().to_le_bytes());
        out.extend_from_slice(&f16::from_f32(p[2]).to_bits().to_le_bytes());
        out.extend_from_slice(&one);
    }
    out
}

/// Packs a strictly achromatic 3D LUT (`R == G == B`) into `R16Float` bytes (4x smaller than
/// `Rgba16Float`, `71.9 KiB` for `33^3`), fitting comfortably inside Adreno 840's texture cache.
pub fn pack_r16f(lut: &Lut3D) -> Vec<u8> {
    let mut out = Vec::with_capacity(lut.data.len() * 2);
    for p in &lut.data {
        out.extend_from_slice(&f16::from_f32(p[0]).to_bits().to_le_bytes());
    }
    out
}

/// Packs a 3D LUT into tightly packed `Rgba32Float` bytes (`512 KiB` for `32^3`, `561 KiB` for `33^3`)
/// for zero-quantization, zero-unpack-ALU compute shader lookups inside Adreno L2/HPM cache.
pub fn pack_rgba32f(lut: &Lut3D) -> Vec<u8> {
    let mut out = Vec::with_capacity(lut.data.len() * 16);
    for p in &lut.data {
        out.extend_from_slice(&p[0].to_le_bytes());
        out.extend_from_slice(&p[1].to_le_bytes());
        out.extend_from_slice(&p[2].to_le_bytes());
        out.extend_from_slice(&1.0f32.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_luts_sha256_changes_with_weights() {
        let a = Lut3D::identity(8, "A");
        let mut b = Lut3D::identity(8, "B");
        b.sha256 = "lut-b-unique".into();
        let b1 = blend_luts(&[(&a, 0.2), (&b, 0.8)], 8, "mix1").unwrap();
        let b2 = blend_luts(&[(&a, 0.7), (&b, 0.3)], 8, "mix2").unwrap();
        assert!(b1.sha256.starts_with("blend-"));
        assert_ne!(b1.sha256, b2.sha256);
    }

    #[test]
    fn blend_luts_folds_schlick_bias_and_projects_p3_to_srgb_const_luma() {
        // Biased P3 LUT (lifts 0.343 -> 0.461, anchor_midgray = true)
        let mut biased = Lut3D::identity(17, "Biased_Synth");
        for px in &mut biased.data {
            for c in px.iter_mut() {
                *c = (*c).clamp(0.0, 1.0).powf(0.65);
            }
        }
        biased.sha256 = "synth-biased".into();
        biased.detected_space = Some(cam_core::OutputColorSpace::DisplayP3);
        biased.preserve_curve = false;
        biased.anchor_midgray = true;
        assert!(biased.midgray_oetf_bias_g() < 0.80);

        // Display-referred sRGB LUT (no bias)
        let mut srgb_id = Lut3D::identity(17, "M9_Synth");
        srgb_id.sha256 = "m9-srgb".into();
        srgb_id.detected_space = Some(cam_core::OutputColorSpace::Srgb);
        srgb_id.preserve_curve = true;
        srgb_id.anchor_midgray = false;

        let blended = blend_luts(&[(&biased, 0.5), (&srgb_id, 0.5)], 17, "Mix").unwrap();
        assert_eq!(blended.detected_space, Some(cam_core::OutputColorSpace::DisplayP3));
        assert!(blended.preserve_curve && !blended.anchor_midgray);
        // Mid-gray (0.461) must stay anchored near 0.461 (NOT overexposed +1 EV to ~0.58!)
        let mid = sample_tetrahedral(&blended, [0.461, 0.461, 0.461]);
        assert!(
            (mid[1] - 0.461).abs() < 0.035,
            "blended P3+sRGB mid-gray drifted (missing Schlick fold): got {mid:?}"
        );
    }
}
