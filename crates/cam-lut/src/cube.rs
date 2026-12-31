use cam_core::{CamError, CamResult, LutMode, LutReceipt, OutputColorSpace};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Lut1D {
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub data: Vec<[f32; 3]>,
}

/// Universal 3D LUT parsed from Adobe `.cube` format (sizes 2..=65).
/// Layout: red changes fastest (`idx = (b * size + g) * size + r`).
#[derive(Debug, Clone)]
pub struct Lut3D {
    pub title: String,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub detected_space: Option<OutputColorSpace>,
    /// Explicitly declared scene-referred log shaper (`# rawstock_scene_log: apple_log|slog3|flog2`; legacy `# k100_scene_log:` alias accepted).
    pub detected_log_space: Option<cam_core::LogSpace>,
    pub shaper_1d: Option<Lut1D>,
    pub data: Vec<[f32; 3]>,
    pub sha256: String,
    /// When true (explicit `# rawstock_no_bias` / `# rawstock_preserve_curve` or legacy `# k100_*`),
    /// skips Schlick bias and preserves the LUT curve 1:1.
    pub preserve_curve: bool,
    /// Explicitly opt-in mid-gray anchoring for linear-profile LUTs (`# rawstock_anchor_midgray`
    /// or legacy `# k100_anchor_midgray`), so arbitrary user `.cube` files are never darkened.
    pub anchor_midgray: bool,
    /// Optional scene-linear anti-halation scatter strength parsed from `# rawstock_film_fx: halation=<f>` (or legacy `# k100_film_fx:`).
    pub film_halation: f32,
    /// Optional resolution-normalized organic dye-cloud grain strength parsed from `# rawstock_film_fx: grain=<f>` (or legacy `# k100_film_fx:`).
    pub film_grain: f32,
}

impl Lut3D {
    pub fn identity(size: usize, title: &str) -> Self {
        let mut data = Vec::with_capacity(size * size * size);
        let denom = (size - 1) as f32;
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.push([r as f32 / denom, g as f32 / denom, b as f32 / denom]);
                }
            }
        }
        Self {
            title: title.to_string(),
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            detected_space: Some(OutputColorSpace::DisplayP3),
            detected_log_space: None,
            shaper_1d: None,
            data,
            sha256: format!("identity-{size}"),
            preserve_curve: true,
            anchor_midgray: false,
            film_halation: 0.0,
            film_grain: 0.0,
        }
    }

    /// Returns `true` when this LUT is a true no-op identity (`identity-*` built by `Lut3D::identity`).
    /// Replaces fragile `size <= 2` / title-only heuristics so `Neutral` (33^3) takes the zero-LUT
    /// fast path while valid `2^3` user `.cube` LUTs (even if titled "Neutral") are faithfully applied.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.sha256.starts_with("identity-")
    }

    /// Returns `true` iff this 3D LUT is a valid, non-identity LUT whose entire 3D output lattice
    /// is strictly achromatic (`r == g == b` with exact FP32 equality and finite values on every node).
    /// Any tinted monochrome LUT (e.g. Sepia/Selenium, even a single node with color tint) returns `false`.
    #[inline]
    pub fn is_strictly_achromatic(&self) -> bool {
        (2..=65).contains(&self.size)
            && !self.is_identity()
            && self.data.len() == self.size * self.size * self.size
            && self.data.iter().all(|&[r, g, b]| r.is_finite() && r == g && g == b)
    }

    /// Computes the maximum adjacent lattice step on the red channel across all 3 axes.
    /// Used by Mono Pro to force FP32 compute automatically on extreme-cliff user `.cube` LUTs
    /// (`> 0.45` per step) that could otherwise amplify FP16 input rounding error.
    pub fn max_adjacent_luma_step(&self) -> f32 {
        let s = self.size;
        if s < 2 || self.data.len() != s * s * s {
            return 0.0;
        }
        let mut max_d = 0.0f32;
        for b in 0..s {
            for g in 0..s {
                for r in 0..s {
                    let idx = (b * s + g) * s + r;
                    let v = self.data[idx][0];
                    if r + 1 < s {
                        max_d = max_d.max((self.data[idx + 1][0] - v).abs());
                    }
                    if g + 1 < s {
                        max_d = max_d.max((self.data[idx + s][0] - v).abs());
                    }
                    if b + 1 < s {
                        max_d = max_d.max((self.data[idx + s * s][0] - v).abs());
                    }
                }
            }
        }
        max_d
    }

    /// Returns the explicit working color space of this `.cube` LUT.
    /// Untagged third-party `.cube` LUTs default to `OutputColorSpace::Srgb` (Rec.709 / sRGB
    /// industry standard) rather than Display P3, preventing oversaturation on user imports.
    #[inline]
    pub fn effective_space(&self) -> OutputColorSpace {
        self.detected_space.unwrap_or(OutputColorSpace::Srgb)
    }

    pub fn receipt(&self, mode: LutMode, strength: f32) -> LutReceipt {
        LutReceipt {
            name: self.title.clone(),
            sha256: self.sha256.clone(),
            mode,
            strength,
        }
    }
}

/// Single-source-of-truth runtime activation predicate for the opt-in Monochrome High-Acutance
/// pipeline ("Rawstock Mono Pro"). Used identically by JNI, CPU golden oracle, and GPU contexts.
#[inline]
pub fn is_mono_high_acutance_active(
    recipe: &cam_core::DevelopRecipe,
    lut: Option<&Lut3D>,
) -> bool {
    recipe.mono_high_acutance
        && recipe.lut_strength == 1.0
        && lut.is_some_and(Lut3D::is_strictly_achromatic)
}

/// Effective scene-linear anti-halation scatter strength (`0.0` for all LUTs lacking `# rawstock_film_fx:` / legacy `# k100_film_fx:`).
#[inline]
pub fn effective_film_halation(
    recipe: &cam_core::DevelopRecipe,
    lut: Option<&Lut3D>,
) -> f32 {
    if !recipe.enable_film_fx || recipe.lut_strength <= 0.0 {
        return 0.0;
    }
    let s = recipe.lut_strength.clamp(0.0, 1.0);
    lut.filter(|l| l.size >= 2 && !l.is_identity())
        .map_or(0.0, |l| l.film_halation.clamp(0.0, 1.0) * s)
}

/// Effective resolution-normalized organic dye-cloud grain strength (`0.0` for all LUTs lacking `# rawstock_film_fx:` / legacy `# k100_film_fx:`).
#[inline]
pub fn effective_film_grain(
    recipe: &cam_core::DevelopRecipe,
    lut: Option<&Lut3D>,
) -> f32 {
    if !recipe.enable_film_fx || recipe.lut_strength <= 0.0 {
        return 0.0;
    }
    let s = recipe.lut_strength.clamp(0.0, 1.0);
    lut.filter(|l| l.size >= 2 && !l.is_identity())
        .map_or(0.0, |l| l.film_grain.clamp(0.0, 1.0) * s)
}

/// Single-source-of-truth guard deciding whether `RawSceneStats` must be collected for halation.
#[inline]
pub fn is_film_halation_active(
    recipe: &cam_core::DevelopRecipe,
    lut: Option<&Lut3D>,
) -> bool {
    !is_mono_high_acutance_active(recipe, lut) && effective_film_halation(recipe, lut) > 1e-4
}

impl Lut3D {

    /// Computes an OETF-space Möbius/Schlick mid-gray anchor `g` (`u' = g*u / (1 - (1-g)*u)`)
    /// strictly for linear-profile LUTs that opt in (`anchor_midgray && !preserve_curve`).
    /// Evaluates diagonal luminance accurately in **linear light** using `cam-colorimetry`,
    /// targets exact `MIDGRAY_SRGB_OETF = 0.46135613`, and uses smooth tapering (zero 0.42 cliff!).
    pub fn midgray_oetf_bias_g(&self) -> f32 {
        if self.preserve_curve || !self.anchor_midgray || self.detected_log_space.is_some() {
            return 1.0;
        }
        let s = self.size;
        if s < 2 || self.data.len() < s * s * s {
            return 1.0;
        }
        let target = cam_colorimetry::MIDGRAY_SRGB_OETF as f32;
        let denom = (s - 1) as f32;
        let [wr, wg, wb] = match self.effective_space() {
            OutputColorSpace::Srgb => cam_core::SRGB_LUM,
            OutputColorSpace::DisplayP3 => cam_core::P3_LUM,
        };
        let d_min = (self.domain_min[0] + self.domain_min[1] + self.domain_min[2]) / 3.0;
        let d_max = (self.domain_max[0] + self.domain_max[1] + self.domain_max[2]) / 3.0;
        let d_span = (d_max - d_min).max(1e-5);
        let diag_oetf = |i: usize| -> f32 {
            let c = self.data[(i * s + i) * s + i];
            let y_lin = wr * cam_colorimetry::srgb_oetf_to_linear(c[0])
                + wg * cam_colorimetry::srgb_oetf_to_linear(c[1])
                + wb * cam_colorimetry::srgb_oetf_to_linear(c[2]);
            cam_colorimetry::linear_to_srgb_oetf(y_lin)
        };
        let mut prev_u = d_min;
        let mut prev_y = diag_oetf(0);
        let mut in_mid = target;
        for i in 1..s {
            let u = d_min + (i as f32 / denom) * d_span;
            let y = diag_oetf(i);
            if prev_y <= target && target <= y {
                let t = ((target - prev_y) / (y - prev_y).max(1e-6)).clamp(0.0, 1.0);
                in_mid = prev_u + t * (u - prev_u);
                break;
            }
            prev_u = u;
            prev_y = y;
        }
        cam_colorimetry::smooth_midgray_bias_g(in_mid).clamp(0.55, 1.0)
    }
}

pub fn parse_cube_file(path: &Path) -> CamResult<Lut3D> {
    let bytes = std::fs::read(path)?;
    let fallback_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported LUT");
    parse_cube(&bytes, fallback_title)
}

/// Parses an Adobe `.cube` file (supports CRLF/LF, comments, `# DisplayP3`/`# sRGB` hint,
/// `DOMAIN_MIN`/`DOMAIN_MAX`, optional `LUT_1D_SIZE`, and arbitrary `LUT_3D_SIZE` in `2..=65`).
pub fn parse_cube(bytes: &[u8], fallback_title: &str) -> CamResult<Lut3D> {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let sha256 = format!("{:x}", hasher.finalize());

    let text = std::str::from_utf8(bytes)
        .map_err(|e| CamError::Parse(format!("invalid utf-8 in .cube: {e}")))?
        .trim_start_matches('\u{feff}');

    let mut title = fallback_title.to_string();
    let mut size_3d: Option<usize> = None;
    let mut size_1d: Option<usize> = None;
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];
    let mut shaper_domain_min = [0.0f32; 3];
    let mut shaper_domain_max = [1.0f32; 3];
    let mut shaper_range_explicit = false;
    let mut detected_space: Option<OutputColorSpace> = None;
    let mut detected_log_space: Option<cam_core::LogSpace> = None;
    let mut explicit_p3 = false;
    let mut preserve_curve = false;
    let mut anchor_midgray = false;
    let mut film_halation = 0.0f32;
    let mut film_grain = 0.0f32;
    let mut entries: Vec<[f32; 3]> = Vec::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let low = comment.to_ascii_lowercase();
            let trimmed_low = low.trim();
            if let Some(rest) = trimmed_low
                .strip_prefix("rawstock_film_fx:")
                .or_else(|| trimmed_low.strip_prefix("k100_film_fx:"))
            {
                let mut saw_any = false;
                let mut saw_halation = false;
                let mut saw_grain = false;
                for tok in rest.split_whitespace() {
                    let Some((k, v)) = tok.split_once('=') else {
                        return Err(CamError::Parse(format!(
                            "line {}: invalid film_fx token '{tok}'",
                            line_no + 1
                        )));
                    };
                    let val: f32 = v.parse().map_err(|_| {
                        CamError::Parse(format!(
                            "line {}: invalid film_fx value '{v}' for '{k}'",
                            line_no + 1
                        ))
                    })?;
                    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                        return Err(CamError::Parse(format!(
                            "line {}: film_fx '{k}' value {val} out of [0.0, 1.0]",
                            line_no + 1
                        )));
                    }
                    match k {
                        "halation" => {
                            if saw_halation {
                                return Err(CamError::Parse(format!(
                                    "line {}: duplicate film_fx key 'halation'",
                                    line_no + 1
                                )));
                            }
                            saw_halation = true;
                            film_halation = val;
                        }
                        "grain" => {
                            if saw_grain {
                                return Err(CamError::Parse(format!(
                                    "line {}: duplicate film_fx key 'grain'",
                                    line_no + 1
                                )));
                            }
                            saw_grain = true;
                            film_grain = val;
                        }
                        _ => {
                            return Err(CamError::Parse(format!(
                                "line {}: unknown film_fx key '{k}'",
                                line_no + 1
                            )));
                        }
                    }
                    saw_any = true;
                }
                if !saw_any {
                    return Err(CamError::Parse(format!(
                        "line {}: empty film_fx directive",
                        line_no + 1
                    )));
                }
                continue;
            }
            if let Some(rest) = trimmed_low
                .strip_prefix("rawstock_scene_log:")
                .or_else(|| trimmed_low.strip_prefix("k100_scene_log:"))
            {
                let tag = rest.trim();
                detected_log_space = match tag {
                    "apple_log" | "applelog" => Some(cam_core::LogSpace::AppleLog),
                    "slog3" | "s-log3" => Some(cam_core::LogSpace::SLog3),
                    "flog2" | "f-log2" => Some(cam_core::LogSpace::FLog2),
                    _ => {
                        return Err(CamError::Parse(format!(
                            "line {}: unsupported scene_log '{tag}'",
                            line_no + 1
                        )));
                    }
                };
                preserve_curve = true;
                anchor_midgray = false;
                continue;
            }
            if trimmed_low == "rawstock_no_bias"
                || trimmed_low.starts_with("rawstock_no_bias ")
                || trimmed_low == "rawstock_preserve_curve"
                || trimmed_low.starts_with("rawstock_preserve_curve ")
                || trimmed_low == "k100_no_bias"
                || trimmed_low.starts_with("k100_no_bias ")
                || trimmed_low == "k100_preserve_curve"
                || trimmed_low.starts_with("k100_preserve_curve ")
            {
                preserve_curve = true;
            }
            if trimmed_low == "rawstock_anchor_midgray"
                || trimmed_low.starts_with("rawstock_anchor_midgray ")
                || trimmed_low == "k100_anchor_midgray"
                || trimmed_low.starts_with("k100_anchor_midgray ")
            {
                anchor_midgray = true;
            }
            if trimmed_low == "displayp3" || trimmed_low == "display p3" {
                detected_space = Some(OutputColorSpace::DisplayP3);
                explicit_p3 = true;
                continue;
            }
            let mentions_srgb = low.contains("srgb")
                || low.contains("rec.709")
                || low.contains("rec709")
                || low.contains("bt.709")
                || low.contains("bt709");
            let mentions_p3 = low.contains("displayp3") || low.contains("display p3");
            if mentions_p3 && !(mentions_srgb && (low.contains("to srgb") || low.contains("-> srgb"))) {
                detected_space = Some(OutputColorSpace::DisplayP3);
            } else if mentions_srgb && !explicit_p3 {
                detected_space = Some(OutputColorSpace::Srgb);
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("TITLE") {
            let t = rest.trim().trim_matches('"').trim();
            if !t.is_empty() {
                title = t.to_string();
                if detected_space.is_none() {
                    let tl = t.to_ascii_lowercase();
                    if tl.contains("displayp3") || tl.contains("display p3") || tl.ends_with(" p3") {
                        detected_space = Some(OutputColorSpace::DisplayP3);
                        explicit_p3 = true;
                    } else if tl.contains("srgb") || tl.contains("rec709") || tl.contains("rec.709") {
                        detected_space = Some(OutputColorSpace::Srgb);
                    }
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
            let n: usize = rest
                .trim()
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_3D_SIZE", line_no + 1)))?;
            if !(2..=65).contains(&n) {
                return Err(CamError::Parse(format!(
                    "LUT_3D_SIZE {n} out of supported range 2..=65"
                )));
            }
            size_3d = Some(n);
            entries.reserve(n * n * n);
            continue;
        }
        if let Some(rest) = line.strip_prefix("LUT_1D_SIZE") {
            let n: usize = rest
                .trim()
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_1D_SIZE", line_no + 1)))?;
            if !(2..=65536).contains(&n) {
                return Err(CamError::Parse(format!("invalid LUT_1D_SIZE {n}")));
            }
            size_1d = Some(n);
            continue;
        }
        if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
            domain_min = parse_vec3(rest, line_no + 1)?;
            continue;
        }
        if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
            domain_max = parse_vec3(rest, line_no + 1)?;
            continue;
        }
        if line.starts_with("LUT_1D_INPUT_RANGE") {
            let mut parts = line.split_whitespace();
            let _ = parts.next();
            let lo: f32 = parts
                .next()
                .ok_or_else(|| CamError::Parse(format!("line {}: missing LUT_1D_INPUT_RANGE min", line_no + 1)))?
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_1D_INPUT_RANGE min", line_no + 1)))?;
            let hi: f32 = parts
                .next()
                .ok_or_else(|| CamError::Parse(format!("line {}: missing LUT_1D_INPUT_RANGE max", line_no + 1)))?
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_1D_INPUT_RANGE max", line_no + 1)))?;
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(CamError::Parse(format!("line {}: invalid LUT_1D_INPUT_RANGE [{lo}, {hi}]", line_no + 1)));
            }
            shaper_domain_min = [lo; 3];
            shaper_domain_max = [hi; 3];
            shaper_range_explicit = true;
            continue;
        }
        if line.starts_with("LUT_3D_INPUT_RANGE") {
            let mut parts = line.split_whitespace();
            let _ = parts.next();
            let lo: f32 = parts
                .next()
                .ok_or_else(|| CamError::Parse(format!("line {}: missing LUT_3D_INPUT_RANGE min", line_no + 1)))?
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_3D_INPUT_RANGE min", line_no + 1)))?;
            let hi: f32 = parts
                .next()
                .ok_or_else(|| CamError::Parse(format!("line {}: missing LUT_3D_INPUT_RANGE max", line_no + 1)))?
                .parse()
                .map_err(|_| CamError::Parse(format!("line {}: invalid LUT_3D_INPUT_RANGE max", line_no + 1)))?;
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(CamError::Parse(format!("line {}: invalid LUT_3D_INPUT_RANGE [{lo}, {hi}]", line_no + 1)));
            }
            domain_min = [lo; 3];
            domain_max = [hi; 3];
            continue;
        }
        entries.push(parse_vec3(line, line_no + 1)?);
    }

    let size = size_3d.ok_or_else(|| CamError::Parse("missing LUT_3D_SIZE header".into()))?;
    let expected_3d = size * size * size;

    let (shaper_1d, data) = if let Some(n1) = size_1d {
        if entries.len() == expected_3d {
            (None, entries)
        } else if entries.len() == n1 + expected_3d {
            let s_data = entries[..n1].to_vec();
            let d_data = entries[n1..].to_vec();
            let (s_min, s_max) = if shaper_range_explicit {
                (shaper_domain_min, shaper_domain_max)
            } else {
                (domain_min, domain_max)
            };
            (
                Some(Lut1D { size: n1, domain_min: s_min, domain_max: s_max, data: s_data }),
                d_data,
            )
        } else {
            return Err(CamError::Parse(format!(
                "expected {expected_3d} (or {} with 1D shaper) entries, got {}",
                n1 + expected_3d,
                entries.len()
            )));
        }
    } else if entries.len() == expected_3d {
        (None, entries)
    } else {
        return Err(CamError::Parse(format!(
            "LUT_3D_SIZE {size} requires {expected_3d} entries, got {}",
            entries.len()
        )));
    };

    if data
        .iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(CamError::Parse("non-finite value in LUT table".into()));
    }
    if let Some(ref sh) = shaper_1d {
        if sh
            .data
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(CamError::Parse("non-finite value in 1D shaper table".into()));
        }
        for c in 0..3 {
            if !sh.domain_min[c].is_finite()
                || !sh.domain_max[c].is_finite()
                || sh.domain_max[c] <= sh.domain_min[c]
            {
                return Err(CamError::Parse("invalid 1D shaper domain range".into()));
            }
        }
    }
    for c in 0..3 {
        if !domain_min[c].is_finite() || !domain_max[c].is_finite() || domain_max[c] <= domain_min[c] {
            return Err(CamError::Parse("invalid LUT DOMAIN_MIN/DOMAIN_MAX".into()));
        }
    }

    if preserve_curve || detected_log_space.is_some() {
        preserve_curve = true;
        anchor_midgray = false;
    }
    Ok(Lut3D {
        title,
        size,
        domain_min,
        domain_max,
        detected_space,
        detected_log_space,
        shaper_1d,
        data,
        sha256,
        preserve_curve,
        anchor_midgray,
        film_halation,
        film_grain,
    })
}

fn parse_vec3(s: &str, line_no: usize) -> CamResult<[f32; 3]> {
    let mut it = s.split_whitespace();
    let r = it
        .next()
        .ok_or_else(|| CamError::Parse(format!("line {line_no}: missing R")))?
        .parse::<f32>()
        .map_err(|_| CamError::Parse(format!("line {line_no}: invalid R")))?;
    let g = it
        .next()
        .ok_or_else(|| CamError::Parse(format!("line {line_no}: missing G")))?
        .parse::<f32>()
        .map_err(|_| CamError::Parse(format!("line {line_no}: invalid G")))?;
    let b = it
        .next()
        .ok_or_else(|| CamError::Parse(format!("line {line_no}: missing B")))?
        .parse::<f32>()
        .map_err(|_| CamError::Parse(format!("line {line_no}: invalid B")))?;
    Ok([r, g, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midgray_bias_is_strictly_opt_in_and_preserves_third_party_luts() {
        // High-contrast B&W / lifted ramp where neutral 0.35 already outputs 0.461:
        // Without explicit opt-in (`# rawstock_anchor_midgray` / legacy `# k100_anchor_midgray`),
        // third-party user LUTs MUST preserve their exact curve (`bias_g == 1.0`).
        let mut cube = String::from(
            "# Rec.709\nLUT_3D_SIZE 3\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n",
        );
        for b in 0..3 {
            for g in 0..3 {
                for r in 0..3 {
                    let y = (0.3 * r as f32 + 0.59 * g as f32 + 0.11 * b as f32) / 2.0;
                    let lift = (y * 1.35).clamp(0.0, 1.0);
                    cube.push_str(&format!("{lift:.4} {lift:.4} {lift:.4}\n"));
                }
            }
        }
        let user_lut = parse_cube(cube.as_bytes(), "user_bw").unwrap();
        assert_eq!(user_lut.detected_space, Some(OutputColorSpace::Srgb));
        assert!(!user_lut.anchor_midgray);
        assert_eq!(user_lut.midgray_oetf_bias_g(), 1.0);

        // Opt-in linear-profile LUT activates linear-light mid-gray Schlick anchoring:
        let cube_optin = format!("# rawstock_anchor_midgray\n{cube}");
        let optin_lut = parse_cube(cube_optin.as_bytes(), "lin_optin").unwrap();
        assert!(optin_lut.anchor_midgray);
        assert!(optin_lut.midgray_oetf_bias_g() < 0.9);

        // Explicit `# rawstock_no_bias` still overrides opt-in cleanly:
        let cube_override = format!("# rawstock_no_bias\n{cube_optin}");
        let ov_lut = parse_cube(cube_override.as_bytes(), "override_lut").unwrap();
        assert!(ov_lut.preserve_curve);
        assert_eq!(ov_lut.midgray_oetf_bias_g(), 1.0);

        // Untagged LUT defaults to OutputColorSpace::Srgb via effective_space():
        let untagged = parse_cube(cube.replace("# Rec.709\n", "").as_bytes(), "untagged").unwrap();
        assert_eq!(untagged.detected_space, None);
        assert_eq!(untagged.effective_space(), OutputColorSpace::Srgb);
        assert_eq!(untagged.detected_log_space, None);
    }

    #[test]
    fn parses_explicit_scene_log_header_without_false_positives() {
        let mut body = String::from("LUT_3D_SIZE 2\nDOMAIN_MIN 0.145 0.145 0.145\nDOMAIN_MAX 0.985 0.985 0.985\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    body.push_str(&format!("{r}.0 {g}.0 {b}.0\n"));
                }
            }
        }
        // Explicit AppleLog tag promotes and forces preserve_curve + bias_g = 1.0
        let a = parse_cube(format!("# DisplayP3\n# k100_anchor_midgray\n# k100_scene_log: apple_log\n{body}").as_bytes(), "sp").unwrap();
        assert_eq!(a.detected_log_space, Some(cam_core::LogSpace::AppleLog));
        assert!(a.preserve_curve);
        assert!(!a.anchor_midgray);
        assert_eq!(a.midgray_oetf_bias_g(), 1.0);

        let s = parse_cube(format!("# DisplayP3\n# k100_scene_log: slog3\n{body}").as_bytes(), "sl").unwrap();
        assert_eq!(s.detected_log_space, Some(cam_core::LogSpace::SLog3));
        let f = parse_cube(format!("# DisplayP3\n# k100_scene_log: F-Log2\n{body}").as_bytes(), "fl").unwrap();
        assert_eq!(f.detected_log_space, Some(cam_core::LogSpace::FLog2));

        // Legacy prose comments mentioning VLog/L-Log/F-Log MUST NOT trigger scene-log detection!
        let legacy = parse_cube(format!("# DisplayP3\n# L-Log_to_VLog.cube (F-Log2 note)\n{body}").as_bytes(), "leg").unwrap();
        assert_eq!(legacy.detected_log_space, None);

        // Prose comments mentioning tags MUST NOT flip preserve_curve or anchor_midgray.
        let prose = parse_cube(
            format!("# DisplayP3\n# note: this LUT does not use k100_no_bias or k100_anchor_midgray\n{body}").as_bytes(),
            "prose",
        )
        .unwrap();
        assert!(!prose.preserve_curve, "prose comment must not flip preserve_curve");
        assert!(!prose.anchor_midgray, "prose comment must not flip anchor_midgray");

        // Unsupported scene-log tag fails closed with Parse error.
        let bad = parse_cube(format!("# DisplayP3\n# k100_scene_log: unknown_log\n{body}").as_bytes(), "bad");
        assert!(bad.is_err());
    }

    #[test]
    fn rawstock_and_legacy_k100_directives_parse_identically() {
        let base = "LUT_3D_SIZE 2\n\
            0 0 0\n1 0 0\n0 1 0\n1 1 0\n\
            0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let canonical = parse_cube(
            format!(
                "# DisplayP3\n# rawstock_no_bias\n# rawstock_scene_log: apple_log\n# rawstock_film_fx: halation=0.32 grain=0.22\n{base}"
            )
            .as_bytes(),
            "canon",
        )
        .unwrap();
        let legacy = parse_cube(
            format!(
                "# DisplayP3\n# k100_no_bias\n# k100_scene_log: apple_log\n# k100_film_fx: halation=0.32 grain=0.22\n{base}"
            )
            .as_bytes(),
            "legacy",
        )
        .unwrap();
        assert_eq!(canonical.detected_log_space, Some(cam_core::LogSpace::AppleLog));
        assert_eq!(canonical.detected_log_space, legacy.detected_log_space);
        assert!(canonical.preserve_curve && legacy.preserve_curve);
        assert!((canonical.film_halation - 0.32).abs() < 1e-6);
        assert!((legacy.film_halation - 0.32).abs() < 1e-6);
        assert!((canonical.film_grain - 0.22).abs() < 1e-6);
        assert!((legacy.film_grain - 0.22).abs() < 1e-6);

        let anchor_new = parse_cube(format!("# DisplayP3\n# rawstock_anchor_midgray\n{base}").as_bytes(), "a1").unwrap();
        let anchor_old = parse_cube(format!("# DisplayP3\n# k100_anchor_midgray\n{base}").as_bytes(), "a2").unwrap();
        assert!(anchor_new.anchor_midgray && anchor_old.anchor_midgray);
    }

    #[test]
    fn rawstock_film_fx_strict_parser_and_defaults() {
        let base = "LUT_3D_SIZE 2\n\
            0 0 0\n1 0 0\n0 1 0\n1 1 0\n\
            0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let plain = parse_cube(base.as_bytes(), "plain").unwrap();
        assert_eq!(plain.film_halation, 0.0);
        assert_eq!(plain.film_grain, 0.0);

        let fx = parse_cube(
            format!("# rawstock_film_fx: halation=0.32 grain=0.22\n{base}").as_bytes(),
            "fx",
        )
        .unwrap();
        assert!((fx.film_halation - 0.32).abs() < 1e-6);
        assert!((fx.film_grain - 0.22).abs() < 1e-6);

        let hal_only = parse_cube(
            format!("# rawstock_film_fx: halation=0.5\n{base}").as_bytes(),
            "hal_only",
        )
        .unwrap();
        assert!((hal_only.film_halation - 0.5).abs() < 1e-6);
        assert_eq!(hal_only.film_grain, 0.0);

        let mut recipe = cam_core::DevelopRecipe::default();
        assert!(is_film_halation_active(&recipe, Some(&fx)));
        assert!((effective_film_grain(&recipe, Some(&fx)) - 0.22).abs() < 1e-6);
        assert!(!is_film_halation_active(&recipe, Some(&plain)));
        assert_eq!(effective_film_grain(&recipe, Some(&plain)), 0.0);
        recipe.enable_film_fx = false;
        assert!(!is_film_halation_active(&recipe, Some(&fx)));
        assert_eq!(effective_film_halation(&recipe, Some(&fx)), 0.0);
        assert_eq!(effective_film_grain(&recipe, Some(&fx)), 0.0);

        for bad in [
            "# rawstock_film_fx:\n",
            "# rawstock_film_fx: halation\n",
            "# rawstock_film_fx: foo=0.2\n",
            "# rawstock_film_fx: halation=-0.1\n",
            "# rawstock_film_fx: grain=1.2\n",
            "# rawstock_film_fx: halation=NaN\n",
            "# rawstock_film_fx: grain=inf\n",
            "# rawstock_film_fx: halation=0.2 halation=0.4\n",
            "# rawstock_film_fx: grain=0.1 grain=0.3\n",
        ] {
            assert!(
                parse_cube(format!("{bad}{base}").as_bytes(), "bad").is_err(),
                "expected parse error for directive: {bad:?}"
            );
        }
    }
}
