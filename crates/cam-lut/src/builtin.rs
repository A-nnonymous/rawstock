use crate::cube::Lut3D;
use cam_colorimetry::{ColorPrimaries, DisplayP3};
use cam_core::OutputColorSpace;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinLutId {
    Neutral,
    RawstockMute,
    RawstockAmber,
    RawstockOrthoMono,
}

fn build_procedural(title: &str, size: usize, f: impl Fn([f32; 3]) -> [f32; 3]) -> Lut3D {
    let mut data = Vec::with_capacity(size * size * size);
    let mut hasher = Sha256::new();
    hasher.update(title.as_bytes());
    let denom = (size - 1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let out = f([r as f32 / denom, g as f32 / denom, b as f32 / denom]);
                let clamped = [
                    out[0].clamp(0.0, 1.0),
                    out[1].clamp(0.0, 1.0),
                    out[2].clamp(0.0, 1.0),
                ];
                for &v in &clamped {
                    hasher.update(v.to_le_bytes());
                }
                data.push(clamped);
            }
        }
    }
    Lut3D {
        title: title.to_string(),
        size,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        detected_space: Some(OutputColorSpace::DisplayP3),
        detected_log_space: None,
        shaper_1d: None,
        data,
        sha256: format!("{:x}", hasher.finalize()),
        preserve_curve: true,
        anchor_midgray: false,
        film_halation: 0.0,
        film_grain: 0.0,
    }
}

fn s_curve(x: f32, contrast: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    let p = 1.0 + contrast;
    let a = t.powf(p);
    let b = (1.0 - t).powf(p);
    a / (a + b).max(1e-6)
}

/// Returns 4 clean-room Apache-2.0/MIT procedural 33^3 Display P3 looks.
pub fn builtin_luts() -> Vec<(BuiltinLutId, Lut3D)> {
    vec![
        (BuiltinLutId::Neutral, Lut3D::identity(33, "Neutral")),
        // Clean-room documentary mute look: restrained saturation, crisp shadows, cool highlights.
        (
            BuiltinLutId::RawstockMute,
            build_procedural("Rawstock Mute", 33, |rgb| {
                let r = s_curve(rgb[0], 0.22);
                let g = s_curve(rgb[1], 0.22);
                let b = s_curve(rgb[2], 0.22);
                let [wr, wg, wb] = DisplayP3::LUMA_WEIGHTS_F32;
                let lum = wr * r + wg * g + wb * b;
                let sat = 0.86;
                let shadow = (1.0 - lum).powf(2.0);
                let hi = lum.powf(2.2);
                [
                    lum + (r - lum) * sat - 0.012 * shadow - 0.006 * hi,
                    lum + (g - lum) * sat + 0.004 * shadow,
                    lum + (b - lum) * sat + 0.010 * shadow + 0.012 * hi,
                ]
            }),
        ),
        // Clean-room warm amber negative look: warm midtones, deep emerald-tinted shadows, rich contrast.
        (
            BuiltinLutId::RawstockAmber,
            build_procedural("Rawstock Amber", 33, |rgb| {
                let r = s_curve(rgb[0], 0.30);
                let g = s_curve(rgb[1], 0.26);
                let b = s_curve(rgb[2], 0.34);
                let [wr, wg, wb] = DisplayP3::LUMA_WEIGHTS_F32;
                let lum = wr * r + wg * g + wb * b;
                let shadow = (1.0 - lum).powf(2.4);
                let mid = (4.0 * lum * (1.0 - lum)).clamp(0.0, 1.0);
                let sat = 0.94;
                [
                    lum + (r - lum) * sat + 0.022 * mid - 0.022 * shadow,
                    lum + (g - lum) * sat + 0.010 * shadow,
                    lum + (b - lum) * sat - 0.018 * mid + 0.006 * shadow,
                ]
            }),
        ),
        // Clean-room high-microcontrast orthochromatic/red-filtered monochrome (`r == g == b`).
        (
            BuiltinLutId::RawstockOrthoMono,
            build_procedural("Rawstock Ortho Mono", 33, |rgb| {
                let mono = 0.34 * rgb[0] + 0.56 * rgb[1] + 0.10 * rgb[2];
                let toned = s_curve(mono, 0.36);
                [toned, toned, toned]
            }),
        ),
    ]
}
