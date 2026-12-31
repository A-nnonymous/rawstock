#![forbid(unsafe_code)]
//! `cam-desktop`: Clean-room desktop film profile bakers (Lightroom Classic / Camera Raw
//! `.dcp` + `.xmp` `dng_rgb_table`, Capture One ICC v2.4 `mft2` `PCS=XYZ` `.icm` + `.costyle`)
//! and 102MP scene-linear TIFF halation + 81-band spectral film + isotropic organic grain engine.

pub mod camera;
pub mod dcp;
pub mod desktop_fx;
pub mod icc_c1;
pub mod md5;
pub mod tiff_io;
pub mod xmp;

use crate::camera::{CameraId, CameraSpec};
use crate::dcp::{build_linear_dcp, HeadroomMode};
use crate::icc_c1::{build_c1_costyle, build_c1_input_icc, C1GrainPreset};
use crate::xmp::{bake_dng_rgb_table, build_xmp_profile, spectral_stock_slug, FilmOracle};
use cam_lut::{parse_cube_file, CalibratedSpectralFilm, SpectralFilmId};
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Parses a CLI/slug identifier into a clean-room `SpectralFilmId`.
pub fn parse_spectral_stock_id(s: &str) -> Option<SpectralFilmId> {
    match s.to_ascii_lowercase().replace('-', "_").as_str() {
        "daylight_print" | "daylight" => Some(SpectralFilmId::DaylightPrint),
        "warm_portrait" | "warm" => Some(SpectralFilmId::WarmPortrait),
        "cine_print" | "cine" => Some(SpectralFilmId::CinePrint),
        "vivid_positive" | "vivid" | "positive" => Some(SpectralFilmId::VividPositive),
        "silver_pan" | "silver_pan_400" | "silver" | "mono" => Some(SpectralFilmId::SilverPan),
        "portrait_160" | "portrait160" => Some(SpectralFilmId::Portrait160),
        "portrait_400" | "portrait400" => Some(SpectralFilmId::Portrait400),
        "portrait_800" | "portrait800" => Some(SpectralFilmId::Portrait800),
        "studio_color_800" | "studio800" | "studio_color" => Some(SpectralFilmId::StudioColor800),
        "editorial_scan_800" | "editorial800" | "editorial_scan" => {
            Some(SpectralFilmId::EditorialScan800)
        }
        "documentary_matte" | "doc_matte" | "matte" => Some(SpectralFilmId::DocumentaryMatte),
        "urban_split_neg" | "urban_split" | "urban" => Some(SpectralFilmId::UrbanSplitNeg),
        "deep_silver_mono" | "deep_silver" | "deep_mono" => Some(SpectralFilmId::DeepSilverMono),
        "crisp_positive" | "crisp" => Some(SpectralFilmId::CrispPositive),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportSummary {
    pub cameras: Vec<String>,
    pub dcp_count: usize,
    pub xmp_count: usize,
    pub icc_count: usize,
    pub costyle_count: usize,
    pub spectral_stocks: usize,
    pub local_cube_filters: usize,
    pub out_dir: String,
}

fn sanitize_slug(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    s.trim_matches('_').to_string()
}

fn c1_grain_for_stock(id: SpectralFilmId) -> Option<C1GrainPreset> {
    match id {
        SpectralFilmId::EditorialScan800 => Some(C1GrainPreset {
            amount: 24.0,
            granularity: 42.0,
        }),
        SpectralFilmId::UrbanSplitNeg => Some(C1GrainPreset {
            amount: 16.0,
            granularity: 36.0,
        }),
        SpectralFilmId::Portrait800 | SpectralFilmId::StudioColor800 => Some(C1GrainPreset {
            amount: 18.0,
            granularity: 38.0,
        }),
        SpectralFilmId::SilverPan | SpectralFilmId::DeepSilverMono => Some(C1GrainPreset {
            amount: 22.0,
            granularity: 40.0,
        }),
        _ => None,
    }
}

fn export_one_look_for_camera(
    out_root: &Path,
    cam: &CameraSpec,
    headroom: HeadroomMode,
    slug: &str,
    title: &str,
    group: &str,
    description: &str,
    oracle: &FilmOracle<'_>,
    is_mono: bool,
    c1_grain: Option<C1GrainPreset>,
) -> Result<(), String> {
    let lrc_settings = out_root
        .join("LightroomClassic")
        .join("Settings")
        .join(cam.slug.as_ref());
    let c1_icc_dir = out_root.join("CaptureOne").join("ColorSyncProfiles");
    let c1_style_dir = out_root
        .join("CaptureOne")
        .join("Styles")
        .join(cam.slug.as_ref());
    fs::create_dir_all(&lrc_settings).map_err(|e| e.to_string())?;
    fs::create_dir_all(&c1_icc_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&c1_style_dir).map_err(|e| e.to_string())?;

    let suffix_label = match headroom {
        HeadroomMode::Standard0Ev => "0EV",
        HeadroomMode::HighLat4Ev => "HighLat",
        HeadroomMode::UltraLat6Ev => "UltraLat",
    };

    // 1. Lightroom Classic `.xmp` (`32^3` Rec.2020 + sRGB + gamut_extend) paired with linear `.dcp`
    let rgb_table = bake_dng_rgb_table(oracle, headroom, 32);
    let xmp_title = format!("Rawstock {} [{}]", title, suffix_label);
    let (_fp, xmp_xml) = build_xmp_profile(
        &xmp_title,
        group,
        description,
        cam,
        headroom,
        &rgb_table,
        is_mono,
    );
    let xmp_path = lrc_settings.join(format!("Rawstock_{}_{}_{}.xmp", cam.slug, slug, headroom.slug()));
    fs::write(&xmp_path, xmp_xml.as_bytes()).map_err(|e| e.to_string())?;

    // 2. Capture One ICC v2.4 `scnr` (`mft2`, `PCS=XYZ`, 4096-entry AppleLog shaper + 33^3 CLUT)
    let icc_desc = format!("Rawstock {} {} ({})", title, suffix_label, cam.display_name);
    let icc_filename = format!("Rawstock_{}_{}_{}.icm", cam.slug, slug, headroom.slug());
    let icc_bytes = build_c1_input_icc(&icc_desc, cam, oracle, headroom);
    fs::write(c1_icc_dir.join(&icc_filename), &icc_bytes).map_err(|e| e.to_string())?;

    // 3. Capture One `.costyle` (Linear Response + matching Exposure + optional Silver Rich grain)
    let style_name = format!("Rawstock {} [{}]", title, suffix_label);
    let costyle_xml = build_c1_costyle(&style_name, &icc_filename, cam, headroom, c1_grain);
    let style_path = c1_style_dir.join(format!("Rawstock_{}_{}_{}.costyle", cam.slug, slug, headroom.slug()));
    fs::write(&style_path, costyle_xml.as_bytes()).map_err(|e| e.to_string())?;

    Ok(())
}

/// Exports the complete clean-room Lightroom Classic (`.dcp` + `.xmp`) and Capture One
/// (`.icm` + `.costyle`) profile suite for the requested cameras, all 14 physical spectral film
/// stocks, and optionally any local display-domain `.cube` filters in `local_luts_dir`.
pub fn export_desktop_profile_suite(
    out_dir: &Path,
    cameras: &[CameraId],
    local_luts_dir: Option<&Path>,
    headrooms: &[HeadroomMode],
) -> Result<ExportSummary, String> {
    let specs: Vec<CameraSpec> = cameras.iter().map(|c| c.spec()).collect();
    export_desktop_profile_suite_with_specs(out_dir, &specs, local_luts_dir, headrooms)
}

/// Variant accepting explicit [`CameraSpec`] entries (e.g. with overridden `ColorMatrix2`).
pub fn export_desktop_profile_suite_with_specs(
    out_dir: &Path,
    cameras: &[CameraSpec],
    local_luts_dir: Option<&Path>,
    headrooms: &[HeadroomMode],
) -> Result<ExportSummary, String> {
    export_desktop_profile_suite_with_options(out_dir, cameras, local_luts_dir, headrooms, None)
}

/// Variant accepting explicit [`CameraSpec`] entries and optional per-slug display title overrides
/// (e.g. loaded from a local JSON map via `--title-map`).
pub fn export_desktop_profile_suite_with_options(
    out_dir: &Path,
    cameras: &[CameraSpec],
    local_luts_dir: Option<&Path>,
    headrooms: &[HeadroomMode],
    title_overrides: Option<&HashMap<String, String>>,
) -> Result<ExportSummary, String> {
    let lrc_dcp_dir = out_dir.join("LightroomClassic").join("CameraProfiles");
    fs::create_dir_all(&lrc_dcp_dir).map_err(|e| e.to_string())?;

    // Pre-build all 14 clean-room physical spectral stocks once
    let spectral_films: Vec<(SpectralFilmId, CalibratedSpectralFilm)> = SpectralFilmId::ALL
        .iter()
        .map(|&id| (id, CalibratedSpectralFilm::build(id)))
        .collect();

    // Optionally discover local non-spectral display-domain `.cube` filters (never committed to git)
    let mut local_cubes: Vec<(String, String, cam_lut::Lut3D, bool)> = Vec::new();
    if let Some(dir) = local_luts_dir {
        if dir.is_dir() {
            let mut paths: Vec<PathBuf> = fs::read_dir(dir)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("cube"))
                        .unwrap_or(false)
                })
                .collect();
            paths.sort();
            for p in paths {
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom")
                    .to_string();
                if stem.starts_with("spectral_") {
                    // Already baked directly from exact f64 `CalibratedSpectralFilm` above
                    continue;
                }
                let lut = parse_cube_file(&p).map_err(|e| format!("failed to parse {}: {e}", p.display()))?;
                if lut.detected_log_space.is_some() {
                    continue;
                }
                let lower = stem.to_ascii_lowercase();
                let is_mono = lower.contains("silver")
                    || lower.contains("ortho")
                    || lower.contains("bw")
                    || lower.contains("mono")
                    || lower.contains("monochrom");
                let raw_title = lut.title.trim();
                let clean_title = if raw_title.ends_with(')') {
                    match raw_title.rfind(" (") {
                        Some(idx) if idx > 0 => raw_title[..idx].trim(),
                        _ => raw_title,
                    }
                } else {
                    raw_title
                };
                let display_title = if !clean_title.is_empty() && clean_title.len() <= 48 {
                    clean_title.to_string()
                } else {
                    stem.replace('_', " ")
                };
                local_cubes.push((sanitize_slug(&stem), display_title, lut, is_mono));
            }
        }
    }

    let mut dcp_count = 0usize;
    let mut xmp_count = 0usize;
    let mut icc_count = 0usize;
    let mut costyle_count = 0usize;

    for cam in cameras {
        for &hr in headrooms {
            // Write linear `.dcp` base profile for (camera, headroom)
            let dcp_bytes = build_linear_dcp(cam, hr);
            fs::write(lrc_dcp_dir.join(hr.dcp_file_name(cam)), &dcp_bytes)
                .map_err(|e| e.to_string())?;
            dcp_count += 1;

            // Export all 14 clean-room physical spectral stocks
            for (stock_id, film) in &spectral_films {
                let oracle = FilmOracle::Spectral(film);
                let is_mono = matches!(
                    *stock_id,
                    SpectralFilmId::SilverPan | SpectralFilmId::DeepSilverMono
                );
                let slug = spectral_stock_slug(*stock_id);
                let display_title = title_overrides
                    .and_then(|m| m.get(slug))
                    .map(|s| s.as_str())
                    .unwrap_or_else(|| stock_id.title());
                export_one_look_for_camera(
                    out_dir,
                    cam,
                    hr,
                    slug,
                    display_title,
                    "Rawstock Physical Spectral Film",
                    stock_id.description(),
                    &oracle,
                    is_mono,
                    c1_grain_for_stock(*stock_id),
                )?;
                xmp_count += 1;
                icc_count += 1;
                costyle_count += 1;
            }

            // Export local display-domain `.cube` filters (cascaded cleanly via OpenDRT + .cube)
            for (slug, title, lut, is_mono) in &local_cubes {
                let oracle = FilmOracle::DisplayCube {
                    lut,
                    is_mono: *is_mono,
                };
                let display_title = title_overrides
                    .and_then(|m| m.get(slug))
                    .map(|s| s.as_str())
                    .unwrap_or(title.as_str());
                export_one_look_for_camera(
                    out_dir,
                    cam,
                    hr,
                    slug,
                    display_title,
                    "Rawstock Cascaded OpenDRT Looks",
                    "Scene-referred OpenDRT + local display LUT cascade (no double tone-mapping)",
                    &oracle,
                    *is_mono,
                    None,
                )?;
                xmp_count += 1;
                icc_count += 1;
                costyle_count += 1;
            }
        }
    }

    let summary = ExportSummary {
        cameras: cameras.iter().map(|c| c.slug.to_string()).collect(),
        dcp_count,
        xmp_count,
        icc_count,
        costyle_count,
        spectral_stocks: spectral_films.len(),
        local_cube_filters: local_cubes.len(),
        out_dir: out_dir.display().to_string(),
    };
    let manifest = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("manifest.json"), manifest).map_err(|e| e.to_string())?;
    Ok(summary)
}
