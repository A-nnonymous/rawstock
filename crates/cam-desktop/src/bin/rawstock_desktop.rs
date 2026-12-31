#![forbid(unsafe_code)]
//! `rawstock-desktop`: CLI for baking Lightroom Classic / Capture One clean-room film profiles
//! and developing 16-bit / 32-bit float TIFFs with scene-linear Halation, 81-band Spectral Film,
//! and format-driven isotropic organic dye-cloud grain.

use cam_desktop::camera::{CameraId, CameraSpec};
use cam_desktop::dcp::HeadroomMode;
use cam_desktop::desktop_fx::{process_desktop_tiff, DesktopFxConfig, DesktopFxMode, FilmFormat};
use cam_desktop::tiff_io::{
    read_tiff, write_tiff_16bit_with_metadata, TiffColorSpace, TiffTransfer,
};
use cam_desktop::{export_desktop_profile_suite_with_options, parse_spectral_stock_id};
use cam_lut::parse_cube_file;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::thread;
use std::time::{Duration, Instant};

fn print_usage() {
    eprintln!(
        "rawstock-desktop - Rawstock Desktop Film Suite (Lightroom Classic + Capture One + 102MP TIFF FX)

USAGE:
  rawstock-desktop export-profiles --out-dir <DIR> [--local-luts <DIR>] [--cameras gfx100ii,gfx100s,d5300]
                                   [--from-dcp <FILE.dcp>] [--camera-model <STR>] [--camera-slug <SLUG>]
                                   [--headrooms std,highlat] [--override-color-matrix c0,...,c8]
                                   [--title-map <JSON>]
  rawstock-desktop develop --input <IN.tif> --output <OUT.tif> [--stock <ID> | --cube <FILE.cube>]
                           [--mode develop|fx-only] [--format 645|35mm|4x5]
                           [--halation 0.32] [--grain 0.22] [--ev 0.0]
                           [--output-space p3|prophoto|srgb|rec2020] [--seed 1]
  rawstock-desktop edit-in-place <FILE.tif> [same options as develop]

SPECTRAL STOCK IDS:
  daylight_print, warm_portrait, cine_print, vivid_positive, silver_pan_400,
  portrait_160, portrait_400, portrait_800, studio_color_800, editorial_scan_800,
  documentary_matte, urban_split_neg, deep_silver_mono, crisp_positive"
    );
}

fn parse_space(s: &str) -> Result<TiffColorSpace, String> {
    match s.to_ascii_lowercase().as_str() {
        "p3" | "display_p3" | "displayp3" => Ok(TiffColorSpace::DisplayP3),
        "prophoto" | "romm" => Ok(TiffColorSpace::ProPhoto),
        "rec2020" | "2020" => Ok(TiffColorSpace::Rec2020),
        "srgb" => Ok(TiffColorSpace::Srgb),
        _ => Err(format!("unknown color space: {s}")),
    }
}

fn parse_headroom_list(s: &str) -> Result<Vec<HeadroomMode>, String> {
    let mut out = Vec::new();
    for tok in s.split(',').filter(|x| !x.trim().is_empty()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "std" | "0ev" | "standard" => out.push(HeadroomMode::Standard0Ev),
            "highlat" | "4ev" | "high" => out.push(HeadroomMode::HighLat4Ev),
            "ultralat" | "6ev" | "ultra" => out.push(HeadroomMode::UltraLat6Ev),
            other => return Err(format!("unknown headroom mode: {other}")),
        }
    }
    if out.is_empty() {
        return Err("empty --headrooms list".into());
    }
    Ok(out)
}

fn parse_color_matrix_i32(s: &str) -> Result<[i32; 9], String> {
    let vals: Result<Vec<i32>, _> = s
        .split(',')
        .map(|tok| tok.trim().parse::<i32>())
        .collect();
    let vals = vals.map_err(|e| format!("invalid --override-color-matrix integer: {e}"))?;
    if vals.len() != 9 {
        return Err(format!(
            "--override-color-matrix expects exactly 9 comma-separated integers, got {}",
            vals.len()
        ));
    }
    Ok([
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
    ])
}

fn cmd_export_profiles(args: &[String]) -> Result<(), String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut local_luts: Option<PathBuf> = None;
    let mut cameras = vec![CameraId::Gfx100II, CameraId::Gfx100S];
    let mut cameras_explicit = false;
    let mut dcp_paths: Vec<PathBuf> = Vec::new();
    let mut camera_model_override: Option<String> = None;
    let mut camera_slug_override: Option<String> = None;
    let mut headrooms = vec![HeadroomMode::Standard0Ev, HeadroomMode::HighLat4Ev];
    let mut override_cm: Option<[i32; 9]> = None;
    let mut title_map_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("missing --out-dir value")?));
            }
            "--local-luts" => {
                i += 1;
                local_luts = Some(PathBuf::from(args.get(i).ok_or("missing --local-luts value")?));
            }
            "--cameras" => {
                i += 1;
                let list = args.get(i).ok_or("missing --cameras value")?;
                cameras.clear();
                cameras_explicit = true;
                for tok in list.split(',').filter(|x| !x.trim().is_empty()) {
                    if tok.eq_ignore_ascii_case("all") {
                        cameras = CameraId::ALL.to_vec();
                        break;
                    }
                    let id = CameraId::from_slug(tok.trim())
                        .ok_or_else(|| format!("unknown camera slug: {tok}"))?;
                    cameras.push(id);
                }
            }
            "--from-dcp" => {
                i += 1;
                dcp_paths.push(PathBuf::from(
                    args.get(i).ok_or("missing --from-dcp value")?,
                ));
            }
            "--camera-model" => {
                i += 1;
                camera_model_override = Some(
                    args.get(i)
                        .ok_or("missing --camera-model value")?
                        .clone(),
                );
            }
            "--camera-slug" => {
                i += 1;
                camera_slug_override = Some(
                    args.get(i)
                        .ok_or("missing --camera-slug value")?
                        .clone(),
                );
            }
            "--headrooms" => {
                i += 1;
                headrooms = parse_headroom_list(args.get(i).ok_or("missing --headrooms value")?)?;
            }
            "--override-color-matrix" => {
                i += 1;
                override_cm = Some(parse_color_matrix_i32(
                    args.get(i).ok_or("missing --override-color-matrix value")?,
                )?);
            }
            "--title-map" => {
                i += 1;
                title_map_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing --title-map value")?,
                ));
            }
            other => return Err(format!("unexpected arg: {other}")),
        }
        i += 1;
    }

    let out_dir = out_dir.ok_or("export-profiles requires --out-dir <DIR>")?;
    let title_map: Option<HashMap<String, String>> = match title_map_path {
        Some(p) => {
            let txt = fs::read_to_string(&p)
                .map_err(|e| format!("failed to read --title-map {}: {e}", p.display()))?;
            let map: HashMap<String, String> = serde_json::from_str(&txt)
                .map_err(|e| format!("invalid JSON in --title-map {}: {e}", p.display()))?;
            Some(map)
        }
        None => None,
    };
    let t0 = Instant::now();
    let mut specs: Vec<CameraSpec> = Vec::new();
    if !dcp_paths.is_empty() {
        for p in &dcp_paths {
            let mut spec = CameraSpec::from_dcp_file(p)?;
            if let Some(ref model) = camera_model_override {
                spec = spec.override_camera_model(model, camera_slug_override.as_deref());
            } else if let Some(ref slug) = camera_slug_override {
                let model_copy = spec.unique_camera_model.to_string();
                spec = spec.override_camera_model(&model_copy, Some(slug));
            }
            if let Some(cm) = override_cm {
                spec = spec.override_color_matrix(cm);
            }
            specs.push(spec);
        }
    }
    if cameras_explicit || dcp_paths.is_empty() {
        for id in &cameras {
            let mut spec = id.spec();
            if let Some(ref model) = camera_model_override {
                spec = spec.override_camera_model(model, camera_slug_override.as_deref());
            }
            if let Some(cm) = override_cm {
                spec = spec.override_color_matrix(cm);
            }
            specs.push(spec);
        }
    }
    let summary = export_desktop_profile_suite_with_options(
        &out_dir,
        &specs,
        local_luts.as_deref(),
        &headrooms,
        title_map.as_ref(),
    )?;
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Exported desktop profiles in {:.2}s:\n  cameras: {:?}\n  DCP linear bases: {}\n  Lightroom XMP: {}\n  Capture One ICC v2: {}\n  Capture One .costyle: {}\n  spectral stocks: {}, local .cube looks: {}\n  out: {}",
        elapsed,
        summary.cameras,
        summary.dcp_count,
        summary.xmp_count,
        summary.icc_count,
        summary.costyle_count,
        summary.spectral_stocks,
        summary.local_cube_filters,
        summary.out_dir
    );
    Ok(())
}

fn cmd_develop(args: &[String], in_place_file: Option<&Path>) -> Result<(), String> {
    let mut input: Option<PathBuf> = in_place_file.map(|p| p.to_path_buf());
    let mut output: Option<PathBuf> = None;
    let mut stock_str: Option<String> = None;
    let mut cube_path: Option<PathBuf> = None;
    let mut cfg = DesktopFxConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or("missing --input value")?));
            }
            "--output" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("missing --output value")?));
            }
            "--stock" => {
                i += 1;
                stock_str = Some(args.get(i).ok_or("missing --stock value")?.clone());
            }
            "--cube" => {
                i += 1;
                cube_path = Some(PathBuf::from(args.get(i).ok_or("missing --cube value")?));
            }
            "--mode" => {
                i += 1;
                cfg.mode = match args.get(i).ok_or("missing --mode value")?.as_str() {
                    "develop" | "full" => DesktopFxMode::Develop,
                    "fx-only" | "fx_only" | "grain" => DesktopFxMode::FxOnly,
                    other => return Err(format!("unknown --mode: {other}")),
                };
            }
            "--format" => {
                i += 1;
                let f = args.get(i).ok_or("missing --format value")?;
                cfg.format = FilmFormat::from_str(f)
                    .ok_or_else(|| format!("unknown --format: {f} (expected 35mm|645|4x5)"))?;
            }
            "--halation" => {
                i += 1;
                cfg.halation = args
                    .get(i)
                    .ok_or("missing --halation value")?
                    .parse::<f32>()
                    .map_err(|e| e.to_string())?;
            }
            "--grain" => {
                i += 1;
                cfg.grain = args
                    .get(i)
                    .ok_or("missing --grain value")?
                    .parse::<f32>()
                    .map_err(|e| e.to_string())?;
            }
            "--ev" => {
                i += 1;
                cfg.exposure_ev = args
                    .get(i)
                    .ok_or("missing --ev value")?
                    .parse::<f32>()
                    .map_err(|e| e.to_string())?;
            }
            "--output-space" => {
                i += 1;
                cfg.output_space = parse_space(args.get(i).ok_or("missing --output-space value")?)?;
            }
            "--input-space" => {
                i += 1;
                cfg.input_space = Some(parse_space(args.get(i).ok_or("missing --input-space value")?)?);
            }
            "--seed" => {
                i += 1;
                cfg.seed = args
                    .get(i)
                    .ok_or("missing --seed value")?
                    .parse::<u32>()
                    .map_err(|e| e.to_string())?;
            }
            other => return Err(format!("unexpected arg: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or("missing --input <IN.tif>")?;
    let stock = match stock_str.as_deref() {
        Some(s) => Some(
            parse_spectral_stock_id(s)
                .ok_or_else(|| format!("unknown --stock ID: {s}"))?,
        ),
        None => None,
    };
    let custom_cube = match cube_path.as_deref() {
        Some(p) => Some(parse_cube_file(p).map_err(|e| format!("failed to parse cube: {e}"))?),
        None => None,
    };

    let t0 = Instant::now();
    let raw_bytes = fs::read(&input).map_err(|e| format!("failed to read {}: {e}", input.display()))?;
    let img = read_tiff(&raw_bytes)?;
    let (det_space, det_tf) = img.detect_color_encoding();
    let out_rgb = process_desktop_tiff(&img, stock, custom_cube.as_ref(), &cfg)?;
    let out_bytes = write_tiff_16bit_with_metadata(
        img.width,
        img.height,
        &out_rgb,
        cfg.output_space,
        TiffTransfer::Srgb,
        Some(&img.metadata),
    );

    if let Some(in_place) = in_place_file {
        // Atomic temp-file + rename (with short Windows lock retry) so Lightroom Classic / Capture One
        // never sees a partial file.
        let tmp_path = in_place.with_extension("rawstocktmp.tif");
        fs::write(&tmp_path, &out_bytes).map_err(|e| e.to_string())?;
        let mut last_err = None;
        for attempt in 0..5 {
            match fs::rename(&tmp_path, in_place) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 4 {
                        thread::sleep(Duration::from_millis(120));
                    }
                }
            }
        }
        if let Some(e) = last_err {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to replace {}: {e}", in_place.display()));
        }
        println!(
            "Updated {} in-place ({}x{}, in={:?}/{:?}, mode={:?}, hal={:.2}, grain={:.2}) in {:.2}s",
            in_place.display(),
            img.width,
            img.height,
            det_space,
            det_tf,
            cfg.mode,
            cfg.halation,
            cfg.grain,
            t0.elapsed().as_secs_f64()
        );
    } else {
        let output = output.ok_or("develop requires --output <OUT.tif>")?;
        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&output, &out_bytes).map_err(|e| e.to_string())?;
        println!(
            "Developed {} -> {} ({}x{}, in={:?}/{:?}, mode={:?}, hal={:.2}, grain={:.2}) in {:.2}s",
            input.display(),
            output.display(),
            img.width,
            img.height,
            det_space,
            det_tf,
            cfg.mode,
            cfg.halation,
            cfg.grain,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }
    let res = match args[0].as_str() {
        "export-profiles" => cmd_export_profiles(&args[1..]),
        "develop" => cmd_develop(&args[1..], None),
        "edit-in-place" => {
            if args.len() < 2 {
                Err("edit-in-place requires <FILE.tif>".into())
            } else {
                cmd_develop(&args[2..], Some(Path::new(&args[1])))
            }
        }
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
