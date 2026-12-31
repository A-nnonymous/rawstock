#![forbid(unsafe_code)]
//! CLI baker and quantitative ColorChecker / HDR-ramp evaluator for clean-room physical
//! spectral film stocks (`# rawstock_scene_log: apple_log`, `33^3`, `Display P3`).

use cam_colorimetry::{
    apple_log_encode_f64, linear_to_srgb_oetf, srgb_oetf_to_linear, ColorPrimaries, DisplayP3,
    DISPLAY_P3_TO_REC2020_F64, DISPLAY_P3_TO_SRGB_F64, SRGB_TO_DISPLAY_P3_F64,
};
use cam_lut::{sample_tetrahedral, CalibratedSpectralFilm, Lut3D, SpectralFilmId};
use std::path::{Path, PathBuf};

/// Standard 24-patch ColorChecker Classic approximate D65 sRGB values (public BabelColor reference).
const MACBETH_SRGB_U8: [([u8; 3], &str); 24] = [
    ([115, 82, 68], "Dark Skin"),
    ([194, 150, 130], "Light Skin"),
    ([98, 122, 157], "Blue Sky"),
    ([87, 108, 67], "Foliage"),
    ([133, 128, 177], "Blue Flower"),
    ([103, 189, 170], "Bluish Green"),
    ([214, 126, 44], "Orange"),
    ([80, 91, 166], "Purplish Blue"),
    ([193, 90, 99], "Moderate Red"),
    ([94, 60, 108], "Purple"),
    ([157, 188, 64], "Yellow Green"),
    ([224, 163, 46], "Orange Yellow"),
    ([56, 61, 150], "Blue"),
    ([70, 148, 73], "Green"),
    ([175, 54, 60], "Red"),
    ([231, 199, 31], "Yellow"),
    ([187, 86, 149], "Magenta"),
    ([8, 133, 161], "Cyan"),
    ([243, 243, 242], "White"),
    ([200, 200, 200], "Neutral 8"),
    ([160, 160, 160], "Neutral 6.5"),
    ([122, 122, 121], "Neutral 5"),
    ([85, 85, 85], "Neutral 3.5"),
    ([52, 52, 52], "Black"),
];

const STRESS_COLORS_P3: [([f64; 3], &str); 5] = [
    ([0.75, 0.12, 0.10], "Red"),
    ([0.92, 0.42, 0.08], "Orange"),
    ([0.55, 0.34, 0.24], "Skin"),
    ([0.14, 0.56, 0.18], "Green"),
    ([0.12, 0.28, 0.85], "Blue"),
];

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn srgb_u8_to_p3_lin(rgb: [u8; 3]) -> [f64; 3] {
    let s = [
        srgb_oetf_to_linear(rgb[0] as f32 / 255.0) as f64,
        srgb_oetf_to_linear(rgb[1] as f32 / 255.0) as f64,
        srgb_oetf_to_linear(rgb[2] as f32 / 255.0) as f64,
    ];
    let p = mat3_vec(SRGB_TO_DISPLAY_P3_F64, s);
    [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)]
}

fn p3_oetf_to_srgb_u8(oetf: [f32; 3]) -> [u8; 3] {
    let lin = [
        srgb_oetf_to_linear(oetf[0]) as f64,
        srgb_oetf_to_linear(oetf[1]) as f64,
        srgb_oetf_to_linear(oetf[2]) as f64,
    ];
    let s = mat3_vec(DISPLAY_P3_TO_SRGB_F64, lin);
    [
        (linear_to_srgb_oetf(s[0].clamp(0.0, 1.0) as f32) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8,
        (linear_to_srgb_oetf(s[1].clamp(0.0, 1.0) as f32) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8,
        (linear_to_srgb_oetf(s[2].clamp(0.0, 1.0) as f32) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

fn p3_oetf_to_hue_deg(oetf: [f32; 3]) -> f64 {
    let r = srgb_oetf_to_linear(oetf[0]) as f64;
    let g = srgb_oetf_to_linear(oetf[1]) as f64;
    let b = srgb_oetf_to_linear(oetf[2]) as f64;
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    if d < 1e-6 {
        return 0.0;
    }
    let h = if (mx - r).abs() < 1e-9 {
        ((g - b) / d).rem_euclid(6.0)
    } else if (mx - g).abs() < 1e-9 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h * 60.0
}

fn hue_diff_deg(a: f64, b: f64) -> f64 {
    let d = (a - b).abs() % 360.0;
    if d > 180.0 {
        360.0 - d
    } else {
        d
    }
}

fn eval_lut_scene_p3(lut: &Lut3D, p3_lin: [f64; 3]) -> [f32; 3] {
    let rec = mat3_vec(DISPLAY_P3_TO_REC2020_F64, p3_lin);
    let sh = [
        apple_log_encode_f64(rec[0]) as f32,
        apple_log_encode_f64(rec[1]) as f32,
        apple_log_encode_f64(rec[2]) as f32,
    ];
    sample_tetrahedral(lut, sh)
}

fn write_manifest(manifest_path: &Path, entries: &[(SpectralFilmId, String)]) -> Result<(), String> {
    let mut out = String::from(
        "# Rawstock Clean-Room Physical Spectral Film Manifest\n\n\
        All `.cube` files listed below are generated deterministically by \
        `cargo run --release -p cam-lut --bin bake_spectral_film` from first-principles \
        81-band spectral photochemistry models (`Apache-2.0 OR MIT`, zero third-party LUT tables).\n\n",
    );
    for (id, sha) in entries {
        let (h, g) = id.film_fx();
        let fx_note = if h > 0.0 || g > 0.0 {
            format!(", `# rawstock_film_fx: halation={h:.2} grain={g:.2}`")
        } else {
            String::new()
        };
        out.push_str(&format!(
            "- `{}`: {} (`# rawstock_scene_log: apple_log`{fx_note}, 33^3, sha256 `{sha}`)\n",
            id.file_name(),
            id.description()
        ));
    }
    std::fs::write(manifest_path, out)
        .map_err(|e| format!("write {}: {e}", manifest_path.display()))
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn emit_report(out_dir: &Path, baked: &[(SpectralFilmId, Lut3D)]) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all: {e}"))?;
    let lw = DisplayP3::LUMA_WEIGHTS_F32;

    let mut json = String::from("{\n  \"macbeth_names\": [");
    for (i, (_, name)) in MACBETH_SRGB_U8.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!("\"{}\"", json_escape(name)));
    }
    json.push_str("],\n  \"ramp_evs\": [");
    let ramp_evs: Vec<f64> = (0..=22).map(|i| -5.0 + i as f64 * 0.5).collect();
    for (i, ev) in ramp_evs.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!("{ev:.1}"));
    }
    json.push_str("],\n  \"stress_names\": [");
    for (i, (_, name)) in STRESS_COLORS_P3.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!("\"{}\"", json_escape(name)));
    }
    json.push_str("],\n  \"stress_evs\": [0.0, 1.0, 2.0, 3.0, 4.0],\n  \"rows\": [\n");

    println!(
        "{:<16} {:<10} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9}",
        "Preset", "Group", "Shadow", "Midgray", "+3EV", "+5.5EV", "HiSlope", "MaxHueΔ"
    );
    for (ri, (id, lut)) in baked.iter().enumerate() {
        let label = id.ui_label();
        let group = "物理胶片";
        let mut mac_hex = Vec::with_capacity(24);
        for &(srgb_u8, _) in &MACBETH_SRGB_U8 {
            let p3 = srgb_u8_to_p3_lin(srgb_u8);
            let out = eval_lut_scene_p3(lut, p3);
            let u = p3_oetf_to_srgb_u8(out);
            mac_hex.push(format!("\"#{:02x}{:02x}{:02x}\"", u[0], u[1], u[2]));
        }
        let mut ramp_hex = Vec::with_capacity(ramp_evs.len());
        let mut ramp_ys = Vec::with_capacity(ramp_evs.len());
        for &ev in &ramp_evs {
            let lin = 0.18 * 2.0f64.powf(ev);
            let out = eval_lut_scene_p3(lut, [lin, lin, lin]);
            let u = p3_oetf_to_srgb_u8(out);
            ramp_hex.push(format!("\"#{:02x}{:02x}{:02x}\"", u[0], u[1], u[2]));
            ramp_ys.push(lw[0] * out[0] + lw[1] * out[1] + lw[2] * out[2]);
        }
        let luma_of = |lin: f64| -> f32 {
            let out = eval_lut_scene_p3(lut, [lin, lin, lin]);
            lw[0] * out[0] + lw[1] * out[1] + lw[2] * out[2]
        };
        let y_sh = luma_of(0.005);
        let y_mid = luma_of(0.18);
        let y_p3 = luma_of(0.18 * 8.0);
        let y_p55 = luma_of(0.18 * 2.0f64.powf(5.5));
        let hi_slope = y_p55 - y_p3;

        let mut stress_hex = Vec::new();
        let mut max_hue_d = 0.0f64;
        for &(base_p3, _) in &STRESS_COLORS_P3 {
            let h0 = p3_oetf_to_hue_deg(eval_lut_scene_p3(lut, base_p3));
            let mut row_c = Vec::new();
            for &ev in &[0.0f64, 1.0, 2.0, 3.0, 4.0] {
                let sc = 2.0f64.powf(ev);
                let out = eval_lut_scene_p3(lut, [base_p3[0] * sc, base_p3[1] * sc, base_p3[2] * sc]);
                let u = p3_oetf_to_srgb_u8(out);
                row_c.push(format!("\"#{:02x}{:02x}{:02x}\"", u[0], u[1], u[2]));
                let sat = out[0].max(out[1]).max(out[2]) - out[0].min(out[1]).min(out[2]);
                if (1.0..=3.0).contains(&ev) && sat > 0.05 && !lut.is_strictly_achromatic() {
                    let hd = hue_diff_deg(h0, p3_oetf_to_hue_deg(out));
                    if hd > max_hue_d {
                        max_hue_d = hd;
                    }
                }
            }
            stress_hex.push(format!("[{}]", row_c.join(",")));
        }

        let (hal, grn) = id.film_fx();
        println!(
            "{:<16} {:<10} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>9.4} {:>8.2}d",
            label, group, y_sh, y_mid, y_p3, y_p55, hi_slope, max_hue_d
        );
        if ri > 0 {
            json.push_str(",\n");
        }
        let ry_str: Vec<String> = ramp_ys.iter().map(|v| format!("{v:.5}")).collect();
        json.push_str(&format!(
            "    {{\"id\": \"{}\", \"label\": \"{}\", \"title\": \"{}\", \"group\": \"{}\", \"achromatic\": {}, \"halation\": {hal:.2}, \"grain\": {grn:.2}, \"shadow\": {y_sh:.5}, \"midgray\": {y_mid:.5}, \"p3ev\": {y_p3:.5}, \"p55ev\": {y_p55:.5}, \"hi_slope\": {hi_slope:.5}, \"max_hue_deg\": {max_hue_d:.3}, \"macbeth\": [{}], \"ramp\": [{}], \"ramp_ys\": [{}], \"stress\": [{}]}}",
            json_escape(id.file_name()),
            json_escape(label),
            json_escape(id.title()),
            json_escape(group),
            lut.is_strictly_achromatic(),
            mac_hex.join(","),
            ramp_hex.join(","),
            ry_str.join(","),
            stress_hex.join(",")
        ));
    }
    json.push_str("\n  ]\n}\n");
    let json_path = out_dir.join("report_data.json");
    std::fs::write(&json_path, json).map_err(|e| format!("write report_data.json: {e}"))?;
    eprintln!("wrote {}", json_path.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let mut out_dir = repo_root.join("android/app/src/main/assets/luts/spectral");
    let mut report_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                if let Some(v) = args.get(i + 1) {
                    out_dir = PathBuf::from(v);
                    i += 1;
                }
            }
            "--report" => {
                if let Some(v) = args.get(i + 1) {
                    report_dir = Some(PathBuf::from(v));
                    i += 1;
                }
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }

    let mut baked: Vec<(SpectralFilmId, Lut3D)> = Vec::with_capacity(SpectralFilmId::ALL.len());
    let mut manifest_entries: Vec<(SpectralFilmId, String)> =
        Vec::with_capacity(SpectralFilmId::ALL.len());

    for id in SpectralFilmId::ALL {
        let model = CalibratedSpectralFilm::build(id);
        let lut = model.bake_apple_log_lut(33);
        let text = model.serialize_cube(&lut);
        let dest = out_dir.join(id.file_name());
        std::fs::write(&dest, text.as_bytes()).expect("write spectral .cube");
        eprintln!("wrote {} (sha256={})", dest.display(), lut.sha256);
        manifest_entries.push((id, lut.sha256.clone()));
        baked.push((id, lut));
    }

    let manifest_path = out_dir.join("MANIFEST.md");
    if let Err(e) = write_manifest(&manifest_path, &manifest_entries) {
        eprintln!("ERROR writing MANIFEST.md: {e}");
        std::process::exit(1);
    }
    eprintln!("wrote {}", manifest_path.display());

    if let Some(ref rd) = report_dir {
        if let Err(e) = emit_report(rd, &baked) {
            eprintln!("ERROR emitting report: {e}");
            std::process::exit(1);
        }
    }
}
