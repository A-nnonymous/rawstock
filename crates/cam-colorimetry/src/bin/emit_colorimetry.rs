#![forbid(unsafe_code)]
//! CLI to emit (`--write`) or drift-check (`--check`) all generated colorimetry artifacts:
//! - `android/app/src/main/java/dev/rawstock/cam/ColorimetryGenerated.kt`
//! - `scripts/_colorimetry_generated.py`
//! - `// @begin-colorimetry-generated ... // @end-colorimetry-generated` blocks in
//!   `crates/cam-gpu/shaders/pass2_color_drt_lut.wgsl` and `pass2_color_drt_lut_f16.wgsl`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use cam_colorimetry::codegen::{
    render_kotlin_colorimetry, render_python_colorimetry, render_wgsl_constants_snippet,
};

const BEGIN_MARKER: &str = "// @begin-colorimetry-generated\n";
const END_MARKER: &str = "// @end-colorimetry-generated\n";

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<root>/crates/cam-colorimetry`
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("cam-colorimetry must live under <workspace>/crates/cam-colorimetry")
        .to_path_buf()
}

fn normalize_lf(s: &str) -> String {
    s.replace("\r\n", "\n")
}

fn sync_whole_file(path: &Path, expected: &str, write: bool) -> Result<bool, String> {
    let existing = std::fs::read_to_string(path).ok().map(|s| normalize_lf(&s));
    if existing.as_deref() == Some(expected) {
        return Ok(true);
    }
    if write {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        std::fs::write(path, expected)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        eprintln!("wrote {}", path.display());
        Ok(true)
    } else {
        eprintln!("DRIFT: {} does not match cam-colorimetry output", path.display());
        Ok(false)
    }
}

fn sync_wgsl_block(path: &Path, snippet: &str, write: bool) -> Result<bool, String> {
    let raw_text = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let text = normalize_lf(&raw_text);
    let Some(start) = text.find(BEGIN_MARKER) else {
        return Err(format!(
            "{} is missing `{}` marker",
            path.display(),
            BEGIN_MARKER.trim()
        ));
    };
    let Some(end_rel) = text[start..].find(END_MARKER) else {
        return Err(format!(
            "{} is missing `{}` marker",
            path.display(),
            END_MARKER.trim()
        ));
    };
    let end = start + end_rel + END_MARKER.len();
    let current_block = &text[start..end];
    if current_block == snippet {
        return Ok(true);
    }
    if write {
        let mut updated = String::with_capacity(text.len() + snippet.len());
        updated.push_str(&text[..start]);
        updated.push_str(snippet);
        updated.push_str(&text[end..]);
        std::fs::write(path, updated)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        eprintln!("updated generated block in {}", path.display());
        Ok(true)
    } else {
        eprintln!(
            "DRIFT: generated colorimetry block in {} is out of sync",
            path.display()
        );
        Ok(false)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let write = args.iter().any(|a| a == "--write");
    let check = args.iter().any(|a| a == "--check");
    if write == check {
        eprintln!("Usage: emit_colorimetry (--write | --check) [--skip-wgsl]");
        return ExitCode::from(2);
    }
    let skip_wgsl = args.iter().any(|a| a == "--skip-wgsl");

    let root = workspace_root();
    let kt_path = root.join("android/app/src/main/java/dev/rawstock/cam/ColorimetryGenerated.kt");
    let py_path = root.join("scripts/_colorimetry_generated.py");
    let wgsl_paths = [
        root.join("crates/cam-gpu/shaders/pass2_color_drt_lut.wgsl"),
        root.join("crates/cam-gpu/shaders/pass2_color_drt_lut_f16.wgsl"),
        root.join("crates/cam-gpu/shaders/pass2_mono_drt_lut.wgsl"),
        root.join("crates/cam-gpu/shaders/pass2_mono_drt_lut_f16.wgsl"),
    ];

    let mut all_ok = true;
    match sync_whole_file(&kt_path, &render_kotlin_colorimetry(), write) {
        Ok(ok) => all_ok &= ok,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    }
    match sync_whole_file(&py_path, &render_python_colorimetry(), write) {
        Ok(ok) => all_ok &= ok,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    }
    if !skip_wgsl {
        let snippet = render_wgsl_constants_snippet();
        for p in &wgsl_paths {
            match sync_wgsl_block(p, &snippet, write) {
                Ok(ok) => all_ok &= ok,
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    if all_ok {
        if check {
            eprintln!("OK: all generated colorimetry artifacts match cam-colorimetry.");
        }
        ExitCode::SUCCESS
    } else {
        eprintln!("Run `cargo run -p cam-colorimetry --bin emit_colorimetry -- --write` to update.");
        ExitCode::FAILURE
    }
}
