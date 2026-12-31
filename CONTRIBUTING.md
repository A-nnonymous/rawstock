# Contributing to Rawstock

Thank you for your interest in contributing to Rawstock!

## Clean-Room & Licensing Policy

Rawstock is dual-licensed under **Apache-2.0 OR MIT**. By submitting a contribution, you agree that your contribution is licensed under the same dual license without additional terms.

To keep the repository clean-room and legally safe for everyone:

1. **No third-party proprietary LUTs or profiles**: Never commit `.cube`, `.dcp`, `.xmp`, `.icm`, `.icc`, `.costyle`, `.apk`, `.so`, or keystore files. All generated artifacts are excluded by `.gitignore` and enforced by `scripts/verify_release_gate.py`.
2. **No proprietary trademarks in clean-room source**: Avoid brand/film trademark names in `crates/cam-lut/`, `android/`, `README.md`, and core `crates/cam-desktop/src/*.rs` modules (nominative camera identifiers for EXIF/DNG interoperability live strictly in `crates/cam-desktop/src/camera.rs`, `NOTICE`, and `docs/DESKTOP_WORKFLOW.md`).
3. **No secrets or personal machine paths**: Never hardcode keystore passwords, tokens, personal user directories, or internal hostnames.
4. **Keep `#![forbid(unsafe_code)]`**: Pure-Rust crates (`cam-colorimetry`, `cam-desktop`, `cam-lut` spectral engine, etc.) enforce `#![forbid(unsafe_code)]`.

## Development Workflow

### Prerequisites

- **Desktop / Core Rust**: Rust stable (`1.75+`) and Python 3.10+ (for `scripts/verify_release_gate.py`).
- **Android App**: JDK 17+, Android SDK & NDK 27+, `rustup target add aarch64-linux-android`, Gradle 8.11+.

### Running Verification Locally

Before opening a pull request, run:

```bash
# 1. Colorimetry single-source parity check
cargo run --release -p cam-colorimetry --bin emit_colorimetry -- --check

# 2. Rust release tests (Linux / macOS full workspace)
cargo test --release --workspace

# (Windows desktop & core crates)
cargo test --release -p cam-colorimetry -p cam-core -p cam-lut -p cam-color -p cam-desktop

# 3. Spectral film bake check
cargo run --release -p cam-lut --bin bake_spectral_film -- --out-dir out/ci_spectral

# 4. All 29 structural, shader-safety & clean-room gates
python3 scripts/verify_release_gate.py
```

If you modify colorimetry constants in `crates/cam-colorimetry`, regenerate synchronized Kotlin/Python/WGSL files via:

```bash
cargo run --release -p cam-colorimetry --bin emit_colorimetry -- --write
```

### Adding Camera Profiles to `cam-desktop`

Before adding a built-in camera to `crates/cam-desktop/src/camera.rs`:

1. Verify the exact Adobe DNG Tag `50708` (`UniqueCameraModelRestriction`) string (watch spacing carefully, e.g. `Fujifilm GFX 100 II` vs `Nikon D5300`).
2. Confirm neutral-white preservation (`FM * [1,1,1] == D50Icc` to `< 1e-12`) via `cargo test --release -p cam-desktop`.
3. Update `NOTICE` Section 2 & Section 4 accordingly.
4. For one-off or custom cameras, prefer using `rawstock-desktop export-profiles --from-dcp <FILE.dcp>` without modifying source code.
