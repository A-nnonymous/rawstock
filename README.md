# Rawstock

**Scene-referred computational RAW camera & cross-platform desktop physical spectral film suite.**

[![CI](https://github.com/A-nnonymous/rawstock/actions/workflows/ci.yml/badge.svg)](https://github.com/A-nnonymous/rawstock/actions/workflows/ci.yml)
[![License: Apache-2.0 OR MIT](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](LICENSE-APACHE)

Rawstock develops sensor-linear photons directly from Bayer RAW without synthetic sharpening halos, AI texture fabrication, or stacked tone curves. The repository unifies:

- **Desktop Film Suite (`rawstock-desktop` + `RawstockFilmFX.lrplugin`)** for **Windows & macOS**: bakes strictly linear Adobe `.dcp` + `32³` `.xmp` Enhanced Profiles for Lightroom Classic / Camera Raw, Capture One ICC v2.4 (`mft2`, `PCS = XYZ`) + `.costyle` styles, and develops 16-bit / 32-bit float TIFFs (up to 102MP+) with scene-linear anti-halation and format-driven isotropic organic grain.
- **Android Computational RAW Camera (`dev.rawstock.cam`)**: zero-copy Camera2 + Rust/Vulkan/wgpu striped compute pipeline (`FP32`/`FP16` parity-gated), pure Android SDK UI with zero Compose / Material3 / AndroidX bloat, HDR+ burst merge, Mono Pro high-acutance monochrome pipeline, and batch `.cube` Look Pack folder importer.
- **Clean-Room 81-Band Physical Spectral Film Engine (`crates/cam-lut`)**: 14 deterministic spectral film stocks and 3 neutral procedural built-ins generated from first-principles CIE 1931 / D65 colorimetry, Beer-Lambert CMY dye absorption, Richards Hurter-Driffield curves, and row-sum-1.0 DIR coupler matrices (`Apache-2.0 OR MIT`, zero third-party LUT tables).

---

## Highlights & Design Principles

- **Scene-referred honesty**: Linear optical pipeline from sensor unpack through demosaic, PSF deconvolution, highlight reconstruction, gamut compression, and photochemical rendering.
- **Zero double tone-mapping on desktop**: Every Lightroom Classic `.xmp` profile pairs with a strictly linear `.dcp` base (`ProfileToneCurve = [(0,0),(1,1)]`, `DefaultBlackRender = None`), and every Capture One `.costyle` locks the camera's Linear Response curve so the host editor's built-in S-curve never stacks on top of the film H&D curve.
- **Any camera via `--from-dcp`**: Built-in matrices for supported cameras plus `--from-dcp <FILE.dcp>` to read exact `UniqueCameraModelRestriction` (Tag `50708`) and D65 `ColorMatrix` directly from any existing Adobe Standard `.dcp`.
- **Single-source colorimetry**: `crates/cam-colorimetry` code-generates WGSL, Kotlin/GLSL, and Python constants verified by CI (`emit_colorimetry --check`) for exact viewfinder-to-still-to-desktop parity.
- **Pure-Rust `#![forbid(unsafe_code)]` desktop & colorimetry core**: Zero C/C++ build dependencies for `cam-desktop`, `cam-colorimetry`, `cam-core`, `cam-lut`, and `cam-color`.

---

## Quick Start: Desktop (Lightroom Classic / Capture One / TIFF FX)

Requires Rust stable (`1.75+`). On Windows, `cam-desktop` is 100% pure Rust and compiles cleanly with either `x86_64-pc-windows-msvc` or `x86_64-pc-windows-gnu`.

### Windows (PowerShell)

```powershell
# 1. Build and install rawstock-desktop.exe
cargo install --path crates/cam-desktop --bin rawstock-desktop

# 2. Bake profiles for built-in cameras (or pass --from-dcp for any camera model)
rawstock-desktop export-profiles --out-dir out\desktop_profiles --cameras gfx100ii,d5300

# Optional: load any camera straight from an existing Adobe Standard .dcp
rawstock-desktop export-profiles `
  --out-dir out\desktop_profiles `
  --from-dcp "C:\Program Files\Adobe\Adobe Lightroom Classic\Resources\CameraProfiles\Adobe Standard\<Camera> Adobe Standard.dcp"

# 3. Install .dcp, .xmp, and RawstockFilmFX.lrplugin into Lightroom Classic
powershell -ExecutionPolicy Bypass -File desktop\windows\install_profiles.ps1
```

### macOS

```bash
# 1. Install rawstock-desktop
cargo install --path crates/cam-desktop --bin rawstock-desktop

# 2. Bake profiles for Lightroom Classic & Capture One
rawstock-desktop export-profiles --out-dir out/desktop_profiles --cameras gfx100ii,gfx100s,d5300

# 3. Install into Lightroom Classic & Capture One user directories
chmod +x desktop/macos/install_profiles.sh desktop/macos/rawstock_edit_with.sh
./desktop/macos/install_profiles.sh out/desktop_profiles
```

See [docs/DESKTOP_WORKFLOW.md](docs/DESKTOP_WORKFLOW.md) for full `--from-dcp`, `--local-luts`, `--title-map`, `--override-color-matrix`, `RawstockFilmFX.lrplugin` (`develop` vs `fx-only`), Capture One ICC v2, and TIFF LZW/EXIF/XMP metadata details.

---

## Clean-Room Spectral Film Stocks (14)

Generated deterministically from first-principles 81-band photochemistry as `33^3` `Display P3` `.cube` files (`# rawstock_scene_log: apple_log`) and baked directly in `f64` for desktop `.xmp` / ICC v2 / `65^3` TIFF FX:

| Stock ID | UI Label | Topology | Film FX (`halation`, `grain`) | Character |
| --- | --- | --- | --- | --- |
| `daylight_print` | 日光负片 | PrintPaper | - | Balanced daylight negative and optical print paper |
| `warm_portrait` | 人像暖负 | PrintPaper | - | Warm amber-balanced portrait negative with long highlight shoulder |
| `cine_print` | 电影印片 | PrintPaper | - | Cinema negative + high-density print stock with cyan-teal shadows |
| `vivid_positive` | 鲜明正片 | ReversalSlide | - | High-purity direct reversal slide transparency |
| `silver_pan_400` | 全色银盐 | SilverMono | - | Panchromatic silver-halide monochrome (`r == g == b`, Mono Pro ready) |
| `portrait_160` | 柔和人像 160 | PrintPaper | - | Fine-grain ISO 160 portrait negative with pastel highlight DIR release |
| `portrait_400` | 暖金人像 400 | PrintPaper | - | Balanced ISO 400 portrait negative with golden skin rolloff |
| `portrait_800` | 高感人像 800 | PrintPaper | - | High-speed ISO 800 editorial portrait negative |
| `studio_color_800` | 影棚彩负 800 | PrintPaper | - | High-gamut RA-4 studio optical print paper response |
| `editorial_scan_800` | 纪实扫描 800 | PrintPaper | `0.32`, `0.22` | Narrow-band LED scanner model with cyan sky separation and optical FX |
| `documentary_matte` | 纪实低饱和 | PrintPaper | - | Restrained low-saturation documentary negative, cool-slate shadows |
| `urban_split_neg` | 街头青橙 | PrintPaper | `0.18`, `0.16` | Crisp street negative with emerald-slate shadows and warm amber highlights |
| `deep_silver_mono` | 深银高反差 | SilverMono | - | Red-weighted panchromatic monochrome with deep D-max (`r == g == b`, Mono Pro ready) |
| `crisp_positive` | 明快反转 | ReversalSlide | - | Crisp neutral reversal transparency with smooth highlight rolloff |

### Built-In Procedural Looks & User Look Packs

- **Built-in**: `Neutral`, `Rawstock Mute`, `Rawstock Amber`, `Rawstock Ortho Mono` (`r == g == b`).
- **User `.cube` & Look Pack Folder Import (Android)**: Open Settings -> `导入与校准` -> `导入 .cube 滤镜` or `批量导入 Look Pack 文件夹` (pure Android SDK `DocumentsContract`, scans root plus 1 subfolder level, max 64 files / 16 MiB per file, validated through Rust before atomic persistence).
- **User `.cube` Cascade (Desktop)**: Pass `--local-luts <DIR>` to `rawstock-desktop export-profiles` to cascade display-referred `.cube` files cleanly with OpenDRT into Lightroom `.xmp` and Capture One `.icm`/`.costyle` profiles.
- **Custom `.cube` Directives**: Canonical headers are `# rawstock_no_bias`, `# rawstock_scene_log: apple_log|slog3|flog2`, `# rawstock_anchor_midgray`, and `# rawstock_film_fx: halation=<0..1> grain=<0..1>`. Legacy `# k100_*` directives remain supported for backwards compatibility.

---

## Repository Layout

| Path | Description |
| --- | --- |
| `crates/cam-colorimetry` | Single-source primaries, Bradford CAT, transfer curves, OpenDRT, ICC v4 helpers, and multi-language codegen (`emit_colorimetry`) |
| `crates/cam-core` | Shared radiometry, recipe, contract, and calibration types |
| `crates/cam-raw-io` | Lossless RAW unpack, DNG writer, streaming JPEG, UltraHDR GainMap, and HEIC color/EXIF injection |
| `crates/cam-color` | Demosaic, highlight reconstruction, row-banding removal, HDR+ burst merge, optical FX (`film_fx`), and Mono Pro CPU oracle |
| `crates/cam-lut` | `.cube` parser (`# rawstock_*` + legacy `# k100_*`), 3 procedural built-ins, 14 clean-room 81-band spectral film stocks, and `bake_spectral_film` CLI |
| `crates/cam-gpu` | Vulkan/Metal `wgpu` striped compute engine (`FP32`/`FP16` parity gates, QGLC-safe shaders, pre-warp burst merge) |
| `crates/cam-desktop` | `rawstock-desktop` CLI for Lightroom Classic `.dcp`/`.xmp`, Capture One ICC v2.4/`.costyle`, `--from-dcp`, and 102MP scene-linear TIFF halation + organic grain |
| `crates/cam-android-jni` | Thin `librawstock.so` JNI bridge (46 exports, `panic = "unwind"` safe boundary) |
| `android/` | Pure-SDK Kotlin Camera2 app (`dev.rawstock.cam`), 16 KB aligned `arm64-v8a` packaging, pure `DocumentsContract` Look Pack folder importer |
| `desktop/` | Cross-platform (Windows & macOS) `RawstockFilmFX.lrplugin` Lightroom Classic export plugin and profile installers |
| `docs/` | Technical architecture ([ARCHITECTURE.md](docs/ARCHITECTURE.md)) and desktop color-management guide ([DESKTOP_WORKFLOW.md](docs/DESKTOP_WORKFLOW.md)) |
| `scripts/verify_release_gate.py` | 29 automated structural, shader-safety, clean-room, trademark, secret, R8, JNI, and APK verification gates |

---

## Build & Verification

### 1. Host Tests, Colorimetry Parity & Clean-Room Gate

```bash
cargo test --release --workspace
cargo run --release -p cam-colorimetry --bin emit_colorimetry -- --check
cargo run --release -p cam-lut --bin bake_spectral_film
python3 scripts/verify_release_gate.py
```

On Windows without a Vulkan/Android build environment, run the desktop & color-science suite directly:

```powershell
cargo test --release -p cam-colorimetry -p cam-core -p cam-lut -p cam-color -p cam-desktop
cargo run --release -p cam-colorimetry --bin emit_colorimetry -- --check
python3 scripts/verify_release_gate.py
```

### 2. Android Release Build (Unsigned or Env-Var Signed)

Requires JDK 17+, Android SDK/NDK 27+, Rust `aarch64-linux-android` target, and Gradle 8.11+.

```bash
export ANDROID_SDK_ROOT=/path/to/android-sdk
export ANDROID_NDK_HOME=$ANDROID_SDK_ROOT/ndk/27.3.13750724

# Bake the 14 clean-room spectral .cube files (gitignored)
cargo run --release -p cam-lut --bin bake_spectral_film

# Unsigned contributor release APK (no secrets required)
gradle -p android :app:assembleRelease

# Optional: signed release APK via environment variables (never hardcode or commit keystores)
export RAWSTOCK_KEYSTORE_PATH=/path/to/release.jks
export RAWSTOCK_KEYSTORE_PASS=...
export RAWSTOCK_KEY_ALIAS=...
export RAWSTOCK_KEY_PASS=...
gradle -p android :app:assembleRelease

# Full build gate (R8, 46 JNI symbols, 14/14 MANIFEST SHA-256, 16 KB align, v3 signature)
python3 scripts/verify_release_gate.py --check-build \
  --apk android/app/build/outputs/apk/release/app-release.apk \
  --expect-spectral-cubes 14 \
  --expect-version-code 1 \
  --expect-version-name 0.1.0
```

Pass `-PincludeSpectralLuts=false` to build an empty-LUT base APK, or `-PskipRustBuild=true` when `android/app/src/main/jniLibs/arm64-v8a/librawstock.so` is already compiled.

---

## References & Acknowledgments

Rawstock is an independent, clean-room implementation (`Apache-2.0 OR MIT`) built on established color-science standards and peer-reviewed computational photography literature:

- **Burst Merge & HDR**: S. W. Hasinoff et al., *"Burst Photography for High Dynamic Range and Low-Light Imaging on Mobile Cameras"*, ACM SIGGRAPH Asia 2016.
- **Multi-Frame Super-Resolution**: B. Wronski et al., *"Handheld Multi-Frame Super-Resolution"*, ACM SIGGRAPH 2019 (structure-tensor anisotropic kernel gather).
- **Spectral Reflectance Upsampling**: W. Jakob and J. Hanika, *"A Low-Dimensional Function Space for Efficient Spectral Upsampling"*, Eurographics 2019; ISO 11664-1 (CIE 1931 2-deg observer) & ISO 11664-2 (CIE D65 SPD).
- **Demosaicing & Highlight Reconstruction**: L. Sanz Rodríguez, *Ratio Corrected Demosaicing (RCD)*; H. Schwalm & darktable contributors, *Inpaint Opposed* highlight chromaticity reconstruction concept.
- **Display Rendering Transforms**: J. Smith (*OpenDRT*) and T. Sobotka (*AgX*).
- **Auto White Balance & Upsampling**: Y. Qian et al., *"On Finding Gray Pixels"*, IEEE CVPR 2019; J. Kopf et al., *"Joint Bilateral Upsampling"*, ACM SIGGRAPH 2007.
- **3D LUT & Profile Standards**: Adobe DNG 1.7 Specification (`dng_rgb_table`, DCP), ICC.1:2001-04 / ICC v4.3, and LibRaw public `adobe_coeff` reference matrices (see [NOTICE](NOTICE)).
- **Community Acknowledgments**: Thanks to **Yaogeng Jiang** (`y-g-jiang`) and the broader open computational-photography community for public discussions and insights on near-black readout-noise statistics, sensor dynamic range, and mobile RAW imaging workflows.

## Documentation & Community

- [docs/DESKTOP_WORKFLOW.md](docs/DESKTOP_WORKFLOW.md) — Lightroom Classic, Capture One, `--from-dcp`, `--local-luts`, `--title-map`, and 102MP scene-linear TIFF FX guide
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Pipeline architecture, single-source colorimetry, 81-band spectral physics, and GPU striped compute overview
- [CONTRIBUTING.md](CONTRIBUTING.md) — Development workflow, clean-room IP policy, and release gate requirements
- [SECURITY.md](SECURITY.md) — Security reporting and safety guarantees

## License & Disclaimer

Dual-licensed under `Apache-2.0 OR MIT`, at your option. See [LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT), and [NOTICE](NOTICE) for vendored crate attributions, LibRaw `adobe_coeff` disclosure, and trademark non-affiliation notice.

Nominative camera and software names are used solely for file-format and profile interoperability. Rawstock is an independent open-source project and is not affiliated with, sponsored by, or endorsed by any camera, film, or software manufacturer. Provided "AS IS", without warranty of any kind.
