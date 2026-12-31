# Rawstock Desktop Film Workflow (Lightroom Classic, Capture One & 102MP Scene-Linear TIFF FX)

`crates/cam-desktop` brings Rawstock's clean-room 81-band physical spectral photochemical film engine (`Apache-2.0 OR MIT`) and scene-linear optical film FX to desktop RAW workflows on **Windows** and **macOS**.

Built-in camera profiles include `gfx100ii` (`Fujifilm GFX 100 II`), `gfx100sii` (`Fujifilm GFX 100S II`), `gfx100rf` (`Fujifilm GFX 100RF`), `gfx100s` (`Fujifilm GFX 100S`), and `d5300` (`Nikon D5300`) — nominative model identifiers used solely for EXIF/DNG/Capture One profile matching (Rawstock is not affiliated with or endorsed by any camera or software manufacturer). Any other camera can be targeted directly from an existing Adobe `.dcp` via `--from-dcp <FILE.dcp>` or manually via `--camera-model` + `--override-color-matrix`.

## 1. Color-Management Architecture (Zero Double Tone-Mapping)

Every generated desktop profile is mathematically coupled to a **strictly linear** base curve so that the host editor's built-in S-curve never stacks on top of the film Hurter-Driffield curve:

1. **Lightroom Classic / Adobe Camera Raw (`.dcp` + `.xmp`)**:
   - **Linear `.dcp` Base Profile**: Emits required `ColorMatrix1` (D65), unscaled `ForwardMatrix1` (`FM1 * [1,1,1] == D50Icc`), identity `ProfileToneCurve = [(0,0), (1,1)]`, `DefaultBlackRender = None (1)`, and `BaselineExposureOffset` (`0.0 EV` for `Standard0Ev`, `-2.0 EV` for `HighLat4Ev`).
   - **Enhanced Profile `.xmp` (`dng_rgb_table`)**: `32^3` `u16` delta-encoded table in `Rec.2020` primaries (`primaries_Rec2020 = 4`) + `sRGB` gamma (`1`) + `gamut_extend` (`1`), axis-aligned directly with `CalibratedSpectralFilm::develop_rec2020_linear`.
   - **Recommended variants**:
     - `[HighLat]` (`-2.0 EV` offset in `.dcp`, `+4.47 EV` highlight shoulder above 18% middle gray) for bright skies and sunlit highlights at `Exposure = 0.00`.
     - `[0EV]` (`0.0 EV` offset, `+2.47 EV` shoulder) for maximum shadow LUT node density in low-key scenes.
   - **Adobe DNG SDK `kMaxDivisions3D = 32` ceiling**: For full `+5.87 EV` (`10.6x`) highlight headroom with sub-`0.5 ΔE2000` shadow fidelity, use Capture One ICC v2 (`4096-entry AppleLog shaper + 33^3 CLUT`) or `rawstock-desktop` 32-bit float HDR TIFF (`65^3` AppleLog LUT).

2. **Capture One (`.icm` + `.costyle`)**:
   - **ICC v2.4 `scnr` Camera Input Profile**: Uses `PCS = XYZ ` (`u1Fixed15Number`, avoiding v2 Lab `±128` chroma clipping and v4 rejections), a 4096-entry `apple_log_encode_f64` 1D input shaper, and a `33^3` 16-bit CLUT.
   - **Paired `.costyle` Preset**: Locks `FilmCurve` to the camera's Linear Response curve, sets matching `Exposure` (`0` for `0EV`, `-2` for `HighLat +4.5EV`), and binds optional grain metadata.

3. **102MP Scene-Linear Optical FX (`rawstock-desktop` CLI + `RawstockFilmFX.lrplugin` + `Edit With`)**:
   - **TIFF I/O & Metadata**: Reads uncompressed, ZIP/Deflate, and LZW (`Compression = 5`, including `Predictor = 2`) 16-bit unsigned and 32-bit float TIFFs (strip or tiled), and preserves source XMP, EXIF sub-IFD, GPS sub-IFD, IPTC, Orientation, and resolution tags on output.
   - **Full Develop Mode (`--mode develop`)**: Decodes a linear 16-bit or 32-bit float TIFF into linear `Rec.2020`, computes energy-conserving area-weighted mean dual-scale halation (`256x192`, diagonal-normalized Gaussian), develops via `65^3` AppleLog 81-band spectral film (or custom `--cube`), and applies 3-orientation rotated isotropic organic grain (`--format 645 | 35mm | 4x5`).
   - **Grain-Only Mode (`--mode fx-only`)**: On already-graded TIFFs exported from native `.xmp`/`.icm`, runs isotropic format-driven grain only (halation is strictly disabled).

## 2. Quick Start (Windows — Lightroom Classic)

```powershell
# 1. Install rawstock-desktop.exe (pure Rust; works with either MSVC or x86_64-pc-windows-gnu)
cargo install --path crates/cam-desktop --bin rawstock-desktop

# 2. Bake profiles for built-in cameras (or load any camera directly via --from-dcp)
rawstock-desktop export-profiles `
  --out-dir out\desktop_profiles `
  --cameras gfx100ii,d5300

# Optional: load any camera straight from Lightroom's Adobe Standard .dcp
rawstock-desktop export-profiles `
  --out-dir out\desktop_profiles `
  --from-dcp "C:\Program Files\Adobe\Adobe Lightroom Classic\Resources\CameraProfiles\Adobe Standard\Nikon D5300 Adobe Standard.dcp"

# Optional: add local display-domain .cube looks and/or custom display titles (--title-map)
rawstock-desktop export-profiles `
  --out-dir out\desktop_profiles `
  --cameras gfx100ii,d5300 `
  --local-luts out\local_luts `
  --title-map out\titles.json

# 3. Install .dcp, .xmp, and RawstockFilmFX.lrplugin (with bundled rawstock-desktop.exe)
powershell -ExecutionPolicy Bypass -File desktop\windows\install_profiles.ps1
```

Restart Lightroom Classic:
- Linear `.dcp` profiles install to `%APPDATA%\Adobe\CameraRaw\CameraProfiles\Rawstock\`
- Enhanced `.xmp` profiles install to `%APPDATA%\Adobe\CameraRaw\Settings\Rawstock\`
- `RawstockFilmFX.lrplugin` installs to `%APPDATA%\Adobe\Lightroom\Modules\RawstockFilmFX.lrplugin\`

## 3. Quick Start (macOS)

```bash
# 1. Bake all 14 clean-room spectral profiles (and optional user .cube looks)
cargo run --release --bin rawstock-desktop -- export-profiles \
  --out-dir out/desktop_profiles \
  --cameras gfx100ii,gfx100s,d5300

# 2. Override camera model & ColorMatrix2 D65 manually (9 comma-separated i32 values in 1e-4 units)
cargo run --release --bin rawstock-desktop -- export-profiles \
  --out-dir out/desktop_profiles \
  --cameras gfx100ii \
  --camera-model "Fujifilm GFX 100 II" \
  --override-color-matrix 12806,-5779,-1110,-3546,11507,2318,-177,996,5715

# 3. Install into Lightroom Classic & Capture One user directories
chmod +x desktop/macos/install_profiles.sh desktop/macos/rawstock_edit_with.sh
./desktop/macos/install_profiles.sh out/desktop_profiles

# 4. Install rawstock-desktop CLI for RawstockFilmFX.lrplugin / Edit With
cargo install --path crates/cam-desktop --bin rawstock-desktop
```

## 4. Lightroom Classic Practical Guide & FAQ

| Workflow Goal | Base Profile in LrC | Plugin (`Rawstock Film FX`) Settings | Notes |
| --- | --- | --- | --- |
| Fast non-destructive color grading (no halation) | Any `Rawstock ... [HighLat]` (sunlit/high-DR) or `[0EV]` (low-key) `.xmp` | Not needed | Supports LrC Amount slider (`0–200%`), zero double tone-mapping |
| Add physical format grain on top of `.xmp` grades | Any `Rawstock ...` `.xmp` | `Mode = fx-only`, `Format = 645` (MF) or `35mm` (FF/APS-C) | Halation is strictly disabled in `fx-only` mode |
| Full scene-linear Halation + `65^3` Spectral Film + Grain | `Rawstock Linear 0EV` | `Mode = develop`, `Scene EV Shift = 0.0` | Best for normal/low-key scenes without clipped highlights |
| Full scene-linear Halation + high-DR shoulder (`+4.47 EV`) | `Rawstock Linear HighLat +4.5EV` | `Mode = develop`, `Scene EV Shift = +2.0` | Compensates `-2.0 EV` DCP baseline offset before halation & H&D curve |
| Optical FX with your own `.cube` LUT | `Rawstock Linear 0EV` / `HighLat` | `Mode = develop`, pick `.cube` via `Custom .cube -> Browse...` | Overrides `Spectral Stock`; preserves XMP/EXIF/IPTC metadata |

### Troubleshooting

- **Profiles do not appear in Lightroom Classic's Profile Browser**:
  - Lightroom matches `UniqueCameraModelRestriction` (DCP Tag `50708` / XMP `crs:CameraModelRestriction`) strictly, including spaces (e.g., `Fujifilm GFX 100 II`, not `Fujifilm GFX100 II`).
  - Use `--from-dcp "<path to Adobe Standard .dcp>"` so `rawstock-desktop` extracts the exact Tag `50708` string and D65 `ColorMatrix` directly from Adobe's profile.
  - Always restart Lightroom Classic after copying `.dcp` or `.xmp` files.
- **Custom display names (`--title-map`)**:
  - Pass a local JSON object `{ "<slug>": "<Display Title>" }` via `--title-map` to customize profile names locally without modifying source files.
- **Capture One Windows paths**:
  - Input ICC profiles (`.icm`): `C:\Windows\System32\spool\drivers\color\`
  - Styles (`.costyle`): `%LOCALAPPDATA%\CaptureOne\Styles50\Rawstock\`

## 5. Clean-Room & Git Hygiene

Generated `.dcp`, `.xmp`, `.icm`, `.icc`, `.costyle`, and `.cube` files (as well as `out/`) are excluded globally via `.gitignore` and enforced by `scripts/verify_release_gate.py`.
