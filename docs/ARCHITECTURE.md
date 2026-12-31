# Rawstock Architecture

This document summarizes the technical architecture shared across Rawstock's colorimetry kernel, 81-band physical spectral film engine, desktop profile/TIFF suite, and Android computational RAW camera.

## 1. Single-Source Colorimetry (`crates/cam-colorimetry`)

Every color transform in Rawstock originates from one `#![forbid(unsafe_code)]` Rust crate:

- **Primaries & Whitepoints**: sRGB, Display P3, ProPhoto RGB, Rec.2020, CIE D65, and ICC D50 (`s15Fixed16Number` exact).
- **Chromatic Adaptation**: Bradford and CAT16 transforms.
- **Transfer Curves**: Exact sRGB / Display P3 OETF/EOTF, AppleLog scene-referred log encoding (`apple_log_encode_f64` / `apple_log_decode_f64`), and Fritsch-Carlson monotone cubic PCHIP splines.
- **Gamut & DRT**: Smooth ACES-style gamut compression, constant-luminance gamut projection (`project_to_gamut_const_luma_space`), and OpenDRT.
- **Multi-Language Codegen (`emit_colorimetry`)**: Synchronizes `android/app/src/main/java/dev/rawstock/cam/ColorimetryGenerated.kt`, `scripts/_colorimetry_generated.py`, and the generated constant blocks inside `crates/cam-gpu/shaders/pass2_*_drt_lut*.wgsl`. CI enforces zero drift via `emit_colorimetry --check`.

## 2. 81-Band Physical Spectral Photochemistry (`crates/cam-lut`)

All 14 built-in spectral stocks are computed in `f64` over `380..=780 nm` at `5 nm` resolution (81 bins, ISO 11664-1 CIE 1931 2-deg CMFs & ISO 11664-2 D65 SPD):

```text
Linear Rec.2020 (D65)
  -> HDR-safe smooth sigmoid spectral reflectance upsampling (scale factored out)
  -> Asymmetric silver-halide emulsion spectral sensitivity integration
  -> Richards logistic Hurter-Driffield (H&D) density curve
  -> Row-sum-1.0 DIR interlayer coupler inhibition matrix (+ optional highlight release)
  -> Beer-Lambert subtractive CMY dye absorption:
       * PrintPaper: negative -> Planckian enlarger (auto-solved dichroic filtration)
                     -> optical print paper emulsion & H&D -> paper CMY dyes -> D65 view
       * ReversalSlide: direct bleached positive dye transmittance -> D65 lightbox
       * SilverMono: panchromatic silver-halide -> variable-contrast fiber paper (r == g == b)
  -> Constant-luminance Display P3 projection -> Display P3 OETF
```

For real-time Android preview/still execution and 102MP desktop TIFF FX, each stock is baked into a `33³` or `65³` `AppleLog` 3D LUT (`SPECTRAL_APPLE_LOG_MIN = 0.145` to `0.985`, spanning up to `+5.88 EV` above 18% middle gray with uniform stops-per-node density).

## 3. Desktop Color Management & Optical FX (`crates/cam-desktop`)

### Zero Double Tone-Mapping

Desktop RAW editors apply an implicit base tone curve unless explicitly neutralized:

- **Lightroom Classic / Camera Raw**:
  - `.dcp` base profile (`dcp.rs`): emits `ColorMatrix1` (D65), unscaled `ForwardMatrix1` (`FM1 * [1,1,1] == D50Icc`), strictly linear `ProfileToneCurve = [(0,0),(1,1)]`, `DefaultBlackRender = None (1)`, and `BaselineExposureOffset` (`0.0 EV` or `-2.0 EV`).
  - `.xmp` Enhanced Profile (`xmp.rs`): `32³` `u16` delta-encoded `dng_rgb_table` (`primaries_Rec2020 = 4`, `gamma_sRGB = 1`, `gamut_extend = 1`, zlib + Adobe Base85 + MD5 fingerprint) aligned axis-for-axis with `CalibratedSpectralFilm::develop_rec2020_linear`.
  - Any camera can be targeted without source changes via `--from-dcp <FILE.dcp>` (reads Tag `50708` `UniqueCameraModelRestriction` and D65 `ColorMatrix` directly) or `--camera-model` + `--override-color-matrix`.
- **Capture One**:
  - ICC v2.4 `scnr` input profile (`icc_c1.rs`): `PCS = XYZ ` (`u1Fixed15Number`, avoiding v2 Lab `±128` chroma clipping) with a 4096-entry `AppleLog` 1D shaper + `33³` 16-bit CLUT (`mft2`), plus wtpt-reconciled ColorSync matrix tags.
  - `.costyle` style locks `Linear Response` and matching `Exposure` offset.

### 102MP Scene-Linear TIFF FX (`desktop_fx.rs` & `tiff_io.rs`)

- **TIFF I/O**: Pure-Rust reader/writer supporting 16-bit unsigned and 32-bit IEEE float RGB TIFFs (little/big-endian, strip/tiled, uncompressed / ZIP Deflate / LZW `Compression = 5`, horizontal differencing `Predictor = 2`), preserving XMP (tag `700`), EXIF sub-IFD, GPS sub-IFD, IPTC, Orientation, and resolution tags.
- **Halation**: Energy-conserving area-weighted mean excess radiance (`256x192` adaptive grid, zero max-pooling), diagonal-normalized separable Gaussian blur (uniform diffuse fields are exact fixed points), applied strictly in scene-linear space *before* the film H&D curve.
- **Organic Dye-Cloud Grain**: Format-driven (`645` / `35mm` / `4x5`) 3-orientation rotated value noise (`0°`, `37°`, `71°`) eliminating axial lattice anisotropy, with exact pure-black (`Y <= 0.03`) and pure-white (`Y >= 1.0`) tapering and strict `r == g == b` preservation on monochrome stocks/LUTs.
- **`FxOnly` Physics Guard**: Disables halation unconditionally on already-graded display TIFFs.

## 4. Android Computational Camera (`crates/cam-gpu`, `crates/cam-color`, `android/`)

- **Zero-copy capture & preview**: Pure Android SDK Camera2 + GLES 3.1 viewfinder (`GlZeroCopyPreview.kt`) synchronized to the Rust/wgpu still pipeline via shared colorimetry constants.
- **Striped Vulkan/wgpu Compute (`crates/cam-gpu`)**: Memory-bounded striped compute execution (`FP32` and `FP16` parity-gated against the CPU oracle in `crates/cam-color`), QGLC-safe WGSL shaders (verified statically by `naga` and Gate 8), pre-warp HDR+ burst merge, optical PSF deconvolution, row-banding suppression, and dedicated Mono Pro high-acutance monochrome shaders.
- **Safe JNI Boundary (`crates/cam-android-jni`)**: 46 exported symbols compiled with `panic = "unwind"` and guarded boundaries so native errors never abort the camera process.
- **Automated Release Gate (`scripts/verify_release_gate.py`)**: 29 static and build-time gates verifying colorimetry parity, shader register/barrier safety, memory budgets, clean-room git hygiene, trademark/secret scanning, JNI symbol exports, 16 KB alignment, and R8 integrity.

## 5. References & Acknowledgments

All modules in Rawstock are clean-room implementations informed by published imaging science and open standards:

1. S. W. Hasinoff et al., *"Burst Photography for High Dynamic Range and Low-Light Imaging on Mobile Cameras"*, ACM Trans. Graph. (SIGGRAPH Asia), 2016.
2. B. Wronski et al., *"Handheld Multi-Frame Super-Resolution"*, ACM Trans. Graph. (SIGGRAPH), 2019.
3. W. Jakob and J. Hanika, *"A Low-Dimensional Function Space for Efficient Spectral Upsampling"*, Computer Graphics Forum (Eurographics), 2019.
4. Y. Qian et al., *"On Finding Gray Pixels"*, IEEE/CVF CVPR, 2019.
5. J. Kopf, M. F. Cohen, D. Lischinski, and M. Uyttendaele, *"Joint Bilateral Upsampling"*, ACM Trans. Graph. (SIGGRAPH), 2007.
6. L. Sanz Rodríguez, *Ratio Corrected Demosaicing (RCD)*; H. Schwalm & darktable contributors, *Inpaint Opposed* highlight reconstruction; J. Smith, *OpenDRT*; T. Sobotka, *AgX*.
7. ISO 11664-1:2019 (CIE 1931 2-deg CMFs), ISO 11664-2:2022 (CIE D65 SPD), Adobe DNG 1.7 Specification, ICC.1:2001-04 / ICC v4.3.
8. Community acknowledgment to **Yaogeng Jiang** (`y-g-jiang`) and the open computational-photography community for public discussions on near-black readout-noise statistics and RAW sensor analysis.
