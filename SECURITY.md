# Security Policy

## Scope & Safety Design

- Core colorimetry, LUT parsing, TIFF I/O, and desktop profile generation (`cam-colorimetry`, `cam-desktop`, `cam-lut`) are written in safe Rust (`#![forbid(unsafe_code)]`) with strict bounds checking on untrusted binary inputs (`.cube`, `.dcp`, `.tif`, ICC profiles).
- Android Look Pack imports (`DocumentsContract`) enforce file count/size caps, validate every `.cube` file in Rust before atomic persistence, and never execute external code.
- Release APK signing uses environment variables exclusively (`RAWSTOCK_KEYSTORE_*`); no keystores or signing secrets are stored in this repository.
- Desktop Lightroom Classic plugin (`RawstockFilmFX.lrplugin`) sanitizes all command-line arguments on both Windows and macOS before invoking `rawstock-desktop`.

## Reporting a Vulnerability

If you discover a security issue (such as a parser crash/DoS on malformed `.cube`/`.tif`/`.dcp` files, command injection in desktop scripts/plugins, or JNI memory safety bug), please report it privately via GitHub Security Advisories on this repository rather than opening a public issue.

Please include:
- Affected component and version/commit SHA
- Minimal reproduction steps or sample input
- Expected vs. actual behavior
