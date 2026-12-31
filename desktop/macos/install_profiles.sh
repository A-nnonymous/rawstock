#!/usr/bin/env bash
set -euo pipefail

# Installs freshly baked Rawstock Lightroom Classic (.dcp + .xmp) and Capture One (.icm + .costyle)
# profiles into standard macOS user directories.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PROFILE_DIR="${1:-${REPO_ROOT}/out/desktop_profiles}"

if [[ ! -d "${PROFILE_DIR}" ]]; then
  echo "Profile directory not found: ${PROFILE_DIR}" >&2
  echo "Run first: cargo run --release --bin rawstock-desktop -- export-profiles --out-dir out/desktop_profiles" >&2
  exit 1
fi

LRC_DCP_DST="${HOME}/Library/Application Support/Adobe/CameraRaw/CameraProfiles/Rawstock"
LRC_XMP_DST="${HOME}/Library/Application Support/Adobe/CameraRaw/Settings/Rawstock"
C1_ICC_DST="${HOME}/Library/ColorSync/Profiles"
C1_STYLE_DST="${HOME}/Library/Application Support/Capture One/Styles/Rawstock"

mkdir -p "${LRC_DCP_DST}" "${LRC_XMP_DST}" "${C1_ICC_DST}" "${C1_STYLE_DST}"

echo "Installing Lightroom Classic Linear DCP base profiles -> ${LRC_DCP_DST}"
cp -f "${PROFILE_DIR}/LightroomClassic/CameraProfiles/"*.dcp "${LRC_DCP_DST}/"

echo "Installing Lightroom Classic Enhanced Profiles (.xmp) -> ${LRC_XMP_DST}"
cp -Rf "${PROFILE_DIR}/LightroomClassic/Settings/"* "${LRC_XMP_DST}/"

echo "Installing Capture One ICC v2 Input Profiles (.icm) -> ${C1_ICC_DST}"
cp -f "${PROFILE_DIR}/CaptureOne/ColorSyncProfiles/"*.icm "${C1_ICC_DST}/"

echo "Installing Capture One Styles (.costyle) -> ${C1_STYLE_DST}"
cp -Rf "${PROFILE_DIR}/CaptureOne/Styles/"* "${C1_STYLE_DST}/"

echo "Done. Restart Lightroom Classic and/or Capture One to load Rawstock profiles."
