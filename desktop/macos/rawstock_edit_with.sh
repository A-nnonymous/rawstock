#!/usr/bin/env bash
set -euo pipefail

# Drop-in macOS "Edit With" external-editor wrapper for Capture One & Lightroom Classic.
#
# Usage:
#   RAWSTOCK_STOCK=editorial_scan_800 RAWSTOCK_FORMAT=645 RAWSTOCK_HALATION=0.32 RAWSTOCK_GRAIN=0.22 \
#     ./rawstock_edit_with.sh /path/to/exported.tif

BIN="${RAWSTOCK_BIN:-$(command -v rawstock-desktop || echo "${HOME}/.cargo/bin/rawstock-desktop")}"
MODE="${RAWSTOCK_MODE:-develop}"
STOCK="${RAWSTOCK_STOCK:-editorial_scan_800}"
FORMAT="${RAWSTOCK_FORMAT:-645}"
HALATION="${RAWSTOCK_HALATION:-0.32}"
GRAIN="${RAWSTOCK_GRAIN:-0.22}"
EV="${RAWSTOCK_EV:-0.0}"
OUT_SPACE="${RAWSTOCK_OUT_SPACE:-p3}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <file1.tif> [file2.tif ...]" >&2
  exit 1
fi

for tif in "$@"; do
  "${BIN}" edit-in-place "${tif}" \
    --mode "${MODE}" \
    --stock "${STOCK}" \
    --format "${FORMAT}" \
    --halation "${HALATION}" \
    --grain "${GRAIN}" \
    --ev "${EV}" \
    --output-space "${OUT_SPACE}"
done
