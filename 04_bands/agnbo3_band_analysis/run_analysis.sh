#!/usr/bin/env bash
set -euo pipefail

# Run from 04_bands/ (default) or pass the data directory as the first argument.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPT_DIR/analyze_bandstructure.py"
BAND_DIR="${1:-.}"
BAND_DIR="$(cd "$BAND_DIR" && pwd)"
cd "$BAND_DIR"

PYTHON="${PYTHON:-python3}"

EIG="agnbo3_bandstructureo_DS2_EIG.nc"
GSR="agnbo3_bandstructureo_DS2_GSR.nc"
ABI="agnbo3_bandstructure.abi"
AGR="agnbo3_bandstructureo_DS2_EBANDS.agr"

if [[ ! -f "$EIG" && ! -f "$GSR" && ! -f "$AGR" ]]; then
    echo "ERROR: No EIG.nc, GSR.nc, or EBANDS.agr input found in $(pwd)." >&2
    exit 1
fi

if [[ -f "$EIG" ]]; then
    INPUT="$EIG"
elif [[ -f "$GSR" ]]; then
    INPUT="$GSR"
else
    # AGR is passed as a fallback; the Python script will read it directly.
    INPUT="missing_EIG.nc"
fi

ARGS=(--eig "$INPUT" --gsr "$GSR" --abi "$ABI" --nocc 25 --group-gap-tol 0.05 --plot-max 5.0 --output band_analysis_results)
if [[ -f "$AGR" ]]; then
    ARGS+=(--agr "$AGR")
fi

"$PYTHON" "$SCRIPT" "${ARGS[@]}"
