#!/usr/bin/env bash
#
# Plot every diff field file with plot_fields.py.
# Diff files are named diff_<scale>.dat (e.g. diff_16.dat) and live in DIFFS_DIR.
#
# Usage:
#   ./plot.sh [-d diffs_dir] [-o out_dir] [-- extra plot_fields.py args...]
#
# Options:
#   -d   directory holding diff_<scale>.dat files (default: mpi_scale_results/diffs)
#   -o   directory to write the PNGs into          (default: figs)
#   --   everything after this is passed straight to plot_fields.py
#
# Examples:
#   ./plot.sh
#   ./plot.sh -o figs
#   ./plot.sh -d mpi_scale_results/diffs -o figs -- --gamma 1.0
#

set -euo pipefail

SCALES=(1 2 4 8 16 32)

FIELD_PY="plot_fields.py"
DIFFS_DIR="mpi_scale_results/diffs"
OUTDIR="figs"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d) DIFFS_DIR="$2"; shift 2 ;;
        -o) OUTDIR="$2";    shift 2 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *)  echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "$OUTDIR"

for scale in "${SCALES[@]}"; do
    file="$DIFFS_DIR/diff_${scale}.dat"
    if [[ ! -f "$file" ]]; then
        echo "skipping scale $scale: '$file' not found" >&2
        continue
    fi
    echo "=== plotting $file -> $OUTDIR/diff_${scale}.png ==="
    python3 "$FIELD_PY" "$file" \
        --kind diff \
        --outdir "$OUTDIR" \
        --name "diff_${scale}" \
        "${EXTRA_ARGS[@]}"
done

echo "=== Done. Plots written to '$OUTDIR' ==="
