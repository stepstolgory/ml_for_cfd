#!/usr/bin/env bash
#
# Grid search over scale factor for the CFD code (serial or MPI).
# Scale factor doubles each run: 1, 2, 4, 8, 16, 32.
# The run number increments on every run.
#
# Usage:
#   ./run_gridsearch.sh [-m serial|mpi] [-n numiter] [-p nranks] [-- extra cfd args...]
#
# Options:
#   -m   mode: "serial" (default) or "mpi"
#   -n   number of iterations (default 10000)
#   -p   number of MPI ranks (mpi mode only, default 4)
#   --   everything after this is passed straight to the executable
#
# Examples:
#   ./run_gridsearch.sh
#   ./run_gridsearch.sh -n 20000
#   ./run_gridsearch.sh -m mpi -p 8 -n 20000
#   ./run_gridsearch.sh -m mpi -p 4 -- -r 1.0
#

set -euo pipefail

# --- Defaults ----------------------------------------------------------------

MODE="serial"
NUMITER=1000000
NRANKS=4
OUTDIR="results"
SCALES=(1 2 4 8 16 )

SER_EXE="./build/cfd.exe"      # serial executable
MPI_EXE="./build/cfd.exe"      # MPI executable (adjust if built separately)
MPIRUN="mpirun"                # launcher: mpirun, mpiexec, or srun on ARCHER2

# --- Parse options -----------------------------------------------------------

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m) MODE="$2";    shift 2 ;;
        -n) NUMITER="$2"; shift 2 ;;
        -p) NRANKS="$2";  shift 2 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *)  echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# --- Validation --------------------------------------------------------------

case "$MODE" in
    serial) EXE="$SER_EXE" ;;
    mpi)    EXE="$MPI_EXE" ;;
    *)      echo "Error: mode must be 'serial' or 'mpi', got '$MODE'" >&2; exit 1 ;;
esac

if [[ ! -x "$EXE" ]]; then
    echo "Error: executable not found or not runnable at '$EXE'" >&2
    exit 1
fi

if [[ "$MODE" == "mpi" ]] && ! command -v "$MPIRUN" >/dev/null 2>&1; then
    echo "Error: launcher '$MPIRUN' not found in PATH" >&2
    exit 1
fi

mkdir -p "$OUTDIR"

# --- Grid search -------------------------------------------------------------

nrun=6
for scale in "${SCALES[@]}"; do

    if [[ "$MODE" == "mpi" ]]; then
        echo "=== Run $nrun: mode=mpi, ranks=$NRANKS, scale=$scale, numiter=$NUMITER ==="
        "$MPIRUN" -n "$NRANKS" "$EXE" "$scale" "$NUMITER" \
            -nrun "$nrun" \
            -outdir "$OUTDIR" \
	    -tol 1E-8 \
            "${EXTRA_ARGS[@]}"
    else
        echo "=== Run $nrun: mode=serial, scale=$scale, numiter=$NUMITER ==="
        "$EXE" "$scale" "$NUMITER" \
            -nrun "$nrun" \
	    -tol 1E-8 \
            -outdir "$OUTDIR" \
            "${EXTRA_ARGS[@]}"
    fi

    nrun=$((nrun + 1))
done

echo "=== All runs complete. Output in '$OUTDIR' ==="
