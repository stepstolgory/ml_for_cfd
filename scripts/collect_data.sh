#!/usr/bin/env bash
#
# Generate the matched single/double precision CFD dataset in one sweep.
#
# Sweeps  precision x Reynolds number x scale factor, building each precision
# once and running every combination with a deterministic, resumable run
# number. Output is organised as
#
#     <outroot>/re_<re>/<precision>/psi_<nrun>.dat   (+ velocity_, colourmap_)
#     <outroot>/inputs.dat                           (per-run metadata)
#     <outroot>/run_conditions.txt                   (build/host provenance)
#
# so that dataset.py can pair single and double runs by configuration.
#
# Usage:
#   ./collect_data.sh [options]
#
# Options:
#   -m MODE        serial | mpi               (default: mpi)
#   -p NRANKS      MPI ranks                   (default: 4)
#   -n NUMITER     iteration cap               (default: 1000000)
#   -t TOL         convergence tolerance       (default: 1e-8)
#   -o OUTROOT     output root directory       (default: data/datasets/dataset)
#   --res LIST     Reynolds numbers, space- or comma-separated; use 'irrot'
#                  (or -1) for irrotational flow      (default: irrot)
#   --scales LIST  scale factors                       (default: 1 2 4 8 16)
#   --precisions L which precisions to run             (default: double single)
#   --src DIR      Fortran source dir (has the Makefile)
#                  (default: F-MPI for mpi, F-SER for serial)
#   --no-build     do not run make; use existing build/cfd_<prec>.exe
#   --keep-aux     keep colourmap_*.dat and *.plt (pruned by default)
#   --dry-run      print what would run, without building or running
#   -h, --help     show this help
#
# Run from the repository root, e.g.
#
# Examples:
#   scripts/collect_data.sh --res "100 400 1000" --scales "1 2 4 8"
#   scripts/collect_data.sh -m serial --res irrot --scales "1 2 4"
#

set -euo pipefail

# --- Defaults ----------------------------------------------------------------

MODE="mpi"
NRANKS=4
NUMITER=1000000
TOL="1e-8"
OUTROOT="data/datasets/dataset"
RES="irrot"
SCALES="1 2 4 8 16"
PRECISIONS="double single"
SRCDIR=""
DO_BUILD=1
# Build output, PER INVOCATION, so two sweeps can run at once. Sharing one
# F-MPI/build makes that impossible twice over: build_precision runs `make clean`
# between precisions, so a second sweep deletes the first's objects mid-compile;
# and copying onto a binary another sweep is executing fails with ETXTBSY,
# "Text file busy". The Makefile threads $(BUILDDIR) through every rule, so the
# override is enough. Nested under build/ so .gitignore still covers the output.
# Set BUILD_DIR=build to share a pre-built pair with --no-build.
BUILD_DIR="${BUILD_DIR:-build/$$}"
KEEP_AUX=0
DRY_RUN=0
MPIRUN="mpirun"

# --- Parse options -----------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m) MODE="$2"; shift 2 ;;
        -p) NRANKS="$2"; shift 2 ;;
        -n) NUMITER="$2"; shift 2 ;;
        -t) TOL="$2"; shift 2 ;;
        -o) OUTROOT="$2"; shift 2 ;;
        --res) RES="$2"; shift 2 ;;
        --scales) SCALES="$2"; shift 2 ;;
        --precisions) PRECISIONS="$2"; shift 2 ;;
        --src) SRCDIR="$2"; shift 2 ;;
        --no-build) DO_BUILD=0; shift ;;
        --keep-aux) KEEP_AUX=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Normalise list separators (allow commas).
RES="${RES//,/ }"
SCALES="${SCALES//,/ }"
PRECISIONS="${PRECISIONS//,/ }"

case "$MODE" in
    serial) : "${SRCDIR:=F-SER}" ;;
    mpi)    : "${SRCDIR:=F-MPI}" ;;
    *) echo "Error: mode must be 'serial' or 'mpi', got '$MODE'" >&2; exit 1 ;;
esac

if [[ ! -d "$SRCDIR" ]]; then
    echo "Error: source dir '$SRCDIR' not found" >&2; exit 1
fi

# --- Build each precision once ----------------------------------------------

build_precision() {
    local prec="$1" exe="$SRCDIR/$BUILD_DIR/cfd_$1.exe"
    if [[ "$DO_BUILD" -eq 0 ]]; then
        [[ -x "$exe" ]] || { echo "Error: --no-build but $exe missing" >&2; exit 1; }
        echo "using existing $exe"
        return
    fi
    echo "=== building $prec precision into $BUILD_DIR ==="
    # PREC maps straight to the Makefile (single / half); double is the
    # default build. Note PREC=half needs a compiler with 16-bit REALs
    # (CCE); gfortran will stop with a clear #error.
    if [[ "$prec" == "double" ]]; then
        make -C "$SRCDIR" BUILDDIR="$BUILD_DIR" clean >/dev/null
        make -C "$SRCDIR" BUILDDIR="$BUILD_DIR"
    else
        make -C "$SRCDIR" BUILDDIR="$BUILD_DIR" clean >/dev/null
        make -C "$SRCDIR" BUILDDIR="$BUILD_DIR" PREC="$prec"
    fi
    cp "$SRCDIR/$BUILD_DIR/cfd.exe" "$exe"
}

# --- Provenance --------------------------------------------------------------

write_conditions() {
    local f="$OUTROOT/run_conditions.txt"
    {
        echo "# CFD dataset run conditions"
        echo "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "host        : $(hostname)"
        echo "git_commit  : $(git rev-parse HEAD 2>/dev/null || echo n/a)"
        echo "git_dirty   : $(test -n "$(git status --porcelain 2>/dev/null)" && echo yes || echo no)"
        echo "mode        : $MODE"
        echo "n_ranks     : $NRANKS"
        echo "numiter_cap : $NUMITER"
        echo "tolerance   : $TOL"
        echo "precisions  : $PRECISIONS"
        echo "reynolds    : $RES"
        echo "scales      : $SCALES"
        echo "src_dir     : $SRCDIR"
        echo "compiler    : $(cd "$SRCDIR" && (mpif90 --version 2>/dev/null || gfortran --version 2>/dev/null || echo n/a) | head -1)"
    } > "$f"
    echo "wrote $f"
}

# --- Sweep -------------------------------------------------------------------

read -r -a RES_ARR  <<< "$RES"
read -r -a SCALE_ARR <<< "$SCALES"
read -r -a PREC_ARR  <<< "$PRECISIONS"
N_RES=${#RES_ARR[@]}
N_SCALES=${#SCALE_ARR[@]}

# Deterministic run number from sweep position, stable across re-runs (resume).
run_number() {            # args: prec_idx res_idx scale_idx
    echo $(( 1 + (($1 * N_RES + $2) * N_SCALES + $3) ))
}

mkdir -p "$OUTROOT"
export CFD_INPUTS="$(cd "$OUTROOT" && pwd)/inputs.dat"

[[ "$DRY_RUN" -eq 0 ]] && { for p in "${PREC_ARR[@]}"; do build_precision "$p"; done; write_conditions; }

n_done=0 n_skip=0
for pi in "${!PREC_ARR[@]}"; do
    prec="${PREC_ARR[$pi]}"
    exe="$SRCDIR/$BUILD_DIR/cfd_${prec}.exe"
    for ri in "${!RES_ARR[@]}"; do
        re="${RES_ARR[$ri]}"
        for si in "${!SCALE_ARR[@]}"; do
            scale="${SCALE_ARR[$si]}"
            nrun=$(run_number "$pi" "$ri" "$si")
            outdir="$OUTROOT/re_${re}/${prec}"
            mkdir -p "$outdir"

            # Resume: skip if this run's field file already exists.
            if [[ -f "$outdir/psi_${nrun}.dat" ]]; then
                echo "skip  nrun=$nrun ($prec re=$re scale=$scale) — already present"
                n_skip=$((n_skip + 1))
                continue
            fi

            # Reynolds flag: omit -r for irrotational flow.
            re_args=()
            if [[ "$re" != "irrot" && "$re" != "-1" ]]; then re_args=(-r "$re"); fi

            echo "run   nrun=$nrun ($prec re=$re scale=$scale) -> $outdir"
            cmd=("$exe" "$scale" "$NUMITER" -nrun "$nrun" -outdir "$outdir" -tol "$TOL" "${re_args[@]}")
            if [[ "$MODE" == "mpi" ]]; then
                cmd=("$MPIRUN" -n "$NRANKS" "${cmd[@]}")
            fi

            if [[ "$DRY_RUN" -eq 1 ]]; then
                printf '       %q ' "${cmd[@]}"; echo
            else
                "${cmd[@]}"
                if [[ "$KEEP_AUX" -eq 0 ]]; then
                    rm -f "$outdir/colourmap_${nrun}.dat" "$outdir"/*.plt
                fi
            fi
            n_done=$((n_done + 1))
        done
    done
done

echo "=== sweep complete: $n_done run(s), $n_skip skipped. Output in '$OUTROOT' ==="
[[ "$DRY_RUN" -eq 0 ]] && echo "next: python scripts/dataset.py qc $OUTROOT/inputs.dat && python scripts/dataset.py diff $OUTROOT/inputs.dat"
