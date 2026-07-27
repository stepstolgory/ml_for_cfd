#!/bin/bash
#SBATCH --job-name=cfd_dataset
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --time=05:00:00
#SBATCH --account=e609     
#SBATCH --partition=standard
#SBATCH --qos=standard                   
#SBATCH --output=cfd_dataset_%j.out
#SBATCH --error=cfd_dataset_%j.err
#
# ============================================================================
# ARCHER2 data-collection sweep for the single/double precision CFD dataset.
# This is the srun + Cray-modules counterpart to collect_data.sh (which uses
# mpirun and is meant for a laptop/WSL).
#
# It sweeps  precision x Reynolds x scale, writing one psi_<nrun>.dat per run
# plus the inputs.dat metadata (the in-solver velocity/colourmap/.plt output is
# already disabled, so each run writes only the raw field + metadata). Pair and
# QC the result locally afterwards with dataset.py.
#
# ARCHER2 specifics handled below — read these before submitting:
#   * /work only: compute nodes do NOT mount /home. This script, the F-MPI
#     source, and the output directory MUST live on /work
#     (e.g. /work/<proj>/<proj>/<user>/summer_internship). Submit from there.
#   * Build wrapper: ARCHER2 uses the Cray wrapper 'ftn', not the Makefile's
#     default 'mpif90'. Handled via 'make FC=ftn' below. The wrapper drives
#     whichever compiler the loaded PrgEnv provides (CCE or GNU).
#   * Launcher: srun (not mpirun), with --hint=nomultithread so only the 128
#     physical cores per node are used (not the 256 SMT threads).
#   * Budget: set --account above to your project's budget code.
#   * Half precision (PREC=half, 16-bit) needs the Cray compiler: gfortran
#     has no 16-bit REAL kind, so with COMPILER=gnu the half runs are
#     skipped automatically (with a warning).
#
# Usage:
#   # from the repository root on a /work directory:
#   sbatch scripts/submit_archer2.slurm                             # Cray (default)
#   sbatch --export=ALL,COMPILER=gnu scripts/submit_archer2.slurm   # GNU (no half)
#
# Tip: building can also be done once on the login node beforehand (faster than
# inside the allocation); if the build/cfd_<prec>.exe executables already exist
# this script will rebuild them anyway — delete the build block below if you
# prefer to pre-build.
# ============================================================================

# --- Programming environment ------------------------------------------------
# COMPILER selects the toolchain behind the ftn wrapper:
#   cray (default) : ARCHER2's default PrgEnv-cray (CCE) — supports half
#   gnu            : PrgEnv-gnu (gfortran) — no half precision
# cray-mpich comes with either PrgEnv module set and provides the MPI library.
COMPILER="${COMPILER:-cray}"
case "$COMPILER" in
    cray) ;;                          # PrgEnv-cray is the ARCHER2 default
    gnu)  module load PrgEnv-gnu ;;
    *) echo "ERROR: COMPILER must be 'cray' or 'gnu' (got '$COMPILER')" >&2
       exit 1 ;;
esac

set -euo pipefail

# srun on recent Slurm no longer inherits --cpus-per-task automatically.
export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"

# --- User-editable sweep parameters -----------------------------------------
SRC_DIR="${SLURM_SUBMIT_DIR}/F-MPI"          # CFD source (on /work)
OUTROOT="${SLURM_SUBMIT_DIR}/data/datasets/dataset_converged"   # output root (on /work)
# Precisions to sweep and their index-matched tolerances.
#
# Half (16-bit) is currently DROPPED: ARCHER2's CCE 16.0.1 has no 16-bit
# Fortran REAL, so PREC=half does not build (see F-MPI/precision_mpi.F90). Once
# software-emulated binary16 is implemented there, re-enable it by appending
# "half" to PRECISIONS and its tolerance (e.g. "1e-3", ~half's reachable
# residual floor) to TOLS. Emulated half is portable single-precision code, so
# it will build under COMPILER=gnu too -- no compiler-specific handling needed.
PRECISIONS="double single"                   # half (16-bit) is unsupported on ARCHER2 (see note above)
RES="-1 0 0.25 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.25 3.5 3.7"                                 # e.g. "100 400 1000"; 'irrot'/-1 = irrotational (no -r)
SCALES="1 2 4 8 16 32"

# Convergence: use the F-MPI solver's new sliding-window plateau checker.
# "window" declares convergence once the rolling average of the error stops
# changing between successive 100-iteration windows (use "point" for the
# original instantaneous error < tol test).
CONVMODE="window"

# Iteration cap only -- window-mode runs exit as soon as they converge. Set
# high so even the finest grids (scale 32) can reach a plateau before the cap.
NUMITER=5000000

# Convergence tolerance, index-matched to PRECISIONS. In window mode this is the
# largest allowed change in the rolling error average between successive
# windows; 1e-7 matches the validation runs, applied to both double and single.
TOLS="1e-7 1e-7"

MAX_TASKS=512                                # cap on MPI ranks = cores per node requested
MBASE=32                                     # base grid (must match the solver's mbase/nbase)

# --- Build every precision with the ftn wrapper ------------------------------
build_prec() {
    local prec="$1"
    make -C "$SRC_DIR" clean >/dev/null
    if [[ "$prec" == "double" ]]; then
        make -C "$SRC_DIR" FC=ftn
    else
        make -C "$SRC_DIR" FC=ftn PREC="$prec"
    fi
    cp "$SRC_DIR/build/cfd.exe" "$SRC_DIR/build/cfd_${prec}.exe"
}
for prec in $PRECISIONS; do build_prec "$prec"; done

# --- Provenance + metadata target -------------------------------------------
mkdir -p "$OUTROOT"
export CFD_INPUTS="$OUTROOT/inputs.dat"      # the solver appends one row per run here
{
    echo "# ARCHER2 run conditions"
    echo "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "job_id      : ${SLURM_JOB_ID:-n/a}"
    echo "nodes       : ${SLURM_JOB_NUM_NODES:-1}"
    echo "submit_dir  : ${SLURM_SUBMIT_DIR}"
    echo "precisions  : $PRECISIONS"
    echo "reynolds    : $RES"
    echo "scales      : $SCALES"
    echo "numiter_cap : $NUMITER"
    echo "convmode    : $CONVMODE"
    echo "tolerances  : $TOLS"
    echo "compiler    : $COMPILER (ftn wrapper)"
} > "$OUTROOT/run_conditions.txt"

# --- Sweep ------------------------------------------------------------------
read -r -a RES_ARR   <<< "${RES//,/ }"
read -r -a SCALE_ARR <<< "${SCALES//,/ }"
read -r -a PREC_ARR  <<< "$PRECISIONS"
read -r -a TOL_ARR  <<< "$TOLS"
N_RES=${#RES_ARR[@]}
N_SCALES=${#SCALE_ARR[@]}

for pi in "${!PREC_ARR[@]}"; do
    prec="${PREC_ARR[$pi]}"
    tol="${TOL_ARR[$pi]}"
    exe="$SRC_DIR/build/cfd_${prec}.exe"
    for ri in "${!RES_ARR[@]}"; do
        re="${RES_ARR[$ri]}"
        for si in "${!SCALE_ARR[@]}"; do
            scale="${SCALE_ARR[$si]}"

            # Deterministic, resumable run number from the sweep position.
            nrun=$(( 1 + ((pi * N_RES + ri) * N_SCALES + si) ))
            outdir="$OUTROOT/re_${re}/${prec}"
            mkdir -p "$outdir"

            if [[ -f "$outdir/psi_${nrun}.dat" ]]; then
                echo "skip  nrun=$nrun ($prec re=$re scale=$scale) — already present"
                continue
            fi

            # The grid is n = MBASE*scale and the solver requires n to be
            # divisible by the rank count. Use as many ranks as possible up to
            # one node while staying a divisor (true for power-of-two scales).
            n=$(( MBASE * scale ))
            if (( n < MAX_TASKS )); then ntasks=$n; else ntasks=$MAX_TASKS; fi
            if (( n % ntasks != 0 )); then
                echo "WARNING: grid n=$n not divisible by ntasks=$ntasks for scale=$scale; skipping" >&2
                continue
            fi

            re_args=()
            if [[ "$re" != "irrot" && "$re" != "-1" ]]; then re_args=(-r "$re"); fi

            echo "=== nrun=$nrun  prec=$prec  re=$re  scale=$scale  ntasks=$ntasks ==="
            srun --ntasks="$ntasks" --distribution=block:block --hint=nomultithread \
                "$exe" "$scale" "$NUMITER" \
                -nrun "$nrun" -outdir "$outdir" -tol "$tol" -convmode "$CONVMODE" "${re_args[@]}"
        done
    done
done

echo "=== sweep complete. Output in $OUTROOT ==="
echo "Post-process locally (off ARCHER2):"
echo "  python scripts/dataset.py qc   $OUTROOT/inputs.dat"
echo "  python scripts/dataset.py diff $OUTROOT/inputs.dat"
