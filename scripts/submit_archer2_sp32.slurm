#!/bin/bash
#SBATCH --job-name=cfd_sp32
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --account=e609
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --output=cfd_sp32_%j.out
#SBATCH --error=cfd_sp32_%j.err
#
# ============================================================================
# Repair sweep: the SINGLE-precision runs at scale 32 (1024^2) only.
#
# WHY
# Window mode stops once the rolling error average falls below roughly
#   tolerance / (windowsize * (1 - rho))
# and with Jacobi's 1 - rho ~ pi^2 / (2 N^2) that threshold grows as N^2. Once
# it rises above the float32 update floor (~eps = 1.19e-7) the test fires while
# the error is still decaying rather than when it has plateaued, so the run
# stops before it has stagnated. Margin (float32 floor / threshold) at
# tolerance = 1e-8, windowsize = 10000:
#
#     32^2  575x     256^2   9.0x     1024^2  0.56x   <- fires on the decay curve
#     64^2  144x     512^2   2.2x     2048^2  0.14x   <- fires on the decay curve
#    128^2   36x
#
# 1024^2 is the first grid where the margin drops below 1, which is exactly
# where the symptom appears in dataset_dpconv: at every grid up to 512^2 the SP
# iteration count varies by at most 1.9x and does not predict the error, while
# at 1024^2 it varies 4.9x and correlates -0.90 with it. Five of the seventeen
# runs (Re = 0.5, 1.0, 1.5, 2.5, 3.7) stopped at 250k-430k iterations against
# 660k-1220k for the rest, and sit ~100x further from the reference. The ratio
# matches the Jacobi decay curve (109x observed against 26x predicted from
# rho^delta), not the flat profile a genuine arithmetic floor would give.
#
# windowsize = 40000 restores 1024^2 to the same 2.24x margin 512^2 has today,
# putting the threshold at 5.3e-8 -- below the float32 floor -- so the run can
# only stop by genuinely stagnating.
#
# The model is validated against the existing data: it predicts final errors of
# 5.31e-8 at 512^2 and 2.13e-7 at 1024^2, against 3.86e-8 and 1.96e-7 recorded
# in dataset_dpconv/inputs.dat.
#
# WHAT THIS DOES NOT TOUCH
# The double-precision runs. They use point mode at 1e-11, which windowsize does
# not affect, and they are already converged (24000x-276000x closer to the fixed
# point than SP, measured via laplacian(psi) on the irrotational runs).
#
# OUTPUT
# Writes to its own OUTROOT so inputs.dat stays a clean single-sweep file --
# dataset.py pairs on metadata, and appending 17 replacement rows to the
# existing sweep would give two rows per key. Merge locally afterwards; run
# numbers are identical to the main sweep, so replacing psi_<nrun>.dat in
# dataset_dpconv is a straight file copy.
#
#   sbatch scripts/submit_archer2_sp32.slurm
#
# Override anything with --export, e.g.
#   sbatch --export=ALL,WINDOWSIZE=80000 scripts/submit_archer2_sp32.slurm
# ============================================================================

COMPILER="${COMPILER:-cray}"
case "$COMPILER" in
cray) ;; # PrgEnv-cray is the ARCHER2 default
gnu) module load PrgEnv-gnu ;;
*)
  echo "ERROR: COMPILER must be 'cray' or 'gnu' (got '$COMPILER')" >&2
  exit 1
  ;;
esac

set -euo pipefail

export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"

# --- Parameters --------------------------------------------------------------
SRC_DIR="${SLURM_SUBMIT_DIR}/F-MPI"
OUTROOT="${OUTROOT:-${SLURM_SUBMIT_DIR}/data/datasets/dataset_dpconv_sp32}"

# These four MUST match scripts/submit_archer2.slurm exactly: the run number is
# derived from position in the full sweep, so a mismatch silently renumbers
# everything and the merge lands on the wrong files. Asserted below.
PRECISIONS="double single"
RES="-1 0 0.25 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.25 3.5 3.7"
SCALES="1 2 4 8 16 32"
TOLS="1e-11 1e-8"
CONVMODES="point window"

# Only these are actually executed; the rest of the index space is walked purely
# to reproduce the run numbering.
ONLY_PREC="single"
ONLY_SCALE="32"

WINDOWSIZE="${WINDOWSIZE:-40000}" # 4x the sweep's 10000, i.e. proportional to N^2
NUMITER="${NUMITER:-8000000}"
V_INFILL=1.0
MAX_TASKS=512
MBASE=32

# Optional control: one run with the early exit disabled (-tol 0), to a fixed
# iteration count. This is the direct proof that the windowsize result is a
# genuine stagnation point rather than a later spurious plateau -- everything
# else here is inference from the iteration/error relationship. Its metadata
# goes to its own inputs.dat so it cannot contaminate the sweep.
CONTROL_RUN="${CONTROL_RUN:-1}"
CONTROL_RE="${CONTROL_RE:-1}" # an early stopper: 260k iters, ~100x the median error
CONTROL_ITERS="${CONTROL_ITERS:-3000000}"

# --- Build (single precision only) -------------------------------------------
make -C "$SRC_DIR" clean >/dev/null
make -C "$SRC_DIR" FC=ftn PREC=single
cp "$SRC_DIR/build/cfd.exe" "$SRC_DIR/build/cfd_single.exe"

# --- Provenance --------------------------------------------------------------
GIT_COMMIT="n/a"
GIT_DIRTY="unknown"
if git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD >/dev/null 2>&1; then
  GIT_COMMIT=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)
  if [[ -n "$(git -C "$SLURM_SUBMIT_DIR" status --porcelain 2>/dev/null)" ]]; then
    GIT_DIRTY="yes"
  else
    GIT_DIRTY="no"
  fi
fi

if [[ -f "$OUTROOT/inputs.dat" ]]; then
  echo "ERROR: $OUTROOT/inputs.dat already exists." >&2
  echo "       Every run would be skipped and the metadata appended to a previous" >&2
  echo "       sweep's file. Point OUTROOT at a new directory." >&2
  exit 1
fi

mkdir -p "$OUTROOT"
{
  echo "# ARCHER2 run conditions -- SP scale-32 repair sweep"
  echo "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "job_id      : ${SLURM_JOB_ID:-n/a}"
  echo "nodes       : ${SLURM_JOB_NUM_NODES:-1}"
  echo "submit_dir  : ${SLURM_SUBMIT_DIR}"
  echo "precisions  : $ONLY_PREC          # subset of: $PRECISIONS"
  echo "reynolds    : $RES"
  echo "scales      : $ONLY_SCALE              # subset of: $SCALES"
  echo "numiter_cap : $NUMITER"
  echo "convmodes   : window"
  echo "tolerances  : 1e-8"
  echo "windowsize  : $WINDOWSIZE               # passed with -windowsize, not a build constant"
  echo "v_infill    : $V_INFILL           # passed with -v, not the solver default"
  echo "compiler    : $COMPILER (ftn wrapper)"
  echo "git_commit  : $GIT_COMMIT"
  echo "git_dirty   : $GIT_DIRTY"
  echo "replaces    : dataset_dpconv single/scale-32 (windowsize 10000)"
} >"$OUTROOT/run_conditions.txt"

export CFD_INPUTS="$OUTROOT/inputs.dat"

# --- Sweep -------------------------------------------------------------------
read -r -a RES_ARR <<<"${RES//,/ }"
read -r -a SCALE_ARR <<<"${SCALES//,/ }"
read -r -a PREC_ARR <<<"$PRECISIONS"
read -r -a TOL_ARR <<<"$TOLS"
read -r -a MODE_ARR <<<"$CONVMODES"
N_RES=${#RES_ARR[@]}
N_SCALES=${#SCALE_ARR[@]}

nrun_for() { # pi ri si -> the main sweep's run number
  echo $((1 + (($1 * N_RES + $2) * N_SCALES + $3)))
}

# Guard the numbering. With PRECISIONS="double single", RES as above and
# SCALES="1 2 4 8 16 32", single/scale-32 runs are 108, 114, ... 204. If any of
# those lists drift, these assertions fail rather than silently writing files
# that overwrite the wrong runs on merge.
if [[ "$(nrun_for 1 0 5)" != "108" || "$(nrun_for 1 16 5)" != "204" ]]; then
  echo "ERROR: run numbering does not match the main sweep." >&2
  echo "       expected single/scale-32 to span 108..204, got" \
    "$(nrun_for 1 0 5)..$(nrun_for 1 16 5)." >&2
  echo "       PRECISIONS/RES/SCALES must match scripts/submit_archer2.slurm." >&2
  exit 1
fi
echo "run numbering check OK: single/scale-32 spans $(nrun_for 1 0 5)..$(nrun_for 1 16 5)"
echo

for pi in "${!PREC_ARR[@]}"; do
  prec="${PREC_ARR[$pi]}"
  [[ "$prec" == "$ONLY_PREC" ]] || continue
  tol="${TOL_ARR[$pi]}"
  convmode="${MODE_ARR[$pi]}"
  exe="$SRC_DIR/build/cfd_${prec}.exe"
  for ri in "${!RES_ARR[@]}"; do
    re="${RES_ARR[$ri]}"
    for si in "${!SCALE_ARR[@]}"; do
      scale="${SCALE_ARR[$si]}"
      [[ "$scale" == "$ONLY_SCALE" ]] || continue

      nrun=$(nrun_for "$pi" "$ri" "$si")
      outdir="$OUTROOT/re_${re}/${prec}"
      mkdir -p "$outdir"

      if [[ -f "$outdir/psi_${nrun}.dat" ]]; then
        echo "skip  nrun=$nrun (re=$re) — already present"
        continue
      fi

      n=$((MBASE * scale))
      if ((n < MAX_TASKS)); then ntasks=$n; else ntasks=$MAX_TASKS; fi
      if ((n % ntasks != 0)); then
        echo "WARNING: grid n=$n not divisible by ntasks=$ntasks; skipping" >&2
        continue
      fi

      re_args=()
      if [[ "$re" != "irrot" && "$re" != "-1" ]]; then re_args=(-r "$re"); fi

      echo "=== nrun=$nrun  prec=$prec  re=$re  scale=$scale  ntasks=$ntasks" \
        " convmode=$convmode  tol=$tol  windowsize=$WINDOWSIZE ==="
      srun --ntasks="$ntasks" --distribution=block:block --hint=nomultithread \
        "$exe" "$scale" "$NUMITER" \
        -nrun "$nrun" -outdir "$outdir" -tol "$tol" -convmode "$convmode" \
        -windowsize "$WINDOWSIZE" -v "$V_INFILL" "${re_args[@]}"
    done
  done
done

# --- Control run -------------------------------------------------------------
if [[ "$CONTROL_RUN" == "1" ]]; then
  cdir="$OUTROOT/control"
  mkdir -p "$cdir"
  export CFD_INPUTS="$cdir/inputs.dat" # kept out of the sweep metadata
  cre_args=()
  if [[ "$CONTROL_RE" != "-1" ]]; then cre_args=(-r "$CONTROL_RE"); fi
  echo
  echo "=== CONTROL: re=$CONTROL_RE scale=$ONLY_SCALE, no early exit," \
    "$CONTROL_ITERS iterations ==="
  echo "    Compare against the windowsize=$WINDOWSIZE run for the same Re: if the"
  echo "    fields agree, that run stopped at a genuine stagnation point."
  srun --ntasks="$MAX_TASKS" --distribution=block:block --hint=nomultithread \
    "$SRC_DIR/build/cfd_single.exe" "$ONLY_SCALE" "$CONTROL_ITERS" \
    -nrun 9001 -outdir "$cdir" -tol 0 \
    -v "$V_INFILL" "${cre_args[@]}"
fi

echo
echo "=== done. Output in $OUTROOT ==="
echo
echo "Merge locally (run numbers already match dataset_dpconv):"
echo "  cp $OUTROOT/re_*/single/psi_*.dat  <...>/dataset_dpconv/re_*/single/"
echo "  # then rebuild the index so inputs.dat metadata matches the new fields:"
echo "  python scripts/dataset.py qc    <...>/dataset_dpconv/inputs.dat"
echo "  python scripts/dataset.py index <...>/dataset_dpconv/inputs.dat"
echo
echo "NOTE: the copy replaces the psi files but NOT the rows in dataset_dpconv's"
echo "inputs.dat, which still record the old iteration counts and errors for these"
echo "17 runs. Patch those rows from $OUTROOT/inputs.dat as part of the merge, or"
echo "single_iters/single_error will describe runs that no longer exist."
