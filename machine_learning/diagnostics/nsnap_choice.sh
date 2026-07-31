#!/bin/bash
# What do -nsnap and -snapratio actually buy? The evidence behind the values in
# scripts/submit_archer2.slurm.
#
# Runs the SAME 32^2 Re=2 configuration at several -snapratio values against one
# converged DP reference, and reports how many snapshots land in the DEPLOYMENT
# regime -- i.e. where ||zet_dp - zet_sp|| / ||r_sp|| is close to the converged
# pair's value, so the correction is the Poisson solve of the residual that the
# whole method is built on.
#
# HISTORY, because this script's own conclusion was overturned once. Under the
# original fixed ladder (v1, thresholds log-spaced from the first error down to
# `tol`) it swept -nsnap 4/9/16 and found 0 of 4, 1 of 9, 1 of 15 in the
# deployment regime -- raising the COUNT barely helped, because the last rung sat
# at fraction N/(N+1) of the way down and the ladder's bottom was in error
# territory that window-mode SP never reaches. The solver now keeps the last nsnap
# crossings of a geometric ratio in a ring buffer, so the count no longer controls
# placement at all: -snapratio does. This script sweeps that instead.
#
# Usage:  ./nsnap_choice.sh [ratio ...]        (default: 1.2 1.4 2.0 3.0)
#         NSNAP=8 ./nsnap_choice.sh
#
# Needs a local F-MPI build; it makes one if the executables are absent.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
D="${OUTDIR:-/tmp/nsnap_choice}"
NSNAP="${NSNAP:-8}"
RATIOS=("${@:-1.2 1.4 2.0 3.0}")
read -r -a RATIOS <<<"${RATIOS[*]}"

if [[ ! -x "$ROOT/F-MPI/build/cfd_single.exe" || ! -x "$ROOT/F-MPI/build/cfd_double.exe" ]]; then
  echo "building F-MPI..."
  make -C "$ROOT/F-MPI" clean >/dev/null 2>&1
  make -C "$ROOT/F-MPI" FC=mpif90 PREC=single >/dev/null 2>&1 || exit 1
  cp "$ROOT/F-MPI/build/cfd.exe" "$ROOT/F-MPI/build/cfd_single.exe"
  make -C "$ROOT/F-MPI" clean >/dev/null 2>&1
  make -C "$ROOT/F-MPI" FC=mpif90 >/dev/null 2>&1 || exit 1
  cp "$ROOT/F-MPI/build/cfd.exe" "$ROOT/F-MPI/build/cfd_double.exe"
fi

rm -rf "$D"; mkdir -p "$D/dp"
echo "DP reference (tol 1e-11, point mode)..."
mpirun --oversubscribe -n 4 "$ROOT/F-MPI/build/cfd_double.exe" 1 200000 \
  -nrun 2 -outdir "$D/dp" -tol 1e-11 -convmode point -v 1.0 -r 2.0 >/dev/null 2>&1

for r in "${RATIOS[@]}"; do
  sub="$D/r${r//./_}"
  mkdir -p "$sub"
  echo
  echo "=================== -nsnap $NSNAP -snapratio $r ==================="
  mpirun --oversubscribe -n 4 "$ROOT/F-MPI/build/cfd_single.exe" 1 200000 \
    -nrun 1 -outdir "$sub" -tol 1e-8 -convmode window -windowsize 10000 \
    -v 1.0 -r 2.0 -nsnap "$NSNAP" -snapratio "$r" 2>&1 | grep -i 'SNAPSHOTS:'
  (cd "$HERE" && "$PY" snap_target_check.py \
      --sp-dir "$sub" --sp-run 1 --dp-dir "$D/dp" --dp-run 2)
done
