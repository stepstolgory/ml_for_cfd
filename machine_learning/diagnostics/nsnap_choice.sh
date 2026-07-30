#!/bin/bash
# What does -nsnap actually buy? The evidence behind the value in
# scripts/submit_archer2.slurm.
#
# Runs the SAME 32^2 Re=2 configuration at several -nsnap values against one
# converged DP reference, and reports how many snapshots land in the DEPLOYMENT
# regime -- i.e. where ||zet_dp - zet_sp|| / ||r_sp|| is close to the converged
# pair's value, so the correction is the Poisson solve of the residual that the
# whole method is built on.
#
# The answer (2026-07-30, one run) is counter-intuitive and worth re-deriving
# before changing -nsnap: raising it barely helps, because the thresholds are
# spread UNIFORMLY IN LOG SPACE between the first iteration's error and the
# tolerance, so the last rung sits at fraction N/(N+1) of the way down. Going
# 4 -> 16 moves that from 0.80 to 0.94 of the range and buys ONE extra
# near-converged sample, not four.
#
# Usage:  ./nsnap_choice.sh [nsnap ...]      (default: 4 9 16)
#
# Needs a local F-MPI build; it makes one if the executables are absent.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
D="${OUTDIR:-/tmp/nsnap_choice}"
NSNAPS=("${@:-4 9 16}")
read -r -a NSNAPS <<<"${NSNAPS[*]}"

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

for n in "${NSNAPS[@]}"; do
  mkdir -p "$D/sp$n"
  mpirun --oversubscribe -n 4 "$ROOT/F-MPI/build/cfd_single.exe" 1 200000 \
    -nrun 1 -outdir "$D/sp$n" -tol 1e-8 -convmode window -windowsize 10000 \
    -v 1.0 -r 2.0 -nsnap "$n" >/dev/null 2>&1
  echo
  echo "=================== -nsnap $n ==================="
  (cd "$HERE" && "$PY" snap_target_check.py \
      --sp-dir "$D/sp$n" --sp-run 1 --dp-dir "$D/dp" --dp-run 2)
done
