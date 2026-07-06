#!/usr/bin/env bash
# End-to-end test of the precision-aware Python tooling: builds a mini
# double/single/"half" dataset (the half rows are single-precision runs with
# the precision column rewritten to 16 -- locally gfortran cannot build real
# half, but the tooling paths are identical), then runs dataset.py
# index/diff/qc for both reduced precisions and plot_precision.py.
set -u
cd "$(dirname "$0")"
rm -rf py_smoke
mkdir -p py_smoke/re_1.5/double py_smoke/re_1.5/single py_smoke/re_1.5/half
cd py_smoke
export CFD_INPUTS="$PWD/inputs.dat"
D=../../F-MPI/build/cfd_double.exe
S=../../F-MPI/build/cfd_single.exe

mpirun -np 1 "$D" 1  50000 -r 1.5 -tol 1e-8 -nrun 1 -outdir re_1.5/double > /dev/null 2>&1
mpirun -np 1 "$D" 2 200000 -r 1.5 -tol 1e-8 -nrun 2 -outdir re_1.5/double > /dev/null 2>&1
mpirun -np 1 "$S" 1  50000 -r 1.5 -tol 1e-6 -nrun 3 -outdir re_1.5/single > /dev/null 2>&1
mpirun -np 1 "$S" 2 200000 -r 1.5 -tol 1e-6 -nrun 4 -outdir re_1.5/single > /dev/null 2>&1
mpirun -np 1 "$S" 1  50000 -r 1.5 -tol 1e-3 -nrun 5 -outdir re_1.5/half   > /dev/null 2>&1
mpirun -np 1 "$S" 2 200000 -r 1.5 -tol 1e-3 -nrun 6 -outdir re_1.5/half   > /dev/null 2>&1

# Rewrite the two 'half' runs' precision column: 32 -> 16.
sed -i -E 's/^5,32,/5,16,/; s/^6,32,/6,16,/' inputs.dat
echo "=== inputs.dat:"; cat inputs.dat

cd ~/summer_internship
PY=ML/.venv/bin/python

echo; echo "=== dataset.py qc ==="
$PY scripts/dataset.py qc tests/py_smoke/inputs.dat

echo; echo "=== dataset.py index (single, default) ==="
$PY scripts/dataset.py index tests/py_smoke/inputs.dat
echo "--- dataset_index.csv:"; head -4 tests/py_smoke/dataset_index.csv

echo; echo "=== dataset.py index --precision half ==="
$PY scripts/dataset.py index tests/py_smoke/inputs.dat --precision half
echo "--- dataset_index_half.csv:"; head -4 tests/py_smoke/dataset_index_half.csv

echo; echo "=== dataset.py diff --precision half ==="
$PY scripts/dataset.py diff tests/py_smoke/inputs.dat --precision half

echo; echo "=== plot_precision.py ==="
$PY scripts/plot_precision.py tests/py_smoke/inputs.dat --outdir tests/py_smoke -o precision_test | tail -20

echo; echo "=== output tree ==="
ls tests/py_smoke tests/py_smoke/diffs_half
