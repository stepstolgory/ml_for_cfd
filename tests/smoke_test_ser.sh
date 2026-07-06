#!/usr/bin/env bash
# Smoke test for the synced serial version: build double + single, verify the
# half build raises the clear compiler guard, then run both precisions and
# check the psi field and inputs.dat metadata row.
set -u
cd "$(dirname "$0")/.."

echo "=== build serial double ==="
make -C F-SER clean >/dev/null 2>&1
make -C F-SER 2>&1 | tail -1
cp F-SER/build/cfd.exe F-SER/build/cfd_double.exe

echo "=== build serial single ==="
make -C F-SER clean >/dev/null
make -C F-SER PREC=single 2>&1 | tail -1
cp F-SER/build/cfd.exe F-SER/build/cfd_single.exe

echo "=== serial half guard (expect a clear #error under gfortran) ==="
make -C F-SER clean >/dev/null
make -C F-SER PREC=half 2>&1 | grep -m1 -i "error" || echo "NO_ERROR_RAISED"

echo "=== run serial double + single ==="
cd tests
rm -rf ser_smoke
mkdir -p ser_smoke
cd ser_smoke
export CFD_INPUTS="$PWD/inputs.dat"
../../F-SER/build/cfd_double.exe 1 50000 -r 1.5 -tol 1e-8 -nrun 1 -outdir . > double.log 2>&1
../../F-SER/build/cfd_single.exe 1 50000 -r 1.5 -tol 1e-6 -nrun 2 -outdir . > single.log 2>&1
echo "--- inputs.dat:"
cat inputs.dat 2>&1
echo "--- files:"
ls
