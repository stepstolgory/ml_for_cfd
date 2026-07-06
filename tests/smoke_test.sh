#!/usr/bin/env bash
# Smoke test for the precision builds: run double + single, check that the
# psi field and the inputs.dat metadata row are both written.
set -u
cd "$(dirname "$0")"
rm -rf half_smoke
mkdir -p half_smoke
cd half_smoke

export CFD_INPUTS="$PWD/inputs.dat"
echo "CFD_INPUTS=$CFD_INPUTS"

mpirun -np 2 ../../F-MPI/build/cfd_double.exe 1 50000 -r 1.5 -tol 1e-8 -nrun 1 -outdir . > double.log 2>&1
mpirun -np 2 ../../F-MPI/build/cfd_single.exe 1 50000 -r 1.5 -tol 1e-6 -nrun 2 -outdir . > single.log 2>&1

echo "--- inputs.dat:"
cat inputs.dat 2>&1
echo "--- files:"
ls
