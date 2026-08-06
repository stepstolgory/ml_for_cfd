#!/bin/bash
#SBATCH --job-name=cfd_dataset
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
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
# It sweeps  precision x Reynolds x scale, writing per run one converged
# psi_<nrun>.dat, its zet_<nrun>.dat (rotational runs only), and one row of
# inputs.dat metadata. The in-solver velocity/colourmap/.plt output is disabled,
# so nothing else is produced.
#
# Single precision additionally gets NSNAP=3 convergence snapshots, written as
# psi_<nrun>_sNN.dat / zet_<nrun>_sNN.dat plus one snapshots_<nrun>.txt, so each SP
# configuration yields FOUR fields: three on the way to convergence and the converged
# one. Double precision gets none, deliberately: every SP snapshot targets its
# configuration's single converged DP field. See NSNAP below.
#
# Pair, QC and index the result with dataset.py afterwards, then run
# diagnostics/sweep_acceptance.py before training on it (both echoed at the end).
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
# EVERY sweep parameter below is overridable from --export. Until 2026-08-06 they
# were plain assignments, so an --export value was set in the environment and then
# immediately overwritten by the script -- silently, because Slurm exports whatever
# it is given and bash never complains about an unread variable. Only OUTROOT,
# RESUME and COMPILER worked. Anything else had to be edited by hand, and a command
# like the one in docs/NEXT_STEPS_TUTORIAL.md Step 9,
#   sbatch --export=ALL,OUTROOT=...,SCALES="3 6 12 24",NSNAP=0 ...
# ran the DEFAULT scales with snapshots on, into the right directory.
#
# Overridable: OUTROOT RESUME COMPILER FC PRECISIONS RES SCALES CONVMODES TOLS
#              NUMITER V_INFILL NSNAP SNAPRATIO WINDOWSIZE_BASE MAX_TASKS
#              WRBASE WBBASE HBASE BBASE MBASE NBASE DRYRUN
#
# ***  --export IS ITSELF COMMA-DELIMITED. NEVER PUT A COMMA IN A VALUE.  ***
#
# sbatch splits --export on commas, so
#     --export=ALL,SCALES=3,6,12,24,NSNAP=0
# arrives as ALL / SCALES=3 / 6 / 12 / 24 / NSNAP=0 -- the sweep runs ONE scale and
# the bare numbers are read as names of variables to propagate. It is silent, and it
# is the same failure the ${VAR:-default} change was made to stop.
#
# For a LIST-valued variable, set it in the submitting shell and let ALL carry it:
#
#   SCALES="3 6 12 24" RES="0 1 2 3" \
#     sbatch --export=ALL,OUTROOT=/work/.../dataset_midscale,NSNAP=0 \
#            scripts/submit_archer2.slurm
#
# Scalars are safe inline, since they contain no commas:
#
#   sbatch --export=ALL,OUTROOT=/work/.../dataset_geomfar,BBASE=2,HBASE=25,NSNAP=0 \
#          scripts/submit_archer2.slurm
#
# A quoted value also survives (--export=ALL,SCALES="3 6 12 24") because the shell
# passes it as one word and only commas split it -- but the environment form above
# has one less thing to get wrong.
#
# CHECK IT FIRST. DRYRUN=1 prints every resolved command line and launches nothing:
#   DRYRUN=1 SCALES="3 6" NSNAP=0 SLURM_SUBMIT_DIR=$PWD bash scripts/submit_archer2.slurm
# The [sweep] banner at the top of the log does the same job for a real run: it prints
# `scales`, so a truncated list is visible in the first seconds. A MISSING field there
# is the stale-sync signature.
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
#
# This block used to do NOTHING for cray, on the assumption that PrgEnv-cray is
# already loaded. That assumption is not always true in a batch job -- a job whose
# environment was not fully inherited has no `ftn` on PATH, and the failure surfaces
# hundreds of lines later as
#     make: ftn: Command not found
#     make: *** [Makefile:75: build/precision_mpi.o] Error 127
# which names the Makefile and says nothing about modules. So: load the module
# explicitly, and CHECK the wrapper before building.
COMPILER="${COMPILER:-cray}"

# `module` is a shell function from the module-system init script, and a
# non-interactive batch shell does not always have it. Source it if it is missing;
# do not fail if it cannot be found, because the check below is the real gate.
if ! command -v module >/dev/null 2>&1; then
  for _init in /opt/cray/pe/modules/*/init/bash /usr/share/lmod/lmod/init/bash \
    /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
    if [[ -r "$_init" ]]; then
      # shellcheck disable=SC1090
      . "$_init" && break
    fi
  done
fi

case "$COMPILER" in
cray)
  # `|| true`: on a login node PrgEnv-cray is already loaded and reloading is a
  # no-op, but a missing module system must not take the job down here -- the
  # command -v test below gives a far better message.
  command -v module >/dev/null 2>&1 && module load PrgEnv-cray 2>/dev/null || true
  ;;
gnu)
  command -v module >/dev/null 2>&1 && module load PrgEnv-gnu 2>/dev/null || true
  ;;
*)
  echo "ERROR: COMPILER must be 'cray' or 'gnu' (got '$COMPILER')" >&2
  exit 1
  ;;
esac

# The Fortran wrapper to build with. `ftn` is the Cray driver and is what ARCHER2
# wants; override it when the Cray PE is unavailable or when building anywhere else:
#   sbatch --export=ALL,FC=mpif90 scripts/submit_archer2.slurm
FC="${FC:-ftn}"

set -euo pipefail

# srun on recent Slurm no longer inherits --cpus-per-task automatically.
export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"

# --- User-editable sweep parameters -----------------------------------------
SRC_DIR="${SLURM_SUBMIT_DIR}/F-MPI" # CFD source (on /work)

# Build output, PER JOB. Every job used to build into the same F-MPI/build, which
# makes concurrent sweeps impossible in two separate ways:
#
#   1. build_prec() runs `make clean` between precisions, so job B's clean deletes
#      job A's object files mid-compile, and both then link whatever survives.
#   2. `cp .../cfd.exe .../cfd_single.exe` onto a binary another job is currently
#      executing fails with ETXTBSY -- "Text file busy" / "executable in use".
#
# The Makefile threads $(BUILDDIR) through every rule (-J/-I, the objects, the exe,
# the mkdir and clean), so a command-line override is all this needs. Nested under
# build/ deliberately: the rsync --exclude='build/' and .gitignore's *.o/*.mod/
# cfd*.exe rules then both still cover it.
#
# Set BUILD_DIR yourself to share one build across jobs (e.g. BUILD_DIR=build when
# you have pre-built on the login node and nothing else is running).
BUILD_DIR="${BUILD_DIR:-build/${SLURM_JOB_ID:-local}}"
# Output root (on /work), and it must be a NEW directory. dataset_snap3 is what this
# script as configured produces: 102 converged pairs plus three snapshots per SP run.
# Override with
#   sbatch --export=ALL,OUTROOT=/path/to/dataset_foo scripts/submit_archer2.slurm
#
# Do NOT point it at an existing sweep. Every one of them is either superseded or
# load-bearing as a comparison: dataset_converged's DP reference is unconverged at
# >=512^2, dataset_dpconv and dataset_snap4 carry the windowsize bug, dataset_snap4ws
# has the v1 snapshot ladder, and dataset_spdpconv / dataset_snap8 are the trusted
# baselines every number in docs/ml_run_log.xlsx is measured against. The default was
# dataset_dpconv until 2026-08-03, which is one of the buggy ones.
OUTROOT="${OUTROOT:-${SLURM_SUBMIT_DIR}/data/datasets/dataset_snap3}"
# Precisions to sweep and their index-matched tolerances.
#
# Half (16-bit) is currently DROPPED: ARCHER2's CCE 16.0.1 has no 16-bit
# Fortran REAL, so PREC=half does not build (see F-MPI/precision_mpi.F90). Once
# software-emulated binary16 is implemented there, re-enable it by appending
# "half" to PRECISIONS and its tolerance (e.g. "1e-3", ~half's reachable
# residual floor) to TOLS. Emulated half is portable single-precision code, so
# it will build under COMPILER=gnu too -- no compiler-specific handling needed.
PRECISIONS="${PRECISIONS:-double single}"                                              # half (16-bit) is unsupported on ARCHER2 (see note above)
RES="${RES:--1 0 0.25 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.25 3.5 3.7}" # e.g. "100,400,1000"; 'irrot'/-1 = irrotational (no -r)
SCALES="${SCALES:-1 2 4 8 16 32}"

# Convergence mode, index-matched to PRECISIONS. THIS IS NOT THE SAME FOR BOTH.
#
# The two precisions need different tests, and using one for both is what broke
# dataset_converged:
#
#   single  MUST use "window". SP cannot satisfy any point test below float32
#           eps (1.19e-7) -- it stagnates instead of converging, and detecting
#           that plateau is the whole point. Its stopping behaviour IS the
#           physical effect being studied.
#   double  MUST use "point". DP can reach a genuine tolerance, but window mode
#           tests whether the UPDATE has plateaued, not whether the solution is
#           accurate -- and the update norm understates the true error by
#           ~1/(1-rho) ~ 2N^2/pi^2, i.e. ~1e4 at 1024^2. Measured on
#           dataset_converged: the DP reference at 1024^2 sits 3.7x FURTHER from
#           the true solution than the SP->DP gap it is supposed to define, while
#           reporting converged=T. Worse, the target amplitude correlates -0.84
#           with DP iteration count and only -0.12 with SP iteration count, so
#           most of what the model was being asked to learn was an artefact of
#           where the reference stopped.
CONVMODES="${CONVMODES:-point window}"

# Iteration cap only -- runs exit as soon as they converge. DP now runs far
# longer than before: reaching 1e-12 at 1024^2 needs ~3.7e6 iterations against
# the ~1.1e6 it previously used, at roughly 4.9e5 iterations per decade
# (2.3/(1-rho)). 8e6 leaves headroom; raise it further before adding scale 64,
# where 1-rho falls 4x and the same target needs ~1e7.
NUMITER="${NUMITER:-8000000}"

# Convergence tolerance, index-matched to PRECISIONS. Both are grid-independent.
#
# single = 1e-8. This file previously said 1e-7, which does not reproduce the
# dataset it claims to have generated: every row of
# data/datasets/dataset_converged/inputs.dat records tol = 0.1000E-07 = 1e-8.
# The value is load-bearing. 1e-8 is BELOW float32 epsilon (1.19e-7), so an SP
# run can never satisfy a point test and window mode lets it stagnate at every
# resolution -- which is why the residual is a genuine solution error at all
# grid sizes rather than rounding noise on the coarse ones. That argument, and
# the --min-side 64 gate derived from it, both collapse at 1e-7. Leaving SP
# untouched also means the SP fields should come out bit-identical to
# dataset_converged, making the new sweep a controlled single-variable change.
# See docs/model_fixes_explained.md §4.
#
# double = 1e-11, and deliberately NOT scaled with the grid. The tempting move is
# to tighten it as 1/N^2, on the grounds that a point tolerance bounds the UPDATE
# norm while the true error is larger by ~1/(1-rho) ~ 2N^2/pi^2. That is the
# right reasoning about the numerator and the wrong conclusion, because the
# denominator moves too: the SP->DP gap being measured also grows as N^2*eps, so
# the CONTAMINATION RATIO ||dp-true||/||dp-sp|| is what matters and it is roughly
# tolerance-proportional at fixed tolerance. Working backwards from the measured
# ratios in dataset_converged (0.05, 0.49, 3.70 at 256/512/1024 against recorded
# errors of 3.9e-9, 3.9e-8, 2.0e-7) the tolerance needed for <=1% contamination
# is ~8e-10 at all three -- flat, not N^2.
#
# Scaling it would also have made the SMALL grids worse: at 64^2 window mode
# already reaches below 1e-11, so a 1/N^2 rule anchored to make 1024^2 clean
# hands 32^2 and 64^2 a LOOSER tolerance than they have today. Verified locally:
# a 64^2 run at point/2.5e-10 stops after 13709 iterations while window/1e-8
# runs to 30000 and finishes further converged.
#
# 1e-11 gives ~0.1% contamination at 1024^2 (versus 370% now), is at least as
# tight as the current behaviour at every grid, and costs ~4.3 decades from where
# DP stops today, i.e. ~2.1e6 extra iterations at 1024^2 (2.3/(1-rho) per decade).
TOLS="${TOLS:-1e-11 1e-8}"

# Inlet speed, passed explicitly with -v. DO NOT rely on the solver default.
#
# Every run in dataset_converged recorded v_infill = 1.0, but the solver has
# defaulted to 2.0d0 ever since -v was introduced (36f193a, 2026-07-20), i.e.
# including on the date that sweep ran -- so the ARCHER2 source or its
# invocation differed from this repo, and nothing here recorded it. Running this
# script as tracked would have silently produced a DIFFERENT FLOW: v_infill sets
# the boundary streamfunction, so it changes the solution, not just the runtime.
# Pinning it here makes the new sweep comparable to the old one.
V_INFILL="${V_INFILL:-1.0}"

# Convergence snapshots per REDUCED-precision run (-nsnap; 0 disables) and the
# factor the error must fall by between them (-snapratio).
#
# The solver keeps the LAST nsnap crossings in a ring buffer and writes them when
# the run ends, so these are the most converged states the run reached. See the
# long comment at the head of F-MPI/cfd_mpi.f90 for why the original fixed ladder
# produced unequal counts (`tolerance` means an error level in point mode and a
# plateau width in window mode; SP uses window mode, so the bottom of the ladder
# was in territory the run never visits -- 45 of 51 runs at >= 256^2 got 3 of 4).
#
# NSNAP=3, so each SP configuration yields FOUR fields: three snapshots plus the
# converged psi_<nrun>.dat, which is written regardless of -nsnap. Lowered from 8 on
# 2026-08-03. Re-measured before changing it, with diagnostics/nsnap_choice.sh at the
# same 32^2/Re=2 configuration the 8-rung numbers came from (NSNAP=3 ./nsnap_choice.sh
# 1.4 2.0 2.5 3.0), counting snapshots within 3x the converged term balance in
# lap(c) = (zet_dp - zet_sp) - r_sp:
#
#   ratio  crossings  in deployment regime  correction range, vs the converged |c|
#    1.4      43            2 of 3                47x -> 1.35x
#    2.0      21            1 of 3                40x -> 8.3x
#    2.5      16            0 of 3                42x -> 12.5x
#    3.0      13            0 of 3               127x -> 47x
#
# Dropping to 3 rungs does NOT shorten the span, which is the thing to check before
# removing rungs. At ratio 1.4 the retained three run from 47x down to 1.35x the
# converged correction -- the same interval the 8-rung ladder covered (~50x -> 1.35x,
# see docs/HANDOFF.md). |c| is not monotone in crossing index, so the five extra rungs
# at NSNAP=8 sampled that interval more densely rather than extending it. What 3 costs
# is augmentation volume: 306 snapshot rows against 816, and ~3.1 GB against
# dataset_snap8's 5.4 GB (4.2 GB of which is its snapshots).
#
# SNAPRATIO stays 1.4, and the table is why: at three rungs every larger ratio is
# strictly worse on both axes -- it loses the deployment-regime end (2 of 3 -> 1 of 3
# -> 0 of 3) without buying a wider correction range. Going tighter than ~1.3 makes the
# rungs near-duplicates of the converged pair, which is the "N dumps is not N
# independent samples" problem the split guard exists for.
#
# The count guarantee is easier at 3 than it was at 8: the ring writes nsnap only if the
# run falls by snapratio^nsnap = 1.4^3 = 2.7x overall, and the worst run in the sweep
# (1024^2, Re = 0.75) traverses 1.54 decades, i.e. ~10 crossings where 3 are needed.
# At 8 the same margin was only 25%.
#
# n = 1 run, one grid, one Re -- the same caveat nsnap_choice.sh has always carried. The
# per-grid spread is real: diagnostics/README.md records the last rung landing at
# iteration fraction 0.058 at 32^2 against 0.201 at 1024^2. It moves where the near end
# of the ladder sits, not the ordering of the four ratios above.
#
# One property worth knowing: spacing is identical across runs and grids, so the RATIOS
# between rungs are 1.4 everywhere (measured on dataset_snap8: 714 gaps, min 1.400,
# median 1.401). The ladder is anchored to the run's last crossing, not to its final
# error, so snapshot k is NOT at 1.4^(nsnap-k) times the final error -- see the
# retraction in docs/HANDOFF.md, "Convergence snapshots".
#
# These are still samples of a RELATED operator, not extra deployment cases --
# which is why the recorded error is a conditioning input
# (cfd_resnet.derive_params) and validation stays converged-only
# (create_cfd_dataset.apply_snapshot_policy).
#
# DP gets none.
#
# NOTE the interaction with RESUME: the skip test below is on psi_<nrun>.dat, the
# converged field, so CHANGING NSNAP in an OUTROOT that already has SP results does
# nothing to those runs -- neither raising it from 0 nor lowering it from 8 to 3.
# A different ladder needs a fresh sweep into a fresh OUTROOT, which is what the
# dataset_snap3 default above is for.
NSNAP="${NSNAP:-3}"
SNAPRATIO="${SNAPRATIO:-1.4}"

# Window width for -convmode window, at scale 1. Scaled as N^2 per run below.
#
# THIS SCRIPT DID NOT PASS -windowsize UNTIL 2026-07-30, and that reproduced a bug
# that had already been found, diagnosed and fixed once. Window mode stops when the
# rolling average falls below ~tolerance/(windowsize*(1-rho)), and with
# 1-rho ~ pi^2/(2N^2) that threshold grows as N^2. Once it exceeds the float32
# update floor (~eps = 1.19e-7) the test fires while the error is still DECAYING
# rather than when it has plateaued. Margin (floor / threshold) at tol 1e-8 with a
# flat windowsize of 10000:
#
#     32^2  575x     256^2   9.0x     1024^2  0.56x   <- fires on the decay curve
#     64^2  144x     512^2   2.2x     2048^2  0.14x   <- fires on the decay curve
#
# 1024^2 is the first grid below 1 and that is exactly where the symptom appeared:
# in dataset_dpconv, five SP runs (Re = 0.5, 1.0, 1.5, 2.5, 3.7) stopped at
# 250k-430k iterations against 660k-1220k for the other twelve, and sat ~8% away
# from the true fixed point. -windowsize was made a runtime argument (d075c0b) and
# wired into scripts/submit_archer2_sp32.slurm to repair them -- but NOT into this
# file, so dataset_snap4 reproduced the identical failure: the same five Reynolds
# numbers, the same 250k-430k range. Verified against dataset_spdpconv, where the
# twelve good runs agree to four significant figures and only those five differ.
#
# Holding the margin fixed needs windowsize proportional to N^2, anchored so that
# 512^2 keeps the 10000 it has always had:
#
#     scale   1    2    4    8     16      32       64
#     grid   32   64  128  256    512    1024     2048
#     window 10000 (floor)              40000   160000
#
# The floor matters: the exact N^2 rule would give 39 at 32^2, and a window of 39
# is far too short to average out step-norm noise. Below 512^2 the margin is >= 9x
# anyway, so there is nothing to buy there.
#
# Do NOT leave this unset again. The failure is silent: every run still reports
# converged=T, and the only way to see it is to compare iteration counts across Re
# at the largest grid.
WINDOWSIZE_BASE="${WINDOWSIZE_BASE:-10000}" # the value at 512^2, scaled as N^2 above that

MAX_TASKS="${MAX_TASKS:-512}" # cap on MPI ranks; must be <= nodes x ntasks-per-node above

# --- Geometry ---------------------------------------------------------------
# Box size and hole placement, all passed explicitly to the solver. The defaults
# reproduce every sweep generated to date, so leaving them alone is a no-op.
#
# These were NOT passed before 2026-08-06, which is why every sweep so far is the
# same geometry, and why -mbase in particular was a trap: MBASE was used to compute
# the rank-divisibility check but never reached the solver, so setting it changed
# which ntasks the script validated while the solver still ran a 32-base box.
#
#   -wrbase/-wbbase  hole WIDTHS, right wall and floor.  MUST BE >= 1.
#   -hbase/-bbase    hole POSITIONS: distance of the right hole from the floor,
#                    and of the bottom hole from the left wall.
#   -mbase/-nbase    box width and height at scale 1.
#
# A width of 0 does NOT remove a hole. It aliases to a one-cell hole carrying the
# full flux: measured at 32^2, '-wbbase 0 -bbase 10' is bit-identical to
# '-wbbase 1 -bbase 9'. The solver refuses widths < 1 since 2026-08-06 (see the
# guard in F-MPI/cfd_mpi.f90); before that it ran and silently recorded b_width=0.
# The reason is structural: boundarypsi splits the wall into psi=0 and psi=flux
# joined by one ramp per hole, so one hole leaves the inlet flux nowhere to go.
# Removing a hole needs a second outlet elsewhere, i.e. new boundary code.
#
# For a Level 3 transfer sweep, MOVE the holes. Measured at 128^2 against the
# default geometry (diagnostics/geometry_span.py): the widest span the model is
# trained across, irrotational -> Re 3.7, moves the field by relL2 0.369, while
# b=2/h=25 moves it 0.529 irrotational and 0.739 at Re=2. Weight such a sweep
# toward Re >= 0: at Re = -1 the correction shape is nearly unchanged by geometry
# (corr +0.99), because the irrotational correction is the box's global Poisson
# mode, so those rows test almost nothing.
WRBASE="${WRBASE:-5}"  # right-wall hole width   (>= 1)
WBBASE="${WBBASE:-5}"  # floor hole width        (>= 1)
HBASE="${HBASE:-15}"   # right hole distance from the floor
BBASE="${BBASE:-10}"   # bottom hole distance from the left wall
MBASE="${MBASE:-32}"   # box width at scale 1
NBASE="${NBASE:-32}"   # box height at scale 1

# WARNING for a box-size sweep: inputs.dat records the HOLE geometry
# (r_width,r_loc,b_width,b_loc -- F-MPI/cfdio_mpi.f90:152) but NOT mbase/nbase.
# So a moved-hole sweep is self-describing and flows into the dataset key and
# geometry_from_key automatically, while an MBASE sweep is not: its rows key
# identically to a default-box run at the same scale. Changing that is a dataset
# schema change, with the ripple into scripts/dataset.py and machine_learning/
# data.py that implies. Decide that before generating an MBASE sweep, not after.

# DRYRUN=1 resolves and prints every run's full command line without building or
# launching anything. Use it before spending an allocation, especially when
# overriding anything via --export: this whole class of bug is silent, and the
# banner below plus one dry run is the entire defence.
DRYRUN="${DRYRUN:-0}"

# Run ONLY these run numbers; everything else is skipped. Empty = run everything.
#
# This exists for REPAIR sweeps. scripts/merge_sp_repair.py can only splice a repair
# into a base sweep if the run numbers match, and they are derived from the sweep's
# POSITION -- nrun = 1 + ((prec_i*N_RES + re_i)*N_SCALES + scale_i). So a repair may
# not trim RES or SCALES to the runs it wants: that changes N_RES/N_SCALES and
# renumbers everything. Keep the full lists, and select with this instead:
#
#   ONLY_RUNS="92 116" sbatch --export=ALL,OUTROOT=<...>_repair,WINDOWSIZE_BASE=40000 \
#       scripts/submit_archer2.slurm
#
# Commas or spaces. Look the numbers up in the base sweep's inputs.dat rather than
# recomputing them -- the run_number column is authoritative and the arithmetic is
# exactly the thing that goes wrong.
ONLY_RUNS="${ONLY_RUNS:-}"
ONLY_RUNS="${ONLY_RUNS//,/ }"

# --- Resolved-parameter banner ----------------------------------------------
# Printed BEFORE the build so it lands in the log within seconds of the job
# starting, the way the GPU scripts' [cv]/[config] banners do. A MISSING field
# is the stale-sync signature; a wrong value is an override that did not take.
echo "[sweep] outroot     : $OUTROOT"
echo "[sweep] precisions  : $PRECISIONS"
echo "[sweep] reynolds    : $RES"
echo "[sweep] scales      : $SCALES"
echo "[sweep] convmodes   : $CONVMODES"
echo "[sweep] tolerances  : $TOLS"
echo "[sweep] numiter     : $NUMITER"
echo "[sweep] windowsize  : $WINDOWSIZE_BASE at 512^2, x(N/512)^2 above"
echo "[sweep] v_infill    : $V_INFILL"
echo "[sweep] nsnap       : $NSNAP   snapratio: $SNAPRATIO"
echo "[sweep] geometry    : wrbase=$WRBASE wbbase=$WBBASE hbase=$HBASE bbase=$BBASE mbase=$MBASE nbase=$NBASE"
echo "[sweep] max_tasks   : $MAX_TASKS   compiler: $COMPILER   fc: $FC ($(command -v "$FC" 2>/dev/null || echo 'NOT ON PATH'))   dryrun: $DRYRUN"
echo "[sweep] build_dir   : $SRC_DIR/$BUILD_DIR   # per job, so sweeps can run concurrently"
echo "[sweep] only_runs   : ${ONLY_RUNS:-<all>}   # a repair sweep keeps full RES/SCALES and selects here"

# --- Validate before spending the allocation --------------------------------
# Every check here is for something that used to fail SILENTLY: a width of 0 ran
# and produced a one-cell jet, an override that did not take ran the defaults, and
# a hole outside the box only warned.
_fatal() {
  echo "ERROR: $*" >&2
  exit 1
}
((WRBASE >= 1)) || _fatal "WRBASE must be >= 1 (got $WRBASE). A width of 0 does not remove a hole -- it becomes a one-cell hole carrying the full flux. Move the holes with HBASE/BBASE instead."
((WBBASE >= 1)) || _fatal "WBBASE must be >= 1 (got $WBBASE). Same reason as WRBASE above."
((BBASE >= 1)) || _fatal "BBASE must be >= 1 (got $BBASE)"
((HBASE >= 1)) || _fatal "HBASE must be >= 1 (got $HBASE)"
((BBASE + WBBASE < MBASE)) || _fatal "bottom hole runs past the box: BBASE+WBBASE = $((BBASE + WBBASE)) >= MBASE = $MBASE"
((HBASE + WRBASE < NBASE)) || _fatal "right hole runs past the box: HBASE+WRBASE = $((HBASE + WRBASE)) >= NBASE = $NBASE"
((NSNAP >= 0)) || _fatal "NSNAP must be >= 0 (got $NSNAP)"
# -snapratio <= 1 would never trigger, so the solver aborts on it; catch it here
# instead of after the double runs have already burned hours.
if ((NSNAP > 0)) && ! awk -v r="$SNAPRATIO" 'BEGIN{exit !(r>1)}'; then
  _fatal "SNAPRATIO must be > 1 (got $SNAPRATIO); at <= 1 a snapshot would never be taken"
fi
_avail_tasks=$((${SLURM_JOB_NUM_NODES:-1} * ${SLURM_NTASKS_PER_NODE:-128}))
((MAX_TASKS <= _avail_tasks)) ||
  _fatal "MAX_TASKS=$MAX_TASKS exceeds the $_avail_tasks tasks this allocation requested (#SBATCH --nodes x --ntasks-per-node)"

# The compiler, checked HERE rather than discovered by make. `ftn: Command not found`
# from inside a Makefile names a line number and an object file and points at neither
# the module system nor this script, so it reads like a build bug when it is an
# environment one.
if ((DRYRUN == 0)) && ! command -v "$FC" >/dev/null 2>&1; then
  echo "ERROR: Fortran wrapper '$FC' is not on PATH, so the build cannot start." >&2
  echo "" >&2
  echo "  COMPILER=$COMPILER, and 'ftn' comes from the Cray programming" >&2
  echo "  environment. Usual causes, most likely first:" >&2
  echo "" >&2
  echo "  1. The job did not inherit the login environment. sbatch --export takes a" >&2
  echo "     COMMA-separated list, so any --export that does NOT begin with ALL"  >&2
  echo "     replaces the environment wholesale. Check the submit line starts" >&2
  echo "     --export=ALL,..." >&2
  echo "  2. The module system is not initialised in this shell. Try adding" >&2
  echo "     'module load PrgEnv-cray' to the submit script, or submit from a" >&2
  echo "     login shell that has it loaded." >&2
  echo "  3. You are not on ARCHER2. Build with the local MPI wrapper instead:" >&2
  echo "     sbatch --export=ALL,FC=mpif90 scripts/submit_archer2.slurm" >&2
  echo "" >&2
  echo "  Currently on PATH:" >&2
  for _c in ftn mpif90 gfortran crayftn module; do
    printf '    %-10s %s\n' "$_c" "$(command -v "$_c" 2>/dev/null || echo '-- not found')" >&2
  done
  exit 1
fi

# --- Build every precision with the ftn wrapper ------------------------------
build_prec() {
  local prec="$1"
  make -C "$SRC_DIR" BUILDDIR="$BUILD_DIR" clean >/dev/null
  if [[ "$prec" == "double" ]]; then
    make -C "$SRC_DIR" BUILDDIR="$BUILD_DIR" FC="$FC"
  else
    make -C "$SRC_DIR" BUILDDIR="$BUILD_DIR" FC="$FC" PREC="$prec"
  fi
  cp "$SRC_DIR/$BUILD_DIR/cfd.exe" "$SRC_DIR/$BUILD_DIR/cfd_${prec}.exe"
}
if ((DRYRUN == 0)); then
  for prec in $PRECISIONS; do build_prec "$prec"; done
else
  echo "[sweep] DRYRUN=1: skipping build"
fi

# --- Provenance + metadata target -------------------------------------------
# Record which source built this. The 1e-7/1e-8 tolerance and the 100/10000
# window width both drifted between the repo and the ARCHER2 build, and neither
# was detectable from the dataset afterwards. Computed here, outside the
# redirect below, so a git failure cannot take the script down under `set -e`.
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

# The per-run skip below keys on psi_<nrun>.dat existing, so pointing OUTROOT at a
# populated directory silently skips the entire sweep while appending metadata to the
# previous one. Refuse rather than appear to succeed.
#
# But that same per-run skip is what makes the sweep RESUMABLE, which is how a sweep
# longer than the walltime gets finished: submit, hit --time, submit again, and only the
# unfinished runs execute. Metadata stays correct because a skipped run never executes
# and so never appends a row. So the refusal is gated on RESUME:
#
#   sbatch --export=ALL,RESUME=1 scripts/submit_archer2.slurm
#
# Resume is opt-in rather than automatic because "continue a half-finished sweep" and
# "accidentally point at last week's data" look identical from here, and only one of
# them is what you meant.
RESUME="${RESUME:-0}"
if [[ -f "$OUTROOT/inputs.dat" ]]; then
  if [[ "$RESUME" != "1" ]]; then
    echo "ERROR: $OUTROOT/inputs.dat already exists." >&2
    echo "       Every completed run would be skipped and new metadata appended to a" >&2
    echo "       previous sweep's file. Point OUTROOT at a new directory, or pass" >&2
    echo "       RESUME=1 if you are deliberately continuing this sweep." >&2
    exit 1
  fi
  echo "WARNING: resuming into existing $OUTROOT -- runs with a psi_<nrun>.dat already" >&2
  echo "         present will be skipped. Confirm the sweep parameters below match the" >&2
  echo "         ones in $OUTROOT/run_conditions.txt before trusting the result." >&2
fi

COND_FILE="$OUTROOT/run_conditions.txt"
if ((DRYRUN == 1)); then
  COND_FILE=/dev/null # a dry run must not touch OUTROOT at all
else
  mkdir -p "$OUTROOT"
fi
export CFD_INPUTS="$OUTROOT/inputs.dat" # the solver appends one row per run here
# APPEND, never truncate. A resumed job must not overwrite the record of the job that
# produced most of the data -- provenance drift is the recurring failure of this project
# (see the "Six silent drifts" section of docs/HISTORY.md). One block per submission, so
# a resumed sweep ends up with the full history and any parameter change between
# submissions is visible rather than silently replaced.
{
  if [[ "$RESUME" == "1" ]]; then
    echo ""
    echo "# --- resumed submission ---"
  else
    echo "# ARCHER2 run conditions"
  fi
  echo "date        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "job_id      : ${SLURM_JOB_ID:-n/a}"
  echo "nodes       : ${SLURM_JOB_NUM_NODES:-1}"
  echo "submit_dir  : ${SLURM_SUBMIT_DIR}"
  echo "precisions  : $PRECISIONS"
  echo "reynolds    : $RES"
  echo "scales      : $SCALES"
  echo "numiter_cap : $NUMITER"
  echo "convmodes   : $CONVMODES          # index-matched to precisions"
  echo "tolerances  : $TOLS               # at scale 1, before scaling"
  echo "windowsize  : $WINDOWSIZE_BASE at N<=512, x(N/512)^2 above  # passed with -windowsize"
  echo "v_infill    : $V_INFILL           # passed with -v, not the solver default"
  echo "nsnap       : $NSNAP              # reduced precision only; 0 = no snapshots"
  echo "snapratio   : $SNAPRATIO            # error falls by this between snapshots"
  echo "wrbase      : $WRBASE             # right-wall hole width, passed with -wrbase"
  echo "wbbase      : $WBBASE             # floor hole width, passed with -wbbase"
  echo "hbase       : $HBASE              # right hole position, passed with -hbase"
  echo "bbase       : $BBASE              # bottom hole position, passed with -bbase"
  echo "mbase       : $MBASE              # box width at scale 1, passed with -mbase"
  echo "nbase       : $NBASE              # box height at scale 1, passed with -nbase"
  echo "max_tasks   : $MAX_TASKS          # cap on ranks per run"
  echo "compiler    : $COMPILER (ftn wrapper), FC=$FC"
  echo "build_dir   : $SRC_DIR/$BUILD_DIR  # the binaries this sweep actually ran"
  echo "git_commit  : $GIT_COMMIT"
  echo "git_dirty   : $GIT_DIRTY"
} >>"$COND_FILE"

# --- Sweep ------------------------------------------------------------------
# Commas are accepted here so a value can be written either way -- but DO NOT pass a
# comma-separated list through `sbatch --export`. See the header: --export is itself
# comma-delimited, so SCALES=3,6,12,24 arrives as SCALES=3 and three stray tokens.
# Set list-valued variables in the submitting shell and let --export=ALL carry them.
read -r -a RES_ARR <<<"${RES//,/ }"
read -r -a SCALE_ARR <<<"${SCALES//,/ }"
read -r -a PREC_ARR <<<"${PRECISIONS//,/ }"
read -r -a TOL_ARR <<<"${TOLS//,/ }"
read -r -a MODE_ARR <<<"${CONVMODES//,/ }"
N_RES=${#RES_ARR[@]}
N_SCALES=${#SCALE_ARR[@]}

for arr in TOL_ARR MODE_ARR; do
  declare -n _a="$arr"
  if ((${#_a[@]} != ${#PREC_ARR[@]})); then
    echo "ERROR: $arr has ${#_a[@]} entries but PRECISIONS has ${#PREC_ARR[@]}" >&2
    exit 1
  fi
  unset -n _a
done

for pi in "${!PREC_ARR[@]}"; do
  prec="${PREC_ARR[$pi]}"
  tol="${TOL_ARR[$pi]}"
  convmode="${MODE_ARR[$pi]}"
  exe="$SRC_DIR/$BUILD_DIR/cfd_${prec}.exe"
  for ri in "${!RES_ARR[@]}"; do
    re="${RES_ARR[$ri]}"
    for si in "${!SCALE_ARR[@]}"; do
      scale="${SCALE_ARR[$si]}"

      # Deterministic, resumable run number from the sweep position.
      nrun=$((1 + ((pi * N_RES + ri) * N_SCALES + si)))
      outdir="$OUTROOT/re_${re}/${prec}"
      if ((DRYRUN == 0)); then mkdir -p "$outdir"; fi

      if [[ -n "$ONLY_RUNS" && " $ONLY_RUNS " != *" $nrun "* ]]; then
        continue
      fi

      if [[ -f "$outdir/psi_${nrun}.dat" ]]; then
        echo "skip  nrun=$nrun ($prec re=$re scale=$scale) — already present"
        continue
      fi

      # The grid is n = NBASE*scale (the solver decomposes along the SECOND
      # axis, so it is nbase that must divide onto the ranks) and the rank
      # count must divide it exactly. Take the LARGEST DIVISOR of n that is
      # <= MAX_TASKS.
      #
      # The old rule was min(n, MAX_TASKS), which is a divisor only when n is a
      # power of two -- true for every sweep to date and false the moment MBASE
      # or NBASE moves off 32. At NBASE=24 it skipped scale 32 outright
      # (n=768, ntasks=512, 768%512=256) with a warning buried in stderr, so a
      # box-size sweep would have come back quietly missing its largest grid.
      n=$((NBASE * scale))
      # Assignment form, not ((ntasks--)): under `set -e` a bare arithmetic command
      # evaluating to 0 is a failed command and would kill the job.
      ntasks=$((n < MAX_TASKS ? n : MAX_TASKS))
      while ((n % ntasks != 0)); do ntasks=$((ntasks - 1)); done

      re_args=()
      if [[ "$re" != "irrot" && "$re" != "-1" ]]; then re_args=(-r "$re"); fi

      # Snapshots on the reduced-precision side only: every SP snapshot targets
      # the one converged DP field of its configuration, so a partially
      # converged DP field would be a target nothing wants to predict.
      snap_args=()
      if [[ "$prec" != "double" && "$NSNAP" -gt 0 ]]; then
        snap_args=(-nsnap "$NSNAP" -snapratio "$SNAPRATIO")
      fi

      # Window width, proportional to N^2 above 512^2 and floored below it. See
      # WINDOWSIZE_BASE at the top for why: the stopping threshold grows as N^2 and
      # a flat window makes the test fire on the decay curve at 1024^2. Passed for
      # both precisions -- the solver ignores it under -convmode point -- so the
      # value is unambiguous in the log for every run.
      #
      # Anchored on the GRID (N=512), not on scale 16. Those are the same thing only
      # at NBASE=32; keying on scale would give a 384^2 run at NBASE=24 the same
      # window as a 512^2 one, i.e. the wrong side of the margin table above.
      if ((n <= 512)); then
        windowsize=$WINDOWSIZE_BASE
      else
        windowsize=$((WINDOWSIZE_BASE * n * n / (512 * 512)))
      fi

      echo "=== nrun=$nrun  prec=$prec  re=$re  scale=$scale  grid=${n}^2  ntasks=$ntasks" \
        " convmode=$convmode  tol=$tol  windowsize=$windowsize" \
        " nsnap=${snap_args[1]:-0} ==="
      cmd=("$exe" "$scale" "$NUMITER"
        -nrun "$nrun" -outdir "$outdir" -tol "$tol" -convmode "$convmode"
        -windowsize "$windowsize"
        -wrbase "$WRBASE" -wbbase "$WBBASE" -hbase "$HBASE" -bbase "$BBASE"
        -mbase "$MBASE" -nbase "$NBASE"
        -v "$V_INFILL" "${re_args[@]}" "${snap_args[@]}")
      if ((DRYRUN == 1)); then
        echo "DRYRUN  srun --ntasks=$ntasks ${cmd[*]}"
        continue
      fi
      srun --ntasks="$ntasks" --distribution=block:block --hint=nomultithread "${cmd[@]}"
    done
  done
done

echo "=== sweep complete. Output in $OUTROOT ==="
echo "Post-process (either machine; qc/index need the venv, dataset.py pulls in pandas):"
echo "  python scripts/dataset.py qc    $OUTROOT/inputs.dat"
echo "  python scripts/dataset.py index $OUTROOT/inputs.dat"
echo "Then the acceptance checks, BEFORE anything trains on this sweep. They read"
echo "nsnap/snapratio from run_conditions.txt, so no argument tracks NSNAP above:"
echo "  cd machine_learning/diagnostics && CFD_DATASET=$(basename "$OUTROOT") \\"
echo "    ../../.venv/bin/python sweep_acceptance.py --reference dataset_spdpconv --fields"
echo "Want: 0 failed, ${NSNAP} of ${NSNAP} snapshots on every run, and the 1024^2 SP"
echo "fields bit-identical to dataset_spdpconv (the converged half is unchanged here)."
echo "  python scripts/dataset.py diff  $OUTROOT/inputs.dat   # optional, plotting only"
