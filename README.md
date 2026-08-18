# ml_in_cfd — reduced-precision CFD correction dataset

A computational-fluid-dynamics (CFD) study that builds a **matched
reduced-/double-precision dataset** for machine learning. The core idea: run the
*same* discrete flow problem twice — once in reduced floating-point precision
(single, 32-bit, or half, 16-bit) and once in double precision (64-bit) — and
treat the reduced result as the input and the double result as the target. A
model can then learn to map a cheap, low-precision solution to its
high-precision counterpart (i.e. predict the precision-induced error field).

This repository contains everything needed to **generate**, **curate**,
**quality-check** and **visualise** that dataset: a Fortran CFD solver (serial
and MPI), data-collection drivers for a laptop/WSL and for the ARCHER2
supercomputer, and a small Python toolkit for pairing runs, computing
difference fields and plotting.

---

## Repository layout

```
summer_internship/
├── README.md
├── .gitignore
│
├── F-SER/                  # Serial Fortran CFD solver
│   ├── *.f90, precision_ser.f90
│   └── Makefile
├── F-MPI/                  # MPI (parallel) Fortran CFD solver
│   ├── *.f90, precision_mpi.F90
│   ├── Makefile
│   └── scale_factor_grid_search.sh
│
├── scripts/                # Python + shell tooling (run from the repo root)
│   ├── plotter.py          #   core I/O + field/velocity helpers (shared library)
│   ├── calc_diffs.py       #   reduced−double difference fields
│   ├── calc_vel.py         #   derive velocity from a streamfunction field
│   ├── dataset.py          #   pair / index / diff / QC the dataset  (main tool)
│   ├── merge_sp_repair.py  #   splice a repaired-precision sweep into a base sweep
│   ├── plot_fields.py      #   plot a single velocity or diff field
│   ├── plot_precision.py   #   runtime / iteration comparison across precisions
│   ├── plot_error_scaling.py  # error-vs-scale / error-vs-Re statistics
│   ├── plot.sh             #   batch-plot all diff fields
│   ├── figstyle.py         #   shared figure style (atlasify) + PDF/PNG/CSV output
│   ├── plot_snapshot_ladder.py      # report fig: rung curve, paired vs 3 rungs
│   ├── plot_convergence_residual.py # report fig: SP vs DP residual per iteration
│   ├── plot_cost_model.py           # report fig: SP+inference against DP
│   ├── collect_data.sh     #   local (mpirun/WSL) data-collection sweep
│   └── submit_archer2.slurm   # ARCHER2 (srun/Slurm) data-collection sweep
│
├── machine_learning/       # The correction model — see "Machine learning" below
│   ├── cfd_resnet.py       #   the SP→DP correction ResNet (training entry point)
│   ├── config.py           #   dataset/cache paths, resolved relative to this file
│   ├── data.py             #   pair loading + .npy field cache
│   ├── create_cfd_dataset.py  # Datasets, samplers, splits, CV folds
│   ├── ml_plotter.py       #   loss curves + the correction breakdown figure
│   ├── analyse_checkpoint.py  # shape-vs-amplitude oracle decomposition
│   ├── diagnose_residuals.py  # is the residual learnable? sets --min-side
│   ├── collect_runs.py     #   build docs/ml_run_log.xlsx from the logs
│   ├── summarise_cv.py     #   pool cross-validation folds
│   ├── transfer_chunked.py #   score a sweep one (grid, Re) group at a time (2048^2)
│   ├── poisson.py          #   torch-only DST-I Dirichlet Poisson solve
│   ├── archer2/            #   Slurm job scripts (GPU is the current path)
│   ├── diagnostics/        #   every one-off analysis, indexed in its README
│   ├── logs/               #   *.out training logs — TRACKED, the experiment record
│   └── runs/               #   per-job checkpoints and figures (git-ignored)
│
├── tests/                  # Smoke tests (see "Tests" below)
│   ├── smoke_test.sh        smoke_test_ser.sh        smoke_test_py.sh
│
├── data/                   # Generated data — git-ignored, kept locally only
│   ├── datasets/           #   one directory per sweep (dataset_spdpconv, …)
│   ├── archives/           #   *.tar backups of the datasets
│   └── scratch/            #   throwaway solver outputs
├── results/                # Figures produced by the plotting scripts
│   └── figs/
└── docs/
    ├── HANDOFF.md          #   CURRENT state, findings, and what to do next
    ├── HISTORY.md          #   superseded/retracted conclusions and their reasoning
    ├── model_fixes_explained.md  # why each model change was made
    ├── ml_run_log.csv      #   the same run log as CSV (tracked; regen with --csv)
    └── ml_run_log.xlsx     #   every training run and its metrics
```

> **Note on data.** All generated data (`data/`), archives (`*.tar`), figures
> (`*.png`) and field files (`*.dat`) are git-ignored — they are large and
> reproducible. Only source code, drivers and documentation are tracked.

---

## The CFD solver (`F-SER`, `F-MPI`)

A streamfunction–vorticity solver for 2-D incompressible flow through a
rectangular box with a hole in the right wall and a hole in the floor
(an inlet/outlet channel with fixed obstacle geometry). The Poisson/advection
system is relaxed to steady state with **Jacobi iteration**. `F-SER` is the
serial reference; `F-MPI` is the domain-decomposed MPI version (identical
numerics, split across ranks).

### Precision

Precision is chosen **at build time** and is the whole point of the study:

| Build command                     | Working precision `wp` |
|-----------------------------------|------------------------|
| `make`                            | double (64-bit, default) |
| `make PREC=single`                | single (32-bit)        |
| `make PREC=half`                  | half (16-bit)†         |

† Half needs a compiler with a 16-bit `REAL` kind (Cray `ftn`/CCE). `gfortran`
has no such kind and the build stops with a clear `#error` guard; software
emulation of binary16 is noted as future work in `precision_mpi.F90`.

Convergence norms accumulate in a possibly-wider "norm precision" (`np`) so that
a low-precision run still measures its own residual sensibly.

### Build

Requires `gfortran` + an MPI (e.g. OpenMPI, providing `mpif90`/`mpirun`).
Always `make clean` before switching `PREC` (the Makefile can't see that the
command-line variable changed):

```bash
make -C F-MPI clean && make -C F-MPI                 # double MPI build
make -C F-MPI clean && make -C F-MPI PREC=single     # single MPI build
# executable: F-MPI/build/cfd.exe
```

### Run

```
cfd.exe <scale> <numiter> [-r <Re>] [-nrun <N>] [-tol <tol>] [-outdir <dir>]
        [-wrbase W] [-wbbase W] [-hbase L] [-bbase L] [-mbase W] [-nbase H]
```

* `scale` — grid scale factor; the grid is `mbase*scale × nbase*scale`
  (base `32`).
* `numiter` — iteration cap.
* `-r Re` — Reynolds number. Omit it (or pass `-1`) for **irrotational** flow.
  `Re ≈ 3.7` is roughly the Jacobi stability limit.
* `-tol` — convergence tolerance on the residual (`≤0` disables the check).
* `-nrun`, `-outdir` — run id and output directory (used by the sweep drivers).

Each run writes `psi_<N>.dat` (the raw streamfunction grid) and appends one row
of metadata to the file named by the `CFD_INPUTS` environment variable
(`inputs.dat`). Auxiliary velocity/colourmap/`.plt` outputs exist but are pruned
by the sweep drivers.

---

## Building the dataset

Two drivers run the same **precision × Reynolds × scale** sweep and lay the
output out so the Python tools can pair runs automatically:

```
<outroot>/re_<re>/<precision>/psi_<nrun>.dat
<outroot>/inputs.dat            # per-run metadata (one row per run)
<outroot>/run_conditions.txt    # build/host/git provenance
```

### Locally (laptop / WSL) — `scripts/collect_data.sh`

Uses `mpirun`. Run from the repository root:

```bash
# irrotational flow, scales 1–16, single+double, into data/datasets/dataset
scripts/collect_data.sh

# a custom sweep
scripts/collect_data.sh --res "0 1 2 3" --scales "1 2 4 8" -p 4 -o data/datasets/mysweep

scripts/collect_data.sh --help      # all options
```

Key options: `-m serial|mpi`, `-p <ranks>`, `-n <numiter>`, `-t <tol>`,
`-o <outroot>`, `--res`, `--scales`, `--precisions`, `--no-build`, `--dry-run`.
Run numbers are deterministic (derived from the sweep position), so an
interrupted sweep can simply be re-run to **resume**.

### On ARCHER2 — `scripts/submit_archer2.slurm`

The `srun` + Cray-modules counterpart. Copy the repo to a `/work` directory
(compute nodes don't mount `/home`), set the budget code at the top, then submit
from the repository root:

```bash
sbatch scripts/submit_archer2.slurm                            # PrgEnv-cray (default)
sbatch --export=ALL,COMPILER=gnu scripts/submit_archer2.slurm  # PrgEnv-gnu (no half)
```

**Every sweep parameter is overridable from `--export`** — precisions, Reynolds
numbers, scales, tolerances, box size and hole geometry (`WRBASE WBBASE HBASE
BBASE MBASE NBASE`), `NSNAP`, `V_INFILL`, the compiler (`FC`), the build
directory, and `ONLY_RUNS` for repairing individual runs. Nothing needs editing
in the file.

> **Two rules, both learned the hard way.** `--export` is itself
> **comma-delimited**, so a list value must go in the submitting shell —
> `SCALES="3 6 12 24" sbatch --export=ALL,OUTROOT=…` — or it silently truncates
> to its first element. And **check before you spend an allocation**: `DRYRUN=1`
> prints every resolved command line and launches nothing, while the `[sweep]`
> banner records every knob in the first seconds of a real job.

Sweeps build into `F-MPI/build/<job id>/`, so several can run concurrently.

Post-process the result **locally** afterwards with `dataset.py`.

---

## Curating & checking the dataset — `scripts/dataset.py`

Pairs each reduced-precision run with the double-precision run of the *same*
discrete problem (key: `n_ranks, scale, re, r_width, r_loc, b_width, b_loc`) and
provides three subcommands. Run from the repository root:

If the sweep used the solver's `-nsnap N`, the index also gains one row per
convergence snapshot — a partially converged reduced-precision field paired with the
*same* converged double field, carrying the iteration and error it was written at.
`run_key` groups a run's converged row with its snapshots and is what a train/val
split must group on. Snapshots are excluded from `pairs_from_index()` unless asked
for, so they cannot silently enter an analysis; see `docs/HANDOFF.md`, "Convergence
snapshots".

```bash
# 1. QC: missing files, NaN/Inf (reduced precision can overflow!), shape
#    mismatches within a pair, duplicate run numbers, non-converged runs
python scripts/dataset.py qc    data/datasets/mpi_scale_results/inputs.dat

# 2. Index: write dataset_index.csv — one row per matched pair, with paths
python scripts/dataset.py index data/datasets/mpi_scale_results/inputs.dat

# 3. Diff: compute the reduced−double difference field for every pair
python scripts/dataset.py diff  data/datasets/mpi_scale_results/inputs.dat
```

Pair against half instead of single with `--precision half` (half artefacts get
their own `dataset_index_half.csv` / `diffs_half/` so the single/double outputs
keep their names). The difference files (`diff_<key>.dat`) are tables of
`x, y, d_psi, d_u_x, d_u_y` = reduced − double for the streamfunction and both
velocity components.

**Supporting library:** `plotter.py` holds the shared field/velocity/table I/O
used by every other script; `calc_diffs.py` and `calc_vel.py` are the standalone
difference- and velocity-field helpers it builds on.

---

## Plotting

| Script | Purpose |
|--------|---------|
| `scripts/plot_fields.py`        | Plot one velocity or diff `.dat` field (kind auto-detected). |
| `scripts/plot.sh`               | Batch-plot every `diff_<scale>.dat` in a directory. |
| `scripts/plot_precision.py`     | Runtime, iterations, time/iteration and reduced/double ratios vs. scale, per Reynolds number and precision, from an `inputs.dat`. |
| `scripts/plot_error_scaling.py` | Error statistics (median/range, error-vs-scale, error-vs-Re) over a `diffs/` directory. |

### Report figures

Three figures written for the write-up, styled through `scripts/figstyle.py`
(atlasify tick/font style, badge suppressed) and written to `results/figs/` as
**both PDF and PNG**. Images are git-ignored, so the script is the artefact — and
each one also writes a **sidecar CSV** of the numbers it plotted, so a quoted
figure can be checked without re-running it.

| Script | Figure |
|--------|--------|
| `scripts/plot_snapshot_ladder.py`      | Paired difference in plateau improvement against the 3-rung sweep, for ladders of 3/4/5/8 snapshot rungs over 15 CV folds. Refuses to plot unless all four sweeps are complete and share a fold partition. |
| `scripts/plot_convergence_residual.py` | Jacobi convergence residual vs iteration at 1024², single against double, all 17 Reynolds numbers. Cross-checks every parsed iteration count against the sweep index. |
| `scripts/plot_cost_model.py`           | Stacked SP + inference against DP, per grid, with the crossover marked. Reads `cost_model.py --json`; **refuses a CPU-timed file** unless `--provisional`. |

`scripts/figstyle.py` needs `atlasify` (`.venv/bin/python -m pip install atlasify`).

```bash
python scripts/plot_fields.py data/datasets/mpi_scale_results/diffs/diff_16.dat \
    --outdir results/figs --name diff_scale16
python scripts/plot_precision.py data/datasets/mpi_scale_results/inputs.dat \
    --outdir results/figs
scripts/plot.sh -d data/datasets/mpi_scale_results/diffs -o results/figs
```

By default the field/precision plotters show the figure interactively; pass
`--outdir`/`--name` to save instead. Output PNGs are git-ignored.

---

## Machine learning — `machine_learning/`

The dataset above is the input to a **SP→DP correction model**: given the
single-precision streamfunction ψ_sp, predict the residual `res = ψ_dp − ψ_sp`, so
that `ψ_sp + prediction` is closer to the double-precision answer than ψ_sp was.

`cfd_resnet.py` is a fully convolutional dilated ResNet with **two heads**: a field
head predicting the correction's *shape* at unit RMS, and a scalar head predicting
its *log amplitude* relative to the input. They are split because the residual spans
orders of magnitude across grid sizes, and because at inference `rms(ψ_sp)` is known
while `rms(res)` is exactly what is unknown — so the reconstruction
`res = rms(ψ_sp) · 10^amp · shape` needs the amplitude predicted separately.

```bash
cd machine_learning

# is the residual learnable at each grid size? sets --min-side
python diagnose_residuals.py --dataset dataset_snap8

# train (locally; see archer2/ for the cluster job scripts)
# width 128, not 64: paired against 64 it wins by -0.2053, CI [-0.264, -0.147], 15/15 folds
python cfd_resnet.py --dataset dataset_snap8 --precision f32norm --size-mode fcn \
    --min-side 64 --snapshots train --width 128 --depth 6 --padding-mode zeros \
    --cv-folds 15 --epochs 60 --out-dir runs/local

# which head is the bottleneck? (the training log cannot tell you)
python analyse_checkpoint.py runs/local/best.pt --split both

# rebuild docs/ml_run_log.xlsx AND the tracked .csv from every log on disk
python collect_runs.py --csv
```

### Where the results stand (freeze, 2026-08-14)

| | |
|---|---|
| **Best configuration** | `dataset_snap8`, `--snapshots train`, width 128, depth 6, padding `zeros`, `--min-side 64` |
| **Cross-validated** | plateau **0.5530**, 95 % CI [0.4457, 0.6604], **0 of 15 leave-one-Re-out folds ≥ 1.0** |
| **Held out entirely** | **0.4065** on 8 Reynolds numbers never seen (`dataset_remid`) — the CV plateau is an upper bound, now measured rather than asserted |
| **Unseen resolutions** | 0.4094 at 96/192/384/768; **0.7749 at 2048²**, outside the trained `log2(grid)` range |
| **Unseen geometry** | Splits. From one training geometry nothing transfers (0.96–1.48). Pooling three, `geomwide` reaches **0.6423** while `geomfar` stays at 1.0903 |
| **Cost** | On a GPU inference is 0.2–0.4 % of the SP solve, so 1024² runs **2.71×** faster than double precision against a 2.72× ceiling. Crossover at 256² |
| **PDE agreement** | **A better estimate of ψ_dp is not a better solution of the equations.** The residual ∇²ψ − ζ gets *worse* — median **1.0518**, on 51 of 51 pairs — while the L2 error falls 73 %. Do not describe the corrected field as "more physical" or as a drop-in for a DP field downstream |

**Never quote the speedup without the accuracy line beside it.** The corrected field is
not a double-precision field — it retains ~0.55 of the single-precision error. The claim
is *"cheaper and closer"*, never *"the same answer, faster"*.

**The metric to watch is `val_improvement`, not `val_relL2`.** It is the ratio
`‖(ψ_sp + correction) − ψ_dp‖ / ‖ψ_sp − ψ_dp‖`: below 1.0 the correction genuinely
helps, at or above 1.0 it is making the field worse. `relL2` is computed on the
normalised shape and cannot express this.

**Not every sweep is trustworthy.** Five of the seven datasets generated so far have a
defect that invalidates the absolute numbers of anything trained on them — three a
convergence bug, two a snapshot-dump bug. The Datasets sheet of `docs/ml_run_log.xlsx`
records which and why, and `docs/HANDOFF.md`, "Dataset lineage", is the short version.
**Train on `dataset_snap8` with `--snapshots train`** for the current best configuration
(the 8-rung ladder; it beat the 3-rung `dataset_snap3` on identical folds), or on
**`dataset_spdpconv`** for anything that has to be comparable with older runs. The
converged half of all three is bit-identical, so they are comparable by construction.

Check any new sweep with `machine_learning/diagnostics/sweep_acceptance.py` before
training on it. Both of the snapshot-dump defects above would have been caught on the day.

> **Read its windowsize check cohort-relatively.** The early-stop band is an *absolute*
> iteration range calibrated on 1024² runs, so on a sweep whose finest grid is smaller it
> both misses real early stops and can flag borderline ones. Compare each run at the
> finest grid against that sweep's own median instead: anything below ~0.7× is suspect,
> and an early stop shows *lower* recorded error as well as fewer iterations.

`docs/HANDOFF.md` is the working document: current state and what to do next, and
nothing else — once work is finished its narrative moves to `docs/HISTORY.md`, so
HANDOFF stays readable as instructions. `machine_learning/diagnostics/` holds every
one-off analysis that produced a number quoted anywhere, so the claims can be
re-derived rather than taken on trust.

---

## Requirements

* **Fortran:** `gfortran` and an MPI implementation (`mpif90`, `mpirun`).
  Half precision additionally needs the Cray `ftn` wrapper (ARCHER2).
* **Python 3:** `numpy`, `pandas`, `matplotlib`, plus `torch` for the ML side.
  A virtual environment is recommended:

  ```bash
  python3 -m venv .venv
  .venv/bin/python -m pip install numpy pandas matplotlib torch openpyxl
  ```

  Then run the tools with `.venv/bin/python scripts/<tool>.py …`.

> **The ML training path deliberately does not use pandas or torchvision**, and it
> must stay that way. On ARCHER2 the GPU module supplies numpy 2.x while
> cray-python supplies a pandas built against the numpy 1.x ABI, and importing
> both aborts the job at load with `numpy.dtype size changed`. `scripts/plotter.py`
> keeps pandas behind lazy, function-local imports for this reason; the
> `scripts/dataset.py` and plotting tools still use it freely. See
> `docs/HANDOFF.md`, "Layout on ARCHER2", for the guard that enforces this.

> On this project the toolchain lives in WSL (Ubuntu); build and run everything
> from a WSL shell (`gfortran`, `mpif90`, `mpirun`, `make` are on the WSL PATH).

---

## Tests

Quick end-to-end smoke tests (they build tiny datasets and exercise the tools);
run from the repository root:

```bash
tests/smoke_test.sh        # MPI double+single build → run → metadata written
tests/smoke_test_ser.sh    # serial build (incl. the half compiler guard) → run
tests/smoke_test_py.sh     # full Python pipeline: dataset.py index/diff/qc + plots
```

Each writes into its own `tests/*_smoke/` working directory (git-ignored).

---

## Typical workflow

1. **Build** the solver: `make -C F-MPI clean && make -C F-MPI` (repeat with
   `PREC=single`).
2. **Collect** a sweep: `scripts/collect_data.sh …` (locally) or
   `sbatch scripts/submit_archer2.slurm` (ARCHER2).
3. **QC** it: `python scripts/dataset.py qc <outroot>/inputs.dat`.
4. **Pair + diff**: `python scripts/dataset.py diff <outroot>/inputs.dat`.
5. **Visualise**: `scripts/plot.sh` / `plot_precision.py` / `plot_error_scaling.py`.
6. **Check learnability**: `python machine_learning/diagnose_residuals.py` — at coarse
   grids the residual can be pure float32 rounding noise, where the best achievable
   score is exactly "predict zeros". This sets `--min-side`.
7. **Train**: `python machine_learning/cfd_resnet.py …` (see "Machine learning" above).

The resulting `dataset_index.csv` + `diffs/` are the matched reduced-/double-
precision pairs used for the machine-learning correction task.

---

## Where to start reading

| If you want to… | Read |
|---|---|
| understand the physics and the data | this file, then `scripts/dataset.py --help` |
| know the current state of the ML work | `docs/HANDOFF.md` — start at "Where things stand", then "What to do next" |
| look up a past run's numbers | `docs/ml_run_log.xlsx` |
| know why a model change was made | `docs/model_fixes_explained.md` |
| know why a *superseded* conclusion was reached | `docs/HISTORY.md` — nothing in it is current |
| re-derive a number quoted anywhere | `machine_learning/diagnostics/README.md` |
