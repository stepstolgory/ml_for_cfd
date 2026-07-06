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
│   ├── plot_fields.py      #   plot a single velocity or diff field
│   ├── plot_precision.py   #   runtime / iteration comparison across precisions
│   ├── plot_error_scaling.py  # error-vs-scale / error-vs-Re statistics
│   ├── plot.sh             #   batch-plot all diff fields
│   ├── collect_data.sh     #   local (mpirun/WSL) data-collection sweep
│   └── submit_archer2.slurm   # ARCHER2 (srun/Slurm) data-collection sweep
│
├── tests/                  # Smoke tests (see "Tests" below)
│   ├── smoke_test.sh        smoke_test_ser.sh        smoke_test_py.sh
│
├── data/                   # Generated data — git-ignored, kept locally only
│   ├── datasets/           #   one directory per sweep (dataset, dataset_tol_5, …)
│   ├── archives/           #   *.tar backups of the datasets
│   └── scratch/            #   throwaway solver outputs
├── results/                # Figures produced by the plotting scripts
│   └── figs/
└── docs/                   # Reference material (research.pdf, …)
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
(compute nodes don't mount `/home`), edit the sweep parameters and budget code
at the top of the script, then submit from the repository root:

```bash
sbatch scripts/submit_archer2.slurm                            # PrgEnv-cray (default)
sbatch --export=ALL,COMPILER=gnu scripts/submit_archer2.slurm  # PrgEnv-gnu (no half)
```

Post-process the result **locally** afterwards with `dataset.py`.

---

## Curating & checking the dataset — `scripts/dataset.py`

Pairs each reduced-precision run with the double-precision run of the *same*
discrete problem (key: `n_ranks, scale, re, r_width, r_loc, b_width, b_loc`) and
provides three subcommands. Run from the repository root:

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

## Requirements

* **Fortran:** `gfortran` and an MPI implementation (`mpif90`, `mpirun`).
  Half precision additionally needs the Cray `ftn` wrapper (ARCHER2).
* **Python 3:** `numpy`, `pandas`, `matplotlib`. A virtual environment is
  recommended:

  ```bash
  python3 -m venv .venv
  .venv/bin/python -m pip install numpy pandas matplotlib
  ```

  Then run the tools with `.venv/bin/python scripts/<tool>.py …`.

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

The resulting `dataset_index.csv` + `diffs/` are the matched reduced-/double-
precision pairs used for the machine-learning correction task.
