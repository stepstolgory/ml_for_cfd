# Tutorial: Generalisation testing for the SP→DP correction model

## Context

Why this stage exists. Three attempts to help the model by changing **what it is given as
input** have now failed in a row — `--laplacian` (+0.0125, not separated), `--r-sp`
(+0.0478, a real cost), and the ζ retarget (2.716 ± 1.881 against a 0.6240 baseline).
One attempt to change **what it learns from** succeeded: snapshot augmentation, at
−0.0681, 95 % CI [−0.1310, −0.0052], 13/15 folds.

That pattern is the reason for everything below. The difficulty was never which physics
field the network sees; it is that the target is a globally-correlated field and a convnet
is a local operator. So the remaining questions are about **data and generalisation**, not
about the target — and the biggest unanswered one is whether the method transfers to a
geometry it was never trained on.

This stage builds the machinery to answer that, plus the housekeeping that has accumulated.

---

## Introduction

By the end of this tutorial you will have:

- Run the **depth-8** single-variable A/B on `snap3` (chunked across submissions).
- Removed the dead ζ-retarget tooling and one real performance bug.
- A **`--test-dataset` evaluation path**, so a model trained on one sweep can be scored on
  a different one containing scales, Reynolds numbers and geometries it never saw.
- A **moved-hole solver sweep** and the two other generalisation sweeps, generated in
  parallel on CPU. (This was a *no-hole* sweep until 2026-08-06, when `-wbbase 0` was
  measured to produce a one-cell jet rather than no hole — Step 8.)
- A conditioning-feature fix that makes the box-size test interpretable.
- A run log that records every flag that changes the model.

---

## Prerequisites

**Environment**

- Local: `~/summer_internship/.venv` (torch 2.12, scipy 1.16). Run everything through
  `../../.venv/bin/python`, never the Windows python.
- ARCHER2: `module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate`.
- WSL note: the Bash bridge eats `$VAR` in nested quotes. Put multi-line shell in a file
  and run the file.

**Repo state**

- On branch `machine_learning`, clean tree, 18 commits ahead of `origin`.
- `dataset_snap3` and `dataset_snap8` indexed and accepted.

**Files you will touch**

| File | Why |
|---|---|
| `machine_learning/cfd_resnet.py` | `derive_params`, `main()`, `--test-dataset` |
| `machine_learning/analyse_checkpoint.py` | delete the dzeta branch |
| `machine_learning/create_cfd_dataset.py` | double `r_sp` load |
| `machine_learning/collect_runs.py` | run-log columns |
| `machine_learning/diagnostics/zeta_redundancy.py` | run it, record the verdict |
| `scripts/submit_archer2.slurm` | geometry knobs |
| `machine_learning/archer2/correction_cv_gpu.slurm` | resume message |

---

## Implementation Steps

### Step 1 — Push, then start the depth-8 run ✅ DONE — null, as predicted

> **Result.** Jobs `14640469 + 14646356`, 15 folds across two submissions exactly as the
> chunking below describes. Against `14621620 + 14634553`, partitions matching 15/15:
> **+0.0073, 95 % CI [−0.0346, +0.0493], 8/15 better — NOT SEPARATED.**
>
> ```bash
> ../../.venv/bin/python paired_cv.py --baseline 14621620,14634553 --candidate 14640469,14646356
> ```
>
> **Depth was a capacity test, not a reach test.** `DEFAULT_DILATIONS` wraps at index 6, so
> depth 8 moved the receptive field only 257 → 269 px. The reach question — `(1,2,4,8,16,32,
> 64,128)` for `RF = 1025` — is untested and is the interesting version of what depth was
> standing in for. See HANDOFF, "Also owed".

**What.** Get the branch onto the remote, then submit the first depth-8 chunk so the GPU is
working while you code.

**Why.** `MaxJobsPerUser = 1` serialises all GPU work, so the queue should never be idle
while you are editing files. CPU sweeps and GPU jobs do not contend.

```bash
git push origin machine_learning
```

```bash
sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=15,FOLD_START=0,WIDTH=128,DEPTH=8,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
```

This is a single-variable A/B against `14621620 + 14634553` — same dataset, snapshots,
width, padding and `min_side`; only `DEPTH` moves from 6 to 8. Receptive field goes
257 → 269 (`DEFAULT_DILATIONS` wraps at index 6).

> **The resume command the script prints is incomplete — do not copy it.** At the end of a
> truncated job it echoes:
>
> ```
> [cv] Resume with:  sbatch --export=ALL,FOLD_START=8 archer2/correction_cv_gpu.slurm
> ```
>
> That drops every other knob. `--export=ALL` propagates the *submitting shell's*
> environment, and a fresh login shell has no `DATASET`/`DEPTH`/`SNAPSHOTS`, so the resumed
> job silently falls back to `dataset_spdpconv`, `WIDTH=64`, `DEPTH=6`, `SNAPSHOTS=none`.
> **Always resume with the full knob set:**
>
> ```bash
> sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=15,FOLD_START=8,WIDTH=128,DEPTH=8,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
> ```

While you are in that file, fix the echo so the next person is not caught:

```bash
echo "[cv] Resume with:  sbatch --export=ALL,DATASET=${DATASET},CV_FOLDS=${CV_FOLDS},FOLD_START=${first},WIDTH=${WIDTH},DEPTH=${DEPTH},PADDING=${PADDING},SNAPSHOTS=${SNAPSHOTS},TARGET=${TARGET} archer2/correction_cv_gpu.slurm"
```

**How to check.** The banner in the first minute must read `depth=8` and
`dataset=dataset_snap3`:

```bash
grep -m1 "^\[cv\] dataset" logs/cfd-cv-gpu-<JOB>.out
grep -m1 "^\[config\] precision" logs/cfd-cv-gpu-<JOB>.out
```

Expect depth 8 to fit fewer folds per 12 h than depth 6 did (12), so plan on 2–3 chunks.
Read the `NOT RUN: folds ...` line at the end to get the next `FOLD_START`.

---

### Step 2 — Delete the dead ζ-retarget tooling ✅ DONE

**What.** Remove the `dzeta` branch of `correction_variants` and delete `test_dzeta.py`.

**Why.** Both were committed knowingly broken (6 defects and 3 respectively) for a
direction that is now refuted. Repairing analysis tooling for a closed line is not worth
half a day, and leaving broken code in the tree misleads the next reader. `docs/HISTORY.md`
already records what was tried and why it failed, so nothing is lost.

**Edit `machine_learning/analyse_checkpoint.py`:**

- Delete the whole `if args.target == "dzeta": ... return {...}` block in
  `correction_variants` (the branch that builds `zeta_shape_hat` / `dzet_hat` and returns
  `dAmp_z`).
- Delete `from poisson import poisson_dirichlet` at the top of the function.
- **Keep** `args.target = a.get("target", "c")` and the `in_ch += 1 if args.target ==
  "dzeta"` line — a `dzeta` checkpoint must still rebuild at the right channel count even
  though its oracle decomposition is gone.
- Add one line to the function docstring saying the decomposition is `--target c` only.

**Delete the test:**

```bash
git rm machine_learning/diagnostics/tests/test_dzeta.py
```

**How to check.** `--target c` analysis is unaffected:

```bash
cd machine_learning
../.venv/bin/python analyse_checkpoint.py runs/14621620_cv15f0/best.pt
```

Should print a `rebuilt: in_ch=10 ... target=c` line and the three-column decomposition.

---

### Step 3 — Fix the double `r_sp` load ✅ DONE

**What.** `CFDCorrectionDataset.__getitem__` currently appends `r_sp` twice under
`--target dzeta`.

**Why.** `build_loader` already derives `want_r_sp = use_r_sp or target == "dzeta"`, so
both the `want_r_sp` block and the `want_zeta` block fire. `p.load_r_sp()` runs twice per
sample per epoch — it builds an exact Dirichlet halo and takes a Laplacian, so this is real
work, not a no-op. It also encodes the same rule in two places.

**Edit `machine_learning/create_cfd_dataset.py`:**

```python
        if self.want_zeta:
            zs, zd = p.load_zet()
            fields += (("zeta_sp", zs), ("zeta_dp", zd))
```

(drop the trailing `("r_sp", p.load_r_sp())`).

**How to check.** `r_sp` still reaches the batch under `--target dzeta`, because
`build_loader` asks for it:

```bash
cd machine_learning
../.venv/bin/python -c "
import torch; from types import SimpleNamespace
import config; config.set_dataset('dataset_snap8')
from cfd_resnet import build_loader
from data import pairs_from_index
ps=[p for p in pairs_from_index() if p.both_converged and p.re>=0 and p.grid_nx==32][:2]
a=SimpleNamespace(size_mode='fcn',batch_size=2,num_workers=0,seed=42,target='dzeta',
                  use_velocity=True,use_coords=True,use_params=True,use_convergence=False)
b=next(iter(build_loader(ps,a,shuffle=False)))
print(sorted(k for k in b if k in ('r_sp','zeta_sp','zeta_dp')))
"
```

Expect `['r_sp', 'zeta_dp', 'zeta_sp']`.

---

### Step 4 — Run `zeta_redundancy.py` and record the verdict ✅ DONE — verdict: do NOT add `--zeta-sp`

**What.** Decide whether a `zeta_sp` input plane is new information or `--laplacian` with a
tidier border.

**Why.** At the fixed point `zet_sp = lap(psi_sp) − r_sp`, and the SP runs converged to
~1e-8. If `r_sp` is tiny next to `zet_sp`, the plane is the `--laplacian` plane — already
measured at no effect — and the run is a re-run. This costs an afternoon; the alternative
costs a 15-fold allocation.

```bash
cd machine_learning/diagnostics
CFD_DATASET=dataset_snap8 ../../.venv/bin/python zeta_redundancy.py
```

**How to read it** (the rule is already in the file's docstring):

| outcome | meaning | action |
|---|---|---|
| `corr` > ~0.999 and `r_sp/zet_sp` ~1e-3 | same field as `--laplacian` | **skip** the run |
| `corr` materially below 1 at large grids | replicate padding corrupts the fed plane | run `--zeta-sp` |
| `resid` >> `resid_bulk` | the disagreement *is* the boundary ring | confirms the mechanism |

**Then fill in the `RESULT:` block** in `zeta_redundancy.py` with the table and the verdict,
the way `dzet_content.py` and `r_sp_content.py` do, and add a row to
`diagnostics/README.md`. A number that is not written next to its decision rule gets
re-derived later.

**Only if the verdict is GO**, add the flag — the plane itself already exists in
`make_input` behind `target == "dzeta"`:

- `cfd_resnet.py`: `--zeta-sp` argument (`dest="use_zeta_sp"`, `default=False`), a
  `getattr(cfg, "use_zeta_sp", False)` branch in `make_input`, `in_channels += 1`, and a
  `zeta_sp=` field in the `[config]` banner.
- `analyse_checkpoint.py`: `args.use_zeta_sp = a.get("use_zeta_sp", False)` and the
  matching `in_ch` line.
- `build_loader`: `want_zeta = target == "dzeta" or getattr(args, "use_zeta_sp", False)`.

---

### Step 5 — Condition on `log2(grid_nx)`, not `log2(scale)` ✅ DONE

**What.** One-line change in `derive_params`.

**Why.** On every existing sweep `grid = 32 · scale`, so `log2(grid)` and `log2(scale)` are
perfectly collinear and the model cannot have learned which one matters. A box-size sweep
(`MBASE = 24`) decouples them: scale 16 then means N = 384, but the model learned
"scale 16 ⇒ N = 512". Without this change a failure on that sweep is ambiguous between
*poor generalisation* and *we conditioned on the wrong variable*.

**The change is free.** `log2(grid) = log2(MBASE) + log2(scale)` is an exact affine shift,
and `rp_stats` standardises the feature — so after standardisation the two are
**numerically identical on the training set**. Every past result reproduces.

**Edit `machine_learning/cfd_resnet.py`, `derive_params`:**

```python
def derive_params(re, scale, snap_error=None, snapshot=None, grid_nx=None):
    ...
    # Conditioning on the GRID, not the scale. Identical on any sweep where
    # grid = 32*scale (an affine shift, removed by standardisation), but they
    # decouple the moment MBASE moves -- and the amplitude follows N, not scale.
    log2_grid = lib.log2(grid_nx) if grid_nx is not None else lib.log2(scale) + 5.0
```

Then thread `batch["grid_nx"]` through `batch_params` at the call site in `make_input`.

**How to check.** A past run must reproduce exactly:

```bash
cd machine_learning
../.venv/bin/python cfd_resnet.py --dataset dataset_snap3 --size-mode fcn --width 8 \
  --depth 2 --epochs 2 --max-side 64 --num-workers 0 --seed 42 --out-dir /tmp/_chk
```

Compare `val_improvement` and `robust` against the same command on the previous commit
(`git stash` / `git stash pop`). They must match to the last digit.

---

### Step 6 — Record every model-changing flag in the run log ✅ DONE

**What.** Add the missing `[config]` banner fields to `collect_runs.py`.

**Why.** `COLUMNS` currently has `dataset`, `width`, `depth`, `padding`, `loss` — but not
`snapshots`, `laplacian`, `r_sp`, `target` or `convergence`. Two runs that differ in the
snapshot policy are indistinguishable in the log. There is also no "folds completed"
column, which is exactly what would have stopped job 14610381's 2-of-15 being read as a
finished run.

**Edit `machine_learning/collect_runs.py`:**

1. Extend the key tuple in the `[config]` branch (~line 220):

```python
            for k in ("precision", "width", "depth", "in_ch", "params",
                      "receptive_field", "loss", "padding",
                      "laplacian", "r_sp", "target", "snapshots", "convergence"):
```

2. Add matching `COLUMNS` entries after `("loss", "Loss", 7)`.

3. Add a `folds_done` column, counted from the `[cv] N of M folds completed` line.

**How to check.**

```bash
cd machine_learning && ../.venv/bin/python collect_runs.py --csv
```

Then confirm `14621620` shows `snapshots=train`, `convergence=True`, `target=c`, and that
`14630530` shows `target=dzeta`.

---

### Step 7 — Add the `--test-dataset` evaluation path ✅ DONE

**What.** Score a trained model on a sweep it was never trained on, with optional filtering
to specific conditions.

**Why.** This is the machinery the whole generalisation stage depends on. Every number so
far is cross-validation *within* one sweep; a held-out sweep is a different and stronger
claim.

**The plumbing already exists — do not add a second global.** `data.load_index()` takes an
explicit CSV path and `data.pairs_from_index()` takes a preloaded index:

```python
def load_index(index_csv: str | None = None) -> list[dict[str, object]]
def pairs_from_index(df=None, include_snapshots: bool = False) -> list[Pair]
```

So a second dataset loads without touching `config.DATASET_NAME`:

```python
def load_test_pairs(name: str) -> list[Pair]:
    """Pairs from a sweep OTHER than the training one, without moving config."""
    csv = os.path.join(config.DATA_DIR, "datasets", name, "dataset_index.csv")
    return pairs_from_index(df=load_index(csv))
```

**Add to `parse_args()`:**

```
--test-dataset NAME        sweep to evaluate on after training (never trained on)
--test-re-values R [R ...] restrict the test set to these Re
--test-scales S [S ...]    restrict to these scale values
--test-grids N [N ...]     restrict to these grid sizes
```

**In `main()`, after the final evaluation**, build a loader from the filtered test pairs
and call the existing `evaluate()`. Report it as a **separate block**, and write it into
`best.json` under its own key.

**Three rules to hold to:**

1. **Validation stays held out — DECIDED, not implemented.** There is deliberately no flag
   to train on it. At `--cv-folds 15` validation is 5 of 85 pairs, about +6 % data, and
   losing it costs checkpoint selection entirely (`best.pt` is chosen on validation
   `improvement_robust`, and best epochs scatter from 28 to 58). The test sweep is a
   **third** split, not a replacement for validation.
2. **Keep CV as the development metric.** A CV plateau and a test score are different
   estimators. Report both; never replace 0.6240 with a test number.
3. **γ stays calibrated on train**, unchanged.

**Two entry points, and they do different jobs.**

`cfd_resnet.py --test-dataset` scores the sweep at the **end of a training run**, after
`best.pt` is reloaded and γ is calibrated, and writes `test.json` beside `best.json`.

`analyse_checkpoint.py --test-dataset` scores an **existing checkpoint with no retraining**
— the zero-shot path, and the one Step 10 uses. It writes `transfer_<sweep>.json` beside
`best.pt`. Both keep the **training** `rp_stats`/`amp_stats`: re-standardising onto the test
sweep would turn a distribution shift into something that looks like generalisation.

**How to check.** Test on the sweep it trained on, restricted to the held-out fold's Re;
the test numbers must then match validation:

```bash
cd machine_learning
../.venv/bin/python cfd_resnet.py --dataset dataset_snap3 --test-dataset dataset_snap3 \
  --test-re-values 2.25 --cv-folds 15 --fold 0 --epochs 3 --width 8 --min-side 64 \
  --out-dir /tmp/_t
```

> **Compare against `[done]` and `[shrink]`, NOT the last `[epoch]` line.** The test block
> runs on `best.pt`, which is usually an earlier epoch — in a 3-epoch smoke run it was
> epoch 1 (robust 8.7026) while epoch 3 read 8.8344. Those legitimately differ. Matched
> against the right line, every per-grid value is identical to the last decimal.

Then confirm the loader really reads the other sweep — `test_final.py` now asserts this
(paths point into the test sweep, `config.DATASET_DIR` is restored, the filters actually
reduce the set), because getting it wrong is silent and flattering.

---

### Step 8 — Add geometry knobs to the sweep script ✅ DONE 2026-08-06 — and it found two bugs

> **Result.** The knobs are in (`WRBASE WBBASE HBASE BBASE MBASE NBASE`), but two
> things had to be fixed first, and both change what Steps 9–10 can ask for.
>
> **1. `--export` did not work for anything.** Every sweep parameter was a plain
> assignment, so an exported value was set and then immediately overwritten. Only
> `OUTROOT`, `RESUME` and `COMPILER` ever took. The Step 9 commands below therefore ran
> the **default** scales with snapshots **on**, into the right directory. All parameters
> are now `${VAR:-default}`, a `[sweep]` banner prints every resolved value in the first
> seconds of the job, and `DRYRUN=1` prints every command line without launching:
>
> ```bash
> DRYRUN=1 SCALES="3 6 12 24" NSNAP=0 SLURM_SUBMIT_DIR=$PWD bash scripts/submit_archer2.slurm
> ```
>
> **3. Never put a comma inside an `--export` value** — `--export` is comma-delimited, so
> `SCALES=3,6,12,24` arrives as `SCALES=3`. Set list-valued variables in the submitting
> shell (`SCALES="3 6 12 24" sbatch --export=ALL,... `) and check the `[sweep] scales`
> banner line. Scalars like `BBASE=2` are safe inline.
>
> **4. The build now checks its compiler.** `ftn` comes from the Cray programming
> environment, and the script previously assumed it was loaded — when it was not, the
> failure surfaced as `make: ftn: Command not found` against a Makefile line number,
> naming neither modules nor this script. It now loads `PrgEnv-cray` explicitly, tests
> the wrapper before building, prints what is on PATH, and takes `FC=` as an override.
>
> **2. `WBBASE=0` does not remove a hole** — it produces a one-cell hole carrying the
> full flux, bit-identical to `-wbbase 1 -bbase 9`, recorded as `b_width=0` and passing
> QC. The solver now refuses widths < 1 and the script validates them. **Step 9a as
> written below is not runnable**; see the replacement under it and
> `diagnostics/geometry_span.py` for the measurements.
>
> Also fixed while in there: rank counts now take the largest divisor of the grid rather
> than `min(n, MAX_TASKS)`, which silently skipped scale 32 at `NBASE=24`; and the
> window width is anchored on the grid (N=512) rather than on scale 16, which are the
> same thing only at `MBASE=32`.

**What.** Let `submit_archer2.slurm` pass box size and hole geometry to the solver.

**Why.** The solver already accepts them (`F-MPI/cfd_mpi.f90:241-274`):

```
-wrbase <w>   width of the right hole   (default 5)
-wbbase <w>   width of the bottom hole  (default 5)
-hbase  <h>   right hole position       (default 15)
-bbase  <b>   bottom hole position      (default 10)
-mbase/-nbase box width/height          (default 32)
```

but the sweep script never passes them, so every sweep so far is the default geometry. The
solver writes the actual values into `inputs.dat` (`F-MPI/cfdio_mpi.f90:152`), which flows
into the key and then into `geometry_from_key` → `psi_halo`. So a geometry sweep is
**self-describing** once the flags are passed.

**Edit `scripts/submit_archer2.slurm`:**

```bash
# Geometry. Defaults reproduce every sweep to date; override for a transfer sweep.
WRBASE=${WRBASE:-5}   # right hole width  (0 removes it)
WBBASE=${WBBASE:-5}   # bottom hole width (0 removes it)
HBASE=${HBASE:-15}
BBASE=${BBASE:-10}
```

and append to the `srun` line:

```bash
        -wrbase "$WRBASE" -wbbase "$WBBASE" -hbase "$HBASE" -bbase "$BBASE" \
```

> **`MBASE` is used twice and both must agree.** The script computes `n=$((MBASE * scale))`
> for the `ntasks` divisibility check. If you pass `-mbase 24` to the solver you must set
> the script's `MBASE=24` too, or the check validates the wrong grid.

**How to check.** Before a full sweep, run one configuration and confirm the key:

```bash
head -3 <OUTROOT>/inputs.dat
```

A no-bottom-hole run must record `b_width = 0`, giving a key like `..._rw5_rl15_bw0_bl10`.

---

### Step 9 — Generate the three transfer sweeps in parallel

**What.** Three CPU sweeps, submitted together.

**Why.** The standard queue allows 64 submitted / 16 running and does **not** contend with
GPU, so all three generate while the depth-8 run occupies the GPU.

**Priority order** (drop the intermediate-Re and combined datasets — the first duplicates
leave-one-Re-out, the second is redundant given the singles):

**9a. Moved holes — the priority.** The only test of geometry transfer, and the only one
that asks a question the last three results have not answered.

> **This was "no hole" until 2026-08-06 and that is not buildable.** `WBBASE=0` gives a
> one-cell hole at full flux, not the absence of one, and the solver now refuses it. The
> boundary condition has exactly two level sets joined by one ramp per hole, so removing
> one leaves the inlet flux nowhere to go — genuinely removing a hole needs a second
> outlet on another wall, i.e. new boundary code, plus new `inputs.dat` columns. Moving
> the holes needs neither and measures as a large enough change:
> field distance **0.53–0.69** against **0.3688** for the widest trained Re span
> (`diagnostics/geometry_span.py`).

```bash
sbatch --export=ALL,OUTROOT=/work/e609/e609/smikoyan/data/datasets/dataset_geomfar,BBASE=2,HBASE=25,NSNAP=0 scripts/submit_archer2.slurm
```

```bash
sbatch --export=ALL,OUTROOT=/work/e609/e609/smikoyan/data/datasets/dataset_geomwide,BBASE=16,HBASE=8,WRBASE=3,WBBASE=8,NSNAP=0 scripts/submit_archer2.slurm
```

Two geometries, not one, so the transfer result has a spread rather than a single number.

**Weight `RES` toward Re ≥ 0.** At Re = −1 the correction shape is nearly unchanged by
geometry (corr **+0.99**), because the irrotational correction is the box's global Poisson
mode — those rows would be near-duplicates of training data. At Re ≥ 0 geometry moves the
correction about as much as Re does, which is the difficulty a transfer test wants. Trim
the high-Re end to what stays stable; moving the holes changes the flow.

**Not `v_infill = -1`.** Reversing the flow looks like a cheap third geometry and is not
one: irrotational flow is linear in ψ with linear BCs and IEEE negation is exact, so
`-v -1` reproduces `−ψ_sp` and `−c` **bit-for-bit** and 6 of the 17 Re carry zero new
information. At Re ≥ 0 it does differ, but a ReLU convnet is not sign-equivariant, so a
failure would confound "does not generalise" with "has never seen a negative field".

**9b. Intermediate scales.** Scales 3, 6, 12, 24 → grids 96, 192, 384, 768, all with
`log2_scale` values (1.585, 2.585, 3.585, 4.585) never seen, all *interior* to the trained
range. Integer scales, so no solver change.

```bash
SCALES="3 6 12 24" sbatch --export=ALL,OUTROOT=.../dataset_midscale,NSNAP=0 scripts/submit_archer2.slurm
```

**9c. Box size.** Only after Step 5 has landed.

```bash
sbatch --export=ALL,OUTROOT=.../dataset_mbase24,MBASE=24,NSNAP=0 scripts/submit_archer2.slurm
```

Use `MBASE=24`, not 25: the solver needs `n` divisible by `ntasks`, and 25 restricts you to
{1, 5, 25} decompositions.

`NSNAP=0` throughout — these are test sets, so snapshots are pointless.

---

### Step 10 — Index, accept, then evaluate

**What.** Put each sweep through the same acceptance gate as the training sweeps before
anything is scored on it.

**Why.** `sweep_acceptance.py` is the check that would have caught both data defects this
project shipped. A test set with a silent solver bug produces a *wrong generalisation
result*, which is worse than no result.

```bash
cd /work/e609/e609/smikoyan
module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate
python scripts/dataset.py qc    data/datasets/dataset_geomfar/inputs.dat
python scripts/dataset.py index data/datasets/dataset_geomfar/inputs.dat
```

```bash
cd machine_learning/diagnostics
CFD_DATASET=dataset_geomfar python sweep_acceptance.py --reference dataset_spdpconv --fields
```

> The `--reference` comparison will **not** match on a geometry sweep — the fields are
> genuinely different. Expect the converged-metadata check to fail and read only the
> structural checks (ladder, windowsize band, NaN/Inf). For `midscale` and `mbase24`, drop
> `--reference` entirely; there is nothing to compare against.

> **Index every transfer sweep with the CURRENT `dataset.py`, and re-index any old sweep
> you want to compare against.** This is a silent confound, measured 2026-08-04. The best
> model trains with `--snapshots train`, which switches on the convergence feature, so
> `log10(snap_error)` is one of its conditioning planes. Sweeps indexed before 2026-07-30
> — `spdpconv`, `converged`, `dpconv` — have no `snap_error` column at all, so
> `derive_params` floors the NaN to `1e-8` and feeds `log10 = −8`.
>
> Measured on the *same physical run*, `nr512_s16_re2.25`, whose `psi_sp` is **bit-identical
> between the two sweeps**: `snap3` records `snap_error = 8.398e-06`, `spdpconv` records
> `nan`. The transfer score moved **0.3783 → 0.8598** on identical data. That is the schema,
> not the geometry, and it would have been reported as a generalisation failure.
>
> Newly indexed sweeps are fine even at `NSNAP=0`: `dataset.py:334` fills `snap_error` from
> the run's `single_error` column, which every `inputs.dat` carries. The fix for an old
> sweep is one command — `python scripts/dataset.py index data/datasets/<sweep>/inputs.dat`.

Then the transfer evaluation itself, which needs **no training** — this is the zero-shot
path, and it is why the geometry test costs no GPU slot:

```bash
cd machine_learning
../.venv/bin/python analyse_checkpoint.py runs/14621620_cv15f0/best.pt \
  --split val --test-dataset dataset_geomfar
```

It prints a `test:<sweep>` block next to `val` with the same oracle decomposition, and
writes `transfer_dataset_geomfar.json` beside `best.pt`. `--split val` keeps the validation
block alongside it, which is the number the transfer score must be read against.

`collect_runs.py` picks both `test.json` and `transfer_*.json` up into `ml_run_log.xlsx`
as `Test sweep / Test n / Test Re / Test ROBUST / Test-val gap`, so a transfer result
reaches the log without being transcribed by hand.

**Warm the cache first** (`CFD_DATASET=dataset_geomfar python data.py`) or the pre-pass
parses raw text.

---

## Testing and Validation

Run after every step; all three must stay green:

```bash
cd machine_learning/diagnostics/tests
../../../.venv/bin/python test_final.py     # import guard: pandas/torchvision/scipy broken
../../../.venv/bin/python test_r_sp.py      # r_sp channel end to end
../../../.venv/bin/python test_poisson.py   # DST solve, 12 checks
```

Expected tails: `RESULT: PASS ...`, `all checks passed`, `all checks passed`.

**Regression that matters most.** Any change to `derive_params`, `make_input` or
`build_loader` must leave an existing configuration bit-identical. The procedure:

```bash
../.venv/bin/python cfd_resnet.py --dataset dataset_snap3 --width 8 --depth 2 \
  --epochs 2 --max-side 64 --num-workers 0 --seed 42 --out-dir /tmp/_new
git stash && ../.venv/bin/python cfd_resnet.py ... --out-dir /tmp/_old ; git stash pop
diff <(grep "^\[epoch" /tmp/_new.log) <(grep "^\[epoch" /tmp/_old.log)
```

Every loss, `relL2`, `improvement`, `robust` and `dAmp` must match. Only wall-clock may
differ.

**Reading the depth-8 result** once all folds land:

```bash
cd machine_learning/diagnostics
../../.venv/bin/python paired_cv.py \
  --baseline  14621620,14634553 \
  --candidate <depth8_job_ids>
```

`negative = candidate better`. Expect **no separation** — HANDOFF records the depth effect
at 0.019, inside the paired noise floor. A null here is a result, not a failure.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Resumed job trains the wrong config | The printed resume command drops all knobs | Always pass the full `--export` set (Step 1) |
| `cv_readout` shows 3 folds not 15 | Resumed folds sit under a new `SLURM_JOB_ID` | `--job 14621620,14634553` — both readers take a comma-separated list |
| `[data] --target dzeta needs a vorticity dump` | Sweep has no ζ | Use `snap8`/`snap3`; `spdpconv` has none and is the slurm default |
| Job dies at import with a numpy ABI `ValueError` | A pandas import reached the training path | `test_final.py` reproduces it; keep `cfd_resnet.py` free of pandas/scipy |
| Test sweep evaluates suspiciously well | `_reroot` rebuilds paths under `config.DATASET_DIR`, so a second sweep's index rows land on the *training* sweep's files — and since every sweep shares the `re_*/…/psi_*.dat` layout, it loads silently | Fixed 2026-08-04 by the scoped `data._dataset_dir`; `test_final.py` asserts it. If it recurs, that assertion is the canary |
| Transfer score much worse than validation on data you expect to match | The test sweep's index predates the `snap_error` column, so a `--snapshots train` model gets `log10 = −8` instead of the real error | Re-index the sweep with the current `dataset.py`. Measured at 0.3783 → 0.8598 on bit-identical fields |
| New grid size batches at 2 samples | `build_loader`'s `caps` dict lists 32–1024 only and falls back to the minimum | Harmless for forward-only eval; add an entry if training |
| Solver silently ignores a flag | The argument parser has **no `case default`** | Check `run_conditions.txt` and `strings` on the binary, never the log alone |
| `[cv] 0 of N folds completed` in ~80 s | `FOLD_START` ≥ `CV_FOLDS`, so `seq` produced nothing | Job 14629554 did exactly this; check the resume index |

---

## Summary and Next Steps

**Implemented here**

- Depth-8 A/B on `snap3`, chunked, with the resume trap fixed.
- Dead ζ-retarget tooling deleted; double `r_sp` load fixed.
- `zeta_redundancy.py` run and its verdict recorded, with `--zeta-sp` added only if the
  measurement justifies it.
- Conditioning moved to `log2(grid_nx)`, which unblocks the box-size test at zero cost.
- Run log records every model-changing flag plus folds completed.
- `--test-dataset` evaluation path with condition filtering.
- Three transfer sweeps generated, accepted, and the no-hole transfer scored zero-shot.

**Then, in priority order**

1. **`--snapshots train --no-convergence-feature`**, one 15-fold run. The snapshot result
   currently measures the *training scheme* (`in_ch=10` against the baseline's 8, because
   `--snapshots train` also switches on the two convergence planes). This arm separates the
   data-volume effect from the conditioning planes and makes the claim attributable.
2. **`snap8` + `--snapshots train`**, background only, in 12 h chunks. Low value now that
   `snap3` has answered the question; it only tests whether more rungs help further.
3. **Level 2 extrapolation** — 1000² before 2048², because scale 31.25 puts `log2_scale` at
   4.97 (inside the trained range) while 2048² is 6 (outside it). Needs `NUMITER=2e7` and
   `-windowsize 160000`.

**Do not re-open:** `--laplacian`, `--r-sp`, the ζ retarget, `single_error` as a feature,
or width 256. All are recorded as settled in HANDOFF with the measurements that closed them.
