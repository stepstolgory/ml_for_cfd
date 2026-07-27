# Handoff — CFD SP→DP correction ResNet

Context for continuing this work in a new session, possibly on a different machine.

---

## The project

`ml_in_cfd` builds a matched reduced-/double-precision CFD dataset and trains a model to
map a cheap single-precision (float32) solution to its double-precision counterpart —
i.e. predict the precision-induced error field.

- **Solver:** 2-D incompressible streamfunction–vorticity, Fortran, relaxed to steady
  state with Jacobi iteration. Box with a hole in the right wall and one in the floor.
  `F-SER/` (serial) and `F-MPI/` (MPI).
- **ML task:** input ψ_sp (single-precision streamfunction), target `res = ψ_dp − ψ_sp`.
- **Constraint from the user:** the model must stay a **ResNet** for now.
- **Reference paper:** Haridas et al. (2022), *Appl. Energy Combust. Sci.* 12, 100081 —
  same low-precision-correction idea, but for time-evolving chaotic turbulence. Theirs
  is *not* steady state; ours is, which makes supervised learning better posed here than
  it was for them (their §5/Fig. 6 report pure supervised learning failed for them).

## Where things stand

Branch `machine_learning`, commit **`8bd9d5f`** — not pushed. Everything below is
committed.

### The original problem

A 60-epoch ARCHER2 run (`machine_learning/model_out.txt`, job 14489066) plateaued at
`val_relL2 ≈ 0.70–0.76` while train loss fell 1.34 → 0.50. Since `relL2 = 1.0` is the
score for predicting zeros, the model was barely beating nothing.

**Diagnosis: the model was not mis-implemented.** Three separate root causes:
1. Receptive field was 29 pixels on domains up to 1024 wide, for a target whose spatial
   autocorrelation is ~1.0 (a globally determined mode).
2. The target was normalised by `rms(res)`, which is unknown at inference — so the
   trained model could never produce an actual corrected field, however good its loss.
3. Assorted: `batch_size=1`, InstanceNorm stripping the amplitude being predicted, 445k
   params on 82 samples, wrong conditioning inputs, random split, no checkpointing.

### What was changed (all in `8bd9d5f`)

| File | Change |
|---|---|
| `machine_learning/diagnose_residuals.py` | **New.** Per-grid learnability gate: magnitude vs float32 eps, plus spatial autocorrelation / HF energy. Recommends `--min-side`. |
| `machine_learning/cfd_resnet.py` | Rewritten. Dilated blocks (RF 29→257), no InstanceNorm, width 64→32, two-head (shape + log-amplitude) target, standardised input + velocity + coordinate + fixed conditioning planes, size-grouped batching, lr 1e-4, cosine schedule, weight decay, grad clipping, checkpointing, per-grid metrics + field improvement ratio, `--loss` actually wired. |
| `machine_learning/create_cfd_dataset.py` | `SizeGroupedBatchSampler`, `pick_held_out_re`, `split_pairs` accepting lists. |
| `machine_learning/config.py` | Dataset selectable via `CFD_DATASET` / `set_dataset()`, `describe_dataset()` for logging. |
| `machine_learning/data.py` | `load_index` resolves the path at call time so the dataset override works. |
| `machine_learning/smoke_test.py` | Now overfits the **real** SP→residual target using the **real** architecture. |
| `machine_learning/archer2/correction_cpu.slurm` | Updated; force-added (see gotchas). |
| `scripts/plotter.py` | Removed an unused `odfpy` import sitting on every job's import path. |
| `docs/model_fixes_explained.md` | Full reasoning behind each change, written to be transferable. |

### Key empirical findings

**The learnability cutoff depends on the sweep settings, not the problem.**

```
                dataset_5e6 (tol 5e-6)     dataset_converged (tol 1e-8, window mode)
32²  rel        1.16e-07 (1.0 eps)          6.1e-07 – 2.8e-06 (5–24 eps)
32²  autocorr      -0.07 (white noise)           +0.95 to +0.98 (smooth)
64²  autocorr      +0.05 (white noise)           +0.99
128² autocorr        --                          +0.999
```

`dataset_converged` uses a 1e-8 tolerance, which is *below* float32 eps, so SP runs can
never satisfy the point-mode check; window mode lets them stagnate at every resolution.
The residual is therefore a genuine solution error everywhere, scaling as ≈N²·eps
(24 → 89 → 351 eps across 32² → 64² → 128²).

**`diagnose_residuals.py` on `dataset_converged` recommends `--min-side 64`** — 32² is
dropped on signal-to-noise grounds (magnitude test), not because it is unlearnable
(structure test passes). Keeps 85 of 102 pairs. This is set in the slurm script as
`MIN_SIDE=64`.

### Verified working

- `python diagnose_residuals.py` — ran, gave the `>= 64` recommendation.
- `python smoke_test.py` — all four tests pass:
  ```
  [plumbing]        OK  field=(2,1,32,32) amp=(2,)
  [receptive-field] OK  257x257
  [overfit/fake]    ratio=2.00e-06
  [overfit/real]    grid=(128,128) ratio=1.83e-04 relL2=0.0572
  ```
  The real-data test is the architecture go/no-go and it passes decisively.
- Dataset extracted and indexed: `data/datasets/dataset_converged`, 102 pairs, QC clean,
  `dataset_index.csv` written, 17 Re × 6 grid sizes.

---

## What is NOT done

1. **No ARCHER2 run with the new code yet.** The rsync has not been performed.
2. **Route A — near-stagnation SP snapshots.** Deliberately deferred; needs a solver
   change (periodic ψ dump in `F-SER/cfd_ser.f90`, recording the per-snapshot
   convergence `error`) plus a new sweep. The pairing question is *resolved on paper*:
   because the task is maximally-converged SP → maximally-converged DP, there is nothing
   to match — several near-stagnation SP snapshots all map to the one converged DP
   field, `target_i = ψ_dp_converged − ψ_sp^(k_i)`. Condition on the SP convergence error
   at each snapshot so the model knows how converged its input is.
3. **Real-data smoke test at 512²/1024² has not been timed.** Default is `--max-grid 128`
   for that reason; larger is available but expect minutes to tens of minutes.
4. **The physics loss is narrower than it looks.** `--loss physics|both` is wired, but the
   residual is masked to irrotational (Re = −1) runs only: the dataset stores ψ and never
   `zet`, so the vorticity term cannot be formed for Re ≥ 0. Extending it requires
   dumping `zet` from the solver.

## Immediate next step

Sync to ARCHER2 and submit. From the `ml_in_cfd` folder:

```bash
rsync -avz --progress --exclude='__pycache__/' --exclude='*.pyc' --exclude='_cache/' --exclude='tutorial_data/' --exclude='runs/' --exclude='logs/' machine_learning scripts docs smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/
```

Then:

```bash
cd /work/e609/e609/smikoyan/machine_learning && mkdir -p logs && sbatch archer2/correction_cpu.slurm
```

`scripts/` is **required**, not optional — `data.py` puts `../scripts` on `sys.path` and
imports `plotter.load_psi`. `_cache/` must be excluded: its keys are
`md5(abspath(psi_path))`, so locally-built entries are dead weight on ARCHER2, which has
its own valid cache. No `--delete` — not worth risking existing `runs/`/`logs/` for a
~292 KB transfer.

**Success criteria, in order:**
1. `val_relL2` clearly below 0.7 (the old plateau) and still falling.
2. **`val_improvement` < 1.0** on held-out Re — this is the headline metric,
   `‖(ψ_sp + correction) − ψ_dp‖ / ‖ψ_sp − ψ_dp‖`. Below 1.0 the correction genuinely
   helps; at or above it is making the field worse. Watch this, not relL2.
3. Per-grid breakdown showing where the result comes from.

Then: an ablation with the small grids included, to quantify the noise-floor effect for
the write-up. That is a genuine finding, not just a bug fix.

---

## Environment gotchas (these cost real time)

- **The repo lives in WSL.** `~/projects/ml_in_cfd` in `Ubuntu-24.04`. From Windows:
  `\\wsl.localhost\Ubuntu-24.04\home\smikoyan\projects\ml_in_cfd`.
- **`data/` is a symlink to `~/projects/data/ml_in_cfd`** — *not* `~/cfd_data`. It is
  **unreadable from Windows** (every access returns an I/O error, and a naive `grep`
  across the repo will hang on it). Anything touching `data/` must run inside WSL.
- **Git fails from the Windows side** with "dubious ownership". Run git through WSL.
- **Calling into WSL from the Windows Bash tool** needs MSYS path conversion disabled,
  or `/home/...` gets rewritten to `C:/Program Files/Git/home/...`:
  ```bash
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -lc '...'
  ```
  Shell variable assignments inside that string can be mangled; prefer literal paths or
  a heredoc. Avoid nested quotes — use `<<PYEOF` heredocs for Python.
- **Python:** `.venv/bin/python` (3.12; numpy 2.3.5, pandas 2.3.3, torch). The Windows-side
  Pythons have no numpy/torch at all.
- **`*.slurm` is gitignored** (`.gitignore:28`). Both slurm scripts were force-added in
  `8bd9d5f`; anything new under `archer2/` needs `git add -f`. This ignore rule is why
  `correction_cpu.slurm` had to be hand-copied back off ARCHER2 mid-session — consider
  narrowing the rule.
- **ARCHER2:** account `e609`, `/work/e609/e609/smikoyan`, module `pytorch/2.9.1a0`, venv
  at `pyenvs/cfd-ml`. `/home` is not mounted on compute nodes. Submit from the
  `machine_learning` directory — `config.py` resolves paths relative to itself.
  The venv needs pandas + matplotlib; **not** seaborn or scikit-learn (`ml_plotter`
  imports seaborn lazily precisely so this path does not need it).

## Reading order for a new session

1. `docs/model_fixes_explained.md` — why each change was made, with the transferable rule
   behind it. Start here.
2. `machine_learning/diagnose_residuals.py` — the gate, and the reasoning it encodes.
3. `machine_learning/cfd_resnet.py` — module docstring explains the three deliberate
   departures from the reference paper.
4. `machine_learning/archer2/correction_cpu.slurm` — header explains the `MIN_SIDE`
   choice and what to watch in the output.
