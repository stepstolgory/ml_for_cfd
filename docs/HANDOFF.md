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

Branch `machine_learning`, head **`cbfcec7`** — not pushed. Everything below is committed.

The rewrite landed in `8bd9d5f`; the 2026-07-27 session added `7bc4f65` (track the
archer2 job scripts, ignore `*.pt`), `3425471` (robust selection metric, CV folds,
amplitude damping, replicate padding), `cd9420a` (`analyse_checkpoint.py`), `7b58ff9`
(these docs) and `cbfcec7` (the ARCHER2 job logs).

### The original problem

A 60-epoch ARCHER2 run (`machine_learning/model_out.txt`, job 14489066) plateaued at
`val_relL2 ≈ 0.70–0.76` while train loss fell 1.34 → 0.50. Since `relL2 = 1.0` is the
score for predicting zeros, the model was barely beating nothing.

**Diagnosis: the model was not mis-implemented.** Three separate root causes:
1. Receptive field was 29 pixels on domains up to 1024 wide, for a target whose spatial
   autocorrelation is ~1.0 (a globally determined mode).
2. The target was normalised by `rms(res)`, which is unknown at inference — so the
   trained model could never produce an actual corrected field, however good its loss.
3. Assorted: `batch_size=1`, InstanceNorm stripping the amplitude being predicted,
   wrong conditioning inputs, random split, no checkpointing.

   ~~445k params on 82 samples~~ was also on this list and was **wrong** — the model was
   underfit throughout. See "One earlier conclusion is falsified" below.

### What was changed in `8bd9d5f`

Superseded in part by the 2026-07-27 commits — see "Results so far" for what changed
after this table, including the reverted width cut.

| File | Change |
|---|---|
| `machine_learning/diagnose_residuals.py` | **New.** Per-grid learnability gate: magnitude vs float32 eps, plus spatial autocorrelation / HF energy. Recommends `--min-side`. |
| `machine_learning/cfd_resnet.py` | Rewritten. Dilated blocks (RF 29→257), no InstanceNorm, ~~width 64→32~~ (**reverted, see below**), two-head (shape + log-amplitude) target, standardised input + velocity + coordinate + fixed conditioning planes, size-grouped batching, lr 1e-4, cosine schedule, weight decay, grad clipping, checkpointing, per-grid metrics + field improvement ratio, `--loss` actually wired. |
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

All of the following was re-run from scratch on **2026-07-27** and reproduced exactly.

- `python smoke_test.py` — all four tests pass, numbers identical to the original run:
  ```
  [plumbing]        OK  field=(2,1,32,32) amp=(2,)
  [receptive-field] OK  257x257 (undilated equivalent would be 29x29)
  [overfit/fake]    ratio=2.00e-06
  [overfit/real]    grid=(128,128) ratio=1.83e-04 relL2=0.0572
  ```
  The real-data test is the architecture go/no-go and it passes decisively.
  Takes ~7 min on 8 WSL cores, mostly the 128² float64 overfit.

  Those figures are from **zero** padding. Since `--padding-mode` defaults to
  `replicate` the numbers moved, and moved the right way: at 64² the real-data overfit
  went `ratio=1.18e-04 relL2=0.0565` → `ratio=7.11e-05 relL2=0.0436`, a 23 % better fit
  on a single memorised sample from the padding change alone. Do not treat the block
  above as a regression baseline without matching `--padding-mode`.
- `python diagnose_residuals.py --dataset dataset_converged` — same `>= 64` verdict,
  85 of 102 pairs kept. Full per-grid medians:
  ```
    grid    n         rel      x eps  autocorr     hf  verdict
      32   17   5.996e-07        5.0   +0.9501  0.025  MIXED
      64   17   2.384e-06       20.0   +0.9864  0.008  LEARNABLE
     128   17   1.133e-05       95.1   +0.9985  0.000  LEARNABLE
     256   17   4.956e-05      415.7   +0.9997  0.000  LEARNABLE
     512   17   8.660e-05      726.4   +0.9999  0.000  LEARNABLE
    1024   17   3.090e-02   259239.3   +1.0000  0.000  LEARNABLE
  ```
  Note how steeply the residual grows past 512²: the 1024² median is ~360× the 512²
  one, not the ~4× that pure N²·eps scaling would predict. At 1024² the SP field is
  ~3% wrong in RMS, so those runs are not "converged with rounding error" — they are
  genuinely unconverged. That is the regime where a correction is worth having, and it
  is also why the amplitude head has 4+ orders of magnitude to span.
- **`cfd_resnet.py` main() now runs end to end** — this had never been exercised before,
  only its pieces. A 2-epoch dry run (`--min-side 64 --max-side 128`) completes cleanly
  and writes `best.pt`, `best.json` and `loss_curve.png` to `--out-dir`, so the
  checkpointing and plotting paths are confirmed, not just written.
- Dataset extracted and indexed: `data/datasets/dataset_converged`, 102 pairs, QC clean,
  `dataset_index.csv` written, 17 Re × 6 grid sizes.

---

## Results so far (2026-07-27)

Three ARCHER2 runs, all `--min-side 64`, 60 epochs, held-out Re = [0.0, 2.25, 2.75, 3.25].
`robust` is the selection metric (per-grid median, then equal weight per grid);
**below 1.0 the correction genuinely helps.**

| job | config | `robust` | + fitted shrink | `relL2` | `dAmp` |
|---|---|---|---|---|---|
| 14518655 | width 32, mse | 1.0582 | — | 0.8218 | 0.329 |
| **14519804** | **width 64, mse** | **0.8022** | **0.7542** (γ=0.70) | 0.6733 | 0.316 |
| 14519841 | width 64, `--loss both` | 0.9000 | 0.7594 (γ=0.50) | 0.7109 | 0.330 |

**Width 64 is the result.** First run below 1.0, and with the calibrated damping every
grid helps: `64:0.63  128:0.54  256:0.83  512:0.90  1024:0.87`. 195 s/epoch, 3.25 h.

**The amplitude damping earned its keep.** γ is fitted on *train* only and improved
*val* in both runs (0.8022 → 0.7542). No validation leakage, one parameter, free.

### One earlier conclusion is falsified

`model_fixes_explained.md` §3.9 lists the **64 → 32 channel cut** as a fix, on the
grounds that 445k parameters was too many for ~39 training fields. Reverting it (width
64 = 453k params) is the single largest improvement obtained so far. **Capacity was
never the problem** — the receptive field, the target normalisation and the batching
were, and those were bundled into the same commit, so the width cut got credit for their
gains. At 453k it is still *underfit* (train 0.517 vs val 0.584), so more capacity
remains a live option rather than an overfitting risk.

The transferable lesson is about the experiment, not the number: five changes shipped in
one commit cannot be attributed individually, and one of them was actively harmful.

### The physics loss was tested and rejected

`--loss both` (14519841) was worse than plain mse on **every** raw metric at identical
width. The physics residual applies only to the 5 irrotational (Re = −1) training pairs,
where ∇²ψ = 0 holds *exactly* — so failing there is the strongest available form of the
test, and it is why **dumping `zet` from the solver is not worth doing** (see "What is
NOT done" §4: the whole point of that solver change was to extend this term to Re ≥ 0).

One caveat before treating it as settled: epoch-1 `train_loss` was **270.99** for `both`
against 1.985 for `mse`, so at `--physics-weight 1.0` the physics term outweighs the data
term ~270×. The harm may be scaling rather than physics. If it is ever revisited, drop
the weight to ~1e-2 first — but nothing suggests this is where the remaining gains are.

### Where the remaining error is

`analyse_checkpoint.py --split both` on 14519804 (val, medians per grid):

```
             64      128      256      512     1024   ROBUST
actual     0.618    0.573    0.906    1.083    0.831    0.802
true amp   0.590    0.475    0.813    0.598    0.665    0.628   (was 0.845 at width 32)
true shape 0.340    0.266    0.508    0.821    0.687    0.524   (was 0.547 at width 32)
```

Width 64 bought a much better *shape* head (0.845 → 0.628) and almost nothing on the
amplitude head (0.547 → 0.524) — consistent with the log, where `relL2` fell sharply and
`dAmp` barely moved. The marginal value of fixing each head has therefore converged from
2.4:1 to **1.6:1** (shape +0.278, amplitude +0.174): they now matter almost equally, and
"fix the shape head" is no longer the single answer.

**256² is the standing anomaly**: val 0.813 against train 0.469 on `true amp`, the
largest generalisation gap of any grid, driven by one sample (Re = 2.25) that scores
1.362 no matter how much border is excluded.

### A boundary artefact, confirmed and kept in proportion

The prediction error carries step artefacts at a power-of-two ladder of offsets from the
domain edge, absent from the target:

```
prediction error, y-edges   512²: [1, 8, 16, 32, 64, 511]   peak 4.5x median gradient
true correction,  y-edges   512²: [391..396]                peak 1.4x  (no spikes)
```

That is each dilated layer (dilations `[1,2,4,8,16,32]`) injecting a step at `dilation`
pixels from the border. Zero padding was also simply the wrong constant: the input is
standardised per sample, so padding with 0 pads with the domain *mean*, while ψ at a
Dirichlet wall takes specific non-mean values. `--padding-mode` now defaults to
`replicate`; pass `zeros` to reproduce runs up to 14519841.

**But it is a secondary effect.** Excluding a border band and rescoring the shape head
gains 25–37% at 64²/128² but only 6–10% at 512²/1024² — the contaminated band is a fixed
*pixel* width, so it dominates small domains and barely touches the large ones, i.e. it
helps most where the model already does best.

> **Measurement note.** An earlier version of this analysis cited `high_freq_fraction`
> (10 000× the target at 1024²) as evidence for these blocks. It is not: that statistic
> measures energy above half-Nyquist, and the blocks sit at k ≈ 0.03, far below it. The
> HF number is a real but *separate* artefact. Measure the thing you are claiming.

---

## What is NOT done

1. **Cross-validation.** Every number above comes from one split, and `--cv-folds 5
   --fold 0..4` now exists precisely because that seed put Re = 3.25 on the 1024²
   amplitude branch boundary — the hardest draw available. Five folds at width 64 is
   ~16 h of queue and is what makes 0.754 quotable.
2. **Route A — near-stagnation SP snapshots.** Deliberately deferred; needs a solver
   change (periodic ψ dump in `F-SER/cfd_ser.f90`, recording the per-snapshot
   convergence `error`) plus a new sweep. The pairing question is *resolved on paper*:
   because the task is maximally-converged SP → maximally-converged DP, there is nothing
   to match — several near-stagnation SP snapshots all map to the one converged DP
   field, `target_i = ψ_dp_converged − ψ_sp^(k_i)`. Condition on the SP convergence error
   at each snapshot so the model knows how converged its input is.

   **Assessed 2026-07-27: worth doing, but not next.** The case for it got stronger, not
   weaker. The model cannot fit the amplitude at 512²/1024² *on training samples it has
   memorised access to* — 512² at Re = 0.5/0.75/1.0 gives dAmp +0.90/+0.80/+0.83, scoring
   7.17/5.51/6.04, and 1024² at Re = 3.0 gives +1.06 and 10.76. So (Re, scale) does not
   *determine* the answer: at 512² the amplitude jumps 1.7 decades between Re = 0.25 and
   0.5 and back by 1.25. No smooth function of the inputs can express that, and Route A
   makes convergence state an explicit continuous input — the missing variable.

   Three things to plan for: snapshots within one run are near-duplicates, so 30 dumps is
   nowhere near 30 independent samples; train/val **must** split on run key or it leaks;
   and it redefines the task from "correct a converged SP run" to "correct a partially
   converged one" — arguably the more useful claim, since that is the actual efficiency
   story, but a different experiment the write-up has to name.

   The sweep itself is cheap: the whole 102-pair regeneration is **0.88 h** of wall time
   on 4 nodes (1024² is 0.65 h of it; everything ≤ 256² is under 4 minutes combined). The
   cost is the Fortran change and re-plumbing the dataset builder, not the compute.
3. **Real-data smoke test at 512²/1024² has not been timed.** Default is `--max-grid 128`
   for that reason; larger is available but expect minutes to tens of minutes.
   (The *training* run at full size **has** now been timed — see below — so the walltime
   question this was standing in for is answered.)
4. **The physics loss is narrower than it looks — and has now been rejected.**
   `--loss physics|both` is wired, but the residual is masked to irrotational (Re = −1)
   runs only: the dataset stores ψ and never `zet`, so the vorticity term cannot be
   formed for Re ≥ 0. Extending it would require dumping `zet` from the solver.
   **Do not.** Job 14519841 ran it where it is exactly correct and it was worse on every
   metric — see "The physics loss was tested and rejected" above.

## Immediate next step

Two runs, in this order.

**1. Capacity + the padding fix** (~4.3 h). `--depth 8` cycles the dilations to
`[1,2,4,8,16,32,1,2]`, adding capacity while *keeping* the receptive field at 269, and
`PADDING=replicate` is now the default:

```bash
sbatch --export=ALL,DEPTH=8 archer2/correction_cpu.slurm
```

**Submitted as 14523085 and it did not finish** — see "Open threads" before resubmitting.

Judge it on `robust` against **0.8022**, and on the shape-alone score (`analyse_checkpoint.py
--split both`, the `true amp` row) against **0.628**. Note it changes *two* things at once
(depth and padding); if the result is ambiguous, `--export=ALL,PADDING=zeros,DEPTH=8`
separates them.

**2. Cross-validation** of whichever config wins (~16 h of queue, five jobs):

```bash
for f in 0 1 2 3 4; do sbatch --export=ALL,CV_FOLDS=5,FOLD=$f archer2/correction_cpu.slurm; done
```

### Syncing

**Run this yourself** — ARCHER2 requires keyboard-interactive auth (SSH key *and*
password), so it cannot be automated; `ssh -o BatchMode=yes` returns
`Permission denied (keyboard-interactive)`.

From `~/summer_internship`, inside WSL:

```bash
cd ~/summer_internship && rsync -avz --progress --exclude='__pycache__/' --exclude='*.pyc' --exclude='_cache/' --exclude='tutorial_data/' --exclude='runs/' --exclude='logs/' --exclude='*.pdf' machine_learning scripts docs smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/
```

Then:

```bash
cd /work/e609/e609/smikoyan/machine_learning && mkdir -p logs && checkScript archer2/correction_cpu.slurm && sbatch archer2/correction_cpu.slurm
```

Before `sbatch`, confirm on the login node that the **dataset is already there** — the
rsync above deliberately does not carry it:

```bash
ls /work/e609/e609/smikoyan/data/datasets/dataset_converged/dataset_index.csv
```

`config.py` resolves `DATA_DIR` as `<repo root>/data`, and on ARCHER2 the "repo root" is
`/work/e609/e609/smikoyan` (the parent of `machine_learning`). If that path is missing,
the job dies at `[data]` with a `FileNotFoundError` on the index CSV.

`scripts/` is **required**, not optional — `data.py` puts `../scripts` on `sys.path` and
imports `plotter.load_psi`. `_cache/` must be excluded: its keys are
`md5(abspath(psi_path))`, so locally-built entries are dead weight on ARCHER2, which has
its own valid cache. `*.pdf` is excluded because `docs/research.pdf` is 6.6 MB and is the
whole transfer — without it the payload is ~300 KB. No `--delete` — not worth risking
existing `runs/`/`logs/` for a transfer this small.

**Success criteria, in order:**
1. `val_relL2` clearly below 0.7 (the old plateau) and still falling.
2. **`val_improvement` < 1.0** on held-out Re — this is the headline metric,
   `‖(ψ_sp + correction) − ψ_dp‖ / ‖ψ_sp − ψ_dp‖`. Below 1.0 the correction genuinely
   helps; at or above it is making the field worse. Watch this, not relL2.
   **Read the per-grid line, not the mean** — see "Cost and the amplitude head" below.
3. Per-grid breakdown showing where the result comes from.

---

## Cost and the amplitude head (measured 2026-07-27)

### Walltime: 6 h is comfortable

One full epoch (`--min-side 64`, all five grid sizes, 65 train / 20 val) measured
locally in WSL:

```
[epoch 1/1] ... val_improvement=8.1530 lr=0.00e+00  277.9s
  Percent of CPU this job got: 378%
  Maximum resident set size:   5,579,696 kB  (5.6 GB)
  Elapsed (wall clock):        4:42.54       (277.9s epoch + ~60s startup)
```

278 s/epoch on **≈3.8 effective cores**. Even at 25 % parallel efficiency scaling to
ARCHER2's 128 cores that is ~35 s/epoch, and at a pessimistic 10 % it is ~90 s/epoch,
so 60 epochs lands between 35 min and 1.6 h against the 6 h limit. No need to raise
`--time`. Peak RSS 5.6 GB is nothing on a 256 GB standard node.

The ~60 s of startup is the `amp_stats` pre-pass in `main()`, which loads every training
pair serially before epoch 1. That assumes a warm `_cache/`. **On a cold cache it parses
the raw `.dat` text instead** — 65 pairs up to 1024², i.e. millions of lines through
`plotter.load_psi`. Run `python data.py` (which calls `prime_cache()`) once on the login
node if `_cache/` there is empty or stale.

### Why the amplitude head dominates *early* training

> Superseded in part — read "Where the remaining error is" above first. The arithmetic
> below is correct and still worth understanding, but the conclusion originally drawn
> from it ("the amplitude head is the bottleneck") was wrong. It was inferred from the
> `dAmp` column alone, comparing per-grid *means* against a per-sample threshold. Once
> both oracles were actually computed, the shape head turned out to carry 2.4× the
> marginal value at width 32. The section is kept because the failure mode is real early
> in training, and because the reasoning error is the transferable part: **one arm of a
> comparison does not establish a ranking.**

After a single epoch the per-grid improvement ratios are:

```
64:imp=28.513   128:imp=7.805   256:imp=2.120   512:imp=1.340   1024:imp=0.987
```

This is not a shape failure — `relL2` is ~1.0 everywhere at that point, i.e. the shape
head has learned nothing yet either. It is arithmetic. With a perfect shape head,
`res_hat = f·res_true` for a scalar `f` set entirely by the predicted amplitude, so

```
improvement = |f − 1|
```

exactly. **A perfect shape still scores ≥ 1.0 unless the amplitude is within a factor of
2 of the truth** (|Δlog₁₀| < 0.30). The amplitude the head must reproduce spans

```
train log10(rms_res/rms_sp): mean = −4.049   std = 1.351

  grid    mean ± std (n=13)
    64   −5.578 ± 0.240
   128   −4.883 ± 0.285
   256   −4.239 ± 0.303
   512   −3.717 ± 0.552
  1024   −1.829 ± 0.695
```

An untrained head predicts ≈ the global mean for everything, which over-applies the
correction by ~37× at 64² (→ imp ≈ 28, observed 28.5) and under-applies it by ~360× at
1024², making the correction ≈ 0 (→ imp ≈ 1.0, observed 0.987). Both match to two
figures, which is the confirmation that this is what the epoch-1 numbers mean.

**Getting the grid-size dependence right is not sufficient.** Substituting the perfect
shape *and* the per-grid train-mean amplitude — roughly what the `log2_scale`
conditioning plane makes trivially available — gives, on the held-out Re:

```
    64  0.438      256  0.822      1024  4.383
   128  0.698      512  1.225      mean over all 20 val pairs: 1.513
```

So the head has to resolve the **within-grid, Reynolds-number** variation as well, and
the per-grid σ it must beat is 0.24–0.70 in log₁₀ against a budget of 0.30.

### Two consequences, one of them now fixed in the code

1. **`val_improvement` is an arithmetic mean of ratios and one sample dominates it.**
   At 1024² the held-out `re=3.25` run has amplitude 10⁻³·⁰⁴ while its grid-mates sit at
   ~10⁻¹·², so the per-grid-mean predictor scores 15.4 on it. That single value drags
   the four-sample 1024² mean from ~0.72 to 4.38. `cfd_resnet.py` also *checkpointed* on
   this mean, so `best.pt` was being selected by whichever grid happened to be worst
   rather than by overall quality.

   **Fixed.** `evaluate()` now also returns `improvement_robust` — the median *within*
   each grid (an outlier cannot move a median), then equal weight *across* grids (so no
   stratum dominates) — and selection runs on that. The plain mean is still reported and
   still lands in `best.json`, so the number the write-up quotes is unchanged.

2. **The residual is bimodal in Re at 1024².** From `diagnose_residuals.py`: Re = −1
   (irrotational) and Re ≥ 3.0 sit at rel ≈ 8e-4–1e-3, while Re = 0–2.75 sit at
   1e-2–8.7e-2 — nearly two decades apart at the same grid size. Amplitude is a strongly
   non-monotonic function of Re, so a smooth conditioning map will not capture it. This
   is worth a paragraph in the write-up in its own right: it says the mid-Re runs are
   the ones where single precision actually stalls.

### What to watch in the log — and what the log cannot tell you

`dAmp` is printed per epoch and per grid in **log₁₀ units**, directly comparable to the
log₁₀(2) = 0.30 threshold below which a correction can help at all. `imp` is shown as
`mean/median`. Both are useful for watching a run *progress*.

**Do not use them to decide which head to fix.** That inference was made here and it was
wrong: the `dAmp` column looked amplitude-limited on 14518655, and computing both oracles
showed the shape head carried 2.4× the marginal value. The column compares per-grid
*means* against a per-sample threshold, and the two heads compound —

```
improvement ≈ sqrt((f − 1)² + f²·ε²)      f = amplitude factor, ε = shape error
```

— so the amplitude factor *multiplies* the shape error and neither term alone ranks them.
Run the measurement instead:

```bash
python analyse_checkpoint.py runs/<jobid>/best.pt --split both
```

That prints the improvement ratio recomputed with each head replaced by its oracle, and
the marginal value of fixing each. `--split both` additionally separates a fitting failure
(bad on train *and* val — wants capacity) from a generalisation failure (fine on train,
bad on val — where capacity makes it worse). Add `--plot` for the field-level view.

### Tried and rejected: conditioning on `single_error`

An earlier iteration of this project (the separate `ML/` pipeline, on `dataset_mixed_tol`)
found `single_error` — the SP solver's own reported final convergence error, already
carried in `dataset_index.csv` and already parsed into `data.Pair` — to be an *essential*
inference-time feature, on the grounds that residual magnitude is set by convergence
happenstance rather than being a smooth function of (Re, scale). `cfd_resnet.py` does not
use it: `CFDCorrectionDataset` builds `run_params = [re, scale]` only.

**Measured on `dataset_converged`, it does not transfer.** R² for predicting
log₁₀(rms_res/rms_sp) over the 85 pairs at grid ≥ 64:

```
  log2(grid) alone                 0.822
  log10(single_error) alone        0.343
  log2(grid) + log10(single_error) 0.824      <- +0.002
```

Within grid size, where the help is actually needed, it explains 11–40 % of the variance
**and the sign of the correlation flips**: −0.63, −0.59, −0.44, −0.33 at 64/128/256/512,
then **+0.34** at 1024². It also collapses to exactly `0.0` on the irrotational (Re = −1)
runs at 64–512, i.e. it is degenerate on the one physically distinct subset.

Decisively, it cannot separate the 1024² bimodality that dominates the metric. The four
low-amplitude runs there (Re = −1, 3.0, 3.25, 3.5, all near 10⁻³) report
`single_error` = 3.1e-7, 3.7e-5, 2.7e-5, 5.5e-5, which is indistinguishable from their
high-amplitude neighbours (Re = 0 → 3.4e-5, Re = 2.75 → 4.9e-5, both near 10⁻¹·²).

So the amplitude structure is *physical*, not a convergence artefact — 512² and 1024²
both split by Reynolds number into a well-converged branch and a stalled one. Whatever
lets the amplitude head resolve that, it is not this feature. Do not spend time re-adding
it; the earlier finding was true of a sweep with a 1e-6 SP tolerance where a quarter of
the SP runs failed to converge at all, which is a different regime.

None of this blocks the run — it is precisely the experiment that settles it.

---

## Open threads

- **`14523085_w64d8` (depth 8) is incomplete.** `best.json` is from **epoch 5**, there is
  no `shrink.json`, and the `.out` never came off ARCHER2. Epoch 5 reads `robust=1.179`,
  `relL2=1.082`, which is meaningless as a verdict — 14519804 was at ~4.1 by epoch 5 and
  finished at 0.802. Either it is still queued/running or it died early. Check
  `sacct -j 14523085 --format=JobID,Elapsed,State,ExitCode` and pull the log before
  resubmitting: at 600k params this is the first config to exceed the 5.6 GB peak RSS
  measured for width 32, so an OOM is worth ruling out.
- **An ablation with the small grids included**, to quantify the noise-floor effect for
  the write-up. A genuine finding, not just a bug fix. Cheap now that `--min-side` is a
  flag: rerun the winning config at `--min-side 0`.

---

## Environment gotchas (these cost real time)

> The paths below were re-verified on **2026-07-27** on the machine the work is
> currently on. An earlier revision of this file described a different machine
> (`~/projects/ml_in_cfd` on `Ubuntu-24.04`); if something here does not match what you
> see, re-check rather than trusting the note.

- **The repo lives in WSL.** `~/summer_internship` in the `Ubuntu` distro. From Windows:
  `\\wsl.localhost\Ubuntu\home\smikoyan\summer_internship`. There is only one distro
  registered (`wsl.exe -l -v` to confirm before assuming a name).
- **`data/` is a symlink to `~/cfd_data`.** The target sits outside the repo, so
  **Windows cannot follow it** — `\\wsl.localhost\...\summer_internship\data\datasets`
  reports "path does not exist" even though it is fine inside WSL. Anything touching
  `data/` must run inside WSL. (A naive recursive `grep` from Windows will also miss it
  entirely rather than erroring, which is worse.)
- **Git works from both sides here.** The "dubious ownership" failure noted previously
  does not occur on this machine; `git status` from the Windows path is fine. Still
  prefer WSL for consistency.
- **Calling into WSL from the Windows Bash tool** needs MSYS path conversion disabled,
  or `/home/...` gets rewritten to `C:/Program Files/Git/home/...`:
  ```bash
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash -c '...'
  ```
  Use `bash -c`, not `bash -lc`: the login shell re-runs the profile and eats shell
  variable assignments made in the command string. Prefer literal paths over variables,
  and use `<<PYEOF` heredocs rather than nested quotes for Python.
- **Python:** `.venv/bin/python` — **3.14.4**, numpy 2.3.5, pandas 2.3.3, torch
  2.12.1+cu130. Invoking it as `../.venv/bin/python` from `machine_learning/` prints two
  harmless `sys.prefix` RuntimeWarnings; they are cosmetic, not a broken venv. The
  Windows-side Pythons have no numpy/torch at all.
- **Do not confuse `.venv/` with `ML/.venv/`.** Both exist; the correction pipeline uses
  the repo-root `.venv`.
- **`*.slurm` is no longer blanket-ignored** (fixed in `7bc4f65`). `archer2/*.slurm` and
  `scripts/*.slurm` are now negated out of the rule and tracked, so new job scripts there
  no longer need `git add -f`. The old blanket rule is why `correction_cpu.slurm` once had
  to be hand-copied back off ARCHER2 mid-session.
- **`*.pt` is gitignored.** Checkpoints are ~1.8 MB each at width 64, one per run; they
  are reproducible from the code plus the job script. The `.out` logs *are* tracked, in
  `machine_learning/logs/` — which is where `--output=logs/%x-%j.out` puts them, relative
  to the submit directory. (`results/ML_out/` holds one older manual copy; two log
  locations now exist and are worth consolidating.)
- **ARCHER2:** account `e609`, `/work/e609/e609/smikoyan`, module `pytorch/2.9.1a0`, venv
  at `pyenvs/cfd-ml`. `/home` is not mounted on compute nodes. Submit from the
  `machine_learning` directory — `config.py` resolves paths relative to itself.
  The venv needs pandas + matplotlib; **not** seaborn or scikit-learn (`ml_plotter`
  imports seaborn lazily precisely so this path does not need it).

## Reading order for a new session

1. **"Results so far" above** — where the numbers currently stand and which two earlier
   conclusions were retracted. Read this before the older sections, several of which are
   marked superseded.
2. `docs/model_fixes_explained.md` — why each change was made, with the transferable rule
   behind it. §3.9 carries the retraction of the width cut.
3. `machine_learning/diagnose_residuals.py` — the learnability gate, and the reasoning it
   encodes.
4. `machine_learning/cfd_resnet.py` — module docstring explains the three deliberate
   departures from the reference paper (dilation, no normalisation, replicate padding).
   Then `evaluate()` for the metric definitions and `calibrate_shrink()` for the damping.
5. `machine_learning/analyse_checkpoint.py` — the shape-vs-amplitude decomposition. This
   is the tool that decides what to work on next; the per-epoch log cannot.
6. `machine_learning/archer2/correction_cpu.slurm` — header explains `MIN_SIDE`, the
   measured per-epoch costs, why `WIDTH` defaults to 64, and why not to set `LOSS=both`.

### Flags added 2026-07-27

| flag | default | what it does |
|---|---|---|
| `--padding-mode` | `replicate` | `zeros` reproduces runs up to 14519841 |
| `--cv-folds` / `--fold` | 0 / 0 | K disjoint, exhaustive folds over interior Re; overrides `--held-out-re` |
| `--amp-shrink` | `None` | damping γ. `None` fits it on train after training; `1.0` disables |

Environment overrides in the slurm script: `WIDTH DEPTH EPOCHS LR LOSS PADDING CV_FOLDS
FOLD MIN_SIDE`, e.g. `sbatch --export=ALL,DEPTH=8 archer2/correction_cpu.slurm`.
