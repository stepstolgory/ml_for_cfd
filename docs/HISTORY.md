# Historical record — CFD SP→DP correction ResNet

The reasoning behind conclusions that have since been settled, superseded or retracted.
Split out of `docs/HANDOFF.md` on 2026-07-30, which had reached 1732 lines with the live
state and the archaeology interleaved.

**Nothing here is current.** For what is true now, what to run next, and how to run it,
read `docs/HANDOFF.md`. This file exists for two reasons: several conclusions in it were
*wrong* in instructive ways, and the numbers quoted are attached to datasets that have
since been retired, so anyone re-deriving them needs to know which sweep they came from.

Three things to hold in mind while reading:

- **Absolute numbers from `dataset_converged` are not quotable.** Its DP reference never
  converged at ≥512²; at 1024² it sat 3.7× further from truth than the SP→DP gap it was
  supposed to define. Four completed training runs used it.
- **Every run-to-run comparison here is inside the measurement noise.** Cross-validation
  later put the fold-to-fold spread at 0.21–0.25, so nothing below ~0.43 was ever
  resolvable on a single split. See §3.13 of `model_fixes_explained.md`.
- **The mechanism arguments still stand.** What is retracted is the claim that one
  configuration *beat* another, not the physics that motivated the change.

---

## The convergence bugs (2026-07-28 → 29) — both fixed and merged

Two independent defects in how the sweeps were generated, found a day apart. Together
they invalidated the absolute numbers of every training run before `14545701`. The fix
produced `dataset_spdpconv`, which is what everything current is trained on.

### The repair is proved, not inferred

The control run (Re = 1.0, early exit disabled, 3M iterations) settles it directly:

```
||new - control|| / ||control||  =  8.63e-06   ws=40000 @1.28M iters == no-early-exit @3M
||old - control|| / ||control||  =  8.17e-02   the ws=10000 run was 8% adrift

distance from DP:   old 7.69e-02    new 1.44e-03    control 1.44e-03
```

The old "correction" of 7.7e-2 was almost entirely the SP run unfinished, not a
precision effect. True SP stagnation error at Re = 1.0 is **53× smaller**.

Iteration counts behaved as predicted: the 5 early stoppers ran **2.6–4.9×** longer,
the 12 late stoppers **1.04–1.82×** — that group was a free control and it held. The
irrotational run now reports final error **exactly 0.000** (no vorticity, so float32
reaches a true fixed point where ψ stops changing).

Merge verification: 17 SP fields replaced (all 1024², all 17 Re), 17 metadata rows
replaced, 0 appended, 85 SP fields and **0 DP fields** byte-identical.

### The conditioning-feature question is settled: do NOT add single_iters

```
                        dpconv     spdpconv
log2(grid) alone         0.822       0.916
+ log10(single_iters)    0.896       0.917
                        (+0.073)    (+0.001)
within-grid corr @1024²   -0.94       +0.39
```

It was worth +0.073 R² *purely because it encoded the stopping bug*. With the bug
fixed its value collapses to +0.001 — and the real signal gets cleaner (0.822 →
0.916). `single_error` still adds +0.025, unchanged and marginal; its old caveats
(exactly 0.0 on 4 runs, sign flips within grid) still stand.

> **Rule:** a feature that predicts the target may be measuring a defect in how the
> target was produced. Fixing the defect is the test — here it destroyed the feature
> and improved the signal at the same time.

### What the re-sweep confirmed

| check | result |
|---|---|
| SP fields unchanged | **102/102 identical** — a genuinely controlled single-variable change |
| DP fields moved | **102/102**; every 1024² DP run now reaches 1e-11 in 1.74M–2.18M iterations (was 300k–1100k) |
| Iteration cap | no run hit the 8e6 cap |
| DP vs truth | ‖∇²ψ_dp‖ is 24 000×–276 000× below ‖∇²ψ_sp‖ on the irrotational runs, so ψ_dp is now a sound stand-in for truth |
| `--min-side` | **unchanged at 64** — the training config does not need to change |

The N²·eps law now holds uniformly, instead of 1024² breaking it with a 360× jump.
Re-measured on `dataset_spdpconv` (`diagnose_residuals.py`, medians, 2026-07-29 late):

```
  grid    32      64     128     256     512    1024
  x eps  5.0    20.0    95.1   458.2  1928.4  5458.6
  ratio        x4.0    x4.8    x4.8    x4.2    x2.8
```

`--min-side 64` is unchanged, 85 of 102 pairs kept, 32² still the only MIXED grid.
(An earlier version of this file put 1024² at 8114 eps; that is the Re = 0.75 run, not
the median. The last rung of the ladder is 2.8× rather than 4×, i.e. growth flattens
slightly at the top — the opposite direction from the old anomaly and not a concern.)

**The amplitude correlation flipped from the reference to the input**, which is the
result that resolves the retraction:

```
                          dataset_converged    dataset_dpconv
corr(log rel, DP iters)         -0.84              +0.16
corr(log rel, SP iters)         -0.12              -0.905
```

The target is no longer encoding where the reference stopped. Re-run the width
32/64/depth 8 comparison on this data — the amplitude head should look very
different.

### The SP scale-32 problem (found 2026-07-29)

Window mode stops once the rolling average falls below ~`tolerance/(windowsize·(1−ρ))`,
and with `1−ρ ~ π²/(2N²)` that threshold grows as N². Once it exceeds the float32
update floor (~eps = 1.19e-7) the test fires while the error is still *decaying*
rather than when it has plateaued. Margin (floor ÷ threshold) at tolerance 1e-8,
windowsize 10000:

```
  32²  575x     256²   9.0x     1024²  0.56x   <- fires on the decay curve
  64²  144x     512²   2.2x     2048²  0.14x   <- fires on the decay curve
 128²   36x
```

1024² is the first grid below 1, and that is exactly where the symptom is. Up to 512²
the SP iteration count varies at most 1.9× and does not predict the error; at 1024² it
varies 4.9× and correlates −0.90. Five runs (Re = 0.5, 1.0, 1.5, 2.5, 3.7) stopped at
250k–430k iterations against 660k–1220k for the rest and sit ~100× further from the
reference. That ratio matches the Jacobi decay curve (109× observed, 26× predicted from
ρ^Δ), not the flat profile a genuine arithmetic floor would give.

The model is validated against the data: it predicts final errors of 5.31e-8 at 512²
and 2.13e-7 at 1024², against **3.86e-8 and 1.96e-7 recorded** in `inputs.dat`.

**Consequence for feature choice: do NOT add `single_error` or `single_iters` yet.**
The −0.905 correlation is strong precisely because it tracks the stopping heuristic.
Conditioning on it would teach the model to predict the convergence checker — the same
mistake as the DP one, moved one level down. (For the record `single_iters` is the
stronger of the two: R² +0.074 vs +0.024 over `log2(grid)` alone, within-grid
correlation −0.94 vs −0.67 at 1024²; and `single_error` is exactly 0.0 on 4 runs.)
Re-measure after the repair sweep lands; if the amplitude becomes a smooth function of
(Re, scale), neither is needed.

### Original 2026-07-28 finding (kept for the reasoning — now fixed)

**The double-precision field the model is trained to reproduce is not a converged steady
state at ≥512², and at 1024² it sits 3.7× further from the true solution than the SP→DP
gap it is supposed to define.** Every one of those runs reported `converged=T`.

Measured on the irrotational runs, where the converged solution is harmonic so
`∇²ψ` is an exact absolute measure of distance from steady state:

| grid | ‖ψ_dp − ψ_true‖ | ‖ψ_dp − ψ_sp‖ | ratio |
|---|---|---|---|
| 128² | 1.21e-05 | 4.58e-02 | 0.0003 |
| 256² | 3.50e-02 | 6.87e-01 | 0.05 |
| 512² | 3.91e+00 | 8.00e+00 | 0.49 |
| **1024²** | **2.24e+02** | **6.05e+01** | **3.70** |

Cause: both precisions used window mode, which tests whether the *update* has plateaued,
not whether the solution is accurate. The update norm understates the true error by
~`1/(1−ρ)` ~ `2N²/π²`, so a criterion that looks uniform across the sweep is ~10⁴ times
too loose at 1024².

### What this invalidates

**The amplitude bimodality — the thing that has driven the last several rounds of model
work — is largely an artefact of where each DP run stopped.** At 1024² the target
amplitude correlates **−0.84** with DP iteration count and only **−0.12** with SP
iteration count; at 512² it correlates **+0.93** with the DP final error. The two
"branches" are exactly the split between DP runs that reached ~800k–1100k iterations
(`amp ≈ −3.0`) and those that stopped at ~300k–400k (`amp ≈ −1.2`).

That is not a physical property of the flow, and it was never learnable: nothing
computable from ψ_sp can reveal where the reference stopped. It also explains why
`single_error` added only +0.002 R² — that measures the *SP* run, and the amplitude is
driven by *DP*.

So every number in "Results so far" below was measured against a target that is partly
noise at the two largest grids. The model work is not wasted — the metric structure, the
decomposition tooling and the shape-head improvements all stand — but **no headline number
from before 2026-07-28 should be quoted**, and the amplitude head has been being blamed
for failing to fit something unfittable.

### The fix, and its status

`819ef44` splits the convergence test by precision: single stays on window (it cannot
satisfy a point test below float32 eps — detecting that plateau *is* the physical effect),
double moves to point mode at 1e-11. Verified end to end: a 256² DP run under the old rule
stops at error 3.890e-9, reproducing the `3.890e-09` recorded for 256² in
`dataset_index.csv` exactly, and gives contamination 0.0510 against the 0.05 measured from
the dataset; the same case under the new rule reaches 9.999e-12 in 1.53× the iterations,
for a ratio of **0.0001**. At 1024² the reduction is ~2×10⁴.

~~**The sweep has not been re-run yet.** That is the immediate next step and everything
else is downstream of it.~~ — **done 2026-07-29**; the re-sweep ran, was verified, and
then exposed the separate SP window-mode problem above. Both are now merged into
`dataset_spdpconv`.

## The original diagnosis (2026-07-27)

Why the model was not learning at all, and what was changed in response. The reasoning
here is the subject of `docs/model_fixes_explained.md`, which is the better read — this
is the project-specific record of what was found and when.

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

Commit `8bd9d5f` rewrote `cfd_resnet.py` around the diagnosis above: dilated blocks
(RF 29→257), InstanceNorm removed, the two-head shape + log-amplitude target,
standardised input with velocity / coordinate / conditioning planes, size-grouped
batching, cosine schedule, checkpointing, per-grid metrics and the improvement ratio. It
also added `diagnose_residuals.py` (the learnability gate) and made the dataset
selectable via `CFD_DATASET`.

**The per-file table that used to sit here has been removed** — `git show 8bd9d5f --stat`
is the authoritative version and cannot drift, and `docs/model_fixes_explained.md` §3
carries the reasoning per change, which is the part worth reading. One item from it
matters and is recorded elsewhere in full: the width 64→32 cut was **wrong** and has been
reverted twice over (§0 and §3.15 there).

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
- `python diagnose_residuals.py` — `>= 64` verdict, unchanged across every dataset
  generated so far. 32² is dropped on signal-to-noise, not structure.
- **`cfd_resnet.py` main() runs end to end**, writing `best.pt`, `best.json` and
  `loss_curve.png`. (The per-grid `diagnose_residuals` table for the retired
  `dataset_converged` was removed in the 2026-07-30 cleanup — it recorded a defective
  sweep, and its headline oddity, a 1024² residual 360× the 512² one instead of ~4×, is
  explained in the section immediately below.)

## Results so far (2026-07-27)

> **All of these were measured against the compromised DP reference** — see "READ THIS
> FIRST". They are internally consistent and the *relative* comparisons between runs are
> still informative, but the absolute numbers are contaminated at 512²/1024² and must be
> re-measured after the re-sweep before being quoted anywhere.

Four ARCHER2 runs, all `--min-side 64`, 60 epochs, held-out Re = [0.0, 2.25, 2.75, 3.25].
`robust` is the selection metric (per-grid median, then equal weight per grid);
**below 1.0 the correction genuinely helps.**

| job | config | `robust` | + fitted shrink | `relL2` | `dAmp` |
|---|---|---|---|---|---|
| 14518655 | width 32, mse, zeros pad | 1.0582 | — | 0.8218 | 0.329 |
| **14519804** | **width 64, mse, zeros pad** | **0.8022** | **0.7542** (γ=0.70) | 0.6733 | 0.316 |
| 14519841 | width 64, `--loss both` | 0.9000 | 0.7594 (γ=0.50) | 0.7109 | 0.330 |
| 14523085 | width 64, **depth 8**, replicate pad | 0.8215 | 0.8215 (γ=**1.00**) | **0.6415** | **0.307** |

**Width 64 is the result.** First run below 1.0, and with the calibrated damping every
grid helps: `64:0.63  128:0.54  256:0.83  512:0.90  1024:0.87`. 195 s/epoch, 3.25 h.

**The amplitude damping earned its keep.** γ is fitted on *train* only and improved
*val* in both runs where it fired (0.8022 → 0.7542). No validation leakage, one parameter,
free — and on the depth-8 run it correctly declined to fire at all.

**Depth 8 redistributed rather than improved, and changed two variables at once.** It wins
on `relL2`, `dAmp`, the plain mean (1.240 vs 1.461) and needs no damping, but loses the
equal-weighted headline. Per-grid it fixed the worst grid and regressed the coarse ones:

```
imp_med    64      128     256     512     1024
d6       0.618   0.573   0.906   1.083   0.831
d8       0.771   0.804   0.947   0.772   0.814
```

512² went 1.083 → 0.772 with `dAmp` 0.409 → 0.293, inside the log₁₀(2) budget for the
first time. The decomposition says its *shape* head is better and generalises better
(train 0.540 → val 0.590, against d6's 0.563 → 0.628) while its *amplitude* head overfits
(0.431 → 0.531 against 0.474 → 0.524). It moved depth and padding together, so none of
that is attributable — the separator run (`PADDING=zeros,DEPTH=8`) was never done and is
now moot until after the re-sweep.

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

### Why the amplitude head dominates *early* training (the arithmetic, which is timeless)

The mechanism below is exact and worth understanding. The *conclusion* originally drawn
from it — "the amplitude head is the bottleneck" — was **wrong**, inferred from the `dAmp`
column alone by comparing per-grid means against a per-sample threshold. Once both oracles
were computed the shape head carried 2.4× the marginal value. The transferable error is
**one arm of a comparison does not establish a ranking** (§3.12 of
`model_fixes_explained.md`).

With a perfect shape head, `res_hat = f·res_true` for a scalar `f` set entirely by the
predicted amplitude, so `improvement = |f − 1|` exactly. **A perfect shape still scores
≥ 1.0 unless the amplitude is within a factor of 2 of the truth** (|Δlog₁₀| < 0.30 — this
is where the log₁₀(2) budget quoted everywhere else comes from).

That explains the epoch-1 pattern, where `relL2 ≈ 1.0` everywhere so the shape head has
learned nothing either: an untrained amplitude head predicts roughly the global mean for
every sample, which over-applies the correction at the small grids and under-applies it at
the large ones. On the original run the predicted ratios matched the observed epoch-1
improvements (28.5 at 64², 0.987 at 1024²) to two figures, which is the confirmation that
this is what those numbers mean.

Getting the grid-size dependence right is **not** sufficient: an oracle using the perfect
shape plus the per-grid mean amplitude — roughly what the `log2_scale` conditioning plane
makes trivially available — still scored 1.513 over the validation set. The head has to
resolve the within-grid, Reynolds-number variation too.

> **The per-grid amplitude tables that used to sit here were measured on
> `dataset_converged` and have been removed.** They are misleading now: that sweep's
> amplitude spread was inflated by the DP stopping artefact (`std` 1.351 against **0.909**
> on `dataset_spdpconv`, and σ at 1024² of 0.695 against 0.262). Re-derive with
> `diagnostics/amp_bound.py` if the numbers are needed. The arithmetic above does not
> depend on them.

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

2. ~~**The residual is bimodal in Re at 1024².**~~ **RETRACTED 2026-07-28 — this was a
   DP artefact, not physics.** The observation is real: Re = −1 and Re ≥ 3.0 sit at
   rel ≈ 8e-4–1e-3 while Re = 0–2.75 sit at 1e-2–8.7e-2. The interpretation ("mid-Re runs
   are where single precision actually stalls", worth a paragraph in the write-up) was
   wrong. The split tracks **DP iteration count** (corr −0.84), not SP behaviour
   (corr −0.12). The two branches are the DP runs that reached ~800k–1100k iterations
   versus those that stopped at ~300k–400k. See the top of this file.

   **What is there instead, measured on `dataset_spdpconv` (2026-07-29 late).** At 1024²
   the residual is a smooth, single-peaked function of Re:

   ```
   Re     0.00  0.25  0.50  0.75  1.00  1.25  1.50  1.75  2.00
   rel/1e-4  3.6   4.1   6.5   9.7  14.4  16.1  13.9  11.3   8.7
   Re     2.25  2.50  2.75  3.00  3.25  3.50  3.70   |  -1 (irrot)
   rel/1e-4  6.9   5.7   4.9   4.4   4.2   4.1   4.0   |  28.3
   ```

   Total spread **4.5×** across Re (against ~250× before), monotone up to a peak at
   Re = 1.25 and monotone down after it, with the irrotational sentinel sitting apart as
   it should. At 512² the "1.7-decade jump between Re = 0.25 and 0.5" is likewise gone
   (2.566e-4 → 2.591e-4, a 1 % step).

   This is the best news in the dataset for the amplitude head: it has to represent a
   smooth unimodal curve in Re, which two conditioning planes can express, rather than a
   near-discontinuity that no smooth function of (Re, scale) could. It is also a real
   physical result to report — single precision stalls worst at *intermediate* Re, and
   the peak is resolved rather than being an artefact of where a solver stopped.

   The transferable part: a bimodal distribution in a target variable is a claim about
   the *data-generating process*, and the reference side of a paired dataset is part of
   that process. Check both sides before attributing structure to the physics.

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

~~So the amplitude structure is *physical*, not a convergence artefact.~~ **The measurement
stands; that conclusion was exactly backwards.** It *is* a convergence artefact — just of
the **DP** run, not the SP one. Which is why `single_error` could never have helped: it
records the SP solver's final update norm, and the amplitude is set by where **DP**
stopped (corr −0.84 with DP iterations, −0.12 with SP iterations). The feature was
measuring the wrong side of the pair.

Do not re-add `single_error` on the strength of the earlier `ML/` result — that was a
sweep with a 1e-6 SP tolerance where a quarter of the SP runs failed to converge, a
genuinely different regime. But **do re-run this whole analysis after the re-sweep**: with
a converged reference, the amplitude should become a much smoother function of (Re, scale),
and a convergence-state feature may stop being needed at all.

> **Rule:** when a feature that "should" work does not, check whether it describes the
> same object as the target. Here the target turned out to be a property of the reference
> and the feature a property of the input — two different runs.

---

## Four silent drifts between this repo and the ARCHER2 build

Found in one afternoon, all in the sweep path, none detectable from the dataset
afterwards. Worth reading as a group, because the pattern matters more than any one of
them: **the code that produced the data was not the code in the repo, and nothing checked.**

| what | repo said | dataset says | consequence |
|---|---|---|---|
| `TOLS` | 1e-7 | 1e-8 (every row of `inputs.dat`) | the "below float32 eps" argument and the `--min-side` gate both collapse at 1e-7 |
| `windowsize` | 100 (every commit) | 10000 (recovered from the recorded errors) | sets where every run stops |
| `v_infill` | solver default 2.0 | 1.0 (every row) | **changes the flow** — it sets the boundary streamfunction |
| convergence mode | one mode for both precisions | — | the DP reference was never converged; see the top of this file |

The `v_infill` one is the sharpest: the sweep script never passed `-v`, and the solver has
defaulted to `2.0d0` since the flag was introduced (`36f193a`, before the sweep). Running
the tracked script with the tracked solver would have produced a *different flow* while
looking entirely normal.

All four are fixed in `819ef44` and the previous commit. Three defences are now in place:

- Every value the sweep depends on is set explicitly in `scripts/submit_archer2.slurm`,
  including ones that merely restate a default.
- `run_conditions.txt` records `convmodes`, `windowsize`, `v_infill`, the git commit and
  whether the tree was dirty.
- The rsync command above carries `F-MPI`/`F-SER`.

> **Rule for this project:** a parameter that changes the data must be recorded *in the
> data*. `inputs.dat` is what caught three of these, because the solver writes it per run.
> Anything the solver does not write is a value you are trusting on faith.

