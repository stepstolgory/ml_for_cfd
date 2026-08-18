# Historical record — CFD SP→DP correction ResNet

The reasoning behind conclusions that have since been settled, superseded or retracted.
Split out of `docs/HANDOFF.md` on 2026-07-30, which had reached 1732 lines with the live
state and the archaeology interleaved, and again later the same day once the result arc of
14545701 / 14550702 / 14551869 / 14551943 was finished and read.

**The standing rule this file exists to enforce:** when work is done, its narrative moves
here and `HANDOFF.md` keeps only the conclusion and the next instruction. Do not strike
things through in place. A file that records both what is true and how it came to be true
stops being readable as instructions.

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

## Six silent drifts between this repo and the ARCHER2 build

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

### A fifth and a sixth, both on 2026-07-30, and the defences did not catch either

**Fifth: `windowsize` again — the fix existed and was never applied to the main sweep.**
`d075c0b` made `-windowsize` a runtime argument precisely because a build-time value is
invisible in the data, and wired it into `scripts/submit_archer2_sp32.slurm` to repair
the 1024² SP runs. **`scripts/submit_archer2.slurm` was never updated.** So
`dataset_snap4` ran every grid at the compile-time default and reproduced the original
defect exactly: Re = 0.5, 1.0, 1.5, 2.5, 3.7 stopping at 250k–430k iterations against
660k–1220k for the other twelve — the same five Reynolds numbers, the same range.

Worse, the second defence *appeared* to hold. `run_conditions.txt` did record a
windowsize — as the hardcoded literal `echo "windowsize : 10000"`, not the value passed.
It would have printed 10000 whatever the solver did.

> **Rule:** recording a parameter is only a defence if the recorded value is *derived
> from what was used*. A literal in a print statement is a comment wearing a
> measurement's clothes. Print the variable, and if there is no variable, that is the
> bug.

> **Rule:** when a fix is applied to one call site, grep for the others the same day.
> This one sat one directory away from where it was needed for two days, and the
> sweep it protected was the one that mattered most.

**Sixth: half a commit reached the cluster.** `58a8463` added `--laplacian` to both
`machine_learning/cfd_resnet.py` and `machine_learning/archer2/correction_cv_gpu.slurm`.
Only the Python half was rsynced, because `machine_learning/` and `machine_learning_gpu/`
are separate destinations needing separate commands. Job 14562431 was submitted with
`--export=ALL,…,LAPLACIAN=1`, the old script had no code reading that variable, and it
was silently ignored — Slurm exports it, bash ignores an unreferenced variable, and
nothing can error. Five GPU hours produced a run that was not the experiment requested.

It *was* caught, in minutes, and by a defence added in the same commit: `[config]` prints
`laplacian=False in_ch=8`, and the `[cv]` banner lacks the `laplacian=` field entirely.
That commit's message says the print exists "so a checkpoint being re-analysed under the
wrong model is visible rather than silent". It caught the run instead of the re-analysis.

> **Rule:** log every knob, and treat a *missing field* as a distinct alarm from a wrong
> value. A wrong value means someone chose badly; a missing field means the code that
> ran is not the code you have. Nothing else in this incident was detectable.


---

## The result arc of 2026-07-29 / 30 — how the current numbers were arrived at

Moved out of `docs/HANDOFF.md` on 2026-07-30. These jobs are all read, their conclusions
are folded into HANDOFF's "Where things stand", and the narrative below is kept only for
the reasoning, the retractions, and the caveats attached to each number.

### The baseline — job 14545701

`PADDING=zeros`, width 64, depth 6, 60 epochs on `dataset_spdpconv`. The first run on a
sound dataset; every earlier completed run (14518655, 14519804, 14519841, 14523085) used
`dataset_converged`, whose DP reference was never converged. **Its numbers are one draw
and are not quotable** — cross-validation superseded them.

```
robust 0.7749 (selected, epoch 45)    plateau 0.8470 +- 0.0065 (last 10 epochs)
mean   0.8058                          dAmp 0.190          gamma 1.00
per grid   64: 0.70   128: 0.74   256: 1.04   512: 0.46   1024: 0.94
```

**γ = 1.00 was the headline.** It was 0.70 on the broken data, meaning the amplitude head
systematically over-predicted and needed hand-tuned shrinking. `dAmp` fell 0.316 → 0.190.
The convergence fixes solved the amplitude problem at the data level, not the model level.
*(Partly superseded: across 15 folds γ spans 0.80–1.05, so the single split's exact 1.00
was itself a favourable draw.)*

Three claims made from this run, two of which did not survive:

1. **"The correction HURTS at 256² (1.04)"** — **retracted.** One split. Pooled over 15
   folds the 256² median is 0.604 and it hurts in 5 of 15, the same as every grid.
2. **"The model is generalisation-limited, not capacity-limited"** — **retracted**, and it
   was the second time this project reached that wrong conclusion by a different route.
   Val/Train robust of 1.411 was read as "more width will make things worse". The capacity
   sweep showed `val/train` is flat across a factor of 8 in width. See §3.15 of
   `model_fixes_explained.md`.
3. **"The selected number is optimistic by 0.072"** — **stands, but the size was wrong.**
   Measured across 15 folds the selection bias is −0.0344 on average (range −0.003 to
   −0.124). Always flattering; smaller than assumed.

**The shape-vs-amplitude prediction was wrong.** This file predicted "a hard swing toward
shape". Measured: shape **+0.333**, amplitude **+0.217** — 1.53 : 1, against 1.6 : 1
before. The ratio barely moved. What actually happened is that shape's marginal value fell
(0.511 → 0.333) while amplitude's stayed flat (0.214 → 0.217), i.e. the data fix improved
the *shape* side. 256² **inverts** the global picture: there amplitude is the binding
constraint (0.410 against shape's 0.284), and its `dAmp` has sat at 0.32 in every run on
every dataset, unmoved by width, depth, padding, loss or the convergence fixes.

### The 5-fold sweep — job 14550702 — the noise floor, not the verdict

```
robust  1.0324 +- 0.2544   95% CI [0.717, 1.348]   3 of 5 folds >= 1.0
damped  0.9303 +- 0.2313                            2 of 5 folds >= 1.0
```

~~**The correction does not currently work.**~~ **Superseded.** What this sweep measures is
leave-*three*-out, a harder question than the project asks, and it answered that question
correctly. Its lasting contribution is the fold-to-fold spread (§3.13 of
`model_fixes_explained.md`): 0.2544 here, 0.2135 at leave-one-out.

**The single split's 0.7749 was a favourable draw** — 1.01 sd below the CV mean.

**The sd of 0.254 sets a resolution limit near 0.51**, and *every* comparison this project
had made was far inside it: depth 6 vs 8 (0.019), mse vs both (0.098), the data fix
(0.027), the selection bias (0.072). All noise. This does not retract the *reasons* for
those changes — the DP reference really was unconverged, established physically rather than
from the metric — but no run-to-run difference quoted before this point was measurable on
one split.

**γ was 0.75–0.90 on every fold**, never 1.0, and this file concluded the amplitude head
"consistently over-predicts". *Partly retracted at 15 folds*, where γ spans 0.80–1.05:
11/15 below 1.0, **3/15 above**, 1 exactly 1.0. So it over-predicts *usually*, not
consistently — on three folds the fitted γ asked for the correction to be **amplified**,
and on four folds damping made validation worse. Damping still earns its keep on average
(0.7962 → 0.7436) and tightens the spread (0.214 → 0.179).

### Leave-one-Re-out — job 14551869 — this is where Level 1 was met

15 folds, exhaustive over the interior Re, `PADDING=zeros`, width 64, 2 h 09 (~8.6
min/fold). Read with `python diagnostics/cv_readout.py --job 14551869`:

```
best-epoch  0.7962 +- 0.2135   95% CI [0.678, 0.914]    3 of 15 folds >= 1.0
plateau     0.8307 +- 0.2143   95% CI [0.712, 0.949]    3 of 15
damped      0.7436 +- 0.1787   95% CI [0.645, 0.843]    2 of 15
```

**This, not the 5-fold, is the number that matches the claim.** Level 1 deploys a model
trained on all 15 interior Re, so a new Re is at most 0.125 from one it has seen;
leave-one-out holds that structure and leave-3-out does not.

Note the 15-fold mean is 0.236 below the 5-fold one, **less** than the 0.43 resolution
limit. That rule is for comparing configurations and does not apply here: the two sweeps
answer different questions, and the Level 1 claim rests on the 15-fold interval alone.
Treated as a difference of means the standard error is ≈0.126, i.e. ~1.9σ — suggestive,
and not what the claim depends on.

`diagnostics/cv_readout.py` had its interpretation **hardcoded for the 5-fold run** and
reported 0.796 as "ABOVE" 1.0 and "clearly harmful", with a 95 % t for 4 degrees of freedom
applied to 15 folds. Its verdicts are computed from the data now.

#### Three things the aggregate hides

1. **`robust` and `mean` are identical, fold by fold, by construction.** One held-out Re
   means one sample per grid, so "median within grid" *is* that sample. The robust
   aggregate provides **no outlier protection at leave-one-out**: Re = 1.5 scores 1.1329
   with per-grid `[2.16, 0.71, 0.28, 1.99, 0.53]`, its 64² value alone contributing 0.43.
   Read the per-grid line before believing any fold's score.
2. **No grid fails.** Pooled medians 64: 0.669, 128: 0.588, 256: 0.604, 512: 0.504,
   1024: 0.597, each hurting in only 3–5 folds of 15. 128² is the most reliable, σ 0.280
   against 0.49–0.59 elsewhere.
3. **The three failing folds have no identified common cause.** Re = 0.0 (1.1457), 1.25
   (1.1019), 1.5 (1.1329). Every candidate correlation is inside the n = 15 noise threshold
   of |r| = 0.52. The only mechanistic story is for **Re = 0.0**, the bottom of the
   interior, whose lower "neighbour" is Re = −1, the irrotational sentinel — a physically
   different problem. So Re = 0.0 is one-sided extrapolation wearing interpolation's
   clothes, and it fails at 256² (1.92) and 1024² (2.00) where its amplitude is smallest.

#### The gap hypothesis made a quantitative prediction and it landed

From the 5-fold sweep: `corr(widest interpolation gap in Re, robust) = +0.87`. The three
folds removing two *adjacent* Re — leaving a 0.5-wide hole — averaged 1.19; the two leaving
every held-out Re with an immediate neighbour (0.25 gap) averaged **0.79**. With n = 5 and
the gap taking two values this was a 3-vs-2 comparison, p ≈ 0.06, confounded with mean
held-out Re (r = −0.84).

Leave-one-out gives every fold a 0.25 gap by construction, and scored **0.7962** — an
out-of-sample prediction to two decimal places. What makes it evidence rather than
coincidence: *within* the 5-fold sweep the two subgroups trained on **the same 70 pairs**,
so the difference was not confounded with how much data the model saw.

The honest caveat: leave-one-out also trains on **80** pairs rather than 70, so the full
1.0324 → 0.7962 move is *not* attributable to gap alone. Both effects push the same way and
these sweeps cannot separate them. `cv_readout.py` refuses to report the gap correlation
within the 15-fold sweep, because the predictor is constant there.

**This is why halving the Re spacing is still the cheap test**: it predicts the 0.5-gap
folds should move to ≈0.79.

### The capacity sweep — job 14551943 — bigger is better, and it kills a standing rule

20 runs, 3 h 22. `diagnostics/capacity_readout.py --job 14551943`. Paired against width 64
on shared folds, positive meaning worse:

```
width  16   +0.6205 +- 0.3228   95% CI [+0.220, +1.021]   5/5 folds agree   WORSE
width  32   +0.1023 +- 0.1266   95% CI [-0.055, +0.259]   3/5           not separated
width 128   -0.3032 +- 0.1635   95% CI [-0.506, -0.100]   5/5 folds agree   BETTER

means      1.6712 / 1.1530 / 1.0507 / 0.7475   for 16 / 32 / 64 / 128
```

**The pairing is what makes this resolvable.** Unpaired the noise floor is ~0.43 and none
of these separates; paired, fold-to-fold variation cancels and the 128-vs-64 interval
excludes zero. Width 64 reads 1.0507 here against 14550702's 1.0324 on the same protocol —
a useful check that nothing drifted between the jobs.

**This killed the "do not add capacity" advice**, and the refutation is in the sweep's own
train/val column:

```
width      16     32     64    128
val/train  1.85   1.60   1.70   1.64
```

Flat across a factor of 8 in width, and slightly *worst* at the smallest model — so it was
never evidence about capacity. Train robust falls monotonically too (0.901 / 0.717 / 0.621
/ 0.458): bigger models fit better *and* generalise better, the under-parameterised regime.
This was the **second** time the same wrong conclusion was reached by a different route —
§3.9 of `model_fixes_explained.md` cut the width on a parameter-count argument, and it was
reinstated on a gap argument. Both times the answer was more capacity. Transferable form:
§3.15.

### The four re-derived measurements (2026-07-29 late)

Every diagnostic in `machine_learning/diagnostics/` hardcoded Machine B's absolute paths,
so none ran on Machine A. Made repo-relative, they gave:

1. **The Poisson solve beats the ResNet by four orders of magnitude.** `∇²ĉ = −r_sp`
   reproduces the correction to **1e-4 at every grid**, against 3.70 at 1024² on the old
   data and **0.821** for the trained model. The "explicit Poisson solve is not viable"
   verdict was **retracted**.
2. **The DP reference is essentially exact.** `‖ψ_dp − ψ_true‖ / ‖c‖` at 1024² went
   **3.70 → 5.8e-05**, a factor of 64 000.
3. **The amplitude is a smooth unimodal function of Re**, spread 4.5× at 1024², peaking at
   Re = 1.25. The two-decade "bimodality" is gone, and with it the argument that no smooth
   function of (Re, scale) could express the target.
4. **`--min-side 64` re-confirmed**, and the N²·ε ladder is clean.

### What changed at 1024² between `dataset_dpconv` and `dataset_spdpconv`

```
                     dataset_dpconv    dataset_spdpconv
residual spread          214.5x              7.9x     (other grids: 7.1-11.2)
corr(SP iters, rel)       -0.90              +0.41    (other grids: -0.21..+0.51)
amplitude sigma           0.915              0.262
```

Every grid is now inside the `log10(2) = 0.30` budget (0.240 / 0.285 / 0.298 / 0.255 /
0.262); before, 1024² was 3× over. The oracle — perfect shape head, amplitude from grid
size alone — moved from **2.208 → 0.642**, i.e. from actively harmful to helping, with
1024² going 8.813 → 0.837.

### Why `dataset_converged` is retired — the ratio that condemns it

`diagnostics/dp_quality.py`, irrotational runs, distance to the exact harmonic solution on
`dataset_spdpconv`:

```
  grid   ||c|| (sp->dp)   ||dp - true||     ratio   ||sp - true||
    32       1.9172e-04      6.5689e-08   3.4e-04      1.9178e-04
   128       4.5821e-02      8.0167e-06   1.7e-04      4.5829e-02
   512       1.1586e+01      1.0144e-03   8.8e-05      1.1587e+01
  1024       1.9834e+02      1.1454e-02   5.8e-05      1.9835e+02
```

**On `dataset_converged` the ratio was 3.70**: both fields were ~12 % wrong, their
difference only 3 %, so a perfect correction moved the field from 254 away from truth to
224 — a 12 % gain while being scored on reproducing a 60.5-magnitude difference. Every
absolute number from those four runs inherits that.

> **Rule:** the SP↔DP difference is not a measure of SP's error unless the DP reference is
> actually converged. Checking that requires a case with a known answer — here the
> irrotational runs, where `∇²ψ = 0` has a closed form.

### The boundary artefact — confirmed, and kept in proportion

Prediction error carries step artefacts at a power-of-two ladder of offsets from the domain
edge, absent from the target:

```
prediction error, y-edges   512²: [1, 8, 16, 32, 64, 511]   peak 4.5x median gradient
true correction,  y-edges   512²: [391..396]                peak 1.4x  (no spikes)
```

Each dilated layer (dilations `[1,2,4,8,16,32]`) injects a step at `dilation` pixels from
the border. Zero padding was also the wrong constant: the input is standardised per sample,
so padding with 0 pads with the domain *mean*, while ψ at a Dirichlet wall takes specific
non-mean values. `--padding-mode` defaults to `replicate` because of this.

**But it is a secondary effect.** Excluding a border band and rescoring the shape head
gains 25–37 % at 64²/128² but only 6–10 % at 512²/1024² — the contaminated band is a fixed
*pixel* width, so it dominates small domains and barely touches large ones, i.e. it helps
most where the model already does best.

> **Measurement note.** An earlier version cited `high_freq_fraction` (10 000× the target
> at 1024²) as evidence for these blocks. It is not: that statistic measures energy above
> half-Nyquist and the blocks sit at k ≈ 0.03. Measure the thing you are claiming.

### How GPU training was unblocked (2026-07-29)

Blocked for weeks by one import-time abort, recorded in
`logs/cfd-correction-gpu-14488987.out`:

```
ValueError: numpy.dtype size changed, may indicate binary incompatibility.
Expected 96 from C header, got 88 from PyObject
```

**No venv arrangement could have fixed it.** The pandas at fault is cray-python's, built
against the numpy 1.x ABI, while the `pytorch/2.9.1-gpu` module supplies numpy 2.4.4. Both
halves are system-provided and both stay on `sys.path`. The only clean fix was to stop
importing pandas on that path at all.

The surface turned out to be **one function**: `scripts/plotter.load_psi`, reached via
`data.py`. It is now `np.loadtxt` — 4.4× faster, and the correctly rounded one (it matches
CPython's `float()` on 50/50 sampled fields where `pd.read_csv(engine="python")` matched on
23/50, so where old and new outputs differ the *old* value was the 1 ulp error).
`torchvision` went too — it supplied `transforms.Compose` and nothing else.

`test_final.py`'s guard **was half true until 2026-07-29 (late).** The import half worked;
the "end to end" half was written against an API `cfd_resnet.py` does not have and raised
`KeyError` the moment it was reached, *after* the reassuring output. Rewritten against the
real signatures.

### Route A, as originally framed — superseded

"Near-stagnation SP snapshots", proposed 2026-07-27, deferred, then downgraded 2026-07-28.
The 2026-07-27 argument was that the model cannot fit the amplitude at 512²/1024² even on
training samples, so (Re, scale) does not determine the answer and Route A supplies the
missing variable.

**The observation was right and the diagnosis was wrong.** (Re, scale) did not determine
the answer *because the answer partly encoded where the DP reference stopped*, not because
SP convergence state is a hidden input.

Superseded 2026-07-30 by the `-nsnap` work, which uses the same snapshots for a
better-motivated reason: more samples of the correction operator, not a hidden input
variable. Two cautions from the original assessment carried over into the implementation
and both turned out to matter — snapshots within one run are near-duplicates, so N dumps is
nowhere near N independent samples; and train/val **must** split on run key or it leaks.

One note from it that still stands: the solver's per-iteration `error` is a *step-size*
norm (`‖ψ_{k+1} − ψ_k‖/bnorm`), not a distance to the fixed point, so conditioning on it is
weaker than the original sketch assumed. The PDE residual `r_sp` is the quantity that
actually measures distance to the fixed point.

---

## The two dead snapshot sweeps (2026-07-30 → 31)

Three sweeps were run to get the convergence-snapshot data. The first two are dead. Both
are worth keeping because each failed in a way the *next* check was built to catch, and
because the second failure is a cleaner example of the lesson than the first.

`dataset_snap8` (job 14578373) is the live one — 102 pairs, 816 snapshots, ζ at every Re,
converged half bit-identical to `dataset_spdpconv`. See `docs/HANDOFF.md` §1.

### `dataset_snap4` — the windowsize bug, reproduced after being fixed once

`scripts/submit_archer2.slurm` never passed `-windowsize`, so every grid ran at the
compile-time default of 10000. The stopping threshold grows as N², and at 1024² the margin
against the float32 floor is **0.56×** — the window test fires while the error is still
*decaying*:

```
Re = 0.5, 1.0, 1.5, 2.5, 3.7   ->  250k-430k iterations
the other twelve                ->  660k-1220k
```

**The same five Reynolds numbers and the same iteration range as the original
`dataset_dpconv` defect.** Verified against `dataset_spdpconv`, where the twelve good runs
agree to four significant figures (run 114 reads `0.3390E-04` in both) and only those five
differ. `-windowsize` had been made a runtime flag in `d075c0b` and wired into
`submit_archer2_sp32.slurm` to repair exactly this — but never into the main sweep script.

Note a lower reported error does **not** mean a better field: run 126 stops at 360k with
`2.856E-06` against `1.213E-04` at 1.28M in `dataset_spdpconv`. The recorded error is a
step norm that wanders, and the early stop catches a dip. The control run settled which is
right: `‖new − control‖/‖control‖ = 8.63e-6` against `8.17e-2`. **That rule is still live**
and is why `sweep_acceptance.py --fields` compares fields and not only metadata.

Fixed 2026-07-30 — the sweep computes `windowsize` per run (10000 through 512², 40000 at
1024², 160000 at 2048²) and `run_conditions.txt` records the value used rather than a
hardcoded literal. Re-running beat repair-and-merge: one script change against three, one
provenance record against two, and `merge_sp_repair.py` copies only `psi_<run>.dat` — it
would have paired a repaired ψ with the old ζ and snapshots, silently.

### `dataset_snap4ws` — windowsize fixed, but the v1 ladder wrote 363 of 408

Every run at ≤128² took all 4 rungs; **45 of 51 at ≥256² took 3**. The rung lost is always
the *last* one — the most converged, and the only one anywhere near the deployment regime.

The solver compared the **instantaneous** error against each threshold, but single
precision stops on the **rolling average**, so runs terminated with rungs uncrossed.
Confirmed 45 of 45, no exceptions. At 1024² the run stops at 1.6e-05–1.9e-04 while rung 4
sits at ~3.1e-07 — **two decades below where the error ever reaches.**

Root cause: the ladder was anchored between the first iteration's error and `tol`, but
`tolerance` means two different things (an error level in point mode, a plateau width in
window mode), so in window mode the bottom of the ladder sat in error territory the run
never visits. The small grids got their rungs by luck, not design. The v2 ring buffer
removes the endpoint entirely; see `docs/HANDOFF.md`, "Convergence snapshots".

**Two things about how this was caught, both more transferable than the bug.** `dataset.py
qc` could not see it: a short ladder has neither field nor index entry, so nothing was
inconsistent and it passed as "0 problems" — the check was structurally blind to a
*missing* thing, which is the same shape as the stale-script failures whose only symptom is
a missing log field. And the fix for the count was initially sought in `-nsnap` when the
parameter that controls placement is the *spacing*; see `model_fixes_explained.md` §0,
"most of X is not useful" does not imply "take less X".

---

## The r_sp input channel (2026-08-01 → 02) — built, tested, and a measured negative

HANDOFF §4's first experiment. Built 2026-08-01, run as job 14597201 overnight, read
2026-08-02, and the answer is no. The flag
and its plumbing remain in the repo — `--r-sp` defaults off — so this is a recorded result
rather than something to revert.

### What it was

`r_sp = ∇²ψ_sp − ζ_sp` is the SP field's true PDE residual and the source term of
`∇²c = (ζ_dp − ζ_sp) − r_sp`, whose solution is the correction. It is the real version of
`--laplacian`, which is `ζ_sp + r_sp` at Re ≥ 0 and only exactly `r_sp` on the 6
irrotational runs. `dataset_snap8` dumps ζ at every Re, so the true quantity became
formable for the first time.

Two things were done properly and are worth knowing if the code is revisited:

- **One construction, not two.** `psi_halo`, `lap5` and the hole geometry moved out of
  `diagnostics/poisson_check.py` into `machine_learning/data.py` beside the new
  `Pair.load_r_sp()`, and the four diagnostics that used them now import from there.
  Verified exact against the old inline construction on **all 102 pairs of
  `dataset_snap8`**, with `poisson_check.py`'s output byte-identical across the move at
  all 17 Re and on the irrotational-only branch.
- **Geometry from the key, not constants.** `geometry_from_key` reads `rw`/`rl`/`bw`/`bl`
  (and optional `vi`), so the channel survives the Level 3 geometry change. A hole of
  width 0 is legitimate — it is what "remove a hole" means — so absence is signalled by a
  *missing token*, never by a zero value.

The Laplacian is also taken against the **exact Dirichlet halo** rather than replicate
padding, so the first ring, where the inlet/outlet flux enters, is right rather than
approximated. `diagnostics/tests/test_r_sp.py` covers the path in 22 checks including two
deliberate failure injections.

### The result — job 14597201

15 folds, width 128, `dataset_snap8`, paired against `14562431` on identical folds
(partitions matched 15/15; same width, depth, epochs, padding and loss; `in_ch` 8 → 9 the
only difference):

```
robust  +0.0478 +- 0.0564   95% CI [+0.0166, +0.0791]   2/15 better   WORSE
damped  +0.0307 +- 0.0627   95% CI [-0.0040, +0.0654]   4/15 better   not separated
```

**A genuine small negative, not an unresolved one.** The robust interval excludes zero at
roughly 2.5× the measured paired re-run floor of σ = 0.019. Worse at every grid, worst at
1024² (+0.079, better in 3/15) — the grid with the most signal, and the same pattern
`--laplacian` showed. Standalone the model still works: plateau **0.6597**, CI [0.550,
0.770], 1/15 folds above 1.0, so Level 1 was never in danger. Damped does not separate, so
the fair summary is "no benefit, probably a small cost".

### Why — and the first explanation was wrong

`diagnostics/r_sp_content.py` was written to test the hypothesis that r_sp is float32
rounding amplified by the Laplacian. **Its own first column refutes that**, and the
refutation is kept rather than quietly rewritten:

```
grid    ratio to rounding floor    ac(r_sp)    ac(c)
  32              0.81              -0.4232   0.9504
  64              2.11              -0.5686   0.9772
 128              3.64              -0.7083   0.9935
 256              7.00              -0.8885   0.9987
 512             14.62              -0.9465   0.9997
1024             87.78              -0.9626   0.9995
```

`rms(r_sp)` against the rounding floor `sqrt(20)·eps·rms(ψ_sp)` runs 0.81 at 32² but
**87.8 at 1024²**. r_sp is real signal, not rounding.

**The actual explanation is spectral.** Lag-1 autocorrelation of r_sp is −0.42 at 32²
falling to **−0.96** at 1024², against **+0.95 to +0.9995** for the correction `c`.
Negative lag-1 means the field alternates sign cell to cell: the Laplacian is a high-pass
operator, so r_sp is concentrated at the **grid scale**, while the target is the globally
smooth mode that forced a 257-pixel receptive field in the first place. Bridging the two
*is* the inverse Laplacian — precisely the operation `poisson_check.py` measured failing
at inference through `(N/π)²` amplification. **The network was handed the right physics at
the wrong end of the spectrum.**

### What it settles, and what it does not

- **Settled:** do not feed r_sp to the network as an input plane. Together with the
  `--laplacian` null this closes the "give it more physics as a channel" line.
- **Not settled, and strengthened:** §2b's proposal to retarget the network at
  `ζ_dp − ζ_sp` and recover ψ through an *exact* Poisson solve. This result is evidence
  **for** doing the inversion explicitly rather than hoping a convolutional network learns
  it implicitly, which is the whole premise of §2b.
- **The transferable rule.** A quantity being the physically correct one does not make it
  a useful input. Check where it sits in the spectrum relative to the target first — one
  autocorrelation column, an afternoon, against a five-hour GPU sweep. That check now
  exists as `r_sp_content.py` and should be run *before* the next "add the physics as a
  channel" idea.

## Completed work items — moved out of HANDOFF 2026-08-04

Everything below finished. It lived in HANDOFF's "What to do next" long after it stopped
being next, which made that section read as a to-do list of things already done. The
write-ups are kept verbatim because each one is the evidence for a number still quoted in
HANDOFF's status table — Level 1 at 0.6240, width 128, `--laplacian` at no effect, and
`dataset_snap8`'s acceptance.

**One outcome is recorded here rather than in the text below, because the text below was
written before it was known.** §2b, the ζ retarget, was implemented in full (steps 0-4)
and **failed**: job 14630530, `dataset_snap8`, `--snapshots none`, `--target dzeta`,
width 128, 15 folds, plateau robust **2.716 ± 1.881** against the 0.6240 baseline. Not a
marginal loss — roughly four times worse, with an interval an order of magnitude wider.
**The dzeta direction is closed.**

Step 0 predicted it and the prediction is on the record. `diagnostics/dzet_content.py`
measured `ac(dzet)` = 0.9972 against `ac(c)` = 0.9995 at 1024², i.e. the locality premise
the whole reformulation rested on was **false**, and the script's own verdict says: *"If
the trained dzeta run does not beat 0.6240, column 1 is the reason to suspect first, and
this table is why that would not have been a surprise."* It proceeded on the other two
columns — a near-exact ceiling (`solve_full` 4e-4) and mild conditioning (`K` 1.6-3.2) —
and those turned out to be necessary but nowhere near sufficient. The exact solve was
never the problem; asking a convolutional network for a globally-correlated field was,
and moving the target from one globally-correlated field to another did not change that.

What survives from §2b is worth keeping: `machine_learning/poisson.py`, a torch-only DST-I
Poisson solve verified against scipy to 4e-16 and against a real 512² pair to 3.4e-4, with
`diagnostics/tests/test_poisson.py` behind it. It is correct, tested, and currently unused.

### All four in-flight jobs landed 2026-07-31 — read, and here is what they said

| job | what | result |
|---|---|---|
| `14570115` | `-nsnap 4` sweep, windowsize fix | `dataset_snap4ws`. Windowsize fix held, but the v1 ladder wrote 363 of 408 snapshots — **superseded by `dataset_snap8`** (job 14578373), §1 |
| `14567821` | width **256**, 5 folds | **Capacity has plateaued.** Paired against width 128: −0.0768, CI [−0.197, +0.043], 4/5. Not separated |
| `14570159` | **`--laplacian`**, 15 folds, width 128 | **No effect.** Paired against 14562431: +0.0125, CI [−0.004, +0.030], 5/15 better |
| `14567818` | width 128, 15 folds, **no** laplacian | A *third* stale-script casualty — but it turned into the most useful run of the four. See below. **Now also the paired baseline for the snapshot question** |
| `14610381` | **`--snapshots train`** on `snap8`, width 128, 15 folds | **2 of 15 folds finished**, both better: 0.3710 and 0.3814 against 0.5354 and 0.4924, mean **−0.14**. Four more folds were killed mid-training (epochs 1–20) and their numbers mean nothing; two wrote zero-byte `best.json`. **Promising, unmeasured** — `dataset_snap3` exists to finish it. See "Do snapshots help" |

**`14567818` is an accidental replication control, and it is the reference number this
project did not have.** It was meant to be the laplacian run; ARCHER2 again had a stale
`correction_cv_gpu.slurm`, so it silently ran the plain width-128 configuration — the same
one as `14562431`, same seed, same data, same folds. Paired against it:

```
robust  +0.0014 +- 0.0192   95% CI [-0.0092, +0.0120]   8/15 better
```

**So identical configurations re-run differ by σ = 0.019 paired**, from GPU
non-determinism alone. That is the true floor for any paired comparison on this
hardware, and every result above has to be read against it — which is exactly what makes
the laplacian verdict safe rather than merely unresolved.

**How to spot it next time:** `14567818`'s `[cv]` banner has no `laplacian=` field and its
`[config]` line has no `snapshots=` field. `14570159` has both. A *missing field* — not a
wrong value — is the signature, and this is now the **third** time it has cost a GPU
allocation. Check within the first minute:

```bash
grep -m2 -E '^\[cv\]|^\[config\]' machine_learning/logs/cfd-cv-gpu-<JOBID>.out
```

### 1. DONE — `dataset_snap8` is built, indexed and checked (job 14578373)

The v2 ring buffer sweep. Extracted, indexed and put through the acceptance checks on
2026-07-31; **nothing here is left to do.**

```
102 matched pair(s), 204 run(s) checked, 0 problem(s) found
102 run(s) with snapshots, 816 indexed snapshot(s), 960 zet field(s)
102 matched pair(s) + 816 snapshot row(s)  ->  dataset_index.csv
```

**816 = 102 × 8: every run got its full ladder**, against 363 with 45 of 51 short under
v1. The 960 ζ fields decompose exactly as they should — 96 DP + 96 SP converged + 768 SP
snapshots, rotational only, since Re = −1 has ζ ≡ 0 and nothing to dump.

`diagnostics/sweep_acceptance.py` passes every check:

| check | result |
|---|---|
| ladder length | 102 runs, all 8 of 8 |
| spacing ≥ `-snapratio` | 714 gaps, min **1.400**, median 1.401; 0 below |
| span retained | 10.6× median against the 1.4⁷ = 10.5× floor |
| spacing uniform across grids | 1.418 / 1.405 / 1.402 / 1.400 / 1.400 / 1.400 — flat, which v1 was not (~30× per rung) |
| snapshots precede the converged state | 0 violations in 102 runs |
| windowsize band at 1024² | **empty**; 920k–1480k iterations |

**The strongest check is the one against a sweep already trusted.** Converged SP metadata
is *identical* to `dataset_spdpconv` on all 102 runs (iteration ratio min = median =
max = 1.000), and the 1024² fields are **bit-identical** — relative ‖d‖ = 0.00e+00, 17 of
17. `inputs.dat` differs only in walltime, so this is not self-comparison. **The solver
reproduced the trusted sweep exactly and added the ladder and the ζ dump on top**, which
is what makes `dataset_snap8` a superset of `dataset_spdpconv` rather than a fourth sweep
whose numbers need re-establishing.

```bash
CFD_DATASET=dataset_snap8 ../../.venv/bin/python sweep_acceptance.py --reference dataset_spdpconv --fields
```

Run it against `dataset_snap4ws` to see it fail the way it should: `45 run(s) not at 4`.

> **One caveat on the data, and it is narrow.** `snap_error` orders a run's *own* ladder
> (monotone, 0 of 102 violations) but not convergence across runs — the buffer triggers on
> falls, so it samples dips, and at 1024² every run's last rung records ~16× below its own
> converged pair with the two populations overlapping. This is **not** a defect:
> `derive_params` takes the regime flag from the index (`is_conv`), not by thresholding
> the error. It means only: do not read `snap_error` as a graded depth comparable across
> runs. Full measurement in `diagnostics/README.md`.

The archive is `dataset_snap8.tar` (5.4 GB, rooted at `data/datasets/`) under whichever
`archives/` directory the machine's `data` symlink points at — `~/cfd_data/archives` on
Machine B, `~/projects/data/ml_in_cfd/archives` on Machine A. Extract with
`--strip-components=1 -C <that data dir>`, which lands it at `data/datasets/dataset_snap8`
(5.4 GB). **The archive carries `inputs.dat` but no `dataset_index.csv`**, so run
`scripts/dataset.py qc` then `index` after extracting; expect `102 matched pair(s), 204
run(s) checked, 0 problem(s)` and `102 matched pair(s) + 816 snapshot row(s)`. Extracted
and re-checked on Machine A 2026-08-01: `sweep_acceptance.py --reference dataset_spdpconv
--fields` passes every check, 1024² fields bit-identical, 17 of 17. For a future sweep,
see "Checking a sweep" under
"Running things" — the binary is checkable the moment the job starts, the log only once
the single-precision runs begin at `nrun=103`, and `sweep_acceptance.py` closes it out.

### 2. DONE — leave-one-out at width 128 is the headline figure (job 14562431)

```
best-epoch  0.5909 +- 0.1893   95% CI [0.486, 0.696]   0/15 folds >= 1.0
plateau     0.6240 +- 0.2172   95% CI [0.504, 0.744]   1/15
damped      0.5708 +- 0.1622                            0/15
```

**Publish the plateau: 0.6240, CI [0.504, 0.744].** It is not selected on the split it
is reported on. Every one of the 15 held-out Reynolds numbers improves at the selected
epoch — the three that failed at width 64 (Re 0.0, 1.25, 1.5) are now 0.98, 0.90, 0.72.

Paired against the width-64 sweep on the identical folds
(`diagnostics/paired_cv.py --baseline 14551869 --candidate 14562431`):

```
robust  -0.2053 +- 0.1059   95% CI [-0.264, -0.147]   15/15 folds better
damped  -0.1728 +- 0.1009   95% CI [-0.229, -0.117]   15/15
```

1024² gains most (median 0.597 → 0.286, better in 15/15) and is now the *best* grid,
having been the joint-worst. `dAmp` is 0.179 and inside budget on every fold. Train
robust 0.405 against val 0.591, so both fitting and generalisation improved — the §3.15
pattern again.

**Pairing was necessary, not decorative.** Unpaired σ is 0.2135, so the resolution limit
is ~0.43 and a difference of 0.205 would **not** have resolved. Paired σ is 0.1059.

### 2a. DONE — `--laplacian` does nothing (job 14570159)

15 folds, width 128, `in_ch=9 laplacian=True`. Paired against the clean baseline on
identical folds:

```
robust  +0.0125 +- 0.0307   95% CI [-0.0044, +0.0295]   5/15 better   NOT SEPARATED
damped  -0.0096 +- 0.0490   95% CI [-0.0367, +0.0176]   7/15 better   NOT SEPARATED
```

The point estimate is slightly *worse*, and the interval spans zero. **Read it against the
replication control**: two runs of the identical configuration differ by +0.0014 ± 0.0192
(`14567818` vs `14562431`), so the laplacian effect is barely outside pure re-run noise.
That control is what makes this a verdict rather than "unresolved".

Nor does the gain concentrate anywhere: per grid the diffs are +0.006 / +0.043 / −0.043 /
−0.016 / +0.073, and 1024² — where it is *worst*, 3/15 — is the grid with the most signal.

**Why this is not surprising in hindsight, and what it does not condemn.** On
`dataset_spdpconv` the plane is `∇²ψ_sp = ζ_sp + r_sp`, i.e. **vorticity-dominated**, and
the vorticity field is already implicit in ψ_sp for a network with a 257-pixel receptive
field. It was never the true residual except on the 6 irrotational pairs. The real test is
the `r_sp = ∇²ψ_sp − ζ_sp` channel, now available at every Re on `dataset_snap8` — see
§4. But calibrate expectations down: the Poisson measurement already showed that inverting
`r_sp` is useless at inference, and this shows that handing the network a
vorticity-dominated proxy for it changes nothing.

### 2b. THE PLAN — retarget the network at `ζ_dp − ζ_sp`

> **STATUS 2026-08-03: steps 0–3 are done, committed on `dzeta_input`, and tested. Step 4
> is the only one left.** What the plan text below gets wrong now, in order:
>
> - **Step 0 came back split**, not clean. The locality premise **failed** —
>   `ac(dzet)` = 0.9972 against `ac(c)` = 0.9995 at 1024², and the gap narrows with grid
>   size. The reformulation proceeds on the other two columns: `solve_full` (the ceiling
>   with a perfect dzet) is **0.0004–0.0025**, and `K` (the amplification through `∇⁻²`)
>   is **1.6–3.2 and flat**, not the `(N/π)²` blow-up that killed the r_sp-only inversion.
>   **Do not repeat the "dzet is local, so a small receptive field suffices" argument in
>   the write-up** — it is measured false. The 257-px receptive field stays. Full table
>   and verdict in `diagnostics/dzet_content.py`.
> - **The `scipy.fft` trap under step 2 is settled**: `machine_learning/poisson.py` is a
>   torch-only DST-I solve, verified against scipy to 4e-16 and against a real 512² pair
>   to 3.4e-4. The "decide early" wording below is spent.
> - **γ must be applied AFTER the solve**, which the plan did not anticipate. Damping dzet
>   instead leaves `solve(-r_sp)` at γ = 0 — the 0.27–7.98 inversion — destroying the
>   guarantee that a fitted γ can never be worse than not correcting. Reasoning is in
>   `calibrate_shrink`'s docstring; verified, γ = 0 scores exactly 1.000.
> - **The irrotational drop happens after the split, on train only.** Dropping before it
>   moves the fold pool, because `cv_folds_re` slices `interior = res[1:-1]`
>   **positionally**: removing Re = −1 promotes Re = 0.0 to the edge, cuts the pool from
>   15 values to 14, silently changes the held-out set, and makes `--cv-folds 15` abort.
> - **`--target c` is bit-identical** to the pre-retarget commit — every loss, ratio and
>   fitted γ — so none of this moved an existing result.
>
> **Untimed and worth checking before submitting step 4:** `improvement_ratio` and
> `calibrate_shrink` now run a DST per batch on the validation path, every epoch. Free at
> 32²/64², unmeasured at 1024².

*Proposed 2026-07-30 out of the Poisson measurement. **Chosen as the next piece of work
2026-08-02**, after `--r-sp` failed as an input in exactly the way that argues for doing
the inversion explicitly.*

**The four steps, in order.** Details and traps under each; the rationale is the rest of
this section, which is unchanged and still the argument for doing it.

**1. Remove `r_sp` as an input.** Drop the `--r-sp` plane from the input stack — measured
at +0.0478, a real cost (job 14597201). **Do not delete `Pair.load_r_sp()`**: the
reconstruction below *needs* `r_sp` as half of the source term, so the construction stays,
only its use as an input channel goes. Simplest route is to leave the flag in place and
never pass it; if you do delete it, the flag, the `in_channels` line, the `make_input`
block, `analyse_checkpoint`'s `a.get`, the slurm knob and `test_r_sp.py` all come out
together, and `data.py` keeps everything.

**2. Retarget the model at `dzet = ζ_dp − ζ_sp`.** The input becomes ψ_sp *and* ζ_sp, both
available at inference; only the target moves. Then reconstruct:

```
lap(c) = dzet_hat - r_sp        (exact DST solve, homogeneous Dirichlet)
psi_dp ~= psi_sp + c
```

Three traps, in descending order of how much time they will cost:

- **`poisson_dirichlet()` uses `scipy.fft.dstn`.** It lives in
  `diagnostics/poisson_check.py` and has to move *inside* `evaluate()`, which puts it on
  the GPU training path — where the standing rule is that nothing heavyweight may be
  importable (see "Layout on ARCHER2"; pandas already breaks the job at import). Decide
  early: add scipy to the ARCHER2 venv and eat a CPU round-trip per batch, or
  **reimplement DST-I in torch via FFT with an odd extension**, which stays on device and
  is the better answer. Either way it is a change to the *training loop*, not a utility.
- **The reported metric must stay the improvement ratio on ψ**, computed after the solve,
  or nothing is comparable to `ml_run_log.xlsx` or to the 0.6240 plateau. The loss can be
  on `dzet`; the metric cannot.
- **The two heads were built for `c`.** `make_target` splits into unit-RMS shape and
  log-amplitude relative to `rms(ψ_sp)`. For a `dzet` target the natural denominator is
  `rms(ζ_sp)`, which is *not* defined on the 6 irrotational pairs where ζ ≡ 0. Decide what
  happens there before training — dropping them silently would change the sample set.

**3. Augment the analysis files.** `analyse_checkpoint.py`'s oracle decomposition assumes
the prediction *is* the correction, so under the retarget "shape vs amplitude" is about
`dzet` while the score is about ψ — the two are separated by the solve, and the marginal
values it prints will mean something different. `cv_readout.py`, `paired_cv.py` and
`collect_runs.py` read `best.json` and the improvement ratio, so they should survive
unchanged **if** step 2's metric rule is honoured; check rather than assume.
`ml_plotter.py`'s correction-breakdown figure will want a `dzet` panel.

**4. Train on the full `dataset_snap8` with `--snapshots train`.** *(2026-08-03: the only
step left, and it now competes with the `snap3` snapshot question for the same GPU. Note
job 14610381 already tried `snap8` + `--snapshots train` at `--target c` and got 2 of 15
folds inside the wall clock — the budget below is optimistic, not conservative. Consider
running step 4 on `snap3` for the same reason `snap3` exists.)* The knob now exists:
`--export=ALL,DATASET=dataset_snap8,SNAPSHOTS=train`. **Budget it** — this takes the
training set from 80 pairs to **720** (85 converged + 680 snapshot rows at `--min-side
64`), so at 14597201's 13.6 s/epoch steady state expect **~2.9 h per fold**: ~44 h for 15
folds, ~14.6 h for 5, against a 12 h wall. The fold loop stops cleanly and names the
`FOLD_START` resume point, so plan for two or four submissions, or cut `EPOCHS` (60 epochs
on 9× data is 9× the gradient steps of the baseline). Validation stays converged-only, so
**it has to beat the unaugmented folds on the unaugmented test set to count**.

> **Do step 0 first, and it is now nearly free.** The go/no-go measurement below compares
> the autocorrelation of `dzet` against that of `c`. `diagnostics/r_sp_content.py` already
> prints the `ac(c)` column per grid — **+0.9504 at 32² rising to +0.9995 at 1024²** — so
> adding a `dzet` column is one edit to a script that already loads exactly the right
> pairs. If `dzet` comes back materially lower at the large grids the reformulation is well
> motivated; if it is also ~+1.0 the trade has no upside and you have learned that for an
> afternoon rather than a 44 h sweep.

The measurement says two things at once: given the full source the Poisson solve is
**exact to 1e-3**, and the part of that source computable at inference is **useless on its
own**. Both point the same way — stop asking the network for `c` and ask it for the piece
that is actually missing.

```
current:   psi_sp            ->  model  ->  c = psi_dp - psi_sp
proposed:  psi_sp, zet_sp    ->  model  ->  dzet = zet_dp - zet_sp
                                            then  lap(c) = dzet - r_sp   (exact DST solve)
                                            then  psi_dp ~= psi_sp + c
```

Three things to be clear about, because the obvious reading of this is wrong in all three:

- **The input does not become vorticity.** It stays the SP field — now ψ_sp *and* ζ_sp,
  both available at inference. Only the *target* moves.
- **The reconstruction is not ζ → ψ.** The source is `dzet − r_sp`, so the solve needs the
  predicted `dzet` **and** `r_sp = ∇²ψ_sp − ζ_sp` from the SP run. Dropping `r_sp` is what
  the table above shows failing in the other direction.
- **It is not a separate script.** `poisson_dirichlet()` already exists in
  `diagnostics/poisson_check.py` — a DST, a divide, an inverse DST, exact for the same
  5-point stencil the solver relaxes. It goes *inside* `evaluate()`, and the reported
  metric stays the improvement ratio on ψ, so every number remains comparable to
  `ml_run_log.xlsx`.

**Why it might win.** The 257-pixel receptive field exists because `c` is a globally
determined elliptic mode. If `dzet` is spatially local, a far smaller network suffices and
the global structure comes from the solve for free rather than being learned. The N²·ε
amplitude growth also partly stops being the model's problem, since the inversion that
produces it would be done exactly.

**Why it might not, and this is the same knife that killed the `r_sp`-only solve.** The
amplification works on *your* errors too: low-mode error in the predicted `dzet` is
magnified by up to `(N/π)²`. So it is a trade — an easier function to learn, against a
harsher penalty for getting its low modes wrong — not a free win.

**Decide it with one cheap measurement before writing any model code.** Compare the
spatial autocorrelation and spectrum of `dzet` against `c`, on data you already have:

```bash
cd /work/e609/e609/smikoyan/machine_learning/diagnostics && CFD_DATASET=dataset_snap8 python -c "
import _paths, numpy as np
_paths.use_dataset('dataset_snap8')
from data import pairs_from_index
for p in sorted([q for q in pairs_from_index() if q.both_converged and q.re >= 0], key=lambda q: (q.grid_nx, q.re))[:40]:
    sp, dp, c = p.load(); zs, zd = p.load_zet(); d = zd - zs
    ac = lambda a: float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])
    print(f'{p.grid_nx:5d} {p.re:6.2f}  autocorr  c={ac(c):+.4f}  dzet={ac(d):+.4f}')
"
```

Measured on `dataset_spdpconv`, `c` runs **+0.95 at 32²** and **+0.999 to +1.0000 from
128² upward** — that second figure is why the receptive field had to be 257 in the first
place, so it is the number to beat.

**If `dzet` comes back materially lower at the large grids — say below +0.9 — the
reformulation is well motivated and worth building.** If it is also ~+1.0, `dzet` is just
as global as `c`, the trade has no upside, and you have learned that for the cost of an
afternoon rather than a training sweep. Either answer is worth having before 14 August.

The same run also gives the second half of the trade for free: print
`np.linalg.norm(dzet)` alongside, and compare the *relative* accuracy the model would need
on `dzet` against what it currently achieves on `c`.

### 3. DONE — capacity has plateaued at 128 (job 14567821)

Width 256, 5 folds, 7168k parameters. Paired against width 128 on the identical 5-fold
partition (verified: both logged the same `all folds:` line):

```bash
python diagnostics/paired_cv.py --baseline 14551943 --baseline-tag w128 --candidate 14567821 --candidate-tag w256
```

```
robust  -0.0768 +- 0.0966   95% CI [-0.1967, +0.0432]   4/5 better   NOT SEPARATED
damped  -0.0670 +- 0.1464   95% CI [-0.2488, +0.1148]   4/5 better   NOT SEPARATED
```

**So the ladder ends here**: 64 → 128 was −0.205 with 15/15 folds agreeing, 128 → 256 is
−0.077 and does not separate at n = 5. `val/train` is 1.58 at 256 against 1.64 at 128 — still
not over-parameterised, but no longer buying anything. **Use width 128.** 256 costs 4× the
parameters and ~2× the walltime for a difference this sweep cannot resolve.

Caveat worth stating: n = 5 folds, so this rules out a *large* gain, not a small one. A
15-fold run at 256 could resolve ~0.06, but it would cost ~11 h to chase a difference
already known to be under 0.08, and §2b is a better use of the slot.


## Completed work items — moved out of HANDOFF 2026-08-06

The generalisation-stage infrastructure, the two bugs it uncovered, and one closed
experiment. All of it is settled; HANDOFF carries only the conclusions.

### Tutorial Step 8 — geometry knobs, and the two bugs that blocked them

**`--export` never worked for any sweep parameter.** Every one was a plain assignment, so
Slurm exported the value and the script overwrote it one line later. Only `OUTROOT`,
`RESUME` and `COMPILER` ever took. The tutorial's own Step 9 command,
`--export=ALL,OUTROOT=…,SCALES="3 6 12 24",NSNAP=0`, therefore ran the **default** scales
with snapshots **on**, into the right directory — and the scales had to be edited by hand.
All parameters are now `${VAR:-default}`, with a `[sweep]` banner printing every resolved
value and `DRYRUN=1` printing every command line without launching.

**And a second, worse one on top of it:** `--export` is *itself* comma-delimited, so
`SCALES=4,8,16,32` arrives as `SCALES=4` plus three bare tokens. That is the correct fix
for the first bug being defeated by the syntax used to apply it. Worse, the malformed list
broke environment inheritance badly enough that the Cray wrapper left `PATH`, surfacing as

```
make: ftn: Command not found
make: *** [Makefile:75: build/precision_mpi.o] Error 127
```

— a Makefile line number pointing at neither `--export` nor the module system. The working
form sets list-valued variables in the submitting shell. The build now also loads
`PrgEnv-*` explicitly, takes `FC=` as an override, and checks the wrapper exists before
building, printing which of `ftn`/`mpif90`/`gfortran`/`crayftn`/`module` are on `PATH`.

**Three more found in the same pass**, all silent: `MBASE` sized the rank-divisibility
check but never reached the solver, so setting it validated the wrong grid; rank counts
used `min(n, MAX_TASKS)`, a divisor only for power-of-two grids, which skipped scale 32 at
`NBASE=24` outright; and the window width was anchored on scale 16 rather than N = 512,
the same thing only at `MBASE=32`.

### Concurrent sweeps — the shared build directory

Both drivers built into the same `F-MPI/build`, which breaks concurrency twice over:
`build_prec()` runs `make clean` between precisions, so a second sweep deletes the first's
objects mid-compile; and copying onto a binary another sweep is executing fails with
`ETXTBSY`, *"Text file busy"*. The Makefile already threads `$(BUILDDIR)` through every
rule, so a per-job override was the whole fix — no build-system change. Verified by
reproducing the failure: copying onto a running binary gives the exact error, while
rebuilding into a separate directory during a run succeeds.

### The fold-ordering bug, and a wrong sweep mean

`collect_runs.runs()` ended with `sorted(recs, key=lambda r: str(r["job_id"]))`, and a CV
`job_id` is `<job>_cv15f<N>` — so a plain string sort put `…f10` before `…f8`. A 15-fold
sweep finished across two submissions reached `ml_run_log.xlsx` as folds 0–7, 10–14, 8, 9.
Every value was correct and only the row order was wrong, which is the worst way for a
table to be wrong: the last row is not the fold you think it is.

**It cost a wrong reading of the depth-8 sweep.** Fold 9's plateau, `0.5275 ± 0.0119`, was
taken for the sweep mean of `0.6147 ± 0.3367`, turning a null into an apparent −0.065 win.
Fixed with a natural sort key in `collect_runs`, `cv_readout` and `capacity_readout`.

`cv_readout` now also reports the pooled plateau statistic over all folds × epochs, and
prints the **variance split** — on the depth-8 sweep, 99.7 % of the pooled sum of squares
is between-fold, so dropping that term leaves 0.019, which is epoch-to-epoch wobble and
not an error bar on a configuration. It names the fold as the unit of replication and
shows both standard errors side by side, because counting the 150 epochs as independent
shrinks the interval by √10.

A genuine measurement fell out of it: the **within-fold plateau scatter**, pooled across
15 folds, is **0.0191** (depth 8) and **0.0132** (depth 6) — against 0.0065 from a single
fold, and landing on the σ = 0.019 paired re-run floor by an independent route.

### The retracted `dataset_highre` recipe — kept so it is not re-derived

Proposed 2026-08-06 to fill the `(grid, eff_re)` corner the sweep design never visits: at
1024² the model has only ever seen `eff_re ≤ 0.116`, against 3.7 at 32², because
`eff_re = re_in/scale` ties high Reynolds number to coarse grids. The proposal was

```
RES="4 6 8 11 14" SCALES="8 16 32"   # eff_re up to 0.44 at 1024^2
```

on the reasoning that stability is a condition on the solver's post-scaling `re`, so a
fine grid could carry a much larger `re_in`.

**That reasoning is wrong and the sweep is impossible.** The user measured it the same
day: `re_in > 3.7` diverges at *every* scale, including grid 128. The ceiling is on the
input Reynolds number, so `eff_re ≤ 3.7/scale` is a hard solver constraint and the
training envelope is the reachable envelope. Recorded because the argument is seductive —
the `re = re_in/scalefactor` line in `cfd_mpi.f90` reads as though it should work.

## `docs/NEXT_STEPS_TUTORIAL.md` — retired 2026-08-07

The ordered queue for the generalisation stage. Written 2026-08-04 as ten implementation
steps; all ten completed by 2026-08-07, at which point it was a description of finished
work competing with HANDOFF to be the file people read. Deleted rather than left to rot,
because two files claiming to be "what to do next" is how they drift apart.

Its troubleshooting table survives, folded into HANDOFF's "Environment gotchas" — that was
the part with ongoing value, since every row is something that actually happened.

**What the ten steps were, and how each landed:**

| step | outcome |
|---|---|
| 1. Depth-8 A/B on `snap3` | **Null**, as predicted: +0.0073, CI [−0.0346, +0.0493], 8/15. And not a receptive-field result — `DEFAULT_DILATIONS` wraps, so depth 8 moved the reach only 257 → 269 px |
| 2. Delete the dead ζ-retarget tooling | Done; the `dzeta` branch of `correction_variants` and `test_dzeta.py` removed |
| 3. Fix the double `r_sp` load | Done; `p.load_r_sp()` was running twice per sample per epoch under `--target dzeta` |
| 4. Run `zeta_redundancy.py` | Verdict: **do not** add `--zeta-sp`. `corr` 0.92–0.97 against the `--laplacian` plane, so genuinely different — but the difference is the already-rejected `−r_sp` term plus a border ring |
| 5. Condition on `log2(grid_nx)` not `log2(scale)` | Done, and it turned out to make the box-size test **unnecessary** rather than possible: `scale` stopped being a feature at all |
| 6. Record every model-changing flag in the run log | Done; `snapshots`, `laplacian`, `r_sp`, `target`, `convergence` added, later `use_params` |
| 7. Add the `--test-dataset` evaluation path | Done — the machinery the whole Level 3 result rests on |
| 8. Geometry knobs on the sweep script | Done, and it uncovered two silent bugs: `--export` never worked for any parameter, and `--export` is itself comma-delimited |
| 9. Generate the transfer sweeps | Done, but rewritten mid-flight: the planned *no-hole* sweep is not buildable, so it became three *moved-hole* sweeps |
| 10. Index, accept, evaluate | Done. Level 3 answered: geometry does not transfer, grid size does |

The one part worth remembering as method rather than history: **step 9 changed because a
measurement contradicted the plan**. `-wbbase 0` was assumed to remove a hole and was
measured to produce a one-cell jet instead, so the sweep it specified could never have
answered the question. The tutorial was edited rather than executed as written.


## Completed work items — moved out of HANDOFF 2026-08-07

The detail behind five conclusions HANDOFF now states in a line each. All of this was in
HANDOFF until 2026-08-07, when it was compressed to summaries; the summaries pointed here
before this section existed, so the pointers were dangling for one commit.

### The Poisson identity at Re ≥ 0 — the direct method is not available at inference

`CFD_DATASET=dataset_snap4 python poisson_check.py`, all 17 Reynolds values. Two results,
and the second retracts a claim this file used to lead with.

> **Re-derive this on `dataset_snap8` before quoting it in the write-up.** It was measured
> on `dataset_snap4`, which is dead — five 1024² runs were under-converged, and the
> measurement *found* them (see the detector note below) rather than being spoiled by
> them, so the conclusion stands. But the clean sweep now exists and the re-run is one
> command, so there is no reason to publish a number from a retired dataset:
> `CFD_DATASET=dataset_snap8 ../../.venv/bin/python poisson_check.py`.

**The physics is confirmed.** `ident` is **1e-5 to 1e-7** at every Re and every grid, so the
identity holds for rotational runs too — which also validates the ζ dump, the sign
convention (`∇²ψ = +ζ`) and the halo reconstruction. Given the *full* source, the solve
reproduces the correction to **1e-3 to 1e-4 everywhere** (`solve full`).

**The method is not available at inference.** Inverting `r_sp` alone — all you can compute
from the SP run — scores **0.27 to 7.98**, mostly *above 1.0*, i.e. worse than predicting
nothing, with `corr` frequently near zero and sometimes negative. Dead as a standalone
method for Re ≥ 0.

**Why, and it is the amplification argument this file previously retracted.** The neglected
term is tiny in norm and enormous after inversion, because `∇⁻²` weights mode *k* by `1/λ_k`
and low-mode content is amplified by up to `(N/π)²`:

```
grid    dzet/r_sp   solve r_sp   implied amplification   (N/pi)^2
  32²      0.116       3.649              31               104
 128²      0.047       6.862             146              1662
 512²      0.020       7.980             399             26591
1024²      0.003       6.756            2252            106364
```

Always inside the ceiling, always growing with N. **A small norm ratio is not a small
contribution once you invert.** The earlier note here — "the `(N/π)²` objection does not
apply, `r_sp` is computed rather than estimated" — was right about `r_sp` and wrong about
the term being *dropped*. The irrotational 1e-4 result is a special case: `ζ ≡ 0` leaves
nothing to neglect and nothing to amplify.

**What it settles.** The ResNet is **not** an expensive approximation to a direct method —
the direct method does not exist at inference. That removes the main threat to the
project's premise. It also says what the network is really doing: supplying the low-mode
content `r_sp` cannot, which is another way of saying it implicitly predicts `ζ_dp − ζ_sp`.

**Bonus — an independent detector for the windowsize bug.** At 1024² five rows have
`dzet/r_sp` of 0.966 / 2.032 / 1.198 / 1.719 / 0.072 against 0.001–0.013 everywhere else.
Those are Re = 0.5, 1.0, 1.5, 2.5, 3.7 — **the five early stoppers, 5 for 5, no false
positives**, found by a completely different measurement. Note the trap: those five have
the *lowest* `solve r_sp` at 1024² and look like the best rows in the table. They are not;
their ψ_sp and ζ_sp are both unfinished, so both terms are dominated by incomplete
iteration rather than precision.

This does **not** revive the physics *loss* on its old terms — see the re-test conditions
under "What to do next".


### Do snapshots help — the full arc

**Jobs 14621620 + 14634553 (`dataset_snap3`, `--snapshots train`, width 128, 15 folds),
paired against `14567818` on the identical partition:**

```bash
cd machine_learning/diagnostics
../../.venv/bin/python paired_cv.py --baseline 14567818 --candidate 14621620,14634553
```

```
partitions match on 15/15 folds with a logged Re
robust  -0.0681 +- 0.1136   95% CI [-0.1310, -0.0052]   13/15 better   candidate BETTER
damped  -0.0443 +- 0.1086   95% CI [-0.1045, +0.0158]   11/15 better   NOT SEPARATED
```

**This is the first change since 64 → 128 width to separate**, and it is ~3.5× the paired
noise floor of 0.019. The sweep took two jobs because 15 folds do not fit a 12 h wall —
`14634553` resumed at `FOLD_START=12`, and both readouts now take a comma-separated job
list rather than requiring the directories be merged by hand.

**Three things must be quoted with it.**

1. **The damped metric does not separate.** γ is fitted per fold on train, and once it is,
   most of the gain is inside the interval. Undamped separates, damped does not; report
   both or the result is overstated.
2. **`--snapshots train` also switches on the convergence feature** — `paired_cv` prints
   `in_ch=8` for the baseline against `in_ch=10` for the candidate. `log10(snap_error)`
   and the converged flag come in as two extra conditioning planes, so this measures the
   snapshot **training scheme**, not extra data in isolation.

   **That is now a finding rather than a caveat, and the third arm has been run.** Job
   **14653101** (`snap3`, `--snapshots train --no-convergence-feature`, width 128) was
   stopped after 4 folds with **every fold above 7.0** — against a baseline of ~0.53, so
   the correction is making the field about ten times worse than predicting nothing. At
   a fold-to-fold σ of 0.19–0.25 that is 26–34 σ with 4 of 4 folds agreeing, so stopping
   early was correct; the remaining eleven would only narrow an interval around a
   conclusion that is not in doubt.

   **So the two are not separable, because they are not independent.** The planes are not
   an extra that `--snapshots train` happens to bundle — they are a *precondition* for
   snapshot augmentation to work at all. Report the −0.0681 as the effect of a **scheme**
   (extra data plus the conditioning that makes it usable); "we cannot attribute the
   gain" is the wrong framing and should not be repeated in the write-up.
3. **Three rungs, not eight.** This is `snap3`. Whether the fuller `snap8` ladder does
   better is untested — job 14610381 tried and finished 2 of 15 folds.

### What the earlier `snap8` attempt said, and why it was not enough

**Job 14610381 (`dataset_snap8`, `--snapshots train`, width 128, 15 folds) finished 2 of
15 folds. Both beat the baseline, and that was all that could be said.**

Per-fold `improvement_robust`, paired against **14567818** (same width, same folds, no
snapshots, no `--r-sp`):

| fold | baseline | snapshots | Δ | epochs reached |
|---|---|---|---|---|
| 0 | 0.5354 | **0.3710** | **−0.1644** | 50 of 50 |
| 1 | 0.4924 | **0.3814** | **−0.1110** | 50 of 50 |
| 2 | 1.0176 | 1.5928 | +0.5752 | **20** — killed |
| 3 | 0.4368 | 5.0603 | +4.6235 | **1** — killed |
| 4 | 0.8873 | 1.1169 | +0.2297 | **10** — killed |
| 6 | 0.4383 | 1.6007 | +1.1624 | **1** — killed |

Folds 7 and 9 wrote **zero-byte** `best.json`; folds 5, 8, 10–14 never started.

**Read only the first two rows.** The other four are checkpoints from folds the wall clock
killed mid-training, so their numbers say how far training had got, not how good the
configuration is — a fold stopped at epoch 1 scoring 5.06 is measuring nothing. Quoting
the six-fold mean would be an error; it is `+1.13`, and it is meaningless.

On the two folds that ran to completion the effect is **−0.14 mean** (−0.137 vs 14567818,
−0.136 vs 14562431, −0.176 vs the `--r-sp` arm 14597201 — the direction is insensitive to
which baseline is used). Against the **paired** noise floor of σ = 0.019 that is a large
effect. But **n = 2**: there is no interval, and the two folds are the two the scheduler
happened to reach first, not a random sample.

**So: promising, unmeasured.** This is exactly the "cannot be resolved by running it unless
the comparison is paired *and complete*" trap the noise-floor row warns about.

**That is what `dataset_snap3` was for**, and it worked. Three rungs instead of eight is
~44 % of the training volume (at `--min-side 64`: 85 converged + 255 snapshot rows = 340,
against 765), which brought 15 folds inside two 12 h submissions rather than four. The
result is at the top of this section.

Worth keeping for how close it came to being unresolvable: at **12** folds the same
comparison read −0.0645, CI [−0.1355, **+0.0064**], 10/12 — the interval *just* included
zero while a sign test on 10/12 gave p ≈ 0.019 one-sided. The last three folds went
−0.1505, −0.0458, −0.0508 and tipped it. A 12-fold stopping point would have produced a
"promising, not separated" write-up from data that in fact separates.

> **Resuming a sweep: the output path is keyed on `SLURM_JOB_ID`**, so folds finished by
> a second job land under a different prefix, with their per-fold log blocks — held-out
> Re, `train robust`, γ, the epoch curve — in *that* job's log. `cv_readout.py --job` and
> `paired_cv.py --baseline/--candidate` therefore take a **comma-separated list** and
> union both. Do not copy directories under one prefix: the log blocks do not come with
> them, so γ and the held-out Re silently go missing for the copied folds.

> **The comparison must be paired against a no-snapshot run on the same folds.**
> 14567818 is the natural baseline: same width, same 15 folds, `--snapshots none`. Do not
> compare a `snap3` run against the 0.6240 plateau directly — different training-set size.


### Level 3 — the transfer sweeps and what they answered

The framing as it stood before the sweeps ran. The `-wbbase 0` finding forced them to be
*moved*-hole rather than *removed*-hole, and the regime-split prediction it records was
made in advance and held.

*Scheduled: tutorial Steps 8–10 (geometry knobs → no-hole sweep → zero-shot evaluation).*

Same method and architecture on a different geometry. The solver flags are **verified to
exist** — `-wrbase -wbbase -hbase -bbase -mbase -nbase`, `F-MPI/cfd_mpi.f90:241-274`,
defaults 5 / 5 / 15 / 10 / 32 / 32 — and the solver writes the *hole* geometry into
`inputs.dat` itself (`F-MPI/cfdio_mpi.f90:152`), so the key, `geometry_from_key` and
`psi_halo` all follow automatically. `scripts/submit_archer2.slurm` passes them **since
2026-08-06** (tutorial Step 8).

> **MOVE the holes; you cannot remove one.** Measured 2026-08-06,
> `diagnostics/geometry_span.py`, and it changed what this section asks for.
>
> `-wbbase 0` is not "no bottom hole" — it is a **one-cell hole carrying the full flux**,
> bit-identical to `-wbbase 1 -bbase 9` (relL2 0.000e+00), converging and recording
> `b_width=0`. `boundarypsi` splits the wall into two level sets, `psi=0` and `psi=flux`,
> joined by one ramp per hole; delta-psi across a ramp *is* the flux through it, so with
> one hole the inlet flux has nowhere to go and the discretisation answers by putting the
> whole jump in one cell. `-wrbase 0` is the other face: `flux = v·wr = 0` zeroes the
> entire BC, giving `psi ≡ 0`, `bnorm = 0` and `error = NaN`. The solver now refuses both.
> A genuine hole removal needs a second outlet on another wall — ~30 lines of new boundary
> code, plus new `inputs.dat` columns, i.e. a dataset schema change. Not before the freeze.
>
> **Moving them is enough.** Field distance from the default geometry is **0.53–0.69**
> against **0.3688** for irrotational → Re 3.7, the widest span the model is trained
> across. At Re ≥ 0 the correction *shape* moves about as much as Re moves it, and the
> amplitude adds only ~0.4 decades — the right difficulty, on an axis never sampled.
>
> **Weight the sweep toward Re ≥ 0.** At Re = −1 geometry barely moves the correction
> (shape corr **+0.99**), because the irrotational correction is the box's global Poisson
> mode. Those rows would test almost nothing.
>
> **Not `v_infill = -1`.** Irrotational flow is linear in ψ with linear BCs and IEEE
> negation is exact, so `-v -1` reproduces `−ψ_sp` and `−c` **bit-for-bit** — 6 of the 17
> Re carry zero new information. Re ≥ 0 does differ (quadratic advection), but a ReLU
> convnet is not sign-equivariant, so a failure would confound "does not generalise" with
> "has never seen a negative field". Free spin-off: for irrotational pairs `(−ψ_sp, −c)`
> is an exactly valid pair, so sign-flip augmentation costs no solver time — untested.
>
> **A box-size sweep is a separate decision.** `inputs.dat` records the hole geometry but
> **not** `mbase`/`nbase`, so an `MBASE` sweep is not self-describing: its rows key
> identically to a default-box run at the same scale. That is a schema change, with the
> ripple into `scripts/dataset.py` and `data.py` it implies. Moved-hole sweeps have no
> such problem.

**Two corrections to the framing above, both from results since it was written.**

The old note said to start this only if the snapshot sweep landed, and that if the
correction turned out to be a Poisson solve then transfer is explained trivially and the
time is better spent on the write-up. The snapshot sweep *has* landed, and the correction
*is* numerically a Poisson solve (`solve_full` = 4e-4, `dzet_content.py`) — so on the old
rule this would now be deprioritised. **It should not be**, for two reasons:

- Every *other* avenue is closed. Three input-side experiments failed, capacity plateaued
  at width 128, and the ζ retarget was refuted. Transfer is the only open question left
  that is not a variation on something already answered.
- The old rule assumed Level 3 means **retrained** on the new geometry. A **zero-shot**
  evaluation — train on the current geometry, score on the hole-removed sweep, no
  retraining — is a different and stronger claim, needs no GPU, and is the cheapest
  remaining experiment in the project.


### Convergence snapshots — how they pair, and what `-nsnap` bought

The design rationale in full. HANDOFF keeps only the three rules that still bind: every SP
snapshot pairs with its run's ONE converged DP field, splits must group on `run_key`, and
validation stays converged-only.

**The pairing question has a trivial answer.** Every SP snapshot of a configuration targets
that configuration's *one* converged DP field:

```
target_k  =  psi_dp_converged  −  psi_sp^(k)
```

One DP field, many SP inputs. There is no error-matching between precisions to do, and no
reason to snapshot DP at all. `Pair.load()` needs no special case.

**But they are not the same problem.** The identity `∇²c = (ζ_dp − ζ_sp) − r_sp` holds at
any convergence level, so what matters is which term dominates. The converged pair — the
case actually deployed — sits at `‖Δζ‖/‖r_sp‖` = **0.18**, residual-dominated, so
`c ≈ ∇⁻²(−r_sp)`. Snapshots land higher, where the two terms are comparable.

### The ladder was rewritten 2026-07-31 — it is a ring buffer now, not a threshold ladder

**The first design produced unequal counts**, and the cause is worth keeping because it is
a naming trap rather than an arithmetic slip. `tolerance` means two different things:

| mode | stopping test | so `tolerance` is |
|---|---|---|
| point | `error < tolerance` | an **error level** |
| window | `\|avg_k − avg_{k−1}\| < tolerance` | a **plateau width** |

The v1 ladder ran from the first error down to `tolerance`, using it as an error level. SP
runs in **window** mode, where `error` never has to reach `tolerance` at all — at 1024² it
plateaus around 1e-5 while the window averages stop moving at 1e-8. So the bottom of the
ladder sat in error territory the run never visits. On `dataset_snap4ws` every run at
≤128² got all 4 rungs and **45 of 51 at ≥256² got 3**, always losing the last — the most
converged, the only one near the deployment regime. The small grids got their rungs by
luck, not design.

**v2 removes the endpoint entirely.** A snapshot is taken each time the error falls by
`-snapratio` since the last, into a ring of `-nsnap` slots, written when the run ends. So
the kept snapshots are always the *N most converged*, every run gets exactly N, and — a
property v1 never had — **the spacing is identical across runs and grids**. Measured on
`dataset_snap8`: 714 gaps, min **1.400**, median 1.401, and per-grid medians 1.418 /
1.405 / 1.402 / 1.400 / 1.400 / 1.400 against v1's ~30× per rung.

> **One half of that design statement did not survive measurement.** This file used to add
> "snapshot *k* always sits at `snapratio^(N−k)` times that run's own final error". The
> *ratios between snapshots* hold exactly, but the anchor does not: the ring latches the
> last N **crossings**, and the recorded error wanders and is sampled at dips, so the last
> rung lands at 0.06–0.78× the final error depending on grid, not at 1.0×. The ladder is
> anchored to the run's last crossing, not to its final error. See
> `diagnostics/README.md`, "`snap_error` orders a run's own ladder", for the per-grid
> table — it changes nothing about the fields, only how the column reads.

`-snapratio` is now the lever that `-nsnap` used to be mistaken for.
`diagnostics/nsnap_choice.sh` sweeps it at 32²/Re=2, counting snapshots within 3× the
converged term balance:

| `-snapratio` | crossings available | in the deployment regime | span retained |
|---|---|---|---|
| 1.2 | 77 | 4 of 8 | 0.60 dec |
| **1.4** (default) | 43 | **2 of 8** | 1.09 dec |
| 2.0 | 21 | 1 of 8 | 2.16 dec |
| 3.0 | 13 | 0 of 8 | 3.36 dec |

Against **0 of 4** under the v1 ladder at the same configuration. **1.4 is chosen from
data, not taste**: the span a run actually traverses is 1.54 decades in the worst case
(1024², Re = 0.75) and 3.97 median, so guaranteeing 8 needs `log10(ratio) ≤ 1.54/8 = 0.19`,
i.e. ratio ≤ 1.56. 1.4 leaves 10 crossings where 8 are needed.

**Why not go tighter for more deployment-regime samples.** At 1.2 snapshot 8's correction
is within a whisker of the converged pair's, so the eight become near-duplicates of one
sample — the same "N dumps is not N independent samples" problem the split guard exists
for, wearing a different costume. At 1.4 snapshot 1 is ~50× the converged correction and
snapshot 8 is 1.35×, which is a genuine range with a deployment-like near end.

n = 1 run, one grid, one Re. Re-run `nsnap_choice.sh` before leaning on the exact ratios.

**The sweep script asks for three rungs now** (2026-08-03: `NSNAP=3`, output root
`dataset_snap3`), so each SP configuration yields four fields — three snapshots and the
converged one. Re-measured at the same configuration rather than assumed: at ratio 1.4 the
retained three sit at **2 of 3** in the deployment regime and span **47× → 1.35×** the
converged correction, against the ~50× → 1.35× the eight-rung ladder covered. `‖c‖` is not
monotone in crossing index, so the five rungs dropped were sampling that interval more
densely, not extending it — three is a coarser ladder over the same range, costing 306
snapshot rows against 816 and ~3.1 GB against 5.4 GB. Raising `-snapratio` to compensate
makes it worse, not better: 1 of 3 at 2.0 and 0 of 3 at 2.5 and 3.0, with no wider range to
show for it, because the ring latches the last *crossing* and a bigger ratio leaves the run
further past it. Table and caveats in `diagnostics/README.md`, "Three rungs keep the span".

**Two consequences for the design, both implemented.** The model is told which regime a
sample is from, because it cannot recover that from the field. `cfd_resnet.derive_params`
adds **two** planes for it (`in_ch` 8 → 10): `log10(snap_error)` *and* `is_conv =
(snapshot == 0)` read from the index, with a guard refusing the error unless the flag comes
with it. **The flag is what separates the regimes, not the error** — measurement on
`dataset_snap8` shows the two error populations overlapping at 1024², so a threshold on the
error would not have worked and the guard is load-bearing. And **validation is
converged-only** (`create_cfd_dataset.apply_snapshot_policy`),
so the reported score stays the deployment case and remains readable against
`ml_run_log.xlsx`. If training with snapshots improves the converged-only score, the
augmentation is real; if it only improves a snapshot-inclusive score, it has learned an
easier task.

**Leakage.** A run's converged row and its snapshots share `run_key`, and splits must group
on it — ten fields a few thousand Jacobi iterations apart are not ten independent samples.
Splitting on Re is group-safe by construction (snapshots inherit their run's Re), and
`split_pairs`' random branch was changed to draw on groups rather than rows. The trainer
calls `check_split_grouping()` rather than trusting either, because a leak here inflates the
score for free and nothing in the log would look wrong.

Verified by `diagnostics/tests/test_snapshots.py` (30 checks including two deliberate
failure injections) and against real solver output: a 32² run with `-nsnap 8 -snapratio
1.4` writes exactly 8 of 8 from 43 crossings, spaced by 1.4× as designed
(6.81e-07 → 5.53e-08), and `-snapratio 1.0` aborts rather than silently writing nothing.

**And now at sweep scale.** `dataset_snap8` is 102 runs × 8 of 8 across six grids and 17
Reynolds numbers, with the spacing flat to three digits and 0 monotonicity violations —
`diagnostics/sweep_acceptance.py`, §1. The design holds at every grid, not just the 32²
one it was tuned on.

---


### The three experiments on the snapshot data

*Reference. The `--no-convergence-feature` arm was the tutorial's first follow-up and is
now closed; the physics loss is not scheduled at all and is the only item still open here.*

All at width 128, all cross-validated, all paired against the leave-one-out result on the
same folds.

- ~~**`r_sp` as an input channel.**~~ **DONE 2026-08-02 — the answer is no.** Job 14597201,
  paired +0.0478, CI [+0.0166, +0.0791], 2/15 folds better: a real small *cost*, at ~2.5×
  the σ = 0.019 floor. Do not re-propose it; see "Questions that are settled". The reason
  is spectral and it **strengthens §2b** — full narrative in `docs/HISTORY.md`, "The r_sp
  input channel". The flag, the shared `data.py` construction and
  `diagnostics/tests/test_r_sp.py` all stay; `--r-sp` defaults off, so nothing needs
  reverting, and the submit sequence under "Running things" is the template for the next
  CV sweep.
- ~~**Snapshot augmentation.**~~ **DONE 2026-08-04 — the answer is yes**, and it is the
  first thing since width 128 to separate. Run on `snap3` rather than `snap8`: jobs
  14621620 + 14634553, paired **−0.0681, CI [−0.1310, −0.0052], 13/15 better**. It did
  beat the unaugmented folds on the *unaugmented* test set, which was the condition set
  here. Full result and its three caveats — damped does not separate, the convergence
  planes come with it, and this is 3 rungs not 8 — under "Do snapshots help".
  ~~**The one follow-up worth a slot** is `--snapshots train --no-convergence-feature`.~~
  **DONE 2026-08-06, job 14653101 — and it does not decompose the way the question
  assumed.** Every one of 4 folds above **7.0**, i.e. ten times worse than predicting
  nothing, so the run was stopped. The conditioning planes turn out to be a
  *precondition* for snapshot augmentation, not a bundled extra. See "Do snapshots
  help", caveat 2.
- **The physics loss, re-tested properly.** The earlier rejection (job 14519841) does not
  hold, for two reasons: `physics_residual()` masked to Re = −1 while `pick_held_out_re()`
  draws validation from the *interior*, so Re = −1 was always in training and validation
  contained no irrotational pairs at all — the test could not see the effect it was
  testing for. And epoch-1 `train_loss` was 270.99 for `both` against 1.985 for `mse`, so
  the weight was ~270× too large. **Before re-running: remove the mask, scale
  `--physics-weight` to around 1/270 of the current value and tune from the logged epoch-1
  losses, and validate on a split that contains the affected cases.**


### Preparing `dataset_snap3` — the worked sequence

Superseded by the generalised "Preparing a new sweep for training or testing" in HANDOFF,
but kept because it carries the expected counts for a three-rung sweep.

Built on ARCHER2 2026-08-03. Nothing to rsync or extract — it is already on `/work`. The
sequence is the `snap8` one from §1 with the counts scaled to three rungs.

**No file needs editing for any of this.** `CFD_DATASET` and `--dataset` override
`config.DEFAULT_DATASET` at every entry point, and every diagnostic goes through
`_paths.use_dataset()`, which reads `CFD_DATASET` first. Change
`config.py:DEFAULT_DATASET` only if `snap3` becomes the live sweep — it silently changes
what a bare `python cfd_resnet.py` and every diagnostic do.

**1. Verify before indexing.** The solver's parser has no `case default`, so a stale
binary accepts `-snapratio`, drops it, and runs the old ladder silently:

```bash
cd /work/e609/e609/smikoyan && grep -E 'nsnap|snapratio|windowsize' data/datasets/dataset_snap3/run_conditions.txt
```

Want `nsnap : 3`, `snapratio : 1.4`. Then `grep -c 'wrote 3 of 3' <JOB>.out` → **102**
(note `3 of 3`, not `snap8`'s `8 of 8`), and `grep -m2 'SNAPSHOTS:' <JOB>.out` →
`keeping the last 3, one per fall of 1.4x`.

**2. QC and index** (`dataset.py` pulls pandas in via `plotter`, so it needs the venv;
snapshots are indexed by default, `--no-snapshots` opts out):

```bash
cd /work/e609/e609/smikoyan && module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate && python scripts/dataset.py qc data/datasets/dataset_snap3/inputs.dat && python scripts/dataset.py index data/datasets/dataset_snap3/inputs.dat
```

Expect `102 matched pair(s), 204 run(s) checked, 0 problem(s) found`, then **306**
snapshot rows (102 × 3, against `snap8`'s 816) and **480** ζ fields — 96 DP + 96 SP
converged + 96 × 3 SP snapshots, rotational only.

**3. Acceptance**, which is the check that would have caught both defects the project
shipped. Run it before anything trains:

```bash
cd /work/e609/e609/smikoyan/machine_learning/diagnostics && CFD_DATASET=dataset_snap3 python sweep_acceptance.py --reference dataset_spdpconv --fields
```

**No `--nsnap` flag needed** — it reads `nsnap` from `run_conditions.txt` and scales both
thresholds itself: the span floor becomes `1.4² = 1.96×` (not `1.4⁷ = 10.5×`) and the gap
count becomes 102 × 2 = **204** (not 714).

**4. Warm the cache**, then submit:

```bash
cd /work/e609/e609/smikoyan/machine_learning && CFD_DATASET=dataset_snap3 python data.py
```

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
```

The comparison that matters is **paired against 14567818**, same width and same 15 folds
with `--snapshots none`. See "Do snapshots help".

## Retired diagnostics — removed from `machine_learning/diagnostics/` 2026-08-04

Five scripts were deleted. Their findings are preserved here, because the rule that
directory runs on is *"every one-off analysis that produced a number quoted anywhere in
this project"* — so a finding may only leave the repo if it leaves with its evidence, or
with an explicit note that the evidence no longer exists.

**The criterion for removal was not age and not "it was a one-off".** Every script in
that directory is a one-off against a sweep that has since been replaced; the README says
so deliberately, and `r_sp_content.py` goes as far as preserving a hypothesis its own
first table refutes. The criterion was: *does it still back a live claim, and can it still
produce that claim.* Scripts failing the second test are the dangerous ones — they are an
unreproducible number sitting in a directory whose entire purpose is reproducibility.

Kept despite zero citations elsewhere, for the record: `border.py` (its numbers are quoted
verbatim in `cfd_resnet.py`'s module docstring without naming the file, and it motivated
`padding_mode=replicate`), `zet_dump_check.py` (settles `lap(psi) = +zet`, which the whole
r_sp and Poisson line depends on), `blocking.py` (records a retraction — deleting it
re-opens the retracted claim), `bimodal_cause.py` and `single_error_check.py` (both exist
to stop a dead idea being re-proposed, which is worth more than the disk space).

| script | what it found | why retired |
|---|---|---|
| `sweep_cost.py` | Projected 2048² cost: DP **1.31 h/run** median, up to **1.29e7** iterations — above the `NUMITER=8e6` cap then in the sweep script. The conclusion stands and is acted on: the sweep script now carries the raised cap. | **The committed script does not produce the number.** It defaults to `dataset_converged` and prints only sweep totals, with no 2048² extrapolation step — the projection was done outside the file and never committed. An unreproducible claim in a directory that exists to prevent exactly that. If 2048² is revisited, re-derive it; do not quote the old figure. |
| `diagnose.py` | (a) `np.loadtxt` matches CPython `float()` where `pd.read_csv(engine="python")` does not; (b) `torch._dynamo` probes for pandas via `find_spec`, so a naive absence stub is not a faithful test. | Both findings are folded into `tests/test_nopandas.py` and `tests/test_final.py`, which are run routinely. The script itself **segfaults on Machine A** (torch 2.13): its `BlockPandas` meta-path finder trips `SystemError: bad call flags` inside `import torch`. Superseded by working tests. |
| `vinfill.py` | Confirmed `v_infill` had drifted between the repo and the ARCHER2 build. | A one-time config-drift check that produced no number. The drift class it belongs to is covered by "Six silent drifts" above and by the sync procedure in HANDOFF. |
| `gridding.py` | Grid-scale artefact structure. | Subsumed by `border.py` (which localises the artefact to a power-of-two ladder from the edge, one per dilated layer) and `blocking.py` (which measures block structure directly). Neither its row nor its output was ever quoted. |
| `decompose.py` | First version of the shape-vs-amplitude oracle split. | Superseded by `analyse_checkpoint.py` in the parent directory, which the README already recorded. Note it was also one of three callers handing `build_loader` an ad-hoc namespace — the contract that `getattr` protects and that commit `58a8463` broke twice. That coverage is **not** lost: `tests/test_final.py` builds exactly such a namespace (no `use_r_sp`, no `target`) and calls `build_loader` with it, which is why the comment in `cfd_resnet.build_loader` now names two callers rather than three. |

## Completed work items — moved out of HANDOFF 2026-08-13

The three-day arc that closed Level 2, retired the last architecture question, and turned
the snapshot ladder from a two-point comparison into a shape. Nothing here is current;
HANDOFF carries the verdicts and the commands.

### Four folds at a time made `snap8` affordable, and that changed the headline

`snap3` existed only because `snap8` was too expensive to finish: 15 folds sequentially on
`gpu-shd` is ~30 h and three 12 h chunks, and two earlier attempts (14597201, 14610381)
died part-way. `archer2/correction_cv_exc.slurm` runs four folds at once on an exclusive
node, one per GPU, and job **14722007** finished all 15 in **8.1 h** — `group done in
7287s (slowest fold 7286s)`, so the four ran genuinely concurrently.

Per fold-hour an exclusive node costs the same as `gpu-shd` (4× the charge for 4× the
work), so the choice is wall-clock and queue, not budget. The design constraint worth
remembering: four concurrent trainers would interleave their per-epoch lines in one log,
and `collect_runs.py` attributes epochs to folds by splitting on the `[cv] fold N/M`
marks — so each fold writes its own `train.log` and the script replays them **in fold
order** at group end. That is also why an in-progress exc job's log looks empty.

With `snap8` affordable it beat `snap3` (paired −0.0420, CI [−0.0816, −0.0024], 10/15) and
became the training set. **"Three rungs is enough", carried in HANDOFF since 2026-08-03,
was retracted on that measurement.**

### The rung-density curve: flat until eight

`snap4` (14730726) and `snap5` (14714355 + 14720205) were built to find out whether the
snapshot gain was monotone in ladder depth. All four sweeps, 15 folds, identical
partitions verified 15/15 each:

| rungs | plateau | paired vs 3 rungs |
|---|---|---|
| 3 | 0.5928 | — |
| 4 | 0.5948 | +0.0226, CI [−0.0292, +0.0744] |
| 5 | 0.5839 | +0.0036, CI [−0.0725, +0.0797] |
| 8 | **0.5530** | **−0.0420, CI [−0.0816, −0.0024]** |

Neither 4 nor 5 separates from 3, from each other, or convincingly from 8 (snap4 vs
snap8: robust +0.0646, CI [−0.0074, +0.1366], *not* separated; damped +0.0618, CI
[+0.0014, +0.1222], separated — a knife-edge, recorded as one). **The effect has a
threshold, not a slope.** The two-point comparison would have supported "more rungs help",
which the three intermediate sweeps show is wrong. Locating the threshold between 5 and 8
would need a 6- or 7-rung sweep and was not attempted.

### The dilation reach test — the last architecture question, and a null

HANDOFF carried this from 2026-08-06 as the one architecture variant genuinely untested,
and as the reason the width-256, depth-8 and padding nulls did not close the question they
appeared to. The argument was specific: `DEFAULT_DILATIONS` wraps at index 6, so the
earlier depth-8 arm gave blocks 7 and 8 dilations 1 and 2 and moved the receptive field
only **257 → 269 px** — a capacity test wearing a reach test's clothes. Motivation,
measured on a 1024² sample: the correction's rms radius is **284 px** against a 257 px
receptive field, and the prediction came out **2.7 % broader**, with the error on the
blob's flank rather than the border.

Job **14725224** ran it properly: depth 8 with `1:2:4:8:16:32:64:128`, receptive field
**1025**, confirmed in the `[config]` banner rather than assumed. Paired against 14722007
on identical folds: **−0.0070, CI [−0.0477, +0.0337], 8/15 better. A null.** Reach was not
the limitation, and the 284 px argument does not survive its own test. Four architecture
nulls in a row; the ladder is closed.

`--dilations` was added as a FLAG rather than a wider `DEFAULT_DILATIONS` because dilation
changes no parameter *shape*: a checkpoint trained under one schedule loads cleanly under
another and scores a different receptive field with nothing erroring. Widening the default
would have retroactively re-interpreted 14640469 and 14646356.

### `--min-side 0`: the cost is definitional, not a training effect

Job 14699919, 12 of 15 folds — the resume dropped `MIN_SIDE` and folds 12–14 ran at 64,
which incidentally re-confirmed the σ ≈ 0.019 re-run floor at −0.0177 ± 0.0349. Paired
against the snap3 best: robust **+0.0363, CI [−0.0037, +0.0764] — not separated**; damped
+0.0553, CI [+0.0052, +0.1054]. **But on the five grids both sweeps carry, +0.0029.**

The whole headline penalty is 32² joining an equal-weight average of six grids at median
**0.679** against 0.356–0.595 for the others. So including the small grids does not harm
training; the metric simply weights a harder grid equally. `--min-side 64` stays, but for
that reason rather than the one `diagnose_residuals.py` originally gave.

This was only visible because `paired_cv.py`'s grid list had been hardcoded `64…1024`, so
32² — the grid the ablation exists to add — was absent from the per-grid table while still
counting toward the robust headline. Fixed the same day.

### Scoring 2048² needed different hardware, not more patience

`analyse_checkpoint.py` hardcoded `torch.device("cpu")`, on the reasoning that scoring is
one forward pass per pair and needs no GPU slot. That holds to 1024² and breaks at 2048²:
a 12 h serial job with 32 GB scored the validation split and **none of the nine test
pairs**. The trunk's dilations reach 32, and a dilated convolution over 4.19 M pixels
falls off the CPU's fast path — it does not scale with pixel count, it degrades. A local
probe at 2048² was still inside a single forward pass after 13 minutes at 9.1 GB RSS.

Two changes: `--device cuda`, on which the same nine pairs take minutes; and
`transfer_chunked.py`, which runs one subprocess per (grid, Re) group so a wall-clock kill
keeps what finished. Chunking is not an approximation —
`diagnostics/chunked_equivalence.py` measures 0.8149890618 chunked against 0.8149890243
whole on 34 pairs, largest per-pair relative difference 5.1e-07, four orders below the
paired noise floor.

### Five tools that read the wrong file (2026-08-11 → 13)

One class of bug, five instances, all found by using the tools rather than by reading
them. Recorded because the shape recurs: **a name or a path hardcoded in a reader, and a
new writer that does not match it.**

1. `correction_cv_exc.slurm` writes `logs/cfd-cv-exc-<job>.out`; `cv_readout.py` and
   `paired_cv.py` opened `cfd-cv-gpu-<job>.out` by exact name. `cv_readout` skipped the
   log, so every log-derived column came back `None` — then crashed, because
   `dict.get(key, default)` returns `None` when the key is PRESENT with value `None`.
   `paired_cv` lost the held-out Re, which downgraded its partition **check** to a warning
   and let two sweeps be compared without verifying they held out the same folds.
2. `cv_chain.py` counted `runs/*_cv15f*/best.json` from **any** sweep, so a fresh
   `dataset_snap5` chain found folds 0–14 already present across ten unrelated jobs and
   declared the sweep complete without submitting anything. The fold directory name
   carries the job id and fold index and nothing about the configuration, so the
   configuration has to come from each job's own banners — and that needed three layers:
   the `[cv]` banner; the trainer's `[config]` banner where they overlap (14653101 ran
   `--no-convergence-feature` and scored above 7.0, but its `[cv]` line predates the
   `convergence=` field and 1 is the default); and `best.json`'s `per_grid` keys for
   `min_side`, since banners before 2026-08-11 have no such field and 64 is the default.
   Note the collision the second layer walks into: `params` is the PARAMETER COUNT in the
   trainer's banner and the use-params flag in the slurm one.
3. `collect_runs.py` globbed `logs/*.out` with no filter, so utility jobs rsynced from the
   work root — indexing, acceptance, cache warming, transfer scoring — each became a run
   with `(not recorded)` for its dataset.
4. Its Transfer sheet counted `transfer_<sweep>__g<grid>_re<re>.json`, the per-chunk
   intermediates `transfer_chunked.py` merges, as nine extra single-pair rows per
   checkpoint beside the merged one.
5. **Folds still training were pooled with finished ones.** `best.json` is rewritten at
   every improvement, so a fold at epoch 16 has a complete, parseable file holding its
   best-so-far and is indistinguishable by content from a finished fold. `shrink.json` is
   the marker that works — written once, after the final epoch and the shrink calibration.
   Before the fix, three unfinished folds turned a difference that does not separate into
   one that appeared to.
