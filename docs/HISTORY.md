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
