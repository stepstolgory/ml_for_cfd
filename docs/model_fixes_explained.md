# Why the correction ResNet wasn't learning — and the reasoning behind each fix

This document explains what was wrong with `machine_learning/cfd_resnet.py`, why each
change was made, and — most importantly — **the general principle behind each one**, so
the same reasoning can be applied to a different problem later.

It is organised as: how the diagnosis was made → what the log was telling us → each
change with its transferable rule → the numerical argument in full → a reusable
checklist.

> **Read this first.** The sections below are written in the past tense of a diagnosis
> that was made *before* any of it had been tested on a real run. Most of it held up.
> **Two conclusions did not**, and both are stated confidently in the narrative before
> the correction appears. They are listed immediately below so you meet them before you
> absorb the reasoning that produced them.
>
> Current results, and what to run next, are in `docs/HANDOFF.md` — not here. This file
> is about *method*.

---

## 0. Corrections (2026-07-27)

Everything here was written from a static analysis of one failed run. Three runs later,
this is what survived contact.

| Claim | Status | Where |
|---|---|---|
| Small-grid residuals are float32 noise and unlearnable | **Held**, with the caveat that the cutoff is a property of the *sweep settings*, not the problem | §3.1, §4 |
| The receptive field was far too small (29 px for a global mode) | **Held** — dilation to 257 is load-bearing | §3.5 |
| Normalising the target by `rms(res)` makes the model unusable at inference | **Held** — the two-head split is load-bearing | §3.3 |
| InstanceNorm was deleting the amplitude being predicted | **Held** | §3.6 |
| 445k parameters was too many; cut width 64 → 32 | **WRONG**, then **partly re-instated.** Reverting it looked like the largest improvement so far (robust 1.0582 → 0.8022) — but see the 2026-07-29 row below: that difference is 1 sd of the measurement noise, so it was never established, and at width 64 the model is now demonstrably *over*fit (val/train 1.64) | §3.9, §3.13 |
| Their padding is periodic, so ours "must be zeros" | **WRONG.** Ruling one option out did not select another; zeros is also wrong here and leaves a measurable artefact | §5 |

### Correction added 2026-07-30 — "only the last snapshot or two are deployment-like" is a true observation and a backwards inference

Recorded on 2026-07-30 while designing the `-nsnap` convergence-snapshot dump, and used to
argue *for* a short threshold ladder: since only the near-converged snapshots share the
deployment regime, most of a long ladder is wasted storage.

**The observation held and the inference was backwards.** `diagnostics/nsnap_choice.sh`
runs one configuration at `-nsnap` 4, 9 and 16 and counts snapshots within 3× the converged
term balance in `∇²c = (ζ_dp − ζ_sp) − r_sp`: **0 of 4, 1 of 9, 1 of 15**. The thresholds
are spread uniformly in log space between the first iteration's error and `tol`, so the
last rung sits at fraction N/(N+1) of the way down — 0.80 at N=4, 0.94 at N=16. **A shorter
ladder puts its last rung further from convergence**, so cutting the count removes exactly
the snapshots the argument was trying to keep.

The transferable form: *"most of X is not useful"* does not imply *"take less X"*. It
implies "find out what selects the useful part" — here the ladder's **spacing**, which is a
different parameter from its **length**. Reaching for the count was reaching for the knob
that happened to be exposed.

Also worth noting how it was caught: the claim was written into a comment in
`scripts/submit_archer2.slurm` as settled, and only measured afterwards because the
standing rule requires a committed script behind any quoted number. The measurement took
one 32² run and about a minute.

### Correction added 2026-07-29 (late) — the correction *does* work; the five-fold sweep was answering a harder question

The box below reports cross-validation putting the headline metric at **1.0324**, i.e.
above the 1.0 at which the correction starts helping. That stands as a measurement and is
**superseded as a verdict**. Its folds held out three Reynolds numbers at a time, which
leaves a 0.5-wide hole in the variable the model interpolates along; deployment trains on
all fifteen and interpolates at most 0.125. Leave-one-out on the same data and the same
architecture gives **0.7962**, or **0.8307** stripped of selection bias, with a 95 %
interval of **[0.712, 0.949]** — entirely below 1.0.

The fold-to-fold spread, which is what the box below is really about, barely moved:
0.2544 at five folds, 0.2135 at fifteen. **So §3.13 is unaffected** — every comparison
this document draws a conclusion from is still inside the measurement error. What changed
is the sign of the headline, and the reasoning is now §3.14.

### Correction added 2026-07-29 — the comparisons themselves were unmeasurable

Cross-validation (job 14550702, five folds) put the fold-to-fold standard deviation of
the headline metric at **0.254**, so nothing below roughly **0.5** is resolved by a
single split. Every comparison this document draws a conclusion from is inside that:

| Comparison | Δ | Verdict |
|---|---|---|
| width 32 → 64 (§3.9, the "largest improvement so far") | 0.256 | ~1 sd — the *most* likely to be real of any of these, still not established |
| depth 6 → 8 | 0.019 | noise |
| mse → mse+physics | 0.098 | noise |
| broken data → fixed data | 0.027 | noise |
| best-epoch vs converged plateau | 0.072 | noise, and systematic — see §3.13 |

This does **not** retract the *reasons* for those changes. The DP reference really was
unconverged; that was established physically — the reference had moved further than the
correction being learned — and not from this metric. What it retracts is every claim
that one configuration *beat* another. The mechanism-level arguments in §3.1–3.12 stand
on their own evidence; the score comparisons attached to them do not.

The general lesson is §3.13, and it is the most transferable thing in this document.

Two things about *how* those errors happened, which are more transferable than the
errors themselves:

- The width cut shipped in the same commit as four changes that did work, so the bundle
  improved and it kept their credit for two rounds of experiments (§3.9).
- The parameter-count argument was never checked against the train/val gap, which was
  small the whole time and would have falsified it immediately (§3.9, checklist item 8).

A third lesson was learned after this document was first written and is now §3.12:
**a compound metric has to be decomposed before you optimise it.** Doing that is what
caught the width error, and skipping it is what caused a second wrong call — see the
note at the head of §3.12.

A fourth, learned last and costing the most, is §3.13: **measure the noise floor of your
metric before comparing anything with it.** One 53-minute cross-validation sweep showed
that the differences all three lessons above were argued from — and every configuration
choice in this document — sat below the measurement error. It should have been the first
experiment run, not the twelfth.

---

## 1. The situation

The model takes a single-precision (float32) streamfunction field ψ_sp and predicts
the precision-induced error field `dp - sp`, so that a cheap low-precision CFD run can
be corrected to look like an expensive double-precision one.

After 60 epochs on ARCHER2 (`model_out.txt`):

```
[epoch   1/60] train_loss=1.344702e+00 val_loss=1.120242e+00 val_relL2=1.0547
[epoch  30/60] train_loss=7.280215e-01 val_loss=7.550983e-01 val_relL2=0.8228
[epoch  59/60] train_loss=4.716551e-01 val_loss=5.556824e-01 val_relL2=0.6999
[epoch  60/60] train_loss=5.038741e-01 val_loss=6.776938e-01 val_relL2=0.7610
```

The instinct in this situation is to reach for hyperparameters: lower the learning
rate, add regularisation, train longer, make the model bigger. **That instinct was
wrong here**, and recognising why is the single most transferable lesson in this
document.

---

## 2. How the diagnosis was made

### The governing principle

> **Before you change the model, establish an upper bound on what any model could
> achieve given this data.**

A neural network learns a deterministic function from inputs to targets. If the target
contains a component that is *not a function of the input* — noise, or information the
input simply doesn't carry — that component is an **irreducible error floor**. No
architecture, no amount of training, and no hyperparameter sweep can go below it.

So the first question is never "how do I improve the model?" It is "what is the best
score achievable here, and how far am I from it?"

### Step 1 — Work out what the metric means at the degenerate solution

`relative_L2_correction` (cfd_resnet.py:203) computes:

```
relL2 = mean over samples of  ‖pred − target‖ / ‖target‖
```

Set `pred = 0`. Then `‖0 − target‖ / ‖target‖ = 1.0` exactly.

**So `relL2 = 1.0` means "predicted nothing at all".** A model sitting at 0.76 is only
24% better than a model that outputs zeros. That reframes the problem completely: this
isn't a model that's converging slowly, it's a model that has barely started.

This is why `relL2` is a far more useful metric than a bare MSE — it has a *meaningful
reference point* built in. An MSE of 0.68 tells you nothing on its own.

> **Rule:** Choose metrics with an interpretable value for the trivial solution
> (predict zero / predict the mean / predict the majority class). A metric you can't
> anchor is a metric you can't diagnose with.

### Step 2 — Look at the target itself, not the model

Instead of inspecting the network, we inspected `dp - sp` directly. Two cheap tests
determine whether a field-valued target is learnable at all:

**Test A — magnitude versus the numerical noise floor.** Compare the signal size to
machine epsilon of the precision involved:

```
32²  pair:  ‖res‖/‖ψ‖ = 1.16e-07        float32 eps = 1.19e-07
64²  pair:  ‖res‖/‖ψ‖ = 2.49e-07
```

The "signal" is the *size of one floating-point rounding step*. There is nothing else
there to predict.

**Test B — spatial structure.** A convolutional network can only exploit spatial
correlation. Measure the target's lag-1 autocorrelation and compare it to the input
field's:

```
              residual autocorr    ψ autocorr
32²  pair:         −0.07              +0.90
64²  pair:         +0.05              +0.97
512²/1024²:        +1.0000            —
```

At small grids the residual is **spatially white** (autocorrelation ≈ 0) while the
field it came from is smooth (≈ 0.9+). White noise is, by definition, unpredictable
from its neighbours — which is all a convolution ever sees.

At large grids the residual has autocorrelation 1.0000: smooth, large-scale,
structured. Completely different object.

> **Rule:** For any field-to-field regression, run these two tests on the target
> before training anything. Magnitude against the noise floor tells you if there's
> signal; spatial correlation tells you if a convnet can reach it.

### Step 3 — Check whether the answer varies across your data

It did — dramatically. Small grids: unlearnable noise. Large grids: learnable
structure. Six orders of magnitude apart in relative size.

And `make_target` (cfd_resnet.py:223) divides every sample by its own RMS, which
**forces both regimes to unit amplitude and therefore equal weight in the loss.** Half
of every gradient step was spent fitting noise.

That single fact explains the entire log:

- **train_loss falls** (1.34 → 0.50): the network memorises the noise samples, which
  it can do given 445k parameters and 82 samples.
- **val_relL2 plateaus around 0.70–0.76**: on the noise samples the best possible
  score is exactly 1.0, so those samples pin the average up no matter how good the
  model gets on the rest.
- **val_loss oscillates violently** (0.63 at epoch 47, 1.05 at epoch 46): the split
  was uniformly random, so val loss depended mostly on *which grid sizes happened to
  land in val* that run.

> **Rule:** A single averaged metric over heterogeneous data hides everything that
> matters. Always break metrics down by the natural strata of your dataset — here,
> grid size. The bimodality was invisible in the logged average.

---

## 3. The changes, and the principle behind each

### 3.1 Train only on the learnable regime — *if* there is an unlearnable one

**Symptom:** val_relL2 floors near 0.75.
**Mechanism:** where small-grid targets are float32 roundoff, the best achievable relL2
on them is 1.0, dragging the mean up.
**Fix:** add `--min-side`, and report relL2 per grid size regardless.

**Important caveat, established after the fact:** the ≥256² figure applies to
`dataset_5e6`. On `dataset_converged` — the sweep actually trained on — the residual is
smooth at *every* grid size, and the measured cutoff is **`--min-side 64`**, keeping 85
of 102 pairs rather than 51. Only 32² is dropped, and on signal-to-noise grounds rather
than because it is unlearnable in principle. See the end of §4.

> **Rule:** Excluding data that carries no signal is not cheating — it is defining the
> problem correctly. But *measure* where the cutoff is rather than assuming it, and
> re-measure when the data changes. An assumption that was true of one sweep silently
> became false for the next.

### 3.2 Split by held-out condition, not at random

**Symptom:** val loss swings 40% between adjacent epochs.
**Mechanism:** `split_pairs` (create_cfd_dataset.py:247) picks uniformly at random, so
the val set's composition — which grid sizes, which Reynolds numbers — is arbitrary and
dominates the variance.
**Fix:** hold out whole Reynolds numbers (the `held_out_re` path already exists at
create_cfd_dataset.py:239).

> **Rule:** A random split measures *interpolation* — can the model handle more of what
> it already saw. If you care about generalising to new operating conditions, hold out
> conditions. Choose the split that matches the question you actually want answered.

### 3.3 Never normalise by something you won't have at inference time

This is the most important structural bug, and the most transferable.

`make_target` divides the target by `rms(res)` — the RMS of the **true residual**. At
inference you have only ψ_sp; you do not know the true residual, so you cannot undo
this normalisation. **The model as written predicts only the *shape* of the correction
and can never produce an actual corrected field.** It could reach relL2 = 0.0 and still
be unusable.

**Fix:** a two-head model. The field head predicts the RMS-normalised *shape*; a new
scalar head predicts the *amplitude*, `log10(rms(res)/rms(ψ_sp))` — a ratio to a
quantity you *do* have at inference. Reconstruct in float64:

```
res_hat = rms(psi_sp) * 10**amp_hat * shape_hat
dp_hat  = psi_sp + res_hat
```

This has a second benefit: it removes the remaining ~2 orders of magnitude of
amplitude spread from the field loss, so the field head only has to learn shape. Two
easy problems instead of one hard one.

> **Rule:** Every quantity used to build the target must be computable from the inputs
> at inference time. Write down the inference path explicitly *before* training —
> "given only X, produce Y" — and check each preprocessing step survives it. A
> normalisation that leaks target information produces a model with a great loss curve
> and no use.

### 3.4 Give the network an input worth looking at

**Symptom:** ψ spans [−6.6, 168.6] with RMS 81. `make_input` (cfd_resnet.py:245)
divides by RMS but never subtracts the mean, so ~97% of the "normalised" input is a
constant DC offset. The stem (cfd_resnet.py:66) is a bare convolution with no
normalisation and no activation, so nothing removes it before the first block.
**Fix:** standardise per sample, `(x − mean)/std`. Additionally feed ∇ψ (the velocity
components) as extra channels — offset-free and physically meaningful.

> **Rule:** The network only sees what you hand it. If most of your input's variance is
> a constant, you've spent the representable range on nothing. Check the actual
> distribution of your inputs after preprocessing, not just their shape.

### 3.5 Match the receptive field to the correlation length of the target

**Symptom:** the model cannot represent the target even in principle on large grids.
**Mechanism:** the network is 1 stem conv + 6 blocks × 2 convs + 1 head conv, all 3×3
stride 1. Receptive field = 1 + 14×2 = **29 pixels**. On a 1024×1024 grid that is 2.8%
of the domain. But the target's lag-1 autocorrelation is 1.0000 — it is a *global*
mode, set by boundary conditions across the whole domain.

You are asking the network to predict a globally-determined quantity while showing it
a 29-pixel window.

**Fix:** dilated convolutions. Give block *i* dilation from `[1,2,4,8,16,32]`. Each 3×3
conv at dilation *d* contributes 2*d* to the receptive field:

```
RF = 1 + 2 + 4·(1+2+4+8+16+32) + 2 = 257
```

257×257 instead of 29×29 — **for zero extra parameters** and negligible extra compute.

> **Rule:** Measure the correlation length of your target, then confirm the
> architecture's receptive field covers it. This is a two-minute calculation that
> prevents months of futile tuning. Dilation buys receptive field almost free;
> downsampling buys it at the cost of resolution.

### 3.6 Don't let normalisation layers delete the thing you're predicting

**Symptom:** the model struggles to get amplitudes right.
**Mechanism:** `nn.InstanceNorm2d` defaults to `affine=False` — **zero learnable
parameters** (confirmed: 1728 + 6×73728 + 577 = 444,673, exactly the logged 445k) — and
it subtracts the per-sample mean and divides by the per-sample standard deviation at
all 12 layers. For a task where the correction's magnitude *relative to the field* is
the physics, that repeatedly discards the signal.
**Fix:** remove it. The reference paper's network (Haridas et al., their Fig. 4) has no
normalisation at all: `Conv → ReLU → Conv → ⊕ → ReLU`. If training destabilises, use
`GroupNorm`, which at least has learnable affine parameters.

> **Rule:** Normalisation layers work by *throwing away* a statistic. Check that the
> statistic being discarded isn't the quantity you're trying to predict. BatchNorm and
> InstanceNorm are defaults inherited from classification, where absolute scale is
> irrelevant — in regression it often isn't.

### 3.7 Feed the parameter the system actually responds to

**Symptom:** conditioning on (Re, scale) doesn't help.
**Mechanism:** the solver rescales Reynolds number by the grid factor:

```fortran
re = real(re_in / dble(scalefactor), wp)     ! cfd_ser.f90:264
```

So `(re=2, scale=1)` and `(re=2, scale=32)` are 32× apart physically, but the model was
handed the same Re plane for both. Meanwhile `scale` ∈ {1,2,4,8,16,32} was standardised
linearly, so its distribution is heavily skewed — and `log2_scale`, already computed at
data.py:58, was never used. And `re = -1` is a *sentinel* for irrotational flow, not a
Reynolds number, but it was standardised as though it were one.
**Fix:** use effective Re (`re_in/scale`), use `log2_scale`, and give irrotational runs
their own binary flag.

> **Rule:** Condition on the parameter the *system* responds to, not the one that
> happens to be in your config file. Read the solver/simulator to find out which that
> is. And check for sentinel values being silently treated as real numbers — this is a
> very common, very quiet bug.

> **Amended 2026-08-04, and the rule above is what forced the amendment.** `log2_scale`
> was still the config-file parameter, not the one the system responds to: the amplitude
> follows the **grid**, and `grid = 32·scale` only on sweeps with a 32 base. The feature
> is now `log2(grid_nx)`, read from the field's own shape. On every sweep to date the two
> differ by an exact additive constant that standardisation removes, so **every past
> result reproduces unchanged** — but they part company the moment `-mbase` moves, which
> is precisely when a transfer test would be reading them.
>
> A second-order consequence, measured 2026-08-06: once `scale` is not a feature at all,
> a box-size sweep has nothing left to test. See HANDOFF, "Questions that are settled".

### 3.8 Augmentation must preserve the input→target relationship

The original plan proposed random 256×256 crops to escape `batch_size=1`. That was
wrong here, and the reasoning why is worth internalising.

ψ solves an elliptic system: the value at any point depends on the entire domain and on
the inlet/outlet boundary conditions. A crop has four fake edges carrying no physical
boundary condition, and the target is precisely the large-scale mode a crop truncates.

But the decisive test is sharper than "is a crop physical?" For a fully-convolutional
network, training on a crop gives **identical gradients** to training on the full field
restricted to that crop's interior — *except* within a border band of width RF/2, where
padding fabricates data. So:

> **The test is: does the receptive field fit inside the crop?**

With dilation to 32, RF = 257 against a 256² crop. Every single pixel's receptive field
spills past the edge — the contaminated band *is* the whole crop. The two proposed
changes were in direct conflict.

**Fix:** get batching without cropping. Group same-size fields into batches (a
`BatchSampler` keyed on grid size). With 17 Reynolds values per grid size, that's
batches of 8–13 on whole, physically intact fields. Cropping is kept only as a fallback,
and then only with the loss masked to the crop interior so contaminated pixels
contribute nothing.

> **Rule:** Before augmenting, ask what invariance you're asserting. Crops assert
> "the target is locally determined". Flips assert a symmetry the physics may not have.
> Then check the mechanical condition — receptive field inside the sample — because
> even a valid invariance can be broken by an architecture that reaches too far.

### 3.9 Training loop hygiene

Smaller items, each with a short reason:

| Change | Why |
|---|---|
| `batch_size` 1 → 8–13 | 82 optimiser steps/epoch on wildly different problem scales gives extremely noisy gradients; this is the loss bouncing 0.47 → 0.60 → 0.50. |
| lr 1e-3 → 1e-4 | The paper's value. At batch size 1, 1e-3 is far too aggressive. |
| Enable the cosine scheduler | It was written and commented out (cfd_resnet.py:341). Nothing annealed the noise late in training. |
| Weight decay + gradient clipping | Standard stabilisers, absent entirely. |
| **Checkpoint the best model** | Nothing was saved. The 60-epoch run produced *no weights at all* — the experiment was unrepeatable and its result unusable. |
| `num_workers=0` → 4 | Serial data loading on a 128-core node. |
| ~~64 → 32 channels~~ | ~~445k parameters on ~39 training fields; the paper uses ~112k on 200.~~ **Wrong — reverted, see below.** |

> **Rule:** The one that actually bites is checkpointing. An experiment whose artefacts
> aren't saved cannot be built on, however good the numbers looked in the log.

#### The width cut was wrong, and how that was established (2026-07-27)

Reverting 32 → 64 channels is the largest single improvement obtained so far:

```
width 32, mse (job 14518655)   robust = 1.0582     <- correction makes the field worse
width 64, mse (job 14519804)   robust = 0.8022     <- first run that actually helps
```

The parameter-counting argument was reasonable and still wrong. 453k parameters on 65
training fields does not overfit here — measured, train loss 0.517 against val 0.584, and
the shape-head-alone score is 0.563 train / 0.628 val. The model was **underfit**, not
over-parameterised, for the whole preceding investigation.

Two things to take from it, both about method rather than about width:

> **Rule:** A parameter-to-sample ratio is a heuristic, not a measurement. The
> measurement is the train/val gap. Check it before acting on the ratio — here the gap
> was small the entire time and nobody looked.

> **Rule:** Do not ship five changes in one commit and then attribute the outcome. The
> width cut rode along with the receptive-field fix, the target reparameterisation, the
> batching fix and the split change. Those four worked; it did not, and it silently ate
> part of their gain for two rounds of experiments because the bundle as a whole
> improved things. If changes cannot be run separately, at least record which ones are
> *load-bearing hypotheses* and revisit them individually when the result plateaus.

### 3.10 Measure the thing you actually care about

`relL2` on the *normalised* correction cannot answer the real question: **does applying
this correction make the field better?** Add:

```
improvement = ‖(psi_sp + res_hat) − psi_dp‖ / ‖psi_sp − psi_dp‖
```

computed in float64. Below 1.0, the correction genuinely moves the SP field toward DP.
Above 1.0, it is actively making things worse. This is the headline number for a
write-up, and the current metric structurally cannot express it.

> **Rule:** Your headline metric should be the one a sceptic would demand. "The loss
> went down" is not the same claim as "the method works", and the gap between them is
> where most unreproducible results live.

#### Two things about that metric that only showed up once it was running

**A mean of ratios over heterogeneous strata is owned by its worst sample.** The
improvement ratio spans 0.6 to 8.8 across grid sizes. At 1024² the held-out Re = 3.25 run
sits two decades below its grid-mates in amplitude and scores 8.79 on its own, dragging
that grid's four-sample mean from 0.72 to 4.38 — and `best.pt` was being *selected* on
that mean, so the saved weights were whichever epoch was least-bad on one pathological
case. `evaluate()` now also reports `improvement_robust`: median *within* each grid, then
equal weight *across* grids. The plain mean is still reported, because it is the number
the write-up quotes.

> **Rule:** If your metric is a ratio and your data has strata, decide deliberately how
> to aggregate — and check what *selects* your checkpoint, not just what you read. An
> average is a modelling choice, not a neutral summary.

**The metric was wildly asymmetric, and nobody had looked.** Write the predicted
amplitude as a factor `f` times the truth. With a perfect shape, `improvement = |f − 1|`.
Under-predicting is bounded — as `f → 0` the correction vanishes and the score tends to
1.0, i.e. no worse than doing nothing — while over-predicting is unbounded, `f = 10`
giving 9.0. So the loss-optimal amplitude and the metric-optimal amplitude are not the
same, and the gap is free performance: one scalar `γ` damping the whole correction,
fitted on the *train* set after training (`calibrate_shrink`), improved validation in
both width-64 runs, 0.8022 → 0.7542.

> **Rule:** Work out whether your headline metric is symmetric in your prediction error.
> If it is not, the estimator that minimises your loss is not the one that maximises your
> metric, and a single calibration parameter fitted on training data will often recover
> the difference. `γ = 0` reproducing "predict nothing" exactly is what makes it safe.

### 3.11 Make sure your tests test the real objective

`smoke_test.py:117` runs the classic "can it overfit one batch?" check — but on
`psi_sp → psi_dp`, the *field*, not the residual. Since ψ_dp ≈ ψ_sp to ~7 decimal
places, that's a near-identity map: trivially learnable, and it passes whatever the
state of the real objective. **The guarantee everyone was relying on had never actually
been established for the task being trained.**

> **Rule:** An overfit-one-batch test is the best cheap sanity check in ML — but only
> if it uses the real input, the real target, and the real loss. A test on a proxy
> objective provides false confidence, which is worse than no confidence.

### 3.12 Decompose a compound metric before deciding what to fix

*Added after the fact — this section is the one that caught §3.9, and skipping its rule
is what produced a second wrong call along the way.*

The model has two heads. The field head predicts the correction's shape; the scalar head
predicts its amplitude. The improvement ratio mixes them, and **which one to work on is
not visible in the training log.**

The first attempt to answer it read the `dAmp` column — the amplitude error — saw values
above the log₁₀(2) = 0.30 threshold at the coarse grids, and concluded the amplitude head
was the bottleneck. That was wrong, and the way it was wrong is the point: it compared
per-grid *means* against a per-sample threshold, and it only ever established one side of
the comparison. Knowing that fixing the amplitude *would* help says nothing about whether
fixing the shape would help more.

The fix is to substitute each component's true value in turn and rescore
(`analyse_checkpoint.py`):

```
              predicted shape + predicted amplitude   what the log reports
              predicted shape + TRUE amplitude        what the shape head is worth
              TRUE shape      + predicted amplitude   what the amplitude head costs
```

The marginal value of fixing each head is the gap to its oracle. Measured at width 32:
shape **+0.511**, amplitude **+0.214** — the opposite of the conclusion drawn from the
column, by a factor of 2.4. Acting on it (more width, since shape capacity was the
constraint) produced the first sub-1.0 result. At width 64 the two have converged to
1.6:1 (+0.278 vs +0.174), so the answer is not stable across configurations either —
re-run the decomposition after anything that moves the numbers.

Both arms are needed because the components *compound* rather than add. With shape error
ε and amplitude factor `f`,

```
improvement ≈ sqrt((f − 1)² + f²·ε²)
```

so the amplitude factor multiplies the shape error; neither term alone orders them, and
the combined score is worse than either oracle.

> **Rule:** When a metric mixes several predicted quantities, decompose it by
> substituting the ground truth for one component at a time. The gap to each oracle is
> that component's marginal value, and *only the comparison between them ranks your
> options*. One arm of a comparison is not a ranking — it is a number that feels like one.

> **Rule:** Run the same decomposition on train *and* validation. A component that is bad
> on both is a fitting failure and wants capacity; one that is fine on train and bad on
> val is a generalisation failure, where added capacity makes it worse. Here that
> distinction reclassified an entire grid size mid-investigation.

---

### 3.13 Measure your noise floor before you compare anything

*Added 2026-07-29, after cross-validation showed that every comparison in this document
was smaller than the measurement error.*

This project spent weeks choosing between configurations on differences of 0.02 to 0.10
in the headline metric. Then one cross-validation sweep — five folds, **53 minutes** on
one GPU — showed the fold-to-fold standard deviation was **0.254**. Nothing below about
0.5 had ever been resolvable. The comparisons were not close calls; they were readings
taken with an instrument two orders of magnitude too coarse.

The failure is easy to miss because a single split produces a number with four decimal
places and no error bar attached. Nothing about `robust 0.8022` announces that rerunning
it with a different held-out set would give 1.37.

Two distinct effects, worth separating because they need different remedies:

**Resampling variance.** Which conditions land in validation changes the score by ±0.25
here. The remedy is to resample — k-fold over a *grouping* variable, not over samples —
and to compare only differences larger than about 2 sd.

**Selection bias.** Choosing the best epoch on validation and then reporting that same
split biases the result low, systematically. Measured across five runs here: −0.016,
−0.023, −0.040, −0.041, −0.072, every one in the same direction. The remedy is to report
the converged plateau, or to select on one split and report on another.

The costs are wildly asymmetric, which is the practical argument. Measuring the noise
floor cost under an hour. Not measuring it cost several rounds of experiments whose
conclusions have now been withdrawn — including one, the width cut, that was withdrawn,
acted on, credited as the largest improvement in the project, and has now been withdrawn
again from the other side.

> **Rule:** Before comparing two configurations, measure the spread of your metric under
> resampling. Quote it alongside every number. If you cannot afford to measure it, you
> cannot afford to believe the comparison either — and it is usually far cheaper than
> the experiments you are running with it.

> **Rule:** A number selected on validation and reported on that same validation set is
> not an estimate of anything. Either report the converged value, or hold out a third
> split. The bias is small, consistent, and in the flattering direction, which is the
> worst combination for noticing it.

> **Corollary, and the reason this sits next to §3.12:** decomposing a metric (§3.12)
> tells you *what* to fix; the noise floor tells you *whether you could tell if you had*.
> Both are needed. The decomposition that reclassified 256² as a generalisation failure
> was run on a single split, and cross-validation did not reproduce it — that grid was
> the single split's worst and the CV median's best-behaved. Decomposition on an
> unresolved measurement inherits the noise.

### 3.14 Cross-validate the question you are actually asking

*Added 2026-07-29 (late), after the five-fold verdict was overturned by a fifteen-fold
one on the same data and the same model.*

Five-fold cross-validation said the correction did not work: mean **1.0324**, and above
1.0 the correction is making the field worse. That was a correct measurement. It was also
the answer to a question nobody had asked.

The folds held out **three** Reynolds numbers at a time, and when the three landed
adjacent the model had to bridge a 0.5-wide hole in a variable it interpolates along.
Deployment never does that: it trains on all fifteen interior values, so a new condition
is at most 0.125 from one already seen. Leave-*one*-out is the protocol that matches
that, and on the identical data and architecture it gives **0.7962**, or **0.8307**
without the selection bias — a 95 % interval of **[0.712, 0.949]**, entirely below 1.0.

Nothing about the model changed. The verdict flipped because k in "k-fold" is not a
free tuning knob: **it sets how far the model has to extrapolate, and therefore which
question the number answers.** With a grouping variable the model interpolates along —
a Reynolds number, a temperature, a date — k controls the size of the hole you punch in
it, and the answer moves with the hole.

The tell was visible in the five-fold data and was written down at the time: the three
folds that left a 0.5-wide gap averaged 1.19, the two that left 0.25 averaged 0.79. That
subgroup difference was p ≈ 0.06 on a 3-vs-2 comparison, and it predicted leave-one-out
would score ≈0.79. It scored 0.7962.

> **Rule:** Choose k from the deployment gap, not from convention. Ask "how far from a
> trained condition will the model actually be asked to work?" and pick the k whose
> held-out geometry matches that. Five is a habit, not an answer.

> **Rule:** When fold scores vary a lot, look for a *property of the fold* that predicts
> the variance before concluding the model is unstable. Fold composition is data you
> already have and never think to use as a covariate. Here it turned "the correction
> does not work" into "the correction interpolates 0.25 and not 0.5", which is a
> different project.

Two honest limits, because this section is about not fooling yourself:

- Leave-one-out also trains on 80 pairs rather than 70, so the full 1.0324 → 0.7962 move
  is **not** attributable to the gap alone. What isolates the gap is that *within* the
  five-fold sweep both subgroups trained on the same 70 pairs.
- Leave-one-out folds share 15 of 16 training conditions, so the estimates are strongly
  correlated and the interval is narrower than an independent sample would give. The
  *point* estimate is not a sample at all — it is the exhaustive average over every
  interior condition — but the interval should be read as indicative.

> **Rule:** A metric aggregator can stop working when the fold size changes, silently.
> At leave-one-out, this project's `improvement_robust` — median within grid, then equal
> weight across grids, built specifically so one pathological sample could not dominate —
> became *identical* to the plain mean, because one held-out condition leaves exactly one
> sample per grid and the median of one number is that number. The protection was still
> in the code, still in the logs, and no longer doing anything.

---

### 3.15 A train/val gap does not tell you the model is too big

*Added 2026-07-30, after the capacity sweep contradicted the advice this document had
given twice.*

§3.9 cut the width 64 → 32 on a parameter-count argument. §0 records that as **wrong**.
Then, on 2026-07-29, the same conclusion was reached again by a different route: the
leave-one-out sweep showed val/train robust of **1.64**, this was read as the model being
generalisation-limited, and "do not add capacity — more width will make 256² and 1024²
worse" went into the handover as a recommendation.

The capacity sweep (job 14551943, four widths × 5 folds, paired) refuted it:

```
width         16       32       64      128
robust    1.6712   1.1530   1.0507   0.7475     monotonic, no plateau
train     0.9013   0.7165   0.6205   0.4582     also monotonic
val/train   1.85     1.60     1.70     1.64     FLAT
```

Width 128 beat width 64 by **−0.3032**, 95 % CI [−0.506, −0.100], with all five folds
agreeing on the sign. Width 16 was worse by +0.62. Bigger models fit better *and*
generalised better across a factor of eight in width.

The diagnostic error is visible in the last row. **The gap barely moves with capacity —
and is worst at the smallest model.** A gap of 1.64 was therefore never evidence about
over-parameterisation. It was measuring how hard the generalisation task is: 15 Reynolds
numbers, a held-out condition the model has to reach by interpolation, and a target that
grows as N². Shrinking the model does not make that easier; it just fits the training set
less well too, which is precisely what the train column shows.

Note also what made this measurable at all. Unpaired, the fold-to-fold sd is 0.21–0.25
and the resolution limit ~0.43 (§3.13), so *none* of these widths would have separated.
Every width ran the identical folds, so the comparison could be made per fold and the
fold-to-fold variation cancelled. Pairing bought roughly a factor of three in resolution
for zero extra compute.

> **Rule:** A train/val gap measures how hard the generalisation is, not whether the
> model is too big. Only the gap's *response* to capacity distinguishes those, and one
> sweep measures the response. Do not infer a cause from a single value of a diagnostic
> that has more than one cause — and if you find yourself reaching the same conclusion by
> a second route after the first was refuted, suspect the conclusion rather than
> congratulate the argument.

> **Rule:** When several configurations can share the same folds, compare them *paired*,
> fold by fold. The relevant spread is then the spread of the differences, not of the raw
> scores, and effects several times smaller than the unpaired noise floor become visible.
> Running four configurations on four different splits throws that away for nothing.

### 3.16 Pairing fixes the split — it does not fix the choice of statistic

Found 2026-08-13, drawing the snapshot-ladder figure, and it is the companion to §3.14.
That section showed the same data and architecture giving 1.0324 or 0.7962 depending only
on the **fold structure**. This is the same failure one level down: the same data, the
same architecture *and the same folds*, giving separated or not-separated depending only
on **which per-fold number you pair**.

The 8-rung ladder against the 3-rung, 15 identical leave-one-Re-out folds:

| paired on | difference | 95 % CI | folds better | verdict |
|---|---|---|---|---|
| `best_robust` (selected epoch) | **−0.0420** | [−0.0816, −0.0024] | 10/15 | separated |
| **plateau** (last 10 epochs) | **−0.0398** | [−0.0959, +0.0163] | 11/15 | **not separated** |

The point estimates agree to 0.002 and the sign never changes. What changes is the spread
of the *differences*: sd 0.0715 on the selected epoch against 0.1013 on the plateau, ~40 %
wider, which is enough to carry the interval across zero.

Two things make this worth a subsection rather than a footnote. First, the direction is
the opposite of the obvious guess: the plateau is the more *honest* statistic — the
selected epoch is chosen on validation and reported on the same split, worth −0.05 to
−0.07 — so one expects it to be the more conservative and better-behaved one. It is more
honest and **noisier**, because averaging the last ten epochs of a fold that never settled
averages ten bad epochs rather than picking the one that looked good. Second, this repo
tells you to quote the plateau in one place and quotes a `best_robust` interval as the
rung result in another, and until now nobody had noticed those were different statistics.

`diagnostics/paired_cv.py` pairs `best_robust` and `damped` only; it has never pooled the
plateau, which is why the discrepancy survived. `scripts/plot_snapshot_ladder.py` computes
both and writes both to `results/figs/snapshot_ladder.csv`.

> **Rule:** Deciding to pair is not the end of the protocol decision — you also choose
> *which* statistic to pair, and that choice can move a result across the significance
> line on its own. Fix it in advance, state it beside the number, and if two defensible
> statistics disagree, report the disagreement instead of the one that agrees with you.
> A result that depends on a choice you made after seeing the data is not a result.

### 3.17 A better estimate of the answer is not a better solution of the equations

Measured 2026-08-16, and it is the one qualification that would have been embarrassing to
discover after the write-up rather than before it. The model reduces the distance to ψ_dp by
73 % on the best fold. Fed through the solver's own fixed point `∇²ψ = ζ`, the corrected
field's PDE residual is **1.05× the uncorrected one — worse, on 51 of 51 pairs.**

The two metrics are not in tension by accident; they weight opposite ends of the spectrum.
`diagnostics/r_sp_content.py` had already measured it: the residual `r_sp` has lag-1
autocorrelation **−0.96** at 1024², i.e. it alternates sign cell to cell, while the target
`c` has **+0.9995**, i.e. it is the box's global mode. An L2 loss on `c` rewards getting the
global mode right, which is most of the norm. `∇²` is high-pass, so it discards exactly that
mode and amplifies whatever grid-scale error the prediction has. A model can therefore be
excellent on one and slightly harmful on the other **with no contradiction and no bug**.

What made this checkable rather than arguable was insisting on a floor and an oracle:

* **The floor.** A perfect ψ-correction does *not* zero the residual — it leaves
  `ζ_dp − ζ_sp`, because the correction acts on ψ and not ζ. Reading the metric against zero
  would have reported an impossible failure; the floor is 0.03–0.05, so the true correction
  is a 22× improvement and the model's 1.05 is the real gap.
* **The oracle.** Putting the *true* `c` through the identical pipeline must land on the
  floor, and it does, to four decimals. That one column proves the halo, the stencil, the
  sign convention and the floor simultaneously — and it cost nothing, because the true `c`
  was already in the batch.

> **Rule:** When a model is trained to match a reference field, "closer to the reference"
> and "satisfies the governing equations better" are *different claims*, and a
> spectrally-biased loss can buy one at the other's expense. Measure the second one
> explicitly before describing an output as physical, converged, or usable downstream. And
> when you build such a metric, give it a **floor** (what a perfect prediction still leaves)
> and an **oracle** (the perfect prediction, through the same code) — without those you
> cannot tell a real finding from a sign error.

---

## 4. Why the small grids are unlearnable — the numerical argument

Worth understanding properly rather than taking on faith.

The solver relaxes to steady state with **Jacobi iteration**: a fixed-point map applied
repeatedly until the update falls below a tolerance. Two facts interact.

**Fact 1 — Jacobi converges more slowly as the grid refines.** The spectral radius of
the Jacobi iteration matrix approaches 1 as the grid spacing shrinks; the number of
sweeps needed to reduce the error by a fixed factor grows like N² for an N×N grid. A
1024² grid needs on the order of a thousand times more sweeps than a 32² grid for the
same accuracy.

**Fact 2 — there is a smallest update the arithmetic can represent.** In float32, the
smallest change to ψ that registers at all is about eps·|ψ|, with eps ≈ 1.19e-7. Once
the per-sweep update drops below that, the iteration **stagnates**: further sweeps
change nothing, regardless of how far from the true solution it is.

Put together:

- **Coarse grid (32², 64²):** convergence is fast, so the iteration reaches the true
  discrete solution long before updates shrink to the rounding floor. Single and double
  precision land on *the same answer*, and `dp − sp` is nothing but the difference in
  final rounding — magnitude ≈ eps, spatially uncorrelated. **Unlearnable, and the
  measurements confirm it: 1.16e-7 relative, autocorrelation −0.07.**

- **Fine grid (512², 1024²):** convergence is slow, so the required per-sweep update
  falls below the float32 rounding floor while the solution is still far from correct.
  Single precision stalls; double precision keeps going. `dp − sp` is now a genuine,
  smooth solution error, orders of magnitude above eps. **Learnable, and it is exactly
  the physics the project is about.**

There's a subtlety worth noting: the solver *reports* convergence for every run,
including the stagnated ones. Its window-mode check (commit 908b594) exits when the
rolling error average plateaus — which is precisely what stagnation looks like. So
"converged" in the index means "stopped improving", not "correct". That's the right
thing for the SP side to do, but it means the convergence flag can't be used as a
quality signal.

The crossover between the two regimes is where `--min-side` should be set, and it is an
**empirical** question — hence Step 0 measures it rather than assuming 256².

### The crossover depends on how the data was generated — and this actually bit us

The measurements above are from `dataset_5e6` (tolerance 5e-6, point-mode convergence).
Running the same tests on `dataset_converged` (tolerance 1e-8, **window mode**) gives a
completely different answer:

```
                dataset_5e6 (tol 5e-6)      dataset_converged (tol 1e-8, window)
32²   rel        1.16e-07  (1.0 eps)         6.1e-07 - 2.8e-06  (5-24 eps)
32²   autocorr      -0.07  (white noise)          +0.95 to +0.98  (smooth)
64²   autocorr      +0.05  (white noise)          +0.99           (smooth)
128²  autocorr        --                          +0.999          (smooth)
```

**On `dataset_converged` the residual is smooth at every grid size** — the white-noise
regime does not exist there at all. The small grids differ only in being *smaller*,
scaling as roughly N²·eps (24 → 89 → 351 eps across 32² → 64² → 128²), which is the
condition-number law above.

The diagnostic still excludes 32², but for a **different reason**, and the distinction
is worth being precise about. Two independent tests are run: magnitude (against the eps
floor) and structure (spatial autocorrelation).

- On `dataset_5e6`, coarse grids failed **both**: at the eps floor *and* spatially
  white. Genuinely unlearnable.
- On `dataset_converged`, 32² passes the structure test easily (+0.95 to +0.98) but
  fails the magnitude test — at ~5–24× eps its signal is comparable to accumulated
  roundoff. 64² upward sits at 18–350+ eps and is clear on both counts.

So the recommendation is `--min-side 64`, keeping 85 of 102 pairs. The exclusion is now
a signal-to-noise judgement, not a statement that the target is unpredictable in
principle. That is why the diagnostic reports both numbers and flags disagreement
between them as MIXED rather than collapsing them into one score.

The reason is the tolerance. 1e-8 is *below* float32 epsilon, so a single-precision run
can never satisfy the point-mode check; window mode therefore lets it run until it
stagnates, at every resolution. Meanwhile double precision converges far closer to the
true solution than the old 5e-6 runs did. So `dp - sp` measures genuine stagnation
error everywhere, instead of collapsing to rounding noise on the coarse grids.

Two lessons, and the second is the more valuable one:

> **Rule:** A property of "the data" is often a property of *the settings that produced
> the data*. Before concluding something is intrinsic, check whether it survives a
> change in the generating configuration.

> **Rule:** This is precisely why the diagnostic gate runs *before* the training job
> rather than after it. The plan carried `--min-side 256` as a reasonable-looking
> assumption derived from real measurements — on the wrong dataset. Ten minutes of
> measurement caught it; without the gate it would have silently thrown away half the
> training set and the loss curve would have looked fine.

---

## 5. What the reference paper does differently

Haridas et al. (2022), *Applications in Energy and Combustion Science* 12, 100081 —
the same low-precision-correction idea applied to Kolmogorov-forced turbulence.

| | Their setup | Yours |
|---|---|---|
| Samples | 200 | 82 (51 after the ≥256² cut) |
| Resolutions | one (256²) | six (32²…1024²) |
| Reynolds numbers | one (4000) | seventeen |
| Parameters | ~112k | 453k — and the count was never the problem (§3.9) |
| Normalisation layers | none | InstanceNorm ×12 |
| Learning rate | 1e-4 | 1e-3 |
| Padding | periodic (their BCs are) | **replicate** (yours are Dirichlet) |

Two things to take from this.

**Their padding choice does not transfer.** Their domain is periodic, so periodic
padding is physically exact. Yours is a box with Dirichlet ψ boundary conditions
(`F-SER/boundary_ser.f90`), so periodic padding would be wrong. *Copy the reasoning,
not the setting.*

But "not periodic" was originally read as "therefore zeros", and that does not follow —
it swapped one unexamined default for another. Zero padding is *also* wrong here, for a
reason that only shows up when you look at the input the network actually receives:
`make_input` **standardises** each field, so padding with 0 pads with the domain *mean*,
whereas ψ at a Dirichlet wall takes specific non-mean values. It leaves a visible
signature — on job 14519804 the prediction error has step artefacts at a power-of-two
ladder of offsets from the edge (512² y-edges at 1, 8, 16, 32, 64; 4.5× the median
gradient; absent from the target), which is each dilated layer injecting a step at
`dilation` pixels from the border. `--padding-mode` now defaults to `replicate`.

Keep it in proportion, though: excluding a 64-pixel border and rescoring the shape head
gains 25–37% at 64²/128² but only 6–10% at 512²/1024². The contaminated band is a fixed
*pixel* width, so it dominates small domains and barely touches large ones — it helps
most where the model already performs best.

> **Rule:** Ruling out one option does not select another. "Their setting is wrong for
> us" tells you what *not* to do; the replacement needs its own argument, checked against
> what the network is actually fed after preprocessing.

**Their pure supervised approach failed — and yours is better posed.** Their §5 and
Fig. 6 report that straightforward supervised learning gave visually distorted,
physically inaccurate output, so they abandoned it for a differentiable
solver-in-the-loop scheme. That sounds discouraging until you notice *why*: their
targets are snapshots of chaotic, time-evolving turbulence, where two nearby
trajectories decorrelate exponentially. The target keeps moving, so a single-shot
supervised correction is ill-posed by construction.

**Yours is a steady state.** There is one fixed point, and the map from
"stagnated SP solution" to "true solution" is a well-defined static function. Supervised
learning is the appropriate tool for your problem in a way it wasn't for theirs.

> **Rule:** When a paper reports that an approach failed, find out whether the failure
> came from the method or from their problem's structure. The distinction decides
> whether the result applies to you.

---

## 6. Reusable checklist

For any field-to-field (or image-to-image) regression:

**Before training anything**

1. What does my metric equal for the trivial prediction (zeros / mean)? Am I beating it?
2. What is the target's magnitude relative to the numerical noise floor of the pipeline
   that produced it?
3. What is the target's spatial correlation length? Is it white noise anywhere?
4. Do 2 and 3 have the *same* answer across all subsets of my data? If not, the dataset
   is really several datasets.
5. Write out the inference path: "given only X, produce Y". Does every preprocessing
   step survive it — especially normalisations?

**Choosing the architecture**

6. Does the receptive field cover the target's correlation length?
7. Do my normalisation layers discard the statistic I'm predicting?
8. ~~Is the parameter count sane relative to the number of *independent* samples?~~
   **Is the train/val gap telling me I am overfitting?** The ratio is a heuristic; the
   gap is the measurement. Acting on the ratio without checking the gap cost this project
   two rounds of experiments (§3.9).
9. Am I conditioning on the parameter the system responds to, or the one in the config?
10. Does padding match the physical boundary conditions — *and the values the network
    actually receives after preprocessing?* Standardising the input changes what "pad
    with zero" means (§5).

**Training**

11. Is the batch size large enough for a usable gradient estimate?
12. Are the best weights actually being saved — and selected on which metric?
13. Am I logging metrics broken down by the natural strata of the data?
14. Does my overfit-one-batch test use the real input, target, and loss?
15. If I am changing several things at once, can I still attribute the outcome? If not,
    which of them are load-bearing hypotheses I will have to revisit individually?

**Reporting**

16. Is my headline metric the one a sceptic would ask for?
17. If it aggregates over strata, is it a mean of ratios? What selects my checkpoint?
18. Is it symmetric in my prediction error? If not, is there a calibration parameter I
    should be fitting on train?
19. If it mixes several predicted quantities, have I decomposed it by oracle substitution
    to find out which one to work on — *both* arms, not one?
20. Do I have an ablation isolating the change that mattered?
21. **Do I know the spread of this metric under resampling?** Is the difference I am
    about to act on bigger than it? (§3.13 — the one that would have saved the most
    time here, and the cheapest to have run first.)
22. Was the number I am quoting *selected* on the split I am quoting it from? If so it
    is biased in the flattering direction and is not an estimate.
23. **Does my validation split reproduce the gap the model will face in deployment?**
    With a grouping variable the model interpolates along, k in k-fold sets how far it
    must extrapolate — so it decides which question the number answers, not just how
    precise it is (§3.14). Getting this wrong reversed the headline verdict here.
24. If fold scores vary widely, have I tried **fold composition as a covariate** before
    blaming the model? It is data you already have.
25. **Am I inferring a cause from a diagnostic that has more than one?** A train/val gap
    is the example that cost most here — it measures the difficulty of the
    generalisation, not the size of the model, and only its *response* to capacity tells
    them apart (§3.15).
26. **Can these configurations share folds?** If so, compare them paired — the spread of
    the per-fold differences, not of the raw scores. Here that was worth a factor of
    three in resolution for no extra compute (§3.15).

---

## 7. Things worth reporting, not just fixing

**The noise floor.** "Below a grid-resolution threshold, low-precision CFD error is pure
rounding noise and fundamentally unlearnable; above it, the error is stagnation-driven,
smooth, and learnable" is a genuine statement about when ML-based precision correction
can work at all. The ablation that demonstrates it quantitatively — train with the small
grids included — is cheap now that `--min-side` is a flag, and is still outstanding.

~~**The error is bimodal in Reynolds number at fine grids.**~~ **RETRACTED — this was the
DP reference, not the flow.** The paragraph as originally written read:

> At 1024², Re = −1 and Re ≥ 3.0 sit at ‖res‖/‖ψ‖ ≈ 1e-3 while Re = 0–2.75 sit at
> 1e-2–8.7e-2 — nearly two decades apart on the same grid. At 512² the amplitude jumps
> 1.7 decades between Re = 0.25 and 0.5 and back again by Re = 1.25. This is not noise:
> it says single precision stalls for *mid*-Re flows and converges acceptably at the
> extremes, which is a physics result about where reduced precision is actually dangerous.

The measurement was correct and the object being measured was not the flow. The split
tracked **DP iteration count** (corr −0.84) rather than anything about single precision
(corr −0.12): the two "branches" were the reference runs that reached ~800k–1100k
iterations and those that stopped at ~300k–400k. Re-measured on `dataset_spdpconv`, with
both solvers converged, the same quantity at 1024² is:

```
Re        0.00  0.25  0.50  0.75  1.00  1.25  1.50  1.75  2.00
rel/1e-4   3.6   4.1   6.5   9.7  14.4  16.1  13.9  11.3   8.7
Re        2.25  2.50  2.75  3.00  3.25  3.50  3.70   |  -1 (irrotational)
rel/1e-4   6.9   5.7   4.9   4.4   4.2   4.1   4.0   |  28.3
```

Smooth, single-peaked, total spread **4.5×** instead of ~250×. The 512² "1.7-decade jump"
is a 1 % step. **What survives is the direction, not the magnitude**: single precision
does stall worst at intermediate Re, peaking around Re = 1.25, and that is still a real
statement about where reduced precision costs you. What does not survive is the
near-discontinuity.

**The modelling consequence drawn from it was also wrong, and instructively so.** The
original argument ran: the model cannot fit the amplitude even on **training** samples
(512² at Re = 0.5/0.75/1.0 gives log₁₀ errors of +0.90/+0.80/+0.83), therefore (Re, scale)
does not *determine* the answer, therefore the solver's convergence state must be added as
an input (Route A). Every step of that is sound except the conclusion. The inputs did not
determine the target — because the target partly encoded **where the reference stopped**,
which nothing computable from ψ_sp could ever reveal. Route A supplies convergence
information about the *input* run, which is the wrong side of the pair. The real fix was
in the solver's stopping rule, and once it landed the amplitude became the smooth curve
above.

> **Rule:** When a model fails on data it has already seen, stop reaching for capacity or
> regularisation. Either the inputs do not determine the target, or the target is noise.
> Both are statements about the *dataset*, and both are findings.

> **Rule, learned the hard way here:** "the inputs do not determine the target" has two
> very different cures — add an input, or fix the data-generating process — and the
> diagnosis above cannot tell them apart on its own. Ask *which object* the unexplained
> variance belongs to before deciding. It belonged to the reference solver, and a year of
> feature engineering on the input side would not have touched it.

**A negative result that saves someone else the work.** A physics-informed loss term was
tested on the subset where the governing equation holds *exactly* (irrotational, Re = −1,
where ∇²ψ = 0) and made every metric worse. Testing it where it is exact is the strongest
available form of that test, and failing there is what makes it safe to stop — it removed
a planned solver change from the roadmap. Report the weighting caveat with it, though:
the physics term's epoch-1 magnitude was 270× the data term, so the finding is "as
configured", not "in principle".
