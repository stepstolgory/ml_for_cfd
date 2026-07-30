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

### What the model is for, and how success is judged (from the supervisor, 2026-07-29)

Take a **converged** single-precision field and promote it as close to double precision
as possible. Three levels, each strictly harder; the more that land, the better.

| Level | Claim | Status |
|---|---|---|
| **1. Interpolation** | Improve at Re inside the sampled range (bounds −1, 0 … 3.7) and scales 2–32 | **MET.** Leave-one-Re-out (job 14551869), 15 exhaustive folds: plateau **0.831**, 95% CI **[0.712, 0.949]**, entirely below 1.0. 12 of 15 Re improve |
| **2. Extrapolation** | Improve with Re = 3.7 held out; at 2048²; better still on a non-32-base grid such as 1000×1000 | `--held-out-re-values` now exists for the Re part. 2048² and 1000×1000 need new sweeps |
| **3. Transfer** | Same method and architecture — **not** the same weights — on a different geometry: holes moved, or one removed | Not started. Needs a sweep with different `-wrbase/-wbbase/-hbase/-bbase` |

**Any improvement over single precision counts.** The supervisor's framing is that a
correction which reliably lowers the error is a "free" upgrade to the simulation output,
so the bar is the improvement ratio below 1.0 — not some particular margin below it.
That makes the *reliability* of the improvement the thing to establish, which is why the
fold-to-fold spread matters more here than the central value.

**This reframes the 5-fold CV result.** Five-fold removes 3 of the 15 interior Re at a
time, and when those land adjacent it leaves a 0.5-wide hole. Level 1 deployment trains
on all 15, so a new Re is at most 0.125 from one the model has seen — half the distance
it already handles. **The 5-fold number (1.0324) is therefore pessimistic for Level 1**,
and leave-one-Re-out (`--cv-folds 15`, 15 interior values) is the protocol that matches
the actual claim. Even that is ~2× harder than deployment, so it is a conservative
estimate rather than a flattering one.

**That reframing was written before the run and it held: 0.7962 best-epoch, 0.8307
plateau (job 14551869).** Note the conservatism argument still applies on top — the
quoted interval is for holding out a Re entirely, while deployment interpolates at half
that distance, so 0.83 is an upper bound on the error a deployed model would make.

**A technical risk specific to Level 2, worth knowing before the 2048² sweep is run.**
The network is fully convolutional with normalised coordinate planes, so the *shape*
head transfers to any resolution by construction. But the model conditions on
`log2_scale`, and the trained range is scales 1–32, i.e. log2 0–5. 2048² is scale 64 →
log2 **6**, outside it: the amplitude head would be extrapolating on a conditioning
feature it has never seen, and the true amplitude grows ~4× per doubling. 1000×1000 is
the *safer* extrapolation test despite sounding harder — scale 31.25 → log2 4.97, inside
the range. The measured N²·ε ladder (5/20/95/458/1928/5459 eps across the five grids)
is a candidate structural prior: impose that scaling on the amplitude head rather than
asking it to learn the extrapolation.

## How this project is worked on — show the numbers, commit the script

A standing rule, set by the user on 2026-07-29 and binding on anyone (or anything)
continuing this work:

> **Do not report only the conclusion. Show the numbers it rests on, and put any script
> that produced a cited number into the repo rather than a scratch directory.**

The reason is specific rather than stylistic. On 2026-07-29 an audit of "what metrics
have been kept hidden" found six. Four — `train_robust`, `log10(res/sp)` mean and std,
`damped_mean` — were being *parsed* by `collect_runs.py` and then silently dropped from
its output columns. Two had never been computed at all despite being used to justify
recommendations: the plateau statistics, and the oracle decomposition that decides which
head is limiting. Surfacing them changed two conclusions immediately. Separately,
"plateau noise ±0.05" had been stated from eyeballing when the measured value was 0.0065
— out by a factor of ten.

This project has been bitten four times by recorded values not matching produced values
(see "Four silent drifts"), so an unrecorded measurement is a real cost, not untidiness.

**In practice:**

- Cite a number → show it, and store it somewhere durable.
- Any diagnostic whose output gets quoted belongs in `machine_learning/diagnostics/`,
  indexed in that directory's `README.md` with which dataset it ran against and whether
  the finding still stands. Not in `~/.cache`, not in `/tmp`.
- Say plainly whether a value was **measured**, **inferred**, or **estimated**. Never
  present an eyeballed figure as measured.
- When building any summary artefact, check that everything parsed is actually surfaced.
  That is the exact bug that hid `train_robust`.
- Prefer regenerable artefacts over transcribed ones. `docs/ml_run_log.xlsx` is rebuilt
  from the tracked logs by `collect_runs.py`; `diagnostics/cv_readout.py` reads
  `best.json` rather than numbers typed in from a terminal.
- Quote the spread, not just the central value — and say which protocol produced it,
  because §3.14 of `model_fixes_explained.md` shows the same data and architecture giving
  1.0324 or 0.7962 depending only on the fold structure.

---

## READ THIS FIRST — status as of 2026-07-29 (evening)

**Both convergence problems are FIXED, verified, and merged. Use
`dataset_spdpconv`.** The DP reference issue (2026-07-28) and the SP window-mode
issue (2026-07-29) are both history; the sections below are kept for their reasoning,
not because anything is outstanding.

> ### Added 2026-07-29 (late) — four measurements on `dataset_spdpconv`, one of which reorders the roadmap
>
> Every diagnostic in `machine_learning/diagnostics/` hardcoded Machine B's absolute
> paths, so none of them ran on Machine A and none of these could be checked there.
> They are repo-relative now and take `CFD_DATASET`; the four owed re-runs then gave:
>
> 1. **The Poisson solve now beats the ResNet by four orders of magnitude.** `∇²ĉ = −r_sp`
>    reproduces the correction to **1e-4 at every grid**, against 3.70 at 1024² on the old
>    data and **0.821** for the trained model. The "explicit Poisson solve is not viable"
>    verdict in this file is **retracted**. It closes exactly only on the 6 irrotational
>    pairs, so **the `zet` dump is now the highest-value experiment available** — it is the
>    one thing that decides whether this carries to Re ≥ 0.
> 2. **The DP reference is essentially exact.** `‖ψ_dp − ψ_true‖ / ‖c‖` at 1024² went
>    **3.70 → 5.8e-05**. The correction target is now the *whole* of the SP field's error
>    (198.34 of 198.35), not 24 % of it.
> 3. **The amplitude is a smooth unimodal function of Re**, spread 4.5× at 1024², peaking
>    at Re = 1.25. The two-decade "bimodality" is gone, and so is the argument that no
>    smooth function of (Re, scale) could express the target.
> 4. **`--min-side 64` re-confirmed** on the final dataset, and the N²·eps ladder is clean
>    (5.0 / 20.0 / 95.1 / 458.2 / 1928.4 / 5458.6).
>
> Separately, the **CV fold reproducibility worry was a false alarm** — it is `--seed 42`
> versus `config.SEED = 0`, not numpy. See "What is NOT done" §1.
>
> ### Added later the same evening — the leave-one-Re-out sweep landed
>
> **Level 1 is met**: plateau **0.8307**, 95% CI **[0.712, 0.949]**, entirely below 1.0.
> The "the correction does not currently work" verdict from the 5-fold sweep is
> superseded — that sweep was answering a harder question than the project asks. Details
> and caveats in the box at the top of the next section.
>
> `diagnostics/cv_readout.py` had its interpretation **hardcoded for the 5-fold run** and
> reported 0.796 as being "ABOVE" 1.0 and "clearly harmful", with a 95% t for 4 degrees
> of freedom applied to 15 folds. Its verdicts are computed from the data now, and it
> reports the plateau alongside the selected number.

> ### LEVEL 1 IS MET — leave-one-Re-out, job 14551869 (landed 2026-07-29, 19:32)
>
> 15 folds, exhaustive over the interior Re, `PADDING=zeros`, width 64, on
> `dataset_spdpconv`. Read it with
> `python diagnostics/cv_readout.py --job 14551869`:
>
> ```
> best-epoch  0.7962 +- 0.2135   95% CI [0.678, 0.914]    3 of 15 folds >= 1.0
> plateau     0.8307 +- 0.2143   95% CI [0.712, 0.949]    3 of 15
> damped      0.7436 +- 0.1787   95% CI [0.645, 0.843]    2 of 15
> ```
>
> **All three intervals sit entirely below 1.0, so the correction helps.** The plateau
> is the one to quote — it is not selected on the split it is reported on — and its upper
> bound is 0.949. 12 of 15 held-out Reynolds numbers improve.
>
> **This, not the 5-fold below, is the number that matches the claim.** Level 1 deploys a
> model trained on all 15 interior Re, so a new Re is at most 0.125 from one it has seen;
> leave-one-out holds that structure and leave-3-out does not. This file predicted the
> direction before the run and the size of the effect turned out right too — see "The gap
> hypothesis made a quantitative prediction" below.
>
> **Selection bias is smaller than this file has been assuming**: −0.0344 on average
> (range −0.003 to −0.124), against the −0.072 quoted as the worst case. It does not
> change any verdict here.
>
> ### The 5-fold sweep (job 14550702) — still the noise floor, no longer the verdict
>
> Five folds, `PADDING=zeros`, on `dataset_spdpconv`:
>
> ```
> robust  1.0324 +- 0.2544   95% CI [0.717, 1.348]   3 of 5 folds >= 1.0
> damped  0.9303 +- 0.2313                            2 of 5 folds >= 1.0
> ```
>
> ~~**The correction does not currently work.**~~ **Superseded.** What this sweep
> measures is leave-*three*-out, which is a harder question than the project is asking,
> and it answered that question correctly. Its lasting contribution is the fold-to-fold
> spread (§3.13 of `model_fixes_explained.md`), which is unchanged: 0.2544 there, 0.2135
> at leave-one-out.
>
> Note the 15-fold mean is 0.236 below the 5-fold one, which is **less** than the 2·sd
> resolution limit this file quotes (0.43). That rule is for comparing configurations and
> does not apply here: the two sweeps answer different questions, and the Level 1 claim
> rests on the 15-fold interval on its own, not on a comparison. Treating it as a
> difference of means rather than of single measurements, the standard error of the
> difference is ≈0.126, i.e. ~1.9σ — suggestive, and not what the claim depends on.
>
> **The single split's 0.7749 was a favourable draw** — 1.01 sd below the CV mean, not a
> result. Read the whole of the baseline section below with that in mind.
>
> **The fold-to-fold sd of 0.254 sets a resolution limit near 0.51**, and *every*
> comparison this project has made is far inside it: depth 6 vs 8 (0.019), mse vs both
> (0.098), the data fix (0.027), the selection bias (0.072). All noise. This does not
> retract the *reasons* for those changes — the DP reference really was unconverged, and
> that was established physically, not from the metric — but no run-to-run difference
> quoted anywhere in this file was ever measurable on one split.
>
> **γ was 0.75–0.90 on every fold**, never 1.0. The single split fitted 1.00 and that is
> reported below as "the amplitude head is well calibrated". It is not: across folds it
> consistently over-predicts, and damping helps every time.
>
> > **Partly retracted by the 15-fold sweep.** There γ spans 0.80–1.05: 11/15 below 1.0,
> > **3/15 above** and 1 exactly 1.0. So it over-predicts *usually*, not *consistently* —
> > on three folds the fitted γ asked for the correction to be **amplified**, and on four
> > folds damping made validation worse. Damping still earns its keep on average (0.7962
> > → 0.7436) and tightens the spread (0.214 → 0.179).
>
> **The model is overfitting**, val/train robust 1.12–2.32, mean 1.64, against train
> 0.638. 453k parameters on 70 training pairs. *(At leave-one-out: mean 1.43, range
> 0.72–2.11, train 0.559 against val 0.796, 80 training pairs. Still overfitting, less
> severely — so capacity reduction remains live, which is what the capacity sweep tests.)*
>
> **The strongest signal, and the most actionable:** `corr(widest interpolation gap in
> Re, robust) = +0.87`. The three folds that remove two *adjacent* Re values — leaving a
> 0.5-wide hole — average 1.19. The two that leave every held-out Re with an immediate
> neighbour in training (0.25 gap) average 0.79. The model interpolates between
> neighbouring Reynolds numbers and cannot bridge 0.5. With n = 5 and the gap taking
> only two values this is a 3-vs-2 comparison (p ≈ 0.06), and it is confounded with mean
> held-out Re (r = −0.84) — but it is the one hypothesis that suggests a cheap test:
> **halve the Re spacing**. Full analysis: `machine_learning/diagnostics/cv_readout.py`.
>
> > ### The gap hypothesis made a quantitative prediction and it landed
> >
> > The gap-0.25 subgroup above averaged **0.79**. Leave-one-out gives every fold a
> > 0.25 gap by construction, and it scored **0.7962**. That is an out-of-sample
> > prediction to two decimal places, from a hypothesis that was p ≈ 0.06 on a 3-vs-2
> > comparison.
> >
> > What makes it evidence rather than coincidence: *within* the 5-fold sweep the
> > gap-0.25 and gap-0.5 folds trained on **the same 70 pairs**, so that subgroup
> > difference was not confounded with how much data the model saw.
> >
> > The honest caveat: leave-one-out also trains on **80** pairs rather than 70, so the
> > full 1.0324 → 0.7962 move is *not* attributable to gap alone. Both effects push the
> > same way and this sweep cannot separate them. `cv_readout.py` now refuses to report
> > the gap correlation as meaningful within the 15-fold sweep, because the predictor is
> > constant there (all gaps 0.25) — it can only be tested across sweeps.
> >
> > **Halving the Re spacing is still the cheap test**, and it is now better motivated:
> > it predicts the 0.5-gap folds should move to ≈0.79 as well.
>
> **Cost is no longer a constraint.** All five folds ran in **53 minutes** on one GPU
> (~10 min/fold, ~9.6 s/epoch against 185 s/epoch on CPU — 19× faster). The 12 h
> walltime request is 13× more than needed.
>
> ### Both jobs have landed and been read
>
> - **Leave-one-Re-out** — **`14551869`.** 15 folds in 2 h 09 (~8.6 min/fold). Beat
>   1.0324 as predicted; see the box at the top of this section.
> - **Capacity sweep** — **`14551943`, read 2026-07-30.** All 20 runs, 3 h 22.
>   `diagnostics/capacity_readout.py` is the analysis; re-derive with
>   `python diagnostics/capacity_readout.py --job 14551943`.
>
> **CAPACITY: BIGGER IS BETTER, monotonically, and it has not plateaued.** Paired
> against width 64 on the shared folds, positive meaning worse:
>
> ```
> width  16   +0.6205 +- 0.3228   95% CI [+0.220, +1.021]   5/5 folds agree   WORSE
> width  32   +0.1023 +- 0.1266   95% CI [-0.055, +0.259]   3/5           not separated
> width 128   -0.3032 +- 0.1635   95% CI [-0.506, -0.100]   5/5 folds agree   BETTER
>
> means      1.6712 / 1.1530 / 1.0507 / 0.7475   for 16 / 32 / 64 / 128
> ```
>
> The **pairing** is what makes this resolvable. Unpaired the noise floor is ~0.43 and
> none of these separates; paired, the fold-to-fold variation cancels and the 128-vs-64
> interval excludes zero. Width 64 reads 1.0507 here against `14550702`'s 1.0324 on the
> same protocol — a useful check that nothing drifted between the jobs.
>
> **This kills the "do not add capacity" advice**, which this file carried until now, and
> the refutation is in the sweep's own train/val column:
>
> ```
> width      16     32     64    128
> val/train  1.85   1.60   1.70   1.64
> ```
>
> The gap is **flat across a factor of 8 in width**, and slightly worst at the *smallest*
> model — so it was never evidence about capacity. Train robust falls monotonically too
> (0.901 / 0.717 / 0.621 / 0.458): bigger models fit better *and* generalise better,
> which is the under-parameterised regime. Note this is the second time the same wrong
> conclusion was reached by a different route — §3.9 of `model_fixes_explained.md` cut the
> width on a parameter-count argument, and it was reinstated on a gap argument. Both times
> the answer was more capacity. The transferable form is §3.15 there.
>
> **Use width 128, not 64, for anything from here on.** Everything quotable in this file
> above — including the Level 1 plateau of 0.8307 — is at width **64**, so it understates
> what the current best configuration achieves.
>
> ### TODO NEXT — two jobs queued to run overnight
>
> Not yet submitted as of 2026-07-30; the GPU is wanted for other work during the day.
> `MaxSubmitJobsPerUser=2` with `MaxJobsPerUser=1`, so **submit both and they run back to
> back** in this order. Neither needs supervision.
>
> **1. Leave-one-out at width 128 — the headline number for the write-up.** ~5 h
> (15 folds × ~20 min). Level 1 is currently quoted at width 64; width 128 is ~0.30
> better on the paired 5-fold comparison, so this should land materially below 0.8307,
> and *this* is the figure to publish.
>
> ```bash
> cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,CV_FOLDS=15,WIDTH=128 archer2/correction_cv_gpu.slurm
> ```
>
> **2. Width 256, 5 folds — does capacity plateau?** ~6.7 h (cost is quadratic in width,
> so ~80 min/fold). 128 is the largest width tested, so the optimum is unbounded above.
>
> ```bash
> cd /work/e609/e609/smikoyan/machine_learning_gpu && WIDTHS="256" sbatch --export=ALL,WIDTHS archer2/capacity_sweep_gpu.slurm
> ```
>
> **Memory at width 256 is untested.** At 1024² the batch cap is already down to 2 and
> 256 doubles activations again over 128. An MI210 has 64 GB so it will probably hold, but
> if it OOMs it will do so on the first 1024² batch within a couple of minutes rather than
> six hours in. The capacity script's time guard also skips cleanly if job 1 overruns, so
> queuing both risks nothing.
>
> **Priority note.** Job 1 is worth running; job 2 is a refinement of a decision already
> made — "big enough" is satisfied by 128. If time is short, **drop job 2 rather than job
> 1**, and spend the slot on Levels 2/3 or the `zet` dump instead. The Poisson result (an
> explicit solve at ~1e-4 against the model's 0.821 on the irrotational subset) is a far
> larger effect than anything in this sweep.
>
> Read them with:
>
> ```bash
> cd machine_learning && python diagnostics/cv_readout.py --job <loo_jobid> && python diagnostics/capacity_readout.py --job <cap_jobid> && python collect_runs.py --csv
> ```
>
> ### Three things the leave-one-out numbers say that the aggregate hides
>
> 1. **`robust` and `mean` are identical, fold by fold, by construction.** One held-out
>    Re means one sample per grid, so "median within grid" *is* that sample and "equal
>    weight across grids" is the plain mean. The robust aggregate — the thing built to
>    stop one pathological sample selecting the checkpoint — provides **no outlier
>    protection at leave-one-out**. It shows: Re = 1.5 scores 1.1329 with per-grid
>    `[2.16, 0.71, 0.28, 1.99, 0.53]`, and its 64² value alone contributes 0.43 of that.
>    Read the per-grid line before believing any fold's score.
> 2. **No grid fails.** Pooled over 15 folds the medians are 64: 0.669, 128: 0.588,
>    256: 0.604, 512: 0.504, 1024: 0.597, and each hurts in only 3–5 folds of 15. **The
>    256² anomaly does not survive** — the single split's 1.037 was a bad draw, exactly
>    as predicted. (This is about the *trained model*. `amp_bound.py` separately finds
>    256² is the worst grid for the amplitude *oracle*, 0.932 with the widest σ. Both
>    hold; they measure different things.) 128² is the most reliable grid, σ 0.280
>    against 0.49–0.59 elsewhere.
> 3. **The three failing folds have no identified common cause.** Re = 0.0 (1.1457),
>    1.25 (1.1019), 1.5 (1.1329). Every candidate correlation is inside the n = 15 noise
>    threshold of |r| = 0.52: held-out Re −0.237, |Re − 1.25| −0.214, 1024² amplitude
>    +0.221, curvature of the amplitude curve in Re +0.095, γ −0.417. The only
>    mechanistic story available is for **Re = 0.0**, which is the bottom of the interior
>    and whose lower "neighbour" is Re = −1, the irrotational sentinel — a physically
>    different problem, not a neighbour on the Re axis. So Re = 0.0 is really one-sided
>    extrapolation wearing interpolation's clothes, and it fails at 256² (1.92) and
>    1024² (2.00) where its amplitude is the smallest in the sweep. Re = 1.25 and 1.5
>    sit at the peak of the amplitude curve, which is suggestive and not established.

**The baseline landed: job 14545701.** `PADDING=zeros`, width 64, depth 6, 60 epochs on
`dataset_spdpconv`. It was the first run on a sound dataset — every earlier completed
run (14518655, 14519804, 14519841, 14523085) used `dataset_converged`, whose DP
reference was never converged. **Its numbers are one draw and are not quotable**; the
box above is what to quote.

```
robust 0.7749 (selected, epoch 45)    plateau 0.8470 +- 0.0065 (last 10 epochs)
mean   0.8058                          dAmp 0.190          gamma 1.00
per grid   64: 0.70   128: 0.74   256: 1.04   512: 0.46   1024: 0.94
```

**γ = 1.00 is the headline.** It was 0.70 on the broken data, meaning the amplitude head
systematically over-predicted and needed hand-tuned shrinking. No damping now improves
anything, and `dAmp` fell 0.316 → 0.190. The convergence fixes solved the amplitude
problem at the data level, not the model level.

**Three things the summary number hides.** All three are new and all three change what
is worth doing next:

1. **The correction HURTS at 256² (1.04) and is marginal at 1024² (0.94).** A robust
   aggregate of 0.77 is an average over grids that disagree about whether the model
   helps at all.
2. **The model is now generalisation-limited, not capacity-limited.** Val/Train robust
   is **1.411**, against 1.047 for 14519804, 1.073 for 14519841, 1.144 for 14523085 — a
   clean progression. The note in `archer2/correction_cpu.slurm` saying "453k params,
   still UNDERFIT, more capacity is a live option" was *correct when written* and is now
   **stale**: at 1.41 more width or depth will make 256² and 1024² worse. This reverses
   the standing advice.
3. **The selected number is optimistic by 0.072.** `best.pt` is chosen on validation and
   then reported on that same split. Every run shows it: −0.016, −0.040, −0.023, −0.041,
   −0.072. Quote the plateau, or cross-validate.

**The shape-vs-amplitude prediction in this file was wrong.** It said to expect "a hard
swing toward shape". Measured on 14545701: shape **+0.333**, amplitude **+0.217** —
**1.53 : 1**, against 1.6 : 1 before. The ratio barely moved. What actually happened is
that shape's marginal value fell (0.511 → 0.333) while amplitude's stayed flat
(0.214 → 0.217), i.e. the data fix improved the *shape* side. Note also that 256²
**inverts** the global picture: there amplitude is the binding constraint (fixing it
gains 0.410 against shape's 0.284), and its `dAmp` has sat at 0.32 in *every run on
every dataset*, unmoved by width, depth, padding, loss or the convergence fixes.

**Training has moved to the GPU partition** — see "Training on the ARCHER2 GPUs" below.
`archer2/correction_cpu.slurm` is deprecated and kept only for provenance.

**Cross-validation is running** as a single job (`archer2/correction_cv_gpu.slurm`); the
GPU QoS forbids the five-job form. It is what turns any of the above into a claim: every
per-grid figure quoted here is a median of **four** samples.

### Where to look things up now, instead of asking

| Artefact | What it holds |
|---|---|
| `docs/ml_run_log.xlsx` | Every run, every metric, five sheets. Regenerate with `python machine_learning/collect_runs.py`. |
| `machine_learning/diagnostics/README.md` | Every one-off analysis that produced a number quoted anywhere, indexed by what it measured, which dataset, and whether it still stands. |
| `machine_learning/summarise_cv.py` | Pools CV folds into a mean, a spread, and a per-grid "folds where it hurts" count. One configuration at a time — for a multi-width sweep, run it once per width. |
| `machine_learning/diagnostics/cv_readout.py` | The full reading of a CV sweep: selected vs plateau with confidence intervals, γ, val/train, per-grid, and which fold properties correlate with failure. `--job <id>`. Every verdict it prints is computed from the data — it used to assert conclusions baked in from the 5-fold run. |

### Dataset lineage — train on the last one

| dataset | state |
|---|---|
| `dataset_5e6` | tol 5e-6. Coarse-grid residuals are genuine white rounding noise. Historical. |
| `dataset_converged` | tol 1e-8, window mode both precisions. **DP never converged at ≥512²**; at 1024² it sits 3.7× further from truth than the SP→DP gap it defines. All four ARCHER2 training runs used this. |
| `dataset_dpconv` | DP fixed (point mode, 1e-11). **5 of 17 SP runs at 1024² stopped 3–5× early** on a window-mode plateau. |
| **`dataset_spdpconv`** | **both fixed. This is the one.** 102 pairs, QC clean, indexed. `--min-side 64` (unchanged throughout). |

`dataset_spdpconv` was produced locally by `scripts/merge_sp_repair.py` from
`dataset_dpconv` + `dataset_dpconv_sp32`. **It does not exist on ARCHER2** — see
"Building the dataset on ARCHER2" below; do not rsync 641 MB.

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

### What changed at 1024², and why it matters for the model

```
                     dataset_dpconv    dataset_spdpconv
residual spread          214.5x              7.9x     (other grids: 7.1-11.2)
corr(SP iters, rel)       -0.90              +0.41    (other grids: -0.21..+0.51)
amplitude sigma           0.915              0.262
```

The `log10(2) = 0.30` budget is the threshold below which a correction can help at
all. **Every grid is now inside it** (0.240 / 0.285 / 0.298 / 0.255 / 0.262); before,
1024² was 3× over. The oracle — perfect shape head, amplitude from grid size alone,
which `log2_scale` conditioning already supplies free — moves from **2.208 → 0.642**
mean over the 20 val pairs, i.e. from actively harmful to helping, with 1024²
going 8.813 → 0.837.

So the amplitude head's job has changed from "resolve a bimodal distribution nothing
in the input explains" to "refine a modest within-grid Re variation". Expect the
baseline re-run to improve substantially with no model change at all.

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

### The Poisson structure (verified, and it is why the above was findable)

The solver's fixed point (`F-MPI/jacobi_mpi.f90:25-27`) is `∇²ψ = ζ`, so with
`r_sp = ∇²ψ_sp − ζ_sp` and `c = ψ_dp − ψ_sp`:

```
laplacian(c) = (zet_dp - zet_sp) - r_sp,     c ~= 0 on the boundary
```

The boundary condition is homogeneous because `boundarypsi` builds wall values from
integer geometry × `v_infill`, so SP and DP agree to ~1e-7 against an interior correction
of ~3e-2. For irrotational runs `ζ ≡ 0` in both precisions and the identity is exact.

Confirmed: solving `∇²ĉ = −r_sp` reproduces `c` to a relative error of **0.0000** at
32²/64², **0.0003** at 128², then degrades to 0.05 / 0.49 / **3.70** — and the degradation
is *entirely* the missing `∇²ψ_dp` term, not noise (low-passing the source changes nothing,
so the error lives in the lowest modes). That is how the DP problem was found.

#### Re-derived on `dataset_spdpconv` (2026-07-29 late) — the degradation was the reference, and it is gone

`CFD_DATASET=dataset_spdpconv python poisson_check.py`, same 6 irrotational pairs:

```
  grid   ||lap(c)+r_sp||   edge/interior   SOLVE rel err    corr
    32       3.940e-05        1.894e-01        0.0003      1.0000
    64       4.244e-05        9.796e-02        0.0003      1.0000
   128       1.145e-05        5.240e-02        0.0002      1.0000
   256       1.194e-05        2.676e-02        0.0001      1.0000
   512       1.315e-05        1.381e-02        0.0001      1.0000
  1024       3.617e-06        7.005e-03        0.0001      1.0000
```

Against 0.05 / 0.49 / **3.70** at 256²/512²/1024² before. **The identity now holds to
1e-4 at every grid**, and `poisson_why.py` shows the source is not noise-limited either:
at 1024² you can discard 98 % of the modes and still score 0.0012.

**This retracts the "not viable" verdict above.** On the runs where `r_sp` is exactly
derivable, an explicit Poisson solve scores **0.0001** where the trained ResNet scores
**0.821** — four orders of magnitude better, in closed form, with no training. The
`(N/π)²` amplification argument does not bite because `r_sp` is *computed* from ψ_sp
rather than estimated, so there is no low-frequency error for the inversion to amplify.

**The caveat is the whole of the remaining question.** This holds on the 6 irrotational
(Re = −1) pairs, where ζ ≡ 0 in both precisions so `∇²c = −r_sp` has no unknown term.
For Re ≥ 0 — 16 of 17 Reynolds values — the identity carries `(ζ_dp − ζ_sp)`, and the
dataset stores ψ and never ζ. **So the single highest-value experiment available is now
the `zet` dump**, which this file has twice listed as deferred. It decides between:

- `‖ζ_dp − ζ_sp‖ ≪ ‖r_sp‖` → the correction is essentially a Poisson solve on the whole
  dataset, and the ResNet is solving in 0.8 what a DST solves in 1e-4;
- otherwise → `r_sp` is still the dominant input channel, and the vorticity difference is
  the part worth learning.

Either answer is worth more than any hyperparameter on the current list. Note this does
**not** revive the physics *loss* (job 14519841), which was tested where it is exact and
lost; the claim here is about `r_sp` as an input and about an explicit solve, not about a
penalty term.

Two consequences that already stood. The physics is right, so `r_sp` is a legitimate and
powerful input feature — it is the source term of the Poisson problem whose solution is
the target, and it explains the measured autocorrelation ≈ 1.0 and the 257-pixel
receptive field requirement.

---

## Where things stand

Branch `machine_learning`, head **`f76f823`**, on **Machine A**. Everything is
committed and the tree is clean.

> ### Continuing on Machine B — do these three things first
>
> 1. **`git push origin machine_learning` from Machine A, then pull on B.** Three
>    commits from the 2026-07-29 late session are local only: `ba0b5b9` (diagnostics
>    made machine-independent, plus the four re-derived measurements), `451a87d` (F-MPI
>    builds with local gfortran), `f76f823` (the leave-one-Re-out result and three
>    tooling fixes). Nothing below makes sense without them.
> 2. **Pull the finished capacity sweep** — see the `14551943` block above. It completed
>    on ARCHER2 and **has not been read by anyone**; what is in the repo is a mid-run
>    snapshot.
> 3. **`dataset_spdpconv` is not on Machine B.** It exists on Machine A
>    (`~/projects/data/ml_in_cfd/datasets/`) and on ARCHER2. On B, either rebuild it with
>    `scripts/merge_sp_repair.py` from `dataset_dpconv` + `dataset_dpconv_sp32` if both
>    are there, or pull the tar. Only needed to re-run diagnostics locally — the
>    committed `runs/*/best.json` are enough to re-read the CV results without it.
>
> Also machine-local and not in git: `machine_learning/_cache/` (1.5 GB of `.npy`, keyed
> by `md5(abspath)` so it cannot be copied between machines) and `runs/*/best.pt`.

The 2026-07-29 late session added the three commits listed above. Earlier that day:
`d075c0b` (`-windowsize` as a runtime solver argument, `scripts/submit_archer2_sp32.slurm`,
`machine_learning/plot_dataset_overview.py`), `0888c12` (`scripts/merge_sp_repair.py`),
`2b7f27a` + `7a39050` (docs), then `73ba52c`, `f3c86da`, `9265605` (drop pandas and
torchvision from the training path), `c4e594c`, `525bbea`, `cde7723`, `dc22403`,
`d6477ae`, `cc5b30d`, `931c5a5`, `a53f32a`, `86c71c0`, `e077531`, `67853a8`, `7f14ce7`.

2026-07-29 added `d075c0b` (`-windowsize` as a runtime solver argument,
`scripts/submit_archer2_sp32.slurm`, `machine_learning/plot_dataset_overview.py`),
`0888c12` (`scripts/merge_sp_repair.py`; `DATASET` overridable in
`correction_cpu.slurm`, defaulting to `dataset_spdpconv`) and `2b7f27a` + `7a39050`
(these docs).

The rewrite landed in `8bd9d5f`; the 2026-07-27 session added `7bc4f65` (track the
archer2 job scripts, ignore `*.pt`), `3425471` (robust selection metric, CV folds,
amplitude damping, replicate padding), `cd9420a` (`analyse_checkpoint.py`), `7b58ff9`
+ `fddb676` (these docs) and `cbfcec7` (the ARCHER2 job logs). 2026-07-28 added
`b08b63f` (`model_fixes_explained.md` restructure), **`819ef44` (the DP reference fix)**
and `6fc205c` (the depth-8 log).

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
  one, not the ~4× that pure N²·eps scaling would predict.

  **The 2026-07-28 reading of that jump is different and less comfortable.** The original
  gloss — "at 1024² the SP field is ~3% wrong, so those runs are genuinely unconverged;
  that is the regime where a correction is worth having" — took the SP↔DP difference as a
  measure of SP's error. It is not. On the irrotational 1024² run, measured against the
  true harmonic solution:

  ```
  ||psi_sp - psi_true|| = 254     ||psi_dp - psi_true|| = 224     ||psi_dp - psi_sp|| = 60.5
  ```

  Both fields are ~12 % wrong; their *difference* is 3 %. So the 360× jump is partly the
  DP reference falling apart, not the SP field alone, and a perfect SP→DP correction at
  1024² moves the field from 254 away to 224 away — a ~12 % accuracy gain while being
  scored on reproducing a 60.5-magnitude difference.

  **Re-measured on `dataset_spdpconv` (`dp_quality.py`, 2026-07-29 late) — this is now
  fixed, and by a wider margin than expected.** Irrotational runs, distance to the true
  harmonic solution:

  ```
    grid   ||c|| (sp->dp)   ||dp - true||     ratio   ||sp - true||
      32       1.9172e-04      6.5689e-08   3.4e-04      1.9178e-04
     128       4.5821e-02      8.0167e-06   1.7e-04      4.5829e-02
     512       1.1586e+01      1.0144e-03   8.8e-05      1.1587e+01
    1024       1.9834e+02      1.1454e-02   5.8e-05      1.9835e+02
  ```

  The ratio at 1024² went **3.70 → 5.8e-05**, a factor of 64 000. And the reading that
  mattered inverts: `‖ψ_sp − ψ_true‖ = 198.35` against `‖c‖ = 198.34`, so **the target
  is now essentially the whole of the SP field's error**, not 24 % of it. A perfect
  correction takes the field from 198 away from truth to 0.011 away, rather than from
  254 to 224. The project's headline claim — "promote a converged SP field to DP
  accuracy" — is only literally true on this dataset.

  Direct check of the same thing: `rms ∇²ψ_dp` is 2.1e-10 at 1024² against
  `rms ∇²ψ_sp` = 5.8e-5, a ratio of 3.6e-06 where the equation demands zero.
- **`cfd_resnet.py` main() now runs end to end** — this had never been exercised before,
  only its pieces. A 2-epoch dry run (`--min-side 64 --max-side 128`) completes cleanly
  and writes `best.pt`, `best.json` and `loss_curve.png` to `--out-dir`, so the
  checkpointing and plotting paths are confirmed, not just written.
- Dataset extracted and indexed: `data/datasets/dataset_converged`, 102 pairs, QC clean,
  `dataset_index.csv` written, 17 Re × 6 grid sizes.

---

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

1. **Cross-validation — now RUNNING**, as one job on the GPU partition
   (`archer2/correction_cv_gpu.slurm`). Until it lands, every per-grid number in this
   file is a median of **four** samples, and the run-to-run differences quoted are
   inside the selection bias measured above (0.016–0.072).

   The folds are disjoint and exhaustive over the interior Re — 70 train / 15 val each,
   so pooled there are 15 samples per grid instead of 4. **As actually run in job
   14550702** (read from its `[data] all folds:` line, not recomputed):

   ```
   fold 0: Re [1.75, 2.00, 2.25]     fold 3: Re [0.75, 3.25, 3.50]
   fold 1: Re [0.50, 2.50, 2.75]     fold 4: Re [1.00, 1.25, 1.50]
   fold 2: Re [0.00, 0.25, 3.00]
   ```

   > **~~`cv_folds_re` is not reproducible across numpy versions.~~ SETTLED 2026-07-29
   > (late) — it was a seed mismatch in the *reproduction attempt*, not a numpy
   > change, and the folds are fully reproducible.**
   >
   > `cv_folds_re(pairs, n_folds, seed=config.SEED)` carries `config.SEED = 0` as its
   > **default**, but `cfd_resnet.py:650` calls it with `seed=args.seed`, and
   > `--seed` defaults to **42** (`cfd_resnet.py:524`). The trainer has therefore
   > never used `config.SEED`. The local check called the function bare, got seed 0,
   > and the difference was attributed to numpy.
   >
   > Verified on this machine, numpy 2.3.5: `RandomState(42).permutation(15)` walked
   > round-robin into 5 buckets reproduces the ARCHER2 partition **exactly**, and
   > `RandomState(0)` reproduces the partition previously recorded here as "the local
   > one". A brute force over 200 000 seeds returns 42 and nothing else. The
   > `numpy.random.RandomState` streams are frozen by numpy's own compatibility
   > policy, which is why this explanation was implausible to begin with.
   >
   > `cv_folds_re` has had exactly one implementation since it was introduced in
   > `3425471`, so **a stale `create_cfd_dataset.py` on ARCHER2 is also ruled out** —
   > there is no other version it could have been running.
   >
   > Two things follow. Reproduce a partition with `--seed 42`, not `config.SEED`.
   > And do **not** make the partition RNG-independent by striding sorted Re, which
   > this file previously suggested: fold *k* would then take Re at indices *k*, *k*+5,
   > *k*+10, so every held-out value keeps both immediate neighbours in training. Given
   > `corr(widest gap, robust) = +0.87` below, that silently selects the easiest of the
   > possible partitions and would bias the CV mean optimistic by roughly 0.4. The
   > shuffle is doing real work. Still read the folds off `[data] all folds:` — the log
   > line is the record — but they are now recomputable from it.

   Re = −1 and Re = 3.7 stay in training every fold: the irrotational sentinel and the
   Jacobi stability limit, neither representative of the interpolation being asked for.
   The split is over **Reynolds numbers, not samples** — holding out a Re holds out all
   five of its grids, because a random split would put the same flow at a different
   resolution on both sides and measure the easier question.

   Note the original motivation is void: the seed-42 draw put Re = 3.25 on the 1024²
   amplitude branch boundary, but that boundary **no longer exists** (it was the DP
   stopping artefact). And do not treat 0.754 as the number CV is validating — it was
   measured on `dataset_converged` and is not quotable at all.

   One limit worth stating: any two folds share 55 of their 70 training pairs, so the
   five estimates are correlated and the across-fold spread understates the true
   variance. Better than one split, but not a rigorous confidence interval.
2. **Route A — near-stagnation SP snapshots.** Deliberately deferred; needs a solver
   change (periodic ψ dump in `F-SER/cfd_ser.f90`, recording the per-snapshot
   convergence `error`) plus a new sweep. The pairing question is *resolved on paper*:
   because the task is maximally-converged SP → maximally-converged DP, there is nothing
   to match — several near-stagnation SP snapshots all map to the one converged DP
   field, `target_i = ψ_dp_converged − ψ_sp^(k_i)`. Condition on the SP convergence error
   at each snapshot so the model knows how converged its input is.

   **Assessed 2026-07-27 as "worth doing, but not next"; downgraded further 2026-07-28.**
   The 2026-07-27 argument was that the model cannot fit the amplitude at 512²/1024² *even
   on training samples* (dAmp +0.90/+0.80/+0.83 at 512², +1.06 at 1024²), so (Re, scale)
   does not determine the answer and Route A supplies the missing variable.

   The observation was right and the diagnosis was wrong. (Re, scale) does not determine
   the answer **because the answer partly encodes where the DP reference stopped**, not
   because SP convergence state is a hidden input. Route A adds SP-side convergence
   information, which is the wrong side of the pair. **Re-assess only after the re-sweep**
   — if a converged reference makes the amplitude a smooth function of (Re, scale), Route A
   solves a problem that no longer exists.

   If it is revisited, three things to plan for: snapshots within one run are
   near-duplicates, so 30 dumps is nowhere near 30 independent samples; train/val **must**
   split on run key or it leaks; and every snapshot still targets the one converged DP
   field — it is augmentation for the converged task, not a redefinition of it.

   Note also that the solver's per-iteration `error` is a *step-size* norm
   (`‖ψ_{k+1} − ψ_k‖/bnorm`), not a distance to the fixed point, so conditioning on it is
   weaker than the original sketch assumed. The PDE residual `r_sp` is the quantity that
   actually measures distance to the fixed point.

   The sweep compute is cheap either way: the whole 102-pair regeneration was **0.88 h** on
   4 nodes before the DP fix (1024² is 0.65 h of it; everything ≤ 256² under 4 minutes).
   Expect roughly 3–4 h now that DP runs to 1e-11. The cost is the Fortran change and
   re-plumbing the dataset builder, not the compute.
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

## Training on the ARCHER2 GPUs (2026-07-29)

GPU training was blocked for weeks and is now working. The failure was always the same
import-time abort, recorded in `logs/cfd-correction-gpu-14488987.out`:

```
ValueError: numpy.dtype size changed, may indicate binary incompatibility.
Expected 96 from C header, got 88 from PyObject
```

**No venv arrangement could have fixed it.** The pandas at fault is cray-python's, at
`/opt/cray/pe/python/3.11.7/lib/python3.11/site-packages/pandas`, built against the
numpy 1.x ABI, while the `pytorch/2.9.1-gpu` module supplies numpy 2.4.4. Both halves
are system-provided and both stay on `sys.path`. The only clean fix was to stop
importing pandas on that path at all.

The surface turned out to be **one function**: `scripts/plotter.load_psi`, reached via
`data.py`. It is now `np.loadtxt` — 4.4× faster, and the correctly rounded one (it
matches CPython's `float()` on 50/50 sampled fields where `pd.read_csv(engine="python")`
matched on 23/50, so where old and new outputs differ the *old* value was the 1 ulp
error). The remaining DataFrame code in `plotter.py`/`ml_plotter.py` imports pandas
lazily. `torchvision` went too — it supplied `transforms.Compose` and nothing else — not
because it was failing here, but because it pins to an exact torch version.

Measured on a GPU node: **torch 2.9.1+rocm6.3, numpy 2.4.4, matplotlib 3.10.9,
`cuda True`, Python 3.11.7**. matplotlib is the only thing the path needs beyond torch
and numpy and the module already has it, so **no venv is required**.

> If a future change reintroduces a pandas import anywhere reachable from
> `cfd_resnet.py`, the GPU job dies at import with exactly that ValueError.
> `machine_learning/diagnostics/tests/test_final.py` guards this — it runs the trainer
> end to end with pandas and torchvision stubbed to raise `ImportError`.
>
> **That claim was half true until 2026-07-29 (late).** The import guard — the seven
> `import … OK` lines, which is the part the GPU jobs depend on — worked. The
> "end to end" half below it was written against an API `cfd_resnet.py` does not have
> (`sample["image"]`, `split_pairs(pairs, held)`, `build_loader(pairs, batch_size=…)`,
> `make_target(batch["res"])`, `batch["sp"]`) and raised `KeyError` the moment it was
> reached, *after* the reassuring output. It has been rewritten against the real
> signatures and now genuinely does a forward/backward and a reconstruct. Run it after
> any change to the training path:
>
> ```bash
> cd machine_learning/diagnostics/tests && ../../../.venv/bin/python test_final.py
> ```

### The GPU QoS shapes how work is submitted

| QoS | MaxSubmitJobsPerUser | MaxJobsPerUser | MaxWall |
|---|---|---|---|
| `gpu` | 4 | 1 | 01:00:00 |
| `gpu-shd` | 2 | 1 | 12:00:00 |
| `gpu-exc` | 2 | 1 | 12:00:00 |

**`MaxJobsPerUser = 1`** is the binding one: only one GPU job runs at a time, so
multi-job sweeps buy no wall-clock time — they only add queue waits. And
`MaxSubmitJobsPerUser = 2` rejects `sbatch --array=0-4` outright with
`QOSMaxSubmitJobPerUserLimit`, because Slurm counts array tasks individually. Hence
`archer2/correction_cv_gpu.slurm`, which loops the folds inside one 12 h job, writes
each fold's `best.json` as it goes, and stops cleanly (naming the folds left, and the
`FOLD_START` resume command) rather than being killed mid-fold.

`--time` is set to the 12 h maximum deliberately: the GPU epoch time has never been
measured, there is no `--resume`, and a wall kill loses everything after `best.pt`. Cut
it back once a run reports its s/epoch — shorter requests backfill sooner.

### Layout on ARCHER2

The GPU work lives in `machine_learning_gpu/`, a **sister** directory to
`machine_learning/`, so `config.py`'s `PROJECT_ROOT = dirname(ML_DIR)` still resolves to
`$WORK` and the shared `data/datasets/` is found without re-uploading 641 MB.

One consequence: `data.py:15` and `ml_plotter.py:19` insert `../scripts` on `sys.path`,
which from a sister directory is the **shared** `$WORK/scripts`. `plotter.py` therefore
cannot be isolated per-experiment, and a local copy cannot shadow it (the `insert(0, …)`
puts `$WORK/scripts` ahead of the script's own directory).

## Next steps

The baseline is done (14545701), both CV sweeps have landed, and Level 1 is met.
What follows is ordered by what the measurements actually support.

> ### The four things worth doing next, in order (2026-07-29 late)
>
> This ordering is **different** from the one further down this section, which was
> written when the correction was believed not to work and the open question was which
> hyperparameter to move. Two results changed it: Level 1 is met, so the question is no
> longer "does it work" but "how far does it go"; and the Poisson re-derivation found a
> closed-form method that beats the model by four orders of magnitude on the subset where
> it applies.
>
> 1. **Read the finished capacity sweep** (`14551943`). Pull it, aggregate per width,
>    compare paired against 14550702. Zero new compute — it is already run. It settles
>    the one problem that survives cross-validation (val/train 1.43).
> 2. **The `zet` dump.** ~4 solver edits plus one sweep. It decides whether the
>    correction is a Poisson solve for Re ≥ 0 as it demonstrably is for Re = −1, where an
>    explicit solve scores 1e-4 against the model's 0.821. Nothing else on this list has
>    that upside. `F-MPI` now builds locally (`451a87d`), so the change can be compiled
>    and smoke-tested before it goes near the cluster.
> 3. **`r_sp` as an input channel**, on the irrotational subset. Needs no solver change
>    and no new sweep — the source term is `∇²ψ_sp` there. A cheap partial test of the
>    same hypothesis as (2), runnable while (2) is being built.
> 4. **Halve the Re spacing.** The gap hypothesis has now made one correct out-of-sample
>    prediction, and this is its next one: the 0.5-gap folds should move to ≈0.79. It is
>    also the Level 1 story — denser sampling is what makes the interpolation claim
>    stronger — and it needs a new sweep, so it is the long-lead item.
>
> **Deliberately *not* on this list:** more width or depth (val/train says
> generalisation, and the partial sweep says cutting width is worse), the physics loss
> (tested where exact, lost), `single_error`/`single_iters` (settled), and Route A
> (solves a problem that no longer exists).
>
> **Level 2 needs a decision before it needs compute.** `--held-out-re-values 3.7`
> is ready. 2048² is *not* the safe test — scale 64 is `log2_scale = 6`, outside the
> trained range 0–5, so the amplitude head would extrapolate on a conditioning feature it
> has never seen. **1000×1000 is the safer test** (scale 31.25, `log2 4.97`, inside
> range) despite sounding harder. Either way, consider imposing the measured N²·ε ladder
> (5.0/20.0/95.1/458.2/1928.4/5458.6) on the amplitude head as a structural prior rather
> than asking it to learn the extrapolation.

### Building the dataset on ARCHER2

`dataset_spdpconv` exists only locally. Do **not** rsync 641 MB — both inputs are
already on ARCHER2 and the merge script is pure stdlib:

```bash
cd /work/e609/e609/smikoyan && python3 scripts/merge_sp_repair.py --base data/datasets/dataset_dpconv --repair data/datasets/dataset_dpconv_sp32 --out data/datasets/dataset_spdpconv
```

Then index it (`dataset.py` pulls in pandas via `plotter`, so it needs the venv):

```bash
cd /work/e609/e609/smikoyan && module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate && python scripts/dataset.py qc data/datasets/dataset_spdpconv/inputs.dat && python scripts/dataset.py index data/datasets/dataset_spdpconv/inputs.dat
```

Expect `17 psi files replaced, 17 rows replaced, 0 appended` and `102 matched pair(s),
0 problem(s)`. Anything else means the ARCHER2 inputs differ from what was merged
locally — stop and find out why.

**Warm the cache on the login node** before submitting, or the `amp_stats` pre-pass in
`main()` parses raw `.dat` text for 65 pairs up to 1024² on a compute node:

```bash
cd /work/e609/e609/smikoyan/machine_learning && CFD_DATASET=dataset_spdpconv python data.py
```

### 1. DONE — the baseline (14545701) and its decomposition

Both complete; results in "READ THIS FIRST" above and in `docs/ml_run_log.xlsx`. The two
free diagnostics both came back positive: γ fitted at **1.00** (was 0.70), and mean vs
`improvement_robust` **converged** (0.8058 vs 0.7749, against 1.4609 vs 0.8022 before) —
the 1024² outlier that motivated the robust aggregate is gone.

### 2. DONE — cross-validation

Five folds (14550702) and leave-one-Re-out (14551869) have both landed; results are in
"READ THIS FIRST". The question this section says CV would settle — **"is 256² really
failing?"** — is answered: **no.** Pooled over 15 folds its median is 0.604 and it hurts
in 5 of 15, against the single split's 1.037. The `folds where it hurts` row comes out
3–5 of 15 for *every* grid, so the variance is per-fold, not per-grid.

Read either sweep with:

```bash
python diagnostics/cv_readout.py --job 14551869
```

The historical instructions below are kept because the submit commands are still current.

#### The original plan for this step, five folds

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch archer2/correction_cv_gpu.slurm
```

One job, not five — see the QoS table above. `PADDING=zeros` by default so the CV mean
is comparable with 14545701. Read it with:

```bash
python summarise_cv.py runs/*_cv5f*/best.json
```

The specific question it settles: **is 256² really failing?** 14545701 puts it at 1.04
on four samples. Pooled over five folds each grid has 15, and `summarise_cv.py` prints a
`folds where it hurts` row — 4/5 or 5/5 means a real failure worth fixing, 1/5 means a
bad draw. It also gives the across-fold spread, which is the number that decides whether
any two configurations actually differ.

### 3. The older ordering — superseded, kept for the reasoning

> **Read the box at the top of "Next steps" instead.** This list was ordered by what
> 14545701 (one split) showed. Two of its five items have since been settled or
> reversed, marked inline below.

- **Do NOT add capacity.** Val/Train is 1.41. The depth-8 separator (`DEPTH=8` with
  `PADDING` held fixed) is still owed as a *clean* experiment, since 14523085 moved two
  variables at once, but expect it to be neutral or worse rather than better.

  > **Holding up, and the converse is now the interesting half.** Val/train is 1.43
  > across 15 folds, so the "generalisation-limited" reading stands. But the partial
  > capacity sweep says *cutting* width is much worse too (width 16 loses to 64 by
  > +0.39/+0.59/+1.22 on three shared folds), so this is not "smaller is better" — it
  > reads as capacity simply not being the axis. The finished sweep settles it.
- **The padding question**, now cheap: rerun the CV sweep with `PADDING=replicate` and
  compare against the `zeros` sweep with error bars. Two 12 h jobs, one variable.

  > Still owed and still the cleanest available single-variable test, but note it is
  > now a 2 h job per sweep, not 12 h. Ranked below the `zet` dump because the boundary
  > artefact was measured to be worth 6–10 % at the grids that dominate the metric.
- ~~**The 256² amplitude offset** is the most interesting unexplained thing in the
  project.~~ **Largely dissolved by the 15-fold sweep.** The claim rested on one split
  putting 256² at 1.037 with a 2.1× train/val gap. Pooled over 15 folds its median is
  **0.604** and it hurts in only 5 of 15 — indistinguishable from every other grid
  (3–5 of 15 each). There is no 256²-specific *model* failure to explain.

  What does survive is narrower and still worth knowing: `dAmp` at 256² has sat at
  ~0.32 in every run on every dataset, and `amp_bound.py` on `dataset_spdpconv` finds
  256² is the worst grid for the amplitude **oracle** (0.932) with the widest within-grid
  amplitude spread (σ 0.298, right at the log₁₀(2) budget edge). So the *data* at 256²
  really is the least predictable from grid size alone; the trained model just does not
  single it out. Two different quantities, and this file previously conflated them.
- **Boundary mask (was W2.1) — downgraded, and the premise was wrong.** This file and
  the plan both claimed `c = 0` on `∂Ω` exactly. Measured
  (`diagnostics/check_cv_boundary.py`): the boundary correction is **7–9 % of interior
  magnitude at 64²**, falling to 0.04 % at 1024². A hard mask is a good approximation at
  the large grids and a measurably wrong one at the small ones, and the irrotational
  runs have the *largest* relative boundary value — the opposite of the "exact for
  irrotational" claim. Worth testing as an experiment, with a few-pixel ramp rather than
  a hard zero; not the free constraint it was billed as.
- ~~**`r_sp` as an input channel still needs the Poisson numbers re-derived.**~~ **Done
  2026-07-29 late, and it is now the most promising thread in the project.** On
  `dataset_spdpconv` the explicit Poisson solve reproduces the correction to **1e-4 at
  every grid** (was 3.70 at 1024²), against **0.821** for the trained ResNet. See "The
  Poisson structure" below for the table and the caveat. **The gating experiment is the
  `zet` dump**, because the identity is only closed on the 6 irrotational pairs; for
  Re ≥ 0 the unmeasured `(ζ_dp − ζ_sp)` term decides whether this generalises. That is a
  ~4-edit solver change plus one sweep, and it now outranks every model-side item on
  this list.
- **Sweep rebalancing** (denser Re, adding 2048²) — 2048² needs `NUMITER` ≈ 2e7 and
  `-windowsize 160000`. Note the resume guard in `scripts/submit_archer2.slurm` now
  needs `RESUME=1`, which is how a >12 h sweep fits in the walltime.

See "Open threads" for the full list.

### Syncing

**Run this yourself** — ARCHER2 requires keyboard-interactive auth (SSH key *and*
password), so it cannot be automated; `ssh -o BatchMode=yes` returns
`Permission denied (keyboard-interactive)`.

From `~/summer_internship`, inside WSL. **Note `F-MPI` and `F-SER` in the list** — the
command here previously carried only `machine_learning scripts docs`, which is exactly how
the solver source was allowed to drift out of sync with the repo for weeks (see "Four
silent drifts" below):

```bash
cd ~/projects/ml_in_cfd && rsync -avz --progress --exclude='__pycache__/' --exclude='*.pyc' --exclude='build/' --exclude='_cache/' --exclude='tutorial_data/' --exclude='runs/' --exclude='logs/' --exclude='*.pdf' --exclude='*.dat' --exclude='*.pt' F-MPI F-SER machine_learning scripts docs smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/
```

(`cd ~/summer_internship` on Machine B — see the machine table below.)

`--exclude='*.dat'` was added 2026-07-29: stray `psi_*.dat` files left in `F-MPI/` by
local solver runs are gitignored, so they do not show in `git status`, but they are
30 MB and rsync does not care. With every exclusion in place the payload is 49 files,
428 KB.

**For GPU work, sync into `machine_learning_gpu/` instead** — a sister directory to
`machine_learning/`, so `config.py` still resolves the shared `$WORK/data/datasets`.
Only the training closure is needed there (7 modules plus the slurm scripts); the
tutorial and classifier files are deliberately left out, since they import torchvision,
pandas and tqdm — exactly the packages whose absence the GPU path depends on:

```bash
rsync -avz --include='archer2/' --include='archer2/correction_gpu.slurm' --include='archer2/correction_cv_gpu.slurm' --include='cfd_resnet.py' --include='config.py' --include='create_cfd_dataset.py' --include='data.py' --include='ml_plotter.py' --include='analyse_checkpoint.py' --include='diagnose_residuals.py' --include='summarise_cv.py' --include='collect_runs.py' --exclude='*' machine_learning/ smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/machine_learning_gpu/
```

`scripts/plotter.py` must go to the **shared** `$WORK/scripts/` — `../scripts` from a
sister directory resolves there, and a local copy cannot shadow it:

```bash
rsync -avz scripts/plotter.py smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/scripts/
```

Then, for a training run:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && mkdir -p logs && sbatch archer2/correction_gpu.slurm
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

## Open threads

**Updated 2026-07-29 (late).** Nothing gates this list any more. The data is fixed and
merged (`dataset_spdpconv`), the baseline is read (14545701), and **both CV sweeps have
landed** — so the cross-validation that used to gate everything is done and the
measurement error is known (σ ≈ 0.21, resolution limit ≈ 0.43).

That cuts the list rather than unblocking it. Any thread whose expected effect is under
about 0.4 in the headline metric **cannot be resolved by running it**, however cheap it
is, and most of the model-side threads below are in that range. The two items with a
plausible effect larger than the noise floor are the `zet` dump and denser Re sampling;
both need a sweep, neither needs a model change. See the box at the top of "Next steps".

- ~~**Regenerate the dataset with a converged DP reference.**~~ Done — `dataset_dpconv`,
  verified (SP 102/102 identical, DP 102/102 moved, `--min-side` unchanged).
- ~~**Fix the SP window-mode early stop at 1024².**~~ Done — `-windowsize` is a runtime
  argument scaling as N², repair sweep run at 40000, merged into `dataset_spdpconv` and
  proved against a no-early-exit control run.
- **The whole run comparison needs re-measuring** on `dataset_spdpconv`: width 32 vs 64,
  depth 6 vs 8, padding zeros vs replicate. The amplitude head does look different now
  the target no longer encodes where either solver stopped (`dAmp` 0.107–0.237 across all
  15 folds, against 0.307–0.330 on `dataset_converged`). **Width is covered by the
  capacity sweep** once it is read; depth and padding are still owed, and both are
  expected to sit inside the noise floor.
- ~~**Cross-validation**, five folds, on `dataset_spdpconv`.~~ **Done** — 14550702 (5
  folds, the noise floor) and 14551869 (leave-one-Re-out, the Level 1 number, plateau
  0.8307 with CI [0.712, 0.949]). Their `best.json` files are now tracked, so both are
  re-readable from a clean clone with `diagnostics/cv_readout.py --job <id>`.
- **The padding/depth separator** (`PADDING=zeros,DEPTH=8`) — 14523085 moved two
  variables and neither is attributable. Owed once the baseline exists.
- **An ablation with the small grids included** (`--min-side 0`), to quantify the noise
  floor for the write-up. A genuine finding, not just a bug fix.
- **Sweep rebalancing** — denser Re at large scales, and adding 2048². Deliberately
  deferred so the convergence fixes land as single variables. 2048² needs `NUMITER`
  ~1.5e7 and `-windowsize 160000`.
- **`zet` dump — now the top of this list, not the bottom.** Rejected for the physics
  *loss* and that still stands. Two independent reasons to do it anyway, the second new:
  (a) DP convergence can only be *verified* directly on the irrotational runs, because
  `∇²ψ = 0` needs no vorticity, so for Re ≥ 0 — 16 of 17 Reynolds values — confirming the
  reference is converged requires `zet`; (b) **it is the only thing standing between the
  Poisson result and the whole dataset.** `∇²c = (ζ_dp − ζ_sp) − r_sp` closes exactly on
  the 6 irrotational pairs and there an explicit solve beats the ResNet by 4 orders of
  magnitude; whether that survives to Re ≥ 0 is precisely the size of the term the dump
  would supply. Same ~4 edits; `writerawfieldfiles` is already field-agnostic, and
  `scripts/dataset.py:113` globs `psi_*.dat` so nothing downstream breaks.
- **`r_sp` as an input channel.** Verified on `dataset_spdpconv`: the residual is the
  source term of the equation whose solution is the target, and inverting it reproduces
  the target to 1e-4. The `(N/π)²` amplification objection recorded here previously does
  not apply — `r_sp` is computed from ψ_sp, not estimated, so there is no low-frequency
  error to amplify. Cheap to try on the irrotational subset without any solver change.
- **Reconcile `F-SER` with `F-MPI`.** Only the MPI solver gained `-windowsize`; the two
  are now out of step on that flag.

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

## Environment gotchas (these cost real time)

> **This project moves between two machines and they differ.** Confirm which one you
> are on before trusting anything below — `wsl.exe -l -v` and `readlink data`.

| | **Machine A** (2026-07-26, -29) | **Machine B** (2026-07-27, -28) |
|---|---|---|
| repo | `~/projects/ml_in_cfd` | `~/summer_internship` |
| distro | `Ubuntu-24.04` | `Ubuntu` |
| `data/` → | `../data/ml_in_cfd` (i.e. `~/projects/data/ml_in_cfd`) | `~/cfd_data` |
| git from Windows | **fails**, "dubious ownership" — use WSL | works |
| Python | 3.12.3, torch 2.13.0+cu130 | 3.14.4, torch 2.12.1+cu130 |

numpy 2.3.5 / pandas 2.3.3 on both. Adjust any `cd` in this file accordingly — the
rsync command below is written for Machine A.

- **The diagnostics used to run on Machine B only** — every script in
  `machine_learning/diagnostics/` opened with
  `sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")`, plus dataset
  paths under `~/cfd_data` and a `~/.cache/claude_scratch` entry that no longer exists.
  On Machine A they all failed at import, so the directory whose entire purpose is "the
  evidence is in the repo" could not produce evidence there. **Fixed 2026-07-29 (late):**
  `diagnostics/_paths.py` derives everything from `__file__`, and the sweep follows
  `CFD_DATASET`, defaulting per script to the one it originally ran on. So
  `../../.venv/bin/python poisson_check.py` reproduces the recorded number and
  `CFD_DATASET=dataset_spdpconv ../../.venv/bin/python poisson_check.py` re-derives it on
  the current data. `tests/test_deps.py` was worse than broken: its stub packages lived in
  that vanished scratch directory, so it kept passing while importing the *real* pandas,
  i.e. reporting the opposite of what it printed. It now builds the shims itself.

- **`data/` is a symlink whose target sits outside the repo, on both machines.**
  **Windows cannot follow it** — the path reports "does not exist" (Machine B) or an
  I/O error (Machine A) even though it is fine inside WSL. Anything touching `data/`
  must run inside WSL. A naive recursive `grep` from Windows will hang or silently skip
  it rather than erroring, which is worse.
- ~~**`F-MPI` does not build with local gfortran, on either machine.**~~ **FIXED
  2026-07-29 (late).** `make -C F-MPI` now works in WSL, and the built solver runs:

  ```bash
  cd ~/projects/ml_in_cfd && make -C F-MPI && mpirun -n 1 F-MPI/build/cfd.exe 1 2000 -r 1.0 -v 1.0 -tol 1e-8 -convmode window -windowsize 500 -outdir /tmp/fmpi_smoke
  ```

  The Makefile detects GNU Fortran and adds `-ffree-line-length-none`
  `-fallow-argument-mismatch` only then, so the ARCHER2 CCE build is byte-identical to
  before. Eight lines in `cfd_mpi.f90`/`cfdio_mpi.f90` run to 139–183 columns, against a
  comment at the top of that Makefile asserting the source stayed inside the
  132-column standard — the source was not rewrapped, because editing solver text to
  satisfy a build flag is the wrong risk. **This matters more than it used to:** the
  `zet` dump is now the top experiment (see "The Poisson structure"), and it is a solver
  change that until today could not be compiled before being rsynced. Four parameters
  drifted between repo and cluster precisely because nothing here was buildable.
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

0. **"READ THIS FIRST" at the top.** Two things, in this order. **(a)** Both solver
   convergence bugs are fixed and merged — use `dataset_spdpconv`, and treat every
   absolute number measured on `dataset_converged` as void. **(b)** Level 1 is met:
   leave-one-Re-out plateau **0.8307**, 95 % CI **[0.712, 0.949]**. Anything in this file
   saying the correction does not work predates that run. Nothing else here makes sense
   without both.
1. **"Results so far"** — where the numbers stood as of 2026-07-27, and which earlier
   conclusions were retracted. Read this *after* the section above, and treat every
   absolute figure as provisional. Several older sections are marked superseded in place.
2. `docs/model_fixes_explained.md` — why each change was made, with the transferable rule
   behind it. §3.9 carries the retraction of the width cut.
3. `machine_learning/diagnose_residuals.py` — the learnability gate, and the reasoning it
   encodes.
4. `machine_learning/cfd_resnet.py` — module docstring explains the three deliberate
   departures from the reference paper (dilation, no normalisation, replicate padding).
   Then `evaluate()` for the metric definitions and `calibrate_shrink()` for the damping.
5. `machine_learning/analyse_checkpoint.py` — the shape-vs-amplitude decomposition. This
   is the tool that decides what to work on next; the per-epoch log cannot.
5b. `machine_learning/plot_dataset_overview.py` — field triptychs, amplitude vs SP
   iterations, and the two-dataset reference-shift comparison. That last figure is what
   exposed the DP problem (the reference had moved further than the correction being
   learned); draw it after every regenerated sweep. PNGs are gitignored, so run the
   script rather than looking for committed images:
   `python plot_dataset_overview.py --dataset dataset_dpconv --compare dataset_converged`
6. `machine_learning/archer2/correction_gpu.slurm` — the current training path. Its
   header explains why no venv is needed, why pandas must not come back, and the hard
   GPU check. `correction_cpu.slurm` is **deprecated** but still holds the measured
   per-epoch CPU costs, why `WIDTH` defaults to 64, and why not to set `LOSS=both`.
7. `docs/ml_run_log.xlsx` — every run and every metric, five sheets (Runs, Per-grid,
   Datasets, Decomposition, How to read). Rebuild it with
   `python machine_learning/collect_runs.py` rather than editing cells. The Datasets
   sheet is the one place recording which sweeps are quotable.
8. `machine_learning/diagnostics/README.md` — every one-off analysis that produced a
   number quoted in this file, with which dataset it ran against and whether the finding
   still stands. Read it before re-running any of them: nine predate the convergence
   fixes and will now give different answers.

### Flags added 2026-07-27

| flag | default | what it does |
|---|---|---|
| `--padding-mode` | `replicate` | `zeros` reproduces runs up to 14519841 |
| `--cv-folds` / `--fold` | 0 / 0 | K disjoint, exhaustive folds over interior Re; overrides `--held-out-re` |
| `--amp-shrink` | `None` | damping γ. `None` fits it on train after training; `1.0` disables |

### Flag added 2026-07-29 (evening)

| flag | default | what it does |
|---|---|---|
| `--held-out-re-values RE [RE …]` | `None` | Validate on these exact Reynolds numbers. Overrides `--cv-folds` and `--held-out-re`, and is the **only** way to hold out an endpoint — the other two draw from the interior on purpose, so neither can measure extrapolation past the sampled range. Refuses a value that is not in the sweep, listing what is. Slurm: `--export=ALL,HELD_RE=3.7`. |

This is what the Level 2 goal needs. `--held-out-re 4` and `--cv-folds` both answer
"can it interpolate between conditions it has seen"; only this one answers "does it hold
up past the edge", which is a different and harder question.

Environment overrides in the slurm script: `WIDTH DEPTH EPOCHS LR LOSS PADDING CV_FOLDS
FOLD MIN_SIDE`, e.g. `sbatch --export=ALL,DEPTH=8 archer2/correction_cpu.slurm`.

### Solver flag added 2026-07-29

| flag | default | what it does |
|---|---|---|
| `-windowsize N` | 10000 | window width for `-convmode window`. Was a compile-time `parameter`; it sets where a run stops, so a build-time value is invisible in the data — exactly how 100-vs-10000 drifted. Must scale as N² to hold the stopping margin fixed: 10000 at 512², 40000 at 1024², 160000 at 2048². |

`scripts/submit_archer2_sp32.slurm` overrides: `OUTROOT WINDOWSIZE NUMITER CONTROL_RUN
CONTROL_RE CONTROL_ITERS COMPILER`.

**F-SER was not changed** — only `F-MPI` gained `-windowsize`, since the sweeps use the
MPI build. The two solvers are now out of step on this flag; worth reconciling if
`F-SER` is ever used for a sweep.
