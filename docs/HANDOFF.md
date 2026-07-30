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

> **The historical record has moved to `docs/HISTORY.md`.** That file carries the
> 2026-07-27 diagnosis, the DP-reference and SP-window-mode arc, the CPU-era cost and
> amplitude analysis, and the four silent drifts between this repo and the ARCHER2 build.
> Everything below this line is current state.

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

### Running commands: the Windows→WSL bridge eats shell syntax

The repo lives in WSL; the tooling drives it from Windows via `wsl -d Ubuntu bash -c '…'`.
**That bridge strips `$`-expansions before bash ever sees them.** The failure is silent and
looks like a bug in the command:

```
for f in a b; do head "$f"; done     ->  head: cannot open '' for reading
awk '{s+=$2}'                        ->  awk: syntax error at source line 1
git commit -m "line1<newline>line2"  ->  pathspec 'line2' did not match any file
```

**So: write it to a file and run the file.** Do not attempt it inline first and then fall
back — that wastes a round trip every time, which is exactly what this note exists to stop.

| Needs | Do |
|---|---|
| a shell variable, a loop, `$@`, `$1` | write a `.sh`/`.py` and run it |
| `awk` with field refs (`$1`, `$2`) | same — or use python |
| a heredoc | same; heredocs do not survive the bridge |
| a multi-line commit message | write it to a file, `git commit -F <file>` |
| one command, all values literal | inline is fine: `bash -c 'head -3 /abs/path/file'` |

Use `bash -c`, not `bash -lc`. Write scripts with the `Write` tool straight to a
`\\wsl.localhost\Ubuntu\…` path, or into the scratchpad and `cp` them across.

One more trap in the same family: **git's index lock collides with an open editor.**
Neovim's git plugin polls `git status` continuously, so `git add`/`git commit` intermittently
fail with `Unable to create '.git/index.lock'` while a file is open in nvim. The lock is
transient, not stale — retry once rather than deleting it, and check `pgrep -a git` before
ever removing it by hand.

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

**Cross-validation is done** — five folds (`14550702`) and leave-one-out (`14551869`),
both as single jobs, since the GPU QoS forbids the multi-job form. It is what turned the
numbers above into claims. Anything in this file quoting a per-grid figure as a median of
**four** samples is describing the superseded single split, not the current evidence.

### Where to look things up now, instead of asking

| Artefact | What it holds |
|---|---|
| `docs/ml_run_log.xlsx` | Every run, every metric, five sheets. Regenerate with `python machine_learning/collect_runs.py`. |
| `docs/HISTORY.md` | The reasoning behind conclusions that have been settled, superseded or retracted. Split out 2026-07-30. Nothing in it is current — go there for *why*, not *what*. |
| `machine_learning/diagnostics/README.md` | Every one-off analysis that produced a number quoted anywhere, indexed by what it measured, which dataset, and whether it still stands. |
| `machine_learning/diagnostics/cv_readout.py` | Re-derives a cross-validation sweep from `best.json` — mean, spread, plateau, selection bias, per-grid. |
| `machine_learning/diagnostics/capacity_readout.py` | Paired width comparison. Pairing is essential: unpaired, the noise floor hides everything. |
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

### The correction target is the whole of the SP error — but only on `dataset_spdpconv`

This is the measurement that makes the project's headline claim literally true, and it is
worth reading before any result above. `diagnostics/dp_quality.py`, irrotational runs,
distance to the exact harmonic solution:

```
  grid   ||c|| (sp->dp)   ||dp - true||     ratio   ||sp - true||
    32       1.9172e-04      6.5689e-08   3.4e-04      1.9178e-04
   128       4.5821e-02      8.0167e-06   1.7e-04      4.5829e-02
   512       1.1586e+01      1.0144e-03   8.8e-05      1.1587e+01
  1024       1.9834e+02      1.1454e-02   5.8e-05      1.9835e+02
```

At 1024², `‖ψ_sp − ψ_true‖ = 198.35` against `‖c‖ = 198.34`: **the correction target is
essentially the entire error in the SP field.** A perfect correction takes the field from
198 away from truth to 0.011 away. Direct confirmation from the other side: `rms ∇²ψ_dp`
is 2.1e-10 against `rms ∇²ψ_sp` = 5.8e-5, where the equation demands zero.

**On `dataset_converged` this was false**, which is why that sweep is retired. There the
ratio was **3.70**: both fields were ~12 % wrong, their difference only 3 %, so a perfect
correction moved the field from 254 away from truth to 224 — a 12 % gain while being
scored on reproducing a 60.5-magnitude difference. Every absolute number from those four
runs inherits that. The ratio at 1024² improved by a factor of **64 000** with the fix.

The transferable point: *the SP↔DP difference is not a measure of SP's error* unless the
DP reference is actually converged. Checking that requires a case with a known answer —
here the irrotational runs, where `∇²ψ = 0` has a closed form.

---

## A boundary artefact, confirmed and kept in proportion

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

1. ~~**Cross-validation.**~~ **DONE** — five folds (14550702) and leave-one-out
   (14551869). Results at the top of this file; §3.14 of `model_fixes_explained.md` is the
   lesson. Three facts about the protocol are worth keeping here:

   - The split is over **Reynolds numbers, not samples** — holding out a Re holds out all
     five of its grids. A random split would put the same flow at a different resolution
     on both sides and measure a much easier question. Re = −1 and Re = 3.7 stay in
     training every fold: the irrotational sentinel and the Jacobi stability limit.
   - **Reproduce a partition with `--seed 42`, not `config.SEED`.** `cv_folds_re`'s `seed`
     parameter defaults to `config.SEED = 0`, but the trainer passes `args.seed`, whose
     default is 42 — so `config.SEED` has never been used for this. A bare call gets a
     different partition, which is how a local check once disagreed with an ARCHER2 run
     and got blamed on numpy versions. Settled by brute force: `RandomState(42)`
     reproduces the cluster partition exactly and 200 000 seeds return 42 alone. Read the
     folds off `[data] all folds:` regardless — the log line is the record.
   - **Do not make the partition RNG-independent by striding sorted Re**, which this file
     once suggested. Fold *k* would take indices *k*, *k*+5, *k*+10, so every held-out
     value keeps both immediate neighbours in training — given
     `corr(widest gap, robust) = +0.87`, that silently picks the easiest possible
     partition and would bias the mean optimistic by roughly 0.4. The shuffle does real
     work.

   Limit worth restating: folds share most of their training data (55 of 70 at five folds,
   15 of 16 at leave-one-out), so the estimates are correlated and the spread understates
   the true variance. Better than one split; not a rigorous confidence interval.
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
   metric — see `docs/HISTORY.md`, "The physics loss was tested and rejected".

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

### 3. DONE — the capacity sweep (14551943)

Bigger is better, monotonically, no plateau. Full numbers in "Both jobs have landed and
been read" above; the transferable lesson is §3.15 of `model_fixes_explained.md`.

### Questions that are now settled — do not re-open these

- **Capacity: use width 128, not 64.** Paired, 128 beats 64 by −0.303 with 5/5 folds
  agreeing; width 16 is worse by +0.62. `val/train` is *flat* across a factor of 8 in
  width (1.85/1.60/1.70/1.64), so it was never evidence about model size. "Do NOT add
  capacity", carried in this file until 2026-07-30, was wrong.
- **256² is not a special grid.** It rested on one split putting it at 1.037; pooled over
  15 folds its median is **0.604**, hurting in 5 of 15 — the same as every other grid.
  What survives is about the *data*, not the model: `amp_bound.py` finds 256² the worst
  grid for the amplitude **oracle** (0.932) with the widest within-grid spread (σ 0.298).
  This file previously conflated the two.
- **The boundary is not exactly zero.** `diagnostics/check_cv_boundary.py`: the boundary
  correction is 7–9 % of interior magnitude at 64², 0.04 % at 1024², and the irrotational
  runs have the *largest* relative value — the opposite of the "exact for irrotational"
  claim this file and the plan both made. A hard mask is sound at large grids only; use a
  few-pixel ramp if it is tried at all.
- **The Poisson identity re-derived clean.** On `dataset_spdpconv` the explicit solve
  reproduces the correction to **1e-4 at every grid** (was 3.70 at 1024² against the
  broken reference), versus **0.821** for the trained ResNet. See "The Poisson structure"
  below for the table and the caveat.

### Still owed

- **A sweep with `-nsnap 4`** — the solver and the whole ingestion path are done and
  tested (see "Convergence snapshots" below), but no sweep has been run with them, so
  there is no data to train on. This is now the gate on the Poisson thread, the physics
  loss re-test and the snapshot augmentation, all three. `RESUME=1` will *not* backfill:
  the skip test is on the converged `psi_<nrun>.dat`, so snapshots need a fresh `OUTROOT`.
- **Padding, `replicate` vs `zeros`** — the cleanest single-variable test available, and
  now ~2 h per sweep rather than 12 h.
- **`DEPTH=8` with padding held fixed** — owed as a clean experiment since 14523085 moved
  two variables at once. Low expected value: depth 6→8 measured 0.019, far inside the
  0.43 resolution limit.
- **Sweep rebalancing** — denser Re, and 2048² (needs `NUMITER` ≈ 2e7 and
  `-windowsize 160000`; the resume guard in `scripts/submit_archer2.slurm` needs
  `RESUME=1`, which is how a >12 h sweep fits the walltime).

See "Open threads" for the full list, and note the filter there: any thread with an
expected effect under ~0.4 cannot be resolved by running it.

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
   **Read the per-grid line, not the mean** — see `docs/HISTORY.md`, "Cost and the
   amplitude head", for why the aggregate misleads early in training.
3. Per-grid breakdown showing where the result comes from.

---

## What to watch in the log — and what the log cannot tell you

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

## Convergence snapshots — how they pair, and what `-nsnap` actually buys

**The pairing question has a trivial answer.** Every SP snapshot of a configuration
targets that configuration's *one* converged DP field:

```
target_k  =  psi_dp_converged  −  psi_sp^(k)
```

One DP field, many SP inputs. There is no error-matching between precisions to do, and no
reason to snapshot DP at all. `Pair.load()` needs no special case.

**But they are not the same problem, and this is where I got it wrong.** The identity
`∇²c = (ζ_dp − ζ_sp) − r_sp` holds at any convergence level, so what matters is which term
dominates. `diagnostics/nsnap_choice.sh` runs one 32²/Re=2 configuration at `-nsnap` 4, 9
and 16 against a single DP reference:

| | converged (deployment) | snapshots |
|---|---|---|
| `‖Δζ‖ / ‖r_sp‖` | **0.18** — residual-dominated, `c ≈ ∇⁻²(−r_sp)` | **0.4 – 2.6** — the two terms are comparable |

Counting how many snapshots land within 3× the converged ratio:

| `-nsnap` | in the deployment regime | last rung's ratio |
|---|---|---|
| 4 | **0 of 4** | 1.20 |
| 9 | **1 of 9** | 0.32 |
| 16 | **1 of 15** | 0.43 |

**Quadrupling the count buys one extra near-converged sample.** I previously recorded
that "only the last snapshot or two are deployment-like" and used it to argue *for* a
short ladder. That inference is backwards. The thresholds are spread uniformly in log
space between the first iteration's error and `tol`, so the last rung sits at fraction
N/(N+1) of the way down — 0.80 at N=4, 0.94 at N=16 — while the ratio only approaches its
converged value in the last fraction of a decade, because `r_sp` bottoms out at the SP
fixed-point residual while `‖Δζ‖` keeps falling. A shorter ladder puts its last rung
*further* from convergence.

**So `NSNAP=4` is justified on storage (≈2.5 GB against ≈7 GB), not on regime coverage,**
and the real lever is the ladder's *spacing* rather than its length — anchoring the
thresholds near `tol` would do what raising N cannot. Not done: it is a solver change, and
whether the augmentation helps at all is an empirical question the conditioning input
exists to answer. n = 1 run, one grid, one Re — re-run `nsnap_choice.sh` before leaning on
the exact ratios.

**Two consequences for the design, both implemented.** The recorded convergence error is
fed to the model as a conditioning input, because the model has to be told which regime a
sample is from and cannot recover it from the field
(`cfd_resnet.derive_params`, +2 planes, `in_ch` 8 → 10). And **validation is
converged-only** (`create_cfd_dataset.apply_snapshot_policy`), so the reported score stays
the deployment case and remains readable against `ml_run_log.xlsx`. If training with
snapshots improves the converged-only score, the augmentation is real; if it only improves
a snapshot-inclusive score, it has learned an easier task.

**Leakage.** A run's converged row and its snapshots share `run_key`, and splits must
group on it — ten fields a few thousand Jacobi iterations apart are not ten independent
samples. Splitting on Re is group-safe by construction (snapshots inherit their run's Re),
and `split_pairs`' random branch was changed to draw on groups rather than rows. The
trainer calls `check_split_grouping()` rather than trusting either, because a leak here
inflates the score for free and nothing in the log would look wrong.

Verified end to end by `diagnostics/tests/test_snapshots.py` (30 checks, including two
deliberate failure injections) and against real solver output: a 32² run with `-nsnap 4`
produces exactly 4 snapshots spanning `rms r_sp` from 7.2e-02 to 2.6e-06, indexes to 1
pair + 4 snapshot rows, and passes `dataset.py qc` with 0 problems.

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
1. **The rest of this file, in order.** It is current state only as of 2026-07-30 — the
   historical record was split out to `docs/HISTORY.md`, so nothing below needs to be
   read defensively for retracted claims.
2. `docs/model_fixes_explained.md` — why each change was made, with the transferable rule
   behind it. **§0 first**: it lists which of this project's conclusions were wrong. Then
   §3.13–3.15, which are the three lessons that cost the most time (noise floor,
   cross-validating the right question, and what a train/val gap does not tell you).
2b. `docs/HISTORY.md` — only if you need to know *why* something was concluded, or you are
   re-deriving a number and need to know which sweep it came from. It carries the
   2026-07-27 diagnosis, the DP-reference and SP-window-mode arc, the CPU-era cost and
   amplitude analysis, and the four silent drifts. Nothing in it is current.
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

### Flags added 2026-07-30 — the ζ dump and convergence snapshots

Solver (`F-MPI` only, same F-SER caveat as above):

| flag | default | what it does |
|---|---|---|
| `-nsnap N` | 0 | Write the field at N points on the way to convergence: `psi_<run>_sNN.dat`, `zet_<run>_sNN.dat`, and one line per snapshot in `snapshots_<run>.txt` recording the iteration and the error. Refuses to run without `-tol`, since the thresholds are spaced between the first iteration's error and the tolerance. |

The converged `zet_<run>.dat` is now dumped unconditionally for rotational runs. That is
what makes `r_sp = ∇²ψ_sp − ζ_sp` formable for **all 17 Reynolds values** rather than
only the 6 irrotational ones — the gate on the whole Poisson thread and on the physics
loss re-test.

`scripts/submit_archer2.slurm` sets `NSNAP=4`, **reduced precision only**. A partially
converged DP field is not a target anything wants to predict, and every SP snapshot pairs
with the run's one converged DP field anyway.

Dataset builder (`scripts/dataset.py`):

| flag | default | what it does |
|---|---|---|
| `--no-snapshots` | off | Ignore `psi_<run>_sNN.dat`, writing converged pairs only. The snapshot columns are emitted either way, so the schema does not depend on the flag. |
| `--diff-snapshots` | off | Also write a diff field per snapshot. Off because the ML path computes `dp − sp` at load time and never reads them; on, it multiplies the file count by `nsnap+1` for plotting only. |

Trainer (`machine_learning/cfd_resnet.py`):

| flag | default | what it does |
|---|---|---|
| `--snapshots none\|train\|both` | `none` | Where partially converged SP fields are allowed. `train` augments training and validates on **converged pairs only** — the only setting whose score is comparable with `ml_run_log.xlsx`. `both` also validates on snapshots, which measures an easier task. Default `none` so a sweep gaining snapshots cannot silently move the baseline. |
| `--no-convergence-feature` | on with `--snapshots` | Stop feeding the recorded convergence error as a conditioning input. On by default because a snapshot and a converged field are otherwise indistinguishable inputs with targets orders of magnitude apart. Adds 2 planes, so `in_ch` goes 8 → 10 at the default flags. |

**`pairs_from_index()` excludes snapshots unless asked** (`include_snapshots=True`), and
that default is load-bearing rather than cautious. Every consumer in the repo filters on
`both_converged`, which a snapshot row *also* satisfies — its run did converge, the field
was just written on the way there. Returning them by default would have added samples to
`poisson_check.py`, `amp_bound.py`, `dp_quality.py`, the SVC and every other diagnostic,
changing published numbers with no edit to any of those files.
