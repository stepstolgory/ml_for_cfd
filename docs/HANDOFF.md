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
| **1. Interpolation** | Improve at Re inside the sampled range (bounds −1, 0 … 3.7) and scales 2–32 | **MET.** Leave-one-Re-out at width 128 (job 14562431), 15 exhaustive folds: plateau **0.624**, 95% CI **[0.504, 0.744]**, entirely below 1.0, and **all 15 Re improve**. (Width 64, job 14551869: 0.831, CI [0.712, 0.949], 12 of 15 — superseded) |
| **2. Extrapolation** | Improve with Re = 3.7 held out; at 2048²; better still on a non-32-base grid such as 1000×1000 | `--held-out-re-values` now exists for the Re part. 2048² and 1000×1000 need new sweeps |
| **3. Transfer** | Same method and architecture — **not** the same weights — on a different geometry: holes moved, or one removed | **ANSWERED 2026-08-07, and the answer is no for geometry.** Zero-shot, three moved-hole sweeps all at or above 1.0 (**1.0191 / 1.3242 / 1.4222**) against a 0.3783 validation, while unseen *grid sizes* transfer cleanly at **0.4058**. Fails only at Re ≥ 0; at Re = −1 geometry transfers fine. It is the **shape** head that fails. See "Where things stand" |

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
plateau (job 14551869), and 0.6240 plateau once width went to 128 (job 14562431).** Note
the conservatism argument still applies on top — the quoted interval is for holding out a
Re entirely, while deployment interpolates at half that distance, so **0.62 is an upper
bound** on the error a deployed model would make.

**A technical risk specific to Level 2, worth knowing before the 2048² sweep is run.**
The network is fully convolutional with normalised coordinate planes, so the *shape*
head transfers to any resolution by construction. But the model conditions on
**`log2(grid_nx)`**, and the trained range is grids 32–1024, i.e. log2 **5–10**. 2048² is
log2 **11**, outside it: the amplitude head would be extrapolating on a conditioning
feature it has never seen, and the true amplitude grows ~4× per doubling. 1000×1000 is
the *safer* extrapolation test despite sounding harder — log2(1000) = 9.97, inside the
range. The measured N²·ε ladder (5/20/95/458/1928/5459 eps across the five grids)
is a candidate structural prior: impose that scaling on the amplitude head rather than
asking it to learn the extrapolation.

> Restated 2026-08-06. This paragraph used to be written in terms of `log2_scale` (trained
> 0–5, 2048² at 6), which was correct until tutorial Step 5 moved the conditioning to the
> grid. **The conclusion is unchanged** — 2048² outside, 1000² inside — because
> `log2(grid) = log2(scale) + 5` on every sweep with a 32 base. Only the numbers moved.

## How this project is worked on — show the numbers, commit the script

> **This file is current state and forward instructions only.** Everything settled,
> superseded or retracted lives in `docs/HISTORY.md` — the 2026-07-27 diagnosis, the
> DP-reference and SP-window-mode arc, the full result arc of jobs 14545701 / 14550702 /
> 14551869 / 14551943, the r_sp input channel and why it lost, the CPU-era cost and
> amplitude analysis, and the six silent drifts
> between this repo and the ARCHER2 build. Go there for *why*; nothing in it is current.
>
> **Keep it that way.** When something here is finished, move the narrative across rather
> than striking it through — a file that records both what is true and how it came to be
> true stops being readable as instructions, which is what happened by 2026-07-30 at
> 1366 lines.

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

This project has been bitten six times by recorded values not matching produced values
(`docs/HISTORY.md`, "Six silent drifts"), so an unrecorded measurement is a real cost,
not untidiness.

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

## Where things stand — 2026-08-06

**Train on `dataset_snap3` with `--snapshots train`. Use width 128. Level 1 is met, at
0.62, and snapshots improve on it. Adding physics as an input plane is a closed line, and
so is retargeting the network — all four attempts failed. What is left is generalisation:
Level 3 geometry sweeps are specified and ready to submit, Level 2 has one reachable axis
and one that the solver forbids.**

> ### The solver's hard limit: `re_in > 3.7` diverges at EVERY scale
>
> **Measured by the user 2026-08-06, and it closes an axis this file previously proposed.**
> The Jacobi stability ceiling is on the **input** Reynolds number, not on the solver's
> post-scaling `re = re_in/scalefactor`. `re_in = 4` blows up at grid 128 just as it does
> at grid 32.
>
> That was not the working assumption. The natural reading of `re = re_in/scalefactor` is
> that the limit applies to the scaled value, so a fine grid could carry a much larger
> `re_in`. It cannot.
>
> **What it forbids.** The model conditions on `eff_re = re_in/scale`, so its trained
> envelope is `eff_re ≤ 3.7/scale` — 3.7 at 32², 0.116 at 1024². A sweep filling the
> "high physical Re at a fine grid" corner would need `re_in > 3.7`, so **that corner is
> physically unreachable with this solver** and the envelope is a hard constraint rather
> than a design choice. A `dataset_highre` sweep was proposed on 2026-08-06 and is
> **retracted** on this basis; the recipe is in HISTORY so nobody re-derives it.
>
> **What it leaves.** `2048²` is the only reachable Level 2 axis (see §5), and Re = 3.7
> or −1 held out is the only endpoint test. Not fixed and not to be fixed — noted so no
> future sweep is designed against a ceiling that is not there.

| | |
|---|---|
| **Dataset** | `dataset_spdpconv` for anything comparable to past runs. **`dataset_snap8` is built, indexed and checked** — same 102 pairs plus **816 snapshot rows** (102 × 8, every run its full ladder) and ζ at every Re. Its converged SP half is *bit-identical* to `dataset_spdpconv`, so it is a superset rather than a different sweep. **Extracted and re-verified on Machine A 2026-08-01**; `sweep_acceptance.py --reference dataset_spdpconv --fields` passes every check. `dataset_snap4ws` (v1 ladder, 363 rows) and `dataset_snap4` (windowsize bug) are both superseded. **`dataset_snap3` was built on ARCHER2 2026-08-03** — same 102 pairs, **3 rungs instead of 8**, so ~306 snapshot rows and ~480 ζ fields. It exists to answer one question the `snap8` run could not: **do snapshots help at all?** See "Do snapshots help" below. |
| **Level 1** | **MET.** Leave-one-Re-out at width 128 (job 14562431): plateau **0.6240**, 95 % CI **[0.504, 0.744]**, and **0 of 15 folds above 1.0** — every Reynolds number improves. The width-64 run (14551869) gave 0.8307 and is superseded. |
| **Capacity** | Width **128**. 64 → 128 is −0.2053, CI [−0.264, −0.147], 15/15 folds. 128 → 256 is −0.0768, CI [−0.197, +0.043], **not separated** — the ladder ends at 128. |
| **Physics as an input** | **Closed, both ways.** `--laplacian` +0.0125, CI [−0.004, +0.030], not separated. `--r-sp` — the *true* residual at every Re — **+0.0478, CI [+0.0166, +0.0791], 2/15 folds better**, i.e. a real small *cost* (job 14597201, 2026-08-02). The reason is spectral and is measured: r_sp has lag-1 autocorrelation **−0.96** at 1024² against **+0.9995** for the correction, so it lives at the grid scale while the target is the global mode. It pointed at §2b, **which has since been run and also failed** — see below. |
| **Noise floor** | Fold-to-fold σ ≈ 0.19–0.25, so **no unpaired difference below ~0.4 is resolvable.** Paired, the floor is **σ = 0.019** — measured directly by re-running one configuration twice (14567818 vs 14562431), so it is GPU non-determinism alone. Pair everything that shares folds. |
| **Solver** | `-nsnap`, `-snapratio` and the ζ dump are in `F-MPI`, tested, and `dataset_snap8` is a clean sweep with all three. |
| **Sweep script** | `scripts/submit_archer2.slurm` is now set to **`NSNAP=3`**, output root **`dataset_snap3`** (2026-08-03) — four SP fields per configuration, three snapshots plus the converged one. `SNAPRATIO` stays 1.4; re-measured at three rungs, and the retained ladder still spans 47× → 1.35× the converged correction, so this is a coarser sampling of the same interval and not a shorter one (`diagnostics/README.md`, "Three rungs keep the span"). **The sweep ran on ARCHER2 2026-08-03 and `dataset_snap3` exists**; index and acceptance are the next step, and the commands are under "Preparing `dataset_snap3`". |
| **Branch** | **`machine_learning` carries everything, and is the branch to work on.** The ζ/snapshot arc merged into it 2026-08-02 (`zeta_field` / `r_sp_input` retired); **`dzeta_input` merged into it 2026-08-04 and is also retired** — 14 commits, the whole §2b arc from go/no-go to refutation, plus `poisson.py`, the ζ plumbing, the fold-pool fix and the HANDOFF/HISTORY split. `main` is the fallback. **Do not branch for the next experiment unless it is genuinely speculative**: the last two topic branches each carried one idea to a negative result, and both were merged anyway because most of their content was infrastructure, not the idea. Note the remote lags — `origin/machine_learning` needs a push after this merge. |
| **§2b, the ζ retarget** | **CLOSED — it did not work.** Built in full and trained: job 14630530, `snap8`, `--snapshots none`, `--target dzeta`, width 128, 15 folds, plateau robust **2.716 ± 1.881** against 0.6240. Four times worse with an interval an order of magnitude wider, so this is a refutation, not an unresolved comparison. Step 0 had already measured the premise false — `ac(dzet)` 0.9972 vs `ac(c)` 0.9995 — and named it as the first thing to suspect. Full account in HISTORY. **Do not re-open.** `--target c` remains bit-identical to pre-retarget, so nothing else moved. |
| **Snapshots** | **YES, and it is the first thing since width 128 that has worked.** Paired on 15 folds, `snap3` + `--snapshots train` against `14567818`: **−0.0681, 95 % CI [−0.1310, −0.0052], 13/15 folds better** — clear of zero and ~3.5× the paired noise floor. One caveat travels with it: the *damped* metric does **not** separate (−0.0443, CI [−0.1045, +0.0158]). The second caveat this row used to carry — that `--snapshots train` bundles the two convergence planes, so the gain could not be attributed — **is now answered and is not a caveat**: see the next row. |
| **The convergence planes** | **LOAD-BEARING, not a bundled extra — and this closes what was the #1 follow-up.** `--snapshots train --no-convergence-feature`, 4 folds, all **above 7.0** robust against a ~0.53 baseline, so the run was stopped early. That is ~26–34 σ on a fold-to-fold σ of 0.19–0.25, with all four folds agreeing: 4 folds is conclusive and 15 would only narrow an interval around it. **Mechanism, and it is the one the feature was designed against.** With `snap3`, 3 of every 4 training samples are snapshots whose corrections span 47× → 1.35× the converged one; validation is converged-only; and the two planes are the only thing distinguishing the regimes (the error populations *overlap* at 1024², so a threshold would not work either). Remove them and the network sees four near-identical inputs per configuration with targets spanning ~47×, and predicts a central value — an amplitude over-prediction of `f ≈ 7–8`, exactly what `improvement ≈ √((f−1)² + f²ε²)` gives for a score of 7. **So the components are not separable, and asking to attribute the −0.0681 to "data volume alone" is not a meaningful question.** Report snapshot augmentation as a *scheme*: extra data plus the conditioning that makes it usable. |
| **Level 3 sweeps** | **Specified, not yet run.** `dataset_geomfar` (`BBASE=2 HBASE=25`) and `dataset_geomwide` (`BBASE=16 HBASE=8 WRBASE=3 WBBASE=8`), both `NSNAP=0`. Moved holes, *not* a removed hole — `-wbbase 0` does not remove one (see "Questions that are settled"). Measured justification in `diagnostics/geometry_span.py`: moving the holes shifts the field **0.53–0.69** against **0.3688** for the whole trained Re span, and at Re ≥ 0 moves the correction shape about as much as Re does. **Weight the sweep toward Re ≥ 0** — at Re = −1 the correction shape barely moves (corr +0.99), so those rows test almost nothing. |
| **Transfer sweeps already on disk** | `dataset_midscale` (grids 96/192/384/768 from `MBASE=32` scales 3/6/12/24) and `dataset_mbase24`. **Both have early-stopped SP runs at their finest grid** and neither is a box-size test — see the two rows below. `midscale` is the clean unseen-grid test: its `(grid, eff_re)` coverage sits exactly **on** the training envelope, ratio 1.00 at every grid, so nothing but the grid size moves. |
| **`dataset_mbase24`** | **A geometry sweep, not a box-size sweep**, and it cannot answer what it was built for. The hole parameters are in base units like `-mbase`, so `MBASE=24` with the default holes puts the bottom hole at 0.417 of the box instead of 0.3125 and makes it 33 % wider. Measured: it is **relL2 0.4939** from the training geometry — larger than the whole trained Re span (0.3688) and comparable to a deliberate transfer geometry (0.5292). Keep it as a **Level 3** test set; a failure on it cannot be read as a conditioning result. |
| **Box-size testing** | **Logically empty after Step 5 — do not run `mbase96` or anything like it.** `derive_params` returns only `eff_re`, `log2(grid_nx)` and `is_irrot`; **`scale` is not a feature**, surviving only inside `eff_re`. So there is nothing left to decouple. And an `MBASE=96` sweep at the standard `RES` sits exactly **3× outside** the training `(grid, eff_re)` envelope at every grid, so a failure would be an unseen-Reynolds result, not a box-size one. Scale `RES` by 1/3 to fix that and it becomes **bit-identical** to `mbase32` at 3× the scale (verified, relL2 0.0000). Any exactly-clean box-size sweep is bit-identical to the corresponding `mbase32` sweep. |
| **Sweep acceptance** | `midscale` passes; `mbase24` **fails** the windowsize band. But the band `[250k, 430k]` is an **absolute** range calibrated on 1024² and both sweeps top out at 768², so it also gave **two false negatives**. Cohort-relative, three runs stopped at ≤0.52× their sweep's median iterations while every other run is ≥0.87×: `mbase24` runs **92** (Re 1.0) and **116** (Re 2.5), `midscale` run **80** (Re 0.25). All three have *lower* recorded error as well as fewer iterations — the dip an early stop catches. Repair with `ONLY_RUNS`, or exclude those Re at evaluation. |
| **LEVEL 3 — ANSWERED 2026-08-07** | **Grid size transfers. Geometry does not.** Zero-shot from `14621620_cv15f0`, no retraining: `midscale_fixed` (grids 96/192/384/768, none trained on) scores **0.4058** against a **0.3783** validation — a gap of **+0.0275**, and 56/68 pairs improve. Every geometry sweep fails: `geomfar` **1.0191** (42/85), `mbase24_fixed` **1.3242** (22/68), `geomwide` **1.4222** (31/85). Doubling the inflow speed also fails, `vinfill2` **1.2430** (22/50). Reproduced on two further checkpoints for `midscale` (0.4336, 0.4136). **The control passes exactly**: the same checkpoint on `spdpconv` restricted to its own held-out Re = 2.25 returns 0.3783 against 0.3783, gap −0.0000. Full table on the **Transfer sheet** of `docs/ml_run_log.xlsx`. |
| **Why geometry fails, and it was predicted** | **The regime split is the mechanism.** At Re = −1 *every* sweep transfers, geometry included — medians **0.112–0.363**. At Re ≥ 0 the geometry sweeps fail — **1.018–1.450**. `diagnostics/geometry_span.py` measured exactly this **before** the runs: moving the holes barely changes the irrotational correction (shape corr **+0.99**), because it is the box's global Poisson mode, while at Re ≥ 0 geometry moves the correction about as much as Re does. The prediction was recorded in advance and held. |
| **And it is the SHAPE head** | On every failing sweep the amplitude oracle barely helps or actively hurts — `geomfar` 1.0191 → **1.0702** — while the shape oracle recovers most of it, → **0.5788**. Same on `geomwide` (→0.4621), `mbase24_fixed` (→0.5285), `vinfill2` (→0.3937). **The model cannot predict the correction's shape on an unseen geometry; its amplitude estimate is not the problem.** Consistent with shape having been the binding constraint throughout, and it says where any future work would have to go. |
| **What is still open** | 2048² (Level 2, §5) and the padding arm (14655487, 11/15 folds). Level 3 is answered; Level 1 and the grid half of Level 2 are met. |

> ### Two dead snapshot sweeps, and the one live rule that came out of them
>
> `dataset_snap4` ran every grid at the compile-time `windowsize` of 10000 and reproduced
> the five-early-stopper defect exactly. `dataset_snap4ws` fixed that but ran the v1
> threshold ladder and wrote 3 of 4 snapshots on 45 of 51 runs at ≥256². **Neither is
> trainable; both are superseded by `dataset_snap8`.** The full diagnosis of each is in
> `docs/HISTORY.md`, "The two dead snapshot sweeps".
>
> **The rule worth carrying forward: a lower reported error does not mean a better
> field.** In `dataset_snap4`, run 126 stopped at 360k with `2.856E-06` against
> `1.213E-04` at 1.28M in `dataset_spdpconv` — and the *later, higher-error* run was the
> correct one. The recorded error is a step norm that wanders, and an early stop catches a
> dip. A control run settled it: `‖new − control‖/‖control‖ = 8.63e-6` against `8.17e-2`.
> This is why `diagnostics/sweep_acceptance.py --fields` compares fields and not just
> metadata, and why the same caution now applies to reading `snap_error` (see
> `diagnostics/README.md`, "`snap_error` orders a run's own ladder").

Every job's numbers, and the reasoning that produced them, are in `docs/HISTORY.md`. This
file carries only what is true now and what to do next.

**The one structural fact worth holding in mind.** The solver's fixed point is `∇²ψ = ζ`,
so with `r_sp = ∇²ψ_sp − ζ_sp` and `c = ψ_dp − ψ_sp`:

```
laplacian(c) = (zet_dp - zet_sp) - r_sp,     c ~= 0 on the boundary
```

On the 6 irrotational pairs `ζ ≡ 0` in both precisions, the identity is exact, and solving
`∇²ĉ = −r_sp` directly reproduces the correction to **1e-4 at every grid** against **0.821**
for the trained ResNet — four orders of magnitude, in closed form, with no training.

### MEASURED 2026-07-30 at Re ≥ 0 — the direct method does not generalise, and the ResNet is safe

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

### Dataset lineage — train on the last one

| dataset | state |
|---|---|
| `dataset_5e6` | tol 5e-6. Coarse-grid residuals are genuine white rounding noise. Historical. |
| `dataset_converged` | **DP never converged at ≥512²**; at 1024² it sits 3.7× further from truth than the SP→DP gap it defines. Absolute numbers from it are void. |
| `dataset_dpconv` | DP fixed. **5 of 17 SP runs at 1024² stopped 3–5× early** on a window-mode plateau. |
| **`dataset_spdpconv`** | **both fixed. The baseline** — every number in `ml_run_log.xlsx` is on it. No ζ, no snapshots. |
| `dataset_snap4` | first snapshot sweep. Dead: reproduced the windowsize bug. |
| `dataset_snap4ws` | windowsize fixed, but v1 ladder — 363 snapshots, 45 of 51 runs short at ≥256². Superseded. |
| **`dataset_snap8`** | **v2 ring buffer. 102 pairs + 816 snapshots + ζ at every Re, and its converged SP half is bit-identical to `dataset_spdpconv`.** Use this for anything needing ζ or snapshots. |

`dataset_spdpconv` was produced locally by `scripts/merge_sp_repair.py` from
`dataset_dpconv` + `dataset_dpconv_sp32`. **Do not rsync 641 MB** — see "Building the
dataset on ARCHER2".

### Where to look things up, instead of asking

| Artefact | What it holds |
|---|---|
| **`docs/NEXT_STEPS_TUTORIAL.md`** | **What to do next, in order, with the commands and the per-step verification. Start here.** This file holds the reasoning behind those steps; that one holds the steps. |
| `docs/HISTORY.md` | The reasoning behind everything settled, superseded or retracted. Go there for *why*, not *what*. Nothing in it is current. |
| `diagnostics/paired_cv.py --baseline A --candidate B` | The paired fold-by-fold comparison and its CI. Both arguments take a **comma-separated list**, for sweeps finished across several jobs. Nothing below the ~0.4 unpaired floor resolves without this. |
| `docs/model_fixes_explained.md` | Why each change was made, with the transferable rule. §0 lists which conclusions were wrong. |
| `docs/ml_run_log.xlsx` | Every run, every metric, five sheets. Regenerate with `python machine_learning/collect_runs.py`. |
| `machine_learning/diagnostics/README.md` | Every one-off analysis that produced a quoted number, with its dataset and whether it still stands. |
| `diagnostics/cv_readout.py --job <id>` | Full reading of a CV sweep: selected vs plateau with CIs, γ, val/train, per-grid, fold correlations. |
| `diagnostics/capacity_readout.py --job <id>` | Paired width comparison. Pairing is essential — unpaired, the noise floor hides everything. |
| `diagnostics/sweep_acceptance.py` | Whether a *solver sweep* is sound: ladder length and spacing, the windowsize band, and the converged half against a trusted sweep. Run after `dataset.py index`, before training. |
| `analyse_checkpoint.py <ckpt> --split both` | The shape-vs-amplitude oracle decomposition. This decides what to work on next; the per-epoch log cannot. |
| `analyse_checkpoint.py <ckpt> --test-dataset <sweep>` | **Zero-shot evaluation on a sweep the model never trained on. No retraining, so no GPU slot.** Writes `transfer_<sweep>.json` beside `best.pt`, which `collect_runs.py` folds into the run log. `cfd_resnet.py --test-dataset` does the same at the end of a training run, writing `test.json`. |

---

## What to do next

Ordered by what the measurements support. Anything with an expected effect under ~0.4
**cannot be resolved by running it** unless the comparison is paired.

> **State of play, 2026-08-04. 10 days to the 14 August freeze.**
>
> **Three input-side experiments have now failed in a row** — `--laplacian` (no effect),
> `--r-sp` (a real small cost), and the ζ retarget (four times worse). The pattern is
> consistent and worth naming: giving the network a different or better-conditioned
> *physics field* does not help, because the difficulty was never the physics. It is that
> the target is a globally-correlated field and a convolutional network is a local
> operator. `--target dzeta` swapped one globally-correlated target for another, which is
> why it changed nothing for the better.
>
> **So the open questions left are about the DATA, not the target** — and the first of
> them has now come back POSITIVE. Snapshots help: −0.0681, CI [−0.1310, −0.0052], 13/15
> folds, the first thing since width 128 to separate. That is the pattern confirming
> itself from the other side: changing what the network is *given to learn from* worked
> where changing what it is *given as input* did not, three times.
>
> The remaining question is whether the method transfers to a geometry it was not trained
> on. That is what the GPU should be spent on.

> ## → The ordered, step-by-step version is `docs/NEXT_STEPS_TUTORIAL.md`
>
> **That file is the single source of truth for what to do next and in what order.** It
> carries the commands, the file-and-function edits, the verification for each step, and a
> troubleshooting table. Start there.
>
> What remains **here** is the *reference* material the tutorial points back to: why each
> item matters, the measurements that justify it, and the technical constraints (§5's
> extrapolation reasoning, §6's transfer framing, the acceptance and submission
> procedures under "Running things"). Sections 4, 5 and 6 below are kept for that reason
> and are no longer an ordering — the tutorial sequences them.
>
> If the two ever disagree, the tutorial is what is being executed and this file is what
> needs updating.

Items 1, 2, 2a, 2b and 3 are done and have moved to HISTORY. Of what is left, §6 (Level 3
transfer) is now the **most** interesting rather than the least, because it is the only one
that asks a question the last three results have not already answered.

## Do snapshots help — ANSWERED 2026-08-04, and the answer is yes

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

### Finished — full write-ups moved to `docs/HISTORY.md` 2026-08-04

These sat under "What to do next" long after they stopped being next. The conclusions are
all in the status table above; the evidence is in HISTORY under "Completed work items".

| was | outcome |
|---|---|
| §1 `dataset_snap8` built and checked | 102 pairs + 816 snapshots + ζ at every Re, converged half bit-identical to `spdpconv` (job 14578373) |
| §2 leave-one-Re-out at width 128 | **Level 1 met, plateau 0.6240**, CI [0.504, 0.744], 0/15 folds above 1.0 (job 14562431) |
| §2a `--laplacian` | No effect: +0.0125, CI [−0.004, +0.030] (job 14570159) |
| §2b the ζ retarget | **CLOSED, failed.** Implemented in full and trained: **2.716 ± 1.881** against 0.6240 (job 14630530). Step 0 had already measured the locality premise false and said so |
| §3 capacity | Plateaued at width 128; 128 → 256 is −0.077, not separated (job 14567821) |
| the four 2026-07-31 jobs | table of what each said |

**What survives from §2b:** `machine_learning/poisson.py`, a torch-only DST-I Poisson
solve verified against scipy to 4e-16 and against a real 512² pair to 3.4e-4, with
`diagnostics/tests/test_poisson.py` behind it. Correct, tested, currently unused.

### 4. Three experiments on the snapshot data — all three done, one physics item left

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

### 5. Level 2 — extrapolation

*Reference for the constraints. The tutorial lists this as its third follow-up item and
does not schedule it in scope; the numbers below are what it points back to.*

> **Only two of the three axes below are reachable, and the numbers were rewritten
> 2026-08-06.** The conditioning feature is `log2(grid_nx)` since tutorial Step 5, not
> `log2(scale)`, so the trained range is **5–10** (grids 32–1024) rather than 0–5. The
> conclusions are unchanged — 1000² inside, 2048² outside — but the figures this section
> used to quote were the pre-Step-5 ones.

1. **Re = 3.7 held out** — ready now, no new data:
   `sbatch --export=ALL,HELD_RE=3.7,WIDTH=128 archer2/correction_gpu.slurm`. Caveat: 5
   validation samples, one per grid. A smoke test, not a measurement. `HELD_RE=-1` is more
   interesting — a different flow regime rather than a larger Reynolds number.
   **This is the only endpoint test available**, because `--cv-folds` and `--held-out-re`
   both draw from the interior by construction.
2. **1000×1000 before 2048²**, counter-intuitively. 1000 is not a multiple of the 32 base
   so it needs `-mbase/-nbase`, but `log2(1000) = 9.97` is **inside** the trained 5–10.
   **2048² is `log2(grid) = 11`, outside it**, so the amplitude head would extrapolate on
   a conditioning feature it has never seen while the true amplitude grows ~4× per
   doubling. The network is fully convolutional with normalised coordinate planes, so the
   *shape* head transfers by construction — the risk is entirely in the amplitude head.
   **Marginal value is lower than it looks:** `dataset_midscale` already covers
   96/192/384/768, none of them powers of two, so "a grid the model has not seen" is
   tested. 1000² only moves it nearer the top of the range.
3. **2048² sweep** — the headline Level 2 claim, and now cheaper to launch than this
   section used to say. The N²·ε ladder is fitted and justifies the extrapolation:
   exponent **2.058**, 95 % CI **[1.922, 2.193]**, R² 0.916 on 85 pairs, N² inside the
   interval (`diagnostics/ladder_fit.py`). It predicts a 2048² median of **29 265 eps**,
   and the median should land in **[21 440, 39 947]** — check the sweep against *that*,
   not the much wider single-run interval. Needs `NUMITER=2e7` (8e6 is *below* the
   projected DP requirement of up to 1.29e7 — hitting the cap reproduces the exact bug
   that produced `dataset_converged`), `MAX_TASKS=1024` with `sbatch --nodes=8`, and 8–9
   Re rather than 17 since it is a held-out test set. ~7 h at 8 nodes.
   **`-windowsize` no longer needs setting by hand:** the sweep script anchors it on the
   grid, so 2048² gets `10000 × 2048²/512² = 160000` automatically — exactly the value
   this section used to instruct you to pass.

> **The fourth axis does not exist.** A "high physical Re at a fine grid" sweep was
> proposed on 2026-08-06 to fill the corner where `eff_re` is large and the grid is fine,
> and it is **impossible**: `re_in > 3.7` diverges at every scale, so `eff_re ≤ 3.7/scale`
> is a hard solver constraint rather than a sweep-design choice. The training envelope
> *is* the reachable envelope. See the note under "Where things stand"; the retracted
> recipe is in HISTORY so it is not re-derived.

**Evaluating at a new resolution is no longer blocked.** `build_loader`'s `caps` dict used
to be a hardcoded 32–1024, so any other grid fell through to the sampler's minimum of 2 —
silently, and it had already been happening on every transfer sweep (`midscale` is
96/192/384/768). It is now keyed on `set(dataset.grid_sizes)`, identical on 32–1024 so no
trained result moves. Peak memory at 2048² forward-only under `no_grad` still has never
been measured.

### 6. Level 3 — transfer — THE PRIORITY, and the tutorial builds it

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

### Also owed, none of them urgent

- **Padding, `replicate` vs `zeros`** — the cleanest single-variable test available, ~2 h.
  Run it paired or it cannot resolve.
- **Denser Re spacing** — the gap hypothesis (`corr(widest gap, robust) = +0.87`) has made
  one correct out-of-sample prediction and this is its next. Note that snapshots attacked
  the same problem (too little data) from a different direction and **worked**, so check
  whether this is still needed before spending a sweep on it.
- ~~**`DEPTH=8` with padding fixed**~~ — **DONE 2026-08-04, and it is a null**, as
  predicted. Jobs `14640469 + 14646356` (15 folds across two submissions) against
  `14621620 + 14634553`, single variable, partitions matching 15/15:
  **+0.0073, 95 % CI [−0.0346, +0.0493], 8/15 better — NOT SEPARATED.** Damped likewise
  (−0.0040, CI [−0.0362, +0.0281]). **Closed; do not re-propose.**

  **But do not read it as a receptive-field result**, which is the trap. `DEFAULT_DILATIONS`
  is `(1,2,4,8,16,32)` and the ladder **wraps**, so depth 8 gives `(1,2,4,8,16,32,1,2)` and
  the receptive field moves only **257 → 269 px** — twelve pixels. Depth tested capacity,
  not reach. The reach question is untested and is a one-line change to
  `DEFAULT_DILATIONS`: `(1,2,4,8,16,32,64,128)` at depth 8 gives `RF = 1025`, full coverage
  at 1024². Motivation, measured on a 1024² sample: the correction's rms radius is **284 px**
  against a 257 px receptive field, and the prediction comes out **2.7 % broader** with the
  error concentrated on the blob's flank, not at the border (outer 32 px hold 5 % of the
  error in 12 % of the area). The catch is that one set of weights serves 32²–1024², so a
  dilation of 128 lands entirely in padding at 32²; it would need `replicate` and probably
  `--min-side 128`.
- **An ablation with the small grids included** (`--min-side 0`), to quantify the noise
  floor for the write-up. A genuine finding, not just a bug fix.
- **Reconcile `F-SER` with `F-MPI`** — only the MPI solver has `-windowsize` and `-nsnap`.
  Fine while sweeps use MPI, a trap otherwise.
- **Boundary mask** — downgraded; its premise was wrong (`check_cv_boundary.py`). If tried,
  use a few-pixel ramp, not a hard zero, and expect help only at 512²/1024².

### The freeze

End date 28 August, minus report and presentation time. **Freeze new experiments around
14 August** — that is **8 days from 2026-08-06**. After that: regenerate
`docs/ml_run_log.xlsx`, re-read the decompositions at the final configuration, and write
up. A result landing the week before the deadline cannot be checked properly, and this
project's history is largely a history of results that needed checking.

**What that budget buys, given `MaxJobsPerUser = 1` serialises every GPU job.** Roughly two
15-fold sweeps and the zero-shot transfer evaluation, which needs no GPU at all. The
tutorial is ordered on that assumption: depth 8 now because the GPU would otherwise idle,
the transfer evaluation as the priority because it is free, and everything else explicitly
below the line. **Arriving at the freeze with several sweeps generated and no completed
measurement is the failure mode to avoid** — one finished generalisation number is worth
more than three half-run experiments.

---

## Questions that are settled — do not re-open these

- **Does the correction help?** Yes. Level 1 met, plateau **0.6240**, CI **[0.504, 0.744]**,
  0 of 15 folds above 1.0 (job 14562431, width 128). The 0.8307 / [0.712, 0.949] this line
  used to carry is the width-**64** run and is superseded.
- **What width?** **128.** 64 → 128 is paired −0.2053, CI [−0.264, −0.147], 15/15 folds.
  128 → 256 is −0.0768 and does **not** separate at n = 5, so the ladder ends at 128 —
  4× the parameters for a difference the sweep cannot resolve. "Do NOT add capacity",
  carried in this file until 2026-07-30, was wrong; "keep adding capacity" would now be
  wrong too.
- **Does `--laplacian` help?** No. +0.0125, CI [−0.004, +0.030], 5/15 folds better, against
  a measured re-run noise of ±0.0192. The plane is `ζ_sp + r_sp`, i.e. vorticity-dominated,
  and vorticity is already implicit in ψ_sp at a 257-pixel receptive field.
- **Does `--r-sp` help — the *true* residual, at every Re?** **No, and it costs a little.**
  +0.0478, CI [+0.0166, +0.0791], 2/15 folds better (job 14597201, width 128, 15 folds,
  `dataset_snap8`, paired on identical folds). The interval excludes zero at ~2.5× the
  σ = 0.019 re-run floor; damped is +0.0307 and does not separate. **Do not re-propose
  feeding r_sp to the network as an input.** The reason is spectral and measured
  (`diagnostics/r_sp_content.py`): lag-1 autocorrelation −0.96 at 1024² against +0.9995
  for the correction, so r_sp lives at the grid scale while the target is the global
  mode, and the bridge between them is the inverse Laplacian that `poisson_check.py`
  already showed failing at inference. The earlier guess that r_sp was rounding noise is
  **wrong** — it is 87.8× the rounding floor at 1024².
- **Can the snapshot gain be attributed to data volume alone?** **No — the question does
  not decompose.** Job **14653101** (`snap3`, `--snapshots train --no-convergence-feature`,
  width 128) put **all 4 folds above 7.0** against a ~0.53 baseline and was stopped early;
  at σ = 0.19–0.25 that is 26–34 σ with 4 of 4 agreeing. Removing `log10(snap_error)` and
  the `is_conv` flag leaves the network unable to tell a snapshot from a converged field —
  which is what the feature was added for, and the error populations *overlap* at 1024²,
  so it cannot be recovered from the input. **The planes are a precondition for snapshot
  augmentation, not an optional extra**, and the −0.0681 is the effect of the whole
  scheme. **Do not re-run this arm**, and do not describe the snapshot result as
  "unattributable". *Mechanism inferred, not yet measured — see the amplitude check below.*
- **Can the convergence planes be dropped, to attribute the snapshot gain to data volume?**
  **No, and the question does not decompose.** Job 14653101, `--snapshots train
  --no-convergence-feature`, stopped after 4 folds with **all 4 above 7.0** against a ~0.53
  baseline. The planes are a *precondition* for snapshot augmentation, not a bundled
  extra: without them a snapshot and a converged field are indistinguishable inputs with
  targets spanning 47×, and the network predicts a central value — `f ≈ 7–8` amplitude
  over-prediction. Report snapshot augmentation as a **scheme**. Do not re-run this.
- **Does `-wbbase 0` remove the bottom hole?** **No — it is a one-cell hole at full flux.**
  `-wbbase 0 -bbase 10` is **bit-identical** to `-wbbase 1 -bbase 9` (relL2 0.000e+00),
  and the run converges and records `b_width=0`, so QC and the index both accept it. There
  is no width that means "absent": the BC has two level sets joined by one ramp per hole,
  so a single hole leaves the inlet flux nowhere to go. `-wrbase 0` zeroes the whole BC
  instead, giving `psi ≡ 0`, `bnorm = 0` and `error = NaN`. The solver refuses widths < 1
  since 2026-08-06. **Level 3 moves the holes.** (`diagnostics/geometry_span.py`)
- **Is a box-size (`MBASE`) sweep worth running?** **No — it is logically empty after
  Step 5.** `derive_params` returns `eff_re`, `log2(grid_nx)` and `is_irrot`; `scale` is
  not a feature, so there is nothing left to decouple. `MBASE=96` at the standard `RES`
  sits exactly 3× outside the training `(grid, eff_re)` envelope, and scaling `RES` to fix
  that makes it **bit-identical** to `mbase32` at 3× the scale. Any exactly-clean box-size
  sweep is bit-identical to the corresponding `mbase32` sweep. `dataset_midscale` is the
  clean unseen-grid test and already exists.
- **Can a sweep reach high physical Re at a fine grid?** **No.** `re_in > 3.7` diverges at
  every scale (measured 2026-08-06), so `eff_re ≤ 3.7/scale` is a hard solver constraint.
  The corner is unreachable; do not design a sweep against it.
- **What is the paired noise floor?** **σ = 0.019.** Two runs of an identical
  configuration (14567818, 14562431) differ by +0.0014 ± 0.0192 — GPU non-determinism.
  Any paired effect smaller than this is not a result.
- **Is the model over-parameterised?** No. `val/train` is flat across a factor of 8 in
  width (1.85/1.60/1.70/1.64) and worst at the *smallest* model, so it was never evidence
  about model size.
- **Is 256² a special grid?** No. It rested on one split putting it at 1.037; pooled over
  15 folds its median is **0.604**, hurting in 5 of 15 — the same as every other grid. What
  survives is about the *data*: `amp_bound.py` finds 256² the worst grid for the amplitude
  **oracle** (0.932, widest σ). Two different things; this file used to conflate them.
- **Does the correction vanish on the boundary?** No — 7–9 % of interior magnitude at 64²,
  0.04 % at 1024², and the irrotational runs have the *largest* relative value. The
  opposite of the "exact for irrotational" claim this file and the plan both made.
- **`single_error` / `single_iters` as features?** Dead. The +0.073 R² was encoding the
  stopping bug and collapsed to +0.001 once fixed.
- **Is the Poisson identity clean?** Yes, on `dataset_spdpconv`: explicit solve at **1e-4
  at every grid** against **0.821** for the ResNet. Only checkable at Re = −1 until the ζ
  dump has a sweep.
- **Cross-validation protocol.** Three things worth keeping:
  - The split is over **Reynolds numbers, not samples** — holding out a Re holds out all
    five of its grids. A random split would put the same flow at a different resolution on
    both sides and measure a much easier question.
  - **Reproduce a partition with `--seed 42`, not `config.SEED`.** `cv_folds_re`'s `seed`
    defaults to `config.SEED = 0`, but the trainer passes `args.seed`, default 42 — so
    `config.SEED` has never been used for this. A bare call gets a different partition,
    which is how a local check once disagreed with an ARCHER2 run and got blamed on numpy
    versions. Read the folds off the `[data] all folds:` log line regardless.
  - **Do not make the partition RNG-independent by striding sorted Re.** Fold *k* would
    take indices *k*, *k*+5, *k*+10, so every held-out value keeps both neighbours in
    training — given `corr(widest gap, robust) = +0.87` that silently picks the easiest
    partition and would bias the mean optimistic by roughly 0.4.

  Limit worth restating: folds share most of their training data (55 of 70 at five folds,
  15 of 16 at leave-one-out), so estimates are correlated and the spread understates true
  variance. Better than one split; not a rigorous confidence interval.

---

## Convergence snapshots — how they pair, and what `-nsnap` actually buys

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

## Running things

### Syncing

**Run this yourself** — ARCHER2 requires keyboard-interactive auth (SSH key *and*
password), so it cannot be automated; `ssh -o BatchMode=yes` returns
`Permission denied (keyboard-interactive)`.

**Note `F-MPI` and `F-SER` in the list.** This command once carried only
`machine_learning scripts docs`, which is exactly how the solver source drifted out of sync
with the repo for weeks (`docs/HISTORY.md`, "Six silent drifts"). It matters again now:
the `-nsnap` and ζ code is in `F-MPI`, and a sweep run without it silently produces no
snapshots.

```bash
cd ~/summer_internship && rsync -avz --progress --exclude='__pycache__/' --exclude='*.pyc' --exclude='build/' --exclude='_cache/' --exclude='tutorial_data/' --exclude='runs/' --exclude='logs/' --exclude='*.pdf' --exclude='*.dat' --exclude='*.pt' F-MPI F-SER machine_learning scripts docs smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/
```

(`cd ~/projects/ml_in_cfd` on Machine A — see the machine table below.)

`--exclude='*.dat'` matters: stray `psi_*.dat` left in `F-MPI/` by local solver runs are
gitignored, so they do not show in `git status`, but they are 30 MB. With every exclusion
the payload is 49 files, 428 KB. `*.pdf` is excluded because `docs/research.pdf` is 6.6 MB
and would otherwise be the whole transfer. No `--delete` — not worth risking existing
`runs/`/`logs/` for a transfer this small.

**For GPU work, sync into `machine_learning_gpu/` instead** — a sister directory to
`machine_learning/`, so `config.py` still resolves the shared `$WORK/data/datasets`. Only
the training closure goes there; the tutorial and classifier files are deliberately left
out, since they import torchvision, pandas and tqdm — exactly the packages whose absence
the GPU path depends on:

```bash
rsync -avz --include='archer2/' --include='archer2/correction_gpu.slurm' --include='archer2/correction_cv_gpu.slurm' --include='archer2/capacity_sweep_gpu.slurm' --include='cfd_resnet.py' --include='config.py' --include='create_cfd_dataset.py' --include='data.py' --include='ml_plotter.py' --include='analyse_checkpoint.py' --include='diagnose_residuals.py' --include='summarise_cv.py' --include='collect_runs.py' --exclude='*' machine_learning/ smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/machine_learning_gpu/
```

> **The two destinations are independent, and that has already cost a five-hour job.**
> `machine_learning/` and `machine_learning_gpu/` are separate directories, so the first
> rsync above does **not** update the GPU training path and the second does not update
> the solver or `scripts/`. A commit that changes both halves of a feature — as
> `58a8463` did, adding `--laplacian` to `cfd_resnet.py` *and* `correction_cv_gpu.slurm`
> — lands only half unless both commands are run.
>
> **Before any `sbatch` that uses a knob added since the last sync, check the remote
> file has it:**
>
> ```bash
> ssh smikoyan@login.archer2.ac.uk grep -c LAPLACIAN /work/e609/e609/smikoyan/machine_learning_gpu/archer2/correction_cv_gpu.slurm
> ```
>
> An unread `--export` variable cannot produce an error — Slurm exports it and bash
> ignores it — so there is no failure to notice. The general defence is cheaper still:
> the `[cv]` and `[config]` banners print within a minute of a job starting and record
> every knob, so **a missing field (not just a wrong value) is a stale-sync alarm**.
> Reading them once turns a five-hour loss into a one-minute one.

`scripts/plotter.py` must go to the **shared** `$WORK/scripts/` — `../scripts` from a
sister directory resolves there, and a local copy cannot shadow it:

```bash
rsync -avz scripts/plotter.py smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/scripts/
```

Before `sbatch`, confirm the dataset is there — the rsync deliberately does not carry it:

```bash
ls /work/e609/e609/smikoyan/data/datasets/dataset_spdpconv/dataset_index.csv
```

`config.py` resolves `DATA_DIR` as `<repo root>/data`, and on ARCHER2 the "repo root" is
`/work/e609/e609/smikoyan`. If that path is missing, the job dies at `[data]` with a
`FileNotFoundError`.

### Submitting a CV run — the full sequence

Written for the `--r-sp` run on 2026-08-01 and kept as **the template for every CV
submission since**; only the `--export` list changes. `--r-sp` itself is closed, so read
the sync-and-verify steps, not the flag. **Run the rsyncs yourself** — ARCHER2 needs
keyboard-interactive auth and cannot be automated.

```bash
cd ~/projects/ml_in_cfd && rsync -avz --progress --exclude='__pycache__/' --exclude='*.pyc' --exclude='build/' --exclude='_cache/' --exclude='tutorial_data/' --exclude='runs/' --exclude='logs/' --exclude='*.pdf' --exclude='*.dat' --exclude='*.pt' F-MPI F-SER machine_learning scripts docs smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/
```

```bash
cd ~/projects/ml_in_cfd && rsync -avz --include='archer2/' --include='archer2/correction_gpu.slurm' --include='archer2/correction_cv_gpu.slurm' --include='archer2/capacity_sweep_gpu.slurm' --include='cfd_resnet.py' --include='config.py' --include='create_cfd_dataset.py' --include='data.py' --include='ml_plotter.py' --include='analyse_checkpoint.py' --include='diagnose_residuals.py' --include='summarise_cv.py' --include='collect_runs.py' --exclude='*' machine_learning/ smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/machine_learning_gpu/
```

```bash
cd ~/projects/ml_in_cfd && rsync -avz scripts/plotter.py smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/scripts/
```

**The second one is the one that matters here** and is the easiest to skip: `data.py`,
`create_cfd_dataset.py`, `cfd_resnet.py` and `correction_cv_gpu.slurm` all changed for
`--r-sp`, and only that rsync carries them to the GPU path. Confirm the knob landed, and
that snap8 is indexed there — want `4` and the path:

```bash
ssh smikoyan@login.archer2.ac.uk 'grep -c R_SP /work/e609/e609/smikoyan/machine_learning_gpu/archer2/correction_cv_gpu.slurm; ls /work/e609/e609/smikoyan/data/datasets/dataset_snap8/dataset_index.csv'
```

If the index is absent, run `scripts/dataset.py qc` then `index` on that sweep's
`inputs.dat` there first — the sweep was built on ARCHER2 but the index may never have
been written. Then warm the cache on the login node, or the `amp_stats` pre-pass parses
raw text on a compute node:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && module -q load pytorch/2.9.1a0 && CFD_DATASET=dataset_snap8 python data.py
```

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,DATASET=dataset_snap8,CV_FOLDS=15,WIDTH=128,R_SP=1 archer2/correction_cv_gpu.slurm
```

`DATASET` is **not** optional: it defaults to `dataset_spdpconv`, which has no ζ, and
`R_SP=1` against it aborts at startup (correctly, but it wastes the queue slot).

**Read the banners within the first minute.** A *missing* field, not a wrong value, is the
stale-sync signature, and skipping this has cost three allocations:

```bash
grep -m2 -E '^\[cv\]|^\[config\]|^\[data\] --r-sp' /work/e609/e609/smikoyan/machine_learning_gpu/logs/cfd-cv-gpu-<JOBID>.out
```

Want `r_sp=1` in `[cv]`, `r_sp=True` and `in_ch=9` in `[config]`, and a
`[data] --r-sp: vorticity present for all N rotational pair(s)` line. No `r_sp=` field in
`[cv]` at all means the second rsync did not take — cancel and re-run it.

When it lands:

```bash
cd /work/e609/e609/smikoyan/machine_learning && python diagnostics/paired_cv.py --baseline 14562431 --candidate <JOBID>
```

**Read it against σ = 0.019**, the measured paired re-run noise. Ask for the per-grid and
per-Re breakdown as well as the mean: if `r_sp` helps, the gain should **not** concentrate
on the irrotational pairs, since those are the only ones where `--r-sp` and `--laplacian`
are the same quantity. And keep the expectation calibrated — inverting `r_sp` is already
known to be useless at inference (0.27–7.98 at Re ≥ 0), so a large gain is not the
prediction.

### Checking a sweep — what is verifiable when

The GPU jobs announce their whole configuration in the first minute. **A solver sweep does
not**, and assuming otherwise wastes the run. Two facts drive everything below:

1. **`PRECISIONS="double single"`, so all 102 double runs come first.** Single precision
   starts at `nrun=103`, hours in. Every early banner line reads `nsnap=0`, which is
   *correct* — DP deliberately gets no snapshots — so a `grep -m2` on a fresh log shows two
   double runs and says nothing about the snapshot path.
2. **The solver's argument parser has no `case default`**, so an unrecognised flag is
   silently ignored. A stale binary accepts `-snapratio`, drops it, and runs the old ladder
   without a word. The log alone cannot distinguish that from success.

> **3. Until 2026-08-06, `--export` did nothing for a solver sweep.** Every parameter in
> `scripts/submit_archer2.slurm` was a plain assignment, so an exported value was set and
> then overwritten by the script one line later. Only `OUTROOT`, `RESUME` and `COMPILER`
> ever took — which is why the tutorial's `SCALES="3 6 12 24",NSNAP=0` command would have
> run the default scales with snapshots on, into the right directory, and why the scales
> had to be edited by hand. All parameters are now `${VAR:-default}`, the job prints a
> **`[sweep]` banner** of every resolved value in its first seconds, and **`DRYRUN=1`**
> prints every command line without building or launching anything:
>
> ```bash
> DRYRUN=1 SCALES="3 6 12 24" NSNAP=0 SLURM_SUBMIT_DIR=$PWD bash scripts/submit_archer2.slurm
> ```
>
> **4. `--export` is itself comma-delimited, so a comma inside a value truncates it.**
> Corrected 2026-08-06, having briefly been recorded here the wrong way round.
> `--export=ALL,SCALES=3,6,12,24,NSNAP=0` reaches sbatch as `ALL` / `SCALES=3` / `6` /
> `12` / `24` / `NSNAP=0`: the sweep runs **one** scale and the bare numbers are read as
> names of variables to propagate. Silent, and the same failure `${VAR:-default}` was
> meant to end. **Set list-valued variables in the submitting shell** and let `ALL`
> carry them:
>
> ```bash
> SCALES="3 6 12 24" sbatch --export=ALL,OUTROOT=/work/.../dataset_midscale,NSNAP=0 scripts/submit_archer2.slurm
> ```
>
> Scalars are safe inline. A quoted value (`--export=ALL,SCALES="3 6 12 24"`) also
> survives, since only commas split — but the environment form has less to get wrong.
> Either way the `[sweep] scales` banner line shows what actually arrived.

So check the **binary** and the **script**, both available the moment the job starts, and
treat the log as end-to-end confirmation later rather than as the early alarm:

The numbers below are written for the sweep script's current `NSNAP` — **3** since
2026-08-03, and 8 for `dataset_snap8`, which is what the recorded results are from.
Substitute whatever `run_conditions.txt` reports; the first check is the one that tells you.
`dataset_snap3` was built at `NSNAP=3` on 2026-08-03 and its worked-through counts are
under "Preparing `dataset_snap3`".

| when | check | want |
|---|---|---|
| immediately | `grep -E 'nsnap\|snapratio\|windowsize' <OUTROOT>/run_conditions.txt` | `nsnap : 3`, `snapratio : 1.4` — the sweep script's own settings, written before any solver runs |
| immediately | `strings F-MPI/$(grep -Po 'build_dir\s*:\s*\S+' <OUTROOT>/run_conditions.txt \| awk '{print $NF}')/cfd_single.exe \| grep -c 'keeping the last'` — or just read `build_dir` off the `[sweep]` banner | **1**. And `grep -c 'thresholds from'` → **0** |
| once at `nrun=103` | `grep -m2 'SNAPSHOTS:' <JOB>.out` | `keeping the last 3, one per fall of 1.4x` |
| at the end | `grep -c 'wrote 3 of 3' <JOB>.out` | 102 |
| after | `dataset.py qc <OUTROOT>/inputs.dat` | 0 problems, and no short-ladder note |
| after indexing | `CFD_DATASET=<sweep> python diagnostics/sweep_acceptance.py --reference dataset_spdpconv --fields` | 0 failed. This is the one that would have caught both defects the project shipped; run it before anything trains on the sweep |

**Test for the absence of the old string as well as the presence of the new one.** A
partial sync can leave both, and only the pair of checks catches that. The build happens
inside the job from the synced source, so `strings` on the executable is what will actually
run — not what you hope was copied.

> **Each job builds into its own `F-MPI/build/<SLURM_JOB_ID>/` since 2026-08-06**, so the
> binary to run `strings` on is the one that job built, not a shared `F-MPI/build/`. Both
> the `[sweep] build_dir` banner line and `run_conditions.txt` record the path.
>
> This is what makes **concurrent sweeps possible at all**. Sharing one build directory
> broke them twice over: `build_prec()` runs `make clean` between precisions, so a second
> job deletes the first's objects mid-compile; and copying onto a binary another job is
> executing fails with `ETXTBSY`, *"Text file busy"*. The `Makefile` threads `$(BUILDDIR)`
> through every rule, so the per-job override needed no build-system change.
> `scripts/collect_data.sh` does the same, keyed on its PID. Set `BUILD_DIR=build` on
> either to share a pre-built pair deliberately.

If the build has not started yet, the same test works on the source:

```bash
grep -c 'keeping the last' /work/e609/e609/smikoyan/F-MPI/cfd_mpi.f90
```

The windowsize acceptance test is separate and only readable at the end: no SP run at 1024²
should sit at 250k–430k iterations. Re = 0.5, 1.0, 1.5, 2.5 and 3.7 were the five early
stoppers; `dataset_snap4ws` and `dataset_snap8` both put them at 920k–1480k alongside the
other twelve. `sweep_acceptance.py` runs this check, so it no longer has to be done by eye.

> **Worth fixing when the solver is next touched.** That missing `case default` means every
> flag in this project fails silently when misspelled or unsupported, and stale scripts have
> now cost three GPU allocations whose only symptom was a *missing* log field. An
> `ERROR: unrecognised argument` abort would convert the whole class from silent to loud,
> and it is a dozen lines.

### Repairing a few runs in a finished sweep

Added 2026-08-06 for the three early-stopped SP runs in `dataset_mbase24` (92, 116) and
`dataset_midscale` (80). The constraint that shapes the whole procedure:
**`merge_sp_repair.py` can only splice a repair into a base sweep if the run numbers
match**, and run numbers come from sweep *position* —
`nrun = 1 + ((prec_i·N_RES + re_i)·N_SCALES + scale_i)`. So a repair must **not** trim
`RES` or `SCALES` to the runs it wants: that changes `N_RES`/`N_SCALES` and renumbers
everything. Keep the full lists and select with `ONLY_RUNS`.

**Look the numbers up in the base sweep's `inputs.dat`** rather than recomputing them —
the `run_number` column is authoritative and the arithmetic is exactly what goes wrong.

```bash
cd /work/e609/e609/smikoyan && SCALES="4 8 16 32" ONLY_RUNS="92 116" sbatch --export=ALL,OUTROOT=/work/e609/e609/smikoyan/data/datasets/dataset_mbase24_repair,MBASE=24,NBASE=24,NSNAP=0,WINDOWSIZE_BASE=40000 scripts/submit_archer2.slurm
```

```bash
cd /work/e609/e609/smikoyan && python3 scripts/merge_sp_repair.py --base data/datasets/dataset_mbase24 --repair data/datasets/dataset_mbase24_repair --out data/datasets/dataset_mbase24_fixed
```

`merge_sp_repair` replaces `psi_<nrun>.dat` and patches the metadata row, but **not**
`zet_` or snapshot files. On a sweep with `NSNAP > 0` the repaired run's snapshots are
still the early-stopped ones, so copy them across before indexing.

**Weigh this against simply excluding.** Three pairs of 136 are affected. Dropping the
affected Re at evaluation (`--test-re-values`, listing the values to *keep*) costs 4 and 8
pairs and needs no sweep at all. On a test set that is usually the better trade.

### Building the dataset on ARCHER2

`dataset_spdpconv` exists only locally. Do **not** rsync 641 MB — both inputs are already
on ARCHER2 and the merge script is pure stdlib:

```bash
cd /work/e609/e609/smikoyan && python3 scripts/merge_sp_repair.py --base data/datasets/dataset_dpconv --repair data/datasets/dataset_dpconv_sp32 --out data/datasets/dataset_spdpconv
```

Then index it (`dataset.py` pulls in pandas via `plotter`, so it needs the venv):

```bash
cd /work/e609/e609/smikoyan && module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate && python scripts/dataset.py qc data/datasets/dataset_spdpconv/inputs.dat && python scripts/dataset.py index data/datasets/dataset_spdpconv/inputs.dat
```

Expect `17 psi files replaced, 17 rows replaced, 0 appended` and `102 matched pair(s),
0 problem(s)`. Anything else means the ARCHER2 inputs differ from what was merged locally —
stop and find out why.

**Warm the cache on the login node** before submitting, or the `amp_stats` pre-pass in
`main()` parses raw `.dat` text on a compute node:

```bash
cd /work/e609/e609/smikoyan/machine_learning && CFD_DATASET=dataset_spdpconv python data.py
```

### Preparing `dataset_snap3`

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

### The GPU QoS shapes how work is submitted

| QoS | MaxSubmitJobsPerUser | MaxJobsPerUser | MaxWall |
|---|---|---|---|
| `gpu` | 4 | 1 | 01:00:00 |
| `gpu-shd` | 2 | 1 | 12:00:00 |
| `gpu-exc` | 2 | 1 | 12:00:00 |

**`MaxJobsPerUser = 1`** is the binding one: only one GPU job runs at a time, so multi-job
sweeps buy no wall-clock time — they only add queue waits. And `MaxSubmitJobsPerUser = 2`
rejects `sbatch --array=0-4` outright with `QOSMaxSubmitJobPerUserLimit`, because Slurm
counts array tasks individually. Hence `archer2/correction_cv_gpu.slurm`, which loops the
folds inside one 12 h job, writes each fold's `best.json` as it goes, and stops cleanly
(naming the folds left and the `FOLD_START` resume command) rather than being killed
mid-fold.

**The standard (CPU) queue does not contend with this**: 64 submitted, 16 running. A solver
sweep and a GPU training job can run at the same time.

### Layout on ARCHER2

GPU work lives in `machine_learning_gpu/`, a **sister** directory to `machine_learning/`,
so `config.py`'s `PROJECT_ROOT = dirname(ML_DIR)` still resolves to `$WORK` and the shared
`data/datasets/` is found without re-uploading 641 MB.

One consequence: `data.py:15` and `ml_plotter.py:19` insert `../scripts` on `sys.path`,
which from a sister directory is the **shared** `$WORK/scripts`. `plotter.py` therefore
cannot be isolated per-experiment, and a local copy cannot shadow it.

**Do not reintroduce a pandas import anywhere reachable from `cfd_resnet.py`** — the GPU
job dies at import with a numpy ABI `ValueError`. `diagnostics/tests/test_final.py` guards
this by running the trainer end to end with pandas and torchvision stubbed to raise
`ImportError`. Run it after any change to the training path:

```bash
cd machine_learning/diagnostics/tests && ../../../.venv/bin/python test_final.py
```

### Success criteria for a training run, in order

1. `val_relL2` clearly below 0.7 and still falling.
2. **`val_improvement` < 1.0** on held-out Re — the headline metric,
   `‖(ψ_sp + correction) − ψ_dp‖ / ‖ψ_sp − ψ_dp‖`. Below 1.0 the correction helps; at or
   above it is making the field worse. Watch this, not relL2. **Read the per-grid line, not
   the mean.**
3. Per-grid breakdown showing where the result comes from.

---

## What to watch in the log — and what the log cannot tell you

`dAmp` is printed per epoch and per grid in **log₁₀ units**, directly comparable to the
log₁₀(2) = 0.30 threshold below which a correction can help at all. `imp` is shown as
`mean/median`. Both are useful for watching a run *progress*.

**Do not use them to decide which head to fix.** That inference was made here and it was
wrong: the `dAmp` column looked amplitude-limited on 14518655, and computing both oracles
showed the shape head carried 2.4× the marginal value. The column compares per-grid *means*
against a per-sample threshold, and the two heads compound —

```
improvement ≈ sqrt((f − 1)² + f²·ε²)      f = amplitude factor, ε = shape error
```

— so the amplitude factor *multiplies* the shape error and neither term alone ranks them.
Run the measurement instead:

```bash
python analyse_checkpoint.py runs/<jobid>/best.pt --split both
```

That prints the improvement ratio recomputed with each head replaced by its oracle, and the
marginal value of fixing each. `--split both` additionally separates a fitting failure (bad
on train *and* val — wants capacity) from a generalisation failure (fine on train, bad on
val). Add `--plot` for the field-level view.

**Quote the plateau, not the selected epoch.** `best.pt` is chosen on validation and then
reported on that same split. Selection bias is −0.034 on average across 15 folds (range
−0.003 to −0.124), always flattering. `cv_readout.py` reports both.

---
## Environment gotchas (these cost real time)

> **Re-index an old sweep before using it as a transfer test set.** Found 2026-08-04 and
> it is silent. A model trained with `--snapshots train` carries `log10(snap_error)` as a
> conditioning plane. Sweeps indexed before 2026-07-30 — `spdpconv`, `converged`,
> `dpconv` — have no `snap_error` column, so `derive_params` floors the NaN to `1e-8`.
> On `nr512_s16_re2.25`, whose `psi_sp` is **bit-identical** between `snap3` and
> `spdpconv`, the recorded errors are `8.398e-06` and `nan`, and the transfer score moves
> **0.3783 → 0.8598**. That is a schema difference reported as a generalisation failure.
> `python scripts/dataset.py index data/datasets/<sweep>/inputs.dat` fixes it; sweeps
> indexed now are fine even at `NSNAP=0`, because `snap_error` comes from the run's
> `single_error` column.

> **This project moves between two machines and they differ.** Confirm which one you
> are on before trusting anything below — `wsl.exe -l -v` and `readlink data`.

| | **Machine A** (2026-07-26, -29) | **Machine B** (2026-07-27, -28) |
|---|---|---|
| repo | `~/projects/ml_in_cfd` | `~/summer_internship` |
| distro | `Ubuntu-24.04` | `Ubuntu` |
| `data/` → | `../data/ml_in_cfd` (i.e. `~/projects/data/ml_in_cfd`) | `~/cfd_data` |
| git from Windows | **fails**, "dubious ownership" — use WSL | works |
| Python | 3.12.3, torch 2.13.0+cu130 | 3.14.4, torch 2.12.1+cu130 |

numpy 2.3.5 / pandas 2.3.3 on both. Adjust any `cd` in this file accordingly — the rsync
command above is written for Machine B.

- **Diagnostics take `CFD_DATASET` and resolve their own paths.** A bare
  `../../.venv/bin/python poisson_check.py` reproduces the number recorded in
  `diagnostics/README.md`; `CFD_DATASET=dataset_spdpconv ../../.venv/bin/python
  poisson_check.py` re-derives it on current data. **If you add a script there, import
  `_paths` and use `_paths.use_dataset(...)` rather than an absolute path** — hardcoded
  paths have twice made a committed diagnostic unrunnable, most recently
  `snap_target_check.py`, which pointed at a scratch directory that no longer existed, so
  the number it produced could not be rechecked at all.

- **`data/` is a symlink whose target sits outside the repo, on both machines.**
  **Windows cannot follow it** — the path reports "does not exist" (Machine B) or an
  I/O error (Machine A) even though it is fine inside WSL. Anything touching `data/`
  must run inside WSL. A naive recursive `grep` from Windows will hang or silently skip
  it rather than erroring, which is worse.
- **`F-MPI` builds locally with gfortran — smoke-test every solver change before it is
  rsynced.** Four parameters once drifted between repo and cluster precisely because
  nothing here was buildable.

  ```bash
  cd ~/summer_internship && make -C F-MPI && mpirun -n 1 F-MPI/build/cfd.exe 1 2000 -r 1.0 -v 1.0 -tol 1e-8 -convmode window -windowsize 500 -outdir /tmp/fmpi_smoke
  ```

  For a sweep-like build you need both precisions, which is what
  `diagnostics/nsnap_choice.sh` does at the top if the executables are absent:
  `make -C F-MPI FC=mpif90 PREC=single`, copy to `build/cfd_single.exe`, then clean and
  `make -C F-MPI FC=mpif90` for double.

  The Makefile detects GNU Fortran and adds `-ffree-line-length-none`
  `-fallow-argument-mismatch` only then, so the ARCHER2 CCE build is byte-identical.
  Eight lines in `cfd_mpi.f90`/`cfdio_mpi.f90` run to 139–183 columns, against a comment
  at the top of that Makefile asserting the source stayed inside the 132-column standard —
  the source was deliberately not rewrapped, because editing solver text to satisfy a
  build flag is the wrong risk.
- **Calling into WSL from the Windows Bash tool** needs MSYS path conversion disabled,
  or `/home/...` gets rewritten to `C:/Program Files/Git/home/...`:
  ```bash
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash -c '...'
  ```
  Use `bash -c`, not `bash -lc`: the login shell re-runs the profile and eats shell
  variable assignments made in the command string. Prefer literal paths over variables,
  and use `<<PYEOF` heredocs rather than nested quotes for Python.
- **Python:** `.venv/bin/python`, and **the version differs by machine** — see the table
  above, which is authoritative: **3.14.4 / torch 2.12.1+cu130 on Machine B**, **3.12.3 /
  torch 2.13.0+cu130 on Machine A** (confirmed 2026-08-01). numpy 2.3.5 on both. Invoking
  it as `../.venv/bin/python` from `machine_learning/` prints two harmless `sys.prefix`
  RuntimeWarnings; they are cosmetic, not a broken venv. The Windows-side Pythons have no
  numpy/torch at all.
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

1. **"Where things stand" at the top of this file.** Train on `dataset_spdpconv`, use
   width 128, Level 1 is met at plateau 0.6240, snapshots help. Then **"What to do next"**
   for the reasoning, and **`docs/NEXT_STEPS_TUTORIAL.md`** for the work itself — that file
   is the ordered queue with the commands and the per-step checks. If you are here to *do*
   something rather than to understand it, go straight there after the status table.
2. `docs/model_fixes_explained.md` — why each change was made, with the transferable rule
   behind it. **§0 first**: it lists which of this project's conclusions were wrong. Then
   §3.13–3.15, the three lessons that cost the most time (noise floor, cross-validating the
   right question, and what a train/val gap does not tell you).
3. `docs/HISTORY.md` — only if you need to know *why* something was concluded, or you are
   re-deriving a number and need to know which sweep it came from. It carries the
   2026-07-27 diagnosis, the DP-reference and SP-window-mode arc, the full result arc of
   2026-07-29/30 (jobs 14545701, 14550702, 14551869, 14551943), the CPU-era cost and
   amplitude analysis, and the six silent drifts. **Nothing in it is current.**
4. `machine_learning/diagnose_residuals.py` — the learnability gate, and the reasoning it
   encodes.
5. `machine_learning/cfd_resnet.py` — the module docstring explains the three deliberate
   departures from the reference paper (dilation, no normalisation, replicate padding).
   Then `evaluate()` for the metric definitions and `calibrate_shrink()` for the damping.
6. `machine_learning/analyse_checkpoint.py` — the shape-vs-amplitude decomposition. This is
   the tool that decides what to work on next; the per-epoch log cannot.
7. `machine_learning/plot_dataset_overview.py` — field triptychs, amplitude vs SP
   iterations, and the two-dataset reference-shift comparison. That last figure is what
   exposed the DP problem; draw it after every regenerated sweep. PNGs are gitignored, so
   run the script rather than looking for committed images.
8. `machine_learning/archer2/correction_gpu.slurm` — the current training path. Its header
   explains why no venv is needed, why pandas must not come back, and the hard GPU check.
   `correction_cpu.slurm` is **deprecated** and kept only for provenance.
9. `docs/ml_run_log.xlsx` — every run and every metric, five sheets. Rebuild it with
   `python machine_learning/collect_runs.py` rather than editing cells. The Datasets sheet
   is the one place recording which sweeps are quotable.
10. `machine_learning/diagnostics/README.md` — every one-off analysis that produced a
    number quoted anywhere, with its dataset and whether the finding still stands. Read it
    before re-running any of them: several predate the convergence fixes and will now give
    different answers.

---

## Flag reference

Grouped by when each flag appeared, because that is what tells you whether an older run
could have used it. A checkpoint written before a flag existed is not merely "flag off" —
`analyse_checkpoint.py` builds `args` from `SimpleNamespace(**a)`, so a missing key
*raises* rather than defaulting, and every flag below that changes the input stack or the
architecture needs a `a.get(..., <default>)` fallback there.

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
| `-nsnap N` | 0 | Keep the **last N** states on the way to convergence, written at the end as `psi_<run>_sNN.dat` / `zet_<run>_sNN.dat` with one line each in `snapshots_<run>.txt` recording the iteration and error. `s01` is the oldest retained, `s<N>` the closest to converged. Refuses to run without `-tol`. |
| `-snapratio R` | 1.4 | *Added 2026-07-31.* The factor the error must **fall by** between snapshots. This, not `-nsnap`, controls where they land — see "Convergence snapshots". Aborts if ≤ 1, which would silently never trigger. |

The converged `zet_<run>.dat` is now dumped unconditionally for rotational runs. That is
what makes `r_sp = ∇²ψ_sp − ζ_sp` formable for **all 17 Reynolds values** rather than
only the 6 irrotational ones — the gate on the whole Poisson thread and on the physics
loss re-test.

`scripts/submit_archer2.slurm` sets `NSNAP=8 SNAPRATIO=1.4`, **reduced precision only**. A
partially converged DP field is not a target anything wants to predict, and every SP
snapshot pairs with the run's one converged DP field anyway.

Both are broadcast to every rank. `writerawfieldfiles` is collective, so ranks disagreeing
on either would buffer different numbers of snapshots and enter the flush loop a different
number of times — a hang, not a wrong answer.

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

### Flags added 2026-08-01 — the true PDE residual as an input

| flag | default | what it does |
|---|---|---|
| `SNAPSHOTS` (slurm) | `none` | *Added 2026-08-02.* Passes `--snapshots none\|train\|both` to the trainer from `sbatch` — it had no knob before, so `--export=ALL,SNAPSHOTS=train` was silently ignored. `train` takes the training set 80 → 720 at `--min-side 64` on `dataset_snap8`; budget ~2.9 h per fold. Banner field is `snapshots=`. |
| `--r-sp` | off | **Measured a small negative (job 14597201); do not use as an input.** Add `r_sp = ∇²ψ_sp − ζ_sp` as an input plane, RMS-normalised per sample. `in_ch` 8 → 9. The real version of `--laplacian`: the vorticity is subtracted, so this is the source term of `∇²c = (ζ_dp − ζ_sp) − r_sp` rather than a vorticity-dominated proxy, and the Laplacian is taken against the **exact Dirichlet halo** rather than replicate padding. **Requires a sweep with the ζ dump**; on an older one the trainer aborts in its first seconds listing the Re that lack it, rather than assuming zeros. Slurm: `--export=ALL,DATASET=dataset_snap8,R_SP=1`. |

**`config.DEFAULT_DATASET` moved to `dataset_snap8`** in the same commit. That is what a bare
`python data.py`, a diagnostic, or a notebook reads when `CFD_DATASET` is unset — so anything
re-derived without an explicit dataset now lands on snap8 rather than `dataset_spdpconv`. The
two agree on the converged half by construction, but pin `CFD_DATASET` when reproducing an
older number.

**The batch keys were renamed in the same commit**: `image_sp`/`image_dp` → **`psi_sp`/`psi_dp`**,
so `zeta_sp`/`zeta_dp` can join them for §2b without a second rename. The new plane's key is
`r_sp`. The transform's *internal* `sample["image"]` is unchanged and should stay that way —
it handles one field at a time and does not know which quantity it holds, which is what lets
one transform serve all of them.

Three things about the construction, because the obvious reading is wrong on each:

- **It is built in `data.py`, not `make_input`.** The exact halo needs the per-pair hole
  geometry, which lives in the *key* and never reaches `make_input` — the batch carries only
  `run_params` (re, scale), `grid_nx`, `snap_error` and `snapshot`.
- **The geometry is parsed from the key, not hardcoded.** `geometry_from_key` reads
  `rw`/`rl`/`bw`/`bl` (and optional `vi`), so the channel stays correct under the Level 3
  geometry change. The guard is on a token being *absent*, never on a value being zero —
  conflating the two is how a parser starts inventing defaults.
  **The justification for that used to be wrong and is corrected here.** This line read
  "a hole of width 0 is legitimate — that is what 'remove a hole' means". **Measured false
  2026-08-06** (`diagnostics/geometry_span.py`): `-wbbase 0` does not remove the hole, it
  produces a **one-cell hole at full flux**, bit-identical to `-wbbase 1 -bbase 9`, while
  recording `b_width=0` and passing QC. The boundary condition has exactly two level sets
  joined by one ramp per hole, so a single hole leaves the inlet flux nowhere to go; there
  is no width that means "absent". The solver now refuses widths < 1, so no sweep can
  contain `bw0`. **Level 3 moves the holes instead** — see §6.
- **`poisson_check.py`, `dp_quality.py`, `poisson_why.py` and `verify_fix.py` now import the
  shared helpers** instead of carrying their own copies. All four outputs verified unchanged.

> **A pre-existing bug surfaced while doing this and is NOT fixed.** Importing
> `poisson_check` executes its module body, including `_paths.use_dataset(...)`, which
> **overrides the dataset the importing script just chose**. `dp_quality.py` sets
> `dataset_converged` on line 24 and then loses it on line 27. So those three diagnostics
> have been running against whatever `poisson_check`'s default was, not the sweep
> `diagnostics/README.md` records for them. The fix is to move each script's `use_dataset`
> call below the import, or give `poisson_check` a `__main__` guard — left alone because it
> changes which sweep three published-number diagnostics read. **Decide before the write-up.**

### Flags added 2026-08-06 — geometry, repair, and the arms that had no knob

Solver (`F-MPI` only):

| flag | default | what it does |
|---|---|---|
| *(guard)* | — | `-wrbase`/`-wbbase` **< 1 now aborts**, after the broadcast so every rank stops together. A zero-width hole is a one-cell hole at full flux, not an absent one. |

`scripts/submit_archer2.slurm` — **every** parameter is now `${VAR:-default}` and therefore
overridable. Before this, only `OUTROOT`, `RESUME` and `COMPILER` were; the rest were plain
assignments that overwrote whatever `--export` had set, silently.

| knob | default | what it does |
|---|---|---|
| `WRBASE WBBASE HBASE BBASE` | 5 5 15 10 | Hole widths and positions, in base units. Widths must be ≥ 1. |
| `MBASE NBASE` | 32 32 | Box size at scale 1. **`NBASE` is the decomposed axis** — it drives the rank-divisibility check. `MBASE` used to size that check without reaching the solver, so setting it validated the wrong grid. |
| `FC` | `ftn` | Fortran wrapper. `FC=mpif90` builds anywhere. The build now *checks* it exists and prints what is on PATH rather than failing inside the Makefile. |
| `BUILD_DIR` | `build/$SLURM_JOB_ID` | Per-job build output, which is what makes **concurrent sweeps possible** — see "Checking a sweep". `BUILD_DIR=build` shares one deliberately. |
| `ONLY_RUNS` | *(all)* | Run only these run numbers. **This is what makes a repair sweep possible**: `merge_sp_repair.py` needs matching run numbers, and those come from sweep position, so a repair must keep the full `RES`/`SCALES` and select here instead of trimming them. |
| `DRYRUN` | 0 | Print every resolved command line, build and launch nothing. |
| `PRECISIONS RES SCALES CONVMODES TOLS NUMITER V_INFILL NSNAP SNAPRATIO WINDOWSIZE_BASE MAX_TASKS` | as before | Now actually overridable. |

`machine_learning/archer2/correction_cv_gpu.slurm`:

| knob | default | what it does |
|---|---|---|
| `PARAMS` | 1 | `0` passes `--no-params`, dropping the `eff_re`/`log2(grid)`/`is_irrot` conditioning planes. |
| `CONVERGENCE` | 1 | `0` passes `--no-convergence-feature`. **Not independent of `PARAMS`** — the convergence planes ride inside the params vector, so `cfd_resnet.py:1253` aborts on `--no-params` without it. The script refuses the combination up front. `PARAMS=0` therefore implies a **two-variable** change against a `--snapshots train` baseline; test no-params against `14567818` (`--snapshots none`) instead if you want one variable. |

**The resume line now echoes the full knob set.** It used to print `FOLD_START` alone, so a
resumed job silently reverted to `dataset_spdpconv`, `WIDTH=64`, `DEPTH=6`,
`SNAPSHOTS=none` — `--export=ALL` propagates the *submitting* shell, and a fresh login
shell has none of these.

> **`--export` is itself comma-delimited. Never put a comma in a value.**
> `--export=ALL,SCALES=3,6,12,24` arrives as `ALL` / `SCALES=3` / `6` / `12` / `24`. Set
> list-valued variables in the submitting shell and let `ALL` carry them:
> `SCALES="3 6 12 24" sbatch --export=ALL,OUTROOT=… …`. This cost a job on 2026-08-06: the
> malformed list broke environment inheritance badly enough that `ftn` left `PATH`, and it
> surfaced as `make: ftn: Command not found` against a Makefile line number.
