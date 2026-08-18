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
| **1. Interpolation** | Improve at Re inside the sampled range (bounds −1, 0 … 3.7) and scales 2–32 | **MET.** Leave-one-Re-out at width 128, 15 exhaustive folds, `dataset_snap8` (job **`14722007`**): plateau **0.5530 ± 0.1938**, 95 % CI **[0.4457, 0.6604]**, entirely below 1.0, **0 of 15 folds ≥ 1.0**. And the "upper bound" claim is now **measured, not asserted**: the deployment model scores **0.4065** on `dataset_remid`, 8 Reynolds numbers it has never seen. (Superseded in turn: 0.5928 snap3, 0.6240 without snapshots, 0.8307 at width 64) |
| **2. Extrapolation** | Improve with Re = 3.7 held out; at 2048²; better still on a non-32-base grid such as 1000×1000 | **MET, 2026-08-13.** Unseen grid sizes transfer — `midscale_fixed` at 96/192/384/768 scores **0.4094** from snap8 f13. **2048²**, a grid *and* a `log2(grid)` never trained on, lands below 1.0 on all three checkpoints: **0.6980** / **0.7749** / **0.7532**. The Re endpoint held out scores **0.3878**, *better* than the interior plateau |
| **3. Transfer** | Same method and architecture — **not** the same weights — on a different geometry: holes moved, or one removed | **SPLIT, 2026-08-14, and the answer depends on the training set.** From **one** geometry nothing transfers: four sweeps at 0.9592–1.4795. From **three** pooled (`snap8:geomclose:geomasym`, `--geom-plane`), one held-out geometry transfers — `geomwide` **1.4795 → 0.6423** — and the other gets worse — `geomfar` **0.9592 → 1.0903**. **n = 2, so not met**, but "geometry does not transfer" is no longer correct. The split tracks hole *position* inside vs outside the trained span |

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

**That reframing was written before the run and it held**, and has kept holding as the
configuration improved: 0.8307 plateau at width 64 (job 14551869), 0.6240 once width went
to 128 (job 14562431), 0.5928 with 3-rung snapshots (`14621620 + 14634553`), **0.5530 with
the 8-rung ladder** (`14722007`, current).

**And the "upper bound" half of the argument stopped being an assertion on 2026-08-13.**
It had been asserted since 2026-07-29 and never tested. The deployment model (`14725183`,
`--no-val` on snap8) scores **0.4065** on `dataset_remid` — 8 Reynolds numbers interleaved
at the midpoints of the trained grid, 40 pairs, none of them ever seen — against the CV
plateau of 0.5530. So **the CV plateau is an upper bound on deployed error, not an estimate
of it**, by roughly 0.15. For the write-up: quote **0.5530** as the cross-validated result
and **0.4065** as the held-out deployment number, and say that leave-one-Re-out removes a
Re entirely while deployment interpolates at half the distance with both neighbours present.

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

## Every number worth quoting, and where it came from — assembled at the freeze

**Written 2026-08-14 for the write-up.** One place, so nothing has to be reconstructed
from the narrative below. Every value here was re-derived on the day from the tracked
artefacts, not transcribed. Where a claim depends on a choice, the choice is named.

### The headline results

| Claim | Number | Provenance | Read it with |
|---|---|---|---|
| Cross-validated improvement | **0.5530 ± 0.1938**, CI [0.4457, 0.6604] | `14722007`, 15 leave-one-Re-out folds, `cv_readout.py` | **0 of 15 folds ≥ 1.0.** Quote the plateau, not the selected epoch (0.4822), which flatters by 0.071 |
| Deployed, on genuinely unseen Re | **0.4065** | `14732346`, deployment model on `dataset_remid`, 40 pairs, 8 Re | The CV plateau is an **upper bound**, and this is the measurement that proved it |
| Re endpoint held out | **0.3878** | `14731820`, Re = 3.7 held out | One fold, no error bar. Say "one run scored 0.3878", not ± |
| Unseen grid sizes | **0.4094** | snap8 f13 on `midscale_fixed`, 96/192/384/768, 68 pairs | None of those grids trained on |
| 2048² | **0.7749** (snap8 f13), 0.6980 (snap3 f13), 0.7532 (deployment) | `transfer_chunked.py`, 9 pairs | `log2(grid) = 11`, outside the trained 5–10. Worse than interior grids, as predicted. n = 9 |
| Speedup at 1024² | **2.71×** against a **2.72×** ceiling | `cost_model.py --device cuda`, ARCHER2 | **Never without the accuracy line.** Crossover at 256²; below it DP is cheaper |
| **PDE agreement of the corrected field** | **1.0518**, worse on **51/51** pairs | `analyse_checkpoint.py --physics` on `14722007_cv15f13` | **The correction is a better estimate of ψ_dp, not a better solution of the equations.** Floor (perfect ψ-correction) is 0.045, so the ceiling is ~22× and the model gives 1.05. Do not call the corrected field "more physical" |

### What actually made the model better

| Change | Paired difference | CI | Folds better | Verdict |
|---|---|---|---|---|
| Width 64 → 128 | **−0.2053** | [−0.264, −0.147] | 15/15 | the only capacity change that ever separated |
| Snapshot augmentation | **−0.0681** | [−0.1310, −0.0052] | 13/15 | report as a *scheme* — the convergence planes are a precondition |
| 3 → 8 snapshot rungs | **−0.0420** | [−0.0816, −0.0024] | 10/15 | separated **on `best_robust`** |
| 3 → 8 rungs, *paired on the plateau* | **−0.0398** | [−0.0959, +0.0163] | 11/15 | **NOT separated** — see §3.16 of `model_fixes_explained.md` |

**The rung curve is flat until 8:** 3 → 0.5928, 4 → 0.5948, 5 → 0.5839, 8 → 0.5530, all on
identical partitions. Neither 4 nor 5 separates from 3.

### Everything that did not work — each one a measured null, not an untried idea

| Change | Result | Verdict |
|---|---|---|
| Width 128 → 256 | −0.0768 | not separated |
| Depth 6 → 8 | +0.0073 | not separated |
| Dilation reach, RF 257 → 1025 | −0.0070, CI [−0.0477, +0.0337] | not separated |
| Padding `zeros` → `replicate` | +0.0293, CI [−0.0169, +0.0754] | not separated |
| `--laplacian` | +0.0125 | not separated |
| `--r-sp` | +0.0478, CI [+0.0166, +0.0791] | a real small **cost** |
| `--target dzeta` | 2.716 against 0.6240 | refuted outright |
| `--no-params` | +0.4767, 1/15 folds | conditioning is load-bearing |
| `--no-convergence-feature` | all 4 folds above 7.0 | precondition, not an extra |

**Four architecture nulls in a row** is itself the finding: capacity, depth, padding and
receptive field are all saturated at width 128 / depth 6 / `zeros` / RF 257.

### Noise floors — nothing below these is a result

| Quantity | Value |
|---|---|
| Paired re-run floor (GPU non-determinism) | **σ = 0.019** |
| Fold-to-fold spread | σ ≈ 0.19–0.25, so **no unpaired difference below ~0.4 resolves** |
| Within-fold plateau scatter | 0.013–0.019 — **not** an error bar on a configuration |

### Geometry transfer, both halves

| Test sweep | snap3 f13 | snap8 f13 | multi-geometry f13 |
|---|---|---|---|
| `geomwide` | 1.5199 | 1.4795 | **0.6423** |
| `geomfar` | 1.0114 | 0.9592 | **1.0903** |
| `mbase24_fixed` | 1.3318 | 1.3321 | 1.0214 |
| `vinfill2` | 1.2433 | 1.2012 | 1.0910 |
| `midscale_fixed` (control) | 0.4336 | 0.4094 | 0.3898 |
| `2048` (control) | 0.6980 | 0.7749 | 0.6814 |
| `remid` (control) | — | — | 0.4406 |

The multi-geometry model's own CV plateau is **0.6698 ± 0.1834**. **Do not read that against
0.5530** — its validation draws from three geometries rather than one, so it is a harder
question, not a worse model.

### Numbers about the solver, not the model

| Fact | Value |
|---|---|
| float32 step-norm floor at 1024² | **2.82e-06 at 248 000 iterations**, and it **rises** thereafter |
| Irrotational SP run | update reaches **exactly zero** at iteration 1 480 000 |
| SP vs DP iterations at 1024² | 1.12 M against 1.92 M (median) |
| Jacobi stability ceiling | `re_in > 3.7` diverges at **every** scale |
| N²·ε exponent | 2.058, CI [1.922, 2.193], R² 0.916 |

---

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

## Where things stand — 2026-08-13

**Train on `dataset_snap8` with `--snapshots train`, width 128, depth 6, padding `zeros`,
`--min-side 64`. Level 1 is met at plateau 0.5530 with 0 of 15 folds above 1.0. Level 2 is
MET — unseen grid sizes transfer at 0.4094 and 2048² lands below 1.0 on all three
checkpoints. Level 3 SPLITS: from one training geometry nothing transfers, but with three
in the pool one of the two held-out geometries transfers (`geomwide` 1.4795 → 0.6423) and
the other does not (`geomfar` 0.9592 → 1.0903). n = 2, so it is not Level 3 met — but
"geometry does not transfer" is no longer the right sentence.**

> Restated 2026-08-13. This paragraph said `dataset_snap3` / 0.5928 / "Level 2 half met"
> until now, which contradicted the status table directly below it — `snap8` became the
> training set on 2026-08-12 and 2048² landed on 2026-08-13. **Note the split reference:
> quote the snap8 plateau for Level 1, but every transfer number in this file was scored
> from the snap3 `f13` checkpoint and has not been re-scored on snap8.**

**Every configuration question is now closed.** Physics as an input, the ζ retarget,
capacity, depth, padding, the conditioning planes, and the dilation reach — all measured,
all either null or a cost. Nothing about the architecture is worth another GPU slot. What
is left is the multi-geometry read-out, one GPU timing run, and the write-up.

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
| **The current best** | **`14722007`** — `dataset_snap8`, `--snapshots train`, width 128, depth 6, padding `zeros`, `--min-side 64`, 15 leave-one-Re-out folds **in one job** (2026-08-12, the first run on the 4-way parallel `correction_cv_exc.slurm`). Plateau **0.5530 ± 0.1938**, 95 % CI **[0.4457, 0.6604]**, best-epoch 0.4822 ± 0.1518, **0 of 15 folds above 1.0**. **Best fold is `f13`** again (held-out Re 0.75), robust **0.2707** — `runs/14722007_cv15f13/best.pt`. **It beats the snap3 sweep on the same folds**: paired **−0.0420, CI [−0.0816, −0.0024], 10/15 better**, partitions verified 15/15. |
| **The transfer set HAS now been re-scored on snap8 — use these** | The line that used to sit here said no transfer number had been re-scored on `14722007`. **That is out of date as of 2026-08-14.** Full table, snap8 f13 (`runs/14722007_cv15f13/best.pt`) against the snap3 f13 numbers this file quoted for a week: `geomfar` **0.9592** (was 1.0114), `geomwide` **1.4795** (1.5199), `mbase24_fixed` **1.3321** (1.3318), `vinfill2` **1.2012** (1.2433), `midscale_fixed` **0.4094** (0.4336), `2048` **0.7749** (0.6980). **Quote the snap8 column** — it is the model the Level 1 headline describes. The one inversion is 2048², where snap3 is better; n = 9 there, so say so rather than smoothing it. The snap3 predecessor is `14621620 + 14634553`, plateau 0.5928 ± 0.2426. |
| **Level 1 — MET** | Every Reynolds number improves, 0/15 folds ≥ 1.0. **Quote the plateau, 0.5530, not a fold.** Superseded predecessors, each the headline in its turn: 0.5928 (snap3), 0.6240 (14562431, no snapshots), 0.8307 (width 64). **They are on different training sets and are not directly comparable** — the honest statement of each gain is the paired comparison: **−0.2053** for width 64 → 128, **−0.0681** for snapshots, **−0.0420** for 3 → 8 rungs (but see the plateau-pairing caveat under "How many rungs"). |
| **Level 2 — MET, 2026-08-13** | **Unseen grid sizes transfer, and so does 2048².** `midscale_fixed` (96/192/384/768, none trained on) scores **0.4336** zero-shot from snap3 f13 and **0.4094** from snap8 f13. **2048²**, a grid and a `log2(grid)` value never trained on, lands **below 1.0 on all three checkpoints**: snap3 f13 **0.6980**, snap8 f13 **0.7749**, deployment model **0.7532** (n = 9, one pair per Re, chunked). Worse than the interior grids, as §5 predicted — the amplitude head is extrapolating on `log2(grid)` outside its trained 5–10 range — but the correction still helps. **Note the one inversion:** snap8 beats snap3 everywhere else and is *worse* here (0.7749 vs 0.6980); n = 9 makes that thin, so say so rather than smoothing it over. |
| **Level 3 — "no" was for a SINGLE training geometry, and that is now superseded** | **From one geometry, geometry does not transfer.** Zero-shot from snap3 f13: `geomfar` **1.0114** (40/85 pairs improving), `mbase24_fixed` **1.3318** (21/68), `geomwide` **1.5199** (30/85), `vinfill2` **1.2433** (23/50) — all at or above "predict nothing". **The control passes exactly**: `spdpconv` restricted to f13's own held-out Re = 0.75 returns **0.2676** against a 0.2676 validation, gap −0.0. **Reproduced on a second checkpoint** (f0): 1.0191 / 1.3242 / 1.4222 / 1.2430. **But with THREE geometries in training the picture changes — see the row below.** |
| **Level 3 with multi-geometry training — 2026-08-14, and it SPLITS** | **`14730758 + 14739002`**, pooling `snap8 : geomclose : geomasym` with `GEOM_PLANE=1`, 15 folds, scored from `f13`. Against the single-geometry snap8 f13 baseline on the same sweeps: **`geomwide` 1.4795 → 0.6423** (a held-out geometry that now transfers comfortably), **`mbase24_fixed` 1.3321 → 1.0214**, **`vinfill2` 1.2012 → 1.0910**, but **`geomfar` 0.9592 → 1.0903, i.e. WORSE**. So it is not "multi-geometry training fixes geometry transfer" and not "it does nothing" — one of the two held-out geometries is fixed outright and the other is not. **n = 2 geometries; do not report this as Level 3 met.** |
| **Why the split, and it is a hypothesis not a measurement** | **Hole POSITION looks like the variable, and the two held-out sweeps sit on opposite sides of the trained span.** Training spans `r_loc` ∈ [5, 20] and `b_loc` ∈ [6, 20] (`snap8` rl15/bl10, `geomclose` rl5/bl20, `geomasym` rl20/bl6). **`geomwide` is rl8/bl16 — both INSIDE**, and it transfers at 0.6423. **`geomfar` is rl25/bl2 — both OUTSIDE**, and it fails at 1.0903. The *widths* are inverted between them (`geomwide` rw3/bw8 are outside the trained [5,7]/[3,5]; `geomfar` rw5/bw5 are inside), so **width is evidently not what matters and position is** — which is what `diagnostics/geometry_span.py` predicted when it found that *moving* the holes shifts the correction about as much as Re does. Geometry then behaves exactly like Re: **interpolation works, extrapolation does not.** **Inferred from n = 2. The test is a sweep whose holes sit inside the trained span in one axis and outside in the other.** |
| **The geometry channel costs nothing on the axes that already worked** | Controls, multigeom vs snap8 f13: `midscale_fixed` **0.4094 → 0.3898**, `dataset_2048` **0.7749 → 0.6814**, `remid` **0.4406**. All same or better, so adding the plane and pooling did not trade interior accuracy for geometry robustness. **But this is a TWO-VARIABLE change** — the pool adds two sweeps of data *and* `--geom-plane` — so none of the above can be attributed to the plane alone. The separating run is a pooled run **without** `GEOM_PLANE`, and it has not been done. |
| **Why, and it was predicted** | **At Re = −1 everything transfers** (medians 0.103–0.598, geometry included); **at Re ≥ 0 the geometry sweeps fail** (1.036–1.496). `diagnostics/geometry_span.py` measured this *before* the runs: moving the holes barely changes the irrotational correction (shape corr **+0.99**) because it is the box's global Poisson mode, while at Re ≥ 0 geometry moves it about as much as Re does. **And it is the SHAPE head** — the amplitude oracle barely helps or hurts (`geomfar` 1.0114 → 1.0152) while the shape oracle recovers most of the gap (→ 0.5718). |
| **The structural reason** | **The model is trained on exactly one geometry.** All 408 rows of `dataset_snap3` are `rw5_rl15_bw5_bl10`. Feeding hole widths/locations as conditioning features would therefore be a **constant column** — `rp_stats` standardises it to 0 everywhere and no gradient ever flows through it, so nothing is learned to extrapolate *from*. It is not an information problem either: ψ_sp already determines the geometry uniquely. The fix is multi-geometry **training**, not more inputs. See "What to do next". **The machinery for it landed 2026-08-11 and is unrun**: `--datasets a,b,c` pools sweeps into one training set (the geometry is in every pair key), `--geom-plane` adds the Dirichlet boundary as a spatial channel, `--geom-params` adds five box-normalised conditioning features. Both geometry flags **abort** on a single-geometry training set rather than standardising a constant column to zero — the failure this row describes is now loud. Only 4 conditions exist to pool (`snap3`/`geomfar`/`geomwide`/`vinfill2`), and using `geomfar` or `geomwide` for training spends the Level 3 test set, so new sweeps are the next step. |
| **Capacity and architecture — all closed, including reach** | Width **128**, depth **6**, padding **`zeros`**. 64 → 128 is −0.2053, CI [−0.264, −0.147], 15/15 folds — the only capacity change that ever separated. 128 → 256 is −0.0768, not separated. Depth 6 → 8 is +0.0073, not separated. Padding `zeros` → `replicate` is +0.0293, CI [−0.0169, +0.0754], 5/15 — not separated. **And the DILATION REACH test is a null too** (`14725224`, 2026-08-13): depth 8 with `1:2:4:8:16:32:64:128`, **receptive field 1025** against 257, paired **−0.0070, CI [−0.0477, +0.0337], 8/15 better** against `14722007`. That was the one architecture variant this file called genuinely untested, and it is now four nulls in a row. **The 284 px rms-radius argument does not survive it**: reach was not the limitation. |
| **Snapshots** | **Use them** — `--snapshots train`, paired −0.0681 (above). Report it as a **scheme**, not as extra data: `--snapshots train` also switches on the two convergence planes, and those planes are a *precondition*, not a bundled extra. Dropping them scores **above 7.0** on all 4 folds run (job 14653101). Caveat to quote alongside: the *damped* metric does not separate (−0.0443, CI [−0.1045, +0.0158]). |
| **Level 1 — MET, and the "upper bound" claim is now MEASURED** | The deployment model (`14725183`, `--no-val` on `snap8`) scores **0.4065** on `dataset_remid` — 8 Reynolds numbers it has never seen, interleaved at the midpoints of the trained grid, 40 pairs at 64²–1024². Against the snap8 CV plateau of **0.5530**. That confirms what this file has asserted since 2026-07-29 and never measured: leave-one-Re-out removes a Re entirely, while deployment interpolates at half the distance with both neighbours present, **so the CV plateau is an upper bound on deployed error, not an estimate of it**. It is also the only held-out number the deployment model has, by construction. |
| **Extrapolation to the Re endpoint** | **0.3878** with Re = 3.7 held out on `snap8` (`14731820`, epoch 45), against 0.4353 for the snap3-era equivalent (`14667284`). **Better than the interior plateau** — extrapolating to the endpoint is *easier* than interpolating in the interior here, which is worth stating explicitly because it inverts the usual expectation. One fold, so no error bar: say "one held-out-endpoint run scored 0.3878", not a ±. Re > 3.7 is physically unreachable (Jacobi stability limit), so holding out the endpoint is the only form Re-extrapolation can take. |
| **How many rungs — and "three is enough" is now RETRACTED** | **Eight beats three.** `snap8` against `snap3` on identical folds: paired **−0.0420, CI [−0.0816, −0.0024], 10/15 better**, damped −0.0373, CI [−0.0738, −0.0007] (`14722007` vs `14621620 + 14634553`, partitions verified 15/15). `snap3` existed because `snap8` was too expensive to finish sequentially; the 4-way parallel job finished it in 8.1 h and the fuller ladder wins. The margin is small — ~2× the σ = 0.019 paired floor, and the interval only just excludes zero — so quote the interval, not the point.

**THE FULL CURVE, all four sweeps at 15 folds on identical partitions (verified 15/15 each): 3 → 0.5928, 4 → 0.5948, 5 → 0.5839, 8 → 0.5530.** It is **not monotone and not gradual — it is flat until 8**. Neither 4 nor 5 separates from 3 (+0.0226, CI [−0.0292, +0.0744]; +0.0036, CI [−0.0725, +0.0797]), nor from each other, and both are worse than 8 by a margin that only marginally resolves (snap4 vs snap8 robust +0.0646, CI [−0.0074, +0.1366] — *not* separated, while damped +0.0618, CI [+0.0014, +0.1222] *is*, a knife-edge worth reporting as such rather than picking the metric that agrees with you). **The honest claim is "the 8-rung ladder helps and 4 or 5 rungs do not", not "more rungs help".** Three intermediate sweeps were needed to establish that the effect has a threshold rather than a slope, which is a better answer than the one the two-point comparison implied.

> **CAVEAT ADDED 2026-08-13, and it needs settling before the write-up. The 8-rung result does NOT survive being paired on the plateau.** Every paired number above is on `best_robust`, which is what `paired_cv.py` pairs. Pairing the same folds on the **plateau** instead — the number this file everywhere instructs you to quote, because the selected epoch flatters by 0.05-0.07 — gives **−0.0398, CI [−0.0959, +0.0163], 11/15 better: NOT separated.** Same sign, almost the same magnitude, but the fold-to-fold spread of the paired difference is ~40 % larger (sd 0.1013 against 0.0715), so the interval crosses zero. Measured by `scripts/plot_snapshot_ladder.py`, which reproduces the three published `best_robust` intervals exactly on the way, so this is not a disagreement about the data. **Do not cite "quote the plateau, not the selected epoch" and the −0.0420 interval in the same paragraph.** Either report the rung result as separated on the selected epoch and not on the plateau, or drop the significance claim and report the direction with 10/15 and 11/15 folds. `snapshot_ladder.csv` carries both. |
| **Noise floor** | Fold-to-fold σ ≈ 0.19–0.25, so **no unpaired difference below ~0.4 resolves.** Paired, the floor is **σ = 0.019** — GPU non-determinism, measured by re-running one configuration twice. Pair everything that shares folds. Within-fold plateau scatter is 0.013–0.019, an order of magnitude below the fold-to-fold spread, and is **not** an error bar on a configuration. |
| **Closed lines** | `--laplacian`, `--r-sp`, the ζ retarget (`--target dzeta`), `--no-params`, `--no-convergence-feature`, width 256, depth 8, **padding `replicate`**, `single_error` as a feature, box-size sweeps, `-wbbase 0`, and any sweep needing `re_in > 3.7`. Each with its measurement under "Questions that are settled". **Do not re-open.** |
| **What is still open — AT THE FREEZE, 2026-08-14** | **Nothing that blocks the write-up.** All three items this row used to list are done: 2048² landed (0.6980 / 0.7749 / 0.7532), the dilation-reach change is a measured null (−0.0070), and the multi-geometry arm ran. **The physics-loss re-test on corrected terms is the one experiment never run**, and it is deliberately after the freeze — the old rejection masked to Re = −1 while validation drew from the interior, so it could not see the effect it tested for, and the weight was ~270× too large. |
| **The direction the result now points at** | **Multi-geometry training works for a held-out geometry inside the trained hole-position span and not outside it.** The next run is a pooled arm **without** `--geom-plane`, because the arm that ran changed two variables (pooled data *and* the plane) and neither is attributable alone. It needs no new solver time. After that, a sweep placed deliberately inside the span on one axis and outside on the other, which turns the position hypothesis into a prediction that can fail. |

> ### Two dead snapshot sweeps, and the one live rule that came out of them
>
> **These are the ORIGINAL 4-rung sweeps, not the `dataset_snap4` on disk now** — see the
> correction below.
>
> The original `dataset_snap4` ran every grid at the compile-time `windowsize` of 10000 and
> reproduced the five-early-stopper defect exactly. `dataset_snap4ws` fixed that but ran the
> v1 threshold ladder and wrote 3 of 4 snapshots on 45 of 51 runs at ≥256². **Neither was
> trainable; both are superseded by `dataset_snap8`.** The full diagnosis of each is in
> `docs/HISTORY.md`, "The two dead snapshot sweeps".
>
> > **CORRECTED 2026-08-13. `dataset_snap4` was REBUILT and the sweep on disk is sound.**
> > Job `14713197` (2026-08-12, for the rung curve) ran at the grid-anchored
> > `windowsize=40000` at 1024², and its 17 SP runs there span **920 k–1 480 k iterations
> > with the 250 k–430 k early-stop band empty** — verified against
> > `dataset_snap4/dataset_index.csv` and against the job log by
> > `scripts/plot_convergence_residual.py`, which cross-checks all 34 iteration counts.
> > Job `14730726` trained on it and produced the 0.5948 plateau this file quotes in the
> > rung curve, so treating the sweep as defective would retract a result that is in use.
> > The paragraph above and the lineage-table row below described the retired sweep and
> > were not updated when it was rebuilt.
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
`∇²ĉ = −r_sp` directly reproduces the correction to **1e-4 at every grid**, in closed form
with no training — orders of magnitude better than any trained model. *(The comparison
figure this line used to quote, 0.821, was the width-64 ResNet on `spdpconv`; the current
model is at 0.5928, and the point is unchanged — a direct solve wins by orders of
magnitude **where it is available**, which is the whole caveat below.)*

### The direct method is not available at inference — so the ResNet is not redundant

The solver's fixed point is `∇²ψ = ζ`, giving
`laplacian(c) = (zet_dp − zet_sp) − r_sp` with `c ≈ 0` on the boundary. The identity holds
to 1e-5–1e-7 everywhere, and with the *full* source the solve reproduces the correction to
1e-3–1e-4. But `r_sp` is all an SP run gives you, and inverting it **alone** scores
**0.27–7.98** — mostly worse than predicting nothing, because `∇⁻²` amplifies the neglected
`ζ_dp − ζ_sp` by up to `(N/π)²`.

**The main threat to the project's premise, and it is closed**: there is no cheap direct
method the ResNet is an expensive approximation to. It also says what the network is really
doing — supplying the low-mode content `r_sp` cannot.

**Re-derive on `dataset_snap8` before quoting** — the numbers are from the retired
`dataset_snap4`: `CFD_DATASET=dataset_snap8 ../../.venv/bin/python poisson_check.py`. Full
tables, the amplification ladder and the windowsize-bug detector this doubled as are in
`docs/HISTORY.md`, "The Poisson identity at Re ≥ 0". This does **not** revive the physics
*loss* on its old terms — see "What to do next".

### The correction is a better ESTIMATE of ψ_dp but not a better SOLUTION — measured 2026-08-16

**This is the sharpest qualification the project has, and it was never checked until now.**
Every other number here measures distance to ψ_dp. This one asks whether the corrected
field satisfies the solver's own equation better than the SP field did, using the fixed
point `∇²ψ = ζ`:

```
r_sp   = ∇²ψ_sp          − ζ_sp
r_corr = ∇²(ψ_sp + ĉ)    − ζ_sp
```

`analyse_checkpoint.py --physics`, on `14722007_cv15f13` — the best fold, whose L2
improvement is **0.2707**, a 73 % reduction in error against ψ_dp:

| grid | n | `r_corr/r_sp` | floor (‖Δζ‖) | oracle ĉ = c | `r_dp/r_sp` |
|---|---|---|---|---|---|
| 64² | 17 | **1.0115** | 0.0402 | 0.0402 | 2.4e-05 |
| 128² | 17 | **1.0747** | 0.0461 | 0.0461 | 1.3e-05 |
| 256² | 17 | **1.3086** | 0.0337 | — | 6.5e-06 |
| 512² | 1 | 1.3379 | 0.0170 | — | ~0 |
| 1024² | 1 | 1.0057 | 0.0004 | — | ~0 |

**Median 1.0518 over 51 converged pairs, and worse than doing nothing on 51 of 51.** The
model cuts the distance to ψ_dp by 73 % while leaving the field *slightly further* from
solving the discrete PDE.

**Three independent checks say this is the measurement and not a bug.** The **oracle**
column feeds the true `c = ψ_dp − ψ_sp` through the identical pipeline and lands **exactly**
on the floor (0.0402 = 0.0402, 0.0461 = 0.0461), which is what `∇²c = Δζ − r_sp` requires —
an end-to-end proof of the halo, the stencil, the sign convention and the floor together.
`r_dp/r_sp` is 1e-5 to 1e-6, i.e. a genuine DP field satisfies its own discrete equation to
near machine precision, matching `zet_dump_check.py`'s 2.1e-06. And a flipped sign
convention would put `r_dp` near 2 rather than near 0.

**Read it against the floor, never against zero.** A *perfect* ψ-correction still leaves
`r_corr = ζ_dp − ζ_sp`, because the model corrects ψ and not ζ. The floor is 0.03–0.05, so
the true correction improves PDE agreement by **~22×** and the model delivers 1.05.

**The mechanism was already measured, in `diagnostics/r_sp_content.py`.** Since ‖Δζ‖ ≪ ‖r_sp‖,
the true correction's Laplacian very nearly *cancels* r_sp — and that cancellation lives at
the grid scale: r_sp has lag-1 autocorrelation **−0.96** at 1024² while `c` has **+0.9995**.
The network supplies the global mode, which is exactly what earns 0.27 in L2 and exactly
what cannot reproduce a grid-scale cancellation. `∇²` is high-pass, so the prediction's
small-scale error is amplified rather than averaged away.

**What this does and does not license saying.** It does *not* retract Level 1 — the
correction genuinely is closer to ψ_dp, on every fold, and that was the claim. It does mean
**the corrected field should not be described as "more physical", "more converged", or as a
drop-in for a DP field in a downstream solve.** The honest framing stays "cheaper and
closer", where *closer* means closer to the double-precision answer and nothing more.

Scope: one checkpoint, converged pairs only, `n = 17` per grid at 64²–256² and `n = 1` at
512²/1024². Re-run on another fold before treating the per-grid trend as established.

### Dataset lineage

**Train on `dataset_snap8`.** Everything else is either superseded or a test set. For the
multi-geometry arm, pool `dataset_snap8:dataset_geomclose:dataset_geomasym`.

| dataset | role |
|---|---|
| **`dataset_snap8`** | **THE TRAINING SET.** 102 pairs + 816 snapshot rows (8 rungs) + ζ at every Re, 5.4 GB. Beats the 3-rung `snap3` on identical folds by a paired −0.0420 on `best_robust`. Its converged SP half is bit-identical to `spdpconv` and `snap3`. |
| `dataset_snap3` | **The 3-rung predecessor**, and still the reference for every transfer number quoted before 2026-08-14. 102 pairs + 306 snapshot rows. |
| `dataset_snap4` / `dataset_snap5` | 4- and 5-rung ladders, built 2026-08-12 to fill the density curve between `snap3` and `snap8`. 510 and 612 index rows. **`snap4` is also the only sweep whose solver log survives with both precisions**, which is what `scripts/plot_convergence_residual.py` reads. |
| `dataset_geomclose` | `rw5_rl5_bw5_bl20` — both holes in the bottom-right corner, the mirror of `geomfar`. 3 rungs, 408 rows. **Training** geometry for the multi-geometry arm. |
| `dataset_geomasym` | `rw7_rl20_bw3_bl6` — wide outlet, narrow floor hole. **TRUNCATED AT Re ≤ 2.5**: Re ≥ 2.75 diverged to all-NaN on this geometry and those runs were removed from `inputs.dat` (original kept as `inputs.dat.orig`, see the sweep's `DIVERGED.txt`). 72 pairs, 288 rows. **Consequence for the multi-geometry run: above Re = 2.5 the pool has only two geometries, not three** — and Re ≥ 0 is exactly where geometry transfer failed. |
| `dataset_remid` | **The unseen-Re test set**, 2026-08-13. 8 Re interleaved at the midpoints of the trained grid (0.125, 0.625, … 3.6), baseline geometry, `NSNAP=0`, 48 pairs. Exists because the deployment model trained on every Re and had no held-out data of any kind. |
| `dataset_spdpconv` | The no-snapshot baseline every pre-2026-08-04 number is on. Still the right comparison for anything historical. |
| **`dataset_2048`** | **The 2048² test set**, 9 converged pairs, one per Re. `log2(grid) = 11`, outside the trained 5–10, so it tests the amplitude head's extrapolation. **Score it with `transfer_chunked.py`, never `analyse_checkpoint.py` directly** — 2.1 GB per activation. |
| `dataset_5e6`, `dataset_converged`, `dataset_dpconv`, `dataset_snap4ws` | Superseded or defective. `converged`'s DP never converged at ≥512²; `dpconv` carries the windowsize bug; `snap4ws` has the v1 ladder. Absolute numbers from them are void — see HISTORY. **`dataset_snap4` used to be on this list and has been removed**: the sweep of that name on disk is the 2026-08-12 rebuild (job `14713197`), which is sound — 1024² SP at 920 k–1 480 k, early-stop band empty. Corrected 2026-08-13. |
| **Test sets, never trained on** | `midscale_fixed` (unseen grids, the one that transfers), `geomfar`, `geomwide`, `mbase24_fixed` (geometry), `vinfill2` (doubled inflow). Their transfer scores are the Transfer sheet of `ml_run_log.xlsx`. |

Three of them have a repaired twin: `midscale_fixed` and `mbase24_fixed` are the originals
with early-stopped SP runs spliced out (`ONLY_RUNS` + `merge_sp_repair.py`). Prefer the
`_fixed` ones; the repair moved the score by 0.0018, so nothing hinges on it.

`dataset_spdpconv` was produced locally by `scripts/merge_sp_repair.py` from
`dataset_dpconv` + `dataset_dpconv_sp32`. **Do not rsync 641 MB** — see "Building the
dataset on ARCHER2".

### Where to look things up, instead of asking

| Artefact | What it holds |
|---|---|
| **`docs/ml_run_log.xlsx`** | Every run and every metric, **six sheets**: Runs, Per-grid, Datasets, **Transfer**, Decomposition, How to read. Regenerate with `python machine_learning/collect_runs.py` — and **pass `--csv`**, or the tracked `docs/ml_run_log.csv` silently goes stale beside a fresh workbook. The Datasets sheet is the one place recording which sweeps are quotable; the Transfer sheet is the zero-shot generalisation results. **The multi-geometry rows are mislabelled `dataset=dataset_spdpconv`** — the slurm script always passes `--dataset`, which defaults to `spdpconv`, so the pooled sweeps show up only in the `[data] pooled 3 sweep(s)` log line and not in this column. `14730758` and `14739002` trained on `snap8:geomclose:geomasym`, whatever the sheet says. |
| `docs/HISTORY.md` | The reasoning behind everything settled, superseded or retracted. Go there for *why*, not *what*. Nothing in it is current. |
| `diagnostics/paired_cv.py --baseline A --candidate B` | The paired fold-by-fold comparison and its CI. Both arguments take a **comma-separated list**, for sweeps finished across several jobs. Nothing below the ~0.4 unpaired floor resolves without this. |
| `docs/model_fixes_explained.md` | Why each change was made, with the transferable rule. §0 lists which conclusions were wrong. |
| `analyse_checkpoint.py <ckpt> --test-dataset <sweep> --plot-split test` | The field-level breakdown *on the transfer sweep* rather than a random split. |
| `machine_learning/diagnostics/README.md` | Every one-off analysis that produced a quoted number, with its dataset and whether it still stands. |
| **`scripts/plot_snapshot_ladder.py`, `plot_convergence_residual.py`, `plot_cost_model.py`** | **The three write-up figures** (2026-08-13), styled through `scripts/figstyle.py` (atlasify, badge suppressed; needs `pip install atlasify`). Each writes PDF **and** PNG to `results/figs/` plus a **sidecar CSV of the numbers plotted** — the images are gitignored, so the script and the CSV are the artefacts. The cost one **refuses a CPU-timed `cost_model.py --json`** unless `--provisional`, which stamps the figure. |
| `diagnostics/cv_readout.py --job <id>` | Full reading of a CV sweep: selected vs plateau with CIs, γ, val/train, per-grid, fold correlations. |
| `diagnostics/capacity_readout.py --job <id>` | Paired width comparison. Pairing is essential — unpaired, the noise floor hides everything. |
| `diagnostics/sweep_acceptance.py` | Whether a *solver sweep* is sound: ladder length and spacing, the windowsize band, and the converged half against a trusted sweep. Run after `dataset.py index`, before training. |
| `analyse_checkpoint.py <ckpt> --split both` | The shape-vs-amplitude oracle decomposition. This decides what to work on next; the per-epoch log cannot. |
| `analyse_checkpoint.py <ckpt> --test-dataset <sweep>` | **Zero-shot evaluation on a sweep the model never trained on. No retraining, so no GPU slot.** Writes `transfer_<sweep>.json` beside `best.pt`, which `collect_runs.py` folds into the run log. `cfd_resnet.py --test-dataset` does the same at the end of a training run, writing `test.json`. |

---

## What to do next

Ordered by what the measurements support. Anything with an expected effect under ~0.4
**cannot be resolved by running it** unless the comparison is paired.

> **State of play, 2026-08-14. THIS IS THE FREEZE. Everything queued has landed.**
>
> **All three levels are answered; two are met and the third splits.** Level 1 is met
> (plateau **0.5530** on `snap8`, 0/15 folds above 1.0, and the deployment model scores
> **0.4065** on 8 unseen Re). Level 2 is **met** — unseen grid sizes transfer at 0.4094,
> 2048² lands below 1.0 on all three checkpoints, and the Re endpoint scores 0.3878.
> Level 3 **splits**: from one training geometry nothing transfers, but with three pooled,
> `geomwide` goes 1.4795 → **0.6423** while `geomfar` goes 0.9592 → **1.0903**. n = 2.
>
> **Nothing is in flight.** The multi-geometry arm (`14730758 + 14739002`), its transfer
> scoring (`14743241`, `14743453`) and the ARCHER2 GPU cost timing all finished on
> 2026-08-14. **The three write-up figures are built** — `results/figs/snapshot_ladder`,
> `convergence_residual_1024`, `cost_model`, each with a sidecar CSV.
>
> **What the write-up should lead with**, in order of how well it is established:
> 1. **The correction works and the improvement is reliable** — 0.5530 cross-validated,
>    0 of 15 folds worse than doing nothing, 0.4065 on genuinely unseen Re.
> 2. **It is cheap** — on a GPU, inference is 0.2–0.4 % of the SP solve, so the method
>    reaches 2.71× against a 2.72× ceiling at 1024². Never without the accuracy line.
> 3. **It generalises across resolution, including outside the trained `log2(grid)` range.**
> 4. **Geometry is the open edge**, and the honest version is the split, not a verdict.
>
> **The experimental arc is closed.** Every input-side change failed (`--laplacian`,
> `--r-sp`, the ζ retarget), capacity plateaued at width 128 / depth 6, and the two
> ablations (`--no-params`, `--no-convergence-feature`) both showed the existing
> conditioning is load-bearing rather than incidental. The one thing that worked was
> changing what the network learns *from* — snapshot augmentation, −0.0681.
>
> **The padding arm finished 2026-08-07 and is the third architecture null in a row**
> (`replicate` vs `zeros`: +0.0293, CI [−0.0169, +0.0754], 5/15). With it, **there is no
> open architecture question left** — every remaining item below is a sweep, a re-test on
> corrected terms, or the write-up.
>
> **So the remaining budget is for finishing, not starting.** Take the items in order and
> stop when the freeze arrives: **arriving with several things half-run and no completed
> measurement is the failure mode**, and this project's history is largely a history of
> results that needed checking.

### Queued and ready to launch — 2026-08-11

Runs whose commands are settled and whose machinery is tested. Every one is a single
command; none needs a code change. Ordered by what each buys, not by cost.

### Status board — 2026-08-13

| Job | What | State |
|---|---|---|
| `14699919` (+`14709822`) | `--min-side 0`, item (a) | **done** — 64 gate stays; 12/15 folds, see (a) |
| `14714355 + 14720205` | `snap5` 15-fold | **done** — plateau 0.5839, separates from neither 3 nor 8 rungs |
| `14722007` | `snap8` 15-fold | **done — the current best**, plateau 0.5530 |
| `14725224` | depth 8, reach `1:2:…:128` | **done — null**, −0.0070, CI [−0.0477, +0.0337] |
| `14725183` | `--no-val` deployment model | **done**, all 5 transfer sweeps + 2048² (0.7532) |
| `14713197` / `14715413` / `14715414` | `snap4`, `geomclose`, `geomasym` sweeps | **done, indexed** — 510 / 408 / 288 rows |
| `14731766` | `dataset_remid`, the unseen-Re test set | **done** — 8 interleaved Re, 48 pairs |
| `14731820` | Re = 3.7 held out, on `snap8` | **done — robust 0.3878** (epoch 45), against the snap3-era 0.4353 |
| `14732346` | deployment model on `dataset_remid` | **done — robust 0.4065**, 40 pairs, 8 unseen Re. See "Level 1" below |
| `14730726` | `snap4` 15-fold | **done, 15/15** — plateau **0.5948 ± 0.2792**, CI [0.4402, 0.7495]. Completes the rung curve |
| `14730758` | multi-geometry, `GEOM_PLANE=1`, folds 0-11 | **STOPPED AT 12 OF 15 FOLDS** — the walltime guard worked exactly as the warning below predicted. Groups took 12741 / 12496 / 12613 s against the ~10 200 s the fourth group needed, so folds 12-14 never started |
| `14739002` | the `FOLD_START=12` resume | **done — 15/15 folds with the two jobs together.** Plateau **0.6698 ± 0.1834**, CI [0.5683, 0.7714], 0/15 folds ≥ 1.0 on the selected epoch. **Do NOT read that against snap8's 0.5530**: validation here draws from three geometries rather than one, so it is a harder question, not a worse model. The transfer numbers are the result |
| `14743241` (+`14743453`) | `tgeom` — multigeom scored on 6 sweeps + 2048² | **done** — see the two Level 3 rows above. `14743453` picked up `mbase24_fixed`, which the stored `tgeom` loop had been missing |
| `costgpu` | ARCHER2 GPU inference timing | **done 2026-08-14** — inference is 0.2-0.4 % of the SP solve, 1024² is **2.71×** against a 2.72× ceiling. Cost figure final |

> **`tgeom` names `f13`, and `f13` may never be written.** `correction_cv_exc.slurm` runs folds
> in groups of four — `[0-3] [4-7] [8-11] [12-14]` — and refuses to start a group that will not
> fit in the 12 h wall minus the 1200 s reserve. **f13 is in the last group.** The pool is
> `snap8 + geomclose + geomasym` = 1614 index rows against snap8's 918, so *estimated* by rows
> a group costs ~12 800 s against the 7 287 s measured on `14722007`, and the fourth group
> would not start — 12 folds, no f13.
>
> **The threshold is exact, and one line off the log decides it:** the fourth group starts iff
> the first `[cv] group done in Ns` is **under ~10 200 s** (4g ≤ 42000).
>
> If it truncates, two options and the second is free:
> - resume `FOLD_START=12` (~3.6 h; a queued run, not a new experiment, so it is inside the
>   freeze), or
> - **score `f0` instead** — snap3 `f0` baselines already exist for exactly this comparison,
>   `geomfar` **1.0191** and `geomwide` **1.4222**. Caveat: those are the *snap3*
>   single-geometry model while this pool trains on `snap8`, and on `geomfar` that gap is
>   1.0114 vs 0.9592 — enough to matter at the margin, so say which baseline you read it
>   against. |

**Still to queue**, in the order they buy the most:

1. **`tgeom`** — the multi-geometry model on the two held-out geometries, once `14730758`
   lands. That is the Level 3 test and the only reason the geometry sweeps exist.
   Substitute the job id and run it from `machine_learning_gpu`; `f13` for consistency
   with every other transfer number in this file:

   ```bash
   sbatch --account=e609 --partition=gpu --qos=gpu-shd --gpus=1 --time=04:00:00 --job-name=tgeom --output=/work/e609/e609/smikoyan/tgeom-%j.out --wrap="module -q load load-epcc-module epcc-setup-env; module -q load pytorch/2.9.1-gpu; export HOME=/work/e609/e609/smikoyan; export TORCH_HOME=\$HOME/.cache/torch; export MPLCONFIGDIR=\$HOME/.cache/matplotlib; cd /work/e609/e609/smikoyan/machine_learning_gpu && for s in dataset_geomfar dataset_geomwide dataset_midscale_fixed dataset_vinfill2 dataset_remid; do echo \"======== \$s\"; srun --ntasks=1 python -u analyse_checkpoint.py runs/14730758_cv15f13/best.pt --split none --test-dataset \$s --device cuda; done; echo \"======== dataset_2048 chunked\"; python -u transfer_chunked.py runs/14730758_cv15f13/best.pt --test-dataset dataset_2048 --device cuda"
   ```

   **`dataset_2048` is in the loop as of 2026-08-14, and it goes through
   `transfer_chunked.py`, not `analyse_checkpoint.py`** — one width-128 activation at
   2048² is 2.1 GB per sample (§5). `transfer_chunked` spawns plain `sys.executable`
   subprocesses (`subprocess.call(cmd, cwd=HERE)`), **not** nested `srun`, so it is called
   directly rather than under a step. Walltime is **04:00:00**, not the 01:00:00 this
   command carried before, to cover the 9 chunks. `transfer_chunked.py` is in the second
   rsync include-list; job `14730782` is the precedent that this runs on ARCHER2 GPUs.

   **Note `--qos=gpu-shd`.** `--qos=gpu` is **rejected** for account `e609` with
   `Invalid qos specification`, despite the QoS table further down this file listing it —
   see the correction on that table.

   **`geomfar` and `geomwide` are the result** — they are the two geometries the pool
   held out. Read them against **1.0114** and **1.5199** from the single-geometry snap3
   model, and **0.9592** / **1.4795** from snap8; anything at or above 1.0 means geometry
   still does not transfer. `midscale_fixed`, `vinfill2`, `remid` and `dataset_2048` are
   controls: they say whether adding the geometry channel cost anything on the axes that
   already worked. Read 2048² against **0.6980** (snap3 f13), **0.7749** (snap8 f13) and
   **0.7532** (deployment model).

   **Two caveats that decide how it can be read.** `geomasym` is truncated at Re ≤ 2.5,
   so above that the pool holds two geometries rather than three — and Re ≥ 0 is exactly
   where geometry transfer failed, so a result that improves at low Re and not at high Re
   has that explanation before it has a scientific one. And with two of the four
   conditions in training and one held-out sweep per geometry, this is a single sample:
   it says whether the direction is worth new hole sweeps, not whether Level 3 is met.
2. ~~**The GPU inference timing for the cost figure**~~ — **DONE 2026-08-14, job
   `14739588`+.** Inference is 0.2–0.4 % of the SP solve on a GPU, 1024² is **2.71×**
   against a 2.72× ceiling, and `results/figs/cost_model.{pdf,png,csv}` is the final
   figure. See "What the correction costs" above. **Two traps if it is ever re-run**, both
   hit on the day: `--qos=gpu` is rejected (use `gpu-shd`), and `cost_model.py`'s default
   checkpoint path is `machine_learning/runs/`, which is **empty on ARCHER2** because the
   first rsync excludes `runs/` — pass `--checkpoint
   /work/e609/e609/smikoyan/machine_learning_gpu/runs/<job>_cv15f13/best.pt` explicitly.
   The command that worked:

   ```bash
   sbatch --account=e609 --partition=gpu --qos=gpu-shd --gpus=1 --time=00:20:00 --job-name=costgpu --output=/work/e609/e609/smikoyan/costgpu-%j.out --wrap="module -q load load-epcc-module epcc-setup-env; module -q load pytorch/2.9.1-gpu; export HOME=/work/e609/e609/smikoyan; cd /work/e609/e609/smikoyan/machine_learning/diagnostics && srun --ntasks=1 python -u cost_model.py --dataset dataset_snap8 --checkpoint /work/e609/e609/smikoyan/machine_learning_gpu/runs/14722007_cv15f13/best.pt --improvement 0.5530 --device cuda --json /work/e609/e609/smikoyan/cost_model_gpu.json"
   ```

   `cost_model.py` is in **neither** rsync include-list, so sync it first or the job runs
   the old copy with no `--json`:

   ```bash
   cd ~/summer_internship && rsync -avz machine_learning/diagnostics/cost_model.py smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/machine_learning/diagnostics/
   ```

   ```bash
   sbatch --account=e609 --partition=gpu --qos=gpu-shd --gpus=1 --time=00:20:00 --job-name=costgpu --output=/work/e609/e609/smikoyan/costgpu-%j.out --wrap="module -q load load-epcc-module epcc-setup-env; module -q load pytorch/2.9.1-gpu; export HOME=/work/e609/e609/smikoyan; cd /work/e609/e609/smikoyan/machine_learning/diagnostics && srun --ntasks=1 python -u cost_model.py --device cuda --json /work/e609/e609/smikoyan/cost_model_gpu.json"
   ```

   Copy the JSON to `results/figs/cost_model_gpu.json`, then `python
   scripts/plot_cost_model.py` with no flags. **The solver half needs nothing** — SP/DP
   come from the sweep index and are ARCHER2 times already; only `infer` is host-dependent.
   Expect the 1024² speedup to rise well above the WSL-CPU draft's **1.95×** toward the
   2.61× ceiling, since inference is 21 % of the headroom on CPU and should be a small
   fraction of that on a GPU.
3. **The `GEOM_PARAMS=1` arm**, after the plane arm reads out. Two variables at once will
   not separate against this noise floor.
4. **Fold-level error bars on the transfer numbers** — every transfer row is one
   checkpoint, so it is a point with no spread. Scoring `f0`, `f5`, `f10` of `14722007`
   alongside `f13` turns each row into an interval for one gpu-shd slot.
5. **Five-fold CV at the current best**, item (a′) — still the only run that separates
   fold structure from configuration.
6. ~~**`snap4` and the rung curve**~~ — **done**; the curve is flat until 8 rungs, see
   "How many rungs" above. Nothing further is owed on ladder density unless someone wants
   6 or 7 to locate the threshold, which the freeze does not leave room for.

Every one should arrive in `ml_run_log.xlsx` before being quoted.

**a. `--min-side 0`** — ~~queued~~ **RUN 2026-08-11, and the answer is more specific than
"it is worse". Keep `--min-side 64` — but not because small grids poison training.**

Job **`14699919`**, 12 of 15 folds (see the warning below). Plateau **0.6471 ± 0.2542**,
95 % CI **[0.5033, 0.7909]**, 1/12 folds above 1.0; best-epoch robust 0.5776 ± 0.2018.

Paired against `14621620 + 14634553` on the 12 common folds:

| | diff | 95 % CI | folds better | verdict |
|---|---|---|---|---|
| robust | **+0.0363 ± 0.0708** | [−0.0037, +0.0764] | 3/12 | **not separated** |
| damped | **+0.0553 ± 0.0886** | [+0.0052, +0.1054] | 2/12 | candidate worse |
| robust, **shared grids only** | **+0.0029 ± 0.0834** | — | — | **nothing there** |

**Read the third row.** On 64²–1024² — every grid both sweeps carry — including the small
grids in training costs **+0.0029**, i.e. nothing measurable. The whole of the headline
penalty is the 32² row entering an equal-weight average of six grids instead of five, at
median **0.679** against 0.356–0.595 for the others. So the cost of `--min-side 0` is
**definitional, not a training effect**: it is not that 32² data harms the model, it is
that 32² is harder to correct and the metric weights it equally. That distinction matters
for the write-up, and it is the opposite of what "the small grids hurt" would imply.

The practical recommendation is unchanged — **keep `--min-side 64`**, because the headline
number should not be dragged by a grid the deployment case does not care about. But
`diagnose_residuals.py`'s cutoff is now known to be about *what the metric rewards* rather
than about learnability being destroyed below 64.

> **The arm is 12 folds, not 15, and the reason is a knob that went missing.** The chain's
> second chunk, `14709822` (folds 12–14), ran at **`min_side = 64`** — the resume dropped
> `MIN_SIDE` and it fell back to the default. Read off the checkpoints, not the banner:
> those logs predate the `min_side=` field, which is exactly why it was added. Those three
> folds are therefore a **replicate of the baseline configuration**, and score as one:
> −0.0177 ± 0.0349 against `14621620 + 14634553`, not separated — a free confirmation of
> the σ ≈ 0.019 re-run floor, and proof that they are not the ablation.
>
> To finish the arm, re-run those three at the right `MIN_SIDE`; 12–14 is a contiguous
> tail, so `FOLD_START` alone expresses it:
>
> ```bash
> cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=15,FOLD_START=12,WIDTH=128,DEPTH=6,EPOCHS=60,PADDING=zeros,SNAPSHOTS=train,MIN_SIDE=0 archer2/correction_cv_gpu.slurm
> ```
>
> **Sync `machine_learning_gpu/` first** (HANDOFF's second rsync). The deployed copy is
> pre-2026-08-11: it has no `min_side` in its banner and no `FOLD_LIST`, and
> `cv_chain.py` — which would have carried `MIN_SIDE` forward and made this impossible —
> is not there at all.

**a′. Five-fold CV at the current best** — the one run that separates *fold structure*
from *configuration*, and the reason it matters is recorded in "What the model is for":
the 5-fold number this project still quotes, **1.0324**, was measured at width 64 on
`spdpconv` with no snapshots, and §3.14 of `model_fixes_explained.md` shows the same data
and architecture giving 1.0324 or 0.7962 **depending only on the fold structure**. Nobody
has since re-measured 5-fold on the configuration that produced the 0.5928 plateau:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=5,WIDTH=128,DEPTH=6,EPOCHS=60,PADDING=zeros,SNAPSHOTS=train,MIN_SIDE=64 archer2/correction_cv_gpu.slurm
```

Five folds over 15 interior Re means **3 held out per fold**, so a fold can lose three
adjacent Re and leave a 0.5-wide hole — roughly 4× the gap leave-one-out creates and ~8×
what deployment ever faces. **It is therefore expected to be worse than 0.5928, and that
is not a regression**: it is the same model measured against a harder question. What it
buys is the size of that penalty at the current configuration, which is the direct test of
the gap hypothesis (`corr(widest gap, robust) = +0.87`) and the honest error bar for
anyone who reads a 5-fold number in the literature and wants to compare.

~5 h at the measured ~3600 s/fold, so **one 12 h slot, no chaining**. Aggregate with
`summarise_cv.py runs/<jobid>_cv5f*/best.json` and note the fold count when quoting the
spread. **Do not pair it against the 15-fold sweep** — different partitions, so
`paired_cv.py` will refuse it, correctly.

**b. `dataset_snap8` at `--snapshots train`, 15 folds** — ~~queued~~ **RUN 2026-08-12,
job `14722007`, and it is the new best.** Plateau **0.5530 ± 0.1938**, CI
[0.4457, 0.6604], 0/15 above 1.0; paired against `snap3` **−0.0420, CI [−0.0816,
−0.0024], 10/15 better**, partitions verified 15/15. See "How many rungs" in the table
above.

**All 15 folds landed in ONE job, in 8.1 h**, on the 4-way parallel
`correction_cv_exc.slurm` — `group done in 7287s (slowest fold 7286s)`, so the four GPUs
ran genuinely concurrently rather than serialising. Against ~30 h and 3 chunks
sequentially on `gpu-shd`. **The estimate this entry used to carry was wrong**: it said
~2.9 h/fold and ~44 h, from scaling a 13.6 s/epoch measurement; the measured fold is
~2 h. Scale from a measured fold time on the same dataset, not from an epoch rate on a
different one.

**c. The deployment model — `--no-val` on `snap8`, 50 epochs.** The "combination of all
folds": one model trained on 15/15 of the data rather than 14/15. ~2 h, one slot:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,NO_VAL=1,DATASET=dataset_snap8,WIDTH=128,DEPTH=6,PADDING=zeros,SNAPSHOTS=train,MIN_SIDE=64,EPOCHS=50 archer2/correction_gpu.slurm
```

`PADDING=zeros` is passed explicitly because `correction_gpu.slurm` defaults to
`replicate` while every CV sweep used `zeros`. **50 epochs, not the script's 55**: with no
validation there is no epoch selection, so the count is a commitment made in advance, and
`14722007`'s folds chose 26–60 with **median 47**. (The 55 default was calibrated on
`snap3`, whose folds chose 50–57; `snap8` has 2.25× the rows, so each epoch is 2.25× the
gradient steps and the plateau arrives sooner in epoch count.) **Its expected performance
is the snap8 plateau 0.5530, CI [0.4457, 0.6604]** — it has no number of its own, by
construction, and that figure is conservative because it trains on 15/15 of the Re rather
than 14/15.

**d and e. Two solver sweeps, `NSNAP=4` and `NSNAP=5`** — the rungs between `snap3` and
`snap8`, built exactly as `snap3` was (job 14618802: all defaults, `snapratio 1.4`). CPU,
so they do not contend with the GPU queue, and they can run at once:

```bash
cd /work/e609/e609/smikoyan && sbatch --export=ALL,OUTROOT=/work/e609/e609/smikoyan/data/datasets/dataset_snap4,NSNAP=4 scripts/submit_archer2.slurm
```

```bash
cd /work/e609/e609/smikoyan && sbatch --export=ALL,OUTROOT=/work/e609/e609/smikoyan/data/datasets/dataset_snap5,NSNAP=5 scripts/submit_archer2.slurm
```

Expect ~3.4 GB and ~3.9 GB (estimated from `snap3`'s 2.9 GB and `snap8`'s 5.4 GB, ~0.5 GB
per rung), 102 runs each, and index rows of 510 and 612. `OUTROOT` is **not** optional —
the script's default is `dataset_snap3` itself. Then verify → `dataset.py qc`/`index` →
`sweep_acceptance.py`, per "Preparing a new sweep".

**Index them on a compute node, not the login node** — `qc` parses every field file and
takes a while. One line, and `HOME` has to be redirected because `/home` is not mounted on
compute nodes and `dataset.py` reaches matplotlib through `plotter`:

```bash
sbatch --account=e609 --partition=serial --qos=serial --job-name=snap5-index --time=04:00:00 --ntasks=1 --cpus-per-task=1 --mem=16G --output=/work/e609/e609/smikoyan/snap5-index-%j.out --wrap="export HOME=/work/e609/e609/smikoyan; export MPLCONFIGDIR=\$HOME/.cache/matplotlib; cd /work/e609/e609/smikoyan && module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate && python -u scripts/dataset.py qc data/datasets/dataset_snap5/inputs.dat && python -u scripts/dataset.py index data/datasets/dataset_snap5/inputs.dat"
```

**e′. Train on `snap4` and `snap5` — the snapshot-ladder density question.** With `snap3`
(0.5928) and `snap8` queued at (b), these two make the ladder a **four-point curve at 3,
4, 5 and 8 rungs** rather than two isolated points. That is the difference between "8 was
not better than 3" and knowing *where* the return on more rungs stops:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && nohup python3 archer2/cv_chain.py --tag snap4 --max-jobs 4 --export DATASET=dataset_snap4,CV_FOLDS=15,WIDTH=128,DEPTH=6,EPOCHS=60,PADDING=zeros,SNAPSHOTS=train,MIN_SIDE=64 >/dev/null 2>&1 &
```

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && nohup python3 archer2/cv_chain.py --tag snap5 --max-jobs 4 --export DATASET=dataset_snap5,CV_FOLDS=15,WIDTH=128,DEPTH=6,EPOCHS=60,PADDING=zeros,SNAPSHOTS=train,MIN_SIDE=64 >/dev/null 2>&1 &
```

**Run them one at a time** — `MaxJobsPerUser = 1` on `gpu-shd`, so two chains would simply
queue behind each other while both watchers poll, and `MaxSubmitJobsPerUser = 2` makes the
second chain's `sbatch` fail (the watcher survives that and retries, but it is a slot the
first chain wanted).

**Cost, estimated from the measured ~3600 s/fold on `snap3`**, scaling by training rows at
`--min-side 64` (85 converged + 85 per rung): `snap4` ≈ 425 rows, **~1.25×** → ~4500 s/fold
→ ~19 h → **2 chunks**; `snap5` ≈ 510 rows, **~1.5×** → ~5400 s/fold → ~23 h → **2 chunks**.
Estimated, not measured — the header's own snap8 figure was derived a different way and
came out higher, so read the first fold's timing before trusting the chunk count.

**These ARE pairable with each other and with `snap3`/`snap8`.** All four sweeps carry the
same 17 Re, so `cv_folds_re` gives the identical partition and `paired_cv.py` will accept
them — the folds hold out the same Reynolds numbers. What changes is the training-set
size, which is precisely the variable under test:

```bash
cd ~/summer_internship/machine_learning && ../.venv/bin/python diagnostics/paired_cv.py --baseline 14621620,14634553 --candidate <snap4 job ids>
```

Quote the ladder as a curve of paired differences against `snap3`, not as four independent
plateaus — the plateaus are on different training sets and comparing them directly is the
same mistake as reading `snap3`'s 0.5928 against `spdpconv`'s 0.6240.

**f. Multi-geometry training, first pass.** The machinery landed 2026-08-11 (`--datasets`,
`--geom-plane`, `--geom-params`); this is the run that exercises it. Only **four**
conditions exist to pool — `snap3`, `geomfar`, `geomwide`, `vinfill2` — and `vinfill2`
shares `snap3`'s holes, so it varies the boundary condition, not the hole positions:

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu && sbatch --export=ALL,DATASETS=dataset_snap3:dataset_geomfar:dataset_vinfill2,GEOM_PLANE=1,CV_FOLDS=15,WIDTH=128,PADDING=zeros,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
```

`DATASETS` is **colon**-separated (`--export` splits on commas) and `geomwide` is left out
deliberately, to be scored zero-shot as the held-out geometry with
`analyse_checkpoint.py --test-dataset dataset_geomwide` against its 1.5199 baseline.
**Run the arms separately**: `GEOM_PLANE=1` and `GEOM_PARAMS=1` are two variables, and the
noise floor will not resolve them together. **This cannot support a Level 3 claim either
way** — with two of the three real geometries in training, one held-out sweep is a single
sample. It tells you whether the direction is worth new hole sweeps
(`WRBASE/WBBASE/HBASE/BBASE`), which is the actual next step.

**1. The 2048² sweep**, §5 — the last Level 2 axis and the only item that produces a new
claim. CPU, does not contend with the GPU queue, and the RECL fix it needed landed
2026-08-07 (one grid row is one record, and 2048² was the first grid to exceed the
compiler's default maximum). Check the result against `ladder_fit.py`'s predicted median
interval **[21 440, 39 947]**, not by eye.

**2. The physics loss, re-tested properly.** The earlier rejection (job 14519841) does not
hold, for two reasons: `physics_residual()` masked to Re = −1 while `pick_held_out_re()`
draws validation from the *interior*, so Re = −1 was always in training and validation
contained no irrotational pairs at all — the test could not see the effect it was testing
for. And epoch-1 `train_loss` was 270.99 for `both` against 1.985 for `mse`, so the weight
was ~270× too large. **Before re-running: remove the mask, scale `--physics-weight` to
around 1/270 of the current value and tune from the logged epoch-1 losses, and validate on
a split that contains the affected cases.**

**3. The dilation reach** — **ANSWERED 2026-08-13, job `14725224`, and it is a NULL.**
Depth 8 with `DILATIONS=1:2:4:8:16:32:64:128`, receptive field **1025** (read off the
`[config]` banner, not assumed), paired against `14722007` on identical folds:
**-0.0070, CI [-0.0477, +0.0337], 8/15 better**. Reach was not the limitation, the 284 px
rms-radius argument that motivated it does not survive its own test, and the architecture
question is closed with four nulls. **Do not re-open.** Full reasoning, the wrap bug it
rested on, and why `--dilations` is a flag rather than a wider default:
`docs/HISTORY.md`, "Completed work items - moved out of HANDOFF 2026-08-13".

### What the correction costs — the time half of the claim, MEASURED ON ARCHER2 2026-08-14

The project rests on "a cheap SP solve plus a learned correction beats an expensive DP
solve". That is a claim about **time**, and only the accuracy half had ever been measured.
`diagnostics/cost_model.py` measures the other half from the solver timings in the sweep
index (`n_ranks` is identical between precisions at every grid, so wall time is also
core-hours) and a forward pass of the real checkpoint.

**These are now single-machine numbers.** Solver times and inference both come from
ARCHER2 — `dataset_snap8`, checkpoint `14722007_cv15f13`, inference on one GPU
(`--device cuda`, job on `gpu-shd`). The mixed-machine caveat this section used to carry
is discharged.

| grid | SP | DP | inference | SP+inf | speedup |
|---|---|---|---|---|---|
| 32² | 0.62 | 0.07 | 0.002 | 0.62 | 0.11× |
| 64² | 0.74 | 0.27 | 0.002 | 0.74 | 0.36× |
| 128² | 1.38 | 1.06 | 0.003 | 1.38 | 0.77× |
| 256² | 3.42 | 5.69 | 0.012 | 3.43 | **1.66×** |
| 512² | 15.45 | 38.64 | 0.050 | 15.50 | **2.49×** |
| 1024² | 104.00 | 282.40 | 0.208 | 104.21 | **2.71×** |

> **On a GPU, inference is free, and that changes the headline.** It is **0.2–0.4 % of the
> SP solve** at every grid, so `SP + correction` is indistinguishable from `SP` and the
> method reaches essentially the whole DP/SP ceiling: **2.71× against a 2.72× ceiling at
> 1024², with inference consuming 0.1 % of the available headroom.** The CPU-era figures
> this table used to carry — 2.11× at 1024², inference eating 17 %, ~370 runs to break
> even — were an artefact of timing a dilated convolution over 1 M pixels in WSL. Break-even
> is now **303 runs** at 178 s saved per run. The crossover is unchanged at **256²**, since
> it is set by the stopping rules and not by the model.
>
> The superseded CPU table, for reference: 32² 0.02 s / 128² 0.32 / 256² 1.26 / 1024² 25.11
> inference, giving 0.10× / 0.63× / 1.22× / 2.11×.

**The method only pays above 256², and the reason is the stopping rules, not the model.**
`convmodes: point window` is index-matched to `precisions: double single`, so DP stops on
a point test at 1e-11 and SP on a windowed test at 1e-8 whose granularity **overshoots** at
small grids — 30 000 iterations against DP's 2 761 at 32². At the top end SP genuinely wins
on iterations too (1.12 M against 1.92 M at 1024²).

At 1024² the ceiling is **2.72×** with inference free, and inference eats **0.1 %** of that
headroom. Amortising ~15 GPU-h of training at 178 s saved per run is **~303 runs** to break
even. (Both figures moved on 2026-08-14 when inference was finally timed on ARCHER2 rather
than in WSL; the ceiling itself moved 2.61 → 2.72 because the table switched from `snap3` to
`snap8` solver times, which is node-to-node variation, not a real change — the solver's
timer brackets only the Jacobi loop and excludes all field IO.)

> **Related, measured 2026-08-13, and it sharpens why the SP iterations past a point are
> wasted.** At 1024² the single-precision step norm **bottoms out at 2.82e-06 after 248 000
> iterations and then RISES** — the median over 17 Re climbs to ~3e-05 by the time the window
> test fires, so roughly 80 % of an SP run is spent making the update norm worse. The
> irrotational run is the limit case: its update reaches **exactly zero** at iteration
> 1 480 000, i.e. the field has stopped changing at all in float32.
> `scripts/plot_convergence_residual.py`, from the `14713197` job log, cross-checked against
> `dataset_snap4`'s index on all 34 runs.
>
> **And a trap it exposed:** `tolerance` means two different things in the two convergence
> modes, so SP's `-tol 1e-8` is **not** a level the error reaches. In window mode it bounds
> the *change between successive window averages* — which is why the solver reports
> `rolling error average steady at -3.29e-10`, a **negative** value. Only DP's 1e-11 point
> tolerance is a level worth drawing on a plot of the residual.

> **Never quote a speedup without the accuracy line beside it.** The corrected field is
> **not** a DP field: at the plateau it retains **0.5530** of the SP error. The comparison
> is *"cheaper and closer"*, never *"the same answer, faster"*.
>
> ~~The table above mixes ARCHER2 solver times with inference timed in WSL — re-run
> `cost_model.py` on ARCHER2 before the ratio goes in the write-up.~~ **Done 2026-08-14**:
> solver times and inference are both ARCHER2 now, so the ratio is quotable. The prediction
> that the 1024² figure would move toward the ceiling held, and by more than expected —
> 2.11× → 2.71× against a 2.72× ceiling.
>
> **One caveat remains and it is not going away: this is 512 CPU ranks against one GPU.**
> The solver times are 512-rank wall times; inference is a single-device forward pass. That
> is the right comparison for "what does it cost me to get this field", but it is not
> like-for-like hardware, and the figure's caption has to say so. `results/figs/cost_model.csv`
> carries `ranks`, `infer_device` and `infer_host` per row so the reader can see it.

### After the freeze — where the Level 3 result now points

**Updated 2026-08-14, and the direction has changed.** Multi-geometry training was the
proposal below; it has now been run, and it works for one held-out geometry and not the
other. The next three things, in order of what they buy:

1. **A pooled run WITHOUT `--geom-plane`.** The multigeom arm changed two variables at
   once — three sweeps of data *and* the plane — so nothing measured is attributable to
   the plane. One run separates them, and it needs no new solver time.
2. **A geometry sweep that tests the interpolation hypothesis directly**: holes placed
   *inside* the trained `r_loc`/`b_loc` span on one axis and outside on the other. If
   position-interpolation is the mechanism, that sweep's score is predictable in advance —
   which makes it a real test rather than another data point.
3. **More geometries in the pool.** Three is what made one transfer; the span, not the
   count, is the thing to widen, and `r_loc > 20` / `b_loc < 6` is where the gap is.

The original argument, still correct as far as it goes:

**Multi-geometry training.** The shape head is what fails on unseen geometry, and the
structural reason is in the status table: the model trains on a single geometry, so no
geometry-conditioning feature can be learned from the current data — it would be a
constant column standardised to zero.

The cheapest real test needs **no new solver time**, because three distinct geometries are
already on disk: default (`rw5_rl15_bw5_bl10`), `geomfar` (`rw5_rl25_bw5_bl2`) and
`geomwide` (`rw3_rl8_bw8_bl16`). Promote two to training, hold the third out, and score
zero-shot. Two caveats to design around: two geometries is very thin to fit a dependence
from, so a null would be ambiguous; and a *scalar* geometry parameter is a poor match for
a spatial shape head — the natural encoding is a plane, e.g. the Dirichlet boundary values
painted on the domain edge, which `psi_halo` already builds for `r_sp`.

### Level 2 — extrapolation. CLOSED 2026-08-13; kept for the reasoning

> **All three axes below have been answered, so read this section for *why* the numbers
> mean what they do, not as a to-do list.** Re = 3.7 held out scored **0.3878** (item 1).
> 1000×1000 was never run and no longer needs to be, because 2048² landed (item 2's
> argument still explains why 1000² is the *safer* test). The 2048² sweep ran and scores
> **0.6980 / 0.7749 / 0.7532** across three checkpoints (item 3), against a `ladder_fit.py`
> prediction interval the sweep was checked against.

The conditioning feature is `log2(grid_nx)`, so the trained range is **5–10** (grids
32–1024). Only two of the three axes below are reachable at all: the "high physical Re at
a fine grid" corner is forbidden by the solver, since `re_in > 3.7` diverges at every scale
and therefore `eff_re ≤ 3.7/scale` is a hard constraint rather than a sweep-design choice.
**The training envelope is the reachable envelope**; the retracted recipe is in HISTORY so
it is not re-derived.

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

**Evaluating at a new resolution is no longer blocked.** `build_loader`'s `caps` dict was a
hardcoded 32–1024, so any other grid fell through to the sampler's minimum of 2 — silently,
and it had already been happening on every transfer sweep. Now keyed on
`set(dataset.grid_sizes)`.

**Scoring 2048² needs `transfer_chunked.py`, not `analyse_checkpoint.py` directly**
(2026-08-11). One width-128 activation at 2048² is 128 × 2048² × 4 B = **2.1 GB per
sample**, and the sampler's training floor of 2 doubled that for nothing on a path that
takes no gradients — enough to be OOM-killed part way through the grid, losing the pairs
already scored. Two changes: `build_loader` takes `batch_floor` (1 from
`analyse_checkpoint.py`, still 2 everywhere that trains, so no recorded result moves), and
`machine_learning/transfer_chunked.py` runs one subprocess per (grid, Re) group and merges
the per-pair rows into the usual `transfer_<sweep>.json`.

```bash
cd machine_learning && python transfer_chunked.py runs/14634553_cv15f13/best.pt --test-dataset dataset_2048
```

`dataset_2048` is 9 converged pairs, one per Re, so that is 9 chunks of one sample.
**Chunking is not an approximation** — measured in `diagnostics/chunked_equivalence.py`:
34 pairs of `geomfar` at 64²/128², robust `actual` **0.8149890618** chunked against
**0.8149890243** whole, largest per-pair relative difference 5.1e-07 (`actual`), 4.6e-05
(`true shape`). Not bit-identical, because float32 conv kernels are chosen by batch shape,
but four orders below the σ = 0.019 paired floor. Peak memory at 2048² is still unmeasured;
if a chunk dies with exit 137 the answer is swap or a compute node, not smaller chunks.
### Also owed, none of them urgent, none of them before the freeze

- ~~**An ablation with the small grids included** (`--min-side 0`)~~ — **done 2026-08-11,
  job 14699919.** Keep `--min-side 64`, but the finding is that the penalty is
  definitional (+0.0029 on shared grids; 32² enters the average at 0.679), not that the
  small grids harm training. Item (a) has the table. **12 of 15 folds** — the last three
  ran at the wrong `MIN_SIDE` and need redoing.
- **Denser Re spacing** — the gap hypothesis (`corr(widest gap, robust) = +0.87`) has made
  one correct out-of-sample prediction and this would be its next. Snapshots attacked the
  same problem (too little data) from a different direction and **worked**, so check
  whether this is still needed before spending a sweep on it.
- **Reconcile `F-SER` with `F-MPI`** — only the MPI solver has `-windowsize`, `-nsnap` and
  the RECL fix. Fine while sweeps use MPI, a trap otherwise.
- **Boundary mask** — downgraded; its premise was wrong (`check_cv_boundary.py`). If tried,
  use a few-pixel ramp, not a hard zero, and expect help only at 512²/1024².
- **A `case default` in the solver's argument parser.** Every flag in this project fails
  *silently* when misspelled or unsupported, and stale scripts have cost three GPU
  allocations whose only symptom was a missing log field. A dozen lines converts the whole
  class from silent to loud.

### The freeze — REACHED 2026-08-14

End date 28 August, minus report and presentation time. New experiments stop here. **No
job is in flight and nothing is half-run**, which was the stated failure mode to avoid.

**The checklist, as completed:**

1. **DONE.** `docs/ml_run_log.xlsx` and the tracked `docs/ml_run_log.csv` regenerated with
   `python machine_learning/collect_runs.py --csv`. **Pass `--csv`**: the default writes
   only the workbook, and the CSV is read as an independent cross-check of the per-fold
   plateau numbers, so regenerating one without the other lets the pair drift.
2. **Oracle decomposition at the final configuration** — re-read on `14722007_cv15f13`
   (snap8, width 128) rather than the width-64 numbers the Decomposition sheet carries.
   The historical trajectory of the shape:amplitude ratio is **2.4:1 at width 32 → 1.6:1
   at width 64**, so the standing "~1.5:1" was an extrapolation of a trend, not a
   measurement at the deployed width. **The multi-geometry model's decomposition on every
   transfer sweep is already recorded** under "Geometry transfer", and it says something
   the single-geometry era did not: on the axes that work (`midscale_fixed`, `remid`)
   **amplitude is now the binding head, not shape**.
3. **DONE.** Every quoted transfer number has a control on the same checkpoint —
   `midscale_fixed`, `dataset_2048` and `remid` for the multi-geometry model; the
   `spdpconv` restricted-Re control returning 0.2676 against a 0.2676 validation for the
   single-geometry one.
4. **DONE.** `origin/machine_learning` is current, including all fold metadata, both job
   logs of the multi-geometry run, the three `tgeom` logs and the figure sidecar CSVs.

**What is deliberately NOT done, and should stay that way until after the report:** the
physics-loss re-test on corrected terms, a pooled run without `--geom-plane`, and any new
solver sweep. Each is written up under "What to do next" with the command it needs.

---

## Questions that are settled — do not re-open these

- **Does the correction help?** Yes. Level 1 met, plateau **0.5928**, CI
  **[0.4585, 0.7272]**, 0 of 15 folds above 1.0 (`14621620 + 14634553`, width 128,
  `snap3`, snapshots on). Superseded predecessors, each the headline in its turn: 0.6240
  (14562431, no snapshots) and 0.8307 (14551869, width 64). **The three are on different
  training sets and are not directly comparable** — the honest statement of each gain is
  the paired comparison, −0.2053 for 64 → 128 and −0.0681 for snapshots.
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
  at every grid**, against 0.821 for the width-64 ResNet of the day (0.5928 now, and the
  gap is still orders of magnitude). Only checkable at Re = −1 until the ζ dump has a
  sweep — and the solve is **not available at inference**, which is the point that matters.
- **Does padding `replicate` beat `zeros`?** No. **+0.0293, CI [−0.0169, +0.0754], 5/15
  folds better — not separated** (`14655487 + 14663389` against `14621620 + 14634553`,
  single variable, 15/15 folds). Per-grid it is better at 64², 512² and 1024² and worse at
  128² and 256², which is what a null looks like. It would **not** have resolved unpaired:
  limit ~0.36 against ~0.17 paired. `zeros` stays, and the `border.py` artefact that
  motivated `replicate` is real but evidently not what limits the model.
- **Do the run-parameter planes earn their place?** Yes, emphatically. Removing them
  (`--no-params`, against the `--snapshots none` baseline `14567818` so it is a single
  variable) costs **+0.4767, CI [+0.3323, +0.6211], 1/15 folds better** — worse at every
  grid, and damping does not rescue it (+0.4053, 0/15). `eff_re`, `log2(grid)` and the
  irrotational flag are load-bearing.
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

## Convergence snapshots — the three rules that still bind

Full design rationale, the v1→v2 ladder rewrite and the `-snapratio` measurements moved
to `docs/HISTORY.md`, "Convergence snapshots — the design and why it is a ring buffer"
(2026-08-07). What survives as instruction:

- **Every SP snapshot targets its configuration's ONE converged DP field**, so
  `target_k = psi_dp_converged − psi_sp^(k)`. There is no error-matching between
  precisions to do, and no reason to snapshot DP at all.
- **Splits must group on `run_key`.** A run's converged row and its snapshots share it,
  and ten fields a few thousand Jacobi iterations apart are not ten independent samples.
  Splitting on Re is group-safe by construction; `check_split_grouping()` enforces it
  because a leak here inflates the score for free and nothing in the log would look wrong.
- **Validation is converged-only** (`create_cfd_dataset.apply_snapshot_policy`), so the
  reported score stays the deployment case and remains readable against
  `ml_run_log.xlsx`. If training with snapshots improves the converged-only score the
  augmentation is real; if it only improves a snapshot-inclusive score it has learned an
  easier task.

The two conditioning planes that come with `--snapshots train` are not optional — see
"Where things stand".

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
cd ~/projects/ml_in_cfd && rsync -avz --include='archer2/' --include='archer2/correction_gpu.slurm' --include='archer2/correction_cv_gpu.slurm' --include='archer2/capacity_sweep_gpu.slurm' --include='archer2/cv_chain.py' --include='cfd_resnet.py' --include='config.py' --include='create_cfd_dataset.py' --include='data.py' --include='ml_plotter.py' --include='analyse_checkpoint.py' --include='diagnose_residuals.py' --include='summarise_cv.py' --include='transfer_chunked.py' --include='collect_runs.py' --exclude='*' machine_learning/ smikoyan@login.archer2.ac.uk:/work/e609/e609/smikoyan/machine_learning_gpu/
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

### Preparing a new sweep for training or testing

`dataset_snap3` is built, indexed and accepted; the one-off walkthrough for it is in
`docs/HISTORY.md`. This is the general sequence, and **no file needs editing for any of
it** — `CFD_DATASET` and `--dataset` override `config.DEFAULT_DATASET` at every entry
point, and every diagnostic goes through `_paths.use_dataset()`.

**1. Verify the binary did what the script asked**, before indexing. The solver's parser
has no `case default`, so a stale binary accepts an unknown flag, drops it, and runs the
old behaviour silently:

```bash
cd /work/e609/e609/smikoyan && grep -E 'nsnap|snapratio|windowsize|wrbase|mbase' data/datasets/<SWEEP>/run_conditions.txt
```

Then `grep -c 'wrote N of N' <JOB>.out` should equal the run count.

**2. QC and index** (`dataset.py` pulls pandas in via `plotter`, so it needs the venv;
snapshots are indexed by default). Add `--key-v-infill` if the sweep varies the inflow
speed, or its rows key identically to a `v=1` sweep:

```bash
cd /work/e609/e609/smikoyan && module -q load pytorch/2.9.1a0 && source pyenvs/cfd-ml/bin/activate && python scripts/dataset.py qc data/datasets/<SWEEP>/inputs.dat && python scripts/dataset.py index data/datasets/<SWEEP>/inputs.dat
```

**3. Acceptance** — the check that would have caught both defects this project shipped.
Run it before anything trains or scores on the sweep. Drop `--reference` for a geometry or
box-size sweep, where the fields genuinely differ and only the structural checks apply:

```bash
cd /work/e609/e609/smikoyan/machine_learning/diagnostics && CFD_DATASET=<SWEEP> python sweep_acceptance.py --reference dataset_spdpconv --fields
```

It reads `nsnap`/`snapratio` from `run_conditions.txt` and scales its thresholds itself.
**Read its windowsize check cohort-relatively** — the early-stop band is an absolute
iteration range calibrated on 1024², so on a sweep whose finest grid is smaller it gives
false negatives. Compare each run at the finest grid against that sweep's own median:
below ~0.7× is suspect, and an early stop shows *lower* recorded error as well as fewer
iterations.

**4. Warm the cache** on the login node, or the `amp_stats` pre-pass parses raw text on a
compute node:

```bash
cd /work/e609/e609/smikoyan/machine_learning && CFD_DATASET=<SWEEP> python data.py
```

### The GPU QoS shapes how work is submitted

| QoS | MaxSubmitJobsPerUser | MaxJobsPerUser | MaxWall |
|---|---|---|---|
| ~~`gpu`~~ | ~~4~~ | ~~1~~ | ~~01:00:00~~ |
| `gpu-shd` | 2 | 1 | 12:00:00 |
| `gpu-exc` | 2 | 1 | 12:00:00 |

> **`--qos=gpu` is NOT usable on this account.** Corrected 2026-08-14: `sbatch --qos=gpu`
> fails immediately with `Invalid qos specification`. The row above was in this file and
> cost a submission. **Use `gpu-shd` for anything short and `gpu-exc` for the 4-way
> parallel CV script**, which sets its own QoS in its header. To see what is actually
> granted rather than trusting this table:
>
> ```bash
> sacctmgr -n show assoc user=smikoyan format=account%12,qos%60
> ```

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

### Symptom → cause → fix

Carried over from `docs/NEXT_STEPS_TUTORIAL.md` when that file was retired 2026-08-07.
Every row is something that actually happened.

| Symptom | Cause | Fix |
|---|---|---|
| An `--export` value is ignored, or the sweep runs one scale | `--export` is **comma-delimited**, so `SCALES=3,6,12,24` arrives as `SCALES=3` plus three stray tokens | Set list-valued variables in the submitting shell: `SCALES="3 6 12 24" sbatch --export=ALL,…`. Check the `[sweep] scales` banner |
| `make: ftn: Command not found` | The job did not inherit the login environment — usually the malformed `--export` above | The build now checks `FC` first and prints what is on `PATH`. `FC=mpif90` builds anywhere |
| `cp: … Text file busy` when two sweeps run | They shared `F-MPI/build`, so one copied onto a binary the other was executing | Fixed 2026-08-06: `BUILD_DIR=build/$SLURM_JOB_ID` per job |
| `A WRITE operation tried to write a record that was too long` | One grid row is one record, and the field file was opened without `RECL` | Fixed 2026-08-07: `recl = 32*m + 256`. Broke first at 2048² |
| Resumed job trains the wrong config | The printed resume command used to drop every knob but `FOLD_START` | Fixed; it now echoes the full set. Copy it verbatim |
| `cv_readout` shows 3 folds not 15 | Resumed folds sit under a new `SLURM_JOB_ID` | `--job 14621620,14634553` — both readers take a comma-separated list |
| A sweep's last table row is not the fold you think | `job_id` was string-sorted, so `…f10` preceded `…f8` | Fixed 2026-08-06 with a natural sort key. It had already caused a wrong sweep mean |
| `--no-params` aborts at startup | The convergence planes ride inside the params vector | Pass `CONVERGENCE=0` too — and note that makes it a two-variable change against a `--snapshots train` baseline |
| Transfer score much worse than validation on data you expect to match | The test sweep's index predates the `snap_error` column | Re-index it. Measured at 0.3783 → 0.8598 on bit-identical fields — see the box below |
| Test sweep evaluates suspiciously *well* | `_reroot` rebuilding paths under the training sweep's directory | Fixed 2026-08-04 by the scoped `data._dataset_dir`; `test_final.py` asserts it and is the canary |
| Job dies at import with a numpy ABI `ValueError` | A pandas import reached the training path | `test_final.py` reproduces it; keep `cfd_resnet.py` free of pandas/scipy |
| `[cv] 0 of N folds completed` in ~80 s | `FOLD_START` ≥ `CV_FOLDS`, so `seq` produced nothing | Job 14629554 did exactly this; check the resume index. `cv_chain.py` stops on it rather than resubmitting — a chunk that gains no fold would otherwise loop forever |
| A tool reports `None`/`nan` columns, or "sweep is complete" when it is not | Something hardcoded `cfd-cv-gpu-<job>.out`, and `correction_cv_exc.slurm` writes `cfd-cv-exc-`. Fixed in `cv_readout.py`, `paired_cv.py` and `cv_chain.py` (2026-08-12) — **check any new tool that opens a job log by name** |
| A sweep's mean moves when you re-read it, or a partial sweep scores oddly | Folds **still training** were pooled with finished ones. `best.json` is rewritten at every improvement, so a fold at epoch 16 has a complete, parseable file holding its best-so-far and is indistinguishable from a finished fold by content | **`shrink.json` is the completion marker** — written once, after the final epoch and the shrink calibration. `cv_readout.py` and `paired_cv.py` now exclude folds without it and say how many. Fixed 2026-08-13, after three folds still at epoch 16–18 were pooled with twelve finished ones and turned a difference that does not separate into one that appeared to |
| `cv_chain.py` says a fresh sweep is already complete | It counted fold directories from OTHER sweeps: `runs/*_cv15f*` carries the job id and fold index and nothing about the configuration | Fixed 2026-08-12: each fold is matched against its own job's `[cv]`/`[config]` banners, and `min_side` against its `best.json` grid keys. It now prints one `ignoring folds from N other sweep(s)` line per reason |
| `cv_chain.py` stops saying "chunk gained no folds" | The chunk it submitted produced no new `best.json` — wrong resume index, or the job died early | Read `logs/cfd-cv-gpu-<jobid>.out`. This is the guard working; do not just raise `--max-jobs` |
| Solver silently ignores a flag | The argument parser has **no `case default`** | Check `run_conditions.txt` and `strings` on the binary, never the log alone. The binary is per-job now: read `build_dir` off the `[sweep]` banner |
| `[data] --target dzeta needs a vorticity dump` | Sweep has no ζ | Use `snap3`/`snap8`; `spdpconv` has none and is the slurm default |
| WSL dies of OOM scoring `dataset_2048` | One width-128 activation at 2048² is 2.1 GB/sample, and eval batched 2 of them | Use `transfer_chunked.py` (§5). The training batch floor of 2 no longer applies to gradient-free paths |
| An analysis job's `.out` is empty for hours | Either it is still `PENDING`, or Python is block-buffering stdout to a file | `squeue -u $USER` first. If RUNNING, add `export PYTHONUNBUFFERED=1` (or `python -u`) — it only affects the *next* submission |
| `[data] --geom-params/--geom-plane on a SINGLE geometry` | Every geometry feature would be a constant column, standardised to 0 and dead | Pool sweeps with `--datasets`. This is the failure the Level 3 "structural reason" row describes, made loud |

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

1. **"Every number worth quoting" — the section right after the three-levels table.**
   Written at the freeze specifically so a report can be drafted from one place: the
   headline results, what made the model better, every measured null, the noise floors,
   both halves of the geometry story, and the solver facts. Then **"Where things stand"**
   for the narrative. Train on `dataset_snap8` with `--snapshots train`, width 128,
   depth 6, `--min-side 64`; the best fold is **f13**, `runs/14722007_cv15f13/best.pt`,
   which now carries a full set of transfer scores of its own. Levels 1 and 2 are met;
   Level 3 splits. Then the **status board**, which says what every job id was.
   **Launch from there rather than re-deriving a command**; none needs a code change.
   Item (a),
   `--min-side 0`, is the only one run so far — it lost, and the 64 gate stays.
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
9. `docs/ml_run_log.xlsx` — every run and every metric, **six sheets**. Rebuild it with
   `python machine_learning/collect_runs.py` rather than editing cells. The **Datasets**
   sheet is the one place recording which sweeps are quotable; the **Transfer** sheet is
   the zero-shot generalisation results, one row per (checkpoint, test sweep), and flags
   any score computed against an index that has since been rewritten.
10. `machine_learning/diagnostics/README.md` — every one-off analysis that produced a
    number quoted anywhere, with its dataset and whether the finding still stands. Read it
    before re-running any of them: several predate the convergence fixes and will now give
    different answers.

## Flag reference

Organised by **component**. It used to be grouped by the date each flag appeared; that
archaeology is in `docs/HISTORY.md` now, and only one consequence of it still bites:

> **A checkpoint written before a flag existed is not merely "flag off".**
> `analyse_checkpoint.py` builds `args` from `SimpleNamespace(**a)`, so a missing key
> *raises* rather than defaulting. Every flag below that changes the input stack or the
> architecture needs an `a.get(..., <default>)` fallback there, and both files must move
> together or an old checkpoint is rebuilt under the wrong architecture.

### Solver — `F-MPI` only

`F-SER` has **none** of these. Fine while sweeps use the MPI build, a trap otherwise.

| flag | default | what it does |
|---|---|---|
| `-r <Re>` | −1 | Reynolds number; −1 (or omitted) selects irrotational. **`> 3.7` diverges at every scale** |
| `-v <speed>` | 1.0 | Inflow speed. Sets the whole ψ boundary condition, so it changes the solution. Halves the stable Re when doubled: 1.85 is the ceiling at `v=2` |
| `-windowsize N` | 10000 | Window width for `-convmode window`. Must scale as N² to hold the stopping margin: 10000 at 512², 40000 at 1024², 160000 at 2048². Was a compile-time constant, which is how 100-vs-10000 drifted invisibly |
| `-nsnap N` | 0 | Keep the **last N** states on the way to convergence, as `psi_<run>_sNN.dat` / `zet_<run>_sNN.dat` plus `snapshots_<run>.txt`. `s01` oldest, `s<N>` closest to converged. Refuses to run without `-tol` |
| `-snapratio R` | 1.4 | The factor the error must **fall by** between snapshots. This, not `-nsnap`, controls where they land. Aborts if ≤ 1, which would silently never trigger |
| `-wrbase -wbbase` | 5 5 | Hole widths, base units. **< 1 aborts** — a zero-width hole is a one-cell hole at full flux, not an absent one |
| `-hbase -bbase` | 15 10 | Hole positions: right hole from the floor, bottom hole from the left wall |
| `-mbase -nbase` | 32 32 | Box size at scale 1. **Not recorded in `inputs.dat`**, so an `MBASE` sweep is not self-describing |

`-nsnap`/`-snapratio` are broadcast to every rank: `writerawfieldfiles` is collective, so
ranks disagreeing would enter the flush loop a different number of times — a hang, not a
wrong answer. The converged `zet_<run>.dat` is dumped unconditionally for rotational runs,
which is what makes `r_sp = ∇²ψ_sp − ζ_sp` formable at all 17 Re rather than only the 6
irrotational ones.

### Dataset builder — `scripts/dataset.py`

| flag | default | what it does |
|---|---|---|
| `--no-snapshots` | off | Ignore `psi_<run>_sNN.dat`. The snapshot **columns are emitted either way**, so the schema does not depend on the flag |
| `--diff-snapshots` | off | Also write a diff field per snapshot. Off because the ML path computes `dp − sp` at load time; on, it multiplies the file count by `nsnap+1` |
| `--key-v-infill` | off | Add `v_infill` to the pairing key. Needed for a sweep at a non-default inflow speed, or its rows key identically to a `v=1` sweep |
| `--precision half` | single | Pair against half instead of single; writes its own `dataset_index_half.csv` / `diffs_half/` |

**`pairs_from_index()` excludes snapshots unless asked** (`include_snapshots=True`), and
that default is load-bearing. Every consumer filters on `both_converged`, which a snapshot
row *also* satisfies — its run did converge, the field was just written on the way there.
Returning them by default would silently change the numbers in every diagnostic.

### Trainer — `machine_learning/cfd_resnet.py`

| flag | default | what it does |
|---|---|---|
| `--width` / `--depth` | 64 / 6 | **Use width 128.** 64 → 128 is −0.2053, 15/15 folds; 128 → 256 does not separate |
| `--padding-mode` | `replicate` | `zeros` reproduces runs up to 14519841, and is what the current best used |
| `--min-side` / `--max-side` | — | Grid filter. **Keep `--min-side 64`.** The `--min-side 0` arm (job 14699919, 12 folds) is +0.0363, CI [−0.0037, +0.0764] — **not separated** — and on the shared grids +0.0029, i.e. nothing. The cost is that 32² joins the equal-weight grid average at median 0.679, not that small grids harm training. See "Queued and ready to launch" (a) |
| `--cv-folds` / `--fold` | 0 / 0 | K disjoint exhaustive folds over interior Re; overrides `--held-out-re` |
| `--held-out-re-values RE …` | `None` | Validate on these exact Re. **The only way to hold out an endpoint** — the other two draw from the interior by design, so neither can measure extrapolation past the sampled range |
| `--amp-shrink` | `None` | Damping γ. `None` fits it on train after training; `1.0` disables |
| `--snapshots none\|train\|both` | `none` | Where partially converged SP fields are allowed. **`train`** augments training and validates on converged pairs only — the only setting comparable with the run log. `both` measures an easier task |
| `--no-convergence-feature` | on with `--snapshots` | Drop `log10(snap_error)` and the converged flag. **Load-bearing**: without them a snapshot and a converged field are indistinguishable inputs with targets spanning 47× |
| `--no-params` | params on | Drop the `eff_re` / `log2(grid)` / `is_irrot` conditioning planes. Measured **+0.4767, 1/15 folds** — do not use |
| `--laplacian` | off | `lap(psi_sp)` as a plane. **No effect** (+0.0125), closed |
| `--r-sp` | off | `lap(psi_sp) − zet_sp` as a plane. **A real small cost** (+0.0478), closed. Requires a ζ dump; aborts listing the Re that lack it |
| `--target c\|dzeta` | `c` | `dzeta` retargets at `ζ_dp − ζ_sp`. **Refuted** (2.716 against 0.6240), closed |
| `--dilations` | wraps `(1,2,4,8,16,32)` | Per-block dilations, one per `--depth`, colon- or comma-separated. **The default wrap is why depth 8 measured as a capacity test** — blocks 7–8 got dilations 1 and 2, RF 257 → 269. `1:2:4:8:16:32:64:128` gives **RF 1025**. Recorded in the checkpoint and rebuilt from it: dilation changes no parameter shape, so a mismatch loads silently |
| `--device cpu\|cuda` | `cpu` | *(`analyse_checkpoint.py`)* Where the forward passes run. CPU is fine to 1024²; **2048² needs `cuda`** — a 12 h serial job scored the val split and none of the nine test pairs, because a dilated convolution over 4.19 M pixels falls off the CPU's fast path |
| `--no-val` | off | **Train on every pair — the deployment model, no validation split.** There is then nothing to select an epoch on, so `--epochs` is fixed in advance and the LAST epoch is the model (written every epoch, so a killed job still leaves weights). The checkpoint carries `val: null` and `no_val: true`, and `analyse_checkpoint.py` **refuses `--split val`** on it. **Such a run has no score and cannot be given one** — quote the CV plateau. Added 2026-08-11, unrun |
| `--datasets a,b,c` | — | **Pool several sweeps into one training set.** The hole geometry lives in each pair key, so this is what puts more than one geometry in training. Each sweep is read under its own path scope; a repeated key aborts. Overrides `--dataset` for the data. Added 2026-08-11, unrun |
| `--geom-plane` | off | Hole geometry as an input **plane** — the Dirichlet ψ ring folded onto the border cells (`data.boundary_plane`), normalised to [0,1]. Aimed at the **shape** head, which the oracle blames for the geometry failure. Added 2026-08-11, unrun |
| `--geom-params` | off | Hole geometry as **five conditioning features** (`rw/rl/bw/bl` as box fractions, plus `v_infill`), appended last so existing checkpoints' indices do not move. Aimed at the amplitude head. Added 2026-08-11, unrun |
| *(both geometry flags)* | — | **Abort on a single-geometry training set**, checked again on the train split after the fold is cut. A constant column standardises to 0 everywhere and the channel is provably dead — that failure is now loud rather than silent |
| `--test-dataset NAME` | — | **Zero-shot** scoring on a sweep never trained on, keeping the training `rp_stats`/`amp_stats`. Writes `test.json`; `analyse_checkpoint.py` writes `transfer_<sweep>.json` |
| `--test-re-values / --test-scales / --test-grids` | — | Restrict the test set. Intersective, so a single (Re, grid) cell cannot be excluded |
| `--plot` / `--plot-split` | — | *(`analyse_checkpoint.py`)* Field-level breakdown for one sample. `--plot-split test` draws from the test sweep rather than a random split |

### Sweep script — `scripts/submit_archer2.slurm`

**Every** parameter is `${VAR:-default}` and overridable. Until 2026-08-06 only `OUTROOT`,
`RESUME` and `COMPILER` were; the rest were plain assignments that overwrote whatever
`--export` had set, silently.

| knob | default | what it does |
|---|---|---|
| `WRBASE WBBASE HBASE BBASE` | 5 5 15 10 | Hole geometry, passed through to the solver |
| `MBASE NBASE` | 32 32 | Box size. **`NBASE` is the decomposed axis** and drives the rank-divisibility check |
| `FC` | `ftn` | Fortran wrapper. `FC=mpif90` builds anywhere. Checked before the build, with what is on `PATH` printed |
| `BUILD_DIR` | `build/$SLURM_JOB_ID` | Per-job build output — what makes **concurrent sweeps possible**. `BUILD_DIR=build` shares one deliberately |
| `ONLY_RUNS` | *(all)* | Run only these run numbers. **What makes a repair sweep possible**: run numbers come from sweep position, so a repair must keep the full `RES`/`SCALES` and select here |
| `DRYRUN` | 0 | Print every resolved command line, build and launch nothing |
| `OUTROOT RESUME COMPILER PRECISIONS RES SCALES CONVMODES TOLS NUMITER V_INFILL NSNAP SNAPRATIO WINDOWSIZE_BASE MAX_TASKS` | see the file | All overridable |

### GPU trainer — `machine_learning/archer2/correction_cv_gpu.slurm`

`DATASET DATASETS CV_FOLDS FOLD FOLD_START FOLD_LIST WIDTH DEPTH DILATIONS EPOCHS LR LOSS
PADDING MIN_SIDE SNAPSHOTS TARGET LAPLACIAN R_SP PARAMS CONVERGENCE GEOM_PLANE
GEOM_PARAMS`, plus `HELD_RE` and `NO_VAL` on `correction_gpu.slurm` and `PARALLEL` and
`LAUNCHER` on `correction_cv_exc.slurm`.

**`archer2/correction_cv_exc.slurm` runs FOUR FOLDS AT A TIME** on an exclusive GPU node,
one per GPU, 8 cores each. Same trainer, same knobs, same artefacts — `cv_chain.py` drives
it with `--slurm-script archer2/correction_cv_exc.slurm` and folds from either script are
interchangeable. **Measured 2026-08-12 on `14722007`: 15 folds in 8.1 h**, `group done in
7287s (slowest fold 7286s)`, against ~30 h and 3 chunks sequentially. Per fold-hour the
cost is identical to `gpu-shd` — an exclusive node is 4× the charge for 4× the work — so
the choice is wall-clock, not budget. Each fold writes its own `train.log` and the script
replays them **in fold order** at group end, because `collect_runs.py` attributes epochs
to folds by splitting on the `[cv] fold N/M` marks and interleaved output would
mis-attribute every parsed metric.

**`FOLD_LIST` is colon-separated and overrides `FOLD_START`.** `FOLD_START` can only
express a contiguous tail, which is the shape walltime truncation leaves. A fold that
`FAILED` leaves a *hole* — fold 3 lost, 4–14 fine — and `FOLD_START=3` would retrain
eleven folds to recover one. `FOLD_LIST=3` runs exactly that fold. Colons rather than
commas or spaces because of the `--export` trap two paragraphs down.

**`PARAMS` and `CONVERGENCE` are not independent.** The convergence planes ride inside the
params vector, so `cfd_resnet.py` aborts on `--no-params` without
`--no-convergence-feature`; the script refuses the combination up front. `PARAMS=0`
therefore implies a **two-variable** change against a `--snapshots train` baseline — test
no-params against `14567818` (`--snapshots none`) if you want one variable.

**The resume line echoes the full knob set.** It used to print `FOLD_START` alone, so a
resumed job silently reverted to `dataset_spdpconv`, `WIDTH=64`, `DEPTH=6`,
`SNAPSHOTS=none` — `--export=ALL` propagates the *submitting* shell, and a fresh login
shell has none of these.

**Or let `archer2/cv_chain.py` resubmit for you** — a login-node watcher that polls
`squeue`, reads the finished job's log, and submits the next chunk with the same knobs
until every fold has a `best.json`. It does **not** reuse the log's resume line: that line
dropped every knob but `FOLD_START` on `14621620`, and even the fixed version omits
`MIN_SIDE` (see `14655487`). The watcher issues the `sbatch` itself, so it owns the
configuration and uses the log only for which folds landed. See `archer2/README.md` §8.

> **`--export` is itself comma-delimited. Never put a comma in a value.**
> `--export=ALL,SCALES=3,6,12,24` arrives as `ALL` / `SCALES=3` / `6` / `12` / `24`. Set
> list-valued variables in the submitting shell and let `ALL` carry them:
> `SCALES="3 6 12 24" sbatch --export=ALL,OUTROOT=… …`. This cost a job on 2026-08-06: the
> malformed list broke environment inheritance badly enough that `ftn` left `PATH`, and it
> surfaced as `make: ftn: Command not found` against a Makefile line number.

### One open decision, not a flag

> **A pre-existing bug, NOT fixed.** Importing `poisson_check` executes its module body,
> including `_paths.use_dataset(...)`, which **overrides the dataset the importing script
> just chose**. `dp_quality.py` sets `dataset_converged` and then loses it three lines
> later. So `dp_quality.py`, `poisson_why.py` and `verify_fix.py` have been running against
> whatever `poisson_check`'s default was, not the sweep `diagnostics/README.md` records for
> them. The fix is to move each script's `use_dataset` call below the import, or give
> `poisson_check` a `__main__` guard — left alone because it changes which sweep three
> published-number diagnostics read. **Decide before the write-up.**

`config.DEFAULT_DATASET` is what a bare `python data.py`, a diagnostic or a notebook reads
when `CFD_DATASET` is unset. **Pin `CFD_DATASET` when reproducing an older number.**
