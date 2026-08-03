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
plateau (job 14551869), and 0.6240 plateau once width went to 128 (job 14562431).** Note
the conservatism argument still applies on top — the quoted interval is for holding out a
Re entirely, while deployment interpolates at half that distance, so **0.62 is an upper
bound** on the error a deployed model would make.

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

## Where things stand — 2026-08-02

**Train on `dataset_spdpconv`. Use width 128. Level 1 is met, at 0.62. Adding physics as
an input plane is a closed line — both attempts failed.**

| | |
|---|---|
| **Dataset** | `dataset_spdpconv` for anything comparable to past runs. **`dataset_snap8` is built, indexed and checked** — same 102 pairs plus **816 snapshot rows** (102 × 8, every run its full ladder) and ζ at every Re. Its converged SP half is *bit-identical* to `dataset_spdpconv`, so it is a superset rather than a different sweep. **Extracted and re-verified on Machine A 2026-08-01**; `sweep_acceptance.py --reference dataset_spdpconv --fields` passes every check. `dataset_snap4ws` (v1 ladder, 363 rows) and `dataset_snap4` (windowsize bug) are both superseded. **`dataset_snap3` was built on ARCHER2 2026-08-03** — same 102 pairs, **3 rungs instead of 8**, so ~306 snapshot rows and ~480 ζ fields. It exists to answer one question the `snap8` run could not: **do snapshots help at all?** See "Do snapshots help" below. |
| **Level 1** | **MET.** Leave-one-Re-out at width 128 (job 14562431): plateau **0.6240**, 95 % CI **[0.504, 0.744]**, and **0 of 15 folds above 1.0** — every Reynolds number improves. The width-64 run (14551869) gave 0.8307 and is superseded. |
| **Capacity** | Width **128**. 64 → 128 is −0.2053, CI [−0.264, −0.147], 15/15 folds. 128 → 256 is −0.0768, CI [−0.197, +0.043], **not separated** — the ladder ends at 128. |
| **Physics as an input** | **Closed, both ways.** `--laplacian` +0.0125, CI [−0.004, +0.030], not separated. `--r-sp` — the *true* residual at every Re — **+0.0478, CI [+0.0166, +0.0791], 2/15 folds better**, i.e. a real small *cost* (job 14597201, 2026-08-02). The reason is spectral and is measured: r_sp has lag-1 autocorrelation **−0.96** at 1024² against **+0.9995** for the correction, so it lives at the grid scale while the target is the global mode. **It points at §2b**, which does the inversion exactly rather than implicitly. |
| **Noise floor** | Fold-to-fold σ ≈ 0.19–0.25, so **no unpaired difference below ~0.4 is resolvable.** Paired, the floor is **σ = 0.019** — measured directly by re-running one configuration twice (14567818 vs 14562431), so it is GPU non-determinism alone. Pair everything that shares folds. |
| **Solver** | `-nsnap`, `-snapratio` and the ζ dump are in `F-MPI`, tested, and `dataset_snap8` is a clean sweep with all three. |
| **Sweep script** | `scripts/submit_archer2.slurm` is now set to **`NSNAP=3`**, output root **`dataset_snap3`** (2026-08-03) — four SP fields per configuration, three snapshots plus the converged one. `SNAPRATIO` stays 1.4; re-measured at three rungs, and the retained ladder still spans 47× → 1.35× the converged correction, so this is a coarser sampling of the same interval and not a shorter one (`diagnostics/README.md`, "Three rungs keep the span"). **The sweep ran on ARCHER2 2026-08-03 and `dataset_snap3` exists**; index and acceptance are the next step, and the commands are under "Preparing `dataset_snap3`". |
| **Branch** | **`machine_learning` carries everything** through the r_sp work — the ζ/snapshot arc was merged into it 2026-08-02 and the `zeta_field` / `r_sp_input` branch is retired. **`dzeta_input`, branched from it 2026-08-03, is the working branch for the ζ-retarget** (§2b) and carries the `NSNAP=3` change above. **As of 2026-08-03 it carries §2b steps 0–3 complete and untrained** — the go/no-go diagnostic, the torch DST solve, the ζ plumbing, and the retarget itself. `main` is the fallback. Note the remote may still lag: `origin/machine_learning` was 22 commits behind at the time of the merge. |
| **§2b** | **Steps 0–3 are done and tested; step 4 (the training run) has not started.** `--target dzeta` runs end to end locally. `--target c` was verified **bit-identical** to the pre-retarget commit, so nothing existing moved. |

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
| `docs/HISTORY.md` | The reasoning behind everything settled, superseded or retracted. Go there for *why*, not *what*. Nothing in it is current. |
| `docs/model_fixes_explained.md` | Why each change was made, with the transferable rule. §0 lists which conclusions were wrong. |
| `docs/ml_run_log.xlsx` | Every run, every metric, five sheets. Regenerate with `python machine_learning/collect_runs.py`. |
| `machine_learning/diagnostics/README.md` | Every one-off analysis that produced a quoted number, with its dataset and whether it still stands. |
| `diagnostics/cv_readout.py --job <id>` | Full reading of a CV sweep: selected vs plateau with CIs, γ, val/train, per-grid, fold correlations. |
| `diagnostics/capacity_readout.py --job <id>` | Paired width comparison. Pairing is essential — unpaired, the noise floor hides everything. |
| `diagnostics/sweep_acceptance.py` | Whether a *solver sweep* is sound: ladder length and spacing, the windowsize band, and the converged half against a trusted sweep. Run after `dataset.py index`, before training. |
| `analyse_checkpoint.py <ckpt> --split both` | The shape-vs-amplitude oracle decomposition. This decides what to work on next; the per-epoch log cannot. |

---

## What to do next

Ordered by what the measurements support. Anything with an expected effect under ~0.4
**cannot be resolved by running it** unless the comparison is paired.

> **SUPERSEDED 2026-08-03 — §2b steps 0–3 are complete.** The text below is kept because
> the reasoning still holds; only the status is stale. What actually happened: step 0 ran
> and **split** (`diagnostics/dzet_content.py` — the locality premise failed, the ceiling
> and conditioning carried it; see "Step 0 came back split"), steps 1–3 are committed and
> tested, and step 4 is the only piece left. **11 days to the 14 August freeze.** Two
> things now compete for the GPU: step 4, and the `dataset_snap3` run that decides whether
> snapshots help at all. The snapshot question is the cheaper and more load-bearing of the
> two — see "Do snapshots help".

## Do snapshots help — the question `dataset_snap3` exists to answer

**Job 14610381 (`dataset_snap8`, `--snapshots train`, width 128, 15 folds) finished 2 of
15 folds. Both beat the baseline, and that is all that can be said.**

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

**That is what `dataset_snap3` is for.** Three rungs instead of eight is ~44 % of the
training volume (at `--min-side 64`: 85 converged + 255 snapshot rows = 340, against 765),
which should bring 15 folds inside two 12 h submissions rather than four. The point is not
a better score — it is **all 15 folds of a paired comparison**, which is the only thing
that can turn −0.14 on two folds into a result. If snapshots do help, the `snap8` ladder
can be revisited afterwards with a known-good answer to build on.

> **The comparison must be paired against a no-snapshot run on the same folds.**
> 14567818 is the natural baseline: same width, same 15 folds, `--snapshots none`. Do not
> compare a `snap3` run against the 0.6240 plateau directly — different training-set size.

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

### 4. Once the snapshot data is trained on — three experiments on `dataset_snap8`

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
- **Snapshot augmentation.** `--snapshots train`, which validates on converged pairs only.
  Compare paired against the same folds unaugmented; it has to beat them on the
  *unaugmented* test set to count.
- **The physics loss, re-tested properly.** The earlier rejection (job 14519841) does not
  hold, for two reasons: `physics_residual()` masked to Re = −1 while `pick_held_out_re()`
  draws validation from the *interior*, so Re = −1 was always in training and validation
  contained no irrotational pairs at all — the test could not see the effect it was
  testing for. And epoch-1 `train_loss` was 270.99 for `both` against 1.985 for `mse`, so
  the weight was ~270× too large. **Before re-running: remove the mask, scale
  `--physics-weight` to around 1/270 of the current value and tune from the logged epoch-1
  losses, and validate on a split that contains the affected cases.**

### 5. Level 2 — extrapolation, in this order

1. **Re = 3.7 held out** — ready now, no new data:
   `sbatch --export=ALL,HELD_RE=3.7,WIDTH=128 archer2/correction_gpu.slurm`. Caveat: 5
   validation samples, one per grid. A smoke test, not a measurement. `HELD_RE=-1` is more
   interesting — a different flow regime rather than a larger Reynolds number.
2. **1000×1000 before 2048²**, counter-intuitively. 1000 is not a multiple of the 32 base
   so it needs `-mbase/-nbase`, but scale 31.25 puts `log2_scale` at 4.97, **inside** the
   trained range of 0–5. **2048² is scale 64 → `log2_scale` = 6, outside it**, so the
   amplitude head would extrapolate on a conditioning feature it has never seen while the
   true amplitude grows ~4× per doubling. The network is fully convolutional with
   normalised coordinate planes, so the *shape* head transfers by construction — the risk
   is entirely in the amplitude head.
3. **2048² sweep.** The N²·ε ladder is fitted and justifies the extrapolation: exponent
   **2.058**, 95 % CI **[1.922, 2.193]**, R² 0.916 on 85 pairs, N² inside the interval
   (`diagnostics/ladder_fit.py`). It predicts a 2048² median of **29 265 eps**, and the
   median should land in **[21 440, 39 947]** — check the sweep against *that*, not the much
   wider single-run interval. Needs `NUMITER=2e7` (8e6 is *below* the projected DP
   requirement of up to 1.29e7 — hitting the cap reproduces the exact bug that produced
   `dataset_converged`), `-windowsize 160000` (the stopping margin scales as N²),
   `MAX_TASKS=1024`, and 8–9 Re rather than 17 since it is a held-out test set. ~7 h at 8
   nodes.

**Before evaluating at any new resolution:** `build_loader`'s `caps` dict in
`cfd_resnet.py` lists 32–1024 only and falls back to `min(...)` = 2. Add an entry and check
peak memory — forward-only under `no_grad` should be cheap, but it has never been run.

### 6. Level 3 — transfer

Same method and architecture, retrained, on a different geometry. The solver already takes
`-wrbase -wbbase -hbase -bbase`, so moving or removing a hole needs no code change — only a
sweep and time to train. **Start only if the snapshot sweep lands by mid-August.** If the
correction turns out to be a Poisson solve, transfer is explained trivially and Level 3
stops being an interesting ML result; the time is better spent on the write-up.

### Also owed, none of them urgent

- **Padding, `replicate` vs `zeros`** — the cleanest single-variable test available, ~2 h.
  Run it paired or it cannot resolve.
- **Denser Re spacing** — the gap hypothesis (`corr(widest gap, robust) = +0.87`) has made
  one correct out-of-sample prediction and this is its next. Note the snapshot dump attacks
  the same problem (too little data) from a different direction and comes free with the
  sweep above, so do that first and see whether this is still needed.
- **`DEPTH=8` with padding fixed** — owed since 14523085 moved two variables at once, but
  the measured depth effect was 0.019, far inside the noise floor, so it **cannot** resolve
  by running it. Listed only so it stops being re-proposed.
- **An ablation with the small grids included** (`--min-side 0`), to quantify the noise
  floor for the write-up. A genuine finding, not just a bug fix.
- **Reconcile `F-SER` with `F-MPI`** — only the MPI solver has `-windowsize` and `-nsnap`.
  Fine while sweeps use MPI, a trap otherwise.
- **Boundary mask** — downgraded; its premise was wrong (`check_cv_boundary.py`). If tried,
  use a few-pixel ramp, not a hard zero, and expect help only at 512²/1024².

### The freeze

End date 28 August, minus report and presentation time. **Freeze new experiments around
14 August.** After that: regenerate `docs/ml_run_log.xlsx`, re-read the decompositions at
the final configuration, and write up. A result landing the week before the deadline cannot
be checked properly, and this project's history is largely a history of results that needed
checking.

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

### Submitting the `--r-sp` CV run

The full sequence, 2026-08-01. **Run the rsyncs yourself** — ARCHER2 needs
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
| immediately | `strings F-MPI/build/cfd_single.exe \| grep -c 'keeping the last'` | **1**. And `grep -c 'thresholds from'` → **0** |
| once at `nrun=103` | `grep -m2 'SNAPSHOTS:' <JOB>.out` | `keeping the last 3, one per fall of 1.4x` |
| at the end | `grep -c 'wrote 3 of 3' <JOB>.out` | 102 |
| after | `dataset.py qc <OUTROOT>/inputs.dat` | 0 problems, and no short-ladder note |
| after indexing | `CFD_DATASET=<sweep> python diagnostics/sweep_acceptance.py --reference dataset_spdpconv --fields` | 0 failed. This is the one that would have caught both defects the project shipped; run it before anything trains on the sweep |

**Test for the absence of the old string as well as the presence of the new one.** A
partial sync can leave both, and only the pair of checks catches that. The build happens
inside the job from the synced source, so `strings` on the executable is what will actually
run — not what you hope was copied.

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
   width 128, Level 1 is met at plateau 0.6240. Then **"What to do next"** — the ordered
   queue, with the commands.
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
  geometry change. A hole of **width 0 is legitimate** — that is what "remove a hole" means —
  so the guard is on a token being *absent*, never on a value being zero.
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
