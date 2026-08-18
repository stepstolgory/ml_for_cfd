# Diagnostics

Every one-off analysis that produced a number quoted anywhere in this project — in
`docs/HANDOFF.md`, in the `archer2/*.slurm` headers, in `docs/model_fixes_explained.md`,
or in a commit message. They lived in a scratch directory until 2026-07-29, which meant
the claims were in the repo but the evidence was not.

They are kept because this project has repeatedly been bitten by recorded values not
matching produced values. A finding you cannot re-derive is a finding you cannot check.

## Read this before re-running anything

Several were written against a dataset that has since been replaced, and **re-running
them now will give different numbers than the ones they originally produced**. That is
not a bug in the script; it is the point of the data fixes. The "dataset" column below
says which sweep each result came from.

| Sweep | Status |
|---|---|
| `dataset_5e6` | superseded |
| `dataset_converged` | DP reference never converged at ≥512²; absolute numbers not quotable |
| `dataset_dpconv` | DP fixed; SP still stopping early at 1024² |
| `dataset_spdpconv` | current, both bugs fixed |

Run them with the project venv, from this directory:

```
cd machine_learning/diagnostics
../../.venv/bin/python poisson_check.py
```

Each script defaults to the sweep it was **originally** run on, so a bare run reproduces
the number in the table below. To re-derive it on a newer sweep, set `CFD_DATASET`:

```
CFD_DATASET=dataset_spdpconv ../../.venv/bin/python poisson_check.py
```

Paths come from `_paths.py`, which derives them from its own location. Until 2026-07-29
they were hardcoded to `/home/smikoyan/summer_internship/...`, so every script here ran
on exactly one of the two machines — which defeats the point of the directory. If you add
a script, `import _paths` and use `_paths.use_dataset("...")` rather than an absolute path.

## What each one measured

| Script | Dataset | What it found | Still stands? |
|---|---|---|---|
| `dp_quality.py` | converged → **spdpconv** | The DP reference is not converged: at 1024² it sits **3.70×** further from truth than the SP→DP gap it defines. This is the finding that invalidated `dataset_converged`. **Re-run on `spdpconv` 2026-07-29: ratio 5.8e-05**, a 64 000× improvement, and `‖ψ_sp − ψ_true‖ = 198.35` against `‖c‖ = 198.34` — the target is now the whole SP error. | Yes, both readings |
| `verify_fix.py` | dpconv | Confirmed the DP repair (point mode, 1e-11) landed | Finding yes, **script not re-runnable** — its two solver outputs were left in `/tmp` and are gone. `dp_quality.py` measures the same ratio on the finished dataset |
| `bimodal_cause.py` | converged | The amplitude "bimodality" was an artefact of where DP stopped: corr **−0.84** with DP iteration count against **−0.12** with SP. Killed the case for a separate amplitude model. | Yes |
| `amp_bound.py` | converged → **spdpconv** | Oracle bound with perfect shape and amplitude from grid size alone: **2.208**, later **0.642** after the fix | Yes — re-run on `spdpconv` 2026-07-29 and **0.642 reproduced**. Per-grid σ 0.240/0.285/0.298/0.255/0.262, all inside the log₁₀(2) budget. Note 256² is the worst grid (oracle 0.932, widest σ), which is the same anomaly the checkpoint decomposition keeps finding |
| `single_error_check.py` | converged | `single_error` / `single_iters` as input features: R² **+0.073**, collapsing to **+0.001** once the stopping bug was fixed. The signal was the bug. | Yes — feature idea is settled, do not revisit |
| `poisson_check.py` | converged → **spdpconv**, and any sweep with a ζ dump | `∇²c = (ζ_dp − ζ_sp) − r_sp`: exact (0.0000) at 32²/64², 0.0003 at 128², degrading to **3.70** at 1024² | **W2.2 DONE 2026-07-29.** The degradation was entirely the broken reference: on `spdpconv` the explicit solve scores **1e-4 at every grid**, against 0.821 for the trained ResNet. Retracts the "explicit Poisson solve is not viable" verdict. **Extended 2026-07-30 to Re ≥ 0** now the solver dumps ζ, and **the answer is a negative**: the identity holds everywhere (`ident` 1e-5 to 1e-7) and the *full* solve is exact (1e-3 to 1e-4), but inverting `r_sp` **alone** — all that is computable at inference — scores **0.27–7.98**, mostly worse than predicting nothing, with `corr` sometimes negative. Cause: `∇⁻²` amplifies the neglected `ζ_dp − ζ_sp` by up to `(N/π)²`, so 0.1–10 % in norm becomes 30–2250× after inversion. **So the four-orders-of-magnitude claim is irrotational-only**, and the ResNet is not redundant. Motivates the `dzet`-target reformulation (HANDOFF §2b). `POISSON_ALL_RE=0` restores the irrotational-only run and reproduces the original numbers. Skips rotational pairs with a message when the sweep has no ζ, rather than substituting zeros — a zero ζ on a rotational run is a different equation, not an approximation. **Also an independent detector for the windowsize bug**: at 1024² the five early stoppers are the only rows with `dzet/r_sp` ≈ 1–2 against 0.001–0.013, 5 for 5 with no false positives |
| `poisson_why.py` | converged → **spdpconv** | Why that relation degrades with grid size | The premise is void on `spdpconv` — it no longer degrades. Still useful for its low-pass table: at 1024² keeping **2 %** of the modes still scores 0.0012, so the source is not noise-limited |
| `border.py` | converged | Boundary artefact: prediction error carries steps at **1, 8, 16, 32, 64 px** from the edge, **4.5×** the median gradient, absent from the target — one per dilated layer. Motivated `padding_mode=replicate`. | Yes |
| `blocking.py` | converged | Block artefacts measured directly via mean \|first difference\|. Replaced an earlier wrong claim based on `high_freq_fraction`, which measures energy above half-Nyquist while the blocks sit at k≈0.03. | Yes — and note the retraction |
| `check_cv_boundary.py` | spdpconv | (a) the 5 CV folds and their held-out Re; (b) **the correction does NOT vanish on the boundary** — 7–9% of interior magnitude at 64², falling to 0.04% at 1024². Disproved a claim in the plan that `c = 0` on `∂Ω` exactly. | Yes — and it downgraded the W2.1 boundary mask from "free constraint" to "worth testing" |
| `snap_target_check.py` | a matched SP/DP pair with `-nsnap` | **Answers "how do snapshots pair with a target": they all pair with the one converged DP field**, `target_k = psi_dp − psi_sp^(k)`. Then measures whether that is the *same* problem, via the term balance in `lap(c) = (zet_dp − zet_sp) − r_sp`. At 32²/Re=2 the converged pair has `‖Δzet‖/‖r_sp‖ = 0.18` (residual-dominated, so `c ≈ ∇⁻²(−r_sp)`) while the snapshots sit at **0.4–2.6**, where the two terms are comparable. Also finds the SP field's *closest* approach to DP happens before it converges. **Took hardcoded scratch paths until 2026-07-30 and could not be re-run at all**; now takes `--sp-dir/--sp-run/--dp-dir/--dp-run`. n = 1 run — re-run across grids and Re before leaning on it | Yes, but see the correction under `nsnap_choice.sh` |
| `nsnap_choice.sh` | fresh 32² Re=2 runs it makes itself | **The evidence behind `NSNAP` and `SNAPRATIO` in `scripts/submit_archer2.slurm` — and this script's own conclusion has been overturned once, which is why it is kept re-runnable.** Under the v1 fixed ladder it swept `-nsnap` 4/9/16 and found **0 of 4, 1 of 9, 1 of 15** snapshots within 3× the converged term balance: raising the *count* barely helped, because the last rung sat at fraction N/(N+1) of the way to `tol` and the ladder's bottom was in error territory that window-mode SP never reaches. The solver now keeps the last `-nsnap` crossings of a geometric `-snapratio` in a ring buffer, so **the count no longer controls placement — the ratio does**, and the script sweeps that instead: **4 of 8 at ratio 1.2, 2 of 8 at 1.4, 1 of 8 at 2.0, 0 of 8 at 3.0**, retaining spans of 0.60 / 1.09 / 2.16 / 3.36 decades. 1.4 is the default because the worst run traverses only 1.54 decades, so guaranteeing 8 needs ratio ≤ 1.56, while tighter than ~1.3 makes the retained snapshots near-duplicates of the converged pair. n = 1. **Re-run 2026-08-03 at `NSNAP=3`** for the sweep script's move to three rungs — see the section below | Yes |
| `zet_dump_check.py` | any solver output | Verifies the 2026-07-30 solver change. **Settles the sign convention: `lap(psi) = +zet`**, so the PDE residual is `r_sp = lap(psi_sp) − zet_sp` (the wrong sign scores exactly 2.0, so the discrimination is unambiguous). At 32²/Re=2 the fixed-point residual is 2.1e-06 relative — small but nonzero, which is the quantity the correction is a Poisson solve of. Confirms `zet` is populated (not all zeros) and that the snapshots span **six orders of magnitude** of `rms r_sp`, 3.3e-01 down to 4.8e-07. Run it against any `-nsnap` output: `--dir <outdir> --nrun <n>` | Yes — run it after any solver change touching the dump |
| `sweep_acceptance.py` | **snap8**, any sweep | The acceptance checks `docs/HANDOFF.md` describes in prose, as a script: ladder length, monotonicity, spacing against `-snapratio`, span retained, the windowsize early-stop band at the finest grid, and — with `--reference` — the converged SP metadata and fields against a sweep already trusted. Would have caught both defects this project shipped (`dataset_snap4`'s five early stoppers, `dataset_snap4ws`'s 45 short ladders). **On `dataset_snap8` (job 14578373): all checks pass.** 102 runs × 8 of 8 snapshots, 714 gaps with min ratio 1.400 and median 1.401, span 10.6× against a 1.4⁷ = 10.5× floor, 1024² SP at 920k–1480k with the early-stop band empty, and the converged SP metadata **identical to `dataset_spdpconv` on all 102 runs** with the 1024² fields **bit-identical** (relative ‖d‖ = 0.00e+00, 17/17). Also surfaces the `snap_error` ordering caveat below | Yes |
| `ladder_fit.py` | spdpconv | Fits the N²·ε law properly rather than asserting it from six numbers. **Exponent 2.058, 95 % CI [1.922, 2.193]**, R² 0.916 on 85 pairs (0.994 on the 5 per-grid medians), grids ≥ 64. **N² is inside the interval**, so imposing it on the amplitude head and extrapolating past the trained range are both justified. Per-grid deviations from the fit are ≤ 0.065 dex. Predicts a 2048² median of **29 265 eps**, and the median should land in **[21 440, 39 947]** — check the sweep against *that*, not the much wider single-run interval. Writes `results/figs/ladder_fit.png` (gitignored; re-run to regenerate) | Yes — this is the gate on the 2048² sweep |

| `cv_readout.py` | any CV sweep | The full reading of a sweep: per-fold table, selected-epoch vs plateau with CIs, γ, val/train, per-grid, fold correlations. **Quote the plateau, not the selected epoch** — `best.pt` is chosen on validation and reported on the same split, worth −0.069 (depth 6) to −0.083 (depth 8) on average. Takes a **comma-separated job list**, since a 15-fold sweep does not fit a 12 h wall and its folds land under two `SLURM_JOB_ID`s. **Added 2026-08-06:** the pooled plateau statistic over all folds × plateau epochs, with the variance split printed alongside — on the depth-8 sweep **99.7 %** of the pooled sum of squares is between-fold, so dropping that term leaves 0.019, which is epoch-to-epoch wobble and not an error bar on a configuration. It names the fold as the unit of replication and shows both standard errors, because counting the 150 epochs as independent shrinks the interval by √10 and manufactures significance. **The measurement that fell out of it:** within-fold plateau scatter pooled across 15 folds is **0.0191** (depth 8) and **0.0132** (depth 6), against 0.0065 from a single fold — and it lands on the σ = 0.019 paired re-run floor by an independent route. Fold ordering was string-sorted until 2026-08-06 (`…f10` before `…f8`), which cost a wrong sweep mean; now a natural key, here and in `collect_runs.py` and `capacity_readout.py` | Yes |
| `paired_cv.py` | any two CV jobs | Pairs two **separate** sweeps fold by fold, which `capacity_readout.py` cannot (it pairs widths inside one job). Refuses to pair if the two held out different Re on the same fold index. Key results: 64 → 128 at leave-one-out **−0.2053, CI [−0.264, −0.147], 15/15**; 128 → 256 at 5 folds **−0.0768, not separated**; `--laplacian` **+0.0125, not separated**; and the replication control **+0.0014 ± 0.0192**, which is the paired noise floor. **Fixed 2026-07-31:** the run-directory glob was `{job}_cv*`, which silently matched nothing for capacity jobs (`14567821_w256_cv5f0`), and the fold banner regex only knew `[cv] fold N/`, so for a capacity job the partition check degraded to "cannot check" — on exactly the job type whose comparisons span two sweeps. Multi-width jobs now require `--baseline-tag`/`--candidate-tag` rather than silently collapsing 20 directories onto 5 folds | Yes |

| `r_sp_content.py` | **snap8** | **Why `--r-sp` lost (job 14597201).** Two tests, and the first refutes the hypothesis the script was written for. **Magnitude:** `rms(r_sp)` against the float32 rounding floor `sqrt(20)·eps·rms(psi_sp)` runs **0.81 at 32² to 87.8 at 1024²** — so r_sp is real signal, not amplified rounding. **Structure, the actual answer:** lag-1 autocorrelation of r_sp is **−0.42 at 32² falling to −0.96 at 1024²**, against **+0.95 to +0.9995** for the correction `c`. Negative lag-1 = sign alternating cell to cell, because the Laplacian is high-pass: r_sp sits at the **grid scale** while the target is the global mode that forced a 257-px receptive field. The bridge between them is the inverse Laplacian, i.e. exactly what `poisson_check.py` measured failing at inference via `(N/π)²`. Evidence **for** §2b's explicit solve, not against it | Yes |
| `dzet_content.py` | **snap8** | **The §2b go/no-go (step 0), and it splits.** 96 rotational pairs, averaged over Re per grid. **The stated rule fails:** `ac(dzet)` is **not** materially below `ac(c)` — **0.9972 vs 0.9995** at 1024², 0.9156 vs 0.9485 at 32², and the gap *narrows* as the grid grows. dzet is as global a field as c, so the locality argument that motivated §2b **is not supported and must not be repeated in the write-up**; the 257-px receptive field stays. **Two qualifying columns say go anyway:** `solve_full`, the ceiling with a perfect dzet, runs **0.0025 → 0.0004** from 32² to 1024² (three to four orders below the 0.6240 plateau, and improving with grid size); and `K`, the amplification through `∇⁻²`, is **1.6–3.2 and flat**, not the `(N/π)²` blow-up that sank the r_sp-only inversion. So the reconstruction is near-exact and well conditioned, and predicting dzet is at worst a lateral move costing one DST. **Verdict: proceed, on the ceiling and the conditioning, not on locality.** If the trained dzeta run misses 0.6240, `ac(dzet)` is the first thing to suspect | **Vindicated — the run missed by a mile (2.716 ± 1.881, job 14630530) and `ac(dzet)` was why** |
| `geometry_span.py` | fresh runs it makes itself, 128² | **The gate on the Level 3 transfer sweep, and it killed the plan that existed.** Three findings. **(1) `-wbbase 0` does not remove a hole.** `boundarypsi`'s ramp loop runs zero times at `wb=0` but the constant-flux loop then starts at `i=b` instead of `i=b+1`, so the `0 → flux` jump survives compressed into **one cell** and shifted one cell left: `-wbbase 0 -bbase 10` is **bit-identical** to `-wbbase 1 -bbase 9` (relL2 0.000e+00) against 0.1365 for the real 5-wide hole — a maximal jet, recorded as `b_width=0`, passing QC. No value works, because the BC has exactly two level sets joined by one ramp per hole, so one hole leaves the inlet flux nowhere to go; `-wrbase 0` zeroes the whole BC instead, giving `psi ≡ 0`, `bnorm = 0` and `error = NaN`. **(2) Moving the holes IS enough**: field distance 0.53–0.69 against **0.3688** for the widest trained Re span, and at Re ≥ 0 the correction *shape* moves about as much as Re moves it (corr +0.27/−0.22 vs −0.61 for the Re axis) while the amplitude adds only ~0.4 decades. **At Re = −1 it barely moves (+0.99)** — the irrotational correction is the box's global Poisson mode, so weight a transfer sweep toward Re ≥ 0. **(3) `-v -1` is not a usable test**: irrotational is the **exact** negation (0.000e+00, IEEE-exact), so 6 of 17 Re carry zero new information, and at Re ≥ 0 a ReLU convnet's lack of sign-equivariance would confound the result. Part 2(b) is **grid-dependent** — at 64² the shape correlations are +0.91/+0.93, so re-run at `--scale 8/16` before quoting absolutes; the ratio to the Re axis survives. **(4) `-mbase` moves the holes unless you scale them, and `dataset_mbase24` did not** — the hole parameters are in base units too, so at `MBASE=24` with defaults the bottom hole sits at 0.417 of the box instead of 0.3125 and is 33 % wider. Four routes to a 96² grid, irrotational, 10 000 iterations: `mbase96` + holes ×3 is **bit-identical** to the training geometry (relL2 0.0000), while `mbase24` as run is **0.4939** away — bigger than the whole trained Re span (0.3688) and comparable to the deliberate G1 geometry (0.5292). Scaling and rounding (`bbase 8 hbase 11 wrbase 4 wbbase 4`) brings it to 0.0552, which is integer rounding alone. So **`dataset_mbase24` is a geometry sweep, not a box-size sweep**: keep it as a Level 3 test set, but it cannot answer Step 9c, whose failure mode would be ambiguous between "wrong conditioning variable" and "unseen geometry". Exact hole scaling forces `32 | MBASE` (gcd(5,32)=1); `MBASE=96, bbase=30, hbase=45, wrbase=15, wbbase=15` is exact | Yes. Part 1 closed by the solver guard (`F-MPI/cfd_mpi.f90`) and the `WRBASE`/`WBBASE` validation in `scripts/submit_archer2.slurm`. **Part 2's regime prediction was tested out of sample on 2026-08-07 and HELD** — the zero-shot transfer runs fail at Re ≥ 0 (1.018–1.450) and succeed at Re = −1 (0.112–0.363) on the same sweeps, which is what "geometry barely moves the irrotational correction, and moves the rotational one about as much as Re does" predicts. Transfer sheet of `docs/ml_run_log.xlsx` |
| `zeta_redundancy.py` | **snap8** | **Is a `zeta_sp` input plane new information, or `--laplacian` with a tidier border?** Run before spending an allocation on the flag. **The stated rule passes and is overridden.** `corr` between the RMS-normalised `zet_sp` and the `_laplacian(psi_sp)` plane `--laplacian` actually fed is **0.92–0.97 up to 512², 0.73 at 1024²** — never near 0.999, so the two are genuinely different fields. But `zet_sp = lap_exact(psi_sp) − r_sp`, so the difference is exactly (a) the `−r_sp` term, already measured as an input at **+0.0478, a real cost**, and (b) the exact Dirichlet ring, never tested alone. Below 1024² the border is the whole story (`r_sp/zet_sp` 2e-5 → 5e-2, and `resid` > `resid_bulk`); at 1024² it is not (`resid` 0.665 vs `resid_bulk` 0.639). **Verdict: do not add `--zeta-sp`** — if the border is worth isolating, rebuild `--laplacian` against the exact halo instead, which moves one variable rather than two. **Separate finding, arguably the more useful one: at 1024² a *converged* SP field has `rms(r_sp)/rms(zet_sp)` of 0.23–3.42 across all 16 rotational runs** — the PDE residual is the size of the vorticity itself. Not the windowsize bug (that hit 5 runs); the SP tolerance is on the update, not the residual | Yes |

## The halo and the stencil moved to `data.py` (2026-08-01)

`psi_halo`, `lap5` and the hole geometry used to live in `poisson_check.py`, with
`dp_quality.py`, `poisson_why.py` and `verify_fix.py` importing them from there. They are
now in `machine_learning/data.py` alongside `Pair.load_r_sp()`, so the `--r-sp` training
channel and these diagnostics form `r_sp = ∇²ψ_sp − ζ_sp` from **one** implementation
rather than two that can drift.

Two behaviour changes came with the move, neither of which alters a number here:

- the hole geometry is read **per pair from the key** (`geometry_from_key`) instead of the
  hardcoded `WRBASE/HBASE/WBBASE/BBASE/V_INFILL` block, so the construction survives the
  Level 3 geometry change;
- the zero-width-hole divide in the floor ramp is guarded, so a *removed* hole no longer
  raises `ZeroDivisionError`.

**Verified inert.** `poisson_check.py` output is byte-identical across the move at all 17
Re and on the irrotational-only branch; `dp_quality.py` and `poisson_why.py` likewise.
`Pair.load_r_sp()` matches the old inline `lap(psi_halo(sp, scale)) - zet_sp` **exactly on
all 102 pairs of `dataset_snap8`**, rotational and irrotational. `verify_fix.py` was
updated but cannot be run — its `/tmp` inputs are long gone, as the table above records.

`diagnostics/tests/test_r_sp.py` covers the whole path in 22 checks — the key parser, the
stencil against analytic cases (`lap(x²+y²) = 4`, rather than only against the code it was
ported from), the batch plumbing, `in_ch` 8 → 9, and two failure injections.

> **A pre-existing bug this surfaced, still unfixed.** Importing `poisson_check` runs its
> module body, including `_paths.use_dataset(...)`, which **overrides the dataset the
> importing script already chose**. `dp_quality.py` selects `dataset_converged` on line 24
> and loses it on line 27. So the "dataset" column above may not be the sweep those three
> scripts actually read — pin `CFD_DATASET` explicitly when re-deriving any of their
> numbers. Fix by moving each `use_dataset` call below the import, or by giving
> `poisson_check` a `__main__` guard.

## `snap_error` orders a run's own ladder, not convergence across runs

*Measured on `dataset_snap8` by `sweep_acceptance.py`, 2026-07-31. A caveat on how to
read the column, not a defect — the trainer does not depend on the property that fails.*

The recorded error is an instantaneous step norm that wanders, and the ring buffer
triggers on *falls*, so it preferentially samples dips. A snapshot is therefore routinely
recorded at a **lower** error than the converged run it was taken from, while being a
strictly less converged field:

```
grid   last rung / final error   runs recording below it   last rung at iteration fraction
  32        0.78 (0.31-1.28)            13/16                        0.058
  64        0.51 (0.13-1.01)            15/16                        0.190
 128        0.34 (0.03-1.27)            13/16                        0.381
 256        0.36 (0.03-0.78)            16/16                        0.512
 512        0.23 (0.03-0.88)            16/16                        0.541
1024        0.06 (0.01-0.19)            16/16                        0.201
```

At 1024² every run's last rung records ~16× below its own converged pair, and the two
populations overlap outright: snapshots span 1.4e-12 to 4.8e-05 against 1.6e-05 to 2.4e-04
converged. So **the error value alone does not separate a snapshot from a converged
field** at that grid.

**What is sound, and it is most of it.** Within a run's own ladder the column is strictly
monotone — 0 of 102 runs violate it. Converged rows carry `snap_error == single_error`
exactly, all 102. The iteration ordering is right, 0 violations. And
`cfd_resnet.derive_params` does **not** infer the regime from the error: it appends
*two* features, `log10(err)` and `is_conv = (snapshot == 0)` taken from the index, with an
explicit guard refusing `snap_error` unless `snapshot` comes with it — the design already
anticipated exactly this and solved it. The snapshot/converged distinction is exact.

So the live consequences are narrow:

- **Do not read `snap_error` as a graded "how converged" comparable across runs or
  grids.** Normalise by the run's own final error if a comparable depth is wanted. Nothing
  currently does, so this is a caution for §4's snapshot-augmentation experiment rather
  than a bug to fix.
- **`CONVERGED_ERROR_FLOOR = 1e-8` clips 46 of 816 snapshot rows** (5.6 %), about 8 per
  grid — essentially the irrotational ladder at each, since Re = −1 reaches a true fixed
  point and its errors run to 1.4e-12. Plus the 6 irrotational converged rows, which sit
  at exactly 0.0. Small and concentrated, but worth knowing before reading a per-Re
  breakdown of a snapshot-trained run.
- **The "2 of 8 in the deployment regime" figure is `nsnap_choice.sh` at 32²/Re=2**, where
  the last rung lands at iteration fraction 0.058 against 0.201 at 1024². That is a
  different quantity from the term balance the script measured, so it does not refute the
  figure — but the spread across grids is a concrete reason to re-run it at a large grid,
  which its own `n = 1` caveat already asked for.

## tests/

Verification harnesses for specific code changes, kept so the claims in the commit
messages can be rechecked.

| Script | Verifies |
|---|---|
| `test_nopandas.py` | The numpy `load_psi` matches the pandas one, and the training path imports with pandas blocked |
| `test_parity.py` | Parser parity against CPython `float()`: new **50/50**, old pandas **23/50**, and 4.4× faster |
| `test_plotpath.py` | The pandas-using plot path (`load_table`, `save_velocity`, `plot_velocity_table`, `plot_diff_table`) is unchanged by the lazy-import move |
| `test_final.py` | `cfd_resnet.py` and `analyse_checkpoint.py` run end to end with pandas **and** torchvision replaced by stubs that raise `ImportError`. **Only the import half was real until 2026-07-29:** the end-to-end half was written against an API that does not exist (`sample["image"]`, `split_pairs(pairs, held)`, `build_loader(pairs, batch_size=…)`, `make_target(batch["res"])`, `batch["sp"]`), so it raised `KeyError` immediately after printing the seven `import … OK` lines — and a reader stopping at those would conclude the whole thing passed. Rewritten against the real signatures; it now does a genuine forward/backward and reconstruct |
| `test_deps.py` | Which external packages each entry point actually loads — the evidence for "matplotlib is the only extra". **Was silently vacuous until 2026-07-29:** its stub packages were pointed at `~/.cache/claude_scratch/brokenlibs`, which is not in the repo and no longer exists, so the run imported the *real* pandas while printing "pandas and torchvision are stubbed to raise ImportError". It builds the shims itself now |
| `test_snapshots.py` | The whole convergence-snapshot / vorticity ingestion path, on a synthetic sweep it builds and deletes. 30 checks: the pair count is unchanged by the dump; one index row per snapshot, each targeting its run's single converged DP field; `snap_error` round-trips from `snapshots_<n>.txt`; `pairs_from_index()` still returns converged pairs **only** unless asked (a snapshot row satisfies `both_converged`, so this default is what stops every diagnostic in the repo from silently gaining samples); no run is split across train/val in any of the three split modes, and the guard fires when handed a deliberate leak; `--snapshots train` validates on converged pairs only; the conditioning feature widens the params vector to 5 and `in_channels` agrees. Plus two failure injections — an unindexed snapshot and a non-monotonic ladder — because a check that cannot fail proves nothing |
| `test_geometry.py` | The geometry input channels and the multi-sweep pooling they exist for: `boundary_plane` separates the three hole geometries and is invariant to `v_infill`; `geometry_features` normalises by the BOX, so `rl=15` at base 24 and base 32 are different numbers; the dataset's `geom` key equals `geometry_features` (one definition, two consumers); pooled sweeps read their own fields; `in_channels` moves by exactly 5 and 1 and both files import the same constants; and all three refusals fire — `--geom-params`/`--geom-plane` on a single geometry, and `--geom-params --no-params`. **The plane's step position agrees across resolutions only to within one cell** (0.4375 at 32², 0.4609 at 128², converging to 15/32); exact agreement would mean the ramp had been resampled rather than rebuilt at native resolution |
| `test_cv_chain.py` | `archer2/cv_chain.py`, the login-node watcher that resubmits a k-fold sweep until every fold exists. Parses the **real** logs in `machine_learning/logs/` — 14663389 (clean finish), 14655487 (walltime truncation), **14653101 (hard kill: ends mid-fold-4 with no tail, and fold 4 must not count as done)**, 14629554 (`0 of 5 folds completed in 77s`, the loop-forever shape), 14621620 (first half of the current best pair). Then runs the whole chain against stubbed `sbatch`/`squeue`/`sacct`: three chunks finishing a 6-fold sweep, the no-progress guard, `--max-jobs`, and `--attach`. Stdlib only, so it runs with plain `python3`. **The attach path was broken when this test was written** — an adopted job that had already ended tripped the no-progress guard, because its folds were counted at startup |
| `test_guard.sh` | The `RESUME=1` guard in `scripts/submit_archer2.slurm`, all four branches |
| `test_fold.sh` | `SLURM_ARRAY_TASK_ID` beats an exported `FOLD`, and task 0 does not fall through the `:-` default |
| `test_cvexc.sh` | The GROUP loop in `correction_cv_exc.slurm`, stubbed the same way `test_cvloop.sh` stubs the sequential one. Five cases, including the comparison that justifies the exclusive node: 12 h wall and 1 h folds gives **15 folds 4-way against 11 sequentially**. Also that a group which does not fit leaves the WHOLE group pending, that a crashed fold does not poison the group timing, and `FOLD_LIST` in groups |
| `test_cvloop.sh` | The fold loop in `correction_cv_gpu.slurm`: all folds fitting, running out of walltime, resuming from `FOLD_START`, and a crashed fold not poisoning the timing estimate. Plus `FOLD_LIST` — an explicit colon-separated set overriding `FOLD_START`, and the resume line carrying the list forward when what is left is a hole rather than a contiguous tail |
| `tol_table.sh` | The solver tolerance / convergence-mode table |

| `cost_model.py` | `dataset_snap3` timings + a forward pass of `14634553_cv15f13` | **The time half of the claim, which had never been measured.** Solver times come from the sweep index (`single_time`/`double_time`, identical `n_ranks` per grid so wall time is also core-hours); inference is timed on the real checkpoint. **Crossover at 256²**: below it DP is *cheaper*, because `convmodes: point window` is index-matched to `double single`, so the SP window test overshoots (30000 iterations against DP's 2761 at 32²). At 1024², DP 280.6 s against SP+inference 132.8 s = **2.11×**, ceiling 2.61× with inference free. **Quote nothing from it without the accuracy line**: the corrected field retains 0.5928 of the SP error, so this is "cheaper and closer", never "the same answer, faster". Inference here was timed in WSL and the solver times on ARCHER2 — re-run it on ARCHER2 before the ratio goes in the write-up. **`--json PATH` (2026-08-13)** dumps the table with its hardware provenance attached (`device`, `host`, `gpu`, `torch`), which is what `scripts/plot_cost_model.py` consumes — and what lets that script refuse a CPU-timed file rather than plot a mixed-machine ratio silently | Yes — re-run per hardware, and whenever the deployed width changes |
| `chunked_equivalence.py` | `dataset_geomfar` at 64²/128², checkpoint `14663389_cv15f13` | **Scoring a transfer sweep one (grid, Re) group at a time gives the same answer as one pass.** Robust `actual` 0.8149890618 chunked vs 0.8149890243 whole; largest per-pair relative difference 5.1e-07 (`actual`), 4.6e-05 (`true shape`). Not bit-identical — float32 conv kernels are picked by batch shape — but four orders below the σ = 0.019 paired noise floor. This is the licence for `../transfer_chunked.py`, which exists because 2048² will not fit in a workstation's RAM in one pass | Yes — re-run it if the loader's batching or the eval path changes |
| `paired_cv.py` *(fixed 2026-08-11)* | any two CV sweeps sharing a partition | **Its grid list was hardcoded `64…1024`**, so a sweep carrying any other grid had that grid dropped from the per-grid table while still contributing to the `robust` headline — and the first comparison where it mattered was the one it was run for: `--min-side 0` adds 32², the point of the ablation. Now derived from the sweeps themselves, with grids present in only one side listed separately and `robust` recomputed on the shared grids, because a grid in one average and not the other makes part of the difference definitional. On job 14699919 that is the whole story: +0.0363 headline, +0.0029 shared | **Width 64 → 128 at leave-one-Re-out: paired −0.2053 ± 0.1059, 95 % CI [−0.264, −0.147], 15/15 folds better** (jobs 14551869 → 14562431). Unpaired σ is 0.2135, so that difference would **not** have resolved — pairing was worth a factor of 2. Refuses to report if the two jobs held out different Re on the same fold index, since `cv_folds_re`'s seed default (0) is not what the trainer passes (42) and a mismatch silently repartitions. | Yes — this is the standing tool for "did configuration B beat A", where `capacity_readout.py` only pairs *within* one job |

## The physics-agreement check lives in `analyse_checkpoint.py --physics`

Added 2026-08-16. It is **not** in this directory, deliberately: it needs the `rp_stats` /
`amp_stats` reconstruction and the `correction_variants()` forward pass that live inside
`analyse_checkpoint.main()` and are not importable, so a script here would have to duplicate
~150 lines whose whole documented purpose is to be the single source of truth. It reuses
`create_dataset(identity, …)` with the same `want_r_sp`/`want_zeta`/`want_geom_plane`
derivation `plot_sample` uses, and takes `scale` and the hole geometry off the `Pair`
because neither reaches `make_input`.

```
cd machine_learning
../.venv/bin/python analyse_checkpoint.py runs/14722007_cv15f13/best.pt \
    --split none --test-dataset dataset_snap8 --test-grids 64 128 256 --physics
```

**What it found, and it is a headline caveat rather than a detail:** on `14722007_cv15f13`
the correction reduces the L2 distance to ψ_dp by 73 % and makes the PDE residual
`∇²ψ − ζ` **worse — median 1.0518, on 51 of 51 converged pairs**. Full table and the
mechanism in `docs/HANDOFF.md`, "The correction is a better ESTIMATE of ψ_dp but not a
better SOLUTION"; the transferable rule is §3.17 of `docs/model_fixes_explained.md`.

**Two columns exist so the result can be trusted, and both must be read.** `floor` is
‖ζ_dp − ζ_sp‖, what a *perfect* ψ-correction still leaves (the model corrects ψ, not ζ), so
the metric is read against 0.03–0.05 and never against zero. `oracle` feeds the true
`c = ψ_dp − ψ_sp` through the identical pipeline and **must equal the floor** — it does, to
four decimals, which proves the halo, the 5-point stencil, the `lap(psi) = +zet` sign
convention and the floor together. `r_dp/r_sp` at 1e-5–1e-6 is the third check. **If oracle
and floor ever diverge, distrust the table before distrusting the model.**

Needs a sweep with a vorticity dump: `snap3`/`snap8` have one, `spdpconv` does not.
Irrotational runs take the zeros branch, as `load_r_sp` and `poisson_check` do.

## The report figures live in `scripts/`, not here

Three figures were written for the write-up on 2026-08-13. They are in `scripts/`
rather than this directory because two of the three read solver-side data, but they
follow the same rule as everything here — **each writes a sidecar CSV of the numbers
it plotted**, next to the figure in `results/figs/`, so a quoted value can be checked
without re-running the script.

| Script | What it plots, and what it re-derives |
|---|---|
| `scripts/plot_snapshot_ladder.py` | The rung curve as **paired** differences against `snap3`, over 15 folds. Reuses `cv_readout.load()` rather than re-deriving the plateau, so it inherits the `shrink.json` completion guard. **Independently reproduces the published paired `best_robust` numbers exactly** — snap4 +0.0226 CI [−0.0292, +0.0744], snap5 +0.0036 CI [−0.0725, +0.0797], snap8 −0.0420 CI [−0.0816, −0.0024]. **New finding: the same pairing on the PLATEAU does not separate for 8 rungs** — −0.0398, CI [−0.0959, +0.0163], 11/15. Both are in the sidecar CSV; see the caveat under "How many rungs" in HANDOFF |
| `scripts/plot_convergence_residual.py` | SP vs DP convergence residual against Jacobi iteration at 1024², all 17 Re, from the `14713197` job log. Cross-checks all 34 parsed iteration counts against `dataset_snap4/dataset_index.csv`. **Measured: the float32 step norm bottoms out at 2.82e-06 after 248 000 iterations and RISES thereafter**, and the irrotational SP run's update reaches exactly zero at 1 480 000 |
| `scripts/plot_cost_model.py` | `cost_model.py --json` as stacked bars per grid with the crossover marked. Refuses a CPU-timed JSON unless `--provisional`, which stamps the figure |

Styling is shared through `scripts/figstyle.py` (atlasify, badge suppressed). It needs
`atlasify`, which is **not** in the ARCHER2 venv and must not become a training-path
dependency — nothing under `scripts/figstyle.py` is imported by any guarded module.

## Three rungs keep the span; they only sample it more coarsely

*Measured 2026-08-03, `NSNAP=3 ./nsnap_choice.sh 1.4 2.0 2.5 3.0` at 32²/Re = 2 — the same
configuration the 8-rung numbers came from — for the move to `NSNAP=3` in
`scripts/submit_archer2.slurm`. The counted quantity is the same one: snapshots whose term
balance in `∇²c = (ζ_dp − ζ_sp) − r_sp` sits within 3× the converged pair's 0.18.*

| `-snapratio` | crossings | in the deployment regime | correction range vs converged `\|c\|` |
|---|---|---|---|
| **1.4** | 43 | **2 of 3** | 47× → 1.35× |
| 2.0 | 21 | 1 of 3 | 40× → 8.3× |
| 2.5 | 16 | 0 of 3 | 42× → 12.5× |
| 3.0 | 13 | 0 of 3 | 127× → 47× |

**The question was whether three rungs shorten the ladder, and they do not.** At 1.4 the
retained three span 47× down to 1.35× the converged correction, against the ~50× → 1.35×
the eight-rung ladder covered. `‖c‖` is not monotone in crossing index, so the five extra
rungs at `NSNAP=8` sampled the same interval more densely rather than reaching further
back. What three costs is volume: 306 snapshot rows against 816, ~3.1 GB against
`dataset_snap8`'s 5.4 GB.

**And `-snapratio` should not be raised to compensate.** At three rungs every larger ratio
loses the deployment-regime end without widening the correction range — the ring latches
the last *crossing*, and a bigger ratio leaves the run further past it. The count guarantee
is not the binding constraint at three: `1.4³ = 2.7×` overall against the 1.54 decades
(~10 crossings) the worst run traverses.

Same `n = 1` caveat as the row above, and the per-grid spread in the section above it —
the last rung sits at iteration fraction 0.058 at 32² against 0.201 at 1024², which moves
where the near end lands but not the ordering of these four ratios.

## Related, and living elsewhere

- `../analyse_checkpoint.py` — the oracle decomposition (which head is limiting). Not a
  one-off; it is the standing tool.
- `../diagnose_residuals.py` — the `--min-side` cutoff. Also standing.
- `../transfer_chunked.py` — the memory-bounded route through `analyse_checkpoint.py`,
  one (grid, Re) group per subprocess. Use it for 2048²; `chunked_equivalence.py` above
  is its validation.
- `../archer2/cv_chain.py` — the login-node watcher that carries a k-fold sweep across as
  many 12 h jobs as it needs. `tests/test_cv_chain.py` above is its test.
- `../collect_runs.py` — builds `docs/ml_run_log.xlsx` from the logs.
- `../summarise_cv.py` — pools cross-validation folds.
