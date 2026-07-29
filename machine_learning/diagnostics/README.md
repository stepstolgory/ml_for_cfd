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

## What each one measured

| Script | Dataset | What it found | Still stands? |
|---|---|---|---|
| `dp_quality.py` | converged | The DP reference is not converged: at 1024² it sits **3.70×** further from truth than the SP→DP gap it defines. This is the finding that invalidated `dataset_converged`. | Yes — and it is why that sweep is retired |
| `verify_fix.py` | dpconv | Confirmed the DP repair (point mode, 1e-11) landed | Yes |
| `bimodal_cause.py` | converged | The amplitude "bimodality" was an artefact of where DP stopped: corr **−0.84** with DP iteration count against **−0.12** with SP. Killed the case for a separate amplitude model. | Yes |
| `amp_bound.py` | converged | Oracle bound with perfect shape and amplitude from grid size alone: **2.208**, later **0.642** after the fix | Superseded — re-run on `spdpconv` |
| `single_error_check.py` | converged | `single_error` / `single_iters` as input features: R² **+0.073**, collapsing to **+0.001** once the stopping bug was fixed. The signal was the bug. | Yes — feature idea is settled, do not revisit |
| `poisson_check.py` | converged | `∇²c = (ζ_dp − ζ_sp) − r_sp`: exact (0.0000) at 32²/64², 0.0003 at 128², degrading to **3.70** at 1024² | **Measured against the broken reference.** The degradation *was* the missing term. Re-deriving on `spdpconv` is task W2.2 and is NOT done |
| `poisson_why.py` | converged | Why that relation degrades with grid size | Same caveat |
| `border.py` | converged | Boundary artefact: prediction error carries steps at **1, 8, 16, 32, 64 px** from the edge, **4.5×** the median gradient, absent from the target — one per dilated layer. Motivated `padding_mode=replicate`. | Yes |
| `blocking.py` | converged | Block artefacts measured directly via mean \|first difference\|. Replaced an earlier wrong claim based on `high_freq_fraction`, which measures energy above half-Nyquist while the blocks sit at k≈0.03. | Yes — and note the retraction |
| `gridding.py` | converged | Grid-scale artefact structure | Yes |
| `decompose.py` | converged | First version of the shape-vs-amplitude oracle split; now superseded by `analyse_checkpoint.py` in the parent directory | Superseded |
| `sweep_cost.py` | spdpconv | Projected 2048² cost: DP **1.31 h/run** median, up to **1.29e7** iterations — above the `NUMITER=8e6` cap then in the sweep script | Yes — this is why the 2048² plan sets 2e7 |
| `vinfill.py` | — | Confirmed `v_infill` had drifted between the repo and ARCHER2 | Yes |
| `check_cv_boundary.py` | spdpconv | (a) the 5 CV folds and their held-out Re; (b) **the correction does NOT vanish on the boundary** — 7–9% of interior magnitude at 64², falling to 0.04% at 1024². Disproved a claim in the plan that `c = 0` on `∂Ω` exactly. | Yes — and it downgraded the W2.1 boundary mask from "free constraint" to "worth testing" |
| `diagnose.py` | spdpconv | (a) `np.loadtxt` matches CPython `float()` where `pd.read_csv(engine="python")` does not; (b) `torch._dynamo` probes for pandas via `find_spec`, which is why a naive absence stub is not a faithful test | Yes |

## tests/

Verification harnesses for specific code changes, kept so the claims in the commit
messages can be rechecked.

| Script | Verifies |
|---|---|
| `test_nopandas.py` | The numpy `load_psi` matches the pandas one, and the training path imports with pandas blocked |
| `test_parity.py` | Parser parity against CPython `float()`: new **50/50**, old pandas **23/50**, and 4.4× faster |
| `test_plotpath.py` | The pandas-using plot path (`load_table`, `save_velocity`, `plot_velocity_table`, `plot_diff_table`) is unchanged by the lazy-import move |
| `test_final.py` | `cfd_resnet.py` and `analyse_checkpoint.py` run end to end with pandas **and** torchvision replaced by stubs that raise `ImportError` |
| `test_deps.py` | Which external packages each entry point actually loads — the evidence for "matplotlib is the only extra" |
| `test_guard.sh` | The `RESUME=1` guard in `scripts/submit_archer2.slurm`, all four branches |
| `test_fold.sh` | `SLURM_ARRAY_TASK_ID` beats an exported `FOLD`, and task 0 does not fall through the `:-` default |
| `test_cvloop.sh` | The fold loop in `correction_cv_gpu.slurm`: all folds fitting, running out of walltime, resuming from `FOLD_START`, and a crashed fold not poisoning the timing estimate |
| `tol_table.sh` | The solver tolerance / convergence-mode table |

## Related, and living elsewhere

- `../analyse_checkpoint.py` — the oracle decomposition (which head is limiting). Not a
  one-off; it is the standing tool.
- `../diagnose_residuals.py` — the `--min-side` cutoff. Also standing.
- `../collect_runs.py` — builds `docs/ml_run_log.xlsx` from the logs.
- `../summarise_cv.py` — pools cross-validation folds.
