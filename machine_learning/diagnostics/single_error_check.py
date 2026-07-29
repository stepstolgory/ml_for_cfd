"""Does `single_error` predict the residual amplitude the model must regress?

An earlier iteration of this project (the ML/ pipeline) found `single_error` -- the SP
solver's own reported final convergence error, already stored in dataset_index.csv --
to be essential, on the grounds that residual magnitude is a jagged function of
(Re, scale) set by convergence happenstance rather than a smooth one.

cfd_resnet.py does NOT currently use it: CFDCorrectionDataset builds
run_params = [re, scale] only, and derive_params() sees just those two.

This checks whether that finding holds on dataset_converged, by measuring how much of
the amplitude variance log10(single_error) explains BEYOND what grid size alone gives.
Residual-after-grid is the quantity that matters: the model already gets log2(scale).
"""

import sys

import numpy as np

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

from data import pairs_from_index  # noqa: E402

MIN_SIDE = 64

pairs = [p for p in pairs_from_index() if p.both_converged and p.grid_nx >= MIN_SIDE]
print(f"{len(pairs)} pairs at grid >= {MIN_SIDE}\n")

rows = []
for p in pairs:
    sp, _dp, res = p.load()
    amp = float(np.log10(np.sqrt((res**2).mean()) / np.sqrt((sp**2).mean())))
    rows.append((p.grid_nx, p.re, p.single_error, amp))

errs = np.array([r[2] for r in rows])
n_zero = int((errs <= 0).sum())
print(f"single_error: min={errs.min():.3e} max={errs.max():.3e} zeros={n_zero}/{len(errs)}")
if n_zero == len(errs):
    print("\nsingle_error is identically zero -- carries no information. Stop here.")
    raise SystemExit(0)

# log10 of the error, with zeros floored just below the smallest positive value so they
# stay usable rather than becoming -inf.
pos = errs[errs > 0]
floor = np.log10(pos.min()) - 1.0 if pos.size else -20.0
log_err = np.where(errs > 0, np.log10(np.maximum(errs, 1e-300)), floor)
amp = np.array([r[3] for r in rows])
grid = np.array([r[0] for r in rows], dtype=float)
log_grid = np.log2(grid)


def r2(x, y):
    """Variance of y explained by a least-squares fit on the columns of x (+ const)."""
    a = np.column_stack([np.asarray(x, dtype=float).reshape(len(y), -1), np.ones(len(y))])
    beta, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ beta
    return 1.0 - float((resid**2).sum() / ((y - y.mean()) ** 2).sum())


print(f"\nR^2 for predicting log10(rms_res/rms_sp), n={len(amp)}:")
print(f"  log2(grid) alone                  : {r2(log_grid, amp):.3f}")
print(f"  log10(single_error) alone         : {r2(log_err, amp):.3f}")
print(f"  log2(grid) + log10(single_error)  : {r2(np.column_stack([log_grid, log_err]), amp):.3f}")

print("\nWithin each grid size (this is the variance the conditioning planes cannot")
print("reach from log2(scale), and where the correlation has to come from):")
print(f"{'grid':>6} {'n':>3} {'std(amp)':>9} {'corr(logerr,amp)':>18} {'R^2':>6}")
for g in sorted({r[0] for r in rows}):
    m = grid == g
    if m.sum() < 3:
        continue
    a, e = amp[m], log_err[m]
    c = float(np.corrcoef(e, a)[0, 1]) if e.std() > 0 else float("nan")
    print(f"{int(g):>6} {int(m.sum()):>3} {a.std():>9.3f} {c:>18.3f} {r2(e, a):>6.3f}")

print("\nRaw values, sorted by grid then Re:")
print(f"{'grid':>6} {'re':>6} {'single_error':>14} {'log10(amp)':>11}")
for g, re, e, a in sorted(rows, key=lambda r: (r[0], r[1])):
    print(f"{g:>6} {re:>6.2f} {e:>14.3e} {a:>11.3f}")
