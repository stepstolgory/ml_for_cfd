"""Is the 1024^2 amplitude bimodality a property of the SP run or of the DP reference?

The amplitude of the target splits into two branches at 1024^2 -- Re in {-1, 3.0, 3.25,
3.5} sit near 1e-3 while Re in {0 .. 2.75} sit at 1e-2 to 8.7e-2, two decades apart at the
same grid. That is the discontinuity the amplitude head cannot fit even on training
samples, and the whole "condition on convergence state" line of work exists to explain it.

dp_quality.py showed the DP reference at 1024^2 is 3.7x further from the true solution
than the SP->DP gap itself, because window-mode convergence tests the UPDATE SIZE, not the
accuracy -- and it reported converged=True anyway.

If DP stopping behaviour varies with Re in the same pattern as the amplitude, then the
"bimodality" is not physics at all: it is a property of where each DP run happened to
stop, and no conditioning input computed from psi_sp could ever predict it.

Uses index metadata only -- no field loads, no zet needed, so it covers all 17 Re.
"""

import sys

import numpy as np

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

from data import load_index, pairs_from_index  # noqa: E402

rows = {r["key"]: r for r in load_index()}
pairs = [p for p in pairs_from_index() if p.both_converged and p.grid_nx >= 512]

for grid in (512, 1024):
    sub = sorted([p for p in pairs if p.grid_nx == grid], key=lambda q: q.re)
    if not sub:
        continue
    print(f"\n=== {grid}^2 ===")
    print(f"{'re':>6} {'log10 amp':>10} {'sp_iters':>10} {'dp_iters':>10} {'dp_error':>11} {'sp/dp iters':>12}")
    amps, dpi, spi, dpe = [], [], [], []
    for p in sub:
        sp, _dp, res = p.load()
        a = float(np.log10(np.sqrt((res**2).mean()) / np.sqrt((sp**2).mean())))
        r = rows[p.key]
        si, di = int(r["single_iters"]), int(r["double_iters"])
        de = float(r["double_error"])
        amps.append(a); spi.append(si); dpi.append(di); dpe.append(de)
        print(f"{p.re:>6.2f} {a:>10.3f} {si:>10} {di:>10} {de:>11.3e} {si / di:>12.3f}")

    amps, dpi, spi, dpe = map(np.array, (amps, dpi, spi, dpe))
    print(f"\n  corr(log10 amp, dp_iters)          = {np.corrcoef(amps, dpi)[0, 1]:+.3f}")
    print(f"  corr(log10 amp, log10 dp_error)    = {np.corrcoef(amps, np.log10(dpe + 1e-30))[0, 1]:+.3f}")
    print(f"  corr(log10 amp, sp_iters)          = {np.corrcoef(amps, spi)[0, 1]:+.3f}")
    print(f"  corr(log10 amp, sp_iters/dp_iters) = {np.corrcoef(amps, spi / dpi)[0, 1]:+.3f}")

print(
    "\nA strong correlation with the DP columns means the target amplitude is set by where\n"
    "the REFERENCE stopped, which nothing computable from psi_sp can predict -- and which\n"
    "would be fixed by converging DP harder rather than by any change to the model."
)
