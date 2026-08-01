"""Did the new stopping rule actually converge the DP reference further?

Two 256^2 irrotational DP runs from the rebuilt solver, identical except for the stopping
rule. Irrotational means the converged solution is harmonic, so laplacian(psi) is an
exact, absolute measure of distance from steady state -- no reference field needed, and
inverting it gives psi - psi_true directly.

  old/psi_1.dat   window, tol 1e-8   -- reproduces dataset_converged exactly
                                        (stopped at error 3.890e-9, matching the
                                        3.890e-09 recorded for 256^2 in the index)
  new/psi_2.dat   point,  tol 1e-11  -- what the new sweep will use

The number that matters is ||psi_dp - psi_true|| measured against ||psi_dp - psi_sp||,
the gap the model is trained on. dataset_converged's ratio at 256^2 is 0.05, rising to
0.49 at 512^2 and 3.70 at 1024^2.

NOT RE-RUNNABLE AS-IS. The two fields below live in a scratch directory that is not in
the repo and no longer exists, so this raises FileNotFoundError. Regenerate them with
the two solver invocations recorded in PAIRS, or point PAIRS at an equivalent pair. The
finding it recorded is superseded anyway: dp_quality.py now measures the same ratio on
the finished dataset_spdpconv and gets 5.8e-05 at 1024^2.
"""

import sys

import numpy as np

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

from data import geometry_from_key, lap5, pairs_from_index, psi_halo  # noqa: E402
from plotter import load_psi  # noqa: E402
from poisson_check import poisson_dirichlet  # noqa: E402

SCALE = 8
GRID = 32 * SCALE

# The SP->DP gap at this grid, from the existing dataset, as the yardstick.
pair = next(p for p in pairs_from_index() if p.grid_nx == GRID and p.re < 0)
_sp, _dp, c = pair.load()
gap = float(np.linalg.norm(c))

runs = {
    "window 1e-8  (dataset_converged)": "/tmp/cfdtest/old/psi_1.dat",
    "point  1e-11 (new sweep)": "/tmp/cfdtest/new/psi_2.dat",
}

print(f"{GRID}^2 irrotational.  ||psi_dp - psi_sp|| = {gap:.4e}\n")
print(f"{'stopping rule':>34} {'rms lap(psi)':>14} {'||dp-true||':>13} {'ratio to gap':>13}")
res = {}
for name, path in runs.items():
    psi = load_psi(path).astype(np.float64)
    r = lap5(psi_halo(psi, SCALE, geometry_from_key(pair.key)))
    err = float(np.linalg.norm(poisson_dirichlet(r)))
    res[name] = err
    print(f"{name:>34} {np.sqrt((r**2).mean()):>14.4e} {err:>13.4e} {err / gap:>13.4f}")

a, b = res.values()
print(f"\nDP reference error reduced {a / b:.0f}x.")
print("Contamination ratio target is <=0.01; dataset_converged is 0.05 here and 3.70 at 1024^2.")
