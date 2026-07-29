"""How far is the DP reference itself from the true solution?

poisson_why.py found lap(psi_dp) is not zero on irrotational runs at >=256^2, where it
should be exactly zero. For irrotational flow the converged solution is harmonic, so

    psi_dp - psi_true = inverse_laplacian( lap(psi_dp) )     with zero Dirichlet data

is computable, and can be compared directly against the quantity the model is trained to
predict, c = psi_dp - psi_sp. If ||psi_dp - psi_true|| is comparable to or larger than
||c||, then the training target is dominated by the reference's own error rather than by
the precision effect being studied.

Also pulls the solver's own convergence verdict for the same runs, as an independent
cross-check that does not depend on my halo reconstruction.
"""

import sys

import numpy as np

sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")
sys.path.insert(0, "/home/smikoyan/.cache/claude_scratch")

import config

config.set_dataset("dataset_converged")

from data import load_index, pairs_from_index  # noqa: E402
from poisson_check import lap, poisson_dirichlet, psi_halo  # noqa: E402

MBASE = 32
rows = {r["key"]: r for r in load_index()}
pairs = [p for p in pairs_from_index() if p.both_converged and p.re < 0]

print("Solver's own verdict on the irrotational runs:")
print(f"{'grid':>6} {'sp_iters':>10} {'dp_iters':>10} {'sp_error':>12} {'dp_error':>12} {'sp_cv':>6} {'dp_cv':>6}")
for p in sorted(pairs, key=lambda q: q.grid_nx):
    r = rows[p.key]
    print(
        f"{p.grid_nx:>6} {r['single_iters']:>10} {r['double_iters']:>10} "
        f"{float(r['single_error']):>12.3e} {float(r['double_error']):>12.3e} "
        f"{str(r['single_converged']):>6} {str(r['double_converged']):>6}"
    )

print("\n\nHow big is the DP field's own error next to the SP->DP gap we train on?")
print(f"{'grid':>6} {'||c|| (sp->dp)':>15} {'||dp-true||':>13} {'ratio':>8} {'||sp-true||':>13}")
for p in sorted(pairs, key=lambda q: q.grid_nx):
    sp, dp, c = p.load()
    s = p.grid_nx // MBASE

    dp_err = poisson_dirichlet(lap(psi_halo(dp, s)))   # psi_dp - psi_true
    sp_err = poisson_dirichlet(lap(psi_halo(sp, s)))   # psi_sp - psi_true

    nc = float(np.linalg.norm(c))
    nd = float(np.linalg.norm(dp_err))
    ns = float(np.linalg.norm(sp_err))
    print(f"{p.grid_nx:>6} {nc:>15.4e} {nd:>13.4e} {nd / nc:>8.2f} {ns:>13.4e}")

print(
    "\nratio = ||psi_dp - psi_true|| / ||psi_dp - psi_sp||.\n"
    "Above 1.0, the reference is further from the truth than the gap being corrected,\n"
    "so a perfect SP->DP correction still leaves a larger error than it removes."
)
