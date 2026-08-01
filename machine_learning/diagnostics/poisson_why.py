"""Why does the Poisson inversion succeed at 128 and fail at 1024?

poisson_check.py found the identity laplacian(c) = -r_sp holds to 7% at 1024^2, yet
inverting r_sp to recover c gives a 370% error. Those are consistent only if the
inversion amplifies the error, so this separates the two candidate causes:

  A. Quantisation noise. psi_sp is stored float32, so psi_sp = psi_true + delta with
     |delta| ~ 1e-5 at psi ~ 100. The Laplacian is a SECOND difference: the physical
     residual at 1024^2 is ~ c*(pi/N)^2 ~ 3e-5, and lap(delta) ~ 4*|delta| ~ 4e-5. Same
     order. So r_sp may be roughly half noise -- computed exactly (float64 arithmetic on
     exactly-representable float32 inputs), but faithfully reproducing a noisy quantity.

  B. Conditioning. The discrete Dirichlet Laplacian's smallest eigenvalue is ~ (pi/N)^2,
     so inverting amplifies low-frequency error by ~ (N/pi)^2 ~ 1e5 at N = 1024. White
     noise has low-frequency content, which is exactly what gets amplified.

Test: low-pass r_sp by truncating its sine spectrum, then invert. If the error collapses,
the failure is noise + amplification (A and B together) rather than wrong physics.

Also checks whether the DP reference is itself converged -- if lap(psi_dp) is not small on
irrotational runs, then c is the difference of two unconverged fields and the "ground
truth" is not what it claims to be.
"""

import sys

import numpy as np
from scipy.fft import dstn, idstn

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

from data import geometry_from_key, lap5, pairs_from_index, psi_halo  # noqa: E402
from poisson_check import poisson_dirichlet, rel  # noqa: E402

MBASE = 32


def lowpass(f, keep):
    """Zero all sine modes above a `keep` fraction of the spectrum in each direction."""
    spec = dstn(f, type=1)
    n, m = spec.shape
    cut = spec.copy()
    cut[int(n * keep) :, :] = 0.0
    cut[:, int(m * keep) :] = 0.0
    return idstn(cut, type=1)


pairs = [p for p in pairs_from_index() if p.both_converged and p.re < 0]

print("Is the DP reference actually converged?  (irrotational => lap(psi_dp) should be 0)")
print(f"{'grid':>6} {'rms lap(psi_dp)':>16} {'rms lap(psi_sp)':>16} {'ratio':>8}")
for p in sorted(pairs, key=lambda q: q.grid_nx):
    sp, dp, _c = p.load()
    s = p.grid_nx // MBASE
    geom = geometry_from_key(p.key)
    ld, ls = lap5(psi_halo(dp, s, geom)), lap5(psi_halo(sp, s, geom))
    rd, rs = float(np.sqrt((ld**2).mean())), float(np.sqrt((ls**2).mean()))
    print(f"{p.grid_nx:>6} {rd:>16.4e} {rs:>16.4e} {rd / rs:>8.3f}")

print("\n\nPoisson solve after low-passing the source. rel err ||c_hat - c|| / ||c||.")
KEEPS = [1.0, 0.5, 0.25, 0.10, 0.05, 0.02]
print(f"{'grid':>6}" + "".join(f"{'keep ' + str(k):>11}" for k in KEEPS))
for p in sorted(pairs, key=lambda q: q.grid_nx):
    sp, _dp, c = p.load()
    s = p.grid_nx // MBASE
    r_sp = lap5(psi_halo(sp, s, geometry_from_key(p.key)))
    row = []
    for k in KEEPS:
        src = -r_sp if k >= 1.0 else -lowpass(r_sp, k)
        row.append(rel(poisson_dirichlet(src), c))
    print(f"{p.grid_nx:>6}" + "".join(f"{v:>11.4f}" for v in row))

print(
    "\nIf the error falls sharply as high modes are discarded, the physics is right and\n"
    "the source is contaminated by quantisation noise that the inversion amplifies.\n"
    "Reference: the trained ResNet scores 0.821 overall, 0.814 at 1024^2."
)
