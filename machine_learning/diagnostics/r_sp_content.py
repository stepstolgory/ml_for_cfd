#!/usr/bin/env python3
"""Is r_sp informative structure, or the Laplacian of float32 rounding noise?

Written 2026-08-02 to explain job 14597201, where --r-sp came out PAIRED WORSE than
the same configuration without it (+0.0478, 95% CI [+0.0166, +0.0791], 2/15 folds
better) rather than merely unresolved.

r_sp = lap(psi_sp) - zet_sp is the right quantity on paper: the source term of
lap(c) = (zet_dp - zet_sp) - r_sp.

Two tests, and the ANSWER IS THE SECOND ONE. The hypothesis this script was written to
check -- that r_sp is dominated by the float32 rounding of psi_sp, amplified by the
Laplacian -- is REFUTED by its own first table, and the record is kept here rather
than quietly rewritten:

  1. MAGNITUDE, the refuted hypothesis. rms(r_sp) against the rounding floor
     sqrt(20) * eps_f32 * rms(psi_sp) -- sqrt(20) because the 5-point stencil has
     variance (1+1+1+1+16) on independent per-cell errors. MEASURED: the ratio runs
     0.81 at 32^2 up to 87.8 at 1024^2. So r_sp sits at the rounding floor only on
     the coarsest grid and is nearly two orders of magnitude ABOVE it at 1024^2.
     r_sp is real signal, not rounding.

  2. STRUCTURE, which is the actual explanation. Lag-1 spatial autocorrelation.
     MEASURED: ac(r_sp) is strongly NEGATIVE -- -0.42 at 32^2 falling to -0.96 at
     1024^2 -- against ac(c) of +0.95 to +0.9995 for the correction it is meant to
     inform. Negative lag-1 means the field alternates sign cell to cell: r_sp is
     concentrated at the GRID SCALE, because the Laplacian is a high-pass operator.

So r_sp is not noise; it is signal living at the opposite end of the spectrum from
the target. The network is asked to produce a globally smooth field (which is why the
receptive field had to be 257 px) and handed a plane that is almost pure grid-scale
oscillation. Bridging the two IS the inverse Laplacian, i.e. exactly the operation
poisson_check.py measured failing at inference through (N/pi)^2 amplification.

That reframes section 2b rather than damaging it: it is evidence for doing the
inversion EXACTLY rather than hoping the network learns it implicitly.

Run:
    CFD_DATASET=dataset_snap8 ../../.venv/bin/python r_sp_content.py
"""

from __future__ import annotations

import numpy as np

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override

_paths.use_dataset("dataset_snap8")

from data import pairs_from_index  # noqa: E402

EPS_F32 = np.finfo(np.float32).eps  # 1.1920929e-07
STENCIL_GAIN = np.sqrt(20.0)  # 5-point Laplacian on independent errors


def autocorr(a: np.ndarray) -> float:
    """Lag-1 correlation along x, the same statistic quoted for c in HANDOFF."""
    return float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])


pairs = [p for p in pairs_from_index() if p.both_converged]
print(f"{len(pairs)} converged pairs\n")
print(
    f"{'grid':>6} {'n':>3} {'rms(psi_sp)':>12} {'rms(r_sp)':>11} "
    f"{'rounding floor':>15} {'ratio':>7} {'ac(r_sp)':>9} {'ac(c)':>8}"
)

rows = {}
for p in sorted(pairs, key=lambda q: (q.grid_nx, q.re)):
    sp, _dp, c = p.load()
    r = p.load_r_sp()
    floor = STENCIL_GAIN * EPS_F32 * float(np.sqrt((sp**2).mean()))
    rows.setdefault(p.grid_nx, []).append(
        (
            float(np.sqrt((sp**2).mean())),
            float(np.sqrt((r**2).mean())),
            floor,
            autocorr(r),
            autocorr(c),
        )
    )

for g in sorted(rows):
    v = np.array(rows[g])
    psi, rms, floor, acr, acc = v.mean(0)
    print(
        f"{g:>6} {len(v):>3} {psi:>12.4e} {rms:>11.4e} {floor:>15.4e} "
        f"{rms / floor:>7.2f} {acr:>9.4f} {acc:>8.4f}"
    )

print(
    "\nratio     rms(r_sp) / (sqrt(20) * eps_f32 * rms(psi_sp)). Near 1 means r_sp is\n"
    "          no bigger than the rounding of psi_sp alone would make it.\n"
    "ac(r_sp)  lag-1 autocorrelation of the plane the network is handed. ~0 is white\n"
    "          noise; the correction c it is meant to help predict runs +0.95 to +1.0.\n"
    "ac(c)     the same statistic for the correction, as the reference scale."
)
