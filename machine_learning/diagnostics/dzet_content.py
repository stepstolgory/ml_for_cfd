#!/usr/bin/env python3
"""Is `dzet = zet_dp - zet_sp` a better thing to ask the network for than `c`?

This is step 0, the go/no-go for the §2b retarget (HANDOFF). It is deliberately cheap:
it decides whether to spend ~44 h of ARCHER2 on the reformulation, or to learn in an
afternoon that the trade has no upside.

THE DECISION, WRITTEN BEFORE THE NUMBERS.

§2b proposes moving the model's target from the correction to the vorticity difference,

    current:   psi_sp            ->  model  ->  c = psi_dp - psi_sp
    proposed:  psi_sp, zet_sp    ->  model  ->  dzet = zet_dp - zet_sp

and then recovering psi by an exact DST solve of lap(c) = dzet_hat - r_sp. The whole
argument for doing that is SPECTRAL, and it comes out of r_sp_content.py: the network
was being asked for a globally smooth field (ac(c) = +0.9504 at 32^2 rising to +0.9995
at 1024^2), which is why the receptive field had to be 257 px, and handing it r_sp did
not help because r_sp lives at the opposite end of the spectrum (ac = -0.42 to -0.96).

So the reformulation only pays if `dzet` is a LOCAL quantity. Then the model learns
something a small receptive field can represent, and the global mode -- the part that
forced 257 px -- is supplied exactly by the inverse Laplacian rather than learned.

  GO      ac(dzet) materially BELOW ac(c) at the large grids.
  NO-GO   ac(dzet) also ~ +1.0. The target is just as global as `c`, so the trade buys
          nothing and costs a solve inside the training loop.

Note the direction: LOW autocorrelation is the good outcome here. That is the reverse of
how the same statistic reads in r_sp_content.py, because there it described an INPUT that
had to be bridged to the target, and here it describes the TARGET itself.

Three columns qualify the answer, because "is it local" is necessary but not sufficient:

  ||dzet||/||r_sp||   which term dominates the source. poisson_check.py prints this
                      per-pair as `dzet/r_sp` (0.001-0.013, and ~1-2 on the five 1024^2
                      early stoppers); here it is averaged over Re so the two tables
                      line up.

  K                   the amplification. dzet is small in norm but inv-lap multiplies it
                      by up to (N/pi)^2 -- which is exactly why inverting r_sp ALONE
                      scored 0.27-7.98, mostly worse than predicting nothing. K says how
                      many units of c you get per unit of dzet, i.e. how accurate the
                      prediction has to be before the solve is worth doing. A large K is
                      not itself a no-go, but it sets the accuracy bar for step 2.

  solve_full          the CEILING of the whole reformulation. Hand the solve a PERFECT
                      dzet and this is the error that remains, from discretisation and
                      halo handling alone. If it is not small, nothing downstream can be,
                      and no amount of model capacity fixes it.

RESULT, measured on dataset_snap8, 96 rotational pairs. THE STATED GO/NO-GO SAYS NO-GO,
AND THE TWO QUALIFYING COLUMNS SAY GO ANYWAY. Both halves are recorded because the
verdict rests on the disagreement, not on either alone.

  grid   n    ac(c)    ac(dzet)  |dzet|/|r_sp|            K  solve_full
    32  16   0.9485      0.9156     9.5102e-02   1.6494e+00      0.0025
    64  16   0.9760      0.9374     4.5401e-02   2.4165e+00      0.0020
   128  16   0.9932      0.9823     4.6911e-02   2.9692e+00      0.0011
   256  16   0.9986      0.9936     4.3311e-02   2.8099e+00      0.0007
   512  16   0.9997      0.9977     1.9934e-02   2.6843e+00      0.0005
  1024  16   0.9995      0.9972     2.5158e-03   3.1944e+00      0.0004

1. THE GO/NO-GO FAILS. ac(dzet) is NOT materially below ac(c): 0.9972 against 0.9995 at
   1024^2, 0.9156 against 0.9485 at 32^2. dzet is very slightly less correlated than c
   at every grid and the gap NARROWS as the grid grows -- the opposite of what the
   locality argument needs. On the rule written above this is a NO-GO: dzet is just as
   global a field as c, so a small receptive field will not learn it either.

2. THE CEILING IS EXCELLENT, WHICH THE RULE DOES NOT CAPTURE. solve_full runs 0.0025 at
   32^2 down to 0.0004 at 1024^2 -- three to four orders below the 0.6240 plateau, and
   IMPROVING with grid size. Given a perfect dzet the reformulation reconstructs c to
   0.04% at 1024^2. Nothing about the solve, the halo or the stencil limits this.

3. THE AMPLIFICATION IS MILD, WHICH IS THE REAL SURPRISE. K sits at 1.6-3.2 across six
   grids, not the (N/pi)^2 catastrophe that sank the r_sp-only inversion (0.27-7.98,
   poisson_check.py). A unit of relative error in dzet arrives at psi multiplied by
   about 3, flat in grid size. So the accuracy bar for step 2 is ordinary, not extreme.

VERDICT: PROCEED, on 2 and 3 rather than on 1. The spectral argument that motivated
2b -- "dzet is local, so a small receptive field suffices" -- IS NOT SUPPORTED and
should not be repeated in the write-up. What survives is a different and weaker
argument: the reconstruction is near-exact and well conditioned, so predicting dzet is
at worst a lateral move and costs one DST. The receptive field must stay at 257 px.

If the trained dzeta run does not beat 0.6240, column 1 is the reason to suspect first,
and this table is why that would not have been a surprise.

Rotational pairs only (re >= 0). The irrotational runs have zet identically zero in both
precisions, so dzet == 0 and the K column divides by zero; they are also the case §2b
already knows it has to decide separately (HANDOFF, third trap under step 2).

Run:
    CFD_DATASET=dataset_snap8 ../../.venv/bin/python dzet_content.py
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dstn, idstn

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override

_paths.use_dataset("dataset_snap8")

from data import Pair, pairs_from_index  # noqa: E402


def poisson_dirichlet(f):
    """Solve the discrete laplacian(u) = f with u = 0 on the surrounding ring.

    Body copied from poisson_check.poisson_dirichlet rather than imported: importing
    that module executes its body, including a use_dataset call that would override the
    choice made above. Known and unfixed (HANDOFF, last section).
    """
    n, m = f.shape
    lam_y = 2.0 * (np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) - 1.0)
    lam_x = 2.0 * (np.cos(np.pi * np.arange(1, m + 1) / (m + 1)) - 1.0)

    return idstn(dstn(f, type=1) / (lam_y[:, None] + lam_x[None, :]), type=1)


def rel(a, b):
    """||a - b|| / ||b||  -- same helper as poisson_check.rel."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def autocorr(a: np.ndarray) -> float:
    """Lag-1 correlation along x, the same statistic quoted for c in HANDOFF."""
    return float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])


pairs: list[Pair] = [p for p in pairs_from_index() if p.both_converged and p.re >= 0.0]

print(f"{len(pairs)} converged rotational pairs\n")
print(
    f"{'grid':>6} {'n':>3} {'ac(c)':>8} {'ac(dzet)':>11} {'|dzet|/|r_sp|':>14} "
    f"{'K':>12} {'solve_full':>11}"
)

rows = {}
for p in sorted(pairs, key=lambda q: (q.grid_nx, q.re)):
    _sp, _dp, c = p.load()
    zs, zd = p.load_zet()
    r = p.load_r_sp()
    d = zd - zs
    rows.setdefault(p.grid_nx, []).append(
        (
            autocorr(c),
            autocorr(d),
            float(np.linalg.norm(d) / np.linalg.norm(r)),
            float(np.linalg.norm(poisson_dirichlet(d)) / np.linalg.norm(c)),
            rel(poisson_dirichlet(d - r), c),
        )
    )

for g in sorted(rows):
    v = np.array(rows[g])
    ac_c, ac_d, balance, K, solve_full = v.mean(0)
    print(
        f"{g:>6} {len(v):>3} {ac_c:>8.4f} {ac_d:>11.4f} {balance:>14.4e} "
        f"{K:>12.4e} {solve_full:>11.4f}"
    )

print(
    "\nEach row is one grid, averaged over the Re values at that grid; n is how many.\n"
    "\nac(c)         lag-1 autocorrelation of the correction, the CURRENT target. The\n"
    "              reference scale, and the same statistic and definition r_sp_content.py\n"
    "              prints -- imported from it, not re-typed, so the tables are comparable.\n"
    "ac(dzet)      the same for the PROPOSED target. This is the go/no-go. Materially\n"
    "              below ac(c) at the large grids = dzet is local, a small receptive field\n"
    "              can learn it, and the global mode comes from the exact solve instead.\n"
    "              Also ~ +1.0 = the new target is as global as the old one, no upside.\n"
    "|dzet|/|r_sp| which of the two source terms dominates lap(c) = dzet - r_sp. Printed\n"
    "              per-pair by poisson_check.py as `dzet/r_sp`; averaged over Re here.\n"
    "K             ||solve(dzet)|| / ||c||, the amplification through inv-lap, up to\n"
    "              (N/pi)^2. Sets how accurate a dzet prediction must be to be worth the\n"
    "              solve -- the error bar on dzet arrives at psi multiplied by roughly K.\n"
    "solve_full    ||solve(dzet - r_sp) - c|| / ||c||, the CEILING: the error left when\n"
    "              dzet is exact. Discretisation and halo handling only. If this is not\n"
    "              small the reformulation cannot work however good the model gets.\n"
    "\nK and solve_full are two separate solves per pair, so this costs one DST more than\n"
    "poisson_check.py does. Both use the interior-only fields; c's halo is zero to ~1e-7\n"
    "relative because psi_sp and psi_dp get the same boundary formula (poisson_check.py).\n"
)
