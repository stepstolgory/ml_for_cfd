"""Does the correction satisfy a Poisson equation with the SP residual as its source?

This is the gating check for the whole "feed the PDE residual as an input" plan. If it
holds, the correction is the inverse Laplacian of a locally computable field, which
explains the measured autocorrelation ~1.0 and the 257-pixel receptive field requirement,
and makes the amplitude computable rather than guessed.

The solver's fixed point (F-MPI/jacobi_mpi.f90:25-27) is

    psi_new = 0.25*(4-neighbour sum - zet)   =>   laplacian(psi) = zet   at convergence

so with r_sp = laplacian(psi_sp) - zet_sp (the SP field's PDE residual, zero only at true
convergence), and c = psi_dp - psi_sp,

    laplacian(c) = (zet_dp - zet_sp) - r_sp

For IRROTATIONAL runs (Re = -1) zet is identically zero in both precisions, so this is
exactly laplacian(c) = -r_sp with no unknown terms -- which is why the test originally
ran only there. No zet dump and no training are needed.

EXTENDED 2026-07-30 to Re >= 0. The solver now dumps zet_<run>.dat for rotational runs,
so every term is measurable and the script runs across all 17 Reynolds values. That is
the point: the irrotational result (an explicit solve scoring 1e-4 against the ResNet's
0.821) is worth little if it does not survive the vorticity term. Set POISSON_ALL_RE=0
to restrict to Re = -1 and reproduce the original numbers.

The split that matters is what is available AT INFERENCE. r_sp = lap(psi_sp) - zet_sp
comes from the reduced-precision run alone, so a deployed model may use it. The term
(zet_dp - zet_sp) requires the double-precision run -- the very thing being predicted --
so it may not. The script therefore solves the Poisson problem BOTH ways and reports
them side by side; only the r_sp-only column is a candidate method.

Five parts:
  1. laplacian(c) vs (zet_dp - zet_sp) - r_sp  -- is the identity satisfied pointwise?
  2. ||zet_dp - zet_sp|| / ||r_sp||            -- which term dominates?
  3. c on the boundary                         -- is the homogeneous Dirichlet claim true?
  4. solve laplacian(c_hat) = -r_sp            -- what an inference-time model computes
  5. the same with the vorticity term restored -- a bound, and a halo cross-check

Part 4 is the one that matters. Part 5 exists to separate "the physics is wrong" from
"the missing term is what costs us": if 5 is tight and 4 is not, the gap IS the
vorticity difference and no amount of model capacity substitutes for it.

Halo handling. psi_<n>.dat stores only the interior 1:m,1:n, so laplacian(psi) at the
first ring needs the boundary values back. They are deterministic -- boundarypsi
(F-MPI/boundary_mpi.f90) builds them from integer geometry times v_infill -- so they are
reconstructed exactly here rather than approximated. c needs no such treatment: psi_sp and
psi_dp are given the SAME boundary values (same formula, differing only by the wp cast),
so c's halo is zero to ~1e-7 relative.
"""

import os
import sys

import numpy as np
from scipy.fft import dstn, idstn

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_snap4ws")

from data import pairs_from_index  # noqa: E402

# Base geometry, from dataset_converged/inputs.dat (identical for every run).
WRBASE, HBASE, WBBASE, BBASE, V_INFILL, MBASE = 5, 15, 5, 10, 1.0, 32


def psi_halo(field, scale):
    """Re-attach the Dirichlet boundary ring that the solver applied but did not write.

    Mirrors boundarypsi (F-MPI/boundary_mpi.f90): flux = v_infill*wr is carried along the
    floor past the inlet and up the right wall below the outlet, with linear ramps across
    each hole. Everything else is zero, as the arrays are zeroed at allocation.

    `field` is [y, x] with y increasing upward (load_psi's convention, matching the
    solver's j index), so row 0 of the padded array is the j=0 floor.
    """
    n, m = field.shape
    b, h = BBASE * scale, HBASE * scale
    wr, wb = WRBASE * scale, WBBASE * scale
    flux = V_INFILL * wr
    slope_r, slope_b = V_INFILL, V_INFILL * wr / wb

    out = np.zeros((n + 2, m + 2), dtype=np.float64)
    out[1:-1, 1:-1] = field

    # Floor, j = 0. Fortran i runs 1..m -> padded column index i.
    for i in range(b + 1, b + wb):
        out[0, i] = slope_b * (i - b)
    out[0, b + wb : m + 1] = flux

    # Right wall, i = m+1.
    out[1 : h + 1, m + 1] = flux
    for j in range(h + 1, h + wr):
        out[j, m + 1] = slope_r * (h + wr - j)
    return out


def lap(padded):
    """5-point Laplacian on the interior of a haloed array, h = 1 (solver units)."""
    return (
        padded[2:, 1:-1]
        + padded[:-2, 1:-1]
        + padded[1:-1, 2:]
        + padded[1:-1, :-2]
        - 4.0 * padded[1:-1, 1:-1]
    )


def poisson_dirichlet(f):
    """Solve the discrete laplacian(u) = f with u = 0 on the surrounding ring.

    Exact for the same 5-point stencil the solver relaxes: the eigenvectors of that
    operator under homogeneous Dirichlet BCs are products of sines, so a type-I DST
    diagonalises it and the solve is a transform, a divide, and a transform back.
    """
    n, m = f.shape
    lam_y = 2.0 * (np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) - 1.0)
    lam_x = 2.0 * (np.cos(np.pi * np.arange(1, m + 1) / (m + 1)) - 1.0)
    return idstn(dstn(f, type=1) / (lam_y[:, None] + lam_x[None, :]), type=1)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


ALL_RE = os.environ.get("POISSON_ALL_RE", "1") != "0"

pairs = [p for p in pairs_from_index() if p.both_converged]
if not ALL_RE:
    pairs = [p for p in pairs if p.re < 0]

# Rotational runs need the vorticity dump (2026-07-30 and later sweeps). Without it
# the source term cannot be formed at all, so say so per Re rather than silently
# falling back to zeros -- a zero zet on a rotational run is not an approximation,
# it is a different equation.
usable, missing = [], []
for p in pairs:
    if p.re < 0 or (p.single_zet and p.double_zet):
        usable.append(p)
    else:
        missing.append(p)

print(
    f"{len(usable)} usable pair(s)"
    + (
        f", {len(missing)} rotational pair(s) skipped for lack of a zet dump"
        if missing
        else ""
    )
)
if missing:
    res = sorted({float(p.re) for p in missing})
    print(f"  no vorticity at Re = {res}")
    print(
        "  Re-run the sweep with the 2026-07-30 solver, or set CFD_DATASET to one\n"
        "  that has zet_<run>.dat (e.g. dataset_snap4)."
    )
print()

print(
    f"{'grid':>6} {'re':>6} {'ident':>10} {'dzet/r_sp':>10} {'edge':>9} "
    f"{'solve r_sp':>11} {'solve full':>11} {'corr':>7}"
)

for p in sorted(usable, key=lambda q: (q.grid_nx, q.re)):
    sp, dp, c = p.load()
    scale = p.grid_nx // MBASE

    # zet lives on the interior only, and so does lap(psi_halo(...)), so no halo is
    # needed for the vorticity: the source term is only ever evaluated in the bulk.
    if p.re < 0:
        zet_sp = zet_dp = np.zeros_like(c)
    else:
        zet_sp, zet_dp = p.load_zet()

    r_sp = lap(psi_halo(sp, scale)) - zet_sp  # the SP field's PDE residual
    dzet = zet_dp - zet_sp  # NOT available at inference time
    lap_c = lap(np.pad(c, 1))  # c's halo is 0 -- see the docstring

    # 1. the identity, now with every term present rather than assumed zero
    ident = rel(lap_c, dzet - r_sp)

    # 2. which term dominates. Small => the correction IS a Poisson solve of r_sp,
    #    and r_sp is computable from the SP run alone.
    balance = float(np.linalg.norm(dzet) / (np.linalg.norm(r_sp) + 1e-300))

    # 3. is c actually ~0 at the wall? compare the outermost ring to the bulk
    ring = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    edge_ratio = float(np.abs(ring).mean() / np.abs(c).mean())

    # 4a. what an INFERENCE-TIME Poisson model could compute: r_sp only.
    c_hat = poisson_dirichlet(-r_sp)
    solve_rsp = rel(c_hat, c)
    corr = float(np.corrcoef(c_hat.ravel(), c.ravel())[0, 1])

    # 4b. the same solve with the vorticity difference put back. Needs the DP run,
    #     so it is an upper bound on 4a and a check on the halo handling, not a method.
    solve_full = rel(poisson_dirichlet(dzet - r_sp), c)

    print(
        f"{p.grid_nx:>6} {p.re:>6.2f} {ident:>10.3e} {balance:>10.3f} "
        f"{edge_ratio:>9.2e} {solve_rsp:>11.4f} {solve_full:>11.4f} {corr:>7.4f}"
    )

print(
    "\nident       ||lap(c) - [(zet_dp - zet_sp) - r_sp]|| / ||r_sp||  -- 0 = identity exact\n"
    "dzet/r_sp   ||zet_dp - zet_sp|| / ||r_sp||   -- <<1 means residual-dominated, i.e.\n"
    "            the correction is a Poisson solve of a quantity the SP run already has\n"
    "edge        mean|c| on the outer ring / mean|c|  -- small means homogeneous Dirichlet\n"
    "solve r_sp  ||c_hat - c|| / ||c|| inverting -r_sp ALONE. This is the number that\n"
    "            matters: r_sp needs only psi_sp and zet_sp, both available at inference.\n"
    "solve full  the same with (zet_dp - zet_sp) restored. Needs the DP run, so it is a\n"
    "            bound and a halo cross-check, NOT a method.\n"
    "\nOn dataset_spdpconv the irrotational rows give solve r_sp = 1e-4 at every grid,\n"
    "against 0.821 for the trained ResNet. The open question this script now answers is\n"
    "whether that survives to Re >= 0, where dzet/r_sp is no longer identically zero."
)
