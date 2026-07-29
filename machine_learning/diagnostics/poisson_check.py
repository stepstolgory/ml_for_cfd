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
exactly laplacian(c) = -r_sp with no unknown terms -- which is why the test runs there.
No zet dump and no training are needed.

Three parts:
  1. laplacian(c) vs -r_sp                    -- is the identity satisfied pointwise?
  2. c on the boundary                        -- is the homogeneous Dirichlet claim true?
  3. solve laplacian(c_hat) = -r_sp, c_hat=0  -- does inverting it reproduce the field?

Part 3 is the one that matters: it is what an explicit-Poisson model would compute.

Halo handling. psi_<n>.dat stores only the interior 1:m,1:n, so laplacian(psi) at the
first ring needs the boundary values back. They are deterministic -- boundarypsi
(F-MPI/boundary_mpi.f90) builds them from integer geometry times v_infill -- so they are
reconstructed exactly here rather than approximated. c needs no such treatment: psi_sp and
psi_dp are given the SAME boundary values (same formula, differing only by the wp cast),
so c's halo is zero to ~1e-7 relative.
"""

import sys

import numpy as np
from scipy.fft import dstn, idstn

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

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
        padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2]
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


pairs = [p for p in pairs_from_index() if p.both_converged and p.re < 0]
print(f"{len(pairs)} irrotational (Re=-1) pairs\n")
print(f"{'grid':>6} {'||lap(c)+r||':>13} {'edge/interior':>14} {'solve rel err':>14} {'corr':>7}")

for p in sorted(pairs, key=lambda q: q.grid_nx):
    sp, dp, c = p.load()
    scale = p.grid_nx // MBASE

    r_sp = lap(psi_halo(sp, scale))          # zet = 0, so this IS the residual
    lap_c = lap(np.pad(c, 1))                # c's halo is 0 -- see the docstring

    # 1. the identity
    ident = rel(lap_c, -r_sp)

    # 2. is c actually ~0 at the wall? compare the outermost ring to the bulk
    ring = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    edge_ratio = float(np.abs(ring).mean() / np.abs(c).mean())

    # 3. the demonstration: invert the residual and see if c comes back
    c_hat = poisson_dirichlet(-r_sp)
    solve_err = rel(c_hat, c)
    corr = float(np.corrcoef(c_hat.ravel(), c.ravel())[0, 1])

    print(f"{p.grid_nx:>6} {ident:>13.3e} {edge_ratio:>14.3e} {solve_err:>14.4f} {corr:>7.4f}")

print(
    "\nident  ||laplacian(c) + r_sp|| / ||r_sp||  -- 0 means the identity is exact\n"
    "edge   mean|c| on the outer ring / mean|c|  -- small means homogeneous Dirichlet\n"
    "solve  ||c_hat - c|| / ||c||                -- what an explicit-Poisson model scores\n"
    "\nFor reference the trained ResNet's shape head scores 0.590 and the full model 0.821."
)
