#!/usr/bin/env python3
"""Verify the torch DST Poisson solve in machine_learning/poisson.py.

poisson.py inverts the same 5-point Laplacian the solver relaxes, with u = 0 on the
surrounding ring, so that the §2b reconstruction lap(c) = dzet - r_sp can be done
EXACTLY at inference rather than learned. Everything downstream of that step is
worthless if the solve is subtly wrong, and every way it can be wrong is silent: the
shapes are right, the fields look plausible, and only the numbers are off.

The seven things that can go wrong without raising:

  1. the transform's SIGN. The odd extension makes the FFT purely imaginary, so the
     coefficient is -imag(Z); a missing minus flips every mode and still round-trips
     through the involution.
  2. the transform's OFFSET. Z[0] is the DC bin of the extended buffer and carries no
     mode, so the slice is 1:n+1. Taking 0:n shifts every mode by one.
  3. an AXIS MIX-UP. lambda_y belongs to dim -2 and lambda_x to dim -1. On a square
     field the two are identical and the bug is invisible, so nothing here is square.
  4. the EIGENVALUE being read as a field. lam_y[:, None] + lam_x[None, :] is indexed
     by MODE NUMBER and is the divisor in transform space. It is not a spatial field,
     and multiplying it against one produces a source that is not an eigenvector.
  5. float32 creeping in. The divide spans ~4e5 of dynamic range at 1024^2, so single
     precision destroys the low modes that carry essentially all of c.
  6. a BATCH-DIMENSION indexing bug in the transpose/flip construction, which changes
     answers only when N > 1.
  7. the PHYSICS conventions disagreeing -- halo, stencil, and the sign of
     lap(psi) = +zet -- which no synthetic test can see.

Checks 1-4, 6 and 7 are synthetic and run in under a second. Check 5 is the only one
that touches the dataset, and it is the one that would catch a solver that is
internally consistent but disagrees with the fields it will be used on.

Run from anywhere:
    ../../../.venv/bin/python test_poisson.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
from scipy.fft import dstn, idstn

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(ML_DIR)
sys.path.insert(0, ML_DIR)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
# _paths lives in diagnostics/, one level up from this file, and section [5] needs it
# to reach the dataset without hardcoding a path.
sys.path.insert(0, os.path.join(ML_DIR, "diagnostics"))

# Non-square on purpose: a square field hides an axis mix-up (failure 3).
H, W = 6, 10

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(
        f"    {'PASS' if ok else 'FAIL'} {label}" + (f"    [{detail}]" if detail else "")
    )
    if not ok:
        failures.append(label)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def eig(n: int) -> np.ndarray:
    """The 1-D eigenvalue vector, in numpy, independent of poisson._eigenvalues.

    Deliberately a second implementation: sharing one would let a wrong formula agree
    with itself on both sides of every comparison below.
    """
    return 2.0 * (np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) - 1.0)


def scipy_reference(f: np.ndarray) -> np.ndarray:
    """The 3-line reference solve, written HERE rather than imported.

    poisson_check.py has the same body, but importing that module executes its body --
    including a use_dataset call that would override section [5]'s dataset choice.
    """
    n, m = f.shape
    lam_y, lam_x = eig(n), eig(m)
    return idstn(dstn(f, type=1) / (lam_y[:, None] + lam_x[None, :]), type=1)


def lap5_np(u: np.ndarray) -> np.ndarray:
    """5-point Laplacian with a zero ring, h = 1. The operator poisson.py inverts."""
    pad = np.zeros((u.shape[0] + 2, u.shape[1] + 2))
    pad[1:-1, 1:-1] = u
    return (
        pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        - 4.0 * pad[1:-1, 1:-1]
    )


def main() -> int:
    from poisson import dst2, poisson_dirichlet

    torch.manual_seed(0)
    x = torch.randn(2, 1, H, W, dtype=torch.float64)

    # ------------------------------------------------------------ 1. involution
    print("\n[1] dst2 is its own inverse up to 4(H+1)(W+1)")
    const = 4.0 * (H + 1) * (W + 1)
    err = rel(dst2(dst2(x)), const * x)
    check(err < 1e-12, f"dst2(dst2(x)) == {const:g} * x", f"rel {err:.2e}")

    # --------------------------------------------------------- 2. against scipy
    print("\n[2] dst2 matches scipy.fft.dstn(type=1) -- the check on sign and offset")
    # axes is explicit: a bare dstn on a 4-D array would transform the batch too.
    ref = torch.from_numpy(dstn(x.numpy(), type=1, axes=(-2, -1)))
    err = rel(dst2(x), ref)
    check(err < 1e-12, "dst2 == dstn(type=1) on a non-square batched field",
          f"rel {err:.2e}")

    # ------------------------------------------------ 3. against the reference solve
    print("\n[3] poisson_dirichlet matches the 3-line scipy solve")
    f = torch.randn(1, 1, H, W, dtype=torch.float64)
    got = poisson_dirichlet(f)[0, 0]
    want = torch.from_numpy(scipy_reference(f[0, 0].numpy()))
    err = rel(got, want)
    check(err < 1e-10, "solve == idstn(dstn(f)/lam)", f"rel {err:.2e}")

    # ------------------------------------------------- 4. analytic eigenvectors
    print("\n[4] analytic eigenvectors, two modes")
    i = np.arange(1, H + 1)[:, None]
    j = np.arange(1, W + 1)[None, :]
    for k, l in ((1, 1), (3, 2)):
        u = np.sin(np.pi * k * i / (H + 1)) * np.sin(np.pi * l * j / (W + 1))
        # A SCALAR, not lam_y[:, None] + lam_x[None, :]. The matrix form is the
        # mode-space divisor; using it here gives an error of ~14 against a CORRECT
        # solver, and an afternoon debugging code that was right all along.
        ev = float(eig(H)[k - 1] + eig(W)[l - 1])

        # Assert the eigenvalue relation itself first. This is what separates "my
        # transform is wrong" from "my eigenvalue formula is wrong" -- otherwise the
        # two produce the same red line.
        stencil = float(np.abs(lap5_np(u) - ev * u).max())
        check(stencil < 1e-12, f"mode ({k},{l}): lap5(u) == {ev:.6f} * u",
              f"max {stencil:.2e}")

        src = torch.from_numpy(ev * u).view(1, 1, H, W)
        err = rel(poisson_dirichlet(src)[0, 0], torch.from_numpy(u))
        check(err < 1e-12, f"mode ({k},{l}): solve recovers u", f"rel {err:.2e}")

    # ------------------------------------------------------- 5. real physics
    print("\n[5] a real 512^2 pair: halo, stencil and the sign of lap(psi) = +zet")
    import _paths

    _paths.use_dataset("dataset_snap8")
    from data import pairs_from_index

    p = next(
        (
            q
            for q in pairs_from_index()
            if q.both_converged and q.re >= 0 and q.grid_nx == 512
        ),
        None,
    )
    if p is None:
        check(False, "a converged rotational 512^2 pair exists in the sweep")
    else:
        _sp, _dp, c = p.load()
        zs, zd = p.load_zet()
        r = p.load_r_sp()
        src = torch.from_numpy(np.ascontiguousarray((zd - zs) - r, dtype=np.float64))
        c_hat = poisson_dirichlet(src.view(1, 1, *c.shape))[0, 0]
        err = rel(c_hat, torch.from_numpy(np.ascontiguousarray(c, dtype=np.float64)))
        # This is solve_full. It should reproduce the 512^2 row of dzet_content.py --
        # the cheapest cross-check of the torch path against the numpy one.
        check(err < 5e-3, f"solve(dzet - r_sp) reproduces c at re={p.re:g}",
              f"rel {err:.2e}, cf. dzet_content solve_full @ 512")

    # ---------------------------------------------------------- 6. batching
    print("\n[6] a batch solves the same as its samples do alone")
    b = torch.randn(3, 1, H, W, dtype=torch.float64)
    batched = poisson_dirichlet(b)
    for n in range(b.shape[0]):
        err = rel(batched[n], poisson_dirichlet(b[n : n + 1])[0])
        check(err < 1e-12, f"sample {n} matches its solo solve", f"rel {err:.2e}")

    # ------------------------------------------------------------- 7. dtype
    print("\n[7] the input contract is enforced, not assumed")
    check(poisson_dirichlet(f).dtype == torch.float64, "float64 in -> float64 out")
    try:
        poisson_dirichlet(f.float())
        check(False, "float32 raises rather than being silently upcast")
    except TypeError as e:
        check("float32" in str(e),
              "float32 raises rather than being silently upcast", str(e)[:60])
    try:
        poisson_dirichlet(f[0, 0])
        check(False, "a bare [H, W] field raises rather than transforming the wrong axes")
    except ValueError as e:
        check(True, "a bare [H, W] field raises rather than transforming the wrong axes",
              str(e)[:60])

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for lbl in failures:
            print(f"  - {lbl}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
