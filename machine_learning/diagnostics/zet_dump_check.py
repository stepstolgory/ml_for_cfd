"""Verify the zeta dump: is zet real, and what sign convention relates it to lap(psi)?

    ../../.venv/bin/python zet_dump_check.py --dir <outdir> --nrun 7

Run against the output of a solver run with -nsnap, e.g. the 32^2 smoke test. Answers
three things that the ML side needs before it can use the new files:

  1. Is zet_<nrun>.dat actually populated, or all zeros?
  2. Does the fixed point satisfy lap(psi) = +zet or lap(psi) = -zet? The residual is
     r_sp = lap(psi_sp) - zet_sp only under one of those, and getting the sign wrong
     would make r_sp roughly TWICE the true value rather than nearly zero -- an error
     that would look like a modelling result rather than a bug.
  3. Do the snapshots actually span a range of residual magnitude? That is the entire
     justification for dumping them.
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np

import _paths  # noqa: F401  -- sets sys.path
from plotter import load_psi  # noqa: E402


def laplacian(a):
    """5-point stencil on the interior, matching the solver's Jacobi step."""
    return (a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]
            - 4.0 * a[1:-1, 1:-1])


def rel(a, b):
    den = np.sqrt((b ** 2).sum())
    return float(np.sqrt(((a - b) ** 2).sum()) / den) if den > 0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="Solver output directory.")
    ap.add_argument("--nrun", type=int, default=7)
    args = ap.parse_args(argv)

    psi_p = os.path.join(args.dir, f"psi_{args.nrun}.dat")
    zet_p = os.path.join(args.dir, f"zet_{args.nrun}.dat")
    for p in (psi_p, zet_p):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")

    psi, zet = load_psi(psi_p), load_psi(zet_p)
    print(f"psi {psi.shape}   zet {zet.shape}\n")

    print("=" * 70)
    print("1. IS ZET POPULATED?")
    print("=" * 70)
    print(f"  rms(zet)  = {np.sqrt((zet ** 2).mean()):.6e}")
    print(f"  min/max   = {zet.min():+.6e} / {zet.max():+.6e}")
    print(f"  nonzero   = {int((zet != 0).sum())} of {zet.size}")
    if np.all(zet == 0):
        raise SystemExit("  zet is identically zero -- either irrotational, or the dump "
                         "is writing the wrong array.")

    print()
    print("=" * 70)
    print("2. SIGN CONVENTION AT THE FIXED POINT")
    print("=" * 70)
    lap = laplacian(psi)
    zi = zet[1:-1, 1:-1]
    r_minus = rel(lap, zi)        # ||lap - zet|| / ||zet||   -> small if lap = +zet
    r_plus = rel(lap, -zi)        # ||lap + zet|| / ||zet||   -> small if lap = -zet
    print(f"  ||lap(psi) - zet|| / ||zet||  = {r_minus:.6e}")
    print(f"  ||lap(psi) + zet|| / ||zet||  = {r_plus:.6e}")
    print()
    if r_minus < r_plus:
        print("  -> The convention is  lap(psi) = +zet.")
        print("     So the PDE residual is  r_sp = lap(psi_sp) - zet_sp.")
        sign = +1.0
    else:
        print("  -> The convention is  lap(psi) = -zet.")
        print("     So the PDE residual is  r_sp = lap(psi_sp) + zet_sp.")
        sign = -1.0
    resid = lap - sign * zi
    print(f"     residual at the fixed point: rms {np.sqrt((resid ** 2).mean()):.6e}, "
          f"relative {rel(lap, sign * zi):.3e}")
    print()
    print("  The relative figure should be small but NOT zero -- it is the discrete")
    print("  equation's own convergence residual, which is the quantity the correction")
    print("  is a Poisson solve of.")

    print()
    print("=" * 70)
    print("3. DO THE SNAPSHOTS SPAN A RANGE OF RESIDUAL?")
    print("=" * 70)
    snaps = sorted(glob.glob(os.path.join(args.dir, f"psi_{args.nrun}_s*.dat")))
    if not snaps:
        print("  none found (run with -nsnap N)")
        return 0

    idx = os.path.join(args.dir, f"snapshots_{args.nrun}.txt")
    logged = {}
    if os.path.exists(idx):
        for ln in open(idx):
            if ln.startswith("#"):
                continue
            k, it, err = ln.split()
            logged[int(k)] = (int(it), float(err))

    print(f"  {'snap':>5} {'iter':>7} {'logged error':>14} {'rms r_sp':>12} "
          f"{'||c|| vs converged':>20}")
    for p in snaps:
        k = int(re.search(r"_s(\d+)\.dat$", p).group(1))
        ps = load_psi(p)
        zp = os.path.join(args.dir, f"zet_{args.nrun}_s{k:02d}.dat")
        r = laplacian(ps) - sign * load_psi(zp)[1:-1, 1:-1] if os.path.exists(zp) \
            else laplacian(ps)
        it, err = logged.get(k, (0, float("nan")))
        print(f"  {k:>5} {it:>7} {err:>14.4e} {np.sqrt((r ** 2).mean()):>12.4e} "
              f"{rel(ps, psi):>20.4e}")

    print()
    print("  rms r_sp should fall monotonically -- that is the source term of the Poisson")
    print("  problem shrinking as the run converges. A wide spread here is the point of")
    print("  the snapshots: the same operator sampled across orders of magnitude of")
    print("  source amplitude, rather than only at the converged end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
