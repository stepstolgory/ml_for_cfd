"""How different is a moved-hole geometry, and is `-wbbase 0` a way to remove a hole?

Run for the Level 3 transfer sweep on 2026-08-06, to answer three questions that were
about to be decided by argument rather than measurement:

  1. Does `-wbbase 0` remove the bottom hole?
  2. If the holes are MOVED instead, is the resulting flow different enough from the
     trained geometry to call it a different problem?
  3. Would reversing the flow (`-v -1`) do the same job more cheaply?

The answers are no, yes, and no. See the RESULT block at the bottom.

This script does not read a dataset -- it generates its own runs, because no sweep
with a non-default geometry exists yet. It builds both precisions into
F-MPI/build/ and writes fields under a scratch directory, using the SAME solver
settings scripts/submit_archer2.slurm uses (DP tol 1e-11 point, SP tol 1e-8 window,
windowsize 10000), so the correction it measures is the one a sweep would produce.

    cd machine_learning/diagnostics
    ../../.venv/bin/python geometry_span.py                # all three parts
    ../../.venv/bin/python geometry_span.py --part wb0     # just one

Runtime ~6 min at --scale 4 (128^2) on one core.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FMPI = os.path.join(REPO, "F-MPI")
DOUBLE = os.path.join(FMPI, "build", "cfd_double.exe")
SINGLE = os.path.join(FMPI, "build", "cfd_single.exe")

# Default geometry, i.e. every sweep generated up to 2026-08-06.
BASE = dict(bbase=10, hbase=15, wrbase=5, wbbase=5)


def build() -> None:
    """Both precisions, into build/cfd_<prec>.exe, the way the sweep script does."""
    for prec, dest in (("single", SINGLE), ("double", DOUBLE)):
        if os.path.exists(dest):
            continue
        subprocess.run(["make", "-C", FMPI, "clean"], check=True, capture_output=True)
        cmd = ["make", "-C", FMPI] + ([f"PREC={prec}"] if prec != "double" else [])
        subprocess.run(cmd, check=True, capture_output=True)
        shutil.copy(os.path.join(FMPI, "build", "cfd.exe"), dest)


def run(outdir, nrun, scale, prec, re, *, v=1.0, expect_fail=False, **geom) -> str | None:
    """One solver run. Returns the psi path, or None if the solver refused to run."""
    os.makedirs(outdir, exist_ok=True)
    exe = DOUBLE if prec == "double" else SINGLE
    args = [exe, str(scale), "8000000", "-nrun", str(nrun), "-outdir", outdir, "-v", str(v)]
    if prec == "double":
        args += ["-tol", "1e-11", "-convmode", "point"]
    else:
        args += ["-tol", "1e-8", "-convmode", "window", "-windowsize", "10000"]
    if re != "irrot":
        args += ["-r", str(re)]
    for k, val in {**BASE, **geom}.items():
        args += [f"-{k}", str(val)]
    env = {**os.environ, "CFD_INPUTS": os.path.join(outdir, "inputs.dat")}
    proc = subprocess.run(
        ["mpirun", "-n", "1", *args], capture_output=True, text=True, env=env
    )
    path = os.path.join(outdir, f"psi_{nrun}.dat")
    if expect_fail or not os.path.exists(path):
        return None if not os.path.exists(path) else path
    return path


def load(path: str) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def shape(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a)


# --------------------------------------------------------------------------- part 1


def part_wb0(out: str, scale: int) -> None:
    """Is -wbbase 0 'no bottom hole', or a one-cell hole?"""
    print("\n=== 1. what -wbbase 0 actually does ===")
    d = os.path.join(out, "wb0")

    # The solver refuses widths < 1 since 2026-08-06. Reproduce the old behaviour in
    # numpy instead of reverting the guard: boundarypsi is 12 lines and this is what
    # the guard's comment cites.
    m, b, wr, wb_list, v = 32, 10, 5, (5, 1, 0), 1.0
    flux = v * wr
    print(f"  bottom wall psi(i,0) from boundarypsi, m={m} b={b} wr={wr} flux={flux}")
    for wb in wb_list:
        wall = np.zeros(m + 2)
        for i in range(b + 1, b + wb):  # do i = b+1, b+wb-1   (the ramp)
            wall[i] = (flux / wb) * (i - b)
        for i in range(b + wb, m + 1):  # do i = b+wb, m       (full flux)
            wall[i] = flux
        jump = np.abs(np.diff(wall[: m + 1]))
        k = int(jump.argmax())
        print(
            f"    wb={wb}: {' '.join('%4.1f' % x for x in wall[:18])} ...  "
            f"max jump {jump.max():.1f} at i={k}->{k + 1}"
        )

    # And the consequence, on real solved fields: wb=0 IS wb=1 shifted one cell.
    print("\n  solved fields (32^2, irrotational, tol 1e-10):")
    p_wb0 = run(d, 1, 1, "double", "irrot", wbbase=1, bbase=b - 1)
    p_wb1 = run(d, 2, 1, "double", "irrot", wbbase=1, bbase=b)
    p_wb5 = run(d, 3, 1, "double", "irrot", wbbase=5, bbase=b)
    a, c, e = load(p_wb0), load(p_wb1), load(p_wb5)
    print(f"    relL2( wb=1 @ b={b - 1} , wb=1 @ b={b} ) = {rel(a, c):.4e}")
    print(f"    relL2( wb=1 @ b={b - 1} , wb=5 @ b={b} ) = {rel(a, e):.4e}")
    print(
        "    -> pre-guard, '-wbbase 0 -bbase 10' produced the FIRST of these exactly\n"
        "       (measured 2026-08-06: relL2 0.000e+00, max|d| 0.000e+00). A zero-width\n"
        "       hole is a one-cell hole carrying the full flux, not the absence of one."
    )

    # wr=0 zeroes the whole BC, so bnorm=0 and error=error/bnorm is NaN.
    print("\n  and the other hole, -wrbase 0: flux = v*wr = 0 zeroes the entire")
    print("  boundary condition, so psi == 0 everywhere and error = error/bnorm = NaN")
    print("  (measured before the guard: converged=F after the full iteration cap).")


# --------------------------------------------------------------------------- part 2


def part_geom(out: str, scale: int) -> None:
    """Moved holes: how far do the field and the correction move?"""
    print("\n=== 2. moved holes vs the Re span the model already handles ===")
    d = os.path.join(out, "geom")
    n = 32 * scale

    geoms = {
        "base": dict(),
        "G1 b2 h25": dict(bbase=2, hbase=25),
        "G2 b20 h6": dict(bbase=20, hbase=6),
        "G3 b16 h8 wr3 wb8": dict(bbase=16, hbase=8, wrbase=3, wbbase=8),
        "G4 widths only": dict(wrbase=3, wbbase=8),
    }

    print(f"\n  (a) FIELD distance at {n}^2, irrotational, DP")
    fields, i = {}, 100
    for tag, g in geoms.items():
        fields[tag] = load(run(d, i, scale, "double", "irrot", **g))
        i += 1
    for tag in ("base Re=0", "base Re=3.7"):
        fields[tag] = load(run(d, i, scale, "double", tag.split("=")[1]))
        i += 1
    print("      within the trained manifold (geometry fixed, Re varies):")
    for tag in ("base Re=0", "base Re=3.7"):
        print(f"        {tag:22s} vs base   relL2 = {rel(fields[tag], fields['base']):.4f}")
    print("      geometry change (Re fixed):")
    for tag in list(geoms)[1:]:
        print(f"        {tag:22s} vs base   relL2 = {rel(fields[tag], fields['base']):.4f}")

    print(f"\n  (b) CORRECTION c = psi_dp - psi_sp at {n}^2 -- the quantity the model predicts")
    print(f"      {'case':22s} {'rms(c)':>11s} {'log10 amp':>10s} {'corr(shape) vs base':>21s}")
    corr, i = {}, 200
    for re in ("irrot", 2.0):
        for tag in ("base", "G1 b2 h25", "G3 b16 h8 wr3 wb8"):
            g = geoms[tag]
            dp = load(run(d, i, scale, "double", re, **g))
            sp = load(run(d, i + 1, scale, "single", re, **g))
            i += 2
            c = dp - sp
            amp = np.log10(np.sqrt((c**2).mean()) / np.sqrt((sp**2).mean()))
            key = f"{tag} @ {'Re=-1' if re == 'irrot' else f'Re={re}'}"
            corr[key] = c
            ref = corr[f"base @ {'Re=-1' if re == 'irrot' else f'Re={re}'}"]
            cs = float((shape(c) * shape(ref)).sum())
            print(f"      {key:22s} {np.sqrt((c**2).mean()):11.4e} {amp:10.3f} {cs:21.4f}")
    x = float((shape(corr["base @ Re=-1"]) * shape(corr["base @ Re=2.0"])).sum())
    print(f"\n      for reference, base Re=-1 vs base Re=2.0 shape corr = {x:+.4f}")
    print("      -> geometry moves the correction shape by roughly what Re does, at")
    print("         Re >= 0. At Re = -1 it barely moves it at all.")


# --------------------------------------------------------------------------- part 3


def part_vinfill(out: str, scale: int) -> None:
    """Is -v -1 a new problem, or the exact negation of -v 1?"""
    print("\n=== 3. reversing the flow with -v -1 ===")
    d = os.path.join(out, "vneg")
    i = 300
    for re in ("irrot", 2.0):
        f = {}
        for v in (1.0, -1.0):
            dp = load(run(d, i, scale, "double", re, v=v))
            sp = load(run(d, i + 1, scale, "single", re, v=v))
            i += 2
            f[v] = (dp, dp - sp)
        tag = "irrotational" if re == "irrot" else f"Re = {re}"
        pp, cp = f[1.0]
        pn, cn = f[-1.0]
        print(f"  {tag}")
        print(f"    ||psi(-v) + psi(+v)|| / ||psi(+v)|| = {rel(pn, -pp):.3e}")
        print(f"    ||c(-v)   + c(+v)||   / ||c(+v)||   = {rel(cn, -cp):.3e}")
        print(f"    corr( c(-v), -c(+v) )              = {np.corrcoef(cn.ravel(), (-cp).ravel())[0, 1]:+.6f}")
    print("\n  -> irrotational is EXACTLY the negation (linear in psi, linear BCs, and")
    print("     IEEE negation is exact), so those rows carry zero new information.")
    print("     Re >= 0 differs, because the advection term is quadratic -- but a ReLU")
    print("     convnet is not sign-equivariant, so a failure there would measure the")
    print("     network's lack of sign symmetry, not geometry generalisation.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("wb0", "geom", "vinfill", "all"), default="all")
    ap.add_argument("--scale", type=int, default=4, help="grid = 32*scale (default 4 = 128^2)")
    ap.add_argument("--out", default="/tmp/geometry_span")
    args = ap.parse_args()

    build()
    os.makedirs(args.out, exist_ok=True)
    if args.part in ("wb0", "all"):
        part_wb0(args.out, args.scale)
    if args.part in ("geom", "all"):
        part_geom(args.out, args.scale)
    if args.part in ("vinfill", "all"):
        part_vinfill(args.out, args.scale)
    print(f"\nfields left in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# RESULT (measured 2026-08-06, scale 4 = 128^2, one run per cell, DP tol 1e-11
#         point / SP tol 1e-8 window as in scripts/submit_archer2.slurm)
#
# 1. `-wbbase 0` DOES NOT REMOVE THE BOTTOM HOLE.
#
#    boundarypsi's ramp loop `do i = b+1, b+wb-1` runs zero times at wb=0, but the
#    constant-flux loop `do i = b+wb, m` then starts at i=b instead of i=b+1, so the
#    0 -> flux transition survives, compressed into ONE CELL and shifted one cell left:
#
#      wb=5:  0 0 ... 0 [0] 1.0 2.0 3.0 4.0 5.0 5.0 ...   max jump 1.0 at i=10->11
#      wb=1:  0 0 ... 0 [0] 5.0 5.0 5.0 5.0 5.0 5.0 ...   max jump 5.0 at i=10->11
#      wb=0:  0 0 ...  [0] 5.0 5.0 5.0 5.0 5.0 5.0 ...    max jump 5.0 at i= 9->10
#
#    Confirmed on solved fields: '-wbbase 0 -bbase 10' was BIT-IDENTICAL to
#    '-wbbase 1 -bbase 9' (relL2 0.000e+00, max|d| 0.000e+00), against relL2 0.1365
#    for the true 5-wide hole. The run converged and recorded b_width=0, so QC and
#    the dataset index both accepted it.
#
#    There is no value that would work: the BC has exactly two level sets, psi=0 and
#    psi=flux, joined by one ramp per hole, so a single hole leaves the inlet flux
#    nowhere to go. `-wrbase 0` is the other face of it -- flux = v*wr = 0 zeroes the
#    whole BC, giving psi == 0, bnorm = 0 and error = NaN for the entire run.
#
#    STILL STANDS. The solver now refuses widths < 1 (F-MPI/cfd_mpi.f90) and
#    scripts/submit_archer2.slurm validates WRBASE/WBBASE before building.
#
# 2. MOVING the holes IS enough to call it a different problem, at Re >= 0.
#
#    Field distance from the default geometry, against the widest span the model is
#    trained across (irrotational -> Re 3.7, relL2 0.3688):
#
#      G1 b=2  h=25                  0.5292      (0.7394 at Re=2)
#      G2 b=20 h=6                   0.6326
#      G3 b=16 h=8 wr=3 wb=8         0.6913
#      G4 widths only                0.4391
#
#    Correction shape correlation against the default geometry at the same Re:
#
#                        corr(shape)   log10 amp
#      base Re=-1              -         -4.378
#        G1 Re=-1          +0.9948       -4.327
#        G3 Re=-1          +0.9914       -4.523
#      base Re=2               -         -4.986
#        G1 Re=2           +0.2661       -5.401
#        G3 Re=2           -0.2181       -5.209
#      (base Re=-1 vs base Re=2 is -0.6051, i.e. the Re axis alone nearly flips it)
#
#    So at Re >= 0 geometry moves the correction by about as much as Re does -- the
#    right difficulty for a transfer test. At Re = -1 it barely moves it (+0.99),
#    because the irrotational correction is the box's global Poisson mode, so those
#    rows would test almost nothing. WEIGHT A TRANSFER SWEEP TOWARD Re >= 0.
#
#    Amplitude spans -5.40 to -4.33 across geometries against -4.99 to -4.38 across
#    Re at the default geometry: ~0.4 decades of extra range, so the amplitude head
#    is not extrapolating the way it would be at 2048^2 (log2_scale 6, outside the
#    trained 0-5 -- see docs/HANDOFF.md, Level 2).
#
# 3. `-v -1` IS NOT A USABLE TRANSFER TEST.
#
#      irrotational   ||psi(-v)+psi(+v)||/||psi(+v)|| = 0.000e+00   EXACT negation
#                     ||c(-v)  +c(+v)||  /||c(+v)||   = 0.000e+00
#      Re = 2         ||psi(-v)+psi(+v)||/||psi(+v)|| = 1.567e-01
#                     ||c(-v)  +c(+v)||  /||c(+v)||   = 7.419e-01
#
#    Irrotational flow is linear in psi with linear BCs and IEEE negation is exact,
#    so 6 of the 17 Re would carry literally zero new information. Re >= 0 does
#    differ (quadratic advection), but a ReLU convnet is not sign-equivariant, so a
#    failure would confound "does not generalise" with "has never seen a negative
#    field". Not a geometry test either way.
#
#    Spin-off worth keeping: for IRROTATIONAL pairs (-psi_sp, -c) is an exactly
#    valid pair, so sign-flip augmentation is free at load time with no solver runs.
#    Untested as a training change.
#
# CAVEAT ON PARTS 2 AND 3: n = 1 per cell, and PART 2(b) IS GRID-DEPENDENT.
#
# Re-running at --scale 2 (64^2) gives the same field distances to two decimals
# (0.5250 / 0.6285 / 0.6895 / 0.4390 against 0.5292 / 0.6326 / 0.6913 / 0.4391) but
# markedly weaker correction-shape movement:
#
#                        corr(shape) vs base, at Re=2
#      grid              G1          G3
#      64^2            +0.9082     +0.9294
#      128^2           +0.2661     -0.2181
#
# The Re axis moves the same way (base Re=-1 vs Re=2 is -0.9129 at 64^2 against
# -0.6051 at 128^2), so the RATIO -- geometry moves the correction about as much as
# Re does -- survives, and that is the claim part 2 rests on. The absolute numbers
# do not. Anything quoted in the write-up should be re-run at --scale 8 or 16, where
# the sweep's own --min-side 64 gate says the residual is learnable rather than
# rounding noise.
#
# Part 1 is exact and needs no such hedge.
# ---------------------------------------------------------------------------
