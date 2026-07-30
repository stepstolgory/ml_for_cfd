"""Do the SP snapshots pair usefully with the single converged DP field?

Uses the 32^2 Re=2 matched pair just generated:
    DP converged  ->  /home/smikoyan/.cache/claude_scratch/snaptest
    SP + 9 snaps  ->  /home/smikoyan/.cache/claude_scratch/sp32

The identity is exact at any convergence level:
    lap(psi_dp) = zet_dp
    lap(psi_sp) = zet_sp + r_sp
    subtract    -> lap(c) = (zet_dp - zet_sp) - r_sp,     c = psi_dp - psi_sp

so the question is not whether it holds but which TERM DOMINATES. At convergence r_sp is
the whole story and c is a Poisson solve of it. Far from convergence the vorticity
difference may take over, which would make an early snapshot a different sub-problem
rather than the same one at bigger amplitude.
"""

import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/home/smikoyan/summer_internship/scripts")
from plotter import load_psi

DP = "/home/smikoyan/.cache/claude_scratch/snaptest"
SP = "/home/smikoyan/.cache/claude_scratch/sp32"


def lap(a):
    return (a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]
            - 4.0 * a[1:-1, 1:-1])


def n2(a):
    return float(np.sqrt((np.asarray(a) ** 2).sum()))


psi_dp = load_psi(os.path.join(DP, "psi_7.dat"))
zet_dp = load_psi(os.path.join(DP, "zet_7.dat"))
psi_sp = load_psi(os.path.join(SP, "psi_7.dat"))
zet_sp = load_psi(os.path.join(SP, "zet_7.dat"))

logged = {}
for ln in open(os.path.join(SP, "snapshots_7.txt")):
    if not ln.startswith("#"):
        k, it, err = ln.split()
        logged[int(k)] = (int(it), float(err))

print("=" * 84)
print("Every snapshot pairs with the SAME converged DP field. Target = psi_dp - psi_sp^(k).")
print("=" * 84)
print(f"  {'snap':>5} {'iter':>6} {'|c|/|psi_dp|':>13} {'|r_sp|':>11} "
       f"{'|zet_dp-zet_sp|':>16} {'vort/resid':>11}  regime")
print("  " + "-" * 80)

rows = []
for p in sorted(glob.glob(os.path.join(SP, "psi_7_s*.dat"))) + [os.path.join(SP, "psi_7.dat")]:
    m = re.search(r"_s(\d+)\.dat$", p)
    k = int(m.group(1)) if m else 99
    ps = load_psi(p)
    zs = load_psi(os.path.join(SP, f"zet_7_s{k:02d}.dat")) if m else zet_sp

    c = psi_dp - ps
    r_sp = lap(ps) - zs[1:-1, 1:-1]
    dzet = (zet_dp - zs)[1:-1, 1:-1]
    ratio = n2(dzet) / n2(r_sp) if n2(r_sp) > 0 else float("nan")
    it = logged.get(k, (0,))[0] if m else 0
    label = "converged (deployment)" if not m else (
        "vorticity-dominated" if ratio > 3 else
        "mixed" if ratio > 0.33 else "residual-dominated")
    print(f"  {('c' if not m else k):>5} {it:>6} {n2(c) / n2(psi_dp):>13.3e} "
          f"{n2(r_sp):>11.3e} {n2(dzet):>16.3e} {ratio:>11.2f}  {label}")
    rows.append((k, ratio, n2(c) / n2(psi_dp)))

print()
print("=" * 84)
print("READING IT")
print("=" * 84)
conv = [r for r in rows if r[0] == 99][0]
print(f"  The converged pair -- the deployment case -- has vort/resid = {conv[1]:.2f}")
print(f"  and a correction {conv[2]:.2e} of the field.")
print()
early = [r for r in rows if r[0] <= 3 and r[0] != 99]
late = [r for r in rows if 7 <= r[0] <= 9]
if early and late:
    print(f"  early snapshots (1-3): vort/resid {min(r[1] for r in early):.1f} to "
          f"{max(r[1] for r in early):.1f}")
    print(f"  late  snapshots (7-9): vort/resid {min(r[1] for r in late):.2f} to "
          f"{max(r[1] for r in late):.2f}")
print()
print("  If the ratio at the late snapshots is close to the converged one, those")
print("  snapshots are the same problem at a larger amplitude and are safe augmentation.")
print("  Where the ratio is far larger, the vorticity difference dominates and that")
print("  snapshot is a DIFFERENT sub-problem -- useful only if the model is told which")
print("  regime it is in, which is what the recorded error is for.")
