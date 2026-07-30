"""Do the SP snapshots pair usefully with the single converged DP field?

The identity is exact at any convergence level:
    lap(psi_dp) = zet_dp
    lap(psi_sp) = zet_sp + r_sp
    subtract    -> lap(c) = (zet_dp - zet_sp) - r_sp,     c = psi_dp - psi_sp

so the question is not whether it holds but which TERM DOMINATES. At convergence r_sp is
the whole story and c is a Poisson solve of it. Far from convergence the vorticity
difference may take over, which would make an early snapshot a different sub-problem
rather than the same one at bigger amplitude.

This is the measurement that set -nsnap. Re-run it whenever that value is changed:

    python snap_target_check.py --sp-dir <dir> --sp-run <n> \\
                                --dp-dir <dir> --dp-run <n>

Both directories need psi_<n>.dat and zet_<n>.dat; the SP one also needs its
psi_<n>_sNN.dat / zet_<n>_sNN.dat snapshots and snapshots_<n>.txt.

The first version of this script hardcoded two scratch paths that no longer exist,
so the number it produced could not be rechecked -- exactly what diagnostics/
exists to prevent. Fixed 2026-07-30.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "scripts"))
from plotter import load_psi

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--sp-dir", required=True, help="directory of the reduced-precision run")
ap.add_argument("--sp-run", type=int, required=True, help="its run number")
ap.add_argument("--dp-dir", required=True, help="directory of the matched double run")
ap.add_argument("--dp-run", type=int, required=True, help="its run number")
cli = ap.parse_args()

DP, SP = cli.dp_dir, cli.sp_dir
NDP, NSP = cli.dp_run, cli.sp_run


def lap(a):
    return (a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]
            - 4.0 * a[1:-1, 1:-1])


def n2(a):
    return float(np.sqrt((np.asarray(a) ** 2).sum()))


psi_dp = load_psi(os.path.join(DP, f"psi_{NDP}.dat"))
zet_dp = load_psi(os.path.join(DP, f"zet_{NDP}.dat"))
psi_sp = load_psi(os.path.join(SP, f"psi_{NSP}.dat"))
zet_sp = load_psi(os.path.join(SP, f"zet_{NSP}.dat"))

logged = {}
for ln in open(os.path.join(SP, f"snapshots_{NSP}.txt")):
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
snap_files = sorted(glob.glob(os.path.join(SP, f"psi_{NSP}_s*.dat")))
for p in snap_files + [os.path.join(SP, f"psi_{NSP}.dat")]:
    m = re.search(r"_s(\d+)\.dat$", p)
    k = int(m.group(1)) if m else 99
    ps = load_psi(p)
    zs = load_psi(os.path.join(SP, f"zet_{NSP}_s{k:02d}.dat")) if m else zet_sp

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
# Split adaptively rather than at the hardcoded 1-3 / 7-9 of the original nsnap=9
# run, so this still reads correctly at whatever -nsnap the sweep actually used.
snaps = sorted((r for r in rows if r[0] != 99), key=lambda r: r[0])
if snaps:
    half = max(1, len(snaps) // 2)
    early, late = snaps[:half], snaps[half:]
    print(f"  early snapshots ({early[0][0]}-{early[-1][0]}): vort/resid "
          f"{min(r[1] for r in early):.2f} to {max(r[1] for r in early):.2f}")
    print(f"  late  snapshots ({late[0][0]}-{late[-1][0]}): vort/resid "
          f"{min(r[1] for r in late):.2f} to {max(r[1] for r in late):.2f}")
    print()
    # The number that sets -nsnap: how many snapshots are within a factor of 3 of
    # the converged balance, i.e. actually sample the deployment regime.
    near = [r for r in snaps if r[1] <= 3.0 * conv[1]]
    print(f"  {len(near)} of {len(snaps)} snapshot(s) sit within 3x the converged")
    print(f"  vort/resid ratio: {[r[0] for r in near]}")
    print(f"  Those are the deployment-regime ones. -nsnap should be set so that")
    print(f"  most of the ladder lands there -- see scripts/submit_archer2.slurm.")
print()
print("  If the ratio at the late snapshots is close to the converged one, those")
print("  snapshots are the same problem at a larger amplitude and are safe augmentation.")
print("  Where the ratio is far larger, the vorticity difference dominates and that")
print("  snapshot is a DIFFERENT sub-problem -- useful only if the model is told which")
print("  regime it is in, which is what the recorded error is for.")
