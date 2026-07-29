"""Parity of the new load_psi against a correctly-rounded reference.

The first pass compared new-vs-pandas and flagged 1 ulp differences. That used the
wrong reference: Python's float() is correctly rounded by definition, and it is the
PANDAS parser that disagrees with it. So compare both against float() instead.
"""

import glob
import os
import sys
import time

# Repo-relative: this file is <repo>/machine_learning/diagnostics/tests/.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np
import pandas as pd
from plotter import load_psi

DATA = os.path.join(REPO, "data/datasets", os.environ.get("CFD_DATASET", "dataset_spdpconv"))


def truth(path):
    """Correctly-rounded reference: CPython's own strtod, one value at a time."""
    with open(path) as fh:
        lines = [ln.split("#", 1)[0] for ln in fh]
    return np.array(
        [[float(v) for v in ln.replace(",", " ").split()] for ln in lines if ln.strip()]
    )


def old_pandas(path):
    frame = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python", comment="#")
    return frame.dropna(axis=1, how="all").dropna(axis=0, how="all").to_numpy(float)


by_bucket = {}
for f in sorted(glob.glob(os.path.join(DATA, "re_*", "*", "psi_*.dat"))):
    by_bucket.setdefault(os.path.getsize(f) // 100000, []).append(f)
files = [f for b in sorted(by_bucket) for f in by_bucket[b][:3]]

print(f"{len(files)} files, compared against Python float()\n")
print(f"  {'shape':>12}  {'new==float()':>12}  {'pandas==float()':>16}  "
      f"{'t_pandas':>9} {'t_new':>7}")
print("  " + "-" * 68)

new_ok = pd_ok = 0
t_old = t_new = 0.0
for f in files:
    ref = truth(f)

    t0 = time.perf_counter(); a = load_psi(f);   t_new += time.perf_counter() - t0
    t0 = time.perf_counter(); b = old_pandas(f); t_old += time.perf_counter() - t0

    n_ok, p_ok = np.array_equal(ref, a), np.array_equal(ref, b)
    new_ok += n_ok
    pd_ok += p_ok
    print(f"  {str(ref.shape):>12}  {str(n_ok):>12}  {str(p_ok):>16}")

print("  " + "-" * 68)
print(f"  new numpy load_psi matches float() on {new_ok}/{len(files)} files")
print(f"  old pandas load_psi matches float() on {pd_ok}/{len(files)} files")
print(f"  total parse time: pandas {t_old:.2f}s -> numpy {t_new:.2f}s "
      f"({t_old / max(t_new, 1e-9):.1f}x faster)")
print()
if new_ok == len(files):
    print("PASS - the new parser is exact; where it differs from the old output, the")
    print("       old pandas result was the one that was 1 ulp wrong.")
    sys.exit(0)
print("FAIL")
sys.exit(1)
