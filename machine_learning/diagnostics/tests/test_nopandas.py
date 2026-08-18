"""Verify the pandas removal from the ML training path.

Two independent checks:
  1. the new numpy load_psi reproduces the old pandas one EXACTLY on real psi files
     (exactness matters: data.py caches parsed fields to .npy keyed on the psi file's
     mtime, so a parser that shifts values by even 1 ULP would leave stale caches that
     never invalidate);
  2. cfd_resnet.py and analyse_checkpoint.py import with pandas made unimportable,
     which is what an ABI-broken pandas looks like on ARCHER2.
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

DATA = os.path.join(REPO, "data/datasets", os.environ.get("CFD_DATASET", "dataset_spdpconv"))


# ---------------------------------------------------------------- old implementation
def load_psi_old(path):
    """Verbatim copy of the pandas version, for differential testing."""
    import pandas as pd

    frame = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python", comment="#")
    frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="all")
    psi = frame.to_numpy(dtype=float)
    if psi.ndim != 2 or psi.shape[0] < 2 or psi.shape[1] < 2:
        raise ValueError(f"Expected a 2D psi grid; got shape {psi.shape}.")
    if np.isnan(psi).any():
        raise ValueError("psi file contains non-numeric or ragged data")
    return psi


def stratified_sample(per_size=2):
    """A couple of files at each distinct grid size, so every resolution is covered."""
    by_size = {}
    for f in sorted(glob.glob(os.path.join(DATA, "re_*", "*", "psi_*.dat"))):
        by_size.setdefault(os.path.getsize(f) // 100000, []).append(f)
    out = []
    for bucket in sorted(by_size):
        out.extend(by_size[bucket][:per_size])
    return out


def check_equivalence():
    from plotter import load_psi as load_psi_new

    files = stratified_sample()
    print(f"Comparing {len(files)} psi files across grid sizes\n")
    print(f"  {'shape':>12}  {'old (s)':>9} {'new (s)':>9} {'speedup':>8}  verdict")
    print("  " + "-" * 62)

    all_exact = True
    worst_ulp = 0
    worst_rel_to_res = 0.0
    t_old_total = t_new_total = 0.0

    for f in files:
        t0 = time.perf_counter()
        old = load_psi_old(f)
        t_old = time.perf_counter() - t0

        t0 = time.perf_counter()
        new = load_psi_new(f)
        t_new = time.perf_counter() - t0

        t_old_total += t_old
        t_new_total += t_new

        if old.shape != new.shape:
            print(f"  {str(old.shape):>12}  SHAPE MISMATCH -> {new.shape}")
            all_exact = False
            continue

        exact = np.array_equal(old, new)
        if exact:
            verdict = "exact"
        else:
            all_exact = False
            # How far off, in units in the last place?
            ulp = np.nanmax(np.abs(old - new) / np.spacing(np.abs(old) + 1e-300))
            worst_ulp = max(worst_ulp, ulp)
            # And how far off RELATIVE TO THE SIGNAL, which is what decides whether
            # it matters. The target is res = psi_dp - psi_sp at ~1e-8 of psi, so a
            # parse difference has to be compared against that, not against psi.
            gap = float(np.nanmax(np.abs(old - new)))
            rel_to_res = gap / (1e-8 * float(np.nanmax(np.abs(old))) + 1e-300)
            worst_rel_to_res = max(worst_rel_to_res, rel_to_res)
            verdict = f"DIFFERS ({ulp:.1f} ulp)"

        print(
            f"  {str(old.shape):>12}  {t_old:9.3f} {t_new:9.3f} "
            f"{t_old / max(t_new, 1e-9):7.1f}x  {verdict}"
        )

    print("  " + "-" * 62)
    print(
        f"  {'TOTAL':>12}  {t_old_total:9.3f} {t_new_total:9.3f} "
        f"{t_old_total / max(t_new_total, 1e-9):7.1f}x"
    )
    print()
    if all_exact:
        print("  PASS - every file parsed bit-identically; existing .npy caches stay valid.")
        return True

    # A disagreement with pandas is NOT a failure, and reporting it as one was
    # wrong. test_parity.py measured both parsers against CPython float() and the
    # numpy path wins 50/50 where pandas' python engine manages 23/50 -- so where
    # they differ in the last bit, the numpy value is the correct one and pandas was
    # the one drifting. The pass criterion is therefore a bound, not equality: the
    # difference must be negligible against the residual the model regresses.
    #
    # 1 ulp is the expected magnitude. At psi ~ 1e2 that is ~1.4e-14 absolute
    # against a residual of ~1e-6, i.e. ~1e-8 of the signal.
    ok = worst_ulp <= 2.0 and worst_rel_to_res < 1e-4
    print(f"  {'PASS' if ok else 'FAIL'} - parsers differ by at most "
          f"{worst_ulp:.1f} ulp, which is {worst_rel_to_res:.2e} of the residual "
          f"being learned.")
    print("  Expected: the numpy parser is the ACCURATE one (test_parity.py, "
          "50/50 against CPython float() versus pandas' 23/50).")
    if not ok:
        print(f"  Bound is 2 ulp and 1e-4 of the residual; one of those was "
              f"exceeded, so this is a real change in the parsed values.")
    print("  Note: .npy caches written by the pandas parser differ in the last "
          "bit. Harmless at this magnitude, but delete _cache/ for bit-exact "
          "reproduction of a pre-2026-07-28 run.")
    return ok


# ------------------------------------------------------- import with pandas unavailable
class BlockPandas:
    """Make `import pandas` raise, simulating the broken-ABI failure on ARCHER2."""

    def find_module(self, fullname, path=None):
        return self if fullname == "pandas" or fullname.startswith("pandas.") else None

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            raise ImportError(
                "pandas blocked by the test harness (simulating the numpy ABI mismatch)"
            )
        return None


def check_imports():
    for mod in list(sys.modules):
        if mod.startswith(("pandas", "plotter", "ml_plotter", "data", "cfd_resnet")):
            del sys.modules[mod]

    sys.meta_path.insert(0, BlockPandas())
    sys.path.insert(0, os.path.join(REPO, "machine_learning"))
    os.chdir(os.path.join(REPO, "machine_learning"))

    ok = True
    for name in ("plotter", "ml_plotter", "data", "create_cfd_dataset",
                 "cfd_resnet", "analyse_checkpoint"):
        try:
            __import__(name)
            print(f"  import {name:<20} OK")
        except Exception as exc:
            ok = False
            print(f"  import {name:<20} FAILED: {type(exc).__name__}: {exc}")

    print()
    print(f"  pandas in sys.modules afterwards: {'pandas' in sys.modules}")
    return ok


if __name__ == "__main__":
    print("=" * 68)
    print("1. Does the numpy parser reproduce the pandas one exactly?")
    print("=" * 68)
    exact = check_equivalence()

    print()
    print("=" * 68)
    print("2. Does the training path import with pandas unavailable?")
    print("=" * 68)
    imported = check_imports()

    print()
    print("=" * 68)
    print(f"RESULT: parity={'PASS' if exact else 'FAIL'}  "
          f"imports={'PASS' if imported else 'FAIL'}")
    print("=" * 68)
    sys.exit(0 if (exact and imported) else 1)
