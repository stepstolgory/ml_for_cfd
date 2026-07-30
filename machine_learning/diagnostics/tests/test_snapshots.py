#!/usr/bin/env python3
"""Verify the convergence-snapshot / vorticity ingestion end to end.

Builds a small synthetic sweep that LOOKS exactly like solver output -- inputs.dat,
psi_<n>.dat, zet_<n>.dat, psi_<n>_sNN.dat, snapshots_<n>.txt -- runs the real
scripts/dataset.py over it, then the real trainer, and checks the six things that
can go wrong silently:

  1. pair count is unchanged by the dump. The naming (psi_7_s03.dat, zet_7.dat) is
     load-bearing precisely so snapshots cannot be mistaken for runs.
  2. snapshot rows carry the right target and the right recorded error.
  3. pairs_from_index() still returns converged pairs ONLY unless asked. Every
     diagnostic in the repo filters on both_converged, which a snapshot row also
     satisfies, so the default is what stops published numbers from moving.
  4. no run has fields on both sides of a train/val split, for all three split
     modes -- including the random one, which is the only one that could leak.
  5. --snapshots train validates on converged pairs only, so the reported score
     stays the deployment case and remains comparable with ml_run_log.xlsx.
  6. the conditioning feature widens the params vector to 5 and in_channels agrees
     with what the model is actually handed.

And two failure injections, because a check that cannot fail proves nothing: a
snapshot field whose error was never recorded must be skipped and reported by qc,
and a non-monotonic ladder must be caught.

Run from anywhere:
    ../../.venv/bin/python test_snapshots.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(ML_DIR)
SWEEP = "_snaptest"                       # under data/datasets/, deleted at the end
SWEEP_DIR = os.path.join(ROOT, "data", "datasets", SWEEP)

RES = [-1.0, 2.0, 2.5, 3.0, 3.5]          # 5 Re: 3 interior, enough for 3 CV folds
SCALE = 1                                 # 32x32 -- the point is plumbing, not physics
NSNAP = 4
SIDE = 32

sys.path.insert(0, ML_DIR)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(label)


# --------------------------------------------------------------------------- #
# Build a synthetic sweep
# --------------------------------------------------------------------------- #

def write_field(path: str, arr: np.ndarray) -> None:
    with open(path, "w") as fh:
        fh.write("# x increases left to right, y increases top to bottom\n")
        for row in arr:
            fh.write(",".join(f"{v:.17g}" for v in row) + "\n")


def build_sweep() -> None:
    """One SP and one DP run per Re, with NSNAP snapshots on the SP side."""
    if os.path.isdir(SWEEP_DIR):
        shutil.rmtree(SWEEP_DIR)
    rng = np.random.RandomState(0)
    rows = []
    nrun = 0
    for re in RES:
        redir = os.path.join(SWEEP_DIR, f"re_{re:g}")
        for prec, bits in (("double", 64), ("single", 32)):
            nrun += 1
            outdir = os.path.join(redir, prec)
            os.makedirs(outdir, exist_ok=True)

            # A smooth DP field, and an SP field a small residual away from it. The
            # residual is what the model regresses, so it has to be small and
            # structured rather than white noise.
            base = np.outer(np.linspace(0, 1, SIDE), np.linspace(0, 1, SIDE)) * 100.0
            if prec == "double":
                psi = base
            else:
                psi = base + 1e-6 * rng.randn(SIDE, SIDE)
            write_field(os.path.join(outdir, f"psi_{nrun}.dat"), psi)

            # zet: dumped for rotational runs only, exactly as the solver does.
            if re >= 0:
                write_field(os.path.join(outdir, f"zet_{nrun}.dat"),
                            rng.randn(SIDE, SIDE) * 0.01)

            if prec == "single":
                # Log-spaced ladder from 1e-1 down towards the 1e-8 tolerance, which
                # is the shape the solver's threshold construction produces.
                errs = np.logspace(-1, -7, NSNAP)
                with open(os.path.join(outdir, f"snapshots_{nrun}.txt"), "w") as fh:
                    fh.write("# snapshot index for one run\n")
                    fh.write("# isnap iter error\n")
                    for k, err in enumerate(errs, 1):
                        # A less converged field is FURTHER from DP: the residual
                        # scales with the convergence error, which is the whole
                        # reason the error has to be a model input.
                        snap = base + err * rng.randn(SIDE, SIDE)
                        write_field(os.path.join(outdir, f"psi_{nrun}_s{k:02d}.dat"),
                                    snap)
                        if re >= 0:
                            write_field(
                                os.path.join(outdir, f"zet_{nrun}_s{k:02d}.dat"),
                                rng.randn(SIDE, SIDE) * 0.01)
                        fh.write(f"{k} {1000 * k} {err:16.9e}\n")

            rows.append(
                f"{nrun},{bits},32,5,15,5,10,{re:g},1.0,30000,{SCALE},"
                f"1e-{'11' if prec == 'double' else '8'},0.5,"
                f"{'9.9e-12' if prec == 'double' else '1.0e-8'},T"
            )

    with open(os.path.join(SWEEP_DIR, "inputs.dat"), "w") as fh:
        fh.write("# synthetic sweep for test_snapshots.py\n")
        fh.write("run_number,precision,n_ranks,r_width,r_loc,b_width,b_loc,re,"
                 "v_infill,numiter,scale,tol,time,error,converged\n")
        fh.write("\n".join(rows) + "\n")


def run_dataset(*argv: str) -> str:
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "dataset.py"), *argv],
        capture_output=True, text=True, cwd=os.path.join(ROOT, "scripts"),
    )
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit(f"dataset.py {' '.join(argv)} failed")
    return out.stdout


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #

def main() -> int:
    print(f"building synthetic sweep in {SWEEP_DIR}")
    build_sweep()
    inputs = os.path.join(SWEEP_DIR, "inputs.dat")

    print("\n[1] scripts/dataset.py index")
    run_dataset("index", inputs)
    os.environ["CFD_DATASET"] = SWEEP
    import config
    config.set_dataset(SWEEP)
    from data import load_index, pairs_from_index

    index = load_index()
    conv = [r for r in index if int(float(r["snapshot"])) == 0]
    snaps = [r for r in index if int(float(r["snapshot"])) > 0]
    check(len(conv) == len(RES), "converged pair count unchanged by the dump",
          f"{len(conv)} pairs, expected {len(RES)}")
    check(len(snaps) == len(RES) * NSNAP, "one row per snapshot",
          f"{len(snaps)} rows, expected {len(RES) * NSNAP}")

    # A snapshot must share its run's DP target and differ only on the SP side.
    by_run: dict[str, list[dict]] = {}
    for r in index:
        by_run.setdefault(r["run_key"], []).append(r)
    same_dp = all(len({r["double_psi"] for r in rs}) == 1 for rs in by_run.values())
    check(same_dp, "every snapshot targets its run's ONE converged DP field")
    distinct_sp = all(len({r["single_psi"] for r in rs}) == len(rs)
                      for rs in by_run.values())
    check(distinct_sp, "each snapshot row points at a distinct SP field")

    # The recorded error must survive the round trip through the CSV.
    expect = np.logspace(-1, -7, NSNAP)
    got = sorted(float(r["snap_error"]) for r in snaps if "_re2_" in r["run_key"])
    check(np.allclose(sorted(expect), got, rtol=1e-6),
          "snap_error round-trips from snapshots_<n>.txt",
          f"{[f'{g:.2e}' for g in got]}")

    zets = [r for r in conv if r["single_zet"]]
    check(len(zets) == len([r for r in RES if r >= 0]),
          "zet paths attached for rotational runs, empty for irrotational",
          f"{len(zets)} of {len(conv)}")

    print("\n[2] snapshots are opt-in")
    default = pairs_from_index()
    asked = pairs_from_index(include_snapshots=True)
    check(len(default) == len(RES),
          "pairs_from_index() excludes snapshots by default",
          f"{len(default)} pairs")
    check(len(asked) == len(RES) * (NSNAP + 1),
          "pairs_from_index(include_snapshots=True) includes them",
          f"{len(asked)} pairs")
    check(all(p.both_converged for p in asked),
          "snapshot rows DO satisfy both_converged -- which is why the default "
          "matters")

    print("\n[3] splits cannot leak a run across the boundary")
    from create_cfd_dataset import (
        apply_snapshot_policy,
        check_split_grouping,
        cv_folds_re,
        pick_held_out_re,
        split_pairs,
    )

    for label, kwargs in (
        ("held_out_re", {"held_out_re": pick_held_out_re(asked, 1, seed=42)}),
        ("cv fold", {"held_out_re": cv_folds_re(asked, 3, seed=42)[0]}),
        ("random val_frac", {"val_frac": 0.4, "seed": 42}),
    ):
        tr, va = split_pairs(asked, **kwargs)
        leaked = {p.group for p in tr} & {p.group for p in va}
        check(not leaked, f"no run split across train/val ({label})",
              f"{len(tr)} train / {len(va)} val")
        # Reported either way. A check that only prints when it fails looks like a
        # check that ran when it did not -- test_final.py shipped for a week
        # printing "OK" lines above a half that raised immediately.
        try:
            check_split_grouping(tr, va)
            check(True, f"check_split_grouping accepts a clean {label} split")
        except SystemExit as exc:
            check(False, f"check_split_grouping accepts a clean {label} split",
                  str(exc))

    # And it must actually fire when handed a leak, or it is decoration.
    tr, va = split_pairs(asked, held_out_re=[2.0])
    try:
        check_split_grouping(tr + va[:1], va)
        check(False, "check_split_grouping rejects a deliberate leak")
    except SystemExit:
        check(True, "check_split_grouping rejects a deliberate leak")

    print("\n[4] snapshot policy")
    tr, va = split_pairs(asked, held_out_re=[2.0])
    for policy, want_tr_snap, want_va_snap in (
        ("none", False, False), ("train", True, False), ("both", True, True)
    ):
        t, v = apply_snapshot_policy(tr, va, policy)
        has_tr = any(p.is_snapshot for p in t)
        has_va = any(p.is_snapshot for p in v)
        check(has_tr == want_tr_snap and has_va == want_va_snap,
              f"policy '{policy}' -> train snap={has_tr} val snap={has_va}",
              f"{len(t)} train / {len(v)} val")

    print("\n[5] conditioning feature")
    from cfd_resnet import derive_params

    re_arr = np.array([p.re for p in asked], dtype=np.float64)
    sc_arr = np.array([p.scale for p in asked], dtype=np.float64)
    err_arr = np.array([p.snap_error for p in asked], dtype=np.float64)
    snap_arr = np.array([p.snapshot for p in asked], dtype=np.float64)
    check(derive_params(re_arr, sc_arr).shape[1] == 3,
          "derive_params without convergence gives 3 features")
    rp5 = derive_params(re_arr, sc_arr, err_arr, snap_arr)
    check(rp5.shape[1] == 5, "with convergence gives 5")
    check(np.array_equal(rp5[:, 4], (snap_arr == 0).astype(np.float64)),
          "the converged flag comes from the snapshot index, not a threshold")
    conv_rows = rp5[snap_arr == 0][:, 3]
    snap_rows = rp5[snap_arr > 0][:, 3]
    check(snap_rows.max() > conv_rows.max(),
          "log10(error) separates the regimes",
          f"converged<={conv_rows.max():.2f} snapshots<={snap_rows.max():.2f}")
    check(np.isfinite(rp5).all(), "no NaN reaches the conditioning planes")

    print("\n[6] the trainer, end to end")
    for policy, want_in_ch in (("none", 8), ("train", 10)):
        log = subprocess.run(
            [sys.executable, os.path.join(ML_DIR, "cfd_resnet.py"),
             "--dataset", SWEEP, "--snapshots", policy, "--epochs", "1",
             "--width", "8", "--depth", "2", "--held-out-re-values", "2.0",
             "--num-workers", "0", "--out-dir",
             os.path.join(SWEEP_DIR, f"_run_{policy}")],
            capture_output=True, text=True, cwd=ML_DIR,
        )
        if log.returncode != 0:
            print(log.stdout[-3000:])
            print(log.stderr[-3000:], file=sys.stderr)
            check(False, f"trainer runs with --snapshots {policy}")
            continue
        out = log.stdout
        check(f"in_ch={want_in_ch}" in out,
              f"--snapshots {policy}: in_ch={want_in_ch}",
              next((ln.strip() for ln in out.splitlines()
                    if "in_ch=" in ln), "no config line"))
        split = next((ln for ln in out.splitlines() if "[data] split ->" in ln), "")
        check("val (0 snapshot)" in split,
              f"--snapshots {policy}: validation is converged-only", split.strip())
        if policy == "train":
            check("train (0 snapshot)" not in split,
                  "--snapshots train: snapshots reached the training set",
                  split.strip())

    print("\n[7] failure injection -- qc must catch a broken ladder")
    single_dirs = [os.path.join(SWEEP_DIR, f"re_{r:g}", "single") for r in RES]
    idx_path = next(os.path.join(d, f)
                    for d in single_dirs for f in os.listdir(d)
                    if f.startswith("snapshots_"))
    with open(idx_path) as fh:
        original = fh.read()

    # (a) drop the last entry: field present, error unrecorded.
    lines = original.rstrip("\n").split("\n")
    with open(idx_path, "w") as fh:
        fh.write("\n".join(lines[:-1]) + "\n")
    qc = run_dataset("qc", os.path.join(SWEEP_DIR, "inputs.dat"))
    check("SNAPSHOT UNINDEXED" in qc, "qc reports a snapshot with no recorded error")
    ix = run_dataset("index", os.path.join(SWEEP_DIR, "inputs.dat"))
    check("has a field but no entry" in ix,
          "index skips it rather than guessing the error")
    check(len([r for r in load_index() if int(float(r["snapshot"])) > 0])
          == len(RES) * NSNAP - 1, "and the row really is absent")

    # (b) a ladder that rises.
    bad = lines[:-1] + ["4 4000    9.900000000e-01"]
    with open(idx_path, "w") as fh:
        fh.write("\n".join(bad) + "\n")
    qc = run_dataset("qc", os.path.join(SWEEP_DIR, "inputs.dat"))
    check("SNAPSHOT LADDER" in qc, "qc reports a non-monotonic ladder")

    with open(idx_path, "w") as fh:
        fh.write(original)
    run_dataset("index", os.path.join(SWEEP_DIR, "inputs.dat"))
    qc = run_dataset("qc", os.path.join(SWEEP_DIR, "inputs.dat"))
    check("0 problem(s) found" in qc, "restored sweep is clean",
          next((ln.strip() for ln in qc.splitlines() if "problem(s)" in ln), ""))

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
    else:
        print("all checks passed")
    return 1 if failures else 0


def cleanup() -> None:
    """Remove the synthetic sweep AND its entries in the .npy field cache.

    The cache key is md5(abspath), so leaving them behind would fill _cache/ with
    files pointing at a deleted directory -- harmless but confusing to anyone
    later wondering which fields the cache holds.
    """
    try:
        from data import _cache_path
    except Exception:
        _cache_path = None
    if _cache_path is not None and os.path.isdir(SWEEP_DIR):
        for dirpath, _dirs, names in os.walk(SWEEP_DIR):
            for name in names:
                if name.endswith(".dat"):
                    try:
                        os.remove(_cache_path(os.path.join(dirpath, name)))
                    except OSError:
                        pass
    shutil.rmtree(SWEEP_DIR, ignore_errors=True)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        cleanup()
    sys.exit(code)
