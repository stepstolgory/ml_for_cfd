#!/usr/bin/env python3
"""Acceptance checks for a solver sweep, run after `dataset.py index`.

`docs/HANDOFF.md` ("Checking a sweep -- what is verifiable when") lists the checks that
are readable *while* a sweep runs: the sweep script's `run_conditions.txt`, and `strings`
on the rebuilt binary. Those catch a stale sync. They cannot tell you whether the data
that came back is sound, and until now the checks that do -- the windowsize iteration
band, the snapshot ladder length, its spacing -- lived only as prose in that file.

Two of this project's four sweeps shipped with a defect that the metadata would have
exposed immediately:

  dataset_dpconv / dataset_snap4   five SP runs at 1024^2 stopped 3-5x early
  dataset_snap4ws                  45 of 51 runs at >=256^2 wrote 3 of 4 snapshots

So this is the check that would have caught both, in the form the standing rule asks
for -- a committed script rather than a number in a paragraph.

    cd machine_learning/diagnostics
    CFD_DATASET=dataset_snap8 ../../.venv/bin/python sweep_acceptance.py

`--reference` additionally compares the converged SP metadata against a sweep already
trusted, and `--fields` compares the 1024^2 fields themselves rather than the iteration
counts they were recorded with. That distinction matters here: a lower reported error
does not mean a better field (HANDOFF, on run 126), so metadata agreement is necessary
and not sufficient.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import _paths  # noqa: F401  -- puts scripts/ and the ML dir on sys.path

DEFAULT_DATASET = "dataset_snap8"

# The windowsize bug's signature at 1024^2: these five Reynolds numbers stopped here
# while the other twelve ran 660k-1220k. See HANDOFF, "dataset_snap4 reproduced a bug".
EARLY_BAND = (250_000, 430_000)
EARLY_RE = (0.5, 1.0, 1.5, 2.5, 3.7)


# ---------------------------------------------------------------- loading


def read_index(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def read_conditions(path: Path) -> dict[str, str]:
    """Parse `run_conditions.txt`'s `key : value  # comment` lines."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        out[key.strip()] = value.split("#", 1)[0].strip()
    return out


def read_inputs(path: Path) -> dict[tuple, dict]:
    """Single-precision rows of an `inputs.dat`, keyed by (scale, re).

    Keyed on scale rather than grid because `inputs.dat` records the scale factor and
    not the grid, and deriving one from the other would bake in `mbase = 32`.
    `precision` is the bit width: 32 single, 64 double.
    """
    if not path.exists():
        return {}
    out = {}
    for r in read_index(path):
        if r["precision"].strip() != "32":
            continue
        out[(int(r["scale"]), float(r["re"]))] = {
            "iters": int(r["numiter"]),
            "error": float(r["error"]),
        }
    return out


# ---------------------------------------------------------------- checks

class Report:
    """Collects pass/fail lines so the exit status reflects every check, not the last."""

    def __init__(self) -> None:
        self.failed = 0
        self.skipped = 0

    def check(self, ok: bool, name: str, detail: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        self.failed += not ok

    def skip(self, name: str, why: str) -> None:
        print(f"  [SKIP] {name}: {why}")
        self.skipped += 1


def check_ladder(rep: Report, runs: dict, nsnap: int, snapratio: float) -> None:
    """Every run keeps exactly `nsnap` snapshots, monotone, each a `snapratio` fall."""
    print(f"\nSnapshot ladder (want {nsnap} per run, spaced by >= {snapratio}x)")

    counts = {k: len(v) for k, v in runs.items()}
    short = {k: n for k, n in counts.items() if n != nsnap}
    rep.check(
        not short,
        "ladder length",
        f"{len(runs)} runs, all {nsnap} of {nsnap}"
        if not short
        else f"{len(short)} run(s) not at {nsnap}: {sorted(set(short.values()))}",
    )

    ratios, spans, nonmono = [], [], []
    for key, snaps in runs.items():
        errs = [s["snap_error"] for s in snaps]
        if any(a <= b for a, b in zip(errs, errs[1:])):
            nonmono.append(key)
        ratios += [a / b for a, b in zip(errs, errs[1:]) if b > 0]
        if errs[-1] > 0:
            spans.append(errs[0] / errs[-1])

    rep.check(not nonmono, "error decreases along the ladder", f"{len(nonmono)} violation(s)")

    # A snapshot is written on the way to convergence, so it must precede the end of the
    # run. This is the ordering that actually defines "less converged" -- the recorded
    # error does not, see check_deployment_regime.
    bad_iter = [
        k for k, s in runs.items()
        if [x["snap_iter"] for x in s] != sorted(x["snap_iter"] for x in s)
        or s[-1]["snap_iter"] > s[0]["single_iters"]
    ]
    rep.check(not bad_iter, "snapshots precede the converged state",
              f"{len(bad_iter)} run(s) with out-of-order or post-final iterations")

    ratios = np.array(ratios)
    # The solver snapshots on the first iteration where the error has fallen by the
    # ratio, so a realised gap is >= snapratio and overshoots when the error is falling
    # fast. Below it would mean the trigger fired early.
    below = int((ratios < snapratio * 0.999).sum())
    rep.check(
        below == 0,
        "spacing >= snapratio",
        f"{len(ratios)} gaps, min {ratios.min():.3f}, median {np.median(ratios):.3f}, "
        f"max {ratios.max():.3f}; {below} below {snapratio}",
    )

    spans = np.array(spans)
    floor = snapratio ** (nsnap - 1)
    rep.check(
        bool((spans >= floor * 0.999).all()),
        "span retained",
        f"first/last error: median {np.median(spans):.1f}x, min {spans.min():.1f}x "
        f"(floor {floor:.1f}x = {snapratio}^{nsnap - 1})",
    )


def check_ladder_uniformity(runs: dict, nsnap: int) -> None:
    """v2's defining property: the same spacing at every grid, which v1 never had."""
    print("\nLadder spacing by grid (v2 should be flat -- v1 was not)")
    by_grid = defaultdict(list)
    for snaps in runs.values():
        errs = [s["snap_error"] for s in snaps]
        by_grid[snaps[0]["grid_nx"]] += [a / b for a, b in zip(errs, errs[1:]) if b > 0]
    print(f"  {'grid':>6} {'runs':>5} {'gaps':>6} {'median':>8} {'min':>8} {'max':>8}")
    for grid in sorted(by_grid):
        r = np.array(by_grid[grid])
        n_runs = len(r) // (nsnap - 1)
        print(
            f"  {grid:>6} {n_runs:>5} {len(r):>6} {np.median(r):>8.3f} "
            f"{r.min():>8.3f} {r.max():>8.3f}"
        )


def check_deployment_regime(runs: dict) -> None:
    """How close the last rung gets to the run's own converged state.

    The point of the v2 rewrite: under v1 the last rung sat two decades above where the
    error ever reached at 1024^2, so no snapshot was near the deployment regime.

    Read the `below` column before using `snap_error` as a convergence label *across*
    runs. The recorded error is an instantaneous step norm that wanders, and the ring
    buffer triggers on *falls*, so it preferentially samples dips -- a snapshot can be
    recorded at a lower error than the run it was taken from finally reports, while being
    a strictly less converged field. Within one run's ladder it is monotone and means what
    it says, and the snapshot/converged distinction comes from the index rather than from
    this column (`cfd_resnet.derive_params`), so this is a caution about reading it as a
    graded depth, not a defect. See README, "`snap_error` orders a run's own ladder".
    """
    print("\nLast rung vs the run's final error (fraction of runs recording below it)")
    by_grid = defaultdict(list)
    frac_iter = defaultdict(list)
    for snaps in runs.values():
        final = snaps[0]["single_error"]
        if final > 0:  # irrotational runs report exactly 0.0 and have no ratio
            by_grid[snaps[0]["grid_nx"]].append(snaps[-1]["snap_error"] / final)
        frac_iter[snaps[0]["grid_nx"]].append(
            snaps[-1]["snap_iter"] / snaps[0]["single_iters"]
        )
    print(f"  {'grid':>6} {'runs':>5} {'median':>8} {'min':>8} {'max':>8} {'below':>7}"
          f" {'iter frac':>10}")
    for grid in sorted(by_grid):
        r = np.array(by_grid[grid])
        it = np.array(frac_iter[grid])
        print(
            f"  {grid:>6} {len(r):>5} {np.median(r):>8.2f} {r.min():>8.2f} {r.max():>8.2f} "
            f"{int((r < 1).sum()):>3}/{len(r):<3} {np.median(it):>10.3f}"
        )


def check_windowsize(rep: Report, converged: list[dict], band: tuple) -> None:
    """No SP run at the finest grid may sit in the early-stop band."""
    grid = max(r["grid_nx"] for r in converged)
    rows = sorted((r for r in converged if r["grid_nx"] == grid), key=lambda r: r["re"])
    print(f"\nWindowsize acceptance at {grid}^2 (no run in {band[0]:,}-{band[1]:,})")

    caught = [r for r in rows if band[0] <= r["single_iters"] <= band[1]]
    iters = np.array([r["single_iters"] for r in rows])
    rep.check(
        not caught,
        "early-stop band empty",
        f"{len(rows)} runs, {iters.min():,} to {iters.max():,} iterations"
        + ("" if not caught else f"; in band: {[r['re'] for r in caught]}"),
    )

    print(f"  {'Re':>6} {'iters':>12} {'error':>14}   (* = one of the five old early stoppers)")
    for r in rows:
        mark = " *" if any(abs(r["re"] - e) < 1e-9 for e in EARLY_RE) else ""
        print(f"  {r['re']:>6} {r['single_iters']:>12,} {r['single_error']:>14.4e}{mark}")


def check_reference(rep: Report, converged: list[dict], ref_inputs: dict, name: str) -> None:
    """Compare converged SP metadata against a sweep already trusted."""
    print(f"\nConverged SP metadata vs {name}")
    rows, missing = [], 0
    for r in converged:
        ref = ref_inputs.get((r["scale"], r["re"]))
        if ref is None:
            missing += 1
            continue
        rows.append((r, ref["iters"], ref["error"]))
    if not rows:
        rep.skip("reference comparison", f"no matching rows in {name}")
        return

    iter_ratio = np.array([r["single_iters"] / ri for r, ri, _ in rows])
    print(f"  {len(rows)} runs matched, {missing} unmatched")
    print(
        f"  iteration ratio (this/{name}): median {np.median(iter_ratio):.3f}, "
        f"min {iter_ratio.min():.3f}, max {iter_ratio.max():.3f}"
    )
    grid = max(r["grid_nx"] for r in converged)
    print(f"  at {grid}^2:")
    print(f"  {'Re':>6} {'iters':>11} {'ref iters':>11} {'error':>13} {'ref error':>13}")
    for r, ri, re_err in sorted((x for x in rows if x[0]["grid_nx"] == grid),
                                key=lambda x: x[0]["re"]):
        print(
            f"  {r['re']:>6} {r['single_iters']:>11,} {ri:>11,} "
            f"{r['single_error']:>13.4e} {re_err:>13.4e}"
        )


def check_fields(rep: Report, converged: list[dict], ref_dir: Path, name: str) -> None:
    """Compare the finest-grid SP fields themselves, not the metadata.

    A lower reported error does not mean a better field -- the recorded value is a step
    norm that wanders, and an early stop can catch a dip (HANDOFF, run 126). Two sweeps
    that both converged should agree to the SP stagnation level.
    """
    from plotter import load_psi

    grid = max(r["grid_nx"] for r in converged)
    rows = sorted((r for r in converged if r["grid_nx"] == grid), key=lambda r: r["re"])
    print(f"\nField agreement with {name} at {grid}^2")

    diffs = []
    for r in rows:
        ref = ref_dir / f"re_{r['re_label']}" / "single" / f"psi_{r['single_run']}.dat"
        if not ref.exists():
            continue
        a, b = load_psi(r["single_psi"]), load_psi(ref)
        if a.shape != b.shape:
            continue
        diffs.append((r["re"], float(np.linalg.norm(a - b) / np.linalg.norm(b))))

    if not diffs:
        rep.skip("field agreement", f"no comparable fields under {ref_dir}")
        return

    rel = np.array([d for _, d in diffs])
    rep.check(
        bool((rel < 1e-2).all()),
        "fields agree",
        f"{len(diffs)} runs, relative ||d||: median {np.median(rel):.2e}, max {rel.max():.2e}",
    )
    for re_val, d in diffs:
        mark = " *" if any(abs(re_val - e) < 1e-9 for e in EARLY_RE) else ""
        print(f"  {'Re':>3} {re_val:>6}  {d:>10.3e}{mark}")


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None,
                    help=f"sweep to check (default $CFD_DATASET or {DEFAULT_DATASET})")
    ap.add_argument("--reference", default=None,
                    help="sweep to compare converged SP metadata against, e.g. dataset_spdpconv")
    ap.add_argument("--fields", action="store_true",
                    help="also compare the finest-grid fields with --reference (reads them)")
    ap.add_argument("--nsnap", type=int, default=None, help="override run_conditions.txt")
    ap.add_argument("--snapratio", type=float, default=None, help="override run_conditions.txt")
    args = ap.parse_args(argv)

    # --dataset is a front end for CFD_DATASET, so both routes print the same banner and
    # resolve paths the same way.
    if args.dataset:
        os.environ["CFD_DATASET"] = args.dataset
    name = _paths.use_dataset(DEFAULT_DATASET)
    root = _paths.dataset_dir(DEFAULT_DATASET)
    index = root / "dataset_index.csv"
    if not index.exists():
        print(f"no dataset_index.csv under {root} -- run `dataset.py index` first")
        return 2

    cond = read_conditions(root / "run_conditions.txt")
    nsnap = args.nsnap if args.nsnap is not None else int(cond.get("nsnap", 0) or 0)
    snapratio = args.snapratio if args.snapratio is not None else \
        float(cond.get("snapratio", 1.4) or 1.4)

    print(f"sweep      : {root}")
    print(f"job        : {cond.get('job_id', '?')}  {cond.get('date', '?')}")
    print(f"nsnap      : {nsnap}   snapratio: {snapratio}")
    print(f"windowsize : {cond.get('windowsize', '?')}")

    rows = read_index(index)
    # An index built before the snapshot schema (dataset_spdpconv) has no snapshot
    # columns at all, so read them defensively -- the windowsize half still applies.
    for r in rows:
        r["snapshot"] = int(r.get("snapshot") or 0)
        r["grid_nx"] = int(r["grid_nx"])
        r["scale"] = int(r["scale"])
        r["re"] = float(r["re"])
        r["single_iters"] = int(r["single_iters"])
        r["single_error"] = float(r["single_error"])
        r["snap_error"] = float(r.get("snap_error") or 0.0)
        r["snap_iter"] = int(r.get("snap_iter") or 0)
        # `re_-1` / `re_0.25`: the directory keeps the sweep's own formatting.
        r["re_label"] = Path(r["single_psi"]).parents[1].name.removeprefix("re_")

    converged = [r for r in rows if r["snapshot"] == 0]
    runs = defaultdict(list)
    for r in rows:
        if r["snapshot"] > 0:
            runs[r["run_key"]].append(r)
    for v in runs.values():
        v.sort(key=lambda r: r["snapshot"])

    print(f"\n{len(converged)} converged pair(s), {len(rows) - len(converged)} snapshot row(s)")

    rep = Report()
    if nsnap:
        rep.check(len(runs) == len(converged), "every run has snapshots",
                  f"{len(runs)} of {len(converged)} runs")
        check_ladder(rep, runs, nsnap, snapratio)
        check_ladder_uniformity(runs, nsnap)
        check_deployment_regime(runs)
    else:
        rep.skip("snapshot checks", "run_conditions.txt reports nsnap 0")

    check_windowsize(rep, converged, EARLY_BAND)

    if args.reference:
        ref_root = Path(_paths.config.DATA_DIR) / "datasets" / args.reference
        ref_inputs = read_inputs(ref_root / "inputs.dat")
        if not ref_inputs:
            rep.skip("reference comparison", f"no inputs.dat under {ref_root}")
        else:
            check_reference(rep, converged, ref_inputs, args.reference)
            if args.fields:
                check_fields(rep, converged, ref_root, args.reference)

    print(f"\n{rep.failed} check(s) failed, {rep.skipped} skipped.")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
