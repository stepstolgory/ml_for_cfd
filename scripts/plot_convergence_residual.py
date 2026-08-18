"""Figure: how the Jacobi residual falls in single vs double precision.

The steady-state analogue of an error-accumulation plot.  Our solver is relaxed
to a fixed point rather than marched in time, so the x-axis is Jacobi iteration
count, and the two curves are each precision's own convergence residual.

WHAT THE Y-AXIS IS, AND IS NOT.  This is the solver's printed `error`, i.e. the
norm of the Jacobi *update* between successive iterations.  It is **not** a
mean-squared error against any reference, and it must not be labelled as one:
`docs/HANDOFF.md` records the case where a run with a lower recorded error held
the *worse* field, because the step norm wanders and an early stop catches a dip.
What the figure honestly shows is where each precision runs out of room, and the
answer is sharper than "single stalls".  Double descends to its 1e-11 point
tolerance.  Single descends to a floor of a few times 1e-6 at roughly a quarter
of a million iterations and then **climbs**: past that point the float32 update
is dominated by rounding, and iterating further makes the step norm worse, not
better.  The irrotational run is the extreme case -- its update reaches exactly
zero, i.e. the field has stopped changing at all in float32.

WHY ONLY ONE TOLERANCE LINE IS DRAWN.  `tolerance` means two different things in
the two convergence modes, which is a documented trap in `F-MPI/cfd_mpi.f90`.
Double runs `-convmode point -tol 1e-11`: a level the instantaneous error must
reach, so it is meaningful to draw.  Single runs `-convmode window -tol 1e-8`,
where the tolerance bounds the *change between successive window averages* --
the run stops when the rolling average goes flat, which here happens while the
error is *rising*, and the solver duly reports a negative "steady at" value.
Drawing 1e-8 as a level would tell the reader single precision aims at a floor
it never approaches.

DATA SOURCE.  `machine_learning/logs/cfd_dataset_14713197.out`, the rebuilt
`dataset_snap4` sweep.  It is the only surviving solver log carrying the baseline
geometry, the standard 17 Reynolds numbers and both precisions -- no log survives
for the snap3 (14618802) or snap8 (14578373) sweeps.  The sweep is sound despite
HANDOFF's lineage table listing `dataset_snap4` as defective: that row describes
the *retired* snap4, while this rebuild ran at the grid-anchored
`windowsize=40000` at 1024^2 and its SP runs span 920k-1480k iterations with the
250k-430k early-stop band empty.

Run:
    .venv/bin/python scripts/plot_convergence_residual.py
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG = os.path.join(REPO_ROOT, "machine_learning", "logs",
                           "cfd_dataset_14713197.out")

# `=== nrun=138  prec=single  re=1  scale=32  grid=1024^2  ntasks=512 ... ===`
HEADER = re.compile(
    r"^=== nrun=(?P<nrun>\d+)\s+prec=(?P<prec>\w+)\s+re=(?P<re>\S+)\s+"
    r"scale=(?P<scale>\d+)\s+grid=(?P<grid>\d+)\^2")

# double: ` completed iteration  1000 , error =  3.084E-3`
# single: ` completed iteration  1000 , error =  1.075E-3 , rolling avg =  3.951E-3`
# One pattern for both -- the rolling average is the window-mode stopping test and
# is deliberately ignored, so the two precisions are plotted on one definition.
ITER = re.compile(
    r"completed iteration\s+(?P<iter>\d+)\s*,\s*error\s*=\s*(?P<err>[-+0-9.eEdD]+)")

# ` CONVERGED iteration  1480000 : rolling error average steady at ... -- terminating`
# This is where the true final iteration comes from.  The run's `After N iterations`
# summary CANNOT be used: that field is `i6` and overflows to `******` past a
# million, which at 1024^2 is nearly every run.
CONVERGED = re.compile(r"CONVERGED iteration\s+(?P<iter>\d+)")

PREC_LABEL = {"double": "double (64-bit)", "single": "single (32-bit)"}
PREC_COLOUR = {"double": figstyle.ROOT_BLUE, "single": figstyle.SIGNAL_RED}
# Each precision's stopping tolerance, from the sweep banner:
#   convmodes "point window" is index-matched to precisions "double single"
# Only double's tolerance is a level the error must reach (point mode). Single runs
# window mode, where -tol bounds the change between window averages, not the error
# itself -- see the module docstring.
POINT_TOL = {"double": 1e-11}


def parse_log(path: str, grid: int) -> dict:
    """Residual histories at one grid, keyed by (precision, Re).

    Never reads the run's `After N iterations` summary line: that Fortran field is
    `i6`, so it overflows to `******` for any run past a million iterations, which
    at 1024^2 is most of them.  The true final iteration comes from the
    `CONVERGED iteration N` line, which is unformatted and does not overflow.

    Non-positive residuals are recorded separately rather than dropped quietly.
    They are not corrupt data and not a rounding artefact in the reader: in single
    precision the irrotational run's Jacobi update reaches **exactly zero** -- the
    iteration has stopped changing the field at all in float32.  A log axis cannot
    show zero, so those records are counted, reported, and marked on the figure
    instead of being silently truncated away.
    """
    if not os.path.exists(path):
        raise SystemExit(f"log not found: {path}")

    runs: dict = {}
    current = None
    with open(path, errors="ignore") as handle:
        for line in handle:
            head = HEADER.match(line)
            if head:
                current = None
                if int(head["grid"]) == grid:
                    key = (head["prec"], float(head["re"]))
                    if key in runs:
                        raise SystemExit(f"duplicate run for {key} in {path}")
                    current = runs.setdefault(key, {"iters": [], "err": [], "zeros": 0,
                                                    "converged_iter": None,
                                                    "nrun": int(head["nrun"])})
                continue
            if current is None:
                continue
            done = CONVERGED.search(line)
            if done:
                current["converged_iter"] = int(done["iter"])
                continue
            step = ITER.search(line)
            if step:
                try:
                    value = float(step["err"].replace("D", "E"))
                except ValueError:
                    continue
                if not np.isfinite(value):
                    continue
                if value > 0.0:
                    current["iters"].append(int(step["iter"]))
                    current["err"].append(value)
                else:
                    current["zeros"] += 1
    return runs


def check_against_index(runs: dict, grid: int, index_csv: str) -> None:
    """Cross-check the parsed iteration counts against the sweep's own index.

    Two independent records of the same runs -- the solver's stdout and the
    metadata row `dataset.py` built from `inputs.dat`.  This project has been
    bitten repeatedly by recorded values not matching produced values, so it is
    worth the two seconds.
    """
    import csv

    if not os.path.exists(index_csv):
        print(f"[check] no index at {index_csv}, skipping the cross-check")
        return
    with open(index_csv) as handle:
        rows = list(csv.DictReader(l for l in handle if not l.startswith("#")))

    checked, bad = 0, []
    for row in rows:
        if row.get("snapshot") != "0" or int(row["grid_nx"]) != grid:
            continue
        for prec, column in (("single", "single_iters"), ("double", "double_iters")):
            run = runs.get((prec, float(row["re"])))
            if run is None or run["converged_iter"] is None:
                continue
            checked += 1
            if run["converged_iter"] != int(row[column]):
                bad.append(f"{prec} Re={row['re']}: log {run['converged_iter']:,} "
                           f"vs index {int(row[column]):,}")
    if bad:
        raise SystemExit("[check] log and index disagree on iteration counts:\n  "
                         + "\n  ".join(bad))
    print(f"[check] {checked} iteration counts agree with {os.path.basename(index_csv)}")


def median_curve(runs: dict, prec: str):
    """Median residual over the Re present, on the iterations ALL of them reach.

    Cut at the shortest run so the line is always a median over the same 17
    populations; past that point the faded per-Re curves carry the tails.
    """
    series = [r for (p, _), r in runs.items() if p == prec]
    stop = min(r["iters"][-1] for r in series)
    grid_iters = sorted({i for r in series for i in r["iters"] if i <= stop})
    med = []
    for it in grid_iters:
        vals = [np.interp(it, r["iters"], r["err"]) for r in series]
        med.append(float(np.median(vals)))
    return grid_iters, med


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--grid", type=int, default=1024)
    ap.add_argument("--expect-re", type=int, default=17,
                    help="Reynolds numbers expected per precision (0 disables the check).")
    ap.add_argument("--index", default=os.path.join(
        REPO_ROOT, "data", "datasets", "dataset_snap4", "dataset_index.csv"),
        help="Sweep index to cross-check iteration counts against.")
    ap.add_argument("--outdir", default=None, help="default results/figs/")
    ap.add_argument("--name", default=None, help="output file stem")
    args = ap.parse_args(argv)

    stem = args.name or f"convergence_residual_{args.grid}"
    runs = parse_log(args.log, args.grid)
    if not runs:
        raise SystemExit(f"no {args.grid}^2 runs found in {args.log}")

    print(f"[log] {args.log}")
    print(f"[data] {args.grid}^2: {len(runs)} runs, "
          f"{sum(len(r['iters']) for r in runs.values())} iteration records")

    rows = []
    for prec in ("double", "single"):
        res = sorted(re_ for (p, re_) in runs if p == prec)
        if args.expect_re and len(res) != args.expect_re:
            raise SystemExit(
                f"{prec}: {len(res)} Reynolds numbers at {args.grid}^2, expected "
                f"{args.expect_re}. Refusing to plot a partial sweep.")
        finals = [runs[(prec, r)]["err"][-1] for r in res]
        lasts = [runs[(prec, r)]["converged_iter"] or runs[(prec, r)]["iters"][-1]
                 for r in res]
        print(f"  {prec:>6}: {len(res)} Re, "
              f"iters {min(lasts):,}-{max(lasts):,}, "
              f"final non-zero residual {min(finals):.3e}-{max(finals):.3e}")
        for r in res:
            run = runs[(prec, r)]
            rows.append(dict(precision=prec, re=r, nrun=run["nrun"],
                             converged_iter=run["converged_iter"],
                             last_plotted_iter=run["iters"][-1],
                             final_residual=f"{run['err'][-1]:.6e}",
                             n_records=len(run["iters"]),
                             zero_records=run["zeros"]))
        underflowed = [r for r in res if runs[(prec, r)]["zeros"]]
        if underflowed:
            for r in underflowed:
                run = runs[(prec, r)]
                print(f"          Re={r}: update reached EXACTLY ZERO -- "
                      f"{run['zeros']} record(s) from iteration "
                      f"{run['iters'][-1]:,} to {run['converged_iter']:,} cannot "
                      f"be drawn on a log axis and are marked instead")

    # Sanity: the two precisions must land on opposite sides of 1e-8, or the
    # figure is not showing what it claims to.
    dp_worst = max(runs[("double", r)]["err"][-1] for _, r in
                   [k for k in runs if k[0] == "double"])
    sp_best = min(runs[("single", r)]["err"][-1] for _, r in
                  [k for k in runs if k[0] == "single"])
    if dp_worst > 1e-10:
        raise SystemExit(f"double never reached 1e-10 (worst {dp_worst:.2e})")
    print(f"[check] double finishes at or below {dp_worst:.2e}; "
          f"single no better than {sp_best:.2e}")
    check_against_index(runs, args.grid, args.index)

    # --- the figure ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")

    any_underflow = False
    for (prec, _), run in sorted(runs.items()):
        ax.plot(run["iters"], run["err"], color=PREC_COLOUR[prec],
                linewidth=0.6, alpha=0.20, zorder=2)
        if run["zeros"]:
            # The curve does not stop here -- it goes to exactly zero, which a log
            # axis cannot render. Mark the last representable point.
            any_underflow = True
            ax.plot(run["iters"][-1], run["err"][-1], marker="x", markersize=7,
                    markeredgewidth=1.6, color=PREC_COLOUR[prec], zorder=5)

    floor = None
    for prec in ("double", "single"):
        iters, med = median_curve(runs, prec)
        ax.plot(iters, med, color=PREC_COLOUR[prec], linewidth=2.0, zorder=4,
                solid_capstyle="round")
        if prec in POINT_TOL:
            ax.axhline(POINT_TOL[prec], color=PREC_COLOUR[prec], linestyle=":",
                       linewidth=1.0, alpha=0.8, zorder=1)
        if prec == "single":
            k = int(np.argmin(med))
            floor = (iters[k], med[k])

    if floor:
        # The turning point is the whole point of the figure: past it, more
        # iterations make the float32 step norm worse.
        ax.plot(*floor, marker="o", markersize=6, markerfacecolor="none",
                markeredgecolor=figstyle.SIGNAL_RED, markeredgewidth=1.4, zorder=5)
        ax.annotate(f"float32 floor {floor[1]:.1e}\nat {floor[0] / 1e3:.0f}k iterations",
                    xy=floor, textcoords="offset points", xytext=(-52, -52),
                    ha="left", fontsize=8.5, color=figstyle.SIGNAL_RED,
                    arrowprops=dict(arrowstyle="-", color=figstyle.SIGNAL_RED,
                                    linewidth=0.8))

    ax.set_yscale("log")
    ax.set_xlabel("Jacobi iteration")
    ax.set_ylabel("convergence residual (step norm)")

    handles = [Line2D([], [], color=PREC_COLOUR[p], linewidth=2.0,
                      label=PREC_LABEL[p]) for p in ("double", "single")]
    handles.append(Line2D([], [], color=figstyle.GREY, linewidth=0.8, alpha=0.5,
                          label=f"individual Re ({args.expect_re} each)"))
    handles.append(Line2D([], [], color=PREC_COLOUR["double"], linestyle=":",
                          linewidth=1.0, label="double point tolerance ($10^{-11}$)"))
    if any_underflow:
        handles.append(Line2D([], [], color=figstyle.SIGNAL_RED, marker="x",
                              linestyle="none", markeredgewidth=1.6,
                              label="update reaches exactly 0"))
    ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0"))

    figstyle.style_axes(ax)
    figstyle.save(fig, stem, args.outdir)
    figstyle.write_csv(rows, stem, args.outdir)

    print()
    if floor:
        print(f"  Single precision bottoms out at {floor[1]:.2e} after "
              f"{floor[0]:,} iterations and RISES thereafter.")
    print("  The solid line is the median over Reynolds numbers, cut where the")
    print("  shortest run of that precision ends. These are NOT errors against")
    print("  truth -- they are the update norm the solver stops on, and single")
    print("  precision stops on a flat rolling average, not on a level.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
