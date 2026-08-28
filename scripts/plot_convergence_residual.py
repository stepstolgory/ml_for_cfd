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
DEFAULT_LOG = os.path.join(
    REPO_ROOT, "machine_learning", "logs", "cfd_dataset_14713197.out"
)

# `=== nrun=138  prec=single  re=1  scale=32  grid=1024^2  ntasks=512 ... ===`
HEADER = re.compile(
    r"^=== nrun=(?P<nrun>\d+)\s+prec=(?P<prec>\w+)\s+re=(?P<re>\S+)\s+"
    r"scale=(?P<scale>\d+)\s+grid=(?P<grid>\d+)\^2"
)

# double: ` completed iteration  1000 , error =  3.084E-3`
# single: ` completed iteration  1000 , error =  1.075E-3 , rolling avg =  3.951E-3`
# One pattern for both -- the rolling average is the window-mode stopping test and
# is deliberately ignored, so the two precisions are plotted on one definition.
ITER = re.compile(
    r"completed iteration\s+(?P<iter>\d+)\s*,\s*error\s*=\s*(?P<err>[-+0-9.eEdD]+)"
)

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
                    current = runs.setdefault(
                        key,
                        {
                            "iters": [],
                            "err": [],
                            "zeros": 0,
                            "converged_iter": None,
                            "nrun": int(head["nrun"]),
                        },
                    )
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
                bad.append(
                    f"{prec} Re={row['re']}: log {run['converged_iter']:,} "
                    f"vs index {int(row[column]):,}"
                )
    if bad:
        raise SystemExit(
            "[check] log and index disagree on iteration counts:\n  " + "\n  ".join(bad)
        )
    print(
        f"[check] {checked} iteration counts agree with {os.path.basename(index_csv)}"
    )


def median_curve(runs: dict, prec: str):
    """Median residual over the Re still running at each iteration.

    Returns (iters, median, n_alive, n_total).

    This used to stop at the SHORTEST run so the median was always over the same
    population.  That truncated the double-precision line at 1.74M iterations with
    a value of 5.1e-11, implying double stalls an order of magnitude above its
    tolerance -- when in fact all 17 runs finish at 1.00-1.04e-11.  The cut landed
    where 16 of the 17 were still descending, so the median there was dominated by
    unfinished runs and the figure never showed the convergence it was drawn to
    show.

    A run that has CONVERGED is held at its final residual rather than dropped from
    the population.  Dropping was tried first and is much worse: finished runs sit
    at the BOTTOM of the distribution, so removing one lifts the median, and the
    line develops a sawtooth that climbs -- the double median appeared to rise from
    1.5e-11 back to 1.2e-9, and the single median collapsed to whatever lone run
    was still going.  Holding is also the more faithful statement: the run has
    reached its fixed point and stopped there, so its residual for the rest of the
    figure IS its converged value.  np.interp clamps at the ends, which does this.

    `n_alive` counts the runs still genuinely iterating, so the caller can draw the
    stretch where some have already stopped differently rather than hiding it.
    """
    series = [r for (p, _), r in runs.items() if p == prec]
    n_total = len(series)
    grid_iters = sorted({i for r in series for i in r["iters"]})
    med, alive = [], []
    for it in grid_iters:
        med.append(
            float(np.median([np.interp(it, r["iters"], r["err"]) for r in series]))
        )
        alive.append(sum(1 for r in series if r["iters"][-1] >= it))
    return grid_iters, med, alive, n_total


GRID_ORDER = [32, 64, 128, 256, 512, 1024]


def grid_shade(base_hex: str, frac: float):
    """Base colour mixed towards white; frac 0 = coarsest grid, 1 = finest.

    Precision stays on colour (blue/red, as in the single-grid figure) so the
    headline comparison survives at a glance; grid rides on lightness instead,
    which reads as a refinement ramp rather than as six unrelated categories.
    """
    import matplotlib.colors as mcolors

    rgb = np.array(mcolors.to_rgb(base_hex))
    white = np.array([1.0, 1.0, 1.0])
    return tuple(white + (rgb - white) * (0.28 + 0.72 * frac))


def plot_all_grids(args):
    """Every grid on one axes: the median residual per (precision, grid).

    The individual-Re curves that the single-grid figure draws faintly are
    dropped here.  Six grids times two precisions times 17 Reynolds numbers is
    204 lines, which would be a wash of colour saying nothing; what survives is
    the median per (precision, grid), which is what the resolution question
    actually needs.

    The x axis goes log.  On a linear axis scaled to the 1024^2 runs the coarse
    grids collapse into a vertical line at the origin, because they converge two
    or three decades sooner.
    """
    grids = [int(g) for g in args.grids.split(",")]
    allow_coarse = (
        {int(g) for g in args.allow_coarse.split(",")} if args.allow_coarse else set()
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.4), layout="constrained")
    rows = []
    summary = []

    for position, grid in enumerate(grids):
        runs = parse_log(args.log, grid)
        if not runs:
            raise SystemExit(f"no {grid}^2 runs found in {args.log}")
        frac = position / max(len(grids) - 1, 1)

        for prec in ("double", "single"):
            res = sorted(re_ for (p, re_) in runs if p == prec)
            if args.expect_re and len(res) != args.expect_re:
                raise SystemExit(
                    f"{prec}: {len(res)} Reynolds numbers at {grid}^2, expected "
                    f"{args.expect_re}. Refusing to plot a partial sweep."
                )
            # Same guard the single-grid path applies. Dropping it here would let
            # the figure show grids whose double runs never reached tolerance: at
            # 32^2 and 64^2 the runs finish in a few thousand iterations while
            # residuals are only logged every 1000, so the last logged value sits
            # well above the converged one and the curve understates convergence.
            if prec == "double":
                dp_worst_here = max(runs[(prec, r)]["err"][-1] for r in res)
                if dp_worst_here > 1e-10:
                    if grid in allow_coarse:
                        # Opted in explicitly. At 64^2 the double runs finish in
                        # 9k-16k iterations against a 1e-11 point tolerance while
                        # residuals are logged every 1000, so the last *logged*
                        # value can sit a full interval above the converged one --
                        # the median floor is 3.1e-11, i.e. it did converge. The
                        # curve's right-hand endpoint is therefore pessimistic and
                        # that belongs in the caption.
                        print(
                            f"[warn] {grid}^2: double's worst final logged "
                            f"residual is {dp_worst_here:.2e}, above the 1e-10 "
                            f"guard. Allowed via --allow-coarse; the endpoint is "
                            f"limited by the 1000-iteration log interval, not by "
                            f"precision."
                        )
                    else:
                        raise SystemExit(
                            f"double never reached 1e-10 at {grid}^2 "
                            f"(worst {dp_worst_here:.2e}) -- too coarse for the "
                            f"residual log interval. Pass --allow-coarse {grid} "
                            f"if you need this grid and will say so in the caption."
                        )
            iters, med, _alive, _n = median_curve(runs, prec)
            ax.plot(
                iters,
                med,
                color=grid_shade(PREC_COLOUR[prec], frac),
                linewidth=1.9,
                zorder=3 + position,
                solid_capstyle="round",
            )
            summary.append(
                dict(
                    grid=grid,
                    prec=prec,
                    floor=min(med),
                    final=med[-1],
                    last_iter=iters[-1],
                )
            )
            for r in res:
                run = runs[(prec, r)]
                rows.append(
                    dict(
                        grid=grid,
                        precision=prec,
                        re=r,
                        nrun=run["nrun"],
                        converged_iter=run["converged_iter"],
                        last_plotted_iter=run["iters"][-1],
                        final_residual=f"{run['err'][-1]:.6e}",
                        n_records=len(run["iters"]),
                        zero_records=run["zeros"],
                    )
                )
        here = [s for s in summary if s["grid"] == grid]
        dp = next(s for s in here if s["prec"] == "double")
        sp = next(s for s in here if s["prec"] == "single")
        print(
            f"[data] {grid:>5}^2: {len(runs)} runs, "
            f"floor double {dp['floor']:.2e}, single {sp['floor']:.2e}"
        )

    ax.axhline(
        POINT_TOL["double"],
        color=PREC_COLOUR["double"],
        linestyle=":",
        linewidth=1.0,
        alpha=0.8,
        zorder=1,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Jacobi iteration")
    ax.set_ylabel("convergence residual (step norm)")

    prec_handles = [
        Line2D([], [], color=PREC_COLOUR[p], linewidth=2.0, label=PREC_LABEL[p])
        for p in ("double", "single")
    ]
    prec_handles.append(
        Line2D(
            [],
            [],
            color=PREC_COLOUR["double"],
            linestyle=":",
            linewidth=1.0,
            label="double point tolerance ($10^{-11}$)",
        )
    )
    grid_handles = [
        Line2D(
            [],
            [],
            color=grid_shade(figstyle.GREY, i / max(len(grids) - 1, 1)),
            linewidth=2.0,
            label=f"${g}^2$",
        )
        for i, g in enumerate(grids)
    ]
    first = ax.legend(
        handles=prec_handles, loc="lower left", fontsize=9, framealpha=0.9
    )
    ax.add_artist(first)
    ax.legend(
        handles=grid_handles,
        loc="upper right",
        fontsize=8,
        framealpha=0.9,
        title="grid",
        ncol=2,
    )

    figstyle.style_axes(ax)
    stem = args.name or "convergence_residual_all_grids"
    figstyle.save(fig, stem, args.outdir)
    figstyle.write_csv(rows, stem, args.outdir)

    print()
    print("  Median over Reynolds numbers, one line per (precision, grid).")
    print("  Lightest = coarsest grid, darkest = finest. Individual-Re curves are")
    print("  omitted here; the single-grid figure still carries the spread.")
    for s in summary:
        print(
            f"    {s['grid']:>5}^2 {s['prec']:>6}: floor {s['floor']:.3e} "
            f"(last {s['final']:.3e} at {s['last_iter']:,} iterations)"
        )
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--grid", type=int, default=1024)
    ap.add_argument(
        "--grids",
        default=None,
        help="Comma-separated grids to overlay on ONE axes, e.g. "
        "32,64,128,256,512,1024. Overrides --grid.",
    )
    ap.add_argument(
        "--allow-coarse",
        default=None,
        help="Comma-separated grids exempt from the 1e-10 double-convergence "
        "guard, for grids whose endpoint is limited by the residual log "
        "interval rather than by precision. Warns instead of refusing.",
    )
    ap.add_argument(
        "--expect-re",
        type=int,
        default=17,
        help="Reynolds numbers expected per precision (0 disables the check).",
    )
    ap.add_argument(
        "--index",
        default=os.path.join(
            REPO_ROOT, "data", "datasets", "dataset_snap4", "dataset_index.csv"
        ),
        help="Sweep index to cross-check iteration counts against.",
    )
    ap.add_argument("--outdir", default=None, help="default results/figs/")
    ap.add_argument("--name", default=None, help="output file stem")
    args = ap.parse_args(argv)

    if args.grids:
        return plot_all_grids(args)

    stem = args.name or f"convergence_residual_{args.grid}"
    runs = parse_log(args.log, args.grid)
    if not runs:
        raise SystemExit(f"no {args.grid}^2 runs found in {args.log}")

    print(f"[log] {args.log}")
    print(
        f"[data] {args.grid}^2: {len(runs)} runs, "
        f"{sum(len(r['iters']) for r in runs.values())} iteration records"
    )

    rows = []
    for prec in ("double", "single"):
        res = sorted(re_ for (p, re_) in runs if p == prec)
        if args.expect_re and len(res) != args.expect_re:
            raise SystemExit(
                f"{prec}: {len(res)} Reynolds numbers at {args.grid}^2, expected "
                f"{args.expect_re}. Refusing to plot a partial sweep."
            )
        finals = [runs[(prec, r)]["err"][-1] for r in res]
        lasts = [
            runs[(prec, r)]["converged_iter"] or runs[(prec, r)]["iters"][-1]
            for r in res
        ]
        print(
            f"  {prec:>6}: {len(res)} Re, "
            f"iters {min(lasts):,}-{max(lasts):,}, "
            f"final non-zero residual {min(finals):.3e}-{max(finals):.3e}"
        )
        for r in res:
            run = runs[(prec, r)]
            rows.append(
                dict(
                    precision=prec,
                    re=r,
                    nrun=run["nrun"],
                    converged_iter=run["converged_iter"],
                    last_plotted_iter=run["iters"][-1],
                    final_residual=f"{run['err'][-1]:.6e}",
                    n_records=len(run["iters"]),
                    zero_records=run["zeros"],
                )
            )
        underflowed = [r for r in res if runs[(prec, r)]["zeros"]]
        if underflowed:
            for r in underflowed:
                run = runs[(prec, r)]
                print(
                    f"          Re={r}: update reached EXACTLY ZERO -- "
                    f"{run['zeros']} record(s) from iteration "
                    f"{run['iters'][-1]:,} to {run['converged_iter']:,} cannot "
                    f"be drawn on a log axis and are marked instead"
                )

    # Sanity: the two precisions must land on opposite sides of 1e-8, or the
    # figure is not showing what it claims to.
    dp_worst = max(
        runs[("double", r)]["err"][-1] for _, r in [k for k in runs if k[0] == "double"]
    )
    sp_best = min(
        runs[("single", r)]["err"][-1] for _, r in [k for k in runs if k[0] == "single"]
    )
    if dp_worst > 1e-10:
        raise SystemExit(f"double never reached 1e-10 (worst {dp_worst:.2e})")
    print(
        f"[check] double finishes at or below {dp_worst:.2e}; "
        f"single no better than {sp_best:.2e}"
    )
    check_against_index(runs, args.grid, args.index)

    # --- the figure ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")

    any_underflow = False
    for (prec, _), run in sorted(runs.items()):
        ax.plot(
            run["iters"],
            run["err"],
            color=PREC_COLOUR[prec],
            linewidth=0.6,
            alpha=0.20,
            zorder=2,
        )
    for prec in ("double", "single"):
        iters, med, alive, n_total = median_curve(runs, prec)
        # One solid line. The population does change composition once the shorter
        # runs converge (single at 920k, double at 1.74M, where finished runs are
        # held at their final residual) -- that belongs in the caption rather than
        # in a second line style.
        ax.plot(
            iters,
            med,
            color=PREC_COLOUR[prec],
            linewidth=2.0,
            zorder=4,
            solid_capstyle="round",
        )
        if prec in POINT_TOL:
            ax.axhline(
                POINT_TOL[prec],
                color=PREC_COLOUR[prec],
                linestyle=":",
                linewidth=1.0,
                alpha=0.8,
                zorder=1,
            )

    ax.set_yscale("log")
    ax.set_xlabel("Jacobi iteration")
    ax.set_ylabel("convergence residual (step norm)")

    handles = [
        Line2D([], [], color=PREC_COLOUR[p], linewidth=2.0, label=PREC_LABEL[p])
        for p in ("double", "single")
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=figstyle.GREY,
            linewidth=0.8,
            alpha=0.5,
            label=f"individual Re ({args.expect_re} each)",
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            color=PREC_COLOUR["double"],
            linestyle=":",
            linewidth=1.0,
            label="double point tolerance ($10^{-11}$)",
        )
    )
    ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0")
    )

    figstyle.style_axes(ax)
    figstyle.save(fig, stem, args.outdir)
    figstyle.write_csv(rows, stem, args.outdir)

    print()
    print("  The bold line is the median over Reynolds numbers; a run that has")
    print("  converged is held at its final residual, so past 920k (single) and")
    print("  1.74M (double) the median includes stopped runs. NOT errors against")
    print("  truth -- they are the update norm the solver stops on, and single")
    print("  precision stops on a flat rolling average, not on a level.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
