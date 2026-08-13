"""Figure: does a longer convergence-snapshot ladder help?

Plots the **paired** difference in plateau robust improvement against the 3-rung
sweep, for ladders of 3, 4, 5 and 8 rungs, over 15 leave-one-Re-out folds.

Why paired rather than four absolute plateaus.  The unpaired 95 % intervals
overlap almost completely -- [0.4402, 0.7495] for 4 rungs against
[0.4457, 0.6604] for 8 -- so a plot of absolute plateaus asserts "nothing
separates", which is the opposite of the finding.  All four sweeps hold out an
identical fold partition (the script checks this and refuses to plot otherwise),
so the differences can be taken fold by fold, where the noise largely cancels.
`docs/HANDOFF.md` puts it as: quote the ladder as a curve of paired differences
against snap3, not as four independent plateaus.

The absolute plateau is annotated at each point so nothing is hidden by the
paired scale.

NOTE ON THE STATISTIC.  `diagnostics/paired_cv.py` pairs `best_robust` and
`damped`; it has never paired the *plateau*.  The plateau is the number this
project instructs you to quote (the selected epoch is chosen on validation and
reported on the same split, so it flatters by ~0.05-0.07), hence the figure uses
it -- but that makes the plotted difference a new statistic, not the published
-0.0420.  Both are computed and both go in the sidecar CSV; the caption should
say which it shows.

Run:
    .venv/bin/python scripts/plot_snapshot_ladder.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "machine_learning", "diagnostics"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv_readout  # noqa: E402  -- module-level side effects: none, checked
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# The four rung sweeps, hardcoded.  Do NOT discover these by dataset name: two
# other sweeps share a dataset with a rung and would silently corrupt the figure.
#   14725224            dataset_snap8, but the depth-8 dilation-reach ablation
#   14699919+14709822   dataset_snap3, the --min-side 0 arm, and internally
#                       inconsistent (its resume chunk reverted to min_side=64)
LADDER = {
    3: "14621620,14634553",
    4: "14730726",
    5: "14714355,14720205",
    8: "14722007",
}
BASELINE_RUNGS = 3
EXPECTED_FOLDS = 15


def ci(diffs: list[float]) -> dict:
    """Mean, sd and 95 % CI of a list of paired differences."""
    n = len(diffs)
    m, s = cv_readout.mean(diffs), cv_readout.sd(diffs)
    half = cv_readout.T95.get(n - 1, 1.96) * s / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, mean=m, sd=s, lo=m - half, hi=m + half,
                better=sum(1 for d in diffs if d < 0))


def load_ladder() -> dict[int, dict[int, dict]]:
    """Load each sweep and key its folds by fold index."""
    out = {}
    for rungs, jobs in LADDER.items():
        _, folds = cv_readout.load(jobs)
        if len(folds) != EXPECTED_FOLDS:
            raise SystemExit(
                f"{rungs} rungs ({jobs}): {len(folds)} complete folds, expected "
                f"{EXPECTED_FOLDS}. cv_readout skips folds without shrink.json, so "
                f"this sweep is unfinished -- do not plot it.")
        missing = [f["fold"] for f in folds if f.get("plateau") is None]
        if missing:
            raise SystemExit(
                f"{rungs} rungs: no plateau for fold(s) {missing} (fewer than 10 "
                f"epoch lines in the log).")
        out[rungs] = {f["fold"]: f for f in folds}
    return out


def check_partitions(ladder: dict[int, dict[int, dict]]) -> None:
    """Refuse to pair sweeps that held out different Re on the same fold index."""
    base = ladder[BASELINE_RUNGS]
    for rungs, folds in ladder.items():
        if set(folds) != set(base):
            raise SystemExit(f"{rungs} rungs: fold indices differ from the baseline.")
        for k in sorted(base):
            a, b = base[k]["re"], folds[k]["re"]
            if a is not None and b is not None and a != b:
                raise SystemExit(
                    f"{rungs} rungs, fold {k}: held out {b} but the baseline held "
                    f"out {a}. Different partitions cannot be paired.")
    print(f"[check] partitions identical across {len(ladder)} sweeps, "
          f"{len(base)} folds each")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", default=None, help="default results/figs/")
    ap.add_argument("--name", default="snapshot_ladder", help="output file stem")
    args = ap.parse_args(argv)

    ladder = load_ladder()
    check_partitions(ladder)

    base = ladder[BASELINE_RUNGS]
    order = sorted(base)

    rows, points = [], []
    for rungs in sorted(ladder):
        folds = ladder[rungs]
        plats = [folds[k]["plateau"] for k in order]
        d_plat = ci([folds[k]["plateau"] - base[k]["plateau"] for k in order])
        d_rob = ci([folds[k]["robust"] - base[k]["robust"] for k in order])

        points.append((rungs, d_plat, cv_readout.mean(plats)))
        rows.append(dict(
            rungs=rungs, jobs=LADDER[rungs], n_folds=len(order),
            plateau=round(cv_readout.mean(plats), 4),
            plateau_sd=round(cv_readout.sd(plats), 4),
            paired_plateau_diff=round(d_plat["mean"], 4),
            paired_plateau_sd=round(d_plat["sd"], 4),
            paired_plateau_ci_lo=round(d_plat["lo"], 4),
            paired_plateau_ci_hi=round(d_plat["hi"], 4),
            paired_plateau_folds_better=d_plat["better"],
            paired_robust_diff=round(d_rob["mean"], 4),
            paired_robust_ci_lo=round(d_rob["lo"], 4),
            paired_robust_ci_hi=round(d_rob["hi"], 4),
            paired_robust_folds_better=d_rob["better"],
        ))

    print()
    print(f"  {'rungs':>5} {'plateau':>8} {'d(plateau)':>11} "
          f"{'95% CI':>20} {'better':>7} {'d(best_robust)':>15}")
    for r in rows:
        interval = f"[{r['paired_plateau_ci_lo']:+.4f}, {r['paired_plateau_ci_hi']:+.4f}]"
        print(f"  {r['rungs']:>5} {r['plateau']:>8.4f} "
              f"{r['paired_plateau_diff']:>+11.4f} {interval:>20} "
              f"{r['paired_plateau_folds_better']:>4}/{r['n_folds']} "
              f"{r['paired_robust_diff']:>+15.4f}")
    print()
    print("  Separated where the interval excludes zero. The paired re-run noise")
    print("  floor is sigma = 0.019, so read any difference against that too.")

    # --- the figure ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")

    ax.axhline(0.0, color=figstyle.GREY, linestyle="--", linewidth=1.0, zorder=1)

    xs = [p[0] for p in points]
    for rungs, d, plateau in points:
        is_base = rungs == BASELINE_RUNGS
        colour = figstyle.GREY if is_base else figstyle.ROOT_BLUE
        if not is_base:
            # sigma of the paired differences: the light band behind
            ax.errorbar(rungs, d["mean"], yerr=d["sd"], fmt="none", ecolor=colour,
                        elinewidth=7, alpha=0.22, capsize=0, zorder=2)
        # 95 % CI: the capped bar in front
        ax.errorbar(rungs, d["mean"], yerr=(d["hi"] - d["lo"]) / 2 if not is_base else 0,
                    fmt="o", color=colour, ecolor=colour, elinewidth=1.6,
                    capsize=5, markersize=7,
                    markerfacecolor=colour if not is_base else "none", zorder=3)
        # Absolute plateaus as a header row rather than beside each point: the
        # error bars are tall enough that per-point labels collide with them.
        ax.text(rungs, 0.95, f"{plateau:.4f}", transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=9, color=colour)

    ax.set_xlabel("convergence-snapshot rungs per run")
    ax.set_ylabel("paired $\\Delta$ plateau vs 3 rungs")
    ax.set_xticks(xs)
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)

    lo = min(d["mean"] - d["sd"] for _, d, _ in points)
    hi = max(d["mean"] + d["sd"] for _, d, _ in points)
    span = hi - lo
    # Headroom at the top for the plateau label row, a little at the bottom.
    ax.set_ylim(lo - 0.12 * span, hi + 0.32 * span)
    ax.text(0.015, 0.95, "plateau", transform=ax.transAxes,
            ha="left", va="center", fontsize=9, color=figstyle.GREY)

    ax.annotate("better", xy=(0.015, 0.06), xycoords="axes fraction",
                fontsize=9, color=figstyle.GREY)
    ax.annotate("", xy=(0.03, 0.03), xytext=(0.03, 0.15), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=figstyle.GREY, linewidth=1.0))
    ax.annotate("3 rungs = reference", xy=(BASELINE_RUNGS, 0),
                textcoords="offset points", xytext=(10, -14),
                fontsize=8, color=figstyle.GREY)

    figstyle.style_axes(ax)
    figstyle.save(fig, args.name, args.outdir)
    figstyle.write_csv(rows, args.name, args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
