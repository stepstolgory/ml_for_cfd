#!/usr/bin/env python3
"""
Compare single- vs double-precision runs from an ``inputs.dat`` metadata file.

``inputs.dat`` records one row per run with (among others) the columns
``precision`` (32 = single, 64 = double), ``scale`` (grid scale factor),
``re`` (Reynolds number), ``numiter`` (iterations to converge) and ``time``
(wall-clock seconds). This script groups the runs by precision and Reynolds
number and plots, against the scale factor:

  1. wall-clock runtime,
  2. iterations to converge,
  3. time per iteration, and
  4. single/double ratios for runtime and iterations.

Each Reynolds number gets its own colour; double precision is drawn with solid
lines / round markers and single precision with dashed lines / square markers.
With a single Reynolds number present this reduces to the original two-curve
plot.

By default the figure is shown interactively; pass ``--outdir`` and/or
``--name`` to save it where you want.

Examples:
  python plot_precision.py mpi_scale_results/inputs.dat
  python plot_precision.py inputs.dat --outdir figs --name precision_sweep
  python plot_precision.py inputs.dat --re 100 400 1000   # only these Re
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SINGLE, DOUBLE = 32, 64
NUMERIC_COLUMNS = ("run_number", "precision", "n_ranks",
                   "numiter", "scale", "re", "time")

# Double = solid line + round marker, single = dashed line + square marker.
PREC_STYLE = {
    DOUBLE: dict(linestyle="-", marker="o"),
    SINGLE: dict(linestyle="--", marker="s"),
}
PREC_LABEL = {DOUBLE: "double (64-bit)", SINGLE: "single (32-bit)"}


def load_inputs(path: str) -> pd.DataFrame:
    """Load an inputs.dat metadata table, coercing the numeric columns."""
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    if not df[df.converged == 'F'].empty:
        df = df.drop(df[df.converged == 'F'].index)
        print("Dropped runs:\n", df["run_number"].to_string(index=False))
    df.columns = [str(c).strip() for c in df.columns]
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    missing = {"precision", "scale", "numiter", "time"} - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required column(s) {sorted(missing)}; "
            f"found {list(df.columns)}."
        )
    if "re" not in df.columns:
        df["re"] = 0.0     # no Reynolds column: treat everything as one group
    return df


def reynolds_values(df: pd.DataFrame) -> list:
    """Sorted list of the Reynolds numbers present (falls back to [0.0])."""
    res = sorted(df["re"].dropna().unique())
    return res if res else [0.0]


def _fmt_re(re: float) -> str:
    return f"{re:g}"


def _series(df: pd.DataFrame, precision: int, re: float) -> pd.DataFrame:
    """Rows of one precision and Reynolds number, one row per scale, sorted."""
    sub = df[(df["precision"] == precision) & (df["re"] == re)]
    if sub.empty:
        return sub
    return (sub.groupby("scale", as_index=False)[["numiter", "time"]]
               .mean()
               .sort_values("scale"))


def _colours(n: int) -> list:
    """One distinct colour per Reynolds number."""
    if n <= 10:
        cmap = plt.get_cmap("tab10")
        return [cmap(i) for i in range(n)]
    cmap = plt.get_cmap("viridis")
    return [cmap(i / (n - 1)) for i in range(n)]


def _plot_metric(ax, df, res, colours, value_fn, *, ylabel, title, logy=True):
    """Plot one metric vs scale, a curve per (Reynolds number, precision)."""
    for re, colour in zip(res, colours):
        for prec in (DOUBLE, SINGLE):
            s = _series(df, prec, re)
            if s.empty:
                continue
            ax.plot(s["scale"], value_fn(s), color=colour, markersize=5,
                    **PREC_STYLE[prec])
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("scale factor")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)


def _plot_ratio(ax, df, res, colours):
    """Single/double runtime (solid) and iteration (dashed) ratios vs scale."""
    for re, colour in zip(res, colours):
        single = _series(df, SINGLE, re).set_index("scale")
        double = _series(df, DOUBLE, re).set_index("scale")
        common = sorted(set(single.index) & set(double.index))
        if not common:
            continue
        time_ratio = [single.loc[s, "time"] / double.loc[s, "time"] for s in common]
        iter_ratio = [single.loc[s, "numiter"] / double.loc[s, "numiter"] for s in common]
        ax.plot(common, time_ratio, color=colour, linestyle="-",
                marker="o", markersize=5)
        ax.plot(common, iter_ratio, color=colour, linestyle="--",
                marker="x", markersize=6)
    ax.axhline(1.0, color="grey", ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("scale factor")
    ax.set_ylabel("single / double ratio")
    ax.set_title("Single relative to double (below 1 = single cheaper)")
    ax.grid(True, which="both", alpha=0.3)


def make_figure(df: pd.DataFrame, suptitle: str | None = None):
    """Build the 2x2 single-vs-double comparison figure. Returns the figure."""
    if df[df["precision"] == SINGLE].empty or df[df["precision"] == DOUBLE].empty:
        raise ValueError(
            "Need both single (precision=32) and double (precision=64) runs to "
            "compare; check the inputs file (and any --re filter)."
        )

    res = reynolds_values(df)
    colours = _colours(len(res))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    _plot_metric(axes[0, 0], df, res, colours,
                 lambda s: s["time"],
                 ylabel="runtime [s]", title="Wall-clock runtime")
    _plot_metric(axes[0, 1], df, res, colours,
                 lambda s: s["numiter"],
                 ylabel="iterations to converge", title="Iterations to converge")
    _plot_metric(axes[1, 0], df, res, colours,
                 lambda s: s["time"] / s["numiter"] * 1e3,
                 ylabel="time per iteration [ms]", title="Time per iteration")
    _plot_ratio(axes[1, 1], df, res, colours)

    # Legends: Reynolds colour key, precision style key, ratio metric key.
    re_handles = [Line2D([0], [0], color=c, lw=2, label=f"Re = {_fmt_re(re)}")
                  for re, c in zip(res, colours)]
    prec_handles = [Line2D([0], [0], color="black", markersize=5,
                           label=PREC_LABEL[p], **PREC_STYLE[p])
                    for p in (DOUBLE, SINGLE)]
    ratio_handles = [
        Line2D([0], [0], color="black", ls="-", marker="o",
               label="runtime  single/double"),
        Line2D([0], [0], color="black", ls="--", marker="x",
               label="iterations  single/double"),
    ]
    axes[0, 0].legend(handles=re_handles, title="Reynolds number", fontsize=8)
    axes[0, 1].legend(handles=prec_handles, fontsize=8)
    axes[1, 1].legend(handles=ratio_handles, fontsize=8)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()
    return fig


def print_summary(df: pd.DataFrame) -> None:
    """Print a per-Reynolds, per-scale comparison table to stdout."""
    for re in reynolds_values(df):
        single = _series(df, SINGLE, re).set_index("scale")
        double = _series(df, DOUBLE, re).set_index("scale")
        common = sorted(set(single.index) & set(double.index))
        print(f"\nRe = {_fmt_re(re)}")
        if not common:
            print("  (no scales with both single and double runs)")
            continue
        print(f"{'scale':>6} {'iter(s)':>10} {'iter(d)':>10} "
              f"{'time(s)':>10} {'time(d)':>10} {'t s/d':>7} {'it s/d':>7}")
        for s in common:
            ts, td = single.loc[s, "time"], double.loc[s, "time"]
            its, itd = single.loc[s, "numiter"], double.loc[s, "numiter"]
            print(f"{s:>6g} {its:>10.0f} {itd:>10.0f} "
                  f"{ts:>10.4g} {td:>10.4g} {ts/td:>7.3f} {its/itd:>7.3f}")


def resolve_output(inputs_path: str, outdir, name) -> str:
    """Build the output PNG path from --outdir / --name, filling in defaults."""
    directory = outdir if outdir is not None else (os.path.dirname(inputs_path) or ".")
    base = name if name is not None else "precision_comparison"
    if not base.lower().endswith(".png"):
        base += ".png"
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, base)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare single vs double precision runs from inputs.dat.")
    parser.add_argument("inputs", nargs="?", default="inputs.dat",
                        help="path to the inputs.dat metadata file "
                             "(default: ./inputs.dat)")
    parser.add_argument("--re", nargs="+", type=float, metavar="RE",
                        help="only plot these Reynolds number(s) "
                             "(default: all present in the file)")
    parser.add_argument("--outdir", metavar="DIR",
                        help="directory to save the figure into "
                             "(default: alongside the inputs file)")
    parser.add_argument("-o", "--name", metavar="NAME",
                        help="output file name, with or without .png "
                             "(default: precision_comparison)")
    parser.add_argument("--title", help="figure suptitle")
    parser.add_argument("--dpi", type=int, default=150,
                        help="resolution when saving (default: 150)")
    args = parser.parse_args(argv)

    df = load_inputs(args.inputs)
    if args.re is not None:
        df = df[df["re"].isin(args.re)]
        if df.empty:
            raise SystemExit(f"No runs with Reynolds number in {args.re}.")

    suptitle = args.title or f"Single vs double precision ({os.path.basename(args.inputs)})"
    fig = make_figure(df, suptitle=suptitle)
    print_summary(df)

    if args.outdir is not None or args.name is not None:
        out = resolve_output(args.inputs, args.outdir, args.name)
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"saved {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
