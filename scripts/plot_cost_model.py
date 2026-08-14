"""Figure: what a single-precision solve plus the learned correction costs, against
a straight double-precision solve.

Stacked bars per grid -- the SP solve with model inference stacked on top, DP
alongside -- for every grid in the sweep, so the regime where the method LOSES
stays visible.  It loses below 256^2, and that is a real result about the
stopping rules rather than a failure of the model: the SP window test overshoots
at small grids, running 30 000 iterations at 32^2 against DP's 2 761.

INPUT.  A JSON written by `machine_learning/diagnostics/cost_model.py --json`.
The solver columns in it are ARCHER2 wall times read from the sweep index, so
they are correct wherever the script ran; only the inference column is measured
on the host.  **This script therefore refuses a JSON whose inference was not
timed on a GPU**, because the deployed correction runs on a GPU and a CPU-timed
inference column silently changes the headline ratio.  `--provisional` overrides
that for a draft and stamps the figure so the draft cannot be mistaken for the
final one.

    # on ARCHER2, then copy the JSON back
    python machine_learning/diagnostics/cost_model.py --device cuda --json cost_gpu.json
    # locally
    .venv/bin/python scripts/plot_cost_model.py --json cost_gpu.json

TWO CAVEATS THAT BELONG IN THE CAPTION:
  * Never quote a speedup without the accuracy line beside it.  A corrected SP
    field is not a DP field -- at the plateau it retains ~0.55 of the SP error.
    The claim is "cheaper and closer", never "the same answer, faster".
  * The solver times are 512-rank wall times; inference is a single GPU.  That is
    not wrong, but it is not like for like unless said aloud.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(path: str, provisional: bool) -> dict:
    if not os.path.exists(path):
        raise SystemExit(
            f"no cost JSON at {path}.\n"
            f"Generate it on ARCHER2 (the deployed correction runs on a GPU):\n"
            f"  python machine_learning/diagnostics/cost_model.py "
            f"--device cuda --json <path>\n"
            f"then copy it back. Use --provisional with a locally-timed file only "
            f"for a draft.")
    with open(path) as handle:
        payload = json.load(handle)

    meta = payload["meta"]
    device = meta.get("device", "?")
    if device == "cpu" and not provisional:
        raise SystemExit(
            f"{path} timed inference on CPU (host {meta.get('host', '?')}).\n"
            f"The deployed correction runs on a GPU, so a CPU inference column "
            f"would understate the method and the speedup column would not be "
            f"quotable. Re-run cost_model.py with --device cuda on ARCHER2, or "
            f"pass --provisional to draw a clearly-stamped draft.")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=os.path.join(
        figstyle.FIGS_DIR, "cost_model_gpu.json"),
        help="Output of cost_model.py --json, timed on the GPU.")
    ap.add_argument("--provisional", action="store_true",
                    help="Accept a CPU-timed file and stamp the figure as a draft.")
    ap.add_argument("--outdir", default=None, help="default results/figs/")
    ap.add_argument("--name", default="cost_model", help="output file stem")
    args = ap.parse_args(argv)

    payload = load(args.json, args.provisional)
    meta, table = payload["meta"], payload["table"]
    table.sort(key=lambda r: r["grid"])

    print(f"[in]  {os.path.abspath(args.json)}")
    print(f"      inference on {meta.get('device')} "
          f"({meta.get('gpu') or meta.get('host')}), sweep {meta.get('dataset')}")
    print()
    print(f"  {'grid':>6}{'SP':>9}{'DP':>9}{'infer':>9}{'SP+inf':>9}{'speedup':>9}")
    for r in table:
        print(f"  {r['grid']:>6}{r['sp']:>9.2f}{r['dp']:>9.2f}{r['infer']:>9.3f}"
              f"{r['sp_plus_infer']:>9.2f}{r['speedup']:>8.2f}x")

    grids = [r["grid"] for r in table]
    x = np.arange(len(grids), dtype=float)
    width = 0.38

    fig, ax = plt.subplots(figsize=(7.6, 4.9), layout="constrained")

    ax.bar(x - width / 2, [r["sp"] for r in table], width,
           color=figstyle.SIGNAL_RED, label="single-precision solve")
    # On a GPU the inference segment is a fraction of a percent of the SP solve, so
    # it is sub-pixel and the legend would otherwise point at a blank swatch. Say the
    # magnitude in the label: "too small to see" is the finding, not a drawing bug.
    share = max(r["infer"] / r["sp"] for r in table)
    infer_label = ("model inference" if share > 0.02
                   else f"model inference ($\\leq${share:.1%} of SP, not visible)")
    ax.bar(x - width / 2, [r["infer"] for r in table], width,
           bottom=[r["sp"] for r in table],
           color=figstyle.SIGNAL_RED, alpha=0.35, hatch="///",
           edgecolor=figstyle.SIGNAL_RED, label=infer_label)
    ax.bar(x + width / 2, [r["dp"] for r in table], width,
           color=figstyle.ROOT_BLUE, label="double-precision solve")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"${g}^2$" for g in grids])
    ax.set_xlabel("grid")
    ax.set_ylabel("wall time per run (s)")

    # The crossover is the single most important feature: left of it the method
    # costs more than the thing it replaces.
    crossover = next((i for i, r in enumerate(table) if r["speedup"] > 1.0), None)
    if crossover is not None:
        edge = crossover - 0.5
        ax.axvline(edge, color=figstyle.GREY, linestyle="--", linewidth=1.1, zorder=1)
        ax.text(edge - 0.06, 0.97, "DP cheaper  ", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=8.5, color=figstyle.GREY)
        ax.text(edge + 0.06, 0.97, "  SP + correction cheaper",
                transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=8.5, color=figstyle.GREEN)

    # Speedup above each pair, so the bars carry the ratio without a second axis.
    top = max(r["dp"] for r in table)
    for xi, r in zip(x, table):
        good = r["speedup"] > 1.0
        ax.text(xi, max(r["dp"], r["sp_plus_infer"]) * 1.35, f"{r['speedup']:.2f}x",
                ha="center", va="bottom", fontsize=8.5,
                color=figstyle.GREEN if good else figstyle.GREY)
    ax.set_ylim(top=top * 12)

    best = max(table, key=lambda r: r["dp"] - r["sp_plus_infer"])
    saving = best["dp"] - best["sp_plus_infer"]
    # The ceiling is the DP/SP solve ratio, i.e. the speedup with inference free.
    # How much of that headroom inference eats is the number that says whether
    # optimising it is worth any effort.
    ceiling = best["dp"] / best["sp"]
    eaten = best["infer"] / (best["dp"] - best["sp"])
    note = (f"at ${best['grid']}^2$: saves {saving:.0f} s/run, "
            f"{best['speedup']:.2f}$\\times$ against a {ceiling:.2f}$\\times$ ceiling\n"
            f"inference uses {eaten:.1%} of the available headroom\n"
            f"{meta['train_hours']:.0f} GPU-h training "
            f"$\\approx$ {meta['train_hours'] * 3600 / saving:,.0f} runs to break even")
    # Under the legend, not at the bottom: on a log axis every bar runs to the
    # axis floor, so bottom-left text lands on top of the 32^2 pair.
    ax.text(0.015, 0.70, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, color=figstyle.GREY)

    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

    if meta.get("device") == "cpu":
        ax.text(0.5, 0.5, "PROVISIONAL\ninference timed on CPU",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=26, color=figstyle.SIGNAL_RED, alpha=0.20,
                rotation=24, zorder=10)

    figstyle.style_axes(ax, grid=False)
    ax.grid(True, axis="y", which="major", alpha=figstyle.GRID_ALPHA, linewidth=0.6)
    figstyle.save(fig, args.name, args.outdir)

    rows = [dict(grid=r["grid"], ranks=r["ranks"], sp_s=round(r["sp"], 3),
                 dp_s=round(r["dp"], 3), infer_s=round(r["infer"], 4),
                 sp_plus_infer_s=round(r["sp_plus_infer"], 3),
                 speedup=round(r["speedup"], 3),
                 sp_iters=r["sp_iters"], dp_iters=r["dp_iters"],
                 infer_device=meta.get("device"),
                 infer_host=meta.get("gpu") or meta.get("host"))
            for r in table]
    figstyle.write_csv(rows, args.name, args.outdir)

    print()
    print(f"  Improvement ratio {meta['improvement']:.4f}: the corrected field retains")
    print(f"  {meta['improvement'] * 100:.0f} % of the SP error. 'Cheaper and closer',")
    print("  never 'the same answer, faster'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
