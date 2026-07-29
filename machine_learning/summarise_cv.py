"""Pool the per-fold best.json files from a cross-validation sweep.

    python summarise_cv.py runs/*_cv5f*/best.json

The point of the sweep is an error bar, so this reports spread as prominently as
central tendency. Two numbers matter and they answer different questions:

  * the ACROSS-FOLD spread of the robust metric says how much of a difference between
    two configurations is real. Job 14545701's own plateau moved by +-0.05 between
    epochs, so anything smaller than the spread here is noise.
  * the per-grid pooled median says whether a grid genuinely fails. 14545701 put 256^2
    at 1.04 and 1024^2 at 0.94 on 4 samples each; pooled across 5 folds each grid has
    15, and a grid that is above 1.0 in most folds is failing for real.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def load(paths):
    runs = []
    for p in paths:
        try:
            with open(p) as fh:
                d = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  skipping {p}: {exc}", file=sys.stderr)
            continue
        d["_path"] = p
        d["_tag"] = os.path.basename(os.path.dirname(p))
        runs.append(d)
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("best_json", nargs="+", help="runs/*_cv5f*/best.json")
    args = ap.parse_args(argv)

    runs = load(args.best_json)
    if not runs:
        print("No readable best.json files.", file=sys.stderr)
        return 1

    print(f"{len(runs)} folds\n")
    print(f"  {'fold':<22} {'epoch':>6} {'robust':>8} {'mean':>8} {'dAmp':>7}")
    print("  " + "-" * 55)
    for r in sorted(runs, key=lambda d: d["_tag"]):
        print(f"  {r['_tag']:<22} {r['epoch']:>6} {r['improvement_robust']:>8.4f} "
              f"{r['improvement']:>8.4f} {r['amp_log10']:>7.3f}")

    rob = np.array([r["improvement_robust"] for r in runs])
    mean = np.array([r["improvement"] for r in runs])
    print("  " + "-" * 55)
    print(f"  {'mean +- sd':<22} {'':>6} {rob.mean():>8.4f} {mean.mean():>8.4f}")
    print(f"  {'':<22} {'':>6} {'+-' + format(rob.std(ddof=1), '.4f'):>8} "
          f"{'+-' + format(mean.std(ddof=1), '.4f'):>8}")
    print(f"  {'min / max':<22} {'':>6} {rob.min():.4f} / {rob.max():.4f}")

    # Per grid, pooled. A grid is only "failing" if it fails in most folds.
    grids = sorted({int(g) for r in runs for g in r["per_grid"]})
    print()
    print("  per grid (median improvement per fold; >1.0 means the correction hurts)")
    header = "  " + f"{'fold':<22}" + "".join(f"{g:>9}" for g in grids)
    print(header)
    print("  " + "-" * (22 + 9 * len(grids)))
    for r in sorted(runs, key=lambda d: d["_tag"]):
        row = "".join(
            f"{r['per_grid'][str(g)]['imp_med']:>9.3f}" if str(g) in r["per_grid"]
            else f"{'-':>9}"
            for g in grids
        )
        print(f"  {r['_tag']:<22}{row}")

    print("  " + "-" * (22 + 9 * len(grids)))
    for label, fn in (("median", np.median), ("mean", np.mean), ("sd", lambda v: np.std(v, ddof=1))):
        row = ""
        for g in grids:
            vals = [r["per_grid"][str(g)]["imp_med"] for r in runs if str(g) in r["per_grid"]]
            row += f"{fn(vals):>9.3f}" if len(vals) > 1 else f"{'-':>9}"
        print(f"  {label:<22}{row}")

    row = ""
    for g in grids:
        vals = [r["per_grid"][str(g)]["imp_med"] for r in runs if str(g) in r["per_grid"]]
        row += f"{sum(v > 1.0 for v in vals):>6}/{len(vals):<3}"
    print(f"  {'folds where it hurts':<22}{row}")

    print()
    sd = rob.std(ddof=1)
    print(f"  Across-fold sd of the robust metric is {sd:.4f}. Treat any comparison")
    print(f"  between configurations smaller than about {2 * sd:.3f} as unresolved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
