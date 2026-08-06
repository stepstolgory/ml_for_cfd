"""Read the capacity sweep: does width matter, and by more than the noise?

    python diagnostics/capacity_readout.py                 # newest capacity sweep
    python diagnostics/capacity_readout.py --job 14551943

Every width in the sweep is cross-validated over the SAME folds, so the comparison is
paired: the quantity that matters is the spread of the per-fold DIFFERENCES, not the
spread of the raw scores. That distinction is the whole point of running it this way.
Unpaired, the noise floor is ~2 sd = 0.43 and nothing here would separate; paired, the
fold-to-fold variation cancels and much smaller effects become visible.

Reads best.json/shrink.json per run plus the job log for the per-epoch curve, so the
plateau (which is NOT selected on the split it is reported on) can be quoted beside the
selected number. See docs/model_fixes_explained.md 3.13.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)
GRIDS = ["64", "128", "256", "512", "1024"]
T95 = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093}


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def natural_key(text) -> list:
    """f8 before f10. See collect_runs.natural_key for why plain string sort is wrong."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


def load(job=None):
    """Gather a capacity sweep, keyed on (width, fold) rather than fold alone.

    A capacity job trains several widths inside one SLURM job, so its run directories
    are `<job>_w<W>_cv<K>f<N>` and both width and fold have to come out of the name.
    That is the difference from `cv_readout.load`, and the reason `paired_cv.py` needs
    `--baseline-tag`/`--candidate-tag` for these: without it, twenty directories would
    collapse onto five fold indices.

    Sorted with `natural_key` for the same reason as everywhere else -- a plain string
    sort puts `f10` before `f8`, and `dirs[-1]` picks the job when `job` is omitted.
    """
    dirs = sorted(glob.glob(os.path.join(ML, "runs", f"{job or '*'}_w*_cv*f*")),
                  key=natural_key)
    if not dirs:
        raise SystemExit("No capacity-sweep run directories found (…_w<W>_cv<K>f<N>)")
    if job is None:
        job = os.path.basename(dirs[-1]).split("_")[0]
        dirs = [d for d in dirs if os.path.basename(d).startswith(job)]

    # Per-epoch robust curves, keyed (width, fold), from the [cap] banners in the log.
    curves, trains = {}, {}
    log = os.path.join(ML, "logs", f"cfd-capacity-gpu-{job}.out")
    if os.path.exists(log):
        key = None
        for ln in open(log, errors="replace"):
            m = re.search(r"\[cap\] width (\d+)\s+fold (\d+)", ln)
            if m:
                key = (int(m.group(1)), int(m.group(2)))
                curves.setdefault(key, [])
            m = re.search(r"\[epoch\s+\d+/\d+\].*\brobust=([\d.eE+-]+)", ln)
            if m and key:
                curves[key].append(float(m.group(1)))
            m = re.search(r"train robust ([\d.]+)", ln)
            if m and key:
                trains[key] = float(m.group(1))

    runs = {}
    for d in dirs:
        b = os.path.basename(d)
        w = int(re.search(r"_w(\d+)_", b).group(1))
        f = int(re.search(r"f(\d+)$", b).group(1))
        best = json.load(open(os.path.join(d, "best.json")))
        curve = curves.get((w, f), [])
        rec = dict(width=w, fold=f, robust=best["improvement_robust"],
                   epoch=best["epoch"], dAmp=best["amp_log10"],
                   per_grid=[best["per_grid"][g]["imp_med"] for g in GRIDS],
                   train_robust=trains.get((w, f)),
                   plateau=mean(curve[-10:]) if len(curve) >= 10 else None)
        sp = os.path.join(d, "shrink.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            rec["gamma"] = s["gamma"]
            rec["damped"] = s["val_damped"]["improvement_robust"]
        runs.setdefault(w, {})[f] = rec
    return job, runs


def paired(a, b, folds):
    """Per-fold differences a - b over shared folds, with a paired 95% interval."""
    d = [a[f]["robust"] - b[f]["robust"] for f in folds]
    m, s = mean(d), sd(d)
    se = s / math.sqrt(len(d))
    t = T95.get(len(d) - 1, 1.96)
    return d, m, s, m - t * se, m + t * se


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", default=None)
    ap.add_argument("--baseline", type=int, default=64,
                    help="Width to compare the others against (default 64).")
    args = ap.parse_args(argv)
    job, runs = load(args.job)
    widths = sorted(runs)

    print(f"Capacity sweep {job}: widths {widths}\n")
    print("=" * 78)
    print("1. PER WIDTH")
    print("=" * 78)
    print(f"  {'width':>6} {'n':>3} {'robust':>17} {'plateau':>17} {'damped':>9} "
          f"{'train':>7} {'val/train':>10}")
    for w in widths:
        r = runs[w]
        folds = sorted(r)
        rob = [r[f]["robust"] for f in folds]
        pl = [r[f]["plateau"] for f in folds if r[f]["plateau"] is not None]
        dm = [r[f]["damped"] for f in folds if r[f].get("damped") is not None]
        tr = [r[f]["train_robust"] for f in folds if r[f]["train_robust"]]
        gap = mean([r[f]["robust"] / r[f]["train_robust"] for f in folds
                    if r[f]["train_robust"]]) if tr else float("nan")
        print(f"  {w:>6} {len(folds):>3} {mean(rob):>8.4f} +-{sd(rob):<6.4f} "
              f"{(mean(pl) if pl else float('nan')):>8.4f} "
              f"+-{(sd(pl) if len(pl) > 1 else float('nan')):<6.4f} "
              f"{(mean(dm) if dm else float('nan')):>9.4f} "
              f"{(mean(tr) if tr else float('nan')):>7.4f} {gap:>10.2f}")

    base = args.baseline
    if base not in runs:
        print(f"\n  (no width {base} in this sweep; skipping the paired section)")
        return 0

    print()
    print("=" * 78)
    print(f"2. PAIRED AGAINST WIDTH {base} — the comparison this sweep was built for")
    print("=" * 78)
    print("  Positive = WORSE than the baseline (higher improvement ratio is worse).")
    print()
    for w in widths:
        if w == base:
            continue
        folds = sorted(set(runs[w]) & set(runs[base]))
        d, m, s, lo, hi = paired(runs[w], runs[base], folds)
        verdict = ("WORSE than " if lo > 0 else
                   "BETTER than " if hi < 0 else "not separated from ")
        print(f"  width {w:>3} vs {base}: per-fold {[round(x, 3) for x in d]}")
        print(f"  {'':>16} mean {m:+.4f} +- {s:.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
              f"   -> {verdict}{base}")
        same = sum(1 for x in d if (x > 0) == (m > 0))
        print(f"  {'':>16} {same}/{len(d)} folds agree on the sign")
        print()

    print("=" * 78)
    print("3. COST")
    print("=" * 78)
    print("  Width is roughly quadratic in time. Any width that is 'not separated' from")
    print("  a cheaper one should lose on cost, not be called a tie.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
