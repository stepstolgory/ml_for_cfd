"""Fit and plot the SP residual against grid size: is it really an N^2 law?

    ../../.venv/bin/python ladder_fit.py
    ../../.venv/bin/python ladder_fit.py --out ../../results/figs/ladder.png

The theory: a Jacobi-relaxed solve converges at a rate `1 - rho` with `rho ~ 1 - pi^2/(2N^2)`,
so the accumulated float32 rounding error at the fixed point should grow as N^2 times machine
epsilon. This is the cleanest quotable physics result in the project, and it is also the
prior that would let the amplitude head extrapolate past the trained grid range.

It has been ASSERTED from six numbers up to now. This fits it properly, because two
decisions rest on the exponent rather than on the shape of the curve:

  * whether to impose an N^2 scaling on the amplitude head instead of asking it to learn
    the extrapolation;
  * whether extrapolating to 2048^2 at all is justified. If the exponent is not 2 within
    error, it is not.

Fitted on grids >= 64 by default. 32^2 is excluded because `diagnose_residuals.py` calls it
noise-dominated (~5 eps, MIXED verdict) -- a point sitting on the measurement floor is not a
sample of the law, and including it biases the slope. It is still plotted, hollow, so the
exclusion is visible rather than silent.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

import _paths  # noqa: F401  -- sets sys.path and imports config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Two-sided 95% Student t by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 8: 2.306, 20: 2.086, 30: 2.042,
       60: 2.000, 80: 1.990, 100: 1.984}


def t95(dof: int) -> float:
    if dof in T95:
        return T95[dof]
    for k in sorted(T95):
        if dof <= k:
            return T95[k]
    return 1.96


def load_rows(dataset: str, csv_path: str | None):
    """Per-pair rows from diagnose_residuals.py, which is the single source for these."""
    if csv_path and os.path.exists(csv_path):
        path = csv_path
    else:
        path = csv_path or os.path.join(tempfile.mkdtemp(), "ladder.csv")
        cmd = [sys.executable, os.path.join(_paths.ML_DIR, "diagnose_residuals.py"),
               "--dataset", dataset, "--csv", path]
        print(f"  running diagnose_residuals.py --dataset {dataset} ...")
        r = subprocess.run(cmd, cwd=str(_paths.ML_DIR), capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"diagnose_residuals.py failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r_ in rows:
        r_["grid"] = int(r_["grid"])
        r_["rel_over_eps"] = float(r_["rel_over_eps"])
        r_["re"] = float(r_["re"])
    return rows, path


def ols(x, y):
    """Least squares y = a + b x, with the standard error of the slope.

    Written out rather than pulled from scipy: the training path deliberately carries no
    dependency beyond torch/numpy/matplotlib (see the ARCHER2 notes in HANDOFF), and a
    two-parameter fit does not justify breaking that.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xbar, ybar = x.mean(), y.mean()
    sxx = ((x - xbar) ** 2).sum()
    b = ((x - xbar) * (y - ybar)).sum() / sxx
    a = ybar - b * xbar
    resid = y - (a + b * x)
    dof = n - 2
    s2 = (resid ** 2).sum() / dof
    se_b = math.sqrt(s2 / sxx)
    se_a = math.sqrt(s2 * (1.0 / n + xbar ** 2 / sxx))
    ss_tot = ((y - ybar) ** 2).sum()
    r2 = 1.0 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else float("nan")
    return dict(a=a, b=b, se_a=se_a, se_b=se_b, dof=dof, r2=r2, resid=resid,
                s=math.sqrt(s2), n=n, xbar=xbar, sxx=sxx)


def predict(fit, logN, kind="observation"):
    """Point prediction at logN with a 95% interval.

    Two different intervals, and using the wrong one makes the 2048^2 check meaningless:

      "observation" -- where a SINGLE new run should land. Includes the within-grid
                       scatter across Reynolds number, which is large here (3009 to
                       23720 eps at 1024^2), so this interval is wide.
      "mean"        -- where the MEDIAN of a set of runs should land. Excludes that
                       scatter. This is the one to compare an aggregated 2048^2
                       measurement against; using the observation interval instead
                       would accept almost any result.
    """
    mu = fit["a"] + fit["b"] * logN
    lever = 1.0 / fit["n"] + (logN - fit["xbar"]) ** 2 / fit["sxx"]
    se = fit["s"] * math.sqrt((1.0 + lever) if kind == "observation" else lever)
    t = t95(fit["dof"])
    return mu, mu - t * se, mu + t * se


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_spdpconv")
    ap.add_argument("--csv", default=None,
                    help="Reuse an existing diagnose_residuals CSV instead of re-running it.")
    ap.add_argument("--min-grid", type=int, default=64,
                    help="Smallest grid included in the FIT (default 64; 32 is on the "
                         "noise floor and is plotted but excluded).")
    ap.add_argument("--out", default=None, help="PNG path (default results/figs/).")
    args = ap.parse_args(argv)

    dataset = _paths.use_dataset(args.dataset)
    rows, csv_path = load_rows(dataset, args.csv)
    print(f"  {len(rows)} pairs from {csv_path}\n")

    grids = sorted({r["grid"] for r in rows})
    by_grid = {g: [r["rel_over_eps"] for r in rows if r["grid"] == g] for g in grids}

    print("=" * 74)
    print(f"1. THE LADDER ({dataset})")
    print("=" * 74)
    print(f"  {'grid':>6} {'n':>3} {'median x eps':>14} {'min':>10} {'max':>10} "
          f"{'ratio':>7}")
    prev = None
    for g in grids:
        v = sorted(by_grid[g])
        med = float(np.median(v))
        ratio = f"{med / prev:.2f}x" if prev else "--"
        flag = "" if g >= args.min_grid else "  (noise floor, excluded from fit)"
        print(f"  {g:>6} {len(v):>3} {med:>14.1f} {v[0]:>10.1f} {v[-1]:>10.1f} "
              f"{ratio:>7}{flag}")
        prev = med
    print()
    print("  A pure N^2 law doubles the grid and quadruples the residual, so every")
    print("  ratio should read 4.00x.")

    # --- the fit -----------------------------------------------------------------
    fit_rows = [r for r in rows if r["grid"] >= args.min_grid]
    x = [math.log10(r["grid"]) for r in fit_rows]
    y = [math.log10(r["rel_over_eps"]) for r in fit_rows]
    fit = ols(x, y)
    t = t95(fit["dof"])
    lo, hi = fit["b"] - t * fit["se_b"], fit["b"] + t * fit["se_b"]

    gm = [g for g in grids if g >= args.min_grid]
    fit_med = ols([math.log10(g) for g in gm],
                  [math.log10(float(np.median(by_grid[g]))) for g in gm])
    tm = t95(fit_med["dof"])
    mlo, mhi = fit_med["b"] - tm * fit_med["se_b"], fit_med["b"] + tm * fit_med["se_b"]

    print()
    print("=" * 74)
    print("2. IS THE EXPONENT 2?")
    print("=" * 74)
    print(f"  all {fit['n']} pairs, grids >= {args.min_grid}")
    print(f"    exponent  {fit['b']:.3f}   95% CI [{lo:.3f}, {hi:.3f}]   "
          f"R^2 {fit['r2']:.4f}")
    print(f"  the {fit_med['n']} per-grid medians (robustness check)")
    print(f"    exponent  {fit_med['b']:.3f}   95% CI [{mlo:.3f}, {mhi:.3f}]   "
          f"R^2 {fit_med['r2']:.4f}")
    inside = lo <= 2.0 <= hi
    print()
    print(f"  N^2 is {'INSIDE' if inside else 'OUTSIDE'} the interval.")
    if inside:
        print("  -> The N^2 law holds. Imposing it on the amplitude head is justified,")
        print("     and so is extrapolating past the trained grid range.")
    else:
        print("  -> The N^2 law does NOT hold on this data. Do not impose it as a prior,")
        print(f"     and do not extrapolate: the measured exponent is {fit['b']:.2f}, so a")
        print("     2048^2 prediction built on N^2 would be wrong in a known direction.")

    print()
    print("  per-grid deviation from the fit (dex; + means above the fitted line)")
    for g in gm:
        d = [yy - (fit["a"] + fit["b"] * xx) for xx, yy in zip(x, y)
             if abs(xx - math.log10(g)) < 1e-9]
        print(f"    {g:>5}  {np.mean(d):+.3f}")

    # --- extrapolation -----------------------------------------------------------
    print()
    print("=" * 74)
    print("3. WHAT IT PREDICTS BEYOND THE SAMPLED RANGE")
    print("=" * 74)
    print(f"  {'grid':>6} {'predicted':>10}   {'median should land in':>24}   "
          f"{'one run should land in':>26}")
    for g in (2048, 4096):
        mu, mlo_, mhi_ = predict(fit, math.log10(g), "mean")
        _, olo, ohi = predict(fit, math.log10(g), "observation")
        print(f"  {g:>6} {10 ** mu:>10.0f}   [{10 ** mlo_:>9.0f}, {10 ** mhi_:>9.0f}]   "
              f"[{10 ** olo:>10.0f}, {10 ** ohi:>11.0f}]")
    print()
    print("  Check the sweep's MEDIAN against the narrow interval, not the wide one. The")
    print("  wide interval carries the within-grid scatter across Reynolds number (3009 to")
    print("  23720 eps at 1024^2), so almost any measurement would fall inside it.")
    print()
    print("  A median outside the narrow interval means the N^2 law breaks exactly where")
    print("  the method is supposed to pay off -- which is a more interesting result than")
    print("  confirming it, and worth reporting either way.")

    # --- plot --------------------------------------------------------------------
    out = args.out or os.path.join(_paths.REPO_ROOT, "results", "figs", "ladder_fit.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.2, 7.4), height_ratios=[3, 1], sharex=True,
        layout="constrained")

    for g in grids:
        v = by_grid[g]
        included = g >= args.min_grid
        ax.scatter([g] * len(v), v, s=26,
                   facecolors="#0066cc" if included else "none",
                   edgecolors="#0066cc", alpha=0.55, zorder=2,
                   label=None)
    med_x = grids
    med_y = [float(np.median(by_grid[g])) for g in grids]
    ax.plot(med_x, med_y, "o-", color="#e00000", ms=7, lw=1.4, zorder=4,
            label="per-grid median")

    gg = np.logspace(math.log10(min(grids) * 0.85), math.log10(2600), 200)
    ax.plot(gg, 10 ** (fit["a"] + fit["b"] * np.log10(gg)), "-", color="k", lw=1.4,
            zorder=3, label=f"fit: exponent {fit['b']:.2f} [{lo:.2f}, {hi:.2f}]")
    ax.plot(gg, 10 ** (fit["a"] + 2.0 * (np.log10(gg) - fit["xbar"]) + fit["b"] * fit["xbar"]),
            "--", color="#888888", lw=1.2, zorder=3, label="exponent 2 (theory)")

    mu2048, lo2048, hi2048 = predict(fit, math.log10(2048), "mean")
    ax.errorbar([2048], [10 ** mu2048],
                yerr=[[10 ** mu2048 - 10 ** lo2048], [10 ** hi2048 - 10 ** mu2048]],
                fmt="s", color="#006100", ms=7, capsize=4, zorder=5,
                label="2048² predicted median (not measured)")

    ax.axhline(10.0, color="#bbbbbb", lw=1, ls=":", zorder=1)
    # Right-aligned at the far edge: at the left it sits on top of the 32/64 points.
    ax.text(2400, 11.5, "noise floor (10 eps)", fontsize=8, color="#777777",
            ha="right", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylabel("SP residual  ‖ψ_dp − ψ_sp‖ / ‖ψ_sp‖   (multiples of float32 eps)")
    ax.set_title(f"SP→DP residual against grid size — {dataset}\n"
                 f"fitted on grids ≥ {args.min_grid}; hollow points excluded "
                 f"(on the noise floor)", fontsize=10)
    ax.grid(True, which="both", alpha=0.18)
    ax.legend(fontsize=8, loc="upper left")

    for g in gm:
        d = [yy - (fit["a"] + fit["b"] * xx) for xx, yy in zip(x, y)
             if abs(xx - math.log10(g)) < 1e-9]
        axr.scatter([g] * len(d), d, s=22, color="#0066cc", alpha=0.55)
        axr.plot([g], [np.mean(d)], "o", color="#e00000", ms=7)
    axr.axhline(0, color="k", lw=1)
    axr.set_xscale("log", base=2)
    axr.set_xlabel("grid side N")
    axr.set_ylabel("residual from fit (dex)")
    axr.grid(True, which="both", alpha=0.18)
    axr.set_xticks(grids + [2048])
    axr.set_xticklabels([str(g) for g in grids] + ["2048"])

    fig.savefig(out, dpi=150)
    print()
    print(f"[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
