#!/usr/bin/env python
"""Measure whether the SP->DP correction target is learnable, per grid size.

This is the gate that must pass before spending compute on training. It answers one
question: for each run, is ``dp - sp`` a real, structured solution error, or is it
just float32 rounding noise?

The distinction is not cosmetic. A convolutional network predicts a value from its
spatial neighbourhood, so a target that is spatially uncorrelated at the level of
machine epsilon is unlearnable *in principle* -- the best achievable relative-L2 on
such a sample is exactly 1.0, the score for predicting zeros. Including those samples
in training does not merely waste capacity: because make_target() rescales every
sample to unit RMS, they carry the same loss weight as the learnable ones and pin the
reported average up regardless of how good the model gets elsewhere.

Two independent tests are run on each residual:

  1. MAGNITUDE  ||res|| / ||sp||  against float32 eps (1.19e-7). At the eps floor the
     "signal" is one rounding step of the arithmetic that produced it.
  2. STRUCTURE  lag-1 spatial autocorrelation and high-frequency energy fraction.
     Smooth fields autocorrelate near +1; white noise sits near 0 with ~3/4 of its
     spectral energy above half-Nyquist.

The two agree by construction when the residual is rounding noise, so disagreement
between them is a signal that something else is going on and is worth investigating
before trusting either.

Usage:
    python diagnose_residuals.py                        # default dataset (config.py)
    python diagnose_residuals.py --dataset dataset_5e6  # a specific sweep
    python diagnose_residuals.py --csv out.csv          # also write per-pair rows
"""

from __future__ import annotations

import argparse
import csv as csvmod
import sys

import numpy as np

import config

# float32 machine epsilon: the smallest relative change the SP solver can represent.
EPS32 = float(np.finfo(np.float32).eps)

# A residual is called noise-dominated below this many machine epsilons. 10x leaves
# room for the handful of eps that accumulate through a converged iteration without
# admitting a genuine (orders-of-magnitude larger) solution error.
NOISE_EPS_MULTIPLE = 10.0

# Smooth CFD fields autocorrelate well above this; white noise sits near zero.
STRUCTURE_AUTOCORR = 0.5


def lag1_autocorr(a: np.ndarray) -> float:
    """Normalised lag-1 spatial autocorrelation, averaged over both axes.

    ~+1 for a smooth field, ~0 for spatially white noise. Uses the proper normalised
    cross-correlation (geometric mean of the two shifted variances) rather than
    dividing by the full-array variance, so the value is comparable across grid sizes.
    """
    x = a - a.mean()
    out = []
    for u, v in ((x[:-1, :], x[1:, :]), (x[:, :-1], x[:, 1:])):
        denom = np.sqrt((u * u).sum() * (v * v).sum())
        out.append(float((u * v).sum() / denom) if denom > 0 else 0.0)
    return float(np.mean(out))


def high_freq_fraction(a: np.ndarray) -> float:
    """Fraction of spectral energy above half-Nyquist (DC excluded).

    White noise spreads energy uniformly over the 2-D spectrum, so ~3/4 of it lands
    outside the low-wavenumber quarter-disc -> ~0.75. A smooth field concentrates
    energy at low wavenumber -> near 0.
    """
    f = np.fft.fft2(a - a.mean())
    power = np.abs(f) ** 2
    ny, nx = a.shape
    ky = np.fft.fftfreq(ny)[:, None]  # cycles/sample, in [-0.5, 0.5)
    kx = np.fft.fftfreq(nx)[None, :]
    k = np.sqrt(ky**2 + kx**2)
    total = power.sum()
    return float(power[k > 0.25].sum() / total) if total > 0 else 0.0


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))


def analyse(pair) -> dict:
    sp, _dp, res = pair.load()
    rms_sp, rms_res = rms(sp), rms(res)
    rel = rms_res / rms_sp if rms_sp > 0 else float("nan")
    return {
        "key": pair.key,
        "grid": pair.grid_nx,
        "re": pair.re,
        "scale": pair.scale,
        "rms_sp": rms_sp,
        "rms_res": rms_res,
        "rel": rel,
        "rel_over_eps": rel / EPS32,
        "autocorr": lag1_autocorr(res),
        "hf_frac": high_freq_fraction(res),
    }


def verdict(rel_over_eps: float, autocorr: float) -> str:
    """Classify a grid size from its median magnitude and structure scores."""
    noisy = rel_over_eps < NOISE_EPS_MULTIPLE
    smooth = autocorr > STRUCTURE_AUTOCORR
    if noisy and not smooth:
        return "NOISE"  # at the eps floor and spatially white: unlearnable
    if not noisy and smooth:
        return "LEARNABLE"  # well above the floor and structured
    return "MIXED"  # the two tests disagree -- inspect before trusting


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--dataset",
        default=None,
        help="Sweep under data/datasets/ (default: config.DATASET_NAME).",
    )
    p.add_argument("--csv", default=None, help="Also write per-pair rows here.")
    p.add_argument(
        "--all-runs",
        action="store_true",
        help="Include runs the solver did not flag as converged.",
    )
    args = p.parse_args(argv)

    if args.dataset:
        config.set_dataset(args.dataset)

    # Imported after set_dataset so the index path is resolved from the final config.
    from data import pairs_from_index

    print(f"[config] {config.describe_dataset()}")
    print(f"[config] float32 eps = {EPS32:.3e}")

    pairs = pairs_from_index()
    if not args.all_runs:
        pairs = [p for p in pairs if p.both_converged]
    if not pairs:
        print("[error] no pairs found -- check the dataset path above.")
        return 1
    print(f"[data] {len(pairs)} pairs\n")

    rows = []
    for i, pair in enumerate(sorted(pairs, key=lambda q: (q.grid_nx, q.re)), 1):
        row = analyse(pair)
        rows.append(row)
        print(
            f"  [{i:3d}/{len(pairs)}] grid={row['grid']:5d} re={row['re']:6.2f} "
            f"rel={row['rel']:.3e} ({row['rel_over_eps']:9.1f} eps) "
            f"autocorr={row['autocorr']:+.4f} hf={row['hf_frac']:.3f}",
            flush=True,
        )

    # --- per-grid summary: medians are robust to the odd non-converged outlier ----
    print("\n" + "=" * 78)
    print("PER-GRID SUMMARY (medians)")
    print("=" * 78)
    header = f"{'grid':>6} {'n':>4} {'rel':>11} {'x eps':>10} {'autocorr':>9} {'hf':>6}  verdict"
    print(header)
    print("-" * 78)

    grids = sorted({r["grid"] for r in rows})
    per_grid = {}
    for g in grids:
        sub = [r for r in rows if r["grid"] == g]
        med_eps = float(np.median([r["rel_over_eps"] for r in sub]))
        med_ac = float(np.median([r["autocorr"] for r in sub]))
        v = verdict(med_eps, med_ac)
        per_grid[g] = v
        print(
            f"{g:>6} {len(sub):>4} {np.median([r['rel'] for r in sub]):>11.3e} "
            f"{med_eps:>10.1f} {med_ac:>+9.4f} "
            f"{np.median([r['hf_frac'] for r in sub]):>6.3f}  {v}"
        )

    # --- recommendation ----------------------------------------------------------
    print("\n" + "=" * 78)
    learnable = [g for g in grids if per_grid[g] == "LEARNABLE"]
    if not learnable:
        print("VERDICT: no grid size has a learnable residual.")
        print()
        print("  Every residual sits at the float32 rounding floor, so there is no")
        print("  signal for any model to fit. This is a data-generation problem, not")
        print("  a model problem: the SP runs need to stagnate far enough from the")
        print("  true solution to leave a structured error (e.g. finer grids, or a")
        print("  capped iteration count), otherwise SP and DP agree to within eps.")
        return 2

    min_side = min(learnable)
    print(f"VERDICT: residual is learnable at grid >= {min_side}.")
    print()
    print(f"  Train with:  --min-side {min_side}")
    n_kept = sum(1 for r in rows if r["grid"] >= min_side)
    print(f"  Keeps {n_kept} of {len(rows)} pairs.")
    dropped = [g for g in grids if g < min_side]
    if dropped:
        print(f"  Drops grids {dropped} -- residual there is float32 rounding noise,")
        print("  where the best achievable relL2 is exactly 1.0 (i.e. predict zeros).")
    if any(per_grid[g] == "MIXED" for g in grids):
        mixed = [g for g in grids if per_grid[g] == "MIXED"]
        print(f"  NOTE: grids {mixed} are MIXED -- the magnitude and structure tests")
        print("  disagree. Inspect those before including or excluding them.")
    print("=" * 78)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csvmod.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[out] wrote {len(rows)} rows to {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
