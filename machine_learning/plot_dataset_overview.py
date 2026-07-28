#!/usr/bin/env python
"""Overview plots for a correction dataset, and the diagnostics that go with them.

Figures (written to results/figs/<dataset>/, which is gitignored -- the PNGs are
reproducible from here, so the script is the artefact worth keeping):

  fields_<grid>_re<re>.png     psi_sp | psi_dp | correction, for random large runs
  amplitude_vs_sp_iters.png    residual magnitude against SP stopping iteration
  reference_<a>_vs_<b>_*.png   the same run under two datasets, plus how far the
                               reference moved between them

That last one is the plot that found the DP problem: if the reference moves by
more than the correction being learned, the target is mostly an artefact of where
the reference run stopped. Always worth drawing after a sweep is regenerated.

Usage:
    python plot_dataset_overview.py --dataset dataset_dpconv
    python plot_dataset_overview.py --dataset dataset_dpconv --compare dataset_converged
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re as _re

import matplotlib

matplotlib.use("Agg")  # headless: these run on login nodes and in WSL
import matplotlib.pyplot as plt
import numpy as np

import config


def rms(a):
    return float(np.sqrt((np.asarray(a, dtype=np.float64) ** 2).mean()))


def load_index_rows(dataset):
    path = os.path.join(config.DATA_DIR, "datasets", dataset, "dataset_index.csv")
    with open(path) as f:
        return {
            r["key"]: r
            for r in csv.DictReader([l for l in f if not l.startswith("#")])
        }


def get_pairs(dataset):
    """Pairs for `dataset`, re-reading the index each time.

    config.set_dataset rebinds the module-level paths and data.load_index resolves
    them at call time, so switching datasets mid-script works -- but only because
    of that; do not cache pairs across a switch.
    """
    config.set_dataset(dataset)
    from data import pairs_from_index

    return [p for p in pairs_from_index() if p.both_converged]


def plot_fields(dataset, outdir, n_samples=3, min_grid=512, seed=7):
    pairs = [p for p in get_pairs(dataset) if p.grid_nx >= min_grid]
    if not pairs:
        print(f"[fields] no runs at grid >= {min_grid}")
        return
    random.seed(seed)
    for p in random.sample(pairs, min(n_samples, len(pairs))):
        sp, dp, res = p.load()
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        panels = [
            (sp, "single precision  psi_sp", "viridis"),
            (dp, "double precision  psi_dp", "viridis"),
            (res, "correction  dp - sp", "RdBu_r"),
        ]
        for a, (f, title, cmap) in zip(ax, panels):
            if cmap == "RdBu_r":  # diverging: symmetric about zero or it misleads
                v = np.abs(f).max()
                im = a.imshow(f, origin="lower", cmap=cmap, vmin=-v, vmax=v)
            else:
                im = a.imshow(f, origin="lower", cmap=cmap)
            a.set_title(title, fontsize=10)
            a.set_xticks([])
            a.set_yticks([])
            fig.colorbar(im, ax=a, fraction=0.046)
        fig.suptitle(
            f"{dataset}   grid {p.grid_nx}x{p.grid_nx}   Re={p.re:g}   "
            f"||res||/||sp|| = {rms(res)/rms(sp):.3e}",
            fontsize=12,
        )
        fig.tight_layout()
        out = os.path.join(outdir, f"fields_{p.grid_nx}_re{p.re:g}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("wrote", out)


def plot_amplitude_vs_iters(dataset, outdir, grids=(512, 1024)):
    """Residual magnitude against SP stopping iteration.

    A strong negative correlation means the runs that ran longer ended up closer,
    i.e. the short ones stopped before reaching the float32 floor. If SP had
    genuinely stagnated, when it stopped would not predict how accurate it is.
    """
    idx = load_index_rows(dataset)
    pairs = get_pairs(dataset)
    fig, axes = plt.subplots(1, len(grids), figsize=(6 * len(grids), 4.8))
    axes = np.atleast_1d(axes)
    sc = None
    for ax, grid in zip(axes, grids):
        rel, spi, res_ = [], [], []
        for p in pairs:
            if p.grid_nx != grid:
                continue
            sp, _dp, r = p.load()
            rel.append(rms(r) / rms(sp))
            spi.append(int(idx[p.key]["single_iters"]))
            res_.append(p.re)
        if not rel:
            continue
        rel, spi = np.array(rel), np.array(spi)
        c = np.corrcoef(spi, np.log10(rel))[0, 1]
        print(f"grid {grid}: corr(log10 rel, SP iters) = {c:+.3f}")
        sc = ax.scatter(spi, rel, c=res_, cmap="viridis", s=70,
                        edgecolor="k", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_xlabel("SP iterations to stagnation")
        ax.set_ylabel("||dp - sp|| / ||sp||")
        ax.set_title(f"grid {grid}   corr = {c:+.2f}", fontsize=11)
        ax.grid(alpha=0.3)
    if sc is not None:
        fig.colorbar(sc, ax=axes, label="Reynolds number", fraction=0.03)
    fig.suptitle(f"{dataset}: residual magnitude vs where the SP run stopped",
                 fontsize=12)
    out = os.path.join(outdir, "amplitude_vs_sp_iters.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def plot_reference_move(dataset, compare, outdir, cases=((1024, 2.5), (1024, 1.0))):
    """Same run under two datasets: both corrections, and the reference shift.

    Rebuilds the pair list per dataset rather than caching, since config.set_dataset
    rebinds the index path.
    """
    for grid, re_val in cases:
        def find(ds):
            for p in get_pairs(ds):
                if p.grid_nx == grid and abs(p.re - re_val) < 1e-9:
                    return p
            return None

        pa, pb = find(compare), find(dataset)
        if pa is None or pb is None:
            print(f"[reference] grid={grid} re={re_val} missing in one dataset")
            continue
        spa, dpa, ra = pa.load()
        spb, dpb, rb = pb.load()
        print(f"grid={grid} re={re_val:g}  SP identical between datasets: "
              f"{np.array_equal(spa, spb)}")

        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        v = max(np.abs(ra).max(), np.abs(rb).max())  # shared scale or it misleads
        for a, (f, t) in zip(ax[:2], [(ra, f"{compare}\ncorrection dp - sp"),
                                      (rb, f"{dataset}\ncorrection dp - sp")]):
            im = a.imshow(f, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            a.set_title(t, fontsize=10)
            a.set_xticks([]); a.set_yticks([])
            fig.colorbar(im, ax=a, fraction=0.046)
        d = dpb - dpa
        im = ax[2].imshow(d, origin="lower", cmap="PuOr_r",
                          vmin=-np.abs(d).max(), vmax=np.abs(d).max())
        ax[2].set_title("how far the REFERENCE moved\npsi_dp(new) - psi_dp(old)",
                        fontsize=10)
        ax[2].set_xticks([]); ax[2].set_yticks([])
        fig.colorbar(im, ax=ax[2], fraction=0.046)
        fig.suptitle(
            f"grid {grid}  Re={re_val:g}   |corr| {rms(ra):.3e} -> {rms(rb):.3e}   "
            f"reference moved {rms(d):.3e} ({rms(d)/rms(rb):.1f}x the new correction)",
            fontsize=11,
        )
        fig.tight_layout()
        out = os.path.join(outdir, f"reference_{compare}_vs_{dataset}_{grid}_re{re_val:g}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=None, help="Sweep to plot (default: config).")
    p.add_argument("--compare", default=None,
                   help="Second sweep for the reference-shift figure.")
    p.add_argument("--min-grid", type=int, default=512)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    dataset = args.dataset or config.DATASET_NAME
    outdir = os.path.join(config.RESULTS_DIR, "figs", dataset)
    os.makedirs(outdir, exist_ok=True)
    print(f"[out] {outdir}\n")

    plot_fields(dataset, outdir, args.samples, args.min_grid, args.seed)
    print()
    plot_amplitude_vs_iters(dataset, outdir)
    if args.compare:
        print()
        plot_reference_move(dataset, args.compare, outdir)


if __name__ == "__main__":
    main()
