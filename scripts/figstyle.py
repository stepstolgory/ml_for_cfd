"""Shared styling for the write-up figures.

One module so the three report figures read as one system rather than three
scripts that each guessed at a look.

`atlasify` supplies the tick and font style: ticks inward on all four sides,
minor ticks everywhere, log-aware minor locators.  **The badge is deliberately
suppressed** -- this is a CFD report, not an ATLAS paper, so `style_axes` passes
`atlas=False`.  Two consequences of that choice are load-bearing and are the
reason this wrapper exists at all rather than each script calling `atlasify()`:

* `atlasify`'s `enlarge` argument defaults to **1.3**, which inflates the y-axis
  upper limit by 30 % to make headroom for the badge.  With no badge that is dead
  space, and on a log axis it is much worse than it sounds -- it scales the
  *transformed* limit, so the residual figure's nine decades would gain roughly
  2.7 decades of blank.  We pass `enlarge=1`.
* `atlasify` sets its minor locators from the axes' *current* scale, so
  `style_axes` must be called **after** `set_xscale`/`set_yscale`, not before.

Colours are the project palette, taken from `machine_learning/ml_plotter.py` so
new figures match the ones already in `results/figs/`.

Output goes to `results/figs/` as **both** PDF (for LaTeX `\\includegraphics`) and
PNG (for slides).  Both extensions are gitignored, so the script is the artefact,
not the image -- which is why every figure script here also writes a sidecar CSV
of the numbers it plotted.

Usage:

    import figstyle
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    ...
    ax.set_yscale("log")          # scales first
    figstyle.style_axes(ax)       # then the style
    figstyle.save(fig, "my_figure")
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")  # headless: these run in WSL and on login nodes

import matplotlib.pyplot as plt  # noqa: E402
from atlasify import atlasify  # noqa: E402

# --- palette -----------------------------------------------------------------
# From machine_learning/ml_plotter.py, so these figures match the existing ones.
ROOT_BLUE = "#0066cc"
SIGNAL_RED = "#e00000"
GREEN = "#006100"
GREY = "#777777"
LIGHT_GREY = "#bbbbbb"

GRID_ALPHA = 0.18  # as diagnostics/ladder_fit.py

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_DIR = os.path.join(REPO_ROOT, "results", "figs")

# Type 3 fonts are rejected by some LaTeX/journal pipelines; 42 is TrueType.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


def style_axes(axes=None, grid: bool = True, **kwargs) -> None:
    """Apply the atlasify style to one axes, with no badge.

    Call AFTER setting log scales -- atlasify picks its minor locators from the
    scale in force at the time.  Extra keyword arguments go through to
    `atlasify()`; `atlas` and `enlarge` are fixed here on purpose.
    """
    axes = axes if axes is not None else plt.gca()
    atlasify(atlas=False, enlarge=1, axes=axes, **kwargs)
    if grid:
        axes.grid(True, which="major", alpha=GRID_ALPHA, linewidth=0.6)


def save(fig, stem: str, outdir: str | None = None, dpi: int = 150) -> list[str]:
    """Write `<stem>.pdf` and `<stem>.png`, returning both paths."""
    outdir = outdir or FIGS_DIR
    os.makedirs(outdir, exist_ok=True)
    written = []
    for ext in ("pdf", "png"):
        path = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"[out] {path}")
        written.append(path)
    plt.close(fig)
    return written


def write_csv(rows: list[dict], stem: str, outdir: str | None = None) -> str:
    """Write the numbers behind a figure next to it, as `<stem>.csv`.

    The images are gitignored; a CSV is not.  This is what makes a quoted number
    re-derivable without re-running the figure, per the project's standing rule.
    """
    if not rows:
        raise ValueError(f"{stem}: refusing to write an empty sidecar CSV")
    outdir = outdir or FIGS_DIR
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{stem}.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[out] {path}")
    return path
