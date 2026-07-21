#!/usr/bin/env python3
"""
Plot a velocity or diff field file directly.

These are the tabular ``.dat`` files written by the helper scripts:

  * velocity files (``velocity_<nrun>.dat``): columns x, y, u_x, u_y
  * diff files     (``diff_<scale>.dat``):    columns x, y, d_psi, d_u_x, d_u_y

The kind is detected from the columns, or can be forced with ``--kind``. By
default the figure is shown interactively; pass ``--outdir`` and/or ``--name``
to save it to a file of your choosing instead.

Examples (run from the repository root):
  python scripts/plot_fields.py data/datasets/mpi_scale_results/double/velocity_5.dat
  python scripts/plot_fields.py data/datasets/mpi_scale_results/diffs/diff_16.dat \
      --outdir results/figs --name diff_scale16
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt

from plotter import (
    load_table,
    plot_velocity_table,
    plot_diff_table,
    _print_norms,
)


def detect_kind(columns) -> str:
    """Decide whether a table is a velocity or a diff file from its columns."""
    cols = set(columns)
    if {"d_psi", "d_u_x", "d_u_y"} & cols:
        return "diff"
    if {"u_x", "u_y"} <= cols:
        return "velocity"
    raise ValueError(
        f"Could not tell if {sorted(cols)} is a velocity or diff file. "
        "Expected u_x/u_y (velocity) or d_psi/d_u_x/d_u_y (diff); "
        "use --kind to force one."
    )


def resolve_output(file_path: str, outdir, name) -> str:
    """
    Build the output PNG path from --outdir / --name, filling in defaults.

    The directory defaults to the input file's directory (or the current
    directory); the base name defaults to the input file's stem.
    """
    directory = outdir if outdir is not None else (os.path.dirname(file_path) or ".")
    base = (
        name if name is not None else os.path.splitext(os.path.basename(file_path))[0]
    )
    if not base.lower().endswith(".png"):
        base += ".png"
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, base)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot a velocity or diff field .dat file."
    )
    parser.add_argument("file", help="path to a velocity_*.dat or diff_*.dat file")
    parser.add_argument(
        "--kind",
        choices=["auto", "velocity", "diff"],
        default="auto",
        help="file kind (default: auto-detect from columns)",
    )
    parser.add_argument(
        "--outdir",
        metavar="DIR",
        help="directory to save the figure into (default: alongside the input file)",
    )
    parser.add_argument(
        "-o",
        "--name",
        metavar="NAME",
        help="output file name, with or without .png (default: the input file's name)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.4,
        help="PowerNorm gamma for the velocity colour map "
        "(0.4 mirrors gnuplot, 1.0 is linear)",
    )
    parser.add_argument(
        "-v",
        "--v_infill",
        type=float,
        default=1.0,
        help="Infill velocity of the simulation.",
    )
    parser.add_argument(
        "--labels",
        nargs=2,
        default=["single", "double"],
        metavar=("LABEL_A", "LABEL_B"),
        help="labels for a diff file (values are A - B)",
    )
    parser.add_argument("--title", help="override the figure title")
    parser.add_argument(
        "--dpi", type=int, default=150, help="resolution when saving (default: 150)"
    )
    args = parser.parse_args(argv)

    df = load_table(args.file)
    kind = args.kind if args.kind != "auto" else detect_kind(df.columns)

    if kind == "velocity":
        title = args.title or f"Velocity field ({os.path.basename(args.file)})"
        ax = plot_velocity_table(df, gamma=args.gamma, title=title)
        fig = ax.figure
    else:
        labels = tuple(args.labels)
        suptitle = (
            args.title or f"{labels[0]} - {labels[1]} ({os.path.basename(args.file)})"
        )
        fig, norms = plot_diff_table(
            df, labels=labels, suptitle=suptitle, v_infill=args.v_infill
        )
        _print_norms(norms)

    if args.outdir is not None or args.name is not None:
        out = resolve_output(args.file, args.outdir, args.name)
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print(f"saved {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
