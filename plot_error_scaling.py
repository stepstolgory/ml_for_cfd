"""
Plot data statistics from a subdirectory containing diff files
"""

from __future__ import annotations

import argparse
import csv
import os
import glob

import matplotlib.pyplot as plt
from pathlib import Path
import re
import numpy as np
import pandas as pd

from plotter import (
    load_table,
    plot_velocity_table,
    plot_diff_table,
    _print_norms,
    compute_norms,
    table_to_grid
)

def save_errors(pattern : str, out_path : str) -> None:
    keys = ["n_ranks", "scale", "re", "rw", "rl", "bw", "bl"]
    rows = []
    for file in sorted(glob.glob(pattern)):
        file_name = os.path.basename(file)
        pair_identifiers = file_name[0:-4].split('_')[1:]
        run_parameters = dict(zip(keys, (_extract_number(s) for s in pair_identifiers), strict=True))
        df = load_table(file)
        d_psi = table_to_grid(df, "d_psi")
        d_ux = table_to_grid(df, "d_u_x")
        d_uy = table_to_grid(df, "d_u_y")
        d_speed = np.hypot(d_ux, d_uy)

        psi_norm = compute_norms(d_psi)
        vel_norm = compute_norms(d_speed)

        psi_norm = {k + '_psi': v for k, v in psi_norm.items()}
        vel_norm = {k + '_vel': v for k, v in vel_norm.items()}

        out = run_parameters | psi_norm | vel_norm
        rows.append(out)

    if not rows:
        print(f"No diff files matched {pattern!r}; nothing written.")
        return

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")

def _extract_number(s):
    match = re.search(r'-?\d+\.?\d*', s)
    return match.group() if match else ''


# Plot error scaling as a function of one run parameter (x_param), with one
# line per value of the other parameter (group_param).
def plot_errors(
    csv_path : str,
    out_path : str | None = None,
    metric : str = "l2",
    x_param : str = "scale",
    group_param : str = "re",
) -> None:
    labels = {"scale": "scale", "re": "Reynolds"}
    df = pd.read_csv(csv_path)
    for col in (x_param, group_param):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    fields = {"psi": f"{metric}_psi", "vel": f"{metric}_vel"}
    fig, axes = plt.subplots(1, len(fields), figsize=(6 * len(fields), 5), squeeze=False)
    axes = axes[0]

    for ax, (name, col) in zip(axes, fields.items()):
        for group_val, group in df.groupby(group_param):
            group = group.sort_values(x_param)
            ax.plot(
                group[x_param],
                pd.to_numeric(group[col], errors="coerce"),
                marker="o",
                label=f"{labels[group_param]}={group_val:g}",
            )
        ax.set_xlabel(labels[x_param])
        ax.set_ylabel(f"{metric} error ({name})")
        ax.set_yscale("log")
        ax.set_title(f"{name} error scaling")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(title=labels[group_param])

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
        print(f"Saved plot to {out_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "diff_path",
        help="Relative path pointing towards folder containing diff files"
    )
    parser.add_argument(
        "-nw", "--no_write", action="store_true", 
        help="Don't compute or write the errors file", default=False
    )
    args = parser.parse_args()
    pattern = os.path.join(args.diff_path, "diff_*.dat")
    out_path = os.path.join(args.diff_path, "errors.csv")
    if not args.no_write:
        save_errors(pattern, out_path)
    scale_plot_path = os.path.join(args.diff_path, "error_scaling_vs_scale.png")
    plot_errors(out_path, scale_plot_path, x_param="scale", group_param="re")
    re_plot_path = os.path.join(args.diff_path, "error_scaling_vs_re.png")
    plot_errors(out_path, re_plot_path, x_param="re", group_param="scale")

if __name__ == "__main__":
    main()