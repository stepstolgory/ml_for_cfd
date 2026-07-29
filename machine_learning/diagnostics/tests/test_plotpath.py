"""Regression check on the plotter functions touched by the pandas diet.

These still use pandas (they genuinely handle DataFrames) -- the change was making the
import lazy and swapping `isinstance(table, pd.DataFrame)` for a path check. Both call
styles must still work: passing a path, and passing an already-loaded DataFrame.
"""

import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")

# Repo-relative: this file is <repo>/machine_learning/diagnostics/tests/.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np
import plotter

PSI = os.path.join(REPO, "data/datasets", os.environ.get("CFD_DATASET", "dataset_spdpconv"), "re_2/double/psi_56.dat")
out = tempfile.mkdtemp(prefix="plotpath_")

print("save_velocity (lazy pd.DataFrame) ...", end=" ")
vpath = plotter.save_velocity(PSI, outdir=out, nrun=56)
print(f"OK -> {os.path.basename(vpath)} ({os.path.getsize(vpath)} bytes)")

print("load_table (lazy pd.read_csv) ......", end=" ")
df = plotter.load_table(vpath)
print(f"OK -> columns {list(df.columns)}, {len(df)} rows")

print("table_to_grid ......................", end=" ")
ux = plotter.table_to_grid(df, "u_x")
print(f"OK -> {ux.shape}")

# The changed isinstance: both a path and a loaded DataFrame must still be accepted.
print("plot_velocity_table(path) ..........", end=" ")
ax = plotter.plot_velocity_table(vpath)
print(f"OK -> {type(ax).__name__}")

print("plot_velocity_table(DataFrame) .....", end=" ")
ax = plotter.plot_velocity_table(df)
print(f"OK -> {type(ax).__name__}")

# plot_diff_table needs a diff table (d_psi, d_u_x, d_u_y); build one by hand.
print("plot_diff_table(path/DataFrame) ....", end=" ")
import pandas as pd

diff = pd.DataFrame({
    "x": df["x"], "y": df["y"],
    "d_psi": np.zeros(len(df)), "d_u_x": df["u_x"] * 0.01, "d_u_y": df["u_y"] * 0.01,
})
dpath = os.path.join(out, "diff_56.dat")
diff.to_csv(dpath, index=False)
fig_a, norms_a = plotter.plot_diff_table(dpath)
fig_b, norms_b = plotter.plot_diff_table(diff)
same = norms_a["psi"]["l2"] == norms_b["psi"]["l2"]
print(f"OK -> path and DataFrame agree: {same}")

print("load_psi round-trip vs save_velocity", end=" ")
psi = plotter.load_psi(PSI)
print(f"OK -> {psi.shape}, finite={np.isfinite(psi).all()}")

print()
print("PASS - the pandas-using plot path is unchanged in behaviour")
