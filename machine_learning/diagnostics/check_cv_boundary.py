"""Two checks before I recommend anything.

1. What the 5 CV folds actually hold out, and how many val samples each gives.
2. Whether the correction really does vanish on the domain boundary -- the premise
   of the W2.1 boundary mask. Asserting it without measuring is how this project
   has been bitten before.
"""

import sys

sys.path.insert(0, "/home/smikoyan/summer_internship/scripts")
sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")

import numpy as np

import config
config.set_dataset("dataset_spdpconv")

from data import pairs_from_index
from create_cfd_dataset import cv_folds_re, pick_held_out_re, split_pairs

pairs = [p for p in pairs_from_index()
         if p.both_converged and min(p.grid_nx, p.grid_ny) >= 64]

print("=" * 70)
print("1. CROSS-VALIDATION FOLDS")
print("=" * 70)
all_re = sorted({p.re for p in pairs})
print(f"  Re values present: {all_re}")
print(f"  pairs: {len(pairs)}  grids: {sorted({p.grid_nx for p in pairs})}")
print()

single = pick_held_out_re(pairs, 4)
tr, va = split_pairs(pairs, held_out_re=single)
print(f"  current single split (--held-out-re 4): held {single}")
print(f"      {len(tr)} train / {len(va)} val  -> {len(va) // 5} val samples per grid")
print()

folds = cv_folds_re(pairs, 5)
total_val = 0
for i, held in enumerate(folds):
    tr, va = split_pairs(pairs, held_out_re=held)
    total_val += len(va)
    per_grid = len(va) / len({p.grid_nx for p in va}) if va else 0
    print(f"  fold {i}: held Re {sorted(held)}")
    print(f"          {len(tr)} train / {len(va)} val  ({per_grid:.0f} per grid)")

print()
print(f"  union of val across folds: {total_val} samples "
      f"({total_val // 5} per grid, vs 4 now)")
flat = sorted(r for f in folds for r in f)
print(f"  disjoint and exhaustive over interior Re: "
      f"{len(flat) == len(set(flat))} / covers {len(set(flat))} of "
      f"{len([r for r in all_re])} Re values")

print()
print("=" * 70)
print("2. DOES THE CORRECTION VANISH ON THE BOUNDARY?")
print("=" * 70)
print("  c = psi_dp - psi_sp. If the Dirichlet BC is identical in SP and DP then")
print("  c = 0 on the border exactly, and the field head should be forced to match.")
print()
print(f"  {'grid':>6} {'re':>6}  {'|c| border':>12} {'|c| interior':>13} "
      f"{'ratio':>9}")
print("  " + "-" * 56)

by_grid = {}
for p in sorted(pairs, key=lambda q: (q.grid_nx, q.re)):
    by_grid.setdefault(p.grid_nx, []).append(p)

for grid in sorted(by_grid):
    for p in by_grid[grid][:2]:
        _, _, res = p.load()
        border = np.concatenate([res[0, :], res[-1, :], res[:, 0], res[:, -1]])
        interior = res[1:-1, 1:-1]
        b, i = np.abs(border).mean(), np.abs(interior).mean()
        print(f"  {grid:>6} {p.re:>6.2f}  {b:>12.3e} {i:>13.3e} "
              f"{b / (i + 1e-300):>9.2e}")
