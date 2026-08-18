"""How much of the improvement ratio is decided by the amplitude head alone?

improvement = ||res_hat - res_true|| / ||res_true||.

If the SHAPE head were perfect (res_hat = f * res_true for a scalar f set purely by
the predicted amplitude), then improvement = |f - 1| exactly. So a perfect-shape model
still scores >= 1.0 unless the amplitude is within a factor of 2 of the truth.

This script measures the amplitude spread the head actually has to reproduce, and
reports the perfect-shape improvement ratio for two degenerate amplitude predictors:

  * "train mean"  -- predict the global mean log-amplitude (what an untrained /
                     uninformative amplitude head converges to).
  * "per-grid"    -- predict the train-set mean log-amplitude for that grid size
                     (what the conditioning planes make trivially available).

Neither uses any information the model does not have. They bound how much work the
amplitude head has left to do beyond reading off the grid size.
"""

import sys

import numpy as np

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

_paths.use_dataset("dataset_converged")

from create_cfd_dataset import pick_held_out_re, split_pairs  # noqa: E402
from data import pairs_from_index  # noqa: E402

MIN_SIDE = 64
SEED = 42
HELD_OUT_RE = 4

pairs = [p for p in pairs_from_index() if p.both_converged and p.grid_nx >= MIN_SIDE]
held = pick_held_out_re(pairs, HELD_OUT_RE, seed=SEED)
train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
print(f"held-out Re={held}  ->  {len(train_pairs)} train / {len(val_pairs)} val")


def log_amp(p):
    sp, _dp, res = p.load()
    return float(np.log10(np.sqrt((res**2).mean()) / np.sqrt((sp**2).mean())))


train_amp = {}
for p in train_pairs:
    train_amp.setdefault(p.grid_nx, []).append(log_amp(p))

global_mean = float(np.mean([a for v in train_amp.values() for a in v]))
global_std = float(np.std([a for v in train_amp.values() for a in v]))
grid_mean = {g: float(np.mean(v)) for g, v in train_amp.items()}

print(f"\ntrain log10(rms_res/rms_sp): mean={global_mean:.3f} std={global_std:.3f}")
print("\nper-grid train log-amplitude (mean +- std, n):")
for g in sorted(train_amp):
    v = train_amp[g]
    print(f"  {g:5d}  {np.mean(v):+7.3f} +- {np.std(v):.3f}  (n={len(v)})")

print("\nPERFECT-SHAPE improvement ratio on the held-out Re, |10**dlog - 1|:")
print(f"{'grid':>6} {'re':>6} {'true':>8} {'globalmean':>11} {'per-grid':>10}")
rows = []
for p in sorted(val_pairs, key=lambda q: (q.grid_nx, q.re)):
    a = log_amp(p)
    imp_global = abs(10.0 ** (global_mean - a) - 1.0)
    gm = grid_mean.get(p.grid_nx, global_mean)
    imp_grid = abs(10.0 ** (gm - a) - 1.0)
    rows.append((p.grid_nx, imp_global, imp_grid))
    print(f"{p.grid_nx:>6} {p.re:>6.2f} {a:>8.3f} {imp_global:>11.3f} {imp_grid:>10.3f}")

print("\nmean over val pairs:")
print(f"  global-mean amplitude : {np.mean([r[1] for r in rows]):.3f}")
print(f"  per-grid  amplitude   : {np.mean([r[2] for r in rows]):.3f}")
print("\nper-grid breakdown (mean perfect-shape improvement):")
for g in sorted({r[0] for r in rows}):
    sub = [r for r in rows if r[0] == g]
    print(
        f"  {g:5d}  global={np.mean([r[1] for r in sub]):6.3f}  "
        f"per-grid={np.mean([r[2] for r in sub]):6.3f}  (n={len(sub)})"
    )
print("\n(<1.0 means the correction helps. These are UPPER-BOUND-quality numbers:")
print(" the shape head is assumed perfect, so a real model does worse than this.)")
