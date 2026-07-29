"""How much of the shape error lives in the contaminated border band?

blocking.py found step artefacts in the prediction error at power-of-two offsets from
the domain edge (8, 16, 32, 64), absent from the target. That is the dilation stack
[1,2,4,8,16,32] interacting with zero padding: each dilated layer injects a step at
`dilation` pixels from the border, and the cumulative reach is ~sum(dilations) = 63.

If that is a big share of the shape error, fixing the padding/dilation tail is worth a
queue slot. If the interior is just as bad, it is cosmetic and the effort belongs
elsewhere. This recomputes the shape-head-alone score (`true amp`) with a border band
of width B excluded, for several B.
"""

import sys

import numpy as np
import torch

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override
import config

CKPT = sys.argv[1]
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
a = dict(ck["args"])
config.set_dataset(a["dataset"])

from types import SimpleNamespace  # noqa: E402

from analyse_checkpoint import correction_variants  # noqa: E402
from cfd_resnet import DEFAULT_DILATIONS, CorrectionResNet, derive_params  # noqa: E402
from create_cfd_dataset import (  # noqa: E402
    create_dataset,
    identity,
    pick_held_out_re,
    split_pairs,
)
from data import pairs_from_index  # noqa: E402
from torch.utils.data import default_collate  # noqa: E402

args = SimpleNamespace(**a)
args.num_workers = 0
dtype = torch.float32
dev = torch.device("cpu")

pairs = [p for p in pairs_from_index() if p.both_converged and p.grid_nx >= args.min_side]
held = pick_held_out_re(pairs, args.held_out_re, seed=args.seed)
train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)

rp_train = derive_params(
    np.array([p.re for p in train_pairs], dtype=np.float64),
    np.array([p.scale for p in train_pairs], dtype=np.float64),
)
rp_stats = (
    torch.tensor(rp_train.mean(0), device=dev, dtype=dtype),
    torch.tensor(rp_train.std(0) + 1e-8, device=dev, dtype=dtype),
)
amp_mean, amp_std = (torch.tensor(x, dtype=torch.float64) for x in ck["amp_stats"])

in_ch = 1 + (2 if args.use_velocity else 0) + (2 if args.use_coords else 0)
in_ch += 3 if args.use_params else 0
dil = tuple(DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(args.depth))
model = CorrectionResNet(in_ch, args.width, dil).to(dtype)
model.load_state_dict(ck["model"])
model.eval()

BANDS = [0, 8, 16, 32, 64]
print(f"checkpoint: {CKPT}  width={args.width} dilations={dil}")
print("\n'true amp' (predicted shape, TRUE amplitude) with a border band excluded.")
print("A large fall from B=0 to B=64 means the shape error is concentrated at the edge.")
print(f"\n{'grid':>6} {'re':>6}" + "".join(f"{'B=' + str(b):>9}" for b in BANDS) + "   frac in band")

per_grid = {b: {} for b in BANDS}
for p in sorted(val_pairs, key=lambda q: (q.grid_nx, q.re)):
    batch = default_collate([create_dataset(identity, dim=None, pairs=[p])[0]])
    v = correction_variants(model, batch, dev, dtype, args, rp_stats, amp_mean, amp_std)
    pred = v["true amp"][0, 0].numpy()
    true = v["res_true"][0, 0].numpy()
    row = []
    for b in BANDS:
        if b and 2 * b >= min(true.shape):
            row.append(float("nan"))
            continue
        sl = (slice(b, -b or None), slice(b, -b or None))
        e, t = pred[sl] - true[sl], true[sl]
        r = float(np.sqrt((e**2).sum()) / np.sqrt((t**2).sum()))
        row.append(r)
        per_grid[b].setdefault(p.grid_nx, []).append(r)
    drop = 1 - row[-1] / row[0] if row[0] and not np.isnan(row[-1]) else float("nan")
    print(
        f"{p.grid_nx:>6} {p.re:>6.2f}"
        + "".join(f"{x:>9.3f}" for x in row)
        + f"   {drop:+.1%}"
    )

print("\nrobust aggregate (median per grid, then mean over grids):")
for b in BANDS:
    meds = [float(np.median(v)) for v in per_grid[b].values() if v]
    print(f"  B={b:<4} {np.mean(meds):.4f}   per grid " + "  ".join(
        f"{g}:{float(np.median(v)):.3f}" for g, v in sorted(per_grid[b].items())
    ))
