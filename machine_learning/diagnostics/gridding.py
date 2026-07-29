"""Quantify the blocky artefacts visible in the predicted correction.

The figure shows regular rectangular banding in `res_hat` that is absent from `res_true`.
The dataset cannot be the source: diagnose_residuals.py measures hf_frac = 0.000 for the
target at every grid >= 128. So it comes from the network.

The suspect is the dilation stack [1,2,4,8,16,32]: a dilated 3x3 kernel samples a sparse
lattice, and stacking dilations that share common factors leaves lattice sites unvisited
-- the standard "gridding" artefact of dilated convolutions.

This measures the high-frequency energy fraction (the same statistic diagnose_residuals.py
uses) of the true vs predicted correction, per sample.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")

import config

CKPT = sys.argv[1] if len(sys.argv) > 1 else (
    "/home/smikoyan/summer_internship/machine_learning/logs/best.pt"
)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
print(f"checkpoint: {CKPT} (epoch {ck['epoch']})")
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
from diagnose_residuals import high_freq_fraction  # noqa: E402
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

print(f"dilations = {dil}")
print("\nhigh-frequency energy fraction (>half-Nyquist). White noise ~0.75, smooth ~0.")
print(f"{'grid':>6} {'re':>6} {'true':>9} {'predicted':>11}  ratio")
rows = []
for p in sorted(val_pairs, key=lambda q: (q.grid_nx, q.re)):
    batch = default_collate([create_dataset(identity, dim=None, pairs=[p])[0]])
    v = correction_variants(model, batch, dev, dtype, args, rp_stats, amp_mean, amp_std)
    t = v["res_true"][0, 0].numpy()
    h = v["actual"][0, 0].numpy()
    ft, fh = high_freq_fraction(t), high_freq_fraction(h)
    rows.append((p.grid_nx, ft, fh))
    print(f"{p.grid_nx:>6} {p.re:>6.2f} {ft:>9.4f} {fh:>11.4f}  {fh / max(ft, 1e-12):>7.1f}x")

print("\nper grid (mean):")
for g in sorted({r[0] for r in rows}):
    sub = [r for r in rows if r[0] == g]
    mt = np.mean([r[1] for r in sub])
    mh = np.mean([r[2] for r in sub])
    print(f"  {g:5d}  true={mt:.4f}  predicted={mh:.4f}  ratio={mh / max(mt, 1e-12):.1f}x")
