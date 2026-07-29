"""Locate the block edges in the predicted correction.

hf_frac (energy above HALF-NYQUIST) does not measure the blocking seen in the figure:
the blocks have period ~32 px on a 128 grid, i.e. wavenumber 4/128 = 0.031 cycles/sample,
far BELOW the 0.25 threshold. So the earlier hf_frac numbers were measuring fine-grained
noise, not this. This measures the blocking directly.

Blocks are step discontinuities at fixed positions. Averaging |first difference| along
the other axis gives a 1-D profile whose spikes sit exactly at the block edges. If those
positions are multiples of the dilation values, the dilation lattice is the source.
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

print(f"checkpoint: {CKPT}  width={args.width} depth={args.depth}")
print(f"dilations = {dil}   max = {max(dil)}")


def edge_profile(f, axis):
    """Mean |first difference| along `axis`, averaged over the other axis."""
    d = np.abs(np.diff(f, axis=axis))
    return d.mean(axis=1 - axis)


def top_edges(profile, k=6):
    """Positions of the k largest spikes relative to a local median baseline."""
    base = np.median(profile)
    score = profile / (base + 1e-300)
    idx = np.argsort(score)[::-1][:k]
    return sorted(int(i) + 1 for i in idx), float(score.max())


for target_grid in (128, 256, 512):
    cand = [p for p in val_pairs if p.grid_nx == target_grid]
    if not cand:
        continue
    p = cand[0]
    batch = default_collate([create_dataset(identity, dim=None, pairs=[p])[0]])
    v = correction_variants(model, batch, dev, dtype, args, rp_stats, amp_mean, amp_std)
    err = (v["actual"] - v["res_true"])[0, 0].numpy()
    true = v["res_true"][0, 0].numpy()

    print(f"\n--- grid {target_grid}, Re={p.re} ---")
    for name, f in (("prediction error", err), ("true correction", true)):
        px, sx = top_edges(edge_profile(f, axis=1))
        py, sy = top_edges(edge_profile(f, axis=0))
        print(f"  {name:<17} x-edges at {px}  (peak {sx:.1f}x median)")
        print(f"  {'':<17} y-edges at {py}  (peak {sy:.1f}x median)")
    mult = [d for d in sorted(set(dil)) if d > 1]
    print(f"  multiples of the dilations {mult} would land on:")
    for d in mult:
        print(f"    {d:>3}: {[d * i for i in range(1, target_grid // d)][:8]}")
