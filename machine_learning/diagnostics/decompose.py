"""Decompose the trained model's improvement ratio into shape error vs amplitude error.

The log says the correction does not help overall (robust = 1.058), and the per-grid
dAmp pattern says the amplitude head is why. That is an inference from two columns.
This measures it, by re-running the saved model on the validation set and recomputing
the improvement ratio three ways per sample:

  actual        predicted shape, predicted amplitude   -- what the log reports
  oracle_amp    predicted shape, TRUE amplitude        -- what the shape head is worth
  oracle_shape  TRUE shape,      predicted amplitude   -- what the amplitude head costs

If the amplitude head is the bottleneck, oracle_amp should be well below 1.0 while
oracle_shape is above it.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")

import config

CKPT = "/home/smikoyan/summer_internship/machine_learning/logs/best.pt"

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
a = ck["args"]
print(f"checkpoint from epoch {ck['epoch']}")
print(f"  dataset={a['dataset']} min_side={a['min_side']} held_out_re={a['held_out_re']} seed={a['seed']}")
print(f"  width={a['width']} depth={a['depth']} amp_weight={a['amp_weight']} loss={a['loss']}")
print(f"  recorded val: improvement={ck['val']['improvement']:.4f} "
      f"robust={ck['val'].get('improvement_robust', float('nan')):.4f} "
      f"relL2={ck['val']['relL2']:.4f}")

config.set_dataset(a["dataset"])

from cfd_resnet import (  # noqa: E402
    DEFAULT_DILATIONS,
    CorrectionResNet,
    _rms,
    build_loader,
    derive_params,
    make_input,
)
from create_cfd_dataset import pick_held_out_re, split_pairs  # noqa: E402
from data import pairs_from_index  # noqa: E402

from types import SimpleNamespace  # noqa: E402

args = SimpleNamespace(**a)
DTYPE = torch.float32
DEV = torch.device("cpu")

pairs = [p for p in pairs_from_index() if p.both_converged]
if args.min_side is not None:
    pairs = [p for p in pairs if p.grid_nx >= args.min_side]
held = pick_held_out_re(pairs, args.held_out_re, seed=args.seed)
train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
print(f"  held-out Re={held} -> {len(train_pairs)} train / {len(val_pairs)} val\n")

# Conditioning stats must be rebuilt exactly as main() did: from TRAIN pairs only.
re = np.array([p.re for p in train_pairs], dtype=np.float64)
sc = np.array([p.scale for p in train_pairs], dtype=np.float64)
rp_train = derive_params(re, sc)
rp_stats = (
    torch.tensor(rp_train.mean(0), device=DEV, dtype=DTYPE),
    torch.tensor(rp_train.std(0) + 1e-8, device=DEV, dtype=DTYPE),
)
amp_mean, amp_std = (torch.tensor(v, dtype=torch.float64) for v in ck["amp_stats"])
print(f"amp_stats: mean={amp_mean.item():.4f} std={amp_std.item():.4f}")

in_ch = 1 + (2 if args.use_velocity else 0) + (2 if args.use_coords else 0)
in_ch += 3 if args.use_params else 0
dil = tuple(DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(args.depth))
model = CorrectionResNet(in_ch, args.width, dil).to(DTYPE)
model.load_state_dict(ck["model"])
model.eval()

args.num_workers = 0
loader = build_loader(val_pairs, args, shuffle=False)


def relnorm(pred, true):
    n = pred.shape[0]
    num = torch.linalg.vector_norm((pred - true).reshape(n, -1), dim=1)
    den = torch.linalg.vector_norm(true.reshape(n, -1), dim=1)
    return (num / den).tolist()


rows = []
with torch.no_grad():
    for batch in loader:
        x = make_input(batch, DEV, DTYPE, args, rp_stats)
        sp = batch["image_sp"].to(DEV)          # float64
        res_true = batch["residual"].to(DEV)    # float64
        shape_p, amp_p = model(x)

        rms_sp, rms_res = _rms(sp), _rms(res_true)
        shape_hat = shape_p.double()
        shape_hat = shape_hat / (_rms(shape_hat) + 1e-300)   # head gives a direction
        shape_true = res_true / (rms_res + 1e-300)

        amp_pred_log = (amp_p.double() * amp_std + amp_mean).view(-1, 1, 1, 1)
        amp_true_log = torch.log10(rms_res / rms_sp)

        res_actual = rms_sp * torch.pow(10.0, amp_pred_log) * shape_hat
        res_oracle_amp = rms_res * shape_hat
        res_oracle_shape = rms_sp * torch.pow(10.0, amp_pred_log) * shape_true

        d = (amp_pred_log - amp_true_log).flatten().tolist()
        rp = batch["run_params"]
        for i, g in enumerate(batch["grid_nx"].tolist()):
            rows.append(
                {
                    "grid": g,
                    "re": float(rp[i, 0]),
                    "dAmp": d[i],
                    "actual": relnorm(res_actual, res_true)[i],
                    "oracle_amp": relnorm(res_oracle_amp, res_true)[i],
                    "oracle_shape": relnorm(res_oracle_shape, res_true)[i],
                }
            )

print(f"\n{'grid':>6} {'re':>6} {'dAmp':>7} {'actual':>9} {'oracleAmp':>10} {'oracleShape':>12}")
for r in sorted(rows, key=lambda q: (q["grid"], q["re"])):
    print(
        f"{r['grid']:>6} {r['re']:>6.2f} {r['dAmp']:>+7.2f} {r['actual']:>9.3f} "
        f"{r['oracle_amp']:>10.3f} {r['oracle_shape']:>12.3f}"
    )


def agg(key):
    """Robust aggregate: median within grid, then equal weight across grids."""
    per = {}
    for r in rows:
        per.setdefault(r["grid"], []).append(r[key])
    med = {g: float(np.median(v)) for g, v in sorted(per.items())}
    return med, float(np.mean(list(med.values())))


print(f"\n{'':<14}" + "".join(f"{g:>10}" for g in sorted({r['grid'] for r in rows})) + f"{'ROBUST':>10}")
for key, label in (
    ("actual", "actual"),
    ("oracle_amp", "true amp"),
    ("oracle_shape", "true shape"),
):
    med, rob = agg(key)
    print(f"{label:<14}" + "".join(f"{v:>10.3f}" for v in med.values()) + f"{rob:>10.3f}")

print("\n(medians per grid; ROBUST = mean of those, the metric best.pt is selected on)")
