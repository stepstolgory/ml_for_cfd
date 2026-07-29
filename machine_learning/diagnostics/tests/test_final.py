"""Does the SP->DP training path still work with pandas AND torchvision broken?

Simulates the real ARCHER2 failure rather than plain absence: a module that IS found
on sys.path but raises when executed. That distinction matters -- torch._dynamo probes
for optional packages with importlib.util.find_spec, and a finder that raises breaks
the probe itself, which is a test artefact rather than a real failure. A shim package
that imports-and-explodes keeps find_spec happy and fails only a genuine import.
"""

import os
import sys
import textwrap
import tempfile

FAKE = tempfile.mkdtemp(prefix="brokenlibs_")

for name, msg in (
    ("pandas", "numpy.dtype size changed, may indicate binary incompatibility. "
               "Expected 96 from C header, got 88 from PyObject"),
    ("torchvision", "operator torchvision::nms does not exist (torch version mismatch)"),
):
    os.mkdir(os.path.join(FAKE, name))
    with open(os.path.join(FAKE, name, "__init__.py"), "w") as fh:
        fh.write(textwrap.dedent(f'''
            raise ImportError({msg!r})
        '''))

# Prepended, so these shadow the real installs.
sys.path.insert(0, FAKE)
sys.path.insert(1, "/home/smikoyan/summer_internship/scripts")
sys.path.insert(2, "/home/smikoyan/summer_internship/machine_learning")
os.chdir("/home/smikoyan/summer_internship/machine_learning")

print("=" * 70)
print("Training path with pandas + torchvision both raising ImportError")
print("=" * 70)

# Confirm the shims really do bite.
for name in ("pandas", "torchvision"):
    try:
        __import__(name)
        print(f"  !! {name} imported anyway -- shim not in effect")
        sys.exit(1)
    except ImportError as exc:
        print(f"  {name:<12} raises as intended: {str(exc)[:52]}...")
print()

for name in ("plotter", "ml_plotter", "data", "create_cfd_dataset",
             "cfd_resnet", "analyse_checkpoint", "diagnose_residuals"):
    try:
        __import__(name)
        print(f"  import {name:<20} OK")
    except Exception as exc:
        print(f"  import {name:<20} FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)

# ------------------------------------------------------------------ real work, not just imports
print()
print("=" * 70)
print("End-to-end: build the dataset, run a training step, reconstruct a field")
print("=" * 70)

import numpy as np
import torch

import config
config.set_dataset("dataset_spdpconv")

from data import pairs_from_index
from create_cfd_dataset import create_dataset, identity, split_pairs, pick_held_out_re
from cfd_resnet import CorrectionResNet, build_loader, make_input, make_target, reconstruct

pairs = [p for p in pairs_from_index() if p.both_converged and min(p.grid_nx, p.grid_ny) >= 64]
print(f"  pairs (min_side 64):        {len(pairs)}")

# Compose is the bit that used to come from torchvision -- exercise it for real.
ds = create_dataset(identity, dim=None, pairs=pairs[:4])
sample = ds[0]
print(f"  Compose -> ToTensor gives:  {type(sample['image']).__name__} "
      f"{tuple(sample['image'].shape)}, params {tuple(sample['run_params'].shape)}")
assert torch.is_tensor(sample["image"]), "Compose did not run ToTensor"

held = pick_held_out_re(pairs, 4)
tr, va = split_pairs(pairs, held)
print(f"  split:                      {len(tr)} train / {len(va)} val (held-out Re {held})")

loader = build_loader(tr[:6], batch_size=1, shuffle=False, num_workers=0)
model = CorrectionResNet(width=8, depth=2, padding_mode="replicate")
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

batch = next(iter(loader))
sp = batch["sp"]
x = make_input(sp)
tgt, amp = make_target(batch["res"])
pred_shape, pred_logamp = model(x, batch["params"])
loss = torch.nn.functional.mse_loss(pred_shape, tgt)
loss.backward()
opt.step()
print(f"  forward/backward on {tuple(sp.shape)}: loss {loss.item():.4f}")

with torch.no_grad():
    rec = reconstruct(sp, pred_shape, pred_logamp, shrink=1.0)
num = torch.linalg.vector_norm(rec - (sp + batch["res"]))
den = torch.linalg.vector_norm(batch["res"])
print(f"  reconstruct -> improvement: {(num / den).item():.4f} (untrained, ~1 expected)")

print()
print("=" * 70)
print("RESULT: PASS - full training path runs with pandas and torchvision broken")
print("=" * 70)
