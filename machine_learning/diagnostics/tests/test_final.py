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

# Repo-relative: this file is <repo>/machine_learning/diagnostics/tests/.
REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

FAKE = tempfile.mkdtemp(prefix="brokenlibs_")

for name, msg in (
    (
        "pandas",
        "numpy.dtype size changed, may indicate binary incompatibility. "
        "Expected 96 from C header, got 88 from PyObject",
    ),
    (
        "torchvision",
        "operator torchvision::nms does not exist (torch version mismatch)",
    ),
    ("scipy", "No module named 'scipy._lib.array_api_compat'"),
):
    os.mkdir(os.path.join(FAKE, name))
    with open(os.path.join(FAKE, name, "__init__.py"), "w") as fh:
        fh.write(
            textwrap.dedent(f"""
            raise ImportError({msg!r})
        """)
        )

# Prepended, so these shadow the real installs.
sys.path.insert(0, FAKE)
sys.path.insert(1, os.path.join(REPO, "scripts"))
sys.path.insert(2, os.path.join(REPO, "machine_learning"))
os.chdir(os.path.join(REPO, "machine_learning"))

print("=" * 70)
print("Training path with pandas + torchvision + scipy all raising ImportError")
print("=" * 70)

# Confirm the shims really do bite. scipy joined the list when poisson.py landed: its
# body is copied from diagnostics/poisson_check.py, which DOES use scipy.fft, so an
# import creeping back in is the single most likely way the torch-only rule breaks.
for name in ("pandas", "torchvision", "scipy"):
    try:
        __import__(name)
        print(f"  !! {name} imported anyway -- shim not in effect")
        sys.exit(1)
    except ImportError as exc:
        print(f"  {name:<12} raises as intended: {str(exc)[:52]}...")
print()

for name in (
    "plotter",
    "ml_plotter",
    "data",
    "create_cfd_dataset",
    "cfd_resnet",
    "analyse_checkpoint",
    "diagnose_residuals",
    "poisson",
):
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

import argparse

import numpy as np
import torch

import config

config.set_dataset(os.environ.get("CFD_DATASET", "dataset_spdpconv"))

from data import pairs_from_index
from create_cfd_dataset import create_dataset, identity, split_pairs, pick_held_out_re
from cfd_resnet import (
    CorrectionResNet,
    build_loader,
    derive_params,
    make_input,
    make_target,
    reconstruct,
)

pairs = [
    p
    for p in pairs_from_index()
    if p.both_converged and min(p.grid_nx, p.grid_ny) >= 64
]
print(f"  pairs (min_side 64):        {len(pairs)}")

# Compose is the bit that used to come from torchvision -- exercise it for real.
ds = create_dataset(identity, dim=None, pairs=pairs[:4])
sample = ds[0]
# CFDCorrectionDataset returns psi_sp / psi_dp / residual, not "image" -- the latter
# is CFDClassifierDataset's key, and using it here made this test abort with a
# KeyError partway through, AFTER the import checks printed OK. So the import guard
# (the part the GPU jobs depend on) was passing while the end-to-end half never ran.
print(
    f"  Compose -> ToTensor gives:  {type(sample['psi_sp']).__name__} "
    f"{tuple(sample['psi_sp'].shape)}, params {tuple(sample['run_params'].shape)}"
)
for _k in ("psi_sp", "psi_dp", "residual"):
    assert torch.is_tensor(sample[_k]), f"Compose did not run ToTensor on {_k}"

held = pick_held_out_re(pairs, 4)
tr, va = split_pairs(pairs, held_out_re=held)
print(
    f"  split:                      {len(tr)} train / {len(va)} val (held-out Re {held})"
)

# build_loader takes the parsed args namespace, so mirror the defaults the trainer
# uses rather than inventing a second set of keyword arguments here.
args = argparse.Namespace(
    size_mode="fcn",
    batch_size=2,
    num_workers=0,
    seed=42,
    use_velocity=True,
    use_coords=True,
    use_params=True,
)
loader = build_loader(tr[:6], args, shuffle=False)

device, dtype = torch.device("cpu"), torch.float32

# rp_stats and amp_stats are fitted on TRAIN pairs in main(); same construction here.
rp_train = derive_params(
    np.array([p.re for p in tr[:6]], dtype=np.float64),
    np.array([p.scale for p in tr[:6]], dtype=np.float64),
)
rp_stats = (
    torch.tensor(rp_train.mean(0), device=device, dtype=dtype),
    torch.tensor(rp_train.std(0) + 1e-8, device=device, dtype=dtype),
)
amps = []
for p in tr[:6]:
    sp_a, _dp_a, res_a = p.load()
    amps.append(np.log10(np.sqrt((res_a**2).mean()) / np.sqrt((sp_a**2).mean())))
amp_stats = (
    torch.tensor(float(np.mean(amps)), device=device, dtype=torch.float64),
    torch.tensor(float(np.std(amps) + 1e-8), device=device, dtype=torch.float64),
)

cfg = argparse.Namespace(use_velocity=True, use_coords=True, use_params=True)
in_channels = 1 + 2 + 2 + 3
model = CorrectionResNet(
    in_channels=in_channels, width=8, dilations=(1, 2), padding_mode="replicate"
).to(dtype)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

batch = next(iter(loader))
x = make_input(batch, device, dtype, cfg, rp_stats)
tgt, amp, rms_sp = make_target(batch, device, dtype, amp_stats)
pred_shape, pred_logamp = model(x)
loss = torch.nn.functional.mse_loss(pred_shape, tgt) + torch.nn.functional.mse_loss(
    pred_logamp, amp
)
loss.backward()
opt.step()
print(f"  forward/backward on {tuple(x.shape)}: loss {loss.item():.4f}")

with torch.no_grad():
    res_hat = reconstruct(pred_shape, pred_logamp, rms_sp, amp_stats, shrink=1.0)
res_true = batch["residual"].to(device=device)
num = torch.linalg.vector_norm(
    (res_hat - res_true).reshape(res_hat.shape[0], -1), dim=1
)
den = torch.linalg.vector_norm(res_true.reshape(res_true.shape[0], -1), dim=1)
print(
    f"  reconstruct -> improvement: {(num / den).mean().item():.4f} "
    f"(untrained, >=1 expected)"
)

print()
print("=" * 70)
print("RESULT: PASS - full training path runs with pandas, torchvision and scipy broken")
print("=" * 70)
