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

print()
print("=" * 70)
print("Conditioning feature: log2(grid), not log2(scale)")
print("=" * 70)

# This cannot be checked by reproducing a past run. Every existing sweep has
# grid = 32*scale, so log2(grid) = log2(scale) + 5 EXACTLY and the two formulas are
# numerically identical -- a reproduce test passes whether or not grid_nx is actually
# threaded through. It only diverges once the box base moves, which is precisely the
# transfer sweep the feature was changed for. So assert the divergence directly.
import numpy as _np  # noqa: E402

from cfd_resnet import LEGACY_MBASE, derive_params  # noqa: E402

_re, _sc = _np.array([2.0]), _np.array([16.0])

_legacy = float(derive_params(_re, _sc)[0, 1])
_same = float(derive_params(_re, _sc, grid_nx=_np.array([LEGACY_MBASE * 16.0]))[0, 1])
_moved = float(derive_params(_re, _sc, grid_nx=_np.array([24.0 * 16.0]))[0, 1])

print(f"  scale=16, no grid_nx (legacy fallback) : log2_grid = {_legacy:.6f}")
print(f"  scale=16, grid_nx = {LEGACY_MBASE}*16 = {LEGACY_MBASE * 16:<4}   : "
      f"log2_grid = {_same:.6f}")
print(f"  scale=16, grid_nx = 24*16 = 384        : log2_grid = {_moved:.6f}")

if abs(_legacy - _same) > 1e-12:
    print("  !! fallback disagrees with grid_nx at the legacy base -- every past "
          "checkpoint would be re-analysed under a shifted feature")
    sys.exit(1)
if abs(_moved - _same) < 1e-6:
    print("  !! grid_nx is being ignored: a 24-base grid gives the same feature as a "
          "32-base one, so the box-size transfer test cannot be interpreted")
    sys.exit(1)
print("  fallback matches at the legacy base, and grid_nx bites when the box moves")

print()
print("=" * 70)
print("Held-out sweep loading: --test-dataset must read the OTHER sweep")
print("=" * 70)

# _reroot() rebuilds every stored psi path under config.DATASET_DIR, eagerly, at Pair
# construction. Read a second sweep's index without redirecting that and you get the
# second sweep's index ROWS re-rooted onto the FIRST sweep's FILES -- and because every
# sweep shares the re_<re>/<single|double>/psi_<n>.dat layout, a same-named file
# usually exists, so it loads silently and scores the training data. A transfer test
# that quietly evaluates the training set looks like success, which is why this is
# checked rather than trusted.
import glob as _glob  # noqa: E402

import config  # noqa: E402
from data import load_test_pairs, pairs_from_index, select_pairs  # noqa: E402

_train_sweep = config.DATASET_NAME
_indexed = {
    os.path.basename(d)
    for d in _glob.glob(os.path.join(config.DATA_DIR, "datasets", "*"))
    if os.path.exists(os.path.join(d, "dataset_index.csv"))
} - {_train_sweep}
# Prefer a sweep whose provenance is known, so the check reads the same way on every
# machine; fall back to whatever is indexed rather than skipping.
_others = [s for s in ("dataset_spdpconv", "dataset_snap8", "dataset_snap3")
           if s in _indexed] or sorted(_indexed)

if not _others:
    print(f"  SKIP: only one indexed sweep present ({_train_sweep}); the re-rooting "
          f"check needs two")
else:
    _other = _others[0]
    _saved_dir = config.DATASET_DIR
    _tp = load_test_pairs(_other)
    print(f"  training sweep = {_train_sweep}, test sweep = {_other} "
          f"({len(_tp)} pairs)")

    _bad = [p for p in _tp if f"/datasets/{_other}/" not in p.single_psi]
    if _bad:
        print(f"  !! {len(_bad)} pair(s) re-rooted onto the WRONG sweep, e.g. "
              f"{_bad[0].single_psi}")
        print("     a transfer test would silently score the TRAINING data")
        sys.exit(1)
    print(f"  every path points into {_other}")

    if config.DATASET_DIR != _saved_dir:
        print(f"  !! config.DATASET_DIR left at {config.DATASET_DIR}, expected "
              f"{_saved_dir} -- the redirect must be scoped")
        sys.exit(1)
    print("  config.DATASET_DIR restored after loading")

    if not os.path.exists(_tp[0].single_psi):
        print(f"  !! {_tp[0].single_psi} does not exist")
        sys.exit(1)
    print("  the field it points at exists on disk")

# select_pairs: the filters must actually reduce the set. `if (x for x in xs)` is a
# generator OBJECT and always truthy, so a bare genexp silently keeps everything --
# which is exactly what --test-re-values did until 2026-08-04.
_pool = [p for p in pairs_from_index() if p.both_converged]
_re0 = sorted({float(p.re) for p in _pool})[0]
_g0 = sorted({int(p.grid_nx) for p in _pool})[0]

_by_re = select_pairs(_pool, re_values=[_re0])
_by_grid = select_pairs(_pool, grids=[_g0])
print(f"  select_pairs re={_re0:g}: {len(_by_re)} of {len(_pool)} pairs")
print(f"  select_pairs grid={_g0}: {len(_by_grid)} of {len(_pool)} pairs")
if len(_by_re) >= len(_pool) or not all(abs(p.re - _re0) < 1e-9 for p in _by_re):
    print("  !! the Re filter is not filtering (bare generator expression?)")
    sys.exit(1)
if len(_by_grid) >= len(_pool) or not all(p.grid_nx == _g0 for p in _by_grid):
    print("  !! the grid filter is not filtering")
    sys.exit(1)

try:
    select_pairs(_pool, re_values=[99999.0])
    print("  !! an absent Re was accepted instead of aborting")
    sys.exit(1)
except SystemExit as exc:
    if "not present" not in str(exc):
        raise
print("  filters reduce the set, and an absent value aborts by name")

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
