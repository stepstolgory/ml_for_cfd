#!/usr/bin/env python
"""Smoke tests for the CFD correction ResNet.

These do NOT check that the model is *good* -- only that the plumbing works and that
the network can learn the objective it is actually trained on.

That last clause is the point. The previous version of this file overfit
``image_sp -> image_dp``: since psi_dp and psi_sp agree to ~7 decimal places, that is a
near-identity map, trivially learnable, and it passed regardless of the state of the
real SP->residual objective. The guarantee everyone relied on had never been
established for the task being trained.

The real-data test also runs on the LARGEST available grid, not the smallest. Below the
noise crossover the residual is float32 rounding noise (see diagnose_residuals.py), and
a sufficiently large network can memorise noise -- so an overfit test down there would
pass while telling you nothing about whether the target is learnable.

Run:  python smoke_test.py
      python smoke_test.py --max-grid 1024      # slower, closest to the real run
"""

import argparse
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from cfd_resnet import (
    CorrectionResNet,
    DEFAULT_DILATIONS,
    make_input,
    make_target,
    relative_L2,
)
from create_cfd_dataset import create_dataset, identity
from data import pairs_from_index

DTYPE = torch.float64
DEVICE = torch.device("cpu")

# No standardisation of the amplitude target: a single sample has zero variance, so
# train-set statistics are meaningless here.
AMP_STATS = (
    torch.tensor(0.0, dtype=DTYPE),
    torch.tensor(1.0, dtype=DTYPE),
)

SMOKE = SimpleNamespace(use_params=False, use_coords=False, use_velocity=False)

# Synthetic field side. Small enough that the real architecture trains in seconds.
SIDE = 32


def make_model(in_channels=1, width=32, depth=6):
    """The REAL architecture, not a scaled-down stand-in.

    An earlier version defaulted to width=16, depth=3 "so the tests stay quick" and
    then asserted a 1e-2 overfit ratio that config cannot reach -- it plateaus around
    1.8e-1 in 300 steps, so the suite failed on a model nobody trains. Measured on one
    fixed synthetic batch at 32^2, 300 steps:

        w=16 d=3   ratio 1.8e-01   (fails; needs ~1000 steps to reach 2.7e-03)
        w=64 d=3   ratio 1.2e-05
        w=32 d=6   ratio 8.8e-10   <- the deployed architecture, and only ~6s

    Testing the real thing is both more meaningful and fast enough, so there is no
    reason to test a proxy.
    """
    dilations = DEFAULT_DILATIONS[:depth]
    return CorrectionResNet(in_channels, width, dilations).to(DTYPE)


def _overfit(model, x, shape_t, amp_t, steps, lr):
    """Train on one fixed batch. Returns (first_loss, last_loss, final_relL2)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for i in range(steps):
        opt.zero_grad()
        shape_p, amp_p = model(x)
        loss = F.mse_loss(shape_p, shape_t) + F.mse_loss(amp_p, amp_t)
        loss.backward()
        opt.step()
        if i == 0:
            first = loss.item()
    with torch.no_grad():
        shape_p, _ = model(x)
        rel = relative_L2(shape_p, shape_t).mean().item()
    return first, loss.item(), rel


def test_plumbing():
    """One forward + backward: shapes, dtypes, and that gradients reach the stem."""
    torch.manual_seed(0)
    model = make_model()
    x = torch.randn(2, 1, SIDE, SIDE, dtype=DTYPE)

    shape_p, amp_p = model(x)

    # Field head is fully convolutional: output must match the input field exactly,
    # or the residual add inside each block would already have failed.
    assert shape_p.shape == (2, 1, SIDE, SIDE), shape_p.shape
    # Amplitude head collapses the field to one scalar per sample.
    assert amp_p.shape == (2,), amp_p.shape
    assert shape_p.dtype == DTYPE and amp_p.dtype == DTYPE

    loss = F.mse_loss(shape_p, torch.randn_like(shape_p)) + F.mse_loss(
        amp_p, torch.randn_like(amp_p)
    )
    assert torch.isfinite(loss), loss
    loss.backward()

    assert model.stem[0].weight.grad is not None, "no gradient reached the stem"
    assert model.amp_head[2].weight.grad is not None, "no gradient reached the amp head"
    print(f"[plumbing] OK  field={tuple(shape_p.shape)} amp={tuple(amp_p.shape)}")


def test_receptive_field():
    """The receptive field must actually cover a large fraction of the domain.

    The target is a globally-determined mode, so this is a correctness property of the
    architecture, not a nicety: an undilated 6-block stack sees 29 pixels of 1024.
    """
    model = make_model(depth=6)
    rf = model.receptive_field
    assert rf == 257, f"expected 257, got {rf}"
    print(f"[receptive-field] OK  {rf}x{rf} (undilated equivalent would be 29x29)")


def test_overfit_one_batch(steps=300, lr=1e-3):
    """Synthetic: train on one fake batch; the loss must collapse."""
    torch.manual_seed(0)
    model = make_model()
    x = torch.randn(2, 1, SIDE, SIDE, dtype=DTYPE)
    # Target independent of the input: pure memorisation, which is the point.
    shape_t = torch.randn(2, 1, SIDE, SIDE, dtype=DTYPE)
    amp_t = torch.randn(2, dtype=DTYPE)

    first, last, _ = _overfit(model, x, shape_t, amp_t, steps, lr)
    print(f"[overfit/fake] start={first:.3e}  end={last:.3e}  ratio={last / first:.2e}")
    assert last < first * 1e-2, "failed to overfit one batch -- check the wiring"
    print("[overfit/fake] OK")


def largest_grid_pairs(max_grid):
    """Converged runs at the largest grid size available, up to max_grid.

    Largest, not smallest: this is where the residual is a real solution error rather
    than rounding noise, so the test measures what it claims to.
    """
    pairs = [p for p in pairs_from_index() if p.both_converged]
    pairs = [p for p in pairs if p.grid_nx <= max_grid]
    if not pairs:
        return []
    biggest = max(p.grid_nx for p in pairs)
    return [p for p in pairs if p.grid_nx == biggest]


def test_overfit_real_batch(max_grid=128, steps=300, lr=1e-3):
    """Real data: overfit ONE real SP -> residual sample.

    This is the go/no-go for the architecture. If the network cannot drive a single
    genuine correction target close to zero, the problem is representational -- more
    data and more epochs will not help, and the receptive field or the head structure
    needs revisiting before any full run is worth submitting.
    """
    torch.manual_seed(0)
    pairs = largest_grid_pairs(max_grid)
    if not pairs:
        print("[overfit/real] SKIPPED -- no dataset available on this machine")
        return

    dataset = create_dataset(identity, dim=None, pairs=pairs[:1])
    batch = default_collate([dataset[0]])

    x = make_input(batch, DEVICE, DTYPE, SMOKE, None)
    shape_t, amp_t, _ = make_target(batch, DEVICE, DTYPE, AMP_STATS)
    model = make_model(in_channels=x.shape[1])

    first, last, rel = _overfit(model, x, shape_t, amp_t, steps, lr)
    grid = tuple(x.shape[-2:])
    print(
        f"[overfit/real] grid={grid}  start={first:.3e}  end={last:.3e}  "
        f"ratio={last / first:.2e}  relL2={rel:.4f}"
    )
    assert last < first * 1e-2, "failed to overfit one real residual"
    # relL2 = 1.0 is the score for predicting zeros, so anything near it means the
    # model learned nothing even with the target memorised in front of it.
    assert rel < 0.5, f"relL2 {rel:.3f} -- fitted the loss but not the field"
    print("[overfit/real] OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--max-grid",
        type=int,
        default=128,
        help="Largest grid for the real-data test. Cost scales with area: the full "
        "architecture takes ~6s for 300 steps at 32^2, so 128^2 is ~16x that. 512 and "
        "1024 are closer to the real run but have not been timed -- expect minutes to "
        "tens of minutes, and run them deliberately rather than as a routine check.",
    )
    args = ap.parse_args()

    test_plumbing()
    test_receptive_field()
    test_overfit_one_batch()
    test_overfit_real_batch(max_grid=args.max_grid)
    print("\nall smoke tests passed")
