#!/usr/bin/env python
"""Smoke tests for the CFD ResNet training pipeline.

These do NOT check that the model is *good* -- only that the plumbing works:
the model builds, a batch flows through, gradients flow back, and the loop can
actually reduce the loss. They use tiny synthetic tensors so they run in a
second on CPU, sidestepping the expand->1024 slowness of the real data.

Run:  python smoke_test.py
"""

import torch
import torch.nn as nn

from cfd_resnet import ResNet, ResidualBlock, build_loaders
from data import pairs_from_index

# A tiny fixed problem: 2 samples, 1 channel, 32x32. float64 to match the
# model's .double() (dtype mismatch between model and data is a classic crash).
BATCH, CH, SIDE = 2, 1, 32
DTYPE = torch.float64


def make_model():
    # layers=1 -> the smallest version of your net. Same code path as training.
    return ResNet(ResidualBlock, 1).double()


def fake_batch():
    # Random input and an *independent* random target. The net must learn to
    # map this specific x to this specific y -- pure memorisation, which is
    # exactly what "overfit one batch" relies on.
    x = torch.randn(BATCH, CH, SIDE, SIDE, dtype=DTYPE)
    y = torch.randn(BATCH, CH, SIDE, SIDE, dtype=DTYPE)
    return x, y


def test_plumbing():
    """One forward + backward. Checks shapes, dtype, and that grads flow."""
    torch.manual_seed(0)
    model = make_model()
    x, y = fake_batch()

    pred = model(x)

    # 1. Field-in, field-out: output must match input shape, or the `x += residual`
    #    skip inside forward() would have failed. This guards the head/padding.
    assert pred.shape == x.shape, f"shape {pred.shape} != {x.shape}"
    # 2. No dtype surprise.
    assert pred.dtype == DTYPE, pred.dtype

    loss = nn.MSELoss()(pred, y)
    # 3. Loss is a finite scalar (catches NaN/inf immediately).
    assert torch.isfinite(loss), loss

    loss.backward()
    # 4. Backprop actually reached the first conv -- if this grad is None, the
    #    graph is disconnected somewhere and no learning could happen.
    assert model.stem[0].weight.grad is not None, "no gradient reached the stem"

    print(f"[plumbing] OK  out={tuple(pred.shape)}  loss={loss.item():.3e}")


def _overfit(model, x, y, steps, lr):
    """Train `model` on the single fixed (x, y) for `steps`. Returns (first, last).

    Shared by the synthetic and real-data overfit tests so the loop lives in one
    place. This is the exact five-line core from cfd_resnet.main().
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    first = None
    for i in range(steps):
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        if i == 0:
            first = loss.item()
    return first, loss.item()


def test_overfit_one_batch(steps=300, lr=1e-3):
    """Synthetic: train on one fake batch; the loss must collapse toward ~0."""
    torch.manual_seed(0)
    model = make_model()
    x, y = fake_batch()

    first, last = _overfit(model, x, y, steps, lr)

    print(f"[overfit/fake] start={first:.3e}  end={last:.3e}  ratio={last / first:.2e}")
    # If the net can't drive one batch down by ~2 orders of magnitude, something
    # in the wiring (target, skip, frozen params, lr) is wrong.
    assert last < first * 1e-2, "model failed to overfit one batch -- check wiring"
    print("[overfit/fake] OK")


def smallest_grid_pairs():
    """The converged runs at the smallest grid size -- the cheapest real data."""
    pairs = [p for p in pairs_from_index() if p.both_converged]
    smallest = min(p.grid_nx for p in pairs)
    return [p for p in pairs if p.grid_nx == smallest]


def test_overfit_real_batch(steps=300, lr=1e-3):
    """Real data: same overfit check, but on one real SP/DP field pair.

    This additionally exercises the data path -- loading, the transform, the
    channel dim -- that the synthetic test skips. fcn mode keeps native size and
    forces batch_size=1, so a small-grid field trains in milliseconds.
    """
    torch.manual_seed(0)
    pairs = smallest_grid_pairs()
    loader = build_loaders("fcn", shuffle=False, pairs=pairs)
    batch = next(iter(loader))          # one real batch (batch_size forced to 1)

    x = batch["image_sp"].double()      # already float64; .double() is belt-and-braces
    y = batch["image_dp"].double()
    model = make_model()

    first, last = _overfit(model, x, y, steps, lr)

    print(f"[overfit/real] grid={tuple(x.shape[-2:])}  start={first:.3e}  "
          f"end={last:.3e}  ratio={last / first:.2e}")
    assert last < first * 1e-2, "model failed to overfit one real batch"
    print("[overfit/real] OK")


if __name__ == "__main__":
    test_plumbing()
    test_overfit_one_batch()
    test_overfit_real_batch()
    print("\nall smoke tests passed")
