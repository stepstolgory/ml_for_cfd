"""ResNet for the single- -> double-precision CFD correction task.

Given a single-precision streamfunction psi_sp, predict the precision-induced error
field res = psi_dp - psi_sp, so a cheap low-precision run can be corrected to look
like an expensive high-precision one.

The design follows Haridas et al. (2022), Appl. Energy Combust. Sci. 12, 100081, with
three deliberate departures forced by this problem's physics. See
docs/model_fixes_explained.md for the full reasoning; in brief:

  * DILATED blocks. The correction is a globally-determined mode (lag-1 spatial
    autocorrelation ~1.0), but a stack of 3x3 stride-1 convolutions sees only 29
    pixels of a 1024-wide domain. Per-block dilation lifts the receptive field to
    257 for no extra parameters.
  * NO normalisation layers, as in the reference network. InstanceNorm strips the
    per-sample mean and variance at every layer -- exactly the amplitude information
    being predicted -- and with affine=False contributes no learnable parameters.
  * REPLICATE padding, not the paper's periodic. Their domain is periodic; this one is
    a box with Dirichlet psi boundary conditions (F-SER/boundary_ser.f90).

    This was zero padding until it was measured. On job 14519804 the prediction error
    carries step artefacts at a power-of-two ladder of offsets from the domain edge --
    512^2 y-edges at [1, 8, 16, 32, 64, 511], 3-4.5x the median gradient, and absent
    from the target -- which is each dilated layer injecting a step at `dilation` pixels
    from the border. Zero padding is also simply the wrong constant: the input is
    STANDARDISED per sample (make_input), so padding with 0 pads with the domain mean,
    whereas psi at a Dirichlet wall takes specific non-mean values. Replicate at least
    extends the boundary value it actually has.

    Keep it in proportion. Excluding a 64-pixel border and rescoring the shape head
    gains 25-37% at 64^2/128^2 but only 6-10% at 512^2/1024^2 -- the contaminated band
    is a fixed pixel width, so it dominates small domains and barely touches large ones.
    This is a real artefact and a cheap fix, not the main source of error.

The target is split into a shape and an amplitude (see make_target): dividing the
target by its own RMS, as an earlier version did, normalises by a quantity that is
unknown at inference, giving a model whose loss can look excellent while being
impossible to actually apply.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config
from create_cfd_dataset import (
    SizeGroupedBatchSampler,
    create_dataset,
    cv_folds_re,
    expand_transform,
    identity,
    pick_held_out_re,
    split_pairs,
)
from data import pairs_from_index
from ml_plotter import plot_loss_curves

# Per-block dilation. Receptive field = 1 + 2 (stem) + 4*sum(dilations) + 2 (head),
# so [1,2,4,8,16,32] gives 257 -- a quarter of a 1024 domain, versus 29 undilated.
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32)


class ResidualBlock(nn.Module):
    """Conv -> ReLU -> Conv -> (+input) -> ReLU, at a fixed dilation.

    No normalisation layer, matching the reference network. bias=True because there
    is no following norm to absorb a shift.
    """

    def __init__(
        self, channels: int, dilation: int = 1, padding_mode: str = "replicate"
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, 3, padding=dilation, dilation=dilation,
            padding_mode=padding_mode,
        )
        self.conv2 = nn.Conv2d(
            channels, channels, 3, padding=dilation, dilation=dilation,
            padding_mode=padding_mode,
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + x)


class CorrectionResNet(nn.Module):
    """Fully convolutional trunk with a field head and a scalar amplitude head.

    The field head predicts the correction's SHAPE (unit RMS); the amplitude head
    predicts its SIZE relative to the input, log10(rms(res)/rms(psi_sp)). Splitting
    them keeps the field loss well-conditioned -- the raw residual spans orders of
    magnitude across grid sizes -- and, critically, makes the prediction reconstructible
    at inference, where rms(psi_sp) is known and rms(res) is not.

    Amplitude is predicted from pooled trunk features. The input is standardised per
    sample, so it carries no amplitude information itself; the signal comes from the
    conditioning planes (grid scale, Reynolds number), which is the correct physics --
    stagnation error is set by how slowly Jacobi converges on that grid.
    """

    def __init__(
        self,
        in_channels=1,
        width=32,
        dilations=DEFAULT_DILATIONS,
        padding_mode="replicate",
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, padding_mode=padding_mode),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                ResidualBlock(width, dilation=d, padding_mode=padding_mode)
                for d in dilations
            ]
        )
        self.field_head = nn.Conv2d(
            width, 1, 3, padding=1, padding_mode=padding_mode
        )
        self.amp_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, 1),
        )

    @property
    def receptive_field(self) -> int:
        d = [b.conv1.dilation[0] for b in self.blocks]
        return 1 + 2 + 4 * sum(d) + 2

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.field_head(h), self.amp_head(h).squeeze(-1)


# --------------------------------------------------------------------------------
# Field helpers
# --------------------------------------------------------------------------------


def _rms(t):
    """Per-sample RMS over the field dims -> [N, 1, 1, 1] for broadcasting."""
    return torch.sqrt((t**2).mean(dim=(1, 2, 3), keepdim=True))


def _grad(t):
    """Central-difference (d/dy, d/dx) with replicate padding at the border."""
    tp = F.pad(t, (1, 1, 1, 1), mode="replicate")
    dy = 0.5 * (tp[:, :, 2:, 1:-1] - tp[:, :, :-2, 1:-1])
    dx = 0.5 * (tp[:, :, 1:-1, 2:] - tp[:, :, 1:-1, :-2])
    return dy, dx


def _laplacian(t):
    """5-point Laplacian, the stencil the solver's Jacobi step relaxes."""
    tp = F.pad(t, (1, 1, 1, 1), mode="replicate")
    return (
        tp[:, :, 2:, 1:-1]
        + tp[:, :, :-2, 1:-1]
        + tp[:, :, 1:-1, 2:]
        + tp[:, :, 1:-1, :-2]
        - 4.0 * t
    )


def derive_params(re, scale):
    """Physical conditioning features from the raw (re, scale) columns.

    Three fixes over feeding (re, scale) directly:
      * effective Re. The solver rescales it -- `re = re_in / scalefactor`
        (cfd_ser.f90:264) -- so (re=2, scale=1) and (re=2, scale=32) are 32x apart
        physically but were handed the model as the same number.
      * log2(scale). Values {1..32} standardised linearly are badly skewed.
      * irrotational flag. re = -1 is a *sentinel* selecting Laplace flow, not a
        Reynolds number, and standardising it as one is meaningless.

    Works on numpy arrays or torch tensors.
    """
    is_irrot = (re < 0).to(re.dtype) if torch.is_tensor(re) else (re < 0).astype(re.dtype)
    lib = torch if torch.is_tensor(re) else np
    eff_re = lib.where(re < 0, lib.zeros_like(re), re / scale)
    log2_scale = lib.log2(scale)
    stack = lib.stack if torch.is_tensor(re) else np.stack
    return stack([eff_re, log2_scale, is_irrot], -1)


def batch_params(batch, device, dtype):
    rp = batch["run_params"].to(device=device, dtype=torch.float64)
    return derive_params(rp[:, 0], rp[:, 1]).to(dtype)


def make_input(batch, device, dtype, cfg, rp_stats):
    """Assemble the model input.

    The field is STANDARDISED, not just RMS-scaled: psi spans e.g. [-6.6, 168.6] with
    RMS 81, so dividing by RMS alone leaves ~97% of the signal as a constant offset,
    and the stem has no normalisation to remove it.

    Optional extra planes:
      velocity  -- grad(psi), the offset-free physically meaningful quantity.
      coords    -- normalised x/W, y/H. The geometry scales with the grid, so in
                   normalised coordinates the inlet/outlet holes sit in the same
                   place at every resolution.
      params    -- derive_params(), tiled as constant planes.
      laplacian -- lap(psi_sp). See the note below; this is the physics channel.
    """
    x = batch["image_sp"].to(device=device)  # float64
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-30
    chans = [((x - mean) / std).to(dtype)]

    if cfg.use_velocity:
        dy, dx = _grad(x)
        chans += [(dy / (_rms(dy) + 1e-30)).to(dtype), (dx / (_rms(dx) + 1e-30)).to(dtype)]

    if cfg.use_laplacian:
        # lap(psi_sp) is the closest thing to the PDE residual obtainable without the
        # vorticity field, which the dataset does not store.
        #
        # At the fixed point lap(psi) = zet, so r_sp = lap(psi_sp) - zet_sp measures how
        # far the SP field is from solving its own equation -- and the Poisson identity
        # lap(c) = (zet_dp - zet_sp) - r_sp makes r_sp the SOURCE TERM whose solution is
        # the target. On the 6 irrotational runs zet == 0 identically, so this channel IS
        # r_sp exactly, and there an explicit solve of that Poisson problem scores 1e-4
        # against 0.821 for this network (diagnostics/poisson_check.py).
        #
        # For Re >= 0 it is zet_sp + r_sp, so vorticity-dominated rather than the true
        # residual. That is a real limitation and not a fatal one: it is still strictly
        # more physics than the network currently sees, which is none. The prediction to
        # check afterwards is that the gain concentrates on the irrotational pairs -- if
        # it does, r_sp is what matters and the zet dump is worth its cost.
        #
        # RMS-normalised per sample, like the velocity planes: the raw magnitude spans
        # orders of magnitude across grid sizes (it carries the same N^2 growth as the
        # residual itself), and the amplitude head already receives scale information
        # through the conditioning planes.
        lap = _laplacian(x)
        chans.append((lap / (_rms(lap) + 1e-30)).to(dtype))

    n, _, h, w = x.shape
    if cfg.use_coords:
        ys = torch.linspace(0, 1, h, device=device, dtype=dtype)
        xs = torch.linspace(0, 1, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        chans += [gy.expand(n, 1, h, w), gx.expand(n, 1, h, w)]

    if cfg.use_params:
        rp = batch_params(batch, device, dtype)
        mean_p, std_p = rp_stats
        rp = (rp - mean_p) / std_p
        chans.append(rp.view(n, rp.shape[1], 1, 1).expand(n, rp.shape[1], h, w))

    return torch.cat(chans, dim=1)


def make_target(batch, device, dtype, amp_stats):
    """Split the correction into a unit-RMS shape and a standardised log-amplitude.

    Returns (shape, amp, rms_sp), where the reconstruction at inference is

        res_hat = rms_sp * 10**(amp_hat * amp_std + amp_mean) * shape_hat

    Every factor on the right is available from psi_sp alone -- which is the point.
    """
    res = batch["residual"].to(device=device)  # float64
    sp = batch["image_sp"].to(device=device)
    rms_res, rms_sp = _rms(res), _rms(sp)
    shape = (res / (rms_res + 1e-300)).to(dtype)
    amp = torch.log10(rms_res.flatten() / (rms_sp.flatten() + 1e-300) + 1e-300)
    amp_mean, amp_std = amp_stats
    return shape, ((amp - amp_mean) / amp_std).to(dtype), rms_sp


def relative_L2(pred, target, eps=1e-30):
    """Per-sample ||pred - target|| / ||target||, meaned. 1.0 == predicted zeros."""
    n = pred.shape[0]
    num = torch.linalg.vector_norm(pred.reshape(n, -1) - target.reshape(n, -1), dim=1)
    den = torch.linalg.vector_norm(target.reshape(n, -1), dim=1)
    return num / (den + eps)


def reconstruct(shape_pred, amp_pred, rms_sp, amp_stats, shrink=1.0):
    """Rebuild the correction field in float64 from the two heads.

    ``shrink`` (gamma) damps the whole correction toward zero. It exists because the
    improvement ratio is wildly ASYMMETRIC in amplitude error: writing the predicted
    amplitude as a factor f times the true one, a perfect shape gives

        improvement = |f - 1|

    so under-predicting is bounded (f -> 0 gives 1.0, i.e. no worse than not
    correcting) while over-predicting is unbounded (f = 10 gives 9.0). Measured on
    job 14518655, the held-out 1024^2 Re=3.25 run over-predicted by 9.5x and scored
    8.79 on its own; with the true amplitude that same sample scores 0.686. One scalar
    is enough to insure against that, and gamma = 0 recovers exactly "do nothing".

    Calibrate it on the TRAIN set (calibrate_shrink) -- one parameter fitted on data
    the model already saw, not a free knob tuned on validation.
    """
    amp_mean, amp_std = amp_stats
    shape = shape_pred.double()
    shape = shape / (_rms(shape) + 1e-300)  # the head is only asked for a direction
    amp = amp_pred.double() * amp_std + amp_mean
    return shrink * rms_sp * torch.pow(10.0, amp).view(-1, 1, 1, 1) * shape


def robust_aggregate(per_grid) -> float:
    """Median within each grid, then equal weight across grids.

    The single definition of the selection metric. evaluate() and calibrate_shrink()
    both call it, so a calibrated gamma optimises exactly the number that picks
    best.pt rather than something correlated with it.
    """
    if not per_grid:
        return float("inf")
    return float(np.mean([float(np.median(v)) for v in per_grid.values()]))


def improvement_ratio(shape_pred, amp_pred, batch, device, amp_stats, shrink=1.0):
    """||(psi_sp + res_hat) - psi_dp|| / ||psi_sp - psi_dp||, per sample, in float64.

    The headline metric: below 1.0 the correction genuinely moves the SP field toward
    DP; at or above 1.0 it is making things worse. relative-L2 on the normalised shape
    cannot express this, because it never reconstitutes a field.
    """
    sp = batch["image_sp"].to(device=device)
    res_true = batch["residual"].to(device=device)
    res_hat = reconstruct(shape_pred, amp_pred, _rms(sp), amp_stats, shrink)
    n = sp.shape[0]
    num = torch.linalg.vector_norm((res_hat - res_true).reshape(n, -1), dim=1)
    den = torch.linalg.vector_norm(res_true.reshape(n, -1), dim=1)
    return num / (den + 1e-300)


def physics_residual(shape_pred, amp_pred, batch, device, amp_stats):
    """Laplace-equation violation of the corrected field, on irrotational runs only.

    The solver relaxes psi_new = 0.25*(4-neighbour sum) - zet/4, so at the fixed point
    the Laplacian of psi balances the vorticity. For Re = -1 (irrotational) zet is
    identically zero and the steady state satisfies laplacian(psi) = 0, which is
    checkable from psi alone.

    For Re >= 0 it is NOT: the dataset stores only psi, never zet, so the vorticity
    term cannot be formed and this residual would be wrong rather than merely weak.
    Those samples are therefore masked out. This is a real limitation of the physics
    term, not a simplification -- extending it means dumping zet from the solver.
    """
    sp = batch["image_sp"].to(device=device)
    res_hat = reconstruct(shape_pred, amp_pred, _rms(sp), amp_stats)
    lap = _laplacian(sp + res_hat)[:, :, 1:-1, 1:-1]  # drop the replicate-padded border

    rp = batch["run_params"].to(device=device, dtype=torch.float64)
    irrot = (rp[:, 0] < 0).view(-1, 1, 1, 1)
    if not irrot.any():
        # Multiply through rather than returning a fresh zero: a detached constant
        # would break backward() on a batch with no irrotational runs.
        return (lap * 0.0).sum()
    # Scale-free: compare curvature against the field's own curvature scale.
    denom = _rms(_laplacian(sp)[:, :, 1:-1, 1:-1]) + 1e-300
    return ((lap / denom) ** 2 * irrot).sum() / (irrot.sum() * lap[0].numel())


# --------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------


def build_loader(pairs, args, shuffle):
    transform = expand_transform if args.size_mode == "expand" else identity
    dataset = create_dataset(transform, dim=config.MAX_SIDE_LENGTH, pairs=pairs)
    if args.size_mode == "expand":
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
        )
    else:
        # Native size: fields of different sizes cannot be stacked, so batch within
        # each grid size. Activation memory scales with area, so halve the batch for
        # each doubling of the side, relative to 256^2, with a floor of 2 -- the whole
        # point is to stop taking one-sample gradient steps.
        caps = {
            s: max(2, args.batch_size // max(1, (s // 256) ** 2))
            for s in (32, 64, 128, 256, 512, 1024)
        }
        loader = DataLoader(
            dataset,
            batch_sampler=SizeGroupedBatchSampler(
                dataset.grid_sizes, max_batch=caps, shuffle=shuffle, seed=args.seed
            ),
            num_workers=args.num_workers,
        )
    return loader


# --------------------------------------------------------------------------------
# Eval
# --------------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, loader, device, dtype, args, rp_stats, amp_stats):
    """Mean loss plus per-grid relL2, amplitude error and improvement ratio.

    Two aggregates of the improvement ratio are reported, and the difference between
    them matters:

      improvement         plain mean over all val samples. Kept because it is the
                          number the write-up quotes, but it is a mean of RATIOS over
                          a deliberately heterogeneous dataset and a single sample can
                          own it. Measured on dataset_converged: at 1024^2 the held-out
                          Re=3.25 run sits ~2 decades below its grid-mates in
                          amplitude, and a per-grid-mean amplitude predictor scores
                          15.4 on it -- dragging that grid's 4-sample mean from 0.72
                          to 4.38.
      improvement_robust  median WITHIN each grid (an outlier cannot move a median),
                          then equal weight ACROSS grids (so the strata that happen to
                          have more samples, or larger fields, do not dominate).

    Selection runs on improvement_robust. Checkpointing on the plain mean picks the
    weights that are least-bad on whichever grid is currently worst, which is not the
    same thing as the best model.

    ``amp`` is the amplitude error in log10 units, i.e. directly comparable to the
    log10(2) = 0.30 budget within which a correction can help at all. It is
    de-standardised here rather than left in units of amp_std, because the whole point
    of reading it is to compare it against that fixed physical threshold.
    """
    model.eval()
    amp_std = amp_stats[1]
    # None means "not fitted yet" (the default); during training the correction is
    # undamped. Written out rather than `or 1.0` so an explicit --amp-shrink 0 works.
    shrink = getattr(args, "amp_shrink", None)
    shrink = 1.0 if shrink is None else float(shrink)
    tot = {"loss": 0.0, "n": 0}
    per_grid = {}
    for batch in loader:
        x = make_input(batch, device, dtype, args, rp_stats)
        shape_t, amp_t, _ = make_target(batch, device, dtype, amp_stats)
        shape_p, amp_p = model(x)

        loss = F.mse_loss(shape_p, shape_t) + args.amp_weight * F.mse_loss(amp_p, amp_t)
        rel = relative_L2(shape_p, shape_t)
        imp = improvement_ratio(shape_p, amp_p, batch, device, amp_stats, shrink)
        amp_err = (amp_p - amp_t).abs().double() * amp_std  # -> log10 units

        n = x.size(0)
        tot["loss"] += loss.item() * n
        tot["n"] += n
        for i, g in enumerate(batch["grid_nx"].tolist()):
            d = per_grid.setdefault(g, {"rel": [], "imp": [], "amp": []})
            d["rel"].append(rel[i].item())
            d["imp"].append(imp[i].item())
            d["amp"].append(amp_err[i].item())

    n = max(tot["n"], 1)
    stats = {
        g: {
            "rel": float(np.mean(d["rel"])),
            "imp": float(np.mean(d["imp"])),
            "imp_med": float(np.median(d["imp"])),
            "amp": float(np.mean(d["amp"])),
            "n": len(d["imp"]),
        }
        for g, d in sorted(per_grid.items())
    }
    summary = {
        "loss": tot["loss"] / n,
        "relL2": float(np.mean([v for d in per_grid.values() for v in d["rel"]])),
        "improvement": float(np.mean([v for d in per_grid.values() for v in d["imp"]])),
        "improvement_robust": robust_aggregate({g: d["imp"] for g, d in per_grid.items()}),
        "amp_log10": float(np.mean([v for d in per_grid.values() for v in d["amp"]])),
        "per_grid": stats,
    }
    return summary


@torch.no_grad()
def calibrate_shrink(model, loader, device, dtype, args, rp_stats, amp_stats, gammas=None):
    """Fit the damping factor gamma on whichever split `loader` holds.

    Call it on TRAIN. Sweeping gamma on validation and then quoting the validation
    score would be selecting on the test set; gamma is a model parameter like any
    other and belongs to the fit.

    The correction is linear in gamma, so every gamma is scored from ONE forward pass
    per batch -- the sweep is essentially free. gamma = 0 scores exactly 1.0 on every
    sample (predict nothing), which is the guarantee that makes this safe: the fitted
    gamma can never be worse than not correcting, on the data it was fitted to.
    """
    if gammas is None:
        gammas = np.round(np.arange(0.0, 1.51, 0.05), 3)
    model.eval()
    per_gamma = {float(g): {} for g in gammas}
    for batch in loader:
        x = make_input(batch, device, dtype, args, rp_stats)
        shape_p, amp_p = model(x)
        sp = batch["image_sp"].to(device=device)
        res_true = batch["residual"].to(device=device)
        # Unit-gamma correction; scaling it is exact, so no re-forward is needed.
        res_hat = reconstruct(shape_p, amp_p, _rms(sp), amp_stats, 1.0)
        n = sp.shape[0]
        den = torch.linalg.vector_norm(res_true.reshape(n, -1), dim=1) + 1e-300
        grids = batch["grid_nx"].tolist()
        for g in gammas:
            num = torch.linalg.vector_norm(
                (float(g) * res_hat - res_true).reshape(n, -1), dim=1
            )
            vals = (num / den).tolist()
            for i, side in enumerate(grids):
                per_gamma[float(g)].setdefault(side, []).append(vals[i])

    curve = {g: robust_aggregate(d) for g, d in per_gamma.items()}
    best_g = min(curve, key=lambda g: curve[g])
    return float(best_g), curve


def parse_args():
    p = argparse.ArgumentParser(description="CFD SP->DP correction ResNet")
    p.add_argument("--dataset", default=None, help="Sweep under data/datasets/.")
    p.add_argument("--size-mode", choices=["fcn", "expand"], default="fcn")
    p.add_argument("--precision", choices=["f32norm", "f64"], default="f32norm")
    p.add_argument(
        "--loss",
        choices=["mse", "physics", "both"],
        default="mse",
        help="Data term, physics residual, or a weighted sum. The physics term only "
        "applies to irrotational (Re=-1) runs -- see physics_residual().",
    )
    p.add_argument("--physics-weight", type=float, default=1.0)
    p.add_argument("--amp-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="./runs/local")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch at 256^2; halved per side-doubling above that (16/4/2 at "
        "256/512/1024), floor 2.",
    )
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument(
        "--padding-mode",
        choices=["replicate", "zeros", "reflect", "circular"],
        default="replicate",
        help="Convolution padding. Default changed from zeros after the boundary "
        "artefact measured on job 14519804 -- see the module docstring. Pass 'zeros' "
        "to reproduce runs up to and including 14519804/14519841.",
    )
    p.add_argument(
        "--min-side",
        type=int,
        default=None,
        help="Only train on grids >= this. Below the crossover the residual is float32 "
        "rounding noise and unlearnable -- run diagnose_residuals.py to find it.",
    )
    p.add_argument("--max-side", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument(
        "--held-out-re",
        type=int,
        default=4,
        help="Number of Reynolds numbers reserved for validation (0 = random split). "
        "Drawn from the INTERIOR only, so it can never hold out the endpoints.",
    )
    p.add_argument(
        "--held-out-re-values",
        type=float,
        nargs="+",
        default=None,
        metavar="RE",
        help="Hold out these exact Reynolds numbers instead of drawing a count. "
        "Overrides --cv-folds and --held-out-re. This is the only way to validate on "
        "an ENDPOINT (e.g. --held-out-re-values 3.7), which the other two deliberately "
        "exclude -- so it is how extrapolation past the sampled range gets measured "
        "rather than interpolation within it.",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Run one fold of a K-fold cross-validation over Reynolds number. "
        "Overrides --held-out-re. Folds are disjoint and exhaustive over the interior "
        "Re values, so K runs at --fold 0..K-1 cover every condition exactly once. "
        "Use this before quoting a number: the single seed-42 split of job 14518655 "
        "put Re=3.25 on the 1024^2 amplitude branch boundary, the hardest draw available.",
    )
    p.add_argument("--fold", type=int, default=0, help="Which CV fold to hold out.")
    p.add_argument(
        "--amp-shrink",
        type=float,
        default=None,
        help="Damping factor on the reconstructed correction. Default (None) fits it "
        "on the train set after training and reports both. Pass a float to force one, "
        "or 1.0 to disable. See reconstruct().",
    )
    p.add_argument("--use-params", dest="use_params", action="store_true", default=True)
    p.add_argument("--no-params", dest="use_params", action="store_false")
    p.add_argument("--no-coords", dest="use_coords", action="store_false", default=True)
    p.add_argument("--no-velocity", dest="use_velocity", action="store_false", default=True)
    p.add_argument(
        "--laplacian",
        dest="use_laplacian",
        action="store_true",
        default=False,
        help="Add lap(psi_sp) as an input plane. On irrotational runs this is exactly "
        "r_sp, the source term of the Poisson problem whose solution is the target; for "
        "Re >= 0 it is zet_sp + r_sp. Defaults OFF so it is an explicit, attributable "
        "change rather than a silent shift in the baseline.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.dataset:
        config.set_dataset(args.dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[config] {config.describe_dataset()}")

    pairs = [p for p in pairs_from_index() if p.both_converged]
    if args.min_side is not None:
        pairs = [p for p in pairs if p.grid_nx >= args.min_side]
    if args.max_side is not None:
        pairs = [p for p in pairs if p.grid_nx <= args.max_side]
    print(
        f"[data] {len(pairs)} runs "
        f"(min_side={args.min_side} max_side={args.max_side}) "
        f"grids={sorted({p.grid_nx for p in pairs})}"
    )
    if not pairs:
        raise SystemExit("[data] no runs left after filtering")

    if args.held_out_re_values:
        # Named Re, checked against what is present. pick_held_out_re and cv_folds_re
        # both DROP the endpoints on purpose -- Re = -1 is the irrotational sentinel and
        # the largest Re sits at the Jacobi stability limit -- so neither can ever put
        # them in validation. That is right for measuring interpolation and wrong for
        # measuring extrapolation, which is what this flag is for.
        available = sorted({float(p.re) for p in pairs})
        held = [float(r) for r in args.held_out_re_values]
        missing = [r for r in held if not any(abs(r - a) < 1e-9 for a in available)]
        if missing:
            raise SystemExit(
                f"[data] --held-out-re-values {missing} not present. "
                f"Available: {available}"
            )
        train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
        edges = [r for r in held if r in (available[0], available[-1])]
        print(f"[data] holding out NAMED Re={held} for validation"
              + (f" (EXTRAPOLATION: {edges} is at the edge of the sampled range)"
                 if edges else ""))
        if not train_pairs:
            raise SystemExit("[data] holding those out leaves no training pairs")
    elif args.cv_folds > 1:
        folds = cv_folds_re(pairs, args.cv_folds, seed=args.seed)
        held = folds[args.fold % args.cv_folds]
        train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
        print(
            f"[data] CV fold {args.fold % args.cv_folds} of {args.cv_folds}: "
            f"holding out Re={held}"
        )
        # Logged because the partition is easy to reproduce WRONG. cv_folds_re's `seed`
        # parameter defaults to config.SEED = 0, but it is called here with args.seed,
        # and --seed defaults to 42 -- so the trainer has never used config.SEED. Calling
        # cv_folds_re(pairs, k) bare gives a different partition, which is exactly how a
        # local check once disagreed with an ARCHER2 run and got blamed on numpy
        # versions. (Ruled out: RandomState(42) reproduces the cluster partition exactly,
        # a brute force over 200k seeds returns 42 and nothing else, and RandomState
        # streams are frozen by numpy's compatibility policy anyway.)
        #
        # So: this line is the record of what a run actually used. It IS recomputable,
        # but only with --seed's value rather than config.SEED.
        print(f"[data] all folds: {folds}")
    elif args.held_out_re > 0:
        held = pick_held_out_re(pairs, args.held_out_re, seed=args.seed)
        train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
        print(f"[data] holding out Re={held} for validation")
    else:
        train_pairs, val_pairs = split_pairs(
            pairs, val_frac=args.val_frac, seed=args.seed
        )
    print(f"[data] split -> {len(train_pairs)} train / {len(val_pairs)} val")

    train_loader = build_loader(train_pairs, args, shuffle=True)
    val_loader = build_loader(val_pairs, args, shuffle=False)

    dtype = torch.float64 if args.precision == "f64" else torch.float32

    # Conditioning and amplitude statistics come from TRAIN pairs only.
    re = np.array([p.re for p in train_pairs], dtype=np.float64)
    scale = np.array([p.scale for p in train_pairs], dtype=np.float64)
    rp_train = derive_params(re, scale)
    rp_stats = (
        torch.tensor(rp_train.mean(0), device=device, dtype=dtype),
        torch.tensor(rp_train.std(0) + 1e-8, device=device, dtype=dtype),
    )

    # log10(rms(res)/rms(sp)) still spans orders of magnitude across grid sizes;
    # standardising puts the amplitude loss on the same footing as the field loss.
    amps = []
    for p in train_pairs:
        sp, _dp, res = p.load()
        amps.append(np.log10(np.sqrt((res**2).mean()) / np.sqrt((sp**2).mean())))
    amp_stats = (
        torch.tensor(float(np.mean(amps)), device=device, dtype=torch.float64),
        torch.tensor(float(np.std(amps) + 1e-8), device=device, dtype=torch.float64),
    )
    print(f"[data] log10(rms_res/rms_sp): mean={np.mean(amps):.3f} std={np.std(amps):.3f}")

    in_channels = 1 + (2 if args.use_velocity else 0) + (2 if args.use_coords else 0)
    in_channels += 3 if args.use_params else 0
    in_channels += 1 if args.use_laplacian else 0
    dilations = tuple(DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(args.depth))
    model = (
        CorrectionResNet(in_channels, args.width, dilations, args.padding_mode)
        .to(device)
        .to(dtype)
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[config] precision={args.precision} width={args.width} depth={args.depth} "
        f"in_ch={in_channels} params={n_params / 1e3:.0f}k "
        f"receptive_field={model.receptive_field} loss={args.loss} "
        f"padding={args.padding_mode} laplacian={args.use_laplacian}"
    )

    optimiser = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    # Legend, so a log file is readable without also having the source to hand.
    print(
        "[metrics] val_improvement = mean over samples of "
        "||(psi_sp+correction)-psi_dp|| / ||psi_sp-psi_dp||; <1 helps, >=1 hurts.\n"
        "[metrics] robust          = per-grid median, then equal weight per grid. "
        "This is what best.pt is selected on.\n"
        "[metrics] dAmp            = |predicted - true| log10 amplitude error. "
        "A perfect SHAPE still scores >=1 unless dAmp < log10(2) = 0.30, so read this "
        "first when improvement will not fall.\n"
        "[metrics] per-grid imp shown as mean/median."
    )

    train_hist, val_hist = [], []
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for batch in train_loader:
            x = make_input(batch, device, dtype, args, rp_stats)
            shape_t, amp_t, _ = make_target(batch, device, dtype, amp_stats)

            optimiser.zero_grad()
            shape_p, amp_p = model(x)

            loss = torch.zeros((), device=device, dtype=shape_p.dtype)
            if args.loss in ("mse", "both"):
                loss = loss + F.mse_loss(shape_p, shape_t)
                loss = loss + args.amp_weight * F.mse_loss(amp_p, amp_t)
            if args.loss in ("physics", "both"):
                phys = physics_residual(shape_p, amp_p, batch, device, amp_stats)
                loss = loss + args.physics_weight * phys.to(loss.dtype)

            loss.backward()
            if args.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimiser.step()

            running += loss.item() * x.size(0)
            seen += x.size(0)

        scheduler.step()
        train_loss = running / max(seen, 1)
        val = evaluate(model, val_loader, device, dtype, args, rp_stats, amp_stats)

        print(
            f"[epoch {epoch + 1:3d}/{args.epochs}] "
            f"train_loss={train_loss:.6e} val_loss={val['loss']:.6e} "
            f"val_relL2={val['relL2']:.4f} val_improvement={val['improvement']:.4f} "
            f"robust={val['improvement_robust']:.4f} dAmp={val['amp_log10']:.3f} "
            f"lr={scheduler.get_last_lr()[0]:.2e} {time.time() - t0:.1f}s",
            flush=True,
        )
        print(
            "            per-grid "
            + "  ".join(
                f"{g}:rel={m['rel']:.3f} imp={m['imp']:.2f}/{m['imp_med']:.2f} "
                f"dAmp={m['amp']:.2f}"
                for g, m in val["per_grid"].items()
            ),
            flush=True,
        )

        # Checkpoint on the metric that matters -- whether the correction helps --
        # not on the loss. Nothing was saved at all before, so a 60-epoch run
        # produced no weights and could not be built on.
        #
        # Selection uses the ROBUST aggregate (per-grid median, equal weight per grid).
        # The plain mean is a mean of ratios across strata that differ by orders of
        # magnitude, so one pathological sample decides which epoch gets saved. See
        # evaluate().
        if val["improvement_robust"] < best:
            best = val["improvement_robust"]
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "args": vars(args),
                    "amp_stats": [a.item() for a in amp_stats],
                    "val": val,
                },
                os.path.join(args.out_dir, "best.pt"),
            )
            with open(os.path.join(args.out_dir, "best.json"), "w") as f:
                json.dump({"epoch": epoch + 1, **val}, f, indent=2)

        train_hist.append(train_loss)
        val_hist.append(val["loss"])
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            plot_loss_curves(
                train_hist, val_hist, save_path=os.path.join(args.out_dir, "loss_curve.png")
            )

    print(
        f"\n[done] best robust val improvement ratio = {best:.4f} "
        "(<1.0 means the correction helps; see best.json for the plain mean and the "
        "per-grid breakdown)"
    )

    # --- amplitude damping ------------------------------------------------------
    # Fitted on TRAIN, then applied to VAL, using the best checkpoint rather than the
    # final weights (the two differ -- best.pt is selected on the robust metric).
    ckpt_path = os.path.join(args.out_dir, "best.pt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    if args.amp_shrink is None:
        gamma, curve = calibrate_shrink(
            model, train_loader, device, dtype, args, rp_stats, amp_stats
        )
        print(f"\n[shrink] fitted on train: gamma={gamma:.2f} (train robust {curve[gamma]:.4f})")
        print(
            "[shrink] train curve "
            + "  ".join(
                f"{g:.2f}:{curve[g]:.3f}"
                for g in sorted(curve)
                if abs(g * 4 - round(g * 4)) < 1e-9  # every 0.25, to keep the line short
            )
        )
    else:
        gamma = args.amp_shrink
        print(f"\n[shrink] gamma={gamma:.2f} (forced by --amp-shrink, not fitted)")

    args.amp_shrink = 1.0
    undamped = evaluate(model, val_loader, device, dtype, args, rp_stats, amp_stats)
    args.amp_shrink = gamma
    damped = evaluate(model, val_loader, device, dtype, args, rp_stats, amp_stats)
    print(
        f"[shrink] val robust  {undamped['improvement_robust']:.4f} (gamma=1) "
        f"-> {damped['improvement_robust']:.4f} (gamma={gamma:.2f})"
    )
    print(
        f"[shrink] val mean    {undamped['improvement']:.4f} (gamma=1) "
        f"-> {damped['improvement']:.4f} (gamma={gamma:.2f})"
    )
    print(
        "[shrink] per-grid "
        + "  ".join(
            f"{g}:{undamped['per_grid'][g]['imp_med']:.2f}->{m['imp_med']:.2f}"
            for g, m in damped["per_grid"].items()
        )
    )
    with open(os.path.join(args.out_dir, "shrink.json"), "w") as f:
        json.dump(
            {"gamma": gamma, "val_gamma1": undamped, "val_damped": damped}, f, indent=2
        )


if __name__ == "__main__":
    main()
