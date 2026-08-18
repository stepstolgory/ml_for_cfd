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
import math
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
    apply_snapshot_policy,
    check_split_grouping,
    create_dataset,
    cv_folds_re,
    expand_transform,
    identity,
    pick_held_out_re,
    split_pairs,
)
from data import (
    geometry_features,
    geometry_key,
    load_test_pairs,
    pairs_from_datasets,
    pairs_from_index,
    select_pairs,
)
from ml_plotter import plot_loss_curves
from poisson import poisson_dirichlet

# Per-block dilation. Receptive field = 1 + 2 (stem) + 4*sum(dilations) + 2 (head),
# so [1,2,4,8,16,32] gives 257 -- a quarter of a 1024 domain, versus 29 undilated.
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32)


def dilations_for(depth: int, spec: str | None = None) -> tuple[int, ...]:
    """The per-block dilations. WRAPS by default; `spec` overrides explicitly.

    The wrap is why depth 8 was a CAPACITY test and not a REACH test: blocks 7 and 8
    take dilations 1 and 2 again, so the receptive field moved 257 -> 269 px and the
    measured null (+0.0073) says nothing about reach. `--dilations 1:2:4:8:16:32:64:128`
    at depth 8 gives RF = 1 + 2 + 4*255 + 2 = 1025, i.e. full coverage at 1024^2.

    Kept as an override rather than a wider DEFAULT_DILATIONS on purpose. Dilation does
    not change any parameter SHAPE, so a checkpoint trained under one schedule loads
    silently under another and scores as though nothing happened -- widening the default
    would retroactively re-interpret the existing depth-8 runs with no error anywhere.
    """
    if not spec:
        return tuple(DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(depth))
    vals = tuple(int(v) for v in str(spec).replace(":", ",").split(",") if v != "")
    if len(vals) != depth:
        raise SystemExit(
            f"[config] --dilations lists {len(vals)} value(s) but --depth is {depth}. "
            f"One dilation per block, in order."
        )
    if any(v < 1 for v in vals):
        raise SystemExit(f"[config] --dilations must all be >= 1, got {vals}")
    return vals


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
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            padding_mode=padding_mode,
        )
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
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
        self.field_head = nn.Conv2d(width, 1, 3, padding=1, padding_mode=padding_mode)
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


# Error a fully converged SP field is treated as sitting at, for the convergence
# feature. The SP tolerance in scripts/submit_archer2.slurm; used for rows whose
# error was not recorded (every sweep before 2026-07-30) so the feature is defined
# there rather than NaN. The is_converged flag, not this value, is what separates
# the regimes -- this only has to be small and constant.
CONVERGED_ERROR_FLOOR = 1e-8

# Solver box base (`-mbase/-nbase`, F-MPI/cfd_mpi.f90:119-120). Every sweep to date
# uses it, so grid = LEGACY_MBASE * scale and derive_params' grid_nx fallback is exact.
# A transfer sweep that moves it must pass grid_nx explicitly -- which the training and
# evaluation paths always do; this constant exists only for the back-compat fallback.
LEGACY_MBASE = 32


def derive_params(re, scale, snap_error=None, snapshot=None, grid_nx=None, geom=None):
    """Physical conditioning features from the raw (re, scale) columns.

    Three fixes over feeding (re, scale) directly:
      * effective Re. The solver rescales it -- `re = re_in / scalefactor`
        (cfd_ser.f90:264) -- so (re=2, scale=1) and (re=2, scale=32) are 32x apart
        physically but were handed the model as the same number.
      * log2 of the GRID SIDE. Values {1..32} standardised linearly are badly
        skewed, hence the log; the grid rather than the scale because the amplitude
        follows N, not the scale factor that produced it. On every sweep to date
        grid = 32*scale exactly, so log2(grid) = log2(scale) + 5 -- an affine shift,
        which standardisation removes. The two are therefore NUMERICALLY IDENTICAL
        on all existing data and every past result reproduces unchanged.

        They decouple the moment the box size moves. On an MBASE=24 sweep, scale 16
        means N = 384, while a model conditioned on log2(scale) learned "scale 16 =>
        N = 512". Without this, a failure on a box-size transfer test cannot be told
        apart from poor generalisation. `grid_nx` is therefore REQUIRED for any sweep
        whose base is not 32; omitting it falls back to the legacy formula and is
        correct only at LEGACY_MBASE.
      * irrotational flag. re = -1 is a *sentinel* selecting Laplace flow, not a
        Reynolds number, and standardising it as one is meaningless.

    Pass `snap_error` (and `snapshot`) to append two more, for convergence-snapshot
    training:
      * log10 of the convergence error the SP field was written at. This spans six
        orders of magnitude across a snapshot ladder (3.3e-01 down to 4.8e-07,
        diagnostics/zet_dump_check.py) and the model cannot recover it from the
        field, so without it a snapshot and a converged field are indistinguishable
        inputs with wildly different targets.
      * converged flag, on the same reasoning as is_irrot: snapshot 0 is not "the
        smallest error on a continuum", it is the deployment case, and the term
        balance changes qualitatively there (||dzet||/||r_sp|| = 0.15 against
        0.8-2.4 for the early snapshots -- diagnostics/snap_target_check.py). A
        categorical flag says that; a value near the floor does not.

    Returns 3 features, or 5 with the convergence pair. Callers must keep
    `in_channels` in step -- see main() and analyse_checkpoint.py.

    Works on numpy arrays or torch tensors.
    """
    is_irrot = (
        (re < 0).to(re.dtype) if torch.is_tensor(re) else (re < 0).astype(re.dtype)
    )
    lib = torch if torch.is_tensor(re) else np
    eff_re = lib.where(re < 0, lib.zeros_like(re), re / scale)
    # The fallback reproduces the pre-2026-08-04 feature exactly, for checkpoints
    # trained before grid_nx was threaded through and for the two diagnostics that
    # still call this with (re, scale) alone. It is only correct at LEGACY_MBASE --
    # see the docstring. Every training/eval path passes grid_nx.
    log2_grid = (
        lib.log2(grid_nx)
        if grid_nx is not None
        else lib.log2(scale) + math.log2(LEGACY_MBASE)
    )
    feats = [eff_re, log2_grid, is_irrot]

    if snap_error is not None:
        if snapshot is None:
            raise ValueError(
                "derive_params: snap_error needs snapshot alongside it "
                "-- the converged flag comes from the index, not from "
                "thresholding the error"
            )
        is_conv = snapshot == 0
        is_conv = (
            is_conv.to(re.dtype) if torch.is_tensor(re) else is_conv.astype(re.dtype)
        )
        # Unrecorded errors (pre-2026-07-30 sweeps) land on the floor rather than
        # NaN, which would propagate through standardisation into every channel.
        finite = lib.isfinite(snap_error)
        err = lib.where(
            finite, snap_error, lib.full_like(snap_error, CONVERGED_ERROR_FLOOR)
        )
        err = lib.clip(err, CONVERGED_ERROR_FLOOR, 1.0)
        feats += [lib.log10(err), is_conv]

    # Hole geometry, APPENDED LAST and only when asked for. Last because rp_stats and
    # every checkpoint written so far index this vector positionally: inserting
    # anywhere else would silently re-map an existing model's conditioning.
    #
    # Already normalised by the box in the dataset (fractions of the wall, not cells),
    # so these are directly comparable across sweeps with different MBASE.
    #
    # THIS IS ONLY USEFUL ON A MULTI-GEOMETRY TRAINING SET. On a single geometry every
    # column is constant, rp_stats standardises it to 0 everywhere, and no gradient
    # ever flows through it -- main() refuses that combination rather than training a
    # model whose geometry channels are provably dead.
    if geom is not None:
        feats += [geom[..., i] for i in range(geom.shape[-1])]

    stack = lib.stack if torch.is_tensor(re) else np.stack
    return stack(feats, -1)


# Feature counts, so callers stop hardcoding 3 and 5 in two files. in_channels is
# derived from these in main() and mirrored in analyse_checkpoint.py.
N_PARAMS_BASE = 3          # eff_re, log2(grid), is_irrot
N_PARAMS_CONVERGENCE = 2   # log10(snap_error), is_converged
N_PARAMS_GEOM = 5          # rw, rl, bw, bl (as wall fractions), v_infill


def batch_params(
    batch, device, dtype, use_convergence: bool = False, use_geom: bool = False
):
    rp = batch["run_params"].to(device=device, dtype=torch.float64)
    # grid_nx goes to BOTH branches. Passing it only on the convergence path would
    # give --no-convergence-feature a different conditioning feature from the default
    # on any sweep whose base is not 32 -- and that flag exists to be compared against
    # the default, so the two arms must condition identically.
    grid = batch["grid_nx"].to(device=device, dtype=torch.float64)
    geom = (
        batch["geom"].to(device=device, dtype=torch.float64) if use_geom else None
    )
    if not use_convergence:
        return derive_params(rp[:, 0], rp[:, 1], grid_nx=grid, geom=geom).to(dtype)
    err = batch["snap_error"].to(device=device, dtype=torch.float64)
    snap = batch["snapshot"].to(device=device, dtype=torch.float64)
    return derive_params(rp[:, 0], rp[:, 1], err, snap, grid, geom=geom).to(dtype)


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
      laplacian -- lap(psi_sp). The physics channel that does NOT need a zet dump, and
                   is only r_sp on the irrotational runs. Measured at no effect.
      r_sp      -- lap(psi_sp) - zet_sp, the true PDE residual at every Re. Built in
                   data.py at native resolution, because the exact Dirichlet halo needs
                   per-pair hole geometry that never reaches this function.
      geom_plane -- the hole geometry as a picture: the Dirichlet psi ring folded onto
                   the border cells (data.boundary_plane). For multi-geometry training.
    """
    x = batch["psi_sp"].to(device=device)  # float64
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True) + 1e-30
    chans = [((x - mean) / std).to(dtype)]

    if cfg.use_velocity:
        dy, dx = _grad(x)
        chans += [
            (dy / (_rms(dy) + 1e-30)).to(dtype),
            (dx / (_rms(dx) + 1e-30)).to(dtype),
        ]

    # getattr, not cfg.use_laplacian: make_input is deliberately called with ad-hoc
    # config objects that carry only the flags they care about -- smoke_test.py's
    # SimpleNamespace, analyse_checkpoint's rebuilt args, tests/test_final.py's.
    # A bare attribute access raises on all of them, which is how 58a8463 left both
    # smoke_test.py and diagnostics/tests/test_final.py broken. Any NEW input flag
    # goes through getattr here for the same reason.
    if getattr(cfg, "use_laplacian", False):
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

    if getattr(cfg, "use_r_sp", False):
        # The real version of the plane above: r_sp = lap(psi_sp) - zet_sp, the SP
        # field's actual PDE residual at EVERY Re rather than only the irrotational 6.
        #
        # Three differences from --laplacian, all of which matter:
        #   * the vorticity is subtracted, so this is the source term of
        #     lap(c) = (zet_dp - zet_sp) - r_sp and not a vorticity-dominated proxy;
        #   * the Laplacian is taken against the EXACT Dirichlet boundary ring rather
        #     than replicate padding, so the first ring -- where the inlet/outlet flux
        #     enters -- is right rather than approximated;
        #   * it comes from the batch, computed in data.Pair.load_r_sp at native
        #     resolution, because the halo needs the per-pair hole geometry from the
        #     key and that never reaches make_input.
        #
        # Calibrate the expectation DOWN. Inverting r_sp alone scores 0.27-7.98 at
        # Re >= 0 -- worse than predicting nothing -- because grad^-2 amplifies the
        # neglected (zet_dp - zet_sp) by up to (N/pi)^2 (diagnostics/poisson_check.py).
        # That does not condemn it as an INPUT, since a network is not obliged to
        # invert it, but a large gain is not the prediction.
        #
        # RMS-normalised per sample, exactly as the laplacian plane is, and for the
        # same reason: the raw magnitude carries the residual's own N^2 growth.
        r_sp = batch["r_sp"].to(device=device)
        chans.append((r_sp / (_rms(r_sp) + 1e-30)).to(dtype))

    # getattr for the reason given above -- ad-hoc config objects that predate the flag.
    if getattr(cfg, "target", "c") == "dzeta":
        # zet_sp is an INPUT under the dzeta target, not an optional physics plane: the
        # network is asked for zet_dp - zet_sp, and it cannot form that difference
        # without seeing one side of it. Available at inference from the SP run alone,
        # which is the whole reason the target is a difference of vorticities rather
        # than of streamfunctions.
        #
        # RMS-normalised per sample, exactly as the laplacian and r_sp planes are, and
        # for the same reason: the raw magnitude carries grid-size growth that the
        # conditioning planes already supply.
        zeta_sp = batch["zeta_sp"].to(device=device)
        chans.append((zeta_sp / (_rms(zeta_sp) + 1e-30)).to(dtype))

    if getattr(cfg, "use_geom_plane", False):
        # The hole geometry, spatially: the Dirichlet psi ring folded onto the border
        # cells (data.boundary_plane). Already in [0, 1] by construction -- it is
        # normalised by the flux at build time -- so unlike the physics planes above
        # it is NOT re-normalised here; doing so would rescale each sample by its own
        # geometry and destroy the only thing this channel carries.
        #
        # This is the channel aimed at the SHAPE head, which is the one the oracle
        # blames for the geometry failure (geomfar 1.0114 -> 0.5718 with a perfect
        # shape, against -> 1.0152 with a perfect amplitude).
        chans.append(batch["geom_plane"].to(device=device).to(dtype))

    n, _, h, w = x.shape
    if cfg.use_coords:
        ys = torch.linspace(0, 1, h, device=device, dtype=dtype)
        xs = torch.linspace(0, 1, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        chans += [gy.expand(n, 1, h, w), gx.expand(n, 1, h, w)]

    if cfg.use_params:
        rp = batch_params(
            batch,
            device,
            dtype,
            getattr(cfg, "use_convergence", False),
            getattr(cfg, "use_geom_params", False),
        )
        mean_p, std_p = rp_stats
        rp = (rp - mean_p) / std_p
        chans.append(rp.view(n, rp.shape[1], 1, 1).expand(n, rp.shape[1], h, w))

    return torch.cat(chans, dim=1)


def make_target(batch, device, dtype, amp_stats, use_dzeta=False):
    """Split the correction into a unit-RMS shape and a standardised log-amplitude.

    Returns (shape, amp, rms_sp), where the reconstruction at inference is

        res_hat = rms_sp * 10**(amp_hat * amp_std + amp_mean) * shape_hat

    Every factor on the right is available from psi_sp alone -- which is the point.
    """
    if use_dzeta:
        # The section 2b target. The network predicts dzet = zet_dp - zet_sp; the
        # correction is recovered from an exact solve of lap(c) = dzet - r_sp, which
        # happens in improvement_ratio, not here. Nothing in this branch touches psi.
        #
        # The amplitude is re-based on rms(r_sp) instead of rms(psi_sp). r_sp is the
        # other half of the same source term, so the ratio is the physically meaningful
        # one and is computable at inference from the SP run alone. reconstruct() is
        # agnostic about what its scale argument means, so returning `denom` as the
        # third value IS the whole implementation of the re-basing -- reconstruct()
        # itself needs no change.
        zs = batch["zeta_sp"].to(device=device)  # float64
        zd = batch["zeta_dp"].to(device=device)
        r_sp = batch["r_sp"].to(device=device)
        dzet = zd - zs
        rms_d, denom = _rms(dzet), _rms(r_sp)
        shape = (dzet / (rms_d + 1e-300)).to(dtype)
        # .flatten() to [N], matching what the amplitude head emits. Without it the
        # [N,1,1,1] shape BROADCASTS against the head's [N] inside mse_loss and scores
        # an N x N cross-product of amplitude errors instead of N per-sample ones --
        # silently, with no exception and no warning.
        amp = torch.log10(rms_d.flatten() / (denom.flatten() + 1e-300) + 1e-300)
        amp_mean, amp_std = amp_stats
        return shape, ((amp - amp_mean) / amp_std).to(dtype), denom

    res = batch["residual"].to(device=device)  # float64
    sp = batch["psi_sp"].to(device=device)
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


def improvement_ratio(
    shape_pred, amp_pred, batch, device, amp_stats, shrink=1.0, use_dzeta=False
):
    """||(psi_sp + res_hat) - psi_dp|| / ||psi_sp - psi_dp||, per sample, in float64.

    The headline metric: below 1.0 the correction genuinely moves the SP field toward
    DP; at or above 1.0 it is making things worse. relative-L2 on the normalised shape
    cannot express this, because it never reconstitutes a field.

    THE NUMERATOR AND DENOMINATOR ARE THE SAME UNDER BOTH TARGETS. Only how res_hat is
    obtained changes: under `c` the heads give the correction directly; under `dzeta`
    they give dzet, and the correction comes from an exact Poisson solve. Everything
    downstream -- cv_readout.py, paired_cv.py, collect_runs.py, summarise_cv.py,
    ml_run_log.xlsx -- reads this ratio, and every one of them stays comparable to the
    0.6240 plateau only because this definition does not move. If a change here starts
    to alter what the ratio MEASURES rather than how the correction is built, stop.
    """
    sp = batch["psi_sp"].to(device=device)
    res_true = batch["residual"].to(device=device)
    if use_dzeta:
        r_sp = batch["r_sp"].to(device=device)
        # Undamped dzet, then the solve, then gamma. Applying gamma to dzet BEFORE the
        # solve would destroy the gamma = 0 safety guarantee -- see calibrate_shrink.
        dzet_hat = reconstruct(shape_pred, amp_pred, _rms(r_sp), amp_stats, 1.0)
        res_hat = shrink * poisson_dirichlet(dzet_hat - r_sp)
    else:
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
    sp = batch["psi_sp"].to(device=device)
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


def build_loader(pairs, args, shuffle, batch_floor=2):
    """The DataLoader for a set of pairs, in whichever size mode `args` asks for.

    `--size-mode fcn` (the one used) keeps every field at its native resolution, so
    batches are grouped by grid size -- fields of different sizes cannot be stacked.
    `expand` pads everything to config.MAX_SIDE_LENGTH and is kept for comparison.

    `batch_floor` is the smallest batch the size-grouped sampler may emit; see the
    comment on `caps` below for why gradient-free callers pass 1.

    Which optional input planes the dataset builds is derived HERE rather than passed
    in, so the trainer, analyse_checkpoint.py and the tests cannot disagree about it.
    `plot_sample` in analyse_checkpoint.py mirrors this derivation deliberately and
    must be kept in step -- it builds a one-pair dataset directly.

    Every `args` lookup that can be absent goes through `getattr`. This function is
    handed ad-hoc namespaces from three places, including ones rebuilt from checkpoints
    that predate a flag, so a bare attribute access is a live breakage risk rather than
    a style question -- see the comment below.
    """
    transform = expand_transform if args.size_mode == "expand" else identity
    # getattr for the same reason make_input uses it: build_loader is handed ad-hoc
    # namespaces by analyse_checkpoint.py (rebuilt from a
    # checkpoint that predates the flag) and diagnostics/tests/test_final.py. A bare
    # args.use_r_sp raises on all three -- which is exactly how 58a8463 broke two of
    # them. Any NEW loader-affecting flag goes through getattr here.
    target = getattr(args, "target", "c")
    if target not in ("c", "dzeta"):
        raise ValueError(f"build_loader: unknown --target {target!r}")

    want_r_sp = getattr(args, "use_r_sp", False) or target == "dzeta"
    want_zeta = target == "dzeta"

    dataset = create_dataset(
        transform,
        dim=config.MAX_SIDE_LENGTH,
        pairs=pairs,
        want_r_sp=want_r_sp,
        want_zeta=want_zeta,
        want_geom_plane=getattr(args, "use_geom_plane", False),
    )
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
        # Keyed on the grid sizes ACTUALLY PRESENT, not a hardcoded 32..1024. The
        # tuple was the six trained grids, so any other size missed the dict and
        # SizeGroupedBatchSampler fell back to its minimum of 2 -- silently, and
        # increasingly wrongly as the transfer sweeps arrived: dataset_midscale is
        # 96/192/384/768 and got batch 2 at every one of them, and a 2048^2 Level 2
        # sweep would too. Identical on 32..1024, so no trained result moves.
        #
        # The floor of 2 is a TRAINING constraint -- it is there to stop one-sample
        # gradient steps -- so `batch_floor` exists to relax it for callers that take
        # no gradients. Peak activation memory is the binding constraint there: at
        # 2048^2 one width-128 activation is 128 x 2048^2 x 4 B = 2.1 GB per sample,
        # and batch 2 doubles that for no benefit. analyse_checkpoint.py passes 1;
        # every training and in-training-eval caller keeps the default 2, so no
        # recorded result moves.
        caps = {
            int(s): max(batch_floor, args.batch_size // max(1, (int(s) // 256) ** 2))
            for s in set(dataset.grid_sizes)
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
    use_dzeta = getattr(args, "target", "c") == "dzeta"
    tot = {"loss": 0.0, "n": 0}
    per_grid = {}
    for batch in loader:
        x = make_input(batch, device, dtype, args, rp_stats)
        shape_t, amp_t, _ = make_target(batch, device, dtype, amp_stats, use_dzeta)
        shape_p, amp_p = model(x)

        loss = F.mse_loss(shape_p, shape_t) + args.amp_weight * F.mse_loss(amp_p, amp_t)
        rel = relative_L2(shape_p, shape_t)
        imp = improvement_ratio(
            shape_p, amp_p, batch, device, amp_stats, shrink, use_dzeta
        )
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
        "improvement_robust": robust_aggregate(
            {g: d["imp"] for g, d in per_grid.items()}
        ),
        "amp_log10": float(np.mean([v for d in per_grid.values() for v in d["amp"]])),
        "per_grid": stats,
    }
    return summary


@torch.no_grad()
def calibrate_shrink(
    model, loader, device, dtype, args, rp_stats, amp_stats, gammas=None
):
    """Fit the damping factor gamma on whichever split `loader` holds.

    Call it on TRAIN. Sweeping gamma on validation and then quoting the validation
    score would be selecting on the test set; gamma is a model parameter like any
    other and belongs to the fit.

    The correction is linear in gamma, so every gamma is scored from ONE forward pass
    per batch -- the sweep is essentially free. gamma = 0 scores exactly 1.0 on every
    sample (predict nothing), which is the guarantee that makes this safe: the fitted
    gamma can never be worse than not correcting, on the data it was fitted to.

    UNDER --target dzeta, GAMMA MUST BE APPLIED AFTER THE SOLVE. This is the trap in
    the retarget and it will be re-derived wrongly otherwise. Damping dzet instead --
    the apparently natural choice, since dzet is what the heads predict -- gives

        c_hat(gamma) = solve(gamma*dzet_hat - r_sp)
                     = gamma*solve(dzet_hat) - solve(r_sp)

    so gamma = 0 leaves solve(-r_sp), the r_sp-ONLY inversion, measured at 0.27 to 7.98
    and mostly worse than doing nothing (diagnostics/poisson_check.py). The guarantee
    is gone: a fitted gamma could then be worse than not correcting. Damping the
    reconstructed correction instead,

        c_hat(gamma) = gamma * solve(dzet_hat - r_sp)

    restores gamma = 0 to "do nothing", and is still linear in gamma -- so the
    one-forward-pass property survives. The only cost is that the solve moves inside
    the per-batch loop, before the gamma sweep, rather than reconstruct() alone.
    """
    if gammas is None:
        gammas = np.round(np.arange(0.0, 1.51, 0.05), 3)
    use_dzeta = getattr(args, "target", "c") == "dzeta"
    model.eval()
    per_gamma = {float(g): {} for g in gammas}
    for batch in loader:
        x = make_input(batch, device, dtype, args, rp_stats)
        shape_p, amp_p = model(x)
        sp = batch["psi_sp"].to(device=device)
        res_true = batch["residual"].to(device=device)
        # Unit-gamma correction; scaling it is exact, so no re-forward is needed.
        if use_dzeta:
            r_sp = batch["r_sp"].to(device=device)
            dzet_hat = reconstruct(shape_p, amp_p, _rms(r_sp), amp_stats, 1.0)
            res_hat = poisson_dirichlet(dzet_hat - r_sp)
        else:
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
    p.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated sweeps to POOL into one training set, e.g. "
        "dataset_snap3,dataset_geomfar,dataset_geomwide. This is how a training set "
        "gets more than one hole geometry in it -- there is no multi-geometry sweep, "
        "and the geometry lives in each pair's key. Overrides --dataset for the data; "
        "--dataset still names the sweep whose config is used for paths.",
    )
    p.add_argument(
        "--geom-plane",
        action="store_true",
        dest="use_geom_plane",
        help="Add the hole geometry as an INPUT PLANE (data.boundary_plane): the "
        "Dirichlet psi ring folded onto the border cells. Aimed at the shape head, "
        "which is the half the oracle blames for the geometry failure. Only useful "
        "with a multi-geometry training set.",
    )
    p.add_argument(
        "--geom-params",
        action="store_true",
        dest="use_geom_params",
        help="Add the hole geometry as five CONDITIONING features (rw, rl, bw, bl as "
        "fractions of the box, plus v_infill), tiled as constant planes alongside Re "
        "and log2(grid). Aimed at the amplitude head. Refused on a single-geometry "
        "training set, where every column would be constant and provably dead.",
    )
    p.add_argument(
        "--test-dataset",
        default=None,
        help="Sweep under data/datasets/ on which the model hasn't trained. Used purely for testing.",
    )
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
        "--dilations",
        default=None,
        help="Per-block dilations, one per --depth, colon- or comma-separated. The "
        "default WRAPS (1,2,4,8,16,32), which is why depth 8 moved the receptive field "
        "only 257 -> 269 px and measured as a capacity test rather than a reach test. "
        "'1:2:4:8:16:32:64:128' at depth 8 gives RF 1025 -- full coverage at 1024^2. "
        "Recorded in the checkpoint, because dilation changes no parameter shape and a "
        "mis-rebuilt model would load and score with no error anywhere.",
    )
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
        "--no-val",
        action="store_true",
        help="Train on EVERY pair, with no validation split -- the deployment model, "
        "the 'combination of all folds'. There is then no metric to select an epoch "
        "on, so --epochs is fixed in advance and the LAST epoch is what you get. Such "
        "a run has no score of its own and cannot be given one: quote the "
        "cross-validation plateau for it. Incompatible with --cv-folds and "
        "--held-out-re-values, which exist to create a validation set.",
    )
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
        "--test-re-values",
        type=float,
        nargs="+",
        default=None,
        help="Restrict the test set to these Re.",
    )
    p.add_argument(
        "--test-scales",
        type=int,
        nargs="+",
        default=None,
        help="Restict the test set to these scales.",
    )
    p.add_argument(
        "--test-grids",
        type=int,
        nargs="+",
        default=None,
        help="Restrict the test set to these grid sizes.",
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
    p.add_argument(
        "--no-velocity", dest="use_velocity", action="store_false", default=True
    )
    p.add_argument(
        "--target",
        choices=("c", "dzeta"),
        default="c",
        help="What the network predicts. 'c' is psi_dp - psi_sp, the historical "
        "behaviour and the default, so an existing command line is unchanged. 'dzeta' "
        "predicts zet_dp - zet_sp instead and recovers the correction by an EXACT DST "
        "solve of lap(c) = dzeta_hat - r_sp, so the global mode that forced a 257-px "
        "receptive field is computed rather than learned (HANDOFF section 2b). The "
        "REPORTED METRIC IS UNCHANGED: still the improvement ratio on psi, "
        "||(psi_sp+c_hat)-psi_dp|| / ||psi_sp-psi_dp||, so a dzeta run is directly "
        "comparable to the 0.6240 plateau and to ml_run_log.xlsx. Adds zet_sp as an "
        "input plane (+1 in_channel). REQUIRES a sweep with the 2026-07-30 vorticity "
        "dump, and drops the irrotational runs from TRAINING, where dzet == 0 leaves "
        "the target with no shape and no amplitude.",
    )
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
    p.add_argument(
        "--r-sp",
        dest="use_r_sp",
        action="store_true",
        default=False,
        help="Add r_sp = lap(psi_sp) - zet_sp as an input plane: the SP field's true "
        "PDE residual at EVERY Reynolds number, and the source term of the Poisson "
        "problem whose solution is the target. This is the real version of "
        "--laplacian, which is only r_sp on the 6 irrotational runs and measured at no "
        "effect (+0.0125, CI [-0.004, +0.030]) against a paired noise floor of 0.019. "
        "REQUIRES a sweep with the 2026-07-30 vorticity dump (dataset_snap8 or later); "
        "on an older sweep every rotational pair aborts rather than assuming zeros.",
    )
    p.add_argument(
        "--snapshots",
        choices=["none", "train", "both"],
        default="none",
        help="Where the solver's -nsnap convergence snapshots are allowed. 'train' "
        "augments the training set and validates on converged pairs only, which is "
        "the only setting whose score is comparable with ml_run_log.xlsx. 'both' "
        "also validates on snapshots, measuring an easier task. Defaults to 'none' "
        "so a sweep gaining snapshots does not silently move the baseline.",
    )
    p.add_argument(
        "--no-convergence-feature",
        dest="use_convergence",
        action="store_false",
        default=True,
        help="Do NOT feed the recorded convergence error as a conditioning input. "
        "Only meaningful with --snapshots; the feature is on by default there "
        "because a snapshot and a converged field are otherwise indistinguishable "
        "inputs with targets orders of magnitude apart. Pass this to measure how "
        "much of the augmentation's effect the conditioning is responsible for.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.datasets and not args.dataset:
        # Point config at the FIRST pooled sweep. Not cosmetic: config.DATASET_DIR is
        # what _reroot falls back to outside pairs_from_datasets' per-sweep scope, and
        # leaving it on DEFAULT_DATASET made the [config] banner report a sweep that
        # was not being trained on -- the exact class of silent drift docs/HISTORY.md
        # records six of. The pool itself is printed by the [data] line below.
        args.dataset = args.datasets.split(",")[0].strip()
    if args.dataset:
        config.set_dataset(args.dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[config] {config.describe_dataset()}")

    # include_snapshots is opt-in in data.py, deliberately: a snapshot row also
    # satisfies both_converged (its run did converge), so defaulting it on would
    # add samples to every diagnostic in the repo without an edit to any of them.
    want_snapshots = args.snapshots != "none"
    if args.use_convergence and not want_snapshots:
        # Not an error, but it is a no-op worth saying out loud: with no snapshots
        # every row sits on the error floor with the flag set, so the two extra
        # planes are constants. single_error as a feature was separately measured
        # at +0.001 R^2 (diagnostics/single_error_check.py).
        print(
            "[config] --snapshots none: convergence feature disabled (it would "
            "be two constant planes)"
        )
        args.use_convergence = False
    if args.datasets:
        # Pooled multi-sweep training. Each sweep is read under its own path scope
        # inside pairs_from_datasets -- see the warning on data._dataset_dir about
        # what happens when it is not.
        names = [n.strip() for n in args.datasets.split(",") if n.strip()]
        pairs = [
            p
            for p in pairs_from_datasets(names, include_snapshots=want_snapshots)
            if p.both_converged
        ]
        print(f"[data] pooled {len(names)} sweep(s): {', '.join(names)}")
    else:
        pairs = [
            p
            for p in pairs_from_index(include_snapshots=want_snapshots)
            if p.both_converged
        ]
    if args.min_side is not None:
        pairs = [p for p in pairs if p.grid_nx >= args.min_side]
    if args.max_side is not None:
        pairs = [p for p in pairs if p.grid_nx <= args.max_side]
    n_snap = sum(1 for p in pairs if p.is_snapshot)
    print(
        f"[data] {len(pairs) - n_snap} runs + {n_snap} snapshot(s) "
        f"(min_side={args.min_side} max_side={args.max_side}) "
        f"grids={sorted({p.grid_nx for p in pairs})}"
    )

    # Geometry inventory, printed whether or not the geometry channels are on: it is
    # the single number that says whether a multi-geometry experiment is actually
    # multi-geometry, and it costs nothing to look. All 408 rows of dataset_snap3 are
    # rw5_rl15_bw5_bl10, which is why Level 3 transfer failed and why this line exists.
    geoms = sorted({geometry_key(p.key) for p in pairs})
    print(f"[data] {len(geoms)} distinct geometry/geometries: {', '.join(geoms)}")
    if (args.use_geom_params or args.use_geom_plane) and len(geoms) < 2:
        raise SystemExit(
            f"[data] --geom-params/--geom-plane on a SINGLE geometry ({geoms[0]}). "
            f"Every geometry feature would be constant: rp_stats standardises a "
            f"constant column to 0 everywhere, so no gradient ever flows through it "
            f"and the plane is a fixed picture the network can absorb into its bias. "
            f"Pool several sweeps with --datasets first -- there is nothing to learn "
            f"to extrapolate FROM here."
        )
    if want_snapshots and not n_snap:
        raise SystemExit(
            f"[data] --snapshots {args.snapshots} but the index has no snapshot "
            f"rows. Re-run scripts/dataset.py index on a sweep built with -nsnap; "
            f"raising NSNAP in an OUTROOT that already has SP results does nothing."
        )
    if not pairs:
        raise SystemExit("[data] no runs left after filtering")

    # Resolved HERE, before the model is built or an epoch runs, so a typo'd sweep
    # name or an absent --test-re-value costs seconds rather than a whole training
    # job. Same reasoning as the missing-vorticity guard below. The evaluation itself
    # happens at the very end, on best.pt and the calibrated gamma.
    test_pairs = None
    if args.test_dataset:
        test_pairs = select_pairs(
            [p for p in load_test_pairs(args.test_dataset) if p.both_converged],
            min_side=args.min_side,
            max_side=args.max_side,
            re_values=args.test_re_values,
            scales=args.test_scales,
            grids=args.test_grids,
        )
        if not test_pairs:
            raise SystemExit(
                f"[test] no pairs left in {args.test_dataset} after filtering"
            )
        print(
            f"[test] {len(test_pairs)} pair(s) from {args.test_dataset} "
            f"held for testing: "
            f"Re={sorted({float(p.re) for p in test_pairs})} "
            f"grids={sorted({p.grid_nx for p in test_pairs})}"
        )

    if args.target == "dzeta" and args.loss in ("physics", "both"):
        # physics_residual() reconstructs the correction straight from the two heads,
        # which under this target predict dzet rather than c -- so it would measure the
        # Laplacian of psi_sp plus a vorticity difference and call it a PDE violation.
        # Refused rather than fixed: it would be silently wrong, it applies only to the
        # irrotational runs that --target dzeta drops from training anyway, and nothing
        # currently uses it.
        raise SystemExit(
            f"[config] --loss {args.loss} is not defined under --target dzeta: "
            f"physics_residual() rebuilds the correction from heads that now predict "
            f"dzet, not c, so the term would be silently wrong rather than merely "
            f"weak. Use --loss mse."
        )

    # Two routes need the vorticity dump and they are independent. --r-sp asks for
    # r_sp as an INPUT PLANE; --target dzeta asks for zeta_sp/zeta_dp as the target
    # AND for r_sp as half the source term of lap(c) = dzet - r_sp, without setting
    # use_r_sp (build_loader derives want_r_sp from either). Gating this guard on
    # use_r_sp alone would leave the dzeta path -- the one that cannot simply drop the
    # flag and carry on -- with no startup check at all.
    if args.use_r_sp or args.target == "dzeta":
        # r_sp = lap(psi_sp) - zet_sp needs the 2026-07-30 vorticity dump. Without it
        # Pair.load_r_sp raises -- correctly, since a zero zet on a rotational run is a
        # different equation, not an approximation -- but it raises from a DataLoader
        # worker partway into epoch 1, after [config] and [data] have printed a
        # healthy-looking startup. On a 12 h allocation that is minutes of GPU time and
        # a traceback that names data.py rather than the cause. Checked here, before
        # the split and the loaders, it is a named abort in the first seconds.
        # Pair.load_zet raises the same way, so one check covers both.
        #
        # Irrotational runs are exempt by construction: zet IS identically zero there
        # and the solver writes no file, which is the one case load_r_sp fills in.
        # (--target dzeta drops them from TRAIN, but not until after the split, so they
        # are still in `pairs` here and the p.re >= 0 filter still earns its keep.)
        #
        # Named, because the fix differs: --r-sp can be dropped and the run continues,
        # --target dzeta cannot.
        why = "--r-sp" if args.use_r_sp else "--target dzeta"
        no_zet = sorted(
            {
                float(p.re)
                for p in pairs
                if p.re >= 0 and not (p.single_zet and p.double_zet)
            }
        )
        if no_zet:
            raise SystemExit(
                f"[data] {why} needs a vorticity dump and {config.DATASET_NAME} has "
                f"none at Re = {no_zet}. Sweeps before 2026-07-30 carry no zet_<run>."
                f"dat; use dataset_snap8 or later, or re-run scripts/dataset.py index "
                f"if the files exist but the index predates the zet columns."
            )
        n_irrot = sum(1 for p in pairs if p.re < 0)
        print(
            f"[data] {why}: vorticity present for all {len(pairs) - n_irrot} "
            f"rotational pair(s); {n_irrot} irrotational pair(s) use zet == 0"
        )

    if args.no_val:
        # The deployment model: every pair trains, nothing is held back. Checked here
        # rather than left to the user to arrange with --held-out-re 0 --val-frac 0,
        # because that combination used to reach the empty-val guard below and abort --
        # and if it had not, the run would have trained for hours and saved NOTHING:
        # robust_aggregate({}) is inf, `best` starts at inf, and `inf < inf` is False at
        # every epoch. Fold-creating flags are refused rather than silently ignored.
        # --held-out-re is NOT in this list: its default is 4, so including it would
        # make --no-val abort unless the user also passed --held-out-re 0, which is
        # exactly the confusing double-negative this flag exists to remove. The two
        # below default to off, so seeing them set is a real conflict of intent.
        conflict = [
            name
            for name, on in (
                ("--cv-folds", args.cv_folds > 1),
                ("--held-out-re-values", bool(args.held_out_re_values)),
            )
            if on
        ]
        if conflict:
            raise SystemExit(
                f"[data] --no-val trains on everything, so {', '.join(conflict)} "
                f"cannot also apply. Drop one."
            )
        train_pairs, val_pairs = list(pairs), []
        print(
            f"[data] --no-val: training on ALL {len(train_pairs)} pair(s), no "
            f"validation split. The last epoch is the model; there is no held-out "
            f"number for this run."
        )
    elif args.held_out_re_values:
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
        print(
            f"[data] holding out NAMED Re={held} for validation"
            + (
                f" (EXTRAPOLATION: {edges} is at the edge of the sampled range)"
                if edges
                else ""
            )
        )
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
    # Snapshots inherit their run's Re, so every split above is group-safe by
    # construction -- assert it rather than trust it, because a leak here inflates
    # the score for free and nothing in the log would look wrong.
    check_split_grouping(train_pairs, val_pairs)
    train_pairs, val_pairs = apply_snapshot_policy(
        train_pairs, val_pairs, args.snapshots
    )
    n_tr_snap = sum(1 for p in train_pairs if p.is_snapshot)
    n_va_snap = sum(1 for p in val_pairs if p.is_snapshot)

    if args.target == "dzeta":
        n_before = len(train_pairs)
        train_pairs = [p for p in train_pairs if p.re >= 0]
        n_val_irrot = sum(1 for p in val_pairs if p.re < 0)
        if n_val_irrot:
            raise SystemExit(
                f"[data] --target dzeta: {n_val_irrot} irrotational pair(s) are in "
                f"VALIDATION, where dzet == 0 makes the metric undefined. This split "
                f"cannot be used with --target dzeta."
            )
        print(
            f"[data] --target dzeta: dropped {n_before - len(train_pairs)} "
            f"irrotational train pair(s) (dzet == 0 there: no shape, no amplitude); "
            f"{len(train_pairs)} train remain. Validation is untouched, so the fold "
            f"pool and held-out Re match a --target c run exactly."
        )
    print(
        f"[data] split -> {len(train_pairs)} train ({n_tr_snap} snapshot) / "
        f"{len(val_pairs)} val ({n_va_snap} snapshot)"
    )
    if not val_pairs and not args.no_val:
        raise SystemExit("[data] the snapshot policy left no validation pairs")

    train_loader = build_loader(train_pairs, args, shuffle=True)
    val_loader = None if args.no_val else build_loader(val_pairs, args, shuffle=False)

    dtype = torch.float64 if args.precision == "f64" else torch.float32

    # Conditioning and amplitude statistics come from TRAIN pairs only.
    #
    # grid_nx is passed here for the same reason amp_stats is computed with the same
    # formula make_target uses: these statistics standardise the feature batch_params
    # builds, so the two must be the SAME quantity. Omitting it leaves rp_train on the
    # legacy log2(scale)+5 while the batch carries log2(grid_nx) -- identical at
    # LEGACY_MBASE, and silently offset on any sweep that moves the box.
    re = np.array([p.re for p in train_pairs], dtype=np.float64)
    scale = np.array([p.scale for p in train_pairs], dtype=np.float64)
    grid_nx = np.array([p.grid_nx for p in train_pairs], dtype=np.float64)
    # Built exactly as the dataset builds it per sample, box-normalised, or the
    # statistics standardise a different quantity from the one the batch carries.
    geom_train = (
        np.stack([geometry_features(p.key, p.grid_nx, p.scale) for p in train_pairs])
        if args.use_geom_params
        else None
    )
    if args.use_convergence:
        rp_train = derive_params(
            re,
            scale,
            np.array([p.snap_error for p in train_pairs], dtype=np.float64),
            np.array([p.snapshot for p in train_pairs], dtype=np.float64),
            grid_nx,
            geom=geom_train,
        )
    else:
        rp_train = derive_params(re, scale, grid_nx=grid_nx, geom=geom_train)
    rp_std = rp_train.std(0)
    rp_stats = (
        torch.tensor(rp_train.mean(0), device=device, dtype=dtype),
        torch.tensor(rp_std + 1e-8, device=device, dtype=dtype),
    )
    if args.use_geom_params:
        # The +1e-8 above turns a constant column into a feature that is 0 for every
        # sample -- silently. That is the documented reason geometry features were
        # never added before, so it is checked on the TRAIN split rather than on the
        # dataset as a whole: holding out a geometry can leave the training half
        # single-geometry even when the pool is not.
        names = ("rw", "rl", "bw", "bl", "v_infill")
        dead = [
            n
            for n, s in zip(names, rp_std[-N_PARAMS_GEOM:])
            if s < 1e-12
        ]
        if len(dead) == len(names):
            raise SystemExit(
                f"[data] every geometry feature is constant across the TRAINING "
                f"pairs, so all {N_PARAMS_GEOM} planes standardise to 0 and no "
                f"gradient can flow through them. Pool more geometries."
            )
        if dead:
            print(
                f"[config] geometry features constant across train and therefore "
                f"inert: {', '.join(dead)}. The others do vary; this is a note, not "
                f"an error."
            )

    # log10(rms(res)/rms(sp)) still spans orders of magnitude across grid sizes;
    # standardising puts the amplitude loss on the same footing as the field loss.
    #
    # This pre-pass must compute EXACTLY the quantity make_target builds, or the
    # amplitude head is standardised against the wrong distribution and nothing in the
    # log looks wrong. _rms() is not usable here: it is the torch helper and reduces
    # over dims (1,2,3) of a [N,1,H,W] tensor, while Pair.load_* return 2-D numpy.
    amps = []
    if args.target == "dzeta":
        for p in train_pairs:
            r_sp = p.load_r_sp()
            zs, zd = p.load_zet()
            d = zd - zs
            amps.append(np.log10(np.sqrt((d**2).mean()) / np.sqrt((r_sp**2).mean())))
    else:
        for p in train_pairs:
            sp, _dp, res = p.load()
            amps.append(np.log10(np.sqrt((res**2).mean()) / np.sqrt((sp**2).mean())))
    amp_stats = (
        torch.tensor(float(np.mean(amps)), device=device, dtype=torch.float64),
        torch.tensor(float(np.std(amps) + 1e-8), device=device, dtype=torch.float64),
    )
    # Labelled with the ratio actually taken: the denominator is the thing most likely
    # to be wrong, and this line is where it shows.
    ratio = "rms_dzet/rms_r_sp" if args.target == "dzeta" else "rms_res/rms_sp"
    print(f"[data] log10({ratio}): mean={np.mean(amps):.3f} std={np.std(amps):.3f}")
    if n_tr_snap:
        # Reported split out because the snapshots dominate the spread: their
        # corrections are orders of magnitude larger, so they move the mean and std
        # that the amplitude head is standardised against. That is the intended
        # effect (wider coverage for the amplitude head) but it also means the
        # standardised target of a CONVERGED pair is not the same number it was in
        # an unaugmented run, so amp_loss is not comparable across --snapshots
        # settings. The improvement ratio is; compare on that.
        amps_arr = np.array(amps)
        is_snap = np.array([p.is_snapshot for p in train_pairs])
        print(
            f"[data]   converged only: mean={amps_arr[~is_snap].mean():.3f} "
            f"std={amps_arr[~is_snap].std():.3f} | "
            f"snapshots: mean={amps_arr[is_snap].mean():.3f} "
            f"std={amps_arr[is_snap].std():.3f}"
        )

    in_channels = 1 + (2 if args.use_velocity else 0) + (2 if args.use_coords else 0)
    if args.use_params:
        in_channels += N_PARAMS_BASE
        in_channels += N_PARAMS_CONVERGENCE if args.use_convergence else 0
        in_channels += N_PARAMS_GEOM if args.use_geom_params else 0
    in_channels += 1 if args.use_laplacian else 0
    in_channels += 1 if args.use_r_sp else 0
    # zeta_sp, which make_input appends under the dzeta target. Mirrored in
    # analyse_checkpoint.py -- both must move together or a checkpoint is rebuilt
    # under the wrong architecture.
    in_channels += 1 if args.target == "dzeta" else 0
    in_channels += 1 if args.use_geom_plane else 0
    if args.use_geom_params and not args.use_params:
        # Same shape of trap as the convergence planes below: the geometry features
        # ride inside the conditioning vector, so --no-params would drop them without
        # changing in_channels or saying anything.
        raise SystemExit(
            "[config] --geom-params rides in the conditioning params vector, so "
            "--no-params would drop it silently. Use --geom-plane if you want "
            "geometry without the conditioning planes."
        )
    if args.use_convergence and not args.use_params:
        raise SystemExit(
            "[config] the convergence feature rides in the conditioning params "
            "vector, so --no-params drops it silently. Pass "
            "--no-convergence-feature as well if that is what you want."
        )
    dilations = dilations_for(args.depth, args.dilations)
    model = (
        CorrectionResNet(in_channels, args.width, dilations, args.padding_mode)
        .to(device)
        .to(dtype)
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[config] precision={args.precision} width={args.width} depth={args.depth} "
        f"in_ch={in_channels} params={n_params / 1e3:.0f}k "
        f"receptive_field={model.receptive_field} "
        f"dilations={','.join(str(d) for d in dilations)} loss={args.loss} "
        f"padding={args.padding_mode} laplacian={args.use_laplacian} "
        f"r_sp={args.use_r_sp} target={args.target} "
        f"snapshots={args.snapshots} convergence={args.use_convergence} "
        # Recorded explicitly rather than left to be inferred from in_ch. --no-params
        # drops three planes (five with the convergence pair), so a run without it was
        # distinguishable only by arithmetic on in_ch -- and collect_runs' `params`
        # column is the PARAMETER COUNT, which is a different thing with the same name.
        f"use_params={args.use_params} "
        f"geom_plane={args.use_geom_plane} geom_params={args.use_geom_params}"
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
            shape_t, amp_t, _ = make_target(
                batch, device, dtype, amp_stats, args.target == "dzeta"
            )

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
        val = (
            None
            if args.no_val
            else evaluate(model, val_loader, device, dtype, args, rp_stats, amp_stats)
        )

        if val is None:
            print(
                f"[epoch {epoch + 1:3d}/{args.epochs}] "
                f"train_loss={train_loss:.6e} (no validation: --no-val) "
                f"lr={scheduler.get_last_lr()[0]:.2e} {time.time() - t0:.1f}s",
                flush=True,
            )
        else:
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
        #
        # Under --no-val there is nothing to select on, so EVERY epoch overwrites the
        # checkpoint and the last one is the model. Written every epoch rather than once
        # at the end so a job killed at the 12 h wall still leaves usable weights --
        # the same reason the CV script writes each fold as it goes.
        if args.no_val:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "args": vars(args),
                    "amp_stats": [a.item() for a in amp_stats],
                    # Explicitly null, not absent: analyse_checkpoint.py prints
                    # ck["val"] as the recorded score, and a MISSING key there would
                    # read as an old checkpoint rather than as a run that has no score.
                    "val": None,
                    "no_val": True,
                },
                os.path.join(args.out_dir, "best.pt"),
            )
            with open(os.path.join(args.out_dir, "best.json"), "w") as f:
                json.dump(
                    {
                        "epoch": epoch + 1,
                        "no_val": True,
                        "train_loss": train_loss,
                        "n_train": len(train_pairs),
                        "note": "trained on every pair; no held-out score exists for "
                                "this run -- quote the cross-validation plateau",
                    },
                    f,
                    indent=2,
                )
        elif val["improvement_robust"] < best:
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
        if val is not None:
            val_hist.append(val["loss"])
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            plot_loss_curves(
                train_hist,
                val_hist or None,  # None, not [], so the legend has no empty val series
                save_path=os.path.join(args.out_dir, "loss_curve.png"),
            )

    if args.no_val:
        print(
            f"\n[done] --no-val: {args.epochs} epochs on all {len(train_pairs)} pair(s), "
            f"final train_loss={train_hist[-1]:.6e}. THIS RUN HAS NO SCORE. It trained "
            f"on everything, so any improvement ratio computed from this data would be "
            f"a training number -- quote the cross-validation plateau for it instead."
        )
    else:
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
    curve = None
    if args.amp_shrink is None:
        gamma, curve = calibrate_shrink(
            model, train_loader, device, dtype, args, rp_stats, amp_stats
        )
        print(
            f"\n[shrink] fitted on train: gamma={gamma:.2f} (train robust {curve[gamma]:.4f})"
        )
        print(
            "[shrink] train curve "
            + "  ".join(
                f"{g:.2f}:{curve[g]:.3f}"
                for g in sorted(curve)
                if abs(g * 4 - round(g * 4))
                < 1e-9  # every 0.25, to keep the line short
            )
        )
    else:
        gamma = args.amp_shrink
        print(f"\n[shrink] gamma={gamma:.2f} (forced by --amp-shrink, not fitted)")

    # gamma is fitted on TRAIN either way, so --no-val loses none of the calibration --
    # only the val-side report of what it bought, which cannot exist without a held-out
    # set. The test sweep below still runs, and is the only honest number a --no-val run
    # can produce.
    args.amp_shrink = gamma
    if args.no_val:
        print(f"[shrink] gamma={gamma:.2f} applied; no val split to report it against")
        shrink_record = {
            "gamma": gamma,
            "no_val": True,
            "fitted_on": "train",
            "train_curve": None if curve is None
            else {f"{g:.2f}": curve[g] for g in sorted(curve)},
        }
    else:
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
        shrink_record = {"gamma": gamma, "val_gamma1": undamped, "val_damped": damped}
    with open(os.path.join(args.out_dir, "shrink.json"), "w") as f:
        json.dump(shrink_record, f, indent=2)

    # --- held-out sweep ---------------------------------------------------------
    # Last, deliberately: best.pt is loaded above and gamma is calibrated, so the test
    # is scored with the SAME weights and damping as the reported validation number.
    # Run before either and it silently uses the final epoch's weights at gamma = 1.
    if test_pairs:
        # rp_stats and amp_stats are the TRAINING statistics, and must be. The model
        # was fitted against them; recomputing on the test sweep would both leak and
        # hand the model differently-scaled inputs than it ever saw -- which would
        # flatter a distribution shift into looking like generalisation.
        test_loader = build_loader(test_pairs, args, shuffle=False)
        test = evaluate(model, test_loader, device, dtype, args, rp_stats, amp_stats)

        # How far out of distribution the sweep actually is, in the one quantity the
        # amplitude head is standardised on. A large gap explains a large dAmp.
        amps_test = [
            np.log10(np.sqrt((r**2).mean()) / np.sqrt((s**2).mean()))
            for s, _d, r in (p.load() for p in test_pairs)
        ]
        print(
            f"\n[test] {args.test_dataset}: {len(test_pairs)} pair(s), "
            f"gamma={gamma:.2f}, weights=best.pt"
        )
        print(
            f"[test] loss={test['loss']:.6e} relL2={test['relL2']:.4f} "
            f"improvement={test['improvement']:.4f} "
            f"robust={test['improvement_robust']:.4f} dAmp={test['amp_log10']:.3f}"
        )
        print(
            "[test] per-grid "
            + "  ".join(
                f"{g}:rel={m['rel']:.3f} imp={m['imp']:.2f}/{m['imp_med']:.2f} "
                f"dAmp={m['amp']:.2f}"
                for g, m in test["per_grid"].items()
            )
        )
        print(
            f"[test] log10(rms_res/rms_sp): test mean={np.mean(amps_test):.3f} "
            f"std={np.std(amps_test):.3f}  against train "
            f"mean={float(amp_stats[0]):.3f} std={float(amp_stats[1]):.3f} "
            f"-- the distribution shift the amplitude head has to absorb"
        )
        with open(os.path.join(args.out_dir, "test.json"), "w") as f:
            json.dump(
                {
                    "test_dataset": args.test_dataset,
                    "n_pairs": len(test_pairs),
                    "gamma": gamma,
                    "re_values": sorted({float(p.re) for p in test_pairs}),
                    "grids": sorted({int(p.grid_nx) for p in test_pairs}),
                    **test,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
