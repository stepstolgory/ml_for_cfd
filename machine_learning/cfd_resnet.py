import argparse
import contextlib
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

# from torchvision import datasets, transforms
from create_cfd_dataset import create_dataset, expand_transform, identity, split_pairs
from data import pairs_from_index
from ml_plotter import plot_loss_curves


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(out_channels),
        )
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, in_channels=1, num_classes=10):
        super().__init__()
        self.inplanes = 64
        # in_channels = 1 (SP field only) or 1 + number of run_params tiled as
        # constant planes (Option A conditioning). Only the stem width changes.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.layer = self._make_layer(block, 64, layers, stride=1)
        self.fc = nn.Conv2d(64, 1, kernel_size=3, padding=1)

    def _make_layer(self, block, planes, blocks, stride=1):
        layers = [
            block(
                self.inplanes,
                planes,
                stride,
            )
        ]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # No global input->output skip: the model predicts the correction field
        # directly (target = normalised residual). DP is reconstructed outside as
        # sp + norm_factor * pred, and only for reporting -- never in the loss,
        # where forming sp + tiny-correction in float32 would destroy the signal.
        x = self.stem(x)
        x = self.layer(x)
        x = self.fc(x)
        return x


def build_loaders(size_mode, dim=1024, batch_size=16, shuffle=True, pairs=None):
    # size_mode can be expand or fcn. `pairs`, if given, is a pre-filtered list
    # of runs (e.g. only the smallest grid); None => the dataset loads them all.
    if size_mode == "expand":
        cfd_dataset = create_dataset(expand_transform, dim=dim, pairs=pairs)
    elif size_mode == "fcn":
        batch_size = 1
        cfd_dataset = create_dataset(identity, dim=dim, pairs=pairs)
    else:
        raise ValueError(f"Unknown size_mode {size_mode}")
    cfd_loader = DataLoader(
        cfd_dataset, batch_size, shuffle=shuffle, num_workers=0, pin_memory=False
    )
    print(f"DataLoader created with {len(cfd_loader)} batches")
    print("Inspecting first batch...")
    for batch_idx, batch in enumerate(cfd_loader):
        print(f"Batch {batch_idx + 1}:")
        print(f"    Input shape: {batch['image_sp'].shape}")
        print(f"    Target shape: {batch['image_dp'].shape}")
        print(f"    Input data type: {batch['image_sp'].dtype}")
        print(f"    Target data typ: {batch['image_dp'].dtype}")

        print(
            f"\n First sample input range: [{batch['image_sp'][0].min():.2f}, {batch['image_sp'][0].max():.2f}]"
        )
        print(
            f"    First sample target range: [{batch['image_dp'][0].min():.2f}, {batch['image_dp'][0].max():.2f}]"
        )
        break
    return cfd_loader


def select_device(local_rank):
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(description="CFD ResNet trainer")
    p.add_argument(
        "--size-mode",
        choices=["expand", "fcn", "spp", "grouped"],
        default="expand",
        help="How variable sizes are reconciled.",
    )
    p.add_argument(
        "--precision",
        choices=["f32norm", "f64"],
        default="f32norm",
        help="Training numeric mode.",
    )
    p.add_argument(
        "--norm-factor",
        type=float,
        default=5e-7,
        help="DEPRECATED / ignored: normalisation is now per-sample RMS (a single "
        "global factor cannot scale grids whose residuals span ~1e-7 to ~0.1). Kept "
        "so existing job scripts that pass it still run.",
    )
    p.add_argument(
        "--loss",
        choices=["mse", "physics", "both"],
        default="mse",
        help="Loss type used. [Data term only, physics residual only, a weighted sum of both].",
    )
    p.add_argument(
        "--physics-weight", type=float, default=1, help="Physics term weight"
    )
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--out-dir",
        default="./runs/local",
        help="checkpoints and logs are written here",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="Dev knob: only train on runs whose grid side <= this (e.g. 64). "
        "None = use every grid size. Keeps CPU runs cheap while wiring things up.",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="Fraction of runs held out for validation.",
    )
    p.add_argument(
        "--depth",
        type=int,
        default=6,
        help="Number of residual blocks in the ResNet (the paper uses 6).",
    )
    p.add_argument(
        "--use-params",
        action="store_true",
        help="Condition on run_params (Re, scale) by tiling them as extra input "
        "channels (Option A). Standardised using training-set statistics.",
    )
    return p.parse_args()


def relative_L2_correction(pred, target, eps=1e-30):
    """Per-sample relative-L2 error between predicted and true correction.

    pred and target are the (normalised) correction fields, so this is just
    ||pred - target|| / ||target|| per sample, meaned over the batch. The per-sample
    scale cancels in the ratio, so the number is scale-free and directly comparable
    across precisions and grid sizes. 0 = perfect, 1.0 = predicted nothing (all zeros).
    """
    n = pred.shape[0]
    # Flatten each sample's field to a vector, take the L2 norm per sample (dim=1).
    num = torch.linalg.vector_norm(pred.reshape(n, -1) - target.reshape(n, -1), dim=1)
    den = torch.linalg.vector_norm(target.reshape(n, -1), dim=1)
    return (num / (den + eps)).mean()  # eps guards the (rare) zero-correction case


def _rms(t):
    """Per-sample RMS over the field dims -> shape [N, 1, 1, 1] for broadcasting."""
    return torch.sqrt((t**2).mean(dim=(1, 2, 3), keepdim=True))


def make_target(batch, device, dtype):
    """Per-sample RMS-normalised correction target, ~O(1) on every grid size.

    The residual RMS ranges ~1e-7 (32^2) to ~0.1 (1024^2) -- 6 orders of magnitude --
    so a single global factor cannot scale them together and blows training up on the
    large grids. Divide each sample by its OWN RMS instead. Done in float64 (the
    residual's native precision) then cast. relative_L2_correction is a ratio, so this
    per-sample scale cancels in the metric.
    """
    res = batch["residual"].to(device=device)  # keep f64 for the normalisation
    return (res / (_rms(res) + 1e-30)).to(dtype)


def make_input(batch, device, dtype, use_params, rp_stats):
    """Build the model input: the (normalised) SP field, optionally with conditioning.

    The SP field is per-sample RMS-normalised -- fields span O(5) at 32^2 to O(168) at
    1024^2, so the stem must see O(1) inputs on every grid. Without conditioning the
    result is [N, 1, H, W]; with it (Option A) each standardised run_param is tiled as
    a constant [N, 1, H, W] plane and concatenated, giving [N, 1 + P, H, W].
    """
    x = batch["image_sp"].to(device=device)  # keep f64 for the normalisation
    x = (x / (_rms(x) + 1e-30)).to(dtype)  # per-sample RMS -> O(1) on every grid
    if not use_params:
        return x
    rp = batch["run_params"].to(device=device, dtype=dtype)  # [N, P] = [N, 2]
    mean, std = rp_stats
    rp = (rp - mean) / std
    n, _, h, w = x.shape
    planes = rp.view(n, rp.shape[1], 1, 1).expand(n, rp.shape[1], h, w)
    return torch.cat([x, planes], dim=1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, dtype, use_params, rp_stats):
    """Mean MSE loss and mean relative-L2 correction error over a loader.

    Predicts the per-sample-normalised correction (see make_target) and scores the
    loss on it directly -- never reconstructing dp, which would lose the tiny signal
    in float32. eval() makes InstanceNorm deterministic; no_grad() skips the backward
    graph. Both metrics use the batch-size-weighted average.
    """
    model.eval()
    total_loss, total_rel, seen = 0.0, 0.0, 0
    for batch in loader:
        x = make_input(batch, device, dtype, use_params, rp_stats)
        target = make_target(batch, device, dtype)
        pred = model(x)
        loss = criterion(pred, target)
        rel = relative_L2_correction(pred, target)
        total_loss += loss.item() * x.size(0)
        total_rel += rel.item() * x.size(0)
        seen += x.size(0)
    return total_loss / max(seen, 1), total_rel / max(seen, 1)


def main():
    args = parse_args()
    device = select_device(local_rank=0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # Start from every converged run; --max-side keeps only the smaller grids so
    # a CPU dev run stays cheap. We filter converged here (not just in the dataset)
    # so the train/val split proportions are honest and val can't come up empty.
    pairs = [p for p in pairs_from_index() if p.both_converged]
    if args.max_side is not None:
        pairs = [p for p in pairs if p.grid_nx <= args.max_side]
    print(f"[data] {len(pairs)} runs after filtering (max_side={args.max_side})")

    train_pairs, val_pairs = split_pairs(pairs, val_frac=args.val_frac, seed=args.seed)
    print(f"[data] split -> {len(train_pairs)} train / {len(val_pairs)} val")

    train_loader = build_loaders(args.size_mode, pairs=train_pairs)
    val_loader = build_loaders(args.size_mode, pairs=val_pairs, shuffle=False)

    # Option A conditioning: standardise run_params using TRAIN stats only (never
    # peek at val), then tile them as extra input channels. in_channels grows by the
    # number of params (2: Re, scale).
    rp_stats = None
    in_channels = 1
    if args.use_params:
        rp_train = np.array([[p.re, p.scale] for p in train_pairs], dtype=np.float64)
        mean = torch.tensor(rp_train.mean(0), device=device)
        std = torch.tensor(rp_train.std(0) + 1e-8, device=device)
        rp_stats = (mean, std)
        in_channels = 1 + rp_train.shape[1]

    # Precision (f64 vs f32) is the clean comparison axis; inputs and the correction
    # target are per-sample RMS-normalised (see make_input / make_target), so the model
    # sees O(1) tensors on every grid size.
    dtype = torch.float64 if args.precision == "f64" else torch.float32
    if rp_stats is not None:
        rp_stats = (rp_stats[0].to(dtype), rp_stats[1].to(dtype))
    model = (
        ResNet(ResidualBlock, args.depth, in_channels=in_channels).to(device).to(dtype)
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[config] precision={args.precision} dtype={dtype} depth={args.depth} "
        f"in_ch={in_channels} use_params={args.use_params} "
        f"params={n_params / 1e3:.0f}k norm=per-sample-rms"
    )
    criterion = nn.MSELoss()
    #    optimiser = torch.optim.SGD(
    #        model.parameters(),
    #        lr=args.lr,
    #        momentum=0.9,
    #        nesterov=True,
    #    )
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    loss_plot_path = os.path.join(args.out_dir, "loss_curve.png")
    train_hist, val_hist = [], []
    for epoch in range(args.epochs):
        model.train()
        running_loss, seen = 0.0, 0
        for batch in train_loader:
            x = make_input(batch, device, dtype, args.use_params, rp_stats)
            target = make_target(batch, device, dtype)
            optimiser.zero_grad()
            pred = model(x)
            loss = criterion(pred, target)
            loss.backward()
            optimiser.step()

            # loss.item() is the mean over this batch; weight by batch size so
            # the epoch average is correct even if the last batch is smaller.
            running_loss += loss.item() * x.size(0)
            seen += x.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_rel = evaluate(
            model,
            val_loader,
            criterion,
            device,
            dtype,
            args.use_params,
            rp_stats,
        )
        print(
            f"[epoch {epoch + 1:3d}/{args.epochs}] "
            f"train_loss={train_loss:.6e} val_loss={val_loss:.6e} "
            f"val_relL2={val_rel:.4f}",
            flush=True,
        )

        # Redraw periodically (not every epoch) so long runs aren't bottlenecked
        # by matplotlib; loss_curve.png still updates live, just every 10 epochs.
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            plot_loss_curves(train_hist, val_hist, save_path=loss_plot_path)


if __name__ == "__main__":
    main()
