#!/usr/bin/env python
"""ResNet on CIFAR-10, structured for the ARCHER2 batch system.

Runs single-process / single-GPU by default. Pass --distributed to run one
process per GPU under torch.distributed (DDP); the processes are launched by
`srun`, and rank/topology are read from Slurm environment variables, so no
`torchrun` is required.

The same script covers three back ends:
  * nccl  -> MI210 GPUs (ROCm aliases nccl to RCCL)          [archer2/train_ddp.slurm]
  * mpi   -> CPU nodes, PyTorch built against Cray MPICH     [archer2/train_cpu.slurm]
  * gloo  -> laptop / CPU debugging without MPI

This file replaces resNet_tutorial2.py and folds in the fixes from
archer2_ml_training_guide.md sections 5 (correctness + performance) and 6 (DDP).
"""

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
from torchvision import datasets, transforms

# CIFAR-10 channel statistics (as in the original tutorial).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)


# --------------------------------------------------------------------------- #
# Model: CIFAR-style ResNet.                                                   #
#   * 3x3 stride-1 stem, no maxpool  -> keeps the 32x32 feature map large      #
#   * AdaptiveAvgPool2d(1)           -> decoupled from input size (fix 5.4)    #
#   * bias=False on convs before BN  -> the bias is redundant (fix 5.perf.5)   #
# --------------------------------------------------------------------------- #
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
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
            nn.BatchNorm2d(out_channels),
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
            nn.BatchNorm2d(out_channels),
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
    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.inplanes = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer0 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer1 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer2 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer3 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes, planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# --------------------------------------------------------------------------- #
# Distributed helpers.                                                        #
# --------------------------------------------------------------------------- #
def setup_distributed(backend):
    """Initialise the process group from Slurm's environment variables."""
    local_rank = int(os.environ.get("SLURM_LOCALID", 0))
    if backend == "mpi":
        # The mpi build discovers rank/size from MPI itself.
        dist.init_process_group(backend="mpi")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = int(os.environ.get("SLURM_PROCID", 0))
        world_size = int(os.environ.get("SLURM_NTASKS", 1))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, local_rank, world_size


def select_device(local_rank):
    """One GPU per rank when CUDA/HIP is present, else CPU."""
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Data.                                                                        #
# --------------------------------------------------------------------------- #
def build_loaders(args, rank, world_size, distributed):
    normalise = transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalise,
        ]
    )
    eval_tf = transforms.Compose([transforms.ToTensor(), normalise])

    # Two views of the same training set: augmented for train, clean for the
    # held-out validation split (so the split never sees the crop/flip).
    train_full = datasets.CIFAR10(
        args.data_dir, train=True, download=args.download, transform=train_tf
    )
    valid_full = datasets.CIFAR10(
        args.data_dir, train=True, download=False, transform=eval_tf
    )

    n = len(train_full)
    idx = np.arange(n)
    # A dedicated RNG so every rank computes an identical train/valid split.
    np.random.RandomState(args.seed).shuffle(idx)
    split = int(np.floor(args.valid_size * n))
    valid_idx, train_idx = idx[:split], idx[split:]
    train_set = Subset(train_full, train_idx)
    valid_set = Subset(valid_full, valid_idx)

    if distributed:
        train_sampler = DistributedSampler(
            train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
        )
        valid_sampler = DistributedSampler(
            valid_set, num_replicas=world_size, rank=rank, shuffle=False
        )
    else:
        train_sampler = None
        valid_sampler = None

    pin = torch.cuda.is_available()
    loader_kw = dict(num_workers=args.num_workers, pin_memory=pin)
    if args.num_workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        drop_last=True,
        **loader_kw,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=args.batch_size,
        sampler=valid_sampler,
        shuffle=False,
        **loader_kw,
    )
    return train_loader, valid_loader, train_sampler


# --------------------------------------------------------------------------- #
# Checkpointing (fix 6.add: resume past the walltime ceiling).                #
# --------------------------------------------------------------------------- #
def save_checkpoint(path, core_model, optimizer, scheduler, epoch, best_acc, args):
    tmp = path + ".tmp"
    torch.save(
        {
            "epoch": epoch,
            "model": core_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": best_acc,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "args": vars(args),
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic: never leaves a half-written ckpt


def maybe_resume(path, core_model, optimizer, scheduler, device):
    if not os.path.exists(path):
        return 0, 0.0
    # weights_only=False: our own checkpoint (trusted) also stores numpy/python
    # RNG state, whose unpicklers are not in torch's default safe-globals list.
    ck = torch.load(path, map_location=device, weights_only=False)
    core_model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    torch.set_rng_state(ck["torch_rng"])
    if ck["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
    np.random.set_state(ck["numpy_rng"])
    random.setstate(ck["python_rng"])
    return ck["epoch"] + 1, ck.get("best_acc", 0.0)


# --------------------------------------------------------------------------- #
# Evaluation (fix 5.1: model.eval() so BatchNorm uses running statistics).     #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(core_model, loader, device, distributed):
    core_model.eval()
    correct = torch.zeros(1, device=device)
    total = torch.zeros(1, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = core_model(images)
        correct += (outputs.argmax(dim=1) == labels).sum()
        total += labels.size(0)
    if distributed:
        dist.all_reduce(correct)
        dist.all_reduce(total)
    return (100.0 * correct / total).item()


def parse_args():
    p = argparse.ArgumentParser(description="ResNet/CIFAR-10 trainer for ARCHER2")
    p.add_argument(
        "--data-dir",
        default="./tutorial_data",
        help="root containing cifar-10-batches-py/",
    )
    p.add_argument(
        "--out-dir",
        default="./runs/local",
        help="checkpoints and logs are written here",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument(
        "--batch-size", type=int, default=128, help="per-process (per-GPU) batch size"
    )
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--valid-size", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--amp",
        choices=["off", "bf16", "fp16"],
        default="bf16",
        help="mixed precision; bf16 needs no loss scaling",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="allow CIFAR download (login node only; never on compute)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from out-dir/ckpt_latest.pt if it exists",
    )
    p.add_argument(
        "--distributed",
        action="store_true",
        help="one process per GPU via torch.distributed",
    )
    p.add_argument("--backend", default="nccl", choices=["nccl", "gloo", "mpi"])
    return p.parse_args()


def main():
    args = parse_args()
    distributed = args.distributed

    if distributed:
        rank, local_rank, world_size = setup_distributed(args.backend)
    else:
        rank, local_rank, world_size = 0, 0, 1
    is_main = rank == 0

    device = select_device(local_rank)
    # Seed per rank so augmentation/dropout differ, but the split above is shared.
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    train_loader, valid_loader, train_sampler = build_loaders(
        args, rank, world_size, distributed
    )

    model = ResNet(ResidualBlock, [3, 4, 6, 3], num_classes=10).to(device)
    core_model = model  # unwrapped handle for eval/ckpt
    if distributed:
        ddp_kwargs = {}
        if torch.cuda.is_available():
            ddp_kwargs = dict(device_ids=[local_rank], output_device=local_rank)
        model = DDP(model, **ddp_kwargs)  # broadcasts params from rank 0
        core_model = model.module

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.wd,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    amp_dtype = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_scaler = args.amp == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler(device_type) if use_scaler else None

    ckpt_path = os.path.join(args.out_dir, "ckpt_latest.pt")
    best_path = os.path.join(args.out_dir, "ckpt_best.pt")
    start_epoch, best_acc = 0, 0.0
    if args.resume:
        start_epoch, best_acc = maybe_resume(
            ckpt_path, core_model, optimizer, scheduler, device
        )
        if is_main and start_epoch:
            print(f"[resume] continuing from epoch {start_epoch}", flush=True)

    if is_main:
        n_params = sum(p.numel() for p in core_model.parameters())
        print(
            f"[config] device={device} backend={args.backend if distributed else 'none'} "
            f"world_size={world_size} params={n_params / 1e6:.2f}M "
            f"batch/rank={args.batch_size} amp={args.amp} epochs={args.epochs}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)  # different shuffle each epoch

        running_loss, seen = 0.0, 0
        t0 = time.time()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            ctx = (
                torch.autocast(device_type=device_type, dtype=amp_dtype)
                if amp_dtype is not None
                else contextlib.nullcontext()
            )
            with ctx:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        scheduler.step()
        epoch_time = time.time() - t0

        # Global throughput (sum images across ranks, divide by wall time).
        imgs = torch.tensor([seen], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(imgs)
        images_per_sec = imgs.item() / epoch_time

        val_acc = evaluate(core_model, valid_loader, device, distributed)

        if is_main:
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[epoch {epoch + 1:3d}/{args.epochs}] "
                f"loss={running_loss / max(seen, 1):.4f} "
                f"val_acc={val_acc:6.2f}% lr={lr_now:.4f} "
                f"time={epoch_time:6.1f}s "
                f"throughput={images_per_sec:8.0f} img/s",
                flush=True,
            )

            is_best = val_acc > best_acc
            best_acc = max(best_acc, val_acc)
            save_checkpoint(
                ckpt_path, core_model, optimizer, scheduler, epoch, best_acc, args
            )
            if is_best:
                save_checkpoint(
                    best_path, core_model, optimizer, scheduler, epoch, best_acc, args
                )
        if distributed:
            dist.barrier()

    # Final test accuracy, computed once on rank 0.
    if is_main:
        eval_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
            ]
        )
        test_set = datasets.CIFAR10(
            args.data_dir, train=False, download=False, transform=eval_tf
        )
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        test_acc = evaluate(core_model, test_loader, device, distributed=False)
        print(
            f"[done] best_val_acc={best_acc:.2f}% test_acc={test_acc:.2f}%", flush=True
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
