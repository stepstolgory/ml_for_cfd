from functools import partial
import argparse
import torch
import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from typing import Callable
import warnings
import config
from data import pairs_from_index, load_field, Pair

warnings.filterwarnings("ignore")


class CFDCorrectionDataset(Dataset):
    """Paired SP->DP fields for the correction (regression) task.

    One run per item. Built on data.py: ``Pair.load()`` returns
    ``(sp, dp, dp - sp)`` with .npy caching and path re-rooting, so this shares
    the loader with the SVC and CFDClassifierDataset. SP is the model input; the
    residual (dp - sp) is the correction target ("predict the correction, not
    the field").
    """

    def __init__(
        self,
        pairs: list[Pair] | None = None,
        transform: Callable | None = None,
        converged_only: bool = True,
    ):
        if pairs is None:
            pairs = pairs_from_index()
        if converged_only:
            pairs = [p for p in pairs if p.both_converged]
        self.pairs = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        p = self.pairs[index]
        # All float64; res_arr = dp - sp is computed in float64 (no cancellation).
        sp_arr, dp_arr, res_arr = p.load()
        run_params = np.asarray([p.re, p.scale], dtype=np.float32)

        # Keep the fields in float64: the SP/DP difference and the residual target
        # live at ~1e-7, which float32 cannot hold. Transform each field (expand
        # is linear, so it commutes with the dp - sp difference).
        out = {}
        rp = run_params
        fields = (("image_sp", sp_arr), ("image_dp", dp_arr), ("residual", res_arr))
        for name, arr in fields:
            sample = {"image": arr, "run_params": run_params}
            if self.transform is not None:
                sample = self.transform(sample)
            out[name] = sample["image"].unsqueeze(0)
            rp = sample["run_params"]

        out["run_params"] = rp
        return out


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample: dict[str, np.ndarray]):
        image, run_params = (
            sample["image"],
            sample["run_params"],
        )

        return {
            "image": torch.from_numpy(image),
            "run_params": torch.from_numpy(run_params),
        }


def expand_field(image: np.ndarray, dim: int = config.MAX_SIDE_LENGTH) -> np.ndarray:
    """Nearest-neighbour upsample a field to dim x dim by integer pixel repeat.

    Repeats each pixel scale = dim // side times in x and y. Requires dim to be
    an integer multiple of the field side (true for the power-of-two grids,
    32..1024). This deliberately fabricates high-resolution structure the field
    does not have: physically wrong, but whether the classifier sees through it
    is itself the question being asked.
    """
    side = image.shape[0]
    if dim < side or dim % side != 0:
        raise ValueError(
            f"expand_field only upsamples: dim ({dim}) must be >= the field side "
            f"({side}) and an integer multiple of it. So dim must be >= the largest "
            f"grid (1024). For a smaller input you need a downsampling transform, "
            f"not expand_field."
        )
    if side == dim:
        return image
    scale = dim // side
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def expand_transform(sample, dim: int = config.MAX_SIDE_LENGTH):
    """Dict form of expand_field, for the paired correction dataset pipeline."""
    sample["image"] = expand_field(sample["image"], dim)
    return sample


def identity(sample, dim=None):
    return sample


class CFDClassifierDataset(Dataset):
    """Single- vs double-precision classification (the deep analog of the SVC).

    One psi field per item: SP -> label 0, DP -> label 1, so each run yields two
    examples. Built on data.py, so it shares the SVC's Pair records, the .npy
    field cache and the stale-path re-rooting. ``.groups`` exposes the run key
    per item so a split can keep a run's SP and DP on the same side -- the same
    leakage guard the SVC enforces with GroupKFold(groups=pair.key).

    Fields keep their native size (32x32 .. 1024x1024). Pass a transform if you
    need a common size for standard batching; otherwise batch same-size fields
    (see group_train_test_split docstring) or use batch_size=1.
    """

    def __init__(
        self,
        pairs: list[Pair] | None = None,
        transform: Callable | None = None,
        converged_only: bool = True,
    ):
        if pairs is None:
            pairs = pairs_from_index()
        self.records: list[tuple[str, int, str]] = []  # (psi_path, label, key)
        for p in pairs:
            if converged_only and not p.both_converged:
                continue
            self.records.append((p.single_psi, 0, p.key))
            self.records.append((p.double_psi, 1, p.key))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        path, label, _key = self.records[index]
        image = load_field(path)  # float64 [y, x], cached; keep the precision signal
        if self.transform is not None:
            image = self.transform(image)
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)
        return image.unsqueeze(0), label  # [1, H, W], int label

    @property
    def groups(self) -> np.ndarray:
        """Run key per item; pass to a group-aware splitter to avoid leakage."""
        return np.array([r[2] for r in self.records])

    @property
    def labels(self) -> np.ndarray:
        return np.array([r[1] for r in self.records], dtype=np.int64)


def group_train_test_split(
    dataset: CFDClassifierDataset, test_size: float = 0.2, seed: int = config.SEED
):
    """Split a classifier dataset by run key.

    A run's SP and DP fields share a key, so grouping on it guarantees they land
    on the same side of the split. Without this the net can memorise per-run
    field structure and the SP/DP signal leaks, inflating accuracy.

    Note: grid size also varies per run, so a train/test Subset mixes sizes.
    Either wrap in a DataLoader with batch_size=1, or add a batch sampler that
    groups items of equal size, or give the dataset a resize transform.
    """
    # Imported lazily so the correction path (which uses split_pairs, not this)
    # does not require scikit-learn -- keeps cfd_resnet.py's deps to pandas only.
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx = np.arange(len(dataset))
    train_idx, test_idx = next(gss.split(idx, dataset.labels, dataset.groups))
    return Subset(dataset, train_idx), Subset(dataset, test_idx)


def cmd_fnc():
    pass


def cmd_spp():
    pass


def argument_parser(argv=None):
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(dest="command", required=True)

    p_expand = sub.add_parser(
        "expand",
        help="Expand each pixel of the image with identical values to match largest dimension (Default: 1024x1024)",
    )
    p_expand.add_argument(
        "-d",
        "--dim",
        type=int,
        default=1024,
        help="Largest square side length of dataset images",
    )
    p_expand.set_defaults(func=expand_transform)

    p_fnc = sub.add_parser(
        "fnc",
        help="Train a fully convolutional network rather than a CNN. (Accepts non consistent dimensions)",
    )
    # Not yet sure what arguments to add to the fnc
    p_fnc.set_defaults(func=cmd_fnc)

    p_spp = sub.add_parser("spp", help="Use Spacial Pyramid Pooling")
    p_spp.set_defaults(func=cmd_spp)

    args = parser.parse_args(argv)

    return args


def create_dataset(func, dim, pairs=None):
    return CFDCorrectionDataset(
        pairs=pairs, transform=transforms.Compose([partial(func, dim=dim), ToTensor()])
    )


def split_pairs(
    pairs, val_frac=0.2, held_out_re=None, held_out_scale=None, seed=config.SEED
):
    if held_out_re is not None:
        val_pairs = [p for p in pairs if p.re == held_out_re]
        train_pairs = [p for p in pairs if p.re != held_out_re]
        return train_pairs, val_pairs
    if held_out_scale is not None:
        val_pairs = [p for p in pairs if p.scale == held_out_scale]
        train_pairs = [p for p in pairs if p.scale != held_out_scale]
        return train_pairs, val_pairs
    rng = np.random.RandomState(seed)
    n = len(pairs)
    n_val = int(round(n * val_frac))
    val_idx = set(rng.choice(n, size=n_val, replace=False).tolist())
    val_pairs = [p for i, p in enumerate(pairs) if i in val_idx]
    train_pairs = [p for i, p in enumerate(pairs) if i not in val_idx]
    return train_pairs, val_pairs


def main(argv=None):
    args = argument_parser(argv)
    dataset = create_dataset(args.func, args.dim)

    for i_batch, (batch_x, batch_y) in enumerate(dataset):
        print(
            i_batch,
            "shape",
            tuple(batch_x.shape),
            "dtype",
            batch_x.dtype,
            "label",
            batch_y,
        )
        if i_batch == 3:
            break


if __name__ == "__main__":
    main()
