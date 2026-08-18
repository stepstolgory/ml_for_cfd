"""Datasets, samplers and splits for the SP->DP correction task.

Holds `CFDCorrectionDataset` (paired fields plus the optional r_sp / zeta planes),
`SizeGroupedBatchSampler` (fields of different sizes cannot be stacked, so batches are
formed within a grid size), and everything that decides which pairs are training and
which are validation.

The split rules are the part worth reading before changing anything:

  * THE SPLIT IS OVER REYNOLDS NUMBERS, NOT SAMPLES. Holding out a Re holds out all of
    its grids. A random split over rows would put the same flow at a different
    resolution on both sides and measure a much easier question.
  * `pick_held_out_re` and `cv_folds_re` draw from the INTERIOR on purpose, so neither
    can measure extrapolation past the sampled range. `--held-out-re-values` is the
    only way to hold out an endpoint.
  * REPRODUCE A PARTITION WITH seed=42, NOT `config.SEED`. `cv_folds_re`'s seed
    argument defaults to `config.SEED = 0`, but the trainer passes `args.seed`, which
    defaults to 42 -- so `config.SEED` has never been used for this. A bare call gets a
    different partition, which is how a local check once disagreed with an ARCHER2 run
    and got blamed on numpy versions. Read the folds off the `[data] all folds:` line.
  * DO NOT make the partition RNG-independent by striding sorted Re. Fold k would take
    indices k, k+5, k+10, so every held-out value keeps both neighbours in training;
    given corr(widest gap, robust) = +0.87 that silently picks the easiest partition.
  * SNAPSHOTS GROUP ON `run_key`. A run's converged row and its snapshots are a few
    thousand Jacobi iterations apart, not independent samples. Splitting on Re is
    group-safe by construction, and the random branch draws on groups rather than rows,
    but the trainer calls `check_split_grouping()` rather than trusting either -- a leak
    here inflates the score for free and nothing in the log would look wrong.
  * `apply_snapshot_policy` keeps VALIDATION CONVERGED-ONLY under `--snapshots train`,
    so the reported score stays the deployment case and stays readable against
    ml_run_log.xlsx. If training with snapshots improves the converged-only score the
    augmentation is real; if it only improves a snapshot-inclusive score it has learned
    an easier task.
"""

from collections import defaultdict
from functools import partial
import argparse
import torch
import numpy as np
from torch.utils.data import Dataset, Sampler, Subset
from typing import Callable, Iterable
import warnings
import config
from data import (
    Pair,
    boundary_plane,
    geometry_features,
    geometry_from_key,
    geometry_key,
    load_field,
    pairs_from_index,
)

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
        want_r_sp: bool = False,
        want_zeta: bool = False,
        want_geom_plane: bool = False,
    ):
        if pairs is None:
            pairs = pairs_from_index()
        if converged_only:
            pairs = [p for p in pairs if p.both_converged]
        self.pairs = pairs
        self.transform = transform
        # Off by default so the emitted keys -- and therefore in_channels -- do not
        # move for any caller that has not asked for the plane. Pair.load_r_sp raises
        # on a rotational pair with no zet dump rather than substituting zeros, so a
        # sweep that cannot support this fails here rather than training on nonsense.
        self.want_r_sp = want_r_sp
        self.want_zeta = want_zeta
        # The Dirichlet boundary ring as a plane -- see data.boundary_plane. Costs no
        # file read: it is built from the pair KEY and the field's shape.
        self.want_geom_plane = want_geom_plane

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        p: Pair = self.pairs[index]
        # All float64; res_arr = dp - sp is computed in float64 (no cancellation).
        sp_arr, dp_arr, res_arr = p.load()
        geom = geometry_from_key(p.key)
        run_params = np.asarray([p.re, p.scale], dtype=np.float32)
        # Convergence state of the SP input, as its own batch keys rather than
        # extra run_params columns: run_params is consumed positionally by
        # derive_params and analyse_checkpoint, so widening
        # it would change their meaning silently. `snapshot` (0 = converged) is
        # carried alongside the error because the two say different things -- see
        # cfd_resnet.derive_params.
        snap_error = float(p.snap_error)

        # Keep the fields in float64: the SP/DP difference and the residual target
        # live at ~1e-7, which float32 cannot hold. Transform each field (expand
        # is linear, so it commutes with the dp - sp difference).
        out = {}
        rp = run_params
        # Keys are named after the QUANTITY, not "image": psi_sp/psi_dp leave room for
        # zeta_sp/zeta_dp alongside them, which "image_sp"/"image_dp" did not. The
        # inner transform dict still uses a generic "image" key -- it handles one
        # field at a time and does not know or care which quantity it is holding.
        fields = (("psi_sp", sp_arr), ("psi_dp", dp_arr), ("residual", res_arr))
        if self.want_r_sp:
            # r_sp = lap(psi_sp) - zet_sp, built at NATIVE resolution in data.py
            # because the exact Dirichlet halo needs the per-pair hole geometry, which
            # lives in the key and never reaches make_input. Routed through the same
            # transform as the other three: a no-op under `fcn`, and under `expand` it
            # upsamples an already-correct r_sp rather than taking a Laplacian of an
            # upsampled field, which is what --laplacian does at cfd_resnet.py:307.
            fields += (("r_sp", p.load_r_sp()),)
        if self.want_zeta:
            zs, zd = p.load_zet()
            fields += (("zeta_sp", zs), ("zeta_dp", zd))
        if self.want_geom_plane:
            # Through the same transform as the fields, for the same reason r_sp is:
            # under `expand` the plane has to be resampled with its field, not built
            # at the padded size where the walls are in the wrong place.
            fields += (
                ("geom_plane", boundary_plane(sp_arr.shape, p.scale, geom)),
            )
        for name, arr in fields:
            sample = {"image": arr, "run_params": run_params}
            if self.transform is not None:
                sample = self.transform(sample)
            out[name] = sample["image"].unsqueeze(0)
            rp = sample["run_params"]

        out["run_params"] = rp
        out["grid_nx"] = p.grid_nx
        out["snap_error"] = torch.tensor(snap_error, dtype=torch.float64)
        out["snapshot"] = p.snapshot
        # Hole geometry, ALWAYS emitted -- five floats, no file read -- so that
        # --geom-params needs no second dataset flag and analyse_checkpoint can read
        # it off any batch. It is a separate key rather than extra `run_params`
        # columns for the reason given above: run_params is consumed POSITIONALLY by
        # derive_params, so widening it would change the meaning of existing
        # checkpoints' conditioning vectors silently. data.geometry_features is the
        # only definition of what these five numbers are.
        out["geom"] = torch.from_numpy(
            geometry_features(p.key, p.grid_nx, p.scale)
        )
        # The geometry LABEL alongside the features, so a per-pair result can say which
        # geometry it came from. Without it transfer_<sweep>.json records grid and Re
        # but not the hole placement, which is readable only while a test sweep is one
        # geometry -- and pooled scoring is the whole point of --datasets.
        out["geom_key"] = geometry_key(p.key)
        return out

    @property
    def grid_sizes(self) -> list[int]:
        """Grid side per item -- what SizeGroupedBatchSampler batches on."""
        return [p.grid_nx for p in self.pairs]

    @property
    def groups(self) -> list[str]:
        """Split identifier per item; a run's snapshots share it with its pair."""
        return [p.group for p in self.pairs]


class SizeGroupedBatchSampler(Sampler):
    """Yield batches whose fields all share a grid size.

    The dataset spans 32x32 to 1024x1024, and tensors of different sizes cannot be
    stacked, so the previous workaround was batch_size=1 (build_loaders in
    cfd_resnet.py). That gave one optimiser step per field -- a few dozen extremely
    noisy steps per epoch, each on a different problem scale, which is why the logged
    loss bounced around instead of descending.

    Grouping by grid size fixes that on whole, physically intact fields. Cropping
    everything to a common size was the other option and is deliberately not the
    default: a crop's four edges carry no boundary condition, and the correction
    target here is a globally-determined mode set by the inlet/outlet BCs, so a crop
    truncates exactly the signal being predicted (see docs/model_fixes_explained.md).

    ``max_batch`` may be an int, or a {grid_side: size} dict -- memory per sample
    scales with field area, so a batch that fits comfortably at 256^2 is 16x heavier
    at 1024^2.
    """

    def __init__(
        self,
        sizes: list[int],
        max_batch: int | dict[int, int] = 8,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = config.SEED,
    ):
        self.groups: dict[int, list[int]] = defaultdict(list)
        for idx, side in enumerate(sizes):
            self.groups[int(side)].append(idx)
        self.max_batch = max_batch
        self.shuffle = shuffle
        self.drop_last = drop_last
        # One long-lived RNG rather than a per-epoch reseed: re-iterating the sampler
        # advances it, so each epoch sees a different order while the whole run stays
        # reproducible from `seed`.
        self._rng = np.random.RandomState(seed)

    def _limit(self, side: int) -> int:
        if isinstance(self.max_batch, dict):
            # Unlisted sizes fall back to the most conservative configured value.
            return max(1, int(self.max_batch.get(side, min(self.max_batch.values()))))
        return max(1, int(self.max_batch))

    def _build(self) -> list[list[int]]:
        batches = []
        for side, idxs in sorted(self.groups.items()):
            idxs = list(idxs)
            if self.shuffle:
                self._rng.shuffle(idxs)
            limit = self._limit(side)
            for i in range(0, len(idxs), limit):
                batch = idxs[i : i + limit]
                if self.drop_last and len(batch) < limit:
                    continue
                batches.append(batch)
        if self.shuffle:
            # Shuffle across grid sizes too, so an epoch does not walk the sizes in
            # order (which would correlate gradient scale with position in the epoch).
            self._rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._build())

    def __len__(self) -> int:
        # Counted arithmetically rather than via _build(): DataLoader calls len() and
        # _build() would advance the shuffle RNG, desynchronising the epoch order.
        total = 0
        for side, idxs in self.groups.items():
            limit = self._limit(side)
            full, remainder = divmod(len(idxs), limit)
            total += full + (1 if remainder and not self.drop_last else 0)
        return total


class Compose(object):
    """Chain sample transforms, left to right.

    A local stand-in for torchvision.transforms.Compose, which is all this module
    ever used torchvision for. Dropping the dependency matters on ARCHER2: the
    torchvision wheel is pinned to an exact torch version, so pip installing it into
    a venv layered over the pytorch module either refuses to resolve or drags in a
    second copy of torch that shadows the module's GPU-enabled build. This class is
    the whole of what was being imported for.
    """

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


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


def create_dataset(
    func, dim, pairs=None, want_r_sp=False, want_zeta=False, want_geom_plane=False
):
    return CFDCorrectionDataset(
        pairs=pairs,
        transform=Compose([partial(func, dim=dim), ToTensor()]),
        want_r_sp=want_r_sp,
        want_zeta=want_zeta,
        want_geom_plane=want_geom_plane,
    )


def _matches(value: float, held: Iterable[float]) -> bool:
    """Membership with a tolerance -- `re` round-trips through CSV text as a float."""
    return any(abs(float(value) - float(h)) < 1e-9 for h in held)


def pick_held_out_re(pairs, n_held_out: int, seed: int = config.SEED) -> list[float]:
    """Choose `n_held_out` Reynolds numbers to reserve for validation.

    Deterministic given `seed`, and drawn from the interior of the sorted Re range so
    validation measures interpolation between trained conditions rather than
    extrapolation past the ends of the sweep (Re = -1 is the irrotational sentinel and
    Re ~ 3.7 is the Jacobi stability limit -- neither is representative).
    """
    res = sorted({float(p.re) for p in pairs})
    interior = res[1:-1] if len(res) > 2 + n_held_out else res
    rng = np.random.RandomState(seed)
    n = min(n_held_out, len(interior))
    return sorted(
        float(x) for x in rng.choice(interior, size=n, replace=False).tolist()
    )


def cv_folds_re(pairs, n_folds: int, seed: int = config.SEED) -> list[list[float]]:
    """Partition the interior Reynolds numbers into `n_folds` DISJOINT validation folds.

    `pick_held_out_re` with different seeds does not give cross-validation -- the draws
    overlap, so the folds are neither disjoint nor exhaustive and averaging over them
    double-counts some conditions while missing others. This walks a shuffled ordering
    round-robin into `n_folds` buckets, which is disjoint, exhaustive over the interior,
    and balanced to within one element.

    Endpoints are excluded for the same reason as in `pick_held_out_re`: Re = -1 is the
    irrotational sentinel and the largest Re sits at the Jacobi stability limit, so
    neither is representative of the interpolation the model is being asked for.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    res = sorted({float(p.re) for p in pairs})
    interior = res[1:-1] if len(res) > 2 else res
    if len(interior) < n_folds:
        raise ValueError(
            f"{len(interior)} interior Re values cannot fill {n_folds} folds"
        )
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(interior))
    folds: list[list[float]] = [[] for _ in range(n_folds)]
    for i, idx in enumerate(order):
        folds[i % n_folds].append(float(interior[idx]))
    return [sorted(f) for f in folds]


def split_pairs(
    pairs, val_frac=0.2, held_out_re=None, held_out_scale=None, seed=config.SEED
):
    """Split runs into train/val.

    Prefer `held_out_re`: a uniform random split measures interpolation (more of what
    was already seen), whereas holding out whole Reynolds numbers measures the thing
    actually being claimed -- generalisation to unseen flow conditions. It also removes
    the val-loss thrashing seen in the 60-epoch run, where the score depended largely
    on which grid sizes happened to land in val.

    `held_out_re` and `held_out_scale` accept a single value or a list.
    """
    if held_out_re is not None:
        held = [held_out_re] if np.isscalar(held_out_re) else list(held_out_re)
        val_pairs = [p for p in pairs if _matches(p.re, held)]
        train_pairs = [p for p in pairs if not _matches(p.re, held)]
        return train_pairs, val_pairs
    if held_out_scale is not None:
        held = [held_out_scale] if np.isscalar(held_out_scale) else list(held_out_scale)
        val_pairs = [p for p in pairs if _matches(p.scale, held)]
        train_pairs = [p for p in pairs if not _matches(p.scale, held)]
        return train_pairs, val_pairs
    rng = np.random.RandomState(seed)
    # Draw on GROUPS, not rows. With snapshots present a row-wise draw would put a
    # run's converged field in train and its snapshot 4 in val -- fields a few
    # thousand Jacobi iterations apart, i.e. near-duplicates across the split.
    # held_out_re/held_out_scale are group-safe by construction (a run's snapshots
    # inherit its re and scale); only this branch could leak.
    groups = sorted({p.group for p in pairs})
    n_val = int(round(len(groups) * val_frac))
    held = set(
        np.asarray(groups)[rng.choice(len(groups), size=n_val, replace=False)].tolist()
    )
    val_pairs = [p for p in pairs if p.group in held]
    train_pairs = [p for p in pairs if p.group not in held]
    return train_pairs, val_pairs


# --------------------------------------------------------------------------------
# Convergence snapshots
# --------------------------------------------------------------------------------


def apply_snapshot_policy(train_pairs, val_pairs, policy: str = "train"):
    """Decide where partially converged SP fields are allowed.

    ``policy``:
      none   drop them entirely -- reproduces every result predating the dump.
      train  augment training, validate on converged pairs only. THE DEFAULT, and
             the only setting that gives a comparable number: it keeps the reported
             score on the deployment case (correct a *converged* SP field), so it
             can be read against ml_run_log.xlsx and against the leave-one-out
             plateau on the same folds. If training with snapshots improves this
             score, the augmentation is real.
      both   also validate on snapshots. Measures a DIFFERENT and easier task --
             an early snapshot's correction is ~6 orders of magnitude larger than a
             converged one's, so the relative error is trivially smaller. Useful
             for reading the conditioning input, never for a headline.
    """
    if policy not in ("none", "train", "both"):
        raise ValueError(f"snapshot policy must be none|train|both, got {policy!r}")
    if policy == "none":
        return (
            [p for p in train_pairs if not p.is_snapshot],
            [p for p in val_pairs if not p.is_snapshot],
        )
    if policy == "train":
        return train_pairs, [p for p in val_pairs if not p.is_snapshot]
    return train_pairs, val_pairs


def check_split_grouping(train_pairs, val_pairs) -> None:
    """Raise if any run has fields on both sides of the split.

    Cheap, and it fires on the failure that would otherwise be invisible: a
    snapshot leaking into validation inflates the score for free and nothing in the
    logs would look wrong. Called by the trainer rather than trusted -- the split
    is on Reynolds number and snapshots do inherit their run's Re, so this SHOULD
    always pass, which is exactly why it is worth asserting rather than assuming.
    """
    leaked = {p.group for p in train_pairs} & {p.group for p in val_pairs}
    if leaked:
        raise SystemExit(
            f"[data] SPLIT LEAK: {len(leaked)} run(s) have fields in both train "
            f"and val: {sorted(leaked)[:5]}"
        )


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
