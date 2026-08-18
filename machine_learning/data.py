"""Loading and caching the matched SP/DP pairs for the correction model.

Reads a sweep's `dataset_index.csv` into `Pair` records and caches each field as
`.npy` so the raw `.dat` text is parsed once. `config.DATASET_NAME` (or the
`CFD_DATASET` environment variable) selects the sweep.

Three things here are load-bearing and easy to undo by accident:

  * `pairs_from_index()` EXCLUDES snapshots unless asked (`include_snapshots=True`).
    Every consumer filters on `both_converged`, which a snapshot row also satisfies --
    its run did converge, the field was just written on the way there. Returning them
    by default would silently add samples to every diagnostic in the project.
  * `load_test_pairs()` reads a sweep OTHER than the training one, scoping the path
    re-rooting with `_dataset_dir` rather than moving `config`. Without that scope a
    second sweep's index rows resolve against the TRAINING sweep's files -- silently,
    since every sweep shares the `re_*/…/psi_*.dat` layout, and flatteringly.
    `diagnostics/tests/test_final.py` asserts it.
  * `geometry_from_key()` guards on a token being ABSENT, never on a value being zero.

The halo reconstruction and the 5-point stencil live here too, so `r_sp` is built
against the exact Dirichlet boundary rather than replicate padding; `poisson_check.py`
and three other diagnostics import them rather than carrying their own copies.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from dataclasses import dataclass

import numpy as np
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from plotter import load_psi

import config


def load_index(index_csv: str | None = None) -> list[dict[str, object]]:
    """Load dataset_index.csv and tidy types.

    Resolved at call time rather than bound as a default argument, so
    config.set_dataset() still takes effect after this module has been imported.

    This is a pandas-free replacement for:

        pd.read_csv(index_csv, comment="#")

    It returns a list of row dictionaries rather than a pandas DataFrame.
    The fields used elsewhere in this module are preserved with the same
    effective types/values as before.
    """
    if index_csv is None:
        index_csv = config.INDEX_CSV

    rows: list[dict[str, object]] = []

    with open(index_csv, newline="") as f:
        # Match pandas' comment="#" behaviour closely enough for this use case:
        # anything after "#" on a line is ignored.
        cleaned_lines = []
        for line in f:
            line = line.split("#", 1)[0]
            if line.strip():
                cleaned_lines.append(line)

    reader = csv.DictReader(cleaned_lines)

    for row in reader:
        # Match:
        # df[col] = df[col].astype(str).str.strip().str.upper().eq("T")
        for col in ("single_converged", "double_converged"):
            row[col] = str(row[col]).strip().upper() == "T"

        row["both_converged"] = bool(row["single_converged"]) and bool(
            row["double_converged"]
        )

        # Match:
        # df["log2_scale"] = np.log2(df["scale"].to_numpy(dtype=float))
        row["log2_scale"] = float(np.log2(float(row["scale"])))

        # Columns added 2026-07-30 with the zeta/snapshot dump. Defaulted rather
        # than required so every index CSV written before that date still loads:
        # snapshot 0 with no vorticity file is exactly what those sweeps contain.
        row.setdefault("snapshot", "0")
        row.setdefault("run_key", row["key"])
        row.setdefault("snap_iter", "-1")
        row.setdefault("snap_error", "")
        row.setdefault("single_zet", "")
        row.setdefault("double_zet", "")

        rows.append(row)

    return rows


@contextlib.contextmanager
def _dataset_dir(path: str):
    """Point config.DATASET_DIR at `path` for the duration of the block.

    Needed because _reroot() rebuilds every stored psi path under
    config.DATASET_DIR, and it does so EAGERLY, at Pair construction inside
    pairs_from_index. Reading a second sweep's index without this reads that
    sweep's index rows but re-roots them onto the TRAINING sweep's files -- and
    since every sweep shares the re_<re>/<single|double>/psi_<n>.dat layout, a
    same-named file usually exists, so it silently loads the wrong fields instead
    of raising. A transfer test that quietly scores the training data is the worst
    possible failure here, because it looks like success.
    """
    saved = config.DATASET_DIR
    config.DATASET_DIR = path
    try:
        yield
    finally:
        config.DATASET_DIR = saved


def load_test_pairs(name: str, include_snapshots: bool = False) -> list[Pair]:
    """Pairs from a sweep OTHER than the training one, without moving config.

    config.DATASET_NAME/INDEX_CSV are left alone -- only the path re-rooting is
    redirected, and only while the Pair records are built.

    `include_snapshots` defaults False for the same reason as in pairs_from_index:
    a transfer sweep is scored on converged pairs. Multi-sweep TRAINING
    (pairs_from_datasets) is the caller that needs it True.
    """
    root = os.path.join(config.DATA_DIR, "datasets", name)
    index = os.path.join(root, "dataset_index.csv")
    if not os.path.exists(index):
        raise SystemExit(
            f"[test] no dataset_index.csv for {name!r} at {index}. Run "
            f"`python scripts/dataset.py index <sweep>/inputs.dat` first."
        )
    with _dataset_dir(root):
        return pairs_from_index(
            df=load_index(index), include_snapshots=include_snapshots
        )


def pairs_from_datasets(
    names: list[str], include_snapshots: bool = False
) -> list[Pair]:
    """Pairs pooled across SEVERAL sweeps -- the multi-geometry training set.

    Each sweep is read under its own `_dataset_dir` scope, so its rows re-root onto
    its own files; the Pair records then carry absolute paths and can be mixed
    freely afterwards. Doing it any other way is the failure `_dataset_dir` exists
    to prevent: every sweep shares the re_<re>/<single|double>/psi_<n>.dat layout,
    so a mis-rooted path usually EXISTS and silently loads the wrong field.

    Pair keys carry the hole geometry (`geometry_from_key`), so pooling sweeps is
    how a training set gets more than one geometry in it -- there is no
    multi-geometry sweep, and building one by copying files would duplicate several
    GB per combination.

    Keys are checked for collisions across sweeps rather than assumed unique: two
    sweeps that share a geometry AND a resolution (dataset_snap3 and
    dataset_spdpconv, whose converged SP halves are bit-identical) would otherwise
    contribute the same configuration twice and weight it double.
    """
    out: list[Pair] = []
    seen: dict[str, str] = {}
    for name in names:
        got = load_test_pairs(name, include_snapshots=include_snapshots)
        dupes = [p.key for p in got if p.key in seen]
        if dupes:
            raise SystemExit(
                f"[data] {name} repeats {len(dupes)} key(s) already contributed by "
                f"{seen[dupes[0]]}, e.g. {dupes[0]}. Pooling them would train on the "
                f"same configuration twice; drop one of the two sweeps."
            )
        seen.update({p.key: name for p in got})
        out += got
    return out


def select_pairs(
    pairs: list[Pair],
    min_side: int | None = None,
    max_side: int | None = None,
    re_values: list[float] | None = None,
    scales: list[int] | None = None,
    grids: list[int] | None = None,
) -> list[Pair]:
    """Filter a pair list by grid range and explicit condition lists.

    Shared by cfd_resnet.main() and analyse_checkpoint.py so the two cannot drift
    into selecting different test sets from the same flags.

    Every requested value is checked against what THIS list actually holds, and a
    miss aborts. Validating against the training sweep instead would be backwards:
    a transfer sweep is chosen precisely because it carries conditions the training
    set does not.
    """
    out = list(pairs)
    if min_side is not None:
        out = [p for p in out if p.grid_nx >= min_side]
    if max_side is not None:
        out = [p for p in out if p.grid_nx <= max_side]

    def _pick(sel, key, label, close=False):
        nonlocal out
        if not sel:
            return
        have = sorted({key(p) for p in out})
        missing = [
            v
            for v in sel
            if not any((abs(v - h) < 1e-9) if close else (v == h) for h in have)
        ]
        if missing:
            raise SystemExit(
                f"[test] --test-{label} {missing} not present in the test sweep "
                f"after the grid filters. Available: {have}"
            )
        out = [
            p
            for p in out
            if any(
                (abs(key(p) - v) < 1e-9) if close else (key(p) == v) for v in sel
            )
        ]

    # any(), not a bare generator: `if (x for x in xs)` is a generator OBJECT, which
    # is always truthy, so the filter silently keeps everything.
    _pick(re_values and [float(v) for v in re_values], lambda p: float(p.re), "re-values", close=True)
    _pick(scales and [int(v) for v in scales], lambda p: int(p.scale), "scales")
    _pick(grids and [int(v) for v in grids], lambda p: int(p.grid_nx), "grids")
    return out


def _reroot(psi_path: str) -> str:
    """Re-root a stored psi path under config.DATASET_DIR.

    Index CSVs store absolute paths, which go stale if the dataset moves (e.g.
    the 2026-07-06 repo reorg). The last three components
    (re_<re>/<single|double>/psi_<n>.dat) are stable, so rebuild from those.
    """
    tail = "/".join(psi_path.replace("\\", "/").split("/")[-3:])
    return os.path.join(config.DATASET_DIR, tail)


def _reroot_optional(psi_path: object) -> str:
    """_reroot for a column that is legitimately empty (the zet dumps)."""
    text = str(psi_path or "").strip()
    return _reroot(text) if text else ""


def _cache_path(psi_path: str) -> str:
    tag = hashlib.md5(os.path.abspath(psi_path).encode()).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(psi_path))[0]
    return os.path.join(config.CACHE_DIR, f"{base}_{tag}.npy")


def load_field(psi_path: str) -> np.ndarray:
    """Load a psi field as a float64 [y, x] array, caching the parse to .npy"""
    cache = _cache_path(psi_path)
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(
        psi_path
    ):  # If the cached file is newer then load it
        return np.load(cache)
    field = load_psi(psi_path).astype(np.float64)
    np.save(cache, field)
    return field


# The geometry tokens every pair key carries. This is a contract with the key
# BUILDER at scripts/dataset.py:124 -- the two have to change together and nothing
# enforces that mechanically, which is the shape of drift docs/HISTORY.md records
# six of. v_infill is deliberately not here: dataset.py only emits its token when it
# differs from the default, so it is optional by construction (OPTIONAL_KEY_COLUMNS).
REQUIRED_GEOMETRY = ("rw", "rl", "bw", "bl")


def geometry_from_key(key: str) -> dict[str, float]:
    """The hole geometry encoded in a pair key, e.g. nr32_s1_re-1_rw5_rl15_bw5_bl10.

    Returns r_width, r_loc, b_width and b_loc as ints -- they index the boundary ring
    in psi_halo, and floats cannot subscript -- plus v_infill as a float, defaulted to
    1.0 when the key carries no `vi` token.

    Absence is signalled by a token being MISSING, never by a zero value -- the guard
    is on the token, and stays that way because conflating "absent" with "zero" is how
    a parser starts inventing defaults.

    It is NOT, however, because width 0 is a geometry worth supporting. This docstring
    used to say a zero-width hole was what "remove a hole" means for the Level 3
    transfer test. Measured false 2026-08-06 (diagnostics/geometry_span.py): the
    solver's boundary condition cannot express one hole, and `-wbbase 0` silently
    produced a ONE-CELL hole carrying the full flux -- bit-identical to
    `-wbbase 1 -bbase 9`. The solver now refuses widths < 1, so no sweep can contain
    bw0 and this parser will never see one. Transfer sweeps MOVE the holes instead.
    """
    geometry: dict[str, float] = {}
    for col in key.split("_"):
        for prefix in (*REQUIRED_GEOMETRY, "vi"):
            if col.startswith(prefix):
                text = col[len(prefix) :]
                geometry[prefix] = float(text) if prefix == "vi" else int(text)
                break

    missing = [p for p in REQUIRED_GEOMETRY if p not in geometry]
    if missing:
        raise ValueError(
            f"{key}: missing geometry token(s) {missing}; "
            f"expected each of {REQUIRED_GEOMETRY}"
        )

    # After the guard, so a default can never stand in for an absent required token.
    geometry.setdefault("vi", 1.0)
    return geometry


def psi_halo(field: np.ndarray, scale: int, geom: dict[str, float]) -> np.ndarray:
    """Re-attach the Dirichlet boundary ring that the solver applied but did not write.

    psi_<n>.dat stores only the interior 1:m,1:n, so lap(psi) at the first ring needs
    the boundary values back. They are deterministic -- boundarypsi
    (F-MPI/boundary_mpi.f90) builds them from integer geometry times v_infill -- so
    they are reconstructed exactly here rather than approximated.

    Mirrors boundarypsi: flux = v_infill*wr is carried along the floor past the inlet
    and up the right wall below the outlet, with linear ramps across each hole.
    Everything else is zero, as the arrays are zeroed at allocation.

    `field` is [y, x] with y increasing upward (load_psi's convention, matching the
    solver's j index), so row 0 of the padded array is the j=0 floor. Getting that
    upside down produces a field that still looks plausible, which is why it is
    stated here rather than left to the reader.

    Returns an (n+2, m+2) array with the interior at [1:-1, 1:-1].
    """
    n, m = field.shape
    b, h = geom["bl"] * scale, geom["rl"] * scale
    wr, wb = geom["rw"] * scale, geom["bw"] * scale
    flux = geom["vi"] * wr
    # slope_b is computed only where it is used. A hole of width 0 means "no hole"
    # (the Level 3 transfer geometry, which geometry_from_key deliberately accepts),
    # and there the ramp loop below is empty -- so the divide is not merely unsafe,
    # it is unnecessary. wr = 0 needs no such care: it makes flux 0 and its own loop
    # empty, with nothing dividing by it.
    slope_r = geom["vi"]
    slope_b = geom["vi"] * wr / wb if wb else 0.0

    out = np.zeros((n + 2, m + 2), dtype=np.float64)
    out[1:-1, 1:-1] = field

    # Floor, j = 0. Fortran i runs 1..m -> padded column index i.
    for i in range(b + 1, b + wb):
        out[0, i] = slope_b * (i - b)
    out[0, b + wb : m + 1] = flux

    # Right wall, i = m+1.
    out[1 : h + 1, m + 1] = flux
    for j in range(h + 1, h + wr):
        out[j, m + 1] = slope_r * (h + wr - j)
    return out


def geometry_key(key: str) -> str:
    """Canonical geometry label for a pair key: `rw5_rl15_bw5_bl10` (+`_vi2`).

    The identity a multi-geometry split holds out, and what the trainer counts to
    decide whether an experiment is actually multi-geometry. Built from the parsed
    tokens rather than sliced out of the key so it is not a second, silently
    diverging parser -- `geometry_from_key` stays the only thing that reads the
    contract with scripts/dataset.py.

    v_infill is included because it changes the boundary condition, i.e. the flow
    the network sees: dataset_vinfill2 has the same holes as dataset_snap3 but
    twice the inflow, and calling those one geometry would make a pooled training
    set look more diverse than it is.
    """
    g = geometry_from_key(key)
    label = f"rw{int(g['rw'])}_rl{int(g['rl'])}_bw{int(g['bw'])}_bl{int(g['bl'])}"
    return label if g["vi"] == 1.0 else f"{label}_vi{g['vi']:g}"


def geometry_features(key: str, grid_nx: int, scale: int) -> np.ndarray:
    """The 5 geometry conditioning features for one pair: rw, rl, bw, bl, v_infill.

    THE single definition. The dataset emits it per sample and cfd_resnet builds the
    standardising statistics from it over the training split; if those two ever
    computed it differently the model would be standardised against a distribution
    it is not fed, and nothing in the log would look wrong. That failure has happened
    on this project before with log2(scale) vs log2(grid) -- see derive_params.

    NORMALISED BY THE BOX, not left in cells. rw/rl/bw/bl are counts at the base
    resolution, and the base is grid_nx/scale: 32 on most sweeps but 24 on
    dataset_mbase24, where `bl=10` is a different physical position from the same
    token at base 32. Fractions of the wall are the thing that transfers, and they
    match the normalised coordinate planes make_input already builds.

    v_infill is passed through unnormalised -- it is already O(1) and is a speed, not
    a length.
    """
    g = geometry_from_key(key)
    base = max(float(grid_nx) / max(float(scale), 1.0), 1.0)
    return np.array(
        [g["rw"] / base, g["rl"] / base, g["bw"] / base, g["bl"] / base, g["vi"]],
        dtype=np.float64,
    )


def boundary_plane(shape: tuple[int, int], scale: int, geom: dict[str, float]):
    """The geometry as an input PLANE: the Dirichlet psi boundary, folded inward.

    Why a plane and not four numbers. The oracle decomposition says the head that
    fails on a new geometry is the SHAPE head, not the amplitude head (`geomfar`
    1.0114 -> 1.0152 with a perfect amplitude, but -> 0.5718 with a perfect shape;
    docs/HANDOFF.md). A scalar tiled as a constant plane is a global code the network
    must associate with a spatial layout, which is what conditioning an AMPLITUDE on
    is good for. A fully-convolutional shape head instead wants the geometry where
    it is: then a hole moved along the wall is the same pattern at a different
    offset, which convolution handles by construction rather than by memorising.

    What it contains. `psi_halo` reconstructs the exact ring the solver applied --
    flux carried along the floor past the inlet and up the right wall below the
    outlet, with a linear ramp across each hole. That ring IS the geometry: the
    positions where it steps are the hole edges. Here it is built on a zero field
    (the ring does not depend on the interior at all) and folded onto the border
    cells of an otherwise-zero plane, so it lines up with the field it accompanies.

    Normalised by the flux, so the plane spans [0, 1] at every grid and every
    v_infill. That deliberately drops the magnitude -- flux = vi*rw*scale, which
    scales with resolution and would otherwise reach 160 -- and leaves position,
    which is what this channel is for. The magnitudes are what --geom-params carries.
    """
    n, m = shape
    ring = psi_halo(np.zeros((n, m), dtype=np.float64), scale, geom)
    flux = geom["vi"] * geom["rw"] * scale
    plane = np.zeros((n, m), dtype=np.float64)
    # Fold the ring inward: the floor row of the halo onto row 0, the right-wall
    # column onto the last column. Row 0 is j=0, the floor -- psi_halo's docstring
    # is explicit that getting this upside down still looks plausible.
    plane[0, :] = ring[0, 1:-1]
    plane[:, -1] = np.maximum(plane[:, -1], ring[1:-1, -1])
    return plane / flux if flux else plane


def lap5(padded: np.ndarray) -> np.ndarray:
    """5-point Laplacian on the interior of a haloed array, h = 1 (solver units).

    The stencil the solver's Jacobi step relaxes. There is no 1/h^2 factor because
    the solver has none: it iterates psi = 0.25*(4-neighbour sum - zet), so at the
    fixed point lap(psi) = zet in these units and r_sp = lap(psi) - zet is directly
    comparable with the vorticity field as dumped.

    Takes the (n+2, m+2) output of psi_halo and returns the (n, m) interior, so the
    result lines up cell-for-cell with zet_<run>.dat, which the solver writes on the
    interior only.
    """
    return (
        padded[2:, 1:-1]
        + padded[:-2, 1:-1]
        + padded[1:-1, 2:]
        + padded[1:-1, :-2]
        - 4.0 * padded[1:-1, 1:-1]
    )


@dataclass
class Pair:
    key: str
    re: float
    scale: int
    grid_nx: int
    grid_ny: int
    both_converged: bool
    single_psi: str
    double_psi: str
    single_time: float
    double_time: float
    single_error: float = float("nan")
    # --- convergence snapshots and the vorticity dump (2026-07-30) ------------
    # snapshot 0 is the converged pair, which is what every result in
    # ml_run_log.xlsx was measured on. Snapshots are partially converged SP
    # fields paired with the same converged DP field, so `load()` needs no
    # special case -- but they are NOT the same problem (the correction stops
    # being residual-dominated), which is what snap_error is for.
    snapshot: int = 0
    run_key: str = ""
    snap_iter: int = -1
    snap_error: float = float("nan")
    single_zet: str = ""
    double_zet: str = ""

    @property
    def is_snapshot(self) -> bool:
        return self.snapshot > 0

    @property
    def group(self) -> str:
        """Split identifier: a run's converged row and its snapshots share it."""
        return self.run_key or self.key

    def load(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sp = load_field(self.single_psi)
        dp = load_field(self.double_psi)
        if sp.shape != dp.shape:
            raise ValueError(f"{self.key}: SP {sp.shape} != DP {dp.shape}")
        return sp, dp, dp - sp

    def load_zet(self) -> tuple[np.ndarray, np.ndarray]:
        """The matched vorticity fields, for r_sp = lap(psi_sp) - zet_sp.

        Raises rather than returning zeros when they are absent: on irrotational
        runs zet IS identically zero, so a silent zero would make an unavailable
        field indistinguishable from a physically zero one -- and that difference
        is the whole reason the dump was added.
        """
        if not (self.single_zet and self.double_zet):
            raise FileNotFoundError(
                f"{self.key}: no vorticity dump (single_zet={self.single_zet!r} "
                f"double_zet={self.double_zet!r}). Sweeps before 2026-07-30 have "
                f"none, and irrotational runs never write one."
            )
        sp = load_field(self.single_zet)
        dp = load_field(self.double_zet)
        if sp.shape != dp.shape:
            raise ValueError(f"{self.key}: zet SP {sp.shape} != DP {dp.shape}")
        return sp, dp

    def load_r_sp(self) -> np.ndarray:
        """The SP field's PDE residual, r_sp = lap(psi_sp) - zet_sp.

        This is the source term of the Poisson problem whose solution is the
        correction: the solver's fixed point is lap(psi) = zet, so r_sp measures how
        far the single-precision field is from solving its own equation, and the
        identity lap(c) = (zet_dp - zet_sp) - r_sp makes it the half of that source
        computable at inference.

        zet is taken as zeros ONLY when re < 0, where the flow is irrotational, zet is
        identically zero by construction, and the solver therefore writes no file --
        the same branch poisson_check.py takes. Everywhere else load_zet() raises
        rather than substituting zeros; see its docstring, and note that a sweep
        predating the 2026-07-30 dump will raise here for every rotational pair, which
        is the intended way to find out that the sweep cannot support --r-sp.
        """
        psi_sp = load_field(self.single_psi)
        lap = lap5(psi_halo(psi_sp, self.scale, geometry_from_key(self.key)))
        if self.re < 0:
            return lap
        zet_sp, _ = self.load_zet()
        if zet_sp.shape != lap.shape:
            raise ValueError(
                f"{self.key}: zet {zet_sp.shape} != psi {lap.shape}. The solver "
                f"writes both on the interior only, so they cannot legitimately differ."
            )
        return lap - zet_sp


def _opt_float(value: object) -> float:
    text = str(value).strip()
    return float(text) if text and text.lower() not in ("nan", "none") else float("nan")


def pairs_from_index(
    df: list[dict[str, object]] | None = None,
    include_snapshots: bool = False,
) -> list[Pair]:
    """Load the index as Pair records.

    Snapshots are EXCLUDED by default, and that default is deliberate. Every
    caller in this repo filters on `both_converged`, which a snapshot row also
    satisfies (its run did converge -- the field was just written on the way
    there). Returning them by default would silently add samples to
    poisson_check.py, amp_bound.py, dp_quality.py, the SVC and every other
    diagnostic, changing published numbers with no edit to those files. The
    augmentation has to be asked for.
    """
    if df is None:
        df = load_index()

    out: list[Pair] = []

    for r in df:
        snapshot = int(float(r["snapshot"]))
        if snapshot and not include_snapshots:
            continue
        out.append(
            Pair(
                key=r["key"],
                re=float(r["re"]),
                scale=int(r["scale"]),
                grid_nx=int(r["grid_nx"]),
                grid_ny=int(r["grid_ny"]),
                both_converged=bool(r["both_converged"]),
                single_psi=_reroot(r["single_psi"]),
                double_psi=_reroot(r["double_psi"]),
                single_time=float(r["single_time"]),
                double_time=float(r["double_time"]),
                single_error=_opt_float(r["single_error"]),
                snapshot=snapshot,
                run_key=str(r["run_key"]),
                snap_iter=int(float(r["snap_iter"] or -1)),
                snap_error=_opt_float(r["snap_error"]),
                single_zet=_reroot_optional(r["single_zet"]),
                double_zet=_reroot_optional(r["double_zet"]),
            )
        )

    return out


def prime_cache(
    pairs: list[Pair] | None = None, include_snapshots: bool = True
) -> None:
    """Parse every field once so training does not pay the text-parse cost.

    Defaults to including snapshots -- unlike pairs_from_index, where the default
    exists to keep them out of published numbers. Here the only cost of caching a
    field nothing reads is disk, and the alternative is a first epoch that
    re-parses 4x as much text as it looks like it should.
    """
    if pairs is None:
        pairs = pairs_from_index(include_snapshots=include_snapshots)
    for i, p in enumerate(pairs, 1):
        _ = load_field(p.single_psi)
        _ = load_field(p.double_psi)
        for zet in (p.single_zet, p.double_zet):
            if zet:
                _ = load_field(zet)
        print(f"    cached [{i:3d}/{len(pairs)}] {p.key}")


if __name__ == "__main__":
    prime_cache()
