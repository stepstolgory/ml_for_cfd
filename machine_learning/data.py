"""
# Script for loading and caching the data for machine learning
"""

from __future__ import annotations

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


def prime_cache(pairs: list[Pair] | None = None, include_snapshots: bool = True) -> None:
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
