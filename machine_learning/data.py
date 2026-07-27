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

    def load(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sp = load_field(self.single_psi)
        dp = load_field(self.double_psi)
        if sp.shape != dp.shape:
            raise ValueError(f"{self.key}: SP {sp.shape} != DP {dp.shape}")
        return sp, dp, dp - sp


def pairs_from_index(df: list[dict[str, object]] | None = None) -> list[Pair]:
    if df is None:
        df = load_index()

    out: list[Pair] = []

    for r in df:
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
                single_error=float(r["single_error"]),
            )
        )

    return out


def prime_cache(pairs: list[Pair] | None = None) -> None:
    if pairs is None:
        pairs = pairs_from_index()
    for i, p in enumerate(pairs, 1):
        _ = load_field(p.single_psi)
        _ = load_field(p.double_psi)
        print(f"    cached [{i:2d}/{len(pairs)}] {p.key}")


if __name__ == "__main__":
    prime_cache()
