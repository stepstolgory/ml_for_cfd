#!/usr/bin/env python3
"""
Curate the matched single-/double-precision dataset from CFD runs.

The ML task is to map a single-precision (SP) CFD result to its double-precision
(DP) counterpart, so the dataset must consist of *matched pairs*: an SP run and a
DP run of the **same discrete problem** (same grid scale, Reynolds number, hole
geometry and number of ranks), differing only in floating-point precision.

This tool reads the run metadata file (``inputs.dat``) and the directory tree of
``psi_<run>.dat`` field files, pairs SP and DP runs automatically by their
configuration, and provides three subcommands:

  index   write dataset_index.csv: one row per matched pair, with the file
          paths and the run conditions of both precisions. Reports any run that
          could not be paired.
  diff    compute the SP-minus-DP difference field for every matched pair
          (reusing calc_diffs) and record it in the index.
  qc      validate the runs: missing files, NaN/Inf (single precision can
          overflow!), grid-shape mismatch within a pair, duplicate run numbers,
          and — if the metadata records it — runs that did not converge.

Pairing key (precision-independent): n_ranks, scale, re, r_width, r_loc,
b_width, b_loc. Runs that share this key but differ in precision form a pair.

Examples:
  python dataset.py index mpi_scale_results/inputs.dat
  python dataset.py diff  mpi_scale_results/inputs.dat -o mpi_scale_results/diffs
  python dataset.py qc    mpi_scale_results/inputs.dat
"""
from __future__ import annotations

import argparse
import glob
import os
import re as _re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from plotter import load_psi
from calc_diffs import write_diff

SINGLE, DOUBLE = 32, 64

# Columns that, together, identify one discrete problem independent of precision.
KEY_COLUMNS = ("n_ranks", "scale", "re", "r_width", "r_loc", "b_width", "b_loc")


# --------------------------------------------------------------------------- #
# Loading and indexing
# --------------------------------------------------------------------------- #

def load_metadata(path: str) -> pd.DataFrame:
    """Load an inputs.dat run-metadata table, coercing numeric columns."""
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"run_number", "precision"} | set(KEY_COLUMNS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s) {sorted(missing)}; "
                         f"found {list(df.columns)}.")
    for col in df.columns:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().any():        # keep genuinely non-numeric columns as-is
            df[col] = coerced
    return df


def config_key(row: pd.Series) -> str:
    """A short, precision-independent identifier for one run's configuration."""
    return (f"nr{int(row['n_ranks'])}_s{int(row['scale'])}_re{row['re']:g}"
            f"_rw{int(row['r_width'])}_rl{int(row['r_loc'])}"
            f"_bw{int(row['b_width'])}_bl{int(row['b_loc'])}")


def find_psi_files(runs_root: str) -> Dict[int, str]:
    """Map run number -> psi file path by searching runs_root recursively."""
    mapping: Dict[int, str] = {}
    duplicates: Dict[int, List[str]] = {}
    for path in glob.glob(os.path.join(runs_root, "**", "psi_*.dat"), recursive=True):
        m = _re.search(r"psi_(\d+)\.dat$", os.path.basename(path))
        if not m:
            continue
        nrun = int(m.group(1))
        if nrun in mapping:
            duplicates.setdefault(nrun, [mapping[nrun]]).append(path)
        else:
            mapping[nrun] = path
    for nrun, paths in duplicates.items():
        print(f"  WARNING: run {nrun} has multiple psi files; using the first:\n"
              + "\n".join(f"    {p}" for p in paths))
    return mapping


def psi_shape(path: str) -> tuple[int, int]:
    """Return (nx, ny) of a psi file cheaply, without loading the whole grid."""
    nx = ny = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if nx == 0:
                nx = len([c for c in line.split(",") if c != ""])
            ny += 1
    return nx, ny


def build_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    """
    Pair single and double runs by configuration.

    Returns (pairs, warnings) where pairs has one row per matched configuration.
    If a configuration has several runs at the same precision (e.g. a re-run),
    the highest run number wins and a warning is recorded.
    """
    df = df.copy()
    df["key"] = df.apply(config_key, axis=1)
    warnings: List[str] = []
    rows = []

    for key, grp in df.groupby("key", sort=False):
        by_prec = {}
        for prec in (SINGLE, DOUBLE):
            sub = grp[grp["precision"] == prec]
            if len(sub) > 1:
                sub = sub.sort_values("run_number")
                warnings.append(f"{key}: {len(sub)} {prec}-bit runs "
                                f"{list(sub['run_number'])}; using latest "
                                f"{int(sub['run_number'].iloc[-1])}")
            by_prec[prec] = sub.iloc[-1] if len(sub) else None

        if by_prec[SINGLE] is None or by_prec[DOUBLE] is None:
            have = "single" if by_prec[SINGLE] is not None else "double"
            warnings.append(f"{key}: unpaired (only {have} present)")
            continue

        s, d = by_prec[SINGLE], by_prec[DOUBLE]
        row = {"key": key, "scale": int(s["scale"]), "re": float(s["re"]),
               "n_ranks": int(s["n_ranks"]),
               "single_run": int(s["run_number"]),
               "double_run": int(d["run_number"]),
               "single_iters": int(s["numiter"]) if "numiter" in s else None,
               "double_iters": int(d["numiter"]) if "numiter" in d else None,
               "single_time": float(s["time"]) if "time" in s else None,
               "double_time": float(d["time"]) if "time" in d else None}
        for opt in ("error", "converged"):     # picked up if the solver records them
            if opt in s.index:
                row[f"single_{opt}"] = s[opt]
                row[f"double_{opt}"] = d[opt]
        rows.append(row)

    pairs = pd.DataFrame(rows).sort_values(["re", "scale"]).reset_index(drop=True)
    return pairs, warnings


def attach_paths(pairs: pd.DataFrame, psi_map: Dict[int, str]) -> pd.DataFrame:
    """Add single_psi / double_psi paths and grid size to the pairs table."""
    pairs = pairs.copy()
    pairs["single_psi"] = pairs["single_run"].map(psi_map)
    pairs["double_psi"] = pairs["double_run"].map(psi_map)
    nx, ny = [], []
    for p in pairs["double_psi"]:
        if isinstance(p, str) and os.path.exists(p):
            gx, gy = psi_shape(p)
        else:
            gx = gy = -1
        nx.append(gx)
        ny.append(gy)
    pairs.insert(pairs.columns.get_loc("scale") + 1, "grid_nx", nx)
    pairs.insert(pairs.columns.get_loc("grid_nx") + 1, "grid_ny", ny)
    return pairs


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #

def _index(df, runs_root) -> pd.DataFrame:
    psi_map = find_psi_files(runs_root)
    pairs, warnings = build_pairs(df)
    pairs = attach_paths(pairs, psi_map)
    for w in warnings:
        print(f"  note: {w}")
    return pairs


def cmd_index(args) -> None:
    df = load_metadata(args.inputs)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root)
    out = args.out or os.path.join(runs_root, "dataset_index.csv")
    _write_index(pairs, out)
    print(f"\n{len(pairs)} matched pair(s); wrote {out}")


def cmd_diff(args) -> None:
    df = load_metadata(args.inputs)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root)

    outdir = args.outdir or os.path.join(runs_root, "diffs")
    os.makedirs(outdir, exist_ok=True)
    diff_paths = []
    for _, row in pairs.iterrows():
        sp, dp = row["single_psi"], row["double_psi"]
        if not (isinstance(sp, str) and isinstance(dp, str)
                and os.path.exists(sp) and os.path.exists(dp)):
            print(f"  skip {row['key']}: missing psi file(s)")
            diff_paths.append(None)
            continue
        out = os.path.join(outdir, f"diff_{row['key']}.dat")
        write_diff(sp, dp, out=out)
        diff_paths.append(out)
        print(f"  wrote {out}")
    pairs["diff"] = diff_paths

    index_out = args.out or os.path.join(runs_root, "dataset_index.csv")
    _write_index(pairs, index_out)
    print(f"\n{sum(p is not None for p in diff_paths)} diff(s); index -> {index_out}")


def cmd_qc(args) -> None:
    df = load_metadata(args.inputs)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    psi_map = find_psi_files(runs_root)

    problems = 0

    # Per-run field checks.
    for _, r in df.iterrows():
        nrun = int(r["run_number"])
        path = psi_map.get(nrun)
        if path is None:
            print(f"  MISSING psi_{nrun}.dat (run {nrun}, "
                  f"{int(r['precision'])}-bit)")
            problems += 1
            continue
        psi = load_psi(path)
        if not np.isfinite(psi).all():
            n_bad = int((~np.isfinite(psi)).sum())
            print(f"  NON-FINITE {os.path.relpath(path, runs_root)}: "
                  f"{n_bad} NaN/Inf value(s) — likely a diverged "
                  f"{int(r['precision'])}-bit run")
            problems += 1

    # Convergence, if the solver recorded it.
    if "converged" in df.columns:
        bad = df[~df["converged"].astype(str).str.lower().isin(["1", "true", "t", "yes"])]
        for _, r in bad.iterrows():
            print(f"  NOT CONVERGED run {int(r['run_number'])} "
                  f"({int(r['precision'])}-bit)")
            problems += 1
    else:
        print("  note: metadata has no 'converged' column — cannot tell whether "
              "runs hit the tolerance or the iteration cap (see recommendations).")

    # Pairing checks.
    pairs, warnings = build_pairs(df)
    pairs = attach_paths(pairs, psi_map)
    for w in warnings:
        print(f"  PAIRING: {w}")
        problems += 1
    for _, row in pairs.iterrows():
        sp, dp = row["single_psi"], row["double_psi"]
        if isinstance(sp, str) and isinstance(dp, str) \
                and os.path.exists(sp) and os.path.exists(dp):
            if psi_shape(sp) != psi_shape(dp):
                print(f"  SHAPE MISMATCH {row['key']}: "
                      f"{psi_shape(sp)} vs {psi_shape(dp)}")
                problems += 1

    print(f"\n{len(pairs)} matched pair(s), {len(df)} run(s) checked, "
          f"{problems} problem(s) found.")
    if problems and args.strict:
        raise SystemExit(1)


def _write_index(pairs: pd.DataFrame, out: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as fh:
        fh.write("# Matched single/double precision CFD runs for ML training.\n")
        fh.write("# One row per configuration; single_* and double_* describe "
                 "the two precisions of the same discrete problem.\n")
        pairs.to_csv(fh, index=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("inputs", help="path to the inputs.dat metadata file")
    common.add_argument("--runs-root", metavar="DIR",
                        help="root to search for psi_<run>.dat files "
                             "(default: the inputs file's directory)")

    p_index = sub.add_parser("index", parents=[common],
                             help="write dataset_index.csv of matched pairs")
    p_index.add_argument("-o", "--out", help="index CSV path "
                                             "(default: <runs-root>/dataset_index.csv)")
    p_index.set_defaults(func=cmd_index)

    p_diff = sub.add_parser("diff", parents=[common],
                            help="compute SP-DP diff fields for every pair")
    p_diff.add_argument("--outdir", help="directory for diff files "
                                         "(default: <runs-root>/diffs)")
    p_diff.add_argument("-o", "--out", help="index CSV path")
    p_diff.set_defaults(func=cmd_diff)

    p_qc = sub.add_parser("qc", parents=[common], help="validate the runs")
    p_qc.add_argument("--strict", action="store_true",
                      help="exit non-zero if any problem is found")
    p_qc.set_defaults(func=cmd_qc)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
