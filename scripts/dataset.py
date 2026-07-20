#!/usr/bin/env python3
"""
Curate the matched reduced-/double-precision dataset from CFD runs.

The ML task is to map a reduced-precision CFD result (single, 32-bit, or half,
16-bit) to its double-precision (DP) counterpart, so the dataset must consist
of *matched pairs*: a reduced-precision run and a DP run of the **same
discrete problem** (same grid scale, Reynolds number, hole geometry and number
of ranks), differing only in floating-point precision.

This tool reads the run metadata file (``inputs.dat``) and the directory tree of
``psi_<run>.dat`` field files, pairs reduced and DP runs automatically by their
configuration, and provides three subcommands:

  index   write dataset_index.csv: one row per matched pair, with the file
          paths and the run conditions of both precisions. Reports any run that
          could not be paired.
  diff    compute the reduced-minus-DP difference field for every matched pair
          (reusing calc_diffs) and record it in the index.
  qc      validate the runs: missing files, NaN/Inf (reduced precision can
          overflow!), grid-shape mismatch within a pair, duplicate run numbers,
          and — if the metadata records it — runs that did not converge.

The reduced precision to pair against double is chosen with ``--precision``
(default: single). Half-precision pairs get their own index / diffs directory
(``dataset_index_half.csv``, ``diffs_half/``) so the single/double artefacts —
which the ML pipeline consumes — keep their existing names and schema.

Pairing key (precision-independent): n_ranks, scale, re, r_width, r_loc,
b_width, b_loc. Runs that share this key but differ in precision form a pair.

``--key-v-infill`` adds v_infill to that key. The infill speed sets the whole
psi boundary condition, so runs that differ in it are different problems and
must not be paired -- pass this whenever a dataset sweeps the solver's -v. It
is opt-in because the key is otherwise unchanged for datasets that hold v_infill
fixed (and because metadata written before v_infill existed lacks the column).

Examples (run from the repository root):
  python scripts/dataset.py index data/datasets/mpi_scale_results/inputs.dat
  python scripts/dataset.py index data/datasets/mpi_scale_results/inputs.dat --precision half
  python scripts/dataset.py diff  data/datasets/mpi_scale_results/inputs.dat
  python scripts/dataset.py diff  data/datasets/mpi_scale_results/inputs.dat --precision half
  python scripts/dataset.py qc    data/datasets/mpi_scale_results/inputs.dat
  python scripts/dataset.py index data/datasets/v_sweep/inputs.dat --key-v-infill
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

HALF, SINGLE, DOUBLE = 16, 32, 64
PRECISION_NAMES = {HALF: "half", SINGLE: "single", DOUBLE: "double"}
PRECISION_BITS = {name: bits for bits, name in PRECISION_NAMES.items()}

# Columns that, together, identify one discrete problem independent of precision.
KEY_COLUMNS = ("n_ranks", "scale", "re", "r_width", "r_loc", "b_width", "b_loc")

# Columns that also identify the problem but are only keyed on when asked for
# (see --key-v-infill), mapped to the tag they contribute to a config key.
OPTIONAL_KEY_COLUMNS = {"v_infill": "vi"}


# --------------------------------------------------------------------------- #
# Loading and indexing
# --------------------------------------------------------------------------- #

def load_metadata(path: str, extra_keys: tuple[str, ...] = ()) -> pd.DataFrame:
    """Load an inputs.dat run-metadata table, coercing numeric columns."""
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"run_number", "precision"} | set(KEY_COLUMNS) | set(extra_keys)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s) {sorted(missing)}; "
                         f"found {list(df.columns)}.")
    for col in df.columns:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().any():        # keep genuinely non-numeric columns as-is
            df[col] = coerced
    for col in extra_keys:               # a blank here would silently merge runs
        if df[col].isna().any():
            blank = [int(r) for r in df.loc[df[col].isna(), "run_number"]]
            raise ValueError(f"{path}: column '{col}' is being used as part of "
                             f"the pairing key but is missing/non-numeric for "
                             f"run(s) {blank}.")
    return df


def config_key(row: pd.Series, extra_keys: tuple[str, ...] = ()) -> str:
    """A short, precision-independent identifier for one run's configuration."""
    key = (f"nr{int(row['n_ranks'])}_s{int(row['scale'])}_re{row['re']:g}"
           f"_rw{int(row['r_width'])}_rl{int(row['r_loc'])}"
           f"_bw{int(row['b_width'])}_bl{int(row['b_loc'])}")
    for col in extra_keys:
        key += f"_{OPTIONAL_KEY_COLUMNS[col]}{row[col]:g}"
    return key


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


def build_pairs(df: pd.DataFrame,
                reduced: int = SINGLE,
                extra_keys: tuple[str, ...] = ()) -> tuple[pd.DataFrame, List[str]]:
    """
    Pair `reduced`-precision (16 or 32 bit) and double runs by configuration.

    Returns (pairs, warnings) where pairs has one row per matched
    configuration; the pair columns are prefixed with the reduced precision's
    name (single_* / half_*) and double_*.  If a configuration has several
    runs at the same precision (e.g. a re-run), the highest run number wins
    and a warning is recorded.

    `extra_keys` names further metadata columns that must also match for two
    runs to count as the same problem (see OPTIONAL_KEY_COLUMNS); they are
    carried through onto the pair rows.
    """
    rname = PRECISION_NAMES[reduced]
    df = df.copy()
    df["key"] = df.apply(config_key, axis=1, extra_keys=extra_keys)
    warnings: List[str] = []
    rows = []

    for key, grp in df.groupby("key", sort=False):
        by_prec = {}
        for prec in (reduced, DOUBLE):
            sub = grp[grp["precision"] == prec]
            if len(sub) > 1:
                sub = sub.sort_values("run_number")
                warnings.append(f"{key}: {len(sub)} {prec}-bit runs "
                                f"{list(sub['run_number'])}; using latest "
                                f"{int(sub['run_number'].iloc[-1])}")
            by_prec[prec] = sub.iloc[-1] if len(sub) else None

        if by_prec[reduced] is None or by_prec[DOUBLE] is None:
            have = rname if by_prec[reduced] is not None else "double"
            warnings.append(f"{key}: unpaired (only {have} present)")
            continue

        s, d = by_prec[reduced], by_prec[DOUBLE]
        row = {"key": key, "scale": int(s["scale"]), "re": float(s["re"]),
               "n_ranks": int(s["n_ranks"])}
        for col in extra_keys:       # matched by construction, so take either side
            row[col] = float(s[col])
        row.update({
               f"{rname}_run": int(s["run_number"]),
               "double_run": int(d["run_number"]),
               f"{rname}_iters": int(s["numiter"]) if "numiter" in s else None,
               "double_iters": int(d["numiter"]) if "numiter" in d else None,
               f"{rname}_time": float(s["time"]) if "time" in s else None,
               "double_time": float(d["time"]) if "time" in d else None})
        for opt in ("error", "converged"):     # picked up if the solver records them
            if opt in s.index:
                row[f"{rname}_{opt}"] = s[opt]
                row[f"double_{opt}"] = d[opt]
        rows.append(row)

    pairs = pd.DataFrame(rows).sort_values(["re", "scale"]).reset_index(drop=True)
    return pairs, warnings


def attach_paths(pairs: pd.DataFrame, psi_map: Dict[int, str],
                 reduced: int = SINGLE) -> pd.DataFrame:
    """Add <reduced>_psi / double_psi paths and grid size to the pairs table."""
    rname = PRECISION_NAMES[reduced]
    pairs = pairs.copy()
    pairs[f"{rname}_psi"] = pairs[f"{rname}_run"].map(psi_map)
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

def _default_suffix(reduced: int) -> str:
    """Filename suffix for reduced precisions other than the default single."""
    return "" if reduced == SINGLE else f"_{PRECISION_NAMES[reduced]}"


def _extra_keys(args) -> tuple[str, ...]:
    """Optional pairing columns switched on from the command line."""
    return ("v_infill",) if args.key_v_infill else ()


def _index(df, runs_root, reduced: int,
           extra_keys: tuple[str, ...] = ()) -> pd.DataFrame:
    psi_map = find_psi_files(runs_root)
    pairs, warnings = build_pairs(df, reduced, extra_keys)
    pairs = attach_paths(pairs, psi_map, reduced)
    for w in warnings:
        print(f"  note: {w}")
    return pairs


def cmd_index(args) -> None:
    reduced = PRECISION_BITS[args.precision]
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root, reduced, extra)
    out = args.out or os.path.join(
        runs_root, f"dataset_index{_default_suffix(reduced)}.csv")
    _write_index(pairs, out, reduced)
    print(f"\n{len(pairs)} matched pair(s); wrote {out}")


def cmd_diff(args) -> None:
    reduced = PRECISION_BITS[args.precision]
    rname = PRECISION_NAMES[reduced]
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root, reduced, extra)

    outdir = args.outdir or os.path.join(
        runs_root, f"diffs{_default_suffix(reduced)}")
    os.makedirs(outdir, exist_ok=True)
    diff_paths = []
    for _, row in pairs.iterrows():
        sp, dp = row[f"{rname}_psi"], row["double_psi"]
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

    index_out = args.out or os.path.join(
        runs_root, f"dataset_index{_default_suffix(reduced)}.csv")
    _write_index(pairs, index_out, reduced)
    print(f"\n{sum(p is not None for p in diff_paths)} diff(s); index -> {index_out}")


def cmd_qc(args) -> None:
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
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

    # Pairing checks, once per reduced precision present in the metadata.
    n_pairs = 0
    for reduced in (SINGLE, HALF):
        if df[df["precision"] == reduced].empty:
            continue
        rname = PRECISION_NAMES[reduced]
        pairs, warnings = build_pairs(df, reduced, extra)
        pairs = attach_paths(pairs, psi_map, reduced)
        n_pairs += len(pairs)
        for w in warnings:
            print(f"  PAIRING ({rname}/double): {w}")
            problems += 1
        for _, row in pairs.iterrows():
            sp, dp = row[f"{rname}_psi"], row["double_psi"]
            if isinstance(sp, str) and isinstance(dp, str) \
                    and os.path.exists(sp) and os.path.exists(dp):
                if psi_shape(sp) != psi_shape(dp):
                    print(f"  SHAPE MISMATCH {row['key']}: "
                          f"{psi_shape(sp)} vs {psi_shape(dp)}")
                    problems += 1

    print(f"\n{n_pairs} matched pair(s), {len(df)} run(s) checked, "
          f"{problems} problem(s) found.")
    if problems and args.strict:
        raise SystemExit(1)


def _write_index(pairs: pd.DataFrame, out: str, reduced: int = SINGLE) -> None:
    rname = PRECISION_NAMES[reduced]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as fh:
        fh.write(f"# Matched {rname}/double precision CFD runs for ML training.\n")
        fh.write(f"# One row per configuration; {rname}_* and double_* describe "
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
    common.add_argument("--precision", choices=["single", "half"],
                        default="single",
                        help="reduced precision to pair against double for "
                             "index/diff (default: single; qc always checks "
                             "every precision present)")
    common.add_argument("--key-v-infill", action="store_true",
                        help="also require v_infill to match when pairing runs. "
                             "Pass this for any dataset that sweeps the solver's "
                             "-v: the infill speed sets the psi boundary "
                             "condition, so runs differing in it are different "
                             "problems and would otherwise be paired wrongly")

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
