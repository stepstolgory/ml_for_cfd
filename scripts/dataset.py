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

Vorticity and convergence snapshots (2026-07-30)
------------------------------------------------
The solver's ``-nsnap N`` writes the reduced-precision field at N points on its
way to convergence (``psi_<run>_sNN.dat``, plus ``zet_<run>_sNN.dat`` for
rotational runs) and logs the iteration and error of each in
``snapshots_<run>.txt``. It also dumps the converged vorticity as
``zet_<run>.dat``.

Snapshots need no matching between precisions: every SP snapshot of a
configuration targets that configuration's ONE converged DP field, so

    target_k = psi_dp_converged − psi_sp^(k)

and the index simply gains a row per snapshot, sharing ``double_psi`` and
``run_key`` with the converged row. ``snapshot`` is 0 for the converged pair and
1..N for the snapshots; ``snap_error`` is the recorded convergence error, which
the ML side needs as a conditioning input because a snapshot and a converged
field are not samples of the same regime (diagnostics/snap_target_check.py).

``run_key`` is the grouping column: N+1 rows from one run are not N+1
independent samples, so any train/val split must keep them together.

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
import collections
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


# psi_7.dat -> (psi, 7, 0);  psi_7_s03.dat -> (psi, 7, 3);  zet_7.dat -> (zet, 7, 0).
# Anchored at both ends so a name that merely contains the pattern cannot match.
FIELD_RE = _re.compile(r"^(psi|zet)_(\d+)(?:_s(\d+))?\.dat$")


def find_field_files(runs_root: str) -> Dict[tuple[str, int, int], str]:
    """Map (field, run number, snapshot index) -> path, searching recursively.

    Snapshot index 0 is the converged field. Both field names are collected in one
    pass so ``zet_<run>.dat`` and the ``_sNN`` snapshots are discoverable without a
    second glob per field.
    """
    mapping: Dict[tuple[str, int, int], str] = {}
    duplicates: Dict[tuple[str, int, int], List[str]] = {}
    for path in glob.glob(os.path.join(runs_root, "**", "*_*.dat"), recursive=True):
        m = FIELD_RE.match(os.path.basename(path))
        if not m:
            continue
        key = (m.group(1), int(m.group(2)), int(m.group(3) or 0))
        if key in mapping:
            duplicates.setdefault(key, [mapping[key]]).append(path)
        else:
            mapping[key] = path
    for (field, nrun, isnap), paths in duplicates.items():
        what = f"{field} run {nrun}" + (f" snapshot {isnap}" if isnap else "")
        print(f"  WARNING: {what} has multiple files; using the first:\n"
              + "\n".join(f"    {p}" for p in paths))
    return mapping


def find_psi_files(runs_root: str) -> Dict[int, str]:
    """Map run number -> CONVERGED psi file path by searching runs_root recursively.

    Snapshots (``psi_7_s03.dat``) and vorticity dumps (``zet_7.dat``) are excluded:
    this is the pairing map, and only the converged field defines a matched pair.
    """
    files = find_field_files(runs_root)
    return {nrun: path for (field, nrun, isnap), path in files.items()
            if field == "psi" and isnap == 0}


def load_snap_indices(runs_root: str) -> Dict[int, Dict[int, tuple[int, float]]]:
    """Read every snapshots_<run>.txt into {run: {isnap: (iter, error)}}.

    The solver appends one line per snapshot as it goes, so a truncated file means
    the run died mid-sweep rather than that the format changed.
    """
    out: Dict[int, Dict[int, tuple[int, float]]] = {}
    for path in glob.glob(os.path.join(runs_root, "**", "snapshots_*.txt"),
                          recursive=True):
        m = _re.match(r"^snapshots_(\d+)\.txt$", os.path.basename(path))
        if not m:
            continue
        nrun = int(m.group(1))
        rows: Dict[int, tuple[int, float]] = {}
        with open(path) as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 3:
                    print(f"  WARNING: {path}: cannot parse {line!r}")
                    continue
                rows[int(parts[0])] = (int(parts[1]), float(parts[2]))
        out.setdefault(nrun, {}).update(rows)
    return out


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


def attach_paths(pairs: pd.DataFrame, files: Dict[tuple[str, int, int], str],
                 reduced: int = SINGLE) -> pd.DataFrame:
    """Add <reduced>_psi / double_psi / *_zet paths and grid size to the pairs table.

    The vorticity columns are empty strings when the solver did not dump zet — it
    only does for rotational runs (zet is identically zero on the irrotational
    sentinel) and only since the 2026-07-30 change, so older sweeps have none.
    """
    rname = PRECISION_NAMES[reduced]
    pairs = pairs.copy()
    psi_map = {nrun: p for (f, nrun, k), p in files.items() if f == "psi" and k == 0}
    zet_map = {nrun: p for (f, nrun, k), p in files.items() if f == "zet" and k == 0}
    pairs[f"{rname}_psi"] = pairs[f"{rname}_run"].map(psi_map)
    pairs["double_psi"] = pairs["double_run"].map(psi_map)
    pairs[f"{rname}_zet"] = pairs[f"{rname}_run"].map(zet_map).fillna("")
    pairs["double_zet"] = pairs["double_run"].map(zet_map).fillna("")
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


def expand_snapshots(pairs: pd.DataFrame,
                     files: Dict[tuple[str, int, int], str],
                     snapidx: Dict[int, Dict[int, tuple[int, float]]],
                     reduced: int = SINGLE) -> tuple[pd.DataFrame, List[str]]:
    """Add one row per reduced-precision convergence snapshot.

    Always adds the four snapshot columns, so the schema does not depend on whether
    a sweep happened to use -nsnap:

      run_key     the configuration key shared by a run's converged row and all of
                  its snapshots. THE GROUPING COLUMN -- ten rows from one run are
                  not ten independent samples, so a train/val split must not put
                  some in train and some in val.
      snapshot    0 for the converged pair, 1..N for snapshots in order of
                  decreasing convergence error.
      snap_iter   the iteration the field was written at.
      snap_error  the normalised error there. Needed as a model input: at
                  ||dzet||/||r_sp|| ~ 0.15 the correction is a Poisson solve of
                  the residual, while an early snapshot at 0.8-2.4 is a different
                  balance, and nothing in the field itself says which it is.

    `key` stays unique per row (``<run_key>_s03``) because downstream code uses it
    as a row identifier -- for the group, use `run_key`.
    """
    rname = PRECISION_NAMES[reduced]
    warnings: List[str] = []

    base = pairs.copy()
    base.insert(0, "run_key", base["key"])
    base.insert(base.columns.get_loc("key") + 1, "snapshot", 0)
    base["snap_iter"] = base[f"{rname}_iters"] if f"{rname}_iters" in base else -1
    base["snap_error"] = (base[f"{rname}_error"] if f"{rname}_error" in base
                          else float("nan"))

    rows = [base]
    for _, row in base.iterrows():
        nrun = int(row[f"{rname}_run"])
        snaps = sorted(k for (f, r, k) in files if f == "psi" and r == nrun and k > 0)
        recorded = snapidx.get(nrun, {})
        for k in snaps:
            if k not in recorded:
                # The field is unusable without its error: an uncalibrated input
                # would be silently treated as converged. Skip rather than guess.
                warnings.append(f"{row['key']}: snapshot {k} has a field but no "
                                f"entry in snapshots_{nrun}.txt; skipped")
                continue
            it, err = recorded[k]
            new = row.copy()
            new["key"] = f"{row['run_key']}_s{k:02d}"
            new["snapshot"] = k
            new["snap_iter"] = it
            new["snap_error"] = err
            new[f"{rname}_psi"] = files[("psi", nrun, k)]
            new[f"{rname}_zet"] = files.get(("zet", nrun, k), "")
            rows.append(new.to_frame().T)
        for k in sorted(set(recorded) - set(snaps)):
            warnings.append(f"{row['key']}: snapshots_{nrun}.txt records snapshot "
                            f"{k} but no psi_{nrun}_s{k:02d}.dat exists")

    out = pd.concat(rows, ignore_index=True)
    # Sort so a run's converged row precedes its snapshots, which makes the CSV
    # readable and keeps the converged rows in their previous relative order.
    out = out.sort_values(["re", "scale", "snapshot"],
                          kind="stable").reset_index(drop=True)
    out["snapshot"] = out["snapshot"].astype(int)
    return out, warnings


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
           extra_keys: tuple[str, ...] = (),
           snapshots: bool = True) -> pd.DataFrame:
    files = find_field_files(runs_root)
    snapidx = load_snap_indices(runs_root)
    if not snapshots:
        # Drop both halves together, or expand_snapshots would warn about every
        # snapshot field being unindexed (or every index entry being fieldless).
        files = {k: v for k, v in files.items() if k[2] == 0}
        snapidx = {}
    pairs, warnings = build_pairs(df, reduced, extra_keys)
    pairs = attach_paths(pairs, files, reduced)
    pairs, snap_warnings = expand_snapshots(pairs, files, snapidx, reduced)
    for w in warnings + snap_warnings:
        print(f"  note: {w}")
    n_snap = int((pairs["snapshot"] > 0).sum())
    if n_snap:
        print(f"  {n_snap} convergence snapshot row(s) added")
    return pairs


def cmd_index(args) -> None:
    reduced = PRECISION_BITS[args.precision]
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root, reduced, extra, snapshots=args.snapshots)
    out = args.out or os.path.join(
        runs_root, f"dataset_index{_default_suffix(reduced)}.csv")
    _write_index(pairs, out, reduced)
    n_conv = int((pairs["snapshot"] == 0).sum())
    print(f"\n{n_conv} matched pair(s) + {len(pairs) - n_conv} snapshot row(s); "
          f"wrote {out}")


def cmd_diff(args) -> None:
    reduced = PRECISION_BITS[args.precision]
    rname = PRECISION_NAMES[reduced]
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    pairs = _index(df, runs_root, reduced, extra, snapshots=args.snapshots)

    outdir = args.outdir or os.path.join(
        runs_root, f"diffs{_default_suffix(reduced)}")
    os.makedirs(outdir, exist_ok=True)
    diff_paths = []
    for _, row in pairs.iterrows():
        # Snapshots get no diff file. The ML pipeline computes dp - sp in float64 at
        # load time (data.py:Pair.load) and never reads these; they exist for
        # plotting, and one per snapshot would multiply the sweep's file count by
        # nsnap+1 for no consumer. Pass --diff-snapshots to write them anyway.
        if int(row["snapshot"]) > 0 and not args.diff_snapshots:
            diff_paths.append(None)
            continue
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


def _qc_snapshots(runs_root: str, files: Dict[tuple[str, int, int], str],
                  snapidx: Dict[int, Dict[int, tuple[int, float]]]) -> int:
    """Check the convergence snapshots. Returns the problem count.

    Three things can go wrong and none of them is visible in the field itself:
    a snapshot whose error was never recorded (unusable -- it would be treated as
    converged), a ladder that is not monotonically decreasing (the solver takes a
    snapshot the first time the error crosses each threshold, so a rise means the
    thresholds or the append order are wrong), and a snapshot at a different grid
    size from its own converged field.
    """
    problems = 0
    snap_runs = sorted({r for (f, r, k) in files if f == "psi" and k > 0})
    if not (snap_runs or snapidx):
        print("  note: no convergence snapshots present (sweep ran without -nsnap).")
        return 0

    for nrun in sorted(set(snap_runs) | set(snapidx)):
        have = sorted(k for (f, r, k) in files if f == "psi" and r == nrun and k > 0)
        recorded = snapidx.get(nrun, {})
        for k in sorted(set(have) - set(recorded)):
            print(f"  SNAPSHOT UNINDEXED run {nrun} snapshot {k}: "
                  f"psi_{nrun}_s{k:02d}.dat exists but snapshots_{nrun}.txt "
                  f"has no entry — the field is unusable without its error")
            problems += 1
        for k in sorted(set(recorded) - set(have)):
            print(f"  SNAPSHOT MISSING run {nrun} snapshot {k}: indexed at "
                  f"iteration {recorded[k][0]} but no field file")
            problems += 1

        errs = [recorded[k][1] for k in sorted(recorded)]
        if any(b >= a for a, b in zip(errs, errs[1:])):
            print(f"  SNAPSHOT LADDER run {nrun} is not monotonically decreasing: "
                  + " ".join(f"{e:.3e}" for e in errs))
            problems += 1

        converged = files.get(("psi", nrun, 0))
        for k in have:
            path = files[("psi", nrun, k)]
            field = load_psi(path)
            if not np.isfinite(field).all():
                print(f"  NON-FINITE {os.path.relpath(path, runs_root)}: "
                      f"{int((~np.isfinite(field)).sum())} NaN/Inf value(s)")
                problems += 1
            if converged and psi_shape(path) != psi_shape(converged):
                print(f"  SHAPE MISMATCH run {nrun} snapshot {k}: "
                      f"{psi_shape(path)} vs converged {psi_shape(converged)}")
                problems += 1

    # A SHORT ladder is consistent -- no field and no index entry, so none of the
    # checks above can see it -- and it is not harmless. The solver compares the
    # INSTANTANEOUS error against each threshold but stops single precision on the
    # ROLLING AVERAGE, so a run can terminate with rungs uncrossed. The rungs lost
    # are always the last ones, i.e. the most converged and the only ones anywhere
    # near the deployment regime. Measured on dataset_snap4ws: every grid <= 128
    # got all 4, while 45 of 51 runs at >= 256 got 3, all of them stopping with the
    # final instantaneous error ABOVE the last threshold (45 of 45, no exceptions).
    # Report it rather than fail: the dataset is still usable, just thinner where it
    # matters most, and that is a fact about the run, not a corruption.
    counts = collections.Counter(len(snapidx.get(r, {})) for r in snap_runs)
    if len(counts) > 1:
        full = max(counts)
        short = sum(n for k, n in counts.items() if k < full)
        print(f"  NOTE {short} of {len(snap_runs)} run(s) took fewer than {full} "
              f"snapshots: " + ", ".join(f"{n} run(s) x {k}"
                                         for k, n in sorted(counts.items())))
        print(f"       Expected when single precision stops on a rolling average "
              f"before the instantaneous error reaches the last rung. The rungs "
              f"lost are the most converged ones.")

    n_zet = sum(1 for (f, _r, _k) in files if f == "zet")
    print(f"  {len(snap_runs)} run(s) with snapshots, "
          f"{sum(len(v) for v in snapidx.values())} indexed snapshot(s), "
          f"{n_zet} zet field(s).")
    return problems


def cmd_qc(args) -> None:
    extra = _extra_keys(args)
    df = load_metadata(args.inputs, extra)
    runs_root = args.runs_root or os.path.dirname(os.path.abspath(args.inputs))
    files = find_field_files(runs_root)
    snapidx = load_snap_indices(runs_root)
    psi_map = {nrun: p for (f, nrun, k), p in files.items()
               if f == "psi" and k == 0}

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
        pairs = attach_paths(pairs, files, reduced)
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

    # Pair count must be unchanged by the zet/snapshot dump -- the whole point of
    # naming snapshots psi_<n>_sNN.dat is that they cannot be mistaken for runs.
    problems += _qc_snapshots(runs_root, files, snapidx)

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
        fh.write("# snapshot: 0 = converged pair, >0 = a partially converged "
                 f"{rname} field paired with the SAME converged double field.\n")
        fh.write("# run_key: groups a run's converged row with its snapshots. "
                 "Split train/val on this, never on 'key'.\n")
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
    common.add_argument("--no-snapshots", dest="snapshots", action="store_false",
                        default=True,
                        help="ignore any psi_<run>_sNN.dat convergence snapshots, "
                             "writing only the converged pairs. The snapshot "
                             "columns are still emitted (all zeros), so the schema "
                             "does not depend on this flag")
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
    p_diff.add_argument("--diff-snapshots", action="store_true",
                        help="also write a diff field per convergence snapshot. "
                             "Off by default: the ML pipeline computes dp - sp at "
                             "load time and never reads these, so this multiplies "
                             "the file count by nsnap+1 for plotting only")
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
