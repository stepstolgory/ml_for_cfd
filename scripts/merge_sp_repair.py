#!/usr/bin/env python
"""Merge a single-precision repair sweep into a base dataset, as a new dataset.

The repair sweep re-runs a subset of a base sweep with a corrected setting (here:
single precision at scale 32 with windowsize 40000 instead of 10000). Its run
numbers match the base sweep by construction, so merging is a file copy plus a
metadata patch.

The metadata patch is the part that is easy to get wrong and impossible to notice
afterwards. Copying psi files alone leaves the base inputs.dat still describing the
runs it replaced -- their iteration counts, final errors and timings. Downstream
that surfaces as `single_iters` / `single_error` in dataset_index.csv describing
runs that no longer exist, which is exactly the class of silent mismatch that has
cost this project several rounds of analysis.

Writes to a NEW directory and never mutates its inputs, so the before/after
comparison stays available. The repair sweep's control/ subdirectory (a diagnostic
run with the early exit disabled) is deliberately not merged: it has no matching
double-precision run and would appear to dataset.py as an unpaired orphan.

Usage:
    python scripts/merge_sp_repair.py \
        --base data/datasets/dataset_dpconv \
        --repair data/datasets/dataset_dpconv_sp32 \
        --out data/datasets/dataset_spdpconv
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys

HEADER_PREFIX = "#"


def read_inputs(path):
    """Return (comment_lines, fieldnames, rows) from an inputs.dat."""
    with open(path) as f:
        lines = f.readlines()
    comments = [l for l in lines if l.startswith(HEADER_PREFIX)]
    body = [l for l in lines if not l.startswith(HEADER_PREFIX)]
    reader = csv.DictReader(body)
    return comments, reader.fieldnames, list(reader)


def write_inputs(path, comments, fieldnames, rows):
    with open(path, "w", newline="") as f:
        f.writelines(comments)
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True)
    p.add_argument("--repair", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = p.parse_args()

    if os.path.exists(args.out):
        if not args.force:
            sys.exit(f"ERROR: {args.out} already exists (pass --force to replace)")
        shutil.rmtree(args.out)

    print(f"[copy] {args.base} -> {args.out}")
    # control/ is a diagnostic run with no DP counterpart; it would look like an
    # unpaired orphan to dataset.py. It lives under --repair, but ignore it here
    # too so a base that has one is handled the same way.
    shutil.copytree(args.base, args.out, ignore=shutil.ignore_patterns("control"))

    base_comments, fields, base_rows = read_inputs(os.path.join(args.base, "inputs.dat"))
    _, rep_fields, rep_rows = read_inputs(os.path.join(args.repair, "inputs.dat"))
    if rep_fields != fields:
        sys.exit(f"ERROR: column mismatch\n  base:   {fields}\n  repair: {rep_fields}")

    rep_by_run = {int(r["run_number"]): r for r in rep_rows}
    print(f"[meta] repair sweep provides {len(rep_by_run)} rows: "
          f"{min(rep_by_run)}..{max(rep_by_run)}")

    # --- copy the replacement fields ----------------------------------------
    copied, missing = 0, []
    for nrun, row in sorted(rep_by_run.items()):
        # Locate the source file by run number rather than reconstructing the
        # directory name from `re`: the base sweep writes re_0.25 style names and
        # reformatting a float is a good way to silently miss a match.
        src = None
        for dirpath, _dirs, files in os.walk(args.repair):
            if "control" in dirpath.split(os.sep):
                continue
            if f"psi_{nrun}.dat" in files:
                src = os.path.join(dirpath, f"psi_{nrun}.dat")
                break
        if src is None:
            missing.append(nrun)
            continue
        rel = os.path.relpath(src, args.repair)
        dst = os.path.join(args.out, rel)
        if not os.path.exists(dst):
            sys.exit(f"ERROR: {dst} does not exist in the base sweep; run numbers "
                     f"do not line up and merging would add rather than replace.")
        shutil.copy2(src, dst)
        copied += 1
    if missing:
        sys.exit(f"ERROR: no psi file for run(s) {missing} in {args.repair}")
    print(f"[copy] replaced {copied} psi files")

    # --- patch the metadata --------------------------------------------------
    replaced, appended = 0, 0
    out_rows = []
    for r in base_rows:
        nrun = int(r["run_number"])
        if nrun in rep_by_run:
            out_rows.append(rep_by_run.pop(nrun))
            replaced += 1
        else:
            out_rows.append(r)
    for nrun, r in sorted(rep_by_run.items()):  # repair rows with no base match
        out_rows.append(r)
        appended += 1
    print(f"[meta] replaced {replaced} rows, appended {appended}")
    if appended:
        print("       (appended rows had no base counterpart -- check this is intended)")

    write_inputs(os.path.join(args.out, "inputs.dat"), base_comments, fields, out_rows)

    # --- provenance ----------------------------------------------------------
    with open(os.path.join(args.out, "run_conditions.txt"), "a") as f:
        f.write("\n# --- merged %s ---\n" % os.path.basename(args.out))
        f.write("# base   : %s\n" % args.base)
        f.write("# repair : %s (%d psi files + %d metadata rows)\n"
                % (args.repair, copied, replaced))
        f.write("# The repair sweep's own run_conditions.txt records the settings that\n")
        f.write("# differ; its control/ run is intentionally excluded from this merge.\n")
    shutil.copy2(os.path.join(args.repair, "run_conditions.txt"),
                 os.path.join(args.out, "run_conditions_repair.txt"))

    print(f"\n[done] {args.out}")
    print("Rebuild the index before using it:")
    print(f"  python scripts/dataset.py qc    {args.out}/inputs.dat")
    print(f"  python scripts/dataset.py index {args.out}/inputs.dat")


if __name__ == "__main__":
    main()
