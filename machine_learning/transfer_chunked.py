#!/usr/bin/env python
"""Score a checkpoint on a transfer sweep ONE condition at a time, then merge.

Why this exists: at 2048^2 a single width-128 activation is 128 x 2048^2 x 4 B =
2.1 GB per sample, and analyse_checkpoint.py holds a whole split's loader open while
it walks it. On a workstation (and on WSL, where the VM's memory cap is well under
the host's) that is enough to be OOM-killed part way through `--test-dataset
dataset_2048` -- the process dies with no table and no json, so the pairs already
scored are lost too.

So: one subprocess per (grid, Re) group, each writing its own
`transfer_<sweep>__g<grid>_re<re>.json`, then merge the per-pair rows and re-run
`report` over the union. Chunking is not an approximation of the whole-sweep number:

  * the network has no normalisation layers, so a per-sample row does not depend on
    what it was batched with;
  * the conditioning statistics (rp_stats, amp_stats) are rebuilt from the CHECKPOINT's
    training pairs in every subprocess, so they are the same in each chunk and the same
    as in a whole-sweep run;
  * `report`'s aggregate is a median within each grid then a mean across grids, both
    computed here over the union of rows.

MEASURED, not assumed -- `diagnostics/chunked_equivalence.py`, 34 pairs of
`dataset_geomfar` at 64^2/128^2 against checkpoint `14663389_cv15f13`. Robust `actual`
0.8149890 chunked vs 0.8149890 whole; largest per-pair relative difference 5e-7
(`actual`) and 5e-5 (`true shape`, `dAmp`). Not bit-identical, because float32 conv
kernels are chosen by batch shape, but four orders of magnitude below the project's
paired noise floor of sigma = 0.019 -- so it does not move a quotable digit.

The chunk files are kept by default -- a crash in chunk 7 leaves chunks 0-6 on disk and
`--resume` skips them.

Usage:
    python transfer_chunked.py runs/14634553_cv15f13/best.pt --test-dataset dataset_2048

    # narrow it, exactly as analyse_checkpoint.py's flags do
    python transfer_chunked.py runs/<job>/best.pt --test-dataset dataset_2048 \
        --test-grids 2048 --test-re-values 0.75 3.7

    # pick the run back up after an OOM or a Ctrl-C
    python transfer_chunked.py runs/<job>/best.pt --test-dataset dataset_2048 --resume

The result is `transfer_<sweep>.json` next to the checkpoint -- the same path and the
same payload shape analyse_checkpoint.py writes for a whole-sweep run, so anything that
reads that file (the Transfer sheet, diagnostics) does not need to know which route
produced it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def chunk_tag(grid, re):
    """Filename-safe tag for one (grid, Re) group. Re is signed and fractional."""
    return f"__g{int(grid)}_re{str(re).replace('-', 'm').replace('.', 'p')}"


def enumerate_chunks(cli):
    """The (grid, Re) groups to score, filtered exactly as analyse_checkpoint would.

    Imported lazily and after the checkpoint's dataset is set, for the same reason
    analyse_checkpoint.py defers its own imports: `config.set_dataset` has to run
    before anything resolves an index path.
    """
    import torch

    import config

    ck = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    a = dict(ck["args"])
    if a.get("dataset"):
        config.set_dataset(a["dataset"])
    del ck

    from data import load_test_pairs, select_pairs

    pairs = select_pairs(
        [p for p in load_test_pairs(cli.test_dataset) if p.both_converged],
        min_side=a.get("min_side"),
        max_side=a.get("max_side"),
        re_values=cli.test_re_values,
        scales=cli.test_scales,
        grids=cli.test_grids,
    )
    if not pairs:
        raise SystemExit(f"[chunk] no pairs left in {cli.test_dataset} after filtering")
    groups = sorted({(int(p.grid_nx), float(p.re)) for p in pairs})
    print(
        f"[chunk] {len(pairs)} pair(s) in {cli.test_dataset} -> {len(groups)} chunk(s)"
        f"  grids={sorted({g for g, _ in groups})}"
    )
    return groups


def run_chunk(cli, grid, re, tag):
    cmd = [
        sys.executable,
        os.path.join(HERE, "analyse_checkpoint.py"),
        os.path.abspath(cli.checkpoint),
        # 'none' matters for cost, not just tidiness: without it every chunk re-scores
        # the checkpoint's own val split, which is the same number each time.
        "--split", "none",
        "--test-dataset", cli.test_dataset,
        "--test-grids", str(grid),
        "--test-re-values", str(re),
        "--num-workers", str(cli.num_workers),
        "--device", cli.device,
        "--out-tag", tag,
    ]
    if cli.test_scales:
        cmd += ["--test-scales", *[str(s) for s in cli.test_scales]]
    print(f"\n[chunk] grid={grid} re={re}")
    rc = subprocess.call(cmd, cwd=HERE)
    if rc != 0:
        # 137 is SIGKILL, which on this path means the OOM killer. Say so rather than
        # leaving someone to read a bare exit code -- it is the whole reason for this
        # script, and the answer to it is a smaller chunk, not a retry.
        hint = (
            "  (exit 137 = SIGKILL, i.e. the OOM killer -- this grid does not fit even "
            "one sample at a time; raise the WSL memory cap in .wslconfig or score it "
            "on a compute node)" if rc in (137, -9) else ""
        )
        print(f"[chunk] FAILED rc={rc} at grid={grid} re={re}{hint}", file=sys.stderr)
    return rc == 0


def merge(cli, dest_dir, tags):
    key = f"test:{cli.test_dataset}"
    rows, grids, re_values, n_pairs = [], set(), set(), 0
    trained_on = None
    for tag in tags:
        path = os.path.join(dest_dir, f"transfer_{cli.test_dataset}{tag}.json")
        with open(path) as fh:
            payload = json.load(fh)
        # per_pair is a flat list of the test split's rows; aggregate is keyed by
        # split. Mirrored exactly below so a merged file reads like a whole-sweep one.
        rows += payload["per_pair"]
        grids.update(payload["grids"])
        re_values.update(payload["re_values"])
        n_pairs += payload["n_pairs"]
        trained_on = payload.get("trained_on", trained_on)

    # report() is imported rather than reimplemented so the merged aggregate cannot
    # drift from the one a whole-sweep run prints.
    sys.path.insert(0, HERE)
    from analyse_checkpoint import report

    agg = report(rows, f"{key} (merged from {len(tags)} chunk(s))")

    dest = os.path.join(dest_dir, f"transfer_{cli.test_dataset}.json")
    with open(dest, "w") as fh:
        json.dump(
            {
                "checkpoint": os.path.abspath(cli.checkpoint),
                "trained_on": trained_on,
                "test_dataset": cli.test_dataset,
                "n_pairs": n_pairs,
                "re_values": sorted(re_values),
                "grids": sorted(grids),
                "filters": {
                    "re_values": cli.test_re_values,
                    "scales": cli.test_scales,
                    "grids": cli.test_grids,
                },
                # Recorded so a reader can tell this was chunked, and reproduce it.
                "chunked": {"n_chunks": len(tags), "by": "(grid, re)"},
                "aggregate": {key: agg},
                "per_pair": rows,
            },
            fh,
            indent=2,
        )
    print(f"\n[chunk] wrote {dest}  ({n_pairs} pair(s), {len(tags)} chunk(s))")
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", help="Path to best.pt")
    p.add_argument("--test-dataset", required=True,
                   help="The sweep to score, e.g. dataset_2048.")
    p.add_argument("--test-re-values", type=float, nargs="+", default=None)
    p.add_argument("--test-scales", type=int, nargs="+", default=None)
    p.add_argument("--test-grids", type=int, nargs="+", default=None)
    p.add_argument("--num-workers", type=int, default=0,
                   help="Passed through. Keep at 0: a worker holds its own copy of the "
                        "batch, which is the thing being rationed here.")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="Passed through to analyse_checkpoint. On cuda the memory "
                        "pressure this script exists to manage largely goes away, but "
                        "the per-chunk json still means a killed job keeps its work.")
    p.add_argument("--resume", action="store_true",
                   help="Skip chunks whose json already exists.")
    p.add_argument("--clean", action="store_true",
                   help="Delete the per-chunk jsons after a successful merge.")
    cli = p.parse_args(argv)

    dest_dir = os.path.dirname(os.path.abspath(cli.checkpoint))
    groups = enumerate_chunks(cli)

    tags, failed = [], []
    for grid, re in groups:
        tag = chunk_tag(grid, re)
        path = os.path.join(dest_dir, f"transfer_{cli.test_dataset}{tag}.json")
        if cli.resume and os.path.exists(path):
            print(f"[chunk] grid={grid} re={re} already done, skipping")
            tags.append(tag)
            continue
        if run_chunk(cli, grid, re, tag) and os.path.exists(path):
            tags.append(tag)
        else:
            failed.append((grid, re))

    if not tags:
        raise SystemExit("[chunk] every chunk failed -- nothing to merge")
    if failed:
        # Merge anyway: a partial transfer number is usable as long as it is labelled,
        # and re-running the whole sweep to recover one Re is the cost this script
        # exists to avoid. n_pairs and re_values in the json say what it covers.
        print(f"\n[chunk] WARNING: {len(failed)} chunk(s) failed: {failed}")
        print("[chunk] merging the rest -- the json's grids/re_values list what it covers")

    merge(cli, dest_dir, tags)

    if cli.clean and not failed:
        for path in glob.glob(
            os.path.join(dest_dir, f"transfer_{cli.test_dataset}__g*_re*.json")
        ):
            os.remove(path)
        print("[chunk] removed the per-chunk jsons")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
