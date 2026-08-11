#!/usr/bin/env python
"""Does scoring a transfer sweep in chunks give the same answer as one pass?

`transfer_chunked.py` exists because `analyse_checkpoint.py --test-dataset dataset_2048`
is OOM-killed on a workstation: at 2048^2 one width-128 activation is 2.1 GB per sample.
It scores one (grid, Re) group per subprocess and merges the per-pair rows. That is only
legitimate if the merged number is the number a whole-sweep run would have produced, so
this measures it rather than arguing it from the architecture.

The argument it checks: the network has no normalisation layers, so a per-sample row is
independent of what it was batched with, and `report`'s aggregate (median within grid,
mean across grids) is computed over the union either way. What breaks exactness is
float32 convolution: the kernel is chosen by batch shape, so batch 2 and batch 1 do not
round identically.

RESULT, 2026-08-10, checkpoint runs/14663389_cv15f13/best.pt, dataset_geomfar at
64^2 and 128^2 (34 pairs, so 34 chunks):

    robust actual      whole 0.8149890242   chunked 0.8149890618
    robust true amp    whole 0.7683834178   chunked 0.7683834178
    robust true shape  whole 0.5159527465   chunked 0.5159527081

    largest per-pair relative difference:  actual 5.1e-07   true amp 0
                                           true shape 4.6e-05   dAmp 4.7e-05

VERDICT: equivalent to the precision anything is quoted at. The paired re-run noise floor
on this project is sigma = 0.019; the chunking difference is four orders below it.

Run from this directory:

    ../../.venv/bin/python chunked_equivalence.py
    ../../.venv/bin/python chunked_equivalence.py --checkpoint ../runs/<job>/best.pt \
        --test-dataset dataset_midscale_fixed --test-grids 96 192
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import _paths  # noqa: F401  -- puts machine_learning/ on sys.path

ML = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_CK = os.path.join(ML, "runs", "14663389_cv15f13", "best.pt")
COLUMNS = ("actual", "true amp", "true shape", "dAmp")


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    if subprocess.call(cmd, cwd=ML) != 0:
        raise SystemExit("[equiv] the scoring run failed -- see the output above")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", default=DEFAULT_CK)
    p.add_argument("--test-dataset", default="dataset_geomfar")
    p.add_argument("--test-grids", type=int, nargs="+", default=[64, 128],
                   help="Kept small on purpose: this measures agreement, and the grids "
                        "that motivate chunking are the ones that will not fit twice.")
    cli = p.parse_args(argv)

    ck = os.path.abspath(cli.checkpoint)
    dest_dir = os.path.dirname(ck)
    grids = [str(g) for g in cli.test_grids]
    key = f"test:{cli.test_dataset}"

    run([sys.executable, "analyse_checkpoint.py", ck, "--split", "none",
         "--test-dataset", cli.test_dataset, "--test-grids", *grids,
         "--out-tag", "_EQUIV_WHOLE"])
    run([sys.executable, "transfer_chunked.py", ck,
         "--test-dataset", cli.test_dataset, "--test-grids", *grids, "--clean"])

    with open(os.path.join(
            dest_dir, f"transfer_{cli.test_dataset}_EQUIV_WHOLE.json")) as fh:
        whole = json.load(fh)
    with open(os.path.join(dest_dir, f"transfer_{cli.test_dataset}.json")) as fh:
        chunked = json.load(fh)

    kf = lambda r: (r["grid"], r["re"])  # noqa: E731
    wr = sorted(whole["per_pair"], key=kf)
    cr = sorted(chunked["per_pair"], key=kf)
    if [kf(r) for r in wr] != [kf(r) for r in cr]:
        raise SystemExit("[equiv] the two runs did not score the same pairs")

    print(f"\n=== {len(wr)} pair(s), {cli.test_dataset} at {grids} ===")
    print(f"{'':<12}{'whole':>16}{'chunked':>16}{'abs diff':>12}")
    for k in ("actual", "true amp", "true shape"):
        w, c = whole["aggregate"][key][k], chunked["aggregate"][key][k]
        print(f"{k:<12}{w:>16.10f}{c:>16.10f}{abs(w - c):>12.2e}")

    print("\nlargest per-pair relative difference")
    worst = {k: 0.0 for k in COLUMNS}
    for a, b in zip(wr, cr):
        for k in COLUMNS:
            worst[k] = max(worst[k], abs(a[k] - b[k]) / max(abs(a[k]), 1e-30))
    for k in COLUMNS:
        print(f"  {k:<12}{worst[k]:>10.1e}")

    print(
        "\nRead against sigma = 0.019, the paired re-run noise floor. Exact agreement is\n"
        "not expected: float32 conv kernels are selected by batch shape, and chunking\n"
        "changes the batch. What matters is that the difference is orders below anything\n"
        "quoted."
    )
    os.remove(os.path.join(dest_dir, f"transfer_{cli.test_dataset}_EQUIV_WHOLE.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
