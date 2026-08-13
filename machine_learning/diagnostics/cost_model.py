#!/usr/bin/env python3
"""What does the correction actually save? Double precision vs single + the model.

The claim this project rests on is that a cheap single-precision solve plus a learned
correction beats an expensive double-precision solve. That is a claim about TIME, and
until now only the accuracy half has been measured. This measures the time half from
the same two sources everything else here uses: the solver timings recorded in the
sweep index, and a forward pass of the actual checkpoint on the actual hardware.

    ../../.venv/bin/python cost_model.py
    ../../.venv/bin/python cost_model.py --checkpoint ../runs/14634553_cv15f13/best.pt
    CFD_DATASET=dataset_snap8 ../../.venv/bin/python cost_model.py --device cuda

THE COMPARISON IS NOT LIKE FOR LIKE, AND THE SCRIPT SAYS SO IN ITS OUTPUT. A corrected
SP field is not a DP field: at the current best the improvement ratio is 0.5928, i.e.
the correction removes ~41 % of the SP error, it does not remove it. So the honest
framing is "SP + correction costs X and leaves 0.59 of the error; DP costs Y and leaves
none", not "the same answer, faster". Any speedup quoted without that ratio beside it is
a misquote.

THREE THINGS THE RECORDED TIMINGS ALREADY SETTLE, before the model is even considered:

  * The two precisions do NOT use the same stopping rule. `convmodes: point window` is
    index-matched to `precisions: double single`, so DP stops on a point test at
    tol 1e-11 and SP on a windowed test at 1e-8. The SP iteration counts are therefore
    quantised to the window size (30000, 50000, 110000 ...) and OVERSHOOT at small
    grids, where the window is coarse relative to the run.
  * Consequently DP is FASTER than SP below 256^2 on this sweep -- 0.07 s against 0.62 s
    at 32^2. Any saving from this method exists only at large grids, and the crossover
    is measured below rather than assumed.
  * `n_ranks` matches between the two precisions at every grid, so the wall-clock ratio
    is also the core-hour ratio. That is what makes the comparison fair at all; it is
    checked rather than assumed, and the script refuses to compare a grid where the two
    precisions ran on different rank counts.
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import statistics as st
import sys
import time

import _paths  # noqa: F401  -- puts machine_learning/ and scripts/ on sys.path

import config  # noqa: E402

# The current best's leave-one-Re-out plateau, docs/HANDOFF.md. Only used to label the
# accuracy the time buys; --improvement overrides it.
PLATEAU = 0.5928


def solver_times(dataset: str, converged_only: bool = True):
    """Median SP and DP wall times per grid, from the sweep index.

    Read straight out of the CSV rather than through `Pair`, because the iteration and
    rank columns matter here and `Pair` does not carry them.
    """
    config.set_dataset(dataset)
    with open(config.INDEX_CSV) as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    if converged_only:
        rows = [
            r for r in rows
            if r["snapshot"] == "0"
            and r["single_converged"] == "T"
            and r["double_converged"] == "T"
        ]
    by = collections.defaultdict(list)
    for r in rows:
        by[int(r["grid_nx"])].append(r)

    out = {}
    for g, rs in sorted(by.items()):
        ranks = {int(r["n_ranks"]) for r in rs}
        out[g] = dict(
            n=len(rs),
            ranks=sorted(ranks),
            sp=st.median(float(r["single_time"]) for r in rs),
            dp=st.median(float(r["double_time"]) for r in rs),
            sp_iters=st.median(int(r["single_iters"]) for r in rs),
            dp_iters=st.median(int(r["double_iters"]) for r in rs),
        )
    return out


def inference_times(checkpoint, grids, device_name, repeats):
    """Median seconds for ONE forward pass at each grid, on this hardware.

    Timed on the real checkpoint so the width, depth and input-channel count are the
    deployed ones rather than a guess. The input is random: convolution cost does not
    depend on the values, and using a real field here would mean loading one per grid
    for no gain.

    What this EXCLUDES, deliberately: reading psi_sp off disk and writing the corrected
    field back. Both are paid by the DP path too -- it writes a field either way -- so
    they cancel in the comparison. It also excludes model load, which is once per
    session rather than once per field.
    """
    import torch

    from cfd_resnet import DEFAULT_DILATIONS, CorrectionResNet

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = dict(ck["args"])
    state = ck["model"]
    # in_channels off the weights themselves, not recomputed from flags: the stem's
    # first conv has shape [width, in_ch, 3, 3], and reading it here means this script
    # cannot disagree with the checkpoint the way main() and analyse_checkpoint could.
    stem = next(v for k, v in state.items() if k.endswith("weight") and v.dim() == 4)
    in_ch, width, depth = stem.shape[1], a["width"], a["depth"]
    dil = tuple(DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(depth))
    model = CorrectionResNet(in_ch, width, dil, a.get("padding_mode", "zeros"))
    model.load_state_dict(state)
    model.eval()

    device = torch.device(device_name)
    model = model.to(device)
    print(f"  model: width={width} depth={depth} in_ch={in_ch} on {device_name}"
          f"  ({sum(p.numel() for p in model.parameters()) / 1e3:.0f}k params)")
    if device_name == "cpu":
        print(f"  threads: {torch.get_num_threads()} "
              f"(set OMP_NUM_THREADS to change; convolutions scale with it)")

    out = {}
    with torch.no_grad():
        for g in grids:
            x = torch.randn(1, in_ch, g, g, device=device)
            model(x)  # warm-up: allocator, and kernel selection on GPU
            if device_name != "cpu":
                torch.cuda.synchronize()
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                model(x)
                if device_name != "cpu":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            out[g] = st.median(ts)
            del x
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=os.environ.get("CFD_DATASET", "dataset_snap3"))
    p.add_argument("--checkpoint",
                   default=os.path.join(os.path.dirname(_paths.ML_DIR), "machine_learning",
                                        "runs", "14634553_cv15f13", "best.pt"))
    p.add_argument("--device", default="cpu",
                   help="Where to time inference. The comparison is only meaningful if "
                        "this is the machine that would run it in production.")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-grid", type=int, default=1024,
                   help="Skip grids above this. 2048^2 needs ~2.1 GB per activation.")
    p.add_argument("--improvement", type=float, default=PLATEAU,
                   help="The error ratio the correction achieves, for labelling what "
                        "the time buys. Default is the 15-fold plateau.")
    p.add_argument("--train-hours", type=float, default=15.0,
                   help="GPU-hours spent training the deployed model, for the "
                        "amortisation line. Default 15: 15 folds at ~1 h each.")
    p.add_argument("--json", default=None,
                   help="Also write the table to this path as JSON, with the hardware "
                        "provenance attached. scripts/plot_cost_model.py reads it, and "
                        "refuses a file whose inference was not timed on the GPU.")
    cli = p.parse_args(argv)

    print("=" * 78)
    print(f"Cost of DP vs SP+correction   sweep={cli.dataset}")
    print("=" * 78)

    solver = solver_times(cli.dataset)
    grids = [g for g in solver if g <= cli.max_grid]

    if not os.path.exists(cli.checkpoint):
        raise SystemExit(f"[cost] no checkpoint at {cli.checkpoint} -- pass --checkpoint")
    print(f"\n  checkpoint: {cli.checkpoint}")
    infer = inference_times(cli.checkpoint, grids, cli.device, cli.repeats)

    print("\n  !! TWO MACHINES IN ONE RATIO. The SP and DP columns are ARCHER2 wall")
    print("  times recorded by the sweep; the infer column was just measured HERE, on")
    print("  whatever this is. The speedup column is only meaningful when the two come")
    print("  from comparable hardware -- run this on ARCHER2 before quoting it, or")
    print("  quote the columns separately and say where each came from.")
    print("\n  seconds, median over runs. n_ranks is per grid and IDENTICAL for the two")
    print("  precisions, so these wall times are also core-hour ratios.\n")
    print(f"  {'grid':>6}{'n':>4}{'ranks':>7}{'SP':>9}{'DP':>9}{'infer':>9}"
          f"{'SP+inf':>9}{'speedup':>9}")
    crossover = None
    savings = {}
    table = []
    for g in grids:
        s = solver[g]
        if len(s["ranks"]) != 1:
            print(f"  {g:>6}{s['n']:>4}  MIXED RANK COUNTS {s['ranks']} -- not compared")
            continue
        total = s["sp"] + infer[g]
        speedup = s["dp"] / total
        savings[g] = s["dp"] - total
        if speedup > 1 and crossover is None:
            crossover = g
        print(f"  {g:>6}{s['n']:>4}{s['ranks'][0]:>7}{s['sp']:>9.2f}{s['dp']:>9.2f}"
              f"{infer[g]:>9.3f}{total:>9.2f}{speedup:>8.2f}x")
        table.append(dict(grid=g, n=s["n"], ranks=s["ranks"][0], sp=s["sp"], dp=s["dp"],
                          infer=infer[g], sp_plus_infer=total, speedup=speedup,
                          sp_iters=s["sp_iters"], dp_iters=s["dp_iters"]))

    print(f"\n  {'grid':>6}{'SP iters':>11}{'DP iters':>11}   stopping rule")
    for g in grids:
        s = solver[g]
        print(f"  {g:>6}{s['sp_iters']:>11.0f}{s['dp_iters']:>11.0f}   "
              f"{'SP overshoots (window)' if s['sp_iters'] > s['dp_iters'] else 'SP stops earlier (looser tol)'}")

    print("\n" + "-" * 78)
    if crossover is None:
        print("  NO GRID PAYS. The SP solve plus inference costs more than DP everywhere")
        print("  in this sweep. Quote that plainly; it is a real result about the")
        print("  stopping rules, not a failure of the model.")
    else:
        print(f"  CROSSOVER AT {crossover}^2. Below it DP is cheaper -- the SP window")
        print(f"  test overshoots at small grids -- so the method pays only above it.")
    big = max(savings, key=lambda g: savings[g]) if savings else None
    if big:
        print(f"  Largest absolute saving at {big}^2: {savings[big]:.1f} s per run "
              f"({solver[big]['dp']:.1f} -> {solver[big]['sp'] + infer[big]:.1f}).")
        # The ceiling matters as much as the number: with inference free, the best this
        # method can do is the DP/SP solve ratio. How much of that headroom the model
        # is currently eating says whether optimising inference is worth any effort.
        ceiling = solver[big]["dp"] / solver[big]["sp"]
        gap = solver[big]["dp"] - solver[big]["sp"]
        print(f"  Ceiling at {big}^2 is {ceiling:.2f}x (inference free); inference eats "
              f"{infer[big] / gap * 100:.0f} % of the")
        print(f"  available {gap:.1f} s headroom on this hardware.")
        if savings[big] > 0:
            n_break = cli.train_hours * 3600 / savings[big]
            print(f"  Amortising {cli.train_hours:.0f} GPU-h of training at that rate: "
                  f"{n_break:,.0f} runs to break even.")

    print("\n  WHAT THE TIME BUYS -- do not quote a speedup without this line.")
    print(f"  The corrected field is NOT a DP field. At the improvement ratio "
          f"{cli.improvement:.4f}")
    print(f"  it retains {cli.improvement * 100:.0f} % of the SP error against the DP "
          f"reference, i.e. the")
    print(f"  correction removes {100 - cli.improvement * 100:.0f} %. The comparison is "
          f"therefore 'cheaper and closer',")
    print("  never 'the same answer, faster'.")
    print("  Inference excludes field IO, which the DP path pays too, and excludes")
    print("  model load, which is once per session rather than once per field.")

    if cli.json:
        import json
        import platform
        import socket

        import torch

        # Provenance travels with the numbers. The solver columns are ARCHER2 wall
        # times out of the sweep index whatever machine this runs on; only `infer`
        # is measured here, and the whole point of recording the host and device is
        # that a consumer can tell whether the speedup column is quotable.
        meta = dict(
            dataset=cli.dataset, checkpoint=os.path.abspath(cli.checkpoint),
            device=cli.device, repeats=cli.repeats,
            host=socket.gethostname(), platform=platform.platform(),
            torch=torch.__version__,
            improvement=cli.improvement, train_hours=cli.train_hours,
            crossover_grid=crossover,
            solver_times_from="sweep index (ARCHER2 wall times)",
        )
        if cli.device == "cpu":
            meta["threads"] = torch.get_num_threads()
        elif torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
        path = os.path.abspath(cli.json)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            json.dump(dict(meta=meta, table=table), fh, indent=2)
        print(f"\n[out] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
