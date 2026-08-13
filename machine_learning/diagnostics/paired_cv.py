"""Compare two cross-validation sweeps PAIRED, fold by fold.

    python diagnostics/paired_cv.py --baseline 14551869 --candidate 14562431

capacity_readout.py pairs widths *inside* one job, where every width sees the same
folds by construction. This does the same across two separate jobs, which is the case
whenever a configuration is tested by re-running the whole sweep -- width 64 vs 128 at
leave-one-Re-out, zeros vs replicate padding, laplacian on vs off.

Why paired: the fold-to-fold sd of the headline metric is 0.19-0.25, so the unpaired
resolution limit is ~0.4-0.5 and almost nothing this project has compared would clear
it (docs/model_fixes_explained.md 3.13). Two sweeps that share a fold structure share
their fold-to-fold variation, and differencing per fold cancels it. On the 64-vs-128
comparison that is a factor of 2 in resolution for zero extra compute -- see 3.15.

SAFETY: the pairing is only valid if both jobs used the same partition. Two sweeps
agree fold-for-fold only when --cv-folds, --seed and the dataset all match, and
cv_folds_re's seed default (config.SEED = 0) is NOT what the trainer passes
(args.seed, default 42) -- a mismatch there silently repartitions. So the held-out Re
is read from each job's log and compared fold by fold, and the script refuses to
report a paired result if they differ.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)
# The grids the per-grid table walks. Kept as a DEFAULT rather than a constant since
# 2026-08-11: it was hardcoded, so a sweep carrying any other grid had that grid
# silently dropped from the table -- and the first comparison that mattered was
# exactly one of those. `--min-side 0` adds 32^2, which is the whole point of the
# ablation, and the table omitted it while still printing a `robust` headline that
# included it. Same shape of bug as build_loader's hardcoded `caps` dict.
# Now derived from what the two sweeps actually hold; see grids_in().
DEFAULT_GRIDS = ["64", "128", "256", "512", "1024"]
T95 = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093}


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def load(job: str, tag: str | None = None) -> dict[int, dict]:
    """Per-fold metrics for one CV job, keyed by fold index.

    Two run-directory conventions exist and both must be matched:
        14562431_cv15f0            correction_cv_gpu.slurm
        14551943_w128_cv5f0        capacity_sweep_gpu.slurm, which tags the width
    The second is why the glob is not `{job}_cv*`: that silently found nothing for a
    capacity job, and "no run directories" reads like the job is missing rather than
    like the pattern is wrong.

    A capacity job holds SEVERAL widths, so `tag` selects one (`--baseline-tag w128`).
    Without it a multi-width job would collapse 20 directories onto 5 fold indices,
    with whichever width sorted last silently winning.
    """
    # `job` may be several ids, comma-separated. A 12 h wall means a 15-fold sweep is
    # routinely finished by a SECOND job that resumes at FOLD_START, and its folds land
    # under the new SLURM_JOB_ID -- so the folds of one logical sweep are split across
    # run directories with different prefixes. Without this, the readout silently
    # reports whichever half you name.
    #     --candidate 14621620,14634553
    jobs = [j.strip() for j in job.split(",") if j.strip()]
    mid = f"_{tag}_" if tag else "_*"
    dirs = sorted(
        d
        for j in jobs
        for d in glob.glob(os.path.join(ML, "runs", f"{j}{mid}cv*f*"))
    )
    if not dirs:
        raise SystemExit(
            f"No run directories for job {job}"
            + (f" with tag {tag!r}" if tag else "")
            + f" under {ML}/runs")

    # Refuse to average across widths in one job -- see the docstring.
    tags = set()
    for d in dirs:
        for j in jobs:
            if m := re.match(rf"{j}_(.+)_cv\d+f\d+$", os.path.basename(d)):
                tags.add(m.group(1))
    if len(tags) > 1:
        raise SystemExit(
            f"Job {job} holds several configurations {sorted(tags)}. Pass "
            f"--baseline-tag/--candidate-tag to pick one, e.g. --baseline-tag "
            f"{sorted(tags)[0]}.")

    held, config = {}, None
    for j in jobs:
        # One log per job id, so a resumed sweep needs every job's log read -- the
        # held-out Re for folds 12-14 lives in the RESUMING job's log, not the
        # original's, and without it the partition check below silently degrades.
        # Globbed, not a fixed list: correction_cv_exc.slurm writes cfd-cv-exc-<j>.out
        # and the fixed list quietly missed it, which turns the partition CHECK below
        # into a warning and lets two sweeps be compared without anyone verifying they
        # hold out the same Re -- the one thing this script refuses to do.
        for path in sorted(
            glob.glob(os.path.join(ML, "logs", f"cfd-cv-*-{j}.out"))
            + glob.glob(os.path.join(ML, "logs", f"cfd-capacity-gpu-{j}.out"))
            + glob.glob(os.path.join(ML, "logs", f"cfd-correction-{j}.out"))
        ):
            fold = None
            for ln in open(path, errors="replace"):
                # Two banner formats, and missing the second is not harmless: without a
                # fold number the held-out Re never gets recorded, the partition check
                # below degrades to "cannot check", and a capacity job is exactly the
                # case where the comparison spans two sweeps and most needs checking.
                #     [cv] fold 3/14                      correction_cv_gpu.slurm
                #     [cap] width 256  fold 3  elapsed    capacity_sweep_gpu.slurm
                if m := re.search(r"\[cv\] fold (\d+)/", ln):
                    fold = int(m.group(1))
                elif m := re.search(r"\[cap\] width \S+\s+fold (\d+)\s", ln):
                    fold = int(m.group(1))
                if (m := re.search(r"holding out Re=\[([^\]]*)\]", ln)) and fold is not None:
                    held[fold] = tuple(round(float(x), 6) for x in m.group(1).split(","))
                if config is None and (m := re.search(r"^\[config\] (precision=.*)$", ln)):
                    config = m.group(1).strip()
            break

    out, incomplete = {}, []
    for d in dirs:
        f = int(re.search(r"f(\d+)$", os.path.basename(d)).group(1))
        if f in out:
            raise SystemExit(
                f"fold {f} appears in more than one of {jobs}. Two jobs claiming the "
                f"same fold is ambiguous -- name only the jobs that make up one sweep.")
        sp = os.path.join(d, "shrink.json")
        # A fold STILL TRAINING has a complete best.json holding its best-so-far --
        # the file is rewritten at every improvement -- so it is indistinguishable from
        # a finished fold by content. shrink.json is written once, after the final epoch
        # and the shrink calibration, so its absence means "not finished". Pairing
        # against a mid-training fold compares a 50-epoch model with a 16-epoch one and
        # calls the difference a result: on 2026-08-13 that put snap4 at +0.1134 against
        # snap8, "separated", on the strength of three unfinished folds.
        if not os.path.exists(sp):
            incomplete.append(f)
            continue
        best = json.load(open(os.path.join(d, "best.json")))
        # Keyed by grid rather than positional, so two sweeps with different grid sets
        # can still be compared on the grids they share -- and so the ones they do not
        # share are visible instead of dropped.
        rec = dict(robust=best["improvement_robust"], dAmp=best["amp_log10"],
                   per_grid={g: v["imp_med"] for g, v in best["per_grid"].items()},
                   re=held.get(f),
                   damped=json.load(open(sp))["val_damped"]["improvement_robust"])
        out[f] = rec
    if incomplete:
        print(f"  NOTE {len(incomplete)} fold(s) still training, excluded: "
              f"{sorted(incomplete)}")
    return {"folds": out, "config": config}


def report(name, diffs, n):
    m, s = mean(diffs), sd(diffs)
    se = s / math.sqrt(n)
    t = T95.get(n - 1, 1.96)
    lo, hi = m - t * se, m + t * se
    better = sum(1 for d in diffs if d < 0)
    verdict = ("candidate BETTER" if hi < 0 else
               "candidate WORSE" if lo > 0 else
               "NOT SEPARATED (interval spans 0)")
    print(f"  {name:9s} {m:+.4f} +- {s:.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   "
          f"{better}/{n} better   {verdict}")
    return m, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", required=True, help="job id to compare against")
    ap.add_argument("--candidate", required=True, help="job id under test")
    ap.add_argument("--baseline-tag", default=None,
                    help="run-directory tag when the baseline job holds several "
                         "configurations, e.g. w128 for a capacity sweep")
    ap.add_argument("--candidate-tag", default=None,
                    help="the same, for the candidate job")
    a = ap.parse_args(argv)

    base = load(a.baseline, a.baseline_tag)
    cand = load(a.candidate, a.candidate_tag)
    bf, cf = base["folds"], cand["folds"]
    folds = sorted(set(bf) & set(cf))
    if not folds:
        raise SystemExit("The two jobs share no fold indices.")

    print(f"Paired comparison: {a.candidate} (candidate) against {a.baseline} (baseline)")
    print(f"  baseline  {base['config'] or '(config not in log)'}")
    print(f"  candidate {cand['config'] or '(config not in log)'}")
    print()

    # Refuse to pair across different partitions -- see the SAFETY note above.
    known = [f for f in folds if bf[f]["re"] and cf[f]["re"]]
    clash = [f for f in known if bf[f]["re"] != cf[f]["re"]]
    if clash:
        print("  REFUSING TO PAIR: the two sweeps held out different Re on the same")
        print("  fold index, so differencing per fold compares unlike against unlike.")
        for f in clash[:5]:
            print(f"    fold {f}: baseline {bf[f]['re']}  candidate {cf[f]['re']}")
        raise SystemExit(1)
    if not known:
        print("  WARNING: no held-out Re found in either log, so the partitions could")
        print("  not be checked. Confirm both used the same --cv-folds and --seed.")
    else:
        print(f"  partitions match on {len(known)}/{len(folds)} folds with a logged Re")
    if len(folds) < max(len(bf), len(cf)):
        print(f"  NOTE only {len(folds)} of {max(len(bf), len(cf))} folds are common; "
              f"comparing the intersection")
    print()

    print(f"{'fold':>5} {'held-out Re':>16} {'baseline':>9} {'candidate':>10} {'diff':>9}")
    diffs, ddiffs = [], []
    for f in folds:
        d = cf[f]["robust"] - bf[f]["robust"]
        diffs.append(d)
        if "damped" in bf[f] and "damped" in cf[f]:
            ddiffs.append(cf[f]["damped"] - bf[f]["damped"])
        shown = ",".join(f"{x:g}" for x in (bf[f]["re"] or ())) or "?"
        print(f"{f:>5} {shown:>16} {bf[f]['robust']:>9.4f} {cf[f]['robust']:>10.4f} "
              f"{d:>+9.4f}")

    n = len(folds)
    print("\n  negative = candidate is better (the metric is an error ratio)")
    report("robust", diffs, n)
    if ddiffs:
        report("damped", ddiffs, len(ddiffs))

    raw_sd = sd([bf[f]["robust"] for f in folds])
    print()
    print(f"  unpaired sd {raw_sd:.4f} -> unpaired resolution limit ~{2 * raw_sd:.2f}")
    print(f"  paired   sd {sd(diffs):.4f} -> paired   resolution limit ~{2 * sd(diffs):.2f}")
    if sd(diffs) > 0:
        print(f"  pairing is worth a factor of {raw_sd / sd(diffs):.1f} in resolution here")
    if abs(mean(diffs)) < 2 * raw_sd:
        print(f"  NOTE this difference would NOT have resolved unpaired.")

    # Grids ACTUALLY PRESENT, sorted numerically, not a hardcoded list.
    b_grids = {g for f in folds for g in bf[f]["per_grid"]}
    c_grids = {g for f in folds for g in cf[f]["per_grid"]}
    shared = sorted(b_grids & c_grids, key=int)
    only_b = sorted(b_grids - c_grids, key=int)
    only_c = sorted(c_grids - b_grids, key=int)

    print("\n  per grid, on the grids BOTH sweeps carry")
    print("  (median column is the median over folds; diff is the mean of the paired")
    print("   per-fold differences, so it is not the difference of the two medians)")
    print(f"    {'grid':>6} {'baseline':>9} {'candidate':>10} {'diff':>9} {'better in':>10}")
    for g in shared:
        b = [bf[f]["per_grid"][g] for f in folds]
        c = [cf[f]["per_grid"][g] for f in folds]
        pg = [y - x for x, y in zip(b, c)]
        bm = sorted(b)[len(b) // 2]
        cm = sorted(c)[len(c) // 2]
        print(f"    {g:>6} {bm:>9.3f} {cm:>10.3f} {mean(pg):>+9.4f} "
              f"{sum(1 for d in pg if d < 0):>7}/{n}")

    if only_b or only_c:
        # This is not a footnote. `robust` is a mean over per-grid medians, so a grid
        # present in only one sweep enters that sweep's headline and not the other's:
        # part of the reported difference is then definitional rather than a change in
        # how well the shared grids are corrected. Say so, and show the grid.
        print("\n  NOT SHARED -- these enter one sweep's `robust` and not the other's,")
        print("  so part of the headline difference above is definitional:")
        for g in only_b:
            v = [bf[f]["per_grid"][g] for f in folds]
            print(f"    {g:>6} baseline  only, median {sorted(v)[len(v) // 2]:.3f}")
        for g in only_c:
            v = [cf[f]["per_grid"][g] for f in folds]
            print(f"    {g:>6} candidate only, median {sorted(v)[len(v) // 2]:.3f}")
        # The apples-to-apples number: recompute each side's robust aggregate over the
        # shared grids only, and pair that.
        rb = [mean([bf[f]["per_grid"][g] for g in shared]) for f in folds]
        rc = [mean([cf[f]["per_grid"][g] for g in shared]) for f in folds]
        sd_ = sd([y - x for x, y in zip(rb, rc)])
        print(f"\n  robust recomputed on the {len(shared)} SHARED grids only:")
        print(f"    baseline {mean(rb):.4f}   candidate {mean(rc):.4f}   "
              f"paired diff {mean(rc) - mean(rb):+.4f} +- {sd_:.4f}")
        print("    Compare this with the headline `robust` line: if they disagree, the")
        print("    difference is about which grids are IN the average, not about the")
        print("    correction getting better or worse where both sweeps overlap.")


if __name__ == "__main__":
    main()
