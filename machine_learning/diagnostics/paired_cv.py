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
GRIDS = ["64", "128", "256", "512", "1024"]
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
        for pat in (f"cfd-cv-gpu-{j}.out", f"cfd-capacity-gpu-{j}.out",
                    f"cfd-correction-{j}.out"):
            path = os.path.join(ML, "logs", pat)
            if not os.path.exists(path):
                continue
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

    out = {}
    for d in dirs:
        f = int(re.search(r"f(\d+)$", os.path.basename(d)).group(1))
        if f in out:
            raise SystemExit(
                f"fold {f} appears in more than one of {jobs}. Two jobs claiming the "
                f"same fold is ambiguous -- name only the jobs that make up one sweep.")
        best = json.load(open(os.path.join(d, "best.json")))
        rec = dict(robust=best["improvement_robust"], dAmp=best["amp_log10"],
                   per_grid=[best["per_grid"][g]["imp_med"] for g in GRIDS],
                   re=held.get(f))
        sp = os.path.join(d, "shrink.json")
        if os.path.exists(sp):
            rec["damped"] = json.load(open(sp))["val_damped"]["improvement_robust"]
        out[f] = rec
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

    print("\n  per grid (median improvement, candidate - baseline)")
    print(f"    {'grid':>6} {'baseline':>9} {'candidate':>10} {'diff':>9} {'better in':>10}")
    for i, g in enumerate(GRIDS):
        b = [bf[f]["per_grid"][i] for f in folds]
        c = [cf[f]["per_grid"][i] for f in folds]
        pg = [y - x for x, y in zip(b, c)]
        bm = sorted(b)[len(b) // 2]
        cm = sorted(c)[len(c) // 2]
        print(f"    {g:>6} {bm:>9.3f} {cm:>10.3f} {mean(pg):>+9.4f} "
              f"{sum(1 for d in pg if d < 0):>7}/{n}")


if __name__ == "__main__":
    main()
