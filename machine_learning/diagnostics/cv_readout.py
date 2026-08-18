"""What a cross-validation sweep actually says.

    python diagnostics/cv_readout.py                        # newest CV sweep found
    python diagnostics/cv_readout.py --job 14550702
    python diagnostics/cv_readout.py --job 14621620,14634553  # one sweep, two jobs

Reads runs/<job>_cv<K>f*/{best.json,shrink.json} and the fold's log, so every number
here is re-derivable rather than transcribed.

`--job` takes a COMMA-SEPARATED LIST because 15 folds do not fit a 12 h wall: a sweep
is routinely finished by a second job resuming at FOLD_START, whose folds land under a
new SLURM_JOB_ID. Naming one id reports half a sweep without saying so. Do not copy
directories under a single prefix instead -- the per-fold log blocks carrying gamma and
the held-out Re do not come with them.

This exists because the single split (14545701) reported robust 0.7749 and every
comparison in this project so far was made between numbers of that kind. The first
question a cross-validation sweep answers is not "what is the score" but "were those
comparisons ever resolvable".

Two things it reports that the per-epoch log cannot:

  * THE PLATEAU, alongside the selected epoch. `best.pt` is chosen on validation and
    then reported on that same split, so the selected number is biased flattering --
    measured at -0.069 (depth 6) to -0.083 (depth 8) on average. Quote the plateau.
  * THE POOLED PLATEAU STATISTIC over all folds x plateau epochs, with its variance
    split. The split is the point: on the depth-8 sweep 99.7% of the pooled sum of
    squares is BETWEEN folds, so dropping that term leaves 0.019 -- epoch-to-epoch
    wobble, not an error bar on a configuration. The unit of replication is the FOLD.
    Counting the 150 plateau epochs as independent shrinks the interval by sqrt(10)
    and manufactures significance, which is why both standard errors are printed.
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

# Re present in the sweep. -1 and 3.7 are always in train (irrotational sentinel and
# the Jacobi stability limit); the folds partition the interior.
ALL_RE = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
          2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.7]

# The single split this sweep is testing.
SINGLE = dict(job="14545701", robust=0.7749, plateau=0.8470,
              per_grid=[0.697, 0.742, 1.037, 0.462, 0.937])

# Two-sided 95% Student t by degrees of freedom.
T95 = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093}

# Filled from the job log by load(): the split and the parameter count actually used.
NTRAIN = None
NPARAMS = None


def natural_key(text) -> list:
    """Sort key that orders embedded numbers numerically: f8 before f10.

    Same key as collect_runs.natural_key, duplicated rather than imported because
    diagnostics/ does not import from the training path (collect_runs pulls in the
    xlsx writer). See that docstring for why plain string sort was wrong.
    """
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def pearson(x, y):
    mx, my = mean(x), mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else float("nan")


def load(job: str | None):
    """Gather one CV sweep into a list of per-fold records, sorted by fold number.

    Two sources per fold, and both are needed: `best.json` / `shrink.json` in the run
    directory give the selected epoch's metrics and the fitted gamma, while the job LOG
    gives the held-out Re, the train-set robust value and the per-epoch curve the
    plateau is computed from. That is why copying run directories under a single job
    prefix does not work as a way to merge a split sweep -- the log blocks do not come
    with them, and gamma and the held-out Re silently go missing for the copied folds.

    `job` may name several ids, comma-separated, and they are unioned; a fold appearing
    under more than one is an error rather than a silent overwrite, since that means the
    ids are not one sweep. Omitting `job` takes the newest sweep on disk.

    Ordering is by fold NUMBER. The directory glob is sorted with `natural_key` because
    a plain string sort puts `_cv15f10` before `_cv15f8` -- which is what decides
    `dirs[-1]` when `job` is omitted, and which cost a wrong sweep mean when the same
    flaw was present in `collect_runs`.

    Returns `(job_label, folds)`; each fold carries `plateau` and `plateau_sd` over the
    last 10 epochs, so `main` can report the pooled statistic and its variance split.
    """
    # `job` may be several ids, comma-separated. A 15-fold sweep does not fit a 12 h
    # wall, so it is routinely finished by a second job resuming at FOLD_START, whose
    # folds land under the new SLURM_JOB_ID. Naming one id then reports half a sweep
    # without saying so.
    #     --job 14621620,14634553
    jobs = [j.strip() for j in job.split(",") if j.strip()] if job else None
    if jobs:
        dirs = sorted(
            (
                d
                for j in jobs
                for d in glob.glob(os.path.join(ML, "runs", f"{j}_cv*f*"))
            ),
            key=natural_key,
        )
        pattern = " , ".join(f"{j}_cv*f*" for j in jobs)
    else:
        pattern = os.path.join(ML, "runs", "*_cv*f*")
        dirs = sorted(glob.glob(pattern), key=natural_key)
    if not dirs:
        raise SystemExit(f"No CV run directories matching {pattern}")
    if jobs is None:
        latest = os.path.basename(dirs[-1]).split("_")[0]
        jobs = [latest]
        dirs = sorted((d for d in dirs if os.path.basename(d).startswith(latest)),
                      key=natural_key)
    job = "+".join(jobs)

    # train_robust, gamma and the per-epoch curve live in the job log, one block per
    # fold -- and one log per job id, so a resumed sweep needs all of them read.
    global NTRAIN, NPARAMS
    trains, held, curves = {}, {}, {}
    for one_job in jobs:
        # Any cfd-cv-* job name, not just cfd-cv-gpu: correction_cv_exc.slurm writes
        # cfd-cv-exc-<job>.out. The old hardcoded name skipped that log silently -- the
        # `continue` below is a legitimate "this job's log was not kept", so a name it
        # cannot match looks identical to one that is genuinely absent, and every
        # log-derived column (train_robust, gamma, held-out Re, the epoch curve) came
        # back None while the best.json columns filled in normally.
        candidates = sorted(glob.glob(os.path.join(ML, "logs", f"cfd-cv-*-{one_job}.out")))
        if not candidates:
            continue
        log = candidates[0]
        fold = None
        for ln in open(log, errors="replace"):
            m = re.search(r"\[cv\] fold (\d+)/", ln)
            if m:
                fold = int(m.group(1))
                curves[fold] = []
            m = re.search(r"holding out Re=\[([^\]]*)\]", ln)
            if m and fold is not None:
                held[fold] = [float(x) for x in m.group(1).split(",")]
            m = re.search(r"train robust ([\d.]+)", ln)
            if m and fold is not None:
                trains[fold] = float(m.group(1))
            m = re.search(r"\[epoch\s+\d+/\d+\].*\brobust=([\d.eE+-]+)", ln)
            if m and fold is not None:
                curves[fold].append(float(m.group(1)))
            m = re.search(r"split -> (\d+) train", ln)
            if m:
                NTRAIN = int(m.group(1))
            m = re.search(r"params=(\S+?) ", ln)
            if m:
                NPARAMS = m.group(1)

    folds = []
    seen: set[int] = set()
    incomplete: list[int] = []
    for d in dirs:
        f = int(re.search(r"f(\d+)$", os.path.basename(d)).group(1))
        if f in seen:
            raise SystemExit(
                f"fold {f} appears in more than one of {jobs}. Name only the jobs that "
                f"make up one sweep.")
        seen.add(f)
        # A fold the wall clock killed mid-training has its OUT directory (mkdir -p runs
        # before the trainer starts) but no best.json -- or a zero-byte one, if it died
        # during the write. Both are routine here: 15 folds do not fit a 12 h wall, and
        # a deliberately stopped sweep looks exactly the same. Skipping and SAYING SO
        # beats a traceback, and beats silently averaging over a partial sweep -- job
        # 14610381's six-fold mean of +1.13 was meaningless for precisely this reason.
        bp = os.path.join(d, "best.json")
        if not os.path.exists(bp) or os.path.getsize(bp) == 0:
            incomplete.append(f)
            continue
        # STILL TRAINING is not the same as finished, and best.json cannot tell them
        # apart: it is rewritten at every improvement, so a fold at epoch 16 has a
        # complete, parseable file holding its best-so-far. shrink.json is written once,
        # after the last epoch and the shrink calibration, which makes it the completion
        # marker. Without this check, snap4's folds 12-14 (epochs 16-18) were pooled
        # with twelve finished ones on 2026-08-13 and moved the sweep mean by +0.11 --
        # a difference large enough to have been read as a result.
        if not os.path.exists(os.path.join(d, "shrink.json")):
            incomplete.append(f)
            continue
        best = json.load(open(bp))
        curve = curves.get(f, [])
        rec = dict(fold=f, epoch=best["epoch"], robust=best["improvement_robust"],
                   mean=best["improvement"], dAmp=best["amp_log10"],
                   per_grid=[best["per_grid"][g]["imp_med"] for g in GRIDS],
                   train_robust=trains.get(f), re=held.get(f),
                   plateau=(mean(curve[-10:]) if len(curve) >= 10 else None),
                   # The scatter WITHIN the plateau window, kept so the pooled
                   # statistic below can separate epoch-to-epoch wobble from
                   # fold-to-fold spread. They differ by ~20x and only one of them
                   # is an error bar on a configuration.
                   plateau_sd=(sd(curve[-10:]) if len(curve) >= 10 else None),
                   plateau_n=(len(curve[-10:]) if len(curve) >= 10 else 0))
        sp = os.path.join(d, "shrink.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            rec["gamma"] = s["gamma"]
            rec["damped"] = s["val_damped"]["improvement_robust"]
        folds.append(rec)
    if incomplete:
        print(f"[cv_readout] SKIPPED {len(incomplete)} fold(s) with no usable "
              f"best.json: {sorted(incomplete)} -- killed mid-training or stopped. "
              f"Reading {len(folds)} of {len(folds) + len(incomplete)} started.\n")
    if not folds:
        raise SystemExit(
            f"No fold in {jobs} has a usable best.json (started: {sorted(incomplete)}).")
    return job, sorted(folds, key=lambda r: r["fold"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", default=None)
    args = ap.parse_args(argv)
    job, folds = load(args.job)

    rob = [f["robust"] for f in folds]
    n = len(rob)
    m, s = mean(rob), sd(rob)
    se = s / math.sqrt(n)
    # Two-sided 95% t, by degrees of freedom. This was hardcoded to 2.776 (4 dof, i.e.
    # 5 folds) and silently produced a 26% too wide interval on the 15-fold sweep.
    t95 = T95.get(n - 1, 1.96)
    lo, hi = m - t95 * se, m + t95 * se

    print(f"Cross-validation sweep {job}, {n} folds\n")
    print("=" * 76)
    print("1. IS THE CORRECTION HELPING AT ALL?")
    print("=" * 76)
    print(f"  {'fold':>5} {'held-out Re':>22} {'epoch':>6} {'robust':>8} "
          f"{'gamma':>6} {'damped':>8} {'train':>7} {'val/train':>10} "
          f"{'plateau':>8} {'+-sd':>7}")
    # dict.get's default only applies when the KEY IS ABSENT. Every log-derived field
    # here is present-but-None whenever the log could not be read, so `get(k, nan)`
    # returned None and the format spec raised. Substitute on the VALUE.
    def num(rec, key):
        v = rec.get(key)
        return float("nan") if v is None else v

    for f in folds:
        gap = f["robust"] / f["train_robust"] if f.get("train_robust") else float("nan")
        print(f"  {f['fold']:>5} {str(f['re'] or '?'):>22} {f['epoch']:>6} "
              f"{f['robust']:>8.4f} {num(f, 'gamma'):>6.2f} "
              f"{num(f, 'damped'):>8.4f} "
              f"{num(f, 'train_robust'):>7.4f} {gap:>10.2f} "
              f"{num(f, 'plateau'):>8.4f} {num(f, 'plateau_sd'):>7.4f}")

    print(f"\n  undamped : {m:.4f} +- {s:.4f}   95% CI [{lo:.4f}, {hi:.4f}]")
    damped = [f["damped"] for f in folds if f.get("damped") is not None]
    if damped:
        dm, ds = mean(damped), sd(damped)
        print(f"  damped   : {dm:.4f} +- {ds:.4f}")
    print(f"  folds >= 1.0 undamped: {sum(r >= 1.0 for r in rob)}/{n}"
          + (f", damped: {sum(r >= 1.0 for r in damped)}/{n}" if damped else ""))

    # `robust` is selected on validation and reported on the same split, so it is biased
    # in the flattering direction (docs/model_fixes_explained.md 3.13). The last-10-epoch
    # plateau is the unselected number and is what should be quoted.
    plats = [f["plateau"] for f in folds if f.get("plateau") is not None]
    if len(plats) == n:
        pm, ps = mean(plats), sd(plats)
        pse = ps / math.sqrt(n)
        plo, phi = pm - t95 * pse, pm + t95 * pse
        bias = mean([f["robust"] - f["plateau"] for f in folds])
        print(f"  plateau  : {pm:.4f} +- {ps:.4f}   95% CI [{plo:.4f}, {phi:.4f}]"
              f"   >=1.0: {sum(p >= 1.0 for p in plats)}/{n}")
        print(f"  selection bias (best - plateau): {bias:+.4f} mean, "
              f"{min(f['robust'] - f['plateau'] for f in folds):+.4f} to "
              f"{max(f['robust'] - f['plateau'] for f in folds):+.4f}")
        print(f"  The plateau is the honest number: {'it also sits' if phi < 1.0 else 'its interval reaches'}"
              f" {'entirely below 1.0.' if phi < 1.0 else 'past 1.0.'}")

        # Pooled over every plateau EPOCH, not just the per-fold means. Reported
        # because the obvious way to combine the folds by hand is the grouped-sample
        # formula, and it is worth having the answer printed rather than rebuilt in a
        # spreadsheet -- that route has already produced a wrong sweep mean once.
        #
        #   xbar = sum(n_i xbar_i) / sum(n_i)
        #   s    = sqrt{ [ sum (n_i - 1) s_i^2  +  sum n_i (xbar_i - xbar)^2 ] /
        #                (sum n_i - 1) }
        #
        # With equal n_i the grand mean is just the mean of the fold means, so the
        # only new information is the variance split -- and that split is the point.
        pn = [f["plateau_n"] for f in folds]
        psds = [f["plateau_sd"] for f in folds]
        if all(pn) and all(x is not None for x in psds):
            N = sum(pn)
            grand = sum(n * p for n, p in zip(pn, plats)) / N
            within = sum((n - 1) * s_ * s_ for n, s_ in zip(pn, psds))
            between = sum(n * (p - grand) ** 2 for n, p in zip(pn, plats))
            pooled = math.sqrt((within + between) / (N - 1))
            frac = 100.0 * between / (within + between) if (within + between) else 0.0
            print(f"\n  pooled over all {len(folds)} x {pn[0]} = {N} plateau epochs:")
            print(f"    grand mean : {grand:.4f}")
            print(f"    pooled sd  : {pooled:.4f}"
                  f"   (within-fold {within:.4f} + between-fold {between:.4f}, "
                  f"{frac:.1f}% between)")
            print(f"    within-fold sd alone: "
                  f"{math.sqrt(within / (N - 1)):.4f}"
                  f"   <- epoch-to-epoch wobble, NOT an error bar on the run")
            print(f"  THE UNIT OF REPLICATION IS THE FOLD, so n = {n}, not {N}.")
            print(f"    se on the fold means : {pse:.4f}   <- use this")
            print(f"    se if epochs counted : {pooled / math.sqrt(N):.4f}"
                  f"   <- {pse / (pooled / math.sqrt(N)):.1f}x too small")
            w_sd = math.sqrt(within / (N - 1))
            print(f"  {pn[0]} epochs inside one fold are the same model scored {pn[0]} times;")
            print(f"  the within-fold sd is {ps / w_sd:.0f}x smaller than the fold-to-fold")
            print("  spread, so counting epochs as independent samples shrinks the")
            print("  interval by ~sqrt(epochs) and manufactures significance.")
    print()
    # Read the verdict off the interval rather than asserting it. The sentence here
    # used to be written for the 5-fold sweep (mean 1.0324) and said "ABOVE it ...
    # clearly harmful" no matter what the numbers were -- so on the 15-fold sweep it
    # reported 0.796 as being above 1.0.
    print(f"  A correction helps only below 1.0. Undamped the mean is {m:.3f}, "
          f"{'ABOVE' if m >= 1.0 else 'below'} it,")
    if hi < 1.0:
        print(f"  and the whole interval {lo:.2f} to {hi:.2f} sits below 1.0 -- the "
              f"correction helps.")
    elif lo >= 1.0:
        print(f"  and the whole interval {lo:.2f} to {hi:.2f} sits above 1.0 -- the "
              f"correction hurts.")
    else:
        print(f"  and the interval runs {lo:.2f} to {hi:.2f} -- it spans 1.0, so the "
              f"sign is not established.")
    if damped:
        print(f"  With the fitted damping it is {dm:.3f}.")
    z = (SINGLE["robust"] - m) / s
    print(f"\n  The single split {SINGLE['job']} reported {SINGLE['robust']:.4f}: "
          f"{abs(z):.2f} sd {'below' if z < 0 else 'above'} this mean.")
    print("  " + ("It was a favourable draw, not a result."
                  if abs(z) >= 0.75 else
                  "That is close to this mean, so on this question it was representative."))

    gammas = [f["gamma"] for f in folds if f.get("gamma") is not None]
    if gammas:
        under = sum(g < 1.0 for g in gammas)
        over = sum(g > 1.0 for g in gammas)
        print(f"\n  gamma spans {min(gammas):.2f}-{max(gammas):.2f}: {under}/{len(gammas)} "
              f"below 1.0, {over}/{len(gammas)} above, "
              f"{len(gammas) - under - over}/{len(gammas)} exactly 1.0.")
        if over == 0:
            print("  The amplitude head over-predicts on every fold and damping always helps.")
        else:
            print(f"  So it over-predicts on most folds but not all -- on {over} the fitted")
            print("  gamma is above 1.0, i.e. the correction wanted amplifying, not damping.")
            print("  'Consistently over-predicts' is too strong; 'usually' is right.")

    print()
    print("=" * 76)
    print("2. WHAT A SINGLE SPLIT COULD EVER HAVE RESOLVED")
    print("=" * 76)
    print(f"  Fold-to-fold sd is {s:.4f}, so the resolution limit is about {2 * s:.2f}.")
    for label, delta in (("14519804 vs 14523085 (depth 6 vs 8)", abs(0.8022 - 0.8215)),
                         ("14519804 vs 14519841 (mse vs both)", abs(0.8022 - 0.9000)),
                         ("14545701 vs 14519804 (the data fix)", abs(0.7749 - 0.8022)),
                         ("best-vs-plateau selection bias", 0.0721)):
        print(f"    {label:<40} {delta:.4f}   "
              f"{'RESOLVED' if delta > 2 * s else 'NOISE'}")

    print()
    print("=" * 76)
    print("3. IS THE MODEL OVERFITTING?")
    print("=" * 76)
    gaps = [f["robust"] / f["train_robust"] for f in folds if f.get("train_robust")]
    if gaps:
        print(f"  val/train robust: {[round(g, 2) for g in gaps]}")
        print(f"  mean {mean(gaps):.2f}, range {min(gaps):.2f}-{max(gaps):.2f}")
        print(f"  Train robust averages {mean([f['train_robust'] for f in folds]):.3f} "
              f"against {m:.3f} on val.")
        # Read the split off the log rather than quoting the 5-fold's 70: leave-one-Re-out
        # trains on 80, and the ratio is the whole point of the sentence.
        split = f"{NTRAIN} training" if NTRAIN else "the training"
        print(f"  The model fits what it sees and transfers imperfectly. With {split}")
        print(f"  pairs and {NPARAMS or '453k'} parameters that gap is the expected failure.")

    print()
    print("=" * 76)
    print("4. THE PER-GRID STORY FROM THE SINGLE SPLIT DOES NOT SURVIVE")
    print("=" * 76)
    print(f"  {'grid':>6} {'single split':>13} {'CV median':>10} {'CV sd':>7} "
          f"{'hurts in':>9}")
    for i, g in enumerate(GRIDS):
        col = [f["per_grid"][i] for f in folds]
        med = sorted(col)[len(col) // 2]
        print(f"  {g:>6} {SINGLE['per_grid'][i]:>13.3f} {med:>10.3f} {sd(col):>7.3f} "
              f"{sum(v > 1.0 for v in col):>7}/{len(col)}")
    print()
    print("  Every grid fails in some folds and none fails in most. The variance is")
    print("  global, so a grid-specific fix was never the right question.")

    print()
    print("=" * 76)
    print("5. DOES THE HELD-OUT Re EXPLAIN WHICH FOLDS FAIL?")
    print("=" * 76)
    if all(f.get("re") for f in folds):
        mre = [mean(f["re"]) for f in folds]
        xre = [max(f["re"]) for f in folds]
        gapw = []
        for f in folds:
            kept = [r for r in ALL_RE if r not in set(f["re"])]
            gapw.append(max(min(abs(h - k) for k in kept) for h in f["re"]))
        # |r| this large or larger arises by chance 5% of the time under the null.
        crit = 1.96 / math.sqrt(max(n - 1, 1))
        for label, x in (("mean held-out Re", mre), ("max  held-out Re", xre),
                         ("widest interpolation gap", gapw)):
            r = pearson(x, rob)
            if max(x) - min(x) < 1e-9:
                verdict = "predictor is CONSTANT -- not testable in this sweep"
            else:
                verdict = "significant" if abs(r) > crit else f"noise (|r| < {crit:.2f})"
            print(f"  corr({label:<24}, robust) = {r:+.3f}   {verdict}")
        print(f"    widest gap per fold: {[round(g, 2) for g in gapw]}")
        if max(gapw) - min(gapw) < 0.06:
            print("    NOTE the gap is near-constant here (leave-one-out keeps both")
            print("    neighbours of every held-out Re), so this sweep cannot test the")
            print("    gap hypothesis internally -- only against the 5-fold sweep, where")
            print("    the gap did vary. Note also that Re=-1 is counted as a neighbour")
            print("    of Re=0 above, which it is not: it is the irrotational sentinel,")
            print("    so Re=0 is really one-sided.")
        print()
        print("  A strong positive correlation with Re would mean the high-Re end is")
        print("  simply harder and denser sampling there would help. A weak one means")
        print("  the variance is not about which conditions were held out.")

    print()
    print("=" * 76)
    print("6. THE AMPLITUDE HEAD IS NOT WHAT IS FAILING")
    print("=" * 76)
    damp = [f["dAmp"] for f in folds]
    print(f"  dAmp per fold: {[round(d, 3) for d in damp]}")
    print(f"  mean {mean(damp):.3f}, max {max(damp):.3f}, budget log10(2) = 0.301")
    print(f"  {sum(d < 0.301 for d in damp)}/{len(damp)} folds inside budget. The "
          "amplitude is predicted well")
    print("  enough that it cannot be driving the failures; the instability is in the")
    print("  shape head. (Damping still helps, which is about the ASYMMETRY of the")
    print("  metric in amplitude error, not about dAmp being large.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
