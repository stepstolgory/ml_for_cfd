"""Build a spreadsheet record of every ML training run from the logs on disk.

    python collect_runs.py                      # -> ../docs/ml_run_log.xlsx
    python collect_runs.py --out somewhere.xlsx
    python collect_runs.py --csv                # also drop a plain CSV alongside

The point is that this is REGENERABLE. The .out logs under machine_learning/logs are
tracked in git precisely because they are the experiment record (see .gitignore), so
rerunning this after a new job rebuilds the table from source rather than from anyone's
notes. Nothing here is typed in by hand except the dataset provenance table at the
bottom, which records facts about the sweeps that the training logs cannot know.

Values are written as literals, not formulas: every column is a measurement read out of
a finished job, so there is no input a formula could recalculate from. The one thing to
be careful of is that the log format drifted over time -- early runs predate the
improvement ratio, the robust aggregate, the amplitude head and even the line recording
which dataset was used -- so missing cells are genuinely missing, not zero.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
RUNS = os.path.join(HERE, "runs")
DEFAULT_OUT = os.path.join(HERE, "..", "docs", "ml_run_log.xlsx")
# Only used to compare an index's mtime against a transfer result's, on the Transfer
# sheet. Resolved the same way config.py does it, but WITHOUT importing config: that
# would pull the training path's imports into a script the ARCHER2 venv runs with
# pandas present, which is the numpy-ABI collision test_final.py exists to prevent.
DATASETS_DIR = os.path.join(HERE, "..", "data", "datasets")


# ---------------------------------------------------------------------------
# Dataset provenance -- the one hand-maintained table. The training logs record
# WHICH sweep was used but nothing about whether that sweep was sound, and three of
# the four had a defect that invalidates the absolute numbers of runs trained on them.
# ---------------------------------------------------------------------------
DATASETS = {
    "dataset_5e6": dict(
        trust="Superseded",
        summary="Early sweep with a 5e6 iteration cap.",
        detail="Coarse grids are white rounding noise (residual autocorrelation -0.07), "
        "so the correction target there is not learnable at all.",
    ),
    "dataset_converged": dict(
        trust="NOT quotable",
        summary="DP reference never converged at >=512^2.",
        detail="At 1024^2 the DP field sits 3.7x further from truth than the SP->DP gap "
        "it is supposed to define, so the training target is dominated by the "
        "reference's own error. The apparent amplitude bimodality in these runs "
        "was an artefact of where DP happened to stop (corr -0.84 with DP "
        "iteration count, -0.12 with SP). Relative comparisons between runs on "
        "this sweep are still meaningful; absolute numbers are not.",
    ),
    "dataset_dpconv": dict(
        trust="Partly repaired",
        summary="DP fixed (point mode, 1e-11); SP still stopping early at 1024^2.",
        detail="5 of 17 SP runs at 1024^2 stopped 3-5x early on a window-mode plateau, "
        "because the window threshold grows as N^2 and the fixed window width "
        "fired on the decay curve.",
    ),
    "dataset_spdpconv": dict(
        trust="Superseded",
        summary="Both convergence bugs fixed",
        detail="Residual ladder is a clean ~4x per doubling (5/20/95/458/1928/5459 eps "
        "for 32..1024). Amplitude sigma at 1024^2 is 0.262 against 0.915 before, "
        "inside the log10(2)=0.30 budget. DPtime/SPtime rises 0.11/0.36/0.78/"
        "1.71/2.45/2.76 across grids, versus a flat ~1.1 on the broken data.",
    ),
    "dataset_snap8": dict(
        trust="Current",
        summary="Contains zeta fields and 8 extra snapshots. Use this one.",
        detail="Takes a long time to run, prefer the dataset_snap3 dataset for non-final runs.",
    ),
    "dataset_snap3": dict(
        trust="Current",
        summary="Contains zeta fields and 3 extra snapshots. Use this one.",
        detail="Much shorter to run, snapshots seem to help.",
    ),
    # --- transfer TEST sets. Never trained on; scored zero-shot with
    # analyse_checkpoint.py --test-dataset. "Test set" rather than "Current" so a
    # training run against one of these stands out in the log as a mistake.
    "dataset_midscale": dict(
        trust="Test set",
        summary="Unseen grid sizes, everything else held fixed. The clean one.",
        detail="MBASE=32 at scales 3/6/12/24 -> grids 96/192/384/768, none a power of "
        "two and all interior to the trained range. Its (grid, eff_re) coverage sits "
        "exactly ON the training envelope, ratio 1.00 at every grid, so nothing but "
        "the grid size moves. Acceptance passes. Two caveats: run at NSNAP=3 by "
        "accident (costs disk, nothing else -- snapshot rows are excluded from "
        "evaluation and the converged rows' snap_error comes from single_error "
        "either way), and run 80 (Re=0.25, 768^2) stopped early at 0.28x the cohort "
        "median iterations. Repair it or drop Re=0.25 when scoring.",
    ),
    "dataset_mbase24": dict(
        trust="Test set",
        summary="A GEOMETRY sweep, not the box-size sweep it was built as.",
        detail="MBASE=24 was run with the default 32-base hole parameters, which are "
        "in base units too -- so every hole moved and widened in relative terms: "
        "bottom hole at 0.417 of the box instead of 0.3125, and 33% wider. Measured "
        "relL2 0.4939 from the training geometry, larger than the whole trained Re "
        "span (0.3688). Usable as a Level 3 geometry test set; a failure on it CANNOT "
        "be read as a conditioning result. Runs 92 (Re=1.0) and 116 (Re=2.5) at 768^2 "
        "stopped early. See diagnostics/geometry_span.py, part 4.",
    ),
    "dataset_mbase24_fixed": dict(
        trust="Test set",
        summary="dataset_mbase24 with runs 92 and 116 repaired and spliced back.",
        detail="Built with ONLY_RUNS at WINDOWSIZE_BASE=40000 and merged by "
        "merge_sp_repair.py. Still a GEOMETRY sweep, not a box-size one -- see "
        "dataset_mbase24. Zero-shot from 14621620_cv15f0: ROBUST 1.3242 against a "
        "0.3783 validation, 22/68 pairs improving. The repair changed the score by "
        "0.0018 (1.3300 -> 1.3318 on the 14634553_cv15f13 checkpoint), so the early "
        "stops were never what made this sweep hard.",
    ),
    "dataset_midscale_fixed": dict(
        trust="Test set",
        summary="dataset_midscale with run 80 repaired. THE ONE THAT TRANSFERS.",
        detail="Zero-shot from 14621620_cv15f0: ROBUST 0.4058 against a 0.3783 "
        "validation -- a gap of +0.0275 on grids 96/192/384/768, none of which the "
        "model was trained on. 56/68 pairs improve. Reproduced on two further "
        "checkpoints (0.4336 and 0.4136). Unseen GRID SIZE is not what breaks this "
        "model.",
    ),
    "dataset_geomfar": dict(
        trust="Test set",
        summary="Level 3 geometry: holes moved apart (BBASE=2, HBASE=25).",
        detail="Zero-shot from 14621620_cv15f0: ROBUST 1.0191, 42/85 pairs improving "
        "-- i.e. no better than predicting nothing, on average. Splits hard by regime: "
        "median 0.306 at Re=-1 against 1.018 at Re>=0.",
    ),
    "dataset_geomwide": dict(
        trust="Test set",
        summary="Level 3 geometry: holes moved AND resized (BBASE=16 HBASE=8 "
        "WRBASE=3 WBBASE=8).",
        detail="The hardest of the three, as intended: ROBUST 1.4222, 31/85 pairs "
        "improving, median 0.363 at Re=-1 against 1.450 at Re>=0.",
    ),
    "dataset_vinfill2": dict(
        trust="Test set",
        summary="Inflow speed doubled (V_INFILL=2), Re <= 1.8.",
        detail="Re capped at 1.8 because the Jacobi ceiling halves when the inflow "
        "speed doubles -- measured stable at 1.85 and NaN from 1.90 (v=1 control: "
        "stable at 3.7, NaN at 4.5). Zero-shot ROBUST 1.2430, 22/50 improving, and "
        "the same regime split: 0.112 at Re=-1 against 1.255 at Re>=0. Index it with "
        "--key-v-infill so its rows do not key identically to a v=1 sweep.",
    ),
}

# ---------------------------------------------------------------------------
# Oracle decomposition, from analyse_checkpoint.py. Hand-recorded because producing it
# needs the checkpoint, the dataset and a forward pass, which is far heavier than
# parsing logs -- reproduce with:
#
#     python analyse_checkpoint.py runs/<jobid>_<tag>/best.pt --split both
#
# It answers the question the training log cannot: WHICH HEAD is the binding
# constraint. Each row substitutes one head with its true value and re-scores, so
# "true amp" is the shape head alone and "true shape" is the amplitude head alone. The
# gap from "actual" is that head's marginal value. Reading only one of the two is how
# I previously concluded the amplitude head was the bottleneck when it was the shape
# head -- one arm of a comparison is not a ranking.
# ---------------------------------------------------------------------------
DECOMPOSITION = [
    dict(
        job="14545701",
        split="val (20)",
        dataset="dataset_spdpconv",
        actual=[0.697, 0.742, 1.037, 0.462, 0.937],
        actual_robust=0.775,
        true_amp=[0.594, 0.445, 0.627, 0.395, 0.731],
        true_amp_robust=0.558,
        true_shape=[0.247, 0.532, 0.753, 0.305, 0.372],
        true_shape_robust=0.442,
        marg_amp=0.217,
        marg_shape=0.333,
    ),
    dict(
        job="14545701",
        split="train (65)",
        dataset="dataset_spdpconv",
        actual=[0.513, 0.681, 0.495, 0.528, 0.530],
        actual_robust=0.549,
        true_amp=[0.515, 0.471, 0.368, 0.486, 0.458],
        true_amp_robust=0.460,
        true_shape=[0.142, 0.406, 0.442, 0.356, 0.405],
        true_shape_robust=0.350,
        marg_amp=0.090,
        marg_shape=0.199,
    ),
    dict(
        job="14519804",
        split="val (20)",
        dataset="dataset_converged",
        actual=[None] * 5,
        actual_robust=0.802,
        true_amp=[None] * 5,
        true_amp_robust=None,
        true_shape=[None] * 5,
        true_shape_robust=None,
        marg_amp=0.214,
        marg_shape=0.511,
    ),
]

DECOMP_NOTES = [
    "Shape has been the binding constraint throughout, at about 1.5:1 over amplitude.",
    "14519804 -> 14545701 (broken data -> fixed data) moved shape's marginal value "
    "0.511 -> 0.333 while amplitude's stayed flat at 0.214 -> 0.217. The convergence "
    "fixes improved the SHAPE side; they did not make amplitude matter less in "
    "relative terms. A predicted 'hard swing toward shape' did not happen -- the ratio "
    "barely moved.",
    "256^2 INVERTS the global picture: fixing amplitude there gains 0.410 (1.037 -> "
    "0.627) against shape's 0.284 (1.037 -> 0.753), so it is the one grid where the "
    "amplitude head is the limit.",
    "256^2 is a generalisation failure, not a capacity one: 0.495 on train against "
    "1.037 on val, a 2.1x gap and the worst of any grid. 512^2 does the opposite and "
    "scores BETTER on val (0.462) than train (0.528).",
    "Cross-dataset deltas are indicative only -- 14519804 trained on the unconverged "
    "dataset_converged.",
    "STALENESS WARNING (2026-08-06): every row above is width 64 on dataset_spdpconv or "
    "dataset_converged, i.e. three model generations behind the current configuration "
    "(width 128, dataset_snap3, --snapshots train). The 1.5:1 shape-over-amplitude "
    "ratio is therefore a claim about the OLD model and has not been re-measured at "
    "width 128. Re-derive before the write-up -- HANDOFF's freeze checklist asks for "
    "exactly this -- with: python analyse_checkpoint.py runs/14621620_cv15f0/best.pt "
    "--split both. It is one forward pass per oracle variant over both splits, so "
    "budget tens of minutes on CPU rather than seconds.",
    "The transfer figure is drawn from the same decomposition: analyse_checkpoint "
    "--test-dataset <sweep> --plot writes the shape/amplitude/combined breakdown for "
    "one pair of a sweep the model never saw, which is the field-level companion to "
    "the Test ROBUST column on the Runs sheet.",
]

TRANSFER_NOTES = [
    "Zero-shot: the checkpoint is scored on a sweep it never trained on, with NO "
    "retraining, keeping the TRAINING rp_stats and amp_stats. Re-standardising on the "
    "test sweep would turn a distribution shift into something that looks like "
    "generalisation.",
    "QUOTE f13. 14634553_cv15f13 is the best fold of the current best sweep and is the "
    "canonical checkpoint. The f0 results this sheet used to carry were removed once f13 "
    "reproduced them; the two agreed closely (geomfar 1.0191 vs 1.0114, vinfill2 1.2430 "
    "vs 1.2433), so the conclusion does not depend on which fold is scored from.",
    "CONTROL: f13 on dataset_spdpconv restricted to its own held-out Re=0.75 returns "
    "ROBUST 0.2676 against a validation 0.2676 -- gap -0.0. That is the check that the "
    "whole path is sound, and it only passes after the sweep is re-indexed: the same "
    "check on f0 read 0.8598 before re-indexing and 0.3783 after, on bit-identical "
    "fields, because an index without a snap_error column feeds the model log10 = -8.",
    "WHAT TRANSFERS AND WHAT DOES NOT. Unseen GRID SIZE transfers: midscale_fixed "
    "(96/192/384/768, none trained on) scores 0.4336 against 0.2676, 54/68 pairs "
    "improving. Unseen GEOMETRY does not: geomfar 1.0114, mbase24_fixed 1.3318, "
    "geomwide 1.5199, all at or above 'predict nothing'. Doubling the inflow speed also "
    "fails, at 1.2433.",
    "THE REGIME SPLIT IS THE MECHANISM, and it was predicted before these runs. At "
    "Re=-1 every sweep transfers (medians 0.103-0.598, geometry included); at Re>=0 "
    "the geometry sweeps fail (1.036-1.496). diagnostics/geometry_span.py measured "
    "exactly this in advance: moving the holes barely changes the irrotational "
    "correction (shape corr +0.99) because it is the box's global Poisson mode, while "
    "at Re>=0 geometry moves the correction about as much as Re does.",
    "IT IS THE SHAPE HEAD THAT FAILS. On every failing sweep the amplitude oracle "
    "barely helps or hurts (geomfar 1.0114 -> 1.0152) while the shape oracle recovers "
    "most of it (-> 0.5718). The model cannot predict the correction's SHAPE on a "
    "geometry it has not seen; its amplitude estimate is not the problem. The "
    "structural reason is that all 408 training rows share one geometry, so no "
    "geometry-conditioning feature could be learned from them -- it would be a constant "
    "column. The fix is multi-geometry TRAINING, not more inputs.",
    "The repair was not what mattered: mbase24 -> mbase24_fixed moved the score by "
    "0.0018 on the same checkpoint. The early-stopped runs were real but marginal.",
]

UNKNOWN_DATASET = dict(
    trust="Not recorded",
    summary="The log predates the [config] dataset= line.",
    detail="config.py's own comment records that job 14489066 trained on "
    "dataset_converged while config.py said dataset_5e6, which is why that line "
    "was added. These runs used 102 unfiltered pairs, consistent with "
    "dataset_converged, but the log does not prove it.",
)


CV_NOTES = [
    "One row per SWEEP; the Runs sheet has one row per FOLD. This is the number a "
    "cross-validation sweep exists to produce, and reading it off a 15-row block by hand "
    "is how fold 9's plateau (0.5275) once got quoted as a sweep mean (0.6147).",
    "QUOTE THE PLATEAU, not Best mean. best.pt is selected on validation and then "
    "reported on that same split, so Best is biased flattering -- the Selection bias "
    "column is exactly that gap, and it is negative on every sweep here.",
    "Jobs are merged into one sweep when they share a configuration AND their fold "
    "indices are disjoint -- which is what a FOLD_START resume produces, since 15 folds "
    "do not fit a 12 h wall. Two runs of the SAME config over the SAME folds are NOT "
    "merged: that is a replication, and 14562431 vs 14567818 is where the paired noise "
    "floor of sigma = 0.019 comes from.",
    "'% between' is the share of the pooled plateau variance that lies BETWEEN folds "
    "rather than within a fold's last 10 epochs. It runs ~99.7%, which is the argument "
    "for the fold being the unit of replication: pooling the epochs as if independent "
    "shrinks the interval by ~sqrt(10) and manufactures significance.",
    "Folds >=1.0 counts folds where the correction made the field WORSE than leaving it "
    "alone. It is the reliability statement the supervisor's framing asks for, and it "
    "matters more than the central value.",
]


def cv_sweeps(recs):
    """One row per cross-validation sweep, merging a resumed job with its parent.

    Returns rows matching the CV summary header. A "sweep" is a set of jobs that share a
    configuration and cover DISJOINT folds -- which is what `FOLD_START` produces when 15
    folds do not fit a 12 h wall. Two complete runs of the same configuration are left
    separate on purpose: they are a replication, not a continuation, and merging them
    would destroy the one measurement that gives the paired noise floor.
    """
    import math
    import re as _re
    import collections
    from collections import defaultdict

    # (base job, K, fold) out of "<job>_cv<K>f<N>"
    folds = []
    for rec in recs:
        m = _re.match(r"^(\d+)_cv(\d+)f(\d+)$", str(rec.get("job_id", "")))
        if not m or rec.get("plateau_robust") in (None, ""):
            continue
        folds.append((m.group(1), int(m.group(2)), int(m.group(3)), rec))
    if not folds:
        return []

    SIG_KEYS = ("dataset", "width", "depth", "padding", "loss", "snapshots", "target",
                "laplacian", "r_sp", "use_params", "convergence", "min_side")

    # A BLANK FIELD IS "NOT RECORDED", NOT "DIFFERENT". The [config] banner gained
    # fields over time, so an older job simply has no `target=` or `snapshots=` line --
    # and 14634553 records target=c where its own parent 14621620 does not. Treating
    # blank as a distinct value split one sweep into two and, worse, split 14567818
    # internally (13 folds blank, 2 populated). Compare only where both are populated.
    def jobsig(rs):
        out = {}
        for k in SIG_KEYS:
            vals = [str(r.get(k, "")) for r in rs if str(r.get(k, "")) != ""]
            if vals:
                out[k] = collections.Counter(vals).most_common(1)[0][0]
        return out

    def compatible(a, b):
        return all(a[k] == b[k] for k in a.keys() & b.keys())

    # Group by base job first -- folds of one job are one configuration by construction.
    by_job = defaultdict(list)
    for base, k, f, rec in folds:
        by_job[(base, k)].append((f, rec))

    sweeps = []
    for (base, k), items in sorted(by_job.items()):
        s = jobsig([r for _, r in items])
        fmap = {f: (base, r) for f, r in items}
        # Merge into an existing sweep only if the configuration is compatible, the K
        # matches, and the folds are DISJOINT. Two complete runs of one configuration
        # are a replication, not a continuation -- 14562431 vs 14567818 is the paired
        # noise floor, and merging them would destroy it.
        for sw in sweeps:
            if sw["k"] == k and compatible(sw["sig"], s) and not (sw["folds"].keys() & fmap.keys()):
                sw["folds"].update(fmap)
                sw["sig"].update(s)
                break
        else:
            sweeps.append({"sig": s, "k": k, "folds": fmap})
    sweeps = [(sw["sig"], sw["k"], sw["folds"]) for sw in sweeps]

    def fnum(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    rows = []
    for s, k, fmap in sweeps:
        recs_in = [r for _, r in fmap.values()]
        jobs = sorted({b for b, _ in fmap.values()})
        best = [x for x in (fnum(r.get("best_robust")) for r in recs_in) if x is not None]
        plat = [x for x in (fnum(r.get("plateau_robust")) for r in recs_in) if x is not None]
        psd = [x for x in (fnum(r.get("plateau_sd")) for r in recs_in) if x is not None]
        if not plat:
            continue
        n = len(plat)
        mean_p = sum(plat) / n
        sd_p = (sum((x - mean_p) ** 2 for x in plat) / (n - 1)) ** 0.5 if n > 1 else 0.0
        mean_b = sum(best) / len(best) if best else None
        sd_b = ((sum((x - mean_b) ** 2 for x in best) / (len(best) - 1)) ** 0.5
                if best and len(best) > 1 else 0.0)
        t95 = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093}.get(n - 1, 1.96)
        half = t95 * sd_p / math.sqrt(n) if n > 1 else 0.0

        # Pooled over folds x plateau epochs, and the share of it that is BETWEEN folds.
        # The within term needs each fold's own plateau sd, hence plateau_sd on the Runs
        # sheet; 10 is the plateau window cv_readout uses.
        m_ep = 10
        within = sum((m_ep - 1) * x * x for x in psd) if psd else 0.0
        between = sum(m_ep * (x - mean_p) ** 2 for x in plat)
        tot = within + between
        N = m_ep * n
        pooled = (tot / (N - 1)) ** 0.5 if N > 1 else 0.0
        pct_between = 100.0 * between / tot if tot else 0.0

        width = s.get("width", "?")
        depth = s.get("depth", "?")
        pad = s.get("padding", "?")
        snap = s.get("snapshots") or "none"
        tgt = s.get("target", "c")
        cfg = f"w{width} d{depth} {pad} snap={snap}"
        if tgt not in ("", "c"):
            cfg += f" tgt={tgt}"
        if str(s.get("use_params", "")).lower() == "false":
            cfg += " no-params"
        if str(s.get("convergence", "")).lower() == "false":
            cfg += " no-conv"
        rows.append([
            "+".join(jobs), s.get("dataset", ""), cfg, f"{n}/{k}",
            round(mean_b, 4) if mean_b is not None else None,
            round(sd_b, 4) if best else None,
            round(mean_p, 4), round(sd_p, 4),
            f"[{mean_p - half:.4f}, {mean_p + half:.4f}]" if n > 1 else "",
            round(pooled, 4), f"{pct_between:.1f}%",
            f"{sum(1 for x in plat if x >= 1.0)}/{n}",
            round(mean_b - mean_p, 4) if mean_b is not None else None,
        ])
    rows.sort(key=lambda r: str(r[0]))
    return rows


def natural_key(text) -> list:
    """Sort key that orders embedded numbers numerically: f8 before f10.

    A plain string sort on `job_id` put `14646356_cv15f10` before
    `14646356_cv15f8`, so a 15-fold sweep finished across two submissions came out
    of `runs()` as folds 0-7, 10-14, 8, 9. Every per-fold number was correct and the
    ROW ORDER was not, which is the worst way for a table to be wrong -- reading the
    last row as a summary is then off by one fold and nothing looks amiss. That
    happened: fold 9's plateau (0.5275) was quoted as the sweep mean (0.6147).

    Types stay comparable by position because re.split with a capturing group always
    alternates non-digit, digit, non-digit, ..., beginning with a (possibly empty)
    non-digit -- so even indices are always str and odd indices always int, and two
    keys can never compare an int against a str at the same index.
    """
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


def _kv(line: str) -> dict[str, str]:
    """Pull key=value tokens out of a log line, ignoring bracketed prefixes."""
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def _f(d: dict, key: str, cast=float):
    v = d.get(key)
    if v is None:
        return None
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


def parse_log(path: str) -> list[dict]:
    """Extract everything recoverable from one .out file, tolerating format drift.

    Returns a LIST because a cross-validation job trains every fold inside a single
    Slurm job (the GPU QoS allows one running job per user), so one log holds several
    independent runs. Treating such a log as one record silently mixes them -- the
    first version of this parser reported a robust value from one fold beside a
    train_robust from another, and the resulting val/train gap was meaningless.
    """
    text = open(path, errors="replace").read()
    all_lines = text.splitlines()
    name = os.path.basename(path)
    job = re.search(r"-(\d+)\.out$", name)
    job_id = job.group(1) if job else name

    # Split on the per-fold banners written by correction_cv_gpu.slurm and
    # capacity_sweep_gpu.slurm. Anything before the first banner is job-level preamble
    # and belongs to no fold.
    #
    # The block id must be the RUN DIRECTORY name, because attach_best_json looks the
    # directory up by it. This used to be built as f"{job_id}_cv5f{fold}" with the 5
    # hardcoded, so the 15-fold sweep produced ids like 14551869_cv5f7 against real
    # directories named 14551869_cv15f7 -- every fold silently lost its best.json, and
    # the label implied the wrong sweep. The cv banner prints the directory it is about
    # to write, so use that and only fall back to reconstructing the name.
    marks = []
    for i, ln in enumerate(all_lines):
        if m := re.match(r"\[cv\] fold (\d+)/(\d+).*?->\s*(\S+)", ln):
            marks.append((i, os.path.basename(m.group(3).rstrip("/"))))
        elif m := re.match(r"\[cv\] fold (\d+)/(\d+)", ln):
            marks.append((i, f"{job_id}_cv{int(m.group(2)) + 1}f{m.group(1)}"))
        # capacity_sweep_gpu.slurm: one (width, fold) run per banner. Without this the
        # whole sweep parses as ONE record and reports one fold's metrics for all of it
        # -- the exact failure the docstring above says this parser exists to prevent.
        elif m := re.match(r"\[cap\] width (\d+)\s+fold (\d+)\s+elapsed", ln):
            marks.append((i, f"{job_id}_w{m.group(1)}_cv5f{m.group(2)}"))
    if marks:
        blocks = []
        for k, (start, bid) in enumerate(marks):
            end = marks[k + 1][0] if k + 1 < len(marks) else len(all_lines)
            blocks.append((bid, all_lines[start:end]))
    elif name.startswith("cfd-cv"):
        # A CV log with NO fold marks has not finished a fold yet. Falling through to
        # the whole-log block below would emit a job-level row, and attach_best_json
        # would then glob runs/<job>_*/best.json and staple the FIRST fold's
        # in-progress robust onto it -- a number with no fold, no dataset and no
        # meaning, sitting in the run log looking quotable. correction_cv_exc.slurm
        # makes this routine rather than rare: it replays each fold's output at GROUP
        # end, so a job in its first group has a banner and nothing else.
        return []
    else:
        blocks = [(job_id, all_lines)]

    return [_parse_block(bid, blines, name, path, job_id) for bid, blines in blocks]


def _parse_block(
    block_id: str, lines: list[str], name: str, path: str, job_id: str
) -> dict:
    text = "\n".join(lines)
    rec: dict = {
        "job_id": block_id,
        "log": name,
        "partition": "GPU" if "-gpu" in name else "CPU",
        "model": (
            "Correction ResNet"
            if name.startswith(("cfd-correction", "cfd-cv"))
            else "CNN classifier"
            if name.startswith("cnn-cfd")
            else "other"
        ),
        "log_mtime": datetime.fromtimestamp(
            os.path.getmtime(path), tz=timezone.utc
        ).strftime("%Y-%m-%d"),
    }

    for ln in lines:
        if ln.startswith("[slurm]"):
            kv = _kv(ln)
            rec.setdefault("epochs", _f(kv, "epochs", int))
            rec.setdefault("lr", kv.get("lr"))
        elif ln.startswith("[config] dataset="):
            rec["dataset"] = _kv(ln).get("dataset")
        elif ln.startswith("[config]"):
            kv = _kv(ln)
            for k in (
                "precision",
                "width",
                "depth",
                "in_ch",
                "params",
                "receptive_field",
                "loss",
                "padding",
                "laplacian",
                "r_sp",
                "target",
                "snapshots",
                "convergence",
                # NOT the same as `params` above, which is the parameter COUNT. This is
                # whether the conditioning planes are fed at all (--no-params).
                "use_params",
            ):
                if k in kv:
                    rec[k] = kv[k]
        elif ln.startswith("[data]") and "runs" in ln:
            m = re.search(r"\[data\]\s+(\d+)\s+runs", ln)
            if m:
                rec["pairs"] = int(m.group(1))
            kv = _kv(ln)
            rec["min_side"] = kv.get("min_side", "").rstrip(")")
            g = re.search(r"grids=\[([^\]]*)\]", ln)
            if g:
                rec["grids"] = g.group(1).replace(" ", "")
        elif "holding out Re=" in ln:
            m = re.search(r"Re=\[([^\]]*)\]", ln)
            if m:
                rec["held_out_re"] = m.group(1).replace(" ", "")
        elif "split ->" in ln:
            m = re.search(r"(\d+)\s+train\s*/\s*(\d+)\s+val", ln)
            if m:
                rec["n_train"], rec["n_val"] = int(m.group(1)), int(m.group(2))
        elif "log10(rms_res/rms_sp)" in ln:
            kv = _kv(ln)
            rec["res_ratio_mean"] = _f(kv, "mean")
            rec["res_ratio_std"] = _f(kv, "std")
        elif ln.startswith("[done]"):
            m = re.search(r"=\s*([\d.]+)", ln)
            if m:
                # The metric behind this line changed: before the robust aggregate
                # existed it was the plain mean. Keep them in separate columns.
                key = "best_robust" if "robust" in ln else "best_mean_legacy"
                rec[key] = float(m.group(1))
        elif ln.startswith("[shrink] fitted"):
            kv = _kv(ln)
            rec["gamma"] = _f(kv, "gamma")
            m = re.search(r"train robust ([\d.]+)", ln)
            if m:
                rec["train_robust"] = float(m.group(1))
        elif ln.startswith("[shrink] val robust"):
            m = re.findall(r"([\d.]+)", ln)
            if len(m) >= 3:
                rec["damped_robust"] = float(m[-2])
        elif ln.startswith("[shrink] val mean"):
            m = re.findall(r"([\d.]+)", ln)
            if len(m) >= 3:
                rec["damped_mean"] = float(m[-2])

    # Fallback provenance: the runs that predate the "[config] dataset=" line still
    # mention the sweep inside any absolute path they print -- job 14484309's
    # FileNotFoundError is the only surviving record that it used dataset_5e6.
    if not rec.get("dataset"):
        seen = re.findall(r"datasets/([A-Za-z0-9_]+)", text)
        if seen:
            rec["dataset"] = max(set(seen), key=seen.count)
            rec["dataset_inferred"] = True

    eps = [ln for ln in lines if ln.startswith("[epoch")]
    if eps:
        # Plateau statistics over the tail of training. These matter because best.pt is
        # SELECTED on the validation robust metric and then that same split is reported,
        # so the headline is biased low by roughly the epoch-to-epoch spread. Job
        # 14545701 reports 0.7749 from epoch 45 while its last ten epochs sit at 0.8445
        # +- 0.002 with the lr driven to zero -- the converged number is the honest one,
        # and the difference is the selection bias, not an improvement.
        tail = [_f(_kv(ln), "robust") for ln in eps[-10:]]
        tail = [v for v in tail if v is not None]
        if len(tail) >= 2:
            m = sum(tail) / len(tail)
            rec["plateau_robust"] = round(m, 4)
            rec["plateau_sd"] = round(
                (sum((v - m) ** 2 for v in tail) / (len(tail) - 1)) ** 0.5, 4
            )
        # Spread over the whole second half says how noisy epoch-to-epoch selection is,
        # which is what a single split cannot distinguish from a real difference.
        half = [_f(_kv(ln), "robust") for ln in eps[len(eps) // 2 :]]
        half = [v for v in half if v is not None]
        if len(half) >= 2:
            rec["robust_min_2ndhalf"] = round(min(half), 4)
            rec["robust_max_2ndhalf"] = round(max(half), 4)

        kv = _kv(eps[-1])
        rec["final_relL2"] = _f(kv, "val_relL2")
        rec["final_mean"] = _f(kv, "val_improvement")
        rec["final_robust"] = _f(kv, "robust")
        rec["final_dAmp"] = _f(kv, "dAmp")
        rec["final_train_loss"] = _f(kv, "train_loss")
        rec["final_val_loss"] = _f(kv, "val_loss")
        m = re.match(r"\[epoch\s+(\d+)/(\d+)\]", eps[-1])
        if m:
            rec["epochs_run"], rec["epochs"] = int(m.group(1)), int(m.group(2))
        secs = [float(s) for s in re.findall(r"\s([\d.]+)s$", "\n".join(eps), re.M)]
        if secs:
            rec["sec_per_epoch"] = round(sum(secs) / len(secs), 1)
        rec["status"] = (
            "completed" if rec.get("epochs_run") == rec.get("epochs") else "TRUNCATED"
        )

    # A Python traceback is the reliable signal that the job died, not the presence of
    # [epoch ...] lines: the CNN classifier logs its epochs through tqdm in a different
    # format and would otherwise be misreported as a failure.
    if "Traceback (most recent call last)" in text:
        rec["status"] = "FAILED"
        # Prefer the exception itself over the srun wrapper's "error: task 0 exited",
        # which says only that something went wrong, not what.
        for ln in reversed(lines):
            if re.match(r"^\s*\w*(Error|Exception)\b.*:", ln):
                rec["failure"] = ln.strip()[:160]
                break
        else:
            for ln in reversed(lines):
                if "error" in ln.lower():
                    rec["failure"] = ln.strip()[:160]
                    break
    elif not eps:
        # No standard epoch lines and no traceback -- it ran, but its metrics are not
        # in the format this parser reads.
        rec["status"] = "completed"

    return rec


def attach_best_json(rec: dict) -> dict:
    """Fold in best.json / shrink.json, which hold the SELECTED epoch, not the last."""
    # Exact match first. A CV job_id is already "<job>_cv5f<N>", and globbing
    # "<job>*" would match all five folds and silently pick whichever sorts first.
    hits = glob.glob(os.path.join(RUNS, rec["job_id"], "best.json"))
    if not hits:
        hits = sorted(glob.glob(os.path.join(RUNS, rec["job_id"] + "_*", "best.json")))
    if len(hits) > 1:
        print(
            f"  WARNING: {rec['job_id']} matches {len(hits)} run dirs; using "
            f"{os.path.dirname(hits[0])}",
            file=sys.stderr,
        )
    if not hits:
        return rec
    rec["run_dir"] = os.path.basename(os.path.dirname(hits[0]))
    with open(hits[0]) as fh:
        b = json.load(fh)
    rec["best_epoch"] = b.get("epoch")
    rec["best_relL2"] = b.get("relL2")
    rec["best_mean"] = b.get("improvement")
    rec["best_dAmp"] = b.get("amp_log10")
    if "improvement_robust" in b:
        rec["best_robust"] = b["improvement_robust"]
    for g, v in (b.get("per_grid") or {}).items():
        rec[f"imp_{g}"] = v.get("imp_med", v.get("imp"))
        rec[f"amp_{g}"] = v.get("amp")
        rec[f"n_{g}"] = v.get("n")

    # test.json, written by cfd_resnet.main() when --test-dataset was given. It sits
    # beside best.json rather than inside it so best.json's schema stays fixed for
    # cv_readout and paired_cv, which read it by key. Absent for every run before
    # 2026-08-04, hence the existence check rather than a default.
    #
    # Read AFTER best.json: test_val_gap needs best_robust, which is set just above.
    tj = os.path.join(os.path.dirname(hits[0]), "test.json")
    if os.path.exists(tj):
        with open(tj) as fh:
            t = json.load(fh)
        rec["test_dataset"] = t.get("test_dataset")
        rec["test_n"] = t.get("n_pairs")
        rec["test_re"] = ",".join(f"{v:g}" for v in (t.get("re_values") or []))[:40]
        rec["test_robust"] = t.get("improvement_robust")
        rec["test_mean"] = t.get("improvement")
        rec["test_dAmp"] = t.get("amp_log10")
        # The headline comparison, computed rather than left to the eye: a test score
        # above the validation one IS the generalisation gap this path exists to
        # measure, and two adjacent columns is how that gets skimmed past.
        if rec.get("best_robust") is not None and rec["test_robust"] is not None:
            rec["test_val_gap"] = round(rec["test_robust"] - rec["best_robust"], 4)

    # transfer_<sweep>.json, written by analyse_checkpoint.py --test-dataset. This is
    # the ZERO-SHOT path -- no retraining -- so it is where the geometry-transfer
    # numbers will come from, and it can be produced long after the run finished.
    # Its "actual" aggregate is the same robust metric best.json reports.
    for tf in sorted(glob.glob(os.path.join(os.path.dirname(hits[0]),
                                            "transfer_*.json"))):
        with open(tf) as fh:
            x = json.load(fh)
        agg = (x.get("aggregate") or {}).get(f"test:{x.get('test_dataset')}") or {}
        if not agg:
            continue
        # Several transfer sweeps per run are possible; keep the first and note the
        # rest rather than silently overwriting.
        if rec.get("test_dataset"):
            rec["notes_extra"] = (rec.get("notes_extra", "")
                                  + f" also transfer:{x['test_dataset']}")
            continue
        rec["test_dataset"] = x.get("test_dataset")
        rec["test_n"] = x.get("n_pairs")
        rec["test_re"] = ",".join(f"{v:g}" for v in (x.get("re_values") or []))[:40]
        rec["test_robust"] = round(agg["actual"], 4)
        if rec.get("best_robust") is not None:
            rec["test_val_gap"] = round(rec["test_robust"] - rec["best_robust"], 4)

    # Train-vs-val gap. train_robust comes from the [shrink] line, val from best.json,
    # and the ratio separates the two failure modes: bad on both is underfitting (more
    # capacity or a longer schedule), good on train and bad on val is a generalisation
    # failure, where more capacity makes it worse.
    tr, va = rec.get("train_robust"), rec.get("best_robust")
    if isinstance(tr, float) and isinstance(va, float) and tr > 0:
        rec["train_val_gap"] = round(va / tr, 3)
    return rec


GRIDS = ["64", "128", "256", "512", "1024"]

COLUMNS = [
    ("job_id", "Job ID", 11),
    ("log_mtime", "Log date", 11),
    ("model", "Model", 18),
    ("partition", "Part.", 7),
    ("status", "Status", 11),
    ("dataset", "Dataset", 19),
    ("trust", "Dataset trust", 16),
    ("width", "Width", 7),
    ("depth", "Depth", 7),
    ("params", "Params", 8),
    ("padding", "Padding", 10),
    ("loss", "Loss", 7),
    ("laplacian", "Laplacian", 10),
    ("r_sp", "r_sp", 7),
    ("convergence", "Convergence", 13),
    ("use_params", "Params fed", 11),
    ("snapshots", "Snapshots", 12),
    ("target", "Target", 10),
    ("receptive_field", "RF", 6),
    ("pairs", "Pairs", 7),
    ("min_side", "Min side", 9),
    ("n_train", "Train", 7),
    ("n_val", "Val", 6),
    ("held_out_re", "Held-out Re", 20),
    ("epochs_run", "Epochs", 8),
    ("sec_per_epoch", "s/epoch", 9),
    ("best_epoch", "Best ep.", 9),
    ("best_robust", "Best ROBUST", 12),
    ("best_mean", "Best mean", 11),
    ("best_relL2", "Best relL2", 11),
    ("best_dAmp", "Best dAmp", 11),
    ("train_robust", "Train robust", 13),
    ("train_val_gap", "Val/Train gap", 14),
    ("plateau_robust", "Plateau robust", 15),
    ("plateau_sd", "Plateau sd", 11),
    ("robust_min_2ndhalf", "Min (2nd half)", 14),
    ("robust_max_2ndhalf", "Max (2nd half)", 14),
    ("gamma", "Gamma", 8),
    ("damped_robust", "Damped robust", 14),
    ("damped_mean", "Damped mean", 12),
    ("final_robust", "Final robust", 13),
    ("final_mean", "Final mean", 11),
    ("final_relL2", "Final relL2", 12),
    ("final_dAmp", "Final dAmp", 11),
    ("res_ratio_mean", "log10 res/sp mean", 18),
    ("res_ratio_std", "log10 res/sp std", 17),
    # Held-out sweep (--test-dataset). Blank for every run that did not test.
    ("test_dataset", "Test sweep", 20),
    ("test_n", "Test n", 8),
    ("test_re", "Test Re", 22),
    ("test_robust", "Test ROBUST", 12),
    ("test_mean", "Test mean", 11),
    ("test_dAmp", "Test dAmp", 11),
    ("test_val_gap", "Test-val gap", 13),
    ("notes", "Notes", 60),
]


def build_notes(rec: dict) -> str:
    out = []
    if rec.get("model") != "Correction ResNet":
        out.append(
            f"{rec.get('model')} run -- a different task, so its metrics are "
            "not comparable with the correction runs below/above."
        )
        return " ".join(out)
    if rec.get("status") == "FAILED":
        where = (
            f"Ran to epoch {rec['epochs_run']} of {rec.get('epochs')}, then died. "
            if rec.get("epochs_run")
            else "Did not train. "
        )
        out.append(where + rec.get("failure", ""))
    if rec.get("status") == "TRUNCATED":
        out.append(f"Stopped at epoch {rec.get('epochs_run')} of {rec.get('epochs')}.")
    if not rec.get("dataset"):
        out.append("Dataset not recorded in the log.")
    elif rec.get("dataset_inferred"):
        out.append(
            f"Dataset ({rec['dataset']}) INFERRED from a path in the log, not "
            "from a [config] line."
        )
    if isinstance(rec.get("final_relL2"), float) and rec["final_relL2"] > 2:
        out.append(
            f"DIVERGED (final relL2 {rec['final_relL2']:.1f}); predates the "
            "per-sample RMS normalisation."
        )
    if rec.get("best_robust") is None and rec.get("best_mean_legacy") is not None:
        out.append(
            f"Predates the robust aggregate; [done] value was the plain mean "
            f"({rec['best_mean_legacy']})."
        )
    if (
        rec.get("best_robust") is None
        and rec.get("best_mean_legacy") is None
        and rec.get("status") not in ("FAILED",)
    ):
        out.append("Predates the improvement ratio; only relL2 was reported.")
    hurt = [
        g
        for g in GRIDS
        if isinstance(rec.get(f"imp_{g}"), (int, float)) and rec[f"imp_{g}"] > 1.0
    ]
    if hurt:
        out.append("Correction HURTS at " + ", ".join(g + "^2" for g in hurt) + ".")
    return " ".join(out)


# Job-name prefixes that are TRAINING runs. logs/ also accumulates utility jobs --
# indexing, acceptance, cache warming, transfer scoring -- and solver sweeps
# (cfd_dataset_*, underscore, so the hyphen here excludes them). Those have no epochs
# and no best.json, and before 2026-08-13 they became rows reading
# "(not recorded) robust=-", padding the run log with jobs that never trained
# anything. The filter is on the job NAME because that is what the #SBATCH --job-name
# of each script sets and the only thing distinguishing them.
TRAINING_LOG_PREFIXES = ("cfd-correction", "cfd-cv", "cfd-capacity", "cnn-cfd")


def collect() -> list[dict]:
    recs, skipped = [], []
    for path in sorted(glob.glob(os.path.join(LOGS, "*.out"))):
        if not os.path.basename(path).startswith(TRAINING_LOG_PREFIXES):
            skipped.append(os.path.basename(path))
            continue
        for rec in parse_log(path):  # a CV job yields one record per fold
            rec = attach_best_json(rec)
            meta = DATASETS.get(rec.get("dataset"), UNKNOWN_DATASET)
            rec["trust"] = meta["trust"]
            rec["notes"] = build_notes(rec)
            recs.append(rec)
    if skipped:
        # Said out loud, not silent: a training log that stops matching the prefixes
        # would vanish from the run log, and a silent skip is how that goes unnoticed.
        print(f"[collect] skipped {len(skipped)} non-training log(s): "
              f"{', '.join(skipped[:6])}{' ...' if len(skipped) > 6 else ''}")
    return sorted(recs, key=lambda r: natural_key(r["job_id"]))


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
FONT = "Arial"


def write_xlsx(recs: list[dict], out: str) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="1F3864")
    head_font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    body = Font(name=FONT, size=10)
    warn = Font(name=FONT, size=10, color="C00000")
    good = Font(name=FONT, size=10, color="006100")

    # ---- Sheet 1: runs -----------------------------------------------------
    ws = wb.active
    ws.title = "Runs"
    for c, (_, label, wdt) in enumerate(COLUMNS, 1):
        cell = ws.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        ws.column_dimensions[get_column_letter(c)].width = wdt
    ws.row_dimensions[1].height = 30

    for r, rec in enumerate(recs, 2):
        for c, (key, _, _) in enumerate(COLUMNS, 1):
            v = rec.get(key)
            cell = ws.cell(r, c, v if v is not None else "")
            cell.font = body
            if key in (
                "best_robust",
                "final_robust",
                "best_mean",
                "final_mean",
                "damped_robust",
                "damped_mean",
                "plateau_robust",
                "train_robust",
                "robust_min_2ndhalf",
                "robust_max_2ndhalf",
            ):
                cell.number_format = "0.0000"
                if isinstance(v, (int, float)):
                    cell.font = warn if v >= 1.0 else good
            elif key in (
                "best_relL2",
                "final_relL2",
                "best_dAmp",
                "final_dAmp",
                "gamma",
                "plateau_sd",
                "res_ratio_mean",
                "res_ratio_std",
            ):
                cell.number_format = "0.000"
            elif key == "train_val_gap":
                cell.number_format = "0.00"
                # Above ~1.3 the model is generalising materially worse than it fits,
                # and adding capacity will widen the gap rather than close it.
                if isinstance(v, (int, float)) and v >= 1.3:
                    cell.font = warn
            elif key == "trust" and v in ("NOT quotable", "Not recorded"):
                cell.font = warn
            elif key == "status" and v != "completed":
                cell.font = warn
            if key == "notes":
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(recs) + 1}"

    # ---- Sheet 2: per-grid -------------------------------------------------
    ws2 = wb.create_sheet("Per-grid")
    hdr = (
        ["Job ID", "Dataset", "Dataset trust", "Best ROBUST"]
        + [f"imp {g}^2" for g in GRIDS]
        + [f"dAmp {g}^2" for g in GRIDS]
        + ["Val samples per grid"]
    )
    widths = [11, 19, 16, 12] + [9] * len(GRIDS) + [10] * len(GRIDS) + [20]
    for c, (label, wdt) in enumerate(zip(hdr, widths), 1):
        cell = ws2.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        ws2.column_dimensions[get_column_letter(c)].width = wdt
    ws2.row_dimensions[1].height = 30

    row = 2
    for rec in recs:
        if not any(rec.get(f"imp_{g}") is not None for g in GRIDS):
            continue
        vals = [
            rec["job_id"],
            rec.get("dataset") or "(not recorded)",
            rec.get("trust"),
            rec.get("best_robust"),
        ]
        for c, v in enumerate(vals, 1):
            cell = ws2.cell(row, c, v if v is not None else "")
            cell.font = body
            if c == 4:
                cell.number_format = "0.0000"
        for i, g in enumerate(GRIDS):
            v = rec.get(f"imp_{g}")
            cell = ws2.cell(row, 5 + i, v if v is not None else "")
            cell.font = body
            cell.number_format = "0.000"
            if isinstance(v, (int, float)):
                cell.font = warn if v > 1.0 else good
        for i, g in enumerate(GRIDS):
            v = rec.get(f"amp_{g}")
            cell = ws2.cell(row, 5 + len(GRIDS) + i, v if v is not None else "")
            cell.font = body
            cell.number_format = "0.000"
            # log10(2) = 0.30 is the budget: above it a PERFECT shape still cannot
            # bring the improvement ratio below 1.0, so the amplitude head alone caps
            # what the grid can achieve.
            if isinstance(v, (int, float)):
                cell.font = warn if v > 0.301 else good
        ns = {rec.get(f"n_{g}") for g in GRIDS if rec.get(f"n_{g}")}
        ws2.cell(
            row, 5 + 2 * len(GRIDS), ", ".join(str(n) for n in sorted(ns)) if ns else ""
        ).font = body
        row += 1
    ws2.cell(
        row + 1,
        1,
        "imp red = the correction makes the field WORSE than not "
        "correcting at all (improvement ratio >= 1.0).",
    ).font = warn
    ws2.cell(
        row + 2,
        1,
        "dAmp red = above the log10(2) = 0.30 budget, where even a "
        "perfect shape cannot get the improvement below 1.0.",
    ).font = warn
    ws2.cell(
        row + 3,
        1,
        "Each value is a MEDIAN over the val samples at that grid -- "
        "see the sample count column before trusting one.",
    ).font = body
    ws2.freeze_panes = "B2"

    # ---- Sheet 3: datasets -------------------------------------------------
    ws3 = wb.create_sheet("Datasets")
    for c, (label, wdt) in enumerate(
        zip(
            ["Dataset", "Status", "Summary", "Detail", "Runs trained on it"],
            [20, 17, 46, 88, 34],
        ),
        1,
    ):
        cell = ws3.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws3.column_dimensions[get_column_letter(c)].width = wdt
    for r, (name, meta) in enumerate(DATASETS.items(), 2):
        users = [x["job_id"] for x in recs if x.get("dataset") == name]
        for c, v in enumerate(
            [
                name,
                meta["trust"],
                meta["summary"],
                meta["detail"],
                ", ".join(users) or "(none)",
            ],
            1,
        ):
            cell = ws3.cell(r, c, v)
            cell.font = warn if (c == 2 and v == "NOT quotable") else body
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    r = len(DATASETS) + 2
    unrec = [x["job_id"] for x in recs if not x.get("dataset")]
    for c, v in enumerate(
        [
            "(not recorded)",
            UNKNOWN_DATASET["trust"],
            UNKNOWN_DATASET["summary"],
            UNKNOWN_DATASET["detail"],
            ", ".join(unrec) or "(none)",
        ],
        1,
    ):
        cell = ws3.cell(r, c, v)
        cell.font = warn if c == 2 else body
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    # ---- Sheet: cross-validation summary ----------------------------------
    # One row per SWEEP, where the Runs sheet has one row per FOLD.
    #
    # This is the number a CV sweep exists to produce, and until now the workbook
    # did not carry it -- so it was being recomputed by hand in Excel, which is
    # precisely how fold 9's plateau (0.5275) once got quoted as a sweep mean
    # (0.6147). Anything recomputed by hand from a 15-row block will eventually be
    # recomputed wrongly; that is the argument for the whole run log being
    # regenerable, and this sheet was the gap in it.
    wsc = wb.create_sheet("CV summary")
    chdr = ["Sweep (job ids)", "Dataset", "Config", "Folds", "Best mean", "Best sd",
            "Plateau mean", "Plateau sd", "Plateau 95% CI", "Pooled sd",
            "% between", "Folds >=1.0", "Selection bias"]
    for c, (label, wdt) in enumerate(
        zip(chdr, [22, 17, 30, 8, 10, 9, 12, 10, 18, 10, 10, 11, 12]), 1
    ):
        cell = wsc.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        wsc.column_dimensions[get_column_letter(c)].width = wdt
    wsc.row_dimensions[1].height = 28

    for r, s in enumerate(cv_sweeps(recs), 2):
        for c, v in enumerate(s, 1):
            cell = wsc.cell(r, c, v)
            cell.font = warn if (c == 12 and v and not str(v).startswith("0/")) else body
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    r = len(cv_sweeps(recs)) + 3
    for note in CV_NOTES:
        cell = wsc.cell(r, 1, note)
        cell.font = body
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        wsc.merge_cells(start_row=r, start_column=1, end_row=r, end_column=13)
        wsc.row_dimensions[r].height = 30
        r += 1

    # ---- Sheet: zero-shot transfer ----------------------------------------
    # One row per (checkpoint, test sweep), read from every transfer_*.json on disk.
    #
    # This sheet exists because the Runs sheet CANNOT carry this. It is keyed on
    # (job, fold), and attach_best_json deliberately keeps only the FIRST
    # transfer_*.json per run, noting the rest -- reasonable when a run had at most one
    # test sweep, and wrong now that the entire Level 3 result set lives on ONE
    # checkpoint. Six transfer results were being surfaced as one row plus a note,
    # which is the same "parsed but not surfaced" failure that hid train_robust.
    wst = wb.create_sheet("Transfer")
    thdr = ["Checkpoint", "Trained on", "Test sweep", "n", "Grids", "Val ROBUST",
            "Test ROBUST", "Gap", "Oracle amp", "Oracle shape", "Improve", "Stale?"]
    for c, (label, wdt) in enumerate(
        zip(thdr, [21, 16, 24, 6, 20, 11, 11, 9, 11, 12, 10, 26]), 1
    ):
        cell = wst.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        wst.column_dimensions[get_column_letter(c)].width = wdt
    wst.row_dimensions[1].height = 28

    tr_rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, "*", "transfer_*.json"))):
        # transfer_chunked.py writes one file per (grid, Re) chunk --
        # transfer_<sweep>__g2048_re0p5.json -- and merges them into
        # transfer_<sweep>.json. The chunks are intermediates: each is a complete,
        # parseable payload for ONE pair, so without this they arrive as nine extra
        # single-pair rows per checkpoint alongside the merged one, and the 2048^2
        # result reads as ten conflicting entries instead of one.
        if "__g" in os.path.basename(p):
            continue
        try:
            with open(p) as fh:
                d = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        ds = d.get("test_dataset")
        agg = (d.get("aggregate") or {}).get(f"test:{ds}")
        if not agg:
            continue
        val = ((d.get("aggregate") or {}).get("val") or {}).get("actual")
        pp = d.get("per_pair") or []
        imp = sum(1 for x in pp if x.get("actual", 9e9) < 1.0)
        # A transfer score computed against an older index is not a measurement: the
        # spdpconv control moved 0.8598 -> 0.3783 on re-index alone, with the SAME
        # weights and bit-identical fields. Flag it rather than let it be quoted.
        idx = os.path.join(DATASETS_DIR, str(ds), "dataset_index.csv")
        stale = os.path.exists(idx) and os.path.getmtime(idx) > os.path.getmtime(p)
        tr_rows.append([
            os.path.basename(os.path.dirname(p)), d.get("trained_on"), ds,
            d.get("n_pairs"),
            ", ".join(str(g) for g in (d.get("grids") or [])),
            round(val, 4) if val is not None else None,
            round(agg["actual"], 4),
            round(agg["actual"] - val, 4) if val is not None else None,
            round(agg.get("true amp"), 4) if agg.get("true amp") is not None else None,
            round(agg.get("true shape"), 4) if agg.get("true shape") is not None else None,
            f"{imp}/{len(pp)}" if pp else "",
            "STALE -- index rewritten after this was scored" if stale else "",
        ])
    for r, row in enumerate(sorted(tr_rows, key=lambda x: (str(x[0]), str(x[2]))), 2):
        for c, v in enumerate(row, 1):
            cell = wst.cell(r, c, v)
            cell.font = warn if (c == 12 and v) or (c == 7 and isinstance(v, float)
                                                    and v >= 1.0) else body
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    r = len(tr_rows) + 3
    for note in TRANSFER_NOTES:
        cell = wst.cell(r, 1, note)
        cell.font = body
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        wst.merge_cells(start_row=r, start_column=1, end_row=r, end_column=12)
        wst.row_dimensions[r].height = 30
        r += 1

    # ---- Sheet 4: oracle decomposition ------------------------------------
    wsd = wb.create_sheet("Decomposition")
    hdr = (
        ["Job ID", "Split", "Dataset", "Variant"]
        + [f"{g}^2" for g in GRIDS]
        + ["ROBUST"]
    )
    for c, (label, wdt) in enumerate(
        zip(hdr, [11, 12, 19, 12] + [9] * len(GRIDS) + [10]), 1
    ):
        cell = wsd.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        wsd.column_dimensions[get_column_letter(c)].width = wdt
    wsd.row_dimensions[1].height = 28

    r = 2
    for d in DECOMPOSITION:
        for label, key, rkey in (
            ("actual", "actual", "actual_robust"),
            ("true amp", "true_amp", "true_amp_robust"),
            ("true shape", "true_shape", "true_shape_robust"),
        ):
            for c, v in enumerate([d["job"], d["split"], d["dataset"], label], 1):
                wsd.cell(r, c, v).font = body
            for i, v in enumerate(d[key]):
                cell = wsd.cell(r, 5 + i, v if v is not None else "")
                cell.font = body
                cell.number_format = "0.000"
                if isinstance(v, (int, float)):
                    cell.font = warn if v > 1.0 else good
            cell = wsd.cell(r, 5 + len(GRIDS), d[rkey] if d[rkey] is not None else "")
            cell.font = Font(name=FONT, size=10, bold=True)
            cell.number_format = "0.000"
            r += 1
        wsd.cell(r, 4, "marginal value").font = Font(name=FONT, size=10, italic=True)
        wsd.cell(r, 5, f"amplitude +{d['marg_amp']:.3f}").font = body
        wsd.cell(r, 7, f"shape +{d['marg_shape']:.3f}").font = body
        wsd.cell(
            r,
            9,
            "-> shape is the limit"
            if d["marg_shape"] > d["marg_amp"]
            else "-> amplitude is the limit",
        ).font = body
        r += 2

    wsd.cell(r, 1, "How to read this").font = Font(name=FONT, size=10, bold=True)
    r += 1
    for line in [
        "Each row substitutes ONE head with its true value and re-scores. "
        "'true amp' is therefore the shape head working alone, and 'true "
        "shape' is the amplitude head alone. The gap from 'actual' is that "
        "head's marginal value -- how much a perfect version of it would buy."
    ] + DECOMP_NOTES:
        cell = wsd.cell(r, 1, line)
        cell.font = body
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        wsd.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
        wsd.row_dimensions[r].height = 30
        r += 1
    cell = wsd.cell(
        r + 1,
        1,
        "Reproduce: python analyse_checkpoint.py "
        "runs/<jobid>_<tag>/best.pt --split both",
    )
    cell.font = Font(name=FONT, size=10, bold=True)

    # ---- Sheet 5: how to read ---------------------------------------------
    ws4 = wb.create_sheet("How to read")
    for c, (label, wdt) in enumerate(zip(["Column", "What it means"], [22, 116]), 1):
        cell = ws4.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        ws4.column_dimensions[get_column_letter(c)].width = wdt
    glossary = [
        (
            "Best ROBUST",
            "THE headline number, and what best.pt is selected on. Median "
            "improvement within each grid, then equal weight across grids. "
            "Below 1.0 the correction helps; at or above 1.0 it makes the "
            "field worse than leaving it alone.",
        ),
        (
            "Best mean",
            "Plain mean of the improvement ratio over all val samples. Differs "
            "from ROBUST when one grid or one sample is an outlier -- a large "
            "gap between the two is itself the warning.",
        ),
        (
            "Final vs Best",
            "'Best' is the selected epoch, 'Final' the last one. Selecting "
            "on val and then reporting that same val split is optimistic: "
            "in job 14545701 the converged plateau sat at ~0.845 while the "
            "selected epoch reported 0.775. Prefer Final when the run has "
            "plateaued, or cross-validate.",
        ),
        (
            "Plateau robust",
            "Mean of the robust metric over the last 10 epochs, with "
            "'Plateau sd' its spread. This is the HONEST converged "
            "number. 'Best ROBUST' is selected on validation and then "
            "reported on that same split, so it is biased low: job "
            "14545701 reports 0.7749 from epoch 45 while its plateau is "
            "0.8445. Quote the plateau, or cross-validate.",
        ),
        (
            "Min/Max (2nd half)",
            "Range of the robust metric over the second half of "
            "training. This is the noise floor for comparing two "
            "configurations on a single split -- a difference "
            "smaller than this range is not resolved.",
        ),
        (
            "Train robust",
            "The same robust metric on the TRAINING set, from the "
            "[shrink] line. Only meaningful next to the val number.",
        ),
        (
            "Val/Train gap",
            "Best ROBUST divided by Train robust. Near 1.0 the model is "
            "capacity-limited, so more width or depth or a longer "
            "schedule should help. Well above 1.0 it is "
            "generalisation-limited and MORE CAPACITY WILL MAKE IT "
            "WORSE -- what it needs is more data or a better split. "
            "14545701 sits at 1.41, which is why 'the model is underfit, "
            "add capacity' is stale advice.",
        ),
        (
            "log10 res/sp",
            "Mean and std of log10(rms(residual)/rms(psi_sp)) over the "
            "training pairs -- how big the correction is relative to the "
            "field, and how much that varies. The std fell 1.351 "
            "(dataset_converged) -> 0.918 (dataset_spdpconv): the "
            "convergence fixes made the target far more consistent.",
        ),
        (
            "relL2",
            "Error on the NORMALISED correction shape. Scale-free, so it cannot "
            "tell you whether the reconstructed field improved. 1.0 == predicting "
            "zeros. Never quote this as the result.",
        ),
        (
            "dAmp",
            "|predicted - true| log10 amplitude error. Read it first when the "
            "improvement will not fall: a perfect shape still scores >= 1.0 unless "
            "dAmp < log10(2) = 0.30.",
        ),
        (
            "Gamma",
            "Damping fitted on TRAIN that shrinks the whole correction toward "
            "zero. It exists because the improvement ratio is asymmetric in "
            "amplitude error -- under-predicting is bounded at 1.0, "
            "over-predicting is unbounded. Gamma = 1.00 means no damping helps, "
            "i.e. the amplitude head is well calibrated. It was 0.70 on the "
            "broken data and 1.00 on dataset_spdpconv.",
        ),
        (
            "Pairs / Train / Val",
            "One pair = one (Re, grid) SP/DP run. With 5 grids and 4 "
            "held-out Re, 20 val pairs is only 4 per grid, so every "
            "per-grid figure is a median of four.",
        ),
        (
            "Status",
            "FAILED = never trained (see Notes). TRUNCATED = hit the walltime; "
            "there is no --resume, so those lose everything past best.pt.",
        ),
        (
            "Params / Params fed",
            "TWO DIFFERENT THINGS with almost the same name. 'Params' is the "
            "PARAMETER COUNT of the network (1798k at width 128). 'Params fed' "
            "is whether the conditioning planes -- effective Re, log2(grid), "
            "the irrotational flag -- are fed at all, i.e. the inverse of "
            "--no-params. Recorded explicitly since 2026-08-06; before that a "
            "no-params run was distinguishable only by arithmetic on in_ch.",
        ),
        (
            "Convergence",
            "Whether the two convergence planes -- log10(snap_error) and the "
            "converged flag -- are fed. They ride INSIDE the params vector, so "
            "'Params fed' False forces this False too. Switching them off "
            "while training on snapshots is settled and catastrophic: job "
            "14653101 scored above 7.0 on all 4 folds it ran, against ~0.53. "
            "They are a precondition for snapshot augmentation, not an extra.",
        ),
        (
            "Snapshots",
            "Where partially converged SP fields are allowed. 'train' augments "
            "the training set and validates on CONVERGED PAIRS ONLY -- the only "
            "setting whose score is comparable with the rest of this sheet. "
            "'both' also validates on snapshots, which measures an easier task.",
        ),
        (
            "Test sweep / Test ROBUST / Test-val gap",
            "Zero-shot evaluation on a sweep the model never trained on, from "
            "test.json (written by cfd_resnet --test-dataset) or "
            "transfer_<sweep>.json (written by analyse_checkpoint, no "
            "retraining). The gap is Test ROBUST minus Best ROBUST: positive "
            "means it generalised worse than it validated, which IS the "
            "quantity a transfer claim rests on. Re-index any old sweep before "
            "using it as a test set -- a missing snap_error column moved a "
            "score 0.3783 -> 0.8598 on bit-identical fields.",
        ),
        (
            "Blank cells",
            "Genuinely missing, not zero. The log format grew over time: the "
            "earliest runs predate the improvement ratio, the robust "
            "aggregate, the amplitude head and the line recording which "
            "dataset was used.",
        ),
        (
            "Row order",
            "By job id, then by FOLD NUMBER. Until 2026-08-06 this was a plain "
            "string sort, which put _cv15f10 before _cv15f8 -- so a 15-fold "
            "sweep split across two jobs came out as folds 0-7, 10-14, 8, 9. "
            "Every value was right and only the order was wrong, which is how "
            "fold 9's plateau got read as the sweep mean. If you are reading a "
            "single row as a summary, you are reading it wrong: use "
            "diagnostics/cv_readout.py --job a,b.",
        ),
    ]
    for r, (k, v) in enumerate(glossary, 2):
        ws4.cell(r, 1, k).font = Font(name=FONT, size=10, bold=True)
        cell = ws4.cell(r, 2, v)
        cell.font = body
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws4.row_dimensions[r].height = 46
    r = len(glossary) + 3
    ws4.cell(r, 1, "Regenerate:").font = Font(name=FONT, size=10, bold=True)
    ws4.cell(
        r,
        2,
        "cd machine_learning && python collect_runs.py  -- rebuilds this "
        "workbook from machine_learning/logs/*.out and runs/*/best.json. "
        "Values are extracted measurements, not formulas, so re-run it after "
        "each job rather than editing cells.",
    ).font = body
    ws4.cell(r, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws4.row_dimensions[r].height = 46

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    wb.save(out)


def write_csv(recs: list[dict], out: str) -> None:
    keys = [k for k, _, _ in COLUMNS] + [f"imp_{g}" for g in GRIDS]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for rec in recs:
            w.writerow(rec)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--csv", action="store_true", help="also write a .csv alongside")
    args = ap.parse_args(argv)

    recs = collect()
    write_xlsx(recs, args.out)
    print(f"{len(recs)} runs -> {os.path.normpath(args.out)}")
    if args.csv:
        c = os.path.splitext(args.out)[0] + ".csv"
        write_csv(recs, c)
        print(f"{len(recs)} runs -> {os.path.normpath(c)}")

    for rec in recs:
        print(
            f"  {rec['job_id']:>12}  {rec.get('status', '?'):<10} "
            f"{str(rec.get('dataset') or '(not recorded)'):<19} "
            f"robust={rec.get('best_robust', '-')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
