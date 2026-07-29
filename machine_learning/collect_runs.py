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
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
RUNS = os.path.join(HERE, "runs")
DEFAULT_OUT = os.path.join(HERE, "..", "docs", "ml_run_log.xlsx")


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
        trust="Current",
        summary="Both convergence bugs fixed. Use this one.",
        detail="Residual ladder is a clean ~4x per doubling (5/20/95/458/1928/5459 eps "
               "for 32..1024). Amplitude sigma at 1024^2 is 0.262 against 0.915 before, "
               "inside the log10(2)=0.30 budget. DPtime/SPtime rises 0.11/0.36/0.78/"
               "1.71/2.45/2.76 across grids, versus a flat ~1.1 on the broken data.",
    ),
}

UNKNOWN_DATASET = dict(
    trust="Not recorded",
    summary="The log predates the [config] dataset= line.",
    detail="config.py's own comment records that job 14489066 trained on "
           "dataset_converged while config.py said dataset_5e6, which is why that line "
           "was added. These runs used 102 unfiltered pairs, consistent with "
           "dataset_converged, but the log does not prove it.",
)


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


def parse_log(path: str) -> dict:
    """Extract everything recoverable from one .out file, tolerating format drift."""
    text = open(path, errors="replace").read()
    lines = text.splitlines()
    name = os.path.basename(path)

    job = re.search(r"-(\d+)\.out$", name)
    rec: dict = {
        "job_id": job.group(1) if job else name,
        "log": name,
        "partition": "GPU" if "-gpu-" in name else "CPU",
        "model": ("Correction ResNet" if name.startswith("cfd-correction")
                  else "CNN classifier" if name.startswith("cnn-cfd")
                  else "other"),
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
            for k in ("precision", "width", "depth", "in_ch", "params",
                      "receptive_field", "loss", "padding"):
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
        rec["status"] = ("completed" if rec.get("epochs_run") == rec.get("epochs")
                         else "TRUNCATED")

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
    hits = glob.glob(os.path.join(RUNS, rec["job_id"] + "*", "best.json"))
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
        rec[f"n_{g}"] = v.get("n")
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
    ("gamma", "Gamma", 8),
    ("damped_robust", "Damped robust", 14),
    ("final_robust", "Final robust", 13),
    ("final_mean", "Final mean", 11),
    ("final_relL2", "Final relL2", 12),
    ("final_dAmp", "Final dAmp", 11),
    ("notes", "Notes", 60),
]


def build_notes(rec: dict) -> str:
    out = []
    if rec.get("model") != "Correction ResNet":
        out.append(f"{rec.get('model')} run -- a different task, so its metrics are "
                   "not comparable with the correction runs below/above.")
        return " ".join(out)
    if rec.get("status") == "FAILED":
        where = (f"Ran to epoch {rec['epochs_run']} of {rec.get('epochs')}, then died. "
                 if rec.get("epochs_run") else "Did not train. ")
        out.append(where + rec.get("failure", ""))
    if rec.get("status") == "TRUNCATED":
        out.append(f"Stopped at epoch {rec.get('epochs_run')} of {rec.get('epochs')}.")
    if not rec.get("dataset"):
        out.append("Dataset not recorded in the log.")
    elif rec.get("dataset_inferred"):
        out.append(f"Dataset ({rec['dataset']}) INFERRED from a path in the log, not "
                   "from a [config] line.")
    if isinstance(rec.get("final_relL2"), float) and rec["final_relL2"] > 2:
        out.append(f"DIVERGED (final relL2 {rec['final_relL2']:.1f}); predates the "
                   "per-sample RMS normalisation.")
    if rec.get("best_robust") is None and rec.get("best_mean_legacy") is not None:
        out.append(f"Predates the robust aggregate; [done] value was the plain mean "
                   f"({rec['best_mean_legacy']}).")
    if rec.get("best_robust") is None and rec.get("best_mean_legacy") is None \
            and rec.get("status") not in ("FAILED",):
        out.append("Predates the improvement ratio; only relL2 was reported.")
    hurt = [g for g in GRIDS if isinstance(rec.get(f"imp_{g}"), (int, float))
            and rec[f"imp_{g}"] > 1.0]
    if hurt:
        out.append("Correction HURTS at " + ", ".join(g + "^2" for g in hurt) + ".")
    return " ".join(out)


def collect() -> list[dict]:
    recs = []
    for path in sorted(glob.glob(os.path.join(LOGS, "*.out"))):
        rec = attach_best_json(parse_log(path))
        meta = DATASETS.get(rec.get("dataset"), UNKNOWN_DATASET)
        rec["trust"] = meta["trust"]
        rec["notes"] = build_notes(rec)
        recs.append(rec)
    return sorted(recs, key=lambda r: str(r["job_id"]))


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
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = wdt
    ws.row_dimensions[1].height = 30

    for r, rec in enumerate(recs, 2):
        for c, (key, _, _) in enumerate(COLUMNS, 1):
            v = rec.get(key)
            cell = ws.cell(r, c, v if v is not None else "")
            cell.font = body
            if key in ("best_robust", "final_robust", "best_mean", "final_mean",
                       "damped_robust"):
                cell.number_format = "0.0000"
                if isinstance(v, (int, float)):
                    cell.font = warn if v >= 1.0 else good
            elif key in ("best_relL2", "final_relL2", "best_dAmp", "final_dAmp",
                         "gamma"):
                cell.number_format = "0.000"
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
    hdr = (["Job ID", "Dataset", "Dataset trust", "Best ROBUST"]
           + [f"{g}^2" for g in GRIDS] + ["Val samples per grid"])
    widths = [11, 19, 16, 12] + [9] * len(GRIDS) + [20]
    for c, (label, wdt) in enumerate(zip(hdr, widths), 1):
        cell = ws2.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws2.column_dimensions[get_column_letter(c)].width = wdt
    ws2.row_dimensions[1].height = 30

    row = 2
    for rec in recs:
        if not any(rec.get(f"imp_{g}") is not None for g in GRIDS):
            continue
        vals = [rec["job_id"], rec.get("dataset") or "(not recorded)", rec.get("trust"),
                rec.get("best_robust")]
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
        ns = {rec.get(f"n_{g}") for g in GRIDS if rec.get(f"n_{g}")}
        ws2.cell(row, 5 + len(GRIDS),
                 ", ".join(str(n) for n in sorted(ns)) if ns else "").font = body
        row += 1
    ws2.cell(row + 1, 1, "Red = the correction makes the field WORSE than not "
                        "correcting at all (improvement ratio >= 1.0).").font = warn
    ws2.cell(row + 2, 1, "Each value is a MEDIAN over the val samples at that grid -- "
                         "see the sample count column before trusting one.").font = body
    ws2.freeze_panes = "B2"

    # ---- Sheet 3: datasets -------------------------------------------------
    ws3 = wb.create_sheet("Datasets")
    for c, (label, wdt) in enumerate(
            zip(["Dataset", "Status", "Summary", "Detail", "Runs trained on it"],
                [20, 17, 46, 88, 34]), 1):
        cell = ws3.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws3.column_dimensions[get_column_letter(c)].width = wdt
    for r, (name, meta) in enumerate(DATASETS.items(), 2):
        users = [x["job_id"] for x in recs if x.get("dataset") == name]
        for c, v in enumerate([name, meta["trust"], meta["summary"], meta["detail"],
                               ", ".join(users) or "(none)"], 1):
            cell = ws3.cell(r, c, v)
            cell.font = warn if (c == 2 and v == "NOT quotable") else body
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    r = len(DATASETS) + 2
    unrec = [x["job_id"] for x in recs if not x.get("dataset")]
    for c, v in enumerate(["(not recorded)", UNKNOWN_DATASET["trust"],
                           UNKNOWN_DATASET["summary"], UNKNOWN_DATASET["detail"],
                           ", ".join(unrec) or "(none)"], 1):
        cell = ws3.cell(r, c, v)
        cell.font = warn if c == 2 else body
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    # ---- Sheet 4: how to read ---------------------------------------------
    ws4 = wb.create_sheet("How to read")
    for c, (label, wdt) in enumerate(zip(["Column", "What it means"], [22, 116]), 1):
        cell = ws4.cell(1, c, label)
        cell.fill, cell.font = head_fill, head_font
        ws4.column_dimensions[get_column_letter(c)].width = wdt
    glossary = [
        ("Best ROBUST", "THE headline number, and what best.pt is selected on. Median "
                        "improvement within each grid, then equal weight across grids. "
                        "Below 1.0 the correction helps; at or above 1.0 it makes the "
                        "field worse than leaving it alone."),
        ("Best mean", "Plain mean of the improvement ratio over all val samples. Differs "
                      "from ROBUST when one grid or one sample is an outlier -- a large "
                      "gap between the two is itself the warning."),
        ("Final vs Best", "'Best' is the selected epoch, 'Final' the last one. Selecting "
                          "on val and then reporting that same val split is optimistic: "
                          "in job 14545701 the converged plateau sat at ~0.845 while the "
                          "selected epoch reported 0.775. Prefer Final when the run has "
                          "plateaued, or cross-validate."),
        ("relL2", "Error on the NORMALISED correction shape. Scale-free, so it cannot "
                  "tell you whether the reconstructed field improved. 1.0 == predicting "
                  "zeros. Never quote this as the result."),
        ("dAmp", "|predicted - true| log10 amplitude error. Read it first when the "
                 "improvement will not fall: a perfect shape still scores >= 1.0 unless "
                 "dAmp < log10(2) = 0.30."),
        ("Gamma", "Damping fitted on TRAIN that shrinks the whole correction toward "
                  "zero. It exists because the improvement ratio is asymmetric in "
                  "amplitude error -- under-predicting is bounded at 1.0, "
                  "over-predicting is unbounded. Gamma = 1.00 means no damping helps, "
                  "i.e. the amplitude head is well calibrated. It was 0.70 on the "
                  "broken data and 1.00 on dataset_spdpconv."),
        ("Pairs / Train / Val", "One pair = one (Re, grid) SP/DP run. With 5 grids and 4 "
                                "held-out Re, 20 val pairs is only 4 per grid, so every "
                                "per-grid figure is a median of four."),
        ("Status", "FAILED = never trained (see Notes). TRUNCATED = hit the walltime; "
                   "there is no --resume, so those lose everything past best.pt."),
        ("Blank cells", "Genuinely missing, not zero. The log format grew over time: the "
                        "earliest runs predate the improvement ratio, the robust "
                        "aggregate, the amplitude head and the line recording which "
                        "dataset was used."),
    ]
    for r, (k, v) in enumerate(glossary, 2):
        ws4.cell(r, 1, k).font = Font(name=FONT, size=10, bold=True)
        cell = ws4.cell(r, 2, v)
        cell.font = body
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws4.row_dimensions[r].height = 46
    r = len(glossary) + 3
    ws4.cell(r, 1, "Regenerate:").font = Font(name=FONT, size=10, bold=True)
    ws4.cell(r, 2, "cd machine_learning && python collect_runs.py  -- rebuilds this "
                   "workbook from machine_learning/logs/*.out and runs/*/best.json. "
                   "Values are extracted measurements, not formulas, so re-run it after "
                   "each job rather than editing cells.").font = body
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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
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
        print(f"  {rec['job_id']:>12}  {rec.get('status','?'):<10} "
              f"{str(rec.get('dataset') or '(not recorded)'):<19} "
              f"robust={rec.get('best_robust', '-')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
