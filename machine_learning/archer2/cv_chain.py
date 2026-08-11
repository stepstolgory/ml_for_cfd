#!/usr/bin/env python3
"""Run a k-fold CV sweep to completion across as many 12 h GPU jobs as it takes.

A 15-fold leave-one-Re-out sweep does not fit the gpu-shd wall. correction_cv_gpu.slurm
already handles that gracefully -- it writes each fold's best.json as it goes and stops
before the wall rather than being killed mid-fold -- but the resubmission is manual, so a
three-chunk sweep costs three human round-trips, each with a queue wait that may begin
hours after the previous job ended. The current best result (14621620 + 14634553) and the
padding arm (14655487 + 14663389) were both stitched together by hand.

This watches the queue instead. It submits a chunk, waits for it to leave the queue,
reads its log to learn which folds landed, and submits the next chunk for what is still
missing -- until every fold 0..CV_FOLDS-1 has a best.json.

WHERE IT RUNS. On the LOGIN node, not in a job: ARCHER2 compute nodes generally cannot
call sbatch. Stdlib only -- no torch, no numpy -- so it needs no `module load`.

    cd /work/e609/e609/smikoyan/machine_learning_gpu
    nohup python3 archer2/cv_chain.py --tag minside0 \
      --export DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train,MIN_SIDE=0 \
      >/dev/null 2>&1 &

    # adopt a sweep that is already queued or running
    nohup python3 archer2/cv_chain.py --tag minside0 --attach 14670001 \
      --export DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train,MIN_SIDE=0 \
      >/dev/null 2>&1 &

    # see the sbatch it would issue, submit nothing
    python3 archer2/cv_chain.py --dry-run --export CV_FOLDS=15,WIDTH=128,MIN_SIDE=0

THE WATCHER OWNS THE KNOBS; THE LOG OWNS THE FOLD STATE. It does NOT reuse the log's
`[cv] Resume with: sbatch ...` line, because that line has been wrong twice: job
14621620's printed FOLD_START and dropped every other knob, and 14655487's -- from the
fixed version -- still omits MIN_SIDE, the one knob the current sweep varies. Since this
script issues the sbatch itself it already knows the configuration; it needs the log only
for "which folds are done", and even that is checked against the best.json files.

STOPPING. It stops when every fold exists, when a chunk gains no folds (job 14629554
printed `[cv] 0 of 5 folds completed in 77s` -- resubmitting that forever is the obvious
failure mode of a watcher), when the chain reaches --max-jobs, or when a job ends
CANCELLED, which means a human intervened and should not be argued with.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SLURM_SCRIPT = "archer2/correction_cv_gpu.slurm"
JOB_NAME = "cfd-cv-gpu"  # #SBATCH --job-name; the log is logs/<name>-<jobid>.out

# Slurm states meaning "still ours to wait for". Anything else is terminal.
LIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED",
               "RESV_DEL_HOLD", "REQUEUED", "RESIZING"}


# --------------------------------------------------------------------------------
# Logging -- one file per chain, never a shared cv_chain.log
# --------------------------------------------------------------------------------

class ChainLog:
    """Timestamped, line-flushed log to a per-chain file and to stdout.

    Per-chain rather than a fixed name because these chains are long and overlapping:
    a --min-side 0 sweep and a padding arm are separate chains days apart, and one
    `logs/cv_chain.log` would either be truncated by the second (`>`) or interleave two
    chains with no way to tell them apart (`>>`) -- destroying the record of which job
    ids belong to which sweep, which is the one thing this script exists to keep straight.

    Flushed every line because the watcher IS the thing being waited on; a buffered one
    tells you nothing while it matters. (Same trap as PYTHONUNBUFFERED on a batch job.)
    """

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        # "x" not "a": two chains started in the same second with the same --tag would
        # otherwise interleave in one file, which is the failure this naming exists to
        # prevent. Suffix until the name is free.
        n = 1
        while True:
            try:
                self.fh = open(self.path, "x", buffering=1)
                break
            except FileExistsError:
                n += 1
                stem, ext = os.path.splitext(path)
                self.path = f"{stem}-{n}{ext}"

    def __call__(self, msg):
        line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")


# Set by main() as soon as the log file exists, so the top-level handler can put a
# traceback somewhere that survives `nohup ... >/dev/null 2>&1`.
_LOG = None


# --------------------------------------------------------------------------------
# Parsing the job's own log
# --------------------------------------------------------------------------------

RE_BANNER = re.compile(r"^\[cv\] dataset=\S+ folds=(\d+) from=(\d+)")
RE_START = re.compile(r"^\[cv\] fold (\d+)/(\d+)\s")
RE_DONE = re.compile(r"^\[cv\] fold (\d+) done in (\d+)s")
RE_FAILED = re.compile(r"^\[cv\] fold (\d+) FAILED \(exit (-?\d+)\)")
RE_NOTRUN = re.compile(r"^\[cv\] NOT RUN: folds ([\d ]+)--")
RE_TAIL = re.compile(r"^\[cv\] (\d+) of (\d+) folds completed in (\d+)s")


def parse_cv_log(text):
    """What a correction_cv_gpu.slurm log says about its folds.

    Returns cv_folds, and the fold indices in four buckets:

        done      `[cv] fold N done in ...`     -- trained to the end
        failed    `[cv] fold N FAILED (exit R)` -- attempted and lost
        deferred  `[cv] NOT RUN: folds A B C`   -- never started, out of walltime
        cut       started, and the log ends with neither `done` nor `FAILED`

    `cut` is the hard-kill case and it has to be distinguished from `done`, or a chain
    silently drops a fold: logs/cfd-cv-gpu-14653101.out ends mid-fold-4 with no tail at
    all. `saw_tail` says whether the job reached its own summary, i.e. exited cleanly.
    """
    cv_folds = None
    started, done, failed, deferred = [], [], [], []
    saw_tail = False
    elapsed = None

    for ln in text.splitlines():
        ln = ln.rstrip()
        if m := RE_BANNER.match(ln):
            cv_folds = int(m.group(1))
        elif m := RE_START.match(ln):
            started.append(int(m.group(1)))
            cv_folds = cv_folds or int(m.group(2)) + 1
        elif m := RE_DONE.match(ln):
            done.append(int(m.group(1)))
        elif m := RE_FAILED.match(ln):
            failed.append(int(m.group(1)))
        elif m := RE_NOTRUN.match(ln):
            deferred += [int(x) for x in m.group(1).split()]
        elif m := RE_TAIL.match(ln):
            saw_tail = True
            cv_folds = cv_folds or int(m.group(2))
            elapsed = int(m.group(3))

    cut = sorted(set(started) - set(done) - set(failed))
    return {
        "cv_folds": cv_folds,
        "done": sorted(set(done)),
        "failed": sorted(set(failed)),
        "deferred": sorted(set(deferred)),
        "cut": cut,
        "saw_tail": saw_tail,
        "elapsed": elapsed,
    }


def folds_on_disk(runs_dir, cv_folds):
    """{fold: jobid} for every fold with a best.json, whichever job produced it.

    The log is a claim; this is the result. Fold identity lives in the directory name
    (`<jobid>_cv<K>f<N>`), the same convention collect_runs.py parses.
    """
    out = {}
    pat = re.compile(rf"^(\d+)_cv{cv_folds}f(\d+)$")
    for path in glob.glob(os.path.join(runs_dir, f"*_cv{cv_folds}f*", "best.json")):
        m = pat.match(os.path.basename(os.path.dirname(path)))
        if m:
            out[int(m.group(2))] = m.group(1)
    return out


def next_chunk(missing, cv_folds):
    """The (FOLD_START, FOLD_LIST) for a set of missing folds.

    FOLD_START alone can only express a contiguous tail, which is what walltime
    truncation leaves. A FAILED fold leaves a hole instead -- fold 3 lost, 4..14 fine --
    and FOLD_START=3 would retrain eleven folds to recover one. FOLD_LIST is colon-
    separated because --export splits on commas.
    """
    missing = sorted(missing)
    if not missing:
        return None, None
    first = missing[0]
    if missing == list(range(first, cv_folds)):
        return first, None
    return first, ":".join(str(f) for f in missing)


# --------------------------------------------------------------------------------
# Slurm
# --------------------------------------------------------------------------------

def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def queue_state(job_id):
    """PENDING/RUNNING/... while the job is in the queue, else its sacct end state.

    squeue forgets a job minutes after it ends, so sacct is the fallback rather than the
    first call: sacct is the slower query and on a busy controller it is the rude one.
    """
    rc, out, _ = _run(["squeue", "-h", "-j", str(job_id), "-o", "%T"])
    if rc == 0 and out:
        return out.splitlines()[0].strip()
    rc, out, _ = _run(["sacct", "-j", str(job_id), "-X", "-n", "-o", "State"])
    if rc == 0 and out:
        # "CANCELLED by 12345" -> "CANCELLED"
        return out.splitlines()[0].strip().split()[0]
    return "UNKNOWN"


def submit(export_kv, fold_start, fold_list, submit_dir, dry_run=False):
    """sbatch one chunk. Returns (job_id, error_string)."""
    kv = dict(export_kv)
    kv["FOLD_START"] = str(fold_start)
    if fold_list:
        kv["FOLD_LIST"] = fold_list
    else:
        kv.pop("FOLD_LIST", None)
    export = "ALL," + ",".join(f"{k}={v}" for k, v in kv.items())
    cmd = ["sbatch", "--parsable", f"--export={export}", SLURM_SCRIPT]
    if dry_run:
        return None, " ".join(cmd)
    rc, out, err = _run(cmd)
    if rc != 0:
        return None, err or f"sbatch exited {rc}"
    return out.split(";")[0].strip(), None


# --------------------------------------------------------------------------------
# The chain
# --------------------------------------------------------------------------------

def log_path_for(submit_dir, job_id):
    return os.path.join(submit_dir, "logs", f"{JOB_NAME}-{job_id}.out")


def read_job_log(submit_dir, job_id, log):
    path = log_path_for(submit_dir, job_id)
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError as exc:
        log(f"  cannot read {path}: {exc}")
        return ""


def report_chunk(job_id, parsed, on_disk, log):
    """Print what the chunk did, and flag any log/artefact disagreement.

    A disagreement is not cosmetic: it means either a fold that reported `done` never
    wrote its best.json, or one exists that the log does not mention. Either way the
    file wins -- summarise_cv.py and cv_readout.py read best.json, not this log.
    """
    log(f"  log: done={parsed['done']} failed={parsed['failed']} "
        f"cut={parsed['cut']} deferred={parsed['deferred']} "
        f"clean_exit={parsed['saw_tail']}")
    claimed = set(parsed["done"])
    landed = {f for f, jid in on_disk.items() if jid == str(job_id)}
    if claimed - landed:
        log(f"  WARNING: log says folds {sorted(claimed - landed)} completed but they "
            f"have no best.json under runs/{job_id}_cv*f*. Treating them as missing.")
    if landed - claimed:
        log(f"  NOTE: folds {sorted(landed - claimed)} have a best.json from this job "
            f"but no 'done' line -- log truncated? Treating them as complete.")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--export", default="",
                   help="Comma-separated knobs passed through to sbatch --export, e.g. "
                        "DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,MIN_SIDE=0. "
                        "FOLD_START and FOLD_LIST are set by this script; anything else "
                        "correction_cv_gpu.slurm understands is passed straight through.")
    p.add_argument("--tag", default=None,
                   help="Short name for this chain, used in the log and state filenames "
                        "(e.g. minside0). Default: <CV_FOLDS>f.")
    p.add_argument("--attach", default=None, metavar="JOBID",
                   help="Adopt a job already in the queue instead of submitting one.")
    p.add_argument("--poll", type=int, default=300,
                   help="Seconds between squeue checks (default 300). Queue waits here "
                        "are hours; polling faster only loads the login node.")
    p.add_argument("--max-jobs", type=int, default=5,
                   help="Stop after this many chunks (default 5).")
    p.add_argument("--settle", type=int, default=5,
                   help="Seconds to wait after a job leaves the queue before reading "
                        "its log (default 5). Lustre can lag the job's own exit, and a "
                        "half-written log looks exactly like a truncated one.")
    p.add_argument("--submit-dir", default=os.path.dirname(HERE),
                   help="The directory holding archer2/, runs/ and logs/. Default: the "
                        "parent of this script, i.e. machine_learning_gpu/.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the sbatch for the first chunk and exit.")
    cli = p.parse_args(argv)

    export_kv = {}
    for item in cli.export.split(","):
        if item.strip():
            k, _, v = item.partition("=")
            export_kv[k.strip()] = v.strip()
    export_kv.pop("FOLD_START", None)
    export_kv.pop("FOLD_LIST", None)

    cv_folds = int(export_kv.get("CV_FOLDS", 5))
    submit_dir = os.path.abspath(cli.submit_dir)
    runs_dir = os.path.join(submit_dir, "runs")
    tag = cli.tag or f"{cv_folds}f"
    # Local time, matching the per-line timestamps below and the wall clock of whoever
    # is reading. ARCHER2 login nodes are UTC anyway, so on the machine that matters
    # this is UTC; it is only WSL dry runs where the two would differ.
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    global _LOG
    log = _LOG = ChainLog(os.path.join(submit_dir, "logs",
                                       f"cv_chain_{tag}_{stamp}.log"))
    # The state file takes its name from the LOG's final path, so the two stay a matched
    # pair even when the collision suffix above has moved it.
    stem = os.path.splitext(os.path.basename(log.path))[0]
    state_path = os.path.join(runs_dir, f"{stem}.json")

    log(f"[chain] logging to {log.path}")
    log(f"[chain] state    {state_path}")
    log(f"[chain] {cv_folds} folds, knobs: "
        f"{','.join(f'{k}={v}' for k, v in export_kv.items()) or '(defaults)'}")

    on_disk = folds_on_disk(runs_dir, cv_folds)
    missing = [f for f in range(cv_folds) if f not in on_disk]
    if on_disk:
        log(f"[chain] already on disk: {sorted(on_disk)} (jobs "
            f"{sorted(set(on_disk.values()))})")
    log(f"[chain] missing: {missing or 'nothing -- sweep is complete'}")

    if cli.dry_run:
        start, fold_list = next_chunk(missing or list(range(cv_folds)), cv_folds)
        _, cmd = submit(export_kv, start, fold_list, submit_dir, dry_run=True)
        log(f"[chain] would submit: {cmd}")
        log("[chain] --dry-run, nothing submitted")
        return 0

    state = {
        "tag": tag,
        "started": stamp,
        "cv_folds": cv_folds,
        "export": export_kv,
        "submit_dir": submit_dir,
        "log": log.path,
        "chunks": [],
    }

    def save_state():
        os.makedirs(runs_dir, exist_ok=True)
        with open(state_path, "w") as fh:
            json.dump(state, fh, indent=2)

    chain, job_id = [], cli.attach
    # The no-progress guard asks "did this chunk produce anything new". For an ADOPTED
    # job that already ended before the watcher first looked, the answer is always no --
    # its folds were counted by the startup scan above -- and stopping there would be
    # wrong: the sweep is not stuck, it is simply mid-chain. So the guard is skipped for
    # the adopted chunk only. Every chunk this script submits itself is still guarded,
    # which is where a resubmission loop could actually form.
    adopted = bool(job_id)
    if job_id:
        log(f"[chain] attaching to job {job_id}")
        chain.append(str(job_id))
        state["chunks"].append({"job_id": str(job_id), "attached": True})
        save_state()

    while True:
        if not missing:
            log("[chain] every fold has a best.json -- done")
            break
        if len(chain) >= cli.max_jobs:
            log(f"[chain] STOP: reached --max-jobs {cli.max_jobs} with folds {missing} "
                f"still missing. Raise it, or investigate before continuing.")
            break

        # --- submit, unless we are attached to a job that is already out there -------
        if job_id is None:
            start, fold_list = next_chunk(missing, cv_folds)
            job_id, err = submit(export_kv, start, fold_list, submit_dir)
            if job_id is None:
                # The QoS allows 2 submitted jobs; another GPU job of the user's takes a
                # slot. That is transient, so wait rather than abandoning the chain.
                if "QOSMaxSubmitJobPerUserLimit" in (err or ""):
                    log(f"[chain] sbatch refused (submit limit); retrying in "
                        f"{cli.poll}s. Another GPU job of yours is queued.")
                    time.sleep(cli.poll)
                    continue
                log(f"[chain] STOP: sbatch failed: {err}")
                break
            chain.append(job_id)
            state["chunks"].append({
                "job_id": job_id,
                "submitted": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "fold_start": start,
                "fold_list": fold_list,
            })
            save_state()
            log(f"[chain] submitted job {job_id}  FOLD_START={start}"
                + (f" FOLD_LIST={fold_list}" if fold_list else "")
                + f"  ({len(chain)}/{cli.max_jobs})")

        # --- wait for it to leave the queue ------------------------------------------
        last = None
        while True:
            st = queue_state(job_id)
            if st != last:
                log(f"[chain] job {job_id}: {st}")
                last = st
            if st not in LIVE_STATES:
                break
            time.sleep(cli.poll)

        end_state = last
        # Lustre can lag the job's own exit by a few seconds; read after a short pause
        # so a complete log is not mistaken for a truncated one.
        time.sleep(cli.settle)
        parsed = parse_cv_log(read_job_log(submit_dir, job_id, log))
        on_disk = folds_on_disk(runs_dir, cv_folds)
        report_chunk(job_id, parsed, on_disk, log)

        gained = [f for f in missing if f in on_disk]
        missing = [f for f in range(cv_folds) if f not in on_disk]
        state["chunks"][-1].update({
            "state": end_state,
            "folds_gained": gained,
            "folds_missing_after": missing,
        })
        save_state()
        log(f"[chain] job {job_id} ended {end_state}: gained {gained or 'nothing'}, "
            f"missing {missing or 'nothing'}")

        if end_state == "CANCELLED":
            log("[chain] STOP: job was CANCELLED -- assuming that was deliberate.")
            break
        if not gained and adopted:
            log(f"[chain] adopted job {job_id} gained nothing new -- its folds were "
                f"already counted at startup. Continuing to the next chunk.")
        elif not gained:
            # Job 14629554: FOLD_START >= CV_FOLDS, `0 of 5 folds completed in 77s`.
            # Resubmitting an identical chunk that gained nothing is an infinite loop.
            log(f"[chain] STOP: chunk gained no folds (ended {end_state} after "
                f"{parsed['elapsed']}s). Read logs/{JOB_NAME}-{job_id}.out before "
                f"resubmitting -- an unguarded retry here would loop forever.")
            break

        adopted = False
        job_id = None  # next iteration submits the next chunk

    ids = ",".join(chain)
    log("[chain] chain: " + (ids or "(no jobs)"))
    if chain:
        log(f"[chain] Aggregate:  python summarise_cv.py "
            f"runs/{{{ids}}}_cv{cv_folds}f*/best.json")
        log(f"[chain] Readout:    python diagnostics/cv_readout.py --job {ids}")
    return 0 if not missing else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        # nohup ... >/dev/null leaves nowhere for a traceback to go, and a watcher that
        # dies silently looks exactly like one that is patiently waiting. Put it in the
        # chain log, which is the file the user is tailing.
        tb = traceback.format_exc()
        if _LOG is not None:
            _LOG("[chain] CRASHED\n" + tb)
        sys.stderr.write(tb)
        raise
