#!/usr/bin/env python3
"""The cv_chain.py log parser, against the real ARCHER2 logs in machine_learning/logs/.

archer2/cv_chain.py decides what to resubmit from what a finished job's log says. Every
way that decision can go wrong has already happened at least once on this project, so the
fixtures here are the actual logs rather than invented ones:

  14663389  clean finish, folds 11-14, tail present
  14655487  walltime truncation: `[cv] NOT RUN: folds 11 12 13 14`
  14653101  HARD KILL: ends mid-fold-4, no tail, no completion line -- fold 4 must NOT
            be counted as done, or the chain silently drops a fold
  14629554  `[cv] 0 of 5 folds completed in 77s` (FOLD_START >= CV_FOLDS). The watcher
            must stop here; resubmitting an identical chunk that gained nothing loops
            forever
  14621620  the pair-run baseline: folds 0-11, then 12-14 deferred to 14634553

Plus the fold arithmetic: a contiguous tail resumes with FOLD_START, a HOLE left by a
FAILED fold resumes with FOLD_LIST, because FOLD_START=3 on a sweep that lost only fold 3
would retrain eleven folds to recover one.

Run from anywhere:
    ../../.venv/bin/python test_cv_chain.py
    python3 test_cv_chain.py          # stdlib only, so any python3 works
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
LOGS = os.path.join(ML_DIR, "logs")

sys.path.insert(0, os.path.join(ML_DIR, "archer2"))

from cv_chain import (  # noqa: E402
    folds_on_disk,
    next_chunk,
    parse_cv_log,
    submit,
)

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(label)


def read(job_id: str) -> str:
    with open(os.path.join(LOGS, f"cfd-cv-gpu-{job_id}.out"), errors="replace") as fh:
        return fh.read()


def test_clean_finish() -> None:
    print("\n14663389 -- clean finish of a resumed chunk")
    p = parse_cv_log(read("14663389"))
    check(p["cv_folds"] == 15, "cv_folds from the banner", str(p["cv_folds"]))
    check(p["done"] == [11, 12, 13, 14], "folds 11-14 done", str(p["done"]))
    check(p["cut"] == [], "nothing left mid-fold", str(p["cut"]))
    check(p["deferred"] == [], "nothing deferred", str(p["deferred"]))
    check(p["saw_tail"], "reached its own summary line")


def test_walltime_truncation() -> None:
    print("\n14655487 -- ran out of walltime with four folds left")
    p = parse_cv_log(read("14655487"))
    check(p["done"] == list(range(11)), "folds 0-10 done", str(p["done"]))
    check(p["deferred"] == [11, 12, 13, 14], "11-14 deferred", str(p["deferred"]))
    check(p["saw_tail"], "clean exit, not a kill")
    start, fold_list = next_chunk(p["deferred"], p["cv_folds"])
    check((start, fold_list) == (11, None),
          "contiguous tail resumes with FOLD_START alone", f"{start}, {fold_list}")


def test_hard_kill() -> None:
    print("\n14653101 -- killed mid-fold, no tail")
    p = parse_cv_log(read("14653101"))
    check(not p["saw_tail"], "no summary line -- the kill signature")
    check(4 in p["cut"], "fold 4 started and never finished", str(p["cut"]))
    check(4 not in p["done"], "fold 4 is NOT counted as done")
    check(p["done"] == [0, 1, 2, 3], "folds 0-3 done", str(p["done"]))


def test_no_progress() -> None:
    print("\n14629554 -- the job that completed nothing in 77 s")
    p = parse_cv_log(read("14629554"))
    check(p["done"] == [], "no folds done", str(p["done"]))
    check(p["saw_tail"], "it did exit cleanly -- which is what makes it dangerous")
    check(p["elapsed"] == 77, "elapsed parsed for the guard's message", str(p["elapsed"]))
    # The guard itself is `if not gained: stop`, and `gained` comes from best.json files
    # rather than from this dict -- so what the parser owes it is an honest empty `done`.
    check(not p["done"] and not p["cut"], "nothing for a resubmission to build on")


def test_pair_run() -> None:
    print("\n14621620 -- first half of the current best pair")
    p = parse_cv_log(read("14621620"))
    check(p["done"] == list(range(12)), "folds 0-11 done", str(p["done"]))
    check(p["deferred"] == [12, 13, 14], "12-14 deferred to 14634553",
          str(p["deferred"]))
    start, fold_list = next_chunk(p["deferred"], p["cv_folds"])
    check(start == 12, "resumes at 12 -- which is what 14634553 actually did", str(start))


def test_failed_hole() -> None:
    print("\nsynthetic -- a FAILED fold leaves a hole, not a tail")
    text = "\n".join([
        "[cv] dataset=dataset_snap3 folds=15 from=0 width=128 min_side=0 fold_list=none",
        "[cv] fold 0/14  elapsed 10s  -> /work/runs/1_cv15f0",
        "[cv] fold 0 done in 100s (elapsed 110s of 43200s)",
        "[cv] fold 3/14  elapsed 110s  -> /work/runs/1_cv15f3",
        "[cv] fold 3 FAILED (exit 1) after 12s -- continuing to the next",
        "[cv] fold 4/14  elapsed 122s  -> /work/runs/1_cv15f4",
        "[cv] fold 4 done in 100s (elapsed 222s of 43200s)",
        "[cv] 2 of 15 folds completed in 222s",
    ])
    p = parse_cv_log(text)
    check(p["failed"] == [3], "fold 3 recorded as failed", str(p["failed"]))
    check(p["done"] == [0, 4], "3 is not in done", str(p["done"]))
    check(p["cut"] == [], "a FAILED fold is not a cut one", str(p["cut"]))

    start, fold_list = next_chunk([3], 15)
    check((start, fold_list) == (3, "3"),
          "a lone hole resumes as FOLD_LIST, not FOLD_START", f"{start}, {fold_list}")
    start, fold_list = next_chunk([3, 7, 8], 15)
    check(fold_list == "3:7:8", "several holes -> colon-separated list", str(fold_list))
    start, fold_list = next_chunk([13, 14], 15)
    check(fold_list is None, "a real tail still uses FOLD_START", str(fold_list))
    check(next_chunk([], 15) == (None, None), "nothing missing -> nothing to submit")


def _fold_dir(tmp, job, fold, k=15, best=True):
    d = os.path.join(tmp, "runs", f"{job}_cv{k}f{fold}")
    os.makedirs(d, exist_ok=True)
    if best:
        with open(os.path.join(d, "best.json"), "w") as fh:
            fh.write("{}")


def _job_log(tmp, job, **kv):
    os.makedirs(os.path.join(tmp, "logs"), exist_ok=True)
    fields = " ".join(f"{k}={v}" for k, v in kv.items())
    with open(os.path.join(tmp, "logs", f"cfd-cv-gpu-{job}.out"), "w") as fh:
        fh.write(f"[cv] {fields}\n[cv] fold 0/14  elapsed 0s  -> /work/runs/x\n")


OURS = {"DATASET": "dataset_snap5", "CV_FOLDS": "15", "WIDTH": "128",
        "SNAPSHOTS": "train", "MIN_SIDE": "64"}


def test_folds_on_disk() -> None:
    print("\nfold discovery from best.json, across job ids")
    with tempfile.TemporaryDirectory() as tmp:
        for jid, fold in (("14621620", 0), ("14621620", 1), ("14634553", 13)):
            _fold_dir(tmp, jid, fold)
            _job_log(tmp, jid, dataset="dataset_snap5", folds=15, width=128,
                     snapshots="train", min_side=64)
        # A fold from a DIFFERENT sweep width, and one with no best.json: neither counts.
        _fold_dir(tmp, "14600000", 2, k=5)
        _fold_dir(tmp, "14634553", 14, best=False)

        found = folds_on_disk(tmp, 15, OURS)
        check(sorted(found) == [0, 1, 13], "folds pooled across job ids", str(sorted(found)))
        check(found.get(13) == "14634553", "job id recorded per fold", str(found.get(13)))
        check(14 not in found, "a directory without best.json does not count")
        missing = [f for f in range(15) if f not in found]
        check(missing[:3] == [2, 3, 4], "missing set is the complement", str(missing[:3]))


def test_other_sweeps_do_not_count() -> None:
    print("\nfolds from a DIFFERENT sweep must not count as done")
    # The 2026-08-11 failure, reproduced: a fresh dataset_snap5 chain found folds 0-14
    # already present across ten unrelated 15-fold sweeps -- width 64, spdpconv, snap8,
    # the padding arm -- declared the sweep complete and submitted nothing. The run
    # directory name carries only the job id and the fold index, so the configuration
    # has to come from each job's own [cv] banner.
    with tempfile.TemporaryDirectory() as tmp:
        _fold_dir(tmp, "14551869", 0)   # width 64
        _job_log(tmp, "14551869", dataset="dataset_snap5", folds=15, width=64,
                 snapshots="train", min_side=64)
        _fold_dir(tmp, "14597201", 1)   # a different dataset
        _job_log(tmp, "14597201", dataset="dataset_snap8", folds=15, width=128,
                 snapshots="train", min_side=64)
        _fold_dir(tmp, "14655487", 2)   # padding replicate
        _job_log(tmp, "14655487", dataset="dataset_snap5", folds=15, width=128,
                 snapshots="train", min_side=64, padding="replicate")
        _fold_dir(tmp, "14709822", 3)   # right config, wrong min_side
        _job_log(tmp, "14709822", dataset="dataset_snap5", folds=15, width=128,
                 snapshots="train", min_side=0)
        _fold_dir(tmp, "14999999", 4)   # ours
        _job_log(tmp, "14999999", dataset="dataset_snap5", folds=15, width=128,
                 snapshots="train", min_side=64)

        found = folds_on_disk(tmp, 15, OURS)
        check(sorted(found) == [4], "only the matching sweep's fold counts",
              str(sorted(found)))
        check(found.get(4) == "14999999", "and it is the right job", str(found.get(4)))

        # An old log with no min_side field, while we are asking for a NON-default one:
        # unverifiable, so it must not count. This is how the --min-side 0 arm lost
        # three folds without anything looking wrong.
        _fold_dir(tmp, "14888888", 5)
        _job_log(tmp, "14888888", dataset="dataset_snap5", folds=15, width=128,
                 snapshots="train")
        found = folds_on_disk(tmp, 15, dict(OURS, MIN_SIDE="0"))
        check(5 not in found,
              "a banner predating min_side does not count when a non-default one is "
              "asked for", str(sorted(found)))
        # ... but the same log DOES count when we want the default it must have used.
        found = folds_on_disk(tmp, 15, OURS)
        check(5 in found, "and does count when the wanted value is the default",
              str(sorted(found)))

        check(folds_on_disk(tmp, 15, OURS, log=lambda m: None) is not None,
              "the log callback is optional and does not change the result")


def test_submit_command() -> None:
    print("\nthe sbatch line")
    kv = {"DATASET": "dataset_snap3", "CV_FOLDS": "15", "WIDTH": "128",
          "SNAPSHOTS": "train", "MIN_SIDE": "0"}
    _, cmd = submit(kv, 11, None, "/work", dry_run=True)
    check("--export=ALL," in cmd, "exports the submitting environment too")
    check("MIN_SIDE=0" in cmd, "MIN_SIDE survives -- the knob 14655487's own resume "
                               "line dropped")
    check("FOLD_START=11" in cmd, "fold start set by the watcher")
    check("FOLD_LIST" not in cmd, "no FOLD_LIST when the tail is contiguous")
    check(cmd.endswith("archer2/correction_cv_gpu.slurm"), "submits the CV script")

    _, cmd = submit(kv, 3, "3:7", "/work", dry_run=True)
    check("FOLD_LIST=3:7" in cmd, "colon-separated, so --export's comma split is safe")
    check("," not in cmd.split("FOLD_LIST=")[1].split()[0],
          "no comma inside the FOLD_LIST value")


# --------------------------------------------------------------------------------
# End to end, with Slurm stubbed
# --------------------------------------------------------------------------------

# A fake sbatch. It writes the log a real chunk would write and creates the fold
# directories, so the watcher's "did this chunk gain anything" question has a real
# answer on disk. FOLDS_PER_JOB folds land per chunk; the rest are reported deferred.
STUB_SBATCH = r"""#!/usr/bin/env python3
import json, os, re, sys

state = os.environ["STUB_STATE"]
sub = os.environ["STUB_SUBMIT_DIR"]
per = int(os.environ.get("STUB_FOLDS_PER_JOB", "2"))
stall = os.environ.get("STUB_STALL") == "1"

with open(state) as fh:
    st = json.load(fh)
job = str(14700000 + st["n"])
st["n"] += 1
with open(state, "w") as fh:
    json.dump(st, fh)

export = next(a for a in sys.argv if a.startswith("--export="))
kv = dict(p.split("=", 1) for p in export[len("--export="):].split(",") if "=" in p)
k = int(kv["CV_FOLDS"])
if kv.get("FOLD_LIST"):
    todo = [int(x) for x in kv["FOLD_LIST"].split(":")]
else:
    todo = list(range(int(kv["FOLD_START"]), k))

did, left = ([], todo) if stall else (todo[:per], todo[per:])
lines = ["[cv] dataset=%s folds=%d from=%s width=%s min_side=%s fold_list=%s"
         % (kv.get("DATASET", "d"), k, kv["FOLD_START"], kv.get("WIDTH", "128"),
            kv.get("MIN_SIDE", "64"), kv.get("FOLD_LIST", "none"))]
for f in did:
    d = os.path.join(sub, "runs", "%s_cv%df%d" % (job, k, f))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "best.json"), "w") as fh:
        fh.write("{}")
    lines += ["[cv] fold %d/%d  elapsed 0s  -> %s" % (f, k - 1, d),
              "[cv] fold %d done in 3600s (elapsed 3600s of 43200s)" % f]
lines.append("[cv] %d of %d folds completed in 43200s" % (len(did), k))
if left:
    lines.append("[cv] NOT RUN: folds %s -- not enough walltime left." % " ".join(str(f) for f in left))

os.makedirs(os.path.join(sub, "logs"), exist_ok=True)
with open(os.path.join(sub, "logs", "cfd-cv-gpu-%s.out" % job), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(job)
"""

# squeue: the job is always already gone, so the watcher falls through to sacct.
STUB_SQUEUE = "#!/bin/sh\nexit 1\n"
STUB_SACCT = "#!/bin/sh\necho COMPLETED\n"


def _stub_bin(tmp, state_path, submit_dir, **env_extra):
    binp = os.path.join(tmp, "bin")
    os.makedirs(binp, exist_ok=True)
    for name, body in (("sbatch", STUB_SBATCH), ("squeue", STUB_SQUEUE),
                       ("sacct", STUB_SACCT)):
        path = os.path.join(binp, name)
        with open(path, "w") as fh:
            fh.write(body)
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP)
    with open(state_path, "w") as fh:
        fh.write('{"n": 0}')
    env = dict(os.environ)
    env["PATH"] = binp + os.pathsep + env["PATH"]
    env["STUB_STATE"] = state_path
    env["STUB_SUBMIT_DIR"] = submit_dir
    env.update(env_extra)
    return env


def _run_chain(tmp, env, extra=()):
    cmd = [sys.executable, os.path.join(ML_DIR, "archer2", "cv_chain.py"),
           "--submit-dir", tmp, "--poll", "0", "--settle", "0", "--tag", "stub",
           "--export", "DATASET=dataset_snap3,CV_FOLDS=6,WIDTH=128,MIN_SIDE=0",
           *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ML_DIR)
    return p.returncode, p.stdout + p.stderr


def test_chain_runs_to_completion() -> None:
    print("\nend to end -- three stubbed chunks finish a 6-fold sweep")
    tmp = tempfile.mkdtemp()
    try:
        env = _stub_bin(tmp, os.path.join(tmp, "stub.json"), tmp)
        rc, out = _run_chain(tmp, env)
        check(rc == 0, "exits 0 when every fold exists", f"rc={rc}")
        check(out.count("submitted job") == 3, "three chunks for 6 folds at 2 each",
              str(out.count("submitted job")))
        check("every fold has a best.json -- done" in out, "stops on completion")
        folds = folds_on_disk(
            tmp, 6, {"DATASET": "dataset_snap3", "CV_FOLDS": "6", "WIDTH": "128",
                     "MIN_SIDE": "0"}
        )
        check(sorted(folds) == list(range(6)), "all six folds on disk", str(sorted(folds)))
        check(len(set(folds.values())) == 3, "spread over three job ids",
              str(sorted(set(folds.values()))))
        check("Aggregate:  python summarise_cv.py" in out,
              "prints the pooled command for the whole chain")
        states = [f for f in os.listdir(os.path.join(tmp, "runs"))
                  if f.startswith("cv_chain_")]
        check(len(states) == 1, "one state file", str(states))
        logs = [f for f in os.listdir(os.path.join(tmp, "logs"))
                if f.startswith("cv_chain_")]
        check(len(logs) == 1 and logs[0][:-4] == states[0][:-5],
              "log and state are a matched pair", f"{logs}, {states}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_chain_stops_when_nothing_gained() -> None:
    print("\nend to end -- the no-progress guard (the 14629554 shape)")
    tmp = tempfile.mkdtemp()
    try:
        env = _stub_bin(tmp, os.path.join(tmp, "stub.json"), tmp, STUB_STALL="1")
        rc, out = _run_chain(tmp, env)
        check(rc == 1, "exits non-zero with folds still missing", f"rc={rc}")
        check(out.count("submitted job") == 1,
              "submits ONCE and stops -- not a resubmission loop",
              str(out.count("submitted job")))
        check("STOP: chunk gained no folds" in out, "says why it stopped")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_chain_attach() -> None:
    print("\nend to end -- --attach adopts a job that is already out there")
    tmp = tempfile.mkdtemp()
    try:
        env = _stub_bin(tmp, os.path.join(tmp, "stub.json"), tmp)
        # A chunk that has already run: folds 0-3 on disk, 4-5 deferred, and its log
        # written by something other than this watcher.
        os.makedirs(os.path.join(tmp, "logs"), exist_ok=True)
        lines = ["[cv] dataset=dataset_snap3 folds=6 from=0 width=128 min_side=0"]
        for f in range(4):
            d = os.path.join(tmp, "runs", f"14699999_cv6f{f}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "best.json"), "w") as fh:
                fh.write("{}")
            lines += [f"[cv] fold {f}/5  elapsed 0s  -> {d}",
                      f"[cv] fold {f} done in 3600s (elapsed 3600s of 43200s)"]
        lines += ["[cv] 4 of 6 folds completed in 43200s",
                  "[cv] NOT RUN: folds 4 5 -- not enough walltime left."]
        with open(os.path.join(tmp, "logs", "cfd-cv-gpu-14699999.out"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

        rc, out = _run_chain(tmp, env, extra=("--attach", "14699999"))
        check(rc == 0, "finishes the sweep", f"rc={rc}")
        check("attaching to job 14699999" in out, "adopts the running job")
        check(out.count("submitted job") == 1,
              "submits only the one chunk still owed", str(out.count("submitted job")))
        check("FOLD_START=4" in out, "resumes at the first fold the adopted job left")
        check("14699999" in out.split("[chain] chain: ")[1].splitlines()[0],
              "the adopted job is part of the chain for the pooled command")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_chain_respects_max_jobs() -> None:
    print("\nend to end -- --max-jobs caps the chain")
    tmp = tempfile.mkdtemp()
    try:
        env = _stub_bin(tmp, os.path.join(tmp, "stub.json"), tmp,
                        STUB_FOLDS_PER_JOB="1")
        rc, out = _run_chain(tmp, env, extra=("--max-jobs", "2"))
        check(out.count("submitted job") == 2, "stops at two chunks",
              str(out.count("submitted job")))
        check("reached --max-jobs 2" in out, "names the limit it hit")
        check(rc == 1, "non-zero, because the sweep is unfinished", f"rc={rc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    print("=" * 70)
    print("cv_chain.py log parsing and fold arithmetic")
    print("=" * 70)
    for fn in (test_clean_finish, test_walltime_truncation, test_hard_kill,
               test_no_progress, test_pair_run, test_failed_hole,
               test_folds_on_disk, test_other_sweeps_do_not_count, test_submit_command,
               test_chain_runs_to_completion, test_chain_stops_when_nothing_gained,
               test_chain_attach, test_chain_respects_max_jobs):
        fn()
    print("\n" + "=" * 70)
    if failures:
        print(f"RESULT: FAIL - {len(failures)} check(s): {failures}")
        return 1
    print("RESULT: PASS - every check")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
