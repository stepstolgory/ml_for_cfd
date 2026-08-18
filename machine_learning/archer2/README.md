# ARCHER2 job scripts

**This directory holds two unrelated families of job script, and until 2026-08-06
this README only documented the one that is no longer the project.**

| | scripts | what it is |
|---|---|---|
| **The CFD correction model — the live path** | `correction_cv_gpu.slurm`, `correction_gpu.slurm`, `capacity_sweep_gpu.slurm`, `correction_cpu.slurm` *(deprecated)* | Trains `cfd_resnet.py`, the SP→DP correction model. **Start here.** |
| The CIFAR-10 warm-up | `train_gpu.slurm`, `train_ddp.slurm`, `train_cpu.slurm`, `train_cnn_cpu.slurm`, `classify_cpu.slurm` | Trains `train_resnet.py` on CIFAR-10. The tutorial exercise that came before the CFD work. Still correct, still runnable; documented from "Training `train_resnet.py`" below. |

---

## The CFD correction model

`correction_cv_gpu.slurm` is what current work runs: it loops the cross-validation
folds inside one 12 h job, because `MaxJobsPerUser = 1` on every GPU QoS means a
multi-job sweep buys no wall-clock time and `--array` is rejected outright.

Each script's own header carries the detail — why no venv is needed, why pandas
must not come back, and the hard GPU check. `docs/HANDOFF.md` carries the
results and the submission procedure. What follows is only the knob list.

```bash
cd /work/e609/e609/<user>/machine_learning_gpu
sbatch --export=ALL,DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
```

| knob | default | notes |
|---|---|---|
| `DATASET` | `dataset_spdpconv` | **Not optional in practice.** The default has no ζ and no snapshots, so `R_SP=1` or `TARGET=dzeta` against it aborts at startup. |
| `CV_FOLDS` / `FOLD_START` | 0 / 0 | 15 folds do not fit a 12 h wall; the script stops cleanly and prints a resume line. |
| `WIDTH` / `DEPTH` | 64 / 6 | 128 is the current best. Depth is a capacity knob, **not** a receptive-field one — `DEFAULT_DILATIONS` wraps, so depth 8 moves the field only 257→269 px. |
| `EPOCHS` `LR` `LOSS` `MIN_SIDE` | 60 / — / mse / 64 | |
| `PADDING` | `zeros` | Note this differs from `correction_gpu.slurm`'s `replicate`, deliberately, so it matches the runs it is compared against. |
| `SNAPSHOTS` | `none` | `train` augments training and validates on converged pairs only — the only setting comparable with `ml_run_log.xlsx`. |
| `LAPLACIAN` `R_SP` `TARGET` | 0 / 0 / c | All three measured and closed; see HANDOFF. |
| `PARAMS` | 1 | `0` drops the `eff_re`/`log2(grid)`/`is_irrot` conditioning planes. |
| `CONVERGENCE` | 1 | `0` drops the two convergence planes. |

> **`PARAMS` and `CONVERGENCE` are not independent.** The convergence planes ride
> *inside* the conditioning params vector, so `cfd_resnet.py` aborts on
> `--no-params` without `--no-convergence-feature`; the script refuses the
> combination up front rather than spending a queue slot to discover it. So
> `PARAMS=0` is a **two-variable** change against a `--snapshots train` baseline —
> to test the params planes alone, run against `14567818`, which is
> `--snapshots none`.
>
> **`CONVERGENCE=0` with snapshots on is settled and should not be re-run.** Job
> 14653101 stopped after 4 folds, all above **7.0** against a ~0.53 baseline: the
> planes are a precondition for snapshot augmentation, not a bundled extra.

> **Read the `[cv]` banner in the first minute.** It prints every knob, and a
> *missing* field — not a wrong value — is the signature of a stale rsync to
> `machine_learning_gpu/`. That has cost three allocations.

> **Resume with the full knob set.** The script now echoes it. `--export=ALL`
> propagates the *submitting* shell, and a fresh login shell has none of these,
> so a resume that passes only `FOLD_START` silently reverts to
> `dataset_spdpconv`, width 64, no snapshots.

---

# Training `train_resnet.py` on ARCHER2

**The CIFAR-10 warm-up exercise, not the CFD work.** Kept because the scripts and
`train_resnet.py` still exist and still run.

Ordered walkthrough for running the CIFAR-10 ResNet on ARCHER2's MI210 GPUs,
including 4-GPU DistributedDataParallel (DDP). Budget: `e609`.

Placeholders to substitute:
- `<user>` – your ARCHER2 username
- work directory is `/work/e609/e609/<user>` (the `${HOME/home/work}` trick in
  the job scripts turns `/home/e609/e609/<user>` into this automatically)

Files involved:
- `train_resnet.py` – the trainer (single-GPU, 4-GPU DDP, and CPU/MPI in one)
- `archer2/train_gpu.slurm` – 1x MI210 (run this first)
- `archer2/train_ddp.slurm` – 4x MI210 DDP (the parallel speed-up)
- `archer2/train_cpu.slurm` – CPU fallback
- `tutorial_data/cifar-10-python.tar.gz` – the dataset you already have locally

---

## 1. Copy code + data to `/work` (run in WSL, on your machine)

`/home` is not mounted on compute nodes, so everything lives on `/work`.
You already have the dataset tarball, so nothing is ever downloaded on the
cluster.

```bash
cd ~/summer_internship/machine_learning
REMOTE=<user>@login.archer2.ac.uk
DEST=/work/e609/e609/<user>/cfd-ml

rsync -avP train_resnet.py archer2 "${REMOTE}:${DEST}/"
rsync -avP tutorial_data/cifar-10-python.tar.gz "${REMOTE}:${DEST}/data/cifar10/"
```

## 2. Log in and extract the dataset (on an ARCHER2 login node)

torchvision with `download=False` expects `<data-dir>/cifar-10-batches-py/`.
Login nodes *can* reach the internet, but you do not need it — just untar.

```bash
ssh <user>@login.archer2.ac.uk
cd /work/e609/e609/<user>/cfd-ml/data/cifar10
tar xzf cifar-10-python.tar.gz          # -> creates cifar-10-batches-py/
ls cifar-10-batches-py                  # data_batch_1..5, test_batch, batches.meta
```

## 3. (Optional) verify the software environment on a login node

The CPU module loads on a login node, so you can confirm imports resolve. The
GPU module cannot (Python 3.11 vs 3.10), so only smoke-test imports here.

```bash
module -q load pytorch/2.9.1a0
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

If `import torchvision` fails, extend the module with a venv (guide section 3):

```bash
module -q load pytorch/2.9.1a0
PYVENV_ROOT=/work/e609/e609/<user>/pyenvs/cfd-ml
python -m venv --system-site-packages ${PYVENV_ROOT}
extend-venv-activate ${PYVENV_ROOT}
source ${PYVENV_ROOT}/bin/activate
python -m pip install --no-build-isolation torchvision
```

## 4. Validate the job script, then submit the single-GPU run

Always `checkScript` before spending queue time on a typo.

```bash
cd /work/e609/e609/<user>/cfd-ml
mkdir -p logs
checkScript archer2/train_gpu.slurm
sbatch archer2/train_gpu.slurm
```

## 5. Monitor

```bash
squeue -u $USER                       # do not poll more than once a minute
tail -f logs/resnet-cifar-<jobid>.out
```

You want to see lines like:

```
[config] device=cuda:0 backend=none world_size=1 params=21.28M batch/rank=128 amp=bf16 epochs=20
[epoch   1/20] loss=1.5231 val_acc= 52.10% lr=0.0994 time=  18.3s throughput=  2460 img/s
```

`throughput` and `time` are what tell you whether DDP will help (see step 6).

## 6. Scale to 4 GPUs with DDP (the parallel speed-up)

Only move here once the single-GPU run is **GPU-bound**: during it, in a second
shell, `srun --jobid=<jobid> --overlap rocm-smi --showuse` should show the GPU
busy (not stalled waiting on the dataloader). If the GPU is idle a lot, raise
`--num-workers` / `--batch-size` first — DDP will not fix a dataloader
bottleneck.

```bash
checkScript archer2/train_ddp.slurm
sbatch archer2/train_ddp.slurm
```

What changes vs single-GPU:
- `srun --ntasks=4` launches 4 processes; each grabs one GPU
  (`SLURM_LOCALID` -> `cuda:0..3`).
- Every process runs the full model; gradients are averaged across GPUs each
  step via RCCL (the `nccl` backend string). Weights stay identical.
- `DistributedSampler` shards the data so each GPU sees a different 1/4, and
  `set_epoch(epoch)` reshuffles differently each epoch.
- Effective batch size = `4 x 128 = 512`. If accuracy drops, that is the usual
  large-batch effect; scale `--lr` up or add warmup.
- `--qos=gpu-exc` needs `--exclusive` and explicit `--nodes` (both set).

## 7. Chain jobs past the 12 h GPU walltime ceiling

Checkpointing + `--resume` is already built in (`ckpt_latest.pt` written every
epoch). To run longer than one QoS slot, chain dependent jobs — each resumes
where the last stopped:

```bash
JOB1=$(sbatch --parsable archer2/train_ddp.slurm)
JOB2=$(sbatch --parsable --dependency=afterany:${JOB1} archer2/train_ddp.slurm)
sbatch --dependency=afterany:${JOB2} archer2/train_ddp.slurm
```

## 8. Run a k-fold sweep to completion without babysitting it

15 folds do not fit one 12 h slot. `correction_cv_gpu.slurm` stops cleanly and prints a
resume line, but someone still has to be there to paste it — and the queue wait for the
next chunk only starts when they do. `cv_chain.py` does it instead: submit, wait, read
the log, submit the next chunk, until every fold has a `best.json`.

It runs on the **login node**, not in a job (compute nodes cannot call `sbatch`), and
imports nothing outside the standard library, so no `module load` is needed.

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu
nohup python3 archer2/cv_chain.py --tag minside0 \
  --export DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train,MIN_SIDE=0 \
  >/dev/null 2>&1 &
```

Its first line names its own log, which is where everything after that goes:

```bash
tail -f logs/cv_chain_minside0_<timestamp>.log
```

The log and the chain-state JSON (`runs/cv_chain_<tag>_<timestamp>.json`) are named per
chain rather than fixed, so two sweeps days apart cannot truncate or interleave each
other's record of which job ids belong together — the one thing the chain exists to keep
straight.

| Flag | Default | What it is for |
|---|---|---|
| `--export` | none | The knobs, exactly as `sbatch --export` takes them. `FOLD_START`/`FOLD_LIST` are set by the watcher and ignored here |
| `--tag` | `<CV_FOLDS>f` | Names the log and state files. Use something you will recognise |
| `--attach JOBID` | — | Adopt a sweep already queued or running instead of submitting a first chunk |
| `--poll` | 300 s | Between `squeue` checks. Queue waits are hours; faster only loads the login node |
| `--max-jobs` | 5 | Chunks before it gives up and says what is still missing |
| `--dry-run` | — | Print the `sbatch` for the next chunk and exit |

**It owns the configuration; the log only tells it which folds landed.** It deliberately
does *not* reuse the job's own `[cv] Resume with: …` line — that line printed
`FOLD_START` and dropped every other knob on job 14621620, and even the repaired version
omits `MIN_SIDE` (see `logs/cfd-cv-gpu-14655487.out`). Every fold it believes is finished
is confirmed against `runs/<jobid>_cv<K>f<N>/best.json`, and a disagreement is logged with
the file winning.

**It stops rather than looping** when every fold exists, when `--max-jobs` is reached,
when a job ends `CANCELLED`, or when a chunk it submitted gained no folds — job 14629554
exited cleanly in 77 s having completed nothing, and resubmitting that is an infinite
loop. To stop it by hand: `pkill -f cv_chain.py` (that leaves any running Slurm job
alone; `scancel` it separately if you want it gone).

**Restarting after a login-node reboot**: find the last job id in the chain's state file
and re-attach.

```bash
python3 archer2/cv_chain.py --attach <last jobid> --tag minside0 --export <same knobs>
```

Behaviour is covered by `../diagnostics/tests/test_cv_chain.py`, which runs the whole
loop against stubbed `sbatch`/`squeue`/`sacct` and parses the real logs in
`machine_learning/logs/`.

## 8b. Four folds at a time, on an exclusive node

`gpu-exc` allocates a whole node — 4 GPUs, 32 cores — and charges for all of it, so
running one fold there costs 4× the node-hours of `gpu-shd` and finishes no sooner.
`archer2/correction_cv_exc.slurm` runs folds in **groups of 4**, one per GPU, which is
the same node-hours you are already being charged for ~4× the throughput.

```bash
cd /work/e609/e609/smikoyan/machine_learning_gpu
sbatch --export=ALL,DATASET=dataset_snap8,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train archer2/correction_cv_exc.slurm
```

**Measured on job 14722007 (2026-08-12): 15 folds in 8.1 h**, `group done in 7287s
(slowest fold 7286s)` — the four ran genuinely concurrently. Sequentially the same sweep
is ~30 h and three 12 h chunks.

Same trainer and same artefacts as the sequential script, so `cv_chain.py` drives it with
`--slurm-script archer2/correction_cv_exc.slurm`, and folds from the two are
interchangeable when resuming.

**Watching it is different**, because each fold writes to its own
`runs/<jobid>_cv<K>f<N>/train.log` and the job log only gains content at group
boundaries — that ordering is what keeps `collect_runs.py` able to attribute epochs to
folds. So:

```bash
tail -f /work/e609/e609/smikoyan/machine_learning_gpu/runs/<JOBID>_cv15f*/train.log
```

**Check concurrency in the first ten minutes.** All four `train.log` files should be
growing; if only one is, the job steps serialised and you are paying for a node to run
one fold. Confirm with `srun --jobid=<JOBID> --overlap rocm-smi --showuse`, and if so
resubmit with `LAUNCHER=direct` in the `--export` list to bypass `srun` step allocation.
`PARALLEL` controls the group size, and the startup check aborts in seconds if fewer GPUs
are visible than `PARALLEL` asks for.

`gpu-shd` gives one GPU, so parallel folds are `gpu-exc` only. Untested and worth a try:
`--gpus=2 --export=ALL,PARALLEL=2` on `gpu-shd`, which would be half the charge for 2×
throughput — the startup check makes it free to find out.

## 9. Retrieve results (run in WSL, on your machine)

```bash
rsync -avP <user>@login.archer2.ac.uk:/work/e609/e609/<user>/cfd-ml/runs ./archer2_runs
```

`runs/<jobid>/ckpt_best.pt` holds the best-validation weights;
`logs/*.out` holds per-epoch loss / val-acc / throughput.

---

## Post-hoc checks

| Command | Purpose |
|---|---|
| `sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,State` | resource usage after the fact |
| `sprio -l` | why a queued job is not running |
| `srun --jobid=<jobid> --overlap rocm-smi --showuse` | live GPU utilisation |

## What was fixed vs `resNet_tutorial2.py`

Correctness: `model.train()/eval()` around the loops (BatchNorm), dropped the
unused `batch_size=16`, `download=False` on compute, `AdaptiveAvgPool2d(1)`
instead of a hard-coded 7x7 map, real seeding of numpy/torch.
Performance: no 32->224 resize (train natively at 32x32 with a CIFAR stem),
removed the per-batch `empty_cache()/gc.collect()`, added `num_workers` +
`pin_memory` + `persistent_workers`, bf16 autocast, `bias=False` before
BatchNorm, and a cosine LR schedule. Plus argparse, per-epoch checkpoint +
auto-resume, and throughput logging.
