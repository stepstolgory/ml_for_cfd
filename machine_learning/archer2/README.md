# Training `train_resnet.py` on ARCHER2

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

## 8. Retrieve results (run in WSL, on your machine)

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
