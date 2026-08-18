#!/bin/bash --login
#
# SP->DP correction ResNet (cfd_resnet.py) on a single MI210 GPU.
# Mirrors archer2/correction_cpu.slurm flag for flag -- keep the two in step, so a
# CPU and a GPU run of the same settings are comparable. cfd_resnet.py has no DDP
# wiring, so this is a single-process, single-GPU job.
#
# Submit from the machine_learning directory (config.py resolves the dataset and
# _cache paths relative to itself, so the working dir must be that folder):
#     cd /work/e609/e609/$USER/machine_learning
#     mkdir -p logs
#     sbatch archer2/correction_gpu.slurm
#
# ---------------------------------------------------------------------------
# DEPENDENCIES -- read this if the job dies at import
# ---------------------------------------------------------------------------
# The correction path needs torch + numpy + matplotlib. Nothing else.
#
# It used to also pull in pandas and torchvision, and those were the cause of the
# repeated "numpy version mismatch" aborts on this partition. Both are compiled
# against something the module already provides -- pandas against a specific numpy
# C ABI, torchvision against an exact torch version -- so installing either into a
# venv layered over the module's torch/numpy gives you two incompatible halves.
# pip cannot fix that by resolving harder; the constraint is binary compatibility.
#
# Both are now gone from this path:
#   * pandas   was reached through scripts/plotter.load_psi. That is pure numpy now
#              (np.loadtxt, which is correctly rounded where the old pandas parser
#              was 1 ulp out). The DataFrame code that remains in plotter.py and
#              ml_plotter.py imports pandas lazily, inside the functions using it.
#   * torchvision supplied transforms.Compose and nothing else -- now a local class
#              in create_cfd_dataset.py.
# Verified by running this trainer end to end with both replaced by stubs that raise
# ImportError on import.
#
# NO VENV IS NEEDED. Measured on a GPU node, 2026-07-29, pytorch/2.9.1-gpu:
#
#   Python 3.11.7
#   torch 2.9.1+rocm6.3   numpy 2.4.4   torch.cuda.is_available() True
#   matplotlib 3.10.9                      <- the only extra this path needs
#   import pandas       -> ValueError: numpy.dtype size changed, may indicate binary
#                          incompatibility. Expected 96 from C header, got 88 from
#                          PyObject
#   import torchvision  -> OK
#
# So the module already provides everything: torch, numpy and matplotlib. tqdm comes
# in with torch. There is nothing left to install, and the venv line below is gone.
#
# The pandas failure above is worth understanding before anyone tries to "fix" it by
# installing something. That pandas is cray-python's, at
# /opt/cray/pe/python/3.11.7/lib/python3.11/site-packages/pandas, built against the
# numpy 1.x ABI -- while the pytorch module supplies numpy 2.4.4. Both halves are
# system-provided and still on sys.path together, so no venv arrangement fixes it
# cleanly; the only clean fix was to stop importing pandas on this path at all.
# If a future change reintroduces a pandas import anywhere reachable from
# cfd_resnet.py, this job dies at import with exactly that ValueError.
#
# EPCC build reference (authoritative; use it if the above drifts):
#   https://github.com/hpc-uk/build-instructions/blob/main/pyenvs/pytorch/build_pytorch_2.9.1_archer2_gpu.md
#
# Watch val_improvement, not val_relL2: it is the ratio
#   ||(psi_sp + correction) - psi_dp|| / ||psi_sp - psi_dp||
# so below 1.0 the correction genuinely helps and at/above 1.0 it is making the field
# worse. relL2 is computed on the normalised correction shape and cannot show this.

#SBATCH --job-name=cfd-correction-gpu
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --gpus=1
# 12 h is the gpu-shd QoS maximum, and it is requested deliberately: the GPU epoch time
# has never been measured, there is no --resume, and a job killed at the wall loses
# everything after best.pt. Cut this back once a run has reported its s/epoch -- a
# shorter request backfills sooner and so tends to start earlier.
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: do NOT add #SBATCH --ntasks or --cpus-per-task on GPU jobs; Slurm
#       rejects them. They go on the srun line instead.
# NOTE: keep %j here rather than the %A_%a that is conventional for arrays. %j is the
#       per-task job id, so it is already unique per array task AND it equals
#       $SLURM_JOB_ID, which is what names the run directory below. Switching to
#       %A_%a breaks that correspondence and stops collect_runs.py pairing a log with
#       its best.json (it matches the trailing digits of the filename).

# Prerequisites first (from `module spider pytorch/2.9.1-gpu`), then the module
# itself. This runs on a GPU node -- the only place pytorch-gpu will load.
module -q load load-epcc-module epcc-setup-env
module -q load pytorch/2.9.1-gpu
# No venv: the module already provides torch, numpy and matplotlib. See the header.

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# 1 GPU on gpu-shd is allocated 1/4 of the node: 8 of 32 cores.
export OMP_NUM_THREADS=8

# Which sweep to train on. Passed explicitly so the log records it -- see the note in
# correction_cpu.slurm about a run whose dataset could not be recovered from its log.
# dataset_spdpconv (2026-07-29) is the current one; its predecessors have an
# unconverged DP reference (dataset_converged) or early-stopping SP runs at 1024^2
# (dataset_dpconv) and must not be trained on.
DATASET=${DATASET:-dataset_spdpconv}

# Smallest grid to train on; 0 = no filter. Set from diagnose_residuals.py, which is
# unchanged at 64 across dataset_converged, dataset_dpconv and dataset_spdpconv.
# Re-run that diagnostic and reset this whenever the sweep settings change.
MIN_SIDE=${MIN_SIDE:-64}
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

# Defaults match correction_cpu.slurm so the two are directly comparable. Override at
# submit time rather than editing this file:
#     sbatch --export=ALL,WIDTH=96,EPOCHS=90 archer2/correction_gpu.slurm
WIDTH=${WIDTH:-64}
DEPTH=${DEPTH:-6}
LR=${LR:-1e-4}
PADDING=${PADDING:-replicate}
LOSS=${LOSS:-mse}

# Train on EVERY pair, with no validation split -- the deployment model, the
# "combination of all folds". Cross-validation measures the method; this produces the
# weights you would actually deploy, trained on 15/15 of the data instead of 14/15.
#
#     sbatch --export=ALL,NO_VAL=1,DATASET=dataset_snap3,WIDTH=128,SNAPSHOTS=train \
#       archer2/correction_gpu.slurm
#
# THE RUN HAS NO SCORE, and cannot be given one: every pair is a training pair, so any
# improvement ratio computed from this sweep is a training number. Quote the CV plateau
# (0.5928, CI [0.4585, 0.7272]) as its expected performance. `analyse_checkpoint.py`
# refuses --split val on the resulting checkpoint for exactly this reason.
NO_VAL=${NO_VAL:-0}

# 55 rather than 60 under NO_VAL, because with no validation there is no early stopping
# and no epoch selection -- the last epoch IS the model, so the count has to be chosen
# in advance. 55 is the middle of the best-epoch range the 15 snap3 folds actually
# picked (50-57), and job 14545701 plateaued by ~50 with its last ten epochs moving the
# robust metric by less than 0.005.
if [ "${NO_VAL}" = "1" ]; then EPOCHS=${EPOCHS:-55}; else EPOCHS=${EPOCHS:-60}; fi

# Convergence snapshots: none | train | both. `train` is the current best configuration
# (paired -0.0681, CI [-0.1310, -0.0052], 13/15 folds) and switches on the two
# convergence planes with it. Default none so no existing comparison shifts.
SNAPSHOTS=${SNAPSHOTS:-none}
SNAP_ARG=""
if [ "${SNAPSHOTS}" != "none" ]; then SNAP_ARG="--snapshots ${SNAPSHOTS}"; fi

# Validation split. Default is the single held-out-Re draw.
#
# For the full cross-validation sweep use archer2/correction_cv_gpu.slurm, which loops
# the folds inside one job. Do NOT reach for `sbatch --array=0-4` here: the GPU QoS
# allows MaxSubmitJobsPerUser=2, so a five-task array is rejected outright with
# QOSMaxSubmitJobPerUserLimit, and MaxJobsPerUser=1 means the folds would run
# sequentially even if it were accepted. This script stays useful for re-running ONE
# fold, e.g. --export=ALL,CV_FOLDS=5,FOLD=3.
#
# SLURM_ARRAY_TASK_ID is still honoured, and deliberately beats an exported FOLD, in
# case those limits are ever raised: --export=ALL hands every task the same environment,
# so a FOLD left in the submitting shell would otherwise make every task train the same
# fold and report a cross-validation spread of zero -- a bug that reads as a result.
CV_FOLDS=${CV_FOLDS:-0}
FOLD=${SLURM_ARRAY_TASK_ID:-${FOLD:-0}}

# HELD_RE names exact Reynolds numbers and beats both of the others. It is the only way
# to validate on an ENDPOINT -- pick_held_out_re and cv_folds_re both drop Re = -1 and
# the largest Re on purpose, so neither can ever measure extrapolation past the sampled
# range. For the Level 2 test:
#     sbatch --export=ALL,HELD_RE=3.7 archer2/correction_gpu.slurm
HELD_RE=${HELD_RE:-}
if [ "${NO_VAL}" = "1" ]; then
    # First, and it refuses to share: a held-out set is the one thing this mode does
    # not have, so silently letting HELD_RE or CV_FOLDS through would produce something
    # that is neither the deployment model nor a measured one. cfd_resnet.py aborts on
    # the combination too; this is the earlier, cheaper failure.
    if [ -n "${HELD_RE}" ] || [ "${CV_FOLDS}" -gt 1 ]; then
        echo "[slurm] ERROR: NO_VAL=1 trains on everything -- HELD_RE/CV_FOLDS cannot" >&2
        echo "[slurm]        also apply. Drop one." >&2
        exit 1
    fi
    SPLIT_ARG="--no-val"
    TAG="alldata_w${WIDTH}d${DEPTH}"
elif [ -n "${HELD_RE}" ]; then
    SPLIT_ARG="--held-out-re-values ${HELD_RE}"
    TAG="held$(echo "${HELD_RE}" | tr -d ' .-')"
elif [ "${CV_FOLDS}" -gt 1 ]; then
    SPLIT_ARG="--cv-folds ${CV_FOLDS} --fold ${FOLD}"
    TAG="cv${CV_FOLDS}f${FOLD}"
else
    SPLIT_ARG="--held-out-re 4"
    TAG="w${WIDTH}d${DEPTH}"
fi

# Per-job output directory (best.pt, best.json, shrink.json, loss_curve.png land here).
OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}_${TAG}
mkdir -p "${OUT}"

echo "[slurm] width=${WIDTH} depth=${DEPTH} epochs=${EPOCHS} lr=${LR} loss=${LOSS}" \
     "padding=${PADDING} snapshots=${SNAPSHOTS} min_side=${MIN_SIDE}" \
     "${SPLIT_ARG} out=${OUT}"

cd "${SLURM_SUBMIT_DIR}"

# --- sanity check: is a GPU actually visible? --------------------------------
# cfd_resnet.py picks its device with torch.cuda.is_available() and falls back to CPU
# silently. On a GPU allocation that fallback is never what you want -- it burns GPU
# node-hours at CPU speed and the log looks normal -- so fail the job here instead.
# (The ROCm build of PyTorch reports AMD devices through the `cuda` API.)
srun --ntasks=1 rocm-smi
srun --ntasks=1 python -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('FATAL: torch.cuda.is_available() is False -- this job would have '
             'trained on CPU. Check the pytorch-gpu module loaded and that no '
             'pip-installed torch is shadowing it.')
print(f'[gpu] torch {torch.__version__} on {torch.cuda.get_device_name(0)}')
" || exit 1

# --- train -------------------------------------------------------------------
srun --ntasks=1 --cpus-per-task=8 --hint=nomultithread \
     python cfd_resnet.py \
        --dataset       "${DATASET}" \
        --precision     f32norm \
        --size-mode     fcn \
        ${MIN_SIDE_ARG} \
        ${SPLIT_ARG} \
        ${SNAP_ARG} \
        --loss          "${LOSS}" \
        --width         "${WIDTH}" \
        --depth         "${DEPTH}" \
        --padding-mode  "${PADDING}" \
        --batch-size    16 \
        --epochs        "${EPOCHS}" \
        --lr            "${LR}" \
        --weight-decay  1e-4 \
        --clip-grad     1.0 \
        --num-workers   8 \
        --out-dir       "${OUT}"
