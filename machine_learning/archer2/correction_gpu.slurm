#!/bin/bash --login
#
# SP->DP correction ResNet (cfd_resnet.py) on the FULL CFD dataset, single MI210.
# Same GPU layout as train_gpu.slurm (1 GPU on gpu-shd = 1/4 of a node), but it
# sources a GPU-side venv because cfd_resnet.py needs scikit-learn / pandas /
# seaborn on top of the bare pytorch-gpu module (see ONE-TIME SETUP below).
# cfd_resnet.py has no DDP wiring, so this is a single-process, single-GPU job.
#
# Submit from the machine_learning directory (config.py resolves data/_cache
# paths relative to itself):
#     cd /work/e609/e609/smikoyan/machine_learning
#     mkdir -p logs
#     checkScript archer2/correction_gpu.slurm
#     sbatch      archer2/correction_gpu.slurm
#
# ONE-TIME SETUP -- extend-venv-activate ships WITH the pytorch module, which
# only loads on a GPU node (module spider); GPU nodes have NO internet. So:
# pre-download wheels on a login node, then build+install offline in a GPU
# session. cfd_resnet.py's only extra dep (after the lazy-import diet) is pandas.
#
#   # (a) LOGIN node -- download wheels (internet + cray-python live here):
#   module load cray-python
#   pip download --dest /work/e609/e609/smikoyan/wheels pandas
#
#   # (b) interactive GPU node -- pytorch module (=> extend-venv-activate) loads here:
#   srun --gpus=1 --time=00:20:00 --partition=gpu --qos=gpu-shd --account=e609 --pty /bin/bash
#   module load load-epcc-module epcc-setup-env
#   module load pytorch/2.9.1-gpu
#   python -m venv --system-site-packages /work/e609/e609/smikoyan/pyenvs/cfd-ml-gpu
#   extend-venv-activate /work/e609/e609/smikoyan/pyenvs/cfd-ml-gpu   # now on PATH
#   source /work/e609/e609/smikoyan/pyenvs/cfd-ml-gpu/bin/activate
#   pip install --no-index --find-links=/work/e609/e609/smikoyan/wheels pandas
#   python -c "import torch, pandas; print(torch.__version__, torch.cuda.is_available())"
#   exit
#   # Do NOT pip install torch -- it comes from the pytorch-gpu module at runtime.
#
# EPCC build reference (authoritative; use it if the above drifts):
#   https://github.com/hpc-uk/build-instructions/blob/main/pyenvs/pytorch/build_pytorch_2.9.1_archer2_gpu.md
#
# CAVEATS (same as the CPU script):
#   * NO CHECKPOINTING -- if the job hits --time it loses everything. Size
#     --epochs to finish, or port save_checkpoint/maybe_resume from train_resnet.py.
#   * --norm-factor 5e-7 is tuned to the small-grid residual scale; a compromise
#     on the full set (val_relL2 is scale-free, so it stays comparable).

#SBATCH --job-name=cfd-correction-gpu
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: do NOT add #SBATCH --ntasks or --cpus-per-task on GPU jobs; Slurm
#       rejects them. They go on the srun line instead.

# Prerequisites first (from `module spider pytorch/2.9.1-gpu`), then the module
# itself. This runs on a GPU node -- the only place pytorch-gpu will load.
module -q load load-epcc-module epcc-setup-env
module -q load pytorch/2.9.1-gpu
source /work/e609/e609/smikoyan/pyenvs/cfd-ml-gpu/bin/activate

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# 1 GPU on gpu-shd is allocated 1/4 of the node: 8 of 32 cores.
export OMP_NUM_THREADS=8

OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}
mkdir -p "${OUT}"

# --- sanity check: is a GPU actually visible? --------------------------------
srun --ntasks=1 rocm-smi

# --- train -------------------------------------------------------------------
cd "${SLURM_SUBMIT_DIR}"
srun --ntasks=1 --cpus-per-task=8 --hint=nomultithread \
     python cfd_resnet.py \
        --precision   f32norm \
        --norm-factor 5e-7 \
        --size-mode   fcn \
        --use-params \
        --depth       6 \
        --epochs      60 \
        --lr          1e-3 \
        --val-frac    0.2 \
        --out-dir     "${OUT}"
