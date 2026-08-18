#!/bin/bash --login
#
# Single MI210 GPU. This is the default for this project: run it first and
# confirm it is GPU-bound (high throughput, GPU busy in rocm-smi) BEFORE
# reaching for 4-GPU DDP.  Guide section 6b.
#
# Submit from the directory that contains train_resnet.py:
#     sbatch archer2/train_gpu.slurm

#SBATCH --job-name=resnet-cifar
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: do NOT add #SBATCH --ntasks or --cpus-per-task on GPU jobs; Slurm
#       rejects them. They go on the srun line instead.

module -q load pytorch/2.9.1-gpu

# /home is not mounted on compute nodes. Redirect anything that writes under
# $HOME (torch hub cache, matplotlib, triton cache) onto /work.
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# 1 GPU on gpu-shd is allocated 1/4 of the node: 8 of 32 cores.
export OMP_NUM_THREADS=8

WORK=${SLURM_SUBMIT_DIR}
DATA=${HOME}/data/cifar10          # staged in advance; download=False
OUT=${WORK}/runs/${SLURM_JOB_ID}
mkdir -p "${OUT}" "${WORK}/logs"

# --- sanity check: is a GPU actually visible? --------------------------------
srun --ntasks=1 rocm-smi

# --- train -------------------------------------------------------------------
srun --ntasks=1 --cpus-per-task=8 --hint=nomultithread \
     python "${WORK}/train_resnet.py" \
        --data-dir    "${DATA}" \
        --out-dir     "${OUT}" \
        --epochs      20 \
        --batch-size  128 \
        --num-workers 7 \
        --amp         bf16 \
        --resume
