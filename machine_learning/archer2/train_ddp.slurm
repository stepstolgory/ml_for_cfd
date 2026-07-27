#!/bin/bash --login
#
# 4x MI210, one node, DistributedDataParallel. This is the parallel speed-up:
# 4 processes, one GPU each, gradients all-reduced every step via RCCL.
# Effective batch = 4 x --batch-size. Only worth it once train_gpu.slurm is
# confirmed GPU-bound rather than dataloader-bound.  Guide section 6c.
#
#     sbatch archer2/train_ddp.slurm

#SBATCH --job-name=resnet-ddp
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-exc
#SBATCH --gpus=4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

module -q load pytorch/2.9.1-gpu

export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib
export OMP_NUM_THREADS=8

# Rendezvous endpoint for torch.distributed. Every rank reads these.
export MASTER_ADDR=$(scontrol show hostname "${SLURM_JOB_NODELIST}" | head -n1)
export MASTER_PORT=29500

WORK=${SLURM_SUBMIT_DIR}
DATA=${HOME}/data/cifar10
OUT=${WORK}/runs/${SLURM_JOB_ID}
mkdir -p "${OUT}" "${WORK}/logs"

# One task per GPU. --cpu-bind pins each rank to a different NUMA region
# (cores 0/8/16/24) to maximise host-to-device bandwidth. srun starts the 4
# processes; the Python code reads SLURM_PROCID / SLURM_LOCALID / SLURM_NTASKS.
srun --ntasks=4 --tasks-per-node=4 \
     --cpu-bind=verbose,map_cpu:0,8,16,24 --hint=nomultithread \
     python "${WORK}/train_resnet.py" \
        --distributed --backend nccl \
        --data-dir    "${DATA}" \
        --out-dir     "${OUT}" \
        --epochs      20 \
        --batch-size  128 \
        --num-workers 7 \
        --amp         bf16 \
        --resume
