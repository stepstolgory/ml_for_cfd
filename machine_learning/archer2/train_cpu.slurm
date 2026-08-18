#!/bin/bash --login
#
# CPU training: 8 MPI ranks x 16 threads = one fully-populated standard node
# (8 NUMA regions of 16 cores each), DDP over the mpi backend.  Guide section 6d.
#
# IMPORTANT: a comment must never share a line with an #SBATCH directive.
# checkScript and Slurm read the value to end-of-line, so a trailing comment
# (e.g. "--ntasks-per-node=8   # ...") makes int("8   # ...") fail. Keep notes
# on their own lines, as below.
#
#     checkScript archer2/train_cpu.slurm
#     sbatch      archer2/train_cpu.slurm

#SBATCH --job-name=resnet-cpu
#SBATCH --account=e609
#SBATCH --partition=standard
#SBATCH --qos=standard
# --ntasks-per-node=8 : one MPI rank per NUMA region
# --cpus-per-task=16  : 16 cores (one NUMA region) per rank
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

module -q load pytorch/2.9.1a0     # CPU build, torch.distributed backend = mpi

export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

WORK=${SLURM_SUBMIT_DIR}
DATA=${WORK}/data/cifar10          # contains cifar-10-batches-py/ (staged, download=False)
OUT=${WORK}/runs/${SLURM_JOB_ID}
mkdir -p "${OUT}" "${WORK}/logs"

srun --hint=nomultithread --distribution=block:block \
     python "${WORK}/train_resnet.py" \
        --distributed --backend mpi \
        --data-dir    "${DATA}" \
        --out-dir     "${OUT}" \
        --epochs      20 \
        --batch-size  128 \
        --num-workers 4 \
        --amp         off \
        --resume
