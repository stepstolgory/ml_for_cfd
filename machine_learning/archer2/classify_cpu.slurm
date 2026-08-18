#!/bin/bash --login
#
# CNN single-vs-double precision classifier on the CFD dataset.
# Single-process PyTorch (NOT DDP): one standard node, all 128 cores given to
# PyTorch as OpenMP intra-op threads for the 1024x1024 convolutions.
#
# Submit from the machine_learning directory (so CNN_classifier.py and its
# config-resolved paths line up):
#     cd /work/e609/e609/smikoyan/machine_learning
#     mkdir -p logs
#     checkScript archer2/classify_cpu.slurm
#     sbatch      archer2/classify_cpu.slurm

#SBATCH --job-name=cnn-cfd
#SBATCH --account=e609
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# CPU PyTorch module, then the venv that extends it with scikit-learn / tqdm.
module -q load pytorch/2.9.1a0
source /work/e609/e609/smikoyan/pyenvs/cfd-ml/bin/activate

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
# (The dataset + _cache live under machine_learning on /work, so those are fine.)
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# Single process: give PyTorch the whole node (128 physical cores) for the
# intra-op (convolution) threading.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}

cd "${SLURM_SUBMIT_DIR}"
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} --hint=nomultithread \
     python CNN_classifier.py
