#!/bin/bash
#SBATCH --job-name=cnn-cfd
#SBATCH --account=e609
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=logs/cnn-cfd-%j.out
#SBATCH --error=logs/cnn-cfd-%j.err

# Train machine_learning/CNN_classifier.py (single- vs double-precision psi-field
# classifier) on the CFD dataset. The model is .double() with device="cpu", so
# this is a CPU/float64 job on a standard ARCHER2 node -- no GPU.
#
# /home is not mounted on compute nodes, so submit this from /work, from the
# project root (the directory that contains machine_learning/, scripts/, data/):
#     cd /work/e609/e609/$USER
#     sbatch machine_learning/archer2/train_cnn_cpu.slurm

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# --- software environment -------------------------------------------------
# torch + numpy come from the base module. pandas / scikit-learn / tqdm may come
# from a small venv (torchvision is NOT needed). The venv is activated only if it
# exists -- harmless if the base module already satisfies every import.
module -q load pytorch/2.9.1a0
VENV=/work/e609/e609/${USER}/pyenvs/cfd-ml
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

# --- CPU threading: give torch the whole node for intra-op parallelism -----
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# --- run ------------------------------------------------------------------
srun --hint=nomultithread --distribution=block:block \
     python machine_learning/CNN_classifier.py
