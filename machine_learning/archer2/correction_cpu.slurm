#!/bin/bash --login
#
# SP->DP correction ResNet (cfd_resnet.py) on ARCHER2.
# Single-process PyTorch (NOT DDP), same shape as train_cnn_cpu.slurm: one standard
# node with all 128 cores handed to PyTorch as OpenMP intra-op threads for the large
# (up to 1024x1024) convolutions. cfd_resnet.py has no DDP wiring, so a single process
# is the correct layout here.
#
# Submit from the machine_learning directory -- config.py resolves the dataset and
# _cache paths relative to itself, so the working dir must be that folder:
#     cd /work/e609/e609/$USER/machine_learning
#     mkdir -p logs
#     sbatch archer2/correction_cpu.slurm
#
# BEFORE SUBMITTING:
#   * MIN_SIDE=64 comes from diagnose_residuals.py on dataset_converged. Re-run that
#     diagnostic and reset MIN_SIDE whenever the sweep settings change -- the cutoff is
#     a property of how the data was generated, not a fixed fact about the problem.
#
#     Why 64 and not 256: dataset_converged uses a 1e-8 tolerance, which is BELOW
#     float32 eps, so SP runs can never satisfy the point-mode check and window mode
#     lets them stagnate at every resolution. The residual is therefore smooth at all
#     grid sizes (autocorrelation +0.98 even at 32^2, versus -0.07 on dataset_5e6,
#     where the coarse grids really were white rounding noise). What excludes 32^2 here
#     is magnitude, not structure: at only ~5-24x machine epsilon its signal is
#     comparable to accumulated roundoff, whereas 64^2 upward sits at 18-350+ eps and
#     climbs as N^2. Keeps 85 of the 102 pairs.
#
#     This matters because make_target() rescales every sample to unit RMS, so a
#     marginal-signal sample carries exactly the same loss weight as a strong one and
#     pins the reported relL2 up regardless of how good the model gets elsewhere.
#     See docs/model_fixes_explained.md section 4.
#   * The job checkpoints to $OUT/best.pt on the best validation improvement ratio, so
#     hitting --time no longer loses the run -- but there is still no --resume, so a
#     truncated run must be restarted from scratch. Size --epochs to finish.
#   * The venv needs pandas and matplotlib on top of the module's torch/numpy.
#     NOT seaborn and NOT scikit-learn: ml_plotter imports seaborn lazily inside the
#     SVC helpers precisely so this path does not need it (ml_plotter.py:7), and
#     scikit-learn is only pulled in by group_train_test_split, which the correction
#     path does not use. pandas comes in via scripts/plotter.load_psi.
#
# Watch val_improvement, not val_relL2: it is the ratio
#   ||(psi_sp + correction) - psi_dp|| / ||psi_sp - psi_dp||
# so below 1.0 the correction genuinely helps and at/above 1.0 it is making the field
# worse. relL2 is computed on the normalised correction shape and cannot show this.

#SBATCH --job-name=cfd-correction
#SBATCH --account=e609
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# CPU PyTorch module, then the venv that extends it (scikit-learn / pandas / seaborn).
module -q load pytorch/2.9.1a0
source /work/e609/e609/${USER}/pyenvs/cfd-ml/bin/activate

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
# (The dataset + _cache live under machine_learning on /work, so those are fine.)
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# Single process: give PyTorch the whole node (128 physical cores) for the intra-op
# (convolution) threading.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}

# Which sweep to train on. Passed explicitly so the log records it: the run that
# produced cfd-correction-14489066.out trained on dataset_converged while config.py
# said dataset_5e6, and nothing in the job script or its output captured the
# difference -- the result could not be reproduced from its own log.
DATASET=dataset_converged

# Smallest grid to train on; 0 = no filter. Set from diagnose_residuals.py -- see the
# note at the top before changing it.
MIN_SIDE=64
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

# Per-job output directory (best.pt, best.json, loss_curve.png land here).
OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}
mkdir -p "${OUT}"

cd "${SLURM_SUBMIT_DIR}"
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} --hint=nomultithread \
     python cfd_resnet.py \
        --dataset       "${DATASET}" \
        --precision     f32norm \
        --size-mode     fcn \
        ${MIN_SIDE_ARG} \
        --loss          mse \
        --width         32 \
        --depth         6 \
        --batch-size    16 \
        --held-out-re   4 \
        --epochs        60 \
        --lr            1e-4 \
        --weight-decay  1e-4 \
        --clip-grad     1.0 \
        --num-workers   8 \
        --out-dir       "${OUT}"
