#!/bin/bash --login
#
# DEPRECATED as of 2026-07-29 -- use archer2/correction_gpu.slurm instead.
# Training moved to the GPU partition once the pandas/numpy ABI clash that was
# aborting those jobs at import was fixed (commit "Drop pandas and torchvision from
# the ML training path"). This file is kept because it is the provenance for every
# run up to and including 14545701, and because the measured CPU epoch costs below
# are still the reference for sizing --time. Do not submit it for new work: results
# from the two partitions should not be mixed in one comparison.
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
#   * MIN_SIDE=64 comes from diagnose_residuals.py, and is unchanged across
#     dataset_converged, dataset_dpconv and dataset_spdpconv. Re-run that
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
#   * The venv needs ONLY matplotlib on top of the module's torch/numpy.
#     NOT pandas, NOT torchvision, NOT seaborn, NOT scikit-learn:
#       - pandas was reached via scripts/plotter.load_psi, which is now pure numpy
#         (and, as it happens, correctly rounded where the pandas parser was 1 ulp
#         out); the remaining DataFrame code in plotter/ml_plotter imports pandas
#         lazily inside the functions that need it.
#       - torchvision supplied transforms.Compose and nothing else. That is now a
#         local class in create_cfd_dataset.py.
#       - seaborn is imported lazily inside the SVC helpers (ml_plotter.py).
#       - scikit-learn is only pulled in by group_train_test_split, unused here.
#     This is not cosmetic. pandas and torchvision are compiled against a specific
#     numpy ABI and a specific torch version respectively, so layering them over a
#     module-provided torch/numpy is what was aborting the GPU jobs at import time.
#     Verified by running this trainer end to end with both packages replaced by
#     stubs that raise ImportError.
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
#
# dataset_spdpconv (2026-07-29) is the current one. Its predecessors are kept only
# for comparison and should not be trained on:
#   dataset_converged  DP reference never converged at >=512^2; at 1024^2 it sits
#                      3.7x further from truth than the SP->DP gap it defines. Jobs
#                      14518655/14519804/14519841/14523085 used it, so none of their
#                      absolute numbers are quotable.
#   dataset_dpconv     DP fixed (point mode, 1e-11), but 5 of 17 SP runs at 1024^2
#                      stopped 3-5x early on a window-mode plateau.
#   dataset_spdpconv   both fixed. Amplitude sigma at 1024^2 is 0.262, inside the
#                      log10(2)=0.30 budget, against 0.915 before.
DATASET=${DATASET:-dataset_spdpconv}

# Smallest grid to train on; 0 = no filter. Set from diagnose_residuals.py -- see the
# note at the top before changing it.
MIN_SIDE=${MIN_SIDE:-64}
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

# Overridable at submit time so a sweep does not need one edited copy of this file per
# job:  sbatch --export=ALL,DEPTH=8,EPOCHS=90 archer2/correction_cpu.slurm
#
# WIDTH defaults to 64, not 32. Measured, not assumed: width 64 took the robust
# improvement ratio from 1.0582 (job 14518655) to 0.8022 (job 14519804) -- the first
# result below 1.0, i.e. the first correction that actually helps. The 64->32 cut listed
# as a fix in docs/model_fixes_explained.md section 3.9 was wrong; capacity was never
# the problem. At 453k params it is still UNDERFIT (train 0.517 vs val 0.584), so more
# capacity is a live option rather than an overfitting risk.
#
# Measured cost, 85 pairs, min_side 64, one standard node:
#   WIDTH=32 DEPTH=6    77 s/epoch    76 min for 60 epochs   (job 14518655)
#   WIDTH=64 DEPTH=6   195 s/epoch   3.25 h for 60 epochs    (job 14519804)
# Scales roughly as WIDTH^2 * DEPTH * EPOCHS from there, so WIDTH=64 DEPTH=8 is ~4.3 h.
# Raise --time above 6 h before going past that.
WIDTH=${WIDTH:-64}
DEPTH=${DEPTH:-6}
EPOCHS=${EPOCHS:-60}
LR=${LR:-1e-4}

# Convolution padding. Default changed from zeros after the boundary artefact measured
# on 14519804: the prediction error carries steps at a power-of-two ladder of offsets
# from the domain edge (512^2 y-edges at 1/8/16/32/64, 4.5x the median gradient, absent
# from the target) -- each dilated layer injecting a step at `dilation` pixels from the
# border. Set PADDING=zeros to reproduce runs up to 14519841.
PADDING=${PADDING:-replicate}

# Data term. Do NOT set this to physics/both without re-reading the note below: job
# 14519841 ran --loss both at the same width and was worse on every raw metric (robust
# 0.9000 vs 0.8022, relL2 0.7109 vs 0.6733, dAmp 0.330 vs 0.316). The physics residual
# only applies to the 5 irrotational (Re=-1) training pairs, where the Laplace equation
# holds EXACTLY -- so failing there is the strongest form of the test. Note also that
# its epoch-1 train_loss was 270.99 against 1.985 for mse, i.e. --physics-weight 1.0
# lets the physics term outweigh the data term ~270x; if it is ever revisited, scale it
# down first.
LOSS=${LOSS:-mse}

# Validation split. Default is the single held-out-Re draw. For cross-validation set
# CV_FOLDS=5 and submit FOLD=0..4 as five jobs -- the folds are disjoint and exhaustive,
# so they cover every interior Re exactly once:
#   for f in 0 1 2 3 4; do
#     sbatch --export=ALL,CV_FOLDS=5,FOLD=$f archer2/correction_cpu.slurm
#   done
CV_FOLDS=${CV_FOLDS:-0}
FOLD=${FOLD:-0}
if [ "${CV_FOLDS}" -gt 1 ]; then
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
     "padding=${PADDING} ${SPLIT_ARG} out=${OUT}"

cd "${SLURM_SUBMIT_DIR}"
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} --hint=nomultithread \
     python cfd_resnet.py \
        --dataset       "${DATASET}" \
        --precision     f32norm \
        --size-mode     fcn \
        ${MIN_SIDE_ARG} \
        ${SPLIT_ARG} \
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
