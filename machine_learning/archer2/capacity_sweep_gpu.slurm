#!/bin/bash --login
#
# Capacity sweep: cross-validate the correction model at several widths, in ONE job.
#
#     cd /work/e609/e609/$USER/machine_learning_gpu
#     mkdir -p logs
#     sbatch archer2/capacity_sweep_gpu.slurm
#
#     WIDTHS="16 32 64 128" sbatch archer2/capacity_sweep_gpu.slurm   # both sides of the curve
#
# WHY
# Job 14550702 measured val/train robust at 1.12-2.32 across folds, mean 1.64, against
# a train robust of 0.638. The model fits what it sees and does not transfer: 453k
# parameters at width 64 against 70 training pairs. That is the one problem established
# independently of any single fold, so shrinking the model is the first thing to try.
#
# It has to be cross-validated, not run once per width. The fold-to-fold sd is 0.254,
# so a single-split comparison between two widths would be reading a difference of a
# few hundredths off a +-0.5 measurement -- exactly the mistake that made every earlier
# comparison in this project meaningless.
#
# WHY ONE JOB
# The GPU QoS allows MaxJobsPerUser=1, so widths would run sequentially however they are
# submitted, and MaxSubmitJobsPerUser=2 makes a job per width impossible anyway. Looping
# inside one job also means no queue wait between them.
#
# COST
# Roughly quadratic in width. Measured at width 64: ~10 min/fold, so 5 folds is ~50 min.
# Expect ~3 min/fold at 32 and ~1 min at 16, i.e. WIDTHS="16 32 64" is about 1.2 h all
# in. Adding 128 costs a further ~3.3 h and is what turns three points on one side into
# an actual curve with a minimum -- worth it if the wall allows.
#
# READING IT
#     python summarise_cv.py runs/<jobid>_w16_cv5f*/best.json
#     python summarise_cv.py runs/<jobid>_w32_cv5f*/best.json
#     python summarise_cv.py runs/<jobid>_w64_cv5f*/best.json
# Compare the mean +- sd across widths. A width only wins if it beats another by more
# than about 2 sd; anything less is unresolved, and the honest answer is then "capacity
# is not the lever" rather than "the smallest number is best".

#SBATCH --job-name=cfd-capacity-gpu
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: do NOT add #SBATCH --ntasks or --cpus-per-task on GPU jobs; Slurm rejects them.
# NOTE: keep %j -- it equals $SLURM_JOB_ID, which names the run directories, and
#       collect_runs.py pairs a log with its best.json through that correspondence.

module -q load load-epcc-module epcc-setup-env
module -q load pytorch/2.9.1-gpu
# No venv: the module provides torch, numpy and matplotlib. See correction_gpu.slurm.

export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib
export OMP_NUM_THREADS=8

DATASET=${DATASET:-dataset_spdpconv}
MIN_SIDE=${MIN_SIDE:-64}
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

WIDTHS=${WIDTHS:-"16 32 64"}
CV_FOLDS=${CV_FOLDS:-5}
DEPTH=${DEPTH:-6}
EPOCHS=${EPOCHS:-60}
LR=${LR:-1e-4}
LOSS=${LOSS:-mse}
PADDING=${PADDING:-zeros}          # matches 14545701 and the 14550702 CV sweep

WALL_SECONDS=${WALL_SECONDS:-43200}   # must match #SBATCH --time
RESERVE=${RESERVE:-1200}

cd "${SLURM_SUBMIT_DIR}"

echo "[cap] widths='${WIDTHS}' folds=${CV_FOLDS} depth=${DEPTH} epochs=${EPOCHS}" \
     "padding=${PADDING} dataset=${DATASET}"

srun --ntasks=1 python -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('FATAL: torch.cuda.is_available() is False -- this job would have trained '
             'on CPU and wasted a 12 h GPU slot.')
print(f'[gpu] torch {torch.__version__} on {torch.cuda.get_device_name(0)}')
" || exit 1

skipped=""

for W in ${WIDTHS}; do
    # Time each width from its own first fold: cost is roughly quadratic in width, so a
    # per-fold estimate carried over from a narrower one would badly under-predict.
    fold_seconds=0

    for f in $(seq 0 $((CV_FOLDS - 1))); do
        if [ "${fold_seconds}" -gt 0 ]; then
            if [ $((fold_seconds + RESERVE)) -gt $((WALL_SECONDS - SECONDS)) ]; then
                skipped="${skipped}w${W}f${f} "
                continue
            fi
        fi

        OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}_w${W}_cv${CV_FOLDS}f${f}
        mkdir -p "${OUT}"
        echo
        echo "=============================================================="
        echo "[cap] width ${W}  fold ${f}  elapsed ${SECONDS}s"
        echo "=============================================================="

        started=${SECONDS}
        srun --ntasks=1 --cpus-per-task=8 --hint=nomultithread \
             python cfd_resnet.py \
                --dataset       "${DATASET}" \
                --precision     f32norm \
                --size-mode     fcn \
                ${MIN_SIDE_ARG} \
                --cv-folds      "${CV_FOLDS}" \
                --fold          "${f}" \
                --loss          "${LOSS}" \
                --width         "${W}" \
                --depth         "${DEPTH}" \
                --padding-mode  "${PADDING}" \
                --batch-size    16 \
                --epochs        "${EPOCHS}" \
                --lr            "${LR}" \
                --weight-decay  1e-4 \
                --clip-grad     1.0 \
                --num-workers   8 \
                --out-dir       "${OUT}"
        rc=$?

        took=$((SECONDS - started))
        if [ ${rc} -ne 0 ]; then
            echo "[cap] width ${W} fold ${f} FAILED (exit ${rc}) after ${took}s"
            continue
        fi
        if [ "${took}" -gt "${fold_seconds}" ]; then fold_seconds=${took}; fi
        echo "[cap] width ${W} fold ${f} done in ${took}s (elapsed ${SECONDS}s)"
    done
done

echo
echo "=============================================================="
echo "[cap] finished in ${SECONDS}s"
if [ -n "${skipped}" ]; then
    echo "[cap] SKIPPED for lack of walltime: ${skipped}"
    echo "[cap] Rerun those widths with WIDTHS='...' -- results already written are intact."
fi
for W in ${WIDTHS}; do
    echo "[cap]   python summarise_cv.py runs/${SLURM_JOB_ID}_w${W}_cv${CV_FOLDS}f*/best.json"
done
echo "=============================================================="
