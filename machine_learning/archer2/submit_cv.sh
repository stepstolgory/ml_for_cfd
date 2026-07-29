#!/bin/bash
#
# Submit the 5-fold cross-validation sweep for the SP->DP correction model.
#
#     cd /work/e609/e609/$USER/machine_learning_gpu
#     bash archer2/submit_cv.sh
#
# Why cross-validation rather than another single split: the --held-out-re 4 split
# leaves 4 validation samples PER GRID, so every per-grid number in best.json is a
# median of four. Job 14545701 reported 256^2 at 1.04 (the correction making the field
# worse) and 1024^2 at 0.94 off exactly that much evidence, and the epoch-to-epoch
# spread of the robust metric in its own plateau was +-0.05. Neither claim is safe.
#
# cv_folds_re partitions the INTERIOR Reynolds numbers into 5 disjoint, exhaustive
# folds (endpoints Re=-1 and Re=3.7 are excluded as unrepresentative -- the
# irrotational sentinel and the Jacobi stability limit). Measured on dataset_spdpconv:
#
#     fold 0: Re [0.25, 1.00, 2.75]     70 train / 15 val  (3 per grid)
#     fold 1: Re [0.50, 0.75, 1.50]     70 train / 15 val
#     fold 2: Re [0.00, 2.00, 3.25]     70 train / 15 val
#     fold 3: Re [1.25, 2.25, 2.50]     70 train / 15 val
#     fold 4: Re [1.75, 3.00, 3.50]     70 train / 15 val
#
# Each fold sees fewer validation samples than the single split (3 vs 4), but every
# interior Re is validated exactly once, so POOLED across folds there are 15 samples
# per grid instead of 4 -- and the spread across folds is itself the error bar that
# the single split cannot provide.
#
# PADDING defaults to zeros, NOT the correction_gpu.slurm default of replicate. That
# is deliberate: it matches job 14545701, so the CV mean is directly comparable to
# that baseline's 0.775. Run the sweep again with PADDING=replicate to settle the
# padding question with error bars -- 10 jobs total, and the two sweeps differ in
# exactly one variable.
#
#     PADDING=replicate bash archer2/submit_cv.sh

# Submitted as a job ARRAY, not a loop of separate sbatch calls: the folds differ only
# in one integer, so this is one submission with one job id to watch or scancel, and the
# scheduler rather than a shell loop decides how many run at once. correction_gpu.slurm
# reads the fold from SLURM_ARRAY_TASK_ID.

set -euo pipefail

FOLDS=${FOLDS:-5}
PADDING=${PADDING:-zeros}
WIDTH=${WIDTH:-64}
DEPTH=${DEPTH:-6}
EPOCHS=${EPOCHS:-60}
SLURM=${SLURM:-archer2/correction_gpu.slurm}

if [[ ! -f "$SLURM" ]]; then
    echo "ERROR: $SLURM not found -- run this from the machine_learning_gpu directory." >&2
    exit 1
fi

mkdir -p logs

echo "Submitting a ${FOLDS}-fold array: width=${WIDTH} depth=${DEPTH} epochs=${EPOCHS} padding=${PADDING}"

# FOLD is deliberately NOT exported -- the array index supplies it, and an exported FOLD
# would override it identically in every task.
jid=$(sbatch --parsable \
    --array=0-$((FOLDS - 1)) \
    --export=ALL,CV_FOLDS=${FOLDS},PADDING=${PADDING},WIDTH=${WIDTH},DEPTH=${DEPTH},EPOCHS=${EPOCHS} \
    "$SLURM")

echo "  array job ${jid}  -> tasks 0..$((FOLDS - 1))"
echo
echo "Watch:      squeue -u \$USER -j ${jid}"
echo "Cancel all: scancel ${jid}"
echo "One fold:   scancel ${jid}_2"
echo "Aggregate:  python summarise_cv.py runs/*_cv${FOLDS}f*/best.json"
