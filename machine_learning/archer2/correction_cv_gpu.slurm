#!/bin/bash --login
#
# 5-fold cross-validation of the SP->DP correction model, all folds in ONE job.
#
#     cd /work/e609/e609/$USER/machine_learning_gpu
#     mkdir -p logs
#     sbatch archer2/correction_cv_gpu.slurm
#
# WHY ONE JOB RATHER THAN FIVE, OR AN ARRAY
# The GPU QoS allows one RUNNING job per user:
#
#     QoS       MaxSubmitJobsPerUser   MaxJobsPerUser   MaxWall
#     gpu                          4                1   01:00:00
#     gpu-shd                      2                1   12:00:00
#     gpu-exc                      2                1   12:00:00
#
# MaxJobsPerUser=1 means the folds run sequentially no matter how they are submitted,
# so five separate jobs buy no wall-clock time -- they only add four queue waits. And
# MaxSubmitJobsPerUser=2 rejects the submission outright: `sbatch --array=0-4` counts as
# five queued jobs and fails with QOSMaxSubmitJobPerUserLimit. Looping inside a single
# job uses one of the two slots and starts each fold the instant the last one ends.
#
# WALLTIME AND PARTIAL RESULTS
# --time is the QoS maximum, 12 h. Whether five folds fit is not yet measured; the GPU
# epoch time was never recorded. So this script does NOT gamble on it:
#   * each fold writes its own runs/<jobid>_cv5f<N>/best.json as it finishes, so a job
#     killed at the wall keeps every completed fold;
#   * before starting a fold it checks that the measured per-fold time still fits in the
#     remaining walltime, and stops cleanly naming the folds left to run rather than
#     being killed part way through one.
# summarise_cv.py works on however many folds exist, so a partial sweep is still usable
# -- just note the fold count when quoting the spread.
#
# If it turns out five folds do not fit, the options in order of preference are: cut
# --epochs (job 14545701 plateaued by epoch ~50 and its last ten epochs moved the robust
# metric by less than 0.005), or resubmit with FOLD_START set to the first fold missing.
#
# The resubmission does not have to be done by hand. archer2/cv_chain.py runs on the
# LOGIN node, polls squeue, reads this job's log when it ends and submits the next chunk
# with the same knobs, until every fold has a best.json:
#
#     nohup python3 archer2/cv_chain.py --tag minside0 \
#       --export DATASET=dataset_snap3,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train,MIN_SIDE=0 \
#       >/dev/null 2>&1 &

#SBATCH --job-name=cfd-cv-gpu
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# NOTE: do NOT add #SBATCH --ntasks or --cpus-per-task on GPU jobs; Slurm rejects them.

module -q load load-epcc-module epcc-setup-env
module -q load pytorch/2.9.1-gpu
# No venv: the module provides torch 2.9.1+rocm6.3, numpy 2.4.4 and matplotlib 3.10.9,
# which is everything this path needs. See correction_gpu.slurm's header for why pandas
# must not be reintroduced.

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# 1 GPU on gpu-shd is allocated 1/4 of the node: 8 of 32 cores.
export OMP_NUM_THREADS=8

DATASET=${DATASET:-dataset_spdpconv}

# POOLED multi-geometry training. Colon-separated here and rewritten to commas below,
# because --export splits on commas (HANDOFF's first symptom row) -- the trainer's own
# flag takes a comma-separated list.
#     sbatch --export=ALL,DATASETS=dataset_snap3:dataset_geomfar:dataset_geomwide,GEOM_PLANE=1 ...
# Every pair key carries its hole geometry, so pooling sweeps is what puts more than
# one geometry in the training set. Overrides DATASET.
DATASETS=${DATASETS:-}
DATASETS_ARG=""
if [ -n "${DATASETS}" ]; then
  DATASETS_ARG="--datasets $(echo "${DATASETS}" | tr ':' ',')"
fi

# The two geometry channels, separately switchable so they can be read as separate
# arms. GEOM_PLANE is the spatial one (aimed at the shape head, which the oracle
# blames for the geometry failure); GEOM_PARAMS is the five conditioning features
# (aimed at the amplitude head). Both ABORT on a single-geometry training set, where
# they would standardise to zero and be silently dead -- pool sweeps first.
GEOM_PLANE=${GEOM_PLANE:-0}
GEOM_PARAMS=${GEOM_PARAMS:-0}
GEOM_ARG=""
if [ "${GEOM_PLANE}" != "0" ]; then GEOM_ARG="${GEOM_ARG} --geom-plane"; fi
if [ "${GEOM_PARAMS}" != "0" ]; then GEOM_ARG="${GEOM_ARG} --geom-params"; fi

MIN_SIDE=${MIN_SIDE:-64}
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

CV_FOLDS=${CV_FOLDS:-5}
FOLD_START=${FOLD_START:-0} # resume point if a previous job ran out of time

# An EXPLICIT set of folds, overriding the FOLD_START..CV_FOLDS-1 run. FOLD_START resumes
# a contiguous tail, which is the shape walltime truncation leaves behind. A fold that
# FAILED mid-sweep leaves a HOLE instead -- fold 3 lost, 4..14 fine -- and resuming that
# with FOLD_START=3 retrains eleven folds to recover one.
#
# COLON-separated, not spaces or commas. --export splits on commas (see HANDOFF's first
# symptom row) and a space-separated value cannot survive it either:
#     sbatch --export=ALL,...,FOLD_LIST=3:7 archer2/correction_cv_gpu.slurm
# archer2/cv_chain.py sets it automatically when it sees a hole.
FOLD_LIST=${FOLD_LIST:-}
WIDTH=${WIDTH:-64}
DEPTH=${DEPTH:-6}

# Per-block dilations, one per DEPTH, COLON-separated (--export splits on commas).
# Empty = the wrapping default. DEPTH=8 with DILATIONS=1:2:4:8:16:32:64:128 is the
# REACH test; the wrap made the earlier depth-8 arm a CAPACITY test (257 -> 269 px).
DILATIONS=${DILATIONS:-}
DIL_ARG=""
if [ -n "${DILATIONS}" ]; then DIL_ARG="--dilations ${DILATIONS}"; fi
EPOCHS=${EPOCHS:-60}
LR=${LR:-1e-4}
LOSS=${LOSS:-mse}

# PADDING defaults to zeros, NOT correction_gpu.slurm's replicate: it matches job
# 14545701, so the CV mean is directly comparable with that baseline's 0.7749. Rerun
# with PADDING=replicate to settle the padding question with error bars.
PADDING=${PADDING:-zeros}

# Add lap(psi_sp) as an input plane. OFF by default so the baseline does not shift
# silently -- this is a single-variable experiment and has to stay attributable.
#     sbatch --export=ALL,CV_FOLDS=15,WIDTH=128,LAPLACIAN=1 archer2/correction_cv_gpu.slurm
# On irrotational runs the plane is exactly r_sp, the source term of the Poisson problem
# whose solution is the target; for Re >= 0 it is zet_sp + r_sp. The prediction to check
# afterwards is that any gain concentrates on the irrotational pairs.
LAPLACIAN=${LAPLACIAN:-0}
LAP_ARG=""
if [ "${LAPLACIAN}" != "0" ]; then LAP_ARG="--laplacian"; fi

# Add r_sp = lap(psi_sp) - zet_sp as an input plane -- the REAL version of LAPLACIAN,
# which is only r_sp on the 6 irrotational runs and measured at no effect (+0.0125,
# CI [-0.004, +0.030], against a paired noise floor of 0.019). Needs a sweep with the
# 2026-07-30 vorticity dump; on an older one the job aborts in its first seconds with
# the Re that lack it, rather than assuming zeros.
#     sbatch --export=ALL,DATASET=dataset_snap8,CV_FOLDS=15,WIDTH=128,R_SP=1 archer2/correction_cv_gpu.slurm
R_SP=${R_SP:-0}
RSP_ARG=""
if [ "${R_SP}" != "0" ]; then RSP_ARG="--r-sp"; fi

# Where the solver's -nsnap convergence snapshots are allowed. Unlike the flags above
# this takes a VALUE: none | train | both.
#   train  augments the training set and validates on CONVERGED PAIRS ONLY -- the only
#          setting whose score is comparable with ml_run_log.xlsx and with the
#          leave-one-out plateau. It has to beat the unaugmented folds on the
#          unaugmented test set to count.
#   both   also validates on snapshots, which measures a different and easier task.
# Default none, so a sweep gaining snapshots cannot silently move the baseline.
#
# BUDGET, and it is the binding constraint. On dataset_snap8 at --min-side 64 this
# takes the training set from 80 pairs to 720 (85 converged + 680 snapshot rows, less
# the held-out Re), i.e. 9x. Job 14597201 ran 15 folds in 4.9 h at 13.6 s/epoch
# steady state; at 9x that is ~2.9 h per fold, so 15 folds is ~44 h and even 5 folds
# is ~14.6 h against a 12 h wall. The fold loop below stops cleanly and names the
# FOLD_START resume point, so this degrades into several submissions rather than a
# lost job -- but plan for that, or cut EPOCHS (60 epochs on 9x data is 9x the
# gradient steps of the baseline).
#     sbatch --export=ALL,DATASET=dataset_snap8,CV_FOLDS=5,WIDTH=128,SNAPSHOTS=train archer2/correction_cv_gpu.slurm
SNAPSHOTS=${SNAPSHOTS:-none}
SNAP_ARG=""
if [ "${SNAPSHOTS}" != "none" ]; then SNAP_ARG="--snapshots ${SNAPSHOTS}"; fi

TARGET=${TARGET:-c}
TARGET_ARG=""
if [ "${TARGET}" != "c" ]; then TARGET_ARG="--target ${TARGET}"; fi

# The run-parameter conditioning planes (re and log2(grid), standardised by rp_stats).
# PARAMS=0 passes --no-params, which removes them and leaves the network with only the
# field, velocity and coordinate channels.
#
# This had NO knob until 2026-08-06, so --export=ALL,PARAMS=0 was silently ignored and
# the job ran a duplicate baseline -- the exact failure mode the [cv] banner exists to
# catch, which is why `use_params=` is printed below. Read it in the first minute.
# The field is use_params=, not params=: cfd_resnet's [config] banner already uses
# `params` for the PARAMETER COUNT, and collect_runs parses that into a column.
#
# What it tests: the amplitude head conditions on Re and grid size, and the correction
# amplitude spans orders of magnitude across grids, so removing them should hurt. If it
# does NOT, the field itself already carries the information and the planes are
# redundant -- which would matter for transfer, since a sweep at an unseen grid or Re
# feeds those planes values outside the range rp_stats was fitted on.
PARAMS=${PARAMS:-1}
PARAMS_ARG=""
if [ "${PARAMS}" = "0" ]; then PARAMS_ARG="--no-params"; fi

# The two convergence planes -- log10(snap_error) and the is_converged flag -- which
# --snapshots train switches on. CONVERGENCE=0 passes --no-convergence-feature.
#
# THESE ARE NOT INDEPENDENT OF PARAMS. The convergence planes ride inside the
# conditioning params vector, so cfd_resnet.py ABORTS at startup on
# --no-params without --no-convergence-feature rather than dropping them silently.
# PARAMS=0 therefore requires CONVERGENCE=0, and that makes it a TWO-variable change
# against a --snapshots train baseline. Set it deliberately, and read the arm as such.
#
# CONVERGENCE=0 with PARAMS=1 is the single-variable arm HANDOFF ranks first: it
# separates the snapshot data-volume effect from the two conditioning planes that
# --snapshots train bundles with it.
CONVERGENCE=${CONVERGENCE:-1}
CONV_ARG=""
if [ "${CONVERGENCE}" = "0" ]; then CONV_ARG="--no-convergence-feature"; fi
if [ "${PARAMS}" = "0" ] && [ "${CONVERGENCE}" != "0" ]; then
  echo "[cv] ERROR: PARAMS=0 needs CONVERGENCE=0 -- the convergence planes live in" >&2
  echo "[cv]        the params vector and cfd_resnet.py refuses the combination." >&2
  exit 1
fi
# Must match #SBATCH --time above. RESERVE leaves room for the final fold to write its
# checkpoint and for the shrink calibration that runs after the last epoch.
WALL_SECONDS=${WALL_SECONDS:-43200}
RESERVE=${RESERVE:-1200}

cd "${SLURM_SUBMIT_DIR}"

echo "[cv] dataset=${DATASET} folds=${CV_FOLDS} from=${FOLD_START} width=${WIDTH}" \
  "depth=${DEPTH} epochs=${EPOCHS} padding=${PADDING} loss=${LOSS}" \
  "laplacian=${LAPLACIAN} r_sp=${R_SP} snapshots=${SNAPSHOTS} target=${TARGET}" \
  "use_params=${PARAMS} convergence=${CONVERGENCE} min_side=${MIN_SIDE}" \
  "fold_list=${FOLD_LIST:-none} datasets=${DATASETS:-none}" \
  "geom_plane=${GEOM_PLANE} geom_params=${GEOM_PARAMS}" \
  "dilations=${DILATIONS:-default}"
echo "[cv] walltime budget ${WALL_SECONDS}s, reserving ${RESERVE}s"

# --- sanity check: is a GPU actually visible? --------------------------------
# cfd_resnet.py falls back to CPU silently when torch.cuda.is_available() is False. On a
# GPU allocation that is never what you want, and here it would waste a 12 h slot.
srun --ntasks=1 python -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('FATAL: torch.cuda.is_available() is False -- this job would have trained '
             'on CPU. Check the pytorch-gpu module loaded and that no pip-installed '
             'torch is shadowing it.')
print(f'[gpu] torch {torch.__version__} on {torch.cuda.get_device_name(0)}')
" || exit 1

fold_seconds=0
completed=0
remaining=""

# Unquoted on purpose: word splitting is what turns either source into a fold list.
folds_to_run=$(seq "${FOLD_START}" $((CV_FOLDS - 1)))
if [ -n "${FOLD_LIST}" ]; then folds_to_run=$(echo "${FOLD_LIST}" | tr ':' ' '); fi

for f in ${folds_to_run}; do
  # Skip a fold only if we have measured how long one takes and it will not fit.
  if [ "${fold_seconds}" -gt 0 ]; then
    need=$((fold_seconds + RESERVE))
    left=$((WALL_SECONDS - SECONDS))
    if [ "${need}" -gt "${left}" ]; then
      remaining="${remaining}${f} "
      continue
    fi
  fi

  OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}_cv${CV_FOLDS}f${f}
  mkdir -p "${OUT}"
  echo
  echo "================================================================"
  echo "[cv] fold ${f}/$((CV_FOLDS - 1))  elapsed ${SECONDS}s  -> ${OUT}"
  echo "================================================================"

  started=${SECONDS}
  srun --ntasks=1 --cpus-per-task=8 --hint=nomultithread \
    python cfd_resnet.py \
    --dataset "${DATASET}" \
    ${DATASETS_ARG} \
    ${GEOM_ARG} \
    --precision f32norm \
    --size-mode fcn \
    ${MIN_SIDE_ARG} \
    ${TARGET_ARG} \
    --cv-folds "${CV_FOLDS}" \
    --fold "${f}" \
    --loss "${LOSS}" \
    --width "${WIDTH}" \
    --depth "${DEPTH}" \
    ${DIL_ARG} \
    --padding-mode "${PADDING}" \
    ${LAP_ARG} \
    ${RSP_ARG} \
    ${SNAP_ARG} \
    ${PARAMS_ARG} \
    ${CONV_ARG} \
    --batch-size 16 \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --weight-decay 1e-4 \
    --clip-grad 1.0 \
    --num-workers 8 \
    --out-dir "${OUT}"
  rc=$?

  took=$((SECONDS - started))
  if [ ${rc} -ne 0 ]; then
    echo "[cv] fold ${f} FAILED (exit ${rc}) after ${took}s -- continuing to the next"
    continue
  fi
  completed=$((completed + 1))
  # Use the slowest fold seen, not the first: folds differ slightly in train size.
  if [ "${took}" -gt "${fold_seconds}" ]; then fold_seconds=${took}; fi
  echo "[cv] fold ${f} done in ${took}s (elapsed ${SECONDS}s of ${WALL_SECONDS}s)"
done

echo
echo "================================================================"
echo "[cv] ${completed} of ${CV_FOLDS} folds completed in ${SECONDS}s"
if [ -n "${remaining}" ]; then
  first=${remaining%% *}
  echo "[cv] NOT RUN: folds ${remaining}-- not enough walltime left."
  # FOLD_START alone only describes a CONTIGUOUS tail. Under FOLD_LIST the folds left
  # can have holes, and FOLD_START=first would then silently re-run folds that already
  # have a best.json. Compare against the contiguous run and fall back to FOLD_LIST,
  # which overrides FOLD_START in the loop above.
  resume_folds="FOLD_START=${first}"
  if [ "${remaining}" != "$(seq "${first}" $((CV_FOLDS - 1)) | tr '\n' ' ')" ]; then
    resume_folds="${resume_folds},FOLD_LIST=$(echo ${remaining} | tr ' ' ':')"
  fi
  # The full knob set, not just FOLD_START. --export=ALL propagates the SUBMITTING
  # shell's environment, and a fresh login shell has none of these, so a resumed job
  # used to fall back to dataset_spdpconv/WIDTH=64/DEPTH=6/SNAPSHOTS=none silently.
  echo "[cv] Resume with:  sbatch --export=ALL,DATASET=${DATASET},DATASETS=${DATASETS},CV_FOLDS=${CV_FOLDS},${resume_folds},WIDTH=${WIDTH},DEPTH=${DEPTH},EPOCHS=${EPOCHS},PADDING=${PADDING},LOSS=${LOSS},SNAPSHOTS=${SNAPSHOTS},TARGET=${TARGET},LAPLACIAN=${LAPLACIAN},R_SP=${R_SP},PARAMS=${PARAMS},CONVERGENCE=${CONVERGENCE},MIN_SIDE=${MIN_SIDE},GEOM_PLANE=${GEOM_PLANE},GEOM_PARAMS=${GEOM_PARAMS},DILATIONS=${DILATIONS} archer2/correction_cv_gpu.slurm"
  echo "[cv] Or cut --epochs: job 14545701 plateaued by epoch ~50."
  echo "[cv] Or let archer2/cv_chain.py do it: it watches the queue and resubmits."
fi
echo "[cv] Aggregate:  python summarise_cv.py runs/*_cv${CV_FOLDS}f*/best.json"
echo "================================================================"
