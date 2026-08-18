#!/bin/bash --login
#
# Cross-validation with FOUR FOLDS AT A TIME, on an exclusive GPU node.
#
#     cd /work/e609/e609/$USER/machine_learning_gpu
#     sbatch --export=ALL,DATASET=dataset_snap5,CV_FOLDS=15,WIDTH=128,SNAPSHOTS=train \
#       archer2/correction_cv_exc.slurm
#
# WHY THIS EXISTS ALONGSIDE correction_cv_gpu.slurm
# gpu-exc allocates a whole node -- 4 GPUs, 32 cores -- and CHARGES FOR ALL OF IT.
# Running one fold at a time there costs 4x the node-hours of the same work on
# gpu-shd and finishes no sooner, so the exclusive QoS is only worth using if all
# four GPUs are busy. This script runs folds in groups of 4, one per GPU, which is
# the same node-hours you are already being charged and roughly 4x the throughput:
# a 15-fold sweep at ~1 h/fold goes from ~4 chunks of 12 h to ~1.
#
# The sequential script is NOT deprecated. gpu-shd is cheaper for a single fold, it
# is what every recorded result was produced on, and it queues faster. Use this one
# when a whole sweep is waiting and a node is free -- and note the two QoS have
# independent job limits, so a gpu-shd chain and a gpu-exc job can run at once.
#
# WHAT IT DOES NOT CHANGE
# Nothing about the training. Each fold is the same `python cfd_resnet.py` with the
# same knobs, the same out-dir convention (runs/<jobid>_cv<K>f<N>) and the same
# best.json. archer2/cv_chain.py needs no changes to drive it -- it counts fold
# artefacts and does not care how they were produced -- beyond being pointed at this
# script with --slurm-script.
#
# LOG ORDERING, WHICH IS LOAD-BEARING
# Four concurrent trainers would interleave their per-epoch lines in one file, and
# collect_runs.py attributes epochs to folds by splitting the log on the
# `[cv] fold N/M ... -> <dir>` marks. Interleaved output would silently mis-attribute
# every metric it parses. So each fold writes to its OWN file inside its run
# directory, and this script replays them into the job log IN FOLD ORDER once the
# group finishes. The result is byte-comparable in structure to a sequential run:
# mark, that fold's output, done line.

#SBATCH --job-name=cfd-cv-exc
#SBATCH --account=e609
#SBATCH --partition=gpu
#SBATCH --qos=gpu-exc
#SBATCH --gpus=4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

module -q load load-epcc-module epcc-setup-env
module -q load pytorch/2.9.1-gpu

# /home is not mounted on compute nodes; redirect caches that default to $HOME.
export HOME=${HOME/home/work}
export TORCH_HOME=${HOME}/.cache/torch
export MPLCONFIGDIR=${HOME}/.cache/matplotlib

# 32 cores on the node, 4 concurrent folds -> 8 each, which is what the gpu-shd
# script gives a single fold. Set per fold below, not here, so the value travels with
# the process rather than being inherited by whatever else runs.
CORES_PER_FOLD=${CORES_PER_FOLD:-8}

DATASET=${DATASET:-dataset_spdpconv}
DATASETS=${DATASETS:-}
DATASETS_ARG=""
if [ -n "${DATASETS}" ]; then
  DATASETS_ARG="--datasets $(echo "${DATASETS}" | tr ':' ',')"
fi

GEOM_PLANE=${GEOM_PLANE:-0}
GEOM_PARAMS=${GEOM_PARAMS:-0}
GEOM_ARG=""
if [ "${GEOM_PLANE}" != "0" ]; then GEOM_ARG="${GEOM_ARG} --geom-plane"; fi
if [ "${GEOM_PARAMS}" != "0" ]; then GEOM_ARG="${GEOM_ARG} --geom-params"; fi

MIN_SIDE=${MIN_SIDE:-64}
MIN_SIDE_ARG=""
if [ "${MIN_SIDE}" -gt 0 ]; then MIN_SIDE_ARG="--min-side ${MIN_SIDE}"; fi

CV_FOLDS=${CV_FOLDS:-5}
FOLD_START=${FOLD_START:-0}
FOLD_LIST=${FOLD_LIST:-}      # colon-separated; see correction_cv_gpu.slurm
PARALLEL=${PARALLEL:-4}       # folds at once; 4 = one per GPU on this node

WIDTH=${WIDTH:-128}
DEPTH=${DEPTH:-6}

# Per-block dilations, one per DEPTH, COLON-separated (--export splits on commas).
# Empty = the wrapping default, which is what every recorded run used.
# DEPTH=8 with DILATIONS=1:2:4:8:16:32:64:128 is the REACH test: the wrap made the
# earlier depth-8 arm a CAPACITY test, moving the receptive field only 257 -> 269 px,
# while 1025 is full coverage at 1024^2. Check `receptive_field=` in the [config]
# banner -- it is the one line that says which test you actually ran.
DILATIONS=${DILATIONS:-}
DIL_ARG=""
if [ -n "${DILATIONS}" ]; then DIL_ARG="--dilations ${DILATIONS}"; fi
EPOCHS=${EPOCHS:-60}
LR=${LR:-1e-4}
LOSS=${LOSS:-mse}
PADDING=${PADDING:-zeros}
SNAPSHOTS=${SNAPSHOTS:-none}
SNAP_ARG=""
if [ "${SNAPSHOTS}" != "none" ]; then SNAP_ARG="--snapshots ${SNAPSHOTS}"; fi
TARGET=${TARGET:-c}
TARGET_ARG=""
if [ "${TARGET}" != "c" ]; then TARGET_ARG="--target ${TARGET}"; fi
LAPLACIAN=${LAPLACIAN:-0}
LAP_ARG=""
if [ "${LAPLACIAN}" != "0" ]; then LAP_ARG="--laplacian"; fi
R_SP=${R_SP:-0}
RSP_ARG=""
if [ "${R_SP}" != "0" ]; then RSP_ARG="--r-sp"; fi
PARAMS=${PARAMS:-1}
PARAMS_ARG=""
if [ "${PARAMS}" = "0" ]; then PARAMS_ARG="--no-params"; fi
CONVERGENCE=${CONVERGENCE:-1}
CONV_ARG=""
if [ "${CONVERGENCE}" = "0" ]; then CONV_ARG="--no-convergence-feature"; fi
if [ "${PARAMS}" = "0" ] && [ "${CONVERGENCE}" != "0" ]; then
  echo "[cv] ERROR: PARAMS=0 needs CONVERGENCE=0 -- the convergence planes live in" >&2
  echo "[cv]        the params vector and cfd_resnet.py refuses the combination." >&2
  exit 1
fi

# The guard measures a GROUP, not a fold: four folds run at once, so what has to fit
# in the remaining walltime is the slowest of the next four.
WALL_SECONDS=${WALL_SECONDS:-43200}
RESERVE=${RESERVE:-1200}

# How each fold is launched. `srun` is the documented way to start job steps, and
# --exact is what lets four of them share one allocation rather than serialising.
# If steps serialise anyway -- which would show up as four folds taking 4x as long as
# one, with three GPUs idle -- set LAUNCHER=direct to run the processes without srun.
# The batch script runs ON the allocated node, so direct execution is valid here.
LAUNCHER=${LAUNCHER:-srun}

cd "${SLURM_SUBMIT_DIR}"

echo "[cv] dataset=${DATASET} folds=${CV_FOLDS} from=${FOLD_START} width=${WIDTH}" \
  "depth=${DEPTH} epochs=${EPOCHS} padding=${PADDING} loss=${LOSS}" \
  "laplacian=${LAPLACIAN} r_sp=${R_SP} snapshots=${SNAPSHOTS} target=${TARGET}" \
  "use_params=${PARAMS} convergence=${CONVERGENCE} min_side=${MIN_SIDE}" \
  "fold_list=${FOLD_LIST:-none} datasets=${DATASETS:-none}" \
  "geom_plane=${GEOM_PLANE} geom_params=${GEOM_PARAMS}" \
  "dilations=${DILATIONS:-default}"
echo "[cv] EXCLUSIVE node: ${PARALLEL} folds at a time, ${CORES_PER_FOLD} cores each," \
  "launcher=${LAUNCHER}"
echo "[cv] walltime budget ${WALL_SECONDS}s, reserving ${RESERVE}s"

# --- sanity check: are FOUR GPUs actually visible? ---------------------------
# The whole point of this script is the other three. One visible GPU means the
# allocation is not what was asked for, and running anyway would cost exclusive-node
# hours for gpu-shd throughput.
srun --ntasks=1 python -c "
import sys, torch
n = torch.cuda.device_count()
if not torch.cuda.is_available():
    sys.exit('FATAL: torch.cuda.is_available() is False -- this job would have trained '
             'on CPU on an exclusive GPU node.')
print(f'[gpu] torch {torch.__version__}, {n} device(s): '
      + ', '.join(torch.cuda.get_device_name(i) for i in range(n)))
if n < ${PARALLEL}:
    sys.exit(f'FATAL: {n} GPU(s) visible but PARALLEL=${PARALLEL}. Check --gpus and '
             f'--exclusive, or lower PARALLEL.')
" || exit 1

# --- the fold list -----------------------------------------------------------
folds_to_run=$(seq "${FOLD_START}" $((CV_FOLDS - 1)))
if [ -n "${FOLD_LIST}" ]; then folds_to_run=$(echo "${FOLD_LIST}" | tr ':' ' '); fi
# shellcheck disable=SC2206
pending=(${folds_to_run})

group_seconds=0
completed=0
remaining=""

while [ ${#pending[@]} -gt 0 ]; do
  # Does the next group fit? Only ask once a group has been timed.
  if [ "${group_seconds}" -gt 0 ]; then
    need=$((group_seconds + RESERVE))
    left=$((WALL_SECONDS - SECONDS))
    if [ "${need}" -gt "${left}" ]; then
      remaining="${pending[*]} "
      break
    fi
  fi

  group=("${pending[@]:0:PARALLEL}")
  pending=("${pending[@]:PARALLEL}")
  group_started=${SECONDS}

  echo
  echo "================================================================"
  echo "[cv] GROUP ${group[*]}  elapsed ${SECONDS}s"
  echo "================================================================"

  # --- launch: one fold per GPU, output to its own file ----------------------
  gpu=0
  for f in "${group[@]}"; do
    OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}_cv${CV_FOLDS}f${f}
    mkdir -p "${OUT}"
    (
      export OMP_NUM_THREADS=${CORES_PER_FOLD}
      # Both names: the ROCm build honours ROCR_VISIBLE_DEVICES, and CUDA_VISIBLE_DEVICES
      # is respected by the torch CUDA shim. Setting one and not the other has been a
      # long-standing way to have four processes quietly share GPU 0.
      export ROCR_VISIBLE_DEVICES=${gpu}
      export CUDA_VISIBLE_DEVICES=${gpu}
      started=${SECONDS}
      if [ "${LAUNCHER}" = "srun" ]; then
        srun --exact --ntasks=1 --gpus=1 --cpus-per-task=${CORES_PER_FOLD} \
          --hint=nomultithread \
          python cfd_resnet.py \
          --dataset "${DATASET}" ${DATASETS_ARG} ${GEOM_ARG} \
          --precision f32norm --size-mode fcn ${MIN_SIDE_ARG} ${TARGET_ARG} \
          --cv-folds "${CV_FOLDS}" --fold "${f}" \
          --loss "${LOSS}" --width "${WIDTH}" --depth "${DEPTH}" ${DIL_ARG} \
          --padding-mode "${PADDING}" \
          ${LAP_ARG} ${RSP_ARG} ${SNAP_ARG} ${PARAMS_ARG} ${CONV_ARG} \
          --batch-size 16 --epochs "${EPOCHS}" --lr "${LR}" \
          --weight-decay 1e-4 --clip-grad 1.0 --num-workers "${CORES_PER_FOLD}" \
          --out-dir "${OUT}" > "${OUT}/train.log" 2>&1
      else
        python cfd_resnet.py \
          --dataset "${DATASET}" ${DATASETS_ARG} ${GEOM_ARG} \
          --precision f32norm --size-mode fcn ${MIN_SIDE_ARG} ${TARGET_ARG} \
          --cv-folds "${CV_FOLDS}" --fold "${f}" \
          --loss "${LOSS}" --width "${WIDTH}" --depth "${DEPTH}" ${DIL_ARG} \
          --padding-mode "${PADDING}" \
          ${LAP_ARG} ${RSP_ARG} ${SNAP_ARG} ${PARAMS_ARG} ${CONV_ARG} \
          --batch-size 16 --epochs "${EPOCHS}" --lr "${LR}" \
          --weight-decay 1e-4 --clip-grad 1.0 --num-workers "${CORES_PER_FOLD}" \
          --out-dir "${OUT}" > "${OUT}/train.log" 2>&1
      fi
      echo $? > "${OUT}/.rc"
      echo $((SECONDS - started)) > "${OUT}/.elapsed"
    ) &
    gpu=$(((gpu + 1) % PARALLEL))
  done
  wait

  # --- replay, in fold order, so the log reads like a sequential run ----------
  slowest=0
  for f in "${group[@]}"; do
    OUT=${SLURM_SUBMIT_DIR}/runs/${SLURM_JOB_ID}_cv${CV_FOLDS}f${f}
    rc=$(cat "${OUT}/.rc" 2>/dev/null || echo 1)
    took=$(cat "${OUT}/.elapsed" 2>/dev/null || echo 0)
    echo
    echo "[cv] fold ${f}/$((CV_FOLDS - 1))  elapsed ${group_started}s  -> ${OUT}"
    cat "${OUT}/train.log" 2>/dev/null
    if [ "${rc}" -ne 0 ]; then
      echo "[cv] fold ${f} FAILED (exit ${rc}) after ${took}s -- continuing to the next"
      continue
    fi
    completed=$((completed + 1))
    if [ "${took}" -gt "${slowest}" ]; then slowest=${took}; fi
    echo "[cv] fold ${f} done in ${took}s (elapsed ${SECONDS}s of ${WALL_SECONDS}s)"
  done

  # The GROUP's cost is what has to fit next time, and it is the slowest member plus
  # whatever contention cost the four paid each other -- so measure the wall gap
  # rather than trusting the maximum.
  took_group=$((SECONDS - group_started))
  if [ "${took_group}" -gt "${group_seconds}" ]; then group_seconds=${took_group}; fi
  echo "[cv] group done in ${took_group}s (slowest fold ${slowest}s)"
done

echo
echo "================================================================"
echo "[cv] ${completed} of ${CV_FOLDS} folds completed in ${SECONDS}s"
if [ -n "${remaining}" ]; then
  first=${remaining%% *}
  echo "[cv] NOT RUN: folds ${remaining}-- not enough walltime left."
  resume_folds="FOLD_START=${first}"
  if [ "${remaining}" != "$(seq "${first}" $((CV_FOLDS - 1)) | tr '\n' ' ')" ]; then
    resume_folds="${resume_folds},FOLD_LIST=$(echo ${remaining} | tr ' ' ':')"
  fi
  echo "[cv] Resume with:  sbatch --export=ALL,DATASET=${DATASET},DATASETS=${DATASETS},CV_FOLDS=${CV_FOLDS},${resume_folds},WIDTH=${WIDTH},DEPTH=${DEPTH},EPOCHS=${EPOCHS},PADDING=${PADDING},LOSS=${LOSS},SNAPSHOTS=${SNAPSHOTS},TARGET=${TARGET},LAPLACIAN=${LAPLACIAN},R_SP=${R_SP},PARAMS=${PARAMS},CONVERGENCE=${CONVERGENCE},MIN_SIDE=${MIN_SIDE},GEOM_PLANE=${GEOM_PLANE},GEOM_PARAMS=${GEOM_PARAMS},DILATIONS=${DILATIONS},PARALLEL=${PARALLEL} archer2/correction_cv_exc.slurm"
  echo "[cv] Or let archer2/cv_chain.py do it: --slurm-script archer2/correction_cv_exc.slurm"
fi
echo "[cv] Aggregate:  python summarise_cv.py runs/*_cv${CV_FOLDS}f*/best.json"
echo "================================================================"
