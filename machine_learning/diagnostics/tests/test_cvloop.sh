#!/bin/bash
# Exercise the fold loop from correction_cv_gpu.slurm with a stubbed trainer.
# The loop body is copied; a drift between this and the real script shows up as a test
# that no longer matches. SECONDS is bash's elapsed-time builtin and is assignable, so
# the walltime guard can be driven without actually waiting.

run_case() {
    local label="$1" wall="$2" per_fold="$3" start="$4" fail_on="${5:-}" fold_list="${6:-}"

    local out
    out=$(
        CV_FOLDS=5
        FOLD_START=$start
        FOLD_LIST=$fold_list
        WALL_SECONDS=$wall
        RESERVE=1200
        SECONDS=0

        fold_seconds=0
        completed=0
        remaining=""

        folds_to_run=$(seq "${FOLD_START}" $((CV_FOLDS - 1)))
        if [ -n "${FOLD_LIST}" ]; then folds_to_run=$(echo "${FOLD_LIST}" | tr ':' ' '); fi

        for f in ${folds_to_run}; do
            if [ "${fold_seconds}" -gt 0 ]; then
                need=$((fold_seconds + RESERVE))
                left=$((WALL_SECONDS - SECONDS))
                if [ "${need}" -gt "${left}" ]; then
                    remaining="${remaining}${f} "
                    continue
                fi
            fi

            started=${SECONDS}
            # stub trainer: advance the clock, optionally fail
            SECONDS=$((SECONDS + per_fold))
            if [ "${f}" = "${fail_on}" ]; then rc=1; else rc=0; fi

            took=$((SECONDS - started))
            if [ ${rc} -ne 0 ]; then
                echo "fold ${f} FAILED"
                continue
            fi
            completed=$((completed + 1))
            if [ "${took}" -gt "${fold_seconds}" ]; then fold_seconds=${took}; fi
        done

        echo "completed=${completed}"
        if [ -n "${remaining}" ]; then
            first=${remaining%% *}
            echo "remaining=${remaining% }"
            # Mirrors the resume_folds block in the real script: FOLD_START only
            # describes a contiguous tail, so anything else must come back as FOLD_LIST.
            resume_folds="FOLD_START=${first}"
            if [ "${remaining}" != "$(seq "${first}" $((CV_FOLDS - 1)) | tr '\n' ' ')" ]; then
                resume_folds="${resume_folds},FOLD_LIST=$(echo ${remaining} | tr ' ' ':')"
            fi
            echo "resume=${resume_folds}"
        fi
    )
    printf '%s\n' "=== $label"
    printf '%s\n' "$out" | sed 's/^/    /'
    echo
}

# 12 h wall, 1 h folds -> all five fit comfortably
run_case "12h wall, 1h folds (all fit)"           43200 3600 0

# 12 h wall, 3 h folds -> 5*3h = 15h, only three fit
run_case "12h wall, 3h folds (runs out)"          43200 10800 0

# resume from fold 3
run_case "resume FOLD_START=3, 3h folds"          43200 10800 3

# a fold crashes: must not poison the timing estimate or stop the sweep
run_case "12h wall, 1h folds, fold 2 crashes"     43200 3600 0 2

# pathological: first fold alone eats nearly everything
run_case "12h wall, 11h folds (only one fits)"    43200 39600 0

# FOLD_LIST: an explicit set, for the hole a FAILED fold leaves behind. FOLD_START is
# ignored when it is set -- that is the point, since the hole is not a tail.
run_case "FOLD_LIST=1:4, 1h folds"                43200 3600  0 "" "1:4"
run_case "FOLD_LIST=1:4 beats FOLD_START=3"       43200 3600  3 "" "1:4"
# ... and a FOLD_LIST run that itself runs out of walltime. What is left is 2 3, which
# is NOT the contiguous tail 2 3 4, so the resume line has to carry the list forward or
# fold 4 would be retrained.
run_case "FOLD_LIST=0:2:3, 11h folds (runs out)"  43200 39600 0 "" "0:2:3"

echo "Expected: 5 done / 3 done + FOLD_START=3 / 2 done / 4 done+1 failed /"
echo "          1 done + FOLD_START=1 / 2 done (folds 1,4) / 2 done (list wins) /"
echo "          1 done + resume=FOLD_START=2,FOLD_LIST=2:3  (a hole, not a tail)"
