#!/bin/bash
# Exercise the GROUP loop from correction_cv_exc.slurm with a stubbed trainer.
# The loop body is copied, so a drift between this and the real script shows up as a
# test that no longer matches. SECONDS is bash's elapsed-time builtin and is
# assignable, so the walltime guard can be driven without waiting.
#
# What matters here and not in test_cvloop.sh: folds are consumed in GROUPS, the
# walltime guard has to reason about the slowest member of the next group rather than
# one fold, and a group that does not fit must leave the WHOLE group pending rather
# than half-starting it.

run_case() {
    local label="$1" wall="$2" per_fold="$3" start="$4" parallel="$5" fail_on="${6:-}" fold_list="${7:-}"

    local out
    out=$(
        CV_FOLDS=15
        FOLD_START=$start
        FOLD_LIST=$fold_list
        PARALLEL=$parallel
        WALL_SECONDS=$wall
        RESERVE=1200
        SECONDS=0

        folds_to_run=$(seq "${FOLD_START}" $((CV_FOLDS - 1)))
        if [ -n "${FOLD_LIST}" ]; then folds_to_run=$(echo "${FOLD_LIST}" | tr ':' ' '); fi
        pending=(${folds_to_run})

        group_seconds=0
        completed=0
        remaining=""

        while [ ${#pending[@]} -gt 0 ]; do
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

            # stub trainer: the group takes as long as one fold, since they are
            # concurrent. That is the whole point being tested.
            SECONDS=$((SECONDS + per_fold))

            for f in "${group[@]}"; do
                if [ "${f}" = "${fail_on}" ]; then
                    echo "fold ${f} FAILED"
                    continue
                fi
                completed=$((completed + 1))
            done

            took_group=$((SECONDS - group_started))
            if [ "${took_group}" -gt "${group_seconds}" ]; then group_seconds=${took_group}; fi
        done

        echo "completed=${completed}"
        if [ -n "${remaining}" ]; then
            first=${remaining%% *}
            echo "remaining=${remaining% }"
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

# 12 h wall, 1 h folds, 4 at a time -> 15 folds in 4 groups = 4 h. All fit.
run_case "12h wall, 1h folds, 4-way (all 15 fit)"    43200 3600  0 4

# The sequential script needs 15 h for the same work and gets 11 folds; this is the
# comparison that justifies the exclusive node.
run_case "same but 1-way (the gpu-shd case)"         43200 3600  0 1

# 3 h folds, 4 at a time -> 4 groups x 3 h = 12 h, and the last group will not fit.
run_case "12h wall, 3h folds, 4-way (runs out)"      43200 10800 0 4

# A fold crashing must not stop the sweep or poison the group timing.
run_case "12h wall, 1h folds, 4-way, fold 6 crashes" 43200 3600  0 4 6

# FOLD_LIST with a hole, in groups.
run_case "FOLD_LIST=2:5:9:11:14, 3h folds, 4-way"    43200 10800 0 4 "" "2:5:9:11:14"

echo "Expected: 15 done / 11 done + FOLD_START=11 / 12 done + FOLD_START=12 /"
echo "          14 done + 1 failed / 5 done (two groups: 2 5 9 11, then 14)"
