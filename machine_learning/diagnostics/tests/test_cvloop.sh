#!/bin/bash
# Exercise the fold loop from correction_cv_gpu.slurm with a stubbed trainer.
# The loop body is copied; a drift between this and the real script shows up as a test
# that no longer matches. SECONDS is bash's elapsed-time builtin and is assignable, so
# the walltime guard can be driven without actually waiting.

run_case() {
    local label="$1" wall="$2" per_fold="$3" start="$4" fail_on="${5:-}"

    local out
    out=$(
        CV_FOLDS=5
        FOLD_START=$start
        WALL_SECONDS=$wall
        RESERVE=1200
        SECONDS=0

        fold_seconds=0
        completed=0
        remaining=""

        for f in $(seq "${FOLD_START}" $((CV_FOLDS - 1))); do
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
            echo "remaining=${remaining% }"
            echo "resume_from=${remaining%% *}"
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

echo "Expected: 5 done / 3 done + resume_from=3 / 2 done / 4 done+1 failed / 1 done + resume_from=1"
