#!/bin/bash
# Verify the fold-precedence line and the split/epoch selection copied from
# correction_gpu.slurm. Copied verbatim, so a drift between this and the real script
# shows up here.

resolve() {
    CV_FOLDS=5
    FOLD=${SLURM_ARRAY_TASK_ID:-${FOLD:-0}}
    echo "FOLD=$FOLD  TAG=cv${CV_FOLDS}f${FOLD}"
}

run() {
    local label="$1"; shift
    local out
    out=$(unset SLURM_ARRAY_TASK_ID FOLD; export "$@" 2>/dev/null; resolve)
    printf '  %-42s %s\n' "$label" "$out"
}

export -f resolve

echo "=== FOLD precedence ==="
run "array task 3, no FOLD"                 SLURM_ARRAY_TASK_ID=3
run "no array, FOLD=2"                      FOLD=2
run "array task 3 + stray FOLD=2"           SLURM_ARRAY_TASK_ID=3 FOLD=2
run "array task 0 (must not fall through)"  SLURM_ARRAY_TASK_ID=0
(unset SLURM_ARRAY_TASK_ID FOLD; printf '  %-42s %s\n' "neither set" "$(resolve)")

echo
echo "Expected: 3 / 2 / 3 / 0 / 0"

# --- split selection and the NO_VAL epoch default ----------------------------------
# Same copy-verbatim rule. NO_VAL comes first and refuses to share a job with a
# held-out set; its epoch count is fixed in advance because there is no validation
# metric to select an epoch on.
split() {
    NO_VAL=${NO_VAL:-0}
    CV_FOLDS=${CV_FOLDS:-0}
    FOLD=${FOLD:-0}
    WIDTH=${WIDTH:-64}
    DEPTH=${DEPTH:-6}
    HELD_RE=${HELD_RE:-}
    if [ "${NO_VAL}" = "1" ]; then EPOCHS=${EPOCHS:-55}; else EPOCHS=${EPOCHS:-60}; fi

    if [ "${NO_VAL}" = "1" ]; then
        if [ -n "${HELD_RE}" ] || [ "${CV_FOLDS}" -gt 1 ]; then
            echo "REFUSED (NO_VAL with a held-out set)"
            return
        fi
        SPLIT_ARG="--no-val"
        TAG="alldata_w${WIDTH}d${DEPTH}"
    elif [ -n "${HELD_RE}" ]; then
        SPLIT_ARG="--held-out-re-values ${HELD_RE}"
        TAG="held$(echo "${HELD_RE}" | tr -d ' .-')"
    elif [ "${CV_FOLDS}" -gt 1 ]; then
        SPLIT_ARG="--cv-folds ${CV_FOLDS} --fold ${FOLD}"
        TAG="cv${CV_FOLDS}f${FOLD}"
    else
        SPLIT_ARG="--held-out-re 4"
        TAG="w${WIDTH}d${DEPTH}"
    fi
    echo "epochs=${EPOCHS}  ${SPLIT_ARG}  TAG=${TAG}"
}
export -f split

runsplit() {
    local label="$1"; shift
    local out
    out=$(unset NO_VAL CV_FOLDS FOLD HELD_RE EPOCHS WIDTH; export "$@" 2>/dev/null; split)
    printf '  %-42s %s\n' "$label" "$out"
}

echo
echo "=== split selection ==="
(unset NO_VAL CV_FOLDS FOLD HELD_RE EPOCHS WIDTH; printf '  %-42s %s\n' "nothing set (the default run)" "$(split)")
runsplit "NO_VAL=1 (deployment model)"          NO_VAL=1 WIDTH=128
runsplit "NO_VAL=1, EPOCHS overridden"          NO_VAL=1 EPOCHS=40
runsplit "NO_VAL=1 + HELD_RE (must refuse)"     NO_VAL=1 HELD_RE=3.7
runsplit "NO_VAL=1 + CV_FOLDS (must refuse)"    NO_VAL=1 CV_FOLDS=15
runsplit "HELD_RE=3.7"                          HELD_RE=3.7
runsplit "CV_FOLDS=15 FOLD=13"                  CV_FOLDS=15 FOLD=13

echo
echo "Expected: 60/--held-out-re 4 / 55/--no-val / 40/--no-val / REFUSED / REFUSED /"
echo "          60/--held-out-re-values / 60/--cv-folds"
