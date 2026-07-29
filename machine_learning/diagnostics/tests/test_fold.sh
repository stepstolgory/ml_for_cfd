#!/bin/bash
# Verify the fold-precedence line copied from correction_gpu.slurm.
# Copied verbatim, so a drift between this and the real script shows up here.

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
