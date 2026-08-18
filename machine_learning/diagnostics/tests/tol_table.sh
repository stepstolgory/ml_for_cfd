#!/bin/bash
# Reproduce exactly the tolerance computation the sweep loop performs.
set -euo pipefail

PRECISIONS="double single"
TOLS="1e-9 1e-8"
TOL_SCALE_EXP="2 0"
CONVMODES="point window"
SCALES="1 2 4 8 16 32 64"

read -r -a PREC_ARR <<< "$PRECISIONS"
read -r -a TOL_ARR  <<< "$TOLS"
read -r -a EXP_ARR  <<< "$TOL_SCALE_EXP"
read -r -a MODE_ARR <<< "$CONVMODES"
read -r -a SCALE_ARR <<< "$SCALES"

printf '%-8s %-7s' "prec" "mode"
for s in "${SCALE_ARR[@]}"; do printf '%12d' $(( 32 * s )); done
echo

for pi in "${!PREC_ARR[@]}"; do
    prec="${PREC_ARR[$pi]}"
    tol_base="${TOL_ARR[$pi]}"
    tol_exp="${EXP_ARR[$pi]}"
    convmode="${MODE_ARR[$pi]}"
    printf '%-8s %-7s' "$prec" "$convmode"
    for scale in "${SCALE_ARR[@]}"; do
        tol=$(awk -v b="$tol_base" -v s="$scale" -v e="$tol_exp" \
                  'BEGIN { printf "%.6e", b / (s ^ e) }')
        printf '%12s' "$tol"
    done
    echo
done

echo
echo "length-mismatch guard:"
BAD=("1e-9")
for arr in BAD; do
    declare -n _a="$arr"
    if (( ${#_a[@]} != ${#PREC_ARR[@]} )); then
        echo "  OK - caught ${#_a[@]} entries vs ${#PREC_ARR[@]} precisions"
    else
        echo "  FAIL - guard did not fire"
    fi
    unset -n _a
done
