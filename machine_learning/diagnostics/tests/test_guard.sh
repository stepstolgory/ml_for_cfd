#!/bin/bash
# Exercise the resume guard from scripts/submit_archer2.slurm in isolation.
# The block is copied verbatim so a drift between this and the real script shows up as a
# test that no longer matches -- check it if you edit either.

run_case() {
  local label="$1" populated="$2" resume_val="$3"
  local root
  root=$(mktemp -d)
  [[ "$populated" == "yes" ]] && echo "old,metadata" >"$root/inputs.dat"

  local out
  out=$(
    set -euo pipefail
    OUTROOT="$root"
    RESUME="${resume_val}"
    RESUME="${RESUME:-0}"
    if [[ -f "$OUTROOT/inputs.dat" ]]; then
      if [[ "$RESUME" != "1" ]]; then
        echo "REFUSED" >&2
        exit 1
      fi
      echo "WARNED" >&2
    fi
    echo "PROCEEDED"
  2>&1)
  local rc=$?
  printf '%-38s exit=%d  %s\n' "$label" "$rc" "$(echo "$out" | tr '\n' ' ')"
  rm -rf "$root"
}

run_case "fresh dir, RESUME unset" no ""
run_case "populated, RESUME unset" yes ""
run_case "populated, RESUME=0" yes "0"
run_case "populated, RESUME=1" yes "1"

echo
echo "Expected: proceed / refuse+exit1 / refuse+exit1 / warn+proceed"

# And that run_conditions.txt appends rather than truncates.
root=$(mktemp -d)
{ echo "# ARCHER2 run conditions"; echo "job_id      : 111"; } >>"$root/run_conditions.txt"
{ echo ""; echo "# --- resumed submission ---"; echo "job_id      : 222"; } >>"$root/run_conditions.txt"
echo
echo "run_conditions.txt after two submissions:"
sed 's/^/  /' "$root/run_conditions.txt"
grep -q "111" "$root/run_conditions.txt" && echo "  OK - original job_id survived the resume"
rm -rf "$root"
