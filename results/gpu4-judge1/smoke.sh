#!/usr/bin/env bash
set -u
cd "$HOME/hw4-judge1-929cc45/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-judge1-929cc45/results"; mkdir -p "$out/smoke"
for c in a04 a08; do
 for trial in 1 2 3; do
  log="$out/smoke/$c.judge.timing.$trial.log"
  env -u PP_GEMM_TRACE PP_GEMM_MODE=judge timeout 90 ./hw4a "testcases/$c.case" > "$log" 2>&1
  rc=$?; echo "$rc" > "$log.exit"; [ "$rc" -eq 0 ] || exit "$rc"
 done
 log="$out/smoke/$c.default.trace.log"
 env -u PP_GEMM_MODE PP_GEMM_TRACE=1 timeout 90 ./hw4a "testcases/$c.case" > "$log" 2>&1
 rc=$?; echo "$rc" > "$log.exit"; [ "$rc" -eq 0 ] || exit "$rc"
done
