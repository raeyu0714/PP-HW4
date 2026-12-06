#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage3-f745972/results/measurements"
for c in a13 a17; do
 for kind in timing trace; do
  log="$out/$c.v2_int7.$kind.1.log"; [ -e "$log" ] && continue
  date -Is > "$log.started"
  if [ "$kind" = timing ]; then env -u PP_GEMM_TRACE PP_GEMM_MODE=v2_int7 timeout 180 ./hw4a "testcases/$c.case" > "$log" 2>&1
  else env PP_GEMM_TRACE=1 PP_GEMM_MODE=v2_int7 timeout 180 ./hw4a "testcases/$c.case" > "$log" 2>&1; fi
  echo "$?" > "$log.exit"
 done
done
