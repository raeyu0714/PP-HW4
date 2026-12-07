#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage1-20261206/experiment" || exit 1
module load cuda/13.3
mkdir -p ../results/auto
for f in testcases/a*.case; do
 c=${f##*/}; c=${c%.case}
 for mode in timing trace; do
  log="../results/auto/${c}-${mode}.log"; [ -e "$log" ] && continue
  if [ "$mode" = trace ] && ! grep -q '^RESULT ' "../results/auto/${c}-timing.log"; then printf '%s\n' 'SKIPPED: timing run did not produce RESULT' > "$log"; continue; fi
  trace=0; [ "$mode" = trace ] && trace=1
  date -Is > "${log}.started"
  if [ "$mode" = timing ]; then
   flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_TRACE PP_GEMM_MODE=auto ./hw4a "$f" > "$log" 2>&1
  else
   flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env PP_GEMM_MODE=auto PP_GEMM_TRACE=1 ./hw4a "$f" > "$log" 2>&1
  fi
  echo "$?" > "${log}.exit"
 done
done
