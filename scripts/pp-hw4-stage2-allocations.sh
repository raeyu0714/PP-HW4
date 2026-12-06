#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage2-781b048/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage2-781b048/results/measurements"
for phase in targeted integer-gate integer-followup split auto2; do
 while [ ! -e "$out/$phase.complete" ]; do
  printf 'allocation phase=%s time=%s\n' "$phase" "$(date -Is)"
  flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 python3 -I scripts/run_stage2_batch.py --phase "$phase" --cases "$PWD" --out "$out" --executable "$PWD/hw4a" --allocation-seconds 300 --margin-seconds 25 --lock-held
  rc=$?; printf 'allocation phase=%s exit=%s time=%s\n' "$phase" "$rc" "$(date -Is)"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
 done
done
