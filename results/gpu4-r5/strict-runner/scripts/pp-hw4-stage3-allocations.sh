#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage3-f745972/results/measurements"
for phase in ptx precision integer regression auto3; do
 while [ ! -e "$out/$phase.complete" ] && [ ! -e "$out/$phase.blocked" ]; do
  printf 'allocation phase=%s time=%s\n' "$phase" "$(date -Is)"
  flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 python3 -I scripts/run_stage3_batch.py --phase "$phase" --config ablations-stage3.tsv --cases "$PWD" --out "$out" --executable "$PWD/hw4a" --allocation-seconds 300 --margin-seconds 25 --lock-held
  rc=$?; printf 'allocation phase=%s exit=%s time=%s\n' "$phase" "$rc" "$(date -Is)"; [ "$rc" -eq 0 ] || exit "$rc"
 done
 if [ -e "$out/$phase.blocked" ]; then printf 'PHASE BLOCKED %s; stop for inspection\n' "$phase"; exit 4; fi
done
