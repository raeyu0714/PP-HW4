#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
for phase in ptx precision integer auto3; do
 printf 'repeat phase=%s time=%s\n' "$phase" "$(date -Is)"
 flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 python3 -I scripts/run_stage3_batch.py --phase "$phase" --repeat-batch --config ablations-stage3.tsv --cases "$PWD" --out ../results/measurements --executable "$PWD/hw4a" --stage1-csv ../stage1-summary.csv --allocation-seconds 300 --margin-seconds 25 --lock-held
 rc=$?; printf 'repeat phase=%s rc=%s time=%s\n' "$phase" "$rc" "$(date -Is)"; [ "$rc" -eq 0 ] || exit "$rc"
done
