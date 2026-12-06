#!/usr/bin/env bash
set -uo pipefail
coord="$HOME/hw3-work/coord"
exp="$HOME/hw4-judge2-a45719b/experiment"
out="$HOME/hw4-judge2-a45719b/results"
exec 9>"$coord/judge.lock"; flock 9
last=$(cat "$coord/last-full-judge" 2>/dev/null || printf 0)
now=$(date +%s); delay=$((last+310-now)); if (( delay > 0 )); then sleep "$delay"; fi
exec 8>"$coord/nvidia.lock"; flock 8
exec 7>"$coord/amd.lock"; flock 7
cd "$exp" || exit 1
module load cuda/13.3
unset PP_GEMM_MODE PP_GEMM_TRACE
sha256sum gemm.cu gemm_device.cuh > "$out/submission-source.sha256"
date -Is > "$out/judge.started"
date +%s > "$coord/full-judge-start"
hw4a-judge > "$out/judge.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/judge.exit"
date -Is > "$out/judge.completed"
date +%s > "$coord/last-full-judge"
printf 'judge_exit=%s\n' "$rc"
exit "$rc"
