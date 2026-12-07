#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage1-20261206/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage1-20261206/results/ncu"; mkdir -p "$out"
for pair in 'a16:reg' 'a03:half' 'a22:split' 'a24:split'; do
 c=${pair%:*}; mode=${pair#*:}; base="$out/${c}-${mode}"
 [ -e "$base.log" ] && continue
 flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" ncu --kernel-name 'regex:simt_kernel|tensor_kernel|skinny_cols_kernel|skinny_dot_kernel' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 rc=$?; echo "$rc" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page details --csv > "$base.csv" 2> "$base.import.log"; fi
 if grep -q 'ERR_NVGPUCTRPERM' "$base.log"; then echo 'Counter permission unavailable; remaining profiles not attempted.' > "$out/BLOCKED.txt"; break; fi
done
