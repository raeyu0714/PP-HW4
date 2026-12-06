#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage1-20261206/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage1-20261206/results/ncu"
metrics='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__sass_data_bytes_mem_shared.sum.per_second'
for pair in 'a16:reg' 'a03:half' 'a22:split' 'a24:split'; do
 c=${pair%:*}; mode=${pair#*:}; base="$out/${c}-${mode}-pipes"
 [ -e "$base.log" ] && continue
 flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" ncu --kernel-name 'regex:simt_kernel|tensor_kernel|skinny_cols_kernel|skinny_dot_kernel' --launch-skip 1 --launch-count 1 --metrics "$metrics" --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page raw --csv > "$base.csv" 2> "$base.import.log"; fi
done
