#!/usr/bin/env bash
set -u
r="$HOME/hw4-category-study-8d0333d"; cd "$r/experiment" || exit 1; module load cuda/13.3
flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 bash -c '
set -u
r="$HOME/hw4-category-study-8d0333d"
for spec in a22:simt_kernel a24:simt_split_tiles; do
 c=${spec%:*}; kernel=${spec#*:}; out="$r/results/a6-skinny/profile/$c-judge"; date -Is > "$out/.targeted-started"
 env -u PP_GEMM_MODE -u PP_GEMM_TRACE ncu --kernel-name "regex:$kernel" --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$out/ncu-targeted" ./hw4a "testcases/$c.case" > "$out/ncu-targeted.log" 2>&1
 echo $? > "$out/ncu-targeted.exit"
 if [ -f "$out/ncu-targeted.ncu-repz" ]; then ncu --import "$out/ncu-targeted.ncu-repz" --page details --csv > "$out/ncu-targeted.csv" 2> "$out/ncu-targeted-import.err"; echo $? > "$out/ncu-targeted-import.exit"; fi
 date -Is > "$out/.targeted-completed"
done
' </dev/null
