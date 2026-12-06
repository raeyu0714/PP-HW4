#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage3-f745972/results/profiling"; mkdir -p "$out"
for pair in 'a03:v3_ptx_ldmatrix:ptx_tiles' 'a03:v3_ptx_vector:ptx_tiles' 'a03:v3_ptx_swizzle:ptx_tiles' 'a03:v3_ptx_async:ptx_tiles' 'a16:v3_int7:integer' 'a05:v3_scaled_async:ptx_tiles'; do
 IFS=: read -r c mode kernel <<< "$pair"; base="$out/$c-$mode"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 35 ncu --kernel-name "regex:$kernel" --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page details --csv > "$base.csv" 2> "$base.import.log"; fi
done
for pair in 'a16:v3_adaptive_int' 'a05:v3_scaled_async'; do
 IFS=: read -r c mode <<< "$pair"; base="$out/$c-$mode-nsys"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 25 nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.nsys-rep" ]; then nsys stats --report cuda_gpu_kern_sum --format csv "$base.nsys-rep" > "$base-kernels.csv" 2> "$base.stats.log"; fi
done
