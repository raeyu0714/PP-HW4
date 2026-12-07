#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage2-781b048/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage2-781b048/results/profiling"; mkdir -p "$out"
for pair in 'a03:v2_native32:float_tiles' 'a03:v2_native64:float_tiles' 'a16:v2_int7:integer_tiles' 'a24:v2_split32:simt_split_tiles' 'a05:v2_scaled32:float_tiles'; do
 IFS=: read -r c mode kernel <<< "$pair"; base="$out/$c-$mode"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 45 ncu --kernel-name "regex:$kernel" --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page details --csv > "$base.csv" 2> "$base.import.log"; fi
done
for pair in 'a05:v2_scaled32' 'a24:v2_split32'; do
 IFS=: read -r c mode <<< "$pair"; base="$out/$c-$mode-nsys"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 25 nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.nsys-rep" ]; then nsys stats --report cuda_gpu_kern_sum --format csv "$base.nsys-rep" > "$base-kernels.csv" 2> "$base.stats.log"; fi
done
