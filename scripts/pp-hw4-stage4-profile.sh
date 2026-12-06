#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage4-4037b92/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage4-4037b92/results/profiling"; mkdir -p "$out"
for pair in 'a16:v4_int7:compact_tiles' 'a16:v4_int7_stream:compact_tiles' 'a16:v3_int7:ptx_tiles' 'a03:v4_native64x32:rectangular_tiles' 'a03:v4_native64x64:rectangular_tiles' 'a03:v4_native_group:rectangular_tiles' 'a03:v4_native_async:rectangular_tiles' 'a08:v4_scaled_budget:rectangular_tiles' 'a09:v4_fp32_8x4:simt_fp32' 'a09:v3_fp32_4x4:simt_kernel' 'a21:v4_gemv_vec:gemv32' 'a23:v4_shortk:rectangular_tiles' 'a24:v4_longk256:simt_split_tiles' 'a29:v4_batch_warp:batched_warp' 'a31:v4_batch_fp32:simt_fp32'; do
 IFS=: read -r c mode kernel <<< "$pair"; base="$out/$c-$mode"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 28 ncu --kernel-name "regex:$kernel" --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page details --csv > "$base.csv" 2> "$base.import.log"; fi
done
