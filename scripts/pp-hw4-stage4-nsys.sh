#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage4-4037b92/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage4-4037b92/results/profiling"; mkdir -p "$out"
for pair in 'a16:v3_adaptive_int' 'a16:v4_adaptive_int' 'a16:v4_fused_int' 'a03:v4_native_async' 'a08:v4_scaled_budget' 'a09:v4_fp32_8x4' 'a21:v4_gemv_vec' 'a24:v4_longk256' 'a29:v4_batch_warp'; do
 IFS=: read -r c mode <<< "$pair"; base="$out/$c-$mode-nsys"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 25 nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.nsys-rep" ]; then nsys stats --report cuda_gpu_kern_sum --format csv "$base.nsys-rep" > "$base-kernels.csv" 2> "$base.stats.log"; fi
done
