#!/usr/bin/env bash
# Run from course build directory on GPU4; one allocation per case.
set -uo pipefail
if (( $# < 2 )); then echo "usage: bash bench.sh MODE CASE [CASE ...]" >&2; exit 2; fi
mode=$1; shift
case "$mode" in integration|integration_safe|r1_a1|r1_a1_async|r1_a2|r1_a3|r1_a3_preconvert|r1_a4|r1_a6|r1_a8|judge|auto|naive|tiled|reg|fp32|half|bf16|mixed3|mixed4|skinny|split|auto2|v2_native32|v2_native64|v2_scaled|v2_scaled32|v2_mixed3_full|v2_mixed3|v2_mixed4|v2_int6|v2_int7|v2_int8|v2_fp32|v2_split32|v2_split64|v2_splitmixed|auto3|v3_ptx_scalar|v3_ptx_ldmatrix|v3_ptx_vector|v3_ptx_swizzle|v3_ptx_async|v3_scaled|v3_scaled_async|v3_mixed3|v3_int6|v3_int7|v3_int8|v3_adaptive_int|v3_tf32|v3_fp32_4x4|auto4|v4_native64x32|v4_native64x64|v4_native_group|v4_native_async|v4_scaled|v4_scaled_seg|v4_scaled_budget|v4_mixed3|v4_mixed3_seg|v4_fp32_4x4|v4_fp32_8x4|v4_fp32_4x8|v4_int6|v4_int7|v4_int8|v4_int7_stream|v4_adaptive_int|v4_fused_int|v4_fused_int_stream|v4_gemv_vec|v4_shortk|v4_longk64|v4_longk128|v4_longk256|v4_batch_warp|v4_batch_fp32) ;; *) echo "invalid mode" >&2; exit 2;; esac
out="bench_logs/$(date +%Y%m%d_%H%M%S)_${mode}"
mkdir -p "$out"
printf 'case\tmode\ttrial\texit_code\tlog\n' > "$out/index.tsv"
for casefile in "$@"; do
  if [[ ! -f "$casefile" ]]; then echo "missing: $casefile" >&2; continue; fi
  caseid=$(basename "$casefile" .case)
  for ((i=1;i<=${TRIALS:-1};i++)); do
    log="$out/$caseid.$i.log"
    echo "running $caseid $mode trial $i"
    srun --input=none -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 \
      env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 270 ./hw4a "$casefile" >"$log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$casefile" "$mode" "$i" "$rc" "$log" >> "$out/index.tsv"
    cat "$log"
    if (( rc != 0 )); then break; fi
  done
done
echo "Raw results: $out (inspect driver PASS/FAIL; exit code alone is not correctness)"
