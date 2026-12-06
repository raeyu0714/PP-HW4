#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage3-f745972/results/profiling"; mkdir -p "$out"
metrics='l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum'
for mode in v3_ptx_scalar v3_ptx_ldmatrix v3_ptx_swizzle v3_ptx_async; do
 base="$out/a03-$mode-bank"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 40 ncu --kernel-name regex:ptx_tiles --launch-skip 1 --launch-count 1 --metrics "$metrics" --force-overwrite -o "$base" ./hw4a testcases/a03.case > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page raw --csv > "$base.csv" 2> "$base.import.log"; fi
done
