#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage3-f745972/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage3-f745972/results/profiling"; mkdir -p "$out"
metrics='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct'
for pair in 'a03:v3_ptx_scalar' 'a03:v3_ptx_ldmatrix' 'a03:v3_ptx_swizzle' 'a03:v3_ptx_async' 'a16:v3_int7'; do
 IFS=: read -r c mode <<< "$pair"; base="$out/$c-$mode-metrics"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 40 ncu --kernel-name regex:ptx_tiles --launch-skip 1 --launch-count 1 --metrics "$metrics" --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page raw --csv > "$base.csv" 2> "$base.import.log"; fi
done
