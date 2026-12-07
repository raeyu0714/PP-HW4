#!/usr/bin/env bash
set -u
cd "$HOME/hw4-stage2-781b048/experiment" || exit 1
module load cuda/13.3
out="$HOME/hw4-stage2-781b048/results/profiling"
metrics='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct'
for pair in 'a03:v2_native32:float_tiles' 'a03:v2_native64:float_tiles' 'a16:v2_int7:integer_tiles' 'a24:v2_split32:simt_split_tiles' 'a05:v2_scaled32:float_tiles'; do
 IFS=: read -r c mode kernel <<< "$pair"; base="$out/$c-$mode-metrics"; [ -e "$base.log" ] && continue
 env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 40 ncu --kernel-name "regex:$kernel" --launch-skip 1 --launch-count 1 --metrics "$metrics" --force-overwrite -o "$base" ./hw4a "testcases/$c.case" > "$base.log" 2>&1
 echo "$?" > "$base.exit"
 if [ -f "$base.ncu-repz" ]; then ncu --import "$base.ncu-repz" --page raw --csv > "$base.csv" 2> "$base.import.log"; fi
done
