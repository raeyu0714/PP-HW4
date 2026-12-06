#!/usr/bin/env bash
set -u
root="$HOME/hw4-category-study-8d0333d"
cd "$root/experiment" || exit 1
module load cuda/13.3
while read -r branch case mode; do
 [ -n "$branch" ] || continue
 out="$root/results/$branch/profile/$case-$mode"; mkdir -p "$out"
 if [ -e "$out/.real-started" ]; then printf 'already started: %s\n' "$out"; continue; fi
 date -Is > "$out/.real-started"
 flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 bash -c '
 set +e; out=$1; caseid=$2; mode=$3
 if [ "$mode" = judge ]; then unset PP_GEMM_MODE; else export PP_GEMM_MODE="$mode"; fi
 unset PP_GEMM_TRACE
 ncu --kernel-name "regex:rectangular_tiles|ptx_tiles|pack_native16|simt_fp32|compact_tiles|fused_tiles|gemv|skinny|shortk|longk|batch|fp32_tiles" --launch-count 4 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$out/ncu-real" ./hw4a "testcases/$caseid.case" > "$out/ncu-real.log" 2>&1
 echo $? > "$out/ncu-real.exit"
 if [ -f "$out/ncu-real.ncu-repz" ]; then ncu --import "$out/ncu-real.ncu-repz" --page details --csv > "$out/ncu-real.csv" 2> "$out/ncu-real-import.err"; echo $? > "$out/ncu-real-import.exit"; fi
 ' _ "$out" "$case" "$mode" </dev/null > "$out/focused-slurm.log" 2>&1
 rc=$?; echo "$rc" > "$out/focused-slurm.exit"; date -Is > "$out/.focused-completed"
 printf '%s %s %s slurm=%s ncu=%s\n' "$branch" "$case" "$mode" "$rc" "$(cat "$out/ncu-focused.exit" 2>/dev/null)"
done <<'CASES'
a1-native-tensor a02 judge
a1-native-tensor a04 judge
a2-reduced-precision a05 judge
a2-reduced-precision a08 judge
a3-fp32-accuracy a09 judge
a3-fp32-accuracy a11 judge
a3-fp32-accuracy a11 v4_mixed3
a4-strict-fp64 a14 judge
a4-strict-fp64 a16 judge
a5-wide-range-fp64 a17 judge
a5-wide-range-fp64 a20 judge
a6-skinny a21 judge
a6-skinny a22 judge
a6-skinny a23 judge
a6-skinny a24 judge
a7-irregular a26 judge
a7-irregular a27 judge
a7-irregular a28 judge
a8-batched a29 judge
a8-batched a31 judge
a8-batched a32 judge
CASES
