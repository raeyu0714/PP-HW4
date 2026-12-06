#!/usr/bin/env bash
set -u
root="$HOME/hw4-category-study-8d0333d"
cd "$root/experiment" || exit 1
module load cuda/13.3
while read -r branch case mode; do
 [ -n "$branch" ] || continue
 out="$root/results/$branch/profile/$case-$mode"; mkdir -p "$out"
 if [ -e "$out/.started" ]; then printf 'already started, do not repeat %s\n' "$out"; continue; fi
 date -Is > "$out/.started"
 flock "$HOME/hw3-work/coord/nvidia.lock" srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 bash -c '
 set +e
 out=$1; caseid=$2; mode=$3
 printf "host=%s\n" "$(hostname)" > "$out/environment.txt"
 nvidia-smi >> "$out/environment.txt" 2>&1
 nvcc --version >> "$out/environment.txt" 2>&1
 if [ "$mode" = judge ]; then unset PP_GEMM_MODE; else export PP_GEMM_MODE="$mode"; fi
 unset PP_GEMM_TRACE
 ncu --launch-skip 3 --launch-count 4 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --force-overwrite -o "$out/ncu" ./hw4a "testcases/$caseid.case" > "$out/ncu.log" 2>&1
 echo $? > "$out/ncu.exit"
 if [ -f "$out/ncu.ncu-rep" ]; then ncu --import "$out/ncu.ncu-rep" --page details --csv > "$out/ncu.csv" 2> "$out/ncu-import.err"; echo $? > "$out/ncu-import.exit"; fi
 nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true -o "$out/nsys" ./hw4a "testcases/$caseid.case" > "$out/nsys.log" 2>&1
 echo $? > "$out/nsys.exit"
 if [ -f "$out/nsys.nsys-rep" ]; then nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv "$out/nsys.nsys-rep" > "$out/nsys-stats.csv" 2> "$out/nsys-stats.err"; echo $? > "$out/nsys-stats.exit"; fi
 ' _ "$out" "$case" "$mode" </dev/null > "$out/slurm.log" 2>&1
 rc=$?; echo "$rc" > "$out/slurm.exit"; date -Is > "$out/.completed"
 printf '%s %s %s slurm=%s ncu=%s nsys=%s\n' "$branch" "$case" "$mode" "$rc" "$(cat "$out/ncu.exit" 2>/dev/null)" "$(cat "$out/nsys.exit" 2>/dev/null)"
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
