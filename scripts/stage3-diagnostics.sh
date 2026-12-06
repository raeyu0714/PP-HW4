#!/usr/bin/env bash
# Run diagnostics only inside a GPU allocation already acquired by the caller.
set -euo pipefail
if (($# < 3)); then
  echo "usage: bash stage3-diagnostics.sh HW4A CASE OUTDIR [--profile-exe PROFILE_EXE]" >&2
  exit 2
fi
exe=$(realpath "$1"); casefile=$(realpath "$2"); out=$(realpath -m "$3"); shift 3
profile_exe=$exe
if (($#)); then
  [[ $# == 2 && $1 == --profile-exe ]] || { echo "invalid options" >&2; exit 2; }
  profile_exe=$(realpath "$2")
fi
mkdir -p "$out"
for tool in ncu nvidia-smi; do
  command -v "$tool" >/dev/null || { echo "missing $tool" >&2; exit 2; }
done
{
  date -Is
  nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
} > "$out/device-clock.txt" 2>&1
# Uninstrumented release binary: profiler data is never treated as judge timing.
for mode in v3_ptx_scalar v3_ptx_ldmatrix v3_ptx_swizzle v3_ptx_async; do
  trace="$out/${mode}.trace.log"
  env PP_GEMM_MODE="$mode" PP_GEMM_TRACE=1 "$exe" "$casefile" > "$trace" 2>&1 || true
  status=$(python3 -I "$(dirname "$0")/stage3-log-status.py" "$trace" "$casefile")
  path_ok=$(python3 -I -c 'import re,sys; t=open(sys.argv[1],errors="replace").read(); print("yes" if re.search(r"^PP_GEMM path="+re.escape(sys.argv[2])+r"(?:\\s|$)",t,re.M) else "no")' "$trace" "$mode")
  printf '%s\t%s\t%s\n' "$mode" "$status" "$path_ok" >> "$out/ncu-gates.tsv"
  [[ ( $status == AC || $status == TLE ) && $path_ok == yes ]] || { echo "skip profiling after incorrect/unknown result or non-target path ($mode: $status/$path_ok)" >&2; continue; }
  ncu --kernel-name 'regex:ptx_tiles' --launch-skip 1 --launch-count 1 \
    --section SpeedOfLight --section Occupancy --section SchedulerStats \
    --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis \
    --force-overwrite -o "$out/${mode}" env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" "$exe" "$casefile" \
    > "$out/${mode}.ncu.log" 2>&1 || true
done
if [[ "$profile_exe" != "$exe" ]]; then
  env PP_GEMM_MODE=v3_ptx_swizzle PP_GEMM_TRACE=1 "$profile_exe" "$casefile" \
    > "$out/clock64-swizzle.log" 2>&1 || true
else
  echo "No separate diagnostic executable supplied; clock64 phase run skipped." > "$out/clock64-skipped.txt"
fi
