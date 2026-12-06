#!/usr/bin/env bash
# Run from course build directory on GPU4; one allocation per case.
set -uo pipefail
if (( $# < 2 )); then echo "usage: bash bench.sh MODE CASE [CASE ...]" >&2; exit 2; fi
mode=$1; shift
case "$mode" in auto|naive|tiled|reg|fp32|half|bf16|mixed3|mixed4|skinny|split) ;; *) echo "invalid mode" >&2; exit 2;; esac
out="bench_logs/$(date +%Y%m%d_%H%M%S)_${mode}"
mkdir -p "$out"
printf 'case\tmode\ttrial\texit_code\tlog\n' > "$out/index.tsv"
for casefile in "$@"; do
  if [[ ! -f "$casefile" ]]; then echo "missing: $casefile" >&2; continue; fi
  caseid=$(basename "$casefile" .case)
  for ((i=1;i<=${TRIALS:-1};i++)); do
    log="$out/$caseid.$i.log"
    echo "running $caseid $mode trial $i"
    srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 \
      env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 270 ./hw4a "$casefile" >"$log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$casefile" "$mode" "$i" "$rc" "$log" >> "$out/index.tsv"
    cat "$log"
    if (( rc != 0 )); then break; fi
  done
done
echo "Raw results: $out (inspect driver PASS/FAIL; exit code alone is not correctness)"
