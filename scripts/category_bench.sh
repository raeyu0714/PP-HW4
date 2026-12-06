#!/usr/bin/env bash
# A4 paired screening harness; run from built course directory.
# Official driver supplies numerical checks. Keep raw logs, inspect them.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -x ./hw4a ]] || { echo 'Run from built course directory' >&2; exit 2; }
trials="${TRIALS:-1}"
[[ "$trials" =~ ^[1-3]$ ]] || { echo 'TRIALS must be 1, 2, or 3' >&2; exit 2; }
out="${OUT_DIR:-$repo/results/a4-optimization/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
git -C "$repo" rev-parse HEAD >"$out/source.sha"
sha256sum ./hw4a >"$out/binary.sha256"
printf 'case\tcandidate\ttrial\texit\tlog\n' >"$out/index.tsv"
while read -r caseid mode; do
    [[ -z "${CASE_FILTER:-}" || "$caseid" == "$CASE_FILTER" ]] || continue
    [[ -z "${MODE_FILTER:-}" || "$mode" == "$MODE_FILTER" ]] || continue
    file="testcases/$caseid.case"
    [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 2; }
    for ((i=1;i<=trials;i++)); do
        log="$out/$caseid.$mode.$i.log"
        rc=0
        # Single allocation for paired timing; alternating order mitigates drift.
        # 45s per driver invocation; preserve failures rather than retrying away.
        srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 bash -c '
            set -uo pipefail
            mode=$1; file=$2; trial=$3
            hostname
            nvidia-smi --query-gpu=name,clocks.gr,clocks.mem,temperature.gpu,power.draw --format=csv || echo "NVML unavailable"
            if (( trial % 2 )); then order=(judge "$mode"); else order=("$mode" judge); fi
            failed=0
            for m in "${order[@]}"; do
                echo "TIMING mode=$m"
                env -u PP_GEMM_TRACE PP_GEMM_MODE="$m" timeout 45 ./hw4a "$file" || failed=1
            done
            for m in judge "$mode"; do
                echo "TRACE mode=$m"
                env PP_GEMM_TRACE=1 PP_GEMM_MODE="$m" timeout 45 ./hw4a "$file" || failed=1
            done
            exit "$failed"
        ' _ "$mode" "$file" "$i" >"$log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\t%s\t%s\n' "$caseid" "$mode" "$i" "$rc" "$log" >>"$out/index.tsv"
        cat "$log"
        if (( rc != 0 )); then echo "Failed pair; review before further trials" >&2; break; fi
    done
done <<'PAIRS'
a16 v3_adaptive_int
a16 v4_adaptive_int
a16 v4_fused_int_stream
a13 v3_adaptive_int
a14 v3_adaptive_int
a14 v4_adaptive_int
a15 v3_adaptive_int
PAIRS
echo "Raw logs: $out. Check numerical status, dispatch and timing manually; this script does not select winners."
