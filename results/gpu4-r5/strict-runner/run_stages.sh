#!/usr/bin/env bash
# Run requested R5 stages sequentially under one lock and shared global stop ledger.
set -euo pipefail
if (( $# < 6 )); then
  echo "Usage: $0 OUT_ROOT BASELINE CANDIDATE CANDIDATE_SHA CASE_DIR LOCKFILE [--case ID ... --mode MODE ...]" >&2
  exit 2
fi
out_root=$1 baseline=$2 candidate=$3 candidate_sha=$4 case_dir=$5 lockfile=$6
shift 6
mkdir -p "$out_root"
exec 9>"$lockfile"
flock -x 9
stop_state="$out_root/stopped_modes.json"
for stage in stability screen independent profile regression; do
  stage_out="$out_root/$stage"
  if [[ -d "$stage_out" && -f "$stage_out/stage_complete.json" ]]; then
    echo "SKIP completed stage with preserved evidence: $stage_out"
    continue
  fi
  if [[ -e "$stage_out" ]]; then
    echo "Refusing to overwrite incomplete stage evidence: $stage_out" >&2
    exit 2
  fi
  echo "STAGE $stage"
  python3 "$(dirname "$0")/scripts/r5_bench.py" \
    --stage "$stage" --baseline "$baseline" --candidate "$candidate" \
    --candidate-sha "$candidate_sha" --case-dir "$case_dir" \
    --out "$stage_out" --stop-state "$stop_state" --repeat 5 "$@"
  printf '{"stage":"%s","status":"complete"}\n' "$stage" > "$stage_out/stage_complete.json"
done
