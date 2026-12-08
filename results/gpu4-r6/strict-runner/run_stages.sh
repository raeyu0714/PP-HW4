#!/usr/bin/env bash
# Execute R6 stages sequentially, with one shared lock and durable stop ledger.
set -euo pipefail
if (( $# < 6 )); then
  echo "Usage: $0 OUT_ROOT BASELINE CANDIDATE CANDIDATE_SHA CASE_DIR LOCKFILE [runner options...]" >&2
  exit 2
fi
out_root=$1 baseline=$2 candidate=$3 candidate_sha=$4 case_dir=$5 lockfile=$6
shift 6
mkdir -p "$out_root"
exec 9>"$lockfile"
flock -x 9
stop_state="$out_root/stopped_modes.json"
# Regression was already run independently at the remote artifact path; do not rerun it here.
for stage in stability screen independent profile; do
  stage_out="$out_root/$stage"
  if [[ -d "$stage_out" && -f "$stage_out/stage_complete.json" ]]; then
    echo "SKIP completed stage; evidence retained: $stage_out"
    continue
  fi
  if [[ -e "$stage_out" ]]; then
    echo "Refusing to overwrite incomplete evidence: $stage_out" >&2
    exit 2
  fi
  echo "STAGE $stage"
  mkdir -p "$stage_out"
  # The benchmark requires a fresh output directory; stage control owns the parent.
  rmdir "$stage_out"
  python3 "$(dirname "$0")/scripts/r6_bench.py" \
    --stage "$stage" --baseline "$baseline" --candidate "$candidate" \
    --candidate-sha "$candidate_sha" --case-dir "$case_dir" \
    --out "$stage_out" --stop-state "$stop_state" "$@"
  printf '{"stage":"%s","status":"complete"}\n' "$stage" > "$stage_out/stage_complete.json"
done
