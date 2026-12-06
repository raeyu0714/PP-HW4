#!/usr/bin/env bash
set -u
root="$HOME/hw4-category-study-8d0333d"
cd "$root/experiment" || exit 1
module load cuda/13.3
for branch in "$root"/branches/a*; do
 [ -f "$branch/scripts/category_bench.sh" ] || continue
 slug=${branch##*/}; out="$root/results/$slug/initial"; mkdir -p "$out"
 if [ -e "$out/.complete" ]; then continue; fi
 if [ -e "$out/.started" ]; then printf 'existing unknown %s; stop\n' "$slug"; exit 2; fi
 date -Is > "$out/.started"
 OUT_DIR="$out" TRIALS=1 flock "$HOME/hw3-work/coord/nvidia.lock" bash "$branch/scripts/category_bench.sh" > "$out/driver.log" 2>&1
 rc=$?; echo "$rc" > "$out/.exit"; printf '%s exit=%s\n' "$slug" "$rc"
 [ "$rc" -eq 0 ] || exit "$rc"
 date -Is > "$out/.complete"
done
