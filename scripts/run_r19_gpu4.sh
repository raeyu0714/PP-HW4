#!/usr/bin/env bash
# Run from a GPU allocation with the course CUDA module loaded.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
course=$(cd "${COURSE:?Set COURSE to a disposable starter tree}" && pwd)
out=${1:-"$HOME/r19-r8-$(date +%s)"}
trials=${TRIALS:-4}
mkdir "$out"
out=$(cd "$out" && pwd)
python3 "$repo/scripts/package_hw4a.py" --out "$course" --with-attn
python3 "$repo/scripts/package_hw4a.py" --out "$course" --with-attn --check
cd "$course"
make -B hw4a hw4b 2>&1 | tee "$out/build.log"
status=0
compare_modes() {
    local name=$1
    shift
    if ! python3 "$repo/scripts/paired_gpu4.py" "$out/$name" "$@" --trials "$trials" 2>&1 | tee "$out/$name.log"; then
        status=1
    fi
}
compare_modes all --r19 --suite both
# Keep the control experiment even when the candidate has a route error.
compare_modes qk --qk
if [[ ${SAFE:-0} == 1 ]]; then
    compare_modes safe --safe
fi
printf 'Evidence saved in %s\n' "$out"
exit "$status"
