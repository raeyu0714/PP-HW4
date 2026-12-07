#!/usr/bin/env bash
set -u
r="$HOME/hw4-r1-user-20261207"; module load cuda/13.3
for s in "$r"/source/*; do
 slug=${s##*/}; out="$r/build/$slug"; mkdir -p "$out"; cp -a /work/share/pp26/hw4/. "$out/"
 { printf 'source='; cat "$s/source.sha"; nvcc --version; } > "$out/environment.txt" 2>&1
 if [ "$slug" != baseline ]; then (cd "$s" && python3 scripts/next_round.py --self-test) > "$out/self-test.log" 2>&1; echo $? > "$out/self-test.exit"; fi
 (cd "$s" && python3 scripts/package_hw4a.py --out submission/hw4a --check) > "$out/package-check.log" 2>&1; p=$?; echo "$p" > "$out/package-check.exit"
 if [ "$p" != 0 ]; then printf '%s package check failed\n' "$slug";continue;fi
 (cd "$s" && python3 scripts/package_hw4a.py --out "$out") > "$out/package.log" 2>&1; p=$?;echo "$p" > "$out/package.exit"
 if [ "$p" != 0 ];then printf '%s package failed\n' "$slug";continue;fi
 (cd "$out" && make -B hw4a) > "$out/build.log" 2>&1;rc=$?;echo "$rc" > "$out/build.exit"
 if [ "$rc" = 0 ];then (cd "$out" && sha256sum gemm.cu gemm_device.cuh hw4a > build.sha256);fi
 printf '%s build=%s\n' "$slug" "$rc"
done
