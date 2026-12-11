# R9.2: repair integration arena lifecycle

Parent evidence 0d06413; R91 source 9df338c. R82 source b9c6542, paired complete 272.885 ms. R91 regression 95/96 timing AC (a01 TLE), 14/14 independent AC; a14/a17/a20 same SW64 path but slower. Source audit confirms R91 called r5::release before handing control to R82 on every call. This destroys retained arena capacity, introduces stream sync/free/next allocation. R92 removes that premature release for new modes only. The amount of latency recovered needs measurement.

## Change
- r92_keep: same routing/guards as r91_keep, but hand off to R82 without releasing its own arena. R82 already releases before non-arena paths, after CRT guard failure and before ordinary fallback. r5::reserve handles growth/stream changes. Finalize unchanged. Data always repacked; only capacity retained. No new kernel or precision policy.
- r92_pairk: same as r92_keep except large strict CRT BK128, comparable on identical retained-capacity lifecycle.
- r92_safe: equivalent to r91_safe with corrected handoff. Old r91_* and r82_keep remain unchanged for controls. Unset mode remains r4_submit.
- Trace prints retained capacity at R92 handoff; no extra timing instrumentation in ordinary runs. This is capacity evidence, not proof of allocator cost.
- Existing r8/r9 CRT scales/info small temporaries coexist with <=3 GiB arena; base scratch 32 MiB; non-arena fallback releases before its temp allocations. Assumes existing sequential-caller/live-stream contract. No course file or kernel-body change.

## Validation
Independent official starter copies, GPU4 lock, CUDA13.3. Build baseline from b9c6542 or verify existing R82 binary. 
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r92 origin/research/r9.2
cd ~/PP-HW4-r92
module load cuda/13.3
BASE="$HOME/hw4-r82-build"
NEW="$HOME/hw4-r92-build"
# NEW needs independent official starter files.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
SHA="$(git rev-parse HEAD)"
python3 scripts/r92_bench.py --self-test
python3 scripts/r92_profile.py --self-test
# Same-binary fix vs old lifecycle; equal BK64.
python3 scripts/r92_bench.py --stage arena --trials 5 --baseline "$NEW/hw4a" --candidate "$NEW/hw4a" --baseline-sha "$SHA" --candidate-sha "$SHA" --baseline-mode r91_keep --candidate-mode r92_keep --case-dir "$NEW/testcases" --out results/gpu4-r92/arena
# Same-binary BK64 vs BK128, both fixed.
python3 scripts/r92_bench.py --stage engine --trials 5 --baseline "$NEW/hw4a" --candidate "$NEW/hw4a" --baseline-sha "$SHA" --candidate-sha "$SHA" --baseline-mode r92_keep --candidate-mode r92_pairk --case-dir "$NEW/testcases" --out results/gpu4-r92/engine
for STAGE in independent regression stability; do
  TRIALS=3
  [ "$STAGE" = independent ] && TRIALS=1
  [ "$STAGE" = stability ] && TRIALS=10
  python3 scripts/r92_bench.py --stage "$STAGE" --trials "$TRIALS" --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" --candidate-sha "$SHA" --case-dir "$NEW/testcases" --out "results/gpu4-r92/$STAGE"
done
python3 scripts/r92_profile.py --stage profile --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" --candidate-sha "$SHA" --case-dir "$NEW/testcases" --out results/gpu4-r92/profile
```
Run independent before full regression. On WA/RE stop promotion; r92_safe diagnostic only. Arena and engine require identical binary hash/source and expected paths on both sides; ordinary verdict independent of trace. Nsys-only profile with separate NVTX binary, actual path gate; report per-call cold vs warm, CPU alloc/free counts/time, sync, GPU gaps and GEMM/packing/reconstruction; don't sum overlapping intervals. Focus a17 old/fixed/pairk first if quota limited (--case a17). a01/a04/a07/a27 ten repeated pairs, record ordinary all samples, no warmup tricks or retries to hide failure. Preserve partial logs on scheduler failures and stop new launches. No automatic judge or promotion; if all AC and <255 ms, prepare for official submission after review. If BK128 wins robustly, consider r92_pairk full separate regression before selecting. No exact-case dispatch. Push evidence results/gpu4-r92/ (REPORT.md, per-category, raw logs, profiles, provenance) to research/r9.2, no course starter files/binaries.

Pre-push source checks: package reverse expansion, unchanged 18 inline modules and device header. No CUDA compile or GPU test performed here. R92 does not solve a01 timing jitter by itself; no verified new timing or numerical result.
