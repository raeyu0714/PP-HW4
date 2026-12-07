# R3 research experiments — precision planning + independent INT8/CRT GEMM

Base: R2 tested branch da8d584; official R1 source 8a8da77, 32/32 AC, 593.36 ms. R3 is opt-in. `integration/r1`, `integration/r2` and `main` unchanged. Default mode remains integration (R1). Section 9 requires student-authored coursework; use research material to understand and independently implement/validate, not as automatic assessed submission.

## Design
- R3-P: row/column power-of-two scaling, tolerance-driven q, per-vector relative L2 rejection. Fixed-point q=max(8,ceil(-log2(tol))+4); safe mode adds ceil(log2(K)/2). q>52 or unsupported shapes/exponents fall back. Guard checks every input vector; reserve output/accumulation headroom. Not a full IEEE proof for arbitrary inputs.
- R3-I: 64x64 single-residue INT8 GEMM, 8 warps, four independent m16n8k32 accumulators per warp, vectorized padded K, synchronous or cp.async double-buffer. One modulus per CTA, independent products.
- R3-C: centered signed INT8 residues using 16 candidate primes from 251 to 167, not only primes <=127. For K<=65536, K*127^2 fits INT32; choose smallest prefix whose product exceeds 2*K*2^(2q). For K=8192 and q=44 use 14 moduli (not 36 triangular products). GPU CRT uses four uint32 limbs to reconstruct the signed exact integer before FP64 conversion; subtract in integers, never subtract rounded large doubles. 256 MiB maximum residue-output slab, all per-call temporary buffers <=3 GiB; original workspace separately 32 MiB. No data-sized CPU work, no input cache, no external GEMM. This is an original research prototype of CRT fixed-point GEMM, not the complete published Ozaki-II algorithm.
- R3-F: direct signed INT8 quantization with q=7 and per-vector guard for loose tolerances; intermediate tolerance uses same CRT path. Standalone FP16/BF16/INT8/FP8 E4M3/TF32 register-only microbench, 1/4/8 independent chains; compile each precision separately to isolate unsupported instructions. Does NOT implement a full FP8 GEMM, block-scaled FP8 or TF32 error compensation.
- R3-S: selective R2 keep-only candidate for narrow native split-K, small batched vector load, and moderate strict FP64 INT8 async; generic size/type/work heuristic, not case IDs. Large P8 remains R1 fallback. Test entire 32-case suite before any promotion.

Modes: r3_int8 -> r3_int8_direct; r3_crt/r3_crt_safe -> r3_crt_async; r3_crt_sync -> r3_crt_sync; r3_keep -> selected R2 path or R1. Trace records q/moduli/slab rows and actual path. A rejected guard is not an implementation win.

## Build on GPU4 environment
Use separate user-owned official starter copies. Never edit shared course files.

```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r3 origin/research/r3
git worktree add --detach ~/PP-HW4-r1-frozen 8a8da77959d36420bafc36c6eb4bc2f61d580eb9
module load cuda/13.3
# adjust existing starter/build paths
BASE="$HOME/hw4-r1-frozen-build"
NEW="$HOME/hw4-r3-build"
cd ~/PP-HW4-r1-frozen
python3 scripts/package_hw4a.py --out "$BASE"
(cd "$BASE" && make -B hw4a)
cd ~/PP-HW4-r3
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r3_bench.py --self-test
mkdir -p results/gpu4-r3
python3 scripts/r3_crt_selftest.py --out results/gpu4-r3/crt_cpu.json
```

## Measurement
Acquire the usual GPU4 local benchmark lock. No concurrent measurement. Use separate output folders; run micro, screen, independent, failed-profile, crt-profile, regression. Each stage can be filtered by --case and --mode (except micro), and partial results are retained. To prioritize CRT, use screen --mode r3_crt --mode r3_crt_safe --mode r3_crt_sync; screen all afterwards in a fresh directory, or choose separate modes without duplication. Baseline is integration, not judge.

```bash
for STAGE in micro screen independent failed-profile crt-profile regression; do
  python3 scripts/r3_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r3/$STAGE" || break
done
```

- Micro: CUDA event min/median/max, exact output check for all-ones MMA, teraops; register-only ceilings, not GEMM throughput. Unsupported dtype compile/run is recorded, not silently replaced.
- Screen: new paths on representative A2/A3/A4/A5, R2 keep cases. One pair then three pairs if AC and >=2% gain. Guard fallback/WA/TLE stops that candidate. Trace TLE is diagnostic and preserved; ordinary timings must be AC.
- Independent: odd dimensions, NT/TN, strides, alpha/beta, wide range, batch. Official driver oracle, not independent CPU matrix oracle. CPU exact limb selftest independently checks the constants, exact reconstruction and guard model; not a substitute for device correctness. Extra adversarial testing required for deployment, especially beta=0 NaN C and underflow/overflow.
- Failed-profile: compare R1 and R2 on a08/a14/a17/a20 regardless of speed. Nsys NVTX ranges correlate CPU/GPU via existing SQLite parser; NCU targeted captures include .ncu-repz. Actual trace and raw logs required; no replay timing as throughput. Check a08 pack count/time, a14/a17/a20 shared block limit, registers, cache traffic and long-scoreboard. R1 diagnostic binary generated from R3 package uses integration mode, not the separately compiled R1 release. Profiling can alter performance and workspace.
- CRT-profile: a05/a09/a14/a17 actual R3 paths, regardless of improvement; fallback is not labeled R3. Nsys pack_residues/residue_gemm64/crt_reconstruct costs, slab count, q/moduli, NCU actual INT8 kernel.
- Regression: all 32 cases for r3_keep only, one paired run each. It does not prove CRT correctness across the whole suite; repeat candidates and independent tests before selecting a policy. No official judge or automatic merge.

## Deliver and stop
Save REPORT.md, ordinary timings, pairs/summary, trace paths, source and binary hashes/build logs, profile reports/metrics/timeline, crt_cpu.json, micro results and regression coverage under results/gpu4-r3. Do not commit built binaries, copied official course files, or temporary profiler directories. Compare with R1 593.36 ms and static two-times-leader goal 172.5 ms, report actual coverage and speedups (not extrapolated official score). No unsupported performance claims.

If quota denied stop. If R3 compiles unsuccessfully, preserve errors and stop; do not redesign kernel in test round. Continue other independent candidates after individual guard rejection or no gain. No unlimited retries, no judge, no merge main. Commit results to research/r3 (create a local branch before committing detached worktree). 

Pre-push: remote source-package reconstruction matches all 12 modules and device header; independent host arithmetic model verified all 16 CRT plans and 1680 centered integer reconstructions. CUDA compile, GPU timings, driver accuracy, Python CLI execution and real profiler schema are not yet tested.
