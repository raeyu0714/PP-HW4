# R4 research: faster independent INT8 GEMM and norm-adaptive precision

Base: research/r3 result 4338bc5; official R1 8a8da77, 32/32 AC, 593.36 ms. R3 register-only INT8 ~1006.7 TOPS, a09 actual residue kernel ~210 TOPS, a17 safe CRT 148.268 -> 106.309 ms. Target 172.5 ms is a historical scoreboard snapshot, not a prediction. R1 remains default; main/R1/R2/R3 branches unchanged. These are experimental research references; course requires student-authored code.

## What changed
| mode | mechanism |
|---|---|
| r4_adaptive_old | new GPU precision analysis + old R3 64x64/BK32 GEMM; isolates precision/packing from engine changes |
| r4_crt | 128x64 CTA, 32x32 warp tiles, BK64, two shared buffers, 8 independent m16n8k32 output fragment accumulators/warp |
| r4_crt_sync | same shape, synchronous staging control |
| r4_crt_bk128 | 128x64/BK128 async; static shared 48 KiB; test occupancy vs reuse |
| r4_crt_safe | same BK64 async, stricter precision budget |
| r4_fp8 | E4M3 per-vector scaled packing, explicit per-vector L2 guard, FP32 accumulation, own 64x64 tensor kernel; may reject 1e-2 inputs |
| r4_keep | previously tested R2 keep-only heuristic (no CRT promotion) |

R4 computes max and normalized L2 norm per operand vector on GPU, then selects common q from the maximum required q. For normalized vector z, round-to-nearest fixed point implies absolute L2 error <= sqrt(K)*2^(-q-1); choose q using measured norm, eps=tol/8 (safe tol/32), plus one extra bit. This is a conservative data-dependent bound, not an exact-minimum q search. For finite values with exponent in [-450,450], no input-sized host computation. Reject unsupported q>52, modulus product, INT32 bound, exponent or workspace before allocating large residue buffers. Pack once; no rejected R3-style large first pack. Reuse R3 four-limb exact CRT and 256 MiB slab budget. Padded K matches BK; zero tails. The planner itself costs two reads of each input; report planning separately from pack/compute/reconstruct. FP64/output extreme alpha/beta or magnitude and tensor accumulation require further independent validation; no general accuracy guarantee.

INT8 engine doubles warp-row reuse, increases BK to amortize barriers and stage loads. BK128 might lose from shared memory and latency. No claimed 500–700 TOPS until measured. FP8 is a single-plane guarded experiment, not block-scaled FP8 or corrected multi-plane FP8; fallback is expected if tolerance is too tight. No new TF32 correction, complete Ozaki-II implementation, or automatic selection of CRT for submission.

## Build & run (GPU4, CUDA 13.3)
Use independent, user-owned starter/build directories, not shared course files. Load CUDA, hold benchmark lock, no overlapping GPU jobs. For baseline reuse only a verified R1 build from 8a8da77. Example:

```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r4 origin/research/r4
module load cuda/13.3
BASE="$HOME/hw4-r1-frozen-build"
NEW="$HOME/hw4-r4-build"
# BASE must contain the separately built R1 official driver.
# NEW must contain an independent official starter copy.
cd ~/PP-HW4-r4
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r4_bench.py --self-test
for STAGE in screen independent packing profile regression; do
  python3 scripts/r4_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r4/$STAGE" || break
done
```

Prioritize screen --mode r4_adaptive_old --mode r4_crt --mode r4_crt_sync --mode r4_crt_bk128 --mode r4_crt_safe (fresh output dir); prioritize profile --case a17 first if quota tight. All stages support --case/--mode filters. In screen, 1 pair per variant; repeat 3 if AC and >=2% faster. R3 safe CRT is remeasured as an explicit comparison. R2 a08 packing gets 3 pairs regardless of first speed. Profile trace gate requires actual backend and AC; Nsys NVTX correlation and NCU capture for a17 safe/R4 and a14/a20, a09; no winner-only filtering. Keep-only 32-case regression is not a CRT integration or official score. Independent stage fixes beta=0 distC=none and adds a looser FP8 shape. A fallback does not establish candidate correctness. Preserve ordinary results and profile diagnostics separately; NCU replay can exceed workspace, profile time not valid for performance.

## REPORT.md / stop
Report actual path, q, number of moduli, planning, packing, GEMM, reconstruction, host API spans, GPU union/gaps, workspace, exact error, paired timings. For same-shape engine compare executed INT8 ops / summed residue GEMM kernel time (2*M*N*K*n adjusted for padded/tile work if reporting hardware ops), relative to R3 ~210 logical TOPS and micro ~1006.7 TOPS. Compare R4 adaptive-old vs new for same q and moduli; if different do not attribute all gain to kernel. Compare a17 R3 safe vs R4, and record rejection reasons. Do not add overlapping API/kernel spans. Correctness first: preserve odd dimensions, transposed ld, alpha/beta and wide range cases; no fabricated AC. If compile fails preserve error; no kernel tuning by agent. Stop individual candidate on WA/TLE/fallback; quota stop preserves partial data; no unlimited retries. Save results/gpu4-r4, source/binary SHA, compiler logs, raw profiles, CSV/JSON, analysis, commit to research/r4. No course driver/header/case content, binaries, temp directories in commit. No judge/main merge.

Pre-push: all 13 inline modules and device header compared exactly with modular sources. R4 has not been compiled, timed, or tested on GPU, and Python runner has not been executed locally.
