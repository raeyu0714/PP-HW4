# R5 research experiments

Baseline: R4 integrated source 9e38a3f9c10d7cec86ed51270f4df2f379af5607, mode r4_submit. Archived preflight 32/32 AC, 440.876 ms; official attempt 31/32, 486.12 ms (a04 TLE), official best remains R1 593.36 ms. R5 is opt-in; default R4 unchanged. Research references, not authorization to submit code not written by the student.

## Isolated modes
| Mode | Change |
|---|---|
| r5_phase | Instrumented R4-shaped 128x64 BK64 engine; sampled clock64 stage, fragment, MMA, wait/barrier, store. One thread/CTA per slab launch; diagnostic, not whole-kernel cycle decomposition. |
| r5_alloc_once | Same R4 INT8 engine/precision, one large temporary arena instead of separate A/B/scratch allocations. |
| r5_workspace | Same as alloc_once, retain only arena capacity across calls on same stream; recompute all operands/results. Lazy allocation, release on fallback, stream/mode change, finalize. Single caller with live stream; no concurrent-call support. Small exponent/info buffers still per call. |
| r5_smallwarp | CTA64x64 BK64, 8 warps, 16x32 warp tile, 16 accumulator registers/lane instead of 32; R4 precision unchanged. |
| r5_group | Same smaller warp tile + grouped CTA ordering to test L2 reuse. |
| r5_exact | Original R4 engine; evaluate four dyadic q choices on GPU, per-vector relative L2 <= tol/4 (capped .1), common maximum passing q; reject if none. CRT modulus bound uses min(ceil(log2 K), sum of conservative operand quantized L2 log bounds). Original exact integer reconstruction. |
| r5_digits2/3 | Two/three signed base-128 INT8 planes; 3/6 triangular products using existing compact MMA engine, actual relative L2 guard and omitted-product norm bound, exact INT32 accumulation; separate medium/loose tolerance experiments. |
| r5_native | Direct physical-layout shared loads, native FP16/BF16, CTA32x64; bypass global transpose packing. |

No full FP8 residual GEMM in this round; INT8 digit experiment is the chosen A2/A3 alternative. No combined R5 policy yet: select only measured winners after results. The q/CRT bound and digit guard leave margin but are not a full proof for arbitrary extreme alpha/beta/output values. Workspace budget 3 GiB for CRT arena + planner scratch, plus existing 32 MiB base workspace; validate actual ordinary driver peak. No result cache. No exact-case dispatch.

## Build and test
Use independent copies of official starter, never modify shared course files. Reuse only verified R4 integrated build at 9e38a3f. Acquire existing GPU4 lock. CUDA 13.3.

```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r5 origin/research/r5
cd ~/PP-HW4-r5
module load cuda/13.3
BASE="$HOME/hw4-r4-submit-build"
NEW="$HOME/hw4-r5-build"
# Both directories must already have official starter files.
# BASE must contain the verified separately built R4 executable.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r5_bench.py --self-test
for STAGE in phase stability screen independent profile regression; do
  python3 scripts/r5_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r5/$STAGE" --repeat 5 || break
done
```

Priority if quota tight: phase a17; stability a04/a14; screen CRT and digit variants; independent; profile a14/a17/a04; default regression. Filter with --case/--mode and fresh output dirs. Each screen 1 paired observation, repeat 3 if both AC and >=2% gain. Stability keeps five separate alternating pairs, including transient TLEs. Profile actual intended path only; phase cycles include sampling overhead, issue/stall time and overlap, not exclusive hardware latencies. Profile a14 R4 vs alloc_once vs workspace; compare per-call cudaMallocAsync/free, GPU gap, cold/warm, actual workspace. NCU for smaller warp/group, exact q, digits, native; no replay timings as ordinary performance. Compare CRT engine logical TOPS by actual n and summed kernel duration, not microbenchmark. Record register/spill/active/eligible warp, shared, L2/DRAM, tensor activity. Measure q, moduli, errors, rejection and norm bound. A2/A3 report pack/compute/epilogue and actual path; fallback not a win. a04 stability ordinary timing only; no official full judge by agent. Optional user-run single-case judge -i a04 according to course instructions.

Regression stage verifies default R4-equivalent policy only; it is not a complete R5 integrated test. Do not add selected speedups and call them official score. Report per-category targets, actual local timings, and distance to historical 172.5ms target. Stage raw logs, CSV/JSON, exact source and binary hashes, build logs, Nsys/NCU reports and REPORT.md into results/gpu4-r5. Do not commit driver/header/case copies, binaries or tmp directories. Stop individual candidate on WA/TLE/fallback; retain evidence; quota stop preserves partial outputs; no uncontrolled tuning, no judge, no main merge. Push evidence to research/r5.

Pre-push check: package round-trip matches modular source, R5 inline body matches header, 14 modules, default R4 unchanged. No local CUDA compiler/GPU or runner execution, no verified R5 speed or correctness yet.
