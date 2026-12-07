# R2 opt-in benchmark candidates

Frozen R1: official 32/32 AC, 593.36 ms, source 8a8da77959d36420bafc36c6eb4bc2f61d580eb9. R1 detailed profile: 82443328. Main and integration/r1 are not changed. Default PP_GEMM_MODE on R2 is still integration (R1); **R2 is not an automatic judge policy.** Course Section 9 requires student-authored code; these experiments are research references, not an authorized assessed submission.

| Category | Mode | Changes / hypothesis |
|---|---|---|
| A1 | r2_a1 | Mirror 128x64 native tile to 64x128, same 32x32 warp tile, same numerical order; test layout reuse, not a new pipeline |
| A2 | r2_a2 | One pack per operand, two error flags in a single pass; strict Full-K and relaxed segmented checks retain R1 thresholds. a08 target 4 -> 2 pack launches; no saving claimed before measurement |
| A3 | r2_a3 / r2_a3_control | Mixed3 segmented FP16 Tensor Core for FP32 or FP64 storage, 64x64 vs 64x32 CTA; retain per-vector guard and old SEG256. FP32 route is experimental |
| A4/A5 | r2_a4 / r2_a5 | INT8 cp.async double buffer, same digit selection, int32 overflow check and reconstruction as R1. Test P6 too; R1 retained compact P6. P8 uses 32 KiB shared double buffer |
| A6 | r2_a6 / r2_a6_tensor | 16x16 FP64 tile; exploratory use of existing high-precision INT8 stream on narrow N. No new skinny-specific Tensor Core algorithm |
| A7 | r2_a7 / r2_a7_wide | Direct physical-layout shared staging, no native input packing; split-K target 340/680 CTAs, existing FP64 final reduction applies alpha/beta once |
| A8 | r2_a8 | 32-bit register pair loads for aligned contiguous half/BF16 values, scalar fallback for arbitrary layout and tails |

Unimplemented: full Ozaki-II CUDA modular GEMM / GPU CRT reconstruction, FP8 path, dedicated high-precision skinny Tensor Core kernel, fragment prefetch beyond the async INT8 stage. Offline CRT feasibility script measures exact reconstruction of bounded fixed-point vectors; no claim about GPU performance, arbitrary FP64 exponent ranges, or course tolerance guarantees.

## Setup

Use two fresh directories outside the repository, each containing a user-owned copy of official starter (do not modify shared starter). Build from source, not old executables. Example on login node:
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r2 origin/integration/r2
git worktree add --detach ~/PP-HW4-r1-frozen 8a8da77959d36420bafc36c6eb4bc2f61d580eb9
module load cuda/13.3

# Set BASE and NEW to existing separate course starter copies.
BASE="$HOME/hw4-r1-frozen-build"
NEW="$HOME/hw4-r2-build"
cd ~/PP-HW4-r1-frozen
python3 scripts/package_hw4a.py --out "$BASE"
(cd "$BASE" && make -B hw4a)
cd ~/PP-HW4-r2
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r2_bench.py --self-test
python3 scripts/r2_crt_feasibility.py --k 8192 > /tmp/r2-crt-feasibility.json
```

Run with usual GPU4 lock and no simultaneous profiling. Baseline mode is **integration**, not judge (judge mode refers to the older V4 policy).
```bash
python3 scripts/r2_bench.py \
 --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
 --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
 --out "$PWD/results/gpu4-r2" --profile
```

Runner: one ordinary pair per candidate; only >=2% screen improvement with both AC and actual candidate trace triggers 3 new pairs. Every repeat must be AC; median paired ratio <=0.98 for a confirmed candidate. Never discard baseline TLE or count fallback as new implementation. --category A2 --category A4 --category A5 or --case a08 etc bounds the run; fresh output directory each invocation. Quota denial stops. Optional profiling: one NCU winner per category, Nsys for confirmed a08/a14/a17/a20; handles .ncu-rep and .ncu-repz. No NCU replay timings as performance. Full-process Nsys summaries require separating reference/generator/validation, not sum of all GPU activity. The older R1 detailed-profile builder intentionally refuses changed source hashes; it is not an R2 phase instrumenter.

## Report / stop
Record source and binary hashes, compiler flags, ordinary timing, statuses, trace paths, error, workspace, NCU issue/eligible/occupancy/register/spill/long-scoreboard/pipe/shared-memory counters, Nsys pack/GEMM durations/count. Compare to actual matched R1 and scoreboard targets; do not call partial category coverage a full score. Specifically:
- A2 confirm 4 -> 2 pack events/call and identical numerical behavior incl strict rejection/relaxed acceptance; estimate measured savings only.
- A4/A5 compare compact_async8 vs R1 compact_warp8, especially long scoreboard, shared block limit, actual Tensor activity, occupancy, runtime; async copy can lose due to extra shared usage.
- A3 compare 64x32 and 64x64, especially FP32 inputs and segment merge; do not confuse fallback with mixed3.
- A6 record packing cost for existing high-precision stream route; stop if slower. A7 split count/CTA/partial-reduction cost; A8 verify stride, alignment, beta and odd-tail independent inputs.
- CRT: save JSON for k=8192 and 16384, record required moduli, INT32 safety, observed quantization error; no GPU time inference. Real CRT GPU implementation is a future task.
- Independent correctness tests for winning candidates before promotion (transposes, nontrivial ld/strides, alpha/beta incl beta=0 NaN C, odd tails, wide values, cancellation).
- If compile fails, keep error, no kernel modifications by test agent. Stop after specified screens/repeats; no additional tuning or judge. Commit results/analysis to integration/r2 only. Do not commit official driver/header/case contents, executable binaries, or automatically merge main.

Status at push: source package round-trip and anchors checked remotely, no nvcc or GPU validation of R2, no local execution of Python scripts. Treat all new paths as unverified candidates.
