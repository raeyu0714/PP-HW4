# R7 — latency hiding, numerical paths and R6 keep integration

Source baseline: R6 evidence df275589117b14d9305f39a30465b487cc5722be (measured R6 source 27eead2). Reference R4 binary 9e38a3f9c10d7cec86ed51270f4df2f379af5607, mode r4_submit, prior local 440.876 ms (32/32). R6 keep 30/32, a13 and a16 TLE; not a verified score. Historical 172.5 ms target. R7 remains opt-in; default R4. Student-authored course requirement applies.

## Evidence and experiments
R6 a17 Nsys four-call engine means: R5 workspace 54.431 ms / 282.8 logical TOPS; R6 X4 53.639 ms / 287.0 TOPS, with same q46, 14 moduli. NCU replay registers 127->64 and active warps 33.15->65.51%, but eligible 0.271->0.106 and tensor activity ~31.9%; long-scoreboard ratio increased (not a wall-time percentage). Replay workspace WA is instrumentation-specific; do not attribute latency causally from this alone. R6 pipe3 consumed 37.9 KB shared and did not improve GEMM. R7 targets fragment dependency and copy issue, not occupancy alone.

- r7_prefetch: same CTA128x64 / warp32x32 / BK64 / two shared stages, load both B x4 pairs before the MMA sequence. Keep R4 planner, residue pack, CRT and R5 arena.
- r7_producer: same math, 8 compute warps + 2 copy warps (320 threads). Producers issue 12 aligned cp.async16 copies per thread per full stage, consumers compute while next stage loads. CTA barrier remains, double buffer; not a fully decoupled mbarrier pipeline.
- r7_producer_prefetch: combine both changes; compare each independently against R6 X4 on the same new binary, same q/moduli, workspace, allocation behavior.
- r7_fp8_3/4: per-vector exponent scaling, E4M3 high and scaled residual. Three terms H*H, H*L, L*H; fourth adds L*L. Measure normalized vector residual/error on GPU and reject if conservative error estimate (including omitted term and FP32 accumulation margin) exceeds tolerance. Large aligned M/N only, padded K, bounded slab, separate term planes and FP64 epilogue. FP8 is experimental; three products at roughly twice FP16 nominal peak are not guaranteed to beat single FP16 GEMM. No full correctness claim for extreme scaling/alpha/beta.
- r7_mixed64/128: A3 FP16 high+residual three-term compensation, fused 128x32 CTA, 32x16 warp tile, FP64 segment merge at K=64 or128. Existing R1 packing guard; test accuracy, packing cost and actual spills. No new algorithmic reduction of the number of products.
- r7_keep: integration candidate using R6 addr for aligned medium strict FP64 (work >=6e10 FLOPs) and R6 x4 for large (>=3e11), with R5 capacity reuse. R6 native for moderate both-pack or short-K native, other paths retain R4. Does not automatically enable any new R7 engine, FP8 or mixed modes. a16 was not repeat-confirmed; test separately before changing routing. Generic type/tolerance/shape/work thresholds, no public case IDs. A6/A7/A8 otherwise retain R4; split and batch controls are included, no new kernel for these categories this round.

## TMA gate
Standalone research/r7_tma_probe.cu tests a real 2D UINT8 tensor map, 64x64 shared tiles and block barrier completion, byte-for-byte validation against host input. It is not a GEMM kernel, not included in package. Use CUDA Toolkit headers/driver API only. Based on NVIDIA CUDA programming guide 13.2.2 async-copies section (https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/async-copies.html). Compile SM120 and run on GPU4. PASS only establishes copy correctness/support, not speed or successful TMA GEMM integration. If compile/runtime fails preserve diagnostics and continue main tests. No TMA GEMM/async warp-group MMA claimed.

## Run
Independent official starter copies; CUDA13.3, existing GPU4 lock. Build and package:
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r7 origin/research/r7
cd ~/PP-HW4-r7
module load cuda/13.3
BASE="$HOME/hw4-r4-submit-build"
NEW="$HOME/hw4-r7-build"
# BASE verified R4 executable; NEW already has independent official starter files.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r7_bench.py --self-test
mkdir -p results/gpu4-r7
nvcc -O3 -std=c++17 -arch=sm_120 research/r7_tma_probe.cu -lcuda -o /tmp/pp-hw4-r7-tma-probe > results/gpu4-r7/tma-build.log 2>&1 && \
srun --input=none -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 --nodelist=gpu4 /tmp/pp-hw4-r7-tma-probe > results/gpu4-r7/tma-run.log 2>&1
for STAGE in regression stability engine screen independent profile; do
  python3 scripts/r7_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r7/$STAGE" --repeat 3 || break
done
```
Regression independently runs all 32 with r7_keep; not a full new-kernel R7 integration. Stability a04/a13/a16 use --repeat 5 if quota permits, retain ordinary TLE even if trace is diagnostic. Engine stage compares same candidate binary R6 X4 versus three R7 pipelines on a14/a17/a20 in alternating matched pairs; use --repeat 3. Screen uses R4 reference one pair and repeats three only for >=2% win. Individual failed or fallback results are not wins. Keep cases and modes independent; no global stop for control TLE, no automatic promotion. Profile expected actual paths only, compare actual term/moduli count, q, error, workspace and per-call analysis/pack/compute/reconstruction/host gap. NCU replay WA/TLE separate from ordinary; offline export reports, check actual metric rows; if NCU filter misses, record no-kernel status, one bounded retry with exact function name. Capture ptxas register and spill output where possible, SASS instruction counts (ldmatrix, cp.async, mma, barriers), active/eligible warps, scoreboard and tensor activity. Engine TOPS use 2*M*N*K*actual_moduli / sum engine times; FP8 term rate use actual terms, not compare it directly as end-to-end throughput. Keep phase/telemetry scopes distinct.

All scripts and kernels are research candidates. Source package roundtrip and 16 modules checked; no local nvcc, GPU or runner execution. No actual R7 performance claim. No main merge, no full Judge, no agent kernel edits, no indefinite retries. Save raw logs, build/binary SHA, results CSV/JSON, TMA probe output, profiles and REPORT.md in results/gpu4-r7; do not commit official starter/test data or binaries. Push evidence to research/r7.
