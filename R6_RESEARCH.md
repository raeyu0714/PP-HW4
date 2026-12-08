# R6: all-category experiments guided by R5 profiling

Baseline R4 integrated source 9e38a3f9c10d7cec86ed51270f4df2f379af5607 (r4_submit). Local preflight 32/32 AC, 440.876 ms; official R4 attempt 31/32 AC 486.12 ms; formal best R1 593.36 ms. Historical target 172.5 ms. R5 result 64cc7ea: workspace repeated AC and reduced allocation/gaps; small warp/group and digit backends lost. Full R5 regression absent. R6 opt-in, default R4. Student-authored coursework requirement applies.

## Experiments
- A1 r6_native: 64x64 native direct physical layout, contiguous K aligned vector16 copies, coalesced scalar transpose fallback, no full operand pack; compare R5 native a04 and R4.
- A2/A3 r6_digits2/3: same R5 guarded two/three-plane representation and packing; independent triangular terms on large R6 INT8 tile, bounded slab and FP64 reconstruction. Aligned M/N/K only. This isolates engine improvement, not a packing optimization. r6_fp32: alternate FP32 SIMT 64x128 register tile on A3; no FP64 conversion change.
- A4/A5: r6_addr precompute global/shared offsets with full 128x64 tiles; r6_x4 combines two adjacent B fragments in ldmatrix.x4, same MMA count; r6_pipe3 uses 3 shared stages and wait_group1; r6_slab512 increases max output slab from 256 to 512 MiB while retaining 3 GiB arena budget. All use R4 norm planner, CRT and R5 stream-ordered retained capacity. No input/result reuse. Restrict aligned M/N, pad K; unsupported shapes/guards fall back to R4. These modes have not been GPU validated. r5_workspace is the same-precision/engine runtime control; isolate new effects versus this control, not just R4.
- A6 r6_skinny: FP32 GEMV vector4 + four FP64 dependency chains; narrow FP64 BK32 64x16 SIMT. r6_longk: split target256 using existing FP32 long-K backend.
- A7 r6_split: direct low-CTA native split-K target1360/max32, cap by existing 32 MiB scratch; r6_native also tested on irregular native a26. Tiny scalar and strict odd shape retain R4 in keep policy.
- A8 r6_batch: 16x32 warp register tile or FP32 batched SIMT tile. 
- r6_keep: only R5 workspace for R4 eligible large strict FP64 and R5 allocation-free native for moderate both-pack native shapes, otherwise R4. Independent full 32-case ordinary regression. No promotion of untested R6 kernels. Retained arena released before other backend/fallback, stream switch/finalize. Assumes sequential caller and valid stream.

## Run on GPU4
Use separate official starter copies, CUDA13.3, existing GPU lock. Baseline must be the verified R4 integrated binary, not R1. 
```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r6 origin/research/r6
cd ~/PP-HW4-r6
module load cuda/13.3
BASE="$HOME/hw4-r4-submit-build"
NEW="$HOME/hw4-r6-build"
# NEW must already contain an independent official starter copy.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r6_bench.py --self-test
for STAGE in stability screen independent regression profile; do
  python3 scripts/r6_bench.py --stage "$STAGE" \
    --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" \
    --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" \
    --out "$PWD/results/gpu4-r6/$STAGE" --repeat 5 || break
done
```
Each screen one paired observation, three additional if AC and >=2% speed gain. Use --case/--mode filters and unique output directories if quota tight. Prioritize a17 addr/x4/pipe3/slab512 and workspace control, then A2/A3, but cover every category. Individual failures preserve evidence; do not stop other modes or remaining regression cases on a baseline TLE. Regression independently measures r6_keep candidate only, no trace/control gate. It is not a full R6 kernel integration. Independent tests cover aligned M/N with odd K/ld/transpose, wide range, odd native, skinny, split and batch. Capture stability telemetry at 1s cadence within allocation (not proof of exclusive device, monitoring may perturb). 
Profile Nsys + NCU per listed kernel, actual path trace gate, trace TLE diagnostic only. Separate ordinary verdicts and replay status. No report file treated as successful NCU without actual metrics. For a17 same q/moduli and R5 workspace baseline report engine sum, packing, CRT, GPU gap, logical TOPS, registers/spills, occupancy, eligible warps, tensor active, shared load/bank conflicts if available, L2/DRAM. R5 phase cycles are sampled/instrumented and not additive; compare stage/fragment/wait hypotheses against NCU/SASS, do not infer exact time saved. A2/A3 report packing separately from engine and reconstruction. If quota limited save partial results, no unlimited retries. No automatic Judge, no main merge, no kernel changes by agent. Commit evidence results/gpu4-r6/ (REPORT.md, CSV/JSON, raw logs, profiles, source/binary SHA, telemetry) to research/r6. Do not commit course files or binaries.
 
Pre-push: source-level package round trip and inline match; no local nvcc/GPU verification or runner execution. R6 does not implement TMA/warp specialization or full FP8 residual, and has no new confirmed performance score. Precision guards and workspace limits need device testing; no claim of complete correctness.
