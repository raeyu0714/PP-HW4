# R8.1: SW64 correction and safe integration candidate

Parent R8 evidence d6aa0fd. Tested R8 source edbcfcf; R8 keep 347.829 ms, 32/32 AC (no TMA); TMA linear a14/a17/a20 median 44.684/44.868/22.683 ms in nine valid matched trials. Five SW64 modes WA. R8 a17 Nsys engine 38.209 ms vs X4 53.242 ms, equivalent residue throughput 402.9 vs 289.1 TOPS. No full integrated R8.1 result yet.

## Mapping hypothesis
PTX ISA tensor swizzle table describes eight 16-byte chunks per physical 128-byte line; SW64 repeats over 512 bytes. With 64-byte logical rows the XOR phase advances every TWO rows, not every row. Old r&3 is replaced by ((base+r*64)>>7)&3. All actual production slot bases are 512B-aligned. Source references: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-swizzling-modes and https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/04-special-topics/async-copies.html. Formula bijection checked in host-side arithmetic only; device mapping must pass standalone probe. Do not assume correctness from the formula alone.
- research/r81_layout_probe.cu verifies actual 2D TMA bytes for linear, SW64 at offsets 0/128/256/384, logs corrected/old error counts and raw prefix on failure. No GEMM and not submitted.
- Original linear kernel and R8 keep remain unchanged. r81_keep promotes only large strict aligned FP64 CRT (same eligibility as original large CRT, work>=3e11, K>=4096), uses linear TMA, falls back to r8_keep if rejected. No corrected swizzle automatically enabled.
- r81_sync_linear isolates single vs double buffer without swizzle. r81_medium_linear, r81_scaled_full_linear and r81_scaled_seg_linear isolate precision from layout. Existing r8_* swizzle names now use corrected mapping. Preserve prior evidence under results/gpu4-r8.
- Default unset mode remains R4. No new tile sizes or triple buffer, deliberately fix correctness before more optimization.

## Agent workflow
Build independent official starter copy, CUDA13.3 GPU4; existing lock; stop if partition drain. Verify old baseline binary from edbcfcf (mode r8_keep, expected prior hash caf9702ddb8b3741e0d11ea4e6e57625e737c95db8127bd054e6d9b83f69285c). Compile packaged R8.1, package --check and runner self-tests. Compile and run standalone probe first:
```bash
nvcc -O3 -std=c++17 -arch=sm_120 research/r81_layout_probe.cu -lcuda -o /tmp/pp-r81-layout
srun --input=none -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 --nodelist=gpu4 /tmp/pp-r81-layout
```
If SW64 probe fails, skip SW64 experiments, preserve dumps, continue linear controls and r81_keep. Test independent stage for each intended path (12 tests); do not promote fallback. Then regression r81_keep 32 cases, engine same-binary linear double vs linear sync / fixed sw64 sync / fixed sw64 double, a14/a17/a20 three alternating pairs, only passed variants. Profile a17 immediately; screen all valid A1–A8 candidates, scaled full (previously untested), A2/A3 linear vs sw64, and stability. Use --case / --mode filters, fresh output dirs and existing runner CLI:
```bash
python3 scripts/r81_bench.py --stage independent --baseline "$BASE/hw4a" --candidate "$NEW/hw4a" --candidate-sha "$(git rev-parse HEAD)" --case-dir "$NEW/testcases" --out "$PWD/results/gpu4-r81/independent"
```
Set BASE and NEW to actual separate build directories. Repeat for regression/engine/profile/screen/stability. Record actual path, q/moduli, error, workspace, paired medians, Nsys call-level timings, NCU active/eligible warps, bank conflicts if available, tensor active and SASS. NCU replay WA separate. Report category totals only for complete AC. Prior 306 ms integration estimate is not a result. Save evidence under results/gpu4-r81; no main merge, judge, uncontrolled tuning, or agent edits; push results to research/r8.1. Student-authored coursework rules apply.

Pre-push checks: source/package reverse expansion and address permutation only; no NVCC or GPU execution in author environment. 
