# R8 — TMA GEMM and isolated pipeline research

Baseline is the R7 keep policy from source 64cf95dd079787e47143561cfb0f173c6ea6a6bd (evidence dffef894c60b4d0a569ddf95abeb0a0f7681d4ac). R7 local 32/32 AC, 385.868 ms; official best remains R1 593.36 ms. The R7 TMA probe passed on RTX5090 cc12.0 (65,536 bytes, zero mismatch). R7 new producer variants were slower in same-binary matched timing. No R7 Nsys/NCU due partition drain; use R6 X4 counters as prior diagnostics, not as measurements of R8. Default remains R4. All R8 modes opt-in and student-authored course rules still apply.

## Implemented
- r8_tma_linear: strict FP64 CRT, packed INT8 residues, 128x64 CTA, 32x32 warp, K64, two TMA stages, ordinary row-major shared layout.
- r8_tma_sync: same precision/tile with one 64B-swizzled stage, wait before next computation. Control for overlap.
- r8_tma_sw64: same precision/tile with two 64B-swizzled shared buffers. One elected thread issues two tensor copies per stage and registers total transaction bytes; all 256 threads arrive, wait, and synchronize before reusing a slot. No dedicated producer warp and no claim of fully independent consumer scheduling.
- r8_native_linear/sw64: FP16/BF16, same 128x64 CTA and 64-byte K tile (32 input elements). Use existing Native packing where physical layout requires it; direct input pointer otherwise. No new global transpose algorithm.
- r8_scaled_full/seg256: A2 guarded scaled FP16, one product, full or 256-K segmented FP32 accumulation and FP64 sum. Existing dual-guard packing; reject unsuitable tolerance or numerical guard. Not a new lower-multiplication strict A3 algorithm.
- r8_crt_medium: A3 experimental TMA CRT with lower q/moduli according to tolerance; FP32/FP64, 1e-5 <= tol < .001. Previous medium CRT lost to baseline; test rather than assume a win.
- r8_keep: R7 keep plus R7-tested prefetch CRT for eligible aligned small strict workloads (generic shape/work thresholds). Retains workspace across eligible calls; NO untested TMA in keep. Other A6/A7/A8 paths retained from R7; existing split/batch candidates tested as controls.

Strict TMA experiments share R6 planner, packing, CRT reconstruction, 256 MiB slab cap, 3 GiB scratch budget, and R5 arena. M/N must be aligned to tile; CRT K is padded to 64; native/FP16 K divisible by32. Failed descriptor/precision guards fall back to R7 keep. Each operand is recomputed every invocation, never cache results. Tensor maps contain only metadata. CUDA runtime driver-entry lookup avoids requiring a change to the judge link command. CUDA documentation: https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/async-copies.html (TMA descriptor and 64B swizzle mapping). 

## Run
Use CUDA13.3, GPU4 and existing GPU lock. Check sinfo first; if nvidia is inactive/drain/down, stop and preserve evidence. Runner also stops on quota/partition admission errors. Do not repeatedly submit jobs to drained partition.

```bash
cd ~/PP-HW4
git fetch origin
git worktree add --detach ~/PP-HW4-r8 origin/research/r8
cd ~/PP-HW4-r8
module load cuda/13.3
BASE="$HOME/hw4-r7-build"
NEW="$HOME/hw4-r8-build"
# BASE is verified R7 binary at 64cf95d; NEW independent course starter copy.
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out "$NEW"
(cd "$NEW" && make -B hw4a)
python3 scripts/integration_bench.py --self-test
python3 scripts/r8_bench.py --self-test
run_r8() {
  local stage="$1"; shift
  python3 scripts/r8_bench.py --stage "$stage" --baseline "$BASE/hw4a" \
    --candidate "$NEW/hw4a" --candidate-sha "$(git rev-parse HEAD)" \
    --case-dir "$NEW/testcases" --out "$PWD/results/gpu4-r8/$stage$1" "${@:2}"
}
# Unique output directories, independent inputs first; inspect intended path AC.
run_r8 independent ""
# If any new mode fails, exclude it from following launches; preserve raw logs.
run_r8 engine "-a17" --case a17 --repeat 3
run_r8 profile "-a17" --case a17
run_r8 regression ""
run_r8 engine "-a14-a20" --case a14 --case a20 --repeat 3
run_r8 screen ""
run_r8 stability "" --repeat 5
run_r8 profile "-other" --case a13 --case a16 --case a02 --case a04 --case a05 --case a08 --case a09
```

Commands are examples, run after inspecting the independent gate. Filter by --mode and --case, new output paths for reruns. Baseline ordinary screen = R7 keep; same-binary engine control = r6_x4, three alternating pairs each for a14/a17/a20. Keep regression is separate and does not prove new TMA correctness. No automatic promotion. If profile trace rejects a mode, keep evidence and skip profile. Export NCU reports even when replay has workspace WA; distinguish replay verdict from ordinary AC. Verify actual metrics, not file existence. Report actual q/moduli and workspace, per-call pack/planner/engine/reconstruct/gap, effective engine TOPS using actual modulus count, LDSM, bulk-copy and barrier SASS, registers/spills, eligible/active warps, tensor activity, shared-memory bank conflicts and DRAM/L2 metrics where available. Compare linear vs sw64, sync vs double, and R6 X4. For A2 single product and A3 CRT, compare complete packing+compute+epilogue, not just kernel time. R7 missing profiles/independent inputs may be run separately only if capacity permits, using scripts/r7_bench.py and its documented baseline.

No official Judge, no merge, no agent kernel changes, no indefinite tuning. Save results/gpu4-r8/ REPORT.md, case/category CSV, raw logs, build/source/binary hashes, intended-path/fallback evidence, Nsys/NCU/SASS and any scheduler failure. Do not commit official starter/test data or binaries. Push evidence to research/r8.

Validation before push: package reverse expansion and inline body checked, 17 modules; no local nvcc/GPU validation. TMA kernel execution, swizzle mapping on device, accuracy and speed remain unverified. R8 does not include a fully asynchronous producer/consumer ring, WGMMA/tcgen05, TMA-aware residue packing, or a new strict A3 two-product algorithm.
