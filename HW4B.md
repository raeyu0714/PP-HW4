# HW4-b R1 — fused attention

Experimental branch based on research/r12 at eed48a62. Section 9 of the course specification requires individual authorship. Use this experiment for study and follow course rules for submitted work.

## Device API

Both drivers use one self-contained gemm_device.cuh. The V3 and R6 modules import the original register types, MMA, ldmatrix and copy primitives from ppg::tile. R12 still uses these functions through the existing names. The attention path calls the same mma_f implementation. The two files emitted for 4a are byte identical to the corresponding files emitted with --with-attn.

Each warp owns 16 queries. In a 16×8 register tile each lane holds two adjacent columns of two rows, eight rows apart. Four lanes cooperate on one row. TensorTile::abt multiplies register Q by staged K transposed. The caller updates each score in place. TensorTile::ab repacks two groups of eight probabilities into an A fragment, loads transposed fragments from row-major V and accumulates into FP32. SimtTile offers the same calls for FP32 data. The two products live in the shared header. The attention source handles softmax, tile traversal, rescaling and split reduction.

| Input | Query rows per block | Keys per step | Arithmetic |
| --- | --- | --- | --- |
| FP16 / BF16, D=64 | 64 or 16 | 64 | native MMA, FP32 accumulators |
| FP16 / BF16, D=128 | 64 or 16 | 32 | native MMA, FP32 accumulators |
| FP32, tol >= 1e-4 | 64 | 32 | SIMT FP32 |
| FP32, tol < 1e-4 | 32 | 16 | SIMT FP64 |

For native types, Q stays in registers and K/V use swizzled shared memory. Async V staging overlaps QK, then next K staging overlaps online softmax and PV. The causal limit is query + Nkv - Nq inclusive. An empty key range contributes zero numerator and denominator with maximum negative infinity. The last block pads unused lanes and masks invalid keys.

When the grid is small, split the keys across up to 128 CTAs per query block. Each split stores only an unnormalized D-vector, maximum and denominator per row. A second kernel reduces them in a common exponential scale. Workspace is stream-ordered, capped at 128 MiB with unsplit fallback. No host GEMM initialization or persistent buffers. Neither scores nor probabilities are written to global memory.

## GPU4 verification

Start at this branch root. Set COURSE to an isolated copy of the course starter with the unmodified drivers, headers, Makefile and cases. Run the tests in a GPU allocation.

```bash
set -e
REPO=$PWD
module load cuda/13.3
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn --check
cd "$COURSE"
make -B hw4a hw4b
python3 "$REPO/scripts/attn_bench.py" "$HOME/hw4b-r1-$(date +%s)" --both
```

Omit --both to test only b01–b28. The runner clears GEMM overrides, saves hashes, raw logs and summary.csv, and fails on unexpected result lines. It assumes the HW4-a RESULT format for both drivers. No automatic judge submission.

## Evidence and risks

* python3 scripts/test_attention.py uses NumPy for 450 mathematical comparisons plus layout checks.
* python3 scripts/test_attn_warp.py uses C++20 threads to replay the actual SIMT and online update code in a single warp, with CPU shuffle substitutes. Four examples reached maximum absolute difference 6.23e-8 versus a double reference. This is separate from the judge's per-column metric.
* scripts/test_r11.py and scripts/test_r12.py passed on the host. Local Clang CUDA syntax checks used placeholder declarations. Official headers, nvcc and GPU execution were unavailable.
* Validate actual half and BF16 rounding, tail masking, synchronizations and register spills on GPU4. The tight FP32 path prioritizes accuracy and may be slow. Tile sizes, split thresholds and precision policy have no GPU timing evidence yet. Test 4a again whenever shared primitives change.
