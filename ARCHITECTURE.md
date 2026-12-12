# GEMM R15 and attention R4

Research branch based on f5cd69c. These defaults are candidates for paired measurement. They have no GPU4 timings yet. Use for study and follow course authorship rules.

## Evidence and targets

The latest run summary supplied by the author reports the following sums of per-case medians. Each case ran twice with AC both times. The raw data for that run was unavailable on the base branch.

| Policy | Coverage | Sum (ms) | Comparison |
| --- | --- | ---: | --- |
| GEMM R13 | 32/32 | 198.4475 | Same binary as R14 |
| GEMM R14 | 32/32 | 200.0075 | 0.79% slower overall, a22 improved, a27 variable |
| Attention R3 | 28/28 | 41.2645 | Candidate only |

A 150 ms GEMM sum needs 48.4475 ms less time than R13. A 30 ms attention sum needs 11.2645 ms less than R3. Treat both as local benchmark goals. The [older paired breakdown](results/gpu4-hw4b-r2/case_comparisons.csv) puts 147.43 ms in a09–a20 on R13 and 31.6495 ms in b13–b16 on R2. The latter is only a reason to prioritize long attention workloads. The new paired runs must establish their current costs.

## GEMM

R15 uses R13 packing without R14's extra global transpose. It keeps R14's narrow FP64 kernel. For large aligned products, groups of up to eight adjacent row tiles visit each B tile together to improve L2 reuse. Dispatch depends only on problem descriptors and runtime guards.

- Strict path. The INT8 MMA still produces exact signed 32-bit dots. The producing CTA immediately reduces each dot modulo its plane's prime and writes adjacent residues as a packed pair. The bias is a multiple of the prime, larger than every possible negative dot magnitude. Multiplying by the floor reciprocal leaves at most one correction. Reconstruction takes unsigned residues and uses the same centered CRT interval and scales. For 8192 by 8192 outputs and 12 moduli the intermediate payload drops from 3072 to 768 MiB per direction. This is a logical traffic count, excluding packing and cache effects. The 768 MiB slab can hold the entire product in this example. Extra integer operations may offset bandwidth gains.
- Mixed path. Separate the dominant product's 64-element reduction from the smaller cross products' 512-element reduction. Carry the outer sum's rounding residual into the following local sum. The admission estimate charges for the longer cross chain and local additions. This changes rounding order and requires real error tests. Inspect ptxas register counts and spills.
- Set PP_GEMM_MODE to r13_keep, r14_keep or r15_keep to compare policies. r15_strict and r15_float isolate their respective changes with R13 fallback. r14_skinny isolates the narrow path.

## Attention

R4 uses two TMA buffers. One thread issues transfers for both K and V while eight warps process 128 queries. One CTA rendezvous publishes the newly completed pair and retires the old pair per iteration. Each depth stripe contains 64 columns in a 128-byte swizzle. With D=128 the new layout doubles the query rows per KV load versus R3. It also increases shared memory per CTA, so reduced occupancy is a risk. Fully masked warps skip computation while still participating in every CTA rendezvous.

Only positive-scale FP16/BF16 with whole tiles, at least 2048 KV rows and enough query blocks use this path. Map or launch-attribute setup failure returns to the R3 path before any output write. FP32, split KV and tails retain R3. PP_ATTN_MODE=r3 selects the control.

## Reproduce on GPU4

From this branch root in an allocation, set COURSE to a disposable starter copy with original testcases and headers. The packer replaces the student sources there.

```bash
set -e
REPO=$PWD
module load cuda/13.3
python3 scripts/package_hw4a.py --out "${COURSE:?set COURSE first}" --with-attn
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn --check
cd "$COURSE"
make -B hw4a hw4b
OUT="$HOME/arch-$(date +%s)"
python3 "$REPO/scripts/paired_gpu4.py" "$OUT" --arch --suite both
```

Use --suite focus for a shorter diagnostic, or --suite a or b to measure one full program. Each case alternates baseline-first and candidate-first for six runs per policy. The candidate uses unset modes. An even --trials value overrides the count. Inspect summary.csv for ratios, median absolute deviations and actual paths, samples.csv for individual records, and sha256.txt for reproducibility. Additional trace launches on selected shapes are excluded from timing. Trace discrepancies give a nonzero exit even if timings are complete. A failed timing suppresses the affected suite total. Save stdout with the evidence.

The two earlier single-program scripts now set the historical mode explicitly to avoid mislabeling new defaults. Local host checks are scripts/test_r11.py, test_r12.py, test_r14.py, test_arch.py, test_tiles.py, test_attention.py and test_attn_warp.py. They cover arithmetic, indexing, and software models. GPU synchronization, CUDA build compatibility, runtime error tolerances and performance remain unverified.
