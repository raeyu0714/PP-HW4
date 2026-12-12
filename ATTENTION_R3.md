# Attention R3 on GEMM R13

Experimental branch from be85120f. No official submission. The course requires individual authorship. Use these experiments for study and follow the course rules.

## What the latest evidence supports

[R2 evidence](results/gpu4-hw4b-r2/REPORT.md) and [paired rows](results/gpu4-hw4b-r2/case_comparisons.csv) cover 25 complete attention comparisons. Their sums were 47.7675 ms for R1 and 49.2775 ms for R2. The R1 runs of b17 and b22 timed out before R2 ran. The b24 R2 run took 2.864 ms against a 2.600 ms limit. No complete R2 time is available. Reported TLE errors were within tolerance.

R2 b13–b16 alone sum to 31.6495 ms. Those four large workloads must improve substantially to meet a 30 ms full target. R2 b21 and b23 were slower by a combined 2.366 ms with significant variation between trials. Allocation cost and copy stalls are hypotheses to profile.

## Changes and controls

Unset PP_ATTN_MODE selects R3. The R1, R2 and narrow controls are retained. Input-dependent values are never reused.

* r3_alloc uses a 40 MiB scratch allocation in initialization for split partials on the first stream. It retains R1's native micro-query path and FP32 D=128 layout, increases long KV parallelism for few queries, and falls back to stream-ordered temporary storage on a different stream. Assumes serialized host API calls. Initialization and finalization should bracket the whole run.
* r3_pipe also rotates three shared panels for large FP16/BF16 attention. While a warp consumes K, the next K can load alongside the pending V. The CTA waits before reusing a panel. The last V transfer is fully drained. Keep maxima in raw dot units for positive scales, use exp2 after subtracting, and skip output rescaling when no row in a warp needs it.
* r3 adds a three-term TF32 path for FP32 with tolerance at least 1e-4 and Nkv at least 512. QK and PV both use high-high, high-low and low-high, with separate FP32 correction accumulation and FP32 softmax. The device API is in gemm_device.cuh. Test large scores and near ties, especially b20/b27. If the approximation or register pressure is problematic, compare r3_pipe. R13's GEMM dispatch is unchanged.

## GPU4 test

Use a fresh starter copy in COURSE and a GPU allocation. From this branch root run

```bash
set -e
REPO=$PWD
module load cuda/13.3
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn --check
cd "$COURSE"
make -B hw4b
python3 "$REPO/scripts/bench_attention_r3.py" "$HOME/r3-$(date +%s)" --base none
```

The command runs the unset default twice on each of 28 cases. With no --base argument the same script compares R2 and R3 with two trials each in opposite orders. --base r1 selects the older control. --focus runs just 13 priority cases. --candidate r3_pipe or --candidate r3_alloc isolates changes. Each directory contains raw logs, hashes, samples.csv, summary.csv and totals.txt. A failed control does not prevent a complete candidate total. The script exits nonzero if either side is incomplete. Only all-AC full results are compared to the 30 ms sum of medians target. This local metric is independent of the official scoreboard. No judge command is run.

## Local verification limits

scripts/test_attention.py covers 450 numerical model comparisons. scripts/test_attn_warp.py replays 13 single-warp examples with C++20 CPU substitutes for CUDA intrinsics and the TF32 MMA collective. scripts/test_tiles.py checks indices and a model of panel ownership. Clang CUDA parsing used placeholder headers. Synthetic logs verified runner failure handling. These checks cannot establish actual PTX execution, synchronization safety, occupancy, error on course inputs or GPU speed. Check nvcc output, compute-sanitizer and ordinary GPU4 timings before selecting a policy.
