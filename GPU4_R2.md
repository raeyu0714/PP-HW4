# Attention R2 and GEMM R13

This branch is a performance experiment based on 37835141. The previous policies remain selectable with PP_ATTN_MODE=r1 and PP_GEMM_MODE=r12_keep. Unset variables select R2 and R13. See the course's individual authorship rule before preparing any submission.

## Measured inputs to this experiment

* [R1 attention](results/gpu4-hw4b-r1/REPORT.md) has 28 local AC results from one invocation each. The sum of case medians is 50.308 ms. b13–b16 contribute 32.831 ms (65.26%). b13 and b15 alone contribute 23.780 ms. b03 reported 32 MiB workspace and high timing variation. Allocation cost is a hypothesis pending profiling.
* [R12 experiment](https://github.com/raeyu0714/PP-HW4/blob/3dda4cddd15d3e6e1b34706dec283fe2857db671/results/gpu4-r12/REPORT.md) covers all 32 cases with two pairs each. The median sum is 228.694 ms. a09–a12 contribute 64.2095 ms and a13–a20 contribute 112.7645 ms. With other cases held fixed, reaching a 150 ms sum requires those two groups to drop from 176.974 to 98.280 ms, about 44.5%. A single tile change may fall well short of that.
* [R12 official scoreboard](https://github.com/raeyu0714/PP-HW4/blob/3dda4cddd15d3e6e1b34706dec283fe2857db671/results/gpu4-r12-judge/README.md) records 32 AC and 225.54. Use the same measurement protocol for comparisons.

## Changes and risks

R2 uses x4 matrix loads for adjacent K/V fragments, amortizes the denominator reduction over each key range, and bypasses per-element masking when an entire tile is visible. The causal grid runs in reverse query order within each batch. The D=128 native path tries 64 keys per tile for long sequences. D=64 can share KV across eight warps when enough blocks are available. PP_ATTN_MODE=narrow keeps the new math and loads with the old native tile sizes. FP32 SIMT now caches Q in shared memory for tolerances at least 1e-4. Tighter FP32 requests keep the R1 double path. Short KV workloads with at least 32 active CTAs skip split temporaries. Check occupancy, spills and rounding changes in long sequences.

R13 widens strict CRT tiles from 128x64 to 128x128 and mixed tiles from 128x32 to 128x64. For full tiles, operand bytes staged per output per K step fall by one third and 40%, respectively. These are logical tile counts. They do not predict elapsed time. CRT uses paired partial stores and a larger slab under the original 3 GiB arena budget. Moderate aligned FP64 workloads can use radius packing as well. Segment length, compensation, rounding checks and CRT capacity guards remain intact. Check register pressure and active blocks per SM, especially with 64 KiB dynamic shared memory. PP_GEMM_MODE=r13_strict and r13_float isolate the two changes. Rejected layouts and guards fall through to existing policies.

## GPU4

Run in a GPU allocation from this branch with COURSE set to a fresh, isolated starter copy. Use a new directory per measurement.

```bash
set -e
REPO=$PWD
module load cuda/13.3
python3 scripts/package_hw4a.py --with-attn --out "$COURSE"
python3 scripts/package_hw4a.py --with-attn --out "$COURSE" --check
cd "$COURSE"
make -B hw4a hw4b
python3 "$REPO/scripts/paired_gpu4.py" "$HOME/r2-focus"
python3 "$REPO/scripts/paired_gpu4.py" "$HOME/r2-all" --suite both
```

The focus stage tests 9 attention and 11 GEMM cases. The full stage covers all public cases. Each stage runs two pairs per case in opposite orders, preserves raw logs and omits failed totals. Use --suite b or --suite a for independent runs. Use --attention narrow or --gemm r13_strict / r13_float to investigate regressions. For a separate GEMM path check run e.g. `PP_GEMM_TRACE=1 ./hw4a testcases/a14.case`. A policy can fall back. Inspect the trace before attributing a speedup to a particular kernel. No automatic judge invocation.

## Host verification

Run scripts/test_tiles.py, scripts/test_attention.py, scripts/test_attn_warp.py, scripts/test_r11.py and scripts/test_r12.py with Python 3, NumPy and g++ with C++20 support. Tests exercise addressing, math, CPU replay of a single SIMT warp and CRT arithmetic. A local Clang CUDA syntax check used placeholder API declarations. Synthetic logs tested the comparison script. No GPU compilation, GPU correctness or candidate timing has been observed here.
