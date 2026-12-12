# HW4-a R14 performance experiment

The [paired GPU4 records](results/gpu4-hw4b-r2/case_comparisons.csv) give R13 a sum of 198.7935 ms across 32 per-case medians, down from 228.3860 ms on R12. A 150 ms sum requires another 48.7935 ms reduction (24.55%). This metric uses the driver's time_ms field. It excludes build time and process startup.

| Group | R13 ms | Experiment |
| --- | ---: | --- |
| a09–a12 | 62.6025 | Group mixed-precision segments |
| a13–a20 | 84.8275 | Reduce CRT reconstruction cost |
| a22 | 6.1845 | Reuse B for narrow FP64 products |
| Remaining 19 | 45.1790 | Check regressions |

Dispatch uses shape, type, layout, work and tolerance. Case labels only select benchmark inputs. No GPU results are available for R14 yet.

## Changes

- In both large paths, a tiled transpose can turn repeated strided reads of B into contiguous reads. The strict path borrows the raw slab before its first write on the same stream. The mixed path uses extra space only within its 3 GiB arena budget. The additional pass may cost more than it saves.
- Strict FP64 retains the R13 modulus and scaling decisions. A Q24 lower estimate of the CRT quotient leaves at most one correction. Each of up to 16 terms loses less than 251/2^24. The short variant uses three limbs with final carry for the first twelve modulus plans.
- Mixed products retain the 64-element MMA segments. Eight segments share one compensated update. The final partial group flushes at K, and the admission estimate includes seven extra rounded additions. Check register spills and numerical error on GPU4.
- For aligned, non-transposed single FP64 products with 16 columns and long K, each warp computes two rows using a shared B panel and an FP64 warp reduction. The summation order changes.

## Paired GPU4 run

From the repository root in an allocated GPU shell, set COURSE to a disposable course tree with the driver, headers and public cases. The packer replaces student sources in that tree.

```bash
set -e
REPO=$PWD
module load cuda/13.3
python3 scripts/package_hw4a.py --out "${COURSE:?set COURSE first}" --with-attn
python3 scripts/package_hw4a.py --out "$COURSE" --with-attn --check
cd "$COURSE"
make -B hw4a hw4b
python3 "$REPO/scripts/bench_gemm_r14.py" "$HOME/r14-$(date +%s)"
```

Each case runs R13, unset default R14, R14, R13 in one build. An incomplete pair suppresses that mode's total and fails the script. Inspect samples.csv for errors and workspace, summary.csv for ratios, and totals.txt for full-suite sums. For a targeted comparison add --focus and optionally --candidate r14_strict, r14_float or r14_skinny with a fresh output directory. Set PP_GEMM_MODE=r13_keep to restore the old policy outside the script.

Host checks in scripts/test_r11.py and scripts/test_r12.py exercise extracted CRT code. scripts/test_r14.py models indexing and reduction boundaries. These checks cannot validate hardware execution, GPU tolerances or speed. Use this research branch for analysis and follow the course authorship rules.
