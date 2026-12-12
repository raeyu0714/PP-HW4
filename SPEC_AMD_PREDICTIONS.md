# Report 7.2 — pre-measurement predictions (hypotheses)
These are predictions based on the course specification Section 2, not AMD measurements. Review before running. RTX 5090: 1792 GB/s, FP64 1.6 TFLOPS, FP32/TF32 104.8, FP16/BF16 209.5 (FP32 accumulate), FP8 419, INT8 838 TOPS. R9700: 640 GB/s, FP64 approximately 1.5 TFLOPS (third-party estimate per spec), FP32 47.8, FP16/BF16 191, FP8 383, INT8 383 TOPS. Actual instruction availability, tile utilization, conversion, and memory traffic differ.

| Category | Prediction before AMD measurement |
|---|---|
| A1 square low precision | Matrix-core FP16/BF16 remains attractive if native wave32 tile path exists; the stated dense peak ratio is about 0.91. Retune tiles and staging. |
| A2 square loose tolerance | INT8 offers a smaller advantage over FP16 on AMD (2x vs 4x stated peak ratio). Packing and lower bandwidth may favor FP16; preserve the actual data-dependent numerical guard. |
| A3 FP32-level | Multi-product FP16 or integer residue methods may still beat scalar FP32; compare decomposition/packing cost and matrix instruction support. |
| A4 strict FP64 | Native FP64 peak is similar, INT8 peak less than half; CRT advantage should shrink but can remain substantial. Compare actual route and accuracy. |
| A5 strict wide dynamic range | Range-safe scaling/residue work is essential. Lower bandwidth can penalize additional passes; numerical guards cannot be removed. |
| A6 skinny | Compulsory bandwidth peak ratio 640/1792 = 0.357; choose wave32 vector loads/coalescing and sufficient parallelism rather than assuming matrix cores win. |
| A7 irregular | Padding and transpose overhead become relatively more costly; compare native/vector tails with padded matrix paths. |
| A8 batched | Native wave32 matrix tiles and launch fusion may remain beneficial; lower CU count and scratch constraints change dispatch/occupancy. |

Proposed AMD-specific experiment (requires actual HIP implementations): compare a generic HIP port against a separately implemented wave32/coalesced tile or dispatch-threshold variant, at identical input cases and tolerances. Pass the two source directories to the runner. Report the actual code change and measured outcome, not this proposed change as an implementation.
