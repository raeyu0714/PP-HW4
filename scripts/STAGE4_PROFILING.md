Use `run_stage4_repeats.py` only after the initial runner has a correct intended-path candidate that beats a correct same-case baseline. Obtain and save a clock/power/temperature snapshot within each allocation (for example, from `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv`) and pass its path with `--clocks`. Repeats are independent paired baseline/candidate trials; separate allocations may be necessary under the five-minute limit.

```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 bash -lc '
  flock ~/hw3-work/coord/nvidia.lock python3 scripts/run_stage4_batch.py --lock-held \\
    --allocation-seconds 300 --margin-seconds 25 --out results/gpu4-stage4
'
```

Use only after the corresponding timing result is AC/TLE and its trace confirms the intended V4 backend. Keep profiler captures separate from timing trials. Run under the same caller-held GPU lock/allocation and respect the allocation's five-minute limit.

```bash
# W4/W5 a16 integer kernel; capture one launch and selected metrics.
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 \
  env PP_GEMM_MODE=v4_int7 ncu --kernel-name 'regex:compact_tiles' \
  --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy \
  --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis \
  --section ComputeWorkloadAnalysis --force-overwrite -o v4_int7_a16 \
  ./hw4a testcases/a16.case

# W1/W2/W3 and batched FP32 rectangular kernels.
# Use kernel regex rectangular_tiles (W1/W2/mixed), simt_fp32 (W3/batch FP32),
# gemv32 (W6), simt_split_tiles (W8), or batched_warp (W9), as appropriate.
```

For end-to-end allocation, synchronization and packing attribution, profile separate Nsys runs. Compare pack_norm with pack_vectors/digit_norms and native transpose/allocation/synchronization. Preserve profiler output and its exact command, compiler/GPU environment, source SHA, clock data, and trace next to workload results. Do not compare profiler-instrumented time to ordinary timing logs.
