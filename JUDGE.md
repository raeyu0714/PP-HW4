# First judge candidate — two-file package

The preflight at commit 3d5f3c8 identified the official runner's two-file restriction: only gemm.cu and gemm_device.cuh are copied. The source package now inlines all nine internal headers in their original declaration order and retains the original device header. Modular development files remain unchanged. The packaged source is a generated snapshot, not a separately maintained kernel. No official headers or judge infrastructure are modified.

## Build the actual two-file submission

```bash
cd ~/PP-HW4
git pull --ff-only origin main
git rev-parse HEAD
python3 scripts/package_hw4a.py --out submission/hw4a --check
python3 scripts/package_hw4a.py --out ~/hw4-exp
python3 scripts/package_hw4a.py --out ~/hw4-exp --check
cd ~/hw4-exp
module load cuda/13.3
make -B hw4a
```

Use the actual user-owned course build directory if different. Do not copy modular sources over the generated files. To reproduce the judge's isolation, use a fresh user-owned copy of the official starter containing only the two generated student implementation files (no extra project headers), then compile with the official Makefile. The generator prints SHA256 checksums. For future modular changes regenerate the snapshot before use; --check detects stale snapshots.

## Bounded preflight

Stage 4: 31/32 AC, 32/32 numerical pass. New default judge policy keeps V4 except for moderate native low-precision dual-pack cases routed to V3. Previous preflight: a04 0.405/3.677/0.404 ms (2 AC, 1 TLE), a08 19.397/39.524/19.074 ms (3 AC). Numerical checks all passed. There is unresolved runtime variability; no kernel or dispatch change in the packaging patch.

```bash
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_MODE PP_GEMM_TRACE=1 ./hw4a testcases/a04.case
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_MODE PP_GEMM_TRACE=1 ./hw4a testcases/a08.case
TRIALS=3 bash ~/PP-HW4/scripts/bench.sh judge testcases/a04.case testcases/a08.case
```

Use the same GPU4 allocation and lock procedure as Stage 4. Expected trace: a04 v3_ptx_async; a08 v4_scaled_budget. Record all runs, including TLE. If isolated compilation and all numerical checks pass, proceed with the first judge attempt even if an isolated timing outlier remains (record it; do not repeatedly run until it disappears). If numerical checks fail, compilation fails, or a04 is consistently slow, stop and report the blocker instead. User requests an initial score rather than another optimization campaign.

## Judge

After confirming the actual official submission command and course authorship/AI-use requirements, run from the packaged course build directory:

```bash
unset PP_GEMM_MODE PP_GEMM_TRACE
hw4a-judge
```

Save actual judge output, score, per-case timings if exposed, source commit and package SHA256 in results/gpu4-judge2. Commit and push results; do not claim score or verdict without official output. No extra kernel tuning in this round. GPU compile, smoke and official submission are still pending as of this packaging-only patch.
