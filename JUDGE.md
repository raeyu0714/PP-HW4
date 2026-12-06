# First judge candidate

Stage 4 baseline: 31/32 public AC and all 32 numerical passes. a04 was TLE at 2.270 ms (limit 1 ms); V3 previously measured 0.402 ms. The new default judge policy changes only native low-precision, single-batch, dual-pack moderate-size GEMM (work < 32 GFLOP, tol >= 0.005) to existing auto3; all other cases retain auto4. No case IDs or exact shape matching. The threshold is a provisional workload heuristic, not a measured crossover. No new kernels or relaxed numerical guards. Historical modes remain available explicitly. The candidate is not yet GPU validated.

## Build and smoke test on GPU4
```bash
cd ~/PP-HW4
git pull --ff-only origin main
git rev-parse HEAD
cp gemm.cu gemm*.cuh ~/hw4-exp/
cd ~/hw4-exp
module load cuda/13.3
make -B hw4a

srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_MODE PP_GEMM_TRACE=1 ./hw4a testcases/a04.case
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 -t 00:05:00 env -u PP_GEMM_MODE PP_GEMM_TRACE=1 ./hw4a testcases/a08.case
TRIALS=3 bash ~/PP-HW4/scripts/bench.sh judge testcases/a04.case testcases/a08.case
```

Use the actual Stage 4 build directory and GPU4 allocation/locking procedure. Expected paths: a04 v3_ptx_async, a08 v4_scaled_budget. Confirm numerical pass and runtime independently; prior timing is not a guarantee. Keep traces separate from timing. Run all public cases once if time permits:
```bash
bash ~/PP-HW4/scripts/bench.sh judge testcases/a*.case
```

## Judge
After smoke checks pass and course authorship/AI-use requirements are met, use the official course submission command in the course environment (verify the command and required files against the current spec):
```bash
unset PP_GEMM_MODE PP_GEMM_TRACE
hw4a-judge
```
The unset default is judge. Include all implementation headers required by gemm.cu according to the official packaging rules. Do not assume a local public-case pass proves hidden-case correctness. Save actual judge output, score, per-case timings if available, and exact source SHA in results/gpu4-judge1; commit and push results. If smoke fails or the official command differs, record the error and do not claim submission succeeded. No further tuning in this round.
