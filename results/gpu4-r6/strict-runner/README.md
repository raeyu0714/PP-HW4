# Isolated R6 execution-control runner

This copy is outside `pp-hw4-r6-test`; it keeps the original R6 experiment matrix, cases, trace/profile targets and telemetry shell intact. It does not edit CUDA sources or run GPU/SSH work as part of its CPU tests.

## GPU coordinator

```bash
./run_stages.sh OUT_ROOT BASELINE_BINARY CANDIDATE_BINARY CANDIDATE_SOURCE_SHA CASE_DIR LOCKFILE [--case ID ... --mode MODE ...]
```

Stages run serially under one exclusive `flock`; each stage has its own output directory and provenance. Completed stages are skipped. Existing incomplete stage directories are never overwritten. The shared `stopped_modes.json` records per-mode candidate failures and profiler failures; subsequent stages skip those modes. GPU quota messages abort execution while preserving logs and partial outputs.

Candidate timing WA/TLE, failed exit, absent/invalid candidate output, or unexpected dispatch path stops further work for that mode. The pair script stops after candidate timing failure before trace; a baseline TLE is preserved and does not stop the candidate, but it prevents an all-AC paired performance claim. Trace WA/TLE/exit failures also stop that mode. Nsight capture, report, export or analysis failure stops later profiling for that mode. Raw logs and incremental JSON/CSV are preserved.

The `r6_keep` regression lane is deliberately independent of the per-mode stop ledger and selectors: it attempts all 32 cases, retaining each result even if earlier cases time out or fail.

## CPU verification

```bash
python -m py_compile scripts/r6_bench.py scripts/integration_bench.py tests/test_execution_control.py
python scripts/r6_bench.py --self-test
python scripts/integration_bench.py --self-test
python -m unittest discover -s tests -v
bash -n run_stages.sh
```
