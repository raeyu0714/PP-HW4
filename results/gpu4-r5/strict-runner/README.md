# Isolated R5 fail-fast runner

This copy deliberately lives outside `pp-hw4-r5-test`; no source/kernel files or judge scripts are changed.

## Run (GPU/SSH not invoked by local synthetic tests)

```bash
cd /var/lib/hermes-native/pp-hw4-r5-runner
./run_stages.sh \
  /absolute/path/to/output-root \
  /absolute/path/to/baseline-binary \
  /absolute/path/to/candidate-binary \
  CANDIDATE_SOURCE_SHA \
  /absolute/path/to/cases \
  /absolute/path/to/shared-r5.lock \
  --mode r5_workspace
```

The coordinator holds one exclusive `flock` across stages stability, screen, independent, profile. It invokes stage runs sequentially. Five stability trials are requested (`--repeat 5`); first candidate stop halts remaining trials. A persistent `stopped_modes.json` records per-mode failures and quota interruption. Do not delete it to resume: a stopped mode is intentionally ineligible. Completed stages have `stage_complete.json`; rerunning skips them, while incomplete evidence is never overwritten. To resume an incomplete stage, preserve or move its evidence aside explicitly, then invoke a new coordinator/output-root with the same stop ledger using direct runner commands if needed.

Each output stage contains raw per-pair logs, parsed `pairs.json`, and provenance. Candidate timing WA/TLE/exit failure or expected-path fallback stops before candidate trace in that pair. Trace WA/TLE/exit failure also aborts the pair. Later stages/cases for a stopped mode are skipped globally. Existing result parser format remains intact, with trace status/exit also preserved as fields.

## CPU-only verification

```bash
cd /var/lib/hermes-native/pp-hw4-r5-runner
python3 -m py_compile scripts/r5_bench.py scripts/integration_bench.py tests/test_failfast.py
python3 scripts/r5_bench.py --self-test
python3 scripts/integration_bench.py --self-test
python3 tests/test_failfast.py
bash -n run_stages.sh
```
