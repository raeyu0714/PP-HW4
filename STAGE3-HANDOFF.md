# GPU4 Stage-3 study handoff

Base: `f7459720b8f9f0153df44ca7dbf4a6aba8b4e939`. Artifacts are preparation only; no GPU4 connection, build, execution, commit, or push was performed. Hermes remains responsible for GPU allocation/build validation and publishing.

## Artifacts
- `ablations-stage3.tsv`: PTX staging on a03/a01/a26; precision, integer-gate/follow-up, regression modes; all 32 auto3 cases.
- `scripts/run_stage3_batch.py`: bounded direct execution inside a caller-held allocation (`--lock-held` mandatory; no `srun`), separated timing/trace logs, persistent index and skips, no overwrite/retry of existing/unknown artifacts, exact PTX path gate, measured AC+intended-path+faster-AC-baseline repeats (trials 2–4).
- `scripts/stage3-diagnostics.sh` and `scripts/stage3-log-status.py`: release NCU captures behind correctness gates, device clock telemetry, optional separate profile executable for clock64 output.
- `scripts/tests/test_run_stage3_batch.py`: CPU-only synthetic safety tests.

## Suggested invocation
From the actual experiment directory on GPU4, with the existing shared GPU lock held for the allocation (do not use nested `srun`):

```bash
python3 -I /path/to/pp-hw4-stage3/scripts/run_stage3_batch.py \
  --phase ptx --config /path/to/pp-hw4-stage3/ablations-stage3.tsv \
  --cases . --out results/gpu4-stage3 --executable ./hw4a \
  --allocation-seconds 300 --margin-seconds 25 --lock-held
```

Then run `--phase precision`, `--phase integer`, `--phase regression`, and `--phase auto3` similarly, in separate allocations; resume uses the same output directory and retains logs. Run auto3 once per manifest case in short allocations; each allocation is bounded and stops before its safety margin, so invoke again to continue unless all entries are complete. For repeats, use one official same-case AC baseline log and specify `--repeat-mode MODE --repeat-case CASE --baseline-log BASELINE`.

For diagnostics in one allocation: `bash /path/to/pp-hw4-stage3/scripts/stage3-diagnostics.sh ./hw4a testcases/a03.case results/gpu4-stage3/ncu`; pass `--profile-exe ./hw4a_profile` only after Hermes has built the separately instrumented executable.

## Checks and limitations
- Stage-3 synthetic tests: 4 passed.
- Existing stage-2 batch/runner tests: 16 passed.
- Python compilation, shell syntax, and `git diff --check`: passed.
- No GPU results exist; no source/compiler evidence was supplied, so no CUDA kernel or threshold was changed.
- Attention for Hermes: the PTX sequence has strict correctness/path gates. Integer candidate expansion must be treated as gated evidence, and the `auto3` exact trace labels are source-derived allowed paths, not proof that all case/precision combinations succeed. The diagnostics helper profiles only after AC; inspect all traces and official driver output before claims.
- Working-tree artifacts remain uncommitted and unpushed as requested.
