# Stage-2 GPU4 runbook

This runner is for Hermes to launch inside the already-built GPU4 experiment directory. It does not build, modify algorithm/source files, transfer credentials, or launch in this workspace. Jobs are one-at-a-time, take the shared `~/hw3-work/coord/nvidia.lock` with an unlimited lock wait, request a five-minute Slurm allocation, and enforce a 270-second process timeout. It writes raw timing/trace logs, `.started`/`.exit` markers and `index.tsv`; existing artifacts are never overwritten or implicitly retried.

From GPU4, set the repo and experiment locations (the experiment directory must contain `./hw4a` and `testcases/`):

```bash
REPO=/path/to/pp-hw4-stage2
EXP=/path/to/hw4-exp
OUT="$EXP/results/gpu4-stage2"
cd "$EXP"
```

Review the plan first; this is dry-run only and does not touch GPUs:

```bash
python3 "$REPO/scripts/run_stage2.py" --phase targeted --cases "$EXP" --out "$OUT"
```

Run targeted native/scaled/mixed correctness and traces, then advance through the subsequent phases in order only after each command reports completion:

```bash
python3 "$REPO/scripts/run_stage2.py" --phase targeted --cases "$EXP" --out "$OUT" --launch
python3 "$REPO/scripts/run_stage2.py" --phase integer-gate --cases "$EXP" --out "$OUT" --launch
python3 "$REPO/scripts/run_stage2.py" --phase integer-followup --cases "$EXP" --out "$OUT" --launch
python3 "$REPO/scripts/run_stage2.py" --phase split --cases "$EXP" --out "$OUT" --launch
python3 "$REPO/scripts/run_stage2.py" --phase auto2 --cases "$EXP" --out "$OUT" --launch
```

Each actual phase completion is marked even when cases have official TLE/WA or are gated; skip reasons are retained in `skipped.tsv`.

`integer-gate` independently runs `reg`, `v2_int6`, `v2_int7`, and `v2_int8` once on a16. No width's failure suppresses another. `integer-followup` always runs reg on a13/a17; an integer width on a13 requires that width's a16 official AC and expected trace path, while a17 additionally requires same-width a13 AC and trace. Gates are per mode and based on official RESULT, not runtime inference. Every completed official RESULT (including WA/TLE) gets a trace unless the timing log clearly indicates timeout or crash. The runner recognizes exact emitted target path labels in `scripts/run_stage2.py`; review that matcher if source path logging changes.

For optional repeats, specify the mode, arbitrary case ID, and a same-case baseline. Prefer `--baseline-log`, which must contain the official matching-case RESULT status and time. Only a mode with its own matching-case AC/TLE official RESULT (numerical pass), intended trace path, and time faster than the baseline qualifies. Eligible modes receive trials 2–4; existing or unknown artifacts are never retried:

```bash
python3 "$REPO/scripts/run_stage2.py" --phase targeted --cases "$EXP" --out "$OUT" --repeats v2_native32 --case a03 --baseline-log "$OUT/a03.auto.timing.1.log" --launch
```

A `--baseline-log` can also point to a preserved stage-1 official log; do not synthesize or mix baselines with non-comparable inputs/settings.

## Single-allocation batch runner

`run_stage2_batch.py` is the future-use path when Hermes has already obtained one five-minute GPU allocation. It does not invoke `srun`; the caller must hold the platform lock continuously (take `flock` before allocation submission and release it after batch exit). From the GPU experiment directory, run one phase per allocation:

```bash
python3 "$REPO/scripts/run_stage2_batch.py" --phase targeted --cases "$EXP" --out "$OUT" --executable "$EXP/hw4a" --allocation-seconds 300 --margin-seconds 25 --lock-held
```

For each subsequent allocation, rerun the batch command with the next phase in strict order: `integer-gate`, `integer-followup`, `split`, `auto2`. Reuse the exact same OUT path. Existing log, `.started`, and `.exit` evidence is preserved and never retried. Incomplete phases have no completion marker, so the next allocation resumes without replaying known jobs. Timing and trace remain separate; each invocation's child timeout is capped by remaining allocation budget. Integer-followup evaluates a13 then gates a17 per digit width on that width's a16 and a13 AC plus intended trace. This standalone runner is not the active frozen GPU4 process; Hermes can choose whether to use it after the current run ends.

## Repeat batch

After the initial stage-2 measurements and traces are complete, `--repeat-batch` selects every configured `v2_*` and `auto2` row. Before selecting a candidate it requires the matching case's official AC/TLE result, intended actual trace (excluding fallback; `v2_splitmixed` requires `split > 1`), and a positive runtime strictly faster than the baseline. It uses that case's stage-2 `auto` timing RESULT when valid; otherwise it looks up the case in the supplied stage-1 CSV. Missing/non-measurable or WA baselines exclude the case. Each eligible mode/case gets independent timing trials 2–4, with the same persistent log/marker naming as stage-2 and no trace rerun. Existing logs or markers are never overwritten/retried; timeout/crash stops further trials for that candidate. If the 5-minute allocation ends, rerun the same command with the same OUT path; known trials are skipped and remaining trials proceed.

```bash
# From GPU4, while the caller holds ~/hw3-work/coord/nvidia.lock
python3 "$REPO/scripts/run_stage2_batch.py" \\
  --repeat-batch --config "$REPO/ablations-stage2.tsv" \\
  --cases "$EXP" --out "$EXP/results/measurements" \\
  --executable "$EXP/hw4a" \\
  --stage1-csv /var/lib/hermes-native/pp-hw4-stage1/results/gpu4-stage1/auto/summary.csv \\
  --allocation-seconds 300 --margin-seconds 25 --lock-held
```

The existing results directory is used as the baseline/evidence store; the initial run logs must follow `{case}.{mode}.timing.1.log` and `{case}.{mode}.trace.1.log`. Tests use synthetic fixtures only; no GPU is needed locally.

