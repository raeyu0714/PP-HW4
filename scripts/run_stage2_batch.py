#!/usr/bin/env python3
"""Run a stage-2 phase inside one existing five-minute GPU allocation.

No srun is invoked. The caller must acquire and hold the shared nvidia lock
for this allocation; pass --lock-held only while that is true.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage2 as common


def remaining(deadline):
    return max(0.0, deadline - time.monotonic())


def has_artifact(log):
    return any(Path(str(log) + suffix).exists() for suffix in ("", ".started", ".exit"))


def direct_run(row, kind, case, out, executable, deadline, margin, lock_held, trial=1):
    log = out / f"{row['case']}.{row['mode']}.{kind}.{trial}.log"
    if has_artifact(log):
        return "existing", log
    if not lock_held:
        return "platform lock not declared held", None
    out.mkdir(parents=True, exist_ok=True)
    if kind == "trace":
        status, _, _ = common.result(out / f"{row['case']}.{row['mode']}.timing.1.log")
        timing = out / f"{row['case']}.{row['mode']}.timing.1.log"
        text = timing.read_text(errors="replace") if timing.exists() else ""
        if not status or common.TIMEOUT.search(text) or any(x in text.lower() for x in ("segmentation fault", "cuda error", "fatal", "core dumped")):
            return "trace skipped: timing timeout/crash/unknown", None
    budget = int(remaining(deadline) - margin)
    if budget < 1:
        return f"allocation budget exhausted; {remaining(deadline):.1f}s remain", None
    Path(str(log) + ".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
    env = os.environ.copy()
    env["PP_GEMM_MODE"] = row["mode"]
    if kind == "trace":
        env["PP_GEMM_TRACE"] = "1"
    else:
        env.pop("PP_GEMM_TRACE", None)
    with log.open("x") as stream:
        try:
            proc = subprocess.run([str(executable), str(case)], cwd=executable.parent, env=env,
                                  stdout=stream, stderr=subprocess.STDOUT, timeout=budget)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            stream.write(f"\nBATCH_TIMEOUT after {budget}s; allocation safety deadline\n".encode())
    Path(str(log) + ".exit").write_text(f"{rc}\n")
    return ("completed" if common.result(log)[0] else f"exit={rc}; no official RESULT"), log


def repeat_candidates(config):
    return [row for row in load_rows(config)
            if row["mode"] == "auto2" or row["mode"].startswith("v2_")]


def stage1_baseline(path, case):
    if path is None or not path.is_file():
        return "", None
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            case_id = next((row[key] for key in ("case", "case_id", "id") if row.get(key)), "")
            if case_id != case:
                continue
            status = next((row[key].strip().upper() for key in ("status", "result") if row.get(key)), "")
            elapsed = next((row[key] for key in ("time_ms", "time", "runtime_ms", "runtime") if row.get(key)), "")
            try:
                return status, float(elapsed)
            except (TypeError, ValueError):
                return "", None
    return "", None


def repeat_baseline(row, out, stage1_csv):
    auto_log = out / f"{row['case']}.auto.timing.1.log"
    status, case_id, elapsed = common.result(auto_log)
    if case_id == row["case"] and status in {"AC", "TLE"} and elapsed is not None and elapsed > 0:
        return status, elapsed, str(auto_log)
    status, elapsed = stage1_baseline(stage1_csv, row["case"])
    return status, elapsed, str(stage1_csv) if stage1_csv else ""


def run_repeat_batch(config, cases, out, executable, deadline, margin, lock_held, stage1_csv):
    if not lock_held:
        raise ValueError("repeat-batch requires the caller to hold the shared GPU lock")
    candidates = repeat_candidates(config)
    for row in candidates:
        baseline_status, baseline_ms, baseline_source = repeat_baseline(row, out, stage1_csv)
        if baseline_status not in {"AC", "TLE"} or baseline_ms is None or baseline_ms <= 0:
            common.record_skip(out, row, f"repeat excluded: no measurable official AC/TLE baseline ({baseline_source or 'none'})")
            continue
        timing = out / f"{row['case']}.{row['mode']}.timing.1.log"
        trace = out / f"{row['case']}.{row['mode']}.trace.1.log"
        status, case_id, elapsed = common.result(timing)
        path_ok, paths = common.target_ok(row["mode"], trace)
        if case_id != row["case"] or status not in {"AC", "TLE"} or elapsed is None or not path_ok:
            common.record_skip(out, row, "repeat excluded: no matching official AC/TLE result and intended non-fallback trace")
            continue
        if elapsed >= baseline_ms:
            common.record_skip(out, row, f"repeat excluded: {elapsed} ms is not faster than {baseline_ms} ms baseline ({baseline_source})")
            continue
        case = cases / row["path"]
        if not case.is_file():
            common.record_skip(out, row, f"repeat excluded: missing case {case}")
            continue
        row = {**row, "mode":row["mode"]}
        for trial in range(2, 5):
            kind_log = out / f"{row['case']}.{row['mode']}.timing.{trial}.log"
            if has_artifact(kind_log):
                common.record_skip(out, row, f"repeat trial {trial} artifact exists; preserved without retry")
                continue
            status, log = direct_run(row, "timing", case, out, executable, deadline, margin, lock_held, trial)
            if status != "completed":
                common.record_skip(out, row, f"repeat trial {trial}: {status}")
                if "budget exhausted" in status or "no official RESULT" in status:
                    return 0
                continue
            if remaining(deadline) <= margin:
                return 0
    return 0


def load_rows(config):
    with config.open(newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if not rows or not {"category", "mode", "case", "path"}.issubset(rows[0]):
        raise ValueError("invalid ablation TSV")
    return rows


def rows_for_phase(config, phase):
    rows = load_rows(config)
    categories = {"targeted":{"native","scaled","mixed"}, "integer-gate":{"integer"},
                  "integer-followup":{"integer"}, "split":{"split"}, "auto2":{"integrated"}}
    rows = [r for r in rows if r["category"] in categories[phase]]
    if phase == "integer-gate":
        return ([{"category":"integer","mode":"reg","case":"a16","path":"testcases/a16.case"}]
                + [r for r in rows if r["case"] == "a16" and r["mode"] in common.INTEGER])
    if phase == "integer-followup":
        # Preserve reg on each case; test each digit mode small-to-large.
        regs = [{"category":"integer","mode":"reg","case":case,"path":f"testcases/{case}.case"} for case in ("a13","a17")]
        by_mode = [r for mode in ("v2_int6","v2_int7","v2_int8") for case in ("a13","a17")
                   for r in rows if r["mode"] == mode and r["case"] == case]
        return regs + by_mode
    return rows


def run_phase(config, out, cases, executable, phase, deadline, margin, lock_held):
    out.mkdir(parents=True, exist_ok=True)
    order = ("targeted", "integer-gate", "integer-followup", "split", "auto2")
    missing = [p for p in order[:order.index(phase)] if not (out / f"{p}.complete").exists()]
    if missing:
        common.record_skip(out, {"category":phase,"case":"*","mode":"*"}, "strict stage order; missing markers: " + ",".join(missing))
        return 0
    rows = rows_for_phase(config, phase)
    index = out / "index.tsv"
    with index.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("category","mode","case","kind","trial","status","exit_code","log"), delimiter="\t")
        if index.stat().st_size == 0:
            writer.writeheader()
        for row in rows:
            # Evaluate immediately before each integer mode/case. Since ordering is
            # mode-major, a13 timing+trace is complete before its a17 gate.
            if phase == "integer-followup" and row["mode"] in common.INTEGER:
                status, _, _ = common.result(out / f"a16.{row['mode']}.timing.1.log")
                path_ok, _ = common.target_ok(row["mode"], out / f"a16.{row['mode']}.trace.1.log")
                if status != "AC" or not path_ok:
                    common.record_skip(out, row, "requires same-width a16 official AC and intended path")
                    continue
                if row["case"] == "a17":
                    status, _, _ = common.result(out / f"a13.{row['mode']}.timing.1.log")
                    path_ok, _ = common.target_ok(row["mode"], out / f"a13.{row['mode']}.trace.1.log")
                    if status != "AC" or not path_ok:
                        common.record_skip(out, row, "a17 requires same-width a13 official AC and intended path")
                        continue
            case = cases / row["path"]
            if not case.is_file():
                common.record_skip(out, row, f"missing case: {case}")
                continue
            for kind in ("timing", "trace"):
                status, log = direct_run(row, kind, case, out, executable, deadline, margin, lock_held)
                if log is None:
                    common.record_skip(out, row, status)
                    if "budget exhausted" in status:
                        return 0
                    continue
                if status == "existing":
                    old = common.result(log)[0] if kind == "timing" else ""
                    common.record_skip(out, row, f"existing {kind} artifact preserved; status={old or 'unknown'}")
                    continue
                code = Path(str(log) + ".exit").read_text().strip()
                writer.writerow({"category":row["category"],"mode":row["mode"],"case":row["case"],"kind":kind,"trial":1,
                                 "status":common.result(log)[0] if kind == "timing" else status,"exit_code":code,"log":str(log)})
                stream.flush()
                if remaining(deadline) <= margin:
                    common.record_skip(out, row, "paused at allocation safety margin; resume in next allocation")
                    return 0
        (out / f"{phase}.complete").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("targeted","integer-gate","integer-followup","split","auto2"), required=True)
    parser.add_argument("--config", type=Path, default=common.CONFIG)
    parser.add_argument("--cases", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/gpu4-stage2"))
    parser.add_argument("--executable", type=Path, default=Path("hw4a"))
    parser.add_argument("--allocation-seconds", type=int, default=300)
    parser.add_argument("--margin-seconds", type=int, default=25)
    parser.add_argument("--lock-held", action="store_true", help="caller holds shared nvidia lock for allocation")
    parser.add_argument("--stage1-csv", type=Path, help="optional stage-1 CSV baseline fallback")
    parser.add_argument("--repeat-batch", action="store_true", help="run three additional trials for every eligible v2/auto2 candidate")
    args = parser.parse_args()
    if args.allocation_seconds < 1 or not 1 <= args.margin_seconds < args.allocation_seconds:
        parser.error("invalid allocation budget/margin")
    exe = args.executable.resolve()
    if not exe.is_file():
        parser.error(f"executable not found: {exe}")
    try:
        deadline = time.monotonic() + args.allocation_seconds
        if args.repeat_batch:
            return run_repeat_batch(args.config, args.cases, args.out, exe, deadline, args.margin_seconds,
                                   args.lock_held, args.stage1_csv)
        return run_phase(args.config, args.out, args.cases, exe, args.phase, deadline, args.margin_seconds, args.lock_held)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
