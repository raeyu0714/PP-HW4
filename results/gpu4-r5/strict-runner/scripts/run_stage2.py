#!/usr/bin/env python3
"""Staged GPU4 ablations; dry-run unless --launch is supplied."""
import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ablations-stage2.tsv"
INTEGER = {"v2_int6", "v2_int7", "v2_int8"}
# Exact trace labels emitted by this source revision; mode names are not proof.
TARGETS = {
    "v2_native32": {"v2_native32"}, "v2_native64": {"v2_native64"},
    "v2_fp32": {"v2_fp32"}, "v2_scaled32": {"v2_scaled32"},
    "v2_scaled": {"v2_scaled_half"}, "v2_mixed3_full": {"v2_mixed3_full"},
    "v2_mixed3": {"v2_mixed3"}, "v2_mixed4": {"v2_mixed4"},
    "v2_int6": {"v2_int8_6"}, "v2_int7": {"v2_int8_7"}, "v2_int8": {"v2_int8_8"},
    "v2_split32": {"v2_tiled_split_fp32"}, "v2_split64": {"v2_tiled_split_fp64"},
    "v2_splitmixed": {"v2_mixed3"}, "auto2": {
        "v2_native32", "v2_native64", "v2_scaled_half", "v2_mixed3", "v2_mixed4",
        "v2_int8_8", "v2_tiled_split_fp32", "v2_tiled_split_fp64", "v2_fp32",
        "skinny_cols_fp64", "skinny_dot_fp64",
    },
}
RESULT = re.compile(r"^RESULT\s+(.+)$", re.M)
PATH = re.compile(r"^PP_GEMM path=([^\s]+)", re.M)
TIMEOUT = re.compile(r"TIMEOUT|timed out|TIME LIMIT|DUE TO TIME LIMIT|exit code 124|signal 9", re.I)


def result(path):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return "", "", None
    match = RESULT.search(text)
    if not match:
        return "", "", None
    fields = dict(part.split("=", 1) for part in match.group(1).split() if "=" in part)
    try:
        elapsed = float(fields["time_ms"])
    except (KeyError, ValueError):
        elapsed = None
    return fields.get("status", ""), fields.get("case", ""), elapsed


def trace_records(path):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return []
    return [(match.group(1), int(match.group(2) or 1)) for match in re.finditer(r"^PP_GEMM path=([^\s]+)(?:\s+split=(\d+))?", text, re.M)]


def trace_paths(path):
    return {label for label, _ in trace_records(path)}


def repeat_eligible(row, out, baseline_status, baseline_ms):
    status, case, elapsed = result(out / f"{row['case']}.{row['mode']}.timing.1.log")
    trace = out / f"{row['case']}.{row['mode']}.trace.1.log"
    intended, _ = target_ok(row["mode"], trace)
    return baseline_status in {"AC", "TLE"} and status in {"AC", "TLE"} and case == row["case"] and elapsed is not None and elapsed < baseline_ms and intended


def baseline_result(path, case):
    status, observed_case, elapsed = result(path)
    if observed_case != case:
        return "", None
    return status, elapsed


def record_skip(out, row, reason):
    file = out / "skipped.tsv"
    new = not file.exists()
    with file.open("a", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        if new:
            writer.writerow(("time", "phase", "case", "mode", "reason"))
        writer.writerow((time.strftime("%Y-%m-%dT%H:%M:%S%z"), row.get("category", ""), row.get("case", ""), row.get("mode", ""), reason))


def target_ok(mode, trace_file):
    expected = TARGETS.get(mode)
    records = trace_records(trace_file)
    paths = {label for label, _ in records}
    ok = bool(expected and paths and paths <= expected and paths & expected)
    if mode == "v2_splitmixed":
        ok = ok and bool(records) and all(split > 1 for _, split in records)
    return ok, paths


def execute(row, kind, case, out, lock, timeout, launch, trial=1):
    log = out / f"{row['case']}.{row['mode']}.{kind}.{trial}.log"
    if any(Path(str(log) + suffix).exists() for suffix in ("", ".started", ".exit")):
        return "existing", log
    if kind == "trace":
        status, _, _ = result(out / f"{row['case']}.{row['mode']}.timing.1.log")
        timing_path = out / f"{row['case']}.{row['mode']}.timing.1.log"
        try:
            timing_text = timing_path.read_text(errors="replace")
        except OSError:
            timing_text = ""
        if not status or TIMEOUT.search(timing_text) or re.search(r"segmentation fault|cuda error|fatal|core dumped", timing_text, re.I):
            return "no trace: timing timed out, crashed, or lacks official RESULT", None
    Path(str(log) + ".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))

    env = os.environ.copy()
    env["PP_GEMM_MODE"] = row["mode"]
    if kind == "trace":
        env["PP_GEMM_TRACE"] = "1"
    else:
        env.pop("PP_GEMM_TRACE", None)
    command = ["flock", lock, "srun", "-p", "nvidia", "-N1", "-n1", "--gres=gpu:nvidia:1", "-t", "00:05:00", "timeout", str(timeout), "./hw4a", str(case)]
    print(f"{'DRY RUN ' if not launch else ''}{' '.join(map(shlex.quote, command))} > {log} 2>&1", file=sys.stderr)
    if not launch:
        Path(str(log) + ".started").unlink()
        return "planned", log
    with log.open("x") as target:
        proc = subprocess.run(command, env=env, stdout=target, stderr=subprocess.STDOUT)
    Path(str(log) + ".exit").write_text(f"{proc.returncode}\n")
    return ("completed" if result(log)[0] else f"exit={proc.returncode}, no official RESULT"), log


def run(config, out, case_root, lock, timeout, launch, phase):
    with config.open(newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if not rows or not {"category", "mode", "case", "path"}.issubset(rows[0]):
        raise ValueError("invalid ablation TSV")
    out.mkdir(parents=True, exist_ok=True)
    phases = {"targeted": {"native", "scaled", "mixed"}, "integer-gate": {"integer"}, "integer-followup": {"integer"}, "split": {"split"}, "auto2": {"integrated"}, "all": set()}
    if phase == "all":
        raise ValueError("use explicit phases in strict order; 'all' is disabled")
    rows = [r for r in rows if r["category"] in phases[phase]]
    if phase == "integer-gate":
        rows = [{"category":"integer", "mode":"reg", "case":"a16", "path":"testcases/a16.case"}] + [r for r in rows if r["case"] == "a16" and r["mode"] in INTEGER]
    if phase == "integer-followup":
        rows = [{"category":"integer", "mode":"reg", "case":cid, "path":f"testcases/{cid}.case"} for cid in ("a13", "a17")] + [r for r in rows if r["case"] in {"a13", "a17"} and r["mode"] in INTEGER]
    if phase == "integer-gate" and not (out / "targeted.complete").exists():
        record_skip(out, {"category":phase,"case":"a16","mode":"reg/int6/int7/int8"}, "strict order: targeted phase has not completed")
        return 0
    if phase == "integer-followup" and not (out / "integer-gate.complete").exists():
        record_skip(out, {"category":phase,"case":"a13/a17","mode":"integer"}, "strict order: integer-gate phase has not completed")
        return 0
    if phase == "split" and not (out / "integer-followup.complete").exists():
        record_skip(out, {"category":phase,"case":"a24","mode":"split"}, "strict order: integer-followup phase has not completed")
        return 0
    if phase != "targeted":
        expected_prior = {"integer-gate":"targeted", "integer-followup":"integer-gate", "split":"integer-followup", "auto2":"split"}[phase]
        if not (out / f"{expected_prior}.complete").exists():
            record_skip(out, {"category":phase,"case":"*","mode":"*"}, f"strict order: {expected_prior} phase has not completed")
            return 0
    if phase == "auto2" and not (out / "split.complete").exists():
        record_skip(out, {"category":phase,"case":"*","mode":"auto2"}, "strict order: split phase has not completed")
        return 0
    index = out / "index.tsv"
    with index.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category","mode","case","kind","trial","status","exit_code","log"], delimiter="\t")
        if index.stat().st_size == 0:
            writer.writeheader()
        for row in rows:
            if phase == "integer-followup" and row["mode"] in INTEGER:
                gate_status = result(out / f"a16.{row['mode']}.timing.1.log")[0]
                gate_path, _ = target_ok(row["mode"], out / f"a16.{row['mode']}.trace.1.log")
                if gate_status != "AC" or not gate_path:
                    record_skip(out, row, "requires same-width a16 official AC and intended kernel trace")
                    continue
                if row["case"] == "a17":
                    a13_status = result(out / f"a13.{row['mode']}.timing.1.log")[0]
                    a13_path, _ = target_ok(row["mode"], out / f"a13.{row['mode']}.trace.1.log")
                    if a13_status != "AC" or not a13_path:
                        record_skip(out, row, "a17 requires same-width a13 official AC and intended kernel")
                        continue
            case = case_root / row["path"]
            if not case.is_file():
                record_skip(out, row, f"missing case: {case}")
                continue
            for kind in ("timing", "trace"):
                status, log = execute(row, kind, case, out, lock, timeout, launch)
                if log is None:
                    record_skip(out, row, status)
                    continue
                if status == "existing":
                    old_status, _, _ = result(log) if kind == "timing" else ("", "", None)
                    record_skip(out, row, f"existing {kind} artifact retained; status={old_status or 'unknown'}")
                    if kind == "timing" and phase == "integer-gate" and row["mode"] in INTEGER and not old_status:
                        record_skip(out, row, "integer width status unknown; no retry")
                elif launch:
                    actual_status = result(log)[0] if kind == "timing" else ""
                    code = Path(str(log) + ".exit").read_text().strip() if Path(str(log) + ".exit").exists() else ""
                    writer.writerow({"category":row["category"],"mode":row["mode"],"case":row["case"],"kind":kind,"trial":1,"status":actual_status or status,"exit_code":code,"log":str(log)})
                    stream.flush()
                    # Official RESULT includes AC, WA, RE, TLE: trace them all.
                    pass
            if phase == "integer-followup" and row["mode"] in INTEGER and row["case"] == "a13":
                if launch and (result(out / f"a13.{row['mode']}.timing.1.log")[0] != "AC" or not target_ok(row["mode"], out / f"a13.{row['mode']}.trace.1.log")[0]):
                    record_skip(out, {**row,"case":"a17"}, "a17 requires same-width a13 AC and intended kernel")
    if launch:
        marker = out / f"{phase}.complete"
        marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--cases", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("results/gpu4-stage2"))
    p.add_argument("--lock", default="~/hw3-work/coord/nvidia.lock")
    p.add_argument("--timeout", type=int, default=270)
    p.add_argument("--repeats", metavar="MODE", help="run three additional timing trials for an eligible mode")
    p.add_argument("--case", help="case ID for repeats, for example a03")
    p.add_argument("--baseline-log", type=Path, help="official same-case baseline log (status and time_ms are validated)")
    p.add_argument("--baseline-ms", type=float, help="same-case comparable auto/official baseline time; requires --baseline-status")
    p.add_argument("--baseline-status", choices=("AC", "TLE"), help="official same-case baseline status")
    p.add_argument("--phase", choices=("targeted","integer-gate","integer-followup","split","auto2"), required=False)
    p.add_argument("--launch", action="store_true")
    args = p.parse_args()
    if not 1 <= args.timeout <= 270:
        p.error("timeout must be 1..270 seconds")
    try:
        if args.repeats:
            if not args.case or (args.baseline_log is None and (args.baseline_ms is None or args.baseline_status is None)):
                p.error("--repeats requires --case and either --baseline-log or both --baseline-ms/--baseline-status")
            row = {"case": args.case, "mode": args.repeats}
            baseline_status, baseline_ms = baseline_result(args.baseline_log, args.case) if args.baseline_log else (args.baseline_status, args.baseline_ms)
            if baseline_status not in {"AC", "TLE"} or baseline_ms is None or baseline_ms <= 0:
                record_skip(args.out, row, "baseline lacks same-case official AC/TLE RESULT or positive time_ms")
                return 0
            if not repeat_eligible(row, args.out, baseline_status, baseline_ms):
                record_skip(args.out, row, "repeats require same-case correct official result, intended trace path, and faster baseline")
                return 0
            case = args.cases / "testcases" / f"{args.case}.case"
            for trial in range(2, 5):
                status, log = execute(row, "timing", case, args.out, os.path.expanduser(args.lock), args.timeout, args.launch, trial)
                if status == "existing":
                    record_skip(args.out, row, f"repeat trial {trial} already exists or is unknown; not retried")
                    break
                if args.launch and not result(log)[0]:
                    break
            return 0
        if not args.phase:
            p.error("--phase is required unless --repeats is used")
        return run(args.config, args.out, args.cases, os.path.expanduser(args.lock), args.timeout, args.launch, args.phase)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
