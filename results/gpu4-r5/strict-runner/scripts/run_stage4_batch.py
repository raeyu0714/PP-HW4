#!/usr/bin/env python3
"""Resumable Stage-4 runner inside a caller-held GPU allocation and lock."""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage2 as common

CORRECT = {"AC", "TLE"}
WORKLOADS = [
    ("W4W5", ["a16", "a13", "a17", "a19"], ["v3_int7", "v3_adaptive_int"], ["v4_int7", "v4_int7_stream", "v4_adaptive_int", "v4_fused_int", "v4_fused_int_stream"]),
    ("W1", ["a03", "a02", "a01", "a26"], ["v3_ptx_swizzle", "v3_ptx_async"], ["v4_native64x32", "v4_native64x64", "v4_native_group", "v4_native_async"]),
    ("W2", ["a08", "a05", "a07"], ["v3_scaled_async", "v3_fp32_4x4", "v3_mixed3"], ["v4_scaled", "v4_scaled_seg", "v4_scaled_budget", "v4_mixed3_seg"]),
    ("W3", ["a09", "a11", "a10", "a12"], ["v3_fp32_4x4", "v3_mixed3"], ["v4_fp32_4x4", "v4_fp32_8x4", "v4_fp32_4x8", "v4_mixed3", "v4_mixed3_seg"]),
    ("W6", ["a21"], ["auto3"], ["v4_gemv_vec"]), ("W7", ["a23"], ["auto3"], ["v4_shortk"]),
    ("W8", ["a24"], ["auto3"], ["v4_longk64", "v4_longk128", "v4_longk256"]),
    ("W9", ["a29", "a30", "a32", "a31"], ["auto3"], ["v4_batch_warp", "v4_batch_fp32"]),
]
TARGETS = {m: {m} for _, _, _, modes in WORKLOADS for m in modes}
TARGETS.update({"v4_adaptive_int": {"v4_adaptive_int6", "v4_adaptive_int7", "v4_adaptive_int8"}, "v4_fused_int": {"v4_fused_int6", "v4_fused_int7", "v4_fused_int8"}, "v4_fused_int_stream": {"v4_fused_int6", "v4_fused_int7", "v4_fused_int8"}, "v3_int7": {"v3_int7"}, "v3_adaptive_int": {"v3_adaptive_int6", "v3_adaptive_int7", "v3_adaptive_int8"}, "v3_ptx_swizzle": {"v3_ptx_swizzle"}, "v3_ptx_async": {"v3_ptx_async"}, "v3_scaled_async": {"v3_scaled_async"}, "v3_fp32_4x4": {"v3_fp32_4x4"}, "v3_mixed3": {"v3_mixed3"}, "auto3": None, "auto4": None})


def rows():
    for workload, cases, baselines, candidates in WORKLOADS:
        for case in cases:
            for mode in baselines + candidates:
                yield {"workload": workload, "case": case, "mode": mode, "role": "baseline" if mode in baselines else "candidate"}
    for i in range(1, 33):
        yield {"workload": "AUTO4", "case": f"a{i:02d}", "mode": "auto4", "role": "integrated"}


def parse(path):
    try: text = Path(path).read_text(errors="replace")
    except OSError: return False, "", "", None
    status, case, ms = common.result(path)
    bad = common.TIMEOUT.search(text) or re.search(r"segmentation fault|cuda error|fatal|core dumped", text, re.I)
    return status in CORRECT and bool(case) and ms is not None and ms > 0 and not bad, status, case, ms


def intended(mode, path):
    labels = common.trace_paths(path)
    if mode in {"auto3", "auto4"}: return bool(labels), labels
    if mode.startswith("v4_longk"):
        split = int(mode.removeprefix("v4_longk"))
        return bool(labels == {"v4_longk_split"} and all(n == split for _, n in common.trace_records(path))), labels
    target = TARGETS.get(mode)
    return bool(labels and target and labels <= target and labels & target), labels


def baseline_modes(workload):
    return next(spec[2] for spec in WORKLOADS if spec[0] == workload)


def candidate_stopped(out, case, mode):
    timing = out / f"{case}.{mode}.timing.1.log"
    trace = out / f"{case}.{mode}.trace.1.log"
    if timing.exists() and not parse(timing)[0]: return True
    if trace.exists() and not intended(mode, trace)[0]: return True
    for kind in ("timing", "trace"):
        log = out / f"{case}.{mode}.{kind}.1.log"
        if Path(str(log) + ".started").exists() and (not Path(str(log) + ".exit").exists() or not log.exists()): return True
    return False


def gate_ok(out, workload, candidate, case):
    ok, _, got, cms = parse(out / f"{case}.{candidate}.timing.1.log")
    if not ok or got != case: return False, "candidate not AC/TLE"
    if not intended(candidate, out / f"{case}.{candidate}.trace.1.log")[0]: return False, "candidate target trace absent"
    for mode in baseline_modes(workload):
        bok, _, bc, bms = parse(out / f"{case}.{mode}.timing.1.log")
        if bok and bc == case and cms < bms: return True, mode
    return False, "no faster correct same-case baseline"


def execute(out, case, mode, kind, exe, deadline, margin):
    log = out / f"{case}.{mode}.{kind}.1.log"
    if any(Path(str(log) + s).exists() for s in ("", ".started", ".exit")): return "existing", log
    budget = int(deadline - time.monotonic() - margin)
    if budget < 1: return "allocation safety margin reached", None
    if kind == "trace":
        ok, _, got, _ = parse(out / f"{case}.{mode}.timing.1.log")
        if not ok or got != case: return "trace blocked: timing not AC/TLE", None
    log.parent.mkdir(parents=True, exist_ok=True)
    Path(str(log) + ".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
    env = os.environ.copy(); env["PP_GEMM_MODE"] = mode
    if kind == "trace": env["PP_GEMM_TRACE"] = "1"
    else: env.pop("PP_GEMM_TRACE", None)
    with log.open("x") as stream:
        try: rc = subprocess.run([str(exe), f"testcases/{case}.case"], cwd=exe.parent, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=budget).returncode
        except subprocess.TimeoutExpired:
            rc = 124; stream.write(f"\nBATCH_TIMEOUT after {budget}s\n")
    Path(str(log) + ".exit").write_text(f"{rc}\n")
    return ("completed" if kind == "trace" or parse(log)[0] else f"exit={rc}; invalid RESULT"), log


def run(a):
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    index = out / "index.tsv"
    if not index.exists(): index.write_text("workload\tcase\tmode\tkind\tstatus\tlog\n")
    pairs = out / "pairs.tsv"
    if not pairs.exists(): pairs.write_text("workload\tcase\tcandidate\tbaseline\tcandidate_ms\tbaseline_ms\tratio\tcorrect\ttrace_ok\n")
    blocked = out / "blocked.tsv"
    deadline = time.monotonic() + a.allocation_seconds
    def record(workload, case, mode, kind, status, path):
        with index.open("a") as f: f.write(f"{workload}\t{case}\t{mode}\t{kind}\t{status}\t{path or ''}\n")
    def one(workload, case, mode, role):
        timing = out / f"{case}.{mode}.timing.1.log"
        trace = out / f"{case}.{mode}.trace.1.log"
        if not timing.exists():
            status, path = execute(out, case, mode, "timing", a.executable.resolve(), deadline, a.margin_seconds)
            if path is None: return None
            record(workload, case, mode, "timing", status, path)
        timing_ok, _, got, _ = parse(timing)
        if role not in {"integrated", "baseline"} and (not timing_ok or got != case): return False
        if role == "baseline" and (not timing_ok or got != case):
            with blocked.open("a") as f: f.write(f"{workload}\t{case}\t{mode}\tinvalid baseline retained; no retry\n")
            return True
        if not trace.exists():
            status, path = execute(out, case, mode, "trace", a.executable.resolve(), deadline, a.margin_seconds)
            if path is None: return None
            record(workload, case, mode, "trace", status, path)
        target_ok, labels = intended(mode, trace)
        if not target_ok:
            with blocked.open("a") as f:
                desc = f"trace labels={sorted(labels)}"
                if mode not in {"auto3", "auto4"}: desc += " target path missing/fallback"
                f.write(f"{workload}\t{case}\t{mode}\t{desc}\n")
            return False if role == "candidate" else True
        return True
    for workload, cases, baselines, candidates in WORKLOADS:
        for case in cases:
            for baseline in baselines:
                if one(workload, case, baseline, "baseline") is None: return
            for mode in candidates:
                if candidate_stopped(out, case, mode):
                    with blocked.open("a") as f: f.write(f"{workload}\t{case}\t{mode}\tfailed/unknown artifact retained; no retry\n")
                    continue
                if (mode == "v4_batch_fp32" and case != "a31") or (mode == "v4_batch_warp" and case == "a31"): continue
                if workload == "W4W5" and case != "a16" and not gate_ok(out, workload, mode, "a16")[0]:
                    with blocked.open("a") as f: f.write(f"{workload}\t{case}\t{mode}\ta16 correctness/performance gate failed\n")
                    continue
                if workload == "W4W5" and case == "a17" and not gate_ok(out, workload, mode, "a13")[0]: continue
                result = one(workload, case, mode, "candidate")
                if result is None: return
                # candidate_stopped persists unsafe evidence; no in-memory state needed.
                cok, _, cc, cms = parse(out / f"{case}.{mode}.timing.1.log")
                tok = intended(mode, out / f"{case}.{mode}.trace.1.log")[0]
                for baseline in baselines:
                    bok, _, bc, bms = parse(out / f"{case}.{baseline}.timing.1.log")
                    if bok and bc == case:
                        ratio = cms / bms if cok and cc == case else ""
                        with pairs.open("a") as f: f.write(f"{workload}\t{case}\t{mode}\t{baseline}\t{cms or ''}\t{bms}\t{ratio}\t{int(cok and cc == case)}\t{int(tok)}\n")
                if time.monotonic() >= deadline - a.margin_seconds: return
    for i in range(1, 33):
        case = f"a{i:02d}"
        if one("AUTO4", case, "auto4", "integrated") is None: return
        ok, _, got, ms = parse(out / f"{case}.auto4.timing.1.log")
        traceok, labels = intended("auto4", out / f"{case}.auto4.trace.1.log")
        for base in ("auto3",):
            bok, _, bc, bms = parse(out / f"{case}.{base}.timing.1.log")
            if bok and bc == case:
                ratio = ms / bms if ok and got == case else ""
                with pairs.open("a") as f: f.write(f"AUTO4\t{case}\tauto4\t{base}\t{ms or ''}\t{bms}\t{ratio}\t{int(ok and got == case)}\t{int(traceok)}\n")
        if time.monotonic() >= deadline - a.margin_seconds: return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/gpu4-stage4")); p.add_argument("--executable", type=Path, default=Path("hw4a")); p.add_argument("--allocation-seconds", type=int, default=300); p.add_argument("--margin-seconds", type=int, default=25); p.add_argument("--lock-held", action="store_true")
    a = p.parse_args()
    if not a.lock_held: p.error("must run inside caller-held GPU lock/allocation")
    if not a.executable.is_file(): p.error(f"executable missing: {a.executable}")
    if not 1 <= a.margin_seconds < a.allocation_seconds <= 300: p.error("allocation must be <=300s and margin smaller")
    run(a)
if __name__ == "__main__": main()
