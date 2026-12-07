#!/usr/bin/env python3
"""Bounded paired benchmark for independently implemented candidate binaries."""
CATEGORY = "R1-integration"
CASES = ["a%02d" % i for i in range(1,33)]
FOCUS = "a02"

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

RESULT = re.compile(r"RESULT case=(\S+) status=(\S+) err=(\S+).*?time_ms=(\S+) limit_ms=(\S+).*?workspace_mib=(\S+)")
PATH = re.compile(r"PP_GEMM path=([^\s]+)")
MARK = re.compile(r"^@@RUN (TIMING|TRACE) (base|new)$", re.M)

# All four invocations share one allocation. Do not let srun consume a manifest's stdin.
PAIR = r"""
set -uo pipefail
base=$1; new=$2; bm=$3; nm=$4; file=$5; trial=$6; expected=${7:-}
hostname
nvidia-smi --query-gpu=name,clocks.gr,clocks.mem,temperature.gpu,power.draw --format=csv || echo "NVML unavailable"
run() {
    kind=$1; label=$2
    if [[ "$label" == base ]]; then exe=$base; mode=$bm; else exe=$new; mode=$nm; fi
    echo "@@RUN $kind $label"
    output=$(if [[ "$kind" == TIMING ]]; then
        env -u PP_GEMM_TRACE PP_GEMM_MODE="$mode" timeout 45 "$exe" "$file" 2>&1
    else
        env PP_GEMM_TRACE=1 PP_GEMM_MODE="$mode" timeout 45 "$exe" "$file" 2>&1
    fi)
    rc=$?
    printf '%s\n' "$output"
    echo "@@EXIT $rc"
    if [[ "$label" == new ]] && { (( rc != 0 )) || ! grep -Eq '^RESULT .* status=AC ' <<<"$output"; }; then
        echo "@@PAIR_ABORT candidate_$kind status_or_exit_failure"
        return 1
    fi
    # Ordinary timing is deliberately untraced. Validate the candidate path
    # only in the diagnostic trace run, where PP_GEMM records it.
    if [[ "$label" == new && "$kind" == TRACE && -n "$expected" ]]; then
        while IFS= read -r path; do
            if ! [[ "$path" =~ $expected ]]; then
                echo "@@PAIR_ABORT candidate_$kind fallback_path"
                return 1
            fi
        done < <(sed -n 's/^PP_GEMM path=\([^[:space:]]*\).*$/\1/p' <<<"$output")
        if ! grep -q '^PP_GEMM path=' <<<"$output"; then
            echo "@@PAIR_ABORT candidate_$kind missing_path"
            return 1
        fi
    fi
}
if (( trial % 2 )); then order=(base new); else order=(new base); fi
for label in "${order[@]}"; do run TIMING "$label" || exit 1; done
for label in base new; do run TRACE "$label" || exit 1; done
"""


def parse_pair(log):
    parts = MARK.split(log)
    sections = {}
    for i in range(1, len(parts)-2, 3):
        kind, label, body = parts[i:i+3]
        found = RESULT.findall(body)
        exits = re.findall(r"^@@EXIT (\d+)$", body, re.M)
        key = (kind, label)
        if key in sections or len(found) != 1 or len(exits) != 1:
            raise ValueError("missing or duplicate result/exit: " + str(key))
        case, status, error, ms, limit, memory = found[0]
        values = [float(x) for x in (error, ms, limit, memory)]
        if not all(math.isfinite(x) for x in values) or min(values)<0 or values[2]<=0:
            raise ValueError("invalid numeric result: " + str(key))
        sections[key] = dict(case=case,status=status,error=values[0],ms=values[1],
                             limit=values[2],memory=values[3],exit=int(exits[0]),
                             paths=sorted(set(PATH.findall(body))))
    if set(sections) != {(k,l) for k in ("TIMING","TRACE") for l in ("base","new")}:
        raise ValueError("incomplete pair")
    if len({s["case"] for s in sections.values()}) != 1 or len({s["limit"] for s in sections.values()}) != 1:
        raise ValueError("case/limit mismatch")
    base, new = sections["TIMING","base"], sections["TIMING","new"]
    bt, nt = sections["TRACE","base"], sections["TRACE","new"]
    base["paths"], new["paths"] = bt["paths"], nt["paths"]
    base["trace_status"], new["trace_status"] = bt["status"], nt["status"]
    base["trace_exit"], new["trace_exit"] = bt["exit"], nt["exit"]
    # Trace runs are diagnostic, not timing samples. TLE trace is not itself a numerical error.
    for x in (base,new,bt,nt):
        if x["status"] not in ("AC","TLE"):
            break
    numeric_ok = all(x["status"] in ("AC","TLE") for x in (base,new,bt,nt))
    trace_ok = bool(bt["paths"] and nt["paths"]) and all(x["exit"]==0 for x in (base,new,bt,nt))
    return base, new, numeric_ok, trace_ok


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def self_test():
    block = ("@@RUN {kind} {label}\nRESULT case=a01 status={status} err=1e-7 "
             "time_ms={ms} limit_ms=4 workspace_mib=32\nPP_GEMM path={path}\n@@EXIT 0\n")
    fixture = "".join(block.format(kind=k,label=l,status="AC",ms=2 if l=="base" else 1,
                      path="baseline" if l=="base" else "candidate")
                      for k in ("TIMING","TRACE") for l in ("base","new"))
    b,n,numeric,trace = parse_pair(fixture)
    assert numeric and trace and b["ms"]==2 and n["ms"]==1
    assert n["paths"]==["candidate"]
    try:
        parse_pair(fixture.rsplit("@@RUN",1)[0])
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete fixture was accepted")
    b,n,_,_=parse_pair(fixture.replace("status=AC err", "status=TLE err"))
    assert n["status"]=="TLE"
    print("parser self-test passed")


def main():
    p=argparse.ArgumentParser(description="Paired new-candidate category benchmark (official driver; no judge submission)")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--baseline",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--baseline-sha")
    p.add_argument("--candidate-sha")
    p.add_argument("--baseline-mode",default="judge")
    p.add_argument("--candidate-mode",default="integration")
    p.add_argument("--case-dir",type=Path,default=Path("testcases"))
    p.add_argument("--case",action="append",choices=CASES)
    p.add_argument("--extra-case",action="append",type=Path,default=[])
    p.add_argument("--trials",type=int,choices=(1,2,3),default=3)
    p.add_argument("--out",type=Path)
    p.add_argument("--slurm-arg",action="append",default=[],help="extra Slurm argument, e.g. --slurm-arg=--nodelist=gpu4")
    p.add_argument("--expected-path",help="regex that candidate trace must match on every invocation")
    p.add_argument("--profile-regex",help="optional NCU kernel function-name regex of NEW candidate")
    p.add_argument("--profile-case",choices=CASES,default=FOCUS)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not all((a.baseline,a.candidate,a.baseline_sha,a.candidate_sha,a.out)):
        p.error("baseline/candidate binaries, both source SHAs and output directory required")
    base,new=a.baseline.resolve(),a.candidate.resolve()
    if not all(x.is_file() and os.access(x,os.X_OK) for x in (base,new)):
        p.error("both driver binaries must exist and be executable")
    hashes=[sha256(base),sha256(new)]
    if hashes[0]==hashes[1] and a.baseline_mode==a.candidate_mode:
        p.error("identical binaries and modes are not a new experiment")
    caseids=a.case or CASES
    cases=[(x,(a.case_dir/(x+".case")).resolve(),True) for x in caseids]
    cases += [(x.stem,x.resolve(),False) for x in a.extra_case]
    if len({x[0] for x in cases})!=len(cases) or not all(x[1].is_file() for x in cases):
        p.error("case files must exist and have unique stems")
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(category=CATEGORY,baseline_sha=a.baseline_sha,candidate_sha=a.candidate_sha,
              baseline_binary=str(base),candidate_binary=str(new),binary_sha256=hashes,
              baseline_mode=a.baseline_mode,candidate_mode=a.candidate_mode,
              case_sha256={c:sha256(f) for c,f,_ in cases},argv=sys.argv)
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00",*a.slurm_arg]
    rows=[]; summaries=[]
    for c,f,public in cases:
        for t in range(1,a.trials+1):
            log=out/("%s.pair%d.log"%(c,t))
            print("PAIR",c,t,flush=True)
            cmd=slurm+["bash","-c",PAIR,"_",str(base),str(new),a.baseline_mode,a.candidate_mode,str(f),str(t)]
            with log.open("w") as dst:
                rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=dst,stderr=subprocess.STDOUT).returncode
            row=dict(case=c,public=public,trial=t,slurm_exit=rc,valid=False,log=log.name)
            try:
                b,n,num,tr=parse_pair(log.read_text(errors="replace"))
                target=not a.expected_path or all(re.search(a.expected_path,s) for s in n["paths"])
                row.update(base=b,new=n,numeric_ok=num,trace_ok=tr,
                           expected_path_ok=target,
                           valid=bool(rc==0 and num and tr and target and b["ms"]>0 and n["ms"]>0))
            except ValueError as e:
                row["reason"]=str(e)
            rows.append(row)
            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\n")
        rr=[x for x in rows if x["case"]==c]
        good=[x for x in rr if x["valid"]]
        complete=len(good)==a.trials
        ac=complete and all(x["base"]["status"]=="AC" and x["new"]["status"]=="AC" for x in good)
        summary=dict(case=c,public=public,valid_trials=len(good),trials=a.trials,
                     all_ac=ac,baseline_ms="",candidate_ms="",paired_ratio="",base_penalty_ms="",new_penalty_ms="")
        if complete:
            summary.update(baseline_ms=statistics.median(x["base"]["ms"] for x in good),
                           candidate_ms=statistics.median(x["new"]["ms"] for x in good),
                           paired_ratio=statistics.median(x["new"]["ms"]/x["base"]["ms"] for x in good),
                           base_penalty_ms=statistics.median(x["base"]["ms"] if x["base"]["status"]=="AC" else 2*x["base"]["limit"] for x in good),
                           new_penalty_ms=statistics.median(x["new"]["ms"] if x["new"]["status"]=="AC" else 2*x["new"]["limit"] for x in good))
        summaries.append(summary)
    with (out/"summary.csv").open("w",newline="") as dst:
        w=csv.DictWriter(dst,fieldnames=list(summaries[0]))
        w.writeheader();w.writerows(summaries)
    pub=[s for s in summaries if s["public"]]
    full=set(s["case"] for s in pub)==set(CASES) and all(s["valid_trials"]==a.trials for s in pub)
    result=dict(full_category=full,all_requested_ac=all(s["all_ac"] for s in summaries),
                note="Independent case medians, not official class ranking or new judge verdict")
    if full:
        for k in ("baseline_ms","candidate_ms","base_penalty_ms","new_penalty_ms"):
            result[k+"_sum"]=sum(s[k] for s in pub)
    categories={}
    for i in range(8):
        expected=set(CASES[4*i:4*i+4])
        group=[s for s in pub if s["case"] in expected]
        covered=set(s["case"] for s in group)==expected
        complete=covered and all(s["valid_trials"]==a.trials for s in group)
        entry=dict(complete=complete,all_ac=complete and all(s["all_ac"] for s in group),
                   covered_cases=sorted(s["case"] for s in group))
        if complete:
            for k in ("baseline_ms","candidate_ms","base_penalty_ms","new_penalty_ms"):
                entry[k+"_sum"]=sum(s[k] for s in group)
            entry["time_ratio"]=entry["candidate_ms_sum"]/entry["baseline_ms_sum"]
        categories["A%d"%(i+1)]=entry
    result["categories"]=categories
    (out/"category.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if a.profile_regex:
        if not all(s["all_ac"] for s in summaries):
            print("Skip new profiling: paired correctness/time/trace gate failed.",file=sys.stderr)
            return 1
        f=(a.case_dir/(a.profile_case+".case")).resolve()
        prof=out/"candidate-ncu"
        sections=["SpeedOfLight","LaunchStats","Occupancy","SchedulerStats","WarpStateStats",
                  "ComputeWorkloadAnalysis","MemoryWorkloadAnalysis"]
        cmd=slurm+["env","-u","PP_GEMM_TRACE","PP_GEMM_MODE="+a.candidate_mode,
                   "timeout","270","ncu","--kernel-name-base","function","--kernel-name","regex:"+a.profile_regex,
                   "--launch-skip","1","--launch-count","1"]
        for sec in sections:
            cmd+=["--section",sec]
        cmd+=["-o",str(prof),str(new),str(f)]
        with (out/"candidate-ncu.log").open("w") as dst:
            rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=dst,stderr=subprocess.STDOUT).returncode
        report=Path(str(prof)+".ncu-rep")
        if rc or not report.is_file():
            print("NCU failed or no matched report; retain logs, stop profiling",file=sys.stderr)
            return 1
        # Export on the login node; this does not execute a GPU kernel.
        with (out/"candidate-ncu.csv").open("w") as dst, (out/"candidate-ncu-import.err").open("w") as err:
            rc=subprocess.run(["ncu","--import",str(report),"--csv","--page","raw"],
                              stdin=subprocess.DEVNULL,stdout=dst,stderr=err).returncode
        if rc:
            print("NCU import failed; retain report and logs",file=sys.stderr)
            return 1
    return 0 if result["all_requested_ac"] else 1


if __name__=="__main__":
    sys.exit(main())
