#!/usr/bin/env python3
"""R9.2 integration regression. Keep ordinary verdicts separate from trace/control gates."""
import argparse,csv,json,math,re,statistics,subprocess
from pathlib import Path
from integration_bench import CASES,MARK,RESULT,PATH,PAIR,sha256

BASE_SHA="b9c6542f780ff1ed17a43a080b8096266948b258"
QUOTA=("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy","partition is inactive","partition is down","required partition not available")
# Independent non-public probes, generated only by the official driver.
# Expected paths are test assertions, never used by production dispatch.
PROBES=[
 ("direct-full-nt",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol=".01",opB="T",ldb=583,alpha=.5,beta=.25),"r9_direct_full"),
 ("direct-full-fp64-tn",dict(M=640,N=576,K=576,typeAB="fp64",typeC="fp64",tol=".01",opA="T",lda=649,alpha=-.5,beta=.25),"r9_direct_full"),
 ("direct-seg-tn",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol=".001",opA="T",lda=649,alpha=.5,beta=0),"r9_direct_seg"),
 ("wide-scaled-retry",dict(M=640,N=576,K=576,typeAB="fp64",typeC="fp64",tol=".01",opB="T",ldb=583,alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)"),"r9_reuse_full"),
 ("mixed-nn-k-tail",dict(M=1024,N=1088,K=992,typeAB="fp32",typeC="fp32",tol="1e-5",lda=997,ldb=1093,ldc=1097,alpha=-.75,beta=.25),"r9_mixed_kahan"),
 ("mixed-nt-k-tail",dict(M=1152,N=1056,K=992,typeAB="fp64",typeC="fp64",tol="1e-5",opB="T",lda=997,ldb=999,ldc=1061,alpha=.5,beta=0),"r9_mixed_kahan"),
 ("mixed-tn-k-tail",dict(M=1152,N=1056,K=992,typeAB="fp32",typeC="fp32",tol="1e-5",opA="T",lda=1157,ldb=1063,ldc=1061,alpha=.25,beta=.5),"r9_mixed_kahan"),
 ("mixed-tt-wide",dict(M=1152,N=1056,K=992,typeAB="fp64",typeC="fp64",tol="1e-5",opA="T",opB="T",lda=1157,ldb=999,ldc=1061,alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)"),"r9_mixed_kahan"),
 ("mixed-odd-k-fallback",dict(M=1152,N=1056,K=993,typeAB="fp32",typeC="fp32",tol="1e-5",opB="T",ldb=999,alpha=-.75,beta=.25),None),
 ("mixed-odd-output-fallback",dict(M=1025,N=1057,K=1024,typeAB="fp32",typeC="fp32",tol="1e-5",alpha=.5,beta=0),None),
 ("strict-tn",dict(M=2176,N=2048,K=1536,typeAB="fp64",typeC="fp64",tol="1e-11",opA="T",lda=2181,ldb=2053,ldc=2057,alpha=.5,beta=0),"r9_crt_bound"),
 ("strict-wide-odd-k",dict(M=2048,N=2112,K=1537,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",lda=1543,ldb=1545,ldc=2117,alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)"),"r9_crt_bound"),
 ("strict-odd-output",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=527,alpha=-.75,beta=.25),None),
 ("native-small-batch",dict(M=129,N=123,K=67,typeAB="fp16",typeC="fp32",tol=".01",batch=32,lda=73,ldb=129,ldc=131,alpha=.125,beta=.25),None),
]

def parse_sections(log,case):
    parts=MARK.split(log)
    result={}
    for i in range(1,len(parts)-2,3):
        kind,label,body=parts[i:i+3];key=kind.lower()+"_"+label
        found=RESULT.findall(body); exits=re.findall(r"^@@EXIT (\d+)$",body,re.M)
        if key in result:result[key]={"status":"duplicate"};continue
        item={"status":"missing","paths":sorted(set(PATH.findall(body))),"samples_ms":[float(v) for v in re.findall(r"run \d+: ([\d.]+) ms",body)],"retained_bytes":[int(v) for v in re.findall(r"PP_R92 handoff retained_bytes=(\d+)",body)]}
        if len(found)==1 and len(exits)==1:
            name,status,err,ms,lim,mem=found[0]
            try:
                nums=list(map(float,(err,ms,lim,mem)))
                if name==case and all(math.isfinite(v) and v>=0 for v in nums) and nums[2]>0:
                    item.update(status=status,error=nums[0],ms=nums[1],limit=nums[2],memory=nums[3],exit=int(exits[0]))
            except ValueError:pass
        result[key]=item
    return result
def ac(x):
    return x.get("status")=="AC" and x.get("exit")==0 and x.get("ms",0)>0 and x.get("memory",math.inf)<=4096
def trace_ok(x,expect=None):
    return x.get("status") in ("AC","TLE") and x.get("exit")==0 and bool(x.get("paths")) and (not expect or (len(x["paths"])==1 and re.fullmatch(expect,x["paths"][0]) is not None))
def write_csv(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader();w.writerows(rows)
def summarize(case,rr,n,expect):
    bs=[r.get("timing_base",{}) for r in rr];ns=[r.get("timing_new",{}) for r in rr]
    traces=[r.get("trace_new",{}) for r in rr]
    ba=len(bs)==n and all(ac(x) for x in bs)
    na=len(ns)==n and all(ac(x) for x in ns)
    ok=len(traces)==n and all(trace_ok(x,expect) for x in traces)
    out=dict(case=case,trials=len(rr),baseline_ac=ba,candidate_ac=na,candidate_trace_ok=ok,
             paired_ac=ba and na,expected_path=expect or "",
             candidate_paths="|".join(sorted({p for t in traces for p in t.get("paths",[])})),
             max_candidate_sample_ms=max((v for x in ns for v in x.get("samples_ms",[])),default=0),
             above_limit_samples=sum(v>x.get("limit",math.inf) for x in ns for v in x.get("samples_ms",[])),
             base_statuses="|".join(x.get("status","missing") for x in bs),
             new_statuses="|".join(x.get("status","missing") for x in ns))
    if ba:out["base_ms"]=statistics.median(x["ms"] for x in bs)
    if na:out["new_ms"]=statistics.median(x["ms"] for x in ns)
    if ba and na:out["paired_ratio"]=statistics.median(y["ms"]/x["ms"] for x,y in zip(bs,ns))
    return out
def selftest():
    log="@@RUN TIMING base\nRESULT case=a01 status=TLE err=1e-8 time_ms=5 limit_ms=4 workspace_mib=32\n@@EXIT 0\n@@RUN TIMING new\nRESULT case=a01 status=AC err=1e-8 time_ms=1 limit_ms=4 workspace_mib=32\n@@EXIT 0\n@@RUN TRACE new\nRESULT case=a01 status=AC err=1e-8 time_ms=1 limit_ms=4 workspace_mib=32\nPP_GEMM path=x\n@@EXIT 0\n"
    r=summarize("a01",[parse_sections(log,"a01")],1,"x")
    assert r["candidate_ac"] and r["candidate_trace_ok"] and not r["paired_ac"]
    assert r["new_ms"]==1 and "base_ms" not in r
    assert not summarize("a01",[parse_sections(log,"a01")],1,"wrong")["candidate_trace_ok"]
    print("R9.2 parser self-test OK")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--baseline",type=Path);p.add_argument("--candidate",type=Path)
    p.add_argument("--baseline-sha",default=BASE_SHA);p.add_argument("--candidate-sha")
    p.add_argument("--baseline-mode",default="r82_keep")
    p.add_argument("--candidate-mode",choices=("r92_keep","r92_safe","r92_pairk","r91_keep","r82_keep"),default="r92_keep")
    p.add_argument("--stage",choices=("regression","independent","engine","stability","arena"),default="regression")
    p.add_argument("--trials",type=int,choices=(1,3,5,7,10),default=3)
    p.add_argument("--case-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--case",action="append")
    a=p.parse_args()
    if a.self_test:selftest();return 0
    if not all((a.baseline,a.candidate,a.candidate_sha,a.case_dir,a.out)):
        p.error("baseline, candidate, candidate-sha, case-dir and out required")
    base,new=a.baseline.resolve(),a.candidate.resolve()
    if not base.is_file() or not new.is_file():p.error("missing binary")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    cases=a.case_dir.resolve();tmp=out/"tmp";tmp.mkdir(mode=0o700)
    if a.stage=="independent":
        probe_dir=out/"independent";probe_dir.mkdir()
        manifest=[]
        for i,(c,params,expected) in enumerate(PROBES):
            if a.case and c not in a.case:continue
            vals=dict(kind="gemm",distA="normal(0,1)",distB="normal(0,1)",distC="uniform(-1,1)",**{})
            vals.update(params,seed=821701+i,time_limit_ms=10000,category="independent")
            if vals.get("beta",0)==0:vals["distC"]="none"
            f=probe_dir/(c+".case");f.write_text("".join("%s=%s\n"%(k,v) for k,v in vals.items()))
            manifest.append((c,f,expected))
    else:
        ids=a.case or (["a14","a17","a20"] if a.stage in ("engine","arena") else (["a01","a04","a07","a27"] if a.stage=="stability" else CASES))
        if any(c not in CASES for c in ids):p.error("unknown public case")
        manifest=[(c,cases/(c+".case"),"r9_pairk" if a.stage=="engine" else ("r8_tma_sw64" if a.stage=="arena" else None)) for c in ids]
    if not manifest or len({c for c,_,_ in manifest})!=len(manifest) or not all(f.is_file() for _,f,_ in manifest):p.error("missing/duplicate cases")
    if a.stage in ("engine","arena"):
        required=("r92_keep","r92_pairk") if a.stage=="engine" else ("r91_keep","r92_keep")
        if (a.baseline_mode,a.candidate_mode)!=required or sha256(base)!=sha256(new) or a.baseline_sha!=a.candidate_sha:
            p.error("engine/arena require same binary and source SHA with modes "+str(required))
    meta=dict(stage=a.stage,baseline_sha=a.baseline_sha,candidate_sha=a.candidate_sha,baseline_mode=a.baseline_mode,candidate_mode=a.candidate_mode,
              baseline_sha256=sha256(base),candidate_sha256=sha256(new),trials=a.trials,case_sha256={c:sha256(f) for c,f,_ in manifest})
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00","--nodelist=gpu4","env","TMPDIR="+str(tmp)]
    rows=[];summaries=[]
    for c,f,expect in manifest:
        rr=[]
        for i in range(1,a.trials+1):
            log=out/f"{c}.pair{i}.log";print("PAIR",c,i,flush=True)
            cmd=slurm+["bash","-c",PAIR,"_",str(base),str(new),a.baseline_mode,a.candidate_mode,str(f),str(i)]
            with log.open("w") as fp:
                try:rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT).returncode
                except OSError as e:fp.write(str(e));rc=125
            body=log.read_text(errors="replace")
            r=dict(case=c,trial=i,slurm_exit=rc,log=log.name,**parse_sections(body,c))
            rr.append(r);rows.append(r)
            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\n")
            if any(q in body.lower() for q in QUOTA):raise SystemExit("Quota/partition interruption; partial logs preserved")
            # Do not stop other cases because a baseline or trace failed.
        summary=summarize(c,rr,a.trials,expect)
        bt=[r.get("trace_base",{}) for r in rr]
        summary["baseline_paths"]="|".join(sorted({x for t in bt for x in t.get("paths",[])}))
        if a.stage in ("engine","arena"):
            summary["baseline_trace_ok"]=len(bt)==a.trials and all(trace_ok(t,"r8_tma_sw64") for t in bt)
            summary["candidate_trace_ok"]=summary["candidate_trace_ok"] and summary["baseline_trace_ok"]
        summaries.append(summary);write_csv(out/"summary.csv",summaries)
    full=a.stage=="regression" and {s["case"] for s in summaries}==set(CASES)
    result=dict(full_32=full,candidate_timing_ac_trials=sum(ac(r.get("timing_new",{})) for r in rows),candidate_timing_trials=len(rows),candidate_ac_count=sum(s["candidate_ac"] for s in summaries),
                paired_ac_count=sum(s["paired_ac"] for s in summaries),
                candidate_trace_ok_count=sum(s["candidate_trace_ok"] for s in summaries),rows=len(summaries),
                complete_32_ac=full and all(s["candidate_ac"] for s in summaries),
                note="Ordinary candidate medians; not official Judge. Trace/control gates tracked separately.")
    if result["complete_32_ac"]:result["candidate_sum_ms"]=sum(s["new_ms"] for s in summaries)
    if full and all(s["paired_ac"] for s in summaries):result["baseline_sum_ms"]=sum(s["base_ms"] for s in summaries)
    cats={}
    for i in range(8):
        ids=set(CASES[i*4:i*4+4]);ss=[s for s in summaries if s["case"] in ids]
        complete={s["case"] for s in ss}==ids
        row=dict(complete=complete,candidate_ac=sum(s["candidate_ac"] for s in ss),paired_ac=sum(s["paired_ac"] for s in ss))
        if complete and all(s["candidate_ac"] for s in ss):row["candidate_ms"]=sum(s["new_ms"] for s in ss)
        if complete and all(s["paired_ac"] for s in ss):row["baseline_ms"]=sum(s["base_ms"] for s in ss)
        cats[f"A{i+1}"]=row
    result["categories"]=cats
    (out/"category.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
    return 0 if all(s["candidate_ac"] and s["candidate_trace_ok"] for s in summaries) else 1
if __name__=="__main__":raise SystemExit(main())
