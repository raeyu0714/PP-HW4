#!/usr/bin/env python3
"""R5 bounded research experiments; frozen R4 integration baseline.
No auto promotion, no judge. Run on login node with GPU4 Slurm access.
"""
import argparse,csv,hashlib,json,os,re,statistics,subprocess,sys
from pathlib import Path
from integration_bench import PAIR,parse_pair,sha256,RESULT,PATH as PATH_RE

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA="9e38a3f9c10d7cec86ed51270f4df2f379af5607"
EXPERIMENTS=[
 ("r5_alloc_once","a14 a17 a20","^r5_alloc_once$"),
 ("r5_workspace","a14 a17 a20","^r5_workspace$"),
 ("r5_smallwarp","a14 a17 a20","^r5_smallwarp$"),
 ("r5_group","a14 a17 a20","^r5_group$"),
 ("r5_exact","a13 a14 a15 a17 a18 a19 a20","^r5_exact$"),
 ("r5_digits2","a05 a06 a07 a08","^r5_digits2$"),
 ("r5_digits3","a08 a09 a10 a11 a12","^r5_digits3$"),
 ("r5_native","a01 a02 a03 a04 a26","^r5_native_direct$"),
]
PROFILE=[
 ("a14","r4_submit","int8_engine"),
 ("a14","r5_alloc_once","int8_engine"),
 ("a14","r5_workspace","int8_engine"),
 ("a17","r5_smallwarp","r5::engine"),
 ("a17","r5_group","r5::engine"),
 ("a17","r5_exact","int8_engine"),
 ("a08","r5_digits2","compact_warp8"),
 ("a09","r5_digits3","compact_warp8"),
 ("a04","r4_submit","ptx_tiles"),
 ("a04","r5_native","native_direct"),
]
INDEPENDENT=[
 ("crt-odd-nt","r5_exact",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=527,lda=523,ldc=529,alpha=-.75,beta=.25,distA="normal(0,1)",distB="uniform(-1,1)")),
 ("crt-wide-tn","r5_exact",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opA="T",lda=521,ldb=529,ldc=531,alpha=.5,beta=0,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("crt-odd-workspace","r5_workspace",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=527,lda=523,ldc=529,alpha=-.75,beta=.25)),
 ("digits2-odd","r5_digits2",dict(M=513,N=521,K=517,typeAB="fp32",typeC="fp32",tol=".001",opB="T",ldb=527,alpha=.25,beta=0,distA="uniform(-1,1)",distB="uniform(-1,1)")),
 ("digits3-wide","r5_digits3",dict(M=513,N=521,K=517,typeAB="fp64",typeC="fp64",tol="1e-5",opA="T",lda=521,alpha=.25,beta=.5,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("native-odd-tn","r5_native",dict(M=513,N=521,K=517,typeAB="bf16",typeC="fp32",tol=".03",opA="T",lda=521,ldb=529,ldc=531,alpha=.5,beta=.25)),
]
QUOTA=("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy")
# Set by main before any subprocess is launched; run() is also used by helpers
# outside the nested orchestration scope.
QUOTA_STATE=None
QUOTA_OUT=None
def write_csv(p,rows):
    if not rows:return
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def run(cmd,log,timeout=None,cwd=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print("RUN",log,flush=True)
    with log.open("w") as f:
        try:rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,cwd=cwd).returncode
        except (OSError,subprocess.TimeoutExpired) as e:f.write("\n"+str(e)+"\n");rc=124
    log.with_suffix(log.suffix+".exit").write_text(str(rc)+"\n")
    if any(q in log.read_text(errors="replace").lower() for q in QUOTA):
        marker=QUOTA_STATE or (QUOTA_OUT/"stopped_modes.json")
        marker.parent.mkdir(parents=True,exist_ok=True)
        state=json.loads(marker.read_text()) if marker.is_file() else {}
        state["__quota__"]={"log":str(log),"reason":"quota-stop"}
        marker.write_text(json.dumps(state,indent=2)+"\n")
        raise SystemExit("GPU quota interruption; preserve partial results")
    return rc
def summarize(rr):
    ok=bool(rr) and all(x["valid"] and x["base"]["status"]=="AC" and x["new"]["status"]=="AC" for x in rr)
    if not ok:return {"all_ac":False}
    return dict(all_ac=True,base_ms=statistics.median(x["base"]["ms"] for x in rr),
                new_ms=statistics.median(x["new"]["ms"] for x in rr),
                ratio=statistics.median(x["new"]["ms"]/x["base"]["ms"] for x in rr))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("all","screen","regression","independent","profile","phase","stability"),default="all")
    p.add_argument("--baseline",type=Path);p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha");p.add_argument("--case-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--case",action="append");p.add_argument("--mode",action="append")
    p.add_argument("--repeat",type=int,choices=(1,3,5),default=3);p.add_argument("--stop-state",type=Path)
    p.add_argument("--nvcc",default="nvcc");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert summarize([])=={"all_ac":False}
        assert len(EXPERIMENTS)==8 and len(PROFILE)==10
        print("R5 runner plan self-test OK");return 0
    if not a.out:p.error("--out required")
    global QUOTA_STATE, QUOTA_OUT
    QUOTA_OUT=a.out.resolve()
    QUOTA_STATE=a.stop_state.resolve() if a.stop_state else QUOTA_OUT/"stopped_modes.json"
    stages=["phase","stability","screen","independent","profile","regression"] if a.stage=="all" else [a.stage]
    if not all((a.baseline,a.candidate,a.candidate_sha,a.case_dir)):
        p.error("--baseline --candidate --candidate-sha --case-dir required")
    base=a.baseline.resolve() if a.baseline else None;new=a.candidate.resolve() if a.candidate else None
    cases=a.case_dir.resolve() if a.case_dir else None
    if not all(x.is_file() for x in (base,new)):p.error("missing binary")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    tmp=out/"tmp";tmp.mkdir(mode=0o700)
    slurm=["srun","--input=none","-p","nvidia","-N1","-n1","--gres=gpu:nvidia:1","-t","00:05:00","--nodelist=gpu4",
           "env","TMPDIR="+str(tmp),"TMP="+str(tmp),"TEMP="+str(tmp)]
    meta={"baseline_sha":BASE_SHA,"candidate_sha":a.candidate_sha,"argv":sys.argv,"stage":a.stage}
    if base and new:meta.update(baseline_sha256=sha256(base),candidate_sha256=sha256(new))
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    rows=[];summaries=[];profiles=[]
    # One candidate-mode kill switch is shared by every stage and case. A mode
    # failure is permanent for this invocation; later phases remain resumable.
    stop_state=(a.stop_state.resolve() if a.stop_state else out/"stopped_modes.json")
    try: stopped_modes=json.loads(stop_state.read_text()) if stop_state.is_file() else {}
    except (OSError,ValueError) as e: p.error("invalid stop-state JSON: "+str(e))
    def save_stops():
        stop_state.parent.mkdir(parents=True,exist_ok=True)
        stop_state.write_text(json.dumps(stopped_modes,indent=2)+"\n")
    def stop_reason(row, pattern):
        if row.get("guard_fallback"):
            return "fallback/path-guard"
        x=row.get("new")
        if not x:
            return "missing-candidate-result"
        if x.get("status") != "AC":
            return "candidate-"+str(x.get("status"))
        if x.get("exit") != 0:
            return "candidate-exit-"+str(x.get("exit"))
        if not row.get("valid"):
            return "invalid-pair"
        return ""
    def pair(mode,c,f,pattern,n,dest,trial_offset=0):
        if mode in stopped_modes:
            summaries.append(dict(mode=mode,case=c,decision="stopped",reason=stopped_modes[mode]))
            save_stops()
            return {"all_ac":False,"stopped":stopped_modes[mode]}
        rr=[];dest.mkdir(parents=True,exist_ok=False)
        for i in range(1,n+1):
            log=dest/("pair%d.log"%i)
            rc=run(slurm+["bash","-c",PAIR,"_",str(base),str(new),"r4_submit",mode,str(f),str(i+trial_offset),pattern or ""],log)
            row=dict(mode=mode,case=c,trial=i,valid=False,exit=rc,log=str(log),case_sha256=sha256(f))
            try:
                b,x,num,tr=parse_pair(log.read_text(errors="replace"))
                matched=not pattern or all(re.fullmatch(pattern,v) for v in x["paths"])
                row.update(base=b,new=x,expected_path=matched,valid=rc==0 and num and tr and matched and b["case"]==c and x["case"]==c and b["ms"]>0 and x["ms"]>0)
                row["guard_fallback"]=not matched
            except ValueError as e:row["reason"]=str(e)
            rr.append(row);rows.append(row)
            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\n")
            reason=stop_reason(row,pattern)
            if reason:
                stopped_modes[mode]=dict(case=c,trial=i,reason=reason,log=str(log))
                save_stops()
            if reason or not row["valid"] or row["base"]["status"]!="AC":break
        return summarize(rr) if len(rr)==n else {"all_ac":False}
    def selected(c,mode):return mode not in stopped_modes and "__quota__" not in stopped_modes and (not a.case or c in a.case) and (not a.mode or mode in a.mode)
    def screen(mode,c,f,pat,repeat):
        if not selected(c,mode):return
        d=out/"screen"/mode/c
        one=pair(mode,c,f,pat,1,d/"screen")
        row=dict(mode=mode,case=c,screen=one,decision="failed_or_guard_fallback")
        if one["all_ac"]:
            row["decision"]="no_gain"
            if repeat and one["ratio"]<=.98:
                three=pair(mode,c,f,pat,3,d/"repeat");row["repeat"]=three
                row["decision"]="confirmed" if three["all_ac"] and three["ratio"]<=.98 else "repeat_failed_or_no_gain"
            elif not repeat:row["decision"]="ordinary_ac"
        summaries.append(row);(out/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
        flat=[]
        for r in summaries:
            z={k:v for k,v in r.items() if k not in ("screen","repeat")}
            for phase in ("screen","repeat"):
                for k,v in r.get(phase,{}).items():z[phase+"_"+k]=v
            flat.append(z)
        write_csv(out/"summary.csv",flat)
    def nvtx_binary():
        d=out/"nvtx-build";d.mkdir(exist_ok=True)
        exe=d/"hw4a_nvtx"
        if exe.is_file():return exe
        src=new.parent/"gemm.cu"
        if not src.is_file():raise SystemExit("candidate must be built from packaged gemm.cu")
        s=src.read_text()
        anchor='extern "C" int pp_gemm(const pp_gemm_desc* desc,const void* A,const void* B,void* C,cudaStream_t st) {'
        assert s.count(anchor)==1
        header=r'''
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
struct R3Range {
    R3Range(){static thread_local unsigned seq=0;char name[64];std::snprintf(name,sizeof(name),"PP_R1_CALL_%u",++seq);nvtxRangePushA(name);}
    ~R3Range(){nvtxRangePop();}
};
'''
        cu=d/"gemm_nvtx.cu";cu.write_text(header+s.replace(anchor,anchor+"\n    R3Range r3_scope;"))
        rc=run([a.nvcc,"-O3","-std=c++17","-arch=sm_120","-I",str(new.parent),"-o",str(exe),
                str(new.parent/"driver_gemm.cu"),str(cu),"-ldl"],d/"build.log")
        if rc:return None
        (d/"sha256.json").write_text(json.dumps({"source":sha256(cu),"binary":sha256(exe)},indent=2))
        return exe
    def profile(c,mode,kernel,kind):
        if not selected(c,mode):return
        d=out/"profile"/c/mode/kind;d.mkdir(parents=True,exist_ok=False)
        env=["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","240"]
        if kind=="ncu":
            exe=new
            cmd=["ncu","--kernel-name-base","function","--kernel-name","regex:"+kernel,"--launch-skip","1","--launch-count","1"]
            for sec in ("SpeedOfLight","LaunchStats","Occupancy","SchedulerStats","WarpStateStats","ComputeWorkloadAnalysis","MemoryWorkloadAnalysis"):
                cmd+=["--section",sec]
            cmd+=["-o",str(d/"capture")]
        else:
            exe=nvtx_binary()
            cmd=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none","-o",str(d/"capture")]
        rc=run(slurm+env+cmd+[str(exe),str(cases/(c+".case"))],d/"capture.log") if exe else 1
        reports=list(d.glob("capture.ncu-rep*")) if kind=="ncu" else list(d.glob("capture.nsys-rep"))
        row=dict(case=c,mode=mode,kind=kind,kernel=kernel,exit=rc,report=str(reports[0]) if len(reports)==1 else "")
        if len(reports)==1:
            if kind=="ncu":row["export_exit"]=run(["ncu","--import",str(reports[0]),"--csv","--page","raw"],d/"metrics.csv",180)
            else:
                row["stats_exit"]=run(["nsys","stats","--report","cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum","--format","csv",str(reports[0])],d/"stats.csv",240)
                db=d/"capture.sqlite"
                if not db.exists():row["export_exit"]=run(["nsys","export","--type","sqlite","--output",str(db),str(reports[0])],d/"export.log",240)
                if db.exists():row["analysis_exit"]=run([sys.executable,str(ROOT/"scripts/r1_timeline_sqlite.py"),"--db",str(db),"--case",c,"--out",str(d)],d/"analysis.log",120)
        profiles.append(row);write_csv(out/"profile_status.csv",profiles)
    for stage in stages:
        if stage=="screen":
            for mode,ids,pat in EXPERIMENTS:
                for c in ids.split():screen(mode,c,cases/(c+".case"),pat,True)
        elif stage=="independent":
            d=out/"independent-cases";d.mkdir()
            for i,(c,mode,vals) in enumerate(INDEPENDENT):
                if not selected(c,mode):continue
                vals={"kind":"gemm","distA":"normal(0,1)","distB":"normal(0,1)","distC":"uniform(-1,1)",**vals,
                      "seed":127201+i,"time_limit_ms":10000,"category":"independent"}
                if vals.get("beta",0)==0:vals["distC"]="none"
                f=d/(c+".case");f.write_text("".join("%s=%s\n"%(k,v) for k,v in vals.items()))
                pat=next(pat for m,_,pat in EXPERIMENTS if m==mode)
                screen(mode,c,f,pat,False)
        elif stage=="phase":
            # Diagnostic only: same R4 warp tile and MMA order, instrumented.
            for c in ("a17",):
                if not selected(c,"r5_phase"):continue
                d=out/"phase"/c;d.mkdir(parents=True)
                log=d/"trace.log"
                rc=run(slurm+["env","PP_GEMM_TRACE=1","PP_GEMM_MODE=r5_phase","timeout","90",str(new),str(cases/(c+".case"))],log)
                content=log.read_text(errors="replace")
                phases=re.findall(r"R5_PHASE stage=(\d+) frag=(\d+) mma=(\d+) wait=(\d+) store=(\d+) samples=(\d+)",content)
                write_csv(d/"cycles.csv",[dict(zip(("stage","frag","mma","wait","store","samples"),map(int,x))) for x in phases])
                paths=sorted(set(PATH_RE.findall(content))); found=RESULT.findall(content)
                (d/"status.json").write_text(json.dumps(dict(exit=rc,paths=paths,rows=len(phases)),indent=2))
                if rc or len(found)!=1 or found[0][1]!="AC":
                    status=found[0][1] if len(found)==1 else "missing-result"
                    stopped_modes["r5_phase"]=dict(case=c,phase="phase",reason="candidate-"+status,log=str(log));save_stops()
        elif stage=="stability":
            # Independent alternating ordinary/trace pairs; keep each observation even if TLE.
            # Use one pair invocation per output directory so pair's fail-fast
            # does not discard later samples after a transient timeout.
            rr=[]
            for c,mode,pat in (("a04","r5_native","^r5_native_direct$"),("a14","r5_workspace","^r5_workspace$"),("a14","r5_alloc_once","^r5_alloc_once$")):
                if not selected(c,mode):continue
                for i in range(a.repeat):
                    z=pair(mode,c,cases/(c+".case"),pat,1,out/"stability"/c/mode/str(i+1),trial_offset=i)
                    rr.append(dict(case=c,mode=mode,repeat=i+1,**z));write_csv(out/"stability.csv",rr)
                    if mode in stopped_modes or "__quota__" in stopped_modes:
                        break
        elif stage=="profile":
            for c,mode,kernel in PROFILE:
                if not selected(c,mode):continue
                d=out/"trace"/mode/c;d.mkdir(parents=True)
                log=d/"trace.log"
                rc=run(slurm+["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","45",str(new),str(cases/(c+".case"))],log)
                content=log.read_text(errors="replace")
                paths=set(PATH_RE.findall(content))
                pat="^(r4_crt_async|v3_ptx_async)$" if mode=="r4_submit" else next(pat for m,_,pat in EXPERIMENTS if m==mode)
                found=RESULT.findall(content)
                if rc==0 and paths and all(re.fullmatch(pat,x) for x in paths) and len(found)==1 and found[0][1]=="AC":
                    for k in ("nsys","ncu"):profile(c,mode,kernel,k)
                else:
                    status=found[0][1] if len(found)==1 else "missing-result"
                    reason="candidate-"+status if status!="AC" else ("fallback/path-guard" if paths and not all(re.fullmatch(pat,x) for x in paths) else "trace-gate-failure")
                    stopped_modes[mode]=dict(case=c,phase="profile-trace",reason=reason,log=str(log));save_stops()
                    profiles.append(dict(case=c,mode=mode,kind="trace_gate",kernel=kernel,exit=rc,report="",reason=reason,observed_paths="|".join(sorted(paths))))
                    write_csv(out/"profile_status.csv",profiles)
        elif stage=="regression":
            # Default R4-equivalent regression checks integration has not changed.
            rr=[]
            for i in range(1,33):
                c="a%02d"%i
                if not selected(c,"r4_submit"):continue
                z=pair("r4_submit",c,cases/(c+".case"),None,1,out/"regression"/c)
                rr.append(dict(case=c,**z));write_csv(out/"regression.csv",rr)
            complete=len(rr)==32 and all(x["all_ac"] for x in rr)
            result=dict(complete_32_ac=complete,rows=len(rr))
            if complete:
                result.update(base_sum_ms=sum(x["base_ms"] for x in rr),new_sum_ms=sum(x["new_ms"] for x in rr))
            (out/"regression.json").write_text(json.dumps(result,indent=2)+"\n")
    print("R5 experiments finished. Inspect individual results; exit is not an AC or promotion verdict.")
    return 0
if __name__=="__main__":sys.exit(main())
