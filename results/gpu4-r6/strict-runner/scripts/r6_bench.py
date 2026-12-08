#!/usr/bin/env python3
"""R6 all-category isolated experiments; frozen R4 integration baseline.
No auto promotion, no judge. Run on login node with GPU4 Slurm access.
"""
import argparse,csv,hashlib,json,os,re,statistics,subprocess,sys
from pathlib import Path
from integration_bench import PAIR,parse_pair,sha256,RESULT,PATH as PATH_RE

STABILITY_PAIR = r"""
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,name,clocks.gr,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 > "$7" 2>&1 &
    MON=$!
    trap 'kill "$MON" 2>/dev/null || true; wait "$MON" 2>/dev/null || true' EXIT
fi
""" + PAIR

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA="9e38a3f9c10d7cec86ed51270f4df2f379af5607"
EXPERIMENTS=[
 ("r6_native","a01 a02 a03 a04 a23 a26","^r6_native64$"),
 ("r6_digits2","a05 a06 a07 a08","^r6_digits2$"),
 ("r6_digits3","a09 a10 a11 a12","^r6_digits3$"),
 ("r6_fp32","a09 a10 a12","^r6_fp32_64x128$"),
 ("r6_addr","a13 a14 a15 a16 a17 a18 a19 a20","^r6_addr$"),
 ("r6_x4","a14 a17 a20","^r6_x4$"),
 ("r6_pipe3","a14 a17 a20","^r6_pipe3$"),
 ("r6_slab512","a14 a17 a20","^r6_slab512$"),
 ("r6_skinny","a21 a22","^r6_(gemv_ilp|skinny_bk32)$"),
 ("r6_longk","a24","^v4_longk_split$"),
 ("r6_split","a28","^r6_split32$"),
 ("r6_batch","a29 a30 a31 a32","^r6_batch(32|_fp32)$"),
 ("r5_workspace","a14 a17 a20","^r5_workspace$"),
 ("r5_native","a04","^r5_native_direct$"),
]
PROFILE=[
 ("a17","r5_workspace","int8_engine"),
 ("a17","r6_addr","pipeline"),
 ("a17","r6_x4","pipeline"),
 ("a17","r6_pipe3","pipeline"),
 ("a17","r6_slab512","pipeline"),
 ("a08","r6_digits2","pipeline"),
 ("a09","r6_digits3","pipeline"),
 ("a09","r6_fp32","simt_fp32"),
 ("a04","r6_native","native64"),
 ("a21","r6_skinny","gemv_ilp"),
 ("a22","r6_skinny","simt_kernel"),
 ("a28","r6_split","split_direct"),
 ("a29","r6_batch","batch32"),
]
INDEPENDENT=[
 ("crt-aligned-nt","r6_addr",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=583,lda=581,ldc=589,alpha=-.75,beta=.25,distA="normal(0,1)",distB="uniform(-1,1)")),
 ("crt-aligned-x4","r6_x4",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",opA="T",lda=649,ldb=581,ldc=589,alpha=.5,beta=0)),
 ("crt-aligned-pipe3","r6_pipe3",dict(M=640,N=576,K=577,typeAB="fp64",typeC="fp64",tol="1e-12",alpha=-.75,beta=.25,distA="outer(normal(0,1),30)",distB="inner(normal(0,1),10)")),
 ("digits2-aligned","r6_digits2",dict(M=640,N=576,K=576,typeAB="fp32",typeC="fp32",tol=".001",opB="T",ldb=583,alpha=.25,beta=0)),
 ("digits3-aligned","r6_digits3",dict(M=640,N=576,K=576,typeAB="fp64",typeC="fp64",tol="1e-5",opA="T",lda=649,alpha=.25,beta=.5)),
 ("native-odd-tn","r6_native",dict(M=513,N=521,K=517,typeAB="bf16",typeC="fp32",tol=".03",opA="T",lda=521,ldb=529,ldc=531,alpha=.5,beta=.25)),
 ("skinny-odd","r6_skinny",dict(M=513,N=11,K=517,typeAB="fp64",typeC="fp64",tol="1e-12",opB="T",ldb=523,alpha=-.75,beta=.25)),
 ("split-odd","r6_split",dict(M=1537,N=23,K=4099,typeAB="bf16",typeC="bf16",tol=".03",opA="T",lda=1543,opB="T",ldb=4105,ldc=29,alpha=.5,beta=.25)),
 ("batch-odd","r6_batch",dict(M=129,N=123,K=67,typeAB="fp16",typeC="fp32",tol=".01",batch=32,lda=73,ldb=129,ldc=131,alpha=.125,beta=.25)),
]
QUOTA=("qosmaxsubmitjobperuserlimit","qosmaxjobsperuserlimit","job violates accounting/qos policy")
def candidate_stop_reason(row):
    """Return stop reason for candidate failures; baseline status is not a stop."""
    x=row.get("new",{})
    if row.get("guard_fallback"): return "fallback/path-guard"
    if x.get("status") in ("WA","TLE"): return "candidate-"+x["status"]
    if x.get("trace_status") in ("WA","TLE"): return "trace-"+x["trace_status"]
    if x and x.get("trace_exit",0)!=0: return "trace-exit"
    if row.get("exit",0)!=0: return "candidate-exit"
    if not x: return "missing/invalid candidate result"
    if not row.get("valid") and not row.get("base"):
        return "invalid candidate pair"
    return ""
def quota_output(text): return any(q in text.lower() for q in QUOTA)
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
    if quota_output(log.read_text(errors="replace")):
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
    p.add_argument("--stage",choices=("all","screen","regression","independent","profile","stability"),default="all")
    p.add_argument("--baseline",type=Path);p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha");p.add_argument("--case-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--case",action="append");p.add_argument("--mode",action="append")
    p.add_argument("--repeat",type=int,choices=(1,3,5),default=3)
    p.add_argument("--nvcc",default="nvcc");p.add_argument("--stop-state",type=Path);p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert summarize([])=={"all_ac":False}
        assert len(EXPERIMENTS)==14 and len(PROFILE)==13
        print("R6 runner plan self-test OK");return 0
    if not a.out:p.error("--out required")
    stages=["stability","screen","independent","regression","profile"] if a.stage=="all" else [a.stage]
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
    stopfile=a.stop_state.resolve() if a.stop_state else out.parent/"stopped_modes.json"
    try: stopped=json.loads(stopfile.read_text()) if stopfile.exists() else {}
    except (ValueError,OSError) as e: raise SystemExit("invalid stop-state: "+str(e))
    if not isinstance(stopped,dict): raise SystemExit("invalid stop-state schema")
    def save_stops():
        stopfile.parent.mkdir(parents=True,exist_ok=True)
        stopfile.write_text(json.dumps(stopped,indent=2)+"\n")
    def stopped_mode(mode): return mode in stopped

    def pair(mode,c,f,pattern,n,dest,trial_offset=0):
        rr=[];dest.mkdir(parents=True,exist_ok=False)
        for i in range(1,n+1):
            log=dest/("pair%d.log"%i)
            pair_script=STABILITY_PAIR if a.stage=="stability" else PAIR
            rc=run(slurm+["bash","-c",pair_script,"_",str(base),str(new),"r4_submit",mode,str(f),str(i+trial_offset),str(log.with_suffix(".gpu.csv"))],log)
            row=dict(mode=mode,case=c,trial=i,valid=False,exit=rc,log=str(log),case_sha256=sha256(f))
            try:
                b,x,num,tr=parse_pair(log.read_text(errors="replace"))
                matched=not pattern or all(re.fullmatch(pattern,v) for v in x["paths"])
                row.update(base=b,new=x,expected_path=matched,valid=rc==0 and num and tr and matched and b["case"]==c and x["case"]==c and b["ms"]>0 and x["ms"]>0)
                row["guard_fallback"]=not matched
            except ValueError as e:
                row["reason"]=str(e)
                # Preserve candidate timing verdict from fail-fast partial pairs.
                text=log.read_text(errors="replace")
                candidate_block=re.split(r"^@@RUN TIMING new\s*$",text,flags=re.M)
                if len(candidate_block)>1:
                    candidate_block=candidate_block[1].split("@@PAIR_STOP",1)[0].split("@@RUN",1)[0]
                    partial=RESULT.findall(candidate_block)
                    if len(partial)==1:
                        case_id,status,error,ms,limit,memory=partial[0]
                        try:
                            row["new"]={"case":case_id,"status":status,"error":float(error),"ms":float(ms),"limit":float(limit),"memory":float(memory),"paths":sorted(set(PATH_RE.findall(candidate_block)))}
                        except ValueError: pass
            rr.append(row);rows.append(row)
            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\n")
            reason=candidate_stop_reason(row)
            if reason:
                stopped[mode]={"case":c,"reason":reason,"log":str(log)};save_stops()
            # Baseline TLE is retained evidence, not a candidate stop. Pair scores are unavailable.
            if reason or not row["valid"] or row["base"]["status"]!="AC" or row["new"]["status"]!="AC":break
        return summarize(rr) if len(rr)==n else {"all_ac":False}
    def selected(c,mode):return mode not in stopped and (not a.case or c in a.case) and (not a.mode or mode in a.mode)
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
        capture_text=(d/"capture.log").read_text(errors="replace") if (d/"capture.log").exists() else ""
        capture_results=RESULT.findall(capture_text)
        capture_paths=set(PATH_RE.findall(capture_text))
        expected=next(pat for m,_,pat in EXPERIMENTS if m==mode)
        capture_ok=(len(capture_results)==1 and capture_results[0][0]==c and capture_results[0][1]=="AC"
                    and bool(capture_paths) and all(re.fullmatch(expected,x) for x in capture_paths))
        reports=list(d.glob("capture.ncu-rep*")) if kind=="ncu" else list(d.glob("capture.nsys-rep"))
        row=dict(case=c,mode=mode,kind=kind,kernel=kernel,exit=rc,report=str(reports[0]) if len(reports)==1 else "",
                 capture_case=capture_results[0][0] if len(capture_results)==1 else "",
                 capture_status=capture_results[0][1] if len(capture_results)==1 else "missing",
                 observed_paths="|".join(sorted(capture_paths)))
        if not capture_ok:
            if len(capture_results)==1 and capture_results[0][1] in ("WA","TLE"):
                capture_reason="capture-"+capture_results[0][1]
            elif capture_paths and not all(re.fullmatch(expected,x) for x in capture_paths):
                capture_reason="fallback/path-guard"
            else: capture_reason="capture-gate-failure"
            row["capture_gate"]=capture_reason
            profiles.append(row);write_csv(out/"profile_status.csv",profiles)
            stopped[mode]={"case":c,"reason":capture_reason,"log":str(d/"capture.log")};save_stops()
            return False
        if len(reports)==1:
            if kind=="ncu":row["export_exit"]=run(["ncu","--import",str(reports[0]),"--csv","--page","raw"],d/"metrics.csv",180)
            else:
                row["stats_exit"]=run(["nsys","stats","--report","cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum","--format","csv",str(reports[0])],d/"stats.csv",240)
                db=d/"capture.sqlite"
                if not db.exists():row["export_exit"]=run(["nsys","export","--type","sqlite","--output",str(db),str(reports[0])],d/"export.log",240)
                if db.exists():row["analysis_exit"]=run([sys.executable,str(ROOT/"scripts/r1_timeline_sqlite.py"),"--db",str(db),"--case",c,"--out",str(d)],d/"analysis.log",120)
        profiles.append(row);write_csv(out/"profile_status.csv",profiles)
        # Any profiler/capture/export error stops this mode's remaining profiles
        # and all later stages, while leaving its report/log evidence intact.
        failed = (rc != 0 or len(reports) != 1)
        for k in ("export_exit","stats_exit","analysis_exit"):
            if k in row and row[k] != 0: failed = True
        if failed:
            stopped[mode]={"case":c,"reason":"profiler-"+kind+"-failure","log":str(d)};save_stops()
        return not failed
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
        elif stage=="stability":
            rr=[]
            for c,mode,pat in (("a04","r5_native","^r5_native_direct$"),("a04","r6_native","^r6_native64$"),("a14","r5_workspace","^r5_workspace$"),("a17","r5_workspace","^r5_workspace$")):
                if not selected(c,mode):continue
                for i in range(a.repeat):
                    z=pair(mode,c,cases/(c+".case"),pat,1,out/"stability"/c/mode/str(i+1),trial_offset=i)
                    rr.append(dict(case=c,mode=mode,repeat=i+1,**z));write_csv(out/"stability.csv",rr)
                    if stopped_mode(mode):break
        elif stage=="profile":
            for c,mode,kernel in PROFILE:
                if not selected(c,mode):continue
                d=out/"trace"/mode/c;d.mkdir(parents=True)
                log=d/"trace.log"
                rc=run(slurm+["env","PP_GEMM_TRACE=1","PP_GEMM_MODE="+mode,"timeout","45",str(new),str(cases/(c+".case"))],log)
                content=log.read_text(errors="replace")
                paths=set(PATH_RE.findall(content))
                pat=next(pat for m,_,pat in EXPERIMENTS if m==mode)
                found=RESULT.findall(content)
                if rc==0 and paths and all(re.fullmatch(pat,x) for x in paths) and len(found)==1 and found[0][0] == c and found[0][1] == "AC":
                    for k in ("nsys","ncu"):
                        if not profile(c,mode,kernel,k): break
                else:
                    failure="trace-gate-failure"
                    if len(found)==1 and found[0][1] in ("WA","TLE"):
                        failure="trace-"+found[0][1]
                    elif rc!=0: failure="trace-exit"
                    elif paths and not all(re.fullmatch(pat,x) for x in paths): failure="fallback/path-guard"
                    stopped[mode]={"case":c,"reason":failure,"log":str(log)};save_stops()
                    profiles.append(dict(case=c,mode=mode,kind="trace_gate",kernel=kernel,exit=rc,report="",observed_paths="|".join(sorted(paths))))
                    write_csv(out/"profile_status.csv",profiles)
        elif stage=="regression":
            # Independently run R6 keep-only candidate, no baseline/trace gate.
            # A control TLE must not abort all other cases.
            rr=[]
            for i in range(1,33):
                c="a%02d"%i
                # This lane is deliberately independent of candidate stop state and filters.
                log=out/"regression"/(c+".log")
                log.parent.mkdir(parents=True,exist_ok=True)
                rc=run(slurm+["env","-u","PP_GEMM_TRACE","PP_GEMM_MODE=r6_keep","timeout","45",str(new),str(cases/(c+".case"))],log)
                results=RESULT.findall(log.read_text(errors="replace"))
                row=dict(case=c,exit=rc,status="missing")
                if len(results)==1:
                    name,status,error,ms,limit,memory=results[0]
                    row.update(status=status,reported_case=name,error=float(error),ms=float(ms),limit_ms=float(limit),workspace_mib=float(memory))
                rr.append(row);write_csv(out/"regression.csv",rr)
            complete=len(rr)==32 and all(x["exit"]==0 and x["status"]=="AC" and x.get("reported_case")==x["case"] for x in rr)
            z=dict(complete_32_ac=complete,rows=len(rr),ac=sum(x["status"]=="AC" for x in rr))
            if complete:z["new_sum_ms"]=sum(x["ms"] for x in rr)
            (out/"regression.json").write_text(json.dumps(z,indent=2)+"\n")
    print("R6 experiments finished. Inspect individual results; exit is not an AC or promotion verdict.")
    return 0
if __name__=="__main__":sys.exit(main())
