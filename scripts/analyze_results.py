#!/usr/bin/env python3
"""Analyze PP-HW4 logs and official key=value cases without inventing results."""
import argparse, csv, math, re, sys
from pathlib import Path

RESULT=re.compile(r"\bRESULT\s+case=(\S+)\s+status=(\S+)\s+err=(\S+).*?\s+time_ms=(\S+)\s+limit_ms=(\S+)")
TRACE=re.compile(r"PP_GEMM\s+path=([^\s]+)(?:\s+split=(\d+))?")
ATTR=re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([^\s#]+)")
FIELDS=["case","category","mode","trial","M","N","K","typeAB","typeC","tol","time_limit_ms","opA","opB","batch","alpha","beta","status","accuracy","max_error","time_ms","useful_tflops","logical_gb_s","dispatch","split","dispatch_uncertainty","timeout","log_state","malformed","timing_log","trace_log","timing_exit","trace_exit"]
SIZES={"fp16":2,"half":2,"bf16":2,"fp32":4,"float":4,"fp64":8,"double":8}

def read_attrs(path):
 a={}
 for line in Path(path).read_text(errors="replace").splitlines(): a.update(ATTR.findall(line))
 aliases={"type":"typeAB","dtype":"typeAB","time_limit":"time_limit_ms","limit_ms":"time_limit_ms","transposeA":"opA","transposeB":"opB"}
 for old,new in aliases.items():
  if old in a and new not in a:a[new]=a[old]
 for k,v in (("batch","1"),("opA","N"),("opB","N"),("alpha","1"),("beta","0")):a.setdefault(k,v)
 return a

def read_log(path):
 if not path or not Path(path).is_file():return "",None,False,False,"missing"
 p=Path(path);text=p.read_text(errors="replace");match=RESULT.search(text)
 timeout=bool(re.search(r"TIMEOUT|timed out|TIME LIMIT|DUE TO TIME LIMIT|exit code 124|signal 9",text,re.I))
 ex=sidecar(p)
 started=Path(str(p)+".started").exists()
 state="finished" if ex!="" else ("in-progress" if started else "unmarked")
 return text,match,timeout,bool(text.strip() and not match and not timeout and "RESULT" in text),state

def sidecar(path):
 try:return Path(str(path)+".exit").read_text().strip()
 except (OSError,TypeError):return ""

def analyze(case,attrs,timing=None,trace=None,mode="auto",trial=""):
 attrs={**{"batch":"1","opA":"N","opB":"N","alpha":"1","beta":"0"},**attrs}
 tt,res,tle,bad,state=read_log(timing);tr,_,tr_tle,_,tr_state=read_log(trace)
 paths=TRACE.findall(tr); unique=list(dict.fromkeys(paths));mixed=len(unique)>1
 dispatch=";".join(x[0] for x in unique); split=";".join(x[1] for x in unique)
 err=res.group(3) if res else ""; tm=res.group(4) if res else ""
 reported=res.group(2) if res else ""
 # Driver AC means all its checks passed. TLE is successful only with explicit AC RESULT.
 status=reported if res else ("TLE" if tle or tr_tle else "MISSING")
 accuracy="pass" if reported in ("AC","TLE") else ("fail" if reported in ("WA","RE","IE") else "unknown")
 try:
  M,N,K=(int(attrs[x]) for x in ("M","N","K"));b=int(attrs.get("batch",1));t=float(tm)
  tf=f"{2*M*N*K*b/(t*1e9):.9g}" if t>0 else ""
  ab=SIZES.get(attrs.get("typeAB","").lower());cb=SIZES.get(attrs.get("typeC","").lower());beta=float(attrs.get("beta","0"))
  gb=f"{(b*(M*K+K*N)*ab+b*M*N*cb*(1+(beta!=0)))/(t*1e6):.9g}" if ab and cb and t>0 else ""
 except (ValueError,KeyError,ZeroDivisionError):tf=gb=""
 if mixed:unc="multiple dispatch paths: mixed/uncertain"
 elif unique:unc="none"
 elif trace and tr_state=="in-progress":unc="trace in progress; dispatch uncertain"
 elif tr_tle:unc="trace timed out; dispatch unknown"
 else:unc="trace missing or no path; dispatch unknown"
 malformed=str(bool((tt.strip() and not res and not tle and "RESULT" in tt) or (tr.strip() and not paths))).lower()
 return {**{f:attrs.get(f,"") for f in FIELDS},"case":case,"mode":mode,"trial":trial,"status":status,"accuracy":accuracy,"max_error":err,"time_ms":tm,"useful_tflops":tf,"logical_gb_s":gb,"dispatch":dispatch,"split":split,"dispatch_uncertainty":unc,"timeout":str(tle or tr_tle).lower(),"log_state":state if state!="missing" else tr_state,"malformed":malformed,"timing_log":str(timing or ""),"trace_log":str(trace or ""),"timing_exit":sidecar(timing),"trace_exit":sidecar(trace)}

def case_rows(case_dir,results_dir,mode="auto"):
 rows=[]
 for c in sorted(Path(case_dir).glob("a*.case")):
  cid=c.stem;base=Path(results_dir);timing=base/f"{cid}-timing.log";trace=base/f"{cid}-trace.log"
  rows.append(analyze(cid,read_attrs(c),timing if timing.exists() else None,trace if trace.exists() else None,mode))
 return rows

def log_rows(logs,case_dir=None):
 cases={p.stem:read_attrs(p) for p in Path(case_dir).glob("a*.case")} if case_dir else {}
 groups={}
 for path in map(Path,logs):
  m=re.match(r"(.+?)\.(.+?)\.(timing|trace)\.(\d+)\.log$",path.name)
  if m:
   case,mode,kind,trial=m.groups();groups.setdefault((case,mode,trial),{})[kind]=path
 rows=[]
 for (case,mode,trial),pair in sorted(groups.items()):
  rows.append(analyze(case,cases.get(case,{"batch":"1","opA":"N","opB":"N","alpha":"1","beta":"0"}),pair.get("timing"),pair.get("trace"),mode,trial))
 return rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("logs",nargs="*");p.add_argument("--case-dir");p.add_argument("--results-dir");p.add_argument("--mode",default="auto");p.add_argument("-o","--output",default="-");a=p.parse_args()
 if a.case_dir and a.results_dir:rows=case_rows(a.case_dir,a.results_dir,a.mode)
 elif a.logs:rows=log_rows(a.logs,a.case_dir)
 else:p.error("provide --case-dir and --results-dir, or ablation log paths")
 out=sys.stdout if a.output=="-" else open(a.output,"w",newline="")
 try:w=csv.DictWriter(out,fieldnames=FIELDS,extrasaction="ignore");w.writeheader();w.writerows(rows)
 finally:
  if out is not sys.stdout:out.close()
if __name__=="__main__":main()
