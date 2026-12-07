#!/usr/bin/env python3
"""Run resumable stage-3 batches inside a caller-held GPU allocation; never calls srun."""
import argparse,csv,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import run_stage2 as common
ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/"ablations-stage3.tsv";CORRECT={"AC","TLE"};PHASES=("ptx","precision","integer","regression","auto3")
TARGETS={**common.TARGETS,"reg":{"reg_fp64"},"v3_ptx_scalar":{"v3_ptx_scalar"},"v3_ptx_ldmatrix":{"v3_ptx_ldmatrix"},"v3_ptx_vector":{"v3_ptx_vector"},"v3_ptx_swizzle":{"v3_ptx_swizzle"},"v3_ptx_async":{"v3_ptx_async"},"v3_scaled":{"v3_scaled"},"v3_scaled_async":{"v3_scaled_async"},"v3_mixed3":{"v3_mixed3"},"v3_int6":{"v3_int6"},"v3_int7":{"v3_int7"},"v3_int8":{"v3_int8"},"v3_adaptive_int":{"v3_adaptive_int6","v3_adaptive_int7","v3_adaptive_int8"},"v3_fp32_4x4":{"v3_fp32_4x4"},"v3_tf32":{"v3_tf32"},"auto3":{"v3_ptx_async","v3_small_fp32","v3_fp32_4x4","v3_scaled_async","v3_mixed3","v3_adaptive_int6","v3_adaptive_int7","v3_adaptive_int8","v3_fallback_fp64","skinny_cols_fp64","skinny_dot_fp64","v2_native32","v2_native64","v2_scaled_half","v2_mixed3","v2_mixed4","v2_int8_8","v2_tiled_split_fp32","v2_tiled_split_fp64","v2_fp32"}}
def load_rows(path):
 with path.open(newline="") as f:r=list(csv.DictReader(f,delimiter="\t"))
 keys=["phase","mode","case","path"]
 if not r or not r[0] or list(r[0])!=keys or any(None in x or any(not x[k] for k in keys) for x in r):raise ValueError("malformed stage-3 TSV rows/header")
 if [x["case"] for x in r if x["phase"]=="auto3"]!=[f"a{i:02d}" for i in range(1,33)]:raise ValueError("auto3 must contain exact ordered IDs a01..a32")
 if any(x["path"]!=f"testcases/{x['case']}.case" for x in r):raise ValueError("case path does not match case ID")
 return r
def valid(path,case):
 s,c,t=common.result(path);return s in CORRECT and c==case and t is not None and t>0
def path_ok(mode,path):
 labels=common.trace_paths(path);want=TARGETS.get(mode,set());return bool(want and labels&want and labels<=want),labels
def outcome(row,out):
 t=out/f"{row['case']}.{row['mode']}.timing.1.log";p=out/f"{row['case']}.{row['mode']}.trace.1.log"
 if not valid(t,row['case']):return False,"official result not AC/TLE; WA/RE/timeout/unknown blocked"
 if not path_ok(row['mode'],p)[0]:return False,"intended non-fallback path missing"
 return True,"correct official result and intended path"
def execute(row,kind,case,out,exe,deadline,margin,held,trial=1):
 log=out/f"{row['case']}.{row['mode']}.{kind}.{trial}.log"
 if any(Path(str(log)+s).exists() for s in ("",".started",".exit")):return "existing",log
 if not held:return "caller has not declared GPU allocation lock held",None
 if kind=="trace":
  t=out/f"{row['case']}.{row['mode']}.timing.1.log";txt=t.read_text(errors="replace") if t.exists() else ""
  if not valid(t,row['case']) or common.TIMEOUT.search(txt):return "trace blocked: timing is not AC/TLE or is timeout",None
 budget=int(deadline-time.monotonic()-margin)
 if budget<1:return "allocation safety margin reached",None
 log.parent.mkdir(parents=True,exist_ok=True);Path(str(log)+".started").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"));env=os.environ.copy();env["PP_GEMM_MODE"]=row["mode"]
 if kind=="trace":env["PP_GEMM_TRACE"]="1"
 else:env.pop("PP_GEMM_TRACE",None)
 with log.open("x") as f:
  try:rc=subprocess.run([str(exe),str(case)],cwd=exe.parent,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=budget).returncode
  except subprocess.TimeoutExpired:rc=124;f.write(f"\nBATCH_TIMEOUT after {budget}s\n".encode())
 Path(str(log)+".exit").write_text(f"{rc}\n");s,c,_=common.result(log);return ("completed" if s and c==row['case'] else f"exit={rc}; missing/mismatched RESULT"),log
def baseline_for(row,out,stage1=None):
 if row["mode"].startswith("v3_int") or row["mode"]=="v3_adaptive_int":
  reg=out/f"{row['case']}.reg.timing.1.log"
  return reg if valid(reg,row["case"]) else None
 names=([f"{row['case']}.v2_scaled32.timing.1.log"] if row['mode'] in {'v3_scaled','v3_scaled_async'} else [f"{row['case']}.v2_fp32.timing.1.log"] if row['mode']=='v3_fp32_4x4' else [f"{row['case']}.v2_mixed3_full.timing.1.log"] if row['mode']=='v3_mixed3' else [f"{row['case']}.v2_native32.timing.1.log"] if row['mode'].startswith('v3_ptx_') else [f"{row['case']}.auto.timing.1.log",f"{row['case']}.auto2.timing.1.log"])
 for name in names:
  p=out/name
  if valid(p,row['case']):return p
 if stage1 and stage1.is_file():
  from run_stage2_batch import stage1_baseline
  status,elapsed=stage1_baseline(stage1,row['case'])
  if status in CORRECT and elapsed and elapsed>0:
   return (status,elapsed)
 return None
def repeat_ok(row,out,baseline):
 ok,_=outcome(row,out)
 candidate=common.result(out/f"{row['case']}.{row['mode']}.timing.1.log")[2]
 if row["mode"].startswith("v3_int") or row["mode"]=="v3_adaptive_int":
  baseline=out/f"{row['case']}.reg.timing.1.log"
 if row['mode']=='auto3' and any('fallback' in x for x in common.trace_paths(out/f"{row['case']}.auto3.trace.1.log")):return False
 if isinstance(baseline,tuple):
  status,reference=baseline
  return bool(ok and status in CORRECT and candidate is not None and candidate<reference)
 return bool(ok and baseline and valid(baseline,row['case']) and candidate is not None and candidate<common.result(baseline)[2])
def run_phase(a,rows,exe,deadline):
 out=a.out;out.mkdir(parents=True,exist_ok=True);idx=out/"index.tsv"
 if not idx.exists():idx.write_text("phase\tmode\tcase\tkind\tstatus\tlog\n")
 blocked=out/f"{a.phase}.blocked.tsv"
 if blocked.exists():blocked.unlink()
 def block(row,why):
  with blocked.open("a") as f:f.write(f"{row['mode']}\t{row['case']}\t{why}\n")
 def logrow(row,kind,status,path):
  with idx.open("a") as f:f.write(f"{a.phase}\t{row['mode']}\t{row['case']}\t{kind}\t{status}\t{path}\n")
 for row in rows:
  case=a.cases/row['path']
  if not case.is_file():block(row,f"missing case {case}");continue
  timing=out/f"{row['case']}.{row['mode']}.timing.1.log";trace=out/f"{row['case']}.{row['mode']}.trace.1.log"
  if a.phase=="ptx" and row['mode'].startswith("v3_ptx_"):
   sequence=["v3_ptx_scalar","v3_ptx_ldmatrix","v3_ptx_vector","v3_ptx_swizzle","v3_ptx_async"]
   i=sequence.index(row['mode'])
   if i:
    prev={"case":row['case'],"mode":sequence[i-1]};prevok,reason=outcome(prev,out)
    if not prevok:block(row,f"prior PTX mode {prev['mode']} gate: {reason}");continue
  if a.phase=="integer" and row['mode'].startswith("v3_") and row['case']!="a16":
   gate="a13" if row['case']=="a17" else "a16"
   prev={"case":gate,"mode":row['mode']};prevok,reason=outcome(prev,out)
   regprev=out/f"{gate}.reg.timing.1.log";gt=common.result(out/f"{gate}.{row['mode']}.timing.1.log")[2]
   if not prevok or not valid(regprev,gate) or gt>=common.result(regprev)[2]:block(row,f"integer prerequisite {gate} failed or not faster: {reason}");continue
  if not timing.exists():
   status,log=execute(row,"timing",case,out,exe,deadline,a.margin_seconds,a.lock_held)
   if log is None:block(row,status);return
   logrow(row,"timing",common.result(log)[0],log)
  if not valid(timing,row['case']):block(row,"existing/new result not AC/TLE; retained, no rerun");continue
  if not trace.exists():
   status,log=execute(row,"trace",case,out,exe,deadline,a.margin_seconds,a.lock_held)
   if log is None:block(row,status);return
   logrow(row,"trace",status,log)
  ok,labels=path_ok(row['mode'],trace)
  if not ok:
   block(row,f"existing/new trace lacks exact intended path; labels={sorted(labels)}");continue
  # PTX variants are strictly gated by the preceding PTX variant for the same case.
  if a.phase=="ptx" and row['mode'].startswith("v3_ptx_"):
   sequence=["v3_ptx_scalar","v3_ptx_ldmatrix","v3_ptx_vector","v3_ptx_swizzle","v3_ptx_async"]
   i=sequence.index(row['mode'])
   if i:
    prev={"case":row['case'],"mode":sequence[i-1]};prevok,reason=outcome(prev,out)
    if not prevok:block(row,f"prior PTX mode {prev['mode']} gate: {reason}");continue
  if a.phase=="integer" and row['mode'].startswith("v3_"):
   if row['case']=="a17":
    prev={"case":"a13","mode":row['mode']};prevok,reason=outcome(prev,out)
    if not prevok:block(row,f"a17 requires correct a13: {reason}");continue
   reg=out/f"{row['case']}.reg.timing.1.log";candidate=common.result(timing)[2];baseline=common.result(reg)[2] if valid(reg,row['case']) else None
   if candidate is None or baseline is None or candidate>=baseline:block(row,"candidate not faster than correct same-case reg baseline");continue
  if time.monotonic()>=deadline-a.margin_seconds:return
 if blocked.exists() and blocked.stat().st_size:
  (out/f"{a.phase}.blocked").write_text(f"Blocked cases recorded in {blocked.name}; inspect reasons. Rerun phase to resume known-safe missing work.\n")
 else:(out/f"{a.phase}.complete").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"))
def run_repeats(a,rows,exe,deadline):
 a.out.mkdir(parents=True,exist_ok=True);idx=a.out/"repeat-index.tsv"
 if not idx.exists():idx.write_text("mode\tcase\ttrial\tstatus\tlog\n")
 for row in rows:
  base=baseline_for(row,a.out,a.stage1_csv)
  if not repeat_ok(row,a.out,base):common.record_skip(a.out,row,"repeat excluded: candidate/baseline must be AC/TLE, intended trace, candidate faster");continue
  case=a.cases/row.get("path",f"testcases/{row['case']}.case")
  for trial in range(2,5):
   status,log=execute(row,"timing",case,a.out,exe,deadline,a.margin_seconds,a.lock_held,trial)
   if status=="existing":
    s,c,_=common.result(log)
    if s in CORRECT and c==row['case']:continue
    break
   if log is None: return
   s,c,_=common.result(log)
   with idx.open("a") as f:f.write(f"{row['mode']}\t{row['case']}\t{trial}\t{s or status}\t{log}\n")
   if s not in CORRECT:break
   if time.monotonic()>=deadline-a.margin_seconds:return
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--phase",choices=PHASES,required=True);p.add_argument("--config",type=Path,default=CONFIG);p.add_argument("--cases",type=Path,default=Path("."));p.add_argument("--out",type=Path,default=Path("results/gpu4-stage3"));p.add_argument("--executable",type=Path,default=Path("hw4a"));p.add_argument("--allocation-seconds",type=int,default=300);p.add_argument("--margin-seconds",type=int,default=25);p.add_argument("--lock-held",action="store_true");p.add_argument("--repeat-batch",action="store_true");p.add_argument("--stage1-csv",type=Path);a=p.parse_args()
 if a.allocation_seconds<1 or not 1<=a.margin_seconds<a.allocation_seconds:p.error("invalid allocation budget")
 exe=a.executable.resolve()
 if not exe.is_file():p.error(f"executable missing: {exe}")
 try:
  rows=[r for r in load_rows(a.config) if r['phase']==a.phase];deadline=time.monotonic()+a.allocation_seconds
  (run_repeats if a.repeat_batch else run_phase)(a,rows,exe,deadline);return 0
 except (OSError,ValueError) as e:print(f"error: {e}",file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
