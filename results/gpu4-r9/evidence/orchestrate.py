#!/usr/bin/env python3
import json,subprocess,sys
from pathlib import Path
r=Path.home()/'hw4-r9-f213ef2'; out=r/'controlled';out.mkdir(exist_ok=True)
base=Path.home()/'hw4-r82-b9c6542/build/hw4a';new=r/'build/hw4a';cases=r/'build/testcases';sha='f213ef2ad2fa5d4bdc55011a4e3454015bcd1419'
plans={'r9_reuse_full':'a05 a06 a07','r9_reuse_seg':'a08','r9_direct_full':'a05 a06 a07','r9_direct_seg':'a08','r9_crt64':'a09 a10 a11 a12','r9_crt_exact64':'a09 a10 a11 a12','r9_mixed64':'a09 a10 a11 a12','r9_mixed_kahan':'a09 a10 a11 a12','r9_crt_bound':'a13 a14 a15 a16 a17 a18 a19 a20','r9_crt_exact':'a13 a14 a15 a16 a17 a18 a19 a20','r9_pairk':'a14 a17 a20'}
stopped=set();seen=set()
def run(stage,mode,case,repeat=3):
 p=subprocess.run(['sinfo','-h','-p','nvidia','-o','%a'],capture_output=True,text=True)
 if p.returncode or p.stdout.strip()!='up':print('PARTITION STOP',p.stdout,p.stderr,flush=True);sys.exit(2)
 dest=out/(stage+'-'+mode+'-'+case);cmd=['python3',str(r/'scripts/r9_bench.py'),'--stage',stage,'--baseline',str(base),'--candidate',str(new),'--candidate-sha',sha,'--case-dir',str(cases),'--out',str(dest),'--mode',mode,'--case',case,'--repeat',str(repeat)]
 print('RUN',stage,mode,case,flush=True);rc=subprocess.run(cmd).returncode
 if rc:print('GLOBAL STOP',rc,flush=True);sys.exit(rc)
 pf=dest/'pairs.json'
 if pf.exists():
  for x in json.loads(pf.read_text()):
   y=x.get('new',{});status=y.get('status');paths=y.get('paths',[])
   if x.get('valid') and status=='AC' and x.get('expected_path'):seen.add((mode,case))
   if status in ('WA','TLE','RE','ERROR') or (x.get('exit',0)!=0 and not x.get('guard_fallback')):
    stopped.add(mode);print('MODE STOP',mode,case,status,x.get('reason'),flush=True);break
 (out/'state.json').write_text(json.dumps({'stopped':sorted(stopped),'observed_pass':[list(x) for x in sorted(seen)]},indent=2))
for m,cs in plans.items():
 for c in cs.split():
  if m not in stopped:run('screen',m,c)
for m,c in [('r9_reuse_full','a07'),('r9_direct_full','a07'),('r9_reuse_full','a05')]:
 if m not in stopped and (m,c) in seen:run('stability',m,c,5)
for c in [f'a{i:02d}' for i in range(1,33)]:run('regression','r82_keep',c,1)
profiles=[('r82_keep','a05'),('r82_keep','a07'),('r82_keep','a08'),('r82_keep','a09'),('r82_keep','a11'),('r82_keep','a17'),('r9_reuse_full','a05'),('r9_reuse_full','a07'),('r9_direct_full','a05'),('r9_direct_seg','a08'),('r9_crt64','a09'),('r9_crt_exact64','a09'),('r9_mixed64','a11'),('r9_mixed_kahan','a09'),('r9_crt_bound','a17'),('r9_crt_exact','a17'),('r9_pairk','a17')]
for m,c in profiles:
 if m not in stopped and (m=='r82_keep' or (m,c) in seen):run('profile',m,c)
print('FINISHED',sorted(stopped),flush=True)
