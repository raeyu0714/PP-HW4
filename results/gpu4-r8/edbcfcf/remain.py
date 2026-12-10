#!/usr/bin/env python3
import json,subprocess,sys
from pathlib import Path
r=Path.home()/'hw4-r8-edbcfcf'; out=r/'remaining'; out.mkdir(exist_ok=True)
base=Path.home()/'hw4-r7-64cf95d/build/hw4a'; new=r/'build/hw4a'; cases=r/'build/testcases'; sha='edbcfcff60480aeb0dec41e4ce6e9de17b1ca3d9'
stopped=set(); modes={'r8_tma_linear':'a13 a14 a16 a17 a20','r8_native_linear':'a01 a02 a03 a04 a23','r6_x4':'a14 a17 a20','r7_prefetch':'a16','r6_native':'a04 a23 a26','r6_split':'a28','r6_batch':'a29 a30 a31 a32'}
def run(stage,mode,case,repeat=3):
 state=subprocess.run(['sinfo','-h','-p','nvidia','-o','%a'],capture_output=True,text=True)
 if state.returncode or state.stdout.strip()!='up': print('PARTITION STOP',state.stdout,state.stderr,flush=True);sys.exit(2)
 dest=out/(stage+'-'+mode+'-'+case);cmd=['python3',str(r/'scripts/r8_bench.py'),'--stage',stage,'--baseline',str(base),'--candidate',str(new),'--candidate-sha',sha,'--case-dir',str(cases),'--out',str(dest),'--mode',mode,'--case',case,'--repeat',str(repeat)]
 print('RUN',stage,mode,case,flush=True); rc=subprocess.run(cmd).returncode
 if rc:print('GLOBAL STOP rc',rc,flush=True);sys.exit(rc)
 pf=dest/'pairs.json'
 if pf.exists():
  for x in json.loads(pf.read_text()):
   y=x.get('new',{}); fail=x.get('guard_fallback') or y.get('status') in ('WA','TLE') or not x.get('valid')
   if fail:stopped.add(mode);print('MODE STOP',mode,case,x.get('reason'),y.get('status'),flush=True);break
 (out/'stopped.json').write_text(json.dumps(sorted(stopped),indent=2))
for m,cs in modes.items():
 for c in cs.split():
  if m not in stopped:run('screen',m,c)
for m,c in [('r6_native','a04'),('r6_addr','a13'),('r7_prefetch','a16')]:
 if m not in stopped:run('stability',m,c,5)
for m,c in [('r7_prefetch','a16'),('r6_native','a04')]:
 if m not in stopped:run('profile',m,c)
print('FINISHED',sorted(stopped),flush=True)
