#!/usr/bin/env python3
import json,os,pathlib,subprocess,csv
r=pathlib.Path.home()/'hw4-r1-user-20261207';root=r/'results';base=r/'build/baseline/hw4a'; cases={'a1-native-tensor':{'r1':['a01','a02','a03'],'r1_async64':['a01','a02','a03']},'a2-reduced-precision':{'r1':['a05','a06','a07','a08'],'r1_seg256':['a05','a06','a07','a08']},'a3-fp32-accuracy':{'r1':['a11'],'r1_preconvert':['a11'],'r1_simt128':['a09','a10','a12']},'a4-strict-fp64':{'r1':['a13','a14','a15','a16'],'r1_stream':['a13','a14','a15','a16']},'a5-wide-range-fp64':{'r1':['a17','a18','a19','a20']},'a6-skinny':{'r1':['a22'],'r1_skinny32':['a22']},'a7-irregular':{'r1':['a28'],'r1_split8':['a28']},'a8-batched':{'r1':['a29','a30','a32'],'r1_old_batch':['a29','a30','a32']}}
# Obvious rejected guards are recorded separately; potential runtime fallback is verified by trace.
for branch,modes in cases.items():
 src=r/'source'/branch; exe=r/'build'/branch/'hw4a';bsha=(r/'source/baseline/source.sha').read_text().strip();sha=(src/'source.sha').read_text().strip(); out=root/branch;out.mkdir(parents=True,exist_ok=True)
 if not exe.exists():continue
 for mode,cs in modes.items():
  stopped=False
  for case in cs:
   if stopped:continue
   for phase,trials in [('screen',1),('repeat',3)]:
    d=out/phase/f'{case}-{mode}'; marker=d.parent/(d.name+'.started'); d.parent.mkdir(parents=True,exist_ok=True)
    if marker.exists():
     print('preserve existing',marker,flush=True)
     if phase=='repeat': continue
     pj=d/'pairs.json'; rows=json.loads(pj.read_text()) if pj.exists() else []
     row=rows[0] if rows else {};b=row.get('base',{});n=row.get('new',{});paths=n.get('paths',[])
     if not (row.get('valid') and paths and all(x.startswith('r1_') for x in paths) and b.get('status')=='AC' and n.get('status')=='AC' and n['ms']<b['ms']): break
     continue
    marker.write_text('started\n')
    cmd=['flock',str(pathlib.Path.home()/'hw3-work/coord/nvidia.lock'),'python3','-I',str(src/'scripts/next_round.py'),'--baseline',str(base),'--candidate',str(exe),'--baseline-sha',bsha,'--candidate-sha',sha,'--candidate-mode',mode,'--case-dir',str(r/'build/baseline/testcases'),'--case',case,'--trials',str(trials),'--out',str(d),'--slurm-arg=--nodelist=gpu4']
    with (d.parent/(d.name+'.driver.log')).open('w') as f:rc=subprocess.run(cmd,cwd=r/'build/baseline',stdout=f,stderr=subprocess.STDOUT).returncode
    (d.parent/(d.name+'.exit')).write_text(str(rc)+'\n');print(branch,mode,case,phase,'rc',rc,flush=True)
    pj=d/'pairs.json'; rows=json.loads(pj.read_text()) if pj.exists() else []
    if any((row.get(k) or {}).get('status') not in ('AC','TLE',None) for row in rows for k in ('base','new')):stopped=True;print('STOP WA',branch,mode,case,flush=True)
    if phase=='screen':
     row=rows[0] if rows else {}; b=row.get('base',{});n=row.get('new',{});paths=n.get('paths',[]);actual=bool(paths) and all(x.startswith('r1_') for x in paths)
     improved=bool(row.get('valid') and actual and b.get('status')=='AC' and n.get('status')=='AC' and n['ms']<b['ms'])
     if not improved or stopped:break
