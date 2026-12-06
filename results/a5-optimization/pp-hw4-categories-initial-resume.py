#!/usr/bin/env python3
import csv,os,pathlib,re,subprocess,sys
root=pathlib.Path.home()/'hw4-category-study-8d0333d'; exp=root/'experiment'; results=root/'results'; manifest=root/'manifest.tsv'
with manifest.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
for row in rows:
 branch,c,m=(row[x] for x in ('branch','case','mode')); out=results/branch/'initial'; log=out/f'{c}.{m}.1.log'
 if log.exists(): continue
 out=results/branch/'initial-extra'/f'{c}-{m}';out.mkdir(parents=True,exist_ok=True)
 if (out/'.started').exists(): print('unknown existing',out,flush=True);continue
 (out/'.started').write_text('started\n');env=os.environ.copy();env.update(OUT_DIR=str(out),TRIALS='1',CASE_FILTER=c,MODE_FILTER=m)
 cmd=['flock',str(pathlib.Path.home()/'hw3-work/coord/nvidia.lock'),'bash',str(root/'branches'/branch/'scripts/category_bench.sh')]
 with (out/'driver.log').open('w') as f: rc=subprocess.run(cmd,cwd=exp,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 (out/'.exit').write_text(str(rc)+'\n'); print(branch,c,m,'exit',rc,flush=True)
 if rc: print('pair error preserved',out,flush=True)
