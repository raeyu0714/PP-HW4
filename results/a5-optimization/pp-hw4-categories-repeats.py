#!/usr/bin/env python3
import csv,os,pathlib,subprocess
root=pathlib.Path.home()/'hw4-category-study-8d0333d'; exp=root/'experiment'; rows=list(csv.DictReader((root/'screen.csv').open()));eligible=[x for x in rows if x['valid']=='1'];print('eligible',len(eligible),flush=True)
for row in eligible:
 branch,c,m=(row[x] for x in ('branch','case','mode'));out=root/'results'/branch/'repeats'/f'{c}-{m}';out.mkdir(parents=True,exist_ok=True)
 if (out/'.started').exists():print('preserve existing',out,flush=True);continue
 (out/'.started').write_text('started\n');env=os.environ.copy();env.update(OUT_DIR=str(out),TRIALS='3',CASE_FILTER=c,MODE_FILTER=m)
 cmd=['flock',str(pathlib.Path.home()/'hw3-work/coord/nvidia.lock'),'bash',str(root/'branches'/branch/'scripts/category_bench.sh')]
 with (out/'driver.log').open('w') as f:rc=subprocess.run(cmd,cwd=exp,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 (out/'.exit').write_text(str(rc)+'\n');print(branch,c,m,'exit',rc,flush=True)
