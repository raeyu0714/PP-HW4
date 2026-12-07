#!/usr/bin/env python3
import pathlib,subprocess
r=pathlib.Path.home()/'hw4-r1-user-20261207';root=r/'results';home=pathlib.Path.home();tmp=r/'nsys-tmp';tmp.mkdir(exist_ok=True)
for out in sorted(root.glob('*/profile/*')):
 branch=out.parent.parent.name;case,mode=out.name.split('-',1); exe=r/'build'/branch/'hw4a'; casefile=r/'build/baseline/testcases'/f'{case}.case';mark=out/'.nsys-retry-started'
 if mark.exists():print('preserve',out,flush=True);continue
 mark.write_text('started\n')
 shell='''set +e
out=$1; exe=$2; casefile=$3; mode=$4; export TMPDIR=$5 PP_GEMM_MODE="$mode"; unset PP_GEMM_TRACE
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true -o "$out/nsys-retry" "$exe" "$casefile" > "$out/nsys-retry.log" 2>&1; echo $? > "$out/nsys-retry.exit"
if [ -f "$out/nsys-retry.nsys-rep" ];then nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv "$out/nsys-retry.nsys-rep" > "$out/nsys-retry-stats.csv" 2> "$out/nsys-retry-stats.err"; echo $? > "$out/nsys-retry-stats.exit"; fi
'''
 cmd=['flock',str(home/'hw3-work/coord/nvidia.lock'),'srun','--input=none','-p','nvidia','-N1','-n1','--gres=gpu:nvidia:1','--nodelist=gpu4','-t','00:05:00','bash','-c',shell,'_',str(out),str(exe),str(casefile),mode,str(tmp)]
 with (out/'nsys-retry-slurm.log').open('w') as f:rc=subprocess.run(cmd,cwd=r/'build/baseline',stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
 (out/'nsys-retry-slurm.exit').write_text(str(rc)+'\n');print(branch,case,mode,'slurm',rc,'nsys',(out/'nsys-retry.exit').read_text().strip() if (out/'nsys-retry.exit').exists() else 'missing',flush=True)
