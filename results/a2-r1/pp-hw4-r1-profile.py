#!/usr/bin/env python3
import pathlib,subprocess,os
r=pathlib.Path.home()/'hw4-r1-user-20261207';root=r/'results';home=pathlib.Path.home();jobs=[('a1-native-tensor','a02','r1','native128'),('a1-native-tensor','a02','r1_async64','rectangular_tiles'),('a2-reduced-precision','a05','r1','pack_fast|rectangular_tiles'),('a2-reduced-precision','a08','r1_seg256','pack_fast|rectangular_tiles'),('a3-fp32-accuracy','a11','r1','rectangular_tiles'),('a3-fp32-accuracy','a11','r1_preconvert','convert64|simt_fp32'),('a3-fp32-accuracy','a09','r1_simt128','simt_fp32'),('a4-strict-fp64','a13','r1','compact_warp8'),('a4-strict-fp64','a14','r1_stream','compact_warp8'),('a5-wide-range-fp64','a18','r1','compact_mask'),('a6-skinny','a22','r1','simt_kernel'),('a6-skinny','a22','r1_skinny32','simt_kernel'),('a7-irregular','a28','r1_split8','split_native|split_reduce_kernel'),('a8-batched','a29','r1','batched_direct'),('a8-batched','a30','r1','batched_direct'),('a8-batched','a32','r1','batched_direct')]
for b,c,m,rx in jobs:
 out=root/b/'profile'/f'{c}-{m}';out.mkdir(parents=True,exist_ok=True);marker=out/'.started'
 if marker.exists(): print('preserve',out,flush=True);continue
 marker.write_text('started\n');case=r/'build/baseline/testcases'/f'{c}.case';exe=r/'build'/b/'hw4a'
 shell='''set +e
out=$1; exe=$2; casefile=$3; mode=$4; rx=$5
hostname > "$out/environment.txt"; nvidia-smi >> "$out/environment.txt" 2>&1
export PP_GEMM_MODE="$mode"; unset PP_GEMM_TRACE
ncu --kernel-name-base function --kernel-name "regex:$rx" --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section SchedulerStats --section WarpStateStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --force-overwrite -o "$out/ncu" "$exe" "$casefile" > "$out/ncu.log" 2>&1
echo $? > "$out/ncu.exit"
if [ -f "$out/ncu.ncu-repz" ]; then ncu --import "$out/ncu.ncu-repz" --page details --csv > "$out/ncu.csv" 2> "$out/ncu-import.err"; echo $? > "$out/ncu-import.exit"; fi
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true -o "$out/nsys" "$exe" "$casefile" > "$out/nsys.log" 2>&1; echo $? > "$out/nsys.exit"
if [ -f "$out/nsys.nsys-rep" ];then nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv "$out/nsys.nsys-rep" > "$out/nsys-stats.csv" 2> "$out/nsys-stats.err"; echo $? > "$out/nsys-stats.exit"; fi
'''
 cmd=['flock',str(home/'hw3-work/coord/nvidia.lock'),'srun','--input=none','-p','nvidia','-N1','-n1','--gres=gpu:nvidia:1','--nodelist=gpu4','-t','00:05:00','bash','-c',shell,'_',str(out),str(exe),str(case),m,rx]
 with (out/'slurm.log').open('w') as f:rc=subprocess.run(cmd,cwd=r/'build/baseline',stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
 (out/'slurm.exit').write_text(str(rc)+'\n');print(b,c,m,'slurm',rc,'ncu',(out/'ncu.exit').read_text().strip() if (out/'ncu.exit').exists() else 'missing','nsys',(out/'nsys.exit').read_text().strip() if (out/'nsys.exit').exists() else 'missing',flush=True)
