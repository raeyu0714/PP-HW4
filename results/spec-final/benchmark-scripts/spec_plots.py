#!/usr/bin/env python3
"""Report-ready CSV roofline inputs and optional PNGs.
FLOPs are useful algorithmic operations, not the expanded low-precision work.
Bandwidth is compulsory logical bytes / time, not hardware DRAM counters.
"""
import argparse,csv,math,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);a=p.parse_args()
root=a.out
def load(name):
    f=root/name
    return list(csv.DictReader(f.open())) if f.exists() else []
def num(r,k):
    try:
        x=float(r[k]);return x if math.isfinite(x) else None
    except (ValueError,TypeError,KeyError):return None
def peak(r):
    path=r.get('paths','').lower();dt=r.get('dtype')
    # Conservative only where route identity identifies the math. Unknown
    # or mixed routes stay blank; consult source + trace, not storage alone.
    if not path or '|' in path:return '',None
    if re.search(r'int8|crt|r18_wide|r18_padded|r1_int|fused_int|adaptive_int',path):return 'INT8 Tensor',838.
    if re.search(r'fp64|skinny16|gemv',path) and dt=='fp64':return 'FP64 CUDA',1.6
    if 'tf32' in path:return 'TF32 Tensor',104.8
    if re.search(r'half|mixed|scaled',path):return 'FP16 Tensor FP32 accum',209.5
    if re.search(r'native|ptx',path) and dt in ('fp16','bf16'):return 'FP16/BF16 Tensor FP32 accum',209.5
    if re.search(r'fp32|simt',path) and dt=='fp32':return 'FP32 CUDA',104.8
    return '',None
rows=load('public_summary.csv')
roof=[]
for r in rows:
    if not r.get('case','').startswith('a'):continue
    ai=num(r,'arithmetic_intensity'); perf=num(r,'effective_tflops');bw=num(r,'logical_gbs')
    name,cap=peak(r)
    # Fraction of peak is useful throughput / physical arithmetic peak,
    # not actual utilization for multi-product or CRT paths.
    roof.append(dict(case=r['case'],category=r['category'],dtype=r['dtype'],path=r.get('paths',''),
        intensity=ai,effective_tflops=perf,logical_gbs=bw,peak_unit=name,peak_tops_or_tflops=cap,
        useful_over_peak=perf/cap if cap and perf is not None else '',
        logical_bw_over_peak=bw/1792 if bw is not None else '',
        roofline_bound=min(cap,ai*1.792) if cap and ai else ''))
if roof:
    with (root/'roofline.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(roof[0]));w.writeheader();w.writerows(roof)
sweeps=load('sweep_summary.csv')
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    (root/'plot_note.txt').write_text('matplotlib not installed; CSV data retained. Run this script where matplotlib is installed.\n')
    raise SystemExit(0)
if roof:
    fig,ax=plt.subplots(figsize=(8,5))
    x=[10**(i/8) for i in range(-24,41)]
    for label,p in [('FP64',1.6),('FP32/TF32',104.8),('FP16/BF16',209.5),('FP8',419),('INT8',838)]:
        ax.plot(x,[min(p,1.792*v) for v in x],label=label,alpha=.65)
    for cats,marker,label in [({'A1','A2','A3','A4','A5'},'o','Square'),({'A6'},'s','Skinny')]:
        rr=[r for r in roof if r['category'] in cats and r['intensity'] and r['effective_tflops']]
        ax.scatter([r['intensity'] for r in rr],[r['effective_tflops'] for r in rr],marker=marker,label=label)
        for r in rr:ax.annotate(r['case'],(r['intensity'],r['effective_tflops']),fontsize=7)
    ax.set(xscale='log',yscale='log',xlabel='Logical arithmetic intensity (FLOP/byte)',ylabel='Useful throughput (TFLOP/s)',title='RTX 5090 logical roofline (1792 GB/s)')
    ax.grid(True,which='both',alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/'roofline.png',dpi=180);plt.close(fig)
for stage,xkey,ykey,xlabel,ylabel in [('tol','tol','ms','Tolerance','Time (ms)'),('skinny','N','logical_gbs','Small dimension N','Logical bandwidth (GB/s)')]:
    rr=[r for r in sweeps if r['stage']==stage and num(r,xkey) and num(r,ykey)]
    if not rr:continue
    rr.sort(key=lambda r:num(r,xkey))
    fig,ax=plt.subplots(figsize=(7,4));ax.plot([num(r,xkey) for r in rr],[num(r,ykey) for r in rr],'o-')
    for r in rr:ax.annotate(r.get('paths','')[:30],(num(r,xkey),num(r,ykey)),fontsize=7,rotation=20)
    ax.set(xscale='log',xlabel=xlabel,ylabel=ylabel,title=stage+' sweep, default dispatch')
    ax.grid(True,alpha=.25);fig.tight_layout();fig.savefig(root/(stage+'_sweep.png'),dpi=180);plt.close(fig)
