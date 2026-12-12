#!/usr/bin/env python3
"""Generate a diagnostic-only attn.cu with warp-leader clock64 counters.
Never submit this file. Source is kept unchanged; only the disposable copy is modified.
"""
import argparse
from pathlib import Path
import re

def instrument(src):
    marker='namespace {\nusing ppg::tile::Acc;'
    if src.count(marker)!=1: raise ValueError('unexpected attention source')
    src=src.replace(marker,marker+'''
// Diagnostic counters: total elapsed warp-leader cycles, QK, PV, combined, warps.
__device__ unsigned long long spec_counters[3][5];
''')
    kernels=[('__global__ void forward(', '__global__ void merge_parts(',0),
             ('__global__ void native_pipe(', 'int run_native(',1),
             ('__global__ void attend(', 'int run(pp_attn_desc',2)]
    for start,end,i in kernels:
        a=src.index(start); b=src.index(end,a)
        # The next template declaration belongs to the next function.
        chunk=src[a:b]
        opening=chunk.index('{')
        # Function closes before the next template declaration (or comments).
        depth=0;closing=None
        for n in range(opening,len(chunk)):
            if chunk[n]=='{':depth+=1
            elif chunk[n]=='}':
                depth-=1
                if depth==0:closing=n;break
        if closing is None: raise ValueError('cannot locate function end')
        body=chunk[opening+1:closing]
        for pat,counter in [(r'\btile\.abt\([^;]+\);','spec_qk'),
                            (r'\bTile::ab\([^;]+\);','spec_pv'),
                            (r'\btile\.(?:products|drain)\([^;]+\);','spec_both')]:
            def wrap(m):
                return '{ const auto spec_t=clock64(); '+m.group(0)+' '+counter+'+=clock64()-spec_t; }'
            body,n=re.subn(pat,wrap,body)
            if counter!='spec_both' and n<1:raise ValueError('missing '+counter+' in '+start)
        body='''
    const unsigned long long spec_start=clock64();
    unsigned long long spec_qk=0,spec_pv=0,spec_both=0;
'''+body+f'''
    if((threadIdx.x&31)==0){{
        unsigned long long spec_total=clock64()-spec_start;
        atomicAdd(&spec_counters[{i}][0],spec_total);
        atomicAdd(&spec_counters[{i}][1],spec_qk);
        atomicAdd(&spec_counters[{i}][2],spec_pv);
        atomicAdd(&spec_counters[{i}][3],spec_both);
        atomicAdd(&spec_counters[{i}][4],1ull);
    }}
'''
        chunk=chunk[:opening+1]+body+chunk[closing:]
        src=src[:a]+chunk+src[b:]
    marker='void pp_attn_finalize(){'
    if src.count(marker)!=1:raise ValueError('missing finalize')
    src=src.replace(marker,marker+'''
    unsigned long long stats[3][5]={};
    if(cudaMemcpyFromSymbol(stats,spec_counters,sizeof(stats))==cudaSuccess){
        const char* names[]={"forward","native_pipe","bulk"};
        for(int i=0;i<3;i++)if(stats[i][4])
            std::fprintf(stderr,"SPEC_PHASE kernel=%s total=%llu qk=%llu pv=%llu combined=%llu warps=%llu\\n",
                names[i],stats[i][0],stats[i][1],stats[i][2],stats[i][3],stats[i][4]);
    }else std::fprintf(stderr,"SPEC_PHASE_ERROR counters unavailable\\n");
''')
    return src

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path);p.add_argument('dst',type=Path)
    a=p.parse_args()
    if a.src.resolve()==a.dst.resolve():p.error('refusing to overwrite source')
    if a.dst.exists():p.error('destination already exists')
    a.dst.write_text(instrument(a.src.read_text()))
