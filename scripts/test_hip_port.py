#!/usr/bin/env python3
"""Host-only checks of the HIP port's exact converters and tile/softmax models.
Does not exercise ROCm, GPU synchronization, or rocWMMA.
"""
from pathlib import Path
import math
import random
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]
header=(root/'hip/gemm_device_hip.h').read_text()
# Compile the exact converter bodies, not rewritten Python equivalents.
start=header.index('__device__ __forceinline__ uint16_t bf_write')
end=header.index('__device__ __forceinline__ void store',start)
converters=header[start:end]
program=r'''
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <cstdio>
#define __device__
#define __forceinline__ inline
using std::fabs;using std::isnan;using std::isinf;using std::frexp;using std::ldexp;using std::floor;
''' + converters + r'''
int main(){
    for(unsigned i=0;i<65536;i++){
        uint16_t bits=i;
        if((i&0x7c00)!=0x7c00){
            _Float16 x;
            std::memcpy(&x,&bits,2);
            assert(half_write(double(x))==bits);
        }
        if((i&0x7f80)!=0x7f80){
            uint32_t b=i<<16;float x;
            std::memcpy(&x,&b,4);
            assert(bf_write(double(x))==bits);
        }
    }
    // Exact midpoints, normal/subnormal boundary, and overflow.
    for(unsigned i=0;i<0x7bff;i++){
        uint16_t a=i,b=i+1;_Float16 x,y;
        std::memcpy(&x,&a,2);std::memcpy(&y,&b,2);
        double m=(double(x)+double(y))/2;
        assert(half_write(m)==(i+(i&1)));
        assert(half_write(-m)==(0x8000|(i+(i&1))));
    }
    for(unsigned i=0;i<0x7f7f;i++){
        uint32_t a=i<<16,b=(i+1)<<16;float x,y;
        std::memcpy(&x,&a,4);std::memcpy(&y,&b,4);
        double m=(double(x)+double(y))/2;
        assert(bf_write(m)==(i+(i&1)));
    }
    assert(half_write(65520.)==0x7c00);
    assert(half_write(0x1p-25)==0);
    assert(bf_write(0x1p-134)==0);
    puts("Exact HIP half/BF16 storage converter round-trip and midpoint tests passed");
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/'check'
    subprocess.run(['g++','-std=c++17','-O2','-x','c++','-','-o',str(exe)],input=program,text=True,check=True)
    subprocess.run([str(exe)],check=True)

for m,n,tm,tn in [(32,32,2,2),(32,64,4,2),(64,32,2,4)]:
    tx=n//tn
    points=[(t//tx*tm+i,t%tx*tn+j) for t in range((m//tm)*tx) for i in range(tm) for j in range(tn)]
    assert len(points)==len(set(points))==m*n
    assert set(points)=={(i,j) for i in range(m) for j in range(n)}
for wm,wn in [(1,1),(2,2)]:
    points=[(w//wn*16+i,w%wn*16+j) for w in range(wm*wn) for i in range(16) for j in range(16)]
    assert len(set(points))==len(points)==256*wm*wn
for D in (64,128):
    for R in (4,8):
        assert R*D*8+2*16*D*8+2*R*16*8+3*R*8<65536
        points=[(t//16,t%16+16*j) for t in range(R*16) for j in range(D//16)]
        assert len(set(points))==len(points)==R*D
    assert (16*D+2*32*D+16*32)*2+(16*32+2*16*D+4*16)*4<65536

rng=random.Random(42)
# Reproduce the online-softmax recurrence for causal rectangular, ragged,
# few-query and large-score inputs. Verify against stable dense reference.
for nq,nk,causal in [(1,31,1),(5,37,1),(17,17,1),(19,11,0),(9,65,0)]:
    for tile in (16,32):
        for i in range(nq):
            scores=[rng.uniform(-800,800) for _ in range(nk)]
            values=[rng.uniform(-3,3) for _ in range(nk)]
            end=min(nk,i+nk-nq+1) if causal else nk
            top=max(scores[:end]);w=[math.exp(x-top) for x in scores[:end]]
            ref=sum(x*y for x,y in zip(w,values))/sum(w)
            m=-math.inf;l=o=0.
            for j in range(0,end,tile):
                x=scores[j:min(end,j+tile)];new=max(m,max(x))
                a=math.exp(m-new) if l else 0.
                w=[math.exp(z-new) for z in x]
                l=l*a+sum(w);o=o*a+sum(v*p for v,p in zip(values[j:],w));m=new
            assert abs(o/l-ref)<1e-12
print('HIP tile coverage, LDS capacity and online softmax host models passed')
