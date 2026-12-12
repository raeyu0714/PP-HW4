"""Replay R19 stores and R8 packing on the CPU with GCC binary16 support."""
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]
a=(root/'attn.cu').read_text()
g=(root/'gemm_r10.cuh').read_text()
undo=g[g.index('__global__ void undo_int8'):g.index('// Large loose-tolerance')]
prep=a[a.index('template<bool Convert>'):a.index('template<class T,int D,int Math>')]
# Serialize the warp rejection vote into independent per-element checks.
prep=prep.replace('__any_sync(0xffffffff,reject)&&(threadIdx.x&31)==0','reject')
src=r'''
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __global__
#define __uint_as_float(x) std::bit_cast<float>(x)
struct {int x,y;} threadIdx,blockIdx;
using __half=_Float16;
struct uint4 {unsigned x,y,z,w;};
uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){return {a,b,c,d};}
void atomicOr(int* x,int y){*x|=y;}
namespace ppg::tile {
template<class,int,int,bool,bool>struct PairTile {
    static unsigned weights(float a,float b){
        return std::bit_cast<unsigned short>(__half(a))|
              (unsigned(std::bit_cast<unsigned short>(__half(b)))<<16);
    }
};
}
''' + undo + prep + r'''
int main(){
    const int m=259,n=512,ldc=521;
    std::vector<int> raw(m*n);
    std::vector<float> out(m*ldc,-7);
    std::vector<double> scale(m+n);
    for(int j=0;j<m+n;j++)scale[j]=ldexp(0.9,j%50-25);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        blockIdx={j/256,i};threadIdx.x=j%256;
        raw[i*n+j]=(i-j)*12345;
        undo_int8(raw.data(),out.data(),scale.data(),m,n,ldc);
        assert(out[i*ldc+j]==float((double(raw[i*n+j])*scale[i])*scale[m+j]));
    }
    for(int i=0;i<m;i++)for(int j=n;j<ldc;j++)assert(out[i*ldc+j]==-7);
    blockIdx={0,0};threadIdx.x=0;
    for(unsigned x=0;x<65536;x++){
        uint4 in={x|(0x3f80u<<16),0,0,x<<16},dest{};
        int bad=0;
        prepare<true>(&in,&dest,1,&bad);
        assert(bad==int((x&32767)>0x4100));
        if(!bad){
            unsigned y=std::bit_cast<unsigned short>(__half(std::bit_cast<float>(x<<16)));
            assert(dest.x==(y|0x3c000000u)&&dest.w==(y<<16));
        }
        bad=0;
        prepare<false>(&in,nullptr,1,&bad);
        assert(bad==int((x&32767)>0x4800));
    }
    puts("Pitched INT8 restoration and exhaustive FP16/BF16 range checks passed");
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-O2','-std=c++20','-fsanitize=undefined','-fno-sanitize-recover=all',
                    '-x','c++','-','-o',exe],input=src,text=True,check=True)
    subprocess.run([exe],check=True)

capacity=128<<20
for batches,nq,nk,d in [(32,16384,16384,128),(16,32768,32768,64),(71,4096,8192,128)]:
    stride=2*(nq+nk*2)*d
    chunk=(capacity-256)//stride
    seen=[]
    for start in range(0,batches,chunk):
        end=min(start+chunk,batches)
        assert 256+(end-start)*stride<=capacity
        seen.extend(range(start,end))
    assert seen==list(range(batches))
for b,nq,nk,d in [(8,4096,4096,128),(2,8192,8192,64),(16,1024,4096,128)]:
    active=b*(nq//64)
    splits=(512+active-1)//active
    offset=4*b*(nq+2*nk)*d+256
    partials=4*b*nq*splits*(d+2) if splits>1 else 0
    assert offset%256==0 and offset+partials<=capacity
print('BF16 chunk boundaries and FP32 scratch ranges passed')
