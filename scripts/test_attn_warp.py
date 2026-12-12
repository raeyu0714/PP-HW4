"""CPU replay of the one-warp SIMT path. Needs g++ with C++20 barriers."""
from pathlib import Path
import subprocess
import tempfile
root = Path(__file__).resolve().parents[1]
s=(root/'gemm_device.cuh').read_text()
a=(root/'attn.cu').read_text()
code=r'''
#include <algorithm>
#include <cmath>
#include <barrier>
#include <thread>
#include <vector>
#include <cstdio>
#include <cassert>
#include <random>
using std::min;using std::max;
#define __device__
#define __expf expf
#define __global__
#define __shared__ static
#define __align__(X)
#define __forceinline__ inline
struct pp_attn_desc {int B,Nq,Nkv,D;int dtype,causal;double scale,tol;};
struct Dim {int x=0,y=0,z=0;};
thread_local Dim threadIdx;
Dim blockDim,blockIdx,gridDim;
std::barrier warp(32);
std::barrier<> *block;
void __syncthreads(){block->arrive_and_wait();}
template<class T>T shuffle(T v,int other){
    static T x[32];x[threadIdx.x]=v;
    warp.arrive_and_wait();
    T r=x[other];
    warp.arrive_and_wait();
    return r;
}
template<class T>T __shfl_xor_sync(unsigned,T v,int mask){return shuffle(v,threadIdx.x^mask);}
template<class T>T __shfl_sync(unsigned,T v,int src,int width){return shuffle(v,(threadIdx.x/width)*width+src);}
template<class T>T __shfl_down_sync(unsigned,T v,int d){return shuffle(v,std::min(31,threadIdx.x+d));}
namespace ppg {
template<class T>T quantize(double v){return T(v);}
''' + s[s.index('template<typename T> __device__ __forceinline__ T madd'):s.index('// Compute one thread')] + s[s.index('template<class T> __device__ __forceinline__ T warp_sum'):s.index('// Shared register')] + 'namespace ppg::tile {\n' +s[s.index('template<class F,int N> struct Acc'):s.index('template<class T,int D,int N>\nstruct TensorTile')] + s[s.index('// SIMT uses'):] + a[a.index('using ppg::tile::Acc'):a.index('template<class T,int D,int N,int W,class Tile')] + r'''
template<class Body>void run(int threads, Body f){
    std::barrier sync(threads);block=&sync;blockDim.x=threads;
    std::vector<std::thread> group;
    for(int i=0;i<threads;i++)group.emplace_back([&,i]{threadIdx.x=i;f();});
    for(auto& t:group)t.join();
}
template<int D,int N,bool Causal,class F,bool Fast=false>void check(int nq,int nk,int splits){
    pp_attn_desc d{1,nq,nk,D,0,Causal,1./sqrt(D),0};
    std::vector<float> q(nq*D),k(nk*D),v(nk*D),o(nq*D,NAN);
    std::vector<F> tmp(nq*splits*(D+2),NAN);
    std::mt19937 rng(99);
    for(auto ptr:{&q,&k,&v})for(float& x:*ptr)x=int(rng())*0x1p-31f;
    gridDim.z=splits;gridDim.x=(nq+15)/16;
    for(int a=0;a<nq;a+=16)for(int z=0;z<splits;z++){
        blockIdx={a/16,0,z};
        run(32,[&]{forward<float,D,N,1,Causal,ppg::tile::SimtTile<float,D,N,F,Fast>,Fast,Fast>(d,q.data(),k.data(),v.data(),o.data(),splits==1?nullptr:tmp.data());});
    }
    if(splits>1)for(int i=0;i<nq;i++){
        blockIdx={i,0,0};
        run(D,[&]{merge_parts<float,D>(tmp.data(),o.data(),splits);});
    }
    double worst=0;
    for(int i=0;i<nq;i++){
        double den=0,ref[D]={};
        for(int j=0;j<(Causal?i+nk-nq+1:nk);j++){
            double s=0;
            for(int c=0;c<D;c++)s+=double(q[i*D+c])*k[j*D+c];
            double w=exp(s*d.scale);den+=w;
            for(int c=0;c<D;c++)ref[c]+=w*v[j*D+c];
        }
        for(int c=0;c<D;c++){
            assert(std::isfinite(o[i*D+c]));
            worst=max(worst,fabs(ref[c]/den-o[i*D+c]));
        }
    }
    printf("D=%d nq=%d nk=%d splits=%d worst=%.3g\n",D,nq,nk,splits,worst);
    assert(worst<1e-6);
}
int main(){
    check<64,16,true,float,true>(17,18,2);
    check<128,16,true,float,true>(33,51,3);
    check<128,16,false,float,true>(3,35,2);
    check<64,32,true,float,true>(15,67,1);
    check<64,64,false,float,true>(3,133,2);
    check<64,16,true,double>(17,18,2);
    check<128,16,false,double>(3,35,2);
    check<64,32,true,float>(15,67,1);
    check<128,32,false,float>(1,97,3);
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp)/'warp'
    subprocess.run(['g++','-std=c++20','-O2','-pthread','-x','c++','-','-o',exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], timeout=90, check=True)
