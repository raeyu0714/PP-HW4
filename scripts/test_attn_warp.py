"""CPU replay of the one-warp SIMT path. Needs g++ with C++20 barriers."""
from pathlib import Path
import subprocess
import tempfile
root = Path(__file__).resolve().parents[1]
s=(root/'gemm_device.cuh').read_text()
a=(root/'attn.cu').read_text()
# Keep the real TF32 lane packing and replace PTX by a CPU warp collective.
residual=s[s.index('// FP32 input, split'):s.index('// SIMT uses')]
residual=residual[:residual.index('        unsigned r;')]+r"""
        return (std::bit_cast<unsigned>(x)+0x1000u)&0xffffe000u;
"""+residual[residual.index('    }\n    __device__ static Split split'):]
residual=residual[:residual.index('        asm volatile')]+r"""
        static float A[16][8],B[8][8];
        int l=threadIdx.x;
        for(int j=0;j<4;j++)A[l/4+8*(j%2)][l%4+4*(j/2)]=__uint_as_float(a.x[j]);
        for(int j=0;j<2;j++)B[l%4+4*j][l/4]=__uint_as_float(b.x[j]);
        warp.arrive_and_wait();
        for(int j=0;j<4;j++)for(int t=0;t<8;t++)
            c[j]+=A[l/4+8*(j/2)][t]*B[t][2*(l%4)+j%2];
        warp.arrive_and_wait();
"""+residual[residual.index('    }\n    __device__ static int off'):]
code=r'''
#include <algorithm>
#include <cmath>
#include <barrier>
#include <thread>
#include <vector>
#include <cstdio>
#include <cassert>
#include <random>
#include <bit>
#define __any_sync(mask,v) any_lane(v)
#define __uint_as_float(x) std::bit_cast<float>(unsigned(x))
struct float4 {float x,y,z,w;};
float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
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
bool any_lane(bool pred){static int flag[32];flag[threadIdx.x]=pred;warp.arrive_and_wait();bool result=std::any_of(flag,flag+32,[](int x){return x!=0;});warp.arrive_and_wait();return result;}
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
namespace tile {
struct ARegs {unsigned x[4];};
struct BRegs {unsigned x[2];};
void async16(unsigned* a,const void* b){__builtin_memcpy(a,b,16);}
void commit_copy(){}
void wait_copy(){}
}
template<class T>T quantize(double v){return T(v);}
''' + s[s.index('template<typename T> __device__ __forceinline__ T madd'):s.index('// Compute one thread')] + s[s.index('template<class T> __device__ __forceinline__ T warp_sum'):s.index('// Shared register')] + 'namespace ppg::tile {\n' +s[s.index('template<class F,int N> struct Acc'):s.index('template<class T,int D,int N>\nstruct TensorTile')] + residual + s[s.index('// SIMT uses'):] + a[a.index('using ppg::tile::Acc'):a.index('template<class T,int D,int W,bool Causal>')] + r'''
''' 
section=code.index('// A whole CTA')
kernel=code.index('template<class T,int D,int N,int Warps')
code=code[:kernel]+code[section:]+code[kernel:section]
code=code.replace('bool Cache=false>\n__global__ void forward','bool Cache=false,bool Native=false,bool Lazy=false,bool Fixed=false>\n__global__ void forward')
code=code.replace('if constexpr(Fast){','''if constexpr(Fixed){
            if(!Causal||key+N<=q0+shift+1)
                fixed_step<N,false>(s,den,row,key,shift,float(d.scale)*1.44269504f);
            else fixed_step<N,true>(s,den,row,key,shift,float(d.scale)*1.44269504f);
        }else if constexpr(Native){
            if(key+N<=d.Nkv&&(!Causal||key+N<=q0+shift+1))
                native_step<D,N,false,Lazy,Lazy>(s,out,mx,den,row,key,d.Nkv,shift,float(d.scale)*1.44269504f);
            else native_step<D,N,true,Lazy,Lazy>(s,out,mx,den,row,key,d.Nkv,Causal?shift:d.Nkv,float(d.scale)*1.44269504f);
        }else if constexpr(Fast){''')
# Replay the R7 FP32 kernel with real binary16 rounding and simulated
# ldmatrix and MMA collectives. Host addresses must keep all pointer bits.
pack_kernel=a[a.index('template<int D>\n__global__ void pack'):a.index('template<int D>\nint residual')]
split=s[s.index('template<int D,int N>\nstruct SplitTile'):s.index('// FP32 input, split')]
split=split.replace('static_cast<unsigned>(__cvta_generic_to_shared(', '((')
panel=s[s.index('template<int D,bool HalfPV>'):s.index('// Interleave QK')]
panel=panel.replace('static_cast<unsigned>(__cvta_generic_to_shared(', '((')
panel=panel[:panel.index('        unsigned r;')]+r'''
        return pair16(__half(fmaxf(unpack16(a,0),unpack16(b,0))),
                      __half(fmaxf(unpack16(a,1),unpack16(b,1))));
''' + panel[panel.index('    }\n    __device__ __forceinline__ void abt'):]
pair=s[s.index('struct PairTile'):s.index('// A half accumulator')]
ab=pair[pair.index('    __device__ static void ab('):pair.index('\n};')].replace('Base::bf','false')
code+=r'''
#include <cstring>
using __half=_Float16;
__half __float2half_rn(float x){return __half(x);}
float __half2float(__half x){return x;}
__half __ushort_as_half(unsigned short x){return std::bit_cast<__half>(x);}
void atomicOr(int* x,int y){*x|=y;}
struct uint4{unsigned a,b,c,d;};
uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){return {a,b,c,d};}
namespace ppg::tile {
unsigned pair16(__half a,__half b){
    return std::bit_cast<unsigned short>(a)|(unsigned(std::bit_cast<unsigned short>(b))<<16);
}
float unpack16(unsigned v,int j){return std::bit_cast<__half>(static_cast<unsigned short>(v>>(16*j)));}
ARegs frag_a(const __half* pos,bool trans=false){
    static const __half* addr[32];
    int lane=threadIdx.x,r=lane/4,c=2*(lane%4);
    addr[lane]=pos;
    warp.arrive_and_wait();
    ARegs a;
    for(int i=0;i<4;i++){
        auto p=addr+8*i;
        a.x[i]=trans?pair16(p[c][r],p[c+1][r]):pair16(p[r][c],p[r][c+1]);
    }
    warp.arrive_and_wait();
    return a;
}
template<bool BF>void mma_f(float (&z)[4],ARegs a,BRegs b){
    static float A[16][16],B[16][8];
    int l=threadIdx.x,r=l/4,c=2*(l%4);
    for(int j=0;j<4;j++)for(int u=0;u<2;u++)
        A[r+8*(j%2)][c+u+8*(j/2)]=unpack16(a.x[j],u);
    for(int j=0;j<2;j++)for(int u=0;u<2;u++)
        B[c+u+8*j][r]=unpack16(b.x[j],u);
    warp.arrive_and_wait();
    for(int j=0;j<4;j++)for(int k=0;k<16;k++)
        z[j]+=A[r+8*(j/2)][k]*B[k][c+j%2];
    warp.arrive_and_wait();
}
template<class T,int D,int N,bool S,bool P>struct PairTile {
    ARegs q[D/16];
    static int index(int r,int c){
        if constexpr(S)return c/64*N*64+r*64+((c%64)^((r&7)*8));
        return r*D+(c^((r&7)*8));}
    static void ready(){__syncthreads();}
    static unsigned weights(float a,float b){return pair16(__half(a),__half(b));}
    static ARegs load_value(const T* v,int i,int j,int l){
        return frag_a(v+index(16*i+(l&15),16*j+8*(l>>4)),true);
    }
''' + ab + r'''
};
void mma_h(unsigned (&z)[2],ARegs a,BRegs b){
    float v[4];
    for(int j=0;j<4;j++)v[j]=unpack16(z[j/2],j%2);
    mma_f<false>(v,a,b);
    for(int j=0;j<2;j++)z[j]=pair16(__half(v[2*j]),__half(v[2*j+1]));
}
''' + panel + split + '\n}\n' + pack_kernel
code+=r'''
template<class Body>void run(int threads, Body f){
    std::barrier sync(threads);block=&sync;blockDim.x=threads;
    std::vector<std::thread> group;
    for(int i=0;i<threads;i++)group.emplace_back([&,i]{threadIdx.x=i;f();});
    for(auto& t:group)t.join();
}
template<int D,int N,bool Causal,class F,bool Fast=false,bool TF=false,bool Native=false,bool Lazy=false,bool Fixed=false,bool Split=false>void check(int nq,int nk,int splits){
    pp_attn_desc d{1,nq,nk,D,0,Causal,1./sqrt(D),0};
    std::vector<float> q(nq*D),k(nk*D),v(nk*D),o(nq*D,NAN);
    std::vector<F> tmp(nq*splits*(D+2),NAN);
    std::mt19937 rng(99);
    for(auto ptr:{&q,&k,&v})for(float& x:*ptr)x=int(rng())*0x1p-31f;
    auto convert=[](std::vector<float>& in){
        std::vector<float> result(in.size());
        int bad=0;
        blockIdx.x=0;
        for(int i=0;i<int(in.size());i++){
            threadIdx.x=i;
            pack<D>(in.data(),reinterpret_cast<__half*>(result.data()),int(in.size()),&bad);
        }
        assert(!bad);
        return result;
    };
    auto q0=Split?convert(q):q,k0=Split?convert(k):k,v0=Split?convert(v):v;
    gridDim.z=splits;gridDim.x=(nq+15)/16;
    for(int a=0;a<nq;a+=16)for(int z=0;z<splits;z++){
        blockIdx={a/16,0,z};
        using Regular=std::conditional_t<TF,ppg::tile::ResidualTile<D,N>,ppg::tile::SimtTile<float,D,N,F,Fast>>;
        using Tile=std::conditional_t<Split,ppg::tile::SplitTile<D,N>,Regular>;
        run(32,[&]{forward<float,D,N,1,Causal,Tile,Fast,(Fast&&!Split),Native,Lazy,Fixed>(d,q0.data(),k0.data(),v0.data(),o.data(),splits==1?nullptr:tmp.data());});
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
    assert(worst<(Split?3e-6:TF?2e-6:1e-6));
}
template<int D,bool HalfPV>
void panel_check(bool causal,int prefix=112){
    using Tile=ppg::tile::HalfPanel<D,HalfPV>;
    constexpr int NK=192;
    std::mt19937 gen(44+D);
    std::normal_distribution<float> dist;
    __half q[16*D],k[NK*D],v[NK*D],ks[NK*D],vs[NK*D];
    float result[16*D]={};
    for(auto& x:q)x=__half(dist(gen));
    for(int r=0;r<NK;r++)for(int c=0;c<D;c++){
        int off=r/64*64*D+Tile::index(r%64,c);
        ks[off]=k[r*D+c]=__half(dist(gen));
        vs[off]=v[r*D+c]=__half(dist(gen));
    }
    int shift=causal?prefix:NK;
    run(32,[&]{
        Tile tile;
        int lane=threadIdx.x;
        for(int i=0;i<D/16;i++)for(int j=0;j<4;j++){
            int r=lane/4+8*(j&1),c=i*16+8*(j>>1)+2*(lane%4);
            tile.q[i].x[j]=ppg::tile::pair16(q[r*D+c],q[r*D+c+1]);
        }
        Acc<float,D> out{};
        float mx[2]={-INFINITY,-INFINITY},den[2]={};
        float scale=1.44269504f/sqrtf(D);
        for(int key=0;key<NK;key+=64){
            if(causal&&key>=shift+16)continue;
            Acc<float,64> scores{};
            float peaks[2];
            tile.abt(scores,ks+key*D,peaks);
            for(int h=0;h<2;h++){
                float local=-INFINITY;
                for(int n=0;n<8;n++)for(int j=0;j<2;j++)local=fmaxf(local,scores.x[n][2*h+j]);
                assert(local==peaks[h]);
            }
            if(causal&&key+64>shift+1)
                native_step<D,64,true,true>(scores,out,mx,den,lane/4,key,NK,shift,scale);
            else native_step<D,64,false,true,false,true>(scores,out,mx,den,lane/4,key,NK,shift,scale,peaks);
            Tile::ab(out,scores,vs+key*D);
        }
        for(int h=0;h<2;h++){
            float inv=1.f/row_sum(den[h]);
            for(int i=0;i<D/8;i++)for(int j=0;j<2;j++)
                result[(lane/4+8*h)*D+i*8+2*(lane%4)+j]=out.x[i][2*h+j]*inv;
        }
    });
    double worst=0;
    for(int r=0;r<16;r++){
        double ref[D]={},den=0;
        for(int j=0;j<(causal?shift+r+1:NK);j++){
            double x=0;
            for(int c=0;c<D;c++)x+=double(q[r*D+c])*k[j*D+c];
            double w=exp(x/sqrt(D));
            den+=w;
            for(int c=0;c<D;c++)ref[c]+=w*v[j*D+c];
        }
        for(int c=0;c<D;c++){
            assert(std::isfinite(result[r*D+c]));
            worst=max(worst,fabs(result[r*D+c]-ref[c]/den));
        }
    }
    printf("Half panel D=%d, half PV=%d, causal=%d, worst=%.4g\n",D,int(HalfPV),int(causal),worst);
    assert(worst<.005);
}
int main(){
    panel_check<64,true>(true,0);
    panel_check<128,true>(true,0);
    panel_check<64,true>(true);
    panel_check<128,true>(false);
    panel_check<128,true>(true);
    panel_check<64,true>(false);
    panel_check<128,false>(true);
    panel_check<64,false>(false);
    check<64,32,true,float,true,false,false,false,false,true>(17,67,2);
    check<128,32,false,float,true,false,false,false,false,true>(5,65,2);
    check<64,128,true,float,true,false,true,true,true>(17,256,1);
    check<64,128,false,float,true,false,true,true,true>(5,256,1);
    check<128,64,true,float,true,false,true,true,true>(17,128,1);
    check<128,64,false,float,true,false,true,true,true>(3,128,1);
    check<64,64,true,float,true,false,true,true>(17,193,1);
    check<128,64,false,float,true,false,true,true>(3,129,1);
    check<64,32,true,float,true,true>(17,67,2);
    check<128,32,false,float,true,true>(5,65,2);
    check<64,64,true,float,true,false,true>(17,193,1);
    check<128,64,false,float,true,false,true>(3,129,1);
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
    subprocess.run(['g++','-std=c++20','-O2','-pthread','-fno-strict-aliasing','-x','c++','-','-o',exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], timeout=90, check=True)
