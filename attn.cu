// Fused tiled attention, with optional parallel reduction across key ranges.
#include "gemm_device.cuh"
#include "pp_attn.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {
using ppg::tile::Acc;

template<class F> __device__ __forceinline__ F bigger(F a,F b){
    return a>b?a:b;
}
template<class F> __device__ __forceinline__ F exponential(F x){
    if constexpr(sizeof(F)==4)return __expf(x);
    else return exp(x);
}
template<class F> __device__ __forceinline__ F row_max(F x){
    x=bigger(x,__shfl_xor_sync(0xffffffff,x,1));
    return bigger(x,__shfl_xor_sync(0xffffffff,x,2));
}
template<class F> __device__ __forceinline__ F row_sum(F x){
    x+=__shfl_xor_sync(0xffffffff,x,1);
    return x+__shfl_xor_sync(0xffffffff,x,2);
}

template<int D,int N,bool Causal,class F>
__device__ __forceinline__ void update(Acc<F,N>& s,Acc<F,D>& out,
        F (&mx)[2],F (&den)[2],int row,int key,int nk,int shift,F scale){
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int h=0;h<2;h++){
        int end=Causal?min(nk,row+8*h+shift+1):nk;
        F m=mx[h];
        #pragma unroll
        for(int n=0;n<N/8;n++){
            #pragma unroll
            for(int j=0;j<2;j++){
                F& x=s.x[n][2*h+j];
                x=key+8*n+2*(lane&3)+j<end?x*scale:F(-INFINITY);
                m=bigger(m,x);
            }
        }
        m=row_max(m);
        // A split can be entirely masked for an early query in this block.
        F alpha=den[h]==0?F(0):exponential(mx[h]-m);
        F sum=0;
        #pragma unroll
        for(int n=0;n<N/8;n++){
            #pragma unroll
            for(int j=0;j<2;j++){
                F& x=s.x[n][2*h+j];
                x=x==F(-INFINITY)?F(0):exponential(x-m);
                sum+=x;
            }
        }
        den[h]=den[h]*alpha+row_sum(sum);
        mx[h]=m;
        #pragma unroll
        for(int n=0;n<D/8;n++){
            out.x[n][2*h]*=alpha;
            out.x[n][2*h+1]*=alpha;
        }
    }
}

// Interior tiles require no mask. Keep a partial denominator per lane,
// reducing it across the four lanes only at the end of a key range.
// mx, unlike a lane-local sum, is identical across all four lanes.
template<int D,int N,bool Mask,class F>
__device__ __forceinline__ void online(Acc<F,N>& s,Acc<F,D>& out,
        F (&mx)[2],F (&den)[2],int row,int key,int nk,int shift,F scale){
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int h=0;h<2;h++){
        F a=mx[h],b=mx[h];
        #pragma unroll
        for(int n=0;n<N/8;n++){
            F* x=&s.x[n][2*h];
            x[0]*=scale;x[1]*=scale;
            if constexpr(Mask){
                int col=key+n*8+2*(lane&3),end=min(nk,row+h*8+shift+1);
                if(col>=end)x[0]=F(-INFINITY);
                if(col+1>=end)x[1]=F(-INFINITY);
            }
            a=bigger(a,x[0]);b=bigger(b,x[1]);
        }
        F m=row_max(bigger(a,b));
        F safe=m==F(-INFINITY)?F(0):m;
        F alpha=exponential(mx[h]-safe);
        F left=0,right=0;
        #pragma unroll
        for(int n=0;n<N/8;n++){
            F* x=&s.x[n][2*h];
            x[0]=exponential(x[0]-safe);
            x[1]=exponential(x[1]-safe);
            left+=x[0];right+=x[1];
        }
        den[h]=den[h]*alpha+(left+right);
        mx[h]=m;
        #pragma unroll
        for(int n=0;n<D/8;n++){
            out.x[n][2*h]*=alpha;
            out.x[n][2*h+1]*=alpha;
        }
    }
}

template<class T,int D,int N,int Warps,bool Causal,class Tile,bool Fast=false,bool Cache=false>
__global__ void forward(pp_attn_desc d,const T* __restrict__ Q,const T* __restrict__ K,
        const T* __restrict__ V,T* O,typename Tile::F* parts){
    using F=typename Tile::F;
    constexpr int Rows=16*Warps;
    __shared__ __align__(16) T keys[N*Tile::pitch],values[N*Tile::pitch];
    __shared__ T queries[Cache?Rows*D:1];
    int qb=(Fast&&Causal)?int(gridDim.x)-1-int(blockIdx.x):int(blockIdx.x);
    int b=blockIdx.y,first=qb*Rows,warp=threadIdx.x/32,lane=threadIdx.x&31;
    int q0=first+16*warp,row=q0+lane/4;
    int blocks=(d.Nkv+N-1)/N;
    int begin=(blocks*int(blockIdx.z)/int(gridDim.z))*N;
    int end=min(d.Nkv,(blocks*(int(blockIdx.z)+1)/int(gridDim.z))*N);
    int shift=d.Nkv-d.Nq;
    if constexpr(Causal)end=min(end,first+Rows+shift);
    int64_t kv=int64_t(b)*d.Nkv*D;
    Tile tile;
    const T* src=Q+(int64_t(b)*d.Nq+min(d.Nq,q0))*D;
    if constexpr(Cache)tile.cache_query(queries+warp*16*D,src,max(0,d.Nq-q0));
    else tile.load(src,max(0,d.Nq-q0));
    Acc<F,D> out{};
    F mx[2]={-INFINITY,-INFINITY},den[2]={};
    if(begin<end)Tile::stage(keys,K+kv+begin*D,min(N,end-begin));
    for(int key=begin;key<end;key+=N){
        // Rendezvous before overwriting V from the previous product.
        Tile::ready();
        Tile::stage(values,V+kv+key*D,min(N,end-key));
        Acc<F,N> s{};
        tile.abt(s,keys);
        // All warps have consumed K. Overlap the next load with softmax and PV.
        Tile::ready();
        if(key+N<end)Tile::stage(keys,K+kv+(key+N)*D,min(N,end-key-N));
        if constexpr(Fast){
            if(key+N<=d.Nkv&&(!Causal||key+N<=q0+shift+1))
                online<D,N,false>(s,out,mx,den,row,key,d.Nkv,shift,F(d.scale));
            else online<D,N,true>(s,out,mx,den,row,key,d.Nkv,Causal?shift:d.Nkv,F(d.scale));
        }else update<D,N,Causal>(s,out,mx,den,row,key,d.Nkv,shift,F(d.scale));
        Tile::ab(out,s,values);
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        if constexpr(Fast)den[h]=row_sum(den[h]);
        int i=row+8*h;
        if(i>=d.Nq)continue;
        int64_t id=int64_t(b)*d.Nq+i;
        int64_t base=(id*gridDim.z+blockIdx.z)*(D+2);
        if(parts&&(lane&3)==0){parts[base+D]=mx[h];parts[base+D+1]=den[h];}
        F inv=parts?F(1):F(1)/den[h];
        #pragma unroll
        for(int n=0;n<D/8;n++){
            #pragma unroll
            for(int j=0;j<2;j++){
                int c=8*n+2*(lane&3)+j;
                F x=out.x[n][2*h+j];
                if(parts)parts[base+c]=x;
                else O[id*D+c]=ppg::quantize<T>(x*inv);
            }
        }
    }
}

// One CTA per output row. Merge unnormalized partial outputs in a common scale.
template<class T,int D,class F>
__global__ void merge_parts(const F* parts,T* o,int splits){
    __shared__ F weights[128],inv;
    int t=threadIdx.x;
    const F* p=parts+int64_t(blockIdx.x)*splits*(D+2);
    if(t<32){
        F mx=-INFINITY;
        for(int s=t;s<splits;s+=32)mx=bigger(mx,p[s*(D+2)+D]);
        for(int i=16;i;i>>=1)mx=bigger(mx,__shfl_xor_sync(0xffffffff,mx,i));
        F sum=0;
        for(int s=t;s<splits;s+=32){
            F w=exponential(p[s*(D+2)+D]-mx);
            weights[s]=w;
            sum+=w*p[s*(D+2)+D+1];
        }
        sum=ppg::warp_sum(sum);
        if(!t)inv=F(1)/sum;
    }
    __syncthreads();
    F x=0;
    for(int s=0;s<splits;s++)x+=weights[s]*p[s*(D+2)+t];
    o[int64_t(blockIdx.x)*D+t]=ppg::quantize<T>(x*inv);
}

template<class T,int D,int N,int W,class Tile,bool Fast=false,bool Cache=false>
int launch(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O,cudaStream_t st){
    using F=typename Tile::F;
    int groups=(d.Nq+16*W-1)/(16*W);
    int active=d.B*groups;
    int splits=std::min({128,(512+active-1)/active,std::max(1,d.Nkv/256)});
    // Avoid the extra kernel and temporary allocation on short KV ranges.
    if constexpr(Fast)if(d.Nkv<=1024 && active>=32)splits=1;
    F* tmp=nullptr;
    if(splits>1){
        size_t bytes=size_t(d.B)*d.Nq*splits*(D+2)*sizeof(F);
        if(bytes>(128ull<<20)||cudaMallocAsync(reinterpret_cast<void**>(&tmp),bytes,st)!=cudaSuccess){
            cudaGetLastError();
            tmp=nullptr;splits=1;
        }
    }
    dim3 grid(groups,d.B,splits);
    auto q=static_cast<const T*>(Q),k=static_cast<const T*>(K),v=static_cast<const T*>(V);
    T* o=static_cast<T*>(O);
    if(d.causal)forward<T,D,N,W,true,Tile,Fast,Cache><<<grid,32*W,0,st>>>(d,q,k,v,o,tmp);
    else forward<T,D,N,W,false,Tile,Fast,Cache><<<grid,32*W,0,st>>>(d,q,k,v,o,tmp);
    cudaError_t rc=cudaGetLastError();
    if(tmp){
        if(rc==cudaSuccess){
            merge_parts<T,D><<<d.B*d.Nq,D,0,st>>>(tmp,o,splits);
            rc=cudaGetLastError();
        }
        if(cudaFreeAsync(tmp,st)!=cudaSuccess)return 1;
    }
    return rc==cudaSuccess?0:1;
}

template<class T,int D>
int route(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    const char* mode=std::getenv("PP_ATTN_MODE");
    bool old=mode&&std::strcmp(mode,"r1")==0;
    if constexpr(std::is_same_v<T,float>){
        if(d.tol<1e-4)
            return launch<T,D,16,2,ppg::tile::SimtTile<T,D,16,double>>(d,q,k,v,o,st);
        if(!old){
            // With D=128 the two padded 16-key panels plus 32 queries
            // occupy 32.125 KiB, below the static shared memory ceiling.
            constexpr int N=D==128?16:32,W=D==128?2:4;
            using Simt=ppg::tile::SimtTile<T,D,N,float,true>;
            return launch<T,D,N,W,Simt,true,true>(d,q,k,v,o,st);
        }
        return launch<T,D,32,4,ppg::tile::SimtTile<T,D,32,float>>(d,q,k,v,o,st);
    }else{
        if(!old){
            constexpr int N=D==64?64:32;
            using Pair=ppg::tile::PairTile<T,D,N>;
            if(d.Nq<=16)return launch<T,D,N,1,Pair,true>(d,q,k,v,o,st);
            if constexpr(D==64){
                // Share each KV panel across twice as many query rows when
                // there are enough full blocks to keep the machine busy.
                if(d.Nq>=2048&&d.B*(d.Nq/128)>=512&&
                   (!mode||std::strcmp(mode,"narrow")!=0))
                    return launch<T,D,N,8,Pair,true>(d,q,k,v,o,st);
            }
            if constexpr(D==128){
                if(d.Nkv>=2048&&(!mode||std::strcmp(mode,"narrow")!=0))
                    return launch<T,D,64,4,ppg::tile::PairTile<T,D,64>,true>(d,q,k,v,o,st);
            }
            return launch<T,D,N,4,Pair,true>(d,q,k,v,o,st);
        }
        constexpr int N=D==64?64:32;
        using Tile=ppg::tile::TensorTile<T,D,N>;
        if(d.Nq<=16)return launch<T,D,N,1,Tile>(d,q,k,v,o,st);
        return launch<T,D,N,4,Tile>(d,q,k,v,o,st);
    }
}
template<int D>
int dispatch(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    switch(d.dtype){
    case PP_FP16:return route<__half,D>(d,q,k,v,o,st);
    case PP_BF16:return route<__nv_bfloat16,D>(d,q,k,v,o,st);
    case PP_FP32:return route<float,D>(d,q,k,v,o,st);
    default:return 1;
    }
}
} // namespace

int pp_attn_init(){return 0;}
void pp_attn_finalize(){}
int pp_attention(const pp_attn_desc* desc,const void* q,const void* k,
                            const void* v,void* o,cudaStream_t stream){
    if(!desc||!q||!k||!v||!o||desc->B<1||desc->B>256||
       desc->Nq<1||desc->Nq>32768||desc->Nkv<1||desc->Nkv>131072||
       (desc->causal&&desc->Nq>desc->Nkv)||!std::isfinite(desc->scale))return 1;
    if(desc->D==64)return dispatch<64>(*desc,q,k,v,o,stream);
    if(desc->D==128)return dispatch<128>(*desc,q,k,v,o,stream);
    return 1;
}
