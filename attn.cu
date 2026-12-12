// Fused tiled attention, with optional parallel reduction across key ranges.
#include "gemm_device.cuh"
#include "pp_attn.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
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
    __shared__ __align__(16) T queries[Cache?Rows*D:1];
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

// A whole CTA owns its output. Only the diagonal / ragged tiles need masking.
// Positive scale preserves raw maxima. Subtract before scaling for tied logits.
__device__ __forceinline__ float fast_pow2(float x){
#ifdef __CUDA_ARCH__
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template<int D,int N,bool Mask,bool Lazy=false,bool Fused=false,bool Packed=false>
__device__ __forceinline__ void native_step(Acc<float,N>& s,Acc<float,D>& out,
        float (&mx)[2],float (&den)[2],int row,int key,int nk,int shift,float logscale,
        const float* peaks=nullptr){
    static_assert(!Packed||(!Mask&&Lazy));
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int h=0;h<2;h++){
        float a=mx[h],b=mx[h];
        if constexpr(Packed)b=peaks[h];
        #pragma unroll
        for(int n=0;n<(Packed?0:N/8);n++){
            float* x=s.x[n]+2*h;
            if constexpr(Mask){
                int col=key+8*n+2*(lane&3),limit=min(nk,row+8*h+shift+1);
                if(col>=limit)x[0]=-INFINITY;
                if(col+1>=limit)x[1]=-INFINITY;
            }
            a=fmaxf(a,x[0]);b=fmaxf(b,x[1]);
        }
        float peak=fmaxf(a,b);
        float top=mx[h];
        bool rescale;
        if constexpr(Lazy){
            // The shared anchor may trail a row's true maximum by up to
            // six log2 units. Thus every unnormalized weight is <= 64.
            // One warp vote usually replaces two shuffles and a rescale.
            rescale=__any_sync(0xffffffff,(peak-top)*logscale>6.f);
            if(rescale)top=row_max(peak);
        }else{
            top=row_max(peak);
            rescale=__any_sync(0xffffffff,top>mx[h]);
        }
        if(rescale){
            float alpha=Lazy?fast_pow2((mx[h]-top)*logscale):exp2f((mx[h]-top)*logscale);
            den[h]*=alpha;
            #pragma unroll
            for(int j=0;j<D/8;j++){
                out.x[j][2*h]*=alpha;
                out.x[j][2*h+1]*=alpha;
            }
        }
        // For moderate scores a row-common shift allows one FMA per
        // logit. Keep the original subtraction for large near-ties.
        float bias=-top*logscale;
        bool fuse=Packed||(Fused&&!__any_sync(0xffffffff,fabsf(bias)>64.f));
        float l=0,r=0,u=0,v=0;
        #pragma unroll
        for(int n=0;n<N/8;n++){
            float* x=s.x[n]+2*h;
            if constexpr(Lazy){
                x[0]=fast_pow2(fuse?fmaf(x[0],logscale,bias):(x[0]-top)*logscale);
                x[1]=fast_pow2(fuse?fmaf(x[1],logscale,bias):(x[1]-top)*logscale);
                if(n&1){u+=x[0];v+=x[1];}
                else {l+=x[0];r+=x[1];}
            }else{
                x[0]=exp2f((x[0]-top)*logscale);
                x[1]=exp2f((x[1]-top)*logscale);
                l+=x[0];r+=x[1];
            }
        }
        if constexpr(Lazy)den[h]+=(l+r)+(u+v);
        else den[h]+=l+r;
        mx[h]=top;
    }
}

// With a verified exponent range there is no loop-carried maximum,
// no vote and no output rescaling. Keep four independent FP32 sums.
template<int N,bool Mask>
__device__ __forceinline__ void fixed_step(Acc<float,N>& s,float (&den)[2],
                                         int row,int key,int shift,float logscale){
    #pragma unroll
    for(int h=0;h<2;h++){
        float subtotal[4]={};
        #pragma unroll
        for(int n=0;n<N/8;n++){
            #pragma unroll
            for(int j=0;j<2;j++){
                float& x=s.x[n][2*h+j];
                int col=key+n*8+2*(threadIdx.x&3)+j;
                x=(Mask&&col>row+8*h+shift)?0.f:fast_pow2(x*logscale);
                subtotal[2*(n&1)+j]+=x;
            }
        }
        den[h]+=(subtotal[0]+subtotal[1])+(subtotal[2]+subtotal[3]);
    }
}

template<class T,int D,int W,bool Causal>
__global__ void native_pipe(pp_attn_desc d,const T* Q,const T* K,const T* V,T* O){
    constexpr int N=64,Rows=W*16;
    using Tile=ppg::tile::PairTile<T,D,N>;
    __shared__ __align__(16) T panel[3][N*D];
    int b=blockIdx.y,warp=threadIdx.x/32,lane=threadIdx.x&31;
    int first=(Causal?int(gridDim.x)-1-int(blockIdx.x):int(blockIdx.x))*Rows;
    int q0=first+warp*16,row=q0+lane/4,shift=d.Nkv-d.Nq;
    int end=Causal?min(d.Nkv,first+Rows+shift):d.Nkv;
    int64_t kv=int64_t(b)*d.Nkv*D;
    K+=kv;V+=kv;
    Tile::stage(panel[0],K,min(N,end));
    Tile::stage(panel[1],V,min(N,end));
    Tile tile;
    tile.load(Q+(int64_t(b)*d.Nq+min(q0,d.Nq))*D,max(0,d.Nq-q0));
    Acc<float,D> out{};
    float mx[2]={-INFINITY,-INFINITY},den[2]={};
    float logscale=float(d.scale)*1.4426950408889634f;
    // Rotate K, V and free panel. Each wait is followed by a CTA
    // rendezvous before recycling the previous consumer's storage.
    int kslot=0,vslot=1,spare=2;
    for(int key=0;key<end;key+=N){
        bool more=key+N<end;
        ppg::tile::wait1();
        __syncthreads();
        if(more)Tile::stage(panel[spare],K+(key+N)*D,min(N,end-key-N));
        Acc<float,N> s{};
        tile.abt(s,panel[kslot]);
        if(more)ppg::tile::wait1();
        else ppg::tile::wait_copy();
        __syncthreads();
        if(more)Tile::stage(panel[kslot],V+(key+N)*D,min(N,end-key-N));
        if(key+N<=d.Nkv&&(!Causal||key+N<=q0+shift+1))
            native_step<D,N,false>(s,out,mx,den,row,key,d.Nkv,shift,logscale);
        else native_step<D,N,true>(s,out,mx,den,row,key,d.Nkv,Causal?shift:d.Nkv,logscale);
        Tile::ab(out,s,panel[vslot]);
        int freed=vslot;vslot=kslot;kslot=spare;spare=freed;
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        float inv=1.f/row_sum(den[h]);
        int i=row+8*h;
        if(i>=d.Nq)continue;
        #pragma unroll
        for(int n=0;n<D/8;n++){
            int64_t pos=(int64_t(b)*d.Nq+i)*D+8*n+2*(lane&3);
            *reinterpret_cast<unsigned*>(O+pos)=Tile::pair(out.x[n][2*h]*inv,out.x[n][2*h+1]*inv);
        }
    }
}

template<class T,int D,int W>
int run_native(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    dim3 grid((d.Nq+16*W-1)/(16*W),d.B);
    auto Q=static_cast<const T*>(q),K=static_cast<const T*>(k),V=static_cast<const T*>(v);
    if(d.causal)native_pipe<T,D,W,true><<<grid,32*W,0,st>>>(d,Q,K,V,static_cast<T*>(o));
    else native_pipe<T,D,W,false><<<grid,32*W,0,st>>>(d,Q,K,V,static_cast<T*>(o));
    return cudaGetLastError()!=cudaSuccess;
}

// SW128 layout: each depth stripe contains 64 rows of 128 bytes.
// Align the first stripe to the full 1024-byte swizzle period.
namespace bulk {
using Bar=cuda::barrier<cuda::thread_scope_block>;
template<int D,int N>
bool encode(CUtensorMap& map,const void* src,int rows){
    if(reinterpret_cast<uintptr_t>(src)&127)return false;
    void* entry=nullptr;
    cudaDriverEntryPointQueryResult status{};
    if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&status)!=cudaSuccess||
       status!=cudaDriverEntryPointSuccess||!entry){cudaGetLastError();return false;}
    uint64_t dims[]={2*D,uint64_t(rows)},stride[]={2*D};
    uint32_t box[]={128,N},step[]={1,1};
    auto fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    return fn(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<void*>(src),dims,stride,box,step,
              CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}

template<class T,int D,bool Stagger,int N>
__device__ __forceinline__ Bar::arrival_token issue(Bar& bar,T* dst,
        const CUtensorMap* km,const CUtensorMap* vm,int start,bool has_k=true,bool has_v=true){
    auto handle=cuda::device::barrier_native_handle(bar);
    #pragma unroll
    for(int s=0;s<D/64;s++){
        int32_t coord[]={128*s,start};
        if(!Stagger||has_k)
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                dst+s*N*64,km,coord,handle);
        if constexpr(Stagger)coord[1]-=N;
        if(!Stagger||has_v)
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                dst+N*D+s*N*64,vm,coord,handle);
    }
    int panels=Stagger?int(has_k)+int(has_v):2;
    return cuda::device::barrier_arrive_tx(bar,1,panels*2*N*D);
}

template<class T,int D,bool Causal,bool Lazy,bool Stagger=false,bool Fixed=false,int N=64,int Math=0,class Output=T>
__global__ void attend(pp_attn_desc d,const T* Q,const __grid_constant__ CUtensorMap km,
                       const __grid_constant__ CUtensorMap vm,Output* O){
    static_assert(N==64||(N==128&&Fixed&&D==64&&!Stagger));
    constexpr int Rows=128;
    static_assert(!Math||(N==64&&!Stagger&&!Fixed&&Lazy&&std::is_same_v<T,__half>));
    using Regular=std::conditional_t<Stagger,ppg::tile::PipelinedTile<T,D>,
                                  ppg::tile::PairTile<T,D,N,true,Lazy>>;
    using Tile=std::conditional_t<Math!=0,ppg::tile::HalfPanel<D,Math==1>,Regular>;
    using Writer=ppg::tile::TensorTile<Output,D,N>;
    extern __shared__ __align__(128) unsigned char scratch[];
    unsigned offset=(-unsigned(__cvta_generic_to_shared(scratch)))&1023u;
    T* buf=reinterpret_cast<T*>(scratch+offset);
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[2];
    int tid=threadIdx.x,b=blockIdx.y,lane=tid&31;
    int first=(Causal?int(gridDim.x)-1-int(blockIdx.x):int(blockIdx.x))*Rows;
    int q0=first+16*(tid>>5),row=q0+lane/4,shift=d.Nkv-d.Nq;
    int end=Causal?min(d.Nkv,first+Rows+shift):d.Nkv;
    Bar::arrival_token token;
    if(!tid){
        init(&bars[0],1);init(&bars[1],1);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        token=issue<T,D,Stagger,N>(bars[0],buf,&km,&vm,b*d.Nkv,true,!Stagger);
    }
    Tile tile;
    tile.load(Q+(int64_t(b)*d.Nq+q0)*D,16);
    Acc<float,D> out{};
    float mx[2]={-INFINITY,-INFINITY},den[2]={};
    float logscale=float(d.scale)*1.4426950408889634f;
    // The staggered schedule begins with just K0 and ends with just
    // the last V. Masked warps still participate in every rendezvous.
    int stop=end+(Stagger?N:0);
    for(int key=0;key<stop;key+=N){
        int slot=(key/N)&1;
        if(!tid)bars[slot].wait(std::move(token));
        // Publish this pair and retire the previous one in the same barrier.
        __syncthreads();
        if(!tid&&key+N<stop)
            token=issue<T,D,Stagger,N>(bars[slot^1],buf+(slot^1)*2*N*D,&km,&vm,
                                     b*d.Nkv+key+N,key+N<end,true);
        const T* p=buf+slot*2*N*D;
        Acc<float,N> s{};
        float peaks[2];
        if constexpr(Stagger){
            int visible=Causal?q0+16+shift:end;
            if(key>=visible){
                if(key-N<visible)tile.drain(out,p+N*D);
                continue;
            }
            if(key)tile.products(s,out,p,p+N*D);
            else tile.abt(s,p);
        }else{
            if(Causal&&key>=q0+16+shift)continue;
            if constexpr(Math!=0)tile.abt(s,p,peaks);
            else tile.abt(s,p);
        }
        if constexpr(Math!=0){
            if(!Causal||key+N<=q0+shift+1)
                native_step<D,N,false,true,false,true>(s,out,mx,den,row,key,d.Nkv,shift,logscale,peaks);
            else native_step<D,N,true,true>(s,out,mx,den,row,key,d.Nkv,shift,logscale);
        }else if constexpr(Fixed){
            if(!Causal||key+N<=q0+shift+1)fixed_step<N,false>(s,den,row,key,shift,logscale);
            else fixed_step<N,true>(s,den,row,key,shift,logscale);
        }else if(!Causal||key+N<=q0+shift+1)
            native_step<D,N,false,Lazy,Stagger>(s,out,mx,den,row,key,d.Nkv,shift,logscale);
        else native_step<D,N,true,Lazy,Stagger>(s,out,mx,den,row,key,d.Nkv,shift,logscale);
        if constexpr(Stagger)tile.retain(s);
        else Tile::ab(out,s,p+N*D);
    }
    if(!tid){bars[0].~Bar();bars[1].~Bar();}
    #pragma unroll
    for(int h=0;h<2;h++){
        float inv=1.f/row_sum(den[h]);
        #pragma unroll
        for(int n=0;n<D/8;n++){
            int64_t pos=(int64_t(b)*d.Nq+row+8*h)*D+8*n+2*(lane&3);
            *reinterpret_cast<unsigned*>(O+pos)=Writer::pair(out.x[n][2*h]*inv,out.x[n][2*h+1]*inv);
        }
    }
}

// A negative result means there was no launch and R3 can safely take over.
template<class T,int D,bool Causal,bool Lazy,bool Stagger=false,bool Fixed=false,int N=64,int Math=0,class Output=T>
int run(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    CUtensorMap km{},vm{};
    if(!encode<D,N>(km,k,d.B*d.Nkv)||!encode<D,N>(vm,v,d.B*d.Nkv))return -1;
    constexpr int bytes=4*N*D*sizeof(T)+1024;
    if constexpr(bytes>48*1024){
        if(cudaFuncSetAttribute(attend<T,D,Causal,Lazy,Stagger,Fixed,N,Math,Output>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess){
            cudaGetLastError();return -1;
        }
    }
    attend<T,D,Causal,Lazy,Stagger,Fixed,N,Math,Output><<<dim3(d.Nq/128,d.B),256,bytes,st>>>(d,static_cast<const T*>(q),km,vm,static_cast<Output*>(o));
    return cudaGetLastError()==cudaSuccess?0:1;
}
} // namespace bulk

// A single stream owns the retained scratch slot. Calls on another
// stream use independent stream-ordered storage. No input or result reuse.
size_t capacity=0;
bool use_r8(){
    const char* m=std::getenv("PP_ATTN_MODE");
    return !m||!std::strcmp(m,"r8")||!std::strcmp(m,"r8_qk")||!std::strcmp(m,"r8_safe");
}
void* slot=nullptr;
cudaStream_t owner{};
bool bound=false;
namespace r7 {
// One warp per vector. Bound every scaled QK entry by the product of
// the maximum Q and K norms, even for non-square causal attention.
template<class T,int D>
__global__ void norms(const T* src,int rows,unsigned* result){
    int lane=threadIdx.x&31;
    int r=blockIdx.x*8+threadIdx.x/32;
    if(r>=rows)return;
    float sum=0;
    #pragma unroll
    for(int c=0;c<D;c+=32){
        float x=float(src[int64_t(r)*D+c+lane]);
        sum=fmaf(x,x,sum);
    }
    sum=ppg::warp_sum(sum);
    if(!lane)atomicMax(result,__float_as_uint(isfinite(sum)?sum:INFINITY));
}

template<class T,int D>
int bounded(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st,bool narrow){
    if(!slot||(bound&&owner!=st))return -1;
    owner=st;bound=true;
    auto* data=static_cast<unsigned*>(slot);
    if(cudaMemsetAsync(data,0,12,st)!=cudaSuccess)return 1;
    int nq=d.B*d.Nq,nk=d.B*d.Nkv;
    norms<T,D><<<(nq+7)/8,256,0,st>>>(static_cast<const T*>(q),nq,data);
    norms<T,D><<<(nk+7)/8,256,0,st>>>(static_cast<const T*>(k),nk,data+1);
    norms<T,D><<<(nk+7)/8,256,0,st>>>(static_cast<const T*>(v),nk,data+2);
    float m[3];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(m,data,12,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess)return 1;
    // Leave slack for FP32 reductions and MMA rounding. V's norm cap
    // leaves room for up to 2^17 terms, even with BF16 probabilities.
    double limit=std::is_same_v<T,__half>?13.0:48.0;
    double exponent=std::sqrt(double(m[0])*m[1])*double(float(d.scale))*1.4426950408889634;
    if(!(exponent<=limit&&m[2]<=0x1p60f))return -1;
    int rc;
    constexpr int N=D==64?128:64;
    bool wide=N==128&&!narrow&&d.Nkv%128==0;
    if(wide)rc=d.causal?bulk::run<T,D,true,true,false,true,N>(d,q,k,v,o,st):
                        bulk::run<T,D,false,true,false,true,N>(d,q,k,v,o,st);
    else rc=d.causal?bulk::run<T,D,true,true,false,true>(d,q,k,v,o,st):
                     bulk::run<T,D,false,true,false,true>(d,q,k,v,o,st);
    if(rc==0&&std::getenv("PP_ATTN_TRACE"))
        std::fprintf(stderr,"PP_ATTN path=r7_fixed%d bound=%.4g\n",wide?128:64,exponent);
    return rc;
}
} // namespace r7

bool use_r3(){
    const char* m=std::getenv("PP_ATTN_MODE");
    return use_r8()||!std::strcmp(m,"r7")||!std::strcmp(m,"r7_narrow")||!std::strcmp(m,"r6")||!std::strcmp(m,"r5")||!std::strcmp(m,"r4")||!std::strcmp(m,"r3")||!std::strcmp(m,"r3_alloc")||!std::strcmp(m,"r3_pipe");
}

template<class T,int D,int N,int W,class Tile,bool Fast=false,bool Cache=false>
int launch(pp_attn_desc d,const void* Q,const void* K,const void* V,void* O,cudaStream_t st,size_t reserved=0){
    using F=typename Tile::F;
    int groups=(d.Nq+16*W-1)/(16*W);
    int active=d.B*groups;
    int splits=std::min({128,(512+active-1)/active,std::max(1,d.Nkv/256)});
    // Avoid the extra kernel and temporary allocation on short KV ranges.
    if constexpr(Fast)if(d.Nkv<=1024 && active>=32)splits=1;
    bool reuse=use_r3();
    if(reuse&&d.Nq<=16&&d.Nkv>=8192)
        splits=std::min({128,(2048+active-1)/active,d.Nkv/128});
    bool retained=false;
    F* tmp=nullptr;
    if(splits>1){
        size_t bytes=size_t(d.B)*d.Nq*splits*(D+2)*sizeof(F);
        if(reuse&&slot&&reserved<=capacity&&bytes<=capacity-reserved&&(!bound||owner==st)){
            owner=st;bound=true;retained=true;
            tmp=reinterpret_cast<F*>(static_cast<char*>(slot)+reserved);
        }else if(bytes>(128ull<<20)||cudaMallocAsync(reinterpret_cast<void**>(&tmp),bytes,st)!=cudaSuccess){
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
        if(!retained&&cudaFreeAsync(tmp,st)!=cudaSuccess)return 1;
    }
    return rc==cudaSuccess?0:1;
}

namespace r7 {
// Each logical float row becomes two contiguous half rows, so forward's
// row stride and split/merge storage remain unchanged. Pack only once.
template<int D>
__global__ void pack(const float* src,__half* dst,int count,int* bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float x=src[i];
    __half h=__float2half_rn(x);
    __half l=__float2half_rn((x-__half2float(h))*1024.f);
    float err=fabsf((x-__half2float(h))-__half2float(l)*0x1p-10f);
    if(!(fabsf(x)<=16.f&&err<=5e-7f*fabsf(x)+3e-11f))atomicOr(bad,1);
    int pos=i+i/D*D;
    dst[pos]=h;
    dst[pos+D]=l;
}

template<int D,int N>
struct SplitTile {
    using F=float;
    using Tile=ppg::tile::PairTile<__half,D,N,false,true>;
    static constexpr int pitch=D;
    Tile qh,ql;
    __device__ void load(const float* src,int rows){
        int lane=threadIdx.x&31;
        auto p=reinterpret_cast<const __half*>(src);
        #pragma unroll
        for(int k=0;k<D/16;k++)for(int j=0;j<4;j++){
            int r=lane/4+8*(j&1),c=16*k+8*(j>>1)+2*(lane&3);
            qh.q[k].x[j]=r<rows?*reinterpret_cast<const unsigned*>(p+2*r*D+c):0;
            ql.q[k].x[j]=r<rows?*reinterpret_cast<const unsigned*>(p+(2*r+1)*D+c):0;
        }
    }
    __device__ static void stage(float* buf,const float* src,int rows){
        auto p=reinterpret_cast<const __half*>(src);
        auto sm=reinterpret_cast<__half*>(buf);
        for(int i=threadIdx.x;i<N*(D/8);i+=blockDim.x){
            int r=i/(D/8),c=(i%(D/8))*8;
            auto dst=sm+Tile::index(r,c);
            if(r<rows){
                ppg::tile::async16(reinterpret_cast<unsigned*>(dst),p+2*r*D+c);
                ppg::tile::async16(reinterpret_cast<unsigned*>(dst+N*D),p+(2*r+1)*D+c);
            }else{
                *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(dst+N*D)=make_uint4(0,0,0,0);
            }
        }
        ppg::tile::commit_copy();
    }
    __device__ static void ready(){Tile::ready();}
    using ARegs=ppg::tile::ARegs;
    using BRegs=ppg::tile::BRegs;
    // Load each high fragment just once. Share it between the main
    // and cross terms and keep only 16 columns of partial PV sums.
    __device__ static __forceinline__ void product(float (&main)[2][4],float (&cross)[2][4],
            ARegs ah,ARegs al,ARegs bh,ARegs bl){
        #pragma unroll
        for(int t=0;t<2;t++){
            BRegs h{{bh.x[2*t],bh.x[2*t+1]}},l{{bl.x[2*t],bl.x[2*t+1]}};
            ppg::tile::mma_f<false>(main[t],ah,h);
            ppg::tile::mma_f<false>(cross[t],al,h);
            ppg::tile::mma_f<false>(cross[t],ah,l);
        }
    }
    __device__ void abt(Acc<float,N>& scores,const float* buf) const {
        auto k=reinterpret_cast<const __half*>(buf);
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int n=0;n<N/16;n++){
            float main[2][4]={},cross[2][4]={};
            #pragma unroll
            for(int i=0;i<D/16;i++){
                int pos=Tile::index(16*n+(lane&7)+8*(lane>>4),16*i+8*((lane>>3)&1));
                auto hi=ppg::tile::frag_a(static_cast<unsigned>(__cvta_generic_to_shared(k+pos)));
                auto lo=ppg::tile::frag_a(static_cast<unsigned>(__cvta_generic_to_shared(k+pos+N*D)));
                product(main,cross,qh.q[i],ql.q[i],hi,lo);
            }
            #pragma unroll
            for(int t=0;t<2;t++)for(int j=0;j<4;j++)
                scores.x[2*n+t][j]=fmaf(cross[t][j],0x1p-10f,main[t][j]);
        }
    }
    __device__ static void ab(Acc<float,D>& out,const Acc<float,N>& p,const float* buf){
        auto v=reinterpret_cast<const __half*>(buf);
        ARegs hi[N/16],lo[N/16];
        #pragma unroll
        for(int i=0;i<N/16;i++)for(int j=0;j<4;j++){
            const float* x=p.x[2*i+(j>>1)]+2*(j&1);
            hi[i].x[j]=Tile::weights(x[0],x[1]);
            float a=(x[0]-__half2float(__float2half_rn(x[0])))*1024.f;
            float b=(x[1]-__half2float(__float2half_rn(x[1])))*1024.f;
            lo[i].x[j]=Tile::weights(a,b);
        }
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int n=0;n<D/16;n++){
            float main[2][4]={},cross[2][4]={};
            #pragma unroll
            for(int i=0;i<N/16;i++){
                auto vh=Tile::load_value(v,i,n,lane);
                auto vl=Tile::load_value(v+N*D,i,n,lane);
                product(main,cross,hi[i],lo[i],vh,vl);
            }
            #pragma unroll
            for(int t=0;t<2;t++)for(int j=0;j<4;j++)
                out.x[2*n+t][j]+=fmaf(cross[t][j],0x1p-10f,main[t][j]);
        }
    }
};

template<int D>
int residual(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    size_t nq=size_t(d.B)*d.Nq*D,nk=size_t(d.B)*d.Nkv*D;
    size_t bytes=(nq+2*nk)*sizeof(float);
    if(bytes>(80ull<<20))return -1;
    // Keep packed inputs disjoint from split reduction storage.
    const bool reuse=use_r8()&&slot&&bytes+256<=capacity&&(!bound||owner==st);
    void* storage=reuse?slot:nullptr;
    if(reuse){owner=st;bound=true;}
    else if(cudaMallocAsync(&storage,bytes+256,st)!=cudaSuccess){cudaGetLastError();return -1;}
    auto* base=static_cast<__half*>(storage);
    auto* keys=base+2*nq;
    auto* values=keys+2*nk;
    auto* flag=reinterpret_cast<int*>(values+2*nk);
    int rc=1;
    if(cudaMemsetAsync(flag,0,sizeof(int),st)==cudaSuccess){
        pack<D><<<(nq+255)/256,256,0,st>>>(static_cast<const float*>(q),base,int(nq),flag);
        pack<D><<<(nk+255)/256,256,0,st>>>(static_cast<const float*>(k),keys,int(nk),flag);
        pack<D><<<(nk+255)/256,256,0,st>>>(static_cast<const float*>(v),values,int(nk),flag);
        int bad=1;
        if(cudaGetLastError()==cudaSuccess&&cudaMemcpyAsync(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost,st)==cudaSuccess&&
           cudaStreamSynchronize(st)==cudaSuccess){
            if(bad)rc=-1;
            else{
                if(std::getenv("PP_ATTN_TRACE"))std::fprintf(stderr,"PP_ATTN path=%s\n",reuse?"r8_split16":"r7_split16");
                rc=launch<float,D,32,4,SplitTile<D,32>,true>(d,base,keys,values,o,st,reuse?bytes+256:0);
            }
        }
    }
    if(!reuse&&cudaFreeAsync(storage,st)!=cudaSuccess)return 1;
    return rc;
}
} // namespace r7

namespace r8 {
// Check four pairs per thread. For BF16 the same pass writes half panels.
// No atomics on the normal path. Signed magnitudes also reject NaN/Inf.
template<bool Convert>
__global__ void prepare(const uint4* src,uint4* dst,int n,int* bad){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    uint4 u=src[i];
    unsigned x[4]={u.x,u.y,u.z,u.w};
    constexpr unsigned limit=Convert?0x4100u:0x4800u; // 8 in BF16 or FP16
    bool reject=false;
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned v=x[j];
        reject|=(v&0x7fffu)>limit||((v>>16)&0x7fffu)>limit;
        if constexpr(Convert){
            float a=__uint_as_float(v<<16),b=__uint_as_float(v&0xffff0000u);
            x[j]=ppg::tile::PairTile<__half,64,64,true,true>::weights(a,b);
        }
    }
    if constexpr(Convert)dst[i]=make_uint4(x[0],x[1],x[2],x[3]);
    // D and both sequence lengths make n a multiple of 32.
    if(__any_sync(0xffffffff,reject)&&(threadIdx.x&31)==0)atomicOr(bad,1);
}

template<class T,int D,int Math>
int panels(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    constexpr bool convert=std::is_same_v<T,__nv_bfloat16>;
    size_t nq=size_t(d.Nq)*D,nk=size_t(d.Nkv)*D;
    if(!slot||(bound&&owner!=st)||((reinterpret_cast<uintptr_t>(q)|reinterpret_cast<uintptr_t>(k)|
        reinterpret_cast<uintptr_t>(v)|reinterpret_cast<uintptr_t>(o))&15))return -1;
    int chunk=convert?int((capacity-256)/(2*(nq+2*nk))):d.B;
    if(chunk<1)return -1;
    bound=true;owner=st;
    auto* bad=static_cast<int*>(slot);
    auto* buf=reinterpret_cast<__half*>(static_cast<char*>(slot)+256);
    for(int start=0;start<d.B;start+=chunk){
        pp_attn_desc part=d;
        part.B=std::min(chunk,d.B-start);
        const T* src[]={static_cast<const T*>(q)+start*nq,static_cast<const T*>(k)+start*nk,
                        static_cast<const T*>(v)+start*nk};
        T* output=static_cast<T*>(o)+start*nq;
        const void* input[3];
        if(cudaMemsetAsync(bad,0,4,st)!=cudaSuccess)return 1;
        __half* dst=buf;
        for(int j=0;j<3;j++){
            size_t count=part.B*(j?nk:nq);
            prepare<convert><<<unsigned((count/8+255)/256),256,0,st>>>(
                reinterpret_cast<const uint4*>(src[j]),reinterpret_cast<uint4*>(dst),int(count/8),bad);
            if constexpr(convert){input[j]=dst;dst+=count;}
            else input[j]=src[j];
        }
        int reject=1;
        if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&reject,bad,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
           cudaStreamSynchronize(st)!=cudaSuccess)return 1;
        // QK <= 128*8*8, and R5's lazy shift caps weights at 64.
        // PV <= 64*64*8 before widening to FP32. Fall back by chunk.
        int rc=-1;
        if(!reject){
            rc=d.causal?bulk::run<__half,D,true,true,false,false,64,Math,T>(
                    part,input[0],input[1],input[2],output,st):
                bulk::run<__half,D,false,true,false,false,64,Math,T>(
                    part,input[0],input[1],input[2],output,st);
        }
        bool fallback=rc<0;
        if(fallback){
            rc=d.causal?bulk::run<T,D,true,true>(part,src[0],src[1],src[2],output,st):
                        bulk::run<T,D,false,true>(part,src[0],src[1],src[2],output,st);
        }
        if(std::getenv("PP_ATTN_TRACE"))
            std::fprintf(stderr,"PP_ATTN path=%s batch_start=%d count=%d range_reject=%d\n",
                         fallback?"r8_fallback":Math==1?"r8_half":"r8_qk",start,part.B,reject);
        // Never rerun a chunk after an output launch. A failed setup
        // on a later chunk may still use the standard native kernel.
        if(rc<0)rc=run_native<T,D,4>(part,src[0],src[1],src[2],output,st);
        if(rc)return 1;
    }
    return 0;
}
} // namespace r8

template<class T,int D>
int route(pp_attn_desc d,const void* q,const void* k,const void* v,void* o,cudaStream_t st){
    const char* mode=std::getenv("PP_ATTN_MODE");
    bool narrow=mode&&!std::strcmp(mode,"r7_narrow");
    bool next=use_r8();
    bool latest=next||!std::strcmp(mode,"r7")||narrow;
    bool old=mode&&std::strcmp(mode,"r1")==0;
    if(use_r3()){
        bool pipeline=!mode||std::strcmp(mode,"r3_alloc")!=0;
        if constexpr(!std::is_same_v<T,float>){
            if(pipeline&&d.Nq>=256&&d.Nkv>=1024&&float(d.scale)>0&&float(d.scale)<1e30f){
                if((latest||!std::strcmp(mode,"r6")||!std::strcmp(mode,"r5")||!std::strcmp(mode,"r4"))&&d.Nq%128==0&&d.Nkv%64==0&&
                   d.Nkv>=2048&&d.B*(d.Nq/128)>=512){
                    bool lazy=(latest||!std::strcmp(mode,"r6")||!std::strcmp(mode,"r5"))&&d.tol>=.01&&float(d.scale)>=0x1p-30f;
                    if(next&&d.tol>=.02&&d.scale>=0x1p-20&&d.scale<=.125&&d.Nkv>=4096&&
                       d.B*d.Nq>=262144&&(!mode||std::strcmp(mode,"r8_safe"))){
                        int rc=mode&&!std::strcmp(mode,"r8_qk")?
                            r8::panels<T,D,2>(d,q,k,v,o,st):r8::panels<T,D,1>(d,q,k,v,o,st);
                        if(rc>=0)return rc;
                    }
                    if(!next&&latest&&lazy&&d.Nkv>=4096){
                        int rc=r7::bounded<T,D>(d,q,k,v,o,st,narrow);
                        if(rc>=0)return rc;
                    }
                    bool stagger=lazy&&mode&&!std::strcmp(mode,"r6")&&d.Nkv>=4096;
                    int rc=stagger?(d.causal?bulk::run<T,D,true,true,true>(d,q,k,v,o,st):
                                              bulk::run<T,D,false,true,true>(d,q,k,v,o,st)):
                           lazy?(d.causal?bulk::run<T,D,true,true>(d,q,k,v,o,st):bulk::run<T,D,false,true>(d,q,k,v,o,st)):
                                (d.causal?bulk::run<T,D,true,false>(d,q,k,v,o,st):bulk::run<T,D,false,false>(d,q,k,v,o,st));
                    if(std::getenv("PP_ATTN_TRACE"))std::fprintf(stderr,"PP_ATTN path=%s\n",rc<0?"r3_fallback":stagger?"r6_stagger":lazy?"r5_bulk":"r4_bulk");
                    if(rc>=0)return rc;
                }
                if constexpr(D==64){
                    if(d.B*(d.Nq/128)>=512)return run_native<T,D,8>(d,q,k,v,o,st);
                }
                return run_native<T,D,4>(d,q,k,v,o,st);
            }
            if(d.Nq<=16)old=true;
        }else{
            if((latest||!std::strcmp(mode,"r6")||!std::strcmp(mode,"r5")||!std::strcmp(mode,"r4")||!std::strcmp(mode,"r3"))&&d.tol>=1e-4&&d.Nkv>=512){
                // Keep the TF32 path for irregular D=64 shapes. Its
                // packed alternative regressed on short, ragged queries.
                bool aligned=d.Nq%64==0&&d.Nkv%32==0;
                if(latest&&(!next||aligned)&&d.Nq>=512&&d.Nkv>=4096&&d.Nkv<=16384&&
                   d.scale>0&&d.scale<=.125&&d.tol>=1e-4){
                    int rc=r7::residual<D>(d,q,k,v,o,st);
                    if(rc>=0)return rc;
                    if(std::getenv("PP_ATTN_TRACE"))std::fprintf(stderr,"PP_ATTN path=r7_tf32_fallback\n");
                }
                else if(next&&std::getenv("PP_ATTN_TRACE"))std::fprintf(stderr,"PP_ATTN path=r8_tf32\n");
                // 48 KiB at D=128 and 32 KiB at D=64, including Q.
                constexpr int W=D==128?2:4;
                return launch<T,D,32,W,ppg::tile::ResidualTile<D,32>,true,true>(d,q,k,v,o,st);
            }
            if(D==128||d.Nkv<=1024)old=true;
        }
    }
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

int pp_attn_init(){
    if(use_r3()&&!slot){
        capacity=(use_r8()?128ull:40ull)<<20;
        if(cudaMalloc(&slot,capacity)!=cudaSuccess){
            slot=nullptr;capacity=0;cudaGetLastError();
        }
    }
    return 0;
}
void pp_attn_finalize(){
    if(slot)cudaFree(slot);
    slot=nullptr;bound=false;capacity=0;
}
int pp_attention(const pp_attn_desc* desc,const void* q,const void* k,
                            const void* v,void* o,cudaStream_t stream){
    if(!desc||!q||!k||!v||!o||desc->B<1||desc->B>256||
       desc->Nq<1||desc->Nq>32768||desc->Nkv<1||desc->Nkv>131072||
       (desc->causal&&desc->Nq>desc->Nkv)||!std::isfinite(desc->scale))return 1;
    if(desc->D==64)return dispatch<64>(*desc,q,k,v,o,stream);
    if(desc->D==128)return dispatch<128>(*desc,q,k,v,o,stream);
    return 1;
}
