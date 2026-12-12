#pragma once
#include "pp_gemm.h"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
#include <type_traits>
#include <math.h>

namespace ppg {
template<pp_dtype_t D> __device__ __forceinline__ double read(const void* p,int64_t i) {
    if constexpr(D==PP_FP16) return __half2float(static_cast<const __half*>(p)[i]);
    else if constexpr(D==PP_BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
    else if constexpr(D==PP_FP32) return static_cast<const float*>(p)[i];
    else return static_cast<const double*>(p)[i];
}
__device__ __forceinline__ double load_as_double(const void* p,pp_dtype_t d,int64_t i) {
    switch(d) {
    case PP_FP16: return read<PP_FP16>(p,i);
    case PP_BF16: return read<PP_BF16>(p,i);
    case PP_FP32: return read<PP_FP32>(p,i);
    default: return read<PP_FP64>(p,i);
    }
}
__device__ __forceinline__ void store_from_double(void* p,pp_dtype_t d,int64_t i,double v) {
    switch(d) {
    case PP_FP16: static_cast<__half*>(p)[i]=__double2half(v); break;
    case PP_BF16: static_cast<__nv_bfloat16*>(p)[i]=__double2bfloat16(v); break;
    case PP_FP32: static_cast<float*>(p)[i]=float(v); break;
    default: static_cast<double*>(p)[i]=v;
    }
}
__device__ __forceinline__ int64_t ai(const pp_gemm_desc& d,int b,int i,int k) {
    return int64_t(b)*d.strideA+(d.opA==PP_OP_N?int64_t(i)*d.lda+k:int64_t(k)*d.lda+i);
}
__device__ __forceinline__ int64_t bi(const pp_gemm_desc& d,int b,int k,int j) {
    return int64_t(b)*d.strideB+(d.opB==PP_OP_N?int64_t(k)*d.ldb+j:int64_t(j)*d.ldb+k);
}
__device__ __forceinline__ void finish(const pp_gemm_desc& d,void* C,int b,int i,int j,double acc) {
    int64_t idx=int64_t(b)*d.strideC+int64_t(i)*d.ldc+j;
    double r=d.alpha*acc;
    if(d.beta!=0.0) r+=d.beta*load_as_double(C,d.typeC,idx);
    store_from_double(C,d.typeC,idx,r);
}
template<typename T> __device__ __forceinline__ T madd(T a,T b,T c) {
    if constexpr(sizeof(T)==sizeof(float)) return fmaf(a,b,c);
    else return fma(a,b,c);
}
// Compute one thread's register tile from shared-memory operands.
// Caller owns loading and block-wide synchronization.
template<class T,int BM,int BN,int BK,int TM,int TN>
__device__ __forceinline__ void simt_tile(const T (&a)[BM][BK],const T (&b)[BK][BN],
                                         int ty,int tx,T (&acc)[TM][TN]) {
    #pragma unroll
    for(int k=0;k<BK;k++) {
        T ar[TM],br[TN];
        #pragma unroll
        for(int r=0;r<TM;r++) ar[r]=a[ty*TM+r][k];
        #pragma unroll
        for(int c=0;c<TN;c++) br[c]=b[k][tx*TN+c];
        #pragma unroll
        for(int r=0;r<TM;r++) {
            #pragma unroll
            for(int c=0;c<TN;c++) acc[r][c]=madd(ar[r],br[c],acc[r][c]);
        }
    }
}
namespace w=nvcuda::wmma;
// Warp collective API: every lane calls these with identical pointers/strides.
// A/B use row-major logical layout. Callers provide aligned shared memory.
template<class T> using FragA=w::fragment<w::matrix_a,16,16,16,T,w::row_major>;
template<class T> using FragB=w::fragment<w::matrix_b,16,16,16,T,w::row_major>;
using FragC=w::fragment<w::accumulator,16,16,16,float>;
__device__ __forceinline__ void clear(FragC& c) { w::fill_fragment(c,0.0f); }
template<class T> __device__ __forceinline__ void warp_mma(
    FragC& c,const T* a,int lda,const T* b,int ldb) {
    FragA<T> af; FragB<T> bf;
    w::load_matrix_sync(af,a,lda);
    w::load_matrix_sync(bf,b,ldb);
    w::mma_sync(c,af,bf,c);
}
__device__ __forceinline__ void warp_store(float* p,int ld,const FragC& c) {
    w::store_matrix_sync(p,c,ld,w::mem_row_major);
}
template<class T> __device__ __forceinline__ T quantize(double x) {
    if constexpr(sizeof(T)==2) {
        if constexpr(std::is_same_v<T,__half>) return __double2half(x);
        else return __double2bfloat16(x);
    } else return T(x);
}
template<class T> __device__ __forceinline__ double dequantize(T x) {
    if constexpr(std::is_same_v<T,__half>) return __half2float(x);
    else if constexpr(std::is_same_v<T,__nv_bfloat16>) return __bfloat162float(x);
    else return double(x);
}
template<class T> __device__ __forceinline__ T warp_sum(T v) {
    #pragma unroll
    for(int off=16;off;off/=2) v+=__shfl_down_sync(0xffffffff,v,off);
    return v;
}
} // namespace ppg

// Shared register fragments, tensor operations and staging for both drivers.
namespace ppg::tile {
// A shared copy stage for 2D tensor maps. The caller accounts for
// all bytes in a stage with one barrier arrival after the final copy.
struct BulkCopy2D {
    using Barrier=cuda::barrier<cuda::thread_scope_block>;
    __device__ static __forceinline__ void publish_barrier(){
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __device__ static __forceinline__ void load(Barrier& bar,void* dst,
            const CUtensorMap* map,int x,int y){
        int32_t coord[2]={x,y};
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
            dst,map,coord,cuda::device::barrier_native_handle(bar));
    }
};

struct ARegs { unsigned x[4]; };
struct BRegs { unsigned x[2]; };
template<bool SW> __device__ __forceinline__ int slot(int r,int word){
    // 16 words/row; preserve each 16-byte vector and permute its bank group.
    if constexpr(SW) return ((word/4)^((r>>1)&3))*4+word%4;
    return word;
}
template<bool SW> __device__ __forceinline__ unsigned* addr(unsigned* base,int r,int word){
    return base+r*16+slot<SW>(r,word);
}
template<bool SW,bool LDM> __device__ __forceinline__ ARegs load_a(unsigned* base,int r,int k,int lane){
    ARegs a;
    if constexpr(LDM){
        int rr=r+(lane&15),kk=k+(lane>>4)*4;
        unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<SW>(base,rr,kk)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     :"=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]):"r"(s));
    }else{
        int rr=r+lane/4,kk=k+lane%4;
        a.x[0]=*addr<SW>(base,rr,kk);
        a.x[1]=*addr<SW>(base,rr+8,kk);
        a.x[2]=*addr<SW>(base,rr,kk+4);
        a.x[3]=*addr<SW>(base,rr+8,kk+4);
    }
    return a;
}
template<bool SW,bool LDM> __device__ __forceinline__ BRegs load_b(unsigned* base,int r,int k,int lane){
    BRegs b;
    if constexpr(LDM){
        int rr=r+(lane&7),kk=k+((lane>>3)&1)*4;
        unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<SW>(base,rr,kk)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     :"=r"(b.x[0]),"=r"(b.x[1]):"r"(s));
    }else{
        int rr=r+lane/4,kk=k+lane%4;
        b.x[0]=*addr<SW>(base,rr,kk);
        b.x[1]=*addr<SW>(base,rr,kk+4);
    }
    return b;
}
template<bool BF> __device__ __forceinline__ void mma_f(float (&c)[4],ARegs a,BRegs b){
    if constexpr(BF){
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                     :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
    }else{
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                     :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
    }
}
__device__ __forceinline__ void mma_i(int (&c)[4],ARegs a,BRegs b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
                 :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}
__device__ __forceinline__ void async16(unsigned* dst,const void* src){
    unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(s),"l"(src):"memory");
}
__device__ __forceinline__ void commit_copy(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait_copy(){asm volatile("cp.async.wait_group 0;":::"memory");}

__device__ __forceinline__ void cp16(unsigned dst,const void* src){
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
}
__device__ __forceinline__ void wait1(){asm volatile("cp.async.wait_group 1;":::"memory");}
__device__ __forceinline__ ARegs frag_a(unsigned s){
    ARegs a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]):"r"(s));
    return a;
}
__device__ __forceinline__ BRegs frag_b(unsigned s){
    BRegs a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        :"=r"(a.x[0]),"=r"(a.x[1]):"r"(s));
    return a;
}
// Each group of four lanes owns two rows of a 16x8 accumulator.
// Registers 0,1 are row lane/4 and 2,3 are row lane/4+8.
template<class F,int N> struct Acc {
    F x[N/8][4];
};

template<class T,int D,int N>
struct TensorTile {
    using F=float;
    static constexpr bool bf=std::is_same_v<T,__nv_bfloat16>;
    static constexpr int pitch=D;
    ARegs q[D/16];

    __device__ static int offset(int row,int col){
        // XOR eight aligned 16-byte chunks to spread rows over banks.
        return row*D+(col^((row&7)*8));
    }
    __device__ static void stage(T* sm,const T* src,int rows){
        for(int i=threadIdx.x;i<N*(D/8);i+=blockDim.x){
            int r=i/(D/8),c=(i%(D/8))*8;
            T* dst=sm+offset(r,c);
            if(r<rows)async16(reinterpret_cast<unsigned*>(dst),src+r*D+c);
            else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
        }
        commit_copy();
    }
    __device__ static void ready(){wait_copy();__syncthreads();}
    __device__ void load(const T* a,int rows){
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<D/16;k++){
            #pragma unroll
            for(int j=0;j<4;j++){
                int r=lane/4+8*(j&1),c=16*k+8*(j>>1)+2*(lane&3);
                q[k].x[j]=r<rows?*reinterpret_cast<const unsigned*>(a+r*D+c):0;
            }
        }
    }
    __device__ void abt(Acc<float,N>& s,const T* b) const {
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<D/16;k++){
            #pragma unroll
            for(int n=0;n<N/8;n++){
                int pos=offset(8*n+(lane&7),16*k+8*((lane>>3)&1));
                auto f=frag_b(static_cast<unsigned>(__cvta_generic_to_shared(b+pos)));
                mma_f<bf>(s.x[n],q[k],f);
            }
        }
    }
    __device__ static unsigned pair(float x,float y){
        if constexpr(bf)return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(x)))|
            (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(y)))<<16);
        else return unsigned(__half_as_ushort(__float2half_rn(x)))|
            (unsigned(__half_as_ushort(__float2half_rn(y)))<<16);
    }
    __device__ static void ab(Acc<float,D>& o,const Acc<float,N>& p,const T* v){
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<N/16;k++){
            ARegs a;
            #pragma unroll
            for(int j=0;j<4;j++){
                const float* x=p.x[2*k+(j>>1)]+2*(j&1);
                a.x[j]=pair(x[0],x[1]);
            }
            #pragma unroll
            for(int n=0;n<D/8;n++){
                unsigned ptr=static_cast<unsigned>(__cvta_generic_to_shared(v+offset(16*k+(lane&15),8*n)));
                BRegs b;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    :"=r"(b.x[0]),"=r"(b.x[1]):"r"(ptr));
                mma_f<bf>(o.x[n],a,b);
            }
        }
    }
};

// Load two adjacent 8-column B fragments in a single warp instruction.
// The K tile is already transposed logically. V needs ldmatrix.trans.
template<class T,int D,int N,bool Striped=false,bool Packed=false>
struct PairTile : TensorTile<T,D,N> {
    using Base=TensorTile<T,D,N>;
    __device__ static unsigned weights(float x,float y){
        if constexpr(!Packed)return Base::pair(x,y);
        unsigned bits;
        // PTX packs the first source in the upper half of the register.
        if constexpr(Base::bf)
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;":"=r"(bits):"f"(x),"f"(y));
        else
            asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(bits):"f"(x),"f"(y));
        return bits;
    }
    __device__ static int index(int r,int c){
        if constexpr(Striped)return (c/64)*N*64+r*64+((c%64)^((r&7)*8));
        return Base::offset(r,c);
    }
    __device__ static __forceinline__ ARegs load_value(const T* value,int i,int j,int lane){
        int va=index(16*i+(lane&15),16*j+8*(lane>>4));
        unsigned ptr=static_cast<unsigned>(__cvta_generic_to_shared(value+va));
        ARegs v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            :"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]):"r"(ptr));
        return v;
    }
    static_assert(N%16==0 && D%16==0);
    __device__ void abt(Acc<float,N>& s,const T* b) const {
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<D/16;k++){
            #pragma unroll
            for(int n=0;n<N/16;n++){
                int pos=index(16*n+(lane&7)+8*(lane>>4),16*k+8*((lane>>3)&1));
                auto f=frag_a(static_cast<unsigned>(__cvta_generic_to_shared(b+pos)));
                mma_f<Base::bf>(s.x[2*n],this->q[k],BRegs{{f.x[0],f.x[1]}});
                mma_f<Base::bf>(s.x[2*n+1],this->q[k],BRegs{{f.x[2],f.x[3]}});
            }
        }
    }
    __device__ static void ab(Acc<float,D>& o,const Acc<float,N>& p,const T* v){
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<N/16;k++){
            ARegs a;
            #pragma unroll
            for(int j=0;j<4;j++){
                const float* x=p.x[2*k+(j>>1)]+2*(j&1);
                a.x[j]=weights(x[0],x[1]);
            }
            #pragma unroll
            for(int n=0;n<D/16;n++){
                auto f=load_value(v,k,n,lane);
                mma_f<Base::bf>(o.x[2*n],a,BRegs{{f.x[0],f.x[1]}});
                mma_f<Base::bf>(o.x[2*n+1],a,BRegs{{f.x[2],f.x[3]}});
            }
        }
    }
};

// A half accumulator has the same four values as a float accumulator,
// packed as two adjacent-column pairs. Never carry half sums across panels.
__device__ __forceinline__ void mma_h(unsigned (&z)[2],ARegs a,BRegs b){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 :"+r"(z[0]),"+r"(z[1])
                 :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}

template<int D,bool HalfPV>
struct HalfPanel : PairTile<__half,D,64,true,true> {
    using Base=PairTile<__half,D,64,true,true>;
    __device__ static __forceinline__ void expand(float (&v)[4],const unsigned (&p)[2],bool add){
        #pragma unroll
        for(int h=0;h<2;h++){
            float x=__half2float(__ushort_as_half(static_cast<unsigned short>(p[h])));
            float y=__half2float(__ushort_as_half(static_cast<unsigned short>(p[h]>>16)));
            v[2*h]=add?v[2*h]+x:x;
            v[2*h+1]=add?v[2*h+1]+y:y;
        }
    }
    __device__ static __forceinline__ unsigned max_pair(unsigned a,unsigned b){
        unsigned r;
        asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(a),"r"(b));
        return r;
    }
    __device__ __forceinline__ void abt(Acc<float,64>& s,const __half* k,float (&peaks)[2]) const {
        int lane=threadIdx.x&31;
        unsigned sums[8][2]={};
        #pragma unroll
        for(int i=0;i<D/16;i++){
            #pragma unroll
            for(int n=0;n<4;n++){
                int pos=Base::index(16*n+(lane&7)+8*(lane>>4),16*i+8*((lane>>3)&1));
                auto f=frag_a(static_cast<unsigned>(__cvta_generic_to_shared(k+pos)));
                mma_h(sums[2*n],this->q[i],BRegs{{f.x[0],f.x[1]}});
                mma_h(sums[2*n+1],this->q[i],BRegs{{f.x[2],f.x[3]}});
            }
        }
        // Reduce adjacent pairs while still packed. The masked diagonal
        // ignores this result and computes its maximum after masking.
        #pragma unroll
        for(int h=0;h<2;h++){
            unsigned a=max_pair(sums[0][h],sums[1][h]);
            unsigned b=max_pair(sums[2][h],sums[3][h]);
            unsigned c=max_pair(sums[4][h],sums[5][h]);
            unsigned d=max_pair(sums[6][h],sums[7][h]);
            unsigned m=max_pair(max_pair(a,b),max_pair(c,d));
            peaks[h]=fmaxf(__half2float(__ushort_as_half(static_cast<unsigned short>(m))),
                           __half2float(__ushort_as_half(static_cast<unsigned short>(m>>16))));
        }
        #pragma unroll
        for(int n=0;n<8;n++)expand(s.x[n],sums[n],false);
    }
    __device__ static __forceinline__ void ab(Acc<float,D>& out,const Acc<float,64>& p,const __half* v){
        if constexpr(!HalfPV){
            Base::ab(out,p,v);
        }else{
            ARegs prob[4];
            #pragma unroll
            for(int i=0;i<4;i++)for(int j=0;j<4;j++){
                const float* x=p.x[2*i+(j>>1)]+2*(j&1);
                prob[i].x[j]=Base::weights(x[0],x[1]);
            }
            // Sum 64 terms per output in half, then widen once for
            // the long sequence reduction and future softmax rescales.
            unsigned sums[D/8][2]={};
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int n=0;n<D/16;n++){
                    auto f=Base::load_value(v,i,n,threadIdx.x&31);
                    mma_h(sums[2*n],prob[i],BRegs{{f.x[0],f.x[1]}});
                    mma_h(sums[2*n+1],prob[i],BRegs{{f.x[2],f.x[3]}});
                }
            }
            #pragma unroll
            for(int n=0;n<D/8;n++)expand(out.x[n],sums[n],true);
        }
    }
};

// Interleave QK(t) and P(t-1)V(t-1) without changing either sum's K order.
// The retained probabilities only cost 16 packed registers per thread.
template<class T,int D>
struct PipelinedTile : PairTile<T,D,64,true,true> {
    using Base=PairTile<T,D,64,true,true>;
    ARegs prob[4];

    __device__ __forceinline__ void retain(const Acc<float,64>& s){
        #pragma unroll
        for(int k=0;k<4;k++)for(int j=0;j<4;j++){
            const float* x=s.x[2*k+(j>>1)]+2*(j&1);
            prob[k].x[j]=Base::weights(x[0],x[1]);
        }
    }
    using Base::load_value;
    __device__ __forceinline__ void products(Acc<float,64>& s,Acc<float,D>& o,
                                            const T* key,const T* value) const {
        constexpr int stripes=D/16;
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int k=0;k<stripes;k++){
            #pragma unroll
            for(int n=0;n<4;n++){
                int t=k*4+n,i=t/stripes,j=t%stripes;
                int ka=Base::index(16*n+(lane&7)+8*(lane>>4),16*k+8*((lane>>3)&1));
                auto b=frag_a(static_cast<unsigned>(__cvta_generic_to_shared(key+ka)));
                auto v=load_value(value,i,j,lane);
                mma_f<Base::bf>(s.x[2*n],this->q[k],BRegs{{b.x[0],b.x[1]}});
                mma_f<Base::bf>(o.x[2*j],prob[i],BRegs{{v.x[0],v.x[1]}});
                mma_f<Base::bf>(s.x[2*n+1],this->q[k],BRegs{{b.x[2],b.x[3]}});
                mma_f<Base::bf>(o.x[2*j+1],prob[i],BRegs{{v.x[2],v.x[3]}});
            }
        }
    }
    __device__ __forceinline__ void drain(Acc<float,D>& o,const T* value) const {
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int j=0;j<D/16;j++){
                auto v=load_value(value,i,j,lane);
                mma_f<Base::bf>(o.x[2*j],prob[i],BRegs{{v.x[0],v.x[1]}});
                mma_f<Base::bf>(o.x[2*j+1],prob[i],BRegs{{v.x[2],v.x[3]}});
            }
        }
    }
};

// Three-term FP32 tile. Each logical row stores the leading half
// vector followed by its residual scaled by 1024. Like ResidualTile,
// this implements both A*B^T and A*B with FP32 accumulation.
template<int D,int N>
struct SplitTile {
    static_assert(D%16==0&&N%16==0);
    using F=float;
    using Tile=PairTile<__half,D,N,false,true>;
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
                async16(reinterpret_cast<unsigned*>(dst),p+2*r*D+c);
                async16(reinterpret_cast<unsigned*>(dst+N*D),p+(2*r+1)*D+c);
            }else{
                *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(dst+N*D)=make_uint4(0,0,0,0);
            }
        }
        commit_copy();
    }
    __device__ static void ready(){Tile::ready();}
    // Load each high fragment just once. Share it between the main
    // and cross terms and keep only 16 columns of partial PV sums.
    __device__ static __forceinline__ void product(float (&main)[2][4],float (&cross)[2][4],
            ARegs ah,ARegs al,ARegs bh,ARegs bl){
        #pragma unroll
        for(int t=0;t<2;t++){
            BRegs h{{bh.x[2*t],bh.x[2*t+1]}},l{{bl.x[2*t],bl.x[2*t+1]}};
            mma_f<false>(main[t],ah,h);
            mma_f<false>(cross[t],al,h);
            mma_f<false>(cross[t],ah,l);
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
                auto hi=frag_a(static_cast<unsigned>(__cvta_generic_to_shared(k+pos)));
                auto lo=frag_a(static_cast<unsigned>(__cvta_generic_to_shared(k+pos+N*D)));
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

// FP32 input, split each operand into two TF32 terms. Keep the correction
// products separate from the large product until the end of the tile.
template<int D,int N>
struct ResidualTile {
    using F=float;
    static constexpr int pitch=D;
    const float* q;
    struct Split {unsigned hi,lo;};
    __device__ static unsigned round_tf(float x){
        unsigned r;
        asm("cvt.rna.tf32.f32 %0, %1;":"=r"(r):"f"(x));
        return r;
    }
    __device__ static Split split(float x){
        unsigned h=round_tf(x);
        return {h,round_tf(x-__uint_as_float(h))};
    }
    __device__ static void product(float (&c)[4],ARegs a,BRegs b){
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
            :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
    }
    __device__ static int off(int r,int c){return r*D+(c^((r&7)*4));}
    __device__ void cache_query(float* sm,const float* src,int rows){
        for(int i=threadIdx.x&31;i<16*(D/4);i+=32){
            int r=i/(D/4),c=(i%(D/4))*4;
            *reinterpret_cast<float4*>(sm+off(r,c))=r<rows?
                *reinterpret_cast<const float4*>(src+r*D+c):make_float4(0,0,0,0);
        }
        q=sm;
    }
    __device__ static void stage(float* sm,const float* src,int rows){
        for(int i=threadIdx.x;i<N*(D/4);i+=blockDim.x){
            int r=i/(D/4),c=(i%(D/4))*4;
            float* dst=sm+off(r,c);
            if(r<rows)async16(reinterpret_cast<unsigned*>(dst),src+r*D+c);
            else *reinterpret_cast<float4*>(dst)=make_float4(0,0,0,0);
        }
        commit_copy();
    }
    __device__ static void ready(){wait_copy();__syncthreads();}
    __device__ void abt(Acc<float,N>& s,const float* k) const {
        int lane=threadIdx.x&31;
        Acc<float,N> correction{};
        #pragma unroll 2
        for(int i=0;i<D;i+=8){
            ARegs hi,lo;
            #pragma unroll
            for(int j=0;j<4;j++){
                Split a=split(q[off(lane/4+8*(j&1),i+4*(j>>1)+(lane&3))]);
                hi.x[j]=a.hi;lo.x[j]=a.lo;
            }
            #pragma unroll
            for(int n=0;n<N/8;n++){
                BRegs bh,bl;
                #pragma unroll
                for(int j=0;j<2;j++){
                    Split b=split(k[off(n*8+lane/4,i+j*4+(lane&3))]);
                    bh.x[j]=b.hi;bl.x[j]=b.lo;
                }
                product(s.x[n],hi,bh);
                product(correction.x[n],lo,bh);
                product(correction.x[n],hi,bl);
            }
        }
        #pragma unroll
        for(int n=0;n<N/8;n++)for(int j=0;j<4;j++)s.x[n][j]+=correction.x[n][j];
    }
    __device__ static void ab(Acc<float,D>& out,const Acc<float,N>& p,const float* v){
        int lane=threadIdx.x&31;
        ARegs hi[N/8],lo[N/8];
        #pragma unroll
        for(int n=0;n<N/8;n++){
            #pragma unroll
            for(int j=0;j<4;j++){
                // P has adjacent columns in each lane. TF32 A needs
                // consecutive lanes to represent consecutive columns.
                int src=(lane&3)/2+2*(j>>1);
                float x=__shfl_sync(0xffffffff,p.x[n][2*(j&1)],src,4);
                float y=__shfl_sync(0xffffffff,p.x[n][2*(j&1)+1],src,4);
                Split a=split((lane&1)?y:x);
                hi[n].x[j]=a.hi;lo[n].x[j]=a.lo;
            }
        }
        #pragma unroll
        for(int col=0;col<D/8;col++){
            float main[4]={},corr[4]={};
            #pragma unroll
            for(int n=0;n<N/8;n++){
                BRegs bh,bl;
                #pragma unroll
                for(int j=0;j<2;j++){
                    Split b=split(v[off(n*8+j*4+(lane&3),col*8+lane/4)]);
                    bh.x[j]=b.hi;bl.x[j]=b.lo;
                }
                product(main,hi[n],bh);
                product(corr,lo[n],bh);
                product(corr,hi[n],bl);
            }
            #pragma unroll
            for(int j=0;j<4;j++)out.x[col][j]+=main[j]+corr[j];
        }
    }
};

// SIMT uses the same lane layout. Accumulate in double for tight FP32 cases.
template<class T,int D,int N,class Real,bool Cache=false>
struct SimtTile {
    using F=Real;
    static constexpr int pitch=D+1;
    const T* q;
    int valid;
    __device__ void load(const T* a,int rows){q=a;valid=rows;}
    __device__ void cache_query(T* sm,const T* a,int rows){
        for(int i=threadIdx.x&31;i<16*D;i+=32){
            int r=i/D,c=i%D;
            sm[r*D+(c^r)]=r<rows?a[i]:T(0);
        }
        q=sm;valid=16;
    }
    __device__ F query(int r,int k) const {
        if constexpr(Cache)return F(q[r*D+(k^r)]);
        else return r<valid?F(q[r*D+k]):0;
    }
    __device__ static void stage(T* sm,const T* src,int rows){
        for(int i=threadIdx.x;i<N*D;i+=blockDim.x)
            sm[i+i/D]=i/D<rows?src[i]:T(0.0f);
    }
    __device__ static void ready(){__syncthreads();}
    __device__ void abt(Acc<F,N>& s,const T* b) const {
        int lane=threadIdx.x&31;
        #pragma unroll 4
        for(int k=0;k<D;k++){
            F a0=query(lane/4,k);
            F a1=query(lane/4+8,k);
            #pragma unroll
            for(int n=0;n<N/8;n++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    F x=F(b[(8*n+2*(lane&3)+j)*pitch+k]);
                    s.x[n][j]=madd(a0,x,s.x[n][j]);
                    s.x[n][j+2]=madd(a1,x,s.x[n][j+2]);
                }
            }
        }
    }
    __device__ static void ab(Acc<F,D>& o,const Acc<F,N>& p,const T* v){
        int lane=threadIdx.x&31;
        #pragma unroll
        for(int n=0;n<N/8;n++){
            #pragma unroll
            for(int k=0;k<8;k++){
                F p0=__shfl_sync(0xffffffff,p.x[n][k&1],k/2,4);
                F p1=__shfl_sync(0xffffffff,p.x[n][2+(k&1)],k/2,4);
                #pragma unroll
                for(int j=0;j<D/8;j++){
                    #pragma unroll
                    for(int z=0;z<2;z++){
                        F x=F(v[(8*n+k)*pitch+8*j+2*(lane&3)+z]);
                        o.x[j][z]=madd(p0,x,o.x[j][z]);
                        o.x[j][z+2]=madd(p1,x,o.x[j][z+2]);
                    }
                }
            }
        }
    }
};
} // namespace ppg::tile
