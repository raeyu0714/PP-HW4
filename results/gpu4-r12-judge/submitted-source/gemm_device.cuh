#pragma once
#include "pp_gemm.h"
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
