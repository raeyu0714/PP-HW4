// W3 FP32 SIMT and W6-W9 shape-specific candidates.
// No case ID, fixed input values, or reuse of cached input across calls.
namespace v4_shape {
template<int BM,int BN,int TM,int TN,bool TA,bool TB,pp_dtype_t DT>
__global__ void simt_fp32(pp_gemm_desc d,const void* A,const void* B,void* C){
    constexpr int BK=16,TX=BN/TN,TY=BM/TM,NT=TX*TY;
    __shared__ float As[BK][BM+1],Bs[BK][BN];
    int t=threadIdx.x,tx=t%TX,ty=t/TX;
    int row=blockIdx.y*BM,col=blockIdx.x*BN,b=blockIdx.z;
    float acc[TM][TN]={};
    for(int k0=0;k0<d.K;k0+=BK){
        // A=N contiguous K vectors, A=T contiguous rows.
        if constexpr(DT==PP_FP32&&!TA){
            for(int v=t;v<BM*BK/4;v+=NT){
                int r=v/(BK/4),k=(v%(BK/4))*4;
                int64_t off=int64_t(b)*d.strideA+int64_t(row+r)*d.lda+k0+k;
                const float* src=static_cast<const float*>(A);
                if(row+r<d.M&&k0+k+4<=d.K&&
                   ((reinterpret_cast<uintptr_t>(src)+off*4)&15)==0){
                    float4 x=*reinterpret_cast<const float4*>(src+off);
                    As[k][r]=x.x;As[k+1][r]=x.y;As[k+2][r]=x.z;As[k+3][r]=x.w;
                }else{
                    #pragma unroll
                    for(int j=0;j<4;j++)As[k+j][r]=(row+r<d.M&&k0+k+j<d.K)?src[off+j]:0;
                }
            }
        }else{
            for(int x=t;x<BM*BK;x+=NT){
                int r=TA?x%BM:x/BK,k=TA?x/BM:x%BK;
                int64_t off=int64_t(b)*d.strideA+(TA?int64_t(k0+k)*d.lda+row+r:int64_t(row+r)*d.lda+k0+k);
                As[k][r]=(row+r<d.M&&k0+k<d.K)?float(ppg::read<DT>(A,off)):0;
            }
        }
        // Interleave output columns to remove strided shared reads for fixed c.
        if constexpr(DT==PP_FP32&&!TB){
            for(int v=t;v<BK*BN/4;v+=NT){
                int k=v/(BN/4),c=(v%(BN/4))*4;
                int64_t off=int64_t(b)*d.strideB+int64_t(k0+k)*d.ldb+col+c;
                const float* src=static_cast<const float*>(B);
                float x[4];
                if(k0+k<d.K&&col+c+4<=d.N&&
                   ((reinterpret_cast<uintptr_t>(src)+off*4)&15)==0){
                    float4 a=*reinterpret_cast<const float4*>(src+off);
                    x[0]=a.x;x[1]=a.y;x[2]=a.z;x[3]=a.w;
                }else{
                    #pragma unroll
                    for(int j=0;j<4;j++)x[j]=(k0+k<d.K&&col+c+j<d.N)?src[off+j]:0;
                }
                #pragma unroll
                for(int j=0;j<4;j++)Bs[k][((c+j)%TN)*TX+(c+j)/TN]=x[j];
            }
        }else{
            for(int x=t;x<BK*BN;x+=NT){
                int k=TB?x%BK:x/BN,c=TB?x/BK:x%BN;
                int64_t off=int64_t(b)*d.strideB+(TB?int64_t(col+c)*d.ldb+k0+k:int64_t(k0+k)*d.ldb+col+c);
                Bs[k][(c%TN)*TX+c/TN]=(k0+k<d.K&&col+c<d.N)?float(ppg::read<DT>(B,off)):0;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<BK;k++){
            float a[TM],z[TN];
            #pragma unroll
            for(int i=0;i<TM;i++)a[i]=As[k][ty*TM+i];
            #pragma unroll
            for(int j=0;j<TN;j++)z[j]=Bs[k][j*TX+tx];
            #pragma unroll
            for(int i=0;i<TM;i++)for(int j=0;j<TN;j++)acc[i][j]=fmaf(a[i],z[j],acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<TM;i++)for(int j=0;j<TN;j++){
        int r=row+ty*TM+i,c=col+tx*TN+j;
        if(r<d.M&&c<d.N)ppg::finish(d,C,b,r,c,acc[i][j]);
    }
}
template<int BM,int BN,int TM,int TN,pp_dtype_t DT>
void launch_simt_layout(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    dim3 grid(divup(d.N,BN),divup(d.M,BM),d.batch);constexpr int nt=(BM/TM)*(BN/TN);
    if(d.opA==PP_OP_N){
        if(d.opB==PP_OP_N)simt_fp32<BM,BN,TM,TN,false,false,DT><<<grid,nt,0,st>>>(d,A,B,C);
        else simt_fp32<BM,BN,TM,TN,false,true,DT><<<grid,nt,0,st>>>(d,A,B,C);
    }else{
        if(d.opB==PP_OP_N)simt_fp32<BM,BN,TM,TN,true,false,DT><<<grid,nt,0,st>>>(d,A,B,C);
        else simt_fp32<BM,BN,TM,TN,true,true,DT><<<grid,nt,0,st>>>(d,A,B,C);
    }
}
template<int BM,int BN,int TM,int TN>
bool fp32(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if(d.typeAB==PP_FP32){
        log_path(label);launch_simt_layout<BM,BN,TM,TN,PP_FP32>(d,A,B,C,st);return true;
    }
    if(d.typeAB==PP_FP64&&range_ok<float>(d,A,B,st,1e-7)){
        log_path(label);launch_simt_layout<BM,BN,TM,TN,PP_FP64>(d,A,B,C,st);return true;
    }
    return false;
}

// W6: contiguous-K FP32 GEMV. One warp per output, vectorized
// A/B reads, FP64 reduction. Guard unusual physical strides and tails.
__global__ void gemv32(pp_gemm_desc d,const float* A,const float* B,void* C){
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    int i=blockIdx.x*4+w,b=blockIdx.z;
    if(i>=d.M)return;
    const float* a=A+int64_t(b)*d.strideA+int64_t(i)*d.lda;
    const float* v=B+int64_t(b)*d.strideB;
    double acc=0;
    if(((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(v))&15)==0){
        for(int k=lane*4;k<d.K;k+=128){
            if(k+4<=d.K){
                float4 x=*reinterpret_cast<const float4*>(a+k),y=*reinterpret_cast<const float4*>(v+k);
                acc=fma(double(x.x),double(y.x),acc);acc=fma(double(x.y),double(y.y),acc);
                acc=fma(double(x.z),double(y.z),acc);acc=fma(double(x.w),double(y.w),acc);
            }else for(int j=k;j<d.K;j++)acc=fma(double(a[j]),double(v[j]),acc);
        }
    }else for(int k=lane;k<d.K;k+=32)acc=fma(double(a[k]),double(v[k]),acc);
    acc=ppg::warp_sum(acc);
    if(lane==0)ppg::finish(d,C,b,i,0,acc);
}
bool gemv(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP32||d.N!=1||d.opA!=PP_OP_N||
       (d.opB==PP_OP_N&&d.ldb!=1))return false;
    log_path("v4_gemv_vec");
    gemv32<<<dim3(divup(d.M,4),1,d.batch),128,0,st>>>(d,static_cast<const float*>(A),static_cast<const float*>(B),C);
    return true;
}

// W8: isolate partition count without changing the successful V2 kernel.
bool longk(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,int requested){
    if(d.typeAB!=PP_FP32||!workspace)return false;
    int64_t count=int64_t(d.batch)*d.M*d.N;
    if(count<=0)return false;
    int64_t cap=WORKSPACE/sizeof(double)/count;
    int split=int(std::min<int64_t>({requested,cap,65535/d.batch,d.K}));
    if(split<2)return false;
    log_path("v4_longk_split",split);
    v2::simt_split_tiles<float><<<dim3(divup(d.N,32),divup(d.M,32),d.batch*split),dim3(16,16),0,st>>>
        (d,A,B,C,workspace,split);
    split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);
    return true;
}

// W9: one independent WMMA 16x16 output per warp, four per CTA;
// independent shared regions and warp sync instead of CTA barriers.
// No packing/allocation. Support arbitrary logical layout and batch.
template<class T>
__global__ void batched_warp(pp_gemm_desc d,const void* A,const void* B,void* C){
    namespace w=nvcuda::wmma;
    __shared__ __align__(32) T As[4][16][16],Bs[4][16][16];
    __shared__ __align__(32) float out[4][16][16];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int nt=(d.N+15)/16,mt=(d.M+15)/16;
    int64_t tile=int64_t(blockIdx.x)*4+warp,total=int64_t(nt)*mt*d.batch;
    if(tile>=total)return;
    int b=tile/(int64_t(nt)*mt),row=int(tile/nt%mt)*16,col=int(tile%nt)*16;
    ppg::FragC acc;ppg::clear(acc);
    for(int k0=0;k0<d.K;k0+=16){
        for(int x=lane;x<256;x+=32){
            int r=x/16,k=x%16;
            As[warp][r][k]=(row+r<d.M&&k0+k<d.K)?v2::native_value<T>(A,d.typeAB,ppg::ai(d,b,row+r,k0+k)):ppg::quantize<T>(0);
            Bs[warp][r][k]=(col+r<d.N&&k0+k<d.K)?v2::native_value<T>(B,d.typeAB,ppg::bi(d,b,k0+k,col+r)):ppg::quantize<T>(0);
        }
        __syncwarp();
        ppg::FragA<T> af;v2::BFrag<T> bf;
        w::load_matrix_sync(af,&As[warp][0][0],16);
        w::load_matrix_sync(bf,&Bs[warp][0][0],16);
        w::mma_sync(acc,af,bf,acc);
        __syncwarp();
    }
    w::store_matrix_sync(&out[warp][0][0],acc,16,w::mem_row_major);
    __syncwarp();
    for(int x=lane;x<256;x+=32){
        int r=x/16,c=x%16;
        if(row+r<d.M&&col+c<d.N)ppg::finish(d,C,b,row+r,col+c,out[warp][r][c]);
    }
}
bool batch(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)return false;
    int64_t tiles=int64_t(divup(d.M,16))*divup(d.N,16)*d.batch;
    if((tiles+3)/4>2147483647ll)return false;
    log_path("v4_batch_warp");
    if(d.typeAB==PP_FP16)batched_warp<__half><<<unsigned((tiles+3)/4),128,0,st>>>(d,A,B,C);
    else batched_warp<__nv_bfloat16><<<unsigned((tiles+3)/4),128,0,st>>>(d,A,B,C);
    return true;
}
} // namespace v4_shape
