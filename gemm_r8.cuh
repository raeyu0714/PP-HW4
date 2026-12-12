// R8 TMA experiments. The R7 keep policy is retained separately.
namespace r8 {
using Bar=cuda::barrier<cuda::thread_scope_block>;

// Runtime driver entry point, so the original course link command stays unchanged.
// Tensor map metadata only; all packing and numerical work is on the GPU.
template<bool SW,int Bytes=64>
bool map2d(CUtensorMap& map,const void* ptr,uint64_t width,uint64_t height,uint64_t stride,int rows){
    if(!ptr||width<Bytes||!height||stride<width||(stride&15)||
       (reinterpret_cast<uintptr_t>(ptr)&(SW?127:15)))return false;
    void* entry=nullptr;cudaDriverEntryPointQueryResult status{};
    if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&status)!=cudaSuccess||
       status!=cudaDriverEntryPointSuccess||!entry){cudaGetLastError();return false;}
    uint64_t dims[2]={width,height},strides[1]={stride};uint32_t box[2]={Bytes,uint32_t(rows)},elem[2]={1,1};
    auto fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    CUresult rc=fn(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<void*>(ptr),dims,strides,box,elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,SW?(Bytes==128?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B):CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(rc!=CUDA_SUCCESS&&trace)std::fprintf(stderr,"R8_MAP_REJECT code=%d\n",int(rc));
    return rc==CUDA_SUCCESS;
}
template<bool SW>
__device__ __forceinline__ unsigned addr(unsigned base,int r,int byte){
    // PTX SW64: XOR 16-byte chunk with physical 128-byte line index mod 4.
    // Each logical row is 64 bytes, hence two rows share one XOR phase.
    int chunk=byte/16;if constexpr(SW)chunk^=((base+r*64)>>7)&3;
    return base+r*64+chunk*16+(byte&15);
}
template<int BM,int BN,int Bytes=64>
__device__ __forceinline__ Bar::arrival_token issue(Bar& bar,void* a,void* b,
        const CUtensorMap* ma,const CUtensorMap* mb,int k,int ra,int rb){
    if(threadIdx.x==0){
        int32_t ca[2]={k,ra},cb[2]={k,rb};
        auto handle=cuda::device::barrier_native_handle(bar);
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,a,ma,ca,handle);
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,b,mb,cb,handle);
        return cuda::device::barrier_arrive_tx(bar,1,(BM+BN)*Bytes);
    }
    return bar.arrive();
}
// Same 128x64 output tile and 32x32 warp tile as R6 X4.
// 64-byte K stage: 64 INT8 elements or 32 FP16/BF16 elements.
// S=1 synchronous control; S=2 overlaps the next TMA with current MMA.
template<int KIND,bool SW,int S,int SEG=0>
__global__ void tma_tiles(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
        const __grid_constant__ CUtensorMap mb,int kbytes,int row0,int rows,
        int* raw,void* C,const int* ea,const int* eb){
    constexpr int BM=128,BN=64,AS=BM*64,BS=BN*64;
    constexpr bool INTEGER=KIND==0;
    using Acc=typename std::conditional<INTEGER,int,float>::type;
    __shared__ __align__(512) unsigned char As[S][AS],Bs[S][BS];
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[S];
    if(threadIdx.x==0){
        for(int j=0;j<S;j++)init(&bars[j],blockDim.x);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=(w/2)*32,wc=(w%2)*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,mod=blockIdx.z;
    int ar=wr+(lane&15),ak=(lane>>4)*16;
    int br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    Acc acc[2][4][4]={};
    double sum[SEG?2:1][SEG?4:1][SEG?4:1]={};
    int ra=row+(INTEGER?mod*d.M:0),rb=col+(INTEGER?mod*d.N:0);
    auto first=issue<BM,BN>(bars[0],As[0],Bs[0],&ma,&mb,0,ra,rb);
    bars[0].wait(std::move(first));
    __syncthreads();
    for(int k=0;k<kbytes;k+=64){
        int buf=(k/64)%S,next=(buf+1)%S;
        Bar::arrival_token token;
        if constexpr(S==2){
            if(k+64<kbytes)token=issue<BM,BN>(bars[next],As[next],Bs[next],&ma,&mb,k+64,ra,rb);
        }
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a0=r6::frag_a(addr<SW>(sa+buf*AS,ar,kk*32+ak));
            auto a1=r6::frag_a(addr<SW>(sa+buf*AS,ar+16,kk*32+ak));
            #pragma unroll
            for(int n=0;n<2;n++){
                auto b=r6::frag_a(addr<SW>(sb+buf*BS,br+n*16,kk*32+bk));
                v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                if constexpr(INTEGER){
                    v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                    v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                }else{
                    v3::mma_f<KIND==2>(acc[0][2*n],a0,b0);v3::mma_f<KIND==2>(acc[1][2*n],a1,b0);
                    v3::mma_f<KIND==2>(acc[0][2*n+1],a0,b1);v3::mma_f<KIND==2>(acc[1][2*n+1],a1,b1);
                }
            }
        }
        if constexpr(SEG>0){
            if((k+64)%(SEG*2)==0||k+64==kbytes){
                #pragma unroll
                for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
                    sum[a][n][z]+=double(acc[a][n][z]);acc[a][n][z]=0;
                }
            }
        }
        if constexpr(S==1){
            __syncthreads(); // all old reads done before overwriting the slot
            if(k+64<kbytes)token=issue<BM,BN>(bars[0],As[0],Bs[0],&ma,&mb,k+64,ra,rb);
        }
        if(k+64<kbytes)bars[next].wait(std::move(token));
        __syncthreads(); // copy complete and all current consumers finished
    }
    if(threadIdx.x==0)for(int j=0;j<S;j++)bars[j].~Bar();
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        if constexpr(INTEGER)raw[(int64_t(mod)*rows+i)*d.N+j]=acc[a][n][z];
        else{
            double x;if constexpr(SEG>0)x=sum[a][n][z];else x=double(acc[a][n][z]);
            if(ea)x=scalbn(x,ea[row0+i]+eb[j]);
            ppg::finish(d,C,0,row0+i,j,x);
        }
    }
}
template<bool SW,int S,bool MEDIUM=false>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&(!MEDIUM||d.typeAB!=PP_FP32))||
       (d.typeC!=PP_FP64&&(!MEDIUM||d.typeC!=PP_FP32))||d.batch!=1||d.M%128||d.N%64||
       d.K<64||d.K>65536||!std::isfinite(d.tol)||
       (MEDIUM?(d.tol<1e-5||d.tol>=.001):(d.tol<1e-13||d.tol>=1e-5))||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    int kp=divup(d.K,64)*64;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st);
    if(!scales.get(es)||!info.get(8))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);int host[2]={0,1};
    if(cudaMemsetAsync(dev,0,8,st)!=cudaSuccess)return false;
    r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,d.tol/8);
    r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,d.tol/8);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,8,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};if(!r3::choose_plan(d.K,q,plan))return false;
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,rb=size_t(plan.n)*d.N*4;
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/128*128;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+size_t(rows)*rb;
    if(!r5::reserve(total,st))return false;
    auto* a=static_cast<signed char*>(r5::arena);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    CUtensorMap ma{},mb{};
    if(!map2d<SW>(ma,a,kp,uint64_t(plan.n)*d.M,kp,128)||
       !map2d<SW>(mb,b,kp,uint64_t(plan.n)*d.N,kp,64))return false;
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r8 q=%d moduli=%d slab_rows=%d swizzle=%d stages=%d\n",q,plan.n,rows,int(SW),S);
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        tma_tiles<0,SW,S><<<dim3(d.N/64,n/128,plan.n),256,0,st>>>(d,ma,mb,kp,r,n,partial,nullptr,nullptr,nullptr);
        int64_t count=int64_t(n)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}
template<bool SW>
bool native(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.batch!=1||d.M%128||d.N%64||
       d.K%32||d.K<32||d.tol<.005)return false;
    v3::Native p(st);if(!p.prepare(d,A,B,st))return false;
    CUtensorMap ma{},mb{};
    if(!map2d<SW>(ma,p.a,uint64_t(d.K)*2,d.M,uint64_t(p.lda)*2,128)||
       !map2d<SW>(mb,p.b,uint64_t(d.K)*2,d.N,uint64_t(p.ldb)*2,64))return false;
    log_path(label);dim3 grid(d.N/64,d.M/128);
    if(d.typeAB==PP_FP16)tma_tiles<1,SW,2><<<grid,256,0,st>>>(d,ma,mb,d.K*2,0,d.M,nullptr,C,nullptr,nullptr);
    else tma_tiles<2,SW,2><<<grid,256,0,st>>>(d,ma,mb,d.K*2,0,d.M,nullptr,C,nullptr,nullptr);
    return true;
}
// Single FP16 product for A2, instead of multiple FP8/INT8 residual products.
// Use actual per-vector quantization guard and bounded FP32 segment sums.
template<int SEG,bool SW=true>
bool scaled(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%128||d.N%64||
       d.K%32||d.K<32||d.K>16384||!std::isfinite(d.tol)||d.tol<1e-5||d.tol>=.1||
       (d.typeC!=PP_FP32&&d.typeC!=PP_FP64)||!std::isfinite(d.alpha)||!std::isfinite(d.beta)||
       2.0*d.M*d.N*d.K<2e8)return false;
    double ku=(SEG?SEG:d.K)*0x1p-24,gamma=ku/(1-ku);
    double eps=std::min(.0005,d.tol*.34);
    if(2*eps+eps*eps+4*gamma+2e-7>=d.tol)return false;
    size_t ra=d.M,rb=d.N;
    if(ra+rb>v2::MAX_TEMP/(size_t(d.K)*2+sizeof(int)))return false;
    v2::Packed p(st);if(!p.a.get(ra*d.K*2)||!p.b.get(rb*d.K*2)||!p.scales.get((ra+rb)*4)||!p.flag.get(4))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;int* f=static_cast<int*>(p.flag.p);int host=3;
    if(cudaMemsetAsync(f,0,4,st)!=cudaSuccess)return false;
    r2_a2::pack_dual_guard<1><<<d.M,256,0,st>>>(d,A,static_cast<__half*>(p.a.p),p.ea,f,true,eps,eps);
    r2_a2::pack_dual_guard<1><<<d.N,256,0,st>>>(d,B,static_cast<__half*>(p.b.p),p.eb,f,false,eps,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,f,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    CUtensorMap ma{},mb{};
    if(!map2d<SW>(ma,p.a.p,uint64_t(d.K)*2,d.M,uint64_t(d.K)*2,128)||
       !map2d<SW>(mb,p.b.p,uint64_t(d.K)*2,d.N,uint64_t(d.K)*2,64))return false;
    log_path(label);
    tma_tiles<1,SW,2,SEG><<<dim3(d.N/64,d.M/128),256,0,st>>>(d,ma,mb,d.K*2,0,d.M,nullptr,C,p.ea,p.eb);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r81_sync_linear"))return crt<false,1>(d,A,B,C,st,"r81_sync_linear");
    if(same(mode,"r81_medium_linear"))return crt<false,2,true>(d,A,B,C,st,"r81_medium_linear");
    if(same(mode,"r81_scaled_full_linear"))return scaled<0,false>(d,A,B,C,st,"r81_scaled_full_linear");
    if(same(mode,"r81_scaled_seg_linear"))return scaled<256,false>(d,A,B,C,st,"r81_scaled_seg_linear");
    if(same(mode,"r8_tma_linear"))return crt<false,2>(d,A,B,C,st,"r8_tma_linear");
    if(same(mode,"r8_tma_sync"))return crt<true,1>(d,A,B,C,st,"r8_tma_sync");
    if(same(mode,"r8_tma_sw64"))return crt<true,2>(d,A,B,C,st,"r8_tma_sw64");
    if(same(mode,"r8_crt_medium"))return crt<true,2,true>(d,A,B,C,st,"r8_crt_medium");
    if(same(mode,"r8_native_linear"))return native<false>(d,A,B,C,st,"r8_native_linear");
    if(same(mode,"r8_native_sw64"))return native<true>(d,A,B,C,st,"r8_native_sw64");
    if(same(mode,"r8_scaled_full"))return scaled<0>(d,A,B,C,st,"r8_scaled_full");
    if(same(mode,"r8_scaled_seg256"))return scaled<256>(d,A,B,C,st,"r8_scaled_seg256");
    return false;
}
} // namespace r8
