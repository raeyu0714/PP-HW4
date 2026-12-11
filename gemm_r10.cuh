// R10: experimental two-stage TMA pipelines; same guarded numerical models.
namespace r10 {
template<int BM,int BN>
__device__ __forceinline__ r8::Bar::arrival_token issue_pair(r8::Bar& bar,
    unsigned char* a,unsigned char* b,const CUtensorMap* ma,const CUtensorMap* mb,
    int k,int ra,int rb,int stepA,int stepB,bool digits){
    if(threadIdx.x==0){
        auto h=cuda::device::barrier_native_handle(bar);
        #pragma unroll
        for(int p=0;p<2;p++){
            int32_t ca[2]={k+(digits?0:p*64),ra+(digits?p*stepA:0)};
            int32_t cb[2]={k+(digits?0:p*64),rb+(digits?p*stepB:0)};
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,a+p*BM*64,ma,ca,h);
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,b+p*BN*64,mb,cb,h);
        }
        return cuda::device::barrier_arrive_tx(bar,1,2*(BM+BN)*64);
    }
    return bar.arrive();
}

__global__ void crt_pipe(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                    const __grid_constant__ CUtensorMap mb,int kp,int row0,int rows,int* raw){
    constexpr int BM=128,BN=64,AS=BM*64,BS=BN*64;
    extern __shared__ __align__(512) unsigned char smem[];
    auto* As=reinterpret_cast<unsigned char (*)[2][AS]>(smem);
    auto* Bs=reinterpret_cast<unsigned char (*)[2][BS]>(smem+4*AS);
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[2];
    if(threadIdx.x==0){init(&bars[0],blockDim.x);init(&bars[1],blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*32,wc=w%2*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,mod=blockIdx.z;
    int ar=wr+(lane&15),ak=(lane>>4)*16,br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int ra=row+mod*d.M,rb=col+mod*d.N,acc[2][4][4]={};
    auto first=issue_pair<BM,BN>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,ra,rb,0,0,false);
    bars[0].wait(std::move(first));__syncthreads();
    for(int k=0;k<kp;k+=128){
        int buf=(k/128)&1,next=buf^1;
        Bar::arrival_token token;
        if(k+128<kp)token=issue_pair<BM,BN>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+128,ra,rb,0,0,false);
        #pragma unroll
        for(int p=0;p<2;p++){
            #pragma unroll
            for(int kk=0;kk<2;kk++){
                auto a0=r6::frag_a(r8::addr<true>(sa+(2*buf+p)*AS,ar,kk*32+ak));
                auto a1=r6::frag_a(r8::addr<true>(sa+(2*buf+p)*AS,ar+16,kk*32+ak));
                #pragma unroll
                for(int n=0;n<2;n++){
                    auto b=r6::frag_a(r8::addr<true>(sb+(2*buf+p)*BS,br+16*n,kk*32+bk));
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                    v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                }
            }
        }
        if(k+128<kp)bars[next].wait(std::move(token));
        __syncthreads();
    }
    if(threadIdx.x==0){bars[0].~Bar();bars[1].~Bar();}
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        raw[(int64_t(mod)*rows+i)*d.N+j]=acc[a][n][z];
    }
}

template<bool FAST64=false>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||d.batch!=1||d.M%128||d.N%64||
       d.K<64||d.K>65536||!std::isfinite(d.tol)||
       (d.tol<1e-13||d.tol>=.001||(d.typeC==PP_FP32&&d.tol<1e-5))||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    constexpr int BK=128;
    int kp=divup(d.K,BK)*BK;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st);
    if(!scales.get(es)||!info.get(16))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);int host[4]={0,1,0,0};
    if(cudaMemsetAsync(dev,0,16,st)!=cudaSuccess)return false;
    r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,d.tol/8);
    r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,d.tol/8);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,16,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};if(!r3::choose_plan(d.K,q,plan))return false;
    if constexpr(FAST64){if(plan.n>8)return false;}
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,rb=size_t(plan.n)*d.N*4;
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/128*128;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+size_t(rows)*rb;
    if(!r5::reserve(total,st))return false;
    auto* a=static_cast<signed char*>(r5::arena);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    CUtensorMap ma{},mb{};
    if(!r8::map2d<true>(ma,a,kp,uint64_t(plan.n)*d.M,kp,128)||
       !r8::map2d<true>(mb,b,kp,uint64_t(plan.n)*d.N,kp,64))return false;
    // 48 KiB operand storage plus static barriers needs explicit opt-in.
    constexpr int SHMEM=4*(128+64)*64;
    if(cudaFuncSetAttribute(crt_pipe,cudaFuncAttributeMaxDynamicSharedMemorySize,SHMEM)!=cudaSuccess){cudaGetLastError();return false;}
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r10 q=%d moduli=%d slab_rows=%d bk=128 stages=2 fast64=%d\n",q,plan.n,rows,int(FAST64));
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        crt_pipe<<<dim3(d.N/64,n/128,plan.n),256,SHMEM,st>>>(d,ma,mb,kp,r,n,partial);
        int64_t count=int64_t(n)*d.N;
        if constexpr(FAST64) r9::reconstruct64<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
        else r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}


template<int SEG,bool BALANCED>
__global__ void mixed_pipe(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                          const __grid_constant__ CUtensorMap mb,void* C,const int* ea,const int* eb){
    constexpr int BM=BALANCED?64:128,BN=BALANCED?64:32,WA=BALANCED?1:2,WN=BALANCED?4:2,AS=BM*64,BS=BN*64;
    __shared__ __align__(512) unsigned char As[2][2][AS],Bs[2][2][BS];
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[2];
    if(threadIdx.x==0){init(&bars[0],blockDim.x);init(&bars[1],blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*(16*WA),wc=w%2*(8*WN);
    int row=blockIdx.y*BM,col=blockIdx.x*BN,ar=wr+(lane&15),ak=(lane>>4)*16;
    int br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    float hi[WA][WN][4]={},cross[WA][WN][4]={},sum[WA][WN][4]={},comp[WA][WN][4]={};
    auto first=issue_pair<BM,BN>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,row,col,d.M,d.N,true);
    bars[0].wait(std::move(first));__syncthreads();
    for(int k=0;k<d.K*2;k+=64){
        int buf=(k/64)&1,next=buf^1;
        Bar::arrival_token token;
        if(k+64<d.K*2)token=issue_pair<BM,BN>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+64,row,col,d.M,d.N,true);
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            v3::ARegs ah[WA],al[WA];
            #pragma unroll
            for(int a=0;a<WA;a++){
                ah[a]=r6::frag_a(r8::addr<true>(sa+2*buf*AS,ar+16*a,kk*32+ak));
                al[a]=r6::frag_a(r8::addr<true>(sa+(2*buf+1)*AS,ar+16*a,kk*32+ak));
            }
            #pragma unroll
            for(int n=0;n<WN/2;n++){
                auto bh=r6::frag_a(r8::addr<true>(sb+2*buf*BS,br+16*n,kk*32+bk));
                auto bl=r6::frag_a(r8::addr<true>(sb+(2*buf+1)*BS,br+16*n,kk*32+bk));
                v3::BRegs b[2]={{{bh.x[0],bh.x[1]}},{{bh.x[2],bh.x[3]}}};
                v3::BRegs l[2]={{{bl.x[0],bl.x[1]}},{{bl.x[2],bl.x[3]}}};
                #pragma unroll
                for(int a=0;a<WA;a++)for(int j=0;j<2;j++){
                    v3::mma_f<false>(hi[a][2*n+j],ah[a],b[j]);
                    v3::mma_f<false>(cross[a][2*n+j],ah[a],l[j]);
                    v3::mma_f<false>(cross[a][2*n+j],al[a],b[j]);
                }
            }
        }
        if((k+64)%(SEG*2)==0||k+64==d.K*2){
            #pragma unroll
            for(int a=0;a<WA;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z++){
                {
                    float v=fmaf(cross[a][n][z],0x1p-10f,hi[a][n][z]);
                    float y=__fsub_rn(v,comp[a][n][z]);
                    float t=__fadd_rn(sum[a][n][z],y);
                    comp[a][n][z]=__fsub_rn(__fsub_rn(t,sum[a][n][z]),y);sum[a][n][z]=t;
                }
                hi[a][n][z]=0;cross[a][n][z]=0;
            }
        }
        if(k+64<d.K*2)bars[next].wait(std::move(token));
        __syncthreads();
    }
    if(threadIdx.x==0){bars[0].~Bar();bars[1].~Bar();}
    #pragma unroll
    for(int a=0;a<WA;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z++){
        int i=row+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        ppg::finish(d,C,0,i,j,scalbn(double(sum[a][n][z]),ea[i]+eb[j]));
    }
}

template<int SEG,bool BALANCED>
bool mixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    constexpr int BM=BALANCED?64:128,BN=BALANCED?64:32;
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%BM||d.N%BN||d.K%32||
       d.K<64||d.K>16384||!std::isfinite(d.tol)||d.tol<1e-5||d.tol>=.001||
       (d.typeC!=PP_FP32&&d.typeC!=PP_FP64)||!std::isfinite(d.alpha)||!std::isfinite(d.beta)||
       2.0*d.M*d.N*d.K<2e8)return false;
    double eps=std::min(1e-6,d.tol/32),u=0x1p-24;
    double r=0x1p-11+sqrt(double(d.K))*0x1p-24+eps;
    double g=SEG*u/(1-SEG*u),g2=2*SEG*u/(1-2*SEG*u);
    // Conservative arithmetic-model margin, not a proof of all tensor/epilogue behaviors.
    if(2*eps+eps*eps+r*r+2*g*(1+r)*(1+r)+4*g2*r*(1+r)+5e-7>=d.tol)return false;
    size_t ra=d.M,rb=d.N,pa=r5::align256(ra*d.K*4),pb=r5::align256(rb*d.K*4),es=r5::align256((ra+rb)*4);
    if(pa+pb+es+256>v2::MAX_TEMP||!r5::reserve(pa+pb+es+256,st))return false;
    auto* a=static_cast<__half*>(r5::arena);auto* b=reinterpret_cast<__half*>(reinterpret_cast<char*>(a)+pa);
    auto* ea=reinterpret_cast<int*>(reinterpret_cast<char*>(b)+pb);auto* eb=ea+d.M;
    int* flag=reinterpret_cast<int*>(reinterpret_cast<char*>(ea)+es);int host=1;
    CUtensorMap ma{},mb{};
    if(!r8::map2d<true>(ma,a,uint64_t(d.K)*2,2ull*d.M,uint64_t(d.K)*2,BM)||
       !r8::map2d<true>(mb,b,uint64_t(d.K)*2,2ull*d.N,uint64_t(d.K)*2,BN))return false;
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return false;
    r1_a2::pack_fast<2><<<d.M,256,0,st>>>(d,A,a,ea,flag,true,eps);
    r1_a2::pack_fast<2><<<d.N,256,0,st>>>(d,B,b,eb,flag,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(label);
    mixed_pipe<SEG,BALANCED><<<dim3(d.N/BN,d.M/BM),256,0,st>>>(d,ma,mb,C,ea,eb);
    return true;
}

bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.M<=0||d.N<=0||d.K<=0)return false;
    if(same(mode,"r10_crt_pipe"))return crt<false>(d,A,B,C,st,mode);
    if(same(mode,"r10_crt_fast64"))return crt<true>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_pipe"))return mixed<64,false>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_balanced"))return mixed<64,true>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_seg128"))return mixed<128,true>(d,A,B,C,st,mode);
    return false;
}
} // namespace r10
