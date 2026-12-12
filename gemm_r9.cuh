namespace r10 {
template<int SEG,bool Scaled=false> bool half128(pp_gemm_desc,const CUtensorMap&,const CUtensorMap&,void*,cudaStream_t,const int* =nullptr);
}
// R9: opt-in quantization, packing and CRT engine experiments.
namespace r9 {
template<int MOD>
__device__ __forceinline__ void add64(unsigned long long& x,int value,unsigned inv,r3::U128 coeff,unsigned long long m){
    int t=value%MOD;if(t<0)t+=MOD;
    unsigned c=(unsigned(t)*inv)%MOD;
    unsigned long long a=(static_cast<unsigned long long>(coeff.w[1])<<32)|coeff.w[0];
    // coeff=M/MOD, c<MOD => product <M. M<2^63 for n<=8.
    x+=a*c;if(x>=m)x-=m;
}
__global__ void reconstruct64(pp_gemm_desc d,const int* raw,void* C,const int* ea,const int* eb,r3::Plan p,int row0,int rows){
    unsigned long long m=(static_cast<unsigned long long>(p.modulus.w[1])<<32)|p.modulus.w[0];
    int64_t plane=int64_t(rows)*d.N;
    for(int64_t idx=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;idx<plane;idx+=int64_t(gridDim.x)*blockDim.x){
        unsigned long long x=0;
        if(p.n>0)add64<251>(x,raw[idx],p.inv[0],p.coeff[0],m);
        if(p.n>1)add64<241>(x,raw[plane+idx],p.inv[1],p.coeff[1],m);
        if(p.n>2)add64<239>(x,raw[2*plane+idx],p.inv[2],p.coeff[2],m);
        if(p.n>3)add64<233>(x,raw[3*plane+idx],p.inv[3],p.coeff[3],m);
        if(p.n>4)add64<229>(x,raw[4*plane+idx],p.inv[4],p.coeff[4],m);
        if(p.n>5)add64<227>(x,raw[5*plane+idx],p.inv[5],p.coeff[5],m);
        if(p.n>6)add64<223>(x,raw[6*plane+idx],p.inv[6],p.coeff[6],m);
        if(p.n>7)add64<211>(x,raw[7*plane+idx],p.inv[7],p.coeff[7],m);
        bool neg=x>m/2;
        int i=row0+int(idx/d.N),j=int(idx%d.N);
        double v=scalbn(double(neg?m-x:x),ea[i]+eb[j]-2*p.q);
        ppg::finish(d,C,0,i,j,neg?-v:v);
    }
}
// One barrier for two adjacent validated SW64 boxes. Single stage,
// effective BK128, same output mapping as R8; no new SW128 address formula.
__global__ void pairk(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                    const __grid_constant__ CUtensorMap mb,int kp,int row0,int rows,int* raw){
    constexpr int BM=128,BN=64,AS=BM*64,BS=BN*64;
    __shared__ __align__(512) unsigned char As[2][AS],Bs[2][BS];
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bar;
    if(threadIdx.x==0){init(&bar,blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*32,wc=w%2*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,mod=blockIdx.z;
    int ar=wr+(lane&15),ak=(lane>>4)*16,br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int ra=row+mod*d.M,rb=col+mod*d.N,acc[2][4][4]={};
    for(int k=0;k<kp;k+=128){
        Bar::arrival_token token;
        if(threadIdx.x==0){
            auto handle=cuda::device::barrier_native_handle(bar);
            #pragma unroll
            for(int p=0;p<2;p++){
                int32_t ca[2]={k+p*64,ra},cb[2]={k+p*64,rb};
                cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,As[p],&ma,ca,handle);
                cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,Bs[p],&mb,cb,handle);
            }
            token=cuda::device::barrier_arrive_tx(bar,1,2*(AS+BS));
        }else token=bar.arrive();
        bar.wait(std::move(token));__syncthreads();
        #pragma unroll
        for(int p=0;p<2;p++){
            #pragma unroll
            for(int kk=0;kk<2;kk++){
                auto a0=r6::frag_a(r8::addr<true>(sa+p*AS,ar,kk*32+ak));
                auto a1=r6::frag_a(r8::addr<true>(sa+p*AS,ar+16,kk*32+ak));
                #pragma unroll
                for(int n=0;n<2;n++){
                    auto b=r6::frag_a(r8::addr<true>(sb+p*BS,br+16*n,kk*32+bk));
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                    v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                }
            }
        }
        __syncthreads();
    }
    if(threadIdx.x==0)bar.~Bar();
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        raw[(int64_t(mod)*rows+i)*d.N+j]=acc[a][n][z];
    }
}
template<int POLICY,bool PAIRK,bool FAST64>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||d.batch!=1||d.M%128||d.N%64||
       d.K<64||d.K>65536||!std::isfinite(d.tol)||
       (d.tol<1e-13||d.tol>=.001||(d.typeC==PP_FP32&&d.tol<1e-5))||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    constexpr int BK=PAIRK?128:64;
    int kp=divup(d.K,BK)*BK;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st);
    if(!scales.get(es)||!info.get(16))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);int host[4]={0,1,0,0};
    if(cudaMemsetAsync(dev,0,16,st)!=cudaSuccess)return false;
    if constexpr(POLICY==2){
        int q0=std::max(8,int(std::ceil(-std::log2(d.tol)))-1);
        if(q0+6>52)return false;
        r5::analyze_exact<<<d.M,256,0,st>>>(d,A,ea,dev,true,q0,d.tol/4);
        r5::analyze_exact<<<d.N,256,0,st>>>(d,B,eb,dev,false,q0,d.tol/4);
    }else{
        double eps=POLICY==1?d.tol/4:d.tol/8;
        r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,eps);
        r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,eps);
    }
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,16,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};if constexpr(POLICY==2){if(!r5::norm_plan(q,host[2],host[3],d.K,plan))return false;}
    else if(!r3::choose_plan(d.K,q,plan))return false;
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
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r9 q=%d moduli=%d slab_rows=%d policy=%d pairk=%d fast64=%d\n",q,plan.n,rows,POLICY,int(PAIRK),int(FAST64));
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        if constexpr(PAIRK)pairk<<<dim3(d.N/64,n/128,plan.n),256,0,st>>>(d,ma,mb,kp,r,n,partial);
        else r8::tma_tiles<0,true,2><<<dim3(d.N/64,n/128,plan.n),256,0,st>>>(d,ma,mb,kp,r,n,partial,nullptr,nullptr,nullptr);
        int64_t count=int64_t(n)*d.N;
        if constexpr(FAST64) reconstruct64<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
        else r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}

// Fast direct half conversion. Tile both physical layouts coalescently,
// transpose through shared memory, write logical vectors in K order.
// Float norm statistics have small relative rounding error; reserve 2e-7
// for double->float conversion and 1% margin for sums. Reject extreme range.
template<bool FP64>
__global__ void pack_direct(pp_gemm_desc d,const void* src,__half* dst,float2* stats,int* bad,bool isA){
    constexpr int R=32,K=128;
    __shared__ float s[R][K+1];
    int t=threadIdx.x,nr=isA?d.M:d.N,r0=blockIdx.y*R,k0=blockIdx.x*K;
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N,fail=false;
    for(int x=t;x<R*K;x+=256){
        int r=cont?x/K:x%R,k=cont?x%K:x/R;
        double v=0;
        if(r0+r<nr&&k0+k<d.K){
            int64_t off=isA?ppg::ai(d,0,r0+r,k0+k):ppg::bi(d,0,k0+k,r0+r);
            if constexpr(FP64)v=static_cast<const double*>(src)[off];else v=static_cast<const float*>(src)[off];
        }
        if(!isfinite(v)||fabs(v)>65504.0||(v!=0&&fabs(v)<0x1p-50)){fail=true;v=0;}
        s[r][k]=float(v);
    }
    __syncthreads();
    int r=t/8,k=t%8;float norm=0,loss=0;
    #pragma unroll 4
    for(int j=k;j<K;j+=8){
        float v=s[r][j];__half h=__float2half_rn(v);float e=v-__half2float(h);
        norm=fmaf(v,v,norm);loss=fmaf(e,e,loss);
        if(r0+r<nr&&k0+j<d.K)dst[int64_t(r0+r)*d.K+k0+j]=h;
    }
    for(int step=4;step;step/=2){norm+=__shfl_down_sync(0xffffffff,norm,step,8);loss+=__shfl_down_sync(0xffffffff,loss,step,8);}
    if(k==0&&r0+r<nr)stats[int64_t(r0+r)*gridDim.x+blockIdx.x]=make_float2(norm,loss);
    if(fail)atomicOr(bad,1);
}
__global__ void check_direct(const float2* stats,int tiles,int nr,int* bad,double eps){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=nr)return;
    double n=0,e=0;
    for(int k=0;k<tiles;k++){auto s=stats[int64_t(r)*tiles+k];n+=double(s.x);e+=double(s.y);}
    double b=eps*.99-2e-7;
    if(b<=0||!isfinite(n)||!isfinite(e)||e>b*b*n)atomicOr(bad,1);
}
// FP32 frexp exponents lie in [-148,128]. Their sum always gives
// a normal double power of two. Keep scale loads out of the MMA kernel.
__global__ void restore_scale(float* c,const int* exps,int m,int ldc){
    int i=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    int64_t off=int64_t(i)*ldc+j;
    int e=exps[i]+exps[m+j];
    c[off]=float(double(c[off])*__hiloint2double((1023+e)<<20,0));
}
template<int SEG,bool DIRECT,bool Wide=false,bool Separate=false>
bool scaled(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%128||d.N%64||
        d.K%32||d.K<32||d.K>16384||!std::isfinite(d.tol)||d.tol<.001||d.tol>=.1||
        (d.typeC!=PP_FP32&&d.typeC!=PP_FP64)||!std::isfinite(d.alpha)||!std::isfinite(d.beta)||
        2.0*d.M*d.N*d.K<2e8)return false;
    double ku=(SEG?SEG:d.K)*0x1p-24,gamma=ku/(1-ku),eps=std::min(.0005,d.tol*.34);
    if(2*eps+eps*eps+4*gamma+2e-7>=d.tol)return false;
    size_t pa=r5::align256(size_t(d.M)*d.K*2),pb=r5::align256(size_t(d.N)*d.K*2);
    size_t es=r5::align256(size_t(d.M+d.N)*4),tiles=(d.K+127)/128;
    size_t statA=DIRECT?r5::align256(size_t(d.M)*tiles*sizeof(float2)):0;
    size_t statB=DIRECT?r5::align256(size_t(d.N)*tiles*sizeof(float2)):0;
    size_t total=pa+pb+es+256+statA+statB;
    if(total>v2::MAX_TEMP||!r5::reserve(total,st))return false;
    auto* a=static_cast<__half*>(r5::arena);auto* b=reinterpret_cast<__half*>(reinterpret_cast<char*>(a)+pa);
    auto* ea=reinterpret_cast<int*>(reinterpret_cast<char*>(b)+pb);auto* eb=ea+d.M;
    auto* flag=reinterpret_cast<int*>(reinterpret_cast<char*>(ea)+es);
    auto* sa=reinterpret_cast<float2*>(reinterpret_cast<char*>(flag)+256);
    auto* sb=reinterpret_cast<float2*>(reinterpret_cast<char*>(sa)+statA);
    CUtensorMap ma{},mb{};
    constexpr bool SW=Wide||SEG>0;
    constexpr int Bytes=Wide?128:64;
    if constexpr(Wide)if(d.N%128||d.K%64)return false;
    if(!r8::map2d<SW,Bytes>(ma,a,uint64_t(d.K)*2,d.M,uint64_t(d.K)*2,128)||
       !r8::map2d<SW,Bytes>(mb,b,uint64_t(d.K)*2,d.N,uint64_t(d.K)*2,Wide?128:64))return false;
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return false;
    if constexpr(DIRECT){
        dim3 ga(unsigned(tiles),divup(d.M,32)),gb(unsigned(tiles),divup(d.N,32));
        if(d.typeAB==PP_FP64){pack_direct<true><<<ga,256,0,st>>>(d,A,a,sa,flag,true);pack_direct<true><<<gb,256,0,st>>>(d,B,b,sb,flag,false);}
        else{pack_direct<false><<<ga,256,0,st>>>(d,A,a,sa,flag,true);pack_direct<false><<<gb,256,0,st>>>(d,B,b,sb,flag,false);}
        check_direct<<<divup(d.M,128),128,0,st>>>(sa,int(tiles),d.M,flag,eps);
        check_direct<<<divup(d.N,128),128,0,st>>>(sb,int(tiles),d.N,flag,eps);
    }else{
        r2_a2::pack_dual_guard<1><<<d.M,256,0,st>>>(d,A,a,ea,flag,true,eps,eps);
        r2_a2::pack_dual_guard<1><<<d.N,256,0,st>>>(d,B,b,eb,flag,false,eps,eps);
    }
    int host=1;
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    if constexpr(Separate){
        static_assert(Wide&&!DIRECT&&SEG==0);
        if(d.typeAB!=PP_FP32||d.typeC!=PP_FP32||d.alpha!=1||d.beta!=0||d.M>65535)return false;
        if(!r10::half128<0>(d,ma,mb,C,st))return false;
        log_path(label);
        // From here onward C is live. Never retry after a launch failure.
        if(cudaPeekAtLastError()==cudaSuccess)
            restore_scale<<<dim3(d.N/128,d.M),128,0,st>>>(static_cast<float*>(C),ea,d.M,d.ldc);
        return true;
    }else if constexpr(Wide){
        if(!r10::half128<SEG,!DIRECT>(d,ma,mb,C,st,ea))return false;
        log_path(label);
        return true;
    }
    log_path(label);
    r8::tma_tiles<1,SW,2,SEG><<<dim3(d.N/64,d.M/128),256,0,st>>>(d,ma,mb,d.K*2,0,d.M,nullptr,C,DIRECT?nullptr:ea,DIRECT?nullptr:eb);
    return true;
}

// A3: fuse the three half products in a TMA-fed CTA, avoiding global
// intermediate matrices. A = 2^ea (Ah+Al/1024), likewise B.
// One stage, 128x32 output, 32x16 warp tiles. Compensated FP32 segment
// summation versus FP64 accumulation as a separately measured control.
template<int SEG,bool KAHAN>
__global__ void mixed_tma(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                          const __grid_constant__ CUtensorMap mb,void* C,const int* ea,const int* eb){
    constexpr int BM=128,BN=32,AS=BM*64,BS=BN*64;
    __shared__ __align__(512) unsigned char As[2][AS],Bs[2][BS];
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bar;
    if(threadIdx.x==0){init(&bar,blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*32,wc=w%2*16;
    int row=blockIdx.y*BM,col=blockIdx.x*BN,ar=wr+(lane&15),ak=(lane>>4)*16;
    int br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    float hi[2][2][4]={},cross[2][2][4]={};
    using Sum=typename std::conditional<KAHAN,float,double>::type;
    Sum sum[2][2][4]={};float comp[KAHAN?2:1][KAHAN?2:1][KAHAN?4:1]={};
    for(int k=0;k<d.K*2;k+=64){
        Bar::arrival_token token;
        if(threadIdx.x==0){
            auto handle=cuda::device::barrier_native_handle(bar);
            #pragma unroll
            for(int p=0;p<2;p++){
                int32_t ca[2]={k,row+p*d.M},cb[2]={k,col+p*d.N};
                cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,As[p],&ma,ca,handle);
                cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,Bs[p],&mb,cb,handle);
            }
            token=cuda::device::barrier_arrive_tx(bar,1,2*(AS+BS));
        }else token=bar.arrive();
        bar.wait(std::move(token));__syncthreads();
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a0=r6::frag_a(r8::addr<true>(sa,ar,kk*32+ak));
            auto a1=r6::frag_a(r8::addr<true>(sa,ar+16,kk*32+ak));
            auto al0=r6::frag_a(r8::addr<true>(sa+AS,ar,kk*32+ak));
            auto al1=r6::frag_a(r8::addr<true>(sa+AS,ar+16,kk*32+ak));
            auto bh=r6::frag_a(r8::addr<true>(sb,br,kk*32+bk));
            auto bl=r6::frag_a(r8::addr<true>(sb+BS,br,kk*32+bk));
            v3::BRegs b0{{bh.x[0],bh.x[1]}},b1{{bh.x[2],bh.x[3]}};
            v3::BRegs l0{{bl.x[0],bl.x[1]}},l1{{bl.x[2],bl.x[3]}};
            v3::mma_f<false>(hi[0][0],a0,b0);v3::mma_f<false>(hi[1][0],a1,b0);
            v3::mma_f<false>(hi[0][1],a0,b1);v3::mma_f<false>(hi[1][1],a1,b1);
            v3::mma_f<false>(cross[0][0],a0,l0);v3::mma_f<false>(cross[1][0],a1,l0);
            v3::mma_f<false>(cross[0][1],a0,l1);v3::mma_f<false>(cross[1][1],a1,l1);
            v3::mma_f<false>(cross[0][0],al0,b0);v3::mma_f<false>(cross[1][0],al1,b0);
            v3::mma_f<false>(cross[0][1],al0,b1);v3::mma_f<false>(cross[1][1],al1,b1);
        }
        if((k+64)%(SEG*2)==0||k+64==d.K*2){
            #pragma unroll
            for(int a=0;a<2;a++)for(int n=0;n<2;n++)for(int z=0;z<4;z++){
                if constexpr(KAHAN){
                    float v=fmaf(cross[a][n][z],0x1p-10f,hi[a][n][z]);
                    float y=__fsub_rn(v,comp[a][n][z]);
                    float t=__fadd_rn(sum[a][n][z],y);
                    comp[a][n][z]=__fsub_rn(__fsub_rn(t,sum[a][n][z]),y);sum[a][n][z]=t;
                }else sum[a][n][z]+=double(hi[a][n][z])+double(cross[a][n][z])*0x1p-10;
                hi[a][n][z]=0;cross[a][n][z]=0;
            }
        }
        __syncthreads();
    }
    if(threadIdx.x==0)bar.~Bar();
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=row+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        ppg::finish(d,C,0,i,j,scalbn(double(sum[a][n][z]),ea[i]+eb[j]));
    }
}
template<int SEG,bool KAHAN>
bool mixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%128||d.N%32||d.K%32||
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
    if(!r8::map2d<true>(ma,a,uint64_t(d.K)*2,2ull*d.M,uint64_t(d.K)*2,128)||
       !r8::map2d<true>(mb,b,uint64_t(d.K)*2,2ull*d.N,uint64_t(d.K)*2,32))return false;
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return false;
    r1_a2::pack_fast<2><<<d.M,256,0,st>>>(d,A,a,ea,flag,true,eps);
    r1_a2::pack_fast<2><<<d.N,256,0,st>>>(d,B,b,eb,flag,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(label);
    mixed_tma<SEG,KAHAN><<<dim3(d.N/32,d.M/128),256,0,st>>>(d,ma,mb,C,ea,eb);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r9_mixed64"))return mixed<64,false>(d,A,B,C,st,mode);
    if(same(mode,"r9_mixed_kahan"))return mixed<64,true>(d,A,B,C,st,mode);
    if(same(mode,"r9_reuse_full"))return scaled<0,false>(d,A,B,C,st,mode);
    if(same(mode,"r9_reuse_seg"))return scaled<256,false>(d,A,B,C,st,mode);
    if(same(mode,"r9_direct_full"))return scaled<0,true>(d,A,B,C,st,mode);
    if(same(mode,"r9_direct_seg"))return scaled<256,true>(d,A,B,C,st,mode);
    if(same(mode,"r9_crt_bound"))return crt<1,false,false>(d,A,B,C,st,mode);
    if(same(mode,"r9_crt_exact"))return crt<2,false,false>(d,A,B,C,st,mode);
    if(same(mode,"r9_crt64"))return crt<0,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r9_crt_exact64"))return crt<2,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r9_pairk"))return crt<0,true,false>(d,A,B,C,st,mode);
    return false;
}
} // namespace r9
