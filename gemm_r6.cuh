// R6 research candidates. All new modes are opt-in.
namespace r6 {
__device__ __forceinline__ void cp16(unsigned dst,const void* src){
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
}
__device__ __forceinline__ void wait1(){asm volatile("cp.async.wait_group 1;":::"memory");}
__device__ __forceinline__ v3::ARegs frag_a(unsigned s){
    v3::ARegs a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]):"r"(s));
    return a;
}
__device__ __forceinline__ v3::BRegs frag_b(unsigned s){
    v3::BRegs a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        :"=r"(a.x[0]),"=r"(a.x[1]):"r"(s));
    return a;
}
// Interior-only packed INT8 engine. Precompute lane addresses once.
// Same 128x64 CTA, 32x32 warp and 32 output accumulators/lane as R4.
template<int S,bool X4,int P>
__global__ void pipeline(pp_gemm_desc d,const signed char* A,const signed char* B,int kp,int row0,int rows,int* out){
    constexpr int BM=128,BN=64,BK=64,AS=BM*BK,BS=BN*BK;
    __shared__ __align__(16) unsigned As[S][AS/4],Bs[S][BS/4];
    int t=threadIdx.x,lane=t&31,w=t>>5,wr=(w/2)*32,wc=(w%2)*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,term=blockIdx.z,ap=term,bp=term;
    if constexpr(P>0){int i=0,j=0;for(int a=0;a<P;a++)for(int b=0;b<P-a;b++){if(i++==term){ap=a;bp=b;}}}
    A+=int64_t(ap)*d.M*kp;B+=int64_t(bp)*d.N*kp;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int r=t/4,j=(t&3)*16,kj=j&31;
    unsigned oa=(j/32)*BM*32+r*32+((kj/16)^((r>>2)&1))*16;
    unsigned ob=(j/32)*BN*32+r*32+((kj/16)^((r>>2)&1))*16;
    const signed char* ga=A+int64_t(row+r)*kp+j,*gb=B+int64_t(col+r)*kp+j;
    // Two contiguous 16B transfers per A thread, one per B thread.
    auto stage=[&](int slot,int k){
        cp16(sa+slot*AS+oa,ga+k);cp16(sa+slot*AS+oa+64*32,ga+int64_t(64)*kp+k);
        cp16(sb+slot*BS+ob,gb+k);v3::commit_copy();
    };
    int ar=wr+(lane&15),ak=(lane>>4)*16;
    unsigned af=ar*32+((ak/16)^((ar>>2)&1))*16;
    int br=wc+(lane&7),bk=((lane>>3)&1)*16;
    if constexpr(X4)br+=(lane>>4)*8;
    unsigned bf=br*32+((bk/16)^((br>>2)&1))*16;
    int acc[2][4][4]={},tiles=kp/BK;
    stage(0,0);
    if constexpr(S==3){if(tiles>1){stage(1,BK);wait1();}else v3::wait_copy();}
    else v3::wait_copy();
    __syncthreads();
    for(int tile=0;tile<tiles;tile++){
        int buf=tile%S,next=tile+S-1;
        if(next<tiles)stage(next%S,next*BK);
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            unsigned aa=sa+buf*AS+kk*BM*32+af,bb=sb+buf*BS+kk*BN*32+bf;
            auto a0=frag_a(aa),a1=frag_a(aa+16*32);
            if constexpr(X4){
                #pragma unroll
                for(int n=0;n<2;n++){
                    auto b=frag_a(bb+n*16*32);
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                    v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                }
            }else{
                #pragma unroll
                for(int n=0;n<4;n++){auto b=frag_b(bb+n*8*32);v3::mma_i(acc[0][n],a0,b);v3::mma_i(acc[1][n],a1,b);}
            }
        }
        if constexpr(S==3){if(next<tiles)wait1();else v3::wait_copy();}
        else v3::wait_copy();
        __syncthreads();
    }
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),jout=col+wc+8*n+(lane%4)*2+(z&1);
        out[(int64_t(term)*rows+i)*d.N+jout]=acc[a][n][z];
    }
}
template<int S,bool X4,bool REUSE,int SLAB_MIB>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<64||d.K>65536||
        d.M%128||d.N%64||!std::isfinite(d.tol)||d.tol<1e-13||d.tol>=1e-5||
        (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||(d.typeC==PP_FP32&&d.tol<1e-6)||
        !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=size_t(SLAB_MIB)<<20;
    int kp=divup(d.K,64)*64;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st),tmp(st);
    if(!scales.get(es)||!info.get(8))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);
    int host[2]={0,1};double eps=d.tol/8;
    if(cudaMemsetAsync(dev,0,8,st)!=cudaSuccess)return false;
    r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,eps);
    r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,8,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};
    if(!r3::choose_plan(d.K,q,plan))return false;
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,rb=size_t(plan.n)*d.N*4;
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/128*128;
    if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+size_t(rows)*rb;
    void* buf=nullptr;
    if constexpr(REUSE){if(!r5::reserve(total,st))return false;buf=r5::arena;}
    else{if(!tmp.get(total))return false;buf=tmp.p;}
    auto* a=static_cast<signed char*>(buf);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r6 q=%d moduli=%d slab_rows=%d stages=%d x4=%d scratch=%zu\n",q,plan.n,rows,S,int(X4),size_t(rows)*rb);
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        pipeline<S,X4,0><<<dim3(d.N/64,n/128,plan.n),256,0,st>>>(d,a,b,kp,r,n,partial);
        int64_t elements=int64_t(n)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(elements+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}
// Separate triangular products use the new large tile, not the R5 tiny tile.
// Reconstruct with exact int32 partials and FP64 weighted sum.
template<int P>
__global__ void digit_finish(pp_gemm_desc d,const int* raw,void* C,const int* ea,const int* eb,int r0,int rows){
    int64_t plane=int64_t(rows)*d.N;
    for(int64_t idx=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;idx<plane;idx+=int64_t(gridDim.x)*blockDim.x){
        double val=0;int term=0;
        for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)val+=ldexp(double(raw[int64_t(term++)*plane+idx]),-12-7*(i+j));
        int r=r0+int(idx/d.N),c=int(idx%d.N);
        ppg::finish(d,C,0,r,c,scalbn(val,ea[r]+eb[c]));
    }
}
template<int P>
bool digits(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.M%128||d.N%64||d.K%64||
        d.K<64||!std::isfinite(d.tol)||d.tol<1e-5||d.tol>=.1||2.0*d.M*d.N*d.K<2e8||
        int64_t(P)*4096*d.K>2147483647ll||(d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||
        !std::isfinite(d.alpha)||!std::isfinite(d.beta))return false;
    constexpr int terms=P*(P+1)/2;constexpr size_t BUDGET=3ull<<30;
    size_t ra=d.M,rb=d.N,pa=ra*d.K*P,pb=rb*d.K*P,rs=size_t(terms)*d.N*4;
    if(pa+pb+(ra+rb)*4+2*P*8+4>BUDGET)return false;
    size_t cap=std::min(size_t(256ull<<20),BUDGET-pa-pb-(ra+rb)*4-2*P*8-4)/rs;
    if(cap<size_t(d.M))cap=cap/128*128;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));
    v2::Packed p(st);v2::Temp stats(st),partial(st);
    if(!p.a.get(pa)||!p.b.get(pb)||!p.scales.get((ra+rb)*4)||!p.flag.get(4)||!stats.get(2*P*8)||!partial.get(size_t(rows)*rs))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;
    int* flag=static_cast<int*>(p.flag.p);auto* norms=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess||cudaMemsetAsync(norms,0,2*P*8,st)!=cudaSuccess)return false;
    double eps=d.tol/8;
    r5::pack_digits<P><<<d.M,128,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,norms,flag,true,eps);
    r5::pack_digits<P><<<d.N,128,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,norms+P,flag,false,eps);
    int bad=1;unsigned long long bits[2*P];double ratio[2*P];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaMemcpyAsync(bits,norms,sizeof(bits),cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    std::memcpy(ratio,bits,sizeof(bits));double omitted=0;
    for(int i=0;i<P;i++)for(int j=0;j<P;j++)if(i+j>=P)omitted+=ratio[i]*ratio[P+j];
    double bound=2*eps+eps*eps+omitted;
    if(!std::isfinite(bound)||bound>d.tol*.75)return false;
    log_path(P==2?"r6_digits2":"r6_digits3");
    if(trace)std::fprintf(stderr,"PP_GEMM r6 digits=%d terms=%d bound=%.17g\n",P,terms,bound);
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        pipeline<2,false,P><<<dim3(d.N/64,n/128,terms),256,0,st>>>(d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),d.K,r,n,static_cast<int*>(partial.p));
        int64_t count=int64_t(n)*d.N;
        digit_finish<P><<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,static_cast<const int*>(partial.p),C,p.ea,p.eb,r,n);
    }
    return true;
}

// Vector native shared staging, preserve raw 16-bit values.
template<int R>
__device__ __forceinline__ void native_stage(unsigned* sm,const uint16_t* src,pp_gemm_desc d,int r0,int k0,bool isA){
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N;
    int nr=isA?d.M:d.N;
    if(cont){
        for(int x=threadIdx.x;x<R*4;x+=blockDim.x){
            int r=x/4,k=(x&3)*8;unsigned* dst=v3::addr<true>(sm,r,k/2);
            int64_t off=isA?ppg::ai(d,0,r0+r,k0+k):ppg::bi(d,0,k0+k,r0+r);
            if(r0+r<nr&&k0+k+8<=d.K&&((reinterpret_cast<uintptr_t>(src+off)&15)==0)){
                *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src+off);
            }else{
                auto* q=reinterpret_cast<uint16_t*>(dst);
                #pragma unroll
                for(int z=0;z<8;z++)q[z]=(r0+r<nr&&k0+k+z<d.K)?src[off+z]:0;
            }
        }
    }else{
        for(int x=threadIdx.x;x<R*32;x+=blockDim.x){
            int r=x%R,k=x/R;
            uint16_t val=0;
            if(r0+r<nr&&k0+k<d.K)val=src[isA?ppg::ai(d,0,r0+r,k0+k):ppg::bi(d,0,k0+k,r0+r)];
            reinterpret_cast<uint16_t*>(v3::addr<true>(sm,r,k/2))[k&1]=val;
        }
    }
}
template<bool BF>
__global__ void native64(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C){
    __shared__ __align__(16) unsigned As[64*16],Bs[64*16];
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*16,wc=w%2*32;
    int row=blockIdx.y*64,col=blockIdx.x*64;
    float acc[4][4]={};
    for(int k=0;k<d.K;k+=32){
        native_stage<64>(As,A,d,row,k,true);native_stage<64>(Bs,B,d,col,k,false);__syncthreads();
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a=v3::load_a<true,true>(As,wr,kk*8,lane);
            #pragma unroll
            for(int n=0;n<4;n++)v3::mma_f<BF>(acc[n],a,v3::load_b<true,true>(Bs,wc+n*8,kk*8,lane));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,0,i,j,acc[n][z]);
    }
}
__global__ void gemv_ilp(pp_gemm_desc d,const float* A,const float* B,void* C){
    int lane=threadIdx.x&31,i=blockIdx.x*8+threadIdx.x/32;
    if(i>=d.M)return;
    const float* a=A+int64_t(i)*d.lda;
    double acc[4]={};
    for(int k=lane*4;k<d.K;k+=128){
        if(k+4<=d.K&&((reinterpret_cast<uintptr_t>(a+k)|reinterpret_cast<uintptr_t>(B+k))&15)==0){
            float4 x=*reinterpret_cast<const float4*>(a+k),y=*reinterpret_cast<const float4*>(B+k);
            acc[0]=fma(double(x.x),double(y.x),acc[0]);acc[1]=fma(double(x.y),double(y.y),acc[1]);
            acc[2]=fma(double(x.z),double(y.z),acc[2]);acc[3]=fma(double(x.w),double(y.w),acc[3]);
        }else for(int j=0;j<4&&k+j<d.K;j++)acc[j]=fma(double(a[k+j]),double(B[k+j]),acc[j]);
    }
    double s=ppg::warp_sum((acc[0]+acc[1])+(acc[2]+acc[3]));
    if(lane==0)ppg::finish(d,C,0,i,0,s);
}
template<bool BF>
__global__ void batch32(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C){
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    int nt=(d.N+31)/32,mt=(d.M+15)/16;
    int64_t tile=int64_t(blockIdx.x)*4+w,total=int64_t(nt)*mt*d.batch;
    if(tile>=total)return;
    int b=tile/(int64_t(nt)*mt),r=int(tile/nt%mt)*16,c=int(tile%nt)*32;
    int row=r+lane/4,kk=(lane%4)*2;
    float acc[4][4]={};
    for(int k=0;k<d.K;k+=16){
        v3::ARegs a;
        #pragma unroll
        for(int z=0;z<4;z++){
            int i=row+(z&1)*8,q=k+kk+(z>>1)*8;
            a.x[z]=r2_a8::pair_bits(A,ppg::ai(d,b,i,q),ppg::ai(d,b,i,q+1),i<d.M&&q<d.K,i<d.M&&q+1<d.K);
        }
        #pragma unroll
        for(int n=0;n<4;n++){
            int j=c+8*n+lane/4;
            v3::BRegs z;
            #pragma unroll
            for(int h=0;h<2;h++){
                int q=k+kk+8*h;
                z.x[h]=r2_a8::pair_bits(B,ppg::bi(d,b,q,j),ppg::bi(d,b,q+1,j),j<d.N&&q<d.K,j<d.N&&q+1<d.K);
            }
            v3::mma_f<BF>(acc[n],a,z);
        }
    }
    #pragma unroll
    for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=r+lane/4+(z>=2?8:0),j=c+8*n+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,b,i,j,acc[n][z]);
    }
}

bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    const bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    if(same(mode,"r6_addr"))return crt<2,false,true,256>(d,A,B,C,st,"r6_addr");
    if(same(mode,"r6_x4"))return crt<2,true,true,256>(d,A,B,C,st,"r6_x4");
    if(same(mode,"r6_pipe3"))return crt<3,true,true,256>(d,A,B,C,st,"r6_pipe3");
    if(same(mode,"r6_slab512"))return crt<2,true,true,512>(d,A,B,C,st,"r6_slab512");
    if(same(mode,"r6_digits2"))return digits<2>(d,A,B,C,st);
    if(same(mode,"r6_digits3"))return digits<3>(d,A,B,C,st);
    if(same(mode,"r6_native")){
        if(!low||d.batch!=1||d.tol<.005||d.K<32||std::min(d.M,d.N)<64)return false;
        log_path("r6_native64");dim3 grid(divup(d.N,64),divup(d.M,64));
        if(d.typeAB==PP_FP16)native64<false><<<grid,256,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
        else native64<true><<<grid,256,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
        return true;
    }
    if(same(mode,"r6_skinny")){
        if(d.batch!=1||d.K<64||d.tol<1e-13)return false;
        if(d.typeAB==PP_FP32&&d.N==1&&d.opA==PP_OP_N&&(d.opB!=PP_OP_N||d.ldb==1)){
            log_path("r6_gemv_ilp");gemv_ilp<<<divup(d.M,8),256,0,st>>>(d,static_cast<const float*>(A),static_cast<const float*>(B),C);return true;
        }
        if(d.typeAB==PP_FP64&&d.N>=2&&d.N<=16){
            log_path("r6_skinny_bk32");launch_simt<double,64,16,32,4,2>(d,A,B,C,st);return true;
        }
        return false;
    }
    if(same(mode,"r6_fp32")){
        if(d.typeAB!=PP_FP32||d.batch!=1||d.tol<1e-5||d.tol>=.001||std::min(d.M,d.N)<64||d.K<64)return false;
        return v4_shape::fp32<64,128,4,8>(d,A,B,C,st,"r6_fp32_64x128");
    }
    if(same(mode,"r6_longk"))return v4_shape::longk(d,A,B,C,st,256);
    if(same(mode,"r6_split")){
        if(!low||d.tol<.005||d.K<512||d.batch!=1||!workspace)return false;
        int64_t blocks=int64_t(divup(d.M,32))*divup(d.N,32),count=int64_t(d.M)*d.N;
        if(blocks<=0||blocks>=170||count<=0)return false;
        int split=int(std::min<int64_t>({32,(1360+blocks-1)/blocks,int64_t(WORKSPACE/sizeof(double)/size_t(count)),int64_t(divup(d.K,32))}));
        if(split<2)return false;
        log_path("r6_split32",split);dim3 grid(divup(d.N,32),divup(d.M,32),split);
        if(d.typeAB==PP_FP16)r2_a7::split_direct<false><<<grid,128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),workspace,split);
        else r2_a7::split_direct<true><<<grid,128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),workspace,split);
        split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);return true;
    }
    if(same(mode,"r6_batch")){
        if(d.batch<=1)return false;
        if(d.typeAB==PP_FP32&&d.tol>=1e-5)return v4_shape::fp32<32,64,2,4>(d,A,B,C,st,"r6_batch_fp32");
        if(!low||d.tol<.005)return false;
        int64_t tiles=int64_t(divup(d.M,16))*divup(d.N,32)*d.batch;
        if((tiles+3)/4>2147483647ll)return false;
        log_path("r6_batch32");
        if(d.typeAB==PP_FP16)batch32<false><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
        else batch32<true><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
        return true;
    }
    return false;
}
} // namespace r6
