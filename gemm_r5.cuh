// R5 isolated research experiments; default remains R4 integrated.
namespace r5 {
// One caller, stream-ordered arena. Retains capacity only, never input/result
// data. Release before fallback/other modes, on stream change, and finalize.
void* arena=nullptr;
size_t arena_bytes=0;
cudaStream_t arena_stream=nullptr;
bool release(){
    if(!arena)return true;
    if(cudaStreamSynchronize(arena_stream)!=cudaSuccess)return false;
    if(cudaFree(arena)!=cudaSuccess)return false;
    arena=nullptr;arena_bytes=0;arena_stream=nullptr;return true;
}
bool reserve(size_t bytes,cudaStream_t st){
    if(arena&&(arena_stream!=st||arena_bytes<bytes))if(!release())return false;
    if(arena)return true;
    if(cudaMallocAsync(&arena,bytes,st)!=cudaSuccess){arena=nullptr;cudaGetLastError();return false;}
    arena_bytes=bytes;arena_stream=st;return true;
}
size_t align256(size_t x){return (x+255)&~size_t(255);}
// More precise plan: directly measure error of dyadic rounding on 4 q
// candidates. q is global max of per-vector first acceptable q.
// Nested dyadic grids make rounding error non-increasing in q.
__global__ void analyze_exact(pp_gemm_desc d,const void* src,int* exps,int* info,bool isA,int q0,double eps){
    int r=blockIdx.x,t=threadIdx.x,lane=t%32,w=t/32;
    __shared__ double red[5][8];__shared__ int e;
    double mx=0;bool bad=false;
    for(int k=t;k<d.K;k+=256){double x=v2::operand(d,src,isA,0,r,k);if(isfinite(x))mx=fmax(mx,fabs(x));else bad=true;}
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)red[0][w]=mx;__syncthreads();
    if(t==0){double m=0;for(int j=0;j<8;++j)m=fmax(m,red[0][j]);int z=0;if(m)frexp(m,&z);e=z;exps[r]=z;}
    __syncthreads();
    if(e<-450||e>450){if(t==0)atomicOr(info+1,1);return;}
    double norm=0,loss[4]={};
    for(int k=t;k<d.K;k+=256){
        double x=v2::operand(d,src,isA,0,r,k),z=isfinite(x)?scalbn(x,-e):0;
        norm=fma(z,z,norm);
        #pragma unroll
        for(int j=0;j<4;j++){int q=q0+2*j;double a=z-scalbn(double(__double2ll_rn(scalbn(z,q))),-q);loss[j]=fma(a,a,loss[j]);}
    }
    norm=ppg::warp_sum(norm);
    if(lane==0)red[0][w]=norm;
    #pragma unroll
    for(int j=0;j<4;j++){double v=ppg::warp_sum(loss[j]);if(lane==0)red[j+1][w]=v;}
    __syncthreads();
    if(t==0){
        double n=0,l[4]={};for(int k=0;k<8;k++){n+=red[0][k];for(int j=0;j<4;j++)l[j]+=red[j+1][k];}
        int chosen=0;
        for(int j=0;j<4;j++)if(!chosen&&isfinite(l[j])&&l[j]<=eps*eps*n)chosen=q0+2*j;
        if(!isfinite(n)||!chosen)bad=true;
        else atomicMax(info,chosen);
        // Power-of-two upper bound on quantized vector L2 / 2^q.
        // Factor (1+eps) and extra bit cover reduction/rounding margin.
        int lg=0;if(n>0)lg=int(ceil(log2(sqrt(n)*(1+eps))))+1;
        atomicMax(info+(isA?2:3),max(0,lg));
    }
    if(bad)atomicOr(info+1,1);
}
bool norm_plan(int q,int la,int lb,int k,r3::Plan& p){
    int lg=0;for(int t=k-1;t>0;t>>=1)++lg;
    int bound=1+2*q+std::min(lg,la+lb);
    for(int i=0;i<16;i++)if(r3::plan_bits[i]>bound){p=r3::plans[i];p.q=q;return true;}
    return false;
}
template<int BM,int BN,int BK,bool ASYNC,int WM,bool GROUP,bool PHASE>
__global__ void engine(pp_gemm_desc d,const signed char* A,const signed char* B,int kp,
                            int row0,int rows,int* out,unsigned long long* phase){
    constexpr int S=ASYNC?2:1, WN=BN/32;
    __shared__ __align__(16) unsigned As[S][BM*BK/4],Bs[S][BN*BK/4];
    int w=threadIdx.x/32,lane=threadIdx.x%32,wr=(w/WN)*WM,wc=(w%WN)*32;
    int ty=blockIdx.y,tx=blockIdx.x;
    if constexpr(GROUP){int m=(rows+BM-1)/BM,n=(d.N+BN-1)/BN,id=ty*n+tx;
        int first=(id/(8*n))*8,span=min(8,m-first),off=id-first*n;ty=first+off%span;tx=off/span;}
    int local=ty*BM,row=row0+local,col=tx*BN,mod=blockIdx.z;
    A+=int64_t(mod)*d.M*kp;B+=int64_t(mod)*d.N*kp;
    int acc[WM/16][4][4]={};
    unsigned long long stage_cycles=0,frag_cycles=0,mma_cycles=0,wait_cycles=0,store_cycles=0;
    bool sample=PHASE&&threadIdx.x==0&&blockIdx.x==0&&blockIdx.y==0&&blockIdx.z==0;
    unsigned long long tick=0;
    if constexpr(ASYNC){
        r4::stage<BM,BK,true>(As[0],A,row0+rows,row,0,kp);
        r4::stage<BN,BK,true>(Bs[0],B,d.N,col,0,kp);
        v3::commit_copy();v3::wait_copy();__syncthreads();
    }
    for(int k=0;k<kp;k+=BK){
        int buf=ASYNC?(k/BK)&1:0;
        if(sample)tick=clock64();
        if constexpr(ASYNC){
            if(k+BK<kp){
                r4::stage<BM,BK,true>(As[buf^1],A,row0+rows,row,k+BK,kp);
                r4::stage<BN,BK,true>(Bs[buf^1],B,d.N,col,k+BK,kp);v3::commit_copy();
            }
        }else{
            r4::stage<BM,BK,false>(As[0],A,row0+rows,row,k,kp);
            r4::stage<BN,BK,false>(Bs[0],B,d.N,col,k,kp);__syncthreads();
        }
        if(sample)stage_cycles+=clock64()-tick;
        #pragma unroll
        for(int kk=0;kk<BK/32;++kk){
            if(sample)tick=clock64();
            auto a0=v4_int::a_load<true>(As[buf]+kk*BM*8,wr,lane);
            v3::ARegs a1{};if constexpr(WM==32)a1=v4_int::a_load<true>(As[buf]+kk*BM*8,wr+16,lane);
            if(sample)frag_cycles+=clock64()-tick;
            #pragma unroll
            for(int j=0;j<4;++j){
                if(sample)tick=clock64();
                auto b=v4_int::b_load<true>(Bs[buf]+kk*BN*8,wc+j*8,lane);
                if(sample){frag_cycles+=clock64()-tick;tick=clock64();}
                v3::mma_i(acc[0][j],a0,b);if constexpr(WM==32)v3::mma_i(acc[1][j],a1,b);
                if(sample)mma_cycles+=clock64()-tick;
            }
        }
        if(sample)tick=clock64();
        if constexpr(ASYNC){if(k+BK<kp)v3::wait_copy();}
        __syncthreads();
        if(sample)wait_cycles+=clock64()-tick;
    }
    if(sample)tick=clock64();
    #pragma unroll
    for(int a=0;a<WM/16;++a)for(int n=0;n<4;++n)for(int z=0;z<4;++z){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        if(i<rows&&j<d.N)out[(int64_t(mod)*rows+i)*d.N+j]=acc[a][n][z];
    }
    if(sample){store_cycles=clock64()-tick;atomicAdd(phase+0,stage_cycles);atomicAdd(phase+1,frag_cycles);atomicAdd(phase+2,mma_cycles);atomicAdd(phase+3,wait_cycles);atomicAdd(phase+4,store_cycles);atomicAdd(phase+5,1ull);}
}

template<int WM,bool GROUP,bool PHASE,bool REUSE,bool EXACT,bool OLD>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<32||d.K>65536||
       std::min(d.M,d.N)<16||2.0*d.M*d.N*d.K<2e8||!std::isfinite(d.tol)||d.tol<1e-13||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||(d.typeC==PP_FP32&&d.tol<1e-6)||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta))return false;
    constexpr int BM=WM==32?128:64,BN=64,BK=64;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    int kp=divup(d.K,BK)*BK;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=align256(size_t(d.M+d.N)*sizeof(int));
    v2::Temp scales(st),info(st),temp(st),phase(st);
    if(!scales.get(es)||!info.get(16))return false;
    int* ea=static_cast<int*>(scales.p),*eb=ea+d.M,*dev=static_cast<int*>(info.p);
    int host[4]={0,1,0,0};
    if(cudaMemsetAsync(dev,0,16,st)!=cudaSuccess)return false;
    double eps=d.tol/8;int q0=std::max(8,int(std::ceil(-std::log2(d.tol)))-2);
    if constexpr(EXACT){
        eps=std::min(0.1,d.tol/4);
        if(q0+6>52)return false;
        analyze_exact<<<d.M,256,0,st>>>(d,A,ea,dev,true,q0,eps);
        analyze_exact<<<d.N,256,0,st>>>(d,B,eb,dev,false,q0,eps);
    }else{
        r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,eps);
        r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,eps);
    }
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,16,cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
    int q=std::max(8,host[0]);r3::Plan plan{};
    if constexpr(EXACT){if(!norm_plan(q,host[2],host[3],d.K,plan))return false;}
    else if(!r3::choose_plan(d.K,q,plan))return false;
    size_t pa=align256(size_t(plan.n)*d.M*kp),pb=align256(size_t(plan.n)*d.N*kp);
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t rb=size_t(plan.n)*d.N*4,cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/BM*BM;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+align256(size_t(rows)*rb);
    if(total+es+256>BUDGET)return false;
    void* buf=nullptr;
    if constexpr(REUSE){if(!reserve(total,st))return false;buf=arena;}
    else{if(!temp.get(total))return false;buf=temp.p;}
    auto* a=static_cast<signed char*>(buf);auto* b=a+pa;auto* out=reinterpret_cast<int*>(b+pb);
    unsigned long long* counters=nullptr;
    if constexpr(PHASE){if(!phase.get(6*sizeof(unsigned long long)))return false;counters=static_cast<unsigned long long*>(phase.p);if(cudaMemsetAsync(counters,0,48,st)!=cudaSuccess)return false;}
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    const char* label=PHASE?"r5_phase":REUSE?"r5_workspace":EXACT?"r5_exact":OLD?"r5_alloc_once":GROUP?"r5_group":"r5_smallwarp";
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r5 q=%d moduli=%d slab_rows=%d tile=%dx%dx%d eps=%.17g arena=%zu normlogs=%d,%d\n",q,plan.n,rows,BM,BN,BK,eps,total,host[2],host[3]);
    for(int row=0;row<d.M;row+=rows){
        int count=std::min(rows,d.M-row);dim3 grid(divup(d.N,BN),divup(count,BM),plan.n);
        if constexpr(OLD)r4::int8_engine<128,64,64,true><<<grid,256,0,st>>>(d,a,b,kp,row,count,out);
        else engine<BM,BN,BK,true,WM,GROUP,PHASE><<<grid,256,0,st>>>(d,a,b,kp,row,count,out,counters);
        int64_t n=int64_t(count)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(n+255)/256)),256,0,st>>>(d,out,C,ea,eb,plan,row,count);
    }
    if constexpr(PHASE){
        unsigned long long h[6]={};
        if(cudaMemcpyAsync(h,counters,48,cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess)return false;
        std::fprintf(stderr,"R5_PHASE stage=%llu frag=%llu mma=%llu wait=%llu store=%llu samples=%llu\n",h[0],h[1],h[2],h[3],h[4],h[5]);
    }
    return true;
}
template<int P>
__global__ void pack_digits(pp_gemm_desc d,const void* src,signed char* dst,int* exps,
                          unsigned long long* maxima,int* bad,bool isA,double budget){
    int nr=isA?d.M:d.N,r=blockIdx.x%nr,b=blockIdx.x/nr,t=threadIdx.x;
    int lane=t%32,w=t/32;
    int64_t plane=int64_t(nr)*d.batch*d.K,base=int64_t(blockIdx.x)*d.K;
    __shared__ double tmp[P+2][4];
    __shared__ int exponent;
    double mx=0;bool fail=false;
    for(int k=t;k<d.K;k+=128){
        double v=v2::operand(d,src,isA,b,r,k);
        if(!isfinite(v))fail=true;else mx=fmax(mx,fabs(v));
    }
    #pragma unroll
    for(int off=16;off;off/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,off));
    if(lane==0)tmp[0][w]=mx;
    __syncthreads();
    if(t==0){
        double m=fmax(fmax(tmp[0][0],tmp[0][1]),fmax(tmp[0][2],tmp[0][3]));
        int e=0;if(m!=0)frexp(m,&e);exponent=e;exps[blockIdx.x]=e;
    }
    __syncthreads();
    if(exponent<-450||exponent>450){if(t==0)atomicOr(bad,1);return;}
    double q[P+2]={};
    for(int k=t;k<d.K;k+=128){
        double v=v2::operand(d,src,isA,b,r,k);
        if(!isfinite(v))v=0;
        double x=scalbn(v,-exponent),z=x*64,recon=0;
        q[P]=fma(x,x,q[P]);
        #pragma unroll
        for(int i=0;i<P;i++){
            int digit=max(-64,min(64,__double2int_rn(z)));
            dst[int64_t(i)*plane+base+k]=static_cast<signed char>(digit);
            recon+=ldexp(double(digit),-6-7*i);
            z=(z-digit)*128;
            q[i]=fma(double(digit),double(digit),q[i]);
        }
        double e=x-recon;q[P+1]=fma(e,e,q[P+1]);
    }
    #pragma unroll
    for(int i=0;i<P+2;i++){double val=ppg::warp_sum(q[i]);if(lane==0)tmp[i][w]=val;}
    __syncthreads();
    if(t<P){
        double norm=tmp[P][0]+tmp[P][1]+tmp[P][2]+tmp[P][3];
        double n=tmp[t][0]+tmp[t][1]+tmp[t][2]+tmp[t][3];
        if(norm>0){
            double ratio=ldexp(sqrt(n/norm),-6-7*t);
            atomicMax(maxima+t,static_cast<unsigned long long>(__double_as_longlong(ratio)));
        }
        if(t==0){
            double err=tmp[P+1][0]+tmp[P+1][1]+tmp[P+1][2]+tmp[P+1][3];
            if(!isfinite(norm)||!isfinite(err)||err>budget*budget*norm)fail=true;
        }
    }
    if(fail)atomicOr(bad,1);
}

template<int P>
bool digits(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.tol<1e-5||
       !std::isfinite(d.tol)||d.tol>=0.1||std::min(d.M,d.N)<64||d.K<32||
       2.0*d.M*d.N*d.K<2e8||int64_t(P)*4096*d.K>2147483647ll||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||!std::isfinite(d.alpha)||!std::isfinite(d.beta))return false;
    size_t ra=d.M,rb=d.N;
    if((ra+rb)*(size_t(P)*d.K+4)+2*P*8+4>v2::MAX_TEMP)return false;
    v2::Packed p(st);v2::Temp stats(st);
    if(!p.a.get(ra*d.K*P)||!p.b.get(rb*d.K*P)||!p.scales.get((ra+rb)*4)||!p.flag.get(4)||!stats.get(2*P*8))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;
    int* flag=static_cast<int*>(p.flag.p);auto* norms=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess||cudaMemsetAsync(norms,0,2*P*8,st)!=cudaSuccess)return false;
    double eps=d.tol/8;
    pack_digits<P><<<d.M,128,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,norms,flag,true,eps);
    pack_digits<P><<<d.N,128,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,norms+P,flag,false,eps);
    int bad=1;unsigned long long bits[2*P];double ratio[2*P];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaMemcpyAsync(bits,norms,sizeof(bits),cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    std::memcpy(ratio,bits,sizeof(bits));double omitted=0;
    for(int i=0;i<P;++i)for(int j=0;j<P;++j)if(i+j>=P)omitted+=ratio[i]*ratio[P+j];
    double bound=2*eps+eps*eps+omitted;
    if(trace)std::fprintf(stderr,"PP_GEMM r5 digits=%d bound=%.17g omitted=%.17g\n",P,bound,omitted);
    if(!std::isfinite(bound)||bound>d.tol*0.75)return false;
    log_path(P==2?"r5_digits2":"r5_digits3");
    r1_a4::launch8<P,true>(d,p,C,st);
    return true;
}
// Native 16-bit physical-layout staging; no full operand packing.
template<int R>
__device__ __forceinline__ void native_stage(unsigned* sm,const uint16_t* src,pp_gemm_desc d,int r0,int k0,bool isA){
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N;
    int rows=isA?d.M:d.N;
    for(int x=threadIdx.x;x<R*32;x+=blockDim.x){
        int r=cont?x/32:x%R,k=cont?x%32:x/R;
        uint16_t val=0;
        if(r0+r<rows&&k0+k<d.K)val=src[isA?ppg::ai(d,0,r0+r,k0+k):ppg::bi(d,0,k0+k,r0+r)];
        reinterpret_cast<uint16_t*>(v3::addr<true>(sm,r,k/2))[k&1]=val;
    }
}
template<bool BF,int BM,int BN>
__global__ void native_direct(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C){
    __shared__ __align__(16) unsigned As[BM*16],Bs[BN*16];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/(BN/16)*16,wc=w%(BN/16)*16;
    int row=blockIdx.y*BM,col=blockIdx.x*BN;
    float acc[2][4]={};
    for(int k=0;k<d.K;k+=32){
        native_stage<BM>(As,A,d,row,k,true);native_stage<BN>(Bs,B,d,col,k,false);__syncthreads();
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a=v3::load_a<true,true>(As,wr,kk*8,lane);
            #pragma unroll
            for(int n=0;n<2;n++)v3::mma_f<BF>(acc[n],a,v3::load_b<true,true>(Bs,wc+n*8,kk*8,lane));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,0,i,j,acc[n][z]);
    }
}
bool native(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.batch!=1||d.tol<0.005||d.K<64||
       std::min(d.M,d.N)<64||d.K>16384||2.0*d.M*d.N*d.K<2e8)return false;
    log_path("r5_native_direct");
    dim3 grid(divup(d.N,64),divup(d.M,32));
    if(d.typeAB==PP_FP16)native_direct<false,32,64><<<grid,256,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    else native_direct<true,32,64><<<grid,256,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r5_phase"))return crt<32,false,true,false,false,false>(d,A,B,C,st);
    if(same(mode,"r5_alloc_once"))return crt<32,false,false,false,false,true>(d,A,B,C,st);
    if(same(mode,"r5_workspace"))return crt<32,false,false,true,false,true>(d,A,B,C,st);
    if(same(mode,"r5_smallwarp"))return crt<16,false,false,false,false,false>(d,A,B,C,st);
    if(same(mode,"r5_group"))return crt<16,true,false,false,false,false>(d,A,B,C,st);
    if(same(mode,"r5_exact"))return crt<32,false,false,false,true,true>(d,A,B,C,st);
    if(same(mode,"r5_digits2"))return digits<2>(d,A,B,C,st);
    if(same(mode,"r5_digits3"))return digits<3>(d,A,B,C,st);
    if(same(mode,"r5_native"))return native(d,A,B,C,st);
    return false;
}
} // namespace r5
