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
    if constexpr(GROUP){int m=divup(rows,BM),n=divup(d.N,BN),id=ty*n+tx;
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
    const char* label=PHASE?"r5_phase":REUSE?"r5_workspace":EXACT?"r5_exact":GROUP?"r5_group":"r5_smallwarp";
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
} // namespace r5
