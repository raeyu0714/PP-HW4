// R4 isolated research candidates. R1 remains default.
// Plan on the GPU before allocating residue storage; exact CRT from R3.
namespace r4 {
__global__ void analyze(pp_gemm_desc d,const void* src,int* exps,int* info,bool isA,double eps){
    int r=blockIdx.x,t=threadIdx.x,lane=t%32,w=t/32;
    __shared__ double red[8];
    __shared__ int exponent;
    double mx=0;bool bad=false;
    for(int k=t;k<d.K;k+=256){
        double x=v2::operand(d,src,isA,0,r,k);
        if(!isfinite(x))bad=true;else mx=fmax(mx,fabs(x));
    }
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)red[w]=mx;
    __syncthreads();
    if(t==0){
        double z=0;for(int i=0;i<8;++i)z=fmax(z,red[i]);
        int e=0;if(z!=0)frexp(z,&e);
        exponent=e;exps[r]=e;
        if(e<-450||e>450)atomicOr(info+1,1);
    }
    __syncthreads();
    if(exponent<-450||exponent>450)return;
    double norm=0;
    for(int k=t;k<d.K;k+=256){
        double x=v2::operand(d,src,isA,0,r,k);
        if(isfinite(x)){double y=scalbn(x,-exponent);norm=fma(y,y,norm);}
    }
    norm=ppg::warp_sum(norm);
    if(lane==0)red[w]=norm;
    __syncthreads();
    if(t==0){
        double n=0;for(int i=0;i<8;++i)n+=red[i];
        if(!isfinite(n))atomicOr(info+1,1);
        else if(n>0){
            // ||round(z*2^q)/2^q-z||_2 <= sqrt(K)*2^(-q-1).
            // Add one bit to protect the floating-point norm reduction.
            double need=0.5*sqrt(double(d.K)/n)/eps;
            int q=need>1?int(ceil(log2(need)))+1:1;
            atomicMax(info,q);
        }
    }
    if(bad)atomicOr(info+1,1);
}
__global__ void pack(pp_gemm_desc d,const void* src,signed char* dst,const int* exps,bool isA,int n,int q,int kp){
    int r=blockIdx.x,t=threadIdx.x,nr=isA?d.M:d.N;
    int64_t plane=int64_t(nr)*kp;
    int scale=q-exps[r];
    for(int k=t;k<kp;k+=256){
        long long v=k<d.K?__double2ll_rn(scalbn(v2::operand(d,src,isA,0,r,k),scale)):0;
        int64_t off=int64_t(r)*kp+k;
        if(n>0)dst[int64_t(0)*plane+off]=r3::residue<251>(v);
        if(n>1)dst[int64_t(1)*plane+off]=r3::residue<241>(v);
        if(n>2)dst[int64_t(2)*plane+off]=r3::residue<239>(v);
        if(n>3)dst[int64_t(3)*plane+off]=r3::residue<233>(v);
        if(n>4)dst[int64_t(4)*plane+off]=r3::residue<229>(v);
        if(n>5)dst[int64_t(5)*plane+off]=r3::residue<227>(v);
        if(n>6)dst[int64_t(6)*plane+off]=r3::residue<223>(v);
        if(n>7)dst[int64_t(7)*plane+off]=r3::residue<211>(v);
        if(n>8)dst[int64_t(8)*plane+off]=r3::residue<199>(v);
        if(n>9)dst[int64_t(9)*plane+off]=r3::residue<197>(v);
        if(n>10)dst[int64_t(10)*plane+off]=r3::residue<193>(v);
        if(n>11)dst[int64_t(11)*plane+off]=r3::residue<191>(v);
        if(n>12)dst[int64_t(12)*plane+off]=r3::residue<181>(v);
        if(n>13)dst[int64_t(13)*plane+off]=r3::residue<179>(v);
        if(n>14)dst[int64_t(14)*plane+off]=r3::residue<173>(v);
        if(n>15)dst[int64_t(15)*plane+off]=r3::residue<167>(v);
    }
}
// BK consecutive 32-byte slices, each with the existing validated swizzle.
// Warps own 32x32 outputs; load two A fragments, four B fragments per slice.
template<int R,int BK,bool ASYNC>
__device__ __forceinline__ void stage(unsigned* sm,const signed char* g,int rows,int r0,int k0,int kp){
    for(int x=threadIdx.x;x<R*(BK/16);x+=blockDim.x){
        int r=x/(BK/16),j=(x%(BK/16))*16;
        unsigned* dst=v4_int::addr<true>(sm+(j/32)*R*8,r,(j%32)/4);
        if(r0+r<rows){
            const signed char* src=g+int64_t(r0+r)*kp+k0+j;
            if constexpr(ASYNC)v3::async16(dst,src);
            else *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);
        }else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
    }
}
template<int BM,int BN,int BK,bool ASYNC>
__global__ void int8_engine(pp_gemm_desc d,const signed char* A,const signed char* B,int kp,
                            int row0,int rows,int* out){
    constexpr int S=ASYNC?2:1, WN=BN/32;
    __shared__ __align__(16) unsigned As[S][BM*BK/4],Bs[S][BN*BK/4];
    int w=threadIdx.x/32,lane=threadIdx.x%32,wr=(w/WN)*32,wc=(w%WN)*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,mod=blockIdx.z;
    A+=int64_t(mod)*d.M*kp;B+=int64_t(mod)*d.N*kp;
    int acc[2][4][4]={};
    if constexpr(ASYNC){
        stage<BM,BK,true>(As[0],A,row0+rows,row,0,kp);
        stage<BN,BK,true>(Bs[0],B,d.N,col,0,kp);
        v3::commit_copy();v3::wait_copy();__syncthreads();
    }
    for(int k=0;k<kp;k+=BK){
        int buf=ASYNC?(k/BK)&1:0;
        if constexpr(ASYNC){
            if(k+BK<kp){
                stage<BM,BK,true>(As[buf^1],A,row0+rows,row,k+BK,kp);
                stage<BN,BK,true>(Bs[buf^1],B,d.N,col,k+BK,kp);v3::commit_copy();
            }
        }else{
            stage<BM,BK,false>(As[0],A,row0+rows,row,k,kp);
            stage<BN,BK,false>(Bs[0],B,d.N,col,k,kp);__syncthreads();
        }
        #pragma unroll
        for(int kk=0;kk<BK/32;++kk){
            auto a0=v4_int::a_load<true>(As[buf]+kk*BM*8,wr,lane);
            auto a1=v4_int::a_load<true>(As[buf]+kk*BM*8,wr+16,lane);
            #pragma unroll
            for(int j=0;j<4;++j){
                auto b=v4_int::b_load<true>(Bs[buf]+kk*BN*8,wc+j*8,lane);
                v3::mma_i(acc[0][j],a0,b);v3::mma_i(acc[1][j],a1,b);
            }
        }
        if constexpr(ASYNC){if(k+BK<kp)v3::wait_copy();}
        __syncthreads();
    }
    #pragma unroll
    for(int a=0;a<2;++a)for(int n=0;n<4;++n)for(int z=0;z<4;++z){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        if(i<rows&&j<d.N)out[(int64_t(mod)*rows+i)*d.N+j]=acc[a][n][z];
    }
}
template<int BM,int BN,int BK,bool ASYNC,bool OLD>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,bool safe){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<32||d.K>65536||
       std::min(d.M,d.N)<16||2.0*d.M*d.N*d.K<2e8||
       !std::isfinite(d.tol)||d.tol<1e-13||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||(d.typeC==PP_FP32&&d.tol<1e-6)||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta))return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    const int kp=divup(d.K,BK)*BK;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    v2::Packed p(st);v2::Temp info(st),partial(st);
    size_t es=size_t(d.M+d.N)*sizeof(int);
    if(!p.scales.get(es)||!info.get(2*sizeof(int)))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+d.M;
    int* dev=static_cast<int*>(info.p);int host[2]={0,1};
    // Conservative bound rather than a trial pack. Plan before large allocation.
    double eps=d.tol/(safe?32:8);
    if(cudaMemsetAsync(dev,0,2*sizeof(int),st)!=cudaSuccess)return false;
    analyze<<<d.M,256,0,st>>>(d,A,p.ea,dev,true,eps);
    analyze<<<d.N,256,0,st>>>(d,B,p.eb,dev,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,sizeof(host),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaStreamSynchronize(st)!=cudaSuccess)return false;
    if(host[1]||host[0]>52){if(trace)std::fprintf(stderr,"PP_GEMM r4_reject reason=range_or_q q=%d flag=%d\n",host[0],host[1]);return false;}
    int q=std::max(8,host[0]);r3::Plan plan{};
    if(!r3::choose_plan(d.K,q,plan)){if(trace)std::fprintf(stderr,"PP_GEMM r4_reject reason=moduli q=%d\n",q);return false;}
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp;
    if(pa>BUDGET||pb>BUDGET-pa||es+8>BUDGET-pa-pb)return false;
    size_t rb=size_t(plan.n)*d.N*sizeof(int);
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-8)/rb;
    if(cap<size_t(d.M))cap=cap/BM*BM;
    if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));
    if(!p.a.get(pa)||!p.b.get(pb)||!partial.get(size_t(rows)*rb))return false;
    pack<<<d.M,256,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,true,plan.n,q,kp);
    pack<<<d.N,256,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    const char* label=OLD?"r4_adaptive_old":safe?"r4_crt_safe":ASYNC?(BK==128?"r4_crt_bk128":"r4_crt_async"):"r4_crt_sync";
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r4 q=%d moduli=%d slab_rows=%d tile=%dx%dx%d eps=%.17g scratch=%zu\n",q,plan.n,rows,BM,BN,BK,eps,size_t(rows)*rb);
    for(int r=0;r<d.M;r+=rows){
        int count=std::min(rows,d.M-r);
        if constexpr(OLD)r3::residue_gemm64<true,false><<<dim3(divup(d.N,64),divup(count,64),plan.n),256,0,st>>>(
            d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),kp,r,count,
            static_cast<int*>(partial.p),C,p.ea,p.eb,q);
        else int8_engine<BM,BN,BK,ASYNC><<<dim3(divup(d.N,BN),divup(count,BM),plan.n),(BM*BN/1024)*32,0,st>>>(
            d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),kp,r,count,static_cast<int*>(partial.p));
        int64_t elements=int64_t(count)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(elements+255)/256)),256,0,st>>>(
            d,static_cast<const int*>(partial.p),C,p.ea,p.eb,plan,r,count);
    }
    return true;
}
// E4M3 guarded experiment. Per-vector power-of-two scaling; data checked,
// not expected to satisfy all 1e-2 inputs. Full FP32 accumulation with guard.
__global__ void pack_fp8(pp_gemm_desc d,const void* src,signed char* dst,int* exps,int* flag,bool isA,int kp,double eps){
    int r=blockIdx.x,t=threadIdx.x,lane=t%32,w=t/32;
    __shared__ double red[3][8];__shared__ int e;
    double mx=0;bool bad=false;
    for(int k=t;k<d.K;k+=256){double x=v2::operand(d,src,isA,0,r,k);if(isfinite(x))mx=fmax(mx,fabs(x));else bad=true;}
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)red[0][w]=mx;__syncthreads();
    if(t==0){double m=0;for(int i=0;i<8;++i)m=fmax(m,red[0][i]);int p=0;if(m)frexp(m,&p);e=p-8;exps[r]=e;}
    __syncthreads();
    if(e<-450||e>450){if(t==0)atomicOr(flag,1);return;}
    double norm=0,loss=0;
    for(int k=t;k<kp;k+=256){
        double x=k<d.K?v2::operand(d,src,isA,0,r,k):0;
        double v=isfinite(x)?scalbn(x,-e):0;
        __nv_fp8_e4m3 f{float(v)};
        dst[int64_t(r)*kp+k]=static_cast<signed char>(f.__x);
        double z=v-double(float(f));norm=fma(v,v,norm);loss=fma(z,z,loss);
    }
    norm=ppg::warp_sum(norm);loss=ppg::warp_sum(loss);
    if(lane==0){red[1][w]=norm;red[2][w]=loss;}__syncthreads();
    if(t==0){double n=0,l=0;for(int i=0;i<8;++i){n+=red[1][i];l+=red[2][i];}if(!isfinite(n)||!isfinite(l)||l>eps*eps*n)bad=true;}
    if(bad)atomicOr(flag,1);
}
__device__ __forceinline__ void mma8(float (&c)[4],v3::ARegs a,v3::BRegs b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
      :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}
__global__ void fp8_engine(pp_gemm_desc d,const signed char* A,const signed char* B,void* C,const int* ea,const int* eb,int kp){
    constexpr int BM=64,BN=64,BK=64;
    __shared__ __align__(16) unsigned As[BM*BK/4],Bs[BN*BK/4];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*32,wc=w%2*32;
    int row=blockIdx.y*BM,col=blockIdx.x*BN;
    float acc[2][4][4]={};
    for(int k=0;k<kp;k+=BK){
        stage<BM,BK,false>(As,A,d.M,row,k,kp);stage<BN,BK,false>(Bs,B,d.N,col,k,kp);__syncthreads();
        #pragma unroll
        for(int kk=0;kk<BK/32;++kk){
            auto a0=v4_int::a_load<true>(As+kk*BM*8,wr,lane);
            auto a1=v4_int::a_load<true>(As+kk*BM*8,wr+16,lane);
            #pragma unroll
            for(int j=0;j<4;++j){auto b=v4_int::b_load<true>(Bs+kk*BN*8,wc+j*8,lane);mma8(acc[0][j],a0,b);mma8(acc[1][j],a1,b);}
        }
        __syncthreads();
    }
    #pragma unroll
    for(int a=0;a<2;++a)for(int n=0;n<4;++n)for(int z=0;z<4;++z){
        int i=row+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,0,i,j,scalbn(double(acc[a][n][z]),ea[i]+eb[j]));
    }
}
bool fp8(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.tol<0.005||!std::isfinite(d.tol)||
       d.K<64||d.K>16384||std::min(d.M,d.N)<64||2.0*d.M*d.N*d.K<2e8)return false;
    double ku=d.K*0x1p-24,gamma=ku/(1-ku),eps=d.tol*0.25;
    if(2*eps+eps*eps+4*gamma>=d.tol)return false;
    int kp=divup(d.K,64)*64;
    size_t pa=size_t(d.M)*kp,pb=size_t(d.N)*kp,es=size_t(d.M+d.N)*sizeof(int);
    if(pa+pb+es+4>v2::MAX_TEMP)return false;
    v2::Packed p(st);if(!p.a.get(pa)||!p.b.get(pb)||!p.scales.get(es)||!p.flag.get(sizeof(int)))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+d.M;
    int* flag=static_cast<int*>(p.flag.p);int host=1;
    if(cudaMemsetAsync(flag,0,sizeof(int),st)!=cudaSuccess)return false;
    pack_fp8<<<d.M,256,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,flag,true,kp,eps);
    pack_fp8<<<d.N,256,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,flag,false,kp,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,flag,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path("r4_fp8_direct");
    fp8_engine<<<dim3(divup(d.N,64),divup(d.M,64)),128,0,st>>>(d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),C,p.ea,p.eb,kp);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r4_adaptive_old"))return crt<64,64,32,true,true>(d,A,B,C,st,false);
    if(same(mode,"r4_crt"))return crt<128,64,64,true,false>(d,A,B,C,st,false);
    if(same(mode,"r4_crt_sync"))return crt<128,64,64,false,false>(d,A,B,C,st,false);
    if(same(mode,"r4_crt_bk128"))return crt<128,64,128,true,false>(d,A,B,C,st,false);
    if(same(mode,"r4_crt_safe"))return crt<128,64,64,true,false>(d,A,B,C,st,true);
    if(same(mode,"r4_fp8"))return fp8(d,A,B,C,st);
    if(same(mode,"r4_keep"))return r3::keep(d,A,B,C,st);
    return false;
}
}
