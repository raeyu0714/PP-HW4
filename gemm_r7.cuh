// R7 isolated engine experiments; no change to default policy.
namespace r7 {
template<bool PRODUCER,bool PREFETCH,bool FP8,int P>
__global__ void engine(pp_gemm_desc d,const signed char* A,const signed char* B,int kp,int row0,int rows,typename std::conditional<FP8,float,int>::type* out){
    constexpr int S=2,BM=128,BN=64,BK=64,AS=BM*BK,BS=BN*BK;
    __shared__ __align__(16) unsigned As[S][AS/4],Bs[S][BS/4];
    int t=threadIdx.x,lane=t&31,w=t>>5,wr=(w/2)*32,wc=(w%2)*32;
    int local=blockIdx.y*BM,row=row0+local,col=blockIdx.x*BN,term=blockIdx.z,ap=term,bp=term;
    if constexpr(FP8){ap=(term==2||term==3);bp=(term==1||term==3);}
    A+=int64_t(ap)*d.M*kp;B+=int64_t(bp)*d.N*kp;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int r=(t&255)/4,j=(t&3)*16,kj=j&31;
    unsigned oa=(j/32)*BM*32+r*32+((kj/16)^((r>>2)&1))*16;
    unsigned ob=(j/32)*BN*32+r*32+((kj/16)^((r>>2)&1))*16;
    const signed char* ga=A+int64_t(row+r)*kp+j,*gb=B+int64_t(col+r)*kp+j;
    // Two contiguous 16B transfers per A thread, one per B thread.
    auto stage=[&](int slot,int k){
        if constexpr(PRODUCER){
            if(t>=256){
                int pt=t-256;
                for(int x=pt;x<768;x+=64){
                    bool a=x<512;int z=a?x:x-512,rr=z/4,jj=(z&3)*16,R=a?BM:BN;
                    unsigned dst=(a?sa+slot*AS:sb+slot*BS)+(jj/32)*R*32+rr*32+(((jj&31)/16)^((rr>>2)&1))*16;
                    const signed char* g=(a?A+int64_t(row+rr)*kp:B+int64_t(col+rr)*kp)+k+jj;
                    r6::cp16(dst,g);
                }
                v3::commit_copy();
            }
        }else{
            r6::cp16(sa+slot*AS+oa,ga+k);r6::cp16(sa+slot*AS+oa+64*32,ga+int64_t(64)*kp+k);
            r6::cp16(sb+slot*BS+ob,gb+k);v3::commit_copy();
        }
    };
    int ar=wr+(lane&15),ak=(lane>>4)*16;
    unsigned af=ar*32+((ak/16)^((ar>>2)&1))*16;
    int br=wc+(lane&7),bk=((lane>>3)&1)*16;
    br+=(lane>>4)*8;
    unsigned bf=br*32+((bk/16)^((br>>2)&1))*16;
    using Acc=typename std::conditional<FP8,float,int>::type;
    Acc acc[2][4][4]={};int tiles=kp/BK;
    stage(0,0);
    if(!PRODUCER||t>=256)v3::wait_copy();
    __syncthreads();
    for(int tile=0;tile<tiles;tile++){
        int buf=tile%S,next=tile+S-1;
        if(next<tiles)stage(next%S,next*BK);
        if(!PRODUCER||t<256){
            #pragma unroll
            for(int kk=0;kk<2;kk++){
                unsigned aa=sa+buf*AS+kk*BM*32+af,bb=sb+buf*BS+kk*BN*32+bf;
                auto a0=r6::frag_a(aa),a1=r6::frag_a(aa+16*32);
                auto apply=[&](int n,v3::ARegs b){
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    if constexpr(FP8){
                        r4::mma8(acc[0][2*n],a0,b0);r4::mma8(acc[1][2*n],a1,b0);
                        r4::mma8(acc[0][2*n+1],a0,b1);r4::mma8(acc[1][2*n+1],a1,b1);
                    }else{
                        v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                        v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                    }
                };
                if constexpr(PREFETCH){
                    auto b01=r6::frag_a(bb),b23=r6::frag_a(bb+16*32);
                    apply(0,b01);apply(1,b23);
                }else{
                    apply(0,r6::frag_a(bb));apply(1,r6::frag_a(bb+16*32));
                }
            }
        }
        if(!PRODUCER||t>=256)v3::wait_copy();
        __syncthreads();
    }
    if(PRODUCER&&t>=256)return;
    #pragma unroll
    for(int a=0;a<2;a++)for(int n=0;n<4;n++)for(int z=0;z<4;z++){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),jout=col+wc+8*n+(lane%4)*2+(z&1);
        out[(int64_t(term)*rows+i)*d.N+jout]=acc[a][n][z];
    }
}
template<bool PRODUCER,bool PREFETCH>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||d.batch!=1||d.K<64||d.K>65536||
        d.M%128||d.N%64||!std::isfinite(d.tol)||d.tol<1e-13||d.tol>=1e-5||
        (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||(d.typeC==PP_FP32&&d.tol<1e-6)||
        !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=256ull<<20;
    int kp=divup(d.K,64)*64;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    size_t es=r5::align256(size_t(d.M+d.N)*4);
    v2::Temp scales(st),info(st);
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
    if(!r5::reserve(total,st))return false;buf=r5::arena;
    auto* a=static_cast<signed char*>(buf);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
    r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
    if(cudaGetLastError()!=cudaSuccess)return false;
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r7 q=%d moduli=%d slab_rows=%d producer=%d prefetch=%d scratch=%zu\n",q,plan.n,rows,int(PRODUCER),int(PREFETCH),size_t(rows)*rb);
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        engine<PRODUCER,PREFETCH,false,0><<<dim3(d.N/64,n/128,plan.n),PRODUCER?320:256,0,st>>>(d,a,b,kp,r,n,partial);
        int64_t elements=int64_t(n)*d.N;
        r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(elements+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}

// Two E4M3 planes: x = 2^e (H/256 + L/4096 + error).
// Norms measured on GPU. The omitted low-low product is bounded separately.
__global__ void fp8_pack(pp_gemm_desc d,const void* src,signed char* dst,int* exp,
                          unsigned long long* stat,int* bad,bool isA,int kp){
    int r=blockIdx.x,t=threadIdx.x,l=t&31,w=t>>5,nr=isA?d.M:d.N;
    __shared__ double red[3][8];__shared__ int e;
    double mx=0;bool invalid=false;
    for(int k=t;k<d.K;k+=256){double x=v2::operand(d,src,isA,0,r,k);if(isfinite(x))mx=fmax(mx,fabs(x));else invalid=true;}
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(l==0)red[0][w]=mx;__syncthreads();
    if(t==0){double m=0;for(int i=0;i<8;i++)m=fmax(m,red[0][i]);int z=0;if(m)frexp(m,&z);e=z;exp[r]=z;}
    __syncthreads();
    if(e<-450||e>450){if(t==0)atomicOr(bad,1);return;}
    double norm=0,err=0,low=0;
    int64_t plane=int64_t(nr)*kp,off=int64_t(r)*kp;
    for(int k=t;k<kp;k+=256){
        double x=k<d.K?v2::operand(d,src,isA,0,r,k):0,z=isfinite(x)?scalbn(x,-e):0;
        __nv_fp8_e4m3 hi{float(z*256)};
        double hv=double(float(hi))/256;
        __nv_fp8_e4m3 lo{float((z-hv)*4096)};
        double lv=double(float(lo))/4096,delta=z-hv-lv;
        dst[off+k]=static_cast<signed char>(hi.__x);dst[plane+off+k]=static_cast<signed char>(lo.__x);
        norm=fma(z,z,norm);err=fma(delta,delta,err);low=fma(lv,lv,low);
    }
    norm=ppg::warp_sum(norm);err=ppg::warp_sum(err);low=ppg::warp_sum(low);
    if(l==0){red[0][w]=norm;red[1][w]=err;red[2][w]=low;}__syncthreads();
    if(t==0){
        double n=0,a=0,b=0;for(int i=0;i<8;i++){n+=red[0][i];a+=red[1][i];b+=red[2][i];}
        if(!isfinite(n)||!isfinite(a)||!isfinite(b))invalid=true;
        else if(n>0){atomicMax(stat,static_cast<unsigned long long>(__double_as_longlong(sqrt(a/n))));
                     atomicMax(stat+1,static_cast<unsigned long long>(__double_as_longlong(sqrt(b/n))));}
    }
    if(invalid)atomicOr(bad,1);
}
template<int TERMS>
__global__ void fp8_finish(pp_gemm_desc d,const float* raw,void* C,const int* ea,const int* eb,int r0,int rows){
    int64_t n=int64_t(rows)*d.N;
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(gridDim.x)*blockDim.x){
        double s=double(raw[i])*0x1p-16+(double(raw[n+i])+double(raw[2*n+i]))*0x1p-20;
        if constexpr(TERMS==4)s+=double(raw[3*n+i])*0x1p-24;
        int r=r0+int(i/d.N),c=int(i%d.N);
        ppg::finish(d,C,0,r,c,scalbn(s,ea[r]+eb[c]));
    }
}
template<int TERMS>
bool fp8_residual(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%128||d.N%64||
       d.K<64||d.K>16384||!std::isfinite(d.tol)||d.tol<1e-5||d.tol>=.1||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||!std::isfinite(d.alpha)||!std::isfinite(d.beta)||
       2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30;
    int kp=divup(d.K,64)*64;size_t ra=d.M,rb=d.N,pa=2*ra*kp,pb=2*rb*kp,rs=size_t(TERMS)*d.N*4;
    size_t extra=(ra+rb)*4+36;
    if(pa+pb+extra>BUDGET)return false;
    size_t cap=std::min(size_t(256ull<<20),BUDGET-pa-pb-extra)/rs;
    if(cap<size_t(d.M))cap=cap/128*128;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));
    v2::Packed p(st);v2::Temp stats(st),partial(st);
    if(!p.a.get(pa)||!p.b.get(pb)||!p.scales.get((ra+rb)*4)||!p.flag.get(4)||!stats.get(32)||!partial.get(size_t(rows)*rs))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+d.M;
    auto* f=static_cast<int*>(p.flag.p);auto* s=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(f,0,4,st)!=cudaSuccess||cudaMemsetAsync(s,0,32,st)!=cudaSuccess)return false;
    fp8_pack<<<d.M,256,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,s,f,true,kp);
    fp8_pack<<<d.N,256,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,s+2,f,false,kp);
    int bad=1;unsigned long long bits[4];double ratio[4];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,f,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
        cudaMemcpyAsync(bits,s,32,cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    std::memcpy(ratio,bits,sizeof(bits));double ua=ratio[0],la=ratio[1],ub=ratio[2],lb=ratio[3];
    double ha=1+ua+la,hb=1+ub+lb,ku=d.K*0x1p-24;
    double accum=(4*ku/(1-ku))*(ha*hb+ha*lb+la*hb+(TERMS==4?la*lb:0));
    double bound=ua+ub+ua*ub+(TERMS==3?la*lb:0)+accum+2e-7;
    if(trace)std::fprintf(stderr,"PP_GEMM r7 fp8 terms=%d bound=%.17g omitted=%.17g accumulation=%.17g\n",TERMS,bound,la*lb,accum);
    if(!std::isfinite(bound)||bound>d.tol*.9)return false;
    log_path(TERMS==3?"r7_fp8_3":"r7_fp8_4");
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        engine<false,true,true,TERMS><<<dim3(d.N/64,n/128,TERMS),256,0,st>>>(d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),kp,r,n,static_cast<float*>(partial.p));
        int64_t count=int64_t(n)*d.N;
        fp8_finish<TERMS><<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,static_cast<const float*>(partial.p),C,p.ea,p.eb,r,n);
    }
    return true;
}
template<int SEG>
__global__ void mixed128(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C,
    int64_t lda,int64_t ldb,int64_t sa,int64_t sb,const int* ea,const int* eb){
    constexpr int BM=128,BN=32,P=2,S=2,J=2,DEG=2;constexpr bool ASYNC=true,BF=false;
    __shared__ __align__(16) unsigned As[S][P*BM*16],Bs[S][P*BN*16];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*32,wc=w%2*16;
    int b=blockIdx.z,row,col;v4_float::coords<BM,BN,true>(d,row,col);
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    float acc[2][DEG][J][4]={};
    double sum[2][J][4]={};
    if constexpr(ASYNC){
        v4_float::stage<BM,P,true>(As[0],A,d.M,d.K,row,0,b,lda,sa,pa);
        v4_float::stage<BN,P,true>(Bs[0],B,d.N,d.K,col,0,b,ldb,sb,pb);
        v3::commit_copy();v3::wait_copy();__syncthreads();
    }
    for(int k0=0;k0<d.K;k0+=32){
        int buf=ASYNC?(k0/32)&1:0;
        if constexpr(ASYNC){
            if(k0+32<d.K){
                v4_float::stage<BM,P,true>(As[buf^1],A,d.M,d.K,row,k0+32,b,lda,sa,pa);
                v4_float::stage<BN,P,true>(Bs[buf^1],B,d.N,d.K,col,k0+32,b,ldb,sb,pb);
                v3::commit_copy();
            }
        }else{
            v4_float::stage<BM,P,false>(As[0],A,d.M,d.K,row,k0,b,lda,sa,pa);
            v4_float::stage<BN,P,false>(Bs[0],B,d.N,d.K,col,k0,b,ldb,sb,pb);
            __syncthreads();
        }
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a00=v3::load_a<true,true>(As[buf],wr,kk*8,lane),a10=v3::load_a<true,true>(As[buf],wr+16,kk*8,lane);
            auto a01=v3::load_a<true,true>(As[buf]+BM*16,wr,kk*8,lane),a11=v3::load_a<true,true>(As[buf]+BM*16,wr+16,kk*8,lane);
            #pragma unroll
            for(int j=0;j<J;j++){
                auto b0=v3::load_b<true,true>(Bs[buf],wc+8*j,kk*8,lane);
                auto b1=v3::load_b<true,true>(Bs[buf]+BN*16,wc+8*j,kk*8,lane);
                v3::mma_f<false>(acc[0][0][j],a00,b0);v3::mma_f<false>(acc[1][0][j],a10,b0);
                v3::mma_f<false>(acc[0][1][j],a00,b1);v3::mma_f<false>(acc[1][1][j],a10,b1);
                v3::mma_f<false>(acc[0][1][j],a01,b0);v3::mma_f<false>(acc[1][1][j],a11,b0);
            }
        }
        if((k0+32)%SEG==0||k0+32>=d.K){
            #pragma unroll
            for(int m=0;m<2;m++)for(int j=0;j<J;j++)for(int z=0;z<4;z++){
                sum[m][j][z]+=double(acc[m][0][j][z])+double(acc[m][1][j][z])*0x1p-10;
                acc[m][0][j][z]=0;acc[m][1][j][z]=0;
            }
        }
        if constexpr(ASYNC){if(k0+32<d.K)v3::wait_copy();}
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<2;m++)for(int j=0;j<J;j++)for(int z=0;z<4;z++){
        int i=row+wr+16*m+lane/4+(z>=2?8:0),c=col+wc+j*8+(lane%4)*2+(z&1);
        if(i<d.M&&c<d.N)ppg::finish(d,C,b,i,c,scalbn(sum[m][j][z],ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+c]));
    }
}
template<int SEG>
bool mixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    constexpr int P=2;
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.tol<1e-5||d.tol>=.005||!std::isfinite(d.tol)||std::min(d.M,d.N)<64||d.K<64||2.0*d.M*d.N*d.K<2e8)return false;
    double budget=std::min(0.000001,d.tol/16);
    v2::Packed p(st);size_t ra=size_t(d.M)*d.batch,rb=size_t(d.N)*d.batch;
    if(ra>2147483647ull||rb>2147483647ull||ra+rb>v2::MAX_TEMP/(size_t(d.K)*P*2+sizeof(int)))return false;
    if(!p.a.get(ra*d.K*P*2)||!p.b.get(rb*d.K*P*2)||!p.scales.get((ra+rb)*sizeof(int))||!p.flag.get(sizeof(int)))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;int* bad=static_cast<int*>(p.flag.p);int host=1;
    if(cudaMemsetAsync(bad,0,sizeof(int),st)!=cudaSuccess)return false;
    r1_a2::pack_fast<P><<<unsigned(ra),256,0,st>>>(d,A,static_cast<__half*>(p.a.p),p.ea,bad,true,budget);
    r1_a2::pack_fast<P><<<unsigned(rb),256,0,st>>>(d,B,static_cast<__half*>(p.b.p),p.eb,bad,false,budget);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,bad,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(label);mixed128<SEG><<<dim3(divup(d.N,32),divup(d.M,128),d.batch),256,0,st>>>(d,static_cast<const uint16_t*>(p.a.p),static_cast<const uint16_t*>(p.b.p),C,d.K,d.K,int64_t(d.M)*d.K,int64_t(d.N)*d.K,p.ea,p.eb);
    return true;
}

bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r7_prefetch"))return crt<false,true>(d,A,B,C,st,"r7_prefetch");
    if(same(mode,"r7_producer"))return crt<true,false>(d,A,B,C,st,"r7_producer");
    if(same(mode,"r7_producer_prefetch"))return crt<true,true>(d,A,B,C,st,"r7_producer_prefetch");
    if(same(mode,"r7_fp8_3"))return fp8_residual<3>(d,A,B,C,st);
    if(same(mode,"r7_fp8_4"))return fp8_residual<4>(d,A,B,C,st);
    if(same(mode,"r7_mixed64"))return mixed<64>(d,A,B,C,st,"r7_mixed64");
    if(same(mode,"r7_mixed128"))return mixed<128>(d,A,B,C,st,"r7_mixed128");
    return false;
}
} // namespace r7
