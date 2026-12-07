// R2 opt-in research candidates. Default remains frozen R1; no promotion before validation.
namespace r2_a1 {
template<bool BF>
__global__ void native64x128(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C,
                           int64_t lda,int64_t ldb,int64_t sa,int64_t sb){
    __shared__ __align__(16) unsigned As[2][64*16],Bs[2][128*16];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=(w/4)*32,wc=(w%4)*32;
    int b=blockIdx.z,row,col;v4_float::coords<64,128,true>(d,row,col);
    float acc[2][4][4]={};
    v4_float::stage<64,1,true>(As[0],A,d.M,d.K,row,0,b,lda,sa,0);
    v4_float::stage<128,1,true>(Bs[0],B,d.N,d.K,col,0,b,ldb,sb,0);
    v3::commit_copy();v3::wait_copy();__syncthreads();
    for(int k=0;k<d.K;k+=32){
        int buf=(k/32)&1;
        if(k+32<d.K){
            v4_float::stage<64,1,true>(As[buf^1],A,d.M,d.K,row,k+32,b,lda,sa,0);
            v4_float::stage<128,1,true>(Bs[buf^1],B,d.N,d.K,col,k+32,b,ldb,sb,0);
            v3::commit_copy();
        }
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            auto a0=v3::load_a<true,true>(As[buf],wr,kk*8,lane);
            auto a1=v3::load_a<true,true>(As[buf],wr+16,kk*8,lane);
            #pragma unroll
            for(int j=0;j<4;j++){
                auto z=v3::load_b<true,true>(Bs[buf],wc+8*j,kk*8,lane);
                v3::mma_f<BF>(acc[0][j],a0,z);
                v3::mma_f<BF>(acc[1][j],a1,z);
            }
        }
        if(k+32<d.K)v3::wait_copy();
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<2;m++)for(int j=0;j<4;j++)for(int z=0;z<4;z++){
        int i=row+wr+16*m+lane/4+(z>=2?8:0),c=col+wc+8*j+(lane%4)*2+(z&1);
        if(i<d.M&&c<d.N)ppg::finish(d,C,b,i,c,acc[m][j][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_async64"))return false;
    bool low=d.typeAB==PP_FP16||d.typeAB==PP_BF16;
    if(!low||d.batch!=1||d.tol<0.005||std::min(d.M,d.N)<64||d.K<128)return false;
    if(d.opA!=PP_OP_N&&d.opB==PP_OP_N&&2.0*d.M*d.N*d.K<32e9)return false;
    if(same(mode,"r1_async64"))return v4_float::native<64,true,true>(d,A,B,C,st,"r1_async64");
    v3::Native p(st);if(!p.prepare(d,A,B,st))return false;
    log_path("r2_native64x128");
    dim3 grid(divup(d.N,128),divup(d.M,64),d.batch);
    if(d.typeAB==PP_FP16)native64x128<false><<<grid,256,0,st>>>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb);
    else native64x128<true><<<grid,256,0,st>>>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb);
    return true;
}
}


namespace r2_a2 {
template<int P>
__global__ void pack_dual_guard(pp_gemm_desc d,const void* src,__half* dst,int* exps,int* bad,bool isA,double strict_budget,double relax_budget){
    int nr=isA?d.M:d.N,b=blockIdx.x/nr,r=blockIdx.x%nr,t=threadIdx.x,lane=t%32,w=t/32;
    int64_t plane=int64_t(nr)*d.batch*d.K,base=int64_t(blockIdx.x)*d.K;
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N;
    int64_t off=isA?ppg::ai(d,b,r,0):ppg::bi(d,b,0,r);
    bool fp32=d.typeAB==PP_FP32;
    int width=fp32?4:2;
    uintptr_t ptr=reinterpret_cast<uintptr_t>(src)+off*(fp32?4:8);
    bool vector=cont&&((ptr&15)==0);
    __shared__ double temp[3][8];
    __shared__ int exponent;
    double mx=0;bool fail=false;
    for(int k=t*(vector?width:1);k<d.K;k+=256*(vector?width:1)){
        double x[4];int n=vector?min(width,d.K-k):1;
        if(vector&&n==width){
            if(fp32){auto v=*reinterpret_cast<const float4*>(static_cast<const float*>(src)+off+k);x[0]=v.x;x[1]=v.y;x[2]=v.z;x[3]=v.w;}
            else{auto v=*reinterpret_cast<const double2*>(static_cast<const double*>(src)+off+k);x[0]=v.x;x[1]=v.y;}
        }else for(int j=0;j<n;j++)x[j]=v2::operand(d,src,isA,b,r,k+j);
        for(int j=0;j<n;j++){if(!isfinite(x[j]))fail=true;else mx=fmax(mx,fabs(x[j]));}
    }
    for(int s=16;s;s/=2)mx=fmax(mx,__shfl_down_sync(0xffffffff,mx,s));
    if(lane==0)temp[0][w]=mx;
    __syncthreads();
    if(t==0){double m=0;for(int i=0;i<8;i++)m=fmax(m,temp[0][i]);int e=0;if(m!=0)frexp(m,&e);exponent=e;exps[blockIdx.x]=e;}
    __syncthreads();
    double norm=0,loss=0;
    for(int k=t*(vector?width:1);k<d.K;k+=256*(vector?width:1)){
        double x[4];int n=vector?min(width,d.K-k):1;
        if(vector&&n==width){
            if(fp32){auto v=*reinterpret_cast<const float4*>(static_cast<const float*>(src)+off+k);x[0]=v.x;x[1]=v.y;x[2]=v.z;x[3]=v.w;}
            else{auto v=*reinterpret_cast<const double2*>(static_cast<const double*>(src)+off+k);x[0]=v.x;x[1]=v.y;}
        }else for(int j=0;j<n;j++)x[j]=v2::operand(d,src,isA,b,r,k+j);
        for(int j=0;j<n;j++){
            double v=isfinite(x[j])?scalbn(x[j],-exponent):0;
            __half h=__double2half(v);dst[base+k+j]=h;double recon=__half2float(h);
            if constexpr(P==2){__half l=__double2half((v-recon)*1024.0);dst[plane+base+k+j]=l;recon+=double(__half2float(l))/1024.0;}
            double e=v-recon;norm=fma(v,v,norm);loss=fma(e,e,loss);
        }
    }
    norm=ppg::warp_sum(norm);loss=ppg::warp_sum(loss);
    if(lane==0){temp[1][w]=norm;temp[2][w]=loss;}__syncthreads();
    int bits=fail?3:0;
    if(t==0){double n=0,e=0;for(int i=0;i<8;i++){n+=temp[1][i];e+=temp[2][i];}
        if(e>strict_budget*strict_budget*n)bits|=1;
        if(e>relax_budget*relax_budget*n)bits|=2;
    }
    if(bits)atomicOr(bad,bits);
}

bool dispatch(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.tol<0.001||std::min(d.M,d.N)<16||
       d.batch!=1||2.0*d.M*d.N*d.K<2e8)return false;
    const double strict=std::min(0.0005,d.tol/16),relax=std::min(0.0005,d.tol*0.34);
    const auto seg_ok=[&](int seg){double ku=seg*0x1p-24;return 2*relax+relax*relax+4*ku/(1-ku)+2e-7<d.tol;};
    v2::Packed p(st);size_t ra=size_t(d.M),rb=size_t(d.N);
    if(ra+rb>v2::MAX_TEMP/(size_t(d.K)*2+sizeof(int)))return false;
    if(!p.a.get(ra*d.K*2)||!p.b.get(rb*d.K*2)||!p.scales.get((ra+rb)*sizeof(int))||!p.flag.get(sizeof(int)))return false;
    p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;
    int* bad=static_cast<int*>(p.flag.p);int host=3;
    if(cudaMemsetAsync(bad,0,sizeof(int),st)!=cudaSuccess)return false;
    pack_dual_guard<1><<<unsigned(ra),256,0,st>>>(d,A,static_cast<__half*>(p.a.p),p.ea,bad,true,strict,relax);
    pack_dual_guard<1><<<unsigned(rb),256,0,st>>>(d,B,static_cast<__half*>(p.b.p),p.eb,bad,false,strict,relax);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,bad,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess)return false;
    if(trace)std::fprintf(stderr,"PP_GEMM r2_pack_guard flags=%d\n",host);
    const int64_t sa=int64_t(d.M)*d.K,sb=int64_t(d.N)*d.K;
    if(!(host&1)){log_path("r2_pack_once_full");v4_float::launch<32,1,false,true,true,0>(d,p.a.p,p.b.p,C,d.K,d.K,sa,sb,p.ea,p.eb,st);return true;}
    if(!(host&2)&&seg_ok(256)){log_path("r2_pack_once_seg256");v4_float::launch<32,1,false,true,true,256>(d,p.a.p,p.b.p,C,d.K,d.K,sa,sb,p.ea,p.eb,st);return true;}
    if(!(host&2)&&seg_ok(128)){log_path("r2_pack_once_seg128");v4_float::launch<32,1,false,true,true,128>(d,p.a.p,p.b.p,C,d.K,d.K,sa,sb,p.ea,p.eb,st);return true;}
    return false;
}
}


namespace r2_int {
template<int P,bool COMPACT>
__device__ __forceinline__ void stage(unsigned* s,const signed char* g,int rows,int K,int r0,int k0,int batch,int64_t plane){
    constexpr int LD=COMPACT?8:16;
    for(int x=threadIdx.x;x<P*64;x+=blockDim.x){
        int p=x/64,r=(x/2)%32,k=(x&1)*16;
        unsigned* dst=v4_int::addr<COMPACT>(s+p*32*LD,r,k/4);
        if(r0+r<rows&&k0+k+16<=K){
            auto* src=g+p*plane+(int64_t(batch)*rows+r0+r)*K+k0+k;
            if((reinterpret_cast<uintptr_t>(src)&15)==0){
                v3::async16(dst,src);continue;
            }
        }
        auto* out=reinterpret_cast<signed char*>(dst);
        #pragma unroll
        for(int j=0;j<16;j++)out[j]=(r0+r<rows&&k0+k+j<K)?
            g[p*plane+(int64_t(batch)*rows+r0+r)*K+k0+k+j]:0;
    }
}
template<int P,bool STREAM_A>
__global__ void compact_async8(pp_gemm_desc d,const signed char* A,const signed char* B,void* C,const int* ea,const int* eb){
    constexpr int LD=8;
    __shared__ __align__(16) unsigned As[2][P*32*LD],Bs[2][P*32*LD];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/4*16,wc=w%4*8;
    int row=blockIdx.y*32,col=blockIdx.x*32,b=blockIdx.z;
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    int acc[P][1][4]={};
    stage<P,true>(As[0],A,d.M,d.K,row,0,b,pa);
    stage<P,true>(Bs[0],B,d.N,d.K,col,0,b,pb);
    v3::commit_copy();v3::wait_copy();__syncthreads();
    for(int k0=0;k0<d.K;k0+=32){
        int buf=(k0/32)&1;
        if(k0+32<d.K){
            stage<P,true>(As[buf^1],A,d.M,d.K,row,k0+32,b,pa);
            stage<P,true>(Bs[buf^1],B,d.N,d.K,col,k0+32,b,pb);
            v3::commit_copy();
        }
        if constexpr(STREAM_A){
            // Keep only one B column fragment set and one live A fragment.
            #pragma unroll
            for(int n=0;n<1;n++){
                v3::BRegs bf[P];
                #pragma unroll
                for(int j=0;j<P;j++)bf[j]=v4_int::b_load<true>(Bs[buf]+j*32*LD,wc+n*8,lane);
                #pragma unroll
                for(int i=0;i<P;i++){
                    auto af=v4_int::a_load<true>(As[buf]+i*32*LD,wr,lane);
                    #pragma unroll
                    for(int j=0;j<P-i;j++)v3::mma_i(acc[i+j][n],af,bf[j]);
                }
            }
        }else{
            v3::ARegs af[P];v3::BRegs bf[P][1];
            #pragma unroll
            for(int p=0;p<P;p++){
                af[p]=v4_int::a_load<true>(As[buf]+p*32*LD,wr,lane);
                bf[p][0]=v4_int::b_load<true>(Bs[buf]+p*32*LD,wc,lane);
            }
            #pragma unroll
            for(int n=0;n<1;n++)for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)
                v3::mma_i(acc[i+j][n],af[i],bf[j][n]);
        }
        if(k0+32<d.K)v3::wait_copy();
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<1;n++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),j=col+wc+n*8+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N){
            double val=0;
            #pragma unroll
            for(int q=P-1;q>=0;q--)val+=ldexp(double(acc[q][n][z]),-12-7*q);
            val=scalbn(val,ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+j]);
            ppg::finish(d,C,b,i,j,val);
        }
    }
}
template<int P,bool STREAM_A>
void launch8(pp_gemm_desc d,v2::Packed& p,void* C,cudaStream_t st){
    compact_async8<P,STREAM_A><<<dim3(divup(d.N,32),divup(d.M,32),d.batch),256,0,st>>>(d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),C,p.ea,p.eb);
}
template<bool FUSED,bool STREAM_A,bool KEEP_P6=false>
bool adaptive(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP64||d.tol<=0)return false;
    v2::Packed p(st);v2::Temp stats(st);
    const size_t ra=size_t(d.M)*d.batch,rb=size_t(d.N)*d.batch;
    const double eps=d.tol/32;
    if(ra>2147483647ull||rb>2147483647ull||ra+rb>v2::MAX_TEMP/(size_t(d.K)*8+sizeof(int)))return false;
    if(!stats.get(16*sizeof(unsigned long long)))return false;
    auto* ptr=static_cast<unsigned long long*>(stats.p);
    if(cudaMemsetAsync(ptr,0,16*sizeof(unsigned long long),st)!=cudaSuccess)return false;
    int bad=0;
    if constexpr(FUSED){
        if(!p.a.get(ra*d.K*8)||!p.b.get(rb*d.K*8)||!p.scales.get((ra+rb)*sizeof(int))||!p.flag.get(sizeof(int)))return false;
        p.ea=static_cast<int*>(p.scales.p);p.eb=p.ea+ra;
        int* flag=static_cast<int*>(p.flag.p);
        if(cudaMemsetAsync(flag,0,sizeof(int),st)!=cudaSuccess)return false;
        v4_int::pack_norm<<<unsigned(ra),128,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,ptr,flag,true,eps);
        v4_int::pack_norm<<<unsigned(rb),128,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,ptr+8,flag,false,eps);
        if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess)return false;
    }else{
        if(!p.prepare<8,true>(d,A,B,st,eps))return false;
        v3::digit_norms<<<unsigned(ra),128,0,st>>>(d,A,static_cast<const signed char*>(p.a.p),p.ea,ptr,true);
        v3::digit_norms<<<unsigned(rb),128,0,st>>>(d,B,static_cast<const signed char*>(p.b.p),p.eb,ptr+8,false);
    }
    unsigned long long bits[16];double ratios[16];
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(bits,ptr,sizeof(bits),cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    std::memcpy(ratios,bits,sizeof(bits));
    int chosen=0;
    for(int n=6;n<=8;n++){
        if(int64_t(n)*4096*d.K>2147483647ll)continue;
        double omitted=0;
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)if(i+j>=n)omitted+=ratios[i]*ratios[8+j];
        double bound=2*eps+eps*eps+omitted;
        if(std::isfinite(bound)&&bound<=d.tol/4){chosen=n;break;}
    }
    if(!chosen)return false;
    if(trace)std::fprintf(stderr,"PP_GEMM adaptive digits=%d\n",chosen);
    // Degree 6 did not improve in R1. Retain the existing compact kernel
    // using the same already-packed buffers; no second normalization pass.
    if constexpr(KEEP_P6){
        if(chosen==6){log_path("v4_fused_int6");v4_int::launch<6,false>(d,p,C,st);return true;}
    }
    log_path(STREAM_A?(chosen==6?"r2_int_async_stream_p6":chosen==7?"r2_int_async_stream_p7":"r2_int_async_stream_p8"):(chosen==6?"r2_int_async_p6":chosen==7?"r2_int_async_p7":"r2_int_async_p8"));
    if(chosen==6)launch8<6,STREAM_A>(d,p,C,st);
    else if(chosen==7)launch8<7,STREAM_A>(d,p,C,st);
    else launch8<8,STREAM_A>(d,p,C,st);
    return true;
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_stream"))return false;
    if(d.typeAB!=PP_FP64||d.tol>=1e-5||std::min(d.M,d.N)<64||2.0*d.M*d.N*d.K*d.batch<2e8)return false;
    return same(mode,"r1_stream")?adaptive<true,true>(d,A,B,C,st):adaptive<true,false>(d,A,B,C,st);
}
}


// Direct layout split-K experiment. No full input packing.
namespace r2_a7 {
// Direct physical-layout load: K-contiguous and row-contiguous cases
// both map consecutive lanes to consecutive source elements.
__device__ __forceinline__ void direct_stage(unsigned* sm,const uint16_t* src,
    pp_gemm_desc d,int row,int k0,int b,bool isA){
    bool cont=isA?d.opA==PP_OP_N:d.opB!=PP_OP_N;
    int rows=isA?d.M:d.N;
    for(int x=threadIdx.x;x<1024;x+=blockDim.x){
        int r=cont?x/32:x%32,k=cont?x%32:x/32;
        uint16_t value=0;
        if(row+r<rows&&k0+k<d.K)
            value=src[isA?ppg::ai(d,b,row+r,k0+k):ppg::bi(d,b,k0+k,row+r)];
        reinterpret_cast<uint16_t*>(v3::addr<true>(sm,r,k/2))[k&1]=value;
    }
}

template<bool BF>
__global__ void split_direct(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,double* out,
                             int split){
    __shared__ __align__(16) unsigned As[32*16],Bs[32*16];
    int t=threadIdx.x,lane=t%32,w=t/32,wr=w/2*16,wc=w%2*16;
    int b=blockIdx.z/split,s=blockIdx.z%split,row=blockIdx.y*32,col=blockIdx.x*32;
    int tiles=(d.K+31)/32,lo=int(int64_t(tiles)*s/split)*32,hi=int(int64_t(tiles)*(s+1)/split)*32;
    float acc[2][4]={};
    for(int k=lo;k<hi;k+=32){
        direct_stage(As,A,d,row,k,b,true);
        direct_stage(Bs,B,d,col,k,b,false);
        __syncthreads();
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
        if(i<d.M&&j<d.N)out[((int64_t(b)*split+s)*d.M+i)*d.N+j]=double(acc[n][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_split8"))return false;
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.tol<0.005||d.K<512||!workspace)return false;
    int64_t blocks=int64_t(divup(d.M,32))*divup(d.N,32)*d.batch,count=int64_t(d.batch)*d.M*d.N;
    if(blocks<=0||blocks>=170||count<=0)return false;
    int target=same(mode,"r1_split8")?680:340;
    int split=int(std::min<int64_t>({16,(target+blocks-1)/blocks,int64_t(WORKSPACE/sizeof(double)/size_t(count)),int64_t(65535/d.batch),int64_t(divup(d.K,32))}));
    if(split<2)return false;
    log_path("r2_direct_split",split);
    dim3 grid(divup(d.N,32),divup(d.M,32),d.batch*split);
    if(d.typeAB==PP_FP16)split_direct<false><<<grid,128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),workspace,split);
    else split_direct<true><<<grid,128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),workspace,split);
    split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);return true;
}
}


namespace r2_a8 {
__device__ __forceinline__ unsigned pair_bits(const uint16_t* p,int64_t a,int64_t b,bool va,bool vb){
    if(va&&vb&&b==a+1&&((reinterpret_cast<uintptr_t>(p+a)&3)==0))
        return *reinterpret_cast<const unsigned*>(p+a);
    unsigned x=va?p[a]:0,y=vb?p[b]:0;return x|(y<<16);
}
template<bool BF>
__global__ void batched_vector(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C){
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    int nt=(d.N+15)/16,mt=(d.M+15)/16;
    int64_t tile=int64_t(blockIdx.x)*4+w,total=int64_t(nt)*mt*d.batch;
    if(tile>=total)return;
    int b=tile/(int64_t(nt)*mt),r=int(tile/nt%mt)*16,c=int(tile%nt)*16;
    int row=r+lane/4,kk=(lane%4)*2;
    float acc[2][4]={};
    for(int k=0;k<d.K;k+=16){
        v3::ARegs a;
        #pragma unroll
        for(int z=0;z<4;z++){
            int i=row+(z&1)*8,q=k+kk+(z>>1)*8;
            a.x[z]=pair_bits(A,ppg::ai(d,b,i,q),ppg::ai(d,b,i,q+1),i<d.M&&q<d.K,i<d.M&&q+1<d.K);
        }
        #pragma unroll
        for(int n=0;n<2;n++){
            int j=c+8*n+lane/4;
            v3::BRegs z;
            #pragma unroll
            for(int h=0;h<2;h++){
                int q=k+kk+8*h;
                z.x[h]=pair_bits(B,ppg::bi(d,b,q,j),ppg::bi(d,b,q+1,j),j<d.N&&q<d.K,j<d.N&&q+1<d.K);
            }
            v3::mma_f<BF>(acc[n],a,z);
        }
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
        int i=r+lane/4+(z>=2?8:0),j=c+8*n+(lane%4)*2+(z&1);
        if(i<d.M&&j<d.N)ppg::finish(d,C,b,i,j,acc[n][z]);
    }
}
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(!same(mode,"r1")&&!same(mode,"r1_old_batch"))return false;
    if((d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)||d.batch<=1||d.tol<0.005)return false;
    if(same(mode,"r1_old_batch"))return v3::dispatch("auto3",d,A,B,C,st);
    int64_t tiles=int64_t(divup(d.M,16))*divup(d.N,16)*d.batch;
    if(tiles<=0||(tiles+3)/4>2147483647ll)return false;
    log_path("r2_batch_vector");
    if(d.typeAB==PP_FP16)batched_vector<false><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    else batched_vector<true><<<unsigned((tiles+3)/4),128,0,st>>>(d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C);
    return true;
}
}



namespace r2_a3 {
template<int BN,int SEG>
bool mixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.tol<1e-5||d.tol>=0.001||
       d.batch!=1||std::min(d.M,d.N)<64||2.0*d.M*d.N*d.K<2e8)return false;
    v2::Packed p(st);
    if(!p.prepare<2,false>(d,A,B,st,std::min(0.000001,d.tol/16)))return false;
    log_path(BN==64?"r2_mixed64":"r2_mixed32");
    v4_float::launch<BN,2,false,true,true,SEG>(d,p.a.p,p.b.p,C,d.K,d.K,int64_t(d.M)*d.K,int64_t(d.N)*d.K,p.ea,p.eb,st);
    return true;
}
}
namespace r2_a6 {
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP64||d.tol>=1e-5||d.N<2||d.N>16||d.M<64||d.K<64||d.batch!=1)return false;
    if(same(mode,"r2_a6_tensor"))return r1_a4::adaptive<true,true,true>(d,A,B,C,st);
    log_path("r2_fp64_16x16");launch_simt<double,16,16,16,2,2>(d,A,B,C,st);return true;
}
}
namespace r2_integration {
bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(same(mode,"r2_a1"))return r2_a1::dispatch("r1",d,A,B,C,st);
    if(same(mode,"r2_a2"))return r2_a2::dispatch(d,A,B,C,st);
    if(same(mode,"r2_a3"))return r2_a3::mixed<64,256>(d,A,B,C,st);
    if(same(mode,"r2_a3_control"))return r2_a3::mixed<32,256>(d,A,B,C,st);
    if(same(mode,"r2_a4")||same(mode,"r2_a5"))
        return r2_int::dispatch("r1_stream",d,A,B,C,st);
    if(same(mode,"r2_a6")||same(mode,"r2_a6_tensor"))return r2_a6::dispatch(mode,d,A,B,C,st);
    if(same(mode,"r2_a7")||same(mode,"r2_a7_wide"))
        return r2_a7::dispatch(same(mode,"r2_a7_wide")?"r1_split8":"r1",d,A,B,C,st);
    if(same(mode,"r2_a8"))return r2_a8::dispatch("r1",d,A,B,C,st);
    return false;
}
}

