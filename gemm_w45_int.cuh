// W4/W5: compact INT8 backend. V3 remains unmodified.
// 32 bytes per logical row, instead of V3's 64 bytes. XOR only the
// 16-byte group; eight ldmatrix rows cover distinct bank groups.
namespace v4_int {
template<bool COMPACT> __device__ __forceinline__ unsigned* addr(unsigned* p,int r,int word){
    if constexpr(COMPACT)return p+r*8+((word/4)^((r>>2)&1))*4+word%4;
    else return v3::addr<true>(p,r,word);
}
template<bool COMPACT> __device__ __forceinline__ v3::ARegs a_load(unsigned* p,int r,int lane){
    v3::ARegs a;
    unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<COMPACT>(p,r+(lane&15),(lane>>4)*4)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      :"=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]):"r"(s));
    return a;
}
template<bool COMPACT> __device__ __forceinline__ v3::BRegs b_load(unsigned* p,int r,int lane){
    v3::BRegs b;
    unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(addr<COMPACT>(p,r+(lane&7),((lane>>3)&1)*4)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
      :"=r"(b.x[0]),"=r"(b.x[1]):"r"(s));
    return b;
}
template<int P,bool COMPACT>
__device__ __forceinline__ void stage(unsigned* s,const signed char* g,int rows,int K,int r0,int k0,int batch,int64_t plane){
    constexpr int LD=COMPACT?8:16;
    for(int x=threadIdx.x;x<P*64;x+=128){
        int p=x/64,r=(x/2)%32,k=(x&1)*16;
        unsigned* dst=addr<COMPACT>(s+p*32*LD,r,k/4);
        if(r0+r<rows&&k0+k+16<=K){
            auto* src=g+p*plane+(int64_t(batch)*rows+r0+r)*K+k0+k;
            if((reinterpret_cast<uintptr_t>(src)&15)==0){
                *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);continue;
            }
        }
        auto* out=reinterpret_cast<signed char*>(dst);
        #pragma unroll
        for(int j=0;j<16;j++)out[j]=(r0+r<rows&&k0+k+j<K)?
            g[p*plane+(int64_t(batch)*rows+r0+r)*K+k0+k+j]:0;
    }
}
template<int P,bool STREAM_A>
__global__ void compact_tiles(pp_gemm_desc d,const signed char* A,const signed char* B,void* C,const int* ea,const int* eb){
    constexpr int LD=8;
    __shared__ __align__(16) unsigned As[P*32*LD],Bs[P*32*LD];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*16,wc=w%2*16;
    int row=blockIdx.y*32,col=blockIdx.x*32,b=blockIdx.z;
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    int acc[P][2][4]={};
    for(int k0=0;k0<d.K;k0+=32){
        stage<P,true>(As,A,d.M,d.K,row,k0,b,pa);
        stage<P,true>(Bs,B,d.N,d.K,col,k0,b,pb);
        __syncthreads();
        if constexpr(STREAM_A){
            // Keep only one B column fragment set and one live A fragment.
            #pragma unroll
            for(int n=0;n<2;n++){
                v3::BRegs bf[P];
                #pragma unroll
                for(int j=0;j<P;j++)bf[j]=b_load<true>(Bs+j*32*LD,wc+n*8,lane);
                #pragma unroll
                for(int i=0;i<P;i++){
                    auto af=a_load<true>(As+i*32*LD,wr,lane);
                    #pragma unroll
                    for(int j=0;j<P-i;j++)v3::mma_i(acc[i+j][n],af,bf[j]);
                }
            }
        }else{
            v3::ARegs af[P];v3::BRegs bf[P][2];
            #pragma unroll
            for(int p=0;p<P;p++){
                af[p]=a_load<true>(As+p*32*LD,wr,lane);
                bf[p][0]=b_load<true>(Bs+p*32*LD,wc,lane);
                bf[p][1]=b_load<true>(Bs+p*32*LD,wc+8,lane);
            }
            #pragma unroll
            for(int n=0;n<2;n++)for(int i=0;i<P;i++)for(int j=0;j<P-i;j++)
                v3::mma_i(acc[i+j][n],af[i],bf[j][n]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int n=0;n<2;n++)for(int z=0;z<4;z++){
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
void launch(pp_gemm_desc d,v2::Packed& p,void* C,cudaStream_t st){
    compact_tiles<P,STREAM_A><<<dim3(divup(d.N,32),divup(d.M,32),d.batch),128,0,st>>>
       (d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),C,p.ea,p.eb);
}
template<int P,bool STREAM_A>
bool fixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if(int64_t(P)*4096*d.K>2147483647ll)return false;
    v2::Packed p(st);if(!p.prepare<P,true>(d,A,B,st,d.tol/32))return false;
    log_path(label);launch<P,STREAM_A>(d,p,C,st);return true;
}
// Fused pack + digit norms: same base-128 representation as V3,
// one scan for maximum, one scan for digit generation/representation error.
__global__ void pack_norm(pp_gemm_desc d,const void* src,signed char* dst,int* exps,
                          unsigned long long* maxima,int* bad,bool isA,double budget){
    int nr=isA?d.M:d.N,r=blockIdx.x%nr,b=blockIdx.x/nr,t=threadIdx.x;
    int lane=t%32,w=t/32;
    int64_t plane=int64_t(nr)*d.batch*d.K,base=int64_t(blockIdx.x)*d.K;
    __shared__ double tmp[10][4];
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
    double q[10]={};
    for(int k=t;k<d.K;k+=128){
        double v=v2::operand(d,src,isA,b,r,k);
        if(!isfinite(v))v=0;
        double x=scalbn(v,-exponent),z=x*64,recon=0;
        q[8]=fma(x,x,q[8]);
        #pragma unroll
        for(int i=0;i<8;i++){
            int digit=max(-64,min(64,__double2int_rn(z)));
            dst[int64_t(i)*plane+base+k]=static_cast<signed char>(digit);
            recon+=ldexp(double(digit),-6-7*i);
            z=(z-digit)*128;
            q[i]=fma(double(digit),double(digit),q[i]);
        }
        double e=x-recon;q[9]=fma(e,e,q[9]);
    }
    #pragma unroll
    for(int i=0;i<10;i++){double val=ppg::warp_sum(q[i]);if(lane==0)tmp[i][w]=val;}
    __syncthreads();
    if(t<8){
        double norm=tmp[8][0]+tmp[8][1]+tmp[8][2]+tmp[8][3];
        double n=tmp[t][0]+tmp[t][1]+tmp[t][2]+tmp[t][3];
        if(norm>0){
            double ratio=ldexp(sqrt(n/norm),-6-7*t);
            atomicMax(maxima+t,static_cast<unsigned long long>(__double_as_longlong(ratio)));
        }
        if(t==0){
            double err=tmp[9][0]+tmp[9][1]+tmp[9][2]+tmp[9][3];
            if(err>budget*budget*norm)fail=true;
        }
    }
    if(fail)atomicOr(bad,1);
}
template<bool FUSED,bool STREAM_A>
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
        pack_norm<<<unsigned(ra),128,0,st>>>(d,A,static_cast<signed char*>(p.a.p),p.ea,ptr,flag,true,eps);
        pack_norm<<<unsigned(rb),128,0,st>>>(d,B,static_cast<signed char*>(p.b.p),p.eb,ptr+8,flag,false,eps);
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
    log_path(FUSED?(chosen==6?"v4_fused_int6":chosen==7?"v4_fused_int7":"v4_fused_int8"):
                    (chosen==6?"v4_adaptive_int6":chosen==7?"v4_adaptive_int7":"v4_adaptive_int8"));
    if(chosen==6)launch<6,STREAM_A>(d,p,C,st);
    else if(chosen==7)launch<7,STREAM_A>(d,p,C,st);
    else launch<8,STREAM_A>(d,p,C,st);
    return true;
}
} // namespace v4_int
