// W1/W2/W3: rectangular PTX tiles, cache locality and precision-specific paths.
// Use verified V3 register mapping and vector-aligned XOR layout.
namespace v4_float {
template<int R,int P,bool ASYNC>
__device__ __forceinline__ void stage(unsigned* s,const uint16_t* g,int rows,int K,int row0,int k0,
                                     int b,int64_t ld,int64_t stride,int64_t plane){
    for(int x=threadIdx.x;x<P*R*4;x+=blockDim.x){
        int p=x/(R*4),r=x/4%R,k=(x&3)*8;
        unsigned* dst=v3::addr<true>(s+p*R*16,r,k/2);
        if(row0+r<rows&&k0+k+8<=K){
            const uint16_t* src=g+p*plane+int64_t(b)*stride+int64_t(row0+r)*ld+k0+k;
            if((reinterpret_cast<uintptr_t>(src)&15)==0){
                if constexpr(ASYNC)v3::async16(dst,src);
                else *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);
                continue;
            }
        }
        auto* out=reinterpret_cast<uint16_t*>(dst);
        #pragma unroll
        for(int j=0;j<8;j++)out[j]=(row0+r<rows&&k0+k+j<K)?
            g[p*plane+int64_t(b)*stride+int64_t(row0+r)*ld+k0+k+j]:0;
    }
}
// Group M tiles so nearby CTAs reuse B tiles in L2; handle final partial group.
template<int BM,int BN,bool GROUP>
__device__ __forceinline__ void coords(pp_gemm_desc d,int& row,int& col){
    int tm=blockIdx.y,tn=blockIdx.x;
    if constexpr(GROUP){
        int m=(d.M+BM-1)/BM,n=(d.N+BN-1)/BN;
        int64_t id=int64_t(blockIdx.y)*n+blockIdx.x;
        int g=int(id/(int64_t(8)*n)),first=g*8,span=min(8,m-first);
        int64_t local=id-int64_t(first)*n;
        tm=first+local%span;tn=local/span;
    }
    row=tm*BM;col=tn*BN;
}
// BM=64 uses 8 warps. BN=32 -> 16x16 warp tile; BN=64 -> 16x32.
// P=1 native/scaled; P=2 mixed3. SEG=0 full-K, SEG>0 short FP32 chains.
template<int BM,int BN,int P,bool BF,bool GROUP,bool ASYNC,int SEG>
__global__ void rectangular_tiles(pp_gemm_desc d,const uint16_t* A,const uint16_t* B,void* C,
    int64_t lda,int64_t ldb,int64_t sa,int64_t sb,const int* ea,const int* eb){
    constexpr int S=ASYNC?2:1,J=BN/16,DEG=P==2?2:1;
    __shared__ __align__(16) unsigned As[S][P*BM*16],Bs[S][P*BN*16];
    int lane=threadIdx.x%32,w=threadIdx.x/32,wr=w/2*16,wc=w%2*(BN/2);
    int b=blockIdx.z,row,col;coords<BM,BN,GROUP>(d,row,col);
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    float acc[DEG][J][4]={};
    double sum[SEG?J:1][4]={};
    if constexpr(ASYNC){
        stage<BM,P,true>(As[0],A,d.M,d.K,row,0,b,lda,sa,pa);
        stage<BN,P,true>(Bs[0],B,d.N,d.K,col,0,b,ldb,sb,pb);
        v3::commit_copy();v3::wait_copy();__syncthreads();
    }
    for(int k0=0;k0<d.K;k0+=32){
        int buf=ASYNC?(k0/32)&1:0;
        if constexpr(ASYNC){
            if(k0+32<d.K){
                stage<BM,P,true>(As[buf^1],A,d.M,d.K,row,k0+32,b,lda,sa,pa);
                stage<BN,P,true>(Bs[buf^1],B,d.N,d.K,col,k0+32,b,ldb,sb,pb);
                v3::commit_copy();
            }
        }else{
            stage<BM,P,false>(As[0],A,d.M,d.K,row,k0,b,lda,sa,pa);
            stage<BN,P,false>(Bs[0],B,d.N,d.K,col,k0,b,ldb,sb,pb);
            __syncthreads();
        }
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            v3::ARegs af[P];
            #pragma unroll
            for(int p=0;p<P;p++)af[p]=v3::load_a<true,true>(As[buf]+p*BM*16,wr,kk*8,lane);
            #pragma unroll
            for(int j=0;j<J;j++){
                auto b0=v3::load_b<true,true>(Bs[buf],wc+8*j,kk*8,lane);
                v3::mma_f<BF>(acc[0][j],af[0],b0);
                if constexpr(P==2){
                    auto b1=v3::load_b<true,true>(Bs[buf]+BN*16,wc+8*j,kk*8,lane);
                    v3::mma_f<BF>(acc[1][j],af[0],b1);
                    v3::mma_f<BF>(acc[1][j],af[1],b0);
                }
            }
        }
        if constexpr(SEG>0){
            if((k0+32)%SEG==0||k0+32>=d.K){
                #pragma unroll
                for(int j=0;j<J;j++)for(int z=0;z<4;z++){
                    double v=double(acc[0][j][z]);
                    acc[0][j][z]=0;
                    if constexpr(P==2){v+=double(acc[1][j][z])*0x1p-10;acc[1][j][z]=0;}
                    sum[j][z]+=v;
                }
            }
        }
        if constexpr(ASYNC){if(k0+32<d.K)v3::wait_copy();}
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<J;j++)for(int z=0;z<4;z++){
        int i=row+wr+lane/4+(z>=2?8:0),c=col+wc+j*8+(lane%4)*2+(z&1);
        if(i<d.M&&c<d.N){
            double v;
            if constexpr(SEG>0)v=sum[j][z];
            else{
                v=double(acc[0][j][z]);
                if constexpr(P==2)v+=double(acc[1][j][z])*0x1p-10;
            }
            if(ea)v=scalbn(v,ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+c]);
            ppg::finish(d,C,b,i,c,v);
        }
    }
}
template<int BN,int P,bool BF,bool GROUP,bool ASYNC,int SEG>
void launch(pp_gemm_desc d,const void* A,const void* B,void* C,int64_t lda,int64_t ldb,int64_t sa,int64_t sb,
            const int* ea,const int* eb,cudaStream_t st){
    rectangular_tiles<64,BN,P,BF,GROUP,ASYNC,SEG><<<dim3(divup(d.N,BN),divup(d.M,64),d.batch),256,0,st>>>
        (d,static_cast<const uint16_t*>(A),static_cast<const uint16_t*>(B),C,lda,ldb,sa,sb,ea,eb);
}
template<int BN,bool GROUP,bool ASYNC>
bool native(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if(d.typeAB!=PP_FP16&&d.typeAB!=PP_BF16)return false;
    v3::Native p(st);if(!p.prepare(d,A,B,st))return false;
    log_path(label);
    if(d.typeAB==PP_FP16)launch<BN,1,false,GROUP,ASYNC,0>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb,nullptr,nullptr,st);
    else launch<BN,1,true,GROUP,ASYNC,0>(d,p.a,p.b,C,p.lda,p.ldb,p.sa,p.sb,nullptr,nullptr,st);
    return true;
}
// W2: reserve 70% of tolerance for operand quantization (both sides),
// remainder for accumulation/reconstruction/output. Per-vector L2 checked
// by the original packer. This is a candidate, not a universal IEEE bound.
template<int P,int SEG,bool RELAX>
bool scaled(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    if(d.tol<=0)return false;
    double budget=RELAX?std::min(0.0005,d.tol*0.34):std::min(P==1?0.0005:0.000001,d.tol/16);
    if constexpr(RELAX){
        // Segmented path only: retain explicit headroom for the shorter FP32 chain.
        static_assert(SEG>0&&P==1,"relaxed guard requires segmentation");
        double quant=2*budget+budget*budget;
        double ku=SEG*0x1p-24;
        if(quant+4*ku/(1-ku)+2e-7>=d.tol)return false;
    }
    v2::Packed p(st);if(!p.prepare<P,false>(d,A,B,st,budget))return false;
    log_path(label);
    launch<32,P,false,true,true,SEG>(d,p.a.p,p.b.p,C,d.K,d.K,int64_t(d.M)*d.K,int64_t(d.N)*d.K,p.ea,p.eb,st);
    return true;
}
} // namespace v4_float
