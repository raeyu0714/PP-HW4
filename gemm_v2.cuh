// Included from gemm.cu after V1 helpers, inside its anonymous namespace.
// Stage 2: experimental, explicit modes; V1 remains the default until validated.
namespace v2 {
namespace w=nvcuda::wmma;
constexpr size_t MAX_TEMP=3ull<<30;
template<class T> __device__ __forceinline__ T native_value(const void* p,pp_dtype_t dt,int64_t idx) {
    if constexpr(std::is_same_v<T,__half>) {
        if(dt==PP_FP16) return static_cast<const __half*>(p)[idx];
    } else if constexpr(std::is_same_v<T,__nv_bfloat16>) {
        if(dt==PP_BF16) return static_cast<const __nv_bfloat16*>(p)[idx];
    }
    return ppg::quantize<T>(ppg::load_as_double(p,dt,idx));
}
__device__ __forceinline__ double operand(pp_gemm_desc d,const void* p,bool isA,int b,int r,int k) {
    return ppg::load_as_double(p,d.typeAB,isA?ppg::ai(d,b,r,k):ppg::bi(d,b,k,r));
}
// Scale each logical A row and B column by a power of two. Pack B in
// column-major logical layout. One CTA per vector; L2 error, not per-element relative error.
template<int P,bool INT>
__global__ void pack_vectors(pp_gemm_desc d,const void* src,void* dst,int* exps,int* bad,bool isA,double budget) {
    const int nr=isA?d.M:d.N;
    const int b=blockIdx.x/nr,r=blockIdx.x%nr,t=threadIdx.x;
    const int64_t plane=int64_t(nr)*d.batch*d.K;
    const int64_t base=int64_t(blockIdx.x)*d.K;
    __shared__ double tmp[256],err[256];
    __shared__ int exponent;
    double mx=0;
    bool fail=false;
    for(int k=t;k<d.K;k+=256) {
        double v=operand(d,src,isA,b,r,k);
        if(!isfinite(v)) fail=true; else mx=fmax(mx,fabs(v));
    }
    tmp[t]=mx;
    __syncthreads();
    for(int s=128;s;s>>=1){if(t<s) tmp[t]=fmax(tmp[t],tmp[t+s]);__syncthreads();}
    if(t==0){int e=0;if(tmp[0]!=0) frexp(tmp[0],&e);exponent=e;exps[blockIdx.x]=e;}
    __syncthreads();
    int e=exponent;
    double norm=0,loss=0;
    for(int k=t;k<d.K;k+=256) {
        double v=operand(d,src,isA,b,r,k);
        if(!isfinite(v)) v=0;
        double x=scalbn(v,-e),recon=0;
        if constexpr(INT) {
            double z=x*64.0;
            auto* out=static_cast<signed char*>(dst);
            #pragma unroll
            for(int p=0;p<P;p++){
                int q=__double2int_rn(z);
                q=max(-64,min(64,q));
                out[int64_t(p)*plane+base+k]=static_cast<signed char>(q);
                recon+=ldexp(double(q),-6-7*p);
                z=(z-q)*128.0;
            }
        } else {
            auto* out=static_cast<__half*>(dst);
            __half h=__double2half(x);
            out[base+k]=h;recon=__half2float(h);
            if constexpr(P==2){
                __half l=__double2half((x-recon)*1024.0);
                out[plane+base+k]=l;
                recon+=double(__half2float(l))/1024.0;
            }
        }
        double diff=x-recon;
        norm=fma(x,x,norm);loss=fma(diff,diff,loss);
    }
    tmp[t]=norm;err[t]=loss;
    __syncthreads();
    for(int s=128;s;s>>=1){if(t<s){tmp[t]+=tmp[t+s];err[t]+=err[t+s];}__syncthreads();}
    if(t==0&&err[0]>budget*budget*tmp[0]) fail=true;
    if(fail) atomicOr(bad,1);
}

struct Temp {
    void* p=nullptr;
    cudaStream_t st;
    explicit Temp(cudaStream_t s):st(s){}
    bool get(size_t bytes) {
        if(!bytes||bytes>MAX_TEMP)return false;
        auto rc=cudaMallocAsync(&p,bytes,st);
        if(rc!=cudaSuccess){p=nullptr;cudaGetLastError();return false;}
        return true;
    }
    ~Temp(){if(p)cudaFreeAsync(p,st);}
    Temp(const Temp&)=delete;Temp& operator=(const Temp&)=delete;
};
struct Packed {
    Temp a,b,scales,flag;
    int* ea=nullptr;int* eb=nullptr;
    explicit Packed(cudaStream_t st):a(st),b(st),scales(st),flag(st){}
    template<int P,bool INT>
    bool prepare(pp_gemm_desc d,const void* A,const void* B,cudaStream_t st,double budget) {
        const size_t ra=size_t(d.M)*d.batch,rb=size_t(d.N)*d.batch;
        const size_t unit=INT?1:sizeof(__half);
        if(ra>2147483647ull||rb>2147483647ull)return false;
        if(ra+rb>MAX_TEMP/(size_t(d.K)*P*unit+sizeof(int)))return false;
        if(!a.get(ra*d.K*P*unit)||!b.get(rb*d.K*P*unit)||
           !scales.get((ra+rb)*sizeof(int))||!flag.get(sizeof(int))) return false;
        ea=static_cast<int*>(scales.p);eb=ea+ra;
        int* bad=static_cast<int*>(flag.p);int host=1;
        if(cudaMemsetAsync(bad,0,sizeof(int),st)!=cudaSuccess)return false;
        pack_vectors<P,INT><<<unsigned(ra),256,0,st>>>(d,A,a.p,ea,bad,true,budget);
        pack_vectors<P,INT><<<unsigned(rb),256,0,st>>>(d,B,b.p,eb,bad,false,budget);
        if(cudaGetLastError()!=cudaSuccess)return false;
        if(cudaMemcpyAsync(&host,bad,sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess)return false;
        return cudaStreamSynchronize(st)==cudaSuccess&&host==0;
    }
};

template<class T> using BFrag=w::fragment<w::matrix_b,16,16,16,T,w::col_major>;
// Four warps; W=1 -> 32x32 CTA, W=2 -> 64x64 CTA. Each warp loads
// W A/B fragments and reuses them for W*W MMA operations.
template<class T,int W,int P,bool PACK,int TERMS,int SEG=256>
__global__ void float_tiles(pp_gemm_desc d,const void* A,const void* B,void* C,
                            const int* ea,const int* eb,double* partial,int split) {
    constexpr int BM=32*W,BN=32*W,BK=32,LD=40;
    __shared__ __align__(32) T As[P][BM][LD],Bs[P][BN][LD];
    __shared__ __align__(32) float out[BM][BN];
    __shared__ __align__(32) float outlo[TERMS==1?1:BM][BN];
    const int t=threadIdx.x,warp=t/32,wr=(warp/2)*16*W,wc=(warp%2)*16*W;
    const int b=blockIdx.z/split,s=blockIdx.z%split;
    const int row=blockIdx.y*BM,col=blockIdx.x*BN;
    int lo=int(int64_t(d.K)*s/split),hi=int(int64_t(d.K)*(s+1)/split);
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    ppg::FragC main[W][W],cross[W][W],low[W][W];
    double sum[TERMS==1?1:W][TERMS==1?1:W][ppg::FragC::num_elements]={};
    #pragma unroll
    for(int i=0;i<W;i++)for(int j=0;j<W;j++){
        ppg::clear(main[i][j]);
        if constexpr(TERMS!=1) ppg::clear(cross[i][j]);
        if constexpr(TERMS==4) ppg::clear(low[i][j]);
    }
    for(int k0=lo;k0<hi;k0+=BK) {
        for(int x=t;x<BM*BK;x+=128){
            // For native transposed A, coalesce rows. Packed A is row-major.
            int r=(!PACK&&d.opA!=PP_OP_N)?x%BM:x/BK;
            int k=(!PACK&&d.opA!=PP_OP_N)?x/BM:x%BK;
            for(int p=0;p<P;p++){
                T v=ppg::quantize<T>(0);
                if(row+r<d.M&&k0+k<hi){
                    if constexpr(PACK) v=static_cast<const T*>(A)[p*pa+(int64_t(b)*d.M+row+r)*d.K+k0+k];
                    else v=native_value<T>(A,d.typeAB,ppg::ai(d,b,row+r,k0+k));
                }
                As[p][r][k]=v;
            }
        }
        for(int x=t;x<BN*BK;x+=128){
            // Native B=N is row-major, coalesce output columns; shared B is column-major.
            int c=(!PACK&&d.opB==PP_OP_N)?x%BN:x/BK;
            int k=(!PACK&&d.opB==PP_OP_N)?x/BN:x%BK;
            for(int p=0;p<P;p++){
                T v=ppg::quantize<T>(0);
                if(col+c<d.N&&k0+k<hi){
                    if constexpr(PACK) v=static_cast<const T*>(B)[p*pb+(int64_t(b)*d.N+col+c)*d.K+k0+k];
                    else v=native_value<T>(B,d.typeAB,ppg::bi(d,b,k0+k,col+c));
                }
                Bs[p][c][k]=v;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int kk=0;kk<BK;kk+=16){
            ppg::FragA<T> af[P][W];BFrag<T> bf[P][W];
            #pragma unroll
            for(int p=0;p<P;p++)for(int i=0;i<W;i++){
                w::load_matrix_sync(af[p][i],&As[p][wr+16*i][kk],LD);
                w::load_matrix_sync(bf[p][i],&Bs[p][wc+16*i][kk],LD);
            }
            #pragma unroll
            for(int i=0;i<W;i++)for(int j=0;j<W;j++){
                w::mma_sync(main[i][j],af[0][i],bf[0][j],main[i][j]);
                if constexpr(TERMS!=1){
                    w::mma_sync(cross[i][j],af[0][i],bf[1][j],cross[i][j]);
                    w::mma_sync(cross[i][j],af[1][i],bf[0][j],cross[i][j]);
                }
                if constexpr(TERMS==4) w::mma_sync(low[i][j],af[1][i],bf[1][j],low[i][j]);
            }
        }
        __syncthreads();
        if constexpr(TERMS!=1){
            // Short FP32 chains; combine segments in per-lane double registers.
            if(((k0-lo+BK)%SEG)==0||k0+BK>=hi){
                #pragma unroll
                for(int i=0;i<W;i++)for(int j=0;j<W;j++){
                    #pragma unroll
                    for(int z=0;z<ppg::FragC::num_elements;z++){
                        double v=double(main[i][j].x[z])+double(cross[i][j].x[z])*0x1p-10;
                        if constexpr(TERMS==4) v+=double(low[i][j].x[z])*0x1p-20;
                        sum[i][j][z]+=v;
                    }
                    ppg::clear(main[i][j]);ppg::clear(cross[i][j]);
                    if constexpr(TERMS==4)ppg::clear(low[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<W;i++)for(int j=0;j<W;j++){
        if constexpr(TERMS!=1){
            #pragma unroll
            for(int z=0;z<ppg::FragC::num_elements;z++){
                float h=float(sum[i][j][z]);
                main[i][j].x[z]=h;cross[i][j].x[z]=float(sum[i][j][z]-double(h));
            }
            ppg::warp_store(&outlo[wr+16*i][wc+16*j],BN,cross[i][j]);
        }
        ppg::warp_store(&out[wr+16*i][wc+16*j],BN,main[i][j]);
    }
    __syncthreads();
    for(int x=t;x<BM*BN;x+=128){
        int r=x/BN,c=x%BN,i=row+r,j=col+c;
        if(i<d.M&&j<d.N){
            double v=out[r][c];
            if constexpr(TERMS!=1)v+=double(outlo[r][c]);
            if constexpr(PACK)v=scalbn(v,ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+j]);
            partial_or_finish(d,C,partial,split,s,b,i,j,v);
        }
    }
}

template<class T,int W,int P,bool PACK,int TERMS,int SEG=256>
void launch_float(pp_gemm_desc d,const void* A,const void* B,void* C,const int* ea,const int* eb,
                  cudaStream_t st,int split=1) {
    float_tiles<T,W,P,PACK,TERMS,SEG><<<dim3(divup(d.N,32*W),divup(d.M,32*W),d.batch*split),128,0,st>>>
        (d,A,B,C,ea,eb,workspace,split);
    if(split>1){
        int64_t count=int64_t(d.batch)*d.M*d.N;
        split_reduce_kernel<<<int(std::min<int64_t>(4096,(count+255)/256)),256,0,st>>>(d,workspace,C,split);
    }
}
int split_count(pp_gemm_desc d,int tile,int segment){
    int64_t outputs=int64_t(d.M)*d.N*d.batch;
    int64_t blocks=int64_t(divup(d.M,tile))*divup(d.N,tile)*d.batch;
    if(!workspace||!outputs||blocks>=680)return 1;
    return int(std::max<int64_t>(1,std::min<int64_t>({512,(680+blocks-1)/blocks,
        int64_t(divup(d.K,segment)),int64_t(WORKSPACE/sizeof(double)/outputs),65535/d.batch})));
}
template<int TERMS,int W,int SEG=256>
bool packed_float(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,bool splitK) {
    Packed p(st);
    constexpr int P=TERMS==1?1:2;
    // Input quantization is bounded separately from arithmetic/output error.
    double budget=std::min(TERMS==1?0.0005:0.000001,d.tol/16.0);
    if(!p.prepare<P,false>(d,A,B,st,budget)) return false;
    int split=splitK?split_count(d,32*W,256):1;
    log_path(TERMS==1?(W==1?"v2_scaled32":"v2_scaled_half"):TERMS==3?(SEG>256?"v2_mixed3_full":"v2_mixed3"):"v2_mixed4",split);
    launch_float<__half,W,P,true,TERMS,SEG>(d,p.a.p,p.b.p,C,p.ea,p.eb,st,split);
    return true;
}
} // namespace v2
