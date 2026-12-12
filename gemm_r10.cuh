// A warp consumes two contiguous A rows and reuses a padded 32x16 B panel.
// Lane zero owns the final stores. The reduction remains FP64.
namespace r14 {
__global__ void skinny16(pp_gemm_desc d,const double* A,const double* B,void* C){
    __shared__ double panel[32][17];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int row=blockIdx.x*16+2*warp;
    double sum[2][16]={};
    for(int k=0;k<d.K;k+=32){
        #pragma unroll
        for(int u=0;u<2;u++){
            int i=tid/16+16*u;
            panel[i][tid%16]=B[int64_t(k+i)*d.ldb+tid%16];
        }
        __syncthreads();
        double a=A[int64_t(row)*d.lda+k+lane];
        double b=A[int64_t(row+1)*d.lda+k+lane];
        #pragma unroll
        for(int j=0;j<16;j++){
            double v=panel[lane][j];
            sum[0][j]=fma(a,v,sum[0][j]);
            sum[1][j]=fma(b,v,sum[1][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int j=0;j<16;j++){
            double v=ppg::warp_sum(sum[r][j]);
            if(!lane)ppg::finish(d,C,0,row+r,j,v);
        }
    }
}
}

namespace r14 {
// Materialize a strided logical B vector once. The packing kernels can then
// scan it twice in contiguous order. Only whole, aligned tiles enter here.
template<class T>
__global__ void transpose_b(const T* src,T* dst,int64_t ld,int k){
    __shared__ T tile[32][33];
    int x=threadIdx.x%32,y=threadIdx.x/32;
    int i=blockIdx.y*32,j=blockIdx.x*32;
    #pragma unroll
    for(int t=0;t<32;t+=8)tile[y+t][x]=src[int64_t(i+y+t)*ld+j+x];
    __syncthreads();
    #pragma unroll
    for(int t=0;t<32;t+=8)dst[int64_t(j+y+t)*k+i+x]=tile[x][y+t];
}
template<class T>
bool stage_b(pp_gemm_desc& d,const void*& b,void* scratch,cudaStream_t st){
    transpose_b<<<dim3(d.N/32,d.K/32),256,0,st>>>(static_cast<const T*>(b),static_cast<T*>(scratch),d.ldb,d.K);
    if(cudaGetLastError()!=cudaSuccess)return false;
    d.opB=PP_OP_T;d.ldb=d.K;b=scratch;return true;
}
}
// R10: experimental two-stage TMA pipelines; same guarded numerical models.
namespace r10 {
template<int BM,int BN>
__device__ __forceinline__ r8::Bar::arrival_token issue_pair(r8::Bar& bar,
    unsigned char* a,unsigned char* b,const CUtensorMap* ma,const CUtensorMap* mb,
    int k,int ra,int rb,int stepA,int stepB,bool digits){
    if(threadIdx.x==0){
        auto h=cuda::device::barrier_native_handle(bar);
        #pragma unroll
        for(int p=0;p<2;p++){
            int32_t ca[2]={k+(digits?0:p*64),ra+(digits?p*stepA:0)};
            int32_t cb[2]={k+(digits?0:p*64),rb+(digits?p*stepB:0)};
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,a+p*BM*64,ma,ca,h);
            cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,b+p*BN*64,mb,cb,h);
        }
        return cuda::device::barrier_arrive_tx(bar,1,2*(BM+BN)*64);
    }
    return bar.arrive();
}

// Each t_i * (M/p_i) < M. Even 16 terms fit because M < 2^124.
// Accumulate limbs independently (< 16*251*2^32 each), propagate once,
// then reduce the quotient (0..15) by four binary conditional subtractions.
struct WideSum {
    unsigned long long limb[4];

    template<int P>
    __device__ __forceinline__ void add(int dot,unsigned inv,r3::U128 coeff){
        int r=dot%P;
        if(r<0)r+=P;
        unsigned t=(unsigned(r)*inv)%P;
        #pragma unroll
        for(int i=0;i<4;i++)limb[i]+=static_cast<unsigned long long>(coeff.w[i])*t;
    }
    __device__ __forceinline__ r3::U128 reduce(r3::U128 m) const {
        r3::U128 x{};
        unsigned long long carry=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            carry+=limb[i];
            x.w[i]=unsigned(carry);
            carry>>=32;
        }
        #pragma unroll
        for(int bit=3;bit>=0;bit--){
            r3::U128 multiple{};
            unsigned high=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                unsigned long long v=static_cast<unsigned long long>(m.w[i])<<bit;
                multiple.w[i]=unsigned(v)|high;
                high=unsigned(v>>32);
            }
            if(r3::compare(x,multiple)>=0)x=r3::sub(x,multiple);
        }
        return x;
    }
};

// For each CRT term t*(M/P), accumulate a lower bound on t/P in Q24.
// The total discarded fraction is below 16*251/2^24 < 1, so at most
// one conditional subtraction remains. The first 12 plans fit 96 bits.
template<int Words,bool Reduced=false>
struct QuotientSum {
    unsigned long long limb[Words];
    unsigned fraction;

    template<int P>
    __device__ __forceinline__ void add(int dot,unsigned inv,r3::U128 coeff){
        int r=dot;
        if constexpr(!Reduced){
            r=dot%P;
            if(r<0)r+=P;
        }
        unsigned t=(unsigned(r)*inv)%P;
        fraction+=t*((1u<<24)/P);
        #pragma unroll
        for(int i=0;i<Words;i++)limb[i]+=static_cast<unsigned long long>(coeff.w[i])*t;
    }
    __device__ __forceinline__ r3::U128 reduce(r3::U128 m) const {
        r3::U128 x{},multiple{};
        unsigned long long carry=0,mc=0;
        unsigned q=fraction>>24;
        #pragma unroll
        for(int i=0;i<Words;i++){
            carry+=limb[i];
            mc+=static_cast<unsigned long long>(m.w[i])*q;
            x.w[i]=unsigned(carry);
            multiple.w[i]=unsigned(mc);
            carry>>=32;mc>>=32;
        }
        if constexpr(Words==3){
            x.w[3]=unsigned(carry);
            multiple.w[3]=unsigned(mc);
        }
        x=r3::sub(x,multiple);
        if(r3::compare(x,m)>=0)x=r3::sub(x,m);
        return x;
    }
};

template<class Scale,class Sum=WideSum,class Raw=int>
__global__ void reconstruct_lazy(pp_gemm_desc d,const Raw* raw,void* C,const Scale* ea,const Scale* eb,r3::Plan plan,int row0,int rows){
    int64_t plane=int64_t(rows)*d.N;
    for(int64_t idx=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;idx<plane;idx+=int64_t(gridDim.x)*blockDim.x){
        Sum sum{};
        if(plan.n>0)sum.template add<251>(raw[int64_t(0)*plane+idx],plan.inv[0],plan.coeff[0]);
        if(plan.n>1)sum.template add<241>(raw[int64_t(1)*plane+idx],plan.inv[1],plan.coeff[1]);
        if(plan.n>2)sum.template add<239>(raw[int64_t(2)*plane+idx],plan.inv[2],plan.coeff[2]);
        if(plan.n>3)sum.template add<233>(raw[int64_t(3)*plane+idx],plan.inv[3],plan.coeff[3]);
        if(plan.n>4)sum.template add<229>(raw[int64_t(4)*plane+idx],plan.inv[4],plan.coeff[4]);
        if(plan.n>5)sum.template add<227>(raw[int64_t(5)*plane+idx],plan.inv[5],plan.coeff[5]);
        if(plan.n>6)sum.template add<223>(raw[int64_t(6)*plane+idx],plan.inv[6],plan.coeff[6]);
        if(plan.n>7)sum.template add<211>(raw[int64_t(7)*plane+idx],plan.inv[7],plan.coeff[7]);
        if(plan.n>8)sum.template add<199>(raw[int64_t(8)*plane+idx],plan.inv[8],plan.coeff[8]);
        if(plan.n>9)sum.template add<197>(raw[int64_t(9)*plane+idx],plan.inv[9],plan.coeff[9]);
        if(plan.n>10)sum.template add<193>(raw[int64_t(10)*plane+idx],plan.inv[10],plan.coeff[10]);
        if(plan.n>11)sum.template add<191>(raw[int64_t(11)*plane+idx],plan.inv[11],plan.coeff[11]);
        if(plan.n>12)sum.template add<181>(raw[int64_t(12)*plane+idx],plan.inv[12],plan.coeff[12]);
        if(plan.n>13)sum.template add<179>(raw[int64_t(13)*plane+idx],plan.inv[13],plan.coeff[13]);
        if(plan.n>14)sum.template add<173>(raw[int64_t(14)*plane+idx],plan.inv[14],plan.coeff[14]);
        if(plan.n>15)sum.template add<167>(raw[int64_t(15)*plane+idx],plan.inv[15],plan.coeff[15]);
        auto x=sum.reduce(plan.modulus);
        bool neg=r3::compare(x,plan.half)>0;
        if(neg)x=r3::sub(plan.modulus,x);
        int i=row0+int(idx/d.N),j=int(idx%d.N);
        double v=r3::to_double(x);
        if constexpr(sizeof(Scale)==sizeof(double))v=(v*ea[i])*eb[j];
        else v=scalbn(v,ea[i]+eb[j]-2*plan.q);
        ppg::finish(d,C,0,i,j,neg?-v:v);
    }
}

// The INT8 product is bounded by 65536*127^2. Bias by a multiple
// of p so unsigned arithmetic covers negative and positive products.
// A floor reciprocal underestimates the quotient by at most one.
struct Reducer {unsigned p,bias,recip;};
struct Reducers {Reducer plane[16];};
inline Reducers make_reducers(const r3::Plan& plan){
    Reducers result{};
    for(int i=0;i<plan.n;i++){
        unsigned p=plan.mod[i];
        result.plane[i]={p,(0x7fffffffu/p)*p,unsigned((1ull<<32)/p)};
    }
    return result;
}
__device__ __forceinline__ unsigned residue_byte(int dot,Reducer m){
    unsigned x=unsigned(dot)+m.bias;
    unsigned r=x-__umulhi(x,m.recip)*m.p;
    return r>=m.p?r-m.p:r;
}

// Within each group of eight M tiles, visit the same B tile first.
// The last group can be short. The grid is still rectangular.
__device__ __forceinline__ void grouped_tile(int& y,int& x,int ny,int nx){
    int first=(y/8)*8,h=min(8,ny-first);
    int linear=(y-first)*nx+x;
    y=first+linear%h;
    x=linear/h;
}

// A dot x modulo M satisfies x/M = sum_i residue_i * inv_i / p_i (mod 1).
// Round each inv_i / p_i once to Q64. Unsigned wrap does the reduction.
// Check the maximum projection error AND the distance to the sign boundary.
struct Projection {
    uint64_t weight[16];
    double unit;
    int n;
};
inline bool project_plan(const r3::Plan& plan,int k,double radius,double tol,Projection& out){
    double m=0,mag=0;
    for(int j=3;j>=0;j--)m=m*4294967296.0+plan.modulus.w[j];
    out.n=plan.n;
    out.unit=m*0x1p-64;
    for(int j=0;j<plan.n;j++){
        unsigned p=plan.mod[j];
        uint64_t a=uint64_t(plan.inv[j])<<32;
        uint64_t b=((a%p)<<32)+p/2;
        out.weight[j]=((a/p)<<32)+(b/p);
        mag+=p-1;
    }
    double bound=0.5*mag*out.unit;
    double limit=(radius+0.5*std::sqrt(double(k)))*1.000001;
    return bound<=0.04*tol*radius*radius && limit*limit+bound<m*0.499999;
}
template<int Count>
__device__ __forceinline__ double projected_dot(const Projection& p,const unsigned char* r,int64_t stride){
    uint64_t a=0,b=0;
    #pragma unroll
    for(int j=0;j<(Count?Count:16);j++){
        if(Count||j<p.n){
            uint64_t t=p.weight[j]*r[j*stride];
            if(j&1)b+=t;else a+=t;
        }
    }
    uint64_t x=a+b;
    return ((x>>63)?-double(0ull-x):double(x))*p.unit;
}
template<int Count,bool Pad=false>
__global__ void project_rows(pp_gemm_desc d,const unsigned char* raw,void* C,const double* ea,
                            const double* eb,const __grid_constant__ Projection p,int start,int rows,int validM,int validN){
    int j=blockIdx.x*128+threadIdx.x;
    if constexpr(Pad)if(j>=validN)return;
    int64_t plane=int64_t(rows)*d.N;
    for(int i=blockIdx.y;i<rows;i+=gridDim.y){
        if constexpr(Pad)if(start+i>=validM)break;
        double x=projected_dot<Count>(p,raw+int64_t(i)*d.N+j,plane);
        ppg::finish(d,C,0,start+i,j,(x*ea[start+i])*eb[j]);
    }
}

template<bool LEADER,bool Wide=false,bool Byte=false,class Meta=int,
         bool SW128=false,bool Half=false,int SEG=0,int Stages=2,bool DoubleN=false>
__global__ void crt_pipe(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                    const __grid_constant__ CUtensorMap mb,int kp,int row0,int rows,void* dst,const __grid_constant__ Meta meta){
    constexpr bool Single=std::is_same_v<Meta,const double*>;
    static_assert(Stages==2||(Stages==3&&SW128&&(Byte||Single)));
    static_assert(!DoubleN||(Stages==2&&!Half&&SW128));
    static_assert(!SW128||(LEADER&&Wide));
    static_assert(!Half||(SW128&&!Byte));
    using Acc=std::conditional_t<Half,float,int>;
    int* raw=static_cast<int*>(dst);
    // Wide: 32x64 outputs per warp. Keep BK128 to amortize TMA setup.
    // R18 doubles the output columns per CTA. Four warp columns and two
    // warp rows keep both MMA operands live for a 64 x 64 warp tile.
    constexpr int BM=128,BN=DoubleN?256:Wide?128:64,AS=BM*64,BS=BN*64;
    constexpr int WA=DoubleN?4:2,WN=Wide?8:4,cols=DoubleN?4:2;
    extern __shared__ __align__(512) unsigned char smem[];
    auto* As=reinterpret_cast<unsigned char (*)[2][AS]>(smem);
    auto* Bs=reinterpret_cast<unsigned char (*)[2][BS]>(smem+2*Stages*AS);
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[Stages];
    if(threadIdx.x==0){init(&bars[0],LEADER?1:blockDim.x);init(&bars[1],LEADER?1:blockDim.x);if constexpr(Stages==3)init(&bars[2],1);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/cols*(16*WA),wc=w%cols*(8*WN);
    int ty=blockIdx.y,tx=blockIdx.x;
    if constexpr(Byte||Half||Single||DoubleN)grouped_tile(ty,tx,gridDim.y,gridDim.x);
    int local=ty*BM,row=row0+local,col=tx*BN,mod=blockIdx.z;
    int ar=wr+(lane&15),ak=(lane>>4)*16,br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    int ra=row+mod*d.M,rb=col+mod*d.N;
    Acc acc[WA][WN][4]={};
    float sum[2][WN][4]={};
    // Precompute the XOR with the physical 128-byte line. Both
    // slots start at identical phases of the 1024-byte swizzle.
    unsigned a128=sa+ar*128+((((sa>>7)+ar)&7)*16^ak);
    unsigned b128=sb+br*128+((((sb>>7)+br)&7)*16^bk);
    // With one participant, only the issuer needs a token. The CTA
    // rendezvous publishes completed loads and protects buffer reuse.
    const bool participant=!LEADER||threadIdx.x==0;
    Bar::arrival_token pending;
    if(participant){
        auto first=SW128?r8::issue<BM,BN,128>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,ra,rb)
                        :issue_pair<BM,BN>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,ra,rb,0,0,false);
        if constexpr(Stages==3)if(kp>128)
            pending=r8::issue<BM,BN,128>(bars[1],As[1][0],Bs[1][0],&ma,&mb,128,ra,rb);
        bars[0].wait(std::move(first));
    }
    __syncthreads();
    for(int k=0;k<kp;k+=128){
        int buf=(k/128)%Stages,next=(buf+1)%Stages;
        Bar::arrival_token token;
        if constexpr(Stages==3){
            // Slot k-1 is reusable after the preceding CTA rendezvous.
            int ahead=(buf+2)%3;
            if(participant&&k+256<kp)
                token=r8::issue<BM,BN,128>(bars[ahead],As[ahead][0],Bs[ahead][0],&ma,&mb,k+256,ra,rb);
        }else if(participant&&k+128<kp)token=SW128?
            r8::issue<BM,BN,128>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+128,ra,rb)
            :issue_pair<BM,BN>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+128,ra,rb,0,0,false);
        #pragma unroll
        for(int p=0;p<2;p++){
            #pragma unroll
            for(int kk=0;kk<2;kk++){
                int step=p*64+kk*32;
                unsigned pa=(a128+buf*2*AS)^step;
                unsigned pb=(b128+buf*2*BS)^step;
                auto a0=r6::frag_a(SW128?pa:r8::addr<true>(sa+(2*buf+p)*AS,ar,kk*32+ak));
                auto a1=r6::frag_a(SW128?pa+16*128:r8::addr<true>(sa+(2*buf+p)*AS,ar+16,kk*32+ak));
                auto a2=a0,a3=a1;
                if constexpr(DoubleN){
                    a2=r6::frag_a(pa+32*128);
                    a3=r6::frag_a(pa+48*128);
                }
                #pragma unroll
                for(int n=0;n<WN/2;n++){
                    auto b=r6::frag_a(SW128?pb+16*n*128:r8::addr<true>(sb+(2*buf+p)*BS,br+16*n,kk*32+bk));
                    v3::BRegs b0{{b.x[0],b.x[1]}},b1{{b.x[2],b.x[3]}};
                    if constexpr(Half){
                        v3::mma_f<false>(acc[0][2*n],a0,b0);v3::mma_f<false>(acc[1][2*n],a1,b0);
                        v3::mma_f<false>(acc[0][2*n+1],a0,b1);v3::mma_f<false>(acc[1][2*n+1],a1,b1);
                    }else{
                        v3::mma_i(acc[0][2*n],a0,b0);v3::mma_i(acc[1][2*n],a1,b0);
                        v3::mma_i(acc[0][2*n+1],a0,b1);v3::mma_i(acc[1][2*n+1],a1,b1);
                        if constexpr(DoubleN){
                            v3::mma_i(acc[2][2*n],a2,b0);v3::mma_i(acc[3][2*n],a3,b0);
                            v3::mma_i(acc[2][2*n+1],a2,b1);v3::mma_i(acc[3][2*n+1],a3,b1);
                        }
                    }
                }
            }
        }
        if constexpr(Half&&SEG>0){
            if((k+128)%(2*SEG)==0||k+128==kp){
                #pragma unroll
                for(int a=0;a<2;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z++){
                    sum[a][n][z]+=acc[a][n][z];acc[a][n][z]=0;
                }
            }
        }
        if(participant&&k+128<kp){
            if constexpr(Stages==3){
                bars[next].wait(std::move(pending));
                if(k+256<kp)pending=std::move(token);
            }else bars[next].wait(std::move(token));
        }
        __syncthreads();
    }
    if(threadIdx.x==0){bars[0].~Bar();bars[1].~Bar();if constexpr(Stages==3)bars[2].~Bar();}
    #pragma unroll
    for(int a=0;a<WA;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z+=(Wide?2:1)){
        int i=local+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        // N and j are even, and the partial buffer starts on a 256B boundary.
        int64_t idx=(int64_t(mod)*rows+i)*d.N+j;
        if constexpr(Half){
            #pragma unroll
            for(int u=0;u<2;u++){
                double value=SEG?sum[a][n][z+u]:acc[a][n][z+u];
                if constexpr(std::is_pointer_v<Meta>)
                    value=scalbn(value,meta[i]+meta[d.M+j+u]);
                ppg::finish(d,dst,0,i,j+u,value);
            }
        }else if constexpr(Single){
            #pragma unroll
            for(int u=0;u<2;u++)
                ppg::finish(d,dst,0,i,j+u,(double(acc[a][n][z+u])*meta[i])*meta[d.M+j+u]);
        }else if constexpr(Byte){
            static_assert(Wide);
            Reducer m=meta.plane[mod];
            unsigned lo=residue_byte(acc[a][n][z],m);
            unsigned hi=residue_byte(acc[a][n][z+1],m);
            reinterpret_cast<unsigned short*>(raw)[idx/2]=static_cast<unsigned short>(lo|(hi<<8));
        }else if constexpr(Wide)*reinterpret_cast<int2*>(raw+idx)=make_int2(acc[a][n][z],acc[a][n][z+1]);
        else raw[idx]=acc[a][n][z];
    }
}

// Move the per-row/column FP64 undo scales out of the MMA kernel. The
// dense int32 result aliases the B transpose once packing has finished.
__global__ void undo_int8(const int* raw,float* out,const double* scale,int m,int n,int64_t ldc){
    int i=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    out[int64_t(i)*ldc+j]=float((double(raw[int64_t(i)*n+j])*scale[i])*scale[m+j]);
}

// Large loose-tolerance FP32 products. The caller checks aligned geometry.
// Reject before any output write if even one vector exceeds its error budget.
template<bool Split>
bool single_byte(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.typeAB!=PP_FP32||d.typeC!=PP_FP32||d.tol<.01||d.tol>=.1||
       d.alpha!=1||d.beta!=0||d.opA!=PP_OP_N||d.K>16384)return false;
    size_t pa=size_t(d.M)*d.K,pb=size_t(d.N)*d.K;
    size_t es=r5::align256((size_t(d.M)+d.N)*sizeof(double));
    size_t staging=d.opB==PP_OP_N?pb*sizeof(float):0;
    if constexpr(Split)staging=std::max(staging,size_t(d.M)*d.N*sizeof(int));
    size_t bytes=pa+pb+es+256+staging;
    if(bytes>v2::MAX_TEMP||!r5::reserve(bytes,st))return false;
    auto* a=static_cast<signed char*>(r5::arena);
    auto* b=a+pa;
    auto* undo=reinterpret_cast<double*>(b+pb);
    auto* flag=reinterpret_cast<int*>(b+pb+es);
    CUtensorMap ma{},mb{};
    if(!r8::map2d<true,128>(ma,a,d.K,d.M,d.K,128)||
       !r8::map2d<true,128>(mb,b,d.K,d.N,d.K,Split?256:128))return false;
    constexpr int shared=96*1024;
    if constexpr(Split){
        if(cudaFuncSetAttribute(crt_pipe<true,true,false,int,true,false,0,2,true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,shared)!=cudaSuccess){
            cudaGetLastError();return false;
        }
    }else if(cudaFuncSetAttribute(crt_pipe<true,true,false,const double*,true,false,0,3>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,shared)!=cudaSuccess){
        cudaGetLastError();return false;
    }
    if(d.opB==PP_OP_N&&!r14::stage_b<float>(d,B,b+pb+es+256,st))return false;
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return false;
    r12::pack_radius<8><<<d.M,256,0,st>>>(d,A,a,undo,flag,true,1,d.K,0);
    r12::pack_radius<8><<<d.N,256,0,st>>>(d,B,b,undo+d.M,flag,false,1,d.K,0);
    int bad=1;
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&bad,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||bad)return false;
    if constexpr(Split){
        log_path("r19_int8");
        auto* raw=reinterpret_cast<int*>(b+pb+es+256);
        crt_pipe<true,true,false,int,true,false,0,2,true><<<dim3(d.N/256,d.M/128),256,shared,st>>>(
            d,ma,mb,d.K,0,d.M,raw,0);
        if(cudaPeekAtLastError()==cudaSuccess)
            undo_int8<<<dim3(d.N/256,d.M),256,0,st>>>(raw,static_cast<float*>(C),undo,d.M,d.N,d.ldc);
        return true;
    }
    log_path("r18_int8");
    crt_pipe<true,true,false,const double*,true,false,0,3><<<dim3(d.N/128,d.M/128),256,shared,st>>>(
        d,ma,mb,d.K,0,d.M,C,undo);
    return true;
}

// The same SW128 pipeline handles packed half pairs and INT8 residues.
// kp and TMA coordinates are in bytes, including for half products.
template<int SEG,bool Scaled>
bool half128(pp_gemm_desc d,const CUtensorMap& ma,const CUtensorMap& mb,void* C,cudaStream_t st,const int* exps){
    constexpr int bytes=65536;
    using Meta=std::conditional_t<Scaled,const int*,int>;
    Meta meta{};
    if constexpr(Scaled)meta=exps;
    if(cudaFuncSetAttribute(crt_pipe<true,true,false,Meta,true,true,SEG>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess){
        cudaGetLastError();return false;
    }
    crt_pipe<true,true,false,Meta,true,true,SEG><<<dim3(d.N/128,d.M/128),256,bytes,st>>>(
            d,ma,mb,2*d.K,0,d.M,C,meta);
    return true;
}

template<bool FAST64=false,bool LEADER=false,bool LAZY=false,bool RADIUS=false,bool COMPACT=false,bool Wide=false,bool R14=false,bool R15=false,bool SW128=false,bool Project=false,int Stages=2,bool DoubleN=false,bool Pad=false>
bool crt(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    static_assert(!Project||(SW128&&R15&&RADIUS&&COMPACT));
    static_assert(!Pad||(Project&&!DoubleN));
    const int validM=d.M,validN=d.N;
    if constexpr(Pad){
        d.M=divup(d.M,128)*128;
        d.N=divup(d.N,128)*128;
    }
    constexpr int BN=DoubleN?256:Wide?128:64;
    if(d.N%BN)return false;
    if((d.typeAB!=PP_FP64&&d.typeAB!=PP_FP32)||
       (d.typeC!=PP_FP64&&d.typeC!=PP_FP32)||d.batch!=1||d.M%128||d.N%64||
       d.K<64||d.K>65536||!std::isfinite(d.tol)||
       (d.tol<1e-13||d.tol>=.001||(d.typeC==PP_FP32&&d.tol<1e-5))||
       !std::isfinite(d.alpha)||!std::isfinite(d.beta)||2.0*d.M*d.N*d.K<2e8)return false;
    constexpr size_t BUDGET=3ull<<30,SLAB=(Wide?768ull:256ull)<<20;
    constexpr int BK=128;
    int kp=divup(d.K,BK)*BK;
    if(int64_t(d.K)*127*127>2147483647ll)return false;
    using Scale=typename std::conditional<RADIUS,double,int>::type;
    static_assert(!RADIUS||(LAZY&&!FAST64));
    size_t es=r5::align256((size_t(d.M)+d.N)*sizeof(Scale));
    v2::Temp scales(st),info(st);
    if(!scales.get(es)||!info.get(16))return false;
    auto* ea=static_cast<Scale*>(scales.p);auto* eb=ea+d.M;
    int* dev=static_cast<int*>(info.p);int host[4]={0,1,0,0};
    if(cudaMemsetAsync(dev,0,16,st)!=cudaSuccess)return false;
    int q=0;r3::Plan plan{};double radius=0;
    if constexpr(RADIUS){
        if(!r12::radius_plan(d.K,d.tol,radius,plan,COMPACT&&!Pad,SW128))return false;
        if constexpr(COMPACT&&!SW128){
            r3::Plan conservative{};double unused=0;
            if(d.K<4096||d.tol<1e-12||!r12::radius_plan(d.K,d.tol,unused,conservative)||
               plan.n>=conservative.n)return false;
        }
    }else{
        r4::analyze<<<d.M,256,0,st>>>(d,A,ea,dev,true,d.tol/8);
        r4::analyze<<<d.N,256,0,st>>>(d,B,eb,dev,false,d.tol/8);
        if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,16,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
            cudaStreamSynchronize(st)!=cudaSuccess||host[1]||host[0]>52)return false;
        q=std::max(8,host[0]);if(!r3::choose_plan(d.K,q,plan))return false;
    }
    bool tighter=false;
    Projection proj{};
    if constexpr(Project){
        if(d.tol>=1e-5&&plan.n>6){
            r3::Plan trial{};double candidate=0;
            if(r12::radius_plan(d.K,d.tol,candidate,trial,true,true,true)&&trial.n<plan.n){
                plan=trial;radius=candidate;tighter=true;
            }
        }
        if(radius>=0.999*0x1p47||!project_plan(plan,d.K,radius,d.tol,proj))return false;
    }
    if constexpr(FAST64){if(plan.n>8)return false;}
    size_t pa=size_t(plan.n)*d.M*kp,pb=size_t(plan.n)*d.N*kp,rb=size_t(plan.n)*d.N*(R15?1:4);
    if(pa>BUDGET||pb>BUDGET-pa||es+256>BUDGET-pa-pb)return false;
    size_t cap=std::min(SLAB,BUDGET-pa-pb-es-256)/rb;
    if(cap<size_t(d.M))cap=cap/128*128;if(!cap)return false;
    int rows=int(std::min<size_t>(cap,d.M));size_t total=pa+pb+size_t(rows)*rb;
    if(!r5::reserve(total,st))return false;
    auto* a=static_cast<signed char*>(r5::arena);auto* b=a+pa;auto* partial=reinterpret_cast<int*>(b+pb);
    CUtensorMap ma{},mb{};
    if(!r8::map2d<true,(SW128?128:64)>(ma,a,kp,uint64_t(plan.n)*d.M,kp,128)||
       !r8::map2d<true,(SW128?128:64)>(mb,b,kp,uint64_t(plan.n)*d.N,kp,BN))return false;
    // 48 KiB operand storage plus static barriers needs explicit opt-in.
    constexpr int SHMEM=2*Stages*(128+BN)*64;
    using Meta=std::conditional_t<R15,Reducers,int>;
    Meta meta{};
    if constexpr(R15)meta=make_reducers(plan);
    if(cudaFuncSetAttribute(crt_pipe<LEADER,Wide,R15,Meta,SW128,false,0,Stages,DoubleN>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHMEM)!=cudaSuccess){cudaGetLastError();return false;}
    if constexpr(R14){
        // The raw CRT slab is unused until both packing launches finish.
        if(d.opB==PP_OP_N&&d.K%32==0&&size_t(rows)*rb>=size_t(d.N)*d.K*sizeof(double))
            if(!r14::stage_b<double>(d,B,partial,st))return false;
    }
    if constexpr(RADIUS){
        if constexpr(Project){
            if(!Pad&&radius<0x1p29){
                r12::pack_radius<32><<<d.M,256,0,st>>>(d,A,a,ea,dev,true,plan.n,kp,radius,true,tighter);
                r12::pack_radius<32><<<d.N,256,0,st>>>(d,B,b,eb,dev,false,plan.n,kp,radius,true,tighter);
            }else{
                r12::pack_radius<48><<<d.M,256,0,st>>>(d,A,a,ea,dev,true,plan.n,kp,radius,!Pad,false,Pad?validM:0);
                r12::pack_radius<48><<<d.N,256,0,st>>>(d,B,b,eb,dev,false,plan.n,kp,radius,!Pad,false,Pad?validN:0);
            }
        }else{
            r12::pack_radius<0><<<d.M,256,0,st>>>(d,A,a,ea,dev,true,plan.n,kp,radius,COMPACT);
            r12::pack_radius<0><<<d.N,256,0,st>>>(d,B,b,eb,dev,false,plan.n,kp,radius,COMPACT);
        }
        if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(host,dev,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
           cudaStreamSynchronize(st)!=cudaSuccess||host[0])return false;
    }else{
        r4::pack<<<d.M,256,0,st>>>(d,A,a,ea,true,plan.n,q,kp);
        r4::pack<<<d.N,256,0,st>>>(d,B,b,eb,false,plan.n,q,kp);
        if(cudaGetLastError()!=cudaSuccess)return false;
    }
    log_path(label);
    if(trace)std::fprintf(stderr,"PP_GEMM r10 q=%d moduli=%d slab_rows=%d bk=128 stages=%d fast64=%d project=%d tighter=%d\n",q,plan.n,rows,Stages,int(FAST64),int(Project),int(tighter));
    for(int r=0;r<d.M;r+=rows){
        int n=std::min(rows,d.M-r);
        crt_pipe<LEADER,Wide,R15,Meta,SW128,false,0,Stages,DoubleN><<<dim3(d.N/BN,n/128,plan.n),256,SHMEM,st>>>(d,ma,mb,kp,r,n,partial,meta);
        int64_t count=int64_t(n)*d.N;
        if constexpr(Project){
            dim3 grid(d.N/128,std::min(n,65535));
            auto* bytes=reinterpret_cast<const unsigned char*>(partial);
            if(plan.n==12)project_rows<12,Pad><<<grid,128,0,st>>>(d,bytes,C,ea,eb,proj,r,n,validM,validN);
            else if(plan.n==6)project_rows<6,Pad><<<grid,128,0,st>>>(d,bytes,C,ea,eb,proj,r,n,validM,validN);
            else project_rows<0,Pad><<<grid,128,0,st>>>(d,bytes,C,ea,eb,proj,r,n,validM,validN);
        }else if constexpr(R15){
            int blocks=int(std::min<int64_t>(65535,(count+255)/256));
            auto* bytes=reinterpret_cast<const unsigned char*>(partial);
            if(plan.n<=12)reconstruct_lazy<double,QuotientSum<3,true>><<<blocks,256,0,st>>>(d,bytes,C,ea,eb,plan,r,n);
            else reconstruct_lazy<double,QuotientSum<4,true>><<<blocks,256,0,st>>>(d,bytes,C,ea,eb,plan,r,n);
        }else if constexpr(R14){
            int blocks=int(std::min<int64_t>(65535,(count+255)/256));
            if(plan.n<=12)reconstruct_lazy<double,QuotientSum<3>><<<blocks,256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
            else reconstruct_lazy<double,QuotientSum<4>><<<blocks,256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
        }
        else if constexpr(FAST64) r9::reconstruct64<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
        else if constexpr(LAZY) reconstruct_lazy<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
        else r3::crt_reconstruct<<<int(std::min<int64_t>(65535,(count+255)/256)),256,0,st>>>(d,partial,C,ea,eb,plan,r,n);
    }
    return true;
}


template<int SEG,bool BALANCED,bool LEADER=false,bool JOIN=false,bool Wide=false,bool R14=false,bool R15=false>
__global__ void mixed_pipe(pp_gemm_desc d,const __grid_constant__ CUtensorMap ma,
                          const __grid_constant__ CUtensorMap mb,void* C,const int* ea,const int* eb){
    constexpr int BM=BALANCED?64:128,BN=(Wide||BALANCED)?64:32,WA=BALANCED?1:2,WN=(Wide||BALANCED)?4:2,AS=BM*64,BS=BN*64;
    // Leave the baseline's staging static. The wider variant needs
    // opt-in dynamic storage for 48 KiB plus the two static barriers.
    extern __shared__ __align__(512) unsigned char smem[];
    __shared__ __align__(512) unsigned char fixed[Wide?1:4*(AS+BS)];
    auto* storage=Wide?smem:fixed;
    auto* As=reinterpret_cast<unsigned char (*)[2][AS]>(storage);
    auto* Bs=reinterpret_cast<unsigned char (*)[2][BS]>(storage+4*AS);
    using Bar=r8::Bar;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bars[2];
    if(threadIdx.x==0){init(&bars[0],LEADER?1:blockDim.x);init(&bars[1],LEADER?1:blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int lane=threadIdx.x&31,w=threadIdx.x>>5,wr=w/2*(16*WA),wc=w%2*(8*WN);
    int ty=blockIdx.y,tx=blockIdx.x;
    if constexpr(R15)grouped_tile(ty,tx,gridDim.y,gridDim.x);
    int row=ty*BM,col=tx*BN,ar=wr+(lane&15),ak=(lane>>4)*16;
    int br=wc+(lane&7)+(lane>>4)*8,bk=((lane>>3)&1)*16;
    unsigned sa=static_cast<unsigned>(__cvta_generic_to_shared(As)),sb=static_cast<unsigned>(__cvta_generic_to_shared(Bs));
    float localSum[WA][WN][4]={};
    float hi[WA][WN][4]={},cross[WA][WN][4]={},sum[WA][WN][4]={},comp[WA][WN][4]={};
    // With one participant, only the issuer needs a token. The CTA
    // rendezvous publishes completed loads and protects buffer reuse.
    const bool participant=!LEADER||threadIdx.x==0;
    if(participant){
        auto first=JOIN
            ? r8::issue<2*BM,2*BN>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,2*row,2*col)
            : issue_pair<BM,BN>(bars[0],As[0][0],Bs[0][0],&ma,&mb,0,row,col,d.M,d.N,true);
        bars[0].wait(std::move(first));
    }
    __syncthreads();
    for(int k=0;k<d.K*2;k+=64){
        int buf=(k/64)&1,next=buf^1;
        Bar::arrival_token token;
        if(participant&&k+64<d.K*2)token=JOIN
            ? r8::issue<2*BM,2*BN>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+64,2*row,2*col)
            : issue_pair<BM,BN>(bars[next],As[next][0],Bs[next][0],&ma,&mb,k+64,row,col,d.M,d.N,true);
        #pragma unroll
        for(int kk=0;kk<2;kk++){
            v3::ARegs ah[WA],al[WA];
            #pragma unroll
            for(int a=0;a<WA;a++){
                ah[a]=r6::frag_a(r8::addr<true>(sa+2*buf*AS,ar+16*a,kk*32+ak));
                al[a]=r6::frag_a(r8::addr<true>(sa+(2*buf+1)*AS,ar+16*a,kk*32+ak));
            }
            #pragma unroll
            for(int n=0;n<WN/2;n++){
                auto bh=r6::frag_a(r8::addr<true>(sb+2*buf*BS,br+16*n,kk*32+bk));
                auto bl=r6::frag_a(r8::addr<true>(sb+(2*buf+1)*BS,br+16*n,kk*32+bk));
                v3::BRegs b[2]={{{bh.x[0],bh.x[1]}},{{bh.x[2],bh.x[3]}}};
                v3::BRegs l[2]={{{bl.x[0],bl.x[1]}},{{bl.x[2],bl.x[3]}}};
                #pragma unroll
                for(int a=0;a<WA;a++)for(int j=0;j<2;j++){
                    v3::mma_f<false>(hi[a][2*n+j],ah[a],b[j]);
                    v3::mma_f<false>(cross[a][2*n+j],ah[a],l[j]);
                    v3::mma_f<false>(cross[a][2*n+j],al[a],b[j]);
                }
            }
        }
        if((k+64)%(SEG*2)==0||k+64==d.K*2){
            #pragma unroll
            for(int a=0;a<WA;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z++){
                if constexpr(R15){
                    // Keep the small cross terms in their own MMA chain
                    // for 512 K. Feed the outer rounding residual into the
                    // next local group, removing a full compensation tile.
                    float part=__fadd_rn(localSum[a][n][z],hi[a][n][z]);
                    hi[a][n][z]=0;
                    if((k+64)%(16*SEG)==0||k+64==d.K*2){
                        float v=fmaf(cross[a][n][z],0x1p-10f,part);
                        float prev=sum[a][n][z],t=__fadd_rn(prev,v);
                        localSum[a][n][z]=__fsub_rn(v,__fsub_rn(t,prev));
                        sum[a][n][z]=t;
                        cross[a][n][z]=0;
                    }else localSum[a][n][z]=part;
                    continue;
                }
                {
                    float v=fmaf(cross[a][n][z],0x1p-10f,hi[a][n][z]);
                    if constexpr(R14){
                        // Eight segments per local reduction. Flush partial
                        // groups at K tails before the compensated outer sum.
                        localSum[a][n][z]=__fadd_rn(localSum[a][n][z],v);
                        if((k+64)%(16*SEG)!=0&&k+64!=d.K*2){
                            hi[a][n][z]=0;cross[a][n][z]=0;
                            continue;
                        }
                        v=localSum[a][n][z];localSum[a][n][z]=0;
                    }
                    float y=__fsub_rn(v,comp[a][n][z]);
                    float t=__fadd_rn(sum[a][n][z],y);
                    comp[a][n][z]=__fsub_rn(__fsub_rn(t,sum[a][n][z]),y);sum[a][n][z]=t;
                }
                hi[a][n][z]=0;cross[a][n][z]=0;
            }
        }
        if(participant&&k+64<d.K*2)bars[next].wait(std::move(token));
        __syncthreads();
    }
    if(threadIdx.x==0){bars[0].~Bar();bars[1].~Bar();}
    #pragma unroll
    for(int a=0;a<WA;a++)for(int n=0;n<WN;n++)for(int z=0;z<4;z++){
        int i=row+wr+16*a+lane/4+(z>=2?8:0),j=col+wc+8*n+(lane%4)*2+(z&1);
        ppg::finish(d,C,0,i,j,scalbn(double(sum[a][n][z]),ea[i]+eb[j]));
    }
}

template<int SEG,bool BALANCED,bool LEADER=false,bool JOIN=false,bool Wide=false,bool R14=false,bool R15=false>
bool mixed(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st,const char* label){
    constexpr int BM=BALANCED?64:128,BN=(Wide||BALANCED)?64:32;
    if((d.typeAB!=PP_FP32&&d.typeAB!=PP_FP64)||d.batch!=1||d.M%BM||d.N%BN||d.K%32||
       d.K<64||d.K>16384||!std::isfinite(d.tol)||d.tol<1e-5||d.tol>=.001||
       (d.typeC!=PP_FP32&&d.typeC!=PP_FP64)||!std::isfinite(d.alpha)||!std::isfinite(d.beta)||
       2.0*d.M*d.N*d.K<2e8)return false;
    double eps=std::min(1e-6,d.tol/32),u=0x1p-24;
    double r=0x1p-11+sqrt(double(d.K))*0x1p-24+eps;
    double ck=(R15?16:2)*SEG;
    double g=SEG*u/(1-SEG*u),g2=ck*u/(1-ck*u);
    // Conservative arithmetic-model margin, not a proof of all tensor/epilogue behaviors.
    const double group_error=R15?(8*u/(1-8*u))*(1+4*r):R14?(7*u/(1-7*u))*(1+4*r):0;
    if(group_error+2*eps+eps*eps+r*r+2*g*(1+r)*(1+r)+4*g2*r*(1+r)+5e-7>=d.tol)return false;
    size_t ra=d.M,rb=d.N,pa=r5::align256(ra*d.K*4),pb=r5::align256(rb*d.K*4),es=r5::align256((ra+rb)*4);
    size_t used=pa+pb+es+256;
    if(used>v2::MAX_TEMP)return false;
    size_t scratch=R14&&d.opB==PP_OP_N?size_t(d.N)*d.K*(d.typeAB==PP_FP64?8:4):0;
    if(scratch>v2::MAX_TEMP-used)scratch=0;
    if(!r5::reserve(used+scratch,st))return false;
    auto* a=static_cast<__half*>(r5::arena);auto* b=reinterpret_cast<__half*>(reinterpret_cast<char*>(a)+pa);
    auto* ea=reinterpret_cast<int*>(reinterpret_cast<char*>(b)+pb);auto* eb=ea+d.M;
    int* flag=reinterpret_cast<int*>(reinterpret_cast<char*>(ea)+es);int host=1;
    CUtensorMap ma{},mb{};
    if(!r8::map2d<true>(ma,a,uint64_t(d.K)*2,2ull*d.M,uint64_t(d.K)*2,JOIN?2*BM:BM)||
       !r8::map2d<true>(mb,b,uint64_t(d.K)*2,2ull*d.N,uint64_t(d.K)*2,JOIN?2*BN:BN))return false;
    constexpr int bytes=4*(BM+BN)*64;
    if constexpr(Wide){
        if(cudaFuncSetAttribute(mixed_pipe<SEG,BALANCED,LEADER,JOIN,Wide,R14,R15>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess){
            cudaGetLastError();return false;
        }
    }
    if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return false;
    if constexpr(R14){
        if(scratch){
            auto* tmp=static_cast<char*>(r5::arena)+used;
            bool ok=d.typeAB==PP_FP64?r14::stage_b<double>(d,B,tmp,st):
                                     r14::stage_b<float>(d,B,tmp,st);
            if(!ok)return false;
        }
    }
    r1_a2::pack_fast<2,(JOIN?BM:0)><<<d.M,256,0,st>>>(d,A,a,ea,flag,true,eps);
    r1_a2::pack_fast<2,(JOIN?BN:0)><<<d.N,256,0,st>>>(d,B,b,eb,flag,false,eps);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpyAsync(&host,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
       cudaStreamSynchronize(st)!=cudaSuccess||host)return false;
    log_path(label);
    mixed_pipe<SEG,BALANCED,LEADER,JOIN,Wide,R14,R15><<<dim3(d.N/BN,d.M/BM),256,(Wide?bytes:0),st>>>(d,ma,mb,C,ea,eb);
    return true;
}

bool dispatch(const char* mode,pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(d.M<=0||d.N<=0||d.K<=0)return false;
    if(same(mode,"r15_compact"))return crt<false,true,true,true,true,true,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r15_radius"))return crt<false,true,true,true,false,true,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r15_mixed"))return mixed<64,false,true,true,true,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r14_compact"))return crt<false,true,true,true,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r14_radius"))return crt<false,true,true,true,false,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r14_mixed"))return mixed<64,false,true,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r13_compact"))return crt<false,true,true,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r13_radius"))return crt<false,true,true,true,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r13_mixed"))return mixed<64,false,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r12_compact"))return crt<false,true,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r12_radius"))return crt<false,true,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r12_join"))return mixed<64,false,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r11_crt"))return crt<false,true,true>(d,A,B,C,st,mode);
    if(same(mode,"r11_leader"))return crt<false,true,false>(d,A,B,C,st,mode);
    if(same(mode,"r11_lazy"))return crt<false,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r11_mixed"))return mixed<64,false,true>(d,A,B,C,st,mode);
    if(same(mode,"r10_crt_pipe"))return crt<false>(d,A,B,C,st,mode);
    if(same(mode,"r10_crt_fast64"))return crt<true>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_pipe"))return mixed<64,false>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_balanced"))return mixed<64,true>(d,A,B,C,st,mode);
    if(same(mode,"r10_mixed_seg128"))return mixed<128,true>(d,A,B,C,st,mode);
    return false;
}
} // namespace r10
