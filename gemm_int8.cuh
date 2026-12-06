// Experimental base-128 signed-digit decomposition.
// Included after gemm_v2.cuh, inside the same translation unit.
namespace v2 {
using IA=w::fragment<w::matrix_a,16,16,16,signed char,w::row_major>;
using IB=w::fragment<w::matrix_b,16,16,16,signed char,w::col_major>;
using IC=w::fragment<w::accumulator,16,16,16,int>;

// Accumulate all slice pairs of equal degree into the same exact INT32
// fragment. |digit|<=64; P*4096*K must be <= INT_MAX.
// Every tile uses 4 warps, each responsible for one 16x16 output.
template<int P>
__global__ void integer_tiles(pp_gemm_desc d,const signed char* A,const signed char* B,
                              const int* ea,const int* eb,void* C) {
    __shared__ __align__(32) signed char As[P][32][32],Bs[P][32][32];
    __shared__ __align__(32) int out[32][32];
    int t=threadIdx.x,warp=t/32,wr=(warp/2)*16,wc=(warp%2)*16;
    int row=blockIdx.y*32,col=blockIdx.x*32,b=blockIdx.z;
    int64_t pa=int64_t(d.batch)*d.M*d.K,pb=int64_t(d.batch)*d.N*d.K;
    IC acc[P];
    #pragma unroll
    for(int p=0;p<P;p++)w::fill_fragment(acc[p],0);
    for(int k0=0;k0<d.K;k0+=16){
        #pragma unroll
        for(int p=0;p<P;p++){
            for(int x=t;x<512;x+=128){
                int r=x/16,k=x%16;
                As[p][r][k]=(row+r<d.M&&k0+k<d.K)?
                  A[p*pa+(int64_t(b)*d.M+row+r)*d.K+k0+k]:0;
                Bs[p][r][k]=(col+r<d.N&&k0+k<d.K)?
                  B[p*pb+(int64_t(b)*d.N+col+r)*d.K+k0+k]:0;
            }
        }
        __syncthreads();
        IA af[P];IB bf[P];
        #pragma unroll
        for(int p=0;p<P;p++){
            w::load_matrix_sync(af[p],&As[p][wr][0],32);
            w::load_matrix_sync(bf[p],&Bs[p][wc][0],32);
        }
        #pragma unroll
        for(int i=0;i<P;i++){
            #pragma unroll
            for(int j=0;j<P-i;j++){
                w::mma_sync(acc[i+j],af[i],bf[j],acc[i+j]);
            }
        }
        __syncthreads();
    }
    // Reconstruct small contributions first, then the leading product.
    double vals[8]={};
    #pragma unroll
    for(int p=P-1;p>=0;p--){
        w::store_matrix_sync(&out[wr][wc],acc[p],32,w::mem_row_major);
        __syncthreads();
        #pragma unroll
        for(int z=0;z<8;z++){
            int x=t+128*z;
            vals[z]+=ldexp(double(out[x/32][x%32]),-12-7*p);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int z=0;z<8;z++){
        int x=t+128*z,i=row+x/32,j=col+x%32;
        if(i<d.M&&j<d.N){
            double v=scalbn(vals[z],ea[int64_t(b)*d.M+i]+eb[int64_t(b)*d.N+j]);
            ppg::finish(d,C,b,i,j,v);
        }
    }
}
template<int P>
bool packed_integer(pp_gemm_desc d,const void* A,const void* B,void* C,cudaStream_t st){
    if(int64_t(P)*4096*d.K>2147483647ll)return false;
    Packed p(st);
    // Guard only representation error; omitted product terms and reconstruction
    // also contribute to the output error. This is an experimental forced path.
    if(!p.prepare<P,true>(d,A,B,st,d.tol/32.0))return false;
    log_path(P==6?"v2_int8_6":P==7?"v2_int8_7":"v2_int8_8");
    integer_tiles<P><<<dim3(divup(d.N,32),divup(d.M,32),d.batch),128,0,st>>>
        (d,static_cast<const signed char*>(p.a.p),static_cast<const signed char*>(p.b.p),p.ea,p.eb,C);
    return true;
}
} // namespace v2
