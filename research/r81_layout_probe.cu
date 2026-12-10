// Standalone hardware layout check, not part of submission.
// Test physical 128-byte line swizzle, old row XOR, and linear control.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <utility>
using Bar=cuda::barrier<cuda::thread_scope_block>;
constexpr int W=256,H=256,TW=64,TH=128;
#define CUDA(x) do{cudaError_t s=(x);if(s!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(s));return 1;}}while(0)
template<bool SW,int OFFSET>
__global__ void probe(const __grid_constant__ CUtensorMap map,const unsigned char* input,unsigned* errors,unsigned char* physical){
    __shared__ __align__(512) unsigned char storage[TW*TH+512];
    unsigned char* tile=storage+OFFSET;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bar;
    if(threadIdx.x==0){init(&bar,blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int x=blockIdx.x*TW,y=blockIdx.y*TH;
    Bar::arrival_token token;
    if(threadIdx.x==0){
        int32_t coords[2]={x,y};
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,tile,&map,coords,cuda::device::barrier_native_handle(bar));
        token=cuda::device::barrier_arrive_tx(bar,1,TW*TH);
    }else token=bar.arrive();
    bar.wait(std::move(token));
    unsigned base=static_cast<unsigned>(__cvta_generic_to_shared(tile));
    unsigned bad=0,old=0;
    for(int i=threadIdx.x;i<TW*TH;i+=blockDim.x){
        int r=i/TW,c=i%TW,chunk=c/16,phase=((base+r*TW)>>7)&3;
        int pos=r*TW+(SW?(chunk^phase):chunk)*16+(c&15);
        int prev=r*TW+(SW?(chunk^(r&3)):chunk)*16+(c&15);
        unsigned char expected=input[(y+r)*W+x+c];
        bad+=tile[pos]!=expected;old+=tile[prev]!=expected;
        if(blockIdx.x==0&&blockIdx.y==0)physical[i]=tile[i];
    }
    atomicAdd(errors,bad);atomicAdd(errors+1,old);
    __syncthreads();if(threadIdx.x==0)bar.~Bar();
}
template<bool SW,int OFFSET>
int run(const unsigned char* a,unsigned* e,unsigned char* physical){
    CUtensorMap map{};uint64_t dims[2]={W,H},stride[1]={W};uint32_t box[2]={TW,TH},elem[2]={1,1};
    CUresult rc=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<unsigned char*>(a),dims,stride,box,elem,
       CU_TENSOR_MAP_INTERLEAVE_NONE,SW?CU_TENSOR_MAP_SWIZZLE_64B:CU_TENSOR_MAP_SWIZZLE_NONE,
       CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(rc!=CUDA_SUCCESS){fprintf(stderr,"map error=%d\n",int(rc));return 2;}
    CUDA(cudaMemset(e,0,8));probe<SW,OFFSET><<<dim3(W/TW,H/TH),256>>>(map,a,e,physical);
    CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
    unsigned h[2];CUDA(cudaMemcpy(h,e,8,cudaMemcpyDeviceToHost));
    printf("LAYOUT sw=%d offset=%d corrected_errors=%u old_errors=%u bytes=%d status=%s\n",int(SW),OFFSET,h[0],h[1],W*H,h[0]?"FAIL":"PASS");
    if(h[0]){std::vector<unsigned char> dump(TW*TH);CUDA(cudaMemcpy(dump.data(),physical,dump.size(),cudaMemcpyDeviceToHost));
        for(int r=0;r<8;r++){printf("physical row %d:",r);for(int c=0;c<64;c++)printf(" %02x",dump[r*64+c]);puts("");}}
    return h[0]?3:0;
}
int main(){
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));printf("device=%s cc=%d.%d\n",prop.name,prop.major,prop.minor);
    unsigned char *a=nullptr,*physical=nullptr;unsigned* e=nullptr;
    CUDA(cudaMalloc(&a,W*H));CUDA(cudaMalloc(&physical,TW*TH));CUDA(cudaMalloc(&e,8));
    std::vector<unsigned char> h(W*H);
    for(int r=0;r<H;r++)for(int c=0;c<W;c++)h[r*W+c]=(r*17+c*31+(c/16)*7)%251;
    CUDA(cudaMemcpy(a,h.data(),h.size(),cudaMemcpyHostToDevice));
    int rc=0;rc|=run<false,0>(a,e,physical);rc|=run<true,0>(a,e,physical);
    rc|=run<true,128>(a,e,physical);rc|=run<true,256>(a,e,physical);rc|=run<true,384>(a,e,physical);
    CUDA(cudaFree(a));CUDA(cudaFree(e));CUDA(cudaFree(physical));return rc;
}
