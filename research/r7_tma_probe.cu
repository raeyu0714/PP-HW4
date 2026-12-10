// Standalone TMA feasibility probe, not linked to GEMM or submission.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <utility>
#define CUDA(x) do{cudaError_t s=(x);if(s!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(s));return 1;}}while(0)
using Bar=cuda::barrier<cuda::thread_scope_block>;
constexpr int W=256,H=256,TW=64,TH=64;
__global__ void tma_probe(const __grid_constant__ CUtensorMap map,unsigned char* out){
    __shared__ __align__(128) unsigned char tile[TW*TH];
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Bar bar;
    if(threadIdx.x==0){init(&bar,blockDim.x);cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);}
    __syncthreads();
    int x=blockIdx.x*TW,y=blockIdx.y*TH;
    Bar::arrival_token token;
    if(threadIdx.x==0){
        int32_t coords[2]={x,y};
        cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,tile,&map,coords,cuda::device::barrier_native_handle(bar));
        token=cuda::device::barrier_arrive_tx(bar,1,sizeof(tile));
    }else token=bar.arrive();
    bar.wait(std::move(token));
    for(int i=threadIdx.x;i<TW*TH;i+=blockDim.x)out[(y+i/TW)*W+x+i%TW]=tile[i];
    __syncthreads();
    if(threadIdx.x==0)bar.~Bar();
}
int main(){
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
    printf("device=%s cc=%d.%d\n",prop.name,prop.major,prop.minor);
    unsigned char *a=nullptr,*b=nullptr;
    CUDA(cudaMalloc(&a,W*H));CUDA(cudaMalloc(&b,W*H));
    std::vector<unsigned char> input(W*H),output(W*H);
    for(int i=0;i<W*H;i++)input[i]=(i*31+(i/W)*17)%251;
    CUDA(cudaMemcpy(a,input.data(),input.size(),cudaMemcpyHostToDevice));
    CUtensorMap map{};uint64_t dim[2]={W,H},stride[1]={W};uint32_t box[2]={TW,TH},elem[2]={1,1};
    CUresult rc=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,a,dim,stride,box,elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(rc!=CUDA_SUCCESS){fprintf(stderr,"tensor map encode=%d\n",int(rc));return 2;}
    tma_probe<<<dim3(W/TW,H/TH),128>>>(map,b);CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(output.data(),b,output.size(),cudaMemcpyDeviceToHost));
    size_t errors=0;for(size_t i=0;i<input.size();i++)errors+=input[i]!=output[i];
    printf("TMA_PROBE status=%s errors=%zu bytes=%zu\n",errors?"FAIL":"PASS",errors,input.size());
    CUDA(cudaFree(a));CUDA(cudaFree(b));return errors?3:0;
}
