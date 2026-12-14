// pitfalls.cu - three launch and integer mistakes for page 01 of the vLLM CUDA tutorial
// ("Easy to get wrong"). Each compiles without a warning; the output shows what goes wrong.
//
// Build:  nvcc -O2 -lineinfo -arch=sm_120 -o pitfalls pitfalls.cu
// Run:    ./pitfalls smem | bounds | int32    (no argument: all three)
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

// ---- smem: dynamic shared memory above 48 KiB needs cudaFuncSetAttribute first.
__global__ void dyn_smem(float* out) {
  extern __shared__ float s[];                    // size = the launch's 3rd argument
  s[threadIdx.x] = threadIdx.x;
  __syncthreads();
  if (threadIdx.x == 0) *out = s[127];
}

// ---- bounds: a kernel compiled for at most 128 threads per block.
__global__ void __launch_bounds__(128) lb128(float* out) {
  out[threadIdx.x] = threadIdx.x;
}

// ---- int32: a cache block's element offset, block number x elements per block.
__global__ void offsets(int* o32, long long* o64, int block, int stride) {
  *o32 = block * stride;                          // int x int is an int: wraps past 2^31 - 1
  *o64 = static_cast<int64_t>(block) * stride;    // the 2024 kernel's fix: widen before multiplying
}

// Two errors per launch: a refused launch shows in cudaGetLastError, a fault while
// running shows in cudaDeviceSynchronize. Reading both also clears the launch error.
static void check(const char* what) {
  cudaError_t launch = cudaGetLastError(), run = cudaDeviceSynchronize();
  printf("%-38s launch: %s, sync: %s\n", what, cudaGetErrorString(launch), cudaGetErrorString(run));
}

int main(int argc, char** argv) {
  const char* what = argc > 1 ? argv[1] : "all";
  const bool all = !strcmp(what, "all");
  if (!all && strcmp(what, "smem") && strcmp(what, "bounds") && strcmp(what, "int32")) {
    printf("usage: %s smem|bounds|int32|all\n", argv[0]);
    return 2;
  }
  float* out;
  cudaMalloc(&out, 256 * sizeof(float));

  if (all || !strcmp(what, "smem")) {
    dyn_smem<<<1, 128, 49152>>>(out);             check("smem 49,152 B, no attribute");
    dyn_smem<<<1, 128, 49156>>>(out);             check("smem 49,156 B, no attribute");
    cudaFuncSetAttribute(dyn_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    dyn_smem<<<1, 128, 65536>>>(out);             check("smem 65,536 B, attribute 65,536");
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    printf("%-38s %d B\n", "opt-in ceiling per block", optin);
    for (int bytes : {optin, optin + 4}) {
      cudaError_t e = cudaFuncSetAttribute(dyn_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      printf("attribute %-28d %s\n", bytes, cudaGetErrorString(e));
    }
    cudaGetLastError();   // a failed API call also sets the last error: clear it before check()
  }

  if (all || !strcmp(what, "bounds")) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, lb128);
    printf("%-38s maxThreadsPerBlock = %d\n", "lb128 (__launch_bounds__(128))", fa.maxThreadsPerBlock);
    lb128<<<1, 128>>>(out);                       check("__launch_bounds__(128), 128 threads");
    lb128<<<1, 256>>>(out);                       check("__launch_bounds__(128), 256 threads");
  }

  if (all || !strcmp(what, "int32")) {
    int* o32; long long* o64; int h32; long long h64;
    cudaMalloc(&o32, sizeof(int)); cudaMalloc(&o64, sizeof(long long));
    // 16,384 = 8 KV heads x 128 dims x 16 slots: kv_block_stride of the running example.
    // 28,107: the last block of an H100's 28,108-block cache. 131,072: the first that wraps.
    for (int block : {28107, 131071, 131072, 200000}) {
      offsets<<<1, 1>>>(o32, o64, block, 16384);
      cudaMemcpy(&h32, o32, sizeof h32, cudaMemcpyDeviceToHost);
      cudaMemcpy(&h64, o64, sizeof h64, cudaMemcpyDeviceToHost);
      printf("block %7d x 16,384: int32 %12d  int64 %11lld\n", block, h32, h64);
    }
  }
  return 0;
}
