// fit_and_align.cu - two more demos for page 02 of the vLLM CUDA tutorial.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o fit_and_align fit_and_align.cu
// Run:    ./fit_and_align fit | align | crash
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                              \
  do {                                                                                                \
    cudaError_t e_ = (call);                                                                          \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

// ---- fit: how many thread blocks does one SM really hold at the same time?
__global__ void count_neighbours(int* running, int* most) {
  extern __shared__ char dyn[];
  int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) {
    ((volatile char*)dyn)[0] = 1;
    atomicMax(&most[sm], atomicAdd(&running[sm], 1) + 1);
    const long long t0 = clock64(); while (clock64() - t0 < 200000) {}        // stay long enough to meet the others
    atomicAdd(&running[sm], -1);
  }
  __syncthreads();
}
static void demo_fit() {
  cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  int reserved; CUDA_CHECK(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, 0));
  printf("per SM: %d threads, %zu KiB shared memory; the driver keeps %d bytes per block for itself\n", p.maxThreadsPerMultiProcessor, p.sharedMemPerMultiprocessor / 1024, reserved);
  int *running, *most;
  CUDA_CHECK(cudaMalloc(&running, 256 * 4)); CUDA_CHECK(cudaMalloc(&most, 256 * 4));
  CUDA_CHECK(cudaFuncSetAttribute(count_neighbours, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
  for (auto [threads, kib] : {std::pair{128, 1}, {128, 8}, {128, 10}, {128, 33}, {128, 51}, {256, 1}, {1024, 1}}) {
    CUDA_CHECK(cudaMemset(running, 0, 1024)); CUDA_CHECK(cudaMemset(most, 0, 1024));
    count_neighbours<<<46 * 32, threads, kib * 1024>>>(running, most);
    std::vector<int> m(256); CUDA_CHECK(cudaMemcpy(m.data(), most, 1024, cudaMemcpyDeviceToHost));
    printf("%4d threads, %2d KiB shared per block: at most %2d blocks on one SM\n", threads, kib, *std::max_element(m.begin(), m.end()));
  }
}

// ---- align: 128 key bytes, then a 4-byte scale, per row. Read them byte by byte and 16 bytes at a time.
__global__ void sum_bytes(const uint8_t* p, uint32_t* out, size_t n) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) acc += p[i];
  atomicAdd(out, acc);
}
__global__ void sum_16(const uint8_t* p, uint32_t* out, size_t n) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 16; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = ((const uint4*)p)[i];                                     // needs an address divisible by 16
    for (uint32_t w : {v.x, v.y, v.z, v.w}) acc += (w & 255) + (w >> 8 & 255) + (w >> 16 & 255) + (w >> 24);
  }
  atomicAdd(out, acc);
}
static void demo_align() {
  const size_t n = 256u << 20;
  uint8_t* p; uint32_t* out; CUDA_CHECK(cudaMalloc(&p, n + 16)); CUDA_CHECK(cudaMalloc(&out, 4)); CUDA_CHECK(cudaMemset(p, 1, n + 16));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  auto run = [&](const char* name, auto kernel) {
    std::vector<float> ms;
    for (int i = 0; i < 10; i++) {
      cudaMemsetAsync(out, 0, 4); cudaEventRecord(a); kernel<<<46 * 8, 256>>>(p, out, n); cudaEventRecord(b);
      CUDA_CHECK(cudaEventSynchronize(b)); float t; cudaEventElapsedTime(&t, a, b); if (i) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    uint32_t s; CUDA_CHECK(cudaMemcpy(&s, out, 4, cudaMemcpyDeviceToHost));
    printf("%-22s %7.3f ms  %6.0f GB/s  sum %u\n", name, ms[4], n / ms[4] / 1e6, s);
  };
  run("1 byte per load", sum_bytes);
  run("16 bytes per load", sum_16);
}
static void demo_crash() {
  uint8_t* p; uint32_t* out; CUDA_CHECK(cudaMalloc(&p, 4096)); CUDA_CHECK(cudaMalloc(&out, 4));
  sum_16<<<1, 32>>>(p + 132, out, 1024);                                      // row 1 of a 132-byte row
  printf("16-byte loads from address + 132: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "";
  if (!strcmp(m, "fit")) demo_fit();
  else if (!strcmp(m, "align")) demo_align();
  else if (!strcmp(m, "crash")) demo_crash();
  else { printf("usage: fit_and_align fit | align | crash\n"); return 1; }
  return 0;
}
