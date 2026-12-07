// cuda_basics.cu - tiny kernels for page 01 of the vLLM CUDA tutorial.
// Each one shows one idea the 2024 PagedAttention kernel relies on.
//
// Build:  nvcc -O2 -lineinfo -arch=sm_120 -o cuda_basics cuda_basics.cu
// Run:    ./cuda_basics ids | props | copy | shuffle | smem | race | bank
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                              \
  do {                                                                                                \
    cudaError_t e_ = (call);                                                                          \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

// ---- ids: who am I? The running example's block is 128 threads = 4 warps.
__global__ void whoami() {
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int thread_group = t / 2, offset = t % 2;   // THREAD_GROUP_SIZE = 2 when BLOCK_SIZE = 16
  if (lane == 0 || lane == 31 || t == 40 || t == 41)
    printf("blockIdx=(%d,%d,%d) threadIdx.x=%3d -> warp %d lane %2d | thread group %2d offset %d\n",
           blockIdx.x, blockIdx.y, blockIdx.z, t, warp, lane, thread_group, offset);
}

// ---- copy: the same bytes, read three ways.
__global__ void copy_coalesced(const float* in, float* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];                     // neighbours read neighbours: 32 x 4 B = 128 B per warp
}
__global__ void copy_strided(const float* in, float* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t j = (i * 32) % n + (i * 32) / n;        // neighbours are 128 B apart: one transaction each
  if (i < n) out[i] = in[j];
}
__global__ void copy_vec16(const uint4* in, uint4* out, size_t n16) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n16) out[i] = in[i];                   // one 16-byte load per thread: 512 B per warp
}

// ---- shuffle: a warp adds 32 numbers without shared memory.
__global__ void shuffle_sum() {
  const int lane = threadIdx.x;
  float v = lane;                                 // lane i holds i; the total is 0 + 1 + ... + 31 = 496
  for (int mask = 16; mask >= 1; mask /= 2) {
    float other = __shfl_xor_sync(0xffffffffu, v, mask);
    v += other;
    if (lane < 4) printf("mask %2d: lane %d got %5.0f from lane %2d -> %5.0f\n", mask, lane, other, lane ^ mask, v);
  }
  // The kernel's thread groups stop early: with THREAD_GROUP_SIZE 2 only mask 1 runs,
  // so lanes 2k and 2k+1 share a sum and the other pairs stay separate.
}

// ---- smem / race: four warps combine their partial sums through shared memory.
template <bool SYNC>
__global__ void block_sum(const float* in, float* out) {
  __shared__ float red_smem[4];
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  float v = in[t];
  for (int mask = 16; mask >= 1; mask /= 2) v += __shfl_xor_sync(0xffffffffu, v, mask);
  if (lane == 0) red_smem[warp] = v;              // each warp leader writes its sum
  if (SYNC) __syncthreads();                      // without it, warp 0 may read before others wrote
  if (t == 0) *out = red_smem[0] + red_smem[1] + red_smem[2] + red_smem[3];
}

// ---- bank: 32 threads read shared memory with stride 1 (no conflict) or 32 (all in one bank).
template <int STRIDE>
__global__ void bank_kernel(float* out, int reps) {
  __shared__ float s[32 * 33];
  for (int i = threadIdx.x; i < 32 * 33; i += blockDim.x) s[i] = i;
  __syncthreads();
  float acc = 0.f;
  const int lane = threadIdx.x % 32;
  for (int r = 0; r < reps; r++) acc += s[(lane * STRIDE + r) % (32 * 33)];
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

template <typename F>
float time_ms(F f, int iters = 50) {
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < 5; i++) f();   // warm up: clocks ramp, caches and TLBs fill
  cudaEventRecord(a);
  for (int i = 0; i < iters; i++) f();
  cudaEventRecord(b);
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms; cudaEventElapsedTime(&ms, a, b);
  return ms / iters;
}

int main(int argc, char** argv) {
  const char* what = argc > 1 ? argv[1] : "ids";
  if (!strcmp(what, "ids")) {
    whoami<<<dim3(2, 1, 1), 128>>>();             // grid (2,1,1): think "heads 0 and 1, one sequence"
    CUDA_CHECK(cudaDeviceSynchronize());
  } else if (!strcmp(what, "props")) {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("%s, compute capability %d.%d\n", p.name, p.major, p.minor);
    printf("SMs %d | warp size %d | max threads/block %d | max threads/SM %d\n", p.multiProcessorCount, p.warpSize,
           p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor);
    printf("registers/SM %d | shared memory/SM %zu KiB | default shared/block %zu KiB | opt-in max/block %zu KiB\n",
           p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor / 1024, p.sharedMemPerBlock / 1024,
           p.sharedMemPerBlockOptin / 1024);
    printf("L2 cache %d KiB | global memory %.1f GiB | memory bus %d bits\n", p.l2CacheSize / 1024,
           p.totalGlobalMem / 1073741824.0, p.memoryBusWidth);
  } else if (!strcmp(what, "copy")) {
    const size_t n = 64u << 20;                   // 64 Mi floats = 256 MiB each way
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, n * 4)); CUDA_CHECK(cudaMalloc(&out, n * 4));
    CUDA_CHECK(cudaMemset(in, 0, n * 4));
    const double gb = 2.0 * n * 4 / 1e9;          // read + write
    float t1 = time_ms([&] { copy_coalesced<<<(n + 255) / 256, 256>>>(in, out, n); });
    float t2 = time_ms([&] { copy_strided<<<(n + 255) / 256, 256>>>(in, out, n); });
    float t3 = time_ms([&] { copy_vec16<<<(n / 4 + 255) / 256, 256>>>((const uint4*)in, (uint4*)out, n / 4); });
    printf("coalesced 4-byte loads : %7.3f ms  %6.0f GB/s\n", t1, gb / t1 * 1e3);
    printf("strided   4-byte loads : %7.3f ms  %6.0f GB/s\n", t2, gb / t2 * 1e3);
    printf("coalesced 16-byte loads: %7.3f ms  %6.0f GB/s\n", t3, gb / t3 * 1e3);
  } else if (!strcmp(what, "shuffle")) {
    shuffle_sum<<<1, 32>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
  } else if (!strcmp(what, "smem") || !strcmp(what, "race")) {
    float h[128], *in, *out, r = 0.f;
    for (int i = 0; i < 128; i++) h[i] = 1.f;
    CUDA_CHECK(cudaMalloc(&in, sizeof h)); CUDA_CHECK(cudaMalloc(&out, 4));
    CUDA_CHECK(cudaMemcpy(in, h, sizeof h, cudaMemcpyHostToDevice));
    if (!strcmp(what, "smem")) block_sum<true><<<1, 128>>>(in, out); else block_sum<false><<<1, 128>>>(in, out);
    CUDA_CHECK(cudaMemcpy(&r, out, 4, cudaMemcpyDeviceToHost));
    printf("sum of 128 ones = %.0f (%s __syncthreads)\n", r, strcmp(what, "smem") ? "without" : "with");
  } else if (!strcmp(what, "bank")) {
    float* out;
    CUDA_CHECK(cudaMalloc(&out, 1024 * 256 * 4));
    float t1 = time_ms([&] { bank_kernel<1><<<1024, 256>>>(out, 4096); });
    float t2 = time_ms([&] { bank_kernel<32><<<1024, 256>>>(out, 4096); });
    float t3 = time_ms([&] { bank_kernel<33><<<1024, 256>>>(out, 4096); });
    printf("stride  1 (32 banks)    : %.3f ms\nstride 32 (1 bank)      : %.3f ms\nstride 33 (padded)      : %.3f ms\n", t1, t2, t3);
  } else {
    printf("usage: %s ids|props|copy|shuffle|smem|race|bank\n", argv[0]);
    return 2;
  }
  CUDA_CHECK(cudaGetLastError());
  return 0;
}
