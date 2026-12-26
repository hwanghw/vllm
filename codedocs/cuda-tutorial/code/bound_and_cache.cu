// bound_and_cache.cu - what limits a kernel, memory or arithmetic? And what does a warm cache hide?
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o bound_and_cache bound_and_cache.cu
// Run:    ./bound_and_cache bound [k] | cache
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <cmath>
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

constexpr float A = 0.999f, B = 0.5f;

// ---- bound: read 4 bytes, do K multiply-adds, write 4 bytes. K is a template argument: every K is its own kernel.
template <int K>
__global__ void madd(const float* in, float* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float x = in[i];
    for (int j = 0; j < K; j++) x = fmaf(x, A, B);                            // x = x * A + B, needs the x before it
    out[i] = x;
  }
}

// ---- The same work, but k is a normal argument, so the compiler does not know it.
__global__ void madd_arg(const float* in, float* out, int n, int k) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float x = in[i];
    for (int j = 0; j < k; j++) x = fmaf(x, A, B);
    out[i] = x;
  }
}

// ---- cache: only read. The sum keeps the compiler from removing the loads.
__global__ void read_all(const float* in, float* total, int n) {
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) sum += in[i];
  if (sum < 0.f) *total = sum;                                                // never true: all inputs are >= 0
}

// ---- How fast is the clock right now? One thread waits for 10 million cycles; the events give the time.
__global__ void wait_cycles() {
  const long long start = clock64();
  while (clock64() - start < 10000000) {}
}

constexpr int kBlocks = 46 * 12, kThreads = 128, kRuns = 11;                  // 12 blocks for each of the 46 SMs
static cudaEvent_t t0, t1;

template <class F> static std::vector<float> time_ms(F launch, void (*before)() = nullptr) {
  std::vector<float> ms;
  for (int r = 0; r <= kRuns; r++) {                                          // run 0 warms up and is not counted
    if (before) before();
    CUDA_CHECK(cudaEventRecord(t0)); launch(); CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaEventSynchronize(t1));
    float t; CUDA_CHECK(cudaEventElapsedTime(&t, t0, t1));
    if (r) ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  return ms;
}

static float sm_mhz() {
  CUDA_CHECK(cudaEventRecord(t0)); wait_cycles<<<1, 1>>>(); CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
  float t; CUDA_CHECK(cudaEventElapsedTime(&t, t0, t1));
  return 10000000 / t / 1e3;
}

static const int kN = 64 << 20;                                               // 64 Mi floats = 256 MiB
static float *din, *dout;
static int wrong(int k) {                                                     // the inputs repeat after 1000: 1000 CPU results are enough
  static std::vector<float> got(kN);
  CUDA_CHECK(cudaMemcpy(got.data(), dout, kN * 4ul, cudaMemcpyDeviceToHost));
  std::vector<float> want(1000);
  for (int v = 0; v < 1000; v++) { float x = v; for (int j = 0; j < k; j++) x = std::fma(x, A, B); want[v] = x; }
  int bad = 0;
  for (int i = 0; i < kN; i++) bad += got[i] != want[i % 1000];
  return bad;
}
template <int K> static int row(int only) {
  if (only && only != K) return 0;
  std::vector<float> t = time_ms([] { madd<K><<<kBlocks, kThreads>>>(din, dout, kN); });
  float mhz = sm_mhz();
  int bad = wrong(K);
  CUDA_CHECK(cudaMemset(dout, 0, kN * 4ul));
  std::vector<float> a = time_ms([] { madd_arg<<<kBlocks, kThreads>>>(din, dout, kN, K); });
  bad += wrong(K);
  float mid = t[kRuns / 2];
  printf("%5d %9.3f %8.3f %8.3f %10.0f %12.2f %8.0f %14.3f   %s\n", K, t[0], mid, t[kRuns - 1], kN * 8.0 / mid / 1e6, double(kN) * K / mid / 1e9, mhz, a[kRuns / 2], bad ? "FAIL" : "PASS");
  return bad != 0;
}
static int run_bound(int only) {
  std::vector<float> h(kN);
  for (int i = 0; i < kN; i++) h[i] = i % 1000;
  CUDA_CHECK(cudaMalloc(&din, kN * 4ul)); CUDA_CHECK(cudaMalloc(&dout, kN * 4ul));
  CUDA_CHECK(cudaMemcpy(din, h.data(), kN * 4ul, cudaMemcpyHostToDevice));
  printf("%d numbers: read 256 MiB, write 256 MiB, k multiply-adds per number; %d runs after one warm-up\n", kN, kRuns);
  printf("    k    min ms   median      max  GB/s moved  T madd/s  SM MHz  k as argument   equal to the CPU\n");
  int bad = row<1>(only) + row<4>(only) + row<16>(only) + row<64>(only) + row<128>(only) + row<256>(only) + row<512>(only) + row<1024>(only) + row<4096>(only);
  CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout));
  return bad;
}

constexpr size_t kFlush = 144ul << 20;                                        // 4 times the L2 cache of this GPU
static char* flush_buf;
static void flush_l2() { CUDA_CHECK(cudaMemset(flush_buf, 0, kFlush)); }      // other data takes the places in L2
static int run_cache() {
  CUDA_CHECK(cudaMalloc(&flush_buf, kFlush));
  float *in, *total;
  CUDA_CHECK(cudaMalloc(&in, 128ul << 20)); CUDA_CHECK(cudaMalloc(&total, 4)); CUDA_CHECK(cudaMemset(in, 0, 128ul << 20));
  int l2; CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  printf("L2 cache %d MiB; read the same array again and again, median of %d runs\n", l2 >> 20, kRuns);
  printf("  MiB    warm ms   GB/s    cold ms   GB/s   cold / warm\n");
  for (int mib : {4, 8, 16, 32, 64, 128}) {
    int n = mib << 18;
    auto launch = [&] { read_all<<<kBlocks, kThreads>>>(in, total, n); };
    float warm = time_ms(launch)[kRuns / 2], cold = time_ms(launch, flush_l2)[kRuns / 2];
    printf("%5d %10.4f %6.0f %10.4f %6.0f %10.1f\n", mib, warm, n * 4.0 / warm / 1e6, cold, n * 4.0 / cold / 1e6, cold / warm);
  }
  for (void* q : {(void*)flush_buf, (void*)in, (void*)total}) CUDA_CHECK(cudaFree(q));
  return 0;
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "bound";
  CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
  if (!strcmp(m, "bound")) return run_bound(argc > 2 ? atoi(argv[2]) : 0);
  if (!strcmp(m, "cache")) return run_cache();
  printf("usage: bound_and_cache bound [1|4|16|64|128|256|512|1024|4096] | cache\n");
  return 2;
}
