// moving_data.cu - runnable demos for page 03 of the vLLM CUDA tutorial.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o moving_data moving_data.cu
// Run:    ./moving_data copy | race | overlap | graph | pdl | tiles
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <chrono>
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

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
template <class F>
static double median_ms(int runs, F f) {   // one warm-up run, then the median
  f();
  std::vector<double> t;
  for (int i = 0; i < runs; i++) { auto t0 = Clock::now(); f(); t.push_back(ms_since(t0)); }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// One KV block of the running example: 16 tokens x 8 KV heads x 128 dims x 2 bytes, keys and values.
constexpr size_t kBlockBytes = 2 * 16 * 8 * 128 * 2;   // 65,536

// Keeps one stream busy for about `cycles` GPU clock cycles.
__device__ void busy_cycles(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {}
}
__global__ void busy(long long cycles) { busy_cycles(cycles); }

// ---- copy: the same bytes from ordinary and from pinned host memory.
static void demo_copy() {
  printf("%10s %8s | %21s | %21s\n", "bytes", "KV blks", "pageable  ms    GB/s", "pinned    ms    GB/s");
  for (size_t blocks : {1, 16, 256, 1024}) {
    const size_t n = blocks * kBlockBytes;
    char *page = (char*)malloc(n), *pin, *dev;
    memset(page, 1, n);
    CUDA_CHECK(cudaMallocHost(&pin, n));
    memset(pin, 1, n);
    CUDA_CHECK(cudaMalloc(&dev, n));
    double a = median_ms(9, [&] { CUDA_CHECK(cudaMemcpy(dev, page, n, cudaMemcpyHostToDevice)); });
    double b = median_ms(9, [&] { CUDA_CHECK(cudaMemcpyAsync(dev, pin, n, cudaMemcpyHostToDevice, 0));
                                  CUDA_CHECK(cudaStreamSynchronize(0)); });
    printf("%10zu %8zu | %12.3f %8.1f | %12.3f %8.1f\n", n, blocks, a, n / a / 1e6, b, n / b / 1e6);
    free(page); cudaFreeHost(pin); cudaFree(dev);
  }
}

// ---- race: the CPU refills a staging buffer that the GPU has not read yet.
__global__ void read_table(const int* table, int* out) { for (int i = 0; i < 3; i++) out[i] = table[i]; }

static void demo_race() {
  int *staging, *table, *out;
  CUDA_CHECK(cudaMallocHost(&staging, 3 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&table, 3 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&out, 3 * sizeof(int)));
  cudaStream_t s; cudaEvent_t copied;
  CUDA_CHECK(cudaStreamCreate(&s));
  CUDA_CHECK(cudaEventCreate(&copied));
  for (bool wait : {false, true}) {
    const int step1[3] = {7, 2, 9}, step2[3] = {4, 5, 6};
    busy<<<1, 1, 0, s>>>(50000000);                                           // earlier work on the stream
    memcpy(staging, step1, sizeof step1);                                     // step 1's block table
    CUDA_CHECK(cudaMemcpyAsync(table, staging, sizeof step1, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(copied, s));                                   // "everything above is done"
    read_table<<<1, 1, 0, s>>>(table, out);
    auto t0 = Clock::now();
    if (wait) CUDA_CHECK(cudaEventSynchronize(copied));                       // CPU sleeps until the copy ran
    const double waited = ms_since(t0);
    memcpy(staging, step2, sizeof step2);                                     // step 2 reuses the buffer
    CUDA_CHECK(cudaStreamSynchronize(s));
    int got[3];
    CUDA_CHECK(cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost));
    printf("%-13s step 1's kernel read [%d, %d, %d]   CPU waited %.1f ms\n", wait ? "with event:" : "no event:", got[0], got[1], got[2], waited);
  }
}

// ---- overlap: a copy and a kernel, on one stream and on two.
static void demo_overlap() {
  const size_t n = 1024 * kBlockBytes;                                        // 64 MiB of KV blocks
  char *host, *dev;
  CUDA_CHECK(cudaMallocHost(&host, n));
  CUDA_CHECK(cudaMalloc(&dev, n));
  cudaStream_t compute, copy; cudaEvent_t landed;
  CUDA_CHECK(cudaStreamCreate(&compute));
  CUDA_CHECK(cudaStreamCreate(&copy));
  CUDA_CHECK(cudaEventCreate(&landed));
  const long long work = 10000000;
  double k = median_ms(9, [&] { busy<<<1, 1, 0, compute>>>(work); cudaStreamSynchronize(compute); });
  double c = median_ms(9, [&] { cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, copy); cudaStreamSynchronize(copy); });
  double one = median_ms(9, [&] {
    cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, compute);
    busy<<<1, 1, 0, compute>>>(work);
    cudaStreamSynchronize(compute); });
  double two = median_ms(9, [&] {
    cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, copy);
    CUDA_CHECK(cudaEventRecord(landed, copy));
    busy<<<1, 1, 0, compute>>>(work);                                         // does not need the blocks
    CUDA_CHECK(cudaStreamWaitEvent(compute, landed));                         // the next kernel does
    busy<<<1, 1, 0, compute>>>(1);
    cudaStreamSynchronize(compute); });
  printf("kernel alone %.2f ms | copy alone %.2f ms | one stream %.2f ms | two streams + event %.2f ms\n", k, c, one, two);
}

// ---- graph: 200 tiny kernels, launched one by one and as one recorded graph.
__global__ void add_one(int* x) { x[threadIdx.x] += 1; }

static void demo_graph() {
  int* x; CUDA_CHECK(cudaMalloc(&x, 128 * sizeof(int)));
  cudaStream_t s; CUDA_CHECK(cudaStreamCreate(&s));
  auto step = [&] { for (int i = 0; i < 200; i++) add_one<<<1, 128, 0, s>>>(x); };
  cudaGraph_t graph; cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  step();                                                                     // recorded, not run
  CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  size_t nodes; CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  double cpu1 = 0, cpu2 = 0;
  double a = median_ms(21, [&] { auto t0 = Clock::now(); step(); cpu1 = ms_since(t0); cudaStreamSynchronize(s); });
  double b = median_ms(21, [&] { auto t0 = Clock::now(); cudaGraphLaunch(exec, s); cpu2 = ms_since(t0); cudaStreamSynchronize(s); });
  CUDA_CHECK(cudaMemset(x, 0, 128 * sizeof(int)));
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  int v; CUDA_CHECK(cudaMemcpy(&v, x, sizeof v, cudaMemcpyDeviceToHost));
  printf("graph has %zu nodes; one replay added %d\n", nodes, v);
  printf("200 launches : %.3f ms total, last run spent %.3f ms in launch calls\n", a, cpu1);
  printf("graph replay : %.3f ms total, last run spent %.3f ms in the launch call\n", b, cpu2);
}

// ---- pdl: let the second kernel start before the first one has fully finished.
enum Mode { kOff, kPdl, kPdlNoWait };
__global__ void producer(float* x, int n, Mode mode) {
  busy_cycles(blockIdx.x * 200);                                              // blocks finish at different times
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) x[i] += 1.f;
  if (mode != kOff) cudaTriggerProgrammaticLaunchCompletion();                // "my outputs are written"
}
__global__ void consumer(float* x, int n, Mode mode) {
  if (mode == kPdl) cudaGridDependencySynchronize();                          // wait for every producer block
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) x[i] *= 2.f;
}
static void launch_pair(float* x, int n, cudaStream_t s, Mode mode) {
  producer<<<46, 128, 0, s>>>(x, n, mode);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = mode != kOff;             // the consumer may start early
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = 46; cfg.blockDim = 128; cfg.stream = s; cfg.attrs = &attr; cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, consumer, x, n, mode));
}
static void demo_pdl() {
  const int n = 46 * 128 * 4;
  float* x; CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
  cudaStream_t s; CUDA_CHECK(cudaStreamCreate(&s));
  const char* name[] = {"without PDL", "PDL", "PDL, wait forgotten"};
  for (Mode mode : {kOff, kPdl, kPdlNoWait}) {
    CUDA_CHECK(cudaMemset(x, 0, n * sizeof(float)));
    launch_pair(x, n, s, mode);                                               // (0 + 1) * 2 = 2
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), x, n * sizeof(float), cudaMemcpyDeviceToHost));
    const auto wrong = std::count_if(h.begin(), h.end(), [](float v) { return v != 2.f; });
    double t = median_ms(21, [&] { for (int i = 0; i < 100; i++) launch_pair(x, n, s, mode); cudaStreamSynchronize(s); });
    printf("%-20s %5ld of %d values wrong | 100 pairs take %.3f ms (%.2f us per pair)\n", name[mode], (long)wrong, n, t, t * 10);
  }
}

// ---- tiles: load tile i+1 while computing tile i.
constexpr int kTile = 1024;                                                   // floats per tile: 4 KiB
template <int kWork>
__device__ float compute(const float* tile) {
  float acc = 0.f;
  for (int i = threadIdx.x; i < kTile; i += blockDim.x) {
    float v = tile[i];
    for (int w = 0; w < kWork; w++) v = v * 0.5f + 0.5f;                      // 1.0 stays 1.0
    acc += v;
  }
  return acc;
}
__device__ void start_copy(float* smem, const float* gmem) {                  // 16 bytes per thread and step
  for (int i = threadIdx.x * 4; i < kTile; i += blockDim.x * 4)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(smem + i)), "l"(gmem + i));
  asm volatile("cp.async.commit_group;");                                     // the copies above are one group
}
template <int kStages, int kWork>
__global__ void sum_tiles(const float* in, float* out, int tiles_per_block) {
  __shared__ float buf[kStages][kTile];
  const float* mine = in + (size_t)blockIdx.x * tiles_per_block * kTile;
  float acc = 0.f;
  for (int t = 0; t < kStages - 1 && t < tiles_per_block; t++) start_copy(buf[t], mine + (size_t)t * kTile);
  for (int t = 0; t < tiles_per_block; t++) {
    const int next = t + kStages - 1;
    if (next < tiles_per_block) start_copy(buf[next % kStages], mine + (size_t)next * kTile);
    else asm volatile("cp.async.commit_group;");                              // empty group keeps the count right
    asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 1));               // all but the newest N-1 groups landed
    __syncthreads();                                                          // ... for every thread of the block
    acc += compute<kWork>(buf[t % kStages]);
    __syncthreads();                                                          // nobody still reads this buffer
  }
  atomicAdd(out, acc);
}
template <int kStages, int kWork>
static void time_tiles(const float* in, float* out, int blocks, int tiles) {
  double t = median_ms(9, [&] { sum_tiles<kStages, kWork><<<blocks, 256>>>(in, out, tiles); cudaDeviceSynchronize(); });
  CUDA_CHECK(cudaMemset(out, 0, 4));
  sum_tiles<kStages, kWork><<<blocks, 256>>>(in, out, tiles);
  float r; CUDA_CHECK(cudaMemcpy(&r, out, 4, cudaMemcpyDeviceToHost));
  printf("  %d buffer%s %3d KiB shared: %7.3f ms   sum %.0f\n", kStages, kStages > 1 ? "s," : ", ", kStages * 4, t, r);
}
template <int kWork>
static void sweep(const float* in, float* out, int blocks, int tiles) {
  printf("%d multiply-adds per element\n", kWork);
  time_tiles<1, kWork>(in, out, blocks, tiles);
  time_tiles<2, kWork>(in, out, blocks, tiles);
  time_tiles<3, kWork>(in, out, blocks, tiles);
}
static void demo_tiles() {
  const int blocks = 46, tiles = 512;
  const size_t n = (size_t)blocks * tiles * kTile;
  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
  std::vector<float> h(n, 1.f);
  CUDA_CHECK(cudaMemcpy(in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  printf("%d blocks x %d tiles x %d floats, all 1.0 (%zu values)\n", blocks, tiles, kTile, n);
  sweep<1>(in, out, blocks, tiles);
  sweep<16>(in, out, blocks, tiles);
  sweep<64>(in, out, blocks, tiles);
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "";
  if (!strcmp(m, "copy")) demo_copy();
  else if (!strcmp(m, "race")) demo_race();
  else if (!strcmp(m, "overlap")) demo_overlap();
  else if (!strcmp(m, "graph")) demo_graph();
  else if (!strcmp(m, "pdl")) demo_pdl();
  else if (!strcmp(m, "tiles")) demo_tiles();
  else { printf("usage: moving_data copy | race | overlap | graph | pdl | tiles\n"); return 1; }
  return 0;
}
