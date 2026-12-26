// sum_four_ways.cu - one job, four kernels: add all numbers of an array.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o sum_four_ways sum_four_ways.cu
// Run:    ./sum_four_ways small | trace | race | time
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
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

constexpr int kThreads = 128, kWarps = 4;         // one thread block: 4 warps of 32 threads

// The input is 1 for the threads of warp 0, 2 for warp 1, 3 for warp 2, 4 for warp 3, and so on again.
// One block of 128 elements adds up to 32 * (1 + 2 + 3 + 4) = 320.
static int value(int i) { return i % kThreads / 32 + 1; }

// What a thread held after each step, for trace mode only (log is nullptr in the other modes).
struct Log { int reg[kThreads], round[5][kThreads], slot[kWarps], block; };

// ---- 0. Wrong: read, add, write back. Other threads do the same in between.
__global__ void sum_race(const int* x, int n, int* total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) *(volatile int*)total = *(volatile int*)total + x[i];
}

// ---- 1. Every thread adds its number to the total in global memory.
__global__ void sum_atomic(const int* x, int n, int* total, Log*) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(total, x[i]);
}

// ---- 1b. The same with a total of type double. For the integer total above, nvcc first adds up each warp and sends
// one atomic per warp. With floating point it does not: another order could round differently. (Whole numbers of
// this size do not round, so the sum is still exact.) Here every thread's atomic really goes to memory.
__global__ void sum_atomic_double(const int* x, int n, int* total, Log*) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd((double*)total, (double)x[i]);
}

// ---- 2. Every thread puts its number on the block's whiteboard; thread 0 adds the 128 numbers.
__global__ void sum_shared(const int* x, int n, int* total, Log* log) {
  __shared__ int board[kThreads];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  board[t] = i < n ? x[i] : 0;
  __syncthreads();                                // wait until all 128 numbers are on the board
  if (t == 0) {
    int sum = 0;
    for (int k = 0; k < kThreads; k++) sum += board[k];
    atomicAdd(total, sum);                        // one atomic per block, not 128
    if (log) log->block = sum;
  }
}

// Add the numbers of the 32 lanes of a warp. After the five rounds every lane has the sum.
__device__ int warp_sum(int v, Log* log) {
  int round = 0;
  for (int mask = 16; mask >= 1; mask /= 2) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);   // swap with lane (my lane ^ mask), then add
    if (log) log->round[round++][threadIdx.x] = v;
  }
  return v;
}

// ---- 3. Each warp adds its 32 numbers with shuffles; only 4 warp sums go to shared memory.
__global__ void sum_shuffle(const int* x, int n, int* total, Log* log) {
  __shared__ int slot[kWarps];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  int v = warp_sum(i < n ? x[i] : 0, log);
  if (t % 32 == 0) slot[t / 32] = v;              // lane 0 speaks for its warp
  __syncthreads();
  if (t == 0) {
    int sum = slot[0] + slot[1] + slot[2] + slot[3];
    atomicAdd(total, sum);
    if (log) { log->block = sum; for (int w = 0; w < kWarps; w++) log->slot[w] = slot[w]; }
  }
}

// ---- 4. Few blocks, many numbers per thread: registers, then warp, then block, then one atomic per block.
__global__ void sum_levels(const int* x, int n, int* total, Log* log) {
  __shared__ int slot[kWarps];
  if (blockIdx.x) log = nullptr;                  // trace block 0 only
  int t = threadIdx.x, mine = 0;
  for (int i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) mine += x[i];   // a register
  if (log) log->reg[t] = mine;
  int v = warp_sum(mine, log);                                                                 // the warp
  if (t % 32 == 0) slot[t / 32] = v;                                                           // the block
  __syncthreads();
  if (t == 0) {
    int sum = slot[0] + slot[1] + slot[2] + slot[3];
    atomicAdd(total, sum);                                                                     // the grid
    if (log) { log->block = sum; for (int w = 0; w < kWarps; w++) log->slot[w] = slot[w]; }
  }
}

using Kernel = void (*)(const int*, int, int*, Log*);
struct Way { const char* name; Kernel kernel; int max_blocks; };              // 0: one thread per number
constexpr int kNumWays = 5;
static const Way kWays[kNumWays] = {
  {"1 atomic per number", sum_atomic, 0},
  {"1b double total", sum_atomic_double, 0},
  {"2 shared memory", sum_shared, 0},
  {"3 warp shuffles", sum_shuffle, 0},
  {"4 all levels", sum_levels, 1024},
};
static int blocks_for(const Way& w, int n) {
  int blocks = (n + kThreads - 1) / kThreads;
  return w.max_blocks ? std::min(blocks, w.max_blocks) : blocks;
}

static int *g_x, *g_total;                        // GPU memory; g_total has room for an int or a double
static long long setup(int n) {                   // fills x, returns the CPU's sum
  std::vector<int> h(n);
  long long sum = 0;
  for (int i = 0; i < n; i++) sum += h[i] = value(i);
  CUDA_CHECK(cudaMalloc(&g_x, n * 4ul)); CUDA_CHECK(cudaMalloc(&g_total, 8));
  CUDA_CHECK(cudaMemcpy(g_x, h.data(), n * 4ul, cudaMemcpyHostToDevice));
  return sum;
}
static void cleanup() { CUDA_CHECK(cudaFree(g_x)); CUDA_CHECK(cudaFree(g_total)); }
static long long fetch_total(bool is_double = false) {
  int t; double d;
  CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
  if (is_double) CUDA_CHECK(cudaMemcpy(&d, g_total, 8, cudaMemcpyDeviceToHost));
  else CUDA_CHECK(cudaMemcpy(&t, g_total, 4, cudaMemcpyDeviceToHost));
  return is_double ? (long long)d : t;
}

static int run_small(int n) {
  long long want = setup(n);
  int bad = 0;
  printf("n = %d, the CPU's sum is %lld\n", n, want);
  for (const Way& w : kWays) {
    CUDA_CHECK(cudaMemset(g_total, 0, 8));
    w.kernel<<<blocks_for(w, n), kThreads>>>(g_x, n, g_total, nullptr);
    long long got = fetch_total(w.kernel == sum_atomic_double);
    printf("%-20s %d block(s): %lld -> %s\n", w.name, blocks_for(w, n), got, got == want ? "PASS" : "FAIL");
    bad += got != want;
  }
  cleanup();
  return bad;
}

static int run_race() {
  int right = 0, runs = 9;
  for (int n : {kThreads, 1 << 20}) {
    long long want = setup(n);
    printf("n = %d, right answer %lld, no atomic:", n, want);
    for (int r = 0; r < runs; r++) {
      CUDA_CHECK(cudaMemset(g_total, 0, 8));
      sum_race<<<(n + kThreads - 1) / kThreads, kThreads>>>(g_x, n, g_total);
      long long got = fetch_total();
      printf(" %lld", got);
      right += got == want;
    }
    printf("\n");
    cleanup();
  }
  printf("%d of %d runs right\n", right, 2 * runs);
  return 0;
}

static void print_log(const Log& l, bool registers) {
  const int lanes[] = {0, 1, 32, 33, 64, 96, 127};
  printf("%-22s", "thread"); for (int t : lanes) printf("%6d", t); printf("\n");
  if (registers) { printf("%-22s", "own numbers added"); for (int t : lanes) printf("%6d", l.reg[t]); printf("\n"); }
  for (int r = 0; r < 5; r++) {
    printf("after shuffle mask %-3d", 16 >> r); for (int t : lanes) printf("%6d", l.round[r][t]); printf("\n");
  }
  printf("shared slots: %d %d %d %d -> block sum %d\n", l.slot[0], l.slot[1], l.slot[2], l.slot[3], l.block);
}
static int run_trace() {
  Log* dlog; Log log;
  CUDA_CHECK(cudaMalloc(&dlog, sizeof(Log)));
  int bad = 0;
  struct { const Way& way; int n, blocks; } cases[] = {{kWays[3], 128, 1}, {kWays[4], 1024, 2}};
  for (auto& c : cases) {
    long long want = setup(c.n);
    CUDA_CHECK(cudaMemset(g_total, 0, 8)); CUDA_CHECK(cudaMemset(dlog, 0, sizeof(Log)));
    c.way.kernel<<<c.blocks, kThreads>>>(g_x, c.n, g_total, dlog);
    long long got = fetch_total();
    CUDA_CHECK(cudaMemcpy(&log, dlog, sizeof(Log), cudaMemcpyDeviceToHost));
    printf("== %s: %d numbers, %d block(s), block 0:\n", c.way.name, c.n, c.blocks);
    print_log(log, c.way.kernel == sum_levels);
    printf("total %lld, CPU %lld -> %s\n", got, want, got == want ? "PASS" : "FAIL");
    bad += got != want;
    cleanup();
  }
  CUDA_CHECK(cudaFree(dlog));
  return bad;
}

static int run_time() {
  const int n = 64 << 20, runs = 11;
  long long want = setup(n);
  int bad = 0;
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
  std::vector<float> ms[kNumWays];
  for (int r = 0; r <= runs; r++)                 // round 0 warms up; the ways take turns
    for (int k = 0; k < kNumWays; k++) {
      CUDA_CHECK(cudaMemset(g_total, 0, 8));
      CUDA_CHECK(cudaEventRecord(a));
      kWays[k].kernel<<<blocks_for(kWays[k], n), kThreads>>>(g_x, n, g_total, nullptr);
      CUDA_CHECK(cudaEventRecord(b));
      bad += fetch_total(kWays[k].kernel == sum_atomic_double) != want;
      float t; CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
      if (r) ms[k].push_back(t);
    }
  printf("n = %d numbers (256 MiB), %d runs after one warm-up\n", n, runs);
  printf("%-20s %9s %9s %9s %9s %12s %16s\n", "", "blocks", "min ms", "median", "max", "GB/s median", "atomicAdd calls");
  for (int k = 0; k < kNumWays; k++) {
    std::sort(ms[k].begin(), ms[k].end());
    int blocks = blocks_for(kWays[k], n);
    float med = ms[k][runs / 2];
    printf("%-20s %9d %9.3f %9.3f %9.3f %12.0f %16d\n", kWays[k].name, blocks, ms[k][0], med, ms[k][runs - 1], n * 4.0 / med / 1e6, k < 2 ? n : blocks);
  }
  printf("all sums equal to the CPU's %lld -> %s\n", want, bad ? "FAIL" : "PASS");
  cleanup();
  return bad;
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "small";
  if (!strcmp(m, "small")) return run_small(128) + run_small(1000);
  if (!strcmp(m, "trace")) return run_trace();
  if (!strcmp(m, "race")) return run_race();
  if (!strcmp(m, "time")) return run_time();
  printf("usage: sum_four_ways small | trace | race | time\n");
  return 2;
}
