// warp_jobs.cu - runnable demos for page 03b of the vLLM CUDA tutorial.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -gencode arch=compute_120a,code=sm_120a -o warp_jobs warp_jobs.cu
// Run:    ./warp_jobs roles | tma | cluster | tiles | order
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                              \
  do {                                                                                                \
    cudaError_t e_ = (call);                                                                          \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

template <class F>
static float median_ms(int runs, F launch) {                                  // GPU time between two events
  static cudaEvent_t a = nullptr, b = nullptr;
  if (!a) { cudaEventCreate(&a); cudaEventCreate(&b); }
  std::vector<float> ms;
  for (int i = 0; i <= runs; i++) {
    cudaEventRecord(a); launch(); cudaEventRecord(b);
    CUDA_CHECK(cudaEventSynchronize(b));
    float t; cudaEventElapsedTime(&t, a, b); if (i) ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}
template <class T> static T* device(size_t n) { T* p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static std::vector<T> fetch(const T* p, size_t n) { std::vector<T> h(n); CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

__device__ unsigned now() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory"); return c; }
// The clock after a barrier. The compiler may read the clock register before the barrier; a value that must first be
// loaded from shared memory cannot be read early, so the clock read is made to depend on one.
__device__ unsigned now_after(const float* p) { unsigned c = 0; if (*(const volatile float*)p != -1.f) c = now(); return c; }
__device__ uint32_t saddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Both pipelines sum the same tiles. Warp 0 only loads; warps 1-3 (96 threads) only compute.
constexpr int kTile = 1536, kStages = 2, kLoaders = 32, kWorkers = 96;        // 1,536 floats = 6 KiB per tile
struct Span { unsigned begin, end; };                                         // clock cycles, block 0 only

__device__ float compute(const float* tile) {
  float acc = 0.f;
  for (int i = threadIdx.x - kLoaders; i < kTile; i += kWorkers) {
    float v = tile[i];
    for (int w = 0; w < 64; w++) v = v * 0.5f + 0.5f;                         // 1.0 stays 1.0
    acc += v;
  }
  return acc;
}
__device__ void stamp(Span* log, int job, int tile, unsigned begin, unsigned end) {
  if (log && blockIdx.x == 0 && tile < 4) log[job * 4 + tile] = {begin, end};
}

// ---- roles: hand tiles over with named barriers. Ids 1+s: "slot s is full"; 3+s: "slot s is empty".
__device__ void bar_arrive(int id, int threads) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }

__global__ void sum_roles(const float* in, float* out, int tiles, Span* log) {
  __shared__ float buf[kStages][kTile];
  const float* mine = in + (size_t)blockIdx.x * tiles * kTile;
  const int all = kLoaders + kWorkers, t = threadIdx.x;
  if (t < kLoaders) {                                                         // the loading warp
    for (int i = 0; i < tiles; i++) {
      const int s = i % kStages;
      if (i >= kStages) bar_sync(3 + s, all);                                 // wait until the slot is empty
      const unsigned t0 = now_after(buf[s]);
      for (int k = t * 4; k < kTile; k += kLoaders * 4)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr(&buf[s][k])), "l"(mine + (size_t)i * kTile + k));
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 0;");
      if (t == 0) stamp(log, 0, i, t0, now());
      bar_arrive(1 + s, all);                                                 // "full"; do not wait for the workers
    }
  } else {                                                                    // three computing warps
    float acc = 0.f;
    for (int i = 0; i < tiles; i++) {
      const int s = i % kStages;
      bar_sync(1 + s, all);                                                   // wait until the slot is full
      const unsigned t0 = now_after(buf[s]);
      acc += compute(buf[s]);
      if (t == kLoaders) stamp(log, 1, i, t0, now());
      if (i + kStages < tiles) bar_arrive(3 + s, all);                        // "empty"
    }
    atomicAdd(out, acc);
  }
}

// ---- tma: the same pipeline; one thread starts a bulk copy and mbarriers in shared memory count bytes.
__device__ void mbar_init(uint64_t* b, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(b)), "r"(count)); }
__device__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(b)) : "memory"); }
__device__ void mbar_expect(uint64_t* b, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(bytes) : "memory"); }
__device__ void mbar_wait(uint64_t* b, int parity) {                          // returns once the phase with this parity is over
  int done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.s32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(saddr(b)), "r"(parity) : "memory");
}
__global__ void sum_tma(const float* in, float* out, int tiles, Span* log) {
  __shared__ __align__(16) float buf[kStages][kTile];
  __shared__ uint64_t full[kStages], empty[kStages];
  const float* mine = in + (size_t)blockIdx.x * tiles * kTile;
  const int t = threadIdx.x;
  if (t == 0) {
    for (int s = 0; s < kStages; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], kWorkers); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {                                                               // one thread is the whole loader
    for (int i = 0; i < tiles; i++) {
      const int s = i % kStages, phase = i / kStages % 2;
      mbar_wait(&empty[s], phase ^ 1);                                        // parity 1 on a fresh barrier passes at once
      const unsigned t0 = now_after(buf[s]);
      mbar_expect(&full[s], kTile * 4);                                       // 1 arrival + 6,144 bytes open "full"
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(saddr(buf[s])), "l"(mine + (size_t)i * kTile), "r"(kTile * 4), "r"(saddr(&full[s])) : "memory");
      stamp(log, 0, i, t0, now());                                          // only the time to ISSUE the copy
    }
  } else if (t >= kLoaders) {
    float acc = 0.f;
    for (int i = 0; i < tiles; i++) {
      const int s = i % kStages, phase = i / kStages % 2;
      mbar_wait(&full[s], phase);
      const unsigned t0 = now_after(buf[s]);
      acc += compute(buf[s]);
      if (t == kLoaders) stamp(log, 1, i, t0, now());
      mbar_arrive(&empty[s]);
    }
    atomicAdd(out, acc);
  }
}
template <class K>
static void run_pipeline(K kernel, const char* load_name) {
  const int blocks = 46, tiles = 256;
  std::vector<float> ones((size_t)blocks * tiles * kTile, 1.f);
  float *in = device<float>(ones.size()), *out = device<float>(1);
  Span* log = device<Span>(8);
  CUDA_CHECK(cudaMemcpy(in, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
  kernel<<<blocks, 128>>>(in, out, tiles, log);
  auto s = fetch(log, 8);
  printf("sum %.0f of %zu ones. Cycles since the first load, block 0:\n", fetch(out, 1)[0], ones.size());
  for (int i = 0; i < 4; i++)
    printf("  tile %d slot %d: %s %6u .. %6u   warps 1-3 compute %6u .. %6u\n", i, i % kStages, load_name,
           s[i].begin - s[0].begin, s[i].end - s[0].begin, s[4 + i].begin - s[0].begin, s[4 + i].end - s[0].begin);
  printf("median of 9 runs: %.3f ms\n", median_ms(9, [&] { kernel<<<blocks, 128>>>(in, out, tiles, nullptr); }));
}

// ---- cluster: two thread blocks on two SMs; each reads the other's shared memory.
__global__ void peer_read(int* out) {
  __shared__ int mine[4];
  int rank, size; uint32_t remote;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctaid.x;" : "=r"(size));
  if (threadIdx.x == 0) for (int i = 0; i < 4; i++) mine[i] = 100 * blockIdx.x + i;
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release; barrier.cluster.wait.acquire;" ::: "memory");   // both blocks have written
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(saddr(mine)), "r"(rank ^ 1));
  int v; asm volatile("ld.shared::cluster.s32 %0, [%1];" : "=r"(v) : "r"(remote + 4 * threadIdx.x));
  int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 3) { int* o = out + 4 * blockIdx.x; o[0] = rank; o[1] = size; o[2] = v; o[3] = sm; }
  asm volatile("barrier.cluster.arrive.release; barrier.cluster.wait.acquire;" ::: "memory");   // do not exit while the peer reads
}
static void demo_cluster() {
  int* out = device<int>(16);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2; attr.val.clusterDim.y = 1; attr.val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{}; cfg.gridDim = 4; cfg.blockDim = 4; cfg.attrs = &attr; cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, peer_read, out));
  CUDA_CHECK(cudaDeviceSynchronize());
  auto h = fetch(out, 16);
  for (int b = 0; b < 4; b++) printf("block %d: rank %d of %d on SM %2d, thread 3 read %3d from its neighbour's shared memory\n", b, h[4 * b], h[4 * b + 1], h[4 * b + 3], h[4 * b + 2]);
}

// ---- tiles: 4,096 tiles of uneven cost, five ways to decide which thread block computes which tile.
constexpr int kTiles = 4096;
__device__ void work(int tile, const int* cost, int* done) {                  // cost in clock cycles, not in arithmetic
  if (threadIdx.x == 0) atomicAdd(&done[tile], 1);
  const unsigned t0 = now();
  while (now() - t0 < (unsigned)cost[tile]) {}
}
// What a real kernel does once per block before its first tile: allocate tensor memory, set up barriers and pipelines.
__device__ void setup() { const unsigned t0 = now(); while (now() - t0 < 2000) {} __syncthreads(); }
__global__ void one_block_per_tile(const int* cost, int* done) { setup(); work(blockIdx.x, cost, done); }
__global__ void fixed_stride(const int* cost, int* done) {
  setup();
  for (int t = blockIdx.x; t < kTiles; t += gridDim.x) work(t, cost, done);
}
__global__ void shared_counter(const int* cost, int* done, int* next) {
  __shared__ int t;
  setup();
  while (true) {
    if (threadIdx.x == 0) t = atomicAdd(next, 1);
    __syncthreads();
    if (t >= kTiles) return;
    work(t, cost, done);
    __syncthreads();
  }
}
__global__ void work_list(const int* cost, int* done, const int* offsets, const int* list) {
  setup();
  for (int i = offsets[blockIdx.x]; i < offsets[blockIdx.x + 1]; i++) work(list[i], cost, done);
}
// Cluster Launch Control: a grid with one block per tile, but a running block may cancel a block that has not started
// and do its tile itself. No launch cost for that tile, no counter in global memory, no list.
__global__ void launch_control(const int* cost, int* done) {
  __shared__ __align__(16) uint64_t answer[2];
  __shared__ uint64_t bar;
  __shared__ int next;
  if (threadIdx.x == 0) { mbar_init(&bar, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  setup();
  int tile = blockIdx.x;
  for (int phase = 0; tile >= 0; phase ^= 1) {
    if (threadIdx.x == 0) {                                                   // ask for the next tile before doing this one
      mbar_expect(&bar, 16);
      asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(saddr(answer)), "r"(saddr(&bar)) : "memory");
    }
    work(tile, cost, done);
    if (threadIdx.x == 0) {
      mbar_wait(&bar, phase);
      int ok, id;
      asm volatile("{ .reg .b128 h; .reg .pred p; ld.shared.b128 h, [%2];"
                   " clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h; selp.s32 %0, 1, 0, p; mov.b32 %1, -1;"
                   " @p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, h; }"
                   : "=&r"(ok), "=&r"(id) : "r"(saddr(answer)) : "memory");
      next = ok ? id : -1;
    }
    __syncthreads();
    tile = next;
    __syncthreads();
  }
}
static void demo_tiles() {
  cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  const int sms = p.multiProcessorCount;
  std::vector<int> cost(kTiles);
  for (int t = 0; t < kTiles; t++) cost[t] = t % sms < 4 ? 20000 : 2000;      // every 46 tiles, the first 4 are 10x longer
  const long total = std::accumulate(cost.begin(), cost.end(), 0L);
  std::vector<int> by_size(kTiles), offsets(sms + 1), list;                   // the plan: longest tile first, to the least busy SM
  std::iota(by_size.begin(), by_size.end(), 0);
  std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) { return cost[a] > cost[b]; });
  std::vector<long> load(sms); std::vector<std::vector<int>> plan(sms);
  for (int t : by_size) { int s = std::min_element(load.begin(), load.end()) - load.begin(); plan[s].push_back(t); load[s] += cost[t]; }
  for (int s = 0; s < sms; s++) { list.insert(list.end(), plan[s].begin(), plan[s].end()); offsets[s + 1] = list.size(); }

  int *dcost = device<int>(kTiles), *done = device<int>(kTiles), *next = device<int>(1), *doff = device<int>(sms + 1), *dlist = device<int>(kTiles);
  cudaMemcpy(dcost, cost.data(), kTiles * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(doff, offsets.data(), (sms + 1) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dlist, list.data(), kTiles * 4, cudaMemcpyHostToDevice);
  printf("%d tiles, %ld cycles in total; %d SMs, so %ld cycles each if perfectly even\n", kTiles, total, sms, total / sms);
  auto report = [&](const char* name, auto launch) {
    CUDA_CHECK(cudaMemset(done, 0, kTiles * 4)); launch(); CUDA_CHECK(cudaDeviceSynchronize());
    auto d = fetch(done, kTiles);
    const bool ok = std::all_of(d.begin(), d.end(), [](int v) { return v == 1; });
    printf("%-34s %7.3f ms   every tile once: %s\n", name, median_ms(9, launch), ok ? "yes" : "NO");
  };
  // 1,024 threads per block, so one SM (1,536 threads) holds one block at a time.
  report("one block per tile", [&] { one_block_per_tile<<<kTiles, 1024>>>(dcost, done); });
  report("fixed stride (tile += 46)", [&] { fixed_stride<<<sms, 1024>>>(dcost, done); });
  report("shared counter (atomicAdd)", [&] { cudaMemsetAsync(next, 0, 4); shared_counter<<<sms, 1024>>>(dcost, done, next); });
  report("work list planned on the CPU", [&] { work_list<<<sms, 1024>>>(dcost, done, doff, dlist); });
  report("Cluster Launch Control", [&] { launch_control<<<kTiles, 1024>>>(dcost, done); });
}

// ---- order: the same floats added in whatever order the blocks arrive, and in a fixed order.
__global__ void add_any_order(const float* x, float* sum) { atomicAdd(sum, x[blockIdx.x]); }
__global__ void add_in_order(const float* x, float* sum, int* turn) {         // turn: whose addition is next
  while (atomicAdd(turn, 0) != (int)blockIdx.x) {}
  *(volatile float*)sum = *(volatile float*)sum + x[blockIdx.x];
  __threadfence();                                                            // the sum is visible before the turn moves on
  atomicAdd(turn, 1);
}
static void demo_order() {
  const int n = 64;
  std::vector<float> x(n);
  for (int i = 0; i < n; i++) x[i] = (i % 2 ? -1.f : 1.f) * 1e4f / (i + 1) + 0.1f * i;
  float *dx = device<float>(n), *sum = device<float>(1); int* turn = device<int>(1);
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
  float one_by_one = 0.f; for (float v : x) one_by_one += v;
  for (bool fixed : {false, true}) {
    std::set<float> seen;
    for (int run = 0; run < 200; run++) {
      cudaMemset(sum, 0, 4); cudaMemset(turn, 0, 4);
      if (fixed) add_in_order<<<n, 1>>>(dx, sum, turn); else add_any_order<<<n, 1>>>(dx, sum);
      seen.insert(fetch(sum, 1)[0]);
    }
    printf("%-12s 200 runs gave %2zu different sums:", fixed ? "fixed order:" : "any order:", seen.size());
    int k = 0; for (float v : seen) if (k++ < 3) printf(" %.6f", v);
    printf("%s\n", seen.size() > 3 ? " ..." : "");
  }
  printf("adding x[0], x[1], ... on the CPU: %.6f\n", one_by_one);
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "";
  if (!strcmp(m, "roles")) run_pipeline(sum_roles, "warp 0 loads    ");
  else if (!strcmp(m, "tma")) run_pipeline(sum_tma, "thread 0 issues ");
  else if (!strcmp(m, "cluster")) demo_cluster();
  else if (!strcmp(m, "tiles")) demo_tiles();
  else if (!strcmp(m, "order")) demo_order();
  else { printf("usage: warp_jobs roles | tma | cluster | tiles | order\n"); return 1; }
  return 0;
}
