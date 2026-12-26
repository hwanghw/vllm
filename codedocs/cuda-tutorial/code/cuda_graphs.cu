// cuda_graphs.cu - record a list of kernels once, replay it with one call.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o cuda_graphs cuda_graphs.cu
// Run:    ./cuda_graphs record | frozen | branches | time
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <chrono>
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

// ---- Three small kernels: y = x * factor, then y = y + amount, then total = sum of y. One thread per number.
__global__ void scale(const int* x, int* y, int factor) { y[threadIdx.x] = x[threadIdx.x] * factor; }
__global__ void add(int* y, int amount) { y[threadIdx.x] += amount; }
__global__ void sum(const int* y, int n, int* total) {
  if (threadIdx.x > 0) return;
  int s = 0;
  for (int i = 0; i < n; i++) s += y[i];
  *total = s;
}

constexpr int N = 8;
static cudaStream_t s;                            // the stream of every demo
static int fails = 0;
static int* gpu_ints(int n) { int* p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(int))); CUDA_CHECK(cudaMemset(p, 0, n * sizeof(int))); return p; }
static void put(int* dst, std::vector<int> v) { CUDA_CHECK(cudaMemcpy(dst, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice)); }
static int get(const int* p) { int v; CUDA_CHECK(cudaStreamSynchronize(s)); CUDA_CHECK(cudaMemcpy(&v, p, sizeof v, cudaMemcpyDeviceToHost)); return v; }
static void check(const char* what, int got, int want, bool should_match = true) {
  const bool ok = (got == want) == should_match; fails += !ok;
  printf("  %-46s total = %4d   wanted %4d   %s\n", what, got, want, got == want ? "right" : should_match ? "WRONG" : "wrong, as expected");
}

// Record what `step` launches on stream s, and make it runnable.
template <class F>
static cudaGraphExec_t record(F step, cudaGraph_t* keep = nullptr) {
  cudaGraph_t graph; cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  step();
  CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  if (keep) *keep = graph;
  return exec;
}

// ---- record: capture, instantiate, replay, replay with new data.
static void demo_record() {
  int *x = gpu_ints(N), *y = gpu_ints(N), *total = gpu_ints(1);
  put(x, {1, 2, 3, 4, 5, 6, 7, 8});
  put(total, {-1});                               // so that we can see who writes it

  cudaGraph_t graph; cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  scale<<<1, N, 0, s>>>(x, y, 2);                 // written down, not run
  add<<<1, N, 0, s>>>(y, 10);
  sum<<<1, N, 0, s>>>(y, N, total);
  CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  check("after the capture: nothing has run", get(total), -1);

  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  check("after instantiate: still nothing", get(total), -1);

  CUDA_CHECK(cudaGraphLaunch(exec, s));           // one call, three kernels
  check("replay 1, x = 1 2 3 4 5 6 7 8", get(total), 2 * 36 + 80);

  put(x, {10, 20, 30, 40, 50, 60, 70, 80});       // new data, same buffer
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("replay 2, x = 10 20 30 40 50 60 70 80", get(total), 2 * 360 + 80);

  size_t nodes; CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  printf("  the graph has %zu nodes\n", nodes);
}

// ---- frozen: four things a graph remembers, each first wrong and then repaired.
__global__ void scale_from_memory(const int* x, int* y, const int* factor) { y[threadIdx.x] = x[threadIdx.x] * *factor; }
__global__ void scale_masked(const int* x, int* y, const int* n) { y[threadIdx.x] = threadIdx.x < *n ? x[threadIdx.x] * 2 : 0; }

static void frozen_buffer() {
  printf("1. the address of a buffer\n");
  int *a = gpu_ints(N), *b = gpu_ints(N), *y = gpu_ints(N), *total = gpu_ints(1);
  put(a, {1, 2, 3, 4, 5, 6, 7, 8});
  put(b, {10, 20, 30, 40, 50, 60, 70, 80});
  int* x = a;
  auto exec = record([&] { scale<<<1, N, 0, s>>>(x, y, 2); sum<<<1, N, 0, s>>>(y, N, total); });
  x = b;                                          // the graph does not look at our variable again
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("x = b, then replay", get(total), 720, false);
  CUDA_CHECK(cudaMemcpyAsync(a, b, N * sizeof(int), cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("copy b into a, then replay", get(total), 720);
}

static void frozen_argument() {
  printf("2. the value of an argument\n");
  int *x = gpu_ints(N), *y = gpu_ints(N), *total = gpu_ints(1), *factor_mem = gpu_ints(1);
  put(x, {1, 2, 3, 4, 5, 6, 7, 8});
  int factor = 2;
  cudaGraph_t graph;
  auto exec = record([&] { scale<<<1, N, 0, s>>>(x, y, factor); sum<<<1, N, 0, s>>>(y, N, total); }, &graph);
  factor = 3;                                     // the graph kept a copy of the old value
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("factor = 3, then replay", get(total), 108, false);

  put(factor_mem, {2});
  auto exec2 = record([&] { scale_from_memory<<<1, N, 0, s>>>(x, y, factor_mem); sum<<<1, N, 0, s>>>(y, N, total); });
  put(factor_mem, {3});                           // the kernel reads this at every replay
  CUDA_CHECK(cudaGraphLaunch(exec2, s));
  check("factor in GPU memory, then replay", get(total), 108);

  cudaGraphNode_t first; size_t one = 1;          // or: change the recorded launch itself
  CUDA_CHECK(cudaGraphGetRootNodes(graph, &first, &one));
  cudaKernelNodeParams p; CUDA_CHECK(cudaGraphKernelNodeGetParams(first, &p));
  void* args[] = {&x, &y, &factor};
  p.kernelParams = args;
  CUDA_CHECK(cudaGraphExecKernelNodeSetParams(exec, first, &p));
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("update the recorded node, then replay", get(total), 108);
}

static void frozen_size() {
  printf("3. the size of the launch\n");
  int *x = gpu_ints(N), *y = gpu_ints(N), *total = gpu_ints(1), *n_mem = gpu_ints(1);
  put(x, {1, 2, 3, 4, 5, 6, 7, 8});
  int n = 4;
  auto exec = record([&] { scale<<<1, n, 0, s>>>(x, y, 2); sum<<<1, n, 0, s>>>(y, n, total); });
  n = 6;                                          // two more numbers, but only four threads were recorded
  CUDA_CHECK(cudaGraphLaunch(exec, s));
  check("n = 6, replay a graph made for 4", get(total), 42, false);

  auto exec8 = record([&] { scale_masked<<<1, 8, 0, s>>>(x, y, n_mem); sum<<<1, 8, 0, s>>>(y, 8, total); });
  put(n_mem, {6});                                // threads 6 and 7 write 0
  CUDA_CHECK(cudaGraphLaunch(exec8, s));
  check("n = 6, padded to a graph made for 8", get(total), 42);
}

static void frozen_cpu_code() {
  printf("4. the CPU code between the launches\n");
  int *x = gpu_ints(N), *y = gpu_ints(N), *total = gpu_ints(1);
  put(x, {1, 2, 3, 4, 5, 6, 7, 8});
  int steps = 0; bool bonus = false;
  auto step = [&] {
    steps++;                                      // CPU code: runs when step() is called, not in a replay
    scale<<<1, N, 0, s>>>(x, y, 2);
    if (bonus) add<<<1, N, 0, s>>>(y, 10);        // decided once, at the capture
    sum<<<1, N, 0, s>>>(y, N, total);
  };
  auto plain = record(step);
  bonus = true;
  for (int i = 0; i < 3; i++) CUDA_CHECK(cudaGraphLaunch(plain, s));
  check("bonus = true, then 3 replays", get(total), 152, false);
  printf("  steps counted: %d, steps done: 3\n", steps); fails += steps != 1;

  auto with_bonus = record(step);                 // one graph per case; the CPU chooses and counts
  steps = 0;
  for (int i = 0; i < 3; i++) { steps++; CUDA_CHECK(cudaGraphLaunch(bonus ? with_bonus : plain, s)); }
  check("one graph per case, then 3 replays", get(total), 152);
  printf("  steps counted: %d, steps done: 3\n", steps); fails += steps != 3;
}

// ---- branches: work from two streams, tied together with events, becomes one graph with two branches.
__device__ void wait_cycles(long long cycles) { const long long t0 = clock64(); while (clock64() - t0 < cycles) {} }
__global__ void load(int* x) { x[threadIdx.x] = threadIdx.x + 1; }
__global__ void left(const int* x, int* a, long long cycles) { wait_cycles(cycles); a[threadIdx.x] = x[threadIdx.x] * 2; }
__global__ void right(const int* x, int* b, long long cycles) { wait_cycles(cycles); b[threadIdx.x] = x[threadIdx.x] + 10; }
__global__ void join(const int* a, const int* b, int* total) { atomicAdd(total, a[threadIdx.x] + b[threadIdx.x]); }

static const char* name_of(cudaGraphNode_t node) {
  cudaKernelNodeParams p; CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &p));
  return p.func == (void*)load ? "load" : p.func == (void*)left ? "left" : p.func == (void*)right ? "right" : p.func == (void*)join ? "join" : "?";
}
static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static void demo_branches() {
  int *x = gpu_ints(N), *a = gpu_ints(N), *b = gpu_ints(N), *total = gpu_ints(1);
  const long long work = 2000000;                 // clock cycles that left and right take
  cudaStream_t s2; CUDA_CHECK(cudaStreamCreate(&s2));
  cudaEvent_t loaded, right_done; CUDA_CHECK(cudaEventCreate(&loaded)); CUDA_CHECK(cudaEventCreate(&right_done));
  auto one_stream = [&] {
    load<<<1, N, 0, s>>>(x);
    left<<<1, N, 0, s>>>(x, a, work);
    right<<<1, N, 0, s>>>(x, b, work);
    join<<<1, N, 0, s>>>(a, b, total);
  };
  auto two_streams = [&] {
    load<<<1, N, 0, s>>>(x);
    CUDA_CHECK(cudaEventRecord(loaded, s));
    CUDA_CHECK(cudaStreamWaitEvent(s2, loaded));  // s2 joins the recording here
    left<<<1, N, 0, s>>>(x, a, work);
    right<<<1, N, 0, s2>>>(x, b, work);
    CUDA_CHECK(cudaEventRecord(right_done, s2));
    CUDA_CHECK(cudaStreamWaitEvent(s, right_done));
    join<<<1, N, 0, s>>>(a, b, total);
  };
  auto report = [&](const char* name, auto step) {
    cudaGraph_t graph; auto exec = record(step, &graph);
    size_t n; CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &n));
    std::vector<cudaGraphNode_t> from(n), to(n); std::vector<cudaGraphEdgeData> data(n);
    CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &n));
    printf("%s: %zu edges\n", name, n);
    for (size_t i = 0; i < n; i++) printf("  %-5s -> %s\n", name_of(from[i]), name_of(to[i]));
    std::vector<double> ms;
    for (int i = 0; i < 12; i++) {
      CUDA_CHECK(cudaMemset(total, 0, sizeof(int)));
      auto t0 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaGraphLaunch(exec, s)); CUDA_CHECK(cudaStreamSynchronize(s));
      if (i) ms.push_back(ms_since(t0));
    }
    std::sort(ms.begin(), ms.end());
    printf("  one replay: min %.2f, median %.2f, max %.2f ms\n", ms[0], ms[5], ms[10]);
    check("sum of x * 2 and x + 10", get(total), 2 * 36 + 36 + 80);
  };
  report("one stream", one_stream);
  report("two streams", two_streams);
}

// ---- time: 200 launches one by one, against one replay of the same 200, for short and for long kernels.
__global__ void tick(int* count, long long cycles) { wait_cycles(cycles); if (threadIdx.x == 0) *count += 1; }

struct Times { std::vector<double> cpu, all; };   // ms in the launch calls; ms until the GPU was done
static double at(std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[(size_t)(q * (v.size() - 1))]; }
template <class F>
static Times measure(F launch) {
  Times t;
  for (int i = 0; i < 22; i++) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    auto t0 = std::chrono::steady_clock::now();
    launch();
    const double cpu = ms_since(t0);
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (i) { t.cpu.push_back(cpu); t.all.push_back(ms_since(t0)); }   // run 0 is the warm-up
  }
  return t;
}
static void demo_time() {
  constexpr int kLaunches = 200;
  int* count = gpu_ints(1);
  printf("%d kernels of so many cycles each; 21 timed runs: min, median, max in ms\n", kLaunches);
  printf("%7s | %-21s %-22s | %-21s %-22s |\n", "", "one by one, CPU busy", "until the GPU is done", "one replay, CPU busy", "until the GPU is done");
  for (long long cycles : {0, 2000, 10000, 50000, 250000}) {
    auto step = [&] { for (int i = 0; i < kLaunches; i++) tick<<<1, 128, 0, s>>>(count, cycles); };
    auto t0 = std::chrono::steady_clock::now();
    auto exec = record(step);
    const double once = ms_since(t0);
    put(count, {0});
    Times a = measure(step), b = measure([&] { CUDA_CHECK(cudaGraphLaunch(exec, s)); });
    const bool ok = get(count) == 2 * 22 * kLaunches; fails += !ok;
    auto show = [](const std::vector<double>& v) { printf(" %6.3f %6.3f %6.3f ", at(v, 0), at(v, .5), at(v, 1)); };
    printf("%7lld |", cycles); show(a.cpu); show(a.all); printf("|"); show(b.cpu); show(b.all);
    printf("| %5.2fx   recorded in %.2f ms  %s\n", at(a.all, .5) / at(b.all, .5), once, ok ? "PASS" : "FAIL");
  }
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "";
  CUDA_CHECK(cudaStreamCreate(&s));
  if (!strcmp(m, "record")) demo_record();
  else if (!strcmp(m, "frozen")) { frozen_buffer(); frozen_argument(); frozen_size(); frozen_cpu_code(); }
  else if (!strcmp(m, "branches")) demo_branches();
  else if (!strcmp(m, "time")) demo_time();
  else { printf("usage: cuda_graphs record | frozen | branches | time\n"); return 1; }
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails != 0;
}
