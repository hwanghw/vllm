// first_program.cu - the first CUDA program of the tutorial: c[i] = a[i] + b[i].
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o first_program first_program.cu
// Run:    ./first_program add | tiny | big | bounds | clock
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

// ---- The kernel. Every thread runs this function once and adds one pair of numbers.
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;  // my element
  if (i < n) c[i] = a[i] + b[i];                  // the last block may have more threads than elements
}

// ---- The same kernel, and each thread also signs its element.
__global__ void add_signed(const float* a, const float* b, float* c, int n, int* block, int* thread) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { c[i] = a[i] + b[i]; block[i] = blockIdx.x; thread[i] = threadIdx.x; }
}

// ---- The mistake: no "if (i < n)".
__global__ void add_no_check(const float* a, const float* b, float* c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  c[i] = a[i] + b[i];
}

static void fill(std::vector<float>& a, std::vector<float>& b) {
  for (size_t i = 0; i < a.size(); i++) { a[i] = i % 1000; b[i] = 10.f * (i % 1000); }
}

// Compare with the same sum on the CPU.
static int check(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& c) {
  size_t wrong = 0;
  for (size_t i = 0; i < c.size(); i++) wrong += c[i] != a[i] + b[i];
  printf("compared with the CPU: %zu of %zu values wrong -> %s\n", wrong, c.size(), wrong ? "FAIL" : "PASS");
  return wrong != 0;
}

static int run_add(int n, int threads) {
  std::vector<float> a(n), b(n), c(n);
  fill(a, b);
  size_t bytes = n * sizeof(float);
  int blocks = (n + threads - 1) / threads;       // round up

  float *da, *db, *dc;                            // 1. get GPU memory
  CUDA_CHECK(cudaMalloc(&da, bytes)); CUDA_CHECK(cudaMalloc(&db, bytes)); CUDA_CHECK(cudaMalloc(&dc, bytes));
  CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));       // 2. copy the inputs to it
  CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
  add<<<blocks, threads>>>(da, db, dc, n);        // 3. launch: returns at once
  CUDA_CHECK(cudaGetLastError());                 //    was the launch accepted?
  CUDA_CHECK(cudaDeviceSynchronize());            // 4. wait: did the kernel run without a fault?
  CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));       // 5. copy the result back
  CUDA_CHECK(cudaFree(da)); CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(dc));   // 6. free

  printf("n = %d, %d threads per block: %d / %d rounded up = %d blocks = %d threads\n", n, threads, n, threads, blocks, blocks * threads);
  printf("last block: %d threads add, %d find i >= n and do nothing\n", n - (blocks - 1) * threads, blocks * threads - n);
  printf("c[0] = %.0f, c[1] = %.0f, c[%d] = %.0f\n", c[0], c[1], n - 1, c[n - 1]);
  return check(a, b, c);
}

static int run_tiny() {
  const int n = 8, threads = 4, blocks = 2;
  std::vector<float> a(n), b(n), c(n);
  std::vector<int> block(n), thread(n);
  fill(a, b);
  float *da, *db, *dc; int *dblock, *dthread;
  CUDA_CHECK(cudaMalloc(&da, n * 4)); CUDA_CHECK(cudaMalloc(&db, n * 4)); CUDA_CHECK(cudaMalloc(&dc, n * 4));
  CUDA_CHECK(cudaMalloc(&dblock, n * 4)); CUDA_CHECK(cudaMalloc(&dthread, n * 4));
  CUDA_CHECK(cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * 4, cudaMemcpyHostToDevice));
  add_signed<<<blocks, threads>>>(da, db, dc, n, dblock, dthread);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(c.data(), dc, n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(block.data(), dblock, n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(thread.data(), dthread, n * 4, cudaMemcpyDeviceToHost));
  printf("%d elements, %d blocks x %d threads\n", n, blocks, threads);
  for (int i = 0; i < n; i++)
    printf("c[%d] = %.0f + %2.0f = %2.0f   written by block %d, thread %d: %d * %d + %d = %d\n",
           i, a[i], b[i], c[i], block[i], thread[i], block[i], threads, thread[i], i);
  for (void* p : {(void*)da, (void*)db, (void*)dc, (void*)dblock, (void*)dthread}) CUDA_CHECK(cudaFree(p));
  return check(a, b, c);
}

// 10 elements, 3 blocks x 4 threads = 12 threads: threads 10 and 11 read and write past the end. They hit the unused
// padding behind these small arrays, so the plain run looks fine. compute-sanitizer --tool memcheck finds them.
static int run_bounds() {
  const int n = 10;
  std::vector<float> a(n), b(n), c(n);
  fill(a, b);
  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, n * 4)); CUDA_CHECK(cudaMalloc(&db, n * 4)); CUDA_CHECK(cudaMalloc(&dc, n * 4));
  CUDA_CHECK(cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * 4, cudaMemcpyHostToDevice));
  add_no_check<<<3, 4>>>(da, db, dc);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(c.data(), dc, n * 4, cudaMemcpyDeviceToHost));
  printf("n = 10, 12 threads, no bounds check\n");
  return check(a, b, c);
}

static void print_times(const char* what, std::vector<double> us) {
  std::sort(us.begin(), us.end());
  printf("%-44s %8.1f %8.1f %8.1f\n", what, us.front(), us[us.size() / 2], us.back());
}

// Three ways to time one launch that adds 64 Mi pairs. Only the first is wrong.
static int run_clock() {
  using clk = std::chrono::steady_clock;
  auto us = [](clk::time_point s) { return std::chrono::duration<double, std::micro>(clk::now() - s).count(); };
  const int n = 64 << 20, runs = 11;
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, n * 4ul)); CUDA_CHECK(cudaMalloc(&b, n * 4ul)); CUDA_CHECK(cudaMalloc(&c, n * 4ul));
  CUDA_CHECK(cudaMemset(a, 0, n * 4ul)); CUDA_CHECK(cudaMemset(b, 0, n * 4ul));
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end));
  std::vector<double> launch_only, with_wait, events;
  for (int r = 0; r <= runs; r++) {               // run 0 warms up and is not counted
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = clk::now();
    CUDA_CHECK(cudaEventRecord(begin));
    add<<<n / 256, 256>>>(a, b, c, n);
    CUDA_CHECK(cudaEventRecord(end));
    double t1 = us(t0);                           // wrong: the kernel has only been queued
    CUDA_CHECK(cudaDeviceSynchronize());
    double t2 = us(t0);                           // right: the kernel has ended
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));             // right: the GPU's own clock
    if (r) { launch_only.push_back(t1); with_wait.push_back(t2); events.push_back(ms * 1e3); }
  }
  printf("%d additions, %d runs after one warm-up, us          min   median      max\n", n, runs);
  print_times("CPU clock, stopped after the launch (WRONG)", launch_only);
  print_times("CPU clock, stopped after the wait", with_wait);
  print_times("GPU events around the kernel", events);
  CUDA_CHECK(cudaFree(a)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(c));
  return 0;
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "tiny";
  if (!strcmp(m, "tiny")) return run_tiny();
  if (!strcmp(m, "add")) return run_add(8, 4);
  if (!strcmp(m, "big")) return run_add(1000003, 256);
  if (!strcmp(m, "bounds")) return run_bounds();
  if (!strcmp(m, "clock")) return run_clock();
  printf("usage: first_program add | tiny | big | bounds | clock\n");
  return 2;
}
