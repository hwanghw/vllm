// small_attention.cu - attention for one token, built in four steps.
//
// The sentence is "The cat sat on". The query of "on" is compared with the keys of all four tokens; the scores become
// weights; the output is the weighted sum of the values. One head, 2 numbers per vector.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o small_attention small_attention.cu
// Run:    ./small_attention [1 | 2 | 3 | 4 | time]        (no argument: all four steps)
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <algorithm>
#include <cfloat>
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

constexpr int T = 4, D = 2;                       // 4 tokens, vectors of 2 numbers
struct Result { float score[T], weight[T], out[D]; };                         // out is the answer; the rest is for printing

// ---- Step 1: one thread does everything.
__global__ void step1(const float* q, const float* k, const float* v, float scale, Result* r) {
  float score[T], weight[T], top = -FLT_MAX, sum = 0.f;
  for (int t = 0; t < T; t++) {
    score[t] = (q[0] * k[t * D] + q[1] * k[t * D + 1]) * scale;               // how well does token t match?
    top = fmaxf(top, score[t]);
  }
  for (int t = 0; t < T; t++) sum += weight[t] = expf(score[t] - top);        // softmax, first half
  for (int d = 0; d < D; d++) r->out[d] = 0.f;
  for (int t = 0; t < T; t++) {
    weight[t] /= sum;                                                         // softmax, second half
    for (int d = 0; d < D; d++) r->out[d] += weight[t] * v[t * D + d];
    r->score[t] = score[t]; r->weight[t] = weight[t];
  }
}

// ---- Step 2: thread t takes token t. The threads meet in shared memory.
__global__ void step2(const float* q, const float* k, const float* v, float scale, Result* r) {
  __shared__ float score[T], weight[T];
  int t = threadIdx.x;
  score[t] = (q[0] * k[t * D] + q[1] * k[t * D + 1]) * scale;
  __syncthreads();                                // all 4 scores are written
  float top = -FLT_MAX, sum = 0.f;
  for (int i = 0; i < T; i++) top = fmaxf(top, score[i]);
  for (int i = 0; i < T; i++) sum += expf(score[i] - top);
  weight[t] = expf(score[t] - top) / sum;
  __syncthreads();                                // all 4 weights are written
  if (t < D) {                                    // thread d makes output number d
    float acc = 0.f;
    for (int i = 0; i < T; i++) acc += weight[i] * v[i * D + t];
    r->out[t] = acc;
  }
  r->score[t] = score[t]; r->weight[t] = weight[t];
}

// ---- Steps 3 and 4: max and sum by shuffles; two threads share one output number.
// row(t) gives the place of token t: t itself in step 3, a lookup in the block table in step 4.
template <class Row>
__device__ void attend(const float* q, const float* k, const float* v, float scale, Result* r, Row row) {
  constexpr unsigned kLanes = 0xf;                // only lanes 0-3 exist
  __shared__ float weight[T];
  int t = threadIdx.x;
  const float* key = k + row(t) * D;
  float score = (q[0] * key[0] + q[1] * key[1]) * scale;                      // stays in a register
  float top = score;
  for (int mask = T / 2; mask >= 1; mask /= 2) top = fmaxf(top, __shfl_xor_sync(kLanes, top, mask));
  float e = expf(score - top), sum = e;
  for (int mask = T / 2; mask >= 1; mask /= 2) sum += __shfl_xor_sync(kLanes, sum, mask);
  weight[t] = e / sum;
  __syncthreads();                                // the next lines read other threads' weights
  int d = t / 2, first = t % 2 * 2;               // threads 0, 1: out[0]; threads 2, 3: out[1]
  float acc = 0.f;
  for (int i = first; i < first + 2; i++) acc += weight[i] * v[row(i) * D + d];
  acc += __shfl_xor_sync(kLanes, acc, 1);         // tokens 0-1 plus tokens 2-3
  if (t % 2 == 0) r->out[d] = acc;
  r->score[t] = score; r->weight[t] = weight[t];
}
__global__ void step3(const float* q, const float* k, const float* v, float scale, Result* r) {
  attend(q, k, v, scale, r, [](int t) { return t; });
}

// ---- Step 4: keys and values lie in blocks of 2 tokens, anywhere in a pool. The table says where.
constexpr int kBlockTokens = 2, kPoolBlocks = 8;
__global__ void step4(const float* q, const float* k, const float* v, const int* table, float scale, Result* r) {
  attend(q, k, v, scale, r, [table](int t) { return table[t / kBlockTokens] * kBlockTokens + t % kBlockTokens; });
}

// ---- The data. Small whole numbers, so that every score can be checked by hand.
static const char* kToken[T] = {"The", "cat", "sat", "on"};
static const float kQ[D] = {0, 2};
static const float kK[T * D] = {2, 2, 1, 2, 2, 1, 1, 2};
static const float kV[T * D] = {2, 2, 1, 2, 3, 0, 0, 3};
static const int kTable[2] = {7, 3};              // The, cat in block 7; sat, on in block 3

struct Reference { double score[T], weight[T], out[D]; };
static Reference reference() {                    // plain attention on the CPU, in double precision
  Reference r{};
  double top = -1e300, sum = 0;
  for (int t = 0; t < T; t++) {
    r.score[t] = (double(kQ[0]) * kK[t * D] + double(kQ[1]) * kK[t * D + 1]) / std::sqrt(double(D));
    top = std::max(top, r.score[t]);
  }
  for (int t = 0; t < T; t++) sum += r.weight[t] = std::exp(r.score[t] - top);
  for (int t = 0; t < T; t++)
    for (int d = 0; d < D; d++) { if (!d) r.weight[t] /= sum; r.out[d] += r.weight[t] * kV[t * D + d]; }
  return r;
}

template <class X> static X* upload(const std::vector<X>& h) {
  X* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(X)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice));
  return p;
}
struct Gpu { float *q, *k, *v, *kpool, *vpool; int* table; Result* r; } g;
static void setup() {
  g.q = upload(std::vector<float>(kQ, kQ + D));
  g.k = upload(std::vector<float>(kK, kK + T * D));
  g.v = upload(std::vector<float>(kV, kV + T * D));
  std::vector<float> kp(kPoolBlocks * kBlockTokens * D, NAN), vp = kp;         // unused places hold NaN
  for (int t = 0; t < T; t++)
    for (int d = 0; d < D; d++) {
      int row = kTable[t / kBlockTokens] * kBlockTokens + t % kBlockTokens;
      kp[row * D + d] = kK[t * D + d]; vp[row * D + d] = kV[t * D + d];
    }
  g.kpool = upload(kp); g.vpool = upload(vp);
  g.table = upload(std::vector<int>(kTable, kTable + 2));
  CUDA_CHECK(cudaMalloc(&g.r, sizeof(Result)));
}
static void cleanup() {
  for (void* p : {(void*)g.q, (void*)g.k, (void*)g.v, (void*)g.kpool, (void*)g.vpool, (void*)g.table, (void*)g.r}) CUDA_CHECK(cudaFree(p));
}

static void launch(int step) {
  const float scale = 1.f / std::sqrt(float(D));  // 0.707107
  if (step == 1) step1<<<1, 1>>>(g.q, g.k, g.v, scale, g.r);
  if (step == 2) step2<<<1, T>>>(g.q, g.k, g.v, scale, g.r);
  if (step == 3) step3<<<1, T>>>(g.q, g.k, g.v, scale, g.r);
  if (step == 4) step4<<<1, T>>>(g.q, g.kpool, g.vpool, g.table, scale, g.r);
  CUDA_CHECK(cudaGetLastError());
}

static int run(int step, const Reference& ref) {
  static const char* kWhat[] = {"", "one thread", "one thread per token, shared memory", "warp shuffles, split values", "keys and values in blocks 7 and 3"};
  Result r;
  CUDA_CHECK(cudaMemset(g.r, 0xff, sizeof(Result)));                          // NaN: a value nobody writes shows
  launch(step);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&r, g.r, sizeof(Result), cudaMemcpyDeviceToHost));
  double err = 0;
  auto see = [&err](double gpu, double cpu) { double e = std::fabs(gpu - cpu); if (!(e <= err)) err = e; };
  printf("step %d: %s\n", step, kWhat[step]);
  for (int t = 0; t < T; t++) {
    printf("  %-3s score %.6f  weight %.6f\n", kToken[t], r.score[t], r.weight[t]);
    see(r.score[t], ref.score[t]); see(r.weight[t], ref.weight[t]);
  }
  for (int d = 0; d < D; d++) see(r.out[d], ref.out[d]);
  bool ok = err < 1e-6;
  printf("  out = [%.6f, %.6f]  largest error %.1e -> %s\n", r.out[0], r.out[1], err, ok ? "PASS" : "FAIL");
  return !ok;
}

static int run_time() {                           // 4 tokens are far too few to be fast: this times the launch
  const int runs = 101;
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
  printf("GPU time of one launch, %d runs after one warm-up, us    min   median      max\n", runs);
  for (int step = 1; step <= 4; step++) {
    std::vector<float> us;
    for (int i = 0; i <= runs; i++) {
      CUDA_CHECK(cudaEventRecord(a)); launch(step); CUDA_CHECK(cudaEventRecord(b));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      if (i) us.push_back(ms * 1e3f);
    }
    std::sort(us.begin(), us.end());
    printf("step %d %55.2f %8.2f %8.2f\n", step, us[0], us[runs / 2], us[runs - 1]);
  }
  return 0;
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "all";
  const bool all = !strcmp(m, "all"), time = !strcmp(m, "time");
  if (!all && !time && (strlen(m) != 1 || *m < '1' || *m > '4')) { printf("usage: small_attention [1 | 2 | 3 | 4 | time]\n"); return 2; }
  setup();
  int bad = 0;
  if (time) bad = run_time();
  else {
    Reference ref = reference();
    printf("CPU, double precision: out = [%.9f, %.9f]\n", ref.out[0], ref.out[1]);
    for (int s = 1; s <= 4; s++) if (all || s == *m - '0') bad += run(s, ref);
  }
  cleanup();
  return bad;
}
