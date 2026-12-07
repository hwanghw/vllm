// running_example.h - the tutorial's running example, shared by paged_attention_demo.cu
// and original-2024/harness/run_original.cu (host code + the L2 flush kernel for timing).
//
// One decode step of a Llama-3.1-8B-shaped layer: 32 query heads, 8 KV heads,
// HEAD_SIZE 128, BLOCK_SIZE 16, fp16. The sequence has 37 tokens (36 already
// cached + the new decode token, whose K/V was just written). Its block table is
// [7, 2, 9]. Pattern data makes every number hand-checkable:
//   q[d]          = 0.5 if d % 8 < 4 else 0.25            (every head)
//   k[t, g, d]    = max(0, 16 - |t - (16 + 4g)|) / 32      (token t, KV head g)
//   v[t, g, d]    = (t % 64) / 32 + d / 256
//   unused slots  = NaN, to show why the kernel masks them.
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#pragma once
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t e_ = (call);                                               \
    if (e_ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
              __FILE__, __LINE__);                                         \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

namespace ex {

inline uint16_t f2h(float f) {
  __half h = __float2half_rn(f);
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}
inline float h2f(uint16_t u) {
  __half h;
  memcpy(&h, &u, 2);
  return __half2float(h);
}
const uint16_t kNaN = 0x7E00;

struct Config {
  int num_seqs = 1;
  int num_heads = 32;
  int num_kv_heads = 8;
  int head_size = 128;
  int block_size = 16;
  int seq_len = 37;
  int num_blocks = 16;   // blocks in the whole cache (vLLM sizes this from free memory)
  bool random = false;   // random data instead of the pattern
  unsigned seed = 1;
};

// Paged cache in the 2024 kernel's layout.
//   key_cache   [num_blocks, num_kv_heads, head_size/x, block_size, x], x = 16 / sizeof(half) = 8
//   value_cache [num_blocks, num_kv_heads, head_size, block_size]
struct Example {
  Config c;
  int x = 8;
  int max_blocks_per_seq = 0;
  std::vector<uint16_t> q, k_cache, v_cache;   // fp16 bits
  std::vector<int> block_tables, seq_lens;
  float scale = 0.f;

  size_t k_index(int blk, int g, int d, int slot) const {
    return ((((size_t)blk * c.num_kv_heads + g) * (c.head_size / x) + d / x) * c.block_size + slot) * x + d % x;
  }
  size_t v_index(int blk, int g, int d, int slot) const {
    return (((size_t)blk * c.num_kv_heads + g) * c.head_size + d) * c.block_size + slot;
  }
  static float q_val(int, int, int d) { return (d % 8 < 4) ? 0.5f : 0.25f; }
  static float k_val(int t, int g, int) {
    float s = 16.f - fabsf((float)(t - (16 + 4 * g)));
    return (s > 0.f ? s : 0.f) / 32.f;
  }
  static float v_val(int t, int, int d) { return (float)(t % 64) / 32.f + (float)d / 256.f; }

  explicit Example(const Config& cfg) : c(cfg) {
    srand(c.seed);
    auto rnd = []() { return (float)rand() / RAND_MAX * 2.f - 1.f; };
    scale = 1.0f / sqrtf((float)c.head_size);
    max_blocks_per_seq = (c.seq_len + c.block_size - 1) / c.block_size;
    int need = c.num_seqs * max_blocks_per_seq;
    if (c.num_blocks < need + 10) c.num_blocks = need + 10;
    q.resize((size_t)c.num_seqs * c.num_heads * c.head_size);
    k_cache.assign((size_t)c.num_blocks * c.num_kv_heads * c.head_size * c.block_size, kNaN);
    v_cache.assign(k_cache.size(), kNaN);
    seq_lens.assign(c.num_seqs, c.seq_len);
    block_tables.resize((size_t)c.num_seqs * max_blocks_per_seq);
    // Sequence 0 of the running example uses blocks [7, 2, 9]; anything longer or
    // any other sequence gets a fixed shuffle of the remaining block ids.
    std::vector<int> ids;
    for (int b = 0; b < c.num_blocks; b++) ids.push_back(b);
    const int first[3] = {7, 2, 9};
    std::vector<int> order;
    for (int b : first) if (b < c.num_blocks) order.push_back(b);
    for (int b : ids) if (b != 7 && b != 2 && b != 9) order.push_back(b);
    for (size_t i = 3; i < order.size(); i++) std::swap(order[i], order[3 + (i * 7919) % (order.size() - 3)]);
    for (int i = 0; i < need; i++) block_tables[i] = order[i];
    for (int s = 0; s < c.num_seqs; s++)
      for (int h = 0; h < c.num_heads; h++)
        for (int d = 0; d < c.head_size; d++)
          q[((size_t)s * c.num_heads + h) * c.head_size + d] = f2h(c.random ? rnd() : q_val(s, h, d));
    for (int s = 0; s < c.num_seqs; s++)
      for (int t = 0; t < c.seq_len; t++) {
        int blk = block_tables[s * max_blocks_per_seq + t / c.block_size], slot = t % c.block_size;
        for (int g = 0; g < c.num_kv_heads; g++)
          for (int d = 0; d < c.head_size; d++) {
            k_cache[k_index(blk, g, d, slot)] = f2h(c.random ? rnd() : k_val(t, g, d));
            v_cache[v_index(blk, g, d, slot)] = f2h(c.random ? rnd() : v_val(t, g, d));
          }
      }
  }

  // Reference: plain attention over the logical tokens, in double, from the fp16 inputs.
  std::vector<float> reference() const {
    std::vector<float> out((size_t)c.num_seqs * c.num_heads * c.head_size);
    int qpk = c.num_heads / c.num_kv_heads;
    std::vector<double> s(c.seq_len);
    for (int sq = 0; sq < c.num_seqs; sq++)
      for (int h = 0; h < c.num_heads; h++) {
        int g = h / qpk;
        double m = -1e30;
        for (int t = 0; t < c.seq_len; t++) {
          int blk = block_tables[sq * max_blocks_per_seq + t / c.block_size], slot = t % c.block_size;
          double acc = 0;
          for (int d = 0; d < c.head_size; d++)
            acc += (double)h2f(q[((size_t)sq * c.num_heads + h) * c.head_size + d]) * h2f(k_cache[k_index(blk, g, d, slot)]);
          s[t] = acc * scale;
          if (s[t] > m) m = s[t];
        }
        double l = 0;
        for (int t = 0; t < c.seq_len; t++) { s[t] = exp(s[t] - m); l += s[t]; }
        for (int d = 0; d < c.head_size; d++) {
          double o = 0;
          for (int t = 0; t < c.seq_len; t++) {
            int blk = block_tables[sq * max_blocks_per_seq + t / c.block_size], slot = t % c.block_size;
            o += s[t] / l * h2f(v_cache[v_index(blk, g, d, slot)]);
          }
          out[((size_t)sq * c.num_heads + h) * c.head_size + d] = (float)o;
        }
      }
    return out;
  }

  // --dump: the inputs of sequence 0 as the kernel sees them, for query head `head`.
  // Element offsets count fp16 values from the start of k_cache / v_cache.
  void dump_inputs(int head) const {
    const int g = head / (c.num_heads / c.num_kv_heads), last = block_tables[max_blocks_per_seq - 1];
    printf("[dump] config num_heads %d num_kv_heads %d head_size %d block_size %d x %d seq_len %d num_blocks %d "
           "scale %.8f\n", c.num_heads, c.num_kv_heads, c.head_size, c.block_size, x, c.seq_len, c.num_blocks, scale);
    printf("[dump] block_table[0]:");
    for (int i = 0; i < max_blocks_per_seq; i++) printf(" %d", block_tables[i]);
    bool same = true;
    for (int h = 0; h < c.num_heads; h++)
      for (int d = 0; d < c.head_size; d++) same &= q[(size_t)h * c.head_size + d] == q[d];
    printf("\n[dump] q head %d (all %d heads equal: %s):", head, c.num_heads, same ? "yes" : "no");
    for (int d = 0; d < c.head_size; d++) printf(" %.9g", h2f(q[(size_t)head * c.head_size + d]));
    printf("\n");
    for (int t = 0; t < c.seq_len; t++) {
      const int blk = block_tables[t / c.block_size], slot = t % c.block_size;
      printf("[dump] kv_head %d token %d block %d slot %d k_elem %zu v_elem %zu\n[dump] k %d:", g, t, blk, slot,
             k_index(blk, g, 0, slot), v_index(blk, g, 0, slot), t);
      for (int d = 0; d < c.head_size; d++) printf(" %.9g", h2f(k_cache[k_index(blk, g, d, slot)]));
      printf("\n[dump] v %d:", t);
      for (int d = 0; d < c.head_size; d++) printf(" %.9g", h2f(v_cache[v_index(blk, g, d, slot)]));
      printf("\n");
    }
    for (int slot = (c.seq_len - 1) % c.block_size + 1; slot < c.block_size; slot++)
      printf("[dump] unused block %d slot %d k_elem %zu k %g v_elem %zu v %g\n", last, slot, k_index(last, g, 0, slot),
             h2f(k_cache[k_index(last, g, 0, slot)]), v_index(last, g, 0, slot), h2f(v_cache[v_index(last, g, 0, slot)]));
  }
};

// --dump: every output row of sequence 0 (fp16 from the GPU) and the CPU reference.
inline void dump_outputs(const std::vector<uint16_t>& got, const std::vector<float>& ref, int num_heads, int head_size) {
  printf("\n");
  for (int h = 0; h < num_heads; h++) {
    printf("[dump] out head %d:", h);
    for (int d = 0; d < head_size; d++) printf(" %.6f", h2f(got[(size_t)h * head_size + d]));
    printf("\n[dump] ref head %d:", h);
    for (int d = 0; d < head_size; d++) printf(" %.6f", ref[(size_t)h * head_size + d]);
    printf("\n");
  }
}

inline float max_abs_err(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
  float e = 0.f;
  for (size_t i = 0; i < ref.size(); i++) {
    float d = fabsf(h2f(got[i]) - ref[i]);
    if (!(d <= e)) e = d;   // NaN wins
  }
  return e;
}

inline int arg_int(int argc, char** argv, const char* name, int dflt) {
  for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atoi(argv[i + 1]);
  return dflt;
}
inline bool arg_flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; i++) if (!strcmp(argv[i], name)) return true;
  return false;
}


// Timing, in two modes (the lesson is on page 03, #perf-l2). Before each timed call
// the GPU runs an untimed ~0.1 ms kernel, so the CPU can queue the next launches
// ahead and the events measure only the call:
//   warm: gpu_wait_kernel just waits; inputs smaller than the L2 cache (36 MiB on
//         the RTX 5070 Ti Laptop GPU) stay in L2 from one call to the next.
//   cold: l2_flush_kernel reads a buffer twice the L2 size, which evicts the
//         inputs, as the other layers of a real decode step do.
// Each call is timed by its own pair of events; the median is reported.
__global__ void l2_flush_kernel(const int4* p, size_t n, int* sink) {
  int acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int4 v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x5eed) *sink = acc;   // keeps the loads; never true for a zeroed buffer
}

__global__ void gpu_wait_kernel(unsigned long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { __nanosleep(1000); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

template <class F>
double median_us_per_call(F run, int iters, bool cold) {
  int l2 = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  const size_t flush_bytes = 2 * (size_t)l2;
  int4* buf = nullptr;
  int* sink = nullptr;
  if (cold) {
    CUDA_CHECK(cudaMalloc(&buf, flush_bytes));
    CUDA_CHECK(cudaMemset(buf, 0, flush_bytes));
    CUDA_CHECK(cudaMalloc(&sink, sizeof(int)));
  }
  std::vector<cudaEvent_t> ev(2 * iters);
  for (auto& x : ev) CUDA_CHECK(cudaEventCreate(&x));
  for (int i = 0; i < 10; i++) run();   // warm-up
  for (int i = 0; i < iters; i++) {
    if (cold) l2_flush_kernel<<<1024, 256>>>(buf, flush_bytes / sizeof(int4), sink);
    else gpu_wait_kernel<<<1, 1>>>(100000);
    CUDA_CHECK(cudaEventRecord(ev[2 * i]));
    run();
    CUDA_CHECK(cudaEventRecord(ev[2 * i + 1]));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ms(iters);
  for (int i = 0; i < iters; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[2 * i], ev[2 * i + 1]));
  for (auto& x : ev) cudaEventDestroy(x);
  if (cold) { cudaFree(buf); cudaFree(sink); }
  std::sort(ms.begin(), ms.end());
  return ms[iters / 2] * 1000.0;
}

}  // namespace ex
