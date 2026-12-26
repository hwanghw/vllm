// kernel_phases.cu - look inside vLLM's ORIGINAL 2024 PagedAttention kernel while it runs.
//
// It #includes the unmodified attention_kernels.cu (commit 7f5edb5900). Before that it replaces three names
// by versions that do the same and also write down what they saw: the two warp shuffles, __syncthreads() and
// from_float(). So every value below is the 2024 kernel's own, with the line of its file. Only query head 5
// of sequence 0 is recorded.
//
// Build: make kernel_phases
// Run:   ./kernel_phases                 v1, 37 tokens: every step of a few threads
//        ./kernel_phases --seq-len 1000  v2: two partitions and the reduce kernel
//        ./kernel_phases --all           every record of all 128 threads, for scripts
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <torch/all.h>   // original-2024/harness/shim
#include "original-2024/csrc/cuda_compat.h"

namespace phases {
struct Rec { int line; char kind; int arg; float before, after; };   // kind: x = swap, b = broadcast, w = wait, f = from_float
constexpr int kMax = 160;
__device__ Rec rec[3][128][kMax];   // [partition 0, partition 1, v1 or reduce][thread][event]
__device__ int count[3][128];

__device__ inline void note(int line, char kind, int arg, float before, float after) {
  if (blockIdx.x != 5 || blockIdx.y != 0 || (gridDim.z > 1 && blockIdx.z > 1)) return;
  const int s = gridDim.z == 1 ? 2 : blockIdx.z, t = threadIdx.x, n = count[s][t]++;
  if (n < kMax) rec[s][t][n] = {line, kind, arg, before, after};
}
__device__ inline float swap(int line, float v, int mask) {
  const float got = __shfl_xor_sync(0xffffffffu, v, mask);
  note(line, 'x', mask, v, got);
  return got;
}
__device__ inline float broadcast(int line, float v, int lane) {
  const float got = __shfl_sync(0xffffffffu, v, lane);
  note(line, 'b', lane, v, got);
  return got;
}
// At a barrier: the thread's first accumulator, where the kernel has declared accs already.
struct Nothing {};
__device__ inline void wait(int line, const Nothing&) { note(line, 'w', 0, 0.f, 0.f); }
template <int N>
__device__ inline void wait(int line, const float (&accs)[N]) { note(line, 'w', 1, accs[0], 0.f); }
__device__ inline void rounded(int line, float v) { note(line, 'f', 0, v, 0.f); }
template <typename T>
__device__ inline void rounded(int, const T&) {}
}  // namespace phases
__device__ phases::Nothing accs;   // found only where the kernel has no local accs

#undef VLLM_SHFL_XOR_SYNC
#undef VLLM_SHFL_SYNC
#define VLLM_SHFL_XOR_SYNC(var, mask) phases::swap(__LINE__, var, mask)
#define VLLM_SHFL_SYNC(var, lane) phases::broadcast(__LINE__, var, lane)
#include "original-2024/csrc/quantization/fp8/nvidia/quant_utils.cuh"
#include "original-2024/csrc/attention/attention_dtypes.h"
#include "original-2024/csrc/attention/attention_utils.cuh"
#undef DISPATCH_BY_KV_CACHE_DTYPE
#define DISPATCH_BY_KV_CACHE_DTYPE(SRC_DTYPE, KV_DTYPE, FN) FN(uint16_t, uint16_t, vllm::Fp8KVCacheDataType::kAuto);
#define __syncthreads() (phases::wait(__LINE__, accs), __syncthreads())
#define from_float(to, from) (phases::rounded(__LINE__, from), from_float(to, from))
#include "original-2024/csrc/attention/attention_kernels.cu"   // the 2024 file, unmodified
#undef __syncthreads
#undef from_float

#include "running_example.h"

static phases::Rec rec[3][128][phases::kMax];
static int count[3][128];

static void show(int s, int t) {
  printf("thread %d (warp %d, lane %d)\n", t, t / 32, t % 32);
  for (int i = 0; i < count[s][t] && i < phases::kMax; i++) {
    const phases::Rec& r = rec[s][t][i];
    printf("  line %3d  ", r.line);
    if (r.kind == 'x') printf("swap with lane %2d: had %.6g, got %.6g\n", (t % 32) ^ r.arg, r.before, r.after);
    if (r.kind == 'b') printf("value of lane %d for all: %.6f\n", r.arg, r.after);
    if (r.kind == 'w') printf(r.arg ? "barrier, accs[0] = %.6f\n" : "barrier\n", r.before);
    if (r.kind == 'f') printf("round to fp16: %.6f\n", r.before);
  }
}

int main(int argc, char** argv) {
  ex::Config c;
  c.seq_len = ex::arg_int(argc, argv, "--seq-len", 37);
  const bool all = ex::arg_flag(argc, argv, "--all");
  ex::Example e(c);
  c = e.c;
  const int P = (c.seq_len + 511) / 512;
  const bool v1 = P == 1;
  auto up = [](const void* h, size_t n) { void* d; CUDA_CHECK(cudaMalloc(&d, n)); CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; };
  auto mem = [](size_t n) { void* d; CUDA_CHECK(cudaMalloc(&d, n)); return d; };
  using at::ScalarType;
  torch::Tensor out(mem(e.q.size() * 2), {1, c.num_heads, c.head_size}, ScalarType::Half);
  torch::Tensor q(up(e.q.data(), e.q.size() * 2), {1, c.num_heads, c.head_size}, ScalarType::Half);
  torch::Tensor k(up(e.k_cache.data(), e.k_cache.size() * 2), {c.num_blocks, c.num_kv_heads, c.head_size / 8, c.block_size, 8}, ScalarType::Half);
  torch::Tensor v(up(e.v_cache.data(), e.v_cache.size() * 2), {c.num_blocks, c.num_kv_heads, c.head_size, c.block_size}, ScalarType::Half);
  torch::Tensor table(up(e.block_tables.data(), e.block_tables.size() * 4), {1, e.max_blocks_per_seq}, ScalarType::Int);
  torch::Tensor lens(up(e.seq_lens.data(), 4), {1}, ScalarType::Int);
  torch::Tensor sums(mem(c.num_heads * P * 4), {1, c.num_heads, P}, ScalarType::Float);
  torch::Tensor maxima(mem(c.num_heads * P * 4), {1, c.num_heads, P}, ScalarType::Float);
  torch::Tensor tmp(mem(e.q.size() * 2 * P), {1, c.num_heads, P, c.head_size}, ScalarType::Half);
  c10::optional<torch::Tensor> none;
  if (v1) paged_attention_v1(out, q, k, v, c.num_kv_heads, e.scale, table, lens, c.block_size, c.seq_len, none, "auto", 1.0, 1.0, 0, 0, 0, 64, 0);
  else paged_attention_v2(out, sums, maxima, tmp, q, k, v, c.num_kv_heads, e.scale, table, lens, c.block_size, c.seq_len, none, "auto", 1.0, 1.0, 0, 0, 0, 64, 0);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpyFromSymbol(rec, phases::rec, sizeof(rec)));
  CUDA_CHECK(cudaMemcpyFromSymbol(count, phases::count, sizeof(count)));
  std::vector<uint16_t> got(e.q.size());
  CUDA_CHECK(cudaMemcpy(got.data(), out.data_ptr(), got.size() * 2, cudaMemcpyDeviceToHost));

  printf("the 2024 kernel, %s, %d tokens, query head 5\n", v1 ? "v1" : "v2", c.seq_len);
  for (int s = 0; s < 3; s++) {
    if (v1 && s < 2) continue;
    const char* name = v1 ? "v1" : s == 2 ? "reduce" : s ? "partition 1" : "partition 0";
    if (all) {
      for (int t = 0; t < 128; t++)
        for (int i = 0; i < count[s][t] && i < phases::kMax; i++) {
          const phases::Rec& r = rec[s][t][i];
          printf("%s t %d line %d %c %d %.9g %.9g\n", s == 2 ? (v1 ? "v1" : "reduce") : s ? "p1" : "p0", t, r.line, r.kind, r.arg, r.before, r.after);
        }
    } else if (v1) {
      for (int t : {40, 41, 8}) show(s, t);
    } else {
      printf("--- %s\n", name);
      show(s, 0);
    }
  }
  printf("out[head 5][0:5] =");
  for (int i = 0; i < 5; i++) printf(" %.6f", ex::h2f(got[5 * c.head_size + i]));
  const float err = ex::max_abs_err(got, e.reference());
  printf("\nmax |out - ref| = %.3g  ->  %s\n", err, err < 2e-2f ? "PASS" : "FAIL");
  return err < 2e-2f ? 0 : 1;
}
