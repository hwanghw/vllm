// run_original.cu - run vLLM's ORIGINAL 2024 PagedAttention kernel without PyTorch.
//
// It #includes csrc/attention/attention_kernels.cu from vLLM commit 7f5edb5900
// (unmodified) and calls its own host entry points, paged_attention_v1() and
// paged_attention_v2(), exactly as torch.ops._C did. The only stand-ins are the
// three tiny headers in shim/ (a Tensor that is a device pointer + sizes) and,
// unless you build with -DPA_FULL_DISPATCH, a narrower dtype dispatch that only
// compiles the fp16 / "auto" cache case (the full one compiles ~860 kernels).
//
// Build (from code/):   make run_original
// Run:                  ./run_original                  running example, v1
//                       ./run_original --seq-len 1000   long enough for v2
//                       ./run_original --random         random data
//                       ./run_original --seq-len 8192 --iters 200 [--cold]
//                         time it; --cold evicts the L2 cache before each call
//                       ./run_original --dump           + all 32 output rows and the reference
//                       ./run_original --head-size 96   another head size (only the ones the
//                         2024 dispatch compiles: 64 80 96 112 120 128 192 256)
//                       ./run_original --help           every flag
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <torch/all.h>   // shim/torch/all.h
#include "../csrc/quantization/fp8/nvidia/quant_utils.cuh"
#ifndef PA_FULL_DISPATCH
  #undef DISPATCH_BY_KV_CACHE_DTYPE
  #define DISPATCH_BY_KV_CACHE_DTYPE(SRC_DTYPE, KV_DTYPE, FN)                   \
    TORCH_CHECK(SRC_DTYPE == at::ScalarType::Half && KV_DTYPE == "auto",        \
                "fast build compiles fp16 + auto only; use -DPA_FULL_DISPATCH"); \
    FN(uint16_t, uint16_t, vllm::Fp8KVCacheDataType::kAuto);
#endif
#include "../csrc/attention/attention_kernels.cu"   // the 2024 file, unmodified

#include "../../running_example.h"

int main(int argc, char** argv) {
  if (ex::arg_flag(argc, argv, "--help")) {
    printf("usage: %s [--seq-len 37] [--num-seqs 1] [--head-size 128] [--random] [--dump]\n"
           "          [--force-v 1|2] [--no-ref] [--iters N [--cold]]\n", argv[0]);
    return 0;
  }
  ex::Config c;
  c.num_seqs = ex::arg_int(argc, argv, "--num-seqs", 1);
  c.seq_len = ex::arg_int(argc, argv, "--seq-len", 37);
  c.head_size = ex::arg_int(argc, argv, "--head-size", 128);   // the 2024 dispatch rejects others
  c.random = ex::arg_flag(argc, argv, "--random");
  int iters = ex::arg_int(argc, argv, "--iters", 0);
  int force = ex::arg_int(argc, argv, "--force-v", 0);   // 1 or 2 overrides the heuristic
  const bool no_ref = ex::arg_flag(argc, argv, "--no-ref");   // skip the CPU reference (big sweeps)
  const bool cold = ex::arg_flag(argc, argv, "--cold");       // flush L2 before each timed call
  const bool dump = ex::arg_flag(argc, argv, "--dump");       // print every output row
  ex::Example e(c);
  c = e.c;

  auto up = [](const void* h, size_t n) { void* d; CUDA_CHECK(cudaMalloc(&d, n)); CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; };
  void* d_q = up(e.q.data(), e.q.size() * 2);
  void* d_k = up(e.k_cache.data(), e.k_cache.size() * 2);
  void* d_v = up(e.v_cache.data(), e.v_cache.size() * 2);
  void* d_bt = up(e.block_tables.data(), e.block_tables.size() * 4);
  void* d_sl = up(e.seq_lens.data(), e.seq_lens.size() * 4);
  void* d_out; CUDA_CHECK(cudaMalloc(&d_out, e.q.size() * 2));

  using at::ScalarType;
  const int64_t x = 8;
  torch::Tensor out(d_out, {c.num_seqs, c.num_heads, c.head_size}, ScalarType::Half);
  torch::Tensor query(d_q, {c.num_seqs, c.num_heads, c.head_size}, ScalarType::Half);
  torch::Tensor key_cache(d_k, {c.num_blocks, c.num_kv_heads, c.head_size / x, c.block_size, x}, ScalarType::Half);
  torch::Tensor value_cache(d_v, {c.num_blocks, c.num_kv_heads, c.head_size, c.block_size}, ScalarType::Half);
  torch::Tensor block_tables(d_bt, {c.num_seqs, e.max_blocks_per_seq}, ScalarType::Int);
  torch::Tensor seq_lens(d_sl, {c.num_seqs}, ScalarType::Int);

  // The same v1/v2 choice as vllm/attention/ops/paged_attn.py:117-127 at 7f5edb5900.
  const int PARTITION = 512;
  int max_num_partitions = (c.seq_len + PARTITION - 1) / PARTITION;
  bool use_v1 = c.seq_len <= 8192 && (max_num_partitions == 1 || c.num_seqs * c.num_heads > 512);
  const bool heuristic_v1 = use_v1;
  if (force) use_v1 = force == 1;

  void *d_es = nullptr, *d_ml = nullptr, *d_tmp = nullptr;
  CUDA_CHECK(cudaMalloc(&d_es, (size_t)c.num_seqs * c.num_heads * max_num_partitions * 4));
  CUDA_CHECK(cudaMalloc(&d_ml, (size_t)c.num_seqs * c.num_heads * max_num_partitions * 4));
  CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)c.num_seqs * c.num_heads * max_num_partitions * c.head_size * 2));
  torch::Tensor exp_sums(d_es, {c.num_seqs, c.num_heads, max_num_partitions}, ScalarType::Float);
  torch::Tensor max_logits(d_ml, {c.num_seqs, c.num_heads, max_num_partitions}, ScalarType::Float);
  torch::Tensor tmp_out(d_tmp, {c.num_seqs, c.num_heads, max_num_partitions, c.head_size}, ScalarType::Half);
  c10::optional<torch::Tensor> no_alibi;

  auto run = [&]() {
    if (use_v1)
      paged_attention_v1(out, query, key_cache, value_cache, c.num_kv_heads, e.scale, block_tables, seq_lens,
                         c.block_size, c.seq_len, no_alibi, "auto", 1.0, 1.0, 0, 0, 0, 64, 0);
    else
      paged_attention_v2(out, exp_sums, max_logits, tmp_out, query, key_cache, value_cache, c.num_kv_heads, e.scale,
                         block_tables, seq_lens, c.block_size, c.seq_len, no_alibi, "auto", 1.0, 1.0, 0, 0, 0, 64, 0);
  };

  printf("original 2024 kernel (vLLM 7f5edb5900): %s, num_seqs=%d num_heads=%d num_kv_heads=%d head_size=%d block_size=%d seq_len=%d %s data\n",
         use_v1 ? "paged_attention_v1" : "paged_attention_v2", c.num_seqs, c.num_heads, c.num_kv_heads, c.head_size,
         c.block_size, c.seq_len, c.random ? "random" : "pattern");
  printf("block_table[0] = [");
  for (int i = 0; i < e.max_blocks_per_seq && i < 8; i++) printf(i ? ", %d" : "%d", e.block_tables[i]);
  printf(e.max_blocks_per_seq > 8 ? ", ...]\n" : "]\n");
  printf("vLLM 2024 heuristic (paged_attn.py) would pick %s\n", heuristic_v1 ? "v1" : "v2");
  if (!use_v1) printf("v2: grid (%d, %d, %d) + reduce grid (%d, %d)\n", c.num_heads, c.num_seqs, max_num_partitions, c.num_heads, c.num_seqs);
  else printf("v1: grid (%d, %d, 1), block 128 threads\n", c.num_heads, c.num_seqs);

  run();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> got(e.q.size());
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
  const int h = 5;
  printf("out[seq 0][head %d][0:8] =", h);
  for (int d = 0; d < 8; d++) printf(" %.6f", ex::h2f(got[(size_t)h * c.head_size + d]));
  float err = 0.f;
  if (!no_ref) {
    std::vector<float> ref = e.reference();
    printf("\nref[seq 0][head %d][0:8] =", h);
    for (int d = 0; d < 8; d++) printf(" %.6f", ref[(size_t)h * c.head_size + d]);
    if (dump) ex::dump_outputs(got, ref, c.num_heads, c.head_size);
    err = ex::max_abs_err(got, ref);
    printf("\nmax |out - ref| over %zu values = %.3g  ->  %s\n", ref.size(), err, err < 2e-2f ? "PASS" : "FAIL");
  } else {
    printf("\n(reference check skipped)\n");
  }

  if (iters > 0) {
    const double us = ex::median_us_per_call(run, iters, cold);
    CUDA_CHECK(cudaGetLastError());
    double bytes = 2.0 * c.num_seqs * c.seq_len * c.num_kv_heads * c.head_size * 2.0;   // K + V read once per KV head
    printf("time %.2f us per call (median of %d, %s L2); K+V bytes %.1f MB -> %.0f GB/s effective\n", us, iters,
           cold ? "cold" : "warm", bytes / 1e6, bytes / us / 1e3);
  }
  return err < 2e-2f ? 0 : 1;
}
