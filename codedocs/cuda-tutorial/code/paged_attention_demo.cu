// paged_attention_demo.cu - a simplified, standalone copy of vLLM's 2024
// PagedAttention decode kernel (csrc/attention/attention_kernels.cu at commit
// 7f5edb5900), written for the CUDA tutorial in codedocs/cuda-tutorial/.
//
// Same algorithm, same names, same KV-cache layout, same thread mapping:
//   grid  = (num_heads, num_seqs, num_partitions), block = NUM_THREADS threads
//   key_cache   [num_blocks, num_kv_heads, HEAD_SIZE/x, BLOCK_SIZE, x], x = 8 halves (16 bytes)
//   value_cache [num_blocks, num_kv_heads, HEAD_SIZE, BLOCK_SIZE]
// Left out: bf16/fp32/fp8, ALiBi, block-sparse. Kept: thread groups, 16-byte
// vector loads, warp-shuffle reductions, fp16 LV dot with fp32 accumulators,
// the NaN guard, v2 partitions + reduce kernel.
//
// Build:  nvcc -O2 -lineinfo -arch=sm_120 -o paged_attention_demo paged_attention_demo.cu
// Run:    ./paged_attention_demo                 running example (37 tokens, v1)
//         ./paged_attention_demo --trace         + device printf from head 5, thread 41
//         ./paged_attention_demo --seq-len 1000  long enough for v2 (2 partitions)
//         ./paged_attention_demo --dump          + every input, score, weight and output; --help
// Adapted from vLLM (Apache-2.0); simplified for teaching.

#include <cfloat>
#include "running_example.h"

constexpr int WARP_SIZE = 32;
__host__ __device__ constexpr int div_up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int cmax(int a, int b) { return a > b ? a : b; }
__host__ __device__ constexpr int cmin(int a, int b) { return a < b ? a : b; }

// N halves that move as one load: 4 halves = 8 bytes (uint2), 8 halves = 16 bytes (uint4).
template <int N>
struct alignas(2 * N) HVec {
  __half h[N];
};

template <int N, bool VEC_LOADS>
__device__ __forceinline__ HVec<N> load(const __half* p) {
  if constexpr (VEC_LOADS) {
    return *reinterpret_cast<const HVec<N>*>(p);   // one 8- or 16-byte load
  } else {
    HVec<N> v;                                       // N separate 2-byte loads
#pragma unroll
    for (int i = 0; i < N; i++) v.h[i] = p[i];
    return v;
  }
}

// q . k for one vec, in fp32 (like Qk_dot in attention_utils.cuh).
template <int N>
__device__ __forceinline__ float dot_f32(const HVec<N>& a, const HVec<N>& b) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < N; i++) s = fmaf(__half2float(a.h[i]), __half2float(b.h[i]), s);
  return s;
}

// logits . v for 8 halves, the way the 2024 kernel's dot(uint4, uint4) does it:
// four half2 multiplies, three half2 adds, then the two halves added in fp32.
__device__ __forceinline__ float dot8_fp16(const HVec<8>& a, const HVec<8>& b) {
  const __half2* a2 = reinterpret_cast<const __half2*>(a.h);
  const __half2* b2 = reinterpret_cast<const __half2*>(b.h);
  __half2 c = __hmul2(a2[0], b2[0]);
#pragma unroll
  for (int i = 1; i < 4; i++) c = __hadd2(c, __hmul2(a2[i], b2[i]));
  return __low2float(c) + __high2float(c);
}

template <int NUM_WARPS>
__device__ float block_sum(float* red_smem, float sum) {
  const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
  if (lane == 0) red_smem[warp] = sum;
  __syncthreads();
  if (lane < NUM_WARPS) sum = red_smem[lane];
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
  return __shfl_sync(0xffffffffu, sum, 0);
}

struct Trace {        // which thread block prints (head, seq 0, partition 0); -1 = none
  int head = -1, dump = 0;   // dump = 1 (--dump): also print every score, exp and weight
};
#ifndef DEMO_TRACE
#define DEMO_TRACE 1   // -DDEMO_TRACE=0 compiles the printf calls out (fewer registers)
#endif
#define TR(cond, ...) do { if (DEMO_TRACE && tracing && (cond)) printf(__VA_ARGS__); } while (0)

template <int HEAD_SIZE, int BLOCK_SIZE, int NUM_THREADS, int PARTITION_SIZE, bool VEC_LOADS>
__global__ void __launch_bounds__(NUM_THREADS) paged_attention_demo_kernel(
    float* __restrict__ exp_sums,          // [num_seqs, num_heads, max_num_partitions]   (v2 only)
    float* __restrict__ max_logits,        // [num_seqs, num_heads, max_num_partitions]   (v2 only)
    __half* __restrict__ out,              // [num_seqs, num_heads, max_num_partitions, HEAD_SIZE]
    const __half* __restrict__ q,          // [num_seqs, num_heads, HEAD_SIZE]
    const __half* __restrict__ k_cache,    // [num_blocks, num_kv_heads, HEAD_SIZE/x, BLOCK_SIZE, x]
    const __half* __restrict__ v_cache,    // [num_blocks, num_kv_heads, HEAD_SIZE, BLOCK_SIZE]
    int num_kv_heads, float scale,
    const int* __restrict__ block_tables,  // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,      // [num_seqs]
    int max_num_blocks_per_seq, int q_stride, int kv_block_stride, int kv_head_stride,
    bool nan_guard, Trace trace) {
  const int head_idx = blockIdx.x, seq_idx = blockIdx.y, partition_idx = blockIdx.z;
  const int num_heads = gridDim.x, max_num_partitions = gridDim.z;
  const bool tracing = head_idx == trace.head && seq_idx == 0 && partition_idx == 0;
  constexpr bool USE_PARTITIONING = PARTITION_SIZE > 0;
  const int seq_len = seq_lens[seq_idx];
  if (USE_PARTITIONING && partition_idx * PARTITION_SIZE >= seq_len) return;   // nothing to do

  // Which blocks and tokens this thread block owns.
  const int num_seq_blocks = div_up(seq_len, BLOCK_SIZE);
  const int num_blocks_per_partition = USE_PARTITIONING ? PARTITION_SIZE / BLOCK_SIZE : num_seq_blocks;
  const int start_block_idx = USE_PARTITIONING ? partition_idx * num_blocks_per_partition : 0;
  const int end_block_idx = cmin(start_block_idx + num_blocks_per_partition, num_seq_blocks);
  const int start_token_idx = start_block_idx * BLOCK_SIZE;
  const int end_token_idx = cmin(end_block_idx * BLOCK_SIZE, seq_len);
  const int num_tokens = end_token_idx - start_token_idx;

  // Compile-time shape of the work (all constexpr: the compiler unrolls with them).
  constexpr int THREAD_GROUP_SIZE = cmax(WARP_SIZE / BLOCK_SIZE, 1);
  constexpr int NUM_THREAD_GROUPS = NUM_THREADS / THREAD_GROUP_SIZE;
  constexpr int NUM_TOKENS_PER_THREAD_GROUP = div_up(BLOCK_SIZE, WARP_SIZE);
  constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  constexpr int VEC_SIZE = cmax(16 / (THREAD_GROUP_SIZE * 2), 1);   // halves per K/Q load
  constexpr int NUM_VECS_PER_THREAD = HEAD_SIZE / THREAD_GROUP_SIZE / VEC_SIZE;
  constexpr int x = 16 / 2;                                            // halves per 16 bytes
  using K_vec = HVec<VEC_SIZE>;

  const int thread_idx = threadIdx.x, warp_idx = thread_idx / WARP_SIZE, lane = thread_idx % WARP_SIZE;
  const int thread_group_idx = thread_idx / THREAD_GROUP_SIZE;
  const int thread_group_offset = thread_idx % THREAD_GROUP_SIZE;
  const int kv_head_idx = head_idx / (num_heads / num_kv_heads);

  TR(thread_idx == 0, "[setup] head %d -> kv_head %d | THREAD_GROUP_SIZE=%d VEC_SIZE=%d NUM_VECS_PER_THREAD=%d x=%d NUM_WARPS=%d\n",
     head_idx, kv_head_idx, THREAD_GROUP_SIZE, VEC_SIZE, NUM_VECS_PER_THREAD, x, NUM_WARPS);

  // 1. The query: the whole thread block copies it into shared memory once.
  const __half* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
  __shared__ K_vec q_vecs[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD];
  for (int i = thread_group_idx; i < NUM_VECS_PER_THREAD; i += NUM_THREAD_GROUPS) {
    const int vec_idx = thread_group_offset + i * THREAD_GROUP_SIZE;
    q_vecs[thread_group_offset][i] = load<VEC_SIZE, VEC_LOADS>(q_ptr + vec_idx * VEC_SIZE);
  }
  __syncthreads();
  TR(thread_idx == 41, "[Q] thread 41 (warp %d, lane %d, thread group %d, offset %d) uses row q_vecs[%d][*]: "
     "q_vecs[%d][0] = q[%d..%d] = (%.4f %.4f %.4f %.4f), loaded by thread %d\n",
     warp_idx, lane, thread_group_idx, thread_group_offset, thread_group_offset, thread_group_offset,
     thread_group_offset * VEC_SIZE, thread_group_offset * VEC_SIZE + VEC_SIZE - 1,
     __half2float(q_vecs[thread_group_offset][0].h[0]), __half2float(q_vecs[thread_group_offset][0].h[1 % VEC_SIZE]),
     __half2float(q_vecs[thread_group_offset][0].h[2 % VEC_SIZE]), __half2float(q_vecs[thread_group_offset][0].h[3 % VEC_SIZE]),
     thread_group_offset);

  extern __shared__ float shared_mem[];   // logits now, output scratch later
  float* logits = shared_mem;
  __shared__ float red_smem[2 * NUM_WARPS];
  float qk_max = -FLT_MAX;
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;

  // 2. QK: each warp takes one block of keys per iteration; each thread group one key.
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx; block_idx += NUM_WARPS) {
    const int64_t physical_block_number = block_table[block_idx];
    for (int i = 0; i < NUM_TOKENS_PER_THREAD_GROUP; i++) {
      const int physical_block_offset = (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE;
      const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
      const __half* k_ptr = k_cache + physical_block_number * kv_block_stride + kv_head_idx * kv_head_stride +
                            physical_block_offset * x;
      const bool me = thread_idx == 41 || thread_idx == 40;
      TR(me, "[K] thread %d: block_idx %d -> physical block %lld (block_table[%d]), slot %d, token %d, k_ptr = k_cache + %lld\n",
         thread_idx, block_idx, (long long)physical_block_number, block_idx, physical_block_offset, token_idx,
         (long long)(k_ptr - k_cache));
      float partial = 0.f;
#pragma unroll
      for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;
        const __half* p = k_ptr + offset1 * BLOCK_SIZE * x + offset2;
        K_vec k_vec = load<VEC_SIZE, VEC_LOADS>(p);
        partial += dot_f32(q_vecs[thread_group_offset][j], k_vec);
        TR(me && (j < 2 || j == NUM_VECS_PER_THREAD - 1),
           "[K] thread %d j=%2d vec_idx=%2d offset1=%2d offset2=%d -> element %lld (byte %lld) = k[%d][%d..%d] = (%.4f ...)  partial=%.4f\n",
           thread_idx, j, vec_idx, offset1, offset2, (long long)(p - k_cache), (long long)(p - k_cache) * 2, token_idx,
           vec_idx * VEC_SIZE, vec_idx * VEC_SIZE + VEC_SIZE - 1, __half2float(k_vec.h[0]), partial);
      }
      float qk = partial;   // the thread group adds its partial dot products
#pragma unroll
      for (int mask = THREAD_GROUP_SIZE / 2; mask >= 1; mask /= 2) qk += __shfl_xor_sync(0xffffffffu, qk, mask);
      qk *= scale;
      TR(me, "[QK] thread %d: own partial %.4f, after shuffle-xor sum %.4f, times scale %.8f -> qk = %.6f\n",
         thread_idx, partial, qk / scale, scale, qk);
      if (thread_group_offset == 0) {
        const bool mask = token_idx >= seq_len;
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
    }
  }

  // 3. Softmax. Max over the warp (thread groups' leaders), then over the warps.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= THREAD_GROUP_SIZE; mask /= 2)
    qk_max = fmaxf(qk_max, __shfl_xor_sync(0xffffffffu, qk_max, mask));
  if (lane == 0) red_smem[warp_idx] = qk_max;
  TR(lane == 0, "[max] warp %d: qk_max after the in-warp shuffle = %.6g\n", warp_idx, qk_max);
  __syncthreads();
  qk_max = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) qk_max = fmaxf(qk_max, __shfl_xor_sync(0xffffffffu, qk_max, mask));
  qk_max = __shfl_sync(0xffffffffu, qk_max, 0);
  if (DEMO_TRACE && tracing && trace.dump) {   // --dump: every score, masked slots included
    if (thread_idx == 0) {
      for (int t = 0; t < (end_block_idx - start_block_idx) * BLOCK_SIZE; t++)
        printf("[dump] qk %d %.7f%s\n", start_token_idx + t, logits[t], t >= num_tokens ? " masked" : "");
      printf("[dump] qk_max %.7f\n", qk_max);
    }
    __syncthreads();   // the exp loop below overwrites logits
  }

  float exp_sum = 0.f;
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    const float val = __expf(logits[i] - qk_max);
    logits[i] = val;
    exp_sum += val;
  }
  exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum);
  if (DEMO_TRACE && tracing && trace.dump) {   // --dump: every exp(qk - qk_max)
    if (thread_idx == 0) {
      for (int t = 0; t < num_tokens; t++) printf("[dump] exp %d %.7f\n", start_token_idx + t, logits[t]);
      printf("[dump] exp_sum %.7f\n", exp_sum);
    }
    __syncthreads();   // the next loop overwrites logits with the weights
  }
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) logits[i] *= inv_sum;
  __syncthreads();
  if (DEMO_TRACE && tracing && trace.dump && thread_idx == 0) {   // --dump: every weight, fp32 and as fp16
    float s = 0.f, s16 = 0.f;
    for (int t = 0; t < num_tokens; t++) {
      const float p16 = __half2float(__float2half_rn(logits[t]));
      s += logits[t];
      s16 += p16;
      printf("[dump] p %d %.7f fp16 %.7f\n", start_token_idx + t, logits[t], p16);
    }
    printf("[dump] inv_sum %.7f sum_p %.7f sum_p_fp16 %.7f\n", inv_sum, s, s16);
  }
  TR(thread_idx == 0, "[softmax] qk_max = %.6f  exp_sum = %.6f  inv_sum = %.6f\n", qk_max, exp_sum, inv_sum);
  TR(thread_idx == 0, "[softmax] p[0] = %.6f  p[16] = %.6f  p[20] = %.6f  p[36] = %.6f\n",
     logits[0], 16 < num_tokens ? logits[16] : 0.f, 20 < num_tokens ? logits[20] : 0.f, 36 < num_tokens ? logits[36] : 0.f);

  if (USE_PARTITIONING && thread_idx == 0) {
    const int idx = (seq_idx * num_heads + head_idx) * max_num_partitions + partition_idx;
    max_logits[idx] = qk_max;
    exp_sums[idx] = exp_sum;
  }

  // 4. LV: each thread reads 8 tokens' values (16 bytes) for one head row at a time.
  constexpr int V_VEC_SIZE = cmin(16 / 2, BLOCK_SIZE);
  static_assert(V_VEC_SIZE == 8, "this demo supports BLOCK_SIZE >= 8");
  constexpr int NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE;
  constexpr int NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW;
  constexpr int NUM_ROWS_PER_THREAD = div_up(HEAD_SIZE, NUM_ROWS_PER_ITER);
  float accs[NUM_ROWS_PER_THREAD];
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) accs[i] = 0.f;

  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx; block_idx += NUM_WARPS) {
    const int64_t physical_block_number = block_table[block_idx];
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
    HVec<V_VEC_SIZE> logits_vec;   // probabilities rounded to fp16, as in the original
#pragma unroll
    for (int j = 0; j < V_VEC_SIZE; j++) logits_vec.h[j] = __float2half_rn(logits[token_idx - start_token_idx + j]);
    const __half* v_ptr = v_cache + physical_block_number * kv_block_stride + kv_head_idx * kv_head_stride;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE) {
        HVec<V_VEC_SIZE> v_vec = load<V_VEC_SIZE, VEC_LOADS>(v_ptr + row_idx * BLOCK_SIZE + physical_block_offset);
        if (nan_guard && block_idx == num_seq_blocks - 1) {   // slots past seq_len may hold NaN
#pragma unroll
          for (int j = 0; j < V_VEC_SIZE; j++)
            if (token_idx + j >= seq_len) v_vec.h[j] = __float2half(0.f);
        }
        const float d = dot8_fp16(logits_vec, v_vec);
        accs[i] += d;
        TR(thread_idx == 41 && i == 0,
           "[LV] thread 41: block_idx %d (physical %lld), tokens %d..%d, row %d: element %lld, "
           "p = (%.4f %.4f ... %.4f), v = (%.4f %.4f ... %.4f), dot = %.6f\n",
           block_idx, (long long)physical_block_number, token_idx, token_idx + V_VEC_SIZE - 1, row_idx,
           (long long)(v_ptr + row_idx * BLOCK_SIZE + physical_block_offset - v_cache),
           __half2float(logits_vec.h[0]), __half2float(logits_vec.h[1]), __half2float(logits_vec.h[7]),
           __half2float(v_vec.h[0]), __half2float(v_vec.h[1]), __half2float(v_vec.h[7]), d);
      }
    }
  }

  // 5. Reduce accs: first the lanes that share a row, then across warps via shared memory.
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    float acc = accs[i];
#pragma unroll
    for (int mask = NUM_V_VECS_PER_ROW / 2; mask >= 1; mask /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    accs[i] = acc;
  }
  TR(lane == 8 || lane == 9, "[LV] thread %d (warp %d): row %d summed over this warp's tokens = %.6f\n",
     thread_idx, warp_idx, lane / NUM_V_VECS_PER_ROW, accs[0]);
  __syncthreads();   // logits are dead; reuse shared memory for the output

  float* out_smem = shared_mem;
#pragma unroll
  for (int i = NUM_WARPS; i > 1; i /= 2) {
    const int mid = i / 2;
    if (warp_idx >= mid && warp_idx < i) {          // upper half writes
      float* dst = &out_smem[(warp_idx - mid) * HEAD_SIZE];
#pragma unroll
      for (int r = 0; r < NUM_ROWS_PER_THREAD; r++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + r * NUM_ROWS_PER_ITER;
        if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) dst[row_idx] = accs[r];
      }
    }
    __syncthreads();
    if (warp_idx < mid) {                           // lower half adds
      const float* src = &out_smem[warp_idx * HEAD_SIZE];
#pragma unroll
      for (int r = 0; r < NUM_ROWS_PER_THREAD; r++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + r * NUM_ROWS_PER_ITER;
        if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) accs[r] += src[row_idx];
      }
    }
    __syncthreads();
  }

  // 6. Warp 0 writes the output row (one value per head position).
  if (warp_idx == 0) {
    __half* out_ptr = out + ((size_t)(seq_idx * num_heads + head_idx) * max_num_partitions + partition_idx) * HEAD_SIZE;
#pragma unroll
    for (int r = 0; r < NUM_ROWS_PER_THREAD; r++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + r * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) out_ptr[row_idx] = __float2half_rn(accs[r]);
    }
    TR(lane == 8, "[out] thread 8 (warp 0) writes out[%d] = %.6f (all warps added)\n", lane / NUM_V_VECS_PER_ROW, accs[0]);
  }
}

// v2 only: merge the partitions of one (head, seq) with their max logits and exp sums.
template <int HEAD_SIZE, int NUM_THREADS, int PARTITION_SIZE>
__global__ void paged_attention_demo_reduce_kernel(__half* __restrict__ out, const float* __restrict__ exp_sums,
                                                   const float* __restrict__ max_logits,
                                                   const __half* __restrict__ tmp_out,
                                                   const int* __restrict__ seq_lens, int max_num_partitions) {
  const int num_heads = gridDim.x, head_idx = blockIdx.x, seq_idx = blockIdx.y;
  const int num_partitions = div_up(seq_lens[seq_idx], PARTITION_SIZE);
  const size_t row = (size_t)seq_idx * num_heads + head_idx;
  __half* out_ptr = out + row * HEAD_SIZE;
  const __half* tmp_ptr = tmp_out + row * max_num_partitions * HEAD_SIZE;
  if (num_partitions == 1) {
    for (int i = threadIdx.x; i < HEAD_SIZE; i += blockDim.x) out_ptr[i] = tmp_ptr[i];
    return;
  }
  constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  const int warp_idx = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
  extern __shared__ float shared_mem[];   // 2 * num_partitions floats
  __shared__ float red_smem[2 * NUM_WARPS];
  float* shared_max_logits = shared_mem;
  float* shared_exp_sums = shared_mem + num_partitions;
  const float* ml = max_logits + row * max_num_partitions;
  const float* es = exp_sums + row * max_num_partitions;

  float max_logit = -FLT_MAX;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    shared_max_logits[i] = ml[i];
    max_logit = fmaxf(max_logit, ml[i]);
  }
  __syncthreads();
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffffu, max_logit, mask));
  if (lane == 0) red_smem[warp_idx] = max_logit;
  __syncthreads();
  max_logit = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffffu, max_logit, mask));
  max_logit = __shfl_sync(0xffffffffu, max_logit, 0);

  float global_exp_sum = 0.f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const float r = es[i] * expf(shared_max_logits[i] - max_logit);   // rescale to the global max
    global_exp_sum += r;
    shared_exp_sums[i] = r;
  }
  __syncthreads();
  global_exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], global_exp_sum);
  const float inv = __fdividef(1.f, global_exp_sum + 1e-6f);
  for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
    float acc = 0.f;
    for (int j = 0; j < num_partitions; j++) acc += __half2float(tmp_ptr[j * HEAD_SIZE + i]) * shared_exp_sums[j] * inv;
    out_ptr[i] = __float2half_rn(acc);
  }
}

// ---------------------------------------------------------------- host side
struct Dev {
  __half *q, *k, *v, *out, *tmp;
  float *es, *ml;
  int *bt, *sl;
};

template <int HEAD_SIZE, int BLOCK_SIZE, bool VEC_LOADS>
void launch(const ex::Example& e, const Dev& d, bool v1, bool nan_guard, Trace tr) {
  constexpr int NUM_THREADS = 128, PARTITION_SIZE = 512, NUM_WARPS = NUM_THREADS / WARP_SIZE;
  const ex::Config& c = e.c;
  const int kv_block_stride = c.num_kv_heads * HEAD_SIZE * BLOCK_SIZE;   // key_cache.stride(0)
  const int kv_head_stride = HEAD_SIZE * BLOCK_SIZE;                     // key_cache.stride(1)
  const int q_stride = c.num_heads * HEAD_SIZE;                          // query.stride(0)
  const int outputs_size = (NUM_WARPS / 2) * HEAD_SIZE * sizeof(float);
  if (v1) {
    const int logits_size = div_up(c.seq_len, BLOCK_SIZE) * BLOCK_SIZE * sizeof(float);
    const int smem = std::max(logits_size, outputs_size);
    auto kern = paged_attention_demo_kernel<HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, 0, VEC_LOADS>;
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<dim3(c.num_heads, c.num_seqs, 1), NUM_THREADS, smem>>>(
        nullptr, nullptr, d.out, d.q, d.k, d.v, c.num_kv_heads, e.scale, d.bt, d.sl, e.max_blocks_per_seq, q_stride,
        kv_block_stride, kv_head_stride, nan_guard, tr);
  } else {
    const int P = div_up(c.seq_len, PARTITION_SIZE);
    const int smem = std::max((int)(PARTITION_SIZE * sizeof(float)), outputs_size);
    paged_attention_demo_kernel<HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE, VEC_LOADS>
        <<<dim3(c.num_heads, c.num_seqs, P), NUM_THREADS, smem>>>(
            d.es, d.ml, d.tmp, d.q, d.k, d.v, c.num_kv_heads, e.scale, d.bt, d.sl, e.max_blocks_per_seq, q_stride,
            kv_block_stride, kv_head_stride, nan_guard, tr);
    paged_attention_demo_reduce_kernel<HEAD_SIZE, NUM_THREADS, PARTITION_SIZE>
        <<<dim3(c.num_heads, c.num_seqs), NUM_THREADS, 2 * P * sizeof(float)>>>(d.out, d.es, d.ml, d.tmp, d.sl, P);
  }
}

using LaunchFn = void (*)(const ex::Example&, const Dev&, bool, bool, Trace);
template <bool VEC>
LaunchFn pick(int head, int block) {
  if (head == 128 && block == 8) return launch<128, 8, VEC>;
  if (head == 128 && block == 16) return launch<128, 16, VEC>;
  if (head == 128 && block == 32) return launch<128, 32, VEC>;
  if (head == 64 && block == 16) return launch<64, 16, VEC>;
  if (head == 256 && block == 16) return launch<256, 16, VEC>;
  return nullptr;
}

int main(int argc, char** argv) {
  if (ex::arg_flag(argc, argv, "--help")) {
    printf("usage: %s [--seq-len 37] [--num-seqs 1] [--block-size 8|16|32] [--head-size 64|128|256]\n"
           "          [--random] [--trace] [--dump] [--v1|--v2] [--scalar-loads] [--no-nan-guard] [--iters N [--cold]]\n"
           "          [--bad-block-id N] [--head 5 (for --trace, --dump)]\n", argv[0]);
    return 0;
  }
  ex::Config c;
  c.seq_len = ex::arg_int(argc, argv, "--seq-len", 37);
  c.num_seqs = ex::arg_int(argc, argv, "--num-seqs", 1);
  c.block_size = ex::arg_int(argc, argv, "--block-size", 16);
  c.head_size = ex::arg_int(argc, argv, "--head-size", 128);
  c.random = ex::arg_flag(argc, argv, "--random");
  const bool scalar = ex::arg_flag(argc, argv, "--scalar-loads");
  const bool guard = !ex::arg_flag(argc, argv, "--no-nan-guard");
  const int iters = ex::arg_int(argc, argv, "--iters", 0);
  const bool cold = ex::arg_flag(argc, argv, "--cold");   // flush L2 before each timed call
  LaunchFn fn = scalar ? pick<false>(c.head_size, c.block_size) : pick<true>(c.head_size, c.block_size);
  if (!fn) { fprintf(stderr, "unsupported head/block size combination\n"); return 2; }
  ex::Example e(c);
  c = e.c;
  const int P = div_up(c.seq_len, 512);
  bool v1 = c.seq_len <= 8192 && (P == 1 || c.num_seqs * c.num_heads > 512);   // vLLM's 2024 heuristic
  if (ex::arg_flag(argc, argv, "--v1")) v1 = true;
  if (ex::arg_flag(argc, argv, "--v2")) v1 = false;
  Trace tr;
  if (ex::arg_flag(argc, argv, "--trace")) tr.head = ex::arg_int(argc, argv, "--head", 5);
  const bool dump = ex::arg_flag(argc, argv, "--dump");   // --trace + all inputs, scores, weights, outputs
  if (dump) { tr.head = ex::arg_int(argc, argv, "--head", 5); tr.dump = 1; }

  const std::vector<float> ref = e.reference();   // before any --bad-block-id
  const int bad = ex::arg_int(argc, argv, "--bad-block-id", -1);
  if (bad >= 0) e.block_tables[2] = bad;              // a broken block table, for compute-sanitizer

  Dev d;
  auto up = [](const void* h, size_t n) { void* p; CUDA_CHECK(cudaMalloc(&p, n)); CUDA_CHECK(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice)); return p; };
  d.q = (__half*)up(e.q.data(), e.q.size() * 2);
  d.k = (__half*)up(e.k_cache.data(), e.k_cache.size() * 2);
  d.v = (__half*)up(e.v_cache.data(), e.v_cache.size() * 2);
  d.bt = (int*)up(e.block_tables.data(), e.block_tables.size() * 4);
  d.sl = (int*)up(e.seq_lens.data(), e.seq_lens.size() * 4);
  CUDA_CHECK(cudaMalloc(&d.out, e.q.size() * 2));
  CUDA_CHECK(cudaMalloc(&d.tmp, e.q.size() * 2 * P));
  CUDA_CHECK(cudaMalloc(&d.es, (size_t)c.num_seqs * c.num_heads * P * 4));
  CUDA_CHECK(cudaMalloc(&d.ml, (size_t)c.num_seqs * c.num_heads * P * 4));

  printf("demo kernel: %s%s, num_seqs=%d num_heads=%d num_kv_heads=%d head_size=%d block_size=%d seq_len=%d, %s data%s\n",
         v1 ? "v1" : "v2 + reduce", scalar ? " (scalar loads)" : "", c.num_seqs, c.num_heads, c.num_kv_heads,
         c.head_size, c.block_size, c.seq_len, c.random ? "random" : "pattern", guard ? "" : ", NaN guard OFF");
  printf("grid (%d, %d, %d), block 128 threads; block_table[0] = [", c.num_heads, c.num_seqs, v1 ? 1 : P);
  for (int i = 0; i < e.max_blocks_per_seq && i < 8; i++) printf(i ? ", %d" : "%d", e.block_tables[i]);
  printf(e.max_blocks_per_seq > 8 ? ", ...]\n" : "]\n");
  if (dump) e.dump_inputs(tr.head);
  fflush(stdout);

  fn(e, d, v1, guard, tr);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  if (!v1 && tr.head >= 0) {   // v2: what each partition left for the reduce kernel (seq 0, head 5)
    std::vector<float> ml(P), es(P);
    std::vector<uint16_t> tmp((size_t)P * c.head_size);
    const size_t row = (size_t)tr.head;   // seq 0
    CUDA_CHECK(cudaMemcpy(ml.data(), d.ml + row * P, P * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(es.data(), d.es + row * P, P * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tmp.data(), d.tmp + row * P * c.head_size, tmp.size() * 2, cudaMemcpyDeviceToHost));
    for (int p = 0; p < P; p++)
      printf("[v2] head %d partition %d (tokens %d..%d): max_logits = %.6f  exp_sums = %.6f  tmp_out[0:4] = %.6f %.6f %.6f %.6f\n",
             tr.head, p, p * 512, std::min(c.seq_len, (p + 1) * 512) - 1, ml[p], es[p], ex::h2f(tmp[p * c.head_size]),
             ex::h2f(tmp[p * c.head_size + 1]), ex::h2f(tmp[p * c.head_size + 2]), ex::h2f(tmp[p * c.head_size + 3]));
  }
  std::vector<uint16_t> got(e.q.size());
  CUDA_CHECK(cudaMemcpy(got.data(), d.out, got.size() * 2, cudaMemcpyDeviceToHost));
  const int h = tr.head >= 0 ? tr.head : 5;
  printf("out[seq 0][head %d][0:8] =", h);
  for (int i = 0; i < 8; i++) printf(" %.6f", ex::h2f(got[(size_t)h * c.head_size + i]));
  printf("\nref[seq 0][head %d][0:8] =", h);
  for (int i = 0; i < 8; i++) printf(" %.6f", ref[(size_t)h * c.head_size + i]);
  if (dump) ex::dump_outputs(got, ref, c.num_heads, c.head_size);
  const float err = ex::max_abs_err(got, ref);
  printf("\nmax |out - ref| over %zu values = %.3g  ->  %s\n", ref.size(), err, err < 2e-2f ? "PASS" : "FAIL");

  if (iters > 0) {
    Trace none;
    const double us = ex::median_us_per_call([&] { fn(e, d, v1, guard, none); }, iters, cold);
    CUDA_CHECK(cudaGetLastError());
    const double bytes = 2.0 * c.num_seqs * c.seq_len * c.num_kv_heads * c.head_size * 2.0;
    printf("time %.2f us per call (median of %d, %s L2); unique K+V bytes %.1f MB -> %.0f GB/s\n", us, iters,
           cold ? "cold" : "warm", bytes / 1e6, bytes / us / 1e3);
  }
  return err < 2e-2f ? 0 : 1;
}
