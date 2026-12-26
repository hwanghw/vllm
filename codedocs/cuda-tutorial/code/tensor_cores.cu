// tensor_cores.cu - runnable demos for page 03b of the vLLM CUDA tutorial.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -gencode arch=compute_120a,code=sm_120a -o tensor_cores tensor_cores.cu
//         (`mxfp8` needs the "a" on BOTH names: block-scaled MMAs exist only on architecture-specific targets)
// Run:    ./tensor_cores score | speed | fp8 | mxfp8 | which
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                              \
  do {                                                                                                \
    cudaError_t e_ = (call);                                                                          \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

constexpr int kDim = 128;                        // head size
constexpr float kScale = 0.08838834764831845f;   // 1 / sqrt(128)

// The running example: query head 5 against KV head 1, tokens 16..31 (KV block 2).
static float q_val(int d) { return d % 8 < 4 ? 0.5f : 0.25f; }
static float k_val(int t) { return std::max(0.f, 16.f - std::fabs((float)(t - 20))) / 32.f; }

// One tensor-core instruction, issued by a whole warp:
//   C[16, 8] += A[16, 16] x B[16, 8], A and B in fp16, C in fp32.
// a: 8 halves of A, b: 4 halves of B, c: 4 floats of C -- this lane's fragment.
__device__ __forceinline__ void mma_m16n8k16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t two_halves(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

// ---- score: S[16 queries, 16 tokens] = Q[16, 128] x K[16, 128]^T with 8 x 2 MMAs by one warp.
__global__ void score_mma(const half* q, const half* k, float* s, bool trace) {
  const int lane = threadIdx.x, r = lane / 4, i = lane % 4 * 2;               // r: row in 0..7, i: first of two k indices
  for (int n = 0; n < 16; n += 8) {                                           // two 8-token columns
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int d = 0; d < kDim; d += 16) {                                      // eight steps along the head size
      const uint32_t a[4] = {two_halves(q + r * kDim + d + i),     two_halves(q + (r + 8) * kDim + d + i),
                             two_halves(q + r * kDim + d + i + 8), two_halves(q + (r + 8) * kDim + d + i + 8)};
      const uint32_t b[2] = {two_halves(k + (n + r) * kDim + d + i), two_halves(k + (n + r) * kDim + d + i + 8)};
      mma_m16n8k16(c, a, b);
      if (trace && lane == 22 && n == 0 && (d == 0 || d == 112)) printf("lane 22 after d = %3d..%3d: c[0] = %.4f\n", d, d + 15, c[0]);
    }
    s[r * 16 + n + i] = c[0] * kScale;       s[r * 16 + n + i + 1] = c[1] * kScale;
    s[(r + 8) * 16 + n + i] = c[2] * kScale; s[(r + 8) * 16 + n + i + 1] = c[3] * kScale;
  }
}
static void demo_score() {
  std::vector<half> q(16 * kDim), k(16 * kDim);
  for (int r = 0; r < 16; r++)
    for (int d = 0; d < kDim; d++) {
      q[r * kDim + d] = __float2half_rn(q_val(d) * (r + 1) / 6.f);            // row 5 is head 5's query; others are scaled copies
      k[r * kDim + d] = __float2half_rn(k_val(16 + r));
    }
  half *dq, *dk; float* ds;
  CUDA_CHECK(cudaMalloc(&dq, 2 * q.size())); CUDA_CHECK(cudaMalloc(&dk, 2 * k.size())); CUDA_CHECK(cudaMalloc(&ds, 256 * 4));
  CUDA_CHECK(cudaMemcpy(dq, q.data(), 2 * q.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, k.data(), 2 * k.size(), cudaMemcpyHostToDevice));
  score_mma<<<1, 32>>>(dq, dk, ds, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  float s[256], worst = 0.f;
  CUDA_CHECK(cudaMemcpy(s, ds, sizeof s, cudaMemcpyDeviceToHost));
  for (int r = 0; r < 16; r++)
    for (int t = 0; t < 16; t++) {
      double ref = 0;
      for (int d = 0; d < kDim; d++) ref += (double)__half2float(q[r * kDim + d]) * __half2float(k[t * kDim + d]);
      worst = std::max(worst, (float)std::fabs(ref * kScale - s[r * 16 + t]));
    }
  printf("row 5 (head 5), tokens 16..23: ");
  for (int t = 0; t < 8; t++) printf("%.4f ", s[5 * 16 + t]);
  printf("\nS[5][token 20] = %.6f | largest error against the CPU: %.1e\n", s[5 * 16 + 4], worst);
}

// ---- speed: the same 16 x 16 x 128 product over and over, on CUDA cores and on tensor cores.
template <bool kMma>
__global__ void speed(const half* q, const half* k, float* out, int reps) {
  __shared__ half sq[16 * kDim], sk[16 * kDim];
  for (int i = threadIdx.x; i < 16 * kDim; i += blockDim.x) { sq[i] = q[i]; sk[i] = k[i]; }
  __syncthreads();
  const int lane = threadIdx.x % 32, r = lane / 4, i = lane % 4 * 2;
  float sum = 0.f;
  for (int rep = 0; rep < reps; rep++) {
    for (int n = 0; n < 16; n += 8) {
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      for (int d = 0; d < kDim; d += 16) {
        if constexpr (kMma) {
          const uint32_t a[4] = {two_halves(sq + r * kDim + d + i),     two_halves(sq + (r + 8) * kDim + d + i),
                                 two_halves(sq + r * kDim + d + i + 8), two_halves(sq + (r + 8) * kDim + d + i + 8)};
          const uint32_t b[2] = {two_halves(sk + (n + r) * kDim + d + i), two_halves(sk + (n + r) * kDim + d + i + 8)};
          mma_m16n8k16(c, a, b);
        } else {                                                              // each lane: 4 dot products, 2 dims per half2 load
          for (int j = 0; j < 4; j++) {
            const half *pq = sq + (r + (j / 2) * 8) * kDim + d, *pk = sk + (n + i + j % 2) * kDim + d;
            for (int e = 0; e < 16; e += 2) {
              const half2 x = *(const half2*)(pq + e), y = *(const half2*)(pk + e);
              c[j] = fmaf(__low2float(x), __low2float(y), c[j]);
              c[j] = fmaf(__high2float(x), __high2float(y), c[j]);
            }
          }
        }
      }
      sum += c[0] + c[1] + c[2] + c[3];
    }
  }
  atomicAdd(out, sum);
}
static void demo_speed() {
  cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  std::vector<half> one(16 * kDim, __float2half_rn(1.f));
  half* d; float* out;
  CUDA_CHECK(cudaMalloc(&d, 2 * one.size())); CUDA_CHECK(cudaMalloc(&out, 4));
  CUDA_CHECK(cudaMemcpy(d, one.data(), 2 * one.size(), cudaMemcpyHostToDevice));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  const int blocks = p.multiProcessorCount * 4, threads = 256, warps = threads / 32;
  auto run = [&](auto kernel, int reps, const char* name) {
    std::vector<float> ms;
    for (int i = 0; i < 10; i++) {
      cudaEventRecord(a); kernel<<<blocks, threads>>>(d, d, out, reps); cudaEventRecord(b);
      CUDA_CHECK(cudaEventSynchronize(b));
      float t; cudaEventElapsedTime(&t, a, b); if (i) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const double flop = 2.0 * 16 * 16 * kDim * reps * warps * blocks;
    printf("%-22s %8.3f ms for %5d repeats: %7.2f TFLOP/s\n", name, ms[4], reps, flop / ms[4] / 1e9);
  };
  run(speed<false>, 200, "CUDA cores (fmaf)");
  run(speed<true>, 5000, "tensor cores (mma)");
}

// ---- fp8: from a real number to an E4M3 byte and back.
static void demo_fp8() {
  for (float v : {1.f, 2.121320f, 0.3f, 448.f, 1000.f, 0.0009765625f}) {
    __nv_fp8_e4m3 x(v); uint8_t u; memcpy(&u, &x, 1);
    printf("%11.6f -> 0x%02X = sign %d, exponent %2d, mantissa %d -> %.6f\n", v, u, u >> 7, u >> 3 & 15, u & 7, (float)x);
  }
}

// ---- mxfp8: a power-of-two scale per 32 values, multiplied in by the tensor core itself.
//   D[16, 8] = (A[16, 32] * scaleA[16, 1]) x (B[32, 8] * scaleB[1, 8]);  A, B in E4M3, scales in UE8M0.
// The scale of row r of A comes from lane 4 * (r % 8) + r / 8, the scale of column n of B from lane 4 * n
// (selectors {byte 0, thread 0}; PTX ISA, "Block Scaling for mma.sync").
__global__ void mxfp8_mma(const uint8_t* a8, const uint8_t* b8, const uint8_t* sa, const uint8_t* sb, float* out) {
  const int lane = threadIdx.x, r = lane / 4, i = lane % 4 * 4;               // four consecutive bytes per register
  auto w = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
  const uint32_t a0 = w(a8 + r * 32 + i), a1 = w(a8 + (r + 8) * 32 + i), a2 = w(a8 + r * 32 + i + 16), a3 = w(a8 + (r + 8) * 32 + i + 16);
  const uint32_t b0 = w(b8 + r * 32 + i), b1 = w(b8 + r * 32 + i + 16);
  const uint32_t scale_a = sa[r + 8 * (lane % 2)], scale_b = sb[r];
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%12}, %11, {%12,%12};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b), "h"((uint16_t)0));
  const int n = lane % 4 * 2;
  out[r * 8 + n] = c[0];       out[r * 8 + n + 1] = c[1];
  out[(r + 8) * 8 + n] = c[2]; out[(r + 8) * 8 + n + 1] = c[3];
}
static uint8_t to_e4m3(float v) { __nv_fp8_e4m3 x(v); uint8_t u; memcpy(&u, &x, 1); return u; }
static float from_e4m3(uint8_t u) { __nv_fp8_e4m3 x; memcpy(&x, &u, 1); return (float)x; }

// vLLM's rule: the smallest power of two that brings the largest value under 448 (per_token_group_quant.cu).
static float mx_scale(const float* v, int n) {
  float amax = 0.f;
  for (int i = 0; i < n; i++) amax = std::max(amax, std::fabs(v[i]));
  return exp2f(ceilf(log2f(std::max(amax / 448.f, 1e-10f))));
}
static void demo_mxfp8() {
  // A: 16 rows of 32 values whose size differs a lot from row to row (row r is about 4^-r). B: 8 rows (columns of B) of 32.
  std::mt19937 gen(0); std::normal_distribution<float> normal(0.f, 1.f);
  float A[16][32], B[8][32];
  for (int r = 0; r < 16; r++) for (float& v : A[r]) v = normal(gen) * powf(4.f, -r);
  for (auto& row : B) for (float& v : row) v = normal(gen);
  float all = 0.f; for (auto& row : A) for (float v : row) all = std::max(all, std::fabs(v));
  const float one_scale = all / 448.f;                                        // plain FP8: one scale for all of A
  uint8_t a8[16][32], b8[8][32], sa[16], sb[8];
  float err_one[16] = {}, err_mx[16] = {}, size[16] = {};
  for (int r = 0; r < 16; r++) {
    const float s = mx_scale(A[r], 32);
    sa[r] = (uint8_t)(127 + (int)log2f(s));                                   // UE8M0: the byte is the exponent + 127
    for (int i = 0; i < 32; i++) {
      a8[r][i] = to_e4m3(A[r][i] / s);
      size[r] += fabsf(A[r][i]) / 32;
      err_mx[r] += fabsf(from_e4m3(a8[r][i]) * s - A[r][i]) / 32;
      err_one[r] += fabsf(from_e4m3(to_e4m3(A[r][i] / one_scale)) * one_scale - A[r][i]) / 32;
    }
  }
  for (int n = 0; n < 8; n++) {
    const float s = mx_scale(B[n], 32);
    sb[n] = (uint8_t)(127 + (int)log2f(s));
    for (int i = 0; i < 32; i++) b8[n][i] = to_e4m3(B[n][i] / s);
  }
  printf("block r = 0: amax %.6f, amax / 448 = %.6f, scale = 2^%d, UE8M0 byte %d\n", all, all / 448.f, sa[0] - 127, sa[0]);
  printf("  value    / scale      E4M3    x scale\n");
  for (int i = 0; i < 4; i++)
    printf("  %8.5f %10.3f  0x%02X %8.5f\n", A[0][i], A[0][i] / exp2f(sa[0] - 127), a8[0][i], from_e4m3(a8[0][i]) * exp2f(sa[0] - 127));
  printf("mean relative error   one scale   scale per 32\n");
  for (int r : {0, 2, 4, 6, 8, 10}) printf("  row %2d (~4^-%-2d)   %9.1f%%  %9.1f%%\n", r, r, 100 * err_one[r] / size[r], 100 * err_mx[r] / size[r]);

  uint8_t* dev; float* dout;
  CUDA_CHECK(cudaMalloc(&dev, 1024)); CUDA_CHECK(cudaMalloc(&dout, 128 * 4));
  CUDA_CHECK(cudaMemcpy(dev, a8, 512, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(dev + 512, b8, 256, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dev + 768, sa, 16, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(dev + 784, sb, 8, cudaMemcpyHostToDevice));
  mxfp8_mma<<<1, 32>>>(dev, dev + 512, dev + 768, dev + 784, dout);
  float out[16][8]; CUDA_CHECK(cudaMemcpy(out, dout, sizeof out, cudaMemcpyDeviceToHost));
  float worst = 0.f;                                                          // against the same bytes decoded on the CPU
  for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++) {
    float ref = 0.f, mag = 0.f;
    for (int i = 0; i < 32; i++) {
      const float t = from_e4m3(a8[r][i]) * exp2f(sa[r] - 127) * from_e4m3(b8[n][i]) * exp2f(sb[n] - 127);
      ref += t; mag += fabsf(t);
    }
    worst = std::max(worst, fabsf(ref - out[r][n]) / mag);
  }
  float exact0 = 0.f; for (int i = 0; i < 32; i++) exact0 += A[0][i] * B[0][i];
  printf("one block-scaled MMA on the GPU: D[0][0] = %.5f (exact inputs give %.5f)\n", out[0][0], exact0);
  printf("largest relative difference to the same bytes decoded on the CPU: %.1e\n", worst);
}

// ---- which: the architecture this code was compiled for, and the one it runs on.
__global__ void compiled_for(int* out) {
#ifdef __CUDA_ARCH__                             // defined only while compiling for the GPU
  *out = __CUDA_ARCH__;
#endif
}
static void demo_which() {
  cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  cudaFuncAttributes a; CUDA_CHECK(cudaFuncGetAttributes(&a, compiled_for));
  int *d, v; CUDA_CHECK(cudaMalloc(&d, 4));
  compiled_for<<<1, 1>>>(d); CUDA_CHECK(cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost));
  printf("GPU: compute capability %d.%d | binary image: %d | PTX version: %d | __CUDA_ARCH__ in the kernel: %d\n", p.major, p.minor, a.binaryVersion, a.ptxVersion, v);
}

int main(int argc, char** argv) {
  const char* m = argc > 1 ? argv[1] : "";
  if (!strcmp(m, "score")) demo_score();
  else if (!strcmp(m, "speed")) demo_speed();
  else if (!strcmp(m, "fp8")) demo_fp8();
  else if (!strcmp(m, "mxfp8")) demo_mxfp8();
  else if (!strcmp(m, "which")) demo_which();
  else { printf("usage: tensor_cores score | speed | fp8 | mxfp8 | which\n"); return 1; }
  return 0;
}
