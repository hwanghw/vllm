// Unfused vs fused attention in plain CUDA: three kernels with S and P in global memory
// (HBM), against one FlashAttention-style kernel that keeps every tile on chip.
//
// Used by 05-flashattention-1-explained.html, "What a fused kernel is, in CUDA" (#fa1-fusion).
// Teaching code: float32, no tensor cores, one thread per query row. It is far slower than
// the real FlashAttention; it shows the structure and the HBM traffic, not the speed.
//
// Build: /usr/local/cuda/bin/nvcc -O2 -arch=sm_120 -o fa1_fused_demo fa1_fused_demo.cu
//        (sm_120 = RTX 50 series; use your GPU's compute capability, e.g. sm_80 for A100)
// Run:   ./fa1_fused_demo
//        A = the page's 4 x 6 example through both versions; B = N 4,096, d 64, 1 and 8
//        heads: max difference, time per version, bytes each must move (counted by hand).
// DRAM bytes as measured (the page quotes these for 8 heads):
//        ncu --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum \
//            --launch-skip 85 --launch-count 4 ./fa1_fused_demo
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// ============ Unfused: three kernels; S and P go to HBM between them ============
// Each kernel handles head blockIdx.z (qk) or blockIdx.y (softmax, pv).

// Kernel 1 (Algorithm 0, line 1): S = scale * Q K^T. One thread per score.
__global__ void qk_kernel(const float* Q, const float* K, float* S,
                          int Nq, int Nk, int d, float scale) {
  int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= Nq || c >= Nk) return;
  Q += (size_t)blockIdx.z * Nq * d; K += (size_t)blockIdx.z * Nk * d;
  S += (size_t)blockIdx.z * Nq * Nk;
  float s = 0.f;
  for (int k = 0; k < d; ++k) s += Q[r * d + k] * K[c * d + k];  // read Q, K
  S[(size_t)r * Nk + c] = scale * s;                              // write S to HBM
}

__device__ float warp_max(float x) {
  for (int o = 16; o > 0; o /= 2) x = fmaxf(x, __shfl_xor_sync(~0u, x, o));
  return x;
}
__device__ float warp_sum(float x) {
  for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(~0u, x, o);
  return x;
}

// Kernel 2 (Algorithm 0, line 2): P = softmax(S), row by row. One warp per row.
__global__ void softmax_kernel(const float* S, float* P, int Nk) {
  const size_t row = (size_t)blockIdx.y * gridDim.x + blockIdx.x;  // (head, query row)
  const float* s = S + row * Nk;                                  // read S from HBM
  float* p = P + row * Nk;
  float m = -INFINITY, l = 0.f;
  for (int c = threadIdx.x; c < Nk; c += 32) m = fmaxf(m, s[c]);   // row max
  m = warp_max(m);
  for (int c = threadIdx.x; c < Nk; c += 32) l += expf(s[c] - m);  // exp, row sum
  l = warp_sum(l);
  for (int c = threadIdx.x; c < Nk; c += 32) p[c] = expf(s[c] - m) / l;  // write P
}

// Kernel 3 (Algorithm 0, line 3): O = P V. One thread per output number.
__global__ void pv_kernel(const float* P, const float* V, float* O,
                          int Nq, int Nk, int dv) {
  int r = blockIdx.x, k = threadIdx.x;
  if (k >= dv) return;
  P += (size_t)blockIdx.y * Nq * Nk; V += (size_t)blockIdx.y * Nk * dv;
  O += (size_t)blockIdx.y * Nq * dv;
  float o = 0.f;
  for (int c = 0; c < Nk; ++c) o += P[(size_t)r * Nk + c] * V[c * dv + k];  // read P
  O[r * dv + k] = o;                                                       // write O
}

// ============ Fused: one kernel; S, P and the running m, l, O stay on chip ============

// One thread block per (Q tile, head); thread r owns query row r of the tile.
// BR = B_r rows per Q tile, BC = B_c keys per K/V tile. d, dv are template parameters
// so the tile arrays have fixed sizes. Comments cite the paper's Algorithm 1 (FA-1).
// Its two loops are swapped here: each block keeps its Q tile and walks all K/V tiles,
// so O_i, l and m stay on chip and O is written once.
template <int BR, int BC, int d, int dv>
__global__ void flash_fwd_kernel(const float* Q, const float* K, const float* V,
                                 float* O, int Nq, int Nk, float scale) {
  __shared__ float Qi[BR][d + 1];    // +1: rows start in different banks
  __shared__ float Kj[BC][d + 1];
  __shared__ float Vj[BC][dv + 1];
  __shared__ float Sij[BR][BC + 1];  // scores of this tile, then P~
  __shared__ float Oi[BR][dv + 1];   // this block's output rows
  const int r = threadIdx.x, row = blockIdx.x * BR + r;  // grid: (Q tile, head)
  Q += (size_t)blockIdx.y * Nq * d;  K += (size_t)blockIdx.y * Nk * d;
  V += (size_t)blockIdx.y * Nk * dv; O += (size_t)blockIdx.y * Nq * dv;

  for (int k = 0; k < d; ++k)                  // line 8: load Q_i, once
    Qi[r][k] = row < Nq ? Q[row * d + k] : 0.f;
  for (int k = 0; k < dv; ++k) Oi[r][k] = 0.f; // line 2: O = 0,
  float m = -INFINITY, l = 0.f;                //   m = -inf, l = 0

  for (int j0 = 0; j0 < Nk; j0 += BC) {        // line 5: for each K/V tile j
    const int bc = min(BC, Nk - j0);
    __syncthreads();                           // all threads done with last tile
    for (int x = r; x < bc * d; x += BR)       // line 6: load K_j, V_j
      Kj[x / d][x % d] = K[(j0 + x / d) * d + x % d];
    for (int x = r; x < bc * dv; x += BR)
      Vj[x / dv][x % dv] = V[(j0 + x / dv) * dv + x % dv];
    __syncthreads();

    float mt = -INFINITY;                      // line 9: S_ij = Q_i K_j^T, my row
    for (int c = 0; c < bc; ++c) {
      float s = 0.f;
      for (int k = 0; k < d; ++k) s += Qi[r][k] * Kj[c][k];
      Sij[r][c] = scale * s;
      mt = fmaxf(mt, Sij[r][c]);               // line 10: m~ = rowmax(S_ij)
    }
    float lt = 0.f;
    for (int c = 0; c < bc; ++c) {             // line 10: P~ = exp(S_ij - m~),
      Sij[r][c] = expf(Sij[r][c] - mt);        //   l~ = rowsum(P~)
      lt += Sij[r][c];
    }
    const float m_new = fmaxf(m, mt);          // line 11: m_new, l_new
    const float a = expf(m - m_new), b = expf(mt - m_new);
    const float l_new = a * l + b * lt;
    for (int k = 0; k < dv; ++k) {             // line 12: O_i = (l a O_i
      float pv = 0.f;                          //   + b P~ V_j) / l_new
      for (int c = 0; c < bc; ++c) pv += Sij[r][c] * Vj[c][k];
      Oi[r][k] = (l * a * Oi[r][k] + b * pv) / l_new;
    }
    m = m_new; l = l_new;                      // line 13: keep m, l (on chip)
  }
  if (row < Nq)                                // write O to HBM, once
    for (int k = 0; k < dv; ++k) O[row * dv + k] = Oi[r][k];
}


// ================================ host ================================
// Shapes: Q is H x Nq x d, K is H x Nk x d, V is H x Nk x dv, S and P are H x Nq x Nk, O is H x Nq x dv.

struct Dev { float *Q, *K, *V, *S, *P, *O1, *O2; };  // O1 = unfused result, O2 = fused result

static float* to_gpu(const std::vector<float>& h) {
  float* p; CK(cudaMalloc(&p, h.size() * 4)); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p;
}
static Dev upload(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                  int H, int Nq, int Nk, int dv) {
  Dev g{to_gpu(q), to_gpu(k), to_gpu(v)};
  CK(cudaMalloc(&g.S, (size_t)H * Nq * Nk * 4)); CK(cudaMalloc(&g.P, (size_t)H * Nq * Nk * 4));
  CK(cudaMalloc(&g.O1, (size_t)H * Nq * dv * 4)); CK(cudaMalloc(&g.O2, (size_t)H * Nq * dv * 4));
  return g;
}
static void release(Dev& g) { for (float* p : {g.Q, g.K, g.V, g.S, g.P, g.O1, g.O2}) CK(cudaFree(p)); }

// The launches. which: bit 0 = qk, 1 = softmax, 2 = pv (to time them one by one).
static void unfused(const Dev& g, int H, int Nq, int Nk, int d, int dv, float scale,
                    int which = 7) {
  dim3 grid_qk((Nk + 15) / 16, (Nq + 15) / 16, H);
  if (which & 1) qk_kernel<<<grid_qk, dim3(16, 16)>>>(g.Q, g.K, g.S, Nq, Nk, d, scale);
  if (which & 2) softmax_kernel<<<dim3(Nq, H), 32>>>(g.S, g.P, Nk);
  if (which & 4) pv_kernel<<<dim3(Nq, H), dv>>>(g.P, g.V, g.O1, Nq, Nk, dv);
}
template <int BR, int BC, int d, int dv>
static void fused(const Dev& g, int H, int Nq, int Nk, float scale) {
  dim3 grid((Nq + BR - 1) / BR, H);  // one block per (Q tile, head)
  flash_fwd_kernel<BR, BC, d, dv><<<grid, BR>>>(g.Q, g.K, g.V, g.O2, Nq, Nk, scale);
}

template <class F>
static float time_ms(F f, int reps) {
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  f(); CK(cudaDeviceSynchronize());                          // warm-up
  CK(cudaEventRecord(t0)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1)); CK(cudaGetLastError());
  float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); return ms / reps;
}

int main() {
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("ENV gpu=\"%s\" cc=%d.%d sms=%d l2=%d MB\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount, prop.l2CacheSize >> 20);

  // ---- A: the page's 4 x 6 example (Q 4x2, K 6x2, V 6x3), one head, no 1/sqrt(d), B_r = 2, B_c = 3 ----
  {
    const int H = 1, Nq = 4, Nk = 6;
    constexpr int d = 2, dv = 3;
    std::vector<float> q = {1, 0, 0, 1, 1, 1, 2, 0};
    std::vector<float> k = {1, 0, 0, 2, 1, 1, 2, 0, 0, 1, 1, 0};
    std::vector<float> v = {1, 0, 2, 0, 2, 0, 1, 1, 1, 3, 0, 0, 0, 1, 1, 2, 0, 1};
    Dev g = upload(q, k, v, H, Nq, Nk, dv);
    unfused(g, H, Nq, Nk, d, dv, 1.f);
    fused<2, 3, d, dv>(g, H, Nq, Nk, 1.f);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<float> s(Nq * Nk), o1(Nq * dv), o2(Nq * dv);
    CK(cudaMemcpy(s.data(), g.S, s.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o1.data(), g.O1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o2.data(), g.O2, o2.size() * 4, cudaMemcpyDeviceToHost));
    printf("A S (unfused, read back from HBM):");
    for (int i = 0; i < Nq; ++i) { printf(" ["); for (int c = 0; c < Nk; ++c) printf(c ? ",%g" : "%g", s[i * Nk + c]); printf("]"); }
    printf("\n");
    for (auto [name, o] : {std::pair{"unfused", &o1}, std::pair{"fused  ", &o2}}) {
      printf("A O %s:", name);
      for (int i = 0; i < Nq; ++i) printf(" [%.3f, %.3f, %.3f]", (*o)[i * 3], (*o)[i * 3 + 1], (*o)[i * 3 + 2]);
      printf("\n");
    }
    release(g);
  }

  // ---- B: N = 4,096, d = 64, H heads, random inputs, scale 1/sqrt(d), B_r = B_c = 32 ----
  for (int H : {1, 8}) {
    const int N = 4096, reps = 10;
    constexpr int d = 64, dv = 64, BR = 32, BC = 32;
    const float scale = 1.f / sqrtf((float)d);
    std::vector<float> q((size_t)H * N * d), k(q.size()), v((size_t)H * N * dv);
    unsigned x = 12345;
    auto rnd = [&] { x = x * 1664525u + 1013904223u; return (x >> 8) * (2.f / 16777216.f) - 1.f; };
    for (auto* a : {&q, &k, &v}) for (float& e : *a) e = rnd();
    Dev g = upload(q, k, v, H, N, N, dv);
    unfused(g, H, N, N, d, dv, scale);
    fused<BR, BC, d, dv>(g, H, N, N, scale);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<float> o1(v.size()), o2(v.size());
    CK(cudaMemcpy(o1.data(), g.O1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o2.data(), g.O2, o2.size() * 4, cudaMemcpyDeviceToHost));
    double diff = 0; for (size_t i = 0; i < o1.size(); ++i) diff = fmax(diff, fabs(o1[i] - o2[i]));
    printf("B H=%d N=%d d=%d fp32: max |O_unfused - O_fused| = %.1e\n", H, N, d, diff);

    float t1 = time_ms([&] { unfused(g, H, N, N, d, dv, scale, 1); }, reps);
    float t2 = time_ms([&] { unfused(g, H, N, N, d, dv, scale, 2); }, reps);
    float t3 = time_ms([&] { unfused(g, H, N, N, d, dv, scale, 4); }, reps);
    float tu = time_ms([&] { unfused(g, H, N, N, d, dv, scale); }, reps);
    float tf = time_ms([&] { fused<BR, BC, d, dv>(g, H, N, N, scale); }, reps);

    // Bytes by hand: what each kernel must read from or write to global memory at least once.
    const double MB = 1e6, x4 = (double)H * N * d * 4, nn = (double)H * N * N * 4;  // all heads' N x d, N x N
    const double b1 = 2 * x4 + nn, b2 = 2 * nn, b3 = nn + 2 * x4, bf = 4 * x4;
    const int tr = N / BR;
    printf("B   unfused: qk %.2f + softmax %.2f + pv %.2f ms; all 3 back to back %.2f ms\n", t1, t2, t3, tu);
    printf("B   unfused bytes: qk %.1f MB (Q, K in; S out) + softmax %.1f MB (S in, P out)"
           " + pv %.1f MB (P, V in; O out) = %.1f MB\n", b1 / MB, b2 / MB, b3 / MB, (b1 + b2 + b3) / MB);
    printf("B   fused:   %.2f ms, 1 launch, %d x %d blocks of %d threads\n", tf, tr, H, BR);
    printf("B   fused bytes: Q, K, V in + O out = %.1f MB (each of the %d Q-tile blocks of a head"
           " reads that head's K and V; the repeats mostly hit the %d MB L2)\n", bf / MB, tr, prop.l2CacheSize >> 20);
    release(g);
  }
  return 0;
}
