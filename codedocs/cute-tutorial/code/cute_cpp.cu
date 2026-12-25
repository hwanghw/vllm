// cute_cpp.cu - page 4 of the CuTe tutorial: the layouts of layouts.py and the simple kernel of gemm.py, in C++ CuTe.
//
// Build:  nvcc -O2 -std=c++17 -arch=sm_120 -I$CUTLASS/include -o cute_cpp cute_cpp.cu     (CUTLASS 4.8.1, header-only)
// Run:    ./cute_cpp
// Apache-2.0.
#include <cstdio>
#include <cuda_runtime.h>
#include <cute/layout.hpp>
#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>

using namespace cute;

void layouts() {
  auto A = make_layout(make_shape(_64{}, _64{}), make_stride(_64{}, _1{}));   // _64{}: a value known to the compiler
  auto P = make_layout(make_shape(4, 6), make_stride(8, 1));                  // plain ints: known only when it runs
  print("P                    "); print(P); print("   P(2,3) = %d   P(9) = %d\n", P(2, 3), P(9));
  print("A                    "); print(A); print("   A(37,20) = %d\n", int(A(37, 20)));
  print("zipped_divide        "); print(zipped_divide(A, make_tile(Layout<_32>{}, Layout<_32>{}))); print("\n");
  print("raked_product        "); print(raked_product(Layout<Shape<_1, _8>, Stride<_0, _1>>{}, Layout<Shape<_4, _2>, Stride<_2, _1>>{})); print("\n");
}

template <class TiledMma, class TiledCopyAB>
__global__ void gemm_simple(half_t const* a, half_t const* b, half_t* c, int M, int N, int K, TiledMma, TiledCopyAB copy_ab) {
  constexpr int BM = 32, BN = 32, BK = 32;
  Tensor mA = make_tensor(make_gmem_ptr(a), make_shape(M, K), make_stride(K, _1{}));
  Tensor mB = make_tensor(make_gmem_ptr(b), make_shape(N, K), make_stride(K, _1{}));
  Tensor mC = make_tensor(make_gmem_ptr(c), make_shape(M, N), make_stride(N, _1{}));

  // 1. My tiles; "_" keeps the k tiles.
  Tensor gA = local_tile(mA, make_shape(Int<BM>{}, Int<BK>{}), make_coord(blockIdx.x, _));
  Tensor gB = local_tile(mB, make_shape(Int<BN>{}, Int<BK>{}), make_coord(blockIdx.y, _));
  Tensor gC = local_tile(mC, make_shape(Int<BM>{}, Int<BN>{}), make_coord(blockIdx.x, blockIdx.y));

  // 2. Shared memory for one tile of each.
  __shared__ alignas(16) half_t memA[BM * BK], memB[BN * BK];
  Tensor sA = make_tensor(make_smem_ptr(memA), make_layout(Shape<Int<BM>, Int<BK>>{}, Stride<Int<BK>, _1>{}));
  Tensor sB = make_tensor(make_smem_ptr(memB), make_layout(Shape<Int<BN>, Int<BK>>{}, Stride<Int<BK>, _1>{}));

  // 3. This thread's share.
  auto thr_copy = copy_ab.get_slice(threadIdx.x);
  Tensor tAgA = thr_copy.partition_S(gA);                                     // one Tensor per line: every one has its own type
  Tensor tAsA = thr_copy.partition_D(sA);
  Tensor tBgB = thr_copy.partition_S(gB);
  Tensor tBsB = thr_copy.partition_D(sB);
  auto thr_mma = TiledMma{}.get_slice(threadIdx.x);
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCgC = thr_mma.partition_C(gC);
  Tensor tCrA = make_fragment_like(tCsA);
  Tensor tCrB = make_fragment_like(tCsB);
  Tensor tCrC = make_fragment_like<float>(tCgC);
  clear(tCrC);
  if (blockIdx.x == 1 && blockIdx.y == 0 && threadIdx.x == 0) {
    print("gA                   "); print(gA.layout()); print("\ntCsA                 "); print(tCsA.layout()); print("\n");
  }

  // 4. Walk along k.
  for (int tile = 0; tile < size<2>(gA); ++tile) {
    copy(copy_ab, tAgA(_, _, _, tile), tAsA);
    copy(copy_ab, tBgB(_, _, _, tile), tBsB);
    __syncthreads();
    copy(tCsA, tCrA);
    copy(tCsB, tCrB);
    gemm(TiledMma{}, tCrA, tCrB, tCrC);
    __syncthreads();
  }

  // 5. fp32 -> fp16, to global memory.
  copy(tCrC, tCgC);
}

int main() {
  layouts();
  const int n = 64;
  static half_t A[n * n], B[n * n], C[n * n];
  for (int m = 0; m < n; m++) for (int k = 0; k < n; k++) { A[m * n + k] = half_t(float((m + k) % 4)); B[m * n + k] = half_t(float((m * k) % 3)); }
  half_t *a, *b, *c;
  cudaMalloc(&a, sizeof A); cudaMalloc(&b, sizeof B); cudaMalloc(&c, sizeof C);
  cudaMemcpy(a, A, sizeof A, cudaMemcpyHostToDevice); cudaMemcpy(b, B, sizeof B, cudaMemcpyHostToDevice);

  TiledCopy copy_ab = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, half_t>{},
                                      Layout<Shape<_32, _4>, Stride<_4, _1>>{},          // threads: 32 rows, 4 per row
                                      Layout<Shape<_1, _8>, Stride<_0, _1>>{});          // values: 8 neighbours in k
  TiledMMA mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{}, Layout<Shape<_2, _2, _1>>{}, Tile<_32, _32, _16>{});
  gemm_simple<<<dim3(n / 32, n / 32), 128>>>(a, b, c, n, n, n, mma, copy_ab);
  cudaMemcpy(C, c, sizeof C, cudaMemcpyDeviceToHost);
  const cudaError_t e = cudaGetLastError();

  float worst = 0;
  for (int m = 0; m < n; m++) for (int j = 0; j < n; j++) {
    float ref = 0; for (int k = 0; k < n; k++) ref += float(A[m * n + k]) * float(B[j * n + k]);
    worst = max(worst, fabsf(ref - float(C[m * n + j])));
  }
  printf("%s: C[37, 5] = %.0f, largest error %.1f\n", cudaGetErrorString(e), float(C[37 * n + 5]), worst);
}
