// grid_dim3.cu - blocks and threads numbered in x, y and z: a small RGB image, one block per 4 x 2 tile.
//
// Build:  nvcc -O2 -lineinfo -std=c++17 -arch=sm_120 -o grid_dim3 grid_dim3.cu
// Run:    ./grid_dim3
// Part of the vLLM CUDA tutorial (codedocs/cuda-tutorial). Apache-2.0.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                              \
  do {                                                                                                \
    cudaError_t e_ = (call);                                                                          \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

constexpr int W = 8, H = 4, CHANNELS = 3;         // 4 rows of 8 pixels; red, green, blue
struct Who { int3 block; int3 thread; int id; };

// ---- Every thread adds 100 to one color of one pixel and signs it.
__global__ void brighten(const int* in, int* out, Who* who) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;  // column
  int y = blockIdx.y * blockDim.y + threadIdx.y;  // row
  int channel = blockIdx.z;                       // 0 red, 1 green, 2 blue
  int i = (channel * H + y) * W + x;              // memory is one long line
  out[i] = in[i] + 100;
  int id = threadIdx.y * blockDim.x + threadIdx.x;   // the thread's number in its block
  who[i] = {{(int)blockIdx.x, (int)blockIdx.y, (int)blockIdx.z}, {(int)threadIdx.x, (int)threadIdx.y, (int)threadIdx.z}, id};
}

int main() {
  constexpr int N = W * H * CHANNELS;
  int in[N], out[N]; Who who[N];
  for (int i = 0; i < N; i++) in[i] = i;
  int *din, *dout; Who* dwho;
  CUDA_CHECK(cudaMalloc(&din, sizeof in)); CUDA_CHECK(cudaMalloc(&dout, sizeof out)); CUDA_CHECK(cudaMalloc(&dwho, sizeof who));
  CUDA_CHECK(cudaMemcpy(din, in, sizeof in, cudaMemcpyHostToDevice));

  dim3 block(4, 2);                               // 4 threads wide, 2 high; z is 1
  dim3 grid(W / block.x, H / block.y, CHANNELS);  // (2, 2, 3) = 12 blocks
  brighten<<<grid, block>>>(din, dout, dwho);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out, dout, sizeof out, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(who, dwho, sizeof who, cudaMemcpyDeviceToHost));

  printf("grid (%u, %u, %u) x block (%u, %u, %u) = %u threads\n", grid.x, grid.y, grid.z, block.x, block.y, block.z,
         grid.x * grid.y * grid.z * block.x * block.y * block.z);
  int wrong = 0;
  for (int i = 0; i < N; i++) wrong += out[i] != in[i] + 100;
  for (int i : {0, 5, 29, 93}) {
    Who w = who[i]; const char* color[] = {"red", "green", "blue"};
    printf("%-4s row %d, col %d: block (%d, %d, %d), thread (%d, %d, %d) = number %d, i = %2d: %2d -> %3d\n",
           color[i / (W * H)], i / W % H, i % W, w.block.x, w.block.y, w.block.z, w.thread.x, w.thread.y, w.thread.z, w.id, i, in[i], out[i]);
  }
  printf("compared with the CPU: %d of %d values wrong -> %s\n", wrong, N, wrong ? "FAIL" : "PASS");
  CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dwho));
  return wrong != 0;
}
