// SHIM, not part of vLLM: the "current stream" is the default stream.
#pragma once
#include <cuda_runtime.h>
namespace at { namespace cuda {
inline cudaStream_t getCurrentCUDAStream() { return 0; }
}}  // namespace at::cuda
