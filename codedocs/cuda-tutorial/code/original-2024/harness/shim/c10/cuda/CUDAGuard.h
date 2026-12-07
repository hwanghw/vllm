// SHIM, not part of vLLM: one GPU, so the device guard does nothing.
#pragma once
namespace torch { struct Tensor; }
namespace at { namespace cuda {
struct OptionalCUDAGuard { template <typename T> explicit OptionalCUDAGuard(const T&) {} };
}}  // namespace at::cuda
inline int device_of(const torch::Tensor&) { return 0; }
