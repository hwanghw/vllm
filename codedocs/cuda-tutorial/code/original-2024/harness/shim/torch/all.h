// SHIM, not part of vLLM. Just enough of the PyTorch C++ API for the 2024
// attention_kernels.cu host code (launchers) to compile and run without torch.
// A Tensor here is a raw device pointer plus sizes and strides.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace c10 {
template <typename T>
using optional = std::optional<T>;
}
namespace at {
enum class ScalarType { Float, Half, BFloat16, Byte, Int };
inline std::ostream& operator<<(std::ostream& o, ScalarType t) { return o << static_cast<int>(t); }
}  // namespace at

namespace torch {
struct Tensor {
  void* ptr = nullptr;
  std::vector<int64_t> sizes, strides;
  at::ScalarType type = at::ScalarType::Half;
  Tensor() = default;
  // Contiguous tensor over an existing device buffer.
  Tensor(void* p, std::vector<int64_t> s, at::ScalarType t) : ptr(p), sizes(s), type(t) {
    strides.assign(s.size(), 1);
    for (int i = (int)s.size() - 2; i >= 0; i--) strides[i] = strides[i + 1] * s[i + 1];
  }
  int64_t size(int i) const { return sizes[i < 0 ? i + sizes.size() : i]; }
  int64_t stride(int i) const { return strides[i < 0 ? i + strides.size() : i]; }
  void* data_ptr() const { return ptr; }
  template <typename T>
  T* data_ptr() const { return static_cast<T*>(ptr); }
  at::ScalarType dtype() const { return type; }
};
}  // namespace torch

namespace shim {
inline void check_fail(std::ostringstream& s) { std::cerr << "TORCH_CHECK failed: " << s.str() << "\n"; std::exit(1); }
template <typename T, typename... R>
void check_fail(std::ostringstream& s, const T& a, const R&... r) { s << a; check_fail(s, r...); }
}  // namespace shim
#define TORCH_CHECK(cond, ...)                                   \
  do {                                                           \
    if (!(cond)) { std::ostringstream s_; shim::check_fail(s_, ##__VA_ARGS__); } \
  } while (0)
