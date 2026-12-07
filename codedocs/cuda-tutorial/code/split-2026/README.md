# The same kernel as separate v1 / v2 files (2024-11 → 2026-07)

`csrc/libtorch_stable/attention/` holds, unmodified, the last versions of the split
PagedAttention files, taken from vLLM commit
[`258f8de91f99b40a4dfb234e55a09e9493c6ece8`](https://github.com/vllm-project/vllm/tree/258f8de91f99b40a4dfb234e55a09e9493c6ece8/csrc/libtorch_stable/attention),
the parent of [`d715b3aa1e`](https://github.com/vllm-project/vllm/commit/d715b3aa1ea6af3f663eb6d3cd8f5b6bb15770e9)
"Delete PagedAttention (#47361)", 2026-07-02.

| File | Holds |
|---|---|
| `attention_kernels.cuh` | `paged_attention_kernel` (the shared `__device__` body), `paged_attention_v1_kernel`, `paged_attention_v2_kernel`, `paged_attention_v2_reduce_kernel` |
| `paged_attention_v1.cu` | `paged_attention_v1_launcher` and the `paged_attention_v1` entry point |
| `paged_attention_v2.cu` | `paged_attention_v2_launcher` (both launches) and the `paged_attention_v2` entry point |
| `attention_utils.cuh` | `Qk_dot` (unchanged) |

History: split out of `csrc/attention/attention_kernels.cu` by
[`812c981fa0`](https://github.com/vllm-project/vllm/commit/812c981fa0) (#10091,
"to speed up compilation when template instantiation explodes"), moved to
`csrc/libtorch_stable/attention/` by [`22a58640b4`](https://github.com/vllm-project/vllm/commit/22a58640b4) (#43717), deleted by `d715b3aa1e`.

What changed against the 2024 single file (`../original-2024/csrc/attention/attention_kernels.cu`,
commit 7f5edb5900), checked with `diff`:

- The kernel bodies are the same line for line, except that `k_scale` and
  `v_scale` became `const float*` (device tensors) and are read as `*k_scale`,
  `*v_scale` (#11906, dynamic fp8 KV-cache scales), plus a comment typo fix.
- Launchers: `torch::stable::Tensor` instead of `torch::Tensor` (#43717),
  `std::optional` instead of `c10::optional` (#11730), head size 32 added
  (#9387), `if` instead of `switch` on a bool (#10060), ROCm warp-size fixes.
- Same grids, same shared-memory sizes, same `PARTITION_SIZE = 512`, same
  block sizes 8 / 16 / 32.

These files are kept for reading; they need the torch stable ABI headers to
build. The runnable copy is `../original-2024/`.

Copyright the vLLM team and NVIDIA; Apache License 2.0 (see each file's header).
