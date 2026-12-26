# vLLM's original PagedAttention kernel (2024), runnable

`csrc/` holds, unmodified, the files the kernel needs from vLLM commit
[`7f5edb5900c4010c1daa5bfeb3829974d3f6dff1`](https://github.com/vllm-project/vllm/tree/7f5edb5900c4010c1daa5bfeb3829974d3f6dff1/csrc/attention)
(2024-11-12), the last commit before `attention_kernels.cu` was split into
`attention_kernels.cuh`, `paged_attention_v1.cu` and `paged_attention_v2.cu`
(#10091, commit 812c981fa0). The split files moved to csrc/libtorch_stable/attention in 22a58640b4 (2026-05-29) and were deleted in d715b3aa1e (2026-07-02, #47361).

| File | From |
|---|---|
| `csrc/attention/attention_kernels.cu` | [permalink](https://github.com/vllm-project/vllm/blob/7f5edb5900c4010c1daa5bfeb3829974d3f6dff1/csrc/attention/attention_kernels.cu) |
| `csrc/attention/*.cuh`, `attention_dtypes.h` | same commit, `csrc/attention/` |
| `csrc/cuda_compat.h` | same commit |
| `csrc/quantization/fp8/nvidia/quant_utils.cuh` | same commit |

Copyright the vLLM team and NVIDIA (parts adapted from FasterTransformer);
licensed under the Apache License 2.0 (see the header of each file and
https://github.com/vllm-project/vllm/blob/main/LICENSE).

`harness/` is not from vLLM. It is part of the CUDA tutorial in
`codedocs/cuda-tutorial/`:

- `harness/run_original.cu` `#include`s the kernel file and calls its own host
  functions `paged_attention_v1()` / `paged_attention_v2()` on the tutorial's
  running example, then checks the result against a CPU reference.
- `harness/shim/` stands in for the three PyTorch headers the file includes
  (`torch/all.h`, `ATen/cuda/CUDAContext.h`, `c10/cuda/CUDAGuard.h`): a
  `torch::Tensor` that is a device pointer plus sizes and strides, a no-op
  device guard, and the default stream.
- By default the harness narrows `DISPATCH_BY_KV_CACHE_DTYPE` to fp16 with an
  `"auto"` cache, so only the fp16 kernels compile. Build with
  `-DPA_FULL_DISPATCH` to compile every dtype, as vLLM did.

No compatibility patch was needed for sm_120 (RTX 50xx) with CUDA 13.1.

Build and run from `code/`:

```bash
make run_original && ./run_original                 # running example, v1
./run_original --seq-len 1000                       # 2 partitions -> v2 + reduce
./run_original --dump                               # + all 32 output rows and the CPU reference
./run_original --random --num-seqs 64 --seq-len 2048 --iters 100
./run_original --no-ref --seq-len 8192 --force-v 1 --iters 100 --cold   # time with L2 flushed before each call
./run_original --head-size 96                       # head sizes the 2024 dispatch compiles: 64 80 96 112 120 128 192 256
./run_original --head-size 160                      # -> TORCH_CHECK failed: Unsupported head size: 160
./run_original --help                               # every flag
```
