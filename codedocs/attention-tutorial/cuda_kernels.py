"""Print the CUDA kernels SDPA launches: example B padded to d=8, and a [1, 8, 1024, 128] case.

Source of the kernel names in 03-flash-attention-in-vllm.html, §3 "Which GPU kernels run".

Usage: ~/venv-cuda/bin/python cuda_kernels.py
"""
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile


def kernels(fn):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


def pad(rows):
    x = torch.tensor(rows, device="cuda")
    return F.pad(x, (0, 6)).to(torch.float16)[None, None]


Q = pad([[1., 1.], [1., 3.], [2., 1.]])
K = pad([[2., 2.], [1., 2.], [2., 1.]])
V = pad([[2., 2.], [1., 2.], [3., 0.]])
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    print("B_KERNELS", kernels(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True, scale=1 / math.sqrt(2))))

q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    print("C_FLASH", kernels(lambda: F.scaled_dot_product_attention(q, q, q, is_causal=True)))
