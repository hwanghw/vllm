"""Run the page's attention sketches on CUDA, then compare with PyTorch's FlashAttention kernel.

Source of the numbers in 03-flash-attention-in-vllm.html, §3 "The same code on an NVIDIA GPU".
Prints one line per check: ENV, A (sketches on GPU), B (example B through SDPA backends),
C (kernel names), D (time and memory as n grows).

Usage: ~/venv-cuda/bin/python cuda_attn.py
"""
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(0)

dev = "cuda"
props = torch.cuda.get_device_properties(0)
print("ENV", json.dumps({
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": props.name, "cc": f"{props.major}.{props.minor}",
    "sms": props.multi_processor_count, "mem_gb": round(props.total_memory / 2**30, 1),
}))


def naive_attention(Q, K, V):
    n, d = Q.shape[-2], Q.shape[-1]
    S = Q @ K.transpose(-2, -1)
    S = S / math.sqrt(d)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=Q.device), 1)
    S = S.masked_fill(mask, float("-inf"))
    P = torch.softmax(S, dim=-1)
    return P @ V


def flash_attention(Q, K, V, Bc=2):
    n, d = Q.shape
    O = torch.empty_like(Q)
    for i in range(n):
        q = Q[i]
        m, l = float("-inf"), 0.0
        acc = torch.zeros(d, device=Q.device)
        for j0 in range(0, i + 1, Bc):
            j1 = min(j0 + Bc, i + 1)
            s = (K[j0:j1] @ q) / math.sqrt(d)
            m_new = max(m, s.max().item())
            alpha = math.exp(m - m_new)
            p = torch.exp(s - m_new)
            l = l * alpha + p.sum().item()
            acc = acc * alpha + p @ V[j0:j1]
            m = m_new
        O[i] = acc / l
    return O


# ── A: example B, same sketches, float32 on CPU and CUDA ──
Qc = torch.tensor([[1., 1.], [1., 3.], [2., 1.]])
Kc = torch.tensor([[2., 2.], [1., 2.], [2., 1.]])
Vc = torch.tensor([[2., 2.], [1., 2.], [3., 0.]])
Q, K, V = Qc.to(dev), Kc.to(dev), Vc.to(dev)
print("A_tensor_device", Q.device)
o_cpu = naive_attention(Qc, Kc, Vc)
o_naive = naive_attention(Q, K, V)
o_flash = flash_attention(Q, K, V)
torch.cuda.synchronize()
print("A", json.dumps({
    "naive_cuda": [[round(x, 4) for x in r] for r in o_naive.cpu().tolist()],
    "flash_cuda": [[round(x, 4) for x in r] for r in o_flash.cpu().tolist()],
    "max_diff_naive_cuda_vs_cpu": (o_naive.cpu() - o_cpu).abs().max().item(),
    "max_diff_flash_cuda_vs_cpu": (o_flash.cpu() - o_cpu).abs().max().item(),
}))

# ── B: example B through PyTorch's real FlashAttention kernel ──
# The kernel wants fp16/bf16, [batch, heads, n, d] and d a multiple of 8.
# Zero-padding d from 2 to 8 does not change any dot product; scale stays 1/sqrt(2).
def pad(x):
    return F.pad(x, (0, 6)).to(torch.float16)[None, None]  # [1, 1, 3, 8]

for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
    try:
        with sdpa_kernel(backend):
            o = F.scaled_dot_product_attention(pad(Q), pad(K), pad(V), is_causal=True, scale=1 / math.sqrt(2))
        torch.cuda.synchronize()
        out = o[0, 0, :, :2].float().cpu()
        print("B", json.dumps({"backend": backend.name, "out": [[round(x, 4) for x in r] for r in out.tolist()],
                               "max_diff_vs_cpu_fp32": (out - o_cpu).abs().max().item()}))
    except RuntimeError as e:
        print("B", json.dumps({"backend": backend.name, "error": str(e).splitlines()[0][:200]}))

# ── C: which GPU kernels run? naive vs SDPA-flash, one head-batch ──
from torch.profiler import ProfilerActivity, profile

H, n, d = 8, 1024, 128
q = torch.randn(1, H, n, d, device=dev, dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
for _ in range(3):
    naive_attention(q, k, v)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()


def kernels(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    return names


kn = kernels(lambda: naive_attention(q, k, v))
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    kf = kernels(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
print("C", json.dumps({"naive": kn, "flash": kf}))

# ── D: time and peak memory as n grows ──
def measure(fn, reps=10):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        fn()  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / reps * 1000
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        return {"ms": round(ms, 3), "extra_mib": round(peak, 1)}
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True}


H = 8
for n in (1024, 2048, 4096, 8192, 16384):
    q = torch.randn(1, H, n, d, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    rn = measure(lambda: naive_attention(q, k, v))

    def fa():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    rf = measure(fa)
    same = None
    if "oom" not in rn:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            same = (naive_attention(q, k, v).float() - fa().float()).abs().max().item()
    print("D", json.dumps({"n": n, "H": H, "d": d, "naive": rn, "flash": rf, "max_abs_diff": same,
                           "nxn_matrix_mib": round(H * n * n * 2 / 2**20, 1)}))
    del q, k, v
    torch.cuda.empty_cache()
