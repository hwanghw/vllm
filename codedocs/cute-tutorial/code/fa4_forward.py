"""fa4_forward.py - pages 5 and 6 of the CuTe tutorial: run FlashAttention-4's kernel on a small example.

Run:  <vllm repo>/.venv/bin/python fa4_forward.py          (a built vLLM, one GPU, about 15 s)

It calls the kernel through its own interface, the function that vLLM's wrapper calls too, and compares
with attention written in five lines of torch. The example is the CUDA tutorial's: 37 tokens, 32 query
heads, 8 KV heads, 128 numbers per vector. We print row 36 (the newest token) of head 5.
"""

import statistics
import sys
import time
import warnings

sys.dont_write_bytecode = True  # leave no __pycache__ in the vLLM folder
warnings.filterwarnings("ignore", message="Argument aux_data")  # a note of the DSL about an unused argument

import torch

from vllm.vllm_flash_attn.cute import interface

TOKENS, HEADS, KV_HEADS, DIM = 37, 32, 8, 128
SCALE = DIM**-0.5


def example():
    """The pattern data of cuda-tutorial/code/running_example.h, as fp16 tensors (tokens, heads, 128)."""
    d, t, g = torch.arange(DIM), torch.arange(TOKENS), torch.arange(KV_HEADS)
    q = torch.where(d % 8 < 4, 0.5, 0.25).expand(TOKENS, HEADS, DIM)
    k = (16 - (t[:, None] - (16 + 4 * g)).abs()).clamp(min=0)[:, :, None].expand(TOKENS, KV_HEADS, DIM) / 32
    v = ((t % 64)[:, None, None] / 32 + d / 256).expand(TOKENS, KV_HEADS, DIM)
    return [x.to(torch.float16).contiguous().cuda() for x in (q, k, v)]


def reference(q, k, v):
    """The same attention in plain torch, in fp64. Every KV head serves four query heads."""
    q, k, v = [x.double().transpose(0, 1) for x in (q, k, v)]  # heads first
    k, v = [x.repeat_interleave(HEADS // KV_HEADS, dim=0) for x in (k, v)]
    causal = torch.ones(TOKENS, TOKENS, device="cuda").tril().bool()
    s = (q @ k.transpose(1, 2) * SCALE).masked_fill(~causal, -torch.inf)
    return (s.softmax(-1) @ v).transpose(0, 1), s.logsumexp(-1)


def attention(q, k, v):
    lengths = torch.tensor([0, TOKENS], dtype=torch.int32, device="cuda")  # one sequence: rows 0 to 36
    out, lse, *_ = interface._flash_attn_fwd(
        q, k, v,
        cu_seqlens_q=lengths, cu_seqlens_k=lengths, max_seqlen_q=TOKENS, max_seqlen_k=TOKENS,
        softmax_scale=SCALE, causal=True, return_lse=True,
        tile_mn=(64, 16),  # 64 query rows and 16 keys at a time; without it the interface takes 128 x 64
        pack_gqa=False,    # one query head per thread block
    )  # fmt: skip
    return out, lse


def main():
    q, k, v = example()
    print(f"q {tuple(q.shape)}  k {tuple(k.shape)}  v {tuple(v.shape)}  {q.dtype}  on {torch.cuda.get_device_name()}")

    start = time.perf_counter()
    out, lse = attention(q, k, v)
    torch.cuda.synchronize()
    print(f"first call: {time.perf_counter() - start:.2f} s, with compiling")

    want, want_lse = reference(q, k, v)
    print("row 36, head 5, fp16 :", *(f"{x:.6f}" for x in out[36, 5, :4].tolist()))
    print("torch reference, fp64:", *(f"{x:.6f}" for x in want[36, 5, :4].tolist()))
    print(f"its log-sum-exp      : {lse[5, 36].item():.6f}, reference {want_lse[5, 36].item():.6f}")

    error, error_lse = (out - want).abs().max().item(), (lse - want_lse).abs().max().item()
    rounding = (want.half() - want).abs().max().item()
    print(f"largest error of all {out.numel():,} outputs: {error:.1e} (storing as fp16 alone: {rounding:.1e})")

    calls = []
    for _ in range(300):
        start = time.perf_counter()
        attention(q, k, v)
        calls.append((time.perf_counter() - start) * 1e6)
        torch.cuda.synchronize()
    calls = calls[20:]
    print(f"later calls return after {min(calls):.0f} / {statistics.median(calls):.0f} / {max(calls):.0f} us "
          f"(min / median / max of {len(calls)})")  # fmt: skip

    ok = error < 1e-3 and error_lse < 1e-5
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
