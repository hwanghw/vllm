"""fa4_lab.py - page 8 of the CuTe tutorial: print from FlashAttention-4's kernel, break it, measure it.

Run from the vLLM folder, with vLLM's own Python:

  LAB=".venv/bin/python codedocs/cute-tutorial/code/fa4_lab.py"
  $LAB copy  ~/fa4-copy                             copy the kernel to a folder, add our lines to the copy
  $LAB print ~/fa4-copy [--row 36] [--head 5]
  $LAB break ~/fa4-copy nothing|barrier|wait [--tokens 37]
  $LAB nan   ~/fa4-copy [--v-with-if]
  $LAB tiles [--tokens 2048] [--tile 128x64]
  $LAB time  [--tokens 4096]

vLLM's files and its .venv stay as they are. tiles and time use the original kernel.
"""

import argparse
import ctypes
import os
import shutil
import statistics
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ in the vLLM folder
warnings.filterwarnings("ignore", message="Argument aux_data")  # a note of the DSL about an unused argument

import torch

import vllm.vllm_flash_attn as package

# Our changes to flash_fwd.py: (a piece of the original, which must occur exactly once, and its replacement).
SYNC = "            sync()\n            load_K_next()\n        if const_expr(mask_fn"
MASK = "            mask_fn(acc_S, n_block=n_block)\n"
SOFTMAX = "        row_scale = softmax.online_softmax(acc_S, is_first=is_first_n_block, check_inf=check_inf)\n"
PV_END = "            # hook_fn=load_K_next,\n        )\n"
DIVIDE = "            softmax.rescale_O(acc_O, row_scale)\n"
IMPORT = "from vllm.vllm_flash_attn.cute.utils import AuxData\n"
RESET = "            softmax.reset()\n"
COPY_V = """                    cute.copy(
                        gmem_tiled_copy,
                        tVgV[None, n, None, block],
                        tVsV[
                            None, n, None, smem_pipe_write if const_expr(self.num_stages > 1) else 0
                        ],
                        pred=predicate,
                    )
"""
CHANGES = [
    (IMPORT, IMPORT + "from vllm.vllm_flash_attn.cute import lab\n"),
    (MASK, MASK + """        if const_expr(lab.MODE == "print"):
            lab.scores(self, mma_params, head_idx, m_block, n_block, acc_S)
"""),
    (SOFTMAX, SOFTMAX + """        if const_expr(lab.MODE == "print"):
            lab.row_state(self, mma_params, head_idx, m_block, n_block, softmax, row_scale, acc_S)
"""),
    (PV_END, PV_END + """        if const_expr(lab.MODE == "print"):
            lab.output(self, mma_params, head_idx, m_block, n_block, "tile %d")
"""),
    (DIVIDE, DIVIDE + """            if const_expr(lab.MODE == "print"):
                lab.output(self, mma_params, num_head, m_block, 0, "end   ")
"""),
    (SYNC, """            if const_expr(lab.MODE == "no barrier"):
                cute.arch.cp_async_wait_group(0)
            elif const_expr(lab.MODE == "no wait"):
                cute.arch.barrier()
            else:
                sync()
            load_K_next()
        if const_expr(mask_fn"""),
    (RESET, RESET + """            if const_expr(lab.MODE in ("nan", "nan, V with if")):
                lab.fill_with_nan(sQ, sK, sV, self.tile_m, self.tile_n)
"""),
    (COPY_V, """                    if const_expr(lab.MODE == "nan, V with if" and need_predicates):
                        if predicate_n:
                            cute.copy(gmem_tiled_copy, tVgV[None, n, None, block], tVsV[None, n, None, 0])
                    else:
""" + "".join("    " + line for line in COPY_V.splitlines(True))),
]  # fmt: skip


def make_copy(folder):
    original = Path(package.__file__).parent / "cute"
    target = folder / "cute"
    if target.exists():
        sys.exit(f"{target} exists already. Delete it, or choose another folder.")
    shutil.copytree(original, target, ignore=shutil.ignore_patterns("__pycache__"))
    text = (target / "flash_fwd.py").read_text()
    for old, new in CHANGES:
        if text.count(old) != 1:
            sys.exit(f"The kernel has changed. This piece occurs {text.count(old)} times, not once:\n{old}")
        text = text.replace(old, new)
    (target / "flash_fwd.py").write_text(text)
    shutil.copy(Path(__file__).parent / "fa4_lab_prints.py", target / "lab.py")
    print(f"copied {original}\n    to {target}\nchanged flash_fwd.py in {len(CHANGES)} places, added lab.py")


def use_copy(folder, mode, head=5, row=36):
    """From now on, `import vllm.vllm_flash_attn.cute` finds the copy first."""
    if not (folder / "cute" / "lab.py").exists():
        sys.exit(f"No copy in {folder}. First: fa4_lab.py copy {folder}")
    os.environ.update(FA4_LAB=mode, FA4_LAB_HEAD=str(head), FA4_LAB_ROW=str(row))
    package.__path__.insert(0, str(folder))


def random_text(tokens):
    torch.manual_seed(0)
    return [torch.randn(tokens, heads, 128, device="cuda").half() for heads in (32, 8, 8)]


def prepare(q, k, v, tile=(64, 16), causal=True):
    """Everything that Python must send to the GPU first. Returns the call itself, so that we can time it alone."""
    from vllm.vllm_flash_attn.cute import interface  # the copy, if use_copy() ran before

    q_lens, k_lens = [torch.tensor([0, len(x)], dtype=torch.int32, device="cuda") for x in (q, k)]

    def call():
        out, lse, *_ = interface._flash_attn_fwd(
            q, k, v, cu_seqlens_q=q_lens, cu_seqlens_k=k_lens, max_seqlen_q=len(q), max_seqlen_k=len(k),
            softmax_scale=128**-0.5, causal=causal, return_lse=True, tile_mn=tile, pack_gqa=False,
        )  # fmt: skip
        return out, lse

    return call


def reference(q, k, v):
    """Causal attention in plain torch, fp64, one KV head at a time to save memory."""
    causal = torch.ones(len(q), len(k), device="cuda").tril().bool()
    outs, lses = [], []
    for g in range(8):
        qq, kk, vv = [x.double().transpose(0, 1) for x in (q[:, 4 * g : 4 * g + 4], k[:, g : g + 1], v[:, g : g + 1])]
        s = (qq @ kk.transpose(1, 2) * 128**-0.5).masked_fill(~causal, -torch.inf)
        outs.append((s.softmax(-1) @ vv).float())
        lses.append(s.logsumexp(-1).float())
    return torch.cat(outs).transpose(0, 1), torch.cat(lses)


def verdict(out, lse, want, want_lse):
    error, error_lse = (out.float() - want).abs(), (lse - want_lse).abs().max().item()
    wrong = ~(error < 0.01)  # NaN counts as wrong
    return (f"largest error O {error.max().item():.1e}, LSE {error_lse:.1e}; wrong numbers in O: "
            f"{wrong.sum().item():,} of {out.numel():,}, NaN {out.isnan().sum().item():,}")  # fmt: skip


def flush():
    """Wait for the GPU, and write out what cute.printf printed before Python prints more."""
    torch.cuda.synchronize()
    ctypes.CDLL(None).fflush(None)


def gpu_time(call, runs=120, warm_up=20):
    """Microseconds on the GPU: (min, median, max). A big matmul before each call keeps the queue filled."""
    x, times = torch.randn(3000, 3000, device="cuda"), []
    for _ in range(runs):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        x @ x
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    times = times[warm_up:]
    return min(times), statistics.median(times), max(times)


def cmd_print(a):
    use_copy(a.folder, "print", a.head, a.row)
    from fa4_forward import example

    q, k, v = example()
    sys.stdout.flush()
    out, lse = prepare(q, k, v)()
    flush()
    print("check:", verdict(out, lse, *reference(q, k, v)))


def cmd_break(a):
    use_copy(a.folder, {"nothing": "", "barrier": "no barrier", "wait": "no wait"}[a.what])
    data = random_text(a.tokens)
    want, call = reference(*data), prepare(*data)
    for i in range(1, 4):
        print(f"{a.what} removed, {a.tokens} tokens, call {i}:", verdict(*call(), *want))


def cmd_nan(a):
    use_copy(a.folder, "nan, V with if" if a.v_with_if else "nan")
    from fa4_forward import example

    data = example()
    out, lse = prepare(*data)()
    print(verdict(out, lse, *reference(*data)))
    print("row 36, head 5:", *(f"{x:.6f}" for x in out[36, 5, :4].tolist()))


TILES = [(64, 16), (64, 32), (64, 64), (128, 16), (128, 32), (128, 64), (128, 128)]


def cmd_tiles(a):
    import cutlass

    from vllm.vllm_flash_attn.cute.flash_fwd_sm120 import FlashAttentionForwardSm120

    data = random_text(a.tokens)
    want = reference(*data)
    print(f"{a.tokens} tokens, random data. GPU time in us: min / median / max of 100 calls")
    for rows, keys in [a.tile] if a.tile else TILES:
        # The interface doesn't ask the class whether the tile is legal, so we do.
        if not FlashAttentionForwardSm120.can_implement(cutlass.Float16, 128, 128, rows, keys, 1, 128, True):
            print(f"{rows:3} x {keys:3}  can_implement says no, so we don't launch it")
            continue
        call = prepare(*data, (rows, keys))
        out, lse = call()
        low, mid, high = gpu_time(call)
        error, error_lse = [(x - y).abs().max().item() for x, y in ((out.float(), want[0]), (lse, want[1]))]
        print(f"{rows:3} x {keys:3}  shared memory {(rows + 2 * keys) * 128 * 2:6,} B  "
              f"time {low:7.1f} / {mid:7.1f} / {high:7.1f}  error O {error:.1e}, LSE {error_lse:.1e}")  # fmt: skip


def cmd_time(a):
    print("tile 64 x 16. GPU time in us: min / median / max of 100 calls")
    for tokens in [a.tokens] if a.tokens else (37, 512, 2048, 8192):
        q, k, v = random_text(tokens)
        for name, qq, causal in ("prefill", q, True), ("decode ", q[-1:].contiguous(), False):
            call = prepare(qq, k, v, causal=causal)
            start = time.perf_counter()
            call()
            torch.cuda.synchronize()
            first = (time.perf_counter() - start) * 1000
            low, mid, high = gpu_time(call)
            print(f"{tokens:5} keys  {name} {len(qq):5} queries  first call {first:6.1f} ms  "
                  f"later {low:8.1f} / {mid:8.1f} / {high:8.1f}")  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("copy", "print", "break", "nan", "tiles", "time"):
        s = sub.add_parser(name)
        if name in ("copy", "print", "break", "nan"):
            s.add_argument("folder", type=lambda x: Path(x).expanduser().resolve())
        if name == "print":
            s.add_argument("--row", type=int, default=36)
            s.add_argument("--head", type=int, default=5)
        if name == "break":
            s.add_argument("what", choices=("nothing", "barrier", "wait"))
        if name in ("break", "tiles", "time"):
            s.add_argument("--tokens", type=int, default={"break": 37, "tiles": 2048}.get(name))
        if name == "nan":
            s.add_argument("--v-with-if", action="store_true")
        if name == "tiles":
            s.add_argument("--tile", metavar="ROWSxKEYS", type=lambda x: tuple(map(int, x.split("x"))))
    a = p.parse_args()
    if a.cmd == "copy":
        make_copy(a.folder)
    else:
        globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
