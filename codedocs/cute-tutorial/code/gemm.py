"""gemm.py - page 3 of the CuTe tutorial: a complete matrix multiply, first simple, then pipelined.

Run:  python gemm.py check           the 64 x 64 example, both kernels, checked against torch
      python gemm.py bench [size]    both kernels and torch.matmul on size^3 (default 4096)
(nvidia-cutlass-dsl 4.8.0, torch, one NVIDIA GPU with mma.sync; Apache-2.0)

C[m, n] = sum over k of A[m, k] * B[n, k].  All three matrices are row-major fp16; sums run in fp32.
"""

import sys

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32


class Gemm:
    """One thread block computes one BM x BN tile of C, walking along k in steps of BK."""

    def __init__(self, tile, stages, swizzle=False):
        self.bm, self.bn, self.bk = tile  # multiples of 32, 32, 16
        self.stages = stages  # 1: load, wait, compute. 2 or more: load ahead with cp.async
        self.threads = 128
        self.swizzle = swizzle  # spread each column of a tile over the shared-memory banks (needs BK = 64)

    def alloc(self, rows):
        """Shared memory for `stages` tiles of rows x BK, row by row."""
        ptr = cute.arch.alloc_smem(F16, rows * self.bk * self.stages, alignment=128)
        if self.swizzle:  # on the pointer, in bytes: bits 4-6 of every address ^= bits 7-9
            ptr = cute.recast_ptr(ptr, cute.make_swizzle(3, 4, 3))
        return cute.make_tensor(ptr, cute.make_layout((rows, self.bk, self.stages), stride=(self.bk, 1, rows * self.bk)))

    @cute.jit
    def __call__(self, mA, mB, mC):
        # Global -> shared, 16 bytes per thread and copy. The thread layout keeps a warp on neighbouring addresses.
        copy_op = cute.nvgpu.cpasync.CopyG2SOp() if self.stages > 1 else cute.nvgpu.CopyUniversalOp()
        per_row = self.bk // 8  # 8 fp16 per copy
        copy_ab = cute.make_tiled_copy_tv(
            cute.make_copy_atom(copy_op, F16, num_bits_per_copy=128),
            cute.make_layout((self.threads // per_row, per_row), stride=(per_row, 1)),
            cute.make_layout((1, 8), stride=(0, 1)),
        )
        # Four warps, 2 along m and 2 along n, each issuing 16 x 8 x 16 instructions.
        mma = cute.make_tiled_mma(
            cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(F16, F32, (16, 8, 16))),
            cute.make_layout((2, 2, 1)),
            permutation_mnk=(32, 32, 16),
        )
        grid = cute.ceil_div(mC.shape, (self.bm, self.bn))
        self.kernel(mA, mB, mC, copy_ab, mma).launch(grid=(grid[0], grid[1], 1), block=(self.threads, 1, 1))

    # Helpers get everything as arguments: inside a staged loop the DSL does not allow captured variables.
    @cute.jit
    def load(self, copy_ab, tA, tB, tile, slot):
        (tAgA, tAsA), (tBgB, tBsB) = tA, tB
        cute.copy(copy_ab, tAgA[None, None, None, tile], tAsA[None, None, None, slot])
        cute.copy(copy_ab, tBgB[None, None, None, tile], tBsB[None, None, None, slot])
        if cutlass.const_expr(self.stages > 1):
            cute.arch.cp_async_commit_group()

    @cute.jit
    def multiply(self, mma, tCsA, tCsB, tCrA, tCrB, tCrC, slot):
        cute.autovec_copy(tCsA[None, None, None, slot], tCrA)
        cute.autovec_copy(tCsB[None, None, None, slot], tCrB)
        for k in cutlass.range_constexpr(self.bk // 16):  # one 16-wide step per instruction
            cute.gemm(mma, tCrC, tCrA[None, None, k], tCrB[None, None, k], tCrC)

    @cute.kernel
    def kernel(self, mA, mB, mC, copy_ab, mma):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        S = self.stages

        # 1. My tiles. k stays open: the last mode of gA and gB counts the k tiles.
        gA = cute.local_tile(mA, tiler=(self.bm, self.bk), coord=(bidx, None))
        gB = cute.local_tile(mB, tiler=(self.bn, self.bk), coord=(bidy, None))
        gC = cute.local_tile(mC, tiler=(self.bm, self.bn), coord=(bidx, bidy))

        # 2. Room for S tiles of A and of B in shared memory.
        sA, sB = self.alloc(self.bm), self.alloc(self.bn)

        # 3. This thread's share of every copy and of every MMA.
        thr_copy = copy_ab.get_slice(tidx)
        tAgA, tAsA = thr_copy.partition_S(gA), thr_copy.partition_D(sA)
        tBgB, tBsB = thr_copy.partition_S(gB), thr_copy.partition_D(sB)
        thr_mma = mma.get_slice(tidx)
        tCsA, tCsB, tCgC = thr_mma.partition_A(sA), thr_mma.partition_B(sB), thr_mma.partition_C(gC)
        tCrA = cute.make_fragment_like(tCsA[None, None, None, 0])
        tCrB = cute.make_fragment_like(tCsB[None, None, None, 0])
        tCrC = cute.make_fragment_like(tCgC, F32)
        tCrC.fill(0.0)

        # 4. Walk along k.
        k_tiles = cute.size(gA, mode=[2])
        tA, tB = (tAgA, tAsA), (tBgB, tBsB)
        if cutlass.const_expr(S == 1):
            for tile in cutlass.range(k_tiles):
                self.load(copy_ab, tA, tB, tile, 0)
                cute.arch.sync_threads()  # the whole tile is in shared memory
                self.multiply(mma, tCsA, tCsB, tCrA, tCrB, tCrC, 0)
                cute.arch.sync_threads()  # nobody still reads the old tile
        else:
            for tile in cutlass.range_constexpr(S - 1):  # fill all slots but one
                if tile < k_tiles:
                    self.load(copy_ab, tA, tB, tile, tile)
            for tile in cutlass.range(k_tiles):
                ahead = tile + S - 1
                if ahead < k_tiles:
                    self.load(copy_ab, tA, tB, ahead, ahead % S)
                else:
                    cute.arch.cp_async_commit_group()  # an empty group keeps the count right
                cute.arch.cp_async_wait_group(S - 1)  # everything but the newest S-1 groups has landed
                cute.arch.sync_threads()
                self.multiply(mma, tCsA, tCsB, tCrA, tCrB, tCrC, tile % S)
                cute.arch.sync_threads()

        # 5. fp32 accumulators -> fp16, straight to global memory.
        tCrOut = cute.make_fragment_like(tCgC)
        for i in cutlass.range_constexpr(cute.size(tCrC.shape)):
            tCrOut[i] = tCrC[i].to(F16)
        cute.autovec_copy(tCrOut, tCgC)


def tensors(*ts):
    return [from_dlpack(t, assumed_align=16) for t in ts]


def check():
    m, n, k = torch.arange(64).view(-1, 1), torch.arange(64).view(-1, 1), torch.arange(64).view(1, -1)
    A = ((m + k) % 4).to(torch.float16).cuda()
    B = ((n * k) % 3).to(torch.float16).cuda()
    ref = A.double() @ B.double().T
    for stages in (1, 2):
        C = torch.zeros(64, 64, dtype=torch.float16, device="cuda")
        Gemm((32, 32, 32), stages)(*tensors(A, B, C))
        torch.cuda.synchronize()
        print(f"stages={stages}: C[37, 5] = {C[37, 5].item():.0f} (torch {ref[37, 5].item():.0f}), "
              f"largest error {(C.double() - ref).abs().max().item():.1f}")  # fmt: skip


def bench(size):
    torch.manual_seed(0)
    A = torch.randn(size, size, dtype=torch.float16, device="cuda")
    B = torch.randn(size, size, dtype=torch.float16, device="cuda")
    C = torch.zeros(size, size, dtype=torch.float16, device="cuda")
    ref = torch.matmul(A.float(), B.float().T)

    def time(name, run, check=True):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        ms = []
        for i in range(8):
            start.record()
            run()
            end.record()
            end.synchronize()
            if i:
                ms.append(start.elapsed_time(end))
        t = sorted(ms)[3]
        err = f"  mean error {(C.float() - ref).abs().mean().item():.3f}" if check else ""
        print(f"{name:<42} {t:8.2f} ms  {2 * size**3 / t / 1e9:6.1f} TFLOP/s{err}")

    args = tensors(A, B, C)
    for tile, stages, swizzle in (
        ((32, 32, 32), 1, False),
        ((128, 128, 32), 1, False),
        ((128, 128, 32), 2, False),
        ((128, 128, 64), 1, False),
        ((128, 128, 64), 1, True),
        ((128, 128, 64), 2, True),
    ):
        run = cute.compile(Gemm(tile, stages, swizzle), *args)
        time(f"tile {tile}, {stages} stage(s){', swizzled' if swizzle else ''}", lambda r=run: r(*args))
    time("torch.matmul (cuBLAS)", lambda: torch.matmul(A, B.T, out=C))


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check()
    elif sys.argv[1:2] == ["bench"]:
        bench(int(sys.argv[2]) if len(sys.argv) > 2 else 4096)
    else:
        print(__doc__)
