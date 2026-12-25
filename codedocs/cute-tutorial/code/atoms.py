"""atoms.py - page 2 of the CuTe tutorial: tensors, tiles, and what one thread gets from a copy and an MMA atom.

Run:  python atoms.py        (nvidia-cutlass-dsl 4.8.0, torch, one NVIDIA GPU with mma.sync; Apache-2.0)

C = A x B^T with A, B, C of shape 64 x 64, cut into 32 x 32 x 32 tiles. We watch thread 41 of block (1, 0).
"""

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32
BM, BN, BK = 32, 32, 32
THREADS = 128


def show(name, value):
    print(f"{name:<34} {cute.pretty_str(value)}")


@cute.kernel
def watch(mA, mB, mC, copy_ab, mma):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    follow = bidx == 1 and bidy == 0 and tidx == 41

    # The tile of A this block works on, and a shared-memory tensor to copy it to.
    gA = cute.local_tile(mA, tiler=(BM, BK), coord=(bidx, None))  # (32, 32, 2 k-tiles)
    gC = cute.local_tile(mC, tiler=(BM, BN), coord=(bidx, bidy))
    sA = cute.make_tensor(cute.arch.alloc_smem(F16, BM * BK, alignment=16), cute.make_layout((BM, BK), stride=(BK, 1)))
    show("mA (whole matrix, global)", mA)
    show("gA (this block's tiles)", gA)
    show("sA (one tile, shared)", sA)

    # What one thread copies: 8 fp16 = 16 bytes.
    thr_copy = copy_ab.get_slice(tidx)
    tAgA = thr_copy.partition_S(gA)
    tAsA = thr_copy.partition_D(sA)
    show("tAgA (this thread's part of gA)", tAgA)
    show("tAsA (this thread's part of sA)", tAsA)
    cute.copy(copy_ab, tAgA[None, None, None, 0], tAsA)
    cute.arch.sync_threads()
    if follow:
        cute.printf("copy: thread 41 moved A[42, 8..15]: {} {} {} ... {}", tAsA[0, 0, 0], tAsA[1, 0, 0], tAsA[2, 0, 0], tAsA[7, 0, 0])

    # What one thread holds for the tensor-core instruction, in registers.
    thr_mma = mma.get_slice(tidx)
    tCsA = thr_mma.partition_A(sA)
    tCgC = thr_mma.partition_C(gC)
    show("tCsA (part of sA for the MMA)", tCsA)
    show("tCgC (part of gC for the MMA)", tCgC)
    tCrA = cute.make_fragment_like(tCsA)
    show("tCrA (the same part, registers)", tCrA)
    cute.autovec_copy(tCsA, tCrA)
    if follow:
        r = tCrA[None, 0, 0]
        cute.printf("mma:  thread 41 holds 8 values of A for the first instruction: {} {} {} {} {} {} {} {}", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])

    # Coordinates instead of data: partition an identity tensor and every register knows where it came from.
    where = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
    if follow:
        c = where[None, 0, 0]
        cute.printf("mma:  its accumulators are C tile cells ({},{}) ({},{}) ({},{}) ({},{})", c[0][0], c[0][1], c[1][0], c[1][1], c[2][0], c[2][1], c[3][0], c[3][1])


@cute.jit
def launch(mA, mB, mC):
    copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F16, num_bits_per_copy=128)
    copy_ab = cute.make_tiled_copy_tv(
        copy_atom,
        cute.make_layout((32, 4), stride=(4, 1)),  # threads: 32 rows, 4 per row, row by row
        cute.make_layout((1, 8), stride=(0, 1)),  # values: 1 row, 8 neighbours in k
    )
    mma_op = cute.nvgpu.warp.MmaF16BF16Op(F16, F32, (16, 8, 16))
    mma = cute.make_tiled_mma(
        cute.make_mma_atom(mma_op),
        cute.make_layout((2, 2, 1)),  # 4 warps: 2 along m, 2 along n
        permutation_mnk=(32, 32, 16),
    )
    print("copy_ab:", copy_ab)
    print("mma:", mma)
    watch(mA, mB, mC, copy_ab, mma).launch(grid=(2, 2, 1), block=(THREADS, 1, 1))


m = torch.arange(64).view(64, 1)
k = torch.arange(64).view(1, 64)
A = ((m % 32) + k / 64).to(torch.float16).cuda()  # A[42, 8] = 10.125: row 42 = tile row 10, column 8 / 64
B = torch.ones(64, 64, dtype=torch.float16, device="cuda")
C = torch.zeros(64, 64, dtype=torch.float16, device="cuda")
# assumed_align is a promise: 16-byte copies are only legal from addresses divisible by 16.
launch(*(from_dlpack(t, assumed_align=16) for t in (A, B, C)))
torch.cuda.synchronize()
