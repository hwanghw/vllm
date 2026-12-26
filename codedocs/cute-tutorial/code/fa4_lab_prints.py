"""fa4_lab_prints.py - page 8 of the CuTe tutorial. `fa4_lab.py copy` puts this file next to the copied kernel, as lab.py.

The changed lines in the copy call these functions. FA4_LAB, FA4_LAB_HEAD and FA4_LAB_ROW are read once,
before the kernel is compiled. -1 means every head or every row.
"""

import os

import cutlass
import cutlass.cute as cute
from quack import layout_utils

MODE = os.environ.get("FA4_LAB", "")
HEAD = int(os.environ.get("FA4_LAB_HEAD", "5"))
ROW = int(os.environ.get("FA4_LAB_ROW", "36"))


def cells(thr_mma, tile, m_block, acc):
    """This thread's part of a tile: the coordinates (row, column) of its registers, and the registers."""
    where = cute.domain_offset((m_block * tile[0], 0), cute.make_identity_tensor(tile))
    return [layout_utils.reshape_acc_to_mn(x) for x in (thr_mma.partition_C(where), acc)]


@cute.jit
def wanted(head, row):
    return (HEAD < 0 or head == HEAD) and (ROW < 0 or row == ROW)


@cute.jit
def scores(kernel, params, head, m_block, n_block, acc_S: cute.Tensor):
    """After the mask, before the softmax: 4 scores per thread and row."""
    thread = cute.arch.thread_idx()[0]
    c, s = cells(params.thr_mma_qk, (kernel.tile_m, kernel.tile_n), m_block, acc_S)
    first = n_block * kernel.tile_n
    for r in cutlass.range_constexpr(2):
        if wanted(head, c[r, 0][0]):
            cute.printf(
                "tile %d  row %d  thread %3d  S    tokens %d %d %d %d: %.4f %.4f %.4f %.4f",
                n_block, c[r, 0][0], thread, *[first + c[r, j][1] for j in range(4)], *[s[r, j] for j in range(4)],
            )  # fmt: skip


@cute.jit
def row_state(kernel, params, head, m_block, n_block, softmax, factor: cute.Tensor, acc_S: cute.Tensor):
    """After online_softmax: the row's maximum, the repair factor, this thread's part of the row sum."""
    thread = cute.arch.thread_idx()[0]
    c, _ = cells(params.thr_mma_qk, (kernel.tile_m, kernel.tile_n), m_block, acc_S)
    for r in cutlass.range_constexpr(2):
        if wanted(head, c[r, 0][0]):
            cute.printf(
                "tile %d  row %d  thread %3d  max  %.4f  factor %.6f  my part of the sum %.6f",
                n_block, c[r, 0][0], thread, softmax.row_max[r], factor[r], softmax.row_sum[r],
            )  # fmt: skip


@cute.jit
def output(kernel, params, head, m_block, n_block, when: cutlass.Constexpr):
    """After P x V, or after the final division: the first 2 of this thread's 32 numbers of the row."""
    thread = cute.arch.thread_idx()[0]
    c, o = cells(params.thr_mma_pv, (kernel.tile_m, kernel.tile_hdimv), m_block, params.acc_O)
    for r in cutlass.range_constexpr(2):
        if wanted(head, c[r, 0][0]):
            cute.printf(
                when + "  row %d  thread %3d  O    numbers %d %d: %.6f %.6f",
                *([n_block] if "%d" in when else []), c[r, 0][0], thread, c[r, 0][1], c[r, 1][1], o[r, 0], o[r, 1],
            )  # fmt: skip


@cute.jit
def fill_with_nan(sQ: cute.Tensor, sK: cute.Tensor, sV: cute.Tensor, rows_q: cutlass.Constexpr, rows_kv: cutlass.Constexpr):
    """Thread t writes NaN into column t of the three tiles in shared memory (128 columns, 128 threads)."""
    thread = cute.arch.thread_idx()[0]
    nan = cutlass.Float16(float("nan"))
    for r in cutlass.range_constexpr(rows_q):
        sQ[r, thread] = nan
    for r in cutlass.range_constexpr(rows_kv):
        sK[r, thread, 0] = nan
        sV[r, thread, 0] = nan
    cute.arch.barrier()
