"""layouts.py - page 1 of the CuTe tutorial: layouts, printed by CuTe itself. Needs no GPU.

Run:  python layouts.py      (nvidia-cutlass-dsl 4.8.0; Apache-2.0)

print() inside a @cute.jit function runs while the function is compiled, so it shows the static layouts.
"""

import cutlass.cute as cute
from cutlass.cute import make_layout


def show(text, value):
    print(f"{text:<58} {cute.pretty_str(value) if not isinstance(value, (int, str)) else value}")


@cute.jit
def by_hand():
    print("--- section 1: a padded 4 x 6 matrix")
    P = make_layout((4, 6), stride=(8, 1))
    show("P", P)
    show("P((2, 3))", P((2, 3)))
    show("P(9)", P(9))
    show("size(P), cosize(P)", f"{cute.size(P)}, {cute.cosize(P)}")
    print("--- section 2: the running example's A, 64 x 64, row by row")
    A = make_layout((64, 64), stride=(64, 1))
    show("A((37, 20))", A((37, 20)))
    T = make_layout((64, 64), stride=(1, 64))
    show("the same coordinate stored column by column", T((37, 20)))


@cute.jit
def algebra():
    A = make_layout((64, 64), stride=(64, 1))
    print("--- section 3: composition and coalesce")
    show("composition(A, 32:64)   every 64th element, 32 times", cute.composition(A, make_layout(32, stride=64)))
    show("composition(A, (8,4):(64,512))", cute.composition(A, make_layout((8, 4), stride=(64, 512))))
    show("coalesce((8,4):(1,8))", cute.coalesce(make_layout((8, 4), stride=(1, 8))))
    show("coalesce((8,4):(4,1))", cute.coalesce(make_layout((8, 4), stride=(4, 1))))
    print("--- section 4: complement and divide")
    B = make_layout(8, stride=2)
    show("complement(8:2, 64)", cute.complement(B, 64))
    show("logical_divide(64:1, 8:2)", cute.logical_divide(make_layout(64), B))
    show("zipped_divide(A, (32, 32))", cute.zipped_divide(A, (32, 32)))
    show("tiled_divide(A, (32, 32))", cute.tiled_divide(A, (32, 32)))
    print("--- section 5: products")
    atom = make_layout((1, 8), stride=(0, 1))
    threads = make_layout((4, 2), stride=(2, 1))
    show("blocked_product((2,2):(1,2), (2,2):(1,2))", cute.blocked_product(make_layout((2, 2)), make_layout((2, 2))))
    show("raked_product((2,2):(1,2), (2,2):(1,2))", cute.raked_product(make_layout((2, 2)), make_layout((2, 2))))
    show("raked_product(values, threads): threads take turns", cute.raked_product(atom, threads))
    show("raked_product(threads, values): 8 neighbours each", cute.raked_product(threads, atom))
    print("--- section 6: how wide can one load be?")
    tv = make_layout((8, 4), stride=(1, 8))
    show("right_inverse((8,4):(1,8))", cute.right_inverse(tv))
    show("max_common_vector(row-major row, itself)", cute.max_common_vector(make_layout(32), make_layout(32)))
    show("max_common_vector(32:1, 32:64)", cute.max_common_vector(make_layout(32), make_layout(32, stride=64)))


@cute.jit
def swizzled():
    print("--- section 7: swizzle")
    atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, make_layout((8, (8, 8)), stride=(8, (1, 64))))
    show("the 8 x 64 atom", atom)
    show("tiled to 32 x 64", cute.tile_to_shape(atom, (32, 64), order=(0, 1)))


def banks():
    """Which of the 32 four-byte banks does a warp hit when it reads one column of a row-major fp16 tile?"""
    print("--- section 7: banks, computed by hand (rows of 64 fp16 = 128 bytes, 8 threads x 16 bytes)")
    for name, swizzle in (("plain", lambda x: x), ("Swizzle<3,3,3>", lambda x: x ^ ((x >> 3) & 0b111000))):
        starts = [swizzle(row * 64) * 2 // 4 % 32 for row in range(8)]
        hits = [0] * 32
        for s in starts:
            for word in range(4):
                hits[s + word] += 1
        print(f"{name:<16} first bank per row: {starts}   most hits on one bank: {max(hits)}")


by_hand()
algebra()
swizzled()
banks()
