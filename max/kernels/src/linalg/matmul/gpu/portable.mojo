# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Defines a tiled matmul with one source for every GPU.

The kernel uses no vendor instruction and has no branch on the target. Each
block computes a `BM` x `BN` tile of C. It walks K in steps of `BK`, and each
step has three phases:

- `stage_tile` copies a tile of A and a tile of B from global memory to
  shared memory. It pads the part of a tile that is past the end of an
  operand with zeros.
- `accumulate` adds the product of the two shared tiles into the `TM` x `TN`
  accumulators each thread owns.
- `store_tile` writes a thread's accumulators to C after the last step.

The phases are built from the layers every kernel can share:

- `TileTensor` and its `TensorEngine` read and write the global operands, so
  an operand can have any dtype and storage, and any affine layout whose
  elements along a row are adjacent.
- `layout.atoms` names each instruction: `PointerLoad`, `PointerStore` and
  `Fma`.
- `layout.tileops` plans how those atoms move a shared tile to and from a
  thread's registers. The plan picks a vector access when the two layouts
  allow one and scalar accesses when they do not, such as for a tile that is
  stored transposed.
- `max.gpu` supplies the thread and block indices and the barrier.

A phase takes its thread index as an argument and reads no GPU state, so the
same phases also run on a CPU, where a test can step them one thread at a
time.

This kernel is a baseline. It is correct for every shape and dtype, but it
does not use a matrix unit, so a kernel that does is several times faster.
A row of a global operand can start at any element, so by default a global
access claims only the alignment of one element, and a backend can split a
vector access into scalar ones. When the host finds that every row of every
operand starts at a multiple of the vector size, it launches the `aligned`
instantiation instead, whose vector accesses claim the alignment of the whole
vector.
"""

from std.math import ceildiv, max, min
from std.math.uutils import udivmod
from std.sys import align_of, size_of
from std.utils import StaticTuple
from std.utils.numerics import get_accum_type

from layout import (
    ImmTileTensor,
    MutTileTensor,
    TensorEngine,
    TensorLayout,
    TileTensor,
    col_major,
    coord,
    row_major,
    stack_allocation,
)
from layout.atoms.fma import Fma
from layout.atoms.pointer import PointerLoad, PointerStore
from layout.tensor_engine import TileIO
from layout.tileops import (
    can_tiled_load,
    can_tiled_store,
    tiled_load,
    tiled_store,
)
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_idx,
    grid_dim,
    thread_idx,
)
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.sync import barrier

from ...utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    GemmShape,
    no_compute_fn,
    no_epilogue_fn,
)


# TODO(HWABS-563): Let `tiled_load` and `tiled_store` pick the widest atom that
# plans, and delete `_load_tile` and `_store_tile`.
@always_inline
def _load_tile[
    dt: DType
](regs: MutTileTensor[dt, ...], src: TileTensor[dt, ...]):
    """Loads a shared tile into a thread's registers with the widest access
    the two layouts allow."""
    comptime Wide = PointerLoad[dt, type_of(regs).LayoutType.static_product]
    comptime if can_tiled_load[
        Wide,
        type_of(regs).LayoutType,
        type_of(src).LayoutType,
        type_of(src).Engine,
    ]():
        tiled_load(Wide(), regs, src.as_imm())
    else:
        tiled_load(PointerLoad[dt, 1](), regs, src.as_imm())


@always_inline
def _store_tile[
    dt: DType
](dst: MutTileTensor[dt, ...], regs: TileTensor[dt, ...]):
    """Stores a thread's registers into a shared tile with the widest access
    the two layouts allow."""
    comptime Wide = PointerStore[dt, type_of(regs).LayoutType.static_product]
    comptime if can_tiled_store[
        Wide,
        type_of(dst).LayoutType,
        type_of(dst).Engine,
        type_of(regs).LayoutType,
    ]():
        tiled_store(Wide(), dst, regs.as_imm())
    else:
        tiled_store(PointerStore[dt, 1](), dst, regs.as_imm())


# TODO(HWABS-561): Move the bounds check and the zero fill into a predicated
# TileOp.
@always_inline
def _load_strip[
    VW: Int, aligned: Bool
](src: TileTensor, row: Int, col: Int, rows: Int, cols: Int) -> SIMD[
    src.dtype, VW
]:
    """Returns `VW` adjacent elements of a row of a global operand, with a
    zero for each element past the operand's end."""
    comptime dt = src.dtype
    comptime align = align_of[Scalar[dt]]()
    comptime vector_align = VW * size_of[Scalar[dt]]() if aligned else align
    if row < rows and col + VW <= cols:
        return src.load[width=VW, alignment=vector_align]((row, col))
    var value = SIMD[dt, VW](0)
    if row < rows:
        comptime for i in range(VW):
            if col + i < cols:
                value[i] = src.load[width=1, alignment=align]((row, col + i))[0]
    return value


# TODO(HWABS-560): Stage the tile with `copy` when a `TransferAtom` runs on
# every GPU.
@always_inline
def stage_tile[
    dt: DType,
    //,
    *,
    VW: Int,
    threads: Int,
    swap: Bool = False,
    aligned: Bool = False,
](
    smem: MutTileTensor[dt, ...],
    src: ImmTileTensor[dt, ...],
    row0: Int,
    col0: Int,
    rows: Int,
    cols: Int,
    thread: Int,
):
    """Copies one thread's part of a global tile into a shared tile.

    The tile is cut into strips of `VW` adjacent elements of a global row.
    Thread `t` moves strips `t`, `t + threads`, and so on, so adjacent
    threads read adjacent memory. An element past the end of `src` is stored
    as zero.

    Parameters:
        dt: The element type of both tiles (inferred).
        VW: The elements one global access moves, a power of two.
        threads: The threads that stage the tile together.
        swap: Whether the shared tile holds the transpose of the global tile:
            shared element `(i, j)` is global element `(row0 + j, col0 + i)`.
        aligned: Whether each row of `src` starts at a multiple of
            `VW * size_of[dt]()` bytes, so a load of `VW` elements may claim
            that alignment. `col0` must then be a multiple of `VW`.

    Args:
        smem: The shared tile, with a static rank-2 layout.
        src: The global operand, rank 2 with unit column stride.
        row0: The global row of the tile's first element.
        col0: The global column of the tile's first element.
        rows: The rows of `src`.
        cols: The columns of `src`.
        thread: This thread's index, in `[0, threads)`.
    """
    comptime tile_rows = smem.static_shape[1 if swap else 0]
    comptime tile_cols = smem.static_shape[0 if swap else 1]
    comptime assert (
        VW.is_power_of_two() and tile_cols % VW == 0
    ), "stage_tile: VW is a power of two that divides the tile"
    comptime strips_per_row = tile_cols // VW
    comptime strips = tile_rows * strips_per_row
    comptime reg_align = VW * size_of[Scalar[dt]]()

    comptime for j in range(ceildiv(strips, threads)):
        var s = thread + j * threads
        if s < strips:
            var r, c = udivmod(s, strips_per_row)
            var value = _load_strip[VW, aligned](
                src, row0 + r, col0 + c * VW, rows, cols
            )
            comptime if swap:
                var regs = stack_allocation[dtype=dt, alignment=reg_align](
                    row_major[VW, 1]()
                )
                regs.store[width=VW, alignment=reg_align](coord[0, 0], value)
                _store_tile(smem.tile[VW, 1](c, r), regs)
            else:
                var regs = stack_allocation[dtype=dt, alignment=reg_align](
                    row_major[1, VW]()
                )
                regs.store[width=VW, alignment=reg_align](coord[0, 0], value)
                _store_tile(smem.tile[1, VW](r, c), regs)


@always_inline
def accumulate(
    acc: MutTileTensor[...],
    a_smem: TileTensor,
    b_smem: TileTensor,
    thread_row: Int,
    thread_col: Int,
):
    """Adds the product of the staged tiles into one thread's accumulators.

    Args:
        acc: This thread's `TM` x `TN` accumulators.
        a_smem: The staged `BM` x `BK` tile of A.
        b_smem: The staged `BK` x `BN` tile of B.
        thread_row: This thread's row among the `BM / TM` rows of threads.
        thread_col: This thread's column among the `BN / TN` columns of
            threads.
    """
    comptime TM = acc.static_shape[0]
    comptime TN = acc.static_shape[1]
    comptime BK = a_smem.static_shape[1]
    comptime assert b_smem.static_shape[0] == BK, "accumulate: BK"
    comptime a_dt = a_smem.dtype
    comptime b_dt = b_smem.dtype

    var a_reg = stack_allocation[
        dtype=a_dt, alignment=TM * size_of[Scalar[a_dt]]()
    ](row_major[TM, 1]())
    var b_reg = stack_allocation[
        dtype=b_dt, alignment=TN * size_of[Scalar[b_dt]]()
    ](row_major[1, TN]())
    # TODO(HWABS-562): Issue `Fma` through a `tiled_mma` TileOp that plans from
    # the atom's operand maps.
    comptime for kk in range(BK):
        _load_tile(a_reg, a_smem.tile[TM, 1](thread_row, kk))
        _load_tile(b_reg, b_smem.tile[1, TN](kk, thread_col))
        comptime for i in range(TM):
            Fma[a_dt, b_dt, acc.dtype, TN]()(
                acc.tile[1, TN](i, 0),
                a_reg.tile[1, 1](i, 0).as_imm(),
                b_reg.as_imm(),
            )


@always_inline
def store_tile[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    aligned: Bool = False,
](
    c: MutTileTensor[...],
    acc: TileTensor,
    row0: Int,
    col0: Int,
    rows: Int,
    cols: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    """Writes one thread's accumulators to the output.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        has_epilogue_fn: Whether `epilogue_fn` stores the output.
        has_compute_fn: Whether `compute_fn` maps the output before it is
            stored.
        aligned: Whether each row of `c` starts at a multiple of
            `TN * size_of[c.dtype]()` bytes, so a store of `TN` elements may
            claim that alignment. `col0` must then be a multiple of `TN`.

    Args:
        c: The global output, rank 2 with unit column stride.
        acc: This thread's `TM` x `TN` accumulators.
        row0: The output row of the first accumulator.
        col0: The output column of the first accumulator.
        rows: The rows of `c`.
        cols: The columns of `c`.
        epilogue_fn: Stores each output index and chunk.
        compute_fn: Maps each output index and chunk to the value to store.
    """
    comptime TM = acc.static_shape[0]
    comptime TN = acc.static_shape[1]
    comptime c_type = c.dtype
    comptime acc_align = align_of[Scalar[acc.dtype]]()

    @always_inline
    def emit[width: Int](row: Int, col: Int, value: SIMD[c_type, width]) {imm}:
        comptime if has_epilogue_fn:
            epilogue_fn[alignment=1]((row, col), value)
        else:
            var out = value
            comptime if has_compute_fn:
                out = compute_fn[alignment=1]((row, col), out)
            comptime align = width * size_of[
                Scalar[c_type]
            ]() if aligned else align_of[Scalar[c_type]]()
            c.store[width=width, alignment=align]((row, col), out)

    comptime for i in range(TM):
        var row = row0 + i
        if row < rows:
            var value = acc.load[width=TN, alignment=acc_align](
                coord[i, 0]
            ).cast[c_type]()
            if col0 + TN <= cols:
                emit[TN](row, col0, value)
            else:
                # TODO(HWABS-561): Store the ragged edge with a predicated
                # TileOp.
                comptime for j in range(TN):
                    if col0 + j < cols:
                        emit[1](row, col0 + j, SIMD[c_type, 1](value[j]))


@always_inline
def _portable_gemm_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    transpose_b: Bool,
    aligned: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    s_type: DType,
](
    c: MutTileTensor[...],
    a: ImmTileTensor[...],
    b: ImmTileTensor[...],
    m: Int,
    n: Int,
    k: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    comptime threads = (BM // TM) * (BN // TN)
    comptime a_bytes = size_of[Scalar[a.dtype]]()
    comptime b_bytes = size_of[Scalar[b.dtype]]()

    var a_smem = stack_allocation[
        dtype=a.dtype, address_space=.shared, alignment=max(TM, VW) * a_bytes
    ](col_major[BM, BK]())
    var b_smem = stack_allocation[
        dtype=b.dtype, address_space=.shared, alignment=max(TN, VW) * b_bytes
    ](row_major[BK, BN]())
    var acc = stack_allocation[
        dtype=s_type, alignment=TN * size_of[Scalar[s_type]]()
    ](row_major[TM, TN]())

    var thread = thread_idx.x
    var thread_row, thread_col = udivmod(thread, BN // TN)
    var tiles_m = ceildiv(m, BM)
    var tiles = tiles_m * ceildiv(n, BN)
    # M varies fastest, so the blocks that run at the same time share a tile
    # of B.
    var tile = block_idx.x
    while tile < tiles:
        var tile_n, tile_m = udivmod(tile, tiles_m)
        var row0 = tile_m * BM
        var col0 = tile_n * BN
        _ = acc.fill(0)

        var k0 = 0
        while k0 < k:
            stage_tile[VW=VW, threads=threads, aligned=aligned](
                a_smem, a, row0, k0, m, k, thread
            )
            comptime if transpose_b:
                stage_tile[VW=VW, threads=threads, swap=True, aligned=aligned](
                    b_smem, b, col0, k0, n, k, thread
                )
            else:
                stage_tile[VW=VW, threads=threads, aligned=aligned](
                    b_smem, b, k0, col0, k, n, thread
                )
            barrier()
            accumulate(acc, a_smem, b_smem, thread_row, thread_col)
            barrier()
            k0 += BK

        store_tile[
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
            aligned=aligned,
        ](
            c,
            acc,
            row0 + thread_row * TM,
            col0 + thread_col * TN,
            m,
            n,
            epilogue_fn,
            compute_fn,
        )
        tile += grid_dim.x


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32((BM // TM) * (BN // TN))
    )
)
@__name(
    t"portable_gemm_{c_type}_{a_type}_{b_type}_{transpose_b}_{BM}x{BN}x{BK}_{TM}x{TN}_{VW}_{aligned}",
)
def portable_gemm_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    transpose_b: Bool = False,
    aligned: Bool = False,
    s_type: DType = get_accum_type[c_type](),
](
    c: TileTensor[c_type, c_layout, MutUnsafeUntrackedOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmUnsafeUntrackedOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmUnsafeUntrackedOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
):
    """Computes `c = a @ b` with the portable tiled kernel.

    Launch it with a one-dimensional grid of blocks of `(BM / TM) * (BN / TN)`
    threads. A block computes `BM` x `BN` tiles of C in turn, so a grid of any
    size covers C.

    Parameters:
        c_type: Element type of `c`.
        a_type: Element type of `a`.
        b_type: Element type of `b`.
        c_layout: Layout of `c`.
        a_layout: Layout of `a`.
        b_layout: Layout of `b`.
        c_engine: `TensorEngine` of `c`.
        a_engine: `TensorEngine` of `a`.
        b_engine: `TensorEngine` of `b`.
        BM: Rows of C one block computes.
        BN: Columns of C one block computes.
        BK: Elements of K one step stages.
        TM: Rows of C one thread computes.
        TN: Columns of C one thread computes.
        VW: Elements one global load moves.
        transpose_b: Whether `b` is stored as `(N, K)`.
        aligned: Whether a load of `VW` elements of `a` or `b` and a store of
            `TN` elements of `c` claim the alignment of the whole vector,
            which holds when every row of the operand starts at a multiple
            of the vector's size in bytes.
        s_type: Element type of the accumulators.

    Args:
        c: Rank-2 output of shape `(m, n)`.
        a: Rank-2 input of shape `(m, k)`.
        b: Rank-2 input of shape `(k, n)`, or `(n, k)` when `transpose_b`
            is set.
        m: Rows of `a` and `c`.
        n: Columns of `c`.
        k: Columns of `a`.
    """
    _portable_gemm_impl[
        BM=BM,
        BN=BN,
        BK=BK,
        TM=TM,
        TN=TN,
        VW=VW,
        transpose_b=transpose_b,
        aligned=aligned,
        has_epilogue_fn=False,
        has_compute_fn=False,
        s_type=s_type,
    ](c, a, b, Int(m), Int(n), Int(k), no_epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32((BM // TM) * (BN // TN))
    )
)
@__name(
    t"portable_gemm_epilogue_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{BM}x{BN}x{BK}_{TM}x{TN}_{VW}_{aligned}",
)
def portable_gemm_kernel_epilogue_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    EpilogueFnType: ElementwiseEpilogueFn,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    transpose_b: Bool = False,
    aligned: Bool = False,
    s_type: DType = get_accum_type[c_type](),
](
    c: TileTensor[c_type, c_layout, MutUnsafeUntrackedOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmUnsafeUntrackedOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmUnsafeUntrackedOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    """`portable_gemm_kernel` that stores the output through `epilogue_fn`.

    Parameters:
        c_type: Element type of `c`.
        a_type: Element type of `a`.
        b_type: Element type of `b`.
        c_layout: Layout of `c`.
        a_layout: Layout of `a`.
        b_layout: Layout of `b`.
        c_engine: `TensorEngine` of `c`.
        a_engine: `TensorEngine` of `a`.
        b_engine: `TensorEngine` of `b`.
        EpilogueFnType: Type of `epilogue_fn`.
        BM: Rows of C one block computes.
        BN: Columns of C one block computes.
        BK: Elements of K one step stages.
        TM: Rows of C one thread computes.
        TN: Columns of C one thread computes.
        VW: Elements one global load moves.
        transpose_b: Whether `b` is stored as `(N, K)`.
        aligned: Whether a load of `VW` elements of `a` or `b` and a store of
            `TN` elements of `c` claim the alignment of the whole vector,
            which holds when every row of the operand starts at a multiple
            of the vector's size in bytes.
        s_type: Element type of the accumulators.

    Args:
        c: Rank-2 output of shape `(m, n)`; the kernel does not write it.
        a: Rank-2 input of shape `(m, k)`.
        b: Rank-2 input of shape `(k, n)`, or `(n, k)` when `transpose_b`
            is set.
        m: Rows of `a` and `c`.
        n: Columns of `c`.
        k: Columns of `a`.
        epilogue_fn: Stores each output index and chunk.
    """
    _portable_gemm_impl[
        BM=BM,
        BN=BN,
        BK=BK,
        TM=TM,
        TN=TN,
        VW=VW,
        transpose_b=transpose_b,
        aligned=aligned,
        has_epilogue_fn=True,
        has_compute_fn=False,
        s_type=s_type,
    ](c, a, b, Int(m), Int(n), Int(k), epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32((BM // TM) * (BN // TN))
    )
)
@__name(
    t"portable_gemm_compute_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{BM}x{BN}x{BK}_{TM}x{TN}_{VW}_{aligned}",
)
def portable_gemm_kernel_compute_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    ComputeFnType: ElementwiseComputeFn,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    transpose_b: Bool = False,
    aligned: Bool = False,
    s_type: DType = get_accum_type[c_type](),
](
    c: TileTensor[c_type, c_layout, MutUnsafeUntrackedOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmUnsafeUntrackedOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmUnsafeUntrackedOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    """`portable_gemm_kernel` that stores `compute_fn(idx, a @ b)`.

    Parameters:
        c_type: Element type of `c`.
        a_type: Element type of `a`.
        b_type: Element type of `b`.
        c_layout: Layout of `c`.
        a_layout: Layout of `a`.
        b_layout: Layout of `b`.
        c_engine: `TensorEngine` of `c`.
        a_engine: `TensorEngine` of `a`.
        b_engine: `TensorEngine` of `b`.
        ComputeFnType: Type of `compute_fn`.
        BM: Rows of C one block computes.
        BN: Columns of C one block computes.
        BK: Elements of K one step stages.
        TM: Rows of C one thread computes.
        TN: Columns of C one thread computes.
        VW: Elements one global load moves.
        transpose_b: Whether `b` is stored as `(N, K)`.
        aligned: Whether a load of `VW` elements of `a` or `b` and a store of
            `TN` elements of `c` claim the alignment of the whole vector,
            which holds when every row of the operand starts at a multiple
            of the vector's size in bytes.
        s_type: Element type of the accumulators.

    Args:
        c: Rank-2 output of shape `(m, n)`.
        a: Rank-2 input of shape `(m, k)`.
        b: Rank-2 input of shape `(k, n)`, or `(n, k)` when `transpose_b`
            is set.
        m: Rows of `a` and `c`.
        n: Columns of `c`.
        k: Columns of `a`.
        compute_fn: Maps each output index and chunk to the value to store.
    """
    _portable_gemm_impl[
        BM=BM,
        BN=BN,
        BK=BK,
        TM=TM,
        TN=TN,
        VW=VW,
        transpose_b=transpose_b,
        aligned=aligned,
        has_epilogue_fn=False,
        has_compute_fn=True,
        s_type=s_type,
    ](c, a, b, Int(m), Int(n), Int(k), no_epilogue_fn, compute_fn)


def _row_contiguous(t: TileTensor) -> Bool:
    """Returns whether the elements along each row of `t` are adjacent."""
    comptime if not type_of(t).LayoutType.is_affine:
        return False
    else:
        return Int(t.dynamic_stride(1)) == 1


def supports_portable_gemm[
    *, has_epilogue_fn: Bool
](c: TileTensor, a: TileTensor, b: TileTensor) -> Bool:
    """Returns whether the portable kernel can read `a` and `b` and write
    `c`.

    A global access of the kernel moves adjacent elements of one row, so
    each operand needs an affine layout with a unit column stride. The kernel
    does not write `c` when an epilogue stores the output.

    Parameters:
        has_epilogue_fn: Whether an epilogue stores the output.

    Args:
        c: The rank-2 output.
        a: The rank-2 input A.
        b: The rank-2 input B, as stored.

    Returns:
        True when the kernel can take the operands.
    """
    return (
        _row_contiguous(a)
        and _row_contiguous(b)
        and (has_epilogue_fn or _row_contiguous(c))
    )


@inline(.always)
def enqueue_portable_gemm[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    BM: Int = 64,
    BN: Int = 64,
    BK: Int = 16,
    TM: Int = 4,
    TN: Int = 4,
    VW: Int = 4,
](
    c: MutTileTensor[...],
    a: ImmTileTensor[...],
    b: ImmTileTensor[...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Enqueues the portable tiled matmul, `c = a @ b`.

    The output is stored through `epilogue_fn` when `has_epilogue_fn` is
    set, and `compute_fn` maps it first when `has_compute_fn` is set.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: Whether `b` is stored as `(N, K)`.
        has_epilogue_fn: Whether `epilogue_fn` stores the output.
        has_compute_fn: Whether `compute_fn` maps the output before it is
            stored.
        BM: Rows of C one block computes, a power of two.
        BN: Columns of C one block computes, a power of two.
        BK: Elements of K one step stages, a power of two.
        TM: Rows of C one thread computes, a power of two.
        TN: Columns of C one thread computes, a power of two.
        VW: Elements one global load moves, a power of two.

    Args:
        c: Rank-2 output of shape `(M, N)`.
        a: Rank-2 input of shape `(M, K)`.
        b: Rank-2 input of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        epilogue_fn: Value epilogue, used when `has_epilogue_fn` is set.
        compute_fn: Value compute epilogue, used when `has_compute_fn` is
            set.
        ctx: Device context for the launch.
    """
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "pass either epilogue_fn or compute_fn, not both"
    comptime assert c.flat_rank == 2, "expected a rank-2 tensor for c"
    comptime assert a.flat_rank == 2, "expected a rank-2 tensor for a"
    comptime assert b.flat_rank == 2, "expected a rank-2 tensor for b"
    comptime assert (
        BM.is_power_of_two()
        and BN.is_power_of_two()
        and BK.is_power_of_two()
        and TM.is_power_of_two()
        and TN.is_power_of_two()
        and VW.is_power_of_two()
    ), "the tile sizes are powers of two"
    comptime assert (
        BM % TM == 0 and BN % TN == 0 and BK % VW == 0 and BN % VW == 0
    ), "the thread tile and the load width divide the block tile"

    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K
    if m == 0 or n == 0:
        return
    if not supports_portable_gemm[has_epilogue_fn=has_epilogue_fn](c, a, b):
        raise Error("enqueue_portable_gemm: an operand's row is not contiguous")

    if _vector_aligned[has_epilogue_fn=has_epilogue_fn, TN=TN, VW=VW](c, a, b):
        _launch_portable_gemm[
            transpose_b=transpose_b,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
            BM=BM,
            BN=BN,
            BK=BK,
            TM=TM,
            TN=TN,
            VW=VW,
            aligned=True,
        ](c, a, b, m, n, k, epilogue_fn, compute_fn, ctx)
    else:
        _launch_portable_gemm[
            transpose_b=transpose_b,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
            BM=BM,
            BN=BN,
            BK=BK,
            TM=TM,
            TN=TN,
            VW=VW,
            aligned=False,
        ](c, a, b, m, n, k, epilogue_fn, compute_fn, ctx)


def _rows_aligned[width: Int](t: TileTensor) -> Bool:
    """Returns whether every row of `t` starts at a multiple of the size of
    `width` elements, in bytes."""
    comptime if (
        conforms_to(type_of(t).Engine, TileIO)
        or not type_of(t).LayoutType.is_affine
    ):
        # A `TileIO` engine has no pointer, and a row of a layout that is
        # not affine does not start at `row * stride`.
        return False
    else:
        comptime vector_bytes = width * size_of[Scalar[t.dtype]]()
        var stride_bytes = Int(t.dynamic_stride(0)) * size_of[Scalar[t.dtype]]()
        return (
            t.unsafe_ptr().is_aligned_to[.of_bytes[vector_bytes]()]()
            and stride_bytes % vector_bytes == 0
        )


def _vector_aligned[
    *, has_epilogue_fn: Bool, TN: Int, VW: Int
](c: TileTensor, a: TileTensor, b: TileTensor) -> Bool:
    """Returns whether every whole-vector access of the portable kernel to
    `c`, `a` and `b` is aligned to the size of the vector.

    Such an access is `row * stride + col` elements past the base of its
    operand, at a `col` that is a multiple of the vector width, because the
    tile origins along K and N are multiples of `BK` and `BN`, which both
    widths divide.
    So the base and the row stride of each operand decide its alignment.
    The kernel does not write `c` when an epilogue stores the output.
    """
    return (
        _rows_aligned[VW](a)
        and _rows_aligned[VW](b)
        and (has_epilogue_fn or _rows_aligned[TN](c))
    )


@inline(.always)
def _launch_portable_gemm[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    aligned: Bool,
](
    c: MutTileTensor[...],
    a: ImmTileTensor[...],
    b: ImmTileTensor[...],
    m: Int,
    n: Int,
    k: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    # SAFETY: A kernel argument has no origin. As for any enqueued work, the
    # caller keeps the memory under `c`, `a` and `b` alive until the launch
    # completes, and nothing, `c` included, writes the memory under `a` or `b`
    # while the launch runs.
    var c_dev = c.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var a_dev = a.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var b_dev = b.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    # A block computes tiles in turn, so the grid stays inside the grid limits
    # of every GPU for any shape. 65,535 blocks are still many more than a GPU
    # runs at one time.
    var config = GridBlockLaunchConfig(
        grid_dim=min(ceildiv(m, BM) * ceildiv(n, BN), 65535),
        block_dim=(BM // TM) * (BN // TN),
    )

    comptime if has_epilogue_fn:
        comptime kernel = portable_gemm_kernel_epilogue_fn[
            c.dtype,
            a.dtype,
            b.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b).Engine,
            EpilogueFnType,
            BM,
            BN,
            BK,
            TM,
            TN,
            VW,
            transpose_b,
            aligned,
        ]
        ctx.enqueue_function[kernel](
            c_dev,
            a_dev,
            b_dev,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=config,
            host_args=(epilogue_fn,),
        )
    elif has_compute_fn:
        comptime kernel = portable_gemm_kernel_compute_fn[
            c.dtype,
            a.dtype,
            b.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b).Engine,
            ComputeFnType,
            BM,
            BN,
            BK,
            TM,
            TN,
            VW,
            transpose_b,
            aligned,
        ]
        ctx.enqueue_function[kernel](
            c_dev,
            a_dev,
            b_dev,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=config,
            host_args=(compute_fn,),
        )
    else:
        comptime kernel = portable_gemm_kernel[
            c.dtype,
            a.dtype,
            b.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b).Engine,
            BM,
            BN,
            BK,
            TM,
            TN,
            VW,
            transpose_b,
            aligned,
        ]
        ctx.enqueue_function[kernel](
            c_dev,
            a_dev,
            b_dev,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=config,
        )


def portable_matmul[
    *, transpose_b: Bool = False
](
    c: MutTileTensor[...],
    a: ImmTileTensor[...],
    b: ImmTileTensor[...],
    ctx: DeviceContext,
) raises:
    """Computes `c = a @ b` on any GPU with the portable tiled kernel.

    Parameters:
        transpose_b: Whether `b` is stored as `(N, K)`.

    Args:
        c: Rank-2 output of shape `(M, N)`.
        a: Rank-2 input of shape `(M, K)`.
        b: Rank-2 input of shape `(K, N)`, or `(N, K)` when `transpose_b`
            is set.
        ctx: Device context for the launch.
    """
    enqueue_portable_gemm[
        transpose_b=transpose_b, has_epilogue_fn=False, has_compute_fn=False
    ](c, a, b, no_epilogue_fn, no_compute_fn, ctx)
