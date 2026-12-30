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

"""Provides general matrix-vector (GEMV) and general vector-matrix (GEVM) kernels for CPU and GPU."""

from std.math import align_down, align_up, ceildiv
from std.math.uutils import ufloordiv
from std.sys import (
    get_defined_bool,
    get_defined_int,
    is_amd_gpu,
    is_nvidia_gpu,
    llvm_intrinsic,
    simd_width_of,
)
from std.sys.info import (
    CompilationTarget,
    _accelerator_arch,
    _is_amd_mi250x,
    size_of,
)
from max.gpu.compute.mma import ld_matrix, mma
from max.gpu.sync import async_copy_arrive, named_barrier
from layout.tma_async import SharedMemBarrier
from structured_kernels.kernel_common import _to_batched_3d
from structured_kernels.smem_types import SMemArray
from structured_kernels.tile_types import SMemTileArray2D
from layout.swizzle import make_swizzle

import max.gpu.primitives.warp as warp
from max.algorithm.reduction import _reduce_generator
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    global_idx,
    thread_idx,
    lane_id,
    warp_id,
)
from max.gpu.sync import barrier, schedule_barrier
from max.gpu.host import (
    DeviceContext,
    default_accelerator,
)
from max.gpu.memory import async_copy, external_memory
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)

# layout imports
from layout import (
    Coord,
    Idx,
    TensorLayout,
    TensorEngine,
    TileTensor,
    UNKNOWN_VALUE,
    row_major,
    stack_allocation as tt_stack_allocation,
)
from std.logger import Logger
from std.utils.coord import Coord
from std.utils.numerics import get_accum_type
from std.utils.static_tuple import StaticTuple

from .matmul.gpu import enqueue_matmul_kernel_naive
from .utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    GemmShape,
    no_compute_fn,
    no_epilogue_fn,
)

comptime logger = Logger()


enum GEMVAlgorithm(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Enumerates the GEMV kernel algorithm variants used by the GPU dispatcher.

    Each variant targets a distinct operand shape, memory access pattern, or
    hardware capability. The dispatcher in `gemv_gpu` selects among these based
    on runtime shape information and target architecture.
    """

    case GemvKernel
    case GemvKernelVector
    case GemvSplitK
    case GevmKernelVector
    case GevmKernel
    case MatmulNaive
    case GemmMmaCpasync

    @inline(.nodebug)
    def value(self) -> Int:
        """Returns the integer code for this matrix-vector algorithm.

        Returns:
            The code used to hash the algorithm.
        """
        match self:
            case .GemvKernel:
                return 0
            case .GemvKernelVector:
                return 1
            case .GemvSplitK:
                return 2
            case .GevmKernelVector:
                return 3
            case .GevmKernel:
                return 4
            case .MatmulNaive:
                return 5
            case .GemmMmaCpasync:
                return 6

    @inline(.nodebug)
    def __int__(self) -> Int:
        return self.value()

    @inline(.always)
    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .GemvKernel:
                writer.write("GEMV")
            case .GemvKernelVector:
                writer.write("GEMV_KERNEL_VECTOR")
            case .GemvSplitK:
                writer.write("GEMV_SPLIT_K")
            case .GevmKernelVector:
                writer.write("GEVM_KERNEL_VECTOR")
            case .GevmKernel:
                writer.write("GEVM_KERNEL")
            case .MatmulNaive:
                writer.write("MATMUL_NAIVE")
            case .GemmMmaCpasync:
                writer.write("GEMM_MMA_CPASYNC")


@inline(.always)
def reverse_idx[transpose: Bool](x: Int, y: Int) -> Coord[Int, Int]:
    """Returns an index pair (x, y) or (y, x) depending on the transpose parameter.
    """
    return Coord(y, x) if transpose else Coord(x, y)


# Matrix-Column Vector Multiplication using scalar arithmetic
@__name(t"gemv_kernel_{c_type}_{a_type}_{b_type}_{transpose_b}")
def gemv_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
):
    _gemv_kernel_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, no_compute_fn)


@__name(t"gemv_kernel_epilogue_fn_{c_type}_{a_type}_{b_type}_{transpose_b}")
def gemv_kernel_epilogue_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    *,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    _gemv_kernel_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, epilogue_fn, no_compute_fn)


@__name(t"gemv_kernel_compute_fn_{c_type}_{a_type}_{b_type}_{transpose_b}")
def gemv_kernel_compute_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    ComputeFnType: ElementwiseComputeFn,
    *,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    _gemv_kernel_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, compute_fn)


@inline(.always)
def _gemv_kernel_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    accum_type: DType,
    pdl_level: PDLLevel,
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _m = Int(m)
    var _n = Int(n)
    var _k = Int(k)
    var tid = global_idx.x
    var global_warp_id = warp.broadcast(ufloordiv(tid, WARP_SIZE))
    var lane_id = lane_id()

    if global_warp_id >= _m:
        return

    var accum = Scalar[accum_type](0)

    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()

    # Every warp processes a single row of the resultant vector
    for i in range(ceildiv(_k, WARP_SIZE)):
        var idx = i * WARP_SIZE + lane_id
        if idx < _k:
            accum += (
                a.unsafe_load(global_warp_id * _k + idx).cast[accum_type]()
                * b.unsafe_load(idx).cast[accum_type]()
            )

    accum = warp.sum(accum)

    if lane_id == 0:
        comptime if has_epilogue_fn:
            epilogue_fn[c_type, 1, alignment=1](
                reverse_idx[transpose_b](global_warp_id, 0),
                accum.cast[c_type](),
            )
        else:
            var out = accum.cast[c_type]()
            comptime if has_compute_fn:
                out = compute_fn[c_type, 1, alignment=1](
                    reverse_idx[transpose_b](global_warp_id, 0), out
                )
            c.unsafe_offset(global_warp_id)[] = out

    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


# Matrix-Column Vector Multiplication using vectorized instructions
@__name(
    t"gemv_kernel_vector_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}",
)
def gemv_kernel_vector[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    *,
    simd_width: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],  # m
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],  # m * k
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],  # 1 * k
    m: Int32,
    n: Int32,
    k: Int32,
):
    _gemv_kernel_vector_impl[
        simd_width=simd_width,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, no_compute_fn)


@__name(
    t"gemv_kernel_vector_epilogue_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}",
)
def gemv_kernel_vector_epilogue_fn[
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
    *,
    simd_width: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    _gemv_kernel_vector_impl[
        simd_width=simd_width,
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, epilogue_fn, no_compute_fn)


@__name(
    t"gemv_kernel_vector_compute_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}",
)
def gemv_kernel_vector_compute_fn[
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
    *,
    simd_width: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    _gemv_kernel_vector_impl[
        simd_width=simd_width,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, compute_fn)


@inline(.always)
def _gemv_kernel_vector_impl[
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
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    simd_width: Int,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    accum_type: DType,
    check_bounds: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _m = Int(m)
    var _k = Int(k)
    comptime assert c.flat_rank == 2, "c must be of rank 2"
    comptime assert a.flat_rank == 2, "a must be of rank 2"
    comptime assert b.flat_rank == 2, "b must be of rank 2"

    var tid = global_idx.x
    var global_warp_id: Int = warp.broadcast(ufloordiv(tid, WARP_SIZE))
    var lane_id = lane_id()
    if global_warp_id >= _m:
        return

    # Every warp processes a single row of the resultant vector
    var local_accum = SIMD[accum_type, simd_width](0)

    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()

    var num_iters = (
        ceildiv(_k // simd_width, WARP_SIZE) if comptime (
            check_bounds
        ) else ufloordiv(_k, WARP_SIZE * simd_width)
        + 1
    )

    # Main loop: all lanes are in bounds, no check needed.
    for i in range(num_iters - 1):
        var a_tile = a.tile[1, WARP_SIZE * simd_width](global_warp_id, i)
        var b_tile = b.tile[1, WARP_SIZE * simd_width](0, i)
        var a_vec = a_tile.vectorize[1, simd_width]()[0, lane_id]
        var b_vec = b_tile.vectorize[1, simd_width]()[0, lane_id]
        local_accum += a_vec.cast[accum_type]() * b_vec.cast[accum_type]()

    # Last iteration: only lanes with valid K indices participate and
    # only if check_bounds is True.
    comptime if check_bounds:
        if num_iters > 0:
            var last = num_iters - 1
            var a_tile = a.tile[1, WARP_SIZE * simd_width](global_warp_id, last)
            var b_tile = b.tile[1, WARP_SIZE * simd_width](0, last)
            if (lane_id + last * WARP_SIZE) * simd_width < _k:
                var a_vec = a_tile.vectorize[1, simd_width]()[0, lane_id]
                var b_vec = b_tile.vectorize[1, simd_width]()[0, lane_id]
                local_accum += (
                    a_vec.cast[accum_type]() * b_vec.cast[accum_type]()
                )

    var accum = warp.sum(local_accum)

    if lane_id == 0:
        comptime if has_epilogue_fn:
            epilogue_fn[c_type, 1, alignment=1](
                reverse_idx[transpose_b](global_warp_id, 0),
                accum.cast[c_type](),
            )
        else:
            var out = accum.cast[c_type]()
            comptime if has_compute_fn:
                out = compute_fn[c_type, 1, alignment=1](
                    reverse_idx[transpose_b](global_warp_id, 0), out
                )
            comptime if transpose_b:
                c[0, global_warp_id] = out
            else:
                c[global_warp_id, 0] = out

    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


# Same per-row dot product as `gemv_kernel_vector` (identical lane/vector
# layout and reduction order, so results are bit-identical), but each warp
# reduces `rows_per_warp` consecutive rows. One row per warp streams only
# `k * size_of[a_type]()` bytes before the warp retires, so a wide-N shallow-K
# GEMV becomes bound by the CTA launch/retire pipeline (measured ~1 CTA/ns
# chip-wide on B200, invariant to SM clock) instead of by HBM. Widening the
# tile restores the memory-bound regime: at (n=262144, k=256) bf16 on B200,
# 257 us / 0.52 TB/s -> 41.6 us / 3.2 TB/s.
@__name(
    t"gemv_kernel_vector_multirow_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}_{rows_per_warp}",
)
def gemv_kernel_vector_multirow[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    *,
    simd_width: Int,
    rows_per_warp: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],  # m
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],  # m * k
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],  # 1 * k
    m: Int32,
    n: Int32,
    k: Int32,
):
    _gemv_kernel_vector_multirow_impl[
        simd_width=simd_width,
        rows_per_warp=rows_per_warp,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, no_compute_fn)


@__name(
    t"gemv_kernel_vector_multirow_epilogue_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}_{rows_per_warp}",
)
def gemv_kernel_vector_multirow_epilogue_fn[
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
    *,
    simd_width: Int,
    rows_per_warp: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    _gemv_kernel_vector_multirow_impl[
        simd_width=simd_width,
        rows_per_warp=rows_per_warp,
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, epilogue_fn, no_compute_fn)


@__name(
    t"gemv_kernel_vector_multirow_compute_fn_{c_type}_{a_type}_{b_type}_{transpose_b}_{simd_width}_{rows_per_warp}",
)
def gemv_kernel_vector_multirow_compute_fn[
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
    *,
    simd_width: Int,
    rows_per_warp: Int,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    _gemv_kernel_vector_multirow_impl[
        simd_width=simd_width,
        rows_per_warp=rows_per_warp,
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        accum_type=accum_type,
        check_bounds=check_bounds,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, compute_fn)


@inline(.always)
def _gemv_kernel_vector_multirow_impl[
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
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    simd_width: Int,
    rows_per_warp: Int,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    accum_type: DType,
    check_bounds: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _m = Int(m)
    var _k = Int(k)
    comptime assert c.flat_rank == 2, "c must be of rank 2"
    comptime assert a.flat_rank == 2, "a must be of rank 2"
    comptime assert b.flat_rank == 2, "b must be of rank 2"

    var tid = global_idx.x
    var global_warp_id: Int = warp.broadcast(ufloordiv(tid, WARP_SIZE))
    var lane_id = lane_id()
    var row_base = global_warp_id * rows_per_warp
    if row_base >= _m:
        return

    # Rows are contiguous per warp, so only the last live warp can run past
    # `_m`. Clamping the row index keeps those loads in bounds; the stores
    # below drop the out-of-range results.
    var last_row = _m - 1
    var local_accum = Array[SIMD[accum_type, simd_width], rows_per_warp](fill=0)

    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()

    var num_iters = (
        ceildiv(_k // simd_width, WARP_SIZE) if comptime (
            check_bounds
        ) else ufloordiv(_k, WARP_SIZE * simd_width)
        + 1
    )

    # Main loop: all lanes are in bounds, no check needed.
    for i in range(num_iters - 1):
        var b_tile = b.tile[1, WARP_SIZE * simd_width](0, i)
        var b_vec = b_tile.vectorize[1, simd_width]()[0, lane_id]

        comptime for r in range(rows_per_warp):
            var a_tile = a.tile[1, WARP_SIZE * simd_width](
                min(row_base + r, last_row), i
            )
            var a_vec = a_tile.vectorize[1, simd_width]()[0, lane_id]
            local_accum[r] += (
                a_vec.cast[accum_type]() * b_vec.cast[accum_type]()
            )

    # Last iteration: only lanes with valid K indices participate and
    # only if check_bounds is True.
    comptime if check_bounds:
        if num_iters > 0:
            var last = num_iters - 1
            var b_tile = b.tile[1, WARP_SIZE * simd_width](0, last)
            if (lane_id + last * WARP_SIZE) * simd_width < _k:
                var b_vec = b_tile.vectorize[1, simd_width]()[0, lane_id]

                comptime for r in range(rows_per_warp):
                    var a_tile = a.tile[1, WARP_SIZE * simd_width](
                        min(row_base + r, last_row), last
                    )
                    var a_vec = a_tile.vectorize[1, simd_width]()[0, lane_id]
                    local_accum[r] += (
                        a_vec.cast[accum_type]() * b_vec.cast[accum_type]()
                    )

    comptime for r in range(rows_per_warp):
        var accum = warp.sum(local_accum[r])
        var row = row_base + r
        if lane_id == 0 and row < _m:
            comptime if has_epilogue_fn:
                epilogue_fn[c_type, 1, alignment=1](
                    reverse_idx[transpose_b](row, 0), accum.cast[c_type]()
                )
            else:
                var out = accum.cast[c_type]()
                comptime if has_compute_fn:
                    out = compute_fn[c_type, 1, alignment=1](
                        reverse_idx[transpose_b](row, 0), out
                    )
                comptime if transpose_b:
                    c[0, row] = out
                else:
                    c[row, 0] = out

    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


@inline(.always)
def _dot_accum[
    a_type: DType,
    b_type: DType,
    accum_type: DType,
    width: SIMDLength,
](
    a: SIMD[a_type, width], b: SIMD[b_type, width], acc: Scalar[accum_type]
) -> Scalar[accum_type]:
    """Compute dot(a, b) + acc with fused bf16→f32 dot product on AMD.

    `a` and `b` may have different element types. On AMD GPUs except gfx90a,
    when BOTH operands are bf16 with an f32 accumulator we use v_dot2_f32_bf16
    to avoid explicit bf16→f32 conversion (120 v_perm/v_bfi instructions). When
    the operands differ (e.g. bf16 activation × fp32 router weight) or on other
    targets/types, each operand is widened to `accum_type` and multiplied — the
    widening is exact for bf16→f32, so a mixed bf16×fp32 dot is numerically
    identical to first casting the bf16 activation to f32 then dotting.
    """
    var result = acc

    comptime if (
        is_amd_gpu()
        and not _is_amd_mi250x()
        and a_type == .bfloat16
        and b_type == .bfloat16
        and accum_type == .float32
    ):
        # v_dot2_f32_bf16: D.f32 = S0.bf16[0]*S1.bf16[0] + S0.bf16[1]*S1.bf16[1] + S2.f32
        comptime for p in range(width // 2):
            var a_pair = rebind[SIMD[.bfloat16, 2]](a.slice[2, offset=p * 2]())
            var b_pair = rebind[SIMD[.bfloat16, 2]](b.slice[2, offset=p * 2]())
            result = rebind[Scalar[accum_type]](
                llvm_intrinsic[
                    "llvm.amdgcn.fdot2.f32.bf16",
                    Float32,
                ](
                    a_pair,
                    b_pair,
                    rebind[Float32](result),
                    False,
                )
            )

        comptime if width % 2 != 0:
            result += (
                a[width - 1].cast[accum_type]()
                * b[width - 1].cast[accum_type]()
            )
    elif is_amd_gpu():
        # AMD non-BF16 (e.g. FP8): vector multiply + horizontal reduce.
        result += (a.cast[accum_type]() * b.cast[accum_type]()).reduce_add()
    else:
        # NVIDIA/generic: scalar element-wise loop. reduce_add() generates
        # wider intermediates that increase NVIDIA register pressure vs
        # sequential FMA chains (13% regression on small-K shapes).
        var ac = a.cast[accum_type]()
        var bc = b.cast[accum_type]()
        comptime for l in range(width):
            result += ac[l] * bc[l]

    return result


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"gemv_split_k_{c_type}_{a_type}_{b_type}_{num_threads}")
def gemv_split_k[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    simd_width: Int,
    tile_m: Int,
    tile_n: Int,
    num_threads: Int,
    unroll_factor: Int = 2,
    weight_non_temporal: Bool = True,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds_m: Bool = True,
    check_bounds_n: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    small_m_static_k: Bool = False,
    small_m_k_chunk: Int = 0,
    expert_major_grid: Bool = False,
    act_wide_k: Bool = False,
    prefetch_all_k: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
):
    """GEMV with tiling in K dimension; see `_gemv_split_k_impl`.

    Parameters:
        c_type: Output element type.
        a_type: Activation matrix element type.
        b_type: Weight matrix element type.
        c_layout: Layout descriptor for the output tensor.
        a_layout: Layout descriptor for the activation matrix.
        b_layout: Layout descriptor for the weight matrix.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation matrix.
        b_engine: Engine of the weight matrix.
        simd_width: Number of elements per vectorized load.
        tile_m: Number of output rows each thread accumulates.
        tile_n: Number of weight rows each thread accumulates.
        num_threads: Threads per block.
        unroll_factor: K-loop unroll factor.
        weight_non_temporal: Whether to stream the weight matrix.
        accum_type: Accumulation precision type.
        check_bounds_m: Whether to guard M-tail rows.
        check_bounds_n: Whether to guard N-tail columns.
        pdl_level: Programmatic dependent launch level.
        small_m_static_k: Stage all static-K fragments for small-M GEMV.
        small_m_k_chunk: K fragments per pipelined chunk; zero stages all K.
        expert_major_grid: Swap the grid axes: block x walks the weight
            rows (grid x is then `ceildiv(n, tile_n)`) and block y the M
            blocks. The launcher must pass the matching grid order.
        act_wide_k: Give each lane `2 * simd_width` consecutive K per staged
            block in the static-K small-M path, so a bf16 activation row
            loads as one 16 B vector. See `_gemv_split_k_impl`.
        prefetch_all_k: Load every K-tile's weight fragments above the PDL
            wait. See `_gemv_split_k_impl`.

    Args:
        output: Output tensor, shape (m, n), row-major.
        act: Activation matrix, shape (m, k).
        weight: Weight matrix, shape (n, k), row-major transposed B.
        m: Number of activation rows, output rows.
        n: Number of weight rows, output columns.
        k: Reduction dimension shared by activation and weight.
    """
    _gemv_split_k_impl[
        simd_width=simd_width,
        tile_m=tile_m,
        tile_n=tile_n,
        num_threads=num_threads,
        unroll_factor=unroll_factor,
        weight_non_temporal=weight_non_temporal,
        has_epilogue_fn=False,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds_m=check_bounds_m,
        check_bounds_n=check_bounds_n,
        pdl_level=pdl_level,
        small_m_static_k=small_m_static_k,
        small_m_k_chunk=small_m_k_chunk,
        expert_major_grid=expert_major_grid,
        act_wide_k=act_wide_k,
        prefetch_all_k=prefetch_all_k,
    ](output, act, weight, m, n, k, no_epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"gemv_split_k_epilogue_fn_{c_type}_{a_type}_{b_type}_{num_threads}")
def gemv_split_k_epilogue_fn[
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
    simd_width: Int,
    tile_m: Int,
    tile_n: Int,
    num_threads: Int,
    unroll_factor: Int = 2,
    weight_non_temporal: Bool = True,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds_m: Bool = True,
    check_bounds_n: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    small_m_static_k: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    """`gemv_split_k` that writes its output through `epilogue_fn`.

    Parameters:
        c_type: Output element type.
        a_type: Activation matrix element type.
        b_type: Weight matrix element type.
        c_layout: Layout descriptor for the output tensor.
        a_layout: Layout descriptor for the activation matrix.
        b_layout: Layout descriptor for the weight matrix.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation matrix.
        b_engine: Engine of the weight matrix.
        EpilogueFnType: Type of `epilogue_fn`.
        simd_width: Number of elements per vectorized load.
        tile_m: Number of output rows each thread accumulates.
        tile_n: Number of weight rows each thread accumulates.
        num_threads: Threads per block.
        unroll_factor: K-loop unroll factor.
        weight_non_temporal: Whether to stream the weight matrix.
        accum_type: Accumulation precision type.
        check_bounds_m: Whether to guard M-tail rows.
        check_bounds_n: Whether to guard N-tail columns.
        pdl_level: Programmatic dependent launch level.
        small_m_static_k: Stage static-K fragments before accumulation.

    Args:
        output: Output tensor, shape (m, n), row-major. Only its shape is
            read; `epilogue_fn` stores the result.
        act: Activation matrix, shape (m, k).
        weight: Weight matrix, shape (n, k), row-major transposed B.
        m: Number of activation rows, output rows.
        n: Number of weight rows, output columns.
        k: Reduction dimension shared by activation and weight.
        epilogue_fn: Stores each output element.
    """
    _gemv_split_k_impl[
        simd_width=simd_width,
        tile_m=tile_m,
        tile_n=tile_n,
        num_threads=num_threads,
        unroll_factor=unroll_factor,
        weight_non_temporal=weight_non_temporal,
        has_epilogue_fn=True,
        has_compute_fn=False,
        accum_type=accum_type,
        check_bounds_m=check_bounds_m,
        check_bounds_n=check_bounds_n,
        pdl_level=pdl_level,
        small_m_static_k=small_m_static_k,
    ](output, act, weight, m, n, k, epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"gemv_split_k_compute_fn_{c_type}_{a_type}_{b_type}_{num_threads}")
def gemv_split_k_compute_fn[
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
    simd_width: Int,
    tile_m: Int,
    tile_n: Int,
    num_threads: Int,
    unroll_factor: Int = 2,
    weight_non_temporal: Bool = True,
    accum_type: DType = get_accum_type[c_type](),
    check_bounds_m: Bool = True,
    check_bounds_n: Bool = True,
    pdl_level: PDLLevel = PDLLevel(),
    small_m_static_k: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    """`gemv_split_k` that stores `compute_fn` applied to each output
    element.

    Parameters:
        c_type: Output element type.
        a_type: Activation matrix element type.
        b_type: Weight matrix element type.
        c_layout: Layout descriptor for the output tensor.
        a_layout: Layout descriptor for the activation matrix.
        b_layout: Layout descriptor for the weight matrix.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation matrix.
        b_engine: Engine of the weight matrix.
        ComputeFnType: Type of `compute_fn`.
        simd_width: Number of elements per vectorized load.
        tile_m: Number of output rows each thread accumulates.
        tile_n: Number of weight rows each thread accumulates.
        num_threads: Threads per block.
        unroll_factor: K-loop unroll factor.
        weight_non_temporal: Whether to stream the weight matrix.
        accum_type: Accumulation precision type.
        check_bounds_m: Whether to guard M-tail rows.
        check_bounds_n: Whether to guard N-tail columns.
        pdl_level: Programmatic dependent launch level.
        small_m_static_k: Stage static-K fragments before accumulation.

    Args:
        output: Output tensor, shape (m, n), row-major.
        act: Activation matrix, shape (m, k).
        weight: Weight matrix, shape (n, k), row-major transposed B.
        m: Number of activation rows, output rows.
        n: Number of weight rows, output columns.
        k: Reduction dimension shared by activation and weight.
        compute_fn: Maps each output index and value to the value to store.
    """
    _gemv_split_k_impl[
        simd_width=simd_width,
        tile_m=tile_m,
        tile_n=tile_n,
        num_threads=num_threads,
        unroll_factor=unroll_factor,
        weight_non_temporal=weight_non_temporal,
        has_epilogue_fn=False,
        has_compute_fn=True,
        accum_type=accum_type,
        check_bounds_m=check_bounds_m,
        check_bounds_n=check_bounds_n,
        pdl_level=pdl_level,
        small_m_static_k=small_m_static_k,
    ](output, act, weight, m, n, k, no_epilogue_fn, compute_fn)


@doc_hidden
@inline(.always)
def gemv_split_k_pdl_prefetch_enabled[
    pdl_level: PDLLevel,
    static_m: Int,
    static_n: Int,
    static_k: Int,
    a_type: DType,
    b_type: DType,
    *,
    target_is_nvidia: Bool = True,
]() -> Bool:
    """Whether `_gemv_split_k_impl` peels iteration 0's weight loads above
    the PDL wait for this launch. Exposed so tests can assert the peeled
    path actually compiled instead of silently falling back to wait-first.
    The caller supplies `target_is_nvidia` because `is_nvidia_gpu()` reads
    the compiler's target triple, which is the host triple while compiling
    host code such as a test's `main`.

    The peel needs a PDL level and a static N. It applies at N <= 4096, and
    at N >= 7168 with K >= 7168 when both operands are bf16 and M is dynamic,
    the only wide-N launches where it measured as a win.

    Parameters:
        pdl_level: Programmatic dependent launch level of the launch.
        static_m: Static M of the activation, or -1 when M is dynamic.
        static_n: Static N of the output, or -1 when N is dynamic.
        static_k: Static K of the activation, or -1 when K is dynamic.
        a_type: Activation element type.
        b_type: Weight element type.
        target_is_nvidia: Whether the kernel compiles for an NVIDIA GPU.

    Returns:
        True when the weight loads are peeled above the PDL wait.
    """
    return (
        pdl_level > PDLLevel.OFF
        and target_is_nvidia
        and static_n > -1
        and (
            static_n <= 4096
            or (
                static_m == -1
                and a_type == .bfloat16
                and b_type == .bfloat16
                and static_n >= 7168
                and static_k >= 7168
            )
        )
    )


@inline(.always)
def _gemv_split_k_impl[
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
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    simd_width: Int,
    tile_m: Int,
    tile_n: Int,
    num_threads: Int,
    unroll_factor: Int,
    weight_non_temporal: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    accum_type: DType,
    check_bounds_m: Bool,
    check_bounds_n: Bool,
    pdl_level: PDLLevel,
    small_m_static_k: Bool = False,
    small_m_k_chunk: Int = 0,
    expert_major_grid: Bool = False,
    act_wide_k: Bool = False,
    prefetch_all_k: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    """GEMV with tiling in K dimension.
    Assuming the B (weight) matrix is transposed i.e. row major N x K, this kernel
    implements a vector (1 x K) times a matrix (N x K).
    The kernel also serves small-M GEMMs when the dispatch selects this path.

    The launch grid covers ceildiv(m, tile_m) * tile_m rows and
    ceildiv(n, tile_n) * tile_n columns, so the final blocks read and write
    past the buffers unless the bounds guards are on: `check_bounds_m=False`
    is only safe when the launcher guarantees m % tile_m == 0 (m is a runtime
    value, so tile_m == 1 is the usual way to guarantee it), and
    `check_bounds_n=False` is only safe when n % tile_n == 0.

    Parameters:
        c_type: Output element type.
        a_type: Activation matrix element type.
        b_type: Weight matrix element type.
        c_layout: Layout descriptor for the output tensor.
        a_layout: Layout descriptor for the activation matrix.
        b_layout: Layout descriptor for the weight matrix.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation matrix.
        b_engine: Engine of the weight matrix.
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        simd_width: Number of elements per vectorized load; sets
            `tile_k` with `num_threads`.
        tile_m: Number of output rows each thread accumulates.
        tile_n: Number of weight rows each thread accumulates.
        num_threads: Threads per block; sets K-tile width and
            cross-warp reduction count.
        unroll_factor: K-loop unroll factor for instruction-level
            parallelism (defaults to 2).
        weight_non_temporal: When True, load the weight matrix with
            non-temporal (streaming) hints to bypass the cache (defaults
            to True).
        has_epilogue_fn: Whether `epilogue_fn` stores each output
            element.
        has_compute_fn: Whether `compute_fn` maps each output element
            before it is stored.
        accum_type: Accumulation precision type.
        check_bounds_m: When True, guards M-tail rows when `m` is
            not a multiple of `tile_m`.
        check_bounds_n: When True, guards N-tail columns when `n` is
            not a multiple of `tile_n`.
        pdl_level: Programmatic dependent launch level for PDL
            barriers.
        small_m_static_k: Stage static-K fragments before accumulation.
        small_m_k_chunk: K fragments per pipelined chunk; zero stages all K.
        expert_major_grid: Read block x as the N-tile index and block y as
            the M-tile index, so consecutive linear block ids walk the
            weight rows (grid `(ceildiv(n, tile_n), ceildiv(m, tile_m))`).
        act_wide_k: In the static-K small-M path, give each lane
            `2 * simd_width` consecutive K per staged block instead of
            `simd_width`, so a bf16 activation row is one 16 B load per
            block and its matching fp32 weight is two adjacent 16 B loads
            per lane. Each row accumulates into a per-lane
            `SIMD[accum_type, simd_width]` register accumulator that folds
            into the scalar partial once after the K loop, replacing the
            per-fragment `reduce_add`. AMD-only, mixed bf16-activation x
            fp32-weight only: the K-to-lane map and the summation order
            differ from the default path, so the result is no longer
            bit-identical to the fp32 GEMV (still exact fp32 FMA of the
            widened bf16). Requires the chunked stage
            (`small_m_k_chunk > 0`).
        prefetch_all_k: Under PDL, with a static K a whole number of
            K-tiles, load every K-tile's weight fragments above the PDL wait
            instead of only the first. Only the activation loads wait for
            the predecessor. Same fragments in the same order, so the result
            is bit-identical; costs `K / tile_k * tile_n * simd_width`
            registers a thread.

    Args:
        output: Output tensor, shape (m, n), row-major.
        act: Activation matrix, shape (m, k).
        weight: Weight matrix, shape (n, k), row-major transposed B.
        m: Number of activation rows, output rows.
        n: Number of weight rows, output columns.
        k: Reduction dimension shared by activation and weight.
        epilogue_fn: Value epilogue, used when `has_epilogue_fn` is set.
        compute_fn: Value compute epilogue, used when `has_compute_fn` is
            set.
    """
    var _m = Int(m)
    var _n = Int(n)
    var _k = Int(k)
    comptime assert small_m_k_chunk == 0 or small_m_static_k
    # The static-K small-M stage buffers every weight fragment through an
    # LDS tile, so a streaming load hint cannot apply on that path.
    comptime assert not (small_m_static_k and weight_non_temporal)
    # `act_wide_k` reshapes only the static-K small-M staging below; fail
    # fast on any other combination instead of silently ignoring the flag.
    comptime if act_wide_k:
        comptime assert (
            small_m_static_k
        ), "act_wide_k requires the static-K small-M path"
        comptime assert is_amd_gpu(), "act_wide_k is an AMDgfx K-to-lane map"
        comptime assert (
            a_type == .bfloat16 and b_type == .float32
        ), "act_wide_k is for the mixed bf16 x fp32 GEMV"
        comptime assert accum_type == .float32, "act_wide_k accumulates in fp32"
        comptime assert (
            small_m_k_chunk > 0
        ), "act_wide_k requires a chunked stage (small_m_k_chunk > 0)"
    comptime assert output.flat_rank == 2, "output must be of rank 2"
    comptime assert act.flat_rank == 2, "act must be of rank 2"
    comptime assert weight.flat_rank == 2, "weight must be of rank 2"

    # tile_m represents how many rows each thread will process of the output activation matrix
    # tile_n represents how many rows each thread will process of the weight matrix.
    # Nvidia vectorized load is 16B.
    comptime tile_k = simd_width * num_threads
    # The default grid is M-major (`(ceildiv(m, tile_m), ceildiv(n, tile_n))`):
    # consecutive linear block ids walk the M blocks of one weight row, which
    # spreads them across XCDs, so at small m each XCD misses the weight row
    # separately. `expert_major_grid` flips the launch to
    # `(ceildiv(n, tile_n), ceildiv(m, tile_m))`: the M blocks sharing a
    # weight row sit one full grid-x span apart, which keeps them on the
    # same XCD, and the second block's weight read hits L2 instead of paying
    # a second DRAM miss. Every launch site must pass the grid order that
    # matches this compile-time value.
    # which rows of the activation matrix each thread will process
    var tile_id_m = (
        block_idx.y if comptime (expert_major_grid) else block_idx.x
    ) * tile_m
    # which rows of the weight matrix each thread will process
    var tile_id_n = (
        block_idx.x if comptime (expert_major_grid) else block_idx.y
    ) * tile_n
    var tid = thread_idx.x
    var tile_w = tt_stack_allocation[
        dtype=b_type,
        address_space=.local,
        alignment=simd_width * size_of[b_type](),
    ](row_major[tile_n, simd_width]())
    # these are the partial accumlations for each thread this a matrix of values
    # since each thread will process a tile_m x tile_n partials of the output vector
    var acc = tt_stack_allocation[dtype=accum_type, address_space=.local](
        row_major[tile_m, tile_n]()
    ).fill(0)
    var iteration = 0
    comptime WeightVecType = SIMD[b_type, simd_width]

    # Phase closures shared by the PDL peel and the K loop, mirroring the
    # `_prefetch_weight_tiles` / `_complete_activation_tiles` split the
    # SM100 block-scaled matmul uses around its PDL wait. Both capture the
    # K-tile index immutably; `tile_w` and `acc` are mutated in place.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def _load_weight_frags(k_tile: Int) {mut tile_w, imm}:
        """Phase 1: load this K-tile's weight fragments into `tile_w`.

        Safe to call before the PDL wait: the weight operand is static
        across grids. Activations must not be loaded here.
        """
        var weight_tile = weight.tile[tile_n, tile_k](
            block_idx.x if comptime (expert_major_grid) else block_idx.y,
            k_tile,
        )
        comptime for i in range(tile_n):
            comptime if check_bounds_n:
                if i + tile_id_n >= _n:
                    continue
            comptime if is_amd_gpu():
                var b_vec = weight_tile.load[
                    simd_width, non_temporal=weight_non_temporal
                ]((i, thread_idx.x * simd_width))
                tile_w.store((i, Idx[0]), b_vec)
            else:
                var vec_weight_tile = weight_tile.vectorize[1, simd_width]()
                var b_vec = vec_weight_tile[i, thread_idx.x]
                tile_w.store((i, Idx[0]), b_vec)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def _consume_weight_frags(k_tile: Int) {mut acc, imm}:
        """Phase 2: load this K-tile's activation rows and dot them against
        the weight fragments `_load_weight_frags` staged in `tile_w`.

        Must run after the PDL wait when the activation is the
        predecessor's output. Same arithmetic and reduction order in both
        call sites, so results are bit-identical either way.
        """
        var act_tile = act.tile[tile_m, tile_k](
            block_idx.y if comptime (expert_major_grid) else block_idx.x,
            k_tile,
        )
        comptime for i in range(tile_m):
            comptime if check_bounds_m:
                if i + tile_id_m >= _m:
                    continue
            var act_vec = act_tile.vectorize[1, simd_width]()[i, thread_idx.x]

            # `act` is a_type, `tile_w` is b_type; keep each fragment in its
            # native element type so mixed A/B dtypes (e.g. bf16 activation
            # x fp32 router weight) need no unsafe reinterpretation.
            # `_dot_accum` widens both to accum_type unless both are bf16
            # (fused fdot2).
            var act_native = rebind[SIMD[a_type, simd_width]](act_vec)
            comptime for j in range(tile_n):
                var weight_native = rebind[SIMD[b_type, simd_width]](
                    tile_w.vectorize[1, simd_width]()[j, 0]
                )
                var local_accum = acc[i, j]
                local_accum = _dot_accum(act_native, weight_native, local_accum)
                acc[i, j] = local_accum

    # PDL weight prefetch: iteration 0's weight fragments issue before the
    # PDL wait; the activation -- the predecessor's output -- is consumed
    # only after it. CONTRACT: like the SM100 matmul's `prefetch_tiles_n`,
    # B must be a weight loaded straight from the checkpoint and never
    # written by a predecessor grid. A value the graph computes each call (a
    # cast, concat, derived parameter or sharded view) is not one. Callers
    # cannot disable PDL on this path (`_matmul_gpu` hard-codes the level
    # for GEMV), so the requirement is on the caller's graph.
    #
    # Gated to shapes where the peel measured as a win (B200, bf16, M=1
    # decode). The peel's HBM traffic scales with the grid: at wide N
    # thousands of blocks prefetch concurrently and contend with the
    # predecessor's tail. Wide-N shapes with shallow K regress (+2% to +14%
    # for N>=6144 at K<=5120, +14% for the 128256x4096 LM head), so they keep
    # the wait-first order. Narrow N (<=4096) keeps the earlier gate. Wide N
    # wins (-3% to -8%, up to N=28672) once K>=7168, i.e. 7+ K-iterations at
    # 128 threads, where the peeled iteration is a small share of the loop,
    # but only with a dynamic M, which is what graph launches pass. With a
    # static M the kernel already starts faster and the peel regresses most of
    # those shapes by +1.0 to +1.4 us (7168x16384 still wins). The bounds are
    # empirical (block count still varies with tile_n and M); `has_N` comes
    # from the caller's static shape.
    # NVIDIA-only: `wait_on_dependent_grids` lowers to nothing on other
    # targets, so the peel there would only reshuffle the K-loop schedule
    # (and shift `num_k_iters` parity) with no overlap to gain.
    comptime gemv_pdl_prefetch = gemv_split_k_pdl_prefetch_enabled[
        pdl_level,
        act.static_shape[0],
        output.static_shape[1],
        act.static_shape[1],
        a_type,
        b_type,
        target_is_nvidia=is_nvidia_gpu(),
    ]()
    # OVERLAP_AT_BEGINNING releases the dependent grid on entry, before this
    # grid's own wait: the dependent's wait still blocks until this grid has
    # completed and flushed its stores, so the release only decides when the
    # dependent is scheduled. It does not need this grid's predecessor to
    # finish first, so a GEMV -> GEMV chain overlaps all three launches.
    comptime release_on_entry = pdl_level == PDLLevel.OVERLAP_AT_BEGINNING

    # The weight is static, so a thread whose whole K slice fits in registers
    # loads all of it while the predecessor still runs.
    comptime static_k = act.static_shape[1]
    comptime prefetch_all = (
        prefetch_all_k
        and gemv_pdl_prefetch
        and not small_m_static_k
        and static_k > 0
        and static_k % tile_k == 0
    )
    comptime peeled_iters = static_k // tile_k if prefetch_all else 1

    comptime if pdl_level > PDLLevel.OFF:
        comptime if release_on_entry:
            launch_dependent_grids()

        comptime if prefetch_all:
            var tile_w_all = tt_stack_allocation[
                dtype=b_type,
                address_space=.local,
                alignment=simd_width * size_of[b_type](),
            ](row_major[peeled_iters * tile_n, simd_width]())
            comptime for it in range(peeled_iters):
                _load_weight_frags(it)
                comptime for i in range(tile_n):
                    tile_w_all.store(
                        (it * tile_n + i, Idx[0]),
                        tile_w.load[simd_width]((i, Idx[0])),
                    )

            wait_on_dependent_grids()

            comptime for it in range(peeled_iters):
                comptime for i in range(tile_n):
                    tile_w.store(
                        (i, Idx[0]),
                        tile_w_all.load[simd_width]((it * tile_n + i, Idx[0])),
                    )
                _consume_weight_frags(it)
            iteration = peeled_iters
        else:
            comptime if gemv_pdl_prefetch:
                if tid * simd_width < _k:
                    _load_weight_frags(0)

            wait_on_dependent_grids()

            comptime if gemv_pdl_prefetch:
                if tid * simd_width < _k:
                    _consume_weight_frags(0)
                    iteration = 1

    # Each thread sums local data in K.
    @inline(.always)
    def _k_iter_body() {mut iteration, mut tile_w, mut acc, imm}:
        """Single K-iteration: load weights, load activations, accumulate."""
        # Streaming is best when each weight is read once. Tiny-M router GEMV
        # launches one row block per M value, so those blocks should retain
        # and reuse the same weight rows instead.
        _load_weight_frags(iteration)
        _consume_weight_frags(iteration)

        iteration += 1

    comptime if small_m_static_k:
        comptime assert is_amd_gpu()
        # The staged weight loads below walk tile_n weight rows per block
        # with no bounds guard, so a launch whose N-tail would need
        # `check_bounds_n` must not take this path.
        comptime assert (
            not check_bounds_n or tile_n == 1
        ), "static-K staging needs N % tile_n == 0"
        comptime static_k = act.static_shape[1]
        comptime assert static_k > 0 and static_k % tile_k == 0
        # K columns each lane owns per staged block. `act_wide_k` doubles it
        # so a bf16 activation row is one 16 B load per block (against two
        # adjacent 16 B weight loads per lane) instead of one 8 B load per
        # 4-K fragment; the wider map halves the activation VMEM
        # instructions and address registers of a block.
        comptime lane_k = (2 * simd_width) if act_wide_k else simd_width
        comptime frag_k = lane_k * num_threads
        comptime k_iters = static_k // frag_k
        comptime if act_wide_k:
            comptime assert (
                static_k % frag_k == 0
            ), "act_wide_k needs K divisible by 2 * simd_width * num_threads"
        # Per-row SIMD accumulator over the lane's K window: position l
        # holds the partial for K offsets l and l + simd_width of the
        # lane's `lane_k` consecutive K. Read only on the `act_wide_k` map;
        # it must sit at this scope so the shared staging loops and the
        # fold below can reach it. With tile_n > 1 each weight row keeps
        # its own accumulator, so the per-(m, n) summation order is
        # identical to the tile_n == 1 launch.
        var acc_wide = tt_stack_allocation[
            dtype=accum_type, address_space=.local
        ](row_major[tile_m, tile_n, simd_width]()).fill(0)

        @inline(.always)
        def _accum_wide_row(
            i: Int,
            j: Int,
            act_vec: SIMD[a_type, lane_k],
            weight_vec: SIMD[b_type, lane_k],
        ) {mut acc_wide}:
            var acc_row = acc_wide.load[simd_width]((i, j, Idx[0]))
            comptime for g in range(lane_k // simd_width):
                acc_row += (
                    act_vec.slice[simd_width, offset=g * simd_width]().cast[
                        accum_type
                    ]()
                    * weight_vec.slice[
                        simd_width, offset=g * simd_width
                    ]().cast[accum_type]()
                )
            acc_wide.store((i, j, Idx[0]), acc_row)

        comptime if small_m_k_chunk > 0:
            comptime assert small_m_k_chunk in (1, 2)
            comptime assert k_iters % small_m_k_chunk == 0
            comptime num_chunks = k_iters // small_m_k_chunk
            var weights = tt_stack_allocation[
                dtype=b_type, address_space=.local
            ](row_major[2 * small_m_k_chunk, tile_n, lane_k]())
            var activations = tt_stack_allocation[
                dtype=a_type, address_space=.local
            ](row_major[2 * small_m_k_chunk, tile_m, lane_k]())
            comptime for phase in range(num_chunks + 1):
                comptime if phase < num_chunks:
                    comptime for j in range(small_m_k_chunk):
                        comptime q = phase * small_m_k_chunk + j
                        comptime slot = (phase % 2) * small_m_k_chunk + j
                        comptime for jn in range(tile_n):
                            var weight_tile = weight.tile[1, frag_k](
                                tile_id_n + jn,
                                q,
                            )
                            weights.store(
                                (slot, jn, Idx[0]),
                                weight_tile.load[lane_k, non_temporal=False](
                                    (0, tid * lane_k)
                                ),
                            )
                        comptime for i in range(tile_m):
                            var row = min(tile_id_m + i, _m - 1)
                            var act_tile = act.tile[1, frag_k](row, q)
                            var act_vec = act_tile.vectorize[1, lane_k]()[
                                0, tid
                            ]
                            activations.store((slot, i, Idx[0]), act_vec)
                comptime if phase > 0:
                    comptime for j in range(small_m_k_chunk):
                        comptime slot = ((phase - 1) % 2) * small_m_k_chunk + j
                        comptime for jn in range(tile_n):
                            var weight_vec = rebind[SIMD[b_type, lane_k]](
                                weights.load[lane_k]((slot, jn, 0))
                            )
                            comptime for i in range(tile_m):
                                var act_vec = rebind[SIMD[a_type, lane_k]](
                                    activations.load[lane_k]((slot, i, 0))
                                )
                                comptime if act_wide_k:
                                    _accum_wide_row(i, jn, act_vec, weight_vec)
                                else:
                                    acc[i, jn] = _dot_accum(
                                        act_vec, weight_vec, acc[i, jn]
                                    )
        else:
            var weights = tt_stack_allocation[
                dtype=b_type, address_space=.local
            ](row_major[k_iters, tile_n, lane_k]())
            var activations = tt_stack_allocation[
                dtype=a_type, address_space=.local
            ](row_major[k_iters, tile_m, lane_k]())
            comptime for q in range(k_iters):
                comptime for jn in range(tile_n):
                    var weight_tile = weight.tile[1, frag_k](
                        tile_id_n + jn,
                        q,
                    )
                    weights.store(
                        (q, jn, Idx[0]),
                        weight_tile.load[lane_k, non_temporal=False](
                            (0, tid * lane_k)
                        ),
                    )
                comptime for i in range(tile_m):
                    var row = min(tile_id_m + i, _m - 1)
                    var act_tile = act.tile[1, frag_k](row, q)
                    var act_vec = act_tile.vectorize[1, lane_k]()[0, tid]
                    activations.store((q, i, Idx[0]), act_vec)

            comptime for q in range(k_iters):
                comptime for jn in range(tile_n):
                    var weight_vec = rebind[SIMD[b_type, lane_k]](
                        weights.load[lane_k]((q, jn, 0))
                    )
                    comptime for i in range(tile_m):
                        var act_vec = rebind[SIMD[a_type, lane_k]](
                            activations.load[lane_k]((q, i, 0))
                        )
                        comptime if act_wide_k:
                            _accum_wide_row(i, jn, act_vec, weight_vec)
                        else:
                            acc[i, jn] = _dot_accum(
                                act_vec, weight_vec, acc[i, jn]
                            )
        # Keep every row's loads and FMAs ahead of the row reductions; without
        # this the scheduler sinks later rows' loads past earlier reductions
        # and the kernel pays several full load round trips. Scoped to
        # tile_m <= 4: pinning the 8-row staged fragments ahead of the
        # reductions pushes the kernel past the 128-VGPR occupancy cliff,
        # so 8-row launches keep the default schedule.
        comptime if tile_m <= 4:
            schedule_barrier()
        comptime if act_wide_k:
            # One reduction per (row, weight row) after every K block is
            # consumed -- the scalar per-thread partial the cross-lane
            # stage below expects.
            comptime for i in range(tile_m):
                comptime for jn in range(tile_n):
                    acc[i, jn] = acc_wide.load[simd_width](
                        (i, jn, Idx[0])
                    ).reduce_add()
    elif unroll_factor == 1:
        # Simple loop — no ceildiv, no main_iters/remainder split.
        # Produces minimal PTX with fewest registers on NVIDIA. Under PDL the
        # peeled iteration 0 above already ran, so start at the next tile.
        comptime k_first = (
            tile_k * peeled_iters if pdl_level > PDLLevel.OFF
            and gemv_pdl_prefetch else 0
        )
        for _ in range(tid * simd_width + k_first, _k, tile_k):
            _k_iter_body()
    else:
        # Unrolled loop for ILP — comptime for duplicates the body.
        var k_start = tid * simd_width
        var num_k_iters = ceildiv(_k - k_start, tile_k) if _k > k_start else 0
        comptime if pdl_level > PDLLevel.OFF and gemv_pdl_prefetch:
            # Iteration 0 was peeled around the PDL wait. Clamp at 0: a
            # thread with no K columns participates in neither the peel nor
            # this loop.
            num_k_iters = max(num_k_iters - peeled_iters, 0)
        var main_iters = align_down(num_k_iters, unroll_factor)

        # Main unrolled loop.
        for _outer in range(0, main_iters, unroll_factor):
            comptime for _u in range(unroll_factor):
                _k_iter_body()

        # Remainder iterations (at most unroll_factor - 1).
        for _rem in range(main_iters, num_k_iters):
            _k_iter_body()

    # Warps are arranged along K.
    comptime k_warp_num = num_threads // WARP_SIZE
    var warp_id = warp_id()
    var lane_id = lane_id()
    var shmem = tt_stack_allocation[dtype=accum_type, address_space=.shared](
        row_major[1, tile_m * tile_n * k_warp_num]()
    )

    # Each warp sums across its threads and stages results in shared memory.
    # Shared memory data is row mojor (num_warps, tile_m, tile_n) stored in 1D.
    comptime for mi in range(tile_m):
        comptime for ni in range(tile_n):
            var val = warp.sum(acc[mi, ni])
            if lane_id == 0:
                shmem[0, mi * tile_n + ni + warp_id * tile_m * tile_n] = val
    barrier()
    # Sum across warps' results in shared memory then output (vectorized in N).
    for mid in range(tid, tile_m, num_threads):
        var vals = SIMD[accum_type, tile_n]()

        comptime for jj in range(k_warp_num):
            comptime for ni in range(tile_n):
                vals[ni] += shmem[0, jj * tile_m * tile_n + mid * tile_n + ni]

        var row = tile_id_m + mid
        var col = tile_id_n

        # The grid covers ceildiv(m, tile_m) * tile_m rows, so the last
        # block's tail rows fall outside the output when m % tile_m != 0.
        comptime if check_bounds_m:
            if row >= _m:
                continue

        comptime if check_bounds_n:
            comptime for ni in range(tile_n):
                if col + ni < _n:
                    comptime if has_epilogue_fn:
                        epilogue_fn[c_type, 1, alignment=1](
                            (row, col + ni), vals[ni].cast[c_type]()
                        )
                    else:
                        var out = vals[ni].cast[c_type]()
                        comptime if has_compute_fn:
                            out = compute_fn[c_type, 1, alignment=1](
                                (row, col + ni), out
                            )
                        output[row, col + ni] = out
        else:
            comptime if has_epilogue_fn:
                epilogue_fn[c_type, tile_n, alignment=1](
                    (row, col), vals.cast[c_type]()
                )
            else:
                var out = vals.cast[c_type]()
                comptime if has_compute_fn:
                    out = compute_fn[c_type, tile_n, alignment=1](
                        (row, col), out
                    )
                comptime for ni in range(tile_n):
                    output[row, col + ni] = out[ni]

    comptime if pdl_level > PDLLevel.OFF and not release_on_entry:
        launch_dependent_grids()


def router_gate_use_mixed_gemv(m: Int, max_m: Int = 64) -> Bool:
    """Returns whether runtime `m` should take the fused mixed router GEMV.

    Only tiny-M (decode) rows use the single-launch mixed GEMV. `m == 0`
    (graph-capture warmup) takes neither path, and large `m` (prefill) must fall
    back to cast + fp32 matmul to preserve the baseline's performance.

    Args:
        m: The runtime row count of the router-gate activation.
        max_m: The largest `m` that still takes the fused path. The default is
            the MI355X (gfx950) window.

    Returns:
        True if the fused mixed GEMV should be launched for this `m`.
    """
    return m > 0 and m <= max_m


# Cold-weight launch tables for the SM100 router gate, one per gate shape,
# swept on B200 over every legal `gemv_split_k` config against a cold ring of 47
# layer weights -- how a decode step's own layers evict each other.
#
# `tile_m * tile_n` decides how often a launch re-reads an operand -- the weight
# once per row block (`m / tile_m`), the activation once per weight-row group
# (`n / tile_n`) -- and it is also all the accumulators a thread holds, so the
# table trades re-read traffic against the launch's parallelism. `unroll_factor`
# drops to 1 where the K loop's two-iteration unroll spilled a wide tile's
# accumulators.
#
# A row only covers a row count its `tile_m` divides, because that is what lets
# the launch skip `check_bounds_m`: the guard sits in the innermost K loop and
# costs a wide tile more than its extra reuse earns (2.0 us of a 13.2 us launch
# at 64 rows -- one band, guard on against off, not two bands' wall times).
# `_sm100_router_gate_band` takes the first row of the gate's shape
# that covers `m` and divides it, so a decode step's multiple-of-8 row count
# runs unguarded. A row count no row divides takes the first row that is allowed
# to run guarded (the `guarded` column), and a count above every row takes the
# shape's last band with the guard on. A row is allowed to run guarded only
# where that measured at least as fast as the alternative band, so the launcher
# compiles a guarded variant for those rows alone.
#
# `False` is MiniMax-M3's `[128, 6144]` gate and every other gate shape. Its
# bands are the ones this launcher shipped with -- `(1, 1)` to 8 rows, `(4, 1)`
# to 24, `(4, 2)` to 32, `(8, 2)` above -- for every row count, with the guard
# dropped wherever a `tile_m` divides the count. `(4, 1)` and `(4, 2)` keep the
# guard for the counts they do not divide because they are much faster there
# than the `(8, 2)` fallback: at 9 rows 6.8 us against 9.6, at 25 7.1 against
# 9.8 (measured in `max/kernels/benchmarks/gpu/linalg/bench_router_gate_gemv_mimo`).
# With the whole weight slice loaded above the PDL wait
# (`_SM100_ROUTER_GATE_PREFETCH_ALL_K`), every block of a launch has to be
# resident at once for the loads to overlap the predecessor, so 5 to 16 rows
# take `(2, 1)`: at 8 rows 3.06 us against 3.76 for `(1, 1)` and at 16 4.53
# against 4.99 for `(4, 1)` (a `[128, 6144]` gate on B200).
# `True` is MiMo-V2.6-Flash's `[256, 4096]` gate, which wants a far wider tile
# at every row count: against the `[128, 6144]` bands the same launcher runs 8%
# faster at c1's 8 rows, 11% at 32, 18% at 64 and 21% at 128 (same bench). Its
# rows are keyed to the decode row counts a batch of requests reaches. `(1, 1)`
# covers 2 and 3 rows, where the `(8, 4)` fallback measured 6.0 and 6.7 us
# against 3.5 and 3.8, and `(4, 1)` keeps the guard to 16 rows because it beats
# that fallback there: 5.3 us against 9.1 at 6 rows, 5.6 against 11.3 at 9.
# GLM-5.3-Flash's bf16 `[288, 4096]` gate takes the `True` rows as well:
# against the `False` ones it runs 9% faster at 4 rows, 27% at 6, 40% at 24,
# 25% at 64 and 10% at 96 and 128, and the same at 16 (each launch replayed
# from a device graph over a cold ring of layer weights).
# Counts from 17 to 63 that no row covering them divides take the guarded
# `(8, 4)` fallback, which measured 11.2 us at 20 rows and 12.7 at 36, where
# `(4, 2)` ran 6.0 and 8.6; `(4, 2)` has no row there because one would also
# move counts that run unguarded today, such as 40.
#
# Rows are `(gate shape, max_m, _SM100_ROUTER_GATE_BANDS index, guarded)`, one
# band index per row. A shape lists the wide rows it wants first and the band it
# falls back to last, so a row count no row divides still gets a band that
# behaves there.
comptime _SM100_ROUTER_GATE_PREFETCH_ALL_K = get_defined_bool[
    "ROUTER_GATE_PREFETCH_ALL_K", True
]()
"""Whether the `[128, 6144]`-shaped SM100 router-gate bands load the thread's
whole weight slice above the PDL wait (see `prefetch_all_k`): one 16 B
fragment per weight row per 1024 of K, 48 registers at `[128, 6144]`. The wide
shapes keep the one-tile peel; they are not measured with it. The Moka
component is `Kernels/moka/kernels/moka_moe/router_gate_plan.mojo`."""
comptime _SM100_ROUTER_GATE_BANDS = (
    (1, 1, 256, 1),
    (4, 1, 256, 1),
    (4, 2, 256, 2),
    (8, 2, 256, 2),
    (8, 4, 256, 1),
    (16, 4, 256, 1),
    (2, 1, 256, 1),
)
comptime _SM100_ROUTER_GATE_ROWS = (
    (False, 4, 0, False),
    (False, 16, 6, True),
    (False, 24, 1, True),
    (False, 32, 2, True),
    (False, 128, 3, True),
    (True, 3, 0, False),
    (True, 16, 1, True),
    (True, 32, 3, False),
    (True, 64, 5, False),
    (True, 128, 4, True),
)


def _sm100_router_gate_has_guarded_band[wide: Bool]() -> Bool:
    """Returns whether this gate's shape lists a row allowed to run guarded.

    The band walk's fallback is the shape's last such row, so a shape without
    one would launch band 0 for every row count above its last row. The walk
    asserts this, so a table edit cannot take its own fallback away.

    Parameters:
        wide: Whether the gate takes the `[256, 4096]` shape's own rows
            rather than the `[128, 6144]` bands the launcher shipped with.

    Returns:
        True when the shape has at least one row that may run guarded.
    """
    comptime for i in range(len(_SM100_ROUTER_GATE_ROWS)):
        comptime row = _SM100_ROUTER_GATE_ROWS[i]
        comptime if row[0] == wide and row[3]:
            return True
    return False


def _sm100_router_gate_bands_distinct[wide: Bool]() -> Bool:
    """Returns whether this gate's shape gives every row its own band index.

    The launch walk finds a band's row by index and takes the guard from it, so
    two rows sharing an index could send an indivisible row count through an
    unguarded launch.

    Parameters:
        wide: Whether the gate takes the `[256, 4096]` shape's own rows
            rather than the `[128, 6144]` bands the launcher shipped with.

    Returns:
        True when no two rows of the shape share a band index.
    """
    comptime for i in range(len(_SM100_ROUTER_GATE_ROWS)):
        comptime for j in range(i + 1, len(_SM100_ROUTER_GATE_ROWS)):
            comptime a = _SM100_ROUTER_GATE_ROWS[i]
            comptime b = _SM100_ROUTER_GATE_ROWS[j]
            comptime if a[0] == wide and b[0] == wide and a[2] == b[2]:
                return False
    return True


def _sm100_router_gate_band[wide: Bool](m: Int) -> Int:
    """Returns the index in `_SM100_ROUTER_GATE_BANDS` this row count takes.

    The first row of this gate's shape that covers `m` and whose `tile_m`
    divides it wins, so the launch can drop its row guard. A row count no row
    divides takes the first row allowed to run guarded, and a count above every
    row keeps the band of the shape's last guarded row -- which both shapes are
    required to keep, by the assert below.

    Parameters:
        wide: Whether the gate takes the `[256, 4096]` shape's own rows
            rather than the `[128, 6144]` bands the launcher shipped with.

    Args:
        m: The runtime row count of the router-gate activation.

    Returns:
        The index of the launch band for `m`.
    """
    comptime assert (
        _sm100_router_gate_has_guarded_band[False]()
        and _sm100_router_gate_has_guarded_band[True]()
    ), (
        "router gate: a shape's rows list no band allowed to run guarded, so a"
        " row count the table does not cover would launch band 0"
    )
    comptime assert (
        _sm100_router_gate_bands_distinct[False]()
        and _sm100_router_gate_bands_distinct[True]()
    ), (
        "router gate: two rows of one shape share a band index, so the launch"
        " walk could take the guard from the wrong row"
    )
    comptime for i in range(len(_SM100_ROUTER_GATE_ROWS)):
        comptime row = _SM100_ROUTER_GATE_ROWS[i]
        comptime if row[0] == wide:
            if m <= row[1] and m % _SM100_ROUTER_GATE_BANDS[row[2]][0] == 0:
                return row[2]
    # Overwritten by every guarded row, so it ends as the band a row count
    # above the whole shape takes.
    var band = 0
    comptime for i in range(len(_SM100_ROUTER_GATE_ROWS)):
        comptime row = _SM100_ROUTER_GATE_ROWS[i]
        comptime if row[0] == wide and row[3]:
            if m <= row[1]:
                return row[2]
            band = row[2]
    return band


@fieldwise_init
struct _RouterGateGemvConfig(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """One `gemv_split_k` launch configuration of an AMD router-gate band.

    Fields mirror `gemv_split_k`'s tiling parameters; see its docstring for
    what each controls. Returned by `_amd_router_gate_896x7168_config`.
    """

    var tile_m: Int
    var tile_n: Int
    var num_threads: Int
    var unroll_factor: Int
    var weight_non_temporal: Bool
    var small_m_static_k: Bool
    var small_m_k_chunk: Int
    var expert_major_grid: Bool
    var act_wide_k: Bool


# Cold-weight launch table for the `[896, 7168]` router gate (Kimi K3) on
# MI355X, swept over every legal `gemv_split_k` config against a cold
# >512 MiB weight ring. Rows are `(max_m, tile_m, tile_n, num_threads,
# unroll_factor, weight_non_temporal, small_m_static_k, small_m_k_chunk,
# expert_major_grid, act_wide_k)`, ordered by ascending `max_m`; the
# first row whose `max_m` covers `m` wins.
# `_amd_router_gate_896x7168_config` is the single source of truth for that
# walk: the launcher dispatches on its answer, and the tests pin its
# per-band output, so table and launch cannot drift apart.
#
# `tile_m` follows the row-block decomposition wasting the fewest dead
# tail rows (tail rows still cost full loads and FMAs): tm2 covers m=2..6,
# tm4 m=7..12, tm8 m=13..32, and m=33..64 pairs tile_n=4 with tm4.
# `m == 1` streams the weight (no row reuse to trade for streaming loss).
# The `expert_major_grid` bands and the `act_wide_k` flags won on cold
# weights: the wide-K map (each lane owns 8 consecutive K, one 16 B
# activation load per block, one SIMD-accumulator fold per row) cuts the
# per-wave VMEM instructions by a third to a half and runs 8% to 18%
# faster at every measured m >= 3. Its chunk must divide the 7 wide
# K-blocks, so those rows stage one block per phase. `unroll_factor` is
# dead on the `small_m_static_k` rows -- that path fully unrolls its K walk
# -- but stays in the tuple because the fields mirror `gemv_split_k`'s
# parameters.
comptime _AMD_ROUTER_GATE_896X7168_TABLE = (
    (1, 1, 1, 256, 2, True, False, 0, False, False),
    (6, 2, 1, 128, 2, False, True, 1, True, True),
    (12, 4, 1, 128, 2, False, True, 1, True, True),
    (32, 8, 1, 128, 2, False, True, 1, True, True),
    (64, 4, 4, 128, 2, False, False, 0, False, False),
)

# Config for `m` above the last band, never reached through
# `moe.router.gate.mixed.gemv` (which caps at `m <= 64`): the wide-N launch.
comptime _AMD_ROUTER_GATE_896X7168_FALLBACK = _RouterGateGemvConfig(
    1, 4, 128, 2, False, False, 0, False, False
)

# Cold-weight launch table for the same `[896, 7168]` gate with a bf16
# weight (KERN-3967): the checkpoint's own storage. Rows mirror the fp32
# table's band edges, with two differences the dtype forces:
#   - `act_wide_k` is off everywhere: the wide-K map's comptime contract pins
#     the fp32 weight (its 16 B activation load buys nothing at bf16, where the
#     default map already loads 16 B of activation per lane), and at the bf16
#     8-wide load its `lane_k = 2 * simd_width = 16` does not tile K=7168 at
#     128 threads (7168 % 2048 != 0).
#   - the m == 1 streaming row keeps the 4-wide load (`simd_width` 4): the
#     row is byte-bound and the 4-wide bf16 arm already wins it (4.98 us vs
#     the fp32 row's 6.08); the 8-wide variant was never measured ahead
#     there.
# Every static-K band takes the 8-wide load (16 B of bf16 weight per lane):
# at 4 wide the weight loads halve to 8 B and the bands go issue-bound
# (measured: M=32 regresses 13% on the 4-wide bf16 arm against the fp32
# original).
#
# The rows below are the bf16 sweep winners (cold >512 MiB ring,
# device-graph replay, fp64 oracle per cell, M=1 canary clean in every
# run). The band edges keep the fp32 table's split; the configs do not:
#   - every static-K band pairs tile_n=2: each CTA stages and FMA's its
#     activation rows once against two weight fragments, halving the
#     activation vector-memory work every weight-row CTA repeats. At M=32
#     tm8/tn2 measures 14.82 us against tm8/tn1's 20.36 (-27%), and it wins
#     every screened m in 2..32 (tm2/tn2 -3..-5%, tm4/tn2 -4..-9%).
#   - the m == 33..64 band moves from the generic tile_n=4 pair to the
#     static-K staged path with the same tiling (chunk 1, expert-major
#     grid): 15.73/18.79/22.33 us at m=33/48/64 against the generic row's
#     22.33/24.16/25.60.
# Wider tile_n (4) and deeper tile_m (16, 32) measured worse at bf16
# (tm16/tn2 17.00 at M=32, tm8/tn4 15.86, tm32 23-30), as did 64-thread
# variants below m=25; the swept space is exhausted around these rows.
comptime _AMD_ROUTER_GATE_896X7168_BF16_TABLE = (
    (1, 1, 1, 256, 2, True, False, 0, False, False, 4),
    (6, 2, 2, 128, 2, False, True, 1, True, False, 8),
    (12, 4, 2, 128, 2, False, True, 1, True, False, 8),
    (32, 8, 2, 128, 2, False, True, 1, True, False, 8),
    (64, 4, 4, 128, 2, False, True, 1, True, False, 8),
)

comptime _AMD_ROUTER_GATE_896X7168_BF16_FALLBACK = _RouterGateGemvConfig(
    1, 4, 128, 2, False, False, 0, False, False
)


def _amd_router_gate_896x7168_bf16_simd_width(m: Int) -> Int:
    """Returns the per-band vector load width of the bf16-weight table at `m`.

    8 (one 16 B bf16 load per lane) on every band but the 256-thread
    streaming row, which keeps the measured 4-wide winner. Exposed so the
    tests can pin the load width per band alongside the config fields.
    """
    comptime for i in range(len(_AMD_ROUTER_GATE_896X7168_BF16_TABLE)):
        comptime row = _AMD_ROUTER_GATE_896X7168_BF16_TABLE[i]
        if m <= row[0]:
            return row[10]
    return 8


def _amd_router_gate_896x7168_bf16_row_config[
    i: Int
]() -> _RouterGateGemvConfig:
    """Returns the launch config of bf16 table row `i`, without its `max_m` key.
    """
    comptime row = _AMD_ROUTER_GATE_896X7168_BF16_TABLE[i]
    return _RouterGateGemvConfig(
        row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]
    )


def _amd_router_gate_896x7168_bf16_config(m: Int) -> _RouterGateGemvConfig:
    """Returns the cold-weight MI355X launch config for the `[896, 7168]`
    router-gate BF16 weight at this row count.

    Band edges mirror the fp32 table (`_amd_router_gate_896x7168_config`);
    the per-band configs are the bf16 re-sweep winners and differ from the
    fp32 rows (see `_AMD_ROUTER_GATE_896X7168_BF16_TABLE`).

    Args:
        m: The runtime row count of the router-gate activation.

    Returns:
        The launch config for `m`; `m` above the fused window still returns a
        valid wide-N config (the m > 64 fallback).
    """
    comptime for i in range(len(_AMD_ROUTER_GATE_896X7168_BF16_TABLE)):
        comptime row = _AMD_ROUTER_GATE_896X7168_BF16_TABLE[i]
        if m <= row[0]:
            return _amd_router_gate_896x7168_bf16_row_config[i]()
    return _AMD_ROUTER_GATE_896X7168_BF16_FALLBACK


def _amd_router_gate_896x7168_row_config[i: Int]() -> _RouterGateGemvConfig:
    """Returns the launch config of table row `i`, without its `max_m` key."""
    comptime row = _AMD_ROUTER_GATE_896X7168_TABLE[i]
    return _RouterGateGemvConfig(
        row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]
    )


def _amd_router_gate_896x7168_config(m: Int) -> _RouterGateGemvConfig:
    """Returns the cold-weight MI355X launch config for the `[896, 7168]`
    router-gate weight at this row count.

    The production regime is cold weights: 92 router gates x 25.7 MB fp32 per
    step never stay cache-resident, so the bands are keyed on that regime
    (streaming first-row loads at m == 1, static-K staging above). The
    `[128, 6144]` router gate keeps the N=128 sweep config instead and never
    reads this table.

    Args:
        m: The runtime row count of the router-gate activation.

    Returns:
        The launch config for `m`; `m` above the fused window still returns a
        valid wide-N config (the m > 64 fallback).
    """
    comptime for i in range(len(_AMD_ROUTER_GATE_896X7168_TABLE)):
        comptime row = _AMD_ROUTER_GATE_896X7168_TABLE[i]
        if m <= row[0]:
            return _amd_router_gate_896x7168_row_config[i]()
    return _AMD_ROUTER_GATE_896X7168_FALLBACK


def router_gate_mixed_gemv[
    b_type: DType,
    static_N: Int,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
](
    c: TileTensor[.float32, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[.bfloat16, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int,
    n: Int,
    k: Int,
    ctx: DeviceContext,
) raises:
    """Launches the mixed bf16-activation router-gate GEMV.

    Fuses the standalone bf16→fp32 activation cast into the router GEMV: `a` is
    loaded as bf16 and widened to fp32 in registers, then dotted against the
    weight `b` (`c = a @ b^T`) in a single launch. `b` is fp32 (MiniMax-M3 on
    MI355X and SM100; the Kimi K3 router's legacy fp32 gate) or bf16 (the K3
    checkpoint's own gate storage). MiniMax-M3 uses this path on MI355X and on
    SM100, and the Kimi K3 router on gfx950.

    Because bf16→fp32 widening is lossless and the reduction structure matches
    `gemv_split_k`, the result is bit-identical to the `gemv_split_k` of the
    same operand dtypes at the same launch config over a pre-cast activation
    -- except on `act_wide_k` bands (see the `[896, 7168]` table above), where
    each lane owns 8 consecutive K and the row folds a SIMD accumulator once:
    still fp32 arithmetic over exactly the widened bf16, but a different
    summation order from the plain GEMV.

    The MI355X (gfx950 / CDNA4) launch config is the cache-busting sweep winner
    for the `N=128, K=6144` router-gate shape: `simd_width=4, tile_m=1,
    128 threads, unroll=2`, with `tile_n=2` at `M<=16` and `tile_n=4` above,
    and the weight kept cache-resident (`weight_non_temporal=False`) so the
    per-row-block weight rereads hit L2 — the same cache policy the merged
    KERN-3219 fp32 router path selects. The wide `[896, 7168]` router gate
    instead dispatches through the cold-weight band table
    `_amd_router_gate_896x7168_config`: its 92 x 25.7 MB fp32 weights are
    never cache-resident at decode, so the per-band winners differ
    (streaming loads at `m == 1`, static-K staging above).

    The SM100 config keeps the 256-thread, `simd_width=4` K split of the
    standard fp32 router dispatch, so every row is bit-identical to that path
    at the same `M <= 64`. Above 64 this launch keeps IEEE fp32 arithmetic,
    while the standard dispatch uses TF32 tensor cores. Larger `tile_m * tile_n`
    reuses each weight and activation load across more outputs, which cuts the
    L2 traffic that bounds this launch (the weight is re-read once per row
    block, the activation once per weight-row group), at the price of a longer
    warp-reduce tail; the tiling is the B200 sweep winner per gate shape and
    `M` bucket, held in `_SM100_ROUTER_GATE_ROWS`.

    On SM100, `b` must be initialized before execution and remain unchanged:
    the kernel prefetches its first weight tile before waiting for dependent
    grids. A weight produced by a PDL predecessor is unsupported.

    Parameters:
        b_type: Weight element type (fp32 or bf16).
        static_N: Static output width (weight rows / expert count). Selects the
            `check_bounds_n` guard at compile time.
        c_layout: Layout of the fp32 output tensor.
        a_layout: Layout of the bf16 activation tensor.
        b_layout: Layout of the weight tensor.
        c_engine: Engine of the fp32 output tensor.
        a_engine: Engine of the bf16 activation tensor.
        b_engine: Engine of the weight tensor.

    Args:
        c: Output `[M, N]` fp32 tensor.
        a: Activation `[M, K]` bf16 tensor.
        b: Weight `[N, K]` fp32 or bf16 tensor (transpose_b layout).
        m: Runtime row count (`M`). The router window is `M<=64` on MI355X
            and `M<=128` on SM100.
        n: Output width (`N`).
        k: Contraction dim (`K`).
        ctx: The device context.
    """
    # A 16 B vector load per operand: 4 elements of an fp32 weight, 8 of a
    # bf16 one. The bf16 arm's static-K bands MUST take the 8-wide load: at
    # 4 the weight loads halve to 8 B and those bands go issue-bound
    # (measured: M=32 regresses 13% on the 4-wide bf16 arm against the
    # fp32 original). The 256-thread streaming row keeps its measured
    # 4-wide winner: the row is byte-bound and the 4-wide bf16 arm
    # already wins it.
    comptime default_simd_width = 16 // size_of[b_type]()
    # Empty-launch guard: a graph-capture warmup can call the router with M==0
    # (and N is never 0 for a real gate); skip the launch so no block reads or
    # writes past the zero-length buffers.
    if m == 0 or n == 0:
        return

    @__allow_legacy_any_origin_fields
    def _launch[
        tile_m: Int,
        tile_n: Int,
        num_threads: Int,
        unroll_factor: Int,
        pdl_level: PDLLevel,
        weight_non_temporal: Bool = False,
        small_m_static_k: Bool = False,
        small_m_k_chunk: Int = 0,
        expert_major_grid: Bool = False,
        act_wide_k: Bool = False,
        simd_width: Int = default_simd_width,
        check_bounds_m: Bool = tile_m > 1,
        prefetch_all_k: Bool = False,
    ]() raises {imm}:
        comptime kernel = gemv_split_k[
            DType.float32,
            DType.bfloat16,
            b_type,
            c_layout,
            a_layout,
            b_layout,
            c_engine,
            a_engine,
            b_engine,
            simd_width=simd_width,
            tile_m=tile_m,
            tile_n=tile_n,
            num_threads=num_threads,
            unroll_factor=unroll_factor,
            weight_non_temporal=weight_non_temporal,
            check_bounds_m=check_bounds_m,
            check_bounds_n=static_N % tile_n != 0,
            pdl_level=pdl_level,
            small_m_static_k=small_m_static_k,
            small_m_k_chunk=small_m_k_chunk,
            expert_major_grid=expert_major_grid,
            act_wide_k=act_wide_k,
            prefetch_all_k=prefetch_all_k,
        ]
        comptime if not expert_major_grid:
            # The M-major grid walks the weight rows in grid.y, capped at
            # 65535 blocks on every supported target -- the same limit
            # `_is_amd_small_m_gemv` asserts for its route. `n` is
            # `static_N` at every call site of this launcher.
            comptime assert (
                static_N <= 65535
            ), "router gate N exceeds the grid.y block limit"
        # The grid order is part of the kernel's compile-time contract
        # (`expert_major_grid` swaps which block axis walks the weight rows).
        var grid = (ceildiv(n, tile_n), ceildiv(m, tile_m)) if comptime (
            expert_major_grid
        ) else (ceildiv(m, tile_m), ceildiv(n, tile_n))
        ctx.enqueue_function[kernel](
            c,
            a,
            b,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=pdl_launch_config(
                grid_dim=grid,
                block_dim=num_threads,
                pdl_level=pdl_level,
            ),
        )

    comptime if ctx.target.is_amd_gpu():
        comptime static_K = type_of(a).static_shape[1]
        comptime if static_N == 896 and static_K == 7168:
            # Cold-weight bands for the wide [896, 7168] router gate; the
            # per-band winners differ from the warm-cache N=128 sweep
            # below. The config function is the single source of truth:
            # match its answer against the comptime table rows to pick
            # the launch. The bf16 weight walks its own table (the
            # dtype forces different flags and load widths; see
            # `_AMD_ROUTER_GATE_896X7168_BF16_TABLE`).
            comptime is_bf16_weight = b_type == .bfloat16
            var cfg = _amd_router_gate_896x7168_bf16_config(
                m
            ) if is_bf16_weight else _amd_router_gate_896x7168_config(m)
            comptime bf16_rows = _AMD_ROUTER_GATE_896X7168_BF16_TABLE
            comptime f32_rows = _AMD_ROUTER_GATE_896X7168_TABLE
            comptime if is_bf16_weight:
                # The config struct does not carry `simd_width`, so two rows
                # could share a config and differ in width; both the config
                # walk above and this dispatch take the FIRST matching row,
                # so the launch always uses the matched row's width.
                comptime for i in range(len(bf16_rows)):
                    comptime row = bf16_rows[i]
                    comptime row_cfg = _amd_router_gate_896x7168_bf16_row_config[
                        i
                    ]()
                    if cfg == row_cfg:
                        _launch[
                            row_cfg.tile_m,
                            row_cfg.tile_n,
                            row_cfg.num_threads,
                            row_cfg.unroll_factor,
                            PDLLevel.OFF,
                            row_cfg.weight_non_temporal,
                            row_cfg.small_m_static_k,
                            row_cfg.small_m_k_chunk,
                            row_cfg.expert_major_grid,
                            row_cfg.act_wide_k,
                            row[10],
                        ]()
                        return
            else:
                comptime for i in range(len(f32_rows)):
                    comptime row_cfg = (
                        _amd_router_gate_896x7168_row_config[i]()
                    )
                    if cfg == row_cfg:
                        _launch[
                            row_cfg.tile_m,
                            row_cfg.tile_n,
                            row_cfg.num_threads,
                            row_cfg.unroll_factor,
                            PDLLevel.OFF,
                            row_cfg.weight_non_temporal,
                            row_cfg.small_m_static_k,
                            row_cfg.small_m_k_chunk,
                            row_cfg.expert_major_grid,
                            row_cfg.act_wide_k,
                        ]()
                        return
            comptime fallback = (
                _AMD_ROUTER_GATE_896X7168_BF16_FALLBACK if is_bf16_weight else _AMD_ROUTER_GATE_896X7168_FALLBACK
            )
            # The fallback keeps `_launch`'s default load width.
            _launch[
                fallback.tile_m,
                fallback.tile_n,
                fallback.num_threads,
                fallback.unroll_factor,
                PDLLevel.OFF,
                fallback.weight_non_temporal,
                fallback.small_m_static_k,
                fallback.small_m_k_chunk,
                fallback.expert_major_grid,
                fallback.act_wide_k,
            ]()
        else:
            # N=128 sweep config (MiniMax-M3).
            if m <= 16:
                _launch[1, 2, 128, 2, PDLLevel.OFF]()
            else:
                _launch[1, 4, 128, 2, PDLLevel.OFF]()
    else:
        # SM100 bands per gate shape and row count: `_sm100_router_gate_band`
        # picks the band, and this walk turns its runtime answer into the
        # matching compile-time launch.
        comptime static_K = type_of(a).static_shape[1]
        # `a`'s static K selects the rows above, so it has to be the contraction
        # dimension `b` is laid out with.
        comptime assert (
            static_K == type_of(b).static_shape[1]
        ), "router gate: activation K and weight K disagree"
        # GLM-5.3-Flash's bf16 `[288, 4096]` gate takes the `[256, 4096]`
        # rows too (see `_SM100_ROUTER_GATE_ROWS`).
        comptime wide = static_K == 4096 and (
            static_N == 256 or static_N == 288
        )
        var band = _sm100_router_gate_band[wide](m)
        comptime for i in range(len(_SM100_ROUTER_GATE_ROWS)):
            comptime row = _SM100_ROUTER_GATE_ROWS[i]
            comptime if row[0] == wide:
                comptime tiling = _SM100_ROUTER_GATE_BANDS[row[2]]
                if band == row[2]:
                    # Only a row that measured as fast guarded as the band it
                    # would otherwise fall to is compiled with the guard, so
                    # a row without it is only reachable for a count its
                    # `tile_m` divides.
                    comptime if row[3]:
                        if m % tiling[0] == 0:
                            _launch[
                                tiling[0],
                                tiling[1],
                                tiling[2],
                                tiling[3],
                                PDLLevel.OVERLAP_AT_BEGINNING,
                                check_bounds_m=False,
                                prefetch_all_k=_SM100_ROUTER_GATE_PREFETCH_ALL_K
                                and not wide,
                            ]()
                        else:
                            _launch[
                                tiling[0],
                                tiling[1],
                                tiling[2],
                                tiling[3],
                                PDLLevel.OVERLAP_AT_BEGINNING,
                                check_bounds_m=True,
                                prefetch_all_k=_SM100_ROUTER_GATE_PREFETCH_ALL_K
                                and not wide,
                            ]()
                    else:
                        debug_assert(
                            m % tiling[0] == 0,
                            (
                                "router gate band picked for an indivisible row"
                                " count"
                            ),
                        )
                        _launch[
                            tiling[0],
                            tiling[1],
                            tiling[2],
                            tiling[3],
                            PDLLevel.OVERLAP_AT_BEGINNING,
                            check_bounds_m=False,
                            prefetch_all_k=_SM100_ROUTER_GATE_PREFETCH_ALL_K
                            and not wide,
                        ]()
                    return


def mixed_gemv_store_epilogue[
    static_N: Int,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    EpilogueFnType: ElementwiseEpilogueFn,
](
    c: TileTensor[.float32, c_layout, MutAnyOrigin, Engine=c_engine],
    a: TileTensor[.bfloat16, a_layout, ImmAnyOrigin, Engine=a_engine],
    b: TileTensor[.float32, b_layout, ImmAnyOrigin, Engine=b_engine],
    m: Int,
    n: Int,
    k: Int,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Launches the mixed GEMV with its output stored through `epilogue_fn`.

    The bf16 activation is widened to fp32 in registers and dotted against the
    unchanged fp32 weight in one launch, as `router_gate_mixed_gemv` does, and
    every output element goes through `epilogue_fn` instead of a plain store.
    That is what lets a caller whose projection carries elementwise work -- a
    scale chain the graph would otherwise stage as a launch of its own -- keep
    one launch for the whole projection. `gemv_split_k_epilogue_fn` is the same
    kernel `gemv_split_k` is, so an epilogue that stores the untouched value
    reproduces the plain launch bit for bit, and the fp32 form of the same
    kernel over a pre-cast activation is the reference both are compared to.

    The B200 bands are `router_gate_mixed_gemv`'s, except that a weight of at
    most 32 rows takes one row per block up to 64 rows: `tile_m` and `tile_n`
    move with the row count and the width, and neither reorders the K
    reduction. Only the SM100
    launch is served here -- the `[896, 7168]` cold-weight table and the gfx950
    `[128, 6144]` sweep are expressed through `gemv_split_k` parameters
    (`small_m_static_k`, `small_m_k_chunk`, `expert_major_grid`, `act_wide_k`)
    that this kernel variant does not take, and a non-SM100 NVIDIA target's fp32
    matmuls take a dispatch of its own -- so a caller on another target stages
    its own chain instead.

    Parameters:
        static_N: Static output width (weight rows); selects the
            `check_bounds_n` guard at compile time.
        c_layout: Layout of the fp32 output tensor. Only its shape is read: the
            epilogue owns every store.
        a_layout: Layout of the bf16 activation tensor.
        b_layout: Layout of the fp32 weight tensor.
        c_engine: Engine of the fp32 output tensor.
        a_engine: Engine of the bf16 activation tensor.
        b_engine: Engine of the fp32 weight tensor.
        EpilogueFnType: Type of `epilogue_fn` (inferred).

    Args:
        c: Output `[M, N]` fp32 tensor, read for its shape alone.
        a: Activation `[M, K]` bf16 tensor.
        b: Weight `[N, K]` fp32 tensor (transpose_b layout).
        m: Runtime row count (`M`).
        n: Output width (`N`).
        k: Contraction dim (`K`).
        epilogue_fn: Stores each output element, carrying the graph's epilogue.
        ctx: The device context.
    """
    # `ctx.target`, not `is_nvidia_gpu()`: the latter reads the compiler's
    # target triple, which is the host's while this graph-compiler side
    # elaborates. The gate is the Blackwell check, because on a non-SM100 NVIDIA
    # target the fp32 matmul this launch must reproduce is not served by
    # `gemv_split_k`; those targets stage the cast and the matmul instead.
    comptime assert ctx.target._has_blackwell_tcgen05(), (
        "the store-epilogue mixed GEMV is launched on SM100 only; other"
        " targets stage the cast and the matmul instead"
    )
    # A 16 B fp32 vector load is 4 elements, the same element count the fp32
    # GEMV's K tiling uses; `router_gate_mixed_gemv` sets it the same way.
    comptime simd_width = 16 // size_of[DType.float32]()
    # Empty-launch guard, as in `router_gate_mixed_gemv`: a graph-capture
    # warmup can reach here with M == 0.
    if m == 0 or n == 0:
        return
    # The M-major grid walks the weight rows in grid.y, capped at 65535 blocks
    # on every supported target.
    comptime assert (
        static_N <= 65535
    ), "mixed GEMV N exceeds the grid.y block limit"

    @__allow_legacy_any_origin_fields
    def _launch[tile_m: Int, tile_n: Int, unroll_factor: Int]() raises {imm}:
        comptime kernel = gemv_split_k_epilogue_fn[
            DType.float32,
            DType.bfloat16,
            DType.float32,
            c_layout,
            a_layout,
            b_layout,
            c_engine,
            a_engine,
            b_engine,
            EpilogueFnType,
            simd_width=simd_width,
            tile_m=tile_m,
            tile_n=tile_n,
            num_threads=256,
            unroll_factor=unroll_factor,
            weight_non_temporal=False,
            check_bounds_m=tile_m > 1,
            check_bounds_n=static_N % tile_n != 0,
            pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
        ]
        ctx.enqueue_function[kernel](
            c,
            a,
            b,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=pdl_launch_config(
                grid_dim=(ceildiv(m, tile_m), ceildiv(n, tile_n)),
                block_dim=256,
                pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
            ),
            host_args=(epilogue_fn,),
        )

    # A narrow weight leaves the M-heavy tiles a grid of a few dozen blocks,
    # so up to 64 rows each block takes one row and four weight rows instead.
    comptime narrow = static_N <= 32
    if m <= 8:
        _launch[1, 1, 1]()
    elif narrow and m <= 64:
        _launch[1, 4, 1]()
    elif m <= 24:
        _launch[4, 1, 1]()
    elif m <= 32:
        _launch[4, 2, 2]()
    else:
        _launch[8, 2, 2]()


# Row Vector-Matrix multiplication
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tile_size))
)
@__name(t"gevm_kernel_{c_type}_{a_type}_{b_type}_{tile_size}")
def gevm_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    tile_size: Int,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
):
    _gevm_kernel_impl[
        tile_size=tile_size,
        has_epilogue_fn=False,
        has_compute_fn=False,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tile_size))
)
@__name(t"gevm_kernel_epilogue_fn_{c_type}_{a_type}_{b_type}_{tile_size}")
def gevm_kernel_epilogue_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    *,
    tile_size: Int,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
):
    _gevm_kernel_impl[
        tile_size=tile_size,
        has_epilogue_fn=True,
        has_compute_fn=False,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, epilogue_fn, no_compute_fn)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(tile_size))
)
@__name(t"gevm_kernel_compute_fn_{c_type}_{a_type}_{b_type}_{tile_size}")
def gevm_kernel_compute_fn[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    ComputeFnType: ElementwiseComputeFn,
    *,
    tile_size: Int,
    accum_type: DType = get_accum_type[c_type](),
    pdl_level: PDLLevel = PDLLevel(),
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    compute_fn: ComputeFnType,
):
    _gevm_kernel_impl[
        tile_size=tile_size,
        has_epilogue_fn=False,
        has_compute_fn=True,
        accum_type=accum_type,
        pdl_level=pdl_level,
    ](c, a, b, m, n, k, no_epilogue_fn, compute_fn)


@inline(.always)
def _gevm_kernel_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    tile_size: Int,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    accum_type: DType,
    pdl_level: PDLLevel,
](
    c: MutPointer[Scalar[c_type], AnyOrigin[mut=True]],
    a: ImmPointer[Scalar[a_type], ImmUnsafeAnyOrigin],
    b: ImmPointer[Scalar[b_type], ImmUnsafeAnyOrigin],
    m: Int32,
    n: Int32,
    k: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _k = Int(k)
    var _n = Int(n)
    comptime warps_per_block = tile_size // WARP_SIZE

    var warp_id = warp_id()
    var lane_id = lane_id()
    var col = block_idx.x * WARP_SIZE + lane_id
    var global_warp_id = global_idx.x // warps_per_block

    @__address_space(.shared)
    var x_shared_storage = Array[Scalar[accum_type], tile_size](
        uninitialized=True
    )
    var x_shared = x_shared_storage.unsafe_ptr()

    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()

    var accum = Scalar[accum_type]()

    # Every block computes warp size length of output values
    for i in range(ceildiv(_k, warps_per_block)):
        var row = i * warps_per_block + warp_id
        var lhs = a.unsafe_offset(row)[]
        var rhs = b.unsafe_offset(row * _n + col)[]
        accum += lhs.cast[accum_type]() * rhs.cast[accum_type]()

    x_shared.unsafe_offset(lane_id * warps_per_block + warp_id)[] = accum
    barrier()

    var total = warp.lane_group_sum[num_lanes=warps_per_block](
        x_shared.unsafe_offset(thread_idx.x)[]
    )

    if lane_id % warps_per_block == 0:
        comptime if has_epilogue_fn:
            epilogue_fn[c_type, 1, alignment=1](
                (0, global_warp_id), total.cast[c_type]()
            )
        else:
            var out = total.cast[c_type]()
            comptime if has_compute_fn:
                out = compute_fn[c_type, 1, alignment=1](
                    (0, global_warp_id), out
                )
            c.unsafe_offset(global_warp_id)[] = out

    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


def _amd_gemv_config[
    simd_width: Int,
    max_thread_block_size: Int,
    warp_size: Int,
    static_K: Int,
    has_N: Bool,
    static_N: Int,
]() -> Tuple[Int, Int, Int]:
    """Compute GEMV split-K dispatch config for AMD GPUs.

    Returns (num_threads, tile_n, unroll_factor).

    Works for both FP8 (simd_width=16) and BF16 (simd_width=8). All
    thresholds derive from simd_width, warp_size, and
    max_thread_block_size.

    Thread count: pick from {64, 128, 256} to balance wave parallelism
    vs K-iteration count (tile_k = num_threads × simd_width). Single warp
    (64T) for K≤2048 (both BF16 and FP8) to avoid LDS sync. 256T when K
    provides ≥2 clean iterations or exactly 1 clean iteration. 128T for
    mid-K with bad fractional iterations at 256T.

    tile_n: when there are enough K-iterations (≥3 for BF16, ≥4 for FP8),
    pick the largest tile_n from {4,2,1} that gives ≥ min_waves_per_simd
    waves/SIMD. Otherwise default to tile_n=2 (grid parallelism >
    loads-per-iter).
    """
    comptime tile_k_256 = 256 * simd_width
    # BF16 (sw=8) has 2× more K-iterations than FP8 (sw=16) for the same K,
    # so each wave keeps the SIMD busy longer and fewer waves/SIMD suffice.
    # FP8 needs ≥10 waves/SIMD (Exp Q showed tile_n=1 optimal for small N).
    # BF16 needs ≥5 waves/SIMD to hide L2 latency on K=16384 shapes.
    comptime min_waves_per_simd = 5 if simd_width <= 8 else 10

    # --- Thread count ---
    # Single warp (64T) avoids LDS cross-warp reduction overhead.
    # BF16: K≤1024 (tile_k=512, 2 iters), FP8: K≤2048 (tile_k=1024, 2 iters).
    var num_threads: Int
    if static_K <= 2 * warp_size * simd_width:
        num_threads = 64
    elif static_K >= 2 * tile_k_256 or static_K % tile_k_256 == 0:
        # ≥2 clean iterations, or exactly 1 clean iteration at 256T.
        num_threads = 256
    else:
        # Mid-K with fractional iters at 256T. 128T halves tile_k,
        # giving more iterations with better pipelining.
        num_threads = 128

    # --- tile_n ---
    # With ≥4 K-iterations per wave, there's enough work to tolerate
    # fewer grid blocks — pick largest tile_n with sufficient waves/SIMD.
    # With <4 iterations, grid parallelism matters more — keep tile_n=2.
    var tile_n = 2
    var k_iters = static_K // (num_threads * simd_width)
    # BF16 has NT loads + fdot2 doing more work per iteration, so tile_n=4
    # is profitable at fewer K-iterations (≥3 vs ≥4 for FP8).
    comptime min_k_iters_for_tile_n = 3 if simd_width <= 8 else 4
    if k_iters >= min_k_iters_for_tile_n and has_N:
        var wavefront_capacity = static_N * (num_threads // warp_size)
        if wavefront_capacity >= min_waves_per_simd * max_thread_block_size * 4:
            tile_n = 4
        elif (
            wavefront_capacity >= min_waves_per_simd * max_thread_block_size * 2
        ):
            tile_n = 2
        else:
            # tile_n=1 only benefits FP8 (more grid parallelism needed).
            # BF16 has more work per iteration, so tile_n=2 is the floor.
            tile_n = 1 if simd_width > 8 else 2

    # unroll=4 when there are enough K-iterations and tile_n is small enough
    # to avoid register pressure (tile_n=4 + unroll=4 hurts large-N shapes).
    var unroll = 4 if k_iters >= 8 and tile_n <= 2 else 2
    return (num_threads, tile_n, unroll)


def _nvidia_gemv_config[
    a_type: DType,
    simd_width: Int,
    static_K: Int,
    has_N: Bool,
    static_N: Int,
]() -> Tuple[Int, Int, Int]:
    """Compute GEMV split-K dispatch config for NVIDIA B200 GPUs.

    Returns (num_threads, tile_n, unroll_factor).
    B200 has 160 SMs, warp size 32.
    """
    comptime tile_k_256 = 256 * simd_width
    comptime tile_k_128 = 128 * simd_width

    # FP32 (16B vectorized load -> simd_width 4 on B200). The tiny-M / small-N
    # router GEMM (e.g. M<=16, N=128, K=6144) is HBM-bandwidth-bound on the N*K
    # weight, so tile_n=1 maximizes the launched CTA count (one output column
    # per block); 256 threads/block and unroll=2 are the swept winner, while
    # tile_n>=2 and 128T regress. (KERN-3076.)
    comptime if a_type == .float32:
        return (256, 1, 2)

    var num_threads: Int
    comptime if simd_width <= 8:
        # BF16: 128T default. 256T only for large N with ~4 k_iters
        # at 128T, where halving iterations improves BW utilization.
        if (
            has_N
            and static_N >= 16384
            and static_K >= 4 * tile_k_128
            and static_K < 5 * tile_k_128
        ):
            num_threads = 256
        else:
            num_threads = 128
    else:
        # FP8: scale threads with K.
        if static_K < 3 * tile_k_128:
            num_threads = 64
        elif static_K >= 4 * tile_k_256:
            num_threads = 256
        else:
            num_threads = 128

    # tile_n=4 halves grid but doubles weight loads per block.
    var tile_n = 2
    # k_iters is per-thread K work (tile_n affects N, not K).
    var k_iters = static_K // (num_threads * simd_width)
    # Only use tile_n=4 at 128T; 256T + tile_n=4 regresses BF16.
    if num_threads <= 128 and k_iters >= 3 and has_N:
        var blocks_tn4 = static_N // 4
        if k_iters <= 3:
            tile_n = 4
        elif k_iters <= 6 and blocks_tn4 >= 960:
            tile_n = 4
        elif blocks_tn4 >= 960 and blocks_tn4 < 1600:
            tile_n = 4
        else:
            tile_n = 2
    elif has_N:
        var blocks_tn2 = static_N // 2
        if blocks_tn2 < 160:
            tile_n = 1
        else:
            tile_n = 2

    # BF16: always unroll=1 (I-cache sensitive due to scalar FMA chain).
    # FP8: unroll benefits from fewer instructions per iteration.
    var unroll: Int
    comptime if simd_width <= 8:
        unroll = 1
    else:
        if k_iters == 4:
            unroll = 4
        elif k_iters >= 3:
            unroll = 2
        else:
            unroll = 1
    return (num_threads, tile_n, unroll)


# Row tile of `gemv_kernel_vector_multirow`, and the K depth up to which it
# pays. The one-row launch gives a CTA `k_iters = ceildiv(K, WARP_SIZE *
# simd_width)` warps and `k_iters * K * size_of[dtype]()` bytes of work; the
# CTA launch/retire pipeline runs at roughly 1 CTA/ns chip-wide, so a CTA must
# carry several KB for the grid to keep HBM busy. At `k_iters <= 2` it carries
# at most 2 KB and the kernel runs far below peak no matter how wide N is,
# and four rows per warp is the measured optimum there (B200, N=262144 bf16,
# met us):
#
# | k_iters   | one row | 2 rows | 4 rows | 8 rows | 16 rows | 32 rows |
# |-----------|---------|--------|--------|--------|---------|---------|
# | 1 (K=256) | 257.1   | 34.7   | 25.8   | 48.5   | 36.5    | 117.1   |
# | 2 (K=512) | 130.2   | 56.1   | 42.7   |        |         |         |
#
# Deeper K already fills the pipe from the K loop alone (a K=3840 CTA carries
# 115 KB and measures 5.4 TB/s in the serve today), so it keeps one row per
# warp and its launch is unchanged.
comptime _GEMV_MULTIROW_ROWS = 4
comptime _GEMV_MULTIROW_MAX_K_ITERS = 2


@inline(.always)
def _amd_small_m_gemv_widened() -> Bool:
    """Returns whether the gfx950-only small-M GEMV widenings apply.

    An autotuning build keeps them off: `AUTOTUNING_MODE` and
    `TUNE_4WAVE_KERNEL` sweeps must measure the GEMM kernel they ask for,
    and the matmul dispatch reaches the small-M GEMV before its autotune
    block, so a widened shape would otherwise time the same GEMV for every
    requested tile config.
    """
    return (
        _accelerator_arch() == "amdgpu:gfx950"
        and not get_defined_bool["AUTOTUNING_MODE", False]()
        and get_defined_int["TUNE_4WAVE_KERNEL", 0]() == 0
    )


@inline(.always)
def _is_amd_small_m_gemv[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
]() -> Bool:
    """Returns whether a static GEMM shape admits AMD small-M GEMV.

    The bounds cover the measured span (the smallest measured N is 24 for fp32
    and 32 for bf16). The matmul caller additionally requires N % 4 == 0.
    Wider fp32 N (for example 896x7168) regresses with cache-resident weights
    at M >= 8, so it stays on the tiled path. On gfx950 the fp32 band
    extends down to N=8: the 12x7168 KDA beta projection measures ~2x
    faster (2.38x at M=4, 2.04x at M=16) on the single-launch GEMV than
    on the 16-partition split-K plus separate reduce it replaces. The
    bf16 band extends down to N=8 with it, so the same shapes'
    bf16-in/fp32-out variant keeps the GEMV instead of falling to the
    generic single-block matmul; its static-K tier runs the 128-thread
    tiling (bf16 K = 7x1024 does not tile at 256 threads). That variant has
    no in-tree caller since K3's fused qkvg projection (#109480) replaced
    the separate 12-column beta GEMM: the band is kept as a general
    dispatch improvement, measured on those shapes.
    On gfx950 the bf16 band extends up to N=4608 (the KDA qkv
    projection): the static-K GEMV beats the split-K GEMM plus separate
    reduce those shapes otherwise take, with the M reach tiered per N in
    `_amd_small_m_gemv_route`. Other AMD targets, and autotuning builds,
    keep N >= 16 and N <= 576.
    """
    comptime n_min = 16
    comptime k_min = 2048
    comptime f32_n_max = 576
    comptime f32_k_max = 16384
    comptime bf16_n_max = 576
    comptime bf16_k_max = 7168
    comptime grid_y_limit = 65535
    comptime assert (
        f32_n_max <= grid_y_limit
    ), "GEMV exceeds AMD/HIP grid.y limit"
    comptime gfx950 = _amd_small_m_gemv_widened()
    comptime f32_n_min = 8 if gfx950 else n_min
    # The N<16 bf16 band is only the measured bf16-in/fp32-out variant; a
    # bf16 output keeps N >= 16 (nothing measured reaches past that).
    comptime bf16_n_min = 8 if gfx950 and c_type == .float32 else n_min
    comptime bf16_n_max_arch = 4608 if gfx950 else bf16_n_max
    comptime assert (
        bf16_n_max_arch <= grid_y_limit
    ), "GEMV exceeds AMD/HIP grid.y limit"
    return (
        a_type == b_type
        and static_K % simd_width_of[a_type, target=default_accelerator()]()
        == 0
        and (
            (
                a_type == .float32
                and c_type == .float32
                and f32_n_min <= static_N <= f32_n_max
                and k_min <= static_K <= f32_k_max
            )
            or (
                a_type == .bfloat16
                and c_type in (DType.bfloat16, DType.float32)
                and bf16_n_min <= static_N <= bf16_n_max_arch
                and k_min <= static_K <= bf16_k_max
            )
        )
    )


@inline(.always)
def _amd_small_m_static_k_threads[
    a_type: DType, b_type: DType, static_K: Int
]() -> Int:
    """Returns the thread count of the static-K staged `gemv_split_k`
    instantiation the AMD small-M dispatch uses for this operand type and
    static K, or 0 when no static-K tiling is legal.

    The static-K stage (`small_m_static_k`) requires
    `static_K % tile_k == 0` with `tile_k = simd_width * num_threads`. The
    default 256-thread instantiation tiles K by `simd_width * 256` (2048
    for bf16), which leaves in-band K values such as 7168 (the KDA f_a
    128x7168 and MLA kv_a 576x7168 projections, K = 7 x 1024) on the
    cached-load config. On gfx950, bf16 shapes whose K tiles at 128 threads
    get that instantiation instead. Everything else -- fp32, other AMD
    targets -- keeps the 256-thread tiling. This answers only the K tiling;
    `_gemv_gpu_dispatch_impl` still decides per M and N whether the stage
    runs at all.
    """
    comptime simd_width = simd_width_of[a_type, target=default_accelerator()]()
    comptime default_num_threads = 256
    comptime gfx950_bf16_num_threads = 128
    comptime if static_K > 0 and static_K % (
        simd_width * default_num_threads
    ) == 0:
        return default_num_threads
    comptime if (
        _accelerator_arch() == "amdgpu:gfx950"
        and a_type == .bfloat16
        and b_type == .bfloat16
        and static_K > 0
        and static_K % (simd_width * gfx950_bf16_num_threads) == 0
    ):
        return gfx950_bf16_num_threads
    return 0


@inline(.always)
def _amd_small_m_gemv_route[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    static_N: Int,
    static_K: Int,
](m: Int) -> Tuple[Bool, Bool]:
    """Returns (use_gemv, use_config_b).

    Config B uses cached weight loads and 128 threads for repeated rows.
    Narrow fp32 outputs keep config A at every M.

    On gfx950 the top of the band is N-tiered (MI355X measurements):
    bf16 N = 128 reaches M=64, N in (576, 2048]
    reaches M=8, wider admitted N reaches only M=2 at the measured K
    (K >= 7168; a wider K range was never probed), and fp32 N below 16
    reaches M=64, and the bf16-in/fp32-out variant reaches M=64 with it
    (a bf16 output keeps N >= 16). Every arm past M=16, and every arm at N > 576, is
    static-K staged, so a K the static-K tiling cannot cover keeps the
    tiled GEMM launch there. N in (128, 576] keeps M=16: with warm
    cache-resident weights the tiled GEMM measures faster at every
    probed M past 16. An autotuning build skips the tiering
    (`_amd_small_m_gemv_widened`) and keeps M=16.
    """
    comptime f32_config_b_n_min = 384
    comptime bf16_config_b_n_min = 576
    comptime f32_config_b_n_floor = 64
    comptime gfx950 = _amd_small_m_gemv_widened()
    comptime static_k_threads = _amd_small_m_static_k_threads[
        a_type, b_type, static_K
    ]()
    comptime max_m = (
        64 if (
            gfx950
            and a_type == .bfloat16
            and static_N == 128
            and static_k_threads > 0
        ) else 8 if (
            gfx950
            and a_type == .bfloat16
            and 576 < static_N <= 2048
            and static_k_threads > 0
        ) else 2 if (
            gfx950
            and a_type == .bfloat16
            and static_N > 2048
            and static_K >= 7168
            and static_k_threads > 0
        ) else 64 if (
            gfx950
            and a_type in (DType.float32, DType.bfloat16)
            and static_N < 16
            and static_k_threads > 0
        ) else 0 if gfx950
        and a_type == .bfloat16
        and static_N > 576 else 16
    )
    comptime m1_static_k_shape = (
        a_type == .float32
        and (
            (static_N == 32 and static_K in (4096, 6144))
            or (static_N == 256 and static_K == 6144)
        )
    )
    var use_gemv = _is_amd_small_m_gemv[
        c_type, a_type, b_type, static_N, static_K
    ]() and (1 < m <= max_m or (m == 1 and m1_static_k_shape))
    var use_config_b = (
        use_gemv
        and (a_type != .float32 or static_N >= f32_config_b_n_floor)
        and (
            m >= 4
            or (
                m >= 2
                and static_N
                >= (
                    f32_config_b_n_min if a_type
                    == .float32 else bf16_config_b_n_min
                )
            )
        )
    )
    return (use_gemv, use_config_b)


@inline(.always)
def _enqueue_gemv_kernel_vector[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    simd_width: Int,
    rows_per_warp: Int,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    check_bounds: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    m: Int,
    n: Int,
    k: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    grid_dim: Int,
    block_dim: Int,
    ctx: DeviceContext,
) raises:
    """Enqueues `gemv_kernel_vector`, or its multirow variant when
    `rows_per_warp > 1`, with no epilogue, the value epilogue, or the value
    compute epilogue.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        simd_width: Number of elements per vectorized load.
        rows_per_warp: Rows each warp reduces; 1 selects
            `gemv_kernel_vector`.
        transpose_b: Whether the output index is transposed.
        has_epilogue_fn: Whether `epilogue_fn` stores the output.
        has_compute_fn: Whether `compute_fn` maps the output before it is
            stored.
        check_bounds: Whether to guard the K tail.
        pdl_level: Programmatic dependent launch level.

    Args:
        c: Rank-2 output tensor.
        a: Rank-2 matrix operand.
        b: Rank-2 vector operand.
        m: Rows of `a`.
        n: Columns of the output.
        k: Reduction dimension.
        epilogue_fn: Value epilogue, used when `has_epilogue_fn` is set.
        compute_fn: Value compute epilogue, used when `has_compute_fn` is
            set.
        grid_dim: Number of blocks.
        block_dim: Threads per block.
        ctx: Device context for the launch.
    """
    comptime if has_epilogue_fn:
        comptime if rows_per_warp > 1:
            comptime kernel = gemv_kernel_vector_multirow_epilogue_fn[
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
                simd_width=simd_width,
                rows_per_warp=rows_per_warp,
                transpose_b=transpose_b,
                check_bounds=check_bounds,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a,
                b,
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=pdl_launch_config(
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    pdl_level=pdl_level,
                ),
                host_args=(epilogue_fn,),
            )
        else:
            comptime kernel = gemv_kernel_vector_epilogue_fn[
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
                simd_width=simd_width,
                transpose_b=transpose_b,
                check_bounds=check_bounds,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a,
                b,
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=pdl_launch_config(
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    pdl_level=pdl_level,
                ),
                host_args=(epilogue_fn,),
            )
    elif has_compute_fn:
        comptime if rows_per_warp > 1:
            comptime kernel = gemv_kernel_vector_multirow_compute_fn[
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
                simd_width=simd_width,
                rows_per_warp=rows_per_warp,
                transpose_b=transpose_b,
                check_bounds=check_bounds,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a,
                b,
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=pdl_launch_config(
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    pdl_level=pdl_level,
                ),
                host_args=(compute_fn,),
            )
        else:
            comptime kernel = gemv_kernel_vector_compute_fn[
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
                simd_width=simd_width,
                transpose_b=transpose_b,
                check_bounds=check_bounds,
                pdl_level=pdl_level,
            ]
            ctx.enqueue_function[kernel](
                c,
                a,
                b,
                Int32(m),
                Int32(n),
                Int32(k),
                execution_config=pdl_launch_config(
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    pdl_level=pdl_level,
                ),
                host_args=(compute_fn,),
            )
    elif rows_per_warp > 1:
        comptime kernel = gemv_kernel_vector_multirow[
            c.dtype,
            a.dtype,
            b.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b).Engine,
            simd_width=simd_width,
            rows_per_warp=rows_per_warp,
            transpose_b=transpose_b,
            check_bounds=check_bounds,
            pdl_level=pdl_level,
        ]
        ctx.enqueue_function[kernel](
            c,
            a,
            b,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=pdl_launch_config(
                grid_dim=grid_dim,
                block_dim=block_dim,
                pdl_level=pdl_level,
            ),
        )
    else:
        comptime kernel = gemv_kernel_vector[
            c.dtype,
            a.dtype,
            b.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(c).Engine,
            type_of(a).Engine,
            type_of(b).Engine,
            simd_width=simd_width,
            transpose_b=transpose_b,
            check_bounds=check_bounds,
            pdl_level=pdl_level,
        ]
        ctx.enqueue_function[kernel](
            c,
            a,
            b,
            Int32(m),
            Int32(n),
            Int32(k),
            execution_config=pdl_launch_config(
                grid_dim=grid_dim,
                block_dim=block_dim,
                pdl_level=pdl_level,
            ),
        )


@inline(.always)
def gemv_gpu_dispatch[
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
    tile_m: Int = 1,
](
    kernel_func: GEMVAlgorithm,
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    ctx: DeviceContext,
) raises:
    """Launches the GPU GEMV kernel indicated by kernel_func with appropriate grid and block dims.

    Translates a `GEMVAlgorithm` variant into a concrete kernel call with shape-derived
    launch parameters, handling input/output layout transformation where needed.

    Parameters:
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level.
        tile_m: Number of output rows processed per CTA (used by GEMV_SPLIT_K).

    Args:
        kernel_func: The GEMV algorithm variant to launch.
        c: Rank-2 output TileTensor.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_dispatch_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        pdl_level=pdl_level,
        tile_m=tile_m,
    ](kernel_func, c, a, b, no_epilogue_fn, no_compute_fn, ctx)


@inline(.always)
def gemv_gpu_dispatch[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
    tile_m: Int = 1,
](
    kernel_func: GEMVAlgorithm,
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Launches the GEMV kernel indicated by `kernel_func`, storing through `epilogue_fn`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level.
        tile_m: Number of output rows processed per CTA (used by GEMV_SPLIT_K).

    Args:
        kernel_func: The GEMV algorithm variant to launch.
        c: Rank-2 output TileTensor. Only its shape is read; `epilogue_fn`
            stores the result.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        epilogue_fn: Stores each output element.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_dispatch_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        pdl_level=pdl_level,
        tile_m=tile_m,
    ](kernel_func, c, a, b, epilogue_fn, no_compute_fn, ctx)


@inline(.always)
def gemv_gpu_dispatch[
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
    tile_m: Int = 1,
](
    kernel_func: GEMVAlgorithm,
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Launches the GEMV kernel indicated by `kernel_func`, storing
    `compute_fn(idx, a @ b)` into `c`.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level.
        tile_m: Number of output rows processed per CTA (used by GEMV_SPLIT_K).

    Args:
        kernel_func: The GEMV algorithm variant to launch.
        c: Rank-2 output TileTensor.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        compute_fn: Maps each output index and value to the value to store.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_dispatch_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        pdl_level=pdl_level,
        tile_m=tile_m,
    ](kernel_func, c, a, b, no_epilogue_fn, compute_fn, ctx)


@inline(.always)
def _gemv_gpu_dispatch_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
    tile_m: Int,
](
    kernel_func: GEMVAlgorithm,
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"

    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K

    comptime warp_size = ctx.default_device_info.warp_size
    comptime WARPS_PER_BLOCK = 1024 // warp_size
    comptime c_type = c.dtype
    comptime a_type = a.dtype
    comptime b_type = b.dtype
    comptime simd_width = simd_width_of[a_type, target=ctx.target]()

    comptime has_N = c.static_shape[1] > -1
    comptime static_N = c.static_shape[1] if has_N else UNKNOWN_VALUE
    comptime static_K = a.static_shape[1]

    comptime if transpose_b:
        if n == 1:
            return _gemv_gpu_dispatch_impl[
                transpose_b=False,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                tile_m=tile_m,
            ](
                kernel_func,
                c,
                a,
                b.reshape(row_major(k, 1)),
                epilogue_fn,
                compute_fn,
                ctx,
            )

    match kernel_func:
        case GEMVAlgorithm.GemvSplitK:
            logger.info("Executing: GEMV_SPLIT_K kernel")

            def _gemv_split_k_dispatch[
                num_threads: Int,
                tile_n: Int,
                unroll_factor: Int = 2,
                weight_non_temporal: Bool = True,
                rows_per_block: Int = tile_m,
                small_m_static_k: Bool = False,
                small_m_k_chunk: Int = 0,
            ]() raises {imm}:
                comptime if has_epilogue_fn:
                    comptime assert small_m_k_chunk == 0
                    comptime kernel = gemv_split_k_epilogue_fn[
                        c_type,
                        a_type,
                        b_type,
                        type_of(c).LayoutType,
                        type_of(a).LayoutType,
                        type_of(b).LayoutType,
                        type_of(c).Engine,
                        type_of(a).Engine,
                        type_of(b).Engine,
                        EpilogueFnType,
                        simd_width=simd_width,
                        tile_m=rows_per_block,
                        tile_n=tile_n,
                        num_threads=num_threads,
                        unroll_factor=unroll_factor,
                        weight_non_temporal=weight_non_temporal,
                        check_bounds_m=rows_per_block > 1,
                        check_bounds_n=static_N % tile_n != 0,
                        pdl_level=pdl_level,
                        small_m_static_k=small_m_static_k,
                    ]
                    ctx.enqueue_function[kernel](
                        c,
                        a,
                        b,
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=(
                                ceildiv(m, rows_per_block),
                                ceildiv(n, tile_n),
                            ),
                            block_dim=num_threads,
                            pdl_level=pdl_level,
                        ),
                        host_args=(epilogue_fn,),
                    )
                elif has_compute_fn:
                    comptime assert small_m_k_chunk == 0
                    comptime kernel = gemv_split_k_compute_fn[
                        c_type,
                        a_type,
                        b_type,
                        type_of(c).LayoutType,
                        type_of(a).LayoutType,
                        type_of(b).LayoutType,
                        type_of(c).Engine,
                        type_of(a).Engine,
                        type_of(b).Engine,
                        ComputeFnType,
                        simd_width=simd_width,
                        tile_m=rows_per_block,
                        tile_n=tile_n,
                        num_threads=num_threads,
                        unroll_factor=unroll_factor,
                        weight_non_temporal=weight_non_temporal,
                        check_bounds_m=rows_per_block > 1,
                        check_bounds_n=static_N % tile_n != 0,
                        pdl_level=pdl_level,
                        small_m_static_k=small_m_static_k,
                    ]
                    ctx.enqueue_function[kernel](
                        c,
                        a,
                        b,
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=(
                                ceildiv(m, rows_per_block),
                                ceildiv(n, tile_n),
                            ),
                            block_dim=num_threads,
                            pdl_level=pdl_level,
                        ),
                        host_args=(compute_fn,),
                    )
                else:
                    comptime kernel = gemv_split_k[
                        c_type,
                        a_type,
                        b_type,
                        type_of(c).LayoutType,
                        type_of(a).LayoutType,
                        type_of(b).LayoutType,
                        type_of(c).Engine,
                        type_of(a).Engine,
                        type_of(b).Engine,
                        simd_width=simd_width,
                        tile_m=rows_per_block,
                        tile_n=tile_n,
                        num_threads=num_threads,
                        unroll_factor=unroll_factor,
                        weight_non_temporal=weight_non_temporal,
                        check_bounds_m=rows_per_block > 1,
                        check_bounds_n=static_N % tile_n != 0,
                        pdl_level=pdl_level,
                        small_m_static_k=small_m_static_k,
                        small_m_k_chunk=small_m_k_chunk,
                    ]
                    ctx.enqueue_function[kernel](
                        c,
                        a,
                        b,
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=(
                                ceildiv(m, rows_per_block),
                                ceildiv(n, tile_n),
                            ),
                            block_dim=num_threads,
                            pdl_level=pdl_level,
                        ),
                    )

            comptime if ctx.target.is_amd_gpu():
                comptime if _is_amd_small_m_gemv[
                    c_type, a_type, b_type, static_N, static_K
                ]():
                    var route = _amd_small_m_gemv_route[
                        c_type, a_type, b_type, static_N, static_K
                    ](m)
                    # TODO(anandpratap): these cells are tuned to the MI355
                    # production shapes; any other shape inside the bounds
                    # gets an unmeasured config. Retune, or move to a table,
                    # when a new shape or GPU comes through this path.
                    comptime tuned_m2m3 = (
                        not has_epilogue_fn
                        and not has_compute_fn
                        and a_type == .float32
                        and (
                            (static_N == 288 and static_K == 4096)
                            or (static_N in (128, 256) and static_K == 6144)
                        )
                    )
                    comptime static_k_target = (
                        static_K > 0
                        and static_K % (simd_width * 256) == 0
                        and not has_compute_fn
                        and a_type == .float32
                        and (
                            (static_N == 32 and static_K in (4096, 6144))
                            or (static_N == 256 and static_K == 6144)
                        )
                    )
                    comptime bf16_narrow_m8 = (
                        a_type == .bfloat16
                        and c_type == .bfloat16
                        and static_N == 32
                        and static_K == 4096
                        and not has_compute_fn
                    )
                    comptime gfx950 = _accelerator_arch() == "amdgpu:gfx950"
                    comptime static_k_threads = _amd_small_m_static_k_threads[
                        a_type, b_type, static_K
                    ]()
                    # gfx950 static-K-only tiers (MI355X measurements).
                    # `_amd_small_m_gemv_route` admits M past 16, every N
                    # past 576, and N below 16 (fp32, and bf16 with the
                    # beta-projection widening) only with a legal static-K
                    # tiling, so these branches own those launches; every
                    # other admitted shape keeps the arms below.
                    comptime sk_small_n_tier = (
                        gfx950
                        and a_type == .bfloat16
                        and static_N == 128
                        and static_k_threads > 0
                    )
                    comptime sk_wide_n_tier = (
                        gfx950
                        and a_type == .bfloat16
                        and static_N > 576
                        and (static_N <= 2048 or static_K >= 7168)
                        and static_k_threads > 0
                    )
                    comptime sk_beta_tier = (
                        gfx950
                        and a_type in (DType.float32, DType.bfloat16)
                        and static_N < 16
                        and static_k_threads > 0
                    )
                    if bf16_narrow_m8 and m == 8:
                        _gemv_split_k_dispatch[128, 1, 2, False, 1, False]()
                    elif sk_beta_tier and route[0]:
                        # The 12x7168-style beta projection (fp32, and the
                        # bf16-in/fp32-out fold variant): two rows per block
                        # through M=32, four above.
                        if m <= 32:
                            _gemv_split_k_dispatch[
                                static_k_threads, 1, 2, False, 2, True
                            ]()
                        else:
                            _gemv_split_k_dispatch[
                                static_k_threads, 1, 2, False, 4, True
                            ]()
                    elif sk_wide_n_tier and route[0]:
                        # Wide-N bf16 projections: rows per block tracks the
                        # M band up to N=2048; wider N admits M=2 only, at
                        # the measured K (>= 7168).
                        comptime if static_N <= 2048:
                            if m <= 2:
                                _gemv_split_k_dispatch[
                                    static_k_threads, 1, 2, False, 2, True
                                ]()
                            elif m <= 4:
                                _gemv_split_k_dispatch[
                                    static_k_threads, 1, 2, False, 4, True
                                ]()
                            else:
                                _gemv_split_k_dispatch[
                                    static_k_threads, 1, 2, False, 8, True
                                ]()
                        else:
                            _gemv_split_k_dispatch[
                                static_k_threads, 1, 2, False, 2, True
                            ]()
                    elif (
                        route[1]
                        or (tuned_m2m3 and (m == 2 or m == 3))
                        or (static_k_target and m <= 8)
                    ):
                        # One output column per CTA leaves too few CTAs to
                        # fill the GPU at narrow N; keep those on config B.
                        # `static_k_threads` picks the K-legal static-K
                        # instantiation (256, or the gfx950 bf16 128-thread
                        # one for K % 2048 != 0).
                        comptime if (
                            static_N >= 64 or static_k_target
                        ) and static_k_threads > 0:
                            if (
                                static_k_target
                                and m <= 8
                                and (m == 1 or static_N == 32)
                            ):
                                _gemv_split_k_dispatch[
                                    static_k_threads, 1, 2, False, 1, True
                                ]()
                            elif m == 2:
                                comptime if tuned_m2m3:
                                    comptime if static_N == 128:
                                        _gemv_split_k_dispatch[
                                            256, 1, 2, False, 1, True, 1
                                        ]()
                                    else:
                                        _gemv_split_k_dispatch[
                                            256, 1, 2, False, 2, True
                                        ]()
                                else:
                                    _gemv_split_k_dispatch[
                                        static_k_threads, 1, 2, False, 1, True
                                    ]()
                            elif m == 3:
                                comptime if tuned_m2m3 and static_N == 288:
                                    _gemv_split_k_dispatch[
                                        128, 1, 2, False, 2, True, 1
                                    ]()
                                else:
                                    _gemv_split_k_dispatch[
                                        static_k_threads, 1, 2, False, 2, True
                                    ]()
                            elif m <= 4:
                                comptime if (
                                    a_type == .float32
                                    and static_N == 288
                                    and static_K == 4096
                                ):
                                    _gemv_split_k_dispatch[
                                        128, 1, 2, False, 2, True
                                    ]()
                                else:
                                    _gemv_split_k_dispatch[
                                        static_k_threads, 1, 2, False, 2, True
                                    ]()
                            elif m <= 8:
                                comptime if (
                                    a_type == .float32 and static_N == 128
                                ):
                                    _gemv_split_k_dispatch[
                                        256, 1, 2, False, 2, True
                                    ]()
                                elif (
                                    a_type == .float32
                                    and static_N == 256
                                    and static_K == 6144
                                    and not has_epilogue_fn
                                    and not has_compute_fn
                                ):
                                    _gemv_split_k_dispatch[
                                        256, 1, 2, False, 4, True, 1
                                    ]()
                                else:
                                    _gemv_split_k_dispatch[
                                        static_k_threads, 1, 2, False, 4, True
                                    ]()
                            elif 16 < m <= 64 and sk_small_n_tier:
                                # Narrow-N decode shapes (the 128x7168 KDA
                                # f_a projection): the tiled GEMM the route
                                # falls back to above M=16 is CU-starved;
                                # rpb4 wins or ties within noise at every
                                # probed M in 17..64.
                                _gemv_split_k_dispatch[
                                    static_k_threads, 1, 2, False, 4, True
                                ]()
                            else:
                                comptime if static_N <= 128 or (
                                    a_type == .bfloat16
                                    and not (
                                        static_N == 576
                                        and (
                                            static_K == 4096
                                            or static_k_threads == 128
                                        )
                                    )
                                ):
                                    _gemv_split_k_dispatch[128, 2, 2, False]()
                                else:
                                    _gemv_split_k_dispatch[
                                        static_k_threads, 1, 2, False, 8, True
                                    ]()
                        else:
                            _gemv_split_k_dispatch[128, 2, 2, False]()
                    else:
                        comptime config = _amd_gemv_config[
                            simd_width,
                            ctx.default_device_info.max_thread_block_size,
                            warp_size,
                            static_K,
                            has_N,
                            static_N,
                        ]()
                        _gemv_split_k_dispatch[
                            config[0], config[1], config[2]
                        ]()
                else:
                    comptime config = _amd_gemv_config[
                        simd_width,
                        ctx.default_device_info.max_thread_block_size,
                        warp_size,
                        static_K,
                        has_N,
                        static_N,
                    ]()
                    _gemv_split_k_dispatch[
                        config[0],
                        config[1],
                        config[2],
                    ]()
            else:
                # NVIDIA B200: shape-dependent dispatch for FP8 and BF16.
                comptime config = _nvidia_gemv_config[
                    a_type,
                    simd_width,
                    static_K,
                    has_N,
                    static_N,
                ]()
                _gemv_split_k_dispatch[
                    config[0],
                    config[1],
                    config[2],
                ]()

        case GEMVAlgorithm.GemvKernelVector:
            logger.info("Executing: GEMV_KERNEL_VECTOR kernel")

            comptime check_bounds_k = static_K % (warp_size * simd_width) != 0
            var block_dim = min(
                align_up(k // simd_width, warp_size),
                warp_size * WARPS_PER_BLOCK,
            )
            if n == 1:
                comptime if transpose_b:
                    _enqueue_gemv_kernel_vector[
                        simd_width=simd_width,
                        rows_per_warp=1,
                        transpose_b=False,
                        has_epilogue_fn=has_epilogue_fn,
                        has_compute_fn=has_compute_fn,
                        check_bounds=check_bounds_k,
                        pdl_level=pdl_level,
                    ](
                        c,
                        a,
                        b,
                        m,
                        n,
                        k,
                        epilogue_fn,
                        compute_fn,
                        ceildiv(m, block_dim // warp_size),
                        block_dim,
                        ctx,
                    )
                else:
                    # Runtime transpose (TileTensor.transpose needs a static
                    # shape). `reshape` reuses b's storage, so the view keeps b's
                    # engine.
                    var b_tile_n_major = b.reshape(row_major(n, k))

                    _enqueue_gemv_kernel_vector[
                        simd_width=simd_width,
                        rows_per_warp=1,
                        transpose_b=transpose_b,
                        has_epilogue_fn=has_epilogue_fn,
                        has_compute_fn=has_compute_fn,
                        check_bounds=check_bounds_k,
                        pdl_level=pdl_level,
                    ](
                        c,
                        a,
                        b_tile_n_major,
                        m,
                        n,
                        k,
                        epilogue_fn,
                        compute_fn,
                        ceildiv(m, block_dim // warp_size),
                        block_dim,
                        ctx,
                    )
            elif m == 1:

                def _one_row_per_warp() raises {imm}:
                    _enqueue_gemv_kernel_vector[
                        simd_width=simd_width,
                        rows_per_warp=1,
                        transpose_b=transpose_b,
                        has_epilogue_fn=has_epilogue_fn,
                        has_compute_fn=has_compute_fn,
                        check_bounds=check_bounds_k,
                        pdl_level=pdl_level,
                    ](
                        c,
                        b,
                        a,
                        n,
                        m,
                        k,
                        epilogue_fn,
                        compute_fn,
                        ceildiv(n, block_dim // warp_size),
                        block_dim,
                        ctx,
                    )

                def _rows_per_warp[rows: Int]() raises {imm}:
                    logger.info("Rows per warp: ", rows)
                    # 128-thread blocks measured slightly ahead of 256 and stay
                    # clear of the 64K-register-per-block ceiling that a wide row
                    # tile runs into.
                    comptime warps_per_block = 4
                    _enqueue_gemv_kernel_vector[
                        simd_width=simd_width,
                        rows_per_warp=rows,
                        transpose_b=transpose_b,
                        has_epilogue_fn=has_epilogue_fn,
                        has_compute_fn=has_compute_fn,
                        check_bounds=check_bounds_k,
                        pdl_level=pdl_level,
                    ](
                        c,
                        b,
                        a,
                        n,
                        m,
                        k,
                        epilogue_fn,
                        compute_fn,
                        ceildiv(n, rows * warps_per_block),
                        warp_size * warps_per_block,
                        ctx,
                    )

                def _grid_outruns_chip() {imm} -> Bool:
                    # One warp per output row needs `n` resident warps. Once that
                    # is several times what the chip can hold, the grid drains at
                    # the CTA launch/retire rate and never reaches HBM bandwidth,
                    # so the tile is worth widening. The 4x margin also keeps the
                    # widened grid above one block per SM.
                    var resident_warps = (
                        ctx.default_device_info.sm_count
                        * ctx.default_device_info.threads_per_multiprocessor
                        // warp_size
                    )
                    return n > 4 * resident_warps

                comptime multirow_max_k = (
                    _GEMV_MULTIROW_MAX_K_ITERS * warp_size * simd_width
                )

                comptime if static_K <= 0:
                    # A graph that leaves K symbolic still gets the fix; testing
                    # `k` here costs one extra instantiation, missing it costs 10x.
                    if k <= multirow_max_k and _grid_outruns_chip():
                        _rows_per_warp[_GEMV_MULTIROW_ROWS]()
                    else:
                        _one_row_per_warp()
                elif static_K <= multirow_max_k:
                    if _grid_outruns_chip():
                        _rows_per_warp[_GEMV_MULTIROW_ROWS]()
                    else:
                        _one_row_per_warp()
                else:
                    _one_row_per_warp()

        case GEMVAlgorithm.GemvKernel:

            @inline(.always)
            def _enqueue_unswapped() raises {imm}:
                comptime if has_epilogue_fn:
                    comptime kernel = gemv_kernel_epilogue_fn[
                        c_type,
                        a_type,
                        b_type,
                        EpilogueFnType,
                        pdl_level=pdl_level,
                    ]
                    ctx.enqueue_function[kernel](
                        c.to_device_buffer(ctx),
                        a.to_device_buffer(ctx),
                        b.to_device_buffer(ctx),
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=ceildiv(m, WARPS_PER_BLOCK),
                            block_dim=warp_size * WARPS_PER_BLOCK,
                            pdl_level=pdl_level,
                        ),
                        host_args=(epilogue_fn,),
                    )
                elif has_compute_fn:
                    comptime kernel = gemv_kernel_compute_fn[
                        c_type,
                        a_type,
                        b_type,
                        ComputeFnType,
                        pdl_level=pdl_level,
                    ]
                    ctx.enqueue_function[kernel](
                        c.to_device_buffer(ctx),
                        a.to_device_buffer(ctx),
                        b.to_device_buffer(ctx),
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=ceildiv(m, WARPS_PER_BLOCK),
                            block_dim=warp_size * WARPS_PER_BLOCK,
                            pdl_level=pdl_level,
                        ),
                        host_args=(compute_fn,),
                    )
                else:
                    comptime kernel = gemv_kernel[
                        c_type,
                        a_type,
                        b_type,
                        pdl_level=pdl_level,
                    ]
                    ctx.enqueue_function[kernel](
                        c.to_device_buffer(ctx),
                        a.to_device_buffer(ctx),
                        b.to_device_buffer(ctx),
                        Int32(m),
                        Int32(n),
                        Int32(k),
                        execution_config=pdl_launch_config(
                            grid_dim=ceildiv(m, WARPS_PER_BLOCK),
                            block_dim=warp_size * WARPS_PER_BLOCK,
                            pdl_level=pdl_level,
                        ),
                    )

            comptime if transpose_b:
                # The swapped launch below turns a GEVM (m == 1) into a GEMV
                # and is valid only then: with m > 1 the kernel would read only
                # row 0 of `a` and write only the first n elements of `c`,
                # leaving rows 1..m-1 uninitialized. n == 1 covers every
                # m > 1 shape that selects this kernel, so it takes the
                # unswapped launch; a wider n is a mis-routed dispatch and
                # raises rather than silently running a wrong kernel.
                if m == 1:
                    logger.info("Executing: GEMV_KERNEL (with transpose)")

                    comptime if has_epilogue_fn:
                        comptime kernel = gemv_kernel_epilogue_fn[
                            c_type,
                            b_type,
                            a_type,
                            EpilogueFnType,
                            transpose_b=transpose_b,
                            pdl_level=pdl_level,
                        ]
                        ctx.enqueue_function[kernel](
                            c.to_device_buffer(ctx),
                            b.to_device_buffer(ctx),
                            a.to_device_buffer(ctx),
                            Int32(n),
                            Int32(m),
                            Int32(k),
                            execution_config=pdl_launch_config(
                                grid_dim=ceildiv(n, WARPS_PER_BLOCK),
                                block_dim=warp_size * WARPS_PER_BLOCK,
                                pdl_level=pdl_level,
                            ),
                            host_args=(epilogue_fn,),
                        )
                    elif has_compute_fn:
                        comptime kernel = gemv_kernel_compute_fn[
                            c_type,
                            b_type,
                            a_type,
                            ComputeFnType,
                            transpose_b=transpose_b,
                            pdl_level=pdl_level,
                        ]
                        ctx.enqueue_function[kernel](
                            c.to_device_buffer(ctx),
                            b.to_device_buffer(ctx),
                            a.to_device_buffer(ctx),
                            Int32(n),
                            Int32(m),
                            Int32(k),
                            execution_config=pdl_launch_config(
                                grid_dim=ceildiv(n, WARPS_PER_BLOCK),
                                block_dim=warp_size * WARPS_PER_BLOCK,
                                pdl_level=pdl_level,
                            ),
                            host_args=(compute_fn,),
                        )
                    else:
                        comptime kernel = gemv_kernel[
                            c_type,
                            b_type,
                            a_type,
                            transpose_b=transpose_b,
                            pdl_level=pdl_level,
                        ]
                        ctx.enqueue_function[kernel](
                            c.to_device_buffer(ctx),
                            b.to_device_buffer(ctx),
                            a.to_device_buffer(ctx),
                            Int32(n),
                            Int32(m),
                            Int32(k),
                            execution_config=pdl_launch_config(
                                grid_dim=ceildiv(n, WARPS_PER_BLOCK),
                                block_dim=warp_size * WARPS_PER_BLOCK,
                                pdl_level=pdl_level,
                            ),
                        )
                elif n == 1:
                    logger.info("Executing: GEMV_KERNEL (n == 1, unswapped)")
                    _enqueue_unswapped()
                else:
                    # Unreachable from gemv_gpu's selection, where every
                    # m > 1 arm requires an aligned K and picks a split-K or
                    # vector kernel instead; only a direct
                    # gemv_gpu_dispatch call can land here.
                    raise Error(
                        t"GEMV_KERNEL transpose_b launch requires m == 1 or "
                        t"n == 1, got m={m}, n={n}, k={k}, dtype={c_type}"
                    )
            else:
                logger.info("Executing: GEMV_KERNEL (no transpose)")
                _enqueue_unswapped()

        case GEMVAlgorithm.GevmKernel:
            logger.info("Executing: GEVM_KERNEL")
            comptime if has_epilogue_fn:
                comptime kernel = gevm_kernel_epilogue_fn[
                    c_type,
                    a_type,
                    b_type,
                    EpilogueFnType,
                    tile_size=warp_size * WARPS_PER_BLOCK,
                    pdl_level=pdl_level,
                ]
                ctx.enqueue_function[kernel](
                    c.to_device_buffer(ctx),
                    a.to_device_buffer(ctx),
                    b.to_device_buffer(ctx),
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=pdl_launch_config(
                        grid_dim=ceildiv(n, warp_size),
                        block_dim=warp_size * WARPS_PER_BLOCK,
                        pdl_level=pdl_level,
                    ),
                    host_args=(epilogue_fn,),
                )
            elif has_compute_fn:
                comptime kernel = gevm_kernel_compute_fn[
                    c_type,
                    a_type,
                    b_type,
                    ComputeFnType,
                    tile_size=warp_size * WARPS_PER_BLOCK,
                    pdl_level=pdl_level,
                ]
                ctx.enqueue_function[kernel](
                    c.to_device_buffer(ctx),
                    a.to_device_buffer(ctx),
                    b.to_device_buffer(ctx),
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=pdl_launch_config(
                        grid_dim=ceildiv(n, warp_size),
                        block_dim=warp_size * WARPS_PER_BLOCK,
                        pdl_level=pdl_level,
                    ),
                    host_args=(compute_fn,),
                )
            else:
                comptime kernel = gevm_kernel[
                    c_type,
                    a_type,
                    b_type,
                    tile_size=warp_size * WARPS_PER_BLOCK,
                    pdl_level=pdl_level,
                ]
                ctx.enqueue_function[kernel](
                    c.to_device_buffer(ctx),
                    a.to_device_buffer(ctx),
                    b.to_device_buffer(ctx),
                    Int32(m),
                    Int32(n),
                    Int32(k),
                    execution_config=pdl_launch_config(
                        grid_dim=ceildiv(n, warp_size),
                        block_dim=warp_size * WARPS_PER_BLOCK,
                        pdl_level=pdl_level,
                    ),
                )

        case _:
            logger.info("Executing: MATMUL_NAIVE kernel")
            enqueue_matmul_kernel_naive[
                transpose_b=transpose_b,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](c, a, b, epilogue_fn, compute_fn, ctx)


def log_shape[
    has_mode_1: Bool, has_mode_2: Bool, name: String
](mode_1: Int, mode_2: Int,) -> None:
    """Logs the shape of a named tensor dimension pair to the info logger.

    Parameters:
        has_mode_1: When True, prefixes the first dimension value with an underscore
            to indicate a dynamic dimension.
        has_mode_2: When True, prefixes the second dimension value with an underscore.
        name: The label to print before the shape tuple.

    Args:
        mode_1: Value of the first dimension.
        mode_2: Value of the second dimension.
    """
    logger.info(
        name,
        ": (",
        "_" if has_mode_1 else "",
        mode_1,
        ", ",
        "_" if has_mode_2 else "",
        mode_2,
        ")",
        sep="",
    )


@inline(.always)
def gemv_gpu[
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    ctx: DeviceContext,
) raises:
    """Selects and dispatches the appropriate GPU GEMV kernel based on shape and hardware.

    Examines runtime dimensions M, N, K and static shape information to choose among
    GEMV_KERNEL, GEMV_KERNEL_VECTOR, GEMV_SPLIT_K, GEVM_KERNEL, and MATMUL_NAIVE variants.

    Parameters:
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level for PDL barriers.

    Args:
        c: Rank-2 output TileTensor.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=False,
        pdl_level=pdl_level,
    ](c, a, b, no_epilogue_fn, no_compute_fn, ctx)


@inline(.always)
def gemv_gpu[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Selects and dispatches a GPU GEMV kernel that stores through `epilogue_fn`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level for PDL barriers.

    Args:
        c: Rank-2 output TileTensor. Only its shape is read; `epilogue_fn`
            stores the result.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        epilogue_fn: Stores each output element.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=True,
        has_compute_fn=False,
        pdl_level=pdl_level,
    ](c, a, b, epilogue_fn, no_compute_fn, ctx)


@inline(.always)
def gemv_gpu[
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Selects and dispatches a GPU GEMV kernel that stores
    `compute_fn(idx, a @ b)` into `c`.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).
        transpose_b: When True, B is treated as transposed (N, K) row-major.
        pdl_level: Programmatic dependent launch level for PDL barriers.

    Args:
        c: Rank-2 output TileTensor.
        a: Rank-2 input matrix TileTensor.
        b: Rank-2 input vector or matrix TileTensor.
        compute_fn: Maps each output index and value to the value to store.
        ctx: Device context for kernel launch.
    """
    _gemv_gpu_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=False,
        has_compute_fn=True,
        pdl_level=pdl_level,
    ](c, a, b, no_epilogue_fn, compute_fn, ctx)


@inline(.always)
def _gemv_gpu_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    transpose_b: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor[mut=True, ...],
    a: TileTensor[mut=False, ...],
    b: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert c.rank == 2, "c must be of rank 2"
    comptime assert a.rank == 2, "a must be of rank 2"
    comptime assert b.rank == 2, "b must be of rank 2"

    comptime a_type = a.dtype
    comptime b_type = b.dtype
    comptime c_type = c.dtype

    var shape = GemmShape.get[transpose_b=False](c, a, b)
    var m = shape.M
    var n = shape.N
    var k = shape.K
    comptime simd_width = simd_width_of[a_type, target=ctx.target]()
    comptime warp_size = ctx.default_device_info.warp_size

    comptime has_M = c.static_shape[0] > -1
    comptime has_N = c.static_shape[1] > -1
    comptime has_K = a.static_shape[1] > -1
    comptime static_N = c.static_shape[1] if has_N else UNKNOWN_VALUE
    comptime static_K = a.static_shape[1] if has_K else UNKNOWN_VALUE

    logger.info("------ Dispatching to GEMV ------")

    # Log dimension static/dynamic status
    log_shape[has_M, has_K, "A"](m, k)
    log_shape[has_K, has_N, "B"](k, n)
    log_shape[has_M, has_N, "C"](m, n)

    comptime fp32_router_shape = (
        a_type == .float32
        and b_type == .float32
        and c_type == .float32
        and static_N == 128
        and static_K == 6144
    )

    # Kernel selection
    var kernel_func: GEMVAlgorithm

    if n == 1:
        comptime if a_type == .bfloat16:
            if k % simd_width == 0:
                kernel_func = GEMVAlgorithm.GemvKernelVector
            else:
                kernel_func = GEMVAlgorithm.GemvKernel
        else:
            kernel_func = GEMVAlgorithm.GemvKernel

    # The AMD small-M bounds are MI355 measurements; other targets keep the
    # fp32 128x6144 router rule.
    elif (
        m == 1
        or (
            has_N
            and has_K
            and (
                _amd_small_m_gemv_route[
                    c_type, a_type, b_type, static_N, static_K
                ](m)[0] if ctx.target.is_amd_gpu() else (
                    fp32_router_shape and m <= 16
                )
            )
        )
    ) and transpose_b == True:
        comptime if a_type in (
            DType.float32,
            DType.bfloat16,
            DType.float16,
            DType.float8_e4m3fn,
        ):
            if k % simd_width == 0:
                if ceildiv(n, 2) <= ctx.device().max_grid_dim_y():
                    kernel_func = GEMVAlgorithm.GemvSplitK
                else:
                    kernel_func = GEMVAlgorithm.GemvKernelVector
            else:
                kernel_func = GEMVAlgorithm.GemvKernel
        else:
            kernel_func = GEMVAlgorithm.GemvKernel

    elif m == 1 and n % warp_size == 0 and k % warp_size == 0:
        kernel_func = GEMVAlgorithm.GevmKernel

    else:
        kernel_func = GEMVAlgorithm.MatmulNaive

    _gemv_gpu_dispatch_impl[
        transpose_b=transpose_b,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
        pdl_level=pdl_level,
        tile_m=1,
    ](kernel_func, c, a, b, epilogue_fn, compute_fn, ctx)


# Parallelized version of Gemv


@inline(.always)
def gemv[
    parallelize: Bool,
](
    c_buf: TileTensor[mut=True, ...],
    a_buf: TileTensor[mut=False, ...],
    b_buf: TileTensor[mut=False, ...],
) raises:
    """Computes a CPU matrix-vector product C = A * b using vectorized element-wise reduction.

    Optionally parallelizes across rows. Accumulates the product of each row of A
    with the vector b into the corresponding element of c.

    Parameters:
        parallelize: When True, the reduction runs in parallel across output rows.

    Args:
        c_buf: Output TileTensor of length M.
        a_buf: Input matrix TileTensor of shape (M, K).
        b_buf: Input vector TileTensor of length K.
    """
    _gemv_cpu[
        parallelize=parallelize, has_epilogue_fn=False, has_compute_fn=False
    ](c_buf, a_buf, b_buf, no_epilogue_fn, no_compute_fn)


@inline(.always)
def _gemv_cpu[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    parallelize: Bool,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c_buf: TileTensor[mut=True, ...],
    a_buf: TileTensor[mut=False, ...],
    b_buf: TileTensor[mut=False, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
) raises:
    comptime c_type = c_buf.dtype
    comptime simd_width = simd_width_of[c_type]()

    var M = Int(a_buf.dim[0]())
    var K = Int(a_buf.dim[1]())

    @inline(.always)
    def input_fn[
        dtype: DType, width: Int
    ](idx: Coord) {var a_buf, var b_buf} -> SIMD[dtype, width]:
        return (
            a_buf.load[width=width](idx).cast[dtype]()
            * b_buf.load[width=width]((idx[1],)).cast[dtype]()
        )

    @inline(.always)
    def output_fn[
        out_type: DType, width: SIMDLength
    ](idx: Coord, value: SIMD[out_type, width]) {
        var c_buf, var epilogue_fn, var compute_fn
    }:
        comptime if has_epilogue_fn:
            var m = Int(idx[0])

            comptime for i in range(width):
                epilogue_fn[out_type, 1, alignment=1]((m + i, 0), value[i])
        elif has_compute_fn:
            var m = Int(idx[0])

            comptime for i in range(width):
                var out = compute_fn[out_type, 1, alignment=1](
                    (m + i, 0), value[i]
                )
                c_buf.store((m + i,), out.cast[c_type]())
        else:
            c_buf.store((idx[0],), value.cast[c_type]())

    @inline(.always)
    def reduce_impl[
        ty: DType, width: SIMDLength
    ](v1: SIMD[ty, width], v2: SIMD[ty, width]) -> SIMD[ty, width]:
        return v1 + v2

    _reduce_generator[reduce_dim=1](
        Coord((M, K)),
        Scalar[c_type](0),
        input_fn,
        output_fn,
        reduce_impl,
    )


def naive_gemv(
    c_buf: TileTensor[mut=True, ...],
    a_buf: TileTensor[mut=False, ...],
    b_buf: TileTensor[mut=False, ...],
):
    """Computes a reference matrix-vector product C = A * b.

    Computes each C[m] as a SIMD dot product of row m of A with b. Intended for
    correctness testing rather than performance-critical paths.

    Args:
        c_buf: Output TileTensor of length M.
        a_buf: Input matrix TileTensor of shape (M, K).
        b_buf: Input vector TileTensor of length K.
    """
    comptime c_type = c_buf.dtype
    comptime width = simd_width_of[c_type]()
    var M = Int(a_buf.dim[0]())
    var K = Int(a_buf.dim[1]())
    var vector_end = align_down(K, width)

    for m in range(M):
        var acc = SIMD[c_type, width](0)
        for k in range(0, vector_end, width):
            var a_vec = a_buf.load[width=width]((m, k))
            var b_vec = b_buf.load[width=width]((k,))
            acc += a_vec.cast[c_type]() * b_vec.cast[c_type]()
        var dot = acc.reduce_add()
        for k in range(vector_end, K):
            dot += (
                a_buf.load[width=1]((m, k)).cast[c_type]()
                * b_buf.load[width=1]((k,)).cast[c_type]()
            )
        c_buf.store((m,), dot)


struct _MmaCpAsyncGmemLoaderA[
    origin: Origin,
    //,
    a_type: DType,
    a_layout: TensorLayout,
    a_engine: TensorEngine,
    tile_m: Int,
    tile_k: Int,
    stage_cnt: Int,
]:
    """Producer warp pair (warps 0-1) for activation tiles."""

    comptime LOAD_THREADS = 64
    comptime VEC_ELEMS = simd_width_of[
        Self.a_type, target=default_accelerator()
    ]()
    comptime VEC_BYTES = Self.VEC_ELEMS * size_of[Self.a_type]()
    comptime vec_per_iter = (Self.tile_m * Self.tile_k) // (
        Self.VEC_ELEMS * Self.LOAD_THREADS
    )
    comptime per_warp_k = Self.tile_k // 4
    comptime SmemTiles = SMemTileArray2D[
        Self.a_type, Self.tile_m, Self.tile_k, Self.stage_cnt
    ]
    comptime Barriers = SMemArray[SharedMemBarrier, Self.stage_cnt * 2]
    comptime ActTensor = TileTensor[
        Self.a_type, Self.a_layout, Self.origin, Engine=Self.a_engine
    ]
    comptime swizzle = make_swizzle[8, Self.tile_k, 8]()

    @inline(.always)
    def _k_project(
        self,
        tile_k_idx: Int,
    ) -> Int:
        return (tile_k_idx // Self.per_warp_k) * self.k_each_chunk + (
            tile_k_idx % Self.per_warp_k
        )

    var act: Self.ActTensor
    var smem_a: Self.SmemTiles
    var smem_barrier: Self.Barriers
    var local_tid: Int
    var batch_idx: Int
    var cta_m: Int
    var gemm_m: Int
    var k_each_chunk: Int
    var stage: Int
    var phase: UInt32
    var need_wait: Bool
    var smem_offsets: Array[Int, Self.vec_per_iter]
    var preds: Array[Bool, Self.vec_per_iter]

    def __init__(
        out self,
        act: Self.ActTensor,
        smem_a: Self.SmemTiles,
        smem_barrier: Self.Barriers,
        local_tid: Int,
        batch_idx: Int,
        cta_m: Int,
        gemm_m: Int,
        k_each_chunk: Int,
    ):
        self.act = act
        self.smem_a = smem_a
        self.smem_barrier = smem_barrier
        self.local_tid = local_tid
        self.batch_idx = batch_idx
        self.cta_m = cta_m
        self.gemm_m = gemm_m
        self.k_each_chunk = k_each_chunk
        self.stage = 0
        self.phase = UInt32(1)
        self.need_wait = True
        self.smem_offsets = Array[Int, Self.vec_per_iter](uninitialized=True)
        self.preds = Array[Bool, Self.vec_per_iter](fill=False)

    def prepare(mut self):
        comptime for v in range(Self.vec_per_iter):
            var linear = (
                self.local_tid * Self.VEC_ELEMS
                + v * Self.LOAD_THREADS * Self.VEC_ELEMS
            )
            var m_idx = linear // Self.tile_k
            self.smem_offsets[v] = Self.swizzle(linear)
            self.preds[v] = self.cta_m + m_idx < self.gemm_m

    def issue_mainloop(mut self, k_iters: Int):
        var gmem_a_off = 0
        for loop_idx in range(k_iters):
            if self.need_wait:
                self.smem_barrier[1 + self.stage * 2][].wait(self.phase)

            var raw_next = self.stage + 1
            var next_phase = self.phase ^ (
                UInt32(1) if raw_next == Self.stage_cnt else UInt32(0)
            )
            var next_stage = 0 if raw_next == Self.stage_cnt else raw_next
            if loop_idx != k_iters - 1:
                self.need_wait = not self.smem_barrier[
                    1 + next_stage * 2
                ][].try_wait(next_phase)

            var gmem_base = self.act.unsafe_ptr().unsafe_address_space_cast[
                .global
            ]()
            var smem_tile_ptr = self.smem_a[self.stage].unsafe_ptr()
            comptime for v in range(Self.vec_per_iter):
                var linear = (
                    self.local_tid * Self.VEC_ELEMS
                    + v * Self.LOAD_THREADS * Self.VEC_ELEMS
                )
                var m_idx, k_idx = divmod(linear, Self.tile_k)
                var gmem_k = self._k_project(k_idx) + gmem_a_off
                if self.preds[v]:
                    var offset = self.act.layout[
                        linear_idx_type=type_of(self.act).linear_idx_type
                    ](Coord(self.batch_idx, self.cta_m + m_idx, gmem_k))
                    async_copy[16, bypass_L1_16B=True, l2_prefetch=128](
                        gmem_base.unsafe_offset(Int(offset)),
                        smem_tile_ptr.unsafe_offset(self.smem_offsets[v]),
                    )
                else:
                    # The grid covers ceildiv(gemm_m, tile_m) * tile_m rows;
                    # zero-fill rows past gemm_m instead of reading OOB. The
                    # epilogue's row guard discards their results.
                    async_copy[
                        Self.VEC_BYTES,
                        bypass_L1_16B=True,
                        fill=Scalar[Self.a_type](0),
                    ](
                        gmem_base,
                        smem_tile_ptr.unsafe_offset(self.smem_offsets[v]),
                        src_size=0,
                    )

            async_copy_arrive[noinc=True](self.smem_barrier[self.stage * 2])

            gmem_a_off += Self.per_warp_k
            self.stage = next_stage
            self.phase = next_phase


struct _MmaCpAsyncGmemLoaderB[
    weight_origin: ImmOrigin,
    //,
    b_type: DType,
    b_layout: TensorLayout,
    b_engine: TensorEngine,
    tile_n: Int,
    tile_k: Int,
    stage_cnt: Int,
]:
    """Producer warp pair (warps 2-3) for weight tiles."""

    comptime LOAD_THREADS = 64
    comptime VEC_ELEMS = simd_width_of[
        Self.b_type, target=default_accelerator()
    ]()
    comptime VEC_BYTES = Self.VEC_ELEMS * size_of[Self.b_type]()
    comptime vec_per_iter = (Self.tile_n * Self.tile_k) // (
        Self.VEC_ELEMS * Self.LOAD_THREADS
    )
    comptime per_warp_k = Self.tile_k // 4
    comptime SmemTiles = SMemTileArray2D[
        Self.b_type, Self.tile_n, Self.tile_k, Self.stage_cnt
    ]
    comptime Barriers = SMemArray[SharedMemBarrier, Self.stage_cnt * 2]
    comptime WeightTensor = TileTensor[
        Self.b_type, Self.b_layout, Self.weight_origin, Engine=Self.b_engine
    ]
    comptime swizzle = make_swizzle[8, Self.tile_k, 8]()

    @inline(.always)
    def _k_project(
        self,
        tile_k_idx: Int,
    ) -> Int:
        return (tile_k_idx // Self.per_warp_k) * self.k_each_chunk + (
            tile_k_idx % Self.per_warp_k
        )

    var weight: Self.WeightTensor
    var smem_b: Self.SmemTiles
    var smem_barrier: Self.Barriers
    var local_tid: Int
    var batch_idx: Int
    var cta_n: Int
    var gemm_n: Int
    var k_each_chunk: Int
    var stage: Int
    var phase: UInt32
    var need_wait: Bool
    var smem_offsets: Array[Int, Self.vec_per_iter]
    var preds: Array[Bool, Self.vec_per_iter]

    def __init__(
        out self,
        weight: Self.WeightTensor,
        smem_b: Self.SmemTiles,
        smem_barrier: Self.Barriers,
        local_tid: Int,
        batch_idx: Int,
        cta_n: Int,
        gemm_n: Int,
        k_each_chunk: Int,
    ):
        self.weight = weight
        self.smem_b = smem_b
        self.smem_barrier = smem_barrier
        self.local_tid = local_tid
        self.batch_idx = batch_idx
        self.cta_n = cta_n
        self.gemm_n = gemm_n
        self.k_each_chunk = k_each_chunk
        self.stage = 0
        self.phase = UInt32(1)
        self.need_wait = True
        self.smem_offsets = Array[Int, Self.vec_per_iter](uninitialized=True)
        self.preds = Array[Bool, Self.vec_per_iter](fill=False)

    def prepare(mut self):
        comptime for v in range(Self.vec_per_iter):
            var linear = (
                self.local_tid * Self.VEC_ELEMS
                + v * Self.LOAD_THREADS * Self.VEC_ELEMS
            )
            var n_idx = linear // Self.tile_k
            self.smem_offsets[v] = Self.swizzle(linear)
            self.preds[v] = self.cta_n + n_idx < self.gemm_n

    def issue_mainloop(mut self, k_iters: Int):
        var gmem_b_off = 0
        for loop_idx in range(k_iters):
            if self.need_wait:
                self.smem_barrier[1 + self.stage * 2][].wait(self.phase)

            var raw_next = self.stage + 1
            var next_phase = self.phase ^ (
                UInt32(1) if raw_next == Self.stage_cnt else UInt32(0)
            )
            var next_stage = 0 if raw_next == Self.stage_cnt else raw_next
            if loop_idx != k_iters - 1:
                self.need_wait = not self.smem_barrier[
                    1 + next_stage * 2
                ][].try_wait(next_phase)

            var gmem_base = self.weight.unsafe_ptr().unsafe_address_space_cast[
                .global
            ]()
            var smem_tile_ptr = self.smem_b[self.stage].unsafe_ptr()
            comptime for v in range(Self.vec_per_iter):
                var linear = (
                    self.local_tid * Self.VEC_ELEMS
                    + v * Self.LOAD_THREADS * Self.VEC_ELEMS
                )
                var n_idx, k_idx = divmod(linear, Self.tile_k)
                var gmem_k = self._k_project(k_idx) + gmem_b_off
                if self.preds[v]:
                    var offset = self.weight.layout[
                        linear_idx_type=type_of(self.weight).linear_idx_type
                    ](Coord(self.batch_idx, self.cta_n + n_idx, gmem_k))
                    async_copy[16, bypass_L1_16B=True, l2_prefetch=128](
                        gmem_base.unsafe_offset(Int(offset)),
                        smem_tile_ptr.unsafe_offset(self.smem_offsets[v]),
                    )
                else:
                    async_copy[
                        Self.VEC_BYTES,
                        bypass_L1_16B=True,
                        fill=Scalar[Self.b_type](0),
                    ](
                        gmem_base,
                        smem_tile_ptr.unsafe_offset(self.smem_offsets[v]),
                        src_size=0,
                    )

            async_copy_arrive[noinc=True](self.smem_barrier[self.stage * 2])

            gmem_b_off += Self.per_warp_k
            self.stage = next_stage
            self.phase = next_phase


struct _MmaCpAsyncMmaComputer[
    out_origin: MutOrigin,
    //,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    accum_type: DType,
    tile_m: Int,
    tile_n: Int,
    tile_k: Int,
    stage_cnt: Int,
    swapAB: Bool = False,
]:
    """Consumer warp group (warps 4-7) for tensor-core MMA with 4-way split-K.
    """

    comptime COMPUTE_THREADS = 128
    comptime per_warp_k = Self.tile_k // 4
    comptime k_phases = Self.per_warp_k // 16
    comptime SmemTilesA = SMemTileArray2D[
        Self.a_type, Self.tile_m, Self.tile_k, Self.stage_cnt
    ]
    comptime SmemTilesB = SMemTileArray2D[
        Self.b_type, Self.tile_n, Self.tile_k, Self.stage_cnt
    ]
    comptime Barriers = SMemArray[SharedMemBarrier, Self.stage_cnt * 2]
    comptime swizzle_a = make_swizzle[8, Self.tile_k, 8]()
    comptime swizzle_b = make_swizzle[8, Self.tile_k, 8]()

    var smem_a: Self.SmemTilesA
    var smem_b: Self.SmemTilesB
    var smem_barrier: Self.Barriers
    var out_ptr: MutPointer[Scalar[Self.c_type], Self.out_origin]
    var compute_warp: Int
    var lane_idx: Int
    var warp_k_off: Int
    var cta_m: Int
    var cta_n: Int
    var gemm_m: Int
    var gemm_n: Int
    var stage: Int
    var phase: UInt32
    var acc: SIMD[Self.accum_type, 4]

    def __init__(
        out self,
        smem_a: Self.SmemTilesA,
        smem_b: Self.SmemTilesB,
        smem_barrier: Self.Barriers,
        out_ptr: MutPointer[Scalar[Self.c_type], Self.out_origin],
        compute_warp: Int,
        lane_idx: Int,
        warp_k_off: Int,
        cta_m: Int,
        cta_n: Int,
        gemm_m: Int,
        gemm_n: Int,
    ):
        self.smem_a = smem_a
        self.smem_b = smem_b
        self.smem_barrier = smem_barrier
        self.out_ptr = out_ptr
        self.compute_warp = compute_warp
        self.lane_idx = lane_idx
        self.warp_k_off = warp_k_off
        self.cta_m = cta_m
        self.cta_n = cta_n
        self.gemm_m = gemm_m
        self.gemm_n = gemm_n
        self.stage = 0
        self.phase = UInt32(0)
        self.acc = SIMD[Self.accum_type, 4](0)

    def issue_mainloop(mut self, k_iters: Int):
        for loop_idx in range(k_iters):
            self.smem_barrier[self.stage * 2][].wait(self.phase)

            var a_tile_ptr = self.smem_a[self.stage].unsafe_ptr()
            var b_tile_ptr = self.smem_b[self.stage].unsafe_ptr()
            comptime for phase in range(Self.k_phases):
                var k_in_tile = self.warp_k_off + phase * 16

                # ld_matrix for A (16x16 bf16 block).
                var a_m_idx = self.lane_idx % 16
                var a_k_base = k_in_tile + (self.lane_idx // 16) * 8
                var a_reg = ld_matrix[8](
                    a_tile_ptr.unsafe_offset(
                        Self.swizzle_a(a_m_idx * Self.tile_k + a_k_base)
                    )
                )

                # ld_matrix for B (8x16 bf16 block).
                var b_n_idx = self.lane_idx % 8
                var b_k_base = k_in_tile + (self.lane_idx // 8) * 8
                if b_k_base >= Self.tile_k:
                    b_k_base = k_in_tile
                var b_reg_full = ld_matrix[8](
                    b_tile_ptr.unsafe_offset(
                        Self.swizzle_b(b_n_idx * Self.tile_k + b_k_base)
                    )
                )
                var b_reg = SIMD[Self.b_type, 4](
                    b_reg_full[0], b_reg_full[1], b_reg_full[2], b_reg_full[3]
                )

                mma(self.acc, a_reg, b_reg, self.acc)

            _ = self.smem_barrier[self.stage * 2 + 1][].arrive()

            var raw_next = self.stage + 1
            self.phase = self.phase ^ (
                UInt32(1) if raw_next == Self.stage_cnt else UInt32(0)
            )
            self.stage = 0 if raw_next == Self.stage_cnt else raw_next

    def epi[
        EpilogueFnType: ElementwiseEpilogueFn,
        ComputeFnType: ElementwiseComputeFn,
        //,
        has_epilogue_fn: Bool,
        has_compute_fn: Bool,
    ](mut self, epilogue_fn: EpilogueFnType, compute_fn: ComputeFnType):
        """Epilogue: reduce acc across 4 compute-warp partials, write the C tile.

        The output buffer is always row-major `[M, N]`. When `swapAB`, the
        launcher fed the kernel the transposed problem (A=weight, B=act, with
        `gemm_m`/`gemm_n` = N/M), so this CTA's tile covers N in the m-direction
        and M in the n-direction; the store transposes index order back into the
        row-major `[M, N]` buffer (row stride = N = `gemm_m`).

        Parameters:
            EpilogueFnType: Type of `epilogue_fn` (inferred).
            ComputeFnType: Type of `compute_fn` (inferred).
            has_epilogue_fn: Whether `epilogue_fn` stores each output
                element instead of the kernel.
            has_compute_fn: Whether to store `compute_fn` applied to each
                output element instead of the element itself.

        Args:
            epilogue_fn: Stores each output element. Ignored unless
                `has_epilogue_fn`.
            compute_fn: Maps each output index and value to the value to
                store. Ignored unless `has_compute_fn`.
        """
        var smem_epi = self.smem_a.ptr.unsafe_bitcast[Scalar[Self.accum_type]]()
        var base_off = self.compute_warp * Self.tile_m * Self.tile_n
        var m0 = self.lane_idx // 4
        var n0 = (self.lane_idx % 4) * 2

        smem_epi.unsafe_offset(base_off + m0 * Self.tile_n + n0)[] = self.acc[0]
        smem_epi.unsafe_offset(
            base_off + m0 * Self.tile_n + n0 + 1
        )[] = self.acc[1]
        smem_epi.unsafe_offset(
            base_off + (m0 + 8) * Self.tile_n + n0
        )[] = self.acc[2]
        smem_epi.unsafe_offset(
            base_off + (m0 + 8) * Self.tile_n + n0 + 1
        )[] = self.acc[3]

        named_barrier[Int32(Self.COMPUTE_THREADS)](Int32(1))

        if self.compute_warp == 0:
            comptime out_per_thread = (Self.tile_m * Self.tile_n + 31) // 32

            comptime for r in range(out_per_thread):
                var lin = r * 32 + self.lane_idx
                var m_idx = lin % Self.tile_m
                var n_idx = lin // Self.tile_m

                var total = Scalar[Self.accum_type](0)
                comptime for w in range(4):
                    total += smem_epi.unsafe_offset(
                        w * Self.tile_m * Self.tile_n
                        + m_idx * Self.tile_n
                        + n_idx
                    )[]

                if (
                    self.cta_m + m_idx < self.gemm_m
                    and self.cta_n + n_idx < self.gemm_n
                ):
                    # True output coordinate in the row-major [M, N] buffer.
                    # Non-swap: (row=M, col=N) = (cta_m+m, cta_n+n), stride gemm_n.
                    # Swap:     (row=M, col=N) = (cta_n+n, cta_m+m), stride gemm_m
                    #           (the kernel's gemm_m == true N under swapAB).
                    var out_row = (self.cta_n + n_idx) if Self.swapAB else (
                        self.cta_m + m_idx
                    )
                    var out_col = (self.cta_m + m_idx) if Self.swapAB else (
                        self.cta_n + n_idx
                    )
                    var out_stride = self.gemm_m if Self.swapAB else self.gemm_n
                    var out_off = out_row * out_stride + out_col

                    comptime if has_epilogue_fn:
                        epilogue_fn[Self.c_type, 1, alignment=1](
                            (out_row, out_col), total.cast[Self.c_type]()
                        )
                    else:
                        var out = total.cast[Self.c_type]()
                        comptime if has_compute_fn:
                            out = compute_fn[Self.c_type, 1, alignment=1](
                                (out_row, out_col), out
                            )
                        self.out_ptr.unsafe_offset(out_off)[] = out


struct _MmaCpAsyncSmem[
    a_type: DType,
    tile_m: Int,
    tile_n: Int,
    tile_k: Int,
    stage_cnt: Int,
]:
    comptime SmemA = SMemTileArray2D[
        Self.a_type, Self.tile_m, Self.tile_k, Self.stage_cnt
    ]
    comptime SmemB = SMemTileArray2D[
        Self.a_type, Self.tile_n, Self.tile_k, Self.stage_cnt
    ]
    comptime Barriers = SMemArray[SharedMemBarrier, Self.stage_cnt * 2]

    var a_engine: Array[Scalar[Self.a_type], Self.SmemA.num_elements]
    var b_engine: Array[Scalar[Self.a_type], Self.SmemB.num_elements]
    var barrier_storage: Self.Barriers.Storage

    @inline(.always)
    def a_tiles(ref[AddressSpace.shared] self) -> Self.SmemA:
        return Self.SmemA(self.a_engine.unsafe_ptr())

    @inline(.always)
    def b_tiles(ref[AddressSpace.shared] self) -> Self.SmemB:
        return Self.SmemB(self.b_engine.unsafe_ptr())

    @inline(.always)
    def barriers(ref[AddressSpace.shared] self) -> Self.Barriers:
        return Self.Barriers(self.barrier_storage)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256))
)
@__name(
    t"gemm_mma_cpasync_{c_type}_{a_type}_{b_type}_{tile_k}_{stage_cnt}",
)
def gemm_mma_cpasync_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_engine: TensorEngine,
    a_engine: TensorEngine,
    b_engine: TensorEngine,
    *,
    tile_m: Int = 16,
    tile_n: Int = 8,
    tile_k: Int = 128,
    stage_cnt: Int = 2,
    accum_type: DType = .float32,
    pdl_level: PDLLevel = PDLLevel(),
    swapAB: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    gemm_m: Int32,
    gemm_k: Int32,
    gemm_n: Int32,
    batch_size: Int32,
):
    _gemm_mma_cpasync_kernel_impl[
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        stage_cnt=stage_cnt,
        accum_type=accum_type,
        has_epilogue_fn=False,
        has_compute_fn=False,
        pdl_level=pdl_level,
        swapAB=swapAB,
    ](
        output,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        no_epilogue_fn,
        no_compute_fn,
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256))
)
@__name(
    t"gemm_mma_cpasync_epilogue_fn_{c_type}_{a_type}_{b_type}_{tile_k}_{stage_cnt}",
)
def gemm_mma_cpasync_kernel_epilogue_fn[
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
    *,
    tile_m: Int = 16,
    tile_n: Int = 8,
    tile_k: Int = 128,
    stage_cnt: Int = 2,
    accum_type: DType = .float32,
    pdl_level: PDLLevel = PDLLevel(),
    swapAB: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    gemm_m: Int32,
    gemm_k: Int32,
    gemm_n: Int32,
    batch_size: Int32,
    epilogue_fn: EpilogueFnType,
):
    """`gemm_mma_cpasync_kernel` that writes its output through
    `epilogue_fn`.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        b_type: Weight element type.
        c_layout: Layout of the output tensor.
        a_layout: Layout of the activation tensor.
        b_layout: Layout of the weight tensor.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation tensor.
        b_engine: Engine of the weight tensor.
        EpilogueFnType: Type of `epilogue_fn`.
        tile_m: CTA tile rows; must be 16 for the m16n8k16 MMA.
        tile_n: CTA tile columns; must be 8 for the m16n8k16 MMA.
        tile_k: K-dimension tile size.
        stage_cnt: Number of shared-memory pipeline stages.
        accum_type: Accumulation precision type.
        pdl_level: Programmatic dependent launch level.
        swapAB: Whether the launcher fed the weight to the A operand slot.

    Args:
        output: Row-major `[batch, M, N]` output tensor. Only its shape is
            read; `epilogue_fn` stores the result.
        act: Activation tensor, the A operand.
        weight: Weight tensor, the B operand.
        gemm_m: Rows of the A operand.
        gemm_k: Reduction dimension.
        gemm_n: Rows of the B operand.
        batch_size: Batch size.
        epilogue_fn: Stores each output element.
    """
    _gemm_mma_cpasync_kernel_impl[
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        stage_cnt=stage_cnt,
        accum_type=accum_type,
        has_epilogue_fn=True,
        has_compute_fn=False,
        pdl_level=pdl_level,
        swapAB=swapAB,
    ](
        output,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        epilogue_fn,
        no_compute_fn,
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256))
)
@__name(
    t"gemm_mma_cpasync_compute_fn_{c_type}_{a_type}_{b_type}_{tile_k}_{stage_cnt}",
)
def gemm_mma_cpasync_kernel_compute_fn[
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
    *,
    tile_m: Int = 16,
    tile_n: Int = 8,
    tile_k: Int = 128,
    stage_cnt: Int = 2,
    accum_type: DType = .float32,
    pdl_level: PDLLevel = PDLLevel(),
    swapAB: Bool = False,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    gemm_m: Int32,
    gemm_k: Int32,
    gemm_n: Int32,
    batch_size: Int32,
    compute_fn: ComputeFnType,
):
    """`gemm_mma_cpasync_kernel` that stores `compute_fn` applied to each
    output element.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        b_type: Weight element type.
        c_layout: Layout of the output tensor.
        a_layout: Layout of the activation tensor.
        b_layout: Layout of the weight tensor.
        c_engine: Engine of the output tensor.
        a_engine: Engine of the activation tensor.
        b_engine: Engine of the weight tensor.
        ComputeFnType: Type of `compute_fn`.
        tile_m: CTA tile rows; must be 16 for the m16n8k16 MMA.
        tile_n: CTA tile columns; must be 8 for the m16n8k16 MMA.
        tile_k: K-dimension tile size.
        stage_cnt: Number of shared-memory pipeline stages.
        accum_type: Accumulation precision type.
        pdl_level: Programmatic dependent launch level.
        swapAB: Whether the launcher fed the weight to the A operand slot.

    Args:
        output: Row-major `[batch, M, N]` output tensor.
        act: Activation tensor, the A operand.
        weight: Weight tensor, the B operand.
        gemm_m: Rows of the A operand.
        gemm_k: Reduction dimension.
        gemm_n: Rows of the B operand.
        batch_size: Batch size.
        compute_fn: Maps each output index and value to the value to store.
    """
    _gemm_mma_cpasync_kernel_impl[
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        stage_cnt=stage_cnt,
        accum_type=accum_type,
        has_epilogue_fn=False,
        has_compute_fn=True,
        pdl_level=pdl_level,
        swapAB=swapAB,
    ](
        output,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        no_epilogue_fn,
        compute_fn,
    )


@inline(.always)
def _gemm_mma_cpasync_kernel_impl[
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
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    tile_m: Int,
    tile_n: Int,
    tile_k: Int,
    stage_cnt: Int,
    accum_type: DType,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
    swapAB: Bool,
](
    output: TileTensor[c_type, c_layout, MutAnyOrigin, Engine=c_engine],
    act: TileTensor[a_type, a_layout, ImmAnyOrigin, Engine=a_engine],
    weight: TileTensor[b_type, b_layout, ImmAnyOrigin, Engine=b_engine],
    gemm_m: Int32,
    gemm_k: Int32,
    gemm_n: Int32,
    batch_size: Int32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    var _gemm_m = Int(gemm_m)
    var _gemm_k = Int(gemm_k)
    var _gemm_n = Int(gemm_n)
    var _batch_size = Int(batch_size)
    comptime assert (
        CompilationTarget.current()._has_blackwell_tcgen05()
    ), "gemm_mma_cpasync requires an sm_10x GPU"
    comptime assert tile_m == 16, "tile_m must be 16 for m16n8k16 MMA"
    comptime assert tile_n == 8, "tile_n must be 8 for m16n8k16 MMA"
    comptime assert tile_k % 64 == 0, "tile_k must be a multiple of 64"
    comptime assert stage_cnt >= 1, "stage_cnt must be at least 1"

    comptime LOAD_THREADS = 64
    comptime COMPUTE_THREADS = 128
    comptime VEC_ELEMS = simd_width_of[a_type, target=default_accelerator()]()
    comptime VEC_BYTES = VEC_ELEMS * size_of[a_type]()

    var tid = thread_idx.x
    var warp_idx_ = warp_id()
    var lane_idx_ = lane_id()

    # CTA tile origin.
    var cta_m = tile_m * block_idx.x
    var cta_n = tile_n * block_idx.y
    var batch_idx = block_idx.z

    var out_ptr = output.unsafe_ptr().unsafe_offset(
        batch_idx * _gemm_m * _gemm_n
    )

    # K-loop parameters.
    var k_iters = _gemm_k // tile_k
    comptime mma_warp_cnt = 4
    comptime per_warp_k = tile_k // mma_warp_cnt
    var k_each_chunk = _gemm_k // mma_warp_cnt

    var a_local_tid = tid
    var b_local_tid = tid - LOAD_THREADS
    var compute_warp = warp_idx_ - 4

    comptime SmemType = _MmaCpAsyncSmem[
        a_type, tile_m, tile_n, tile_k, stage_cnt
    ]
    ref smem = external_memory[
        UInt8,
        address_space=.shared,
        alignment=128,
    ]().unsafe_bitcast[SmemType]()[]
    var smem_a = smem.a_tiles()
    var smem_b = smem.b_tiles()
    var smem_barrier = smem.barriers()

    if warp_idx_ == 4:
        for stage in range(stage_cnt):
            smem_barrier[stage * 2 + 0][].init(Int32(LOAD_THREADS * 2))
            smem_barrier[stage * 2 + 1][].init(Int32(COMPUTE_THREADS))
    barrier()

    # PDL selective gating: only the activation loader waits on the producer so
    # the weight load streams during it (B must be a weight loaded straight
    # from the checkpoint, never written by a predecessor). The launcher
    # routes the activation to the A loader normally, or to the B loader under
    # `swapAB` (where the weight becomes the free-streaming A operand).
    if warp_idx_ < 2:
        comptime if pdl_level > PDLLevel.OFF and not swapAB:
            wait_on_dependent_grids()
        var loader = _MmaCpAsyncGmemLoaderA[
            a_type,
            type_of(act).LayoutType,
            type_of(act).Engine,
            tile_m,
            tile_k,
            stage_cnt,
        ](
            act,
            smem_a,
            smem_barrier,
            Int(a_local_tid),
            batch_idx,
            cta_m,
            _gemm_m,
            k_each_chunk,
        )
        loader.prepare()
        loader.issue_mainloop(k_iters)

    elif warp_idx_ < 4:
        comptime if pdl_level > PDLLevel.OFF and swapAB:
            wait_on_dependent_grids()
        comptime LoaderB = _MmaCpAsyncGmemLoaderB[
            weight_origin=weight.origin,
            a_type,
            type_of(weight).LayoutType,
            type_of(weight).Engine,
            tile_n,
            tile_k,
            stage_cnt,
        ]
        var loader = LoaderB(
            rebind[LoaderB.WeightTensor](weight),
            smem_b,
            smem_barrier,
            Int(b_local_tid),
            batch_idx,
            cta_n,
            _gemm_n,
            k_each_chunk,
        )
        loader.prepare()
        loader.issue_mainloop(k_iters)

    else:
        # A closure can read what the predecessor grid writes, such as a
        # residual. These warps skip the loaders' wait, and the barriers after
        # that wait do not keep their read-only loads below it (see
        # `wait_on_dependent_grids`).
        comptime if pdl_level > PDLLevel.OFF and (
            has_epilogue_fn or has_compute_fn
        ):
            wait_on_dependent_grids()
        var computer = _MmaCpAsyncMmaComputer[
            c_type,
            a_type,
            a_type,
            accum_type,
            tile_m,
            tile_n,
            tile_k,
            stage_cnt,
            swapAB=swapAB,
        ](
            smem_a,
            smem_b,
            smem_barrier,
            out_ptr,
            Int(compute_warp),
            Int(lane_idx_),
            Int(compute_warp) * per_warp_k,
            cta_m,
            cta_n,
            _gemm_m,
            _gemm_n,
        )
        computer.issue_mainloop(k_iters)
        computer.epi[
            has_epilogue_fn=has_epilogue_fn, has_compute_fn=has_compute_fn
        ](epilogue_fn, compute_fn)

    comptime if pdl_level > PDLLevel.OFF:
        launch_dependent_grids()


def gemm_mma_cpasync[
    pdl_level: PDLLevel = PDLLevel(),
    tile_k: Int = 128,
    swapAB: Bool = False,
](
    c: TileTensor[mut=True, ...],
    act: TileTensor[mut=False, ...],
    weight: TileTensor[mut=False, ...],
    gemm_m: Int,
    gemm_k: Int,
    gemm_n: Int,
    batch_size: Int,
    ctx: DeviceContext,
) raises:
    """Launch the batched GEMM tensor-core kernel.

    C[gemm_m, gemm_n] = act[gemm_m, K] x weight[gemm_n, K]^T.

    The caller always passes `act`/`weight`/`c` with the same shapes regardless
    of `swapAB`, and `c` is always written as a row-major `[gemm_m, gemm_n]`
    (`[M, N]`) buffer. `swapAB` only changes the internal tiling: when True the
    weight is fed to the A (free-streaming) operand slot and the activation to
    the B slot (so the grid tiles N by `tile_m` and M by `tile_n`), and the
    epilogue transposes the store back into the row-major `[M, N]` buffer. This
    makes the large weight the producer-independent operand for PDL overlap at
    small M (decode), while keeping the output layout identical.

    Parameters:
        pdl_level: Programmatic dependent launch level for PDL barriers.
        tile_k: K-dimension tile size for the MMA kernel (defaults to 128).
        swapAB: When True, feeds the weight to the A operand slot and the
            activation to the B slot for PDL overlap at small M.

    Args:
        c:          Output, shape (gemm_m, gemm_n) or (batch, gemm_m, gemm_n),
                    always row-major.
        act:        Activation, shape (gemm_m, gemm_k) or (batch, gemm_m, gemm_k).
        weight:     Weight, shape (gemm_n, gemm_k) or (batch, gemm_n, gemm_k).
        gemm_m:     Activation rows (output rows, M).
        gemm_k:     Reduction dimension.
        gemm_n:     Weight rows (output cols, N).
        batch_size: Batch size; ignored for 2D inputs (treated as 1).
        ctx:        GPU device context.
    """
    _gemm_mma_cpasync_impl[
        pdl_level=pdl_level,
        tile_k=tile_k,
        has_epilogue_fn=False,
        has_compute_fn=False,
        swapAB=swapAB,
    ](
        c,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        no_epilogue_fn,
        no_compute_fn,
        ctx,
    )


def gemm_mma_cpasync[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    pdl_level: PDLLevel = PDLLevel(),
    tile_k: Int = 128,
    swapAB: Bool = False,
](
    c: TileTensor[mut=True, ...],
    act: TileTensor[mut=False, ...],
    weight: TileTensor[mut=False, ...],
    gemm_m: Int,
    gemm_k: Int,
    gemm_n: Int,
    batch_size: Int,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Launches the batched GEMM tensor-core kernel, writing
    `act @ weight^T` through `epilogue_fn`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        pdl_level: Programmatic dependent launch level for PDL barriers.
        tile_k: K-dimension tile size for the MMA kernel (defaults to 128).
        swapAB: When True, feeds the weight to the A operand slot and the
            activation to the B slot for PDL overlap at small M.

    Args:
        c: Output, shape (gemm_m, gemm_n) or (batch, gemm_m, gemm_n),
            always row-major. Only its shape is read; `epilogue_fn` stores
            the result.
        act: Activation, shape (gemm_m, gemm_k) or (batch, gemm_m, gemm_k).
        weight: Weight, shape (gemm_n, gemm_k) or (batch, gemm_n, gemm_k).
        gemm_m: Activation rows (output rows, M).
        gemm_k: Reduction dimension.
        gemm_n: Weight rows (output cols, N).
        batch_size: Batch size; ignored for 2D inputs (treated as 1).
        epilogue_fn: Stores each output element.
        ctx: GPU device context.
    """
    _gemm_mma_cpasync_impl[
        pdl_level=pdl_level,
        tile_k=tile_k,
        has_epilogue_fn=True,
        has_compute_fn=False,
        swapAB=swapAB,
    ](
        c,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        epilogue_fn,
        no_compute_fn,
        ctx,
    )


def gemm_mma_cpasync[
    ComputeFnType: ElementwiseComputeFn,
    //,
    pdl_level: PDLLevel = PDLLevel(),
    tile_k: Int = 128,
    swapAB: Bool = False,
](
    c: TileTensor[mut=True, ...],
    act: TileTensor[mut=False, ...],
    weight: TileTensor[mut=False, ...],
    gemm_m: Int,
    gemm_k: Int,
    gemm_n: Int,
    batch_size: Int,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Launches the batched GEMM tensor-core kernel, storing
    `compute_fn(idx, act @ weight^T)` into `c`.

    Parameters:
        ComputeFnType: Type of `compute_fn` (inferred).
        pdl_level: Programmatic dependent launch level for PDL barriers.
        tile_k: K-dimension tile size for the MMA kernel (defaults to 128).
        swapAB: When True, feeds the weight to the A operand slot and the
            activation to the B slot for PDL overlap at small M.

    Args:
        c: Output, shape (gemm_m, gemm_n) or (batch, gemm_m, gemm_n),
            always row-major.
        act: Activation, shape (gemm_m, gemm_k) or (batch, gemm_m, gemm_k).
        weight: Weight, shape (gemm_n, gemm_k) or (batch, gemm_n, gemm_k).
        gemm_m: Activation rows (output rows, M).
        gemm_k: Reduction dimension.
        gemm_n: Weight rows (output cols, N).
        batch_size: Batch size; ignored for 2D inputs (treated as 1).
        compute_fn: Maps each output index and value to the value to store.
        ctx: GPU device context.
    """
    _gemm_mma_cpasync_impl[
        pdl_level=pdl_level,
        tile_k=tile_k,
        has_epilogue_fn=False,
        has_compute_fn=True,
        swapAB=swapAB,
    ](
        c,
        act,
        weight,
        gemm_m,
        gemm_k,
        gemm_n,
        batch_size,
        no_epilogue_fn,
        compute_fn,
        ctx,
    )


@inline(.always)
def _gemm_mma_cpasync_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    pdl_level: PDLLevel,
    tile_k: Int,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    swapAB: Bool,
](
    c: TileTensor[mut=True, ...],
    act: TileTensor[mut=False, ...],
    weight: TileTensor[mut=False, ...],
    gemm_m: Int,
    gemm_k: Int,
    gemm_n: Int,
    batch_size: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    comptime assert (
        act.rank in (2, 3) and act.rank == weight.rank == c.rank
    ), "act, weight, and c must have the same rank and be 2D or 3D"

    comptime is_batched = act.rank == 3

    comptime c_type = c.dtype
    comptime a_type = act.dtype
    comptime b_type = weight.dtype

    comptime assert a_type == b_type, "a_type and b_type must be the same"
    comptime assert a_type == .bfloat16, "a_type/b_type must be bfloat16"
    # Output may be bfloat16 (production) or float32 (accuracy verification): the
    # kernel always accumulates in f32 and only casts to c_type on store, so an
    # f32 output simply skips the final bf16 rounding.
    comptime assert c_type in (
        DType.bfloat16,
        DType.float32,
    ), "c_type must be bfloat16 or float32"
    comptime assert (
        ctx.target._has_blackwell_tcgen05()
    ), "This kernel is only supported on sm_10x GPUs"

    comptime tile_m = 16
    comptime tile_n = 8

    comptime per_stage = (
        (tile_m + tile_n) * tile_k * size_of[a_type]()
        + 2 * size_of[SharedMemBarrier]()
    )
    comptime smem_bytes = (
        ctx.default_device_info.shared_memory_per_multiprocessor - 1024
    )
    comptime stage_cnt = smem_bytes // per_stage

    logger.info("------ Dispatching gemm_mma_cpasync ------")
    logger.info(
        "batch=",
        Int32(batch_size),
        " gemm_m=",
        gemm_m,
        " gemm_k=",
        Int32(gemm_k),
        " gemm_n=",
        gemm_n,
        " stage_cnt=",
        stage_cnt,
    )

    # Kernel-facing dims: under swapAB the A operand is the weight (rows = N) and
    # the B operand is the activation (rows = M), so the kernel sees gemm_m=N,
    # gemm_n=M. The output buffer `c` stays row-major [M, N]; the epilogue
    # transposes the store. Grid tiles the A-operand rows by tile_m, B by tile_n.
    var k_gemm_m = gemm_n if swapAB else gemm_m
    var k_gemm_n = gemm_m if swapAB else gemm_n
    comptime if is_batched:
        comptime if swapAB:
            _enqueue_gemm_mma_cpasync[
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                stage_cnt=stage_cnt,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                swapAB=swapAB,
            ](
                c,
                weight,
                act,
                k_gemm_m,
                gemm_k,
                k_gemm_n,
                batch_size,
                epilogue_fn,
                compute_fn,
                ctx,
            )
        else:
            _enqueue_gemm_mma_cpasync[
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                stage_cnt=stage_cnt,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                swapAB=swapAB,
            ](
                c,
                act,
                weight,
                k_gemm_m,
                gemm_k,
                k_gemm_n,
                batch_size,
                epilogue_fn,
                compute_fn,
                ctx,
            )
    else:
        var c3d = _to_batched_3d(c)
        var a3d = _to_batched_3d(act)
        var w3d = _to_batched_3d(weight)
        comptime if swapAB:
            _enqueue_gemm_mma_cpasync[
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                stage_cnt=stage_cnt,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                swapAB=swapAB,
            ](
                c3d,
                w3d,
                a3d,
                k_gemm_m,
                gemm_k,
                k_gemm_n,
                1,
                epilogue_fn,
                compute_fn,
                ctx,
            )
        else:
            _enqueue_gemm_mma_cpasync[
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                stage_cnt=stage_cnt,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                pdl_level=pdl_level,
                swapAB=swapAB,
            ](
                c3d,
                a3d,
                w3d,
                k_gemm_m,
                gemm_k,
                k_gemm_n,
                1,
                epilogue_fn,
                compute_fn,
                ctx,
            )


@inline(.always)
def _enqueue_gemm_mma_cpasync[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    *,
    tile_m: Int,
    tile_n: Int,
    tile_k: Int,
    stage_cnt: Int,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
    pdl_level: PDLLevel,
    swapAB: Bool,
](
    c: TileTensor[mut=True, ...],
    a_operand: TileTensor[mut=False, ...],
    b_operand: TileTensor[mut=False, ...],
    k_gemm_m: Int,
    gemm_k: Int,
    k_gemm_n: Int,
    batch_size: Int,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
) raises:
    """Enqueues `gemm_mma_cpasync` on its kernel-facing A and B operands,
    selecting the store-closure or compute-closure kernel when
    `has_epilogue_fn` or `has_compute_fn` is set."""
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "pass either epilogue_fn or compute_fn, not both"
    comptime TOTAL_THREADS = 256
    comptime smem_size = size_of[
        _MmaCpAsyncSmem[a_operand.dtype, tile_m, tile_n, tile_k, stage_cnt]
    ]()
    var grid_x = ceildiv(k_gemm_m, tile_m)
    var grid_y = ceildiv(k_gemm_n, tile_n)

    comptime if has_epilogue_fn:
        comptime kernel = gemm_mma_cpasync_kernel_epilogue_fn[
            c.dtype,
            a_operand.dtype,
            b_operand.dtype,
            type_of(c).LayoutType,
            type_of(a_operand).LayoutType,
            type_of(b_operand).LayoutType,
            type_of(c).Engine,
            type_of(a_operand).Engine,
            type_of(b_operand).Engine,
            EpilogueFnType,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            stage_cnt=stage_cnt,
            pdl_level=pdl_level,
            swapAB=swapAB,
        ]
        ctx.enqueue_function[kernel](
            c,
            a_operand,
            b_operand,
            Int32(k_gemm_m),
            Int32(gemm_k),
            Int32(k_gemm_n),
            Int32(batch_size),
            execution_config=pdl_launch_config(
                grid_dim=(grid_x, grid_y, batch_size),
                block_dim=TOTAL_THREADS,
                shared_mem_bytes=smem_size,
                pdl_level=pdl_level,
            ),
            host_args=(epilogue_fn,),
        )
    elif has_compute_fn:
        comptime kernel = gemm_mma_cpasync_kernel_compute_fn[
            c.dtype,
            a_operand.dtype,
            b_operand.dtype,
            type_of(c).LayoutType,
            type_of(a_operand).LayoutType,
            type_of(b_operand).LayoutType,
            type_of(c).Engine,
            type_of(a_operand).Engine,
            type_of(b_operand).Engine,
            ComputeFnType,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            stage_cnt=stage_cnt,
            pdl_level=pdl_level,
            swapAB=swapAB,
        ]
        ctx.enqueue_function[kernel](
            c,
            a_operand,
            b_operand,
            Int32(k_gemm_m),
            Int32(gemm_k),
            Int32(k_gemm_n),
            Int32(batch_size),
            execution_config=pdl_launch_config(
                grid_dim=(grid_x, grid_y, batch_size),
                block_dim=TOTAL_THREADS,
                shared_mem_bytes=smem_size,
                pdl_level=pdl_level,
            ),
            host_args=(compute_fn,),
        )
    else:
        comptime kernel = gemm_mma_cpasync_kernel[
            c.dtype,
            a_operand.dtype,
            b_operand.dtype,
            type_of(c).LayoutType,
            type_of(a_operand).LayoutType,
            type_of(b_operand).LayoutType,
            type_of(c).Engine,
            type_of(a_operand).Engine,
            type_of(b_operand).Engine,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            stage_cnt=stage_cnt,
            pdl_level=pdl_level,
            swapAB=swapAB,
        ]
        ctx.enqueue_function[kernel](
            c,
            a_operand,
            b_operand,
            Int32(k_gemm_m),
            Int32(gemm_k),
            Int32(k_gemm_n),
            Int32(batch_size),
            execution_config=pdl_launch_config(
                grid_dim=(grid_x, grid_y, batch_size),
                block_dim=TOTAL_THREADS,
                shared_mem_bytes=smem_size,
                pdl_level=pdl_level,
            ),
        )
