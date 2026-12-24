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
"""GPU implementation of elementwise functions."""

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_idx,
    grid_dim,
    thread_idx,
)
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
)
from max.gpu.sync import barrier
from max.gpu.primitives.cluster import (
    cluster_sync_acquire,
    cluster_sync_release,
    clusterlaunchcontrol_try_cancel,
    clusterlaunchcontrol_query_cancel_is_canceled,
    clusterlaunchcontrol_query_cancel_get_first_ctaid,
    elect_one_sync_with_mask,
)
from max.gpu.primitives.grid_controls import (
    pdl_launch_attributes,
)  # @doc_hidden
from max.gpu.host import DeviceContext
from max.gpu.host.info import B200
from max.gpu.sync import mbarrier_init, mbarrier_arrive_expect_tx_relaxed
from std.math import clamp
from std.math.uutils import ufloordiv, uceildiv, udivmod
from std.memory import unsafe_stack_allocation
from std.sys._assembly import inlined_assembly
from std.sys.defines import get_defined_bool, get_defined_int
from std.utils.coord import Coord, CoordLike, DynamicCoord
from std.utils.static_tuple import StaticTuple

from std.algorithm.backend.unswitch import unswitch
from max.algorithm.functional import (
    _index_coord,
    _start_indices_of_nth_element,
)


# ===-----------------------------------------------------------------------===#
# Helpers
# ===-----------------------------------------------------------------------===#

comptime _USE_CLC_WORK_STEALING = get_defined_bool[
    "USE_CLC_WORK_STEALING", False
]()

comptime _PDL_LEVEL = PDLLevel.ON


@inline(.nodebug)
def _mbarrier_wait_acquire_cta(
    mbar: Pointer[mut=False, Int64, _, address_space=.shared],
    phase: UInt32,
):
    """Spin-waits on an mbarrier until the given phase completes, with acquire
    semantics at CTA scope."""
    inlined_assembly[
        """{
            .reg .pred P1;
            LAB_WAIT:
            mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [$0], $1;
            @P1 bra DONE;
            bra LAB_WAIT;
            DONE:
        }""",
        NoneType,
        constraints="r,r",
        has_side_effect=True,
    ](Int32(Int(mbar)), phase)


@inline(.nodebug)
def _advance_indices[rank: Int](mut idx: StaticTuple[Int, rank], shape: Coord):
    """Advances a multi-dimensional index by one element in row-major order."""
    idx[rank - 1] += 1
    comptime for d in reversed(range(1, rank)):
        if idx[d] >= Int(shape[d]):
            idx[d] = 0
            idx[d - 1] += 1


@inline(.always)
def _uneven_vector_alignment[
    rank: Int, shape_types: TypeList[Trait=CoordLike, ...], simd_width: Int
]() -> Int:
    """The alignment, in elements, of a vector that stays inside its row when
    `simd_width` doesn't divide the innermost extent.

    Vectors start at multiples of `simd_width` in the flat row-major index,
    so a vector's column, `k * simd_width - row * n`, and its row's offset,
    `row * n`, are both multiples of `gcd(simd_width, n)`. That needs the
    innermost extent `n` at compile time; without it, or with rank 1 where
    the flat index is the column, only the trivial answer is known. Each
    load still bounds this by its own tensor's alignment, so a view with
    odd strides stays safe. A row shorter than `simd_width` holds no
    vector, so the answer is unused there; it stays 1, as before, because
    the aligned branch it compiles changes how the lane-by-lane path that
    does run is scheduled.
    """
    comptime if rank == 1:
        return simd_width
    comptime if shape_types[rank - 1].is_static_value:
        comptime extent = shape_types[rank - 1].static_value
        comptime if extent < simd_width:
            return 1
        return min(simd_width, extent & -extent)
    return 1


@inline(.always)
def _row_bounded_simd_width[
    rank: Int, shape_types: TypeList[Trait=CoordLike, ...], simd_width: Int
]() -> Int:
    """The width to run a loop of rank 2 or more with when its static rows
    are shorter than two vectors and not a multiple of `simd_width`: the
    largest power of two dividing both, but at least 4. Any other loop keeps
    `simd_width`.

    In rows that short most vectors cross a row end, and the uneven path runs
    each of those as single-lane calls in one thread. `extent & -extent` is
    the largest power of two dividing the row, so a width it bounds keeps
    every vector inside its row; that part follows from the indexing. The
    4-lane floor is empirical: 4 lanes measured faster than main's full
    width on odd and 2-mod-4 rows from 1M elements up, but floors of 1 and 2
    were not measured. A 1-D loop has no row ends, so it keeps the width.
    """
    comptime if rank < 2 or not shape_types[rank - 1].is_static_value:
        return simd_width
    comptime extent = shape_types[rank - 1].static_value
    comptime if extent % simd_width == 0 or extent >= 2 * simd_width:
        return simd_width
    return max(min(4, simd_width), min(simd_width, extent & -extent))


# ===-----------------------------------------------------------------------===#
# Work-stealing elementwise (SM100+ CLC)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _ClcKernel[
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    handle_uneven_simd: Bool,
    simd_width: Int,
    block_size: Int,
    elems_per_thread: Int,
    pdl_level: PDLLevel = PDLLevel.ON,
    trace_description: StaticString = "",
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    """Work-stealing CLC kernel as a callable struct.

    Parameterizing on `handle_uneven_simd` lets one struct serve both the
    even and uneven dispatch paths — the dead branch is eliminated under
    `comptime if Self.handle_uneven_simd:` per monomorphization, restoring
    the deduplication the pre-`register_passable` parametric closure form
    provided.
    """

    var func: Self.FuncType
    var shape: DynamicCoord[.int64, Self.rank]
    var num_packed_elems: Int
    var unpacked_tail_length: Int
    var packed_region_length: Int

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.block_size)
        )
    )
    @__name(
        t"{Self.trace_description}_r{Self.rank}_w{Self.simd_width}_b{Self.block_size}.clc.{Self.handle_uneven_simd}"
    )
    def __call__(self):
        var result = unsafe_stack_allocation[
            1,
            UInt128,
            address_space=.shared,
            alignment=16,
        ]()
        var mbar = unsafe_stack_allocation[
            1,
            Int64,
            address_space=.shared,
            alignment=8,
        ]()
        # Shared variables for single-barrier broadcast of cancel results.
        @__address_space(.shared)
        var canceled_storage = Array[UInt32, 1](uninitialized=True)
        var canceled = canceled_storage.unsafe_ptr()
        @__address_space(.shared)
        var next_tile_storage = Array[UInt32, 1](uninitialized=True)
        var next_tile = next_tile_storage.unsafe_ptr()

        var tile_id = block_idx.x
        var phase: UInt32 = 0

        # Initialize mbarrier and kick-start CLC pipeline.
        if thread_idx.x == 0:
            mbarrier_init(mbar, Int32(1))
            if elect_one_sync_with_mask(mask=1):
                clusterlaunchcontrol_try_cancel(result, mbar)
            _ = mbarrier_arrive_expect_tx_relaxed(mbar, Int32(16))

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            # Work-stealing loop.
            while True:
                # Process current tile — each thread handles multiple packed
                # elements at stride block_size for coalesced access.
                var base = (
                    tile_id * Self.block_size * Self.elems_per_thread
                    + thread_idx.x
                )

                comptime for e in range(Self.elems_per_thread):
                    var global_packed_idx = base + e * Self.block_size
                    if global_packed_idx < self.num_packed_elems:
                        var flat = _start_indices_of_nth_element[
                            Self.rank, Self.shape_types, Self.use_32bit
                        ](global_packed_idx * Self.simd_width, self.shape)
                        comptime if Self.handle_uneven_simd:
                            comptime alignment = _uneven_vector_alignment[
                                Self.rank, Self.shape_types, Self.simd_width
                            ]()
                            if flat[Self.rank - 1] + Self.simd_width > Int(
                                self.shape[Self.rank - 1]
                            ):
                                self.func[1](_index_coord(flat))
                                comptime for _off in range(1, Self.simd_width):
                                    _advance_indices(flat, self.shape)
                                    self.func[1](_index_coord(flat))
                            else:
                                self.func[Self.simd_width, alignment](
                                    _index_coord(flat)
                                )
                        else:
                            self.func[Self.simd_width, Self.simd_width](
                                _index_coord(flat)
                            )

                # Leader: wait for cancel result, extract values, then
                # immediately issue the next cancel before the barrier.
                # This eliminates one barrier per iteration by letting
                # thread 0 read and reuse the result buffer in the same
                # critical section, publishing via separate shared vars.
                if thread_idx.x == 0:
                    _mbarrier_wait_acquire_cta(mbar, phase)
                    phase ^= 1

                    var is_canceled = (
                        clusterlaunchcontrol_query_cancel_is_canceled(result)
                    )
                    var ctaid = (
                        clusterlaunchcontrol_query_cancel_get_first_ctaid["x"](
                            result
                        )
                    )

                    # Issue next cancel only if this one succeeded.
                    if Bool(is_canceled):
                        cluster_sync_release()
                        cluster_sync_acquire()
                        if elect_one_sync_with_mask(mask=1):
                            clusterlaunchcontrol_try_cancel(result, mbar)
                        _ = mbarrier_arrive_expect_tx_relaxed(mbar, Int32(16))

                    # Publish extracted values for all threads.
                    canceled.unsafe_offset(0)[] = is_canceled
                    next_tile.unsafe_offset(0)[] = ctaid

                # Single barrier — all threads see broadcast values.
                barrier()

                if canceled.unsafe_offset(0)[] == 0:
                    break

                tile_id = Int(next_tile.unsafe_offset(0)[])

            # Tail: only the first block handles remainder elements.
            if block_idx.x == 0 and thread_idx.x < self.unpacked_tail_length:
                var flat = _start_indices_of_nth_element[
                    Self.rank, Self.shape_types, Self.use_32bit
                ](self.packed_region_length + thread_idx.x, self.shape)
                self.func[1](_index_coord(flat))


@inline(.always)
def _elementwise_impl_gpu_clc[
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    simd_width: Int,
    block_size: Int,
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    elems_per_thread: Int,
    *,
    trace_description: StaticString = "",
    pdl_level: PDLLevel = PDLLevel.ON,
](
    func: FuncType,
    shape: DynamicCoord[.int64, rank],
    ctx: DeviceContext,
) raises:
    """Executes `func` over `shape` on SM100+ GPUs using Cluster Launch Control
    work-stealing.

    Each thread block processes one tile of `block_size * elems_per_thread`
    packed elements, then attempts to cancel and steal the work of a
    not-yet-launched block. This gives the reduced overhead of persistent
    kernels with the preemption and load-balancing benefits of one-block-per-
    tile launches.

    Parameters:
        rank: The rank of the buffer.
        shape_types: The `Coord` element types of the shape, carrying whichever
            extents are known at compile time.
        use_32bit: Decompose indices in 32-bit arithmetic. The dispatcher sets
            this when the flattened length fits in `UInt32`.
        simd_width: The SIMD vector width to use.
        block_size: The number of threads per block.
        FuncType: The body function type.
        elems_per_thread: Number of packed elements each thread processes per
            tile. Higher values increase instruction-level parallelism and
            reduce CLC cancel frequency.
        trace_description: Description of the trace.
        pdl_level: Programmatic dependent launch level of the kernel.

    Args:
        func: The closure carrying the captured state of the body function.
        shape: The shape of the buffer.
        ctx: The pointer to DeviceContext.

    Raises:
        If the GPU kernel launch fails.
    """

    comptime assert (
        rank == shape_types.length
    ), "shape_types must describe one extent per dimension"
    var length = Int(shape.product())
    var num_packed_elems, unpacked_tail_length = udivmod(length, simd_width)
    var packed_region_length = length - unpacked_tail_length

    if length == 0:
        return

    var num_tiles = uceildiv(num_packed_elems, block_size * elems_per_thread)
    if num_tiles == 0:
        num_tiles = 1

    @inline(.always)
    def launch[handle_uneven_simd: Bool]() raises {imm}:
        var k = _ClcKernel[
            rank=rank,
            shape_types=shape_types,
            use_32bit=use_32bit,
            handle_uneven_simd=handle_uneven_simd,
            simd_width=simd_width,
            block_size=block_size,
            elems_per_thread=elems_per_thread,
            trace_description=trace_description,
            pdl_level=pdl_level,
        ](
            func,
            shape,
            num_packed_elems,
            unpacked_tail_length,
            packed_region_length,
        )
        ctx.enqueue_closure(
            k,
            grid_dim=num_tiles,
            block_dim=block_size,
            attributes=pdl_launch_attributes(pdl_level),
        )

    unswitch(Int(shape[rank - 1]) % simd_width != 0, launch)


# ===-----------------------------------------------------------------------===#
# Grid-stride elementwise (pre-SM100)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _GridStrideKernel[
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    handle_uneven_simd: Bool,
    simd_width: Int,
    block_size: Int,
    elems_per_thread: Int,
    pdl_level: PDLLevel = PDLLevel.ON,
    trace_description: StaticString = "",
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    """Grid-stride elementwise kernel as a callable struct.

    See `_ClcKernel` for the rationale behind the callable-struct form.
    """

    var func: Self.FuncType
    var shape: DynamicCoord[.int64, Self.rank]
    var num_packed_elems: Int
    var unpacked_tail_length: Int
    var packed_region_length: Int

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.block_size)
        )
    )
    @__name(
        t"{Self.trace_description}_r{Self.rank}_w{Self.simd_width}_b{Self.block_size}.gs.{Self.handle_uneven_simd}"
    )
    def __call__(self):
        # process the packed region — each thread handles multiple packed
        # elements at stride block_size for coalesced access and ILP.
        var tid = thread_idx.x + Self.block_size * block_idx.x
        var stride = Self.block_size * grid_dim.x

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            for base_idx in range(
                tid,
                self.num_packed_elems,
                stride * Self.elems_per_thread,
            ):
                comptime for e in range(Self.elems_per_thread):
                    var idx = base_idx + e * stride
                    if idx < self.num_packed_elems:
                        var flat = _start_indices_of_nth_element[
                            Self.rank, Self.shape_types, Self.use_32bit
                        ](idx * Self.simd_width, self.shape)
                        comptime if Self.handle_uneven_simd:
                            comptime alignment = _uneven_vector_alignment[
                                Self.rank, Self.shape_types, Self.simd_width
                            ]()
                            if flat[Self.rank - 1] + Self.simd_width > Int(
                                self.shape[Self.rank - 1]
                            ):
                                self.func[1](_index_coord(flat))
                                comptime for _off in range(1, Self.simd_width):
                                    _advance_indices(flat, self.shape)
                                    self.func[1](_index_coord(flat))
                            else:
                                self.func[Self.simd_width, alignment](
                                    _index_coord(flat)
                                )
                        else:
                            self.func[Self.simd_width, Self.simd_width](
                                _index_coord(flat)
                            )

            # process the tail region
            if tid < self.unpacked_tail_length:
                var flat = _start_indices_of_nth_element[
                    Self.rank, Self.shape_types, Self.use_32bit
                ](Int(self.packed_region_length + tid), self.shape)
                self.func[1](_index_coord(flat))


@inline(.always)
def _elementwise_impl_gpu_grid_stride[
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    simd_width: Int,
    block_size: Int,
    num_waves: Int,
    sm_count: Int,
    threads_per_multiprocessor: Int,
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    elems_per_thread: Int,
    *,
    trace_description: StaticString = "",
    pdl_level: PDLLevel = PDLLevel.ON,
](
    func: FuncType,
    shape: DynamicCoord[.int64, rank],
    ctx: DeviceContext,
) raises:
    """Executes `func` over `shape` using a grid-stride loop.

    Parameters:
        rank: The rank of the buffer.
        shape_types: The `Coord` element types of the shape, carrying whichever
            extents are known at compile time.
        use_32bit: Decompose indices in 32-bit arithmetic. The dispatcher sets
            this when the flattened length fits in `UInt32`.
        simd_width: The SIMD vector width to use.
        block_size: The number of threads per block.
        num_waves: The number of waves to saturate SMs.
        sm_count: The number of streaming multiprocessors.
        threads_per_multiprocessor: The number of threads per SM.
        FuncType: The body function type.
        elems_per_thread: Number of packed elements each thread processes per
            stride iteration for instruction-level parallelism.
        trace_description: Description of the trace.
        pdl_level: Programmatic dependent launch level of the kernel.

    Args:
        func: The closure carrying the captured state of the body function.
        shape: The shape of the buffer.
        ctx: The pointer to DeviceContext.

    Raises:
        If the GPU kernel launch fails.
    """

    # optimized implementation inspired by https://archive.md/Tye9y#selection-1101.2-1151.3

    comptime assert (
        rank == shape_types.length
    ), "shape_types must describe one extent per dimension"
    var length = Int(shape.product())
    var num_packed_elems, unpacked_tail_length = udivmod(length, simd_width)
    var packed_region_length = length - unpacked_tail_length

    if length == 0:
        return

    # Grid is sized to saturate SMs — do NOT divide by elems_per_thread
    # here, as that would reduce occupancy. The unrolling only helps when
    # threads have multiple grid-stride iterations to process.
    var num_blocks: Int = clamp(
        uceildiv(num_packed_elems, block_size),
        1,
        sm_count
        * ufloordiv(threads_per_multiprocessor, block_size)
        * num_waves,
    )

    @inline(.always)
    def launch[handle_uneven_simd: Bool]() raises {imm}:
        var k = _GridStrideKernel[
            rank=rank,
            shape_types=shape_types,
            use_32bit=use_32bit,
            handle_uneven_simd=handle_uneven_simd,
            simd_width=simd_width,
            block_size=block_size,
            elems_per_thread=elems_per_thread,
            trace_description=trace_description,
            pdl_level=pdl_level,
        ](
            func,
            shape,
            num_packed_elems,
            unpacked_tail_length,
            packed_region_length,
        )
        ctx.enqueue_closure(
            k,
            grid_dim=num_blocks,
            block_dim=block_size,
            attributes=pdl_launch_attributes(pdl_level),
        )

    unswitch(Int(shape[rank - 1]) % simd_width != 0, launch)


# ===-----------------------------------------------------------------------===#
# Dual-elementwise grid-stride
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _DualGridStrideKernel[
    Func0Type: RegisterPassable
    & ImplicitlyCopyable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    Func1Type: RegisterPassable
    & ImplicitlyCopyable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    rank: Int,
    shape_0_types: TypeList[Trait=CoordLike, ...],
    shape_1_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    handle_uneven_simd: Bool,
    simd_width: Int,
    block_size: Int,
    elems_per_thread: Int,
    trace_description: StaticString = "",
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    """Dual-elementwise grid-stride kernel as a callable struct.

    See `_ClcKernel` for the rationale behind the callable-struct form.
    """

    var func_0: Self.Func0Type
    var func_1: Self.Func1Type
    var shape_0: DynamicCoord[.int64, Self.rank]
    var shape_1: DynamicCoord[.int64, Self.rank]
    var num_packed_0: Int
    var unpacked_tail_0: Int
    var packed_region_0: Int
    var num_packed_1: Int
    var unpacked_tail_1: Int
    var packed_region_1: Int
    var max_packed: Int

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.block_size)
        )
    )
    @__name(
        t"{Self.trace_description}_r{Self.rank}_w{Self.simd_width}_b{Self.block_size}.dual_gs.{Self.handle_uneven_simd}"
    )
    def __call__(self):
        comptime assert Self.shape_0_types.length == Self.shape_1_types.length
        var tid = thread_idx.x + Self.block_size * block_idx.x
        var stride = Self.block_size * grid_dim.x

        with PDL():
            for base_idx in range(
                tid,
                self.max_packed,
                stride * Self.elems_per_thread,
            ):
                comptime for e in range(Self.elems_per_thread):
                    var idx = base_idx + e * stride
                    if idx < self.num_packed_0:
                        var flat = _start_indices_of_nth_element[
                            Self.rank, Self.shape_0_types, Self.use_32bit
                        ](idx * Self.simd_width, self.shape_0)
                        comptime if Self.handle_uneven_simd:
                            if flat[Self.rank - 1] + Self.simd_width > Int(
                                self.shape_0[Self.rank - 1]
                            ):
                                self.func_0[1](_index_coord(flat))
                                comptime for _off in range(1, Self.simd_width):
                                    _advance_indices(flat, self.shape_0)
                                    self.func_0[1](_index_coord(flat))
                            else:
                                self.func_0[Self.simd_width](_index_coord(flat))
                        else:
                            self.func_0[Self.simd_width, Self.simd_width](
                                _index_coord(flat)
                            )
                    if idx < self.num_packed_1:
                        var flat = _start_indices_of_nth_element[
                            Self.rank, Self.shape_1_types, Self.use_32bit
                        ](idx * Self.simd_width, self.shape_1)
                        comptime if Self.handle_uneven_simd:
                            if flat[Self.rank - 1] + Self.simd_width > Int(
                                self.shape_1[Self.rank - 1]
                            ):
                                self.func_1[1](_index_coord(flat))
                                comptime for _off in range(1, Self.simd_width):
                                    _advance_indices(flat, self.shape_1)
                                    self.func_1[1](_index_coord(flat))
                            else:
                                self.func_1[Self.simd_width](_index_coord(flat))
                        else:
                            self.func_1[Self.simd_width, Self.simd_width](
                                _index_coord(flat)
                            )

            if tid < self.unpacked_tail_0:
                var tail_0 = _start_indices_of_nth_element[
                    Self.rank, Self.shape_0_types, Self.use_32bit
                ](Int(self.packed_region_0 + tid), self.shape_0)
                self.func_0[1, Self.rank](_index_coord(tail_0))
            if tid < self.unpacked_tail_1:
                var tail_1 = _start_indices_of_nth_element[
                    Self.rank, Self.shape_1_types, Self.use_32bit
                ](Int(self.packed_region_1 + tid), self.shape_1)
                self.func_1[1, Self.rank](_index_coord(tail_1))


@inline(.always)
def _dual_elementwise_impl_gpu_grid_stride[
    rank: Int,
    shape_0_types: TypeList[Trait=CoordLike, ...],
    shape_1_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    simd_width: Int,
    block_size: Int,
    num_waves: Int,
    sm_count: Int,
    threads_per_multiprocessor: Int,
    Func0Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    Func1Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    elems_per_thread: Int,
    *,
    trace_description: StaticString = "",
](
    func_0: Func0Type,
    func_1: Func1Type,
    *,
    shape_0: DynamicCoord[.int64, rank],
    shape_1: DynamicCoord[.int64, rank],
    ctx: DeviceContext,
) raises:
    """Executes two elementwise functions over their respective shapes in a
    single kernel launch using a grid-stride loop.

    Both shapes must have the same element type (the dispatcher casts them
    before calling this function).

    Parameters:
        rank: The rank of both shapes.
        shape_0_types: The `Coord` element types of the first shape, carrying
            whichever extents are known at compile time.
        shape_1_types: The `Coord` element types of the second shape, carrying
            whichever extents are known at compile time.
        use_32bit: Decompose indices in 32-bit arithmetic. The dispatcher sets
            this when the flattened length fits in `UInt32`.
        simd_width: The SIMD vector width to use.
        block_size: The number of threads per block.
        num_waves: The number of waves to saturate SMs.
        sm_count: The number of streaming multiprocessors.
        threads_per_multiprocessor: The number of threads per SM.
        Func0Type: The first body function type.
        Func1Type: The second body function type.
        elems_per_thread: Number of packed elements each thread processes per
            stride iteration for instruction-level parallelism.
        trace_description: Description of the trace.

    Args:
        func_0: The first body function closure.
        func_1: The second body function closure.
        shape_0: The shape for the first function.
        shape_1: The shape for the second function.
        ctx: The device context.

    Raises:
        If the GPU kernel launch fails.
    """
    comptime assert (
        rank == shape_0_types.length == shape_1_types.length
    ), "shape types must describe one extent per dimension"

    var length_0 = Int(shape_0.product())
    var length_1 = Int(shape_1.product())
    var num_packed_0, unpacked_tail_0 = udivmod(length_0, simd_width)
    var num_packed_1, unpacked_tail_1 = udivmod(length_1, simd_width)
    var packed_region_0 = length_0 - unpacked_tail_0
    var packed_region_1 = length_1 - unpacked_tail_1
    var max_packed = (
        num_packed_0 if num_packed_0 > num_packed_1 else num_packed_1
    )

    if length_0 == 0 and length_1 == 0:
        return

    var num_blocks: Int = clamp(
        uceildiv(max_packed, block_size),
        1,
        sm_count
        * ufloordiv(threads_per_multiprocessor, block_size)
        * num_waves,
    )

    var any_unaligned = (
        Int(shape_0[rank - 1]) % simd_width != 0
        or Int(shape_1[rank - 1]) % simd_width != 0
    )

    @inline(.always)
    def launch[handle_uneven_simd: Bool]() raises {imm}:
        var k = _DualGridStrideKernel[
            rank=rank,
            shape_0_types=shape_0_types,
            use_32bit=use_32bit,
            shape_1_types=shape_1_types,
            handle_uneven_simd=handle_uneven_simd,
            simd_width=simd_width,
            block_size=block_size,
            elems_per_thread=elems_per_thread,
            trace_description=trace_description,
        ](
            func_0,
            func_1,
            shape_0,
            shape_1,
            num_packed_0,
            unpacked_tail_0,
            packed_region_0,
            num_packed_1,
            unpacked_tail_1,
            packed_region_1,
            max_packed,
        )
        ctx.enqueue_closure(
            k,
            grid_dim=num_blocks,
            block_dim=block_size,
            attributes=pdl_launch_attributes(_PDL_LEVEL),
        )

    unswitch(any_unaligned, launch)


# ===-----------------------------------------------------------------------===#
# Dispatch
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _elementwise_impl_gpu[
    simd_width: Int,
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    trace_description: StaticString,
    pdl_level: PDLLevel = PDLLevel.ON,
](func: FuncType, *, shape: Coord, ctx: DeviceContext) raises:
    """Executes `func[width](indices)` as sub-tasks for a suitable
    combination of width and indices so as to cover shape on the GPU.

    Parameters:
        simd_width: The widest SIMD vector to use; a loop with short static
            rows may run narrower (see `_row_bounded_simd_width`).
        FuncType: The body function type.
        trace_description: Description of the trace.
        pdl_level: Programmatic dependent launch level of the kernels.

    Args:
        func: The closure carrying the captured state of the body function.
        shape: The shape of the buffer.
        ctx: The pointer to DeviceContext.

    Raises:
        If the GPU kernel launch fails.
    """
    comptime rank = shape.rank
    comptime width = _row_bounded_simd_width[
        rank, type_of(shape).ParamListType, simd_width
    ]()

    comptime hw_info = ctx.default_device_info

    comptime registers_per_thread = 255
    comptime num_waves = get_defined_int["MOJO_ELEMENTWISE_NUM_WAVES", 32]()
    comptime registers_per_block = hw_info.max_registers_per_block
    comptime sm_count: Int = hw_info.sm_count
    comptime threads_per_multiprocessor = hw_info.threads_per_multiprocessor

    comptime assert (
        sm_count > 0 and threads_per_multiprocessor > 0
    ), "the sm_count and thread_count must be known"

    comptime block_size_unrounded = registers_per_block // registers_per_thread

    # Round down to the warp/wavefront size for correct hardware alignment
    # on both NVIDIA (warp=32) and AMD (wavefront=64).
    comptime warp_size = hw_info.warp_size
    comptime default_block_size = (
        128 if ctx.default_device_info
        == B200.gpu_info() else block_size_unrounded
        - (block_size_unrounded % warp_size)
    )
    comptime block_size = get_defined_int[
        "MOJO_ELEMENTWISE_BLOCK_SIZE", default_block_size
    ]()
    comptime short_row_block_size = get_defined_int[
        "MOJO_ELEMENTWISE_SHORT_ROW_BLOCK_SIZE",
        64 if ctx.default_device_info
        == B200.gpu_info() else default_block_size,
    ]()
    comptime elems_per_thread = get_defined_int[
        "MOJO_ELEMENTWISE_ELEMS_PER_THREAD",
        4 if ctx.target.is_nvidia_gpu() else 1,
    ]()
    comptime clc_min_packed_per_row = get_defined_int[
        "MOJO_ELEMENTWISE_CLC_MIN_PACKED_PER_ROW", 9
    ]()
    comptime shape_types = type_of(shape).ParamListType
    # The kernels carry the shape as an all-dynamic `Coord`: static extents
    # stay available to `_start_indices_of_nth_element` through `shape_types`.
    var shape_idx = rebind[DynamicCoord[.int64, rank]](
        shape.make_dynamic[.int64]()
    )
    var packed_elems_per_row = ufloordiv(Int(shape[rank - 1]), width)

    var length = Int(shape.product())
    var use_32bit = length <= Int(UInt32.max)

    if length == 0:
        return

    # Gate on the cheap compile-time flag first so the more expensive
    # accelerator-arch predicate is only evaluated when work-stealing is
    # actually enabled. This avoids per-instantiation comptime cost in the
    # common case where `_USE_CLC_WORK_STEALING` is off.
    comptime if _USE_CLC_WORK_STEALING and ctx.target._is_sm_100x_or_newer():
        var num_packed = ufloordiv(length, width)
        var num_tiles = uceildiv(num_packed, block_size * elems_per_thread)

        if packed_elems_per_row < clc_min_packed_per_row or num_tiles <= 1:
            # Short rows or single-tile workloads: use grid-stride to avoid
            # CLC synchronization overhead (mbarrier, cancel, cluster fences)
            # when there is nothing to steal.
            if use_32bit:
                _elementwise_impl_gpu_grid_stride[
                    rank=rank,
                    shape_types=shape_types,
                    use_32bit=True,
                    simd_width=width,
                    block_size=short_row_block_size,
                    num_waves=num_waves,
                    sm_count=sm_count,
                    threads_per_multiprocessor=threads_per_multiprocessor,
                    elems_per_thread=elems_per_thread,
                    trace_description=trace_description,
                    pdl_level=pdl_level,
                ](func=func, shape=shape_idx, ctx=ctx)
            else:
                _elementwise_impl_gpu_grid_stride[
                    rank=rank,
                    shape_types=shape_types,
                    use_32bit=False,
                    simd_width=width,
                    block_size=short_row_block_size,
                    num_waves=num_waves,
                    sm_count=sm_count,
                    threads_per_multiprocessor=threads_per_multiprocessor,
                    elems_per_thread=elems_per_thread,
                    trace_description=trace_description,
                    pdl_level=pdl_level,
                ](func=func, shape=shape_idx, ctx=ctx)
        else:
            if use_32bit:
                _elementwise_impl_gpu_clc[
                    rank=rank,
                    shape_types=shape_types,
                    use_32bit=True,
                    simd_width=width,
                    block_size=block_size,
                    elems_per_thread=elems_per_thread,
                    trace_description=trace_description,
                    pdl_level=pdl_level,
                ](func=func, shape=shape_idx, ctx=ctx)
            else:
                _elementwise_impl_gpu_clc[
                    rank=rank,
                    shape_types=shape_types,
                    use_32bit=False,
                    simd_width=width,
                    block_size=block_size,
                    elems_per_thread=elems_per_thread,
                    trace_description=trace_description,
                    pdl_level=pdl_level,
                ](func=func, shape=shape_idx, ctx=ctx)
    else:
        if use_32bit:
            _elementwise_impl_gpu_grid_stride[
                rank=rank,
                shape_types=shape_types,
                use_32bit=True,
                simd_width=width,
                block_size=block_size,
                num_waves=num_waves,
                sm_count=sm_count,
                threads_per_multiprocessor=threads_per_multiprocessor,
                elems_per_thread=elems_per_thread,
                trace_description=trace_description,
                pdl_level=pdl_level,
            ](func=func, shape=shape_idx, ctx=ctx)
        else:
            _elementwise_impl_gpu_grid_stride[
                rank=rank,
                shape_types=shape_types,
                use_32bit=False,
                simd_width=width,
                block_size=block_size,
                num_waves=num_waves,
                sm_count=sm_count,
                threads_per_multiprocessor=threads_per_multiprocessor,
                elems_per_thread=elems_per_thread,
                trace_description=trace_description,
                pdl_level=pdl_level,
            ](func=func, shape=shape_idx, ctx=ctx)


@inline(.always)
def _dual_elementwise_impl_gpu[
    simd_width: Int,
    Func0Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    Func1Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    *,
    trace_description: StaticString,
](
    func_0: Func0Type,
    func_1: Func1Type,
    *,
    shape_0: Coord,
    shape_1: Coord,
    ctx: DeviceContext,
) raises:
    """Executes two elementwise functions over their respective shapes in a
    single GPU kernel launch.

    Parameters:
        simd_width: The SIMD vector width to use.
        Func0Type: The first body function type.
        Func1Type: The second body function type.
        trace_description: Description of the trace.

    Args:
        func_0: The first body function closure.
        func_1: The second body function closure.
        shape_0: The shape for the first function.
        shape_1: The shape for the second function.
        ctx: The device context.

    Raises:
        If the GPU kernel launch fails.
    """

    comptime hw_info = ctx.default_device_info

    comptime registers_per_thread = 255
    comptime num_waves = get_defined_int["MOJO_ELEMENTWISE_NUM_WAVES", 32]()
    comptime registers_per_block = hw_info.max_registers_per_block
    comptime sm_count: Int = hw_info.sm_count
    comptime threads_per_multiprocessor = hw_info.threads_per_multiprocessor

    comptime assert (
        sm_count > 0 and threads_per_multiprocessor > 0
    ), "the sm_count and thread_count must be known"

    comptime block_size_unrounded = registers_per_block // registers_per_thread
    comptime warp_size = hw_info.warp_size
    comptime default_block_size = (
        128 if ctx.default_device_info
        == B200.gpu_info() else block_size_unrounded
        - (block_size_unrounded % warp_size)
    )
    comptime block_size = get_defined_int[
        "MOJO_ELEMENTWISE_BLOCK_SIZE", default_block_size
    ]()
    comptime elems_per_thread = get_defined_int[
        "MOJO_ELEMENTWISE_ELEMS_PER_THREAD",
        4 if ctx.target.is_nvidia_gpu() else 1,
    ]()

    var max_length = Int(shape_0.product())
    var len_1 = Int(shape_1.product())
    if len_1 > max_length:
        max_length = len_1
    var use_32bit = max_length <= Int(UInt32.max)

    comptime rank = shape_0.rank
    comptime shape_0_types = type_of(shape_0).ParamListType
    comptime shape_1_types = type_of(shape_1).ParamListType
    comptime assert rank == shape_1.rank

    if max_length == 0:
        return

    var shape_0_idx = rebind[DynamicCoord[.int64, rank]](
        shape_0.make_dynamic[.int64]()
    )
    var shape_1_idx = rebind[DynamicCoord[.int64, rank]](
        shape_1.make_dynamic[.int64]()
    )

    if use_32bit:
        _dual_elementwise_impl_gpu_grid_stride[
            rank=rank,
            shape_0_types=shape_0_types,
            shape_1_types=shape_1_types,
            use_32bit=True,
            simd_width=simd_width,
            block_size=block_size,
            num_waves=num_waves,
            sm_count=sm_count,
            threads_per_multiprocessor=threads_per_multiprocessor,
            elems_per_thread=elems_per_thread,
            trace_description=trace_description,
        ](
            func_0=func_0,
            func_1=func_1,
            shape_0=shape_0_idx,
            shape_1=shape_1_idx,
            ctx=ctx,
        )
    else:
        _dual_elementwise_impl_gpu_grid_stride[
            rank=rank,
            shape_0_types=shape_0_types,
            shape_1_types=shape_1_types,
            use_32bit=False,
            simd_width=simd_width,
            block_size=block_size,
            num_waves=num_waves,
            sm_count=sm_count,
            threads_per_multiprocessor=threads_per_multiprocessor,
            elems_per_thread=elems_per_thread,
            trace_description=trace_description,
        ](
            func_0=func_0,
            func_1=func_1,
            shape_0=shape_0_idx,
            shape_1=shape_1_idx,
            ctx=ctx,
        )
