# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""HVX GEMV kernels for decode-shaped matmuls: C[M, N] = A[M, K] @ B[N, K]^T.

Two kernels share one structure.  `gemv_impl` is the M=1 decode path.
`gemv_batched_impl` extends it to a few query rows, which the HMX matmul path
cannot serve cheaply because it pads M up to a 32-row crouton tile; it keeps
`M * unroll` accumulators live so a B row loaded once feeds every A row.

B is stored N×K (b_transposed layout, same as the HMX matmul path).  Each
NSP handles N/num_cores rows; within each NSP, four HVX threads split the
rows evenly.  Accumulators are float32 to avoid fp16 precision loss over long
K reductions.

Thread model:
  Threads 0–3: HVX compute — each owns a contiguous slice of the NSP's rows.
  Threads 4+:  DMA / HMX — exit immediately (no work assigned).

Double buffering:
  Each HVX thread maintains a ping-pong pair of VTCM buffers sized for one
  B tile (unroll rows × K elements).  While computing tile i from the current
  buffer, the thread issues an async linear DMA for tile i+1 into the other
  buffer, then waits for it before swapping.  This overlaps DDR→VTCM transfer
  with HVX dot-product computation.

  VTCM layout (per NSP, computed deterministically per thread):
    thread t, ping: tile_ring + t * 2 * aligned_tile_bytes
    thread t, pong: tile_ring + t * 2 * aligned_tile_bytes + aligned_tile_bytes

A vector:
  The 1×K input A is DMA'd once into shared VTCM (by thread 0, with a barrier
  so the others wait), just past the B region, and read from there in the
  K-loop instead of re-reading DDR every iteration.  The batched kernel stages
  its M×K A block at the same offset, so its footprint is M times as large.
  The `*_prestaged_kernel` variants skip the staging and its barrier: the
  caller (a fused layer) has put A in a VTCM slot above the ring once, for
  several GEMVs.

Output stores:
  Every GEMV body takes its output `C` as a `Storable` and writes each
  finished output vector through `C.store` at the accumulator writeback, as
  the HMX matmul's `_store_tile` does. A caller that fuses a bias, activation
  or scaling passes a `C` whose `store` applies it, so the fusion costs no
  extra DDR pass.

  `gemv_store_kernel` and `gemv_batched_store_kernel` take `C` as a
  `Storable`, for device code. `gemv_kernel` and `gemv_batched_kernel` take it
  as a pointer, for a launch whose arguments are pointers and scalars. They
  can't be overloads of one name: `compile_function[gemv_kernel[...]]` names
  a kernel without its arguments, so it can't choose between an overload that
  takes a pointer and one that takes `Some[Storable]`.
"""

from qaic_max import NPUExecutionConfiguration

from qaic_max.vtcm import VTCMAllocator
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from extensibility import Storable
from layout.coord import Coord
from std.collections import Array
from std.math import ceildiv, align_up
from std.sys import simd_width_of, size_of
from std.utils import StaticTuple

from .elemwise import _gelu_gate_up_prod_row
from .matmul.epilogue import plain_store
from qaic_max.sync import sync_hvx_threads
from .softmax.reduce import reduce_add
from .utils import fmac_sf_hf
from qaic_max.dma import DMAOps


comptime _GEMV_NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@inline(.always)
def gemv_no_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    """Free-function identity epilogue for the no-epilogue dispatch path.

    Passed as the `epilogue` argument when nothing fuses into the output,
    allowing
    the compiler to infer `EpiType` from a plain function type rather than
    a struct instance (which triggers a Mojo compiler crash in the
    trait-constraint inference path; see `matmul_no_epilogue` in
    `matmul/epilogue.mojo`).
    """
    return val


@inline(.always)
def gemv_impl[
    dtype: DType,
    //,
    num_cores: Int,
    # 8 is the default: small-K shapes need enough rows to amortize the DMA
    # and A-load setup, and 16 fills the 32-vreg HVX file with accumulators
    # (each unroll costs 2 vregs), leaving none for the `av`/`bv` loads.
    # Every production dispatch site (device_adapter.mojo, adapter.mojo) also
    # hardcodes 8.
    #
    # unroll in {4, 6, 12} fails verification (max_err=inf) at every Gemma4
    # dense shape, for a reason not yet known: VTCM use stays well under the
    # budget, and unroll=16, which uses more VTCM, passes. Do not pick an
    # unroll from this set.
    unroll: Int = 8,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
    a_prestaged: Bool = False,
    b_resident: Bool = False,
](
    C: Some[Storable],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    core_lo: Int = 0,
    core_cnt: Int = 0,
):
    """C[N] = A[K] @ B[N, K]^T — double-buffered HVX GEMV for M=1, writing
    each output vector through `C.store`.

    Parameters:
        num_cores: Number of NSP cores; the N output rows are split across them
            (`ceildiv(N, num_cores)` rows per NSP).
        unroll: Row-unroll factor — B rows processed per tile, sharing one A
            load and one double-buffered DMA. Default 8 (see the comptime
            default above).
        fold_gelu_gate_up: When True, `A` points at `gate_up` `[1, 2*K]` and the
            A-staging computes `A[k] = gelu(gate_up[k]) * (gate_up[K+k] *
            gelu_scale)` in VTCM before the K-loop — folding the MLP
            split/gelu/mul into the down-projection gemv (one device submit, no
            intermediate DDR buffer). Pointwise, so it reuses the existing
            `sync_hvx_threads` barrier below and adds no barrier of its own.
        gelu_scale: The fp16 loss-scale applied to the up half (only used when
            `fold_gelu_gate_up`).
        a_prestaged: When True, `A` is a [K] vector already in VTCM (staged
            by the caller, a fused layer): no A DMA and no barrier.
        b_resident: When True (needs `a_prestaged`), `B` is this core's rows
            already in VTCM: no B tile DMAs.

    Args:
        C: Output, shape [N], written as `C.store[w](Coord(0, j), vals)` for
            each run of output elements from `j`; the row is always 0 (M=1).
            The calls cover the N outputs exactly once.
        A: Input vector, shape [K] (or `gate_up` [2*K] when folding).
        B: Weight matrix, shape [N, K] (transposed storage).
        K: Inner dimension (must be a multiple of 64).
        N: Output dimension.
        core_lo: With `core_cnt`, windows the cores to
            `[core_lo, core_lo+core_cnt)`; zero `core_cnt` means all cores.
            Only the `a_prestaged` path takes a window (it has no barrier to
            keep other cores waiting).
        core_cnt: The window's core count; zero means all cores.
    """
    comptime assert dtype == .float16, "gemv_impl supports fp16 only"
    comptime assert type_of(C).dtype == dtype, "C must have the GEMV dtype"
    comptime SIMD_W = simd_width_of[
        dtype, target=default_qaic_accelerator()
    ]()  # 64
    comptime DTYPE_SIZE: Int = size_of[Scalar[dtype]]()  # 2

    debug_assert(
        K % SIMD_W == 0, "K must be a multiple of 64 (HVX vector width)"
    )

    comptime assert not (
        a_prestaged and fold_gelu_gate_up
    ), "a prestaged A has no gate/up fold"
    comptime assert (
        a_prestaged or not b_resident
    ), "a resident B needs a prestaged A"

    var nsp_id = Int(npu_core_idx())
    # `num_cores` is the requested launch width, not the live NSP count
    # after the driver's clamp -- see `matmul/adapter.mojo` for why this
    # re-derives it rather than dealing tiles by the raw value.
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var thread_id = Int(npu_thread_idx())

    # DMA and HMX threads have no work in this kernel.
    if thread_id >= _GEMV_NUM_COMPUTE_THREADS:
        return

    var tile_bytes = unroll * K * DTYPE_SIZE
    var aligned_tile_bytes = align_up(tile_bytes, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    var tile_ring = vtcm.alloc(
        _GEMV_NUM_COMPUTE_THREADS * 2 * aligned_tile_bytes
    )
    var a_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    comptime if a_prestaged:
        # No barrier below, so a core outside the window may leave now.
        a_vtcm = A
        if core_cnt > 0:
            if nsp_id < core_lo or nsp_id >= core_lo + core_cnt:
                return
            nsp_id -= core_lo
            effective_num_cores = core_cnt
    else:
        # Stage the shared A vector into VTCM before the per-thread row early-
        # returns, so every compute thread reaches the barrier (a zero-row
        # thread returning early would deadlock it).
        var a_buf = vtcm.alloc(K * DTYPE_SIZE)
        comptime if fold_gelu_gate_up:
            # Folded activation: A is `gate_up` [1, 2*K]; thread 0 computes the
            # gelu-gated product into `a_buf`, visible via the existing barrier
            # (DMA/HMX threads already returned; HWB-340).
            debug_assert(
                vtcm.used() + 2 * K * DTYPE_SIZE <= vtcm.size,
                "gemv gate/up fold exceeds VTCM budget",
            )
            var gate_up_buf = vtcm.alloc(2 * K * DTYPE_SIZE)
            if thread_id == 0:
                var gu_handle = DMAOps.submit_linear(
                    UInt32(0),
                    A.unsafe_bitcast[UInt8](),
                    UInt32(2 * K * DTYPE_SIZE),
                    gate_up_buf,
                    True,
                    0,
                )
                _ = DMAOps.wait(gu_handle)
                _gelu_gate_up_prod_row[gelu_scale=gelu_scale](
                    a_buf.unsafe_bitcast[Scalar[dtype]](),
                    gate_up_buf.unsafe_bitcast[Scalar[dtype]](),
                    K,
                )
        else:
            if thread_id == 0:
                var a_handle = DMAOps.submit_linear(
                    UInt32(0),
                    A.unsafe_bitcast[UInt8](),
                    UInt32(K * DTYPE_SIZE),
                    a_buf,
                    True,
                    0,
                )
                _ = DMAOps.wait(a_handle)
        sync_hvx_threads(UInt32(thread_id))
        a_vtcm = a_buf.unsafe_bitcast[Scalar[dtype]]()

    # Each NSP owns a contiguous slice of N.
    var rows_per_nsp = ceildiv(N, effective_num_cores)
    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = nsp_start + rows_per_nsp
    if nsp_end > N:
        nsp_end = N

    # Further split among the HVX compute threads within this NSP.
    var nsp_rows = nsp_end - nsp_start
    var rows_per_thread = ceildiv(nsp_rows, _GEMV_NUM_COMPUTE_THREADS)
    var t_start = nsp_start + thread_id * rows_per_thread
    var t_end = t_start + rows_per_thread
    if t_end > nsp_end:
        t_end = nsp_end

    var thread_rows = t_end - t_start
    if thread_rows <= 0:
        return

    var num_tiles = ceildiv(thread_rows, unroll)
    var k_vecs = K // SIMD_W

    # VTCM ping-pong for B tiles: 2 buffers per thread, sized `unroll` rows × K.
    var thread_offset = thread_id * 2 * aligned_tile_bytes
    var bufs: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2] = [
        tile_ring.unsafe_offset(thread_offset),
        tile_ring.unsafe_offset(thread_offset).unsafe_offset(
            aligned_tile_bytes
        ),
    ]

    # ---- Double-buffered pipeline ----
    # Prime: issue async DMA for tile 0 → bufs[0].
    var rows0 = thread_rows if thread_rows < unroll else unroll
    var handle: UInt32 = 0
    comptime if not b_resident:
        handle = DMAOps.submit_linear(
            UInt32(thread_id),
            B.unsafe_offset(t_start * K).unsafe_bitcast[UInt8](),
            UInt32(rows0 * K * DTYPE_SIZE),
            bufs[0],
            True,
            0,
        )

    var curr_buf = 0

    for tile_idx in range(num_tiles):
        var j = t_start + tile_idx * unroll
        var rows_this = t_end - j
        if rows_this > unroll:
            rows_this = unroll
        var next_buf = 1 - curr_buf

        # Prefetch next tile while computing current.
        var next_handle: UInt32 = 0
        comptime if not b_resident:
            if tile_idx + 1 < num_tiles:
                var j_next = j + unroll
                var rows_next = t_end - j_next
                if rows_next > unroll:
                    rows_next = unroll
                next_handle = DMAOps.submit_linear(
                    UInt32(thread_id),
                    B.unsafe_offset(j_next * K).unsafe_bitcast[UInt8](),
                    UInt32(rows_next * K * DTYPE_SIZE),
                    bufs[next_buf],
                    True,
                    0,
                )

        # Wait for current tile DMA to finish.
        comptime if not b_resident:
            _ = DMAOps.wait(handle)
        handle = next_handle

        # Compute from VTCM: `unroll` rows at a time, sharing the A load.
        var b_tile: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime if b_resident:
            b_tile = B.unsafe_offset((j - nsp_start) * K)
        else:
            b_tile = bufs[curr_buf].unsafe_bitcast[Scalar[dtype]]()
        var u = 0

        while u + unroll <= rows_this:
            var acc: StaticTuple[SIMD[.float32, SIMD_W], unroll] = {
                fill = SIMD[.float32, SIMD_W](0)
            }

            for k_vec in range(k_vecs):
                var k_off = k_vec * SIMD_W
                var av = a_vtcm.unsafe_load[width=SIMD_W](k_off)
                comptime for uu in range(unroll):
                    var bv = b_tile.unsafe_load[width=SIMD_W](
                        (u + uu) * K + k_off
                    )
                    acc[uu] = fmac_sf_hf(acc[uu], av, bv)

            # Batch the `unroll` independent row reductions into one vector
            # before the epilogue/store, instead of `unroll` separate width-1
            # calls — one wider HVX store beats `unroll` scalar ones. SIMD
            # width must be a power of two; `unroll` isn't always one (e.g.
            # test_gemv_batched.mojo deliberately exercises unroll=3 to hit
            # ragged-tail paths), so fall back to the scalar form otherwise.
            comptime if unroll == 1 or unroll.is_power_of_two():
                var vals = SIMD[dtype, unroll](0)
                comptime for uu in range(unroll):
                    vals[uu] = reduce_add(acc[uu])[0].cast[dtype]()
                C.store[unroll](
                    Coord(0, j + u),
                    rebind[SIMD[type_of(C).dtype, unroll]](vals),
                )
            else:
                comptime for uu in range(unroll):
                    var val = reduce_add(acc[uu])[0].cast[dtype]()
                    C.store[1](
                        Coord(0, j + u + uu),
                        rebind[Scalar[type_of(C).dtype]](val),
                    )

            u += unroll

        # Tail rows within this tile.
        while u < rows_this:
            var acc = SIMD[.float32, SIMD_W](0)
            for k_vec in range(k_vecs):
                var k_off = k_vec * SIMD_W
                var av = a_vtcm.unsafe_load[width=SIMD_W](k_off)
                var bv = b_tile.unsafe_load[width=SIMD_W](u * K + k_off)
                acc = fmac_sf_hf(acc, av, bv)
            var val = reduce_add(acc)[0].cast[dtype]()
            C.store[1](Coord(0, j + u), rebind[Scalar[type_of(C).dtype]](val))
            u += 1

        curr_buf = next_buf


@inline(.never)
def gemv_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    unroll: Int = 8,  # see gemv_impl's `unroll` for the measurement
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_impl[
        num_cores,
        unroll=unroll,
        fold_gelu_gate_up=fold_gelu_gate_up,
        gelu_scale=gelu_scale,
    ](plain_store(C, 1, N), A, B, K, N)


@inline(.never)
def gemv_store_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    unroll: Int = 8,  # see gemv_impl's `unroll` for the measurement
](
    C: Some[Storable],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_impl[num_cores, unroll=unroll](C, A, B, K, N)


@inline(.always)
def gemv_batched_impl[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int = 1,
    a_prestaged: Bool = False,
    b_resident: Bool = False,
](
    C: Some[Storable],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    core_lo: Int = 0,
    core_cnt: Int = 0,
):
    """C[M, N] = A[M, K] @ B[N, K]^T — small-M batched HVX GEMV, writing each
    output vector through `C.store`.

    A few-row matmul is too small to amortize the HMX matrix path's fixed cost
    (M padded to the 32-row crouton tile, so the cost is flat in M), yet the
    weight read still dominates. Streaming each B row once and applying it to
    all `M` A-rows keeps the decode-style DDR-bound profile. `M` is comptime so
    the `M * unroll` fp32 accumulators are register-resident; drop `unroll` as
    `M` grows to stay under the HVX vector-register budget (mirrors
    `gemv_impl`).

    Bit-close to `M` independent `gemv_impl` calls: each `(m, j)` output
    is the same K-contiguous fp32 dot product, only the loop nest is shared.

    Parameters:
        num_cores: Number of NSP cores; the N output rows split across them.
        M: Number of A-rows (query rows). Comptime for register-resident accs.
        unroll: B-rows processed per tile, sharing one double-buffered DMA.
        a_prestaged: When True, `A` is an [M, K] block already in VTCM
            (staged by the caller, a fused layer): no A DMA and no barrier.
        b_resident: When True (needs `a_prestaged`), `B` is this core's rows
            already in VTCM: no B tile DMAs.

    Args:
        C: Output, shape [M, N], written as `C.store[w](Coord(m, j), vals)` for
            each run of row `m`'s output columns from `j`. The calls cover the
            `[M, N]` outputs exactly once.
        A: Input activations, shape [M, K] row-major.
        B: Weight matrix, shape [N, K] (transposed storage).
        K: Inner dimension (must be a multiple of 64).
        N: Output dimension.
        core_lo: With `core_cnt`, windows the cores to
            `[core_lo, core_lo+core_cnt)`; zero `core_cnt` means all cores.
            Only the `a_prestaged` path takes a window (it has no barrier to
            keep other cores waiting).
        core_cnt: The window's core count; zero means all cores.
    """
    comptime assert dtype == .float16, "gemv_batched_impl supports fp16 only"
    comptime assert type_of(C).dtype == dtype, "C must have the GEMV dtype"
    comptime assert (
        a_prestaged or not b_resident
    ), "a resident B needs a prestaged A"
    comptime SIMD_W = simd_width_of[
        dtype, target=default_qaic_accelerator()
    ]()  # 64
    comptime DTYPE_SIZE: Int = size_of[Scalar[dtype]]()  # 2

    debug_assert(
        K % SIMD_W == 0, "K must be a multiple of 64 (HVX vector width)"
    )

    var nsp_id = Int(npu_core_idx())
    # `num_cores` is the requested launch width, not the live NSP count
    # after the driver's clamp -- see `matmul/adapter.mojo` for why this
    # re-derives it rather than dealing tiles by the raw value.
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var thread_id = Int(npu_thread_idx())

    if thread_id >= _GEMV_NUM_COMPUTE_THREADS:
        return

    var tile_bytes = unroll * K * DTYPE_SIZE
    var aligned_tile_bytes = align_up(tile_bytes, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    var tile_ring = vtcm.alloc(
        _GEMV_NUM_COMPUTE_THREADS * 2 * aligned_tile_bytes
    )
    var a_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]  # [M, K]
    comptime if a_prestaged:
        # No barrier below, so a core outside the window may leave now.
        a_vtcm = A
        if core_cnt > 0:
            if nsp_id < core_lo or nsp_id >= core_lo + core_cnt:
                return
            nsp_id -= core_lo
            effective_num_cores = core_cnt
    else:
        # Stage all M A-rows into VTCM past the B ping-pong region (thread 0
        # DMAs, then `sync_hvx_threads` makes them visible), so the K-loop
        # never re-reads DDR.
        debug_assert(
            vtcm.used() + M * K * DTYPE_SIZE <= vtcm.size,
            "gemv_batched A staging exceeds VTCM budget",
        )
        var a_buf = vtcm.alloc(M * K * DTYPE_SIZE)
        if thread_id == 0:
            var a_handle = DMAOps.submit_linear(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                UInt32(M * K * DTYPE_SIZE),
                a_buf,
                True,
                0,
            )
            _ = DMAOps.wait(a_handle)
        sync_hvx_threads(UInt32(thread_id))
        a_vtcm = a_buf.unsafe_bitcast[Scalar[dtype]]()

    # Each NSP owns a contiguous slice of N; threads split it evenly across
    # the HVX compute threads (same partitioning as gemv_impl).
    var rows_per_nsp = ceildiv(N, effective_num_cores)
    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = nsp_start + rows_per_nsp
    if nsp_end > N:
        nsp_end = N

    var nsp_rows = nsp_end - nsp_start
    var rows_per_thread = ceildiv(nsp_rows, _GEMV_NUM_COMPUTE_THREADS)
    var t_start = nsp_start + thread_id * rows_per_thread
    var t_end = t_start + rows_per_thread
    if t_end > nsp_end:
        t_end = nsp_end

    var thread_rows = t_end - t_start
    if thread_rows <= 0:
        return

    var num_tiles = ceildiv(thread_rows, unroll)
    var k_vecs = K // SIMD_W

    var thread_offset = thread_id * 2 * aligned_tile_bytes
    var bufs: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2] = [
        tile_ring.unsafe_offset(thread_offset),
        tile_ring.unsafe_offset(thread_offset).unsafe_offset(
            aligned_tile_bytes
        ),
    ]

    var rows0 = thread_rows if thread_rows < unroll else unroll
    var handle: UInt32 = 0
    comptime if not b_resident:
        handle = DMAOps.submit_linear(
            UInt32(thread_id),
            B.unsafe_offset(t_start * K).unsafe_bitcast[UInt8](),
            UInt32(rows0 * K * DTYPE_SIZE),
            bufs[0],
            True,
            0,
        )

    var curr_buf = 0

    for tile_idx in range(num_tiles):
        var j = t_start + tile_idx * unroll
        var rows_this = t_end - j
        if rows_this > unroll:
            rows_this = unroll
        var next_buf = 1 - curr_buf

        var next_handle: UInt32 = 0
        comptime if not b_resident:
            if tile_idx + 1 < num_tiles:
                var j_next = j + unroll
                var rows_next = t_end - j_next
                if rows_next > unroll:
                    rows_next = unroll
                next_handle = DMAOps.submit_linear(
                    UInt32(thread_id),
                    B.unsafe_offset(j_next * K).unsafe_bitcast[UInt8](),
                    UInt32(rows_next * K * DTYPE_SIZE),
                    bufs[next_buf],
                    True,
                    0,
                )

        comptime if not b_resident:
            _ = DMAOps.wait(handle)
        handle = next_handle

        var b_tile: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime if b_resident:
            b_tile = B.unsafe_offset((j - nsp_start) * K)
        else:
            b_tile = bufs[curr_buf].unsafe_bitcast[Scalar[dtype]]()
        var u = 0

        # Full `unroll`-row groups: M * unroll register-resident accumulators.
        # bv is loaded once per (B-row, k-vec) and reused across all M A-rows —
        # the weight is read once and applied to every query row.
        while u + unroll <= rows_this:
            var acc: StaticTuple[SIMD[.float32, SIMD_W], M * unroll] = {
                fill = SIMD[.float32, SIMD_W](0)
            }

            for k_vec in range(k_vecs):
                var k_off = k_vec * SIMD_W
                comptime for uu in range(unroll):
                    var bv = b_tile.unsafe_load[width=SIMD_W](
                        (u + uu) * K + k_off
                    )
                    comptime for mm in range(M):
                        var av = a_vtcm.unsafe_load[width=SIMD_W](
                            mm * K + k_off
                        )
                        acc[mm * unroll + uu] = fmac_sf_hf(
                            acc[mm * unroll + uu], av, bv
                        )

            # Batch each row mm's `unroll` independent column reductions into
            # one vector before the epilogue/store (mirrors gemv_impl) — one
            # wider HVX store per row beats `unroll` scalar ones. SIMD width
            # must be a power of two; `unroll` isn't always one (e.g.
            # test_gemv_batched.mojo deliberately exercises unroll=3 to hit
            # ragged-tail paths), so fall back to the scalar form otherwise.
            comptime if unroll == 1 or unroll.is_power_of_two():
                comptime for mm in range(M):
                    var vals = SIMD[dtype, unroll](0)
                    comptime for uu in range(unroll):
                        vals[uu] = reduce_add(acc[mm * unroll + uu])[0].cast[
                            dtype
                        ]()
                    C.store[unroll](
                        Coord(mm, j + u),
                        rebind[SIMD[type_of(C).dtype, unroll]](vals),
                    )
            else:
                comptime for uu in range(unroll):
                    comptime for mm in range(M):
                        var val = reduce_add(acc[mm * unroll + uu])[0].cast[
                            dtype
                        ]()
                        C.store[1](
                            Coord(mm, j + u + uu),
                            rebind[Scalar[type_of(C).dtype]](val),
                        )

            u += unroll

        # Tail B-rows (fewer than `unroll` left): M accumulators.
        while u < rows_this:
            var acc: StaticTuple[SIMD[.float32, SIMD_W], M] = {
                fill = SIMD[.float32, SIMD_W](0)
            }
            for k_vec in range(k_vecs):
                var k_off = k_vec * SIMD_W
                var bv = b_tile.unsafe_load[width=SIMD_W](u * K + k_off)
                comptime for mm in range(M):
                    var av = a_vtcm.unsafe_load[width=SIMD_W](mm * K + k_off)
                    acc[mm] = fmac_sf_hf(acc[mm], av, bv)
            comptime for mm in range(M):
                var val = reduce_add(acc[mm])[0].cast[dtype]()
                C.store[1](
                    Coord(mm, j + u), rebind[Scalar[type_of(C).dtype]](val)
                )
            u += 1

        curr_buf = next_buf


@inline(.never)
def gemv_batched_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int = 1,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_batched_impl[num_cores, M=M, unroll=unroll](
        plain_store(C, M, N), A, B, K, N
    )


@inline(.never)
def gemv_batched_store_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int = 1,
](
    C: Some[Storable],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_batched_impl[num_cores, M=M, unroll=unroll](C, A, B, K, N)


def gemv_vtcm_bytes(K: Int, unroll: Int) -> Int:
    """VTCM one prestaged-A GEMV allocates from offset 0 (the B ping-pong
    ring of every compute thread) at inner dimension `K`; the plain kernels
    add their A staging past it."""
    return (
        _GEMV_NUM_COMPUTE_THREADS
        * 2
        * align_up(unroll * K * size_of[Float16](), HVX_VECTOR_SIZE)
    )


@inline(.never)
def gemv_prestaged_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    unroll: Int = 8,  # see gemv_impl's `unroll` default for the measurement
    b_resident: Bool = False,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    core_lo: Int,
    core_cnt: Int,
):
    """`gemv_kernel` reading A from `A_vtcm`, a [K] vector already in VTCM: no A
    DMA or barrier.

    Parameters:
        num_cores: Number of NSP cores; the N output rows are split across them.
        unroll: Row-unroll factor (see `gemv_impl`'s `unroll`).
        b_resident: When True, `B` is this core's rows already in VTCM.

    Args:
        C: Output pointer, shape [N].
        A_vtcm: The [K] input vector, already in VTCM.
        B: Weight matrix, shape [N, K] (transposed storage).
        K: Inner dimension (must be a multiple of 64).
        N: Output dimension.
        core_lo: Windows the cores to `[core_lo, core_lo+core_cnt)`.
        core_cnt: The window's core count; zero means all cores.
    """
    gemv_impl[
        dtype=dtype,
        num_cores,
        unroll=unroll,
        a_prestaged=True,
        b_resident=b_resident,
    ](plain_store(C, 1, N), A_vtcm, B, K, N, core_lo, core_cnt)


@inline(.never)
def gemv_batched_prestaged_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int = 1,
    b_resident: Bool = False,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    core_lo: Int,
    core_cnt: Int,
):
    """`gemv_batched_kernel` over an [M, K] block already in VTCM (see
    `gemv_prestaged_kernel`, `b_resident` included).

    Parameters:
        num_cores: Number of NSP cores; the N output rows are split across them.
        M: Number of A-rows (query rows). Comptime for register-resident accs.
        unroll: B-rows processed per tile, sharing one double-buffered DMA.
        b_resident: When True, `B` is this core's rows already in VTCM.

    Args:
        C: Output pointer, shape [M, N] row-major.
        A_vtcm: The [M, K] input block, already in VTCM.
        B: Weight matrix, shape [N, K] (transposed storage).
        K: Inner dimension (must be a multiple of 64).
        N: Output dimension.
        core_lo: Windows the cores to `[core_lo, core_lo+core_cnt)`.
        core_cnt: The window's core count; zero means all cores.
    """
    gemv_batched_impl[
        dtype=dtype,
        num_cores,
        M=M,
        unroll=unroll,
        a_prestaged=True,
        b_resident=b_resident,
    ](plain_store(C, M, N), A_vtcm, B, K, N, core_lo, core_cnt)


def gemv_gelu_gate_up[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    # Same measured default as `gemv_impl`'s `unroll` (see its docstring) --
    # this fold hits the same accumulator shape at the down-proj K (21504),
    # where 8 ties the K-heavy shapes' best candidates.
    unroll: Int = 8,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_down: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    ctx: DeviceContext,
) raises:
    """Decode (M=1) down-projection with the gate/up activation folded in.

    Computes `C[N] = prod @ W_down^T` where
    `prod[k] = gelu(gate_up[k]) * (gate_up[K+k] * gelu_scale)`, with `prod`
    materialized in VTCM inside the gemv's A-staging — one device submit, no
    separate split/gelu/mul op and no intermediate DDR buffer. `gate_up` is
    `[1, 2*K] = [gate|up]`; `W_down` is `[N, K]` (transposed storage, the same
    layout the plain gemv reads).
    """
    comptime npu_fn = gemv_kernel[
        dtype=dtype,
        num_cores=num_cores,
        unroll=unroll,
        fold_gelu_gate_up=True,
        gelu_scale=gelu_scale,
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C,
        gate_up,
        W_down,
        K,
        N,
    )
