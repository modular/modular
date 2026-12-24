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
"""Grouped MXFP6 GEMV for the MoE small-M (decode) path: per active expert `e`,
`C[e] = A[e] @ dequant(B[expert_ids[e]]).T` over the checkpoint's fixed MXFP6
grid -- the same grid, and the same chunk decode and accumulate primitives,
`gemv_mxfp6_impl` (`qaic/gemv_mxfp6.mojo`) runs at the DDR wall.

`grouped_matmul_ragged_kernel.mojo`'s scheduler deals one 512-row M-tile per
active expert across `num_cores` alone. At decode (one routed row per active
expert) that is one tile per active expert: most of the grid idles, and each
active core solves its lone tile through the HMX-crouton path at `M_pad=32` --
32 rows of matrix-engine work for the one row that exists. This kernel replaces
that tile space with the flattened `(active expert, N-row-tile)` one, dealt
across `num_cores * num_hvx_threads()` workers.

What is new here over `gemv_mxfp6_impl` is the grouped bookkeeping. Every active
expert (`M_e > 0`) contributes exactly `ceildiv(N, 32)` tiles and an inactive
slot contributes zero, so -- unlike `QAICGroupedMatmulRaggedScheduler`, whose
per-expert tile count varies with `M_e` -- the per-expert tile width is a runtime
constant, and one forward scan that never rewinds resolves a worker's flat tile
indices to `(expert_id, row_tile, row_base, m_count)`. That resolution happens up
front rather than inside the window loop, so the double-buffered DMA pipeline
stays flat across tile boundaries: looking an expert up mid-pipeline would mean
re-deriving it for both the window in flight and the one being prefetched. The
activation and `expert_start_indices`/`expert_ids` are staged into VTCM once per
NSP, because both scans walk every slot of the latter once per worker.

`M_e > 1` loops the row dimension around the same per-M=1 accumulate helpers
rather than the register-resident accumulator `gemv_mxfp6_batched_impl` uses: at
decode the row loop runs exactly once, so the hot path is a single
`gemv_mxfp6_impl` call, and a larger `M_e` re-decodes a weight chunk per row --
a cost that only lands off the measured critical path.

`grouped_gemv_mxfp6_applies` is the host dispatch gate, and the sole thing
standing between a dispatch decision and this kernel's fixed-size scratch.

Tested at the real Gemma4-31B-MoE TP=4 decode shapes: gate/up K=2816 N=704,
down K=704 N=2816, 8 active experts of 128, 1 routed row each -- see
`test_grouped_matmul_ragged_mxfp6.mojo`.
"""

from std.math import align_up, ceildiv, iota
from std.utils import StaticTuple
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import (
    qshim_get_vtcm_size,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)

from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    _ACC_BYTES,
    _CHUNK_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _NUM_COMPUTE_THREADS,
    _TILE_ROWS,
    _gemv_accumulate,
    _submit_window,
    _window_chunks,
)
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from qaic_max.sync import sync_hvx_threads
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from ..glm53.layer_trace import ST_QE_GUP_SCAN, glm53_stamp

comptime _WIN_CHUNKS: Int = MXFP6_GEMV_WIN_CHUNKS
comptime _WIN_BYTES: Int = _WIN_CHUNKS * _CHUNK_BYTES

# Routed-row bound the staged-activation and per-row accumulator scratch is
# reserved for. Comfortably covers Gemma4 MoE decode (8 active experts x 1 row)
# and small-batch decode; raising it grows those reservations and needs a
# re-measurement, not just a constant edit.
comptime GROUPED_GEMV_SMALL_ROWS_MAX: Int = 16

comptime _SCAN_W: Int = HVX_VECTOR_SIZE // 4
"""int32 lanes of one vector of the active-expert scan."""


@always_inline
def _active_expert_lanes(
    esi_i32: Pointer[Int32, MutUnsafeAnyOrigin],
    e0: Int,
    num_total_experts: Int,
) -> SIMD[DType.bool, _SCAN_W]:
    """Lanes `e0 + lane` of the experts holding rows (start index differs from
    the next one's), compared as vectors; lanes past `num_total_experts` are
    masked. Same result as the scalar `esi[e + 1] > esi[e]` walk."""
    var lane_ids = iota[DType.int32, _SCAN_W]()
    var here = esi_i32.unsafe_load[width=_SCAN_W](e0)
    var next = esi_i32.unsafe_load[width=_SCAN_W](e0 + 1)
    return next.gt(here) & lane_ids.lt(
        SIMD[DType.int32, _SCAN_W](Int32(num_total_experts - e0))
    )


@always_inline
def _first_live_lane(live: SIMD[DType.bool, _SCAN_W]) -> Int:
    """Lowest set lane of a non-empty `live`."""
    return Int(
        live.select(
            iota[DType.int32, _SCAN_W](), SIMD[DType.int32, _SCAN_W](_SCAN_W)
        ).reduce_min()
    )


@always_inline
def _clear_lane(
    live: SIMD[DType.bool, _SCAN_W], lane: Int
) -> SIMD[DType.bool, _SCAN_W]:
    return live & iota[DType.int32, _SCAN_W]().ne(
        SIMD[DType.int32, _SCAN_W](Int32(lane))
    )


@always_inline
def _count_active_experts(
    esi_i32: Pointer[Int32, MutUnsafeAnyOrigin], num_total_experts: Int
) -> Int:
    var n = 0
    for e0 in range(0, num_total_experts, _SCAN_W):
        n += Int(
            _active_expert_lanes(esi_i32, e0, num_total_experts)
            .select(
                SIMD[DType.int32, _SCAN_W](1), SIMD[DType.int32, _SCAN_W](0)
            )
            .reduce_add()
        )
    return n


# Per-worker cap on resolved (expert, row-tile) entries. At the two real Gemma4
# MoE projection shapes, 64 workers and `total_rows` at its gated max of 16:
# gate/up (N=704) needs 6, down (N=2816) needs 22.
comptime _MAX_TILES_PER_WORKER: Int = 64


def grouped_gemv_mxfp6_vtcm_bytes(
    K: Int, num_total_experts: Int, rows_max: Int = GROUPED_GEMV_SMALL_ROWS_MAX
) -> Int:
    """Scratch this kernel needs: B double buffers, staged activation and
    per-row fp32 accumulators (both reserved for the worst case of
    `rows_max` rows), and the staged `expert_start_indices`/`expert_ids`
    pair the tile scans walk."""
    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var a_row_bytes = align_up(chunks_per_tile * _CHUNK_K * 2, HVX_VECTOR_SIZE)
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES
        + rows_max * a_row_bytes
        + _NUM_COMPUTE_THREADS * rows_max * _ACC_BYTES
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
    )


@inline(.always)
def grouped_gemv_mxfp6_applies(
    num_cores: Int, num_total_experts: Int, total_rows: Int, K: Int, N: Int
) -> Bool:
    """Whether the grouped MXFP6 GEMV is safe and preferred over the tiled
    backend for this shape.

    Each bound is a fixed-size budget the kernel would otherwise overrun:
    `total_rows` against the per-row staging and accumulator slots, the
    per-worker tile count against the resolved-tile arrays, the activation row
    width against the 2D DMA descriptor's 16-bit width field, and the whole
    footprint against VTCM. A shape failing any of them declines to the
    tiled path, which is correct and merely slower. `grouped_gemv_mxfp6_kernel`
    keeps `debug_assert`s on the same figures, but those are invariants, not
    this guard: they compile out at the default assert level, so they cannot be
    what stands between a dispatch decision and silent corruption -- the same
    reasoning `gemv_mxfp6_batch_band_applies` (`matmul/adapter.mojo`) applies to
    its own VTCM budget check.
    """
    if total_rows > GROUPED_GEMV_SMALL_ROWS_MAX:
        return False
    # An active expert holds at least one routed row, so `total_rows` caps how
    # many of the `num_total_experts` slots can be active -- and is the tighter
    # of the two in the common case (128 slots, <= 16 rows at decode).
    var active_expert_bound = min(num_total_experts, total_rows)
    var worst_case_tiles_per_worker = ceildiv(
        active_expert_bound * ceildiv(N, _TILE_ROWS),
        num_cores * num_hvx_threads(),
    )
    if worst_case_tiles_per_worker > _MAX_TILES_PER_WORKER:
        return False
    # `submit_2d`'s fast path packs the row width into a 16-bit field without
    # range-checking it (see its TODO), so an over-wide row would silently
    # transfer the wrong byte count rather than fail.
    if K * 2 > Int(UINT16_MAX_U32):
        return False
    # The same device VTCM the generic backend sizes against, taken with its
    # slack so the two dispatchers cannot disagree about how much there is.
    return (
        grouped_gemv_mxfp6_vtcm_bytes(K, num_total_experts)
        <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    )


@inline(.never)
def grouped_gemv_mxfp6_kernel[
    num_cores: Int, rows_max: Int = GROUPED_GEMV_SMALL_ROWS_MAX
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    total_rows: Int,
    K: Int,
    N: Int,
):
    """`C[e] = A[e] @ dequant(B[expert_ids[e]]).T` per active expert `e`
    (M_e = expert_start_indices[e+1] - expert_start_indices[e] rows), over
    the fixed MXFP6 grid, for small `total_rows`.

    Parameters:
        num_cores: Number of NSPs the (expert, row-tile) space is dealt
            across (before dealing across this NSP's HVX threads).
        rows_max: Routed-row bound the staged-activation and accumulator
            scratch is reserved for. The standalone op keeps
            `GROUPED_GEMV_SMALL_ROWS_MAX`; the fused MoE FFN's GEMV arm
            (`ffn_mega_moe/ffn_gemv_arm.mojo`) raises it for the rows a
            decode batch routes.

    Args:
        C: Output, shape [total_rows, N] row-major (same row grouping as A).
        A: Activation, shape [total_rows, K] row-major, grouped by expert.
        B: MXFP6 grid, one `ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)`
            chunks x `MXFP6_NUM_BYTES_PER_CHUNK`-byte grid per expert,
            concatenated in `expert_ids` weight-index order.
        expert_start_indices: [num_total_experts + 1] row boundaries in A/C.
        expert_ids: [num_total_experts] slot -> B weight-index map; inactive
            slots carry -1 and a zero-length span.
        num_total_experts: Length of `expert_ids`.
        total_rows: A.dim(0).
        K: Inner dimension.
        N: Output dimension.
    """
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        # Measurement build only: a thread that skips the scan still reaches
        # the stage, so its timeline keeps every stamp.
        glm53_stamp(ST_QE_GUP_SCAN)
        return
    var nsp_id = Int(npu_core_idx())

    debug_assert(
        total_rows <= rows_max,
        "grouped_gemv_mxfp6: total_rows exceeds the reserved row scratch",
    )
    debug_assert(
        grouped_gemv_mxfp6_vtcm_bytes(K, num_total_experts, rows_max)
        <= Int(qshim_get_vtcm_size()),
        "grouped_gemv_mxfp6 scratch exceeds the VTCM budget",
    )
    debug_assert(
        UInt32(K * 2) <= UINT16_MAX_U32,
        (
            "grouped_gemv_mxfp6 A stage: K*2 exceeds the 2D DMA descriptor's"
            " 16-bit width field"
        ),
    )

    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var row_tiles_per_expert = ceildiv(N, _TILE_ROWS)
    var wins_per_tile = ceildiv(chunks_per_tile, _WIN_CHUNKS)
    var b_expert_stride = row_tiles_per_expert * tile_bytes

    # VTCM: [ B double buffers | staged A | accumulators | esi | eid ]
    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(rows_max * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * rows_max * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(
        thread_id * rows_max * _ACC_BYTES
    )
    var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
    var meta_base = vtcm.alloc(esi_bytes + num_total_experts * 4)
    var esi_vtcm = meta_base.unsafe_bitcast[UInt32]()
    var eid_vtcm = meta_base.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()

    var a_row_pairs = a_row_bytes // 4
    if thread_id == 0:
        var h_esi = DMAOps.submit_linear(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            UInt32((num_total_experts + 1) * 4),
            meta_base,
            True,
            0,
        )
        var h_eid = DMAOps.submit_linear(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            UInt32(num_total_experts * 4),
            meta_base.unsafe_offset(esi_bytes),
            True,
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)

        # A's rows sit K elements apart in DDR and one padded row apart in
        # VTCM, so the whole activation is one strided 2D transfer rather than
        # `total_rows` linear ones: staging here is submit-side latency, and
        # descriptor count is what moves it, not bytes.
        if total_rows > 0:
            var h2d = DMAOps.submit_2d(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                a_vtcm,
                UInt32(total_rows),
                UInt32(K * 2),
                UInt32(a_row_bytes),
                UInt32(K * 2),
                0,
            )
            _ = DMAOps.wait(h2d)

        # The tail past K is zeroed so the grid's padded last chunk cannot
        # contribute, exactly as `gemv_mxfp6_impl` zeros it.
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var a_row_elems = a_row_bytes // 2
        for m in range(total_rows):
            for k in range(K, k_padded):
                a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()

    var esi_i32 = esi_vtcm.unsafe_bitcast[Int32]()
    var num_active_tiles = (
        _count_active_experts(esi_i32, num_total_experts) * row_tiles_per_expert
    )

    # NSPs before threads: the weight stream is a per-NSP resource, so the
    # per-NSP tile count is what bounds the slowest core.
    var first_tile = nsp_id + num_cores * thread_id
    var tile_stride = num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_active_tiles:
        glm53_stamp(ST_QE_GUP_SCAN)
        return
    var my_tiles = ceildiv(num_active_tiles - first_tile, tile_stride)
    debug_assert(
        my_tiles <= _MAX_TILES_PER_WORKER,
        "grouped_gemv_mxfp6: worker tile count exceeds the resolved-tile list",
    )

    var arr_expert_id = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_row_tile = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_row_base = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_m_count = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    # Active expert `k` owns tiles [k * row_tiles_per_expert, (k + 1) *
    # row_tiles_per_expert); worker tile `i` is global tile `first_tile + i *
    # tile_stride`.
    var k_active = 0
    for e0 in range(0, num_total_experts, _SCAN_W):
        var live = _active_expert_lanes(esi_i32, e0, num_total_experts)
        while live.reduce_or():
            var lane = _first_live_lane(live)
            var e = e0 + lane
            var lo = k_active * row_tiles_per_expert
            var i_lo = ceildiv(max(lo - first_tile, 0), tile_stride)
            var i_hi = min(
                ceildiv(lo + row_tiles_per_expert - first_tile, tile_stride),
                my_tiles,
            )
            var row0 = Int(esi_vtcm.unsafe_offset(e)[])
            var m_e = Int(esi_vtcm.unsafe_offset(e + 1)[]) - row0
            for i in range(i_lo, i_hi):
                arr_expert_id[i] = eid_vtcm.unsafe_offset(e)[]
                arr_row_tile[i] = Int32(first_tile + i * tile_stride - lo)
                arr_row_base[i] = Int32(row0)
                arr_m_count[i] = Int32(m_e)
            k_active += 1
            live = _clear_lane(live, lane)

    # Measurement build only: the qwen4_exp MoE half stamps the end of the
    # active scan + tile walk here, before the first weight wait
    # (`ST_QE_GUP_SCAN`, `glm53/layer_trace.mojo`).
    glm53_stamp(ST_QE_GUP_SCAN)

    var total_wins = my_tiles * wins_per_tile

    @__allow_legacy_any_origin_fields
    def b_tile_addr(
        ti: Int,
    ) {
        imm B,
        imm arr_expert_id,
        imm arr_row_tile,
        imm b_expert_stride,
        imm tile_bytes,
    } -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return B.unsafe_offset(
            Int(arr_expert_id[ti]) * b_expert_stride
        ).unsafe_offset(Int(arr_row_tile[ti]) * tile_bytes)

    var handle = _submit_window[_WIN_CHUNKS](
        thread_id, b_tile_addr(0), 0, chunks_per_tile, bufs
    )

    for wi in range(total_wins):
        var ti = wi // wins_per_tile
        var w = wi - ti * wins_per_tile
        var cur = bufs.unsafe_offset((wi & 1) * _WIN_BYTES)
        var row_base = Int(arr_row_base[ti])
        var m_count = Int(arr_m_count[ti])

        var next_handle: UInt32 = 0
        if wi + 1 < total_wins:
            var ti_n = (wi + 1) // wins_per_tile
            next_handle = _submit_window[_WIN_CHUNKS](
                thread_id,
                b_tile_addr(ti_n),
                (wi + 1) - ti_n * wins_per_tile,
                chunks_per_tile,
                bufs.unsafe_offset((1 - (wi & 1)) * _WIN_BYTES),
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if w == 0:
            for m in range(m_count):
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ]().unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var nch = _window_chunks[_WIN_CHUNKS](w, chunks_per_tile)
        for m in range(m_count):
            _gemv_accumulate(
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ](),
                cur,
                a_pairs.unsafe_offset(
                    (row_base + m) * a_row_pairs
                ).unsafe_offset(w * _WIN_CHUNKS * (_CHUNK_K // 2)),
                nch,
            )

        if w + 1 == wins_per_tile:
            var col0 = Int(arr_row_tile[ti]) * _TILE_ROWS
            for m in range(m_count):
                var acc_slot = (
                    acc_thread_base.unsafe_offset(m * _ACC_BYTES)
                ).unsafe_bitcast[Float32]()
                # Lane `r` is (row r, even K) and lane `32 + r` is (row r, odd
                # K) -- `gemv_mxfp6_impl`'s identical tail -- so one add folds
                # the accumulator.
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var c_row = C.unsafe_offset((row_base + m) * N).unsafe_offset(
                    col0
                )
                if col0 + _TILE_ROWS <= N:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, rows.cast[.float16]()
                    )
                else:
                    for r in range(N - col0):
                        c_row.unsafe_offset(r)[] = rows[r].cast[.float16]()


def grouped_gemv_mxfp6_dispatch[
    num_cores: Int
](
    ctx: DeviceContext,
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    total_rows: Int,
    K: Int,
    N: Int,
) raises:
    """Compiles and enqueues `grouped_gemv_mxfp6_kernel`."""
    comptime npu_fn = grouped_gemv_mxfp6_kernel[num_cores=num_cores]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C,
        A,
        B,
        expert_start_indices,
        expert_ids,
        num_total_experts,
        total_rows,
        K,
        N,
    )
