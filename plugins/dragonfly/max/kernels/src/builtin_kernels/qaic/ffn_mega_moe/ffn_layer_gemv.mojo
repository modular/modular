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
"""A Gemma4 MoE layer's whole feed-forward side as one launch, for decode:
the second half of the fused route+FFN and whole-layer ops.

The shared MLP (`ffn_shared_gemv.mojo`) and the routed experts' GEMV arm
(`ffn_gemv_arm.mojo`) have the same two-phase shape -- gate|up row-tiles
over the packed grid into a DDR scratch, a cross-core barrier, then the
activation and the down row-tiles -- so one dispatch runs both: phase 1
deals the shared tiles and the (expert, tile) units over one worker space,
phase 2 the shared down tiles and the (token, tile) expert units. The
output is `[rows, 2 * hidden]`, the shared partial in the low half and the
experts' in the high half, so the two tensor-parallel partials ride ONE
allreduce and the tail op (`gemma4_moe_tail.mojo`) reads the halves
through a row stride.

Every tile's arithmetic is the stand-alone ops' own helpers, so the
halves are bit-identical to those ops' outputs; only the dealing changes.
Past the row cap (prefill) the two stand-alone paths run into temporaries
and one launch copies them into the halves.
"""

from std.math import align_up, ceildiv, iota
from std.utils import StaticTuple
from std.sys import simd_width_of
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic100,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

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
from ..gemv_mxfp8 import _gemv_accumulate_mxfp8, _gemv_accumulate_mxfp8_batched
from ..grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    _gemv_accumulate_mxfp4,
    _gemv_accumulate_mxfp4_batched,
)
from ..grouped_matmul_ragged.grouped_gemv_mxfp6 import _MAX_TILES_PER_WORKER
from ..mxfp4 import MXFP4_NUM_BYTES_PER_CHUNK
from ..mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from ..gemma4_moe_route import (
    _counting_sort_distinct,
    _route_softmax_row,
    _route_topk_sum,
    route_front_vtcm_bytes,
)
from ..topk import _topk_row
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, global_barrier
from qaic_max.dma import DMAOps, DMAPointer, DMAPointerSource
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .ffn_gemv_arm import (
    FFN_GEMV_ARM_MAX_ROWS,
    _gemv_arm_act_row,
    ffn_gemv_arm_applies,
)
from .ffn_mega import ffn_mega_combine_dispatch
from .ffn_shared_gemv import ffn_shared_gemv_applies, ffn_shared_gemv_dispatch
from .ffn_tile_config import ffn_select_tile

comptime _WIN_CHUNKS: Int = MXFP6_GEMV_WIN_CHUNKS
comptime _WIN_BYTES: Int = _WIN_CHUNKS * _CHUNK_BYTES

comptime FFN_W_MXFP6: Int = 0
"""Weight grid format: MXFP6 (E2M3), Gemma4's grids and the default."""
comptime FFN_W_MXFP4: Int = 1
"""Weight grid format: MXFP4 (E2M1), `qaic/mxfp4.mojo`'s grid."""
comptime FFN_W_MXFP8: Int = 2
"""Weight grid format: MXFP8 (E4M3), `qaic/mxfp8.mojo`'s grid."""

comptime _w_chunk_bytes[fmt: Int]: Int = (
    Int(MXFP4_NUM_BYTES_PER_CHUNK) if fmt
    == FFN_W_MXFP4 else (
        Int(MXFP8_NUM_BYTES_PER_CHUNK) if fmt == FFN_W_MXFP8 else _CHUNK_BYTES
    )
)
"""Chunk stride of a weight format's grid; the chunk geometry (32 rows by 128
K values) is the same in all three."""

comptime _w_win_chunks[w_s: Int, w_e: Int]: Int = (
    _WIN_CHUNKS if w_s == FFN_W_MXFP6
    and w_e
    == FFN_W_MXFP6 else _WIN_BYTES
    // max(_w_chunk_bytes[w_s], _w_chunk_bytes[w_e])
)
"""Chunks per weight window when the shared grid is `w_s` and the experts'
`w_e`: the MXFP6 window's bytes in the wider format's chunks, so both streams
cut a tile into the same windows."""


comptime _w_win_chunks_scaled[w_s: Int, w_e: Int, win_scale: Int]: Int = (
    _WIN_BYTES * win_scale
) // max(_w_chunk_bytes[w_s], _w_chunk_bytes[w_e])
"""`_w_win_chunks` for a window `win_scale` times the default window's bytes
(the same count at `win_scale = 1` for every pair but the MXFP6 pair's
`_WIN_CHUNKS`). Only the non-default grids take it."""


comptime _last_chunk_k[K: Int]: Int = (
    K % _CHUNK_K if K % _CHUNK_K != 0 else _CHUNK_K
)
"""K values in the last chunk of a grid `K` wide; a whole chunk when `K` is 0
(known at run time only)."""


@always_inline
def _w_accumulate[
    fmt: Int,
    scale_once: Bool = False,
    aligned: Bool = False,
    last_k: Int = _CHUNK_K,
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    num_chunks: Int,
):
    """The stand-alone GEMV's chunk fold for a weight format. `scale_once` and
    `aligned` reach the MXFP4 / MXFP8 leaves (scale applied once per block,
    aligned loads); MXFP6 ignores both. Both default off. The last chunk
    folds only its first `last_k` K values (MXFP4 and MXFP8), in a fold of
    its own, so the whole chunks run the same code as every other caller."""
    comptime if last_k < _CHUNK_K:
        var full = num_chunks - 1
        _w_accumulate[fmt, scale_once, aligned](acc_slot, buf, a, full)
        var last = buf.unsafe_offset(full * _w_chunk_bytes[fmt])
        var a_last = a.unsafe_offset(full * (_CHUNK_K // 2))
        comptime if fmt == FFN_W_MXFP4:
            _gemv_accumulate_mxfp4[scale_once, aligned, k=last_k](
                acc_slot, last, a_last, 1
            )
        else:
            comptime assert fmt == FFN_W_MXFP8, "MXFP6 folds whole chunks"
            _gemv_accumulate_mxfp8[scale_once, aligned, k=last_k](
                acc_slot, last, a_last, 1
            )
    elif fmt == FFN_W_MXFP4:
        _gemv_accumulate_mxfp4[scale_once, aligned](
            acc_slot, buf, a, num_chunks
        )
    elif fmt == FFN_W_MXFP8:
        _gemv_accumulate_mxfp8[scale_once, aligned](
            acc_slot, buf, a, num_chunks
        )
    else:
        _gemv_accumulate(acc_slot, buf, a, num_chunks)


@always_inline
def _store_tile_rows(
    thread_id: Int,
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    acc_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows: Int,
    row_stride: Int,
    cols_left: Int,
):
    """Stores `rows` accumulators' tile outputs (row `m`'s accumulator
    `m * _ACC_BYTES` past `acc_base`, its halves summed, in fp16; at most
    `cols_left` of its 32 columns) to DDR rows `row_stride` elements apart
    from `dst`, by one transfer. Each row's fp16 result is written over the
    start of its own accumulator first, so the transfer reads VTCM only:
    the kernel never stores to DDR directly."""
    for m in range(rows):
        var acc = acc_base.unsafe_offset(m * _ACC_BYTES)
        var halves = (
            acc.unsafe_bitcast[Float32]().unsafe_load[width=_LANES](0).split()
        )
        var rows_v = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
            SIMD[.float32, _HALF_LANES]
        ](halves[1])
        acc.unsafe_bitcast[Float16]().unsafe_store[width=_HALF_LANES](
            0, rows_v.cast[.float16]()
        )
    _ = DMAOps.wait(
        DMAOps.submit_2d_unsafe(
            UInt32(thread_id),
            acc_base,
            dst.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(min(cols_left, _TILE_ROWS) * 2),
            UInt32(row_stride * 2),
            UInt32(_ACC_BYTES),
            True,
            0,
        )
    )


@always_inline
def _pack_tile_rows(
    acc_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows: Int,
    stage_stride: Int,
    tile: Int,
):
    """`_store_tile_rows`'s fp16 results, into tile column `tile` of a staging
    row per accumulator (rows `stage_stride` bytes apart), so that several
    tiles leave in one transfer (`_submit_stage_store`)."""
    for m in range(rows):
        var acc = acc_base.unsafe_offset(m * _ACC_BYTES)
        var halves = (
            acc.unsafe_bitcast[Float32]().unsafe_load[width=_LANES](0).split()
        )
        var rows_v = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
            SIMD[.float32, _HALF_LANES]
        ](halves[1])
        stage.unsafe_offset(
            m * stage_stride + tile * _TILE_ROWS * 2
        ).unsafe_bitcast[Float16]().unsafe_store[width=_HALF_LANES](
            0, rows_v.cast[.float16]()
        )


@always_inline
def _submit_stage_store(
    thread_id: Int,
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows: Int,
    stage_stride: Int,
    row_stride: Int,
    cols: Int,
) -> UInt32:
    """Starts the transfer of `cols` columns of `rows` staging rows to DDR rows
    `row_stride` elements apart from `dst`; the caller waits it."""
    return DMAOps.submit_2d_unsafe(
        UInt32(thread_id),
        stage,
        dst.unsafe_bitcast[UInt8](),
        UInt32(rows),
        UInt32(cols * 2),
        UInt32(row_stride * 2),
        UInt32(stage_stride),
        True,
        0,
    )


@always_inline
def _w_accumulate_batch[
    fmt: Int, rows: Int, last_k: Int = _CHUNK_K
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """The stand-alone batched fold of `rows` rows for MXFP4 or MXFP8; the last
    chunk as in `_w_accumulate`."""
    comptime if last_k < _CHUNK_K:
        var full = num_chunks - 1
        _w_accumulate_batch[fmt, rows](acc_slot, buf, a, a_row_pairs, full)
        var last = buf.unsafe_offset(full * _w_chunk_bytes[fmt])
        var a_last = a.unsafe_offset(full * (_CHUNK_K // 2))
        comptime if fmt == FFN_W_MXFP4:
            _gemv_accumulate_mxfp4_batched[rows, last_k](
                acc_slot, last, a_last, a_row_pairs, 1
            )
        else:
            comptime assert fmt == FFN_W_MXFP8, "no batched MXFP6 fold here"
            _gemv_accumulate_mxfp8_batched[rows, last_k](
                acc_slot, last, a_last, a_row_pairs, 1
            )
    elif fmt == FFN_W_MXFP4:
        _gemv_accumulate_mxfp4_batched[rows](
            acc_slot, buf, a, a_row_pairs, num_chunks
        )
    else:
        comptime assert fmt == FFN_W_MXFP8, "no batched MXFP6 fold here"
        _gemv_accumulate_mxfp8_batched[rows](
            acc_slot, buf, a, a_row_pairs, num_chunks
        )


@always_inline
def _w_accumulate_rows[
    fmt: Int,
    scale_once: Bool = False,
    aligned: Bool = False,
    last_k: Int = _CHUNK_K,
](
    acc_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    rows: Int,
    num_chunks: Int,
):
    """`_w_accumulate` for `rows` consecutive rows. MXFP4/MXFP8 decode each
    chunk once for up to four rows; with `scale_once` or `aligned` every row
    takes the one-row fold so a row's sum never depends on its batch size.
    `last_k` as in `_w_accumulate`."""
    var m = 0
    comptime if (fmt == FFN_W_MXFP4 or fmt == FFN_W_MXFP8) and not (
        scale_once or aligned
    ):
        while m + 4 <= rows:
            _w_accumulate_batch[fmt, 4, last_k](
                acc_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ](),
                buf,
                a.unsafe_offset(m * a_row_pairs),
                a_row_pairs,
                num_chunks,
            )
            m += 4
        if m + 2 <= rows:
            _w_accumulate_batch[fmt, 2, last_k](
                acc_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ](),
                buf,
                a.unsafe_offset(m * a_row_pairs),
                a_row_pairs,
                num_chunks,
            )
            m += 2
    while m < rows:
        _w_accumulate[fmt, scale_once, aligned, last_k=last_k](
            acc_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[Float32](),
            buf,
            a.unsafe_offset(m * a_row_pairs),
            num_chunks,
        )
        m += 1


@always_inline
def _w_submit_window[
    win_chunks: Int, chunk_bytes: Int
](
    thread_id: Int,
    tile: DMAPointer[UInt8, _],
    w: Int,
    chunks_per_tile: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
) -> UInt32:
    """`gemv_mxfp6._submit_window` at another grid's chunk stride."""
    return DMAOps.submit_linear(
        UInt32(thread_id),
        tile.unsafe_offset(w * win_chunks * chunk_bytes),
        UInt32(_window_chunks[win_chunks](w, chunks_per_tile) * chunk_bytes),
        dst,
        True,
        0,
    )


comptime _SPAN_TILES: Int = 16
"""Maximum down tiles in an ungrouped expert span. Grouped spans may be larger
and are admitted only when the launch fits the VTCM budget."""


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


# AI200 check: decode/MAC weights (4:1) and the scaled first window were tuned
# on AI100; AI200 runs win_scale 1, so re-bench phase 1 at rows 1/24 there.
@inline(.always)
def _p1_expert_tile_cost(rows: Int) -> Int:
    """Relative cost of one expert tile over `rows` routed rows: a chunk is
    decoded once per row pair, and every row adds its own multiply-adds."""
    return 4 * ((rows + 1) // 2) + rows


# AI200 check: the shared tile's weight was stamped on one AI100 SoC only.
@inline(.always)
def _p1_shared_tile_cost(rows: Int) -> Int:
    """Relative cost (`_p1_expert_tile_cost`'s scale) of one shared tile over
    the token rows: an expert tile's decode per row pair, half its
    multiply-adds (a 24-row stamp put it near 12 one-row expert tiles)."""
    return 4 * ((rows + 1) // 2) + rows // 2


def _p1_cost_prefix(
    act_rows: Pointer[Int32, MutUnsafeAnyOrigin],
    act_cost: Pointer[Int32, MutUnsafeAnyOrigin],
    num_active: Int,
):
    """`act_cost[k]`: the summed `_p1_expert_tile_cost` of the first `k` active
    experts' tiles (one tile each)."""
    var sum = 0
    act_cost[] = 0
    for k in range(num_active):
        sum += _p1_expert_tile_cost(Int(act_rows.unsafe_offset(k)[]))
        act_cost.unsafe_offset(k + 1)[] = Int32(sum)


@inline(.always)
def _p1_shared_tile_of(worker: Int, shared_tiles: Int, num_cores: Int) -> Int:
    """The shared tile a worker takes in the cost-balanced deal, or -1: the
    tiles go to the last workers, each on its own core (tile `t` is on core
    `t % num_cores`) when the offset allows."""
    var workers = num_cores * _NUM_COMPUTE_THREADS
    var base = workers - shared_tiles
    if base % num_cores != 0:
        base = 0
    if worker >= base and worker < base + shared_tiles:
        return worker - base
    return -1


@inline(.always)
def _p1_shared_before(worker: Int, shared_tiles: Int, num_cores: Int) -> Int:
    """Workers below `worker` that take a shared tile (`_p1_shared_tile_of`)."""
    var base = num_cores * _NUM_COMPUTE_THREADS - shared_tiles
    if base % num_cores != 0:
        base = 0
    return min(max(worker - base, 0), shared_tiles)


@inline(.always)
def _p1_expert_unit_at(
    act_cost: Pointer[Int32, MutUnsafeAnyOrigin],
    num_active: Int,
    expert_tiles: Int,
    cost: Int,
) -> Int:
    """The number of expert tile units whose start (the cost of the units
    before them, `expert_tiles` units per expert) is below `cost`."""
    if cost <= 0:
        return 0
    if cost >= Int(act_cost.unsafe_offset(num_active)[]) * expert_tiles:
        return num_active * expert_tiles
    # Binary search: the last expert whose cost before it is below `cost`.
    var lo = 0
    var hi = num_active - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(act_cost.unsafe_offset(mid)[]) * expert_tiles < cost:
            lo = mid
        else:
            hi = mid - 1
    var before = Int(act_cost.unsafe_offset(lo)[]) * expert_tiles
    var tile_cost = Int(act_cost.unsafe_offset(lo + 1)[]) - Int(
        act_cost.unsafe_offset(lo)[]
    )
    return lo * expert_tiles + ceildiv(cost - before, tile_cost)


@inline(.always)
def _phase1_vtcm_bytes(
    hidden: Int,
    num_total_experts: Int,
    rows: Int,
    listed: Bool = False,
    win_scale: Int = 1,
    list_rows: Bool = False,
) -> Int:
    var a_row_bytes = align_up(
        ceildiv(hidden, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES * win_scale
        + rows * a_row_bytes
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + (
            align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
            + _NUM_COMPUTE_THREADS * 2 * rows * _P1_STAGE_ROW if listed else 0
        )
        + (
            3
            * align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE) if (
                listed and list_rows
            ) else 0
        )
    )


@inline(.always)
def _phase2_vtcm_bytes(
    hidden: Int, inter: Int, moe_dim: Int, num_total_experts: Int, rows: Int
) -> Int:
    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    var gu_s_row = align_up(2 * leg_s * 2, HVX_VECTOR_SIZE)
    var gu_e_row = align_up(2 * leg_e * 2, HVX_VECTOR_SIZE)
    var act_s_row = align_up(
        ceildiv(inter, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    var act_e_row = align_up(
        ceildiv(moe_dim, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES
        + rows * (gu_s_row + gu_e_row + act_s_row + act_e_row)
        + 2 * HVX_VECTOR_SIZE
        + _NUM_COMPUTE_THREADS * _ACC_BYTES
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + 3 * align_up(rows * 4, HVX_VECTOR_SIZE)
        + align_up(rows * 2, HVX_VECTOR_SIZE)
    )


@inline(.always)
def _span_geometry(
    workers: Int,
    total_tokens: Int,
    row_tiles: Int,
    group_experts: Bool = False,
) -> Tuple[Int, Int, Bool]:
    """Returns `(n_spans, span_len, grouped)` for routed down tiles.

    `grouped` aligns complete routed slots to NSPs when the core and slot
    counts divide evenly. The launch budget checks the resulting span buffers.
    """
    var num_cores = workers // _NUM_COMPUTE_THREADS
    if group_experts and num_cores > 0 and total_tokens > 0:
        var nsp_per_expert = max(num_cores // total_tokens, 1)
        var grouped_spans = _NUM_COMPUTE_THREADS * nsp_per_expert
        if num_cores % total_tokens == 0 or total_tokens % num_cores == 0:
            return (grouped_spans, ceildiv(row_tiles, grouped_spans), True)
    var n_spans = max(
        max(1, workers // max(total_tokens, 1)),
        ceildiv(row_tiles, _SPAN_TILES),
    )
    return (n_spans, ceildiv(row_tiles, n_spans), False)


@fieldwise_init
struct _P2Plan(TrivialRegisterPassable):
    """A worker's share of `_layer_phase2_spans`: its run of shared down
    tiles, and the geometry of the routed slots' spans."""

    var row_tiles: Int
    var s_tile_bytes: Int
    var e_tile_bytes: Int
    var n_spans: Int
    var span_len: Int
    var grouped: Bool
    var sh_per: Int
    var sh_first: Int
    var sh_count: Int


@always_inline
def _p2_plan(
    workers: Int,
    worker: Int,
    total_tokens: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    group_experts: Bool = False,
) -> _P2Plan:
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    var geometry = _span_geometry(
        workers, total_tokens, row_tiles, group_experts
    )
    var sh_per = ceildiv(row_tiles, workers)
    var sh_first = min(worker * sh_per, row_tiles)
    return _P2Plan(
        row_tiles,
        ceildiv(inter, _CHUNK_K) * _CHUNK_BYTES,
        ceildiv(moe_dim, _CHUNK_K) * _CHUNK_BYTES,
        geometry[0],
        geometry[1],
        geometry[2],
        sh_per,
        sh_first,
        min(sh_per, row_tiles - sh_first),
    )


@always_inline
def _p2_group_experts(num_tokens: Int) -> Bool:
    """Returns whether a launch of `num_tokens` rows groups its routed slots
    onto NSPs. `_phase2_issue_early`, `_layer_phase2_spans` and
    `ffn_layer_spans_applies` must all plan with it, or the early transfers
    and phase 2 disagree on which span a worker owns."""
    return num_tokens == 1


@inline(.always)
def _p2_expert_worker(
    nsp_id: Int,
    thread_id: Int,
    num_cores: Int,
    grouped: Bool,
) -> Int:
    """Returns the worker index for routed spans.

    Core-major numbering keeps every thread of an NSP on the same routed slot
    when the plan groups experts; the ordinary worker order preserves the
    fallback span distribution.
    """
    if grouped:
        return nsp_id * _NUM_COMPUTE_THREADS + thread_id
    return nsp_id + num_cores * thread_id


@always_inline
def _p2_early_thread_bytes(plan: _P2Plan) -> Int:
    """Returns one thread's share of `_p2_early_region`: its shared run and
    its first span."""
    return plan.sh_per * plan.s_tile_bytes + plan.span_len * plan.e_tile_bytes


@always_inline
def _p2_early_region(
    thread_id: Int, plan: _P2Plan
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """Where `_phase2_issue_early` lands a thread's shared run and then its
    first span: near the top of VTCM, below the first-window slots of
    `_p1_early_slot`, above what phase 1 and phase 2 allocate."""
    var vtcm = VTCMAllocator()
    return vtcm.base.unsafe_offset(
        vtcm.size
        - _NUM_COMPUTE_THREADS * _WIN_BYTES
        - (_NUM_COMPUTE_THREADS - thread_id) * _p2_early_thread_bytes(plan)
    ).unsafe_origin_cast[MutUnsafeAnyOrigin]()


@always_inline
def _phase2_issue_early[
    num_cores: Int
](
    W_sdn: DMAPointer[UInt8, _],
    W_edn: DMAPointer[UInt8, _],
    slot_experts: Pointer[Int32, MutUnsafeAnyOrigin],
    eid_vtcm: Pointer[Int32, MutUnsafeAnyOrigin],
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
    total_tokens: Int,
) -> Tuple[UInt32, UInt32]:
    """Issues this worker's phase 2 transfers into its `_p2_early_region`
    ahead of phase 2: its run of shared down tiles and its first span,
    whose slot follows the same `plan.grouped` worker mapping as phase 2,
    which `num_tokens` decides through `_p2_group_experts`.
    Returns their handles, `INVALID_UDMA_HANDLE` for one the worker does not
    have, for `_layer_phase2_spans` with `early`. A core that
    finishes phase 1 ahead of the others then streams phase 2's weights
    instead of idling at the barrier. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var workers = effective_num_cores * _NUM_COMPUTE_THREADS
    var shared_worker = nsp_id + effective_num_cores * thread_id
    var plan = _p2_plan(
        workers,
        shared_worker,
        total_tokens,
        hidden,
        inter,
        moe_dim,
        group_experts=_p2_group_experts(num_tokens),
    )
    var expert_worker = _p2_expert_worker(
        nsp_id, thread_id, effective_num_cores, plan.grouped
    )
    var region = _p2_early_region(thread_id, plan)
    var h_sh = INVALID_UDMA_HANDLE
    if plan.sh_count > 0:
        h_sh = DMAOps.submit_linear_copy(
            UInt32(thread_id),
            W_sdn.unsafe_offset(plan.sh_first * plan.s_tile_bytes),
            plan.sh_count * plan.s_tile_bytes,
            region,
            0,
        )
    var h_span = INVALID_UDMA_HANDLE
    var t0 = (expert_worker % plan.n_spans) * plan.span_len
    var count = min(plan.span_len, plan.row_tiles - t0)
    if expert_worker < total_tokens * plan.n_spans and count > 0:
        var expert = Int(
            slot_experts.unsafe_offset(expert_worker // plan.n_spans)[]
        )
        var wid = max(Int(eid_vtcm.unsafe_offset(expert)[]), 0)
        h_span = DMAOps.submit_linear_copy(
            UInt32(thread_id),
            W_edn.unsafe_offset(
                (wid * plan.row_tiles + t0) * plan.e_tile_bytes
            ),
            count * plan.e_tile_bytes,
            region.unsafe_offset(plan.sh_per * plan.s_tile_bytes),
            0,
        )
    return (h_sh, h_span)


@inline(.always)
def ffn_layer_gemv_applies(
    num_cores: Int,
    num_total_experts: Int,
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Bool:
    """Whether the launch runs the fused decode kernel; the same budgets
    the two stand-alone ops check, over their union."""
    var total_tokens = num_tokens * top_k
    if num_tokens < 1 or total_tokens > FFN_GEMV_ARM_MAX_ROWS:
        return False
    if not ffn_gemv_arm_applies(
        num_cores, num_total_experts, total_tokens, hidden, moe_dim
    ):
        return False
    if not ffn_shared_gemv_applies(num_tokens, hidden, inter):
        return False
    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    var shared_tiles = ceildiv(2 * leg_s, _TILE_ROWS)
    var expert_tiles = min(num_total_experts, total_tokens) * ceildiv(
        2 * leg_e, _TILE_ROWS
    )
    # An early first round (`core0_skips_first_round`) gives a worker up to
    # `_NUM_COMPUTE_THREADS - 1` units more than an even deal would.
    if (
        ceildiv(
            shared_tiles + expert_tiles + _NUM_COMPUTE_THREADS - 1,
            num_cores * _NUM_COMPUTE_THREADS,
        )
        > _MAX_TILES_PER_WORKER
    ):
        return False
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    return (
        _phase1_vtcm_bytes(hidden, num_total_experts, FFN_GEMV_ARM_MAX_ROWS)
        <= budget
        and _phase2_vtcm_bytes(
            hidden, inter, moe_dim, num_total_experts, FFN_GEMV_ARM_MAX_ROWS
        )
        <= budget
    )


@inline(.always)
def _phase2_spans_launch_bytes(
    plan: _P2Plan,
    num_tokens: Int,
    total_tokens: Int,
    inter: Int,
    moe_dim: Int,
    num_total_experts: Int,
) -> Int:
    """Returns what `_layer_phase2_spans` allocates for a launch whose
    workers split it as `plan`."""
    var gu_s_row = align_up(
        2 * _round_up(inter, _TILE_ROWS) * 2, HVX_VECTOR_SIZE
    )
    var gu_e_row = align_up(
        2 * _round_up(moe_dim, _TILE_ROWS) * 2, HVX_VECTOR_SIZE
    )
    var act_s_row = align_up(
        ceildiv(inter, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    var act_e_row = align_up(
        ceildiv(moe_dim, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    var rows_bytes = align_up(total_tokens * 4, HVX_VECTOR_SIZE)
    return (
        align_up(
            _NUM_COMPUTE_THREADS * plan.sh_per * plan.s_tile_bytes,
            HVX_VECTOR_SIZE,
        )
        + align_up(
            _NUM_COMPUTE_THREADS * 2 * plan.span_len * plan.e_tile_bytes,
            HVX_VECTOR_SIZE,
        )
        + num_tokens * gu_s_row
        + HVX_VECTOR_SIZE
        + total_tokens * gu_e_row
        + HVX_VECTOR_SIZE
        + num_tokens * act_s_row
        + total_tokens * act_e_row
        + _NUM_COMPUTE_THREADS * _ACC_BYTES
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + 3 * rows_bytes
    )


@inline(.always)
def ffn_layer_spans_rows_fit(
    num_cores: Int,
    num_total_experts: Int,
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Bool:
    """Whether a multi-row launch's `_layer_phase2_spans`, with no early
    transfers in flight, fits the VTCM `ffn_layer_gemv_applies` budgets."""
    var total_tokens = num_tokens * top_k
    var plan = _p2_plan(
        num_cores * _NUM_COMPUTE_THREADS,
        0,
        total_tokens,
        hidden,
        inter,
        moe_dim,
    )
    return (
        _phase2_spans_launch_bytes(
            plan, num_tokens, total_tokens, inter, moe_dim, num_total_experts
        )
        <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    )


@inline(.always)
def ffn_layer_spans_applies(
    num_cores: Int,
    num_total_experts: Int,
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Bool:
    """Whether a one-row launch runs `_layer_phase2_spans` with `early_p1`
    and `early_p2`, on top of `ffn_layer_gemv_applies`.

    The route front, phase 1 and phase 2 must each end below
    `_p2_early_region`, the lowest of the regions the early transfers land
    in while they run, at this launch's rows and worker split.
    """
    var total_tokens = num_tokens * top_k
    var plan = _p2_plan(
        num_cores * _NUM_COMPUTE_THREADS,
        0,
        total_tokens,
        hidden,
        inter,
        moe_dim,
        group_experts=_p2_group_experts(num_tokens),
    )
    var floor = DRAGONFLY_VTCM_BYTES - _NUM_COMPUTE_THREADS * (
        _WIN_BYTES + _p2_early_thread_bytes(plan)
    )
    # Phase 1 is sized with the expert list, the larger of its two layouts.
    return (
        route_front_vtcm_bytes(hidden, num_total_experts, num_cores) <= floor
        and _phase1_vtcm_bytes(
            hidden, num_total_experts, num_tokens + total_tokens, True
        )
        <= floor
        and _phase2_spans_launch_bytes(
            plan, num_tokens, total_tokens, inter, moe_dim, num_total_experts
        )
        <= floor
    )


@always_inline
def _copy_vtcm_row(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
):
    """`dst[:n] = src[:n]` with vector loads and stores; one call per row
    costs less than the submit of a transfer."""
    var n_vec = n // _LANES
    for v in range(n_vec):
        dst.unsafe_store[width=_LANES](
            v * _LANES, src.unsafe_load[width=_LANES](v * _LANES)
        )
    for k in range(n_vec * _LANES, n):
        dst.unsafe_offset(k)[] = src.unsafe_offset(k)[]


@inline(.always)
def _p1_early_slot(thread_id: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """Where `phase1_issue_first` lands a thread's first window: the top of
    VTCM, above what the phases before phase 1 allocate."""
    var vtcm = VTCMAllocator()
    return vtcm.base.unsafe_offset(
        vtcm.size - (_NUM_COMPUTE_THREADS - thread_id) * _WIN_BYTES
    ).unsafe_origin_cast[MutUnsafeAnyOrigin]()


@always_inline
def _p1_first_unit(
    nsp_id: Int, thread_id: Int, num_cores: Int, core0_skips_first_round: Bool
) -> Int:
    """A worker's first phase 1 unit: units go cores-first, and with
    `core0_skips_first_round` the first round goes to cores 1 and up only
    (see `_phase1_tiles`)."""
    if not core0_skips_first_round:
        return nsp_id + num_cores * thread_id
    if nsp_id == 0:
        return (num_cores - 1) * _NUM_COMPUTE_THREADS + num_cores * thread_id
    return (nsp_id - 1) + (num_cores - 1) * thread_id


@inline(.always)
def phase1_issue_first[
    num_cores: Int
](W_sgu: DMAPointer[UInt8, _], hidden: Int, inter: Int) -> UInt32:
    """Issues this worker's first phase 1 window, a shared tile, into its
    slot at the top of VTCM, to pass to `gemma4_moe_route_ffn_body` as
    `p1_first` with `early_p1`; `INVALID_UDMA_HANDLE` on core 0 and for a
    worker whose first unit is not a shared tile. A shared tile's address
    needs no routing, so the window can stream in during the phases before
    the routing; core 0 runs the collective meanwhile and skips that round
    instead."""
    var thread_id = Int(npu_thread_idx())
    var nsp_id = Int(npu_core_idx())
    if thread_id >= _NUM_COMPUTE_THREADS or nsp_id == 0:
        return INVALID_UDMA_HANDLE
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var first_unit = _p1_first_unit(
        nsp_id, thread_id, effective_num_cores, True
    )
    if first_unit >= ceildiv(2 * _round_up(inter, _TILE_ROWS), _TILE_ROWS):
        return INVALID_UDMA_HANDLE
    var chunks_per_tile = ceildiv(hidden, _CHUNK_K)
    return _submit_window[_WIN_CHUNKS](
        thread_id,
        W_sgu.unsafe_offset(first_unit * chunks_per_tile * _CHUNK_BYTES),
        0,
        chunks_per_tile,
        _p1_early_slot(thread_id),
    )


comptime _P1_STAGE_ROW: Int = HVX_VECTOR_SIZE
"""Bytes of a staging row of `_phase1_tiles`'s deferred stores: one HVX vector,
the DMA's alignment."""


@always_inline
def _phase1_tiles[
    S: DMAPointerSource,
    //,
    w_s: Int = FFN_W_MXFP6,
    w_e: Int = FFN_W_MXFP6,
    split_gu: Bool = False,
    win_scale: Int = 1,
    list_rows: Bool = False,
    shared_vtcm: Bool = False,
](
    thread_id: Int,
    nsp_id: Int,
    effective_num_cores: Int,
    bufs: Pointer[UInt8, MutUnsafeAnyOrigin],
    a_vtcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    a_row_bytes: Int,
    acc_thread_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    esi_vtcm: Pointer[UInt32, MutUnsafeAnyOrigin],
    eid_vtcm: Pointer[Int32, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: DMAPointer[UInt8, S],
    W_egu: DMAPointer[UInt8, S],
    W_su: DMAPointer[UInt8, S],
    W_eu: DMAPointer[UInt8, S],
    num_total_experts: Int,
    hidden: Int,
    n_shared: Int,
    n_expert: Int,
    num_tokens: Int,
    active_wid: Pointer[Int32, MutUnsafeAnyOrigin],
    num_active: Int,
    first_handle: UInt32 = INVALID_UDMA_HANDLE,
    one_routed_row: Bool = False,
    first_in_slot: Bool = False,
    core0_skips_first_round: Bool = False,
    shared_vtcm_off: Int = 0,
    shared_vtcm_stride: Int = 0,
    stage: Int = 0,
    stage_rows: Int = 0,
    active_row0: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    active_rows: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    active_cost: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Phase 1's tile stream, once a core has staged the rows in `a_vtcm`
    (the token rows, then the routed rows in expert order) and the routing
    in `esi_vtcm`/`eid_vtcm`. A valid `first_handle` is the caller's
    transfer of this worker's first window, already in `bufs`, or in its
    `_p1_early_slot` with `first_in_slot`. A positive `num_active` says
    `active_wid` lists the active experts' weight indices in expert order,
    so units resolve without scanning the routing in `esi_vtcm`; each holds
    one routed row, or with `list_rows` `active_row0`/`active_rows` give its
    rows. With `one_routed_row` every routed slot is the same row, staged
    once after the token rows, and expert units read that one row.

    Units go to workers cores-first, a round of one unit per worker at a
    time. With `list_rows` the expert tiles are cut into runs of equal cost
    (`active_cost`), net of the worker's shared tile (`_p1_shared_tile_of`).
    With `core0_skips_first_round` the first round goes to cores 1 and up
    only: their first windows arrive early, while core 0 runs the
    collective, so core 0 takes a round fewer.

    `w_s` and `w_e` are the shared and expert grids' weight formats. With
    `split_gu` gate and up are two grids each, `W_sgu`/`W_egu` holding the
    gate rows and `W_su`/`W_eu` the up rows of the same tile geometry;
    otherwise `W_su`/`W_eu` are not read. `win_scale` scales the weight
    window (other grids only, not with `first_in_slot`). With `shared_vtcm`
    the shared gate|up tiles are resident (`moe_shared_prefetch_begin`). With
    `stage_rows` (the other grids only) a tile's output is packed into this
    thread's staging rows (two buffers of `stage_rows` rows at `stage`) and
    sent without waiting, the wait deferred to the buffer's next use and the
    end, so the store's DMA round trip is not on the window pipeline's path."""
    comptime assert win_scale >= 1, "win_scale is a window multiplier"
    # Gemma4's grids take the original code at every site below, verbatim
    # under `comptime if default_grid`, so their build is unchanged.
    comptime default_grid = (
        w_s == FFN_W_MXFP6 and w_e == FFN_W_MXFP6 and not split_gu
    )
    comptime CB_S = _w_chunk_bytes[w_s]
    comptime CB_E = _w_chunk_bytes[w_e]
    comptime WIN = (
        _w_win_chunks[w_s, w_e] if win_scale
        == 1 else _w_win_chunks_scaled[w_s, w_e, win_scale]
    )
    comptime WINB = _WIN_BYTES * win_scale
    comptime assert (
        not default_grid or win_scale == 1
    ), "win_scale needs a non-default grid"
    comptime assert not shared_vtcm or (
        not default_grid and not split_gu
    ), "shared_vtcm needs a non-default single-grid layout"
    comptime if shared_vtcm:
        debug_assert(
            not core0_skips_first_round,
            "shared slots are dealt cores-first from core 0",
        )
    var chunks_per_tile = ceildiv(hidden, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var wins_per_tile = ceildiv(chunks_per_tile, WIN)
    var shared_tiles = ceildiv(n_shared, _TILE_ROWS)
    var expert_tiles = ceildiv(n_expert, _TILE_ROWS)
    var e_expert_stride = expert_tiles * tile_bytes
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()
    var a_row_pairs = a_row_bytes // 4

    var num_active_tiles = num_active * expert_tiles
    if num_active == 0:
        for e in range(num_total_experts):
            if esi_vtcm.unsafe_offset(e + 1)[] > esi_vtcm.unsafe_offset(e)[]:
                num_active_tiles += expert_tiles
    var num_units = shared_tiles + num_active_tiles

    var unit_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    var worker = nsp_id + effective_num_cores * thread_id
    var weighted = False
    var e_lo = 0
    var e_hi = 0
    var has_shared = 0
    comptime if list_rows:
        weighted = (
            num_active > 0
            and num_tokens >= 2
            and not core0_skips_first_round
            and shared_tiles <= unit_stride
        )
        if weighted:
            # Each worker's expert run costs `share` less its shared tile.
            var sh_tile_cost = _p1_shared_tile_cost(num_tokens)
            var e_total = Int(active_cost.unsafe_offset(num_active)[]) * (
                expert_tiles
            )
            var share = ceildiv(
                shared_tiles * sh_tile_cost + e_total, unit_stride
            )
            var sh_cost = min(sh_tile_cost, share)
            var my_sh = _p1_shared_tile_of(
                worker, shared_tiles, effective_num_cores
            )
            has_shared = 1 if my_sh >= 0 else 0
            e_lo = _p1_expert_unit_at(
                active_cost,
                num_active,
                expert_tiles,
                worker * share
                - sh_cost
                * _p1_shared_before(worker, shared_tiles, effective_num_cores),
            )
            e_hi = num_active * expert_tiles
            if worker + 1 < unit_stride:
                e_hi = _p1_expert_unit_at(
                    active_cost,
                    num_active,
                    expert_tiles,
                    (worker + 1) * share
                    - sh_cost
                    * _p1_shared_before(
                        worker + 1, shared_tiles, effective_num_cores
                    ),
                )
    var lead = 0
    if core0_skips_first_round and nsp_id != 0:
        var lead_unit = _p1_first_unit(
            nsp_id, thread_id, effective_num_cores, True
        )
        lead = 1 if lead_unit < num_units else 0
    var rest_first = (
        (
            (effective_num_cores - 1)
            * _NUM_COMPUTE_THREADS if core0_skips_first_round else 0
        )
        + nsp_id
        + effective_num_cores * thread_id
    )
    var first_unit = _p1_first_unit(
        nsp_id, thread_id, effective_num_cores, core0_skips_first_round
    )
    var my_units = lead + (
        ceildiv(num_units - rest_first, unit_stride) if rest_first
        < num_units else 0
    )
    if weighted:
        my_units = has_shared + e_hi - e_lo
    if my_units == 0:
        return

    # Units are resolved up front in chunks of `_MAX_TILES_PER_WORKER`, so the
    # window pipeline stays flat. A shared unit is (expert -1, tile) over the
    # token rows; an expert unit is (weight index, tile) over its rows.
    var group_idx = 0
    var cumulative = shared_tiles
    var h_st0 = INVALID_UDMA_HANDLE
    var h_st1 = INVALID_UDMA_HANDLE
    var st_i = 0
    for chunk0 in range(0, my_units, _MAX_TILES_PER_WORKER):
        var n_chunk = min(_MAX_TILES_PER_WORKER, my_units - chunk0)
        var u_wid = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
        var u_tile = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
        var u_row0 = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
        var u_rows = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
        for i in range(n_chunk):
            var ig = chunk0 + i
            var unit = (
                first_unit if ig
                < lead else rest_first + (ig - lead) * unit_stride
            )
            if weighted:
                if ig < has_shared:
                    unit = _p1_shared_tile_of(
                        worker, shared_tiles, effective_num_cores
                    )
                else:
                    unit = shared_tiles + e_lo + ig - has_shared
            if unit < shared_tiles:
                u_wid[i] = -1
                u_tile[i] = Int32(unit)
                u_row0[i] = 0
                u_rows[i] = Int32(num_tokens)
                continue
            if num_active > 0:
                var k = (unit - shared_tiles) // expert_tiles
                u_wid[i] = active_wid.unsafe_offset(k)[]
                u_tile[i] = Int32(unit - shared_tiles - k * expert_tiles)
                comptime if list_rows:
                    u_row0[i] = (
                        Int32(num_tokens) + active_row0.unsafe_offset(k)[]
                    )
                    u_rows[i] = active_rows.unsafe_offset(k)[]
                else:
                    u_row0[i] = Int32(num_tokens + k)
                    u_rows[i] = 1
                continue
            while True:
                var M_e = Int(
                    esi_vtcm.unsafe_offset(group_idx + 1)[]
                    - esi_vtcm.unsafe_offset(group_idx)[]
                )
                var next_cumsum = cumulative + (expert_tiles if M_e > 0 else 0)
                if unit < next_cumsum:
                    break
                group_idx += 1
                cumulative = next_cumsum
            u_wid[i] = eid_vtcm.unsafe_offset(group_idx)[]
            u_tile[i] = Int32(unit - cumulative)
            u_row0[i] = Int32(
                num_tokens + Int(esi_vtcm.unsafe_offset(group_idx)[])
            )
            u_rows[i] = Int32(
                esi_vtcm.unsafe_offset(group_idx + 1)[]
                - esi_vtcm.unsafe_offset(group_idx)[]
            )

        @__allow_legacy_any_origin_fields
        def tile_addr(
            i: Int,
        ) {
            imm W_sgu,
            imm W_egu,
            imm u_wid,
            imm u_tile,
            imm e_expert_stride,
            imm tile_bytes,
        } -> DMAPointer[UInt8, S]:
            var wid = Int(u_wid[i])
            if wid < 0:
                return W_sgu.unsafe_offset(Int(u_tile[i]) * tile_bytes)
            return W_egu.unsafe_offset(wid * e_expert_stride).unsafe_offset(
                Int(u_tile[i]) * tile_bytes
            )

        @__allow_legacy_any_origin_fields
        def grid_submit(
            i: Int, w: Int, dst: Pointer[UInt8, MutUnsafeAnyOrigin]
        ) {
            imm thread_id,
            imm W_sgu,
            imm W_egu,
            imm W_su,
            imm W_eu,
            imm u_wid,
            imm u_tile,
            imm chunks_per_tile,
            imm shared_tiles,
            imm expert_tiles,
        } -> UInt32:
            """Window `w` of unit `i` for the other grids: the unit's format
            sets the tile stride, and with `split_gu` the second half of a
            unit's tiles lives in the up grid."""
            var wid = Int(u_wid[i])
            var tile = Int(u_tile[i])
            if wid < 0:
                comptime if shared_vtcm:
                    return INVALID_UDMA_HANDLE
                var src = W_sgu
                comptime if split_gu:
                    if tile >= shared_tiles // 2:
                        src = W_su
                        tile -= shared_tiles // 2
                return _w_submit_window[WIN, CB_S](
                    thread_id,
                    src.unsafe_offset(tile * chunks_per_tile * CB_S),
                    w,
                    chunks_per_tile,
                    dst,
                )
            var src = W_egu
            var tiles_per_grid = expert_tiles
            comptime if split_gu:
                tiles_per_grid = expert_tiles // 2
                if tile >= tiles_per_grid:
                    src = W_eu
                    tile -= tiles_per_grid
            return _w_submit_window[WIN, CB_E](
                thread_id,
                src.unsafe_offset(
                    (wid * tiles_per_grid + tile) * chunks_per_tile * CB_E
                ),
                w,
                chunks_per_tile,
                dst,
            )

        var total_wins = n_chunk * wins_per_tile
        var handle = first_handle if chunk0 == 0 else INVALID_UDMA_HANDLE
        if handle == INVALID_UDMA_HANDLE:
            comptime if default_grid:
                handle = _submit_window[_WIN_CHUNKS](
                    thread_id, tile_addr(0), 0, chunks_per_tile, bufs
                )
            else:
                handle = grid_submit(0, 0, bufs)
        for wi in range(total_wins):
            var ti = wi // wins_per_tile
            var w = wi - ti * wins_per_tile
            var cur = bufs.unsafe_offset((wi & 1) * WINB)
            comptime if shared_vtcm:
                if Int(u_wid[ti]) < 0:
                    cur = (
                        VTCMAllocator()
                        .base.unsafe_offset(
                            shared_vtcm_off
                            + (Int(u_tile[ti]) // effective_num_cores)
                            * shared_vtcm_stride
                            + w * WIN * CB_S
                        )
                        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
                    )
            if wi == 0 and chunk0 == 0 and first_in_slot:
                cur = _p1_early_slot(thread_id)
            var row0 = Int(u_row0[ti])
            var m_count = Int(u_rows[ti])

            var next_handle: UInt32 = 0
            if wi + 1 < total_wins:
                var ti_n = (wi + 1) // wins_per_tile
                comptime if default_grid:
                    next_handle = _submit_window[_WIN_CHUNKS](
                        thread_id,
                        tile_addr(ti_n),
                        (wi + 1) - ti_n * wins_per_tile,
                        chunks_per_tile,
                        bufs.unsafe_offset((1 - (wi & 1)) * WINB),
                    )
                else:
                    next_handle = grid_submit(
                        ti_n,
                        (wi + 1) - ti_n * wins_per_tile,
                        bufs.unsafe_offset((1 - (wi & 1)) * WINB),
                    )
            comptime if shared_vtcm:
                # A resident shared window has no transfer to wait on.
                if handle != INVALID_UDMA_HANDLE:
                    _ = DMAOps.wait(handle)
            else:
                _ = DMAOps.wait(handle)
            handle = next_handle

            if w == 0:
                for m in range(m_count):
                    acc_thread_base.unsafe_offset(
                        m * _ACC_BYTES
                    ).unsafe_bitcast[Float32]().unsafe_store[width=_LANES](
                        0, SIMD[.float32, _LANES](0)
                    )
            var nch = _window_chunks[WIN](w, chunks_per_tile)
            var one_row = one_routed_row and Int(u_wid[ti]) >= 0
            comptime if default_grid:
                for m in range(m_count):
                    var a_row = num_tokens if one_row else row0 + m
                    _gemv_accumulate(
                        acc_thread_base.unsafe_offset(
                            m * _ACC_BYTES
                        ).unsafe_bitcast[Float32](),
                        cur,
                        a_pairs.unsafe_offset(
                            a_row * a_row_pairs
                        ).unsafe_offset(w * _WIN_CHUNKS * (_CHUNK_K // 2)),
                        nch,
                    )
            else:
                # With `one_row` every row reads the one staged routed row.
                var a_first = a_pairs.unsafe_offset(
                    (num_tokens if one_row else row0) * a_row_pairs
                ).unsafe_offset(w * WIN * (_CHUNK_K // 2))
                var row_step = 0 if one_row else a_row_pairs
                if Int(u_wid[ti]) < 0:
                    _w_accumulate_rows[w_s](
                        acc_thread_base, cur, a_first, row_step, m_count, nch
                    )
                else:
                    _w_accumulate_rows[w_e](
                        acc_thread_base, cur, a_first, row_step, m_count, nch
                    )

            if w + 1 == wins_per_tile:
                var col0 = Int(u_tile[ti]) * _TILE_ROWS
                var shared = Int(u_wid[ti]) < 0
                var N = n_shared if shared else n_expert
                comptime if default_grid:
                    for m in range(m_count):
                        var acc_slot = acc_thread_base.unsafe_offset(
                            m * _ACC_BYTES
                        ).unsafe_bitcast[Float32]()
                        var halves = acc_slot.unsafe_load[width=_LANES](
                            0
                        ).split()
                        var rows_v = rebind[SIMD[.float32, _HALF_LANES]](
                            halves[0]
                        ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                        var c_row: Pointer[Float16, MutUnsafeAnyOrigin]
                        if shared:
                            c_row = gu_s.unsafe_offset(m * N + col0)
                        else:
                            c_row = gu_e.unsafe_offset(
                                (row0 - num_tokens + m) * N
                            ).unsafe_offset(col0)
                        if col0 + _TILE_ROWS <= N:
                            c_row.unsafe_store[width=_HALF_LANES](
                                0, rows_v.cast[.float16]()
                            )
                        else:
                            for r in range(N - col0):
                                c_row.unsafe_offset(r)[] = rows_v[r].cast[
                                    .float16
                                ]()
                else:
                    var dst = gu_s.unsafe_offset(
                        col0
                    ) if shared else gu_e.unsafe_offset(
                        (row0 - num_tokens) * N + col0
                    )
                    if stage_rows > 0:
                        var sbuf = Pointer[UInt8, MutUnsafeAnyOrigin](
                            unsafe_from_address=stage
                            + st_i * stage_rows * _P1_STAGE_ROW
                        )
                        if st_i == 0:
                            if h_st0 != INVALID_UDMA_HANDLE:
                                _ = DMAOps.wait(h_st0)
                        elif h_st1 != INVALID_UDMA_HANDLE:
                            _ = DMAOps.wait(h_st1)
                        _pack_tile_rows(
                            acc_thread_base, sbuf, m_count, _P1_STAGE_ROW, 0
                        )
                        var h = _submit_stage_store(
                            thread_id,
                            dst,
                            sbuf,
                            m_count,
                            _P1_STAGE_ROW,
                            N,
                            min(N - col0, _TILE_ROWS),
                        )
                        if st_i == 0:
                            h_st0 = h
                        else:
                            h_st1 = h
                        st_i = 1 - st_i
                    else:
                        _store_tile_rows(
                            thread_id,
                            dst,
                            acc_thread_base,
                            m_count,
                            N,
                            N - col0,
                        )
    comptime if not default_grid:
        if h_st0 != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(h_st0)
        if h_st1 != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(h_st1)


@inline(.never)
def _layer_phase1[
    S: DMAPointerSource,
    //,
    num_cores: Int,
    w_s: Int = FFN_W_MXFP6,
    w_e: Int = FFN_W_MXFP6,
    split_gu: Bool = False,
    vtcm_tables: Bool = False,
    x_routed_at_t1: Bool = False,
    win_scale: Int = 1,
    list_rows: Bool = False,
    routed_from_x: Bool = False,
    stage_first: Bool = False,
    shared_vtcm: Bool = False,
](
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: DMAPointer[UInt8, S],
    W_egu: DMAPointer[UInt8, S],
    W_su: DMAPointer[UInt8, S],
    W_eu: DMAPointer[UInt8, S],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    n_shared: Int,
    n_expert: Int,
    num_tokens: Int,
    total_tokens: Int,
    x_restore: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    top_k: Int = 1,
    shared_vtcm_off: Int = 0,
    shared_vtcm_stride: Int = 0,
):
    """Phase 1: shared and active-expert gate|up tiles over one worker space.
    `vtcm_tables`: routing tables already in VTCM. `x_routed_at_t1`: the routed
    row is the token row at one token. With `stage_first` (the other grids
    only) thread 0 queues its first window behind the staging transfers
    instead of ahead of them, and the last thread stages `A`, which needs no
    routing, on its own engine: a thread's transfers land in order, and a
    window takes far longer than the staging. `win_scale`, `list_rows` and
    `shared_vtcm*` are `_phase1_tiles`'s. With `routed_from_x` (needs
    `vtcm_tables`) routed row `x_restore[i]` is copied from token row
    `i // top_k` in VTCM."""
    comptime assert not (
        list_rows and stage_first
    ), "stage_first's first window assumes the round-robin deal"
    comptime assert not (
        shared_vtcm and stage_first
    ), "stage_first fetches a shared first window from DDR"
    comptime assert (
        not routed_from_x or vtcm_tables
    ), "routed_from_x reads the routing's VTCM tables"
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var chunks_per_tile = ceildiv(hidden, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var wins_per_tile = ceildiv(chunks_per_tile, _WIN_CHUNKS)
    var shared_tiles = ceildiv(n_shared, _TILE_ROWS)
    var expert_tiles = ceildiv(n_expert, _TILE_ROWS)
    var e_expert_stride = expert_tiles * tile_bytes
    var rows = num_tokens + total_tokens

    var vtcm = VTCMAllocator()
    comptime ring_bytes = 2 * _WIN_BYTES * win_scale
    comptime P1_WIN = (
        _w_win_chunks[w_s, w_e] if win_scale
        == 1 else _w_win_chunks_scaled[w_s, w_e, win_scale]
    )
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * ring_bytes)
    var bufs = win_ring.unsafe_offset(thread_id * ring_bytes)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(rows * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * rows * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(thread_id * rows * _ACC_BYTES)
    var esi_vtcm = expert_start_indices
    var eid_vtcm = expert_ids
    comptime if not vtcm_tables:
        var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        var meta = vtcm.alloc(esi_bytes + align_up(num_total_experts * 4, 128))
        esi_vtcm = meta.unsafe_bitcast[UInt32]()
        eid_vtcm = meta.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()

    # Outside Gemma's grid the active experts are listed by a vector scan
    # (word 0 is their count): the tile stream then resolves its units from
    # the list instead of walking `esi_vtcm` one expert at a time.
    comptime listed = not (
        w_s == FFN_W_MXFP6 and w_e == FFN_W_MXFP6 and not split_gu
    )
    var act_list = vtcm.alloc(
        align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE) if listed else 0
    ).unsafe_bitcast[Int32]()
    comptime with_rows = listed and list_rows
    var rows_bytes = align_up(
        (num_total_experts + 1) * 4, HVX_VECTOR_SIZE
    ) if with_rows else 0
    var act_row0 = vtcm.alloc(rows_bytes).unsafe_bitcast[Int32]()
    var act_rows = vtcm.alloc(rows_bytes).unsafe_bitcast[Int32]()
    var act_cost = vtcm.alloc(rows_bytes).unsafe_bitcast[Int32]()
    # The other grids defer their tile stores (`_phase1_tiles`).
    var stage_bytes = 2 * rows * _P1_STAGE_ROW if listed else 0
    var stage_all = vtcm.alloc(_NUM_COMPUTE_THREADS * stage_bytes)
    var stage_thread = stage_all.unsafe_offset(thread_id * stage_bytes)

    var first_handle = INVALID_UDMA_HANDLE
    var one_row = False
    comptime if stage_first:
        comptime assert listed, "stage_first needs the other grids"
        comptime if x_routed_at_t1:
            one_row = num_tokens == 1
        var first_unit = nsp_id + effective_num_cores * thread_id

        @always_inline
        @__allow_legacy_any_origin_fields
        def submit_first_window() {
            imm thread_id,
            imm first_unit,
            imm shared_tiles,
            imm W_sgu,
            imm W_su,
            imm chunks_per_tile,
            imm bufs,
        } -> UInt32:
            var src = W_sgu
            var tile = first_unit
            comptime if split_gu:
                if tile >= shared_tiles // 2:
                    src = W_su
                    tile -= shared_tiles // 2
            return _w_submit_window[P1_WIN, _w_chunk_bytes[w_s]](
                thread_id,
                src.unsafe_offset(tile * chunks_per_tile * _w_chunk_bytes[w_s]),
                0,
                chunks_per_tile,
                bufs,
            )

        if first_unit < shared_tiles and thread_id != 0:
            first_handle = submit_first_window()
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var a_row_elems = a_row_bytes // 2
        if thread_id == 0:
            var h_esi = INVALID_UDMA_HANDLE
            var h_eid = INVALID_UDMA_HANDLE
            comptime if not vtcm_tables:
                h_esi = DMAOps.submit_linear(
                    UInt32(0),
                    expert_start_indices.unsafe_bitcast[UInt8](),
                    UInt32((num_total_experts + 1) * 4),
                    esi_vtcm.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                h_eid = DMAOps.submit_linear(
                    UInt32(0),
                    expert_ids.unsafe_bitcast[UInt8](),
                    UInt32(num_total_experts * 4),
                    eid_vtcm.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
            var h_x = DMAOps.submit_2d_unsafe(
                UInt32(0),
                X.unsafe_bitcast[UInt8](),
                a_vtcm,
                UInt32(num_tokens),
                UInt32(hidden * 2),
                UInt32(a_row_bytes),
                UInt32(hidden * 2),
                True,
                0,
            )
            if first_unit < shared_tiles:
                first_handle = submit_first_window()
            comptime if not vtcm_tables:
                _ = DMAOps.wait(h_esi)
                _ = DMAOps.wait(h_eid)
            _ = DMAOps.wait(h_x)
            for m in range(num_tokens):
                for k in range(hidden, k_padded):
                    a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
            act_list[] = Int32(
                _scan_active_experts[False](
                    esi_vtcm,
                    eid_vtcm,
                    num_total_experts,
                    act_list.unsafe_offset(1),
                    act_list,
                    act_list,
                )
            )
        elif thread_id == _NUM_COMPUTE_THREADS - 1 and (
            one_row or not routed_from_x
        ):
            var h_a: UInt32
            if one_row:
                h_a = DMAOps.submit_linear(
                    UInt32(thread_id),
                    X.unsafe_bitcast[UInt8](),
                    UInt32(hidden * 2),
                    a_vtcm.unsafe_offset(a_row_bytes),
                    True,
                    0,
                )
            else:
                h_a = DMAOps.submit_2d_unsafe(
                    UInt32(thread_id),
                    A.unsafe_bitcast[UInt8](),
                    a_vtcm.unsafe_offset(num_tokens * a_row_bytes),
                    UInt32(total_tokens),
                    UInt32(hidden * 2),
                    UInt32(a_row_bytes),
                    UInt32(hidden * 2),
                    True,
                    0,
                )
            _ = DMAOps.wait(h_a)
            for m in range(num_tokens, 2 if one_row else rows):
                for k in range(hidden, k_padded):
                    a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
    else:
        # A worker whose first unit is a shared tile knows its first
        # window's address without the routing: it starts that transfer
        # ahead of the staging below (`_phase1_tiles` takes it as
        # `first_handle`), so the first window does not wait for the routing
        # to arrive.
        comptime if listed:
            var first_unit = nsp_id + effective_num_cores * thread_id
            var tile = first_unit if first_unit < shared_tiles else -1
            comptime if list_rows:
                # `_phase1_tiles`'s cost-balanced deal: its own shared tile.
                if (
                    num_tokens >= 2
                    and shared_tiles
                    <= effective_num_cores * _NUM_COMPUTE_THREADS
                ):
                    tile = _p1_shared_tile_of(
                        first_unit, shared_tiles, effective_num_cores
                    )
            # A resident shared tile needs no window.
            if tile >= 0 and not shared_vtcm:
                var src = W_sgu
                comptime if split_gu:
                    if tile >= shared_tiles // 2:
                        src = W_su
                        tile -= shared_tiles // 2
                first_handle = _w_submit_window[P1_WIN, _w_chunk_bytes[w_s]](
                    thread_id,
                    src.unsafe_offset(
                        tile * chunks_per_tile * _w_chunk_bytes[w_s]
                    ),
                    0,
                    chunks_per_tile,
                    bufs,
                )

        comptime if x_routed_at_t1:
            one_row = num_tokens == 1

        if thread_id == 0:
            var h_esi = INVALID_UDMA_HANDLE
            var h_eid = INVALID_UDMA_HANDLE
            comptime if not vtcm_tables:
                h_esi = DMAOps.submit_linear(
                    UInt32(0),
                    expert_start_indices.unsafe_bitcast[UInt8](),
                    UInt32((num_total_experts + 1) * 4),
                    esi_vtcm.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                h_eid = DMAOps.submit_linear(
                    UInt32(0),
                    expert_ids.unsafe_bitcast[UInt8](),
                    UInt32(num_total_experts * 4),
                    eid_vtcm.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
            var h_x = DMAOps.submit_2d_unsafe(
                UInt32(0),
                X.unsafe_bitcast[UInt8](),
                a_vtcm,
                UInt32(num_tokens),
                UInt32(hidden * 2),
                UInt32(a_row_bytes),
                UInt32(hidden * 2),
                True,
                0,
            )
            var h_a = INVALID_UDMA_HANDLE
            if one_row:
                h_a = DMAOps.submit_linear(
                    UInt32(0),
                    X.unsafe_bitcast[UInt8](),
                    UInt32(hidden * 2),
                    a_vtcm.unsafe_offset(a_row_bytes),
                    True,
                    0,
                )
            elif not routed_from_x:
                h_a = DMAOps.submit_2d_unsafe(
                    UInt32(0),
                    A.unsafe_bitcast[UInt8](),
                    a_vtcm.unsafe_offset(num_tokens * a_row_bytes),
                    UInt32(total_tokens),
                    UInt32(hidden * 2),
                    UInt32(a_row_bytes),
                    UInt32(hidden * 2),
                    True,
                    0,
                )
            comptime if not vtcm_tables:
                _ = DMAOps.wait(h_esi)
                _ = DMAOps.wait(h_eid)
            _ = DMAOps.wait(h_x)
            comptime if routed_from_x:
                if h_a != INVALID_UDMA_HANDLE:
                    _ = DMAOps.wait(h_a)
            else:
                _ = DMAOps.wait(h_a)
            var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
            var a_row_elems = a_row_bytes // 2
            # With `routed_from_x` the routed rows copy the padded token rows.
            var pad_rows = num_tokens if routed_from_x else rows
            for m in range(2 if one_row else pad_rows):
                for k in range(hidden, k_padded):
                    a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
            comptime if listed:
                act_list[] = Int32(
                    _scan_active_experts[with_rows](
                        esi_vtcm,
                        eid_vtcm,
                        num_total_experts,
                        act_list.unsafe_offset(1),
                        act_row0 if with_rows else act_list,
                        act_rows if with_rows else act_list,
                    )
                )
                comptime if with_rows:
                    _p1_cost_prefix(act_rows, act_cost, Int(act_list[]))
    sync_hvx_threads(UInt32(thread_id))
    comptime if routed_from_x:
        if not one_row:
            var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
            var a_row_elems = a_row_bytes // 2
            for i in range(thread_id, total_tokens, _NUM_COMPUTE_THREADS):
                _copy_vtcm_row(
                    a_f16.unsafe_offset(
                        (num_tokens + Int(x_restore.unsafe_offset(i)[]))
                        * a_row_elems
                    ),
                    a_f16.unsafe_offset((i // top_k) * a_row_elems),
                    k_padded,
                )
            sync_hvx_threads(UInt32(thread_id))
    var listed_active = 0
    comptime if listed:
        # Without `list_rows` a listed unit assumes every active expert holds
        # one routed row (one token, distinct experts).
        comptime if with_rows:
            listed_active = Int(act_list[])
        else:
            if Int(act_list[]) == total_tokens:
                listed_active = total_tokens
    _phase1_tiles[w_s, w_e, split_gu, win_scale, with_rows, shared_vtcm](
        thread_id,
        nsp_id,
        effective_num_cores,
        bufs,
        a_vtcm,
        a_row_bytes,
        acc_thread_base,
        esi_vtcm,
        eid_vtcm,
        gu_s,
        gu_e,
        W_sgu,
        W_egu,
        W_su,
        W_eu,
        num_total_experts,
        hidden,
        n_shared,
        n_expert,
        num_tokens,
        act_list.unsafe_offset(1),
        listed_active,
        first_handle,
        one_routed_row=one_row,
        shared_vtcm_off=shared_vtcm_off,
        shared_vtcm_stride=shared_vtcm_stride,
        stage=Int(stage_thread),
        stage_rows=rows if listed else 0,
        active_row0=act_row0,
        active_rows=act_rows,
        active_cost=act_cost,
    )


@inline(.never)
def _layer_phase1_routed[
    S: DMAPointerSource,
    //,
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    write_expert_in: Bool = True,
    early: Bool = False,
    early_p2: Bool = False,
](
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: DMAPointer[UInt8, S],
    W_egu: DMAPointer[UInt8, S],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    n_shared: Int,
    n_expert: Int,
    W_sdn: DMAPointer[UInt8, _],
    W_edn: DMAPointer[UInt8, _],
    inter: Int,
    moe_dim: Int,
    early_first: UInt32 = INVALID_UDMA_HANDLE,
) -> Tuple[UInt32, UInt32]:
    """Phase 1 for one row with the routing folded in.

    The route op's top-k, counting sort and gather each run as their own
    phase behind a barrier, mostly on one thread, and phase 1 then reloads
    their tables. With one row every core instead routes the row itself
    from the router scores, with the same arithmetic, while its other
    threads stage the complete token row and `expert_x`, the complete row
    every routed slot reads, once per NSP; neither input is tiled. Core 0
    also writes the routing outputs and, with `write_expert_in`, the routed
    rows as `expert_in`. With `early` the units are dealt as
    `phase1_issue_first` assumed, and a valid `early_first` is this worker's
    first window, already issued by it.
    With `early_p2` each worker issues its phase 2 transfers once its tiles
    are done (`_phase2_issue_early`) and returns their handles; otherwise
    both are `INVALID_UDMA_HANDLE`. HVX threads only.
    """
    comptime assert _NUM_COMPUTE_THREADS >= 4, "staging takes four threads"
    comptime width = simd_width_of[
        DType.float16, target=default_qaic_accelerator()
    ]()
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return (INVALID_UDMA_HANDLE, INVALID_UDMA_HANDLE)
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var chunks_per_tile = ceildiv(hidden, _CHUNK_K)
    var k_padded = chunks_per_tile * _CHUNK_K
    # The token row, then the one routed row every slot uses.
    var rows = 2

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(rows * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * rows * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(thread_id * rows * _ACC_BYTES)
    comptime e_bytes = align_up(E * 4, HVX_VECTOR_SIZE)
    comptime row_e = align_up(E * 2, HVX_VECTOR_SIZE)
    comptime k_bytes = align_up(TOP_K * 4, HVX_VECTOR_SIZE)
    var meta = vtcm.alloc(
        align_up((E + 1) * 4, HVX_VECTOR_SIZE) + 2 * e_bytes + 3 * row_e
    )
    var esi_vtcm = meta.unsafe_bitcast[UInt32]()
    var eid_vtcm = meta.unsafe_offset(
        align_up((E + 1) * 4, HVX_VECTOR_SIZE)
    ).unsafe_bitcast[Int32]()
    var cursor = eid_vtcm.unsafe_offset(e_bytes // 4).unsafe_bitcast[UInt32]()
    var sc_vtcm = cursor.unsafe_offset(e_bytes // 4).unsafe_bitcast[Float16]()
    var probs = sc_vtcm.unsafe_offset(row_e // 2)
    var pes = probs.unsafe_offset(row_e // 2)
    var small = vtcm.alloc(6 * k_bytes)
    var vals = small.unsafe_bitcast[Float16]()
    var idx = small.unsafe_offset(k_bytes).unsafe_bitcast[Int32]()
    var restore = small.unsafe_offset(2 * k_bytes).unsafe_bitcast[UInt32]()
    var teo = small.unsafe_offset(3 * k_bytes).unsafe_bitcast[UInt32]()
    var usage = small.unsafe_offset(4 * k_bytes).unsafe_bitcast[UInt32]()
    var active_wid = small.unsafe_offset(5 * k_bytes).unsafe_bitcast[Int32]()

    # A worker whose first unit is a shared tile (`_phase1_tiles` deals
    # units cores-first, shared tiles first) can start that window now:
    # its address needs no routing.
    comptime if not early:
        debug_assert(
            early_first == INVALID_UDMA_HANDLE,
            "an early first window needs the early deal",
        )
    var first_unit = _p1_first_unit(
        nsp_id, thread_id, effective_num_cores, early
    )
    var first_handle = early_first
    if early_first == INVALID_UDMA_HANDLE and first_unit < ceildiv(
        n_shared, _TILE_ROWS
    ):
        first_handle = _submit_window[_WIN_CHUNKS](
            thread_id,
            W_sgu.unsafe_offset(first_unit * chunks_per_tile * _CHUNK_BYTES),
            0,
            chunks_per_tile,
            bufs,
        )

    var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
    var a_row_elems = a_row_bytes // 2
    if thread_id == 0:
        _copy_vtcm_row(sc_vtcm, scores, E)
        _copy_vtcm_row(pes, per_expert_scale, E)
        _route_softmax_row[E](probs, sc_vtcm, 1)
        _topk_row[DType.float16, width](probs, vals, idx, E, TOP_K)
        var total = _route_topk_sum[TOP_K](vals)
        var w = StaticTuple[Float16, TOP_K]()
        comptime for k in range(TOP_K):
            w[k] = (vals.unsafe_offset(k)[] / total) * pes.unsafe_offset(
                Int(idx.unsafe_offset(k)[])
            )[]
        _counting_sort_distinct[TOP_K](
            teo, esi_vtcm, restore, eid_vtcm, usage, cursor, idx, E
        )
        # The k-th routed row in expert order is slot `teo[k]`'s.
        comptime for k in range(TOP_K):
            active_wid.unsafe_offset(k)[] = eid_vtcm.unsafe_offset(
                Int(idx.unsafe_offset(Int(teo.unsafe_offset(k)[]))[])
            )[]
        if nsp_id == 0:
            expert_usage_stats[] = usage[]
            expert_usage_stats.unsafe_offset(1)[] = usage.unsafe_offset(1)[]
            comptime for k in range(TOP_K):
                router_idx.unsafe_offset(k)[] = idx.unsafe_offset(k)[]
                router_weight.unsafe_offset(k)[] = w[k]
                restore_token_order.unsafe_offset(k)[] = restore.unsafe_offset(
                    k
                )[]
                token_expert_order.unsafe_offset(k)[] = teo.unsafe_offset(k)[]
            _copy_vtcm_row(
                expert_start_indices.unsafe_bitcast[Float16](),
                esi_vtcm.unsafe_bitcast[Float16](),
                (E + 1) * 2,
            )
            _copy_vtcm_row(
                expert_ids.unsafe_bitcast[Float16](),
                eid_vtcm.unsafe_bitcast[Float16](),
                E * 2,
            )
    elif thread_id == 1:
        _copy_vtcm_row(a_f16, X, hidden)
        for k in range(hidden, k_padded):
            a_f16.unsafe_offset(k)[] = 0
    elif thread_id == 2:
        var dst = a_f16.unsafe_offset(a_row_elems)
        _copy_vtcm_row(dst, expert_x, hidden)
        for k in range(hidden, k_padded):
            dst.unsafe_offset(k)[] = 0
    else:
        # Core 0 writes the routed rows, `TOP_K` copies of `expert_x`, out
        # as `expert_in`.
        comptime if write_expert_in:
            if nsp_id == 0:
                for r in range(thread_id - 3, TOP_K, _NUM_COMPUTE_THREADS - 3):
                    _copy_vtcm_row(
                        expert_in.unsafe_offset(r * hidden), expert_x, hidden
                    )
    sync_hvx_threads(UInt32(thread_id))
    # Distinct experts, one row each, unless a NaN row repeated one.
    var num_active = (
        TOP_K if Int(usage[]) == 1
        and Int(usage.unsafe_offset(1)[]) == TOP_K else 0
    )
    _phase1_tiles(
        thread_id,
        nsp_id,
        effective_num_cores,
        bufs,
        a_vtcm,
        a_row_bytes,
        acc_thread_base,
        esi_vtcm,
        eid_vtcm,
        gu_s,
        gu_e,
        W_sgu,
        W_egu,
        W_sgu,
        W_egu,
        E,
        hidden,
        n_shared,
        n_expert,
        1,
        active_wid,
        num_active,
        first_handle,
        one_routed_row=True,
        first_in_slot=early_first != INVALID_UDMA_HANDLE,
        core0_skips_first_round=early,
    )
    comptime if early_p2:
        return _phase2_issue_early[num_cores](
            W_sdn,
            W_edn,
            idx,
            eid_vtcm,
            hidden,
            inter,
            moe_dim,
            1,
            TOP_K,
        )
    return (INVALID_UDMA_HANDLE, INVALID_UDMA_HANDLE)


@inline(.never)
def _layer_phase2[
    S: DMAPointerSource,
    //,
    num_cores: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    w_s: Int = FFN_W_MXFP6,
    w_e: Int = FFN_W_MXFP6,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sdn: DMAPointer[UInt8, S],
    W_edn: DMAPointer[UInt8, S],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
    total_tokens: Int,
):
    """Phase 2: both activations, then the shared down tiles (a row loop
    over every token) and the (token, tile) expert units with the combine
    folded in, over one worker space. `w_s` and `w_e` are the shared and
    expert down grids' weight formats. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    var s_chunks = ceildiv(inter, _CHUNK_K)
    var e_chunks = ceildiv(moe_dim, _CHUNK_K)
    var s_tile_bytes = s_chunks * _w_chunk_bytes[w_s]
    var e_tile_bytes = e_chunks * _w_chunk_bytes[w_e]
    var s_k_padded = s_chunks * _CHUNK_K
    var e_k_padded = e_chunks * _CHUNK_K
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    var e_expert_stride = row_tiles * e_tile_bytes
    var out_stride = 2 * hidden
    comptime if w_s == FFN_W_MXFP6 and w_e == FFN_W_MXFP6:
        debug_assert(
            s_chunks <= _WIN_CHUNKS and e_chunks <= _WIN_CHUNKS,
            "ffn layer gemv: a down tile must fit one weight window",
        )
    else:
        debug_assert(
            s_tile_bytes <= _WIN_BYTES and e_tile_bytes <= _WIN_BYTES,
            "ffn layer gemv: a down tile must fit one weight window",
        )

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var gu_s_row = align_up(2 * leg_s * 2, HVX_VECTOR_SIZE)
    var gu_e_row = align_up(2 * leg_e * 2, HVX_VECTOR_SIZE)
    var gu_s_vtcm = vtcm.alloc(num_tokens * gu_s_row + HVX_VECTOR_SIZE)
    var gu_e_vtcm = vtcm.alloc(total_tokens * gu_e_row + HVX_VECTOR_SIZE)
    var act_s_row = align_up(s_k_padded * 2, HVX_VECTOR_SIZE)
    var act_e_row = align_up(e_k_padded * 2, HVX_VECTOR_SIZE)
    var act_s_vtcm = vtcm.alloc(num_tokens * act_s_row)
    var act_e_vtcm = vtcm.alloc(total_tokens * act_e_row)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(
        thread_id * _ACC_BYTES
    ).unsafe_bitcast[Float32]()
    var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
    var eid_bytes = align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
    var rows_bytes = align_up(total_tokens * 4, HVX_VECTOR_SIZE)
    var w_bytes = align_up(total_tokens * 2, HVX_VECTOR_SIZE)
    var meta = vtcm.alloc(esi_bytes + eid_bytes + 3 * rows_bytes + w_bytes)
    var esi_vtcm = meta.unsafe_bitcast[UInt32]()
    var eid_vtcm = meta.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()
    var restore_vtcm = meta.unsafe_offset(esi_bytes + eid_bytes).unsafe_bitcast[
        UInt32
    ]()
    var row_wid = meta.unsafe_offset(
        esi_bytes + eid_bytes + rows_bytes
    ).unsafe_bitcast[Int32]()
    var slot_wid = meta.unsafe_offset(
        esi_bytes + eid_bytes + 2 * rows_bytes
    ).unsafe_bitcast[Int32]()
    var w_vtcm = meta.unsafe_offset(
        esi_bytes + eid_bytes + 3 * rows_bytes
    ).unsafe_bitcast[Float16]()

    if thread_id == 0:
        var h_esi = DMAOps.submit_linear(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            UInt32((num_total_experts + 1) * 4),
            meta,
            True,
            0,
        )
        var h_eid = DMAOps.submit_linear(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            UInt32(num_total_experts * 4),
            meta.unsafe_offset(esi_bytes),
            True,
            0,
        )
        var h_restore = DMAOps.submit_linear(
            UInt32(0),
            restore_token_order.unsafe_bitcast[UInt8](),
            UInt32(total_tokens * 4),
            meta.unsafe_offset(esi_bytes + eid_bytes),
            True,
            0,
        )
        var h_w = DMAOps.submit_linear(
            UInt32(0),
            router_weight.unsafe_bitcast[UInt8](),
            UInt32(total_tokens * 2),
            meta.unsafe_offset(esi_bytes + eid_bytes + 3 * rows_bytes),
            True,
            0,
        )
        var h_gs = DMAOps.submit_2d_unsafe(
            UInt32(0),
            gu_s.unsafe_bitcast[UInt8](),
            gu_s_vtcm,
            UInt32(num_tokens),
            UInt32(2 * leg_s * 2),
            UInt32(gu_s_row),
            UInt32(2 * leg_s * 2),
            True,
            0,
        )
        var h_ge = DMAOps.submit_2d_unsafe(
            UInt32(0),
            gu_e.unsafe_bitcast[UInt8](),
            gu_e_vtcm,
            UInt32(total_tokens),
            UInt32(2 * leg_e * 2),
            UInt32(gu_e_row),
            UInt32(2 * leg_e * 2),
            True,
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
        _ = DMAOps.wait(h_restore)
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_gs)
        _ = DMAOps.wait(h_ge)

        for e in range(num_total_experts):
            var wid = max(Int(eid_vtcm.unsafe_offset(e)[]), 0)
            for r in range(
                Int(esi_vtcm.unsafe_offset(e)[]),
                Int(esi_vtcm.unsafe_offset(e + 1)[]),
            ):
                row_wid.unsafe_offset(r)[] = Int32(wid)
        for s in range(total_tokens):
            slot_wid.unsafe_offset(s)[] = row_wid.unsafe_offset(
                Int(restore_vtcm.unsafe_offset(s)[])
            )[]

        var gs_f16 = gu_s_vtcm.unsafe_bitcast[Float16]()
        var as_f16 = act_s_vtcm.unsafe_bitcast[Float16]()
        for m in range(num_tokens):
            _gemv_arm_act_row[gelu_scale_s, act_s](
                as_f16.unsafe_offset(m * (act_s_row // 2)),
                gs_f16.unsafe_offset(m * (gu_s_row // 2)),
                inter,
                leg_s,
                s_k_padded,
            )
        var ge_f16 = gu_e_vtcm.unsafe_bitcast[Float16]()
        var ae_f16 = act_e_vtcm.unsafe_bitcast[Float16]()
        for r in range(total_tokens):
            _gemv_arm_act_row[gelu_scale_e, act_e](
                ae_f16.unsafe_offset(r * (act_e_row // 2)),
                ge_f16.unsafe_offset(r * (gu_e_row // 2)),
                moe_dim,
                leg_e,
                e_k_padded,
            )
    sync_hvx_threads(UInt32(thread_id))
    var act_s_pairs = act_s_vtcm.unsafe_bitcast[Int32]()
    var act_e_pairs = act_e_vtcm.unsafe_bitcast[Int32]()
    var act_s_row_pairs = act_s_row // 4
    var act_e_row_pairs = act_e_row // 4

    # Unit space: the shared down tiles first (one weight read, a row loop
    # over every token), then (token, tile) expert units of TOP_K reads.
    var num_units = row_tiles + num_tokens * row_tiles
    var first_unit = nsp_id + effective_num_cores * thread_id
    var unit_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_unit >= num_units:
        return
    var my_units = ceildiv(num_units - first_unit, unit_stride)

    # Flat step space: a shared unit is one step, an expert unit TOP_K.
    def unit_of(i: Int) {imm first_unit, imm unit_stride} -> Int:
        return first_unit + i * unit_stride

    var total_steps = 0
    for i in range(my_units):
        total_steps += 1 if unit_of(i) < row_tiles else TOP_K

    @__allow_legacy_any_origin_fields
    def step_addr(
        i: Int,
        k: Int,
    ) {
        imm W_sdn,
        imm W_edn,
        imm first_unit,
        imm unit_stride,
        imm row_tiles,
        imm slot_wid,
        imm e_expert_stride,
        imm s_tile_bytes,
        imm e_tile_bytes,
    } -> DMAPointer[UInt8, S]:
        var unit = first_unit + i * unit_stride
        if unit < row_tiles:
            return W_sdn.unsafe_offset(unit * s_tile_bytes)
        var eu = unit - row_tiles
        var tok = eu // row_tiles
        var tile = eu - tok * row_tiles
        var wid = Int(slot_wid.unsafe_offset(tok * TOP_K + k)[])
        return W_edn.unsafe_offset(wid * e_expert_stride + tile * e_tile_bytes)

    def step_bytes(
        i: Int,
    ) {
        imm first_unit,
        imm unit_stride,
        imm row_tiles,
        imm s_tile_bytes,
        imm e_tile_bytes,
    } -> Int:
        return (
            s_tile_bytes if first_unit + i * unit_stride
            < row_tiles else e_tile_bytes
        )

    var handle = DMAOps.submit_linear(
        UInt32(thread_id), step_addr(0, 0), UInt32(step_bytes(0)), bufs, True, 0
    )
    var out_acc = SIMD[.float32, _HALF_LANES](0)
    var i = 0
    var k = 0
    for step in range(total_steps):
        var unit = unit_of(i)
        var shared = unit < row_tiles
        var cur = bufs.unsafe_offset((step & 1) * _WIN_BYTES)

        # Advance to the next (unit, k) for the prefetch.
        var i_n = i
        var k_n = k + 1
        if shared or k_n == TOP_K:
            i_n = i + 1
            k_n = 0
        var next_handle: UInt32 = 0
        if step + 1 < total_steps:
            next_handle = DMAOps.submit_linear(
                UInt32(thread_id),
                step_addr(i_n, k_n),
                UInt32(step_bytes(i_n)),
                bufs.unsafe_offset((1 - (step & 1)) * _WIN_BYTES),
                True,
                0,
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if shared:
            var col0 = unit * _TILE_ROWS
            for m in range(num_tokens):
                acc_slot.unsafe_store[width=_LANES](
                    0, SIMD[.float32, _LANES](0)
                )
                _w_accumulate[w_s](
                    acc_slot,
                    cur,
                    act_s_pairs.unsafe_offset(m * act_s_row_pairs),
                    s_chunks,
                )
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows_v = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var c_row = C.unsafe_offset(m * out_stride + col0)
                if col0 + _TILE_ROWS <= hidden:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, rows_v.cast[.float16]()
                    )
                else:
                    for r in range(hidden - col0):
                        c_row.unsafe_offset(r)[] = rows_v[r].cast[.float16]()
        else:
            var eu = unit - row_tiles
            var tok = eu // row_tiles
            var tile = eu - tok * row_tiles
            if k == 0:
                out_acc = SIMD[.float32, _HALF_LANES](0)
            acc_slot.unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
            var row = Int(restore_vtcm.unsafe_offset(tok * TOP_K + k)[])
            _w_accumulate[w_e](
                acc_slot,
                cur,
                act_e_pairs.unsafe_offset(row * act_e_row_pairs),
                e_chunks,
            )
            var halves = acc_slot.unsafe_load[width=_LANES](0).split()
            var rows_v = rebind[SIMD[.float32, _HALF_LANES]](
                halves[0]
            ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
            var partial = rows_v.cast[.float16]().cast[.float32]()
            var w = Float32(w_vtcm.unsafe_offset(tok * TOP_K + k)[])
            out_acc = out_acc + SIMD[.float32, _HALF_LANES](w) * partial
            if k == TOP_K - 1:
                var col0 = tile * _TILE_ROWS
                var c_row = C.unsafe_offset(tok * out_stride + hidden + col0)
                if col0 + _TILE_ROWS <= hidden:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, out_acc.cast[.float16]()
                    )
                else:
                    for r in range(hidden - col0):
                        c_row.unsafe_offset(r)[] = out_acc[r].cast[.float16]()
        i = i_n
        k = k_n


@inline(.never)
def _layer_phase2_spans[
    num_cores: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    early: Bool = False,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    P: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sdn: DMAPointer[UInt8, _],
    W_edn: DMAPointer[UInt8, _],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
    total_tokens: Int,
    early_sh: UInt32 = INVALID_UDMA_HANDLE,
    early_span: UInt32 = INVALID_UDMA_HANDLE,
):
    """Phase 2 with the expert combine left to `_combine_expert_partials`.

    `_layer_phase2` reads each (token, tile) unit's `TOP_K` expert tiles
    one transfer at a time, and a transfer costs about as much to submit and
    wait for as a small tile takes to arrive. Here a worker instead streams
    one contiguous run of one routed slot's down-projection weight/output-row
    tiles and writes that slot's unweighted fp16 rows to `P`
    (`[total_tokens, hidden]`), so it moves a few large transfers. A span
    never partitions an input activation. The shared down tiles still go
    straight to `C`'s first half, a contiguous run per worker. With `early`
    the shared run and the first span are already on their way into the
    worker's `_p2_early_region`, `early_sh`/`early_span` their handles from
    `_phase2_issue_early`. HVX threads only.
    """
    comptime assert (
        _NUM_COMPUTE_THREADS >= 3
    ), "the prologue takes three threads"
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var workers = effective_num_cores * _NUM_COMPUTE_THREADS
    var shared_worker = nsp_id + effective_num_cores * thread_id
    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    var s_chunks = ceildiv(inter, _CHUNK_K)
    var e_chunks = ceildiv(moe_dim, _CHUNK_K)
    var s_k_padded = s_chunks * _CHUNK_K
    var e_k_padded = e_chunks * _CHUNK_K
    var plan = _p2_plan(
        workers,
        shared_worker,
        total_tokens,
        hidden,
        inter,
        moe_dim,
        group_experts=_p2_group_experts(num_tokens),
    )
    var s_tile_bytes = plan.s_tile_bytes
    var e_tile_bytes = plan.e_tile_bytes
    var row_tiles = plan.row_tiles
    var e_expert_stride = row_tiles * e_tile_bytes
    var out_stride = 2 * hidden
    var n_spans = plan.n_spans
    var span_len = plan.span_len
    var span_bytes = span_len * e_tile_bytes
    var sh_per = plan.sh_per
    var sh_first = plan.sh_first
    var sh_count = plan.sh_count
    var expert_worker = _p2_expert_worker(
        nsp_id, thread_id, effective_num_cores, plan.grouped
    )
    var expert_rounds = total_tokens * n_spans // workers if plan.grouped else 0

    @always_inline
    def local_slot(
        expert_round: Int,
    ) {imm nsp_id, imm workers, imm n_spans} -> Int:
        return (
            nsp_id * _NUM_COMPUTE_THREADS + expert_round * workers
        ) // n_spans

    var vtcm = VTCMAllocator()
    var sh_buf = vtcm.alloc(_NUM_COMPUTE_THREADS * sh_per * s_tile_bytes)
    var my_sh = sh_buf.unsafe_offset(thread_id * sh_per * s_tile_bytes)
    var span_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * span_bytes)
    var my_spans = span_ring.unsafe_offset(thread_id * 2 * span_bytes)
    var gu_s_row = align_up(2 * leg_s * 2, HVX_VECTOR_SIZE)
    var gu_e_row = align_up(2 * leg_e * 2, HVX_VECTOR_SIZE)
    var gu_s_vtcm = vtcm.alloc(num_tokens * gu_s_row + HVX_VECTOR_SIZE)
    var gu_e_vtcm = vtcm.alloc(total_tokens * gu_e_row + HVX_VECTOR_SIZE)
    var act_s_row = align_up(s_k_padded * 2, HVX_VECTOR_SIZE)
    var act_e_row = align_up(e_k_padded * 2, HVX_VECTOR_SIZE)
    var act_s_vtcm = vtcm.alloc(num_tokens * act_s_row)
    var act_e_vtcm = vtcm.alloc(total_tokens * act_e_row)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(
        thread_id * _ACC_BYTES
    ).unsafe_bitcast[Float32]()
    var eid_bytes = align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
    var rows_bytes = align_up(total_tokens * 4, HVX_VECTOR_SIZE)
    var meta = vtcm.alloc(eid_bytes + 3 * rows_bytes)
    var eid_vtcm = meta.unsafe_bitcast[Int32]()
    var restore_vtcm = meta.unsafe_offset(eid_bytes).unsafe_bitcast[UInt32]()
    var slot_expert = meta.unsafe_offset(eid_bytes + rows_bytes).unsafe_bitcast[
        Int32
    ]()
    var slot_wid = meta.unsafe_offset(
        eid_bytes + 2 * rows_bytes
    ).unsafe_bitcast[Int32]()
    var early_region = _p2_early_region(thread_id, plan)
    comptime if early:
        debug_assert(
            Int(vtcm.base) + vtcm.used() <= Int(_p2_early_region(0, plan)),
            "phase 2 scratch reaches the early region",
        )
        my_sh = early_region

    # The shared run's address needs no routing, so it streams in while
    # thread 0 stages the routing and the activations.
    var h_sh = early_sh
    if not early and sh_count > 0:
        h_sh = DMAOps.submit_linear_copy(
            UInt32(thread_id),
            W_sdn.unsafe_offset(sh_first * s_tile_bytes),
            sh_count * s_tile_bytes,
            my_sh,
            0,
        )

    # The routing tables and the gate|up rows are a few KB in all: vector
    # copies spread over the threads cost less than one transfer's submit.
    # Then thread 0 resolves the slots while the others run the
    # activations, a row each in turn.
    var gs_f16 = gu_s_vtcm.unsafe_bitcast[Float16]()
    var ge_f16 = gu_e_vtcm.unsafe_bitcast[Float16]()
    var as_f16 = act_s_vtcm.unsafe_bitcast[Float16]()
    var ae_f16 = act_e_vtcm.unsafe_bitcast[Float16]()
    if thread_id == 0:
        _copy_vtcm_row(
            slot_expert.unsafe_bitcast[Float16](),
            router_idx.unsafe_bitcast[Float16](),
            total_tokens * 2,
        )
        _copy_vtcm_row(
            meta.unsafe_bitcast[Float16](),
            expert_ids.unsafe_bitcast[Float16](),
            num_total_experts * 2,
        )
        _copy_vtcm_row(
            meta.unsafe_offset(eid_bytes).unsafe_bitcast[Float16](),
            restore_token_order.unsafe_bitcast[Float16](),
            total_tokens * 2,
        )
    elif thread_id == 1:
        for m in range(num_tokens):
            _copy_vtcm_row(
                gs_f16.unsafe_offset(m * (gu_s_row // 2)),
                gu_s.unsafe_offset(m * 2 * leg_s),
                2 * leg_s,
            )
    elif not plan.grouped:
        for r in range(thread_id - 2, total_tokens, _NUM_COMPUTE_THREADS - 2):
            _copy_vtcm_row(
                ge_f16.unsafe_offset(r * (gu_e_row // 2)),
                gu_e.unsafe_offset(r * 2 * leg_e),
                2 * leg_e,
            )
    sync_hvx_threads(UInt32(thread_id))
    if thread_id == 0:
        if plan.grouped:
            for expert_round in range(expert_rounds):
                var slot = local_slot(expert_round)
                slot_wid.unsafe_offset(slot)[] = Int32(
                    max(
                        Int(
                            eid_vtcm.unsafe_offset(
                                Int(slot_expert.unsafe_offset(slot)[])
                            )[]
                        ),
                        0,
                    )
                )
        else:
            for slot in range(total_tokens):
                slot_wid.unsafe_offset(slot)[] = Int32(
                    max(
                        Int(
                            eid_vtcm.unsafe_offset(
                                Int(slot_expert.unsafe_offset(slot)[])
                            )[]
                        ),
                        0,
                    )
                )
    elif thread_id == 1:
        for m in range(num_tokens):
            _gemv_arm_act_row[gelu_scale_s, act_s](
                as_f16.unsafe_offset(m * (act_s_row // 2)),
                gs_f16.unsafe_offset(m * (gu_s_row // 2)),
                inter,
                leg_s,
                s_k_padded,
            )
    elif plan.grouped:
        for expert_round in range(
            thread_id - 2, expert_rounds, _NUM_COMPUTE_THREADS - 2
        ):
            var slot = local_slot(expert_round)
            var r = Int(restore_vtcm.unsafe_offset(slot)[])
            _copy_vtcm_row(
                ge_f16.unsafe_offset(r * (gu_e_row // 2)),
                gu_e.unsafe_offset(r * 2 * leg_e),
                2 * leg_e,
            )
            _gemv_arm_act_row[gelu_scale_e, act_e](
                ae_f16.unsafe_offset(r * (act_e_row // 2)),
                ge_f16.unsafe_offset(r * (gu_e_row // 2)),
                moe_dim,
                leg_e,
                e_k_padded,
            )
    else:
        for r in range(thread_id - 2, total_tokens, _NUM_COMPUTE_THREADS - 2):
            _gemv_arm_act_row[gelu_scale_e, act_e](
                ae_f16.unsafe_offset(r * (act_e_row // 2)),
                ge_f16.unsafe_offset(r * (gu_e_row // 2)),
                moe_dim,
                leg_e,
                e_k_padded,
            )
    sync_hvx_threads(UInt32(thread_id))
    var act_s_pairs = act_s_vtcm.unsafe_bitcast[Int32]()
    var act_e_pairs = act_e_vtcm.unsafe_bitcast[Int32]()
    var act_s_row_pairs = act_s_row // 4
    var act_e_row_pairs = act_e_row // 4

    # Expert units: unit `u` is span `u % n_spans` of slot `u // n_spans`.
    var n_units = total_tokens * n_spans
    var my_units = (
        ceildiv(n_units - expert_worker, workers) if expert_worker
        < n_units else 0
    )

    def span_of(
        i: Int,
    ) {
        imm expert_worker,
        imm workers,
        imm n_spans,
        imm span_len,
        imm row_tiles,
    } -> Tuple[Int, Int, Int]:
        """`(slot, first tile, tile count)` of this worker's `i`th unit."""
        var u = expert_worker + i * workers
        var t0 = (u % n_spans) * span_len
        return (u // n_spans, t0, max(min(span_len, row_tiles - t0), 0))

    @__allow_legacy_any_origin_fields
    def submit_span(
        i: Int, slot: Int, t0: Int, count: Int
    ) {
        imm slot_wid,
        imm W_edn,
        imm e_expert_stride,
        imm e_tile_bytes,
        imm thread_id,
        imm my_spans,
        imm span_bytes,
    } -> UInt32:
        if count == 0:
            return UInt32(0)
        var wid = Int(slot_wid.unsafe_offset(slot)[])
        return DMAOps.submit_linear_copy(
            UInt32(thread_id),
            W_edn.unsafe_offset(wid * e_expert_stride + t0 * e_tile_bytes),
            count * e_tile_bytes,
            my_spans.unsafe_offset((i & 1) * span_bytes),
            0,
        )

    var h_span = early_span
    if not early and my_units > 0:
        var first = span_of(0)
        h_span = submit_span(0, first[0], first[1], first[2])

    if sh_count > 0:
        _ = DMAOps.wait(h_sh)
        for j in range(sh_count):
            var col0 = (sh_first + j) * _TILE_ROWS
            var tile = my_sh.unsafe_offset(j * s_tile_bytes)
            for m in range(num_tokens):
                acc_slot.unsafe_store[width=_LANES](
                    0, SIMD[.float32, _LANES](0)
                )
                _gemv_accumulate(
                    acc_slot,
                    tile,
                    act_s_pairs.unsafe_offset(m * act_s_row_pairs),
                    s_chunks,
                )
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows_v = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var c_row = C.unsafe_offset(m * out_stride + col0)
                if col0 + _TILE_ROWS <= hidden:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, rows_v.cast[.float16]()
                    )
                else:
                    for r in range(hidden - col0):
                        c_row.unsafe_offset(r)[] = rows_v[r].cast[.float16]()

    for i in range(my_units):
        var h_next: UInt32 = 0
        if i + 1 < my_units:
            var next = span_of(i + 1)
            h_next = submit_span(i + 1, next[0], next[1], next[2])
        var unit = span_of(i)
        if unit[2] > 0:
            _ = DMAOps.wait(h_span)
            var slot = unit[0]
            var a_row = act_e_pairs.unsafe_offset(
                Int(restore_vtcm.unsafe_offset(slot)[]) * act_e_row_pairs
            )
            var buf = my_spans.unsafe_offset((i & 1) * span_bytes)
            if early and i == 0:
                buf = early_region.unsafe_offset(sh_per * s_tile_bytes)
            for j in range(unit[2]):
                acc_slot.unsafe_store[width=_LANES](
                    0, SIMD[.float32, _LANES](0)
                )
                _gemv_accumulate(
                    acc_slot,
                    buf.unsafe_offset(j * e_tile_bytes),
                    a_row,
                    e_chunks,
                )
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows_v = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var col0 = (unit[1] + j) * _TILE_ROWS
                var p_row = P.unsafe_offset(slot * hidden + col0)
                if col0 + _TILE_ROWS <= hidden:
                    p_row.unsafe_store[width=_HALF_LANES](
                        0, rows_v.cast[.float16]()
                    )
                else:
                    for r in range(hidden - col0):
                        p_row.unsafe_offset(r)[] = rows_v[r].cast[.float16]()
        h_span = h_next


@inline(.never)
def _combine_expert_partials[
    num_cores: Int, TOP_K: Int
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    P: Pointer[Float16, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
):
    """`C[t, hidden:] = sum_k w[t, k] * P[t * TOP_K + k]` for
    `_layer_phase2_spans`'s partial rows. Every core's HVX threads take a
    contiguous share of the output groups and read their slots' partials
    straight from DDR. Adjacent full groups use one HVX load and store. The
    caller orders the stores with a barrier. The sum runs in slot order in
    fp32 over the fp16-rounded partials, the arithmetic `_layer_phase2` folds
    into its step loop, so `C` matches it to the bit.
    """
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var workers = effective_num_cores * _NUM_COMPUTE_THREADS
    var worker = Int(npu_core_idx()) + effective_num_cores * thread_id
    var groups = ceildiv(hidden, _HALF_LANES)
    var groups_per_worker = groups // workers
    var extra = groups % workers
    var first_group = worker * groups_per_worker + min(worker, extra)
    var my_groups = groups_per_worker + (1 if worker < extra else 0)

    @always_inline
    def combine_one(
        C: Pointer[Float16, MutUnsafeAnyOrigin],
        P: Pointer[Float16, MutUnsafeAnyOrigin],
        router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
        hidden: Int,
        tok: Int,
        g: Int,
    ):
        var col0 = g * _HALF_LANES
        var n = min(_HALF_LANES, hidden - col0)
        var out_acc = SIMD[.float32, _HALF_LANES](0)
        for k in range(TOP_K):
            var slot = tok * TOP_K + k
            var p_row = P.unsafe_offset(slot * hidden + col0)
            var partial = SIMD[.float32, _HALF_LANES](0)
            if n == _HALF_LANES:
                partial = p_row.unsafe_load[width=_HALF_LANES](0).cast[
                    .float32
                ]()
            else:
                for r in range(n):
                    partial[r] = p_row.unsafe_offset(r)[].cast[.float32]()
            var w = Float32(router_weight.unsafe_offset(slot)[])
            out_acc = out_acc + SIMD[.float32, _HALF_LANES](w) * partial
        var c_row = C.unsafe_offset(tok * 2 * hidden + hidden + col0)
        if n == _HALF_LANES:
            c_row.unsafe_store[width=_HALF_LANES](0, out_acc.cast[.float16]())
        else:
            for r in range(n):
                c_row.unsafe_offset(r)[] = out_acc[r].cast[.float16]()

    @always_inline
    def combine_pair(
        C: Pointer[Float16, MutUnsafeAnyOrigin],
        P: Pointer[Float16, MutUnsafeAnyOrigin],
        router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
        hidden: Int,
        tok: Int,
        g: Int,
    ):
        var col0 = g * _HALF_LANES
        var out_lo = SIMD[.float32, _HALF_LANES](0)
        var out_hi = SIMD[.float32, _HALF_LANES](0)
        for k in range(TOP_K):
            var slot = tok * TOP_K + k
            # SAFETY: the caller takes this path only with HVX-aligned `C` and
            # `P` bases (QAICDeviceContext's DDR buffers are 128-byte aligned,
            # and LoweringState requests QAIC's 256-byte preferred alignment
            # for graph outputs). Paired groups start on an even group, and
            # the guarded hidden stride keeps every row and pair offset
            # HVX-aligned.
            var partial = P.unsafe_offset(slot * hidden + col0).unsafe_load[
                width=_LANES, alignment=HVX_VECTOR_SIZE
            ](0)
            var halves = partial.split()
            var w = SIMD[.float32, _HALF_LANES](
                Float32(router_weight.unsafe_offset(slot)[])
            )
            out_lo = out_lo + w * halves[0].cast[.float32]()
            out_hi = out_hi + w * halves[1].cast[.float32]()
        C.unsafe_offset(tok * 2 * hidden + hidden + col0).unsafe_store[
            width=_LANES, alignment=HVX_VECTOR_SIZE
        ](0, out_lo.cast[.float16]().join(out_hi.cast[.float16]()))

    # `combine_pair`'s aligned HVX access needs 128-byte aligned bases; an
    # unaligned `vmem` does not fault, it reads the wrong data. Every caller
    # passes whole buffers, so the assert holds; a misaligned base still
    # takes `combine_one` in builds without asserts.
    var bases_aligned = (
        Int(C) % HVX_VECTOR_SIZE == 0 and Int(P) % HVX_VECTOR_SIZE == 0
    )
    debug_assert(
        bases_aligned,
        "_combine_expert_partials: C and P must be HVX_VECTOR_SIZE-aligned",
    )
    var pairs = hidden % _LANES == 0 and bases_aligned
    for tok in range(num_tokens):
        var g = first_group
        var end_group = first_group + my_groups
        if pairs and g % 2 != 0 and g < end_group:
            combine_one(C, P, router_weight, hidden, tok, g)
            g += 1
        if pairs:
            while g + 1 < end_group:
                combine_pair(C, P, router_weight, hidden, tok, g)
                g += 2
        while g < end_group:
            combine_one(C, P, router_weight, hidden, tok, g)
            g += 1


@always_inline
def _scan_active_experts[
    with_rows: Bool
](
    esi_vtcm: Pointer[UInt32, MutUnsafeAnyOrigin],
    eid_vtcm: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    act_wid: Pointer[Int32, MutUnsafeAnyOrigin],
    act_row0: Pointer[Int32, MutUnsafeAnyOrigin],
    act_rows: Pointer[Int32, MutUnsafeAnyOrigin],
) -> Int:
    """The active experts in expert order: weight index, and with `with_rows`
    first row (expert order) and row count. An expert is active when its
    start index differs from the next one's; a vector of experts is compared
    against the same vector shifted by one, and only the lanes set are
    visited (a scalar scan waits on every VTCM load, once per expert)."""
    comptime W = HVX_VECTOR_SIZE // 4
    var na = 0
    var lane_ids = iota[DType.int32, W]()
    var esi_i32 = esi_vtcm.unsafe_bitcast[Int32]()
    for e0 in range(0, num_total_experts, W):
        var here = esi_i32.unsafe_load[width=W](e0)
        var next = esi_i32.unsafe_load[width=W](e0 + 1)
        var live = next.gt(here) & lane_ids.lt(
            SIMD[DType.int32, W](Int32(num_total_experts - e0))
        )
        while live.reduce_or():
            var lane = Int(
                live.select(lane_ids, SIMD[DType.int32, W](W)).reduce_min()
            )
            var e = e0 + lane
            act_wid.unsafe_offset(na)[] = Int32(
                max(Int(eid_vtcm.unsafe_offset(e)[]), 0)
            )
            comptime if with_rows:
                var start = Int(esi_vtcm.unsafe_offset(e)[])
                act_row0.unsafe_offset(na)[] = Int32(start)
                act_rows.unsafe_offset(na)[] = Int32(
                    Int(esi_vtcm.unsafe_offset(e + 1)[]) - start
                )
            na += 1
            live = live & lane_ids.ne(SIMD[DType.int32, W](Int32(lane)))
    return na


comptime _EXPERT_SPAN_TILES: Int = 16
"""Down tiles of one expert in one `_layer_phase2_experts` unit."""

comptime _SPAN_WINDOWS: Int = 4 if is_aic100() else 2
"""Transfers a unit's tiles arrive in, so the first tiles are decoded while
the rest stream in. aic200's DMA wants larger transfers (see
`MXFP8_GEMV_WIN_CHUNKS`), so it has fewer. Untuned on aic200."""


@always_inline
def _count_and_nth_active_wid(
    esi: Pointer[UInt32, MutUnsafeAnyOrigin],
    eid: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    k: Int,
) -> Tuple[Int, Int]:
    """`(active experts, weight index of the kth in expert order or 0)`, by
    vector compares; only the vector holding the kth is walked lane by lane.
    """
    comptime W = HVX_VECTOR_SIZE // 4
    var lane_ids = iota[DType.int32, W]()
    var lane_end = SIMD[DType.int32, W](W)
    var esi_i32 = esi.unsafe_bitcast[Int32]()
    var seen = 0
    var wid = 0
    for e0 in range(0, num_total_experts, W):
        var here = esi_i32.unsafe_load[width=W](e0)
        var next = esi_i32.unsafe_load[width=W](e0 + 1)
        var live = next.gt(here) & lane_ids.lt(
            SIMD[DType.int32, W](Int32(num_total_experts - e0))
        )
        var n_live = Int(
            live.select(
                SIMD[DType.int32, W](1), SIMD[DType.int32, W](0)
            ).reduce_add()
        )
        if k >= seen and k < seen + n_live:
            for _ in range(k - seen):
                var lane = Int(live.select(lane_ids, lane_end).reduce_min())
                live = live & lane_ids.ne(SIMD[DType.int32, W](Int32(lane)))
            var lane = Int(live.select(lane_ids, lane_end).reduce_min())
            wid = max(Int(eid.unsafe_offset(e0 + lane)[]), 0)
        seen += n_live
    return (seen, wid)


def _phase2_experts_vtcm_bytes[
    w_s: Int, w_e: Int
](
    workers: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_total_experts: Int,
    num_tokens: Int,
    total_tokens: Int,
) -> Int:
    """VTCM `_layer_phase2_experts` takes on a core."""
    var s_tile_bytes = ceildiv(inter, _CHUNK_K) * _w_chunk_bytes[w_s]
    var e_tile_bytes = ceildiv(moe_dim, _CHUNK_K) * _w_chunk_bytes[w_e]
    var sh_per = ceildiv(ceildiv(hidden, _TILE_ROWS), workers)
    var gu_s_row = align_up(
        2 * _round_up(inter, _TILE_ROWS) * 2, HVX_VECTOR_SIZE
    )
    var gu_e_row = align_up(
        2 * _round_up(moe_dim, _TILE_ROWS) * 2, HVX_VECTOR_SIZE
    )
    var act_s_row = align_up(ceildiv(inter, _CHUNK_K) * _CHUNK_K * 2, 128)
    var act_e_row = align_up(ceildiv(moe_dim, _CHUNK_K) * _CHUNK_K * 2, 128)
    var stage_stride = align_up(
        max(_EXPERT_SPAN_TILES, sh_per) * _TILE_ROWS * 2, HVX_VECTOR_SIZE
    )
    return (
        _NUM_COMPUTE_THREADS
        * (
            align_up(sh_per * s_tile_bytes, HVX_VECTOR_SIZE)
            + 2 * align_up(_EXPERT_SPAN_TILES * e_tile_bytes, HVX_VECTOR_SIZE)
            + max(num_tokens, 1) * (_ACC_BYTES + 2 * stage_stride)
        )
        + num_tokens * (gu_s_row + act_s_row)
        + total_tokens * (gu_e_row + act_e_row)
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + 4
        * align_up(max(num_total_experts, total_tokens) * 4, HVX_VECTOR_SIZE)
    )


@inline(.never)
def _layer_phase2_experts[
    num_cores: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type,
    act_e: ffn_act_type,
    w_s: Int,
    w_e: Int,
    vtcm_tables: Bool = False,
    stage_first: Bool = False,
    static_inter: Int = 0,
    static_moe_dim: Int = 0,
    span_windows: Int = _SPAN_WINDOWS,
    shared_vtcm: Bool = False,
    early_spans: Bool = False,
](
    S: Pointer[Float16, MutUnsafeAnyOrigin],
    P: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
    total_tokens: Int,
    shared_vtcm_off: Int = 0,
):
    """Phase 2 dealt by expert, for several rows per expert.

    `_layer_phase2` and `_layer_phase2_spans` deal (token, tile) or slot
    units, so an expert routed from several tokens has its down tiles read
    and decoded once per slot. Here a unit is a run of up to
    `_EXPERT_SPAN_TILES` down tiles of one active expert, read in one
    transfer, and each tile is decoded once for all of the expert's rows
    (`_w_accumulate_rows`); every row's output is `_layer_phase2`'s to the
    bit. `P` is `[total_tokens, hidden]` in expert order (the order of
    `expert_start_indices`), unweighted, for a combine after the barrier.
    Each worker first runs a contiguous share of the shared down tiles over
    every token into `S` (`[num_tokens, hidden]`). Outputs leave VTCM by
    transfer only (`_store_tile_rows`). `vtcm_tables` is `_layer_phase1`'s:
    the routing tables are already in this core's VTCM and are read in
    place. With `stage_first` each thread queues its shared run behind its
    staging transfer instead of ahead of it, as a thread's transfers land in
    order. `static_inter` and `static_moe_dim` are `inter` and `moe_dim` when
    the caller knows them at compile time (0: not known; the caller checks
    they match); a width that is not a whole number of chunks then folds
    only the real K values of the down grid's padded last chunk.
    `span_windows` is the transfers a unit's tiles arrive in; with
    `shared_vtcm` each thread's shared run is resident in VTCM, and
    `early_spans` issues each first span before staging so they overlap.
    HVX threads only."""
    comptime assert _NUM_COMPUTE_THREADS >= 3, "staging takes three threads"
    comptime assert (
        not early_spans or vtcm_tables
    ), "early_spans needs vtcm_tables"
    comptime assert not (
        early_spans and stage_first
    ), "stage_first excludes early_spans"
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var workers = effective_num_cores * _NUM_COMPUTE_THREADS
    var worker = nsp_id + effective_num_cores * thread_id

    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    var s_chunks = ceildiv(inter, _CHUNK_K)
    var e_chunks = ceildiv(moe_dim, _CHUNK_K)
    var s_tile_bytes = s_chunks * _w_chunk_bytes[w_s]
    var e_tile_bytes = e_chunks * _w_chunk_bytes[w_e]
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    var sh_per = ceildiv(row_tiles, workers)
    var sh_first = min(worker * sh_per, row_tiles)
    var sh_count = min(sh_per, row_tiles - sh_first)
    var span_bytes = align_up(_EXPERT_SPAN_TILES * e_tile_bytes, 128)
    var n_spans = ceildiv(row_tiles, _EXPERT_SPAN_TILES)

    var vtcm = VTCMAllocator()
    var sh_bytes = align_up(sh_per * s_tile_bytes, HVX_VECTOR_SIZE)
    var my_sh = vtcm.alloc(_NUM_COMPUTE_THREADS * sh_bytes).unsafe_offset(
        thread_id * sh_bytes
    )
    var my_spans = vtcm.alloc(
        _NUM_COMPUTE_THREADS * 2 * span_bytes
    ).unsafe_offset(thread_id * 2 * span_bytes)
    var acc_rows = max(num_tokens, 1)
    var my_acc = vtcm.alloc(
        _NUM_COMPUTE_THREADS * acc_rows * _ACC_BYTES
    ).unsafe_offset(thread_id * acc_rows * _ACC_BYTES)
    # Output tiles are packed into staging rows and leave in one transfer a
    # worker's shared run and a unit, not one blocking transfer a tile.
    var stage_stride = align_up(
        max(_EXPERT_SPAN_TILES, sh_per) * _TILE_ROWS * 2, HVX_VECTOR_SIZE
    )
    var stage_bytes = acc_rows * stage_stride
    var my_sh_stage = vtcm.alloc(
        _NUM_COMPUTE_THREADS * stage_bytes
    ).unsafe_offset(thread_id * stage_bytes)
    var my_sp_stage = vtcm.alloc(
        _NUM_COMPUTE_THREADS * stage_bytes
    ).unsafe_offset(thread_id * stage_bytes)
    var gu_s_row = align_up(2 * leg_s * 2, HVX_VECTOR_SIZE)
    var gu_e_row = align_up(2 * leg_e * 2, HVX_VECTOR_SIZE)
    var act_s_row = align_up(s_chunks * _CHUNK_K * 2, HVX_VECTOR_SIZE)
    var act_e_row = align_up(e_chunks * _CHUNK_K * 2, HVX_VECTOR_SIZE)
    var gu_s_vtcm = vtcm.alloc(num_tokens * gu_s_row)
    var gu_e_vtcm = vtcm.alloc(total_tokens * gu_e_row)
    var act_s_vtcm = vtcm.alloc(num_tokens * act_s_row)
    var act_e_vtcm = vtcm.alloc(total_tokens * act_e_row)
    var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
    var list_bytes = align_up(
        max(num_total_experts, total_tokens) * 4, HVX_VECTOR_SIZE
    )
    var table_bytes = 0
    comptime if not vtcm_tables:
        table_bytes = esi_bytes + align_up(
            num_total_experts * 4, HVX_VECTOR_SIZE
        )
    var meta = vtcm.alloc(table_bytes + 4 * list_bytes)
    var esi_vtcm = expert_start_indices
    var eid_vtcm = expert_ids
    comptime if not vtcm_tables:
        esi_vtcm = meta.unsafe_bitcast[UInt32]()
        eid_vtcm = meta.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()
    var lists = meta.unsafe_offset(table_bytes)
    # Active experts: weight index, first row (expert order), row count.
    var act_wid = lists.unsafe_offset(list_bytes).unsafe_bitcast[Int32]()
    var act_row0 = lists.unsafe_offset(2 * list_bytes).unsafe_bitcast[Int32]()
    var act_rows = lists.unsafe_offset(3 * list_bytes).unsafe_bitcast[Int32]()

    var h_sh = INVALID_UDMA_HANDLE
    comptime if shared_vtcm:
        my_sh = (
            VTCMAllocator()
            .base.unsafe_offset(shared_vtcm_off + thread_id * sh_bytes)
            .unsafe_origin_cast[MutUnsafeAnyOrigin]()
        )
    var h_early = StaticTuple[UInt32, span_windows]()
    comptime for w in range(span_windows):
        h_early[w] = INVALID_UDMA_HANDLE
    comptime if stage_first:
        var h_stage = INVALID_UDMA_HANDLE
        var h_stage2 = INVALID_UDMA_HANDLE
        if thread_id == 0:
            comptime if not vtcm_tables:
                h_stage = DMAOps.submit_linear_copy(
                    UInt32(0),
                    expert_start_indices.unsafe_bitcast[UInt8](),
                    (num_total_experts + 1) * 4,
                    esi_vtcm.unsafe_bitcast[UInt8](),
                    0,
                )
                h_stage2 = DMAOps.submit_linear_copy(
                    UInt32(0),
                    expert_ids.unsafe_bitcast[UInt8](),
                    num_total_experts * 4,
                    eid_vtcm.unsafe_bitcast[UInt8](),
                    0,
                )
        elif thread_id == 1:
            h_stage = DMAOps.submit_2d_unsafe(
                UInt32(1),
                gu_s.unsafe_bitcast[UInt8](),
                gu_s_vtcm,
                UInt32(num_tokens),
                UInt32(2 * leg_s * 2),
                UInt32(gu_s_row),
                UInt32(2 * leg_s * 2),
                True,
                0,
            )
        elif thread_id == 2:
            h_stage = DMAOps.submit_2d_unsafe(
                UInt32(2),
                gu_e.unsafe_bitcast[UInt8](),
                gu_e_vtcm,
                UInt32(total_tokens),
                UInt32(2 * leg_e * 2),
                UInt32(gu_e_row),
                UInt32(2 * leg_e * 2),
                True,
                0,
            )
        if sh_count > 0 and not shared_vtcm:
            h_sh = DMAOps.submit_linear_copy(
                UInt32(thread_id),
                W_sdn.unsafe_offset(sh_first * s_tile_bytes),
                sh_count * s_tile_bytes,
                my_sh,
                0,
            )
        if h_stage != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(h_stage)
        if h_stage2 != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(h_stage2)
    else:
        # The shared run's address needs no routing, so it streams in while
        # the threads stage and activate.
        if sh_count > 0 and not shared_vtcm:
            h_sh = DMAOps.submit_linear_copy(
                UInt32(thread_id),
                W_sdn.unsafe_offset(sh_first * s_tile_bytes),
                sh_count * s_tile_bytes,
                my_sh,
                0,
            )
        comptime if early_spans:
            # This worker's first unit is `worker` (`span_of(0)` below): its
            # expert is the `worker // n_spans`th active one, read in place.
            var early = _count_and_nth_active_wid(
                expert_start_indices,
                expert_ids,
                num_total_experts,
                worker // n_spans,
            )
            if worker // n_spans < early[0]:
                var t0 = (worker % n_spans) * _EXPERT_SPAN_TILES
                var wid0 = early[1]
                var n_tiles = min(_EXPERT_SPAN_TILES, row_tiles - t0)
                var per_w = ceildiv(n_tiles, span_windows)
                comptime for w in range(span_windows):
                    var first = w * per_w
                    if first < n_tiles:
                        h_early[w] = DMAOps.submit_linear_copy(
                            UInt32(thread_id),
                            W_edn.unsafe_offset(
                                (wid0 * row_tiles + t0 + first) * e_tile_bytes
                            ),
                            min(per_w, n_tiles - first) * e_tile_bytes,
                            my_spans.unsafe_offset(first * e_tile_bytes),
                            0,
                        )
        if thread_id == 0:
            comptime if not vtcm_tables:
                var h_esi = DMAOps.submit_linear_copy(
                    UInt32(0),
                    expert_start_indices.unsafe_bitcast[UInt8](),
                    (num_total_experts + 1) * 4,
                    esi_vtcm.unsafe_bitcast[UInt8](),
                    0,
                )
                var h_eid = DMAOps.submit_linear_copy(
                    UInt32(0),
                    expert_ids.unsafe_bitcast[UInt8](),
                    num_total_experts * 4,
                    eid_vtcm.unsafe_bitcast[UInt8](),
                    0,
                )
                _ = DMAOps.wait(h_esi)
                _ = DMAOps.wait(h_eid)
        elif thread_id == 1:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    UInt32(1),
                    gu_s.unsafe_bitcast[UInt8](),
                    gu_s_vtcm,
                    UInt32(num_tokens),
                    UInt32(2 * leg_s * 2),
                    UInt32(gu_s_row),
                    UInt32(2 * leg_s * 2),
                    True,
                    0,
                )
            )
        elif thread_id == 2:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    UInt32(2),
                    gu_e.unsafe_bitcast[UInt8](),
                    gu_e_vtcm,
                    UInt32(total_tokens),
                    UInt32(2 * leg_e * 2),
                    UInt32(gu_e_row),
                    UInt32(2 * leg_e * 2),
                    True,
                    0,
                )
            )
    sync_hvx_threads(UInt32(thread_id))

    var gs_f16 = gu_s_vtcm.unsafe_bitcast[Float16]()
    var ge_f16 = gu_e_vtcm.unsafe_bitcast[Float16]()
    var as_f16 = act_s_vtcm.unsafe_bitcast[Float16]()
    var ae_f16 = act_e_vtcm.unsafe_bitcast[Float16]()
    # The active experts' list is thread 0's.
    var num_active_vtcm = lists.unsafe_bitcast[Int32]()
    if thread_id == 0:
        num_active_vtcm[] = Int32(
            _scan_active_experts[True](
                esi_vtcm,
                eid_vtcm,
                num_total_experts,
                act_wid,
                act_row0,
                act_rows,
            )
        )
    # The shared rows are every thread's; each takes a share of their
    # vectors (the ragged one and the zeroing go to the last thread). The
    # experts' rows are armed below, each thread arming those of its own
    # units, so no thread waits on another's expert rows.
    var s_vecs = inter // 64
    for r in range(num_tokens):
        _gemv_arm_act_row[gelu_scale_s, act_s](
            as_f16.unsafe_offset(r * (act_s_row // 2)),
            gs_f16.unsafe_offset(r * (gu_s_row // 2)),
            inter,
            leg_s,
            s_chunks * _CHUNK_K,
            thread_id * s_vecs // _NUM_COMPUTE_THREADS,
            (thread_id + 1) * s_vecs // _NUM_COMPUTE_THREADS,
            thread_id == _NUM_COMPUTE_THREADS - 1,
        )
    sync_hvx_threads(UInt32(thread_id))
    var num_active = Int(num_active_vtcm[])
    var act_s_pairs = act_s_vtcm.unsafe_bitcast[Int32]()
    var act_e_pairs = act_e_vtcm.unsafe_bitcast[Int32]()
    var act_s_row_pairs = act_s_row // 4
    var act_e_row_pairs = act_e_row // 4

    var n_units = num_active * n_spans
    var my_units = ceildiv(n_units - worker, workers) if worker < n_units else 0

    def span_of(
        i: Int,
    ) {
        imm worker,
        imm workers,
        imm n_spans,
        imm row_tiles,
    } -> Tuple[
        Int, Int, Int
    ]:
        """`(active expert, first tile, tile count)` of this worker's `i`th
        unit."""
        var u = worker + i * workers
        var t0 = (u % n_spans) * _EXPERT_SPAN_TILES
        return (u // n_spans, t0, min(_EXPERT_SPAN_TILES, row_tiles - t0))

    @__allow_legacy_any_origin_fields
    def submit_window(
        i: Int,
        w: Int,
    ) {
        imm span_of,
        imm act_wid,
        imm W_edn,
        imm row_tiles,
        imm e_tile_bytes,
        imm thread_id,
        imm my_spans,
        imm span_bytes,
    } -> UInt32:
        """The transfer of window `w` of unit `i`'s tiles, or an invalid
        handle for a window past its last tile."""
        var unit = span_of(i)
        var first = w * ceildiv(unit[2], span_windows)
        if first >= unit[2]:
            return INVALID_UDMA_HANDLE
        var count = min(ceildiv(unit[2], span_windows), unit[2] - first)
        var wid = Int(act_wid.unsafe_offset(unit[0])[])
        return DMAOps.submit_linear_copy(
            UInt32(thread_id),
            W_edn.unsafe_offset(
                (wid * row_tiles + unit[1] + first) * e_tile_bytes
            ),
            count * e_tile_bytes,
            my_spans.unsafe_offset((i & 1) * span_bytes + first * e_tile_bytes),
            0,
        )

    var cur = StaticTuple[UInt32, span_windows]()
    var nxt = StaticTuple[UInt32, span_windows]()
    comptime for w in range(span_windows):
        cur[w] = INVALID_UDMA_HANDLE
        nxt[w] = INVALID_UDMA_HANDLE
    if my_units > 0:
        comptime for w in range(span_windows):
            comptime if early_spans:
                cur[w] = h_early[w]
            else:
                cur[w] = submit_window(0, w)

    # Arm the rows of the experts of this thread's units while the first span
    # streams in. Threads sharing an expert write the same values.
    for i in range(my_units):
        var unit = span_of(i)
        var row0 = Int(act_row0.unsafe_offset(unit[0])[])
        for r in range(Int(act_rows.unsafe_offset(unit[0])[])):
            _gemv_arm_act_row[gelu_scale_e, act_e](
                ae_f16.unsafe_offset((row0 + r) * (act_e_row // 2)),
                ge_f16.unsafe_offset((row0 + r) * (gu_e_row // 2)),
                moe_dim,
                leg_e,
                e_chunks * _CHUNK_K,
            )

    var h_sh_store = INVALID_UDMA_HANDLE
    if sh_count > 0:
        comptime if not shared_vtcm:
            _ = DMAOps.wait(h_sh)
        for j in range(sh_count):
            for m in range(num_tokens):
                my_acc.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ]().unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
            _w_accumulate_rows[w_s, last_k=_last_chunk_k[static_inter]](
                my_acc,
                my_sh.unsafe_offset(j * s_tile_bytes),
                act_s_pairs,
                act_s_row_pairs,
                num_tokens,
                s_chunks,
            )
            _pack_tile_rows(my_acc, my_sh_stage, num_tokens, stage_stride, j)
        var col0 = sh_first * _TILE_ROWS
        h_sh_store = _submit_stage_store(
            thread_id,
            S.unsafe_offset(col0),
            my_sh_stage,
            num_tokens,
            stage_stride,
            hidden,
            min(sh_count * _TILE_ROWS, hidden - col0),
        )

    var h_sp_store = INVALID_UDMA_HANDLE
    for i in range(my_units):
        if i + 1 < my_units:
            comptime for w in range(span_windows):
                nxt[w] = submit_window(i + 1, w)
        var unit = span_of(i)
        var row0 = Int(act_row0.unsafe_offset(unit[0])[])
        var expert_rows = Int(act_rows.unsafe_offset(unit[0])[])
        var buf = my_spans.unsafe_offset((i & 1) * span_bytes)
        var per_window = ceildiv(unit[2], span_windows)
        if i > 0:
            _ = DMAOps.wait(h_sp_store)
        for j in range(unit[2]):
            if j % per_window == 0:
                _ = DMAOps.wait(cur[j // per_window])
            for m in range(expert_rows):
                my_acc.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ]().unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
            _w_accumulate_rows[w_e, last_k=_last_chunk_k[static_moe_dim]](
                my_acc,
                buf.unsafe_offset(j * e_tile_bytes),
                act_e_pairs.unsafe_offset(row0 * act_e_row_pairs),
                act_e_row_pairs,
                expert_rows,
                e_chunks,
            )
            _pack_tile_rows(my_acc, my_sp_stage, expert_rows, stage_stride, j)
        var col0 = unit[1] * _TILE_ROWS
        h_sp_store = _submit_stage_store(
            thread_id,
            P.unsafe_offset(row0 * hidden + col0),
            my_sp_stage,
            expert_rows,
            stage_stride,
            hidden,
            min(unit[2] * _TILE_ROWS, hidden - col0),
        )
        comptime for w in range(span_windows):
            cur[w] = nxt[w]
    if my_units > 0:
        _ = DMAOps.wait(h_sp_store)
    if sh_count > 0:
        _ = DMAOps.wait(h_sh_store)


@inline(.never)
def ffn_layer_gemv_kernel[
    num_cores: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
):
    """Device entry point; see the module docstring. `@inline(.never)` on
    each phase is load-bearing: fusing an HVX body into the enqueued
    closure hangs the dragonfly JIT."""
    var total_tokens = num_tokens * TOP_K
    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    _layer_phase1[num_cores](
        gu_s,
        gu_e,
        X,
        A,
        W_sgu,
        W_egu,
        W_sgu,
        W_egu,
        expert_start_indices,
        expert_ids,
        num_total_experts,
        hidden,
        2 * leg_s,
        2 * leg_e,
        num_tokens,
        total_tokens,
    )
    global_barrier[num_cores]()
    _layer_phase2[num_cores, TOP_K, gelu_scale_s, gelu_scale_e, act_s, act_e](
        C,
        gu_s,
        gu_e,
        W_sdn,
        W_edn,
        expert_start_indices,
        expert_ids,
        restore_token_order,
        router_weight,
        num_total_experts,
        hidden,
        inter,
        moe_dim,
        num_tokens,
        total_tokens,
    )


@inline(.never)
def _copy_halves_kernel[
    num_cores: Int
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    lo: Pointer[Float16, MutUnsafeAnyOrigin],
    hi: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
):
    """Prefill's gather of the two stand-alone outputs into `C`'s halves:
    rows dealt across cores, one DMA per half per row from thread 0, each
    waited (see `_route_phase_gather` for why one trailing wait is not
    enough)."""
    var thread_id = Int(npu_thread_idx())
    if thread_id != 0:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    for m in range(nsp_id, num_tokens, effective_num_cores):
        var h_lo = DMAOps.submit_linear(
            UInt32(0),
            lo.unsafe_offset(m * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            C.unsafe_offset(m * 2 * hidden).unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h_hi = DMAOps.submit_linear(
            UInt32(0),
            hi.unsafe_offset(m * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            C.unsafe_offset(m * 2 * hidden + hidden).unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_lo)
        _ = DMAOps.wait(h_hi)


def ffn_layer_gemv_dispatch[
    TOP_K: Int,
    loss_scale_recip_s: Int,
    loss_scale_recip_e: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    shared_gemv_max_rows: Int = FFN_GEMV_ARM_MAX_ROWS,
](
    ctx: DeviceContext,
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_tokens: Int,
) raises:
    """`C[t, :hidden]` = the shared MLP of `X[t]`, `C[t, hidden:]` = the routed
    experts' combined output for token `t` (`A` expert-sorted, `router_weight`
    `[num_tokens, TOP_K]`). `gu_s` is `[num_tokens, 2 * round32(inter)]`, `gu_e`
    `[num_tokens * TOP_K, 2 * round32(moe_dim)]`, both DDR scratch the calling
    op owns as outputs. Decode runs the fused kernel; prefill runs the
    stand-alone paths into temporaries and copies, the shared MLP on HMX above
    `shared_gemv_max_rows` rows."""
    if num_tokens < 1:
        raise Error("ffn_layer_gemv_dispatch: num_tokens must be positive")
    comptime gelu_scale_s = 1.0 / Float64(loss_scale_recip_s)
    comptime gelu_scale_e = 1.0 / Float64(loss_scale_recip_e)
    if ffn_layer_gemv_applies(
        num_cores, num_total_experts, num_tokens, TOP_K, hidden, inter, moe_dim
    ):
        comptime npu_fn = ffn_layer_gemv_kernel[
            num_cores=num_cores,
            TOP_K=TOP_K,
            gelu_scale_s=gelu_scale_s,
            gelu_scale_e=gelu_scale_e,
            act_s=act_s,
            act_e=act_e,
        ]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C,
            X,
            A,
            W_sgu,
            W_sdn,
            W_egu,
            W_edn,
            gu_s,
            gu_e,
            expert_start_indices,
            expert_ids,
            restore_token_order,
            router_weight,
            num_total_experts,
            hidden,
            inter,
            moe_dim,
            num_tokens,
        )
        return

    var total_tokens = num_tokens * TOP_K
    var lo = ctx.enqueue_create_buffer[.float16](num_tokens * hidden)
    var hi = ctx.enqueue_create_buffer[.float16](num_tokens * hidden)
    var partials = ctx.enqueue_create_buffer[.float16](total_tokens * hidden)
    ffn_shared_gemv_dispatch[
        loss_scale_recip=loss_scale_recip_s,
        act=act_s,
        gemv_max_rows=shared_gemv_max_rows,
    ](
        ctx,
        lo.unsafe_ptr().as_unsafe_any_origin(),
        X,
        W_sgu,
        W_sdn,
        gu_s,
        num_tokens,
        hidden,
        inter,
    )
    var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, True)
    ffn_mega_combine_dispatch[
        TOP_K=TOP_K,
        loss_scale_recip=loss_scale_recip_e,
        B_MXFP6=True,
        act=act_e,
    ](
        ctx,
        A,
        W_egu.unsafe_bitcast[Float16](),
        W_edn.unsafe_bitcast[Float16](),
        hi.unsafe_ptr().as_unsafe_any_origin(),
        partials.unsafe_ptr().as_unsafe_any_origin(),
        expert_start_indices,
        expert_ids,
        restore_token_order,
        router_weight,
        token_expert_order,
        num_total_experts,
        hidden,
        moe_dim,
        cfg.mc,
        cfg.kc1,
        cfg.nc2,
        cfg.ncg,
        cfg.ncgu,
        num_tokens,
        total_tokens,
        cfg.hmx_strips,
        cfg.nc1,
        cfg.arb,
        cfg.a_stages,
        cfg.bd_slots,
    )
    comptime copy_fn = _copy_halves_kernel[num_cores=num_cores]
    var copy_compiled = ctx.compile_function[copy_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        copy_compiled,
        C,
        lo.unsafe_ptr().as_unsafe_any_origin(),
        hi.unsafe_ptr().as_unsafe_any_origin(),
        num_tokens,
        hidden,
    )
    _ = lo^
    _ = hi^
    _ = partials^
