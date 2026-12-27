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
"""HVX and HMX implementations of the QSA lightning-indexer block scorer.

The HVX path is the numerical reference; the HMX path moves only the regular
contractions to HMX. The DMA thread double-buffers block-key tiles in VTCM.
"""

from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMX_CROUTON_TILE_D,
    HMX_CROUTON_TILE_Y,
    HMXMatmulDims,
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_crouton_matmul_16b,
    hmx_crouton_size_in_bytes,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from ...tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_matmul_crouton_to_rm_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
)
from qaic_max.sync import (
    _syncht,
    sync_hvx_and_dma_threads,
    sync_hvx_and_hmx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    hmx_thread_id,
    is_aic200,
    is_hmx,
    is_hvx,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from std.collections import Array
from std.math import ceildiv, max, min
from std.sys import simd_width_of, size_of
from std.utils.numerics import min_or_neg_inf

from ...utils import DRAGONFLY_NUM_CORES, HVX_BESIDE_HMX, fmac_sf_hf
from ...kv_cache.row_map import RowRunMap
from qaic_max.dma import DMAOps
from ...state_space.deferred_state import deferred_pool


comptime QSA_SCORE_VECTOR_WIDTH: Int = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()
comptime QSA_SCORE_KEY_TILE: Int = 8
comptime QSA_SCORE_RING_STAGES: Int = 2
comptime QSA_SCORE_NUM_HVX_THREADS: Int = num_hvx_threads()
comptime QSA_SCORE_DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime QSA_SCORE_HMX_LANES: Int = HVX_BESIDE_HMX
"""HVX threads of the HMX scorer: the ones that may run beside the HMX thread."""
comptime _HMX_LANES_MASK: Int = (1 << QSA_SCORE_HMX_LANES) - 1
# Keys are the HMX output's column dimension, so a key tile is whole croutons.
comptime QSA_SCORE_HMX_KEY_TILE: Int = HMX_CROUTON_TILE_D
comptime QSA_SCORE_NEG_INF: Float32 = min_or_neg_inf[.float32]()


@inline(.always)
def _qsa_sync_lanes_hmx(thread_id: UInt32):
    comptime if QSA_SCORE_HMX_LANES == QSA_SCORE_NUM_HVX_THREADS:
        sync_hvx_and_hmx_threads(thread_id)
    else:
        sync_threads[
            _HMX_LANES_MASK | (1 << hmx_thread_id()),
            False,
            name="_qsa_score_lanes_hmx_syncpoint",
        ](thread_id)


@inline(.always)
def _qsa_sync_lanes_dma(thread_id: UInt32):
    comptime if QSA_SCORE_HMX_LANES == QSA_SCORE_NUM_HVX_THREADS:
        sync_hvx_and_dma_threads(thread_id)
    else:
        sync_threads[
            _HMX_LANES_MASK | (1 << dma_thread_id()),
            True,
            name="_qsa_score_lanes_dma_syncpoint",
        ](thread_id)


@inline(.always)
def _qsa_visible_blocks[ratio: Int](position: Int, max_blocks: Int) -> Int:
    return max(0, min((position + 1) // ratio, max_blocks))


@inline(.always)
def _qsa_tile_visible_max[
    ratio: Int
](
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    row_begin: Int,
    row_end: Int,
    max_blocks: Int,
) -> Int:
    """Returns the widest visible-block count across a tile's query rows —
    the HVX and HMX scorers both prefetch key tiles to this depth."""
    var visible_max = 0
    for row in range(row_begin, row_end):
        var visible = _qsa_visible_blocks[ratio](
            Int(query_positions.unsafe_offset(row)[]), max_blocks
        )
        if visible > visible_max:
            visible_max = visible
    return visible_max


@inline(.always)
def _qsa_mask_tail_row[
    ratio: Int
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    thread_id: UInt32,
    row_begin: Int,
    row_count: Int,
    out_cols: Int,
    max_blocks: Int,
):
    """Pads one HVX thread's query row past its visible-block count with
    `QSA_SCORE_NEG_INF`.

    Called on HVX threads only, one per query row of the tile; a no-op on a
    thread past the tile's row count.
    """
    var local_row = Int(thread_id)
    if local_row < row_count:
        var global_row = row_begin + local_row
        var visible = _qsa_visible_blocks[ratio](
            Int(query_positions.unsafe_offset(global_row)[]), max_blocks
        )
        var output_row = scores.unsafe_offset(global_row * out_cols)
        for col in range(visible, out_cols):
            output_row.unsafe_offset(col)[] = QSA_SCORE_NEG_INF


@inline(.always)
def _qsa_mask_cols_row[
    ratio: Int
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    thread_id: UInt32,
    row_begin: Int,
    row_count: Int,
    out_cols: Int,
    max_blocks: Int,
    col_begin: Int,
    col_end: Int,
):
    """`_qsa_mask_tail_row` restricted to the columns `[col_begin, col_end)`:
    when the key tiles of one query tile are split over cores, each core
    masks only columns it owns, so no two cores store to one score."""
    var local_row = Int(thread_id)
    if local_row < row_count:
        var global_row = row_begin + local_row
        var visible = _qsa_visible_blocks[ratio](
            Int(query_positions.unsafe_offset(global_row)[]), max_blocks
        )
        var output_row = scores.unsafe_offset(global_row * out_cols)
        for col in range(max(visible, col_begin), col_end):
            output_row.unsafe_offset(col)[] = QSA_SCORE_NEG_INF


@inline(.always)
def _qsa_find_work_tile[
    tile_rows: Int,
](
    work_id: Int,
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
) -> Tuple[Int, Int, Int]:
    """Maps a flattened work tile to `(sequence, first_row, row_count)`."""
    var remaining = work_id
    for seq in range(batch_size):
        var begin = Int(input_row_offsets.unsafe_offset(seq)[])
        var end = Int(input_row_offsets.unsafe_offset(seq + 1)[])
        var rows = end - begin
        var tiles = ceildiv(rows, tile_rows)
        if remaining < tiles:
            var first = begin + remaining * tile_rows
            return seq, first, min(tile_rows, end - first)
        remaining -= tiles
    return 0, 0, 0


@inline(.always)
def _qsa_count_work_tiles[
    tile_rows: Int,
](
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
) -> Int:
    var total = 0
    for seq in range(batch_size):
        var rows = Int(input_row_offsets.unsafe_offset(seq + 1)[]) - Int(
            input_row_offsets.unsafe_offset(seq)[]
        )
        total += ceildiv(rows, tile_rows)
    return total


@inline(.always)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_score_row[
    num_heads: Int,
    head_dim: Int,
](
    q_tile: Pointer[Float16, MutUnsafeAnyOrigin],
    key_tile_ptr: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    row_in_tile: Int,
    global_row: Int,
    out_cols: Int,
    key_begin: Int,
    key_count: Int,
    inv_scale: Float32,
):
    comptime assert (
        head_dim > 0 and head_dim % QSA_SCORE_VECTOR_WIDTH == 0
    ), "the HVX scorer loads whole fp16 vectors of each head"
    comptime vecs_per_head = head_dim // QSA_SCORE_VECTOR_WIDTH
    comptime q_row_stride = num_heads * head_dim
    comptime key_row_stride = head_dim

    var q_row = q_tile.unsafe_offset(row_in_tile * q_row_stride)
    var output_row = scores.unsafe_offset(global_row * out_cols)

    for col in range(key_count):
        var score = Float32(0)
        var key_row = key_tile_ptr.unsafe_offset(col * key_row_stride)
        comptime for h in range(num_heads):
            var dot = SIMD[.float32, QSA_SCORE_VECTOR_WIDTH](0)
            comptime for vi in range(vecs_per_head):
                var qv = q_row.unsafe_load[
                    width=QSA_SCORE_VECTOR_WIDTH,
                    alignment=HVX_VECTOR_SIZE,
                ](h * head_dim + vi * QSA_SCORE_VECTOR_WIDTH)
                var kv = key_row.unsafe_load[
                    width=QSA_SCORE_VECTOR_WIDTH,
                    alignment=HVX_VECTOR_SIZE,
                ](vi * QSA_SCORE_VECTOR_WIDTH)
                dot = fmac_sf_hf[.float16, QSA_SCORE_VECTOR_WIDTH](dot, qv, kv)
            var head_score = dot.reduce_add()[0]
            if head_score > Float32(0):
                score += head_score
        output_row.unsafe_offset(key_begin + col)[] = score * inv_scale


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_score_row_outlined[
    num_heads: Int,
    head_dim: Int,
](
    q_tile: Pointer[Float16, MutUnsafeAnyOrigin],
    key_tile_ptr: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    row_in_tile: Int,
    global_row: Int,
    out_cols: Int,
    key_begin: Int,
    key_count: Int,
    inv_scale: Float32,
):
    """`_qsa_score_row` out of line, so that its vector code stays behind the
    caller's HVX thread check. Inlined into the kernel, the zeroing of the
    accumulator moves above that check, and on aic200 the DMA thread then
    runs a vector instruction and hangs."""
    _qsa_score_row[num_heads, head_dim](
        q_tile,
        key_tile_ptr,
        scores,
        row_in_tile,
        global_row,
        out_cols,
        key_begin,
        key_count,
        inv_scale,
    )


def qsa_block_score_npu[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    key_tile: Int,
    num_cores: Int,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    block_keys: Pointer[Float16, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    inv_scale: Float32,
):
    comptime assert num_heads > 0, "QSA scoring needs at least one head"
    comptime assert (
        head_dim > 0 and head_dim % QSA_SCORE_VECTOR_WIDTH == 0
    ), "the HVX scorer loads whole fp16 vectors of each head"
    comptime assert ratio > 0, "the compression ratio must be positive"
    comptime assert key_tile > 0, "the key tile must be positive"
    comptime assert num_cores > 0, "the scorer needs at least one core"

    var thread_id = UInt32(npu_thread_idx())
    var hvx = is_hvx(Int(thread_id))
    if not hvx and thread_id != QSA_SCORE_DMA_THREAD:
        return

    comptime query_rows = QSA_SCORE_NUM_HVX_THREADS
    comptime elem_bytes = size_of[Float16]()
    comptime q_row_bytes = num_heads * head_dim * elem_bytes
    comptime key_row_bytes = head_dim * elem_bytes
    comptime q_tile_bytes = query_rows * q_row_bytes
    comptime key_tile_bytes = key_tile * key_row_bytes

    var vtcm = VTCMAllocator()
    var q_vtcm = vtcm.alloc[alignment=HVX_VECTOR_SIZE](q_tile_bytes)
    var key_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_SCORE_RING_STAGES * key_tile_bytes
    )

    var q_tile_ptr = q_vtcm.unsafe_bitcast[Float16]()
    var key_ring_ptr = key_ring.unsafe_bitcast[Float16]()
    var q_dma_handle = UInt32(0)
    var key_dma_handles = Array[UInt32, QSA_SCORE_RING_STAGES](fill=UInt32(0))

    var total_work = _qsa_count_work_tiles[query_rows](
        input_row_offsets, batch_size
    )
    var core = Int(npu_core_idx())

    var work_id = core
    while work_id < total_work:
        var seq: Int
        var row_begin: Int
        var row_count: Int
        seq, row_begin, row_count = _qsa_find_work_tile[query_rows](
            work_id, input_row_offsets, batch_size
        )
        if row_count <= 0:
            work_id += num_cores
            continue

        var row_end = row_begin + row_count
        var visible_max = _qsa_tile_visible_max[ratio](
            query_positions, row_begin, row_end, max_blocks
        )

        var key_tiles = ceildiv(visible_max, key_tile)
        if thread_id == QSA_SCORE_DMA_THREAD:
            q_dma_handle = DMAOps.submit_2d_region(
                thread_id,
                q.unsafe_offset(
                    row_begin * num_heads * head_dim
                ).unsafe_bitcast[UInt8](),
                q_vtcm.unsafe_bitcast[UInt8](),
                UInt32(row_count),
                UInt32(q_row_bytes),
                UInt32(q_row_bytes),
                UInt32(q_row_bytes),
                True,
                False,
                0,
            )
            if key_tiles > 0:
                var first_count = min(key_tile, visible_max)
                key_dma_handles[0] = DMAOps.submit_2d_region(
                    thread_id,
                    block_keys.unsafe_offset(
                        seq * max_blocks * head_dim
                    ).unsafe_bitcast[UInt8](),
                    key_ring_ptr.unsafe_bitcast[UInt8](),
                    UInt32(first_count),
                    UInt32(key_row_bytes),
                    UInt32(key_row_bytes),
                    UInt32(key_row_bytes),
                    True,
                    False,
                    0,
                )
            _ = DMAOps.wait(q_dma_handle)
            if key_tiles > 0:
                _ = DMAOps.wait(key_dma_handles[0])
        sync_hvx_and_dma_threads(thread_id)

        var tile = 0
        while tile < key_tiles:
            var current_stage = tile % QSA_SCORE_RING_STAGES
            var next_tile = tile + 1
            var next_stage = next_tile % QSA_SCORE_RING_STAGES

            if thread_id == QSA_SCORE_DMA_THREAD:
                if next_tile < key_tiles:
                    var next_begin = next_tile * key_tile
                    var next_count = min(key_tile, visible_max - next_begin)
                    var next_dst = key_ring_ptr.unsafe_offset(
                        next_stage * key_tile * head_dim
                    )
                    key_dma_handles[next_stage] = DMAOps.submit_2d_region(
                        thread_id,
                        block_keys.unsafe_offset(
                            (seq * max_blocks + next_begin) * head_dim
                        ).unsafe_bitcast[UInt8](),
                        next_dst.unsafe_bitcast[UInt8](),
                        UInt32(next_count),
                        UInt32(key_row_bytes),
                        UInt32(key_row_bytes),
                        UInt32(key_row_bytes),
                        True,
                        False,
                        0,
                    )

            var current_begin = tile * key_tile
            var current_count = min(key_tile, visible_max - current_begin)
            var current_key_ptr = key_ring_ptr.unsafe_offset(
                current_stage * key_tile * head_dim
            )
            if hvx:
                var local_row = Int(thread_id)
                if local_row < row_count:
                    var global_row = row_begin + local_row
                    var visible = _qsa_visible_blocks[ratio](
                        Int(query_positions.unsafe_offset(global_row)[]),
                        max_blocks,
                    )
                    var row_key_count = max(
                        0, min(visible - current_begin, current_count)
                    )
                    comptime if is_aic200():
                        _qsa_score_row_outlined[num_heads, head_dim](
                            q_tile_ptr,
                            current_key_ptr,
                            scores,
                            local_row,
                            global_row,
                            out_cols,
                            current_begin,
                            row_key_count,
                            inv_scale,
                        )
                    else:
                        _qsa_score_row[
                            num_heads,
                            head_dim,
                        ](
                            q_tile_ptr,
                            current_key_ptr,
                            scores,
                            local_row,
                            global_row,
                            out_cols,
                            current_begin,
                            row_key_count,
                            inv_scale,
                        )

            if thread_id == QSA_SCORE_DMA_THREAD and next_tile < key_tiles:
                _ = DMAOps.wait(key_dma_handles[next_stage])
            sync_hvx_and_dma_threads(thread_id)
            tile += 1

        # The tail mask writes only DDR, and the tile loop's last barrier
        # already ordered every VTCM read before the next tile's DMA.
        if hvx:
            _qsa_mask_tail_row[ratio](
                scores,
                query_positions,
                thread_id,
                row_begin,
                row_count,
                out_cols,
                max_blocks,
            )

        work_id += num_cores


comptime _VENDOR_HVX: Int = min(QSA_SCORE_NUM_HVX_THREADS, 4)
comptime _VENDOR_REPLAY: Int = QSA_SCORE_NUM_HVX_THREADS // _VENDOR_HVX
"""The vendor converters take at most 4 HVX callers but partition into one
shard per HVX thread, so each caller replays shards `t, t + 4, ...`."""


@inline(.always)
def _qsa_hmx_lhs_to_crouton(
    thread_id: UInt32,
    lhs_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    lhs_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    lhs_cr_dims: QAicHMXDims,
    lhs_flat_dims: QAicHMXDims,
):
    if Int(thread_id) >= _VENDOR_HVX:
        return
    comptime for rep in range(_VENDOR_REPLAY):
        _ = hmx_rm_matmul_lhs_to_crouton_16b(
            lhs_crouton,
            lhs_raw,
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(Pointer(to=lhs_cr_dims))
            ),
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(Pointer(to=lhs_flat_dims))
            ),
            Int32(Int(thread_id) + rep * _VENDOR_HVX),
        )


@inline(.always)
def _qsa_hmx_rhs_to_crouton(
    thread_id: UInt32,
    rhs_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    rhs_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    rhs_dims: QAicHMXDims,
):
    if Int(thread_id) >= _VENDOR_HVX:
        return
    comptime for rep in range(_VENDOR_REPLAY):
        _ = hmx_cm_matmul_rhs_to_crouton_16b(
            rhs_crouton,
            rhs_raw,
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(Pointer(to=rhs_dims))
            ),
            Int32(Int(thread_id) + rep * _VENDOR_HVX),
        )


@inline(.always)
def _qsa_hmx_output_to_row_major(
    thread_id: UInt32,
    output_row_major: Pointer[UInt8, MutUnsafeAnyOrigin],
    output_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    output_flat_dims: QAicHMXDims,
    output_cr_dims: QAicHMXDims,
):
    if Int(thread_id) >= _VENDOR_HVX:
        return
    comptime for rep in range(_VENDOR_REPLAY):
        _ = hmx_matmul_crouton_to_rm_16b(
            output_row_major,
            output_crouton,
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(Pointer(to=output_flat_dims))
            ),
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(Pointer(to=output_cr_dims))
            ),
            Int32(Int(thread_id) + rep * _VENDOR_HVX),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_hmx_score_row(
    output_row_major: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    row_in_tile: Int,
    global_row: Int,
    num_heads: Int,
    key_count: Int,
    key_begin: Int,
    out_cols: Int,
    inv_scale: Float32,
):
    comptime vec_width = simd_width_of[
        DType.float32, target=default_qaic_accelerator()
    ]()
    var output_row = scores.unsafe_offset(global_row * out_cols)
    var output_base = output_row_major.unsafe_offset(
        row_in_tile * num_heads * key_count
    )
    var n_vec = key_count // vec_width
    for chunk in range(n_vec):
        var col = chunk * vec_width
        var score = SIMD[.float32, vec_width](0)
        for head in range(num_heads):
            var head_score = output_base.unsafe_load[width=vec_width](
                head * key_count + col
            ).cast[.float32]()
            score += head_score.gt(SIMD[.float32, vec_width](0)).select(
                head_score, SIMD[.float32, vec_width](0)
            )
        output_row.unsafe_store[width=vec_width, alignment=4](
            key_begin + col, score * inv_scale
        )
    for col in range(n_vec * vec_width, key_count):
        var score = Float32(0)
        for head in range(num_heads):
            var head_score = output_base.unsafe_offset(
                head * key_count + col
            )[].cast[.float32]()
            if head_score > Float32(0):
                score += head_score
        output_row.unsafe_offset(key_begin + col)[] = score * inv_scale


@inline(.always)
def _qsa_block_score_hmx_impl[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    key_tile: Int,
    num_cores: Int,
    POOLED: Bool,
    SPLIT_KEYS: Bool,
    DEFERRED: Bool = False,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    block_keys: Pointer[Float16, MutUnsafeAnyOrigin],
    key_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    row_stride: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """Scores sequence `seq`'s block keys (row `seq` of `block_keys`, or `key_rows[seq]` of the pool with
    `POOLED`). With `SPLIT_KEYS` and fewer query tiles than cores, key tiles are dealt over core groups.
    """
    comptime assert num_heads > 0, "QSA scoring needs at least one head"
    comptime assert (
        head_dim > 0 and head_dim % QSA_SCORE_VECTOR_WIDTH == 0
    ), "the HMX scorer converts whole fp16 vectors of each head"
    comptime assert ratio > 0, "the compression ratio must be positive"
    comptime assert (
        key_tile > 0 and key_tile % HMX_CROUTON_TILE_D == 0
    ), "the HMX key tile must be whole crouton columns"
    comptime assert num_cores > 0, "the scorer needs at least one core"
    comptime assert num_heads <= HMX_CROUTON_TILE_Y, (
        "the HMX scorer stacks a query tile's heads in one crouton row, so"
        " num_heads must not exceed HMX_CROUTON_TILE_Y"
    )
    comptime query_rows = min(
        QSA_SCORE_HMX_LANES, HMX_CROUTON_TILE_Y // num_heads
    )
    comptime max_q_rows = query_rows * num_heads
    comptime q_raw_bytes = max_q_rows * head_dim * size_of[Float16]()
    comptime key_raw_bytes = key_tile * head_dim * size_of[Float16]()
    comptime q_flat_dims = hmx_flat_dims_yd(max_q_rows, head_dim)
    comptime q_cr_dims = hmx_crouton_dims_from_flat(q_flat_dims)
    comptime max_out_flat_dims = hmx_flat_dims_yd(max_q_rows, key_tile)
    comptime max_out_cr_dims = hmx_crouton_dims_from_flat(max_out_flat_dims)
    comptime q_cr_bytes = hmx_crouton_size_in_bytes(q_cr_dims)
    comptime key_cr_bytes = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(key_tile, head_dim))
    )
    comptime out_cr_bytes = hmx_crouton_size_in_bytes(max_out_cr_dims)
    comptime out_rm_bytes = max_q_rows * key_tile * size_of[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    var hvx = Int(thread_id) < QSA_SCORE_HMX_LANES
    var hmx = is_hmx(Int(thread_id))
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not (hvx or hmx or dma):
        return

    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # The HMX bias init writes at the VTCM base while the DMA thread loads Q.
    _ = vtcm.alloc[alignment=HMX_ALIGNMENT](HMX_ALIGNMENT)
    var q_raw = vtcm.alloc[alignment=HMX_ALIGNMENT](q_raw_bytes)
    var q_crouton = vtcm.alloc[alignment=HMX_ALIGNMENT](q_cr_bytes)
    var key_ring = vtcm.alloc[alignment=HMX_ALIGNMENT](
        QSA_SCORE_RING_STAGES * key_raw_bytes
    )
    var key_crouton = vtcm.alloc[alignment=HMX_ALIGNMENT](key_cr_bytes)
    var output_crouton = vtcm.alloc[alignment=HMX_ALIGNMENT](out_cr_bytes)
    var output_row_major = vtcm.alloc[alignment=HMX_ALIGNMENT](out_rm_bytes)

    var query_tiles = _qsa_count_work_tiles[query_rows](
        input_row_offsets, batch_size
    )
    var groups = 1
    comptime if SPLIT_KEYS:
        if query_tiles > 0 and query_tiles < num_cores:
            groups = num_cores // query_tiles
    var total_work = query_tiles * groups
    var core = Int(npu_core_idx())
    var work_id = core

    if hmx:
        _ = hmx_matmul_bias_init_16b()

    while work_id < total_work:
        var query_tile = work_id // groups
        var group = work_id - query_tile * groups
        var seq: Int
        var row_begin: Int
        var row_count: Int
        seq, row_begin, row_count = _qsa_find_work_tile[query_rows](
            query_tile, input_row_offsets, batch_size
        )
        if row_count <= 0:
            work_id += num_cores
            continue

        var row_end = row_begin + row_count
        var visible_max = _qsa_tile_visible_max[ratio](
            query_positions, row_begin, row_end, max_blocks
        )

        var key_tiles = ceildiv(visible_max, key_tile)
        var tail_group = 0 if key_tiles == 0 else (key_tiles - 1) % groups
        var key_row = seq
        comptime if POOLED:
            key_row = Int(key_rows.unsafe_offset(seq)[])
        # Every thread of a core reads the same work item, so a core takes or
        # skips the staging and the tile loop (and their syncs) as a whole.
        if group < key_tiles:
            _qsa_score_key_tiles[
                num_heads, head_dim, ratio, key_tile, key_raw_bytes, DEFERRED
            ](
                scores,
                q,
                block_keys,
                query_positions,
                q_raw,
                q_crouton,
                key_ring,
                key_crouton,
                output_crouton,
                output_row_major,
                thread_id,
                row_begin,
                row_count,
                key_row,
                row_stride,
                visible_max,
                key_tiles,
                group,
                groups,
                out_cols,
                max_blocks,
                inv_scale,
                pool_elems,
            )

        if hvx and group == tail_group:
            _qsa_mask_cols_row[ratio](
                scores,
                query_positions,
                thread_id,
                row_begin,
                row_count,
                out_cols,
                max_blocks,
                visible_max if groups > 1 else 0,
                out_cols,
            )

        work_id += num_cores

    # Stores go HVX -> DDR; the caller's `global_barrier` fences only its last
    # arriver, so each HVX thread drains its own stores.
    if hvx:
        _syncht()


@inline(.always)
def _qsa_score_key_tiles[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    key_tile: Int,
    key_raw_bytes: Int,
    DEFERRED: Bool = False,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    block_keys: Pointer[Float16, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    q_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    q_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    key_ring: Pointer[UInt8, MutUnsafeAnyOrigin],
    key_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    output_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    output_row_major: Pointer[UInt8, MutUnsafeAnyOrigin],
    thread_id: UInt32,
    row_begin: Int,
    row_count: Int,
    key_row: Int,
    row_stride: Int,
    visible_max: Int,
    key_tiles: Int,
    group: Int,
    groups: Int,
    out_cols: Int,
    max_blocks: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """One work item of `_qsa_block_score_hmx_impl`: stages the query tile, then
    scores key tiles `group, group + groups, ..`; with several groups each tile
    masks its own dead columns. Called by every thread of the core."""
    var hvx = Int(thread_id) < QSA_SCORE_HMX_LANES
    var hmx = is_hmx(Int(thread_id))
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    var q_dma_handle = UInt32(0)
    var key_dma_handles = Array[UInt32, QSA_SCORE_RING_STAGES](fill=UInt32(0))
    # A deferred pool maps the work item's keys once, on the DMA thread.
    var pool_map = RowRunMap[DType.float16](
        deferred_pool[DType.float16](block_keys, pool_elems)
    )
    var pool_base = block_keys
    var pool_row0 = key_row * row_stride
    var pool_first = 0
    comptime if DEFERRED:
        if dma:
            var begin = group * key_tile
            var span = (visible_max - begin) * head_dim
            pool_base = Pointer[Float16, MutUnsafeAnyOrigin](
                unsafe_from_address=pool_map.address(
                    UInt64(key_row * row_stride + begin) * UInt64(head_dim),
                    span,
                    span,
                )
            )
            pool_row0 = 0
            pool_first = begin
    if dma:
        var q_row_bytes = num_heads * head_dim * size_of[Float16]()
        q_dma_handle = DMAOps.submit_2d_region(
            thread_id,
            q.unsafe_offset(row_begin * num_heads * head_dim).unsafe_bitcast[
                UInt8
            ](),
            q_raw,
            UInt32(row_count),
            UInt32(q_row_bytes),
            UInt32(q_row_bytes),
            UInt32(q_row_bytes),
            True,
            False,
            0,
        )
        var first_begin = group * key_tile
        var first_count = min(key_tile, visible_max - first_begin)
        key_dma_handles[0] = DMAOps.submit_2d_region(
            thread_id,
            pool_base.unsafe_offset(
                (pool_row0 + first_begin - pool_first) * head_dim
            ).unsafe_bitcast[UInt8](),
            key_ring,
            UInt32(first_count),
            UInt32(head_dim * size_of[Float16]()),
            UInt32(head_dim * size_of[Float16]()),
            UInt32(head_dim * size_of[Float16]()),
            True,
            False,
            0,
        )
        _ = DMAOps.wait(q_dma_handle)
    if hvx or dma:
        _qsa_sync_lanes_dma(thread_id)

    var q_flat = hmx_flat_dims_yd(row_count * num_heads, head_dim)
    var q_cr = hmx_crouton_dims_from_flat(q_flat)
    if hvx:
        _qsa_hmx_lhs_to_crouton(
            thread_id,
            q_crouton,
            q_raw,
            q_cr,
            q_flat,
        )
    if hvx or hmx:
        _qsa_sync_lanes_hmx(thread_id)

    if dma:
        _ = DMAOps.wait(key_dma_handles[0])
    if hvx or dma:
        _qsa_sync_lanes_dma(thread_id)

    var tile = group
    var step = 0
    while tile < key_tiles:
        var current_stage = step % QSA_SCORE_RING_STAGES
        var next_tile = tile + groups
        var next_stage = (step + 1) % QSA_SCORE_RING_STAGES

        if dma and next_tile < key_tiles:
            var next_begin = next_tile * key_tile
            var next_count = min(key_tile, visible_max - next_begin)
            var next_dst = key_ring.unsafe_offset(next_stage * key_raw_bytes)
            key_dma_handles[next_stage] = DMAOps.submit_2d_region(
                thread_id,
                pool_base.unsafe_offset(
                    (pool_row0 + next_begin - pool_first) * head_dim
                ).unsafe_bitcast[UInt8](),
                next_dst,
                UInt32(next_count),
                UInt32(head_dim * size_of[Float16]()),
                UInt32(head_dim * size_of[Float16]()),
                UInt32(head_dim * size_of[Float16]()),
                True,
                False,
                0,
            )

        var current_begin = tile * key_tile
        var current_count = min(key_tile, visible_max - current_begin)
        var current_key_raw = key_ring.unsafe_offset(
            current_stage * key_raw_bytes
        )
        var dims = HMXMatmulDims(row_count * num_heads, current_count, head_dim)
        if hvx:
            _qsa_hmx_rhs_to_crouton(
                thread_id,
                key_crouton,
                current_key_raw,
                dims.weight,
            )
        if hvx or hmx:
            _qsa_sync_lanes_hmx(thread_id)

        if hmx:
            _ = hmx_crouton_matmul_16b(
                output_crouton,
                q_crouton,
                key_crouton,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )
        if hvx or hmx:
            _qsa_sync_lanes_hmx(thread_id)

        if hvx:
            _qsa_hmx_output_to_row_major(
                thread_id,
                output_row_major,
                output_crouton,
                dims.out_flat,
                dims.out_crouton,
            )
        if hvx or hmx:
            _qsa_sync_lanes_hmx(thread_id)

        # Rows score the whole tile; dead columns are overwritten by a mask. With one
        # group the caller's tail mask does it, else the tile's owner.
        if hvx:
            var local_row = Int(thread_id)
            if local_row < row_count:
                _qsa_hmx_score_row(
                    output_row_major.unsafe_bitcast[Float16](),
                    scores,
                    local_row,
                    row_begin + local_row,
                    num_heads,
                    current_count,
                    current_begin,
                    out_cols,
                    inv_scale,
                )
            if groups > 1:
                _qsa_mask_cols_row[ratio](
                    scores,
                    query_positions,
                    thread_id,
                    row_begin,
                    row_count,
                    out_cols,
                    max_blocks,
                    current_begin,
                    current_begin + current_count,
                )

        if dma and next_tile < key_tiles:
            _ = DMAOps.wait(key_dma_handles[next_stage])
        if hvx or dma:
            _qsa_sync_lanes_dma(thread_id)
        tile = next_tile
        step += 1
    # The loop waited every key DMA.
    comptime if DEFERRED:
        if dma:
            pool_map.release()


def qsa_block_score_npu_hmx[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    key_tile: Int,
    num_cores: Int,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    block_keys: Pointer[Float16, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    inv_scale: Float32,
):
    _qsa_block_score_hmx_impl[
        num_heads, head_dim, ratio, key_tile, num_cores, False, False
    ](
        scores,
        q,
        block_keys,
        input_row_offsets,
        query_positions,
        input_row_offsets,
        out_cols,
        batch_size,
        max_blocks,
        max_blocks,
        inv_scale,
    )


def qsa_block_score_pool_npu_hmx[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    key_tile: Int,
    num_cores: Int,
    SPLIT_KEYS: Bool = False,
    DEFERRED: Bool = False,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    pool: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    pool_stride: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """`qsa_block_score_npu_hmx` over the persistent pooled-key pool: sequence
    `seq` reads row `pool_rows[seq]`. `SPLIT_KEYS` deals each query tile's key
    tiles over idle cores (decode)."""
    _qsa_block_score_hmx_impl[
        num_heads,
        head_dim,
        ratio,
        key_tile,
        num_cores,
        True,
        SPLIT_KEYS,
        DEFERRED,
    ](
        scores,
        q,
        pool,
        pool_rows,
        query_positions,
        input_row_offsets,
        out_cols,
        batch_size,
        max_blocks,
        pool_stride,
        inv_scale,
        pool_elems,
    )


comptime QSA_SCORE_DECODE_TILE: Int = 64
"""Pooled keys one decode scoring tile holds: 64 blocks of 256 B is 16 KiB, a
core's whole share of a 1024-block row split over 16 cores."""


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_decode_score_tile[
    num_heads: Int,
    head_dim: Int,
](
    q_row: Pointer[Float16, MutUnsafeAnyOrigin],
    keys: Pointer[Float16, MutUnsafeAnyOrigin],
    out_row: Pointer[Float32, MutUnsafeAnyOrigin],
    first_block: Int,
    count: Int,
    tid: Int,
    inv_scale: Float32,
):
    """HVX thread `tid`'s blocks of one tile: `out_row[first_block + b] =
    inv_scale * sum_h relu(q_h . key_b)` for `b = tid, tid + T, ... < count`,
    the fp32 dot of `_qsa_score_row` (the HMX path rounds each dot to fp16)."""
    comptime vecs_per_head = head_dim // QSA_SCORE_VECTOR_WIDTH
    for b in range(tid, count, QSA_SCORE_NUM_HVX_THREADS):
        var score = Float32(0)
        var key_row = keys.unsafe_offset(b * head_dim)
        comptime for h in range(num_heads):
            var dot = SIMD[.float32, QSA_SCORE_VECTOR_WIDTH](0)
            comptime for vi in range(vecs_per_head):
                var qv = q_row.unsafe_load[
                    width=QSA_SCORE_VECTOR_WIDTH,
                    alignment=HVX_VECTOR_SIZE,
                ](h * head_dim + vi * QSA_SCORE_VECTOR_WIDTH)
                var kv = key_row.unsafe_load[
                    width=QSA_SCORE_VECTOR_WIDTH,
                    alignment=HVX_VECTOR_SIZE,
                ](vi * QSA_SCORE_VECTOR_WIDTH)
                dot = fmac_sf_hf[.float16, QSA_SCORE_VECTOR_WIDTH](dot, qv, kv)
            var head_score = dot.reduce_add()[0]
            if head_score > Float32(0):
                score += head_score
        out_row.unsafe_offset(first_block + b)[] = score * inv_scale


@fieldwise_init
struct _ScoreUnit(TrivialRegisterPassable):
    """A cursor over the decode scorer's work units: unit `u` is tile `tile`
    of query row `row` (sequence `seq`), rows and tiles in order."""

    var row: Int
    var seq: Int
    var tile: Int
    var tiles: Int
    var visible: Int
    var u: Int
    var loaded: Bool


@always_inline
def _qsa_next_score_unit[
    ratio: Int, num_cores: Int
](
    mut cur: _ScoreUnit,
    mut unit: _ScoreUnit,
    core: Int,
    rows: Int,
    batch_size: Int,
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_blocks: Int,
) -> Bool:
    """Advances `cur` to the next unit this core owns (unit `u` belongs to core
    `u % num_cores`), copies it to `unit` and steps `cur` past it; False when
    the rows are exhausted. Rows with no visible block hold no units."""
    while cur.row < rows:
        if not cur.loaded:
            while cur.seq + 1 < batch_size and cur.row >= Int(
                input_row_offsets.unsafe_offset(cur.seq + 1)[]
            ):
                cur.seq += 1
            cur.visible = _qsa_visible_blocks[ratio](
                Int(query_positions.unsafe_offset(cur.row)[]), max_blocks
            )
            cur.tiles = ceildiv(cur.visible, QSA_SCORE_DECODE_TILE)
            cur.tile = 0
            cur.loaded = True
        if cur.tile >= cur.tiles:
            cur.row += 1
            cur.loaded = False
            continue
        var mine = cur.u % num_cores == core
        if mine:
            unit = cur
        cur.tile += 1
        cur.u += 1
        if mine:
            return True
    return False


@always_inline
def _qsa_submit_score_unit[
    num_heads: Int, head_dim: Int, DEFERRED: Bool = False
](
    thread_id: UInt32,
    unit: _ScoreUnit,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    pool: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    pool_stride: Int,
    q_dst: Int,
    k_dst: Int,
    mut h_q: UInt32,
    mut h_k: UInt32,
    pool_map: Pointer[RowRunMap[DType.float16], MutUnsafeAnyOrigin] = Pointer[
        RowRunMap[DType.float16], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """DMA thread: submits the unit's query row to `q_dst` and its tile of
    pooled keys to `k_dst`; the handles go to `h_q`, `h_k`. With `DEFERRED`
    the sequence's visible keys are mapped through `pool_map`, which no DMA
    may be reading when the sequence changes."""
    comptime q_row_bytes = num_heads * head_dim * size_of[Float16]()
    comptime key_row_bytes = head_dim * size_of[Float16]()
    var keys_src = pool.unsafe_offset(
        (Int(pool_rows.unsafe_offset(unit.seq)[]) * pool_stride) * head_dim
    )
    comptime if DEFERRED:
        var visible = unit.visible * head_dim
        var va = pool_map[].address(
            UInt64(Int(pool_rows.unsafe_offset(unit.seq)[]) * pool_stride)
            * UInt64(head_dim),
            visible,
            visible,
        )
        keys_src = Pointer[Float16, MutUnsafeAnyOrigin](unsafe_from_address=va)
    h_q = DMAOps.submit_2d_region(
        thread_id,
        q.unsafe_offset(unit.row * num_heads * head_dim).unsafe_bitcast[
            UInt8
        ](),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=q_dst),
        UInt32(1),
        UInt32(q_row_bytes),
        UInt32(q_row_bytes),
        UInt32(q_row_bytes),
        True,
        False,
        0,
    )
    var first = unit.tile * QSA_SCORE_DECODE_TILE
    h_k = DMAOps.submit_2d_region(
        thread_id,
        keys_src.unsafe_offset(first * head_dim).unsafe_bitcast[UInt8](),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=k_dst),
        UInt32(min(QSA_SCORE_DECODE_TILE, unit.visible - first)),
        UInt32(key_row_bytes),
        UInt32(key_row_bytes),
        UInt32(key_row_bytes),
        True,
        False,
        0,
    )


def qsa_block_score_decode_hvx[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    num_cores: Int,
    DEFERRED: Bool = False,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    pool: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    pool_stride: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """Decode block scores on HVX over the pooled keys, replacing the HMX scorer
    (3 to 4 of 32 rows used) at decode: the same scores up to the fp16
    rounding of each dot that the HMX path takes and this one does not."""
    comptime assert num_heads > 0, "QSA scoring needs at least one head"
    comptime assert (
        head_dim > 0 and head_dim % QSA_SCORE_VECTOR_WIDTH == 0
    ), "the HVX scorer loads whole fp16 vectors of each head"
    comptime assert ratio > 0, "the compression ratio must be positive"
    comptime TILE = QSA_SCORE_DECODE_TILE
    comptime q_row_bytes = num_heads * head_dim * size_of[Float16]()
    comptime key_row_bytes = head_dim * size_of[Float16]()
    comptime tile_bytes = TILE * key_row_bytes

    var thread_id = UInt32(npu_thread_idx())
    var hvx = is_hvx(Int(thread_id))
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not hvx and not dma:
        return

    var vtcm = VTCMAllocator()
    var q_vtcm = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_SCORE_RING_STAGES * q_row_bytes
    )
    var key_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_SCORE_RING_STAGES * tile_bytes
    )
    var q_ptr = q_vtcm.unsafe_bitcast[Float16]()
    var ring_ptr = key_ring.unsafe_bitcast[Float16]()
    var q_base = Int(q_ptr)
    var ring_base = Int(ring_ptr)
    # With a deferred pool (a handle in `pool`) the DMA thread maps the row.
    var pool_map = RowRunMap[DType.float16](
        deferred_pool[DType.float16](pool, pool_elems)
    )
    var pool_map_ptr = Pointer(to=pool_map).as_unsafe_any_origin()

    var rows = Int(input_row_offsets.unsafe_offset(batch_size)[])
    var core = Int(npu_core_idx())
    var cur = _ScoreUnit(0, 0, 0, 0, 0, 0, False)
    var unit = cur
    var nxt = cur
    var h_q = UInt32(0)
    var h_k = UInt32(0)
    var have = _qsa_next_score_unit[ratio, num_cores](
        cur,
        unit,
        core,
        rows,
        batch_size,
        query_positions,
        input_row_offsets,
        max_blocks,
    )
    if dma and have:
        _qsa_submit_score_unit[num_heads, head_dim, DEFERRED](
            thread_id,
            unit,
            q,
            pool,
            pool_rows,
            pool_stride,
            q_base,
            ring_base,
            h_q,
            h_k,
            pool_map_ptr,
        )
        _ = DMAOps.wait(h_q)
        _ = DMAOps.wait(h_k)
    sync_hvx_and_dma_threads(thread_id)

    var i = 0
    while have:
        var stage = i % QSA_SCORE_RING_STAGES
        var next_stage = (i + 1) % QSA_SCORE_RING_STAGES
        var have_next = _qsa_next_score_unit[ratio, num_cores](
            cur,
            nxt,
            core,
            rows,
            batch_size,
            query_positions,
            input_row_offsets,
            max_blocks,
        )
        if dma and have_next:
            _qsa_submit_score_unit[num_heads, head_dim, DEFERRED](
                thread_id,
                nxt,
                q,
                pool,
                pool_rows,
                pool_stride,
                q_base + next_stage * q_row_bytes,
                ring_base + next_stage * tile_bytes,
                h_q,
                h_k,
                pool_map_ptr,
            )
        if hvx:
            _qsa_decode_score_tile[num_heads, head_dim](
                q_ptr.unsafe_offset(stage * num_heads * head_dim),
                ring_ptr.unsafe_offset(stage * TILE * head_dim),
                scores.unsafe_offset(unit.row * out_cols),
                unit.tile * TILE,
                min(TILE, unit.visible - unit.tile * TILE),
                Int(thread_id),
                inv_scale,
            )
        if dma and have_next:
            _ = DMAOps.wait(h_q)
            _ = DMAOps.wait(h_k)
        sync_hvx_and_dma_threads(thread_id)
        unit = nxt
        have = have_next
        i += 1

    # Every key DMA was waited in the loop.
    comptime if DEFERRED:
        if dma:
            pool_map.release()
    # The scores are HVX stores to DDR, read by the select after the
    # caller's `global_barrier`, which fences only its last arriver: each HVX
    # thread drains its own stores.
    if hvx:
        _syncht()


def qsa_block_score_npu_dispatch[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    use_hmx: Bool = True,
](
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    block_keys: Pointer[Float16, MutUnsafeAnyOrigin],
    query_positions: Pointer[Int32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    out_cols: Int,
    batch_size: Int,
    max_blocks: Int,
    inv_scale: Float32,
    ctx: DeviceContext,
) raises:
    comptime if use_hmx:
        var compiled = ctx.compile_function[
            qsa_block_score_npu_hmx[
                num_heads,
                head_dim,
                ratio,
                QSA_SCORE_HMX_KEY_TILE,
                DRAGONFLY_NUM_CORES,
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            compiled,
            scores,
            q,
            block_keys,
            query_positions,
            input_row_offsets,
            out_cols,
            batch_size,
            max_blocks,
            inv_scale,
        )
    else:
        var compiled = ctx.compile_function[
            qsa_block_score_npu[
                num_heads,
                head_dim,
                ratio,
                QSA_SCORE_KEY_TILE,
                DRAGONFLY_NUM_CORES,
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            compiled,
            scores,
            q,
            block_keys,
            query_positions,
            input_row_offsets,
            out_cols,
            batch_size,
            max_blocks,
            inv_scale,
        )
