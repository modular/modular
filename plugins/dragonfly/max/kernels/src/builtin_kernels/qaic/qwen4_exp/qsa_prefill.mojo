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
"""Prefill stages of the Qwen3.8 QSA layer on Dragonfly (`QSA_PREFILL_DESIGN.md`,
sections 4.2 and 4.3): the fused block score and selection, `S4'`."""

from std.math import align_up, ceildiv, iota
from std.memory import stack_allocation

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_crouton_matmul_16b,
    hmx_crouton_size_in_bytes,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from qaic_max.sync import (
    _syncht,
    sync_hvx_and_dma_threads,
    sync_hvx_and_hmx_threads,
    sync_hvx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_hmx,
    num_hvx_threads,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    hmx_thread_id,
)
from qaic_max.vtcm import VTCMAllocator

from ..attention.msa_indexer_ops import I32x32, _hsum, _word0
from ..attention.qsa.compress_keys import (
    _qsa_cache_row,
    _qsa_cache_row_i8,
    _qsa_scale_row,
)
from ..attention.qsa.store_index_key import _qsa_batch_of
from ..glm53.dsa_decode_core import _vt
from ..glm53.indexer import F16Ptr, I32Ptr, I8Ptr, U32Ptr
from ..rope_split_store import (
    VW,
    has_rope_base,
    _quant_store_i8_mxblock,
    _rope_one_head,
    mxint8_block,
)
from .qsa_stages import _rms_head
from ..attention.qsa.block_score import (
    QSA_SCORE_DMA_THREAD,
    _qsa_count_work_tiles,
    _qsa_find_work_tile,
    _qsa_hmx_lhs_to_crouton,
    _qsa_hmx_output_to_row_major,
    _qsa_hmx_rhs_to_crouton,
    _qsa_hmx_score_row,
    _qsa_visible_blocks,
)
from ..utils import DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from ..kv_cache.row_map import RowRunMap
from qaic_max.dma import DMAOps
from qaic_max.mapping import DeferredBuffer
from ..state_space.deferred_state import deferred_pool

comptime _WORKERS: Int = HVX_BESIDE_HMX
"""HVX threads that run beside the active HMX thread."""
comptime _HMX_MASK: Int = ((1 << _WORKERS) - 1) | (1 << Int(hmx_thread_id()))
comptime _DMA_MASK: Int = ((1 << _WORKERS) - 1) | (
    1 << Int(QSA_SCORE_DMA_THREAD)
)


@always_inline
def _sync_workers_hmx(thread_id: UInt32):
    comptime if _WORKERS == num_hvx_threads():
        sync_hvx_and_hmx_threads(thread_id)
    else:
        sync_threads[_HMX_MASK, long_pause=False, name="_qsa_prefill_hvx_hmx"](
            thread_id
        )


@always_inline
def _sync_workers_hvx(thread_id: UInt32):
    comptime if _WORKERS == num_hvx_threads():
        sync_hvx_threads(thread_id)
    else:
        sync_threads[
            (1 << _WORKERS) - 1, long_pause=False, name="_qsa_prefill_hvx"
        ](thread_id)


@always_inline
def _sync_workers_dma(thread_id: UInt32):
    comptime if _WORKERS == num_hvx_threads():
        sync_hvx_and_dma_threads(thread_id)
    else:
        sync_threads[_DMA_MASK, name="_qsa_prefill_hvx_dma"](thread_id)


comptime QSA_V3_QROWS: Int = 8
"""Query rows of one score tile: with 4 index heads, the 32 rows of an HMX
tile."""
comptime QSA_V3_KEY_TILE: Int = 256
"""Pooled blocks per HMX key tile of the fused score (bit-equal to the
production tile, K4, and faster)."""
comptime QSA_V3_PAGES: Int = 64
"""Bitmap words per row: 128-key pages a launch can see, `8192 / 128`: the
context of the resident V3 prefill. Past it the host picks the streaming body
(`QSA_V3_LONG_PAGES`); resident key tiles grow with this."""
comptime QSA_V3_LONG_PAGES: Int = 1024
"""Bitmap words per row of the streaming V3 prefill, `131072 / 128`; at most
2048 (262144 tokens), the 2051-word selection row the bitmap overlays."""
comptime QSA_V3_GROUP_MAX: Int = 16
"""Most query tiles one core of the streaming body scores per key sweep."""
comptime QSA_V3_MAX_ROWS: Int = 8192
"""Rows of one prefill launch (`_MAX_FORWARD_TOKENS`): the VTCM positions
buffer holds this many."""
comptime QSA_ROW_LUT_WORDS: Int = 4096
"""Words of the index page table (`batch * lut_stride`) a Worker of
`qsa_prefill_row_stage` keeps in VTCM; the host enables the stage only when
the launch's table fits."""
comptime _ROW_TILE: Int = 16
"""Rows of one tile of `qsa_prefill_row_stage`."""
comptime _ROW_BASE: Int = 4096
"""First VTCM byte of the row stage, past the HMX bias init."""
comptime _META_WORDS: Int = 128
"""VTCM words of the sequence tables: `row_offsets` at 0 (`batch + 1`
words), `pool_rows` at 64 (`batch` words); batch is at most 32."""
comptime _META_POOL: Int = 64


@inline(.always)
def _count_cmp[
    gt: Bool
](
    keys: Pointer[Int32, MutUnsafeAnyOrigin],
    nvec: Int,
    bound: Int,
    stg: Pointer[Int32, MutUnsafeUntrackedOrigin],
) -> Int:
    """The keys of `keys[0, 32 nvec)` that are `>= bound` (or `> bound` with
    `gt`)."""
    var bv = I32x32(Int32(bound))
    var acc = I32x32(0)
    for v in range(nvec):
        var k = keys.unsafe_load[width=32, alignment=128](v * 32)
        comptime if gt:
            acc += k.gt(bv).select(I32x32(1), I32x32(0))
        else:
            acc += k.ge(bv).select(I32x32(1), I32x32(0))
    return _word0(_hsum(acc), stg)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_select_bits_row[
    NW: Int, block_topk: Int
](
    keys: Pointer[Int32, MutUnsafeAnyOrigin],
    blocks: Int,
    tail: Int,
    words: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """One query row's selection bitmap `words[0, NW)` from its fp32 scores
    (read as int32 keys) in `keys[0, blocks)`."""
    var stg = stack_allocation[32, Int32, alignment=128]()
    var lanes = iota[DType.int32, 32]()
    if blocks <= block_topk:
        for v in range(NW):
            words.unsafe_offset(v)[] = UInt32(0xFFFFFFFF)
        return
    for v in range(NW):
        words.unsafe_offset(v)[] = UInt32(0)
    var nvec = ceildiv(blocks, 32)
    for v in range(nvec):
        var k = keys.unsafe_load[width=32, alignment=128](v * 32)
        keys.unsafe_store[alignment=128](
            v * 32,
            lanes.lt(I32x32(Int32(blocks - v * 32))).select(k, I32x32(-1)),
        )
    var t = 0
    for bit in range(30, -1, -1):
        var cand = t | (1 << bit)
        if _count_cmp[False](keys, nvec, cand, stg) >= block_topk:
            t = cand
    var remaining = block_topk - _count_cmp[True](keys, nvec, t, stg)
    var tv = I32x32(Int32(t))
    var lane_bit = I32x32(1) << lanes
    for v in range(nvec):
        var k = keys.unsafe_load[width=32, alignment=128](v * 32)
        var w = _word0(_hsum(k.gt(tv).select(lane_bit, I32x32(0))), stg)
        if remaining > 0:
            var eqm = k.eq(tv)
            var n_eq = _word0(_hsum(eqm.select(I32x32(1), I32x32(0))), stg)
            if n_eq > 0:
                var w_eq = _word0(_hsum(eqm.select(lane_bit, I32x32(0))), stg)
                if n_eq <= remaining:
                    w = w | w_eq
                    remaining -= n_eq
                else:
                    var m = w_eq & 0xFFFFFFFF
                    var kept = 0
                    for _ in range(remaining):
                        var low = m & (-m)
                        kept = kept | low
                        m = m ^ low
                    w = w | kept
                    remaining = 0
        words.unsafe_offset(v)[] = UInt32(w & 0xFFFFFFFF)
    if tail != 0 and (blocks >> 5) < NW:
        var wi = blocks >> 5
        words.unsafe_offset(wi)[] = words.unsafe_offset(wi)[] | UInt32(
            1 << (blocks & 31)
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_fill_ones(
    dst: Pointer[UInt32, MutUnsafeAnyOrigin], n_vec: Int, thread_id: UInt32
):
    """Fills `n_vec` vectors of `dst` with all-ones words, strided over the
    HVX threads."""
    var ones = I32x32(-1)
    for v in range(Int(thread_id), n_vec, _WORKERS):
        dst.unsafe_bitcast[Int32]().unsafe_store[alignment=128](v * 32, ones)


@inline(.never)
def qsa_score_select_prefill_body[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    num_cores: Int,
    selection_pages: Int,
    block_topk: Int = 512,
    key_tile: Int = QSA_V3_KEY_TILE,
    max_rows: Int = QSA_V3_MAX_ROWS,
    DEFERRED: Bool = False,
](
    sel_bits: Pointer[UInt32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    pool: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    positions: Pointer[Int32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_rows: Int,
    batch_size: Int,
    max_blocks: Int,
    pool_stride: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """`sel_bits [total_rows, selection_pages]` for the prefill rows: the block
    scores of `q` (the indexer's roped queries `[rows, num_heads, head_dim]`)
    against the pooled keys `pool [pool rows, pool_stride, head_dim]`."""
    comptime QR = QSA_V3_QROWS
    comptime NWK = _WORKERS
    comptime NW = selection_pages
    comptime HMX_ROWS = QR * num_heads
    comptime SR = NW * 32 + 32
    comptime MAX_KEYS = NW * 32
    comptime MAX_TILES = ceildiv(MAX_KEYS, key_tile)
    comptime assert ratio == 4, "one bitmap bit is 4 keys"
    comptime assert HMX_ROWS <= 32, "a query tile fits one HMX tile"
    comptime assert (QR * NW) % 32 == 0, "the ones tile is whole vectors"
    comptime assert head_dim % 32 == 0, "whole crouton columns"
    comptime q_raw_bytes = HMX_ROWS * head_dim * 2
    comptime q_cr_bytes = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(HMX_ROWS, head_dim))
    )
    comptime key_raw_tile = key_tile * head_dim * 2
    comptime key_cr_tile = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(key_tile, head_dim))
    )
    comptime out_cr_bytes = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(HMX_ROWS, key_tile))
    )
    comptime out_rm_bytes = HMX_ROWS * key_tile * 2
    comptime bits_bytes = QR * NW * 4
    comptime resident_bytes = (
        _META_WORDS * 4
        + max_rows * 4
        + 2 * q_raw_bytes
        + q_cr_bytes
        + MAX_TILES * (key_raw_tile + key_cr_tile)
        + 2 * out_cr_bytes
        + out_rm_bytes
        + QR * SR * 4
        + 3 * bits_bytes
        + 16 * HMX_ALIGNMENT
    )
    comptime assert (
        resident_bytes + 256 * 1024 <= DRAGONFLY_VTCM_BYTES
    ), "the fused score and select does not fit VTCM"

    var thread_id = UInt32(npu_thread_idx())
    var tid = Int(thread_id)
    var hvx = tid < _WORKERS
    var hmx = is_hmx(tid)
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not (hvx or hmx or dma):
        return
    # A deferred pool (a handle in `pool`) is mapped by the DMA thread.
    var pool_map = RowRunMap[DType.float16](
        deferred_pool[DType.float16](pool, pool_elems)
    )
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores:
        return

    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    var meta = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](_META_WORDS)
    var pos_v = vtcm.alloc[Int32, alignment=HVX_VECTOR_SIZE](max_rows)
    var q_raw0 = vtcm.alloc[alignment=HMX_ALIGNMENT](q_raw_bytes)
    var q_raw1 = vtcm.alloc[alignment=HMX_ALIGNMENT](q_raw_bytes)
    var q_cr_buf = vtcm.alloc[alignment=HMX_ALIGNMENT](q_cr_bytes)
    var key_raw = vtcm.alloc[alignment=HMX_ALIGNMENT](MAX_TILES * key_raw_tile)
    var key_cr = vtcm.alloc[alignment=HMX_ALIGNMENT](MAX_TILES * key_cr_tile)
    var out_cr0 = vtcm.alloc[alignment=HMX_ALIGNMENT](out_cr_bytes)
    var out_cr1 = vtcm.alloc[alignment=HMX_ALIGNMENT](out_cr_bytes)
    var out_rm = vtcm.alloc[alignment=HMX_ALIGNMENT](out_rm_bytes)
    var srow = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](QR * SR)
    var bits0 = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)
    var bits1 = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)
    var ones = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)

    if hmx:
        _ = hmx_matmul_bias_init_16b()
    # Sequence tables and every row's position into VTCM, one wait.
    if dma:
        var h_ro = DMAOps.submit_linear_copy(
            thread_id,
            row_offsets.unsafe_bitcast[UInt8](),
            (batch_size + 1) * 4,
            meta.unsafe_bitcast[UInt8](),
            0,
        )
        var h_pr = DMAOps.submit_linear_copy(
            thread_id,
            pool_rows.unsafe_bitcast[UInt8](),
            batch_size * 4,
            meta.unsafe_offset(_META_POOL).unsafe_bitcast[UInt8](),
            0,
        )
        var h_pos = DMAOps.submit_linear_copy(
            thread_id,
            positions.unsafe_bitcast[UInt8](),
            total_rows * 4,
            pos_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_ro)
        _ = DMAOps.wait(h_pr)
        _ = DMAOps.wait(h_pos)
    if hvx:
        _qsa_fill_ones(ones, (QR * NW) // 32, thread_id)
    if hvx or dma:
        _sync_workers_dma(thread_id)
    # The HMX thread is outside the DMA barrier, so it needs its own ordering
    # after the table load before it walks the tiles.
    if hvx or hmx:
        _sync_workers_hmx(thread_id)

    var tiles_total = _qsa_count_work_tiles[QR](meta, batch_size)
    var q_flat_full = hmx_flat_dims_yd(HMX_ROWS, head_dim)
    var key_seq = -1
    var key_res = 0
    var h_q = UInt32(0)
    var h_out0 = UInt32(0)
    var h_out1 = UInt32(0)
    var t = core
    var j = 0

    # The first query tile's rows under the sequence tables' barrier.
    if dma and t < tiles_total:
        var s0, rb0, rc0 = _qsa_find_work_tile[QR](t, meta, batch_size)
        h_q = DMAOps.submit_linear_copy(
            thread_id,
            q.unsafe_offset(rb0 * num_heads * head_dim).unsafe_bitcast[UInt8](),
            rc0 * num_heads * head_dim * 2,
            q_raw0,
            0,
        )
        _ = s0

    while t < tiles_total:
        var slot = j & 1
        var seq: Int
        var row_begin: Int
        var row_count: Int
        seq, row_begin, row_count = _qsa_find_work_tile[QR](t, meta, batch_size)
        var q_raw = q_raw0 if slot == 0 else q_raw1
        var bits = bits0 if slot == 0 else bits1

        # This tile's rows have landed; the bitmap store that used this
        # slot's staging two tiles ago is done.
        if dma:
            _ = DMAOps.wait(h_q)
            if j >= 2:
                if slot == 0:
                    _ = DMAOps.wait(h_out0)
                else:
                    _ = DMAOps.wait(h_out1)
        if hvx or dma:
            _sync_workers_dma(thread_id)
        # The next tile's rows load under this one.
        var tn = t + cores
        if dma and tn < tiles_total:
            var sn, rbn, rcn = _qsa_find_work_tile[QR](tn, meta, batch_size)
            h_q = DMAOps.submit_linear_copy(
                thread_id,
                q.unsafe_offset(rbn * num_heads * head_dim).unsafe_bitcast[
                    UInt8
                ](),
                rcn * num_heads * head_dim * 2,
                q_raw1 if slot == 0 else q_raw0,
                0,
            )
            _ = sn

        var last_blocks = _qsa_visible_blocks[ratio](
            Int(pos_v.unsafe_offset(row_begin + row_count - 1)[]), max_blocks
        )
        if last_blocks <= block_topk:
            # Every row of the tile selects its whole prefix: all ones.
            if dma:
                var hh = DMAOps.submit_linear_copy(
                    thread_id,
                    ones.unsafe_bitcast[UInt8](),
                    row_count * NW * 4,
                    sel_bits.unsafe_offset(row_begin * NW).unsafe_bitcast[
                        UInt8
                    ](),
                    0,
                )
                if slot == 0:
                    h_out0 = hh
                else:
                    h_out1 = hh
            t += cores
            j += 1
            continue

        # Resident pooled keys of this sequence, on demand up to the key tile
        # of this core's last query tile of the sequence (one load per
        # sequence per core).
        if seq != key_seq:
            key_seq = seq
            key_res = 0
        var need_tiles = ceildiv(last_blocks, key_tile)
        if key_res < need_tiles:
            var tt = t
            var tl_seq: Int
            var tl_rb: Int
            var tl_rc: Int
            while tt + cores < tiles_total:
                var nxt = _qsa_find_work_tile[QR](tt + cores, meta, batch_size)
                if nxt[0] != seq:
                    break
                tt += cores
            tl_seq, tl_rb, tl_rc = _qsa_find_work_tile[QR](tt, meta, batch_size)
            var horizon = min(
                ceildiv(
                    _qsa_visible_blocks[ratio](
                        Int(pos_v.unsafe_offset(tl_rb + tl_rc - 1)[]),
                        max_blocks,
                    ),
                    key_tile,
                ),
                MAX_TILES,
            )
            var key_row = Int(meta.unsafe_offset(_META_POOL + seq)[])
            if dma:
                var pool_src = pool
                var pool_row0 = key_row * pool_stride
                var pool_first = 0
                comptime if DEFERRED:
                    var b0 = key_res * key_tile
                    var span = (min(horizon * key_tile, max_blocks) - b0) * (
                        head_dim
                    )
                    pool_src = Pointer[Float16, MutUnsafeAnyOrigin](
                        unsafe_from_address=pool_map.address(
                            UInt64(pool_row0 + b0) * UInt64(head_dim),
                            span,
                            span,
                        )
                    )
                    pool_row0 = 0
                    pool_first = b0
                for kt in range(key_res, horizon):
                    var begin = kt * key_tile
                    var cnt = min(key_tile, max_blocks - begin)
                    var hk = DMAOps.submit_linear_copy(
                        thread_id,
                        pool_src.unsafe_offset(
                            (pool_row0 + begin - pool_first) * head_dim
                        ).unsafe_bitcast[UInt8](),
                        cnt * head_dim * 2,
                        key_raw.unsafe_offset(kt * key_raw_tile),
                        1,
                    )
                    # Every handle is waited: an unwaited one is never released.
                    _ = DMAOps.wait(hk)
                comptime if DEFERRED:
                    pool_map.release()
            if hvx or dma:
                _sync_workers_dma(thread_id)
            if hvx:
                for kt in range(key_res, horizon):
                    var cnt = min(key_tile, max_blocks - kt * key_tile)
                    var wt_dims = QAicHMXDims(
                        n_dim=Int32(1),
                        x_dim=Int32(head_dim),
                        y_dim=Int32(cnt),
                        d_dim=Int32(0),
                        elem_size=Int32(0),
                    )
                    _qsa_hmx_rhs_to_crouton(
                        thread_id,
                        key_cr.unsafe_offset(kt * key_cr_tile),
                        key_raw.unsafe_offset(kt * key_raw_tile),
                        wt_dims,
                    )
            if hvx or hmx:
                _sync_workers_hmx(thread_id)
            key_res = horizon

        # The query tile as an HMX left operand.
        var q_flat = hmx_flat_dims_yd(row_count * num_heads, head_dim)
        var q_cr = hmx_crouton_dims_from_flat(q_flat)
        if hvx:
            _qsa_hmx_lhs_to_crouton(thread_id, q_cr_buf, q_raw, q_cr, q_flat)
        if hvx or hmx:
            _sync_workers_hmx(thread_id)

        # HMX multiplies key tile `step` while the HVX threads convert and
        # reduce tile `step - 1` into the fp32 score rows.
        for step in range(need_tiles + 1):
            if hmx and step < need_tiles:
                var cnt = min(key_tile, max_blocks - step * key_tile)
                var dims = HMXMatmulDims(row_count * num_heads, cnt, head_dim)
                _ = hmx_crouton_matmul_16b(
                    out_cr0 if (step & 1) == 0 else out_cr1,
                    q_cr_buf,
                    key_cr.unsafe_offset(step * key_cr_tile),
                    Pointer(to=dims),
                    clear_acc=True,
                    write_dst=True,
                )
            if hvx and step >= 1:
                var kt = step - 1
                var cnt = min(key_tile, max_blocks - kt * key_tile)
                var out_flat = hmx_flat_dims_yd(row_count * num_heads, cnt)
                var out_cr = hmx_crouton_dims_from_flat(out_flat)
                _qsa_hmx_output_to_row_major(
                    thread_id,
                    out_rm,
                    out_cr0 if (kt & 1) == 0 else out_cr1,
                    out_flat,
                    out_cr,
                )
                _sync_workers_hvx(thread_id)
                for lr in range(tid, row_count, NWK):
                    _qsa_hmx_score_row(
                        out_rm.unsafe_bitcast[Float16](),
                        srow,
                        lr,
                        lr,
                        num_heads,
                        cnt,
                        kt * key_tile,
                        SR,
                        inv_scale,
                    )
            if hvx or hmx:
                _sync_workers_hmx(thread_id)

        # Each HVX thread selects its rows into the staging bitmap.
        if hvx:
            for lr in range(tid, row_count, NWK):
                var pos = Int(pos_v.unsafe_offset(row_begin + lr)[])
                var blocks = _qsa_visible_blocks[ratio](pos, max_blocks)
                var tail = 0
                if blocks == (pos + 1) // ratio:
                    tail = (pos + 1) - blocks * ratio
                _qsa_select_bits_row[NW, block_topk](
                    srow.unsafe_offset(lr * SR).unsafe_bitcast[Int32](),
                    blocks,
                    tail,
                    bits.unsafe_offset(lr * NW),
                )
        if hvx or dma:
            _sync_workers_dma(thread_id)
        if dma:
            var hb = DMAOps.submit_linear_copy(
                thread_id,
                bits.unsafe_bitcast[UInt8](),
                row_count * NW * 4,
                sel_bits.unsafe_offset(row_begin * NW).unsafe_bitcast[UInt8](),
                0,
            )
            if slot == 0:
                h_out0 = hb
            else:
                h_out1 = hb
        t += cores
        j += 1

    # The bitmaps leave VTCM before the caller's barrier.
    if dma:
        if j >= 1:
            _ = DMAOps.wait(h_out0)
        if j >= 2:
            _ = DMAOps.wait(h_out1)
    if hvx:
        _syncht()


@always_inline
def _v3_multiply(
    out_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    q_cr_tile: Pointer[UInt8, MutUnsafeAnyOrigin],
    key_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_count: Int,
    cnt: Int,
    num_heads: Int,
    head_dim: Int,
):
    """The HMX thread's product of one query tile and one key tile."""
    var dims = HMXMatmulDims(row_count * num_heads, cnt, head_dim)
    _ = hmx_crouton_matmul_16b(
        out_cr,
        q_cr_tile,
        key_cr,
        Pointer(to=dims),
        clear_acc=True,
        write_dst=True,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _v3_reduce[
    num_heads: Int, SR: Int, NWK: Int
](
    thread_id: UInt32,
    out_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    out_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    srow: Pointer[Float32, MutUnsafeAnyOrigin],
    row_count: Int,
    cnt: Int,
    key_begin: Int,
    inv_scale: Float32,
):
    """The HVX threads' reduction of one product into the fp32 score rows."""
    var out_flat = hmx_flat_dims_yd(row_count * num_heads, cnt)
    var out_cr_d = hmx_crouton_dims_from_flat(out_flat)
    _qsa_hmx_output_to_row_major(thread_id, out_rm, out_cr, out_flat, out_cr_d)
    _sync_workers_hvx(thread_id)
    for lr in range(Int(thread_id), row_count, NWK):
        _qsa_hmx_score_row(
            out_rm.unsafe_bitcast[Float16](),
            srow,
            lr,
            lr,
            num_heads,
            cnt,
            key_begin,
            SR,
            inv_scale,
        )


@inline(.never)
def qsa_score_select_prefill_stream_body[
    num_heads: Int,
    head_dim: Int,
    ratio: Int,
    num_cores: Int,
    selection_pages: Int,
    block_topk: Int = 512,
    key_tile: Int = QSA_V3_KEY_TILE,
    max_rows: Int = QSA_V3_MAX_ROWS,
    DEFERRED: Bool = False,
](
    sel_bits: Pointer[UInt32, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    pool: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    positions: Pointer[Int32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_rows: Int,
    batch_size: Int,
    max_blocks: Int,
    pool_stride: Int,
    inv_scale: Float32,
    pool_elems: Int = 0,
):
    """`qsa_score_select_prefill_body` for any context up to `32 *
    selection_pages` blocks: each core scores a group of query tiles per sweep
    of the pooled keys, which stream through a two-slot VTCM ring."""
    comptime QR = QSA_V3_QROWS
    comptime NWK = _WORKERS
    comptime NW = selection_pages
    comptime HMX_ROWS = QR * num_heads
    comptime SR = NW * 32 + 32
    comptime MAX_TILES = ceildiv(NW * 32, key_tile)
    comptime assert ratio == 4, "one bitmap bit is 4 keys"
    comptime assert HMX_ROWS <= 32, "a query tile fits one HMX tile"
    comptime assert (QR * NW) % 32 == 0, "the ones tile is whole vectors"
    comptime assert head_dim % 32 == 0, "whole crouton columns"
    comptime assert (NW * 32) % key_tile == 0, "whole key tiles"
    comptime q_raw_bytes = HMX_ROWS * head_dim * 2
    comptime q_cr_bytes = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(HMX_ROWS, head_dim))
    )
    comptime q_cr_stride = align_up(q_cr_bytes, HMX_ALIGNMENT)
    comptime key_raw_tile = key_tile * head_dim * 2
    comptime key_cr_tile = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(key_tile, head_dim))
    )
    comptime out_cr_bytes = hmx_crouton_size_in_bytes(
        hmx_crouton_dims_from_flat(hmx_flat_dims_yd(HMX_ROWS, key_tile))
    )
    comptime out_rm_bytes = HMX_ROWS * key_tile * 2
    comptime bits_bytes = QR * NW * 4
    comptime fixed_bytes = (
        _META_WORDS * 4
        + max_rows * 4
        + 2 * key_raw_tile
        + key_cr_tile
        + 2 * out_cr_bytes
        + out_rm_bytes
        + 3 * bits_bytes
        + 16 * HMX_ALIGNMENT
    )
    comptime tile_bytes = QR * SR * 4 + q_raw_bytes + q_cr_stride
    # Half the VTCM bounds the group, so the target's size sets its depth.
    comptime GR = max(
        1,
        min(
            QSA_V3_GROUP_MAX,
            (DRAGONFLY_VTCM_BYTES // 2 - fixed_bytes) // tile_bytes,
        ),
    )
    comptime assert (
        fixed_bytes + tile_bytes + 256 * 1024 <= DRAGONFLY_VTCM_BYTES
    ), "one query tile of the streaming score and select does not fit VTCM"

    var thread_id = UInt32(npu_thread_idx())
    var tid = Int(thread_id)
    var hvx = tid < _WORKERS
    var hmx = is_hmx(tid)
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not (hvx or hmx or dma):
        return
    # A deferred pool (a handle in `pool`) is mapped by the DMA thread.
    var pool_map = RowRunMap[DType.float16](
        deferred_pool[DType.float16](pool, pool_elems)
    )
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores:
        return

    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    var meta = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](_META_WORDS)
    var pos_v = vtcm.alloc[Int32, alignment=HVX_VECTOR_SIZE](max_rows)
    var q_raw = vtcm.alloc[alignment=HMX_ALIGNMENT](GR * q_raw_bytes)
    var q_cr = vtcm.alloc[alignment=HMX_ALIGNMENT](GR * q_cr_stride)
    var key_raw = vtcm.alloc[alignment=HMX_ALIGNMENT](2 * key_raw_tile)
    var key_cr = vtcm.alloc[alignment=HMX_ALIGNMENT](key_cr_tile)
    var out_cr0 = vtcm.alloc[alignment=HMX_ALIGNMENT](out_cr_bytes)
    var out_cr1 = vtcm.alloc[alignment=HMX_ALIGNMENT](out_cr_bytes)
    var out_rm = vtcm.alloc[alignment=HMX_ALIGNMENT](out_rm_bytes)
    var srow = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](GR * QR * SR)
    var bits0 = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)
    var bits1 = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)
    var ones = vtcm.alloc[UInt32, alignment=HVX_VECTOR_SIZE](QR * NW)
    var rb_a = stack_allocation[GR, Int32, alignment=128]()
    var rc_a = stack_allocation[GR, Int32, alignment=128]()

    if hmx:
        _ = hmx_matmul_bias_init_16b()
    if dma:
        var h_ro = DMAOps.submit_linear_copy(
            thread_id,
            row_offsets.unsafe_bitcast[UInt8](),
            (batch_size + 1) * 4,
            meta.unsafe_bitcast[UInt8](),
            0,
        )
        var h_pr = DMAOps.submit_linear_copy(
            thread_id,
            pool_rows.unsafe_bitcast[UInt8](),
            batch_size * 4,
            meta.unsafe_offset(_META_POOL).unsafe_bitcast[UInt8](),
            0,
        )
        var h_pos = DMAOps.submit_linear_copy(
            thread_id,
            positions.unsafe_bitcast[UInt8](),
            total_rows * 4,
            pos_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_ro)
        _ = DMAOps.wait(h_pr)
        _ = DMAOps.wait(h_pos)
    if hvx:
        _qsa_fill_ones(ones, (QR * NW) // 32, thread_id)
    if hvx or dma:
        _sync_workers_dma(thread_id)
    # As in `qsa_score_select_prefill_body`: the HMX thread reads the table.
    if hvx or hmx:
        _sync_workers_hmx(thread_id)

    var tiles_total = _qsa_count_work_tiles[QR](meta, batch_size)
    var h_out0 = UInt32(0)
    var h_out1 = UInt32(0)
    var t = core
    var j = 0

    while t < tiles_total:
        var seq, row_begin, row_count = _qsa_find_work_tile[QR](
            t, meta, batch_size
        )
        var last_blocks = _qsa_visible_blocks[ratio](
            Int(pos_v.unsafe_offset(row_begin + row_count - 1)[]), max_blocks
        )
        if last_blocks <= block_topk:
            # Every row of the tile selects its whole prefix: all ones.
            if dma:
                if j >= 2:
                    _ = DMAOps.wait(h_out0 if (j & 1) == 0 else h_out1)
                var hh = DMAOps.submit_linear_copy(
                    thread_id,
                    ones.unsafe_bitcast[UInt8](),
                    row_count * NW * 4,
                    sel_bits.unsafe_offset(row_begin * NW).unsafe_bitcast[
                        UInt8
                    ](),
                    0,
                )
                if (j & 1) == 0:
                    h_out0 = hh
                else:
                    h_out1 = hh
            t += cores
            j += 1
            continue

        # This core's next tiles of the sequence, up to one group (positions
        # rise within a sequence, so each has more than `block_topk` blocks).
        var gn = 0
        var tg = t
        while gn < GR and tg < tiles_total:
            var sg, rbg, rcg = _qsa_find_work_tile[QR](tg, meta, batch_size)
            if sg != seq:
                break
            rb_a.unsafe_offset(gn)[] = Int32(rbg)
            rc_a.unsafe_offset(gn)[] = Int32(rcg)
            gn += 1
            tg += cores
        var nk = min(
            ceildiv(
                _qsa_visible_blocks[ratio](
                    Int(
                        pos_v.unsafe_offset(
                            Int(rb_a.unsafe_offset(gn - 1)[])
                            + Int(rc_a.unsafe_offset(gn - 1)[])
                            - 1
                        )[]
                    ),
                    max_blocks,
                ),
                key_tile,
            ),
            MAX_TILES,
        )
        var key_row = Int(meta.unsafe_offset(_META_POOL + seq)[])

        # The group's query tiles as HMX left operands: one handle, on the
        # last copy, whose wait covers the batch (`_row_dma`).
        if dma:
            var h_q = UInt32(0)
            for g in range(gn):
                h_q = _row_dma(
                    tid,
                    Int(q_raw) + g * q_raw_bytes,
                    Int(q)
                    + Int(rb_a.unsafe_offset(g)[]) * num_heads * head_dim * 2,
                    Int(rc_a.unsafe_offset(g)[]) * num_heads * head_dim * 2,
                    g == gn - 1,
                )
            _ = DMAOps.wait(h_q)
        # The first key tile loads under the Q conversion.
        var h_k = UInt32(0)
        var pool_src = pool
        var pool_row0 = key_row * pool_stride
        comptime if DEFERRED:
            if dma:
                var span = min(nk * key_tile, max_blocks) * head_dim
                pool_src = Pointer[Float16, MutUnsafeAnyOrigin](
                    unsafe_from_address=pool_map.address(
                        UInt64(pool_row0) * UInt64(head_dim), span, span
                    )
                )
                pool_row0 = 0
        if dma:
            h_k = DMAOps.submit_linear_copy(
                thread_id,
                pool_src.unsafe_offset(pool_row0 * head_dim).unsafe_bitcast[
                    UInt8
                ](),
                min(key_tile, max_blocks) * head_dim * 2,
                key_raw,
                1,
            )
        if hvx or dma:
            _sync_workers_dma(thread_id)
        if hvx:
            for g in range(gn):
                var q_flat = hmx_flat_dims_yd(
                    Int(rc_a.unsafe_offset(g)[]) * num_heads, head_dim
                )
                var q_cr_d = hmx_crouton_dims_from_flat(q_flat)
                _qsa_hmx_lhs_to_crouton(
                    thread_id,
                    q_cr.unsafe_offset(g * q_cr_stride),
                    q_raw.unsafe_offset(g * q_raw_bytes),
                    q_cr_d,
                    q_flat,
                )
        if hvx or hmx:
            _sync_workers_hmx(thread_id)

        # Key tile `kt` is multiplied by every query tile of the group while
        # the HVX threads reduce the previous product; one product stays
        # pending between steps, drained after the sweep.
        var buf = 0
        var pend_kt = -1
        var pend_g = 0
        var pend_buf = 0
        for kt in range(nk):
            var cnt = min(key_tile, max_blocks - kt * key_tile)
            if dma:
                _ = DMAOps.wait(h_k)
            if hvx or dma:
                _sync_workers_dma(thread_id)
            if dma and kt + 1 < nk:
                var begin = (kt + 1) * key_tile
                h_k = DMAOps.submit_linear_copy(
                    thread_id,
                    pool_src.unsafe_offset(
                        (pool_row0 + begin) * head_dim
                    ).unsafe_bitcast[UInt8](),
                    min(key_tile, max_blocks - begin) * head_dim * 2,
                    key_raw.unsafe_offset(((kt + 1) & 1) * key_raw_tile),
                    1,
                )
            if hvx:
                var wt_dims = QAicHMXDims(
                    n_dim=Int32(1),
                    x_dim=Int32(head_dim),
                    y_dim=Int32(cnt),
                    d_dim=Int32(0),
                    elem_size=Int32(0),
                )
                _qsa_hmx_rhs_to_crouton(
                    thread_id,
                    key_cr,
                    key_raw.unsafe_offset((kt & 1) * key_raw_tile),
                    wt_dims,
                )
            if hvx or hmx:
                _sync_workers_hmx(thread_id)
            for g in range(gn):
                if hmx:
                    _v3_multiply(
                        out_cr0 if buf == 0 else out_cr1,
                        q_cr.unsafe_offset(g * q_cr_stride),
                        key_cr,
                        Int(rc_a.unsafe_offset(g)[]),
                        cnt,
                        num_heads,
                        head_dim,
                    )
                if hvx and pend_kt >= 0:
                    _v3_reduce[num_heads, SR, NWK](
                        thread_id,
                        out_rm,
                        out_cr0 if pend_buf == 0 else out_cr1,
                        srow.unsafe_offset(pend_g * QR * SR),
                        Int(rc_a.unsafe_offset(pend_g)[]),
                        min(key_tile, max_blocks - pend_kt * key_tile),
                        pend_kt * key_tile,
                        inv_scale,
                    )
                if hvx or hmx:
                    _sync_workers_hmx(thread_id)
                pend_kt = kt
                pend_g = g
                pend_buf = buf
                buf = 1 - buf
        # Every key tile's DMA was waited at the top of its step.
        comptime if DEFERRED:
            if dma:
                pool_map.release()
        if hvx and pend_kt >= 0:
            _v3_reduce[num_heads, SR, NWK](
                thread_id,
                out_rm,
                out_cr0 if pend_buf == 0 else out_cr1,
                srow.unsafe_offset(pend_g * QR * SR),
                Int(rc_a.unsafe_offset(pend_g)[]),
                min(key_tile, max_blocks - pend_kt * key_tile),
                pend_kt * key_tile,
                inv_scale,
            )
        if hvx or hmx:
            _sync_workers_hmx(thread_id)

        # Each tile's rows select into a staging bitmap; its store is waited
        # when the staging is reused two tiles later.
        for g in range(gn):
            var bits = bits0 if (j & 1) == 0 else bits1
            if dma and j >= 2:
                _ = DMAOps.wait(h_out0 if (j & 1) == 0 else h_out1)
            if hvx or dma:
                _sync_workers_dma(thread_id)
            if hvx:
                for lr in range(tid, Int(rc_a.unsafe_offset(g)[]), NWK):
                    var pos = Int(
                        pos_v.unsafe_offset(Int(rb_a.unsafe_offset(g)[]) + lr)[]
                    )
                    var blocks = _qsa_visible_blocks[ratio](pos, max_blocks)
                    var tail = 0
                    if blocks == (pos + 1) // ratio:
                        tail = (pos + 1) - blocks * ratio
                    _qsa_select_bits_row[NW, block_topk](
                        srow.unsafe_offset((g * QR + lr) * SR).unsafe_bitcast[
                            Int32
                        ](),
                        blocks,
                        tail,
                        bits.unsafe_offset(lr * NW),
                    )
            if hvx or dma:
                _sync_workers_dma(thread_id)
            if dma:
                var hb = DMAOps.submit_linear_copy(
                    thread_id,
                    bits.unsafe_bitcast[UInt8](),
                    Int(rc_a.unsafe_offset(g)[]) * NW * 4,
                    sel_bits.unsafe_offset(
                        Int(rb_a.unsafe_offset(g)[]) * NW
                    ).unsafe_bitcast[UInt8](),
                    0,
                )
                if (j & 1) == 0:
                    h_out0 = hb
                else:
                    h_out1 = hb
            j += 1
        t += gn * cores

    # The bitmaps leave VTCM before the caller's barrier.
    if dma:
        if j >= 1:
            _ = DMAOps.wait(h_out0)
        if j >= 2:
            _ = DMAOps.wait(h_out1)
    if hvx:
        _syncht()


@always_inline
def _row_al(n: Int) -> Int:
    """`n` rounded up to a whole HVX vector."""
    return (n + 127) // 128 * 128


@always_inline
def _row_dma(tid: Int, dst: Int, src: Int, size: Int, last: Bool) -> UInt32:
    """A linear copy of `size` bytes (at most one descriptor)."""
    return DMAOps.submit_linear(
        UInt32(tid),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=src),
        UInt32(size),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=dst),
        last,
        UInt32(1) if last else UInt32(0),
    )


@always_inline
def _idx_row_off(
    i8: Bool,
    lut: U32Ptr,
    batch: Int,
    pos: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    dim: Int,
    unit: Int,
) -> UInt64:
    """An index-cache row's offset in 64 bits, in bytes of its codes or, with
    `unit` the scales per row, in scale elements: a slab passes 2 GiB."""
    var logical_page = pos // page_size
    var page = Int(lut.unsafe_offset(batch * lut_stride + logical_page)[])
    var row = page * num_layers + layer_idx
    if not i8 and unit == 0:
        row = page * 2 * num_layers + layer_idx
    var at = UInt64(row) * UInt64(page_size) + UInt64(
        pos - logical_page * page_size
    )
    if unit != 0:
        return at * UInt64(unit)
    return at * UInt64(dim * (1 if i8 else 2))


def _idx_row_addr(
    i8: Bool,
    blocks: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    pos: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    dim: Int,
) -> Int:
    """The address of an index-cache row: the int8 cache's with `i8`."""
    if i8:
        return Int(
            _qsa_cache_row_i8(
                blocks.unsafe_bitcast[Int8](),
                lut,
                batch,
                pos,
                page_size,
                lut_stride,
                num_layers,
                layer_idx,
                dim,
            )
        )
    return Int(
        _qsa_cache_row[DType.float16](
            blocks,
            lut,
            batch,
            pos,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
            dim,
        )
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_prefill_row_stage[
    num_cores: Int,
    n_q: Int,
    HD: Int,
    ROT_HALF: Int,
    NOPE_HALF: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rot: Int,
    eps: Float32,
    deferred: Bool = False,
](
    qg: F16Ptr,
    kp: F16Ptr,
    vp: F16Ptr,
    qkv_k: F16Ptr,
    idx_qk: F16Ptr,
    idx_roped: F16Ptr,
    q_gain: F16Ptr,
    k_gain: F16Ptr,
    iq_gain: F16Ptr,
    table: F16Ptr,
    positions: I32Ptr,
    blocks: F16Ptr,
    lut: U32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    rows: Int,
    row_len: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    rope_base: I32Ptr = I32Ptr.unsafe_dangling(),
    scales: F16Ptr = F16Ptr.unsafe_dangling(),
    i8: Bool = False,
    idx_bytes: Int = 0,
    scales_elems: Int = 0,
):
    """The head epilogue of a prefill the prefill read half as one tile-major
    stage: from the projections to `qkv_k [rows, q x n_q | k | v]` (the q and
    k head norms with the lane permute, v copied)."""
    var tid = Int(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores or tid >= HVX_BESIDE_HMX or tid == Int(hmx_thread_id()):
        return
    _row_stage_body[
        n_q,
        HD,
        ROT_HALF,
        NOPE_HALF,
        idx_heads,
        idx_dim,
        idx_rot,
        eps,
        deferred,
    ](
        tid,
        core * HVX_BESIDE_HMX + tid,
        cores * HVX_BESIDE_HMX,
        qg,
        kp,
        vp,
        qkv_k,
        idx_qk,
        idx_roped,
        q_gain,
        k_gain,
        iq_gain,
        table,
        positions,
        blocks,
        lut,
        row_offsets,
        cache_lengths,
        batch,
        rows,
        row_len,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        rope_base,
        scales,
        i8,
        idx_bytes,
        scales_elems,
    )


@always_inline
def _row_stage_body[
    n_q: Int,
    HD: Int,
    ROT_HALF: Int,
    NOPE_HALF: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rot: Int,
    eps: Float32,
    deferred: Bool,
](
    tid: Int,
    worker: Int,
    workers: Int,
    qg: F16Ptr,
    kp: F16Ptr,
    vp: F16Ptr,
    qkv_k: F16Ptr,
    idx_qk: F16Ptr,
    idx_roped: F16Ptr,
    q_gain: F16Ptr,
    k_gain: F16Ptr,
    iq_gain: F16Ptr,
    table: F16Ptr,
    positions: I32Ptr,
    blocks: F16Ptr,
    lut: U32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    rows: Int,
    row_len: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    rope_base: I32Ptr,
    scales: F16Ptr,
    i8: Bool,
    idx_bytes: Int,
    scales_elems: Int,
):
    """One Worker's tiles of `qsa_prefill_row_stage`."""
    comptime R = _ROW_TILE
    comptime NBLK = idx_dim // mxint8_block[idx_dim]()
    comptime OUT = (n_q + 2) * HD
    comptime IDXQ = idx_heads * idx_dim
    comptime B_POS = 0
    comptime B_RO = _row_al(QSA_V3_MAX_ROWS * 4)
    comptime B_CL = B_RO + 256
    comptime B_LUT = B_CL + 256
    comptime B_WQ = B_LUT + QSA_ROW_LUT_WORDS * 4
    comptime B_WK = B_WQ + _row_al(HD * 2)
    comptime B_WI = B_WK + _row_al(HD * 2)
    comptime B_TMP = B_WI + _row_al(idx_dim * 2)
    comptime B_OQ = B_TMP + _row_al(IDXQ * 2)
    comptime B_OR = B_OQ + _row_al(R * OUT * 2)
    comptime B_OK = B_OR + _row_al(R * IDXQ * 2)
    comptime B_IN = B_OK + _row_al(R * idx_dim * 2)
    comptime IN_Q = _row_al(R * n_q * HD * 2)
    comptime IN_K = _row_al(R * HD * 2)
    comptime IN_I = _row_al(R * (idx_heads + 1) * idx_dim * 2)
    comptime IN_F = _row_al(R * idx_rot * 2)
    comptime IN_SET = IN_Q + 2 * IN_K + IN_I + IN_F
    comptime SLOT = B_IN + 2 * IN_SET
    comptime assert (
        _ROW_BASE + 4 * SLOT <= DRAGONFLY_VTCM_BYTES // 2
    ), "the row stage's Worker slots do not fit VTCM"
    comptime assert HD % 32 == 0 and idx_dim % 32 == 0

    var base = _vt(_ROW_BASE + tid * SLOT)
    var pos_buf = I32Ptr(unsafe_from_address=base + B_POS)
    var ro_buf = U32Ptr(unsafe_from_address=base + B_RO)
    var cl_buf = U32Ptr(unsafe_from_address=base + B_CL)
    var lut_buf = U32Ptr(unsafe_from_address=base + B_LUT)
    var wq = F16Ptr(unsafe_from_address=base + B_WQ)
    var wk = F16Ptr(unsafe_from_address=base + B_WK)
    var wi = F16Ptr(unsafe_from_address=base + B_WI)
    var tmp = F16Ptr(unsafe_from_address=base + B_TMP)
    var o_q = F16Ptr(unsafe_from_address=base + B_OQ)
    var o_r = F16Ptr(unsafe_from_address=base + B_OR)
    var o_k = F16Ptr(unsafe_from_address=base + B_OK)

    # A deferred index cache maps each run of rows it stores, on this thread;
    # the run's copies are waited before the next run replaces the mapping.
    var code_map = RowRunMap[DType.int8](
        deferred_pool[DType.int8](blocks.unsafe_bitcast[Int8](), idx_bytes)
    )
    var scale_map = RowRunMap[DType.float16](
        deferred_pool[DType.float16](scales, scales_elems)
    )
    var n_tiles_all = ceildiv(rows, R)
    var nt = 0
    if worker < n_tiles_all:
        nt = ceildiv(n_tiles_all - worker, workers)
    if nt == 0:
        return

    # Tables, gains and every tile's positions: one wait on the last copy.
    _ = _row_dma(tid, Int(wq), Int(q_gain), HD * 2, False)
    _ = _row_dma(tid, Int(wk), Int(k_gain), HD * 2, False)
    _ = _row_dma(tid, Int(wi), Int(iq_gain), idx_dim * 2, False)
    _ = _row_dma(tid, Int(ro_buf), Int(row_offsets), (batch + 1) * 4, False)
    _ = _row_dma(tid, Int(cl_buf), Int(cache_lengths), batch * 4, False)
    _ = _row_dma(tid, Int(lut_buf), Int(lut), batch * lut_stride * 4, False)
    var h = UInt32(0)
    for n in range(nt):
        var r0 = (worker + n * workers) * R
        h = _row_dma(
            tid,
            Int(pos_buf) + n * R * 4,
            Int(positions) + r0 * 4,
            min(R, rows - r0) * 4,
            n == nt - 1,
        )
    _ = DMAOps.wait(h)
    # With stacked tables a row's table row is its sequence's first row plus
    # its position: fold the first row into the staged positions.
    if has_rope_base(rope_base):
        var last_b = -1
        var last_base = 0
        for n in range(nt):
            var t0 = (worker + n * workers) * R
            for r in range(min(R, rows - t0)):
                var b = _qsa_batch_of(ro_buf, batch, t0 + r)
                if b != last_b:
                    last_b = b
                    last_base = Int(rope_base.unsafe_offset(b)[])
                pos_buf.unsafe_offset(n * R + r)[] = Int32(
                    Int(pos_buf.unsafe_offset(n * R + r)[]) + last_base
                )

    var h_in = _row_issue_in[n_q, HD, idx_rot](
        tid,
        base + B_IN,
        IN_Q,
        IN_K,
        IN_I,
        qg,
        kp,
        vp,
        idx_qk,
        table,
        pos_buf,
        0,
        worker * R,
        min(R, rows - worker * R),
        row_len,
    )
    var h_out = UInt32(0)
    for n in range(nt):
        var r0 = (worker + n * workers) * R
        var rc = min(R, rows - r0)
        var cur = base + B_IN + (n & 1) * IN_SET
        var h_next = UInt32(0)
        if n + 1 < nt:
            var r1 = (worker + (n + 1) * workers) * R
            h_next = _row_issue_in[n_q, HD, idx_rot](
                tid,
                base + B_IN + ((n + 1) & 1) * IN_SET,
                IN_Q,
                IN_K,
                IN_I,
                qg,
                kp,
                vp,
                idx_qk,
                table,
                pos_buf,
                (n + 1) * R,
                r1,
                min(R, rows - r1),
                row_len,
            )
        _ = DMAOps.wait(h_in)
        comptime if not deferred:
            if n > 0:
                _ = DMAOps.wait(h_out)
        var q_in = F16Ptr(unsafe_from_address=cur)
        var k_in = F16Ptr(unsafe_from_address=cur + IN_Q)
        var v_in = F16Ptr(unsafe_from_address=cur + IN_Q + IN_K)
        var i_in = F16Ptr(unsafe_from_address=cur + IN_Q + 2 * IN_K)
        var f_in = F16Ptr(unsafe_from_address=cur + IN_Q + 2 * IN_K + IN_I)
        for r in range(rc):
            comptime for hh in range(n_q):
                _rms_head[HD, eps, False, ROT_HALF, NOPE_HALF, True](
                    q_in.unsafe_offset((r * n_q + hh) * HD),
                    wq,
                    o_q.unsafe_offset(r * OUT + hh * HD),
                )
            _rms_head[HD, eps, False, ROT_HALF, NOPE_HALF, True](
                k_in.unsafe_offset(r * HD),
                wk,
                o_q.unsafe_offset(r * OUT + n_q * HD),
            )
            for i in range(0, HD, 32):
                o_q.unsafe_store[alignment=64](
                    r * OUT + (n_q + 1) * HD + i,
                    v_in.unsafe_load[width=32, alignment=64](r * HD + i),
                )
            comptime for hh in range(idx_heads):
                _rms_head[idx_dim, eps, True, 0, 0, False](
                    i_in.unsafe_offset(r * row_len + hh * idx_dim),
                    wi,
                    tmp.unsafe_offset(hh * idx_dim),
                )
                _rope_one_head[interleaved=False, W=VW](
                    tmp,
                    hh * idx_dim,
                    o_r,
                    (r * idx_heads + hh) * idx_dim,
                    f_in,
                    r * idx_rot,
                    idx_rot,
                    idx_dim,
                )
            if i8:
                # Codes in `o_k`'s first `R * idx_dim` bytes, scales after.
                _quant_store_i8_mxblock[BS=mxint8_block[idx_dim]()](
                    i_in,
                    r * row_len + IDXQ,
                    I8Ptr(unsafe_from_address=Int(o_k) + r * idx_dim),
                    0,
                    F16Ptr(unsafe_from_address=Int(o_k) + R * idx_dim),
                    r * NBLK,
                    idx_dim,
                )
            else:
                for i in range(0, idx_dim, 32):
                    o_k.unsafe_store[alignment=64](
                        r * idx_dim + i,
                        i_in.unsafe_load[width=32, alignment=64](
                            r * row_len + IDXQ + i
                        ),
                    )
        _ = _row_dma(
            tid, Int(qkv_k) + r0 * OUT * 2, Int(o_q), rc * OUT * 2, False
        )
        _ = _row_dma(
            tid, Int(idx_roped) + r0 * IDXQ * 2, Int(o_r), rc * IDXQ * 2, False
        )
        # Consecutive tokens of one page are consecutive cache rows: one copy
        # per run.
        var key_bytes = idx_dim * 2
        if i8:
            key_bytes = idx_dim
        var rr = 0
        while rr < rc:
            var t0 = r0 + rr
            var b0 = _qsa_batch_of(ro_buf, batch, t0)
            var pos0 = (
                Int(cl_buf.unsafe_offset(b0)[])
                + t0
                - Int(ro_buf.unsafe_offset(b0)[])
            )
            var dst0 = _idx_row_addr(
                i8,
                blocks,
                lut_buf,
                b0,
                pos0,
                page_size,
                lut_stride,
                num_layers,
                layer_idx,
                idx_dim,
            )
            var run = 1
            while rr + run < rc:
                var t1 = t0 + run
                var b1 = _qsa_batch_of(ro_buf, batch, t1)
                var dst1 = _idx_row_addr(
                    i8,
                    blocks,
                    lut_buf,
                    b1,
                    Int(cl_buf.unsafe_offset(b1)[])
                    + t1
                    - Int(ro_buf.unsafe_offset(b1)[]),
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    idx_dim,
                )
                if dst1 != dst0 + run * key_bytes:
                    break
                run += 1
            # `dst0` is the handle plus the row's byte offset when deferred.
            if i8:
                # The scales of a run are as contiguous as its codes.
                var code_dst = dst0
                var scale_dst = Int(
                    _qsa_scale_row(
                        scales,
                        lut_buf,
                        b0,
                        pos0,
                        page_size,
                        lut_stride,
                        num_layers,
                        layer_idx,
                        NBLK,
                    )
                )
                comptime if deferred:
                    code_dst = code_map.address(
                        _idx_row_off(
                            True,
                            lut_buf,
                            b0,
                            pos0,
                            page_size,
                            lut_stride,
                            num_layers,
                            layer_idx,
                            idx_dim,
                            0,
                        ),
                        run * idx_dim,
                        run * idx_dim,
                    )
                    scale_dst = scale_map.address(
                        _idx_row_off(
                            True,
                            lut_buf,
                            b0,
                            pos0,
                            page_size,
                            lut_stride,
                            num_layers,
                            layer_idx,
                            idx_dim,
                            NBLK,
                        ),
                        run * NBLK,
                        run * NBLK,
                    )
                _ = _row_dma(
                    tid,
                    code_dst,
                    Int(o_k) + rr * idx_dim,
                    run * idx_dim,
                    False,
                )
                h_out = _row_dma(
                    tid,
                    scale_dst,
                    Int(o_k) + R * idx_dim + rr * NBLK * 2,
                    run * NBLK * 2,
                    deferred or rr + run >= rc,
                )
            else:
                var code_dst = dst0
                comptime if deferred:
                    code_dst = code_map.address(
                        _idx_row_off(
                            False,
                            lut_buf,
                            b0,
                            pos0,
                            page_size,
                            lut_stride,
                            num_layers,
                            layer_idx,
                            idx_dim,
                            0,
                        ),
                        run * idx_dim * 2,
                        run * idx_dim * 2,
                    )
                h_out = _row_dma(
                    tid,
                    code_dst,
                    Int(o_k) + rr * idx_dim * 2,
                    run * idx_dim * 2,
                    deferred or rr + run >= rc,
                )
            comptime if deferred:
                _ = DMAOps.wait(h_out)
            rr += run
        h_in = h_next
    comptime if deferred:
        code_map.release()
        scale_map.release()
    else:
        _ = DMAOps.wait(h_out)


@always_inline
def _row_issue_in[
    n_q: Int, HD: Int, idx_rot: Int
](
    tid: Int,
    set_base: Int,
    in_q: Int,
    in_k: Int,
    in_i: Int,
    qg: F16Ptr,
    kp: F16Ptr,
    vp: F16Ptr,
    idx_qk: F16Ptr,
    table: F16Ptr,
    pos_buf: I32Ptr,
    pos_at: Int,
    r0: Int,
    rc: Int,
    row_len: Int,
) -> UInt32:
    """Requests tile rows `r0 ..` (`rc` of them) into the input set at
    `set_base`: the q parts of the q|gate rows (a strided copy over the gate
    halves), k, v."""
    var q_dst = set_base
    var k_dst = set_base + in_q
    var v_dst = k_dst + in_k
    var i_dst = v_dst + in_k
    var f_dst = i_dst + in_i
    _ = DMAOps.submit_2d_unsafe(
        UInt32(tid),
        Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(qg) + r0 * 2 * n_q * HD * 2
        ),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=q_dst),
        UInt32(rc * n_q),
        UInt32(HD * 2),
        UInt32(HD * 2),
        UInt32(2 * HD * 2),
        False,
        UInt32(0),
    )
    _ = _row_dma(tid, k_dst, Int(kp) + r0 * HD * 2, rc * HD * 2, False)
    _ = _row_dma(tid, v_dst, Int(vp) + r0 * HD * 2, rc * HD * 2, False)
    _ = _row_dma(
        tid, i_dst, Int(idx_qk) + r0 * row_len * 2, rc * row_len * 2, False
    )
    # Consecutive positions are consecutive freqs rows: one copy per run.
    var h = UInt32(0)
    var r = 0
    while r < rc:
        var p0 = Int(pos_buf.unsafe_offset(pos_at + r)[])
        var run = 1
        while (
            r + run < rc
            and Int(pos_buf.unsafe_offset(pos_at + r + run)[]) == p0 + run
        ):
            run += 1
        h = _row_dma(
            tid,
            f_dst + r * idx_rot * 2,
            Int(table) + p0 * idx_rot * 2,
            run * idx_rot * 2,
            r + run >= rc,
        )
        r += run
    return h
