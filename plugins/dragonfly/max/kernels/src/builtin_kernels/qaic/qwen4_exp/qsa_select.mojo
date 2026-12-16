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
"""`QSAIndexer.select` as one device body, for the Qwen3.8 QSA layer on Dragonfly."""

from ..utils import DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from std.collections import Array
from std.math import ceildiv, iota

from qaic_std.sync import sync_hvx_threads
from qaic_std.target import (
    hmx_thread_id,
    is_hvx,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from ..glm53.dsa_decode_core import _copy
from ..glm53.dsa_prefill import (
    _SelectVtcm,
    _expand_ids,
    _select_ids,
    _short_selection,
)
from ..glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SEL_MAXC,
    GLM53_INDEX_SELECTION_WIDTH,
    I32Ptr,
)
from ..attention.msa_indexer_ops import I32x32, select_row_positional
from ..glm53.dsa_decode_core import _vt
from ..glm53.layer_trace import (
    ST_QL_SELECT_BOUND,
    ST_QL_SELECT_SORT,
    glm53_stamp,
)

comptime _KP = GLM53_INDEX_KPOOL
comptime _TOPK = GLM53_INDEX_POOL_TOPK
comptime _WIDTH = GLM53_INDEX_SELECTION_WIDTH
comptime QSA_SELECT_MAXC = GLM53_INDEX_SEL_MAXC
"""Block columns one ranking pass holds; the merge level covers
`MAXC * MAXC / 512` blocks."""
comptime QSA_SELECT_VTCM_END = (
    _SelectVtcm[QSA_SELECT_MAXC].BASE
    + HVX_BESIDE_HMX * _SelectVtcm[QSA_SELECT_MAXC].SLOT
)
"""The first VTCM byte past every lane's select slot: a stage that may run on
one thread while another thread of its core is still selecting starts here."""
comptime _SPLIT_MIN_BLOCKS = 256
"""Rows with fewer complete blocks rank on one lane even with `SPLIT`: the
lanes' syncs and the merge cost more than ranking the short row."""


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _no_blocks(ids: I32Ptr):
    """A row with no complete block ranks nothing."""
    var none = I32x32(-1)
    for j in range(0, _TOPK, 32):
        ids.unsafe_store[alignment=128](j, none)


@inline(.never)
def _qsa_select_row[
    MAXC: Int
](
    scores: F32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    pos: Int,
    t: Int,
    ncols: Int,
    lane: Int,
):
    """Row `t`'s `[2051]` selection and count, from its `ncols` scores."""
    comptime V = _SelectVtcm[MAXC]
    var slot = _vt(V.BASE + lane * V.SLOT)
    var tokens = pos + 1
    var blocks = tokens // _KP
    var ids = I32Ptr(unsafe_from_address=slot + V.IDS)
    if blocks == 0:
        _no_blocks(ids)
    else:
        _select_ids[MAXC](ids, slot, Int(scores) + t * ncols * 4, blocks, lane)
    _finish_row[MAXC](ids, selection, counts, blocks, tokens, t, slot, lane)


@inline(.never)
def _merge_lanes[MAXC: Int](merged: I32Ptr, per: Int):
    """The top-512 of the lanes' ranked lists into `merged`, as row block ids:
    lane `i`'s list holds ids local to blocks `[i * per, (i + 1) * per)`, its
    scores sit in its slot's row buffer, and -1 ends it."""
    comptime V = _SelectVtcm[MAXC]
    var heads = Array[Int, HVX_BESIDE_HMX](fill=0)
    for r in range(_TOPK):
        var best = -1
        var best_id = 0
        var best_score = Float32(0)
        comptime for i in range(HVX_BESIDE_HMX):
            var h = heads[i]
            if h < _TOPK:
                var slot = _vt(V.BASE + i * V.SLOT)
                var id = Int(
                    I32Ptr(unsafe_from_address=slot + V.IDS).unsafe_load(h)
                )
                if id >= 0:
                    var score = F32Ptr(
                        unsafe_from_address=slot + V.ROW
                    ).unsafe_load(id)
                    # Strict: on a tie the lower lane, the smaller block, wins.
                    if best < 0 or score > best_score:
                        best = i
                        best_id = id
                        best_score = score
        if best < 0:
            for j in range(r, _TOPK):
                merged.unsafe_store(j, Int32(-1))
            return
        merged.unsafe_store(r, Int32(best * per + best_id))
        heads[best] += 1


@inline(.never)
def _qsa_select_row_split[
    MAXC: Int
](
    scores: F32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    pos: Int,
    t: Int,
    ncols: Int,
    tid: Int,
):
    """Row `t` on every HVX thread of one core: lanes rank block ranges, lane 0
    merges, expands and stores. Every HVX thread takes the same branches, so
    each meets the same `sync_hvx_threads`."""
    comptime V = _SelectVtcm[MAXC]
    var tokens = pos + 1
    var blocks = tokens // _KP
    # Decode selects in position order: a row of at most `MAXC` blocks takes
    # one lane (the others take the same branch and have nothing to wait for,
    # no sync in this path); a longer one is ranked over the lanes.
    if blocks <= MAXC:
        if tid == 0:
            _qsa_select_row_positional[MAXC](
                scores, selection, counts, pos, t, ncols
            )
        return
    if blocks < _SPLIT_MIN_BLOCKS or blocks > HVX_BESIDE_HMX * MAXC:
        if tid == 0:
            _qsa_select_row[MAXC](scores, selection, counts, pos, t, ncols, 0)
        return
    var per = ceildiv(ceildiv(blocks, HVX_BESIDE_HMX), 32) * 32
    if tid < HVX_BESIDE_HMX:
        var slot = _vt(V.BASE + tid * V.SLOT)
        var ids = I32Ptr(unsafe_from_address=slot + V.IDS)
        var first = min(tid * per, blocks)
        var n = min(first + per, blocks) - first
        if n == 0:
            _no_blocks(ids)
        else:
            _select_ids[MAXC](
                ids, slot, Int(scores) + (t * ncols + first) * 4, n, tid
            )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        var slot = _vt(V.BASE)
        var merged = I32Ptr(unsafe_from_address=slot + V.TMP)
        _merge_lanes[MAXC](merged, per)
        _finish_row[MAXC](merged, selection, counts, blocks, tokens, t, slot, 0)
    # The lanes' slots hold the merge's input until lane 0 is past it.
    sync_hvx_threads(UInt32(tid))


@inline(.always)
def _finish_row[
    MAXC: Int
](
    ids: I32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    blocks: Int,
    tokens: Int,
    t: Int,
    slot: Int,
    lane: Int,
):
    """Expands the ranked `ids` of row `t` in `slot` and stores its selection
    and count."""
    comptime V = _SelectVtcm[MAXC]
    var sel = I32Ptr(unsafe_from_address=slot + V.SEL)
    var tail = tokens - blocks * _KP
    _expand_ids(sel, ids, tokens)
    _store_row[MAXC](
        selection, counts, min(blocks, _TOPK) * _KP + tail, t, slot, lane
    )


@inline(.always)
def _store_row[
    MAXC: Int
](selection: I32Ptr, counts: I32Ptr, count: Int, t: Int, slot: Int, lane: Int,):
    """Stores the selection built in `slot`'s `SEL` and its `count` for row
    `t`."""
    comptime V = _SelectVtcm[MAXC]
    # The count rides in the spare words past the selection in VTCM.
    var count_at = V.SEL + _WIDTH * 4 + 16
    var count_p = I32Ptr(unsafe_from_address=slot + count_at)
    count_p.unsafe_store(0, Int32(count))
    glm53_stamp(ST_QL_SELECT_SORT)
    _copy(lane, Int(selection) + t * _WIDTH * 4, slot + V.SEL, _WIDTH * 4)
    _copy(lane, Int(counts) + t * 4, slot + count_at, 4)


@inline(.never)
def _qsa_select_row_positional[
    MAXC: Int
](
    scores: F32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    pos: Int,
    t: Int,
    ncols: Int,
):
    """Row `t` in position order on one HVX lane (lane 0's slot): at most
    `_TOPK` complete blocks select every position `[0, tokens)` (the blocks
    and the tail are contiguous), then -1."""
    comptime V = _SelectVtcm[MAXC]
    var slot = _vt(V.BASE)
    var tokens = pos + 1
    var blocks = tokens // _KP
    if blocks <= _TOPK:
        _short_selection(I32Ptr(unsafe_from_address=slot + V.SEL), tokens)
        _store_row[MAXC](selection, counts, tokens, t, slot, 0)
        return
    var cand = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot + V.CAND
    )
    var row = I32Ptr(unsafe_from_address=slot + V.ROW)
    var ids = I32Ptr(unsafe_from_address=slot + V.IDS)
    _copy(0, slot + V.ROW, Int(scores) + t * ncols * 4, blocks * 4)
    select_row_positional[MAXC](cand, row, ids, blocks, _TOPK)
    glm53_stamp(ST_QL_SELECT_BOUND)
    _finish_row[MAXC](ids, selection, counts, blocks, tokens, t, slot, 0)


@inline(.never)
def qsa_select_body[
    num_cores: Int, MAXC: Int = QSA_SELECT_MAXC, SPLIT: Bool = False
](
    scores: F32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    positions: I32Ptr,
    total_q: Int,
    ncols: Int,
):
    """`selection [total_q, 2051]` and `counts [total_q]` from the block scores
    `[total_q, ncols]` (`ncols = max_blocks + 512`) and the query positions.
    HVX lanes deal the rows; no barrier inside."""
    comptime assert _SelectVtcm[
        MAXC
    ].SLOT * HVX_BESIDE_HMX <= DRAGONFLY_VTCM_BYTES - (
        256 << 10
    ), "the select's VTCM fits"
    comptime assert _WIDTH * 4 + 16 + 4 <= (
        (_WIDTH * 4 + 127) // 128 * 128
    ), "the count word fits past the selection"
    var tid = Int(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    comptime if SPLIT:
        # Every HVX thread stays for the syncs; the HMX and DMA threads leave.
        if core >= cores or not is_hvx(tid):
            return
        for t in range(core, total_q, cores):
            _qsa_select_row_split[MAXC](
                scores,
                selection,
                counts,
                Int(positions.unsafe_load(t)),
                t,
                ncols,
                tid,
            )
        return
    if core >= cores or tid >= HVX_BESIDE_HMX or tid == Int(hmx_thread_id()):
        return
    var workers = cores * HVX_BESIDE_HMX
    for t in range(core * HVX_BESIDE_HMX + tid, total_q, workers):
        _qsa_select_row[MAXC](
            scores,
            selection,
            counts,
            Int(positions.unsafe_load(t)),
            t,
            ncols,
            tid,
        )
