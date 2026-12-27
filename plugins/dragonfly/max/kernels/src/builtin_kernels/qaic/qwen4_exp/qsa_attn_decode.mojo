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
"""Selected-token attention for the Qwen3.8 QSA layer at decode, on HVX."""

from std.math import align_up, ceildiv, iota
from std.os import abort

from qaic_max.sync import _syncht, sync_hvx_and_dma_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_hvx,
    npu_core_idx,
    npu_thread_idx,
)

from ..attention.fa_decode_hvx_ragged_paged import (
    _dec_accum_chunk,
    _dec_init_state,
    _dec_mma_pv,
    _dec_partial_weights,
    _dec_qk_packed,
    _dec_softmax,
)
from ..attention.fa_decode_hvx_ragged_paged_quantised import _mxblock_row
from ..attention.msa_prefill import _msa_submit_selected_tile
from ..attention.qsa.block_score import (
    QSA_SCORE_DMA_THREAD,
    QSA_SCORE_NUM_HVX_THREADS,
)
from ..glm53.dsa_decode_core import _dma, _vt
from ..rope_split_store import mxint8_block, mxint8_row_pitch
from ..glm53.layer_trace import (
    ST_QL_ATTN_BLOCKS,
    ST_QL_ATTN_MERGE,
    glm53_stamp,
)
from ..kv_cache.deferred import (
    KV_MAP_GRANULE_BUDGET,
    KV_MAP_GRANULE_BYTES,
    KVPageMap,
    NoPageMap,
    PageMap,
)
from ..softmax.exp import exp_approx, exp_approx_fp32, rcp_approx_fp32
from ..softmax.reduce import reduce_max
from qaic_max.dma import DMAOps
from ..state_space.deferred_state import deferred_pool
from .vtcm_map import RESIDENT_BASE
from ..utils import DRAGONFLY_NUM_CORES

comptime _F32P = Pointer[Float32, MutUnsafeAnyOrigin]
comptime _F16P = Pointer[Float16, MutUnsafeAnyOrigin]
comptime _I32P = Pointer[Int32, MutUnsafeAnyOrigin]
comptime _U32P = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime _U8P = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime _BASE = 4096
"""Past the 128 bytes the HMX bias init writes at the VTCM base."""
comptime _NT = QSA_SCORE_NUM_HVX_THREADS
comptime _KEY_GROUP = 32
"""Keys one `_dec_qk_packed` call scores."""
comptime _NEG = Float32(-1.0e30)
comptime _LUT_WORDS = 8208
"""Page-table words one row's VTCM copy holds (`_MSA_MAX_PAGES_PER_SEQ`)."""
comptime _MAX_CORES = 16
"""Partials per head in the m / l tables."""
comptime _GATHER_KEYS = 64 if DRAGONFLY_NUM_CORES < 16 else (1 << 20)
"""Keys one thread's K/V share submits before it waits: at most 2 * 64
descriptors in flight per thread (a K and a V run per key) on AI200; AI100
submits its whole share at once."""
# AI200 check: nine gathering threads per core can hold 9 * 128 descriptors in
# flight; the per-thread queues bound it, unmeasured on the 4-core part.
comptime _SHARES = _NT + 1
"""Threads (the HVX threads and the DMA thread) that each submit a share of a
row's K/V gather: one thread's descriptor submits, not DDR, bound it."""
comptime QSA_KV_MAP_GRANULES: Int = 64
"""The QSA attention page map's share of `KV_MAP_GRANULE_BUDGET`. A selection
scatters its pages, so each page can pin a granule of its own."""
comptime QSA_KV_MAP_BUDGET: Int = QSA_KV_MAP_GRANULES * KV_MAP_GRANULE_BYTES
"""`QSA_KV_MAP_GRANULES` as the bytes `kv_map_budget_bytes` takes."""
comptime _SHARE_GRANULES = QSA_KV_MAP_GRANULES // _SHARES
"""One gathering thread's page map: its part of `QSA_KV_MAP_GRANULES`."""

comptime _MERGE_UNITS = 8
"""Row slices one pass of the merge stage loads, merges and stores together."""
comptime _META_ROWS = 256
"""Rows whose counts and cache lengths one pass of the partial stage stages."""

comptime QSA_ATTN_FULL_POOLS = 512
"""Pools of 4 keys a full selection holds (`TOP_K` blocks)."""


@always_inline
def qsa_attn_partial_row_floats(n_q: Int, head_dim: Int) -> Int:
    """Fp32 words of one row's partial exchange region: `[core][n_q][D]` O
    for `_MAX_CORES` cores, then m `[n_q][16]` (64 words), then l `[n_q][16]`
    (64 words)."""
    return _MAX_CORES * n_q * head_dim + 128


@always_inline
def _per_core[num_cores: Int](count: Int) -> Int:
    """Keys per core: whole 4-token pools, `ceil(full pools / cores)` each."""
    return 4 * ceildiv(count // 4, num_cores)


@always_inline
def _core_range[num_cores: Int](count: Int, core: Int, mut lo: Int) -> Int:
    """The first key `lo` and the key count of core `core`'s slice of a
    `count`-key selection; the core holding the last whole pool also takes the
    tail, and cores past it get none."""
    var per = _per_core[num_cores](count)
    var pooled = 4 * (count // 4)
    lo = core * per
    if per == 0:
        lo = 0
        return count if core == 0 else 0
    if lo >= pooled:
        return 0
    var hi = count if (core + 1) * per >= pooled else (core + 1) * per
    return hi - lo


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _masked_max(sp: _F32P, key_begin: Int, valid: Int) -> Float32:
    """Max of the first `valid` of the 32 scores at `sp[key_begin]`: the rest
    hold the scores of rows this core did not load."""
    comptime LANE = iota[DType.int32, 32]()
    var v = sp.unsafe_load[width=32, alignment=128](key_begin)
    v = LANE.lt(SIMD[DType.int32, 32](valid)).select(
        v, SIMD[DType.float32, 32](_NEG)
    )
    return reduce_max(v)[0]


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_fused_rows[D: Int, BS: Int](out_f16: _F16P, in8: _U8P, rows: Int):
    """Widens `rows` fused int8 rows of `in8` (`mxint8_row_pitch` apart: the
    `D` codes, then their fp16 scales) into `out_f16 [rows][D]`, each block
    times its scale (`_mxblock_row`, the MHA int8 read's math)."""
    comptime RP = mxint8_row_pitch[D]()
    for r in range(rows):
        var row = in8.unsafe_offset(r * RP)
        # The vector load spans the pad to the next row: lanes past the
        # row's scales are never selected.
        var sv = (
            row.unsafe_offset(D)
            .unsafe_bitcast[Float16]()
            .unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](0)
        )
        _mxblock_row[D=D, BS=BS](out_f16.unsafe_offset(r * D), row, sv, 0)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _attn_parts[
    n_q: Int, D: Int, PARTS: Int, KV_I8: Bool = False
](
    q: _F16P,
    k: _F16P,
    v: _F16P,
    sp: _F32P,
    pm: _F32P,
    pl: _F32P,
    pv: _F32P,
    n: Int,
    tid: Int,
    scale: Float32,
    tile_rows: Int,
    kr: _U8P = _U8P.unsafe_dangling(),
    vr: _U8P = _U8P.unsafe_dangling(),
):
    """HVX thread `tid`'s 32-key parts `p = tid, tid + _NT, ...` of the core's
    tile, for all `n_q` heads: init each part's (m, l, O) state, then packed
    QK, softmax and PV over its live keys. With `KV_I8` a part first widens
    its rows of the fused int8 tiles `kr`, `vr` into `k`, `v`."""
    comptime D_VEC = D // 64
    for p in range(tid, PARTS, _NT):
        _dec_init_state[D, D_VEC, PARTS](n_q, p, pm, pl, pv)
        var nk = min(n - _KEY_GROUP * p, _KEY_GROUP)
        if nk > 0:
            var kb = _KEY_GROUP * p
            comptime if KV_I8:
                comptime BS = mxint8_block[D]()
                comptime RP = mxint8_row_pitch[D]()
                _widen_fused_rows[D, BS](
                    k.unsafe_offset(kb * D), kr.unsafe_offset(kb * RP), nk
                )
                _widen_fused_rows[D, BS](
                    v.unsafe_offset(kb * D), vr.unsafe_offset(kb * RP), nk
                )
            comptime for g in range(n_q):
                var spg = sp.unsafe_offset(g * tile_rows)
                _ = _dec_qk_packed[D, D_VEC, 0](
                    k, q.unsafe_offset(g * D), spg, kb, scale, 0
                )
                var m = _masked_max(spg, kb, nk)
                var l = Float32(0)
                _dec_softmax(spg, kb, kb + nk, m, l)
                var po = Array[SIMD[DType.float32, 64], D_VEC](
                    fill=SIMD[DType.float32, 64](0)
                )
                _dec_mma_pv[D, D_VEC, PARTS, True, True](
                    v, spg, kb, kb + nk, po, pm, pl, pv, g, p, m, l, Float32(1)
                )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _attn_combine[
    n_q: Int, D: Int, PARTS: Int
](
    pm: _F32P,
    pl: _F32P,
    pv: _F32P,
    out_o: _F32P,
    out_m: _F32P,
    out_l: _F32P,
    core: Int,
    tid: Int,
):
    """Combines the core's `PARTS` states per head into one partial: O at
    `out_o[g * D]` in natural channel order (the PV accumulator is in the
    MAC's even/odd lane order, undone here)."""
    comptime D_VEC = D // 64
    comptime for g in range(n_q):
        var M = Float32(0)
        var L = Float32(0)
        var w = Array[Float32, PARTS](fill=Float32(0))
        _dec_partial_weights[NPART=PARTS, MS_STRIDE=1](
            pm, pl, g * PARTS, M, L, w
        )
        if tid == 0:
            out_m.unsafe_offset(g * _MAX_CORES + core)[] = M
            out_l.unsafe_offset(g * _MAX_CORES + core)[] = L
        for vi in range(tid, D_VEC, _NT):
            var acc = _dec_accum_chunk[NPART=PARTS, PART_STRIDE=D](
                pv, g * PARTS, vi, w
            )
            var chans = acc.slice[32, offset=0]().interleave(
                acc.slice[32, offset=32]()
            )
            out_o.unsafe_store[width=64](g * D + vi * 64, chans)


@always_inline
def _share_range(n: Int, share: Int, mut lo: Int) -> Int:
    """The first key `lo` and key count of thread `share`'s part of a core's
    `n` keys, in whole 4-key pools over `_SHARES` threads; the owner of the
    last whole pool also takes the tail."""
    var pooled = 4 * (n // 4)
    var per = 4 * ceildiv(n // 4, _SHARES)
    lo = share * per
    if per == 0:
        lo = 0
        return n if share == 0 else 0
    if lo >= pooled:
        return 0
    var hi = n if (share + 1) * per >= pooled else (share + 1) * per
    return hi - lo


@always_inline
def _burst(tid: Int, dst: Int, src: Int, size: Int, last: Bool) -> UInt32:
    """One copy of a burst: only the `last` takes a handle and orders after
    the earlier ones, so its wait covers the whole burst."""
    return DMAOps.submit_linear_burst(
        UInt32(tid),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=src),
        size,
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=dst),
        last,
    )


@always_inline
def _live_pages(cl: Int, page_size: Int) -> Int:
    """Pages of a row's table that hold its `cl` cached tokens and the new
    one."""
    return min(cl // page_size + 1, _LUT_WORDS)


@always_inline
def _load_ids_lut(
    tid: Int,
    t: Int,
    n: Int,
    lo: Int,
    cl: Int,
    o_ids: Int,
    o_lut: Int,
    selection: _I32P,
    kv_lut: _U32P,
    width: Int,
    lut_stride: Int,
    page_size: Int,
    last: Bool,
) -> UInt32:
    """DMA thread: submits row `t`'s `n` selected ids from `lo` and its page
    table into the VTCM at `o_ids`, `o_lut`, the table copy closing the burst
    when `last`."""
    var pages = _live_pages(cl, page_size)
    _ = _burst(tid, o_ids, Int(selection) + (t * width + lo) * 4, n * 4, False)
    return _burst(tid, o_lut, Int(kv_lut) + t * lut_stride * 4, pages * 4, last)


@always_inline
def _submit_share[
    D: Int, KV_I8: Bool = False, MapT: PageMap = NoPageMap
](
    mut page_map: MapT,
    thread_id: UInt32,
    n: Int,
    share: Int,
    live_pages: Int,
    o_ids: Int,
    o_lut: Int,
    o_k: Int,
    o_v: Int,
    kv_blocks: _F16P,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    mut handle: UInt32,
) -> Bool:
    """Submits this thread's share of a core's `n` selected K/V rows into
    `o_k`, `o_v` in `_GATHER_KEYS`-key chunks, all but the last waited here;
    returns whether `handle` is pending. A deferred `MapT` maps its blocks."""
    var lo = 0
    var cnt = _share_range(n, share, lo)
    comptime ROW = mxint8_row_pitch[D]() if KV_I8 else D * 2
    comptime kv_dtype = DType.int8 if KV_I8 else DType.float16
    var pending = False
    for c in range(0, cnt, _GATHER_KEYS):
        # The deferred map fences at each chunk: the previous one is done.
        if pending:
            _ = DMAOps.wait(handle)
        var at = lo + c
        handle = _msa_submit_selected_tile[
            D, 1, KV_I8, MapT != NoPageMap, MapT
        ](
            thread_id,
            ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
                unsafe_from_address=Int(kv_blocks)
            ),
            ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=o_lut
            ),
            ImmPointer[Int32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=o_ids + at * 4
            ),
            page_size,
            0,
            layer_idx,
            num_layers,
            min(_GATHER_KEYS, cnt - c),
            MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=o_k + at * ROW
            ),
            MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=o_v + at * ROW
            ),
            ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
            ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
            MutPointer[Float16, MutUnsafeUntrackedOrigin].unsafe_dangling(),
            MutPointer[Float16, MutUnsafeUntrackedOrigin].unsafe_dangling(),
            Pointer(to=page_map).as_unsafe_any_origin(),
            live_pages,
        )
        pending = True
    return pending


@inline(.never)
def qsa_attn_decode_partial_stage[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    width: Int,
    KV_I8: Bool = False,
    deferred_kv: Bool = False,
](
    q: _F16P,
    kv_blocks: _F16P,
    partials: _F32P,
    selection: _I32P,
    counts: _I32P,
    kv_lut: _U32P,
    cache_lengths: _U32P,
    rows: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    scale: Float32,
    page_size: Int,
    kv_elems: Int = 0,
):
    """Each core's partial of every decode row's selected attention. Row
    `r + 1`'s K/V gather, split over the HVX and DMA threads, hides behind row
    `r`'s compute. Deferred: `kv_elems` is in 64-element units."""
    comptime D = head_dim
    comptime assert D % 64 == 0 and n_q <= 4 and num_cores <= _MAX_CORES
    comptime assert not KV_I8 or D % 128 == 0, "int8 KV needs head_dim % 128"
    comptime FULL = (width - 3) // 4
    comptime KEYS_MAX = _per_core_const[num_cores, FULL]() + (width - 4 * FULL)
    comptime PARTS = ceildiv(KEYS_MAX, _KEY_GROUP)
    comptime TILE = PARTS * _KEY_GROUP
    comptime QB = n_q * D * 2
    comptime QSTRIDE = (QB + 2047) // 2048 * 2048
    comptime SP_BYTES = (n_q * TILE * 4 + 2047) // 2048 * 2048
    comptime PV_BYTES = (n_q * PARTS * D * 4 + 2047) // 2048 * 2048
    comptime O_META = _BASE
    comptime O_IDS = O_META + 2048
    # A core's ids: up to `KEYS_MAX` (515 with 4 cores at a full selection,
    # past the 2048 bytes of 512), double-buffered like the page tables.
    comptime IDS_BYTES = align_up(KEYS_MAX * 4, 2048)
    comptime O_Q = O_IDS + 2 * IDS_BYTES
    comptime O_SP = O_Q + 2 * QSTRIDE
    comptime O_PM = O_SP + SP_BYTES
    comptime O_PL = O_PM + 2 * 512
    comptime O_PV = O_PL + 2 * 512
    comptime O_LUT = O_PV + 2 * PV_BYTES
    comptime LUT_BYTES = align_up(_LUT_WORDS * 4, 2048)
    comptime O_K = O_LUT + 2 * LUT_BYTES
    comptime KT_BYTES = TILE * D * 2
    comptime O_V = O_K + 2 * KT_BYTES
    # The int8 raw tiles: fused rows (codes, scales) at their aligned pitch.
    comptime KR_BYTES = (
        align_up(TILE * mxint8_row_pitch[head_dim](), 2048) if KV_I8 else 0
    )
    comptime O_KR = O_V + 2 * KT_BYTES
    comptime O_VR = O_KR + 2 * KR_BYTES
    comptime O_END = O_VR + 2 * KR_BYTES
    comptime assert n_q * PARTS * 4 <= 512, "state scalars fit"
    comptime assert KEYS_MAX <= TILE
    comptime assert 2 * _META_ROWS * 4 <= 2048, "the row metadata fits"
    comptime assert (
        O_END <= RESIDENT_BASE
    ), "the selected attention's VTCM reaches the resident slots"

    var thread_id = UInt32(npu_thread_idx())
    var hvx = is_hvx(Int(thread_id))
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not hvx and not dma:
        return
    var tid = Int(thread_id)
    var core = Int(npu_core_idx())
    var share = tid if hvx else _SHARES - 1

    var meta = _I32P(unsafe_from_address=_vt(O_META))
    var k_vt = _F16P(unsafe_from_address=_vt(O_K))
    var v_vt = _F16P(unsafe_from_address=_vt(O_V))
    var q_vt = _F16P(unsafe_from_address=_vt(O_Q))
    var kr_vt = _U8P(unsafe_from_address=_vt(O_KR))
    var vr_vt = _U8P(unsafe_from_address=_vt(O_VR))
    var sp = _F32P(unsafe_from_address=_vt(O_SP))
    var pm = _F32P(unsafe_from_address=_vt(O_PM))
    var pl = _F32P(unsafe_from_address=_vt(O_PL))
    var pv = _F32P(unsafe_from_address=_vt(O_PV))
    var row_floats = qsa_attn_partial_row_floats(n_q, D)
    # Every gathering thread maps its own blocks, within its granule share;
    # a share whose pages exceed it is waited in pieces.
    comptime assert (
        _SHARE_GRANULES * _SHARES <= QSA_KV_MAP_GRANULES
        and QSA_KV_MAP_GRANULES <= KV_MAP_GRANULE_BUDGET
    ), "QSA decode: the page maps exceed the core's granule budget"
    comptime assert not (deferred_kv and KV_I8), "deferred KV is fp16 only"
    comptime map_slots = min(_GATHER_KEYS, KEYS_MAX) + 1
    comptime map_run_bytes = (
        _SHARE_GRANULES * KV_MAP_GRANULE_BYTES // map_slots
    )
    comptime MapT = KVPageMap[
        DType.float16, map_slots, map_run_bytes, _SHARE_GRANULES
    ] if deferred_kv else NoPageMap
    var page_map: MapT
    comptime if deferred_kv:
        var page_elems = 2 * num_layers * page_size * D
        if page_elems * 2 // KV_MAP_GRANULE_BYTES + 2 > _SHARE_GRANULES:
            abort("QSA decode: one cache page exceeds the map budget")
        page_map = KVPageMap[
            DType.float16, map_slots, map_run_bytes, _SHARE_GRANULES
        ](
            deferred_pool[DType.float16](kv_blocks, kv_elems),
            page_elems,
        )
    else:
        page_map = NoPageMap()

    var o_kraw = _vt(O_KR) if KV_I8 else _vt(O_K)
    var o_vraw = _vt(O_VR) if KV_I8 else _vt(O_V)
    comptime RAW_BYTES = KR_BYTES if KV_I8 else KT_BYTES
    for base in range(0, rows, _META_ROWS):
        var m = min(_META_ROWS, rows - base)
        if dma:
            _ = _burst(tid, _vt(O_META), Int(counts) + base * 4, m * 4, False)
            var h_meta = _burst(
                tid,
                _vt(O_META) + _META_ROWS * 4,
                Int(cache_lengths) + base * 4,
                m * 4,
                True,
            )
            _ = DMAOps.wait(h_meta)
        sync_hvx_and_dma_threads(thread_id)
        # Prologue: rows 0 and 1's ids and tables (buffers 0 and 1) and row
        # 0's q, then every thread's share of row 0's K and V.
        if dma:
            for x in range(min(2, m)):
                var lo = 0
                var n = _core_range[num_cores](
                    Int(meta.unsafe_offset(x)[]), core, lo
                )
                if n > 0:
                    _ = _load_ids_lut(
                        tid,
                        base + x,
                        n,
                        lo,
                        Int(meta.unsafe_offset(_META_ROWS + x)[]),
                        _vt(O_IDS) + x * IDS_BYTES,
                        _vt(O_LUT) + x * LUT_BYTES,
                        selection,
                        kv_lut,
                        width,
                        lut_stride,
                        page_size,
                        False,
                    )
            _ = DMAOps.wait(_burst(tid, _vt(O_Q), Int(q) + base * QB, QB, True))
        sync_hvx_and_dma_threads(thread_id)
        var h_kv = UInt32(0)
        var lo0 = 0
        var n0 = _core_range[num_cores](Int(meta[]), core, lo0)
        if n0 > 0:
            if _submit_share[D, KV_I8, MapT](
                page_map,
                thread_id,
                n0,
                share,
                _live_pages(Int(meta.unsafe_offset(_META_ROWS)[]), page_size),
                _vt(O_IDS),
                _vt(O_LUT),
                o_kraw,
                o_vraw,
                kv_blocks,
                page_size,
                num_layers,
                layer_idx,
                h_kv,
            ):
                _ = DMAOps.wait(h_kv)
        sync_hvx_and_dma_threads(thread_id)
        for r in range(m):
            var cur = r & 1
            var nxt = cur ^ 1
            var pending = False
            var meta_pending = False
            var h_meta = UInt32(0)
            if r + 1 < m:
                var lo = 0
                var n = _core_range[num_cores](
                    Int(meta.unsafe_offset(r + 1)[]), core, lo
                )
                if dma:
                    # Buffer `cur`'s ids and table are dead: row r's gather
                    # was waited before the last barrier.
                    var n2 = 0
                    var lo2 = 0
                    if r + 2 < m:
                        n2 = _core_range[num_cores](
                            Int(meta.unsafe_offset(r + 2)[]), core, lo2
                        )
                    if n2 > 0:
                        h_meta = _load_ids_lut(
                            tid,
                            base + r + 2,
                            n2,
                            lo2,
                            Int(meta.unsafe_offset(_META_ROWS + r + 2)[]),
                            _vt(O_IDS) + cur * IDS_BYTES,
                            _vt(O_LUT) + cur * LUT_BYTES,
                            selection,
                            kv_lut,
                            width,
                            lut_stride,
                            page_size,
                            n == 0,
                        )
                        meta_pending = True
                    if n > 0:
                        h_meta = _burst(
                            tid,
                            _vt(O_Q) + nxt * QSTRIDE,
                            Int(q) + (base + r + 1) * QB,
                            QB,
                            True,
                        )
                        meta_pending = True
                if n > 0:
                    pending = _submit_share[D, KV_I8, MapT](
                        page_map,
                        thread_id,
                        n,
                        share,
                        _live_pages(
                            Int(meta.unsafe_offset(_META_ROWS + r + 1)[]),
                            page_size,
                        ),
                        _vt(O_IDS) + nxt * IDS_BYTES,
                        _vt(O_LUT) + nxt * LUT_BYTES,
                        o_kraw + nxt * RAW_BYTES,
                        o_vraw + nxt * RAW_BYTES,
                        kv_blocks,
                        page_size,
                        num_layers,
                        layer_idx,
                        h_kv,
                    )
            if hvx:
                var lo = 0
                var n = _core_range[num_cores](
                    Int(meta.unsafe_offset(r)[]), core, lo
                )
                _attn_parts[n_q, D, PARTS, KV_I8](
                    q_vt.unsafe_offset(cur * (QSTRIDE // 2)),
                    k_vt.unsafe_offset(cur * (TILE * D)),
                    v_vt.unsafe_offset(cur * (TILE * D)),
                    sp,
                    pm.unsafe_offset(cur * 128),
                    pl.unsafe_offset(cur * 128),
                    pv.unsafe_offset(cur * (PV_BYTES // 4)),
                    n,
                    tid,
                    scale,
                    TILE,
                    kr_vt.unsafe_offset(cur * KR_BYTES),
                    vr_vt.unsafe_offset(cur * KR_BYTES),
                )
                if r > 0:
                    var prow = partials.unsafe_offset(
                        (base + r - 1) * row_floats
                    )
                    _attn_combine[n_q, D, PARTS](
                        pm.unsafe_offset(nxt * 128),
                        pl.unsafe_offset(nxt * 128),
                        pv.unsafe_offset(nxt * (PV_BYTES // 4)),
                        prow.unsafe_offset(core * n_q * D),
                        prow.unsafe_offset(_MAX_CORES * n_q * D),
                        prow.unsafe_offset(_MAX_CORES * n_q * D + 64),
                        core,
                        tid,
                    )
            if pending:
                _ = DMAOps.wait(h_kv)
            if meta_pending:
                _ = DMAOps.wait(h_meta)
            sync_hvx_and_dma_threads(thread_id)
        if hvx:
            var last = (m - 1) & 1
            var prow = partials.unsafe_offset((base + m - 1) * row_floats)
            _attn_combine[n_q, D, PARTS](
                pm.unsafe_offset(last * 128),
                pl.unsafe_offset(last * 128),
                pv.unsafe_offset(last * (PV_BYTES // 4)),
                prow.unsafe_offset(core * n_q * D),
                prow.unsafe_offset(_MAX_CORES * n_q * D),
                prow.unsafe_offset(_MAX_CORES * n_q * D + 64),
                core,
                tid,
            )
    # Every share was waited before its barrier, so the mapped runs can go.
    comptime if deferred_kv:
        page_map.release()
    # The partials are HVX stores to DDR, read by DMA behind the layer's
    # global barrier, which fences only its last arriver: each thread drains
    # its own stores.
    if hvx:
        _syncht()
    glm53_stamp(ST_QL_ATTN_BLOCKS)


@always_inline
def _per_core_const[num_cores: Int, full: Int]() -> Int:
    """`_per_core` at compile time: keys per core of a full selection."""
    return 4 * ceildiv(full, num_cores)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _merge_slice[
    n_q: Int, D: Int, NC: Int
](
    ostg: _F32P,
    mb: _F32P,
    lb: _F32P,
    wb: _F32P,
    gate: _F16P,
    dst: _F16P,
    base: Int,
):
    """Output dims `[base, base + 48)` of one row: merges the `NC` partials
    staged in `ostg[core][64]` (lane `l` is dim `base + l`; lanes past 48
    unused) with the per-head weights from the m / l tables `mb`, `lb`."""
    comptime LANE = iota[DType.int32, 32]()
    comptime NEG = SIMD[DType.float32, 32](_NEG)
    var h0 = base // D
    var h1 = min(h0 + 1, n_q - 1)
    var ok = LANE.lt(SIMD[DType.int32, 32](NC))
    var invs = Array[Float32, 2](fill=Float32(0))
    for hh in range(2):
        var h = h0 if hh == 0 else h1
        var mv = ok.select(mb.unsafe_load[width=32, alignment=128](h * 32), NEG)
        var M = reduce_max(mv)[0]
        var w = ok.select(
            exp_approx(mv - SIMD[DType.float32, 32](M)),
            SIMD[DType.float32, 32](0),
        )
        wb.unsafe_store[width=32, alignment=128](h * 32, w)
        var lv = lb.unsafe_load[width=32, alignment=128](h * 32)
        var L = (ok.select(lv, SIMD[DType.float32, 32](0)) * w).reduce_add()
        invs[hh] = (Float32(1) / L) if L > 0 else Float32(0)
    for half in range(2):
        var d = SIMD[DType.int32, 32](base + 32 * half) + LANE
        var in_h1 = d.ge(SIMD[DType.int32, 32]((h0 + 1) * D))
        var acc = SIMD[DType.float32, 32](0)
        for j in range(NC):
            var w0 = SIMD[DType.float32, 32](wb.unsafe_offset(h0 * 32 + j)[])
            var w1 = SIMD[DType.float32, 32](wb.unsafe_offset(h1 * 32 + j)[])
            acc += ostg.unsafe_load[width=32, alignment=128](
                j * 64 + 32 * half
            ) * (in_h1.select(w1, w0))
        acc = acc * in_h1.select(
            SIMD[DType.float32, 32](invs[1]), SIMD[DType.float32, 32](invs[0])
        )
        var attn = acc.cast[DType.float16]().cast[DType.float32]()
        var gv = gate.unsafe_load[width=32, alignment=64](32 * half).cast[
            DType.float32
        ]()
        var s = rcp_approx_fp32(
            exp_approx_fp32(-gv.clamp(-30.0, 30.0))
            + SIMD[DType.float32, 32](1.0)
        )
        var o = (attn * s.cast[DType.float16]().cast[DType.float32]()).cast[
            DType.float16
        ]()
        dst.unsafe_store[alignment=64](32 * half, o)


@inline(.never)
def qsa_attn_decode_merge_gate_stage[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
](partials: _F32P, qg: _F16P, gated: _F16P, rows: Int,):
    """`gated = merge(partials) * sigmoid(gate)` over `[rows, n_q * D]`: core
    `c` takes output dims `[48 c, 48 c + 48)` of each row."""
    comptime D = head_dim
    comptime Q = n_q * D
    comptime IN = 2 * Q
    comptime SL = 48
    comptime assert (
        num_cores <= _MAX_CORES
        and _MAX_CORES % num_cores == 0
        and Q == _MAX_CORES * SL
    )
    comptime RATIO = _MAX_CORES // num_cores
    comptime SLOT = 8192
    comptime O_OSTG = 0
    comptime O_MB = O_OSTG + _MAX_CORES * 256
    comptime O_LB = O_MB + 512
    comptime O_WB = O_LB + 512
    comptime O_GB = O_WB + 512
    comptime O_OUT = O_GB + 256
    comptime assert O_OUT + 128 <= SLOT
    var thread_id = UInt32(npu_thread_idx())
    var hvx = is_hvx(Int(thread_id))
    var dma = thread_id == QSA_SCORE_DMA_THREAD
    if not hvx and not dma:
        return
    var tid = Int(thread_id)
    var core = Int(npu_core_idx())
    var row_floats = qsa_attn_partial_row_floats(n_q, D)

    # Unit `u` is row `u // RATIO`, slice `u % RATIO`: a core takes `RATIO`
    # consecutive 48-dim slices when the SoC has fewer than 16 cores.
    var units = rows * RATIO
    for u0 in range(0, units, _MERGE_UNITS):
        var cn = min(_MERGE_UNITS, units - u0)
        if dma:
            # One burst per pass: only the last copy keeps a handle.
            var h_last = UInt32(0)
            for j in range(cn):
                var t = (u0 + j) // RATIO
                var base = (core * RATIO + (u0 + j) % RATIO) * SL
                var h0 = base // D
                var seg0 = min(base + SL, (h0 + 1) * D) - base
                var seg1 = SL - seg0
                var slot = _vt(_BASE + j * SLOT)
                var prow = Int(partials) + t * row_floats * 4
                _ = DMAOps.submit_2d_region(
                    thread_id,
                    _U8P(unsafe_from_address=prow + (base) * 4),
                    _U8P(unsafe_from_address=slot + O_OSTG),
                    UInt32(num_cores),
                    UInt32(seg0 * 4),
                    UInt32(256),
                    UInt32(Q * 4),
                    False,
                    True,
                    0,
                )
                if seg1 > 0:
                    _ = DMAOps.submit_2d_region(
                        thread_id,
                        _U8P(unsafe_from_address=prow + (base + seg0) * 4),
                        _U8P(unsafe_from_address=slot + O_OSTG + seg0 * 4),
                        UInt32(num_cores),
                        UInt32(seg1 * 4),
                        UInt32(256),
                        UInt32(Q * 4),
                        False,
                        True,
                        0,
                    )
                var ml = prow + _MAX_CORES * Q * 4
                _ = DMAOps.submit_2d_region(
                    thread_id,
                    _U8P(unsafe_from_address=ml),
                    _U8P(unsafe_from_address=slot + O_MB),
                    UInt32(n_q),
                    UInt32(_MAX_CORES * 4),
                    UInt32(128),
                    UInt32(_MAX_CORES * 4),
                    False,
                    True,
                    0,
                )
                _ = DMAOps.submit_2d_region(
                    thread_id,
                    _U8P(unsafe_from_address=ml + 256),
                    _U8P(unsafe_from_address=slot + O_LB),
                    UInt32(n_q),
                    UInt32(_MAX_CORES * 4),
                    UInt32(128),
                    UInt32(_MAX_CORES * 4),
                    False,
                    True,
                    0,
                )
                var gsrc = (
                    Int(qg) + (t * IN + (2 * h0 + 1) * D + (base - h0 * D)) * 2
                )
                var last = j == cn - 1
                h_last = _burst(
                    tid, slot + O_GB, gsrc, seg0 * 2, last and seg1 == 0
                )
                if seg1 > 0:
                    h_last = _burst(
                        tid,
                        slot + O_GB + seg0 * 2,
                        Int(qg) + (t * IN + (2 * (h0 + 1) + 1) * D) * 2,
                        seg1 * 2,
                        last,
                    )
            _ = DMAOps.wait(h_last)
        sync_hvx_and_dma_threads(thread_id)
        if hvx:
            for j in range(tid, cn, _NT):
                var slot = _BASE + j * SLOT
                var base = (core * RATIO + (u0 + j) % RATIO) * SL
                _merge_slice[n_q, D, num_cores](
                    _F32P(unsafe_from_address=_vt(slot + O_OSTG)),
                    _F32P(unsafe_from_address=_vt(slot + O_MB)),
                    _F32P(unsafe_from_address=_vt(slot + O_LB)),
                    _F32P(unsafe_from_address=_vt(slot + O_WB)),
                    _F16P(unsafe_from_address=_vt(slot + O_GB)),
                    _F16P(unsafe_from_address=_vt(slot + O_OUT)),
                    base,
                )
        sync_hvx_and_dma_threads(thread_id)
        if dma:
            var h_st = UInt32(0)
            for j in range(cn):
                var t = (u0 + j) // RATIO
                var base = (core * RATIO + (u0 + j) % RATIO) * SL
                h_st = _burst(
                    tid,
                    Int(gated) + (t * Q + base) * 2,
                    _vt(_BASE + j * SLOT + O_OUT),
                    SL * 2,
                    j == cn - 1,
                )
            _ = DMAOps.wait(h_st)
    glm53_stamp(ST_QL_ATTN_MERGE)
