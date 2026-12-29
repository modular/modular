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
"""Row-local stages of the Qwen3.8 QSA layer on Dragonfly that no separate op
provides as a body: the q/k head norms with the kernel lane permute, the
indexer's query norm, the output gate, and the decode rope + KV store."""

from std.math import sqrt

from qaic_max.sync import _syncht
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    num_hvx_threads,
    npu_num_cores,
    npu_thread_idx,
)

from ..glm53.dsa_decode_core import _copy, _dma, _vt
from ..attention.qsa.compress_keys import (
    _qsa_cache_row,
    _qsa_cache_row_i8,
    _qsa_scale_row,
)
from ..attention.qsa.store_index_key import _qsa_batch_of
from ..glm53.indexer import F16Ptr, I32Ptr, I8Ptr, U32Ptr
from ..kv_cache.deferred import KV_BLOCK_MAP_GRANULES, KVBlockMapping
from ..rope_split_store import (
    VW,
    _copy_vec,
    _quant_store_i8_mxblock,
    _rope_one_head,
    has_rope_base,
    mxint8_block,
    mxint8_row_bytes,
    mxint8_row_pitch,
    mxint8_row_stride,
)
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from qaic_max.dma import DMAOps
from qaic_max.mapping import DeferredBuffer
from ..state_space.deferred_state import deferred_pool
from .qsa_select import QSA_SELECT_VTCM_END

comptime _BASE = 4096
"""Past the 128 bytes the HMX bias init writes at the VTCM base."""
comptime _QK_PREP_SLOT_MAX = 16384
"""Bytes per thread `qsa_qk_prep_stage` may use."""
comptime _INDEX_Q_BASE = _BASE + HVX_BESIDE_HMX * _QK_PREP_SLOT_MAX
"""Where `qsa_index_q_norm_rope_stage`'s slots start: past every thread's
`qsa_qk_prep_stage` slot. One thread may still be in the q/k prep while
another of its core runs the indexer norm."""
comptime _ROPE_STORE_BASE = (QSA_SELECT_VTCM_END + 2047) // 2048 * 2048
"""Where `qsa_rope_store_stage`'s slots start: past every lane's select slot.
A thread of a core may still be selecting (the split select's lane 0 merges
last) while another starts the rope store."""
comptime QSA_STORE_MAP_GRANULES: Int = (
    (num_hvx_threads() + 1) * 2 * KV_BLOCK_MAP_GRANULES
)
"""Granules the deferred store stages hold on one core: a codes and a scales
block map on each of its threads."""
comptime _STORE_BATCH_MAX = 63
"""Sequences the prefetch holds `row_offsets` (`batch + 1` words in 256 bytes)
and `cache_lengths` of."""
comptime _PRE_ROWS = 64
"""Decode rows the prefetch holds a table row and a page word for: every row of
a row-wide launch."""
comptime _PRE_BASE = (
    _INDEX_Q_BASE + HVX_BESIDE_HMX * 8192 + 2047
) // 2048 * 2048
"""Prefetch area: `row_offsets` at +0, `cache_lengths` at +256, the positions
at +512, then per row 512 bytes: the rope-table row at +0 and the page word at
+256. Past every q/k prep slot, which runs while it fills, and the larger-batch
path's index norm slots."""
comptime _PRE_OFFS = 0
comptime _PRE_LENS = 256
comptime _PRE_POS = 512
comptime _PRE_ROWS_AT = 1024
comptime _PRE_END = _PRE_ROWS_AT + _PRE_ROWS * 512
comptime _W = 32
"""f32 lanes of one HVX vector."""
comptime _F32x = SIMD[DType.float32, _W]
comptime _F16x = SIMD[DType.float16, _W]


@always_inline
def _rms_head[
    HD: Int,
    eps: Float32,
    multiply_before_cast: Bool,
    ROT_HALF: Int,
    NOPE_HALF: Int,
    PERMUTE: Bool,
](x: F16Ptr, gain: F16Ptr, y: F16Ptr):
    """`y = rms_norm(x) * (1 + gain)` over one head of `HD` fp16 values, with
    `RMSNorm`'s cast order."""
    comptime assert HD % _W == 0
    comptime assert ROT_HALF % _W == 0 and NOPE_HALF % _W == 0
    var acc = _F32x(0)
    for i in range(0, HD, _W):
        var v = x.unsafe_load[width=_W, alignment=64](i).cast[.float32]()
        acc += v * v
    var scale = Float32(1) / sqrt(acc.reduce_add() / Float32(HD) + eps)
    for i in range(0, HD, _W):
        var v = x.unsafe_load[width=_W, alignment=64](i).cast[.float32]()
        var g = (
            (gain.unsafe_load[width=_W, alignment=64](i).cast[.float32]() + 1.0)
            .cast[.float16]()
            .cast[.float32]()
        )
        var o: _F16x
        comptime if multiply_before_cast:
            o = (v * scale * g).cast[.float16]()
        else:
            o = ((v * scale).cast[.float16]().cast[.float32]() * g).cast[
                .float16
            ]()
        var j = i
        comptime if PERMUTE:
            if i >= ROT_HALF and i < 2 * ROT_HALF:
                j = i + NOPE_HALF
            elif i >= 2 * ROT_HALF and i < 2 * ROT_HALF + NOPE_HALF:
                j = i - ROT_HALF
        y.unsafe_store[alignment=64](j, o)


@always_inline
def _row_range(
    rows: Int, num_cores: Int, mut first: Int, mut step: Int
) -> Bool:
    """This thread's first row and stride; false for a thread with no rows
    (a core past `num_cores`, the HMX thread)."""
    var tid = Int(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores or tid >= HVX_BESIDE_HMX or tid == Int(hmx_thread_id()):
        return False
    first = core * HVX_BESIDE_HMX + tid
    step = cores * HVX_BESIDE_HMX
    return True


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_qk_prep_stage[
    num_cores: Int,
    n_q: Int,
    HD: Int,
    ROT_HALF: Int,
    NOPE_HALF: Int,
    eps: Float32,
](
    qg: F16Ptr,
    kp: F16Ptr,
    vp: F16Ptr,
    qkv_k: F16Ptr,
    q_gain: F16Ptr,
    k_gain: F16Ptr,
    rows: Int,
):
    """From the three projections' rows (`qg` is `n_q x (q | gate)`, `kp` and
    `vp` one head each, `HD` wide) to the kernel's row `[q x n_q | k | v]`:
    `q_norm` on each q head and `k_norm` on k, each with the lane permute."""
    comptime IN = (2 * n_q + 2) * HD
    comptime OUT = (n_q + 2) * HD
    comptime SLOT = IN * 2 + OUT * 2 + 2 * HD * 2
    comptime assert SLOT <= _QK_PREP_SLOT_MAX
    var first = 0
    var step = 0
    # A thread with no rows issues no copies, so none is left unwaited.
    if not _row_range(rows, num_cores, first, step) or first >= rows:
        return
    var tid = Int(npu_thread_idx())
    var slot = _vt(_BASE + tid * SLOT)
    var xin = F16Ptr(unsafe_from_address=slot)
    var xout = F16Ptr(unsafe_from_address=slot + IN * 2)
    var wq = F16Ptr(unsafe_from_address=slot + IN * 2 + OUT * 2)
    var wk = F16Ptr(unsafe_from_address=slot + IN * 2 + OUT * 2 + HD * 2)
    # The gains land with the first row's reads.
    var h_wq = _dma(tid, Int(wq), Int(q_gain), HD * 2)
    var h_wk = _dma(tid, Int(wk), Int(k_gain), HD * 2)
    var gains_pending = True
    var h_out = UInt32(0)
    var out_pending = False
    for t in range(first, rows, step):
        var h_q = _dma(
            tid, Int(xin), Int(qg) + t * 2 * n_q * HD * 2, 2 * n_q * HD * 2
        )
        var h_k = _dma(
            tid, Int(xin) + 2 * n_q * HD * 2, Int(kp) + t * HD * 2, HD * 2
        )
        var h_v = _dma(
            tid, Int(xin) + (2 * n_q + 1) * HD * 2, Int(vp) + t * HD * 2, HD * 2
        )
        if gains_pending:
            _ = DMAOps.wait(h_wq)
            _ = DMAOps.wait(h_wk)
            gains_pending = False
        _ = DMAOps.wait(h_q)
        _ = DMAOps.wait(h_k)
        _ = DMAOps.wait(h_v)
        # The previous row's store still reads `xout`.
        if out_pending:
            _ = DMAOps.wait(h_out)
        comptime for h in range(n_q):
            _rms_head[HD, eps, False, ROT_HALF, NOPE_HALF, True](
                xin.unsafe_offset(2 * h * HD), wq, xout.unsafe_offset(h * HD)
            )
        _rms_head[HD, eps, False, ROT_HALF, NOPE_HALF, True](
            xin.unsafe_offset(2 * n_q * HD), wk, xout.unsafe_offset(n_q * HD)
        )
        for i in range(0, HD, _W):
            xout.unsafe_store[alignment=64](
                (n_q + 1) * HD + i,
                xin.unsafe_load[width=_W, alignment=64]((2 * n_q + 1) * HD + i),
            )
        h_out = _dma(tid, Int(qkv_k) + t * OUT * 2, Int(xout), OUT * 2)
        out_pending = True
    if out_pending:
        _ = DMAOps.wait(h_out)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_index_q_norm_rope_stage[
    num_cores: Int,
    n_heads: Int,
    HD: Int,
    row_len: Int,
    rot: Int,
    eps: Float32,
](
    idx_qk: F16Ptr,
    roped: F16Ptr,
    gain: F16Ptr,
    table: F16Ptr,
    positions: I32Ptr,
    rows: Int,
    row_offsets: U32Ptr = U32Ptr.unsafe_dangling(),
    batch: Int = 0,
    rope_base: I32Ptr = I32Ptr.unsafe_dangling(),
):
    """The indexer's `q_layernorm` (`RMSNorm`, weight offset 1, multiply
    before cast) and query rope (HF `rotate_half` on the leading `rot`
    channels) on the first `n_heads` heads of each `idx_qk` row (`row_len`
    wide), into `roped [rows, n_heads*HD]`; the row stays in VTCM between."""
    comptime IN = n_heads * HD
    comptime SLOT = IN * 4 + HD * 2 + rot * 2
    comptime assert SLOT <= 8192, "fits the index norm slot"
    var first = 0
    var step = 0
    if not _row_range(rows, num_cores, first, step):
        return
    var tid = Int(npu_thread_idx())
    var slot = _vt(_INDEX_Q_BASE + tid * SLOT)
    var xin = F16Ptr(unsafe_from_address=slot)
    var xout = F16Ptr(unsafe_from_address=slot + IN * 2)
    var w = F16Ptr(unsafe_from_address=slot + IN * 4)
    var cs = F16Ptr(unsafe_from_address=slot + IN * 4 + HD * 2)
    _copy(tid, Int(w), Int(gain), HD * 2)
    for t in range(first, rows, step):
        var pos = Int(positions.unsafe_load(t))
        if has_rope_base(rope_base):
            pos += Int(
                rope_base.unsafe_load(_qsa_batch_of(row_offsets, batch, t))
            )
        var h_cs = _dma(tid, Int(cs), Int(table) + pos * rot * 2, rot * 2)
        _copy(tid, Int(xin), Int(idx_qk) + t * row_len * 2, IN * 2)
        _ = DMAOps.wait(h_cs)
        comptime for h in range(n_heads):
            _rms_head[HD, eps, True, 0, 0, False](
                xin.unsafe_offset(h * HD), w, xout.unsafe_offset(h * HD)
            )
            _rope_one_head[interleaved=False, W=VW](
                xout, h * HD, xin, h * HD, cs, 0, rot, HD
            )
        _copy(tid, Int(roped) + t * IN * 2, Int(xin), IN * 2)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_gate_stage[
    num_cores: Int, n_q: Int, HD: Int
](attn: F16Ptr, proj: F16Ptr, gated: F16Ptr, rows: Int):
    """`gated = attn * sigmoid(gate)` over `[rows, n_q * HD]`, the gate of
    head `h` read from the q projection's row (`n_q x (q | gate)`) at
    `(2h + 1) * HD`."""
    comptime Q = n_q * HD
    comptime IN = 2 * n_q * HD
    comptime SLOT = 3 * Q * 2
    var first = 0
    var step = 0
    if not _row_range(rows, num_cores, first, step):
        return
    var tid = Int(npu_thread_idx())
    var slot = _vt(_BASE + tid * SLOT)
    var a = F16Ptr(unsafe_from_address=slot)
    var g = F16Ptr(unsafe_from_address=slot + Q * 2)
    var o = F16Ptr(unsafe_from_address=slot + 2 * Q * 2)
    for t in range(first, rows, step):
        _copy(tid, Int(a), Int(attn) + t * Q * 2, Q * 2)
        comptime for h in range(n_q):
            _copy(
                tid,
                Int(g) + h * HD * 2,
                Int(proj) + (t * IN + (2 * h + 1) * HD) * 2,
                HD * 2,
            )
        for i in range(0, Q, _W):
            var gv = g.unsafe_load[width=_W, alignment=64](i).cast[.float32]()
            var av = a.unsafe_load[width=_W, alignment=64](i).cast[.float32]()
            # sigmoid rounds to fp16 before the product, as the graph's does.
            var s = rcp_approx_fp32(
                exp_approx_fp32(-gv.clamp(-30.0, 30.0)) + 1.0
            )
            o.unsafe_store[alignment=64](
                i, (av * s.cast[.float16]().cast[.float32]()).cast[.float16]()
            )
        _copy(tid, Int(gated) + t * Q * 2, Int(o), Q * 2)


@always_inline
def _idx_code_va(
    mut mapping: KVBlockMapping[DType.int8],
    buf: DeferredBuffer[DType.int8],
    phys: Int,
    in_page: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    row_bytes: Int,
    planes: Int,
) -> Int:
    """The mapped address of a deferred index cache's row (plane 0): the block
    of page `phys` holds `planes` planes of `num_layers` layers of rows."""
    var block = planes * num_layers * page_size * row_bytes
    var va = Int(mapping.block(buf, phys, block))
    return va + (layer_idx * page_size + in_page) * row_bytes


@always_inline
def _idx_scale_va(
    mut mapping: KVBlockMapping[DType.float16],
    buf: DeferredBuffer[DType.float16],
    phys: Int,
    in_page: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    nblk: Int,
) -> Int:
    """`_idx_code_va` for the int8 cache's scales."""
    var va = Int(mapping.block(buf, phys, num_layers * page_size * nblk))
    return va + (layer_idx * page_size + in_page) * nblk * 2


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_store_index_key_stage[
    num_cores: Int, HD: Int, deferred: Bool = False
](
    idx_qk: F16Ptr,
    key_col: Int,
    row_len: Int,
    blocks: F16Ptr,
    lut: U32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    rows: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    idx_bytes: Int = 0,
):
    """`qsa_store_index_key_npu` over the raw key at column `key_col` of each
    `idx_qk` row, at the cache row `_qsa_cache_row` gives. With `deferred` the
    cache is a handle of `idx_bytes` 64-byte units; a thread maps its block."""
    var first = 0
    var step = 0
    if not _row_range(rows, num_cores, first, step):
        return
    var code_buf = deferred_pool[DType.int8](
        blocks.unsafe_bitcast[Int8](), idx_bytes
    )
    var code_map = KVBlockMapping[DType.int8]()
    for t in range(first, rows, step):
        var b = _qsa_batch_of(row_offsets, batch, t)
        var abs_pos = (
            Int(cache_lengths.unsafe_offset(b)[])
            + t
            - Int(row_offsets.unsafe_offset(b)[])
        )
        var dst: F16Ptr
        comptime if deferred:
            var page, in_page = divmod(abs_pos, page_size)
            var phys = Int(lut.unsafe_offset(b * lut_stride + page)[])
            dst = F16Ptr(
                unsafe_from_address=_idx_code_va(
                    code_map,
                    code_buf,
                    phys,
                    in_page,
                    page_size,
                    num_layers,
                    layer_idx,
                    HD * 2,
                    2,
                )
            )
        else:
            dst = _qsa_cache_row[DType.float16](
                blocks,
                lut,
                b,
                abs_pos,
                page_size,
                lut_stride,
                num_layers,
                layer_idx,
                HD,
            )
        _copy_vec[W=VW](idx_qk, t * row_len + key_col, dst, 0, HD)
        # The store must land before the next row can replace the mapping.
        comptime if deferred:
            _syncht()
    _syncht()
    _ = code_map^


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_store_index_key_i8_stage[
    num_cores: Int, HD: Int, deferred: Bool = False
](
    idx_qk: F16Ptr,
    key_col: Int,
    row_len: Int,
    blocks: I8Ptr,
    scales: F16Ptr,
    lut: U32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    rows: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    idx_bytes: Int = 0,
    scales_elems: Int = 0,
):
    """`qsa_store_index_key_stage` for the int8 cache, quantized in VTCM by
    `_quant_store_i8_mxblock`. With `deferred` the codes and scales pools are
    handles (`idx_bytes`, `scales_elems`); each thread maps its blocks."""
    comptime NBLK = HD // mxint8_block[HD]()
    comptime SLOT = HD * 4
    var first = 0
    var step = 0
    if not _row_range(rows, num_cores, first, step):
        return
    var tid = Int(npu_thread_idx())
    var slot = _vt(_BASE + tid * SLOT)
    var xin = F16Ptr(unsafe_from_address=slot)
    var codes = I8Ptr(unsafe_from_address=slot + HD * 2)
    var scale = F16Ptr(unsafe_from_address=slot + HD * 3)
    var code_buf = deferred_pool[DType.int8](blocks, idx_bytes)
    var scale_buf = deferred_pool[DType.float16](scales, scales_elems)
    var code_map = KVBlockMapping[DType.int8]()
    var scale_map = KVBlockMapping[DType.float16]()
    for t in range(first, rows, step):
        var b = _qsa_batch_of(row_offsets, batch, t)
        var abs_pos = (
            Int(cache_lengths.unsafe_offset(b)[])
            + t
            - Int(row_offsets.unsafe_offset(b)[])
        )
        _copy(tid, Int(xin), Int(idx_qk) + (t * row_len + key_col) * 2, HD * 2)
        _quant_store_i8_mxblock[BS=mxint8_block[HD]()](
            xin, 0, codes, 0, scale, 0, HD
        )
        var dst: Int
        var sdst: Int
        comptime if deferred:
            var page, in_page = divmod(abs_pos, page_size)
            var phys = Int(lut.unsafe_offset(b * lut_stride + page)[])
            dst = _idx_code_va(
                code_map,
                code_buf,
                phys,
                in_page,
                page_size,
                num_layers,
                layer_idx,
                HD,
                1,
            )
            sdst = _idx_scale_va(
                scale_map,
                scale_buf,
                phys,
                in_page,
                page_size,
                num_layers,
                layer_idx,
                NBLK,
            )
        else:
            dst = Int(
                _qsa_cache_row_i8(
                    blocks,
                    lut,
                    b,
                    abs_pos,
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    HD,
                )
            )
            sdst = Int(
                _qsa_scale_row(
                    scales,
                    lut,
                    b,
                    abs_pos,
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    NBLK,
                )
            )
        var hc = _dma(tid, dst, Int(codes), HD)
        var hs = _dma(tid, sdst, Int(scale), NBLK * 2)
        _ = DMAOps.wait(hc)
        _ = DMAOps.wait(hs)
    _ = code_map^
    _ = scale_map^


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_rope_store_stage[
    num_cores: Int,
    n_q: Int,
    HD: Int,
    KV_I8: Bool = False,
    deferred_kv: Bool = False,
](
    qkv: F16Ptr,
    freqs: F16Ptr,
    q_out: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    kv_blocks: F16Ptr,
    lut: U32Ptr,
    rows: Int,
    batch: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    rope_base: I32Ptr = I32Ptr.unsafe_dangling(),
    kv_elems: Int = 0,
):
    """`rope_split_store_paged_ragged_device` for the decode kernel over (row, q
    head) and (row, K and V) items. `KV_I8` stores int8 codes then fp16 scales;
    with `deferred_kv` the pool is a handle and each thread maps its block."""
    comptime assert not KV_I8 or HD % 128 == 0, "int8 KV needs head_dim % 128"
    comptime assert not (deferred_kv and KV_I8), "deferred KV is fp16 only"
    comptime ROW = (n_q + 2) * HD
    comptime Q = n_q * HD
    comptime ITEMS = n_q + 1
    comptime HEAD_BYTES = HD * 2
    comptime RB = mxint8_row_bytes[HD]() if KV_I8 else 0
    comptime RP = mxint8_row_pitch[HD]() if KV_I8 else 0
    comptime RS = mxint8_row_stride[HD]() if KV_I8 else 0
    # x, f, y, then the K and V rows (codes, scales), `RP` apart.
    comptime CODES_AT = 3 * HEAD_BYTES
    comptime SLOT = CODES_AT + 2 * RP if KV_I8 else 3 * HEAD_BYTES
    comptime assert (
        _ROPE_STORE_BASE + HVX_BESIDE_HMX * SLOT
        <= DRAGONFLY_VTCM_BYTES - (256 << 10)
    ), "the rope store's slots fit past the select's"
    var first = 0
    var step = 0
    if not _row_range(rows, num_cores, first, step):
        return
    var tid = Int(npu_thread_idx())
    var slot = _vt(_ROPE_STORE_BASE + tid * SLOT)
    var x = F16Ptr(unsafe_from_address=slot)
    var f = F16Ptr(unsafe_from_address=slot + HEAD_BYTES)
    var y = F16Ptr(unsafe_from_address=slot + 2 * HEAD_BYTES)
    var blk_stride = 2 * num_layers * page_size * HD
    var k_off = layer_idx * page_size * HD
    var v_off = num_layers * page_size * HD + k_off
    var kv_buf = deferred_pool[DType.float16](kv_blocks, kv_elems)
    var mapping = KVBlockMapping[DType.float16]()
    for item in range(first, rows * ITEMS, step):
        var t, h = divmod(item, ITEMS)
        var b = _qsa_batch_of(row_offsets, batch, t)
        var pos = (
            Int(cache_lengths.unsafe_load(b))
            + t
            - Int(row_offsets.unsafe_load(b))
        )
        var freq_row = pos
        if has_rope_base(rope_base):
            freq_row += Int(rope_base.unsafe_load(b))
        var hf = _dma(
            tid, Int(f), Int(freqs) + freq_row * HEAD_BYTES, HEAD_BYTES
        )
        var hx = _dma(
            tid, Int(x), Int(qkv) + (t * ROW + h * HD) * 2, HEAD_BYTES
        )
        _ = DMAOps.wait(hf)
        _ = DMAOps.wait(hx)
        _rope_one_head[interleaved=False, W=VW](x, 0, y, 0, f, 0, HD, HD)
        if h < n_q:
            _copy(tid, Int(q_out) + (t * Q + h * HD) * 2, Int(y), HEAD_BYTES)
        else:
            var page, in_page = divmod(pos, page_size)
            var block = Int(lut.unsafe_load(b * lut_stride + page))
            comptime if KV_I8:
                var v_src = _dma(
                    tid,
                    Int(f),
                    Int(qkv) + (t * ROW + (n_q + 1) * HD) * 2,
                    HEAD_BYTES,
                )
                _ = DMAOps.wait(v_src)
                var kc = I8Ptr(unsafe_from_address=slot + CODES_AT)
                var vc = I8Ptr(unsafe_from_address=slot + CODES_AT + RP)
                _quant_store_i8_mxblock[BS=mxint8_block[HD]()](
                    y,
                    0,
                    kc,
                    0,
                    F16Ptr(unsafe_from_address=Int(kc) + HD),
                    0,
                    HD,
                )
                _quant_store_i8_mxblock[BS=mxint8_block[HD]()](
                    f,
                    0,
                    vc,
                    0,
                    F16Ptr(unsafe_from_address=Int(vc) + HD),
                    0,
                    HD,
                )
                var row_at = (
                    block * (2 * num_layers * page_size * RS)
                    + (layer_idx * page_size + in_page) * RS
                )
                var hk = _dma(tid, Int(kv_blocks) + row_at, Int(kc), RB)
                var hv = _dma(
                    tid,
                    Int(kv_blocks) + row_at + num_layers * page_size * RS,
                    Int(vc),
                    RB,
                )
                _ = DMAOps.wait(hk)
                _ = DMAOps.wait(hv)
            else:
                var base = Int(kv_blocks)
                var at = block * blk_stride + in_page * HD
                comptime if deferred_kv:
                    # The mapped block's start replaces the pool base and block.
                    base = Int(mapping.block(kv_buf, block, blk_stride))
                    at = in_page * HD
                var hk = _dma(tid, base + (k_off + at) * 2, Int(y), HEAD_BYTES)
                var hv = _dma(
                    tid,
                    base + (v_off + at) * 2,
                    Int(qkv) + (t * ROW + (n_q + 1) * HD) * 2,
                    HEAD_BYTES,
                )
                _ = DMAOps.wait(hk)
                _ = DMAOps.wait(hv)
    # The mappings must outlive the stores' waits above.
    _ = mapping^


@inline(.always)
def qsa_index_fast(rows: Int, batch: Int) -> Bool:
    """Whether the prefetched index rope and key store handle this launch."""
    return rows <= _PRE_ROWS and batch <= _STORE_BATCH_MAX


@inline(.never)
def qsa_index_prefetch_stage[
    rot: Int
](
    positions: I32Ptr,
    table: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    lut: U32Ptr,
    rows: Int,
    batch: Int,
    page_size: Int,
    lut_stride: Int,
    rope_base: I32Ptr = I32Ptr.unsafe_dangling(),
):
    """On the DMA/HMX thread only (idle during the HVX q/k prep): brings
    `row_offsets`, `cache_lengths` and the positions into VTCM, then for each
    row its rope-table row and its index-cache page word."""
    comptime assert rot * 2 <= 256
    var tid = Int(npu_thread_idx())
    if tid != Int(hmx_thread_id()):
        return
    var offs = U32Ptr(unsafe_from_address=_vt(_PRE_BASE + _PRE_OFFS))
    var lens = U32Ptr(unsafe_from_address=_vt(_PRE_BASE + _PRE_LENS))
    var posw = I32Ptr(unsafe_from_address=_vt(_PRE_BASE + _PRE_POS))
    var h_o = _dma(tid, Int(offs), Int(row_offsets), (batch + 1) * 4)
    var h_l = _dma(tid, Int(lens), Int(cache_lengths), batch * 4)
    var h_p = _dma(tid, Int(posw), Int(positions), rows * 4)
    _ = DMAOps.wait(h_o)
    _ = DMAOps.wait(h_l)
    _ = DMAOps.wait(h_p)
    # One burst: only the last copy takes a handle, and its wait covers all.
    var h_last = UInt32(0)
    for t in range(rows):
        var at = _vt(_PRE_BASE + _PRE_ROWS_AT + t * 512)
        var b = _qsa_batch_of(offs, batch, t)
        var abs_pos = Int(lens.unsafe_load(b)) + t - Int(offs.unsafe_load(b))
        var page = abs_pos // page_size
        var table_row = Int(posw.unsafe_load(t))
        if has_rope_base(rope_base):
            table_row += Int(rope_base.unsafe_load(b))
        _ = DMAOps.submit_linear_burst(
            UInt32(tid),
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(table) + table_row * rot * 2
            ),
            rot * 2,
            Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=at),
            False,
        )
        h_last = DMAOps.submit_linear_burst(
            UInt32(tid),
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Int(lut) + (b * lut_stride + page) * 4
            ),
            4,
            Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=at + 256),
            t == rows - 1,
        )
    if rows > 0:
        _ = DMAOps.wait(h_last)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_index_rope_store_stage[
    num_cores: Int,
    n_heads: Int,
    HD: Int,
    rot: Int,
    eps: Float32,
    deferred: Bool = False,
](
    gain: F16Ptr,
    roped: F16Ptr,
    idx_qk: F16Ptr,
    key_col: Int,
    row_len: Int,
    blocks: F16Ptr,
    rows: Int,
    batch: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    scales: F16Ptr = F16Ptr.unsafe_dangling(),
    i8: Bool = False,
    idx_bytes: Int = 0,
    scales_elems: Int = 0,
):
    """The index-query norm and rope and the raw-key store as
    `rows * (n_heads + 1)` units over every HVX thread. Each head unit norms
    its own `idx_qk` head (as `qsa_index_q_norm_rope_stage`), so no other
    thread's output is read. With `deferred` the codes and scales pools are
    handles (`idx_bytes`, `scales_elems`); each thread maps its blocks."""
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    var tid = Int(npu_thread_idx())
    if core >= cores or tid >= HVX_BESIDE_HMX or tid == Int(hmx_thread_id()):
        return
    comptime SLOT = 3 * HD * 2
    comptime assert (
        _PRE_BASE + _PRE_END + HVX_BESIDE_HMX * SLOT
        <= DRAGONFLY_VTCM_BYTES - (256 << 10)
    ), "the index prefetch area and the rope-store slots fit"
    var slot = _vt(_PRE_BASE + _PRE_END + tid * SLOT)
    var xin = F16Ptr(unsafe_from_address=slot)
    var xout = F16Ptr(unsafe_from_address=slot + HD * 2)
    var w = F16Ptr(unsafe_from_address=slot + 2 * HD * 2)
    _copy(tid, Int(w), Int(gain), HD * 2)
    var offs = U32Ptr(unsafe_from_address=_vt(_PRE_BASE + _PRE_OFFS))
    var lens = U32Ptr(unsafe_from_address=_vt(_PRE_BASE + _PRE_LENS))
    comptime NBLK = HD // mxint8_block[HD]()
    var pending = UInt32(0)
    var has_pending = False
    var pending_s = UInt32(0)
    var has_pending_s = False
    var units = rows * (n_heads + 1)
    var code_buf = deferred_pool[DType.int8](
        blocks.unsafe_bitcast[Int8](), idx_bytes
    )
    var scale_buf = deferred_pool[DType.float16](scales, scales_elems)
    var code_map = KVBlockMapping[DType.int8]()
    var scale_map = KVBlockMapping[DType.float16]()
    for u in range(core * HVX_BESIDE_HMX + tid, units, cores * HVX_BESIDE_HMX):
        var t = u // (n_heads + 1)
        var k = u - t * (n_heads + 1)
        var at = _vt(_PRE_BASE + _PRE_ROWS_AT + t * 512)
        if has_pending:
            _ = DMAOps.wait(pending)
            has_pending = False
        if has_pending_s:
            _ = DMAOps.wait(pending_s)
            has_pending_s = False
        if k < n_heads:
            _copy(
                tid, Int(xin), Int(idx_qk) + (t * row_len + k * HD) * 2, HD * 2
            )
            _rms_head[HD, eps, True, 0, 0, False](xin, w, xout)
            _rope_one_head[interleaved=False, W=VW](
                xout,
                0,
                xin,
                0,
                F16Ptr(unsafe_from_address=at),
                0,
                rot,
                HD,
            )
            pending = _dma(
                tid, Int(roped) + (t * n_heads + k) * HD * 2, Int(xin), HD * 2
            )
        else:
            _copy(
                tid, Int(xin), Int(idx_qk) + (t * row_len + key_col) * 2, HD * 2
            )
            var b = _qsa_batch_of(offs, batch, t)
            var abs_pos = (
                Int(lens.unsafe_load(b)) + t - Int(offs.unsafe_load(b))
            )
            var in_page = abs_pos % page_size
            var phys = Int(U32Ptr(unsafe_from_address=at + 256).unsafe_load(0))
            if i8:
                # Codes at `xout`, scales after them.
                _quant_store_i8_mxblock[BS=mxint8_block[HD]()](
                    xin,
                    0,
                    I8Ptr(unsafe_from_address=Int(xout)),
                    0,
                    F16Ptr(unsafe_from_address=Int(xout) + HD),
                    0,
                    HD,
                )
                var irow = (phys * num_layers + layer_idx) * page_size + in_page
                var code_dst = Int(blocks) + irow * HD
                var scale_dst = Int(scales) + irow * NBLK * 2
                comptime if deferred:
                    code_dst = _idx_code_va(
                        code_map,
                        code_buf,
                        phys,
                        in_page,
                        page_size,
                        num_layers,
                        layer_idx,
                        HD,
                        1,
                    )
                    scale_dst = _idx_scale_va(
                        scale_map,
                        scale_buf,
                        phys,
                        in_page,
                        page_size,
                        num_layers,
                        layer_idx,
                        NBLK,
                    )
                pending = _dma(tid, code_dst, Int(xout), HD)
                pending_s = _dma(tid, scale_dst, Int(xout) + HD, NBLK * 2)
                has_pending_s = True
            else:
                var row = (
                    phys * 2 * num_layers + layer_idx
                ) * page_size + in_page
                var code_dst = Int(blocks) + row * HD * 2
                comptime if deferred:
                    code_dst = _idx_code_va(
                        code_map,
                        code_buf,
                        phys,
                        in_page,
                        page_size,
                        num_layers,
                        layer_idx,
                        HD * 2,
                        2,
                    )
                pending = _dma(tid, code_dst, Int(xin), HD * 2)
        has_pending = True
    if has_pending:
        _ = DMAOps.wait(pending)
    if has_pending_s:
        _ = DMAOps.wait(pending_s)
    _ = code_map^
    _ = scale_map^
