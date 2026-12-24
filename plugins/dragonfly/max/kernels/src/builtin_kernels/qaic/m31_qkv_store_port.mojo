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
"""M3.1's dual norm/rope/KV store as one plain kernel.

One HMX producer thread streams each token's projected `[q | k | v | iq |
ik]` row into a two-slot VTCM ring while `LANES` HVX threads (the lanes)
work the previous row through the M3.1 bands (a per-lane addressing record,
Q heads `lane`, `lane + LANES`, ..., IndexQ heads the same way, the K/V
MXINT8 quantize on `KV_LANE`, IndexK on the last lane). The RoPE tail runs
a barriered packet form: every fp32 product materializes through a stack
round-trip before the add, so the vector path rounds exactly like the
production scalar tail and the outputs match the incumbent store
(`rope_norm_split_store_dual_paged_ragged_npu`) bit for bit.

The shared leaves (`_rms_norm_head`, `_quant_store_i8_mxblock`,
`_copy_vec`) come from this package's own `rope_split_store`."""

from std.os import abort

from std.atomic import Atomic, Ordering
from std.collections.string.string_span import _get_kgen_string

from qaic_max.qshim import (
    LOG_MASK_FATAL,
    qshim_get_base_vtcm_addr,
    qshim_log,
    qshim_udma_wait,
)
from qaic_max.sync import (
    _syncht,
    sync_threads,
)
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
)

from .rope_split_store import (
    VW,
    _batch_of,
    _copy_vec,
    _quant_store_i8_mxblock,
    _rms_norm_head,
    mxint8_block,
)
from .utils import HVX_BESIDE_HMX
from qaic_max.dma import DMAOps

# The head geometry the store is compiled for; the query head count `nq`
# is each entry's parameter.
comptime HS = 128
comptime RD = 64
comptime NKV = 1
comptime NIQ = 4
comptime NIK = 1
comptime PS = 128
comptime IPS = 128
comptime LANES = HVX_BESIDE_HMX
"""Lanes that work the rows: as many HVX threads as may run beside the active
HMX thread (4 on AI100, 7 on AI200)."""
comptime KV_LANE = 0 if LANES <= NIQ else NIQ
"""The K/V band's lane: lane 0 when every lane has an IndexQ head, else the
first lane without one."""
comptime RW = 32
comptime MXB = mxint8_block[HS]()
comptime SB = HS // MXB
comptime COMB[nq: Int] = (nq + 2 * NKV + NIQ + NIK) * HS
comptime QDIM[nq: Int] = nq * HS
comptime VCOL0[nq: Int] = (nq + NKV) * HS
comptime IQCOL[nq: Int] = (nq + 2 * NKV) * HS
comptime IKCOL[nq: Int] = (nq + 2 * NKV + NIQ) * HS

# VTCM layout: the row ring's two slots (3840 bytes each at 8 query heads),
# then the `LANES` per-lane records (8 address words, then a 128-byte-aligned
# fp16 head scratch at byte 128).
comptime ROW_BYTES[nq: Int] = COMB[nq] * 2
comptime RING_DEPTH = 2
comptime ROW_BASE = 0
comptime RECORD_BYTES = 128 + HS * 2
comptime RECORD_BASE[nq: Int] = RING_DEPTH * ROW_BYTES[nq]

# The ring's sync lines: one EMPTY and one FULL counter per slot, one
# 128-byte line each, as a zeroed kernel global (every thread of the core
# sees one object).
comptime LINE_WORDS = 32
comptime SYNC_LINES = 2 * RING_DEPTH
comptime SPIN_CAP = 1 << 24

# The addressing record's word indices.
comptime R_FREQ = 0
comptime R_IFREQ = 1
comptime R_KROW = 2
comptime R_VROW = 3
comptime R_KS = 4
comptime R_VS = 5
comptime R_IKROW = 6
comptime R_SCRATCH = 128

comptime UPtr = Pointer[UInt8, MutUnsafeAnyOrigin]


@inline(.always)
def _rec32(rec: UPtr) -> Pointer[Int32, MutUnsafeAnyOrigin]:
    return rec.unsafe_bitcast[Int32]()


@inline(.always)
def _f16(p: UPtr) -> Pointer[Float16, MutUnsafeAnyOrigin]:
    return p.unsafe_bitcast[Float16]()


@inline(.always)
def _f32(p: UPtr) -> Pointer[Float32, MutUnsafeAnyOrigin]:
    return p.unsafe_bitcast[Float32]()


@inline(.always)
def _u32(p: UPtr) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    return p.unsafe_bitcast[UInt32]()


@inline(.never)
def _spin(ctr: Pointer[UInt32, MutUnsafeAnyOrigin], target: Int):
    var polls = 0
    while Int(Atomic[UInt32].load[ordering=Ordering.acquire](ctr)) < target:
        polls += 1
        if polls >= SPIN_CAP:
            # A peer thread never published: fail the launch instead of
            # spinning on a ring that cannot advance.
            comptime msg: StaticString = "m31_qkv_store_port: a wait gave up"
            qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
            abort()


@inline(.always)
def _publish(ctr: Pointer[UInt32, MutUnsafeAnyOrigin]):
    _syncht()
    _ = Atomic[UInt32].fetch_add[ordering=Ordering.release](ctr, UInt32(1))


@inline(.never)
def _port_addr_setup(
    rec: UPtr,
    qoff: Pointer[UInt32, MutUnsafeAnyOrigin],
    clen: Pointer[UInt32, MutUnsafeAnyOrigin],
    iclen: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut: UPtr,
    slut: UPtr,
    ilut: UPtr,
    token: Int,
    batch: Int,
    layer: Int,
    nlayers: Int,
    inlayers: Int,
    lut_stride: Int,
    slut_stride: Int,
    ilut_stride: Int,
):
    """This lane's addressing record for `token`: both cache positions,
    the page lookups of their blocks, and the pool offsets of the
    token's K/V/IndexK rows."""
    var bi = _batch_of(qoff, batch, token)
    var ti = token - Int(qoff.unsafe_offset(bi)[])
    var pos = Int(clen.unsafe_offset(bi)[]) + ti
    var ipos = Int(iclen.unsafe_offset(bi)[]) + ti
    var w = _rec32(rec)
    w.unsafe_offset(R_FREQ)[] = Int32(pos * RD)
    w.unsafe_offset(R_IFREQ)[] = Int32(ipos * RD)
    var page = Int(_u32(lut).unsafe_offset(bi * lut_stride + pos // PS)[])
    var tib = pos % PS
    comptime kvrow = NKV * HS
    var blk0 = 2 * nlayers * PS * kvrow
    w.unsafe_offset(R_KROW)[] = Int32(
        page * blk0 + (layer * PS * kvrow + tib * kvrow)
    )
    w.unsafe_offset(R_VROW)[] = Int32(
        page * blk0 + (nlayers + layer) * PS * kvrow + tib * kvrow
    )
    # Jenga pages the scale ring apart from the values, so the scale row
    # sits on its own page; the legacy manager's scale table repeats the
    # value page ids.
    var spage = Int(_u32(slut).unsafe_offset(bi * slut_stride + pos // PS)[])
    comptime srow = NKV * SB
    var sblk0 = 2 * nlayers * PS * srow
    w.unsafe_offset(R_KS)[] = Int32(
        spage * sblk0 + layer * PS * srow + tib * srow
    )
    w.unsafe_offset(R_VS)[] = Int32(
        spage * sblk0 + (nlayers + layer) * PS * srow + tib * srow
    )
    var ipage = Int(_u32(ilut).unsafe_offset(bi * ilut_stride + ipos // IPS)[])
    var itib = ipos % IPS
    comptime ikrow = NIK * HS
    var iblk0 = inlayers * IPS * ikrow
    w.unsafe_offset(R_IKROW)[] = Int32(
        ipage * iblk0 + layer * IPS * ikrow + itib * ikrow
    )


@inline(.never)
def _port_rope_one_head(
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    dst_off: Int,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    freq_row: Int,
):
    """Partial RoPE of one head as a barriered packet loop: every fp32
    product materializes through a stack round-trip before the add,
    forcing the fmul-then-add rounding of the production scalar tail."""
    comptime half = RD // 2
    var tmp_storage = Array[Float32, 4 * RW](uninitialized=True)
    var tmp = tmp_storage.unsafe_ptr()
    var p0 = 0
    while p0 < half:
        var fpair = freqs.unsafe_load[width=2 * RW](freq_row + 2 * p0)
        var cs = fpair.deinterleave()
        var cosv = rebind[SIMD[DType.float32, RW]](cs[0])
        var sinv = rebind[SIMD[DType.float32, RW]](cs[1])
        var a = src.unsafe_load[width=RW](src_off + p0).cast[.float32]()
        var b = src.unsafe_load[width=RW](src_off + p0 + half).cast[.float32]()
        var p1 = a * cosv
        var p2 = b * sinv
        var p3 = a * sinv
        var p4 = b * cosv
        tmp.unsafe_store[width=RW](0, p1)
        tmp.unsafe_store[width=RW](RW, p2)
        tmp.unsafe_store[width=RW](2 * RW, p3)
        tmp.unsafe_store[width=RW](3 * RW, p4)
        var r1 = tmp.unsafe_load[width=RW](0)
        var r2 = tmp.unsafe_load[width=RW](RW)
        var r3 = tmp.unsafe_load[width=RW](2 * RW)
        var r4 = tmp.unsafe_load[width=RW](3 * RW)
        dst.unsafe_store[width=RW](
            dst_off + p0, (r1 - r2).cast[DType.float16]()
        )
        dst.unsafe_store[width=RW](
            dst_off + p0 + half, (r3 + r4).cast[DType.float16]()
        )
        p0 += RW
    _copy_vec[W=VW](src, src_off + RD, dst, dst_off + RD, HS - RD)


@inline(.never)
def _port_norm_rope_store(
    rec: UPtr,
    words: Pointer[Int32, MutUnsafeAnyOrigin],
    src: UPtr,
    src_off: Int,
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    eps: Float32,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    dst_off: Int,
    freq_word: Int,
):
    var scratch = rec.unsafe_offset(R_SCRATCH)
    _rms_norm_head(_f16(src), src_off, gamma, True, HS, eps, _f16(scratch))
    _port_rope_one_head(
        _f16(scratch),
        0,
        dst,
        dst_off,
        freqs,
        Int(words.unsafe_offset(freq_word)[]),
    )


@inline(.never)
def _port_q_out[
    nq: Int
](
    lane: Int,
    token: Int,
    rec: UPtr,
    row: UPtr,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    qgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qout: Pointer[Float16, MutUnsafeAnyOrigin],
    eps: Float32,
):
    """The main Q band: lane `l` norms and ropes Q heads `l`,
    `l + LANES`, and so on."""
    var words = _rec32(rec)
    var base = (token * nq) * HS
    for h in range(lane, nq, LANES):
        _port_norm_rope_store(
            rec,
            words,
            row,
            h * HS,
            qgamma,
            eps,
            freqs,
            qout,
            base + h * HS,
            R_FREQ,
        )


@inline(.never)
def _port_kv_quant[
    nq: Int
](
    lane: Int,
    token: Int,
    rec: UPtr,
    row: UPtr,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    kgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    codes: Pointer[Int8, MutUnsafeAnyOrigin],
    scales: Pointer[Float16, MutUnsafeAnyOrigin],
    eps: Float32,
):
    """The K and V bands: K normed, roped and quantized, V quantized raw,
    both into the paged int8 pool with their fp16 scale rows: `KV_LANE`'s
    band."""
    var head = lane - KV_LANE
    if head < 0 or head >= NKV:
        return
    var words = _rec32(rec)
    var scratch = rec.unsafe_offset(R_SCRATCH)
    _rms_norm_head(
        _f16(row),
        QDIM[nq] + head * HS,
        kgamma,
        True,
        HS,
        eps,
        _f16(scratch),
    )
    _port_rope_one_head(
        _f16(scratch),
        0,
        _f16(scratch),
        0,
        freqs,
        Int(words.unsafe_offset(R_FREQ)[]),
    )
    _quant_store_i8_mxblock[BS=MXB](
        _f16(scratch),
        0,
        codes,
        Int(words.unsafe_offset(R_KROW)[]) + head * HS,
        scales,
        Int(words.unsafe_offset(R_KS)[]) + head * SB,
        HS,
    )
    _quant_store_i8_mxblock[BS=MXB](
        _f16(row),
        VCOL0[nq] + head * HS,
        codes,
        Int(words.unsafe_offset(R_VROW)[]) + head * HS,
        scales,
        Int(words.unsafe_offset(R_VS)[]) + head * SB,
        HS,
    )


@inline(.never)
def _port_iq_out[
    nq: Int
](
    lane: Int,
    token: Int,
    rec: UPtr,
    row: UPtr,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    iqgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    iqout: Pointer[Float16, MutUnsafeAnyOrigin],
    ieps: Float32,
):
    """The IndexQ band: lane `l` norms and ropes IndexQ heads `l`,
    `l + LANES`, and so on at the index-cache position."""
    var words = _rec32(rec)
    for head in range(lane, NIQ, LANES):
        _port_norm_rope_store(
            rec,
            words,
            row,
            IQCOL[nq] + head * HS,
            iqgamma,
            ieps,
            freqs,
            iqout,
            (token * NIQ + head) * HS,
            R_IFREQ,
        )


@inline(.never)
def _port_ik_store[
    nq: Int
](
    lane: Int,
    token: Int,
    rec: UPtr,
    row: UPtr,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    ikgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    idx: Pointer[Float16, MutUnsafeAnyOrigin],
    ieps: Float32,
):
    """The IndexK band: the last lane norms and ropes the index head into
    the fp16 one-plane index pool."""
    var head = lane - (LANES - NIK)
    if head < 0:
        return
    var words = _rec32(rec)
    _port_norm_rope_store(
        rec,
        words,
        row,
        IKCOL[nq] + head * HS,
        ikgamma,
        ieps,
        freqs,
        idx,
        Int(words.unsafe_offset(R_IKROW)[]) + head * HS,
        R_IFREQ,
    )


@inline(.never)
def _port_run[
    nq: Int
](
    qkv: UPtr,
    freqs: UPtr,
    qgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    iqgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    ikgamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qout: UPtr,
    iqout: UPtr,
    codes: UPtr,
    scales: UPtr,
    idx: UPtr,
    lut: UPtr,
    slut: UPtr,
    ilut: UPtr,
    qoff: Pointer[UInt32, MutUnsafeAnyOrigin],
    clen: Pointer[UInt32, MutUnsafeAnyOrigin],
    iclen: Pointer[UInt32, MutUnsafeAnyOrigin],
    tokens: Int,
    batch: Int,
    layer: Int,
    nlayers: Int,
    inlayers: Int,
    lut_stride: Int,
    slut_stride: Int,
    ilut_stride: Int,
    eps: Float32,
    ieps: Float32,
    ncores: Int,
):
    """The store's schedule, one thread per agent: the HMX thread streams
    the rows, the HVX lanes work them through the bands, and the two-slot
    ring's slot counters order the handoffs."""
    var core = npu_core_idx()
    if core >= ncores:
        return
    var tid = npu_thread_idx()

    # The ring's counter lines: a zeroed kernel global.
    comptime Line = SIMD[DType.uint32, LINE_WORDS]
    var lines: Pointer[Line, MutUnsafeUntrackedOrigin] = {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["m31_qkv_store_port_sync"](),
            count=SYNC_LINES.__mlir_index__(),
            _type=Pointer[
                Line, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=Int(128).__mlir_index__(),
        ]()
    }
    var sync = lines.unsafe_bitcast[UInt32]().as_unsafe_any_origin()
    if tid == 0:
        for i in range(SYNC_LINES):
            Atomic[UInt32].store(sync.unsafe_offset(i * LINE_WORDS), UInt32(0))
        _syncht()
    sync_threads(UInt32(tid))

    var per = (tokens + ncores - 1) // ncores
    var my0 = core * per
    var myn = max(min(my0 + per, tokens) - my0, 0)

    var vtcm = qshim_get_base_vtcm_addr().as_unsafe_any_origin()

    if tid == hmx_thread_id():
        # The producer: stream each token's row into the ring.
        var cur = 0
        for t in range(myn):
            var tok = my0 + t
            var slot = cur % RING_DEPTH
            var gen = cur // RING_DEPTH
            var empty_line = sync.unsafe_offset(slot * LINE_WORDS)
            _spin(empty_line, LANES * gen)
            var row = vtcm.unsafe_offset(ROW_BASE + slot * ROW_BYTES[nq])
            var handle = DMAOps.submit_linear_copy(
                UInt32(tid),
                qkv.unsafe_offset(tok * ROW_BYTES[nq]),
                ROW_BYTES[nq],
                row,
                UInt32(0),
            )
            if handle != 0:
                _ = qshim_udma_wait(handle)
            _publish(sync.unsafe_offset((RING_DEPTH + slot) * LINE_WORDS))
            cur += 1
    elif tid < LANES:
        # The consumers: work each row through the M3.1 bands.
        var lane = tid
        var cur = 0
        for t in range(myn):
            var tok = my0 + t
            var slot = cur % RING_DEPTH
            var gen = cur // RING_DEPTH
            _spin(sync.unsafe_offset((RING_DEPTH + slot) * LINE_WORDS), gen + 1)
            var row = vtcm.unsafe_offset(ROW_BASE + slot * ROW_BYTES[nq])
            var rec = vtcm.unsafe_offset(RECORD_BASE[nq] + lane * RECORD_BYTES)
            _port_addr_setup(
                rec,
                qoff,
                clen,
                iclen,
                lut,
                slut,
                ilut,
                tok,
                batch,
                layer,
                nlayers,
                inlayers,
                lut_stride,
                slut_stride,
                ilut_stride,
            )
            _port_q_out[nq](
                lane,
                tok,
                rec,
                row,
                _f32(freqs),
                qgamma,
                _f16(qout),
                eps,
            )
            _port_kv_quant[nq](
                lane,
                tok,
                rec,
                row,
                _f32(freqs),
                kgamma,
                codes.unsafe_bitcast[Int8](),
                _f16(scales),
                eps,
            )
            _port_iq_out[nq](
                lane,
                tok,
                rec,
                row,
                _f32(freqs),
                iqgamma,
                _f16(iqout),
                ieps,
            )
            _port_ik_store[nq](
                lane,
                tok,
                rec,
                row,
                _f32(freqs),
                ikgamma,
                _f16(idx),
                ieps,
            )
            _publish(sync.unsafe_offset(slot * LINE_WORDS))
            cur += 1


@inline(.never)
def _m31_qkv_store_port_flat_entry[
    nq: Int
](
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    q_out: Pointer[Float16, MutUnsafeAnyOrigin],
    iq_out: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    scales_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    index_cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    index_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    index_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    iq_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    ik_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    scales_lut_stride: Int,
    index_num_layers: Int,
    index_page_size: Int,
    index_lut_stride: Int,
    layer_idx: Int,
    eps: Float32,
    index_eps: Float32,
    ncores: Int,
):
    """The flat-args form: the argument order and dtypes the dual store's
    MXINT8 call (`rope_norm_split_store_dual_paged_ragged_npu`) used for
    everything the port shares — the two outputs
    before the ragged arrays, the pools and tables, then the FOUR gamma
    pointers (the production allocations are not contiguous), then the
    scalars — with the head geometry this port bakes comptime (HS=128,
    RD=64, NKV=1, NIQ=4, NIK=1, and the `nq` query heads) omitted and the
    launch's core count appended. The page sizes arrive as runtime arguments
    like the incumbent's; a mismatch with the baked geometry is fatal."""
    if page_size != PS or index_page_size != IPS:
        comptime msg: StaticString = (
            "m31_qkv_store_port_flat: page size mismatch"
        )
        qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
        return
    _port_run[nq](
        qkv.unsafe_bitcast[UInt8](),
        freqs.unsafe_bitcast[UInt8](),
        q_gamma,
        k_gamma,
        iq_gamma,
        ik_gamma,
        q_out.unsafe_bitcast[UInt8](),
        iq_out.unsafe_bitcast[UInt8](),
        kv_blocks.unsafe_bitcast[UInt8](),
        kv_scales.unsafe_bitcast[UInt8](),
        index_blocks.unsafe_bitcast[UInt8](),
        lookup_table.unsafe_bitcast[UInt8](),
        scales_lookup_table.unsafe_bitcast[UInt8](),
        index_lookup_table.unsafe_bitcast[UInt8](),
        row_offsets,
        cache_lengths,
        index_cache_lengths,
        total_seq_len,
        batch_size,
        layer_idx,
        num_layers,
        index_num_layers,
        lut_stride,
        scales_lut_stride,
        index_lut_stride,
        eps,
        index_eps,
        ncores,
    )
