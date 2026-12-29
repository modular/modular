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
# The MXINT8 main K/V cache of the Qwen3.8 QSA layer on one SoC (rows of 256
# codes then 2 fp16 scales then pad, 288 bytes), against a fake-quant oracle
# (block 128, scale `absmax / 127` rounded to fp16, codes `round(x / scale)`):
#
#   * decode write (`qsa_rope_store_stage`) and prefill write
#     (`rope_split_store_paged_ragged_rows_device`): the int8 cache holds the
#     oracle's codes (within one step) and scales (exactly) of what the fp16
#     path stored;
#   * decode read (`qsa_attn_decode_partial_stage`) and prefill read (the dense
#     page walk, short and long bitmaps, with and without the fused gate, and
#     both selected-token arms): the int8 cache gives the fp16 path's answer
#     over the dequantized cache, and a host f64 reference grades both.
# Run:
#   ./bazelw test --config=remote-ai100 --local_test_jobs=1 --test_output=all \
#     //plugins/dragonfly/max/kernels/test/qaic:test_qwen4_exp_qsa_kv_int8.mojo.test

from std.math import abs, ceildiv, cos, exp, isfinite, max, min, nan, sin, sqrt
from std.testing import assert_true
from max.gpu.host import DeviceBuffer, Dim
from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    FA_THREAD_MASK_SB,
)
from builtin_kernels.qaic.attention.msa_prefill import (
    MSA_SELECTED_KEY_TILE,
    QSA_DENSE_PAGE,
    _msa_selected_entry,
    qsa_msa_dense_entry,
)
from builtin_kernels.qaic.qwen4_exp.qsa_attn_decode import (
    qsa_attn_decode_partial_stage,
    qsa_attn_partial_row_floats,
)
from builtin_kernels.qaic.qwen4_exp.qsa_layer import QSA_PF2_KEY_TILE
from builtin_kernels.qaic.qwen4_exp.qsa_prefill import (
    QSA_V3_LONG_PAGES,
    QSA_V3_PAGES,
)
from builtin_kernels.qaic.qwen4_exp.qsa_stages import qsa_rope_store_stage
from builtin_kernels.qaic.rope_split_store import (
    mxint8_block,
    mxint8_row_stride,
    rope_split_store_paged_ragged_rows_device,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS

comptime F16P = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32P = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I8P = Pointer[Int8, MutUnsafeAnyOrigin]
comptime I32P = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32P = Pointer[UInt32, MutUnsafeAnyOrigin]

comptime HD = 256
comptime NQ = 3
comptime PAGE = QSA_DENSE_PAGE
comptime BLOCK = 128
comptime SB = HD // BLOCK
comptime ROW_STRIDE = mxint8_row_stride[HD]()
comptime LAYERS = 2
comptime LAYER = 1
comptime POISON_CODE = Int8(-128)


def _hash(x: UInt64) -> UInt64:
    var z = x + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _sample(index: Int, salt: UInt64) -> Float32:
    return Float32(Int(_hash(UInt64(index) + salt) & 1023)) / 1024 - 0.5


def _quantize(
    x: List[Float16],
    xo: Int,
    mut codes: List[Int8],
    co: Int,
    mut scales: List[Float16],
    so: Int,
):
    """The oracle of one K or V row: `_quant_store_i8_mxblock`'s arithmetic."""
    for blk in range(SB):
        var absmax = Float32(0)
        for c in range(BLOCK):
            absmax = max(absmax, abs(x[xo + blk * BLOCK + c].cast[.float32]()))
        var scale = (absmax * Float32(1.0 / 127.0)).cast[.float16]()
        var step = scale.cast[.float32]()
        scales[so + blk] = scale
        for c in range(BLOCK):
            var v = Float32(0)
            if step > 0:
                v = x[xo + blk * BLOCK + c].cast[.float32]() / step
                v = max(Float32(-127), min(Float32(127), v))
                v += Float32(0.5) if v >= 0 else Float32(-0.5)
            codes[co + blk * BLOCK + c] = Int8(Int(v))


def _dequant(
    codes: List[Int8],
    co: Int,
    scales: List[Float16],
    so: Int,
    mut dst: List[Float16],
    oo: Int,
):
    for c in range(HD):
        dst[oo + c] = (
            Float32(codes[co + c]) * scales[so + c // BLOCK].cast[.float32]()
        ).cast[.float16]()


def _pack(codes: List[Int8], scales: List[Float16], rows: Int) -> List[Int8]:
    """Fused rows (codes, then scales) of `rows` logical rows."""
    var fused = List(length=rows * ROW_STRIDE, fill=Int8(0))
    var f16 = fused.unsafe_ptr().unsafe_bitcast[Float16]()
    for r in range(rows):
        for c in range(HD):
            fused[r * ROW_STRIDE + c] = codes[r * HD + c]
        for b in range(SB):
            f16.unsafe_offset((r * ROW_STRIDE + HD) // 2 + b)[] = scales[
                r * SB + b
            ]
    return fused^


def _row(page: Int, plane: Int, layers: Int, layer: Int, off: Int) -> Int:
    return ((page * 2 + plane) * layers + layer) * PAGE + off


def _core_slice(count: Int, core: Int, mut lo: Int) -> Int:
    """The first key `lo` and key count of `core`'s slice of a `count`-key
    selection, as the decode stage splits it (whole 4-key pools per core)."""
    var per = 4 * ceildiv(count // 4, DRAGONFLY_NUM_CORES)
    var pooled = 4 * (count // 4)
    lo = core * per
    if per == 0:
        lo = 0
        return count if core == 0 else 0
    if lo >= pooled:
        return 0
    var hi = count if (core + 1) * per >= pooled else (core + 1) * per
    return hi - lo


def _compare_partials(
    pa: List[Float32],
    pb: List[Float32],
    rows: Int,
    pf: Int,
    rel: Float32,
    mut peak: Float32,
    mut worst: Float32,
    mut nonzero: Int,
) -> Int:
    """Count of (row, core, head) partials of `pb` more than `rel` from `pa`
    (of O's peak, `max(|m|, 1)`, l); NaN fails, keyless cores must stay so."""
    var mo = 16 * NQ * HD
    var bad = 0
    for r in range(rows):
        for c in range(DRAGONFLY_NUM_CORES):
            for g in range(NQ):
                var li = r * pf + mo + 64 + g * 16 + c
                if pa[li] <= 0:
                    if pb[li] != 0:
                        bad += 1
                    continue
                var op = Float32(0)
                var od = Float32(0)
                for d in range(HD):
                    var oi = r * pf + (c * NQ + g) * HD + d
                    op = max(op, abs(pa[oi]))
                    od = max(od, abs(pa[oi] - pb[oi]))
                    if pb[oi] != 0:
                        nonzero += 1
                var mi = li - 64
                peak = max(peak, op)
                worst = max(worst, od)
                if not (
                    od <= rel * op
                    and abs(pa[mi] - pb[mi]) <= rel * max(abs(pa[mi]), 1)
                    and abs(pa[li] - pb[li]) <= rel * pa[li]
                ):
                    bad += 1
                    print("  bad row", r, "core", c, "head", g, "O", od)
    return bad


def _grade_partials(
    q: List[Float16],
    kd: List[Float64],
    vd: List[Float64],
    got: List[Float32],
    row: Int,
    count: Int,
    pf: Int,
    rel: Float64,
    mut worst: Float64,
) -> Int:
    """Count of (core, head) partials of row `row` that miss the f64 attention
    over its `count` keys `kd` and values `vd`: m to 1e-3 * max(|m|, 1), then
    l and each O channel to `rel` of their terms' mass at the kernel's m."""
    var scale = Float64(Float32(1) / sqrt(Float32(HD)))
    var mo = 16 * NQ * HD
    var bad = 0
    for c in range(DRAGONFLY_NUM_CORES):
        var lo = 0
        var n = _core_slice(count, c, lo)
        for g in range(NQ):
            var li = row * pf + mo + 64 + g * 16 + c
            var mi = li - 64
            if n == 0:
                if got[li] != 0:
                    bad += 1
                continue
            var s = List[Float64](length=n, fill=0)
            var m_ref = Float64(-1.0e300)
            for j in range(n):
                var dot = Float64(0)
                for d in range(HD):
                    dot += (
                        Float64(q[(row * NQ + g) * HD + d])
                        * kd[(lo + j) * HD + d]
                    )
                s[j] = dot * scale
                m_ref = max(m_ref, s[j])
            var m_ok = abs(Float64(got[mi]) - m_ref) <= 1.0e-3 * max(
                abs(m_ref), 1
            )
            var mb = Float64(got[mi]) if m_ok else m_ref
            var l_ref = Float64(0)
            var o_ref = List[Float64](length=HD, fill=0)
            var o_abs = List[Float64](length=HD, fill=0)
            for j in range(n):
                var p = exp(s[j] - mb)
                l_ref += p
                for d in range(HD):
                    var v = vd[(lo + j) * HD + d]
                    o_ref[d] += p * v
                    o_abs[d] += p * abs(v)
            var ok = m_ok and abs(Float64(got[li]) - l_ref) <= rel * l_ref
            var ratio = Float64(0)
            for d in range(HD):
                var err = abs(
                    Float64(got[row * pf + (c * NQ + g) * HD + d]) - o_ref[d]
                )
                if not (err <= rel * o_abs[d]):
                    ok = False
                elif o_abs[d] > 0:
                    ratio = max(ratio, err / o_abs[d])
            worst = max(worst, ratio)
            if not ok:
                bad += 1
                print("  bad vs f64: row", row, "core", c, "head", g)
    return bad


def _fused_row_f64(
    codes: List[Int8], row: Int, mut dst: List[Float64], at: Int
):
    """Row `row` of the fused int8 pool, widened to fp16 like the kernel."""
    var sc = codes.unsafe_ptr().unsafe_bitcast[Float16]()
    for c in range(HD):
        var step = sc.unsafe_offset((row * ROW_STRIDE + HD) // 2 + c // BLOCK)[]
        dst[at + c] = Float64(
            (Float32(codes[row * ROW_STRIDE + c]) * step.cast[.float32]()).cast[
                .float16
            ]()
        )


def store_f16_decode[
    layers: Int, layer: Int
](
    qkv: F16P,
    freqs: F16P,
    q_out: F16P,
    ro: U32P,
    cl: U32P,
    kv: F16P,
    lut: U32P,
    rows: Int,
    lut_stride: Int,
):
    qsa_rope_store_stage[DRAGONFLY_NUM_CORES, NQ, HD](
        qkv,
        freqs,
        q_out,
        ro,
        cl,
        kv,
        lut,
        rows,
        rows,
        layers,
        PAGE,
        lut_stride,
        layer,
    )


def store_i8_decode[
    layers: Int, layer: Int
](
    qkv: F16P,
    freqs: F16P,
    q_out: F16P,
    ro: U32P,
    cl: U32P,
    kv: I8P,
    lut: U32P,
    rows: Int,
    lut_stride: Int,
):
    qsa_rope_store_stage[DRAGONFLY_NUM_CORES, NQ, HD, True](
        qkv,
        freqs,
        q_out,
        ro,
        cl,
        kv.unsafe_bitcast[Float16](),
        lut,
        rows,
        rows,
        layers,
        PAGE,
        lut_stride,
        layer,
    )


def store_f16_prefill[
    layers: Int, layer: Int
](
    qkv: F16P,
    freqs: F16P,
    q_out: F16P,
    ro: U32P,
    cl: U32P,
    kv: F16P,
    lut: U32P,
    rows: Int,
    batch: Int,
    lut_stride: Int,
):
    rope_split_store_paged_ragged_rows_device[
        num_cores=DRAGONFLY_NUM_CORES, interleaved=False
    ](
        qkv,
        freqs,
        q_out,
        ro,
        cl,
        kv,
        lut,
        rows,
        batch,
        NQ * HD,
        (NQ + 2) * HD,
        HD,
        1,
        layers,
        PAGE,
        lut_stride,
        layer,
        I32P.unsafe_dangling(),
    )


def store_i8_prefill[
    layers: Int, layer: Int
](
    qkv: F16P,
    freqs: F16P,
    q_out: F16P,
    ro: U32P,
    cl: U32P,
    kv: I8P,
    lut: U32P,
    rows: Int,
    batch: Int,
    lut_stride: Int,
):
    rope_split_store_paged_ragged_rows_device[
        num_cores=DRAGONFLY_NUM_CORES,
        interleaved=False,
        mx_block=mxint8_block[HD](),
    ](
        qkv,
        freqs,
        q_out,
        ro,
        cl,
        kv.unsafe_bitcast[Float16](),
        lut,
        rows,
        batch,
        NQ * HD,
        (NQ + 2) * HD,
        HD,
        1,
        layers,
        PAGE,
        lut_stride,
        layer,
        I32P.unsafe_dangling(),
    )


def _write_case(ctx: DeviceContext, prefill: Bool) raises -> Bool:
    """Sequences with cached prefixes and 1 (decode) or 300 (prefill) new
    tokens each: the int8 pool equals the oracle's quantization of the fp16
    pool the fp16 path wrote, and the other layer keeps its poison."""
    var batch = 3
    var per_seq = 300 if prefill else 1
    var starts = List[Int]()
    starts.append(5)
    starts.append(130)
    starts.append(300)
    var lut_stride = 6
    var pages = batch * lut_stride
    var rows = batch * per_seq
    var qkv_n = rows * (NQ + 2) * HD
    var pool_n = pages * 2 * LAYERS * PAGE * HD
    var max_pos = 800
    var qkv = List(length=qkv_n, fill=Float16(0))
    var freqs = List(length=max_pos * HD, fill=Float16(0))
    var ro = List(length=batch + 1, fill=UInt32(0))
    var cl = List(length=batch, fill=UInt32(0))
    var lut = List(length=batch * lut_stride, fill=UInt32(0))
    for i in range(qkv_n):
        qkv[i] = (_sample(i, 7) * 4).cast[.float16]()
    for p in range(max_pos):
        for f in range(HD // 2):
            var phase = Float32(p + 1) * Float32(f + 1) * Float32(0.003)
            freqs[p * HD + 2 * f] = cos(phase).cast[.float16]()
            freqs[p * HD + 2 * f + 1] = sin(phase).cast[.float16]()
    for b in range(batch):
        ro[b] = UInt32(b * per_seq)
        cl[b] = UInt32(starts[b])
        for p in range(lut_stride):
            lut[b * lut_stride + p] = UInt32(pages - 1 - (b * lut_stride + p))
    ro[batch] = UInt32(rows)

    var qkv_d = ctx.enqueue_create_buffer[.float16](qkv_n)
    var fr_d = ctx.enqueue_create_buffer[.float16](max_pos * HD)
    var qo_d = ctx.enqueue_create_buffer[.float16](rows * NQ * HD)
    var qo8_d = ctx.enqueue_create_buffer[.float16](rows * NQ * HD)
    var ro_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var cl_d = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch * lut_stride)
    var kv_d = ctx.enqueue_create_buffer[.float16](pool_n)
    var c_d = ctx.enqueue_create_buffer[.int8](pool_n // HD * ROW_STRIDE)
    ctx.enqueue_copy(qkv_d, qkv.unsafe_ptr())
    ctx.enqueue_copy(fr_d, freqs.unsafe_ptr())
    ctx.enqueue_copy(ro_d, ro.unsafe_ptr())
    ctx.enqueue_copy(cl_d, cl.unsafe_ptr())
    ctx.enqueue_copy(lut_d, lut.unsafe_ptr())
    kv_d.enqueue_fill(Float16(0))
    c_d.enqueue_fill(POISON_CODE)
    ctx.synchronize()
    if prefill:
        ctx.enqueue_function[store_f16_prefill[LAYERS, LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            kv_d.unsafe_ptr(),
            lut_d.unsafe_ptr(),
            rows,
            batch,
            lut_stride,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.enqueue_function[store_i8_prefill[LAYERS, LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo8_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            lut_d.unsafe_ptr(),
            rows,
            batch,
            lut_stride,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
    else:
        ctx.enqueue_function[store_f16_decode[LAYERS, LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            kv_d.unsafe_ptr(),
            lut_d.unsafe_ptr(),
            rows,
            lut_stride,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.enqueue_function[store_i8_decode[LAYERS, LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo8_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            lut_d.unsafe_ptr(),
            rows,
            lut_stride,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
    ctx.synchronize()
    var kv = List(length=pool_n, fill=Float16(0))
    var codes = List(length=pool_n // HD * ROW_STRIDE, fill=Int8(0))
    var scales = codes.unsafe_ptr().unsafe_bitcast[Float16]()
    var want_c = List(length=HD, fill=Int8(0))
    var want_s = List(length=SB, fill=Float16(0))
    ctx.enqueue_copy(kv.unsafe_ptr(), kv_d)
    ctx.enqueue_copy(codes.unsafe_ptr(), c_d)
    ctx.synchronize()

    var bad_scale = 0
    var max_diff = 0
    var poisoned = 0
    for b in range(batch):
        for t in range(per_seq):
            var pos = starts[b] + t
            var page = Int(lut[b * lut_stride + pos // PAGE])
            for plane in range(2):
                var r = _row(page, plane, LAYERS, LAYER, pos % PAGE)
                _quantize(kv, r * HD, want_c, 0, want_s, 0)
                for blk in range(SB):
                    if (
                        scales.unsafe_offset((r * ROW_STRIDE + HD) // 2 + blk)[]
                        != want_s[blk]
                    ):
                        bad_scale += 1
                for c in range(HD):
                    max_diff = max(
                        max_diff,
                        abs(Int(codes[r * ROW_STRIDE + c]) - Int(want_c[c])),
                    )
                var other = _row(page, plane, LAYERS, 0, pos % PAGE)
                if (
                    codes[other * ROW_STRIDE] != POISON_CODE
                    or codes[other * ROW_STRIDE + HD] != POISON_CODE
                ):
                    poisoned += 1
    # The kernel multiplies by 1 / scale and rounds half to even; the oracle
    # divides and rounds half away: codes differ by at most 1 (at ties).
    var ok = bad_scale == 0 and max_diff <= 1 and poisoned == 0
    print(
        "KV_INT8 write",
        "prefill" if prefill else "decode",
        " rows=",
        rows,
        " bad_scale=",
        bad_scale,
        " max_code_diff=",
        max_diff,
        " other_layer_written=",
        poisoned,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = qkv_d^
    _ = fr_d^
    _ = qo_d^
    _ = qo8_d^
    _ = ro_d^
    _ = cl_d^
    _ = lut_d^
    _ = kv_d^
    _ = c_d^
    # Async copies read these host lists: keep them alive past the sync.
    _ = qkv^
    _ = freqs^
    _ = ro^
    _ = cl^
    return ok


comptime WIDTH = 2051
comptime CONTEXT = 4099


def attn_f16[
    layers: Int, layer: Int
](
    q: F16P,
    kv: F16P,
    partials: F32P,
    sel: I32P,
    cnt: I32P,
    lut: U32P,
    cl: U32P,
    rows: Int,
    lut_stride: Int,
):
    qsa_attn_decode_partial_stage[DRAGONFLY_NUM_CORES, NQ, HD, WIDTH](
        q,
        kv,
        partials,
        sel,
        cnt,
        lut,
        cl,
        rows,
        lut_stride,
        layers,
        layer,
        Float32(1) / sqrt(Float32(HD)),
        PAGE,
    )


def attn_i8[
    layers: Int, layer: Int
](
    q: F16P,
    kv: I8P,
    partials: F32P,
    sel: I32P,
    cnt: I32P,
    lut: U32P,
    cl: U32P,
    rows: Int,
    lut_stride: Int,
):
    qsa_attn_decode_partial_stage[DRAGONFLY_NUM_CORES, NQ, HD, WIDTH, True](
        q,
        kv.unsafe_bitcast[Float16](),
        partials,
        sel,
        cnt,
        lut,
        cl,
        rows,
        lut_stride,
        layers,
        layer,
        Float32(1) / sqrt(Float32(HD)),
        PAGE,
    )


def _decode_read_case(ctx: DeviceContext, rows: Int) raises -> Bool:
    """The partials over int8 codes and scales equal those over the
    dequantized fp16 cache and a host f64 attention over it."""
    var pages_per_seq = ceildiv(CONTEXT, PAGE)
    var pages = rows * pages_per_seq
    var pool_n = pages * 2 * LAYERS * PAGE * HD
    var scale_n = pages * 2 * LAYERS * PAGE * SB
    var q_n = rows * NQ * HD
    var pf = qsa_attn_partial_row_floats(NQ, HD)
    var q = List(length=q_n, fill=Float16(0))
    var codes = List(length=pool_n, fill=Int8(0))
    var scales = List(length=scale_n, fill=Float16(0))
    var deq = List(length=pool_n, fill=Float16(0))
    var sel = List(length=rows * WIDTH, fill=Int32(0))
    var cnt = List(length=rows, fill=Int32(0))
    var cl = List(length=rows, fill=UInt32(0))
    var lut = List(length=rows * pages_per_seq, fill=UInt32(0))
    for i in range(q_n):
        q[i] = (_sample(i, 3) * 2).cast[.float16]()
    for i in range(pool_n):
        codes[i] = Int8(Int(_hash(UInt64(i) + 11) % 255) - 127)
    for i in range(scale_n):
        scales[i] = (Float32(Int(_hash(UInt64(i) + 13) % 64) + 1) / 4096).cast[
            .float16
        ]()
    for r in range(pool_n // HD):
        _dequant(codes, r * HD, scales, r * SB, deq, r * HD)
    var fused = _pack(codes, scales, pool_n // HD)
    var counts = [2051, 1000, 37, 2051, 513, 1800]
    for b in range(rows):
        cnt[b] = Int32(counts[b % 6])
        cl[b] = UInt32(CONTEXT - 1)
        for j in range(WIDTH):
            var tok = Int32(4096 + j - 2048)
            if j < 2048:
                tok = Int32((2 * (j // 4) + b % 2) * 4 + j % 4)
            sel[b * WIDTH + j] = tok
        for p in range(pages_per_seq):
            lut[b * pages_per_seq + p] = UInt32(
                pages - 1 - (b * pages_per_seq + p)
            )
    var q_d = ctx.enqueue_create_buffer[.float16](q_n)
    var kv_d = ctx.enqueue_create_buffer[.float16](pool_n)
    var c_d = ctx.enqueue_create_buffer[.int8](pool_n // HD * ROW_STRIDE)
    var sel_d = ctx.enqueue_create_buffer[.int32](rows * WIDTH)
    var cnt_d = ctx.enqueue_create_buffer[.int32](rows)
    var cl_d = ctx.enqueue_create_buffer[.uint32](rows)
    var lut_d = ctx.enqueue_create_buffer[.uint32](rows * pages_per_seq)
    var pa_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    var pb_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    ctx.enqueue_copy(q_d, q.unsafe_ptr())
    ctx.enqueue_copy(kv_d, deq.unsafe_ptr())
    ctx.enqueue_copy(c_d, fused.unsafe_ptr())
    ctx.enqueue_copy(sel_d, sel.unsafe_ptr())
    ctx.enqueue_copy(cnt_d, cnt.unsafe_ptr())
    ctx.enqueue_copy(cl_d, cl.unsafe_ptr())
    ctx.enqueue_copy(lut_d, lut.unsafe_ptr())
    pa_d.enqueue_fill(Float32(0))
    pb_d.enqueue_fill(Float32(0))
    ctx.synchronize()
    ctx.enqueue_function[attn_f16[LAYERS, LAYER]](
        q_d.unsafe_ptr(),
        kv_d.unsafe_ptr(),
        pa_d.unsafe_ptr(),
        sel_d.unsafe_ptr(),
        cnt_d.unsafe_ptr(),
        lut_d.unsafe_ptr(),
        cl_d.unsafe_ptr(),
        rows,
        pages_per_seq,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.enqueue_function[attn_i8[LAYERS, LAYER]](
        q_d.unsafe_ptr(),
        c_d.unsafe_ptr(),
        pb_d.unsafe_ptr(),
        sel_d.unsafe_ptr(),
        cnt_d.unsafe_ptr(),
        lut_d.unsafe_ptr(),
        cl_d.unsafe_ptr(),
        rows,
        pages_per_seq,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.synchronize()
    var pa = List(length=rows * pf, fill=Float32(0))
    var pb = List(length=rows * pf, fill=Float32(0))
    ctx.enqueue_copy(pa.unsafe_ptr(), pa_d)
    ctx.enqueue_copy(pb.unsafe_ptr(), pb_d)
    ctx.synchronize()
    # Both launches read the same fp16 values, but the int8 widening multiplies
    # in fp16 (<= 1 ulp = 4.9e-4 per element): 2e-3 leaves 4x for the sums.
    var peak = Float32(0)
    var worst = Float32(0)
    var nonzero = 0
    var bad_keyed = _compare_partials(
        pa, pb, rows, pf, Float32(2.0e-3), peak, worst, nonzero
    )
    # Against f64 over the dequantized cache the int8 kernel reads: weights
    # carry exp (1.05e-4, twice with the part rebase), the fp16 packing of p
    # (4.9e-4), an fp16-rounded score (4.9e-4) and fp32 sums (1.3e-4): 1.5e-3.
    var worst_f64 = Float64(0)
    var bad_f64 = 0
    var kd = List[Float64](length=WIDTH * HD, fill=0)
    var vd = List[Float64](length=WIDTH * HD, fill=0)
    for r in range(rows):
        var count = Int(cnt[r])
        for j in range(count):
            var tok = Int(sel[r * WIDTH + j])
            var page = Int(lut[r * pages_per_seq + tok // PAGE])
            var kr = _row(page, 0, LAYERS, LAYER, tok % PAGE) * HD
            var vr = _row(page, 1, LAYERS, LAYER, tok % PAGE) * HD
            for d in range(HD):
                kd[j * HD + d] = Float64(deq[kr + d])
                vd[j * HD + d] = Float64(deq[vr + d])
        bad_f64 += _grade_partials(
            q, kd, vd, pb, r, count, pf, 1.5e-3, worst_f64
        )
    var ok = nonzero > 0 and bad_keyed == 0 and bad_f64 == 0
    print(
        "KV_INT8 decode read rows=",
        rows,
        " worst_abs=",
        worst,
        " peak=",
        peak,
        " nonzero=",
        nonzero,
        " bad_vs_f64=",
        bad_f64,
        " worst_rel_f64=",
        worst_f64,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = q_d^
    _ = kv_d^
    _ = c_d^
    _ = sel_d^
    _ = cnt_d^
    _ = cl_d^
    _ = lut_d^
    _ = pa_d^
    _ = pb_d^
    # Async copies read these host lists: keep them alive past the sync.
    _ = fused^
    _ = sel^
    _ = cnt^
    _ = cl^
    return ok


comptime G = 3
comptime RATIO = 4
comptime TOPK_BLOCKS = 512


def _dense_launch[
    kv_dtype: DType, words: Int, gate: Bool
](
    ctx: DeviceContext,
    out_dev: DeviceBuffer[.float16],
    q_dev: DeviceBuffer[.float16],
    qoff_dev: DeviceBuffer[.uint32],
    clen_dev: DeviceBuffer[.uint32],
    bits_dev: DeviceBuffer[.uint32],
    kv_ptr: Int,
    lut_dev: DeviceBuffer[.uint32],
    proj_dev: DeviceBuffer[.float16],
    rows: Int,
    pages: Int,
) raises:
    var q_p = ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(q_dev.unsafe_ptr())
    )
    var kv_p = ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
        unsafe_from_address=kv_ptr
    )
    var out_p = MutPointer[Float16, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(out_dev.unsafe_ptr())
    )
    var qoff_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(qoff_dev.unsafe_ptr())
    )
    var clen_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(clen_dev.unsafe_ptr())
    )
    var lut_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(lut_dev.unsafe_ptr())
    )
    var bits_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bits_dev.unsafe_ptr())
    )
    var proj_p = ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(proj_dev.unsafe_ptr())
    )
    var scale = Float32(1) / sqrt(Float32(HD))
    comptime kernel = qsa_msa_dense_entry[
        DRAGONFLY_NUM_CORES,
        G,
        1,
        HD,
        words,
        True,
        gate,
        kv_dtype=kv_dtype,
    ]
    ctx.enqueue_function[kernel](
        q_p,
        kv_p,
        out_p,
        qoff_p,
        clen_p,
        lut_p,
        bits_p,
        rows,
        pages,
        1,
        UInt32(0),
        1,
        scale,
        proj_p,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=Int(FA_THREAD_MASK_SB),
    )


def _selected(bits: List[UInt32], nw: Int, row: Int, key: Int) -> Bool:
    var blk = key // RATIO
    var word = bits[row * nw + blk // 32]
    return ((word >> UInt32(blk % 32)) & UInt32(1)) != 0


def _oracle_row(
    q: List[Float16],
    kv: List[Float16],
    lut: List[UInt32],
    bits: List[UInt32],
    nw: Int,
    row: Int,
    pos: Int,
    head: Int,
) -> List[Float64]:
    """f64 attention of one query head over the keys the bitmap selects."""
    var scale = 1.0 / sqrt(Float64(HD))
    var acc = List[Float64](length=HD, fill=0)
    var keys = List[Int]()
    for k in range(pos + 1):
        if _selected(bits, nw, row, k):
            keys.append(k)
    var w = List[Float64](length=len(keys), fill=0)
    var mx = Float64(-1.0e300)
    for j in range(len(keys)):
        var tok = keys[j]
        var k_base = _row(Int(lut[tok // PAGE]), 0, 1, 0, tok % PAGE) * HD
        var s = Float64(0)
        for d in range(HD):
            s += Float64(q[(row * G + head) * HD + d]) * Float64(kv[k_base + d])
        w[j] = s * scale
        mx = max(mx, w[j])
    var den = Float64(0)
    for j in range(len(keys)):
        w[j] = exp(w[j] - mx)
        den += w[j]
    for j in range(len(keys)):
        var tok = keys[j]
        var v_base = _row(Int(lut[tok // PAGE]), 1, 1, 0, tok % PAGE) * HD
        for d in range(HD):
            acc[d] += (w[j] / den) * Float64(kv[v_base + d])
    return acc^


def _dense_case[
    nw: Int, gate: Bool
](ctx: DeviceContext, start: Int, rows: Int) raises -> Bool:
    """One chunk of the dense walk (`nw` bitmap words, optional fused gate)
    over int8 codes: the f64 oracle of the dequantized cache grades it, and so
    does the fp16 launch over that cache."""
    var pages = ceildiv(start + rows, PAGE)
    var q_n = rows * G * HD
    var pool_n = pages * 2 * PAGE * HD
    var scale_n = pages * 2 * PAGE * SB
    var q = List[Float16](length=q_n, fill=0)
    var kv = List(length=pool_n, fill=Float16(0))
    var codes = List(length=pool_n, fill=Int8(0))
    var scales = List(length=scale_n, fill=Float16(0))
    var deq = List(length=pool_n, fill=Float16(0))
    var lut = List[UInt32](length=pages, fill=0)
    var qoff: List[UInt32] = [0, UInt32(rows)]
    var clen: List[UInt32] = [UInt32(start)]
    var bits = List[UInt32](length=rows * nw, fill=0)
    var proj = List[Float16](length=rows * 2 * G * HD, fill=0)
    for i in range(len(proj)):
        proj[i] = (_sample(i, 5) * 8).cast[.float16]()
    for i in range(q_n):
        q[i] = _sample(i, 17).cast[.float16]()
    for i in range(pool_n):
        kv[i] = (_sample(i, 91) * 2).cast[.float16]()
    for p in range(pages):
        lut[p] = UInt32(pages - 1 - p)
    for r in range(pool_n // HD):
        _quantize(kv, r * HD, codes, r * HD, scales, r * SB)
        _dequant(codes, r * HD, scales, r * SB, deq, r * HD)
    var fused = _pack(codes, scales, pool_n // HD)
    for t in range(rows):
        var blocks = (start + t + 1) // RATIO
        for b in range(min(blocks + 1, nw * 32)):
            var keep = (
                blocks <= TOPK_BLOCKS
                or b == 0
                or b == blocks
                or Int(_hash(UInt64(t) * 1000003 + UInt64(b)) % UInt64(blocks))
                < TOPK_BLOCKS
            )
            if keep:
                bits[t * nw + b // 32] |= UInt32(1) << UInt32(b % 32)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_n)
    var out_f = ctx.enqueue_create_buffer[.float16](q_n)
    var out_8 = ctx.enqueue_create_buffer[.float16](q_n)
    var deq_dev = ctx.enqueue_create_buffer[.float16](pool_n)
    var c_dev = ctx.enqueue_create_buffer[.int8](pool_n // HD * ROW_STRIDE)
    var bits_dev = ctx.enqueue_create_buffer[.uint32](rows * nw)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](pages)
    var proj_dev = ctx.enqueue_create_buffer[.float16](rows * 2 * G * HD)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](2)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](1)
    ctx.enqueue_copy(q_dev, q.unsafe_ptr())
    ctx.enqueue_copy(deq_dev, deq.unsafe_ptr())
    ctx.enqueue_copy(c_dev, fused.unsafe_ptr())
    ctx.enqueue_copy(bits_dev, bits.unsafe_ptr())
    ctx.enqueue_copy(lut_dev, lut.unsafe_ptr())
    ctx.enqueue_copy(proj_dev, proj.unsafe_ptr())
    ctx.enqueue_copy(qoff_dev, qoff.unsafe_ptr())
    ctx.enqueue_copy(clen_dev, clen.unsafe_ptr())
    out_f.enqueue_fill(nan[.float16]())
    out_8.enqueue_fill(nan[.float16]())
    ctx.synchronize()
    _dense_launch[DType.float16, nw, gate](
        ctx,
        out_f,
        q_dev,
        qoff_dev,
        clen_dev,
        bits_dev,
        Int(deq_dev.unsafe_ptr()),
        lut_dev,
        proj_dev,
        rows,
        pages,
    )
    _dense_launch[DType.int8, nw, gate](
        ctx,
        out_8,
        q_dev,
        qoff_dev,
        clen_dev,
        bits_dev,
        Int(c_dev.unsafe_ptr()),
        lut_dev,
        proj_dev,
        rows,
        pages,
    )
    var got_f = List[Float16](length=q_n, fill=0)
    var got_8 = List[Float16](length=q_n, fill=0)
    ctx.enqueue_copy(got_f.unsafe_ptr(), out_f)
    ctx.enqueue_copy(got_8.unsafe_ptr(), out_8)
    ctx.synchronize()
    var unwritten = 0
    var vs_f16 = Float32(0)
    for i in range(q_n):
        if not isfinite(got_8[i]) or not isfinite(got_f[i]):
            unwritten += 1
        vs_f16 = max(
            vs_f16, abs(got_8[i].cast[.float32]() - got_f[i].cast[.float32]())
        )
    var bad = 0
    var worst = Float64(0)
    var checked = List[Int]()
    for r in range(0, rows, 61):
        checked.append(r)
    checked.append(rows - 1)
    for row in checked:
        for head in range(G):
            var want = _oracle_row(
                q, deq, lut, bits, nw, row, start + row, head
            )
            var peak = Float64(0)
            var err = Float64(0)
            var expect = List[Float64](length=HD, fill=0)
            for d in range(HD):
                var gv = Float32(proj[(row * 2 * G + 2 * head + 1) * HD + d])
                var sg = (1.0 / (1.0 + exp(-gv))).cast[.float16]()
                expect[d] = want[d] * Float64(Float32(sg)) if gate else want[d]
                peak = max(peak, abs(expect[d]))
            for d in range(HD):
                err = max(
                    err,
                    abs(Float64(got_8[(row * G + head) * HD + d]) - expect[d]),
                )
            worst = max(worst, err)
            # Output <= 1 (|v| <= 1, gate < 1): fp16 output rounding (4.9e-4),
            # p packing, exp and the gate's fp16 sum to ~2e-3, so 1e-2 is 5x.
            if err > 0.01 or err > 0.1 * peak:
                bad += 1
    # Same fp16 values on both sides but a 1 ulp (4.9e-4) widening difference
    # on outputs <= 1, plus the shared roundings above: 2e-3.
    var ok = unwritten == 0 and bad == 0 and vs_f16 <= Float32(2.0e-3)
    print(
        "KV_INT8 dense read words=",
        nw,
        " gate=",
        gate,
        " start=",
        start,
        " rows=",
        rows,
        " unwritten=",
        unwritten,
        " bad_rows=",
        bad,
        " worst_abs=",
        worst,
        " vs_fp16_cache=",
        vs_f16,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = q_dev^
    _ = out_f^
    _ = out_8^
    _ = deq_dev^
    _ = c_dev^
    _ = bits_dev^
    _ = lut_dev^
    _ = proj_dev^
    _ = qoff_dev^
    _ = clen_dev^
    # Async copies read these host lists: keep them alive past the sync.
    _ = fused^
    _ = qoff^
    _ = clen^
    return ok


comptime SEL_WIDTH = 2048


def _selected_launch[
    kv_dtype: DType, sort: Bool
](
    ctx: DeviceContext,
    out_dev: DeviceBuffer[.float16],
    q_dev: DeviceBuffer[.float16],
    qoff_dev: DeviceBuffer[.uint32],
    kv_ptr: Int,
    lut_dev: DeviceBuffer[.uint32],
    sel_dev: DeviceBuffer[.int32],
    cnt_dev: DeviceBuffer[.int32],
    rows: Int,
    pages: Int,
) raises:
    """The layer's two selected-attention arms: `sort` is the position-order
    arm with `QSA_PF2_KEY_TILE`-key tiles, else the selector-order arm."""
    comptime kernel = _msa_selected_entry[
        DRAGONFLY_NUM_CORES,
        G,
        1,
        HD,
        SEL_WIDTH,
        0,
        0,
        sort_selection=sort,
        key_tile=QSA_PF2_KEY_TILE if sort else MSA_SELECTED_KEY_TILE,
        kv_dtype=kv_dtype,
    ]
    ctx.enqueue_function[kernel](
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(q_dev.unsafe_ptr())
        ),
        ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
            unsafe_from_address=kv_ptr
        ),
        MutPointer[Float16, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(out_dev.unsafe_ptr())
        ),
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(qoff_dev.unsafe_ptr())
        ),
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(lut_dev.unsafe_ptr())
        ),
        ImmPointer[Int32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(sel_dev.unsafe_ptr())
        ),
        ImmPointer[Int32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(cnt_dev.unsafe_ptr())
        ),
        rows,
        pages,
        1,
        UInt32(0),
        1,
        Float32(1) / sqrt(Float32(HD)),
        SEL_WIDTH,
        PAGE,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=Int(FA_THREAD_MASK_SB),
    )


def _selected_case(
    ctx: DeviceContext, start: Int, rows: Int, sort: Bool
) raises -> Bool:
    """Prefill selected attention over int8 codes: query row `t` at position
    `start + t` attends to an explicit token list (reversed, so the sorting arm
    reorders it), graded against the fp16 launch and f64 over the dequantized
    cache."""
    var pages = ceildiv(start + rows, PAGE)
    var q_n = rows * G * HD
    var pool_n = pages * 2 * PAGE * HD
    var q = List[Float16](length=q_n, fill=0)
    var kv = List(length=pool_n, fill=Float16(0))
    var codes = List(length=pool_n, fill=Int8(0))
    var scales = List(length=pages * 2 * PAGE * SB, fill=Float16(0))
    var deq = List(length=pool_n, fill=Float16(0))
    var lut = List[UInt32](length=pages, fill=0)
    var qoff: List[UInt32] = [0, UInt32(rows)]
    var sel = List[Int32](length=rows * SEL_WIDTH, fill=0)
    var cnt = List[Int32](length=rows, fill=0)
    for i in range(q_n):
        q[i] = _sample(i, 23).cast[.float16]()
    for i in range(pool_n):
        kv[i] = (_sample(i, 29) * 2).cast[.float16]()
    for p in range(pages):
        lut[p] = UInt32(pages - 1 - p)
    for r in range(pool_n // HD):
        _quantize(kv, r * HD, codes, r * HD, scales, r * SB)
        _dequant(codes, r * HD, scales, r * SB, deq, r * HD)
    var fused = _pack(codes, scales, pool_n // HD)
    for t in range(rows):
        var seen = start + t + 1
        var n = min(SEL_WIDTH - (t % 7) * 100, seen)
        cnt[t] = Int32(n)
        for j in range(n):
            sel[t * SEL_WIDTH + n - 1 - j] = Int32(j * seen // n)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_n)
    var out_f = ctx.enqueue_create_buffer[.float16](q_n)
    var out_8 = ctx.enqueue_create_buffer[.float16](q_n)
    var deq_dev = ctx.enqueue_create_buffer[.float16](pool_n)
    var c_dev = ctx.enqueue_create_buffer[.int8](pool_n // HD * ROW_STRIDE)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](pages)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](2)
    var sel_dev = ctx.enqueue_create_buffer[.int32](rows * SEL_WIDTH)
    var cnt_dev = ctx.enqueue_create_buffer[.int32](rows)
    ctx.enqueue_copy(q_dev, q.unsafe_ptr())
    ctx.enqueue_copy(deq_dev, deq.unsafe_ptr())
    ctx.enqueue_copy(c_dev, fused.unsafe_ptr())
    ctx.enqueue_copy(lut_dev, lut.unsafe_ptr())
    ctx.enqueue_copy(qoff_dev, qoff.unsafe_ptr())
    ctx.enqueue_copy(sel_dev, sel.unsafe_ptr())
    ctx.enqueue_copy(cnt_dev, cnt.unsafe_ptr())
    out_f.enqueue_fill(nan[.float16]())
    out_8.enqueue_fill(nan[.float16]())
    ctx.synchronize()
    if sort:
        _selected_launch[DType.float16, True](
            ctx,
            out_f,
            q_dev,
            qoff_dev,
            Int(deq_dev.unsafe_ptr()),
            lut_dev,
            sel_dev,
            cnt_dev,
            rows,
            pages,
        )
        _selected_launch[DType.int8, True](
            ctx,
            out_8,
            q_dev,
            qoff_dev,
            Int(c_dev.unsafe_ptr()),
            lut_dev,
            sel_dev,
            cnt_dev,
            rows,
            pages,
        )
    else:
        _selected_launch[DType.float16, False](
            ctx,
            out_f,
            q_dev,
            qoff_dev,
            Int(deq_dev.unsafe_ptr()),
            lut_dev,
            sel_dev,
            cnt_dev,
            rows,
            pages,
        )
        _selected_launch[DType.int8, False](
            ctx,
            out_8,
            q_dev,
            qoff_dev,
            Int(c_dev.unsafe_ptr()),
            lut_dev,
            sel_dev,
            cnt_dev,
            rows,
            pages,
        )
    var got_f = List[Float16](length=q_n, fill=0)
    var got_8 = List[Float16](length=q_n, fill=0)
    ctx.enqueue_copy(got_f.unsafe_ptr(), out_f)
    ctx.enqueue_copy(got_8.unsafe_ptr(), out_8)
    ctx.synchronize()
    var unwritten = 0
    var vs_f16 = Float32(0)
    for i in range(q_n):
        if not isfinite(got_8[i]) or not isfinite(got_f[i]):
            unwritten += 1
        vs_f16 = max(
            vs_f16, abs(got_8[i].cast[.float32]() - got_f[i].cast[.float32]())
        )
    var bad = 0
    var worst = Float64(0)
    var w = List[Float64](length=SEL_WIDTH, fill=0)
    for row in range(0, rows, 37):
        var n = Int(cnt[row])
        for head in range(G):
            var mx = Float64(-1.0e300)
            for j in range(n):
                var tok = Int(sel[row * SEL_WIDTH + j])
                var kb = _row(Int(lut[tok // PAGE]), 0, 1, 0, tok % PAGE) * HD
                var s = Float64(0)
                for d in range(HD):
                    s += Float64(q[(row * G + head) * HD + d]) * Float64(
                        deq[kb + d]
                    )
                w[j] = s / sqrt(Float64(HD))
                mx = max(mx, w[j])
            var den = Float64(0)
            for j in range(n):
                w[j] = exp(w[j] - mx)
                den += w[j]
            var err = Float64(0)
            for d in range(HD):
                var acc = Float64(0)
                for j in range(n):
                    var tok = Int(sel[row * SEL_WIDTH + j])
                    var vb = _row(Int(lut[tok // PAGE]), 1, 1, 0, tok % PAGE)
                    acc += (w[j] / den) * Float64(deq[vb * HD + d])
                err = max(
                    err, abs(Float64(got_8[(row * G + head) * HD + d]) - acc)
                )
            worst = max(worst, err)
            # Same budget as the dense walk without its gate: 1e-2 is 5x.
            if err > 0.01:
                bad += 1
    var ok = unwritten == 0 and bad == 0 and vs_f16 <= Float32(2.0e-3)
    print(
        "KV_INT8 selected read sort=",
        sort,
        " start=",
        start,
        " rows=",
        rows,
        " unwritten=",
        unwritten,
        " bad_rows=",
        bad,
        " worst_abs=",
        worst,
        " vs_fp16_cache=",
        vs_f16,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = q_dev^
    _ = out_f^
    _ = out_8^
    _ = deq_dev^
    _ = c_dev^
    _ = lut_dev^
    _ = qoff_dev^
    _ = sel_dev^
    _ = cnt_dev^
    # Async copies read these host lists: keep them alive past the sync.
    _ = fused^
    _ = qoff^
    return ok


comptime E_LAYERS = 12
comptime E_LAYER = 11
comptime E_ROWS = 24
comptime E_PROMPT = 4054
comptime E_CHUNK = 2027
comptime E_STEPS = 10
comptime E_PAGES_PER_SEQ = 32
comptime E_SPREAD = 3
comptime E_W = (NQ + 2) * HD


def _serving_case(ctx: DeviceContext) raises -> Bool:
    """The serving layout: 24 sequences with the SAME prompt on distinct,
    scattered pages of a 1.9 GiB int8 pool, written by two prefill chunks, then
    decode steps (decode write, then the selected read). Every int8 row of
    one step must be bit-equal to row 0, each row's partials must match the
    fp16 path's within the quantization error, and the last step's must match
    a host f64 attention over the stored int8 cache."""
    var rows = E_ROWS
    var total = rows * E_PAGES_PER_SEQ
    var max_pos = 4096 + 64
    var qkv_pos = List(length=max_pos * E_W, fill=Float16(0))
    for i in range(max_pos * E_W):
        qkv_pos[i] = (_sample(i, 7) * 4).cast[.float16]()
    var freqs = List(length=max_pos * HD, fill=Float16(0))
    for p in range(max_pos):
        for f in range(HD // 2):
            var phase = Float32(p + 1) * Float32(f + 1) * Float32(0.003)
            freqs[p * HD + 2 * f] = cos(phase).cast[.float16]()
            freqs[p * HD + 2 * f + 1] = sin(phase).cast[.float16]()
    var lut_f = List(length=total, fill=UInt32(0))
    var lut_i = List(length=total, fill=UInt32(0))
    for b in range(rows):
        for p in range(E_PAGES_PER_SEQ):
            var idx = b * E_PAGES_PER_SEQ + p
            lut_f[idx] = UInt32(idx)
            var j = (
                b * E_PAGES_PER_SEQ + (E_PAGES_PER_SEQ - 1 - p) if b % 2
                == 1 else idx
            )
            lut_i[idx] = UInt32(
                j * E_SPREAD + Int(_hash(UInt64(j) + 5) % UInt64(E_SPREAD))
            )
    var pool_f = total * 2 * E_LAYERS * PAGE * HD
    var pool_i = total * E_SPREAD * 2 * E_LAYERS * PAGE * ROW_STRIDE
    var f_d = ctx.enqueue_create_buffer[.float16](pool_f)
    var c_d = ctx.enqueue_create_buffer[.int8](pool_i)
    var fr_d = ctx.enqueue_create_buffer[.float16](max_pos * HD)
    var lf_d = ctx.enqueue_create_buffer[.uint32](total)
    var li_d = ctx.enqueue_create_buffer[.uint32](total)
    ctx.enqueue_copy(fr_d, freqs.unsafe_ptr())
    ctx.enqueue_copy(lf_d, lut_f.unsafe_ptr())
    ctx.enqueue_copy(li_d, lut_i.unsafe_ptr())
    f_d.enqueue_fill(Float16(0))
    c_d.enqueue_fill(POISON_CODE)
    ctx.synchronize()

    # Prefill: two ragged chunks of the same positions for every sequence.
    var qkv_h = List(length=rows * E_CHUNK * E_W, fill=Float16(0))
    var ro = List(length=rows + 1, fill=UInt32(0))
    var cl = List(length=rows, fill=UInt32(0))
    var qkv_d = ctx.enqueue_create_buffer[.float16](rows * E_CHUNK * E_W)
    var qo_f = ctx.enqueue_create_buffer[.float16](rows * E_CHUNK * NQ * HD)
    var qo_i = ctx.enqueue_create_buffer[.float16](rows * E_CHUNK * NQ * HD)
    var ro_d = ctx.enqueue_create_buffer[.uint32](rows + 1)
    var cl_d = ctx.enqueue_create_buffer[.uint32](rows)
    for chunk in range(2):
        var c0 = chunk * E_CHUNK
        for b in range(rows):
            for t in range(E_CHUNK):
                for i in range(E_W):
                    qkv_h[(b * E_CHUNK + t) * E_W + i] = qkv_pos[
                        (c0 + t) * E_W + i
                    ]
            ro[b] = UInt32(b * E_CHUNK)
            cl[b] = UInt32(c0)
        ro[rows] = UInt32(rows * E_CHUNK)
        ctx.enqueue_copy(qkv_d, qkv_h.unsafe_ptr())
        ctx.enqueue_copy(ro_d, ro.unsafe_ptr())
        ctx.enqueue_copy(cl_d, cl.unsafe_ptr())
        ctx.synchronize()
        ctx.enqueue_function[store_f16_prefill[E_LAYERS, E_LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo_f.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            f_d.unsafe_ptr(),
            lf_d.unsafe_ptr(),
            rows * E_CHUNK,
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.enqueue_function[store_i8_prefill[E_LAYERS, E_LAYER]](
            qkv_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qo_i.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            li_d.unsafe_ptr(),
            rows * E_CHUNK,
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.synchronize()
    _ = qkv_d^
    _ = qo_f^
    _ = qo_i^

    # The prefill's int8 rows equal the oracle's quantization of the fp16 rows.
    var kvh = List(length=pool_f, fill=Float16(0))
    var codes = List(length=pool_i, fill=Int8(0))
    var scl = codes.unsafe_ptr().unsafe_bitcast[Float16]()
    var want_c = List(length=HD, fill=Int8(0))
    var want_s = List(length=SB, fill=Float16(0))
    ctx.enqueue_copy(kvh.unsafe_ptr(), f_d)
    ctx.enqueue_copy(codes.unsafe_ptr(), c_d)
    ctx.synchronize()
    var bad_rows = 0
    for b in range(rows):
        for pos in range(E_PROMPT):
            var pf_ = Int(lut_f[b * E_PAGES_PER_SEQ + pos // PAGE])
            var pi_ = Int(lut_i[b * E_PAGES_PER_SEQ + pos // PAGE])
            for plane in range(2):
                var rf = _row(pf_, plane, E_LAYERS, E_LAYER, pos % PAGE)
                var ri = _row(pi_, plane, E_LAYERS, E_LAYER, pos % PAGE)
                _quantize(kvh, rf * HD, want_c, 0, want_s, 0)
                var bad = False
                for blk in range(SB):
                    if (
                        scl.unsafe_offset((ri * ROW_STRIDE + HD) // 2 + blk)[]
                        != want_s[blk]
                    ):
                        bad = True
                for c in range(HD):
                    if (
                        abs(Int(codes[ri * ROW_STRIDE + c]) - Int(want_c[c]))
                        > 1
                    ):
                        bad = True
                if bad:
                    bad_rows += 1
    print(
        "KV_INT8 serving prefill bad_rows=",
        bad_rows,
        "of",
        rows * E_PROMPT * 2,
        " -> ",
        "PASS" if bad_rows == 0 else "FAIL",
    )

    # Decode steps.
    var pf = qsa_attn_partial_row_floats(NQ, HD)
    var qkv_s = List(length=rows * E_W, fill=Float16(0))
    var sel = List(length=rows * WIDTH, fill=Int32(0))
    var cnt = List(length=rows, fill=Int32(0))
    var qs_d = ctx.enqueue_create_buffer[.float16](rows * E_W)
    var qf_d = ctx.enqueue_create_buffer[.float16](rows * NQ * HD)
    var qi_d = ctx.enqueue_create_buffer[.float16](rows * NQ * HD)
    var sel_d = ctx.enqueue_create_buffer[.int32](rows * WIDTH)
    var cnt_d = ctx.enqueue_create_buffer[.int32](rows)
    var pa_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    var pb_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    var pa = List(length=rows * pf, fill=Float32(0))
    var pb = List(length=rows * pf, fill=Float32(0))
    var qi_h = List(length=rows * NQ * HD, fill=Float16(0))
    var ok = bad_rows == 0
    for step in range(E_STEPS):
        var pos = E_PROMPT + step
        for b in range(rows):
            ro[b] = UInt32(b)
            cl[b] = UInt32(pos)
            cnt[b] = Int32(WIDTH)
            for i in range(E_W):
                qkv_s[b * E_W + i] = qkv_pos[pos * E_W + i]
            for j in range(WIDTH):
                sel[b * WIDTH + j] = Int32((j * pos) // (WIDTH - 1))
        ro[rows] = UInt32(rows)
        ctx.enqueue_copy(qs_d, qkv_s.unsafe_ptr())
        ctx.enqueue_copy(ro_d, ro.unsafe_ptr())
        ctx.enqueue_copy(cl_d, cl.unsafe_ptr())
        ctx.enqueue_copy(sel_d, sel.unsafe_ptr())
        ctx.enqueue_copy(cnt_d, cnt.unsafe_ptr())
        pa_d.enqueue_fill(Float32(0))
        pb_d.enqueue_fill(Float32(0))
        ctx.synchronize()
        ctx.enqueue_function[store_f16_decode[E_LAYERS, E_LAYER]](
            qs_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qf_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            f_d.unsafe_ptr(),
            lf_d.unsafe_ptr(),
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.enqueue_function[store_i8_decode[E_LAYERS, E_LAYER]](
            qs_d.unsafe_ptr(),
            fr_d.unsafe_ptr(),
            qi_d.unsafe_ptr(),
            ro_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            li_d.unsafe_ptr(),
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.synchronize()
        ctx.enqueue_function[attn_f16[E_LAYERS, E_LAYER]](
            qf_d.unsafe_ptr(),
            f_d.unsafe_ptr(),
            pa_d.unsafe_ptr(),
            sel_d.unsafe_ptr(),
            cnt_d.unsafe_ptr(),
            lf_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.enqueue_function[attn_i8[E_LAYERS, E_LAYER]](
            qi_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            pb_d.unsafe_ptr(),
            sel_d.unsafe_ptr(),
            cnt_d.unsafe_ptr(),
            li_d.unsafe_ptr(),
            cl_d.unsafe_ptr(),
            rows,
            E_PAGES_PER_SEQ,
            grid_dim=DRAGONFLY_NUM_CORES,
            block_dim=NPU_ALL_THREADS,
        )
        ctx.synchronize()
        ctx.enqueue_copy(pa.unsafe_ptr(), pa_d)
        ctx.enqueue_copy(pb.unsafe_ptr(), pb_d)
        ctx.synchronize()
        var peak = Float32(0)
        var worst = Float32(0)
        var nonzero = 0
        var row_diff = 0
        for r in range(rows):
            for i in range(pf):
                if pb[r * pf + i] != pb[i]:
                    row_diff += 1
        # Coarse guard against a wrong row or scale: int8 rounding moves O by
        # up to ~1.6% of its peak at these magnitudes (absmax / 254 per element),
        # so 4e-2 is 2.5x that; the f64 grade below is the precise check.
        var bad = _compare_partials(
            pa, pb, rows, pf, Float32(4e-2), peak, worst, nonzero
        )
        var bad_f64 = 0
        var worst_f64 = Float64(0)
        if step == E_STEPS - 1:
            ctx.enqueue_copy(codes.unsafe_ptr(), c_d)
            ctx.enqueue_copy(qi_h.unsafe_ptr(), qi_d)
            ctx.synchronize()
            var kd = List[Float64](length=WIDTH * HD, fill=0)
            var vd = List[Float64](length=WIDTH * HD, fill=0)
            for r in range(rows):
                for j in range(WIDTH):
                    var tok = Int(sel[r * WIDTH + j])
                    var page = Int(lut_i[r * E_PAGES_PER_SEQ + tok // PAGE])
                    var off = tok % PAGE
                    _fused_row_f64(
                        codes,
                        _row(page, 0, E_LAYERS, E_LAYER, off),
                        kd,
                        j * HD,
                    )
                    _fused_row_f64(
                        codes,
                        _row(page, 1, E_LAYERS, E_LAYER, off),
                        vd,
                        j * HD,
                    )
                # The same bound as the decode read case: the kernel reads
                # exactly these stored values.
                bad_f64 += _grade_partials(
                    qi_h, kd, vd, pb, r, WIDTH, pf, 1.5e-3, worst_f64
                )
        var step_ok = row_diff == 0 and bad == 0 and bad_f64 == 0 and peak > 0
        print(
            "KV_INT8 serving step=",
            step,
            " pos=",
            pos,
            " row_diff_words=",
            row_diff,
            " bad_vs_f16=",
            bad,
            " bad_vs_f64=",
            bad_f64,
            " worst_abs=",
            worst,
            " peak=",
            peak,
            " -> ",
            "PASS" if step_ok else "FAIL",
        )
        ok = ok and step_ok
    _ = f_d^
    _ = c_d^
    _ = fr_d^
    _ = lf_d^
    _ = li_d^
    _ = ro_d^
    _ = cl_d^
    _ = qs_d^
    _ = qf_d^
    _ = qi_d^
    _ = sel_d^
    _ = cnt_d^
    _ = pa_d^
    _ = pb_d^
    # Async copies read these host lists: keep them alive past the sync.
    _ = freqs^
    _ = qkv_h^
    _ = qkv_s^
    _ = ro^
    _ = cl^
    _ = sel^
    _ = cnt^
    return ok


def main() raises:
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok = _write_case(ctx, False) and ok
        ok = _write_case(ctx, True) and ok
        for rows in [1, 6, 12, 24]:
            ok = _decode_read_case(ctx, rows) and ok
        ok = _dense_case[QSA_V3_PAGES, True](ctx, 0, 1024) and ok
        ok = _dense_case[QSA_V3_PAGES, True](ctx, 4096, 1024) and ok
        ok = _dense_case[QSA_V3_PAGES, False](ctx, 4096, 512) and ok
        ok = _dense_case[QSA_V3_LONG_PAGES, True](ctx, 12000, 512) and ok
        for sort in [False, True]:
            ok = _selected_case(ctx, 9000, 256, sort) and ok
        ok = _serving_case(ctx) and ok
    assert_true(ok)
