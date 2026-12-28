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
"""The qwen4_exp PLE gate (`layers/ple.py`'s `PLE.__call__` after the embedding
allgather, plus the residual add) as one custom op, `qwen4_exp.ple_gate`,
routing decode or prefill by row count in its launcher."""

from std.math import align_up, ceildiv, sqrt

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.sync import _syncht
from qaic_max.vtcm import VTCMAllocator
from nn.activations import sigmoid, silu

from ..glm53.common import NUM_COMPUTE_THREADS
from .._device import DRAGONFLY
from ..glm53.layer_common import (
    F16Ptr,
    I32Ptr,
    PREFILL_ROWS,
    SCRATCH_ALIGN,
    U8Ptr,
    U32Ptr,
    Scratch,
    core_barrier,
    gemm_fp16_stage,
    max_b_scratch_bytes,
    region,
)
from ..matmul.adapter import (
    _gemv_batch_band_applies,
    gemv_mxfp6_batch_band_applies,
)
from ..mxfp6 import MXFP6_BLOCK_SIZE, MXFP6_NUM_BYTES_PER_CHUNK
from ..ple.gather import (
    PLE_MXFP4_BLOCK,
    _ple_decode_row,
    ple_mxfp4_bytes_per_row,
)
from ..reduce import RowReduce
from ..rms_norm import RMSNorm2Pass
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps
from .hc_site import _gemv_mxfp6_rows, _gemv_rows, gemm_mxfp6_stage

comptime _PLE_CORES: Int = DRAGONFLY_NUM_CORES
comptime _PLE_EPS: Float32 = 1e-6
"""`rms_norm_eps` of the checkpoint; the Python side only routes it."""
comptime _PLE_NORM_EPS: Float32 = 0.25 * _PLE_EPS
"""`GroupedRMSNorm` scales x by 1/2 and epsilon by 1/4 (exact in fp32)."""
comptime _GATE_FLOOR_F16: Float16 = 1e-6
"""`ple.py`'s `_GATE_FLOOR` as the graph's fp16 constant (a subnormal)."""
comptime PLE_CONV_K: Int = 4
"""Conv taps. `_ple_conv_row` splits the `[C*H, 1, 4]` weight's interleaved
taps with two `deinterleave`s, so the op takes exactly four."""
comptime PLE_DECODE_MAX_ROWS: Int = 8
comptime _VEC_W: Int = 64
"""fp16 lanes per HVX vector."""
comptime _MXFP6_CHUNK_K: Int = 128


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


struct PleGateScratch:
    """Byte offsets of the arena's regions: the key projection `[T, C*H]`,
    the value projection `[T, H]` and the conv frames `[T, C*H]`. `gated`
    has no region: it is staged in `out_hs`."""

    var total: Int
    var key: Int
    var value: Int
    var frames: Int

    def __init__(out self, rows: Int, hidden: Int, hc: Int):
        var s = Scratch()
        self.key = s.take(rows * hc * hidden, 2)
        self.value = s.take(rows * hidden, 2)
        self.frames = s.take(rows * hc * hidden, 2)
        self.total = s.bytes


def ple_arena_rows(rows: Int) -> Int:
    """Rows the arena is sized for: a prefill launch rounds up to
    `PREFILL_ROWS` so the driver's buffer pool hands the same DDR back."""
    if rows <= PLE_DECODE_MAX_ROWS:
        return rows
    return align_up(rows, PREFILL_ROWS)


@always_inline
def _dma_in(tid: Int, src: F16Ptr, dst: F16Ptr, count: Int) -> UInt32:
    return DMAOps.submit_linear(
        UInt32(tid),
        src.unsafe_bitcast[UInt8](),
        UInt32(count * 2),
        dst.unsafe_bitcast[UInt8](),
        True,
        0,
    )


@always_inline
def _combined_row(
    frames: F16Ptr, window: F16Ptr, idx: Int, rows: Int, width: Int
) -> F16Ptr:
    """Row `idx` of `concat(frames [rows], window [B*W])`, as `ple.py`'s
    `combined`, which `window_gather_plan` indexes."""
    if idx < rows:
        return frames.unsafe_offset(idx * width)
    return window.unsafe_offset((idx - rows) * width)


@always_inline
def _ple_gate_scale[
    w: Int
](g: SIMD[DType.float16, w]) -> SIMD[DType.float16, w]:
    """`sigmoid(sign(g) * sqrt(max(|g|, floor)))` as `ple.py` writes it: every
    op an fp16 op rounded to fp16, the clamp as `(a + F + |a - F|) * 0.5`,
    `sqrt` and `sigmoid` the graph kernels' own (`std.math.sqrt`."""
    comptime F16 = DType.float16
    var zero = SIMD[F16, w](0)
    var one = SIMD[F16, w](1)
    var sign = g.gt(zero).select(one, g.lt(zero).select(-one, zero))
    var floor = SIMD[F16, w](_GATE_FLOOR_F16)
    var a = abs(g)
    var clamped = ((a + floor) + abs(a - floor)) * SIMD[F16, w](0.5)
    return sigmoid[F16, w](sqrt(clamped) * sign)


@always_inline
def _ple_root_h(hidden: Int) -> Float16:
    """`math.sqrt(H)` as the graph's fp16 divisor."""
    return sqrt(Float32(hidden)).cast[DType.float16]()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _ple_gate_value(key: F16Ptr, query: F16Ptr, hidden: Int) -> Float16:
    """`sigmoid(sign(g) * sqrt(max(|g|, floor)))` of `g = sum(key * query) /
    sqrt(H)`, op for op as the graph: the product is its own fp16 op (formed
    in `key`, which nothing reads after), the sum `RowReduce`."""
    for i in range(0, hidden, _VEC_W):
        key.unsafe_store[width=_VEC_W](
            i,
            key.unsafe_load[width=_VEC_W](i)
            * query.unsafe_load[width=_VEC_W](i),
        )
    var dot = (
        RowReduce[DType.float16, DType.float32](hidden)
        .reduce_row[op=SIMD.__add__](key, Float16(0))
        .cast[DType.float16]()
    )
    var g = dot / _ple_root_h(hidden)
    return _ple_gate_scale[1](SIMD[DType.float16, 1](g))[0]


@__llvm_metadata(`llvm.hexagon_hvx`)
def _ple_norm_row(
    out_row: F16Ptr, x: F16Ptr, w: F16Ptr, ones: F16Ptr, hidden: Int
):
    """One stream's `GroupedRMSNorm` as the graph runs it: `0.5 * x` (an fp16
    op, so tiny `x` rounds), the rms_norm kernel's own `RMSNorm2Pass` over
    that with `epsilon / 4` (`pass1`, then `pass2` against a row of ones."""
    var half = SIMD[DType.float16, _VEC_W](0.5)
    for k in range(0, hidden, _VEC_W):
        out_row.unsafe_store[width=_VEC_W](
            k, x.unsafe_load[width=_VEC_W](k) * half
        )
    var norm = RMSNorm2Pass[DType.float16, True](hidden, _PLE_NORM_EPS)
    norm.pass2(out_row, out_row, ones, norm.pass1(out_row))
    var one = SIMD[DType.float32, _VEC_W](1.0)
    for k in range(0, hidden, _VEC_W):
        var s = (
            w.unsafe_load[width=_VEC_W](k).cast[DType.float32]() + one
        ).cast[DType.float16]()
        out_row.unsafe_store[width=_VEC_W](
            k, out_row.unsafe_load[width=_VEC_W](k) * s
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _ple_scale_row(out_row: F16Ptr, value: F16Ptr, s: Float16, hidden: Int):
    """`out = s * value` in fp16, as `sigmoid(gate) * value`."""
    var sv = SIMD[DType.float16, _VEC_W](s)
    for i in range(0, hidden, _VEC_W):
        out_row.unsafe_store[width=_VEC_W](
            i, sv * value.unsafe_load[width=_VEC_W](i)
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _ple_conv_row(
    out_row: F16Ptr,
    r0: F16Ptr,
    r1: F16Ptr,
    r2: F16Ptr,
    r3: F16Ptr,
    gains: F16Ptr,
    hs: F16Ptr,
    gated: F16Ptr,
    hidden: Int,
):
    """`out = hs + (gated + silu(sum_k r_k * gain_k))` over one stream, every
    product and sum rounded to fp16 in tap order as the graph's loop."""
    comptime assert PLE_CONV_K == 4, "the tap split takes four taps"
    for j in range(0, hidden, _VEC_W):
        var g = gains.unsafe_load[width=PLE_CONV_K * _VEC_W](j * PLE_CONV_K)
        var even_odd = g.deinterleave()
        var taps02 = even_odd[0].deinterleave()
        var taps13 = even_odd[1].deinterleave()
        var acc = r0.unsafe_load[width=_VEC_W](j) * taps02[0]
        acc = acc + r1.unsafe_load[width=_VEC_W](j) * taps13[0]
        acc = acc + r2.unsafe_load[width=_VEC_W](j) * taps02[1]
        acc = acc + r3.unsafe_load[width=_VEC_W](j) * taps13[1]
        var injected = gated.unsafe_load[width=_VEC_W](j) + silu[
            DType.float16, _VEC_W
        ](acc)
        out_row.unsafe_store[width=_VEC_W](
            j, hs.unsafe_load[width=_VEC_W](j) + injected
        )


@always_inline
def _proj_is_gemv[mxfp6: Bool](rows: Int, K: Int, N: Int) -> Bool:
    """Whether the graph's `mo.matmul` runs this projection as a GEMV: one row
    always, a few rows inside the adapter's band (which depends on `N`, and
    for MXFP6 is narrower than the fp16 one), else the HMX tile backend."""
    if rows == 1:
        return True
    comptime if mxfp6:
        return gemv_mxfp6_batch_band_applies(rows, K, N)
    else:
        return _gemv_batch_band_applies(rows, K, N)


@inline(.never)
def _ple_project[
    num_cores: Int, mxfp6: Bool
](
    c: F16Ptr,
    emb: F16Ptr,
    w: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    embed: Int,
    n: Int,
):
    """One projection `c[rows, n] = emb @ w^T` through the kernel the graph's
    `mo.matmul` picks for it: the fp16 / MXFP6 GEMV or the HMX GEMM."""
    if _proj_is_gemv[mxfp6](rows, embed, n):
        comptime if mxfp6:
            _gemv_mxfp6_rows[num_cores, PLE_DECODE_MAX_ROWS](
                c, emb, w, rows, embed, n
            )
        else:
            _gemv_rows[num_cores, PLE_DECODE_MAX_ROWS](
                c, emb, w.unsafe_bitcast[Float16](), rows, embed, n
            )
    else:
        comptime if mxfp6:
            gemm_mxfp6_stage[num_cores](c, emb, w, rows, embed, n)
        else:
            gemm_fp16_stage[num_cores](
                c, emb, w.unsafe_bitcast[Float16](), b_scratch, rows, embed, n
            )


def _ple_projections[
    num_cores: Int, mxfp6: Bool
](
    key: F16Ptr,
    value: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    embed: Int,
    hidden: Int,
    width: Int,
):
    """Phase 1: the key and value projections, each restaging `emb`. Two GEMVs
    need only a core barrier between them; a GEMM shares `b_scratch` (fp16)
    across cores, so any other pairing takes a global one."""
    _ple_project[num_cores, mxfp6](
        key, emb, w_key, b_scratch, rows, embed, width
    )
    if _proj_is_gemv[mxfp6](rows, embed, width) and _proj_is_gemv[mxfp6](
        rows, embed, hidden
    ):
        core_barrier()
    else:
        global_barrier[num_cores]()
    _ple_project[num_cores, mxfp6](
        value, emb, w_value, b_scratch, rows, embed, hidden
    )


@inline(.never)
def _ple_gate_phase[
    num_cores: Int
](
    gated: F16Ptr,
    frames: F16Ptr,
    key: F16Ptr,
    hs: F16Ptr,
    value: F16Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
):
    """Phase 2: one worker per `(t, c)` stream normalizes the key and the
    query, takes the gate, scales the value into `gated` and normalizes it
    into `frames`. HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var width = hc * hidden
    var row_bytes = _vtcm(hidden * 2)
    comptime BUFS = 9
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * BUFS * row_bytes).unsafe_offset(
        tid * BUFS * row_bytes
    )
    var k_v = mine.unsafe_bitcast[Float16]()
    var q_v = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float16]()
    var v_v = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float16]()
    var wk_v = mine.unsafe_offset(3 * row_bytes).unsafe_bitcast[Float16]()
    var wq_v = mine.unsafe_offset(4 * row_bytes).unsafe_bitcast[Float16]()
    var wc_v = mine.unsafe_offset(5 * row_bytes).unsafe_bitcast[Float16]()
    var g_v = mine.unsafe_offset(6 * row_bytes).unsafe_bitcast[Float16]()
    var f_v = mine.unsafe_offset(7 * row_bytes).unsafe_bitcast[Float16]()
    var ones = mine.unsafe_offset(8 * row_bytes).unsafe_bitcast[Float16]()
    for i in range(0, hidden, _VEC_W):
        ones.unsafe_store[width=_VEC_W](i, SIMD[DType.float16, _VEC_W](1))
    var first = Int(npu_core_idx()) + cores * tid
    for item in range(first, rows * hc, workers):
        var t = item // hc
        var c = item % hc
        var at = t * width + c * hidden
        var h_k = _dma_in(tid, key.unsafe_offset(at), k_v, hidden)
        var h_q = _dma_in(tid, hs.unsafe_offset(at), q_v, hidden)
        var h_v = _dma_in(tid, value.unsafe_offset(t * hidden), v_v, hidden)
        var h_wk = _dma_in(
            tid, norm_key.unsafe_offset(c * hidden), wk_v, hidden
        )
        var h_wq = _dma_in(
            tid, norm_query.unsafe_offset(c * hidden), wq_v, hidden
        )
        var h_wc = _dma_in(
            tid, norm_conv.unsafe_offset(c * hidden), wc_v, hidden
        )
        _ = DMAOps.wait(h_k)
        _ = DMAOps.wait(h_q)
        _ = DMAOps.wait(h_v)
        _ = DMAOps.wait(h_wk)
        _ = DMAOps.wait(h_wq)
        _ = DMAOps.wait(h_wc)
        _ple_norm_row(k_v, k_v, wk_v, ones, hidden)
        _ple_norm_row(q_v, q_v, wq_v, ones, hidden)
        var s = _ple_gate_value(k_v, q_v, hidden)
        _ple_scale_row(g_v, v_v, s, hidden)
        _ple_norm_row(f_v, g_v, wc_v, ones, hidden)
        var h_g = _dma_in(tid, g_v, gated.unsafe_offset(at), hidden)
        var h_f = _dma_in(tid, f_v, frames.unsafe_offset(at), hidden)
        _ = DMAOps.wait(h_g)
        _ = DMAOps.wait(h_f)


@inline(.never)
def _ple_conv_phase[
    num_cores: Int
](
    out_hs: F16Ptr,
    next_window: F16Ptr,
    hs: F16Ptr,
    frames: F16Ptr,
    window: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    rows: Int,
    batch: Int,
    window_len: Int,
    hidden: Int,
    hc: Int,
):
    """Phase 3: items `[0, T*C)` are conv streams (`out_hs[t, c]` from the four
    tap rows, `hs` and the `gated` phase 2 staged in `out_hs`), items `[T*C,
    T*C + B*W*C)` carried-window streams (one row copied through VTCM)."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var width = hc * hidden
    var row_bytes = _vtcm(hidden * 2)
    var gain_bytes = _vtcm(hidden * PLE_CONV_K * 2)
    var per_thread = gain_bytes + (PLE_CONV_K + 3) * row_bytes
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var gains = mine.unsafe_bitcast[Float16]()
    var rbase = mine.unsafe_offset(gain_bytes)
    var r0 = rbase.unsafe_bitcast[Float16]()
    var r1 = rbase.unsafe_offset(row_bytes).unsafe_bitcast[Float16]()
    var r2 = rbase.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float16]()
    var r3 = rbase.unsafe_offset(3 * row_bytes).unsafe_bitcast[Float16]()
    var hs_v = rbase.unsafe_offset(4 * row_bytes).unsafe_bitcast[Float16]()
    var g_v = rbase.unsafe_offset(5 * row_bytes).unsafe_bitcast[Float16]()
    var o_v = rbase.unsafe_offset(6 * row_bytes).unsafe_bitcast[Float16]()
    var loaded = -1
    var conv_items = rows * hc
    var total = conv_items + batch * window_len * hc
    var first = Int(npu_core_idx()) + cores * tid
    for item in range(first, total, workers):
        if item < conv_items:
            var t = item // hc
            var c = item % hc
            if c != loaded:
                _ = DMAOps.wait(
                    _dma_in(
                        tid,
                        conv_w.unsafe_offset(c * hidden * PLE_CONV_K),
                        gains,
                        hidden * PLE_CONV_K,
                    )
                )
                loaded = c
            var col = c * hidden
            var h0 = _dma_in(
                tid,
                _combined_row(
                    frames, window, Int(taps.unsafe_load(t)), rows, width
                ).unsafe_offset(col),
                r0,
                hidden,
            )
            var h1 = _dma_in(
                tid,
                _combined_row(
                    frames, window, Int(taps.unsafe_load(rows + t)), rows, width
                ).unsafe_offset(col),
                r1,
                hidden,
            )
            var h2 = _dma_in(
                tid,
                _combined_row(
                    frames,
                    window,
                    Int(taps.unsafe_load(2 * rows + t)),
                    rows,
                    width,
                ).unsafe_offset(col),
                r2,
                hidden,
            )
            var h3 = _dma_in(
                tid,
                _combined_row(
                    frames,
                    window,
                    Int(taps.unsafe_load(3 * rows + t)),
                    rows,
                    width,
                ).unsafe_offset(col),
                r3,
                hidden,
            )
            var at = t * width + col
            var h_hs = _dma_in(tid, hs.unsafe_offset(at), hs_v, hidden)
            var h_g = _dma_in(tid, out_hs.unsafe_offset(at), g_v, hidden)
            _ = DMAOps.wait(h0)
            _ = DMAOps.wait(h1)
            _ = DMAOps.wait(h2)
            _ = DMAOps.wait(h3)
            _ = DMAOps.wait(h_hs)
            _ = DMAOps.wait(h_g)
            _ple_conv_row(o_v, r0, r1, r2, r3, gains, hs_v, g_v, hidden)
            _ = DMAOps.wait(_dma_in(tid, o_v, out_hs.unsafe_offset(at), hidden))
        else:
            var q = item - conv_items
            var c = q % hc
            var bj = q // hc
            var src = _combined_row(
                frames, window, Int(next_rows.unsafe_load(bj)), rows, width
            ).unsafe_offset(c * hidden)
            _ = DMAOps.wait(_dma_in(tid, src, o_v, hidden))
            _ = DMAOps.wait(
                _dma_in(
                    tid,
                    o_v,
                    next_window.unsafe_offset(bj * width + c * hidden),
                    hidden,
                )
            )


def qwen4_exp_ple_gate_decode_kernel[
    num_cores: Int, mxfp6: Bool
](
    out_hs: F16Ptr,
    next_window: F16Ptr,
    hs: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    window: F16Ptr,
    arena: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    arena_rows: Int,
    batch: Int,
    window_len: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
):
    """Decode: `rows <= PLE_DECODE_MAX_ROWS`, the projections the graph's
    matmul runs at these rows (GEMV, or a GEMM past its band)."""
    var s = PleGateScratch(arena_rows, hidden, hc)
    var key = region[Float16](arena, s.key)
    var value = region[Float16](arena, s.value)
    var frames = region[Float16](arena, s.frames)
    _ple_projections[num_cores, mxfp6](
        key,
        value,
        emb,
        w_key,
        w_value,
        b_scratch,
        rows,
        embed,
        hidden,
        hc * hidden,
    )
    global_barrier[num_cores]()
    _ple_gate_phase[num_cores](
        out_hs,
        frames,
        key,
        hs,
        value,
        norm_key,
        norm_query,
        norm_conv,
        rows,
        hidden,
        hc,
    )
    global_barrier[num_cores]()
    _ple_conv_phase[num_cores](
        out_hs,
        next_window,
        hs,
        frames,
        window,
        conv_w,
        taps,
        next_rows,
        rows,
        batch,
        window_len,
        hidden,
        hc,
    )


def qwen4_exp_ple_gate_prefill_kernel[
    num_cores: Int, mxfp6: Bool
](
    out_hs: F16Ptr,
    next_window: F16Ptr,
    hs: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    window: F16Ptr,
    arena: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    arena_rows: Int,
    batch: Int,
    window_len: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
):
    """Prefill: any `rows`, HMX GEMM projections (`b_scratch` shared by the
    two fp16 GEMMs, hence the global barrier between them; unread for
    MXFP6)."""
    var s = PleGateScratch(arena_rows, hidden, hc)
    var key = region[Float16](arena, s.key)
    var value = region[Float16](arena, s.value)
    var frames = region[Float16](arena, s.frames)
    _ple_projections[num_cores, mxfp6](
        key,
        value,
        emb,
        w_key,
        w_value,
        b_scratch,
        rows,
        embed,
        hidden,
        hc * hidden,
    )
    global_barrier[num_cores]()
    _ple_gate_phase[num_cores](
        out_hs,
        frames,
        key,
        hs,
        value,
        norm_key,
        norm_query,
        norm_conv,
        rows,
        hidden,
        hc,
    )
    global_barrier[num_cores]()
    _ple_conv_phase[num_cores](
        out_hs,
        next_window,
        hs,
        frames,
        window,
        conv_w,
        taps,
        next_rows,
        rows,
        batch,
        window_len,
        hidden,
        hc,
    )


struct PleFusedScratch:
    """`PleGateScratch`'s regions at the same offsets, then the embedding
    `[T, E]` phase 0 of `qwen4_exp.ple_gate_fused` dequantizes (the separate
    op takes it as an input instead)."""

    var total: Int
    var emb: Int

    def __init__(out self, rows: Int, hidden: Int, hc: Int, embed: Int):
        self.emb = PleGateScratch(rows, hidden, hc).total
        self.total = self.emb + align_up(rows * embed * 2, SCRATCH_ALIGN)


@always_inline
def _row_id(ids: I32Ptr, i: Int, table_rows: Int) -> Int:
    """Row id `i` of the VTCM copy of the blob's little-endian int32 ids, the
    value `split_ple_inputs` assembles from its four bytes."""
    var row = Int(ids.unsafe_load(i))
    if row < 0 or row >= table_rows:
        return 0
    return row


@always_inline
def _ple_meta_bytes(rows: Int, n_seq: Int) -> Int:
    """VTCM of `_ple_step_meta`: offsets `[B + 1]`, cache lengths `[B]`,
    counts `[B]`, positions `[T]`, each region vector aligned."""
    return (
        _vtcm(4 * (n_seq + 1)) + 2 * _vtcm(4 * n_seq) + _vtcm(4 * max(rows, 1))
    )


@inline(.never)
def _ple_meta_issue(
    offsets: U32Ptr, cached: U32Ptr, meta_v: U8Ptr, n_seq: Int, tid: Int
) -> UInt32:
    """Copies the row offsets and the cache lengths into VTCM; the second
    copy is an ordering point and the only handle (its wait covers both)."""
    _ = DMAOps.submit_linear(
        UInt32(tid),
        offsets.unsafe_bitcast[UInt8](),
        UInt32(4 * (n_seq + 1)),
        meta_v,
        False,
        UInt32(0),
    )
    return DMAOps.submit_linear(
        UInt32(tid),
        cached.unsafe_bitcast[UInt8](),
        UInt32(4 * n_seq),
        meta_v.unsafe_offset(_vtcm(4 * (n_seq + 1))),
        True,
        UInt32(1),
    )


@inline(.never)
def _ple_step_meta(
    positions: I32Ptr,
    counts: I32Ptr,
    meta_v: U8Ptr,
    h_in: UInt32,
    rows: Int,
    n_seq: Int,
    tid: Int,
):
    """`qwen4_exp.py`'s `_ragged_query_metadata` for one device, in int32 as the
    graph computes it: row `i` belongs to the sequence counted by the ends at
    or before `i`."""
    var off_v = meta_v.unsafe_bitcast[UInt32]()
    var at = _vtcm(4 * (n_seq + 1))
    var cac_v = meta_v.unsafe_offset(at).unsafe_bitcast[UInt32]()
    at += _vtcm(4 * n_seq)
    var cnt_v = meta_v.unsafe_offset(at).unsafe_bitcast[Int32]()
    at += _vtcm(4 * n_seq)
    var pos_v = meta_v.unsafe_offset(at).unsafe_bitcast[Int32]()
    _ = DMAOps.wait(h_in)
    var seq = 0
    for i in range(rows):
        while seq < n_seq and Int(off_v.unsafe_load(seq + 1)) <= i:
            seq += 1
        var s = min(seq, n_seq - 1)
        pos_v.unsafe_store(
            i,
            Int32(i - (Int(off_v.unsafe_load(s)) - Int(cac_v.unsafe_load(s)))),
        )
    for b in range(n_seq):
        cnt_v.unsafe_store(
            b,
            Int32(
                Int(cac_v.unsafe_load(b))
                + Int(off_v.unsafe_load(b + 1))
                - Int(off_v.unsafe_load(b))
            ),
        )
    _syncht()
    _ = DMAOps.submit_linear(
        UInt32(tid),
        cnt_v.unsafe_bitcast[UInt8](),
        UInt32(4 * n_seq),
        counts.unsafe_bitcast[UInt8](),
        False,
        UInt32(0),
    )
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(tid),
            pos_v.unsafe_bitcast[UInt8](),
            4 * rows,
            positions.unsafe_bitcast[UInt8](),
            UInt32(1),
        )
    )


@inline(.never)
def _ple_gather_items[
    K: Int
](
    emb: F16Ptr,
    blob: U8Ptr,
    ids_v: U8Ptr,
    bufs: U8Ptr,
    lo: Int,
    hi: Int,
    heads: Int,
    table_rows: Int,
    tid: Int,
):
    """Items `[lo, hi)` (item `t * heads + head`) of phase 0: this worker's ids
    into VTCM in one copy, then per item the packed row by DMA (the next
    item's row in flight while one decodes), `_ple_decode_row`."""
    var n = hi - lo
    var row_bytes = ple_mxfp4_bytes_per_row(K)
    # `_ple_decode_row` loads whole HVX vectors past the row's code bytes.
    var buf_bytes = _vtcm(row_bytes + HVX_VECTOR_SIZE)
    var out_bytes = _vtcm(K * 2)
    var embed = heads * K
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(tid),
            blob.unsafe_offset(table_rows * row_bytes + 4 * lo),
            4 * n,
            ids_v,
            UInt32(1),
        )
    )
    var ids = ids_v.unsafe_bitcast[Int32]()
    var h_row = DMAOps.submit_linear(
        UInt32(tid),
        blob.unsafe_offset(_row_id(ids, 0, table_rows) * row_bytes),
        UInt32(row_bytes),
        bufs,
        True,
        UInt32(0),
    )
    var h_out0 = UInt32(0)
    var h_out1 = UInt32(0)
    for k in range(n):
        var row_v = bufs.unsafe_offset((k % 2) * buf_bytes)
        var out_v = bufs.unsafe_offset(
            2 * buf_bytes + (k % 2) * out_bytes
        ).unsafe_bitcast[Float16]()
        var h_cur = h_row
        if k + 1 < n:
            h_row = DMAOps.submit_linear(
                UInt32(tid),
                blob.unsafe_offset(_row_id(ids, k + 1, table_rows) * row_bytes),
                UInt32(row_bytes),
                bufs.unsafe_offset(((k + 1) % 2) * buf_bytes),
                True,
                UInt32(0),
            )
        _ = DMAOps.wait(h_cur)
        if k >= 2:
            # `out_v` still feeds the copy of item k - 2.
            _ = DMAOps.wait(h_out0 if k % 2 == 0 else h_out1)
        _ple_decode_row[K](out_v, row_v)
        var item = lo + k
        var last = k + 1 == n
        # A handle only where a wait follows: item k + 2 reuses this buffer,
        # or this is the ordered last copy.
        var h = DMAOps.submit_linear(
            UInt32(tid),
            out_v.unsafe_bitcast[UInt8](),
            UInt32(K * 2),
            emb.unsafe_offset(
                (item // heads) * embed + (item % heads) * K
            ).unsafe_bitcast[UInt8](),
            last or k + 2 < n,
            UInt32(1) if last else UInt32(0),
        )
        if k % 2 == 0:
            h_out0 = h
        else:
            h_out1 = h
    _ = DMAOps.wait(h_out0 if (n - 1) % 2 == 0 else h_out1)


@inline(.never)
def _ple_blob_phase[
    num_cores: Int, K: Int
](
    emb: F16Ptr,
    positions: I32Ptr,
    counts: I32Ptr,
    blob: U8Ptr,
    offsets: U32Ptr,
    cached: U32Ptr,
    rows: Int,
    heads: Int,
    table_rows: Int,
    n_seq: Int,
):
    """Phase 0 of `qwen4_exp.ple_gate_fused`: the graph ops that ran before
    `qwen4_exp.ple_gate` (`split_ple_inputs`, `mo.ple.gather.mxfp4`) and
    `_ragged_query_metadata`."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var w = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var total = rows * heads
    var per = ceildiv(total, workers)
    var lo = min(total, w * per)
    var hi = min(total, lo + per)
    var row_bytes = ple_mxfp4_bytes_per_row(K)
    var ids_bytes = _vtcm(4 * max(per, 1))
    var per_thread = (
        ids_bytes + 2 * _vtcm(row_bytes + HVX_VECTOR_SIZE) + 2 * _vtcm(K * 2)
    )
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var meta_v = vtcm.alloc(_ple_meta_bytes(rows, n_seq))
    var meta = w == workers - 1
    var h_meta = UInt32(0)
    if meta:
        h_meta = _ple_meta_issue(offsets, cached, meta_v, n_seq, tid)
    if lo < hi:
        _ple_gather_items[K](
            emb,
            blob,
            mine,
            mine.unsafe_offset(ids_bytes),
            lo,
            hi,
            heads,
            table_rows,
            tid,
        )
    if meta:
        _ple_step_meta(positions, counts, meta_v, h_meta, rows, n_seq, tid)


def qwen4_exp_ple_fused_kernel[
    num_cores: Int, mxfp6: Bool, K: Int
](
    out_hs: F16Ptr,
    next_window: F16Ptr,
    positions: I32Ptr,
    counts: I32Ptr,
    hs: F16Ptr,
    blob: U8Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    window: F16Ptr,
    offsets: U32Ptr,
    cached: U32Ptr,
    arena: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    arena_rows: Int,
    batch: Int,
    window_len: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
    heads: Int,
    table_rows: Int,
    n_seq: Int,
):
    """`qwen4_exp.ple_gate_fused`: phase 0 (`_ple_blob_phase`) then the three
    phases of `qwen4_exp_ple_gate_decode_kernel` / `_prefill_kernel` (the two
    have the same body; the projections pick GEMV or GEMM by `rows`)."""
    var s = PleFusedScratch(arena_rows, hidden, hc, embed)
    var emb = region[Float16](arena, s.emb)
    var g = PleGateScratch(arena_rows, hidden, hc)
    var key = region[Float16](arena, g.key)
    var value = region[Float16](arena, g.value)
    var frames = region[Float16](arena, g.frames)
    _ple_blob_phase[num_cores, K](
        emb,
        positions,
        counts,
        blob,
        offsets,
        cached,
        rows,
        heads,
        table_rows,
        n_seq,
    )
    global_barrier[num_cores]()
    _ple_projections[num_cores, mxfp6](
        key,
        value,
        emb,
        w_key,
        w_value,
        b_scratch,
        rows,
        embed,
        hidden,
        hc * hidden,
    )
    global_barrier[num_cores]()
    _ple_gate_phase[num_cores](
        out_hs,
        frames,
        key,
        hs,
        value,
        norm_key,
        norm_query,
        norm_conv,
        rows,
        hidden,
        hc,
    )
    global_barrier[num_cores]()
    _ple_conv_phase[num_cores](
        out_hs,
        next_window,
        hs,
        frames,
        window,
        conv_w,
        taps,
        next_rows,
        rows,
        batch,
        window_len,
        hidden,
        hc,
    )


@always_inline
def _h(t: Some[Tensor]) -> F16Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Float16]()
    )


@always_inline
def _u8(t: Some[Tensor]) -> U8Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[UInt8]()
    )


@always_inline
def _u32(t: Some[Tensor]) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[UInt32]()
    )


@always_inline
def _i32(t: Some[Tensor]) -> I32Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Int32]()
    )


@always_inline
def _ho(t: Some[Tensor]) -> F16Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Float16]()
    )


def _ple_gate_launch[
    mxfp6: Bool
](
    ctx: DeviceContext,
    out_hs: F16Ptr,
    next_window: F16Ptr,
    hs: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    window: F16Ptr,
    rows: Int,
    batch: Int,
    window_len: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
) raises:
    """The launcher's route: decode or prefill kernel on the row count."""
    var arena_rows = ple_arena_rows(rows)
    var arena = ctx.enqueue_create_buffer[DType.uint8](
        PleGateScratch(arena_rows, hidden, hc).total
    )
    var arena_ptr = arena.unsafe_ptr().as_unsafe_any_origin()
    if rows <= PLE_DECODE_MAX_ROWS:
        # Scratch only when a projection runs on the HMX backend (past the
        # GEMV band), sized for its 32-row tile: M pads to 32.
        var b_bytes = 1
        comptime if not mxfp6:
            if not (
                _proj_is_gemv[mxfp6](rows, embed, hc * hidden)
                and _proj_is_gemv[mxfp6](rows, embed, hidden)
            ):
                b_bytes = max(
                    max_b_scratch_bytes(32, embed, hc * hidden),
                    max_b_scratch_bytes(32, embed, hidden),
                )
        var b_scratch = ctx.enqueue_create_buffer[DType.uint8](b_bytes)
        comptime kernel = qwen4_exp_ple_gate_decode_kernel[_PLE_CORES, mxfp6]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_PLE_CORES),
            compiled,
            out_hs,
            next_window,
            hs,
            emb,
            w_key,
            w_value,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            taps,
            next_rows,
            window,
            arena_ptr,
            b_scratch.unsafe_ptr().as_unsafe_any_origin(),
            rows,
            arena_rows,
            batch,
            window_len,
            embed,
            hidden,
            hc,
        )
        _ = b_scratch^
    else:
        var b_bytes = 1
        comptime if not mxfp6:
            b_bytes = max(
                max_b_scratch_bytes(arena_rows, embed, hc * hidden),
                max_b_scratch_bytes(arena_rows, embed, hidden),
            )
        var b_scratch = ctx.enqueue_create_buffer[DType.uint8](b_bytes)
        comptime kernel = qwen4_exp_ple_gate_prefill_kernel[_PLE_CORES, mxfp6]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_PLE_CORES),
            compiled,
            out_hs,
            next_window,
            hs,
            emb,
            w_key,
            w_value,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            taps,
            next_rows,
            window,
            arena_ptr,
            b_scratch.unsafe_ptr().as_unsafe_any_origin(),
            rows,
            arena_rows,
            batch,
            window_len,
            embed,
            hidden,
            hc,
        )
        _ = b_scratch^
    _ = arena^


def _check_ple_gate(
    name: StaticString,
    rows: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
    hs: Tuple[Int, Int],
    norms: Tuple[Int, Int, Int],
    conv_w: Tuple[Int, Int, Int],
    taps: Tuple[Int, Int],
    next_rows: Tuple[Int, Int],
    window: Tuple[Int, Int, Int],
    out_hs: Tuple[Int, Int],
    next_window: Tuple[Int, Int, Int],
) raises:
    """Raises unless the shapes are one PLE gate's (weights checked by the
    caller, which knows their format)."""
    var width = hc * hidden
    if rows < 1 or hc < 1:
        raise Error(name, ": needs at least one row and one stream")
    if hidden % _VEC_W != 0 or embed % _VEC_W != 0:
        raise Error(name, ": hidden and embed must be multiples of ", _VEC_W)
    if hs[0] != rows or hs[1] != width:
        raise Error(name, ": hs must be [T, hc * hidden]")
    if norms[0] != width or norms[1] != width or norms[2] != width:
        raise Error(name, ": the three norm weights must be [hc * hidden]")
    if conv_w[0] != width or conv_w[1] != 1 or conv_w[2] != PLE_CONV_K:
        raise Error(
            name, ": conv weight must be [hc * hidden, 1, ", PLE_CONV_K, "]"
        )
    if taps[0] != PLE_CONV_K or taps[1] != rows:
        raise Error(name, ": conv_taps must be [", PLE_CONV_K, ", T]")
    var batch = next_rows[0]
    if batch < 1 or batch > rows:
        raise Error(name, ": the batch must hold 1 to T requests")
    if window[0] != batch or window[1] != next_rows[1] or window[2] != width:
        raise Error(name, ": conv_window must be [B, W, hc * hidden]")
    if out_hs[0] != rows or out_hs[1] != width:
        raise Error(name, ": out_hs must be [T, hc * hidden]")
    if (
        next_window[0] != window[0]
        or next_window[1] != window[1]
        or next_window[2] != width
    ):
        raise Error(name, ": next_window must match conv_window")


@extensibility.register("qwen4_exp.ple_gate", DRAGONFLY)
struct Qwen4ExpPleGate:
    """One device's PLE gate after the embedding allgather. Outputs: `out_hs [T,
    C*H] = hs + injection` and `next_window [B, W, C*H]`."""

    @staticmethod
    def execute(
        out_hs: Some[Output & Tensor],
        next_window: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        emb: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        conv_w: Some[Input & Tensor],
        conv_taps: Some[Input & Tensor],
        next_window_rows: Some[Input & Tensor],
        conv_window: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_gate"
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(next_window), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(emb), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert conforms_to(type_of(conv_w), TileTensorable)
        comptime assert conforms_to(type_of(conv_taps), TileTensorable)
        comptime assert conforms_to(type_of(next_window_rows), TileTensorable)
        comptime assert conforms_to(type_of(conv_window), TileTensorable)
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(next_window).dtype == DType.float16
        comptime assert type_of(next_window).rank == 3
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(emb).dtype == DType.float16
        comptime assert type_of(emb).rank == 2
        comptime assert type_of(w_key).dtype == DType.float16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.float16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime assert type_of(conv_w).dtype == DType.float16
        comptime assert type_of(conv_w).rank == 3
        comptime assert type_of(conv_taps).dtype == DType.int32
        comptime assert type_of(conv_taps).rank == 2
        comptime assert type_of(next_window_rows).dtype == DType.int32
        comptime assert type_of(next_window_rows).rank == 2
        comptime assert type_of(conv_window).dtype == DType.float16
        comptime assert type_of(conv_window).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var embed = Int(emb.shape()[1].value())
        var hidden = Int(w_value.shape()[0].value())
        var width = Int(hs.shape()[1].value())
        if hidden < 1 or width % hidden != 0:
            raise Error(name, ": hs width must be a multiple of hidden")
        var hc = width // hidden
        if Int(emb.shape()[0].value()) != rows:
            raise Error(name, ": emb must be [T, E]")
        if (
            Int(w_key.shape()[0].value()) != width
            or Int(w_key.shape()[1].value()) != embed
        ):
            raise Error(name, ": W_key must be [hc * hidden, E]")
        if Int(w_value.shape()[1].value()) != embed:
            raise Error(name, ": W_value must be [hidden, E]")
        _check_ple_gate(
            name,
            rows,
            embed,
            hidden,
            hc,
            (Int(hs.shape()[0].value()), Int(hs.shape()[1].value())),
            (
                Int(norm_key.shape()[0].value()),
                Int(norm_query.shape()[0].value()),
                Int(norm_conv.shape()[0].value()),
            ),
            (
                Int(conv_w.shape()[0].value()),
                Int(conv_w.shape()[1].value()),
                Int(conv_w.shape()[2].value()),
            ),
            (
                Int(conv_taps.shape()[0].value()),
                Int(conv_taps.shape()[1].value()),
            ),
            (
                Int(next_window_rows.shape()[0].value()),
                Int(next_window_rows.shape()[1].value()),
            ),
            (
                Int(conv_window.shape()[0].value()),
                Int(conv_window.shape()[1].value()),
                Int(conv_window.shape()[2].value()),
            ),
            (Int(out_hs.shape()[0].value()), Int(out_hs.shape()[1].value())),
            (
                Int(next_window.shape()[0].value()),
                Int(next_window.shape()[1].value()),
                Int(next_window.shape()[2].value()),
            ),
        )
        _ple_gate_launch[False](
            ctx,
            _ho(out_hs),
            _ho(next_window),
            _h(hs),
            _h(emb),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            _h(conv_w),
            _i32(conv_taps),
            _i32(next_window_rows),
            _h(conv_window),
            rows,
            Int(next_window_rows.shape()[0].value()),
            Int(next_window_rows.shape()[1].value()),
            embed,
            hidden,
            hc,
        )


def _check_mxfp6_grid(
    name: StaticString,
    what: StaticString,
    grid: Tuple[Int, Int],
    N: Int,
    K: Int,
) raises:
    """Raises unless `grid` is the MXFP6 fixed grid of an `[N, K]` weight,
    as `qwen4_exp.hc_read_mxfp6` checks its grids."""
    var grid_rows = ceildiv(N, MXFP6_BLOCK_SIZE)
    var grid_cols = (
        ceildiv(K, _MXFP6_CHUNK_K) * Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2
    )
    if grid[0] != grid_rows or grid[1] != grid_cols:
        raise Error(
            name,
            ": ",
            what,
            " must be the MXFP6 grid [",
            grid_rows,
            ", ",
            grid_cols,
            "] of [",
            N,
            ", ",
            K,
            "]",
        )


@extensibility.register("qwen4_exp.ple_gate_mxfp6", DRAGONFLY)
struct Qwen4ExpPleGateMxfp6:
    """`qwen4_exp.ple_gate` with `w_key` and `w_value` as MXFP6 fixed grids
    (`uint16`, `matmul.mxfp6`'s operand). The grids do not determine the
    value projection's width, so `hidden` is an op parameter."""

    @staticmethod
    def execute[
        hidden: Int,
    ](
        out_hs: Some[Output & Tensor],
        next_window: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        emb: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        conv_w: Some[Input & Tensor],
        conv_taps: Some[Input & Tensor],
        next_window_rows: Some[Input & Tensor],
        conv_window: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_gate_mxfp6"
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(next_window), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(emb), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert conforms_to(type_of(conv_w), TileTensorable)
        comptime assert conforms_to(type_of(conv_taps), TileTensorable)
        comptime assert conforms_to(type_of(next_window_rows), TileTensorable)
        comptime assert conforms_to(type_of(conv_window), TileTensorable)
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(next_window).dtype == DType.float16
        comptime assert type_of(next_window).rank == 3
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(emb).dtype == DType.float16
        comptime assert type_of(emb).rank == 2
        comptime assert type_of(w_key).dtype == DType.uint16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.uint16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime assert type_of(conv_w).dtype == DType.float16
        comptime assert type_of(conv_w).rank == 3
        comptime assert type_of(conv_taps).dtype == DType.int32
        comptime assert type_of(conv_taps).rank == 2
        comptime assert type_of(next_window_rows).dtype == DType.int32
        comptime assert type_of(next_window_rows).rank == 2
        comptime assert type_of(conv_window).dtype == DType.float16
        comptime assert type_of(conv_window).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var embed = Int(emb.shape()[1].value())
        var width = Int(hs.shape()[1].value())
        if hidden < 1 or width % hidden != 0:
            raise Error(name, ": hs width must be a multiple of hidden")
        var hc = width // hidden
        if Int(emb.shape()[0].value()) != rows:
            raise Error(name, ": emb must be [T, E]")
        _check_mxfp6_grid(
            name,
            "W_key",
            (Int(w_key.shape()[0].value()), Int(w_key.shape()[1].value())),
            width,
            embed,
        )
        _check_mxfp6_grid(
            name,
            "W_value",
            (Int(w_value.shape()[0].value()), Int(w_value.shape()[1].value())),
            hidden,
            embed,
        )
        _check_ple_gate(
            name,
            rows,
            embed,
            hidden,
            hc,
            (Int(hs.shape()[0].value()), Int(hs.shape()[1].value())),
            (
                Int(norm_key.shape()[0].value()),
                Int(norm_query.shape()[0].value()),
                Int(norm_conv.shape()[0].value()),
            ),
            (
                Int(conv_w.shape()[0].value()),
                Int(conv_w.shape()[1].value()),
                Int(conv_w.shape()[2].value()),
            ),
            (
                Int(conv_taps.shape()[0].value()),
                Int(conv_taps.shape()[1].value()),
            ),
            (
                Int(next_window_rows.shape()[0].value()),
                Int(next_window_rows.shape()[1].value()),
            ),
            (
                Int(conv_window.shape()[0].value()),
                Int(conv_window.shape()[1].value()),
                Int(conv_window.shape()[2].value()),
            ),
            (Int(out_hs.shape()[0].value()), Int(out_hs.shape()[1].value())),
            (
                Int(next_window.shape()[0].value()),
                Int(next_window.shape()[1].value()),
                Int(next_window.shape()[2].value()),
            ),
        )
        _ple_gate_launch[True](
            ctx,
            _ho(out_hs),
            _ho(next_window),
            _h(hs),
            _h(emb),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            _h(conv_w),
            _i32(conv_taps),
            _i32(next_window_rows),
            _h(conv_window),
            rows,
            Int(next_window_rows.shape()[0].value()),
            Int(next_window_rows.shape()[1].value()),
            embed,
            hidden,
            hc,
        )


def _ple_fused_launch[
    mxfp6: Bool, K: Int
](
    ctx: DeviceContext,
    out_hs: F16Ptr,
    next_window: F16Ptr,
    positions: I32Ptr,
    counts: I32Ptr,
    hs: F16Ptr,
    blob: U8Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    conv_w: F16Ptr,
    taps: I32Ptr,
    next_rows: I32Ptr,
    window: F16Ptr,
    offsets: U32Ptr,
    cached: U32Ptr,
    rows: Int,
    batch: Int,
    window_len: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
    heads: Int,
    table_rows: Int,
    n_seq: Int,
) raises:
    """One launch of `qwen4_exp_ple_fused_kernel`, the scratch sized as
    `_ple_gate_launch` sizes it for the same row count, plus the embedding."""
    var arena_rows = ple_arena_rows(rows)
    var arena = ctx.enqueue_create_buffer[DType.uint8](
        PleFusedScratch(arena_rows, hidden, hc, embed).total
    )
    var b_bytes = 1
    comptime if not mxfp6:
        if rows <= PLE_DECODE_MAX_ROWS:
            if not (
                _proj_is_gemv[mxfp6](rows, embed, hc * hidden)
                and _proj_is_gemv[mxfp6](rows, embed, hidden)
            ):
                b_bytes = max(
                    max_b_scratch_bytes(32, embed, hc * hidden),
                    max_b_scratch_bytes(32, embed, hidden),
                )
        else:
            b_bytes = max(
                max_b_scratch_bytes(arena_rows, embed, hc * hidden),
                max_b_scratch_bytes(arena_rows, embed, hidden),
            )
    var b_scratch = ctx.enqueue_create_buffer[DType.uint8](b_bytes)
    comptime kernel = qwen4_exp_ple_fused_kernel[_PLE_CORES, mxfp6, K]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=_PLE_CORES),
        compiled,
        out_hs,
        next_window,
        positions,
        counts,
        hs,
        blob,
        w_key,
        w_value,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
        taps,
        next_rows,
        window,
        offsets,
        cached,
        arena.unsafe_ptr().as_unsafe_any_origin(),
        b_scratch.unsafe_ptr().as_unsafe_any_origin(),
        rows,
        arena_rows,
        batch,
        window_len,
        embed,
        hidden,
        hc,
        heads,
        table_rows,
        n_seq,
    )
    _ = b_scratch^
    _ = arena^


def _ple_fused_table_rows(
    name: StaticString,
    blob: Tuple[Int, Int],
    rows: Int,
    K: Int,
    heads: Int,
    id_columns: Int,
) raises -> Int:
    """Rows of the packed table at the front of a `pack_ple_inputs` blob:
    the blob minus `rows * ple_id_rows_per_token(id_columns, row_bytes)` id
    rows. Raises unless the blob is one for `heads` heads of width `K`."""
    var row_bytes = ple_mxfp4_bytes_per_row(K)
    if K < PLE_MXFP4_BLOCK or K % PLE_MXFP4_BLOCK != 0:
        raise Error(name, ": K must be a multiple of the MXFP4 block")
    if blob[1] != row_bytes:
        raise Error(name, ": blob rows must be ", row_bytes, " bytes for K=", K)
    if id_columns < heads:
        raise Error(name, ": id_columns must cover the heads")
    var id_rows = rows * ceildiv(id_columns * 4, row_bytes)
    if blob[0] <= id_rows:
        raise Error(name, ": the blob holds no table rows")
    return blob[0] - id_rows


def _check_ple_fused_meta(
    name: StaticString,
    rows: Int,
    positions: Int,
    counts: Int,
    offsets: Int,
    cached: Int,
) raises:
    if positions != rows:
        raise Error(name, ": query_positions must be [T]")
    if offsets < 2 or counts != offsets - 1 or cached != offsets - 1:
        raise Error(
            name,
            ": key_counts and cache_lengths must be [B], row offsets [B + 1]",
        )


@extensibility.register("qwen4_exp.ple_gate_fused", DRAGONFLY)
struct Qwen4ExpPleGateFused:
    """`qwen4_exp.ple_gate` with the graph ops around it in the same launch
    (F6): the embedding from the packed PLE blob (`split_ple_inputs` +
    `mo.ple.gather.mxfp4`, every hash head: `K` the head width."""

    @staticmethod
    def execute[
        K: Int,
        heads: Int,
        id_columns: Int,
    ](
        next_window: Some[Output & Tensor],
        positions: Some[Output & Tensor],
        counts: Some[Output & Tensor],
        out_hs: Some[MutableInput & Tensor],
        hs: Some[Input & Tensor],
        blob: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        conv_w: Some[Input & Tensor],
        conv_taps: Some[Input & Tensor],
        next_window_rows: Some[Input & Tensor],
        conv_window: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_gate_fused"
        comptime assert conforms_to(type_of(next_window), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(counts), TileTensorable)
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(blob), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert conforms_to(type_of(conv_w), TileTensorable)
        comptime assert conforms_to(type_of(conv_taps), TileTensorable)
        comptime assert conforms_to(type_of(next_window_rows), TileTensorable)
        comptime assert conforms_to(type_of(conv_window), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(next_window).dtype == DType.float16
        comptime assert type_of(next_window).rank == 3
        comptime assert type_of(positions).dtype == DType.int32
        comptime assert type_of(positions).rank == 1
        comptime assert type_of(counts).dtype == DType.int32
        comptime assert type_of(counts).rank == 1
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(blob).dtype == DType.uint8
        comptime assert type_of(blob).rank == 2
        comptime assert type_of(w_key).dtype == DType.float16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.float16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime assert type_of(conv_w).dtype == DType.float16
        comptime assert type_of(conv_w).rank == 3
        comptime assert type_of(conv_taps).dtype == DType.int32
        comptime assert type_of(conv_taps).rank == 2
        comptime assert type_of(next_window_rows).dtype == DType.int32
        comptime assert type_of(next_window_rows).rank == 2
        comptime assert type_of(conv_window).dtype == DType.float16
        comptime assert type_of(conv_window).rank == 3
        comptime assert type_of(row_offsets).dtype == DType.uint32
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(cache_lengths).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var embed = heads * K
        var hidden = Int(w_value.shape()[0].value())
        var width = Int(hs.shape()[1].value())
        if hidden < 1 or width % hidden != 0:
            raise Error(name, ": hs width must be a multiple of hidden")
        var hc = width // hidden
        if (
            Int(w_key.shape()[0].value()) != width
            or Int(w_key.shape()[1].value()) != embed
        ):
            raise Error(name, ": W_key must be [hc * hidden, heads * K]")
        if Int(w_value.shape()[1].value()) != embed:
            raise Error(name, ": W_value must be [hidden, heads * K]")
        var table_rows = _ple_fused_table_rows(
            name,
            (Int(blob.shape()[0].value()), Int(blob.shape()[1].value())),
            rows,
            K,
            heads,
            id_columns,
        )
        _check_ple_fused_meta(
            name,
            rows,
            Int(positions.shape()[0].value()),
            Int(counts.shape()[0].value()),
            Int(row_offsets.shape()[0].value()),
            Int(cache_lengths.shape()[0].value()),
        )
        _check_ple_gate(
            name,
            rows,
            embed,
            hidden,
            hc,
            (Int(hs.shape()[0].value()), Int(hs.shape()[1].value())),
            (
                Int(norm_key.shape()[0].value()),
                Int(norm_query.shape()[0].value()),
                Int(norm_conv.shape()[0].value()),
            ),
            (
                Int(conv_w.shape()[0].value()),
                Int(conv_w.shape()[1].value()),
                Int(conv_w.shape()[2].value()),
            ),
            (
                Int(conv_taps.shape()[0].value()),
                Int(conv_taps.shape()[1].value()),
            ),
            (
                Int(next_window_rows.shape()[0].value()),
                Int(next_window_rows.shape()[1].value()),
            ),
            (
                Int(conv_window.shape()[0].value()),
                Int(conv_window.shape()[1].value()),
                Int(conv_window.shape()[2].value()),
            ),
            (Int(out_hs.shape()[0].value()), Int(out_hs.shape()[1].value())),
            (
                Int(next_window.shape()[0].value()),
                Int(next_window.shape()[1].value()),
                Int(next_window.shape()[2].value()),
            ),
        )
        _ple_fused_launch[False, K](
            ctx,
            _h(out_hs),
            _ho(next_window),
            _i32(positions),
            _i32(counts),
            _h(hs),
            _u8(blob),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            _h(conv_w),
            _i32(conv_taps),
            _i32(next_window_rows),
            _h(conv_window),
            _u32(row_offsets),
            _u32(cache_lengths),
            rows,
            Int(next_window_rows.shape()[0].value()),
            Int(next_window_rows.shape()[1].value()),
            embed,
            hidden,
            hc,
            heads,
            table_rows,
            Int(cache_lengths.shape()[0].value()),
        )


@extensibility.register("qwen4_exp.ple_gate_fused_mxfp6", DRAGONFLY)
struct Qwen4ExpPleGateFusedMxfp6:
    """`qwen4_exp.ple_gate_fused` with `w_key` and `w_value` as MXFP6 fixed
    grids (`uint16`), as `qwen4_exp.ple_gate_mxfp6` is to
    `qwen4_exp.ple_gate`; `hidden` is an op parameter."""

    @staticmethod
    def execute[
        K: Int,
        heads: Int,
        id_columns: Int,
        hidden: Int,
    ](
        next_window: Some[Output & Tensor],
        positions: Some[Output & Tensor],
        counts: Some[Output & Tensor],
        out_hs: Some[MutableInput & Tensor],
        hs: Some[Input & Tensor],
        blob: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        conv_w: Some[Input & Tensor],
        conv_taps: Some[Input & Tensor],
        next_window_rows: Some[Input & Tensor],
        conv_window: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_gate_fused_mxfp6"
        comptime assert conforms_to(type_of(next_window), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(counts), TileTensorable)
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(blob), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert conforms_to(type_of(conv_w), TileTensorable)
        comptime assert conforms_to(type_of(conv_taps), TileTensorable)
        comptime assert conforms_to(type_of(next_window_rows), TileTensorable)
        comptime assert conforms_to(type_of(conv_window), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(next_window).dtype == DType.float16
        comptime assert type_of(next_window).rank == 3
        comptime assert type_of(positions).dtype == DType.int32
        comptime assert type_of(positions).rank == 1
        comptime assert type_of(counts).dtype == DType.int32
        comptime assert type_of(counts).rank == 1
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(blob).dtype == DType.uint8
        comptime assert type_of(blob).rank == 2
        comptime assert type_of(w_key).dtype == DType.uint16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.uint16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime assert type_of(conv_w).dtype == DType.float16
        comptime assert type_of(conv_w).rank == 3
        comptime assert type_of(conv_taps).dtype == DType.int32
        comptime assert type_of(conv_taps).rank == 2
        comptime assert type_of(next_window_rows).dtype == DType.int32
        comptime assert type_of(next_window_rows).rank == 2
        comptime assert type_of(conv_window).dtype == DType.float16
        comptime assert type_of(conv_window).rank == 3
        comptime assert type_of(row_offsets).dtype == DType.uint32
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(cache_lengths).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var embed = heads * K
        var width = Int(hs.shape()[1].value())
        if hidden < 1 or width % hidden != 0:
            raise Error(name, ": hs width must be a multiple of hidden")
        var hc = width // hidden
        _check_mxfp6_grid(
            name,
            "W_key",
            (Int(w_key.shape()[0].value()), Int(w_key.shape()[1].value())),
            width,
            embed,
        )
        _check_mxfp6_grid(
            name,
            "W_value",
            (Int(w_value.shape()[0].value()), Int(w_value.shape()[1].value())),
            hidden,
            embed,
        )
        var table_rows = _ple_fused_table_rows(
            name,
            (Int(blob.shape()[0].value()), Int(blob.shape()[1].value())),
            rows,
            K,
            heads,
            id_columns,
        )
        _check_ple_fused_meta(
            name,
            rows,
            Int(positions.shape()[0].value()),
            Int(counts.shape()[0].value()),
            Int(row_offsets.shape()[0].value()),
            Int(cache_lengths.shape()[0].value()),
        )
        _check_ple_gate(
            name,
            rows,
            embed,
            hidden,
            hc,
            (Int(hs.shape()[0].value()), Int(hs.shape()[1].value())),
            (
                Int(norm_key.shape()[0].value()),
                Int(norm_query.shape()[0].value()),
                Int(norm_conv.shape()[0].value()),
            ),
            (
                Int(conv_w.shape()[0].value()),
                Int(conv_w.shape()[1].value()),
                Int(conv_w.shape()[2].value()),
            ),
            (
                Int(conv_taps.shape()[0].value()),
                Int(conv_taps.shape()[1].value()),
            ),
            (
                Int(next_window_rows.shape()[0].value()),
                Int(next_window_rows.shape()[1].value()),
            ),
            (
                Int(conv_window.shape()[0].value()),
                Int(conv_window.shape()[1].value()),
                Int(conv_window.shape()[2].value()),
            ),
            (Int(out_hs.shape()[0].value()), Int(out_hs.shape()[1].value())),
            (
                Int(next_window.shape()[0].value()),
                Int(next_window.shape()[1].value()),
                Int(next_window.shape()[2].value()),
            ),
        )
        _ple_fused_launch[True, K](
            ctx,
            _h(out_hs),
            _ho(next_window),
            _i32(positions),
            _i32(counts),
            _h(hs),
            _u8(blob),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            _h(conv_w),
            _i32(conv_taps),
            _i32(next_window_rows),
            _h(conv_window),
            _u32(row_offsets),
            _u32(cache_lengths),
            rows,
            Int(next_window_rows.shape()[0].value()),
            Int(next_window_rows.shape()[1].value()),
            embed,
            hidden,
            hc,
            heads,
            table_rows,
            Int(cache_lengths.shape()[0].value()),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _ple_probe_kernel[
    hidden: Int
](
    gate_w1: F16Ptr,
    silu_w64: F16Ptr,
    div_w1: F16Ptr,
    gate_w64: F16Ptr,
    x: F16Ptr,
    n: Int,
):
    """Core 0's HVX threads run the gate's unary helpers over `x`, 64 values
    per step: the scalar and the 64-lane gate chain, the 64-lane SiLU of the
    conv and the scalar `/ fp16(sqrt(H))` (the shapes the op itself calls)."""
    if Int(npu_core_idx()) != 0:
        return
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var root_h = _ple_root_h(hidden)
    for i in range(tid * _VEC_W, n, NUM_COMPUTE_THREADS * _VEC_W):
        var v = x.unsafe_load[width=_VEC_W](i)
        silu_w64.unsafe_store[width=_VEC_W](i, silu[DType.float16, _VEC_W](v))
        gate_w64.unsafe_store[width=_VEC_W](i, _ple_gate_scale[_VEC_W](v))
        for l in range(_VEC_W):
            var g = x.unsafe_load(i + l)
            gate_w1.unsafe_store(
                i + l, _ple_gate_scale[1](SIMD[DType.float16, 1](g))[0]
            )
            div_w1.unsafe_store(i + l, g / root_h)
    _syncht()


@extensibility.register("qwen4_exp.ple_probe", DRAGONFLY)
struct Qwen4ExpPleProbe:
    """Single-device probe of the gate's unary arithmetic, for
    `test_ple_probe.py`: over a fp16 `x [N]` (N a multiple of 64) the outputs
    are `gate_w1` and `gate_w64`."""

    @staticmethod
    def execute[
        hidden: Int,
    ](
        gate_w1: Some[Output & Tensor],
        silu_w64: Some[Output & Tensor],
        div_w1: Some[Output & Tensor],
        gate_w64: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_probe"
        comptime assert conforms_to(type_of(gate_w1), TileTensorable)
        comptime assert conforms_to(type_of(silu_w64), TileTensorable)
        comptime assert conforms_to(type_of(div_w1), TileTensorable)
        comptime assert conforms_to(type_of(gate_w64), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert type_of(gate_w1).dtype == DType.float16
        comptime assert type_of(gate_w1).rank == 1
        comptime assert type_of(silu_w64).dtype == DType.float16
        comptime assert type_of(silu_w64).rank == 1
        comptime assert type_of(div_w1).dtype == DType.float16
        comptime assert type_of(div_w1).rank == 1
        comptime assert type_of(gate_w64).dtype == DType.float16
        comptime assert type_of(gate_w64).rank == 1
        comptime assert type_of(x).dtype == DType.float16
        comptime assert type_of(x).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var n = Int(x.shape()[0].value())
        if n % _VEC_W != 0:
            raise Error(name, ": N must be a multiple of ", _VEC_W)
        comptime kernel = _ple_probe_kernel[hidden]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            compiled,
            _ho(gate_w1),
            _ho(silu_w64),
            _ho(div_w1),
            _ho(gate_w64),
            _h(x),
            n,
        )


def _ple_stage_probe_kernel[
    num_cores: Int, mxfp6: Bool
](
    key_out: F16Ptr,
    value_out: F16Ptr,
    gated_out: F16Ptr,
    frames_out: F16Ptr,
    hs: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
):
    """The decode kernel's first two phases with every stage's result left in
    an output: the raw key and value projections, `gated` and `frames`."""
    _ple_projections[num_cores, mxfp6](
        key_out,
        value_out,
        emb,
        w_key,
        w_value,
        b_scratch,
        rows,
        embed,
        hidden,
        hc * hidden,
    )
    global_barrier[num_cores]()
    _ple_gate_phase[num_cores](
        gated_out,
        frames_out,
        key_out,
        hs,
        value_out,
        norm_key,
        norm_query,
        norm_conv,
        rows,
        hidden,
        hc,
    )


def _ple_stage_probe_launch[
    mxfp6: Bool
](
    ctx: DeviceContext,
    key_out: F16Ptr,
    value_out: F16Ptr,
    gated_out: F16Ptr,
    frames_out: F16Ptr,
    hs: F16Ptr,
    emb: F16Ptr,
    w_key: U8Ptr,
    w_value: U8Ptr,
    norm_key: F16Ptr,
    norm_query: F16Ptr,
    norm_conv: F16Ptr,
    rows: Int,
    embed: Int,
    hidden: Int,
    hc: Int,
) raises:
    if rows > PLE_DECODE_MAX_ROWS:
        raise Error(
            "qwen4_exp.ple_stage_probe: at most ", PLE_DECODE_MAX_ROWS, " rows"
        )
    var b_bytes = 1
    comptime if not mxfp6:
        if not (
            _proj_is_gemv[mxfp6](rows, embed, hc * hidden)
            and _proj_is_gemv[mxfp6](rows, embed, hidden)
        ):
            b_bytes = max(
                max_b_scratch_bytes(32, embed, hc * hidden),
                max_b_scratch_bytes(32, embed, hidden),
            )
    var b_scratch = ctx.enqueue_create_buffer[DType.uint8](b_bytes)
    comptime kernel = _ple_stage_probe_kernel[_PLE_CORES, mxfp6]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=_PLE_CORES),
        compiled,
        key_out,
        value_out,
        gated_out,
        frames_out,
        hs,
        emb,
        w_key,
        w_value,
        norm_key,
        norm_query,
        norm_conv,
        b_scratch.unsafe_ptr().as_unsafe_any_origin(),
        rows,
        embed,
        hidden,
        hc,
    )
    _ = b_scratch^


@extensibility.register("qwen4_exp.ple_stage_probe", DRAGONFLY)
struct Qwen4ExpPleStageProbe:
    """Test probe: the gate's projections, norms, gate and `gated` / `frames`
    with each stage written out, so a mismatch against the graph is pinned to
    one stage."""

    @staticmethod
    def execute(
        key_out: Some[Output & Tensor],
        value_out: Some[Output & Tensor],
        gated_out: Some[Output & Tensor],
        frames_out: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        emb: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(key_out), TileTensorable)
        comptime assert conforms_to(type_of(value_out), TileTensorable)
        comptime assert conforms_to(type_of(gated_out), TileTensorable)
        comptime assert conforms_to(type_of(frames_out), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(emb), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert type_of(key_out).dtype == DType.float16
        comptime assert type_of(key_out).rank == 2
        comptime assert type_of(value_out).dtype == DType.float16
        comptime assert type_of(value_out).rank == 2
        comptime assert type_of(gated_out).dtype == DType.float16
        comptime assert type_of(gated_out).rank == 2
        comptime assert type_of(frames_out).dtype == DType.float16
        comptime assert type_of(frames_out).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(emb).dtype == DType.float16
        comptime assert type_of(emb).rank == 2
        comptime assert type_of(w_key).dtype == DType.float16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.float16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "qwen4_exp.ple_stage_probe: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var hidden = Int(w_value.shape()[0].value())
        _ple_stage_probe_launch[False](
            ctx,
            _ho(key_out),
            _ho(value_out),
            _ho(gated_out),
            _ho(frames_out),
            _h(hs),
            _h(emb),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            Int(hs.shape()[0].value()),
            Int(emb.shape()[1].value()),
            hidden,
            Int(hs.shape()[1].value()) // hidden,
        )


@extensibility.register("qwen4_exp.ple_stage_probe_mxfp6", DRAGONFLY)
struct Qwen4ExpPleStageProbeMxfp6:
    """`qwen4_exp.ple_stage_probe` with MXFP6 grids for `w_key` / `w_value`;
    `hidden` is an op parameter as in `qwen4_exp.ple_gate_mxfp6`."""

    @staticmethod
    def execute[
        hidden: Int,
    ](
        key_out: Some[Output & Tensor],
        value_out: Some[Output & Tensor],
        gated_out: Some[Output & Tensor],
        frames_out: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        emb: Some[Input & Tensor],
        w_key: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        norm_key: Some[Input & Tensor],
        norm_query: Some[Input & Tensor],
        norm_conv: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(key_out), TileTensorable)
        comptime assert conforms_to(type_of(value_out), TileTensorable)
        comptime assert conforms_to(type_of(gated_out), TileTensorable)
        comptime assert conforms_to(type_of(frames_out), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(emb), TileTensorable)
        comptime assert conforms_to(type_of(w_key), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(norm_key), TileTensorable)
        comptime assert conforms_to(type_of(norm_query), TileTensorable)
        comptime assert conforms_to(type_of(norm_conv), TileTensorable)
        comptime assert type_of(key_out).dtype == DType.float16
        comptime assert type_of(key_out).rank == 2
        comptime assert type_of(value_out).dtype == DType.float16
        comptime assert type_of(value_out).rank == 2
        comptime assert type_of(gated_out).dtype == DType.float16
        comptime assert type_of(gated_out).rank == 2
        comptime assert type_of(frames_out).dtype == DType.float16
        comptime assert type_of(frames_out).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(emb).dtype == DType.float16
        comptime assert type_of(emb).rank == 2
        comptime assert type_of(w_key).dtype == DType.uint16
        comptime assert type_of(w_key).rank == 2
        comptime assert type_of(w_value).dtype == DType.uint16
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(norm_key).dtype == DType.float16
        comptime assert type_of(norm_key).rank == 1
        comptime assert type_of(norm_query).dtype == DType.float16
        comptime assert type_of(norm_query).rank == 1
        comptime assert type_of(norm_conv).dtype == DType.float16
        comptime assert type_of(norm_conv).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "qwen4_exp.ple_stage_probe_mxfp6: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ple_stage_probe_launch[True](
            ctx,
            _ho(key_out),
            _ho(value_out),
            _ho(gated_out),
            _ho(frames_out),
            _h(hs),
            _h(emb),
            _u8(w_key),
            _u8(w_value),
            _h(norm_key),
            _h(norm_query),
            _h(norm_conv),
            Int(hs.shape()[0].value()),
            Int(emb.shape()[1].value()),
            hidden,
            Int(hs.shape()[1].value()) // hidden,
        )
