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
"""`hyper_connection.glm53.mhc.mapping` and `hyper_connection.glm53.mhc.write_back`: one mHC site.

Target: AI100 (aic100); nothing here is aic100-specific beyond the thread
counts `qaic_max.target` supplies.

The oracle is `mhc_mapping` and `mhc_write_back` in
`max/tests/integration/architectures/glm5_next/mhc/torch_reference.py` at
`4f7968f5f56`, which GLM-5.3-Flash's GPU `HyperConnection`
(`max/python/max/nn/hyper_connection.py`) evaluates. Per token, with 4
streams of `hidden`:

```text
flat      = streams as one row of 4 * hidden, fp32
normed    = flat * rsqrt(mean(flat^2) + rms_norm_eps)      (no weight)
mix       = normed @ fn^T                                  [24], fp32
pre       = sigmoid(mix[0:4]  * scale[0] + base[0:4])  + hc_eps
post      = 2 * sigmoid(mix[4:8] * scale[1] + base[4:8])
comb      = softmax_rows(mix[8:24] * scale[2] + base[8:24]) + hc_eps
comb      = comb / (column sums + hc_eps)
repeat sinkhorn_iters - 1: rows / (row sums + hc_eps), then columns
collapsed = sum_i pre[i] * streams[i]                      fp32, one rounding
```

and the write-back, in the streams' dtype as the oracle evaluates it:

```text
out[i] = round(round(post[i]) * y) + round(sum_j round(comb[j, i]) streams[j])
```

where `round` is to the streams' dtype and the outer sum rounds once more.
The site is replicated, so both ops are per-token and need no collective.

Tokens are dealt to NSPs in contiguous runs. Within an NSP the work is dealt
to the compute threads in (token, slice) units: one slice per token when the
run has at least as many tokens as threads (prefill), otherwise each token's
long dimension is cut into as many slices as keeps every thread busy (decode
has one token). The mapping computes `mix` as `rsqrt(...) * (flat @ fn^T)`:
the RMS scale is one scalar per token, so it is applied after the dots, and
the dots multiply the fp16 operands exactly into fp32 accumulators with the
HVX fp16 multiply-accumulate. Partial sums of a sliced token meet in VTCM.

The streams may also be fp32, for a residual that outgrows fp16
(DeepSeek-V4.1-Flash's): `fn` stays fp16 and is widened exactly, the dots
round each product to fp32 (on aic200 the products and sums stay in qf32 and
each dot rounds to fp32 once), `collapsed` is fp32, and the write-back takes an
fp16 `y` and only the single-rounding sum, left in fp32.

The stock `glm5_next` model emits `hyper_connection.gates`
and `hyper_connection.mhc.post` around each layer,
and both register here too.
`gates` is the mapping's `pre`, `post`, and `comb`
from a `mix` the caller projected, with `hc_eps` a runtime scalar.
`mhc.post` is the write-back with `single_rounding`.
Both take 4 streams, and `mhc.post` fp16 streams
whose width is a positive multiple of 64.
`gates` moves each tile of `mix` in, maps it, and moves the result out.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.math import ceildiv, max
from std.memory import bitcast
from std.sys import size_of
from std.sys.intrinsics import llvm_intrinsic
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.sync import (
    _syncht,
    sync_hvx_threads,
    sync_hvx_threads_across_nsps,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..rms_norm import _rms_norm, rms_norm
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, fmac_sf_hf, splat_word_hf
from qaic_max.dma import DMAOps
from .common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    rsqrt_f32,
    split_range,
)
from .layer_trace import (
    ST_MHC_COLLAPSE,
    ST_MHC_DEFER,
    ST_MHC_EPI,
    ST_MHC_LOAD,
    ST_MHC_MIX,
    glm53_stamp,
)

comptime HC_MULT: Int = 4
"""GLM-5.3-Flash's `hc_mult`, the residual stream count."""

comptime MIX_WIDTH: Int = (2 + HC_MULT) * HC_MULT
"""Mapping outputs per token: `pre`, `post` and the `comb` matrix."""

comptime _MAX_TILE_TOKENS: Int = 32

comptime _F32_BYTES: Int = 4

comptime _LANES: Int = 64
"""16-bit lanes of one HVX vector; `hidden` must be a multiple."""

comptime _ROW_GROUP: Int = 6
"""`fn` rows accumulated per pass over a slice. Each accumulator is an fp32
vector pair, so six of them plus the sum of squares fit the 32 HVX registers
with room for the operands."""

comptime _PARTIAL_WIDTH: Int = MIX_WIDTH + 1
"""Partial sums per (token, slice) unit: the 24 dots, then the sum of
squares."""

comptime _SUM_SQ: Int = MIX_WIDTH

comptime _LINE_WORDS: Int = HVX_VECTOR_SIZE // _F32_BYTES
"""fp32 words of one HVX vector of VTCM: each set of mapping words takes a
line."""

comptime _WORD_LINES: Int = 5
"""Lines of a decode write-back core's mapping words: `mix`, `base`, `scale`,
`post`, `comb`."""


# ===----------------------------------------------------------------------=== #
# Mapping.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _widen_f16(x: SIMD[.float16, _LANES]) -> SIMD[.float32, _LANES]:
    """`x` in fp32, exactly.

    `x.cast[.float32]()` lowers to a multiply by one in the HVX qf32 format,
    which leaves stray low mantissa bits on almost every value. The `vcvt`
    conversion is exact; it returns the lanes dealt across the vector pair,
    and the shuffle puts them back in order.
    """
    var dealt = llvm_intrinsic[
        "llvm.hexagon.V6.vcvt.sf.hf.128B",
        SIMD[.int32, _LANES],
        has_side_effect=False,
    ](bitcast[.int32, _LANES // 2](x))
    return bitcast[.float32, _LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.vshuffvdd.128B",
            SIMD[.int32, _LANES],
            has_side_effect=False,
        ](
            dealt.slice[_LANES // 2, offset=_LANES // 2](),
            dealt.slice[_LANES // 2](),
            Int32(-4),
        )
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _mix_partials(
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    flat_len: Int,
    begin: Int,
    end: Int,
):
    """Writes one token's partial dots `flat . fn[j]` and `flat . flat` over
    the elements `[begin, end)`, multiples of `_LANES`, to `partials`.

    `streams` is the token's flat row. The fp16 products are exact in fp32, so
    only the accumulation rounds. The accumulators' lanes come out of the
    multiply-accumulate interleaved, which a full reduction does not see.
    """
    var sum_sq = SIMD[.float32, _LANES](0)
    comptime for group in range(MIX_WIDTH // _ROW_GROUP):
        var acc: StaticTuple[SIMD[.float32, _LANES], _ROW_GROUP] = {
            fill = SIMD[.float32, _LANES](0)
        }
        for i in range(begin, end, _LANES):
            var x = streams.unsafe_load[width=_LANES, alignment=128](i)
            comptime if group == 0:
                sum_sq = fmac_sf_hf[.float16, _LANES](sum_sq, x, x)
            comptime for r in range(_ROW_GROUP):
                comptime row = group * _ROW_GROUP + r
                acc[r] = fmac_sf_hf[.float16, _LANES](
                    acc[r],
                    x,
                    hc_fn.unsafe_load[width=_LANES, alignment=128](
                        row * flat_len + i
                    ),
                )
        comptime for r in range(_ROW_GROUP):
            partials.unsafe_store(group * _ROW_GROUP + r, acc[r].reduce_add())
    partials.unsafe_store(_SUM_SQ, sum_sq.reduce_add())


@__llvm_metadata(`llvm.hexagon_hvx`)
def _mix_partials_f32(
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    flat_len: Int,
    begin: Int,
    end: Int,
):
    """`_mix_partials` for fp32 streams: the fp16 `fn` rows are widened
    exactly and each product rounds to fp32 before it is accumulated."""
    var sum_sq = SIMD[.float32, _LANES](0)
    comptime for group in range(MIX_WIDTH // _ROW_GROUP):
        var acc: StaticTuple[SIMD[.float32, _LANES], _ROW_GROUP] = {
            fill = SIMD[.float32, _LANES](0)
        }
        for i in range(begin, end, _LANES):
            var x = streams.unsafe_load[width=_LANES, alignment=128](i)
            comptime if group == 0:
                sum_sq = sum_sq + x * x
            comptime for r in range(_ROW_GROUP):
                comptime row = group * _ROW_GROUP + r
                acc[r] = acc[r] + x * _widen_f16(
                    hc_fn.unsafe_load[width=_LANES, alignment=128](
                        row * flat_len + i
                    )
                )
        comptime for r in range(_ROW_GROUP):
            partials.unsafe_store(group * _ROW_GROUP + r, acc[r].reduce_add())
    partials.unsafe_store(_SUM_SQ, sum_sq.reduce_add())


comptime _Qf32 = SIMD[.int32, _LANES // 2]
"""One HVX vector of qf32 or fp32 words, as the qf32 intrinsics take it."""


@inline(.always)
def _qf32_of_f16(
    x: SIMD[.float16, _LANES], ones: _Qf32
) -> SIMD[.int32, _LANES]:
    """`x` in qf32, exactly: the even lanes in the low vector, the odd lanes in
    the high one."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.qf32.hf.128B",
        SIMD[.int32, _LANES],
        has_side_effect=False,
    ](bitcast[.int32, _LANES // 2](x), ones)


@inline(.always)
def _qf32_of_f32(x: _Qf32, zero: _Qf32) -> _Qf32:
    return llvm_intrinsic[
        "llvm.hexagon.V6.vadd.sf.128B", _Qf32, has_side_effect=False
    ](x, zero)


@inline(.always)
def _qf32_mul(a: _Qf32, b: _Qf32) -> _Qf32:
    return llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.qf32.128B", _Qf32, has_side_effect=False
    ](a, b)


@inline(.always)
def _qf32_add(a: _Qf32, b: _Qf32) -> _Qf32:
    return llvm_intrinsic[
        "llvm.hexagon.V6.vadd.qf32.128B", _Qf32, has_side_effect=False
    ](a, b)


@inline(.always)
def _qf32_sum(a: _Qf32, b: _Qf32) -> Float32:
    """`a + b` in fp32, reduced across the lanes."""
    return bitcast[.float32, _LANES // 2](
        llvm_intrinsic[
            "llvm.hexagon.V6.vconv.sf.qf32.128B", _Qf32, has_side_effect=False
        ](_qf32_add(a, b))
    ).reduce_add()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _mix_partials_f32_qf32(
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    flat_len: Int,
    begin: Int,
    end: Int,
):
    """`_mix_partials_f32` on aic200, whose HVX computes fp32 in the qf32
    format: the products and sums stay in qf32 and each dot converts to fp32
    once, where plain fp32 arithmetic converts after every operation.

    `fn` widens to qf32 with its even and odd lanes apart, so each stream
    vector pair is dealt the same way.
    """
    var ones = bitcast[.int32, _LANES // 2](splat_word_hf(Int32(0x3C003C00)))
    var zero = _Qf32(0)
    var sq_even = _Qf32(0)
    var sq_odd = _Qf32(0)
    comptime for group in range(MIX_WIDTH // _ROW_GROUP):
        var acc_even: StaticTuple[_Qf32, _ROW_GROUP] = {fill = _Qf32(0)}
        var acc_odd: StaticTuple[_Qf32, _ROW_GROUP] = {fill = _Qf32(0)}
        for i in range(begin, end, _LANES):
            var x = bitcast[.int32, _LANES](
                streams.unsafe_load[width=_LANES, alignment=128](i)
            )
            var dealt = llvm_intrinsic[
                "llvm.hexagon.V6.vdealvdd.128B",
                SIMD[.int32, _LANES],
                has_side_effect=False,
            ](
                x.slice[_LANES // 2, offset=_LANES // 2](),
                x.slice[_LANES // 2](),
                Int32(-4),
            )
            var x_even = _qf32_of_f32(dealt.slice[_LANES // 2](), zero)
            var x_odd = _qf32_of_f32(
                dealt.slice[_LANES // 2, offset=_LANES // 2](), zero
            )
            comptime if group == 0:
                sq_even = _qf32_add(sq_even, _qf32_mul(x_even, x_even))
                sq_odd = _qf32_add(sq_odd, _qf32_mul(x_odd, x_odd))
            comptime for r in range(_ROW_GROUP):
                comptime row = group * _ROW_GROUP + r
                var w = _qf32_of_f16(
                    hc_fn.unsafe_load[width=_LANES, alignment=128](
                        row * flat_len + i
                    ),
                    ones,
                )
                acc_even[r] = _qf32_add(
                    acc_even[r], _qf32_mul(x_even, w.slice[_LANES // 2]())
                )
                acc_odd[r] = _qf32_add(
                    acc_odd[r],
                    _qf32_mul(
                        x_odd, w.slice[_LANES // 2, offset=_LANES // 2]()
                    ),
                )
        comptime for r in range(_ROW_GROUP):
            partials.unsafe_store(
                group * _ROW_GROUP + r, _qf32_sum(acc_even[r], acc_odd[r])
            )
    partials.unsafe_store(_SUM_SQ, _qf32_sum(sq_even, sq_odd))


@inline(.always)
def _map_gates[
    rms_norm_eps: Float32
](partials: Pointer[Float32, MutUnsafeAnyOrigin], slices: Int, flat_len: Int,):
    """Turns one token's `slices` rows of partial sums into its `mix`, over
    its first partials row."""
    var gates = partials
    var sum_sq = Float32(0.0)
    for s in range(slices):
        sum_sq = sum_sq + partials.unsafe_load(s * _PARTIAL_WIDTH + _SUM_SQ)
    var inv_rms = rsqrt_f32(sum_sq / Float32(flat_len) + rms_norm_eps)
    for j in range(MIX_WIDTH):
        var dot = Float32(0.0)
        for s in range(slices):
            dot = dot + partials.unsafe_load(s * _PARTIAL_WIDTH + j)
        gates.unsafe_store(j, dot * inv_rms)


@inline(.always)
def _map_pre(
    gates: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    hc_eps: Float32,
):
    """`pre` from one token's `mix`."""
    var pre_scale = scale.unsafe_load(0)
    # Sigmoids clamp their argument to [-30, 30] (an absolute error under
    # 1e-13): exp_approx_fp32 stays in range and the reciprocal's argument
    # normal.
    for i in range(HC_MULT):
        var pre_arg = (
            gates.unsafe_load(i) * pre_scale + base.unsafe_load(i)
        ).clamp(-30.0, 30.0)
        pre.unsafe_store(
            i, rcp_approx_fp32(exp_approx_fp32(-pre_arg) + 1.0) + hc_eps
        )


@inline(.always)
def _map_post_comb[
    sinkhorn_iters: Int
](
    gates: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    hc_eps: Float32,
):
    """`post` and `comb` from one token's `mix`."""
    var post_scale = scale.unsafe_load(1)
    var comb_scale = scale.unsafe_load(2)
    for i in range(HC_MULT):
        var post_arg = (
            gates.unsafe_load(HC_MULT + i) * post_scale
            + base.unsafe_load(HC_MULT + i)
        ).clamp(-30.0, 30.0)
        post.unsafe_store(
            i,
            Float32(2.0) * rcp_approx_fp32(exp_approx_fp32(-post_arg) + 1.0),
        )

    # Softmax over each row, then the positivity floor, then the Sinkhorn
    # passes. The matrix lives in registers: through VTCM, every division
    # waited on the store of the one before, so the 20 iterations ran in
    # series; unrolled, the 16 divisions of a pass are independent.
    comptime comb_base = 2 * HC_MULT
    comptime CELLS = HC_MULT * HC_MULT
    var m = StaticTuple[Float32, CELLS]()
    var row_sums = SIMD[.float32, HC_MULT](0)
    comptime for r in range(HC_MULT):
        var row_max = Float32(-3.4028234663852886e38)
        comptime for c in range(HC_MULT):
            comptime e = comb_base + r * HC_MULT + c
            var logit = gates.unsafe_load(e) * comb_scale + base.unsafe_load(e)
            m[r * HC_MULT + c] = logit
            row_max = max(row_max, logit)
        var row_sum = Float32(0.0)
        comptime for c in range(HC_MULT):
            var x = exp_approx_fp32(m[r * HC_MULT + c] - row_max)
            m[r * HC_MULT + c] = x
            row_sum = row_sum + x
        row_sums[r] = row_sum
    # The four rows' reciprocals in one vector (no fp32 divide on HVX).
    var inv_sums = rcp_approx_fp32(row_sums)
    comptime for r in range(HC_MULT):
        comptime for c in range(HC_MULT):
            m[r * HC_MULT + c] = m[r * HC_MULT + c] * inv_sums[r] + hc_eps

    # One column pass, then `sinkhorn_iters - 1` (row, column) pairs.
    for iteration in range(sinkhorn_iters):
        if iteration > 0:
            var row_denoms = SIMD[.float32, HC_MULT](0)
            comptime for r in range(HC_MULT):
                var row_sum = Float32(0.0)
                comptime for c in range(HC_MULT):
                    row_sum = row_sum + m[r * HC_MULT + c]
                row_denoms[r] = row_sum + hc_eps
            var row_inv = rcp_approx_fp32(row_denoms)
            comptime for r in range(HC_MULT):
                comptime for c in range(HC_MULT):
                    m[r * HC_MULT + c] = m[r * HC_MULT + c] * row_inv[r]
        var col_denoms = SIMD[.float32, HC_MULT](0)
        comptime for c in range(HC_MULT):
            var col_sum = Float32(0.0)
            comptime for r in range(HC_MULT):
                col_sum = col_sum + m[r * HC_MULT + c]
            col_denoms[c] = col_sum + hc_eps
        var col_inv = rcp_approx_fp32(col_denoms)
        comptime for c in range(HC_MULT):
            comptime for r in range(HC_MULT):
                m[r * HC_MULT + c] = m[r * HC_MULT + c] * col_inv[c]
    comptime for i in range(CELLS):
        comb.unsafe_store(i, m[i])


@inline(.always)
def _map_epilogue[
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
](
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    slices: Int,
    flat_len: Int,
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Turns one token's `slices` rows of partial sums into `pre`, `post` and
    `comb`. The token's `mix` overwrites its first partials row."""
    _map_gates[rms_norm_eps](partials, slices, flat_len)
    _map_pre(partials, base, scale, pre, hc_eps)
    _map_post_comb[sinkhorn_iters](partials, base, scale, post, comb, hc_eps)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _collapse_slice(
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    begin: Int,
    end: Int,
):
    """Writes one token's `collapsed[begin:end]`, summing the `pre`-weighted
    streams in fp32 in stream order and rounding once."""
    var weights = StaticTuple[Float32, HC_MULT]()
    comptime for i in range(HC_MULT):
        weights[i] = pre.unsafe_load(i)
    for d in range(begin, end, _LANES):
        var acc = SIMD[.float32, _LANES](0)
        comptime for i in range(HC_MULT):
            acc = (
                acc
                + _widen_f16(
                    streams.unsafe_load[width=_LANES, alignment=128](
                        i * hidden + d
                    )
                )
                * weights[i]
            )
        collapsed.unsafe_store[alignment=128](d, acc.cast[.float16]())


@__llvm_metadata(`llvm.hexagon_hvx`)
def _collapse_slice_f32(
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Float32, MutUnsafeAnyOrigin],
    hidden: Int,
    begin: Int,
    end: Int,
):
    """`_collapse_slice` for fp32 streams, kept in fp32."""
    var weights = StaticTuple[Float32, HC_MULT]()
    comptime for i in range(HC_MULT):
        weights[i] = pre.unsafe_load(i)
    for d in range(begin, end, _LANES):
        var acc = SIMD[.float32, _LANES](0)
        comptime for i in range(HC_MULT):
            acc = (
                acc
                + streams.unsafe_load[width=_LANES, alignment=128](
                    i * hidden + d
                )
                * weights[i]
            )
        collapsed.unsafe_store[alignment=128](d, acc)


@always_inline
def _prev_pre_tile[
    shifted: Bool
](
    mut vtcm: VTCMAllocator, pre_v: Pointer[Float32, MutUnsafeAnyOrigin]
) -> Pointer[Float32, MutUnsafeAnyOrigin]:
    """The VTCM tile the collapse weights are read from: a new tile for the
    carried `pre` of the shifted mapping, else this site's own `pre`."""
    comptime if shifted:
        return vtcm.alloc[Float32](_MAX_TILE_TOKENS * HC_MULT)
    else:
        return pre_v


@always_inline
def _mhc_mapping_impl[
    stream_dtype: DType,
    fn_dtype: DType,
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    shifted: Bool,
    decode_rows: Bool = False,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """`mhc_mapping_body`, and with `shifted` `mhc_mapping_shifted_body`.

    With `decode_rows` on aic200, every token's sums are cut in
    `NUM_COMPUTE_THREADS` slices, the cut of the one-token decode bodies,
    however many tokens a core holds: there a core holds two of eight decode
    rows, and a cut in fewer slices sums in another order."""
    comptime fixed_slices = decode_rows and is_aic200()
    comptime if stream_dtype == .float32:
        comptime assert (
            fn_dtype == .float16
        ), "mhc mapping: fp32 streams take an fp16 `fn`"
    else:
        comptime assert (
            stream_dtype == .float16 and fn_dtype == .float16
        ), "mhc mapping: the HVX fp16 multiply-accumulate needs fp16 operands"
    comptime stream_bytes = size_of[stream_dtype]()
    comptime fn_bytes = size_of[fn_dtype]()
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var token_range = split_range(core, tokens, num_cores)
    if token_range[1] <= token_range[0]:
        return
    var flat_len = HC_MULT * hidden

    var vtcm = VTCMAllocator()
    var fn_v = vtcm.alloc[Scalar[fn_dtype]](MIX_WIDTH * flat_len)
    var base_v = vtcm.alloc[Float32](MIX_WIDTH)
    var scale_v = vtcm.alloc[Float32](3)
    # A tile has at most `max(tile, NUM_COMPUTE_THREADS)` units.
    var partials_v = vtcm.alloc[Float32](
        (_MAX_TILE_TOKENS + NUM_COMPUTE_THREADS) * _PARTIAL_WIDTH
    )
    var pre_v = vtcm.alloc[Float32](_MAX_TILE_TOKENS * HC_MULT)
    var collapse_v = _prev_pre_tile[shifted](vtcm, pre_v)
    var per_token = (flat_len + hidden) * stream_bytes + (
        HC_MULT + HC_MULT * HC_MULT
    ) * _F32_BYTES
    var budget = vtcm.remaining() - 4 * HVX_VECTOR_SIZE
    var tile = min(_MAX_TILE_TOKENS, budget // per_token)
    comptime if fixed_slices:
        # A tile's units, `NUM_COMPUTE_THREADS` per token, fit `partials_v`.
        tile = min(
            tile,
            (_MAX_TILE_TOKENS + NUM_COMPUTE_THREADS) // NUM_COMPUTE_THREADS,
        )
    var streams_v = vtcm.alloc[Scalar[stream_dtype]](tile * flat_len)
    var collapsed_v = vtcm.alloc[Scalar[stream_dtype]](tile * hidden)
    var post_v = vtcm.alloc[Float32](tile * HC_MULT)
    var comb_v = vtcm.alloc[Float32](tile * HC_MULT * HC_MULT)

    # `fn` is the bulk of the bytes. Each compute thread fetches its share of
    # the rows on its own DMA engine, so the shares stream in parallel with
    # each other and with the DMA thread's transfers.
    if is_compute:
        var rows = split_range(Int(tid), MIX_WIDTH, NUM_COMPUTE_THREADS)
        if rows[1] > rows[0]:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    hc_fn.unsafe_offset(rows[0] * flat_len).unsafe_bitcast[
                        UInt8
                    ](),
                    (rows[1] - rows[0]) * flat_len * fn_bytes,
                    fn_v.unsafe_offset(rows[0] * flat_len).unsafe_bitcast[
                        UInt8
                    ](),
                    0,
                )
            )
    elif tid == DMA_THREAD:
        var base_handle = DMAOps.submit_linear_copy(
            tid,
            base.unsafe_bitcast[UInt8](),
            MIX_WIDTH * _F32_BYTES,
            base_v.unsafe_bitcast[UInt8](),
            0,
        )
        var scale_handle = DMAOps.submit_linear_copy(
            tid,
            scale.unsafe_bitcast[UInt8](),
            3 * _F32_BYTES,
            scale_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(base_handle)
        _ = DMAOps.wait(scale_handle)

    var t0 = token_range[0]
    while t0 < token_range[1]:
        var n = min(tile, token_range[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    streams.unsafe_offset(t0 * flat_len).unsafe_bitcast[
                        UInt8
                    ](),
                    n * flat_len * stream_bytes,
                    streams_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
            comptime if shifted:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        prev_pre.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[
                            UInt8
                        ](),
                        n * HC_MULT * _F32_BYTES,
                        collapse_v.unsafe_bitcast[UInt8](),
                        0,
                    )
                )
        sync_threads(tid)
        glm53_stamp(ST_MHC_LOAD)

        var slices = max(1, NUM_COMPUTE_THREADS // n)
        comptime if fixed_slices:
            slices = NUM_COMPUTE_THREADS
        var units = n * slices
        if is_compute:
            var my_units = split_range(Int(tid), units, NUM_COMPUTE_THREADS)
            for u in range(my_units[0], my_units[1]):
                var part = split_range(u % slices, flat_len // _LANES, slices)
                comptime if stream_dtype == .float32 and is_aic200():
                    _mix_partials_f32_qf32(
                        streams_v.unsafe_offset(
                            (u // slices) * flat_len
                        ).unsafe_bitcast[Float32](),
                        fn_v.unsafe_bitcast[Float16](),
                        partials_v.unsafe_offset(u * _PARTIAL_WIDTH),
                        flat_len,
                        part[0] * _LANES,
                        part[1] * _LANES,
                    )
                elif stream_dtype == .float32:
                    _mix_partials_f32(
                        streams_v.unsafe_offset(
                            (u // slices) * flat_len
                        ).unsafe_bitcast[Float32](),
                        fn_v.unsafe_bitcast[Float16](),
                        partials_v.unsafe_offset(u * _PARTIAL_WIDTH),
                        flat_len,
                        part[0] * _LANES,
                        part[1] * _LANES,
                    )
                else:
                    _mix_partials(
                        streams_v.unsafe_offset(
                            (u // slices) * flat_len
                        ).unsafe_bitcast[Float16](),
                        fn_v.unsafe_bitcast[Float16](),
                        partials_v.unsafe_offset(u * _PARTIAL_WIDTH),
                        flat_len,
                        part[0] * _LANES,
                        part[1] * _LANES,
                    )
        sync_threads(tid)
        glm53_stamp(ST_MHC_MIX)

        if is_compute:
            var my_tokens = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            for t in range(my_tokens[0], my_tokens[1]):
                _map_epilogue[sinkhorn_iters, hc_eps, rms_norm_eps](
                    partials_v.unsafe_offset(t * slices * _PARTIAL_WIDTH),
                    slices,
                    flat_len,
                    base_v,
                    scale_v,
                    pre_v.unsafe_offset(t * HC_MULT),
                    post_v.unsafe_offset(t * HC_MULT),
                    comb_v.unsafe_offset(t * HC_MULT * HC_MULT),
                )
        sync_threads(tid)
        glm53_stamp(ST_MHC_EPI)

        if is_compute:
            var my_units = split_range(Int(tid), units, NUM_COMPUTE_THREADS)
            for u in range(my_units[0], my_units[1]):
                var t = u // slices
                var part = split_range(u % slices, hidden // _LANES, slices)
                comptime if stream_dtype == .float32:
                    _collapse_slice_f32(
                        streams_v.unsafe_offset(t * flat_len).unsafe_bitcast[
                            Float32
                        ](),
                        collapse_v.unsafe_offset(t * HC_MULT),
                        collapsed_v.unsafe_offset(t * hidden).unsafe_bitcast[
                            Float32
                        ](),
                        hidden,
                        part[0] * _LANES,
                        part[1] * _LANES,
                    )
                else:
                    _collapse_slice(
                        streams_v.unsafe_offset(t * flat_len).unsafe_bitcast[
                            Float16
                        ](),
                        collapse_v.unsafe_offset(t * HC_MULT),
                        collapsed_v.unsafe_offset(t * hidden).unsafe_bitcast[
                            Float16
                        ](),
                        hidden,
                        part[0] * _LANES,
                        part[1] * _LANES,
                    )
        sync_threads(tid)
        glm53_stamp(ST_MHC_COLLAPSE)

        if tid == DMA_THREAD:
            var collapsed_handle = DMAOps.submit_linear_copy(
                tid,
                collapsed_v.unsafe_bitcast[UInt8](),
                n * hidden * stream_bytes,
                collapsed.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
                0,
            )
            var post_handle = DMAOps.submit_linear_copy(
                tid,
                post_v.unsafe_bitcast[UInt8](),
                n * HC_MULT * _F32_BYTES,
                post.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                0,
            )
            var comb_handle = DMAOps.submit_linear_copy(
                tid,
                comb_v.unsafe_bitcast[UInt8](),
                n * HC_MULT * HC_MULT * _F32_BYTES,
                comb.unsafe_offset(t0 * HC_MULT * HC_MULT).unsafe_bitcast[
                    UInt8
                ](),
                0,
            )
            comptime if shifted:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        pre_v.unsafe_bitcast[UInt8](),
                        n * HC_MULT * _F32_BYTES,
                        pre.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                        0,
                    )
                )
            _ = DMAOps.wait(collapsed_handle)
            _ = DMAOps.wait(post_handle)
            _ = DMAOps.wait(comb_handle)
        sync_threads(tid)
        t0 += n


@inline(.never)
def mhc_mapping_body[
    stream_dtype: DType,
    fn_dtype: DType,
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    decode_rows: Bool = False,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """One NSP's run of tokens; see the module docstring. `decode_rows`
    marks the tokens as one decode row each: see `_mhc_mapping_impl`."""
    _mhc_mapping_impl[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        False,
        decode_rows,
    ](
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        Pointer[Float32, MutUnsafeAnyOrigin].unsafe_dangling(),
        Pointer[Float32, MutUnsafeAnyOrigin].unsafe_dangling(),
        tokens,
        hidden,
    )


@inline(.never)
def mhc_mapping_shifted_body[
    stream_dtype: DType,
    fn_dtype: DType,
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """The shifted (single-pass) mapping of one NSP's run of tokens:
    `mhc_mapping_body`'s gates, but the collapse weights the streams with
    `prev_pre [tokens, 4]`, the `pre` an earlier site computed, and this
    site's own `pre` goes out to `pre [tokens, 4]` for the next site."""
    _mhc_mapping_impl[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        True,
    ](
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        prev_pre,
        pre,
        tokens,
        hidden,
    )


def mhc_mapping_kernel[
    stream_dtype: DType,
    fn_dtype: DType,
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """Launches `mhc_mapping_body`."""
    mhc_mapping_body[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ](streams, hc_fn, base, scale, post, comb, collapsed, tokens, hidden)


def mhc_mapping[
    stream_dtype: DType,
    fn_dtype: DType,
    //,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """Launches `mhc_mapping_kernel` over `num_cores` NSPs."""
    if hidden % _LANES != 0:
        raise Error("mhc_mapping: hidden must be a multiple of ", _LANES)
    comptime func = mhc_mapping_kernel[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        tokens,
        hidden,
    )


def mhc_mapping_shifted_kernel[
    stream_dtype: DType,
    fn_dtype: DType,
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """Launches `mhc_mapping_shifted_body`."""
    mhc_mapping_shifted_body[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ](
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        prev_pre,
        pre,
        tokens,
        hidden,
    )


def mhc_mapping_shifted[
    stream_dtype: DType,
    fn_dtype: DType,
    //,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    collapsed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """Launches `mhc_mapping_shifted_kernel` over `num_cores` NSPs."""
    if hidden % _LANES != 0:
        raise Error(
            "mhc_mapping_shifted: hidden must be a multiple of ", _LANES
        )
    comptime func = mhc_mapping_shifted_kernel[
        stream_dtype,
        fn_dtype,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        collapsed,
        prev_pre,
        pre,
        tokens,
        hidden,
    )


# ===----------------------------------------------------------------------=== #
# Decode mapping: one token, pipelined per thread.
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _mix_rows[
    rows: Int
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    w: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    flat_len: Int,
    first_row: Int,
    with_sum_sq: Bool,
):
    """`rows` rows of `fn` (row `r` at `w + r * flat_len`) dotted with the
    token's flat row `x`, a slice of the long dimension at a time: slice `s`'s
    sums go to `partials[s * _PARTIAL_WIDTH + first_row + r]`, and with
    `with_sum_sq` its sum of squares to `partials[s * _PARTIAL_WIDTH +
    _SUM_SQ]`. Each slice is `mhc_mapping_body`'s (the cut `split_range`
    makes of the `_LANES` steps into `NUM_COMPUTE_THREADS`), accumulated from
    zero in the same order and reduced on its own, so the epilogue sees the
    same partials."""
    for s in range(NUM_COMPUTE_THREADS):
        var part = split_range(s, flat_len // _LANES, NUM_COMPUTE_THREADS)
        var sum_sq = SIMD[.float32, _LANES](0)
        var acc: StaticTuple[SIMD[.float32, _LANES], rows] = {
            fill = SIMD[.float32, _LANES](0)
        }
        for i in range(part[0] * _LANES, part[1] * _LANES, _LANES):
            var xv = x.unsafe_load[width=_LANES, alignment=128](i)
            if with_sum_sq:
                sum_sq = fmac_sf_hf[.float16, _LANES](sum_sq, xv, xv)
            comptime for r in range(rows):
                acc[r] = fmac_sf_hf[.float16, _LANES](
                    acc[r],
                    xv,
                    w.unsafe_load[width=_LANES, alignment=128](
                        r * flat_len + i
                    ),
                )
        var out = partials.unsafe_offset(s * _PARTIAL_WIDTH + first_row)
        comptime for r in range(rows):
            out.unsafe_store(r, acc[r].reduce_add())
        if with_sum_sq:
            partials.unsafe_store(
                s * _PARTIAL_WIDTH + _SUM_SQ, sum_sq.reduce_add()
            )


@inline(.never)
def mhc_mapping_decode_body[
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    fn_in_vtcm: Bool = False,
    defer_post_comb: Bool = False,
    write_back_first: Bool = False,
](
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    wb_y: Pointer[Float16, MutUnsafeAnyOrigin],
    wb_post: Pointer[Float32, MutUnsafeAnyOrigin],
    wb_comb: Pointer[Float32, MutUnsafeAnyOrigin],
    wb_out: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """`mhc_mapping_body` for the one token of a decode launch, on core 0.

    With `fn_in_vtcm`, `hc_fn` is already in VTCM (the caller streamed it in
    and waited for it): the rows are read from there and no `fn` transfer is
    issued.

    `mhc_mapping_body` loads `fn` as rows per thread but computes slices of
    all rows per thread, so every thread waits for every thread's load, then
    for the streams, and only then starts to compute. Here thread `t` takes
    rows `6t` to `6t + 5` over the whole long dimension: its rows are one
    contiguous run of `fn` (a single transfer, or two, folded as each lands),
    and it keeps the four slice partials apart, so the sums are the same bit
    for bit. Each thread fetches a quarter of the token's streams, which the
    collapse then reads from VTCM too; nothing waits on another thread until
    the partial sums meet.

    The block's input layernorm follows on thread 0 from the collapsed row in
    VTCM (`_rms_norm`, the stage `rms_norm_stage` runs, with the weight
    fetched behind the dots' loads), so the collapsed row never goes to DDR
    and back, and the launch does not pay a stage and a barrier for it.
    `normed` is the layernorm's output.

    With `defer_post_comb` the launch's critical path computes only `pre`:
    `mix` receives the site's 24 mixes, and `post` and `comb` (the Sinkhorn
    passes, most of the epilogue) are left to `mhc_post_comb_decode_body` or
    `mhc_write_back_prep_body`, which run on the other cores during the next
    all-reduce. The values are the same.

    With `write_back_first` the token's streams are the previous site's
    write-back, `mhc_write_back_body` of `streams`, `wb_y`, `wb_post` and
    `wb_comb`: each thread computes a quarter of `hidden` of every output
    stream into VTCM, where the mix reads it, and stores it to `wb_out`. The
    write-back's output does not go to DDR and back, and the launch does not
    pay a stage and a barrier for it."""
    comptime SLICES = NUM_COMPUTE_THREADS
    comptime GROUP_ROWS = MIX_WIDTH // NUM_COMPUTE_THREADS
    # Each thread's rows in two transfers, the first the larger.
    comptime FIRST = (GROUP_ROWS + 1) // 2
    comptime SECOND = GROUP_ROWS - FIRST
    comptime assert MIX_WIDTH % NUM_COMPUTE_THREADS == 0 and SECOND >= 1
    if Int(npu_core_idx()) != 0:
        return
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var flat_len = HC_MULT * hidden

    var vtcm = VTCMAllocator()
    var fn_all: Pointer[Float16, MutUnsafeAnyOrigin]
    comptime if fn_in_vtcm:
        fn_all = hc_fn
    else:
        fn_all = vtcm.alloc[Float16](MIX_WIDTH * flat_len)
    var x_v = vtcm.alloc[Float16](flat_len)
    var partials_v = vtcm.alloc[Float32](SLICES * _PARTIAL_WIDTH)
    var base_v = vtcm.alloc[Float32](MIX_WIDTH)
    var scale_v = vtcm.alloc[Float32](3)
    var pre_v = vtcm.alloc[Float32](HC_MULT)
    var post_v = vtcm.alloc[Float32](HC_MULT)
    var comb_v = vtcm.alloc[Float32](HC_MULT * HC_MULT)
    var collapsed_v = vtcm.alloc[Float16](hidden)
    var gamma_v = vtcm.alloc[Float16](hidden)
    var normed_v = vtcm.alloc[Float16](hidden)
    var fn_v = fn_all.unsafe_offset(tid * GROUP_ROWS * flat_len)

    # The streams, a quarter of the row per thread; or, for the write-back,
    # its inputs from thread 0 (a transfer costs about a microsecond of the
    # core's DMA whatever its size, so few and large), then a quarter of
    # `hidden` of every stream per thread.
    var xpart = split_range(tid, flat_len // _LANES, NUM_COMPUTE_THREADS)
    var wpart = split_range(tid, hidden // _LANES, NUM_COMPUTE_THREADS)
    var x_h = INVALID_UDMA_HANDLE
    # The write-back's inputs: streams, `y`, `post`, `comb`.
    comptime WB_LOADS = 4
    var wb_h: StaticTuple[UInt32, WB_LOADS] = {fill = INVALID_UDMA_HANDLE}
    var wb_streams_v = x_v
    var wb_y_v = x_v
    var wb_words_v = partials_v
    comptime if write_back_first:
        wb_streams_v = vtcm.alloc[Float16](flat_len)
        wb_y_v = vtcm.alloc[Float16](hidden)
        wb_words_v = vtcm.alloc[Float32](2 * _LINE_WORDS)
        if tid == 0:
            wb_h[0] = DMAOps.submit_linear_copy(
                UInt32(0),
                streams.unsafe_bitcast[UInt8](),
                flat_len * 2,
                wb_streams_v.unsafe_bitcast[UInt8](),
                0,
            )
            wb_h[1] = DMAOps.submit_linear_copy(
                UInt32(0),
                wb_y.unsafe_bitcast[UInt8](),
                hidden * 2,
                wb_y_v.unsafe_bitcast[UInt8](),
                0,
            )
            wb_h[2] = DMAOps.submit_linear_copy(
                UInt32(0),
                wb_post.unsafe_bitcast[UInt8](),
                HC_MULT * _F32_BYTES,
                wb_words_v.unsafe_bitcast[UInt8](),
                0,
            )
            wb_h[3] = DMAOps.submit_linear_copy(
                UInt32(0),
                wb_comb.unsafe_bitcast[UInt8](),
                HC_MULT * HC_MULT * _F32_BYTES,
                wb_words_v.unsafe_offset(_LINE_WORDS).unsafe_bitcast[UInt8](),
                0,
            )
    else:
        x_h = DMAOps.submit_linear_copy(
            UInt32(tid),
            streams.unsafe_offset(xpart[0] * _LANES).unsafe_bitcast[UInt8](),
            (xpart[1] - xpart[0]) * _LANES * 2,
            x_v.unsafe_offset(xpart[0] * _LANES).unsafe_bitcast[UInt8](),
            0,
        )
    var fn_h: StaticTuple[UInt32, 2] = {fill = INVALID_UDMA_HANDLE}
    comptime if not fn_in_vtcm:
        fn_h[0] = DMAOps.submit_linear_copy(
            UInt32(tid),
            hc_fn.unsafe_offset(tid * GROUP_ROWS * flat_len).unsafe_bitcast[
                UInt8
            ](),
            FIRST * flat_len * 2,
            fn_v.unsafe_bitcast[UInt8](),
            0,
        )
        fn_h[1] = DMAOps.submit_linear_copy(
            UInt32(tid),
            hc_fn.unsafe_offset(
                (tid * GROUP_ROWS + FIRST) * flat_len
            ).unsafe_bitcast[UInt8](),
            SECOND * flat_len * 2,
            fn_v.unsafe_offset(FIRST * flat_len).unsafe_bitcast[UInt8](),
            0,
        )
    var base_h = INVALID_UDMA_HANDLE
    var scale_h = INVALID_UDMA_HANDLE
    var gamma_h = INVALID_UDMA_HANDLE
    if tid == 1:
        gamma_h = DMAOps.submit_linear_copy(
            UInt32(1),
            gamma.unsafe_bitcast[UInt8](),
            hidden * 2,
            gamma_v.unsafe_bitcast[UInt8](),
            0,
        )
    if tid == 0:
        base_h = DMAOps.submit_linear_copy(
            UInt32(0),
            base.unsafe_bitcast[UInt8](),
            MIX_WIDTH * _F32_BYTES,
            base_v.unsafe_bitcast[UInt8](),
            0,
        )
        scale_h = DMAOps.submit_linear_copy(
            UInt32(0),
            scale.unsafe_bitcast[UInt8](),
            3 * _F32_BYTES,
            scale_v.unsafe_bitcast[UInt8](),
            0,
        )

    var out_h = INVALID_UDMA_HANDLE
    comptime if write_back_first:
        if tid == 0:
            comptime for k in range(WB_LOADS):
                _ = DMAOps.wait(wb_h[k])
        sync_hvx_threads(UInt32(tid))
        comptime for j in range(HC_MULT):
            _write_back_slice(
                wb_streams_v,
                wb_y_v,
                wb_words_v,
                wb_words_v.unsafe_offset(_LINE_WORDS),
                x_v.unsafe_offset(j * hidden),
                j,
                hidden,
                wpart[0] * _LANES,
                wpart[1] * _LANES,
            )
    else:
        _ = DMAOps.wait(x_h)
    glm53_stamp(ST_MHC_LOAD)
    sync_hvx_threads(UInt32(tid))
    comptime if write_back_first:
        if tid == 0:
            out_h = DMAOps.submit_linear_copy(
                UInt32(0),
                x_v.unsafe_bitcast[UInt8](),
                flat_len * 2,
                wb_out.unsafe_bitcast[UInt8](),
                0,
            )
    comptime if not fn_in_vtcm:
        _ = DMAOps.wait(fn_h[0])
    _mix_rows[FIRST](
        x_v, fn_v, partials_v, flat_len, tid * GROUP_ROWS, tid == 0
    )
    comptime if not fn_in_vtcm:
        _ = DMAOps.wait(fn_h[1])
    _mix_rows[SECOND](
        x_v,
        fn_v.unsafe_offset(FIRST * flat_len),
        partials_v,
        flat_len,
        tid * GROUP_ROWS + FIRST,
        False,
    )
    glm53_stamp(ST_MHC_MIX)
    sync_hvx_threads(UInt32(tid))

    if tid == 0:
        _ = DMAOps.wait(base_h)
        _ = DMAOps.wait(scale_h)
        comptime if defer_post_comb:
            _map_gates[rms_norm_eps](partials_v, SLICES, flat_len)
            _map_pre(partials_v, base_v, scale_v, pre_v, hc_eps)
        else:
            _map_epilogue[sinkhorn_iters, hc_eps, rms_norm_eps](
                partials_v,
                SLICES,
                flat_len,
                base_v,
                scale_v,
                pre_v,
                post_v,
                comb_v,
            )
        glm53_stamp(ST_MHC_EPI)
    sync_hvx_threads(UInt32(tid))

    var cpart = split_range(tid, hidden // _LANES, SLICES)
    var cbegin = cpart[0] * _LANES
    var cend = cpart[1] * _LANES
    _collapse_slice(x_v, pre_v, collapsed_v, hidden, cbegin, cend)
    if tid == 1:
        _ = DMAOps.wait(gamma_h)
    sync_hvx_threads(UInt32(tid))

    _rms_norm[multiply_before_cast=False](
        normed_v, collapsed_v, gamma_v, 1, hidden, UInt32(tid), rms_norm_eps
    )
    if tid == 0:
        var normed_h = DMAOps.submit_linear_copy(
            UInt32(0),
            normed_v.unsafe_bitcast[UInt8](),
            hidden * 2,
            normed.unsafe_bitcast[UInt8](),
            0,
        )
        comptime if defer_post_comb:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    partials_v.unsafe_bitcast[UInt8](),
                    MIX_WIDTH * _F32_BYTES,
                    mix.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        else:
            var post_h = DMAOps.submit_linear_copy(
                UInt32(0),
                post_v.unsafe_bitcast[UInt8](),
                HC_MULT * _F32_BYTES,
                post.unsafe_bitcast[UInt8](),
                0,
            )
            var comb_h = DMAOps.submit_linear_copy(
                UInt32(0),
                comb_v.unsafe_bitcast[UInt8](),
                HC_MULT * HC_MULT * _F32_BYTES,
                comb.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(post_h)
            _ = DMAOps.wait(comb_h)
        _ = DMAOps.wait(normed_h)
    comptime if write_back_first:
        if tid == 0:
            _ = DMAOps.wait(out_h)
    glm53_stamp(ST_MHC_COLLAPSE)


# ===----------------------------------------------------------------------=== #
# Shifted decode mapping with the input layernorm: one token, every core.
# ===----------------------------------------------------------------------=== #


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _slice_dot[
    square: Bool
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    w: Pointer[Float16, MutUnsafeAnyOrigin],
    length: Int,
) -> Float32:
    """`x . w`, or with `square` `x . x`, over `length` elements (a multiple
    of `_LANES`). One accumulator of `_mix_partials` over one slice: summed
    from zero in the same order and reduced the same way, so the partial is
    the same bit for bit."""
    var acc = SIMD[.float32, _LANES](0)
    for i in range(0, length, _LANES):
        var xv = x.unsafe_load[width=_LANES, alignment=128](i)
        comptime if square:
            acc = fmac_sf_hf[.float16, _LANES](acc, xv, xv)
        else:
            acc = fmac_sf_hf[.float16, _LANES](
                acc, xv, w.unsafe_load[width=_LANES, alignment=128](i)
            )
    return acc.reduce_add()


@always_inline
def _mhc_shifted_norm_decode[
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    norm_epsilon: Float32,
](
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    hidden: Int,
):
    """`mhc_mapping_shifted_body` for one token, then the input layernorm of
    `collapsed`, on every core.

    The partial sums are those of `mhc_mapping_shifted_body` at one token:
    the long dimension in `NUM_COMPUTE_THREADS` slices, one partial per (fn
    row, slice) and one sum of squares per slice. Here each partial is a
    unit, the units go slice by slice, and `num_cores - 1` cores take a
    contiguous run of them, so a core reads one strided block of `fn` per
    slice it touches and the part of the token's row those slices cover.
    The other cores write their partials to `partials` in DDR, and after a
    barrier core 0 reads them into place and runs the epilogue. Every partial
    is summed as before, so `pre`, `post` and `comb` are the same bit for bit.

    The collapse weights the streams with `prev_pre`, so it does not wait for
    the mix: the last core collapses the row and runs `_rms_norm`, the code
    `mo.composite.reduce.rms_norm` runs for one row, from the start of the
    launch. With one core, core 0 does both in turn."""
    comptime SLICES = NUM_COMPUTE_THREADS
    comptime UNITS = SLICES * _PARTIAL_WIDTH
    comptime MIX_CORES = max(num_cores - 1, 1)
    comptime NORM_CORE = num_cores - 1
    var core = Int(npu_core_idx())
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var flat_len = HC_MULT * hidden
    var vectors = flat_len // _LANES
    var slice_stride = ceildiv(vectors, SLICES) * _LANES
    var vtcm = VTCMAllocator()

    if core < MIX_CORES:
        var mine = split_range(core, UNITS, MIX_CORES)
        var count = mine[1] - mine[0]
        var x_v = vtcm.alloc[Float16](flat_len)
        var fn_v = vtcm.alloc[Float16](ceildiv(UNITS, MIX_CORES) * slice_stride)
        var partials_v = vtcm.alloc[Float32](UNITS)
        var base_v = vtcm.alloc[Float32](MIX_WIDTH)
        var scale_v = vtcm.alloc[Float32](3)
        var pre_v = vtcm.alloc[Float32](HC_MULT)
        var post_v = vtcm.alloc[Float32](HC_MULT)
        var comb_v = vtcm.alloc[Float32](HC_MULT * HC_MULT)
        var base_h = INVALID_UDMA_HANDLE
        var scale_h = INVALID_UDMA_HANDLE
        # A descriptor costs about a microsecond of the core's DMA whatever
        # its size: thread 0 issues few large ones.
        if tid == 0 and count > 0:
            var first = mine[0] // _PARTIAL_WIDTH
            var last = (mine[1] - 1) // _PARTIAL_WIDTH
            var x_begin = split_range(first, vectors, SLICES)[0] * _LANES
            var x_end = split_range(last, vectors, SLICES)[1] * _LANES
            var x_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                streams.unsafe_offset(x_begin).unsafe_bitcast[UInt8](),
                (x_end - x_begin) * 2,
                x_v.unsafe_offset(x_begin).unsafe_bitcast[UInt8](),
                0,
            )
            var fn_h = Array[UInt32, SLICES](fill=INVALID_UDMA_HANDLE)
            for s in range(first, last + 1):
                var row0 = max(mine[0] - s * _PARTIAL_WIDTH, 0)
                var row1 = min(mine[1] - s * _PARTIAL_WIDTH, MIX_WIDTH)
                if row1 > row0:
                    var part = split_range(s, vectors, SLICES)
                    fn_h[s - first] = DMAOps.submit_2d(
                        UInt32(tid),
                        hc_fn.unsafe_offset(
                            row0 * flat_len + part[0] * _LANES
                        ).unsafe_bitcast[UInt8](),
                        fn_v.unsafe_offset(
                            (s * _PARTIAL_WIDTH + row0 - mine[0]) * slice_stride
                        ).unsafe_bitcast[UInt8](),
                        UInt32(row1 - row0),
                        UInt32((part[1] - part[0]) * _LANES * 2),
                        UInt32(slice_stride * 2),
                        UInt32(flat_len * 2),
                        0,
                    )
            if core == 0:
                base_h = DMAOps.submit_linear_copy(
                    UInt32(tid),
                    base.unsafe_bitcast[UInt8](),
                    MIX_WIDTH * _F32_BYTES,
                    base_v.unsafe_bitcast[UInt8](),
                    0,
                )
                scale_h = DMAOps.submit_linear_copy(
                    UInt32(tid),
                    scale.unsafe_bitcast[UInt8](),
                    3 * _F32_BYTES,
                    scale_v.unsafe_bitcast[UInt8](),
                    0,
                )
            _ = DMAOps.wait(x_h)
            for k in range(last - first + 1):
                if fn_h[k] != INVALID_UDMA_HANDLE:
                    _ = DMAOps.wait(fn_h[k])
        sync_hvx_threads(UInt32(tid))
        glm53_stamp(ST_MHC_LOAD)

        var my_units = split_range(tid, count, NUM_COMPUTE_THREADS)
        for k in range(my_units[0], my_units[1]):
            var u = mine[0] + k
            var part = split_range(u // _PARTIAL_WIDTH, vectors, SLICES)
            var x_s = x_v.unsafe_offset(part[0] * _LANES)
            var length = (part[1] - part[0]) * _LANES
            var dot: Float32
            if u % _PARTIAL_WIDTH == _SUM_SQ:
                dot = _slice_dot[True](x_s, x_s, length)
            else:
                dot = _slice_dot[False](
                    x_s, fn_v.unsafe_offset(k * slice_stride), length
                )
            partials_v.unsafe_store(k, dot)
        sync_hvx_threads(UInt32(tid))
        glm53_stamp(ST_MHC_MIX)

        if core > 0 and tid == 0 and count > 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(tid),
                    partials_v.unsafe_bitcast[UInt8](),
                    count * _F32_BYTES,
                    partials.unsafe_offset(mine[0]).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        comptime if MIX_CORES > 1:
            sync_hvx_threads_across_nsps(UInt32(tid), MIX_CORES)

        # Core 0's units come first, so its own partials are in place.
        if core == 0 and tid == 0:
            if mine[1] < UNITS:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        UInt32(tid),
                        partials.unsafe_offset(mine[1]).unsafe_bitcast[UInt8](),
                        (UNITS - mine[1]) * _F32_BYTES,
                        partials_v.unsafe_offset(mine[1]).unsafe_bitcast[
                            UInt8
                        ](),
                        0,
                    )
                )
            if base_h != INVALID_UDMA_HANDLE:
                _ = DMAOps.wait(base_h)
                _ = DMAOps.wait(scale_h)
            _map_epilogue[sinkhorn_iters, hc_eps, rms_norm_eps](
                partials_v,
                SLICES,
                flat_len,
                base_v,
                scale_v,
                pre_v,
                post_v,
                comb_v,
            )
            glm53_stamp(ST_MHC_EPI)
            var pre_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                pre_v.unsafe_bitcast[UInt8](),
                HC_MULT * _F32_BYTES,
                pre.unsafe_bitcast[UInt8](),
                0,
            )
            var post_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                post_v.unsafe_bitcast[UInt8](),
                HC_MULT * _F32_BYTES,
                post.unsafe_bitcast[UInt8](),
                0,
            )
            var comb_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                comb_v.unsafe_bitcast[UInt8](),
                HC_MULT * HC_MULT * _F32_BYTES,
                comb.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(pre_h)
            _ = DMAOps.wait(post_h)
            _ = DMAOps.wait(comb_h)

    if core == NORM_CORE:
        var x_v = vtcm.alloc[Float16](flat_len)
        var weights_v = vtcm.alloc[Float32](HC_MULT)
        var gamma_v = vtcm.alloc[Float16](hidden)
        var collapsed_v = vtcm.alloc[Float16](hidden)
        var normed_v = vtcm.alloc[Float16](hidden)
        if tid == 0:
            var x_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                streams.unsafe_bitcast[UInt8](),
                flat_len * 2,
                x_v.unsafe_bitcast[UInt8](),
                0,
            )
            var weights_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                prev_pre.unsafe_bitcast[UInt8](),
                HC_MULT * _F32_BYTES,
                weights_v.unsafe_bitcast[UInt8](),
                0,
            )
            var gamma_h = DMAOps.submit_linear_copy(
                UInt32(tid),
                gamma.unsafe_bitcast[UInt8](),
                hidden * 2,
                gamma_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(x_h)
            _ = DMAOps.wait(weights_h)
            _ = DMAOps.wait(gamma_h)
        sync_hvx_threads(UInt32(tid))
        var cpart = split_range(tid, hidden // _LANES, NUM_COMPUTE_THREADS)
        _collapse_slice(
            x_v,
            weights_v,
            collapsed_v,
            hidden,
            cpart[0] * _LANES,
            cpart[1] * _LANES,
        )
        sync_hvx_threads(UInt32(tid))
        _rms_norm[multiply_before_cast=False](
            normed_v, collapsed_v, gamma_v, 1, hidden, UInt32(tid), norm_epsilon
        )
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(tid),
                    normed_v.unsafe_bitcast[UInt8](),
                    hidden * 2,
                    normed.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        glm53_stamp(ST_MHC_COLLAPSE)


def mhc_mapping_shifted_norm_decode_kernel[
    num_cores: Int,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    norm_epsilon: Float32,
](
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    hc_fn: Pointer[Float16, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float32, MutUnsafeAnyOrigin],
    hidden: Int,
):
    """Launches `_mhc_shifted_norm_decode`. The body is inlined: an entry
    that only forwards its stack arguments to an out-of-line body can copy
    them with HVX loads on threads that have no HVX context."""
    _mhc_shifted_norm_decode[
        num_cores, sinkhorn_iters, hc_eps, rms_norm_eps, norm_epsilon
    ](
        streams,
        hc_fn,
        base,
        scale,
        prev_pre,
        gamma,
        pre,
        post,
        comb,
        normed,
        partials,
        hidden,
    )


def mhc_mapping_shifted_norm[
    stream_dtype: DType,
    fn_dtype: DType,
    //,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    norm_epsilon: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    streams: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    hc_fn: Pointer[Scalar[fn_dtype], MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    prev_pre: Pointer[Float32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Scalar[stream_dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """`mhc_mapping_shifted`, then the RMS norm of `collapsed` with `gamma`
    (`mo.composite.reduce.rms_norm` with no weight offset, rounded before the
    weight) into `normed [tokens, hidden]`.

    `scratch [tokens, hidden]` takes the collapsed rows, or at one token the
    partial sums the cores exchange: one token runs as one launch of
    `mhc_mapping_shifted_norm_decode_kernel` over `num_cores` NSPs, more as
    `mhc_mapping_shifted` and `rms_norm`."""
    if hidden % _LANES != 0:
        raise Error(
            "mhc_mapping_shifted_norm: hidden must be a multiple of ", _LANES
        )
    comptime partials_bytes = NUM_COMPUTE_THREADS * _PARTIAL_WIDTH * _F32_BYTES
    comptime if stream_dtype == .float16 and fn_dtype == .float16:
        if tokens == 1 and hidden * 2 >= partials_bytes:
            comptime func = mhc_mapping_shifted_norm_decode_kernel[
                num_cores, sinkhorn_iters, hc_eps, rms_norm_eps, norm_epsilon
            ]
            var compiled = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                streams.unsafe_bitcast[Float16](),
                hc_fn.unsafe_bitcast[Float16](),
                base,
                scale,
                prev_pre,
                gamma.unsafe_bitcast[Float16](),
                pre,
                post,
                comb,
                normed.unsafe_bitcast[Float16](),
                scratch.unsafe_bitcast[Float32](),
                hidden,
            )
            return
    mhc_mapping_shifted[
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        rms_norm_eps=rms_norm_eps,
        num_cores=num_cores,
    ](
        streams,
        hc_fn,
        base,
        scale,
        post,
        comb,
        scratch,
        prev_pre,
        pre,
        tokens,
        hidden,
        ctx,
    )
    rms_norm[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=False](
        scratch,
        normed,
        gamma,
        tokens,
        hidden,
        norm_epsilon,
        Scalar[stream_dtype](0),
        ctx,
    )


# ===----------------------------------------------------------------------=== #
# Write-back.
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _write_back_slice[
    single_rounding: Bool = False
](
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    stream: Int,
    hidden: Int,
    begin: Int,
    end: Int,
):
    """Writes `output[begin:end]` of one token's output stream `stream`.

    The roundings and the order of the fp32 sum are the module docstring's,
    lane for lane. With `single_rounding` the output is instead `post * y +
    sum_j comb[j, stream] * streams[j]` in fp32 from the fp32 `post` and
    `comb`, rounded once (the fused `mega_mhc` write-back).
    """
    comptime if single_rounding:
        var post_f = post.unsafe_load(stream)
        var comb_f = StaticTuple[Float32, HC_MULT]()
        comptime for j in range(HC_MULT):
            comb_f[j] = comb.unsafe_load(j * HC_MULT + stream)
        for d in range(begin, end, _LANES):
            var acc = (
                _widen_f16(y.unsafe_load[width=_LANES, alignment=128](d))
                * post_f
            )
            comptime for j in range(HC_MULT):
                acc = (
                    acc
                    + _widen_f16(
                        streams.unsafe_load[width=_LANES, alignment=128](
                            j * hidden + d
                        )
                    )
                    * comb_f[j]
                )
            output.unsafe_store[alignment=128](d, acc.cast[.float16]())
        return
    var post_i = post.unsafe_load(stream).cast[.float16]().cast[.float32]()
    var comb_i = StaticTuple[Float32, HC_MULT]()
    comptime for j in range(HC_MULT):
        comb_i[j] = (
            comb.unsafe_load(j * HC_MULT + stream)
            .cast[.float16]()
            .cast[.float32]()
        )
    for d in range(begin, end, _LANES):
        var placed = (
            _widen_f16(y.unsafe_load[width=_LANES, alignment=128](d)) * post_i
        ).cast[.float16]()
        var acc = SIMD[.float32, _LANES](0)
        comptime for j in range(HC_MULT):
            acc = (
                acc
                + _widen_f16(
                    streams.unsafe_load[width=_LANES, alignment=128](
                        j * hidden + d
                    )
                )
                * comb_i[j]
            )
        var mixed = acc.cast[.float16]()
        output.unsafe_store[alignment=128](
            d, (_widen_f16(placed) + _widen_f16(mixed)).cast[.float16]()
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _write_back_slice_f32(
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    stream: Int,
    hidden: Int,
    begin: Int,
    end: Int,
):
    """The single-rounding `_write_back_slice` for fp32 streams and an fp16
    `y`: the same fp32 sum in the same order, left in fp32."""
    var post_f = post.unsafe_load(stream)
    var comb_f = StaticTuple[Float32, HC_MULT]()
    comptime for j in range(HC_MULT):
        comb_f[j] = comb.unsafe_load(j * HC_MULT + stream)
    for d in range(begin, end, _LANES):
        var acc = (
            _widen_f16(y.unsafe_load[width=_LANES, alignment=128](d)) * post_f
        )
        comptime for j in range(HC_MULT):
            acc = (
                acc
                + streams.unsafe_load[width=_LANES, alignment=128](
                    j * hidden + d
                )
                * comb_f[j]
            )
        output.unsafe_store[alignment=128](d, acc)


@inline(.never)
def mhc_write_back_body[
    dtype: DType, num_cores: Int, single_rounding: Bool = False
](
    streams: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    y: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """One NSP's run of tokens; see the module docstring."""
    comptime assert (
        dtype == .float16
    ), "mhc write-back: the exact HVX widening is fp16's"
    comptime elem_bytes = size_of[dtype]()
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var token_range = split_range(core, tokens, num_cores)
    if token_range[1] <= token_range[0]:
        return
    var flat_len = HC_MULT * hidden

    var vtcm = VTCMAllocator()
    var per_token = (2 * flat_len + hidden) * elem_bytes + (
        HC_MULT + HC_MULT * HC_MULT
    ) * _F32_BYTES
    var budget = vtcm.remaining() - 6 * HVX_VECTOR_SIZE
    var tile = min(_MAX_TILE_TOKENS, budget // per_token)
    var streams_v = vtcm.alloc[Scalar[dtype]](tile * flat_len)
    var y_v = vtcm.alloc[Scalar[dtype]](tile * hidden)
    var out_v = vtcm.alloc[Scalar[dtype]](tile * flat_len)
    var post_v = vtcm.alloc[Float32](tile * HC_MULT)
    var comb_v = vtcm.alloc[Float32](tile * HC_MULT * HC_MULT)

    var t0 = token_range[0]
    while t0 < token_range[1]:
        var n = min(tile, token_range[1] - t0)
        if tid == DMA_THREAD:
            var streams_handle = DMAOps.submit_linear_copy(
                tid,
                streams.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
                n * flat_len * elem_bytes,
                streams_v.unsafe_bitcast[UInt8](),
                0,
            )
            var y_handle = DMAOps.submit_linear_copy(
                tid,
                y.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
                n * hidden * elem_bytes,
                y_v.unsafe_bitcast[UInt8](),
                0,
            )
            var post_handle = DMAOps.submit_linear_copy(
                tid,
                post.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                n * HC_MULT * _F32_BYTES,
                post_v.unsafe_bitcast[UInt8](),
                0,
            )
            var comb_handle = DMAOps.submit_linear_copy(
                tid,
                comb.unsafe_offset(t0 * HC_MULT * HC_MULT).unsafe_bitcast[
                    UInt8
                ](),
                n * HC_MULT * HC_MULT * _F32_BYTES,
                comb_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(streams_handle)
            _ = DMAOps.wait(y_handle)
            _ = DMAOps.wait(post_handle)
            _ = DMAOps.wait(comb_handle)
        sync_threads(tid)

        # Units are slices of (token, output stream) rows of `hidden`
        # outputs; a row is sliced only when there are fewer rows than
        # compute threads.
        if is_compute:
            var rows = n * HC_MULT
            var slices = max(1, NUM_COMPUTE_THREADS // rows)
            var my_units = split_range(
                Int(tid), rows * slices, NUM_COMPUTE_THREADS
            )
            for u in range(my_units[0], my_units[1]):
                var r = u // slices
                var t = r // HC_MULT
                var part = split_range(u % slices, hidden // _LANES, slices)
                _write_back_slice[single_rounding](
                    streams_v.unsafe_offset(t * flat_len).unsafe_bitcast[
                        Float16
                    ](),
                    y_v.unsafe_offset(t * hidden).unsafe_bitcast[Float16](),
                    post_v.unsafe_offset(t * HC_MULT),
                    comb_v.unsafe_offset(t * HC_MULT * HC_MULT),
                    out_v.unsafe_offset(r * hidden).unsafe_bitcast[Float16](),
                    r % HC_MULT,
                    hidden,
                    part[0] * _LANES,
                    part[1] * _LANES,
                )
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    n * flat_len * elem_bytes,
                    output.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


@inline(.never)
def mhc_write_back_f32_body[
    num_cores: Int
](
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """`mhc_write_back_body` with `single_rounding` for fp32 streams and an
    fp16 `y`, one NSP's run of tokens."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var token_range = split_range(core, tokens, num_cores)
    if token_range[1] <= token_range[0]:
        return
    var flat_len = HC_MULT * hidden

    var vtcm = VTCMAllocator()
    var per_token = (
        2 * flat_len * _F32_BYTES
        + hidden * size_of[Float16]()
        + (HC_MULT + HC_MULT * HC_MULT) * _F32_BYTES
    )
    var budget = vtcm.remaining() - 6 * HVX_VECTOR_SIZE
    var tile = min(_MAX_TILE_TOKENS, budget // per_token)
    var streams_v = vtcm.alloc[Float32](tile * flat_len)
    var y_v = vtcm.alloc[Float16](tile * hidden)
    var out_v = vtcm.alloc[Float32](tile * flat_len)
    var post_v = vtcm.alloc[Float32](tile * HC_MULT)
    var comb_v = vtcm.alloc[Float32](tile * HC_MULT * HC_MULT)

    var t0 = token_range[0]
    while t0 < token_range[1]:
        var n = min(tile, token_range[1] - t0)
        if tid == DMA_THREAD:
            var streams_handle = DMAOps.submit_linear_copy(
                tid,
                streams.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
                n * flat_len * _F32_BYTES,
                streams_v.unsafe_bitcast[UInt8](),
                0,
            )
            var y_handle = DMAOps.submit_linear_copy(
                tid,
                y.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
                n * hidden * size_of[Float16](),
                y_v.unsafe_bitcast[UInt8](),
                0,
            )
            var post_handle = DMAOps.submit_linear_copy(
                tid,
                post.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                n * HC_MULT * _F32_BYTES,
                post_v.unsafe_bitcast[UInt8](),
                0,
            )
            var comb_handle = DMAOps.submit_linear_copy(
                tid,
                comb.unsafe_offset(t0 * HC_MULT * HC_MULT).unsafe_bitcast[
                    UInt8
                ](),
                n * HC_MULT * HC_MULT * _F32_BYTES,
                comb_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(streams_handle)
            _ = DMAOps.wait(y_handle)
            _ = DMAOps.wait(post_handle)
            _ = DMAOps.wait(comb_handle)
        sync_threads(tid)

        if is_compute:
            var rows = n * HC_MULT
            var slices = max(1, NUM_COMPUTE_THREADS // rows)
            var my_units = split_range(
                Int(tid), rows * slices, NUM_COMPUTE_THREADS
            )
            for u in range(my_units[0], my_units[1]):
                var r = u // slices
                var t = r // HC_MULT
                var part = split_range(u % slices, hidden // _LANES, slices)
                _write_back_slice_f32(
                    streams_v.unsafe_offset(t * flat_len),
                    y_v.unsafe_offset(t * hidden),
                    post_v.unsafe_offset(t * HC_MULT),
                    comb_v.unsafe_offset(t * HC_MULT * HC_MULT),
                    out_v.unsafe_offset(r * hidden),
                    r % HC_MULT,
                    hidden,
                    part[0] * _LANES,
                    part[1] * _LANES,
                )
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    n * flat_len * _F32_BYTES,
                    output.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


@always_inline
def _load_write_back_tile_f32(
    tid: UInt32,
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    streams_v: Pointer[Float32, MutUnsafeAnyOrigin],
    y_v: Pointer[Float16, MutUnsafeAnyOrigin],
    post_v: Pointer[Float32, MutUnsafeAnyOrigin],
    comb_v: Pointer[Float32, MutUnsafeAnyOrigin],
    t0: Int,
    n: Int,
    hidden: Int,
):
    """Copies the inputs of tokens `[t0, t0 + n)` to VTCM and waits."""
    var flat_len = HC_MULT * hidden
    var streams_h = DMAOps.submit_linear_copy(
        tid,
        streams.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
        n * flat_len * _F32_BYTES,
        streams_v.unsafe_bitcast[UInt8](),
        0,
    )
    var y_h = DMAOps.submit_linear_copy(
        tid,
        y.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
        n * hidden * size_of[Float16](),
        y_v.unsafe_bitcast[UInt8](),
        0,
    )
    var post_h = DMAOps.submit_linear_copy(
        tid,
        post.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
        n * HC_MULT * _F32_BYTES,
        post_v.unsafe_bitcast[UInt8](),
        0,
    )
    var comb_h = DMAOps.submit_linear_copy(
        tid,
        comb.unsafe_offset(t0 * HC_MULT * HC_MULT).unsafe_bitcast[UInt8](),
        n * HC_MULT * HC_MULT * _F32_BYTES,
        comb_v.unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(streams_h)
    _ = DMAOps.wait(y_h)
    _ = DMAOps.wait(post_h)
    _ = DMAOps.wait(comb_h)


@inline(.never)
def mhc_write_back_f32_pipelined_body[
    num_cores: Int
](
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """`mhc_write_back_f32_body` with two sets of VTCM buffers: the DMA thread
    loads the next tile and stores the previous one while the compute threads
    write back the current tile. The values are `mhc_write_back_f32_body`'s.

    The fp32 write-back is DMA-bound, so a tile is at most half of the run:
    a run that fits in one tile is cut in two so that its halves overlap.
    """
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var token_range = split_range(core, tokens, num_cores)
    var count = token_range[1] - token_range[0]
    if count <= 0:
        return
    var flat_len = HC_MULT * hidden

    var vtcm = VTCMAllocator()
    var per_token = (
        2 * flat_len * _F32_BYTES
        + hidden * size_of[Float16]()
        + (HC_MULT + HC_MULT * HC_MULT) * _F32_BYTES
    )
    var budget = vtcm.remaining() - 12 * HVX_VECTOR_SIZE
    var tile = min(
        min(_MAX_TILE_TOKENS, budget // (2 * per_token)), ceildiv(count, 2)
    )
    # Whole vectors, so that the second buffer of each pair starts on one.
    comptime vector_words = HVX_VECTOR_SIZE // _F32_BYTES
    var post_stride = ceildiv(tile * HC_MULT, vector_words) * vector_words
    var comb_stride = (
        ceildiv(tile * HC_MULT * HC_MULT, vector_words) * vector_words
    )
    var streams_v = vtcm.alloc[Float32](2 * tile * flat_len)
    var y_v = vtcm.alloc[Float16](2 * tile * hidden)
    var out_v = vtcm.alloc[Float32](2 * tile * flat_len)
    var post_v = vtcm.alloc[Float32](2 * post_stride)
    var comb_v = vtcm.alloc[Float32](2 * comb_stride)

    var t0 = token_range[0]
    var n = min(tile, count)
    if tid == DMA_THREAD:
        _load_write_back_tile_f32(
            tid,
            streams,
            y,
            post,
            comb,
            streams_v,
            y_v,
            post_v,
            comb_v,
            t0,
            n,
            hidden,
        )
    sync_threads(tid)
    var buf = 0
    var store_h = INVALID_UDMA_HANDLE
    while True:
        var next_t0 = t0 + n
        var next_n = min(tile, token_range[1] - next_t0)
        if is_compute:
            var cur_streams = streams_v.unsafe_offset(buf * tile * flat_len)
            var cur_y = y_v.unsafe_offset(buf * tile * hidden)
            var cur_post = post_v.unsafe_offset(buf * post_stride)
            var cur_comb = comb_v.unsafe_offset(buf * comb_stride)
            var cur_out = out_v.unsafe_offset(buf * tile * flat_len)
            var rows = n * HC_MULT
            var slices = max(1, NUM_COMPUTE_THREADS // rows)
            var my_units = split_range(
                Int(tid), rows * slices, NUM_COMPUTE_THREADS
            )
            for u in range(my_units[0], my_units[1]):
                var r = u // slices
                var t = r // HC_MULT
                var part = split_range(u % slices, hidden // _LANES, slices)
                _write_back_slice_f32(
                    cur_streams.unsafe_offset(t * flat_len),
                    cur_y.unsafe_offset(t * hidden),
                    cur_post.unsafe_offset(t * HC_MULT),
                    cur_comb.unsafe_offset(t * HC_MULT * HC_MULT),
                    cur_out.unsafe_offset(r * hidden),
                    r % HC_MULT,
                    hidden,
                    part[0] * _LANES,
                    part[1] * _LANES,
                )
        elif tid == DMA_THREAD:
            if next_n > 0:
                var nb = 1 - buf
                _load_write_back_tile_f32(
                    tid,
                    streams,
                    y,
                    post,
                    comb,
                    streams_v.unsafe_offset(nb * tile * flat_len),
                    y_v.unsafe_offset(nb * tile * hidden),
                    post_v.unsafe_offset(nb * post_stride),
                    comb_v.unsafe_offset(nb * comb_stride),
                    next_t0,
                    next_n,
                    hidden,
                )
            # The next tile's compute writes the buffer this store reads.
            if store_h != INVALID_UDMA_HANDLE:
                _ = DMAOps.wait(store_h)
        sync_threads(tid)
        if tid == DMA_THREAD:
            store_h = DMAOps.submit_linear_copy(
                tid,
                out_v.unsafe_offset(buf * tile * flat_len).unsafe_bitcast[
                    UInt8
                ](),
                n * flat_len * _F32_BYTES,
                output.unsafe_offset(t0 * flat_len).unsafe_bitcast[UInt8](),
                0,
            )
        if next_n <= 0:
            break
        t0 = next_t0
        n = next_n
        buf = 1 - buf
    if tid == DMA_THREAD:
        _ = DMAOps.wait(store_h)


# ===----------------------------------------------------------------------=== #
# Decode write-back: on every core but core 0, beside the all-reduce.
# ===----------------------------------------------------------------------=== #


@always_inline
def _write_back_cores[num_cores: Int]() -> Tuple[Int, Int]:
    """The first core of the decode write-back and how many cores share it:
    every core but core 0, which runs the all-reduce of the write-back's
    `y`."""
    var cores = min(num_cores, Int(npu_num_cores()))
    if cores > 1:
        return (1, cores - 1)
    return (0, 1)


struct _WriteBackSlice:
    """One decode write-back core's share of `hidden` and its VTCM, from the
    allocator's base: the input streams' slices, the mapping words (a line
    each: `mix`, `base`, `scale`, `post`, `comb`), the `y` slice and the
    output streams' slices. Both halves of the write-back build it alike, so
    the second finds what the first left."""

    var begin: Int
    var count: Int
    var stride: Int
    var _streams: Int
    var _words: Int
    var _y: Int
    var _out: Int

    def __init__(out self, hidden: Int, worker: Int, workers: Int):
        var vectors = hidden // _LANES
        var part = split_range(worker, vectors, workers)
        self.begin = part[0] * _LANES
        self.count = (part[1] - part[0]) * _LANES
        self.stride = ceildiv(vectors, workers) * _LANES
        var vtcm = VTCMAllocator()
        self._streams = Int(vtcm.alloc[Float16](HC_MULT * self.stride))
        self._words = Int(vtcm.alloc[Float32](_WORD_LINES * _LINE_WORDS))
        self._y = Int(vtcm.alloc[Float16](self.stride))
        self._out = Int(vtcm.alloc[Float16](HC_MULT * self.stride))

    def streams(self) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return Pointer[Float16, MutUnsafeAnyOrigin](
            unsafe_from_address=self._streams
        )

    def word_line(self, line: Int) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        """Line `line` of the mapping words: `mix`, `base`, `scale`, `post`,
        `comb`."""
        return Pointer[Float32, MutUnsafeAnyOrigin](
            unsafe_from_address=self._words
        ).unsafe_offset(line * _LINE_WORDS)

    def y(self) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return Pointer[Float16, MutUnsafeAnyOrigin](unsafe_from_address=self._y)

    def out(self) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return Pointer[Float16, MutUnsafeAnyOrigin](
            unsafe_from_address=self._out
        )


@always_inline
def _load_mix_words(
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    words: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Brings a site's `mix`, `base` and `scale` into lines 0 to 2 of
    `words`, from thread 0, and waits."""
    var mix_h = DMAOps.submit_linear_copy(
        UInt32(0),
        mix.unsafe_bitcast[UInt8](),
        MIX_WIDTH * _F32_BYTES,
        words.unsafe_bitcast[UInt8](),
        0,
    )
    var base_h = DMAOps.submit_linear_copy(
        UInt32(0),
        base.unsafe_bitcast[UInt8](),
        MIX_WIDTH * _F32_BYTES,
        words.unsafe_offset(_LINE_WORDS).unsafe_bitcast[UInt8](),
        0,
    )
    var scale_h = DMAOps.submit_linear_copy(
        UInt32(0),
        scale.unsafe_bitcast[UInt8](),
        3 * _F32_BYTES,
        words.unsafe_offset(2 * _LINE_WORDS).unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(mix_h)
    _ = DMAOps.wait(base_h)
    _ = DMAOps.wait(scale_h)


@always_inline
def _map_post_comb_words[
    sinkhorn_iters: Int, hc_eps: Float32
](words: Pointer[Float32, MutUnsafeAnyOrigin]):
    """`_map_post_comb` from lines 0 to 2 of `words` into lines 3 and 4."""
    _map_post_comb[sinkhorn_iters](
        words,
        words.unsafe_offset(_LINE_WORDS),
        words.unsafe_offset(2 * _LINE_WORDS),
        words.unsafe_offset(3 * _LINE_WORDS),
        words.unsafe_offset(4 * _LINE_WORDS),
        hc_eps,
    )


@inline(.never)
def mhc_post_comb_decode_body[
    num_cores: Int, sinkhorn_iters: Int, hc_eps: Float32
](
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """`post` and `comb` of a site that `mhc_mapping_decode_body` ran with
    `defer_post_comb`, from its `mix`, on the first write-back core's thread 0
    while core 0 runs the all-reduce after the site; for a write-back on core
    0 (`write_back_first`) after it."""
    var first = _write_back_cores[num_cores]()[0]
    if Int(npu_core_idx()) != first or Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var words = vtcm.alloc[Float32](_WORD_LINES * _LINE_WORDS)
    _load_mix_words(mix, base, scale, words)
    _map_post_comb_words[sinkhorn_iters, hc_eps](words)
    _syncht()
    var post_h = DMAOps.submit_linear_copy(
        UInt32(0),
        words.unsafe_offset(3 * _LINE_WORDS).unsafe_bitcast[UInt8](),
        HC_MULT * _F32_BYTES,
        post.unsafe_bitcast[UInt8](),
        0,
    )
    var comb_h = DMAOps.submit_linear_copy(
        UInt32(0),
        words.unsafe_offset(4 * _LINE_WORDS).unsafe_bitcast[UInt8](),
        HC_MULT * HC_MULT * _F32_BYTES,
        comb.unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(post_h)
    _ = DMAOps.wait(comb_h)
    glm53_stamp(ST_MHC_DEFER)


@inline(.never)
def mhc_write_back_prep_body[
    num_cores: Int, sinkhorn_iters: Int, hc_eps: Float32
](
    streams: Pointer[Float16, MutUnsafeAnyOrigin],
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    hidden: Int,
):
    """The first half of `mhc_write_back_decode_body`, on its cores while
    core 0 runs the all-reduce of `y`: thread 0 fetches the core's slice of
    the input streams (one strided transfer: a transfer costs about a
    microsecond of the core's DMA whatever its size) and maps the site's
    `mix` (`mhc_mapping_decode_body` with `defer_post_comb`) to `post` and
    `comb`, the same values on every core."""
    var cores = _write_back_cores[num_cores]()
    var worker = Int(npu_core_idx()) - cores[0]
    var tid = Int(npu_thread_idx())
    if worker < 0 or worker >= cores[1] or tid >= NUM_COMPUTE_THREADS:
        return
    var sl = _WriteBackSlice(hidden, worker, cores[1])
    if tid == 0:
        var streams_h = INVALID_UDMA_HANDLE
        if sl.count > 0:
            streams_h = DMAOps.submit_2d_unsafe(
                UInt32(0),
                streams.unsafe_offset(sl.begin).unsafe_bitcast[UInt8](),
                sl.streams().unsafe_bitcast[UInt8](),
                UInt32(HC_MULT),
                UInt32(sl.count * 2),
                UInt32(sl.stride * 2),
                UInt32(hidden * 2),
                True,
                0,
            )
        _load_mix_words(mix, base, scale, sl.word_line(0))
        _map_post_comb_words[sinkhorn_iters, hc_eps](sl.word_line(0))
        if streams_h != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(streams_h)
        glm53_stamp(ST_MHC_DEFER)
    sync_hvx_threads(UInt32(tid))


@inline(.never)
def mhc_write_back_decode_body[
    num_cores: Int
](
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
):
    """`mhc_write_back_body` for the one token of a decode launch, over every
    core but core 0, after `mhc_write_back_prep_body`: each core takes a slice
    of `hidden` and thread `t` writes output stream `t` of it, thread 0 moving
    the slices in and out. The values are `mhc_write_back_body`'s, element
    for element."""
    var cores = _write_back_cores[num_cores]()
    var worker = Int(npu_core_idx()) - cores[0]
    var tid = Int(npu_thread_idx())
    if worker < 0 or worker >= cores[1] or tid >= NUM_COMPUTE_THREADS:
        return
    var sl = _WriteBackSlice(hidden, worker, cores[1])
    if sl.count == 0:
        return
    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                y.unsafe_offset(sl.begin).unsafe_bitcast[UInt8](),
                sl.count * 2,
                sl.y().unsafe_bitcast[UInt8](),
                0,
            )
        )
    sync_hvx_threads(UInt32(tid))
    comptime for j in range(HC_MULT):
        if j % NUM_COMPUTE_THREADS == tid:
            _write_back_slice(
                sl.streams(),
                sl.y(),
                sl.word_line(3),
                sl.word_line(4),
                sl.out().unsafe_offset(j * sl.stride),
                j,
                sl.stride,
                0,
                sl.count,
            )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(0),
                sl.out().unsafe_bitcast[UInt8](),
                output.unsafe_offset(sl.begin).unsafe_bitcast[UInt8](),
                UInt32(HC_MULT),
                UInt32(sl.count * 2),
                UInt32(hidden * 2),
                UInt32(sl.stride * 2),
                True,
                0,
            )
        )


def mhc_write_back_kernel[
    dtype: DType, num_cores: Int, single_rounding: Bool = False
](
    streams: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    y: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """Launches `mhc_write_back_body`."""
    mhc_write_back_body[dtype, num_cores, single_rounding](
        streams, y, post, comb, output, tokens, hidden
    )


def mhc_write_back[
    dtype: DType,
    //,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    single_rounding: Bool = False,
](
    streams: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    y: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """Launches `mhc_write_back_kernel` over `num_cores` NSPs."""
    if hidden % _LANES != 0:
        raise Error("mhc_write_back: hidden must be a multiple of ", _LANES)
    comptime func = mhc_write_back_kernel[dtype, num_cores, single_rounding]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        streams,
        y,
        post,
        comb,
        output,
        tokens,
        hidden,
    )


def mhc_write_back_f32_kernel[
    num_cores: Int
](
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
):
    """Launches `mhc_write_back_f32_body`, pipelined on aic200."""
    comptime if is_aic200():
        mhc_write_back_f32_pipelined_body[num_cores](
            streams, y, post, comb, output, tokens, hidden
        )
    else:
        mhc_write_back_f32_body[num_cores](
            streams, y, post, comb, output, tokens, hidden
        )


def mhc_write_back_f32[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    streams: Pointer[Float32, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    ctx: DeviceContext,
) raises:
    """Launches `mhc_write_back_f32_kernel` over `num_cores` NSPs: the
    single-rounding write-back of fp32 streams with an fp16 `y`."""
    if hidden % _LANES != 0:
        raise Error("mhc_write_back_f32: hidden must be a multiple of ", _LANES)
    comptime func = mhc_write_back_f32_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        streams,
        y,
        post,
        comb,
        output,
        tokens,
        hidden,
    )


# ===----------------------------------------------------------------------=== #
# Gates.
# ===----------------------------------------------------------------------=== #

comptime _GATES_TILE_TOKENS: Int = 256
"""Tokens of `mix` an NSP holds in VTCM at once."""


@inline(.never)
def mhc_gates_body[
    num_cores: Int, sinkhorn_iters: Int
](
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hc_eps: Float32,
):
    """Computes `pre`, `post`, and `comb` for one NSP's run of tokens
    from the `mix` of each token,
    with the `_map_pre` and `_map_post_comb` of the mapping.
    Tokens within a tile are dealt to the compute threads in contiguous runs.
    """
    var core = npu_core_idx()
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var token_range = split_range(core, tokens, num_cores)
    if token_range[1] <= token_range[0]:
        return

    var vtcm = VTCMAllocator()
    var base_v = vtcm.alloc[Float32](MIX_WIDTH)
    var scale_v = vtcm.alloc[Float32](3)
    comptime per_token = (
        MIX_WIDTH + 2 * HC_MULT + HC_MULT * HC_MULT
    ) * _F32_BYTES
    # Leaves room to align the four buffers below.
    # A token takes 192 bytes and VTCM has at least 8 MiB, so `tile` is never 0.
    var budget = vtcm.remaining() - 4 * HVX_VECTOR_SIZE
    var tile = min(_GATES_TILE_TOKENS, budget // per_token)
    var mix_v = vtcm.alloc[Float32](tile * MIX_WIDTH)
    var pre_v = vtcm.alloc[Float32](tile * HC_MULT)
    var post_v = vtcm.alloc[Float32](tile * HC_MULT)
    var comb_v = vtcm.alloc[Float32](tile * HC_MULT * HC_MULT)

    if tid == DMA_THREAD:
        var base_handle = DMAOps.submit_linear_copy(
            tid,
            base.unsafe_bitcast[UInt8](),
            MIX_WIDTH * _F32_BYTES,
            base_v.unsafe_bitcast[UInt8](),
            0,
        )
        var scale_handle = DMAOps.submit_linear_copy(
            tid,
            scale.unsafe_bitcast[UInt8](),
            3 * _F32_BYTES,
            scale_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(base_handle)
        _ = DMAOps.wait(scale_handle)

    var t0 = token_range[0]
    while t0 < token_range[1]:
        var n = min(tile, token_range[1] - t0)
        # SAFETY: Rows `[t0, t0 + n)` lie in the range of this core
        # in the packed `mix`, and `n <= tile` rows fit in `mix_v`.
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    mix.unsafe_offset(t0 * MIX_WIDTH).unsafe_bitcast[UInt8](),
                    n * MIX_WIDTH * _F32_BYTES,
                    mix_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)

        if is_compute:
            var my_tokens = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            # SAFETY: The thread ranges split `[0, n)`, with `n <= tile`,
            # so every row offset stays inside the scratch buffers.
            for t in range(my_tokens[0], my_tokens[1]):
                var gates = mix_v.unsafe_offset(t * MIX_WIDTH)
                _map_pre(
                    gates,
                    base_v,
                    scale_v,
                    pre_v.unsafe_offset(t * HC_MULT),
                    hc_eps,
                )
                _map_post_comb[sinkhorn_iters](
                    gates,
                    base_v,
                    scale_v,
                    post_v.unsafe_offset(t * HC_MULT),
                    comb_v.unsafe_offset(t * HC_MULT * HC_MULT),
                    hc_eps,
                )
        sync_threads(tid)

        # SAFETY: Rows `[t0, t0 + n)` lie in the range of this core
        # in the packed outputs.
        # The barrier above makes the scratch rows ready.
        # No thread writes them again before the next tile's input barrier,
        # which the DMA thread reaches only after these copies finish.
        if tid == DMA_THREAD:
            var pre_handle = DMAOps.submit_linear_copy(
                tid,
                pre_v.unsafe_bitcast[UInt8](),
                n * HC_MULT * _F32_BYTES,
                pre.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                0,
            )
            var post_handle = DMAOps.submit_linear_copy(
                tid,
                post_v.unsafe_bitcast[UInt8](),
                n * HC_MULT * _F32_BYTES,
                post.unsafe_offset(t0 * HC_MULT).unsafe_bitcast[UInt8](),
                0,
            )
            var comb_handle = DMAOps.submit_linear_copy(
                tid,
                comb_v.unsafe_bitcast[UInt8](),
                n * HC_MULT * HC_MULT * _F32_BYTES,
                comb.unsafe_offset(t0 * HC_MULT * HC_MULT).unsafe_bitcast[
                    UInt8
                ](),
                0,
            )
            _ = DMAOps.wait(pre_handle)
            _ = DMAOps.wait(post_handle)
            _ = DMAOps.wait(comb_handle)
        t0 += n


def mhc_gates_kernel[
    num_cores: Int, sinkhorn_iters: Int
](
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hc_eps: Float32,
):
    """Launches `mhc_gates_body`."""
    mhc_gates_body[num_cores, sinkhorn_iters](
        mix, base, scale, pre, post, comb, tokens, hc_eps
    )


def mhc_gates[
    num_cores: Int = DRAGONFLY_NUM_CORES, sinkhorn_iters: Int = 20
](
    mix: Pointer[Float32, MutUnsafeAnyOrigin],
    base: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Pointer[Float32, MutUnsafeAnyOrigin],
    pre: Pointer[Float32, MutUnsafeAnyOrigin],
    post: Pointer[Float32, MutUnsafeAnyOrigin],
    comb: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hc_eps: Float32,
    ctx: DeviceContext,
) raises:
    """Launches `mhc_gates_kernel` over `num_cores` NSPs.

    Each pointer covers a packed fp32 device buffer:
    `mix [tokens, MIX_WIDTH]`, `base [MIX_WIDTH]` and `scale [3]` in,
    `pre [tokens, 4]`, `post [tokens, 4]` and `comb [tokens, 16]` out.
    """
    comptime assert sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1"
    # A launch needs one backed buffer,
    # so a step with no tokens returns before it, as the GPU op does.
    if tokens == 0:
        return
    comptime func = mhc_gates_kernel[num_cores, sinkhorn_iters]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        mix,
        base,
        scale,
        pre,
        post,
        comb,
        tokens,
        hc_eps,
    )


# ===----------------------------------------------------------------------=== #
# Registrations.
# ===----------------------------------------------------------------------=== #


@always_inline
def _tensor_ptr[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@extensibility.register("hyper_connection.glm53.mhc.mapping", DRAGONFLY)
struct Glm53MhcMapping:
    """One mHC site's mapping: `post`, `comb` and the collapsed sequence.

    Outputs `post [tokens, 4]` fp32, `comb [tokens, 4, 4]` fp32 (the write-back
    contracts its first stream axis) and `collapsed [tokens, hidden]` in the
    streams' dtype; inputs `streams [tokens, 4, hidden]`, `fn [24, 4 * hidden]`,
    `base [24]` fp32 and `scale [3]` fp32. The block's input layernorm is not
    folded in; the caller applies it to `collapsed`.
    """

    @staticmethod
    def execute[
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
    ](
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        collapsed: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        hc_fn: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(hc_fn), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(collapsed), TileTensorable)
        comptime stream_dtype = type_of(collapsed).dtype
        comptime fn_dtype = type_of(hc_fn).dtype
        comptime assert type_of(post).dtype == .float32
        comptime assert type_of(comb).dtype == .float32
        comptime assert type_of(streams).dtype == stream_dtype
        comptime assert type_of(base).dtype == .float32
        comptime assert type_of(scale).dtype == .float32
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 3
        comptime assert type_of(collapsed).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(hc_fn).rank == 2
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "hyper_connection.glm53.mhc.mapping: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1"
        var tokens = Int(streams.shape()[0].value())
        var hidden = Int(streams.shape()[2].value())
        if Int(streams.shape()[1].value()) != HC_MULT:
            raise Error(
                "hyper_connection.glm53.mhc.mapping: streams must be [T, 4,"
                " hidden]"
            )
        if (
            Int(hc_fn.shape()[0].value()) != MIX_WIDTH
            or Int(hc_fn.shape()[1].value()) != HC_MULT * hidden
        ):
            raise Error(
                "hyper_connection.glm53.mhc.mapping: fn must be [24, 4 *"
                " hidden]"
            )
        if (
            Int(base.shape()[0].value()) != MIX_WIDTH
            or Int(scale.shape()[0].value()) != 3
        ):
            raise Error(
                "hyper_connection.glm53.mhc.mapping: base must be [24],"
                " scale [3]"
            )
        if (
            Int(post.shape()[0].value()) != tokens
            or Int(post.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[0].value()) != tokens
            or Int(comb.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[2].value()) != HC_MULT
            or Int(collapsed.shape()[0].value()) != tokens
            or Int(collapsed.shape()[1].value()) != hidden
        ):
            raise Error(
                "hyper_connection.glm53.mhc.mapping: outputs must be post [T,"
                " 4], comb [T, 4, 4], collapsed [T, hidden]"
            )
        var streams_ptr = (
            streams.to_tile_tensor[stream_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var hc_fn_ptr = (
            hc_fn.to_tile_tensor[fn_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var base_ptr = (
            base.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var scale_ptr = (
            scale.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var post_ptr = (
            post.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var comb_ptr = (
            comb.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var collapsed_ptr = (
            collapsed.to_tile_tensor[stream_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        mhc_mapping[
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
            rms_norm_eps=rms_norm_eps,
        ](
            streams_ptr,
            hc_fn_ptr,
            base_ptr,
            scale_ptr,
            post_ptr,
            comb_ptr,
            collapsed_ptr,
            tokens,
            hidden,
            ctx,
        )


@extensibility.register("hyper_connection.glm53.mhc.mapping_shifted", DRAGONFLY)
struct MhcMappingShifted:
    """One mHC site's shifted (single-pass) mapping: this site's `pre`,
    `post` and `comb`, and the streams collapsed with the `pre` an earlier
    site computed.

    Outputs `pre [tokens, 4]`, `post [tokens, 4]` and `comb [tokens, 4, 4]`
    fp32 and `collapsed [tokens, hidden]` in the streams' dtype; inputs
    `streams [tokens, 4, hidden]`, `fn [24, 4 * hidden]`, `base [24]` fp32,
    `scale [3]` fp32 and `prev_pre [tokens, 4]` fp32. `collapsed` is
    `sum_i prev_pre[i] * streams[i]` in fp32, rounded once; the caller
    applies the input layernorm.
    """

    @staticmethod
    def execute[
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
    ](
        pre: Some[Output & Tensor],
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        collapsed: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        hc_fn: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        prev_pre: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "hyper_connection.glm53.mhc.mapping_shifted"
        comptime stream_dtype = type_of(collapsed).dtype
        comptime fn_dtype = type_of(hc_fn).dtype
        comptime assert type_of(streams).dtype == stream_dtype
        comptime assert type_of(pre).dtype == .float32
        comptime assert type_of(post).dtype == .float32
        comptime assert type_of(comb).dtype == .float32
        comptime assert type_of(base).dtype == .float32
        comptime assert type_of(scale).dtype == .float32
        comptime assert type_of(prev_pre).dtype == .float32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1"
        var tokens = Int(streams.shape()[0].value())
        var hidden = Int(streams.shape()[2].value())
        if Int(streams.shape()[1].value()) != HC_MULT:
            raise Error(name, ": streams must be [T, 4, hidden]")
        if (
            Int(hc_fn.shape()[0].value()) != MIX_WIDTH
            or Int(hc_fn.shape()[1].value()) != HC_MULT * hidden
        ):
            raise Error(name, ": fn must be [24, 4 * hidden]")
        if (
            Int(base.shape()[0].value()) != MIX_WIDTH
            or Int(scale.shape()[0].value()) != 3
        ):
            raise Error(name, ": base must be [24], scale [3]")
        if (
            Int(prev_pre.shape()[0].value()) != tokens
            or Int(prev_pre.shape()[1].value()) != HC_MULT
            or Int(pre.shape()[0].value()) != tokens
            or Int(pre.shape()[1].value()) != HC_MULT
            or Int(post.shape()[0].value()) != tokens
            or Int(post.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[0].value()) != tokens
            or Int(comb.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[2].value()) != HC_MULT
            or Int(collapsed.shape()[0].value()) != tokens
            or Int(collapsed.shape()[1].value()) != hidden
        ):
            raise Error(
                name,
                (
                    ": prev_pre, pre and post must be [T, 4], comb [T, 4, 4],"
                    " collapsed [T, hidden]"
                ),
            )
        mhc_mapping_shifted[
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
            rms_norm_eps=rms_norm_eps,
        ](
            _tensor_ptr[stream_dtype, 3](streams),
            _tensor_ptr[fn_dtype, 2](hc_fn),
            _tensor_ptr[.float32, 1](base),
            _tensor_ptr[.float32, 1](scale),
            _tensor_ptr[.float32, 2](post),
            _tensor_ptr[.float32, 3](comb),
            _tensor_ptr[stream_dtype, 2](collapsed),
            _tensor_ptr[.float32, 2](prev_pre),
            _tensor_ptr[.float32, 2](pre),
            tokens,
            hidden,
            ctx,
        )


@extensibility.register("hyper_connection.mhc.mapping_shifted_norm", DRAGONFLY)
struct MhcMappingShiftedNorm:
    """`hyper_connection.glm53.mhc.mapping_shifted` with the RMS norm of
    `collapsed` fused in (`mo.composite.reduce.rms_norm` with no weight
    offset, rounded before the weight): one launch for a decode token.

    Outputs `pre [tokens, 4]`, `post [tokens, 4]` and `comb [tokens, 4, 4]`
    fp32, `normed [tokens, hidden]` and `scratch [tokens, hidden]` in the
    streams' dtype; inputs `streams [tokens, 4, hidden]`, `fn [24, 4 *
    hidden]`, `base [24]` and `scale [3]` fp32, `prev_pre [tokens, 4]` fp32
    and `gamma [hidden]` in the streams' dtype. `scratch` holds the collapsed
    rows, or at one token the partial sums the cores exchange.
    """

    @staticmethod
    def execute[
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
        norm_epsilon: Float32 = 1e-5,
    ](
        pre: Some[Output & Tensor],
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        normed: Some[Output & Tensor],
        scratch: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        hc_fn: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        prev_pre: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "hyper_connection.mhc.mapping_shifted_norm"
        comptime stream_dtype = type_of(normed).dtype
        comptime fn_dtype = type_of(hc_fn).dtype
        comptime assert type_of(streams).dtype == stream_dtype
        comptime assert type_of(scratch).dtype == stream_dtype
        comptime assert type_of(gamma).dtype == stream_dtype
        comptime assert type_of(pre).dtype == .float32
        comptime assert type_of(post).dtype == .float32
        comptime assert type_of(comb).dtype == .float32
        comptime assert type_of(base).dtype == .float32
        comptime assert type_of(scale).dtype == .float32
        comptime assert type_of(prev_pre).dtype == .float32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1"
        var tokens = Int(streams.shape()[0].value())
        var hidden = Int(streams.shape()[2].value())
        if Int(streams.shape()[1].value()) != HC_MULT:
            raise Error(name, ": streams must be [T, 4, hidden]")
        if (
            Int(hc_fn.shape()[0].value()) != MIX_WIDTH
            or Int(hc_fn.shape()[1].value()) != HC_MULT * hidden
        ):
            raise Error(name, ": fn must be [24, 4 * hidden]")
        if (
            Int(base.shape()[0].value()) != MIX_WIDTH
            or Int(scale.shape()[0].value()) != 3
            or Int(gamma.shape()[0].value()) != hidden
        ):
            raise Error(name, ": base must be [24], scale [3], gamma [hidden]")
        if (
            Int(prev_pre.shape()[0].value()) != tokens
            or Int(prev_pre.shape()[1].value()) != HC_MULT
            or Int(pre.shape()[0].value()) != tokens
            or Int(pre.shape()[1].value()) != HC_MULT
            or Int(post.shape()[0].value()) != tokens
            or Int(post.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[0].value()) != tokens
            or Int(comb.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[2].value()) != HC_MULT
            or Int(normed.shape()[0].value()) != tokens
            or Int(normed.shape()[1].value()) != hidden
            or Int(scratch.shape()[0].value()) != tokens
            or Int(scratch.shape()[1].value()) != hidden
        ):
            raise Error(
                name,
                (
                    ": prev_pre, pre and post must be [T, 4], comb [T, 4, 4],"
                    " normed and scratch [T, hidden]"
                ),
            )
        mhc_mapping_shifted_norm[
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
            rms_norm_eps=rms_norm_eps,
            norm_epsilon=norm_epsilon,
        ](
            _tensor_ptr[stream_dtype, 3](streams),
            _tensor_ptr[fn_dtype, 2](hc_fn),
            _tensor_ptr[.float32, 1](base),
            _tensor_ptr[.float32, 1](scale),
            _tensor_ptr[.float32, 2](prev_pre),
            _tensor_ptr[stream_dtype, 1](gamma),
            _tensor_ptr[.float32, 2](pre),
            _tensor_ptr[.float32, 2](post),
            _tensor_ptr[.float32, 3](comb),
            _tensor_ptr[stream_dtype, 2](normed),
            _tensor_ptr[stream_dtype, 2](scratch),
            tokens,
            hidden,
            ctx,
        )


@extensibility.register("hyper_connection.glm53.mhc.write_back", DRAGONFLY)
struct Glm53MhcWriteBack:
    """One mHC site's write-back: `streams' = post * y + comb^T @ streams`.

    Output `[tokens, 4, hidden]` in the streams' dtype; inputs `streams
    [tokens, 4, hidden]`, `y [tokens, hidden]` (same dtype), `post
    [tokens, 4]` fp32 and `comb [tokens, 4, 4]` fp32, as the mapping
    returned them. With `single_rounding` the sum is fp32 from the fp32
    `post` and `comb`, rounded once (the fused `mega_mhc` write-back);
    without it each term is rounded as `glm5_next` evaluates it.

    fp32 streams take an fp16 `y` and need `single_rounding`.
    With `skip_empty`, a step with no tokens returns before the launch.
    """

    @staticmethod
    def execute[
        single_rounding: Bool = False,
        op_name: StaticString = "hyper_connection.glm53.mhc.write_back",
        skip_empty: Bool = False,
    ](
        output: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        y: Some[Input & Tensor],
        post: Some[Input & Tensor],
        comb: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(streams).dtype == dtype
        comptime if dtype == .float32:
            comptime assert (
                type_of(y).dtype == .float16
            ), "mhc write-back: fp32 streams take an fp16 y"
            comptime assert (
                single_rounding
            ), "mhc write-back: fp32 streams round once"
        else:
            comptime assert type_of(y).dtype == dtype
        comptime assert type_of(post).dtype == .float32
        comptime assert type_of(comb).dtype == .float32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(y).rank == 2
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                op_name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var tokens = Int(streams.shape()[0].value())
        var hidden = Int(streams.shape()[2].value())
        if Int(streams.shape()[1].value()) != HC_MULT:
            raise Error(op_name, ": streams must be [T, 4, hidden]")
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(
                streams.shape()[i].value()
            ):
                raise Error(op_name, ": output must match streams")
        if (
            Int(y.shape()[0].value()) != tokens
            or Int(y.shape()[1].value()) != hidden
        ):
            raise Error(op_name, ": y must be [T, hidden]")
        if (
            Int(post.shape()[0].value()) != tokens
            or Int(post.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[0].value()) != tokens
            or Int(comb.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[2].value()) != HC_MULT
        ):
            raise Error(op_name, ": post must be [T, 4], comb [T, 4, 4]")
        # A launch needs one backed buffer,
        # so a step with no tokens returns before it, as the GPU op does.
        comptime if skip_empty:
            if tokens == 0:
                return
        comptime if dtype == .float32:
            mhc_write_back_f32(
                _tensor_ptr[.float32, 3](streams),
                _tensor_ptr[.float16, 2](y),
                _tensor_ptr[.float32, 2](post),
                _tensor_ptr[.float32, 3](comb),
                _tensor_ptr[.float32, 3](output),
                tokens,
                hidden,
                ctx,
            )
        else:
            var streams_ptr = (
                streams.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var y_ptr = (
                y.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var post_ptr = (
                post.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var comb_ptr = (
                comb.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var output_ptr = (
                output.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            mhc_write_back[single_rounding=single_rounding](
                streams_ptr,
                y_ptr,
                post_ptr,
                comb_ptr,
                output_ptr,
                tokens,
                hidden,
                ctx,
            )


@extensibility.register("hyper_connection.gates", DRAGONFLY)
struct MhcGates:
    """The stock `hyper_connection.gates` op:
    `pre`, `post`, and `comb` of one mHC site from its projection.

    Outputs `pre [tokens, 4]`, `post [tokens, 4]`,
    and `comb [tokens, 16]` (row-major),
    inputs `hc_proj [tokens, 24]` (the RMS-scaled `mix`),
    `base [24]`, and `scale [3]`, all fp32, and the runtime scalar `hc_eps`.
    The operands are those of the GPU op.
    """

    @staticmethod
    def execute[
        hc_mult: Int,
        hc_sinkhorn_iters: Int,
    ](
        pre: Some[Output & Tensor],
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        hc_proj: Some[Input & Tensor],
        pre_post_comb_b: Some[Input & Tensor],
        pre_post_comb_scale: Some[Input & Tensor],
        hc_eps: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert (
            hc_mult == HC_MULT
        ), "hyper_connection.gates on QAIC: only hc_mult 4 is compiled"
        comptime assert (
            hc_sinkhorn_iters >= 1
        ), "hyper_connection.gates on QAIC: hc_sinkhorn_iters must be >= 1"
        comptime assert conforms_to(type_of(pre), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(hc_proj), TileTensorable)
        comptime assert conforms_to(type_of(pre_post_comb_b), TileTensorable)
        comptime assert conforms_to(
            type_of(pre_post_comb_scale), TileTensorable
        )
        comptime assert type_of(pre).dtype == .float32
        comptime assert type_of(post).dtype == .float32
        comptime assert type_of(comb).dtype == .float32
        comptime assert type_of(hc_proj).dtype == .float32
        comptime assert type_of(pre_post_comb_b).dtype == .float32
        comptime assert type_of(pre_post_comb_scale).dtype == .float32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "hyper_connection.gates: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var tokens = Int(hc_proj.shape()[0].value())
        if (
            Int(hc_proj.shape()[1].value()) != MIX_WIDTH
            or Int(pre_post_comb_b.shape()[0].value()) != MIX_WIDTH
            or Int(pre_post_comb_scale.shape()[0].value()) != 3
        ):
            raise Error(
                "hyper_connection.gates: hc_proj must be [T, 24], bias [24],"
                " scale [3]"
            )
        if (
            Int(pre.shape()[0].value()) != tokens
            or Int(pre.shape()[1].value()) != HC_MULT
            or Int(post.shape()[0].value()) != tokens
            or Int(post.shape()[1].value()) != HC_MULT
            or Int(comb.shape()[0].value()) != tokens
            or Int(comb.shape()[1].value()) != HC_MULT * HC_MULT
        ):
            raise Error(
                "hyper_connection.gates: outputs must be pre [T, 4], post [T,"
                " 4], comb [T, 16]"
            )
        mhc_gates[sinkhorn_iters=hc_sinkhorn_iters](
            _tensor_ptr[.float32, 2](hc_proj),
            _tensor_ptr[.float32, 1](pre_post_comb_b),
            _tensor_ptr[.float32, 1](pre_post_comb_scale),
            _tensor_ptr[.float32, 2](pre),
            _tensor_ptr[.float32, 2](post),
            _tensor_ptr[.float32, 2](comb),
            tokens,
            hc_eps,
            ctx,
        )


@extensibility.register("hyper_connection.mhc.post", DRAGONFLY)
struct MhcPost:
    """The stock `hyper_connection.mhc.post` op,
    on the write-back with `single_rounding`.

    The operands are those of the GPU op:
    `streams [tokens, 4, hidden]` and `y [tokens, hidden]` fp16,
    `post [tokens, 4]` and `comb [tokens, 4, 4]` fp32,
    and the output like `streams`,
    the fp32 `post * y + comb^T @ streams` rounded once.
    """

    @staticmethod
    def execute[
        hc_mult: Int,
        hidden_size: Int,
    ](
        output: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        y: Some[Input & Tensor],
        post: Some[Input & Tensor],
        comb: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert (
            hc_mult == HC_MULT
        ), "hyper_connection.mhc.post on QAIC: only hc_mult 4 is compiled"
        comptime assert hidden_size > 0 and hidden_size % _LANES == 0, (
            "hyper_connection.mhc.post on QAIC: hidden_size must be a"
            " positive multiple of 64"
        )
        comptime assert (
            type_of(output).dtype == .float16
        ), "hyper_connection.mhc.post on QAIC: only fp16 streams are compiled"
        Glm53MhcWriteBack.execute[
            single_rounding=True,
            op_name="hyper_connection.mhc.post",
            skip_empty=True,
        ](output, streams, y, post, comb, ctx)
