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
"""`attention.ssmax.scale`: SSMax query scaling (Mistral Large 4).

Target: AI100 (aic100) and AI200 (aic200). Cores, HVX threads, the DMA thread
and the VTCM budget come from the target (`DRAGONFLY_NUM_CORES`,
`num_hvx_threads`, `dma_thread_id`, `DRAGONFLY_VTCM_BYTES`).

For query row `t` at absolute position `pos` (`cache_lengths[b] + i` for row
`i` of sequence `b`) and head `h`:

```text
q'[t, h, :] = q[t, h, :] * f[t, h]
f[t, h]     = fp16(fp16(fp16(log(pos + 1)) * s[h]) + b[h])
```

with the reference's rounding chain (`mistral_large4_modulev3/layers/
ssmax.py`): the log in fp32 rounded to the query dtype, then `* s` and `+ b`
each rounded to it, and the product with the query rounded once. Each step is
computed in fp32, where the product of two fp16 values is exact, with the
fp16 widening and the rounding to nearest even done by integer operations,
scalar and on HVX: the scalar fp16 casts on this target are library calls
that do not round to nearest even, and on AI100 the HVX conversion rounds an
exact tie away from even.

The model applies it to the MLA query (after its rope; the whole query on a
NoPE layer) and to the indexer query after `wq_b`, before its rope and
quantize. It is a kernel of its own because main has no Dragonfly kernel that
prepares either query to fuse it into: the MLA query's rope tail and the
token-level indexer's query preparation are still on other branches.

Each core takes a contiguous run of the `T * H` head rows; per tile the DMA
thread loads the rows into VTCM, the compute threads scale their share in
place, and the DMA thread stores them. Every transfer is waited before the
barrier that publishes it, and every thread runs every barrier.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.bit import count_leading_zeros
from std.math import ceildiv
from std.memory import bitcast

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]

comptime _F16_BYTES: Int = 2
comptime _F16_LANES: Int = HVX_VECTOR_SIZE // _F16_BYTES
comptime _MAX_TILE_ROWS: Int = 1024
comptime _MIN_CORE_BYTES: Int = 32768
"""Query bytes per core below which a launch uses fewer cores: an idle core
in the grid costs launch time."""
comptime _LN2_HI = Float32(0.693145751953125)
comptime _LN2_LO = Float32(1.428606765330187e-06)
comptime _SQRT2 = Float32(1.4142135623730951)


@always_inline
def f16_bits_to_f32[
    w: SIMDLength
](h: SIMD[DType.uint16, w]) -> SIMD[DType.float32, w]:
    """The fp32 values of fp16 bits `h`, exactly, from integer operations
    (subnormals included; no float conversion, whose HVX form is not exact
    for them)."""
    comptime U = SIMD[DType.uint32, w]
    var b = h.cast[DType.uint32]()
    var sign = (b & 0x8000) << 16
    var e = (b >> 10) & 0x1F
    var m = b & 0x3FF
    var normal = sign | ((e + 112) << 23) | (m << 13)
    var special = sign | U(0x7F800000) | (m << 13)
    # A subnormal `m * 2^-24` with `k` significant bits is `2^(k - 25)`
    # times `m`'s bits shifted to drop the leading one.
    var k = U(32) - count_leading_zeros(m)
    var shift = min(U(24) - min(k, U(24)), U(23))
    var sub = sign | ((k + 102) << 23) | ((m << shift) & 0x7FFFFF)
    var bits = e.eq(0).select(
        m.eq(0).select(sign, sub), e.eq(0x1F).select(special, normal)
    )
    return bitcast[DType.float32, w](bits)


@always_inline
def f32_to_f16_rne[
    w: SIMDLength
](x: SIMD[DType.float32, w]) -> SIMD[DType.uint16, w]:
    """The fp16 bits of `x` rounded to nearest, ties to even, overflow to
    infinity, from integer operations: neither the scalar fp16 cast (a
    library call) nor the HVX conversion (tested on AI100) breaks ties to
    even."""
    comptime U = SIMD[DType.uint32, w]
    var u = bitcast[DType.uint32, w](x)
    var sign = (u >> 16) & 0x8000
    var a = u & 0x7FFFFFFF
    var exp = a >> 23
    var mant = a & 0x7FFFFF
    # Normal fp16 (fp32 exponents 113 to 142); a carry out of the mantissa
    # moves to the next exponent, and out of 30 to infinity.
    var h = ((max(exp, U(112)) - 112) << 10) | (mant >> 13)
    var rem = mant & 0x1FFF
    var up = rem.gt(0x1000) | (rem.eq(0x1000) & (h & 1).eq(1))
    var normal = h + up.select(U(1), U(0))
    # Subnormal fp16 (exponents 102 to 112): the full significand shifted.
    var shift = min(max(U(126) - min(exp, U(126)), U(14)), U(24))
    var full = mant | 0x800000
    var half = full >> shift
    var srem = full & ((U(1) << shift) - 1)
    var mid = U(1) << (shift - 1)
    var sup = srem.gt(mid) | (srem.eq(mid) & (half & 1).eq(1))
    var sub = half + sup.select(U(1), U(0))
    var bits = exp.lt(102).select(
        U(0),
        exp.lt(113).select(
            sub,
            exp.lt(143).select(
                normal, a.gt(0x7F800000).select(U(0x7E00), U(0x7C00))
            ),
        ),
    )
    return (sign | bits).cast[DType.uint16]()


@always_inline
def log1p_position(pos: Int) -> Float32:
    """`log(fp32(pos) + 1)` in fp32 from multiplies and adds: `m * 2^e` with
    `m` in `[sqrt(1/2), sqrt(2))`, then `log(m) = 2 atanh((m - 1) / (m + 1))`
    by its series to the `s^13` term (`|s| < 0.172`)."""
    var x = Float32(pos) + 1.0
    var bits = bitcast[DType.uint32](x)
    var e = Int((bits >> 23) & 0xFF) - 127
    var m = bitcast[DType.float32]((bits & 0x7FFFFF) | 0x3F800000)
    if m > _SQRT2:
        m *= 0.5
        e += 1
    var s = (m - 1.0) / (m + 1.0)
    var s2 = s * s
    var series = s * (
        1.0
        + s2
        * (
            Float32(1.0 / 3.0)
            + s2
            * (
                Float32(1.0 / 5.0)
                + s2
                * (
                    Float32(1.0 / 7.0)
                    + s2
                    * (
                        Float32(1.0 / 9.0)
                        + s2 * (Float32(1.0 / 11.0) + s2 * Float32(1.0 / 13.0))
                    )
                )
            )
        )
    )
    var fe = Float32(e)
    return fe * _LN2_HI + (2.0 * series + fe * _LN2_LO)


@always_inline
def ssmax_factor_bits(log_bits: UInt16, s: UInt16, b: UInt16) -> UInt16:
    """`fp16(fp16(log * s) + b)` from the fp16 bits of the rounded log and of
    `s` and `b`."""
    var product = f32_to_f16_rne(f16_bits_to_f32(log_bits) * f16_bits_to_f32(s))
    return f32_to_f16_rne(f16_bits_to_f32(product) + f16_bits_to_f32(b))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _scale_rows(
    rows_v: F16Ptr,
    factors: Pointer[UInt16, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    dim: Int,
):
    """Rows `[first, last)` of `rows_v` (`dim` wide, a multiple of
    `_F16_LANES`) times their factor, in place: the fp32 product of two fp16
    values, which is exact, rounded once to fp16 by `f32_to_f16_rne`. HVX
    threads only."""
    for r in range(first, last):
        var f = f16_bits_to_f32(factors.unsafe_load(r))
        var off = r * dim
        for d in range(0, dim, _F16_LANES):
            var x = rows_v.unsafe_load[
                width=_F16_LANES, alignment=HVX_VECTOR_SIZE
            ](off + d)
            var y = f32_to_f16_rne(
                f16_bits_to_f32(bitcast[DType.uint16, _F16_LANES](x)) * f
            )
            rows_v.unsafe_store[alignment=HVX_VECTOR_SIZE](
                off + d, bitcast[DType.float16, _F16_LANES](y)
            )


@always_inline
def _owner(offsets: U32Ptr, batch: Int, row: Int) -> Int:
    """The sequence whose span of `offsets` holds token `row`."""
    for b in range(batch):
        if row < Int(offsets.unsafe_load(b + 1)):
            return b
    return batch - 1


def ssmax_scale_kernel(
    q: F16Ptr,
    output: F16Ptr,
    s: F16Ptr,
    b: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_tokens: Int,
    heads: Int,
    dim: Int,
):
    """Scales this core's run of the `total_tokens * heads` head rows; see
    the module docstring. Every thread of the core runs every barrier."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var rows = split_range(core, total_tokens * heads, Int(npu_num_cores()))
    if rows[1] <= rows[0]:
        return
    var row_bytes = dim * _F16_BYTES

    var vtcm = VTCMAllocator()
    var s_v = vtcm.alloc[Float16](heads)
    var b_v = vtcm.alloc[Float16](heads)
    var offsets_v = vtcm.alloc[UInt32](batch + 1)
    var cache_v = vtcm.alloc[UInt32](batch)
    var factors = vtcm.alloc[UInt16](_MAX_TILE_ROWS)
    var tile = min(
        _MAX_TILE_ROWS, (vtcm.remaining() - HVX_VECTOR_SIZE) // row_bytes
    )
    var rows_v = vtcm.alloc[Float16](tile * dim)

    if tid == DMA_THREAD:
        var h_s = DMAOps.submit_linear_copy(
            tid,
            s.unsafe_bitcast[UInt8](),
            heads * _F16_BYTES,
            s_v.unsafe_bitcast[UInt8](),
            0,
        )
        var h_b = DMAOps.submit_linear_copy(
            tid,
            b.unsafe_bitcast[UInt8](),
            heads * _F16_BYTES,
            b_v.unsafe_bitcast[UInt8](),
            0,
        )
        var h_o = DMAOps.submit_linear_copy(
            tid,
            row_offsets.unsafe_bitcast[UInt8](),
            (batch + 1) * 4,
            offsets_v.unsafe_bitcast[UInt8](),
            0,
        )
        var h_c = DMAOps.submit_linear_copy(
            tid,
            cache_lengths.unsafe_bitcast[UInt8](),
            batch * 4,
            cache_v.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_s)
        _ = DMAOps.wait(h_b)
        _ = DMAOps.wait(h_o)
        _ = DMAOps.wait(h_c)

    var r0 = rows[0]
    while r0 < rows[1]:
        var n = min(tile, rows[1] - r0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    q.unsafe_offset(r0 * dim).unsafe_bitcast[UInt8](),
                    n * row_bytes,
                    rows_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            # One log per token: consecutive head rows share it.
            var token = -1
            var log_bits = UInt16(0)
            for r in range(mine[0], mine[1]):
                var row = r0 + r
                var t = row // heads
                if t != token:
                    token = t
                    var seq = _owner(offsets_v, batch, t)
                    var pos = Int(cache_v.unsafe_load(seq)) + (
                        t - Int(offsets_v.unsafe_load(seq))
                    )
                    log_bits = f32_to_f16_rne(log1p_position(pos))
                var h = row - t * heads
                factors.unsafe_store(
                    r,
                    ssmax_factor_bits(
                        log_bits,
                        bitcast[DType.uint16](s_v.unsafe_load(h)),
                        bitcast[DType.uint16](b_v.unsafe_load(h)),
                    ),
                )
            _scale_rows(rows_v, factors, mine[0], mine[1], dim)
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    rows_v.unsafe_bitcast[UInt8](),
                    n * row_bytes,
                    output.unsafe_offset(r0 * dim).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        r0 += n


def ssmax_scale(
    ctx: DeviceContext,
    q: F16Ptr,
    output: F16Ptr,
    s: F16Ptr,
    b: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_tokens: Int,
    heads: Int,
    dim: Int,
) raises:
    """Launches `ssmax_scale_kernel` over as many cores as the query's size
    keeps busy, at most `DRAGONFLY_NUM_CORES`. `output` may be `q`."""
    if total_tokens == 0:
        return
    if dim % _F16_LANES != 0:
        raise Error(
            "attention.ssmax.scale: head_dim must be a multiple of ", _F16_LANES
        )
    var cores = max(
        1,
        min(
            DRAGONFLY_NUM_CORES,
            ceildiv(total_tokens * heads * dim * _F16_BYTES, _MIN_CORE_BYTES),
        ),
    )
    var compiled = ctx.compile_function[ssmax_scale_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=cores),
        compiled,
        q,
        output,
        s,
        b,
        row_offsets,
        cache_lengths,
        batch,
        total_tokens,
        heads,
        dim,
    )


@extensibility.register("attention.ssmax.scale", DRAGONFLY)
struct SsmaxScale:
    """SSMax: scales each query head row by `s[h] * log(pos + 1) + b[h]`.

    Output `[T, H, D]` fp16. Values: `q [T, H, D]` fp16, `s [H]` and `b [H]`
    fp16 (`ssmax_scaling.{s,b}`, this device's heads), `input_row_offsets
    [B + 1]` and `cache_lengths [B]` (tokens before this step) uint32; a row's
    position is its sequence's cache length plus its index in the step. `D`
    is a multiple of 64. See the module docstring.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        s: Some[Input & Tensor],
        b: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(s), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(s).dtype == .float16
        comptime assert type_of(b).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(s).rank == 1
        comptime assert type_of(b).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime name = "attention.ssmax.scale"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var tokens = Int(q.shape()[0].value())
        var heads = Int(q.shape()[1].value())
        var dim = Int(q.shape()[2].value())
        var batch = Int(cache_lengths.shape()[0].value())
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(q.shape()[i].value()):
                raise Error(name, ": output must match q")
        if (
            Int(s.shape()[0].value()) != heads
            or Int(b.shape()[0].value()) != heads
        ):
            raise Error(name, ": s and b must be [H]")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        ssmax_scale(
            ctx,
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            s.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            tokens,
            heads,
            dim,
        )
