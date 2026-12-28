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
"""Gated activations for the dragonfly fused MoE FFN kernel, passed as comptime
thin functions so each choice gets its own specialization."""

from std.math import exp, tanh

from ..elemwise import gate_up_act_type, gelu_tanh_gate_up
from ..softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32


comptime ffn_act_type = gate_up_act_type
"""Gated activation `(gate, up, scale) -> out`; thin so it can ride as a
comptime parameter."""

comptime ffn_gelu_tanh = gelu_tanh_gate_up
"""Computes `gelu_tanh(gate) * (up * scale)` in the kernel's original
operation order, so the default stays bit-identical."""


@inline(.always)
def ffn_silu[
    w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    """Computes `silu(gate) * (up * scale)` with `sigmoid(z) = (1 +
    tanh(z / 2)) / 2`, which keeps tanh on the fp16 vector path."""
    var half = SIMD[.float16, w](0.5)
    var one = SIMD[.float16, w](1.0)
    return (half * gate * (one + tanh(half * gate))) * (up * scale)


@inline(.always)
def ffn_clamped_silu[
    limit: Float32, w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    """Computes `silu(min(gate, limit)) * clamp(up, -limit, limit) * scale` in
    fp32, rounded once to fp16: GLM-5.3-Flash's clamped SwiGLU, whose graph
    casts both halves to fp32 before the clamp. A `limit` of 0 clamps
    nothing: `silu(gate) * up * scale` in fp32, the SwiGLU of the GLM 744B
    models, which B200 computes in fp32 with no clamp.

    `exp(-|g|)` is `exp_approx_fp32_accurate` (relative error 1.2e-7) and
    `1 / (1 + e)` is `rcp_approx_fp32` (4e-8), vector arithmetic in place of
    the library `exp` and `/`, which lower to a call per lane on this target
    and made the activation a fifth of a decode layer's MoE time. Both are
    far below the fp16 rounding of the result, so it differs from the library
    path only where the fp32 value sits within ~1e-7 of a rounding boundary:
    one fp16 step, rarely.
    """
    comptime F = SIMD[.float32, w]
    var g = gate.cast[.float32]()
    var u = up.cast[.float32]()
    comptime if limit != 0:
        var lim = F(limit)
        g = min(g, lim)
        u = min(max(u, -lim), lim)
    var e = exp_approx_fp32_accurate(-abs(g))
    var r = rcp_approx_fp32(F(1.0) + e)
    var sigmoid = g.ge(0).select(r, e * r)
    return ((g * sigmoid) * u * scale.cast[.float32]()).cast[.float16]()


@inline(.always)
def ffn_clamped_silu_library[
    limit: Float32, w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    """`ffn_clamped_silu` with the library `exp` and divide, the reference
    the vector spelling is measured against."""
    var g = gate.cast[.float32]()
    var u = up.cast[.float32]()
    comptime if limit != 0:
        var lim = SIMD[.float32, w](limit)
        g = min(g, lim)
        u = min(max(u, -lim), lim)
    var one = SIMD[.float32, w](1.0)
    var e = exp(-abs(g))
    var sigmoid = g.ge(0).select(one / (one + e), e / (one + e))
    return ((g * sigmoid) * u * scale.cast[.float32]()).cast[.float16]()


@inline(.always)
def ffn_swigluoai[
    alpha: Float32, limit: Float32, w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    """Computes `gc * sigmoid(alpha * gc) * ((uc + 1) * scale)` with `gc =
    min(gate, limit)` and `uc = clamp(up, -limit, limit)`; the clamp must see
    `up` unscaled, so `scale` multiplies after it."""
    var half = SIMD[.float16, w](0.5)
    var one = SIMD[.float16, w](1.0)
    var gc = min(gate, SIMD[.float16, w](Float16(limit)))
    var uc = min(
        max(up, SIMD[.float16, w](Float16(-limit))),
        SIMD[.float16, w](Float16(limit)),
    )
    var half_alpha = SIMD[.float16, w](Float16(0.5 * alpha))
    return (half * gc * (one + tanh(half_alpha * gc))) * ((uc + one) * scale)


@inline(.always)
def _named_ffn_activation[
    name: StaticString, alpha: Float32, limit: Float32, w: SIMDLength
](
    gate: SIMD[.float16, w],
    up: SIMD[.float16, w],
    scale: SIMD[.float16, w],
) -> SIMD[.float16, w]:
    comptime match name:
        case "gelu_tanh":
            return ffn_gelu_tanh(gate, up, scale)
        case "silu":
            comptime assert limit >= 0, "silu needs a non-negative limit"
            comptime if limit == 0:
                return ffn_silu(gate, up, scale)
            else:
                return ffn_clamped_silu[limit](gate, up, scale)
        case "swigluoai":
            comptime assert alpha > 0, "swigluoai needs a positive alpha"
            comptime assert limit > 0, "swigluoai needs a positive limit"
            return ffn_swigluoai[alpha, limit](gate, up, scale)
        case _:
            comptime assert False, String(
                "unsupported fused FFN activation: ", name
            )


# Binds every parameter of `_named_ffn_activation` rather than returning the
# matched activation from a function; see `get_swiglu_activation`.
comptime get_ffn_activation[
    name: StaticString,
    alpha: Float32 = Float32(0.0),
    limit: Float32 = Float32(0.0),
]: ffn_act_type = _named_ffn_activation[name, alpha, limit, _]
"""The activation for a name, for a kernel's `act` parameter; unknown names
fail to compile. Constants an activation lacks are ignored; `silu` with a
positive `limit` is the clamped SwiGLU (`ffn_clamped_silu`)."""
