# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Gated activations for the fused SwiGLU epilogues.

Kernels that fuse a gated activation take it as a comptime thin function, so
each activation compiles to its own specialization. `get_swiglu_activation`
builds one from a name and its f32 scalar constants. `fused_silu_kernel`
applies an activation to a `[gate | up]` input whose token count is only known
on device.
"""

from std.math import clamp, exp, recip, tanh
from std.sys.info import simd_width_of
from std.utils.index import StaticTuple
from std.utils.numerics import get_accum_type

from layout import TensorLayout, TileTensor
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.primitives.grid_controls import PDL


comptime swiglu_activation_type = def(Float32, Float32) thin -> Float32
"""Gated activation `(gate, up) -> out`.

Thin so it can ride as a comptime parameter; any constants it uses must be
comptime values."""


# The stock activations use `recip()` (`rcp.approx.ftz.f32` on NVIDIA) rather
# than fp32 `/`: the fused grouped-matmul epilogue runs 4 warps (1 per
# scheduler), where IEEE `div.f32` latency does not hide.
@inline(.always)
def _silu(x: Float32) -> Float32:
    return x * recip(Float32(1.0) + exp(-x))


@inline(.always)
def swiglu[limit: Float32](gate: Float32, up: Float32) -> Float32:
    """Computes the SwiGLU activation `silu(gate) * up`.

    A non-zero `limit` first clamps the inputs to `min(gate, limit)` and
    `clamp(up, -limit, limit)`.

    Parameters:
        limit: Clamp bound, or 0 for no clamp.

    Args:
        gate: Gate projection value.
        up: Up projection value.

    Returns:
        The activated value.
    """
    var g = gate
    var u = up
    comptime if limit != 0.0:
        g = min(g, limit)
        u = clamp(u, -limit, limit)
    return _silu(g) * u


@inline(.always)
def swiglu_post_clamp[limit: Float32](gate: Float32, up: Float32) -> Float32:
    """Computes `min(silu(gate), limit) * clamp(up, -limit, limit)`.

    Parameters:
        limit: Clamp bound, which must be non-zero.

    Args:
        gate: Gate projection value.
        up: Up projection value.

    Returns:
        The activated value.
    """
    comptime assert limit != 0.0, "silu_post_clamp needs a non-zero limit"
    return min(_silu(gate), limit) * clamp(up, -limit, limit)


@inline(.always)
def swigluoai[
    alpha: Float32, limit: Float32
](gate: Float32, up: Float32) -> Float32:
    """Computes the clamped `swigluoai` activation.

    With `g = min(gate, limit)` and `u = clamp(up, -limit, limit)`, returns
    `g * sigmoid(alpha * g) * (u + 1)`.

    Parameters:
        alpha: Sigmoid scale.
        limit: Clamp bound.

    Args:
        gate: Gate projection value.
        up: Up projection value.

    Returns:
        The activated value.
    """
    var g = min(gate, limit)
    var u = clamp(up, -limit, limit)
    # `g` is unbounded below. Scaling it by its sigmoid first keeps a huge
    # negative `g` at `g * 0`; `(u + 1) * g` first overflows to -inf, and
    # -inf * 0 is NaN.
    return g * recip(Float32(1.0) + exp(-(g * alpha))) * (u + Float32(1.0))


@inline(.always)
def situ[alpha: Float32, limit: Float32](gate: Float32, up: Float32) -> Float32:
    """Computes the SiTU gated activation.

    With ``beta = alpha`` and ``linear_beta = limit``, returns
    ``beta * tanh(gate / beta) * sigmoid(gate) * u``, where ``u`` is
    ``linear_beta * tanh(up / linear_beta)`` when ``limit != 0`` and ``up``
    otherwise. Unlike the stock activations this uses IEEE fp32 division
    rather than ``recip``, like the graph's elementwise SiTU chain: the
    quantize consumes the value's bfloat16 rounding, so it must track the
    chain within its transcendental ulps, which recip would exceed.

    Parameters:
        alpha: The gate's tanh scale (``beta``); non-zero, since the gate
            is divided by it.
        limit: The up half's soft saturation (``linear_beta``); 0 passes
            ``up`` through unchanged.

    Args:
        gate: Gate projection value.
        up: Up projection value.

    Returns:
        The activated value.
    """
    comptime assert alpha != 0.0, "situ needs a non-zero alpha (beta)"
    var s = alpha * tanh(gate / alpha)
    s = s * (Float32(1.0) / (Float32(1.0) + exp(-gate)))
    var u = up
    comptime if limit != 0.0:
        u = limit * tanh(up / limit)
    return s * u


@inline(.always)
def geglu_tanh(gate: Float32, up: Float32) -> Float32:
    """Computes GeGLU with the tanh approximation of GELU.

    Returns `gelu(gate) * up`, where
    `gelu(x) = 0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x^3)))`
    in the operation order of `nn.activations.gelu_tanh`.

    Args:
        gate: Gate projection value.
        up: Up projection value.

    Returns:
        The activated value.
    """
    var gelu = (
        gate
        * 0.5
        * (
            1.0
            + tanh(
                Float32(0.7978845608028654)
                * (gate + Float32(0.044715) * gate * gate * gate)
            )
        )
    )
    return gelu * up


@inline(.always)
def _round_to_bf16(x: Float32) -> Float32:
    """Rounds `x` through bfloat16, as a BF16 activation buffer would."""
    return x.cast[.bfloat16]().cast[.float32]()


@inline(.always)
def _named_swiglu_activation[
    name: StaticString, alpha: Float32, limit: Float32
](gate: Float32, up: Float32) -> Float32:
    comptime match name:
        case "silu":
            return swiglu[limit](gate, up)
        case "silu_post_clamp":
            return swiglu_post_clamp[limit](gate, up)
        case "swigluoai":
            return swigluoai[alpha, limit](gate, up)
        case "silu_bf16":
            return _round_to_bf16(swiglu[limit](gate, up))
        case "swigluoai_bf16":
            return _round_to_bf16(swigluoai[alpha, limit](gate, up))
        case "gelu_tanh":
            return geglu_tanh(gate, up)
        case "situ":
            return situ[alpha, limit](gate, up)
        case _:
            comptime assert False, String(
                "unsupported fused SwiGLU activation: ", name
            )


# Binds every parameter of `_named_swiglu_activation` rather than returning the
# matched activation from a function: a parametric instance such as
# `swigluoai[alpha, limit]` returned from a comptime call is dropped when the
# GPU module is sliced out ("Unknown exported symbol").
comptime get_swiglu_activation[
    name: StaticString,
    alpha: Float32 = Float32(0.0),
    limit: Float32 = Float32(0.0),
]: swiglu_activation_type = _named_swiglu_activation[name, alpha, limit]
"""The activation for a name, for a kernel's `activation` parameter. Unknown
names fail to compile.

Parameters:
    name: Activation name, as the Python graph API spells it.
    alpha: Constant for activations that take one; ignored otherwise.
    limit: Constant for activations that take one; ignored otherwise.
"""


@inline(.always)
def apply_swiglu_activation[
    dtype: DType, width: SIMDLength, //, activation: swiglu_activation_type
](gate: SIMD[dtype, width], up: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Applies a gated activation lane by lane.

    Parameters:
        dtype: Element type of the operands.
        width: SIMD width of the operands.
        activation: The activation to apply.

    Args:
        gate: Gate projection values.
        up: Up projection values.

    Returns:
        The activated values.
    """
    var out = SIMD[dtype, width]()
    comptime for i in range(width):
        out[i] = activation(
            gate[i].cast[.float32](), up[i].cast[.float32]()
        ).cast[dtype]()
    return out


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(num_threads))
)
@__name(t"ep_fused_silu_{input_dtype}_{output_dtype}")
def fused_silu_kernel[
    output_dtype: DType,
    input_dtype: DType,
    output_layout: TensorLayout,
    input_layout: TensorLayout,
    row_offsets_layout: TensorLayout,
    num_threads: Int,
    num_sms: Int,
    activation: swiglu_activation_type = swiglu[0.0],
    interleaved: Bool = False,
](
    output_tensor: TileTensor[
        output_dtype, output_layout, MutUnsafeUntrackedOrigin
    ],
    input_tensor: TileTensor[
        input_dtype, input_layout, ImmUnsafeUntrackedOrigin
    ],
    row_offsets: TileTensor[
        .uint32, row_offsets_layout, ImmUnsafeUntrackedOrigin
    ],
):
    """Performs the gated activation for all MLPs in an MoE FFN or EP module.

    Reads the dynamic token count from the tail of `row_offsets` so it can run
    when the number of active tokens is only known on device (for example after
    EP dispatch).

    Parameters:
        output_dtype: Element type of the `output_tensor` (e.g.
            `.bfloat16`).
        input_dtype: Element type of the `input_tensor`; its accumulation type
            must be floating-point.
        output_layout: Layout of the `output_tensor` `TileTensor`.
        input_layout: Layout of the `input_tensor` `TileTensor`.
        row_offsets_layout: Layout of the 1D `row_offsets` `TileTensor`.
        num_threads: Number of threads per block; sets the
            `MAX_THREADS_PER_BLOCK` launch metadata.
        num_sms: Number of streaming multiprocessors (SMs) used to scatter
            processing across thread blocks.
        activation: Gated activation applied to each `(gate, up)` pair,
            selected at compile time (defaults to `swiglu`).
        interleaved: Whether each `input_tensor` row is laid out as
            `[gate_0, up_0, gate_1, up_1, ...]` instead of `[gate | up]`
            (defaults to False).

    Args:
        output_tensor: The output tensor to store the result.
        input_tensor: The input tensor to perform the gated activation on.
        row_offsets: The row offsets whose last entry gives the active token
            count.
    """
    comptime accum_dtype = get_accum_type[input_dtype]()
    comptime assert (
        accum_dtype.is_floating_point()
    ), "accum_dtype must be floating point"
    comptime assert (
        output_tensor.flat_rank >= 2
    ), "output_tensor must be at least 2D"
    comptime assert (
        input_tensor.flat_rank >= 2
    ), "input_tensor must be at least 2D"
    comptime assert row_offsets.flat_rank == 1, "row_offsets must be 1D"
    comptime input_dim = input_tensor.static_shape[1]
    comptime output_dim = output_tensor.static_shape[1]
    comptime simd_width = simd_width_of[input_dtype]()

    # This should also make sure the input and output tensors has static shape.
    comptime assert (
        input_dim == output_dim * 2
    ), "Input dimension must be twice the output dimension."
    comptime assert (
        output_dim % simd_width == 0
    ), "Output dimension must be divisible by the SIMD width."

    var tid = thread_idx.x
    var bid = block_idx.x
    var gid = tid + bid * num_threads

    with PDL():
        var num_tokens = row_offsets[row_offsets.static_shape[0] - 1]
        var num_elem = num_tokens * UInt32(output_dim)

        for i in range(
            gid,
            Int(num_elem // UInt32(simd_width)),
            num_threads * num_sms,
        ):
            var m, k = divmod((i * simd_width), output_dim)

            var gate_proj: SIMD[accum_dtype, simd_width]
            var up_proj: SIMD[accum_dtype, simd_width]
            comptime if interleaved:
                var gate_up = (
                    input_tensor.load[width=2 * simd_width]((m, 2 * k))
                    .cast[accum_dtype]()
                    .deinterleave()
                )
                gate_proj = rebind[SIMD[accum_dtype, simd_width]](gate_up[0])
                up_proj = rebind[SIMD[accum_dtype, simd_width]](gate_up[1])
            else:
                gate_proj = input_tensor.load[width=simd_width]((m, k)).cast[
                    accum_dtype
                ]()
                up_proj = input_tensor.load[width=simd_width](
                    (m, k + output_dim)
                ).cast[accum_dtype]()

            var output_val = apply_swiglu_activation[activation](
                gate_proj, up_proj
            )

            output_tensor.store((m, k), output_val.cast[output_dtype]())
