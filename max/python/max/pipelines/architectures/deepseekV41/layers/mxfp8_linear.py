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
"""Dense V4.1 FP8 projections with compact checkpoint scales.

Each site quantizes its bf16 activations through the fused
``quantize_dynamic_block_scaled`` (per-32-block E4M3 codes with UE8M0
block scales, already in the matmul's atom layout) and runs the
cluster split-K MXFP8 matmul. The checkpoint holds the
weights as compact E4M3 codes with one E8M0 scale per 32x32 block, never
dequantized.

The one grouped site -- the attention output's ``wo_a`` -- runs the same
quantize once, token-major, and one block-diagonal block-scaled matmul
(main #105486's mechanism, :func:`grouped_dense_op`); CPU and Apple
traces, and a shard too narrow to tile, keep the grouped reference
launch. ``wq_b`` rotates its RoPE tail in the matmul epilogue
(:func:`dense_rope_tail_op`).
"""

from dataclasses import dataclass

import numpy as np
from max import functional as F
from max.driver import Accelerator
from max.dtype import DType
from max.graph import (
    DeviceRef,
    Dim,
    StaticDim,
    TensorType,
    TensorValue,
    ops,
)
from max.nn import Module
from max.nn._graph_ops import (
    _is_amd_gpu,
    _is_apple_gpu,
    _is_sm10x_gpu,
    block_diagonal_block_scaled_matmul,
    block_scales_interleave,
    ceildiv,
    dynamic_block_scaled_matmul,
    dynamic_block_scaled_matmul_amd,
    quantize_dynamic_block_scaled,
    rope_quantize_dynamic_block_scaled,
    rope_ragged,
    swiglu_quantize_dynamic_block_scaled,
)
from max.nn.activation import GatedActivation
from max.nn.common_layers.quant_tensor import (
    FP8BlockTensor,
)
from max.nn.transparent_module import TransparentModule
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded
from max.tensor.sharding.action import AxisAssignment
from max.tensor.sharding.cost import P, R
from max.tensor.sharding.types import TensorLayout

from ..model_config import mxfp8_splitk_enabled


def apply_rope_tail_values(
    x: TensorValue, freqs_cis: TensorValue, rope_head_dim: int
) -> TensorValue:
    """Rotates the trailing ``rope_head_dim`` dims of ``x``, leaving the rest alone.

    Args:
        x: ``[..., seq, ..., width]`` with ``width >= rope_head_dim``. The
            sequence axis must be axis 1, matching the reference's
            ``freqs_cis.view(1, x.size(1), ...)`` broadcast.
        freqs_cis: ``[seq, rope_head_dim // 2, 2]`` cos/sin for the positions
            covered by ``x``, or ``[batch, seq, rope_head_dim // 2, 2]`` when
            each request sits at its own position.
        rope_head_dim: Width of the rotated tail.
    """
    fused = _rope_tail_kernel(x, freqs_cis, rope_head_dim)
    if fused is not None:
        return fused
    return _rope_tail_ops(x, freqs_cis, rope_head_dim)


def _rope_tail_kernel(
    x: TensorValue, freqs_cis: TensorValue, rope_head_dim: int
) -> TensorValue | None:
    """Rotates the tail of ``x`` with one ``rope_ragged`` kernel.

    The kernel reads ``x`` once and writes it once, where the graph of
    slices, f32 products, stack and concat moves it several times.

    Returns:
        The rotated ``x``, or ``None`` when the table does not hold exactly
        one row per token of ``x``.
    """
    width = int(x.shape[-1])
    if x.rank < 3 or width % 8 or rope_head_dim % 8:
        return None
    if freqs_cis.rank == 3:
        if x.shape[0] != StaticDim(1) or freqs_cis.shape[0] != x.shape[1]:
            return None
    elif freqs_cis.rank == 4:
        if list(freqs_cis.shape[:2]) != list(x.shape[:2]):
            return None
    else:
        return None
    tokens = x.shape[0] * x.shape[1]
    table = ops.reshape(freqs_cis, [tokens, rope_head_dim])
    # One batch whose last offset exceeds any token count, starting at
    # position 0: token i reads table row i.
    offsets = ops.constant(
        np.array([0, np.iinfo(np.uint32).max], np.uint32),
        dtype=DType.uint32,
        device=x.device,
    )
    start = ops.constant(
        np.zeros(1, np.uint32), dtype=DType.uint32, device=x.device
    )
    out = rope_ragged(
        ops.reshape(x, [tokens, -1, width]),
        offsets,
        start,
        table,
        interleaved=True,
    )
    return ops.reshape(out, x.shape)


def _rope_tail_ops(
    x: TensorValue, freqs_cis: TensorValue, rope_head_dim: int
) -> TensorValue:
    """Rotates the tail of ``x`` with graph ops, for any broadcast of the table."""
    # Positive bounds, deliberately. A negative bound on the last axis can
    # come back rotated when the sliced value is itself the result of a
    # concat: ``kv[..., :-rd]`` on the output of ``apply_rope_tail`` returned
    # ``kv[rd:]`` and the latent came out rolled by rd. Every op involved is
    # correct on its own; only the composition is wrong, so the shape of the
    # slice expression is what has to stay positive.
    width = int(x.shape[-1])
    head = x[..., : width - rope_head_dim]
    tail = x[..., width - rope_head_dim :]

    # Interleaved pairs: (even, odd) are the real and imaginary parts.
    pair_shape = list(tail.shape[:-1]) + [rope_head_dim // 2, 2]
    pairs = ops.reshape(tail, pair_shape)
    real = pairs[..., 0]
    imag = pairs[..., 1]

    # Give freqs_cis the rank of ``pairs`` with the sequence axis at position
    # 1 and everything between broadcast; a rank-4 table also carries batch.
    if freqs_cis.rank == 4:
        bcast: list[int | Dim] = [freqs_cis.shape[0], freqs_cis.shape[1]]
        bcast += [1] * (pairs.rank - 4)
        bcast.append(freqs_cis.shape[2])
    else:
        bcast = [1, freqs_cis.shape[0]]
        bcast += [1] * (pairs.rank - 4)
        bcast.append(freqs_cis.shape[1])
    cos = ops.reshape(freqs_cis[..., 0], bcast)
    sin = ops.reshape(freqs_cis[..., 1], bcast)

    out_real = real * cos - imag * sin
    out_imag = real * sin + imag * cos
    rotated = ops.reshape(ops.stack([out_real, out_imag], axis=-1), tail.shape)
    return ops.concat([head, ops.cast(rotated, tail.dtype)], axis=-1)


def mxfp8_block_diagonal(
    x: TensorValue,
    weight: TensorValue,
    x_scales: TensorValue,
    weight_scales: TensorValue,
    groups: int,
) -> TensorValue:
    """Applies a block-diagonal MXFP8 matmul through the cluster split-K matmul.

    Group ``g`` multiplies ``x``'s columns ``[g * k, (g + 1) * k)`` by
    ``weight``'s rows ``[g * n, (g + 1) * n)`` into the output's columns
    ``[g * n, (g + 1) * n)``. With the split-K matmul off, or on any device
    but SM100, it runs
    :func:`~max.nn._graph_ops.block_diagonal_block_scaled_matmul`.

    Args:
        x: The ``float8_e4m3fn`` activation, ``[rows, groups * k]``.
        weight: ``[groups * n, k]`` ``float8_e4m3fn``.
        x_scales: ``x``'s E8M0 block scales, in the layout
            :func:`~max.nn._graph_ops.quantize_dynamic_block_scaled` produces.
        weight_scales: ``weight``'s interleaved E8M0 block scales,
            ``[groups * n / 128, k / 128, 32, 4, 4]``.
        groups: The number of groups.

    Returns:
        ``[rows, groups * n]`` bf16.
    """
    if not (mxfp8_splitk_enabled() and _is_sm10x_gpu()):
        return block_diagonal_block_scaled_matmul(
            x, weight, x_scales, weight_scales, groups
        )
    return ops.custom(
        "matmul.mxfp8.cluster_splitk.block_diagonal",
        device=x.device,
        values=[x, weight, x_scales, weight_scales],
        out_types=[
            TensorType(DType.bfloat16, [x.shape[0], weight.shape[0]], x.device)
        ],
        parameters={"groups": groups},
    )[0].tensor


def _quantize(x: TensorValue) -> tuple[TensorValue, TensorValue]:
    """E4M3 codes and UE8M0 block scales of ``x``, in the matmul's layout.

    The fused quantize emits the interleaved layout on SM100; a trace
    for any other device gets rank-2 scales, which are interleaved here so
    the reference arms keep tracing there. AMD keeps them rank-2, the
    layout its matmul reads.
    """
    if int(x.shape[-1]) % 32:
        raise ValueError("MXFP8 activation K must be divisible by 32")
    codes, scales = quantize_dynamic_block_scaled(
        ops.cast(x, DType.bfloat16),
        sf_vector_size=32,
        scales_type=DType.float8_e8m0fnu,
        out_type=DType.float8_e4m3fn,
    )
    if scales.rank == 2 and not _is_amd_gpu():
        scales = block_scales_interleave(scales, sf_vector_size=32)
    return codes, scales


@dataclass(frozen=True)
class Mxfp8Rows:
    """Activation codes and scales in the matmul's interleaved layout."""

    codes: Tensor
    scales: Tensor


def _check_compact(weight: TensorValue, scale: TensorValue) -> None:
    """Accept ceil-div scales; matmul pads N while load stacking needs full blocks."""
    if weight.rank != 2 or scale.rank != 2:
        raise ValueError("V4.1 dense weights and scales must be rank-2")
    rows, cols = (int(d) for d in weight.shape)
    expected = ((rows + 31) // 32, cols // 32)
    if (
        cols % 32
        or tuple(int(d) for d in scale.shape) != expected
        or weight.dtype != DType.float8_e4m3fn
        or scale.dtype != DType.float8_e8m0fnu
    ):
        raise ValueError(
            f"V4.1 dense weights require E4M3 and compact E8M0 scales "
            f"{expected}, got {weight.shape} and {scale.shape}"
        )


def _matmul(
    codes: TensorValue,
    a_scales: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
) -> TensorValue:
    """Quantized ``codes @ weight.T`` using compact MXFP8 weights.

    Padding to 32 lets ceil-div scales cover rows; load stacking needs full blocks.
    Expansion is about weight bytes / 32, per site per step.
    """
    _check_compact(weight, scale)
    rows = int(weight.shape[0])
    padded_rows = (rows + 31) // 32 * 32
    if padded_rows != rows:
        weight = ops.pad(weight, [0, padded_rows - rows, 0, 0])
    expanded = ops.repeat_interleave(scale, 32, axis=0)
    if _is_amd_gpu():
        return _matmul_amd(codes, a_scales, weight, expanded)[:, :rows]
    b_scales = block_scales_interleave(expanded, sf_vector_size=32)
    if mxfp8_splitk_enabled() and _is_sm10x_gpu():
        out = ops.custom(
            "matmul.mxfp8.cluster_splitk",
            device=codes.device,
            values=[codes, weight, a_scales, b_scales],
            out_types=[
                TensorType(
                    DType.bfloat16,
                    [codes.shape[0], padded_rows],
                    codes.device,
                )
            ],
        )[0].tensor
    else:
        out = dynamic_block_scaled_matmul(
            codes,
            weight,
            a_scales,
            b_scales,
            sf_vector_size=32,
            out_type=DType.bfloat16,
        )
    return out[:, :rows]


# The AMD block-scaled matmul tiles N and K in 128-element steps.
_AMD_TILE = 128


def _matmul_amd(
    codes: TensorValue,
    a_scales: TensorValue,
    weight: TensorValue,
    b_scales: TensorValue,
) -> TensorValue:
    """``codes @ weight.T`` on AMD, both operands with row-major scales.

    N and K are zero-padded to whole tiles: the kernel rejects a partial K
    tile (a TP shard of the shared expert's ``w2``) and, past 16 rows,
    returns wrong values for a partial N tile. Zero codes add nothing to
    the sum, and the caller slices the padded columns off.
    """
    k_pad = -int(codes.shape[1]) % _AMD_TILE
    n_pad = -int(weight.shape[0]) % _AMD_TILE
    # E8M0 has no zero; any scale times a zero code is zero.
    if k_pad:
        codes = ops.pad(codes, [0, 0, 0, k_pad])
        a_scales = ops.pad(a_scales, [0, 0, 0, k_pad // 32], value=1.0)
    if k_pad or n_pad:
        weight = ops.pad(weight, [0, n_pad, 0, k_pad])
        b_scales = ops.pad(b_scales, [0, n_pad, 0, k_pad // 32], value=1.0)
    return dynamic_block_scaled_matmul_amd(
        codes, weight, a_scales, b_scales, out_type=DType.bfloat16
    )


def _dense(
    x: TensorValue, weight: TensorValue, scale: TensorValue
) -> TensorValue:
    """``x @ weight.T`` with ``x`` quantized on the way in; see :func:`_matmul`."""
    _check_compact(weight, scale)
    return _matmul(*_quantize(x), weight, scale)


def _dense_rule(
    x: TensorLayout, weight: TensorLayout, scale: TensorLayout
) -> list[AxisAssignment]:
    return [
        AxisAssignment((R, R, R), (R,)),
        AxisAssignment((R, Sharded(0), Sharded(0)), (Sharded(1),)),
        AxisAssignment((Sharded(1), Sharded(1), Sharded(1)), (P,)),
        AxisAssignment((Sharded(0), R, R), (Sharded(0),)),
    ]


_dense_op = F.functional(_dense, rule=_dense_rule)


def _dense_rule_quantized(
    codes: TensorLayout,
    a_scales: TensorLayout,
    weight: TensorLayout,
    scale: TensorLayout,
) -> list[AxisAssignment]:
    """Keep activation scale blocks intact by avoiding a K split."""
    return [
        AxisAssignment((R, R, R, R), (R,)),
        AxisAssignment((R, R, Sharded(0), Sharded(0)), (Sharded(1),)),
        AxisAssignment((Sharded(0), Sharded(0), R, R), (Sharded(0),)),
    ]


_dense_quantized_op = F.functional(_matmul, rule=_dense_rule_quantized)


def _swiglu_dense(
    gate_up: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    limit: float,
) -> TensorValue:
    """Computes the clamped SwiGLU of a ``[gate | up]`` row.

    The activation is fused into the quantize that feeds ``weight``.

    ``limit`` clamps ``gate`` above and ``up`` on both sides; ``0`` leaves
    the activation unclamped. Off SM100 the kernel is unavailable, so the
    activation runs as graph ops and :func:`_dense` quantizes it.
    """
    _check_compact(weight, scale)
    if _is_sm10x_gpu():
        codes, a_scales = swiglu_quantize_dynamic_block_scaled(
            gate_up,
            GatedActivation("silu", limit=limit),
            sf_vector_size=32,
            scales_type=DType.float8_e8m0fnu,
            out_type=DType.float8_e4m3fn,
        )
        return _matmul(codes, a_scales, weight, scale)
    half = int(gate_up.shape[1]) // 2
    gate = ops.cast(gate_up[:, :half], DType.float32)
    up = ops.cast(gate_up[:, half:], DType.float32)
    if limit > 0:
        gate = ops.min(gate, limit)
        up = ops.min(ops.max(up, -limit), limit)
    return _dense(ops.cast(ops.silu(gate) * up, DType.bfloat16), weight, scale)


def _swiglu_dense_rule(
    gate_up: TensorLayout,
    weight: TensorLayout,
    scale: TensorLayout,
    limit: float,
) -> list[AxisAssignment]:
    return _dense_rule(gate_up, weight, scale)


swiglu_dense_op = F.functional(_swiglu_dense, rule=_swiglu_dense_rule)


def _shared_ffn(
    codes: TensorValue,
    a_scales: TensorValue,
    w13: TensorValue,
    w13_scale: TensorValue,
    w2: TensorValue,
    w2_scale: TensorValue,
    limit: float,
) -> TensorValue:
    """``down(swiglu(gate_up(x)))`` of MXFP8 tokens as one op, bf16 out.

    ``dsv41.shared_ffn.mxfp8`` fuses the clamped SwiGLU and its quantize
    into the gate_up GEMM at decode M and runs the unfused ops past it; its
    bits are those of :meth:`MXFP8Linear.forward_quantized` followed by
    :meth:`MXFP8Linear.forward_swiglu`. SM100 only.
    """
    _check_compact(w13, w13_scale)
    _check_compact(w2, w2_scale)
    rows = codes.shape[0]
    n13 = int(w13.shape[0])
    hidden = int(w2.shape[0])
    inter = n13 // 2
    if n13 % 256 or hidden % 32 or int(w2.shape[1]) != inter:
        raise ValueError(
            f"shared FFN weights {w13.shape} and {w2.shape} do not chain"
        )

    def interleaved(scale: TensorValue) -> TensorValue:
        return block_scales_interleave(
            ops.repeat_interleave(scale, 32, axis=0), sf_vector_size=32
        )

    device = codes.device
    results = ops.custom(
        "dsv41.shared_ffn.mxfp8",
        device=device,
        values=[
            codes,
            a_scales,
            w13,
            interleaved(w13_scale),
            w2,
            interleaved(w2_scale),
        ],
        out_types=[
            TensorType(DType.bfloat16, [rows, hidden], device),
            TensorType(DType.bfloat16, [rows, n13], device),
            TensorType(DType.float8_e4m3fn, [rows, inter], device),
            TensorType(
                DType.float8_e8m0fnu,
                [ceildiv(rows, Dim(128)), inter // 128, 32, 4, 4],
                device,
            ),
        ],
        parameters={"swiglu_limit": limit},
    )
    return results[0].tensor


def _shared_ffn_rule(
    codes: TensorLayout,
    a_scales: TensorLayout,
    w13: TensorLayout,
    w13_scale: TensorLayout,
    w2: TensorLayout,
    w2_scale: TensorLayout,
    limit: float,
) -> list[AxisAssignment]:
    """Whole weights: the token rows replicate or split, never K or N."""
    return [
        AxisAssignment((R, R, R, R, R, R), (R,)),
        AxisAssignment((Sharded(0), Sharded(0), R, R, R, R), (Sharded(0),)),
    ]


shared_ffn_op = F.functional(_shared_ffn, rule=_shared_ffn_rule)
"""The data-parallel shared expert as one op; see :func:`_shared_ffn`."""


def _dense_rope_tail(
    x: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    cos_sin: TensorValue,
    head_dim: int,
) -> TensorValue:
    """:func:`_dense`, then each ``head_dim`` output head's RoPE tail rotated.

    On SM100 the rotation runs in the matmul's epilogue, so the output is
    written once; elsewhere it is the matmul followed by the rotation.
    ``cos_sin`` is ``[T, rope_dim // 2, 2]`` float32, one row per token.
    """
    return _rope_tail_matmul(*_quantize(x), weight, scale, cos_sin, head_dim)


def _rope_tail_matmul(
    codes: TensorValue,
    a_scales: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    cos_sin: TensorValue,
    head_dim: int,
) -> TensorValue:
    _check_compact(weight, scale)
    rope_dim = int(cos_sin.shape[-2]) * 2
    if not (mxfp8_splitk_enabled() and _is_sm10x_gpu()):
        out = _matmul(codes, a_scales, weight, scale)
        heads = ops.reshape(
            out, [1, -1, int(out.shape[1]) // head_dim, head_dim]
        )
        return ops.reshape(
            apply_rope_tail_values(heads, cos_sin, rope_dim), out.shape
        )
    b_scales = block_scales_interleave(
        ops.repeat_interleave(scale, 32, axis=0), sf_vector_size=32
    )
    return ops.custom(
        "matmul.mxfp8.rope_tail",
        device=codes.device,
        values=[
            codes,
            weight,
            a_scales,
            b_scales,
            ops.reshape(cos_sin, [-1, rope_dim]),
        ],
        out_types=[
            TensorType(
                DType.bfloat16, [codes.shape[0], weight.shape[0]], codes.device
            )
        ],
        parameters={"head_dim": head_dim, "rope_dim": rope_dim},
    )[0].tensor


def _dense_rope_tail_rule(
    x: TensorLayout,
    weight: TensorLayout,
    scale: TensorLayout,
    cos_sin: TensorLayout,
    head_dim: int,
) -> list[AxisAssignment]:
    """Returns ``wq_b``'s placements, which shard whole heads by rows.

    ``cos_sin`` stays replicated, since it shares ``x``'s row axis.
    """
    return [
        AxisAssignment((R, R, R, R), (R,)),
        AxisAssignment((R, Sharded(0), Sharded(0), R), (Sharded(1),)),
        AxisAssignment((Sharded(0), R, R, Sharded(0)), (Sharded(0),)),
    ]


dense_rope_tail_op = F.functional(_dense_rope_tail, rule=_dense_rope_tail_rule)


def _rope_tail_matmul_rule(
    codes: TensorLayout,
    a_scales: TensorLayout,
    weight: TensorLayout,
    scale: TensorLayout,
    cos_sin: TensorLayout,
    head_dim: int,
) -> list[AxisAssignment]:
    """Keep activation scale blocks intact by avoiding a K split."""
    return [
        AxisAssignment((R, R, R, R, R), (R,)),
        AxisAssignment((R, R, Sharded(0), Sharded(0), R), (Sharded(1),)),
        AxisAssignment(
            (Sharded(0), Sharded(0), R, R, Sharded(0)), (Sharded(0),)
        ),
    ]


rope_tail_matmul_op = F.functional(
    _rope_tail_matmul, rule=_rope_tail_matmul_rule
)


def trace_device_is_gpu(device: object) -> bool:
    """Recognize GPU devices from either graph or driver values."""
    if isinstance(device, DeviceRef):
        return device.is_gpu()
    return isinstance(device, Accelerator)


def block_diagonal_woa_supported(
    device: object, k: int, group_rows: int
) -> bool:
    """Whether a grouped site can run as one block-diagonal launch.

    The op is SM100-only. It also needs whole 128-column scale tiles along
    K, and its B-scales are one interleave over the whole shard split per
    group by a view, so a group must cover whole 128-row interleave
    blocks. A site that misses any of these -- rank 64 included --
    keeps the grouped reference launch, which needs only whole 32-row
    blocks.
    """
    return (
        trace_device_is_gpu(device)
        and not _is_apple_gpu()
        and _is_sm10x_gpu()
        and k % 128 == 0
        and group_rows % 128 == 0
    )


def norm_quantize_store_supported(
    device: object, q_cols: int, kv_cols: int
) -> bool:
    """Whether the device supports fused q/kv norm, quantization, and storage."""
    return (
        trace_device_is_gpu(device)
        and not _is_apple_gpu()
        and _is_sm10x_gpu()
        and q_cols % 256 == 0
        and kv_cols % 256 == 0
    )


def _grouped_dense(
    x: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    group_rows: int,
    rope: tuple[TensorValue, int] | None = None,
) -> TensorValue:
    """Run grouped MXFP8 projections, fusing supported groups into one launch."""
    _check_compact(weight, scale)
    rows = int(weight.shape[0])
    if rows % group_rows:
        raise ValueError(
            f"grouped weight holds {rows} rows, not a whole multiple of the"
            f" {group_rows}-row group"
        )
    if group_rows % 32:
        # A rank below a whole 32-row scale block has no scale rows for
        # its own group: the reference arm would slice its compact scales
        # an empty range, and the single-group dense path would read a
        # degenerate zero-row scale leaf as fabricated unit scales.
        raise ValueError(
            f"group rank {group_rows} must hold whole 32-row scale blocks"
        )
    groups = rows // group_rows
    block_diagonal = groups > 1 and block_diagonal_woa_supported(
        x.device, int(weight.shape[1]), group_rows
    )
    if rope is not None and not block_diagonal:
        # The other arms quantize ``x`` as given, so an un-rotated ``x``
        # would silently drop the rotation.
        raise ValueError(
            "the fused inverse rope needs the block-diagonal wo_a launch"
        )
    if groups == 1:
        return _dense(x, weight, scale)
    if block_diagonal:
        return _grouped_dense_block_diagonal(x, weight, scale, group_rows, rope)
    return _grouped_dense_reference(x, weight, scale, group_rows)


def _grouped_dense_block_diagonal(
    x: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    group_rows: int,
    rope: tuple[TensorValue, int] | None = None,
) -> TensorValue:
    """The production launch: one token-major quantize, one matmul.

    The whole-width quantize's codes and interleaved scales are
    byte-identical to the per-group chains the reference arm runs (the
    per-32 amax blocks never straddle a group boundary), so the matmul
    reads the same values the grouped launch would -- without the
    per-group chains, their interleaves and the per-group concat of the
    products.

    With ``rope`` the quantize also rotates each head's tail back, through
    the rope-quantize op.
    """
    if rope is None:
        codes, a_scales = _quantize(x)
    else:
        cos_sin, head_dim = rope
        codes, a_scales = rope_quantize_dynamic_block_scaled(
            x,
            cos_sin,
            head_dim,
            inverse=True,
            sf_vector_size=32,
            scales_type=DType.float8_e8m0fnu,
            out_type=DType.float8_e4m3fn,
        )
    return _block_diagonal_matmul(codes, a_scales, weight, scale, group_rows)


def _block_diagonal_matmul(
    codes: TensorValue,
    a_scales: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    group_rows: int,
) -> TensorValue:
    """The block-diagonal launch over quantized activations."""
    # The weight-side interleave is the same bytes the reference arm
    # builds per group, unsplit: [rows / 128, k / 128, 32, 4, 4].
    expanded = ops.repeat_interleave(scale, 32, axis=0)
    b_scales = block_scales_interleave(expanded, sf_vector_size=32)
    return mxfp8_block_diagonal(
        codes, weight, a_scales, b_scales, int(weight.shape[0]) // group_rows
    )


def _grouped_dense_quantized(
    codes: TensorValue,
    a_scales: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    group_rows: int,
) -> TensorValue:
    """Run grouped MXFP8 matmul on pre-quantized rows."""
    _check_compact(weight, scale)
    return _block_diagonal_matmul(codes, a_scales, weight, scale, group_rows)


def _grouped_dense_reference(
    x: TensorValue,
    weight: TensorValue,
    scale: TensorValue,
    group_rows: int,
) -> TensorValue:
    """Reference grouped MXFP8 projection with one launch per group."""
    groups = int(weight.shape[0]) // group_rows
    width = int(x.shape[-1]) // groups
    outputs: list[TensorValue] = []
    for j in range(groups):
        codes, a_scales = _quantize(x[:, j * width : (j + 1) * width])
        # Group j's compact scale rows are its own weight rows' blocks:
        # the leaf's rows are group-ordered.
        blocks = scale[j * group_rows // 32 : (j + 1) * group_rows // 32]
        group_weight = weight[j * group_rows : (j + 1) * group_rows]
        if _is_amd_gpu():
            outputs.append(_matmul(codes, a_scales, group_weight, blocks))
            continue
        b_scales = block_scales_interleave(
            ops.repeat_interleave(blocks, 32, axis=0), sf_vector_size=32
        )
        outputs.append(
            dynamic_block_scaled_matmul(
                codes,
                group_weight,
                a_scales,
                b_scales,
                sf_vector_size=32,
                out_type=DType.bfloat16,
            )
        )
    return ops.concat(outputs, axis=1)


def _grouped_dense_rule(
    x: TensorLayout,
    weight: TensorLayout,
    scale: TensorLayout,
    group_rows: int,
    rope: tuple[TensorLayout, int] | None = None,
) -> list[AxisAssignment]:
    """Returns the grouped projection's placements.

    The rope table (``cos_sin``) shares ``x``'s row axis and stays replicated
    under a TP column split.
    """
    if rope is None:
        return [
            AxisAssignment((R, R, R), (R,)),
            AxisAssignment((Sharded(0), R, R), (Sharded(0),)),
            AxisAssignment((Sharded(1), Sharded(0), Sharded(0)), (Sharded(1),)),
        ]
    return [
        AxisAssignment((R, R, R, R), (R,)),
        AxisAssignment((Sharded(0), R, R, Sharded(0)), (Sharded(0),)),
        AxisAssignment((Sharded(1), Sharded(0), Sharded(0), R), (Sharded(1),)),
    ]


grouped_dense_op = F.functional(_grouped_dense, rule=_grouped_dense_rule)
# No sharding rule: only the single-device-per-rank layouts run it, where
# the K slices that a tensor-parallel split would pair with weight shards do
# not exist.
grouped_dense_quantized_op = F.functional(_grouped_dense_quantized)


class MXFP8Linear(Module[[Tensor], Tensor]):
    """A bias-free E4M3 projection with compact 32x32 E8M0 scales.

    Args:
        in_dim: Input width, divisible by 32.
        out_dim: Output width; a partial final scale block is trimmed.
    """

    weight: Tensor
    scale: Tensor

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        if in_dim % 32:
            raise ValueError("MXFP8 input width must be divisible by 32")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = Tensor.zeros((out_dim, in_dim), dtype=DType.float8_e4m3fn)
        self.scale = Tensor.zeros(
            ((out_dim + 31) // 32, in_dim // 32), dtype=DType.float8_e8m0fnu
        )

    def shard(self, axis: int, mesh: DeviceMesh) -> "MXFP8Linear":
        """Shards compact leaves together, on whole 32-element blocks."""
        if axis not in (0, 1) or int(self.weight.shape[axis]) % (
            32 * mesh.num_devices
        ):
            raise ValueError(
                "TP slices must contain whole 32-element scale blocks"
            )
        mapping = DeviceMapping(mesh, (Sharded(axis),))
        self.weight = self.weight.to(mapping)
        self.scale = self.scale.to(mapping)
        if mesh.num_devices == 1:
            # Single-device realization canonicalizes placements to R;
            # retain the checkpoint's S0/S1 intent without moving data.
            self.weight = self.weight.rebind_mapping(
                DeviceMapping(self.weight.mesh, (Sharded(axis),))
            )
            self.scale = self.scale.rebind_mapping(
                DeviceMapping(self.scale.mesh, (Sharded(axis),))
            )
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Quantizes 1x32 activation groups and applies the projection."""
        if isinstance(self.weight, FP8BlockTensor):
            raise ValueError(
                "V4.1 requires compact E8M0 scales, not FP8BlockTensor"
            )
        return _dense_op(x, self.weight, self.scale)

    def forward_quantized(self, x: Mxfp8Rows) -> Tensor:
        """:meth:`forward` on an activation that arrives already quantized."""
        if isinstance(self.weight, FP8BlockTensor):
            raise ValueError(
                "V4.1 requires compact E8M0 scales, not FP8BlockTensor"
            )
        return _dense_quantized_op(x.codes, x.scales, self.weight, self.scale)

    def forward_swiglu(self, gate_up: Tensor, limit: float | None) -> Tensor:
        """Applies the clamped SwiGLU of ``gate_up``, then this projection.

        ``gate_up`` is ``[gate | up]`` per row. ``limit=None`` leaves the
        activation unclamped.
        """
        if isinstance(self.weight, FP8BlockTensor):
            raise ValueError(
                "V4.1 requires compact E8M0 scales, not FP8BlockTensor"
            )
        return swiglu_dense_op(gate_up, self.weight, self.scale, limit or 0.0)

    def forward_rope_tail(
        self, x: Tensor, cos_sin: Tensor, head_dim: int
    ) -> Tensor:
        """:meth:`forward`, with each output head's RoPE tail rotated."""
        if isinstance(self.weight, FP8BlockTensor):
            raise ValueError(
                "V4.1 requires compact E8M0 scales, not FP8BlockTensor"
            )
        return dense_rope_tail_op(x, self.weight, self.scale, cos_sin, head_dim)

    def forward_quantized_rope_tail(
        self, x: Mxfp8Rows, cos_sin: Tensor, head_dim: int
    ) -> Tensor:
        """:meth:`forward_rope_tail` on an activation that arrives quantized."""
        if isinstance(self.weight, FP8BlockTensor):
            raise ValueError(
                "V4.1 requires compact E8M0 scales, not FP8BlockTensor"
            )
        return rope_tail_matmul_op(
            x.codes, x.scales, self.weight, self.scale, cos_sin, head_dim
        )


class ConcatenatedMXFP8Linear(TransparentModule[[Tensor], Tensor]):
    """One projection over two stored checkpoint projections.

    The transparent container retains the checkpoint's sibling names. Only
    weights feed the concatenations, so compilation can hoist them into init.
    """

    def __init__(
        self, in_dim: int, first: tuple[str, int], second: tuple[str, int]
    ) -> None:
        super().__init__()
        self._first_name, self._second_name = first[0], second[0]
        self._concat_mesh: DeviceMesh | None = None
        setattr(self, first[0], MXFP8Linear(in_dim, first[1]))
        setattr(self, second[0], MXFP8Linear(in_dim, second[1]))

    def shard(self, axis: int, mesh: DeviceMesh) -> "ConcatenatedMXFP8Linear":
        """Shards each checkpoint projection before concatenating local rows."""
        for name in (self._first_name, self._second_name):
            getattr(self, name).shard(axis, mesh)
        self._concat_mesh = mesh if axis == 0 else None
        return self

    def _concatenate(self, field: str) -> Tensor:
        values = [
            getattr(getattr(self, name), field)
            for name in (self._first_name, self._second_name)
        ]
        if self._concat_mesh is not None:
            # Gate and up rows must stay paired within each TP rank, as in
            # the converted checkpoint's rank-interleaved w13 projection.
            return F.call_on_mesh(
                F.concat,
                self._concat_mesh,
                out_specs=DeviceMapping(self._concat_mesh, (Sharded(0),)),
            )(values, axis=0)
        return F.concat(values, axis=0)

    @property
    def weight(self) -> Tensor:
        """Concatenates stored code rows without changing their bytes."""
        return self._concatenate("weight")

    @property
    def scale(self) -> Tensor:
        """Concatenates the corresponding compact block-scale rows."""
        return self._concatenate("scale")

    def forward(self, x: Tensor) -> Tensor:
        """Quantizes the activation once for both stored projections."""
        return _dense_op(x, self.weight, self.scale)

    def forward_quantized(self, x: Mxfp8Rows) -> Tensor:
        """Projects an activation that is already quantized."""
        return _dense_quantized_op(x.codes, x.scales, self.weight, self.scale)
