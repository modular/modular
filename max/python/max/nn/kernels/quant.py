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

"""Quantized kernels as ``Tensor`` ops, with their sharding rules.

Each kernel from :mod:`max.nn._graph_ops` is wrapped with
:func:`~max.functional.functional` and the rule that says how it
runs on sharded inputs. :mod:`max.nn.common_layers.quant_ops` dispatches onto these, and the
on-the-fly quantizers in :mod:`max.nn.common_layers.quant_tensor` call them directly; this module
imports neither, so both can depend on it.

``quantize_static_scaled_float8`` and ``quantized_matmul`` carry no rule:
call them on single-device tensors, such as inside
:func:`~max.functional.call_on_mesh`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, TensorType, TensorValue, ops
from max.nn._graph_ops import (
    BLOCKWISE_FP8_LANE_BYTES,
    _apple_int8_w8a8_matmul,
    _apple_weight_only_block_scaled_matmul,
    amd_mega_ffn_workspace_words,
    preshuffle_block_scaled_b,
    stack_blockwise_fp8_b,
)
from max.nn._graph_ops import (
    block_scales_interleave as _block_scales_interleave,
)
from max.nn._graph_ops import (
    dynamic_block_scaled_matmul as _dynamic_block_scaled_matmul,
)
from max.nn._graph_ops import (
    dynamic_block_scaled_matmul_amd as _dynamic_block_scaled_matmul_amd,
)
from max.nn._graph_ops import dynamic_scaled_matmul as _dynamic_scaled_matmul
from max.nn._graph_ops import (
    grouped_dynamic_block_scaled_matmul_amd as _grouped_dynamic_block_scaled_matmul_amd,
)
from max.nn._graph_ops import (
    grouped_dynamic_scaled_fp8_matmul as _grouped_dynamic_scaled_fp8_matmul,
)
from max.nn._graph_ops import (
    grouped_ffn_blockwise_fp8_amd as _grouped_ffn_blockwise_fp8_amd,
)
from max.nn._graph_ops import (
    grouped_matmul_block_scaled as _grouped_matmul_block_scaled,
)
from max.nn._graph_ops import (
    grouped_matmul_blocked_swiglu as _grouped_matmul_blocked_swiglu,
)
from max.nn._graph_ops import (
    grouped_quantize_dynamic_block_scaled as _grouped_quantize_dynamic_block_scaled,
)
from max.nn._graph_ops import (
    layer_norm_quantize_dynamic_scaled_float8 as _layer_norm_quantize_dynamic_scaled_float8,
)
from max.nn._graph_ops import (
    moe_fp8_host_usage_stats as _moe_fp8_host_usage_stats,
)
from max.nn._graph_ops import mxfp4_dequant as _mxfp4_dequant
from max.nn._graph_ops import mxfp8_dequant as _mxfp8_dequant
from max.nn._graph_ops import nvfp4_dequant as _nvfp4_dequant
from max.nn._graph_ops import (
    quantize_block_scaled_with_amax as _quantize_block_scaled_with_amax,
)
from max.nn._graph_ops import (
    quantize_dynamic_block_scaled as _quantize_dynamic_block_scaled,
)
from max.nn._graph_ops import (
    quantize_dynamic_block_scaled_mxfp4 as _quantize_dynamic_block_scaled_mxfp4,
)
from max.nn._graph_ops import (
    quantize_dynamic_scaled_float8 as _quantize_dynamic_scaled_float8,
)
from max.nn._graph_ops import (
    quantize_static_scaled_float8 as _quantize_static_scaled_float8,
)
from max.nn._graph_ops import (
    rms_norm_quantize_dynamic_scaled_float8 as _rms_norm_quantize_dynamic_scaled_float8,
)
from max.nn._graph_ops import (
    rms_norm_quantize_dynamic_scaled_float8_dual as _rms_norm_quantize_dynamic_scaled_float8_dual,
)
from max.nn._graph_ops.moe_quant import _gated_activation_ops
from max.nn._graph_ops.quant import quantized_matmul as _quantized_matmul
from max.nn.activation import GatedActivation
from max.nn.quant_config import InputScaleSpec, WeightScaleSpec
from max.tensor.sharding.action import AxisAssignment
from max.tensor.sharding.cost import P, R
from max.tensor.sharding.placements import Placement, Sharded
from max.tensor.sharding.types import TensorLayout


def _transpose2d_placement(p: Placement) -> Placement:
    """Map a rank-2 tensor placement to its transpose (swap axes 0 and 1).

    The activation block scales produced by
    :func:`quantize_dynamic_scaled_float8` are laid out transposed relative to
    the activations they describe (``[K / block_k, M]`` vs ``[M, K]``), so a
    shard of the activations on tensor axis ``a`` corresponds to a shard of the
    scales on axis ``1 - a``. :class:`~max.tensor.sharding.Replicated`
    and :class:`~max.tensor.sharding.Partial` placements are unchanged.
    """
    if isinstance(p, Sharded):
        return Sharded(axis=1 - p.axis)
    return p


def _follow_input_rows(
    x: TensorLayout,
    scales_placement: Callable[[Placement], Placement] | None = None,
) -> list[AxisAssignment]:
    """Returns rows whose results follow the rank-2 input's placement.

    Covers a replicated input (the common case), a contraction-sharded input
    (``o_proj`` under tensor parallelism), and a row-sharded input (sequence /
    data parallel). There is no partial-sum row: quantizing is not linear,
    so a partial input is reduced first.

    Args:
        x: The rank-2 input whose placement the results follow.
        scales_placement: The placement of the block scales a quantize op
            also returns, given the data's placement. ``None`` for an op
            with one result.
    """

    def outputs(p: Placement) -> tuple[Placement, ...]:
        return (p,) if scales_placement is None else (p, scales_placement(p))

    return [
        AxisAssignment((p,), outputs(p)) for p in (R, Sharded(0), Sharded(1))
    ]


def _quantize_rule(x: TensorLayout, *extras: Any) -> list[AxisAssignment]:
    """Sharding rule for dynamic FP8 activation quantization.

    The FP8 data output follows the input placement; the block-scale output
    is its transpose.
    """
    return _follow_input_rows(x, _transpose2d_placement)


def _rms_norm_quantize_rule(
    x: TensorLayout,
    gamma: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the fused RMSNorm + block-scaled FP8 quantize.

    The norm reduces the sum of squares over the whole row, so the rows are
    the ones :func:`~max.tensor.sharding.rules.rms_norm_rule` allows: a
    replicated input, or one sharded on a leading (pre-norm) axis. A
    contraction-sharded input would normalize by a partial sum of squares on
    each device, so it is left out and the cost model reshards instead. The
    norm weight is replicated for every placement the activation can take.
    """
    leading = range(x.rank - gamma.rank)
    return [
        AxisAssignment((axis, R), (axis, _transpose2d_placement(axis)))
        for axis in (R, *(Sharded(d) for d in leading))
    ]


def _scaled_matmul_rule(
    a: TensorLayout,
    b: TensorLayout,
    a_scales: TensorLayout,
    b_scales: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the block-scaled FP8 matmul ``a @ b.T``.

    ``a`` is ``[M, K]`` and ``b`` (Linear-convention weight) is ``[N, K]``, so
    the output is ``[M, N]``. The activation scales ``a_scales`` are
    ``[K / block_k, M]`` (transposed) while the weight scales ``b_scales`` are
    ``[N / block_m, K / block_k]``. The rows mirror the bf16 matmul strategies:
    column-parallel weights (shard ``N``), row-parallel weights (shard the
    ``K`` contraction, producing a partial sum), and row-sharded activations.
    """
    return [
        AxisAssignment((R, R, R, R), (R,)),
        # Column-parallel: weight rows (N) sharded -> output columns (N).
        AxisAssignment((R, Sharded(0), R, Sharded(0)), (Sharded(1),)),
        # Row-parallel: contraction (K) sharded on every operand -> partial.
        AxisAssignment((Sharded(1), Sharded(1), Sharded(0), Sharded(1)), (P,)),
        # Row-sharded activations (sequence / data parallel) -> output rows.
        AxisAssignment((Sharded(0), R, Sharded(1), R), (Sharded(0),)),
    ]


def _grouped_scaled_matmul_rule(
    hidden_states: TensorLayout,
    weight: TensorLayout,
    a_scales: TensorLayout,
    b_scales: TensorLayout,
    expert_start_indices: TensorLayout,
    expert_ids: TensorLayout,
    expert_usage_stats_host: TensorLayout,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    out_type: DType = DType.bfloat16,
    static_grid_z: bool = False,
    decode_grid_m_cap: int = 0,
) -> list[AxisAssignment]:
    """Sharding rule for the FP8 block-scaled grouped (MoE) matmul."""
    return [
        AxisAssignment((R, R, R, R, R, R, R), (R,)),
        # Column-parallel: weight's N (out) axis sharded -> output's N axis.
        AxisAssignment((R, Sharded(1), R, Sharded(1), R, R, R), (Sharded(1),)),
        # Row-parallel: weight's K (contraction) axis sharded, matched by
        # hidden_states' K axis; a_scales is transposed relative to
        # hidden_states, so its matching axis is 0 -> partial sum.
        AxisAssignment(
            (Sharded(1), Sharded(2), Sharded(0), Sharded(2), R, R, R), (P,)
        ),
    ]


def _block_scaled_quantize_rule(
    input: TensorLayout,
    tensor_sf: TensorLayout | float = 1.0,
    sf_vector_size: int = 16,
    scales_type: DType = DType.float8_e4m3fn,
    out_type: DType = DType.uint8,
) -> list[AxisAssignment]:
    """Sharding rule for dynamic block quantization (NVFP4 or MXFP8)."""
    rows = _follow_input_rows(input, lambda placement: placement)
    if not isinstance(tensor_sf, TensorLayout):
        return rows
    return [
        AxisAssignment((*row.needed_inputs, R), row.outputs) for row in rows
    ]


def _block_scaled_with_amax_rule(
    input: TensorLayout,
    block_amax: TensorLayout,
    tensor_sf: TensorLayout | float = 1.0,
    sf_vector_size: int = 16,
) -> list[AxisAssignment]:
    """Sharding rule for NVFP4 quantization with each block's amax given.

    ``block_amax`` holds one value per block of the input, so it is placed
    as the input is.
    """
    rows = [
        AxisAssignment((*row.needed_inputs, row.needed_inputs[0]), row.outputs)
        for row in _follow_input_rows(input, lambda placement: placement)
    ]
    if not isinstance(tensor_sf, TensorLayout):
        return rows
    return [
        AxisAssignment((*row.needed_inputs, R), row.outputs) for row in rows
    ]


def _mxfp4_quantize_rule(
    input: TensorLayout,
    scales_type: DType = DType.float8_e8m0fnu,
    out_type: DType = DType.uint8,
) -> list[AxisAssignment]:
    """Sharding rule for the dedicated MXFP4 quantize op.

    Simpler than :func:`_block_scaled_quantize_rule`: MXFP4 is pure block
    scaling, so there is no ``tensor_sf`` operand to append a row for.
    """
    return _follow_input_rows(input, lambda placement: placement)


def _int8_matmul_rule(
    a: TensorLayout,
    b: TensorLayout,
    b_scale: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the int8 W8A8 matmul ``a @ b.T``.

    ``a`` is ``[M, K]``, ``b`` (Linear-convention weight) is ``[N, K]`` and
    its per-row scale ``b_scale`` is ``[N, 1]``, so the output is ``[M, N]``.
    The op quantizes each row of ``a`` over its whole ``K``, so the
    contraction does not split: the weight splits by its rows, or the
    activation by its rows.
    """
    return [
        AxisAssignment((R, R, R), (R,)),
        # Column-parallel: weight rows (N) and their scales -> output columns.
        AxisAssignment((R, Sharded(0), Sharded(0)), (Sharded(1),)),
        # Row-sharded activations (sequence / data parallel) -> output rows.
        AxisAssignment((Sharded(0), R, R), (Sharded(0),)),
    ]


def _weight_only_matmul_rule(
    a: TensorLayout,
    b: TensorLayout,
    b_scales: TensorLayout,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Sharding rule for the weight-only block-scaled matmul ``a @ b.T``.

    ``a`` is the float ``[M, K]`` activation, ``b`` the packed ``[N, K // 2]``
    weight and ``b_scales`` its ``[N, K // 16]`` block scales. The activation
    is not quantized, so the contraction splits like a plain matmul's.
    """
    return [
        AxisAssignment((R, R, R), (R,)),
        # Column-parallel: weight rows (N) sharded -> output columns (N).
        AxisAssignment((R, Sharded(0), Sharded(0)), (Sharded(1),)),
        # Row-parallel: contraction (K) sharded on every operand -> partial.
        AxisAssignment((Sharded(1), Sharded(1), Sharded(1)), (P,)),
        # Row-sharded activations (sequence / data parallel) -> output rows.
        AxisAssignment((Sharded(0), R, R), (Sharded(0),)),
    ]


def _nvfp4_interleave_rule(
    scales: TensorLayout, *extras: Any
) -> list[AxisAssignment]:
    """Sharding rule for ``block_scales_interleave`` (rank-2 -> rank-5)."""
    return _follow_input_rows(scales)


def _nvfp4_matmul_rule(
    a: TensorLayout,
    b: TensorLayout,
    a_scales: TensorLayout,
    b_scales: TensorLayout,
    tensor_sf: TensorLayout | float = 1.0,
    sf_vector_size: int = 16,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Sharding rule for the block-scaled NVFP4 matmul ``a @ b.T``."""
    rows = [
        AxisAssignment((R, R, R, R), (R,)),
        # Column-parallel: weight rows (N) sharded -> output columns (N).
        AxisAssignment((R, Sharded(0), R, Sharded(0)), (Sharded(1),)),
        # Row-parallel: contraction (K) sharded on every operand -> partial.
        AxisAssignment((Sharded(1), Sharded(1), Sharded(1), Sharded(1)), (P,)),
        # Row-sharded activations (sequence / data parallel) -> output rows.
        AxisAssignment((Sharded(0), R, Sharded(0), R), (Sharded(0),)),
    ]
    if isinstance(tensor_sf, TensorLayout):
        rows = [
            AxisAssignment((*row.needed_inputs, R), row.outputs) for row in rows
        ]
    return rows


def _mx_matmul_amd_rule(
    a: TensorLayout,
    b: TensorLayout,
    a_scales: TensorLayout,
    b_scales: TensorLayout,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Sharding rule for the AMD block-scaled MX matmul ``a @ b.T``.

    Same operand roles as :func:`_nvfp4_matmul_rule`. The AMD op takes no
    ``tensor_sf``, so the trailing-input variant that rule appends does not
    apply here.
    """
    return _nvfp4_matmul_rule(a, b, a_scales, b_scales)


def _nvfp4_grouped_quantize_rule(
    input: TensorLayout,
    row_offsets: TensorLayout,
    scales_offsets: TensorLayout,
    expert_ids: TensorLayout,
    sf_tensor: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for grouped NVFP4 activation quantization."""
    # The block scales are placed like the quantized data, so each row
    # names that placement twice: once for the data, once for the scales.
    return [
        AxisAssignment((R, R, R, R, R), (R, R)),
        AxisAssignment((Sharded(1), R, R, R, R), (Sharded(1), Sharded(1))),
    ]


def _nvfp4_grouped_matmul_rule(
    hidden_states: TensorLayout,
    weight: TensorLayout,
    a_scales: TensorLayout,
    b_scales: TensorLayout,
    expert_start_indices: TensorLayout,
    a_scale_offsets: TensorLayout,
    expert_ids: TensorLayout,
    expert_scales: TensorLayout,
    expert_usage_stats_host: TensorLayout,
    out_type: DType = DType.bfloat16,
    estimated_total_m: TensorLayout | None = None,
    a_row_scales: TensorLayout | None = None,
) -> list[AxisAssignment]:
    """Sharding rule for the NVFP4 block-scaled grouped (MoE) matmul."""
    layouts = (
        hidden_states,
        weight,
        a_scales,
        b_scales,
        expert_start_indices,
        a_scale_offsets,
        expert_ids,
        expert_scales,
        expert_usage_stats_host,
        *((estimated_total_m,) if estimated_total_m is not None else ()),
        *((a_row_scales,) if a_row_scales is not None else ()),
    )
    # Per-row scales do not shard with the contraction or output channels.
    metadata = (R,) * (len(layouts) - 4)
    return [
        AxisAssignment((R, R, R, R, *metadata), (R,)),
        # Column-parallel: weight's N axis (1) -> output's N axis.
        AxisAssignment(
            (R, Sharded(1), R, Sharded(1), *metadata), (Sharded(1),)
        ),
        # Row-parallel: weight's K axis (2) matched by hidden/a_scales K -> P.
        AxisAssignment(
            (Sharded(1), Sharded(2), Sharded(1), Sharded(2), *metadata),
            (P,),
        ),
    ]


def _layer_norm_quantize_rule(
    x: TensorLayout,
    gamma: TensorLayout,
    beta: TensorLayout,
    epsilon: float,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the fused LayerNorm + dynamic FP8 quantize.

    Same placement as :func:`_quantize_rule` -- the FP8 data follows the
    activation, its block scales are transposed relative to it -- with the two
    normalization weights replicated, which they are: every rank normalizes
    with the whole K-wide weight.

    Only leading axes are offered: a norm reduces over the last axis, so a
    column shard of the activation would have to be resharded first, exactly as
    :func:`~max.tensor.sharding.rules.norm.layer_norm_rule` requires.
    """
    return [
        AxisAssignment((p, R, R), (p, _transpose2d_placement(p)))
        for p in (R, Sharded(0))
    ]


def _rms_norm_quantize_dual_rule(
    x: TensorLayout,
    gamma: TensorLayout,
    epsilon: float,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the fused RMSNorm + dynamic FP8 quantize, dual form.

    The dual op hands back the normalized row as well as the FP8 data, so the
    row and the data both follow the activation and the block scales are
    transposed relative to them. The normalization weight is replicated:
    every rank normalizes with the whole K-wide weight.

    Only leading axes are offered, for the reason given in
    :func:`_layer_norm_quantize_rule`.
    """
    return [
        AxisAssignment((p, R), (p, p, _transpose2d_placement(p)))
        for p in (R, Sharded(0))
    ]


_FP8_BF16_ACT_OP = "matmul.dynamic_scaled_fp8.bf16_act.amd"
"""The blockwise-FP8 projection of bf16 rows as one op, registered only by the
closed-source kernel packages."""

_FP8_FUSED_REDUCE_OP = "matmul.dynamic_scaled_fp8.fused_reduce.amd"
"""The blockwise-FP8 matmul of E4M3 rows that sums its K splits in the same
launch, registered with `_FP8_BF16_ACT_OP`."""


def _fp8_bf16_act_matmul(
    x: TensorValue, weight: TensorValue, weight_scales: TensorValue
) -> TensorValue:
    """Runs ``quantize(x) @ weight.T``, the quantize and the matmul as one op."""
    out = ops.custom(
        _FP8_BF16_ACT_OP,
        x.device,
        [x, weight, weight_scales],
        [TensorType(DType.bfloat16, [x.shape[0], weight.shape[0]], x.device)],
    )[0]
    return out.tensor


def _fp8_fused_reduce_matmul(
    x: TensorValue,
    weight: TensorValue,
    x_scales: TensorValue,
    weight_scales: TensorValue,
) -> TensorValue:
    """Runs ``x @ weight.T`` for E4M3 rows and their block scales."""
    out = ops.custom(
        _FP8_FUSED_REDUCE_OP,
        x.device,
        [x, weight, x_scales, weight_scales],
        [TensorType(DType.bfloat16, [x.shape[0], weight.shape[0]], x.device)],
    )[0]
    return out.tensor


def _fp8_bf16_act_matmul_rule(
    x: TensorLayout,
    weight: TensorLayout,
    weight_scales: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Sharding rule for the block-scaled FP8 matmul of bf16 rows.

    The quantize it includes follows its input, so the rows are
    :func:`_scaled_matmul_rule`'s with the activation scales out of the
    operands.
    """
    return [
        AxisAssignment((R, R, R), (R,)),
        AxisAssignment((R, Sharded(0), Sharded(0)), (Sharded(1),)),
        AxisAssignment((Sharded(1), Sharded(1), Sharded(1)), (P,)),
        AxisAssignment((Sharded(0), R, R), (Sharded(0),)),
    ]


_fp8_bf16_act_matmul_op = F.functional(
    _fp8_bf16_act_matmul, rule=_fp8_bf16_act_matmul_rule
)
_fp8_fused_reduce_matmul_op = F.functional(
    _fp8_fused_reduce_matmul, rule=_scaled_matmul_rule
)
quantize_dynamic_scaled_float8 = F.functional(
    _quantize_dynamic_scaled_float8, rule=_quantize_rule
)
rms_norm_quantize_dynamic_scaled_float8 = F.functional(
    _rms_norm_quantize_dynamic_scaled_float8, rule=_rms_norm_quantize_rule
)
layer_norm_quantize_dynamic_scaled_float8 = F.functional(
    _layer_norm_quantize_dynamic_scaled_float8,
    rule=_layer_norm_quantize_rule,
)
rms_norm_quantize_dynamic_scaled_float8_dual = F.functional(
    _rms_norm_quantize_dynamic_scaled_float8_dual,
    rule=_rms_norm_quantize_dual_rule,
)
quantize_dynamic_block_scaled = F.functional(
    _quantize_dynamic_block_scaled, rule=_block_scaled_quantize_rule
)
quantize_dynamic_block_scaled_mxfp4 = F.functional(
    _quantize_dynamic_block_scaled_mxfp4, rule=_mxfp4_quantize_rule
)
quantize_block_scaled_with_amax = F.functional(
    _quantize_block_scaled_with_amax, rule=_block_scaled_with_amax_rule
)
dynamic_scaled_matmul = F.functional(
    _dynamic_scaled_matmul, rule=_scaled_matmul_rule
)
grouped_dynamic_scaled_fp8_matmul = F.functional(
    _grouped_dynamic_scaled_fp8_matmul, rule=_grouped_scaled_matmul_rule
)
block_scales_interleave = F.functional(
    _block_scales_interleave, rule=_nvfp4_interleave_rule
)
dynamic_block_scaled_matmul = F.functional(
    _dynamic_block_scaled_matmul, rule=_nvfp4_matmul_rule
)
apple_int8_w8a8_matmul = F.functional(
    _apple_int8_w8a8_matmul, rule=_int8_matmul_rule
)
apple_weight_only_block_scaled_matmul = F.functional(
    _apple_weight_only_block_scaled_matmul, rule=_weight_only_matmul_rule
)
dynamic_block_scaled_matmul_amd = F.functional(
    _dynamic_block_scaled_matmul_amd, rule=_mx_matmul_amd_rule
)
grouped_quantize_dynamic_block_scaled = F.functional(
    _grouped_quantize_dynamic_block_scaled, rule=_nvfp4_grouped_quantize_rule
)
grouped_matmul_block_scaled = F.functional(
    _grouped_matmul_block_scaled, rule=_nvfp4_grouped_matmul_rule
)


def _silu_quantize_fp8(
    x: TensorValue,
    row_offsets: TensorValue,
    input_spec: InputScaleSpec,
    weight_spec: WeightScaleSpec,
    block_k: int,
    activation: GatedActivation,
) -> tuple[TensorValue, TensorValue]:
    """Applies a gated activation to MoE rows and quantizes them to FP8.

    Each row of ``x`` holds a gate half followed by an up half. The op
    applies ``activation`` to the two halves, then quantizes the result as
    :func:`quantize_dynamic_scaled_float8` does with ``row_offsets``,
    ``float8_e4m3fn`` output, and float32 scales. Rows at or past
    ``row_offsets[-1]`` are neither activated nor quantized. The op runs on
    GPU only.

    Args:
        x: The gate-up projection, ``[rows, 2 * moe_dim]``, gate half first,
            with a static width.
        row_offsets: The rank-1 ``uint32`` grouped-matmul row offsets. The
            last entry is the number of rows that hold data. The op leaves
            the output and scale rows at or past that count unwritten.
        input_spec: The activation scale spec. When it or ``weight_spec`` is
            blockwise, both must be.
        weight_spec: The scale spec of the down projection's weight.
        block_k: The number of columns per scale, a divisor of ``moe_dim``.
        activation: The ``GatedActivation`` to apply. The op supports the
            ``"silu"``, ``"silu_post_clamp"``, ``"swigluoai"``, and
            ``"gelu_tanh"`` activations, and reads their ``limit`` and
            ``alpha``.

    Returns:
        A tuple of the ``float8_e4m3fn`` activation, ``[rows, moe_dim]``, and
        its float32 scales, ``[moe_dim // block_k, rows_padded]``. With
        blockwise specs, ``rows_padded`` is ``rows`` rounded up to a multiple
        of 4. Otherwise it is ``rows``.

    Raises:
        ValueError: If ``activation.gated_activation_fn`` is set.
        ValueError: If only one of the scale specs is blockwise.
        ValueError: If ``row_offsets`` is not a rank-1 ``uint32`` tensor.
        NotImplementedError: If ``activation.fused_activation`` is not
            ``"silu"``, ``"silu_post_clamp"``, ``"swigluoai"``, or
            ``"gelu_tanh"``.
    """
    activated = _gated_activation_ops(x, activation)
    return _quantize_dynamic_scaled_float8(
        activated,
        input_spec,
        weight_spec,
        group_size_or_per_token=block_k,
        scales_type=DType.float32,
        out_type=DType.float8_e4m3fn,
        row_offsets=row_offsets,
    )


silu_quantize_fp8 = F.functional(_silu_quantize_fp8)


# Per device only: the expert-parallel chain runs it on each rank's rows.
grouped_matmul_blocked_swiglu = F.functional(_grouped_matmul_blocked_swiglu)
# Per device only: tensor-parallel experts run it on each rank's own stack.
grouped_dynamic_block_scaled_matmul_amd = F.functional(
    _grouped_dynamic_block_scaled_matmul_amd
)
moe_fp8_host_usage_stats = F.functional(_moe_fp8_host_usage_stats)


def _grouped_ffn_blockwise_fp8_amd_graph(
    x: TensorValue,
    x_scales: TensorValue,
    gate_up: TensorValue,
    gate_up_scales: TensorValue,
    down: TensorValue,
    down_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    usage_stats: TensorValue,
    estimated_total_m: TensorValue,
    mega_band_m: int,
    mega_max_rows: int,
    activation_fp32: bool,
    swiglu_limit: float,
) -> TensorValue:
    """Computes a blockwise FP8 MoE feed-forward block on AMD gfx950 GPUs.

    For each expert's rows of ``x``, the op computes the gate/up projection,
    a SwiGLU, and the down projection, and returns the bf16 output. The
    gate/up projection writes bf16. The op quantizes the SwiGLU output to
    FP8, with one scale per 1x128 block, before the down projection.

    The op supports at most 256 experts. ``H`` must be a multiple of 512,
    ``I`` a multiple of 128 (768 is a TP8 shard of 6144), and ``I`` at most
    2048.

    Args:
        x: The ``float8_e4m3fn`` rows grouped by expert,
            ``[total_tokens, H]``, where ``H`` is the hidden size.
        x_scales: The ``float32`` scales of ``x``, token-minor,
            ``[H / 128, max_rows]``, where ``max_rows`` is the row stride.
        gate_up: The ``float8_e4m3fn`` gate and up weights, ``[gate | up]``,
            ``[num_experts, 2 * I, H]``, where ``I`` is the expert
            intermediate size. Pass them in the layout
            :func:`preshuffle_blockwise_fp8_b` writes.
        gate_up_scales: The ``float32`` gate/up weight scales,
            ``[num_experts, 2 * I / 128, H / 128]``.
        down: The ``float8_e4m3fn`` down weight, ``[num_experts, H, I]``,
            preshuffled like ``gate_up``.
        down_scales: The ``float32`` down weight scales,
            ``[num_experts, H / 128, I / 128]``.
        expert_start_indices: The rank-1 ``uint32`` row offset where each
            expert slot starts in ``x``.
        expert_ids: The rank-1 ``int32`` expert ID of each slot, ``-1`` for
            an empty slot.
        usage_stats: The host tensor holding
            ``[max_tokens_per_expert, num_active_experts]``. The op reads
            ``num_active_experts``.
        estimated_total_m: The host scalar estimate of the rows on this GPU.
            When ``mega_max_rows`` is positive, an estimate at most
            ``mega_band_m`` selects the decode path.
        mega_band_m: The largest ``estimated_total_m`` that runs the decode
            path.
        mega_max_rows: The most rows this GPU can receive on the decode
            path. ``0`` disables the decode path. A decode-path call that
            receives more rows traps on the GPU.
        activation_fp32: Whether the SwiGLU runs in float32 on the bf16
            gate/up output. ``False`` runs it in bf16.
        swiglu_limit: The SwiGLU input clamp. A nonzero value computes
            ``silu(min(gate, limit)) * clamp(up, -limit, limit)``.

    Returns:
        The bf16 output, ``[total_tokens, H]``, on the device of ``x``.

    Raises:
        TypeError: If ``x``, ``gate_up``, or ``down`` is not
            ``float8_e4m3fn``.
        TypeError: If a scale tensor is not ``float32``.
        ValueError: If an operand's rank or shape does not match the
            ``num_experts``, ``I``, and ``H`` that ``gate_up`` sets.
    """
    # The counters persist across executions: one buffer per call site,
    # zeroed once at load and never again.
    workspace = ops.buffer_create(
        BufferType(
            DType.uint32,
            shape=[
                amd_mega_ffn_workspace_words(
                    int(gate_up.shape[0]),
                    mega_max_rows,
                    int(x.shape[0]),
                    grids=2,
                )
            ],
            device=x.device,
        ),
        init_value=0,
    )
    return _grouped_ffn_blockwise_fp8_amd(
        x,
        gate_up,
        x_scales,
        gate_up_scales,
        down,
        down_scales,
        expert_start_indices,
        expert_ids,
        usage_stats,
        workspace,
        estimated_total_m,
        mega_band_m=mega_band_m,
        mega_max_rows=mega_max_rows,
        activation_fp32=activation_fp32,
        swiglu_limit=swiglu_limit,
    )


grouped_ffn_blockwise_fp8_amd = F.functional(
    _grouped_ffn_blockwise_fp8_amd_graph
)


def _preshuffle_blockwise_fp8_b(weight: TensorValue) -> TensorValue:
    """Reorders blockwise-FP8 expert weights for the AMD grouped FFN op.

    Returns the weights in the layout :func:`grouped_ffn_blockwise_fp8_amd`
    reads as its weight operand. :func:`stack_blockwise_mega_ffn_b` builds
    the same layout from per-projection checkpoint tensors.

    Args:
        weight: The row-major expert weights as the checkpoint stores them,
            ``[E, N, K]``, with one-byte elements. ``N`` must be a multiple of
            16, and each row of ``K`` elements a multiple of 128 bytes.

    Returns:
        The reordered weights, with the shape and dtype of ``weight``.

    Raises:
        ValueError: If ``weight`` is not rank 3.
        ValueError: If ``N`` is not a multiple of 16, or a row of ``K``
            elements is not a multiple of 128 bytes.
    """
    return preshuffle_block_scaled_b(weight, BLOCKWISE_FP8_LANE_BYTES)


preshuffle_blockwise_fp8_b = F.functional(_preshuffle_blockwise_fp8_b)
stack_blockwise_mega_ffn_b = F.functional(stack_blockwise_fp8_b)


def _nvfp4_dequant_rule(
    packed_weights: TensorLayout,
    scales: TensorLayout,
    tensor_sf: TensorLayout | float = 1.0,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Sharding rule for ``nvfp4_dequant``: rows in, rows out.

    Packed weights and (rank-2) scales are both row-major in N, so sharding
    rows shards the output rows. ``tensor_sf`` is a replicated scalar.
    """
    rows = [
        AxisAssignment((R, R), (R,)),
        AxisAssignment((Sharded(0), Sharded(0)), (Sharded(0),)),
    ]
    if isinstance(tensor_sf, TensorLayout):
        rows = [
            AxisAssignment((*row.needed_inputs, R), row.outputs) for row in rows
        ]
    return rows


def _mx_dequant_rule(
    weights: TensorLayout,
    scales: TensorLayout,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Sharding rule for ``mxfp4_dequant`` / ``mxfp8_dequant``.

    Pure block scaling, so there is no tensor-wide scale operand: weights and
    rank-2 scales are both row-major in N and shard together.
    """
    return [
        AxisAssignment((R, R), (R,)),
        AxisAssignment((Sharded(0), Sharded(0)), (Sharded(0),)),
    ]


nvfp4_dequant = F.functional(_nvfp4_dequant, rule=_nvfp4_dequant_rule)
quantize_static_scaled_float8 = F.functional(_quantize_static_scaled_float8)
quantized_matmul = F.functional(_quantized_matmul)
mxfp4_dequant = F.functional(_mxfp4_dequant, rule=_mx_dequant_rule)
mxfp8_dequant = F.functional(_mxfp8_dequant, rule=_mx_dequant_rule)

__all__ = [
    "block_scales_interleave",
    "dynamic_block_scaled_matmul",
    "dynamic_block_scaled_matmul_amd",
    "dynamic_scaled_matmul",
    "grouped_dynamic_block_scaled_matmul_amd",
    "grouped_dynamic_scaled_fp8_matmul",
    "grouped_ffn_blockwise_fp8_amd",
    "grouped_matmul_block_scaled",
    "grouped_matmul_blocked_swiglu",
    "grouped_quantize_dynamic_block_scaled",
    "moe_fp8_host_usage_stats",
    "mxfp4_dequant",
    "mxfp8_dequant",
    "nvfp4_dequant",
    "preshuffle_blockwise_fp8_b",
    "quantize_block_scaled_with_amax",
    "quantize_dynamic_block_scaled",
    "quantize_dynamic_block_scaled_mxfp4",
    "quantize_dynamic_scaled_float8",
    "quantize_static_scaled_float8",
    "quantized_matmul",
    "rms_norm_quantize_dynamic_scaled_float8",
    "silu_quantize_fp8",
    "stack_blockwise_mega_ffn_b",
]
