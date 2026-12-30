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

"""Mixture-of-experts kernels as ``Tensor`` ops, with their sharding rules."""

from max import functional as F
from max.dtype import DType
from max.nn._graph_ops import (
    _mixed_gemv_epilogue,
    _moe_sigmoid_gemv_router,
    _router_gate_mixed_gemv,
)
from max.nn._graph_ops import grouped_matmul_ragged as _grouped_matmul_ragged
from max.nn._graph_ops import (
    grouped_matmul_weight_only as _grouped_matmul_weight_only,
)
from max.nn._graph_ops import moe_create_indices as _moe_create_indices
from max.nn._graph_ops import (
    moe_create_indices_packed as _moe_create_indices_packed,
)
from max.nn._graph_ops import moe_expert_ffn as _moe_expert_ffn
from max.nn._graph_ops import moe_finalize as _moe_finalize
from max.nn._graph_ops import (
    moe_router_group_limited as _moe_router_group_limited,
)
from max.nn._graph_ops import (
    moe_router_softmax_single_group as _moe_router_softmax_single_group,
)
from max.nn._graph_ops import (
    moe_sigmoid_gemv_group_limited_router_packed as _moe_sigmoid_gemv_glr_packed,
)
from max.nn._graph_ops import (
    moe_single_group_router_packed as _moe_single_group_router_packed,
)
from max.nn._graph_ops import moe_topk_router as _moe_topk_router
from max.nn._graph_ops.ep import fused_silu as _fused_silu
from max.nn._graph_ops.ep import fused_silu_quantized as _fused_silu_quantized
from max.nn.activation import GatedActivation
from max.tensor.sharding import Sharded, Unknown, match_operand_placement
from max.tensor.sharding.action import AxisAssignment
from max.tensor.sharding.cost import P, R
from max.tensor.sharding.types import TensorLayout


def grouped_matmul_ragged_rule(
    hidden_states: TensorLayout,
    weight: TensorLayout,
    expert_start_indices: TensorLayout,
    expert_ids: TensorLayout,
    expert_usage_stats: TensorLayout,
) -> list[AxisAssignment]:
    """Strategies for the MoE grouped matmul ``hidden_states @ weight.T``.

    ``weight`` is ``[num_experts, N, K]`` (Linear convention) and
    ``hidden_states`` is ``[tokens, K]``, producing ``[tokens, N]``. Mirrors
    the bf16 dense-matmul strategies: column-parallel (weight's ``N`` axis
    sharded, matching output axis) and row-parallel (weight's contraction
    ``K`` axis sharded, together with ``hidden_states``' matching axis,
    producing a partial sum). ``expert_start_indices`` / ``expert_ids`` /
    ``expert_usage_stats`` are small per-call metadata, always ``Replicated``
    under tensor parallelism.

    Under expert parallelism, each device already holds its own experts
    (``weight``'s leading axis) and the tokens dispatched to them, so
    ``hidden_states`` and ``weight`` share a device-opaque split instead of a
    global one; ``expert_start_indices`` / ``expert_ids`` are each device's
    own (``Unknown``), while ``expert_usage_stats`` stays the same value on
    every device.
    """
    split = Sharded(0)
    return [
        AxisAssignment((R, R, R, R, R), (R,)),
        # Column-parallel: weight's N (out) axis sharded -> output's N axis.
        AxisAssignment((R, Sharded(1), R, R, R), (Sharded(1),)),
        # Row-parallel: weight's K (contraction) axis sharded, matched by
        # hidden_states' K axis -> partial sum.
        AxisAssignment((Sharded(1), Sharded(2), R, R, R), (P,)),
        # Expert-parallel: each device's own tokens against its own experts.
        AxisAssignment((split, split, Unknown(), Unknown(), R), (split,)),
    ]


grouped_matmul_ragged = F.functional(
    _grouped_matmul_ragged, rule=grouped_matmul_ragged_rule
)


def grouped_matmul_weight_only_rule(
    hidden_states: TensorLayout,
    weight: TensorLayout,
    weight_scales: TensorLayout,
    expert_start_indices: TensorLayout,
    expert_ids: TensorLayout,
    expert_scales: TensorLayout | None = None,
    out_type: DType = DType.bfloat16,
) -> list[AxisAssignment]:
    """Strategies for the packed-weight MoE matmul ``hidden_states @ weight.T``.

    ``weight`` is ``[num_experts, N, K]`` for MXFP8 and
    ``[num_experts, N, K // 2]`` for NVFP4, and ``weight_scales`` holds one
    block scale per ``N`` row, so the two shard the same way. The output is
    ``[tokens, N]``; the per-expert metadata stays ``Replicated``.

    There is no row-parallel strategy: the packed weight and its scales split
    the contraction axis at different granularities (``K // 2`` and
    ``K // 16`` for NVFP4), so that split needs a kernel that reduces a
    partial contraction first.
    """
    per_expert = (R,) if expert_scales is not None else ()
    return [
        AxisAssignment((R, R, R, R, R, *per_expert), (R,)),
        # Column-parallel: weight's N (out) axis sharded -> output's N axis.
        AxisAssignment(
            (R, Sharded(1), Sharded(1), R, R, *per_expert), (Sharded(1),)
        ),
    ]


grouped_matmul_weight_only = F.functional(
    _grouped_matmul_weight_only, rule=grouped_matmul_weight_only_rule
)


def _moe_create_indices_rule(
    lhs: TensorLayout,
    num_local_experts: int,
    *,
    needs_scales_offset: bool = False,
) -> list[AxisAssignment]:
    """Returns the rows for ``moe_create_indices``.

    Replicated ids give whole-batch positions; sharded ids give local ones.
    """
    # Over a shard of the batch the outputs mix per-token and per-expert
    # extents that no one global tensor spans, so the row forgets instead.
    return [
        AxisAssignment((R,), (R,) * (6 if needs_scales_offset else 5)),
        AxisAssignment(
            (Sharded(0),), (Unknown(),) * (6 if needs_scales_offset else 5)
        ),
    ]


moe_create_indices = F.functional(
    _moe_create_indices, rule=_moe_create_indices_rule
)


def moe_finalize_rule(
    down_projs: TensorLayout,
    restore_token_order: TensorLayout,
    router_weight: TensorLayout,
    out_type: DType,
    valid_rows: TensorLayout | None = None,
) -> list[AxisAssignment]:
    """Strategies for ``moe_finalize``: linear in ``down_projs``.

    The weighted row sum keeps ``down_projs``' hidden-axis sharding and
    passes a partial sum through. ``restore_token_order``,
    ``router_weight`` and ``valid_rows`` are per-token routing state, always
    ``Replicated``.
    """
    routing = (R, R) if valid_rows is None else (R, R, R)
    return [
        AxisAssignment((R, *routing), (R,)),
        AxisAssignment((Sharded(1), *routing), (Sharded(1),)),
        AxisAssignment((P, *routing), (P,)),
    ]


moe_finalize = F.functional(_moe_finalize, rule=moe_finalize_rule)


def _moe_expert_ffn_rule(
    hidden_states: TensorLayout,
    w_gate_up: TensorLayout,
    w_down: TensorLayout,
    expert_start_indices: TensorLayout,
    expert_ids: TensorLayout,
    expert_usage_stats: TensorLayout,
    *,
    activation: GatedActivation | None = None,
    interleaved: bool = False,
    gate_up_bias: TensorLayout | None = None,
    down_bias: TensorLayout | None = None,
    restore_token_order: TensorLayout | None = None,
    router_weight: TensorLayout | None = None,
    out_dtype: DType | None = None,
) -> list[AxisAssignment]:
    """Strategies for ``moe_expert_ffn``: replicated, or split over ``moe_dim``.

    Under tensor parallelism each device holds a slice of every expert's
    gate-up rows and their bias, and the matching columns of ``w_down``, and
    computes a partial sum of the down projection. A combine is linear, so
    it passes the partial sum through. Only interleaved gate-up rows split
    this way: an even split of ``[gate | up]`` rows would give one device
    every gate row. Each device would add a down bias, so the split takes
    none, and the caller adds it after the all-reduce. The routing operands
    are always ``Replicated``.
    """
    routing = (R, R, R)
    # Each combine operand is placed on its own, so a call that passes only
    # one reaches the op's pairing error instead of a rule-shape error.
    combine = tuple(
        R for t in (restore_token_order, router_weight) if t is not None
    )
    gate_up_b = () if gate_up_bias is None else (R,)
    down_b = () if down_bias is None else (R,)
    rows = [
        AxisAssignment((R, R, R, *routing, *gate_up_b, *down_b, *combine), (R,))
    ]
    if interleaved and down_bias is None:
        split_b = () if gate_up_bias is None else (Sharded(1),)
        rows.append(
            AxisAssignment(
                (R, Sharded(1), Sharded(2), *routing, *split_b, *combine), (P,)
            )
        )
    return rows


moe_expert_ffn = F.functional(_moe_expert_ffn, rule=_moe_expert_ffn_rule)


def fused_silu_rule(
    x: TensorLayout,
    row_offsets: TensorLayout,
    activation: GatedActivation | None = None,
    interleaved: bool = False,
) -> list[AxisAssignment]:
    """Strategies for ``fused_silu``: preserves every input axis (nonlinear).

    ``row_offsets`` is the small per-call expert boundary tensor; it is
    always ``Replicated``. No ``Partial`` row: the gated activation is
    nonlinear, whichever one ``activation`` selects.
    """
    rows = [AxisAssignment((R, R), (R,))]
    rows += [
        AxisAssignment((Sharded(d), R), (Sharded(d),)) for d in range(x.rank)
    ]
    return rows


fused_silu = F.functional(_fused_silu, rule=fused_silu_rule)


# Fused SiLU+quantize for the FP4 and MX formats. The EP grouped_silu routes
# through this so the down-projection reads an already-quantized activation
# instead of a separate quantize pass; the block scale is shard-invariant.
fused_silu_quantized = F.functional(_fused_silu_quantized)


# Routing decisions must match the placement of the (replicated) router
# scores so every device agrees on expert assignment under TP/EP.
moe_router_group_limited = F.functional(_moe_router_group_limited)
moe_router_softmax_single_group = F.functional(_moe_router_softmax_single_group)
moe_single_group_router_packed = F.functional(_moe_single_group_router_packed)
moe_create_indices_packed = F.functional(_moe_create_indices_packed)


def _moe_topk_router_rule(
    logits: TensorLayout,
    n_experts_per_tok: int,
    scoring: str = "softmax",
    norm_weights: bool = True,
    expert_bias: TensorLayout | None = None,
    expert_scale: TensorLayout | None = None,
    routed_scaling_factor: float = 1.0,
) -> list[AxisAssignment]:
    """Strategies for ``moe_topk_router``: routing follows the rows.

    Each row's top-k needs all of its expert logits, so the expert axis is
    never split, and the per-expert bias and scale are replicated. A
    replicated ``logits`` gives replicated expert ids and weights, and a
    row-sharded one gives each device the routing of its own rows.
    """
    per_expert = (R,) * sum(t is not None for t in (expert_bias, expert_scale))
    return [
        AxisAssignment((R, *per_expert), (R, R)),
        AxisAssignment((Sharded(0), *per_expert), (Sharded(0), Sharded(0))),
    ]


moe_topk_router = F.functional(_moe_topk_router, rule=_moe_topk_router_rule)


def _moe_sigmoid_gemv_router_rule(
    hidden_states: TensorLayout,
    gate_weight: TensorLayout,
    expert_bias: TensorLayout,
    n_experts_per_tok: int,
    norm_weights: bool,
    routed_scaling_factor: float,
    scores_dtype: DType | None = None,
) -> list[AxisAssignment]:
    """Strategies for ``moe_sigmoid_gemv_router``: routing follows the rows.

    Sigmoid and top-k need each row's full gate dot product, so the gate
    weight and the correction bias are replicated and the hidden axis is
    never split. Routing is per row: a replicated activation gives
    replicated expert ids and weights, and a row-sharded one gives each
    device the routing of its own rows. As for ``router_gate_mixed_gemv``,
    no other placement has a row, so under the default policy the call
    raises ``ShardingError`` rather than labelling the routing wrongly.
    """
    return [
        AxisAssignment((R, R, R), (R, R)),
        AxisAssignment((Sharded(0), R, R), (Sharded(0), Sharded(0))),
    ]


moe_sigmoid_gemv_router = F.functional(
    _moe_sigmoid_gemv_router, rule=_moe_sigmoid_gemv_router_rule
)


def router_gate_mixed_gemv_rule(
    hidden_states: TensorLayout,
    gate_weight: TensorLayout,
    max_m: int,
    precise_max_m: int,
) -> list[AxisAssignment]:
    """Strategies for ``router_gate_mixed_gemv``: logits follow the activation.

    The gate weight is a replicated graph constant, so the projection is
    linear in ``hidden_states`` alone: a replicated activation gives
    replicated logits, and a row-sharded one gives each device the logits of
    its own rows. No other placement is sound -- an activation sharded on its
    hidden axis would need a partial sum, and a gate weight sharded by expert
    would leave each device holding its own experts' logits -- and no row
    keeps either in place: every row names a replicated gate weight, and
    neither names an activation sharded on its hidden axis. Satisfying a row
    therefore moves that operand (a gather of the weight, a re-shard of the
    activation), which the default policy refuses to do automatically, so the
    call raises ``ShardingError`` rather than labelling the logits wrongly.

    ``max_m`` and ``precise_max_m`` bound the row window the op runs its
    fused launch over; neither changes a placement.
    """
    return [
        AxisAssignment((R, R), (R,)),
        AxisAssignment((Sharded(0), R), (Sharded(0),)),
    ]


# The gate weight is replicated, so each device projects only its own rows:
# the logits take the activation's placement and no rank gathers another's.
router_gate_mixed_gemv = F.functional(
    _router_gate_mixed_gemv, rule=router_gate_mixed_gemv_rule
)

# The epilogue GEMV runs on the placement of the activation it reads, which is
# what a column-parallel projection's output keeps.
mixed_gemv_epilogue = F.functional(
    _mixed_gemv_epilogue,
    rule=match_operand_placement(_mixed_gemv_epilogue, "hidden_states"),
)


def _moe_sigmoid_gemv_group_limited_router_packed_rule(
    hidden_states: TensorLayout,
    gate_weight: TensorLayout,
    expert_bias: TensorLayout,
    n_experts_per_tok: int,
    n_groups: int,
    topk_group: int,
    norm_weights: bool,
    routed_scaling_factor: float,
) -> list[AxisAssignment]:
    # As for `moe_sigmoid_gemv_router`: every device needs the full gate dot
    # product.
    return [AxisAssignment((R, R, R), (R,))]


moe_sigmoid_gemv_group_limited_router_packed = F.functional(
    _moe_sigmoid_gemv_glr_packed,
    rule=_moe_sigmoid_gemv_group_limited_router_packed_rule,
)


__all__ = [
    "fused_silu",
    "fused_silu_quantized",
    "grouped_matmul_ragged",
    "grouped_matmul_weight_only",
    "mixed_gemv_epilogue",
    "moe_create_indices",
    "moe_create_indices_packed",
    "moe_expert_ffn",
    "moe_finalize",
    "moe_router_group_limited",
    "moe_router_softmax_single_group",
    "moe_sigmoid_gemv_group_limited_router_packed",
    "moe_sigmoid_gemv_router",
    "moe_single_group_router_packed",
    "moe_topk_router",
    "router_gate_mixed_gemv",
]
