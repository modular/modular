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
"""Implements the routed-expert FFN of a mixture of experts as one call.

`moe_expert_ffn` is the default kernel of the `moe.expert.ffn` graph ops. It
composes the grouped gate-up matmul, the gated activation, the grouped down
matmul and, optionally, `moe_finalize`. A backend with a fused expert FFN
registers the same ops with its own kernel.
"""

from std.sys import simd_width_of

from layout import (
    Coord,
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
)
from linalg.grouped_matmul import grouped_matmul
from linalg.swiglu_activation import fused_silu_kernel, swiglu_activation_type
from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes

from nn.moe import moe_finalize


def moe_expert_bias_add[
    dtype: DType, bias_dtype: DType, //
](
    x: MutTileTensor[dtype, address_space=.generic, ...],
    bias: ImmTileTensor[bias_dtype, address_space=.generic, ...],
    expert_start_indices: ImmTileTensor[.uint32, address_space=.generic, ...],
    expert_ids: ImmTileTensor[.int32, address_space=.generic, ...],
    expert_usage_stats: ImmTileTensor[.uint32, address_space=.generic, ...],
    context: DeviceContext,
) raises:
    """Adds each row's expert bias to `x` in place.

    Row `r` belongs to the active group `g` with
    `expert_start_indices[g] <= r < expert_start_indices[g + 1]`, and takes
    `bias[expert_ids[g]]`. A row of an idle group (expert id -1) or past the
    last active group is left as it is.

    Parameters:
        dtype: The dtype of `x`.
        bias_dtype: The dtype of `bias`.

    Args:
        x: The rows in expert order, `[total_rows, N]`.
        bias: The per-expert bias, `[num_experts, N]`.
        expert_start_indices: The start row of each group, `[groups + 1]`.
        expert_ids: The expert of each group, `[groups]`.
        expert_usage_stats: The device pair of the largest group's row count
            and the number of active groups, `[2]`.
        context: The device context.
    """
    comptime assert context.target.is_gpu(), "moe.expert.ffn needs a GPU"

    @inline(.always)
    def add_bias[width: Int, alignment: Int = 1](idx: Coord) {var}:
        var row = Int(idx[0])
        var col = Int(idx[1])
        var num_groups = Int(expert_usage_stats[1])
        if num_groups == 0:
            return
        # The group starts are sorted, so a binary search finds the last group
        # that starts at or before `row`. An empty group shares its start with
        # the next one, and the search passes over it.
        var lo = 0
        var hi = num_groups
        while hi - lo > 1:
            var mid = (lo + hi) // 2
            if Int(expert_start_indices[mid]) <= row:
                lo = mid
            else:
                hi = mid
        if row < Int(expert_start_indices[lo]) or (
            row >= Int(expert_start_indices[lo + 1])
        ):
            return
        var expert = Int(expert_ids[lo])
        if expert < 0:
            return
        var sum = (
            x.load[width=width]((row, col)).cast[.float32]()
            + bias.load[width=width]((expert, col)).cast[.float32]()
        )
        x.store((row, col), sum.cast[dtype]())

    comptime simd_width = simd_width_of[dtype, target=context.target]()
    var shape = x.layout.shape_coord()
    if Int(x.dim(1)) % simd_width == 0:
        elementwise[simd_width, _trace_description="moe.expert.bias_add"](
            add_bias, shape, context
        )
    else:
        elementwise[1, _trace_description="moe.expert.bias_add"](
            add_bias, shape, context
        )


def moe_expert_ffn[
    dtype: DType,
    out_dtype: DType,
    //,
    *,
    activation: swiglu_activation_type,
    interleaved: Bool,
    has_gate_up_bias: Bool,
    has_down_bias: Bool,
    finalize: Bool,
](
    output: MutTileTensor[out_dtype, address_space=.generic, ...],
    a: ImmTileTensor[dtype, address_space=.generic, ...],
    w_gate_up: ImmTileTensor[address_space=.generic, ...],
    w_down: ImmTileTensor[address_space=.generic, ...],
    gate_up_bias: ImmTileTensor[address_space=.generic, ...],
    down_bias: ImmTileTensor[address_space=.generic, ...],
    expert_start_indices: ImmTileTensor[.uint32, address_space=.generic, ...],
    expert_ids: ImmTileTensor[.int32, address_space=.generic, ...],
    expert_usage_stats: ImmTileTensor[.uint32, address_space=.generic, ...],
    restore_token_order: ImmTileTensor[.uint32, address_space=.generic, ...],
    router_weight: ImmTileTensor[address_space=.generic, ...],
    context: DeviceContext,
) raises:
    """Runs the routed experts' FFN over rows in expert order.

    Computes `down(act(a @ w_gate_up[e].T + gate_up_bias[e])) + down_bias[e]`
    for each row's expert `e`. With `finalize`, it then combines each
    token's expert rows as `moe_finalize` does.

    Parameters:
        dtype: The dtype of the activations and the weights.
        out_dtype: The dtype of `output`.
        activation: The gated activation applied to each `(gate, up)` pair.
        interleaved: Whether the gate-up rows interleave the pairs,
            `[gate_0, up_0, ...]`, rather than `[gate | up]`.
        has_gate_up_bias: Whether to add `gate_up_bias`.
        has_down_bias: Whether to add `down_bias`. Leave it out when each
            device computes a partial sum of the down projection, and add
            the bias after the all-reduce.
        finalize: Whether to combine the expert rows per token.

    Args:
        output: `[total_rows, hidden]` in expert order, or with `finalize`,
            `[num_tokens, hidden]` in token order.
        a: The activations in expert order, `[total_rows, hidden]`.
        w_gate_up: The gate-up weights, `[num_experts, 2 * moe_dim, hidden]`.
        w_down: The down weights, `[num_experts, hidden, moe_dim]`.
        gate_up_bias: `[num_experts, 2 * moe_dim]`. Read only with
            `has_gate_up_bias`.
        down_bias: `[num_experts, hidden]`. Read only with `has_down_bias`.
        expert_start_indices: The start row of each group, `[groups + 1]`,
            with a static length. Its last entry is `total_rows`, as
            `moe_create_indices` writes it. Every row must belong to an
            active group: the kernel leaves the other rows' intermediate
            values unset, and with `finalize` it combines them like any
            other row.
        expert_ids: The expert of each group, `[groups]`.
        expert_usage_stats: The device pair of the largest group's row count
            and the number of active groups, `[2]`.
        restore_token_order: As `moe_finalize`. Read only with `finalize`.
        router_weight: As `moe_finalize`. Read only with `finalize`.
        context: The device context.
    """
    comptime assert context.target.is_gpu(), "moe.expert.ffn needs a GPU"
    comptime assert (
        w_gate_up.dtype == dtype and w_down.dtype == dtype
    ), "moe.expert.ffn: the weights must take the activations' dtype"
    comptime gate_up_dim = w_gate_up.static_shape[1]
    comptime moe_dim = w_down.static_shape[2]
    comptime hidden = w_down.static_shape[1]
    comptime assert (
        gate_up_dim > 0 and moe_dim > 0 and hidden > 0
    ), "moe.expert.ffn: the weights' feature dims must be static"
    comptime assert (
        gate_up_dim == 2 * moe_dim
    ), "moe.expert.ffn: w_gate_up must have twice the rows of w_down's input"
    comptime assert (
        moe_dim % simd_width_of[dtype, target=context.target]() == 0
    ), (
        "moe.expert.ffn: moe_dim must be a multiple of the activation kernel's"
        " vector width"
    )

    comptime assert (
        finalize or out_dtype == dtype
    ), "moe.expert.ffn: without finalize, the output takes the input dtype"

    var rows = Int(a.dim(0))
    if rows == 0:
        return

    # The scratch buffers below are viewed through untracked origins, which the
    # activation kernel's launch requires.
    var gate_up_buf = context.enqueue_create_buffer[dtype](rows * gate_up_dim)
    # SAFETY: `gate_up_buf` lives until the activation launch, the last one
    # that reads this view, is enqueued. Its free is scheduled on the same
    # stream, after that launch.
    var gate_up = TileTensor(
        gate_up_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        row_major(rows, Idx[gate_up_dim]),
    )
    grouped_matmul(
        gate_up,
        a,
        w_gate_up,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        context,
    )
    comptime if has_gate_up_bias:
        moe_expert_bias_add(
            gate_up,
            gate_up_bias,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            context,
        )

    # The activation kernel reads the row count from the last entry of a
    # static-length offsets tensor.
    comptime assert (
        expert_start_indices.static_shape[0] > 0
    ), "moe.expert.ffn: expert_start_indices must have a static length"
    # SAFETY: The caller's `expert_start_indices` outlives this call, and the
    # kernel only reads it.
    var row_offsets = TileTensor(
        expert_start_indices.unsafe_ptr().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ](),
        expert_start_indices.layout,
    )
    var act_buf = context.enqueue_create_buffer[dtype](rows * moe_dim)
    # SAFETY: `act_buf` lives until the end of the function, after every launch
    # that reads this view is enqueued, and its free is scheduled on the same
    # stream.
    var act = TileTensor(
        act_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        row_major(rows, Idx[moe_dim]),
    )
    var gate_up_in = gate_up.as_imm()
    comptime hw_info = context.default_device_info
    comptime act_kernel = fused_silu_kernel[
        dtype,
        dtype,
        act.LayoutType,
        gate_up_in.LayoutType,
        row_offsets.LayoutType,
        hw_info.max_thread_block_size,
        hw_info.sm_count,
        activation=activation,
        interleaved=interleaved,
    ]
    context.enqueue_function[act_kernel](
        act,
        gate_up_in,
        row_offsets,
        grid_dim=hw_info.sm_count,
        block_dim=hw_info.max_thread_block_size,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
    # With `finalize`, free this before `down_buf` is allocated, to keep peak
    # memory lower.
    _ = gate_up_buf^

    comptime if finalize:
        var down_buf = context.enqueue_create_buffer[dtype](rows * hidden)
        # SAFETY: `down_buf` lives until `moe_finalize`, its last reader, is
        # enqueued, and its free is scheduled on the same stream.
        var down = TileTensor(
            down_buf.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            row_major(rows, Idx[hidden]),
        )
        grouped_matmul(
            down,
            act,
            w_down,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            context,
        )
        comptime if has_down_bias:
            moe_expert_bias_add(
                down,
                down_bias,
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
                context,
            )
        moe_finalize(
            output, down.as_imm(), restore_token_order, router_weight, context
        )
        _ = down_buf^
    else:
        grouped_matmul(
            output,
            act,
            w_down,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            context,
        )
        comptime if has_down_bias:
            moe_expert_bias_add(
                output,
                down_bias,
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
                context,
            )
    _ = act_buf^
