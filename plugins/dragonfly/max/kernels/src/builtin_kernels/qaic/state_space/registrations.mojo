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
"""Graph-compiler registrations for the Gated DeltaNet kernels.

The ops are reached through `ops.custom` / `ops.inplace_custom` (see
`max/python/max/nn/_graph_ops/state_space/`), so their names carry no `mo.`
prefix. Operand order mirrors the builtin registrations in
`max/kernels/src/graph_compiler/builtin_kernels/kernels.mojo`: output first,
then the op's values in Python order. The builtins provide the shape
functions; only the kernels are overridden here.

This module is re-exported from the package `__init__.mojo`, and the package
from the qaic `__init__.mojo`: `mojo precompile` emits only the
`@extensibility.register` structs reachable from `__init__`, and without them
the graph silently selects the builtin GPU kernel, which fails to lower for
the NPU.
"""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)
from layout import coord_to_index_list
from max.gpu.host import DeviceContext
from std.utils.index import IndexList

from .._device import DRAGONFLY
from .conv1d import (
    conv1d_vector_lanes,
    gated_delta_conv1d_fwd_npu,
    gated_delta_conv1d_fwd_scalar_npu,
)
from .decode_core import DECODE_CORE_KERNEL_SIZE, gated_delta_decode_core_npu
from .group_rmsnorm import (
    gated_group_rmsnorm_npu,
    gated_group_rmsnorm_sigmoid_gate_npu,
)
from .recurrence import gated_delta_recurrence_fwd_npu


@extensibility.register("gated_delta_conv1d_fwd", DRAGONFLY)
struct GatedDeltaConv1dFwd[write_state: Bool = True, silu: Bool = False]:
    """Causal depthwise conv1d over a ragged batch.

    Mutates the `[max_slots, conv_dim, kernel_size-1]` conv-state pool in
    place at slot `slot_idx[batch_item]`; the only graph output is the
    per-token conv output. The pool dtype is independent of the working
    dtype.
    With `silu`, each output is SiLU of the fp32 convolution sum.
    """

    @staticmethod
    def execute(
        conv_output_ragged: Some[Output & Tensor],
        qkv_input_ragged: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_output_ragged), TileTensorable)
        comptime assert conforms_to(type_of(qkv_input_ragged), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime work_dtype = type_of(qkv_input_ragged).dtype
        comptime state_dtype = type_of(conv_state).dtype
        comptime assert type_of(conv_output_ragged).dtype == work_dtype
        comptime assert type_of(conv_weight).dtype == work_dtype
        comptime assert type_of(slot_idx).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(conv_output_ragged).rank == 2
        comptime assert type_of(qkv_input_ragged).rank == 2
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(conv_state).rank == 3
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "gated_delta_conv1d_fwd: unsupported target ",
                ctx.target.device_kind_label(),
            )

        # The causal taps live in registers, so the conv width is comptime.
        # The op is specialized per concrete input shape, so it comes from
        # the weight's static shape.
        comptime KERNEL_SIZE = type_of(
            conv_weight.to_tile_tensor()
        ).static_shape[1]
        comptime assert KERNEL_SIZE > 0, (
            "gated_delta_conv1d_fwd on QAIC: conv_weight kernel width must be"
            " static"
        )

        var conv_dim = Int(Int(qkv_input_ragged.shape()[1].value()))
        var batch_size = Int(Int(slot_idx.shape()[0].value()))

        if Int(Int(input_row_offsets.shape()[0].value())) != batch_size + 1:
            raise Error(
                "gated_delta_conv1d_fwd: input_row_offsets must have"
                " batch_size + 1 entries"
            )
        if Int(Int(conv_weight.shape()[0].value())) != conv_dim:
            raise Error(
                "gated_delta_conv1d_fwd: conv_weight channel dim must equal"
                " conv_dim"
            )
        var state_stride = Int(Int(conv_state.shape()[1].value()))
        if state_stride < conv_dim:
            raise Error(
                "gated_delta_conv1d_fwd: conv_state channel dim must be at"
                " least conv_dim"
            )
        if Int(Int(conv_state.shape()[2].value())) != KERNEL_SIZE - 1:
            raise Error(
                "gated_delta_conv1d_fwd: conv_state window dim must equal"
                " kernel_size - 1"
            )
        if (
            Int(Int(conv_output_ragged.shape()[0].value()))
            != Int(Int(qkv_input_ragged.shape()[0].value()))
            or Int(Int(conv_output_ragged.shape()[1].value())) != conv_dim
        ):
            raise Error(
                "gated_delta_conv1d_fwd: output and input shapes must match"
            )

        var out_ptr = (
            conv_output_ragged.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var in_ptr = (
            qkv_input_ragged.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var w_ptr = (
            conv_weight.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var state_ptr = (
            conv_state.to_tile_tensor[state_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var slot_ptr = (
            slot_idx.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var roff_ptr = (
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        # The vector kernel deinterleaves the taps for kernel_size 4 only;
        # other widths run the one-channel kernel.
        comptime lanes = conv1d_vector_lanes[work_dtype]()
        comptime if KERNEL_SIZE == 4:
            if conv_dim % lanes == 0:
                gated_delta_conv1d_fwd_npu[
                    KERNEL_SIZE=KERNEL_SIZE,
                    WRITE_STATE=Self.write_state,
                    SILU=Self.silu,
                ](
                    out_ptr,
                    in_ptr,
                    w_ptr,
                    state_ptr,
                    slot_ptr,
                    roff_ptr,
                    batch_size,
                    conv_dim,
                    ctx,
                    state_stride,
                )
                return
        gated_delta_conv1d_fwd_scalar_npu[
            KERNEL_SIZE=KERNEL_SIZE,
            WRITE_STATE=Self.write_state,
            SILU=Self.silu,
        ](
            out_ptr,
            in_ptr,
            w_ptr,
            state_ptr,
            slot_ptr,
            roff_ptr,
            batch_size,
            conv_dim,
            ctx,
            state_stride,
        )


@extensibility.register("gated_delta_recurrence_fwd", DRAGONFLY)
struct GatedDeltaRecurrenceFwd:
    """Gated delta rule recurrence over a ragged batch.

    Mutates the `[max_slots, num_value_heads, KD, VD]` recurrent-state pool
    in place at slot `slot_idx[batch_item]`; the only graph output is the
    per-token recurrence output. The pool dtype is independent of the
    working dtype.
    """

    @staticmethod
    def execute(
        recurrence_output: Some[Output & Tensor],
        qkv_conv_output: Some[Input & Tensor],
        decay_per_token: Some[Input & Tensor],
        beta_per_token: Some[Input & Tensor],
        recurrent_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(recurrence_output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_conv_output), TileTensorable)
        comptime assert conforms_to(type_of(decay_per_token), TileTensorable)
        comptime assert conforms_to(type_of(beta_per_token), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime work_dtype = type_of(qkv_conv_output).dtype
        comptime state_dtype = type_of(recurrent_state).dtype
        comptime assert type_of(recurrence_output).dtype == work_dtype
        comptime assert type_of(decay_per_token).dtype == work_dtype
        comptime assert type_of(beta_per_token).dtype == work_dtype
        comptime assert type_of(slot_idx).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(recurrence_output).rank == 2
        comptime assert type_of(qkv_conv_output).rank == 2
        comptime assert type_of(decay_per_token).rank == 2
        comptime assert type_of(beta_per_token).rank == 2
        comptime assert type_of(recurrent_state).rank == 4
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "gated_delta_recurrence_fwd: unsupported target ",
                ctx.target.device_kind_label(),
            )

        # The head dims size the VTCM tiles, so they are comptime. The op is
        # specialized per concrete input shape, so they come from the state
        # pool's static shape.
        comptime state_shape = type_of(
            recurrent_state.to_tile_tensor()
        ).static_shape
        comptime KD = state_shape[2]
        comptime VD = state_shape[3]
        comptime assert KD > 0 and VD > 0, (
            "gated_delta_recurrence_fwd on QAIC: recurrent_state head dims"
            " must be static"
        )

        var conv_dim = Int(Int(qkv_conv_output.shape()[1].value()))
        var num_value_heads = Int(Int(decay_per_token.shape()[1].value()))
        var batch_size = Int(Int(slot_idx.shape()[0].value()))
        var value_dim = num_value_heads * VD
        # conv_dim = 2 * key_dim + value_dim.
        var key_dim = (conv_dim - value_dim) // 2

        if (
            conv_dim < value_dim
            or (conv_dim - value_dim) % 2 != 0
            or key_dim % KD != 0
        ):
            raise Error(
                "gated_delta_recurrence_fwd: conv_dim must equal"
                " 2 * key_dim + value_dim"
            )
        if Int(Int(input_row_offsets.shape()[0].value())) != batch_size + 1:
            raise Error(
                "gated_delta_recurrence_fwd: input_row_offsets must have"
                " batch_size + 1 entries"
            )
        if Int(Int(recurrent_state.shape()[1].value())) != num_value_heads:
            raise Error(
                "gated_delta_recurrence_fwd: recurrent_state head dim must"
                " equal num_value_heads"
            )
        if Int(Int(beta_per_token.shape()[1].value())) != num_value_heads:
            raise Error(
                "gated_delta_recurrence_fwd: beta must have num_value_heads"
                " columns"
            )
        if Int(Int(recurrence_output.shape()[1].value())) != value_dim:
            raise Error(
                "gated_delta_recurrence_fwd: output must have value_dim columns"
            )

        gated_delta_recurrence_fwd_npu[KEY_HEAD_DIM=KD, VALUE_HEAD_DIM=VD](
            recurrence_output.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv_conv_output.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            decay_per_token.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            beta_per_token.to_tile_tensor[work_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            recurrent_state.to_tile_tensor[state_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            slot_idx.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch_size,
            num_value_heads,
            key_dim // KD,
            key_dim,
            conv_dim,
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# `gated_group_rmsnorm`
# ===-----------------------------------------------------------------------===#


@extensibility.register("gated_group_rmsnorm", DRAGONFLY)
struct GatedGroupRMSNorm[group_size: Int]:
    """Fused silu-gate + group RMSNorm + weight scale.

    `group_size` arrives as an op parameter (`ops.custom(..., parameters={...})`),
    so it is a struct parameter rather than an `execute` argument.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        y: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime gate_dtype = type_of(gate).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(y).dtype == dtype
        comptime assert type_of(y).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(weight).dtype == DType.float32
        comptime assert type_of(weight).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "gated_group_rmsnorm: unsupported target ",
                ctx.target.device_kind_label(),
            )

        var n_rows = Int(y.shape()[0].value())
        var intermediate = Int(y.shape()[1].value())
        comptime gs = Self.group_size

        # The kernel floor-divides `intermediate // gs`; a non-multiple would
        # silently drop the tail columns of the last group.
        if intermediate % gs != 0:
            raise Error(
                "gated_group_rmsnorm: intermediate must be a multiple of"
                " group_size"
            )
        var y_shape = rebind[IndexList[2]](coord_to_index_list(y.shape()))
        if rebind[IndexList[2]](coord_to_index_list(output.shape())) != y_shape:
            raise Error("gated_group_rmsnorm: output and y shapes must match")
        if rebind[IndexList[2]](coord_to_index_list(gate.shape())) != y_shape:
            raise Error("gated_group_rmsnorm: gate and y shapes must match")
        if Int(weight.shape()[0].value()) != intermediate:
            raise Error(
                "gated_group_rmsnorm: weight length must equal intermediate"
            )

        gated_group_rmsnorm_npu(
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            y.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gate.to_tile_tensor[gate_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            weight.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            n_rows,
            intermediate // gs,
            gs,
            eps,
            ctx,
        )


@extensibility.register("gated_group_rmsnorm_sigmoid_gate", DRAGONFLY)
struct GatedGroupRMSNormSigmoidGate[group_size: Int]:
    """Per-head RMSNorm, then a sigmoid multiply.

    This is the Qwen Gated DeltaNet output, not
    `gated_group_rmsnorm` with the gate swapped. That op multiplies SiLU
    before the reduction. Here the norm and the head weight run first and
    sigmoid(gate) multiplies the result, and `weight` is one head long.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        y: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime gate_dtype = type_of(gate).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(y).dtype == dtype
        comptime assert type_of(y).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(weight).dtype == DType.float32
        comptime assert type_of(weight).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "gated_group_rmsnorm_sigmoid_gate: unsupported target ",
                ctx.target.device_kind_label(),
            )

        var n_rows = Int(y.shape()[0].value())
        var intermediate = Int(y.shape()[1].value())
        comptime gs = Self.group_size

        if intermediate % gs != 0:
            raise Error(
                "gated_group_rmsnorm_sigmoid_gate: intermediate must be a"
                " multiple of group_size"
            )
        var y_shape = rebind[IndexList[2]](coord_to_index_list(y.shape()))
        if rebind[IndexList[2]](coord_to_index_list(output.shape())) != y_shape:
            raise Error(
                "gated_group_rmsnorm_sigmoid_gate: output and y shapes must"
                " match"
            )
        if rebind[IndexList[2]](coord_to_index_list(gate.shape())) != y_shape:
            raise Error(
                "gated_group_rmsnorm_sigmoid_gate: gate and y shapes must match"
            )
        if Int(weight.shape()[0].value()) != gs:
            raise Error(
                "gated_group_rmsnorm_sigmoid_gate: weight length must equal"
                " group_size"
            )

        gated_group_rmsnorm_sigmoid_gate_npu(
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            y.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gate.to_tile_tensor[gate_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            weight.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            n_rows,
            intermediate // gs,
            gs,
            eps,
            ctx,
        )


@extensibility.register_shape_function("gated_group_rmsnorm_sigmoid_gate")
def gated_group_rmsnorm_sigmoid_gate_shape(
    y: Some[Tensor],
    gate: Some[Tensor],
    weight: Some[Tensor],
    eps: Float32,
) -> type_of(y.shape()):
    comptime assert type_of(y).rank == 2, "y must be rank 2"
    comptime assert type_of(gate).rank == 2, "gate must be rank 2"
    comptime assert type_of(weight).rank == 1, "weight must be rank 1"
    comptime assert (
        type_of(weight).dtype == DType.float32
    ), "weight dtype must be float32"
    return y.shape()


# ===-----------------------------------------------------------------------===#
# `gated_delta_decode_core`
# ===-----------------------------------------------------------------------===#


@extensibility.register("gated_delta_decode_core", DRAGONFLY)
struct GatedDeltaDecodeCore:
    """One Gated DeltaNet decode step, from the input projections to
    `out_proj`'s input, in one launch.

    One token per sequence. Output `[T, nv * VD]` fp16, the per-head RMS norm
    of the recurrence output times `norm_weight`, gated by `sigmoid(z)`.
    Values, all fp16 but the pools and ids: `qkv [T, conv_dim]`,
    `z [T, nv * VD]`, `a [T, nv]`, `b [T, nv]`, `conv_weight [conv_dim, 4]`,
    `dt_bias [nv]`, `A_log [nv]`, `norm_weight [VD]`; `conv_pool [rows,
    conv_dim, 3]` fp32 (mutated), `conv_row_id [batch]` uint32,
    `recurrent_pool [rows, nv, KD, VD]` fp32 (mutated), `recurrent_row_id
    [batch]` uint32, `input_row_offsets [batch + 1]` uint32. Parameter
    `epsilon`: the norm's. See `decode_core.mojo`.
    """

    @staticmethod
    def execute[
        epsilon: Float32 = 1e-6,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        z: Some[Input & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        a_log: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        conv_pool: Some[MutableInput & Tensor],
        conv_row_id: Some[Input & Tensor],
        recurrent_pool: Some[MutableInput & Tensor],
        recurrent_row_id: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "gated_delta_decode_core"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(z), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(dt_bias), TileTensorable)
        comptime assert conforms_to(type_of(a_log), TileTensorable)
        comptime assert conforms_to(type_of(norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_pool), TileTensorable)
        comptime assert conforms_to(type_of(conv_row_id), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_pool), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_row_id), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).dtype == DType.float16
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(z).dtype == DType.float16
        comptime assert type_of(z).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(conv_weight).dtype == DType.float16
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(dt_bias).dtype == DType.float16
        comptime assert type_of(dt_bias).rank == 1
        comptime assert type_of(a_log).dtype == DType.float16
        comptime assert type_of(a_log).rank == 1
        comptime assert type_of(norm_weight).dtype == DType.float16
        comptime assert type_of(norm_weight).rank == 1
        comptime assert type_of(conv_pool).dtype == DType.float32
        comptime assert type_of(conv_pool).rank == 3
        comptime assert type_of(conv_row_id).dtype == DType.uint32
        comptime assert type_of(conv_row_id).rank == 1
        comptime assert type_of(recurrent_pool).dtype == DType.float32
        comptime assert type_of(recurrent_pool).rank == 4
        comptime assert type_of(recurrent_row_id).dtype == DType.uint32
        comptime assert type_of(recurrent_row_id).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = Int(conv_row_id.shape()[0].value())
        var tokens = Int(qkv.shape()[0].value())
        var conv_dim = Int(qkv.shape()[1].value())
        var nv = Int(a.shape()[1].value())
        var kd = Int(recurrent_pool.shape()[2].value())
        var vd = Int(recurrent_pool.shape()[3].value())
        var value_dim = nv * vd
        var key_dim = (conv_dim - value_dim) // 2
        if tokens != batch:
            raise Error(name, ": a decode step has one token per sequence")
        if (
            Int(recurrent_row_id.shape()[0].value()) != batch
            or Int(input_row_offsets.shape()[0].value()) != batch + 1
        ):
            raise Error(
                name, ": row ids must be [batch] and row offsets [batch + 1]"
            )
        if (
            conv_dim <= value_dim
            or (conv_dim - value_dim) % 2 != 0
            or key_dim % kd != 0
        ):
            raise Error(name, ": conv_dim must equal 2 * key_dim + value_dim")
        if (
            Int(z.shape()[0].value()) != tokens
            or Int(z.shape()[1].value()) != value_dim
            or Int(output.shape()[0].value()) != tokens
            or Int(output.shape()[1].value()) != value_dim
            or Int(a.shape()[0].value()) != tokens
            or Int(b.shape()[0].value()) != tokens
            or Int(b.shape()[1].value()) != nv
        ):
            raise Error(
                name, ": z and the output must be [T, nv * VD], a and b [T, nv]"
            )
        if (
            Int(conv_weight.shape()[0].value()) != conv_dim
            or Int(conv_weight.shape()[1].value()) != DECODE_CORE_KERNEL_SIZE
            or Int(conv_pool.shape()[1].value()) < conv_dim
            or Int(conv_pool.shape()[2].value()) != DECODE_CORE_KERNEL_SIZE - 1
        ):
            raise Error(
                name,
                ": conv_weight must be [conv_dim, 4] and conv_pool [rows,",
                " >= conv_dim, 3]",
            )
        if (
            Int(dt_bias.shape()[0].value()) != nv
            or Int(a_log.shape()[0].value()) != nv
            or Int(norm_weight.shape()[0].value()) != vd
            or Int(recurrent_pool.shape()[1].value()) != nv
        ):
            raise Error(
                name,
                ": dt_bias and A_log must be [nv], norm_weight [VD] and",
                " recurrent_pool [rows, nv, KD, VD]",
            )
        # The recurrence's tiles are comptime; Qwen's heads are 128 wide.
        if kd != 128 or vd != 128:
            raise Error(name, ": only 128-wide key and value heads")
        gated_delta_decode_core_npu[128, 128](
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            z.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            conv_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            dt_bias.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            a_log.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            norm_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            conv_pool.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            conv_row_id.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            recurrent_pool.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            recurrent_row_id.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            nv,
            key_dim // kd,
            epsilon,
            ctx,
            conv_stride=Int(conv_pool.shape()[1].value()),
        )
