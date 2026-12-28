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
"""Registers Ergo's residual joins, `nn.post_norm_gated_residual_rms_norm`.

- `norm.post_norm_gated_residual_rms_norm`: a post-normed branch joins the
  gated stream, then the next norm.
- `norm.shared_post_norm_gated_residual_rms_norm`: the same, with the shared
  expert's normed output added to the routed sum first.
- `norm.post_norm_gated_residual` and `norm.shared_post_norm_gated_residual`:
  the same with no next norm, for the last layer, whose stream the model norm
  reads once gathered.

Each matches the unfused ops bit for bit. Each reads `gate` before it waits
for the kernel launched before it, so that kernel must not write `gate`.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu.host import DeviceContext

from nn.post_norm_gated_residual_rms_norm import (
    hidden,
    In,
    Out,
    post_norm_gated_residual_rms_norm,
)


# The projection's origin is already untracked: the graph executor owns the
# tensors and keeps them alive until the launch completes.
@always_inline
def _in[T: DType](t: Some[Input & Tensor]) -> In[T]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return t.to_tile_tensor[T]().unsafe_ptr().unsafe_mut_cast[False]()


@always_inline
def _out[T: DType](t: Some[Output & Tensor]) -> Out[T]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return t.to_tile_tensor[T]().unsafe_ptr()


@always_inline
def _check_rows(t: Some[Tensor], rows: Int) raises:
    comptime assert type_of(t).rank == 2
    comptime assert (
        type_of(t)._shape_types[1].static_value == hidden
    ), "Ergo's residual join takes 8192 channels"
    var t_rows = Int(t.shape()[0].value())
    if t_rows != rows:
        raise Error(
            String(
                "Ergo's residual join takes ",
                rows,
                " rows in every operand, not ",
                t_rows,
            )
        )


@always_inline
def _check_weight(t: Some[Tensor]):
    comptime assert type_of(t).rank == 1
    comptime assert (
        type_of(t)._shape_types[0].static_value == hidden
    ), "Ergo's residual join takes 8192 channels"


@extensibility.register("norm.post_norm_gated_residual_rms_norm")
struct PostNormGatedResidualRMSNorm:
    """Registers `norm.post_norm_gated_residual_rms_norm`."""

    @staticmethod
    def execute(
        stream: Some[Output & Tensor],
        normed: Some[Output & Tensor],
        branch: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        post_weight: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        next_weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the new residual stream and its next norm.

        `gate` is read before the PDL wait, so the kernel launched before
        this one must not write it.

        Args:
            stream: The new float32 residual stream `[rows, 8192]`.
            normed: The stream after the next norm, bf16 `[rows, 8192]`.
            branch: The branch output, bf16 `[rows, 8192]`.
            residual: The float32 residual stream `[rows, 8192]`.
            post_weight: The branch norm's float32 weight `[8192]`.
            gate: The residual gate's float32 logits `[8192]`.
            next_weight: The next norm's float32 weight `[8192]`.
            eps: The norms' epsilon.
            ctx: Device context.

        Constraints:
            The target is a GPU, and every operand has 8192 channels.

        Raises:
            Error: If the row operands' row counts differ, or the launch
                fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "post_norm_gated_residual_rms_norm is GPU only"
        var rows = Int(branch.shape()[0].value())
        _check_rows(branch, rows)
        _check_rows(stream, rows)
        _check_rows(normed, rows)
        _check_rows(residual, rows)
        _check_weight(post_weight)
        _check_weight(gate)
        _check_weight(next_weight)
        comptime bf16 = DType.bfloat16
        comptime f32 = DType.float32
        post_norm_gated_residual_rms_norm[
            bf16, has_shared=False, has_next=True
        ](
            _in[bf16](branch),
            _in[bf16](branch),
            _in[f32](residual),
            _in[f32](post_weight),
            _in[f32](post_weight),
            _in[f32](gate),
            _in[f32](next_weight),
            _out[f32](stream),
            _out[bf16](normed),
            rows,
            eps,
            ctx,
        )


@extensibility.register("norm.post_norm_gated_residual")
struct PostNormGatedResidual:
    """Registers `norm.post_norm_gated_residual`."""

    @staticmethod
    def execute(
        stream: Some[Output & Tensor],
        branch: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        post_weight: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the new residual stream.

        `gate` is read before the PDL wait, so the kernel launched before
        this one must not write it.

        Args:
            stream: The new float32 residual stream `[rows, 8192]`.
            branch: The branch output, bf16 `[rows, 8192]`.
            residual: The float32 residual stream `[rows, 8192]`.
            post_weight: The branch norm's float32 weight `[8192]`.
            gate: The residual gate's float32 logits `[8192]`.
            eps: The norm's epsilon.
            ctx: Device context.

        Constraints:
            The target is a GPU, and every operand has 8192 channels.

        Raises:
            Error: If the row operands' row counts differ, or the launch
                fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "post_norm_gated_residual is GPU only"
        var rows = Int(branch.shape()[0].value())
        _check_rows(branch, rows)
        _check_rows(stream, rows)
        _check_rows(residual, rows)
        _check_weight(post_weight)
        _check_weight(gate)
        comptime bf16 = DType.bfloat16
        comptime f32 = DType.float32
        var out = _out[f32](stream)
        # Without a next norm the kernel never writes `normed`, so the stream
        # stands in for it.
        post_norm_gated_residual_rms_norm[
            bf16, has_shared=False, has_next=False
        ](
            _in[bf16](branch),
            _in[bf16](branch),
            _in[f32](residual),
            _in[f32](post_weight),
            _in[f32](post_weight),
            _in[f32](gate),
            _in[f32](post_weight),
            out,
            out.unsafe_bitcast[BFloat16](),
            rows,
            eps,
            ctx,
        )


@extensibility.register("norm.shared_post_norm_gated_residual_rms_norm")
struct SharedPostNormGatedResidualRMSNorm:
    """Registers `norm.shared_post_norm_gated_residual_rms_norm`."""

    @staticmethod
    def execute(
        stream: Some[Output & Tensor],
        normed: Some[Output & Tensor],
        routed: Some[Input & Tensor],
        shared: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        shared_weight: Some[Input & Tensor],
        post_weight: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        next_weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the new residual stream and its next norm, joining the
        routed experts' sum and the shared expert's normed output.

        `gate` is read before the PDL wait, so the kernel launched before
        this one must not write it.

        Args:
            stream: The new float32 residual stream `[rows, 8192]`.
            normed: The stream after the next norm, bf16 `[rows, 8192]`.
            routed: The routed experts' float32 sum `[rows, 8192]`.
            shared: The shared expert's bf16 output `[rows, 8192]`.
            residual: The float32 residual stream `[rows, 8192]`.
            shared_weight: The shared expert norm's float32 weight `[8192]`.
            post_weight: The branch norm's float32 weight `[8192]`.
            gate: The residual gate's float32 logits `[8192]`.
            next_weight: The next norm's float32 weight `[8192]`.
            eps: The norms' epsilon.
            ctx: Device context.

        Constraints:
            The target is a GPU, and every operand has 8192 channels.

        Raises:
            Error: If the row operands' row counts differ, or the launch
                fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "shared_post_norm_gated_residual_rms_norm is GPU only"
        var rows = Int(routed.shape()[0].value())
        _check_rows(routed, rows)
        _check_rows(stream, rows)
        _check_rows(normed, rows)
        _check_rows(shared, rows)
        _check_rows(residual, rows)
        _check_weight(shared_weight)
        _check_weight(post_weight)
        _check_weight(gate)
        _check_weight(next_weight)
        comptime bf16 = DType.bfloat16
        comptime f32 = DType.float32
        post_norm_gated_residual_rms_norm[f32, has_shared=True, has_next=True](
            _in[f32](routed),
            _in[bf16](shared),
            _in[f32](residual),
            _in[f32](shared_weight),
            _in[f32](post_weight),
            _in[f32](gate),
            _in[f32](next_weight),
            _out[f32](stream),
            _out[bf16](normed),
            rows,
            eps,
            ctx,
        )


@extensibility.register("norm.shared_post_norm_gated_residual")
struct SharedPostNormGatedResidual:
    """Registers `norm.shared_post_norm_gated_residual`."""

    @staticmethod
    def execute(
        stream: Some[Output & Tensor],
        routed: Some[Input & Tensor],
        shared: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        shared_weight: Some[Input & Tensor],
        post_weight: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the new residual stream, joining the routed experts' sum
        and the shared expert's normed output.

        `gate` is read before the PDL wait, so the kernel launched before
        this one must not write it.

        Args:
            stream: The new float32 residual stream `[rows, 8192]`.
            routed: The routed experts' float32 sum `[rows, 8192]`.
            shared: The shared expert's bf16 output `[rows, 8192]`.
            residual: The float32 residual stream `[rows, 8192]`.
            shared_weight: The shared expert norm's float32 weight `[8192]`.
            post_weight: The branch norm's float32 weight `[8192]`.
            gate: The residual gate's float32 logits `[8192]`.
            eps: The norms' epsilon.
            ctx: Device context.

        Constraints:
            The target is a GPU, and every operand has 8192 channels.

        Raises:
            Error: If the row operands' row counts differ, or the launch
                fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "shared_post_norm_gated_residual is GPU only"
        var rows = Int(routed.shape()[0].value())
        _check_rows(routed, rows)
        _check_rows(stream, rows)
        _check_rows(shared, rows)
        _check_rows(residual, rows)
        _check_weight(shared_weight)
        _check_weight(post_weight)
        _check_weight(gate)
        comptime bf16 = DType.bfloat16
        comptime f32 = DType.float32
        var out = _out[f32](stream)
        # Without a next norm the kernel never writes `normed`, so the stream
        # stands in for it.
        post_norm_gated_residual_rms_norm[f32, has_shared=True, has_next=False](
            _in[f32](routed),
            _in[bf16](shared),
            _in[f32](residual),
            _in[f32](shared_weight),
            _in[f32](post_weight),
            _in[f32](gate),
            _in[f32](post_weight),
            out,
            out.unsafe_bitcast[BFloat16](),
            rows,
            eps,
            ctx,
        )
