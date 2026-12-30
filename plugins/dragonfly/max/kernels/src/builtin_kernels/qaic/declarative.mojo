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
"""Provides device-side entry points for Dragonfly kernels.

Each op is a struct with two static methods:

- `execute_device` is a device function. It takes the operands and scalars as
  arguments and runs the op's device implementation directly.
- `execute_configuration` is a host function. It computes the execution
  configuration the op needs, such as how many cores and threads to launch,
  from the operands' shapes alone.

The graph compiler calls these entry points to compose ops into a graph blob.
It calls `execute_configuration` for every op before the launch, and runs each
op's `execute_device` only on the cores in that op's configuration; every core
still reaches the barrier between ops.

Operands are bound by the tensor traits (`TileTensorable` plus the
`Input`/`Output` roles, or `Fused` plus `Loadable`/`Storable` for an operand
the graph compiler can fuse elementwise ops into), not by a concrete tensor
type, and each op runs a device body from `qaic`.

The configuration is a `LaunchConfig`, which holds NeoDriver's
`NPUExecutionConfiguration`. As a `GridBlockExecutionConfig`, it converts to
the grid and block dims the graph compiler launches with.

Most ops replace an `execute`-style struct elsewhere in `qaic` that launches
the same device body itself. That struct keeps its code but not its
registration, since registering both for one op is an error; restoring its
`@extensibility.register` and removing the op's here rolls the op back. The
others register under names of their own, which a model calls in place of
a host-launched op that can't join a graph blob, or of a built-in op whose
operands live on the host.
"""

import extensibility
from extensibility import (
    Fused,
    Input,
    Loadable,
    MutableInput,
    Output,
    Storable,
    Tensor,
    TileTensorable,
    Workspace,
    workspace_to_tile_tensor,
)
from max._driver.max_license.hal.status import HALError
from max.gpu.host import Dim, GridBlockExecutionConfig
from std.math import align_up
from std.utils.coord import Coord

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    NPU_ALL_THREADS,
)

from ._device import DRAGONFLY
from .attention._mha_per_tile import FA_NUM_CORES, check_fa_paged_table
from .attention.mha_ragged_no_cache import (
    flash_attention_ragged_device,
    ragged_no_cache_workspace_bytes,
)
from .attention.mha_ragged_paged_device import mha_ragged_paged_device
from .elemwise import (
    gate_up_act_type,
    gate_up_prod_strided_kernel,
    gelu_gate_up_prod_kernel,
    gelu_gate_up_prod_num_cores,
    gelu_tanh_gate_up,
)
from .ffn_mega_moe.ffn_activation import get_ffn_activation
from .fused_attn_mxfp6 import rope_norm_split_store_decode_kernel
from .gather import gather_slices
from .layer_norm import layer_norm_gated_residual_impl, layer_norm_impl
from .matmul.adapter import matmul_device, matmul_device_workspace_size
from .matmul.matmul_f32 import (
    f32_lanes,
    matmul_f32_device,
    matmul_f32_supports_k,
)
from .resize import _MAX_OUT_ELEMENTS
from .rms_norm import (
    rms_norm_fused_residual_add_kernel,
    rms_norm_fused_residual_scale_norm_kernel,
    rms_norm_impl,
)
from .rope_ragged import rope_ragged_device
from .rope_split_store import (
    _INT8_KV_PERCHAN,
    _INT8_KV_PERHEAD,
    _INT8_KV_PERTOKEN,
    _MAX_HEAD_DIM,
    mxint8_block,
    rope_split_store_paged_ragged_device,
)
from .softmax.softmax import softmax_impl
from .topk import topk_kernel
from .utils import DRAGONFLY_NUM_CORES


@always_inline
def _rows_and_length(input: Some[Tensor]) -> Tuple[Int, Int]:
    """Flattens a tensor's shape to 2D `(rows, length)`, where `rows` is the
    product of every dimension but the last."""
    comptime rank = type_of(input).rank
    comptime assert rank >= 1, "a scalar has no rows"
    var shape = input.shape()
    var length = Int(shape.tuple()[rank - 1].value())
    var num_rows = Int(shape.product()) // length
    return (num_rows, length)


@always_inline
def _num_cores(num_rows: Int) -> Int:
    """Returns how many cores have rows to work on: one per row, up to every
    core."""
    return min(DRAGONFLY_NUM_CORES, max(1, num_rows))


# TODO(GEX-4507): Return `config` itself, and drop the conversion to grid and
# block dims, once a `DeviceContext` can launch NeoDriver's configuration on
# Dragonfly (DRIV-491). Until then the graph compiler launches with grid and block
# dims, which can't express a core set with gaps or a different thread mask on
# each core, so a `LaunchConfig` holds only a configuration they can.
struct LaunchConfig(Copyable, GridBlockExecutionConfig, Movable):
    """Holds a launch on the Dragonfly device: NeoDriver's configuration that runs
    all threads of cores 0 through `num_cores - 1`.

    Its grid dims are the cores to run, and its block dims the mask of the
    threads each core runs.

    A graph blob launches on every core, and runs each op on all threads of
    the cores its own configuration names.
    """

    var config: NPUExecutionConfiguration
    """The launch, as NeoDriver describes it."""

    def __init__(out self, *, num_cores: Int):
        """Runs all threads of cores 0 through `num_cores - 1`.

        Args:
            num_cores: How many cores to run, up to every core; 0 launches
                nothing.
        """
        self.config = NPUExecutionConfiguration(num_cores=num_cores)

    def normalize_to[
        U: Defaultable & Deinitable & Movable
    ](self) raises HALError -> U:
        comptime assert conforms_to(
            U, GridBlockExecutionConfig
        ), "the destination of `normalize_to` must take a grid and block"
        var canonical = U()
        canonical.set_grid_dim(self.get_grid_dim())
        canonical.set_block_dim(self.get_block_dim())
        return canonical^

    def get_grid_dim(self) -> Dim:
        """Returns the grid dims: one block per core to run."""
        return Dim(self.config.get_num_cores())

    def get_block_dim(self) -> Dim:
        """Returns the block dims: the mask of the threads each core runs.

        Unlike a `GridBlockExecutionConfig` on any other target, whose block
        dims count threads, these are a bitmask that Dragonfly's launch reads as
        each core's hardware threads. Every `LaunchConfig` runs all of a core's
        threads, so the mask's bits are contiguous, but it is still not a count.
        """
        return Dim(NPU_ALL_THREADS)


@extensibility.register("mo.top_k", DRAGONFLY)
struct TopKOp:
    """Computes the `k` largest elements along the last axis, and their
    indices: `mo.top_k` with `axis == rank - 1`.

    It replaces `TopK`, which launches the same device body itself.
    """

    @staticmethod
    def execute_configuration(
        values: Some[Tensor],
        indices: Some[Tensor],
        input: Some[Tensor],
        k: Scalar,
        axis: Scalar,
        sorted: Scalar[DType.bool],
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device(
        values: Some[Output & TileTensorable],
        indices: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        k: Scalar,
        axis: Scalar,
        sorted: Scalar[DType.bool],
    ):
        comptime dtype = type_of(values).dtype
        comptime rank = type_of(input).rank
        comptime assert dtype == type_of(input).dtype, "top_k: dtype mismatch"
        comptime assert (
            type_of(indices).dtype == DType.int64
        ), "top_k: indices are int64"
        var norm_axis = Int(axis)
        if norm_axis < 0:
            norm_axis += rank
        assert norm_axis == rank - 1, "top_k: last axis only"
        var num_rows, n = _rows_and_length(input)
        var k_val = Int(k)
        assert k_val >= 1, "top_k: k must be >= 1"
        assert k_val <= n, "top_k: k must be <= the last dimension"
        var num_cores = _num_cores(num_rows)
        assert (
            Int(npu_core_idx()) < num_cores
        ), "TopKOp.execute_device ran on a core outside its config"
        # The outputs are mutable already; `rebind` only names their concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable cast of `input` and the unsafe origins
        # once `topk_kernel` takes untracked-origin pointers, immutable for its
        # input.
        topk_kernel[dtype=dtype](
            rebind[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]](
                values.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Pointer[Int64, MutUnsafeAnyOrigin]](
                indices.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            num_rows,
            n,
            k_val,
            num_cores,
        )


@extensibility.register("mo.composite.reduce.softmax", DRAGONFLY)
struct SoftmaxOp:
    """Computes the softmax along the last axis:
    `mo.composite.reduce.softmax` with `axis == rank - 1`.

    It replaces `Softmax`, which launches the same device body itself.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        axis: Int
    ](
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(input).rank
        ), "softmax: rank mismatch"
        comptime assert (
            Out.dtype == type_of(input).dtype
        ), "softmax: dtype mismatch"
        comptime assert axis == Out.rank - 1, "softmax: last axis only"
        var num_rows, length = _rows_and_length(input)
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The output is mutable already; `rebind` only names its concrete
        # pointer type.
        # TODO(HWB-505): Drop the mutable cast of `input` and the unsafe origins
        # once `softmax_impl` takes untracked-origin pointers, immutable for its
        # input.
        # Splitting the rows over every core leaves cores past `num_rows` idle,
        # so the kernel runs only on the cores `execute_configuration` asks for.
        softmax_impl[num_cores=DRAGONFLY_NUM_CORES](
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            num_rows,
            length,
        )


@extensibility.register("mo.composite.reduce.rms_norm", DRAGONFLY)
struct RmsNormOp:
    """Computes the RMS norm along the last axis, scaled by `gamma` plus
    `weight_offset`: `mo.composite.reduce.rms_norm`.

    It replaces `RMSNorm`, which launches the same device body itself.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor], gamma: Some[Tensor]
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        epsilon: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        gamma: Some[Input & TileTensorable],
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(input).rank
        ), "rms_norm: rank mismatch"
        comptime assert (
            Out.dtype == type_of(input).dtype
            and Out.dtype == type_of(gamma).dtype
        ), "rms_norm: dtype mismatch"
        comptime assert type_of(gamma).rank == 1, "rms_norm: gamma is one row"
        var num_rows, length = _rows_and_length(input)
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The output is mutable already; `rebind` only names its concrete
        # pointer type.
        # TODO(HWB-505): Drop the mutable casts of `input` and `gamma` and the
        # unsafe origins once `rms_norm_impl` takes untracked-origin pointers,
        # immutable for its inputs.
        # Splitting the rows over every core leaves cores past `num_rows` idle,
        # so the kernel runs only on the cores `execute_configuration` asks for.
        rms_norm_impl[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                gamma.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            epsilon,
            weight_offset.cast[Out.dtype](),
        )


@extensibility.register("norm.rms_norm_fused_residual_add", DRAGONFLY)
struct RmsNormFusedResidualAddOp:
    """Computes `residual_output = rms_norm(input, gamma1) + residual_input`
    and `output = rms_norm(residual_output, gamma2)` along the last axis, in one
    pass over each row: `norm.rms_norm_fused_residual_add`, the custom op the
    Gemma 4 layers emit.

    It replaces `ReduceRMSNormFusedResidualAdd`, which launches the same device
    body itself.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        residual_output: Some[Tensor],
        input: Some[Tensor],
        residual_input: Some[Tensor],
        gamma1: Some[Tensor],
        gamma2: Some[Tensor],
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset1: Float32,
        weight_offset2: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & TileTensorable],
        residual_output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        residual_input: Some[Input & TileTensorable],
        gamma1: Some[Input & TileTensorable],
        gamma2: Some[Input & TileTensorable],
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(residual_output).rank
            and Out.rank == type_of(input).rank
            and Out.rank == type_of(residual_input).rank
        ), "rms_norm_fused_residual_add: rank mismatch"
        comptime assert (
            Out.dtype == type_of(residual_output).dtype
            and Out.dtype == type_of(input).dtype
            and Out.dtype == type_of(residual_input).dtype
            and Out.dtype == type_of(gamma1).dtype
            and Out.dtype == type_of(gamma2).dtype
        ), "rms_norm_fused_residual_add: dtype mismatch"
        comptime assert (
            type_of(gamma1).rank == 1 and type_of(gamma2).rank == 1
        ), "rms_norm_fused_residual_add: gamma1 and gamma2 are one row"
        assert (
            output.shape() == input.shape()
            and residual_output.shape() == input.shape()
            and residual_input.shape() == input.shape()
        ), "rms_norm_fused_residual_add: shape mismatch"
        var num_rows, length = _rows_and_length(input)
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The outputs are mutable already; `rebind` only names their concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `rms_norm_fused_residual_add_kernel` takes
        # untracked-origin pointers, immutable for its inputs.
        # Splitting the rows over every core leaves cores past `num_rows` idle,
        # so the kernel runs only on the cores `execute_configuration` asks for.
        rms_norm_fused_residual_add_kernel[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                residual_output.to_tile_tensor()
                .unsafe_ptr()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                residual_input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gamma1.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gamma2.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            epsilon1,
            epsilon2,
            weight_offset1.cast[Out.dtype](),
            weight_offset2.cast[Out.dtype](),
        )


@extensibility.register("norm.rms_norm_fused_residual_scale_norm", DRAGONFLY)
struct RmsNormFusedResidualScaleNormOp:
    """Computes `residual_output = layer_scalar * (rms_norm(input, gamma1) +
    residual_input)` and `output = rms_norm(residual_output, gamma2)` along the
    last axis, in one pass over each row:
    `norm.rms_norm_fused_residual_scale_norm`.

    It replaces `ReduceRMSNormFusedResidualScaleNorm`, which launches the same
    device body itself.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        residual_output: Some[Tensor],
        input: Some[Tensor],
        residual_input: Some[Tensor],
        gamma1: Some[Tensor],
        gamma2: Some[Tensor],
        layer_scalar: Some[Tensor],
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset1: Float32,
        weight_offset2: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & TileTensorable],
        residual_output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        residual_input: Some[Input & TileTensorable],
        gamma1: Some[Input & TileTensorable],
        gamma2: Some[Input & TileTensorable],
        layer_scalar: Some[Input & TileTensorable],
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(residual_output).rank
            and Out.rank == type_of(input).rank
            and Out.rank == type_of(residual_input).rank
        ), "rms_norm_fused_residual_scale_norm: rank mismatch"
        comptime assert (
            Out.dtype == type_of(residual_output).dtype
            and Out.dtype == type_of(input).dtype
            and Out.dtype == type_of(residual_input).dtype
            and Out.dtype == type_of(gamma1).dtype
            and Out.dtype == type_of(gamma2).dtype
            and Out.dtype == type_of(layer_scalar).dtype
        ), "rms_norm_fused_residual_scale_norm: dtype mismatch"
        comptime assert (
            type_of(gamma1).rank == 1
            and type_of(gamma2).rank == 1
            and type_of(layer_scalar).rank == 1
        ), "rms_norm_fused_residual_scale_norm: gammas and layer_scalar are 1D"
        assert (
            output.shape() == input.shape()
            and residual_output.shape() == input.shape()
            and residual_input.shape() == input.shape()
        ), "rms_norm_fused_residual_scale_norm: shape mismatch"
        assert (
            Int(layer_scalar.shape().product()) == 1
        ), "rms_norm_fused_residual_scale_norm: layer_scalar is one element"
        var num_rows, length = _rows_and_length(input)
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The outputs are mutable already; `rebind` only names their concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `rms_norm_fused_residual_scale_norm_kernel` takes
        # untracked-origin pointers, immutable for its inputs.
        # Splitting the rows over every core leaves cores past `num_rows` idle,
        # so the kernel runs only on the cores `execute_configuration` asks for.
        rms_norm_fused_residual_scale_norm_kernel[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                residual_output.to_tile_tensor()
                .unsafe_ptr()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                residual_input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gamma1.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gamma2.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                layer_scalar.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            epsilon1,
            epsilon2,
            weight_offset1.cast[Out.dtype](),
            weight_offset2.cast[Out.dtype](),
        )


@extensibility.register("mo.composite.reduce.layer_norm", DRAGONFLY)
struct LayerNormOp:
    """Computes the layer norm along the last axis, scaled by `gamma` and
    shifted by `beta`: `mo.composite.reduce.layer_norm`.

    It replaces `LayerNorm`, which launches the same device body itself.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        input: Some[Tensor],
        gamma: Some[Tensor],
        beta: Some[Tensor],
        epsilon: Float32,
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        gamma: Some[Input & TileTensorable],
        beta: Some[Input & TileTensorable],
        epsilon: Float32,
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(input).rank
        ), "layer_norm: rank mismatch"
        comptime assert (
            type_of(gamma).rank == 1 and type_of(beta).rank == 1
        ), "layer_norm: gamma and beta are 1D"
        comptime assert (
            Out.dtype == type_of(input).dtype
            and Out.dtype == type_of(gamma).dtype
            and Out.dtype == type_of(beta).dtype
        ), "layer_norm: dtype mismatch"
        assert output.shape() == input.shape(), "layer_norm: shape mismatch"
        var num_rows, length = _rows_and_length(input)
        assert (
            Int(gamma.shape().product()) == length
            and Int(beta.shape().product()) == length
        ), "layer_norm: gamma and beta must have the input's last dim"
        assert Int(npu_core_idx()) < _num_cores(
            num_rows
        ), "LayerNormOp.execute_device ran on a core outside its config"
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The output is mutable already; `rebind` only names its concrete
        # pointer type.
        # TODO(HWB-505): Drop the mutable casts of `input`, `gamma` and `beta`
        # and the unsafe origins once `layer_norm_impl` takes untracked-origin
        # pointers, immutable for its inputs.
        layer_norm_impl[num_cores=DRAGONFLY_NUM_CORES](
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                gamma.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                beta.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            epsilon,
        )


@extensibility.register("dragonfly.layer_norm_gated_residual", DRAGONFLY)
struct LayerNormGatedResidualOp:
    """Computes `residual_output = residual_input + gate * update`, clamped to
    the dtype's finite range if `clamp`, and `output = layer_norm(
    residual_output) * gamma + beta` along the last axis, in one pass over
    each row: `dragonfly.layer_norm_gated_residual`.

    FLUX.2's blocks end each gated residual add in a modulated LayerNorm,
    which takes the modulation as `gamma` and `beta`.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        residual_output: Some[Tensor],
        residual_input: Some[Tensor],
        update: Some[Tensor],
        gate: Some[Tensor],
        gamma: Some[Tensor],
        beta: Some[Tensor],
    ) -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits the rows among them."""
        var num_rows, _ = _rows_and_length(residual_input)
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        epsilon: Float32,
        clamp: Bool,
    ](
        output: Some[Output & TileTensorable],
        residual_output: Some[Output & TileTensorable],
        residual_input: Some[Input & TileTensorable],
        update: Some[Input & TileTensorable],
        gate: Some[Input & TileTensorable],
        gamma: Some[Input & TileTensorable],
        beta: Some[Input & TileTensorable],
    ):
        comptime Out = type_of(output)
        comptime assert (
            Out.rank == type_of(residual_output).rank
            and Out.rank == type_of(residual_input).rank
            and Out.rank == type_of(update).rank
        ), "layer_norm_gated_residual: rank mismatch"
        comptime assert (
            type_of(gate).rank == 1
            and type_of(gamma).rank == 1
            and type_of(beta).rank == 1
        ), "layer_norm_gated_residual: gate, gamma and beta are one row"
        comptime assert (
            Out.dtype == type_of(residual_output).dtype
            and Out.dtype == type_of(residual_input).dtype
            and Out.dtype == type_of(update).dtype
            and Out.dtype == type_of(gate).dtype
            and Out.dtype == type_of(gamma).dtype
            and Out.dtype == type_of(beta).dtype
        ), "layer_norm_gated_residual: dtype mismatch"
        assert (
            output.shape() == residual_input.shape()
            and residual_output.shape() == residual_input.shape()
            and update.shape() == residual_input.shape()
        ), "layer_norm_gated_residual: shape mismatch"
        var num_rows, length = _rows_and_length(residual_input)
        assert (
            Int(gate.shape().product()) == length
            and Int(gamma.shape().product()) == length
            and Int(beta.shape().product()) == length
        ), "layer_norm_gated_residual: gate, gamma and beta need the last dim"
        assert Int(npu_core_idx()) < _num_cores(num_rows), (
            "LayerNormGatedResidualOp.execute_device ran on a core outside"
            " its config"
        )
        comptime T = Pointer[Scalar[Out.dtype], MutUnsafeAnyOrigin]
        # The outputs are mutable already; `rebind` only names their concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `layer_norm_gated_residual_impl` takes untracked-origin
        # pointers, immutable for its inputs.
        layer_norm_gated_residual_impl[
            num_cores=DRAGONFLY_NUM_CORES, clamp=clamp
        ](
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                residual_output.to_tile_tensor()
                .unsafe_ptr()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                residual_input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                update.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gate.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                gamma.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                beta.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            epsilon,
        )


@always_inline
def _gate_up_prod_configuration[
    name: StaticString
](prod: Some[Tensor], gate_up: Some[Tensor]) raises -> LaunchConfig:
    """Returns the launch of `gelu_gate_up_prod_kernel` for the op `name`: every
    core the kernel gives work to, with every thread of each core. The kernel
    splits `prod`'s vectors among the cores' HVX threads, so even one row runs
    on every core.

    Raises:
        If `gate_up` doesn't have `prod`'s rows at twice their length.
    """
    var num_rows, length = _rows_and_length(prod)
    var gate_up_rows, gate_up_length = _rows_and_length(gate_up)
    if gate_up_rows != num_rows or gate_up_length != 2 * length:
        raise Error(
            t"{name}: the [gate | up] input must be [rows, 2 * K] for a"
            t" [rows, K] output"
        )
    return LaunchConfig(
        num_cores=gelu_gate_up_prod_num_cores[
            type_of(prod).dtype, DRAGONFLY_NUM_CORES
        ](num_rows, length)
    )


@always_inline
def _gate_up_prod_device[
    name: StaticString, gelu_scale: Float64, act: gate_up_act_type
](prod: Some[Output & TileTensorable], gate_up: Some[Input & TileTensorable],):
    """Runs `gelu_gate_up_prod_kernel` for the op `name`:
    `prod = act(gate, up, gelu_scale)` over the `[gate | up]` rows of
    `gate_up`."""
    comptime dtype = type_of(prod).dtype
    comptime assert type_of(gate_up).dtype == dtype, t"{name}: dtype mismatch"
    comptime assert dtype == .float16, t"{name}: fp16 only"
    comptime assert (
        type_of(prod).rank == type_of(gate_up).rank
    ), t"{name}: rank mismatch"
    var num_rows, length = _rows_and_length(prod)
    comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    # The assert above makes the two dtypes equal; `rebind` names `gate_up`'s
    # pointer by the dtype of `prod`, which the kernel takes for both.
    # TODO(HWB-505): Drop the mutable cast of `gate_up` and the unsafe
    # origins once `gelu_gate_up_prod_kernel` takes untracked-origin
    # pointers, immutable for its input.
    gelu_gate_up_prod_kernel[
        num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale, act=act
    ](
        prod.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin(),
        rebind[T](
            gate_up.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        num_rows,
        length,
    )


@extensibility.register("elementwise.gelu_gate_up_prod", DRAGONFLY)
struct GeluGateUpProdOp:
    """Computes `prod = gelu(gate) * (up / loss_scale_recip)` from `gate_up`,
    each row of which is `[gate | up]`: the activation of Gemma4's MLP.

    It is the activation half of `matmul.gelu_gate_up_down_gemv`, which also
    runs the down projection and, for one row, folds the activation into its
    GEMV. A model calls this op and `mo.matmul` in its place, so that a graph
    blob can launch both.
    """

    @staticmethod
    def execute_configuration(
        prod: Some[Tensor], gate_up: Some[Tensor]
    ) raises -> LaunchConfig:
        """Returns a launch on every core the device body gives work to, with
        every thread of each core; the body splits `prod`'s vectors among the
        cores' HVX threads, so even one row runs on every core.

        Raises:
            If `gate_up` doesn't have `prod`'s rows at twice their length.
        """
        return _gate_up_prod_configuration[
            name="elementwise.gelu_gate_up_prod"
        ](prod, gate_up)

    @staticmethod
    def execute_device[
        loss_scale_recip: Int
    ](
        prod: Some[Output & TileTensorable],
        gate_up: Some[Input & TileTensorable],
    ):
        _gate_up_prod_device[
            name="elementwise.gelu_gate_up_prod",
            gelu_scale=1.0 / Float64(loss_scale_recip),
            act=gelu_tanh_gate_up,
        ](prod, gate_up)


@extensibility.register("ep.fused_silu", DRAGONFLY)
struct FusedSiluOp:
    """Computes `output = activation(gate) * up` from `input`, each row of
    which is `[gate | up]`: the builtin `ep.fused_silu`, which an MoE calls
    between its grouped matmuls.

    It computes every row and doesn't read `row_offsets`. The rows past the
    last row offset hold no defined result, as in the builtin kernel, which
    leaves them unwritten.

    Warning: both activations compute `1 + tanh` in fp16, which cancels for a
    negative gate. The result is then zero, or as much as three times the
    true value: for `gelu_tanh` at gates from -6 to -3, and for `silu` at
    gates below -6. The error is at most about 6e-4 * |up| for `gelu_tanh`
    and 2e-3 * |up| for `silu`, so it is small unless `up` is large. The
    builtin kernel computes in float32, which is more precise but slower, and
    has no such error.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor], row_offsets: Some[Tensor]
    ) raises -> LaunchConfig:
        """Returns a launch on every core the device body gives work to, with
        every thread of each core.

        Raises:
            If `input` doesn't have `output`'s rows at twice their length.
        """
        return _gate_up_prod_configuration[name="ep.fused_silu"](output, input)

    @staticmethod
    def execute_device[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
    ](
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        row_offsets: Some[Input & TileTensorable],
    ):
        # `get_ffn_activation` has more activations, but only these two are
        # tested through this kernel.
        comptime assert (
            activation == "gelu_tanh" or activation == "silu"
        ), "ep.fused_silu: gelu_tanh and silu only"
        comptime assert swiglu_limit == 0, "ep.fused_silu: no clamped silu"
        comptime assert swiglu_alpha == 0, "ep.fused_silu: no swiglu_alpha"
        comptime assert (
            not interleaved
        ), "ep.fused_silu: each row must be [gate | up]"
        _gate_up_prod_device[
            name="ep.fused_silu",
            gelu_scale=1.0,
            act=get_ffn_activation[activation],
        ](output, input)


@extensibility.register("dragonfly.swiglu", DRAGONFLY)
struct SwigluOp:
    """Computes `output = silu(gate) * up`, where `gate` and `up` are the last
    `2 * K` columns of each row of `input`, for a `[rows, K]` output:
    `dragonfly.swiglu`.

    `input` can be wider than `2 * K`. FLUX.2's single-stream blocks compute
    the attention and MLP inputs in one matmul, and the MLP's `[gate | up]`
    columns come last in each row.

    The activation is the fp16 `silu` of `ep.fused_silu`, which loses
    precision for gates below -6.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) raises -> LaunchConfig:
        """Returns a launch on every core the device body gives work to, with
        every thread of each core.

        Raises:
            If `input` doesn't have `output`'s rows, or is narrower than twice
            `output`'s row length.
        """
        var num_rows, length = _rows_and_length(output)
        var input_rows, input_length = _rows_and_length(input)
        if input_rows != num_rows or input_length < 2 * length:
            raise Error(
                "dragonfly.swiglu: the input must be [rows, W] with W >= 2 * K"
                " for a [rows, K] output"
            )
        return LaunchConfig(
            num_cores=gelu_gate_up_prod_num_cores[
                type_of(output).dtype, DRAGONFLY_NUM_CORES
            ](num_rows, length)
        )

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
    ):
        comptime dtype = type_of(output).dtype
        comptime assert (
            type_of(input).dtype == dtype
        ), "dragonfly.swiglu: dtype mismatch"
        comptime assert dtype == .float16, "dragonfly.swiglu: fp16 only"
        comptime assert (
            type_of(output).rank == type_of(input).rank
        ), "dragonfly.swiglu: rank mismatch"
        var num_rows, length = _rows_and_length(output)
        var _, input_length = _rows_and_length(input)
        comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        # TODO(HWB-505): Drop the mutable cast of `input` and the unsafe
        # origins once the kernel takes untracked-origin pointers, immutable
        # for its input.
        gate_up_prod_strided_kernel[
            num_cores=DRAGONFLY_NUM_CORES,
            gelu_scale=1.0,
            act=get_ffn_activation["silu"],
        ](
            output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin(),
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            num_rows,
            length,
            input_length,
            input_length - 2 * length,
        )


# TODO(HWB-1195): Every body writes each output vector to DDR through
# `c.store`; aic200 needs a DMA store form. Replace it with a tile-level
# store form that the kernel writes by DMA.
# TODO(GEX-4532): With a dynamic M the image holds every body, and each
# launch costs about 100 us more than one that holds only the chosen body.
# Decode buckets make M static only up to the largest bucket. Remove this
# note when the launch cost no longer grows with the bodies that do not run.
@extensibility.register("mo.matmul", DRAGONFLY)
struct MatmulOp:
    """Computes `mo.matmul`: `c = a @ b`, or `a @ b^T` with `transpose_b`, in
    fp16, for an unpacked `b`. In fp32 it computes only `a @ b^T`, for the
    few-output projections models keep in fp32 (`matmul_f32.mojo`).

    When the graph gives `a` and `b` static dims, such as a decode bucket's
    shape or the weights' K and N, the kernel holds only the bodies that those
    dims let run, and chooses among them on the device.

    At large M, the cores pack B once into the workspace, a grid they all read,
    in place of croutonizing B for every output tile. The graph compiler plans
    the workspace like any other buffer, so a call allocates, synchronizes and
    frees nothing.

    `c` is always fused: when nothing fuses into it, its epilogue is a plain
    store. Every device body hands each finished output vector to `c.store`,
    which runs the epilogue and writes the result, in place of writing the
    output itself. So a fused bias, activation, residual add, cast or reshape
    costs no scratch buffer and no second launch. On aic200 these per-vector
    stores to DDR need a DMA store form instead (HWB-1195).
    """

    @staticmethod
    def execute_configuration[
        transpose_b: Bool, packed_b: Bool
    ](c: Some[Tensor], a: Some[Tensor], b: Some[Tensor]) raises -> LaunchConfig:
        """Returns a launch on every thread of every core; the device body
        splits the output among them.

        Raises:
            If `c`, `a` and `b` don't have the shapes of a matmul, or in fp32
            if `K` isn't a positive multiple of 32 that fits VTCM.
        """
        comptime assert not packed_b, "mo.matmul: packed_b not supported"
        var m, k = _rows_and_length(a)
        var c_rows, n = _rows_and_length(c)
        var b_rows, b_length = _rows_and_length(b)
        var b_k = b_length if transpose_b else b_rows
        var b_n = b_rows if transpose_b else b_length
        if c_rows != m or b_k != k or b_n != n:
            raise Error(
                "mo.matmul: c must be [M, N] for a [M, K] a and a ",
                "[N, K]" if transpose_b else "[K, N]",
                " b",
            )
        comptime if type_of(c).dtype == .float32:
            if k <= 0:
                raise Error("mo.matmul: fp32 needs K > 0")
            if k % f32_lanes != 0:
                raise Error(
                    "mo.matmul: fp32 needs K to be a multiple of ", f32_lanes
                )
            if not matmul_f32_supports_k(k):
                raise Error(
                    "mo.matmul: fp32 K is too long for a row of a and b to"
                    " fit VTCM"
                )
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def workspace_size[
        transpose_b: Bool
    ](a: Some[Tensor], b: Some[Tensor]) -> Int:
        """Returns the bytes of the packed-B grid for this shape; none in
        fp32."""
        comptime if type_of(a).dtype == .float32:
            return 0
        var m, k = _rows_and_length(a)
        var b_rows, b_length = _rows_and_length(b)
        return matmul_device_workspace_size[DType.float16, DRAGONFLY_NUM_CORES](
            m, k, b_rows if transpose_b else b_length
        )

    @staticmethod
    def execute_device[
        transpose_b: Bool, packed_b: Bool
    ](
        c: Some[Output & Fused & Storable & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        workspace: Some[Workspace],
    ):
        comptime assert not packed_b, "mo.matmul: packed_b not supported"
        comptime dtype = type_of(c).dtype
        comptime assert (
            type_of(a).dtype == dtype and type_of(b).dtype == dtype
        ), "mo.matmul: dtype mismatch"
        comptime assert (
            type_of(c).rank == 2
            and type_of(a).rank == 2
            and type_of(b).rank == 2
        ), "mo.matmul: rank 2 only"
        comptime if dtype == .float32:
            comptime assert transpose_b, "mo.matmul: fp32 needs transpose_b"
            var m, k = _rows_and_length(a)
            var n, _ = _rows_and_length(b)
            var a_t = a.to_tile_tensor()
            var b_t = b.to_tile_tensor()
            matmul_f32_device[DRAGONFLY_NUM_CORES](
                c,
                a_t.unsafe_ptr().unsafe_bitcast[Float32](),
                b_t.unsafe_ptr().unsafe_bitcast[Float32](),
                m,
                k,
                n,
            )
        else:
            comptime assert dtype == .float16, "mo.matmul: fp16 or fp32 only"
            # A static dim of the graph reaches `matmul_device` as a
            # `ComptimeInt`. With all three static the body is chosen at
            # compile time; otherwise the constants only let the compiler
            # prune the bodies it holds.
            var a_shape = a.shape()
            comptime n_axis = 0 if transpose_b else 1
            var shape = Coord(a_shape[0], a_shape[1], b.shape()[n_axis])
            comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            # TODO(HWB-505): Drop the mutable casts of `a` and `b` and the
            # unsafe origins once `matmul_device` takes untracked-origin
            # pointers, immutable for its inputs and mutable for `workspace`.
            matmul_device[
                num_cores=DRAGONFLY_NUM_CORES, b_transposed=transpose_b
            ](
                c,
                rebind[T](
                    a.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                ),
                rebind[T](
                    b.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                ),
                shape,
                workspace_to_tile_tensor[DType.uint8](
                    workspace, workspace.size()
                )
                .unsafe_ptr()
                .as_unsafe_any_origin(),
            )


@always_inline
def _gather_dims[
    axis: Int
](input: Some[Tensor], indices: Some[Tensor]) -> Tuple[Int, Int, Int, Int]:
    """Returns `(outer, axis_size, num_indices, inner)`: `input` viewed as
    `[outer, axis_size, inner]` around `axis`, and the number of indices."""
    comptime rank = type_of(input).rank
    comptime assert axis >= 0 and axis < rank, "gather: axis out of range"
    var shape = input.shape()
    var outer = 1
    comptime for i in range(axis):
        outer *= Int(shape.tuple()[i].value())
    var inner = 1
    comptime for i in range(axis + 1, rank):
        inner *= Int(shape.tuple()[i].value())
    return (
        outer,
        Int(shape.tuple()[axis].value()),
        Int(indices.shape().product()),
        inner,
    )


@extensibility.register("mo.gather", DRAGONFLY)
struct GatherOp:
    """Gathers the slices of `input` along `axis` that `indices` selects:
    `mo.gather`.

    Its registration is scoped to the Dragonfly device, so a gather on another
    device in the same graph keeps the builtin.
    A negative index counts from the end of the axis, as in the builtin.
    Every operand is fused, as the builtin's are, so the elementwise ops that
    compute the indices or the input, or that consume the output, run inside
    the gather's launch rather than as launches of their own.
    """

    @staticmethod
    def execute_configuration[
        axis: Int
    ](
        output: Some[Tensor], input: Some[Tensor], indices: Some[Tensor]
    ) -> LaunchConfig:
        """Returns a launch on one core per gathered slice, up to every core,
        with every thread of each core; the device body deals the slices over
        them."""
        var outer, _, num_indices, _ = _gather_dims[axis](input, indices)
        return LaunchConfig(num_cores=_num_cores(outer * num_indices))

    @staticmethod
    def execute_device[
        axis: Int
    ](
        output: Some[Output & Fused & Storable & Tensor],
        input: Some[Input & Fused & Loadable & Tensor],
        indices: Some[Input & Fused & Loadable & Tensor],
    ):
        var outer, _, num_indices, _ = _gather_dims[axis](input, indices)
        var num_cores = _num_cores(outer * num_indices)
        assert (
            Int(npu_core_idx()) < num_cores
        ), "GatherOp.execute_device ran on a core outside its config"
        gather_slices[axis](output, input, indices, num_cores)


@always_inline
def _dim[i: Int](t: Some[Tensor]) -> Int:
    """Returns dimension `i` of a tensor's shape."""
    return Int(t.shape().tuple()[i].value())


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.declarative", DRAGONFLY
)
struct RopeSplitStoreDeclarativeOp:
    """Applies RoPE to Q into `output`, and to K, and stores K and V into the
    paged fp16 KV cache `kv_blocks`, as `kv_cache.rope_split_store.ragged.paged`
    does.

    It has a name of its own, which a model calls in place of
    `kv_cache.rope_split_store.ragged.paged`, and it takes only the operands
    its body reads. The built-in op also takes `page_stride`,
    `max_prompt_length` and `max_cache_length`, which live on the host, and a
    Dragonfly launch can't take a host pointer. So the caller must pass a packed
    paged pool, which is the only kind the Dragonfly KV cache makes: unlike
    `RopeSplitStoreRaggedPaged`, this op can't check it.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        qkv: Some[Tensor],
        input_row_offsets: Some[Tensor],
        freqs_cis: Some[Tensor],
        kv_blocks: Some[Tensor],
        cache_lengths: Some[Tensor],
        kv_lookup_table: Some[Tensor],
        layer_idx: UInt32,
    ) -> LaunchConfig:
        """Returns a launch on every core, as `RopeSplitStoreRaggedPaged`
        launches the same body; the body deals the (token, Q head) work-items
        over the cores' threads."""
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        interleaved: Bool,
    ](
        output: Some[Output & TileTensorable],
        qkv: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        freqs_cis: Some[Input & TileTensorable],
        kv_blocks: Some[MutableInput & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        layer_idx: UInt32,
    ):
        comptime dtype = type_of(qkv).dtype
        comptime assert (
            dtype == .float16
            and type_of(output).dtype == .float16
            and type_of(kv_blocks).dtype == .float16
        ), "rope_split_store.ragged.paged.declarative: fp16 only"
        comptime assert (
            type_of(output).rank == 2
            and type_of(qkv).rank == 2
            and type_of(freqs_cis).rank == 2
            and type_of(kv_blocks).rank == 6
            and type_of(kv_lookup_table).rank == 2
        ), "rope_split_store.ragged.paged.declarative: operand rank mismatch"
        comptime assert (
            type_of(input_row_offsets).dtype == .uint32
            and type_of(cache_lengths).dtype == .uint32
            and type_of(kv_lookup_table).dtype == .uint32
        ), "rope_split_store.ragged.paged.declarative: index dtype mismatch"
        comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime U = Pointer[UInt32, MutUnsafeAnyOrigin]
        # The outputs are mutable already; `rebind` only names the concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `rope_split_store_paged_ragged_device` takes
        # untracked-origin pointers, immutable for its inputs.
        rope_split_store_paged_ragged_device[
            num_cores=DRAGONFLY_NUM_CORES, interleaved=interleaved
        ](
            rebind[T](
                qkv.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            freqs_cis.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[U](
                input_row_offsets.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                cache_lengths.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                kv_blocks.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[U](
                kv_lookup_table.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            _dim[0](qkv),
            _dim[0](input_row_offsets) - 1,
            _dim[1](output),
            _dim[1](qkv),
            _dim[5](kv_blocks),
            _dim[4](kv_blocks),
            _dim[2](kv_blocks),
            _dim[3](kv_blocks),
            _dim[1](kv_lookup_table),
            Int(layer_idx),
        )


def _mha_ragged_paged_launch_config[
    op_name: StaticString
](
    input_row_offsets: Some[Tensor], kv_lookup_table: Some[Tensor]
) raises -> LaunchConfig:
    """Returns the paged attention ops' launch on every core, with every thread
    of each core; the device body runs the decode or the prefill body on its
    own threads, as `QaicMhaRaggedPaged`'s dispatcher launches it.

    Raises:
        If the batch or the page table exceed the caps the bodies size their
        per-sequence metadata for: the batch cap alone, and the batch * table
        width product against the VTCM table copy's total.
    """
    var batch_size = _dim[0](input_row_offsets) - 1
    var pages_per_seq = _dim[1](kv_lookup_table)
    check_fa_paged_table(op_name, batch_size, pages_per_seq)
    return LaunchConfig(num_cores=FA_NUM_CORES)


@extensibility.register("mo.composite.rope.ragged", DRAGONFLY)
struct RopeRaggedOp:
    """Applies RoPE to every head of a ragged batch at each token's cache
    position, with no KV-cache store: `mo.composite.rope.ragged`.

    A partial rotation needs the interleaved layout. The built-in kernel's
    non-interleaved partial RoPE pairs channels across the whole head, and no
    Dragonfly model uses it.
    """

    @staticmethod
    def execute_configuration[
        interleaved: Bool
    ](
        output: Some[Tensor],
        x: Some[Tensor],
        input_row_offsets: Some[Tensor],
        start_pos: Some[Tensor],
        freqs_cis: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every core; the body deals the (token, head)
        work-items over the cores' threads.

        Raises:
            If a head or a `freqs_cis` row has an odd width, a `freqs_cis` row
            is empty or wider than a head, a row narrower than a head comes
            without the interleaved layout, or `start_pos` doesn't hold one
            entry per sequence of `input_row_offsets`.
        """
        var head_dim = _dim[2](x)
        var rope_dim = _dim[1](freqs_cis)
        if (
            head_dim % 2 != 0
            or rope_dim % 2 != 0
            or rope_dim <= 0
            or rope_dim > head_dim
        ):
            raise Error(
                "rope.ragged: heads and freqs_cis rows must have even widths,"
                " with a freqs_cis row no wider than a head"
            )
        if not interleaved and rope_dim != head_dim:
            raise Error(
                "rope.ragged: a partial rotation needs the interleaved layout"
            )
        var batch_size = _dim[0](input_row_offsets) - 1
        if batch_size < 0 or _dim[0](start_pos) != batch_size:
            raise Error(
                "rope.ragged: start_pos needs one entry per sequence, one"
                " fewer than input_row_offsets"
            )
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        interleaved: Bool,
        rope_first: Bool,
    ](
        output: Some[Output & TileTensorable],
        x: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        start_pos: Some[Input & TileTensorable],
        freqs_cis: Some[Input & TileTensorable],
    ):
        comptime dtype = type_of(x).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert (
            dtype == .float16 and type_of(output).dtype == .float16
        ), "rope.ragged: fp16 input and output only"
        comptime assert (
            freq_dtype == .float16 or freq_dtype == .float32
        ), "rope.ragged: fp16 or fp32 freqs_cis only"
        comptime assert (
            type_of(output).rank == 3
            and type_of(x).rank == 3
            and type_of(input_row_offsets).rank == 1
            and type_of(start_pos).rank == 1
            and type_of(freqs_cis).rank == 2
        ), "rope.ragged: operand rank mismatch"
        comptime assert (
            type_of(input_row_offsets).dtype == .uint32
            and type_of(start_pos).dtype == .uint32
        ), "rope.ragged: index dtype mismatch"
        comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime U = Pointer[UInt32, MutUnsafeAnyOrigin]
        # An operand can be a view of a larger tensor, so the body reads each
        # one through its own strides.
        var x_tile = x.to_tile_tensor()
        var freqs_tile = freqs_cis.to_tile_tensor()
        var offsets_tile = input_row_offsets.to_tile_tensor()
        var start_tile = start_pos.to_tile_tensor()
        var out_tile = output.to_tile_tensor()
        # The output is mutable already; `rebind` only names the concrete
        # pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `rope_ragged_device` takes untracked-origin pointers,
        # immutable for its inputs.
        rope_ragged_device[
            num_cores=DRAGONFLY_NUM_CORES,
            interleaved=interleaved,
            rope_first=rope_first,
        ](
            rebind[T](
                x_tile.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            freqs_tile.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            rebind[U](
                offsets_tile.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                start_tile.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](out_tile.unsafe_ptr().as_unsafe_any_origin()),
            _dim[0](x),
            _dim[0](input_row_offsets) - 1,
            _dim[1](x),
            _dim[2](x),
            _dim[1](freqs_cis),
            Int(x_tile.dynamic_stride(0)),
            Int(x_tile.dynamic_stride(1)),
            Int(x_tile.dynamic_stride(2)),
            Int(out_tile.dynamic_stride(0)),
            Int(out_tile.dynamic_stride(1)),
            Int(out_tile.dynamic_stride(2)),
            Int(freqs_tile.dynamic_stride(0)),
            Int(freqs_tile.dynamic_stride(1)),
            Int(offsets_tile.dynamic_stride(0)),
            Int(start_tile.dynamic_stride(0)),
        )


@extensibility.register("attention.mha.ragged.paged.declarative", DRAGONFLY)
struct MhaRaggedPagedDeclarativeOp:
    """Computes causal, or sliding-window, attention of ragged queries over the
    paged fp16 KV cache, as `attention.mha.ragged.paged` does, with the decode
    and prefill bodies that `QaicMhaRaggedPaged` launches.

    It has a name of its own, which a model calls in place of
    `attention.mha.ragged.paged`, and it takes only the operands its bodies
    read. The built-in op also takes `page_stride`, `max_prompt_length`,
    `max_cache_length`, `mha_decode_dispatch_metadata` and `mixed_step_split`,
    which live on the host, and a Dragonfly launch can't take a host pointer. So the caller must pass a packed
    paged pool, which is the only kind the Dragonfly KV cache makes.

    A model that keeps `attention.mha.ragged.paged` also keeps its host-side
    launch: a decode launch of this device form takes longer, because one
    kernel holds both bodies and the device's per-launch preparation grows
    with the kernel's image. A graph whose `q` and offsets
    have static leading dims, such as a decode bucket's, gets a kernel with
    only the body that runs.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        q: Some[Tensor],
        input_row_offsets: Some[Tensor],
        kv_blocks: Some[Tensor],
        cache_lengths: Some[Tensor],
        kv_lookup_table: Some[Tensor],
        layer_idx: UInt32,
        scale: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on every core, with every thread of each core; the
        device body runs the decode or the prefill body on its own threads, as
        `QaicMhaRaggedPaged`'s dispatcher launches it.

        Raises:
            ValueError: If the batch or the pages per sequence exceed the
                caps the bodies size their per-sequence metadata for.
        """
        return _mha_ragged_paged_launch_config[
            "attention.mha.ragged.paged.declarative"
        ](input_row_offsets, kv_lookup_table)

    @staticmethod
    def execute_device[
        local_window_size: Int = -1,
    ](
        output: Some[Output & TileTensorable],
        q: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        kv_blocks: Some[MutableInput & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        layer_idx: UInt32,
        scale: Float32,
    ):
        comptime dtype = type_of(q).dtype
        comptime assert (
            dtype == .float16
            and type_of(output).dtype == .float16
            and type_of(kv_blocks).dtype == .float16
        ), "attention.mha.ragged.paged.declarative: fp16 only"
        comptime assert (
            type_of(q).rank == 3
            and type_of(output).rank == 3
            and type_of(kv_blocks).rank == 6
            and type_of(kv_lookup_table).rank == 2
        ), "attention.mha.ragged.paged.declarative: operand rank mismatch"
        comptime assert (
            type_of(input_row_offsets).dtype == .uint32
            and type_of(cache_lengths).dtype == .uint32
            and type_of(kv_lookup_table).dtype == .uint32
        ), "attention.mha.ragged.paged.declarative: index dtype mismatch"
        comptime H = type_of(q).LayoutType.static_shape[1]
        comptime D = type_of(q).LayoutType.static_shape[2]
        comptime page_size = type_of(kv_blocks).LayoutType.static_shape[3]
        comptime Hkv = type_of(kv_blocks).LayoutType.static_shape[4]
        comptime assert H > 0 and D > 0 and page_size > 0 and Hkv > 0, (
            "attention.mha.ragged.paged.declarative: the head counts, head"
            " size and page size must be static"
        )
        comptime static_offsets = type_of(
            input_row_offsets
        ).LayoutType.static_shape[0]
        comptime T = Pointer[Float16, MutUnsafeAnyOrigin]
        comptime U = Pointer[UInt32, MutUnsafeAnyOrigin]
        # `rebind` only names the concrete pointer types.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `mha_ragged_paged_device` takes untracked-origin
        # pointers, immutable for its inputs.
        mha_ragged_paged_device[
            num_cores=FA_NUM_CORES,
            n_heads=H,
            head_dim=D,
            n_kv_heads=Hkv,
            page_size=page_size,
            # -1 is full causal attention, which the bodies spell 0.
            local_window=local_window_size if local_window_size > 0 else 0,
            static_total_q_len=type_of(q).LayoutType.static_shape[0],
            static_batch_size=static_offsets - 1 if static_offsets > 0 else -1,
        ](
            rebind[T](
                q.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                kv_blocks.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[U](
                input_row_offsets.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                cache_lengths.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                kv_lookup_table.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            _dim[0](q),
            _dim[1](kv_lookup_table),
            _dim[2](kv_blocks),
            layer_idx,
            _dim[0](input_row_offsets) - 1,
            scale.cast[DType.float16](),
        )


@extensibility.register("attention.mha.ragged.no_cache.declarative", DRAGONFLY)
struct MhaRaggedNoCacheDeclarativeOp:
    """Computes unmasked attention within each sequence of a ragged batch, as
    `attention.mha.ragged.no_cache` does with the null mask, with no KV cache.

    It has a name of its own, which a model calls in place of
    `attention.mha.ragged.no_cache`, and it takes only the operands its body
    reads. The built-in op also takes `q_max_seq_len`, which lives on the
    host, and a mask, which a vision tower doesn't use.

    For a head dimension that is not a multiple of 32, the body pads Q, K and
    V in the workspace, so a call allocates nothing.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        q: Some[Tensor],
        k: Some[Tensor],
        v: Some[Tensor],
        input_row_offsets: Some[Tensor],
        scale: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on every thread of every core: the body splits
        each image's heads among the cores, and every core reaches its
        barriers.

        Raises:
            If the operands don't have the shapes of ragged attention, or the
            padded queries hold more elements than the device indexes.
        """
        var rows = _dim[0](q)
        var heads = _dim[1](q)
        var kv_heads = _dim[1](k)
        var head_dim = _dim[2](q)
        if (
            _dim[0](k) != rows
            or _dim[0](v) != rows
            or _dim[1](v) != kv_heads
            or _dim[2](k) != head_dim
            or _dim[2](v) != head_dim
            or _dim[0](output) != rows
            or _dim[1](output) != heads
            or _dim[2](output) != head_dim
        ):
            raise Error(
                "attention.mha.ragged.no_cache.declarative: q and output must"
                " be [rows, heads, head_dim], and k and v [rows, kv_heads,"
                " head_dim]"
            )
        if kv_heads == 0 or heads % kv_heads != 0:
            raise Error(
                "attention.mha.ragged.no_cache.declarative: kv heads must"
                " divide the query heads"
            )
        if _dim[0](input_row_offsets) < 1:
            raise Error(
                "attention.mha.ragged.no_cache.declarative: input_row_offsets"
                " needs one entry for each sequence, and one more"
            )
        var padded_elements = rows * heads * align_up(head_dim, 32)
        if padded_elements > _MAX_OUT_ELEMENTS:
            raise Error(
                (
                    "attention.mha.ragged.no_cache.declarative: the padded"
                    " queries hold "
                ),
                padded_elements,
                " elements, more than ",
                _MAX_OUT_ELEMENTS,
            )
        return LaunchConfig(num_cores=FA_NUM_CORES)

    @staticmethod
    def workspace_size(
        q: Some[Tensor],
        k: Some[Tensor],
        v: Some[Tensor],
        input_row_offsets: Some[Tensor],
    ) -> Int:
        """Returns the bytes of the padded Q, K, V and output, or 1 when the
        head dimension needs no padding."""
        return ragged_no_cache_workspace_bytes(
            _dim[0](q), _dim[1](q), _dim[1](k), _dim[2](q)
        )

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        q: Some[Input & TileTensorable],
        k: Some[Input & TileTensorable],
        v: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        scale: Float32,
        workspace: Some[Workspace],
    ):
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(q).dtype == .float16
            and type_of(k).dtype == .float16
            and type_of(v).dtype == .float16
        ), "attention.mha.ragged.no_cache.declarative: fp16 only"
        comptime assert (
            type_of(output).rank == 3
            and type_of(q).rank == 3
            and type_of(k).rank == 3
            and type_of(v).rank == 3
            and type_of(input_row_offsets).rank == 1
        ), "attention.mha.ragged.no_cache.declarative: operand rank mismatch"
        comptime assert (
            type_of(input_row_offsets).dtype == .uint32
        ), "attention.mha.ragged.no_cache.declarative: uint32 row offsets only"
        comptime H = type_of(q).LayoutType.static_shape[1]
        comptime D = type_of(q).LayoutType.static_shape[2]
        comptime Hkv = type_of(k).LayoutType.static_shape[1]
        comptime assert H > 0 and D > 0 and Hkv > 0, (
            "attention.mha.ragged.no_cache.declarative: the head counts and"
            " head size must be static"
        )
        comptime assert FA_NUM_CORES == DRAGONFLY_NUM_CORES, (
            "attention.mha.ragged.no_cache.declarative: the body's barriers"
            " need every core of the device"
        )
        comptime T = Pointer[Float16, MutUnsafeAnyOrigin]
        # `rebind` only names the concrete pointer types. The body reads
        # every operand as packed rows, as the built-in op does.
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `flash_attention_ragged_device` takes untracked-origin
        # pointers, immutable for its inputs.
        flash_attention_ragged_device[
            num_cores=FA_NUM_CORES,
            n_heads=H,
            head_dim=D,
            n_kv_heads=Hkv,
        ](
            rebind[T](
                q.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                k.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                v.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt32, MutUnsafeAnyOrigin]](
                input_row_offsets.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            _dim[0](q),
            _dim[0](input_row_offsets) - 1,
            scale.cast[DType.float16](),
            workspace_to_tile_tensor[DType.uint8](workspace, workspace.size())
            .unsafe_ptr()
            .as_unsafe_any_origin(),
        )


@extensibility.register("attention.mha.ragged.paged.mxint8", DRAGONFLY)
struct MhaRaggedPagedMxint8Op:
    """Computes causal, or sliding-window, attention of fp16 ragged queries
    over the paged per-block MXINT8 KV cache, with the int8 decode and prefill
    bodies that `flash_attention_ragged_paged_dispatch` launches.

    It takes only the operands its bodies read, for the same reason as
    `MhaRaggedPagedDeclarativeOp`, plus the paged block scales `kv_scales`,
    which share the values' page lookup table. So the caller must pass packed
    paged pools. With dynamic query and sequence counts the kernel holds both
    bodies, which makes a decode launch outside a graph blob slower than a
    host-chosen one.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        q: Some[Tensor],
        input_row_offsets: Some[Tensor],
        kv_blocks: Some[Tensor],
        cache_lengths: Some[Tensor],
        kv_lookup_table: Some[Tensor],
        kv_scales: Some[Tensor],
        layer_idx: UInt32,
        scale: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on every core, with every thread of each core, as
        `MhaRaggedPagedDeclarativeOp` does.

        Raises:
            ValueError: If `kv_scales` isn't `kv_blocks`'s shape with one
                scale per MXINT8 block of the head dim, or the batch or the
                pages per sequence exceed the caps the bodies size their
                per-sequence metadata for.
        """
        # The bodies address the scales through the values' page lookup table,
        # so a mismatched scales pool is read out of bounds.
        var head_dim = _dim[5](kv_blocks)
        var block = mxint8_block(head_dim)
        var scales_match = _dim[5](kv_scales) == head_dim // block
        comptime for i in range(5):
            scales_match = scales_match and _dim[i](kv_scales) == _dim[i](
                kv_blocks
            )
        if not scales_match:
            raise Error(
                "attention.mha.ragged.paged.mxint8: kv_scales must have",
                " kv_blocks's shape, with head_dim ",
                head_dim,
                " / MXINT8 block ",
                block,
                " as the last dim",
            )
        return _mha_ragged_paged_launch_config[
            "attention.mha.ragged.paged.mxint8"
        ](input_row_offsets, kv_lookup_table)

    @staticmethod
    def execute_device[
        local_window_size: Int = -1,
    ](
        output: Some[Output & TileTensorable],
        q: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        kv_blocks: Some[MutableInput & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        kv_scales: Some[MutableInput & TileTensorable],
        layer_idx: UInt32,
        scale: Float32,
    ):
        comptime assert (
            type_of(q).dtype == .float16
            and type_of(output).dtype == .float16
            and type_of(kv_blocks).dtype == .int8
            and type_of(kv_scales).dtype == .float16
        ), (
            "attention.mha.ragged.paged.mxint8: fp16 queries over"
            " an int8 cache with fp16 scales"
        )
        comptime assert (
            type_of(q).rank == 3
            and type_of(output).rank == 3
            and type_of(kv_blocks).rank == 6
            and type_of(kv_scales).rank == 6
            and type_of(kv_lookup_table).rank == 2
        ), "attention.mha.ragged.paged.mxint8: operand rank mismatch"
        comptime assert (
            type_of(input_row_offsets).dtype == .uint32
            and type_of(cache_lengths).dtype == .uint32
            and type_of(kv_lookup_table).dtype == .uint32
        ), "attention.mha.ragged.paged.mxint8: index dtype mismatch"
        comptime H = type_of(q).LayoutType.static_shape[1]
        comptime D = type_of(q).LayoutType.static_shape[2]
        comptime page_size = type_of(kv_blocks).LayoutType.static_shape[3]
        comptime Hkv = type_of(kv_blocks).LayoutType.static_shape[4]
        comptime assert H > 0 and D > 0 and page_size > 0 and Hkv > 0, (
            "attention.mha.ragged.paged.mxint8: the head counts,"
            " head size and page size must be static"
        )
        comptime static_offsets = type_of(
            input_row_offsets
        ).LayoutType.static_shape[0]
        comptime T = Pointer[Float16, MutUnsafeAnyOrigin]
        comptime U = Pointer[UInt32, MutUnsafeAnyOrigin]
        # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
        # origins once `mha_ragged_paged_device` takes untracked-origin
        # pointers, immutable for its inputs.
        mha_ragged_paged_device[
            num_cores=FA_NUM_CORES,
            n_heads=H,
            head_dim=D,
            n_kv_heads=Hkv,
            page_size=page_size,
            # -1 is full causal attention, which the bodies spell 0.
            local_window=local_window_size if local_window_size > 0 else 0,
            static_total_q_len=type_of(q).LayoutType.static_shape[0],
            static_batch_size=static_offsets - 1 if static_offsets > 0 else -1,
            cache_is_int8=True,
        ](
            rebind[T](
                q.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            # The bodies take the int8 cache through an fp16 pointer.
            kv_blocks.to_tile_tensor()
            .unsafe_ptr()
            .as_unsafe_any_origin()
            .unsafe_bitcast[Float16](),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[U](
                input_row_offsets.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                cache_lengths.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[U](
                kv_lookup_table.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            _dim[0](q),
            _dim[1](kv_lookup_table),
            _dim[2](kv_blocks),
            layer_idx,
            _dim[0](input_row_offsets) - 1,
            scale.cast[DType.float16](),
            rebind[T](
                kv_scales.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
        )


@always_inline
def _rope_norm_split_store[
    interleaved: Bool,
    epsilon: Float32,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int,
](
    output: Some[Output & TileTensorable],
    qkv: Some[Input & TileTensorable],
    input_row_offsets: Some[Input & TileTensorable],
    freqs_cis: Some[Input & TileTensorable],
    q_gamma: Some[Input & TileTensorable],
    k_gamma: Some[Input & TileTensorable],
    kv_blocks: Some[MutableInput & TileTensorable],
    cache_lengths: Some[Input & TileTensorable],
    kv_lookup_table: Some[Input & TileTensorable],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_idx: UInt32,
):
    """RMS-normalizes each Q and K head, applies RoPE, writes Q to `output`
    and stores K and V into the paged cache, as the `with_qk_norm` RoPE stores
    do from the host."""
    comptime dtype = type_of(qkv).dtype
    comptime assert (
        dtype == .float16
        and type_of(output).dtype == .float16
        and type_of(q_gamma).dtype == .float16
        and type_of(k_gamma).dtype == .float16
    ), "rope_split_store.ragged.paged.with_qk_norm: fp16 activations only"
    comptime assert (
        type_of(output).rank == 2
        and type_of(qkv).rank == 2
        and type_of(freqs_cis).rank == 2
        and type_of(q_gamma).rank == 1
        and type_of(k_gamma).rank == 1
        and type_of(kv_blocks).rank == 6
        and type_of(kv_lookup_table).rank == 2
    ), "rope_split_store.ragged.paged.with_qk_norm: operand rank mismatch"
    comptime assert (
        type_of(input_row_offsets).dtype == .uint32
        and type_of(cache_lengths).dtype == .uint32
        and type_of(kv_lookup_table).dtype == .uint32
    ), "rope_split_store.ragged.paged.with_qk_norm: index dtype mismatch"
    # The kernel normalizes each head in a scratch array of `_MAX_HEAD_DIM`
    # elements, and nothing checks the head size at run time.
    comptime head_size = type_of(kv_blocks).LayoutType.static_shape[5]
    comptime assert head_size > 0 and head_size <= _MAX_HEAD_DIM, (
        "rope_split_store.ragged.paged.with_qk_norm: the head size must be"
        " static and at most _MAX_HEAD_DIM"
    )
    comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    comptime U = Pointer[UInt32, MutUnsafeAnyOrigin]
    # The kernel takes an int8 cache through an fp16-typed pointer and
    # reinterprets it, as the host op passes it. `rebind` only names the
    # concrete pointer types.
    # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
    # origins once `rope_norm_split_store_decode_kernel` takes
    # untracked-origin pointers, immutable for its inputs.
    rope_norm_split_store_decode_kernel[
        num_cores=DRAGONFLY_NUM_CORES,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        mx_block=mx_block,
        cache_is_int8=cache_is_int8,
    ](
        rebind[T](output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()),
        rebind[T](
            qkv.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        freqs_cis.to_tile_tensor()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .as_unsafe_any_origin(),
        rebind[U](
            input_row_offsets.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[U](
            cache_lengths.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        kv_blocks.to_tile_tensor()
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[dtype]]()
        .as_unsafe_any_origin(),
        rebind[U](
            kv_lookup_table.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            q_gamma.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            k_gamma.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        kv_scales,
        _dim[0](qkv),
        _dim[0](input_row_offsets) - 1,
        _dim[1](output),
        _dim[1](qkv),
        _dim[5](kv_blocks),
        _dim[4](kv_blocks),
        _dim[2](kv_blocks),
        _dim[3](kv_blocks),
        _dim[1](kv_lookup_table),
        Int(layer_idx),
        epsilon,
    )


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_qk_norm.declarative", DRAGONFLY
)
struct RopeSplitStoreWithQkNormDeclarativeOp:
    """RMS-normalizes each Q and K head by its gamma, applies RoPE, writes Q
    to `output` and stores K and V into the paged fp16 KV cache `kv_blocks`, as
    `kv_cache.rope_split_store.ragged.paged.with_qk_norm` does.

    It has a name of its own, which a model calls in place of that op, and it
    takes only the operands its body reads. The built-in op also takes
    `page_stride`, `max_prompt_length` and `max_cache_length`, which live on
    the host, and a Dragonfly launch can't take a host pointer. So the caller must
    pass a packed paged pool, which is the only kind the Dragonfly KV cache makes.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        qkv: Some[Tensor],
        input_row_offsets: Some[Tensor],
        freqs_cis: Some[Tensor],
        q_gamma: Some[Tensor],
        k_gamma: Some[Tensor],
        kv_blocks: Some[Tensor],
        cache_lengths: Some[Tensor],
        kv_lookup_table: Some[Tensor],
        layer_idx: UInt32,
    ) -> LaunchConfig:
        """Returns a launch on every core; the body deals the (token, Q head)
        work-items over the cores, then their compute threads."""
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        interleaved: Bool,
        epsilon: Float32,
        k_eq_v: Bool,
    ](
        output: Some[Output & TileTensorable],
        qkv: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        freqs_cis: Some[Input & TileTensorable],
        q_gamma: Some[Input & TileTensorable],
        k_gamma: Some[Input & TileTensorable],
        kv_blocks: Some[MutableInput & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        layer_idx: UInt32,
    ):
        comptime assert (
            type_of(kv_blocks).dtype == .float16
        ), "rope_split_store.ragged.paged.with_qk_norm.declarative: fp16 cache"
        _rope_norm_split_store[
            interleaved=interleaved,
            epsilon=epsilon,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
            # Sizes an int8 cache's per-block scales; an fp16 cache has none.
            mx_block=32,
        ](
            output,
            qkv,
            input_row_offsets,
            freqs_cis,
            q_gamma,
            k_gamma,
            kv_blocks,
            cache_lengths,
            kv_lookup_table,
            # Unread for an fp16 cache.
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            layer_idx,
        )


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_qk_norm.mxint8.declarative",
    DRAGONFLY,
)
struct RopeSplitStoreWithQkNormMxint8DeclarativeOp:
    """RMS-normalizes each Q and K head by its gamma, applies RoPE, writes Q
    to `output`, and stores K and V into the paged int8 KV cache `kv_blocks`
    with their per-block MXINT8 scales in `kv_scales`, as
    `kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled` does.

    It takes only the operands its body reads, for the same reason as
    `RopeSplitStoreWithQkNormDeclarativeOp`. The scales share the values'
    page lookup table, as the host op's do.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        qkv: Some[Tensor],
        input_row_offsets: Some[Tensor],
        freqs_cis: Some[Tensor],
        q_gamma: Some[Tensor],
        k_gamma: Some[Tensor],
        kv_blocks: Some[Tensor],
        cache_lengths: Some[Tensor],
        kv_lookup_table: Some[Tensor],
        kv_scales: Some[Tensor],
        layer_idx: UInt32,
    ) -> LaunchConfig:
        """Returns a launch on every core; the body deals the (token, Q head)
        work-items over the cores, then their compute threads."""
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        interleaved: Bool,
        epsilon: Float32,
        k_eq_v: Bool,
    ](
        output: Some[Output & TileTensorable],
        qkv: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        freqs_cis: Some[Input & TileTensorable],
        q_gamma: Some[Input & TileTensorable],
        k_gamma: Some[Input & TileTensorable],
        kv_blocks: Some[MutableInput & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        kv_scales: Some[MutableInput & TileTensorable],
        layer_idx: UInt32,
    ):
        comptime assert (
            type_of(kv_blocks).dtype == .int8
            and type_of(kv_scales).dtype == .float16
            and type_of(kv_scales).rank == 6
        ), (
            "rope_split_store.ragged.paged.with_qk_norm.mxint8.declarative:"
            " int8 cache with fp16 scales"
        )
        # The frozen per-head, per-channel and per-token int8 stores quantize
        # differently from the per-block store this runs, so turning one on
        # must break the build rather than change the numerics.
        comptime assert (
            not _INT8_KV_PERHEAD
            and not _INT8_KV_PERCHAN
            and not _INT8_KV_PERTOKEN
        ), (
            "rope_split_store.ragged.paged.with_qk_norm.mxint8.declarative"
            " runs the per-block MXINT8 store only"
        )
        _rope_norm_split_store[
            interleaved=interleaved,
            epsilon=epsilon,
            k_eq_v=k_eq_v,
            cache_is_int8=True,
            mx_block=mxint8_block[
                type_of(kv_blocks).LayoutType.static_shape[5]
            ](),
        ](
            output,
            qkv,
            input_row_offsets,
            freqs_cis,
            q_gamma,
            k_gamma,
            kv_blocks,
            cache_lengths,
            kv_lookup_table,
            rebind[Pointer[Float16, MutUnsafeAnyOrigin]](
                kv_scales.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            layer_idx,
        )
