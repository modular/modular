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
"""Exercise 3: `gelu_tanh(x + bias)` as dragonfly custom ops.

`dragonfly_bias_gelu_naive` is complete: one thread on one NSP, one element at a
time. Your job is `dragonfly_bias_gelu`, the same math spread over every NSP and
vector thread and vectorized to the full vector width. Instructions:
../ex3_custom_op.md.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu.host import DeviceContext, Dim
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.target import hvx_mask, npu_work_range
from qaic_max.target import NPU_NUM_CORES
from std.math import tanh
from std.sys import simd_width_of

comptime DRAGONFLY = extensibility.ACCELERATOR & extensibility.api("qaic")
"""Holds for dragonfly devices."""


comptime _SQRT_2_OVER_PI = 0.7978845608028654
comptime _GELU_COEFF = 0.044715


@inline(.always)
def gelu_tanh[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """GELU with the tanh approximation, evaluated in `dtype`."""
    comptime assert dtype.is_floating_point(), "gelu_tanh: float dtypes only"
    comptime V = SIMD[dtype, width]
    var inner = V(_SQRT_2_OVER_PI) * (x + V(_GELU_COEFF) * (x * x * x))
    return V(0.5) * x * (V(1.0) + tanh(inner))


# ===-----------------------------------------------------------------------===#
# Naive version (complete)
# ===-----------------------------------------------------------------------===#


def bias_gelu_naive_kernel[
    dtype: DType
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    x: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: Int,
    cols: Int,
):
    for r in range(rows):
        for c in range(cols):
            var i = r * cols + c
            # A scalar `tanh` misses the dragonfly vector override and takes the
            # generic path, which needs fp32 to stay accurate.
            var v = x.unsafe_offset(i)[] + bias.unsafe_offset(c)[]
            output.unsafe_offset(i)[] = gelu_tanh(v.cast[.float32]()).cast[
                dtype
            ]()


@extensibility.register("dragonfly_bias_gelu_naive", DRAGONFLY)
struct BiasGeluNaive:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(x).dtype == dtype
        comptime assert type_of(bias).dtype == dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(bias).rank == 1
        # dragonfly devices report the "gpu" target.
        comptime if ctx.target.is_accelerator():
            var output_ptr = (
                output.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var x_ptr = (
                x.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var bias_ptr = (
                bias.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            ctx.enqueue_function[bias_gelu_naive_kernel[dtype]](
                output_ptr,
                x_ptr,
                bias_ptr,
                Int(output.shape()[0].value()),
                Int(output.shape()[1].value()),
                grid_dim=Dim(1),  # one NSP
                block_dim=Dim(0x1),  # thread mask: thread 0 only
            )
        else:
            raise Error(
                "dragonfly_bias_gelu_naive: dragonfly only, got ",
                ctx.target.device_kind_label(),
            )


# ===-----------------------------------------------------------------------===#
# Parallel, vectorized version (your turn)
# ===-----------------------------------------------------------------------===#


def bias_gelu_kernel[
    dtype: DType
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    x: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: Int,
    cols: Int,
):
    # TODO(ex3.2): Loop over this worker's share of rows, handing each row to
    # an `@inline(.never)` helper that processes it in vector-width chunks.
    # `cols` is a multiple of the vector width (`execute` checks).
    pass


@extensibility.register("dragonfly_bias_gelu", DRAGONFLY)
struct BiasGelu:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(x).dtype == dtype
        comptime assert type_of(bias).dtype == dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(bias).rank == 1
        comptime if ctx.target.is_accelerator():
            # TODO(ex3.3): Reject a `cols` that isn't a multiple of the vector
            # width, then launch `bias_gelu_kernel` on every NSP with the
            # vector threads.
            raise Error("ex3: dragonfly_bias_gelu is not implemented yet")
        else:
            raise Error(
                "dragonfly_bias_gelu: dragonfly only, got ",
                ctx.target.device_kind_label(),
            )
