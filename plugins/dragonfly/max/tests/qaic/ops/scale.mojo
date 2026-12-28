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
"""Scale-by-two custom ops for testing the graph API on QAIC hardware."""

import extensibility
from max.gpu.host import DeviceContext, Dim
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

comptime DRAGONFLY = extensibility.ACCELERATOR & extensibility.api("qaic")
"""Holds for dragonfly devices."""


def _scale_by_two_npu[
    dtype: DType
](
    output_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    n: Int32,
):
    """Scales each element by two: output[i] = input[i] * 2."""
    for i in range(Int(n)):
        output_ptr.unsafe_offset(i)[] = input_ptr.unsafe_offset(i)[] * 2


@extensibility.register("qaic_scale_by_two", DRAGONFLY)
struct ScaleByTwo:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).dtype == dtype
        comptime assert type_of(output).rank == 1
        comptime assert type_of(input).rank == 1
        var n = Int(output.shape()[0].value())
        comptime if ctx.target.is_cpu():
            raise Error("qaic_scale_by_two: unexpected CPU target")
        elif ctx.target.is_accelerator():
            ctx.enqueue_function[_scale_by_two_npu[dtype]](
                output.to_tile_tensor[dtype]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeAnyOrigin](),
                input.to_tile_tensor[dtype]()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeAnyOrigin](),
                Int32(n),
                grid_dim=Dim(1),
                block_dim=Dim(0x01),
            )
        else:
            raise Error("Unsupported target: ", ctx.target.device_kind_label())


@extensibility.register("qaic_scale_by_two_in_place", DRAGONFLY)
struct ScaleByTwoInPlace:
    """Doubles a buffer in place.

    Every launch names the same buffer, so the runtime's record-once cache
    replays one recording instead of recording each launch afresh.
    """

    @staticmethod
    def execute(buf: Some[MutableInput & Tensor], ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(buf), TileTensorable)
        comptime dtype = type_of(buf).dtype
        comptime assert type_of(buf).rank == 1
        comptime if ctx.target.is_accelerator():
            var buf_ptr = (
                buf.to_tile_tensor[dtype]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeAnyOrigin]()
            )
            ctx.enqueue_function[_scale_by_two_npu[dtype]](
                buf_ptr,
                buf_ptr,
                Int32(Int(buf.shape()[0].value())),
                grid_dim=Dim(1),
                block_dim=Dim(0x01),
            )
        else:
            raise Error("Unsupported target: ", ctx.target.device_kind_label())
