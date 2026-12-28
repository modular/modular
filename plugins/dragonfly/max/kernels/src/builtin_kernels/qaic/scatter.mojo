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
"""Dragonfly `gather_scatter.scatter_nd.skip_oob_indices` for 1-D data.

The generic kernel copies input to output with a device-to-device copy, which
on dragonfly is a host round trip that waits for the device to go idle. Rank-1 data
with `[N, 1]` indices (the overlap scheduler's future-token scatter) instead
runs as one single-thread kernel that copies and scatters in stream order.
Other shapes use the generic kernel.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from ._device import DRAGONFLY
from max.gpu.host import DeviceContext
from nn.gather_scatter import ScatterOobIndexStrategy, scatter_nd_generator

from qaic_max import NPUExecutionConfiguration


def scatter_1d_skip_oob_kernel[
    dtype: DType, index_dtype: DType
](
    output: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    data: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    updates: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    indices: ImmPointer[Scalar[index_dtype], ImmUnsafeUntrackedOrigin],
    size: Int,
    num_updates: Int,
):
    """`output = data`, then `output[indices[j]] = updates[j]`, skipping indices
    outside `[-size, size)`. Runs on one thread, so later updates win.

    The inputs are immutable, so the overlap scheduler's deferred copy of
    `updates` (the previous step's tokens) to the host can run alongside it."""
    for i in range(size):
        output.unsafe_offset(i)[] = data.unsafe_offset(i)[]
    for j in range(num_updates):
        var idx = Int(indices.unsafe_offset(j)[])
        if idx < -size or idx >= size:
            continue
        if idx < 0:
            idx += size
        output.unsafe_offset(idx)[] = updates.unsafe_offset(j)[]


@extensibility.register("gather_scatter.scatter_nd.skip_oob_indices", DRAGONFLY)
struct ScatterNDSkipNegIndices:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        updates: Some[Input & Tensor],
        indices: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(updates), TileTensorable)
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime index_dtype = type_of(indices).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime if (
            type_of(output).rank == 1
            and type_of(indices).rank == 2
            and type_of(updates).rank == 1
        ):
            if Int(indices.shape()[1].value()) == 1:
                var size = Int(input.shape()[0].value())
                if size == 0:
                    return
                var num_updates = Int(updates.shape()[0].value())
                var output_ptr = (
                    output.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var input_ptr = (
                    input.to_tile_tensor[dtype]()
                    .unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                var updates_ptr = (
                    updates.to_tile_tensor[dtype]()
                    .unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                var indices_ptr = (
                    indices.to_tile_tensor()
                    .unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                comptime kernel = scatter_1d_skip_oob_kernel[dtype, index_dtype]
                var compiled = ctx.compile_function[kernel]()
                if num_updates > 0:
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(num_threads=1),
                        compiled,
                        output_ptr,
                        input_ptr,
                        updates_ptr,
                        indices_ptr,
                        size,
                        num_updates,
                    )
                else:
                    # A 0-element tensor's pointer is not a mapped buffer, and
                    # every pointer argument is mapped, so pass live ones.
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(num_threads=1),
                        compiled,
                        output_ptr,
                        input_ptr,
                        input_ptr,
                        input_ptr.unsafe_bitcast[Scalar[index_dtype]](),
                        size,
                        0,
                    )
                return
        scatter_nd_generator[
            oob_index_strategy=ScatterOobIndexStrategy.SKIP,
            _trace_description="scatter_nd.skip_oob_indices",
        ](
            input.to_tile_tensor[dtype](),
            indices.to_tile_tensor(),
            updates.to_tile_tensor[dtype](),
            output.to_tile_tensor(),
            context=ctx,
        )
