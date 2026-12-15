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
"""Gather along one axis, the device body of `mo.gather`."""

from extensibility import Loadable, Storable, Tensor
from layout.coord import Coord, DynamicCoord
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from std.sys import simd_width_of


@inline(.always)
def _copy[
    width: Int
](
    output: Some[Storable],
    out_coord: Coord,
    input: Some[Loadable],
    in_coord: Coord,
):
    output.store[width](
        out_coord,
        rebind[SIMD[type_of(output).dtype, width]](input.load[width](in_coord)),
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def gather_slices[
    axis: Int
](
    output: Some[Storable & Tensor],
    input: Some[Loadable & Tensor],
    indices: Some[Loadable & Tensor],
    num_cores: Int,
):
    """Copies `input[o..., indices[j...], i...]` to `output[o..., j..., i...]`,
    where `o` runs over the dimensions before `axis` and `i` over those after
    it.

    A negative index counts from the end of the axis. Each `(o, j)` is one
    slice, and the slices are dealt over the cores that run, the first
    `num_cores` or every core the device has if that is fewer, before their
    HVX threads; the DMA thread copies none. A thread copies its slice a vector
    at a time along the input's last dimension, straight from DDR to DDR with
    no staging in VTCM. Every element goes through the operands' own `load` and
    `store`, so whatever the graph compiler fused into an operand runs inside
    the copy.

    Parameters:
        axis: The axis of `input` that `indices` index.

    Args:
        output: The gathered slices.
        input: The tensor to gather from.
        indices: The indices into the gathered axis.
        num_cores: The number of cores the launch asks for.
    """
    comptime dtype = type_of(output).dtype
    comptime index_dtype = type_of(indices).dtype
    comptime in_rank = type_of(input).rank
    comptime indices_rank = type_of(indices).rank
    comptime last = in_rank - 1
    # Input dimension `i` after `axis` is output dimension `i + shift`.
    comptime shift = indices_rank - 1
    comptime assert type_of(input).dtype == dtype, "gather: dtype mismatch"
    comptime assert (
        index_dtype.is_integral()
    ), "gather: indices must be integers"
    comptime assert axis >= 0 and axis < in_rank, "gather: axis out of range"
    comptime assert (
        type_of(output).rank == in_rank + shift
    ), "gather: the output's rank must be the input's plus the indices' less 1"
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime num_threads = num_hvx_threads()
    var thread_id = Int(npu_thread_idx())
    if thread_id >= num_threads:
        return

    var in_shape = input.shape()
    var indices_shape = indices.shape()
    var axis_size = Int(in_shape[axis].value())
    var outer = 1
    comptime for i in range(axis):
        outer *= Int(in_shape[i].value())
    var num_indices = Int(indices_shape.product())
    # A slice is `rows` runs of `row_len` along the input's last dimension; one
    # element when `axis` is that dimension.
    var rows = 1
    comptime for i in range(axis + 1, last):
        rows *= Int(in_shape[i].value())
    var row_len = 1
    comptime if axis < last:
        row_len = Int(in_shape[last].value())

    var in_coord = DynamicCoord[.int, in_rank]()
    var out_coord = DynamicCoord[.int, type_of(output).rank]()
    var indices_coord = DynamicCoord[.int, indices_rank]()

    # The runtime runs fewer cores than the launch asks for on a device that
    # has fewer, so deal only over the ones that run.
    var cores = min(num_cores, npu_num_cores())
    for slice in range(
        Int(npu_core_idx()) + cores * thread_id,
        outer * num_indices,
        cores * num_threads,
    ):
        var o, j = divmod(slice, num_indices)
        comptime for k in range(axis):
            comptime i = axis - 1 - k
            var dim = Int(in_shape[i].value())
            in_coord.replace_dynamic[i](Scalar[.int](o % dim))
            out_coord.replace_dynamic[i](Scalar[.int](o % dim))
            o //= dim
        comptime for k in range(indices_rank):
            comptime i = indices_rank - 1 - k
            var dim = Int(indices_shape[i].value())
            indices_coord.replace_dynamic[i](Scalar[.int](j % dim))
            out_coord.replace_dynamic[axis + i](Scalar[.int](j % dim))
            j //= dim

        # Normalized and checked as Int64: `Int` is 32 bits on the device, so a
        # uint32 or int64 index narrowed first could wrap into range.
        var index = indices.load[1](indices_coord).cast[.int64]()
        comptime if index_dtype.is_signed():
            if index < 0:
                index += Int64(axis_size)
        # "safe" keeps the check in a default build: past the bounds, the copy
        # would read outside `input` with no error.
        debug_assert[assert_mode="safe"](
            index >= 0 and index < Int64(axis_size),
            "gather: index out of bounds",
        )
        in_coord.replace_dynamic[axis](Scalar[.int](Int(index)))

        for r in range(rows):
            var rest = r
            comptime for k in range(last - axis - 1):
                comptime i = last - 1 - k
                var dim = Int(in_shape[i].value())
                in_coord.replace_dynamic[i](Scalar[.int](rest % dim))
                out_coord.replace_dynamic[i + shift](Scalar[.int](rest % dim))
                rest //= dim
            comptime if axis == last:
                _copy[1](output, out_coord, input, in_coord)
            else:
                var d = 0
                while d < row_len:
                    in_coord.replace_dynamic[last](Scalar[.int](d))
                    out_coord.replace_dynamic[last + shift](Scalar[.int](d))
                    if d + width <= row_len:
                        _copy[width](output, out_coord, input, in_coord)
                        d += width
                    else:
                        _copy[1](output, out_coord, input, in_coord)
                        d += 1
