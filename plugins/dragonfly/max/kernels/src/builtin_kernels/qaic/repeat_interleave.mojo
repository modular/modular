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
"""Dragonfly `repeat_interleave` registration, for one repeat count.

The builtin compiles its per-element-repeats kernels for every device, and
those kernels use SIMT block attributes that dragonfly does not have. This
registration keeps only the path for a single repeat count, which needs no
device kernel of its own: it is one elementwise copy.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import Coord, ImmTileTensor, MutTileTensor, row_major
from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from nn.gather_scatter import normalize_neg_index
from nn.repeat_interleave import _collapse_dims_around_axis
from std.sys import align_of, simd_width_of

from ._device import DRAGONFLY
from .resize import _MAX_OUT_ELEMENTS, _is_row_major


def repeat_interleave_scalar[
    dtype: DType
](
    input: ImmTileTensor[dtype, ...],
    axis: Int,
    output: MutTileTensor[dtype, ...],
    ctx: DeviceContext,
) raises:
    """Fills `output` with each element of `input` repeated along `axis`.

    The repeat count is the ratio of the two axis sizes, so the device never
    reads a repeats buffer. Both tensors are viewed as `[outer, axis, inner]`,
    and output element `[o, j, i]` is input element `[o, j // count, i]`.

    Parameters:
        dtype: The element type of both tensors.

    Args:
        input: The tensor to repeat.
        axis: The axis to repeat along. It is not negative.
        output: The result. Its shape is the shape of `input` with the size of
            `axis` multiplied by the repeat count.
        ctx: The device context that runs the copy.

    Raises:
        Error: If the output shape is not the input shape with `axis` scaled by
            a whole number, if the output holds more elements than the device
            can index, or if a tensor is not row-major.
    """
    comptime assert input.flat_rank == output.flat_rank

    var input_shape = _collapse_dims_around_axis(
        input.layout.shape_coord(), axis
    )
    var output_shape = _collapse_dims_around_axis(
        output.layout.shape_coord(), axis
    )
    if output_shape[0] != input_shape[0] or output_shape[2] != input_shape[2]:
        raise Error(
            "repeat_interleave: input and output differ outside the axis"
        )

    if output.num_elements() == 0:
        return
    if output.num_elements() > _MAX_OUT_ELEMENTS:
        raise Error(
            t"repeat_interleave: the output must hold at most"
            t" {_MAX_OUT_ELEMENTS} elements"
        )

    var in_axis = input_shape[1]
    var out_axis = output_shape[1]
    if in_axis == 0 or out_axis % in_axis != 0:
        raise Error(
            t"repeat_interleave: output axis size ({out_axis}) must be a"
            t" multiple of the input axis size ({in_axis})"
        )
    var repeat_count = out_axis // in_axis

    if not (_is_row_major(input) and _is_row_major(output)):
        raise Error("repeat_interleave: only row-major tensors are supported")
    var collapsed_input = input.reshape(row_major(Coord(input_shape)))
    var collapsed_output = output.reshape(row_major(Coord(output_shape)))

    # A full-width call covers elements of one row of the last dimension, and
    # the axis is never that dimension, so one source index serves the call.
    @inline(.always)
    def copy_repeated[width: Int, alignment: Int = 1](idx: Coord) {var}:
        var input_index = Coord(
            Int(idx[0]), Int(idx[1]) // repeat_count, Int(idx[2])
        )
        collapsed_output.store[alignment=align_of[dtype]()](
            idx,
            collapsed_input.load[width=width, alignment=align_of[dtype]()](
                input_index
            ),
        )

    elementwise[simd_width_of[dtype, target=default_qaic_accelerator()]()](
        copy_repeated, collapsed_output.layout.shape_coord(), ctx
    )


@extensibility.register("repeat_interleave", DRAGONFLY)
struct RepeatInterleaveOp:
    """Registers `repeat_interleave` for dragonfly devices.

    It runs one repeat count for the whole axis. A repeat count for each
    element raises, as no dragonfly graph uses one.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        repeats: Some[Input & Tensor],
        axis: Scalar,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(repeats), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime assert type_of(repeats).rank == 1
        comptime assert (
            axis.dtype.is_integral()
        ), "axis value must be integer type"

        if repeats.to_tile_tensor().dim[0]() != 1:
            raise Error(
                "repeat_interleave: dragonfly supports one repeat count, not"
                " one for each element"
            )

        repeat_interleave_scalar(
            input.to_tile_tensor[dtype](),
            Int(normalize_neg_index(axis, type_of(input).rank)),
            output.to_tile_tensor(),
            ctx,
        )
