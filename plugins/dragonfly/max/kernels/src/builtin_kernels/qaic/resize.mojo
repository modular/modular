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
"""Nearest-neighbor resize at whole scale factors: `mo.resize.nearest`.

With the asymmetric transform and floor rounding, an output dimension that is
`scale` times the input's reads input index `out_index // scale`, so the resize
is a copy that repeats each element `scale` times along each dimension.

`mo.resize.nearest` also carries a `size` operand, which lives on the host. The
output's shape already holds it, so the buffer is accepted to match the op
signature and otherwise unused. A Dragonfly launch can't take a host pointer, which
is why the op launches its own kernel rather than joining a graph blob.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from layout.coord import Coord, DynamicCoord
from max.gpu.host import DeviceContext, Dim
from qaic_max._qaic_target_info import default_qaic_accelerator
from nn.resize import CoordinateTransformationMode, RoundMode
from qaic_max.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
    NPU_ALL_THREADS,
)
from std.builtin.simd_length import SIMDLength
from std.collections import Array
from std.sys import align_of, simd_width_of
from std.utils import StaticTuple

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES


# The largest scale of the last dimension that moves whole vectors. Each scale
# up to it compiles its own loop, of that many shuffles and stores.
comptime _MAX_VECTOR_SCALE = 4

# The first output dimension size the kernel rejects. From this size on, the
# stock kernel maps coordinates in Float32, which reads other indices than
# whole-number division does.
comptime _MAX_OUT_DIM = 1 << 24

# The most output elements the kernel takes. The device's `Int` is 32 bits
# wide, and the margin keeps the last step of the row loop inside it.
comptime _MAX_OUT_ELEMENTS = (1 << 31) - (1 << 16)


def _repeat_mask[width: Int, scale: Int](part: Int) -> Array[SIMDLength, width]:
    """Returns the shuffle mask of output vector `part`, of the `scale` that
    one input vector repeats into.

    Output element `m` is input element `m // scale`, and output vector
    `part` holds elements `part * width` onward.
    """
    var mask = Array[SIMDLength, width](fill=0)
    for j in range(width):
        mask[j] = (part * width + j) // scale
    return mask^


def _is_row_major(tile: ImmTileTensor[...]) -> Bool:
    """Returns whether the elements of `tile` lie in row-major order with no
    gaps, which is the order the kernel reads and writes them in."""
    var stride = 1
    comptime for i in reversed(range(tile.rank)):
        var dim = Int(tile.dim(i))
        # One step along a dimension of size 1 never happens.
        if dim > 1 and Int(tile.dynamic_stride(i)) != stride:
            return False
        stride *= dim
    return True


def resize_nearest_check_shapes(out_shape: Coord, in_shape: Coord) raises:
    """Checks that the kernel can resize a tensor of `in_shape` to `out_shape`.

    Args:
        out_shape: The output's shape, with no dimension of size 0.
        in_shape: The input's shape, of the output's rank.

    Raises:
        If an output dimension is not a whole multiple of the input's or is
        too large for the stock kernel's whole-number path, or if the output
        holds more elements than the device can index.
    """
    comptime rank = type_of(out_shape).rank
    var num_elements = 1
    comptime for i in range(rank):
        var out_dim = Int(out_shape[i].value())
        var in_dim = Int(in_shape[i].value())
        if in_dim == 0 or out_dim % in_dim != 0:
            raise Error(
                t"mo.resize.nearest on Dragonfly: output dimension {i}"
                t" ({out_dim}) must be a whole multiple of the input's"
                t" ({in_dim})"
            )
        if out_dim >= _MAX_OUT_DIM:
            raise Error(
                t"mo.resize.nearest on Dragonfly: output dimension {i}"
                t" ({out_dim}) must be below {_MAX_OUT_DIM}"
            )
        num_elements *= out_dim
        if num_elements > _MAX_OUT_ELEMENTS:
            raise Error(
                t"mo.resize.nearest on Dragonfly: the output must hold at most"
                t" {_MAX_OUT_ELEMENTS} elements"
            )


@inline(.always)
def _num_rows(shape: Coord) -> Int:
    """Returns how many rows a tensor of `shape` has: the product of every
    dimension but the last."""
    var num_rows = 1
    comptime for i in range(type_of(shape).rank - 1):
        num_rows *= Int(shape[i].value())
    return num_rows


@inline(.always)
def _repeat_row[
    dtype: DType
](
    output: MutTileTensor[dtype, ...],
    var out_coord: Coord,
    input: ImmTileTensor[dtype, ...],
    var in_coord: Coord,
    length: Int,
    scale: Int,
):
    """Writes each of the `length` elements of an input row to an output row
    `scale` times in a row.

    A scale up to `_MAX_VECTOR_SCALE` moves whole vectors, and a larger
    scale, like the tail of a row that is not whole vectors, moves one element
    at a time.

    Args:
        output: The resized tensor.
        out_coord: The output row; its last index is not read.
        input: The tensor to resize.
        in_coord: The input row; its last index is not read.
        length: The number of elements in the input row.
        scale: The number of times each element repeats.
    """
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    # A row starts at any element, so no access is aligned to a vector.
    comptime alignment = align_of[dtype]()
    comptime last = type_of(out_coord).rank - 1
    var i = 0
    comptime for vector_scale in range(1, _MAX_VECTOR_SCALE + 1):
        if scale == vector_scale:
            while i + width <= length:
                in_coord.replace_dynamic[last](Scalar[.int](i))
                var values = input.load[width=width, alignment=alignment](
                    in_coord
                )
                comptime for part in range(vector_scale):
                    comptime mask = _repeat_mask[width, vector_scale](part)
                    out_coord.replace_dynamic[last](
                        Scalar[.int](vector_scale * i + part * width)
                    )
                    output.store[width=width, alignment=alignment](
                        out_coord, values.shuffle[mask]()
                    )
                i += width
    while i < length:
        in_coord.replace_dynamic[last](Scalar[.int](i))
        var value = input.load[width=1, alignment=alignment](in_coord)
        for repeat in range(scale):
            out_coord.replace_dynamic[last](Scalar[.int](i * scale + repeat))
            output.store[width=1, alignment=alignment](out_coord, value)
        i += 1


@__llvm_metadata(`llvm.hexagon_hvx`)
def resize_nearest_rows[
    dtype: DType
](
    output: MutPointer[Scalar[dtype], _],
    input: ImmPointer[Scalar[dtype], _],
    out_shape: Coord,
    in_shape: Coord,
    num_cores: Int,
):
    """Fills `output` by repeating the elements of `input` along each
    dimension.

    Along a dimension, output index `o` reads input index `o // scale`, where
    `scale` is that dimension's output size divided by its input size. A scale
    of 2 therefore repeats each element twice along that dimension, and a
    scale of 1 leaves the dimension as it is.

    A row is a run along the last dimension. Output row `r` goes to core
    `r % cores` and, on that core, to HVX thread `(r // cores) % threads`, so
    consecutive rows go to different cores. `cores` is `num_cores`, or the
    device's core count if that is smaller. The DMA thread copies nothing. A
    thread copies its row straight from DDR to DDR with no staging in VTCM.

    Every output dimension must be a whole multiple of the input's.

    Parameters:
        dtype: The element type.

    Args:
        output: The resized tensor, row major.
        input: The tensor to resize, row major.
        out_shape: The output's shape.
        in_shape: The input's shape, of the output's rank.
        num_cores: The number of cores the launch asks for.
    """
    comptime rank = type_of(out_shape).rank
    comptime assert (
        type_of(in_shape).rank == rank
    ), "resize: the input and the output must have the same rank"
    comptime assert rank >= 1, "resize: a scalar has no rows"
    comptime last = rank - 1
    comptime num_threads = num_hvx_threads()
    var thread_id = npu_thread_idx()
    if thread_id >= num_threads:
        return

    var num_rows = _num_rows(out_shape)
    var scales = StaticTuple[Int, rank](fill=1)
    comptime for i in range(rank):
        scales[i] = Int(out_shape[i].value()) // Int(in_shape[i].value())
    var in_length = Int(in_shape[last].value())
    var out_length = Int(out_shape[last].value())
    var out_tile = TileTensor(output, row_major(out_shape))
    var in_tile = TileTensor(input, row_major(in_shape))
    var in_coord = DynamicCoord[.int, rank]()

    # The runtime runs fewer cores than the launch asks for on a device that
    # has fewer, so deal only over the ones that run.
    var cores = min(num_cores, npu_num_cores())
    for row in range(
        npu_core_idx() + cores * thread_id, num_rows, cores * num_threads
    ):
        var out_coord = out_tile.layout.idx2crd[out_dtype=.int](
            row * out_length
        )
        comptime for i in range(last):
            in_coord.replace_dynamic[i](
                Scalar[.int](Int(out_coord[i].value()) // scales[i])
            )
        _repeat_row(
            out_tile, out_coord, in_tile, in_coord, in_length, scales[last]
        )


def resize_nearest_kernel[
    dtype: DType, rank: Int
](
    output: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    input: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    out_shape: DynamicCoord[.int, rank],
    in_shape: DynamicCoord[.int, rank],
    num_cores: Int,
):
    """Runs `resize_nearest_rows` as a kernel entry, which must not carry the
    HVX mark itself."""
    resize_nearest_rows(output, input, out_shape, in_shape, num_cores)


@extensibility.register("mo.resize.nearest", DRAGONFLY)
struct ResizeNearest:
    """Registers the `mo.resize.nearest` subset Dragonfly supports: the asymmetric
    transform with floor rounding, at whole scale factors."""

    @staticmethod
    def execute[
        coordinate_transform_mode: Int,
        round_mode: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        size: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert (
            type_of(input).dtype == dtype
        ), "mo.resize.nearest on Dragonfly: dtype mismatch"
        comptime assert (
            type_of(input).rank == rank
        ), "mo.resize.nearest on Dragonfly: rank mismatch"
        comptime assert (
            type_of(size).rank == 1
        ), "mo.resize.nearest on Dragonfly: size must be rank 1"
        comptime assert (
            CoordinateTransformationMode(coordinate_transform_mode)
            == .Asymmetric
            and RoundMode(round_mode) == .Floor
        ), (
            "mo.resize.nearest on Dragonfly: only the asymmetric transform with"
            " floor rounding is supported"
        )

        var size_length = Int(size.shape()[0].value())
        if size_length != rank:
            raise Error(
                t"mo.resize.nearest on Dragonfly: size must hold one value per"
                t" dimension ({rank}), got {size_length}"
            )

        var out_tile = output.to_tile_tensor[dtype]()
        var in_tile = input.to_tile_tensor[dtype]()
        var out_shape = DynamicCoord[.int, rank]()
        var in_shape = DynamicCoord[.int, rank]()
        comptime for i in range(rank):
            var out_dim = Int(out_tile.dim(i))
            # An empty output has nothing to copy, and an empty input leaves no
            # scale to check.
            if out_dim == 0:
                return
            out_shape.replace_dynamic[i](Scalar[.int](out_dim))
            in_shape.replace_dynamic[i](Scalar[.int](Int(in_tile.dim(i))))
        resize_nearest_check_shapes(out_shape, in_shape)

        if not (_is_row_major(out_tile) and _is_row_major(in_tile)):
            raise Error(
                "mo.resize.nearest on Dragonfly: only row-major tensors are"
                " supported"
            )

        var num_cores = min(DRAGONFLY_NUM_CORES, _num_rows(out_shape))
        comptime kernel = resize_nearest_kernel[dtype, rank]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            compiled,
            out_tile.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            in_tile.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            out_shape,
            in_shape,
            num_cores,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
