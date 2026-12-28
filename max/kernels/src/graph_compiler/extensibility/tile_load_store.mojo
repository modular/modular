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
"""SIMD loads and stores on a `TileTensor` that generated code calls."""

from std.sys import align_of
from std.sys.info import is_gpu
from std.sys.intrinsics import strided_load, strided_store

from layout import Coord, TileTensor


@inline(.always)
def _gcd_pow2[a: Int, b: Int]() -> Int:
    # alignments should always be powers of 2
    comptime assert (
        a.is_power_of_two() and b.is_power_of_two()
    ), "a and b must be powers of 2"
    return min(a, b)


def _strided_lanes_mask[width: Int, stride: Int]() -> Array[SIMDLength, width]:
    return {fill_with = lambda i: i * stride}


@doc_hidden
@inline(.always)
def simd_load_from_tile[
    dtype: DType,
    //,
    alignment: Int,
    simd_width: Int,
    element_alignment: Int = 1,
](tile: TileTensor[dtype, ...], indices: Coord) -> SIMD[dtype, simd_width]:
    """Loads a SIMD vector from a tile at `indices`.

    Graph compiler generated code calls this for every elementwise load. The
    loads are invariant, as generated code never reads a tensor it writes in
    the same loop.

    Parameters:
        dtype: The data type of the tile's elements.
        alignment: The static alignment of the tile's storage, in bytes.
        simd_width: The SIMD width of the load.
        element_alignment: The alignment of the loaded elements, in elements.

    Args:
        tile: The tile to load from.
        indices: The coordinates of the first element to load.

    Returns:
        A SIMD vector with the loaded values.
    """
    comptime rank = type_of(tile).LayoutType.rank
    comptime assert indices.rank == rank
    comptime _last_stride = type_of(tile).LayoutType._stride_types[rank - 1]

    # Load alignment cannot exceed the data type's alignment.
    comptime max_alignment = _gcd_pow2[
        alignment, element_alignment * align_of[dtype]()
    ]()
    comptime invariant = True

    var ptr = tile.unsafe_ptr()
    var flat_index = Int(tile.layout(indices))

    @inline(.always)
    def load_stride1() {imm} -> SIMD[dtype, simd_width]:
        comptime if dtype == .bool:
            # Pass the known alignment: a 1-byte load at the default
            # alignment of 1 takes the NVIDIA lane-by-lane fallback in
            # `unsafe_load`, a runtime-indexed insert that goes through local
            # memory for every lane.
            var v = ptr.unsafe_bitcast[UInt8]().unsafe_load[
                width=simd_width,
                alignment=max_alignment,
                invariant=invariant,
            ](flat_index)
            return v.cast[dtype]()
        else:
            return ptr.unsafe_load[
                width=simd_width, alignment=max_alignment, invariant=invariant
            ](flat_index)

    @inline(.always)
    def load_strided(stride: Int) {imm} -> SIMD[dtype, simd_width]:
        comptime if dtype == .bool:
            var v = strided_load[simd_width, invariant=invariant](
                ptr.unsafe_bitcast[UInt8]().unsafe_offset(flat_index), stride
            )
            return v.cast[dtype]()
        else:
            return strided_load[simd_width, invariant=invariant](
                ptr.unsafe_offset(flat_index), stride
            )

    comptime if not _last_stride.is_static_value:
        var stride = Int(tile.layout.stride[rank - 1]())
        match stride:
            case 0:
                return ptr.unsafe_load[invariant=invariant](flat_index)
            case 1:
                return load_stride1()
            case _:
                return load_strided(stride)
    else:
        comptime match _last_stride.static_value:
            case 0:
                return ptr.unsafe_load[invariant=invariant](flat_index)
            case 1:
                return load_stride1()
            case _:
                comptime stride = _last_stride.static_value
                # `strided_load` lowers to a gather on CPU, which is slow for
                # the small strides that permute views produce (e.g. NHWC ->
                # NCHW has an innermost stride of C). Load one contiguous
                # window covering all lanes and shuffle the lanes out instead.
                # Gated to CPU: the GPU path is unmeasured.
                comptime if (
                    not is_gpu()
                    and dtype != .bool
                    and simd_width > 1
                    and stride > 1
                    and stride <= 8
                ):
                    # Round the stride up to a power of two to keep the window
                    # width a power of two. Lane `i` sits at `i * stride`, so
                    # the last lane stays inside the window.
                    comptime window_stride = (
                        2 if stride <= 2 else (4 if stride <= 4 else 8)
                    )
                    comptime window = window_stride * simd_width

                    # Highest offset the view addresses. Negative strides
                    # contribute 0, as their maximum is at index 0. Every
                    # offset between `flat_index` and `last` is inside the
                    # underlying buffer, so a window ending at or before
                    # `last` cannot read out of bounds.
                    var last = 0
                    comptime for d in range(rank):
                        last += max(
                            0,
                            (Int(tile.layout.shape[d]()) - 1)
                            * Int(tile.layout.stride[d]()),
                        )

                    if flat_index + window - 1 <= last:
                        # The lanes between the strided ones are loaded and
                        # discarded, which is harmless since this is a read.
                        var v = ptr.unsafe_load[
                            width=window, invariant=invariant
                        ](flat_index)
                        comptime mask = _strided_lanes_mask[
                            simd_width, stride
                        ]()
                        return v._shuffle_list[simd_width, mask](v)
                return load_strided(stride)


@doc_hidden
@inline(.always)
def simd_store_into_tile[
    dtype: DType,
    simd_width: SIMDLength,
    //,
    alignment: Int,
    element_alignment: Int = 1,
](
    tile: TileTensor[mut=True, dtype, ...],
    indices: Coord,
    value: SIMD[dtype, simd_width],
):
    """Stores a SIMD vector into a tile at `indices`.

    Graph compiler generated code calls this for every elementwise store.

    Parameters:
        dtype: The data type of the tile's elements.
        simd_width: The SIMD width of the store.
        alignment: The static alignment of the tile's storage, in bytes.
        element_alignment: The alignment of the stored elements, in elements.

    Args:
        tile: The tile to store into.
        indices: The coordinates of the first element to store.
        value: The value to store.
    """
    comptime rank = type_of(tile).LayoutType.rank
    comptime assert indices.rank == rank
    comptime _last_stride = type_of(tile).LayoutType._stride_types[rank - 1]

    # Store alignment cannot exceed the data type's alignment.
    comptime max_alignment = _gcd_pow2[
        alignment, element_alignment * align_of[dtype]()
    ]()

    var ptr = tile.unsafe_ptr()
    var flat_index = Int(tile.layout(indices))

    @inline(.always)
    def store_stride1() {imm}:
        comptime if dtype == .bool:
            ptr.unsafe_bitcast[UInt8]().unsafe_store[alignment=max_alignment](
                flat_index, value.cast[.uint8]()
            )
        else:
            ptr.unsafe_store[alignment=max_alignment](flat_index, value)

    @inline(.always)
    def store_strided(stride: Int) {imm}:
        comptime if dtype == .bool:
            strided_store(
                value.cast[.uint8](),
                ptr.unsafe_bitcast[UInt8]().unsafe_offset(flat_index),
                stride,
            )
        else:
            strided_store(value, ptr.unsafe_offset(flat_index), stride)

    comptime if not _last_stride.is_static_value:
        var stride = Int(tile.layout.stride[rank - 1]())
        match stride:
            case 0:
                ptr.unsafe_store[alignment=max_alignment](0, value)
            case 1:
                store_stride1()
            case _:
                store_strided(stride)
    else:
        comptime match _last_stride.static_value:
            case 0:
                ptr.unsafe_store[alignment=max_alignment](0, value)
            case 1:
                store_stride1()
            case _:
                store_strided(_last_stride.static_value)
