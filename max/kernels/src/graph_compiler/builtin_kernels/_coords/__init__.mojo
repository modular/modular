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

"""Coordinate helpers for the builtin kernel registrations."""

from layout.coord import Coord, DynamicCoord


@inline(.always)
def _unsafe_str_to_coord[
    str_slice: StaticString
]() -> DynamicCoord[.int64, len(str_slice.split("_"))]:
    """
    Convert a string of integers separated by "_" to a coordinate.

    Parameters:
        str_slice: The string of integers separated by "_".

    Returns:
        The coordinate.
    """
    comptime size = len(str_slice.split("_"))
    var coord = DynamicCoord[.int64, size]()

    comptime for i in range(size):
        comptime sub_string = str_slice.split("_")[i]
        comptime str_len = sub_string.byte_length()
        var result = 0

        comptime for pos in range(str_len):
            result = result * 10 + (Int(sub_string.as_bytes()[pos]) - ord("0"))
        coord[i] = rebind[coord.element_types[i]](Int64(result))

    return coord


@inline(.always)
def _dim_at(shape: Coord, axis: Int) -> Int:
    """Returns the dim of a flat `shape` at a runtime `axis`.

    A `Coord` takes only a compile-time index, so this compares `axis` with
    each position.

    Args:
        shape: The flat shape to read.
        axis: The index of the dim to read, in `[0, shape.rank)`.

    Returns:
        The dim at `axis`.
    """
    comptime assert shape.is_flat, "`shape` must be flat"
    var dim = 0
    comptime for i in range(shape.rank):
        if i == axis:
            dim = Int(shape[i])
    return dim


@inline(.always)
def _set_dim_at(mut shape: Coord, axis: Int, dim: Int):
    """Assigns `dim` to `shape` at a runtime `axis`, in place.

    `dim` converts to the dtype of the element at `axis`.

    Args:
        shape: The flat shape to update. Every element must be dynamic, since
            `axis` can name any of them.
        axis: The index of the dim to assign, in `[0, shape.rank)`.
        dim: The value to store.
    """
    comptime assert shape.is_flat, "`shape` must be flat"
    comptime for i in range(shape.rank):
        comptime ElemT = type_of(shape).element_types[i]
        comptime assert (
            not ElemT.is_static_value
        ), "every element of `shape` must be dynamic"
        if i == axis:
            shape[i] = rebind[ElemT](Scalar[ElemT.DTYPE](dim))
