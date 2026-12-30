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
"""`StaticTensorSpec` and the layout helpers generated code uses to build
`TileTensor` layouts."""

from std.memory import AddressSpace
from std.utils import IndexList

from layout import Coord, CoordLike
from layout.coord import ComptimeInt
from layout.layout import Layout, TensorLayout, _RowMajor


comptime _RowMajorTileLayout[
    shape_types: TypeList[Trait=CoordLike, ...]
] = Layout[
    shape_types=shape_types,
    stride_types=_RowMajor[*shape_types],
]
"""A Layout with row-major strides derived from the given shape types."""

comptime _IndexListToCoordLikeTabulator[
    list: IndexList,
    idx: Int,
]: CoordLike = ComptimeInt[list[idx]] if list[idx] >= 0 else Int

"""Maps a single IndexList element to a CoordLike type.
Negative values (-1 = dynamic) become Scalar, others become ComptimeInt."""


comptime _IndexListToCoordLike[list: IndexList] = TypeList.Tabulate[
    list.size, _IndexListToCoordLikeTabulator[list, _]
]()
"""Converts a compile-time IndexList to a variadic of CoordLike types.
Negative values become Scalar, non-negative become ComptimeInt."""


comptime _RowMajorCoordTileLayout[
    shape: Coord,
] = _RowMajorTileLayout[shape.Ts]
"""A Layout with row-major strides derived from a Coord shape."""


comptime _CoordShapeIndexListStridesToTileLayout[
    shape: Coord, strides: IndexList
] = Layout[
    shape_types=shape.Ts,
    stride_types=_IndexListToCoordLike[strides],
]
"""Convert a Coord shape and IndexList strides to a Layout."""


@inline(.always)
def _index_list_to_static_coord[
    element_types: TypeList[Trait=CoordLike, ...],
](values: IndexList) -> Coord[*element_types]:
    """Builds a `Coord` of the given element types from a runtime `IndexList`.

    Static elements keep their compile-time values (from the default-constructed
    `Coord`), while dynamic elements are filled from `values`. This preserves
    the static-vs-dynamic structure encoded in `element_types`.

    Parameters:
        element_types: The `CoordLike` element types of the resulting `Coord`.

    Args:
        values: The runtime values used to fill the dynamic elements.

    Returns:
        A `Coord` with the given element types.
    """
    comptime assert values.size == element_types.length, "rank mismatch"
    var result = Coord[*element_types]()

    comptime for i in range(element_types.length):
        comptime if not result.Ts[i].is_static_value:
            result[i] = rebind[result.Ts[i]](
                Scalar[result.Ts[i].DTYPE](values[i])
            )

    return result


struct StaticTensorSpec[dtype: DType, rank: Int, static_layout: TensorLayout](
    ImplicitlyCopyable
):
    """Carries the compile-time layout and the runtime storage metadata of a
    tensor in generated code.

    Parameters:
        dtype: The element data type.
        rank: The tensor rank.
        static_layout: The layout type of the tensor.
    """

    var alignment: Int
    """The static alignment of the tensor's storage, in bytes."""
    var address_space: AddressSpace
    """The address space of the tensor's storage."""

    def __init__(out self, alignment: Int, address_space: AddressSpace):
        """Creates a spec.

        Args:
            alignment: The static alignment of the storage, in bytes.
            address_space: The address space of the storage.
        """
        comptime assert Self.rank == Self.static_layout.rank, "rank mismatch"
        self.alignment = alignment
        self.address_space = address_space
