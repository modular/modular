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
"""Provides a mixed compile-time/runtime layout system for tensor memory mapping.

This module provides a layout system where some dimensions can be known at
compile time and others determined at runtime, enabling ergonomic layout
definitions while maintaining performance through compile-time specialization.

Key components:

- [`TensorLayout`](/api/mojo/layout/layout/TensorLayout): Trait
  defining the interface for all mixed layouts.
- [`Layout`](/api/mojo/layout/layout/Layout): Primary struct
  implementing a layout with mixed compile-time and runtime dimensions.
- [`row_major`](/api/mojo/layout/layout/row_major): Create a
  row-major layout from a shape.
- [`col_major`](/api/mojo/layout/layout/col_major): Create a
  column-major layout from a shape.
- [`blocked_product`](/api/mojo/layout/layout/blocked_product):
  Create a hierarchical blocked layout from block and tiler layouts.
- [`zipped_divide`](/api/mojo/layout/layout/zipped_divide): Divide
  a layout into inner and outer components by a tile shape.
- [`coalesce`](/api/mojo/layout/layout/coalesce): Simplify a
  layout by merging dimensions with contiguous strides.
- [`composition`](/api/mojo/layout/layout/composition): Compose two
  static layouts, such as an operand's layout after a thread-value layout.

You can import these APIs from the `layout` package:

```mojo
from layout.layout import Layout, TensorLayout, row_major, col_major
```
"""

import std.sys
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.variadics import _MLIR
from std.math.uutils import udivmod_unchecked
from std.memory import MutOpaquePointer

from layout.coord import (
    ComptimeInt,
    Idx,
    Coord,
    CoordLike,
    DynamicCoord,
    crd2idx,
    idx2crd,
    _IntToComptimeInt,
    _CoordToDynamic,
    _NestedDynamicCoord,
    _unflatten,
    _MapLeaves,
    _Flattened,
    _is_not_tuple_predicate,
)


@inline(.nodebug)
def _as_coord[T: CoordLike](c: T) -> Coord[*T.ParamListType]:
    """Returns a tuple as itself and a scalar as a one-element tuple."""
    comptime if T.is_tuple:
        return c.tuple()
    else:
        return rebind[Coord[*T.ParamListType]](Coord(c))


def _leaves_to_dynamic[
    dtype: DType
](c: Coord) -> Coord[*_NestedDynamicCoord[dtype, *c.Ts]]:
    """Converts every leaf of `c` to `Scalar[dtype]`, keeping the nesting."""
    var leaves = c.copy().flatten()
    comptime FlatTypes = _CoordToDynamic[dtype, type_of(leaves).Ts]
    var flat = Coord[*FlatTypes]()

    comptime for i in range(FlatTypes.length):
        Pointer(to=flat[i]).write(
            rebind[FlatTypes[i]](Scalar[dtype](leaves[i].value()))
        )

    return _unflatten[_NestedDynamicCoord[dtype, *c.Ts]](flat)


@inline(.nodebug)
def _divide_by_stride[StrideType: CoordLike](idx: Int, stride_val: Int) -> Int:
    """Divide idx by stride, specializing for compile-time known values."""
    comptime if StrideType.is_static_value and StrideType.static_value == 1:
        return idx
    elif StrideType.is_static_value:
        var q, _ = udivmod_unchecked(idx, StrideType.static_value)
        return q
    else:
        var q, _ = udivmod_unchecked(idx, stride_val)
        return q


@inline(.nodebug)
def _mod_by_shape[ShapeType: CoordLike](val: Int, shape_val: Int) -> Int:
    """Compute val % shape, specializing for compile-time known values.

    When the shape is compile-time known, uses the static value so LLVM can
    constant-fold. Special-cases shape==1 to return 0 directly.
    """
    comptime if ShapeType.is_static_value and ShapeType.static_value == 1:
        return 0
    elif ShapeType.is_static_value:
        _, var r = udivmod_unchecked(val, ShapeType.static_value)
        return r
    else:
        _, var r = udivmod_unchecked(val, shape_val)
        return r


trait TensorLayout(DevicePassable, TrivialRegisterPassable):
    """Trait defining the interface for mixed compile-time/runtime layouts.

    Implementors map logical multi-dimensional coordinates to linear memory
    indices, with support for dimensions that are known at compile time or
    determined at runtime.
    """

    comptime rank: Int
    """The number of dimensions in the layout."""
    comptime flat_rank: Int
    """The number of dimensions after flattening nested coordinates."""
    comptime shape_known: Bool
    """Whether all shape dimensions are known at compile time."""
    comptime stride_known: Bool
    """Whether all stride dimensions are known at compile time."""
    comptime all_dims_known: Bool = Self.shape_known and Self.stride_known
    """Whether all shape and stride dimensions are known at compile time."""
    comptime is_affine: Bool = True
    """Whether the layout's offset is a sum of coordinate times stride.

    Code that steps through memory by adding a stride to an offset must check
    this first: only an affine layout makes that step exact.
    """
    comptime static_shape[i: Int]: Int
    """Returns the compile-time value of the i-th shape dimension.

    Parameters:
        i: The dimension index.
    """
    comptime static_stride[i: Int]: Int
    """Returns the compile-time value of the i-th stride dimension.

    Parameters:
        i: The dimension index.
    """
    comptime is_static_shape[i: Int]: Bool
    """Returns whether the i-th shape dimension is known at compile time.

    Parameters:
        i: The dimension index.
    """

    comptime static_product: Int
    """The compile-time product of all shape dimensions."""

    comptime static_cosize: Int
    """The compile-time size of the memory region spanned by the layout."""

    comptime _NestedTileLayout[
        TileShape: TypeList[Trait=CoordLike, ...]
    ]: TensorLayout
    """The layout of `TileTensor.tile` with tile shape `TileShape`.

    A member of the layout rather than a free alias, so generic code that
    tiles a symbolic layout carries one reference to it instead of its whole
    definition.

    Parameters:
        TileShape: The tile's extent along each mode.
    """

    comptime _TransposedLayout: TensorLayout
    """The layout returned by `transpose`: the same modes, reversed."""

    comptime _DynamicLayout[dtype: DType]: TensorLayout
    """The layout returned by `make_dynamic[dtype]`, with every dimension as a
    runtime `Scalar[dtype]`.

    Parameters:
        dtype: The data type for the resulting `Scalar` values.
    """

    comptime __shape_types: TypeList[Trait=CoordLike, _]._mlir_type
    comptime __stride_types: TypeList[Trait=CoordLike, _]._mlir_type

    comptime _shape_types: TypeList[Trait=CoordLike, Self.__shape_types]
    comptime _stride_types: TypeList[Trait=CoordLike, Self.__stride_types]

    def shape[i: Int](self) -> Self._shape_types[i]:
        """Returns the i-th shape dimension.

        Parameters:
            i: The dimension index.

        Returns:
            The shape value for dimension `i`.
        """
        ...

    def stride[i: Int](self) -> Self._stride_types[i]:
        """Returns the i-th stride dimension.

        Parameters:
            i: The dimension index.

        Returns:
            The stride value for dimension `i`.
        """
        ...

    def product(self) -> Int:
        """Returns the total number of elements in the layout's domain.

        Returns:
            The product of all shape dimensions.
        """
        ...

    def size(self) -> Int:
        """Returns the total number of elements. Alias for `product()`.

        Returns:
            The product of all shape dimensions.
        """
        ...

    def __call__[
        index_type: CoordLike,
        *,
        linear_idx_type: DType = .int64,
    ](self, index: index_type) -> Scalar[linear_idx_type]:
        """Maps a logical coordinate to a linear memory index.

        Parameters:
            index_type: The coordinate type.
            linear_idx_type: The data type for the returned linear index.

        Args:
            index: The logical coordinates to map.

        Returns:
            The linear memory index corresponding to the given coordinates.
        """
        ...

    def idx2crd[
        *,
        out_dtype: DType = .int64,
    ](self, idx: Int) -> Coord[
        *_NestedDynamicCoord[out_dtype, *Self._shape_types]
    ]:
        """Maps a linear memory index back to logical coordinates.

        This is the inverse of `__call__` (crd2idx). Given a linear index,
        it computes the corresponding multi-dimensional coordinates.
        For hierarchical layouts (e.g. from `zipped_divide`), the result
        preserves the nested coordinate structure.

        Parameters:
            out_dtype: The data type for the output coordinate values.

        Args:
            idx: The linear memory index to convert to coordinates.

        Returns:
            A Coord containing the logical coordinates corresponding to
            the linear index. For nested layouts, the result mirrors the
            shape nesting with Scalar leaves.

        Examples:
            For a layout with shape (3, 4) and row-major strides:
            - layout.idx2crd(0) returns (0, 0).
            - layout.idx2crd(5) returns (1, 1).
            - layout.idx2crd(11) returns (2, 3).
        """
        ...

    def shape_coord(self) -> Coord[*Self._shape_types]:
        """Returns the full shape as a `Coord`.

        Returns:
            A Coord containing all shape dimensions.
        """
        ...

    def stride_coord(self) -> Coord[*Self._stride_types]:
        """Returns the full stride as a `Coord`.

        Returns:
            A Coord containing all stride dimensions.
        """
        ...

    def transpose(self) -> Self._TransposedLayout:
        """Transposes the layout by reversing the order of dimensions.

        For an n-dimensional layout, this reverses the order of both shapes
        and strides. For 2D layouts, this swaps rows and columns.

        Returns:
            A new layout with transposed dimensions.
        """
        ...

    def make_dynamic[dtype: DType](self) -> Self._DynamicLayout[dtype]:
        """Converts all dimensions to runtime values of the given dtype.

        Parameters:
            dtype: The data type for the resulting `Scalar` values.

        Returns:
            A new layout with all dimensions as `Scalar[dtype]`.
        """
        ...


comptime RowMajorLayout[*shape_types: CoordLike] = Layout[
    shape_types, _RowMajor[*shape_types]
]
"""A `Layout` with row-major (C-order) strides for a flat shape. For nested
shapes use `RowMajorNestedLayout`.

Parameters:
    shape_types: The types for the shape dimensions.
"""


comptime RowMajorNestedLayout[*shape_types: CoordLike] = Layout[
    shape_types, _RowMajorNested[*shape_types]
]
"""A `Layout` with row-major strides for a nested shape (CuTe semantics).

For shape `((a, b), (c, d))` the strides are `((b*c*d, c*d), (d, 1))`:
row-major over the flattened shape, re-nested.

Parameters:
    shape_types: The types for the shape dimensions.
"""


struct Layout[
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
](
    Defaultable,
    DevicePassable,
    ImplicitlyCopyable,
    TensorLayout,
    TrivialRegisterPassable,
    Writable,
):
    """A layout that supports mixed compile-time and runtime dimensions.

    This layout provides a unified interface for layouts where some dimensions
    are known at compile time and others are determined at runtime. It enables
    more ergonomic layout definitions while maintaining performance.

    A Layout's shape and strides must be non-negative.

    Parameters:
        shape_types: The types for the shape dimensions.
        stride_types: The types for the stride dimensions.
    """

    var _shape: Coord[*Self.shape_types]
    """The shape of the layout as a Coord."""

    var _stride: Coord[*Self.stride_types]
    """The stride of the layout as a Coord."""

    comptime rank = Self.shape_types.length
    """The number of dimensions in the layout."""
    comptime flat_rank = _Flattened[*Self.shape_types].length
    """The number of dimensions after flattening nested coordinates."""
    comptime shape_known = Coord[*Self.shape_types].all_dims_known
    """Whether all shape dimensions are known at compile time."""
    comptime stride_known = Coord[*Self.stride_types].all_dims_known
    """Whether all stride dimensions are known at compile time."""
    comptime _flat_shape_types = _Flattened[*Self.shape_types]
    comptime _flat_stride_types = _Flattened[*Self.stride_types]
    comptime static_shape[i: Int]: Int = Self._flat_shape_types[i].static_value
    """Returns the compile-time value of the i-th flattened shape dimension.

    Parameters:
        i: The dimension index.
    """
    comptime static_stride[i: Int]: Int = Self._flat_stride_types[
        i
    ].static_value
    """Returns the compile-time value of the i-th flattened stride dimension.

    Parameters:
        i: The dimension index.
    """
    comptime is_static_shape[i: Int]: Bool = Self._flat_shape_types[
        i
    ].is_static_value
    """Returns whether the i-th flattened shape dimension is known at compile
    time.

    Parameters:
        i: The dimension index.
    """

    comptime _shape_types = Self.shape_types
    comptime _stride_types = Self.stride_types
    comptime __shape_types = Self.shape_types.values
    comptime __stride_types = Self.stride_types.values

    comptime static_product = Coord[*Self._flat_shape_types]().static_product
    """The compile-time product of all shape dimensions (handles nested Coords)."""

    comptime static_cosize = _StaticCosize[
        Self._flat_shape_types, Self._flat_stride_types
    ]
    """The compile-time size of the memory region spanned by the layout."""

    comptime _NestedTileLayout[
        TileShape: TypeList[Trait=CoordLike, ...]
    ]: TensorLayout = Layout[
        shape_types=TileShape, stride_types=Self.stride_types
    ] if Self.rank == Self.flat_rank else Layout[
        shape_types=TypeList.Tabulate[
            Trait=CoordLike,
            Self.rank,
            _NestedTileShapeTabulator[Self, TileShape, _],
        ](),
        stride_types=TypeList.Tabulate[
            Trait=CoordLike,
            Self.rank,
            _NestedTileStrideTabulator[Self, TileShape, _],
        ](),
    ]
    """The layout of `TileTensor.tile`: a flat mode keeps its stride,
    and a nested mode keeps the leading leaves the tile spans, the last one
    possibly cut short, with their strides.

    Parameters:
        TileShape: The tile's extent along each mode.
    """

    comptime ModeLayout[i: Int] = Layout[
        Self.shape_types[i].ParamListType, Self.stride_types[i].ParamListType
    ]
    """The layout of mode `i` on its own, as `get[i]` returns it.

    Parameters:
        i: The mode.
    """

    comptime _TransposedLayout: TensorLayout = Layout[
        shape_types=Self.shape_types.Reverse(),
        stride_types=Self.stride_types.Reverse(),
    ]
    """The layout returned by `transpose`: shape and stride reversed."""

    comptime _DynamicLayout[dtype: DType]: TensorLayout = Layout[
        shape_types=_NestedDynamicCoord[dtype, *Self.shape_types],
        stride_types=_NestedDynamicCoord[dtype, *Self.stride_types],
    ]
    """The layout returned by `make_dynamic[dtype]`, with every leaf as a
    runtime `Scalar[dtype]` and the nesting kept.

    Parameters:
        dtype: The data type for the resulting `Scalar` values.
    """

    @inline(.nodebug)
    def __init__(out self):
        """Default-initialize a layout from its compile-time type parameters.

        Each dimension is initialized to its default value: compile-time
        dimensions (`ComptimeInt`) get their static value, runtime dimensions
        (`Scalar`) get 0. This is useful for constructing a fully-static
        layout purely from its type, e.g. ``UpcastLayout[MyLayout, 2]()``.
        """
        self._shape = Coord[*Self.shape_types]()
        self._stride = Coord[*Self.stride_types]()

    @inline(.nodebug)
    def __init__(
        out self,
        shape: Coord[*Self.shape_types],
        stride: Coord[*Self.stride_types],
    ):
        """Initialize a layout with shape and stride.

        Args:
            shape: The shape as a Coord.
            stride: The stride as a Coord.
        """
        comptime assert (
            type_of(shape).__len__() == type_of(stride).__len__()
        ), String(
            (
                "Shape and stride must have the same length, but got shape"
                " length: "
            ),
            type_of(shape).__len__(),
            " stride length: ",
            type_of(stride).__len__(),
        )
        self._shape = shape
        self._stride = stride

    def __call__[
        index_type: CoordLike,
        *,
        linear_idx_type: DType = .int64,
    ](self, index: index_type) -> Scalar[linear_idx_type]:
        """Maps a logical coordinate to a linear memory index.

        Supports hierarchical indexing where the coordinate structure can
        differ from the shape structure. For a layout with shape (4, (3, 2)):

        - (1, (1, 1)): exact structure match, each element maps directly.
        - (1, 1): rank-matching, the scalar 1 is decomposed within the
          nested (3, 2) sub-dimension.
        - (1): scalar index decomposed across all dimensions.

        Parameters:
            index_type: The coordinate type.
            linear_idx_type: The data type for the returned linear index.

        Args:
            index: The logical coordinates to map.

        Returns:
            The linear memory index corresponding to the given coordinates.
        """
        comptime index_len = index_type.__len__()

        comptime if index_len == Self.rank:
            # Hierarchical: each coord element maps to one shape dimension.
            # If a shape dimension is nested (e.g., (3, 2)) and the
            # corresponding coord element is a scalar, crd2idx decomposes
            # the scalar within that sub-dimension.
            return crd2idx[out_type=linear_idx_type](
                index, self._shape, self._stride
            )
        elif index_type.is_tuple and index_len > Self.rank:
            # More coord elements than shape dimensions: flatten the coord
            # and strides, then compute a direct element-wise dot product.
            var flat_idx = index.tuple().flatten()
            var flat_stride = self._stride.flatten()
            var result: Scalar[linear_idx_type] = 0

            comptime flat_len = type_of(flat_idx).__len__()
            comptime for i in range(flat_len):
                result += Scalar[linear_idx_type](flat_idx[i].value()) * Scalar[
                    linear_idx_type
                ](flat_stride[i].value())

            return result
        else:
            # Scalar or single-element coord: decompose against full shape.
            return crd2idx[out_type=linear_idx_type](
                index, self._shape, self._stride
            )

    @inline(.nodebug)
    def idx2crd[
        *,
        out_dtype: DType = .int64,
    ](self, idx: Int) -> Coord[
        *_NestedDynamicCoord[out_dtype, *Self.shape_types]
    ]:
        """Maps a linear memory index back to logical coordinates.

        This is the inverse of `__call__` (crd2idx). Given a linear index,
        it computes the corresponding multi-dimensional coordinates using
        the per-element formula: ``coord[i] = (idx // stride[i]) % shape[i]``.
        For hierarchical layouts (e.g. from `zipped_divide`), the result
        preserves the nested coordinate structure.

        Parameters:
            out_dtype: The data type for the output coordinate values.

        Args:
            idx: The linear memory index to convert to coordinates.

        Returns:
            A Coord containing the logical coordinates corresponding to
            the linear index. For nested layouts, the result mirrors the
            shape nesting with Scalar leaves.

        Examples:
            For a layout with shape (3, 4) and row-major strides:
            - layout.idx2crd(0) returns (0, 0).
            - layout.idx2crd(5) returns (1, 1).
            - layout.idx2crd(11) returns (2, 3).
        """
        comptime FlatTypes = _CoordToDynamic[out_dtype, Self._flat_shape_types]
        var flat_shape = self._shape.flatten()
        var flat_stride = self._stride.flatten()
        var flat = Coord[*FlatTypes]()

        comptime for i in range(Self.flat_rank):
            var divided = _divide_by_stride[Self._flat_stride_types[i]](
                idx, Int(flat_stride[i])
            )
            var coord_val = _mod_by_shape[Self._flat_shape_types[i]](
                divided, Int(flat_shape[i])
            )
            Pointer(to=flat[i]).write(
                rebind[FlatTypes[i]](Scalar[out_dtype](coord_val))
            )

        return _unflatten[_NestedDynamicCoord[out_dtype, *Self.shape_types]](
            flat
        )

    @inline(.nodebug)
    def product(self) -> Int:
        """Returns the total number of elements in the layout's domain.

        For a layout with shape (m, n), this returns m * n, representing
        the total number of valid coordinates in the layout.

        Returns:
            The total number of elements in the layout.
        """
        return Int(self._shape.product())

    @inline(.nodebug)
    def size(self) -> Int:
        """Returns the total number of elements in the layout's domain.

        Alias for `product()`. Compatible with the legacy Layout API.

        Returns:
            The total number of elements in the layout.
        """
        return self.product()

    @inline(.nodebug)
    def cosize[
        linear_idx_type: DType = .int64
    ](self) -> Scalar[linear_idx_type]:
        """Returns the size of the memory region spanned by the layout.

        For a layout with shape `(m, n)` and stride `(r, s)`, this returns
        `(m-1)*r + (n-1)*s + 1`, representing the memory footprint.

        Parameters:
            linear_idx_type: The data type for the returned size value.

        Returns:
            The size of the memory region required by the layout.
        """
        return self[linear_idx_type=linear_idx_type](self.product() - 1) + 1

    @inline(.nodebug)
    def reverse(
        self,
    ) -> Layout[Self.shape_types.Reverse(), Self.stride_types.Reverse(),]:
        """Reverse the order of dimensions in the layout.

        Turns row-major into column-major ordering where the stride-1
        dimension comes first, enabling coalesced scalar iteration.

        Returns:
            A new Layout with shape and stride Coords reversed.
        """
        return Layout(self._shape.reverse(), self._stride.reverse())

    @inline(.nodebug)
    def transpose(self) -> Self._TransposedLayout:
        """Transposes the layout by reversing the order of dimensions.

        For an n-dimensional layout, this reverses the order of both shapes
        and strides. For 2D layouts, this swaps rows and columns, converting
        row-major to column-major and vice versa.

        Returns:
            A new Layout with transposed dimensions.

        Example:

        ```mojo
        from layout.layout import row_major

        var layout = row_major[3, 4]()  # shape (3,4), stride (4,1)
        var transposed = layout.transpose()  # shape (4,3), stride (1,4)
        ```
        """
        return self.reverse()

    @inline(.nodebug)
    def get[i: Int](self) -> Self.ModeLayout[i]:
        """Returns mode `i` as a layout of its own: a nested mode's elements
        become its modes, and a scalar mode becomes a rank-1 layout.

        For example, mode 1 of `zipped_divide`'s result is the grid of tiles.

        Parameters:
            i: The mode.

        Returns:
            The mode's shape and stride as a layout.
        """
        return {_as_coord(self._shape[i]), _as_coord(self._stride[i])}

    @inline(.nodebug)
    def make_dynamic[dtype: DType](self) -> Self._DynamicLayout[dtype]:
        """Convert all elements in shape and stride to Scalar[dtype].

        Parameters:
            dtype: The data type for the resulting Scalar values.

        Returns:
            A new Layout with the same nesting, where every leaf of shape
            and stride is converted to Scalar[dtype].

        Examples:
            ```mojo
            from layout.layout import row_major
            var layout = row_major[3, 4]()  # All compile-time
            var dynamic = layout.make_dynamic[.int64]()
            # dynamic has Int64 for all dimensions
            ```
        """
        return Layout(
            _leaves_to_dynamic[dtype](self._shape),
            _leaves_to_dynamic[dtype](self._stride),
        )

    @inline(.nodebug)
    def shape[i: Int](self) -> Self._shape_types[i]:
        """Returns the i-th shape dimension.

        Parameters:
            i: The dimension index.

        Returns:
            The shape value for dimension `i`.
        """
        return self._shape[i]

    @inline(.nodebug)
    def stride[i: Int](self) -> Self._stride_types[i]:
        """Returns the i-th stride dimension.

        Parameters:
            i: The dimension index.

        Returns:
            The stride value for dimension `i`.
        """
        return self._stride[i]

    @inline(.nodebug)
    def shape_coord(self) -> Coord[*Self._shape_types]:
        """Returns the full shape as a `Coord`.

        Returns:
            A Coord containing all shape dimensions.
        """
        return self._shape

    @inline(.nodebug)
    def stride_coord(self) -> Coord[*Self._stride_types]:
        """Returns the full stride as a `Coord`.

        Returns:
            A Coord containing all stride dimensions.
        """
        return self._stride

    @inline(.nodebug)
    def write_to(self, mut writer: Some[Writer]):
        """Writes the Layout representation to a Writer.

        Args:
            writer: The object to write to.
        """
        writer.write(t"({self.shape_coord()}:{self.stride_coord()})")

    comptime device_type = Self
    """Device-side type for GPU kernel parameter passing."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @staticmethod
    def get_type_name() -> String:
        """Gets the name of the host type.

        Returns:
            The host type's name.
        """
        return String(
            t"Layout[{Coord[*Self.shape_types].get_type_name()},"
            t" {Coord[*Self.stride_types].get_type_name()}]"
        )


# This is passed a pair of [shape, stride] as CoordLike values.
comptime _StaticCosizeTabulator[
    Shapes: TypeList[Trait=CoordLike, ...],
    Strides: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: Int = (Shapes[idx].static_value - 1) * Strides[idx].static_value

comptime _AddReducer[a: Int, b: Int]: Int = a + b

comptime _StaticCosize[
    Shapes: TypeList[Trait=CoordLike, ...],
    Strides: TypeList[Trait=CoordLike, ...],
] = ParameterList.Tabulate[
    Shapes.length, _StaticCosizeTabulator[Shapes, Strides, _]
]().reduce[
    1, _AddReducer
]
"""The compile-time size of the memory region spanned by the layout."""


comptime _UnwrapSingleTuple[*element_types: CoordLike] = TypeList[
    element_types[0]._ParamListType if element_types.length == 1
    and element_types[0].is_tuple else element_types.values
]()


# ===-------------------------------------------------------------------=== #
# Re-nesting a flat list of leaves.
#
# Many layout ops are simplest on the flattened shape and stride: row- and
# col-major strides over `((a, b), (c, d))` are the strides over `(a, b, c,
# d)`, and `upcast` acts on each leaf. `_Renest` puts such a flat result back
# into the original nesting with a `#kgen.type_tree.rec` over the shape tree, at
# any depth. A leaf does not know its flat offset when the fold reaches it,
# so each node folds to a generator that takes the offset of its first leaf.
# `_unflatten` does the same for runtime values.
# ===-------------------------------------------------------------------=== #


comptime _LeafAtOffset = __generator_type[base: Int] CoordLike
"""The re-nested type of a subtree whose first leaf is flat leaf `base`."""


comptime _RenestChild[
    kids: _MLIR.KGENParamListType[_LeafAtOffset],
    Children: TypeList[Trait=CoordLike, ...],
    base: Int,
    idx: Int,
]: CoordLike = ParameterList[kids].__getitem_param__[idx][
    base + _Flattened[*Children.Slice[0, idx]()].length
]


comptime _RenestNode[
    Flat: TypeList[Trait=CoordLike, ...],
    Shape: CoordLike,
    kids: _MLIR.KGENParamListType[_LeafAtOffset],
    base: Int,
]: CoordLike = Coord[
    *TypeList.Tabulate[
        Trait=CoordLike,
        ParameterList[kids].length,
        _RenestChild[kids, Shape.ParamListType, base, _],
    ]()
] if Shape.is_tuple else Flat[
    base
]


comptime _RenestStep[
    Flat: TypeList[Trait=CoordLike, ...],
    Shape: CoordLike,
    kids: _MLIR.KGENParamListType[_LeafAtOffset],
]: _LeafAtOffset = _RenestNode[Flat, Shape, kids, ...]


comptime _Renest[
    Flat: TypeList[Trait=CoordLike, ...], *shape_types: CoordLike
] = TypeList[
    __mlir_attr[
        `#kgen.type_tree.rec<`,
        CoordLike,
        `, `,
        _RenestStep[Flat, ...],
        `, `,
        Coord[*shape_types],
        `> : `,
        _LeafAtOffset,
    ][0]._ParamListType
]()
"""The `Flat` leaves, in order, nested like `shape_types`."""


comptime _RowMajorMapperIdx[
    ShapeList: TypeList[Trait=CoordLike, ...],
    Prev: TypeList.Of[Trait=CoordLike]._mlir_type,
    element: CoordLike,
    list_idx: Int,
] = TypeList._Concat[
    TypeList.Of[Trait=CoordLike, ComptimeInt[1]]().values if list_idx
    == 0 else (
        TypeList.Of[
            Trait=CoordLike,
            Scalar[
                ShapeList[list_idx - 1]
                .DTYPE if not ShapeList[list_idx - 1]
                .is_static_value else TypeList[Prev]()[0]
                .DTYPE
            ],
        ]()
        .values if not ShapeList[list_idx - 1]
        .is_static_value
        or not TypeList[Prev]()[0]
        .is_static_value else TypeList.Of[
            Trait=CoordLike,
            ComptimeInt[
                ShapeList[list_idx - 1].static_value
                * TypeList[Prev]()[0].static_value
            ],
        ]()
        .values
    ),
    Prev,
]().values


comptime _AnyTuple[*element_types: CoordLike] = (
    not element_types.all[_is_not_tuple_predicate]()
)
"""True iff `element_types` contains at least one tuple element."""


comptime _RowMajor[*element_types: CoordLike] = TypeList[
    _UnwrapSingleTuple[*element_types]
    .Reverse()
    .reduce_idx[
        TypeList.Of[Trait=CoordLike]().values,
        _RowMajorMapperIdx[_UnwrapSingleTuple[*element_types].Reverse(), ...],
    ]
]()
"""Row-major (C-order) strides for a flat shape variadic. For nested
shapes use `_RowMajorNested`."""


comptime _RowMajorNested[*element_types: CoordLike] = _Renest[
    _RowMajor[*_Flattened[*element_types]], *element_types
]
"""Row-major strides for a nested shape variadic (CuTe semantics):
row-major over the flattened shape, then re-nested."""


@inline(.always)
def row_major(var shape: Coord) -> RowMajorLayout[*shape.Ts]:
    """Creates a row-major layout from a shape `Coord`.

    Row-major means the rightmost dimension has stride 1, and each preceding
    dimension has stride equal to the product of all following dimensions.

    For shape (M, N, K):
    - row_major strides: (N*K, K, 1)
    - col_major strides: (1, M, M*N)

    Args:
        shape: The shape as a Coord.

    Returns:
        A Layout with row-major strides.
    """
    comptime RowMajorTypes = _RowMajor[*shape.Ts]
    comptime rank = shape.Ts.length

    var strides = Tuple[*RowMajorTypes]()

    comptime for i in range(rank):
        comptime idx = rank - 1 - i  # Process in reverse order
        var stride_ptr = Pointer(to=strides[idx])

        comptime if i == 0:
            # Rightmost dimension always has stride 1.
            comptime StrideType = RowMajorTypes[idx]
            stride_ptr.write(rebind[StrideType](Idx[1]))
        else:
            # stride[i] = shape[i+1] * stride[i+1]
            comptime StrideType = RowMajorTypes[idx]

            comptime if StrideType.is_static_value:
                comptime stride_val = StrideType.static_value
                stride_ptr.write(rebind[StrideType](Idx[stride_val]))
            else:
                var stride_val = Int(shape[idx + 1]) * Int(strides[idx + 1])
                stride_ptr.write(
                    rebind[StrideType](
                        Scalar[StrideType.DTYPE](
                            Scalar[StrideType.DTYPE](stride_val)
                        )
                    )
                )

    return {shape, Coord(strides^)}


@inline(.always)
def row_major[
    *element_types: CoordLike
](var *elements: *element_types) -> RowMajorLayout[*element_types]:
    """Creates a row-major layout from a shape `Coord`.

    Row-major means the rightmost dimension has stride 1, and each preceding
    dimension has stride equal to the product of all following dimensions.

    Parameters:
        element_types: The variadic pack of element types that implement `CoordLike`.

    Args:
        elements: The shape as a Coord.

    Returns:
        A Layout with row-major strides.
    """

    comptime RowMajorTypes = _RowMajor[*element_types]
    comptime rank = element_types.length

    var strides = Tuple[*RowMajorTypes]()

    # Compute row-major strides on the flattened shape (flat-only — the
    # nested case has its own `row_major_nested` constructor).
    comptime for i in range(rank):
        comptime idx = rank - 1 - i  # Process in reverse order
        var stride_ptr = Pointer(to=strides[idx])

        comptime if i == 0:
            # Rightmost dimension always has stride 1.
            comptime StrideType = RowMajorTypes[idx]
            stride_ptr.write(rebind[StrideType](Idx[1]))
        else:
            # stride[i] = shape[i+1] * stride[i+1]
            comptime StrideType = RowMajorTypes[idx]

            comptime if StrideType.is_static_value:
                comptime stride_val = StrideType.static_value
                stride_ptr.write(rebind[StrideType](Idx[stride_val]))
            else:
                var stride_val = Int(elements[idx + 1]) * Int(strides[idx + 1])
                stride_ptr.write(
                    rebind[StrideType](
                        Scalar[StrideType.DTYPE](
                            Scalar[StrideType.DTYPE](stride_val)
                        )
                    )
                )

    return Layout(
        Coord[*element_types](*elements^), Coord[*RowMajorTypes](strides^)
    )


@inline(.nodebug)
def row_major[*idxs: Int]() -> RowMajorLayout[*_IntToComptimeInt[*idxs]]:
    """Creates a row-major layout from compile-time shape dimensions.

    Parameters:
        idxs: The shape dimensions as compile-time integers.

    Returns:
        A Layout with row-major strides.
    """
    var shape = Coord[*_IntToComptimeInt[*idxs]]()
    return row_major(shape)


# ===----------------------------------------------------------------------=== #
# Row-major nested-shape constructor (CuTe semantics).
# ===----------------------------------------------------------------------=== #


@inline(.always)
def row_major_nested(
    var shape: Coord,
) -> RowMajorNestedLayout[*shape.Ts]:
    """Creates a row-major layout from a nested shape `Coord`.

    For a nested shape `((a, b), (c, d))` the result has nested strides
    `((b*c*d, c*d), (d, 1))`: row-major over the flattened shape, re-nested.

    For flat shapes use `row_major`.

    Args:
        shape: The nested shape as a `Coord` whose top-level elements
            are themselves `Coord`s.

    Returns:
        A `Layout` with the matching nested row-major strides.
    """
    var flat = row_major(shape.copy().flatten())
    return {shape, _unflatten[_RowMajorNested[*shape.Ts]](flat.stride_coord())}


# ===----------------------------------------------------------------------=== #
# Column Major Layout
# ===----------------------------------------------------------------------=== #


comptime ColMajorLayout[shape_types: TypeList[Trait=CoordLike, ...]] = Layout[
    shape_types, _ColMajor[*shape_types]
]
"""A `Layout` with column-major (Fortran-order) strides for a flat shape.
For nested shapes use `ColMajorNestedLayout`.

Parameters:
    shape_types: The types for the shape dimensions.
"""


comptime ColMajorNestedLayout[
    shape_types: TypeList[Trait=CoordLike, ...]
] = Layout[shape_types, _ColMajorNested[*shape_types]]
"""A `Layout` with column-major strides for a nested shape (CuTe semantics).

For shape `((a, b), (c, d))` the strides are `((1, a), (a*b, a*b*c))`:
col-major over the flattened shape, re-nested.

Parameters:
    shape_types: The types for the shape dimensions.
"""

comptime _ColMajor[*element_types: CoordLike] = TypeList[
    _UnwrapSingleTuple[*element_types].reduce_idx[
        TypeList.Of[Trait=CoordLike]().values,
        _ColMajorMapperIdx[_UnwrapSingleTuple[*element_types], ...],
    ]
]()
"""Column-major (Fortran-order) strides for a flat shape variadic. For
nested shapes use `_ColMajorNested`."""


comptime _ColMajorNested[*element_types: CoordLike] = _Renest[
    _ColMajor[*_Flattened[*element_types]], *element_types
]
"""Column-major strides for a nested shape variadic (CuTe semantics):
col-major over the flattened shape, then re-nested."""


comptime _ColMajorMapperIdx[
    ShapeList: TypeList[Trait=CoordLike, ...],
    Prev: TypeList.Of[Trait=CoordLike]._mlir_type,
    element: CoordLike,
    list_idx: Int,
] = TypeList._Concat[
    Prev,
    TypeList.Of[Trait=CoordLike, ComptimeInt[1]]().values if list_idx
    == 0 else (
        TypeList.Of[
            Trait=CoordLike,
            Scalar[
                ShapeList[list_idx - 1]
                .DTYPE if not ShapeList[list_idx - 1]
                .is_static_value else TypeList[Prev]()[list_idx - 1]
                .DTYPE
            ],
        ]()
        .values if not ShapeList[list_idx - 1]
        .is_static_value
        or not TypeList[Prev]()[list_idx - 1]
        .is_static_value else TypeList.Of[
            Trait=CoordLike,
            ComptimeInt[
                ShapeList[list_idx - 1].static_value
                * TypeList[Prev]()[list_idx - 1].static_value
            ],
        ]()
        .values
    ),
]().values


@inline(.always)
def col_major[
    *element_types: CoordLike
](var *elements: *element_types) -> ColMajorLayout[element_types]:
    """Create a column-major layout from variadic arguments.

    Column-major means the first dimension has stride 1, and each subsequent
    dimension has stride equal to the product of all previous dimensions.

    Parameters:
        element_types: The variadic pack of element types that implement `CoordLike`.

    Args:
        elements: The shape dimensions.

    Returns:
        A Layout with column-major strides.
    """
    return col_major(Coord[*element_types](*elements^))


@inline(.always)
def col_major(var shape: Coord) -> ColMajorLayout[shape.Ts]:
    """Create a column-major layout from a shape.

    Column-major means the first dimension has stride 1, and each subsequent
    dimension has stride equal to the product of all previous dimensions.

    For shape (M, N, K):
    - row_major strides: (N*K, K, 1)
    - col_major strides: (1, M, M*N)

    Args:
        shape: The shape as a Coord.

    Returns:
        A Layout with column-major strides.
    """
    comptime ColMajorTypes = _ColMajor[*shape.Ts]
    comptime rank = shape.Ts.length

    var strides = Tuple[*ColMajorTypes]()

    # Compute column-major strides (flat-only — the nested case has
    # its own `col_major_nested` constructor).
    comptime for i in range(rank):
        var stride_ptr = Pointer(to=strides[i])

        comptime if i == 0:
            # Leftmost dimension always has stride 1.
            comptime StrideType = ColMajorTypes[i]
            stride_ptr.write(rebind[StrideType](Idx[1]))
        else:
            # stride[i] = shape[i-1] * stride[i-1]
            comptime StrideType = ColMajorTypes[i]

            comptime if StrideType.is_static_value:
                comptime stride_val = StrideType.static_value
                stride_ptr.write(rebind[StrideType](Idx[stride_val]))
            else:
                var stride_val = Int(shape[i - 1]) * Int(strides[i - 1])
                stride_ptr.write(
                    rebind[StrideType](
                        Scalar[StrideType.DTYPE](
                            Scalar[StrideType.DTYPE](stride_val)
                        )
                    )
                )

    return Layout(shape, Coord[*ColMajorTypes](strides^))


@inline(.nodebug)
def col_major[*idxs: Int]() -> ColMajorLayout[_IntToComptimeInt[*idxs]]:
    """Create a column-major layout from compile-time shape dimensions.

    Parameters:
        idxs: The shape dimensions as compile-time integers.

    Returns:
        A Layout with column-major strides.

    Example:

    ```mojo
    from layout.layout import col_major

    var layout = col_major[3, 4]()
    # shape: (3, 4), stride: (1, 3)
    ```
    """
    var shape = Coord[*_IntToComptimeInt[*idxs]]()
    return col_major(shape)


@inline(.always)
def col_major_nested(
    var shape: Coord,
) -> ColMajorNestedLayout[shape.Ts]:
    """Creates a column-major layout from a nested shape `Coord`.

    For a nested shape `((a, b), (c, d))` the result has nested strides
    `((1, a), (a*b, a*b*c))`: col-major over the flattened shape, re-nested.

    For flat shapes use `col_major`.

    Args:
        shape: The nested shape as a `Coord` whose top-level elements
            are themselves `Coord`s.

    Returns:
        A `Layout` with the matching nested column-major strides.
    """
    var flat = col_major(shape.copy().flatten())
    return Layout(
        shape, _unflatten[_ColMajorNested[*shape.Ts]](flat.stride_coord())
    )


@inline(.nodebug)
def col_major(
    idx: ComptimeInt[...],
) -> Layout[
    shape_types=Coord[type_of(idx)].Ts,
    stride_types=Coord[ComptimeInt[1]].Ts,
]:
    """Creates a 1D column-major layout from a compile-time dimension.

    Args:
        idx: The shape dimension as a `ComptimeInt`.

    Returns:
        A 1D Layout with stride 1.
    """
    return Layout(Coord(idx), Coord(Idx[1]))


@inline(.nodebug)
def col_major(
    idx: Scalar[...],
) -> Layout[
    shape_types=Coord[type_of(idx)].Ts,
    stride_types=Coord[ComptimeInt[1]].Ts,
]:
    """Creates a 1D column-major layout from a runtime dimension.

    Args:
        idx: The shape dimension as a `Scalar`.

    Returns:
        A 1D Layout with stride 1.
    """
    return Layout(Coord(idx), Coord(Idx[1]))


def zipped_divide[
    LayoutType: TensorLayout, //, tile: Coord
](layout: LayoutType) -> ZippedDivideLayout[LayoutType, tile.Ts]:
    """Divides a layout into inner (tile) and outer (number-of-tiles) parts.

    Given a layout and a tile shape, produces a hierarchical layout where the
    inner component has the tile shape with the original strides, and the outer
    component has shape = original_shape / tile with scaled strides.

    As in CuTe, the tile may have fewer modes than the layout: it divides the
    layout's first modes, and the modes past it join the outer component
    undivided.

    Parameters:
        LayoutType: The type of the input layout.
        tile: The tile shape to divide by.

    Args:
        layout: The layout to divide.

    Returns:
        A `ZippedDivideLayout` with inner and outer components.
    """
    comptime Result = ZippedDivideLayout[LayoutType, tile.Ts]
    comptime InnerShape = Result._shape_types[0]
    comptime OuterShape = Result._shape_types[1]
    comptime InnerStride = Result._stride_types[0]
    comptime OuterStride = Result._stride_types[1]

    comptime assert (
        tile.rank <= LayoutType.rank
    ), "zipped_divide: the tile has more modes than the layout"

    var shape = layout.shape_coord()
    var stride = layout.stride_coord()
    var inner_shape = Coord[*InnerShape.ParamListType]()
    var outer_shape = Coord[*OuterShape.ParamListType]()
    var inner_stride = Coord[*InnerStride.ParamListType]()
    var outer_stride = Coord[*OuterStride.ParamListType]()

    comptime for i in range(tile.rank):
        comptime if LayoutType._shape_types[i].is_tuple:
            comptime assert (
                Coord[
                    LayoutType._shape_types[i], LayoutType._stride_types[i]
                ].all_dims_known
                and tile.Ts[i].is_static_value
            ), "zipped_divide: a nested mode and its tile must be static"
            comptime Leaves = _ModeLeaves[LayoutType._shape_types[i]]
            comptime size = tile.Ts[i].static_value
            comptime kept = _TileKeptLeaves[Leaves, size]
            comptime Inner = InnerShape.ParamListType[i]
            # The last kept leaf may be cut short, so it must split evenly
            # or the tile would cross into the next leaf.
            comptime assert (
                Coord[Inner].static_product == size
                and Leaves[kept - 1].static_value
                % _ModeLeaves[Inner][kept - 1].static_value
                == 0
            ), String(
                t"zipped_divide: size {size} doesn't split nested mode {i} on"
                t" leaf boundaries"
            )
        else:
            Pointer(to=inner_shape[i]).write(
                rebind[InnerShape.ParamListType[i]](tile[i])
            )
            Pointer(to=inner_stride[i]).write(
                rebind[InnerStride.ParamListType[i]](stride[i])
            )

            comptime if not OuterShape.ParamListType[i].is_static_value:
                Pointer(to=outer_shape[i]).write(
                    rebind[OuterShape.ParamListType[i]](
                        Scalar[OuterShape.ParamListType[i].DTYPE](
                            Int(shape[i]) // Int(tile[i])
                        )
                    )
                )

            comptime if not OuterStride.ParamListType[i].is_static_value:
                Pointer(to=outer_stride[i]).write(
                    rebind[OuterStride.ParamListType[i]](
                        Scalar[OuterStride.ParamListType[i].DTYPE](
                            Int(stride[i]) * Int(tile[i])
                        )
                    )
                )

    comptime for i in range(tile.rank, LayoutType.rank):
        Pointer(to=outer_shape[i]).write(
            rebind[OuterShape.ParamListType[i]](shape[i])
        )
        Pointer(to=outer_stride[i]).write(
            rebind[OuterStride.ParamListType[i]](stride[i])
        )

    return Result(
        Coord(inner_shape, outer_shape), Coord(inner_stride, outer_stride)
    )


# A nested mode is divided on its leaves, first leaf first, as in
# `TileTensor.tile`: the inner part keeps the leading leaves a tile of `size`
# spans, the last one cut short, and the outer part keeps the rest of that
# leaf and the leaves after it.


comptime _CutLeaf[Leaves: TypeList[Trait=CoordLike, ...], size: Int]: Int = (
    _TileKeptLeaves[Leaves, size] - 1
)
"""The index of the leaf a tile of `size` elements ends in."""

comptime _CutUsed[Leaves: TypeList[Trait=CoordLike, ...], size: Int]: Int = (
    size // _LeafPrefixProduct[Leaves, _CutLeaf[Leaves, size]]
)
"""The extent of the cut leaf that lies inside the tile."""

comptime _CutRest[Leaves: TypeList[Trait=CoordLike, ...], size: Int]: Int = (
    Leaves[_CutLeaf[Leaves, size]].static_value // _CutUsed[Leaves, size]
)
"""The extent of the cut leaf that lies outside the tile."""

comptime _OuterLeaves[
    Leaves: TypeList[Trait=CoordLike, ...],
    cut: Int,
    CutPart: CoordLike,
    keep_cut: Bool,
] = TypeList._Concat[
    TypeList.Of[Trait=CoordLike, CutPart]()
    .values if keep_cut else TypeList.Of[Trait=CoordLike]()
    .values,
    Leaves.Slice[cut + 1, Leaves.length]().values,
]()
"""The leaves of a nested mode outside a tile: `CutPart`, the part of leaf
`cut` outside the tile, when `keep_cut`, then the leaves after leaf `cut`."""

comptime _NestedOuterModeShape[ShapeMode: CoordLike, size: Int]: CoordLike = (
    _OuterMode[
        _OuterLeaves[
            _ModeLeaves[ShapeMode],
            _CutLeaf[_ModeLeaves[ShapeMode], size],
            ComptimeInt[_CutRest[_ModeLeaves[ShapeMode], size]],
            _CutRest[_ModeLeaves[ShapeMode], size] > 1,
        ],
        ComptimeInt[1],
    ]
)

comptime _NestedOuterModeStride[
    ShapeMode: CoordLike, StrideMode: CoordLike, size: Int
]: CoordLike = _OuterMode[
    _OuterLeaves[
        _ModeLeaves[StrideMode],
        _CutLeaf[_ModeLeaves[ShapeMode], size],
        ComptimeInt[
            _ModeLeaves[StrideMode][
                _CutLeaf[_ModeLeaves[ShapeMode], size]
            ].static_value
            * _CutUsed[_ModeLeaves[ShapeMode], size]
        ],
        _CutRest[_ModeLeaves[ShapeMode], size] > 1,
    ],
    ComptimeInt[0],
]

comptime _OuterMode[
    Leaves: TypeList[Trait=CoordLike, ...], Empty: CoordLike
]: CoordLike = Empty if Leaves.length == 0 else _AsMode[Leaves]
"""The mode made of `Leaves`, or `Empty` when the tile spans the whole mode."""


comptime _DivInnerShape[
    L: TensorLayout, Tile: TypeList[Trait=CoordLike, ...], i: Int
]: CoordLike = (
    _NestedTileModeShape[
        L._shape_types[i], Tile[i].static_value
    ] if L._shape_types[i].is_tuple else Tile[i]
)

comptime _DivInnerStride[
    L: TensorLayout, Tile: TypeList[Trait=CoordLike, ...], i: Int
]: CoordLike = (
    _NestedTileModeStride[
        L._shape_types[i], L._stride_types[i], Tile[i].static_value
    ] if L._shape_types[i].is_tuple else L._stride_types[i]
)

comptime _DivideMode[S: CoordLike, T: CoordLike]: CoordLike = (
    ComptimeInt[S.static_value // T.static_value] if S.is_static_value
    and T.is_static_value else Scalar[S.DTYPE]
)

comptime _MultiplyMode[D: CoordLike, T: CoordLike]: CoordLike = (
    ComptimeInt[D.static_value * T.static_value] if D.is_static_value
    and T.is_static_value else Scalar[D.DTYPE]
)

comptime _DivOuterShape[
    L: TensorLayout, Tile: TypeList[Trait=CoordLike, ...], i: Int
]: CoordLike = (
    _NestedOuterModeShape[
        L._shape_types[i], Tile[i].static_value
    ] if L._shape_types[i].is_tuple else _DivideMode[L._shape_types[i], Tile[i]]
)

comptime _DivOuterStride[
    L: TensorLayout, Tile: TypeList[Trait=CoordLike, ...], i: Int
]: CoordLike = (
    _NestedOuterModeStride[
        L._shape_types[i], L._stride_types[i], Tile[i].static_value
    ] if L._shape_types[i].is_tuple else _MultiplyMode[
        L._stride_types[i], Tile[i]
    ]
)


comptime ZippedDivideLayout[
    LayoutType: TensorLayout,
    tile: TypeList[Trait=CoordLike, ...],
] = Layout[
    Coord[
        Coord[
            *TypeList.Tabulate[
                Trait=CoordLike,
                tile.length,
                _DivInnerShape[LayoutType, tile, _],
            ]()
        ],
        Coord[
            *TypeList._Concat[
                TypeList.Tabulate[
                    Trait=CoordLike,
                    tile.length,
                    _DivOuterShape[LayoutType, tile, _],
                ]().values,
                LayoutType._shape_types.Slice[
                    tile.length, LayoutType.rank
                ]().values,
            ]()
        ],
    ].Ts,
    Coord[
        Coord[
            *TypeList.Tabulate[
                Trait=CoordLike,
                tile.length,
                _DivInnerStride[LayoutType, tile, _],
            ]()
        ],
        Coord[
            *TypeList._Concat[
                TypeList.Tabulate[
                    Trait=CoordLike,
                    tile.length,
                    _DivOuterStride[LayoutType, tile, _],
                ]().values,
                LayoutType._stride_types.Slice[
                    tile.length, LayoutType.rank
                ]().values,
            ]()
        ],
    ].Ts,
]
"""Type alias for the result of `zipped_divide`.

Splits a layout into inner (tile-sized) and outer (number-of-tiles)
components. For a flat mode:

- ``inner_shape  = tile``
- ``outer_shape  = shape / tile``
- ``inner_stride = original stride``
- ``outer_stride = stride * tile``

A nested mode, which must be static, splits on its leaves, first leaf
first: the inner part keeps the leading leaves a tile spans, the last one
cut short, and the outer part keeps the rest. A tile with fewer modes than
the layout divides its first modes, and the modes past it join the outer
component undivided, as in CuTe.

For fully-static layouts, this can be used directly at the type level:

```mojo
comptime result = ZippedDivideLayout[type_of(my_layout), tile.Ts]()
```

Parameters:
    LayoutType: The input layout type.
    tile: Shape types of the tile used to divide the layout.
"""


def _shape_div(a: Int, b: Int) -> Int:
    """Divides `a` by `b` when `b` divides it, else returns 1 (`a` divides
    `b`): CuTe's `shape_div` on static values."""
    if a % b == 0:
        return a // b
    return 1


def _compose_leaf[
    AS: TypeList[Trait=CoordLike, ...],
    AD: TypeList[Trait=CoordLike, ...],
    s: Int,
    d: Int,
    i: Int,
    what: Int,
]() -> Int:
    """Composes a flat static layout `AS:AD` with one leaf `s:d`.

    The leaf walks `AS:AD`'s domain in colexicographic order, so it splits
    into one result leaf per mode of A it crosses. This is the integral case
    of CuTe's `composition_impl`. `what` selects the
    answer: 0 for the number of result leaves, 1 for leaf `i`'s shape, 2
    for its stride.
    """
    if d == 0:
        if what == 0:
            return 1
        return s if what == 1 else 0
    var n = 0
    var rest_shape = s
    var rest_stride = d
    var shape_i = 1
    var stride_i = 0
    comptime for k in range(AS.length - 1):
        var cs = AS[k].static_value
        var cd = AD[k].static_value
        var next_shape = _shape_div(cs, rest_stride)
        var next_stride = _shape_div(rest_stride, cs)
        if next_shape != 1 and rest_shape != 1:
            var new_shape = min(next_shape, rest_shape)
            if n == i:
                shape_i = new_shape
                stride_i = rest_stride * cd
            n += 1
            rest_shape = _shape_div(rest_shape, new_shape)
        rest_stride = next_stride
    if rest_shape != 1 or n == 0:
        if n == i:
            shape_i = rest_shape
            stride_i = rest_stride * AD[AS.length - 1].static_value
        n += 1
    if what == 0:
        return n
    return shape_i if what == 1 else stride_i


comptime _ComposedPiece[
    AS: TypeList[Trait=CoordLike, ...],
    AD: TypeList[Trait=CoordLike, ...],
    s: Int,
    d: Int,
    what: Int,
    k: Int,
]: CoordLike = ComptimeInt[_compose_leaf[AS, AD, s, d, k, what]()]


comptime _ComposedLeaf[
    AS: TypeList[Trait=CoordLike, ...],
    AD: TypeList[Trait=CoordLike, ...],
    s: Int,
    d: Int,
    what: Int,
]: CoordLike = _AsMode[
    TypeList.Tabulate[
        Trait=CoordLike,
        _compose_leaf[AS, AD, s, d, 0, 0](),
        _ComposedPiece[AS, AD, s, d, what, _],
    ]()
]
"""`AS:AD` composed with one leaf `s:d` of B: a scalar when the leaf stays in
one mode of A, else a tuple of the pieces it splits into."""


comptime _ComposedLeafTabulator[
    A: TensorLayout,
    B: TensorLayout,
    what: Int,
    j: Int,
]: CoordLike = _ComposedLeaf[
    _CoalescedShapeTypes[A._shape_types, A._stride_types],
    _CoalescedStrideTypes[A._shape_types, A._stride_types],
    _Flattened[*B._shape_types][j].static_value,
    _Flattened[*B._stride_types][j].static_value,
    what,
]


comptime ComposedLayout[A: TensorLayout, B: TensorLayout] = Layout[
    _Renest[
        TypeList.Tabulate[
            Trait=CoordLike,
            _Flattened[*B._shape_types].length,
            _ComposedLeafTabulator[A, B, 1, _],
        ](),
        *B._shape_types,
    ],
    _Renest[
        TypeList.Tabulate[
            Trait=CoordLike,
            _Flattened[*B._shape_types].length,
            _ComposedLeafTabulator[A, B, 2, _],
        ](),
        *B._shape_types,
    ],
]
"""Type alias for the result of `composition`: `A` after `B`.

`B` maps its coordinates to a linear index into `A`'s domain, read in
colexicographic order (the first mode fastest), and the result maps `B`'s
coordinates through `A`. As in CuTe, `A` is coalesced first and the result
keeps `B`'s nesting: each leaf of `B` becomes a scalar mode when it stays
inside one mode of `A`, else a tuple of the pieces it splits into. For
example, `(6, 2):(8, 2)` after `(4, 3):(3, 1)` is `((2, 2), 3):((24, 2), 8)`.

Both layouts must be fully static.

Parameters:
    A: The outer layout, applied second.
    B: The inner layout, applied first.
"""


def composition[
    A: TensorLayout, B: TensorLayout, //
](a: A, b: B) -> ComposedLayout[A, B]:
    """Composes two static layouts: the result maps `B`'s coordinates
    through `B`, then through `A`.

    This is CuTe's `composition`. A thread-value layout composed after an
    operand's layout gives, per thread, the operand offsets of its values.

    Parameters:
        A: The outer layout's type.
        B: The inner layout's type.

    Args:
        a: The outer layout, applied second.
        b: The inner layout, applied first.

    Returns:
        The composed layout, with `B`'s nesting.

    Constraints:
        Both layouts are fully static, and `B`'s image lies in `A`'s domain.
    """
    comptime assert (
        A.all_dims_known and B.all_dims_known
    ), "composition needs fully static layouts"
    comptime assert (
        B.static_cosize <= A.static_product
    ), "composition: B's image exceeds A's domain"
    return {}


comptime _ModeLeaves[Mode: CoordLike] = _Flattened[Mode]
"""The leaves of one layout mode, in order. A scalar mode is its own leaf."""

comptime _AsMode[Leaves: TypeList[Trait=CoordLike, ...]]: CoordLike = (
    Leaves[0] if Leaves.length == 1 else Coord[*Leaves]
)
"""A mode made of `Leaves`: the leaf itself when there is one, else a tuple."""


# ===----------------------------------------------------------------------=== #
# Nested tiles (TileTensor.tile)
#
# A nested mode `(s0, s1, ...):(d0, d1, ...)` is tiled first leaf first, like
# `crd2idx`: a tile of `t` elements keeps the leading leaves whose extents
# multiply to `t`, the last one possibly cut short, with their strides.
# ===----------------------------------------------------------------------=== #


comptime _PrefixProductReducer[
    j: Int, Prev: Int, Element: CoordLike, list_idx: Int
]: Int = Prev * Element.static_value if list_idx < j else Prev

comptime _LeafPrefixProduct[
    Leaves: TypeList[Trait=CoordLike, ...], j: Int
]: Int = Leaves.reduce_idx[1, _PrefixProductReducer[j, ...]]
"""The product of the extents of the leaves before leaf `j`."""

comptime _KeptLeafReducer[
    Leaves: TypeList[Trait=CoordLike, ...],
    size: Int,
    Prev: Int,
    Element: CoordLike,
    list_idx: Int,
]: Int = Prev + 1 if Prev == list_idx and (
    list_idx == 0 or _LeafPrefixProduct[Leaves, list_idx] < size
) else Prev

comptime _TileKeptLeaves[
    Leaves: TypeList[Trait=CoordLike, ...], size: Int
]: Int = Leaves.reduce_idx[0, _KeptLeafReducer[Leaves, size, ...]]
"""How many leading leaves of a nested mode a tile of `size` elements spans.
Built from reductions rather than a function call, so that `where` clauses
on the result can evaluate it."""

comptime _TileShapeLeaf[
    Leaves: TypeList[Trait=CoordLike, ...], size: Int, j: Int
]: CoordLike = (
    ComptimeInt[size // _LeafPrefixProduct[Leaves, j]] if j
    == _TileKeptLeaves[Leaves, size] - 1 else Leaves[j]
)

comptime _NestedTileModeShape[ShapeMode: CoordLike, size: Int]: CoordLike = (
    _AsMode[
        TypeList.Tabulate[
            Trait=CoordLike,
            _TileKeptLeaves[_ModeLeaves[ShapeMode], size],
            _TileShapeLeaf[_ModeLeaves[ShapeMode], size, _],
        ]()
    ]
)

comptime _NestedTileModeStride[
    ShapeMode: CoordLike, StrideMode: CoordLike, size: Int
]: CoordLike = _AsMode[
    _ModeLeaves[StrideMode].Slice[
        0, _TileKeptLeaves[_ModeLeaves[ShapeMode], size]
    ]()
]

comptime _NestedTileShapeTabulator[
    ParentLayoutType: TensorLayout,
    TileShape: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: CoordLike = (
    _NestedTileModeShape[
        ParentLayoutType._shape_types[idx], TileShape[idx].static_value
    ] if ParentLayoutType._shape_types[idx].is_tuple else TileShape[idx]
)

comptime _NestedTileStrideTabulator[
    ParentLayoutType: TensorLayout,
    TileShape: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: CoordLike = (
    _NestedTileModeStride[
        ParentLayoutType._shape_types[idx],
        ParentLayoutType._stride_types[idx],
        TileShape[idx].static_value,
    ] if ParentLayoutType._shape_types[
        idx
    ].is_tuple else ParentLayoutType._stride_types[
        idx
    ]
)


# ===----------------------------------------------------------------------=== #
# Blocked Product
# ===----------------------------------------------------------------------=== #

comptime _BlockedProductShapeTabulator[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    idx: Int,
]: CoordLike = Coord[
    BlockLayoutType._shape_types[idx],
    TilerLayoutType._shape_types[idx],
]

comptime _BlockedProductShapeTypes[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
] = TypeList.Tabulate[
    Trait=CoordLike,
    BlockLayoutType._stride_types.length,
    _BlockedProductShapeTabulator[
        BlockLayoutType,
        TilerLayoutType,
        ...,
    ],
]()

comptime _BlockSize[L: TensorLayout]: Int = Coord[
    *L._shape_types
].static_product if Coord[*L._shape_types].all_dims_known else -1
"""The number of elements in `L`, or -1 when a shape extent is runtime.
`static_product` alone multiplies the -1 of each runtime extent."""

comptime _ScaleLeaf[factor: Int, T: CoordLike]: CoordLike = ComptimeInt[
    T.static_value * factor
] if T.is_static_value and factor != -1 else Scalar[T.DTYPE]
"""`T` times `factor`, or a runtime scalar when either is unknown (-1)."""

comptime _ScaledMode[Mode: CoordLike, factor: Int]: CoordLike = TypeList[
    _MapLeaves[_ScaleLeaf[factor, _], Mode]
]()[0]
"""`Mode` with every leaf multiplied by `factor`, at any depth."""

comptime _ScaledModeTabulator[
    Modes: TypeList[Trait=CoordLike, ...], factor: Int, idx: Int
]: CoordLike = _ScaledMode[Modes[idx], factor]

comptime _BlockedProductStrideTabulator[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    block_cosize: Int,
    idx: Int,
]: CoordLike = Coord[
    BlockLayoutType._stride_types[idx],
    _ScaledMode[TilerLayoutType._stride_types[idx], block_cosize],
]

comptime _BlockedProductStrideTypes[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
] = TypeList.Tabulate[
    Trait=CoordLike,
    BlockLayoutType._stride_types.length,
    _BlockedProductStrideTabulator[
        BlockLayoutType,
        TilerLayoutType,
        _BlockSize[BlockLayoutType],
        ...,
    ],
]()

comptime _CoalescedBlockedShapeTabulator[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    block_cosize: Int,
    idx: Int,
]: CoordLike = ComptimeInt[
    # Coalesce: merge into flat ComptimeInt[block_s * tiler_s].
    BlockLayoutType._shape_types[idx].static_value
    * TilerLayoutType._shape_types[idx].static_value
] if _can_coalesce_blocked_mode[
    BlockLayoutType, TilerLayoutType, block_cosize, idx
] else Coord[  # No coalesce: keep nested Coord[*(block_s, tiler_s)].
    BlockLayoutType._shape_types[idx],
    TilerLayoutType._shape_types[idx],
]


comptime _CoalescedBlockedProductShapeTypes[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
] = TypeList.Tabulate[
    Trait=CoordLike,
    BlockLayoutType._shape_types.length,
    _CoalescedBlockedShapeTabulator[
        BlockLayoutType,
        TilerLayoutType,
        _BlockSize[BlockLayoutType],
        ...,
    ],
]()


comptime _CoalescedBlockedStrideTabulator[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    block_cosize: Int,
    idx: Int,
]: CoordLike = BlockLayoutType._stride_types[idx] if _can_coalesce_blocked_mode[
    # Coalesce: stride is the inner (block) stride.
    BlockLayoutType,
    TilerLayoutType,
    block_cosize,
    idx,
] else Coord[
    # No coalesce: keep nested Coord[*(block_d, outer_d)].
    BlockLayoutType._stride_types[idx],
    _ScaledMode[TilerLayoutType._stride_types[idx], block_cosize],
]

comptime _CoalescedBlockedProductStrideTypes[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
] = TypeList.Tabulate[
    Trait=CoordLike,
    BlockLayoutType._stride_types.length,
    _CoalescedBlockedStrideTabulator[
        BlockLayoutType,
        TilerLayoutType,
        _BlockSize[BlockLayoutType],
        ...,
    ],
]()

comptime BlockedProductLayout[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    coalesce_output: Bool = False,
] = Layout[
    TypeList[
        _CoalescedBlockedProductShapeTypes[BlockLayoutType, TilerLayoutType]
        .values if coalesce_output else _BlockedProductShapeTypes[
            BlockLayoutType, TilerLayoutType
        ]
        .values
    ](),
    TypeList[
        _CoalescedBlockedProductStrideTypes[BlockLayoutType, TilerLayoutType]
        .values if coalesce_output else _BlockedProductStrideTypes[
            BlockLayoutType, TilerLayoutType
        ]
        .values
    ](),
]
"""Type alias for blocked product layout.

Creates a hierarchical layout by combining a block (inner) layout with a
tiler (outer) layout. The result zips corresponding dimensions so that
each mode ``i`` pairs ``block[i]`` with ``tiler[i]``:

- ``shape[i]  = (block.shape[i],  tiler.shape[i])``
- ``stride[i] = (block.stride[i], block.cosize * tiler.stride[i])``

When ``coalesce_output`` is True, contiguous inner/outer pairs per mode
are merged into flat dimensions (``block_shape[i] * block_stride[i] ==
outer_stride[i]``). This corresponds to the old
``blocked_product(..., coalesce_output=True)`` with ``keep_rank=True``.

For fully-static layouts, this can be used directly at the type level:

```mojo
comptime result = BlockedProductLayout[type_of(block), type_of(tiler)]()
comptime coalesced = BlockedProductLayout[
    type_of(block), type_of(tiler), coalesce_output=True
]()
```

Parameters:
    BlockLayoutType: The inner block layout type.
    TilerLayoutType: The outer tiler layout type.
    coalesce_output: Whether to coalesce contiguous modes. Default is False.
"""


comptime _can_coalesce_blocked_mode[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    block_cosize: Int,
    idx: Int,
]: Bool = (
    not BlockLayoutType._shape_types[idx].is_tuple
    and not TilerLayoutType._shape_types[idx].is_tuple
    and block_cosize != -1
    and BlockLayoutType._stride_types[idx].is_static_value
    and TilerLayoutType._stride_types[idx].is_static_value
    and _can_coalesce_mode[
        BlockLayoutType._shape_types[idx].static_value,
        BlockLayoutType._stride_types[idx].static_value,
        block_cosize * TilerLayoutType._stride_types[idx].static_value,
    ]
)
"""Whether mode `idx` of a blocked product merges into one leaf. Only a static
mode whose block and tiler parts are both scalars can merge."""


comptime _can_coalesce_mode[
    block_shape: Int, block_stride: Int, outer_stride: Int
] = block_shape * block_stride == outer_stride
"""Check if a blocked-product mode can be coalesced.

A mode can be coalesced when the inner (block) elements are contiguous
with the outer (tiler) elements, i.e., ``block_shape * block_stride ==
outer_stride``.

Args:
    block_shape: The block shape for this mode.
    block_stride: The block stride for this mode.
    outer_stride: The outer stride (``block.cosize * tiler.stride``)
        for this mode.

Returns:
    True if the mode can be merged into a single flat dimension.
"""


def blocked_product[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    //,
](block: BlockLayoutType, tiler: TilerLayoutType) -> BlockedProductLayout[
    BlockLayoutType, TilerLayoutType
]:
    """Creates a blocked layout by combining a block and tiler layout.

    This function creates a hierarchical blocked layout where each element
    of the tiler layout is replaced by a block. This is useful for creating
    tiled layouts for efficient cache utilization.

    Parameters:
        BlockLayoutType: The type of the block layout.
        TilerLayoutType: The type of the tiler layout.

    Args:
        block: The inner layout defining the structure of each tile.
        tiler: The outer layout defining the arrangement of tiles.

    Returns:
        A new layout representing the blocked structure.

    Example:

    ```mojo
    from layout.layout import row_major, blocked_product

    # Create a 2x2 block layout
    var block = row_major[2, 2]()
    # Create a 2x3 tiler (2 rows, 3 cols of blocks)
    var tiler = row_major[2, 3]()
    # Create blocked layout
    var blocked = blocked_product(block, tiler)
    # Result: shape ((2,2), (2,3)), stride ((2,12), (1,4))
    ```
    """
    comptime block_size = _BlockSize[BlockLayoutType]
    comptime OuterStrideTypes = TypeList.Tabulate[
        Trait=CoordLike,
        TilerLayoutType.rank,
        _ScaledModeTabulator[TilerLayoutType._stride_types, block_size, _],
    ]()
    comptime FlatOuterStrideTypes = _Flattened[*OuterStrideTypes]

    var inner_shape = block.shape_coord()
    var inner_stride = block.stride_coord()
    var outer_shape = tiler.shape_coord()

    # outer stride = block size * tiler stride, on every leaf.
    var tiler_stride = tiler.stride_coord().flatten()
    var flat_outer_stride = Coord[*FlatOuterStrideTypes]()

    comptime for j in range(FlatOuterStrideTypes.length):
        comptime if not FlatOuterStrideTypes[j].is_static_value:
            Pointer(to=flat_outer_stride[j]).write(
                rebind[FlatOuterStrideTypes[j]](
                    Scalar[FlatOuterStrideTypes[j].DTYPE](
                        Int(tiler_stride[j])
                        * Int(block.shape_coord().product())
                    )
                )
            )

    var outer_stride = _unflatten[OuterStrideTypes](flat_outer_stride)

    # Zip per dimension: mode i = (block[i], tiler[i])
    comptime ResultType = BlockedProductLayout[BlockLayoutType, TilerLayoutType]
    var result_shape = Coord[*ResultType._shape_types]()
    var result_stride = Coord[*ResultType._stride_types]()

    comptime for i in range(inner_shape.rank):
        Pointer(to=result_shape[i]).write(
            rebind[ResultType._shape_types[i]](
                Coord(inner_shape[i], outer_shape[i])
            )
        )
        Pointer(to=result_stride[i]).write(
            rebind[ResultType._stride_types[i]](
                Coord(inner_stride[i], outer_stride[i])
            )
        )

    return Layout(result_shape, result_stride)


def blocked_product[
    BlockLayoutType: TensorLayout,
    TilerLayoutType: TensorLayout,
    //,
    *,
    coalesce_output: Bool,
](block: BlockLayoutType, tiler: TilerLayoutType) -> BlockedProductLayout[
    BlockLayoutType, TilerLayoutType, coalesce_output
]:
    """Creates a blocked layout with optional output coalescing.

    This overload accepts a ``coalesce_output`` keyword parameter.  When
    True, contiguous inner/outer dimension pairs are merged into flat
    dimensions, reducing the layout rank where possible.

    Parameters:
        BlockLayoutType: The type of the block layout.
        TilerLayoutType: The type of the tiler layout.
        coalesce_output: When True, merge contiguous inner/outer pairs.

    Args:
        block: The inner layout defining the structure of each tile.
        tiler: The outer layout defining the arrangement of tiles.

    Returns:
        A new layout representing the blocked structure, coalesced if
        requested.

    Constraints:
        The block and the tiler must be fully static.

    Example:

    ```mojo
    from layout.layout import row_major, blocked_product

    var block = row_major[4]()
    var tiler = row_major[3]()
    # Coalesced: shape (12,), stride (1,) instead of ((4,), (3,))
    var coalesced = blocked_product[coalesce_output=True](block, tiler)
    ```
    """
    # The result is built from its type alone, so a runtime extent or stride
    # would read as 0.
    comptime assert (
        BlockLayoutType.all_dims_known and TilerLayoutType.all_dims_known
    ), "blocked_product: coalesce_output needs a fully static block and tiler"
    return BlockedProductLayout[
        BlockLayoutType, TilerLayoutType, coalesce_output
    ]()


# ===----------------------------------------------------------------------=== #
# Upcast / Downcast
# ===----------------------------------------------------------------------=== #


def _comptime_shape_div(a: Int, b: Int) -> Int:
    """Compile-time shape_div: ``a // b`` if divisible, else ``signum(a * b)``.

    This mirrors the int-int case of the legacy ``shape_div`` function.
    Used by the upcast type-level reducers to compute result types.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        ``a // b`` when ``a`` is evenly divisible by ``b``, otherwise
        1 if ``a * b > 0`` else -1.
    """
    if a % b == 0:
        return a // b
    return 1 if a * b > 0 else -1


comptime _UpcastStrideReducer[
    factor: Int,
    coord: CoordLike,
]: CoordLike = ComptimeInt[
    _comptime_shape_div(coord.static_value, factor)
] if coord.is_static_value else Scalar[
    coord.DTYPE
]
"""Computes the type for each upcast stride dimension.

For a compile-time stride ``d``, the result type is
``ComptimeInt[shape_div(d, factor)]``. For a runtime stride, the result
is ``Scalar``.
"""


comptime _UpcastStrideTypes[
    factor: Int,
    stride_types: TypeList[Trait=CoordLike, ...],
] = stride_types.Map[_UpcastStrideReducer[factor, _]]()
"""The stride types after upcast by ``factor``."""


comptime _UpcastShapeTabulator[
    factor: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: CoordLike = ComptimeInt[
    _comptime_shape_div(
        shape_types[idx].static_value,
        _comptime_shape_div(factor, stride_types[idx].static_value),
    )
] if shape_types[
    idx
].is_static_value and stride_types[
    idx
].is_static_value else Scalar[
    shape_types[idx].DTYPE
]
"""Computes the type for each upcast shape dimension.

For compile-time shape ``s`` and stride ``d``, the result type is
``ComptimeInt[shape_div(s, shape_div(factor, d))]``. When either is
runtime, the result is ``Scalar``.
"""


comptime _UpcastShapeTypes[
    factor: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
] = TypeList.Tabulate[
    Trait=CoordLike,
    shape_types.length,
    _UpcastShapeTabulator[factor, shape_types, stride_types, ...],
]()
"""The shape types after upcast by ``factor``."""


comptime UpcastLayout[
    LayoutType: TensorLayout,
    factor: Int,
] = Layout[
    _Renest[
        _UpcastShapeTypes[
            factor,
            _Flattened[*LayoutType._shape_types],
            _Flattened[*LayoutType._stride_types],
        ],
        *LayoutType._shape_types,
    ],
    _Renest[
        _UpcastStrideTypes[factor, _Flattened[*LayoutType._stride_types]],
        *LayoutType._stride_types,
    ],
]
"""Type alias for the result of `upcast`.

Fuses ``factor`` consecutive elements per leaf dimension, producing a
layout with coarser granularity and the same nesting. For fully-static
layouts, this can be used
directly at the type level without calling `upcast`:

```mojo
comptime result = UpcastLayout[type_of(my_layout), 2]()
```

Parameters:
    LayoutType: The input layout type.
    factor: The number of consecutive elements to fuse.
"""


@inline(.nodebug)
def _runtime_shape_div(a: Int, b: Int) -> Int:
    """Runtime shape_div: ``a // b`` if divisible, else ``signum(a * b)``.

    Runtime counterpart of ``_comptime_shape_div``, used in the ``upcast``
    function body for dimensions whose values are only known at runtime.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        ``a // b`` when ``a`` is evenly divisible by ``b``, otherwise
        1 if ``a * b > 0`` else -1.
    """
    if a % b == 0:
        return a // b
    return 1 if a * b > 0 else -1


def upcast[
    LayoutType: TensorLayout, factor: Int, //
](layout: LayoutType) -> UpcastLayout[LayoutType, factor]:
    """Fuses consecutive elements in a layout to create a coarser layout.

    This is useful for converting between different data type granularities.
    For example, if a layout describes byte-level offsets and you want to
    treat every 2 bytes as one ``bf16`` element, use ``upcast[2](layout)``.

    For each leaf dimension, at any depth, with shape ``s`` and stride ``d``:
    - ``new_stride = shape_div(d, factor)``
    - ``new_shape  = shape_div(s, shape_div(factor, d))``

    where ``shape_div(a, b)`` returns ``a // b`` if ``a`` is divisible by
    ``b``, otherwise ``signum(a * b)`` (i.e., 1 for positive values).

    Parameters:
        LayoutType: The type of the input layout.
        factor: The number of consecutive elements to fuse into one.

    Args:
        layout: The layout to upcast.

    Returns:
        A new layout with adjusted shape and stride for the coarser
        granularity.

    Example:

    ```mojo
    from layout.layout import row_major, upcast

    # 4x8 row-major, strides (8, 1)
    var layout = row_major[4, 8]()
    # Upcast by 2: treat pairs as single elements
    var coarser = upcast[factor=2](layout)
    # Result: shape (4, 4), strides (4, 1)
    ```
    """
    comptime ResultType = UpcastLayout[LayoutType, factor]
    comptime FlatShapeTypes = _Flattened[*LayoutType._shape_types]
    comptime FlatStrideTypes = _Flattened[*LayoutType._stride_types]
    comptime NewShapeTypes = _UpcastShapeTypes[
        factor, FlatShapeTypes, FlatStrideTypes
    ]
    comptime NewStrideTypes = _UpcastStrideTypes[factor, FlatStrideTypes]

    var shape = layout.shape_coord().flatten()
    var stride = layout.stride_coord().flatten()
    var new_shape = Coord[*NewShapeTypes]()
    var new_stride = Coord[*NewStrideTypes]()

    comptime for i in range(FlatShapeTypes.length):
        # new_stride[i] = shape_div(stride[i], factor).
        comptime if not NewStrideTypes[i].is_static_value:
            Pointer(to=new_stride[i]).write(
                rebind[NewStrideTypes[i]](
                    Scalar[NewStrideTypes[i].DTYPE](
                        _runtime_shape_div(Int(stride[i]), factor)
                    )
                )
            )
        # new_shape[i] = shape_div(shape[i], shape_div(factor, stride[i])).
        comptime if not NewShapeTypes[i].is_static_value:
            Pointer(to=new_shape[i]).write(
                rebind[NewShapeTypes[i]](
                    Scalar[NewShapeTypes[i].DTYPE](
                        _runtime_shape_div(
                            Int(shape[i]),
                            _runtime_shape_div(factor, Int(stride[i])),
                        )
                    )
                )
            )

    return Layout(
        _unflatten[ResultType._shape_types](new_shape),
        _unflatten[ResultType._stride_types](new_stride),
    )


# ===----------------------------------------------------------------------=== #
# Coalesce
# ===----------------------------------------------------------------------=== #


def _coalesce_mode[
    S: TypeList[Trait=CoordLike, ...],
    D: TypeList[Trait=CoordLike, ...],
    k: Int,
    what: Int,
]() -> Int:
    """Coalesces the flat static layout `S:D` and answers for its mode `k`.

    Leaves of extent 1 are dropped, and a leaf whose stride is the extent
    times the stride of the leaf before it merges into that leaf's mode.
    `what` selects the answer: 0 for the number of modes, 1 for mode `k`'s
    shape, 2 for its stride. A layout with no leaf above extent 1 coalesces
    to `1:0`.
    """
    var count = 0
    var shape = 1
    var stride = 0
    var shape_k = 1
    var stride_k = 0
    comptime for i in range(S.length):
        comptime s = S[i].static_value
        comptime d = D[i].static_value
        if s != 1:
            if count > 0 and shape * stride == d:
                shape *= s
            else:
                count += 1
                shape = s
                stride = d
            if count - 1 == k:
                shape_k = shape
                stride_k = stride
    if what == 0:
        return max(count, 1)
    return shape_k if what == 1 else stride_k


comptime _CoalescedModeTabulator[
    S: TypeList[Trait=CoordLike, ...],
    D: TypeList[Trait=CoordLike, ...],
    what: Int,
    k: Int,
]: CoordLike = ComptimeInt[_coalesce_mode[S, D, k, what]()]


comptime _CoalescedTypes[
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
    what: Int,
] = TypeList.Tabulate[
    Trait=CoordLike,
    _coalesce_mode[_Flattened[*shape_types], _Flattened[*stride_types], 0, 0](),
    _CoalescedModeTabulator[
        _Flattened[*shape_types], _Flattened[*stride_types], what, _
    ],
]()

comptime _CoalescedShapeTypes[
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
] = _CoalescedTypes[shape_types, stride_types, 1]

comptime _CoalescedStrideTypes[
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
] = _CoalescedTypes[shape_types, stride_types, 2]


comptime CoalesceLayout[
    LayoutType: TensorLayout,
] = Layout[
    _CoalescedShapeTypes[LayoutType._shape_types, LayoutType._stride_types],
    _CoalescedStrideTypes[LayoutType._shape_types, LayoutType._stride_types],
]
"""Type alias for the result of `coalesce`.

Simplifies a layout by merging dimensions with contiguous strides.
Adjacent flattened dimensions where ``prev_shape * prev_stride ==
current_stride`` are combined into a single dimension.  Shape-1
dimensions are dropped.

For fully-static layouts, this can be used directly at the type level:

```mojo
comptime result = CoalesceLayout[type_of(my_layout)]()
```

Parameters:
    LayoutType: The input layout type (must have all dimensions known
        at compile time).
"""


@inline(.nodebug)
def coalesce[
    LayoutType: TensorLayout,
    //,
](layout: LayoutType) -> CoalesceLayout[LayoutType]:
    """Simplifies a layout by merging modes that are contiguous in memory.

    Iterates over the flattened modes (shape, stride pairs) and:

    1. Skips shape-1 modes.
    2. Merges a mode into the previous one when
       ``prev_shape * prev_stride == current_stride`` (contiguous).
    3. Otherwise starts a new mode.

    The result is the simplest layout that maps coordinates to the same
    linear offsets as the original. A generalized column-major layout
    (where strides increase left to right) coalesces to 1 dimension.

    Parameters:
        LayoutType: The type of the input layout.

    Args:
        layout: The layout to coalesce.

    Returns:
        A new layout with contiguous dimensions merged.

    Example:

    ```mojo
    from layout.layout import Layout, coalesce, col_major, Idx

    # A column-major 2x4 layout has contiguous strides -> coalesces to 1D
    var layout = col_major[2, 4]()  # shape (2, 4), stride (1, 2)
    var coalesced = coalesce(layout)  # shape (8,), stride (1,)
    ```
    """
    return CoalesceLayout[LayoutType]()


# ===--- Weakly Compatible ---=== #
# Structural compatibility between a layout shape and a coordinate. A scalar
# coord is always compatible. A tuple coord requires the shape to be a tuple
# of the same length, with all element pairs compatible. A
# `#kgen.type_tree.rec` over the coord tree turns each coord node into a
# predicate on the shape node at the same position.


comptime _ShapePredicate = __generator_type[Shape: CoordLike] Bool


comptime _BoolIsTrue[a: Bool]: Bool = a


comptime _WCChild[
    kids: _MLIR.KGENParamListType[_ShapePredicate],
    Shapes: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: Bool = ParameterList[kids].__getitem_param__[idx][Shapes[idx]]


comptime _WCNode[
    C: CoordLike,
    kids: _MLIR.KGENParamListType[_ShapePredicate],
    Shape: CoordLike,
]: Bool = (
    True if not C.is_tuple else (
        False if not Shape.is_tuple
        or Shape.ParamListType.length
        != ParameterList[kids]
        .length else ParameterList.Tabulate[
            ParameterList[kids].length,
            _WCChild[kids, Shape.ParamListType, _],
        ]()
        .all[_BoolIsTrue]()
    )
)


comptime _WCStep[
    C: CoordLike, kids: _MLIR.KGENParamListType[_ShapePredicate]
]: _ShapePredicate = _WCNode[C, kids, ...]


comptime _WeaklyCompatible[
    layout_types: TypeList[Trait=CoordLike, ...],
    coord_types: TypeList[Trait=CoordLike, ...],
] = __mlir_attr[
    `#kgen.type_tree.rec<`,
    CoordLike,
    `, `,
    _WCStep[...],
    `, `,
    Coord[*coord_types],
    `> : `,
    _ShapePredicate,
][
    Coord[*layout_types]
]


comptime WeaklyCompatible[
    L: TensorLayout,
    C: TypeList[Trait=CoordLike, ...],
] = _WeaklyCompatible[L._shape_types, C]
"""Check structural compatibility between a layout's shape and coordinate types.

Returns ``True`` if compatible, ``False`` otherwise.  A scalar coordinate
element is always compatible.  A tuple coordinate element requires the
corresponding layout shape element to also be a tuple of the same length,
with all sub-elements recursively compatible, at any depth.

Parameters:
    L: The layout type whose shape structure is checked.
    C: The coordinate element types to check against.
"""


# ===----------------------------------------------------------------------=== #
# Layout Printing Utilities
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _print_layout(layout: Layout):
    """Prints a 2D layout to the standard output.

    This function visualizes a 2D layout by printing a formatted table showing
    the memory indices for each logical coordinate.

    Args:
        layout: The 2D layout to print.
    """
    comptime assert layout.rank == 2, "_print_layout only supports 2D layouts"
    print(layout)
    var stdout = std.sys.stdout
    _format_layout(layout, stdout)


@inline(.nodebug)
def _dim_size[T: CoordLike](dim: T) -> Int:
    """Returns the element count for a single layout dimension.

    For scalar CoordLike types (ComptimeInt, Scalar), returns the value.
    For nested Coord types, returns the product of all sub-elements.
    """
    comptime if T.is_tuple:
        comptime sub_rank = T.__len__()
        var t = dim.tuple()
        var result: Int = 1
        comptime for j in range(sub_rank):
            result *= _dim_size(t[j])
        return result
    else:
        return Int(dim)


@inline(.never)
def _format_layout[W: Writer](layout: Layout, mut writer: W):
    """Formats a 2D layout as a table and writes it to the specified writer.

    This function creates a visual representation of a 2D layout as a table
    showing the memory indices for each logical coordinate.

    Parameters:
        W: Type parameter representing a Writer implementation.

    Args:
        layout: The 2D layout to format.
        writer: The writer to output the formatted layout to.
    """
    comptime assert layout.rank == 2, "_format_layout only supports 2D layouts"

    def _write_divider(column_count: Int, cell_width: Int) {mut writer}:
        for _ in range(column_count):
            writer.write("+")
            for _ in range(cell_width):
                writer.write("-")
        writer.write("+\n")

    var rows = _dim_size(layout.shape[0]())
    var cols = _dim_size(layout.shape[1]())
    # maximum column width is based on the width of the longest label plus 2 spaces
    var idx_width = String(layout.cosize()).byte_length() + 2

    # Print column labels
    writer.write("    ")
    for n in range(cols):
        writer.write("  ")
        n.write_padded(writer, width=idx_width - 2)

        if n + 1 != cols:
            writer.write(" ")

    writer.write("\n")

    for m in range(rows):
        writer.write("    ")
        _write_divider(cols, idx_width)

        # Print row label
        m.write_padded(writer, width=2)
        writer.write("  ")

        for n in range(cols):
            writer.write("| ")
            Int(layout(Coord(m, n))).write_padded(
                writer,
                width=idx_width - 2,
            )
            writer.write(" ")
        writer.write("|\n")

    writer.write("    ")

    # Write the final horizontal dividing line
    _write_divider(cols, idx_width)
