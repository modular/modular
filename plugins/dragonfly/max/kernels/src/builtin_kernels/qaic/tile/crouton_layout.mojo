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
"""Define nested TileTensor layouts for Dragonfly Crouton storage.

`CroutonAtomLayout` describes the packed shape and strides inside one 2 KiB
Crouton. `CroutonLayout` and `DynamicCroutonLayout` add the row and column
grid around that atom. The layouts map logical matrix coordinates to physical
storage; packing and HMX operand conversion live in `crouton_convert`.
"""

from std.math import ceildiv
from std.sys import size_of
from std.utils.coord import ComptimeInt, Coord
from layout.layout import Layout, TensorLayout


# ===----------------------------------------------------------------------=== #
# Public model
# ===----------------------------------------------------------------------=== #


comptime CROUTON_TILE_BYTES: Int = 2048
"""Number of bytes occupied by one physical Crouton tile."""

comptime CROUTON_DEPTH: Int = 32
"""Number of depth channels in one D32 Crouton tile."""

comptime CROUTON_SUBTILE_BYTES: Int = 4
"""Number of bytes interleaved across rows in spatial-major storage."""


@fieldwise_init
struct CroutonOrder(Copyable, Equatable, TrivialRegisterPassable):
    """Element order within one crouton tile."""

    comptime SPATIAL_MAJOR = Self(0)
    comptime CHANNEL_MAJOR = Self(1)

    var _value: UInt8

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


@fieldwise_init
struct CroutonGridOrder(Copyable, Equatable, TrivialRegisterPassable):
    """Order in which crouton tiles are stored in a matrix grid."""

    comptime ROW_MAJOR = Self(0)
    comptime COLUMN_MAJOR = Self(1)

    var _value: UInt8

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


# ===----------------------------------------------------------------------=== #
# Tile geometry
# ===----------------------------------------------------------------------=== #


comptime _CroutonTileRows[dtype: DType]: Int = (
    CROUTON_TILE_BYTES // (CROUTON_DEPTH * size_of[dtype]())
)

comptime _CroutonRowGroup[
    dtype: DType, order: CroutonOrder
]: Int = 1 if order == CroutonOrder.CHANNEL_MAJOR else (
    CROUTON_SUBTILE_BYTES // size_of[dtype]()
)

comptime _CroutonTileElements[dtype: DType]: Int = (
    CROUTON_TILE_BYTES // size_of[dtype]()
)


def _crouton_row_tile_count[dtype: DType, rows: Int]() -> Int:
    """Returns the number of row tiles that cover the static row extent."""
    comptime tile_rows = _CroutonTileRows[dtype]
    comptime assert rows > 0, "crouton rows must be positive"
    return ceildiv(rows, tile_rows)


def _crouton_column_tile_count[cols: Int]() -> Int:
    """Returns the number of column tiles that cover the static column
    extent."""
    comptime assert cols > 0, "crouton columns must be positive"
    return ceildiv(cols, CROUTON_DEPTH)


comptime _CroutonRowTileCount[dtype: DType, rows: Int]: Int = (
    _crouton_row_tile_count[dtype, rows]()
)

comptime _CroutonColumnTileCount[cols: Int]: Int = (
    _crouton_column_tile_count[cols]()
)

comptime _CroutonRowTileStride[
    dtype: DType, cols: Int, grid_order: CroutonGridOrder
]: Int = (
    _CroutonTileElements[dtype] * _CroutonColumnTileCount[cols] if grid_order
    == CroutonGridOrder.ROW_MAJOR else _CroutonTileElements[dtype]
)

comptime _CroutonColumnTileStride[
    dtype: DType, rows: Int, grid_order: CroutonGridOrder
]: Int = (
    _CroutonTileElements[dtype] if grid_order
    == CroutonGridOrder.ROW_MAJOR else _CroutonTileElements[dtype]
    * _CroutonRowTileCount[dtype, rows]
)

# ===----------------------------------------------------------------------=== #
# Layout types
# ===----------------------------------------------------------------------=== #


comptime CroutonAtomLayout[
    dtype: DType,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
] = Layout[
    shape_types=Coord[
        Coord[
            ComptimeInt[_CroutonRowGroup[dtype, order]],
            ComptimeInt[
                _CroutonTileRows[dtype] // _CroutonRowGroup[dtype, order]
            ],
        ],
        ComptimeInt[CROUTON_DEPTH],
    ].Ts,
    stride_types=Coord[
        Coord[
            ComptimeInt[1],
            ComptimeInt[CROUTON_DEPTH * _CroutonRowGroup[dtype, order]],
        ],
        ComptimeInt[_CroutonRowGroup[dtype, order]],
    ].Ts,
]
"""Layout of one 2 KB crouton tile.

The logical shape is `(tile_rows, 32)`. The nested first mode decomposes a
logical row into `(row % row_group, row // row_group)`, allowing ordinary
`layout(Coord(row, channel))` calls to express the non-affine row permutation.
"""


comptime _StaticCroutonLayoutShape[
    dtype: DType, rows: Int, cols: Int, order: CroutonOrder
] = Coord[
    Coord[
        ComptimeInt[_CroutonRowGroup[dtype, order]],
        ComptimeInt[_CroutonTileRows[dtype] // _CroutonRowGroup[dtype, order]],
        ComptimeInt[_CroutonRowTileCount[dtype, rows]],
    ],
    Coord[
        ComptimeInt[CROUTON_DEPTH],
        ComptimeInt[_CroutonColumnTileCount[cols]],
    ],
].Ts

comptime _StaticCroutonLayoutStride[
    dtype: DType,
    rows: Int,
    cols: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
] = Coord[
    Coord[
        ComptimeInt[1],
        ComptimeInt[CROUTON_DEPTH * _CroutonRowGroup[dtype, order]],
        ComptimeInt[_CroutonRowTileStride[dtype, cols, grid_order]],
    ],
    Coord[
        ComptimeInt[_CroutonRowGroup[dtype, order]],
        ComptimeInt[_CroutonColumnTileStride[dtype, rows, grid_order]],
    ],
].Ts

comptime CroutonLayout[
    dtype: DType,
    rows: Int,
    cols: Int,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
    grid_order: CroutonGridOrder = CroutonGridOrder.ROW_MAJOR,
] = Layout[
    shape_types=_StaticCroutonLayoutShape[dtype, rows, cols, order],
    stride_types=_StaticCroutonLayoutStride[
        dtype, rows, cols, order, grid_order
    ],
]
"""Static matrix layout composed of a packed atom and an outer tile grid.

The first nested mode contains the atom's row permutation followed by the
row-tile coordinate. The second nested mode contains the depth coordinate
followed by the column-tile coordinate. This ordering lets TileTensor.tile
select a complete atom while preserving its inner shape and strides.
"""


comptime _DynamicCroutonShape[dtype: DType, order: CroutonOrder] = Coord[
    Coord[
        CroutonAtomLayout[dtype, order]._shape_types[0].ParamListType[0],
        CroutonAtomLayout[dtype, order]._shape_types[0].ParamListType[1],
        Int,
    ],
    Coord[CroutonAtomLayout[dtype, order]._shape_types[1], Int],
].Ts

comptime _DynamicCroutonStride[dtype: DType, order: CroutonOrder] = Coord[
    Coord[
        CroutonAtomLayout[dtype, order]._stride_types[0].ParamListType[0],
        CroutonAtomLayout[dtype, order]._stride_types[0].ParamListType[1],
        Int,
    ],
    Coord[CroutonAtomLayout[dtype, order]._stride_types[1], Int],
].Ts

comptime DynamicCroutonLayout[
    dtype: DType,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
] = Layout[
    shape_types=_DynamicCroutonShape[dtype, order],
    stride_types=_DynamicCroutonStride[dtype, order],
]
"""Runtime-sized matrix layout with a fully static Crouton atom."""


# ===----------------------------------------------------------------------=== #
# Layout contract
# ===----------------------------------------------------------------------=== #


@always_inline
def _validate_crouton_dtype[dtype: DType]():
    """Rejects element widths that cannot fill a 2 KiB Crouton tile."""
    comptime assert (
        size_of[dtype]() == 1 or size_of[dtype]() == 2
    ), "crouton layouts require one-byte or two-byte element types"


@always_inline
def _validate_crouton_order[order: CroutonOrder]():
    """Rejects invalid within-tile element orders."""
    comptime assert (
        order == CroutonOrder.SPATIAL_MAJOR
        or order == CroutonOrder.CHANNEL_MAJOR
    ), "invalid crouton element order"


@always_inline
def _validate_crouton_grid_order[grid_order: CroutonGridOrder]():
    """Rejects invalid outer-grid tile orders."""
    comptime assert (
        grid_order == CroutonGridOrder.ROW_MAJOR
        or grid_order == CroutonGridOrder.COLUMN_MAJOR
    ), "invalid crouton grid order"


@always_inline
def _validate_crouton_parameters[
    dtype: DType, order: CroutonOrder, grid_order: CroutonGridOrder
]():
    """Validates all compile-time parameters used by a Crouton layout."""
    _validate_crouton_dtype[dtype]()
    _validate_crouton_order[order]()
    _validate_crouton_grid_order[grid_order]()


@always_inline
def _crouton_grid_tile_strides[
    dtype: DType, grid_order: CroutonGridOrder
](num_row_tiles: Int, num_column_tiles: Int) -> Tuple[Int, Int]:
    """Returns row-tile and column-tile strides in elements."""
    comptime tile_elements = _CroutonTileElements[dtype]
    comptime if grid_order == CroutonGridOrder.ROW_MAJOR:
        return num_column_tiles * tile_elements, tile_elements
    return tile_elements, num_row_tiles * tile_elements


comptime _crouton_layout_row_group[
    LayoutType: TensorLayout
]: Int = LayoutType._shape_types[0].ParamListType[0].static_value
"""Number of logical rows interleaved inside one Crouton subtile."""


@always_inline
def _validate_crouton_atom[dtype: DType, LayoutType: TensorLayout]():
    """Validates the packed atom retained by a full layout or tiled view."""
    _validate_crouton_dtype[dtype]()
    comptime assert LayoutType.rank == 2, "crouton layouts must be rank 2"
    comptime assert (
        LayoutType._shape_types[0].is_tuple
        and LayoutType._stride_types[0].is_tuple
    ), "crouton row mode must retain its nested atom"
    comptime assert (
        LayoutType._shape_types[0].ParamListType.length == 2
        or LayoutType._shape_types[0].ParamListType.length == 3
    ), "crouton row mode must contain the atom and optional row grid"
    comptime assert (
        LayoutType._stride_types[0].ParamListType.length
        == LayoutType._shape_types[0].ParamListType.length
    ), "crouton row shape and stride must be congruent"

    comptime tile_rows = _CroutonTileRows[dtype]
    comptime row_group = _crouton_layout_row_group[LayoutType]
    comptime assert (
        row_group == 1 or row_group == CROUTON_SUBTILE_BYTES // size_of[dtype]()
    ), "invalid crouton row group"
    comptime assert (
        LayoutType._shape_types[0].ParamListType[0].static_value == row_group
        and LayoutType._shape_types[0].ParamListType[1].static_value
        == tile_rows // row_group
    ), "invalid crouton atom shape"
    comptime assert (
        LayoutType._stride_types[0].ParamListType[0].static_value == 1
        and LayoutType._stride_types[0].ParamListType[1].static_value
        == CROUTON_DEPTH * row_group
    ), "invalid crouton atom strides"

    comptime if LayoutType._shape_types[1].is_tuple:
        comptime assert (
            LayoutType._stride_types[1].is_tuple
            and LayoutType._shape_types[1].ParamListType.length == 2
            and LayoutType._stride_types[1].ParamListType.length == 2
        ), "crouton column mode must contain the atom and optional column grid"
        comptime assert (
            LayoutType._shape_types[1].ParamListType[0].static_value
            == CROUTON_DEPTH
            and LayoutType._stride_types[1].ParamListType[0].static_value
            == row_group
        ), "invalid crouton channel shape or stride"
    else:
        comptime assert (
            not LayoutType._stride_types[1].is_tuple
            and LayoutType._shape_types[1].static_value == CROUTON_DEPTH
            and LayoutType._stride_types[1].static_value == row_group
        ), "invalid crouton channel shape or stride"


@always_inline
def _validate_crouton_layout[
    dtype: DType, LayoutType: TensorLayout
](layout: LayoutType, rows: Int, cols: Int):
    """Validates a full Crouton grid or a Crouton-aligned tiled view."""
    _validate_crouton_atom[dtype, LayoutType]()
    comptime tile_rows = _CroutonTileRows[dtype]
    comptime tile_elements = _CroutonTileElements[dtype]

    assert rows > 0 and cols > 0, "crouton view must be non-empty"
    assert rows % tile_rows == 0, "crouton view must contain complete row tiles"
    assert (
        cols % CROUTON_DEPTH == 0
    ), "crouton view must contain complete column tiles"

    var num_row_tiles = rows // tile_rows
    var num_column_tiles = cols // CROUTON_DEPTH
    comptime has_row_grid = (
        LayoutType._shape_types[0].ParamListType.length == 3
    )
    comptime has_column_grid = LayoutType._shape_types[1].is_tuple
    var flat_shape = layout.shape_coord().flatten()
    var flat_stride = layout.stride_coord().flatten()

    comptime if has_row_grid:
        assert (
            Int(flat_shape[2].value()) == num_row_tiles
        ), "matrix rows do not match the crouton view"
    else:
        assert num_row_tiles == 1, "matrix rows do not match one Crouton"

    comptime if has_column_grid:
        assert (
            Int(flat_shape[LayoutType.flat_rank - 1].value())
            == num_column_tiles
        ), "matrix columns do not match the crouton view"
    else:
        assert num_column_tiles == 1, "matrix columns do not match one Crouton"

    comptime if has_row_grid:
        var row_tile_stride = Int(flat_stride[2].value())
        assert (
            row_tile_stride >= tile_elements
            and row_tile_stride % tile_elements == 0
        ), "crouton row-tile stride must preserve tile boundaries"
    comptime if has_column_grid:
        var column_tile_stride = Int(
            flat_stride[LayoutType.flat_rank - 1].value()
        )
        assert (
            column_tile_stride >= tile_elements
            and column_tile_stride % tile_elements == 0
        ), "crouton column-tile stride must preserve tile boundaries"

    comptime if has_row_grid and has_column_grid:
        var row_tile_stride = Int(flat_stride[2].value())
        var column_tile_stride = Int(
            flat_stride[LayoutType.flat_rank - 1].value()
        )
        var is_row_major_view = (
            column_tile_stride == tile_elements
            and row_tile_stride >= num_column_tiles * tile_elements
        )
        var is_column_major_view = (
            row_tile_stride == tile_elements
            and column_tile_stride >= num_row_tiles * tile_elements
        )
        assert (
            is_row_major_view or is_column_major_view
        ), "crouton grid strides overlap or do not preserve a parent grid"


# ===----------------------------------------------------------------------=== #
# Public helpers and constructors
# ===----------------------------------------------------------------------=== #


@always_inline
def crouton_tile_rows[dtype: DType]() -> Int:
    """Returns the logical row extent of one crouton tile."""
    _validate_crouton_dtype[dtype]()
    return _CroutonTileRows[dtype]


@always_inline
def crouton_tile_cols() -> Int:
    """Returns the logical depth-channel extent of one Crouton tile."""
    return CROUTON_DEPTH


@always_inline
def crouton_tile_elements[dtype: DType]() -> Int:
    """Returns the element count in one crouton tile."""
    _validate_crouton_dtype[dtype]()
    return _CroutonTileElements[dtype]


@always_inline
def assert_one_crouton[dtype: DType, LayoutType: TensorLayout]():
    """Checks at compile time that a layout is exactly one contiguous crouton.

    HMX reads each operand of one multiply as a contiguous 2 KiB crouton, so
    this accepts a crouton atom or a one-crouton `tile` view of a crouton
    layout, and rejects a larger view or a plain row-major tile. The size is
    checked by element count and memory span: a crouton's row mode is nested,
    so `static_shape` reports its leaves rather than its row count.

    Parameters:
        dtype: The element type stored in the crouton.
        LayoutType: The layout to check.
    """
    _validate_crouton_atom[dtype, LayoutType]()
    comptime assert (
        LayoutType.static_product == _CroutonTileElements[dtype]
        and LayoutType.static_cosize == _CroutonTileElements[dtype]
    ), "expected exactly one contiguous crouton"


@always_inline
def crouton_row_group[
    dtype: DType, order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR
]() -> Int:
    """Returns the logical rows interleaved in one Crouton subtile.

    Channel-major storage has a row group of one; spatial-major storage groups
    enough rows to fill the four-byte subtile.
    """
    _validate_crouton_dtype[dtype]()
    _validate_crouton_order[order]()
    return _CroutonRowGroup[dtype, order]


@always_inline
def crouton_atom_layout[
    dtype: DType,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
]() -> CroutonAtomLayout[dtype, order]:
    """Constructs the static layout for one crouton tile."""
    _validate_crouton_dtype[dtype]()
    _validate_crouton_order[order]()
    return CroutonAtomLayout[dtype, order]()


@always_inline
def crouton_layout[
    dtype: DType,
    rows: Int,
    cols: Int,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
    grid_order: CroutonGridOrder = CroutonGridOrder.ROW_MAJOR,
]() -> CroutonLayout[dtype, rows, cols, order, grid_order]:
    """Constructs a fully static Crouton matrix layout.

    The returned rank-2 layout nests the per-Crouton atom inside the outer
    row and column tile grid. The grid rounds `rows` and `cols` up to whole
    Croutons, so the layout's logical extent can exceed the matrix extent.
    """
    _validate_crouton_parameters[dtype, order, grid_order]()
    return CroutonLayout[dtype, rows, cols, order, grid_order]()


@always_inline
def crouton_layout[
    dtype: DType,
    order: CroutonOrder = CroutonOrder.SPATIAL_MAJOR,
    grid_order: CroutonGridOrder = CroutonGridOrder.ROW_MAJOR,
](rows: Int, cols: Int) -> DynamicCroutonLayout[dtype, order]:
    """Constructs a runtime-sized Crouton matrix layout.

    The atom shape and strides remain static; only the outer tile-grid extents
    and their strides are runtime values. The grid rounds `rows` and `cols` up
    to whole Croutons, so the layout's logical extent can exceed the matrix
    extent.
    """
    _validate_crouton_parameters[dtype, order, grid_order]()
    comptime tile_rows = _CroutonTileRows[dtype]

    assert rows > 0 and cols > 0, "crouton dimensions must be positive"

    var atom = crouton_atom_layout[dtype, order]()
    var num_row_tiles = ceildiv(rows, tile_rows)
    var num_column_tiles = ceildiv(cols, CROUTON_DEPTH)
    var row_tile_stride, column_tile_stride = _crouton_grid_tile_strides[
        dtype, grid_order
    ](num_row_tiles, num_column_tiles)

    var shape = Coord(
        Coord(
            atom.shape[0]()[0],
            atom.shape[0]()[1],
            num_row_tiles,
        ),
        Coord(atom.shape[1](), num_column_tiles),
    )
    var stride = Coord(
        Coord(
            atom.stride[0]()[0],
            atom.stride[0]()[1],
            row_tile_stride,
        ),
        Coord(atom.stride[1](), column_tile_stride),
    )
    return DynamicCroutonLayout[dtype, order](shape, stride)
