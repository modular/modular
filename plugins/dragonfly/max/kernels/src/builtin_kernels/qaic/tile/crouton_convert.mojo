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
"""Convert rank-2 TileTensors to and from nested Crouton storage.

A Crouton layout describes a grid or Crouton-aligned view of 2 KB packed
tiles. A row-major matrix with unit column stride converts one HVX vector per
row at a time, and a 2-byte spatial-major matrix with unit row stride (a
transposed weight) converts by a word transpose of 32 HVX vectors. Other
layouts use the logical TileTensor mapping as a reference fallback.

The HVX paths read a short last row or column with a masked load, which on
HVX loads the whole 128-byte vector. The matrix must therefore be readable
up to one vector past its last element; a VTCM or DDR buffer that is
followed by more mapped memory satisfies this.

The vector path uses these terms:

- A row group is the `_RowsPerGroup` rows that fill one HVX vector of a
  Crouton: 2 rows for 2-byte types and 4 rows for 1-byte types.
- A block is one HVX vector of columns, which spans `_RowsPerGroup` adjacent
  Croutons. One row group of one block is `_RowsPerGroup` vectors on each
  side, and a permute converts between the two sides.
- A run is a sequence of blocks that one thread converts with a pipelined
  loop, either along a row group or down a column block.

Packing and unpacking each have their own run and work split, and each
element order has its own permutes; the compile-time `CroutonOrder` and
`_Alignment` parameters select between them.
"""

from std.collections import Array
from std.math import align_up, ceildiv, iota
from std.memory import bitcast
from std.sys import align_of, masked_load, masked_store, size_of
from std.utils.coord import Coord

from layout import TensorLayout, TileTensor
from qaic_max.target import HVX_VECTOR_SIZE

from .crouton_packing import (
    crouton_pack,
    crouton_pack4,
    crouton_transpose_segments,
    crouton_transpose_segments4,
    crouton_unpack,
    crouton_unpack4,
    _has_hvx_128b,
    vshuffvdd,
)

from .crouton_layout import (
    CROUTON_DEPTH,
    CroutonOrder,
    _crouton_layout_row_group,
    _validate_crouton_layout,
    crouton_tile_elements,
    crouton_tile_rows,
)


comptime _VectorWidth[dtype: DType]: Int = HVX_VECTOR_SIZE // size_of[dtype]()
"""Elements in one HVX vector, which spans adjacent column Croutons."""

comptime _RowsPerGroup[dtype: DType]: Int = _VectorWidth[dtype] // CROUTON_DEPTH
"""Rows that fill one HVX vector of a Crouton, in either element order."""

comptime _GroupsPerTile[dtype: DType]: Int = crouton_tile_rows[dtype]() // (
    _RowsPerGroup[dtype]
)
"""Row groups in one row of Croutons."""

comptime _MIN_ROW_RUN = 4
"""Fewest full blocks per row for which a run along the row is faster.

A run along a row pays a fixed setup for each row group, and a step down a
column block costs about twice a step along a row, because each step
computes the Crouton address of a new row group.
"""

comptime _COUNTED_GROUPS = 16
"""Most row groups per thread that `_thread_groups` counts with a loop."""


# ===----------------------------------------------------------------------=== #
# Geometry and alignment
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Alignment(Copyable, TrivialRegisterPassable):
    """Which sides of a conversion start on HVX vector boundaries."""

    var matrix: Bool
    """Whether every matrix row starts on an HVX vector boundary."""
    var croutons: Bool
    """Whether the Crouton storage starts on an HVX vector boundary."""


struct _Grid[dtype: DType](TrivialRegisterPassable):
    """Row-group and block counts of a matrix with `dtype` Croutons."""

    var rows: Int
    var cols: Int
    var full_groups: Int
    """Row groups wholly inside the matrix."""
    var matrix_groups: Int
    """Row groups with at least one matrix row."""
    var padded_groups: Int
    """Row groups in the Crouton grid, padding included."""
    var full_blocks: Int
    """Blocks wholly inside the matrix."""
    var num_blocks: Int
    """Blocks with at least one matrix column."""
    var column_tiles: Int
    """Croutons in one row of the grid."""
    var tile_step: Int
    """Elements between adjacent Croutons of a grid row, or 0 for one."""
    var row_tile_step: Int
    """Elements between adjacent Croutons of a grid column, or 0 for one."""

    @inline(.always)
    def __init__(out self, rows: Int, cols: Int):
        """Counts the row groups and blocks of a `rows` x `cols` matrix.

        Args:
            rows: Rows of the matrix, without padding.
            cols: Columns of the matrix, without padding.
        """
        comptime group_rows = _RowsPerGroup[Self.dtype]
        comptime width = _VectorWidth[Self.dtype]
        comptime tile_rows = crouton_tile_rows[Self.dtype]()
        self.rows = rows
        self.cols = cols
        self.full_groups = rows // group_rows
        self.matrix_groups = ceildiv(rows, group_rows)
        self.padded_groups = (
            ceildiv(rows, tile_rows) * _GroupsPerTile[Self.dtype]
        )
        self.full_blocks = cols // width
        self.num_blocks = ceildiv(cols, width)
        self.column_tiles = ceildiv(cols, CROUTON_DEPTH)
        self.tile_step = 0
        self.row_tile_step = 0

    @inline(.always)
    def __init__[
        crouton_dtype: DType, layout: TensorLayout
    ](
        out self,
        rows: Int,
        cols: Int,
        croutons: TileTensor[crouton_dtype, layout, ...],
    ):
        """Counts a matrix's row groups and blocks and reads its Crouton steps.

        Every Crouton grid is linear in each direction, so runs step their
        pointers by these amounts instead of computing each address through
        the layout.

        Args:
            rows: Rows of the matrix, without padding.
            cols: Columns of the matrix, without padding.
            croutons: The Crouton storage of the matrix.
        """
        self = Self(rows, cols)
        comptime tile_rows = crouton_tile_rows[Self.dtype]()
        var first = Int(
            croutons.tile[tile_rows, CROUTON_DEPTH](Coord(0, 0)).unsafe_ptr()
        )
        if self.column_tiles > 1:
            var right = croutons.tile[tile_rows, CROUTON_DEPTH](Coord(0, 1))
            self.tile_step = (Int(right.unsafe_ptr()) - first) // size_of[
                crouton_dtype
            ]()
        if rows > tile_rows:
            var below = croutons.tile[tile_rows, CROUTON_DEPTH](Coord(1, 0))
            self.row_tile_step = (Int(below.unsafe_ptr()) - first) // size_of[
                crouton_dtype
            ]()


# ===----------------------------------------------------------------------=== #
# Conversion contract and logical fallback
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _validate_conversion[
    dst_dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Validates rank, scalar elements, and threading."""
    comptime assert dst_layout.rank == 2, "destination must be rank 2"
    comptime assert src_layout.rank == 2, "source must be rank 2"
    comptime assert (
        dst.element_size == 1
    ), "crouton conversion requires scalar destination elements"
    comptime assert (
        src.element_size == 1
    ), "crouton conversion requires scalar source elements"

    assert num_threads > 0, "num_threads must be positive"
    assert (
        thread_id >= 0 and thread_id < num_threads
    ), "thread_id must be in [0, num_threads)"


@inline(.always)
def _validate_padded_extent[
    crouton_dtype: DType
](crouton_rows: Int, crouton_cols: Int, rows: Int, cols: Int):
    """Checks that the Crouton extent is the matrix rounded up to tiles."""
    comptime tile_rows = crouton_tile_rows[crouton_dtype]()
    assert rows > 0 and cols > 0, "matrix must be non-empty"
    assert crouton_rows == align_up(
        rows, tile_rows
    ), "crouton rows must be the matrix rows rounded up to whole tiles"
    assert crouton_cols == align_up(
        cols, CROUTON_DEPTH
    ), "crouton columns must be the matrix columns rounded up to whole tiles"


@inline(.always)
def _copy_matrix_by_logical_coordinates[
    dst_dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Copies every logical element through arbitrary source and destination layouts.

    Copies the overlap of both extents, so a padded Crouton operand
    contributes or receives only the matrix region.
    """
    var rows = min(Int(dst.dim[0]()), Int(src.dim[0]()))
    var columns = min(Int(dst.dim[1]()), Int(src.dim[1]()))
    for logical_index in range(thread_id, rows * columns, num_threads):
        var row, column = divmod(logical_index, columns)
        var logical_coord = Coord(row, column)
        dst.store(logical_coord, src.load(logical_coord).cast[dst_dtype]())


@inline(.always)
def _copy_padded_by_logical_coordinates[
    dst_dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Fills every Crouton element through arbitrary layouts, zeroing
    padding."""
    var rows = Int(src.dim[0]())
    var cols = Int(src.dim[1]())
    var crouton_cols = Int(dst.dim[1]())
    var elements = Int(dst.dim[0]()) * crouton_cols
    for index in range(thread_id, elements, num_threads):
        var row, col = divmod(index, crouton_cols)
        var coord = Coord(row, col)
        if row < rows and col < cols:
            dst.store(coord, src.load(coord).cast[dst_dtype]())
        else:
            dst.store(coord, Scalar[dst_dtype](0))


# ===----------------------------------------------------------------------=== #
# Matrix vector access
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _vector_alignment[dtype: DType, aligned: Bool]() -> Int:
    """Returns the alignment that vector accesses can assume.

    An aligned HVX access takes one slot, where an unaligned one takes both
    memory slots and the permute resource.
    """
    return HVX_VECTOR_SIZE if aligned else align_of[dtype]()


@inline(.always)
def _is_vector_aligned[dtype: DType](address: Int, row_stride: Int) -> Bool:
    """Returns whether every row of a matrix starts on an HVX vector
    boundary."""
    return (address | row_stride * size_of[dtype]()) % HVX_VECTOR_SIZE == 0


@inline(.always)
def _column_mask[
    dtype: DType, width: Int
](valid_cols: Int) -> SIMD[DType.bool, width]:
    """Selects the first `valid_cols` lanes of a row vector.

    The lane index uses the element width so that the compare is a single
    full-width HVX vector. The count is clamped to `width` first, which
    keeps it in range of the narrow index type.
    """
    comptime index_dtype = DType.uint8 if size_of[
        dtype
    ]() == 1 else DType.uint16
    return iota[index_dtype, width]().lt(
        SIMD[index_dtype, width](Scalar[index_dtype](min(valid_cols, width)))
    )


@inline(.always)
def _load_matrix_row[
    dtype: DType,
    width: Int,
    mask_columns: Bool,
    alignment: Int,
    matrix_dtype: DType,
    layout: TensorLayout,
](
    matrix: TileTensor[mut=False, matrix_dtype, layout, ...],
    row: Int,
    mask: SIMD[DType.bool, width],
) -> SIMD[dtype, width]:
    """Loads one row of a block, with zeros right of the matrix.

    A masked load reads the whole vector but takes only the selected lanes,
    so the row needs the full vector to be mapped.
    """
    var offset = row * Int(matrix.dynamic_stride(0))
    comptime if mask_columns:
        return masked_load[size=width, alignment=alignment](
            matrix.unsafe_ptr().unsafe_offset(offset),
            mask,
            SIMD[matrix_dtype, width](0),
        ).cast[dtype]()
    return matrix.raw_load[width=width, alignment=alignment](offset).cast[
        dtype
    ]()


@inline(.always)
def _store_matrix_row[
    width: Int,
    mask_columns: Bool,
    alignment: Int,
    matrix_dtype: DType,
    layout: TensorLayout,
](
    matrix: TileTensor[mut=True, matrix_dtype, layout, ...],
    row: Int,
    mask: SIMD[DType.bool, width],
    value: SIMD[matrix_dtype, width],
):
    """Stores the matrix part of one row of a block.

    The byte-enable store writes only the selected lanes, so it never
    touches a column right of the matrix.
    """
    var offset = row * Int(matrix.dynamic_stride(0))
    comptime if mask_columns:
        masked_store[size=width, alignment=alignment](
            value, matrix.unsafe_ptr().unsafe_offset(offset), mask
        )
        return
    matrix.raw_store[width=width, alignment=alignment](offset, value)


@inline(.always)
def _load_matrix_group[
    dtype: DType,
    valid_rows: Int,
    mask_columns: Bool,
    alignment: Int,
    matrix_dtype: DType,
    layout: TensorLayout,
](
    matrix: TileTensor[mut=False, matrix_dtype, layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
) -> Array[SIMD[dtype, _VectorWidth[dtype]], _RowsPerGroup[dtype]]:
    """Loads one row group of one block as `dtype` rows.

    Only the first `valid_rows` rows are read; the rows below them are
    outside the matrix and pack as zero.
    """
    comptime width = _VectorWidth[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    var group = matrix.tile[group_rows, width](Coord(row_group, block))
    var mask = _column_mask[matrix_dtype, width](grid.cols - block * width)
    var rows = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        comptime if i < valid_rows:
            rows[i] = _load_matrix_row[dtype, width, mask_columns, alignment](
                group, i, mask
            )
        else:
            rows[i] = SIMD[dtype, width](0)
    return rows^


@inline(.always)
def _store_matrix_group[
    valid_rows: Int,
    mask_columns: Bool,
    alignment: Int,
    dtype: DType,
    matrix_dtype: DType,
    layout: TensorLayout,
](
    matrix: TileTensor[mut=True, matrix_dtype, layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
    rows: Array[SIMD[dtype, _VectorWidth[dtype]], _RowsPerGroup[dtype]],
):
    """Stores the first `valid_rows` rows of one row group of one block."""
    comptime width = _VectorWidth[dtype]
    var group = matrix.tile[_RowsPerGroup[dtype], width](
        Coord(row_group, block)
    )
    var mask = _column_mask[matrix_dtype, width](grid.cols - block * width)
    comptime for i in range(valid_rows):
        _store_matrix_row[width, mask_columns, alignment](
            group, i, mask, rows[i].cast[matrix_dtype]()
        )


# ===----------------------------------------------------------------------=== #
# Crouton vector access
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _load_crouton_group[
    dtype: DType,
    mask_columns: Bool,
    alignment: Int,
    crouton_dtype: DType,
    layout: TensorLayout,
](
    croutons: TileTensor[mut=False, crouton_dtype, layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
) -> Array[SIMD[dtype, _VectorWidth[dtype]], _RowsPerGroup[dtype]]:
    """Loads vector `i` of a row group from the `i`-th Crouton of a block.

    The column-masked variant rereads the last Crouton in place of one past
    the right edge of the grid. Those lanes map to columns outside the
    matrix, so the masked row store discards them.
    """
    comptime width = _VectorWidth[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime groups = _GroupsPerTile[dtype]
    var row_tile = row_group // groups
    var offset = (row_group % groups) * width
    var first_tile = block * group_rows
    var tiles = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        var column_tile = first_tile + i
        comptime if mask_columns:
            column_tile = first_tile + min(
                i, grid.column_tiles - first_tile - 1
            )
        tiles[i] = (
            croutons.tile[crouton_tile_rows[dtype](), CROUTON_DEPTH](
                Coord(row_tile, column_tile)
            )
            .raw_load[width=width, alignment=alignment](offset)
            .cast[dtype]()
        )
    return tiles^


@inline(.always)
def _store_crouton_group[
    mask_columns: Bool,
    alignment: Int,
    dtype: DType,
    crouton_dtype: DType,
    layout: TensorLayout,
](
    croutons: TileTensor[mut=True, crouton_dtype, layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
    tiles: Array[SIMD[dtype, _VectorWidth[dtype]], _RowsPerGroup[dtype]],
):
    """Stores vector `i` of a row group into the `i`-th Crouton of a block.

    The column-masked variant skips Croutons past the right edge of the grid.
    """
    comptime width = _VectorWidth[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime groups = _GroupsPerTile[dtype]
    var row_tile = row_group // groups
    var offset = (row_group % groups) * width
    var first_tile = block * group_rows
    comptime for i in range(group_rows):
        comptime if mask_columns:
            if first_tile + i >= grid.column_tiles:
                return
        croutons.tile[crouton_tile_rows[dtype](), CROUTON_DEPTH](
            Coord(row_tile, first_tile + i)
        ).raw_store[width=width, alignment=alignment](
            offset, tiles[i].cast[crouton_dtype]()
        )


@inline(.always)
def _zero_crouton_group[
    alignment: Int, dtype: DType, crouton_dtype: DType, layout: TensorLayout
](
    croutons: TileTensor[mut=True, crouton_dtype, layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
):
    """Zero-fills one row group of every Crouton in a row of the grid."""
    comptime width = _VectorWidth[dtype]
    comptime groups = _GroupsPerTile[dtype]
    var row_tile = row_group // groups
    var offset = (row_group % groups) * width
    for column_tile in range(grid.column_tiles):
        croutons.tile[crouton_tile_rows[dtype](), CROUTON_DEPTH](
            Coord(row_tile, column_tile)
        ).raw_store[width=width, alignment=alignment](
            offset, SIMD[crouton_dtype, width](0)
        )


# ===----------------------------------------------------------------------=== #
# Spatial-major permutes
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _spatial_pack[
    dtype: DType, width: Int, group_rows: Int, //
](rows: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Interleaves the rows of a block into one vector per Crouton it spans.

    A spatial-major Crouton stores the rows of a row group interleaved
    element by element.
    """
    comptime assert group_rows == 2 or group_rows == 4
    var tiles = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime if group_rows == 2:
        var packed = crouton_pack(rows[1], rows[0])
        tiles[0] = packed[0]
        tiles[1] = packed[1]
    else:
        var packed = crouton_pack4(rows[0], rows[1], rows[2], rows[3])
        comptime for i in range(4):
            tiles[i] = packed[i]
    return tiles^


@inline(.always)
def _spatial_unpack[
    dtype: DType, width: Int, group_rows: Int, //
](tiles: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Inverts `_spatial_pack`."""
    comptime assert group_rows == 2 or group_rows == 4
    var rows = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime if group_rows == 2:
        var unpacked = crouton_unpack(tiles[1], tiles[0])
        rows[0] = unpacked[0]
        rows[1] = unpacked[1]
    else:
        var unpacked = crouton_unpack4(tiles[0], tiles[1], tiles[2], tiles[3])
        comptime for i in range(4):
            rows[i] = unpacked[i]
    return rows^


# ===----------------------------------------------------------------------=== #
# Channel-major permutes
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _channel_pack[
    dtype: DType, width: Int, group_rows: Int, //
](rows: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Transposes the rows of a block into one vector per Crouton it spans.

    A channel-major Crouton stores the 32-channel segments of a row group
    one row after another, so the permute is a transpose of segments.
    """
    comptime assert group_rows == 2 or group_rows == 4
    var tiles = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime if group_rows == 2:
        var transposed = crouton_transpose_segments(rows[0], rows[1])
        tiles[0] = transposed[0]
        tiles[1] = transposed[1]
    else:
        var transposed = crouton_transpose_segments4(
            rows[0], rows[1], rows[2], rows[3]
        )
        comptime for i in range(4):
            tiles[i] = transposed[i]
    return tiles^


@inline(.always)
def _channel_unpack[
    dtype: DType, width: Int, group_rows: Int, //
](tiles: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Inverts `_channel_pack`; a transpose of segments is its own inverse."""
    return _channel_pack(tiles)


# ===----------------------------------------------------------------------=== #
# Work split
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _thread_groups(groups: Int, thread_id: Int, num_threads: Int) -> Int:
    """Returns how many of `groups` row groups a thread takes in turn.

    A division is a library call that spills HVX registers. For a few row
    groups a counting loop is cheaper, and the conversion that follows is
    short enough for that call to matter.
    """
    if groups - thread_id > _COUNTED_GROUPS * num_threads:
        return ceildiv(groups - thread_id, num_threads)
    var count = 0
    var row_group = thread_id
    while row_group < groups:
        count += 1
        row_group += num_threads
    return count


@inline(.always)
def _runs_along_rows[
    dtype: DType
](grid: _Grid[dtype], thread_id: Int, num_threads: Int) -> Bool:
    """Returns whether a thread's runs go along its row groups.

    Runs go along a row, except when a row has fewer than `_MIN_ROW_RUN`
    full blocks and the thread has more row groups than full blocks; then
    they go down each column block so that they stay long. A thread takes
    at most `full_blocks` row groups exactly when its row group
    `full_blocks` is past the matrix, which avoids a division.
    """
    return (
        grid.full_blocks >= _MIN_ROW_RUN
        or thread_id + grid.full_blocks * num_threads >= grid.full_groups
    )


# ===----------------------------------------------------------------------=== #
# Packing
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _pack_block[
    dtype: DType, width: Int, group_rows: Int, //, order: CroutonOrder
](rows: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Permutes the rows of a block into the Croutons of `order`."""
    comptime if order == CroutonOrder.SPATIAL_MAJOR:
        return _spatial_pack(rows)
    else:
        return _channel_pack(rows)


@inline(.always)
def _crouton_offset[
    dtype: DType, crouton_dtype: DType, layout: TensorLayout
](
    croutons: TileTensor[crouton_dtype, layout, ...],
    row_group: Int,
    block: Int,
) -> Int:
    """Returns the element offset of a row group's vector in a block's first
    Crouton."""
    comptime groups = _GroupsPerTile[dtype]
    var crouton = croutons.tile[crouton_tile_rows[dtype](), CROUTON_DEPTH](
        Coord(row_group // groups, block * _RowsPerGroup[dtype])
    )
    return (Int(crouton.unsafe_ptr()) - Int(croutons.unsafe_ptr())) // size_of[
        crouton_dtype
    ]() + (row_group % groups) * _VectorWidth[dtype]


@inline(.always)
def _matrix_offset[
    dtype: DType, matrix_dtype: DType, layout: TensorLayout
](
    matrix: TileTensor[matrix_dtype, layout, ...],
    row_group: Int,
    block: Int,
) -> Int:
    """Returns the element offset of a row group's first row in a block."""
    return (
        row_group * _RowsPerGroup[dtype] * Int(matrix.dynamic_stride(0))
        + block * _VectorWidth[dtype]
    )


@inline(.always)
def _pack_row_run_from[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    crouton_start: Int,
    matrix_start: Int,
    count: Int,
):
    """Packs a row run, with a compile-time Crouton step for a unit step."""
    comptime tile_elements = crouton_tile_elements[dtype]()
    if grid.tile_step == tile_elements:
        _pack_row_run[order, alignment, valid_rows, tile_elements](
            dst, src, crouton_start, matrix_start, count, tile_elements
        )
    else:
        _pack_row_run[order, alignment, valid_rows, 0](
            dst, src, crouton_start, matrix_start, count, grid.tile_step
        )


@inline(.always)
def _unpack_row_run_from[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
    crouton_start: Int,
    matrix_start: Int,
    count: Int,
):
    """Unpacks a row run, with a compile-time Crouton step for a unit step."""
    comptime tile_elements = crouton_tile_elements[dtype]()
    if grid.tile_step == tile_elements:
        _unpack_row_run[order, alignment, valid_rows, tile_elements](
            dst, src, crouton_start, matrix_start, count, tile_elements
        )
    else:
        _unpack_row_run[order, alignment, valid_rows, 0](
            dst, src, crouton_start, matrix_start, count, grid.tile_step
        )


@inline(.always)
def _pack_run[
    order: CroutonOrder,
    alignment: _Alignment,
    along_row: Bool,
    valid_rows: Int,
    mask_columns: Bool,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
    group_stride: Int,
    count: Int,
):
    """Packs `count` blocks, starting at `row_group` of block `block`.

    The run steps one block along the row or `group_stride` row groups down
    the block. Each step permutes the current block, loads the next one and
    then stores the current one, so that adjacent blocks share packets and
    the loaded registers are free for the next load.
    """
    comptime if along_row and not mask_columns:
        _pack_row_run_from[order, alignment, valid_rows](
            dst,
            src,
            grid,
            _crouton_offset[dtype](dst, row_group, block),
            _matrix_offset[dtype](src, row_group, block),
            count,
        )
        return
    comptime row_alignment = _vector_alignment[src_dtype, alignment.matrix]()
    comptime crouton_alignment = _vector_alignment[dtype, alignment.croutons]()

    var current_group = row_group
    var current_block = block
    var rows = _load_matrix_group[
        dtype, valid_rows, mask_columns, row_alignment
    ](src, grid, current_group, current_block)
    for _ in range(count - 1):
        var next_group = current_group
        var next_block = current_block
        comptime if along_row:
            next_block += 1
        else:
            next_group += group_stride
        var tiles = _pack_block[order](rows)
        rows = _load_matrix_group[
            dtype, valid_rows, mask_columns, row_alignment
        ](src, grid, next_group, next_block)
        _store_crouton_group[mask_columns, crouton_alignment](
            dst, grid, current_group, current_block, tiles
        )
        current_group = next_group
        current_block = next_block
    _store_crouton_group[mask_columns, crouton_alignment](
        dst, grid, current_group, current_block, _pack_block[order](rows)
    )


@inline(.always)
def _pack_row_run[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    static_step: Int,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    crouton_start: Int,
    matrix_start: Int,
    count: Int,
    tile_step: Int,
):
    """Packs `count` full blocks along a row group, pipelined as `_pack_run`.

    Each matrix row and each Crouton of the block has its own pointer, and
    the offsets are 32-bit, the target's address width, so no address waits
    on arithmetic. A nonzero `static_step` is the Crouton step known at
    compile time.
    """
    comptime width = _VectorWidth[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime row_alignment = _vector_alignment[src_dtype, alignment.matrix]()
    comptime crouton_alignment = _vector_alignment[dtype, alignment.croutons]()

    var step = static_step if static_step != 0 else tile_step
    var croutons = dst.unsafe_ptr().unsafe_offset(crouton_start)
    var row_stride = Int(src.dynamic_stride(0))
    var matrix = src.unsafe_ptr().unsafe_offset(matrix_start)
    var block_step = group_rows * step
    var row_ptrs = Array[type_of(matrix), group_rows](uninitialized=True)
    var crouton_ptrs = Array[type_of(croutons), group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        row_ptrs[i] = matrix.unsafe_offset(i * row_stride)
        crouton_ptrs[i] = croutons.unsafe_offset(i * step)

    var row_offset = 0
    var crouton_offset = 0
    var rows = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        comptime if i < valid_rows:
            rows[i] = (
                row_ptrs[i]
                .unsafe_load[width=width, alignment=row_alignment](row_offset)
                .cast[dtype]()
            )
        else:
            rows[i] = SIMD[dtype, width](0)
    for _ in range(count - 1):
        var tiles = _pack_block[order](rows)
        row_offset += width
        comptime for i in range(valid_rows):
            rows[i] = (
                row_ptrs[i]
                .unsafe_load[width=width, alignment=row_alignment](row_offset)
                .cast[dtype]()
            )
        comptime for i in range(group_rows):
            crouton_ptrs[i].unsafe_store[alignment=crouton_alignment](
                crouton_offset, tiles[i]
            )
        crouton_offset += block_step
    var tiles = _pack_block[order](rows)
    comptime for i in range(group_rows):
        crouton_ptrs[i].unsafe_store[alignment=crouton_alignment](
            crouton_offset, tiles[i]
        )


@inline(.always)
def _pack_row_group[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
):
    """Packs one row group across the full width of the matrix."""
    if grid.full_blocks > 0:
        _pack_run[order, alignment, True, valid_rows, False](
            dst, src, grid, row_group, 0, 0, grid.full_blocks
        )
    if grid.full_blocks < grid.num_blocks:
        _pack_run[order, alignment, True, valid_rows, True](
            dst, src, grid, row_group, grid.full_blocks, 0, 1
        )


@inline(.always)
def _pack_column_blocks[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    thread_id: Int,
    num_threads: Int,
):
    """Packs a thread's full row groups one column block at a time."""
    comptime group_rows = _RowsPerGroup[dtype]
    var count = _thread_groups(grid.full_groups, thread_id, num_threads)
    for block in range(grid.full_blocks):
        _pack_run[order, alignment, False, group_rows, False](
            dst, src, grid, thread_id, block, num_threads, count
        )
    if grid.full_blocks < grid.num_blocks:
        _pack_run[order, alignment, False, group_rows, True](
            dst, src, grid, thread_id, grid.full_blocks, num_threads, count
        )


@inline(.always)
def _pack_partial_group[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
):
    """Packs the row group that crosses the bottom edge of the matrix.

    Each possible row count has its own variant, so the loop carries no
    per-row checks, and the rows below the matrix pack as zero.
    """
    comptime group_rows = _RowsPerGroup[dtype]
    var valid_rows = grid.rows - grid.full_groups * group_rows
    comptime for partial_rows in range(1, group_rows):
        if valid_rows == partial_rows:
            _pack_row_group[order, alignment, partial_rows](
                dst, src, grid, grid.full_groups
            )


@inline(.always)
def _zero_padding[
    alignment: _Alignment, dtype: DType, layout: TensorLayout
](
    dst: TileTensor[mut=True, dtype, layout, ...],
    grid: _Grid[dtype],
    thread_id: Int,
    num_threads: Int,
):
    """Zero-fills a thread's share of the row groups below the matrix."""
    if grid.matrix_groups < grid.padded_groups:
        var row_group = grid.matrix_groups + thread_id
        while row_group < grid.padded_groups:
            _zero_crouton_group[_vector_alignment[dtype, alignment.croutons]()](
                dst, grid, row_group
            )
            row_group += num_threads


@inline(.always)
def _pack_full_row_groups[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    thread_id: Int,
    num_threads: Int,
):
    """Packs a thread's full row groups, each along its row.

    The thread takes row groups `thread_id`, `thread_id + num_threads`, and
    so on. Their Crouton and matrix offsets advance by additions, so a row
    group takes no address arithmetic through either layout.
    """
    comptime groups = _GroupsPerTile[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime width = _VectorWidth[dtype]
    var row_stride = Int(src.dynamic_stride(0))
    var row_group = thread_id
    var in_tile = row_group % groups
    var row_tile_start = (row_group // groups) * grid.row_tile_step
    var matrix_start = row_group * group_rows * row_stride
    var matrix_step = num_threads * group_rows * row_stride
    while row_group < grid.full_groups:
        if grid.full_blocks > 0:
            _pack_row_run_from[order, alignment, group_rows](
                dst,
                src,
                grid,
                row_tile_start + in_tile * width,
                matrix_start,
                grid.full_blocks,
            )
        if grid.full_blocks < grid.num_blocks:
            _pack_run[order, alignment, True, group_rows, True](
                dst, src, grid, row_group, grid.full_blocks, 0, 1
            )
        row_group += num_threads
        matrix_start += matrix_step
        in_tile += num_threads
        while in_tile >= groups:
            in_tile -= groups
            row_tile_start += grid.row_tile_step


@inline(.always)
def _pack_croutons[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Packs a row-major matrix into Croutons with HVX vectors.

    The threads take whole row groups in turn, so no two threads write the
    same vector, and the split takes no division by the thread count. Only
    the last block masks columns. The last thread, which takes no more full
    row groups than any other, packs the row group that crosses the bottom
    edge, and the row groups below the matrix are zero-filled.
    """
    var grid = _Grid[dtype](Int(src.dim[0]()), Int(src.dim[1]()), dst)
    if _runs_along_rows(grid, thread_id, num_threads):
        _pack_full_row_groups[order, alignment](
            dst, src, grid, thread_id, num_threads
        )
    else:
        _pack_column_blocks[order, alignment](
            dst, src, grid, thread_id, num_threads
        )
    if grid.full_groups < grid.matrix_groups and thread_id == num_threads - 1:
        _pack_partial_group[order, alignment](dst, src, grid)
    _zero_padding[alignment](dst, grid, thread_id, num_threads)


@inline(.always)
def _pack_vectorized[
    order: CroutonOrder,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Packs with the variant that matches the alignment of both sides.

    Aligned rows with unaligned Croutons take the fully unaligned variant,
    which keeps three variants instead of four.
    """
    if not _is_vector_aligned[dtype](Int(dst.unsafe_ptr()), 0):
        _pack_croutons[order, _Alignment(False, False)](
            dst, src, thread_id, num_threads
        )
    elif _is_vector_aligned[src_dtype](
        Int(src.unsafe_ptr()), Int(src.dynamic_stride(0))
    ):
        _pack_croutons[order, _Alignment(True, True)](
            dst, src, thread_id, num_threads
        )
    else:
        _pack_croutons[order, _Alignment(False, True)](
            dst, src, thread_id, num_threads
        )


# ===----------------------------------------------------------------------=== #
# Unpacking
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _unpack_block[
    dtype: DType, width: Int, group_rows: Int, //, order: CroutonOrder
](tiles: Array[SIMD[dtype, width], group_rows]) -> Array[
    SIMD[dtype, width], group_rows
]:
    """Permutes the Crouton vectors of a block of `order` into rows."""
    comptime if order == CroutonOrder.SPATIAL_MAJOR:
        return _spatial_unpack(tiles)
    else:
        return _channel_unpack(tiles)


@inline(.always)
def _unpack_run[
    order: CroutonOrder,
    alignment: _Alignment,
    along_row: Bool,
    valid_rows: Int,
    mask_columns: Bool,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
    block: Int,
    group_stride: Int,
    count: Int,
):
    """Unpacks `count` blocks, stepping and pipelining as in `_pack_run`.

    Only rows and columns inside the matrix are stored; the Crouton padding
    is never written to `dst`.
    """
    comptime if along_row and not mask_columns:
        _unpack_row_run_from[order, alignment, valid_rows](
            dst,
            src,
            grid,
            _crouton_offset[dtype](src, row_group, block),
            _matrix_offset[dtype](dst, row_group, block),
            count,
        )
        return
    comptime row_alignment = _vector_alignment[dst_dtype, alignment.matrix]()
    comptime crouton_alignment = _vector_alignment[dtype, alignment.croutons]()

    var current_group = row_group
    var current_block = block
    var tiles = _load_crouton_group[dtype, mask_columns, crouton_alignment](
        src, grid, current_group, current_block
    )
    for _ in range(count - 1):
        var next_group = current_group
        var next_block = current_block
        comptime if along_row:
            next_block += 1
        else:
            next_group += group_stride
        var rows = _unpack_block[order](tiles)
        tiles = _load_crouton_group[dtype, mask_columns, crouton_alignment](
            src, grid, next_group, next_block
        )
        _store_matrix_group[valid_rows, mask_columns, row_alignment](
            dst, grid, current_group, current_block, rows
        )
        current_group = next_group
        current_block = next_block
    _store_matrix_group[valid_rows, mask_columns, row_alignment](
        dst, grid, current_group, current_block, _unpack_block[order](tiles)
    )


@inline(.always)
def _unpack_row_run[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    static_step: Int,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    crouton_start: Int,
    matrix_start: Int,
    count: Int,
    tile_step: Int,
):
    """Unpacks `count` full blocks along a row group, pipelined as `_pack_run`.

    The pointers advance as in `_pack_row_run`.
    """
    comptime width = _VectorWidth[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime row_alignment = _vector_alignment[dst_dtype, alignment.matrix]()
    comptime crouton_alignment = _vector_alignment[dtype, alignment.croutons]()

    var step = static_step if static_step != 0 else tile_step
    var croutons = src.unsafe_ptr().unsafe_offset(crouton_start)
    var row_stride = Int(dst.dynamic_stride(0))
    var matrix = dst.unsafe_ptr().unsafe_offset(matrix_start)
    var block_step = group_rows * step
    var row_ptrs = Array[type_of(matrix), group_rows](uninitialized=True)
    var crouton_ptrs = Array[type_of(croutons), group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        row_ptrs[i] = matrix.unsafe_offset(i * row_stride)
        crouton_ptrs[i] = croutons.unsafe_offset(i * step)

    var crouton_offset = 0
    var row_offset = 0
    var tiles = Array[SIMD[dtype, width], group_rows](uninitialized=True)
    comptime for i in range(group_rows):
        tiles[i] = crouton_ptrs[i].unsafe_load[
            width=width, alignment=crouton_alignment
        ](crouton_offset)
    for _ in range(count - 1):
        var rows = _unpack_block[order](tiles)
        crouton_offset += block_step
        comptime for i in range(group_rows):
            tiles[i] = crouton_ptrs[i].unsafe_load[
                width=width, alignment=crouton_alignment
            ](crouton_offset)
        comptime for i in range(valid_rows):
            row_ptrs[i].unsafe_store[alignment=row_alignment](
                row_offset, rows[i].cast[dst_dtype]()
            )
        row_offset += width
    var rows = _unpack_block[order](tiles)
    comptime for i in range(valid_rows):
        row_ptrs[i].unsafe_store[alignment=row_alignment](
            row_offset, rows[i].cast[dst_dtype]()
        )


@inline(.always)
def _unpack_row_group[
    order: CroutonOrder,
    alignment: _Alignment,
    valid_rows: Int,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
    row_group: Int,
):
    """Unpacks one row group across the full width of the matrix."""
    if grid.full_blocks > 0:
        _unpack_run[order, alignment, True, valid_rows, False](
            dst, src, grid, row_group, 0, 0, grid.full_blocks
        )
    if grid.full_blocks < grid.num_blocks:
        _unpack_run[order, alignment, True, valid_rows, True](
            dst, src, grid, row_group, grid.full_blocks, 0, 1
        )


@inline(.always)
def _unpack_column_blocks[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
    thread_id: Int,
    num_threads: Int,
):
    """Unpacks a thread's full row groups one column block at a time."""
    comptime group_rows = _RowsPerGroup[dtype]
    var count = _thread_groups(grid.full_groups, thread_id, num_threads)
    for block in range(grid.full_blocks):
        _unpack_run[order, alignment, False, group_rows, False](
            dst, src, grid, thread_id, block, num_threads, count
        )
    if grid.full_blocks < grid.num_blocks:
        _unpack_run[order, alignment, False, group_rows, True](
            dst, src, grid, thread_id, grid.full_blocks, num_threads, count
        )


@inline(.always)
def _unpack_partial_group[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
):
    """Unpacks the row group that crosses the bottom edge of the matrix.

    Each possible row count has its own variant, so the loop carries no
    per-row checks, and the rows below the matrix are not stored.
    """
    comptime group_rows = _RowsPerGroup[dtype]
    var valid_rows = grid.rows - grid.full_groups * group_rows
    comptime for partial_rows in range(1, group_rows):
        if valid_rows == partial_rows:
            _unpack_row_group[order, alignment, partial_rows](
                dst, src, grid, grid.full_groups
            )


@inline(.always)
def _unpack_full_row_groups[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    grid: _Grid[dtype],
    thread_id: Int,
    num_threads: Int,
):
    """Unpacks a thread's full row groups, each along its row.

    The thread takes row groups `thread_id`, `thread_id + num_threads`, and
    so on. Their Crouton and matrix offsets advance by additions, so a row
    group takes no address arithmetic through either layout.
    """
    comptime groups = _GroupsPerTile[dtype]
    comptime group_rows = _RowsPerGroup[dtype]
    comptime width = _VectorWidth[dtype]
    var row_stride = Int(dst.dynamic_stride(0))
    var row_group = thread_id
    var in_tile = row_group % groups
    var row_tile_start = (row_group // groups) * grid.row_tile_step
    var matrix_start = row_group * group_rows * row_stride
    var matrix_step = num_threads * group_rows * row_stride
    while row_group < grid.full_groups:
        if grid.full_blocks > 0:
            _unpack_row_run_from[order, alignment, group_rows](
                dst,
                src,
                grid,
                row_tile_start + in_tile * width,
                matrix_start,
                grid.full_blocks,
            )
        if grid.full_blocks < grid.num_blocks:
            _unpack_run[order, alignment, True, group_rows, True](
                dst, src, grid, row_group, grid.full_blocks, 0, 1
            )
        row_group += num_threads
        matrix_start += matrix_step
        in_tile += num_threads
        while in_tile >= groups:
            in_tile -= groups
            row_tile_start += grid.row_tile_step


@inline(.always)
def _unpack_croutons[
    order: CroutonOrder,
    alignment: _Alignment,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Unpacks Croutons into a row-major matrix with HVX vectors.

    The work is split as in `_pack_croutons`. Row groups below the matrix
    hold only padding and are skipped.
    """
    var grid = _Grid[dtype](Int(dst.dim[0]()), Int(dst.dim[1]()), src)
    if _runs_along_rows(grid, thread_id, num_threads):
        _unpack_full_row_groups[order, alignment](
            dst, src, grid, thread_id, num_threads
        )
    else:
        _unpack_column_blocks[order, alignment](
            dst, src, grid, thread_id, num_threads
        )
    if grid.full_groups < grid.matrix_groups and thread_id == num_threads - 1:
        _unpack_partial_group[order, alignment](dst, src, grid)


@inline(.always)
def _unpack_vectorized[
    order: CroutonOrder,
    dtype: DType,
    dst_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Unpacks with the variant that matches the alignment of both sides.

    The variants are the same three as in `_pack_vectorized`.
    """
    if not _is_vector_aligned[dtype](Int(src.unsafe_ptr()), 0):
        _unpack_croutons[order, _Alignment(False, False)](
            dst, src, thread_id, num_threads
        )
    elif _is_vector_aligned[dst_dtype](
        Int(dst.unsafe_ptr()), Int(dst.dynamic_stride(0))
    ):
        _unpack_croutons[order, _Alignment(True, True)](
            dst, src, thread_id, num_threads
        )
    else:
        _unpack_croutons[order, _Alignment(False, True)](
            dst, src, thread_id, num_threads
        )


@inline(.always)
def _crouton_order[layout: TensorLayout]() -> CroutonOrder:
    """Returns the element order of a Crouton layout."""
    return (
        CroutonOrder.CHANNEL_MAJOR if _crouton_layout_row_group[layout]
        == 1 else CroutonOrder.SPATIAL_MAJOR
    )


# ===----------------------------------------------------------------------=== #
# Transposed packing
# ===----------------------------------------------------------------------=== #

comptime _Word = SIMD[DType.int32, HVX_VECTOR_SIZE // 4]
"""One HVX vector as 4-byte words, the unit a 2-byte transpose moves."""

comptime _WORDS = HVX_VECTOR_SIZE // 4
"""Words in one HVX vector, and source rows in one transposed block."""


@inline(.always)
def _transpose_words(mut words: Array[_Word, _WORDS]):
    """Transposes a square matrix of 4-byte words held one row per vector.

    Each stage swaps `span`-word blocks between rows `span` apart, so after
    the stages for every power-of-two span, row `i` holds column `i`.
    """
    comptime if not _has_hvx_128b():
        var rows = words.copy()
        for row in range(_WORDS):
            for column in range(_WORDS):
                words[row][column] = rows[column][row]
        return
    comptime for stage in range(5):
        comptime span = (_WORDS // 2) >> stage
        comptime for row in range(_WORDS):
            comptime if row & span == 0:
                var pair = vshuffvdd(
                    words[row + span], words[row], Int32(span * 4)
                )
                words[row] = pair.slice[_WORDS, offset=0]()
                words[row + span] = pair.slice[_WORDS, offset=_WORDS]()


@inline(.always)
def _pack_transposed_block[
    edge: Bool,
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    grid: _Grid[dtype],
    row_pair: Int,
    column_tile: Int,
):
    """Packs the two Croutons of rows `64 * row_pair` in one Crouton column.

    Source row `c` of the block is matrix column `32 * column_tile + c`, and
    its two adjacent 4-byte elements are a row pair of one Crouton column, so
    after a word transpose vector `g` is Crouton vector `g` of the upper
    Crouton and vector `16 + g` that of the lower one. The edge variant zeroes
    the columns and rows outside the matrix and skips a lower Crouton past
    the bottom of the grid.
    """
    comptime width = _VectorWidth[dtype]
    comptime tile_rows = crouton_tile_rows[dtype]()
    comptime half = _WORDS // 2
    comptime assert _WORDS == CROUTON_DEPTH, "a block spans one Crouton column"
    comptime assert width == 2 * _WORDS, "a word holds a row pair"
    comptime row_alignment = _vector_alignment[dtype, alignment.matrix]()
    comptime crouton_alignment = _vector_alignment[dtype, alignment.croutons]()

    var column_stride = Int(src.dynamic_stride(1))
    var first_row = row_pair * width
    var block = (
        src.unsafe_ptr()
        .unsafe_bitcast[Scalar[dtype]]()
        .unsafe_offset(first_row + column_tile * CROUTON_DEPTH * column_stride)
    )
    var valid_columns = grid.cols - column_tile * CROUTON_DEPTH
    var mask = _column_mask[dtype, width](grid.rows - first_row)
    var words = Array[_Word, _WORDS](uninitialized=True)
    comptime for c in range(_WORDS):
        var column = block.unsafe_offset(c * column_stride)
        comptime if edge:
            if c < valid_columns:
                words[c] = bitcast[DType.int32, _WORDS](
                    masked_load[size=width, alignment=row_alignment](
                        column, mask, SIMD[dtype, width](0)
                    )
                )
            else:
                words[c] = _Word(0)
        else:
            words[c] = bitcast[DType.int32, _WORDS](
                column.unsafe_load[width=width, alignment=row_alignment]()
            )

    _transpose_words(words)

    comptime for upper in range(2):
        var row_tile = 2 * row_pair + upper
        comptime if edge and upper == 1:
            if row_tile * tile_rows >= align_up(grid.rows, tile_rows):
                return
        var crouton = dst.tile[tile_rows, CROUTON_DEPTH](
            Coord(row_tile, column_tile)
        )
        comptime for g in range(half):
            crouton.raw_store[width=width, alignment=crouton_alignment](
                g * width,
                bitcast[dtype, width](words[upper * half + g]),
            )


@inline(.always)
def _pack_transposed_croutons[
    alignment: _Alignment,
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Packs a matrix stored column by column into Croutons.

    The threads take the blocks in turn, row pairs first, so each block is
    written by one thread and the split takes no division.
    """
    comptime width = _VectorWidth[dtype]
    var grid = _Grid[dtype](Int(src.dim[0]()), Int(src.dim[1]()))
    var row_pairs = ceildiv(grid.rows, width)
    var full_row_pairs = grid.rows // width
    var full_columns = grid.cols // CROUTON_DEPTH
    var row_pair = thread_id
    var column_tile = 0
    while row_pair >= row_pairs:
        row_pair -= row_pairs
        column_tile += 1
    while column_tile < grid.column_tiles:
        if row_pair < full_row_pairs and column_tile < full_columns:
            _pack_transposed_block[False, alignment](
                dst, src, grid, row_pair, column_tile
            )
        else:
            _pack_transposed_block[True, alignment](
                dst, src, grid, row_pair, column_tile
            )
        row_pair += num_threads
        while row_pair >= row_pairs:
            row_pair -= row_pairs
            column_tile += 1


@inline(.always)
def _pack_transposed[
    dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
](
    dst: TileTensor[mut=True, dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int,
    num_threads: Int,
):
    """Packs with the variant that matches the alignment of both sides.

    The caller checks that `src_dtype` is `dtype`.
    """
    if not _is_vector_aligned[dtype](Int(dst.unsafe_ptr()), 0):
        _pack_transposed_croutons[_Alignment(False, False)](
            dst, src, thread_id, num_threads
        )
    elif _is_vector_aligned[dtype](
        Int(src.unsafe_ptr()), Int(src.dynamic_stride(1))
    ):
        _pack_transposed_croutons[_Alignment(True, True)](
            dst, src, thread_id, num_threads
        )
    else:
        _pack_transposed_croutons[_Alignment(False, True)](
            dst, src, thread_id, num_threads
        )


# ===----------------------------------------------------------------------=== #
# Public API
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def to_crouton[
    dst_dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
    //,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int = 0,
    num_threads: Int = 1,
):
    """Converts a logical matrix into the crouton layout carried by `dst`.

    `dst` covers `src` rounded up to whole Croutons, and the padding is
    zero-filled. A source with unit column stride and the same element width
    converts one HVX vector per row: blocks inside the matrix use plain
    loads, edge blocks use masked loads, and row groups below the matrix use
    broadcast zero stores. Physical destination addresses always come from
    `dst.layout`; other source layouts use the scalar reference path.

    Safety:
        An edge block's masked load reads the whole HVX vector, so `src`
        must be readable up to 128 bytes past its last element.
    """
    _validate_conversion(dst, src, thread_id, num_threads)

    var rows = Int(src.dim[0]())
    var cols = Int(src.dim[1]())
    var crouton_rows = Int(dst.dim[0]())
    var crouton_cols = Int(dst.dim[1]())
    _validate_padded_extent[dst_dtype](crouton_rows, crouton_cols, rows, cols)
    _validate_crouton_layout[dst_dtype](dst.layout, crouton_rows, crouton_cols)
    comptime if (
        size_of[src_dtype]() == size_of[dst_dtype]()
        and src_layout.flat_rank == 2
    ):
        if Int(src.dynamic_stride(1)) == 1:
            _pack_vectorized[_crouton_order[dst_layout]()](
                dst, src, thread_id, num_threads
            )
            return
    comptime if (
        src_dtype == dst_dtype
        and size_of[dst_dtype]() == 2
        and src_layout.flat_rank == 2
        and _crouton_order[dst_layout]() == CroutonOrder.SPATIAL_MAJOR
    ):
        if Int(src.dynamic_stride(0)) == 1:
            _pack_transposed(dst, src, thread_id, num_threads)
            return

    _copy_padded_by_logical_coordinates(dst, src, thread_id, num_threads)


@__llvm_metadata(`llvm.hexagon_hvx`)
def from_crouton[
    dst_dtype: DType,
    src_dtype: DType,
    dst_layout: TensorLayout,
    src_layout: TensorLayout,
    //,
](
    dst: TileTensor[mut=True, dst_dtype, dst_layout, ...],
    src: TileTensor[mut=False, src_dtype, src_layout, ...],
    thread_id: Int = 0,
    num_threads: Int = 1,
):
    """Converts from the crouton layout carried by `src` into `dst`.

    `src` covers `dst` rounded up to whole Croutons; only the `dst` region is
    written and the padding is ignored. A destination with unit column
    stride and the same element width converts one HVX vector per row, with
    byte-enable stores on edge blocks. Physical source addresses always come
    from `src.layout`; other destination layouts use the scalar reference
    path.
    """
    _validate_conversion(dst, src, thread_id, num_threads)

    var rows = Int(dst.dim[0]())
    var cols = Int(dst.dim[1]())
    var crouton_rows = Int(src.dim[0]())
    var crouton_cols = Int(src.dim[1]())
    _validate_padded_extent[src_dtype](crouton_rows, crouton_cols, rows, cols)
    _validate_crouton_layout[src_dtype](src.layout, crouton_rows, crouton_cols)
    comptime if (
        size_of[src_dtype]() == size_of[dst_dtype]()
        and dst_layout.flat_rank == 2
    ):
        if Int(dst.dynamic_stride(1)) == 1:
            _unpack_vectorized[_crouton_order[src_layout]()](
                dst, src, thread_id, num_threads
            )
            return

    _copy_matrix_by_logical_coordinates(dst, src, thread_id, num_threads)
