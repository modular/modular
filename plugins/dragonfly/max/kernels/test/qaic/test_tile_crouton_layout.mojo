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
"""Exercise plain and nested Crouton TileTensor layouts."""

from std.math import align_up, ceildiv
from std.memory import alloc, Layout, bitcast
from std.sys import size_of
from std.testing import TestSuite, assert_equal
from std.utils.coord import Coord

from layout import TensorLayout, TileTensor, col_major, row_major
from builtin_kernels.qaic.tile.crouton_convert import from_crouton, to_crouton
from builtin_kernels.qaic.tile.crouton_layout import (
    CROUTON_DEPTH,
    CROUTON_SUBTILE_BYTES,
    CROUTON_TILE_BYTES,
    CroutonAtomLayout,
    CroutonGridOrder,
    CroutonOrder,
    assert_one_crouton,
    crouton_atom_layout,
    crouton_layout,
    crouton_row_group,
    crouton_tile_cols,
    crouton_tile_elements,
    crouton_tile_rows,
)


def _expected_atom_offset[
    dtype: DType, order: CroutonOrder
](row: Int, column: Int) -> Int:
    comptime row_group = (
        1 if order
        == CroutonOrder.CHANNEL_MAJOR else CROUTON_SUBTILE_BYTES
        // size_of[dtype]()
    )
    return (
        (row // row_group) * (CROUTON_DEPTH * row_group)
        + column * row_group
        + row % row_group
    )


def _is_positive_zero[dtype: DType](value: Scalar[dtype]) -> Bool:
    """The converters write padding as +0. `-0.0` compares equal to zero, so
    the check compares bits."""
    comptime if size_of[dtype]() == 2:
        return bitcast[DType.uint16](value) == 0
    else:
        return bitcast[DType.uint8](value) == 0


def _expected_storage_offset[
    dtype: DType,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
](rows: Int, columns: Int, row: Int, column: Int,) -> Int:
    comptime tile_rows = CROUTON_TILE_BYTES // (
        CROUTON_DEPTH * size_of[dtype]()
    )
    comptime tile_elements = CROUTON_TILE_BYTES // size_of[dtype]()
    var row_tile_count = ceildiv(rows, tile_rows)
    var column_tile_count = ceildiv(columns, CROUTON_DEPTH)
    var row_tile = row // tile_rows
    var column_tile = column // CROUTON_DEPTH
    var tile_index: Int

    comptime if grid_order == CroutonGridOrder.ROW_MAJOR:
        tile_index = row_tile * column_tile_count + column_tile
    else:
        tile_index = column_tile * row_tile_count + row_tile

    return tile_index * tile_elements + _expected_atom_offset[dtype, order](
        row % tile_rows, column % CROUTON_DEPTH
    )


def _check_atom_layout[dtype: DType, order: CroutonOrder](label: String) raises:
    comptime tile_rows = CROUTON_TILE_BYTES // (
        CROUTON_DEPTH * size_of[dtype]()
    )
    comptime tile_elements = CROUTON_TILE_BYTES // size_of[dtype]()

    var layout = crouton_atom_layout[dtype, order]()
    var seen = List[Bool](length=tile_elements, fill=False)

    for row in range(tile_rows):
        for column in range(CROUTON_DEPTH):
            var actual = Int(layout(Coord(row, column)))
            var expected = _expected_atom_offset[dtype, order](row, column)

            if actual != expected:
                raise Error(label + " atom address mismatch")
            if actual < 0 or actual >= tile_elements:
                raise Error(label + " atom address is out of range")
            if seen[actual]:
                raise Error(label + " atom address collision")
            seen[actual] = True

    for element in range(tile_elements):
        if not seen[element]:
            raise Error(label + " atom address hole")


def _check_static_layout[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
](label: String) raises:
    var layout = crouton_layout[dtype, rows, columns, order, grid_order]()

    for row in range(rows):
        for column in range(columns):
            var actual = Int(layout(Coord(row, column)))
            var expected = _expected_storage_offset[dtype, order, grid_order](
                rows, columns, row, column
            )
            if actual != expected:
                raise Error(label + " matrix address mismatch")


def _check_dynamic_layout[
    dtype: DType,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
](rows: Int, columns: Int, label: String) raises:
    var layout = crouton_layout[dtype, order, grid_order](rows, columns)

    for row in range(rows):
        for column in range(columns):
            var actual = Int(layout(Coord(row, column)))
            var expected = _expected_storage_offset[dtype, order, grid_order](
                rows, columns, row, column
            )
            if actual != expected:
                raise Error(label + " matrix address mismatch")


def _check_conversion[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
    CroutonLayoutType: TensorLayout,
](
    crouton_layout_value: CroutonLayoutType,
    num_threads: Int,
    modulus: Int,
    label: String,
) raises:
    """Checks physical placement, padding, sharding, and a logical round trip.

    The Crouton storage covers the matrix rounded up to whole tiles. Padding
    must be zero after packing, and unpacking into a wider parent must leave
    the guard columns and guard row untouched.
    """
    comptime elements = rows * columns
    comptime crouton_elements = align_up(
        rows, crouton_tile_rows[dtype]()
    ) * align_up(columns, CROUTON_DEPTH)
    comptime guard_columns = columns + CROUTON_DEPTH
    comptime guard_elements = (rows + 1) * guard_columns
    comptime sentinel = Scalar[dtype](101)

    var source_storage = Array[Scalar[dtype], elements](
        fill_with=lambda i: Scalar[dtype](i % modulus)
    )
    var restored_storage = Array[Scalar[dtype], elements](fill=sentinel)
    var crouton_storage = Array[Scalar[dtype], crouton_elements](fill=sentinel)
    var guarded_storage = Array[Scalar[dtype], guard_elements](fill=sentinel)

    var source = TileTensor(source_storage, row_major[rows, columns]())
    var crouton = TileTensor(crouton_storage, crouton_layout_value)
    var restored = TileTensor(restored_storage, row_major[rows, columns]())
    var guarded = TileTensor(
        guarded_storage, row_major[rows + 1, guard_columns]()
    )

    for thread_id in range(num_threads):
        to_crouton(crouton, source, thread_id, num_threads)

    var is_matrix_element = List[Bool](length=crouton_elements, fill=False)
    for row in range(rows):
        for column in range(columns):
            var crouton_index = _expected_storage_offset[
                dtype, order, grid_order
            ](rows, columns, row, column)
            var source_index = row * columns + column
            if crouton_storage[crouton_index] != source_storage[source_index]:
                raise Error(label + " physical storage mismatch")
            is_matrix_element[crouton_index] = True
    for index in range(crouton_elements):
        if not is_matrix_element[index] and not _is_positive_zero(
            crouton_storage[index]
        ):
            raise Error(label + " padding is not zero")

    for thread_id in range(num_threads):
        from_crouton(restored, crouton, thread_id, num_threads)

    for index in range(elements):
        if restored_storage[index] != source_storage[index]:
            raise Error(label + " round-trip mismatch")

    var guarded_view = guarded.tile[rows, columns](Coord(0, 0))
    for thread_id in range(num_threads):
        from_crouton(guarded_view, crouton, thread_id, num_threads)

    for row in range(rows + 1):
        for column in range(guard_columns):
            var actual = guarded.load(Coord(row, column))
            if row < rows and column < columns:
                if actual != source.load(Coord(row, column)):
                    raise Error(label + " strided round-trip mismatch")
            elif actual != sentinel:
                raise Error(label + " unpack wrote outside the matrix")


def _check_noncontiguous_conversion[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
    CroutonLayoutType: TensorLayout,
](
    crouton_layout_value: CroutonLayoutType,
    num_threads: Int,
    modulus: Int,
    label: String,
) raises:
    """Checks conversion through non-contiguous logical source and destination views.
    """
    comptime elements = rows * columns
    comptime crouton_elements = align_up(
        rows, crouton_tile_rows[dtype]()
    ) * align_up(columns, CROUTON_DEPTH)
    var source_storage = Array[Scalar[dtype], elements](fill=0)
    var crouton_storage = Array[Scalar[dtype], crouton_elements](fill=101)
    var restored_storage = Array[Scalar[dtype], elements](fill=101)

    var source = TileTensor(source_storage, col_major[rows, columns]())
    var crouton = TileTensor(crouton_storage, crouton_layout_value)
    var restored = TileTensor(restored_storage, col_major[rows, columns]())

    for row in range(rows):
        for column in range(columns):
            source.store(
                Coord(row, column),
                Scalar[dtype]((row * columns + column) % modulus),
            )

    for thread_id in range(num_threads):
        to_crouton(crouton, source, thread_id, num_threads)

    for row in range(rows):
        for column in range(columns):
            var crouton_index = _expected_storage_offset[
                dtype, order, grid_order
            ](rows, columns, row, column)
            var expected = Scalar[dtype]((row * columns + column) % modulus)
            if crouton_storage[crouton_index] != expected:
                raise Error(label + " pack mismatch")
            crouton_storage[crouton_index] = Scalar[dtype](0)

    for index in range(crouton_elements):
        if not _is_positive_zero(crouton_storage[index]):
            raise Error(label + " padding is not zero")
    for thread_id in range(num_threads):
        to_crouton(crouton, source, thread_id, num_threads)

    for thread_id in range(num_threads):
        from_crouton(restored, crouton, thread_id, num_threads)

    for row in range(rows):
        for column in range(columns):
            var expected = Scalar[dtype]((row * columns + column) % modulus)
            if restored.load(Coord(row, column)) != expected:
                raise Error(label + " unpack mismatch")


def _check_crouton_subview_conversion[
    dtype: DType,
    parent_rows: Int,
    parent_columns: Int,
    view_row_tiles: Int,
    view_column_tiles: Int,
    view_row_index: Int,
    view_column_index: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
](num_threads: Int, modulus: Int, label: String) raises:
    """Checks conversion through a Crouton-aligned view of a larger grid."""
    comptime tile_rows = crouton_tile_rows[dtype]()
    comptime view_rows = view_row_tiles * tile_rows
    comptime view_columns = view_column_tiles * CROUTON_DEPTH
    comptime parent_elements = parent_rows * parent_columns
    comptime view_elements = view_rows * view_columns
    comptime first_row = view_row_index * view_rows
    comptime first_column = view_column_index * view_columns
    comptime sentinel = Scalar[dtype](127)

    var source_storage = Array[Scalar[dtype], view_elements](
        fill_with=lambda i: Scalar[dtype](i % modulus)
    )
    var parent_storage = Array[Scalar[dtype], parent_elements](fill=sentinel)
    var restored_storage = Array[Scalar[dtype], view_elements](fill=sentinel)

    var source = TileTensor(
        source_storage, row_major[view_rows, view_columns]()
    )
    var parent = TileTensor(
        parent_storage,
        crouton_layout[dtype, parent_rows, parent_columns, order, grid_order](),
    )
    var view = parent.tile[view_rows, view_columns](
        Coord(view_row_index, view_column_index)
    )
    var restored = TileTensor(
        restored_storage, row_major[view_rows, view_columns]()
    )

    for thread_id in range(num_threads):
        to_crouton(view, source, thread_id, num_threads)

    for row in range(parent_rows):
        for column in range(parent_columns):
            var actual = parent.load(Coord(row, column))
            if (
                row >= first_row
                and row < first_row + view_rows
                and column >= first_column
                and column < first_column + view_columns
            ):
                var local_row = row - first_row
                var local_column = column - first_column
                var expected = source.load(Coord(local_row, local_column))
                if actual != expected:
                    raise Error(label + " pack mismatch")
            elif actual != sentinel:
                raise Error(label + " wrote outside the selected view")

    for thread_id in range(num_threads):
        from_crouton(restored, view, thread_id, num_threads)

    for index in range(view_elements):
        if restored_storage[index] != source_storage[index]:
            raise Error(label + " round-trip mismatch")


def _check_vector_aligned_conversion[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
](
    source_offset: Int, crouton_offset: Int, num_threads: Int, label: String
) raises:
    """Checks conversion through heap buffers with a known vector alignment.

    The buffers start on a 128-byte boundary, so the offsets in elements
    select which conversion path runs: zero offsets with a vector-multiple
    row pitch reach the fully aligned path, and a non-zero offset moves the
    rows or the Croutons off the vector boundary.
    """
    comptime elements = rows * columns
    comptime crouton_elements = align_up(
        rows, crouton_tile_rows[dtype]()
    ) * align_up(columns, CROUTON_DEPTH)
    comptime modulus = 97

    comptime StorageLayout = Layout[Scalar[dtype], alignment=.of_bytes[128]()]

    var source_storage = alloc(
        StorageLayout(length=elements + source_offset)
    ).into_managed()
    var crouton_storage = alloc(
        StorageLayout(length=crouton_elements + crouton_offset)
    ).into_managed()
    var restored_storage = alloc(
        StorageLayout(length=elements + source_offset)
    ).into_managed()
    var source_ptr = source_storage.unsafe_ptr().unsafe_offset(source_offset)
    var crouton_ptr = crouton_storage.unsafe_ptr().unsafe_offset(crouton_offset)
    var restored_ptr = restored_storage.unsafe_ptr().unsafe_offset(
        source_offset
    )

    for index in range(elements):
        source_ptr.unsafe_offset(index).unsafe_write(
            Scalar[dtype](index % modulus)
        )
        restored_ptr.unsafe_offset(index).unsafe_write(Scalar[dtype](0))
    for index in range(crouton_elements):
        crouton_ptr.unsafe_offset(index).unsafe_write(Scalar[dtype](101))

    var source = TileTensor(ptr=source_ptr, layout=row_major[rows, columns]())
    var crouton = TileTensor(
        ptr=crouton_ptr,
        layout=crouton_layout[dtype, order, grid_order](rows, columns),
    )
    var restored = TileTensor(
        ptr=restored_ptr, layout=row_major[rows, columns]()
    )

    for thread_id in range(num_threads):
        to_crouton(crouton, source, thread_id, num_threads)

    var is_matrix_element = List[Bool](length=crouton_elements, fill=False)
    for row in range(rows):
        for column in range(columns):
            var crouton_index = _expected_storage_offset[
                dtype, order, grid_order
            ](rows, columns, row, column)
            var expected = Scalar[dtype]((row * columns + column) % modulus)
            if (
                crouton_ptr.unsafe_offset(crouton_index).unsafe_load()
                != expected
            ):
                raise Error(label + " pack mismatch")
            is_matrix_element[crouton_index] = True
    for index in range(crouton_elements):
        if not is_matrix_element[index] and not _is_positive_zero(
            crouton_ptr.unsafe_offset(index).unsafe_load()
        ):
            raise Error(label + " padding is not zero")

    for thread_id in range(num_threads):
        from_crouton(restored, crouton, thread_id, num_threads)

    for index in range(elements):
        if (
            restored_ptr.unsafe_offset(index).unsafe_load()
            != source_ptr.unsafe_offset(index).unsafe_load()
        ):
            raise Error(label + " round-trip mismatch")


def _check_transposed_conversion[
    dtype: DType,
    rows: Int,
    columns: Int,
    grid_order: CroutonGridOrder,
](
    source_offset: Int, crouton_offset: Int, num_threads: Int, label: String
) raises:
    """Checks packing a matrix stored column by column.

    A [rows, columns] matrix in [columns, rows] storage is a transposed
    weight; it packs with a word transpose, which this checks element by
    element along with the zero padding and the round trip.
    """
    comptime elements = rows * columns
    comptime crouton_elements = align_up(
        rows, crouton_tile_rows[dtype]()
    ) * align_up(columns, CROUTON_DEPTH)
    comptime modulus = 97
    comptime order = CroutonOrder.SPATIAL_MAJOR

    comptime StorageLayout = Layout[Scalar[dtype], alignment=.of_bytes[128]()]

    var source_storage = alloc(
        StorageLayout(length=elements + source_offset)
    ).into_managed()
    var crouton_storage = alloc(
        StorageLayout(length=crouton_elements + crouton_offset)
    ).into_managed()
    var restored_storage = alloc(
        StorageLayout(length=elements + source_offset)
    ).into_managed()
    var source_ptr = source_storage.unsafe_ptr().unsafe_offset(source_offset)
    var crouton_ptr = crouton_storage.unsafe_ptr().unsafe_offset(crouton_offset)
    var restored_ptr = restored_storage.unsafe_ptr().unsafe_offset(
        source_offset
    )

    for column in range(columns):
        for row in range(rows):
            var index = column * rows + row
            source_ptr.unsafe_offset(index).unsafe_write(
                Scalar[dtype]((row * columns + column) % modulus)
            )
            restored_ptr.unsafe_offset(index).unsafe_write(Scalar[dtype](0))
    for index in range(crouton_elements):
        crouton_ptr.unsafe_offset(index).unsafe_write(Scalar[dtype](101))

    var source = TileTensor(ptr=source_ptr, layout=col_major[rows, columns]())
    var crouton = TileTensor(
        ptr=crouton_ptr,
        layout=crouton_layout[dtype, order, grid_order](rows, columns),
    )
    var restored = TileTensor(
        ptr=restored_ptr, layout=col_major[rows, columns]()
    )

    for thread_id in range(num_threads):
        to_crouton(crouton, source, thread_id, num_threads)

    var is_matrix_element = List[Bool](length=crouton_elements, fill=False)
    for row in range(rows):
        for column in range(columns):
            var crouton_index = _expected_storage_offset[
                dtype, order, grid_order
            ](rows, columns, row, column)
            var expected = Scalar[dtype]((row * columns + column) % modulus)
            if (
                crouton_ptr.unsafe_offset(crouton_index).unsafe_load()
                != expected
            ):
                raise Error(label + " pack mismatch")
            is_matrix_element[crouton_index] = True
    for index in range(crouton_elements):
        if not is_matrix_element[index] and not _is_positive_zero(
            crouton_ptr.unsafe_offset(index).unsafe_load()
        ):
            raise Error(label + " padding is not zero")

    for thread_id in range(num_threads):
        from_crouton(restored, crouton, thread_id, num_threads)

    for index in range(elements):
        if (
            restored_ptr.unsafe_offset(index).unsafe_load()
            != source_ptr.unsafe_offset(index).unsafe_load()
        ):
            raise Error(label + " round-trip mismatch")


def test_plain_tile_tensor_access_and_tiling() raises:
    """Uses ordinary row-major and column-major TileTensor layouts."""
    comptime ROWS = 4
    comptime COLUMNS = 8
    comptime ELEMENTS = ROWS * COLUMNS

    var row_storage = Array[Int32, ELEMENTS](fill=-1)
    var column_storage = Array[Int32, ELEMENTS](fill=-1)
    var row_tensor = TileTensor(row_storage, row_major[ROWS, COLUMNS]())
    var column_tensor = TileTensor(column_storage, col_major[ROWS, COLUMNS]())

    for row in range(ROWS):
        for column in range(COLUMNS):
            var value = Int32(row * COLUMNS + column)
            row_tensor.store(Coord(row, column), value)
            column_tensor.store(Coord(row, column), value)

    for row in range(ROWS):
        for column in range(COLUMNS):
            var value = Int32(row * COLUMNS + column)
            assert_equal(row_tensor.load(Coord(row, column)), value)
            assert_equal(column_tensor[Coord(row, column)], value)
            assert_equal(
                row_storage[row * COLUMNS + column],
                value,
            )
            assert_equal(column_storage[column * ROWS + row], value)

    var row_tile = row_tensor.tile[2, 4](Coord(1, 1))
    var column_tile = column_tensor.tile[2, 4](Coord(1, 1))
    assert_equal(row_tile[Coord(0, 0)], Int32(2 * COLUMNS + 4))
    assert_equal(row_tile[Coord(1, 3)], Int32(3 * COLUMNS + 7))
    assert_equal(column_tile[Coord(0, 0)], Int32(2 * COLUMNS + 4))
    assert_equal(column_tile[Coord(1, 3)], Int32(3 * COLUMNS + 7))


def test_crouton_metadata_is_dtype_generic() raises:
    if crouton_tile_cols() != CROUTON_DEPTH:
        raise Error("crouton depth must be 32")
    if crouton_tile_rows[DType.float16]() != 32:
        raise Error("fp16 tile row extent must be 32")
    if crouton_tile_rows[DType.bfloat16]() != 32:
        raise Error("bf16 tile row extent must be 32")
    if crouton_tile_rows[DType.int8]() != 64:
        raise Error("int8 tile row extent must be 64")
    if crouton_tile_elements[DType.float16]() != 1024:
        raise Error("fp16 tile element count must be 1024")
    if crouton_tile_elements[DType.int8]() != 2048:
        raise Error("int8 tile element count must be 2048")
    if crouton_row_group[DType.float16]() != 2:
        raise Error("fp16 spatial-major row group must be 2")
    if crouton_row_group[DType.int8]() != 4:
        raise Error("int8 spatial-major row group must be 4")
    if crouton_row_group[DType.int8, CroutonOrder.CHANNEL_MAJOR]() != 1:
        raise Error("channel-major row group must be 1")


def test_crouton_atom_layouts_are_bijective() raises:
    _check_atom_layout[DType.float16, CroutonOrder.SPATIAL_MAJOR](
        "fp16 spatial-major"
    )
    _check_atom_layout[DType.float16, CroutonOrder.CHANNEL_MAJOR](
        "fp16 channel-major"
    )
    _check_atom_layout[DType.bfloat16, CroutonOrder.SPATIAL_MAJOR](
        "bf16 spatial-major"
    )
    _check_atom_layout[DType.int8, CroutonOrder.SPATIAL_MAJOR](
        "int8 spatial-major"
    )
    _check_atom_layout[DType.int8, CroutonOrder.CHANNEL_MAJOR](
        "int8 channel-major"
    )


def test_static_crouton_layouts_map_logical_coordinates() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    _check_static_layout[DType.float16, 64, 96, SM, RM](
        "fp16 spatial-major row grid"
    )
    _check_static_layout[DType.float16, 64, 96, SM, COLM](
        "fp16 spatial-major column grid"
    )
    _check_static_layout[DType.float16, 64, 96, CM, RM](
        "fp16 channel-major row grid"
    )
    _check_static_layout[DType.float16, 64, 96, CM, COLM](
        "fp16 channel-major column grid"
    )
    _check_static_layout[DType.int8, 128, 64, SM, COLM](
        "int8 spatial-major column grid"
    )
    _check_static_layout[DType.uint8, 128, 64, CM, RM](
        "uint8 channel-major row grid"
    )


def test_dynamic_crouton_layouts_map_logical_coordinates() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    _check_dynamic_layout[DType.float16, SM, RM](
        64, 96, "fp16 spatial-major row grid"
    )
    _check_dynamic_layout[DType.float16, SM, COLM](
        64, 96, "fp16 spatial-major column grid"
    )
    _check_dynamic_layout[DType.float16, CM, COLM](
        64, 96, "fp16 channel-major column grid"
    )
    _check_dynamic_layout[DType.float16, CM, RM](
        64, 96, "fp16 channel-major row grid"
    )
    _check_dynamic_layout[DType.int8, SM, RM](
        128, 64, "int8 spatial-major row grid"
    )
    _check_dynamic_layout[DType.uint8, CM, COLM](
        128, 64, "uint8 channel-major column grid"
    )


def test_crouton_tensor_uses_logical_coordinates() raises:
    comptime ROWS = 64
    comptime COLUMNS = 96
    comptime ELEMENTS = ROWS * COLUMNS
    comptime ORDER = CroutonOrder.SPATIAL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var storage = Array[UInt16, ELEMENTS](fill_with=lambda i: UInt16(i))

    var row_tensor = TileTensor(
        storage,
        crouton_layout[DType.uint16, ROWS, COLUMNS, ORDER, RM](),
    )
    var column_tensor = TileTensor(
        storage,
        crouton_layout[DType.uint16, ROWS, COLUMNS, ORDER, COLM](),
    )

    for row in range(ROWS):
        for column in range(COLUMNS):
            var row_offset = _expected_storage_offset[DType.uint16, ORDER, RM](
                ROWS, COLUMNS, row, column
            )
            var column_offset = _expected_storage_offset[
                DType.uint16, ORDER, COLM
            ](ROWS, COLUMNS, row, column)
            assert_equal(row_tensor[Coord(row, column)], UInt16(row_offset))
            assert_equal(
                column_tensor[Coord(row, column)], UInt16(column_offset)
            )


def test_crouton_tile_views_preserve_layout_metadata() raises:
    """Selects one Crouton and views spanning adjacent Croutons."""
    comptime ROWS = 64
    comptime COLUMNS = 128
    comptime ELEMENTS = ROWS * COLUMNS
    comptime TILE_ROWS = crouton_tile_rows[DType.uint16]()
    comptime TILE_ELEMENTS = crouton_tile_elements[DType.uint16]()
    comptime ORDER = CroutonOrder.SPATIAL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var storage = Array[UInt16, ELEMENTS](fill_with=lambda i: UInt16(i))

    var row_tensor = TileTensor(
        storage,
        crouton_layout[DType.uint16, ROWS, COLUMNS, ORDER, RM](),
    )
    var column_tensor = TileTensor(
        storage,
        crouton_layout[DType.uint16, ROWS, COLUMNS, ORDER, COLM](),
    )

    var single = row_tensor.tile[TILE_ROWS, CROUTON_DEPTH](Coord(1, 2))
    comptime SingleLayout = type_of(single).LayoutType
    assert_equal(SingleLayout._shape_types[0].ParamListType[0].static_value, 2)
    assert_equal(SingleLayout._shape_types[0].ParamListType[1].static_value, 16)
    assert_equal(SingleLayout._shape_types[1].static_value, 32)
    assert_equal(SingleLayout._stride_types[0].ParamListType[0].static_value, 1)
    assert_equal(
        SingleLayout._stride_types[0].ParamListType[1].static_value, 64
    )
    assert_equal(SingleLayout._stride_types[1].static_value, 2)

    for row in range(TILE_ROWS):
        for column in range(CROUTON_DEPTH):
            var expected = _expected_storage_offset[DType.uint16, ORDER, RM](
                ROWS, COLUMNS, row + TILE_ROWS, column + 2 * CROUTON_DEPTH
            )
            assert_equal(single[Coord(row, column)], UInt16(expected))

    var weight_view = row_tensor.tile[TILE_ROWS, 2 * CROUTON_DEPTH](Coord(0, 1))
    comptime WeightLayout = type_of(weight_view).LayoutType
    assert_equal(WeightLayout._shape_types[1].ParamListType[1].static_value, 2)
    assert_equal(
        WeightLayout._stride_types[1].ParamListType[1].static_value, 1024
    )

    for row in range(TILE_ROWS):
        for column in range(2 * CROUTON_DEPTH):
            var expected = _expected_storage_offset[DType.uint16, ORDER, RM](
                ROWS, COLUMNS, row, column + 2 * CROUTON_DEPTH
            )
            assert_equal(weight_view[Coord(row, column)], UInt16(expected))

    var activation_view = row_tensor.tile[2 * TILE_ROWS, CROUTON_DEPTH](
        Coord(0, 0)
    )
    comptime ActivationLayout = type_of(activation_view).LayoutType
    assert_equal(
        ActivationLayout._shape_types[0].ParamListType[2].static_value, 2
    )
    assert_equal(
        ActivationLayout._stride_types[0].ParamListType[2].static_value, 4096
    )

    for row in range(2 * TILE_ROWS):
        for column in range(CROUTON_DEPTH):
            var expected = _expected_storage_offset[DType.uint16, ORDER, RM](
                ROWS, COLUMNS, row, column
            )
            assert_equal(activation_view[Coord(row, column)], UInt16(expected))

    var column_weight_view = column_tensor.tile[TILE_ROWS, 2 * CROUTON_DEPTH](
        Coord(0, 1)
    )
    for row in range(TILE_ROWS):
        for column in range(2 * CROUTON_DEPTH):
            var expected = _expected_storage_offset[DType.uint16, ORDER, COLM](
                ROWS, COLUMNS, row, column + 2 * CROUTON_DEPTH
            )
            assert_equal(
                column_weight_view[Coord(row, column)], UInt16(expected)
            )

    # The inner atom remains the same when the outer grid order changes.
    comptime ColumnWeightLayout = type_of(column_weight_view).LayoutType
    assert_equal(
        ColumnWeightLayout._shape_types[0].ParamListType[0].static_value, 2
    )
    assert_equal(
        ColumnWeightLayout._stride_types[0].ParamListType[1].static_value, 64
    )


def test_assert_one_crouton_accepts_one_crouton() raises:
    """Accepts atoms and one-crouton views; a rejection fails to compile."""
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    assert_one_crouton[DType.float16, CroutonAtomLayout[DType.float16, SM]]()
    assert_one_crouton[DType.int8, CroutonAtomLayout[DType.int8, SM]]()
    assert_one_crouton[DType.float16, CroutonAtomLayout[DType.float16, CM]]()

    var storage = Array[Float16, 64 * 128](fill=0)
    var spatial = TileTensor(
        storage, crouton_layout[DType.float16, 64, 128, SM]()
    )
    var channel = TileTensor(
        storage, crouton_layout[DType.float16, 64, 128, CM, COLM]()
    )
    var spatial_tile = spatial.tile[32, CROUTON_DEPTH](Coord(1, 2))
    var channel_tile = channel.tile[32, CROUTON_DEPTH](Coord(1, 2))
    assert_one_crouton[DType.float16, type_of(spatial_tile).LayoutType]()
    assert_one_crouton[DType.float16, type_of(channel_tile).LayoutType]()
    # Tile (1, 2) is Crouton 6 in a 2x4 row-major grid and Crouton 5 in a
    # column-major grid.
    assert_equal(
        Int(spatial_tile.unsafe_ptr()) - Int(spatial.unsafe_ptr()),
        6 * CROUTON_TILE_BYTES,
    )
    assert_equal(
        Int(channel_tile.unsafe_ptr()) - Int(channel.unsafe_ptr()),
        5 * CROUTON_TILE_BYTES,
    )


def test_static_crouton_conversion_round_trips() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var fp16_layout = crouton_layout[DType.float16, 64, 96, SM, RM]()
    _check_conversion[DType.float16, 64, 96, SM, RM](
        fp16_layout, 5, 97, "fp16 spatial-major static"
    )

    var bf16_layout = crouton_layout[DType.bfloat16, 64, 64, SM, COLM]()
    _check_conversion[DType.bfloat16, 64, 64, SM, COLM](
        bf16_layout, 3, 97, "bf16 spatial-major static"
    )

    var int8_layout = crouton_layout[DType.int8, 128, 64, CM, COLM]()
    _check_conversion[DType.int8, 128, 64, CM, COLM](
        int8_layout, 7, 97, "int8 channel-major static"
    )

    var int8_spatial_layout = crouton_layout[DType.int8, 64, 160, SM, RM]()
    _check_conversion[DType.int8, 64, 160, SM, RM](
        int8_spatial_layout, 5, 97, "int8 spatial-major group and tail"
    )

    var uint8_layout = crouton_layout[DType.uint8, 64, 32, SM, RM]()
    _check_conversion[DType.uint8, 64, 32, SM, RM](
        uint8_layout, 3, 97, "uint8 spatial-major single tile"
    )


def test_channel_major_crouton_conversion_round_trips() raises:
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var single_tile_layout = crouton_layout[DType.float16, 32, 32, CM, RM]()
    _check_conversion[DType.float16, 32, 32, CM, RM](
        single_tile_layout, 3, 97, "fp16 channel-major single tile"
    )

    var row_grid_layout = crouton_layout[DType.float16, 64, 96, CM, RM]()
    _check_conversion[DType.float16, 64, 96, CM, RM](
        row_grid_layout, 4, 97, "fp16 channel-major row grid"
    )

    var column_grid_layout = crouton_layout[DType.float16, 64, 96, CM, COLM]()
    _check_conversion[DType.float16, 64, 96, CM, COLM](
        column_grid_layout, 5, 97, "fp16 channel-major column grid"
    )

    var uint16_layout = crouton_layout[DType.uint16, 64, 64, CM, RM]()
    _check_conversion[DType.uint16, 64, 64, CM, RM](
        uint16_layout, 4, 97, "uint16 channel-major storage"
    )

    var uint8_layout = crouton_layout[DType.uint8, 128, 96, CM, COLM]()
    _check_conversion[DType.uint8, 128, 96, CM, COLM](
        uint8_layout, 7, 97, "uint8 channel-major storage"
    )


def test_crouton_aligned_subview_conversion_round_trips() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    _check_crouton_subview_conversion[
        DType.uint16, 96, 160, 1, 1, 1, 2, SM, RM
    ](3, 97, "spatial-major single Crouton")
    _check_crouton_subview_conversion[
        DType.uint16, 128, 192, 2, 3, 1, 1, SM, COLM
    ](5, 97, "spatial-major rectangular column-major view")
    _check_crouton_subview_conversion[
        DType.uint8, 256, 128, 2, 2, 1, 1, CM, RM
    ](7, 97, "channel-major rectangular row-major view")
    _check_crouton_subview_conversion[
        DType.uint8, 192, 192, 1, 3, 2, 1, CM, COLM
    ](7, 97, "channel-major horizontal column-major view")


def test_channel_major_unpack_respects_strided_destination() raises:
    comptime ROWS = 64
    comptime COLUMNS = 64
    comptime PARENT_COLUMNS = 2 * COLUMNS
    comptime ELEMENTS = ROWS * COLUMNS
    comptime PARENT_ELEMENTS = ROWS * PARENT_COLUMNS
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime SENTINEL = UInt16(65535)
    comptime NUM_THREADS = 4

    var source_storage = Array[UInt16, ELEMENTS](
        fill_with=lambda i: UInt16(i % 97)
    )
    var crouton_storage = Array[UInt16, ELEMENTS](fill=0)
    var parent_storage = Array[UInt16, PARENT_ELEMENTS](fill=SENTINEL)

    var source = TileTensor(source_storage, row_major[ROWS, COLUMNS]())
    var crouton = TileTensor(
        crouton_storage,
        crouton_layout[DType.uint16, ROWS, COLUMNS, CM, RM](),
    )
    var parent = TileTensor(parent_storage, row_major[ROWS, PARENT_COLUMNS]())
    var restored = parent.tile[ROWS, COLUMNS](Coord(0, 1))

    for thread_id in range(NUM_THREADS):
        to_crouton(crouton, source, thread_id, NUM_THREADS)
    for thread_id in range(NUM_THREADS):
        from_crouton(restored, crouton, thread_id, NUM_THREADS)

    for row in range(ROWS):
        for column in range(PARENT_COLUMNS):
            var actual = parent.load(Coord(row, column))
            if column < COLUMNS:
                assert_equal(actual, SENTINEL)
            else:
                var source_column = column - COLUMNS
                assert_equal(
                    actual,
                    source.load(Coord(row, source_column)),
                )


def test_noncontiguous_crouton_conversion_uses_logical_coordinates() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var uint16_layout = crouton_layout[DType.uint16, 32, 64, SM, COLM]()
    _check_noncontiguous_conversion[DType.uint16, 32, 64, SM, COLM](
        uint16_layout, 5, 97, "uint16 spatial-major"
    )

    var uint8_layout = crouton_layout[DType.uint8, 64, 64, CM, RM]()
    _check_noncontiguous_conversion[DType.uint8, 64, 64, CM, RM](
        uint8_layout, 3, 97, "uint8 channel-major"
    )


def test_dynamic_crouton_conversion_round_trips() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var spatial_layout = crouton_layout[DType.float16, SM, COLM](64, 96)
    _check_conversion[DType.float16, 64, 96, SM, COLM](
        spatial_layout, 5, 97, "fp16 spatial-major dynamic"
    )

    var channel_layout = crouton_layout[DType.float16, CM, RM](64, 96)
    _check_conversion[DType.float16, 64, 96, CM, RM](
        channel_layout, 4, 97, "fp16 channel-major dynamic"
    )

    var uint8_layout = crouton_layout[DType.uint8, CM, COLM](128, 64)
    _check_conversion[DType.uint8, 128, 64, CM, COLM](
        uint8_layout, 7, 97, "uint8 channel-major dynamic"
    )


def test_padded_crouton_layout_rounds_up_to_whole_tiles() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var static_storage = Array[Float16, 64 * 128](fill=0)
    var static_tensor = TileTensor(
        static_storage, crouton_layout[DType.float16, 45, 99, SM, RM]()
    )
    assert_equal(Int(static_tensor.dim[0]()), 64)
    assert_equal(Int(static_tensor.dim[1]()), 128)

    var dynamic_storage = Array[Int8, 128 * 64](fill=0)
    var dynamic_tensor = TileTensor(
        dynamic_storage, crouton_layout[DType.int8, CM, COLM](70, 33)
    )
    assert_equal(Int(dynamic_tensor.dim[0]()), 128)
    assert_equal(Int(dynamic_tensor.dim[1]()), 64)

    _check_static_layout[DType.float16, 21, 31, SM, COLM]("fp16 one partial")
    _check_dynamic_layout[DType.uint8, SM, RM](70, 130, "uint8 partial grid")


def test_padded_crouton_conversion_round_trips() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var one_partial = crouton_layout[DType.float16, 21, 31, SM, RM]()
    _check_conversion[DType.float16, 21, 31, SM, RM](
        one_partial, 3, 97, "fp16 spatial-major one partial Crouton"
    )

    var both_edges = crouton_layout[DType.float16, 45, 99, SM, COLM]()
    _check_conversion[DType.float16, 45, 99, SM, COLM](
        both_edges, 5, 97, "fp16 spatial-major partial rows and columns"
    )

    var column_edge = crouton_layout[DType.bfloat16, 64, 99, SM, RM]()
    _check_conversion[DType.bfloat16, 64, 99, SM, RM](
        column_edge, 4, 97, "bf16 spatial-major partial columns"
    )

    var row_edge = crouton_layout[DType.float16, 45, 96, CM, RM]()
    _check_conversion[DType.float16, 45, 96, CM, RM](
        row_edge, 4, 97, "fp16 channel-major partial rows"
    )

    var channel_edges = crouton_layout[DType.float16, 45, 75, CM, COLM]()
    _check_conversion[DType.float16, 45, 75, CM, COLM](
        channel_edges, 5, 97, "fp16 channel-major partial rows and columns"
    )

    var int8_quad = crouton_layout[DType.int8, 70, 130, SM, RM]()
    _check_conversion[DType.int8, 70, 130, SM, RM](
        int8_quad, 5, 97, "int8 spatial-major quad group and partial tiles"
    )

    var int8_channel = crouton_layout[DType.int8, 100, 40, CM, COLM]()
    _check_conversion[DType.int8, 100, 40, CM, COLM](
        int8_channel, 3, 97, "int8 channel-major partial tiles"
    )


def test_padded_dynamic_crouton_conversion_round_trips() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var spatial_layout = crouton_layout[DType.bfloat16, SM, COLM](21, 31)
    _check_conversion[DType.bfloat16, 21, 31, SM, COLM](
        spatial_layout, 3, 97, "bf16 spatial-major dynamic padded"
    )

    var channel_layout = crouton_layout[DType.uint8, CM, RM](70, 99)
    _check_conversion[DType.uint8, 70, 99, CM, RM](
        channel_layout, 7, 97, "uint8 channel-major dynamic padded"
    )


def test_padded_noncontiguous_crouton_conversion() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    var uint16_layout = crouton_layout[DType.uint16, 45, 75, SM, COLM]()
    _check_noncontiguous_conversion[DType.uint16, 45, 75, SM, COLM](
        uint16_layout, 5, 97, "uint16 spatial-major padded"
    )

    var uint8_layout = crouton_layout[DType.uint8, 70, 33, CM, RM]()
    _check_noncontiguous_conversion[DType.uint8, 70, 33, CM, RM](
        uint8_layout, 3, 97, "uint8 channel-major padded"
    )


def test_vector_aligned_crouton_conversion_paths() raises:
    comptime SM = CroutonOrder.SPATIAL_MAJOR
    comptime CM = CroutonOrder.CHANNEL_MAJOR
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    _check_vector_aligned_conversion[DType.float16, 64, 128, SM, RM](
        0, 0, 3, "fp16 spatial-major aligned rows and Croutons"
    )
    _check_vector_aligned_conversion[DType.float16, 64, 128, CM, COLM](
        0, 0, 4, "fp16 channel-major aligned rows and Croutons"
    )
    _check_vector_aligned_conversion[DType.int8, 128, 256, SM, RM](
        0, 0, 3, "int8 spatial-major aligned rows and Croutons"
    )
    _check_vector_aligned_conversion[DType.int8, 128, 128, CM, COLM](
        0, 0, 4, "int8 channel-major aligned rows and Croutons"
    )
    _check_vector_aligned_conversion[DType.float16, 64, 100, SM, RM](
        0, 0, 3, "fp16 spatial-major unaligned row pitch"
    )
    _check_vector_aligned_conversion[DType.float16, 64, 128, CM, RM](
        1, 0, 4, "fp16 channel-major unaligned row base"
    )
    _check_vector_aligned_conversion[DType.int8, 70, 130, SM, COLM](
        0, 0, 5, "int8 spatial-major padded with aligned Croutons"
    )
    _check_vector_aligned_conversion[DType.float16, 45, 99, CM, COLM](
        0, 0, 5, "fp16 channel-major padded with aligned Croutons"
    )
    _check_vector_aligned_conversion[DType.float16, 64, 128, SM, COLM](
        0, 1, 3, "fp16 spatial-major unaligned Croutons"
    )
    _check_vector_aligned_conversion[DType.int8, 128, 256, CM, RM](
        0, 1, 3, "int8 channel-major unaligned Croutons"
    )
    _check_vector_aligned_conversion[DType.float16, 8, 512, SM, RM](
        0, 0, 3, "fp16 spatial-major runs along rows"
    )
    _check_vector_aligned_conversion[DType.float16, 5, 300, CM, COLM](
        0, 0, 2, "fp16 channel-major runs along padded rows"
    )
    _check_vector_aligned_conversion[DType.int8, 6, 600, SM, RM](
        1, 0, 2, "int8 spatial-major runs along padded rows"
    )
    _check_vector_aligned_conversion[DType.int8, 39, 520, CM, RM](
        0, 1, 4, "int8 channel-major runs along padded rows"
    )


def test_transposed_crouton_conversion_paths() raises:
    comptime RM = CroutonGridOrder.ROW_MAJOR
    comptime COLM = CroutonGridOrder.COLUMN_MAJOR

    _check_transposed_conversion[DType.float16, 128, 64, COLM](
        0, 0, 4, "fp16 transposed aligned"
    )
    _check_transposed_conversion[DType.float16, 768, 256, COLM](
        0, 0, 4, "fp16 transposed aligned, many blocks"
    )
    _check_transposed_conversion[DType.float16, 100, 70, COLM](
        0, 0, 3, "fp16 transposed padded rows and columns"
    )
    _check_transposed_conversion[DType.float16, 80, 40, RM](
        0, 0, 2, "fp16 transposed odd row-tile count"
    )
    _check_transposed_conversion[DType.float16, 64, 128, COLM](
        1, 0, 4, "fp16 transposed unaligned source"
    )
    _check_transposed_conversion[DType.float16, 96, 64, RM](
        0, 1, 3, "fp16 transposed unaligned Croutons"
    )
    _check_transposed_conversion[DType.bfloat16, 50, 33, COLM](
        0, 0, 5, "bf16 transposed padded"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
