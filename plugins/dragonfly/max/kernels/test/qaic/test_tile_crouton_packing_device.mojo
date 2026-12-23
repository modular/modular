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
"""Exercise TileTensor DMA, VTCM, and Crouton conversion on the device."""

from std.math import ceildiv
from std.memory import bitcast
from std.sys import size_of
from std.testing import TestSuite, assert_equal
from std.utils.coord import Coord

from layout import TileTensor, col_major, row_major
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.dma import copy_async, wait
from builtin_kernels.qaic.tile.crouton_convert import from_crouton, to_crouton
from builtin_kernels.qaic.tile.crouton_layout import (
    CROUTON_DEPTH,
    CroutonGridOrder,
    CroutonOrder,
    crouton_layout,
    crouton_tile_rows,
)
from qaic_max.hmx import HMX_ALIGNMENT
from qaic_max.sync import sync_threads_across_nsps
from qaic_max.target import (
    dma_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
    NPU_NUM_CORES,
)
from qaic_max.vtcm import VTCMAllocator

comptime _GUARD = 128
"""Elements after each restored matrix that the unpack must leave alone."""


def _padded_elements[dtype: DType, rows: Int, columns: Int]() -> Int:
    comptime tile_rows = crouton_tile_rows[dtype]()
    return (
        ceildiv(rows, tile_rows)
        * tile_rows
        * ceildiv(columns, CROUTON_DEPTH)
        * CROUTON_DEPTH
    )


def _sentinel[dtype: DType]() -> Scalar[dtype]:
    """A value outside `_pattern`'s range, with nonzero bits."""
    return Scalar[dtype](-1)


@__llvm_metadata(`llvm.hexagon_hvx`)
def tile_crouton_roundtrip_kernel[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
    transposed: Bool,
    threads: Int,
](
    source_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    packed_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    restored_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Copies, packs, unpacks, and copies one logical matrix per NSP core.

    A transposed matrix is stored column by column, as a transposed weight.
    The packed and restored buffers arrive filled with a sentinel, so the
    host can tell the lanes the conversion wrote from the ones it skipped.
    `threads` HVX threads convert; 0 means all of them.
    """
    comptime ELEMENTS = rows * columns
    comptime PACKED = _padded_elements[dtype, rows, columns]()
    comptime RESTORED = ELEMENTS + _GUARD
    comptime HVX_THREADS = threads if threads > 0 else num_hvx_threads()
    comptime DMA_THREAD = UInt32(dma_thread_id())
    comptime ROW_LAYOUT = row_major[rows, columns]()
    comptime PACKED_FLAT = row_major[1, PACKED]()
    comptime RESTORED_FLAT = row_major[1, RESTORED]()
    comptime CROUTON_LAYOUT = crouton_layout[
        dtype, rows, columns, order, grid_order
    ]()

    var thread_id = UInt32(npu_thread_idx())
    var core_id = npu_core_idx()
    assert core_id < npu_num_cores(), "invalid NSP core index"

    var source = TileTensor(
        ptr=source_ddr.unsafe_offset(core_id * ELEMENTS),
        layout=ROW_LAYOUT,
    )
    var packed_ddr_view = TileTensor(
        ptr=packed_ddr.unsafe_offset(core_id * PACKED),
        layout=PACKED_FLAT,
    )
    var restored = TileTensor(
        ptr=restored_ddr.unsafe_offset(core_id * RESTORED),
        layout=RESTORED_FLAT,
    )

    var vtcm = VTCMAllocator[Scalar[dtype], HMX_ALIGNMENT]()
    var source_vtcm_ptr = vtcm.alloc[Scalar[dtype]](
        ELEMENTS
    ).unsafe_address_space_cast[.shared]()
    var packed_vtcm_ptr = vtcm.alloc[Scalar[dtype]](
        PACKED
    ).unsafe_address_space_cast[.shared]()
    var restored_vtcm_ptr = vtcm.alloc[Scalar[dtype]](
        RESTORED
    ).unsafe_address_space_cast[.shared]()

    var source_vtcm = TileTensor(
        ptr=source_vtcm_ptr,
        layout=ROW_LAYOUT,
    )
    var packed = TileTensor(
        ptr=packed_vtcm_ptr,
        layout=CROUTON_LAYOUT,
    )
    var packed_physical = TileTensor(
        ptr=packed_vtcm_ptr,
        layout=PACKED_FLAT,
    )
    var restored_vtcm = TileTensor(
        ptr=restored_vtcm_ptr,
        layout=ROW_LAYOUT,
    )
    var restored_physical = TileTensor(
        ptr=restored_vtcm_ptr,
        layout=RESTORED_FLAT,
    )

    # DMA uses the flat view of the Crouton buffer. HVX conversion uses the
    # nested view, which maps logical matrix coordinates to packed storage.
    if thread_id == DMA_THREAD:
        var load_handle = copy_async(source_vtcm, source, thread_id)
        var packed_fill = copy_async(
            packed_physical, packed_ddr_view, thread_id
        )
        var restored_fill = copy_async(restored_physical, restored, thread_id)
        _ = wait(load_handle)
        _ = wait(packed_fill)
        _ = wait(restored_fill)
    sync_threads_across_nsps(thread_id, npu_num_cores())

    if Int(thread_id) < HVX_THREADS:
        comptime if transposed:
            to_crouton(
                packed,
                TileTensor(
                    ptr=source_vtcm_ptr, layout=col_major[rows, columns]()
                ).as_imm(),
                Int(thread_id),
                HVX_THREADS,
            )
        else:
            to_crouton(
                packed,
                source_vtcm,
                Int(thread_id),
                HVX_THREADS,
            )
    sync_threads_across_nsps(thread_id, npu_num_cores())

    if thread_id == DMA_THREAD:
        var packed_store_handle = copy_async(
            packed_ddr_view,
            packed_physical,
            thread_id,
        )
        _ = wait(packed_store_handle)
    sync_threads_across_nsps(thread_id, npu_num_cores())

    if Int(thread_id) < HVX_THREADS:
        comptime if transposed:
            from_crouton(
                TileTensor(
                    ptr=restored_vtcm_ptr, layout=col_major[rows, columns]()
                ),
                packed,
                Int(thread_id),
                HVX_THREADS,
            )
        else:
            from_crouton(
                restored_vtcm,
                packed,
                Int(thread_id),
                HVX_THREADS,
            )
    sync_threads_across_nsps(thread_id, npu_num_cores())

    if thread_id == DMA_THREAD:
        var restored_store_handle = copy_async(
            restored,
            restored_physical,
            thread_id,
        )
        _ = wait(restored_store_handle)
    sync_threads_across_nsps(thread_id, npu_num_cores())


def _pattern[dtype: DType](index: Int) -> Scalar[dtype]:
    return Scalar[dtype]((index * 13 + 7) % 97)


def _bits[dtype: DType](value: Scalar[dtype]) -> UInt16:
    comptime if size_of[dtype]() == 2:
        return bitcast[DType.uint16](value)
    else:
        return UInt16(bitcast[DType.uint8](value))


def _run_device_roundtrip[
    dtype: DType,
    rows: Int,
    columns: Int,
    order: CroutonOrder,
    grid_order: CroutonGridOrder,
    transposed: Bool = False,
    threads: Int = 0,
](label: String,) raises:
    comptime ELEMENTS = rows * columns
    comptime PACKED = _padded_elements[dtype, rows, columns]()
    comptime RESTORED = ELEMENTS + _GUARD
    comptime TEST_CORES = NPU_NUM_CORES
    comptime ROW_LAYOUT = row_major[rows, columns]()
    comptime CROUTON_LAYOUT = crouton_layout[
        dtype, rows, columns, order, grid_order
    ]()
    var sentinel = _bits[dtype](_sentinel[dtype]())

    var source_host = List(
        length=TEST_CORES * ELEMENTS,
        fill_with=lambda (i: Int) -> Scalar[dtype]: _pattern[dtype](i),
    )
    var packed_host = List(length=TEST_CORES * PACKED, fill=_sentinel[dtype]())
    var restored_host = List(
        length=TEST_CORES * RESTORED, fill=_sentinel[dtype]()
    )

    with DeviceContext.qaic() as ctx:
        var source_device = ctx.enqueue_create_buffer[dtype](
            TEST_CORES * ELEMENTS
        )
        var packed_device = ctx.enqueue_create_buffer[dtype](
            TEST_CORES * PACKED
        )
        var restored_device = ctx.enqueue_create_buffer[dtype](
            TEST_CORES * RESTORED
        )
        ctx.enqueue_copy(source_device, source_host)
        ctx.enqueue_copy(packed_device, packed_host)
        ctx.enqueue_copy(restored_device, restored_host)
        ctx.synchronize()

        comptime kernel = tile_crouton_roundtrip_kernel[
            dtype, rows, columns, order, grid_order, transposed, threads
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=TEST_CORES),
            compiled,
            source_device,
            packed_device,
            restored_device,
        )

        ctx.enqueue_copy(packed_host, packed_device)
        ctx.enqueue_copy(restored_host, restored_device)
        ctx.synchronize()

    var packed_mismatches = 0
    var padding_mismatches = 0
    var restored_mismatches = 0
    var guard_mismatches = 0

    for core in range(TEST_CORES):
        var source = TileTensor(
            ptr=source_host.unsafe_ptr().unsafe_offset(core * ELEMENTS),
            layout=ROW_LAYOUT,
        )
        var packed = packed_host.unsafe_ptr().unsafe_offset(core * PACKED)
        var restored = TileTensor(
            ptr=restored_host.unsafe_ptr().unsafe_offset(core * RESTORED),
            layout=ROW_LAYOUT,
        )
        var written = List[Bool](length=PACKED, fill=False)

        for row in range(rows):
            for column in range(columns):
                var coord = Coord(row, column)
                var expected = source[coord]
                comptime if transposed:
                    expected = source_host[
                        core * ELEMENTS + column * rows + row
                    ]
                var offset = Int(CROUTON_LAYOUT(coord))
                written[offset] = True
                if _bits[dtype](packed.unsafe_offset(offset)[]) != _bits[dtype](
                    expected
                ):
                    packed_mismatches += 1
                if _bits[dtype](restored[coord]) != _bits[dtype](source[coord]):
                    restored_mismatches += 1

        # HMX multiplies the padding, so stale data there (a NaN) would leak
        # into the products.
        for offset in range(PACKED):
            if (
                not written[offset]
                and _bits[dtype](packed.unsafe_offset(offset)[]) != 0
            ):
                padding_mismatches += 1
        for index in range(ELEMENTS, RESTORED):
            if _bits[dtype](restored_host[core * RESTORED + index]) != sentinel:
                guard_mismatches += 1

    assert_equal(packed_mismatches, 0, label + " packed values")
    assert_equal(padding_mismatches, 0, label + " zeroed padding")
    assert_equal(restored_mismatches, 0, label + " restored values")
    assert_equal(guard_mismatches, 0, label + " writes past the matrix")


def test_fp16_spatial_major_row_grid() raises:
    _run_device_roundtrip[
        DType.float16,
        32,
        64,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("fp16 spatial-major row grid")


def test_fp16_channel_major_column_grid() raises:
    _run_device_roundtrip[
        DType.float16,
        64,
        64,
        CroutonOrder.CHANNEL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
    ]("fp16 channel-major column grid")


def test_int8_spatial_major_row_grid() raises:
    _run_device_roundtrip[
        DType.int8,
        64,
        128,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("int8 spatial-major row grid")


def test_fp16_spatial_major_tail_column() raises:
    _run_device_roundtrip[
        DType.float16,
        32,
        96,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("fp16 spatial-major tail column")


def test_fp16_spatial_major_one_crouton_wide() raises:
    _run_device_roundtrip[
        DType.float16,
        64,
        32,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
    ]("fp16 spatial-major one Crouton wide")


def test_int8_spatial_major_tail_column() raises:
    _run_device_roundtrip[
        DType.int8,
        64,
        160,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("int8 spatial-major tail column")


def test_int8_channel_major_column_grid() raises:
    _run_device_roundtrip[
        DType.int8,
        64,
        128,
        CroutonOrder.CHANNEL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
    ]("int8 channel-major column grid")


def test_fp16_spatial_major_transposed_column_grid() raises:
    _run_device_roundtrip[
        DType.float16,
        128,
        64,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
        transposed=True,
    ]("fp16 spatial-major transposed column grid")


def test_fp16_spatial_major_transposed_odd_row_tiles() raises:
    _run_device_roundtrip[
        DType.float16,
        96,
        64,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
        transposed=True,
    ]("fp16 spatial-major transposed odd row tiles")


def test_fp16_spatial_major_partial_tiles() raises:
    _run_device_roundtrip[
        DType.float16,
        45,
        99,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("fp16 spatial-major partial tiles")


def test_fp16_spatial_major_smaller_than_a_tile() raises:
    _run_device_roundtrip[
        DType.float16,
        3,
        5,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("fp16 spatial-major smaller than a tile")


def test_fp16_channel_major_partial_tiles() raises:
    _run_device_roundtrip[
        DType.float16,
        33,
        70,
        CroutonOrder.CHANNEL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
    ]("fp16 channel-major partial tiles")


def test_int8_spatial_major_partial_tiles() raises:
    _run_device_roundtrip[
        DType.int8,
        37,
        150,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
    ]("int8 spatial-major partial tiles")


def test_int8_channel_major_partial_tiles() raises:
    _run_device_roundtrip[
        DType.int8,
        50,
        45,
        CroutonOrder.CHANNEL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
    ]("int8 channel-major partial tiles")


def test_fp16_spatial_major_transposed_partial_tiles() raises:
    _run_device_roundtrip[
        DType.float16,
        100,
        40,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.COLUMN_MAJOR,
        transposed=True,
    ]("fp16 spatial-major transposed partial tiles")


def test_fp16_spatial_major_one_thread() raises:
    _run_device_roundtrip[
        DType.float16,
        45,
        99,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
        threads=1,
    ]("fp16 spatial-major one thread")


def test_int8_spatial_major_three_threads() raises:
    _run_device_roundtrip[
        DType.int8,
        130,
        64,
        CroutonOrder.SPATIAL_MAJOR,
        CroutonGridOrder.ROW_MAJOR,
        threads=3,
    ]("int8 spatial-major three threads")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
