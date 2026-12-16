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
"""Launched correctness test for TileTensor DMA copies."""

from std.memory import AddressSpace, alloc
from std.testing import TestSuite, assert_equal

from layout import Idx, TileTensor, stack_allocation
from layout.layout import Layout
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.dma import copy_async, wait
from qaic_std.target import (
    dma_thread_id,
    npu_thread_idx,
)


# The correctness layout deliberately needs eight linear descriptors: two
# outer regions, two rows per region, and two chunks per 70,000-byte row.
comptime OUTER = 2
comptime ROWS = 2
comptime WIDTH = 70_000
comptime ROW_STRIDE = 80_000
comptime PLANE_STRIDE = 200_000
comptime STORAGE_SIZE = (
    (OUTER - 1) * PLANE_STRIDE + (ROWS - 1) * ROW_STRIDE + WIDTH
)
comptime SENTINEL = UInt8(0xCD)

comptime DMA_LAYOUT = Layout(
    shape=(Idx[OUTER], Idx[ROWS], Idx[WIDTH]),
    stride=(Idx[PLANE_STRIDE], Idx[ROW_STRIDE], Idx[1]),
)


def tile_dma_copy_kernel(
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    roundtrip_dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    direct_dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Copies a split rank-3 tensor directly and through VTCM."""
    var scratch = stack_allocation[.uint8, address_space=AddressSpace.shared](
        DMA_LAYOUT
    )
    var src_tensor = TileTensor(src, DMA_LAYOUT)
    var roundtrip_dst_tensor = TileTensor(roundtrip_dst, DMA_LAYOUT)
    var direct_dst_tensor = TileTensor(direct_dst, DMA_LAYOUT)

    var thread_id = UInt32(npu_thread_idx())

    var direct_handle = copy_async(direct_dst_tensor, src_tensor, thread_id)
    _ = wait(direct_handle)
    var load_handle = copy_async(scratch, src_tensor, thread_id)
    _ = wait(load_handle)
    var store_handle = copy_async(roundtrip_dst_tensor, scratch, thread_id)
    _ = wait(store_handle)


def _pattern(index: Int) -> UInt8:
    return UInt8((index * 37 + 11) & 0xFF)


def test_tile_dma_copy() raises:
    var host_src = List(
        length=STORAGE_SIZE,
        fill_with=lambda (i: Int) -> UInt8: _pattern(i),
    )
    var host_roundtrip_dst = List(length=STORAGE_SIZE, fill=SENTINEL)
    var host_direct_dst = List(length=STORAGE_SIZE, fill=SENTINEL)

    with DeviceContext.qaic() as ctx:
        var src_dev = ctx.enqueue_create_buffer[.uint8](STORAGE_SIZE)
        var roundtrip_dst_dev = ctx.enqueue_create_buffer[.uint8](STORAGE_SIZE)
        var direct_dst_dev = ctx.enqueue_create_buffer[.uint8](STORAGE_SIZE)
        ctx.enqueue_copy(src_dev, host_src)
        ctx.enqueue_copy(roundtrip_dst_dev, host_roundtrip_dst)
        ctx.enqueue_copy(direct_dst_dev, host_direct_dst)

        comptime kernel_fn = tile_dma_copy_kernel
        var kernel = ctx.compile_function[kernel_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1, core_thread_mask=UInt32(1 << dma_thread_id())
            ),
            kernel,
            src_dev.unsafe_ptr().as_unsafe_any_origin(),
            roundtrip_dst_dev.unsafe_ptr().as_unsafe_any_origin(),
            direct_dst_dev.unsafe_ptr().as_unsafe_any_origin(),
        )
        ctx.enqueue_copy(host_roundtrip_dst, roundtrip_dst_dev)
        ctx.enqueue_copy(host_direct_dst, direct_dst_dev)
        ctx.synchronize()

    var roundtrip_data_mismatches = 0
    var roundtrip_padding_mismatches = 0
    var direct_data_mismatches = 0
    var direct_padding_mismatches = 0
    for outer in range(OUTER):
        var plane_start = outer * PLANE_STRIDE
        for row in range(ROWS):
            var row_start = plane_start + row * ROW_STRIDE
            for col in range(WIDTH):
                var index = row_start + col
                if host_roundtrip_dst[index] != host_src[index]:
                    roundtrip_data_mismatches += 1
                if host_direct_dst[index] != host_src[index]:
                    direct_data_mismatches += 1

            var gap_end = STORAGE_SIZE
            if row + 1 < ROWS:
                gap_end = plane_start + (row + 1) * ROW_STRIDE
            elif outer + 1 < OUTER:
                gap_end = (outer + 1) * PLANE_STRIDE

            for index in range(row_start + WIDTH, gap_end):
                if host_roundtrip_dst[index] != SENTINEL:
                    roundtrip_padding_mismatches += 1
                if host_direct_dst[index] != SENTINEL:
                    direct_padding_mismatches += 1

    assert_equal(roundtrip_data_mismatches, 0)
    assert_equal(roundtrip_padding_mismatches, 0)
    assert_equal(direct_data_mismatches, 0)
    assert_equal(direct_padding_mismatches, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
