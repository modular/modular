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
"""Test VTCM layout: vector add followed by two add-1 kernels.

To run (requires QAIC hardware):
    mojo test_qaic_vtcm_layout.mojo
"""

from std.testing import TestSuite, assert_equal
from common import print_test_header

from std.memory import AddressSpace, stack_allocation
from std.sys import size_of

from layout import TileTensor, row_major
from layout.tile_tensor import stack_allocation as tile_stack_allocation

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_std.target import npu_barrier, npu_thread_idx, npu_work_range
from qaic_max.target import compile_info_npu
from qaic_std.qshim import (
    QShimUdmaDescCommonAttrs,
    qshim_create_thread_sync_point,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    qshim_get_vtcm_size,
    qshim_get_base_vtcm_addr,
    to_aic_jit_ptr,
)


# ===-----------------------------------------------------------------------===#
# Kernel configuration
# ===-----------------------------------------------------------------------===#

comptime NUM_CORES: Int = 1
comptime THREAD_MASK: Int = 0x0F  # 4 HVX threads

# Add two tiles of Float32 that fill up the 8 MiB VTCM
comptime SIMD_WIDTH = 32
comptime ROWS = (8 * 1024 * 1024) // (SIMD_WIDTH * 4 * 2)
comptime layout = row_major[ROWS, SIMD_WIDTH]()
comptime TILE_BYTES = ROWS * SIMD_WIDTH * size_of[Float32]()

comptime TOTAL_SIZE = ROWS * SIMD_WIDTH


def vtcm_vec_add(
    lhs: Pointer[Float32, MutUnsafeAnyOrigin],
    rhs: Pointer[Float32, MutUnsafeAnyOrigin],
    result: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Loads lhs and rhs into separate VTCM tiles, then adds them."""
    var lhs_tile = tile_stack_allocation[.float32, address_space=.shared](
        layout
    )
    var rhs_tile = tile_stack_allocation[.float32, address_space=.shared](
        layout
    )

    # The mojo compiler will lower the SHARED allocations above to VTCM. This
    # can also be done manually, and what the mojo compiler does is essentially
    # the same as the following commented code:
    #
    # var vtcm_base = qshim_get_base_vtcm_addr()
    # var lhs_tile = TileTensor(vtcm_base.unsafe_bitcast[Float32](), layout)
    # var rhs_tile = TileTensor(
    #     (vtcm_base + TILE_BYTES).unsafe_bitcast[Float32](), layout
    # )

    # Sync point shared across all 4 threads.
    var sync = qshim_create_thread_sync_point[Int32(THREAD_MASK)]()

    var tid = npu_thread_idx()
    if tid == 0:
        var status: UInt32 = 0
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=1)
        var lhs_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(
                lhs_tile.unsafe_ptr().unsafe_bitcast[UInt8]()
            )
        )
        var rhs_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(
                rhs_tile.unsafe_ptr().unsafe_bitcast[UInt8]()
            )
        )
        var h0 = qshim_linear_udma_submit(
            UInt32(tid),
            to_aic_jit_ptr(lhs.unsafe_bitcast[UInt8]()),
            UInt32(TILE_BYTES),
            to_aic_jit_ptr(lhs_dst),
            Pointer(to=attrs),
            True,
            Pointer(to=status),
        )
        var h1 = qshim_linear_udma_submit(
            UInt32(tid),
            to_aic_jit_ptr(rhs.unsafe_bitcast[UInt8]()),
            UInt32(TILE_BYTES),
            to_aic_jit_ptr(rhs_dst),
            Pointer(to=attrs),
            True,
            Pointer(to=status),
        )
        _ = qshim_udma_wait(h0)
        _ = qshim_udma_wait(h1)

    # # All 4 threads wait until thread 0 has finished filling the tiles.
    _ = npu_barrier(sync)

    # Each thread processes its slice of rows via vectorized SIMD addition.
    var lhs_vec = lhs_tile.vectorize[1, SIMD_WIDTH]()
    var rhs_vec = rhs_tile.vectorize[1, SIMD_WIDTH]()
    var (start_row, end_row) = npu_work_range(ROWS)
    for row in range(start_row, end_row):
        var sum = lhs_vec[row, 0] + rhs_vec[row, 0]
        result.unsafe_store(row * SIMD_WIDTH, sum)


def dma_buf_to_vtcm(
    buf: Pointer[Float32, MutUnsafeAnyOrigin],
    vtcm: Pointer[Float32, MutUntrackedOrigin, address_space=.shared],
):
    """Thread 0 DMAs buf from DDR into vtcm; caller must barrier before reading vtcm.
    """
    if npu_thread_idx() == 0:
        var status: UInt32 = 0
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=1)
        var vtcm_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(vtcm.unsafe_bitcast[UInt8]())
        )
        var h = qshim_linear_udma_submit(
            UInt32(0),
            to_aic_jit_ptr(buf.unsafe_bitcast[UInt8]()),
            UInt32(TOTAL_SIZE * 4),
            to_aic_jit_ptr(vtcm_dst),
            Pointer(to=attrs),
            True,
            Pointer(to=status),
        )
        _ = qshim_udma_wait(h)


@inline(.always)
def vtcm_plus1_inline(buf: Pointer[Float32, MutUnsafeAnyOrigin]):
    var vtcm = stack_allocation[
        TOTAL_SIZE,
        DType.float32,
        alignment=SIMD_WIDTH * 4,
        address_space=.shared,
    ]()
    var sync = qshim_create_thread_sync_point[Int32(THREAD_MASK)]()
    dma_buf_to_vtcm(buf, vtcm)
    _ = npu_barrier(sync)

    var (start, end) = npu_work_range(ROWS)
    for row in range(start, end):
        buf.unsafe_store(
            row * SIMD_WIDTH,
            vtcm.unsafe_load[width=SIMD_WIDTH](row * SIMD_WIDTH) + 1.0,
        )


@inline(.never)
def vtcm_plus1_noinline(buf: Pointer[Float32, MutUnsafeAnyOrigin]):
    var vtcm = stack_allocation[
        TOTAL_SIZE,
        DType.float32,
        alignment=SIMD_WIDTH * 4,
        address_space=.shared,
    ]()
    var sync = qshim_create_thread_sync_point[Int32(THREAD_MASK)]()
    dma_buf_to_vtcm(buf, vtcm)
    _ = npu_barrier(sync)

    var (start, end) = npu_work_range(ROWS)
    for row in range(start, end):
        buf.unsafe_store(
            row * SIMD_WIDTH,
            vtcm.unsafe_load[width=SIMD_WIDTH](row * SIMD_WIDTH) + 1.0,
        )


# ===-----------------------------------------------------------------------===#
# Main
# ===-----------------------------------------------------------------------===#


def test_qaic_vtcm_layout() raises:
    print_test_header("QAIC VTCM tile vector add")

    var ctx = DeviceContext.qaic(device_id=0)

    var lhs_buf = ctx.enqueue_create_buffer[.float32](TOTAL_SIZE)
    var rhs_buf = ctx.enqueue_create_buffer[.float32](TOTAL_SIZE)
    var res_buf = ctx.enqueue_create_buffer[.float32](TOTAL_SIZE)

    var lhs_host = List(
        length=TOTAL_SIZE, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var rhs_host = List(length=TOTAL_SIZE, fill=Float32(100))

    ctx.enqueue_copy(lhs_buf, lhs_host)
    ctx.enqueue_copy(rhs_buf, rhs_host)

    var k = ctx.compile_function[vtcm_vec_add]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=NUM_CORES, core_thread_mask=UInt32(THREAD_MASK)
        ),
        k,
        lhs_buf,
        rhs_buf,
        res_buf,
    )

    # Second kernel using VTCM inlined in the wrapper
    var k2 = ctx.compile_function[vtcm_plus1_inline]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=NUM_CORES, core_thread_mask=UInt32(THREAD_MASK)
        ),
        k2,
        res_buf,
    )

    # Third kernel using VTCM not inlined in the wrapper
    var k3 = ctx.compile_function[vtcm_plus1_noinline]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=NUM_CORES, core_thread_mask=UInt32(THREAD_MASK)
        ),
        k3,
        res_buf,
    )

    var res_host = List(length=TOTAL_SIZE, fill=Float32(0))
    ctx.enqueue_copy(res_host, res_buf)
    ctx.synchronize()

    var errors = 0
    for i in range(TOTAL_SIZE):
        var expected = Float32(i) + Float32(102)
        if res_host[i] != expected:
            if errors < 5:
                print(
                    "  error at",
                    i,
                    ": expected",
                    expected,
                    "got",
                    res_host[i],
                )
            errors += 1
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = lhs_host^
    _ = rhs_host^

    if errors == 0:
        print("  PASS")
    else:
        print("  FAIL:", errors, "errors")
    assert_equal(errors, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
