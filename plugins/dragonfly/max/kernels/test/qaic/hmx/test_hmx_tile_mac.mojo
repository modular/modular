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
"""Checks chained HMX reductions of several depths against the CPU."""

from std.testing import TestSuite

from hmx import assert_close, cpu_matmul_f16
from layout import MutTileTensor, TensorLayout, row_major
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.tile import (
    CROUTON_TILE_BYTES,
    VTCMAllocator,
    alloc as tile_alloc,
    crouton_layout,
    from_crouton,
    to_crouton,
)
from builtin_kernels.qaic.tile import copy_async as tile_copy_async
from builtin_kernels.qaic.tile.hmx import HMX
from builtin_kernels.qaic.tile import wait as tile_wait
from qaic_max.hmx import HMX_FLOAT_BIAS_WORDS
from qaic_max.sync import sync_threads
from qaic_max.target import (
    dma_thread_id,
    hvx_and_hmx_mask,
    is_hmx,
    is_hvx,
    npu_thread_idx,
    num_hvx_threads,
)


def _chained_mac_kernel[
    A_LT: TensorLayout,
    B_LT: TensorLayout,
    C_LT: TensorLayout,
    reduction: Int,
](
    a_ddr: MutTileTensor[DType.float16, A_LT, MutUnsafeUntrackedOrigin],
    b_ddr: MutTileTensor[DType.float16, B_LT, MutUnsafeUntrackedOrigin],
    c_ddr: MutTileTensor[DType.float16, C_LT, MutUnsafeUntrackedOrigin],
):
    """Computes one 32x32 HMX product with reduction depth `reduction`.

    The DMA thread stages the operands, HVX packs them into Croutons, HMX
    accumulates every reduction block into one result, and HVX unpacks it for
    the DMA thread to write back.
    """
    comptime tile_size = 32
    comptime participant_mask = hvx_and_hmx_mask() | (1 << dma_thread_id())

    var thread_id = npu_thread_idx()
    var is_dma = thread_id == dma_thread_id()
    var run_hvx = is_hvx(thread_id)
    var run_hmx = is_hmx(thread_id)
    if not is_dma and not run_hvx and not run_hmx:
        return

    var vtcm = VTCMAllocator[UInt8, CROUTON_TILE_BYTES]()
    var a_staging = tile_alloc[DType.float16](
        vtcm, row_major[tile_size, reduction]()
    )
    var b_staging = tile_alloc[DType.float16](
        vtcm, row_major[reduction, tile_size]()
    )
    var a_croutons = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, tile_size, reduction]()
    )
    var b_croutons = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, reduction, tile_size]()
    )
    var c = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, tile_size, tile_size]()
    )
    var c_row = tile_alloc[DType.float16](
        vtcm, row_major[tile_size, tile_size]()
    )
    var bias = tile_alloc[.uint32](vtcm, row_major[HMX_FLOAT_BIAS_WORDS]())

    comptime Hmx = HMX[DType.float16, shape=(tile_size, tile_size, reduction)]

    if is_dma:
        var a_handle = tile_copy_async(a_staging, a_ddr, UInt32(thread_id))
        var b_handle = tile_copy_async(b_staging, b_ddr, UInt32(thread_id))
        _ = tile_wait(a_handle)
        _ = tile_wait(b_handle)
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hvx:
        to_crouton(a_croutons, a_staging.as_imm(), thread_id, num_hvx_threads())
        to_crouton(b_croutons, b_staging.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hmx:
        Hmx.init_bias(bias)
        Hmx.clear()
        Hmx.mac(a_croutons.as_imm(), b_croutons.as_imm())
        Hmx.store(c)
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hvx:
        from_crouton(c_row, c.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if is_dma:
        var c_handle = tile_copy_async(c_ddr, c_row, UInt32(thread_id))
        _ = tile_wait(c_handle)
    sync_threads[mask=participant_mask](UInt32(thread_id))


def _check_chained_mac[reduction: Int]() raises:
    """Checks one chained HMX reduction of depth `reduction` against the CPU.

    Parameters:
        reduction: The reduction depth, a multiple of 32.
    """
    comptime tile_size = 32
    comptime a_layout = row_major[tile_size, reduction]()
    comptime b_layout = row_major[reduction, tile_size]()
    comptime c_layout = row_major[tile_size, tile_size]()
    comptime a_elements = tile_size * reduction
    comptime b_elements = reduction * tile_size
    comptime c_elements = tile_size * tile_size

    var a_storage = List(length=a_elements, fill=Scalar[DType.float16](0))
    var b_storage = List(length=b_elements, fill=Scalar[DType.float16](0))
    var expected_host = List(length=c_elements, fill=Scalar[DType.float16](0))
    var result_host = List(length=c_elements, fill=Scalar[DType.float16](0))
    var a_host = MutTileTensor(a_storage.unsafe_ptr(), a_layout)
    var b_host = MutTileTensor(b_storage.unsafe_ptr(), b_layout)

    # Multiples of 0.25 and 0.125 keep the operands exact in FP16.
    for row in range(tile_size):
        for k in range(reduction):
            a_host[row, k] = Scalar[DType.float16](
                Float32((row + 3 * k) % 5 - 2) * 0.25
            )
    for k in range(reduction):
        for column in range(tile_size):
            b_host[k, column] = Scalar[DType.float16](
                Float32((2 * k + column) % 7 - 3) * 0.125
            )

    cpu_matmul_f16(
        a_host.as_imm(),
        b_host.as_imm(),
        expected_host.unsafe_ptr(),
        tile_size,
        reduction,
        tile_size,
    )

    with DeviceContext.qaic() as ctx:
        var a_device = ctx.enqueue_create_buffer[DType.float16](a_elements)
        var b_device = ctx.enqueue_create_buffer[DType.float16](b_elements)
        var c_device = ctx.enqueue_create_buffer[DType.float16](c_elements)
        var a_device_tensor = MutTileTensor(a_device, a_layout)
        var b_device_tensor = MutTileTensor(b_device, b_layout)
        var c_device_tensor = MutTileTensor(c_device, c_layout)
        ctx.enqueue_copy(a_device, a_host.unsafe_ptr())
        ctx.enqueue_copy(b_device, b_host.unsafe_ptr())
        ctx.synchronize()

        var kernel = ctx.compile_function[
            _chained_mac_kernel[
                type_of(a_layout),
                type_of(b_layout),
                type_of(c_layout),
                reduction,
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1,
                core_thread_mask=UInt32(
                    hvx_and_hmx_mask() | (1 << dma_thread_id())
                ),
            ),
            kernel,
            a_device_tensor,
            b_device_tensor,
            c_device_tensor,
        )
        ctx.enqueue_copy(result_host, c_device)
        ctx.synchronize()

    for row in range(tile_size):
        for column in range(tile_size):
            var index = row * tile_size + column
            var expected = expected_host[index].cast[.float32]()
            var actual = result_host[index].cast[.float32]()
            assert_close(
                actual,
                expected,
                String(
                    t"reduction={reduction}, row={row}, column={column},"
                    t" got={actual}, expected={expected}"
                ),
            )

    # These lists' last use, through `a_host` and `b_host`, is an async copy;
    # keep them alive past the sync.
    _ = a_storage^
    _ = b_storage^


def _back_to_back_tiles_kernel[
    A_LT: TensorLayout,
    B_LT: TensorLayout,
    C_LT: TensorLayout,
    tiles: Int,
    reduction: Int,
](
    a_ddr: MutTileTensor[DType.float16, A_LT, MutUnsafeUntrackedOrigin],
    b_ddr: MutTileTensor[DType.float16, B_LT, MutUnsafeUntrackedOrigin],
    c_ddr: MutTileTensor[DType.float16, C_LT, MutUnsafeUntrackedOrigin],
):
    """Computes `tiles` 32x32 products back to back with a single `clear`.

    A non-retain store leaves the accumulator cleared, so each tile starts
    from zero without another `clear` between tiles.
    """
    comptime tile_size = 32
    comptime rows = tiles * tile_size
    comptime participant_mask = hvx_and_hmx_mask() | (1 << dma_thread_id())

    var thread_id = npu_thread_idx()
    var is_dma = thread_id == dma_thread_id()
    var run_hvx = is_hvx(thread_id)
    var run_hmx = is_hmx(thread_id)
    if not is_dma and not run_hvx and not run_hmx:
        return

    var vtcm = VTCMAllocator[UInt8, CROUTON_TILE_BYTES]()
    var a_staging = tile_alloc[DType.float16](
        vtcm, row_major[rows, reduction]()
    )
    var b_staging = tile_alloc[DType.float16](
        vtcm, row_major[reduction, tile_size]()
    )
    var a_croutons = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, rows, reduction]()
    )
    var b_croutons = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, reduction, tile_size]()
    )
    var c = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, rows, tile_size]()
    )
    var c_row = tile_alloc[DType.float16](vtcm, row_major[rows, tile_size]())
    var bias = tile_alloc[.uint32](vtcm, row_major[HMX_FLOAT_BIAS_WORDS]())

    comptime Hmx = HMX[DType.float16, shape=(tile_size, tile_size, reduction)]

    if is_dma:
        var a_handle = tile_copy_async(a_staging, a_ddr, UInt32(thread_id))
        var b_handle = tile_copy_async(b_staging, b_ddr, UInt32(thread_id))
        _ = tile_wait(a_handle)
        _ = tile_wait(b_handle)
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hvx:
        to_crouton(a_croutons, a_staging.as_imm(), thread_id, num_hvx_threads())
        to_crouton(b_croutons, b_staging.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hmx:
        Hmx.init_bias(bias)
        Hmx.clear()
        for tile in range(tiles):
            Hmx.mac(
                a_croutons.tile[tile_size, reduction](tile, 0).as_imm(),
                b_croutons.as_imm(),
            )
            Hmx.store(c.tile[tile_size, tile_size](tile, 0))
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if run_hvx:
        from_crouton(c_row, c.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=participant_mask](UInt32(thread_id))

    if is_dma:
        var c_handle = tile_copy_async(c_ddr, c_row, UInt32(thread_id))
        _ = tile_wait(c_handle)
    sync_threads[mask=participant_mask](UInt32(thread_id))


def _check_back_to_back_tiles[tiles: Int, reduction: Int]() raises:
    """Checks `tiles` consecutive output tiles computed with one `clear`.

    Parameters:
        tiles: The number of 32-row output tiles.
        reduction: The reduction depth, a multiple of 32.
    """
    comptime tile_size = 32
    comptime rows = tiles * tile_size
    comptime a_layout = row_major[rows, reduction]()
    comptime b_layout = row_major[reduction, tile_size]()
    comptime c_layout = row_major[rows, tile_size]()
    comptime a_elements = rows * reduction
    comptime b_elements = reduction * tile_size
    comptime c_elements = rows * tile_size

    var a_storage = List(length=a_elements, fill=Scalar[DType.float16](0))
    var b_storage = List(length=b_elements, fill=Scalar[DType.float16](0))
    var expected_host = List(length=c_elements, fill=Scalar[DType.float16](0))
    var result_host = List(length=c_elements, fill=Scalar[DType.float16](0))
    var a_host = MutTileTensor(a_storage.unsafe_ptr(), a_layout)
    var b_host = MutTileTensor(b_storage.unsafe_ptr(), b_layout)

    # Row-dependent values keep the tiles distinct, so a tile that started
    # from its predecessor's sum does not match.
    for row in range(rows):
        for k in range(reduction):
            a_host[row, k] = Scalar[DType.float16](
                Float32((row + 3 * k) % 5 - 2) * 0.25
            )
    for k in range(reduction):
        for column in range(tile_size):
            b_host[k, column] = Scalar[DType.float16](
                Float32((2 * k + column) % 7 - 3) * 0.125
            )

    cpu_matmul_f16(
        a_host.as_imm(),
        b_host.as_imm(),
        expected_host.unsafe_ptr(),
        rows,
        reduction,
        tile_size,
    )

    with DeviceContext.qaic() as ctx:
        var a_device = ctx.enqueue_create_buffer[DType.float16](a_elements)
        var b_device = ctx.enqueue_create_buffer[DType.float16](b_elements)
        var c_device = ctx.enqueue_create_buffer[DType.float16](c_elements)
        var a_device_tensor = MutTileTensor(a_device, a_layout)
        var b_device_tensor = MutTileTensor(b_device, b_layout)
        var c_device_tensor = MutTileTensor(c_device, c_layout)
        ctx.enqueue_copy(a_device, a_host.unsafe_ptr())
        ctx.enqueue_copy(b_device, b_host.unsafe_ptr())
        ctx.synchronize()

        var kernel = ctx.compile_function[
            _back_to_back_tiles_kernel[
                type_of(a_layout),
                type_of(b_layout),
                type_of(c_layout),
                tiles,
                reduction,
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1,
                core_thread_mask=UInt32(
                    hvx_and_hmx_mask() | (1 << dma_thread_id())
                ),
            ),
            kernel,
            a_device_tensor,
            b_device_tensor,
            c_device_tensor,
        )
        ctx.enqueue_copy(result_host, c_device)
        ctx.synchronize()

    for row in range(rows):
        for column in range(tile_size):
            var index = row * tile_size + column
            var expected = expected_host[index].cast[.float32]()
            var actual = result_host[index].cast[.float32]()
            assert_close(
                actual,
                expected,
                String(
                    t"tiles={tiles}, row={row}, column={column},"
                    t" got={actual}, expected={expected}"
                ),
            )

    # These lists' last use, through `a_host` and `b_host`, is an async copy;
    # keep them alive past the sync.
    _ = a_storage^
    _ = b_storage^


def test_fp16_chained_mac_k32() raises:
    """Checks a single 32-deep reduction block."""
    _check_chained_mac[32]()


def test_fp16_chained_mac_k64() raises:
    """Checks a two-block reduction."""
    _check_chained_mac[64]()


def test_fp16_chained_mac_k1024() raises:
    """Checks a 32-block reduction, the deepest one mac call used to accept."""
    _check_chained_mac[1024]()


def test_fp16_chained_mac_k2048() raises:
    """Checks a 64-block reduction, past the former 32-block limit."""
    _check_chained_mac[2048]()


def test_fp16_chained_mac_k4096() raises:
    """Checks a 128-block reduction."""
    _check_chained_mac[4096]()


def test_fp16_back_to_back_tiles_without_clear() raises:
    """Checks four 64-deep output tiles that share one `clear`."""
    _check_back_to_back_tiles[4, 64]()


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    suite^.run()
