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
"""Checks TileTensor HMX matrix multiplication against a CPU reference."""

from std.math import divmod
from std.testing import TestSuite

from hmx import assert_close, cpu_matmul_f16
from layout import MutTileTensor, TensorLayout, row_major
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.tile import (
    CROUTON_TILE_BYTES,
    alloc as tile_alloc,
    VTCMAllocator,
    crouton_layout,
    from_crouton,
    to_crouton,
)
from builtin_kernels.qaic.tile import copy_async as tile_copy_async
from builtin_kernels.qaic.tile.hmx import HMX
from builtin_kernels.qaic.tile import wait as tile_wait
from builtin_kernels.qaic.utils import DoubleBufferState
from qaic_std.hmx import HMX_FLOAT_BIAS_WORDS
from qaic_max.sync import sync_threads
from qaic_std.target import (
    dma_thread_id,
    hvx_and_hmx_mask,
    is_hvx,
    is_hmx,
    num_hvx_threads,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.target import NPU_NUM_CORES


def _tiletensor_hmx_matmul_kernel[
    LT: TensorLayout
](
    a_ddr: MutTileTensor[DType.float16, LT, MutUntrackedOrigin],
    b_ddr: MutTileTensor[DType.float16, LT, MutUntrackedOrigin],
    c_ddr: MutTileTensor[DType.float16, LT, MutUntrackedOrigin],
):
    """Multiplies two 2048-square matrices using 32-square HMX output tiles.

    Each core primes one panel, then DMA prefetches the next panel while HVX
    packs and HMX computes the current panel. Two slots alternate across the
    reduction panels and output tiles.
    """
    comptime matrix_size = 2048
    comptime tile_size = 32
    comptime reduction_size = 1024
    comptime tiles_per_axis = matrix_size // tile_size
    comptime participant_mask = hvx_and_hmx_mask() | (1 << dma_thread_id())
    comptime assert (
        a_ddr.flat_rank == 2 and b_ddr.flat_rank == 2 and c_ddr.flat_rank == 2
    )

    var thread_id = npu_thread_idx()
    var is_dma = thread_id == dma_thread_id()
    var run_hvx = is_hvx(thread_id)
    var run_hmx = is_hmx(thread_id)
    if not is_dma and not run_hvx and not run_hmx:
        return

    var vtcm = VTCMAllocator[UInt8, CROUTON_TILE_BYTES]()
    var a_staging = tile_alloc[DType.float16](
        vtcm, row_major[2 * tile_size, reduction_size]()
    )
    var b_staging = tile_alloc[DType.float16](
        vtcm, row_major[reduction_size, 2 * tile_size]()
    )
    var a_croutons = tile_alloc[DType.float16](
        vtcm,
        crouton_layout[DType.float16, 2 * tile_size, reduction_size](),
    )
    var b_croutons = tile_alloc[DType.float16](
        vtcm,
        crouton_layout[DType.float16, reduction_size, 2 * tile_size](),
    )
    var c = tile_alloc[DType.float16](
        vtcm, crouton_layout[DType.float16, tile_size, tile_size]()
    )
    var c_row = tile_alloc[DType.float16](
        vtcm, row_major[tile_size, tile_size]()
    )
    var bias = tile_alloc[.uint32](vtcm, row_major[HMX_FLOAT_BIAS_WORDS]())

    comptime Hmx = HMX[
        DType.float16,
        shape=(tile_size, tile_size, reduction_size),
    ]
    var buf = DoubleBufferState()
    var a_load_handles = Array[UInt32, 2](fill=UInt32(0))
    var b_load_handles = Array[UInt32, 2](fill=UInt32(0))
    var output_handle = UInt32(0)
    var output_pending = False

    if run_hmx:
        Hmx.init_bias(bias)

    var first_tile = npu_core_idx()
    var output_tile_count = tiles_per_axis * tiles_per_axis
    var tiles_this_core = 0
    if first_tile < output_tile_count:
        tiles_this_core = (
            1 + (output_tile_count - 1 - first_tile) // NPU_NUM_CORES
        )
    var panel_count = 2 * tiles_this_core

    # Prime the first panel. The loop submits a future panel before waiting
    # on the current handle, so that DMA can continue during HVX and HMX work.
    if is_dma and panel_count > 0:
        var first_tile_row, first_tile_column = divmod(
            first_tile, tiles_per_axis
        )
        var first_a_source = a_ddr.tile[tile_size, reduction_size](
            first_tile_row, 0
        )
        var first_b_source = b_ddr.tile[reduction_size, tile_size](
            0, first_tile_column
        )
        var a_destination = a_staging.tile[tile_size, reduction_size](
            buf.curr, 0
        )
        var b_destination = b_staging.tile[reduction_size, tile_size](
            0, buf.curr
        )
        a_load_handles[buf.curr] = tile_copy_async(
            a_destination, first_a_source, UInt32(thread_id)
        )
        b_load_handles[buf.curr] = tile_copy_async(
            b_destination, first_b_source, UInt32(thread_id)
        )

    for panel in range(panel_count):
        var tile_ordinal, reduction_block = divmod(panel, 2)
        var tile_index = first_tile + tile_ordinal * NPU_NUM_CORES
        var tile_row, tile_column = divmod(tile_index, tiles_per_axis)
        var a_source = a_staging.tile[tile_size, reduction_size](buf.curr, 0)
        var b_source = b_staging.tile[reduction_size, tile_size](0, buf.curr)
        var a_crouton = a_croutons.tile[tile_size, reduction_size](buf.curr, 0)
        var b_crouton = b_croutons.tile[reduction_size, tile_size](0, buf.curr)

        if is_dma:
            var next_panel = panel + 1
            if next_panel < panel_count:
                var next_tile_ordinal, next_reduction_block = divmod(
                    next_panel, 2
                )
                var next_tile_index = (
                    first_tile + next_tile_ordinal * NPU_NUM_CORES
                )
                var next_tile_row, next_tile_column = divmod(
                    next_tile_index, tiles_per_axis
                )
                var next_a_source = a_ddr.tile[tile_size, reduction_size](
                    next_tile_row, next_reduction_block
                )
                var next_b_source = b_ddr.tile[reduction_size, tile_size](
                    next_reduction_block, next_tile_column
                )
                var next_a_destination = a_staging.tile[
                    tile_size, reduction_size
                ](buf.next, 0)
                var next_b_destination = b_staging.tile[
                    reduction_size, tile_size
                ](0, buf.next)
                a_load_handles[buf.next] = tile_copy_async(
                    next_a_destination, next_a_source, UInt32(thread_id)
                )
                b_load_handles[buf.next] = tile_copy_async(
                    next_b_destination, next_b_source, UInt32(thread_id)
                )

            _ = tile_wait(a_load_handles[buf.curr])
            _ = tile_wait(b_load_handles[buf.curr])
        sync_threads[mask=participant_mask](UInt32(thread_id))

        if run_hvx:
            to_crouton(
                a_crouton, a_source.as_imm(), thread_id, num_hvx_threads()
            )
            to_crouton(
                b_crouton, b_source.as_imm(), thread_id, num_hvx_threads()
            )
        sync_threads[mask=participant_mask](UInt32(thread_id))

        if run_hmx:
            if reduction_block == 0:
                Hmx.clear()
            Hmx.mac(a_crouton.as_imm(), b_crouton.as_imm())
            if reduction_block == 1:
                Hmx.store(c)
        sync_threads[mask=participant_mask](UInt32(thread_id))

        if reduction_block == 1:
            if is_dma and output_pending:
                _ = tile_wait(output_handle)
                output_pending = False
            sync_threads[mask=participant_mask](UInt32(thread_id))

            if run_hvx:
                from_crouton(c_row, c.as_imm(), thread_id, num_hvx_threads())
            sync_threads[mask=participant_mask](UInt32(thread_id))

            if is_dma:
                var c_destination = c_ddr.tile[tile_size, tile_size](
                    tile_row, tile_column
                )
                output_handle = tile_copy_async(
                    c_destination, c_row, UInt32(thread_id)
                )
                output_pending = True

        buf.toggle()

    if is_dma and output_pending:
        _ = tile_wait(output_handle)
    sync_threads[mask=participant_mask](UInt32(thread_id))


def _a_profile(k: Int) -> Int:
    """Returns the activation multiplier of the 32-wide block holding `k`.

    The block index is offset by the panel index, so the pattern differs
    between the two 1024-wide panels.
    """
    var block = k // 32
    return (block + block // 32) % 4


def _b_profile(k: Int) -> Int:
    """Returns the weight multiplier of the 32-wide block holding `k`."""
    var block = k // 32
    return (block + block // 32) % 2


def _expected_value(row: Int, column: Int, repetition: Int) -> Float16:
    """Returns the exact product for the repetition's activation scale.

    Activations are `sign(row) * (row % 7 + 1) * 0.125 * (repetition + 1)`
    times `_a_profile(k)`, and weights are `(column % 5 + 1) * 0.125` times
    `_b_profile(k)`. Summing the profiles' product over the 64 blocks gives 64,
    so each dot product is exactly
    `sign(row) * (row % 7 + 1) * (repetition + 1) * (column % 5 + 1) * 32`,
    which FP16 represents exactly.

    A stale output from an earlier repetition never matches. Neither does a
    reduction that loads one panel twice, or a block off by one, in either
    operand, because the profiles make those sums differ from 64.
    """
    var sign = Float32(-1.0) if row % 2 == 1 else Float32(1.0)
    var value = (
        sign
        * Float32((row % 7) + 1)
        * Float32(repetition + 1)
        * Float32((column % 5) + 1)
        * 32.0
    )
    return Float16(value)


def _check_repeated_matmul[repetitions: Int]() raises:
    """Checks repeated 2048-square FP16 HMX matmuls against exact values.

    Parameters:
        repetitions: The number of kernel launches. Each launch uses different
            activations, so stale results are detected.
    """
    comptime matrix_size = 2048
    comptime matrix_elements = matrix_size * matrix_size
    comptime matrix_layout = row_major[matrix_size, matrix_size]()
    comptime participant_mask = hvx_and_hmx_mask() | (1 << dma_thread_id())
    var a_storage = List(length=matrix_elements, fill=Scalar[DType.float16](0))
    var b_storage = List(length=matrix_elements, fill=Scalar[DType.float16](0))
    var result_host = List(
        length=matrix_elements, fill=Scalar[DType.float16](0)
    )
    var a_host = MutTileTensor(a_storage.unsafe_ptr(), matrix_layout)
    var b_host = MutTileTensor(b_storage.unsafe_ptr(), matrix_layout)

    for k in range(matrix_size):
        for column in range(matrix_size):
            b_host[k, column] = Scalar[DType.float16](
                Float32((column % 5) + 1) * 0.125 * Float32(_b_profile(k))
            )

    with DeviceContext.qaic() as ctx:
        var a_device = ctx.enqueue_create_buffer[DType.float16](matrix_elements)
        var b_device = ctx.enqueue_create_buffer[DType.float16](matrix_elements)
        var result_device = ctx.enqueue_create_buffer[DType.float16](
            matrix_elements
        )
        var a_device_tensor = MutTileTensor(a_device, matrix_layout)
        var b_device_tensor = MutTileTensor(b_device, matrix_layout)
        var result_device_tensor = MutTileTensor(result_device, matrix_layout)
        var kernel = ctx.compile_function[
            _tiletensor_hmx_matmul_kernel[type_of(matrix_layout)]
        ]()
        ctx.enqueue_copy(b_device, b_host.unsafe_ptr())

        for repetition in range(repetitions):
            for row in range(matrix_size):
                var sign = Float32(-1.0) if row % 2 == 1 else Float32(1.0)
                var magnitude = (
                    sign
                    * Float32((row % 7) + 1)
                    * 0.125
                    * Float32(repetition + 1)
                )
                for k in range(matrix_size):
                    a_host[row, k] = Scalar[DType.float16](
                        magnitude * Float32(_a_profile(k))
                    )
            ctx.enqueue_copy(a_device, a_host.unsafe_ptr())
            ctx.synchronize()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=NPU_NUM_CORES,
                    core_thread_mask=UInt32(participant_mask),
                ),
                kernel,
                a_device_tensor,
                b_device_tensor,
                result_device_tensor,
            )
            ctx.enqueue_copy(result_host, result_device)
            ctx.synchronize()

            var mismatches = 0
            var first_mismatch = String("")
            for row in range(matrix_size):
                for column in range(matrix_size):
                    var index = row * matrix_size + column
                    var expected = _expected_value(row, column, repetition)
                    var actual = result_host[index]
                    if actual != expected:
                        mismatches += 1
                        if mismatches == 1:
                            first_mismatch = String(
                                t"repetition={repetition}, row={row},"
                                t" column={column}, got={actual},"
                                t" expected={expected}"
                            )
            if mismatches > 0:
                raise Error(
                    String(
                        t"{mismatches} mismatched elements; first:"
                        t" {first_mismatch}"
                    )
                )

    # These lists' last use, through `a_host` and `b_host`, is an async copy;
    # keep them alive past the sync.
    _ = a_storage^
    _ = b_storage^


def test_fp16_2048_tiletensor_matmul() raises:
    """Checks one dense 2048-square FP16 HMX matmul with exact values."""
    _check_repeated_matmul[repetitions=1]()


def test_fp16_2048_tiletensor_matmul_repeated() raises:
    """Repeats the matmul 25 times with exact, per-launch expected values."""
    _check_repeated_matmul[repetitions=25]()


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    suite^.run()
