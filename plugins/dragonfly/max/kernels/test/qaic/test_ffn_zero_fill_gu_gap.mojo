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
"""Launched correctness test for the fused MoE kernel's gate|up gap zero fill.

`_ffn_zero_fill_gu_gap` zeroes the two row gaps `[real_rows, leg)` and
`[leg + real_rows, 2 * leg)` of a `2 * leg` row fp16 tile of row length `kc`,
on every lane, with whole 128-byte vector stores over each gap's aligned body
and scalar stores at its edges. This test runs it on every lane over a
poisoned VTCM tile, reads the tile back and compares every halfword: zero
inside the gaps, poison everywhere else. The cases cover the production gaps
(16 rows of 2816 halfwords), gaps whose start is not 128-byte aligned (a row
length that is not a multiple of 64, a tile that starts mid vector), gaps
shorter than one vector and empty gaps, so a store that misses a halfword of a
gap, or writes one halfword outside it, fails.
"""

from std.math import align_up
from std.testing import TestSuite

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_max.sync import sync_threads
from qaic_std.target import npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

from builtin_kernels.qaic.ffn_mega_moe.ffn_vector import (
    FFN_NUM_LANES,
    _ffn_zero_fill_gu_gap,
)
from builtin_kernels.qaic.utils import DMAOps

comptime LANES: Int = FFN_NUM_LANES
comptime POISON: UInt16 = 0x5A5A
comptime VTCM_ALIGN: Int = 2048


def _lane_of(thread_id: Int) -> Int:
    """The kernel's lane of a thread, -1 for a thread that is not a lane."""
    comptime if LANES == 4:
        return thread_id - 1
    else:
        return thread_id if thread_id < LANES else -1


def _zero_kernel(
    poison: Pointer[UInt8, MutUnsafeAnyOrigin],
    readback: Pointer[UInt8, MutUnsafeAnyOrigin],
    tile_bytes: Int,
    start_bytes: Int,
    kc: Int,
    real_rows: Int,
    leg: Int,
):
    """Poisons a VTCM region, fills the gaps of the tile that starts
    `start_bytes` into it on every lane and reads the region back."""
    var thread_id = Int(npu_thread_idx())
    var region = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=(Int(qshim_get_base_vtcm_addr()) + VTCM_ALIGN - 1)
        & ~(VTCM_ALIGN - 1)
    )
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), poison, tile_bytes, region, 0
            )
        )
    sync_threads(UInt32(thread_id))
    var lane = _lane_of(thread_id)
    if lane >= 0:
        _ffn_zero_fill_gu_gap[DType.float16, LANES](
            region.unsafe_offset(start_bytes), kc, real_rows, leg, UInt32(lane)
        )
    sync_threads(UInt32(thread_id))
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), region, tile_bytes, readback, 0
            )
        )


def _run_case(
    ctx: DeviceContext,
    kc: Int,
    real_rows: Int,
    leg: Int,
    start_halfwords: Int,
) raises:
    """One tile of `2 * leg` rows by `kc` halfwords starting `start_halfwords`
    into the poisoned region, with one poisoned halfword guard at each end."""
    var halfwords = start_halfwords + 2 * leg * kc + 64
    var tile_bytes = 2 * halfwords
    var poison_d = ctx.enqueue_create_buffer[.uint8](tile_bytes)
    var poison_h = ctx.enqueue_create_host_buffer[.uint8](tile_bytes)
    var readback_d = ctx.enqueue_create_buffer[.uint8](tile_bytes)
    var readback_h = ctx.enqueue_create_host_buffer[.uint8](tile_bytes)
    var words = poison_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    for i in range(halfwords):
        words.unsafe_offset(i)[] = POISON
    ctx.enqueue_copy(poison_d, poison_h)
    ctx.enqueue_function[_zero_kernel](
        poison_d.unsafe_ptr().as_unsafe_any_origin(),
        readback_d.unsafe_ptr().as_unsafe_any_origin(),
        tile_bytes,
        2 * start_halfwords,
        kc,
        real_rows,
        leg,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_copy(readback_h, readback_d)
    ctx.synchronize()
    var got = readback_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var gate_start = start_halfwords + real_rows * kc
    var up_start = start_halfwords + (leg + real_rows) * kc
    var gap = (leg - real_rows) * kc
    var mismatches = 0
    for i in range(halfwords):
        var in_gap = (i >= gate_start and i < gate_start + gap) or (
            i >= up_start and i < up_start + gap
        )
        var expected = UInt16(0) if in_gap else POISON
        if got.unsafe_offset(i)[] != expected:
            mismatches += 1
    print(
        "gu gap zero fill kc=",
        kc,
        "real_rows=",
        real_rows,
        "leg=",
        leg,
        "start_halfwords=",
        start_halfwords,
        "gap_halfwords=",
        2 * gap,
        "mismatches=",
        mismatches,
    )
    _ = poison_d^
    _ = poison_h^
    _ = readback_d^
    _ = readback_h^
    if mismatches != 0:
        raise Error("gate|up gap zero fill does not match the expected image")


def test_production_gaps() raises:
    """The 16 row gaps of the Gemma 4 TP=4 gate|up tiles at NC1 = 32 and 192."""
    var ctx = DeviceContext.qaic()
    _run_case(ctx, 2816, 16, 32, 0)
    _run_case(ctx, 2816, 176, 192, 0)
    _run_case(ctx, 1408, 16, 32, 0)


def test_unaligned_gaps() raises:
    """Gap starts that are not 128-byte aligned, by row length and by tile
    start."""
    var ctx = DeviceContext.qaic()
    _run_case(ctx, 2816, 16, 32, 1)
    _run_case(ctx, 2816, 16, 32, 31)
    _run_case(ctx, 2816, 16, 32, 63)
    _run_case(ctx, 96, 17, 32, 0)
    _run_case(ctx, 100, 5, 32, 7)
    _run_case(ctx, 33, 20, 64, 3)


def test_short_and_empty_gaps() raises:
    """Gaps under one vector, one halfword, and none."""
    var ctx = DeviceContext.qaic()
    _run_case(ctx, 5, 31, 32, 0)
    _run_case(ctx, 1, 31, 32, 1)
    _run_case(ctx, 64, 0, 32, 0)
    _run_case(ctx, 64, 32, 32, 0)
    _run_case(ctx, 2816, 31, 32, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
