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

from std.math import ceildiv
from std.testing import assert_equal

from layout import TileTensor, row_major
from linalg.grouped_matmul_tile_scheduler import RasterOrder, TileScheduler
from max.gpu import block_idx, grid_dim, lane_id
from max.gpu.host import DeviceContext
import max.gpu.primitives.warp as warp

# Over `kNum1DBlocksPerGroup` (16) static blocks, so swizzling reorders tiles.
comptime static_mn = 72
comptime tile_m = 4
comptime tile_n = 8


def test_kernel[
    swizzle: Bool,
    warp_scan: Bool,
](
    group_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    num_groups_i: Int32,
    tiles_out: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    max_tiles_i: Int32,
    cta_counts: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    lane_mismatches: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
):
    var num_groups = Int(num_groups_i)
    var max_tiles = Int(max_tiles_i)
    var scheduler = TileScheduler[
        static_MN=static_mn,
        tile_shape=(tile_m, tile_n, 16),
        cluster=(1, 1, 1),
        swizzle=swizzle,
        warp_scan=warp_scan,
    ](num_groups, TileTensor(group_offsets, row_major(num_groups + 1)))

    var tiles = TileTensor(tiles_out, row_major(max_tiles, 3))
    var counts = TileTensor(cta_counts, row_major(grid_dim.x))
    var mismatches = TileTensor(lane_mismatches, row_major(grid_dim.x))

    var iter = 0
    var mismatch = False
    while True:
        var work_info = scheduler.fetch_next_work()
        var flags = (UInt32(work_info.is_valid_tile) << 1) | UInt32(
            work_info.terminate
        )
        # Each lane compares itself with lane 0 and the warp exits together on
        # any mismatch, so the collectives stay uniform.
        var lane0_m = warp.broadcast(work_info.m)
        var lane0_n = warp.broadcast(work_info.n)
        var lane0_flags = warp.broadcast(flags)
        var lane0_group = warp.broadcast(scheduler.current_group_idx)
        var disagrees = (
            work_info.m != lane0_m
            or work_info.n != lane0_n
            or flags != lane0_flags
            or scheduler.current_group_idx != lane0_group
        )
        if warp.max(UInt32(disagrees)) != 0:
            mismatch = True
            break
        if work_info.is_done():
            break
        if not work_info.is_valid():
            mismatch = True
        var tile_idx = iter * grid_dim.x + block_idx.x
        if lane_id() == 0 and tile_idx < max_tiles:
            tiles[tile_idx, 0] = work_info.m
            tiles[tile_idx, 1] = work_info.n
            tiles[tile_idx, 2] = scheduler.current_group_idx
        iter += 1

    if lane_id() == 0:
        counts[block_idx.x] = UInt32(iter)
        if mismatch:
            mismatches[block_idx.x] = 1


def verify_case[
    swizzle: Bool = False,
    warp_scan: Bool = True,
](ctx: DeviceContext, counts: Span[Int, _], grid: Int = 4) raises:
    var num_groups = len(counts)
    var host_offsets = ctx.enqueue_create_host_buffer[.uint32](num_groups + 1)
    var expected = List[UInt32]()
    comptime num_static_blocks = ceildiv(static_mn, tile_m)
    comptime strip_width = 16 if swizzle else num_static_blocks

    var offset = 0
    host_offsets[0] = 0
    for g in range(num_groups):
        var n_blocks = ceildiv(counts[g], tile_n)
        for first_m in range(0, num_static_blocks, strip_width):
            var end_m = min(first_m + strip_width, num_static_blocks)
            for nb in range(n_blocks):
                for mb in range(first_m, end_m):
                    expected.append(UInt32(mb * tile_m))
                    expected.append(UInt32(offset + nb * tile_n))
                    expected.append(UInt32(g))
        offset += counts[g]
        host_offsets[g + 1] = UInt32(offset)

    var expected_tiles = len(expected) // 3
    var dev_offsets = ctx.enqueue_create_buffer[.uint32](num_groups + 1)
    var dev_out = ctx.enqueue_create_buffer[.uint32](max(expected_tiles, 1) * 3)
    var dev_counts = ctx.enqueue_create_buffer[.uint32](grid)
    var dev_mismatches = ctx.enqueue_create_buffer[.uint32](grid)
    dev_mismatches.enqueue_fill(0)
    ctx.enqueue_copy(dev_offsets, host_offsets)

    ctx.enqueue_function[test_kernel[swizzle, warp_scan]](
        dev_offsets,
        Int32(num_groups),
        dev_out,
        Int32(expected_tiles),
        dev_counts,
        dev_mismatches,
        grid_dim=(grid,),
        block_dim=ctx.default_device_info.warp_size,
    )

    var host_out = ctx.enqueue_create_host_buffer[.uint32](
        max(expected_tiles, 1) * 3
    )
    var host_counts = ctx.enqueue_create_host_buffer[.uint32](grid)
    var host_mismatches = ctx.enqueue_create_host_buffer[.uint32](grid)
    ctx.enqueue_copy(host_out, dev_out)
    ctx.enqueue_copy(host_counts, dev_counts)
    ctx.enqueue_copy(host_mismatches, dev_mismatches)
    ctx.synchronize()

    var total_emitted = 0
    for b in range(grid):
        assert_equal(host_mismatches[b], 0)
        var want_count = (
            ceildiv(expected_tiles - b, grid) if b < expected_tiles else 0
        )
        assert_equal(Int(host_counts[b]), want_count)
        total_emitted += Int(host_counts[b])
    assert_equal(total_emitted, expected_tiles)

    for i in range(expected_tiles):
        assert_equal(host_out[i * 3], expected[i * 3])
        assert_equal(host_out[i * 3 + 1], expected[i * 3 + 1])
        assert_equal(host_out[i * 3 + 2], expected[i * 3 + 2])


def _raster_order_rank(order: RasterOrder) -> Int:
    """Returns the 0-based case index selected by `match`.

    Every case is named so the match fails to compile if `_enum_case_names`
    drifts from the comptime case constants.
    """
    match order:
        case .AlongN:
            return 0
        case .AlongM:
            return 1


def main() raises:
    # EnumLike conformance check for this scheduler's own `RasterOrder`
    # (distinct from `linalg.matmul.gpu.tile_scheduler.RasterOrder`).
    var along_n = RasterOrder.AlongN
    assert (
        _raster_order_rank(along_n) == 0
    ), "expected RasterOrder.AlongN to match case .AlongN"

    var along_m = RasterOrder.AlongM
    assert (
        _raster_order_rank(along_m) == 1
    ), "expected RasterOrder.AlongM to match case .AlongM"

    with DeviceContext() as ctx:
        var dense: List[Int] = [18, 6, 6]
        verify_case[warp_scan=False](ctx, dense)
        verify_case[swizzle=False](ctx, dense)
        verify_case[swizzle=True](ctx, dense)
        verify_case[swizzle=True, warp_scan=False](ctx, dense)

        # Sparse decode-like routing: crosses both wave32 (31/32) and wave64
        # (63/64) boundaries and spans multiple consecutive empty warp windows.
        var sparse = List[Int](length=200, fill=0)
        sparse[3] = 5
        sparse[31] = 1
        sparse[32] = 9
        sparse[63] = 17
        sparse[64] = 8
        sparse[199] = 3
        verify_case[swizzle=False](ctx, sparse)
        verify_case[warp_scan=False](ctx, sparse)

        # A grid wider than one group's tiles makes a single fetch skip
        # whole nonempty groups inside one warp window.
        var clustered = List[Int](length=40, fill=0)
        clustered[1] = 3
        clustered[2] = 8
        clustered[4] = 1
        clustered[5] = 2
        clustered[9] = 16
        clustered[33] = 4
        verify_case(ctx, clustered, grid=64)

        # All experts empty and zero groups.
        var all_empty = List[Int](length=130, fill=0)
        verify_case[swizzle=False](ctx, all_empty)
        var no_groups = List[Int]()
        verify_case[swizzle=False](ctx, no_groups)
