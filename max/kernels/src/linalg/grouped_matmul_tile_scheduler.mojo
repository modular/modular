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

"""Provides a persistent tile scheduler for grouped matmul GPU kernels."""

from std.builtin._enum import EnumLike
from std.bit import count_trailing_zeros
from std.math import ceildiv

from max.gpu import WARP_SIZE, block_idx, grid_dim, lane_id
import max.gpu.primitives.warp as warp

from std.utils.fast_div import FastDiv
from std.utils.coord import Coord
from std.utils.index import Index
from layout import ImmTileTensor, TensorLayout


@fieldwise_init
struct RasterOrder(EnumLike, TrivialRegisterPassable):
    """Represents the rasterization order used when traversing output tiles."""

    var _value: Int32

    comptime AlongN = Self(0)
    comptime AlongM = Self(1)

    comptime _enum_case_names = ParameterList.Of[
        "AlongN".value,
        "AlongM".value,
    ].values

    comptime _enum_case_types = TypeList.Splat[
        ParameterList[Self._enum_case_names].length, Tuple[]
    ].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        return Int(self._value)

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Trait=AnyType, Self._enum_case_types]()[
        id
    ]:
        comptime assert False, "RasterOrder has no payload"

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


@fieldwise_init
struct WorkInfo(TrivialRegisterPassable, Writable):
    """Holds the coordinates and validity state of a single output tile assigned to a CTA.
    """

    # Coordinates in output matrix
    var m: UInt32
    var n: UInt32
    # Whether work tile is completely OOB.
    var is_valid_tile: Bool
    var terminate: Bool

    @inline(.always)
    def __init__(
        out self,
    ):
        self.m = 0
        self.n = 0
        self.is_valid_tile = False
        self.terminate = False

    @inline(.always)
    def is_valid(self) -> Bool:
        return self.is_valid_tile

    @inline(.always)
    def is_done(self) -> Bool:
        return self.terminate

    @inline(.never)
    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "(",
            self.m,
            ", ",
            self.n,
            ", ",
            self.is_valid_tile,
            ", ",
            self.terminate,
            ")",
        )


# ===----------------------------------------------------------------------=== #
# Output Tile Scheduler
# ===----------------------------------------------------------------------=== #


# For simplicity, we always assume M is the static dimension here, because 2SM
# UMMA instructions need alignment on only the M dimension. When we use it, we
# ought to enable swapAB for grouped matmul.
struct TileScheduler[
    group_offsets_origin: ImmOrigin,
    OffsetsLayoutType: TensorLayout,
    //,
    *,
    static_MN: Int,  # if swapAB, then static_MN is M, otherwise N
    # note that the tile shape always refers to the original non-swapped AB
    # shape
    tile_shape: Coord[Int, Int, Int],
    cluster: Coord[Int, Int, Int] = Coord[Int, Int, Int](1, 1, 1),
    cta_group: Int = 1,
    swizzle: Bool = False,
    swapAB: Bool = True,
    invariant_offsets: Bool = True,
    warp_scan: Bool = False,
](TrivialRegisterPassable):
    """Schedules output tiles across CTAs for a persistent grouped matmul kernel.

    With `warp_scan` enabled, `fetch_next_work` is warp-collective. Every
    lane of the warp must call it with the same scheduler state.

    Parameters:
        group_offsets_origin: Memory origin of `group_offsets` (inferred).
        OffsetsLayoutType: Layout type of `group_offsets` (inferred).
        static_MN: Size of the static (non-reducing) output dimension. When
            `swapAB` is true this is M, otherwise N.
        tile_shape: Per-tile shape `(M, N, K)` of output tiles in the
            original non-swapped AB orientation.
        cluster: CTA cluster multicast shape `(M, N, K)`. Only the M
            dimension is supported; `cluster[1]` and `cluster[2]` must be 1.
        cta_group: CTAs cooperating per tile group along M. Must equal
            `cluster[0]`.
        swizzle: Whether to swizzle block indices for improved L2 reuse.
        swapAB: Whether to swap A and B operands. When true, the static
            dimension is M; when false, it is N.
        invariant_offsets: Whether `group_offsets` is read with invariant
            (non-coherent) loads, which the compiler may schedule above a
            programmatic-dependent-launch wait. Set it to False when a
            predecessor grid writes `group_offsets`.
        warp_scan: Whether lanes cooperate to scan a warp of groups at once.
    """

    var num_active_experts: Int
    var group_offsets: ImmTileTensor[
        .uint32, Self.OffsetsLayoutType, Self.group_offsets_origin
    ]
    var current_iter: Int32  # Tracks the scheduler's progress across kernel launches
    var current_group_idx: UInt32
    comptime static_dim = 0 if Self.swapAB else 1
    comptime dynamic_dim = 1 if Self.swapAB else 0
    comptime cta_group_tile_shape = Index(
        Self.tile_shape[0] * Self.cta_group, Self.tile_shape[1] * Self.cta_group
    )
    comptime div_dynamic_block = FastDiv[.uint32](
        Self.cta_group_tile_shape[Self.dynamic_dim]
    )
    var current_dynamic_dim_cumsum: UInt32
    var block_idx_start: UInt32
    comptime num_static_dim_blocks: UInt32 = UInt32(
        ceildiv(Self.static_MN, Self.tile_shape[Self.static_dim])
    )

    comptime kNum1DBlocksPerGroup: UInt32 = 16

    @inline(.always)
    def __init__(
        out self,
        num_active_experts: Int,
        group_offsets: ImmTileTensor[
            .uint32, Self.OffsetsLayoutType, Self.group_offsets_origin
        ],
    ):
        comptime assert (
            Self.cluster[1] == Self.cluster[2] == 1
        ), "Currently multicasting along non-M dimension is not supported"
        comptime assert Self.cta_group == Self.cluster[0], String(
            t"cta_group must be equal to cluster M size. Got cta_group = "
            t"{Self.cta_group} and cluster M size = {Self.cluster[0]}"
        )
        comptime cluster_m_size = Self.cluster[0] * Self.tile_shape[0]
        comptime cluster_n_size = Self.cluster[1] * Self.tile_shape[1]
        comptime assert (
            Self.cluster[0] == 1 or Self.static_MN % cluster_m_size == 0
        ) if Self.swapAB else (
            Self.cluster[1] == 1 or Self.static_MN % cluster_n_size == 0
        ), String(
            t"Problem static non-reducing dimension must be divisible by "
            t"the corresponding cluster size. Got {Self.static_MN} and "
            t"cluster ({cluster_m_size}, {cluster_n_size})"
        )

        self.num_active_experts = num_active_experts
        self.group_offsets = group_offsets
        self.current_iter = -1
        self.current_group_idx = 0
        self.current_dynamic_dim_cumsum = 0
        self.block_idx_start = 0

    @inline(.always)
    def _group_offset(self, idx: UInt32) -> UInt32:
        comptime if Self.invariant_offsets:
            return self.group_offsets[Int(idx)]
        else:
            return self.group_offsets.load[invariant=False](Coord(Int(idx)))

    @inline(.always)
    def fetch_next_work(mut self) -> WorkInfo:
        """Returns this CTA's next work tile.

        With `warp_scan` enabled, call collectively from the warp.

        Returns:
            The next work tile, or a done `WorkInfo` once no group is left.
        """
        comptime if Self.warp_scan:
            return self._fetch_next_work_warp()

        self.current_iter += 1
        var next_block_idx = UInt32(self.current_iter) * UInt32(
            grid_dim.x
        ) + UInt32(block_idx.x)
        var start_idx = self._group_offset(self.current_group_idx)

        var num_dynamic_dim_blocks: UInt32
        while True:
            if self.current_group_idx >= UInt32(self.num_active_experts):
                return WorkInfo(0, 0, False, True)

            var end_idx = self._group_offset(self.current_group_idx + 1)
            var current_dynamic_dim = end_idx - start_idx
            num_dynamic_dim_blocks = UInt32(
                rebind[Scalar[Self.div_dynamic_block.uint_type]](
                    current_dynamic_dim
                    + UInt32(Self.cta_group_tile_shape[Self.dynamic_dim] - 1)
                )
                / Self.div_dynamic_block
            )
            var current_dynamic_dim_block_cumsum = (
                self.current_dynamic_dim_cumsum + num_dynamic_dim_blocks
            )
            var current_dynamic_dim_block_idx_start = (
                current_dynamic_dim_block_cumsum * Self.num_static_dim_blocks
            )
            if next_block_idx < current_dynamic_dim_block_idx_start:
                break
            self.current_group_idx += 1
            self.current_dynamic_dim_cumsum = current_dynamic_dim_block_cumsum
            self.block_idx_start = current_dynamic_dim_block_idx_start
            start_idx = end_idx

        var group_local_block_idx = next_block_idx - self.block_idx_start
        return self._tile_work(
            start_idx, group_local_block_idx, num_dynamic_dim_blocks
        )

    # Not inlined: every warp role calls it, and one copy is faster than eight.
    @inline(.never)
    def _fetch_next_work_warp(mut self) -> WorkInfo:
        self.current_iter += 1
        var next_block_idx = UInt32(self.current_iter) * UInt32(
            grid_dim.x
        ) + UInt32(block_idx.x)
        var target_dyn_block = next_block_idx // Self.num_static_dim_blocks

        # Independent loads let each scan step cover `WARP_SIZE` groups.
        var num_groups = UInt32(self.num_active_experts)
        comptime mask_type = DType.uint32 if WARP_SIZE <= 32 else DType.uint64
        while self.current_group_idx < num_groups:
            var group = self.current_group_idx + UInt32(lane_id())
            var group_start: UInt32 = 0
            var group_blocks: UInt32 = 0
            if group < num_groups:
                group_start = self._group_offset(group)
                group_blocks = ceildiv(
                    self._group_offset(group + 1) - group_start,
                    UInt32(Self.cta_group_tile_shape[Self.dynamic_dim]),
                )
            var blocks_through = self.current_dynamic_dim_cumsum + (
                warp.prefix_sum(group_blocks)
            )
            # The first lane whose prefix passes the block owns it. An empty
            # group leaves the prefix flat, so it never owns one.
            var owners = warp.vote[mask_type](target_dyn_block < blocks_through)
            if owners != 0:
                var owner = UInt32(count_trailing_zeros(owners))
                self.current_group_idx += owner
                self.current_dynamic_dim_cumsum = warp.shuffle_idx(
                    blocks_through - group_blocks, owner
                )
                var start_idx = warp.shuffle_idx(group_start, owner)
                var num_dynamic_dim_blocks = warp.shuffle_idx(
                    group_blocks, owner
                )
                var group_local_block_idx = (
                    next_block_idx
                    - self.current_dynamic_dim_cumsum
                    * Self.num_static_dim_blocks
                )
                return self._tile_work(
                    start_idx, group_local_block_idx, num_dynamic_dim_blocks
                )

            self.current_group_idx += UInt32(WARP_SIZE)
            self.current_dynamic_dim_cumsum = warp.shuffle_idx(
                blocks_through, UInt32(WARP_SIZE - 1)
            )

        return WorkInfo(0, 0, False, True)

    @inline(.always)
    def _tile_work(
        self,
        start_idx: UInt32,
        group_local_block_idx: UInt32,
        num_dynamic_dim_blocks: UInt32,
    ) -> WorkInfo:
        # Both scans stop at the group that owns the block, so no tile falls
        # past its group. This is not a `debug_assert`: the PTX compiler
        # crashes on the SM100 kernel when it carries the assert's failure
        # path.
        var num_n_blocks = (
            num_dynamic_dim_blocks if Self.swapAB else Self.num_static_dim_blocks
        )
        var m_block_idx, n_block_idx = self._get_swizzled_block_idx(
            num_n_blocks, group_local_block_idx, num_dynamic_dim_blocks
        )
        var m = m_block_idx * UInt32(Self.tile_shape[0])
        var n = n_block_idx * UInt32(Self.cta_group_tile_shape[1])
        if Self.swapAB:
            n += start_idx
        else:
            m += start_idx
        return WorkInfo(m, n, True, False)

    @inline(.always)
    def _get_swizzled_block_idx(
        self,
        num_n_blocks: UInt32,
        _block_idx: UInt32,
        num_dynamic_dim_blocks: UInt32,
    ) -> Tuple[UInt32, UInt32]:
        """
        Calculates swizzled (m_block_idx, n_block_idx) based on the overall block_idx.
        Returns a tuple (m_block_idx, n_block_idx).
        """
        var primary_num_blocks: UInt32 = (
            Self.num_static_dim_blocks if Self.swapAB else num_dynamic_dim_blocks
        )
        var div_primary_num_blocks = FastDiv[.uint32](Int(primary_num_blocks))
        comptime uint_type = div_primary_num_blocks.uint_type
        var block_idx = rebind[Scalar[uint_type]](_block_idx)
        if not Self.swizzle:
            return (
                UInt32(block_idx % div_primary_num_blocks),
                UInt32(block_idx / div_primary_num_blocks),
            )

        var m_block_idx: UInt32
        var n_block_idx: UInt32

        # Swizzle for better L2 usages
        # Since we will only multicast on the M-dimension if any, the primary
        # dimension must be along M.
        var secondary_num_blocks: UInt32 = (
            num_dynamic_dim_blocks if Self.swapAB else Self.num_static_dim_blocks
        )
        var num_blocks_per_group = (
            secondary_num_blocks * Self.kNum1DBlocksPerGroup
        )
        var div_num_blocks_per_group = FastDiv[.uint32](
            Int(num_blocks_per_group)
        )
        var group_idx = UInt32(block_idx / div_num_blocks_per_group)
        var first_block_idx = group_idx * Self.kNum1DBlocksPerGroup
        var in_group_idx = block_idx % div_num_blocks_per_group
        var num_blocks_in_group = min(
            Self.kNum1DBlocksPerGroup, primary_num_blocks - first_block_idx
        )
        var div_num_blocks_in_group = FastDiv[.uint32](Int(num_blocks_in_group))
        comptime uint_type2 = div_num_blocks_in_group.uint_type
        m_block_idx = first_block_idx + UInt32(
            in_group_idx % div_num_blocks_in_group
        )
        n_block_idx = UInt32(in_group_idx / div_num_blocks_in_group)

        return (m_block_idx, n_block_idx)


def warp_scan_pays(rows: Int, num_groups: Int) -> Bool:
    """Returns whether `TileScheduler`'s warp scan finds tiles faster than its
    scalar walk.

    One scan step skips a warp of empty groups, but costs more than one step
    of the scalar walk. With at most half as many rows as groups, at least
    half of the groups are empty, and skipping them pays for the scan.

    Args:
        rows: Total rows over all groups.
        num_groups: Group count.

    Returns:
        True to launch the warp scan, False for the scalar walk.
    """
    return 2 * rows <= num_groups
