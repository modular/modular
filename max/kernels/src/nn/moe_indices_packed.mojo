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
"""The MoE index build of packed routing rows, in one CTA.

`routing` is `[tokens, 2 * top_k]` float32: each token's expert ids, then
their weights, as a router writes them and an allgather replicates them.
Slot `i = t * top_k + j` goes to group `id - expert_offset` when that is
below `local_experts`, else to the trailing group `local_experts`. The
outputs are `moe_create_indices`' over `local_experts + 1` groups, plus the
groups' scale offsets and the weights copied dense.

A stable counting sort, so the order is deterministic: each warp counts its
span of slots per group into its own row of a `[WARPS, groups]` table;
after a meet, each group's column becomes the warps' exclusive bases; after
another, one warp scans the group totals into the starts; after the last,
each warp places its slots at start + base + its rank among the lanes with
the same group. The schedule and the arithmetic are the Moka component's
(`Kernels/moka/kernels/moka_moe/moe_indices_packed_plan.mojo`), whose
ops call the helpers below.
"""

from std.bit import pop_count
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import align_up, ceildiv
from std.memory import MutOpaquePointer
from std.os import abort

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.primitives import warp
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)
from max.gpu.sync import barrier, syncwarp
from std.utils import StaticTuple

comptime WARPS = 32
comptime THREADS = WARPS * WARP_SIZE
comptime MAX_GROUPS = THREADS
"""A thread per group sums its column of the counts."""
comptime ALIGN = 128
"""Scale rows of a group are padded to this many."""

comptime POISONS = 3
"""Planted faults, `poison` 1 through 3, each of which a test must catch:
1 files other devices' slots under group 0, 2 reverses the ranks of a lane's
group, 3 skips the last slot's weight. Every fault writes in bounds, so the
tests can run under a sanitizer and under the redzone allocator."""

comptime In[T: DType] = Pointer[Scalar[T], ImmUnsafeUntrackedOrigin]
comptime Out[T: DType] = Pointer[Scalar[T], MutUnsafeUntrackedOrigin]
comptime Smem = Pointer[
    UInt32, MutUnsafeUntrackedOrigin, address_space=AddressSpace.shared
]


@always_inline
def _untracked[
    T: AnyType, mut: Bool, origin: Origin[mut=mut], //
](p: Optional[Pointer[T, origin]]) -> Optional[
    Pointer[T, UnsafeUntrackedOrigin[mut=mut]]
]:
    if case .some(x) = p:
        return x.unsafe_origin_cast[UnsafeUntrackedOrigin[mut=mut]]()
    return None


@always_inline
def _operand[
    T: AnyType, origin: Origin, //
](p: Optional[Pointer[T, origin]]) -> Pointer[T, origin]:
    # A message would inline formatting and printf at every call site.
    guard case .some(x) = p else:
        abort()
    return x


struct PackedIndicesArgs[
    routing_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
    order_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    start_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    restore_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    expert_ids_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    usage_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    scales_offset_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    weights_origin: MutOrigin = MutUnsafeUntrackedOrigin,
](DevicePassable, ImplicitlyCopyable):
    """The index build's operands, one kernel parameter.

    Each operand keeps the origin of the memory it points to; one left out
    defaults to an untracked origin. The launch passes the kernel an untracked
    copy, since a kernel's parameter types must be concrete.

    Parameters:
        routing_origin: The origin of the routing rows.
        order_origin: The origin of `order`.
        start_origin: The origin of `start`.
        restore_origin: The origin of `restore`.
        expert_ids_origin: The origin of `expert_ids`.
        usage_origin: The origin of `usage`.
        scales_offset_origin: The origin of `scales_offset`.
        weights_origin: The origin of `weights`.
    """

    var routing: Optional[ImmPointer[Float32, Self.routing_origin]]
    """`[tokens, 2 * top_k]`: ids as float32, then weights."""
    var order: Optional[MutPointer[UInt32, Self.order_origin]]
    """`[slots]` slot of each sorted position."""
    var start: Optional[MutPointer[UInt32, Self.start_origin]]
    """`[groups + 1]` first sorted position of each group, then the total."""
    var restore: Optional[MutPointer[UInt32, Self.restore_origin]]
    """`[slots]` sorted position of each slot."""
    var expert_ids: Optional[MutPointer[Int32, Self.expert_ids_origin]]
    """`[groups]` each group's id, `g`."""
    var usage: Optional[MutPointer[UInt32, Self.usage_origin]]
    """`[2]` the largest group's count, then the group count."""
    var scales_offset: Optional[MutPointer[UInt32, Self.scales_offset_origin]]
    """`[groups]` scale-row tiles each group's start is shifted by."""
    var weights: Optional[MutPointer[Float32, Self.weights_origin]]
    """`[slots]` each slot's weight, dense."""
    var tokens: Int64
    var expert_offset: Int64

    comptime device_type: AnyType = PackedIndicesArgs[]

    def __init__(
        out self,
        *,
        tokens: Int64,
        expert_offset: Int64,
        routing: Optional[ImmPointer[Float32, Self.routing_origin]] = {},
        order: Optional[MutPointer[UInt32, Self.order_origin]] = {},
        start: Optional[MutPointer[UInt32, Self.start_origin]] = {},
        restore: Optional[MutPointer[UInt32, Self.restore_origin]] = {},
        expert_ids: Optional[MutPointer[Int32, Self.expert_ids_origin]] = {},
        usage: Optional[MutPointer[UInt32, Self.usage_origin]] = {},
        scales_offset: Optional[
            MutPointer[UInt32, Self.scales_offset_origin]
        ] = {},
        weights: Optional[MutPointer[Float32, Self.weights_origin]] = {},
    ):
        """Takes the operands a launch uses. A helper aborts if an operand it
        uses was left out."""
        self.routing = routing
        self.order = order
        self.start = start
        self.restore = restore
        self.expert_ids = expert_ids
        self.usage = usage
        self.scales_offset = scales_offset
        self.weights = weights
        self.tokens = tokens
        self.expert_offset = expert_offset

    def _untracked(self) -> PackedIndicesArgs[]:
        """The same operands with untracked origins, as the kernel takes them.
        """
        return PackedIndicesArgs[](
            tokens=self.tokens,
            expert_offset=self.expert_offset,
            routing=_untracked(self.routing),
            order=_untracked(self.order),
            start=_untracked(self.start),
            restore=_untracked(self.restore),
            expert_ids=_untracked(self.expert_ids),
            usage=_untracked(self.usage),
            scales_offset=_untracked(self.scales_offset),
            weights=_untracked(self.weights),
        )

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[PackedIndicesArgs[]](self._untracked(), target)


@always_inline
def warp_span(slots: Int, w: Int) -> Tuple[Int, Int]:
    """Warp `w`'s slots `[lo, hi)`: equal spans of whole 32-slot chunks."""
    var span = ceildiv(slots, THREADS) * WARP_SIZE
    var lo = min(w * span, slots)
    return (lo, min(lo + span, slots))


@always_inline
def slot_group[
    top_k: Int, local_experts: Int, poison: Int = 0
](a: PackedIndicesArgs[...], i: Int) -> Int:
    """Slot `i`'s group; other devices' experts share the last one."""
    var routing = _operand(a.routing)
    var e = Int(routing.unsafe_offset((i // top_k) * 2 * top_k + i % top_k)[])
    var g = e - Int(a.expert_offset)
    if g < 0 or g >= local_experts:
        return 0 if poison == 1 else local_experts
    return g


@always_inline
def _lanes_below() -> UInt32:
    return (UInt32(1) << UInt32(lane_id())) - 1


@always_inline
def _same_group(g: Int) -> UInt32:
    """The lanes of the warp whose slot is in group `g`."""
    return UInt32(warp.match_any[mask_type=DType.uint32](Int32(g)))


@always_inline
def count_span[
    top_k: Int, local_experts: Int, poison: Int = 0
](a: PackedIndicesArgs[...], row: Smem, w: Int):
    """Warp `w` counts its span per group into its `row`, and copies its
    slots' weights dense."""
    comptime groups = local_experts + 1
    var routing = _operand(a.routing)
    var weights = _operand(a.weights)
    var lane = Int(lane_id())
    for g in range(lane, groups, WARP_SIZE):
        row.unsafe_offset(g)[] = 0
    syncwarp()
    var slots = Int(a.tokens) * top_k
    var lo, hi = warp_span(slots, w)
    for base in range(lo, hi, WARP_SIZE):
        var i = base + lane
        var on = i < hi
        var g = slot_group[top_k, local_experts, poison](a, i) if on else groups
        if on and not (poison == 3 and i == slots - 1):
            weights.unsafe_offset(i)[] = routing.unsafe_offset(
                (i // top_k) * 2 * top_k + top_k + i % top_k
            )[]
        var same = _same_group(g)
        # the lowest lane of each group adds the group's lanes
        if on and (same & _lanes_below()) == 0:
            row.unsafe_offset(g)[] += UInt32(pop_count(same))
        syncwarp()


@always_inline
def column_bases[local_experts: Int](table: Smem, totals: Smem, t: Int):
    """Thread `t`'s group column: each warp's count becomes the counts of the
    warps before it, and the column's sum goes to `totals`."""
    comptime groups = local_experts + 1
    if t < groups:
        var run = UInt32(0)
        comptime for w in range(WARPS):
            var c = table.unsafe_offset(w * groups + t)[]
            table.unsafe_offset(w * groups + t)[] = run
            run += c
        totals.unsafe_offset(t)[] = run


@always_inline
def scan_groups[
    local_experts: Int
](a: PackedIndicesArgs[...], totals: Smem, starts: Smem):
    """Warp 0 scans the group totals into `starts` and writes the CSR, the
    ids, the scale offsets and the usage."""
    comptime groups = local_experts + 1
    comptime per = ceildiv(groups, WARP_SIZE)
    var start = _operand(a.start)
    var expert_ids = _operand(a.expert_ids)
    var scales_offset = _operand(a.scales_offset)
    var usage = _operand(a.usage)
    var lane = Int(lane_id())
    var first = lane * per
    var mine = UInt32(0)
    var mine_aligned = UInt32(0)
    var most = UInt32(0)
    comptime for j in range(per):
        if first + j < groups:
            var c = totals.unsafe_offset(first + j)[]
            mine += c
            mine_aligned += align_up(c, UInt32(ALIGN))
            most = max(most, c)
    var at = warp.prefix_sum[exclusive=True](mine)
    var at_aligned = warp.prefix_sum[exclusive=True](mine_aligned)
    most = warp.max(most)
    comptime for j in range(per):
        var g = first + j
        if g < groups:
            var c = totals.unsafe_offset(g)[]
            starts.unsafe_offset(g)[] = at
            start.unsafe_offset(g)[] = at
            expert_ids.unsafe_offset(g)[] = Int32(g)
            scales_offset.unsafe_offset(g)[] = at_aligned // UInt32(
                ALIGN
            ) - at // UInt32(ALIGN)
            at += c
            at_aligned += align_up(c, UInt32(ALIGN))
    if lane == WARP_SIZE - 1:
        start.unsafe_offset(groups)[] = at
    if lane == 0:
        usage.unsafe_offset(0)[] = most
        usage.unsafe_offset(1)[] = UInt32(groups)


@always_inline
def scatter_span[
    top_k: Int, local_experts: Int, poison: Int = 0
](a: PackedIndicesArgs[...], row: Smem, starts: Smem, w: Int):
    """Warp `w` places its span's slots, in slot order within each group."""
    comptime groups = local_experts + 1
    var order = _operand(a.order)
    var restore = _operand(a.restore)
    var lane = Int(lane_id())
    var lo, hi = warp_span(Int(a.tokens) * top_k, w)
    for base in range(lo, hi, WARP_SIZE):
        var i = base + lane
        var on = i < hi
        var g = slot_group[top_k, local_experts, poison](a, i) if on else groups
        var same = _same_group(g)
        if on:
            # Fault 2 ranks a lane by the lanes above it instead of below,
            # reversing its group's ranks. Both are permutations of
            # `[0, count)`, so the fault writes only in bounds: a sanitizer or
            # redzone allocator must see the tests catch it, not a write past
            # `order`.
            var rank = UInt32(pop_count(same & _lanes_below()))
            if poison == 2:
                rank = UInt32(pop_count(same & ~_lanes_below())) - 1
            var pos = starts.unsafe_offset(g)[] + row.unsafe_offset(g)[] + rank
            order.unsafe_offset(Int(pos))[] = UInt32(i)
            restore.unsafe_offset(i)[] = pos
        syncwarp()
        if on and (same & _lanes_below()) == 0:
            row.unsafe_offset(g)[] += UInt32(pop_count(same))
        syncwarp()


def smem_words(local_experts: Int) -> Int:
    """The count table, then the group totals, then the starts."""
    return (WARPS + 2) * (local_experts + 1)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS))
)
def _moe_indices_packed[
    top_k: Int, local_experts: Int, poison: Int
](a: PackedIndicesArgs[]):
    comptime groups = local_experts + 1
    var table = (
        external_memory[UInt8, address_space=.shared, alignment=16]()
        .unsafe_bitcast[UInt32]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var totals = table.unsafe_offset(WARPS * groups)
    var starts = totals.unsafe_offset(groups)
    var w = Int(warp_id())
    # The routing is the grid before this one's. Release right after the
    # wait, as the other routing kernels do: dependents wait for this kernel
    # to finish before they read what it writes.
    wait_on_dependent_grids()
    launch_dependent_grids()
    count_span[top_k, local_experts, poison](
        a, table.unsafe_offset(w * groups), w
    )
    barrier()
    column_bases[local_experts](table, totals, Int(thread_idx.x))
    barrier()
    if w == 0:
        scan_groups[local_experts](a, totals, starts)
    barrier()
    scatter_span[top_k, local_experts, poison](
        a, table.unsafe_offset(w * groups), starts, w
    )


def moe_indices_packed[
    top_k: Int, local_experts: Int, poison: Int = 0
](a: PackedIndicesArgs[...], ctx: DeviceContext) raises:
    """Builds the indices of `a.tokens` packed routing rows.

    Every id must be a whole number below 2^24, as a router writes it.
    `poison` plants a fault for the tests.
    """
    comptime assert local_experts + 1 <= MAX_GROUPS, "too many groups"
    ctx.enqueue_function[_moe_indices_packed[top_k, local_experts, poison]](
        a,
        execution_config=pdl_launch_config(
            grid_dim=1,
            block_dim=THREADS,
            shared_mem_bytes=smem_words(local_experts) * 4,
            pdl_level=PDLLevel.ON,
        ),
    )
