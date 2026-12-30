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
"""Routed experts of one tensor-parallel rank at decode, on SM100 in bf16.

At TP width every rank holds every expert at a slice of its intermediate
width, so every routed row runs on every rank: gate_up (`2 * inter` rows of
`hidden`), the clamped SwiGLU (`gate <= limit`, `-limit <= up <= limit`), and
down (`hidden` rows of `inter`). The output is one bf16 row a routed slot, in
slot order `token * top_k + k`, before the routing weight; the caller sums
over `k` and reduces over the ranks.

Two launches a call:

- `routing_blocks`, one CTA: a stable counting sort of the slots by expert
  into blocks of `TN` rows (expert ascending, slots ascending within an
  expert). It writes the block count, each block's expert and valid rows,
  and each block row's token and slot.
- The expert kernel, one persistent CTA a SM. Decode gives an expert 1 to 64
  rows, so the weights are the MMA's 128-row A operand and a block's `TN`
  token rows its B operand (swap AB): every weight byte streams once a
  block. Tasks are claimed from a device counter: every block's L1 tiles
  (`act[b, 64n : 64n + 64]`, the SwiGLU of 128 interleaved gate/up rows),
  then its L2 tiles (`y[b, 256n : 256n + 256]`, two 128-row blocks of down).
  An L2 tile's token warp waits on the block's counter for its L1 tiles,
  which any CTA may run, and the epilogue stores each output row to its
  slot.

The weights are read in the checkpoint layout (gate_up's gate rows, then
its up rows). A rank-5 TMA view of gate_up lands each 128-row tile with gate
and up rows interleaved 8 at a time, so a gate row's epilogue thread meets
its up row 8 lanes over; down's tiles are plain 128 x 64 boxes.

Warp roles: epi (warps 0-3) owns the accumulator out of TMEM; sched (4)
claims tasks; load (5) streams weight tiles by TMA; mma (6) owns TMEM and
issues the MMAs; load_b (7) copies the block's token rows (L1) or act rows
(L2) by `cp.async`. Every role walks the same two-slot task ring; a ring of 4
stages of two weight tiles and their token tiles feeds the MMA, and two
accumulator stages let the epilogue overlap the next task. At 16 tokens or
fewer the scheduler claims a CTA's next task only once the load warp has
issued the current one's last tile, so the grid's tail is shorter.

The workspace is scratch: the routing kernel zeroes the task claim and the
block counters a call uses, so no state carries from one call to the next.
"""

from std.atomic import Atomic
from std.bit import pop_count
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import ceildiv, exp, recip
from std.memory import MutOpaquePointer
from std.sys import llvm_intrinsic
from std.utils import StaticTuple

from layout.tma_async import SharedMemBarrier
from linalg.arch.sm100.mma import MmaOpSM100_SS, _create_mma_desc_k_major
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    grid_dim,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.compute.arch.mma_nvidia_sm100 import mma_arrive
from max.gpu.compute.arch.tcgen05 import (
    tcgen05_alloc,
    tcgen05_dealloc,
    tcgen05_fence_after,
    tcgen05_fence_before,
    tcgen05_ld,
    tcgen05_load_wait,
    tcgen05_release_allocation_lock,
)
from max.gpu.host import DeviceBuffer, DeviceContext, FuncAttribute
from max.gpu.host.nvidia.tma import (
    TMADescriptor,
    TensorMapSwizzle,
    create_tma_descriptor,
    prefetch_tma_descriptor,
)
from max.gpu.memory import (
    AddressSpace,
    async_copy,
    cp_async_bulk_tensor_shared_cluster_global,
    external_memory,
    fence_async_view_proxy,
    fence_mbarrier_init,
)
from max.gpu.primitives import warp
from max.gpu.primitives.cluster import elect_one_sync
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from max.gpu.sync import (
    async_copy_arrive,
    barrier,
    named_barrier,
    named_barrier_arrive,
    syncwarp,
)

comptime SPtr = Pointer[
    _, MutUnsafeUntrackedOrigin, address_space=AddressSpace.shared
]
comptime GPtr = Pointer[_, MutUnsafeUntrackedOrigin]

comptime BM = 128
"""Weight rows of a tile: the MMA's M."""
comptime BK = 64
"""Elements of a K tile: one 128-byte swizzle row of bf16."""
comptime STAGES = 4
"""Ring stages, each two weight tiles and their token tiles."""
comptime MAX_SLOTS = 1024
"""Routed slots (`tokens * top_k`) the routing kernel sorts, one a thread."""
comptime ROUTE_WARPS = MAX_SLOTS // WARP_SIZE
comptime LIMIT_DEFAULT: Float32 = 10.0

comptime LINE_WORDS = 32
"""Counter words a 128-byte line; line 0 is the header, block b's is 1 + b."""
comptime NBLOCKS_WORD = 0
"""The header's block count, which the routing kernel writes every call."""
comptime CLAIM_WORD = 4
comptime COUNTER_CAP = 16_000_000
"""Polls of a block counter before the launch traps as hung."""

comptime NAMED_TMEM_PTR = 1
"""The MMA warp publishes the TMEM base; the epilogue warps read it."""
comptime NAMED_GROUP = 2
"""The epilogue warps meet before an L1 tile's counter add."""


def auto_tn(tokens: Int) -> Int:
    """Returns the token rows a block takes at `tokens` tokens.

    Up to 16 tokens the block holds every row an expert can get (a token
    picks an expert at most once), so no expert's weights stream twice;
    above, 32, which measured faster than 64 at 40 and 64 tokens even with a
    hot expert's weights streamed twice.
    """
    if tokens <= 8:
        return 8
    if tokens <= 16:
        return 16
    return 32


def max_blocks(tokens: Int, tn: Int, num_experts: Int, top_k: Int) -> Int:
    """Returns the most blocks `tokens` tokens can take at `tn` rows a block.

    Each active expert adds at most one partial block.
    """
    var slots = tokens * top_k
    return min(slots, ceildiv(slots, tn) + min(num_experts, slots))


struct RoutedTpWorkspace[num_experts: Int, top_k: Int, inter: Int]:
    """The byte layout of the workspace, sized for `max_tokens` tokens.

    The counters come first, then the routing tables, then the act rows.
    Every call writes what it reads, so the workspace needs no initial value.
    """

    @staticmethod
    def blocks_cap(max_tokens: Int) -> Int:
        """Returns the most blocks a call of at most `max_tokens` can take."""
        var cap = 0
        for tn in [8, 16, 32]:
            # `auto_tn` sends at most 8 or 16 tokens to blocks of 8 or 16.
            var t = min(max_tokens, tn if tn < 32 else max_tokens)
            cap = max(cap, max_blocks(t, tn, Self.num_experts, Self.top_k))
        return cap

    @staticmethod
    def rows_cap(max_tokens: Int) -> Int:
        """Returns the most block rows a call of at most `max_tokens` takes."""
        var cap = 0
        for tn in [8, 16, 32]:
            var t = min(max_tokens, tn if tn < 32 else max_tokens)
            cap = max(cap, tn * max_blocks(t, tn, Self.num_experts, Self.top_k))
        return cap

    @staticmethod
    def counter_lines(max_tokens: Int) -> Int:
        return 1 + Self.blocks_cap(max_tokens)

    @staticmethod
    def binfo_offset(max_tokens: Int) -> Int:
        return Self.counter_lines(max_tokens) * LINE_WORDS * 4

    @staticmethod
    def row_token_offset(max_tokens: Int) -> Int:
        return Self.binfo_offset(max_tokens) + 4 * Self.blocks_cap(max_tokens)

    @staticmethod
    def row_slot_offset(max_tokens: Int) -> Int:
        return Self.row_token_offset(max_tokens) + 4 * Self.rows_cap(max_tokens)

    @staticmethod
    def act_offset(max_tokens: Int) -> Int:
        var o = Self.row_slot_offset(max_tokens) + 4 * Self.rows_cap(max_tokens)
        return ceildiv(o, 128) * 128

    @staticmethod
    def bytes(max_tokens: Int) -> Int:
        """Returns the workspace bytes for calls of at most `max_tokens`."""
        return Self.act_offset(max_tokens) + 2 * Self.inter * Self.rows_cap(
            max_tokens
        )


# ===----------------------------------------------------------------------=== #
# Routing
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct RoutingArgs(DevicePassable, ImplicitlyCopyable):
    """The routing kernel's operands, one kernel parameter."""

    var topk_ids: Pointer[Int32, ImmUnsafeUntrackedOrigin]
    """`[tokens, top_k]` expert ids."""
    var header: GPtr[UInt32]
    """The counters: the block count goes to `NBLOCKS_WORD`, and the claim
    and each block's line are zeroed for the expert kernel."""
    var binfo: GPtr[Int32]
    """`[blocks]` each block's `expert << 16 | valid rows`."""
    var row_token: GPtr[Int32]
    """`[blocks * TN]` each block row's token. Rows past a block's valid
    rows are not written: no one reads them."""
    var row_slot: GPtr[Int32]
    """`[blocks * TN]` each block row's slot, written as `row_token`."""
    var tokens: Int64

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @staticmethod
    def get_type_name() -> String:
        return "RoutingArgs"


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MAX_SLOTS))
)
def _routing_blocks[num_experts: Int, top_k: Int, tn: Int](a: RoutingArgs):
    """One CTA, a thread a slot. Warp w counts its 32 slots per expert into
    row w of a `[warps, experts]` table; each expert's column becomes the
    warps' exclusive bases and its total; warp 0 scans the experts' block
    counts into block starts; then each slot takes the row at its expert's
    first block plus its base plus its rank among the warp's lanes with the
    same expert."""
    comptime E = num_experts
    var table = (
        external_memory[UInt8, address_space=.shared, alignment=16]()
        .unsafe_bitcast[UInt32]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var totals = table.unsafe_offset(ROUTE_WARPS * E)
    var starts = totals.unsafe_offset(E)
    var w = Int(warp_id())
    var lane = Int(lane_id())
    var tid = Int(thread_idx.x)
    # The ids are the grid before this one's. The expert kernel waits for
    # this kernel to finish before it reads the tables, so it may start now.
    wait_on_dependent_grids()
    launch_dependent_grids()
    var row = table.unsafe_offset(w * E)
    for e in range(lane, E, WARP_SIZE):
        row.unsafe_offset(e)[] = 0
    syncwarp()
    var slots = Int(a.tokens) * top_k
    var s = tid
    var e = E
    if s < slots:
        var id = Int(a.topk_ids.unsafe_offset(s)[])
        if id >= 0 and id < E:
            e = id
    var same = UInt32(warp.match_any[mask_type=DType.uint32](Int32(e)))
    var below = same & ((UInt32(1) << UInt32(lane)) - 1)
    if e < E and below == 0:
        row.unsafe_offset(e)[] = UInt32(pop_count(same))
    barrier()
    if tid < E:
        var run = UInt32(0)
        comptime for ww in range(ROUTE_WARPS):
            var c = table.unsafe_offset(ww * E + tid)[]
            table.unsafe_offset(ww * E + tid)[] = run
            run += c
        totals.unsafe_offset(tid)[] = run
    barrier()
    if w == 0:
        comptime per = ceildiv(E, WARP_SIZE)
        var first = lane * per
        var mine = UInt32(0)
        comptime for j in range(per):
            if first + j < E:
                mine += ceildiv(totals.unsafe_offset(first + j)[], UInt32(tn))
        var at = warp.prefix_sum[exclusive=True](mine)
        comptime for j in range(per):
            if first + j < E:
                starts.unsafe_offset(first + j)[] = at
                at += ceildiv(totals.unsafe_offset(first + j)[], UInt32(tn))
        if lane == WARP_SIZE - 1:
            a.header.unsafe_offset(NBLOCKS_WORD)[] = at
    barrier()
    if tid < E:
        var n = Int(totals.unsafe_offset(tid)[])
        var b0 = Int(starts.unsafe_offset(tid)[])
        for j in range(ceildiv(n, tn)):
            a.binfo.unsafe_offset(b0 + j)[] = Int32(
                (tid << 16) | min(tn, n - j * tn)
            )
            a.header.unsafe_offset(LINE_WORDS * (1 + b0 + j))[] = 0
    if tid == 0:
        a.header.unsafe_offset(CLAIM_WORD)[] = 0
    if e < E:
        var r = Int(table.unsafe_offset(w * E + e)[] + UInt32(pop_count(below)))
        var at = Int(starts.unsafe_offset(e)[]) * tn + r
        a.row_token.unsafe_offset(at)[] = Int32(s // top_k)
        a.row_slot.unsafe_offset(at)[] = Int32(s)


def routing_blocks_smem(num_experts: Int) -> Int:
    """Returns the routing kernel's shared memory: the count table, then the
    experts' totals, then their first blocks."""
    return (ROUTE_WARPS + 2) * num_experts * 4


# ===----------------------------------------------------------------------=== #
# The expert kernel
# ===----------------------------------------------------------------------=== #


struct RoutedTpConfig[tn: Int, hidden: Int, inter: Int]:
    """A launch's numbers at `tn` token rows a block: the shapes' tile
    counts, the SMEM, barrier and TMEM layout, and the arrival counts."""

    comptime TN = Self.tn
    comptime NL1 = 2 * Self.inter // BM
    """L1 tiles a block: 128 interleaved gate/up rows, 64 act columns."""
    comptime NL2 = Self.hidden // (2 * BM)
    """L2 tiles a block: two 128-row blocks of down, 256 output columns."""
    comptime KH = Self.hidden // BK
    comptime KI = Self.inter // BK
    comptime KB1 = Self.KH // 2
    """Stages an L1 tile takes: two K tiles of its 128 rows a stage."""
    comptime KB2 = Self.KI
    """Stages an L2 tile takes: its two row blocks at one K tile a stage."""

    comptime W_BYTES = BM * BK * 2
    comptime T_BYTES = Self.TN * BK * 2
    comptime TASKS = 2
    comptime TASK_WORDS = 8
    comptime OFF_TASK = 0
    comptime OFF_W = 1024
    """Stage s's weight tiles at `OFF_W + (j * STAGES + s) * W_BYTES`."""
    comptime OFF_T = Self.OFF_W + 2 * STAGES * Self.W_BYTES
    comptime OFF_BARS = Self.OFF_T + 2 * STAGES * Self.T_BYTES

    comptime TASK_FULL = 0
    comptime TASK_EMPTY = Self.TASK_FULL + Self.TASKS
    comptime AB_FULL = Self.TASK_EMPTY + Self.TASKS
    comptime AB_EMPTY = Self.AB_FULL + STAGES
    comptime ACC_FULL = Self.AB_EMPTY + STAGES
    comptime ACC_EMPTY = Self.ACC_FULL + 2
    comptime TMEM_FREE = Self.ACC_EMPTY + 2
    comptime NEED_FULL = Self.TMEM_FREE + 1
    comptime NEED_EMPTY = Self.NEED_FULL + 1
    comptime NBARS = Self.NEED_EMPTY + 1
    comptime OFF_TMEM_ADDR = Self.OFF_BARS + 8 * Self.NBARS
    comptime SMEM = Self.OFF_TMEM_ADDR + 16

    comptime EPI_THREADS = 4 * WARP_SIZE
    comptime THREADS = 8 * WARP_SIZE
    comptime SCHED = 4
    comptime LOAD = 5
    comptime MMA = 6
    comptime LOAD_B = 7
    comptime TASK_FULL_COUNT = WARP_SIZE
    comptime TASK_EMPTY_COUNT = Self.THREADS
    comptime AB_FULL_COUNT = 1 + WARP_SIZE
    """The weight load's arming arrival, then each token lane's arrival."""
    comptime TX_W = 2 * Self.W_BYTES

    comptime ACC_COLS = 2 * Self.TN
    """An accumulator stage: an L2 tile's two row blocks side by side."""
    comptime TMEM_COLS = max(32, 2 * Self.ACC_COLS)

    @staticmethod
    def check():
        comptime assert (
            Self.TN == 8 or Self.TN == 16 or Self.TN == 32
        ), "8, 16 or 32 token rows a block"
        comptime assert (
            Self.hidden % (2 * BM) == 0 and Self.KH % 2 == 0
        ), "hidden is a whole number of 256-row L2 tiles"
        comptime assert (
            2 * Self.inter
        ) % BM == 0 and Self.inter % BK == 0, (
            "inter is a whole number of 64-column act tiles"
        )
        comptime assert Self.SMEM <= 232448, "the layout fits shared memory"


struct RoutedTpParams(DevicePassable, ImplicitlyCopyable):
    """TMA descriptors and addresses, passed as one grid constant."""

    var w1_desc: TMADescriptor
    """The gate_up weights as `(experts, groups, 2, 8, hidden)`: a box is 8
    groups of 8 gate rows and their 8 up rows, interleaved, by 64 columns."""
    var w2_desc: TMADescriptor
    """The down weights as `(experts * hidden, inter)`, boxes of 128 x 64."""
    var x: Int64
    """The token rows, bf16 `[tokens, hidden]`."""
    var y: Int64
    """The output rows, bf16 `[tokens * top_k, hidden]`."""
    var counters: Int64
    var lines: Int64
    """Counter lines the workspace holds (header included)."""
    var binfo: Int64
    var row_token: Int64
    var row_slot: Int64
    var act: Int64
    """The SwiGLU rows, bf16 `[blocks * TN, inter]`."""
    var limit: Float32
    """The SwiGLU clamp: `gate <= limit`, `-limit <= up <= limit`."""

    comptime device_type: AnyType = Self

    def __init__(out self):
        self.w1_desc = TMADescriptor()
        self.w2_desc = TMADescriptor()
        self.x = 0
        self.y = 0
        self.counters = 0
        self.lines = 0
        self.binfo = 0
        self.row_token = 0
        self.row_slot = 0
        self.act = 0
        self.limit = LIMIT_DEFAULT

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @staticmethod
    def get_type_name() -> String:
        return "RoutedTpParams"


comptime ParamsPtr = Pointer[RoutedTpParams, ImmUnsafeUntrackedOrigin]


@always_inline
def _gptr[T: AnyType](addr: Int64) -> GPtr[T]:
    return GPtr[T](unsafe_from_address=Int(addr))


@fieldwise_init
struct Cursor(TrivialRegisterPassable):
    """A role's place in one side of a ring: the slot it waits on next and
    that slot's phase parity. A producer starts at parity 1, so its first
    wait on each slot passes."""

    var slot: Int32
    var phase: UInt32

    @always_inline
    def step[depth: Int](mut self):
        var slot = self.slot + 1
        if slot == Int32(depth):
            slot = 0
            self.phase ^= 1
        self.slot = slot


@fieldwise_init
struct Task(TrivialRegisterPassable):
    """A work item as a task slot holds it."""

    var valid: Int32
    var block: Int32
    var n: Int32
    """The tile within its leg."""
    var l2: Int32
    """1 for a down-leg tile."""
    var expert: Int32
    var rows: Int32
    """The block's valid rows."""

    @staticmethod
    @always_inline
    def read(slot: SPtr[Int32]) -> Self:
        return Self(
            slot.unsafe_offset(0)[],
            slot.unsafe_offset(1)[],
            slot.unsafe_offset(2)[],
            slot.unsafe_offset(3)[],
            slot.unsafe_offset(4)[],
            slot.unsafe_offset(5)[],
        )


@always_inline
def _line(p: ParamsPtr, line: Int) -> GPtr[UInt32]:
    return _gptr[UInt32](p[].counters + Int64(4 * LINE_WORDS * line))


@always_inline
def _header(p: ParamsPtr, word: Int) -> GPtr[UInt32]:
    return _gptr[UInt32](p[].counters + Int64(4 * word))


@always_inline
def _trap():
    llvm_intrinsic["llvm.trap", NoneType]()


@always_inline
def _count_add(p: ParamsPtr, block: Int32):
    """One L1 tile done: a release add to the block's word."""
    var line = Int(block) + 1
    if line >= Int(p[].lines):
        print("block", block, "past the workspace's counters")
        _trap()
    _ = Atomic[UInt32, scope="device"].fetch_add[ordering=.release](
        _line(p, line), UInt32(1)
    )


@always_inline
def _count_wait[target: Int](p: ParamsPtr, block: Int32):
    """Every lane spins with acquire at GPU scope until the block's L1 tiles
    have all counted."""
    var ptr = _line(p, Int(block) + 1)
    var v = Atomic[UInt32, scope="device"].load[ordering=.acquire](ptr)
    var polls = 0
    while v < UInt32(target):
        polls += 1
        if polls > COUNTER_CAP:
            print("block", block, "counter stuck at", v)
            _trap()
        v = Atomic[UInt32, scope="device"].load[ordering=.acquire](ptr)


struct RoutedTpExperts[
    tn: Int,
    lazy: Bool,
    hidden: Int,
    inter: Int,
]:
    """The expert kernel at `tn` token rows a block. `lazy` claims a CTA's
    next task only once its load warp has issued the current task's last
    weight tile."""

    comptime C = RoutedTpConfig[Self.tn, Self.hidden, Self.inter]
    comptime TN = Self.C.TN
    comptime Mma = MmaOpSM100_SS[
        DType.float32,
        DType.bfloat16,
        DType.bfloat16,
        (BM, Self.TN, BK),
        (BM, Self.TN, 16),
        accum_type=DType.float32,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
        b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
        transpose_b=True,
    ]
    """One K tile of 128 weight rows against `TN` token rows: four MMAs of
    16 elements."""

    # -- shared memory --------------------------------------------------------

    @staticmethod
    @always_inline
    def bar(smem: SPtr[UInt8], i: Int32) -> SPtr[SharedMemBarrier]:
        return (
            smem.unsafe_offset(Self.C.OFF_BARS)
            .unsafe_bitcast[SharedMemBarrier]()
            .unsafe_offset(Int(i))
        )

    @staticmethod
    @always_inline
    def task_slot(smem: SPtr[UInt8], slot: Int32) -> SPtr[Int32]:
        return smem.unsafe_offset(
            Self.C.OFF_TASK + 4 * Self.C.TASK_WORDS * Int(slot)
        ).unsafe_bitcast[Int32]()

    @staticmethod
    @always_inline
    def wtile(smem: SPtr[UInt8], j: Int, slot: Int32) -> SPtr[UInt8]:
        return smem.unsafe_offset(
            Self.C.OFF_W + (j * STAGES + Int(slot)) * Self.C.W_BYTES
        )

    @staticmethod
    @always_inline
    def ttile(smem: SPtr[UInt8], j: Int, slot: Int32) -> SPtr[UInt8]:
        return smem.unsafe_offset(
            Self.C.OFF_T + (j * STAGES + Int(slot)) * Self.C.T_BYTES
        )

    @staticmethod
    @always_inline
    def tmem_addr_slot(smem: SPtr[UInt8]) -> SPtr[UInt32]:
        return smem.unsafe_offset(Self.C.OFF_TMEM_ADDR).unsafe_bitcast[UInt32]()

    @staticmethod
    def init_bars(smem: SPtr[UInt8]):
        comptime C = Self.C
        comptime for s in range(C.TASKS):
            Self.bar(smem, Int32(C.TASK_FULL + s))[].init(
                Int32(C.TASK_FULL_COUNT)
            )
            Self.bar(smem, Int32(C.TASK_EMPTY + s))[].init(
                Int32(C.TASK_EMPTY_COUNT)
            )
        comptime for s in range(STAGES):
            Self.bar(smem, Int32(C.AB_FULL + s))[].init(Int32(C.AB_FULL_COUNT))
            Self.bar(smem, Int32(C.AB_EMPTY + s))[].init(Int32(1))
        comptime for s in range(2):
            Self.bar(smem, Int32(C.ACC_FULL + s))[].init(Int32(1))
            Self.bar(smem, Int32(C.ACC_EMPTY + s))[].init(Int32(C.EPI_THREADS))
        Self.bar(smem, Int32(C.TMEM_FREE))[].init(Int32(C.EPI_THREADS))
        Self.bar(smem, Int32(C.NEED_FULL))[].init(Int32(1))
        Self.bar(smem, Int32(C.NEED_EMPTY))[].init(Int32(1))

    # -- the task ring --------------------------------------------------------

    @staticmethod
    @always_inline
    def fetch(smem: SPtr[UInt8], mut cu: Cursor) -> Task:
        """Waits on the next task slot, reads it and frees it."""
        Self.bar(smem, Int32(Self.C.TASK_FULL) + cu.slot)[].wait(cu.phase)
        var t = Task.read(Self.task_slot(smem, cu.slot))
        _ = Self.bar(smem, Int32(Self.C.TASK_EMPTY) + cu.slot)[].arrive()
        cu.step[Self.C.TASKS]()
        return t

    @staticmethod
    @always_inline
    def drain[ring: Int, depth: Int](smem: SPtr[UInt8], mut cu: Cursor):
        """Waits until every slot of a ring this role fills is free again,
        so no arrival or copy lands after the CTA leaves."""
        comptime for _ in range(depth):
            Self.bar(smem, Int32(ring) + cu.slot)[].wait(cu.phase)
            cu.step[depth]()

    # -- sched ----------------------------------------------------------------

    @staticmethod
    @always_inline
    def publish(p: ParamsPtr, smem: SPtr[UInt8], slot: Int32, t: Int, nb: Int):
        """Lane 0 writes ticket `t`'s task to the slot, or the sentinel past
        the last: every block's L1 tiles, then every block's L2 tiles."""
        if lane_id() != 0:
            return
        comptime C = Self.C
        var dst = Self.task_slot(smem, slot)
        var n1 = nb * C.NL1
        if t >= nb * (C.NL1 + C.NL2):
            dst.unsafe_offset(0)[] = 0
            return
        var l2 = 0 if t < n1 else 1
        var q = divmod(t, C.NL1) if t < n1 else divmod(t - n1, C.NL2)
        var b = q[0]
        var n = q[1]
        var info = _gptr[Int32](p[].binfo).unsafe_offset(b)[]
        dst.unsafe_offset(0)[] = 1
        dst.unsafe_offset(1)[] = Int32(b)
        dst.unsafe_offset(2)[] = Int32(n)
        dst.unsafe_offset(3)[] = Int32(l2)
        dst.unsafe_offset(4)[] = info >> 16
        dst.unsafe_offset(5)[] = info & 0xFFFF

    @staticmethod
    def sched(p: ParamsPtr, smem: SPtr[UInt8], nb: Int):
        """The claim walk: CTA c takes ticket c, then each later ticket is
        the grid size plus the claim counter's next. Every L2 tile's inputs
        come from L1 tiles with lower tickets, which running CTAs hold, so
        the order cannot deadlock. The routing kernel zeroed the counter."""
        comptime C = Self.C
        var claim = _header(p, CLAIM_WORD)
        var first = True
        var empty = Cursor(0, 1)
        var full = Cursor(0, 0)
        var need = Cursor(0, 0)
        while True:
            Self.bar(smem, Int32(C.TASK_EMPTY) + empty.slot)[].wait(empty.phase)
            var g = block_idx.x
            if not first:
                comptime if Self.lazy:
                    Self.bar(smem, Int32(C.NEED_FULL))[].wait(need.phase)
                    if lane_id() == 0:
                        _ = Self.bar(smem, Int32(C.NEED_EMPTY))[].arrive()
                    need.step[1]()
                var ticket = UInt32(0)
                if lane_id() == 0:
                    ticket = Atomic[UInt32, scope="device"].fetch_add[
                        ordering=.relaxed
                    ](claim, 1)
                g = grid_dim.x + Int(warp.broadcast(ticket))
            Self.publish(p, smem, empty.slot, g, nb)
            _ = Self.bar(smem, Int32(C.TASK_FULL) + empty.slot)[].arrive()
            first = False
            empty.step[C.TASKS]()
            if Self.fetch(smem, full).valid == 0:
                break
        Self.drain[C.TASK_EMPTY, C.TASKS](smem, empty)

    # -- loads ----------------------------------------------------------------

    @staticmethod
    def load(p: ParamsPtr, smem: SPtr[UInt8]):
        """The weights: two 128 x 64 tiles a stage, each one TMA box. An L1
        stage is two K tiles of one 128-row tile of gate_up (gate and up
        rows `64n` to `64n + 63`); an L2 stage one K tile of two 128-row
        blocks of down."""
        comptime C = Self.C
        var tc = Cursor(0, 0)
        var cu = Cursor(0, 1)
        var need = Cursor(0, 1)
        var w1 = Pointer(to=p[].w1_desc).unsafe_bitcast[NoneType]()
        var w2 = Pointer(to=p[].w2_desc).unsafe_bitcast[NoneType]()
        var t = Self.fetch(smem, tc)
        while t.valid != 0:
            var e = Int(t.expert)
            var n = Int(t.n)
            var l2 = t.l2 != 0
            var kb = C.KB2 if l2 else C.KB1
            for k in range(kb):
                Self.bar(smem, Int32(C.AB_EMPTY) + cu.slot)[].wait(cu.phase)
                if elect_one_sync():
                    var full = Self.bar(smem, Int32(C.AB_FULL) + cu.slot)
                    full[].expect_bytes(Int32(C.TX_W))
                    if l2:
                        var r0 = e * Self.hidden + 2 * n * BM
                        cp_async_bulk_tensor_shared_cluster_global(
                            Self.wtile(smem, 0, cu.slot), w2, full, (k * BK, r0)
                        )
                        cp_async_bulk_tensor_shared_cluster_global(
                            Self.wtile(smem, 1, cu.slot),
                            w2,
                            full,
                            (k * BK, r0 + BM),
                        )
                    else:
                        cp_async_bulk_tensor_shared_cluster_global(
                            Self.wtile(smem, 0, cu.slot),
                            w1,
                            full,
                            (2 * k * BK, 0, 0, 8 * n, e),
                        )
                        cp_async_bulk_tensor_shared_cluster_global(
                            Self.wtile(smem, 1, cu.slot),
                            w1,
                            full,
                            ((2 * k + 1) * BK, 0, 0, 8 * n, e),
                        )
                cu.step[STAGES]()
            comptime if Self.lazy:
                Self.bar(smem, Int32(C.NEED_EMPTY))[].wait(need.phase)
                if lane_id() == 0:
                    _ = Self.bar(smem, Int32(C.NEED_FULL))[].arrive()
                need.step[1]()
            t = Self.fetch(smem, tc)
        Self.drain[C.AB_EMPTY, STAGES](smem, cu)
        comptime if Self.lazy:
            Self.bar(smem, Int32(C.NEED_EMPTY))[].wait(need.phase)

    @staticmethod
    @always_inline
    def copy_row(dst: SPtr[UInt8], src0: Int, r: Int):
        """One 128-byte row of 64 bf16 into row r of a 128-byte swizzled
        tile, as a TMA box lands it."""
        comptime for j in range(8):
            var src = Pointer[
                UInt32, ImmUnsafeUntrackedOrigin, address_space=.global
            ](unsafe_from_address=src0 + j * 16)
            async_copy[size=16, fill=UInt32(0)](
                src,
                dst.unsafe_offset(
                    r * 128 + ((j ^ (r % 8)) * 16)
                ).unsafe_bitcast[UInt32](),
                src_size=Int32(16),
            )

    @staticmethod
    def load_b(p: ParamsPtr, smem: SPtr[UInt8]):
        """The block's rows by `cp.async`, lane r row r: for an L1 tile the
        tokens' rows of x (K tiles 2k and 2k + 1 a stage), for an L2 tile
        its act rows (K tile k), once the block's counter shows every L1
        tile. Rows past the block's valid rows are left as they are: each
        reaches only its own output column, which no one stores."""
        comptime C = Self.C
        var tc = Cursor(0, 0)
        var cu = Cursor(0, 1)
        var r = Int(lane_id())
        var x = Int(p[].x)
        var act = Int(p[].act)
        var row_token = _gptr[Int32](p[].row_token)
        var t = Self.fetch(smem, tc)
        while t.valid != 0:
            var l2 = t.l2 != 0
            if l2:
                _count_wait[C.NL1](p, t.block)
            var ok = r < Int(t.rows)
            var brow = Int(t.block) * Self.TN + r
            var tok = 0
            if ok and not l2:
                tok = max(Int(row_token.unsafe_offset(brow)[]), 0)
            var kb = C.KB2 if l2 else C.KB1
            for k in range(kb):
                Self.bar(smem, Int32(C.AB_EMPTY) + cu.slot)[].wait(cu.phase)
                # the MMA read the slot through the async proxy
                fence_async_view_proxy()
                if ok:
                    if l2:
                        Self.copy_row(
                            Self.ttile(smem, 0, cu.slot),
                            act + (brow * Self.inter + k * BK) * 2,
                            r,
                        )
                    else:
                        var src = x + (tok * Self.hidden + 2 * k * BK) * 2
                        Self.copy_row(Self.ttile(smem, 0, cu.slot), src, r)
                        Self.copy_row(
                            Self.ttile(smem, 1, cu.slot), src + BK * 2, r
                        )
                var full = Self.bar(smem, Int32(C.AB_FULL) + cu.slot)
                async_copy_arrive(full.unsafe_bitcast[Int64]())
                _ = full[].arrive()
                cu.step[STAGES]()
            t = Self.fetch(smem, tc)
        Self.drain[C.AB_EMPTY, STAGES](smem, cu)

    # -- mma ------------------------------------------------------------------

    @staticmethod
    def mma(p: ParamsPtr, smem: SPtr[UInt8]):
        """Owns TMEM. A task accumulates into one of two TMEM stages; its
        last stage's commit hands the stage to the epilogue. An L1 stage is
        two K tiles of one row block into columns [0, TN); an L2 stage its
        two row blocks at one K tile into [0, TN) and [TN, 2TN)."""
        comptime C = Self.C
        comptime SW = TensorMapSwizzle.SWIZZLE_128B
        var addr_slot = Self.tmem_addr_slot(smem)
        tcgen05_alloc[1](addr_slot, UInt32(C.TMEM_COLS))
        syncwarp()
        var tmem = addr_slot[]
        named_barrier_arrive[Int32(C.EPI_THREADS + WARP_SIZE)](
            Int32(NAMED_TMEM_PTR)
        )
        var tc = Cursor(0, 0)
        var ab = Cursor(0, 0)
        var acc = Cursor(0, 1)
        var t = Self.fetch(smem, tc)
        while t.valid != 0:
            Self.bar(smem, Int32(C.ACC_EMPTY) + acc.slot)[].wait(acc.phase)
            tcgen05_fence_after()
            var d = tmem + UInt32(Int(acc.slot) * C.ACC_COLS)
            var l2 = t.l2 != 0
            var kb = C.KB2 if l2 else C.KB1
            for k in range(kb):
                Self.bar(smem, Int32(C.AB_FULL) + ab.slot)[].wait(ab.phase)
                # the token rows are generic-proxy writes
                fence_async_view_proxy()
                tcgen05_fence_after()
                if elect_one_sync():
                    var w0 = _create_mma_desc_k_major[DType.bfloat16, SW](
                        Self.wtile(smem, 0, ab.slot).unsafe_bitcast[BFloat16]()
                    )
                    var w1 = _create_mma_desc_k_major[DType.bfloat16, SW](
                        Self.wtile(smem, 1, ab.slot).unsafe_bitcast[BFloat16]()
                    )
                    var t0 = _create_mma_desc_k_major[DType.bfloat16, SW](
                        Self.ttile(smem, 0, ab.slot).unsafe_bitcast[BFloat16]()
                    )
                    if l2:
                        Self.Mma().mma_from_desc(w0, t0, d, k == 0)
                        Self.Mma().mma_from_desc(
                            w1, t0, d + UInt32(Self.TN), k == 0
                        )
                    else:
                        var t1 = _create_mma_desc_k_major[DType.bfloat16, SW](
                            Self.ttile(smem, 1, ab.slot).unsafe_bitcast[
                                BFloat16
                            ]()
                        )
                        Self.Mma().mma_from_desc(w0, t0, d, k == 0)
                        Self.Mma().mma_from_desc(w1, t1, d, False)
                    mma_arrive[1](Self.bar(smem, Int32(C.AB_EMPTY) + ab.slot))
                ab.step[STAGES]()
            if elect_one_sync():
                mma_arrive[1](Self.bar(smem, Int32(C.ACC_FULL) + acc.slot))
            acc.step[2]()
            t = Self.fetch(smem, tc)
        tcgen05_release_allocation_lock[1]()
        Self.bar(smem, Int32(C.TMEM_FREE))[].wait(0)
        tcgen05_fence_after()
        tcgen05_dealloc[1](tmem, UInt32(C.TMEM_COLS))

    # -- epilogue -------------------------------------------------------------

    @staticmethod
    @always_inline
    def epi_l1[n: Int, //](p: ParamsPtr, acc: Array[Float32, n], t: Task):
        """The clamped SwiGLU in the bf16 chain: gate_up to bf16, then
        `silu(gate)`, then `silu(gate) * up`. Thread r holds weight row r,
        a gate row when r % 16 < 8, whose up row is 8 lanes over; each gate
        thread stores act column `64n + 8 * (r // 16) + r % 8` of the
        block's valid rows."""
        var row = Int(thread_idx.x)
        var gate_lane = (row % 16) < 8
        var col = 64 * Int(t.n) + 8 * (row // 16) + row % 8
        var act = _gptr[BFloat16](p[].act)
        var base = Int(t.block) * Self.TN
        var limit = p[].limit
        comptime for k in range(Self.TN):
            var h = acc[k].cast[DType.bfloat16]().cast[DType.float32]()
            var other = warp.shuffle_xor(h, UInt32(8))
            var g = min(h, limit)
            var u = max(min(other, limit), -limit)
            # `recip`, not a division: an IEEE divide takes a slow path when
            # exp(-g) overflows, as it does on a padded row's stale values.
            var sg = (
                (g * recip(1.0 + exp(-g)))
                .cast[DType.bfloat16]()
                .cast[DType.float32]()
            )
            if gate_lane and k < Int(t.rows):
                act.unsafe_offset((base + k) * Self.inter + col)[] = (
                    sg * u
                ).cast[DType.bfloat16]()

    @staticmethod
    @always_inline
    def epi_l2[
        n: Int, //
    ](p: ParamsPtr, lo: Array[Float32, n], hi: Array[Float32, n], t: Task,):
        """The two row blocks as bf16: thread r holds output columns
        `256n + r` and `256n + 128 + r` of every token row, each stored to
        its row's slot."""
        var row = Int(thread_idx.x)
        var lane = Int(lane_id())
        var y = _gptr[BFloat16](p[].y)
        var col = 256 * Int(t.n) + row
        var slot = Int32(0)
        if lane < Int(t.rows):
            slot = _gptr[Int32](p[].row_slot).unsafe_offset(
                Int(t.block) * Self.TN + lane
            )[]
        comptime for k in range(Self.TN):
            var s = Int(warp.shuffle_idx(slot, UInt32(k)))
            if k < Int(t.rows):
                y.unsafe_offset(s * Self.hidden + col)[] = lo[k].cast[
                    DType.bfloat16
                ]()
                y.unsafe_offset(s * Self.hidden + col + BM)[] = hi[k].cast[
                    DType.bfloat16
                ]()

    @staticmethod
    def epi(p: ParamsPtr, smem: SPtr[UInt8]):
        comptime C = Self.C
        comptime ld = tcgen05_ld[
            datapaths=32,
            bits=32,
            repeat=Self.TN,
            dtype=DType.float32,
            pack=False,
        ]
        named_barrier[Int32(C.EPI_THREADS + WARP_SIZE)](Int32(NAMED_TMEM_PTR))
        var tmem = Self.tmem_addr_slot(smem)[]
        var tc = Cursor(0, 0)
        var acc = Cursor(0, 0)
        var t = Self.fetch(smem, tc)
        while t.valid != 0:
            Self.bar(smem, Int32(C.ACC_FULL) + acc.slot)[].wait(acc.phase)
            tcgen05_fence_after()
            var base = tmem + UInt32(Int(acc.slot) * C.ACC_COLS)
            var lo = ld(base)
            var hi = lo.copy()
            if t.l2 != 0:
                hi = ld(base + UInt32(Self.TN))
            tcgen05_load_wait()
            tcgen05_fence_before()
            _ = Self.bar(smem, Int32(C.ACC_EMPTY) + acc.slot)[].arrive()
            acc.step[2]()
            if t.l2 == 0:
                Self.epi_l1(p, lo, t)
                named_barrier[Int32(C.EPI_THREADS)](Int32(NAMED_GROUP))
                if thread_idx.x == 0:
                    _count_add(p, t.block)
            else:
                Self.epi_l2(p, lo, hi, t)
            t = Self.fetch(smem, tc)
        tcgen05_fence_before()
        _ = Self.bar(smem, Int32(C.TMEM_FREE))[].arrive()

    # -- entry ----------------------------------------------------------------

    @staticmethod
    @__llvm_arg_metadata(params, `nvvm.grid_constant`)
    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(8 * WARP_SIZE)
        )
    )
    @__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))
    def kernel(params: RoutedTpParams):
        comptime C = Self.C
        C.check()
        var smem = external_memory[
            UInt8, address_space=AddressSpace.shared, alignment=1024
        ]()
        var p = Pointer(to=params).unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        var tid = thread_idx.x
        if tid == 0:
            prefetch_tma_descriptor(
                Pointer(to=p[].w1_desc).unsafe_bitcast[NoneType]()
            )
            prefetch_tma_descriptor(
                Pointer(to=p[].w2_desc).unsafe_bitcast[NoneType]()
            )
            Self.init_bars(smem)
            fence_mbarrier_init()
        # before anything reads memory the grid before may have written
        wait_on_dependent_grids()
        var nb = Int(
            Atomic[UInt32, scope="device"].load[ordering=.relaxed](
                _header(p, NBLOCKS_WORD)
            )
        )
        barrier()
        var w = tid // WARP_SIZE
        if w < C.SCHED:
            Self.epi(p, smem)
        elif w == C.SCHED:
            Self.sched(p, smem, nb)
        elif w == C.LOAD:
            Self.load(p, smem)
        elif w == C.MMA:
            Self.mma(p, smem)
        else:
            Self.load_b(p, smem)


# ===----------------------------------------------------------------------=== #
# Host entry points
# ===----------------------------------------------------------------------=== #


def _bf16_buf(
    ctx: DeviceContext, addr: Int, n: Int
) raises -> DeviceBuffer[DType.bfloat16]:
    return DeviceBuffer[DType.bfloat16](
        ctx,
        Pointer[BFloat16, MutUnsafeUntrackedOrigin](unsafe_from_address=addr),
        n,
        owning=False,
    )


def _gate_up_desc[
    num_experts: Int, hidden: Int, inter: Int
](ctx: DeviceContext, addr: Int) raises -> TMADescriptor:
    """gate_up `[experts, 2 * inter, hidden]` viewed as `(experts, inter / 8,
    2, 8, hidden)`, gate before up in the third dimension. A box of `(1, 8,
    2, 8, 64)` lands rows in the order (group, gate or up, row), so tile row
    `16g + j` is gate row `8g + j` and row `16g + 8 + j` its up row, as a
    128-row box of an interleaved tensor would with the same swizzle."""
    return create_tma_descriptor[
        DType.bfloat16, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B
    ](
        _bf16_buf(ctx, addr, num_experts * 2 * inter * hidden),
        (num_experts, inter // 8, 2, 8, hidden),
        (2 * inter * hidden, 8 * hidden, inter * hidden, hidden, 1),
        (1, BM // 16, 2, 8, BK),
    )


def _down_desc[
    num_experts: Int, hidden: Int, inter: Int
](ctx: DeviceContext, addr: Int) raises -> TMADescriptor:
    """down `[experts, hidden, inter]` as `(experts * hidden, inter)`, boxes
    of 128 x 64."""
    return create_tma_descriptor[
        DType.bfloat16, swizzle_mode=TensorMapSwizzle.SWIZZLE_128B
    ](
        _bf16_buf(ctx, addr, num_experts * hidden * inter),
        (num_experts * hidden, inter),
        (inter, 1),
        (BM, BK),
    )


def routed_experts_tp_launch[
    tn: Int,
    lazy: Bool,
    num_experts: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
](
    ctx: DeviceContext,
    y: Int,
    x: Int,
    topk_ids: Int,
    tokens: Int,
    w_gate_up: Int,
    w_down: Int,
    workspace: Int,
    max_tokens: Int,
    limit: Float32,
) raises:
    """Enqueues one call at a fixed block size: the routing kernel, then the
    expert kernel. Addresses are device pointers; the weights are in the
    checkpoint layout."""
    comptime WS = RoutedTpWorkspace[num_experts, top_k, inter]
    comptime K = RoutedTpExperts[tn, lazy, hidden, inter]
    comptime C = K.C
    if tokens > max_tokens or tokens * top_k > MAX_SLOTS:
        raise Error(
            "routed_experts_tp: ",
            tokens,
            " tokens exceed the workspace's ",
            max_tokens,
            " or the routing kernel's ",
            MAX_SLOTS // top_k,
        )
    var blocks = max_blocks(tokens, tn, num_experts, top_k)
    if blocks > WS.blocks_cap(max_tokens) or tn * blocks > WS.rows_cap(
        max_tokens
    ):
        raise Error(
            "routed_experts_tp: ",
            tokens,
            " tokens in blocks of ",
            tn,
            " overflow a workspace sized by `auto_tn` for ",
            max_tokens,
        )
    comptime route = _routing_blocks[num_experts, top_k, tn]
    var rsmem = routing_blocks_smem(num_experts)
    ctx.enqueue_function[route](
        RoutingArgs(
            Pointer[Int32, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=topk_ids
            ),
            GPtr[UInt32](unsafe_from_address=workspace),
            GPtr[Int32](
                unsafe_from_address=workspace + WS.binfo_offset(max_tokens)
            ),
            GPtr[Int32](
                unsafe_from_address=workspace + WS.row_token_offset(max_tokens)
            ),
            GPtr[Int32](
                unsafe_from_address=workspace + WS.row_slot_offset(max_tokens)
            ),
            Int64(tokens),
        ),
        grid_dim=1,
        block_dim=MAX_SLOTS,
        shared_mem_bytes=rsmem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(rsmem)
        ),
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
    var p = RoutedTpParams()
    p.w1_desc = _gate_up_desc[num_experts, hidden, inter](ctx, w_gate_up)
    p.w2_desc = _down_desc[num_experts, hidden, inter](ctx, w_down)
    p.x = Int64(x)
    p.y = Int64(y)
    p.counters = Int64(workspace)
    p.lines = Int64(WS.counter_lines(max_tokens))
    p.binfo = Int64(workspace + WS.binfo_offset(max_tokens))
    p.row_token = Int64(workspace + WS.row_token_offset(max_tokens))
    p.row_slot = Int64(workspace + WS.row_slot_offset(max_tokens))
    p.act = Int64(workspace + WS.act_offset(max_tokens))
    p.limit = limit
    comptime kern = K.kernel
    ctx.enqueue_function[kern](
        p,
        grid_dim=(ctx.default_device_info.sm_count, 1, 1),
        block_dim=C.THREADS,
        shared_mem_bytes=C.SMEM,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(C.SMEM)
        ),
        attributes=pdl_launch_attributes(PDLLevel.OVERLAP_AT_END),
    )


def routed_experts_tp[
    num_experts: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
](
    ctx: DeviceContext,
    y: Int,
    x: Int,
    topk_ids: Int,
    tokens: Int,
    w_gate_up: Int,
    w_down: Int,
    workspace: Int,
    max_tokens: Int,
    limit: Float32 = LIMIT_DEFAULT,
) raises:
    """Runs the routed experts of `tokens` tokens on one TP rank.

    Picks the block size from the token count (`auto_tn`) and claims lazily
    at 16 tokens or fewer. A decode-only kernel: it raises when `tokens`
    exceeds `max_tokens` or `tokens * top_k` exceeds 1024, so a caller
    dispatches larger steps to another path by shape.

    Args:
        ctx: The device context.
        y: Output rows, bf16 `[tokens * top_k, hidden]`, in slot order.
        x: Token rows, bf16 `[tokens, hidden]`.
        topk_ids: Expert ids, int32 `[tokens, top_k]`. A slot whose id is
            outside `[0, num_experts)` is dropped and its row not written.
        tokens: The token count.
        w_gate_up: The gate_up weights in the checkpoint layout, bf16
            `[experts, 2 * inter, hidden]`, gate rows then up rows.
        w_down: The down weights, bf16 `[experts, hidden, inter]`.
        workspace: Scratch of `RoutedTpWorkspace.bytes(max_tokens)` bytes.
            It needs no initial value and keeps nothing between calls; calls
            that may run at once need their own.
        max_tokens: The token count the workspace was sized for.
        limit: The SwiGLU clamp.
    """
    if tokens == 0:
        return
    var tn = auto_tn(tokens)
    if tn == 8:
        routed_experts_tp_launch[8, True, num_experts, top_k, hidden, inter](
            ctx,
            y,
            x,
            topk_ids,
            tokens,
            w_gate_up,
            w_down,
            workspace,
            max_tokens,
            limit,
        )
    elif tn == 16:
        routed_experts_tp_launch[16, True, num_experts, top_k, hidden, inter](
            ctx,
            y,
            x,
            topk_ids,
            tokens,
            w_gate_up,
            w_down,
            workspace,
            max_tokens,
            limit,
        )
    else:
        routed_experts_tp_launch[32, False, num_experts, top_k, hidden, inter](
            ctx,
            y,
            x,
            topk_ids,
            tokens,
            w_gate_up,
            w_down,
            workspace,
            max_tokens,
            limit,
        )
