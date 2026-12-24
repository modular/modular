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
"""Work-unit scheduler of the dragonfly fused MoE FFN kernel.

A unit is `(expert, row tile)`: `MC` consecutive rows of one expert. The
whole FFN for those rows runs inside the unit, so an expert's weights are
read once per unit and nothing is split across units.

With `NUM_SPLIT > 1` a unit is `(expert, row tile, moe_dim slice)` instead,
the `NUM_SPLIT` slices of one row tile adjacent and each costing an equal
share of the fixed part below. The slice index rides on the row-tile
counter (`last_slice`), so `NUM_SPLIT == 1` adds no state and no
arithmetic.

Units are dealt to cores by running cost, not by index: walking the table in
order, each unit goes to the core with the least cost so far (the lowest core
on a tie), a unit costing its row extent plus a fixed part for its weight
traffic. Expert populations are heavy-tailed, so `mc_curr` spans a wide range
across units and dealing by index balances unit count alone.

The greedy is pure integer arithmetic over the VTCM-staged table, so every
thread of every core reproduces the same assignment with no barrier.

The scheduler is a value type: a copy advanced once is a lookahead that
returns the tile the original will return next.
"""

from std.math import ceildiv

from ..utils import DRAGONFLY_NUM_CORES

comptime ARM_HMX: Int = 0


@inline(.always)
def _round32(x: Int) -> Int:
    return (x + 31) // 32 * 32


@fieldwise_init
struct FFNWorkInfo(TrivialRegisterPassable):
    """One work unit of `FFNScheduler`.

    `a_row_start`/`m_count` are the unit's global rows in A and C, `mc_curr`
    is `m_count` rounded up to the HMX row granularity (the row extent the
    kernel computes, of which only `m_count` rows are real).
    """

    var expert_id: Int
    var a_row_start: Int
    var m_count: Int
    var mc_curr: Int
    var is_valid_tile: Bool
    var terminate: Bool

    @inline(.always)
    def __init__(out self):
        self.expert_id = -1
        self.a_row_start = 0
        self.m_count = 0
        self.mc_curr = 0
        self.is_valid_tile = False
        self.terminate = False

    @inline(.always)
    def is_valid(self) -> Bool:
        return self.is_valid_tile

    @inline(.always)
    def is_done(self) -> Bool:
        return self.terminate


struct FFNScheduler[
    arm: Int = ARM_HMX,
    UNIT_ROWS: Int = 128,
    NUM_SPLIT: Int = 1,
](Copyable, Movable):
    """Device-side unit scheduler over `(expert, row tile)`.

    `mc` is a runtime `Int` field, not a comptime struct parameter: one
    compiled kernel body serves every tile shape a selector produces.

    Expert slot `e` owns `ceildiv(M_e, mc) * NUM_SPLIT` consecutive units
    (zero for an inactive slot). Each is dealt, as a whole, to the least-loaded core; the
    forward scan over `expert_start_indices` never rewinds and each unit is
    costed once, so the scan work per launch is O(units x cores).

    Args:
        mc: Row tile (multiple of 32).

    Parameters:
        arm: Must be `ARM_HMX` (the only arm this scheduler serves).
        UNIT_ROWS: Fixed per-unit cost in row-equivalents, standing for the
            weight DMA and conversion a unit pays regardless of its rows.
        NUM_SPLIT: `moe_dim` slices per expert.
    """

    comptime MAX_GROUPS: Int = DRAGONFLY_NUM_CORES

    var mc: Int
    var expert_start_indices: Pointer[UInt32, MutUnsafeUntrackedOrigin]
    var expert_ids: Pointer[Int32, MutUnsafeUntrackedOrigin]
    var num_active_experts: Int
    var current_group_idx: Int32
    var current_local: Int32
    var group_rows: Array[Int32, Self.MAX_GROUPS]

    def __init__(
        out self,
        expert_start_indices: Pointer[UInt8, MutUnsafeAnyOrigin],
        expert_ids: Pointer[UInt8, MutUnsafeAnyOrigin],
        num_active_experts: Int,
        mc: Int,
    ):
        comptime assert Self.arm == ARM_HMX, "FFNScheduler: unknown arm"
        debug_assert(mc > 0, "FFNScheduler: mc must be positive")
        self.mc = mc
        self.expert_start_indices = Pointer[UInt32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(expert_start_indices)
        )
        self.expert_ids = Pointer[Int32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(expert_ids)
        )
        self.num_active_experts = num_active_experts
        self.current_group_idx = 0
        self.current_local = 0
        self.group_rows = Array[Int32, Self.MAX_GROUPS](fill=Int32(0))

    @inline(.always)
    def m_of(self, e: Int) -> Int:
        """Real (unrounded) row count of slot `e`."""
        return Int(
            self.expert_start_indices.unsafe_offset(e + 1)[]
            - self.expert_start_indices.unsafe_offset(e)[]
        )

    @inline(.always)
    def tiles_of(self, e: Int) -> Int:
        var M_e = self.m_of(e)
        if M_e <= 0 or Int(self.expert_ids.unsafe_offset(e)[]) < 0:
            return 0
        return ceildiv(M_e, self.mc)

    @inline(.always)
    def last_slice(self) -> Int:
        """The `moe_dim` slice of the unit `fetch_next_valid` last returned:
        the row-tile counter has just stepped past it."""
        return (Int(self.current_local) - 1) % Self.NUM_SPLIT

    @inline(.always)
    def fetch_next_valid(
        mut self, core_idx: Int, num_cores: Int
    ) -> FFNWorkInfo:
        """`fetch_next_work` repeated past defensive-skip units: returns the
        terminate signal or a valid unit. Every thread of a core calls this
        identically, so it needs no barrier."""
        while True:
            var w = self.fetch_next_work(core_idx, num_cores)
            if w.is_done() or w.is_valid():
                return w

    @inline(.always)
    def fetch_next_work(mut self, core_idx: Int, num_cores: Int) -> FFNWorkInfo:
        """Returns the next unit for `core_idx`; check `is_done()` first, then
        `is_valid()`."""
        debug_assert(
            num_cores <= Self.MAX_GROUPS,
            "FFNScheduler: more cores than the row counter holds",
        )

        var e: Int
        var m_idx: Int
        var M_e: Int
        var m_count: Int
        while True:
            if Int(self.current_group_idx) >= self.num_active_experts:
                var done = FFNWorkInfo()
                done.terminate = True
                return done
            e = Int(self.current_group_idx)
            m_idx = Int(self.current_local)
            if m_idx >= self.tiles_of(e) * Self.NUM_SPLIT:
                self.current_group_idx += 1
                self.current_local = 0
                continue
            self.current_local += 1
            M_e = self.m_of(e)
            m_count = min(self.mc, M_e - m_idx // Self.NUM_SPLIT * self.mc)
            # Least-loaded core takes the unit, lowest index on a tie; the
            # cost is the row extent the kernel will compute plus the unit's
            # fixed part.
            var g = 0
            for c in range(1, num_cores):
                if self.group_rows[c] < self.group_rows[g]:
                    g = c
            self.group_rows[g] += Int32(
                _round32(m_count) + Self.UNIT_ROWS // Self.NUM_SPLIT
            )
            if g == core_idx:
                break

        var row_base = Int(self.expert_start_indices.unsafe_offset(e)[])
        var expert_id = Int(self.expert_ids.unsafe_offset(e)[])

        var w = FFNWorkInfo()
        w.expert_id = expert_id
        w.a_row_start = row_base + m_idx // Self.NUM_SPLIT * self.mc
        # `tiles_of` already excludes empty and negative-id slots; this only
        # fires on a malformed table.
        if m_count <= 0 or expert_id < 0:
            return w
        w.m_count = m_count
        w.mc_curr = _round32(m_count)
        w.is_valid_tile = True
        return w
