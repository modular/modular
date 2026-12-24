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
"""QAIC Grouped Matmul Ragged tile scheduler.

Work is distributed stride-cyclically across NSP cores: NSP `c` owns tiles
`{c, c+num_cores, c+2*num_cores, ...}`. Each tile covers `SCHED_MC`
consecutive token rows for one expert (full N dimension, no N-slicing).

The scheduler is a value-type struct (`TrivialRegisterPassable`) — each
NSP holds a private stack-allocated instance and never shares state with
other NSPs. The persistent kernel loop calls `fetch_next_work()` until
`WorkInfo.is_done()` returns True.
"""

from std.math import ceildiv


# ===----------------------------------------------------------------------=== #
# WorkInfo
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct WorkInfo(TrivialRegisterPassable):
    """A single scheduling tile returned by `QAICGroupedMatmulRaggedScheduler`.

    Carries the starting row in A/C (`a_row_start`), the number of rows
    to compute (`m_count`), and the expert weight index (`expert_id`).

    The persistent kernel loop should check `is_done()` first (terminate
    signal), then `is_valid()` (skip padding tiles at expert boundaries).
    """

    var a_row_start: Int
    var m_count: Int
    var expert_id: Int
    var is_valid_tile: Bool
    var terminate: Bool

    @inline(.always)
    def __init__(out self):
        self.a_row_start = 0
        self.m_count = 0
        self.expert_id = -1
        self.is_valid_tile = False
        self.terminate = False

    @inline(.always)
    def is_valid(self) -> Bool:
        return self.is_valid_tile

    @inline(.always)
    def is_done(self) -> Bool:
        return self.terminate


# ===----------------------------------------------------------------------=== #
# QAICGroupedMatmulRaggedScheduler
# ===----------------------------------------------------------------------=== #


struct QAICGroupedMatmulRaggedScheduler[sched_mc: Int](TrivialRegisterPassable):
    """Device-side tile scheduler for the QAIC Grouped Matmul persistent kernel.

    Each NSP allocates one instance on its stack at kernel entry. The
    persistent loop calls `fetch_next_work(core_idx, num_cores)` on each
    iteration. `current_iter` starts at -1 and is incremented before
    computing the linear tile index.

    Tile index formula: `t = iter * num_cores + core_idx`.

    The scheduler scans `expert_start_indices` forward from
    `current_group_idx`, never rewinding. Because tile indices increase
    monotonically between consecutive calls, `current_group_idx` never
    decreases, so the total forward scan work across all calls is O(E)
    where E is the number of active experts.

    Parameters:
        sched_mc: M-tile granularity in rows. Should be a power of 2 and a
            multiple of 32 (HMX_M). Typical values: 128–512.
    """

    var expert_start_indices: Pointer[UInt32, MutUnsafeUntrackedOrigin]
    var expert_ids: Pointer[Int32, MutUnsafeUntrackedOrigin]
    var num_active_experts: Int
    # Mutable per-NSP scheduling state.
    var current_iter: Int32
    var current_group_idx: Int32
    var current_cumulative_tiles: Int32

    def __init__(
        out self,
        expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
        expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
        num_active_experts: Int,
    ):
        self.expert_start_indices = Pointer[UInt32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(expert_start_indices)
        )
        self.expert_ids = Pointer[Int32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(expert_ids)
        )
        self.num_active_experts = num_active_experts
        self.current_iter = -1
        self.current_group_idx = 0
        self.current_cumulative_tiles = 0

    @inline(.always)
    def fetch_next_work(mut self, core_idx: Int, num_cores: Int) -> WorkInfo:
        """Returns the next scheduling tile for `core_idx`.

        Args:
            core_idx: Physical NSP index in `[0, num_cores)`.
            num_cores: Total number of concurrently launched NSPs.

        Returns:
            A `WorkInfo` describing the M-row range, expert index, and
            tile state. Always call `is_done()` before `is_valid()`.
        """
        self.current_iter += 1
        var tile_idx = Int(self.current_iter) * num_cores + core_idx

        # Scan expert_start_indices forward to locate the expert that owns
        # tile_idx. Advance current_group_idx while tile_idx falls at or
        # past the end of the current expert's tile range.
        while True:
            if Int(self.current_group_idx) >= self.num_active_experts:
                return WorkInfo(0, 0, -1, False, True)

            var e = Int(self.current_group_idx)
            var M_e = Int(
                self.expert_start_indices.unsafe_offset(e + 1)[]
                - self.expert_start_indices.unsafe_offset(e)[]
            )
            var num_m_tiles_e = ceildiv(M_e, Self.sched_mc)
            var next_cumsum = Int(self.current_cumulative_tiles) + num_m_tiles_e

            if tile_idx < next_cumsum:
                break

            self.current_group_idx += 1
            self.current_cumulative_tiles = Int32(next_cumsum)

        var e = Int(self.current_group_idx)
        var local_tile = tile_idx - Int(self.current_cumulative_tiles)
        var row_base = Int(self.expert_start_indices.unsafe_offset(e)[])
        var M_e = Int(
            self.expert_start_indices.unsafe_offset(e + 1)[]
            - self.expert_start_indices.unsafe_offset(e)[]
        )
        var a_row_start = row_base + local_tile * Self.sched_mc
        var m_count = min(Self.sched_mc, M_e - local_tile * Self.sched_mc)
        var expert_id = Int(self.expert_ids.unsafe_offset(e)[])

        if m_count <= 0 or expert_id < 0:
            return WorkInfo(a_row_start, 0, expert_id, False, False)

        return WorkInfo(a_row_start, m_count, expert_id, True, False)
