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
"""Host-side unit tests for `QAICGroupedMatmulRaggedScheduler`.

These tests exercise the tile scheduler entirely on the x86 host — no
`DeviceContext` is created. All scheduling state is operated directly via
`fetch_next_work()` calls in a loop simulating each NSP core independently.

## Array conventions (matching the op signature)

`M_per_expert` and `expert_id_list` are sized to the TOTAL expert count for
the model (e.g., 128 for Gemma4), not the number of active experts. Only the
active slots carry real values; inactive slots are marked with `expert_id = -1`
and `M_per_expert = 0`. The scheduler's `num_active_experts` is always
`len(M_per_expert)`.

Example — Gemma4 with 128 total experts, 8 active:
  * `len(M_per_expert)` = 128; 8 entries > 0, 120 entries == 0.
  * `len(expert_id_list)` = 128; 8 entries in [0, 127], 120 entries == -1.

## Test structure

`run_scheduler_coverage_check` is the main harness: it runs one independent
scheduler per simulated core until `is_done()`, accumulates row-hit counts,
and asserts every active token row is covered exactly once.

`run_gemma4_routing_test` is a convenience wrapper that builds a full
128-element array pair from compact active-expert specs, then calls the
main harness.

Coverage dimensions:
  - Active expert positions: beginning, end, spread, alternating.
  - Token distribution: uniform, ragged, skewed (hot expert).
  - Tile granularity: SCHED_MC = 32, 64, 128.
  - Core counts: 1, 2, 4, 16.
  - Regime: decode (M_e=1), short/long prefill.
"""

from std.math import ceildiv
from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.grouped_matmul_ragged.tile_scheduler import (
    QAICGroupedMatmulRaggedScheduler,
    WorkInfo,
)


# ===----------------------------------------------------------------------=== #
# Main coverage harness
# ===----------------------------------------------------------------------=== #


def run_scheduler_coverage_check[
    sched_mc: Int
](M_per_expert: List[Int], expert_id_list: List[Int], num_cores: Int,) raises:
    """Simulate `num_cores` NSPs and assert complete, non-overlapping coverage.

    `M_per_expert` and `expert_id_list` must have the same length (= total
    expert count). Inactive entries must satisfy `M_per_expert[i] == 0` and
    `expert_id_list[i] == -1`.

    The harness:
      1. Builds `expert_start_indices` (UInt32) and `expert_ids` (Int32).
      2. Runs one independent scheduler per simulated core until `is_done()`.
      3. Asserts every active token row is covered exactly once.
      4. Asserts the `expert_id` in each valid tile matches the routing table.
    """
    var num_total_experts = len(M_per_expert)
    var total_active_tokens = 0
    for m in M_per_expert:
        total_active_tokens += m

    var starts = List(length=num_total_experts + 1, fill=UInt32(0))
    var eids = List(length=num_total_experts, fill=Int32(0))
    for i in range(num_total_experts):
        starts[i + 1] = starts[i] + UInt32(M_per_expert[i])
        eids[i] = Int32(expert_id_list[i])

    # Row hit counter indexed by row in [0, total_active_tokens).
    var hit_count = List(length=total_active_tokens + 1, fill=0)

    for core_idx in range(num_cores):
        var scheduler = QAICGroupedMatmulRaggedScheduler[sched_mc](
            starts.unsafe_ptr(),
            eids.unsafe_ptr(),
            num_total_experts,
        )
        while True:
            var work = scheduler.fetch_next_work(core_idx, num_cores)
            if work.is_done():
                break
            if not work.is_valid():
                continue

            var a_row_start = work.a_row_start
            var m_count = work.m_count

            # Verify expert_id matches the routing table for this row range.
            var expected_eid = -1
            for i in range(num_total_experts):
                if a_row_start >= Int(starts[i]) and a_row_start < Int(
                    starts[i + 1]
                ):
                    expected_eid = Int(eids[i])
                    break
            assert_true(
                expected_eid >= 0, "valid tile outside all expert ranges"
            )
            assert_equal(work.expert_id, expected_eid)

            for r in range(m_count):
                var row = a_row_start + r
                assert_true(row < total_active_tokens, "tile row out of bounds")
                hit_count[row] += 1
    # `scheduler` holds untracked pointers into `starts` and `eids`.
    _ = starts^
    _ = eids^

    for r in range(total_active_tokens):
        assert_equal(hit_count[r], 1)


# ===----------------------------------------------------------------------=== #
# Gemma4 convenience helper
# ===----------------------------------------------------------------------=== #


def run_gemma4_routing_test[
    sched_mc: Int
](
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    num_cores: Int,
) raises:
    """Build full 128-element routing arrays and run coverage check.

    Active experts are placed at the given `active_positions`; the remaining
    120 slots are filled with `M = 0` and `expert_id = -1`.
    """
    var m_per_expert = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(128):
        m_per_expert.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_expert[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]
    run_scheduler_coverage_check[sched_mc](
        m_per_expert, expert_id_list, num_cores
    )


# ===----------------------------------------------------------------------=== #
# Baseline tests — all experts active (no inactive slots)
# ===----------------------------------------------------------------------=== #


def test_single_expert_single_core() raises:
    """1 expert, 1 core, M divisible by SCHED_MC — minimal baseline."""
    run_scheduler_coverage_check[64](
        M_per_expert=[128],
        expert_id_list=[0],
        num_cores=1,
    )


def test_single_expert_multi_core() raises:
    """1 expert, 4 cores, M = 192 → 3 tiles across 3 distinct cores."""
    run_scheduler_coverage_check[64](
        M_per_expert=[192],
        expert_id_list=[3],
        num_cores=4,
    )


def test_ragged_tail() raises:
    """M_e = 70, SCHED_MC = 64 → tiles of 64 rows and 6 rows."""
    run_scheduler_coverage_check[64](
        M_per_expert=[70],
        expert_id_list=[1],
        num_cores=2,
    )


def test_m_smaller_than_sched_mc() raises:
    """Every expert has fewer tokens than SCHED_MC — each is a single ragged tile.
    """
    run_scheduler_coverage_check[64](
        M_per_expert=[10, 20, 30],
        expert_id_list=[0, 1, 2],
        num_cores=4,
    )


def test_more_cores_than_tiles() raises:
    """2 total tiles, 16 cores — most cores finish after the first iteration."""
    run_scheduler_coverage_check[64](
        M_per_expert=[64, 64],
        expert_id_list=[0, 1],
        num_cores=16,
    )


def test_all_tokens_single_expert() raises:
    """1024 tokens routed to a single expert, 8 cores, SCHED_MC = 64."""
    run_scheduler_coverage_check[64](
        M_per_expert=[1024],
        expert_id_list=[0],
        num_cores=8,
    )


def test_minimal_input() raises:
    """1 token, 1 expert, 1 core — absolute minimum input."""
    run_scheduler_coverage_check[32](
        M_per_expert=[1],
        expert_id_list=[0],
        num_cores=1,
    )


# ===----------------------------------------------------------------------=== #
# Inactive expert tests — arrays sized to total expert count
#
# Inactive entries: M_per_expert[i] = 0, expert_id_list[i] = -1.
# The arrays are sized to the model's TOTAL expert count, not just active ones.
# ===----------------------------------------------------------------------=== #


def test_inactive_experts_interspersed() raises:
    """8 total experts, 4 active at even positions (0, 2, 4, 6).
    Odd positions are inactive (M=0, id=-1). Tests that the scheduler
    advances past each inactive expert without emitting tiles."""
    run_scheduler_coverage_check[64](
        M_per_expert=[64, 0, 48, 0, 32, 0, 80, 0],
        expert_id_list=[5, -1, 12, -1, 27, -1, 93, -1],
        num_cores=4,
    )


def test_inactive_experts_leading() raises:
    """16 total experts; first 8 inactive, last 8 active.
    Scheduler must scan past all leading inactive slots before hitting any tile.
    """
    run_scheduler_coverage_check[32](
        M_per_expert=[0, 0, 0, 0, 0, 0, 0, 0, 64, 32, 96, 48, 128, 16, 64, 80],
        expert_id_list=[
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            10,
            25,
            50,
            75,
            100,
            115,
            120,
            127,
        ],
        num_cores=16,
    )


def test_inactive_experts_trailing() raises:
    """16 total experts; first 8 active, last 8 inactive.
    Scheduler emits all tiles early then terminates without visiting trailing slots.
    """
    run_scheduler_coverage_check[64](
        M_per_expert=[64, 128, 32, 96, 48, 64, 32, 80, 0, 0, 0, 0, 0, 0, 0, 0],
        expert_id_list=[
            3,
            11,
            22,
            37,
            51,
            66,
            78,
            90,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
        ],
        num_cores=16,
    )


def test_inactive_single_middle() raises:
    """3 total experts; middle one inactive (M=0, id=-1).
    The surrounding active experts must be fully covered."""
    run_scheduler_coverage_check[64](
        M_per_expert=[64, 0, 64],
        expert_id_list=[0, -1, 2],
        num_cores=2,
    )


def test_inactive_experts_alternating_16() raises:
    """16 total experts, every other one inactive. 8 active experts get
    variable M; 16 cores verify stride-cyclic covers all active rows."""
    run_scheduler_coverage_check[32](
        M_per_expert=[32, 0, 64, 0, 48, 0, 16, 0, 80, 0, 24, 0, 56, 0, 40, 0],
        expert_id_list=[
            0,
            -1,
            15,
            -1,
            31,
            -1,
            47,
            -1,
            63,
            -1,
            79,
            -1,
            95,
            -1,
            111,
            -1,
        ],
        num_cores=16,
    )


def test_inactive_all_but_one() raises:
    """32 total experts; only expert at position 15 is active.
    All 31 others are inactive — tests deep scan with a single active slot."""
    var m_list = List[Int]()
    var id_list = List[Int]()
    for _ in range(32):
        m_list.append(0)
        id_list.append(-1)
    m_list[15] = 256
    id_list[15] = 99
    run_scheduler_coverage_check[64](m_list, id_list, 16)


def test_inactive_variable_m_and_gaps() raises:
    """12 total experts; 5 active with varied M, interleaved with 7 inactive.
    Tests that ragged tails and inactive slots interact correctly."""
    run_scheduler_coverage_check[32](
        M_per_expert=[1, 0, 33, 0, 0, 64, 0, 100, 0, 0, 128, 0],
        expert_id_list=[7, -1, 3, -1, -1, 5, -1, 1, -1, -1, 2, -1],
        num_cores=4,
    )


# ===----------------------------------------------------------------------=== #
# Gemma4 tests — 128 total experts, 8 active
#
# Gemma4 routes each token to top-8 experts from a pool of 128. The
# grouped matmul receives arrays of length 128:
#   * active slots: M > 0, expert_id in [0, 127]
#   * inactive slots: M = 0, expert_id = -1
# All tests use 16 NSP cores matching the QAIC device configuration.
# ===----------------------------------------------------------------------=== #


def test_gemma4_decode_spread() raises:
    """Decode: 1 token per expert, 8 active experts evenly spread across [0, 127].
    8 total tiles → cores 0–7 each get 1 tile, cores 8–15 are idle."""
    run_gemma4_routing_test[64](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 126],
        active_weight_ids=[0, 18, 36, 54, 72, 90, 108, 126],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        num_cores=16,
    )


def test_gemma4_decode_clustered_end() raises:
    """Decode: 8 active experts in the last 8 positions (120–127).
    Scheduler must scan past 120 inactive slots before reaching any tile."""
    run_gemma4_routing_test[64](
        active_positions=[120, 121, 122, 123, 124, 125, 126, 127],
        active_weight_ids=[0, 17, 35, 52, 68, 83, 101, 120],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        num_cores=16,
    )


def test_gemma4_decode_small_batch() raises:
    """Decode batch: 2–7 tokens per expert (32 total), IDs in upper half [64, 127].
    All tiles are ragged tails (M_e < SCHED_MC = 64)."""
    run_gemma4_routing_test[64](
        active_positions=[5, 20, 38, 55, 70, 88, 103, 119],
        active_weight_ids=[64, 75, 89, 97, 108, 115, 121, 127],
        active_m=[3, 5, 2, 7, 4, 6, 2, 3],
        num_cores=16,
    )


def test_gemma4_short_prefill_uniform() raises:
    """Short prefill: 16 tokens per expert (128 total), IDs randomly scattered.
    Each expert produces one ragged tile; 8 tiles across 16 cores."""
    run_gemma4_routing_test[64](
        active_positions=[7, 23, 41, 59, 77, 95, 113, 125],
        active_weight_ids=[7, 31, 55, 79, 97, 113, 23, 63],
        active_m=[16, 16, 16, 16, 16, 16, 16, 16],
        num_cores=16,
    )


def test_gemma4_short_prefill_ragged() raises:
    """Short prefill: token counts straddle SCHED_MC = 32 boundaries.
    Each expert produces 1–3 tiles depending on M_e. IDs from both halves."""
    run_gemma4_routing_test[32](
        active_positions=[3, 19, 44, 61, 79, 96, 112, 125],
        active_weight_ids=[3, 44, 71, 88, 12, 99, 57, 127],
        active_m=[50, 37, 45, 61, 29, 53, 41, 33],
        num_cores=16,
    )


def test_gemma4_medium_prefill_uniform() raises:
    """Medium prefill: 64 tokens per expert (512 total), SCHED_MC = 64.
    Each expert produces exactly 1 full tile — clean boundary case.
    IDs at both extremes and midpoints of [0, 127]."""
    run_gemma4_routing_test[64](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 127],
        active_weight_ids=[0, 127, 1, 126, 63, 64, 32, 95],
        active_m=[64, 64, 64, 64, 64, 64, 64, 64],
        num_cores=16,
    )


def test_gemma4_medium_prefill_ragged() raises:
    """Medium prefill: M values cross tile boundaries under SCHED_MC = 64.
    IDs in descending order — verifies order independence of expert_id lookup.
    """
    run_gemma4_routing_test[64](
        active_positions=[10, 25, 42, 60, 78, 94, 111, 123],
        active_weight_ids=[120, 105, 89, 74, 58, 43, 27, 12],
        active_m=[70, 130, 90, 50, 110, 80, 100, 60],
        num_cores=16,
    )


def test_gemma4_long_prefill_uniform() raises:
    """Long prefill: 128 tokens per expert (1024 total), SCHED_MC = 64.
    2 tiles per expert × 8 experts = 16 total tiles. Each of the 16 NSPs
    gets exactly 1 tile — balanced load."""
    run_gemma4_routing_test[64](
        active_positions=[4, 21, 38, 56, 74, 91, 109, 124],
        active_weight_ids=[5, 21, 38, 56, 73, 91, 109, 124],
        active_m=[128, 128, 128, 128, 128, 128, 128, 128],
        num_cores=16,
    )


def test_gemma4_long_prefill_sched_mc_128() raises:
    """Long prefill with SCHED_MC = 128: 256 tokens per expert (2048 total).
    2 tiles per expert × 8 experts = 16 total tiles across 16 cores."""
    run_gemma4_routing_test[128](
        active_positions=[9, 28, 47, 66, 85, 104, 118, 125],
        active_weight_ids=[9, 28, 47, 66, 85, 104, 118, 125],
        active_m=[256, 256, 256, 256, 256, 256, 256, 256],
        num_cores=16,
    )


def test_gemma4_many_tiles_per_expert() raises:
    """Very long prefill: 512 tokens per expert (4096 total), SCHED_MC = 64.
    8 tiles per expert × 8 experts = 64 total tiles; each NSP handles 4.
    IDs non-monotonic to stress the expert_id lookup in the harness."""
    run_gemma4_routing_test[64](
        active_positions=[2, 19, 37, 55, 73, 91, 109, 122],
        active_weight_ids=[99, 13, 77, 42, 115, 6, 58, 86],
        active_m=[512, 512, 512, 512, 512, 512, 512, 512],
        num_cores=16,
    )


def test_gemma4_skewed_hot_expert() raises:
    """Hot-expert: one expert receives most tokens (512), others get very few.
    Total tiles dominated by the hot expert; cold experts produce 1 tile each.
    """
    run_gemma4_routing_test[64](
        active_positions=[0, 17, 34, 51, 68, 85, 102, 119],
        active_weight_ids=[0, 17, 34, 51, 68, 85, 102, 119],
        active_m=[512, 4, 8, 2, 320, 6, 10, 3],
        num_cores=16,
    )


def test_gemma4_skewed_tail_heavy() raises:
    """Token load concentrated on the last experts; early experts have 1 token each.
    IDs at alternating extremes of [0, 127] to test boundary handling."""
    run_gemma4_routing_test[64](
        active_positions=[10, 28, 46, 64, 82, 100, 114, 126],
        active_weight_ids=[0, 127, 1, 126, 2, 125, 3, 124],
        active_m=[1, 1, 1, 1, 64, 128, 256, 512],
        num_cores=16,
    )


def test_gemma4_ids_at_extremes() raises:
    """Expert weight IDs only at the boundaries of [0, 127]: {0,1,2,3} and
    {124,125,126,127}. Verifies large IDs are stored and returned correctly."""
    run_gemma4_routing_test[64](
        active_positions=[15, 31, 47, 63, 79, 95, 111, 127],
        active_weight_ids=[0, 1, 2, 3, 124, 125, 126, 127],
        active_m=[48, 80, 112, 32, 64, 96, 16, 144],
        num_cores=16,
    )


def test_gemma4_ids_midpoint_straddle() raises:
    """Expert IDs straddling the midpoint of [0, 127] (60–67). Validates that
    the scheduler never confuses expert position index with expert weight ID."""
    run_gemma4_routing_test[32](
        active_positions=[5, 22, 39, 57, 75, 93, 110, 124],
        active_weight_ids=[60, 61, 62, 63, 64, 65, 66, 67],
        active_m=[32, 64, 32, 96, 32, 64, 32, 64],
        num_cores=16,
    )


def test_gemma4_active_only_first_8() raises:
    """Active experts in the first 8 positions, remaining 120 inactive.
    Large M values to generate many tiles; SCHED_MC = 128."""
    run_gemma4_routing_test[128](
        active_positions=[0, 1, 2, 3, 4, 5, 6, 7],
        active_weight_ids=[15, 33, 51, 68, 84, 101, 117, 125],
        active_m=[256, 384, 128, 512, 256, 192, 384, 256],
        num_cores=16,
    )


# ===----------------------------------------------------------------------=== #
# Main
# ===----------------------------------------------------------------------=== #


def main() raises:
    # Baseline — all experts active
    test_single_expert_single_core()
    test_single_expert_multi_core()
    test_ragged_tail()
    test_m_smaller_than_sched_mc()
    test_more_cores_than_tiles()
    test_all_tokens_single_expert()
    test_minimal_input()
    # Mixed active/inactive arrays
    test_inactive_experts_interspersed()
    test_inactive_experts_leading()
    test_inactive_experts_trailing()
    test_inactive_single_middle()
    test_inactive_experts_alternating_16()
    test_inactive_all_but_one()
    test_inactive_variable_m_and_gaps()
    # Gemma4: 8 of 128 experts active
    test_gemma4_decode_spread()
    test_gemma4_decode_clustered_end()
    test_gemma4_decode_small_batch()
    test_gemma4_short_prefill_uniform()
    test_gemma4_short_prefill_ragged()
    test_gemma4_medium_prefill_uniform()
    test_gemma4_medium_prefill_ragged()
    test_gemma4_long_prefill_uniform()
    test_gemma4_long_prefill_sched_mc_128()
    test_gemma4_many_tiles_per_expert()
    test_gemma4_skewed_hot_expert()
    test_gemma4_skewed_tail_heavy()
    test_gemma4_ids_at_extremes()
    test_gemma4_ids_midpoint_straddle()
    test_gemma4_active_only_first_8()
    print("All QAICGroupedMatmulRaggedScheduler tests passed.")
