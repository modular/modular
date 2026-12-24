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
"""`moe.create.indices` on the Dragonfly (QAIC/NPU) backend.

Groups the flattened MoE token-slots by their assigned expert so a downstream
grouped matmul can batch each expert's rows — a counting sort / group-by-expert
over the `topk_ids` routing tensor.

Ordering is deterministic: experts ascending, and within an expert the slots in
ascending index order (equivalent to `np.argsort(topk_ids, kind="stable")`).
The generic GPU kernel (`nn/moe.mojo`) uses an atomic-race cross-expert order;
this kernel does NOT replicate that nondeterminism — the Dragonfly `grouped_matmul`
consumer is co-designed to this stable order.

Implementation (Dragonfly / QAIC / NPU, integer-only, no HMX/HVX): a single-core,
single-thread scalar pass. `topk_ids` and all five outputs are accessed directly
as DDR pointers (same direct-DDR pattern as `utils.mojo`'s `memcopy_kernel`); a
single `num_experts`-entry cursor array in VTCM doubles as the per-expert count
tally and then, in place, as the scatter cursor (classic counting sort). Sizes
are tiny (N up to a few thousand, num_experts up to ~256), so a scalar pass is
correct and adequate; HVX vectorization is intentionally deferred.

Tested at N=16, num_experts=4 (one inactive expert) against
`_moe_create_indices_numpy` in `max/tests/qaic/test_ops.py`.
"""

import extensibility
from extensibility import (
    Fused,
    Input,
    Loadable,
    Output,
    Tensor,
    TileTensorable,
)
from layout import Coord
from ._device import DRAGONFLY
from .declarative import LaunchConfig

from qaic_max import NPUExecutionConfiguration

from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import npu_thread_idx
from max.gpu.host import DeviceContext


# ===--------------------------------------------------------------------------===
# Device kernel: single NSP core, single thread, direct-DDR scalar counting sort.
#
# Grid is one core (grid_dim=1) and only thread 0 does work; the other launched
# threads early-return with no barrier (mirrors `utils.mojo` `memcopy_kernel`).
# One VTCM `cursor` array (num_experts uint32) is reused across three phases:
#   1. per-expert count tally
#   2. after the exclusive prefix sum, overwritten in place with each expert's
#      start offset — becoming the scatter cursor
# ===--------------------------------------------------------------------------===


@always_inline
def _sort_slots_by_expert[
    F: def(Int) -> Int
](
    expert_of_slot: F,
    token_expert_order: MutPointer[UInt32, _],
    expert_start_indices: MutPointer[UInt32, _],
    restore_token_order: MutPointer[UInt32, _],
    expert_ids: MutPointer[Int32, _],
    expert_usage_stats: MutPointer[UInt32, _],
    n: Int,
    num_experts: Int,
):
    """Runs the counting sort on the calling thread, reading slot `i`'s expert
    as `expert_of_slot(i)`."""
    var vtcm = VTCMAllocator()

    assert (
        num_experts * 4 <= vtcm.size
    ), "QAIC moe_create_indices: num_experts cursor exceeds VTCM"

    # `cursor` scratch in VTCM: one uint32 per expert.
    var cursor = vtcm.alloc[UInt32](num_experts)

    # Phase 1: count slots per expert.
    for e in range(num_experts):
        cursor.unsafe_store(e, UInt32(0))
    for i in range(n):
        var e = expert_of_slot(i)
        cursor.unsafe_store(e, cursor.unsafe_load(e) + 1)

    # Phase 2: usage stats (max tokens on any expert, count of active experts).
    # Read counts before Phase 3 overwrites the cursor.
    var max_count: UInt32 = 0
    var num_active: UInt32 = 0
    for e in range(num_experts):
        var c = cursor.unsafe_load(e)
        if c > max_count:
            max_count = c
        if c > 0:
            num_active += 1
    expert_usage_stats.unsafe_store(0, max_count)
    expert_usage_stats.unsafe_store(1, num_active)

    # Phase 3: exclusive prefix sum -> expert_start_indices; expert_ids = arange;
    # overwrite cursor[e] in place with expert e's start offset.
    var offset: UInt32 = 0
    for e in range(num_experts):
        expert_start_indices.unsafe_store(e, offset)
        var c = cursor.unsafe_load(e)
        cursor.unsafe_store(e, offset)
        offset += c
        expert_ids.unsafe_store(e, Int32(e))
    expert_start_indices.unsafe_store(num_experts, offset)  # == n

    # Phase 4: stable scatter. Slots walked in ascending index order, so within
    # each expert the grouped order is ascending (matches argsort-stable).
    for i in range(n):
        var e = expert_of_slot(i)
        var pos = cursor.unsafe_load(e)
        cursor.unsafe_store(e, pos + 1)
        token_expert_order.unsafe_store(Int(pos), UInt32(i))
        restore_token_order.unsafe_store(i, pos)


def _moe_create_indices_kernel(
    topk_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
    num_experts: Int,
):
    # Single-thread pass: everyone but thread 0 returns (no cross-thread work,
    # so no barrier is required).
    if Int(npu_thread_idx()) != 0:
        return
    var ids = topk_ids.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _sort_slots_by_expert(
        lambda (i: Int) {ids} -> Int: Int(ids.unsafe_load(i)),
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
        num_experts,
    )


def _moe_create_indices(
    topk_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
    num_experts: Int,
    ctx: DeviceContext,
) raises:
    comptime func = _moe_create_indices_kernel
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        compiled,
        topk_ids,
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
        n,
        num_experts,
    )


@extensibility.register("moe.create.indices", DRAGONFLY)
struct MoeCreateIndicesOp:
    """Groups MoE token-slots by expert (deterministic counting sort).

    `topk_ids` is fused, so a cast that computes it runs inside this op's
    launch rather than as a launch of its own.
    """

    @staticmethod
    def execute_configuration(
        token_expert_order: Some[Tensor],
        expert_start_indices: Some[Tensor],
        restore_token_order: Some[Tensor],
        expert_ids: Some[Tensor],
        expert_usage_stats: Some[Tensor],
        topk_ids: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on one core; one thread of it runs the sort.

        Raises:
            If the outputs' shapes don't match `num_slots` slots and
            `num_experts` experts: `[num_slots]` for `token_expert_order` and
            `restore_token_order`, `[num_experts + 1]` for
            `expert_start_indices`, `[num_experts]` for `expert_ids` and `[2]`
            for `expert_usage_stats`.
        """
        var num_slots = Int(topk_ids.shape()[0].value())
        var num_experts = Int(expert_ids.shape()[0].value())
        if (
            Int(token_expert_order.shape()[0].value()) != num_slots
            or Int(restore_token_order.shape()[0].value()) != num_slots
            or Int(expert_start_indices.shape()[0].value()) != num_experts + 1
            or Int(expert_usage_stats.shape()[0].value()) != 2
        ):
            raise Error(
                "moe.create.indices: outputs must be [num_slots],"
                " [num_experts + 1], [num_slots], [num_experts] and [2]"
            )
        return LaunchConfig(num_cores=1)

    @staticmethod
    def execute_device(
        token_expert_order: Some[Output & TileTensorable],
        expert_start_indices: Some[Output & TileTensorable],
        restore_token_order: Some[Output & TileTensorable],
        expert_ids: Some[Output & TileTensorable],
        expert_usage_stats: Some[Output & TileTensorable],
        topk_ids: Some[Input & Fused & Loadable & Tensor],
    ):
        comptime assert (
            type_of(token_expert_order).rank == 1
            and type_of(expert_start_indices).rank == 1
            and type_of(restore_token_order).rank == 1
            and type_of(expert_ids).rank == 1
            and type_of(expert_usage_stats).rank == 1
            and type_of(topk_ids).rank == 1
        ), "moe.create.indices: every operand is 1D"
        comptime assert type_of(
            topk_ids
        ).dtype.is_integral(), "moe.create.indices: topk_ids are integers"
        if Int(npu_thread_idx()) != 0:
            return
        _sort_slots_by_expert(
            lambda (i: Int) {topk_ids} -> Int: Int(topk_ids.load[1](Coord(i))),
            token_expert_order.to_tile_tensor[DType.uint32]().unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]().unsafe_ptr(),
            restore_token_order.to_tile_tensor[DType.uint32]().unsafe_ptr(),
            expert_ids.to_tile_tensor[DType.int32]().unsafe_ptr(),
            expert_usage_stats.to_tile_tensor[DType.uint32]().unsafe_ptr(),
            Int(topk_ids.shape()[0].value()),
            Int(expert_ids.shape()[0].value()),
        )
