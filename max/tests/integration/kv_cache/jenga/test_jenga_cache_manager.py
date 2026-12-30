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
"""Tests for JengaKVCacheManager's runtime input preparation.

``JengaBlockManager`` (see ``test_jenga_block_manager.py``) owns allocation;
this file covers what ``JengaKVCacheManager`` adds on top of it --
``runtime_inputs`` / ``_compute_kv_cache_assignments`` -- since that's where
this PR's two real bugs lived: computing the per-request block count from a
leaf-id dict's *keys* instead of its *values*, and an alloc-time
``num_draft_tokens_per_step`` that silently diverged from ``params``'.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from math import lcm

import numpy as np
import pytest
from max.driver import Buffer, Device, Usage
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheGroupId,
    KVCacheInputs,
    KVCacheInputsPerDevice,
    KVCacheQuantizationConfig,
    MHAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateInputsPerDevice,
    RecurrentStateParams,
    RecurrentStateRegion,
)
from max.nn.kv_cache.cache_params import (
    KVCacheParamInterface,
    KVConnectorType,
    SpeculativeMethod,
    spec_decode_cache_slack,
)
from max.nn.kv_cache.metrics import KVCacheMetrics
from max.nn.kv_cache.utils import padded_lut_cols
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.kv_cache import InsufficientBlocksError
from max.pipelines.kv_cache.config import KVConnectorConfig
from max.pipelines.kv_cache.connectors import NullConnector
from max.pipelines.kv_cache.paged_kv_cache import (
    jenga_block_pool,
)
from max.pipelines.kv_cache.paged_kv_cache import (
    jenga_cache_manager as jenga_mod,
)
from max.pipelines.kv_cache.paged_kv_cache.jenga_block_pool import (
    JengaBlockPool,
)
from max.pipelines.kv_cache.paged_kv_cache.jenga_cache_manager import (
    JengaKVCacheManager,
)
from max.pipelines.kv_cache.paged_kv_cache.recurrent_coordinator import (
    RecurrentKVGroupCoordinator,
)
from max.pipelines.request.base import RequestID

SLIDING = "sliding"
FULL = "full"


@pytest.fixture(autouse=True)
def require_memory_owner_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    def raw_allocation(pool: JengaBlockPool, leaf_id: str) -> None:
        raise AssertionError("device allocation bypassed its memory owner")

    monkeypatch.setattr(JengaBlockPool, "alloc_block", raw_allocation)


def make_leaf(
    *,
    n_kv_heads: int,
    dtype: DType = DType.float32,
    window_size: int | None = None,
    page_size: int = 1,
    speculative_method: SpeculativeMethod | None = None,
    num_draft_tokens: int = 0,
    data_parallel_degree: int = 1,
    n_devices: int | None = None,
) -> MHAKVCacheParams:
    device_count = data_parallel_degree if n_devices is None else n_devices
    return MHAKVCacheParams(
        dtype=dtype,
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=1,
        page_size=page_size,
        devices=[DeviceRef.CPU()] * device_count,
        data_parallel_degree=data_parallel_degree,
        window_size=window_size,
        speculative_method=speculative_method,
        num_draft_tokens=num_draft_tokens,
    )


def create_manager(
    params: KVCacheParamInterface,
    num_huge_blocks: int,
    max_batch_size: int,
    *,
    max_seq_len: int = 4,
) -> JengaKVCacheManager:
    # A huge block is the least common multiple of the leaf page sizes.
    huge_page_bytes = lcm(
        *(leaf.bytes_per_page for leaf in params.leaves().values())
    )
    return JengaKVCacheManager.create(
        params=params,
        available_bytes=num_huge_blocks * huge_page_bytes * len(params.devices),
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )


def make_multi_leaf_manager(
    num_huge_blocks: int, max_batch_size: int = 8
) -> JengaKVCacheManager:
    """Two leaves with different bytes-per-page, so they land on different
    per-huge-block ratios -- mirrors gemma4's sliding (ratio 1) vs full
    (ratio 10) shape, just scaled down. n_kv_heads=1 vs 3 with page_size=1,
    head_dim=1, float32 gives 8 vs 24 bytes/page -> ratios 3 and 1.
    """
    params = MultiKVCacheParams.from_params(
        {
            SLIDING: make_leaf(n_kv_heads=1, window_size=4),
            FULL: make_leaf(n_kv_heads=3),
        }
    )
    return create_manager(params, num_huge_blocks, max_batch_size)


def make_three_leaf_manager(
    num_huge_blocks: int, max_batch_size: int = 64
) -> JengaKVCacheManager:
    """Returns a manager with page sizes 6:5:4, so a huge block holds 10, 12
    and 15 pages of the three leaves."""
    params = MultiKVCacheParams.from_params(
        {f"leaf{heads}": make_leaf(n_kv_heads=heads) for heads in (6, 5, 4)}
    )
    return create_manager(params, num_huge_blocks, max_batch_size)


def make_single_leaf_manager(
    num_huge_blocks: int,
    max_batch_size: int = 8,
    *,
    speculative_method: SpeculativeMethod | None = None,
    num_draft_tokens: int = 0,
    data_parallel_degree: int = 1,
    page_size: int = 1,
) -> JengaKVCacheManager:
    params = make_leaf(
        n_kv_heads=1,
        speculative_method=speculative_method,
        num_draft_tokens=num_draft_tokens,
        data_parallel_degree=data_parallel_degree,
        page_size=page_size,
    )
    return create_manager(params, num_huge_blocks, max_batch_size)


def make_ctx(num_tokens: int) -> TextContext:
    return TextContext(
        request_id=RequestID(),
        max_length=4096,
        tokens=TokenBuffer(np.arange(num_tokens, dtype=np.int64)),
    )


def get_lut(
    kv_inputs: KVCacheInputs[Buffer, Buffer],
    device_idx: int = 0,
) -> list[list[int]]:
    """Returns the assigned block ids in the runtime LUT, trimming the
    tail padding. Unlike the legacy manager (sentinel = total_num_pages),
    Jenga's null block is index 0 -- real block ids start at 1 -- so
    padding columns fill with 0 and get trimmed the same way here.

    ``device_idx`` indexes the ``(replica, TP shard)`` devices in
    replica-major order, so with one shard per replica it is the replica.
    """
    assert isinstance(kv_inputs, tuple) and kv_inputs
    device = kv_inputs[device_idx]
    assert isinstance(device, KVCacheInputsPerDevice)
    raw = device.lookup_table.to_numpy().tolist()
    return [[b for b in row if b != 0] for row in raw]


def test_runtime_inputs_boundary_matches_real_allocated_blocks() -> None:
    """Exactly what alloc gave must pass; one token past it must not."""
    mgr = make_multi_leaf_manager(num_huge_blocks=10)
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    min_blocks = min(
        len(bs) for bs in mgr.get_req_blocks_per_leaf(ctx).values()
    )
    page_size = mgr.params.page_size

    # Exactly at the allocated capacity: must not raise.
    while ctx.tokens.active_length < min_blocks * page_size:
        ctx.update(0)
    mgr.runtime_inputs([[ctx]])

    # One token past capacity: must raise, and say so.
    ctx.update(0)
    with pytest.raises(ValueError, match="does not have sufficient blocks"):
        mgr.runtime_inputs([[ctx]])


def test_runtime_inputs_lut_and_cache_lengths() -> None:
    """Happy path: runtime_inputs reports the blocks alloc() actually gave."""
    mgr = make_single_leaf_manager(num_huge_blocks=10)
    ctx_a = make_ctx(num_tokens=3)
    ctx_b = make_ctx(num_tokens=2)
    mgr.claim(ctx_a)
    mgr.claim(ctx_b)
    mgr.alloc(ctx_a)
    mgr.alloc(ctx_b)

    kv_inputs = mgr.runtime_inputs([[ctx_a, ctx_b]])
    assert (
        isinstance(kv_inputs, tuple)
        and kv_inputs
        and isinstance(kv_inputs[0], KVCacheInputsPerDevice)
    )

    # A single-leaf manager, so its one leaf names itself in the rows.
    (leaf_id,) = mgr.get_req_blocks_per_leaf(ctx_a)
    assert get_lut(kv_inputs) == [
        mgr.get_req_blocks_per_leaf(ctx_a)[leaf_id],
        mgr.get_req_blocks_per_leaf(ctx_b)[leaf_id],
    ]
    cache_lengths = kv_inputs[0].cache_lengths.to_numpy().tolist()
    assert cache_lengths == [
        ctx_a.tokens.processed_length,
        ctx_b.tokens.processed_length,
    ]


def test_runtime_inputs_without_alloc_raises() -> None:
    """A request that was only claimed, never allocated, cannot run."""
    mgr = make_single_leaf_manager(num_huge_blocks=10)
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)

    with pytest.raises(ValueError, match="does not have sufficient blocks"):
        mgr.runtime_inputs([[ctx]])


def test_create_logs_the_pool_geometry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``create()`` logs one summary line plus one line per leaf, so an
    operator can read the huge/little page split straight from server logs.

    Asserted as one golden block (rather than piecemeal substring checks) so
    a failure prints the actual vs. expected geometry side by side.
    """
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        make_multi_leaf_manager(num_huge_blocks=10)

    expected = (
        "Jenga KV manager: 10 huge pages x 0.02 KiB = 0.23 KiB (per device), page_size 1 tokens\n"
        "\tsliding.sliding_window_group(4): 30 pages of 0.01 KiB  (3 per huge page)\n"
        "\tfull.full_group                : 10 pages of 0.02 KiB  (1 per huge page)"
    )
    # A pool this small also warns that its huge blocks strand the budget.
    info = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert "\n".join(info) == expected


def test_num_draft_tokens_per_step_threaded_from_params() -> None:
    """``__init__`` must forward ``params.num_draft_tokens_per_step`` to the
    block manager instead of relying on its hardcoded default.

    Regression test: the constructor used to omit this kwarg entirely, so
    the block manager's default of 1 could silently diverge from whatever
    ``params.num_draft_tokens_per_step`` returns (e.g. dflash's block-draft
    configs, where it equals ``num_draft_tokens``), desyncing alloc-time
    sizing from the runtime_inputs boundary check that reads the live
    property.
    """
    mgr = make_single_leaf_manager(
        num_huge_blocks=20,
        speculative_method="dflash",
        num_draft_tokens=3,
    )
    assert mgr.params.num_draft_tokens_per_step == 3
    assert mgr._num_draft_tokens_per_step == 3


def test_each_replica_gets_its_own_runtime_inputs() -> None:
    """Every replica prepares its own LUT from its own pool, so a page id in
    one replica's row says nothing about the other's."""
    mgr = make_single_leaf_manager(num_huge_blocks=10, data_parallel_degree=2)
    ctx_a = make_ctx(num_tokens=3)
    ctx_b = make_ctx(num_tokens=2)
    mgr.claim(ctx_a, replica_idx=0)
    mgr.claim(ctx_b, replica_idx=1)
    mgr.alloc(ctx_a)
    mgr.alloc(ctx_b)

    kv_inputs = mgr.runtime_inputs([[ctx_a], [ctx_b]])

    # A single-leaf manager, so its one leaf names itself in the rows.
    (leaf_id,) = mgr.get_req_blocks_per_leaf(ctx_a)
    assert get_lut(kv_inputs, device_idx=0) == [
        mgr.get_req_blocks_per_leaf(ctx_a)[leaf_id]
    ]
    assert get_lut(kv_inputs, device_idx=1) == [
        mgr.get_req_blocks_per_leaf(ctx_b)[leaf_id]
    ]
    # Both replicas started from an untouched pool, so both handed out page 1.
    assert get_lut(kv_inputs, device_idx=0)[0][0] == 1
    assert get_lut(kv_inputs, device_idx=1)[0][0] == 1


def test_runtime_inputs_rejects_a_batch_per_replica_mismatch() -> None:
    mgr = make_single_leaf_manager(num_huge_blocks=10, data_parallel_degree=2)
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    with pytest.raises(ValueError, match="must match number of replicas"):
        mgr.runtime_inputs([[ctx]])


def test_block_count_is_reported_per_replica() -> None:
    mgr = make_single_leaf_manager(num_huge_blocks=10, data_parallel_degree=2)
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx, replica_idx=1)
    mgr.alloc(ctx)

    assert mgr.block_count(0).free == 9
    assert mgr.block_count(1).free == 6
    assert mgr.block_count(0).total == mgr.block_count(1).total == 9


def test_pressure_counts_free_pages_in_every_leaf_huge_block() -> None:
    """Checks headroom pressure stays low while a small leaf owns few huge
    blocks, and nears 100 once the pool is full."""
    # Page sizes 3:2:1, so a huge block holds 2, 3 and 6 pages.
    params = MultiKVCacheParams.from_params(
        {f"leaf{heads}": make_leaf(n_kv_heads=heads) for heads in (3, 2, 1)}
    )
    mgr = create_manager(params, num_huge_blocks=12, max_batch_size=64)
    held = []
    for _ in range(11):
        ctx = make_ctx(num_tokens=1)
        mgr.claim(ctx)
        mgr.alloc(ctx)
        held.append(ctx)
    for ctx in held[1::2]:
        mgr.release(ctx)

    # Every huge block is still claimed, so the smallest leaf, owning 2 of
    # 12, reads full by its own pages. Each leaf has room for 5 more pages
    # of the 11 a pristine pool holds beside its null block.
    assert mgr.block_count().free == 0
    assert max(c.used_pct for c in mgr.little_block_count().values()) > 90.0
    assert mgr.pressure_pct() == pytest.approx(100 * (1 - 5 / 11))

    while True:
        ctx = make_ctx(num_tokens=1)
        mgr.claim(ctx)
        try:
            mgr.alloc(ctx)
        except InsufficientBlocksError:
            mgr.release(ctx)
            break
    assert mgr.pressure_pct() > 95.0


@pytest.mark.parametrize("caching", [True, False])
@pytest.mark.parametrize("side", ["window", "state", "scratch"])
def test_pressure_closes_the_gate_before_admission_fails(
    side: str, caching: bool
) -> None:
    """Checks headroom pressure beside a window, state or scratch leaf: low
    while their few huge blocks leave the pool mostly free, past the 90%
    gate before a request stops fitting, and 100% only once none fits."""
    attn = make_leaf(n_kv_heads=4, page_size=4)
    attn.enable_prefix_caching = caching
    if side == "window":
        window = make_leaf(n_kv_heads=1, window_size=8, page_size=4)
        window.enable_prefix_caching = caching
        params = MultiKVCacheParams.from_params({"attn": attn, side: window})
    else:
        state = RecurrentStateParams(
            devices=attn.devices,
            data_parallel_degree=attn.data_parallel_degree,
            regions=(
                RecurrentStateRegion(
                    leaf_id=f"{side}/leaf",
                    num_layers=1,
                    row_shape=(4,),
                    dtype=DType.float32,
                    scratch=side == "scratch",
                ),
            ),
        )
        params = MultiKVCacheParams.from_params({"attn": attn, side: state})
    mgr = create_manager(
        params, num_huge_blocks=65, max_batch_size=64, max_seq_len=16
    )

    admitted = 0
    while True:
        pressure = mgr.pressure_pct()
        # A request as long as the longest, so it needs every bounded leaf's
        # full share of pages.
        ctx = make_ctx(num_tokens=12)
        mgr.claim(ctx)
        try:
            mgr.alloc(ctx)
        except InsufficientBlocksError:
            mgr.release(ctx)
            break
        assert pressure < 100.0, f"request {admitted} fit at 100% pressure"
        admitted += 1
        if admitted == 2:
            assert mgr.pressure_pct() < 25.0
    assert admitted > 10
    assert pressure >= 90.0, f"request {admitted} failed at {pressure:.1f}%"
    """Checks pressure stays under 90 across repeated passes over one pool.

    Released pages are reused in release order, so later passes touch more
    huge blocks.
    """
    mgr = make_three_leaf_manager(num_huge_blocks=11)
    for pass_idx in range(4):
        held = []
        for _ in range(31):
            ctx = make_ctx(num_tokens=1)
            mgr.claim(ctx)
            mgr.alloc(ctx)
            held.append(ctx)

        assert mgr.pressure_pct() <= 90.0, f"pass {pass_idx}"
        assert mgr.block_count().free <= 1, f"pass {pass_idx}"

        # Interleave each leaf's free pages across its huge blocks.
        for ctx in held[::2] + held[1::2]:
            mgr.release(ctx)
        assert mgr.block_count().free == mgr.block_count().total


def test_a_padding_dummy_runs_on_the_null_page() -> None:
    """DP padding equalizes replica batch sizes under graph capture. The
    dummy has to reach the graph like any other request, pointed at a page
    whose contents nobody reads.

    Uses a production-sized page: a dummy's two tokens fit in its single null
    page, which is what lets it pass the same sufficiency check as everything
    else in the batch rather than needing an exemption from it.
    """
    mgr = make_single_leaf_manager(
        num_huge_blocks=10, data_parallel_degree=2, page_size=128
    )
    real = make_ctx(num_tokens=3)
    mgr.claim(real, replica_idx=0)
    mgr.alloc(real)

    # Built the way DPBatchPadder builds them, so the manager sees a real
    # padding context rather than an ordinary one-token request.
    dummy = TextContext.new_padding_context(max_length=4096, model_name="test")
    dummy.update(0)
    mgr.alloc_dummy(dummy, replica_idx=1)

    kv_inputs = mgr.runtime_inputs([[real], [dummy]])

    assert (
        isinstance(kv_inputs, tuple)
        and kv_inputs
        and isinstance(kv_inputs[0], KVCacheInputsPerDevice)
    )
    # Trimmed of its zeros the dummy's row is empty: every column is the null
    # page, which is exactly page 0.
    assert get_lut(kv_inputs, device_idx=1) == [[]]
    assert mgr.block_count(1).free == mgr.block_count(1).total

    mgr.release(dummy)

    assert mgr.block_count(1).free == mgr.block_count(1).total


def test_each_leaf_pins_its_own_null_block() -> None:
    """Leaves of different page sizes must not read each other's null bytes,
    so each pins a huge block whose first page is its null block. Dummy and
    DP-padding rows point there, and no other leaf ever gets those bytes."""
    params = MultiKVCacheParams.from_params(
        {
            SLIDING: make_leaf(
                n_kv_heads=1, window_size=4, data_parallel_degree=2
            ),
            FULL: make_leaf(n_kv_heads=3, data_parallel_degree=2),
        }
    )
    mgr = create_manager(params, num_huge_blocks=8, max_batch_size=8)
    pool = mgr.pools[1]
    ratios = pool.cache_ratios
    sliding_id, full_id = ratios
    nulls = {
        leaf_id: block.bid for leaf_id, block in pool.null_little_blocks.items()
    }
    # Leaf i pins huge block i, from the low end.
    assert nulls == {
        leaf_id: i * ratios[leaf_id] for i, leaf_id in enumerate(ratios)
    }

    dummy = TextContext.new_padding_context(max_length=4096, model_name="test")
    dummy.update(0)
    mgr.alloc_dummy(dummy, replica_idx=1)
    rows = mgr.get_req_blocks_per_leaf(dummy)
    assert {leaf_id: set(row) for leaf_id, row in rows.items()} == {
        leaf_id: {bid} for leaf_id, bid in nulls.items()
    }
    mgr.release(dummy)

    # Exhausting one leaf never reaches the other's pinned huge block, and
    # freeing everything parks neither pinned huge block.
    held = []
    with pytest.raises(InsufficientBlocksError):
        while True:
            held.append(mgr.allocate_block(1, full_id))
    assert nulls[sliding_id] // ratios[sliding_id] not in {
        block.bid // ratios[full_id] for block in held
    }
    for block in held:
        pool.free_block(block)
    assert pool.num_free_huge_blocks == pool.num_huge_blocks - 2
    assert all(
        block.is_null and block.ref_cnt == 1
        for block in pool.null_little_blocks.values()
    )


def test_metrics_are_reported_and_reset() -> None:
    mgr = make_single_leaf_manager(num_huge_blocks=10)
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    assert mgr.get_metrics_aggregated().input_tokens == 3

    # take_metrics_aggregated returns the sampled window and resets in one step.
    assert mgr.take_metrics_aggregated().input_tokens == 3

    assert mgr.get_metrics_aggregated() == KVCacheMetrics()


def test_alloc_reserves_the_draft_positions_runtime_inputs_will_ask_for() -> (
    None
):
    """Allocation and the runtime_inputs boundary check both size the request
    from ``params.num_draft_tokens``. When only the latter did, a speculative
    request was refused for pages the former never drew.
    """
    mgr = make_single_leaf_manager(
        num_huge_blocks=40,
        speculative_method="eagle",
        num_draft_tokens=3,
    )
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    # Not raising is the assertion: the boundary check reads the live
    # ``num_draft_tokens`` and must find the pages alloc already drew.
    mgr.runtime_inputs([[ctx]])


STATE_LEAF = "lin/conv"


def make_recurrent_manager(
    num_huge_blocks: int,
    max_batch_size: int = 4,
    page_size: int = 4,
    num_layers: int = 1,
    *,
    caching: bool = True,
) -> JengaKVCacheManager:
    """Returns a manager with an attention leaf beside a state.

    ``caching`` is set on the attention leaf, which the pool reads its
    configuration from.
    """
    attn = make_leaf(n_kv_heads=1, page_size=page_size)
    attn.enable_prefix_caching = caching
    state = RecurrentStateParams(
        devices=attn.devices,
        data_parallel_degree=attn.data_parallel_degree,
        regions=(
            RecurrentStateRegion(
                leaf_id=STATE_LEAF,
                num_layers=num_layers,
                row_shape=(4,),
                dtype=DType.float32,
            ),
        ),
    )
    params = MultiKVCacheParams.from_params({"attn": attn, "state": state})
    return create_manager(
        params, num_huge_blocks, max_batch_size, max_seq_len=64
    )


def test_a_forward_is_handed_state_rows_cut_to_its_own_batch() -> None:
    """The row buffers are allocated once and viewed per step."""
    mgr = make_recurrent_manager(num_huge_blocks=400, num_layers=3)
    ctx = make_ctx(4)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    inputs = mgr.runtime_inputs([[ctx]])
    assert isinstance(inputs, dict)
    state = inputs["state"]
    assert isinstance(state, tuple)
    (device,) = state
    assert isinstance(device, RecurrentStateInputsPerDevice)
    (leaf,) = device.leaves

    assert leaf.live_row_ids.shape == (3, 1), "every layer, one request"
    assert leaf.pool.shape[0] > 3, "the whole slab, in rows"


def test_a_batch_past_the_staged_capacity_is_refused() -> None:
    """One check covers every buffer a step binds, the state rows included."""
    mgr = make_recurrent_manager(num_huge_blocks=400, max_batch_size=1)
    batch = [make_ctx(4), make_ctx(4)]
    for ctx in batch:
        mgr.claim(ctx)
        mgr.alloc(ctx)

    with pytest.raises(ValueError, match="exceeds preallocated"):
        mgr.runtime_inputs([batch])


ROW_LEAF = "ring/scratch"


def make_small_row_page_manager(
    num_huge_blocks: int = 4, max_batch_size: int = 4
) -> JengaKVCacheManager:
    """Returns a manager with a wide attention page beside a two-byte
    row-addressed page."""
    attn = make_leaf(n_kv_heads=32, page_size=16)
    scratch = RecurrentStateParams(
        devices=attn.devices,
        data_parallel_degree=attn.data_parallel_degree,
        regions=(
            RecurrentStateRegion(
                leaf_id=ROW_LEAF,
                num_layers=1,
                row_shape=(1,),
                dtype=DType.bfloat16,
                scratch=True,
            ),
        ),
    )
    params = MultiKVCacheParams.from_params({"attn": attn, "row": scratch})
    return create_manager(params, num_huge_blocks, max_batch_size)


def test_a_small_row_addressed_page_does_not_widen_the_paged_table() -> None:
    """Checks a tiny row page does not change the logical LUT width."""
    max_batch_size = 4
    mgr = make_small_row_page_manager(max_batch_size=max_batch_size)
    attn_id = next(
        leaf_id for leaf_id in mgr.params.leaves() if leaf_id != ROW_LEAF
    )

    paged_blocks = mgr._leaf_infos[attn_id].ratio * mgr._num_huge_blocks
    row_blocks = mgr._leaf_infos[ROW_LEAF].ratio * mgr._num_huge_blocks
    assert row_blocks > paged_blocks

    # Replica 0's staged page table, as the stager declares it.
    declared = mgr._inputs._stager._slots[f"0/{attn_id}"].descriptor
    assert declared.max_shape == (
        max_batch_size,
        padded_lut_cols(1),
    )


@pytest.mark.parametrize("max_seq_len", [1024, 1025])
@pytest.mark.parametrize("speculative_method", [None, "mtp"])
def test_quantized_lut_staging_uses_logical_sequence_pages(
    max_seq_len: int, speculative_method: SpeculativeMethod | None
) -> None:
    """Bounds target/draft scale LUTs and stages the capture boundary."""
    params = MultiKVCacheParams.from_params(
        {
            name: MHAKVCacheParams(
                dtype=DType.float8_e4m3fn,
                num_layers=layers,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                devices=[DeviceRef.CPU()],
                kvcache_quant_config=KVCacheQuantizationConfig(),
                speculative_method=speculative_method,
                num_draft_tokens=5 if speculative_method else 0,
            )
            for name, layers in (("target", 8), ("draft", 1))
        }
    )
    manager = JengaKVCacheManager.create(
        params=params,
        available_bytes=16 * 1024**2,
        max_batch_size=32,
        max_seq_len=max_seq_len,
    )
    capture_length = max_seq_len + spec_decode_cache_slack(params)
    logical_pages = (capture_length + 127) // 128
    for leaf_id in params.leaves():
        slot = manager._inputs._stager._slots[f"0/{leaf_id}"]
        assert slot.descriptor.max_shape == (32, padded_lut_cols(logical_pages))
        assert slot.descriptor.nbytes < 8192
    # The physical scale-page capacity must be much wider than a logical row.
    scale_id = next(key for key in params.leaves() if key.endswith("/scales"))
    assert (
        manager._leaf_infos[scale_id].ratio * manager._num_huge_blocks
        > 100 * logical_pages
    )

    ctx = make_ctx(max_seq_len)
    manager.claim(ctx)
    manager.alloc(ctx)
    manager.runtime_inputs([[ctx]], max_cache_length=capture_length)
    arenas = {slot.arena for slot in manager._inputs._stager._slots.values()}
    buffers = {arena: arena._device for arena in arenas}
    manager.runtime_inputs([[ctx]], max_cache_length=capture_length)
    assert all(arena._device is buffers[arena] for arena in arenas)


def test_windowed_lut_staging_can_exceed_physical_page_count() -> None:
    """Keeps absolute sequence columns even when only a short window is held."""
    params = make_leaf(n_kv_heads=1, page_size=128, window_size=256)
    page_bytes = next(iter(params.leaves().values())).bytes_per_page
    manager = JengaKVCacheManager.create(
        params=params,
        available_bytes=8 * page_bytes,
        max_batch_size=1,
        max_seq_len=4096,
        # The prefill chunks below are 256 tokens, so say so: the create
        # guard counts the running chunk's pages on top of the window
        # (3 window pages + 2 chunk pages, well under the pool), which
        # still leaves the 32-column LUT staging far past the pool's 8
        # pages.
        max_num_input_tokens=256,
    )
    ctx = make_ctx(4096)
    manager.claim(ctx)
    while ctx.tokens.active_length > 256:
        ctx.tokens.chunk(256)
        manager.alloc(ctx)
        manager.runtime_inputs([[ctx]], max_cache_length=4096)
        ctx.update(42)
        manager.step(ctx)
    manager.alloc(ctx)
    manager.runtime_inputs([[ctx]], max_cache_length=4096)


def test_a_connector_keeps_the_sliding_window_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tiered connector serves windowed groups, so the pool keeps them.

    Flattening them to full would make the windowed leaf hold a page for every
    token of the request, which is the whole cost the window exists to avoid.
    """
    monkeypatch.setattr(
        jenga_mod, "create_connector", lambda **kwargs: NullConnector()
    )
    connector_config = KVConnectorConfig(
        type=KVConnectorType.rust_tiered, host_offload_max_gb=1.0
    )
    leaves = {
        SLIDING: make_leaf(n_kv_heads=1, window_size=4),
        FULL: make_leaf(n_kv_heads=3),
    }
    for leaf in leaves.values():
        leaf.enable_prefix_caching = True
        leaf.kv_connector_config = connector_config
    mgr = create_manager(
        MultiKVCacheParams.from_params(leaves),
        num_huge_blocks=16,
        max_batch_size=4,
    )

    # One coordinator per leaf, so the keys are leaf ids; what this pins is
    # that the connector did not collapse the windowed leaf into the full one.
    assert {group.group_id for group in mgr.groups.values()} == {
        KVCacheGroupId("sliding_window", 4),
        KVCacheGroupId.full(),
    }


def test_a_connector_beside_a_state_is_handed_the_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The connector is handed the state leaf and its pages."""
    seen: dict[str, object] = {}

    def fake_create_connector(**kwargs: object) -> NullConnector:
        seen.update(kwargs)
        return NullConnector()

    monkeypatch.setattr(jenga_mod, "create_connector", fake_create_connector)
    attn = make_leaf(n_kv_heads=1, page_size=4)
    attn.enable_prefix_caching = True
    attn.kv_connector_config = KVConnectorConfig(
        type=KVConnectorType.tiered, host_offload_max_gb=1.0
    )
    state = RecurrentStateParams(
        devices=attn.devices,
        data_parallel_degree=attn.data_parallel_degree,
        regions=(
            RecurrentStateRegion(
                leaf_id="lin/conv",
                num_layers=1,
                row_shape=(4,),
                dtype=DType.float32,
            ),
        ),
    )
    params = MultiKVCacheParams.from_params({"attn": attn, "state": state})

    mgr = create_manager(params, num_huge_blocks=16, max_batch_size=4)

    assert mgr._connector is not None
    leaves = seen["leaves"]
    assert isinstance(leaves, dict)
    assert leaves["lin/conv"].is_recurrent()
    memory = seen["replica_kv_memory"]
    assert isinstance(memory, list)
    assert "lin/conv" in memory[0], "the state pool is not offload-ready"


def _run_once(mgr: JengaKVCacheManager, ctx: TextContext) -> None:
    """Drives one request through a forward, so its blocks commit."""
    mgr.claim(ctx)
    mgr.alloc(ctx)
    mgr.runtime_inputs([[ctx]])
    ctx.update(42)
    mgr.step(ctx)


def _run_until_committed(
    mgr: JengaKVCacheManager, ctx: TextContext, steps: int = 4
) -> None:
    """Drives a request until a checkpoint's boundary can be committed.

    A checkpoint's boundary ends on a token that forward produced, so the hash
    chain reaches it a step or more later.

    The cut to that boundary stands in for the scheduler.
    """
    mgr.claim(ctx)
    align = mgr.chunk_alignment_tokens
    for _ in range(steps):
        if align:
            end = ctx.tokens.processed_length + ctx.tokens.active_length
            cut = end - (end % align) - ctx.tokens.processed_length
            if 0 < cut < ctx.tokens.active_length:
                ctx.tokens.chunk(cut)
        mgr.alloc(ctx)
        mgr.runtime_inputs([[ctx]])
        ctx.update(42)
        mgr.step(ctx)


def test_a_hybrid_tree_still_serves_a_prefix_hit() -> None:
    """The state child must not cost the attention children their reuse.

    A tree that publishes no checkpoint silently serves 0%: correct output,
    no reuse, and nothing in a correctness eval to show for it.
    """
    mgr = make_recurrent_manager(num_huge_blocks=400)
    assert any(group.group_id.is_recurrent() for group in mgr.groups.values())

    first = make_ctx(33)
    _run_until_committed(mgr, first)

    second = make_ctx(33)
    mgr.claim(second)
    mgr.alloc(second)
    assert second.tokens.processed_length > 0, (
        "the second request reused nothing; a hybrid cache published no"
        " state checkpoint, so every prefix hit was capped to zero"
    )


def test_the_state_does_not_change_what_attention_reuses() -> None:
    """Same prompt, with and without a state, reuses the same tokens."""
    leaf = make_leaf(n_kv_heads=1, page_size=4)
    leaf.enable_prefix_caching = True
    plain = MultiKVCacheParams.from_params({"attn": leaf})

    reused: list[int] = []
    for mgr in (
        create_manager(
            plain, num_huge_blocks=400, max_batch_size=4, max_seq_len=64
        ),
        make_recurrent_manager(num_huge_blocks=400),
    ):
        _run_until_committed(mgr, make_ctx(33))
        follower = make_ctx(33)
        mgr.claim(follower)
        mgr.alloc(follower)
        reused.append(follower.tokens.processed_length)

    assert reused[0] == reused[1] > 0, (
        f"attention-only reused {reused[0]} tokens but the hybrid tree reused"
        f" {reused[1]}"
    )


# ===--------------------------------------------------------------------=== #
# max_seq_len startup validation
# ===--------------------------------------------------------------------=== #


def test_create_rejects_oversized_max_seq_len() -> None:
    params = make_leaf(n_kv_heads=1, page_size=128)
    huge_page_bytes = next(iter(params.leaves().values())).bytes_per_page
    with pytest.raises(RuntimeError, match="max sequence length"):
        JengaKVCacheManager.create(
            params=params,
            available_bytes=2 * huge_page_bytes,
            max_batch_size=1,
            max_seq_len=10_000,
        )


def test_create_accepts_max_seq_len_that_fits() -> None:
    params = make_leaf(n_kv_heads=1, page_size=128)
    huge_page_bytes = next(iter(params.leaves().values())).bytes_per_page
    manager = JengaKVCacheManager.create(
        params=params,
        available_bytes=40 * huge_page_bytes,
        max_batch_size=8,
        max_seq_len=128,
    )
    assert manager.effective_max_seq_length is not None


def test_kv_budget_is_split_across_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``available_bytes`` is the KV budget across all devices; each device
    slab must not be that full amount. Memory estimation sums free memory
    across GPUs, then Jenga used to size every ``Buffer.zeros`` from that
    total.
    """
    params = make_leaf(n_kv_heads=1, data_parallel_degree=2)
    huge_page_bytes = next(iter(params.leaves().values())).bytes_per_page
    allocated_shapes: list[tuple[int, ...]] = []
    real_zeros = jenga_mod.Buffer.zeros

    def spy_zeros(
        shape: Sequence[int],
        dtype: DType,
        device: Device | None = None,
        usage: Usage = Usage.DEFAULT,
    ) -> Buffer:
        allocated_shapes.append(tuple(int(dim) for dim in shape))
        return real_zeros(shape=shape, dtype=dtype, device=device, usage=usage)

    monkeypatch.setattr(jenga_mod.Buffer, "zeros", spy_zeros)

    total_huge_blocks = 8
    mgr = JengaKVCacheManager.create(
        params=params,
        available_bytes=total_huge_blocks * huge_page_bytes,
        max_batch_size=8,
        max_seq_len=1,
    )
    per_device_huge_blocks = total_huge_blocks // 2
    assert mgr._num_huge_blocks == per_device_huge_blocks
    expected = (per_device_huge_blocks, huge_page_bytes)
    assert allocated_shapes == [expected, expected]


def test_tp_huge_pages_use_per_device_page_size() -> None:
    """A leaf reports what one device holds, and a slab is one device's.

    So the budget the pool tiles is that page times the devices sharing it,
    and the count it reaches is the pages one device was given.
    """
    params = make_leaf(n_kv_heads=2, data_parallel_degree=1, n_devices=2)
    assert params.tensor_parallel_degree == 2
    per_device_page = next(iter(params.leaves().values())).bytes_per_page
    mgr = JengaKVCacheManager.create(
        params=params,
        available_bytes=8 * per_device_page * 2,
        max_batch_size=8,
        max_seq_len=1,
    )
    assert mgr._num_huge_blocks == 8


def test_mixed_dp_tp_splits_budget_and_uses_per_device_pages() -> None:
    params = make_leaf(n_kv_heads=2, data_parallel_degree=2, n_devices=4)
    assert params.tensor_parallel_degree == 2
    per_device_page = next(iter(params.leaves().values())).bytes_per_page
    mgr = JengaKVCacheManager.create(
        params=params,
        available_bytes=8 * per_device_page * 4,
        max_batch_size=8,
        max_seq_len=1,
    )
    assert mgr._num_huge_blocks == 8


def _state_blocks_held(
    mgr: JengaKVCacheManager, ctx: TextContext
) -> dict[str, int]:
    """Returns the blocks each state leaf holds for this request."""
    return {
        group.leaf_id: sum(
            1
            for block in group.rows[ctx.request_id][group.leaf_id]
            if not block.is_null
        )
        for group in mgr.groups.values()
        if isinstance(group, RecurrentKVGroupCoordinator)
    }


def test_no_rotation_is_prepared_when_nothing_can_publish() -> None:
    """Checks a request holds one block per state leaf with caching off."""
    mgr = make_recurrent_manager(num_huge_blocks=400, caching=False)
    ctx = make_ctx(4)
    _run_until_committed(mgr, ctx, steps=12)

    held = _state_blocks_held(mgr, ctx)
    assert held, "the manager has no recurrent leaf"
    assert not mgr.pools[0].prefix_caches[STATE_LEAF], (
        "a checkpoint was published with prefix caching off"
    )
    assert held == dict.fromkeys(held, 1), (
        f"a request holds more than one block per state leaf, got {held}"
    )


def test_a_rotation_is_still_prepared_when_caching_is_on() -> None:
    """Checks the caching-on path still publishes a checkpoint."""
    mgr = make_recurrent_manager(num_huge_blocks=400, caching=True)
    ctx = make_ctx(4)
    _run_until_committed(mgr, ctx, steps=12)

    assert mgr.pools[0].prefix_caches[STATE_LEAF], (
        "no checkpoint was published with prefix caching on"
    )


def test_an_unpublishable_boundary_needs_no_chunk_alignment() -> None:
    """Checks the chunk alignment is asked for only with caching on."""
    on = make_recurrent_manager(num_huge_blocks=400, page_size=4)
    off = make_recurrent_manager(
        num_huge_blocks=400, page_size=4, caching=False
    )

    assert on.chunk_alignment_tokens == 4
    assert off.chunk_alignment_tokens == 0


def test_an_attention_only_tree_asks_for_no_alignment_either_way() -> None:
    """Checks an attention-only tree asks for no alignment either way."""
    for caching in (True, False):
        leaf = make_leaf(n_kv_heads=1, page_size=4)
        leaf.enable_prefix_caching = caching
        mgr = create_manager(
            MultiKVCacheParams.from_params({"attn": leaf}),
            num_huge_blocks=400,
            max_batch_size=4,
        )
        assert mgr.chunk_alignment_tokens == 0


# ===--------------------------------------------------------------------=== #
# Sizing a slab for a full batch
# ===--------------------------------------------------------------------=== #

PLENTY = 1 << 30
SCRATCH_LEAF = "lin/ring"


def make_budget_params(*, caching: bool) -> MultiKVCacheParams:
    """An attention leaf beside a state and a scratch leaf."""
    attn = make_leaf(n_kv_heads=1, page_size=4)
    attn.enable_prefix_caching = caching
    state = RecurrentStateParams(
        devices=attn.devices,
        data_parallel_degree=attn.data_parallel_degree,
        regions=(
            RecurrentStateRegion(
                leaf_id=STATE_LEAF,
                num_layers=1,
                row_shape=(4,),
                dtype=DType.float32,
            ),
            RecurrentStateRegion(
                leaf_id=SCRATCH_LEAF,
                num_layers=1,
                row_shape=(4,),
                dtype=DType.float32,
                scratch=True,
            ),
        ),
    )
    return MultiKVCacheParams.from_params({"attn": attn, "state": state})


@pytest.mark.parametrize("caching", [True, False])
def test_a_slab_of_memory_size_admits_the_batch_it_was_sized_for(
    caching: bool,
) -> None:
    """Checks the size holds every leaf of a full batch, states included."""
    params = make_budget_params(caching=caching)
    max_batch_size = 4
    size = JengaKVCacheManager.memory_size(
        params, PLENTY, max_batch_size=max_batch_size, max_seq_len=16
    )
    assert size < PLENTY, "the batch must bind before the budget does"

    mgr = JengaKVCacheManager.create(
        params=params,
        available_bytes=size,
        max_batch_size=max_batch_size,
        max_seq_len=16,
    )
    for _ in range(max_batch_size):
        ctx = make_ctx(16)
        mgr.claim(ctx)
        mgr.alloc(ctx)


def test_memory_size_counts_the_states() -> None:
    """Checks the state and scratch leaves cost the slab more than attention."""
    params = make_budget_params(caching=True)
    attn = params.children["attn"]
    assert isinstance(attn, MHAKVCacheParams)

    def size(p: KVCacheParamInterface) -> int:
        return JengaKVCacheManager.memory_size(
            p, PLENTY, max_batch_size=4, max_seq_len=16
        )

    assert size(params) > size(attn)


def test_memory_size_never_exceeds_the_budget() -> None:
    """Checks a batch too big for the budget gets the whole budget."""
    params = make_budget_params(caching=True)
    small = JengaKVCacheManager.memory_size(
        params, PLENTY, max_batch_size=1, max_seq_len=4
    )

    assert (
        JengaKVCacheManager.memory_size(
            params, small, max_batch_size=64, max_seq_len=4096
        )
        == small
    )


def test_memory_size_raises_when_the_budget_holds_no_block() -> None:
    params = make_budget_params(caching=True)

    with pytest.raises(RuntimeError, match="Insufficient cache memory"):
        JengaKVCacheManager.memory_size(
            params, 1, max_batch_size=1, max_seq_len=4
        )


def test_derived_row_state_matches_a_full_walk_of_the_rows() -> None:
    """The block ids a forward reads and the commit scan start are cached.

    Two requests with the same prompt run side by side, so the second finds
    each of its blocks already published and swaps in the first's twin. That,
    the window sliding and the checkpoints moving must all leave the ids the
    forward reads equal to a fresh walk of the rows, and must leave no
    committable block behind what the commit scan skips.
    """
    full = make_leaf(n_kv_heads=1, page_size=4)
    sliding = make_leaf(n_kv_heads=1, page_size=4, window_size=8)
    for leaf in (full, sliding):
        leaf.enable_prefix_caching = True
    state = RecurrentStateParams(
        devices=full.devices,
        data_parallel_degree=1,
        regions=(
            RecurrentStateRegion(
                leaf_id=STATE_LEAF,
                num_layers=1,
                row_shape=(4,),
                dtype=DType.float32,
            ),
        ),
    )
    params = MultiKVCacheParams.from_params(
        {"full": full, "sliding": sliding, "state": state}
    )
    mgr = create_manager(params, 400, 4, max_seq_len=64)
    ctxs = [make_ctx(num_tokens=18), make_ctx(num_tokens=18)]
    for ctx in ctxs:
        mgr.claim(ctx)

    for _ in range(14):
        for ctx in ctxs:
            mgr.alloc(ctx)
        mgr.runtime_inputs([ctxs])
        for ctx in ctxs:
            ctx.update(7)
            mgr.step(ctx)

        for ctx in ctxs:
            filled = mgr._num_filled_blocks(ctx)
            for group in mgr._groups.values():
                row = group.rows[ctx.request_id][group.leaf_id]
                assert not any(
                    group._is_committable(ctx.request_id, row, idx)
                    for idx in range(min(filled, len(row)))
                ), f"{group.leaf_id} left a block unpublished"
                if group.group_id.is_recurrent():
                    continue
                (plan,) = group.forward_blocks([ctx], [len(row)])[group.leaf_id]
                assert list(plan) == [block.bid for block in row]


def make_padded_params() -> MultiKVCacheParams:
    """A 512 B packed leaf, and a 248 B one the pool pads to 256 B under a
    1 KiB huge block ceiling."""

    def leaf(head_dim: int, stride_alignment: int | None) -> MHAKVCacheParams:
        return MHAKVCacheParams(
            dtype=DType.float32,
            num_layers=1,
            n_kv_heads=1,
            head_dim=head_dim,
            page_size=1,
            devices=[DeviceRef.CPU()],
            stride_alignment=stride_alignment,
        )

    return MultiKVCacheParams.from_params(
        {"packed": leaf(64, None), "strided": leaf(31, 16)}
    )


def test_a_padded_leaf_binds_its_packed_alias_and_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the opted-in leaf pads, and it binds a contiguous alias with the
    padded stride beside it, since model execution rejects strided inputs."""
    monkeypatch.setattr(jenga_block_pool, "_MAX_HUGE_PAGE_BYTES", 1024)
    mgr = JengaKVCacheManager.create(
        params=make_padded_params(),
        available_bytes=16 * 512,
        max_batch_size=4,
        max_seq_len=4,
    )
    ctx = make_ctx(num_tokens=3)
    mgr.claim(ctx)
    mgr.alloc(ctx)

    inputs = mgr.runtime_inputs([[ctx]])

    assert isinstance(inputs, dict)
    strides: dict[str, list[int]] = {}
    for child, child_inputs in inputs.items():
        assert isinstance(child_inputs, tuple)
        (device_inputs,) = child_inputs
        assert isinstance(device_inputs, KVCacheInputsPerDevice)
        assert device_inputs.kv_blocks.is_contiguous
        strides[child] = device_inputs.page_stride.to_numpy().tolist()
    # 256 B of float32 between pages; -1 is the packed sentinel.
    assert strides == {"packed": [-1], "strided": [64]}


@pytest.mark.parametrize("replicas,shards", [(1, 1), (2, 2)])
def test_retyping_wipes_whole_huge_block_on_every_replica_shard(
    replicas: int, shards: int
) -> None:
    params = MultiKVCacheParams.from_params(
        {
            name: make_leaf(
                n_kv_heads=heads * shards,
                dtype=DType.bfloat16 if name == FULL else DType.float8_e4m3fn,
                data_parallel_degree=replicas,
                n_devices=replicas * shards,
            )
            for name, heads in ((FULL, 3), (SLIDING, 1))
        }
    )
    manager = create_manager(params, 3, 1, max_seq_len=1)
    leaves = list(params.leaves())
    old_leaf, new_leaf = leaves
    # Occupy the rest of the new leaf's pinned huge block and the one huge
    # block left, so the next new-leaf page must retype it.
    for replica, pool in enumerate(manager.pools):
        for _ in range(pool.cache_ratios[new_leaf] - 1):
            manager.allocate_block(replica, new_leaf)
        old = [manager.allocate_block(replica, old_leaf)]
        buffers = (
            manager.get_device_buffer(replica).to_memory()[old_leaf].buffers
        )
        for buf in buffers:
            # 0x7F7F is finite BF16; its bytes are NaNs as FP8 e4m3fn.
            buf.memset(0x7F)
        for block in old:
            pool.free_block(block)
        new = manager.allocate_block(replica, new_leaf)
        huge_bid = new.bid // pool.cache_ratios[new_leaf]
        for buf in buffers:
            raw = buf.view(DType.uint8)
            huge_bytes = raw.num_elements // pool.num_huge_blocks
            flat = raw.view(DType.uint8, (raw.num_elements,))
            data = flat.to_numpy()
            np.testing.assert_array_equal(
                data[huge_bid * huge_bytes : (huge_bid + 1) * huge_bytes], 0
            )
            np.testing.assert_array_equal(data[:huge_bytes], 0x7F)
            other_bid = 3 - huge_bid
            np.testing.assert_array_equal(
                data[other_bid * huge_bytes : (other_bid + 1) * huge_bytes],
                0x7F,
            )
            # A same-type allocation must preserve the first little page.
            flat[huge_bid * huge_bytes : (huge_bid + 1) * huge_bytes].memset(
                0x55
            )
        manager.allocate_block(replica, new_leaf)
        for buf in buffers:
            data = (
                buf.view(DType.uint8)
                .to_numpy()
                .reshape(pool.num_huge_blocks, -1)
            )
            np.testing.assert_array_equal(data[huge_bid], 0x55)


@pytest.mark.parametrize("kind", ["full", "sliding", "recurrent", "scratch"])
def test_every_coordinator_initializes_retyped_memory(kind: str) -> None:
    if kind in ("full", "sliding"):
        params = MultiKVCacheParams.from_params(
            {
                FULL: make_leaf(n_kv_heads=3),
                SLIDING: make_leaf(n_kv_heads=1, window_size=4),
            }
        )
        manager = create_manager(params, 4, 1, max_seq_len=1)
        target = next(
            g
            for g in manager.groups.values()
            if (
                g.group_id.is_sliding_window()
                if kind == "sliding"
                else g.group_id.is_full()
            )
        )
    else:
        manager = create_manager(
            make_budget_params(caching=True), 5, 1, max_seq_len=1
        )
        target = next(
            g
            for g in manager.groups.values()
            if (
                g.group_id.is_scratch()
                if kind == "scratch"
                else g.group_id.is_recurrent()
            )
        )
    pool = manager.pools[0]
    old_leaf = next(
        leaf for leaf in pool.cache_ratios if leaf != target.leaf_id
    )
    # Hold the rest of the target's pinned huge block, so its next page has to
    # come from a huge block the old leaf held.
    for _ in range(pool.cache_ratios[target.leaf_id] - 1):
        manager.allocate_block(0, target.leaf_id)
    old = []
    with pytest.raises(InsufficientBlocksError):
        while True:
            old.append(manager.allocate_block(0, old_leaf))
    for slab in manager._replica_slabs[0]:
        slab.memset(0x7F)
    for block in old:
        pool.free_block(block)
    ctx = make_ctx(1)
    target.claim(ctx.request_id)
    target.grow(ctx.request_id, 1, 0, allocation_owner=manager)
    for block in target.rows[ctx.request_id][target.leaf_id]:
        if not block.is_null:
            huge_bid = block.bid // pool.cache_ratios[target.leaf_id]
            for slab in manager._replica_slabs[0]:
                np.testing.assert_array_equal(slab[huge_bid, :].to_numpy(), 0)


def _metric_counts(mgr: JengaKVCacheManager) -> tuple[int, int, int]:
    m = mgr.get_metrics_aggregated()
    return (m.input_tokens, m.cache_tokens, m.prompt_tokens)


def test_failed_allocs_do_not_count_the_prompt() -> None:
    """A request that hits InsufficientBlocksError is retried; each attempt
    must not add its prompt to input_tokens."""
    mgr = make_single_leaf_manager(num_huge_blocks=6)
    held = make_ctx(num_tokens=4)
    mgr.claim(held)
    mgr.alloc(held)
    waiting = make_ctx(num_tokens=3)
    mgr.claim(waiting)
    for _ in range(5):
        with pytest.raises(InsufficientBlocksError):
            mgr.alloc(waiting)
    assert _metric_counts(mgr) == (4, 0, 4)

    mgr.release(held)
    mgr.alloc(waiting)
    assert _metric_counts(mgr) == (7, 0, 7)
