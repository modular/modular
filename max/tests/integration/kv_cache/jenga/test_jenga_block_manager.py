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
"""Tests for the Jenga block manager."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest
from max._kv_core import longest_joint_prefix_hit
from max.driver import Buffer
from max.nn.kv_cache import KVCacheGroupId, PagedKVLeafRegion
from max.nn.kv_cache.cache_params import KVCacheMemory
from max.nn.kv_cache.metrics import KVCacheMetrics
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.kv_cache import InsufficientBlocksError
from max.pipelines.kv_cache.kv_connector import BlockCount, KVConnector
from max.pipelines.kv_cache.paged_kv_cache import jenga_block_manager
from max.pipelines.kv_cache.paged_kv_cache._common import PrefixCacheHits
from max.pipelines.kv_cache.paged_kv_cache.jenga_block_manager import (
    JengaBlockManager,
    KVLeafInfo,
    _PageCopy,
    create_groups,
    create_pools,
)
from max.pipelines.request.base import RequestID

FULL = "full"
VALUES = "values"
SCALES = "scales"
SLIDING = "sliding"


def full(ratio: int = 1) -> KVLeafInfo:
    return KVLeafInfo(ratio, KVCacheGroupId.full())


def sliding(ratio: int = 1, window: int = 10) -> KVLeafInfo:
    """A windowed cache holding ``ceildiv(window - 1, block_size)`` blocks.

    The query token takes one of the window's slots, so only ``window - 1``
    earlier tokens have to stay resident.
    """
    return KVLeafInfo(ratio, KVCacheGroupId("sliding_window", window))


def make_manager(
    leaf_infos: Mapping[str, KVLeafInfo],
    num_huge_blocks: int = 999,
    *,
    block_size: int = 1,
    enable_prefix_caching: bool = False,
    num_replicas: int = 1,
    max_num_input_tokens: int | None = None,
    num_draft_tokens: int = 0,
    num_draft_tokens_per_step: int = 0,
    connector: KVConnector | None = None,
    replica_kv_memory: Sequence[Mapping[str, KVCacheMemory]] | None = None,
    enable_dp_cross_replica_prefix_copy: bool = True,
) -> JengaBlockManager:
    pools = create_pools(leaf_infos, num_huge_blocks, num_replicas)
    return JengaBlockManager(
        pools=pools,
        groups=create_groups(
            leaf_infos,
            pools,
            block_size,
            enable_prefix_caching=enable_prefix_caching,
        ),
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        max_num_input_tokens=max_num_input_tokens,
        num_draft_tokens=num_draft_tokens,
        num_draft_tokens_per_step=num_draft_tokens_per_step,
        connector=connector,
        replica_kv_memory=replica_kv_memory,
        enable_dp_cross_replica_prefix_copy=enable_dp_cross_replica_prefix_copy,
        leaves={
            leaf_id: PagedKVLeafRegion(
                leaf_id=leaf_id,
                group_id=info.group_id,
                bytes_per_page=1,
                page_size=block_size,
            )
            for leaf_id, info in leaf_infos.items()
        },
    )


def page_byte(replica: int, leaf_no: int, shard: int, page: int) -> int:
    """A byte value unique to one page of the fixture below."""
    return replica * 64 + leaf_no * 16 + shard * 4 + page


def make_replica_kv_memory(
    leaf_ids: Sequence[str],
    num_replicas: int = 2,
    *,
    num_pages: int = 4,
    bytes_per_page: int = 8,
    num_shards: int = 1,
) -> list[dict[str, KVCacheMemory]]:
    """One CPU-backed memory unit per leaf per replica.

    Each page is filled with its own :func:`page_byte`, so a copy landing
    from the wrong replica, leaf, shard or page is visible.
    """
    memory: list[dict[str, KVCacheMemory]] = []
    for replica in range(num_replicas):
        units: dict[str, KVCacheMemory] = {}
        for leaf_no, leaf_id in enumerate(leaf_ids):
            buffers = []
            for shard in range(num_shards):
                arr = np.zeros((num_pages, bytes_per_page), dtype=np.uint8)
                for page in range(num_pages):
                    arr[page, :] = page_byte(replica, leaf_no, shard, page)
                buffers.append(Buffer.from_numpy(arr))
            units[leaf_id] = KVCacheMemory(replicated=False, buffers=buffers)
        memory.append(units)
    return memory


def commit_hashes(
    bm: JengaBlockManager,
    leaf_ids: Sequence[str],
    hashes: Sequence[bytes],
    replica_idx: int,
    release: bool = False,
) -> None:
    """Commits one block per hash into each leaf's cache on one replica.

    ``release`` drops the reference afterwards, leaving the blocks committed
    but unreferenced -- what a finished request leaves behind, and the state
    in which a later allocation may evict them.
    """
    pool = bm.pools[replica_idx]
    for block_hash in hashes:
        for leaf_id in leaf_ids:
            block = pool.alloc_block(leaf_id)
            pool.commit_into_prefix_cache(block_hash, block)
            if release:
                pool.free_block(block)


def make_ctx(num_tokens: int) -> TextContext:
    """Returns a request whose prompt is ``num_tokens`` distinct tokens."""
    return TextContext(
        request_id=RequestID(),
        max_length=4096,
        tokens=TokenBuffer(np.arange(num_tokens, dtype=np.int64)),
    )


def make_ctx_with_tokens(tokens: Sequence[int]) -> TextContext:
    return TextContext(
        request_id=RequestID(),
        max_length=4096,
        tokens=TokenBuffer(np.array(tokens, dtype=np.int64)),
    )


def decode(bm: JengaBlockManager, ctx: TextContext, token: int = 42) -> None:
    """Runs one decode step: allocate, forward, record what it wrote."""
    bm.alloc(ctx)
    ctx.update(token)
    bm.step(ctx)


def uncommit(
    bm: JengaBlockManager, leaf_id: str, bids: set[int] | None = None
) -> None:
    """Drops pages from a leaf's prefix cache, all of them by default.

    Stands in for the eviction a busy pool would do on its own, so a test can
    pick exactly which blocks a later request finds missing.
    """
    pool = bm.pools[0]
    for block in list(pool.prefix_caches[leaf_id].values()):
        if bids is None or block.bid in bids:
            pool.uncommit_block(block)


def test_step_consumes_shared_swa_coverage_and_leaves_other_leaves_unchanged() -> (
    None
):
    bm = make_manager(
        {FULL: full(), SLIDING: sliding(window=5), VALUES: sliding(window=5)},
        block_size=4,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(24)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    # The producer must intersect all 40 trunk and 3 draft layer writes.
    layer_writes = [(8, 24)] * 42 + [(13, 24)]
    ctx.kv_cache_write_ranges[SLIDING] = (
        max(start for start, _ in layer_writes),
        min(end for _, end in layer_writes),
    )
    bm.step(ctx)

    hashes = bm._compute_hashes_for_request(ctx)
    pool = bm.pools[0]
    assert not ctx.kv_cache_write_ranges
    assert set(pool.prefix_caches[SLIDING]) == set(hashes[4:6])
    assert set(pool.prefix_caches[FULL]) == set(hashes)
    assert set(pool.prefix_caches[VALUES]) == set(hashes)

    # A subsequent missing report cannot certify newly appended SWA rows.
    decode(bm, ctx)
    decode(bm, ctx)
    decode(bm, ctx)
    decode(bm, ctx)
    hashes = bm._compute_hashes_for_request(ctx)
    assert hashes[6] not in pool.prefix_caches[SLIDING]
    assert hashes[6] in pool.prefix_caches[FULL]
    ctx.kv_cache_write_ranges[SLIDING] = (28, 28)
    bm.release(ctx)
    assert not ctx.kv_cache_write_ranges


@pytest.mark.parametrize(
    "leaf_id,write_range", [(FULL, (0, 8)), (SLIDING, (0, 9))]
)
def test_step_rejects_invalid_write_metadata_without_replaying_it(
    leaf_id: str, write_range: tuple[int, int]
) -> None:
    bm = make_manager(
        {FULL: full(), SLIDING: sliding()},
        block_size=4,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(8)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    ctx.kv_cache_write_ranges[leaf_id] = write_range
    with pytest.raises(ValueError):
        bm.step(ctx)
    assert not ctx.kv_cache_write_ranges
    assert not bm.pools[0].prefix_caches[FULL]
    assert not bm.pools[0].prefix_caches[SLIDING]


# ===--------------------------------------------------------------------=== #
# Basic Functionality
# ===--------------------------------------------------------------------=== #


def test_claim_and_alloc() -> None:
    bm = make_manager({FULL: full(ratio=1)}, block_size=1)
    ctx = make_ctx(num_tokens=3)

    bm.claim(ctx)
    bm.alloc(ctx)

    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2, 3]

    for _ in range(4):
        ctx.update(42)
    bm.alloc(ctx)

    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2, 3, 4, 5, 6, 7]


def test_release() -> None:
    # 3 of the 4 huge blocks are allocable; the 4th backs the null block.
    bm = make_manager({FULL: full(ratio=1)}, block_size=1, num_huge_blocks=4)
    ctxA = make_ctx(num_tokens=3)
    ctxB = make_ctx(num_tokens=3)

    # Allocate blocks for A
    bm.claim(ctxA)
    bm.alloc(ctxA)
    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3]

    # No blocks left for B
    assert bm.huge_block_count().free == 0
    bm.claim(ctxB)
    with pytest.raises(InsufficientBlocksError):
        bm.alloc(ctxB)

    # Once we release A, there is space recovered
    bm.release(ctxA)
    assert bm.huge_block_count().free == 3

    # Allocate blocks for B. A's blocks were never committed, so each release
    # puts one at the *front* of the free list -- releasing tail first (3,
    # then 2, then 1) hands them back out in 1, 2, 3 order.
    bm.alloc(ctxB)
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [1, 2, 3]


def test_release_recycles_the_tail_first() -> None:
    """A released request's tail blocks are the first to be reused.

    Whoever shares this request's prefix wants its head, so the head has to be
    the last thing overwritten. That ordering is what makes the pool's reuse
    order least-recently-useful rather than arbitrary.
    """
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=5,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=4)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3, 4]
    bm.release(ctxA)

    # An unrelated request takes A's last two blocks, evicting what they held.
    ctxB = make_ctx_with_tokens([99, 98])
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [4, 3]

    # A's first block was the last to be overwritten, so it is still there for
    # a request that shares its prefix.
    ctxC = make_ctx(num_tokens=2)
    bm.claim(ctxC)
    bm.alloc(ctxC)
    assert bm.get_req_blocks_per_leaf(ctxC)[FULL] == [1, 2]
    assert ctxC.tokens.processed_length == 1


def test_ratio() -> None:
    bm = make_manager({FULL: full(ratio=3)}, block_size=1, num_huge_blocks=10)
    ctx = make_ctx(num_tokens=3)

    bm.claim(ctx)
    # 1 of the 10 huge blocks is pinned by the leaf's null block.
    assert bm.huge_block_count().free == 9
    bm.alloc(ctx)
    # The rest of the pinned huge block goes first, then 1 more huge block.
    assert bm.huge_block_count().free == 8

    # With ratio 3, the null block is 0 and its huge block holds 1 and 2.
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2, 3]


def test_block_size() -> None:
    bm = make_manager({FULL: full(ratio=1)}, block_size=4)
    ctx = make_ctx(num_tokens=3)

    # Need 1 block to hold 3 tokens.
    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1]

    # 4 tokens still fits in 1 block.
    ctx.update(42)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1]

    # 5 tokens needs 2 blocks.
    ctx.update(42)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2]


def test_huge_block_shared_by_different_req() -> None:
    bm = make_manager({FULL: full(ratio=3)}, block_size=1, num_huge_blocks=4)
    ctxA = make_ctx(num_tokens=4)
    ctxB = make_ctx(num_tokens=5)

    bm.claim(ctxA)
    bm.claim(ctxB)

    # Notice that huge_page=1 corresponds to little_pages=3,4,5 and they are
    # split between the two requests.
    assert bm.huge_block_count().free == 3
    bm.alloc(ctxA)
    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3, 4]
    assert bm.huge_block_count().free == 2
    bm.alloc(ctxB)
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [5, 6, 7, 8, 9]
    assert bm.huge_block_count().free == 0


def test_little_block_cannot_be_shared_by_different_req() -> None:
    # 3 blocks of 10 tokens each is enough for 30 tokens
    bm = make_manager({FULL: full(ratio=1)}, block_size=10, num_huge_blocks=4)

    # 10 + 20 = 30 tokens is ok
    # ctxA gets 1 block, ctxB gets 2 blocks
    ctxA = make_ctx(num_tokens=10)
    ctxB = make_ctx(num_tokens=20)
    bm.claim(ctxA)
    bm.claim(ctxB)
    bm.alloc(ctxA)
    bm.alloc(ctxB)
    bm.release(ctxA)
    bm.release(ctxB)

    # 15 + 15 = 30 tokens is not ok
    # ctxA gets 2 blocks, ctxB needs another 2 blocks
    ctxA = make_ctx(num_tokens=15)
    ctxB = make_ctx(num_tokens=15)
    bm.claim(ctxA)
    bm.claim(ctxB)
    bm.alloc(ctxA)
    with pytest.raises(InsufficientBlocksError):
        bm.alloc(ctxB)
    assert bm.huge_block_count().free == 1
    # A's blocks are 2 and 3, not 1 and 2: the round above released its blocks
    # tail first (3, then 2, then 1), and each release puts an uncommitted
    # block at the *front* of the free list, so the pool hands them back out
    # in 2, 3, 1 order.
    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [2, 3]
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == []


def test_oom() -> None:
    # We can fit 5*(2*4-1) = 35 tokens: the null block takes one page.
    bm = make_manager({FULL: full(ratio=2)}, block_size=5, num_huge_blocks=4)

    # 35 tokens is ok
    ctx = make_ctx(num_tokens=35)
    bm.claim(ctx)
    bm.alloc(ctx)
    bm.release(ctx)

    # 36 tokens is unsatisfiable
    ctx = make_ctx(num_tokens=36)
    bm.claim(ctx)
    with pytest.raises(InsufficientBlocksError):
        bm.alloc(ctx)


def test_dont_double_claim() -> None:
    bm = make_manager({FULL: full()})
    ctx = make_ctx(num_tokens=3)

    bm.claim(ctx)
    with pytest.raises(ValueError, match="Request is already claimed"):
        bm.claim(ctx)


def test_dont_use_req_before_claim() -> None:
    bm = make_manager({FULL: full()})
    ctx = make_ctx(num_tokens=3)
    with pytest.raises(ValueError, match="Request is not claimed"):
        bm.get_req_blocks_per_leaf(ctx)
    with pytest.raises(ValueError, match="Request is not claimed"):
        bm.alloc(ctx)
    with pytest.raises(ValueError, match="Request is not claimed"):
        bm.step(ctx)
    with pytest.raises(ValueError, match="Request is not claimed"):
        bm.release(ctx)


def test_chunked_prefill() -> None:
    bm = make_manager({FULL: full(ratio=1)}, block_size=1, num_huge_blocks=10)
    ctx = make_ctx(num_tokens=6)
    bm.claim(ctx)

    # Each forward covers 2 tokens, so the request only ever holds the blocks
    # the forwards so far have needed, not the whole prompt's worth.
    ctx.tokens.chunk(2)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2]
    ctx.update(42)
    bm.step(ctx)

    ctx.tokens.chunk(2)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2, 3, 4]
    ctx.update(42)
    bm.step(ctx)

    # The last chunk needs no trimming: 2 tokens are left.
    assert ctx.tokens.active_length == 2
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[FULL] == [1, 2, 3, 4, 5, 6]


# ===--------------------------------------------------------------------=== #
# Different Ratios
# ===--------------------------------------------------------------------=== #


def test_values_and_scales() -> None:
    # Each huge page has either 1 value or 10 scales.
    bm = make_manager(
        {VALUES: full(ratio=1), SCALES: full(ratio=10)},
        block_size=1,
        num_huge_blocks=4,
    )

    # We can fit two requests with 1 token
    # huge_page=0 pins values' null block, huge_page=1 scales' (null 10), and
    # huge_pages 2 and 3 go to values.
    assert bm.huge_block_count().free == 2
    # little_block_count's total is fixed by the 4 huge blocks' ratio-converted
    # capacity; free shrinks as requests claim blocks.
    assert bm.little_block_count() == {
        VALUES: BlockCount(free=2, total=4),
        SCALES: BlockCount(free=29, total=40),
    }

    ctx = make_ctx(num_tokens=1)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[VALUES] == [2]
    assert bm.get_req_blocks_per_leaf(ctx)[SCALES] == [11]
    assert bm.huge_block_count().free == 1
    assert bm.little_block_count() == {
        VALUES: BlockCount(free=1, total=4),
        SCALES: BlockCount(free=18, total=40),
    }

    # The second request takes the last huge block for its values, which leaves
    # scales with the 7 little blocks it already holds and nothing to grow into.
    ctx = make_ctx(num_tokens=1)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[VALUES] == [3]
    assert bm.get_req_blocks_per_leaf(ctx)[SCALES] == [12]
    assert bm.huge_block_count().free == 0
    assert bm.little_block_count() == {
        VALUES: BlockCount(free=0, total=4),
        SCALES: BlockCount(free=7, total=40),
    }

    # OOM. There is no more room for values, but there is still room for scales.
    ctx = make_ctx(num_tokens=1)
    bm.claim(ctx)
    with pytest.raises(InsufficientBlocksError):
        bm.alloc(ctx)


def test_fp8_spec_dec() -> None:
    bm = make_manager(
        {
            "target/values": full(ratio=1),
            "target/scales": full(ratio=10),
            "draft/values": full(ratio=2),
            "draft/scales": full(ratio=20),
        },
        block_size=128,
        num_huge_blocks=5,
    )
    ctx = make_ctx(num_tokens=128)
    bm.claim(ctx)
    bm.alloc(ctx)

    # A huge block serves one cache at a time, and each cache pins one for its
    # null block, its first page. Each cache numbers its pages in its own
    # space, at its own ratio: huge block h holds ids [h * ratio, (h + 1) *
    # ratio). Only target/values has no other page in its pinned huge block.
    assert bm.get_req_blocks_per_leaf(ctx) == {
        "target/values": [4],  # huge block 4, 1 page each
        "target/scales": [11],  # pinned huge block 1, 10 pages each
        "draft/values": [5],  # pinned huge block 2, 2 pages each
        "draft/scales": [61],  # pinned huge block 3, 20 pages each
    }
    assert bm.huge_block_count().free == 0


# ===--------------------------------------------------------------------=== #
# SWA Alone
# ===--------------------------------------------------------------------=== #


def test_swa_frees_the_blocks_it_slid_past() -> None:
    # A window of 4 covers the query token plus 3 earlier ones, so 3 blocks of
    # history stay resident.
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=10,
    )
    ctx = make_ctx(num_tokens=6)

    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[SLIDING] == [1, 2, 3, 4, 5, 6]

    # Nothing is released until a forward has filled the blocks, which is what
    # ctx.update records.
    ctx.update(42)
    bm.step(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[SLIDING] == [0, 0, 0, 4, 5, 6]
    assert bm.huge_block_count().free == 6


def test_swa_frees_the_blocks_it_slid_past_with_block_size_larger_than_1() -> (
    None
):
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=3)},
        block_size=2,
        num_huge_blocks=10,
    )
    ctx = make_ctx(num_tokens=6)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[SLIDING] == [1, 2, 3]

    # The next query is at token 6, and a window of 3 has it read back to token
    # 4, which lives in block 2. Blocks 0 and 1 are below that, so they go. A
    # released slot is nulled where it stands rather than shifting the row.
    ctx.update(42)
    bm.step(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[SLIDING] == [0, 0, 3]
    assert bm.huge_block_count().free == 8


def test_swa_reserves_every_page_a_decoding_request_holds() -> None:
    """A window that starts mid-page spans one more page than it fills.

    A window of 12 tokens over pages of 4 is 3 pages wide, but the query at
    token 12 attends back to token 1, which is still on page 0, while it writes
    page 3. So a decoding request holds 4 pages, and the reserve has to say so.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=12)},
        block_size=4,
        num_huge_blocks=10,
    )
    ctx = make_ctx(num_tokens=12)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    bm.step(ctx)

    bm.alloc(ctx)

    held = [b for b in bm.get_req_blocks_per_leaf(ctx)[SLIDING] if b != 0]
    assert len(held) == 4
    assert bm._blocks_to_reserve(4096)[SLIDING] == len(held)


@pytest.mark.parametrize("caching", [True, False])
def test_swa_reserves_a_replay_window_page_with_prefix_caching(
    caching: bool,
) -> None:
    """With caching, one more page keeps the window ending a page earlier.

    A replay of a page-aligned prompt resumes there, one page short of where
    the prompt ended.
    """
    leaf = PagedKVLeafRegion(
        leaf_id=SLIDING,
        group_id=KVCacheGroupId("sliding_window", 12),
        bytes_per_page=1,
        page_size=4,
    )

    assert leaf.blocks_to_reserve(99, enable_prefix_caching=caching) == (
        5 if caching else 4
    )
    assert leaf.blocks_to_reserve(2, enable_prefix_caching=caching) == 2


def test_a_window_resumes_only_where_its_row_still_holds_it() -> None:
    """The current window is held; a window the group slid past is not."""
    bm = make_manager(
        {FULL: full(), SLIDING: sliding(ratio=1, window=9)},
        block_size=4,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(num_tokens=24)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    bm.step(ctx)

    # A window of 9 reads 2 pages behind the query, so the row keeps pages
    # 4 and 5 and nulls the rest.
    assert bm._state_of(ctx).committed_idx // 4 == 6
    assert bm._resumable_at(ctx.request_id, 6)
    assert not bm._resumable_at(ctx.request_id, 5)
    assert not bm._resumable_at(ctx.request_id, 7)
    hashes = bm._state_of(ctx).hashes
    assert bm._find_longest_device_prefix_cache_hit(hashes[:6], 0, False) == 6


def test_a_short_prompt_resumes_from_a_root_anchored_window() -> None:
    bm = make_manager(
        {FULL: full(), SLIDING: sliding(ratio=1, window=9)},
        block_size=4,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(num_tokens=8)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    bm.step(ctx)

    assert bm._resumable_at(ctx.request_id, 2)
    assert bm._resumable_at(ctx.request_id, 1)
    assert not bm._resumable_at(ctx.request_id, 0)


def test_swa_reuses_the_blocks_it_freed() -> None:
    """The window walks forward through a pool far smaller than the sequence.

    Five allocable blocks back a request that runs to fifty-odd tokens, because
    a page the window slid past is back in the pool before the next one is
    needed.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=6,
    )
    ctx = make_ctx(num_tokens=2)

    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    bm.step(ctx)
    assert bm.get_req_blocks_per_leaf(ctx)[SLIDING] == [1, 2]

    for _ in range(50):
        decode(bm, ctx)
        row = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
        assert len([bid for bid in row if bid != 0]) == 3

    # The row still spans every block index, and every page in it came from the
    # five the pool can back. Each is uncommitted when freed, so it goes back
    # onto the *front* of the free list and is the next one reused.
    row = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
    assert len(row) == 52
    assert row[-3:] == [2, 3, 4]


def test_swa_reuses_a_window_it_still_holds() -> None:
    """A hit does not have to reach the root when nothing reads that far back."""
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=6)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    assert bm.get_req_blocks_per_leaf(ctxA)[SLIDING] == [0, 0, 0, 4, 5, 6]
    bm.release(ctxA)

    # The blocks below the window were freed, but freeing keeps their commits,
    # so the window ending at block 5 is still there to adopt.
    ctxB = make_ctx(num_tokens=6)
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert ctxB.tokens.processed_length == 5
    assert bm.get_req_blocks_per_leaf(ctxB)[SLIDING] == [0, 0, 3, 4, 5, 7]


def test_swa_resumes_below_a_hole_in_its_history() -> None:
    """A hole spoils the window above it but not the prefix below it.

    Blocks 3 and 4 survive, but the window ending there also needs block 2, so
    that resume point is out. The run from block 0 up to the hole is usable
    though: the request holds those blocks itself, so they complete the window
    of whatever it recomputes next.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=6)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    uncommit(bm, SLIDING, {3})

    ctxB = make_ctx(num_tokens=6)
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert ctxB.tokens.processed_length == 2
    # Block 3 is uncommitted but was never evicted from circulation when it
    # was freed, so it is reused directly instead of costing a fresh claim.
    assert bm.get_req_blocks_per_leaf(ctxB)[SLIDING] == [1, 2, 3, 7, 8, 9]


def test_swa_refuses_a_window_it_cannot_complete() -> None:
    """Two thirds of a window is worth nothing: attention reads all of it.

    A model with an full cache could still resume here, one window early,
    and let the forward refill the window as it recomputes -- the full
    cache holds the tokens being skipped. With every cache windowed nothing
    holds them, so the only resume points are the ones where a whole window
    survives, or the prefix run the request itself continues.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=6)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    # Leaves blocks 4 and 5 committed: a two-block run in the middle, reaching
    # neither a full window nor the root.
    uncommit(bm, SLIDING, {1, 2, 3})

    ctxB = make_ctx(num_tokens=6)
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert ctxB.tokens.processed_length == 0
    # Blocks 1-3 are uncommitted but were never evicted from circulation when
    # they were freed, so they are reused directly before any fresh claim.
    assert bm.get_req_blocks_per_leaf(ctxB)[SLIDING] == [3, 2, 1, 7, 8, 9]


# ===--------------------------------------------------------------------=== #
# Prefix Cache
# ===--------------------------------------------------------------------=== #


@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_prefix_caching(enable_prefix_caching: bool) -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        enable_prefix_caching=enable_prefix_caching,
    )
    ctxA = make_ctx_with_tokens([42, 42, 42, 98, 98, 98])
    ctxB = make_ctx_with_tokens([42, 42, 42, 99, 99, 99])

    bm.claim(ctxA)
    bm.alloc(ctxA)
    # A block is only committed once a forward has filled it, which is what
    # ctx.update records.
    ctxA.update(42)
    bm.step(ctxA)

    bm.claim(ctxB)
    bm.alloc(ctxB)

    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3, 4, 5, 6]
    if enable_prefix_caching:
        # The two prompts share their first three tokens, so B reuses those
        # blocks and computes the rest.
        assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [1, 2, 3, 7, 8, 9]
        assert ctxB.tokens.processed_length == 3
    else:
        assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [7, 8, 9, 10, 11, 12]
        assert ctxB.tokens.processed_length == 0


def test_lru_evicts_the_tail_of_a_released_prefix() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=5,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=4)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3, 4]
    bm.release(ctxA)

    # The pool is full, so serving anything at all costs a committed block. The
    # one it takes is the tail of A's prefix, the least useful to keep.
    ctxB = make_ctx_with_tokens([99])
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [4]
    bm.release(ctxB)

    # A request repeating A's prompt therefore hits 3 of its 4 blocks.
    ctxC = make_ctx(num_tokens=4)
    bm.claim(ctxC)
    bm.alloc(ctxC)
    assert ctxC.tokens.processed_length == 3
    assert bm.get_req_blocks_per_leaf(ctxC)[FULL] == [1, 2, 3, 4]


def test_lru_keeps_a_turn_beside_a_live_request() -> None:
    """Eviction takes an older prefix in a parked huge block before the newer
    one beside a live request's page."""
    bm = make_manager(
        {FULL: full(ratio=4)},
        block_size=1,
        num_huge_blocks=3,
        enable_prefix_caching=True,
    )
    # Fills the rest of the pinned huge block 0, and all of huge block 1.
    old = make_ctx_with_tokens([10, 11, 12, 13, 14, 15, 16])
    bm.claim(old)
    decode(bm, old)
    bm.release(old)

    live = make_ctx_with_tokens([20])
    bm.claim(live)
    bm.alloc(live)

    turn1 = make_ctx_with_tokens([30, 31, 32])
    bm.claim(turn1)
    decode(bm, turn1)
    live_huge_block = bm.get_req_blocks_per_leaf(live)[FULL][0] // 4
    assert {bid // 4 for bid in bm.get_req_blocks_per_leaf(turn1)[FULL]} == {
        live_huge_block
    }
    bm.release(turn1)

    # The pool is full, so these pages evict three commits, the oldest ones.
    other = make_ctx_with_tokens([40, 41, 42])
    bm.claim(other)
    bm.alloc(other)
    bm.release(other)

    turn2 = make_ctx_with_tokens([30, 31, 32, 42, 50])
    bm.claim(turn2)
    bm.alloc(turn2)
    assert turn2.tokens.processed_length == 3


def test_reset_prefix_cache_drops_commits_nobody_holds() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=4)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    bm.reset_prefix_cache()

    ctxB = make_ctx(num_tokens=4)
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert ctxB.tokens.processed_length == 0
    # Dropping the commit does not evict the block from circulation, so A's
    # blocks are reused directly rather than costing a fresh claim.
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [4, 3, 2, 1]


def test_reset_prefix_cache_keeps_commits_a_request_holds() -> None:
    """A live request's blocks cannot be handed out, so their commits stay."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=4)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)

    bm.reset_prefix_cache()

    ctxB = make_ctx(num_tokens=4)
    bm.claim(ctxB)
    bm.alloc(ctxB)
    assert ctxB.tokens.processed_length == 3
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [1, 2, 3, 5]


# ===--------------------------------------------------------------------=== #
# Full + SWA
# ===--------------------------------------------------------------------=== #


def test_full_and_swa_share_one_block_index() -> None:
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
    )
    ctx = make_ctx(num_tokens=6)

    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [2, 3, 4, 5, 6, 7],
        SLIDING: [8, 9, 10, 11, 12, 13],
    }

    ctx.update(42)
    bm.step(ctx)
    # Both rows still span every block index, so index i means the same tokens
    # in both. The sliding cache just stops backing the ones it cannot read.
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [2, 3, 4, 5, 6, 7],
        SLIDING: [1, 1, 1, 11, 12, 13],
    }


def test_full_and_swa_resume_from_the_same_block() -> None:
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=6)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    ctxB = make_ctx(num_tokens=6)
    bm.claim(ctxB)
    bm.alloc(ctxB)

    # Both caches resume at block 5: the full one adopts the whole prefix,
    # the sliding one only the part its attention reads.
    assert ctxB.tokens.processed_length == 5
    assert bm.get_req_blocks_per_leaf(ctxB) == {
        FULL: [2, 3, 4, 5, 6, 14],
        SLIDING: [1, 1, 10, 11, 12, 15],
    }


def test_a_dropped_sliding_window_blocks_all_reuse() -> None:
    """A block index means the same tokens everywhere, so the groups agree.

    The full cache holds the whole prefix and the sliding one holds
    nothing, so there is no point both can resume from and the request starts
    over. The full cache's num_blocks cannot carry the sliding one: its blocks
    feed its own caches, and resuming on its strength would leave the sliding
    caches attending null pages where their window should be.
    """
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctxA = make_ctx(num_tokens=6)
    bm.claim(ctxA)
    bm.alloc(ctxA)
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    pool = bm.pools[0]
    for block in list(pool.prefix_caches[SLIDING].values()):
        pool.uncommit_block(block)

    ctxB = make_ctx(num_tokens=6)
    bm.claim(ctxB)
    bm.alloc(ctxB)

    assert ctxB.tokens.processed_length == 0
    # Nothing adopted anywhere, so full draws a fresh row -- its own released
    # blocks are still committed, and claiming a virgin huge block beats
    # evicting them. Sliding's released blocks were uncommitted above, so it
    # reuses them directly instead of claiming anything new.
    assert bm.get_req_blocks_per_leaf(ctxB) == {
        FULL: [14, 15, 16, 17, 18, 19],
        SLIDING: [10, 9, 8, 13, 12, 11],
    }


def test_partial_window_hit_at_start() -> None:
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=100)},
        block_size=10,
        enable_prefix_caching=True,
    )

    # Add tokens 0-1000 to prefix cache
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    sliding_blocks = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
    ctx.update(42)
    bm.step(ctx)
    bm.release(ctx)

    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    # Window is 890-990
    # 900-1000 is not viable since we have to keep one input token
    assert ctx.tokens.processed_length == 990

    # Introduce gap at 930-940
    uncommit(bm, SLIDING, {sliding_blocks[93]})
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    # Window is 830-930
    assert ctx.tokens.processed_length == 930

    # Delete 50-1000
    uncommit(bm, SLIDING, set(sliding_blocks[5:]))
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    # Window is 0-50 (this is ok despite range being < window_size)
    assert ctx.tokens.processed_length == 50

    uncommit(bm, SLIDING, set(sliding_blocks[1:]))
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    # Window is 0-10 (this is ok despite range being < window_size)
    assert ctx.tokens.processed_length == 10


def test_window_hit_with_irregular_ratio() -> None:
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=500)},
        block_size=128,
        enable_prefix_caching=True,
    )

    # Notice that window size is 500, but block size is 128.
    # This means that we need at most cdiv(500, 128) = 4 blocks to cover window
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    sliding_blocks = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
    ctx.update(42)
    bm.step(ctx)
    bm.release(ctx)
    assert len(bm.pools[0].prefix_caches[SLIDING]) == 7

    #               0      1        2        3        4        5        6
    # blocks cover [0-128, 128-256, 256-384, 384-512, 512-640, 640-768, 768-896]
    #                                       <           window=500             >
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 896

    #               0      1        2        3        4        -        6
    # blocks cover [0-128, 128-256, 256-384, 384-512, 512-640, 640-768, 768-896]
    #                     <            window=500            >
    uncommit(bm, SLIDING, {sliding_blocks[5]})
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 640

    #               0      1        -        3        4        -        6
    # blocks cover [0-128, 128-256, 256-384, 384-512, 512-640, 640-768, 768-896]
    #              <  window=256  >
    uncommit(bm, SLIDING, {sliding_blocks[2]})
    ctx = make_ctx(num_tokens=1000)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 256


def test_alphabet() -> None:
    """The caches must agree, so the answer is the deepest point in both.

    The full cache can resume at any block up to I. The sliding cache can only
    resume where two committed blocks sit together, which is after D, after I,
    or after J. The deepest point in both is after I.
    """
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=3)},
        block_size=1,
        num_huge_blocks=30,
        enable_prefix_caching=True,
    )

    #          A     B     C     D     E     F     G     H     I     J
    #   Full  [A]   [B]   [C]   [D]   [E]   [F]   [G]   [H]   [I]    .
    #   Hits   ^     ^     ^     ^     ^     ^     ^     ^     ^
    #
    #    SWA   .     .    [C]   [D]    .    [F]    .    [H]   [I]   [J]
    #   Hits                     ^                             ^
    #
    #  Union                     ^                             ^ best_match=9
    alphabet = "ABCDEFGHIJ"
    ctx = make_ctx(num_tokens=len(alphabet))
    bm.claim(ctx)
    bm.alloc(ctx)
    full_blocks = bm.get_req_blocks_per_leaf(ctx)[FULL]
    sliding_blocks = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
    assert full_blocks == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert sliding_blocks == [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

    ctx.update(42)
    bm.step(ctx)
    sliding_blocks_after = bm.get_req_blocks_per_leaf(ctx)[SLIDING]
    assert sliding_blocks_after == [1, 1, 1, 1, 1, 1, 1, 1, 20, 21]
    bm.release(ctx)

    to_uncommit = {full_blocks[alphabet.index("J")]}
    uncommit(bm, FULL, to_uncommit)
    to_uncommit = {sliding_blocks[alphabet.index(ch)] for ch in "ABEG"}
    uncommit(bm, SLIDING, to_uncommit)
    assert len(bm.pools[0].prefix_caches[FULL]) == 9
    assert len(bm.pools[0].prefix_caches[SLIDING]) == 6

    # Nine blocks reused.
    ctx = make_ctx(num_tokens=len(alphabet))
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 9
    # J's blocks are uncommitted but were never evicted from circulation, so
    # both caches reuse them directly instead of a fresh claim.
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        SLIDING: [1, 1, 1, 1, 1, 1, 1, 19, 20, 18],
    }
    bm.release(ctx)

    #          A     B     C     D     E     F     G     H     I     J
    #   Full  [A]   [B]   [C]   [D]   [E]   [F]   [G]   [H]   [I]    .
    #   Hits   ^     ^     ^     ^     ^     ^     ^     ^     ^
    #
    #    SWA   .     .    [C]   [D]    .    [F]    .    [H]    .    [J]
    #   Hits                     ^
    #
    #  Union                     ^ best_match=4

    to_uncommit = {sliding_blocks[alphabet.index("I")]}
    uncommit(bm, SLIDING, to_uncommit)
    assert len(bm.pools[0].prefix_caches[FULL]) == 9
    assert len(bm.pools[0].prefix_caches[SLIDING]) == 5

    # Four blocks reused. The full cache still reaches I, but a resume point
    # there needs a window the sliding cache no longer holds, and its num_blocks
    # cannot stand in for one: the blocks below the resume point feed its own
    # caches, so recomputing from I would leave those queries reading nulls.
    ctx = make_ctx(num_tokens=len(alphabet))
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 4
    # Blocks 11 (full's J) and 18 (sliding's G) are uncommitted but were never
    # evicted from circulation, so they are reused directly ahead of a fresh
    # claim for the rest.
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [2, 3, 4, 5, 11, 22, 23, 24, 25, 26],
        SLIDING: [1, 1, 14, 15, 18, 27, 28, 29, 17, 16],
    }


def test_reset_prefix_cache_purges_all_caches() -> None:
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=4)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(num_tokens=6)
    bm.claim(ctx)
    bm.alloc(ctx)
    ctx.update(42)
    bm.step(ctx)
    bm.release(ctx)

    assert len(bm.pools[0].prefix_caches[FULL]) == 6
    assert len(bm.pools[0].prefix_caches[SLIDING]) == 6
    bm.reset_prefix_cache()
    assert len(bm.pools[0].prefix_caches[FULL]) == 0
    assert len(bm.pools[0].prefix_caches[SLIDING]) == 0


# ===--------------------------------------------------------------------=== #
# Exotic Configs (eg: SWA + SWA + Full)
# ===--------------------------------------------------------------------=== #

NEAR = "near"
FAR = "far"


def test_multi_window() -> None:
    bm = make_manager(
        {
            FULL: full(ratio=1),
            NEAR: sliding(ratio=1, window=3),
            FAR: sliding(ratio=1, window=5),
        },
        block_size=1,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(num_tokens=8)

    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [3, 4, 5, 6, 7, 8, 9, 10],
        NEAR: [11, 12, 13, 14, 15, 16, 17, 18],
        FAR: [19, 20, 21, 22, 23, 24, 25, 26],
    }
    ctx.update(42)
    bm.step(ctx)
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [3, 4, 5, 6, 7, 8, 9, 10],
        # NEAR evicted 6 blocks as they fall out of the window
        NEAR: [1, 1, 1, 1, 1, 1, 17, 18],
        # FAR evicted 4 blocks as they fall out of the window
        FAR: [2, 2, 2, 2, 23, 24, 25, 26],
    }

    ctx = make_ctx(num_tokens=8)
    bm.claim(ctx)
    bm.alloc(ctx)

    # Prefix caching works as intended
    assert ctx.tokens.processed_length == 7
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [3, 4, 5, 6, 7, 8, 9, 27],
        NEAR: [1, 1, 1, 1, 1, 16, 17, 28],
        FAR: [2, 2, 2, 22, 23, 24, 25, 29],
    }


def test_two_windows_converge_on_prefix_cache_hit() -> None:
    bm = make_manager(
        {
            FULL: full(ratio=1),
            NEAR: sliding(ratio=1, window=3),
            FAR: sliding(ratio=1, window=4),
        },
        block_size=1,
        enable_prefix_caching=True,
    )
    alphabet = "ABCDEFGHIJKL"
    ctxA = make_ctx(num_tokens=len(alphabet))
    bm.claim(ctxA)
    bm.alloc(ctxA)
    full_blocks = bm.get_req_blocks_per_leaf(ctxA)[FULL]
    near_blocks = bm.get_req_blocks_per_leaf(ctxA)[NEAR]
    far_blocks = bm.get_req_blocks_per_leaf(ctxA)[FAR]
    ctxA.update(42)
    bm.step(ctxA)
    bm.release(ctxA)

    #         A    B    C    D    E    F    G    H    I    J    K    L
    #  Full  [A]  [B]  [C]  [D]  [E]  [F]  [G]  [H]  [I]  [J]  [K]   .
    #  Hits   ^    ^    ^    ^    ^    ^    ^    ^    ^    ^    ^
    #
    # SWA=3  [A]  [B]  [C]  [D]  [E]  [F]   .   [H]  [I]   .   [K]  [L]
    #  Hits   ^    ^    ^    ^    ^    ^              ^              ^
    #
    # SWA=4  [A]   .   [C]  [D]  [E]   .    .   [H]  [I]  [J]  [K]  [L]
    #  Hits   ^                   ^                        ^    ^    ^
    #
    # Union   ^                   ^ best_match=5

    uncommit(bm, FULL, {full_blocks[alphabet.index("L")]})
    uncommit(bm, NEAR, {near_blocks[alphabet.index(ch)] for ch in "GJ"})
    uncommit(bm, FAR, {far_blocks[alphabet.index(ch)] for ch in "BFG"})

    ctx = make_ctx(num_tokens=len(alphabet))
    bm.claim(ctx)
    bm.alloc(ctx)
    assert ctx.tokens.processed_length == 5
    # Full's block 14 (L) and near's block 24 (J) are uncommitted but were
    # never evicted from circulation, so each cache reuses its own directly
    # ahead of a fresh claim for the rest.
    assert bm.get_req_blocks_per_leaf(ctx) == {
        FULL: [3, 4, 5, 6, 7, 14, 39, 40, 41, 42, 43, 44],
        NEAR: [1, 1, 1, 18, 19, 24, 45, 46, 47, 48, 49, 50],
        FAR: [2, 2, 29, 30, 31, 51, 52, 53, 54, 55, 56, 57],
    }


# ===--------------------------------------------------------------------=== #
# num_req_blocks
# ===--------------------------------------------------------------------=== #


def test_num_req_blocks_counts_pages_when_leaf_ids_differ() -> None:
    bm = make_manager(
        {VALUES: full(ratio=1), SCALES: full(ratio=10)},
        block_size=1,
        num_huge_blocks=8,
    )
    ctx = make_ctx(num_tokens=3)
    bm.claim(ctx)
    bm.alloc(ctx)

    per_leaf = bm.get_req_blocks_per_leaf(ctx)
    assert per_leaf[VALUES] != per_leaf[SCALES]
    assert bm.num_req_blocks(ctx) == 3


def test_num_req_blocks_zero_when_claimed_not_allocated() -> None:
    bm = make_manager({FULL: full(ratio=1)}, block_size=1)
    ctx = make_ctx(num_tokens=3)
    bm.claim(ctx)

    assert bm.get_req_blocks_per_leaf(ctx) == {FULL: []}
    assert bm.num_req_blocks(ctx) == 0


# ===--------------------------------------------------------------------=== #
# get_prefix_cache_hit_counts
# ===--------------------------------------------------------------------=== #


def test_get_prefix_cache_hit_counts_reports_device_hits() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        enable_prefix_caching=True,
    )
    ctx_a = make_ctx(num_tokens=5)
    bm.claim(ctx_a)
    bm.alloc(ctx_a)
    ctx_a.update(42)
    bm.step(ctx_a)
    bm.release(ctx_a)

    ctx_b = make_ctx(num_tokens=5)
    hits = bm.get_prefix_cache_hit_counts(ctx_b)

    assert len(hits) == 1
    assert hits[0].device_blocks > 0
    assert hits[0].external_blocks == 0

    assert bm.get_prefix_cache_hit_counts(
        make_ctx_with_tokens([100, 101, 102, 103, 104])
    ) == [PrefixCacheHits()]


def test_get_prefix_cache_hit_counts_is_per_replica() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=8,
        num_replicas=2,
        enable_prefix_caching=True,
    )
    ctx_a = make_ctx(num_tokens=4)
    bm.claim(ctx_a, replica_idx=0)
    bm.alloc(ctx_a)
    ctx_a.update(42)
    bm.step(ctx_a)
    bm.release(ctx_a)

    ctx_b = make_ctx(num_tokens=4)
    hits = bm.get_prefix_cache_hit_counts(ctx_b)

    assert len(hits) == 2
    assert hits[0].device_blocks > 0
    assert hits[1].device_blocks == 0


def test_hit_counts_keep_the_prefix_holder_ahead_when_copies_are_on() -> None:
    """Copies extend only the best local holder's count.

    The DP balancer binds a request to the replica its hit makes cheapest,
    so pricing every replica the same would send it away from its prefix.
    """
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=16,
        num_replicas=3,
        enable_prefix_caching=True,
        replica_kv_memory=make_replica_kv_memory(
            [FULL], num_replicas=3, num_pages=16
        ),
    )
    hashes = bm._compute_block_hashes(make_ctx(num_tokens=5), [])
    commit_hashes(bm, [FULL], hashes[:2], replica_idx=1)
    commit_hashes(bm, [FULL], hashes[2:4], replica_idx=2)

    hits = bm.get_prefix_cache_hit_counts(make_ctx(num_tokens=5))

    # Replica 1 holds the start, and copying the rest from replica 2 gives it
    # the whole run.
    assert [h.device_blocks for h in hits] == [0, 4, 0]

    commit_hashes(bm, [FULL], hashes[:2], replica_idx=2)

    hits = bm.get_prefix_cache_hit_counts(make_ctx(num_tokens=5))

    assert [h.device_blocks for h in hits] == [0, 2, 4]


def test_hit_counts_stay_local_when_copies_are_off() -> None:
    """The counting path reports only what the reuse path can serve."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=8,
        num_replicas=2,
        enable_prefix_caching=True,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
        enable_dp_cross_replica_prefix_copy=False,
    )
    warm = make_ctx(num_tokens=4)
    bm.claim(warm, replica_idx=1)
    bm.alloc(warm)
    warm.update(42)
    bm.step(warm)
    bm.release(warm)

    hits = bm.get_prefix_cache_hit_counts(make_ctx(num_tokens=4))

    assert hits[1].device_blocks > 0
    assert hits[0].device_blocks == 0


# ===--------------------------------------------------------------------=== #
# Data Parallelism
# ===--------------------------------------------------------------------=== #
#
# Each replica gets its own pool, so a page id names a page within a replica
# and says nothing across them. Two requests on different replicas holding
# page 1 are holding different memory.


def test_replicas_draw_from_their_own_pool() -> None:
    """The same page ids on two replicas are different pages."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=4,
        num_replicas=2,
    )
    ctxA = make_ctx(num_tokens=3)
    ctxB = make_ctx(num_tokens=3)

    bm.claim(ctxA, replica_idx=0)
    bm.alloc(ctxA)

    # Replica 0 is spent and replica 1 has not been touched.
    assert bm.huge_block_count(0).free == 0
    assert bm.huge_block_count(1).free == 3

    bm.claim(ctxB, replica_idx=1)
    bm.alloc(ctxB)

    assert bm.get_req_blocks_per_leaf(ctxA)[FULL] == [1, 2, 3]
    assert bm.get_req_blocks_per_leaf(ctxB)[FULL] == [1, 2, 3]
    assert bm.huge_block_count(1).free == 0


def test_a_dry_replica_does_not_borrow_from_its_neighbor() -> None:
    """A request is refused on a full replica however idle the others are."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=4,
        num_replicas=2,
    )
    ctxA = make_ctx(num_tokens=3)
    bm.claim(ctxA, replica_idx=0)
    bm.alloc(ctxA)

    ctxB = make_ctx(num_tokens=3)
    bm.claim(ctxB, replica_idx=0)
    with pytest.raises(InsufficientBlocksError):
        bm.alloc(ctxB)

    # The neighbor's pages were never a candidate.
    assert bm.huge_block_count(1).free == 3


def test_a_request_stays_on_the_replica_that_claimed_it() -> None:
    """The claim pins the replica, so no later call has to name it again."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=8,
        num_replicas=2,
    )
    ctx = make_ctx(num_tokens=3)
    bm.claim(ctx, replica_idx=1)

    decode(bm, ctx)

    assert bm.huge_block_count(0).free == 7
    assert bm.huge_block_count(1).free == 4

    bm.release(ctx)

    assert bm.huge_block_count(1).free == 7


def test_replicas_keep_separate_prefix_caches() -> None:
    """A prefix warmed on one replica is unknown to the others.

    The hashes are content-derived and so identical across replicas, but they
    are looked up in the pool the request was claimed on, whose pages are the
    only ones it can adopt.
    """
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        num_replicas=2,
        enable_prefix_caching=True,
    )
    warm = make_ctx(num_tokens=4)
    bm.claim(warm, replica_idx=0)
    decode(bm, warm)
    bm.release(warm)

    assert len(bm.pools[0].prefix_caches[FULL]) == 4
    assert len(bm.pools[1].prefix_caches[FULL]) == 0

    # Same prompt, other replica: nothing to adopt, so it prefills from zero.
    elsewhere = make_ctx(num_tokens=4)
    bm.claim(elsewhere, replica_idx=1)
    bm.alloc(elsewhere)

    assert elsewhere.tokens.processed_length == 0
    assert bm.get_req_blocks_per_leaf(elsewhere)[FULL] == [1, 2, 3, 4]

    # Same prompt, same replica: three blocks adopted, one drawn for the tail.
    again = make_ctx(num_tokens=4)
    bm.claim(again, replica_idx=0)
    bm.alloc(again)

    assert again.tokens.processed_length == 3
    assert bm.get_req_blocks_per_leaf(again)[FULL] == [1, 2, 3, 5]


def test_reset_prefix_cache_clears_every_replica() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        num_replicas=2,
        enable_prefix_caching=True,
    )
    for replica_idx in (0, 1):
        ctx = make_ctx(num_tokens=4)
        bm.claim(ctx, replica_idx=replica_idx)
        decode(bm, ctx)
        bm.release(ctx)
        assert len(bm.pools[replica_idx].prefix_caches[FULL]) == 4

    bm.reset_prefix_cache()

    assert len(bm.pools[0].prefix_caches[FULL]) == 0
    assert len(bm.pools[1].prefix_caches[FULL]) == 0


# ===--------------------------------------------------------------------=== #
# DP Padding Dummies
# ===--------------------------------------------------------------------=== #


def test_a_dummy_draws_no_pages() -> None:
    """Padding dummies exist to equalize batch shapes, not to compute, so
    they must not spend the pool a real request needs."""
    bm = make_manager({FULL: full(ratio=1), SLIDING: sliding(ratio=2)})
    free_before = bm.huge_block_count(0).free

    dummy = make_ctx(num_tokens=1)
    bm.alloc_dummy(dummy)

    # Each leaf's own null block: full's huge block 0, sliding's huge block 1.
    assert bm.get_req_blocks_per_leaf(dummy) == {FULL: [0], SLIDING: [2]}
    assert bm.huge_block_count(0).free == free_before


def test_a_dummy_points_at_its_own_replica_null_page() -> None:
    bm = make_manager({FULL: full(ratio=1)}, num_replicas=2)
    dummy = make_ctx(num_tokens=1)
    bm.alloc_dummy(dummy, replica_idx=1)

    # Every replica's null page has the same id, so compare by identity.
    row = bm.groups[FULL].blocks_of(dummy.request_id)
    assert row[FULL][0] is bm.pools[1].null_little_blocks[FULL]


def test_releasing_a_dummy_gives_nothing_back() -> None:
    """The null page is shared by every dummy, so freeing one must not put it
    into circulation for the next allocation to hand out."""
    bm = make_manager({FULL: full(ratio=1)}, num_huge_blocks=4)
    dummy = make_ctx(num_tokens=1)
    bm.alloc_dummy(dummy)
    free_before = bm.huge_block_count(0).free

    bm.release(dummy)

    assert bm.huge_block_count(0).free == free_before
    assert not bm.contains(dummy)


# ===--------------------------------------------------------------------=== #
# Speculative Decoding
# ===--------------------------------------------------------------------=== #


def test_drafts_are_sized_into_the_allocation() -> None:
    """A speculative step verifies drafts and writes more behind them, all of
    which need a KV slot the allocation has to have drawn up front."""
    plain = make_manager({FULL: full(ratio=1)}, block_size=1)
    spec = make_manager({FULL: full(ratio=1)}, block_size=1, num_draft_tokens=3)

    for bm, expected in ((plain, 3), (spec, 9)):
        ctx = make_ctx(num_tokens=3)
        bm.claim(ctx)
        bm.alloc(ctx)
        assert len(bm.get_req_blocks_per_leaf(ctx)[FULL]) == expected


def test_block_drafts_get_the_bonus_position() -> None:
    """A block draft writes one position past the bonus token in a single
    batched forward, which autoregressive-draft accounting does not reserve."""
    autoregressive = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_draft_tokens=3,
        num_draft_tokens_per_step=1,
    )
    block_draft = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_draft_tokens=3,
        num_draft_tokens_per_step=3,
    )

    counts = []
    for bm in (autoregressive, block_draft):
        ctx = make_ctx(num_tokens=3)
        bm.claim(ctx)
        bm.alloc(ctx)
        counts.append(len(bm.get_req_blocks_per_leaf(ctx)[FULL]))

    assert counts == [9, 10]


# ===--------------------------------------------------------------------=== #
# Metrics
# ===--------------------------------------------------------------------=== #


def test_metrics_split_prompt_tokens_into_hits_and_misses() -> None:
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    warm = make_ctx(num_tokens=4)
    bm.claim(warm, replica_idx=0)
    decode(bm, warm)
    bm.release(warm)

    assert bm.metrics.cache_tokens == 0
    assert bm.metrics.input_tokens == 4

    bm.take_metrics()

    # Same prompt: three blocks are adopted and only the tail is recomputed.
    again = make_ctx(num_tokens=4)
    bm.claim(again)
    bm.alloc(again)

    assert bm.metrics.cache_tokens == 3
    assert bm.metrics.input_tokens == 1
    assert bm.metrics.device_blocks_served == 3
    assert bm.metrics.prompt_tokens == 4
    assert bm.metrics.cache_hit_rate == 0.75
    assert again.cached_prefix_length == 3


def test_a_miss_records_a_zero_length_cached_prefix() -> None:
    """The scheduler reads ``cached_prefix_length`` per admission; leaving it
    unset would drop the request from the batch's hit-rate entirely."""
    bm = make_manager(
        {FULL: full(ratio=1)},
        block_size=1,
        num_huge_blocks=20,
        enable_prefix_caching=True,
    )
    ctx = make_ctx(num_tokens=4)
    bm.claim(ctx)
    bm.alloc(ctx)

    assert ctx.cached_prefix_length == 0
    assert bm.metrics.cache_tokens == 0
    assert bm.metrics.device_blocks_served == 0


def test_a_hit_counts_a_position_once_not_once_per_leaf() -> None:
    """Two leaves storing the same position are one reused position.

    ``device_blocks_served`` and ``cache_tokens`` measure the same prefix, so
    counting a leaf's row as its own block would make the two disagree by a
    factor of however many caches the model happens to have.
    """
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=99)},
        block_size=1,
        num_huge_blocks=40,
        enable_prefix_caching=True,
    )
    warm = make_ctx(num_tokens=4)
    bm.claim(warm)
    decode(bm, warm)
    bm.release(warm)
    bm.take_metrics()

    again = make_ctx(num_tokens=4)
    bm.claim(again)
    bm.alloc(again)

    assert bm.metrics.device_blocks_served == 3
    assert bm.metrics.cache_tokens == 3


def test_take_metrics_returns_and_zeroes_the_counters() -> None:
    bm = make_manager({FULL: full(ratio=1)}, block_size=1)
    ctx = make_ctx(num_tokens=4)
    bm.claim(ctx)
    bm.alloc(ctx)
    assert bm.metrics.input_tokens == 4

    # take_metrics returns the sampled window and zeroes it in one step.
    assert bm.take_metrics().input_tokens == 4

    assert bm.metrics == KVCacheMetrics()


def test_metrics_include_connector_metrics() -> None:
    connector = MagicMock(spec=KVConnector)
    connector.metrics = KVCacheMetrics(input_tokens=6)

    # take_metrics returns the current connector metrics and clears them in one
    # step, mirroring the real connector's atomic read-and-reset.
    def _take_connector_metrics() -> KVCacheMetrics:
        taken = connector.metrics
        connector.metrics = KVCacheMetrics()
        return taken

    connector.take_metrics.side_effect = _take_connector_metrics

    bm = make_manager({FULL: full(ratio=1)}, block_size=1, connector=connector)
    ctx = make_ctx(num_tokens=4)
    bm.claim(ctx)
    bm.alloc(ctx)

    assert bm.metrics.input_tokens == 10

    taken = bm.take_metrics()

    assert taken.input_tokens == 10
    assert bm.metrics == KVCacheMetrics()
    connector.take_metrics.assert_called_once()


# ===--------------------------------------------------------------------=== #
# effective_max_seq_length
# ===--------------------------------------------------------------------=== #


def test_effective_max_seq_length_single_full_leaf() -> None:
    """One leaf gets every allocable huge block (block 0 is the null block),
    so capacity grows linearly."""
    bm = make_manager({FULL: full(ratio=1)}, block_size=4, num_huge_blocks=5)
    assert bm.effective_max_seq_length == 4 * 4


def test_effective_max_seq_length_balances_across_full_leaves() -> None:
    """Huge blocks go to whichever leaf has the least capacity so far."""
    bm = make_manager(
        {"a": full(ratio=1), "b": full(ratio=1)},
        block_size=1,
        num_huge_blocks=4,
    )
    # 3 allocable huge blocks: a=1,b=0 -> a=1,b=1 -> a=2,b=1.
    assert bm.effective_max_seq_length == 1


def test_effective_max_seq_length_weighs_by_ratio() -> None:
    """A higher ratio grows a leaf's capacity faster per huge block."""
    bm = make_manager(
        {"a": full(ratio=1), "b": full(ratio=3)},
        block_size=1,
        num_huge_blocks=4,
    )
    # 3 allocable huge blocks: a=1,b=0 -> a=1,b=3 -> a=2,b=3.
    assert bm.effective_max_seq_length == 2


def test_effective_max_seq_length_sliding_window_saturates_to_none() -> None:
    """A chunked sliding-window-only geometry has no ceiling once windows
    fill.

    Once every leaf's window and chunk are fully covered, more blocks add
    no more capacity, so there is no finite bound on how long a sequence
    it can serve: the eviction rotates old blocks out as the window slides.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=3)},
        block_size=1,
        num_huge_blocks=10,
        max_num_input_tokens=1,
    )
    assert bm.effective_max_seq_length is None


def test_effective_max_seq_length_sliding_window_is_capped_by_the_pool() -> (
    None
):
    """A prompt encoded whole holds every page it writes until the forward
    frees the slid-past ones, so the window never lifts the bound: the
    pool serves as many tokens as it has huge blocks past the null page.
    """
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=3)},
        block_size=1,
        num_huge_blocks=10,
    )
    assert bm.effective_max_seq_length == 9


def test_effective_max_seq_length_sliding_window_below_saturation() -> None:
    """A prompt encoded whole holds every page it writes, so even a
    windowed leaf grows like a full one until the pool ends."""
    bm = make_manager(
        {SLIDING: sliding(ratio=1, window=3)},
        block_size=1,
        num_huge_blocks=3,
    )
    # 2 allocable huge blocks past the null page.
    assert bm.effective_max_seq_length == 2


def test_effective_max_seq_length_counts_the_prefill_chunk() -> None:
    """A chunked manager serves past the whole-prompt fit: while a chunk
    runs, a windowed leaf holds only its window and the chunk's pages."""
    geometry = {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=2)}
    whole = make_manager(geometry, block_size=1, num_huge_blocks=9)
    chunked = make_manager(
        geometry, block_size=1, num_huge_blocks=9, max_num_input_tokens=1
    )
    # 9 huge blocks less the two the null blocks pin leave 7. A prompt
    # encoded whole makes both leaves hold every page, so 2L <= 7: three
    # tokens. Chunked, the windowed leaf caps at its window (2) plus the
    # chunk (1) = 3 pages, so L + 3 <= 7: four -- one chunk's page past the
    # whole-prompt fit.
    assert whole.effective_max_seq_length == 3
    assert chunked.effective_max_seq_length == 4


def test_effective_max_seq_length_full_leaf_is_the_bottleneck_once_swa_caps() -> (
    None
):
    """A chunked sliding leaf drops out once its window and chunk are
    covered; the full leaf alone sets the bound."""
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=2)},
        block_size=1,
        num_huge_blocks=8,
        max_num_input_tokens=1,
    )
    # 8 huge blocks less the two the null blocks pin leave 6. The sliding
    # leaf caps at its window (2) plus the chunk (1) = 3 pages, so the full
    # leaf alone grows to the other 3: the bound sits where the sliding
    # leaf has already dropped out.
    assert bm.effective_max_seq_length == 3


def test_effective_max_seq_length_whole_prompt_holds_every_page() -> None:
    """A prompt encoded whole holds every page it writes, the windowed
    leaf included, so both leaves grow together and the pool alone sets
    the bound."""
    bm = make_manager(
        {FULL: full(ratio=1), SLIDING: sliding(ratio=1, window=2)},
        block_size=1,
        num_huge_blocks=7,
    )
    # 7 huge blocks, one page of each leaf per block, less the two null
    # pages: a 2-token request.
    assert bm.effective_max_seq_length == 2


# ===--------------------------------------------------------------------=== #
# Cross-replica prefix copy
# ===--------------------------------------------------------------------=== #


def test_cross_replica_copy_enabled() -> None:
    """On when the flag, a second replica, and device memory all line up."""
    bm = make_manager(
        {FULL: full()},
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL]),
    )
    assert bm._cross_replica_copy_enabled


def test_cross_replica_copy_needs_a_second_replica() -> None:
    """One replica has nowhere to copy from."""
    bm = make_manager(
        {FULL: full()},
        num_replicas=1,
        replica_kv_memory=make_replica_kv_memory([FULL], num_replicas=1),
    )
    assert not bm._cross_replica_copy_enabled


def test_cross_replica_copy_off_by_flag() -> None:
    bm = make_manager(
        {FULL: full()},
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL]),
        enable_dp_cross_replica_prefix_copy=False,
    )
    assert not bm._cross_replica_copy_enabled


def test_cross_replica_copy_needs_device_memory() -> None:
    """Without buffer handles there is nothing to copy with."""
    bm = make_manager({FULL: full()}, num_replicas=2)
    assert not bm._cross_replica_copy_enabled


def test_submit_page_copies_moves_the_page() -> None:
    """The destination page ends up holding the source replica's bytes."""
    memory = make_replica_kv_memory([FULL])
    bm = make_manager({FULL: full()}, num_replicas=2, replica_kv_memory=memory)

    num_bytes = bm._submit_page_copies(
        dst_replica=0,
        copies=[_PageCopy(leaf_id=FULL, dst_bid=3, src_bid=1, src_replica=1)],
    )

    dst = memory[0][FULL].buffers[0].to_numpy()
    assert (dst[3] == page_byte(1, 0, 0, 1)).all()
    # Neighbouring pages keep their own bytes.
    assert (dst[0] == page_byte(0, 0, 0, 0)).all()
    assert num_bytes == 8


def test_submit_page_copies_batches_leaves_and_shards() -> None:
    """Each leaf and each TP shard is copied from its own counterpart."""
    memory = make_replica_kv_memory([FULL, SLIDING], num_shards=2)
    bm = make_manager(
        {FULL: full(), SLIDING: sliding()},
        num_replicas=2,
        replica_kv_memory=memory,
    )

    num_bytes = bm._submit_page_copies(
        dst_replica=0,
        copies=[
            _PageCopy(leaf_id=FULL, dst_bid=2, src_bid=0, src_replica=1),
            _PageCopy(leaf_id=SLIDING, dst_bid=3, src_bid=1, src_replica=1),
        ],
    )

    for shard in range(2):
        full_pages = memory[0][FULL].buffers[shard].to_numpy()
        sliding_pages = memory[0][SLIDING].buffers[shard].to_numpy()
        assert (full_pages[2] == page_byte(1, 0, shard, 0)).all()
        assert (sliding_pages[3] == page_byte(1, 1, shard, 1)).all()

    # 2 leaves x 2 shards x 8 bytes per page.
    assert num_bytes == 32


def test_submit_page_copies_no_op_when_empty() -> None:
    memory = make_replica_kv_memory([FULL])
    bm = make_manager({FULL: full()}, num_replicas=2, replica_kv_memory=memory)
    before = memory[0][FULL].buffers[0].to_numpy().copy()

    num_bytes = bm._submit_page_copies(dst_replica=0, copies=[])

    assert (memory[0][FULL].buffers[0].to_numpy() == before).all()
    assert num_bytes == 0


def test_cross_replica_lookup_finds_a_remote_hit() -> None:
    """Hashes held only by another replica count only when copies are on."""
    bm = make_manager({FULL: full()}, num_replicas=2)
    hashes = [b"a", b"b", b"c"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    assert bm._find_longest_device_prefix_cache_hit(hashes, 0, False) == 0
    assert bm._find_longest_device_prefix_cache_hit(hashes, 0, True) == 3


def test_cross_replica_lookup_needs_every_leaf_of_the_group() -> None:
    """The group's leaves are written in lockstep, so a partial hit is a miss."""
    bm = make_manager({VALUES: full(), SCALES: full()}, num_replicas=2)
    commit_hashes(bm, [VALUES], [b"a"], replica_idx=1)

    assert bm._find_longest_device_prefix_cache_hit([b"a"], 0, True) == 0

    commit_hashes(bm, [SCALES], [b"a"], replica_idx=1)
    assert bm._find_longest_device_prefix_cache_hit([b"a"], 0, True) == 1


def exhaustive_device_hit(
    bm: JengaBlockManager,
    hashes: Sequence[bytes],
    replica_idx: int,
    cross: bool,
) -> int:
    """The device hit from every leaf's full residency mask."""
    return longest_joint_prefix_hit(
        [
            (
                group.group_id.prefix_hit_shape(1),
                [
                    group.find_replica_with_hash(h, replica_idx, cross)
                    is not None
                    for h in hashes
                ],
            )
            for group in bm.groups.values()
        ]
    )


@pytest.mark.parametrize("cross_replica_copy", [False, True])
def test_device_hit_matches_an_exhaustive_scan(
    cross_replica_copy: bool,
) -> None:
    """Stopping the full leaves at their first miss changes no hit or price."""
    rng = random.Random(0)
    kinds = {
        FULL: full(),
        VALUES: full(),
        SLIDING: sliding(window=3),
        SCALES: sliding(window=6),
        "state": KVLeafInfo(1, KVCacheGroupId.recurrent()),
    }
    for _ in range(100):
        leaf_infos = dict(rng.sample(sorted(kinds.items()), rng.randint(1, 5)))
        bm = make_manager(
            leaf_infos,
            num_huge_blocks=256,
            enable_prefix_caching=True,
            num_replicas=4,
            replica_kv_memory=[{}] * 4,
            enable_dp_cross_replica_prefix_copy=cross_replica_copy,
        )
        ctx = make_ctx(num_tokens=13)
        hashes = bm._compute_block_hashes(ctx, [])
        density = rng.uniform(0.5, 1.0)
        for replica_idx in range(4):
            for leaf_id in leaf_infos:
                held = [h for h in hashes if rng.random() < density]
                commit_hashes(bm, [leaf_id], held, replica_idx)

        for replica_idx in range(4):
            for cross in (False, True):
                assert bm._find_longest_device_prefix_cache_hit(
                    hashes, replica_idx, cross
                ) == exhaustive_device_hit(bm, hashes, replica_idx, cross)
            local = bm._find_longest_device_prefix_cache_hit(
                hashes, replica_idx, False
            )
            assert bm._find_longest_cross_replica_hit(
                hashes, replica_idx, local
            ) == exhaustive_device_hit(bm, hashes, replica_idx, True)
        # The DP CE balancer's weights come from these.
        hits = bm.get_prefix_cache_hit_counts(ctx)
        local_hits = [
            exhaustive_device_hit(bm, hashes, replica_idx, False)
            for replica_idx in range(4)
        ]
        cross_hit = exhaustive_device_hit(bm, hashes, 0, True)
        assert [h.device_blocks for h in hits] == [
            cross_hit if cross_replica_copy and hit == max(local_hits) else hit
            for hit in local_hits
        ]


def test_a_claim_takes_over_the_chain_pricing_hashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = MagicMock(wraps=jenga_block_manager.compute_block_hashes)
    monkeypatch.setattr(jenga_block_manager, "compute_block_hashes", spy)
    bm = make_manager({FULL: full()}, enable_prefix_caching=True)
    ctx = make_ctx(num_tokens=5)

    bm.get_prefix_cache_hit_counts(ctx)
    bm.get_prefix_cache_hit_counts(ctx)
    bm.claim(ctx)
    bm.alloc(ctx)

    # Only pricing hashed the prompt from its root.
    assert [len(call.args[1]) for call in spy.call_args_list] == [0, 4]


def test_copy_prefix_from_peers_commits_the_blocks_locally() -> None:
    """The copies land in the local cache, unreferenced and ready to claim."""
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    bm._copy_prefix_from_peers(hashes, 0)

    local = bm.pools[0].prefix_caches[FULL]
    assert set(local) == set(hashes)
    assert all(local[block_hash].ref_cnt == 0 for block_hash in hashes)
    # 2 pages x 8 bytes per page.
    assert bm.metrics.cross_replica_bytes_copied == 16


def test_copy_prefix_from_peers_copies_nothing_without_room() -> None:
    """A pool with nothing free commits nothing and strands nothing."""
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    free = bm.pools[0].num_free_blocks(FULL)
    held = [bm.pools[0].alloc_block(FULL) for _ in range(free)]
    assert len(held) == free

    bm._copy_prefix_from_peers(hashes, 0)

    assert not bm.pools[0].prefix_caches[FULL]
    assert bm.pools[0].num_free_blocks(FULL) == 0


def test_lookup_serves_a_cross_replica_hit() -> None:
    """The whole remote run is returned, and stays local for the next request."""
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    hit_blocks, num_hit_blocks = bm._lookup_device_prefix_cache_hit(hashes, 0)

    assert num_hit_blocks == 2
    assert len(hit_blocks[FULL]) == 2
    assert set(bm.pools[0].prefix_caches[FULL]) == set(hashes)


def test_lookup_does_not_evict_the_local_part_of_the_hit() -> None:
    """Allocating for the remote half must not evict the local half.

    Regression: alloc_block evicts committed-but-unreferenced blocks, which
    is exactly what a finished request leaves, so copying in the remote
    blocks could destroy the prefix they were extending and claim_hit_blocks
    would raise KeyError.
    """
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=6,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=6),
    )
    local, remote = [b"a"], [b"b", b"c"]
    commit_hashes(bm, [FULL], local + remote, replica_idx=1)
    commit_hashes(bm, [FULL], local, replica_idx=0, release=True)
    local_block = bm.pools[0].prefix_caches[FULL][local[0]]

    # Squeeze replica 0 until the only way to serve the two remote blocks is
    # one pristine huge block plus the committed block holding ``a``.
    # alloc_block prefers a pristine huge block over evicting a commit, so
    # without that squeeze the eviction never happens.
    held = [bm.pools[0].alloc_block(FULL) for _ in range(3)]
    assert bm.pools[0].num_free_blocks(FULL) == 2
    assert len(held) == 3

    hit_blocks, num_hit_blocks = bm._lookup_device_prefix_cache_hit(
        local + remote, 0
    )

    # Holding ``a`` leaves room for one of the two remote pages, so nothing
    # is copied and the hit is the local block. ``a`` survives either way,
    # which is what this test is here for.
    assert num_hit_blocks == 1
    assert len(hit_blocks[FULL]) == 1
    assert hit_blocks[FULL][0] is local_block
    assert bm.pools[0].prefix_caches[FULL][local[0]] is local_block
    assert bm.metrics.cross_replica_bytes_copied == 0


def test_lookup_copies_the_remote_half_and_keeps_the_local_half() -> None:
    """With room, the hit is served from both replicas at once.

    The test above squeezes the pool until only part of the run fits. Here
    every page fits and the whole run comes back. The pool is roomy enough
    that alloc_block never has to consider evicting ``a``, so this covers
    the copy rather than the hold.
    """
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    local, remote = [b"a"], [b"b", b"c"]
    commit_hashes(bm, [FULL], local + remote, replica_idx=1)
    commit_hashes(bm, [FULL], local, replica_idx=0, release=True)
    local_block = bm.pools[0].prefix_caches[FULL][local[0]]

    hit_blocks, num_hit_blocks = bm._lookup_device_prefix_cache_hit(
        local + remote, 0
    )

    assert num_hit_blocks == 3
    assert set(bm.pools[0].prefix_caches[FULL]) == set(local + remote)
    # The block already here is reused, not copied over itself.
    assert hit_blocks[FULL][0] is local_block
    # Only the two remote pages moved: 2 x 8 bytes per page.
    assert bm.metrics.cross_replica_bytes_copied == 16


def test_copy_prefix_from_peers_reads_the_page_the_hash_lives_on() -> None:
    """The source page is picked by hash, not by position in the run."""
    memory = make_replica_kv_memory([FULL], num_pages=8)
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=memory,
    )
    commit_hashes(bm, [FULL], [b"x", b"y"], replica_idx=1)
    src_bid = bm.pools[1].prefix_caches[FULL][b"y"].bid
    assert src_bid != bm.pools[1].prefix_caches[FULL][b"x"].bid

    bm._copy_prefix_from_peers([b"y"], 0)

    dst_bid = bm.pools[0].prefix_caches[FULL][b"y"].bid
    dst = memory[0][FULL].buffers[0].to_numpy()
    assert (dst[dst_bid] == page_byte(1, 0, 0, src_bid)).all()


def test_copy_prefix_from_peers_serves_every_leaf_of_a_group() -> None:
    """A group's leaves move together, each from its own counterpart page."""
    memory = make_replica_kv_memory([VALUES, SCALES], num_pages=8)
    bm = make_manager(
        {VALUES: full(), SCALES: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=memory,
    )
    commit_hashes(bm, [VALUES, SCALES], [b"a"], replica_idx=1)

    bm._copy_prefix_from_peers([b"a"], 0)

    for leaf_no, leaf_id in enumerate((VALUES, SCALES)):
        src_bid = bm.pools[1].prefix_caches[leaf_id][b"a"].bid
        dst_bid = bm.pools[0].prefix_caches[leaf_id][b"a"].bid
        pages = memory[0][leaf_id].buffers[0].to_numpy()
        assert (pages[dst_bid] == page_byte(1, leaf_no, 0, src_bid)).all()

    # One block of the prefix, but a page in each leaf: 2 x 8 bytes. Counting
    # blocks would have reported 1 here and hidden the second leaf's cost.
    assert bm.metrics.cross_replica_bytes_copied == 16


def test_copy_prefix_from_peers_skips_leaves_already_present() -> None:
    """A half-present hash copies only the leaf that is missing."""
    bm = make_manager(
        {VALUES: full(), SCALES: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([VALUES, SCALES], num_pages=8),
    )
    commit_hashes(bm, [VALUES, SCALES], [b"a"], replica_idx=1)
    commit_hashes(bm, [VALUES], [b"a"], replica_idx=0, release=True)
    kept = bm.pools[0].prefix_caches[VALUES][b"a"]

    bm._copy_prefix_from_peers([b"a"], 0)

    # The leaf already holding the hash keeps its page rather than copying
    # over itself.
    assert bm.pools[0].prefix_caches[VALUES][b"a"] is kept
    assert b"a" in bm.pools[0].prefix_caches[SCALES]
    # Only the missing leaf's page moved: 1 x 8 bytes per page.
    assert bm.metrics.cross_replica_bytes_copied == 8


def test_copy_prefix_from_peers_hands_back_its_pages_when_allocation_fails() -> (
    None
):
    """A copy that does not all fit copies nothing and strands nothing.

    A page dropped here would be referenced by nothing and recorded
    nowhere, so no later release could ever find it.
    """
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    pool = bm.pools[0]
    # Squeeze the pool to one free page, so the second page is refused.
    squeeze = [
        pool.alloc_block(FULL) for _ in range(pool.num_free_blocks(FULL) - 1)
    ]
    assert pool.num_free_blocks(FULL) == 1

    bm._copy_prefix_from_peers(hashes, 0)

    assert pool.num_free_blocks(FULL) == 1
    assert all(block.ref_cnt == 1 for block in squeeze)
    assert not pool.prefix_caches[FULL]


def test_copy_prefix_from_peers_hands_back_its_pages_when_the_copy_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A driver failure must strand no pages either.

    Same leak as the allocation case, reached from the copy instead: the
    destinations are allocated but referenced by nothing and recorded
    nowhere, so no later release can find them.
    """
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)

    pool = bm.pools[0]
    free_before = pool.num_free_blocks(FULL)

    def explode(dst_replica: int, copies: Sequence[_PageCopy]) -> int:
        raise RuntimeError("driver said no")

    monkeypatch.setattr(bm, "_submit_page_copies", explode)

    with pytest.raises(RuntimeError, match="driver said no"):
        bm._copy_prefix_from_peers(hashes, 0)

    assert pool.num_free_blocks(FULL) == free_before
    assert not pool.prefix_caches[FULL]


def test_lookup_falls_back_to_the_local_hit_without_room() -> None:
    """No room to copy into degrades to what this replica already holds."""
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL], num_pages=8),
    )
    local_hash, remote_hash = b"a", b"b"
    commit_hashes(bm, [FULL], [local_hash], replica_idx=0)
    commit_hashes(bm, [FULL], [local_hash, remote_hash], replica_idx=1)

    free = bm.pools[0].num_free_blocks(FULL)
    held = [bm.pools[0].alloc_block(FULL) for _ in range(free)]
    assert len(held) == free

    _, num_hit_blocks = bm._lookup_device_prefix_cache_hit(
        [local_hash, remote_hash], 0
    )

    assert num_hit_blocks == 1


def test_lookup_copies_nothing_when_the_feature_is_off() -> None:
    """With the flag off, a remote prefix stays remote and no page moves."""
    memory = make_replica_kv_memory([FULL], num_pages=8)
    bm = make_manager(
        {FULL: full()},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=memory,
        enable_dp_cross_replica_prefix_copy=False,
    )
    hashes = [b"a", b"b"]
    commit_hashes(bm, [FULL], hashes, replica_idx=1)
    before = memory[0][FULL].buffers[0].to_numpy().copy()

    _, num_hit_blocks = bm._lookup_device_prefix_cache_hit(hashes, 0)

    assert num_hit_blocks == 0
    assert not bm.pools[0].prefix_caches[FULL]
    assert (memory[0][FULL].buffers[0].to_numpy() == before).all()
    assert bm.metrics.cross_replica_bytes_copied == 0


def test_cross_replica_lookup_finds_a_remote_window() -> None:
    """A sliding-window group resumes from a run held by another replica."""
    bm = make_manager(
        {SLIDING: sliding(window=3)}, block_size=1, num_replicas=2
    )
    hashes = [b"a", b"b", b"c"]
    commit_hashes(bm, [SLIDING], hashes, replica_idx=1)

    assert bm._find_longest_device_prefix_cache_hit(hashes, 0, False) == 0
    assert bm._find_longest_device_prefix_cache_hit(hashes, 0, True) == 3


def test_lookup_serves_a_cross_replica_window() -> None:
    """A windowed group copies in its window and nulls what sits below it.

    ``claimable_hashes`` and ``claim_hit_blocks`` derive the window bound
    separately, so this covers the two agreeing on the real path.
    """
    bm = make_manager(
        {SLIDING: sliding(window=3)},
        num_huge_blocks=8,
        block_size=1,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([SLIDING], num_pages=8),
    )
    hashes = [b"a", b"b", b"c"]
    commit_hashes(bm, [SLIDING], hashes, replica_idx=1)

    hit_blocks, num_hit_blocks = bm._lookup_device_prefix_cache_hit(hashes, 0)

    assert num_hit_blocks == 3
    # Only the two blocks the window still reads were worth copying.
    assert set(bm.pools[0].prefix_caches[SLIDING]) == {b"b", b"c"}
    assert bm.metrics.cross_replica_bytes_copied == 16

    row = hit_blocks[SLIDING]
    assert len(row) == 3
    assert row[0] is bm.pools[0].null_little_blocks[SLIDING]
    assert not any(block.is_null for block in row[1:])


def test_lookup_copies_nothing_when_the_window_cannot_be_made_local() -> None:
    """Full pages are not copied when the window they need cannot follow.

    Without the window the hit cannot grow, so the full pages would be
    copied for nothing and evict other commits on the way in.
    """
    bm = make_manager(
        {FULL: full(), SLIDING: sliding(window=3)},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL, SLIDING], num_pages=8),
    )
    hashes = [b"a", b"b", b"c"]
    commit_hashes(bm, [FULL, SLIDING], hashes, replica_idx=1)
    commit_hashes(bm, [FULL, SLIDING], hashes[:1], replica_idx=0)
    pool = bm.pools[0]
    # Room for the two missing full pages, not for the window's two as well.
    squeeze = [pool.alloc_block(FULL) for _ in range(2)]
    assert pool.num_free_blocks(FULL) == 2

    _, num_hit_blocks = bm._lookup_device_prefix_cache_hit(hashes, 0)

    assert num_hit_blocks == 1
    assert set(pool.prefix_caches[FULL]) == {b"a"}
    assert bm.metrics.cross_replica_bytes_copied == 0
    assert pool.num_free_blocks(FULL) == 2
    assert all(block.ref_cnt == 1 for block in squeeze)


def test_lookup_skips_the_copy_when_no_peer_holds_a_longer_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit the replica already serves in full costs no copy pass."""
    bm = make_manager(
        {FULL: full(), SLIDING: sliding(window=3)},
        num_huge_blocks=8,
        num_replicas=2,
        replica_kv_memory=make_replica_kv_memory([FULL, SLIDING], num_pages=8),
    )
    hashes = [b"a", b"b", b"c"]
    for replica_idx in range(2):
        commit_hashes(bm, [FULL, SLIDING], hashes[:2], replica_idx)
    copy = MagicMock(wraps=bm._copy_prefix_from_peers)
    monkeypatch.setattr(bm, "_copy_prefix_from_peers", copy)

    _, num_hit_blocks = bm._lookup_device_prefix_cache_hit(hashes, 0)

    assert num_hit_blocks == 2
    copy.assert_not_called()


def test_occupancy_adds_up_to_the_pool_counts() -> None:
    bm = make_manager(
        {VALUES: full(ratio=1), SCALES: full(ratio=4)},
        num_huge_blocks=16,
        enable_prefix_caching=True,
    )
    # A finished request leaves its prefix committed but unreferenced.
    finished = make_ctx_with_tokens([1, 2, 3, 4])
    bm.claim(finished)
    decode(bm, finished)
    bm.release(finished)
    running = make_ctx_with_tokens([9, 8])
    bm.claim(running)
    bm.alloc(running)

    occupancy = bm.occupancy()
    held = bm.get_req_blocks_per_leaf(running)
    little = bm.little_block_count()
    pool = bm.pools[0]
    for leaf_id, leaf in occupancy.leaves.items():
        assert leaf.used == len(held[leaf_id])
        assert leaf.evictable == len(pool.prefix_caches[leaf_id]) > 0
        assert leaf.evictable + leaf.empty == little[leaf_id].free
        assert leaf.total == little[leaf_id].total
        assert leaf.pressure_pct == little[leaf_id].used_pct

    huge = bm.huge_block_count()
    evictable = sum(
        leaf.evictable_huge_blocks for leaf in occupancy.leaves.values()
    )
    used = sum(leaf.used_huge_blocks for leaf in occupancy.leaves.values())
    assert used > 0 and evictable > 0
    assert evictable + occupancy.empty_huge_blocks == huge.free
    assert used + evictable + occupancy.empty_huge_blocks == huge.total
