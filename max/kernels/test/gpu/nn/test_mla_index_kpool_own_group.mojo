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
"""Own-group selection of the pooled indexer, as Hy4-flash does it.

A query at position `s` keeps the best `pool_topk` pools strictly before its
own group `s // kpool`, then its own group `[kpool * (s // kpool), s]`
unconditionally. GLM-5.3-Flash instead ranks every pool whose last token the
query sees, so the two rules differ whenever the query is the last token of its
group: GLM can pick that group as a pool, Hy4 only ever sees it as the tail.

The test builds the pooled cache as GLM lays it out, runs the indexer with
`own_group` and `kpool_expand_topk_kernel` with `own_group`, and checks:

- every selected pool is strictly before the query's own group, and exactly
  `min(pool_topk, own group)` pools are selected;
- the selection overlaps an exact host top-k over those pools;
- the expanded row is the selected pools' positions in selection order, then
  the own group's positions through the query, then `-1`, and its length is
  `SparseRowLayout.valid_len`.

Rows that are the last token of a group carry a pool that outscores every
other, the pool the GLM rule would pick. A control launch without `own_group`
checks the GLM rule does pick it, so the test fails if `own_group` is a no-op.
"""

from std.math import ceildiv, log1p
from std.random import rand, random_ui64, seed
from std.collections import Set
from std.testing import assert_equal, assert_true

from max.gpu.host import DeviceContext
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from nn.attention.gpu.mla_common import SparseRowLayout
from nn.attention.gpu.mla_index_fp8 import mla_indexer_ragged_float8_paged
from nn.attention.gpu.mla_index_kpool import (
    KPOOL_EXPAND_BLOCK_SIZE,
    kpool_expand_topk_kernel,
)
from nn.attention.mha_mask import MaskName

comptime NUM_HEADS = 32
comptime DEPTH = 128
comptime KPOOL = 4
comptime ROW_WIDTH = DEPTH // KPOOL
comptime PAGE_SIZE = 128
# Hy4-flash: `index_topk // kpool - 1` pools plus the own group.
comptime POOL_TOPK = 511
comptime OUT_WIDTH = POOL_TOPK * KPOOL + KPOOL
comptime MIN_MEAN_OVERLAP = 0.95
# The pool a GLM-rule query could pick as its own outscores any other.
comptime OWN_POOL_BOOST = Float32(1000)


def run_case(
    cache_lens: List[Int], seq_lens: List[Int], ctx: DeviceContext
) raises:
    """Runs the selection over a ragged batch and grades it.

    Args:
        cache_lens: Cached-prefix length per request.
        seq_lens: New tokens per request.
        ctx: Device context.
    """
    var batch_size = len(cache_lens)
    var total_seq_len = 0
    var max_seq_len = 0
    var max_cache_len = 0
    for b in range(batch_size):
        total_seq_len += seq_lens[b]
        max_seq_len = max(max_seq_len, seq_lens[b])
        max_cache_len = max(max_cache_len, cache_lens[b])

    var max_tokens = max_cache_len + max_seq_len
    var pages_per_seq = ceildiv(max_tokens, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq + 4
    var max_pools = max_tokens // KPOOL

    comptime page_stride = PAGE_SIZE * ROW_WIDTH
    comptime scale_page_stride = PAGE_SIZE
    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=ROW_WIDTH, is_mla=True
    )

    var pooled = ctx.enqueue_create_host_buffer[DType.float8_e4m3fn](
        batch_size * max_pools * DEPTH
    )
    rand(pooled.as_span())
    var pool_scale = ctx.enqueue_create_host_buffer[DType.float32](
        batch_size * max_pools
    )
    rand(pool_scale.as_span())
    # An exponential tail makes the top of the ranking decisive.
    for i in range(batch_size * max_pools):
        var u = Float64(pool_scale[i])
        pool_scale[i] = Float32(-log1p(-min(u, 0.999999)))
    # The pool a query that ends its group would pick under the GLM rule.
    for b in range(batch_size):
        for t in range(seq_lens[b]):
            var visible = cache_lens[b] + t + 1
            if visible % KPOOL == 0:
                pool_scale[
                    b * max_pools + visible // KPOOL - 1
                ] = OWN_POOL_BOOST

    var q_host = ctx.enqueue_create_host_buffer[DType.float8_e4m3fn](
        total_seq_len * NUM_HEADS * DEPTH
    )
    rand(q_host.as_span())
    var qs_host = ctx.enqueue_create_host_buffer[DType.float32](
        total_seq_len * NUM_HEADS
    )
    rand(qs_host.as_span())

    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size * pages_per_seq
    )
    var used = Set[Int]()
    for i in range(batch_size * pages_per_seq):
        var blk = Int(random_ui64(0, UInt64(num_blocks - 1)))
        while blk in used:
            blk = Int(random_ui64(0, UInt64(num_blocks - 1)))
        used.add(blk)
        lut_host[i] = UInt32(blk)

    # Scatter each pool over its `KPOOL` token rows, as the pooled cache store
    # does. Every other byte is random.
    var k_len = num_blocks * page_stride
    var ks_len = num_blocks * scale_page_stride
    var k_host = ctx.enqueue_create_host_buffer[DType.float8_e4m3fn](k_len)
    var ks_host = ctx.enqueue_create_host_buffer[DType.float32](ks_len)
    rand(k_host.as_span())
    rand(ks_host.as_span())
    for b in range(batch_size):
        var num_pools = (cache_lens[b] + seq_lens[b]) // KPOOL
        for p in range(num_pools):
            for member in range(KPOOL):
                var tok = p * KPOOL + member
                var page, row = divmod(tok, PAGE_SIZE)
                var blk = Int(lut_host[b * pages_per_seq + page])
                for j in range(ROW_WIDTH):
                    k_host[blk * page_stride + row * ROW_WIDTH + j] = pooled[
                        (b * max_pools + p) * DEPTH + member * ROW_WIDTH + j
                    ]
                ks_host[blk * scale_page_stride + row] = pool_scale[
                    b * max_pools + p
                ]

    var offsets_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size + 1
    )
    offsets_host[0] = 0
    for b in range(batch_size):
        offsets_host[b + 1] = offsets_host[b] + UInt32(seq_lens[b])
    var cache_lens_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size
    )
    for b in range(batch_size):
        cache_lens_host[b] = UInt32(cache_lens[b])

    var q_dev = ctx.enqueue_create_buffer[DType.float8_e4m3fn](
        total_seq_len * NUM_HEADS * DEPTH
    )
    var qs_dev = ctx.enqueue_create_buffer[DType.float32](
        total_seq_len * NUM_HEADS
    )
    var k_dev = ctx.enqueue_create_buffer[DType.float8_e4m3fn](k_len)
    var ks_dev = ctx.enqueue_create_buffer[DType.float32](ks_len)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](
        batch_size * pages_per_seq
    )
    var offsets_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    var cache_lens_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    var pool_ids_dev = ctx.enqueue_create_buffer[DType.int32](
        total_seq_len * POOL_TOPK
    )
    var glm_ids_dev = ctx.enqueue_create_buffer[DType.int32](
        total_seq_len * POOL_TOPK
    )
    var rows_dev = ctx.enqueue_create_buffer[DType.int32](
        total_seq_len * OUT_WIDTH
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(qs_dev, qs_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(ks_dev, ks_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(offsets_dev, offsets_host)
    ctx.enqueue_copy(cache_lens_dev, cache_lens_host)

    comptime Collection = PagedKVCacheCollection[
        DType.float8_e4m3fn,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
        scale_dtype_=DType.float32,
        quantization_granularity_=DEPTH,
    ]
    var k_collection = Collection(
        rebind[Collection.blocks_tt_type](
            TileTensor(
                k_dev,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[ROW_WIDTH],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lens_dev, row_major(Int64(batch_size)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(Int64(batch_size), Int64(pages_per_seq)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_seq_len),
        UInt32(max_cache_len),
        rebind[Collection.scales_tt_type](
            TileTensor(
                ks_dev,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[1],
                ),
            ).as_unsafe_any_origin()
        ),
        page_stride=page_stride,
        scales_page_stride=scale_page_stride,
    )

    # The Hy4 rule, then the GLM rule as a control on the same cache.
    mla_indexer_ragged_float8_paged[
        DType.float8_e4m3fn,
        type_of(k_collection),
        NUM_HEADS,
        DEPTH,
        POOL_TOPK,
        MaskName.CAUSAL.name,
        kpool=KPOOL,
        own_group=True,
    ](
        TileTensor(pool_ids_dev, row_major(total_seq_len, POOL_TOPK)),
        TileTensor(q_dev, row_major(total_seq_len, NUM_HEADS, DEPTH)),
        TileTensor(qs_dev, row_major(total_seq_len, NUM_HEADS)),
        TileTensor(offsets_dev, row_major(batch_size + 1)),
        k_collection,
        UInt32(0),
        ctx,
    )
    mla_indexer_ragged_float8_paged[
        DType.float8_e4m3fn,
        type_of(k_collection),
        NUM_HEADS,
        DEPTH,
        POOL_TOPK,
        MaskName.CAUSAL.name,
        kpool=KPOOL,
    ](
        TileTensor(glm_ids_dev, row_major(total_seq_len, POOL_TOPK)),
        TileTensor(q_dev, row_major(total_seq_len, NUM_HEADS, DEPTH)),
        TileTensor(qs_dev, row_major(total_seq_len, NUM_HEADS)),
        TileTensor(offsets_dev, row_major(batch_size + 1)),
        k_collection,
        UInt32(0),
        ctx,
    )

    var expand_out = TileTensor(rows_dev, row_major(total_seq_len, OUT_WIDTH))
    var expand_pools = TileTensor(
        pool_ids_dev, row_major(total_seq_len, POOL_TOPK)
    )
    var expand_iro = TileTensor(offsets_dev, row_major(batch_size + 1))
    var expand_clen = TileTensor(cache_lens_dev, row_major(batch_size))
    comptime expand_kernel = kpool_expand_topk_kernel[
        expand_out.LayoutType,
        expand_out.origin,
        type_of(expand_pools.as_imm()).LayoutType,
        ImmOrigin(expand_pools.origin),
        type_of(expand_iro.as_imm()).LayoutType,
        ImmOrigin(expand_iro.origin),
        type_of(expand_clen.as_imm()).LayoutType,
        expand_out.Engine,
        type_of(expand_pools.as_imm()).Engine,
        type_of(expand_iro.as_imm()).Engine,
        type_of(expand_clen.as_imm()).Engine,
        KPOOL,
        POOL_TOPK,
        True,
        True,
    ]
    ctx.enqueue_function[expand_kernel](
        expand_out,
        expand_pools.as_imm(),
        expand_iro.as_imm(),
        expand_clen.as_imm(),
        Int32(total_seq_len),
        grid_dim=(total_seq_len, 1, 1),
        block_dim=(KPOOL_EXPAND_BLOCK_SIZE, 1, 1),
    )
    var pool_ids = ctx.enqueue_create_host_buffer[DType.int32](
        total_seq_len * POOL_TOPK
    )
    var glm_ids = ctx.enqueue_create_host_buffer[DType.int32](
        total_seq_len * POOL_TOPK
    )
    var rows = ctx.enqueue_create_host_buffer[DType.int32](
        total_seq_len * OUT_WIDTH
    )
    ctx.enqueue_copy(pool_ids, pool_ids_dev)
    ctx.enqueue_copy(glm_ids, glm_ids_dev)
    ctx.enqueue_copy(rows, rows_dev)
    ctx.synchronize()

    comptime layout = SparseRowLayout(
        kpool=KPOOL, pool_topk=POOL_TOPK, select_tail=True, own_group=True
    )
    var overlap_sum = 0.0
    var glm_picks_own = 0
    var own_group_rows = 0
    var token = 0
    for b in range(batch_size):
        for t in range(seq_lens[b]):
            var visible = cache_lens[b] + t + 1
            var own = (visible - 1) // KPOOL
            var num_selected = min(POOL_TOPK, own)

            # Exact host top-k over the pools strictly before the own group.
            var scores = List[Float32](length=own, fill=0.0)
            for p in range(own):
                var acc: Float32 = 0.0
                for h in range(NUM_HEADS):
                    var dot: Float32 = 0.0
                    var q_base = (token * NUM_HEADS + h) * DEPTH
                    var k_base = (b * max_pools + p) * DEPTH
                    for d in range(DEPTH):
                        dot += (
                            q_host[q_base + d].cast[DType.float32]()
                            * pooled[k_base + d].cast[DType.float32]()
                        )
                    acc += max(dot, 0.0) * qs_host[token * NUM_HEADS + h]
                scores[p] = acc * pool_scale[b * max_pools + p]
            var expected = Set[Int]()
            var taken = List[Bool](length=own, fill=False)
            for _ in range(num_selected):
                var best = -1
                for p in range(own):
                    if not taken[p] and (best < 0 or scores[p] > scores[best]):
                        best = p
                taken[best] = True
                expected.add(best)

            var hits = 0
            var seen = Set[Int]()
            for i in range(POOL_TOPK):
                var pool = Int(pool_ids[token * POOL_TOPK + i])
                if i >= num_selected:
                    assert_equal(pool, -1, "a slot past the candidates")
                    continue
                assert_true(
                    pool >= 0 and pool < own,
                    "a pool at or after the query's own group was selected",
                )
                assert_true(pool not in seen, "a pool was selected twice")
                seen.add(pool)
                if pool in expected:
                    hits += 1
            overlap_sum += (
                Float64(hits) / Float64(num_selected) if num_selected else 1.0
            )

            # The row: selected pools in selection order, the own group
            # through the query, then `-1`.
            var col = 0
            for i in range(num_selected):
                var pool = Int(pool_ids[token * POOL_TOPK + i])
                for c in range(KPOOL):
                    assert_equal(
                        Int(rows[token * OUT_WIDTH + col]),
                        pool * KPOOL + c,
                        String(t"pool position, token {token} column {col}"),
                    )
                    col += 1
            for pos in range(own * KPOOL, visible):
                assert_equal(
                    Int(rows[token * OUT_WIDTH + col]),
                    pos,
                    String(t"own group position, token {token} column {col}"),
                )
                col += 1
            assert_equal(col, layout.valid_len(visible), "valid_len")
            while col < OUT_WIDTH:
                assert_equal(
                    Int(rows[token * OUT_WIDTH + col]),
                    -1,
                    String(t"padding, token {token} column {col}"),
                )
                col += 1

            # Control: the GLM rule on the same cache.
            if visible % KPOOL == 0:
                own_group_rows += 1
                for i in range(POOL_TOPK):
                    if Int(glm_ids[token * POOL_TOPK + i]) == own:
                        glm_picks_own += 1
            token += 1

    var mean_overlap = overlap_sum / Float64(total_seq_len)
    print(
        t"  cache_lens= {cache_lens[0]} ...  tokens= {total_seq_len}  mean"
        t" overlap= {mean_overlap}  GLM rule picks the own pool on"
        t" {glm_picks_own} of {own_group_rows} group-ending rows"
    )
    assert_true(
        mean_overlap >= MIN_MEAN_OVERLAP,
        "own-group selection disagrees with the host top-k",
    )
    # The boosted pool ranks first under the GLM rule, so the control must
    # pick it on every group-ending row.
    assert_equal(
        glm_picks_own, own_group_rows, "the GLM-rule control did not pick it"
    )


def main() raises:
    seed(0)
    with DeviceContext() as ctx:
        print("own-group pooled selection, 511 pools of 4 plus the own group")
        # Ragged prefill: lengths not divisible by 4, rows that end a group,
        # a request that crosses 2048 visible tokens (the first row with more
        # pools than the budget) and one that starts past it.
        run_case([0, 2041, 4090], [9, 11, 6], ctx)
        # Decode, one row per request, across and past the budget.
        run_case([2046, 2047, 2048, 3000, 6143], [1, 1, 1, 1, 1], ctx)
