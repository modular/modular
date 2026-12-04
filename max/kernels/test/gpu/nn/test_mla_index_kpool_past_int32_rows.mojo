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
"""The pooled indexer cache addressed past 2^31 rows.

Hy4-flash's pooled FP8 indexer leaf has small pages, so a full B200 pool holds
more than 2^31 rows (`block * rows_per_block + row`), and MAX does not cap it
there (`int32_value_row_ids=False`). That is safe only while every reader and
writer of the leaf addresses the block and the row within it apart, or at 64
bits. This test runs one request twice, once on the lowest blocks and once on
blocks whose first row is past 2^31: the pool-and-store kernel writes the
pools, then the SM100 scorer selects over them, for a prefill and then a
decode step. The stored pages and the selections must match bit for bit, so
a 32-bit fold anywhere on the path fails it.

It runs Hy4-flash's `kpool = 4`, 32-byte rows, so the pool is 72 GiB. A
wider pool with smaller rows would be cheaper, but the prefill scorer does not
build at `kpool = 16`: its K ring is too shallow for 8-row copies.
"""

from std.math import ceildiv, cos, pow, sin
from std.random import rand, seed
from std.testing import assert_equal, assert_true

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from nn.attention.gpu.mla_index_fp8 import (
    BlockSplitTopk,
    mla_indexer_ragged_float8_paged,
)
from nn.attention.gpu.mla_index_kpool import kpool_pool_store_ragged_paged
from nn.attention.mha_mask import MaskName

comptime FP8 = DType.float8_e4m3fn
comptime NUM_HEADS = 32
comptime HEAD_DIM = 128
comptime KPOOL = 4
comptime POOLED_DIM = HEAD_DIM // KPOOL
comptime ROPE_DIM = 64
comptime PAGE_SIZE = 128
comptime POOL_TOPK = 64
comptime SCALE_UB = Float32(1200)
comptime NORM_EPS = Float32(1e-5)
comptime ROPE_THETA = Float64(1e7)

comptime PREFILL_LEN = 2051
comptime TOTAL_LEN = PREFILL_LEN + 1
comptime PAGES = ceildiv(TOTAL_LEN, PAGE_SIZE)
# Rows a block spans in the pooled leaf: one layer of `PAGE_SIZE` rows.
comptime ROWS_PER_BLOCK = PAGE_SIZE
# The first high block's first row is past 2^31.
comptime HIGH_BLOCK = (1 << 31) // ROWS_PER_BLOCK + 3
comptime NUM_BLOCKS = HIGH_BLOCK + PAGES
comptime POOL_PAGE = PAGE_SIZE * POOLED_DIM
comptime SCALE_PAGE = PAGE_SIZE

comptime pool_params = KVCacheStaticParams(
    num_heads=1, head_size=POOLED_DIM, is_mla=True
)
comptime PoolCollection = PagedKVCacheCollection[
    FP8,
    pool_params,
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
    scale_dtype_=DType.float32,
    quantization_granularity_=HEAD_DIM,
]
comptime key_params = KVCacheStaticParams(
    num_heads=1, head_size=HEAD_DIM, is_mla=True
)
comptime KeyCollection = PagedKVCacheCollection[
    .bfloat16,
    key_params,
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
]


struct Inputs:
    """The step's inputs, shared by both runs."""

    var k: DeviceBuffer[.bfloat16]
    var w_value: DeviceBuffer[.float32]
    var w_gate: DeviceBuffer[.float32]
    var ape: DeviceBuffer[.float32]
    var gamma: DeviceBuffer[.float32]
    var freqs: DeviceBuffer[.bfloat16]
    var q: DeviceBuffer[FP8]
    var q_s: DeviceBuffer[.float32]

    def __init__(out self, ctx: DeviceContext) raises:
        var k_host = ctx.enqueue_create_host_buffer[.bfloat16](
            TOTAL_LEN * HEAD_DIM
        )
        var wv_host = ctx.enqueue_create_host_buffer[.float32](
            HEAD_DIM * HEAD_DIM
        )
        var wg_host = ctx.enqueue_create_host_buffer[.float32](
            HEAD_DIM * HEAD_DIM
        )
        var ape_host = ctx.enqueue_create_host_buffer[.float32](
            KPOOL * HEAD_DIM
        )
        var gamma_host = ctx.enqueue_create_host_buffer[.float32](HEAD_DIM)
        var freqs_host = ctx.enqueue_create_host_buffer[.bfloat16](
            (TOTAL_LEN + KPOOL) * ROPE_DIM
        )
        var q_host = ctx.enqueue_create_host_buffer[FP8](
            TOTAL_LEN * NUM_HEADS * HEAD_DIM
        )
        var qs_host = ctx.enqueue_create_host_buffer[.float32](
            TOTAL_LEN * NUM_HEADS
        )
        ctx.synchronize()
        rand(k_host.unsafe_ptr(), TOTAL_LEN * HEAD_DIM)
        for i in range(TOTAL_LEN * HEAD_DIM):
            k_host[i] = k_host[i] * 4 - 2
        rand(wv_host.unsafe_ptr(), HEAD_DIM * HEAD_DIM)
        rand(wg_host.unsafe_ptr(), HEAD_DIM * HEAD_DIM)
        for i in range(HEAD_DIM * HEAD_DIM):
            wv_host[i] = (wv_host[i] - 0.5) * 0.4
            wg_host[i] = (wg_host[i] - 0.5) * 0.8
        rand(ape_host.unsafe_ptr(), KPOOL * HEAD_DIM)
        rand(gamma_host.unsafe_ptr(), HEAD_DIM)
        for c in range(HEAD_DIM):
            gamma_host[c] = gamma_host[c] + 0.5
        for pos in range(TOTAL_LEN + KPOOL):
            for pair in range(ROPE_DIM // 2):
                var angle = Float64(pos) / pow(
                    ROPE_THETA, Float64(2 * pair) / ROPE_DIM
                )
                freqs_host[pos * ROPE_DIM + 2 * pair] = Float32(
                    cos(angle)
                ).cast[.bfloat16]()
                freqs_host[pos * ROPE_DIM + 2 * pair + 1] = Float32(
                    sin(angle)
                ).cast[.bfloat16]()
        rand(q_host.unsafe_ptr(), TOTAL_LEN * NUM_HEADS * HEAD_DIM)
        rand(qs_host.unsafe_ptr(), TOTAL_LEN * NUM_HEADS)

        self.k = ctx.enqueue_create_buffer[.bfloat16](TOTAL_LEN * HEAD_DIM)
        self.w_value = ctx.enqueue_create_buffer[.float32](HEAD_DIM * HEAD_DIM)
        self.w_gate = ctx.enqueue_create_buffer[.float32](HEAD_DIM * HEAD_DIM)
        self.ape = ctx.enqueue_create_buffer[.float32](KPOOL * HEAD_DIM)
        self.gamma = ctx.enqueue_create_buffer[.float32](HEAD_DIM)
        self.freqs = ctx.enqueue_create_buffer[.bfloat16](
            (TOTAL_LEN + KPOOL) * ROPE_DIM
        )
        self.q = ctx.enqueue_create_buffer[FP8](
            TOTAL_LEN * NUM_HEADS * HEAD_DIM
        )
        self.q_s = ctx.enqueue_create_buffer[.float32](TOTAL_LEN * NUM_HEADS)
        ctx.enqueue_copy(self.k, k_host)
        ctx.enqueue_copy(self.w_value, wv_host)
        ctx.enqueue_copy(self.w_gate, wg_host)
        ctx.enqueue_copy(self.ape, ape_host)
        ctx.enqueue_copy(self.gamma, gamma_host)
        ctx.enqueue_copy(self.freqs, freqs_host)
        ctx.enqueue_copy(self.q, q_host)
        ctx.enqueue_copy(self.q_s, qs_host)
        ctx.synchronize()


def run_step(
    inputs: Inputs,
    first_block: Int,
    cache_len: Int,
    seq_len: Int,
    pool_dev: DeviceBuffer[FP8],
    scale_dev: DeviceBuffer[.float32],
    key_dev: DeviceBuffer[.bfloat16],
    ctx: DeviceContext,
) raises -> List[Int32]:
    """Stores the step's pools on `first_block` onward, then scores them.

    Returns:
        The step's selected pool ids, `[seq_len, POOL_TOPK]` flattened.
    """
    var lut_host = ctx.enqueue_create_host_buffer[.uint32](PAGES)
    var key_lut_host = ctx.enqueue_create_host_buffer[.uint32](PAGES)
    var iro_host = ctx.enqueue_create_host_buffer[.uint32](2)
    var clen_host = ctx.enqueue_create_host_buffer[.uint32](1)
    ctx.synchronize()
    for i in range(PAGES):
        lut_host[i] = UInt32(first_block + i)
        key_lut_host[i] = UInt32(i)
    iro_host[0] = 0
    iro_host[1] = UInt32(seq_len)
    clen_host[0] = UInt32(cache_len)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](PAGES)
    var key_lut_dev = ctx.enqueue_create_buffer[.uint32](PAGES)
    var iro_dev = ctx.enqueue_create_buffer[.uint32](2)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](1)
    var ids_dev = ctx.enqueue_create_buffer[.int32](seq_len * POOL_TOPK)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(key_lut_dev, key_lut_host)
    ctx.enqueue_copy(iro_dev, iro_host)
    ctx.enqueue_copy(clen_dev, clen_host)

    var pool_collection = PoolCollection(
        rebind[PoolCollection.blocks_tt_type](
            TileTensor(
                pool_dev,
                row_major(
                    Int64(NUM_BLOCKS),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[POOLED_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(clen_dev, row_major(Int64(1)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(Int64(1), Int64(PAGES)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(seq_len),
        UInt32(cache_len),
        rebind[PoolCollection.scales_tt_type](
            TileTensor(
                scale_dev,
                row_major(
                    Int64(NUM_BLOCKS),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[1],
                ),
            ).as_unsafe_any_origin()
        ),
        page_stride=POOL_PAGE,
        scales_page_stride=SCALE_PAGE,
    )
    # The key leaf keeps only a group's trailing tokens, so it stays on low
    # blocks with its own table.
    var key_collection = KeyCollection(
        rebind[KeyCollection.blocks_tt_type](
            TileTensor(
                key_dev,
                row_major(
                    Int64(PAGES),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[HEAD_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(clen_dev, row_major(Int64(1)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(key_lut_dev, row_major(Int64(1), Int64(PAGES)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(seq_len),
        UInt32(cache_len),
        page_stride=PAGE_SIZE * HEAD_DIM,
    )

    var k_t = TileTensor(
        inputs.k.unsafe_ptr().unsafe_offset(cache_len * HEAD_DIM),
        row_major(seq_len, HEAD_DIM),
    )
    var iro_t = TileTensor(iro_dev, row_major(2))
    var clen_t = TileTensor(clen_dev, row_major(1))
    kpool_pool_store_ragged_paged[
        head_dim=HEAD_DIM, kpool=KPOOL, rope_dim=ROPE_DIM
    ](
        k_t.as_imm(),
        TileTensor(inputs.w_value, row_major(HEAD_DIM, HEAD_DIM)).as_imm(),
        TileTensor(inputs.w_gate, row_major(HEAD_DIM, HEAD_DIM)).as_imm(),
        TileTensor(inputs.ape, row_major(KPOOL, HEAD_DIM)).as_imm(),
        TileTensor(inputs.gamma, row_major(HEAD_DIM)).as_imm(),
        TileTensor(
            inputs.freqs, row_major(TOTAL_LEN + KPOOL, ROPE_DIM)
        ).as_imm(),
        iro_t.as_imm(),
        clen_t.as_imm(),
        key_collection.get_key_cache(0),
        pool_collection.get_key_cache(0),
        NORM_EPS,
        SCALE_UB,
        ctx,
    )

    mla_indexer_ragged_float8_paged[
        FP8,
        type_of(pool_collection),
        NUM_HEADS,
        HEAD_DIM,
        POOL_TOPK,
        MaskName.CAUSAL.name,
        kpool=KPOOL,
        Topk=BlockSplitTopk[deterministic=True],
        own_group=True,
    ](
        TileTensor(ids_dev, row_major(seq_len, POOL_TOPK)),
        TileTensor(
            inputs.q.unsafe_ptr().unsafe_offset(
                cache_len * NUM_HEADS * HEAD_DIM
            ),
            row_major(seq_len, NUM_HEADS, HEAD_DIM),
        ).as_imm(),
        TileTensor(
            inputs.q_s.unsafe_ptr().unsafe_offset(cache_len * NUM_HEADS),
            row_major(seq_len, NUM_HEADS),
        ).as_imm(),
        iro_t.as_imm(),
        pool_collection,
        UInt32(0),
        ctx,
    )

    var ids_host = ctx.enqueue_create_host_buffer[.int32](seq_len * POOL_TOPK)
    ctx.enqueue_copy(ids_host, ids_dev)
    ctx.synchronize()
    var ids = List[Int32](capacity=seq_len * POOL_TOPK)
    for i in range(seq_len * POOL_TOPK):
        ids.append(ids_host[i])
    return ids^


def read_pages[
    dtype: DType
](
    buf: DeviceBuffer[dtype],
    first_block: Int,
    page_elems: Int,
    ctx: DeviceContext,
) raises -> List[Scalar[dtype]]:
    """Returns the request's pages of `buf`, starting at `first_block`."""
    var n = PAGES * page_elems
    var host = ctx.enqueue_create_host_buffer[dtype](n)
    ctx.enqueue_copy(
        host, buf.unsafe_ptr().unsafe_offset(first_block * page_elems)
    )
    ctx.synchronize()
    var out = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        out.append(host[i])
    return out^


def assert_same_ids(low: List[Int32], high: List[Int32], what: String) raises:
    assert_equal(len(low), len(high), what)
    var selected = 0
    for i in range(len(low)):
        assert_equal(low[i], high[i], String(t"{what}: slot {i}"))
        if low[i] >= 0:
            selected += 1
    assert_true(selected > 0, String(t"{what}: nothing was selected"))


def main() raises:
    seed(0)
    with DeviceContext() as ctx:
        var pool_dev = ctx.enqueue_create_buffer[FP8](NUM_BLOCKS * POOL_PAGE)
        var scale_dev = ctx.enqueue_create_buffer[.float32](
            NUM_BLOCKS * SCALE_PAGE
        )
        var key_dev = ctx.enqueue_create_buffer[.bfloat16](
            PAGES * PAGE_SIZE * HEAD_DIM
        )
        ctx.enqueue_memset(pool_dev, Scalar[FP8](0))
        ctx.enqueue_memset(scale_dev, Float32(0))
        ctx.enqueue_memset(key_dev, Scalar[.bfloat16](0))
        var inputs = Inputs(ctx)
        print(
            t"pooled leaf of {NUM_BLOCKS} blocks; the high run starts at row"
            t" {HIGH_BLOCK * ROWS_PER_BLOCK}"
        )

        # Each run is a prefill, then a decode step over the cache it built.
        var low_prefill = run_step(
            inputs, 0, 0, PREFILL_LEN, pool_dev, scale_dev, key_dev, ctx
        )
        var low_decode = run_step(
            inputs, 0, PREFILL_LEN, 1, pool_dev, scale_dev, key_dev, ctx
        )
        var high_prefill = run_step(
            inputs,
            HIGH_BLOCK,
            0,
            PREFILL_LEN,
            pool_dev,
            scale_dev,
            key_dev,
            ctx,
        )
        var high_decode = run_step(
            inputs,
            HIGH_BLOCK,
            PREFILL_LEN,
            1,
            pool_dev,
            scale_dev,
            key_dev,
            ctx,
        )

        var low_pool = read_pages(pool_dev, 0, POOL_PAGE, ctx)
        var high_pool = read_pages(pool_dev, HIGH_BLOCK, POOL_PAGE, ctx)
        var written = 0
        for i in range(len(low_pool)):
            assert_equal(
                low_pool[i].to_bits(),
                high_pool[i].to_bits(),
                String(t"pooled key byte {i}"),
            )
            if low_pool[i].to_bits() != 0:
                written += 1
        assert_true(written > 0, "the low run stored no pool")
        var low_scale = read_pages(scale_dev, 0, SCALE_PAGE, ctx)
        var high_scale = read_pages(scale_dev, HIGH_BLOCK, SCALE_PAGE, ctx)
        for i in range(len(low_scale)):
            assert_equal(
                low_scale[i].to_bits(),
                high_scale[i].to_bits(),
                String(t"pooled scale {i}"),
            )
        assert_same_ids(low_prefill, high_prefill, "prefill selection")
        assert_same_ids(low_decode, high_decode, "decode selection")
        print(t"PASS {written} stored bytes and both selections match")
