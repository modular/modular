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
"""Pair-CTA K ring hand-off on the SM100 depth=512 kernel's partial last tile.

Gemma 4 31B global-attention geometry: 32 Q / 4 KV heads, head_dim 512,
causal, page size 128. A spec-decode verify step (K+1 query tokens on a long
cache) routes to `mha_sm100_depth512_dispatch` because `q_len * group > 32`.

Each KV tile is BN=256 keys; the leader CTA loads keys [0, 128) of the tile
and the peer loads [128, 256). When the last tile holds at most 128 valid
keys, the peer's K half has no valid page. The load warp used to skip that
page and have the leader expect only its own bytes, so the leader alone
could complete those K fills, and the MMA could consume and release a ring
slot before the peer had acquired it. The peer's parity wait on that slot
then saw two phase flips instead of one and spun forever, while the MMA
waited on the peer's next fill: a hang in spec-decode verify that served
Gemma 4 31B engines hit within the first request.

The `_slow_peer` build sets `D512_PEER_LAST_TILE_DELAY_NS`, which makes the
peer's load warp sleep before the last tile so the leader and the MMA always
run ahead of it. Before the fix that build hangs on every multi-tile case
below; the test target's short timeout turns the hang into a failure. Both
builds also check the output against the naive kernel.
"""

from std.collections import Set
from std.math import align_up, ceildiv, inf, isfinite, rsqrt
from std.random import random_ui64, seed
from std.testing import assert_equal

from max.gpu.host import DeviceContext
from layout import Coord, Idx, TileTensor, row_major
from layout._fillers import random
from kv_cache.types import (
    KVCacheStaticParams,
    PagedKVCacheCollection,
)
from nn.attention.gpu.mha import flash_attention, mha_gpu_naive
from nn.attention.mha_mask import CausalMask

comptime _LUT_TAIL_PAD = 16


def run_cases[
    dtype: DType
](
    q_len: Int, cache_lo: Int, cache_hi: Int, step: Int, ctx: DeviceContext
) raises -> Int:
    comptime ref_dtype = DType.bfloat16
    comptime page_size = 128
    comptime num_q_heads = 32
    comptime kv_params = KVCacheStaticParams(num_heads=4, head_size=512)
    comptime head_size = kv_params.head_size
    comptime group = num_q_heads // kv_params.num_heads
    comptime num_layers = 1
    var scale = rsqrt(Float32(head_size))

    var max_ctx = cache_hi + q_len
    var total_length = q_len

    comptime Collection = PagedKVCacheCollection[
        dtype,
        kv_params,
        page_size,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    comptime RefCollection = PagedKVCacheCollection[
        ref_dtype,
        kv_params,
        page_size,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](2)
    var cache_len_host = ctx.enqueue_create_host_buffer[.uint32](1)
    var row_offsets_dev = ctx.enqueue_create_buffer[.uint32](2)
    var cache_len_dev = ctx.enqueue_create_buffer[.uint32](1)

    var q_size = total_length * num_q_heads * head_size
    var q_ref_host = ctx.enqueue_create_host_buffer[ref_dtype](q_size)
    random(
        TileTensor(
            q_ref_host,
            row_major(total_length, Idx[num_q_heads], Idx[head_size]),
        ),
        min=-1,
        max=1,
    )
    var q_host = ctx.enqueue_create_host_buffer[dtype](q_size)
    for i in range(q_size):
        q_host[i] = q_ref_host[i].cast[dtype]()
        q_ref_host[i] = q_host[i].cast[ref_dtype]()
    var q_dev = ctx.enqueue_create_buffer[dtype](q_size)
    var q_ref_dev = ctx.enqueue_create_buffer[ref_dtype](q_size)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(q_ref_dev, q_ref_host)

    var num_blocks = ceildiv(max_ctx, page_size) + 4
    comptime BlocksLayout = Collection.blocks_tt_layout
    var blocks_shape = Coord[*BlocksLayout.shape_types]()
    blocks_shape[0] = Int64(num_blocks)
    blocks_shape[2] = Int64(num_layers)
    var blocks_strides = Coord[*BlocksLayout.stride_types]()
    blocks_strides[0] = Int64(
        2 * num_layers * page_size * kv_params.num_heads * head_size
    )
    blocks_strides[1] = Int64(
        num_layers * page_size * kv_params.num_heads * head_size
    )
    var blocks_layout = BlocksLayout(blocks_shape, blocks_strides)
    var kv_size = (
        num_blocks
        * 2
        * num_layers
        * page_size
        * kv_params.num_heads
        * head_size
    )
    var kv_ref_host = ctx.enqueue_create_host_buffer[ref_dtype](kv_size)
    random(TileTensor(kv_ref_host, blocks_layout))
    var kv_host = ctx.enqueue_create_host_buffer[dtype](kv_size)
    for i in range(kv_size):
        kv_host[i] = kv_ref_host[i].cast[dtype]()
        kv_ref_host[i] = kv_host[i].cast[ref_dtype]()
    var kv_dev = ctx.enqueue_create_buffer[dtype](kv_size)
    var kv_ref_dev = ctx.enqueue_create_buffer[ref_dtype](kv_size)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(kv_ref_dev, kv_ref_host)

    var lut_cols = align_up(ceildiv(max_ctx, page_size), 8) + _LUT_TAIL_PAD
    var lut_host = ctx.enqueue_create_host_buffer[.uint32](lut_cols)
    var used = Set[Int]()
    for b in range(lut_cols):
        lut_host[b] = 0
    for b in range(ceildiv(max_ctx, page_size)):
        var r = Int(random_ui64(0, UInt64(num_blocks - 1)))
        while r in used:
            r = Int(random_ui64(0, UInt64(num_blocks - 1)))
        used.add(r)
        lut_host[b] = UInt32(r)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](lut_cols)
    ctx.enqueue_copy(lut_dev, lut_host)

    var row_offsets_tt = (
        TileTensor(row_offsets_dev, row_major(Int64(2)))
        .as_imm()
        .as_unsafe_any_origin()
    )
    var cache_len_tt = (
        TileTensor(cache_len_dev, row_major(Int64(1)))
        .as_imm()
        .as_unsafe_any_origin()
    )
    var lut_tt = (
        TileTensor(lut_dev, row_major(Int64(1), Int64(lut_cols)))
        .as_imm()
        .as_unsafe_any_origin()
    )
    var q_tt = TileTensor(
        q_dev, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    ).as_imm()
    var q_ref_tt = TileTensor(
        q_ref_dev, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    ).as_imm()
    var kv_tt = TileTensor(kv_dev, blocks_layout)
    var kv_ref_tt = TileTensor(kv_ref_dev, blocks_layout)

    var out_size = q_size
    var out_dev = ctx.enqueue_create_buffer[ref_dtype](out_size)
    var ref_dev = ctx.enqueue_create_buffer[ref_dtype](out_size)
    var out_tt = TileTensor(
        out_dev, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    )
    var ref_tt = TileTensor(
        ref_dev, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    )
    var out_host = ctx.enqueue_create_host_buffer[ref_dtype](out_size)
    var ref_host = ctx.enqueue_create_host_buffer[ref_dtype](out_size)

    var failures = 0
    for cache_len in range(cache_lo, cache_hi + 1, step):
        var num_keys = cache_len + q_len
        print(t"  dtype={dtype} q_len={q_len} cache={cache_len}", flush=True)
        row_offsets_host[0] = 0
        row_offsets_host[1] = UInt32(q_len)
        cache_len_host[0] = UInt32(cache_len)
        ctx.enqueue_copy(row_offsets_dev, row_offsets_host)
        ctx.enqueue_copy(cache_len_dev, cache_len_host)
        var coll = Collection(
            kv_tt.as_unsafe_any_origin(),
            cache_len_tt,
            lut_tt,
            UInt32(q_len),
            UInt32(num_keys),
        )
        var ref_coll = RefCollection(
            kv_ref_tt.as_unsafe_any_origin(),
            cache_len_tt,
            lut_tt,
            UInt32(q_len),
            UInt32(num_keys),
        )
        flash_attention[ragged=True](
            out_tt,
            q_tt,
            coll.get_key_cache(0),
            coll.get_value_cache(0),
            CausalMask(),
            row_offsets_tt,
            scale,
            ctx,
        )
        mha_gpu_naive[ragged=True](
            q_ref_tt,
            ref_coll.get_key_cache(0),
            ref_coll.get_value_cache(0),
            CausalMask(),
            ref_tt,
            row_offsets_tt,
            scale,
            1,
            q_len,
            num_keys,
            num_q_heads,
            head_size,
            group,
            ctx,
        )
        ctx.enqueue_copy(out_host, out_dev)
        ctx.enqueue_copy(ref_host, ref_dev)
        ctx.synchronize()
        var max_diff: Float32 = 0
        for i in range(out_size):
            var d = abs(
                out_host[i].cast[.float32]() - ref_host[i].cast[.float32]()
            )
            if not isfinite(d):
                max_diff = inf[DType.float32]()
                break
            max_diff = max(max_diff, d)
        var tol: Float32 = 0.05 if dtype.is_float8() else 0.02
        if max_diff > tol:
            failures += 1
            print(t"    MISMATCH max_diff={max_diff}", flush=True)

    _ = q_dev^
    _ = q_ref_dev^
    _ = kv_dev^
    _ = kv_ref_dev^
    _ = lut_dev^
    _ = row_offsets_dev^
    _ = cache_len_dev^
    _ = out_dev^
    _ = ref_dev^
    return failures


def main() raises:
    seed(1234)
    with DeviceContext() as ctx:
        var fails = 0
        # (q_len, cache_len): the first five leave the last 256-key tile with
        # 1..128 keys (peer K half empty; 380+4 is the 128 boundary). The
        # rest are controls: 129 keys in the last tile, one full tile, a
        # 192-key last tile, and a single partial tile.
        var q_lens = [8, 8, 8, 8, 4, 8, 6, 8, 8]
        var cache_lens = [292, 329, 600, 880, 380, 889, 250, 440, 120]
        for i in range(len(q_lens)):
            fails += run_cases[DType.float8_e4m3fn](
                q_lens[i], cache_lens[i], cache_lens[i], 1, ctx
            )
            fails += run_cases[DType.bfloat16](
                q_lens[i], cache_lens[i], cache_lens[i], 1, ctx
            )
        assert_equal(fails, 0)
