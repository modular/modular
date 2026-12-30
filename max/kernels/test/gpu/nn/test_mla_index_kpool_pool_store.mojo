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
"""Checks `kpool_pool_store_ragged_paged` against the Hy4-flash pooling math.

The reference is the compressed indexer's `pool_groups` followed by its group
rotary embedding, written out on the host (transformers PR 50903,
`HYV4FlashCompressedIndexer`): for each group of four normalized token keys,
fp32 value and gate projections, a per-channel softmax over the group biased by
`intra_group_ape`, an RMSNorm whose scale is the bfloat16-rounded weight (the
reference loads `key_norm` in bfloat16) held in fp32, with a bfloat16 result,
then the interleaved rotary embedding on the trailing 64 channels at the group's
first token, with bfloat16 cosines and sines, and a bfloat16 result.

The host quantizes nothing: the check dequantizes what the kernel stored (FP8
value times its float32 scale) and compares it with the bfloat16 reference
within what one FP8 rounding allows, so a wrong projection, norm, rotary
pairing or position fails by far more. The pooled cache and the token-key leaf
start as random bytes in every layer and page, and every byte the kernel is not
meant to write must come back unchanged.
"""

from std.math import ceildiv, cos, exp, pow, sin, sqrt
from std.random import rand, seed
from std.testing import assert_equal, assert_true

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.attention.gpu.mla_index_kpool import kpool_pool_store_ragged_paged

comptime HEAD_DIM = 128
comptime KPOOL = 4
comptime ROPE_DIM = 64
comptime NOPE_DIM = HEAD_DIM - ROPE_DIM
comptime POOLED_DIM = HEAD_DIM // KPOOL
comptime PAGE_SIZE = 128
comptime NUM_LAYERS = 2
comptime LAYER = 1
comptime SCALE_UB = Float32(1200)
comptime NORM_EPS = Float32(1e-5)
# The DSA rotary base of Hy4-flash's indexer.
comptime ROPE_THETA = Float64(1e7)
comptime FP8 = DType.float8_e4m3fn


@always_inline
def _bf16(x: Float64) -> Float64:
    """Rounds to bfloat16, as the reference casts its activations."""
    return Float64(Float32(x).cast[.bfloat16]().cast[.float32]())


def run_case(
    seq_lens: List[Int], cache_lens: List[Int], ctx: DeviceContext
) raises:
    """Runs one call and grades the pooled cache and the key leaf.

    Args:
        seq_lens: New tokens per request in this call.
        cache_lens: Cached-prefix length per request.
        ctx: Device context.
    """
    var batch = len(seq_lens)
    var total_tokens = 0
    var max_tokens = 0
    for r in range(batch):
        total_tokens += seq_lens[r]
        max_tokens = max(max_tokens, cache_lens[r] + seq_lens[r])

    # Every request's whole token-key history, normalized-key sized; the part
    # before `cache_lens` is what earlier calls cached.
    var history_base = List[Int]()
    var history_total = 0
    for r in range(batch):
        history_base.append(history_total)
        history_total += cache_lens[r] + seq_lens[r]
    var history = ctx.enqueue_create_host_buffer[.bfloat16](
        history_total * HEAD_DIM
    )
    var w_value_host = ctx.enqueue_create_host_buffer[.float32](
        HEAD_DIM * HEAD_DIM
    )
    var w_gate_host = ctx.enqueue_create_host_buffer[.float32](
        HEAD_DIM * HEAD_DIM
    )
    var ape_host = ctx.enqueue_create_host_buffer[.float32](KPOOL * HEAD_DIM)
    var gamma_host = ctx.enqueue_create_host_buffer[.float32](HEAD_DIM)
    var freqs_len = (max_tokens + KPOOL) * ROPE_DIM
    var freqs_host = ctx.enqueue_create_host_buffer[.bfloat16](freqs_len)
    var iro_host = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var clen_host = ctx.enqueue_create_host_buffer[.uint32](batch)
    ctx.synchronize()

    rand(history.unsafe_ptr(), history_total * HEAD_DIM)
    for i in range(history_total * HEAD_DIM):
        history[i] = history[i] * 4 - 2
    rand(w_value_host.unsafe_ptr(), HEAD_DIM * HEAD_DIM)
    rand(w_gate_host.unsafe_ptr(), HEAD_DIM * HEAD_DIM)
    for i in range(HEAD_DIM * HEAD_DIM):
        w_value_host[i] = (w_value_host[i] - 0.5) * 0.4
        w_gate_host[i] = (w_gate_host[i] - 0.5) * 0.8
    rand(ape_host.unsafe_ptr(), KPOOL * HEAD_DIM)
    for i in range(KPOOL * HEAD_DIM):
        ape_host[i] = (ape_host[i] - 0.5) * 2
    rand(gamma_host.unsafe_ptr(), HEAD_DIM)
    # The reference loads `key_norm` in bfloat16 (it is not in
    # `_keep_in_fp32_modules_strict`), so its weight holds bfloat16-rounded
    # values, which the kernel keeps in fp32.
    for c in range(HEAD_DIM):
        gamma_host[c] = (gamma_host[c] + 0.5).cast[.bfloat16]().cast[.float32]()
    # The rotary table the reference builds, rounded to bfloat16 as its
    # rotary embedding returns it.
    for pos in range(max_tokens + KPOOL):
        for pair in range(ROPE_DIM // 2):
            var inv_freq = 1.0 / pow(ROPE_THETA, Float64(2 * pair) / ROPE_DIM)
            var angle = Float64(pos) * inv_freq
            freqs_host[pos * ROPE_DIM + 2 * pair] = Float32(cos(angle)).cast[
                .bfloat16
            ]()
            freqs_host[pos * ROPE_DIM + 2 * pair + 1] = Float32(
                sin(angle)
            ).cast[.bfloat16]()

    # This call's rows of `history`, in ragged order.
    var k_host = ctx.enqueue_create_host_buffer[.bfloat16](
        total_tokens * HEAD_DIM
    )
    iro_host[0] = 0
    var row = 0
    for r in range(batch):
        iro_host[r + 1] = iro_host[r] + UInt32(seq_lens[r])
        clen_host[r] = UInt32(cache_lens[r])
        for t in range(seq_lens[r]):
            for c in range(HEAD_DIM):
                k_host[row * HEAD_DIM + c] = history[
                    (history_base[r] + cache_lens[r] + t) * HEAD_DIM + c
                ]
            row += 1

    # Paged caches: random pages, a reversed page table, a second layer.
    var pages_per_seq = ceildiv(max_tokens, PAGE_SIZE)
    var num_blocks = batch * pages_per_seq + 2
    var lut_len = batch * pages_per_seq
    var lut_host = ctx.enqueue_create_host_buffer[.uint32](lut_len)
    for i in range(lut_len):
        lut_host[i] = UInt32(num_blocks - 1 - i)

    comptime pool_page_stride = NUM_LAYERS * PAGE_SIZE * POOLED_DIM
    comptime scale_page_stride = NUM_LAYERS * PAGE_SIZE
    comptime key_page_stride = NUM_LAYERS * PAGE_SIZE * HEAD_DIM
    var kc_len = num_blocks * pool_page_stride
    var ks_len = num_blocks * scale_page_stride
    var kl_len = num_blocks * key_page_stride
    var kc_init = ctx.enqueue_create_host_buffer[FP8](kc_len)
    var ks_init = ctx.enqueue_create_host_buffer[.float32](ks_len)
    var kl_init = ctx.enqueue_create_host_buffer[.bfloat16](kl_len)
    ctx.synchronize()
    rand(kc_init.unsafe_ptr(), kc_len)
    rand(ks_init.unsafe_ptr(), ks_len)
    rand(kl_init.unsafe_ptr(), kl_len)
    # The key leaf holds each request's earlier members of its incomplete
    # group, which previous calls stashed.
    for r in range(batch):
        for pos in range((cache_lens[r] // KPOOL) * KPOOL, cache_lens[r]):
            var blk = Int(lut_host[r * pages_per_seq + pos // PAGE_SIZE])
            var base = (
                (blk * NUM_LAYERS + LAYER) * PAGE_SIZE + pos % PAGE_SIZE
            ) * HEAD_DIM
            for c in range(HEAD_DIM):
                kl_init[base + c] = history[
                    (history_base[r] + pos) * HEAD_DIM + c
                ]

    var k_dev = ctx.enqueue_create_buffer[.bfloat16](total_tokens * HEAD_DIM)
    var wv_dev = ctx.enqueue_create_buffer[.float32](HEAD_DIM * HEAD_DIM)
    var wg_dev = ctx.enqueue_create_buffer[.float32](HEAD_DIM * HEAD_DIM)
    var ape_dev = ctx.enqueue_create_buffer[.float32](KPOOL * HEAD_DIM)
    var gamma_dev = ctx.enqueue_create_buffer[.float32](HEAD_DIM)
    var freqs_dev = ctx.enqueue_create_buffer[.bfloat16](freqs_len)
    var iro_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](lut_len)
    var kc_dev = ctx.enqueue_create_buffer[FP8](kc_len)
    var ks_dev = ctx.enqueue_create_buffer[.float32](ks_len)
    var kl_dev = ctx.enqueue_create_buffer[.bfloat16](kl_len)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(wv_dev, w_value_host)
    ctx.enqueue_copy(wg_dev, w_gate_host)
    ctx.enqueue_copy(ape_dev, ape_host)
    ctx.enqueue_copy(gamma_dev, gamma_host)
    ctx.enqueue_copy(freqs_dev, freqs_host)
    ctx.enqueue_copy(iro_dev, iro_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(kc_dev, kc_init)
    ctx.enqueue_copy(ks_dev, ks_init)
    ctx.enqueue_copy(kl_dev, kl_init)

    var k_t = TileTensor(k_dev, row_major(total_tokens, HEAD_DIM))
    var wv_t = TileTensor(wv_dev, row_major(HEAD_DIM, HEAD_DIM))
    var wg_t = TileTensor(wg_dev, row_major(HEAD_DIM, HEAD_DIM))
    var ape_t = TileTensor(ape_dev, row_major(KPOOL, HEAD_DIM))
    var gamma_t = TileTensor(gamma_dev, row_major(HEAD_DIM))
    var freqs_t = TileTensor(freqs_dev, row_major(max_tokens + KPOOL, ROPE_DIM))
    var iro_t = TileTensor(iro_dev, row_major(batch + 1))
    var clen_t = TileTensor(clen_dev, row_major(batch))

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
    var pool_collection = PoolCollection(
        rebind[PoolCollection.blocks_tt_type](
            TileTensor(
                kc_dev,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(NUM_LAYERS),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[POOLED_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(clen_dev, row_major(Int64(batch)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(Int64(batch), Int64(pages_per_seq)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_tokens),
        UInt32(max_tokens),
        rebind[PoolCollection.scales_tt_type](
            TileTensor(
                ks_dev,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(NUM_LAYERS),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[1],
                ),
            ).as_unsafe_any_origin()
        ),
        page_stride=pool_page_stride,
        scales_page_stride=scale_page_stride,
    )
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
    var key_collection = KeyCollection(
        rebind[KeyCollection.blocks_tt_type](
            TileTensor(
                kl_dev,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(NUM_LAYERS),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[HEAD_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(clen_dev, row_major(Int64(batch)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(Int64(batch), Int64(pages_per_seq)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_tokens),
        UInt32(max_tokens),
        page_stride=key_page_stride,
    )

    kpool_pool_store_ragged_paged[
        head_dim=HEAD_DIM, kpool=KPOOL, rope_dim=ROPE_DIM
    ](
        k_t.as_imm(),
        wv_t.as_imm(),
        wg_t.as_imm(),
        ape_t.as_imm(),
        gamma_t.as_imm(),
        freqs_t.as_imm(),
        iro_t.as_imm(),
        clen_t.as_imm(),
        key_collection.get_key_cache(LAYER),
        pool_collection.get_key_cache(LAYER),
        NORM_EPS,
        SCALE_UB,
        ctx,
    )

    var kc_got = ctx.enqueue_create_host_buffer[FP8](kc_len)
    var ks_got = ctx.enqueue_create_host_buffer[.float32](ks_len)
    var kl_got = ctx.enqueue_create_host_buffer[.bfloat16](kl_len)
    ctx.enqueue_copy(kc_got, kc_dev)
    ctx.enqueue_copy(ks_got, ks_dev)
    ctx.enqueue_copy(kl_got, kl_dev)
    ctx.synchronize()

    # Bytes the kernel may write: every completed pool's rows in the pooled
    # cache, and each request's trailing rows in the key leaf.
    var kc_written = List[Bool](length=kc_len, fill=False)
    var ks_written = List[Bool](length=ks_len, fill=False)
    var kl_want = List[Scalar[.bfloat16]](capacity=kl_len)
    for i in range(kl_len):
        kl_want.append(kl_init[i])

    var pools_checked = 0
    var worst_rel = Float64(0)
    var worst_scale_rel = Float64(0)
    for r in range(batch):
        var end = cache_lens[r] + seq_lens[r]
        for pos in range(max((end // KPOOL) * KPOOL, cache_lens[r]), end):
            var blk = Int(lut_host[r * pages_per_seq + pos // PAGE_SIZE])
            var base = (
                (blk * NUM_LAYERS + LAYER) * PAGE_SIZE + pos % PAGE_SIZE
            ) * HEAD_DIM
            for c in range(HEAD_DIM):
                kl_want[base + c] = history[
                    (history_base[r] + pos) * HEAD_DIM + c
                ]

        for pool_id in range(cache_lens[r] // KPOOL, end // KPOOL):
            var first = pool_id * KPOOL
            # Per channel: values, gates, softmax pool.
            var pooled = List[Float64](length=HEAD_DIM, fill=0)
            for c in range(HEAD_DIM):
                var values = List[Float64](length=KPOOL, fill=0)
                var gates = List[Float64](length=KPOOL, fill=0)
                for m in range(KPOOL):
                    var key_base = (history_base[r] + first + m) * HEAD_DIM
                    for j in range(HEAD_DIM):
                        var x = history[key_base + j].cast[.float64]()
                        values[m] += (
                            w_value_host[c * HEAD_DIM + j].cast[.float64]() * x
                        )
                        gates[m] += (
                            w_gate_host[c * HEAD_DIM + j].cast[.float64]() * x
                        )
                    gates[m] += ape_host[m * HEAD_DIM + c].cast[.float64]()
                var top = gates[0]
                for m in range(1, KPOOL):
                    top = max(top, gates[m])
                var denom = Float64(0)
                for m in range(KPOOL):
                    gates[m] = exp(gates[m] - top)
                    denom += gates[m]
                for m in range(KPOOL):
                    pooled[c] += values[m] * (gates[m] / denom)
            var mean_sq = Float64(0)
            for c in range(HEAD_DIM):
                mean_sq += pooled[c] * pooled[c]
            mean_sq /= Float64(HEAD_DIM)
            var inv_rms = 1.0 / sqrt(mean_sq + NORM_EPS.cast[.float64]())
            var normed = List[Float64](length=HEAD_DIM, fill=0)
            for c in range(HEAD_DIM):
                normed[c] = _bf16(
                    gamma_host[c].cast[.float64]() * pooled[c] * inv_rms
                )
            # Interleaved rotary embedding on the trailing channels at the
            # group's first token.
            var key = List[Float64](length=HEAD_DIM, fill=0)
            for c in range(HEAD_DIM):
                if c < NOPE_DIM:
                    key[c] = normed[c]
                else:
                    var pair = (c - NOPE_DIM) // 2
                    var cs = freqs_host[first * ROPE_DIM + 2 * pair].cast[
                        .float64
                    ]()
                    var sn = freqs_host[first * ROPE_DIM + 2 * pair + 1].cast[
                        .float64
                    ]()
                    if (c - NOPE_DIM) % 2 == 0:
                        key[c] = _bf16(normed[c] * cs - normed[c + 1] * sn)
                    else:
                        key[c] = _bf16(normed[c] * cs + normed[c - 1] * sn)
            var amax = Float64(0)
            for c in range(HEAD_DIM):
                amax = max(amax, abs(key[c]))
            var ref_scale = amax / 448.0

            # What the kernel stored, dequantized, position by position.
            for c in range(HEAD_DIM):
                var pos = first + c // POOLED_DIM
                var blk = Int(lut_host[r * pages_per_seq + pos // PAGE_SIZE])
                var row_base = (
                    blk * NUM_LAYERS + LAYER
                ) * PAGE_SIZE + pos % PAGE_SIZE
                var idx = row_base * POOLED_DIM + c % POOLED_DIM
                kc_written[idx] = True
                ks_written[row_base] = True
                var scale = ks_got[row_base].cast[.float64]()
                var got = kc_got[idx].cast[.float64]() * scale
                var tol = 0.075 * abs(key[c]) + 2.0 * scale / 1024.0
                assert_true(
                    abs(got - key[c]) <= tol,
                    String(
                        t"request {r} pool {pool_id} channel {c}: got {got},"
                        t" want {key[c]}, scale {scale}"
                    ),
                )
                worst_rel = max(
                    worst_rel, abs(got - key[c]) / (abs(key[c]) + scale)
                )
                worst_scale_rel = max(
                    worst_scale_rel, abs(scale - ref_scale) / ref_scale
                )
                assert_true(
                    abs(scale - ref_scale) <= 0.02 * ref_scale,
                    String(
                        t"request {r} pool {pool_id}: scale {scale}, want"
                        t" {ref_scale}"
                    ),
                )
            pools_checked += 1

    assert_true(pools_checked > 0, "the case completes no pool")
    for i in range(kc_len):
        if not kc_written[i]:
            assert_equal(
                kc_got[i].cast[.float32](),
                kc_init[i].cast[.float32](),
                String(t"pooled cache element {i} was written"),
            )
    for i in range(ks_len):
        if not ks_written[i]:
            assert_equal(
                ks_got[i], ks_init[i], String(t"scale element {i} was written")
            )
    for i in range(kl_len):
        assert_equal(
            kl_got[i].cast[.float32](),
            kl_want[i].cast[.float32](),
            String(t"key leaf element {i}"),
        )
    print(
        t"PASS {pools_checked} pools, batch {batch}, {total_tokens} tokens,"
        t" worst rel err {worst_rel}, worst scale err {worst_scale_rel}"
    )


def main() raises:
    seed(1)
    with DeviceContext() as ctx:
        # Decode at every phase of a group: only `cache_len % 4 == 3` closes a
        # pool, from three keys the leaf holds and the one arriving now, and
        # the query that is the last token of its group is the one that closes.
        run_case(
            [1, 1, 1, 1, 1, 1, 1, 1],
            [100, 101, 102, 103, 2045, 2046, 2047, 2048],
            ctx,
        )
        # Ragged lengths, including requests too short to close anything.
        run_case([6, 6, 1, 6, 3, 6, 2, 6], [0, 5, 6, 7, 9, 10, 31, 6143], ctx)
        # Prefill from scratch: a length not divisible by 4, an exact group, a
        # single token, and a sequence past 2048 tokens (more than 512 pools).
        run_case([17, 4, 1, 2051], [0, 0, 0, 0], ctx)
