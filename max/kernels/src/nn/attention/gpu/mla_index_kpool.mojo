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
"""K-pool compression for the DSA indexer.

A k-pooled indexer stores one candidate key per `kpool` consecutive tokens
instead of one per token. A pooled key is a weighted average of its members,
where the weights come from a softmax over a gate score plus a learned
within-pool position embedding:

    logits[m, c]    = gate[member m, c] + ape[m, c]
    weights[:, c]   = softmax over m         # independently per channel c
    pooled[p, c]    = sum_m weights[m, c] * k[member m, c]

The softmax runs per channel, not per member. One weight per member would be a
different function.

Pool `p` covers absolute positions `[p * kpool, (p + 1) * kpool)` of one
request. `kpool_compress_kernel` writes only pools whose members all arrive in
the same call; a pool split across calls (some members cached in the tail
ring by an earlier call, the rest arriving now) is `kpool_ring_close_kernel`'s
job instead.
"""

from std.math import ceildiv, exp, max

from internal_utils.fp8_utils import (
    cast_saturating,
    compute_dynamic_fp8_scale,
    fp8_quantize,
)
from kv_cache.types import KVCacheT
from layout import TensorEngine, TensorLayout, TileTensor, row_major

from max.gpu import WARP_SIZE, block_dim, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import block
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)

# Threads per `kpool_expand_topk_kernel` block. The kernel compacts the selected
# pools with block-wide scans, so every launch must use exactly this width.
comptime KPOOL_EXPAND_BLOCK_SIZE = 128

# Key channels one lane holds when a warp layer-norms a key in the `knorm`
# writers: a 128-channel key is one warp pass, the layout of the graph's own
# `layer_norm` at that width (its warp tier at SIMD width 4).
comptime KPOOL_KNORM_LANE = 4


@inline(.always)
def pool_channel[
    kpool: Int
](logits: Array[Float32, kpool], vals: Array[Float32, kpool]) -> Float32:
    """One pooled channel: softmax over `logits`, weighted sum of `vals`.

    Shared by the prefill and decode writers so the two cannot drift.
    """
    var m_max = -Float32.max
    for m in range(kpool):
        m_max = max(m_max, logits[m])

    var acc = Float32(0)
    var denom = Float32(0)
    for m in range(kpool):
        var w = exp(logits[m] - m_max)
        denom += w
        acc += w * vals[m]
    return acc / denom


@inline(.always)
def _batch_of_pool_row(
    pool_row_offsets: TileTensor[mut=False, .uint32, ...],
    batch_size: Int,
    pool_row: Int,
) -> Int:
    """Batch owning output row `pool_row`."""
    for b in range(batch_size):
        if pool_row < Int(pool_row_offsets[b + 1]):
            return b
    return batch_size - 1


@__name(t"mla_kpool_compress_{kpool}_{head_dim}")
def kpool_compress_kernel[
    dtype: DType,
    KLayoutType: TensorLayout,
    k_origin: ImmOrigin,
    GateLayoutType: TensorLayout,
    gate_origin: ImmOrigin,
    ApeLayoutType: TensorLayout,
    ape_origin: ImmOrigin,
    IROLayoutType: TensorLayout,
    iro_origin: ImmOrigin,
    PROLayoutType: TensorLayout,
    pro_origin: ImmOrigin,
    CacheLenLayoutType: TensorLayout,
    OutLayoutType: TensorLayout,
    out_origin: MutOrigin,
    KEngine: TensorEngine,
    GateEngine: TensorEngine,
    ApeEngine: TensorEngine,
    IROEngine: TensorEngine,
    PROEngine: TensorEngine,
    CacheLenEngine: TensorEngine,
    OutEngine: TensorEngine,
    head_dim: Int,
    kpool: Int,
](
    pooled: TileTensor[dtype, OutLayoutType, out_origin, Engine=OutEngine],
    k: TileTensor[mut=False, dtype, KLayoutType, k_origin, Engine=KEngine],
    gate: TileTensor[
        mut=False, dtype, GateLayoutType, gate_origin, Engine=GateEngine
    ],
    ape: TileTensor[
        mut=False, .float32, ApeLayoutType, ape_origin, Engine=ApeEngine
    ],
    input_row_offsets: TileTensor[
        mut=False, .uint32, IROLayoutType, iro_origin, Engine=IROEngine
    ],
    pool_row_offsets: TileTensor[
        mut=False, .uint32, PROLayoutType, pro_origin, Engine=PROEngine
    ],
    cache_lengths: TileTensor[
        mut=False,
        .uint32,
        CacheLenLayoutType,
        ImmAnyOrigin,
        Engine=CacheLenEngine,
    ],
):
    """Builds one pooled key per block; one thread per channel.

    Parameters:
        dtype: Element type of `k`, `gate` and `pooled`.
        KLayoutType: Layout of `k`.
        k_origin: Origin of `k`.
        GateLayoutType: Layout of `gate`.
        gate_origin: Origin of `gate`.
        ApeLayoutType: Layout of `ape`.
        ape_origin: Origin of `ape`.
        IROLayoutType: Layout of `input_row_offsets`.
        iro_origin: Origin of `input_row_offsets`.
        PROLayoutType: Layout of `pool_row_offsets`.
        pro_origin: Origin of `pool_row_offsets`.
        CacheLenLayoutType: Layout of `cache_lengths`.
        OutLayoutType: Layout of `pooled`.
        out_origin: Origin of `pooled`.
        KEngine: Engine of `k`.
        GateEngine: Engine of `gate`.
        ApeEngine: Engine of `ape`.
        IROEngine: Engine of `input_row_offsets`.
        PROEngine: Engine of `pool_row_offsets`.
        CacheLenEngine: Engine of `cache_lengths`.
        OutEngine: Engine of `pooled`.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.
    Args:
        pooled: Output `[total_pools, head_dim]`, where `total_pools` is the
            last entry of `pool_row_offsets`.
        k: Layer-normed indexer keys, `[total_tokens, head_dim]`.
        gate: Per-token gate scores, `[total_tokens, head_dim]`.
        ape: Within-pool position embedding, `[kpool, head_dim]`, f32.
        input_row_offsets: Token row offsets per request, `[batch_size + 1]`.
        pool_row_offsets: Output row offsets per request, `[batch_size + 1]`.
            Request `b` owns output rows `[pool_row_offsets[b],
            pool_row_offsets[b + 1])`, one per pool built here.
        cache_lengths: Cached-prefix length per request, `[batch_size]`. A
            pool covers absolute positions, so this is what places the call's
            tokens on the pool grid.
    """
    # Every k-pool kernel reads buffers an earlier grid wrote: the
    # layer-normed keys, the gate scores, the tail ring, the selected pool
    # ids. The wait comes before any global read and before any early return,
    # so a block that exits early still orders this grid after its
    # predecessor. The grid releases its own dependent when its blocks exit.
    wait_on_dependent_grids()
    var pool_row = block_idx.x
    # The last offset is the exact pool count, so an over-sized grid is
    # harmless.
    var batch_size = Int(pool_row_offsets.dim[0]()) - 1
    if pool_row >= Int(pool_row_offsets[batch_size]):
        return

    var c = thread_idx.x
    if c >= head_dim:
        return

    var b = _batch_of_pool_row(pool_row_offsets, batch_size, pool_row)

    var local_pool = pool_row - Int(pool_row_offsets[b])
    # A cached prefix ending mid-pool means this call opens partway through a
    # pool it cannot build. Skip those leading tokens; the tail ring carries
    # that pool.
    var cache_len = Int(cache_lengths[b])
    var align = (kpool - cache_len % kpool) % kpool
    var first_row = Int(input_row_offsets[b]) + align + local_pool * kpool

    var k_flat = k.reshape(row_major(k.num_elements()))
    var gate_flat = gate.reshape(row_major(gate.num_elements()))
    var ape_flat = ape.reshape(row_major(ape.num_elements()))

    # Every member of a written pool exists, so nothing needs masking.
    var logits = Array[Float32, kpool]()
    var vals = Array[Float32, kpool]()
    for m in range(kpool):
        logits[m] = gate_flat.load[width=1](
            ((first_row + m) * head_dim + c,)
        ).cast[.float32]() + ape_flat.load[width=1]((m * head_dim + c,))
        vals[m] = k_flat.load[width=1](((first_row + m) * head_dim + c,)).cast[
            .float32
        ]()

    pooled.reshape(row_major(pooled.num_elements())).store(
        (pool_row * head_dim + c,),
        pool_channel[kpool](logits, vals).cast[dtype](),
    )


@__name(t"mla_kpool_tail_update_{kpool}_{head_dim}")
def kpool_tail_update_kernel[
    dtype: DType,
    TailLayoutType: TensorLayout,
    tail_origin: MutOrigin,
    OutLayoutType: TensorLayout,
    out_origin: MutOrigin,
    ClosedLayoutType: TensorLayout,
    closed_origin: MutOrigin,
    KLayoutType: TensorLayout,
    k_origin: ImmOrigin,
    GateLayoutType: TensorLayout,
    gate_origin: ImmOrigin,
    ApeLayoutType: TensorLayout,
    ape_origin: ImmOrigin,
    PosLayoutType: TensorLayout,
    pos_origin: ImmOrigin,
    SlotLayoutType: TensorLayout,
    slot_origin: ImmOrigin,
    TailEngine: TensorEngine,
    OutEngine: TensorEngine,
    ClosedEngine: TensorEngine,
    KEngine: TensorEngine,
    GateEngine: TensorEngine,
    ApeEngine: TensorEngine,
    PosEngine: TensorEngine,
    SlotEngine: TensorEngine,
    head_dim: Int,
    kpool: Int,
    next_n: Int = 1,
](
    tail: TileTensor[dtype, TailLayoutType, tail_origin, Engine=TailEngine],
    pooled: TileTensor[dtype, OutLayoutType, out_origin, Engine=OutEngine],
    closed_pool: TileTensor[
        .int32, ClosedLayoutType, closed_origin, Engine=ClosedEngine
    ],
    k: TileTensor[mut=False, dtype, KLayoutType, k_origin, Engine=KEngine],
    gate: TileTensor[
        mut=False, dtype, GateLayoutType, gate_origin, Engine=GateEngine
    ],
    ape: TileTensor[
        mut=False, .float32, ApeLayoutType, ape_origin, Engine=ApeEngine
    ],
    positions: TileTensor[
        mut=False, .int32, PosLayoutType, pos_origin, Engine=PosEngine
    ],
    slot_idx: TileTensor[
        mut=False, .uint32, SlotLayoutType, slot_origin, Engine=SlotEngine
    ],
    num_requests: Int32,
):
    """Stashes a request's new tokens, and closes each pool as it fills.

    A decoded token cannot be pooled on arrival, because its pool-mates arrived
    on earlier steps and have left the batch. Each request keeps its
    in-progress pool in `tail`, a ring of `kpool` slots addressed by
    `position % kpool`.

    A speculative step appends `next_n` tokens at once, so several pools can
    close in one call.

    The ring is indexed by `slot_idx[r]`, not by `r`. A batch reorders between
    steps, so row `r` is not always the same request.

    Every real token stashes, whether or not it closes a pool.

    Rejected speculative tokens are the caller's problem. The ring holds no
    pointer to rewind, so a rejected token that has already stashed stays.

    Parameters:
        dtype: Element type of `tail`, `k`, `gate` and `pooled`.
        TailLayoutType: Layout of `tail`.
        tail_origin: Origin of `tail`.
        OutLayoutType: Layout of `pooled`.
        out_origin: Origin of `pooled`.
        ClosedLayoutType: Layout of `closed_pool`.
        closed_origin: Origin of `closed_pool`.
        KLayoutType: Layout of `k`.
        k_origin: Origin of `k`.
        GateLayoutType: Layout of `gate`.
        gate_origin: Origin of `gate`.
        ApeLayoutType: Layout of `ape`.
        ape_origin: Origin of `ape`.
        PosLayoutType: Layout of `positions`.
        pos_origin: Origin of `positions`.
        SlotLayoutType: Layout of `slot_idx`.
        slot_origin: Origin of `slot_idx`.
        TailEngine: Engine of `tail`.
        OutEngine: Engine of `pooled`.
        ClosedEngine: Engine of `closed_pool`.
        KEngine: Engine of `k`.
        GateEngine: Engine of `gate`.
        ApeEngine: Engine of `ape`.
        PosEngine: Engine of `positions`.
        SlotEngine: Engine of `slot_idx`.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.
        next_n: Tokens appended per request per call.

    Args:
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`, sized by the
            engine's concurrent-request capacity. Index 0 holds keys, index 1
            holds gate scores. Only slot `slot_idx[r]` is touched for row `r`.
            Persists across steps.
        pooled: Output `[num_requests, ceil(next_n / kpool), head_dim]`,
            meaningful only where `closed_pool` is non-negative.
        closed_pool: Output `[num_requests, ceil(next_n / kpool)]`. The pool ids
            this call completed, in order, padded with -1.
        k: This step's layer-normed keys, `[num_requests, next_n, head_dim]`.
        gate: This step's gate scores, `[num_requests, next_n, head_dim]`.
        ape: Within-pool position embedding, `[kpool, head_dim]`, f32.
        positions: Absolute position of each new token,
            `[num_requests, next_n]`. Negative marks a padded entry.
        slot_idx: Ring slot owned by each batch row, `[num_requests]`, `uint32`.
        num_requests: Requests actually present.
    """
    var r = block_idx.x
    if r >= Int(num_requests):
        return

    var c = thread_idx.x
    if c >= head_dim:
        return

    comptime max_closed = ceildiv(next_n, kpool)
    var tail_base = Int(slot_idx[r]) * 2 * kpool * head_dim
    var n_closed = 0

    var tail_flat = tail.reshape(row_major(tail.num_elements()))
    var pooled_flat = pooled.reshape(row_major(pooled.num_elements()))
    var closed_flat = closed_pool.reshape(row_major(closed_pool.num_elements()))
    var k_flat = k.reshape(row_major(k.num_elements()))
    var gate_flat = gate.reshape(row_major(gate.num_elements()))
    var ape_flat = ape.reshape(row_major(ape.num_elements()))
    var positions_flat = positions.reshape(row_major(positions.num_elements()))

    # Walk in position order: a pool closing here reads slots that earlier
    # tokens stashed in this same call. No barrier is needed, because each
    # stash is read back by the same thread.
    for t in range(next_n):
        var pos = Int(positions_flat.load[width=1]((r * next_n + t,)))
        # A padded entry in a speculative batch.
        if pos < 0:
            continue

        var slot = pos % kpool
        tail_flat.store(
            (tail_base + slot * head_dim + c,),
            k_flat.load[width=1](((r * next_n + t) * head_dim + c,)),
        )
        tail_flat.store(
            (tail_base + (kpool + slot) * head_dim + c,),
            gate_flat.load[width=1](((r * next_n + t) * head_dim + c,)),
        )

        if slot != kpool - 1:
            continue

        # The pool closing here runs from `pos - kpool + 1` to `pos`, so
        # member `m` sits at slot `m` and pairs with `ape[m]`.
        var logits = Array[Float32, kpool]()
        var vals = Array[Float32, kpool]()
        for m in range(kpool):
            logits[m] = tail_flat.load[width=1](
                (tail_base + (kpool + m) * head_dim + c,)
            ).cast[.float32]() + ape_flat.load[width=1]((m * head_dim + c,))
            vals[m] = tail_flat.load[width=1](
                (tail_base + m * head_dim + c,)
            ).cast[.float32]()

        pooled_flat.store(
            ((r * max_closed + n_closed) * head_dim + c,),
            pool_channel[kpool](logits, vals).cast[dtype](),
        )
        if c == 0:
            closed_flat.store((r * max_closed + n_closed,), Int32(pos // kpool))
        n_closed += 1

    if c == 0:
        for j in range(n_closed, max_closed):
            closed_flat.store((r * max_closed + j,), Int32(-1))


@__name(t"mla_kpool_seed_tail_{kpool}_{head_dim}")
def kpool_seed_tail_kernel[
    dtype: DType,
    TailLayoutType: TensorLayout,
    tail_origin: MutOrigin,
    KLayoutType: TensorLayout,
    k_origin: ImmOrigin,
    GateLayoutType: TensorLayout,
    gate_origin: ImmOrigin,
    IROLayoutType: TensorLayout,
    iro_origin: ImmOrigin,
    CacheLenLayoutType: TensorLayout,
    SlotLayoutType: TensorLayout,
    slot_origin: ImmOrigin,
    TailEngine: TensorEngine,
    KEngine: TensorEngine,
    GateEngine: TensorEngine,
    IROEngine: TensorEngine,
    CacheLenEngine: TensorEngine,
    SlotEngine: TensorEngine,
    head_dim: Int,
    kpool: Int,
](
    tail: TileTensor[dtype, TailLayoutType, tail_origin, Engine=TailEngine],
    k: TileTensor[mut=False, dtype, KLayoutType, k_origin, Engine=KEngine],
    gate: TileTensor[
        mut=False, dtype, GateLayoutType, gate_origin, Engine=GateEngine
    ],
    input_row_offsets: TileTensor[
        mut=False, .uint32, IROLayoutType, iro_origin, Engine=IROEngine
    ],
    cache_lengths: TileTensor[
        mut=False,
        .uint32,
        CacheLenLayoutType,
        ImmAnyOrigin,
        Engine=CacheLenEngine,
    ],
    slot_idx: TileTensor[
        mut=False, .uint32, SlotLayoutType, slot_origin, Engine=SlotEngine
    ],
    num_requests: Int32,
):
    """Stashes a prefill chunk's trailing tokens into the tail ring.

    Compression writes only whole pools, so the tokens after the last complete
    pool have nowhere else to go. They are the members of the request's
    in-progress pool, and decode reads them back from the ring.

    Only the trailing tokens this call owns are written, so a chunked prefill
    lands where a single one does.

    Parameters:
        dtype: Element type of `tail`, `k` and `gate`.
        TailLayoutType: Layout of `tail`.
        tail_origin: Origin of `tail`.
        KLayoutType: Layout of `k`.
        k_origin: Origin of `k`.
        GateLayoutType: Layout of `gate`.
        gate_origin: Origin of `gate`.
        IROLayoutType: Layout of `input_row_offsets`.
        iro_origin: Origin of `input_row_offsets`.
        CacheLenLayoutType: Layout of `cache_lengths`.
        SlotLayoutType: Layout of `slot_idx`.
        slot_origin: Origin of `slot_idx`.
        TailEngine: Engine of `tail`.
        KEngine: Engine of `k`.
        GateEngine: Engine of `gate`.
        IROEngine: Engine of `input_row_offsets`.
        CacheLenEngine: Engine of `cache_lengths`.
        SlotEngine: Engine of `slot_idx`.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.
    Args:
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`. Index 0 holds
            keys, index 1 holds gate scores.
        k: Layer-normed indexer keys, `[total_tokens, head_dim]`.
        gate: Per-token gate scores, `[total_tokens, head_dim]`.
        input_row_offsets: Token row offsets per request, `[batch_size + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch_size]`.
        slot_idx: Ring slot owned by each batch row, `[num_requests]`, `uint32`.
        num_requests: Requests actually present.
    """
    # Every k-pool kernel reads buffers an earlier grid wrote: the
    # layer-normed keys, the gate scores, the tail ring, the selected pool
    # ids. The wait comes before any global read and before any early return,
    # so a block that exits early still orders this grid after its
    # predecessor. The grid releases its own dependent when its blocks exit.
    wait_on_dependent_grids()
    var r = block_idx.x
    if r >= Int(num_requests):
        return

    var c = thread_idx.x
    if c >= head_dim:
        return

    var row_start = Int(input_row_offsets[r])
    var n = Int(input_row_offsets[r + 1]) - row_start
    var cache_len = Int(cache_lengths[r])
    var end = cache_len + n
    # Positions after the last complete pool, clipped to this call.
    var seed_start = max((end // kpool) * kpool, cache_len)
    var tail_base = Int(slot_idx[r]) * 2 * kpool * head_dim

    var tail_flat = tail.reshape(row_major(tail.num_elements()))
    var k_flat = k.reshape(row_major(k.num_elements()))
    var gate_flat = gate.reshape(row_major(gate.num_elements()))

    for pos in range(seed_start, end):
        var slot = pos % kpool
        var row = row_start + (pos - cache_len)
        tail_flat.store(
            (tail_base + slot * head_dim + c,),
            k_flat.load[width=1]((row * head_dim + c,)),
        )
        tail_flat.store(
            (tail_base + (kpool + slot) * head_dim + c,),
            gate_flat.load[width=1]((row * head_dim + c,)),
        )


@__name(t"mla_kpool_ring_close_{kpool}_{head_dim}")
def kpool_ring_close_kernel[
    dtype: DType,
    OutLayoutType: TensorLayout,
    out_origin: MutOrigin,
    ClosedLayoutType: TensorLayout,
    closed_origin: MutOrigin,
    TailLayoutType: TensorLayout,
    tail_origin: ImmOrigin,
    KLayoutType: TensorLayout,
    k_origin: ImmOrigin,
    GateLayoutType: TensorLayout,
    gate_origin: ImmOrigin,
    ApeLayoutType: TensorLayout,
    ape_origin: ImmOrigin,
    IROLayoutType: TensorLayout,
    iro_origin: ImmOrigin,
    CacheLenLayoutType: TensorLayout,
    SlotLayoutType: TensorLayout,
    slot_origin: ImmOrigin,
    OutEngine: TensorEngine,
    ClosedEngine: TensorEngine,
    TailEngine: TensorEngine,
    KEngine: TensorEngine,
    GateEngine: TensorEngine,
    ApeEngine: TensorEngine,
    IROEngine: TensorEngine,
    CacheLenEngine: TensorEngine,
    SlotEngine: TensorEngine,
    head_dim: Int,
    kpool: Int,
](
    pooled: TileTensor[dtype, OutLayoutType, out_origin, Engine=OutEngine],
    closed_pool: TileTensor[
        .int32, ClosedLayoutType, closed_origin, Engine=ClosedEngine
    ],
    tail: TileTensor[
        mut=False, dtype, TailLayoutType, tail_origin, Engine=TailEngine
    ],
    k: TileTensor[mut=False, dtype, KLayoutType, k_origin, Engine=KEngine],
    gate: TileTensor[
        mut=False, dtype, GateLayoutType, gate_origin, Engine=GateEngine
    ],
    ape: TileTensor[
        mut=False, .float32, ApeLayoutType, ape_origin, Engine=ApeEngine
    ],
    input_row_offsets: TileTensor[
        mut=False, .uint32, IROLayoutType, iro_origin, Engine=IROEngine
    ],
    cache_lengths: TileTensor[
        mut=False,
        .uint32,
        CacheLenLayoutType,
        ImmAnyOrigin,
        Engine=CacheLenEngine,
    ],
    slot_idx: TileTensor[
        mut=False, .uint32, SlotLayoutType, slot_origin, Engine=SlotEngine
    ],
    num_requests: Int32,
):
    """Closes each request's pending tail-ring pool, ragged and unconditional.

    A cached prefix ending mid-pool leaves that pool's earlier members in
    `tail` (see `kpool_seed_tail_kernel`), and neither `kpool_compress_kernel`
    nor `kpool_seed_tail_kernel` reads them back -- `kpool_compress_kernel`
    only ever builds pools entirely from this call's own tokens, skipping the
    leading remainder the ring already holds. This kernel is the one that
    reads that remainder, so a request whose new tokens complete it is not
    stuck forever.

    Unlike `kpool_tail_update_kernel`, this takes a ragged, arbitrary-width
    chunk per request (`input_row_offsets`, not a compile-time `next_n`), and
    closes at most one pool per request per call -- the ring never holds more
    than `kpool - 1` members between calls, so there is never a second one to
    close. Any further pools this call completes are entirely new tokens and
    belong to `kpool_compress_kernel`, which already derives its own pool
    count and starting row by skipping exactly the tokens this kernel
    consumes (`align` below, computed the same way in both).

    Parameters:
        dtype: Element type of `tail`, `k`, `gate` and `pooled`.
        OutLayoutType: Layout of `pooled`.
        out_origin: Origin of `pooled`.
        ClosedLayoutType: Layout of `closed_pool`.
        closed_origin: Origin of `closed_pool`.
        TailLayoutType: Layout of `tail`.
        tail_origin: Origin of `tail`.
        KLayoutType: Layout of `k`.
        k_origin: Origin of `k`.
        GateLayoutType: Layout of `gate`.
        gate_origin: Origin of `gate`.
        ApeLayoutType: Layout of `ape`.
        ape_origin: Origin of `ape`.
        IROLayoutType: Layout of `input_row_offsets`.
        iro_origin: Origin of `input_row_offsets`.
        CacheLenLayoutType: Layout of `cache_lengths`.
        SlotLayoutType: Layout of `slot_idx`.
        slot_origin: Origin of `slot_idx`.
        OutEngine: Engine of `pooled`.
        ClosedEngine: Engine of `closed_pool`.
        TailEngine: Engine of `tail`.
        KEngine: Engine of `k`.
        GateEngine: Engine of `gate`.
        ApeEngine: Engine of `ape`.
        IROEngine: Engine of `input_row_offsets`.
        CacheLenEngine: Engine of `cache_lengths`.
        SlotEngine: Engine of `slot_idx`.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.
    Args:
        pooled: Output `[batch, head_dim]`, meaningful only where
            `closed_pool` is non-negative.
        closed_pool: Output `[batch]`. The pool id this call closed for that
            request, or -1.
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`. Index 0 holds
            keys, index 1 holds gate scores. Read only -- `slot_idx[r]`'s
            entry is only ever written by `kpool_seed_tail_kernel`.
        k: This call's layer-normed keys, `[total_tokens, head_dim]`.
        gate: This call's gate scores, `[total_tokens, head_dim]`.
        ape: Within-pool position embedding, `[kpool, head_dim]`, f32.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch]`. A pool
            covers absolute positions, so this is what tells each request
            whether it has a pending pool and how much of it the ring holds.
        slot_idx: Ring slot owned by each batch row, `[batch]`, `uint32`.
        num_requests: Requests actually present.
    """
    # Every k-pool kernel reads buffers an earlier grid wrote: the
    # layer-normed keys, the gate scores, the tail ring, the selected pool
    # ids. The wait comes before any global read and before any early return,
    # so a block that exits early still orders this grid after its
    # predecessor. The grid releases its own dependent when its blocks exit.
    wait_on_dependent_grids()
    var r = block_idx.x
    if r >= Int(num_requests):
        return

    var c = thread_idx.x
    if c >= head_dim:
        return

    var cache_len = Int(cache_lengths[r])
    var ring_members = cache_len % kpool
    if ring_members == 0:
        # Nothing pending: this request's cache already sits on a pool
        # boundary, so there is no partial pool for this call to close.
        if c == 0:
            closed_pool[r] = Int32(-1)
        return

    var row_start = Int(input_row_offsets[r])
    var row_end = Int(input_row_offsets[r + 1])
    var align = kpool - ring_members
    if row_end - row_start < align:
        # Not enough new tokens yet to finish the pending pool; it stays in
        # the ring, extended by `kpool_seed_tail_kernel`, for a later call.
        if c == 0:
            closed_pool[r] = Int32(-1)
        return

    # The pending pool runs from `(cache_len // kpool) * kpool` to
    # `cache_len - 1`: its first `ring_members` members already sit in the
    # ring at slots `[0, ring_members)`, and this call's first `align` new
    # tokens are its remaining members, at slots `[ring_members, kpool)`.
    var ring_base = Int(slot_idx[r]) * 2 * kpool * head_dim
    var tail_flat = tail.reshape(row_major(tail.num_elements()))
    var k_flat = k.reshape(row_major(k.num_elements()))
    var gate_flat = gate.reshape(row_major(gate.num_elements()))
    var ape_flat = ape.reshape(row_major(ape.num_elements()))
    var logits = Array[Float32, kpool]()
    var vals = Array[Float32, kpool]()
    for m in range(kpool):
        var ape_m = ape_flat.load[width=1]((m * head_dim + c,))
        if m < ring_members:
            logits[m] = (
                tail_flat.load[width=1](
                    (ring_base + (kpool + m) * head_dim + c,)
                ).cast[.float32]()
                + ape_m
            )
            vals[m] = tail_flat.load[width=1](
                (ring_base + m * head_dim + c,)
            ).cast[.float32]()
        else:
            var new_row = row_start + (m - ring_members)
            logits[m] = (
                gate_flat.load[width=1]((new_row * head_dim + c,)).cast[
                    .float32
                ]()
                + ape_m
            )
            vals[m] = k_flat.load[width=1]((new_row * head_dim + c,)).cast[
                .float32
            ]()

    pooled.reshape(row_major(pooled.num_elements())).store(
        (r * head_dim + c,), pool_channel[kpool](logits, vals).cast[dtype]()
    )
    if c == 0:
        closed_pool[r] = Int32(cache_len // kpool)


@__name(t"mla_kpool_expand_topk_{kpool}_{pool_topk}_{always_select_tail}")
def kpool_expand_topk_kernel[
    OutLayoutType: TensorLayout,
    out_origin: MutOrigin,
    PoolLayoutType: TensorLayout,
    pool_origin: ImmOrigin,
    IROLayoutType: TensorLayout,
    iro_origin: ImmOrigin,
    CacheLenLayoutType: TensorLayout,
    OutEngine: TensorEngine,
    PoolEngine: TensorEngine,
    IROEngine: TensorEngine,
    CacheLenEngine: TensorEngine,
    kpool: Int,
    pool_topk: Int,
    always_select_tail: Bool,
](
    out_indices: TileTensor[
        .int32, OutLayoutType, out_origin, Engine=OutEngine
    ],
    pool_ids: TileTensor[
        mut=False, .int32, PoolLayoutType, pool_origin, Engine=PoolEngine
    ],
    input_row_offsets: TileTensor[
        mut=False, .uint32, IROLayoutType, iro_origin, Engine=IROEngine
    ],
    cache_lengths: TileTensor[
        mut=False,
        .uint32,
        CacheLenLayoutType,
        ImmAnyOrigin,
        Engine=CacheLenEngine,
    ],
    total_seq_len: Int32,
):
    """Turns selected pool ids back into the token positions they cover.

    The indexer selects pools; attention reads tokens. Each selected pool
    expands to the `kpool` consecutive positions it covers.

    With `always_select_tail` the row also carries up to `kpool - 1` of the
    query's most recent positions, the ones no complete pool covers yet. Their
    location comes from the query's visible count, so it tracks the pool
    currently being filled.

    Each row is packed: the selected pools first, in selection order, then the
    tail, then `-1` in every remaining column. Unselected slots never become
    clamped valid positions, which would point attention at a token the
    indexer did not choose. Packing keeps every valid entry ahead of the
    padding, so a row has at most `visible` leading valid entries; the sparse
    decode bounds its scan by the context length and would otherwise skip a
    tail placed in the last columns.

    Launch with `KPOOL_EXPAND_BLOCK_SIZE` threads per block, one block per
    token row.

    Parameters:
        OutLayoutType: Layout of `out_indices`.
        out_origin: Origin of `out_indices`.
        PoolLayoutType: Layout of `pool_ids`.
        pool_origin: Origin of `pool_ids`.
        IROLayoutType: Layout of `input_row_offsets`.
        iro_origin: Origin of `input_row_offsets`.
        CacheLenLayoutType: Layout of `cache_lengths`.
        OutEngine: Engine of `out_indices`.
        PoolEngine: Engine of `pool_ids`.
        IROEngine: Engine of `input_row_offsets`.
        CacheLenEngine: Engine of `cache_lengths`.
        kpool: Tokens per pool.
        pool_topk: Selected pools per token, `index_topk // kpool`.
        always_select_tail: Whether to append the incomplete trailing pool.
    Args:
        out_indices: Output `[total_seq_len, pool_topk * kpool + tail]`, where
            `tail` is `kpool - 1` when `always_select_tail` and 0 otherwise.
        pool_ids: Selected pool ids, `[total_seq_len, pool_topk]`, `-1` where
            fewer than `pool_topk` pools were available.
        input_row_offsets: Token row offsets per request, `[batch_size + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch_size]`.
        total_seq_len: Number of token rows.
    """
    comptime tail_width = (kpool - 1) if always_select_tail else 0
    comptime out_width = pool_topk * kpool + tail_width
    comptime pools_per_thread = ceildiv(pool_topk, KPOOL_EXPAND_BLOCK_SIZE)

    debug_assert(
        block_dim.x == KPOOL_EXPAND_BLOCK_SIZE,
        "kpool_expand_topk_kernel needs KPOOL_EXPAND_BLOCK_SIZE threads",
    )
    # Every k-pool kernel reads buffers an earlier grid wrote: the
    # layer-normed keys, the gate scores, the tail ring, the selected pool
    # ids. The wait comes before any global read and before any early return,
    # so a block that exits early still orders this grid after its
    # predecessor. The grid releases its own dependent when its blocks exit.
    wait_on_dependent_grids()
    # Uniform across the block, so returning before the block scans is safe.
    var token_idx = block_idx.x
    if token_idx >= Int(total_seq_len):
        return

    var batch_size = Int(input_row_offsets.dim[0]()) - 1
    var b = 0
    for i in range(batch_size):
        if token_idx < Int(input_row_offsets[i + 1]):
            b = i
            break

    var local = token_idx - Int(input_row_offsets[b])
    # Causal: a query sees its own position and everything before it.
    var visible = Int(cache_lengths[b]) + local + 1

    var tail_count = (visible % kpool) if always_select_tail else 0
    var tail_start = visible - tail_count

    # Each thread owns a contiguous run of pool slots, so a scan of the
    # per-thread counts gives every selected pool its packed rank in selection
    # order, and the last thread's inclusive sum is the row's total.
    var row = token_idx * pool_topk
    var pool_ids_flat = pool_ids.reshape(row_major(pool_ids.num_elements()))
    var out_flat = out_indices.reshape(row_major(out_indices.num_elements()))
    var first_slot = thread_idx.x * pools_per_thread
    var pids = Array[Int32, pools_per_thread](fill=-1)
    var num_selected = 0
    for i in range(pools_per_thread):
        var j = first_slot + i
        if j < pool_topk:
            pids[i] = pool_ids_flat.load[width=1]((row + j,))
            if pids[i] >= 0:
                num_selected += 1
    var inclusive = block.prefix_sum[block_size=KPOOL_EXPAND_BLOCK_SIZE](
        Int32(num_selected)
    )
    var rank = Int(inclusive) - num_selected
    var total_selected = Int(
        block.broadcast[block_size=KPOOL_EXPAND_BLOCK_SIZE](
            inclusive, src_thread=KPOOL_EXPAND_BLOCK_SIZE - 1
        )
    )

    var out_row = token_idx * out_width
    for i in range(pools_per_thread):
        var pid = Int(pids[i])
        if pid >= 0:
            for c in range(kpool):
                out_flat.store(
                    (out_row + rank * kpool + c,), Int32(pid * kpool + c)
                )
            rank += 1

    var packed = total_selected * kpool
    var col = packed + thread_idx.x
    while col < out_width:
        var tail_idx = col - packed
        out_flat.store(
            (out_row + col,),
            Int32(tail_start + tail_idx) if tail_idx
            < tail_count else Int32(-1),
        )
        col += KPOOL_EXPAND_BLOCK_SIZE


def kpool_append_ragged_paged[
    dtype: DType,
    cache_t: KVCacheT,
    //,
    head_dim: Int,
    kpool: Int,
](
    tail: TileTensor[mut=False, dtype, address_space=.generic, ...],
    k: TileTensor[mut=False, dtype, address_space=.generic, ...],
    gate: TileTensor[mut=False, dtype, address_space=.generic, ...],
    ape: TileTensor[mut=False, .float32, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    slot_idx: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    k_cache: cache_t,
    scale_ub: Float32,
    ctx: DeviceContext,
) raises:
    """Pools, quantizes and caches every pool this call completes, in one grid.

    Equivalent, byte for byte, to `kpool_ring_close_kernel` and
    `kpool_compress_kernel` followed by a per-pool dynamic FP8 quantization
    (`quantize_dynamic_scaled_fp8`, one group per pooled key) and the paged
    cache stores of the values and their scale. Pool `P` of a request lands at
    cache positions `[P * kpool, (P + 1) * kpool)`, `head_dim // kpool` values
    per position, with the pool's scale replicated into each position.

    Block `r < batch` closes request `r`'s pending tail-ring pool, if this call
    finishes it; every later block builds one pool entirely from this call's
    tokens. The tail ring is only read: `kpool_seed_tail_kernel` must run
    after this grid.

    Parameters:
        dtype: Element type of `tail`, `k` and `gate` (inferred).
        cache_t: The pooled key cache of one layer (inferred), FP8 with one
            scale per position.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.

    Args:
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`.
        k: Layer-normed indexer keys, `[total_tokens, head_dim]`.
        gate: Per-token gate scores, `[total_tokens, head_dim]`.
        ape: Within-pool position embedding, `[kpool, head_dim]`, f32.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch]`.
        slot_idx: Ring slot per request, `[batch]`.
        k_cache: The layer's pooled key cache.
        scale_ub: Upper bound on a pool's max-abs before the scale derives.
        ctx: Device context to launch on.
    """
    comptime pooled_dim = head_dim // kpool
    comptime assert head_dim % kpool == 0, "a pooled key spans kpool rows"
    comptime assert tail.flat_rank == 4, "tail is [slots, 2, kpool, head_dim]"
    comptime assert k.flat_rank == 2, "k is [total_tokens, head_dim]"
    comptime assert gate.flat_rank == 2, "gate is [total_tokens, head_dim]"
    comptime assert ape.flat_rank == 2, "ape is [kpool, head_dim]"
    comptime assert (
        cache_t.kv_params.head_size == pooled_dim
    ), "the cache holds head_dim // kpool values per position"
    comptime fp8_dtype = DType.float8_e4m3fn

    var batch = Int(input_row_offsets.dim[0]()) - 1
    if batch <= 0:
        return
    # The compressed pools number at most `total_tokens // kpool`; blocks past
    # the true count exit.
    var num_blocks = batch + Int(k.dim[0]()) // kpool
    var num_requests = Int32(batch)

    def kernel() {
        var tail,
        var k,
        var gate,
        var ape,
        var input_row_offsets,
        var cache_lengths,
        var slot_idx,
        var k_cache,
        var scale_ub,
        var num_requests,
    }:
        # Same ordering contract as the other k-pool kernels: wait before any
        # global read and before any early return.
        wait_on_dependent_grids()
        var batch_size = Int(num_requests)
        var c = thread_idx.x

        var logits = Array[Float32, kpool]()
        var vals = Array[Float32, kpool]()
        var b: Int
        var pool_id: Int
        var blk = block_idx.x
        if blk < batch_size:
            # The pending tail-ring pool; see `kpool_ring_close_kernel`.
            b = blk
            var cache_len = Int(cache_lengths[b])
            var ring_members = cache_len % kpool
            var row_start = Int(input_row_offsets[b])
            var n = Int(input_row_offsets[b + 1]) - row_start
            if ring_members == 0 or n < kpool - ring_members:
                return
            pool_id = cache_len // kpool
            var slot = Int(slot_idx[b])
            # Ring slot plane 0 holds keys, plane 1 their gate scores.
            comptime key_plane = 0
            comptime gate_plane = 1
            for m in range(kpool):
                var ape_m = ape[m, c][0]
                if m < ring_members:
                    logits[m] = (
                        tail[slot, gate_plane, m, c][0].cast[.float32]() + ape_m
                    )
                    vals[m] = tail[slot, key_plane, m, c][0].cast[.float32]()
                else:
                    var row = row_start + (m - ring_members)
                    logits[m] = gate[row, c][0].cast[.float32]() + ape_m
                    vals[m] = k[row, c][0].cast[.float32]()
        else:
            # The `local`-th pool built entirely from this call's tokens; see
            # `kpool_compress_kernel`. The pool counts are a running sum of
            # per-request floors, recomputed per block: `batch` is small.
            var pool_row = blk - batch_size
            var found = False
            b = 0
            var local = 0
            var seen = 0
            for i in range(batch_size):
                var len_i = Int(cache_lengths[i])
                var n_i = Int(input_row_offsets[i + 1]) - Int(
                    input_row_offsets[i]
                )
                var full = max(
                    (len_i + n_i) // kpool - ceildiv(len_i, kpool), 0
                )
                if pool_row < seen + full:
                    b = i
                    local = pool_row - seen
                    found = True
                    break
                seen += full
            if not found:
                return
            var cache_len = Int(cache_lengths[b])
            pool_id = ceildiv(cache_len, kpool) + local
            var align = (kpool - cache_len % kpool) % kpool
            var first_row = Int(input_row_offsets[b]) + align + local * kpool
            for m in range(kpool):
                var row = first_row + m
                logits[m] = gate[row, c][0].cast[.float32]() + ape[m, c][0]
                vals[m] = k[row, c][0].cast[.float32]()

        # Round through `dtype` as the unfused path's pooled tensor does, then
        # quantize the whole key as one group.
        var x = pool_channel[kpool](logits, vals).cast[dtype]().cast[.float32]()
        var pool_max = block.max[block_size=head_dim, broadcast=True](abs(x))
        var scale, scale_recip = compute_dynamic_fp8_scale[fp8_dtype](
            pool_max, scale_ub
        )
        var q = fp8_quantize[fp8_dtype](x, scale_recip)

        var pos = pool_id * kpool + c // pooled_dim
        k_cache.store(
            b, 0, pos, c % pooled_dim, cast_saturating[cache_t.dtype](q)
        )
        if c % pooled_dim == 0:
            k_cache.store_scale(b, 0, pos, 0, scale.cast[cache_t.scale_dtype]())

    ctx.enqueue_closure(
        kernel,
        grid_dim=num_blocks,
        block_dim=head_dim,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )


def kpool_append_ragged_paged_knorm[
    dtype: DType,
    cache_t: KVCacheT,
    KNormFnType: ImplicitlyCopyable
    & RegisterPassable
    & def(Int) -> SIMD[dtype, KPOOL_KNORM_LANE],
    GateFnType: ImplicitlyCopyable
    & RegisterPassable
    & def(Int, Int) -> Scalar[dtype],
    //,
    head_dim: Int,
    kpool: Int,
](
    tail: TileTensor[mut=False, dtype, address_space=.generic, ...],
    k_norm_fn: KNormFnType,
    gate_fn: GateFnType,
    ape: TileTensor[mut=False, .float32, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    slot_idx: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    k_cache: cache_t,
    scale_ub: Float32,
    num_tokens: Int,
    ctx: DeviceContext,
) raises:
    """Pools, quantizes and caches every pool this call completes, from raw
    keys it layer-norms itself.

    Writes the bytes `kpool_append_ragged_paged` writes given the normed keys:
    each pool's new members are normed in the grid, one warp a member, so
    neither the norm nor a copy of the gate scores runs as a launch of its
    own. The tail ring holds normed keys either way. A compressed pool finds
    its request with one block scan over the batch's pool counts.

    Parameters:
        dtype: Element type of `tail`, the keys and the gate scores
            (inferred).
        cache_t: The pooled key cache of one layer (inferred).
        KNormFnType: Type of `k_norm_fn` (inferred).
        GateFnType: Type of `gate_fn` (inferred).
        head_dim: Channels per key; also the block width. Must be
            `WARP_SIZE * KPOOL_KNORM_LANE`.
        kpool: Tokens per pool.

    Args:
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`.
        k_norm_fn: Called by a whole warp with a key row: returns lane `l`'s
            channels `[KPOOL_KNORM_LANE * l, KPOOL_KNORM_LANE * (l + 1))` of
            that row's layer-normed key.
        gate_fn: Gate score of `(row, channel)`.
        ape: Within-pool position embedding, `[kpool, head_dim]`, f32.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch]`.
        slot_idx: Ring slot per request, `[batch]`.
        k_cache: The layer's pooled key cache.
        scale_ub: Upper bound on a pool's max-abs before the scale derives.
        num_tokens: Rows of keys this call brings.
        ctx: Device context to launch on.
    """
    comptime pooled_dim = head_dim // kpool
    comptime num_warps = head_dim // WARP_SIZE
    comptime assert head_dim % kpool == 0, "a pooled key spans kpool rows"
    comptime assert (
        head_dim == WARP_SIZE * KPOOL_KNORM_LANE
    ), "a key is one warp pass of KPOOL_KNORM_LANE channels a lane"
    comptime assert tail.flat_rank == 4, "tail is [slots, 2, kpool, head_dim]"
    comptime assert ape.flat_rank == 2, "ape is [kpool, head_dim]"
    comptime assert (
        cache_t.kv_params.head_size == pooled_dim
    ), "the cache holds head_dim // kpool values per position"
    comptime fp8_dtype = DType.float8_e4m3fn

    var batch = Int(input_row_offsets.dim[0]()) - 1
    if batch <= 0:
        return
    # The compressed pools number at most `num_tokens // kpool`; blocks past
    # the true count exit.
    var num_blocks = batch + num_tokens // kpool
    var num_requests = Int32(batch)

    def kernel() {
        var tail,
        var k_norm_fn,
        var gate_fn,
        var ape,
        var input_row_offsets,
        var cache_lengths,
        var slot_idx,
        var k_cache,
        var scale_ub,
        var num_requests,
    }:
        # Same ordering contract as the other k-pool kernels: wait before any
        # global read and before any early return.
        wait_on_dependent_grids()
        var batch_size = Int(num_requests)
        var c = thread_idx.x

        # Member `m` of this block's pool is ring entry `m` below
        # `ring_members`, else key row `first_row + m`.
        var b: Int
        var pool_id: Int
        var ring_members = 0
        var slot = 0
        var first_row: Int
        var blk = block_idx.x
        if blk < batch_size:
            # The pending tail-ring pool; see `kpool_ring_close_kernel`.
            b = blk
            var cache_len = Int(cache_lengths[b])
            ring_members = cache_len % kpool
            var row_start = Int(input_row_offsets[b])
            var n = Int(input_row_offsets[b + 1]) - row_start
            if ring_members == 0 or n < kpool - ring_members:
                return
            pool_id = cache_len // kpool
            slot = Int(slot_idx[b])
            first_row = row_start - ring_members
        else:
            # The `local`-th pool built entirely from this call's tokens; see
            # `kpool_compress_kernel`. Each thread counts one request's whole
            # pools at a time and a block scan finds the request that owns
            # `pool_row`: one round of loads, where a serial walk over the
            # batch costs one dependent round per request.
            var pool_row = blk - batch_size
            @__address_space(.shared)
            var owner_storage = Array[Int32, 2](uninitialized=True)
            var owner = owner_storage.unsafe_ptr()
            if c == 0:
                owner.unsafe_store(0, Int32(-1))
            barrier()
            var seen = 0
            for base in range(0, batch_size, head_dim):
                var i = base + c
                var full = 0
                if i < batch_size:
                    var len_i = Int(cache_lengths[i])
                    var n_i = Int(input_row_offsets[i + 1]) - Int(
                        input_row_offsets[i]
                    )
                    full = max(
                        (len_i + n_i) // kpool - ceildiv(len_i, kpool), 0
                    )
                var inclusive = Int(
                    block.prefix_sum[block_size=head_dim](Int32(full))
                )
                var start = seen + inclusive - full
                if pool_row >= start and pool_row < seen + inclusive:
                    owner.unsafe_store(0, Int32(i))
                    owner.unsafe_store(1, Int32(pool_row - start))
                seen += Int(
                    block.broadcast[block_size=head_dim](
                        Int32(inclusive), src_thread=head_dim - 1
                    )
                )
            barrier()
            b = Int(owner.unsafe_load(0))
            if b < 0:
                return
            var local = Int(owner.unsafe_load(1))
            var cache_len = Int(cache_lengths[b])
            pool_id = ceildiv(cache_len, kpool) + local
            var align = (kpool - cache_len % kpool) % kpool
            first_row = Int(input_row_offsets[b]) + align + local * kpool

        # Ring slot plane 0 holds keys, plane 1 their gate scores. The gate
        # logits load first, so their latency overlaps the norm.
        comptime key_plane = 0
        comptime gate_plane = 1
        var logits = Array[Float32, kpool]()
        var vals = Array[Float32, kpool]()
        for m in range(kpool):
            var ape_m = ape[m, c][0]
            if m < ring_members:
                logits[m] = (
                    tail[slot, gate_plane, m, c][0].cast[.float32]() + ape_m
                )
                vals[m] = tail[slot, key_plane, m, c][0].cast[.float32]()
            else:
                logits[m] = gate_fn(first_row + m, c).cast[.float32]() + ape_m

        # Every return above is uniform across the block, so the whole block
        # reaches the barrier.
        @__address_space(.shared)
        var normed_storage = Array[Scalar[dtype], kpool * head_dim](
            uninitialized=True
        )
        var normed = normed_storage.unsafe_ptr()
        var lane = Int(lane_id())
        for m in range(c // WARP_SIZE, kpool, num_warps):
            if m >= ring_members:
                normed.unsafe_store(
                    m * head_dim + lane * KPOOL_KNORM_LANE,
                    k_norm_fn(first_row + m),
                )
        barrier()
        for m in range(kpool):
            if m >= ring_members:
                vals[m] = normed.unsafe_load(m * head_dim + c).cast[.float32]()

        # Round through `dtype` as the unfused path's pooled tensor does, then
        # quantize the whole key as one group.
        var x = pool_channel[kpool](logits, vals).cast[dtype]().cast[.float32]()
        var pool_max = block.max[block_size=head_dim, broadcast=True](abs(x))
        var scale, scale_recip = compute_dynamic_fp8_scale[fp8_dtype](
            pool_max, scale_ub
        )
        var q = fp8_quantize[fp8_dtype](x, scale_recip)

        var pos = pool_id * kpool + c // pooled_dim
        k_cache.store(
            b, 0, pos, c % pooled_dim, cast_saturating[cache_t.dtype](q)
        )
        if c % pooled_dim == 0:
            k_cache.store_scale(b, 0, pos, 0, scale.cast[cache_t.scale_dtype]())

    ctx.enqueue_closure(
        kernel,
        grid_dim=num_blocks,
        block_dim=head_dim,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )


def kpool_seed_tail_knorm[
    dtype: DType,
    KNormFnType: ImplicitlyCopyable
    & RegisterPassable
    & def(Int) -> SIMD[dtype, KPOOL_KNORM_LANE],
    GateFnType: ImplicitlyCopyable
    & RegisterPassable
    & def(Int, Int) -> Scalar[dtype],
    //,
    head_dim: Int,
    kpool: Int,
](
    tail: TileTensor[mut=True, dtype, address_space=.generic, ...],
    k_norm_fn: KNormFnType,
    gate_fn: GateFnType,
    input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    slot_idx: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """Stashes a call's trailing keys, which it layer-norms itself, and their
    gate scores in the tail ring.

    Stores what `kpool_seed_tail_kernel` stores given the normed keys; each
    trailing key is normed by one warp, as in
    `kpool_append_ragged_paged_knorm`.

    Parameters:
        dtype: Element type of `tail`, the keys and the gate scores
            (inferred).
        KNormFnType: Type of `k_norm_fn` (inferred).
        GateFnType: Type of `gate_fn` (inferred).
        head_dim: Channels per key; also the block width. Must be
            `WARP_SIZE * KPOOL_KNORM_LANE`.
        kpool: Tokens per pool.

    Args:
        tail: Per-slot ring, `[max_slots, 2, kpool, head_dim]`.
        k_norm_fn: See `kpool_append_ragged_paged_knorm`.
        gate_fn: Gate score of `(row, channel)`.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch]`.
        slot_idx: Ring slot per request, `[batch]`.
        ctx: Device context to launch on.
    """
    comptime num_warps = head_dim // WARP_SIZE
    comptime assert (
        head_dim == WARP_SIZE * KPOOL_KNORM_LANE
    ), "a key is one warp pass of KPOOL_KNORM_LANE channels a lane"
    comptime assert tail.flat_rank == 4, "tail is [slots, 2, kpool, head_dim]"

    var batch_size = Int(input_row_offsets.dim[0]()) - 1
    if batch_size <= 0:
        # A step can legitimately carry no requests, and a zero-width grid is
        # a launch error.
        return
    var num_requests = Int32(batch_size)

    def kernel() {
        var tail,
        var k_norm_fn,
        var gate_fn,
        var input_row_offsets,
        var cache_lengths,
        var slot_idx,
        var num_requests,
    }:
        # Same ordering contract as the other k-pool kernels.
        wait_on_dependent_grids()
        var r = block_idx.x
        if r >= Int(num_requests):
            return
        var c = thread_idx.x

        var row_start = Int(input_row_offsets[r])
        var n = Int(input_row_offsets[r + 1]) - row_start
        var cache_len = Int(cache_lengths[r])
        var end = cache_len + n
        # Positions after the last complete pool, clipped to this call.
        var seed_start = max((end // kpool) * kpool, cache_len)
        var tail_base = Int(slot_idx[r]) * 2 * kpool * head_dim
        var tail_flat = tail.reshape(row_major(tail.num_elements()))

        for pos in range(seed_start, end):
            var row = row_start + (pos - cache_len)
            tail_flat.store(
                (tail_base + (kpool + pos % kpool) * head_dim + c,),
                gate_fn(row, c),
            )
        var lane = Int(lane_id())
        for pos in range(seed_start + c // WARP_SIZE, end, num_warps):
            var row = row_start + (pos - cache_len)
            tail_flat.store(
                (
                    tail_base
                    + (pos % kpool) * head_dim
                    + lane * KPOOL_KNORM_LANE,
                ),
                k_norm_fn(row),
            )

    ctx.enqueue_closure(
        kernel,
        grid_dim=batch_size,
        block_dim=head_dim,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
