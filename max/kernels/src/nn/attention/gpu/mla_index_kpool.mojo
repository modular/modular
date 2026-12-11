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

from std.math import ceildiv, exp, max, rsqrt
from std.memory import unsafe_stack_allocation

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


@__name(
    t"mla_kpool_expand_topk_{kpool}_{pool_topk}_{always_select_tail}{'_own' if own_group else ''}"
)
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
    own_group: Bool = False,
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

    With `own_group` the tail is the query's own group instead: the positions
    from the group's first token through the query itself, 1 to `kpool` of
    them, whatever the query's offset in its group. It pairs with the indexer's
    `own_group`, which scores only the pools strictly before the query's group,
    so the row holds each of its positions once. Requires `always_select_tail`.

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
        own_group: Whether the appended tail is the query's own group, query
            included, rather than the positions no complete pool covers.
    Args:
        out_indices: Output `[total_seq_len, pool_topk * kpool + tail]`, where
            `tail` is `kpool` with `own_group`, `kpool - 1` when
            `always_select_tail` and 0 otherwise.
        pool_ids: Selected pool ids, `[total_seq_len, pool_topk]`, `-1` where
            fewer than `pool_topk` pools were available.
        input_row_offsets: Token row offsets per request, `[batch_size + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch_size]`.
        total_seq_len: Number of token rows.
    """
    comptime assert (
        always_select_tail or not own_group
    ), "the own group is the appended tail"
    comptime tail_width = kpool if own_group else (
        (kpool - 1) if always_select_tail else 0
    )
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

    var tail_count: Int
    comptime if own_group:
        # The query is its group's `(visible - 1) % kpool`-th member.
        tail_count = (visible - 1) % kpool + 1
    else:
        tail_count = (visible % kpool) if always_select_tail else 0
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
            Int32(tail_start + tail_idx)
            if tail_idx < tail_count
            else Int32(-1),
        )
        col += KPOOL_EXPAND_BLOCK_SIZE


@always_inline
def _locate_pool[
    kpool: Int, include_open: Bool
](
    pool_row: Int,
    batch_size: Int,
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
) -> Tuple[Bool, Int, Int]:
    """Finds the request and local rank of the `pool_row`-th pool of a call.

    The pool counts are a running sum of per-request counts, recomputed per
    block: `batch` is small. With `include_open` a request's first pool is the
    one its cached prefix ends in, which an earlier call began; otherwise pools
    start at the first whole pool of this call's tokens.

    Parameters:
        kpool: Tokens per pool.
        include_open: Whether the pool the cached prefix ends in counts.

    Args:
        pool_row: Index among all pools the call builds.
        batch_size: Requests in the call.
        cache_lengths: Cached-prefix length per request, `[batch]`.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.

    Returns:
        Whether the pool exists, its request, and its rank within the request.
    """
    var seen = 0
    for i in range(batch_size):
        var len_i = Int(cache_lengths[i])
        var n_i = Int(input_row_offsets[i + 1]) - Int(input_row_offsets[i])
        var first_pool: Int
        comptime if include_open:
            first_pool = len_i // kpool
        else:
            first_pool = ceildiv(len_i, kpool)
        var full = max((len_i + n_i) // kpool - first_pool, 0)
        if pool_row < seen + full:
            return (True, i, pool_row - seen)
        seen += full
    return (False, 0, 0)


@always_inline
def _store_pool_key_from_max[
    cache_t: KVCacheT, //, head_dim: Int, kpool: Int
](
    x: Float32,
    pool_max: Float32,
    b: Int,
    pool_id: Int,
    c: Int,
    scale_ub: Float32,
    cache: cache_t,
):
    """Quantizes a pooled key as one FP8 group and stores it with its scale.

    Every thread of the block holds one channel `x` of the key and the key's
    max-abs `pool_max`. Pool `pool_id` lands at cache positions
    `[pool_id * kpool, (pool_id + 1) * kpool)`, `head_dim // kpool` values
    each, with the scale on every position.

    Parameters:
        cache_t: The pooled key cache of one layer (inferred).
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.

    Args:
        x: This thread's channel of the pooled key, already rounded to the
            activation dtype.
        pool_max: Max-abs over the key's `head_dim` channels.
        b: Request index.
        pool_id: The pool's index within the request.
        c: This thread's channel.
        scale_ub: Upper bound on the key's max-abs before the scale derives.
        cache: The pooled key cache.
    """
    comptime pooled_dim = head_dim // kpool
    comptime fp8_dtype = DType.float8_e4m3fn
    var scale, scale_recip = compute_dynamic_fp8_scale[fp8_dtype](
        pool_max, scale_ub
    )
    var q = fp8_quantize[fp8_dtype](x, scale_recip)

    var pos = pool_id * kpool + c // pooled_dim
    cache.store(b, 0, pos, c % pooled_dim, cast_saturating[cache_t.dtype](q))
    if c % pooled_dim == 0:
        cache.store_scale(b, 0, pos, 0, scale.cast[cache_t.scale_dtype]())


@always_inline
def _store_pool_key[
    cache_t: KVCacheT, //, head_dim: Int, kpool: Int
](x: Float32, b: Int, pool_id: Int, c: Int, scale_ub: Float32, cache: cache_t):
    """Quantizes a pooled key as one FP8 group and stores it with its scale.

    Takes the key's max-abs with a block reduction, then stores it through
    `_store_pool_key_from_max`.

    Parameters:
        cache_t: The pooled key cache of one layer (inferred).
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.

    Args:
        x: This thread's channel of the pooled key, already rounded to the
            activation dtype.
        b: Request index.
        pool_id: The pool's index within the request.
        c: This thread's channel.
        scale_ub: Upper bound on the key's max-abs before the scale derives.
        cache: The pooled key cache.
    """
    var pool_max = block.max[block_size=head_dim, broadcast=True](abs(x))
    _store_pool_key_from_max[head_dim, kpool](
        x, pool_max, b, pool_id, c, scale_ub, cache
    )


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
            # `kpool_compress_kernel`.
            var loc = _locate_pool[kpool, False](
                blk - batch_size, batch_size, cache_lengths, input_row_offsets
            )
            if not loc[0]:
                return
            b = loc[1]
            var local = loc[2]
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
        _store_pool_key[head_dim, kpool](x, b, pool_id, c, scale_ub, k_cache)

    ctx.enqueue_closure(
        kernel,
        grid_dim=num_blocks,
        block_dim=head_dim,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )


def kpool_pool_store_ragged_paged[
    dtype: DType,
    freqs_dtype: DType,
    key_cache_t: KVCacheT,
    pool_cache_t: KVCacheT,
    //,
    head_dim: Int,
    kpool: Int,
    rope_dim: Int,
](
    k: TileTensor[mut=False, dtype, address_space=.generic, ...],
    w_value: TileTensor[mut=False, .float32, address_space=.generic, ...],
    w_gate: TileTensor[mut=False, .float32, address_space=.generic, ...],
    ape: TileTensor[mut=False, .float32, address_space=.generic, ...],
    norm_gamma: TileTensor[mut=False, .float32, address_space=.generic, ...],
    freqs_cis: TileTensor[mut=False, freqs_dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    key_cache: key_cache_t,
    pool_cache: pool_cache_t,
    norm_eps: Float32,
    scale_ub: Float32,
    ctx: DeviceContext,
) raises:
    """Pools, norms, ropes and FP8-caches every k-pool this call completes.

    The Hy4-flash indexer pools cached normalized token keys through fp32
    projections. For each group of `kpool` token keys `k_m`, per channel `c`:

        v[m, c]  = sum_j w_value[c, j] * k_m[j]
        g[m, c]  = sum_j w_gate[c, j] * k_m[j] + ape[m, c]
        pooled   = sum_m v[m, c] * softmax_m(g[m, c])
        y        = bf16(norm_gamma * pooled * rsqrt(mean(pooled^2) + eps))
        pool key = bf16(interleaved rope of y's trailing `rope_dim` channels
                        at the group's first token position)

    and the pool key is quantized as one FP8 group with a float32 scale and
    stored where `kpool_append_ragged_paged` stores it: pool `P` lands at cache
    positions `[P * kpool, (P + 1) * kpool)`, `head_dim // kpool` values per
    position, with the pool's scale replicated into each position.

    The projections run in fp32 FMAs inside the kernel: an fp32 matmul on
    SM100 runs as TF32, which loses the near-ties that decide the softmax.

    Members of a pool that started in an earlier call come from `key_cache`,
    the per-token key leaf. The call's trailing, still incomplete group is
    written back to `key_cache`, so a later call finds it. Only rows at or past
    each request's cached length are written, and only rows before it are
    read, so the two never overlap.

    Block `b < batch` stores request `b`'s trailing keys; every later block
    builds one pool.

    Parameters:
        dtype: Element type of `k` and `key_cache` (inferred).
        freqs_dtype: Element type of `freqs_cis` (inferred).
        key_cache_t: The per-token key leaf of one layer (inferred).
        pool_cache_t: The pooled key cache of one layer (inferred), FP8 with
            one scale per position.
        head_dim: Channels per key; also the block width.
        kpool: Tokens per pool.
        rope_dim: Trailing channels that get rotary embedding.

    Args:
        k: This call's normalized token keys, `[total_tokens, head_dim]`.
        w_value: Value projection `[head_dim, head_dim]` (output, input), f32.
        w_gate: Gate projection `[head_dim, head_dim]` (output, input), f32.
        ape: Within-pool position embedding `[kpool, head_dim]`, f32.
        norm_gamma: Scale of the pooled key's RMSNorm, `[head_dim]`, f32. The
            reference loads the weight in bfloat16, so it holds bfloat16-rounded
            values, which the kernel then keeps in fp32.
        freqs_cis: Rotary table `[max_position, rope_dim]`: the cosine and sine
            of pair `i` at `[position, 2 * i]` and `[position, 2 * i + 1]`. The
            reference rounds both to the activation dtype (bf16) before it
            multiplies, so a bf16 table reproduces it. A pool's position is
            its first slot, `pool_id * kpool`, which is its token position for
            text; image spans would need the indexer's position ids instead.
            The table must cover every pool's first position; only a debug
            build checks it.
        input_row_offsets: Token row offsets per request, `[batch + 1]`.
        cache_lengths: Cached-prefix length per request, `[batch]`.
        key_cache: The token-key leaf of the layer, `head_dim` wide.
        pool_cache: The pooled key cache of the layer.
        norm_eps: Epsilon of the RMSNorm.
        scale_ub: Upper bound on a pool's max-abs before the scale derives.
        ctx: Device context to launch on.
    """
    comptime pooled_dim = head_dim // kpool
    comptime nope_dim = head_dim - rope_dim
    comptime assert head_dim % kpool == 0, "a pooled key spans kpool rows"
    comptime assert (
        rope_dim > 0 and rope_dim % 2 == 0 and rope_dim <= head_dim
    ), "rope rotates whole pairs of trailing channels"
    comptime assert head_dim % 4 == 0, "the projections load four weights"
    comptime assert k.flat_rank == 2, "k is [total_tokens, head_dim]"
    comptime assert w_value.flat_rank == 2, "w_value is [head_dim, head_dim]"
    comptime assert w_gate.flat_rank == 2, "w_gate is [head_dim, head_dim]"
    comptime assert ape.flat_rank == 2, "ape is [kpool, head_dim]"
    comptime assert norm_gamma.flat_rank == 1, "norm_gamma is [head_dim]"
    comptime assert freqs_cis.flat_rank == 2, "freqs_cis is [positions, rope]"
    comptime assert (
        key_cache_t.kv_params.head_size == head_dim
        and key_cache_t.dtype == dtype
    ), "the key leaf holds one head_dim-wide row per token, in k's dtype"
    comptime assert (
        pool_cache_t.kv_params.head_size == pooled_dim
    ), "the pool cache holds head_dim // kpool values per position"

    var batch = Int(input_row_offsets.dim[0]()) - 1
    # A request completes at most `ceildiv(n, kpool)` pools, so the pools
    # number at most `total_tokens // kpool + batch`; blocks past the true
    # count exit.
    var num_blocks = 2 * batch + Int(k.dim[0]()) // kpool
    var num_requests = Int32(batch)

    def kernel() {
        var k,
        var w_value,
        var w_gate,
        var ape,
        var norm_gamma,
        var freqs_cis,
        var input_row_offsets,
        var cache_lengths,
        var key_cache,
        var pool_cache,
        var norm_eps,
        var scale_ub,
        var num_requests,
    }:
        # Same ordering contract as the other k-pool kernels: wait before any
        # global read and before any early return.
        wait_on_dependent_grids()
        var batch_size = Int(num_requests)
        var c = thread_idx.x
        var blk = block_idx.x

        if blk < batch_size:
            # Stash the trailing rows of the request's incomplete group.
            var cache_len = Int(cache_lengths[blk])
            var row_start = Int(input_row_offsets[blk])
            var end = cache_len + Int(input_row_offsets[blk + 1]) - row_start
            for pos in range(max((end // kpool) * kpool, cache_len), end):
                key_cache.store(
                    blk,
                    0,
                    pos,
                    c,
                    k[row_start + pos - cache_len, c][0].cast[
                        key_cache_t.dtype
                    ](),
                )
            return

        # The `local`-th pool this call completes. The first one may start in
        # an earlier call, the rest are built from this call's tokens alone.
        var loc = _locate_pool[kpool, True](
            blk - batch_size, batch_size, cache_lengths, input_row_offsets
        )
        if not loc[0]:
            return
        var b = loc[1]
        var local = loc[2]

        var cache_len = Int(cache_lengths[b])
        var row_start = Int(input_row_offsets[b])
        var pool_id = cache_len // kpool + local
        var first_pos = pool_id * kpool
        debug_assert(
            first_pos < Int(freqs_cis.dim[0]()),
            "kpool_pool_store: a pool starts past the rotary table",
        )

        var members = unsafe_stack_allocation[
            kpool * head_dim, Float32, address_space=.shared
        ]()
        var roped = unsafe_stack_allocation[
            head_dim, Float32, address_space=.shared
        ]()
        comptime for m in range(kpool):
            var pos = first_pos + m
            var x: Float32
            if pos < cache_len:
                x = key_cache.load[width=1](b, 0, pos, c).cast[.float32]()
            else:
                x = k[row_start + pos - cache_len, c][0].cast[.float32]()
            members[unsafe_offset=m * head_dim + c] = x
        barrier()

        var values = Array[Float32, kpool](fill=0)
        var gates = Array[Float32, kpool](fill=0)
        var wv = w_value.reshape(row_major(w_value.num_elements()))
        var wg = w_gate.reshape(row_major(w_gate.num_elements()))
        for j in range(0, head_dim, 4):
            var wv4 = wv.load[width=4]((c * head_dim + j,))
            var wg4 = wg.load[width=4]((c * head_dim + j,))
            comptime for jj in range(4):
                comptime for m in range(kpool):
                    var x = members[unsafe_offset=m * head_dim + j + jj]
                    values[m] = values[m] + wv4[jj] * x
                    gates[m] = gates[m] + wg4[jj] * x

        var logits = Array[Float32, kpool]()
        comptime for m in range(kpool):
            logits[m] = gates[m] + ape[m, c][0]
        var pooled = pool_channel[kpool](logits, values)

        var mean_sq = block.sum[block_size=head_dim](pooled * pooled) / Float32(
            head_dim
        )
        var normed = norm_gamma[c][0] * (pooled * rsqrt(mean_sq + norm_eps))
        # The norm returns the activation dtype before the rotation.
        var y = normed.cast[.bfloat16]().cast[.float32]()
        roped[unsafe_offset=c] = y
        barrier()

        var out = y
        if c >= nope_dim:
            var pair = (c - nope_dim) // 2
            var cs = freqs_cis[first_pos, 2 * pair][0].cast[.float32]()
            var sn = freqs_cis[first_pos, 2 * pair + 1][0].cast[.float32]()
            if (c - nope_dim) % 2 == 0:
                out = y * cs - roped[unsafe_offset=c + 1] * sn
            else:
                out = y * cs + roped[unsafe_offset=c - 1] * sn

        # Round through the activation dtype as the reference does, then
        # quantize the whole key as one group.
        var x = out.cast[.bfloat16]().cast[.float32]()
        _store_pool_key[head_dim, kpool](x, b, pool_id, c, scale_ub, pool_cache)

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
