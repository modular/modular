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

"""M4 verification for SM100 FA4 1Q split-K: writer-combines-all DSMEM O combine.

Target hardware family: NVIDIA sm_10x. The cluster + DSMEM path runs only on
a GPU with a known GPC layout (B200); the others take the workspace split-K.

## What this guards

Either split-K mechanism (in-cluster DSMEM or workspace) has the writer
(partition 0) emit the FULL combined O over the whole `[0, num_keys)` range,
so the oracle is plain `mha_gpu_naive` over the entire cache with the
SAME mask object — no windowing, no per-partition weight. The split kernel
(Run 1) and the naive reference (Run 2) share the same mask, so the comparison
is mask- and depth-agnostic.

This file is parametrized by compile-time defines so one source drives a
`mask × depth × P` sweep (see BUILD):
  * `-D FA4_1Q_SPLITK_CACHE=N`  sets the KV cache length, which STEERS the
        dispatch's auto-selected partition count P. The production dispatch has
        no compile-time P knob (it auto-picks the largest P from the candidate
        set {16,10,8,6,4,2} -- no longer pow2-only -- whose clusters all fit one
        GPC-fragmented wave, bounded by KV length); with this file's tiny prompt
        the `by_cache = N // 512` term dominates, so for the default 8-kv-head
        shape P is the largest candidate C with C <= N//512 and raw_grid_1q <=
        _max_resident_clusters[gpu](C): 1024->2, 2048->4, 3072->6, 4096->8,
        5120->10 (512->1). P=16 needs raw_grid_1q <= 7 (the GPC cap on 16-CTA
        clusters), unreachable at 8 kv-heads -- see FA4_1Q_SPLITK_KVHEADS. The
        test replays this GPC-aware scan (`_max_resident_clusters`) to predict
        P for its log line and window checks; the dispatch's bucketing can
        launch a different P.
  * `-D FA4_1Q_SPLITK_KVHEADS=H`  sets num_kv_heads (default 8; num_q_heads =
        8*H). raw_grid_1q == H for this harness, so a P=16 target uses H=4
        (raw_grid_1q=4 <= 7) with CACHE=8192 (by_cache=16) to steer the
        predicted P to 16. The dispatch takes a cluster only for a zero-waste
        size (`_cluster_splitk_candidates`), so the launch can still take the
        workspace split-K.
  * `-D FA4_1Q_SPLITK_MASK=M`   selects the mask:
        0=Null, 1=Causal, 2=Chunked, 3=SlidingWindowCausal,
        4=SlidingWindowNonCausal.
  * `-D FA4_1Q_SPLITK_DEPTH=D`  selects `head_size` (64 or 128).

Null and Causal have `start_column == 0` and exact `total_iters`, so static
split-K partitioning is exact (committed coverage). The windowed masks
(Chunked / SlidingWindow*) have `start_column > 0`; they are a discovery sweep —
a pass confirms the per-partition slicing handles a nonzero lower bound, a
failure (or an empty partition at large P) points at later milestones (M5/M6).

## Tolerance

`atol = 0.04`. The kernel computes scores in bf16-MMA + f32-softmax while the
host reference casts the SAME bf16 Q/K to f32 and dots in f32; the exp2/LSE math
matches the kernel ops. The dominant error is bf16 input rounding amplified
through the softmax weights, plus the bf16 output store. Empirically < 0.04.
"""

from std.collections import Set
from std.math import ceildiv, rsqrt
from std.random import random_ui64, seed
from std.sys import get_defined_int, get_defined_bool
from std.testing import assert_equal

from max.gpu.host import DeviceContext
from max.gpu.host.info import _max_resident_clusters
from layout import Coord, Idx, TileTensor, row_major
from layout._fillers import random
from kv_cache.types import (
    KVCacheStaticParams,
    PagedKVCacheCollection,
)
from nn.attention.gpu.mha import flash_attention, mha_gpu_naive
from nn.attention.gpu.nvidia.sm100.dispatch import (
    _bucket_ws,
    _ws_g_by_cache,
    _ws_g_p_ceiling,
    ws_p_ceiling,
)
from nn.attention.operand_masks import RelativeLogitsMask
from nn.attention.mha_mask import (
    MHAMask,
    NoView,
    NullMask,
    CausalMask,
    ChunkedMask,
    SlidingWindowCausalMask,
    SlidingWindowNonCausalMask,
)


comptime _LUT_TAIL_PAD = 16

# Window/chunk sizes for the discovery masks. With score_row ~ 1024 and BN=128,
# SW_WINDOW=896 puts start_column at tile 1 (active keys ~ [129, 1024], ~8 active
# tiles) — a genuine start_column > 0 while keeping P=2/4 non-empty. P=8 on a
# windowed mask may yield an empty partition (active count < 8), which is an M6
# discovery, not a combine bug. CHUNK is a representative ChunkedMask window.
comptime SW_WINDOW = 896
comptime CHUNK = 512


def padded_lut_cols(cols: Int) -> Int:
    return ((cols + 7) // 8) * 8 + _LUT_TAIL_PAD


def execute_combine_test[
    mask_t: MHAMask, head_size: Int
](mask: mask_t, ctx: DeviceContext) raises:
    # Which partition's diagnostic window to print (W=0 = the combine writer).
    # P itself is no longer forced -- the dispatch auto-selects it; we steer it
    # via the cache length and recompute it below to know the realized value.
    comptime W = get_defined_int["FA4_1Q_SPLITK_WRITER", 0]()
    # `-D FA4_1Q_SPLITK_SINK=True` enables attention sinks on BOTH the split-K
    # run and the naive oracle. With a windowed mask + large P some partitions
    # (incl. trailing ones) are empty; the sink mass must still be folded into
    # the cluster-global denominator EXACTLY ONCE (by the always-non-empty
    # rank-0 writer), never by an empty partition. This exercises that path.
    comptime USE_SINK = get_defined_bool["FA4_1Q_SPLITK_SINK", False]()

    # gpt-oss-20b-like shape: 64 q-heads, 8 kv-heads (group 8). `num_kv_heads` is
    # steerable so a P=16 target can shrink the work-item count: with this tiny
    # prompt (one tile), batch 1, and fuse_gqa, raw_grid_1q == num_kv_heads, and
    # the GPC-aware dispatch only picks P=16 when raw_grid_1q <=
    # _max_resident_clusters[B200.gpu_info()](16) (== 7). The _p16 targets set
    # KVHEADS=4 (raw_grid_1q=4); the default 8 keeps every other target
    # byte-identical. Group ratio stays 8.
    comptime num_kv_heads = get_defined_int["FA4_1Q_SPLITK_KVHEADS", 8]()
    comptime group = 8
    comptime num_q_heads = num_kv_heads * group
    comptime kv_params = KVCacheStaticParams(
        num_heads=num_kv_heads, head_size=head_size
    )
    comptime dtype = DType.bfloat16
    comptime page_size = 128
    comptime kv_heads = kv_params.num_heads
    comptime num_layers = 1
    comptime layer_idx = 0
    # head_size in {64,128} / page_size=128 -> FA4 1Q BN == 128 == page_size:
    # each combined tile is exactly one cache page.
    comptime BN = 128

    # valid_length > 32 keeps this in the 1Q / split-K regime: the SM100 dispatch
    # routes max_prompt_len <= 32 (depth-128, non-sink) to the WS BM=32 datapath,
    # which would otherwise steal these depth-128 split-K cases. Still << a 2Q
    # tile (BM=256), so the auto-P heuristic replicated below is unchanged.
    var valid_length = 64
    # Shape-driven split-K: the dispatch auto-selects P (no compile-time P knob);
    # we steer it via cache length + kv-head count (the GPC-aware scan below
    # predicts P).
    var cache_length = get_defined_int["FA4_1Q_SPLITK_CACHE", 1024]()
    var num_keys = cache_length + valid_length
    var total_length = valid_length
    var batch_size = 1

    # Predict P with the dispatch's GPC-aware auto-P scan (sm100/dispatch.mojo).
    # The prompt is tiny (valid_length = 2 << any 1Q tile), so there is exactly
    # one prompt tile and (with fuse_gqa folding the q-heads into the kv-heads)
    # raw_grid_1q = num_kv_heads * batch_size. The scan picks the largest C in
    # {16, 10, 8, 6, 4, 2} with C <= by_cache AND
    # raw_grid_1q <= _max_resident_clusters[gpu](C) (GPC co-residency), else
    # P=1.
    # `P` is a prediction for the log line and the window checks only: the
    # dispatch buckets its split through `_bucket_ws` and uses a cluster only
    # for a zero-waste size, so the launched split can differ.
    var raw_grid_1q = UInt32(kv_heads * batch_size)
    var by_cache = UInt32(cache_length) // UInt32(512)
    var P: Int = 1
    var chosen: Bool = False
    # Scan the cluster sizes largest first; the first that fits wins.
    #
    # A GPU with no known GPC layout has no cluster sizes, so `P` stays 1 and
    # the dispatch takes the workspace split-K, which this test still compares
    # with the full-range oracle.
    comptime for C in [16, 10, 8, 6, 4, 2]:
        comptime resident = _max_resident_clusters[ctx.default_device_info](C)
        comptime if resident:
            comptime fits_wave = UInt32(resident.value())
            if (
                (not chosen)
                and UInt32(C) <= by_cache
                and raw_grid_1q <= fits_wave
            ):
                chosen = True
                P = C

    # Front-loaded balanced split (matches `splitk_window`); diagnostic only
    # here -- the combine writer emits the FULL O, so the oracle is full-range.
    var T = ceildiv(num_keys, BN)
    var q_tiles, r_tiles = divmod(T, P)
    var cb = W * q_tiles + min(W, r_tiles)
    var ce = (W + 1) * q_tiles + min(W + 1, r_tiles)
    var win_begin = cb * BN
    var win_end = min(ce * BN, num_keys)
    var window_len = win_end - win_begin

    print(
        t"test_mha_sm100_1q_splitk_combine:"
        t" mask={mask_t.name()} depth={head_size} P={P} num_keys={num_keys} T={T} sink={USE_SINK}"
    )
    if not (T >= P):
        raise Error("test misconfigured: need T >= P (no empty partitions)")
    if not (ce > cb):
        raise Error("partition window is empty (T < P?)")

    comptime Collection = PagedKVCacheCollection[
        dtype,
        kv_params,
        page_size,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]

    var scale = rsqrt(Float32(head_size))

    seed(0x5151)

    # --- Row offsets (single sequence) ---
    var input_row_offsets = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    input_row_offsets[0] = 0
    input_row_offsets[1] = UInt32(valid_length)
    var input_row_offsets_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    ctx.enqueue_copy(input_row_offsets_dev, input_row_offsets)
    var input_row_offsets_tt = (
        TileTensor(
            input_row_offsets_dev,
            row_major(Int64(len(input_row_offsets_dev))),
        )
        .as_imm()
        .as_unsafe_any_origin()
    )

    # --- Q (ragged: [total_length, num_q_heads, head_size]) ---
    var q_size = total_length * num_q_heads * head_size
    var q_host = ctx.enqueue_create_host_buffer[dtype](q_size)
    var q_host_tt = TileTensor(
        q_host, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    )
    random(q_host_tt)
    var q_dev = ctx.enqueue_create_buffer[dtype](q_size)
    ctx.enqueue_copy(q_dev, q_host)
    var q_tt = TileTensor(
        q_dev, row_major(total_length, Idx[num_q_heads], Idx[head_size])
    ).as_imm()

    # --- Paged KV blocks (shared physical storage for both runs) ---
    var num_paged_blocks = ceildiv(num_keys, page_size) * batch_size + 4
    comptime BlocksLayout = Collection.blocks_tt_layout
    var blocks_shape = Coord[*BlocksLayout.shape_types]()
    blocks_shape[0] = Int64(num_paged_blocks)
    blocks_shape[2] = Int64(num_layers)
    var blocks_strides = Coord[*BlocksLayout.stride_types]()
    blocks_strides[0] = Int64(
        2 * num_layers * page_size * kv_params.num_heads * head_size
    )
    blocks_strides[1] = Int64(
        num_layers * page_size * kv_params.num_heads * head_size
    )
    var blocks_layout = BlocksLayout(blocks_shape, blocks_strides)
    var kv_block_size = (
        num_paged_blocks
        * 2
        * num_layers
        * page_size
        * kv_params.num_heads
        * head_size
    )
    var kv_block_host = ctx.enqueue_create_host_buffer[dtype](kv_block_size)
    var kv_block_host_tt = TileTensor(kv_block_host, blocks_layout)
    random(kv_block_host_tt)
    var kv_block_dev = ctx.enqueue_create_buffer[dtype](kv_block_size)
    ctx.enqueue_copy(kv_block_dev, kv_block_host)
    var kv_block_paged_tt = TileTensor(kv_block_dev, blocks_layout)

    # --- Full lookup table (unique physical block per logical page) ---
    var full_pages = ceildiv(num_keys, page_size)
    var lut_cols = padded_lut_cols(full_pages)
    var paged_lut_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size * lut_cols
    )
    var lut_set = Set[Int]()
    for blk in range(full_pages):
        var randval = Int(random_ui64(0, UInt64(num_paged_blocks - 1)))
        while randval in lut_set:
            randval = Int(random_ui64(0, UInt64(num_paged_blocks - 1)))
        lut_set.add(randval)
        paged_lut_host[blk] = UInt32(randval)

    # ============ Run 1: split FA4 over the FULL cache ============
    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    cache_lengths_host[0] = UInt32(cache_length)
    var cache_lengths_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_dev, cache_lengths_host)
    var cache_lengths_tt = (
        TileTensor(cache_lengths_dev, row_major(Int64(len(cache_lengths_dev))))
        .as_imm()
        .as_unsafe_any_origin()
    )

    var paged_lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * lut_cols
    )
    ctx.enqueue_copy(paged_lut_dev, paged_lut_host)
    var paged_lut_tt = (
        TileTensor(paged_lut_dev, row_major(Int64(batch_size), Int64(lut_cols)))
        .as_imm()
        .as_unsafe_any_origin()
    )

    var kv_collection = Collection(
        # K and V occupy disjoint per-page regions; erased origins allow
        # the attention kernel to borrow both cache views.
        kv_block_paged_tt.as_unsafe_any_origin(),
        cache_lengths_tt,
        paged_lut_tt,
        UInt32(valid_length),
        UInt32(num_keys),
    )
    var k_cache = kv_collection.get_key_cache(layer_idx)
    var v_cache = kv_collection.get_value_cache(layer_idx)

    var test_out_size = total_length * num_q_heads * head_size
    var test_out_dev = ctx.enqueue_create_buffer[dtype](test_out_size)
    var test_out_tt = TileTensor(
        test_out_dev,
        row_major(total_length, Idx[num_q_heads], Idx[head_size]),
    )

    # --- Per-head sink weights. `num_q_heads` entries (sinks are indexed by the
    # query head). Zero-filled when sinks are off so the tensor is always valid
    # to construct; the `sink=True` parameter is what actually folds them in. ---
    var sinks_host = ctx.enqueue_create_host_buffer[dtype](num_q_heads)
    for h in range(num_q_heads):
        comptime if USE_SINK:
            # Spread per head to ~[-1, 2.5): a material shift to the softmax
            # denominator that also exercises the head-indexed sink lookup.
            sinks_host[h] = Scalar[dtype](
                Float32(h % 8) * Float32(0.5) - Float32(1.0)
            )
        else:
            sinks_host[h] = Scalar[dtype](0)
    var sinks_dev = ctx.enqueue_create_buffer[dtype](num_q_heads)
    ctx.enqueue_copy(sinks_dev, sinks_host)
    var sinks_tt = (
        TileTensor(sinks_dev, row_major(Int64(len(sinks_dev))))
        .as_imm()
        .as_unsafe_any_origin()
    )

    comptime if USE_SINK:
        flash_attention[ragged=True, sink=True](
            test_out_tt,
            q_tt,
            k_cache,
            v_cache,
            mask,
            input_row_offsets_tt,
            scale,
            ctx,
            sink_weights=sinks_tt,
        )
    else:
        flash_attention[ragged=True](
            test_out_tt,
            q_tt,
            k_cache,
            v_cache,
            mask,
            input_row_offsets_tt,
            scale,
            ctx,
        )

    # ============ Run 2: naive over the FULL key range [0, num_keys) =====
    # M4 writer-combines-all: partition 0 writes the FULL combined O, so the
    # oracle is plain `mha_gpu_naive` over the entire cache with the same mask
    # (no windowing, no per-partition weight). Reuses Run 1's paged collection.
    var ref_out_dev = ctx.enqueue_create_buffer[dtype](test_out_size)
    var ref_out_tt = TileTensor(
        ref_out_dev,
        row_major(total_length, Idx[num_q_heads], Idx[head_size]),
    )
    comptime if USE_SINK:
        mha_gpu_naive[ragged=True, sink=True](
            q_tt,
            k_cache,
            v_cache,
            mask,
            ref_out_tt,
            input_row_offsets_tt,
            scale,
            batch_size,
            valid_length,
            num_keys,
            num_q_heads,
            head_size,
            group,
            ctx,
            sinks_tt,
        )
    else:
        mha_gpu_naive[ragged=True](
            q_tt,
            k_cache,
            v_cache,
            mask,
            ref_out_tt,
            input_row_offsets_tt,
            scale,
            batch_size,
            valid_length,
            num_keys,
            num_q_heads,
            head_size,
            group,
            ctx,
        )

    ctx.synchronize()

    var test_out_host = ctx.enqueue_create_host_buffer[dtype](test_out_size)
    var ref_out_host = ctx.enqueue_create_host_buffer[dtype](test_out_size)
    ctx.enqueue_copy(test_out_host, test_out_dev)
    ctx.enqueue_copy(ref_out_host, ref_out_dev)
    ctx.synchronize()

    # M4: the writer (partition 0) emits the FULL combined O; compare it
    # directly to the full-range naive (no per-partition weight). Track the worst
    # error PER DEPTH BLOCK (one block = one combine column = 64 bf16 elems under
    # the 128B output swizzle), not just the global max: a structural combine
    # fault (e.g. the depth-128 `o_final` single-column clobber, #36, which copied
    # depth [64,128) over [0,64)) CONFINES large error to one block, while bf16
    # rounding scatters at the ~2^-8 floor. The per-block balance assert below
    # then catches a swap whose magnitude would slip UNDER the global atol.
    comptime BLK = 64
    var max_abs_diff: Float32 = 0.0
    var argmax_idx = 0
    var blk0_max: Float32 = 0.0  # depth [0, 64)
    var blk1_max: Float32 = 0.0  # depth [64, 128), only populated at depth 128
    for i in range(total_length):
        for h in range(num_q_heads):
            for d in range(head_size):
                var flat = (i * num_q_heads + h) * head_size + d
                var a = test_out_host[flat].cast[.float32]()
                var expected = ref_out_host[flat].cast[.float32]()
                var diff = abs(a - expected)
                if diff > max_abs_diff:
                    max_abs_diff = diff
                    argmax_idx = flat
                if d < BLK:
                    blk0_max = max(blk0_max, diff)
                else:
                    blk1_max = max(blk1_max, diff)
    print(
        t"  max-abs diff(split combined O, full naive) = {max_abs_diff}  at"
        t" flat idx {argmax_idx}  block0= {blk0_max}  block1= {blk1_max}"
    )

    _ = q_dev^
    _ = kv_block_dev^
    _ = paged_lut_dev^
    _ = input_row_offsets_dev^
    _ = cache_lengths_dev^
    _ = test_out_dev^
    _ = ref_out_dev^
    _ = sinks_dev^

    comptime atol = Float32(0.04)
    if max_abs_diff > atol:
        raise Error(
            "split-K P="
            + String(P)
            + " mask="
            + String(mask_t.name())
            + " depth="
            + String(head_size)
            + " combined O diverged from full naive: max-abs diff "
            + String(max_abs_diff)
            + " > atol "
            + String(atol)
        )

    # Per-block structural ("where") check, depth 128 only (one block at depth
    # 64). A correct combine produces bf16 noise scattered across both depth
    # blocks at the ~2^-8 floor; a column clobber/swap pins large error to one
    # block. Fire only when the worse block is well above noise (> half atol) so
    # the floor never flakes, and require a >5x imbalance (the #36 bug was
    # 10-200x; chunked block0 0.866 vs block1 ~0.0039). This catches a swap whose
    # global magnitude would slip under atol -- "check WHERE the worst error sits".
    comptime if head_size > BLK:
        var worse = max(blk0_max, blk1_max)
        var better = min(blk0_max, blk1_max)
        if worse > Float32(0.5) * atol and worse > Float32(5.0) * better:
            raise Error(
                "split-K P="
                + String(P)
                + " mask="
                + String(mask_t.name())
                + " depth="
                + String(head_size)
                + " combine error concentrated in one depth block (block0 "
                + String(blk0_max)
                + " vs block1 "
                + String(blk1_max)
                + ") -- structural combine bug (column clobber/swap), not bf16"
                " noise"
            )

    print("test_mha_sm100_1q_splitk_combine: PASSED")


def _auto_p[
    sm_count: Int, oversubscribe: Bool = True
](by_cache: Int, raw_grid: Int) -> Int:
    """Buckets `by_cache` at `raw_grid` with that grid's real ceiling.

    Every `raw_grid` asserted below has a ceiling of 2 or more. A result of 1
    thus shows the saturation guard, not the ceiling.

    `oversubscribe` mirrors the mask gate in `mha_sm100_dispatch`: `True` is
    an unbounded mask, `False` a sliding window.
    """
    return _bucket_ws[sm_count](
        by_cache,
        Int(ws_p_ceiling[sm_count, oversubscribe](UInt32(raw_grid))),
        raw_grid,
    )


def _by_cache(mask: Some[MHAMask], num_keys: UInt32) -> UInt32:
    """Calls `_ws_g_by_cache` at depth 128, BN 256 and page size 128."""
    return _ws_g_by_cache[128, 32, 256, 128](mask, num_keys)


def main() raises:
    comptime MASK = get_defined_int["FA4_1Q_SPLITK_MASK", 0]()
    comptime DEPTH = get_defined_int["FA4_1Q_SPLITK_DEPTH", 64]()

    assert_equal(ws_p_ceiling[148, True](24), UInt32(37))
    assert_equal(ws_p_ceiling[148, True](25), UInt32(35))

    # A sliding-window mask drops the over-subscription, so the ceiling
    # targets `sm_count` CTAs rather than `6 * sm_count`.
    assert_equal(ws_p_ceiling[148, False](1), UInt32(148))
    assert_equal(ws_p_ceiling[148, False](12), UInt32(12))
    assert_equal(ws_p_ceiling[148, False](24), UInt32(6))
    assert_equal(ws_p_ceiling[148, False](48), UInt32(3))
    assert_equal(ws_p_ceiling[148, False](96), UInt32(1))
    assert_equal(ws_p_ceiling[148, False](149), UInt32(1))

    # The WS-G ceiling matches `ws_p_ceiling` inside the one-wave sweep and
    # follows the one-wave split past it. Raw grids 128 and 256 are Inkling
    # decode at batch 32 and 64 with 4 KV heads.
    assert_equal(_ws_g_p_ceiling[148, True](24), UInt32(37))
    assert_equal(_ws_g_p_ceiling[148, True](32), UInt32(4))
    assert_equal(_ws_g_p_ceiling[148, True](64), UInt32(2))
    assert_equal(_ws_g_p_ceiling[148, True](128), UInt32(1))
    assert_equal(_ws_g_p_ceiling[148, True](256), UInt32(1))

    # The `_bucket_ws` saturation guard. A `by_cache` of 0 is a cache too short
    # for a rung, which is the only cache the guard applies to.
    comptime SM_COUNT = 148
    comptime HALF_WAVE = SM_COUNT // 2
    # A grid below `sm_count` has no last wave. The split stays.
    assert_equal(_auto_p[SM_COUNT](0, SM_COUNT - 1), 2)
    # An exact multiple fills every wave and leaves no SM idle.
    assert_equal(_auto_p[SM_COUNT](0, SM_COUNT), 1)
    # A last wave that is half full or less leaves idle SMs. The split stays.
    assert_equal(_auto_p[SM_COUNT](0, SM_COUNT + HALF_WAVE), 2)
    # One work item more makes the last wave too full. The split goes.
    assert_equal(_auto_p[SM_COUNT](0, SM_COUNT + HALF_WAVE + 1), 1)
    # The boundary is per wave, not a property of the first wave.
    assert_equal(_auto_p[SM_COUNT](0, 2 * SM_COUNT + HALF_WAVE), 2)
    # A cache long enough for a rung does not meet the guard. It splits even at
    # an exact multiple: rung 4, capped by the ceiling.
    assert_equal(_auto_p[SM_COUNT](4, 2 * SM_COUNT), 3)

    # Without over-subscription the ceiling binds where the key-count ramp
    # used to win. `by_cache` is 8 throughout: the 4096 visible keys of the
    # measured sliding-window model over the 1Q 512-key divisor, which is what
    # split every one of these shapes into 8 partitions before the mask gate.
    assert_equal(_auto_p[SM_COUNT, False](8, 12), 8)
    assert_equal(_auto_p[SM_COUNT, False](8, 24), 6)
    assert_equal(_auto_p[SM_COUNT, False](8, 48), 3)
    assert_equal(_auto_p[SM_COUNT, False](8, 96), 1)
    # An unbounded mask keeps the 8 the ramp asks for at every one of them.
    for rg in [12, 24, 48, 96]:
        assert_equal(_auto_p[SM_COUNT, True](8, rg), 8)

    # A row-biased sliding window halves `base_kpp` (floored at `BN`) over the
    # widest replay span `window + alignment - 1`, so W=1024 stops at
    # `ceildiv(1024 + 127, 256) == 5` (snapped to rung 6 on small grids).
    comptime RL1024 = RelativeLogitsMask[1024]
    var rl1024 = RL1024(NoView(), NoView(), NoView(), NoView())
    assert_equal(_by_cache(rl1024, 0), UInt32(0))
    assert_equal(_by_cache(rl1024, 256), UInt32(1))
    assert_equal(_by_cache(rl1024, 512), UInt32(2))
    assert_equal(_by_cache(rl1024, 513), UInt32(3))
    assert_equal(_by_cache(rl1024, 1024), UInt32(4))
    assert_equal(_by_cache(rl1024, 1151), UInt32(5))
    assert_equal(_by_cache(rl1024, 16384), UInt32(5))
    # End-to-end WS-G bucket + ceiling selection for W=1024 across raw_grid.
    var by_rl1024 = Int(_by_cache(rl1024, 16384))
    assert_equal(_auto_p[SM_COUNT, False](by_rl1024, 2), 6)
    assert_equal(_auto_p[SM_COUNT, False](by_rl1024, 24), 6)
    assert_equal(_auto_p[SM_COUNT, False](by_rl1024, 32), 4)
    assert_equal(_auto_p[SM_COUNT, False](by_rl1024, 48), 3)
    assert_equal(_auto_p[SM_COUNT, False](by_rl1024, 64), 2)
    # `kpp = max(BN, base_kpp // 2)`: d64 floors at BN=256 (doesn't over-split
    # below one tile), and a narrower BN=128 keeps kpp=256 instead of doubling.
    assert_equal(_ws_g_by_cache[64, 32, 256, 128](rl1024, 16384), UInt32(5))
    assert_equal(_ws_g_by_cache[128, 32, 128, 128](rl1024, 16384), UInt32(5))
    # Unbounded biased masks and non-biased masks keep `// (512 * depth // 128)`.
    comptime RL0 = RelativeLogitsMask[0]
    var rl0 = RL0(NoView(), NoView(), NoView(), NoView())
    assert_equal(_by_cache(rl0, 1024), UInt32(2))
    assert_equal(_by_cache(rl0, 4096), UInt32(8))
    assert_equal(_by_cache(SlidingWindowCausalMask[1024](), 16384), UInt32(2))
    assert_equal(_by_cache(CausalMask(), 511), UInt32(0))
    assert_equal(_by_cache(CausalMask(), 4096), UInt32(8))
    assert_equal(_by_cache(CausalMask(), 16384), UInt32(32))

    with DeviceContext() as ctx:
        comptime match MASK:
            case 0:
                execute_combine_test[NullMask, DEPTH](NullMask(), ctx)
            case 1:
                execute_combine_test[CausalMask, DEPTH](CausalMask(), ctx)
            case 2:
                execute_combine_test[ChunkedMask[CHUNK], DEPTH](
                    ChunkedMask[CHUNK](), ctx
                )
            case 3:
                execute_combine_test[SlidingWindowCausalMask[SW_WINDOW], DEPTH](
                    SlidingWindowCausalMask[SW_WINDOW](), ctx
                )
            case _:
                execute_combine_test[
                    SlidingWindowNonCausalMask[SW_WINDOW], DEPTH
                ](SlidingWindowNonCausalMask[SW_WINDOW](), ctx)
