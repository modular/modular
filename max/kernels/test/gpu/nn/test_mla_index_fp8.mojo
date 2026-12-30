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
"""Tests for mla_indexer_ragged_float8_paged."""

from max.gpu.host import DeviceContext, HostBuffer
from kv_cache.paged_sparse_kv_index_remap import (
    PagedKVRemap,
    PagedKVScaleRemap,
)
from kv_cache.types import (
    KVCacheStaticParams,
    KVCollectionT,
    PagedKVCacheCollection,
)
from nn.attention.gpu.mla_index_fp8 import (
    _SCORES_BUDGET_BYTES,
    BlockSplitTopk,
    IndexerTopk,
    mla_indexer_ragged_float8_paged,
)
from nn.attention.gpu.sparse_index_fp8_sm100 import (
    _BM_KEY,
    _INDEX_SWIZZLE,
    KTMATileT,
    SPEC_DECODE_N_TOKENS_ALT,
    fp8_index_score_sm100,
)
from nn.attention.gpu.sparse_index_fp8_sm100_prefill import _FOLD_DTYPE
from nn.attention.mha_operand import (
    KVCacheMHAOperand,
    KVCacheScalesMHAOperand,
)
from nn.attention.mha_mask import MaskName
from nn.index_fp8 import _has_gfx950_accelerator, fp8_index_score_amd
from nn.topk_bitonic import _elems_per_16b
from nn.topk_filtered import FilteredTopk
from std.math import align_up, ceildiv, clamp, log
from std.sys import size_of
from std.random import rand, random_ui64
from layout import (
    Idx,
    TensorLayout,
    TileTensor,
    row_major,
)
from layout.tile_tensor import ImmTileTensor, MutTileTensor
from std.utils.index import IndexList
from std.testing import assert_almost_equal, assert_true
from std.collections import Set
from std.utils.index import Index


def _score_paged_sm100[
    out_dtype: DType,
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    qs_layout: TensorLayout,
    iro_layout: TensorLayout,
    //,
    num_heads: Int,
    depth: Int,
    KCollectionT: KVCollectionT,
](
    output: MutTileTensor[out_dtype, output_layout, _],
    q: ImmTileTensor[.float8_e4m3fn, q_layout, _],
    q_s: ImmTileTensor[.float32, qs_layout, _],
    input_row_offsets: ImmTileTensor[.uint32, iro_layout, _],
    k_collection: KCollectionT,
    batch_size: Int,
    max_seq_len: Int,
    max_num_keys: Int,
    ctx: DeviceContext,
) raises:
    # Mirrors the production op's scorer call: with `k_collection` a parameter
    # its origins are provably disjoint from the mutable `output`, so the
    # scorer call passes exclusivity checking. An inline call in the test body
    # (local collection, MutAnyOrigin) trips a false aliasing error.
    var k_cache = k_collection.get_key_cache(0)
    var k_op = KVCacheMHAOperand(k_cache)
    var ks_op = KVCacheScalesMHAOperand(k_cache)
    var k_tma_tile = rebind[KTMATileT[DType.float8_e4m3fn, _BM_KEY, depth]](
        k_cache.create_paged_tma_tile[_INDEX_SWIZZLE, BN=_BM_KEY, BK=depth](ctx)
    )
    fp8_index_score_sm100[
        DType.float8_e4m3fn,
        type_of(k_op),
        type_of(ks_op),
        num_heads,
        depth,
        _is_cache_length_accurate=False,
        # Load-bearing, not decorative: the alternate N-tile is chosen from this
        # hint, so omitting it scores the DEFAULT tile and the host-reference
        # check below then proves nothing about the tile production runs.
        N_TOKENS_ALT=SPEC_DECODE_N_TOKENS_ALT,
    ](
        output,
        q,
        q_s,
        k_op,
        ks_op,
        k_tma_tile,
        input_row_offsets,
        batch_size,
        max_seq_len,
        max_num_keys,
        False,
        ctx,
    )


def _score_paged_amd[
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    qs_layout: TensorLayout,
    iro_layout: TensorLayout,
    //,
    num_heads: Int,
    depth: Int,
    kpool: Int,
    pool_row_tokens: Int,
    causal: Bool,
    KCollectionT: KVCollectionT,
](
    output: MutTileTensor[.float32, output_layout, _],
    q: ImmTileTensor[.float8_e4m3fn, q_layout, _],
    q_s: ImmTileTensor[.float32, qs_layout, _],
    input_row_offsets: ImmTileTensor[.uint32, iro_layout, _],
    k_collection: KCollectionT,
    batch_size: Int,
    max_seq_len: Int,
    max_num_keys: Int,
    ctx: DeviceContext,
    chunk_begin: Int,
) raises:
    # A function for the same exclusivity reason as `_score_paged_sm100`.
    var k_cache = k_collection.get_key_cache(0)
    var k_op = KVCacheMHAOperand(k_cache)
    var ks_op = KVCacheScalesMHAOperand(k_cache)
    fp8_index_score_amd[
        DType.float8_e4m3fn,
        type_of(k_op),
        type_of(ks_op),
        num_heads,
        depth,
        _is_cache_length_accurate=False,
        causal=causal,
        kpool=kpool,
        pool_row_tokens=pool_row_tokens,
    ](
        output,
        q,
        q_s,
        k_op,
        ks_op,
        input_row_offsets,
        batch_size,
        max_seq_len,
        max_num_keys,
        ctx,
        chunk_begin,
    )


def _host_index_score[
    num_heads: Int, depth: Int
](
    q: TileTensor[DType.float8_e4m3fn, ...],
    q_s: TileTensor[DType.float32, ...],
    token: Int,
    k: TileTensor[DType.float8_e4m3fn, ...],
    k_row: Int,
) -> Float32:
    """Returns `sum_h relu(q[token, h] . k[k_row]) * q_s[token, h]` in f32.

    `q` is `[tokens * num_heads, depth]`, `q_s` is `[tokens * num_heads]` and
    `k` is `[rows, depth]`. Vectorized because the deep-cache score checks
    take billions of multiply-adds.
    """
    comptime width = 16
    var score = Float32(0)
    for h in range(num_heads):
        var q_row = token * num_heads + h
        var dot = SIMD[DType.float32, width](0)
        for d in range(0, depth, width):
            dot += (
                q.load[width=width]((q_row, d)).cast[DType.float32]()
                * k.load[width=width]((k_row, d)).cast[DType.float32]()
            )
        score += max(dot.reduce_add(), 0) * q_s[q_row][0]
    return score


def test_mla_index_fp8_paged_variable_lengths[
    num_heads: Int,
    depth: Int,
    page_size: Int,
    top_k: Int,
    mask_name: StaticString = MaskName.NULL.name,
    strict_complete: Bool = False,
    check_scores: Bool = False,
    check_selection: Bool = False,
    exp_score_tail: Bool = False,
    kpool: Int = 1,
    pool_row_tokens: Int = 1,
    num_layers: Int = 1,
    layer_idx: Int = 0,
    check_remap: Bool = False,
    check_physical_only: Bool = False,
    check_scale_remap: Bool = False,
    Topk: IndexerTopk = BlockSplitTopk[False],
](
    seq_lens: List[Int],
    cache_lens: List[Int],
    ctx: DeviceContext,
    metadata_cache_len: Int = 0,
    scores_budget_bytes: Int = _SCORES_BUDGET_BYTES,
    score_window_rows: Int = 0,
) raises:
    """Test mla_indexer_ragged_float8_paged with variable-length sequences.

    Parameters:
        num_heads: Number of attention heads.
        depth: Head dimension.
        page_size: Page size for paged KV cache.
        top_k: Number of top indices to return.
        mask_name: Mask type name (NULL or CAUSAL).
        strict_complete: When True, additionally assert that every token
            selects its *complete* set of valid keys (exactly `num_keys`
            distinct indices covering `[0, num_keys)`).  Only valid in the
            dense regime where `top_k >= num_keys` for every token, so the
            indexer is expected to return all valid keys (no real sparsity).
            This is the strong invariant that the lenient default check
            (which permits -1 at any position) does NOT enforce; it is what
            catches the topk_gpu out_vals/out_idxs row-stride desync bug,
            where higher query rows collapsed to all -1 (see the regression
            cases in main()).
        check_scores: When True (B200 or gfx950), run the target's tensor-core
            scorer on the paged KV cache and compare every (token, key) logit
            against a host reference computed over the paged layout. A wrong
            paged TMA row mapping (page_size / LUT) reads the wrong K rows, so
            this catches it -- coverage the index-only checks and
            `test_index_fp8` (page_size == 0) never exercise. B200 requires the
            NULL mask. On gfx950 the mask and `kpool` apply, and every column
            past a row's candidates must keep the buffer's fill.
        check_selection: When True (B200 only, NULL mask), additionally grade
            `output_indices` against an exact host top-k over the same f32
            reference. A logit tolerance cannot answer whether the bf16 fold
            still picks the right keys -- that is a ranking decision -- so this
            is the gate for flipping `FP8_INDEX_FOLD_DTYPE`. Read the printed
            `SELGATE` line under both fold settings: the f32 arm is the floor,
            and it is never zero because fp8 inputs tie constantly.
        exp_score_tail: When True, reshape the per-key scale from uniform to an
            exponential tail before scoring. A uniform scale packs the top-k
            into well under 1% of the peak score -- below the fold's own drift
            -- so the selection is undecidable by construction and any
            agreement number it produces is an artifact of the stimulus. Only
            meaningful with `check_selection`.
        kpool: Tokens per pooled cache row. With `kpool > 1` the cache rows are
            pooled keys, so the indexer selects pool ids and each token's
            candidate count is its visible-token count floored by `kpool`.
        pool_row_tokens: Cache rows a pooled key spans. 1 holds one
            `depth`-wide row per pool; `kpool` lays the cache out as
            GLM-5.3-Flash does, one `depth / kpool`-wide row per token with
            each pool's scale replicated on its rows.
        num_layers: Layers the cache's parent tensor holds. The scale pool's
            block stride is `num_layers * page_size`, so at one layer it
            equals `page_size` and the flat scale descriptor degenerates to
            the contiguous case; more than one is what exercises the split.
        layer_idx: Which layer's rows the op addresses.
        check_remap: When True, also write each selection's physical row in
            a second ("MLA") cache whose lookup table differs from the
            indexer's and marks some pages unmapped, and compare it slot by
            slot against a host remap of the logical output.
        check_physical_only: When True (with `check_remap`), run the remap
            again without writing the logical indices, and check that the
            physical rows match the first run's and the logical output is
            untouched.
        check_scale_remap: When True (with `check_remap`), run the NVFP4
            remap, which follows each row of physical rows with the rows in a
            scale pool paged apart from the values (its own page table, page
            count, and a block stride of three layers of pages), and compare
            both halves slot by slot against a host remap of its own logical
            output.
        Topk: The top-k the op runs (`BlockSplitTopk[False]` by default, the
            route that may take the cluster-cooperative kernel).

    Args:
        seq_lens: Length of each sequence (new tokens) per batch item.
        cache_lens: Length of cached tokens per batch item.
        ctx: Device context.
        metadata_cache_len: When nonzero, the `max_cache_length` metadata the
            collection reports, in place of the batch's real maximum. Captured
            decode device graphs bake this at capture time, where it can sit
            far above every row's real length; the op must produce identical
            indices while touching only live score slots. Must be at least
            the real maximum. Incompatible with `check_scores`.
        scores_budget_bytes: Forwarded to the op; a small value scores the
            batch in several row windows.
        score_window_rows: When nonzero, the gfx950 `check_scores` arm scores
            the batch in windows of this many rows, each launch writing rows
            from `chunk_begin` on.
    """
    comptime use_causal_mask = mask_name != MaskName.NULL.name
    var batch_size = len(seq_lens)
    assert (
        len(cache_lens) == batch_size
    ), "cache_lens must have same length as seq_lens"

    # Compute totals and max lengths
    var total_seq_len = 0
    var max_seq_len = 0
    var max_cache_len = 0
    for i in range(batch_size):
        total_seq_len += seq_lens[i]
        max_seq_len = max(max_seq_len, seq_lens[i])
        max_cache_len = max(max_cache_len, cache_lens[i])

    print(
        t"test_mla_index_fp8_paged_variable_lengths with params: num_heads:"
        t" {num_heads} depth: {depth} page_size: {page_size} mask:"
        t" {mask_name} batch_size: {batch_size} total_seq_len:"
        t" {total_seq_len} max_seq_len: {max_seq_len} max_cache_len:"
        t" {max_cache_len} top_k: {top_k}"
    )

    assert (
        metadata_cache_len == 0 or metadata_cache_len >= max_cache_len
    ), "metadata_cache_len must be 0 or >= the batch's real maximum"
    comptime if check_scores:
        assert (
            metadata_cache_len == 0
        ), "check_scores assumes the metadata equals the real maximum"
    comptime if check_selection:
        assert (
            metadata_cache_len == 0
        ), "check_selection assumes the metadata equals the real maximum"
        # The host reference walks keys one per cache row; a pool is a
        # different candidate and the grading below would compare two
        # different index spaces.
        assert kpool == 1, "check_selection does not model kpool > 1"
        assert (
            not use_causal_mask
        ), "check_selection's host reference is NULL-mask only"

    comptime assert pool_row_tokens == 1 or pool_row_tokens == kpool
    comptime kv_params = KVCacheStaticParams(
        num_heads=1,  # MLA uses single head for K
        head_size=depth // pool_row_tokens,
        is_mla=True,
    )

    # Calculate number of pages needed (based on max sequence)
    var total_num_keys_max = max_cache_len + max_seq_len
    var pages_per_seq = ceildiv(total_num_keys_max, page_size)
    var num_blocks = batch_size * pages_per_seq + 10  # Extra blocks

    # Q tensor: [total_seq_len, num_heads, depth]
    var q_size = total_seq_len * num_heads * depth
    var q_ptr = ctx.enqueue_create_host_buffer[.float8_e4m3fn](q_size)
    rand(q_ptr.as_span())
    var q_device = ctx.enqueue_create_buffer[.float8_e4m3fn](q_size)
    ctx.enqueue_copy(q_device, q_ptr)

    # Q scales: [total_seq_len, num_heads]
    var qs_size = total_seq_len * num_heads
    var qs_ptr = ctx.enqueue_create_host_buffer[.float32](qs_size)
    rand(qs_ptr.as_span())
    var qs_device = ctx.enqueue_create_buffer[.float32](qs_size)
    ctx.enqueue_copy(qs_device, qs_ptr)

    # Input row offsets: [batch_size + 1] for ragged indexing (variable lengths)
    var input_row_offsets_ptr = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    input_row_offsets_ptr[0] = UInt32(0)
    for i in range(batch_size):
        input_row_offsets_ptr[i + 1] = input_row_offsets_ptr[i] + UInt32(
            seq_lens[i]
        )
    var input_row_offsets_device = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    ctx.enqueue_copy(input_row_offsets_device, input_row_offsets_ptr)

    # Cache lengths: [batch_size] - variable cached tokens per sequence
    var cache_lengths_ptr = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_ptr[i] = UInt32(cache_lens[i])
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_ptr)

    # K blocks: [num_blocks, 1, num_layers, page_size, num_heads, head_size]
    var k_shape = Index(
        num_blocks,
        1,  # MLA uses single kv
        num_layers,
        page_size,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var k_block_device = ctx.enqueue_create_buffer[.float8_e4m3fn](
        k_shape.flattened_length()
    )
    with k_block_device.map_to_host() as k_block_host:
        rand(k_block_host.as_span())

    # K scale blocks
    comptime head_dim_granularity = 1
    var ks_shape = Index(
        num_blocks,
        1,
        num_layers,
        page_size,
        kv_params.num_heads,
        head_dim_granularity,
    )
    var ks_block_device = ctx.enqueue_create_buffer[.float32](
        ks_shape.flattened_length()
    )
    with ks_block_device.map_to_host() as ks_block_host:
        rand(ks_block_host.as_span())
        comptime if pool_row_tokens > 1:
            # Page size is a multiple of `pool_row_tokens`, so the flat index
            # shares each token row's position within its pool.
            for i in range(ks_shape.flattened_length()):
                ks_block_host[i] = ks_block_host[i - i % pool_row_tokens]

    comptime if exp_score_tail:
        # `rand` gives U[0,1), and a score is (relu-summed heads) x this scale,
        # so the selected top_k sit within top_k/num_keys of the peak -- under
        # 1% on any sparse shape, the same order as the bf16 fold's own drift.
        # A uniform tail therefore cannot separate "the ranking moved" from "the
        # ranking was never decidable"; `spread_min` in the SELGATE line reports
        # which. -log(1-u) stretches the head the way attention scores do.
        with ks_block_device.map_to_host() as ks_tail_host:
            for i in range(ks_shape.flattened_length()):
                var u = Float64(ks_tail_host[i])
                ks_tail_host[i] = Float32(-log(1.0 - min(u, 0.999999)))

    # Page lookup tables
    var paged_lut_shape = Index(batch_size, pages_per_seq)

    var k_lut_device = ctx.enqueue_create_buffer[.uint32](
        paged_lut_shape.flattened_length()
    )

    var paged_lut_set = Set[Int]()
    with k_lut_device.map_to_host() as k_lut_host:
        for bs in range(batch_size):
            for page_idx in range(pages_per_seq):
                var block_idx = Int(random_ui64(0, UInt64(num_blocks - 1)))
                while block_idx in paged_lut_set:
                    block_idx = Int(random_ui64(0, UInt64(num_blocks - 1)))
                paged_lut_set.add(block_idx)
                k_lut_host[bs * pages_per_seq + page_idx] = UInt32(block_idx)

    var cache_lengths_shape = IndexList[1](batch_size)

    comptime Collection = PagedKVCacheCollection[
        DType.float8_e4m3fn,
        kv_params,
        page_size,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
        scale_dtype_=DType.float32,
        quantization_granularity_=128,
    ]
    var k_collection = Collection(
        rebind[Collection.blocks_tt_type](
            TileTensor(
                k_block_device,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(num_layers),
                    Idx[page_size],
                    Idx[kv_params.num_heads],
                    Idx[kv_params.head_size],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths_device, row_major(Int64(batch_size)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(
            k_lut_device,
            row_major(Int64(batch_size), Int64(paged_lut_shape[1])),
        )
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_seq_len),  # max_seq_length (new tokens)
        # max_cache_length (cached tokens), optionally frozen far above the
        # real maximum as a captured decode graph would bake it.
        UInt32(metadata_cache_len if metadata_cache_len > 0 else max_cache_len),
        rebind[Collection.scales_tt_type](
            TileTensor(
                ks_block_device,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(num_layers),
                    Idx[page_size],
                    Idx[kv_params.num_heads],
                    Idx[head_dim_granularity],
                ),
            ).as_unsafe_any_origin()
        ),
    )

    # Dense output: [total_seq_len, top_k]
    var total_output_size = total_seq_len * top_k

    var o_ptr = ctx.enqueue_create_host_buffer[.int32](total_output_size)
    var o_device = ctx.enqueue_create_buffer[.int32](total_output_size)

    var q_tile = TileTensor(
        q_device,
        row_major(total_seq_len, num_heads, depth),
    )

    var qs_tile = TileTensor(
        qs_device,
        row_major(total_seq_len, num_heads),
    )

    var input_row_offsets_tile = TileTensor(
        input_row_offsets_device,
        row_major(
            batch_size + 1,
        ),
    )

    var o_tile = TileTensor(
        o_device,
        row_major(total_seq_len, top_k),
    )

    # The MLA cache's own block-id space: a different page count, a table
    # unrelated to the indexer's, and every third page unmapped.
    var mla_num_pages = num_blocks + 7
    var mla_lut_host = List[UInt32](capacity=batch_size * pages_per_seq)
    for i in range(batch_size * pages_per_seq):
        mla_lut_host.append(
            UInt32(mla_num_pages) if i % 3
            == 2 else UInt32((i * 5 + 3) % mla_num_pages)
        )
    var mla_lut_device = ctx.enqueue_create_buffer[.uint32](
        batch_size * pages_per_seq
    )
    with mla_lut_device.map_to_host() as buf:
        for i in range(batch_size * pages_per_seq):
            buf[i] = mla_lut_host[i]
    var phys_device = ctx.enqueue_create_buffer[.int32](total_output_size)
    phys_device.enqueue_fill(Int32(-2))

    comptime if check_remap:
        comptime assert kpool == 1, "a remap needs token positions"
        mla_indexer_ragged_float8_paged[
            DType.float8_e4m3fn,
            type_of(k_collection),
            num_heads,
            depth,
            top_k,
            mask_name,
            kpool=kpool,
            Topk=Topk,
            write_logical=True,
        ](
            o_tile,
            q_tile,
            qs_tile,
            input_row_offsets_tile,
            k_collection,
            UInt32(layer_idx),
            ctx,
            PagedKVRemap[page_size](
                phys_device.unsafe_ptr(),
                mla_lut_device.unsafe_ptr(),
                pages_per_seq,
                batch_size,
                UInt32(mla_num_pages),
            ),
            scores_budget_bytes,
        )
    else:
        mla_indexer_ragged_float8_paged[
            DType.float8_e4m3fn,
            type_of(k_collection),
            num_heads,
            depth,
            top_k,
            mask_name,
            kpool=kpool,
            Topk=Topk,
        ](
            o_tile,
            q_tile,
            qs_tile,
            input_row_offsets_tile,
            k_collection,
            UInt32(layer_idx),
            ctx,
            scores_budget_bytes,
        )

    ctx.synchronize()
    ctx.enqueue_copy(o_ptr, o_device)
    ctx.synchronize()

    comptime if check_remap:
        var phys_host = ctx.enqueue_create_host_buffer[.int32](
            total_output_size
        )
        ctx.enqueue_copy(phys_host, phys_device)
        ctx.synchronize()
        var tok = 0
        var n_mapped = 0
        for b in range(batch_size):
            for _ in range(seq_lens[b]):
                for k_idx in range(top_k):
                    var i = tok * top_k + k_idx
                    var t = Int(o_ptr[i])
                    var expected = Int32(-1)
                    if t >= 0 and t // page_size < pages_per_seq:
                        var blk = mla_lut_host[
                            b * pages_per_seq + t // page_size
                        ]
                        if Int(blk) < mla_num_pages:
                            expected = Int32(
                                Int(blk) * page_size + t % page_size
                            )
                            n_mapped += 1
                    assert_true(
                        phys_host[i] == expected,
                        String(
                            "remap: token ",
                            tok,
                            " slot ",
                            k_idx,
                            " logical ",
                            t,
                            " physical ",
                            phys_host[i],
                            " expected ",
                            expected,
                        ),
                    )
                tok += 1
        # The table maps two pages in three, so a run that selected anything
        # must have produced mapped rows; zero means the check was vacuous.
        assert_true(
            n_mapped > 0 or total_output_size == 0, "remap check was vacuous"
        )

        comptime if check_physical_only:
            var phys_only_device = ctx.enqueue_create_buffer[.int32](
                total_output_size
            )
            phys_only_device.enqueue_fill(Int32(-2))
            var untouched_device = ctx.enqueue_create_buffer[.int32](
                total_output_size
            )
            untouched_device.enqueue_fill(Int32(-3))
            mla_indexer_ragged_float8_paged[
                DType.float8_e4m3fn,
                type_of(k_collection),
                num_heads,
                depth,
                top_k,
                mask_name,
                kpool=kpool,
                Topk=Topk,
                write_logical=False,
            ](
                TileTensor(untouched_device, row_major(total_seq_len, top_k)),
                q_tile,
                qs_tile,
                input_row_offsets_tile,
                k_collection,
                UInt32(layer_idx),
                ctx,
                PagedKVRemap[page_size](
                    phys_only_device.unsafe_ptr(),
                    mla_lut_device.unsafe_ptr(),
                    pages_per_seq,
                    batch_size,
                    UInt32(mla_num_pages),
                ),
                scores_budget_bytes,
            )
            var phys_only_host = ctx.enqueue_create_host_buffer[.int32](
                total_output_size
            )
            var untouched_host = ctx.enqueue_create_host_buffer[.int32](
                total_output_size
            )
            ctx.enqueue_copy(phys_only_host, phys_only_device)
            ctx.enqueue_copy(untouched_host, untouched_device)
            ctx.synchronize()
            for i in range(total_output_size):
                assert_true(
                    untouched_host[i] == -3,
                    String("physical-only run wrote logical slot ", i),
                )
            _assert_same_selection(
                phys_host,
                phys_only_host,
                total_seq_len,
                top_k,
                "skipping the logical indices",
            )
            _ = phys_only_device
            _ = untouched_device

        comptime if check_scale_remap:
            # The scales' own block-id space: another page count, a table
            # unrelated to both others, every fourth page unmapped, and blocks
            # three layers of pages apart.
            comptime scale_layers = 3
            var scale_num_pages = num_blocks + 11
            var scales_lut_host = List[UInt32](
                capacity=batch_size * pages_per_seq
            )
            for i in range(batch_size * pages_per_seq):
                scales_lut_host.append(
                    UInt32(scale_num_pages) if i % 4
                    == 3 else UInt32((i * 7 + 2) % scale_num_pages)
                )
            var scales_lut_device = ctx.enqueue_create_buffer[.uint32](
                batch_size * pages_per_seq
            )
            with scales_lut_device.map_to_host() as buf:
                for i in range(batch_size * pages_per_seq):
                    buf[i] = scales_lut_host[i]
            var logical2_device = ctx.enqueue_create_buffer[.int32](
                total_output_size
            )
            logical2_device.enqueue_fill(Int32(-3))
            var wide_device = ctx.enqueue_create_buffer[.int32](
                2 * total_output_size
            )
            wide_device.enqueue_fill(Int32(-2))
            mla_indexer_ragged_float8_paged[
                DType.float8_e4m3fn,
                type_of(k_collection),
                num_heads,
                depth,
                top_k,
                mask_name,
                kpool=kpool,
                write_logical=True,
            ](
                TileTensor(logical2_device, row_major(total_seq_len, top_k)),
                q_tile,
                qs_tile,
                input_row_offsets_tile,
                k_collection,
                UInt32(layer_idx),
                ctx,
                PagedKVScaleRemap[page_size, top_k](
                    wide_device.unsafe_ptr(),
                    mla_lut_device.unsafe_ptr(),
                    scales_lut_device.unsafe_ptr(),
                    pages_per_seq,
                    pages_per_seq,
                    batch_size,
                    UInt32(mla_num_pages),
                    UInt32(scale_num_pages),
                    scale_layers * page_size,
                ),
                scores_budget_bytes,
            )
            var wide_host = ctx.enqueue_create_host_buffer[.int32](
                2 * total_output_size
            )
            var logical2_host = ctx.enqueue_create_host_buffer[.int32](
                total_output_size
            )
            ctx.enqueue_copy(wide_host, wide_device)
            ctx.enqueue_copy(logical2_host, logical2_device)
            ctx.synchronize()
            var tok2 = 0
            var n_scaled = 0
            for b in range(batch_size):
                for _ in range(seq_lens[b]):
                    for k_idx in range(top_k):
                        var t = Int(logical2_host[tok2 * top_k + k_idx])
                        var expected_value = Int32(-1)
                        var expected_scale = Int32(-1)
                        if t >= 0 and t // page_size < pages_per_seq:
                            var blk = mla_lut_host[
                                b * pages_per_seq + t // page_size
                            ]
                            if Int(blk) < mla_num_pages:
                                expected_value = Int32(
                                    Int(blk) * page_size + t % page_size
                                )
                            var sblk = scales_lut_host[
                                b * pages_per_seq + t // page_size
                            ]
                            if Int(sblk) < scale_num_pages:
                                expected_scale = Int32(
                                    Int(sblk) * scale_layers * page_size
                                    + t % page_size
                                )
                                n_scaled += 1
                        var base = tok2 * 2 * top_k + k_idx
                        assert_true(
                            wide_host[base] == expected_value
                            and wide_host[base + top_k] == expected_scale,
                            String(
                                "scale remap: token ",
                                tok2,
                                " slot ",
                                k_idx,
                                " logical ",
                                t,
                                " value ",
                                wide_host[base],
                                " expected ",
                                expected_value,
                                " scale ",
                                wide_host[base + top_k],
                                " expected ",
                                expected_scale,
                            ),
                        )
                    tok2 += 1
            assert_true(
                n_scaled > 0 or total_output_size == 0,
                "scale remap check was vacuous",
            )
            _ = scales_lut_device
            _ = logical2_device
            _ = wide_device
        _ = phys_host
    _ = mla_lut_device
    _ = phys_device

    # Build a mapping from global token index to its valid candidate range.
    # With causal mask: num_keys = cache_len + local_seq_idx + 1
    # Without mask (NULL): num_keys = cache_len + seq_len
    # With kpool > 1 a candidate is a pool of `kpool` tokens, and a pool is only
    # selectable once its last member is visible, so the count is floored.
    var token_to_num_keys = List[Int]()
    for batch_idx in range(batch_size):
        var cache_len = cache_lens[batch_idx]
        var seq_len = seq_lens[batch_idx]

        comptime if use_causal_mask:
            for local_seq_idx in range(seq_len):
                var num_keys = (cache_len + local_seq_idx + 1) // kpool
                token_to_num_keys.append(num_keys)
        else:
            var num_keys = (cache_len + seq_len) // kpool
            for _ in range(seq_len):
                token_to_num_keys.append(num_keys)

    # Verify output:
    # - For k_idx < num_keys: index must be valid [0, num_keys)
    # - For k_idx >= num_keys: index must be -1 (invalid/padded)
    var global_token_idx = 0
    for batch_idx in range(batch_size):
        for _ in range(seq_lens[batch_idx]):
            var num_keys = token_to_num_keys[global_token_idx]
            var valid_count = 0
            for k_idx in range(top_k):
                var output_idx = global_token_idx * top_k + k_idx
                var idx_int = Int(o_ptr[output_idx])

                if idx_int >= 0:
                    valid_count += 1

                if k_idx < num_keys:
                    # Valid position: index should be in range or -1 if masked
                    assert_true(
                        idx_int == -1 or (idx_int >= 0 and idx_int < num_keys),
                        "Invalid index "
                        + String(idx_int)
                        + " at k_idx "
                        + String(k_idx)
                        + " for token "
                        + String(global_token_idx)
                        + " with num_keys "
                        + String(num_keys),
                    )
                else:
                    # Beyond valid range: must be -1
                    assert_true(
                        idx_int == -1,
                        "Expected -1 at k_idx "
                        + String(k_idx)
                        + " >= num_keys "
                        + String(num_keys)
                        + " for token "
                        + String(global_token_idx)
                        + ", got "
                        + String(idx_int),
                    )

            comptime if strict_complete:
                # Dense regime (top_k >= num_keys): the indexer must select
                # ALL num_keys valid keys, never drop or collapse any.  The
                # topk_gpu row-stride desync bug corrupted this for higher
                # query rows (valid_count fell below num_keys, reaching 0 for
                # the last prefill tokens), so this exact-count check is the
                # regression guard.  The default (non-strict) check above
                # permits -1 anywhere and would NOT catch that collapse.
                assert_true(
                    valid_count == num_keys,
                    "Incomplete top-k for token "
                    + String(global_token_idx)
                    + ": selected "
                    + String(valid_count)
                    + " valid keys but expected "
                    + String(num_keys)
                    + " (dense causal set). Indicates dropped/collapsed keys"
                    + " (e.g. topk out_vals/out_idxs row-stride desync).",
                )
            global_token_idx += 1

    comptime if check_scores or check_selection:
        # tcgen05-only, so B200 only; on H100 this case still ran the scalar
        # fallback + the index checks above.
        comptime if ctx.target._has_blackwell_tcgen05():
            comptime assert (
                pool_row_tokens == 1
            ), "the SM100 host reference reads depth-wide rows"
            var sc_size = total_seq_len * total_num_keys_max
            var sc_buf = ctx.enqueue_create_buffer[.float32](sc_size)
            sc_buf.enqueue_fill(-Float32.max)
            var sc_tile = TileTensor(
                sc_buf, row_major(total_seq_len, total_num_keys_max)
            )

            _score_paged_sm100[num_heads, depth, type_of(k_collection)](
                sc_tile,
                q_tile.as_imm(),
                qs_tile.as_imm(),
                input_row_offsets_tile.as_imm(),
                k_collection,
                batch_size,
                max_seq_len,
                total_num_keys_max,
                ctx,
            )
            ctx.synchronize()
            var sc_host = ctx.enqueue_create_host_buffer[.float32](sc_size)
            ctx.enqueue_copy(sc_host, sc_buf)
            ctx.synchronize()

            # The bf16 fold rounds each of `num_heads` accumulate steps to an
            # 8-bit mantissa, so the drift against this f32 reference is by
            # design. The loose bound still catches a wrong K row or a dropped
            # relu; whether the top-k picks the same keys is `check_selection`.
            # Read the printed `max_rel`, do not just watch the assert pass.
            comptime score_rtol = (
                1e-2 if _FOLD_DTYPE == DType.float32 else 1e-1
            )
            var max_rel = Float32(0)
            var sel = _SelStats()

            # Host reference over the paged layout: page = key // page_size,
            # offset = key % page_size, block = LUT[batch, page]. A wrong TMA
            # row mapping in the scorer reads different K rows -> mismatch.
            with k_block_device.map_to_host() as k_host:
                with ks_block_device.map_to_host() as ks_host:
                    with k_lut_device.map_to_host() as lut_host:
                        var g = 0
                        for b in range(batch_size):
                            var nk = cache_lens[b] + seq_lens[b]
                            for _ in range(seq_lens[b]):
                                var host_scores = List[Float32](
                                    capacity=nk if check_selection else 0
                                )
                                for key in range(nk):
                                    var page, off = divmod(key, page_size)
                                    var blk = Int(
                                        lut_host[b * pages_per_seq + page]
                                    )
                                    var kbase = (blk * page_size + off) * depth
                                    var kscale = ks_host[blk * page_size + off]
                                    var score = Float32(0)
                                    for h in range(num_heads):
                                        var dot = Float32(0)
                                        for d in range(depth):
                                            var qd = q_ptr[
                                                (g * num_heads + h) * depth + d
                                            ].cast[.float32]()
                                            var kd = k_host[kbase + d].cast[
                                                DType.float32
                                            ]()
                                            dot += qd * kd
                                        score += (
                                            max(dot, Float32(0))
                                            * qs_ptr[g * num_heads + h]
                                        )
                                    var want = score * kscale
                                    comptime if check_selection:
                                        host_scores.append(want)
                                    var got = sc_host[
                                        g * total_num_keys_max + key
                                    ]
                                    assert_almost_equal(
                                        got,
                                        want,
                                        atol=1e-2,
                                        rtol=score_rtol,
                                    )
                                    if abs(want) > 1e-6:
                                        max_rel = max(
                                            max_rel, abs(got - want) / abs(want)
                                        )
                                comptime if check_selection:
                                    _grade_selection_row(
                                        host_scores, o_ptr, g, top_k, sel
                                    )
                                g += 1
            print(
                "    scores vs host f32 reference: fold=",
                _FOLD_DTYPE,
                " max_rel=",
                max_rel,
                sep="",
            )

            # bf16 OUTPUT arm. Not bit-exact against the f32 buffer: the
            # prefill kernel's accumulator width depends on `out_dtype` (4 vs 8
            # chains at nh=64), so the two arms fold in different orders. Held
            # to the same bound the f32 arm meets against the host reference.
            var bf_buf = ctx.enqueue_create_buffer[.bfloat16](sc_size)
            var bf_tile = TileTensor(
                bf_buf, row_major(total_seq_len, total_num_keys_max)
            )
            _score_paged_sm100[num_heads, depth, type_of(k_collection)](
                bf_tile,
                q_tile.as_imm(),
                qs_tile.as_imm(),
                input_row_offsets_tile.as_imm(),
                k_collection,
                batch_size,
                max_seq_len,
                total_num_keys_max,
                ctx,
            )
            ctx.synchronize()
            var bf_host = ctx.enqueue_create_host_buffer[.bfloat16](sc_size)
            ctx.enqueue_copy(bf_host, bf_buf)
            ctx.synchronize()

            # Written slots only. Past a row's key bound neither scorer writes,
            # so the two buffers hold their own untouched fill and comparing
            # them would test `enqueue_fill`, not the kernel.
            var g_bf = 0
            var bf_rel = Float32(0)
            for b in range(batch_size):
                var nk = cache_lens[b] + seq_lens[b]
                for _ in range(seq_lens[b]):
                    for key in range(nk):
                        var idx = g_bf * total_num_keys_max + key
                        var got = bf_host[idx].cast[.float32]()
                        var want = sc_host[idx]
                        assert_almost_equal(
                            got,
                            want,
                            atol=1e-2,
                            rtol=score_rtol,
                            msg=String("bf16 scores, row ", g_bf, " key ", key),
                        )
                        if abs(want) > 1e-6:
                            bf_rel = max(bf_rel, abs(got - want) / abs(want))
                    g_bf += 1
            print("    bf16 out vs f32 out: max_rel=", bf_rel, sep="")
            _ = bf_buf
            _ = sc_buf

            comptime if check_selection:
                sel.report(
                    num_heads,
                    total_seq_len,
                    top_k,
                    exp_score_tail,
                    max_rel,
                )

    comptime if check_scores and _has_gfx950_accelerator():
        comptime assert num_layers == 1, "the host reference reads layer 0"
        comptime fill = -Float32.max
        # Columns past the widest row's candidates: a store that misses the
        # row stride or runs past the key bound lands where the fill must stay.
        var stride = total_num_keys_max // kpool + 3
        var amd_buf = ctx.enqueue_create_buffer[.float32](
            total_seq_len * stride
        )
        amd_buf.enqueue_fill(fill)
        var window = (
            score_window_rows if score_window_rows > 0 else total_seq_len
        )
        for begin in range(0, total_seq_len, window):
            _score_paged_amd[
                num_heads,
                depth,
                kpool,
                pool_row_tokens,
                use_causal_mask,
                type_of(k_collection),
            ](
                TileTensor(
                    amd_buf.unsafe_ptr().unsafe_offset(begin * stride),
                    row_major(min(window, total_seq_len - begin), stride),
                ),
                q_tile.as_imm(),
                qs_tile.as_imm(),
                input_row_offsets_tile.as_imm(),
                k_collection,
                batch_size,
                max_seq_len,
                stride,
                ctx,
                begin,
            )
        var amd_host = ctx.enqueue_create_host_buffer[.float32](
            total_seq_len * stride
        )
        ctx.enqueue_copy(amd_host, amd_buf)
        ctx.synchronize()

        var q_rows = TileTensor(
            q_ptr, row_major(total_seq_len * num_heads, depth)
        )
        var qs_rows = TileTensor(qs_ptr, row_major(total_seq_len * num_heads))
        var amd_rel = Float32(0)
        with k_block_device.map_to_host() as k_host:
            with ks_block_device.map_to_host() as ks_host:
                with k_lut_device.map_to_host() as lut_host:
                    # A pool's rows are adjacent in its page, so its key is
                    # one `depth`-wide row of this view.
                    var k_rows = TileTensor(
                        k_host,
                        row_major(
                            num_blocks * page_size // pool_row_tokens, depth
                        ),
                    )
                    var g = 0
                    for b in range(batch_size):
                        for t in range(seq_lens[b]):
                            var visible = cache_lens[b] + seq_lens[b]
                            comptime if use_causal_mask:
                                visible = cache_lens[b] + t + 1
                            var candidates = visible // kpool
                            for key in range(stride):
                                var got = amd_host[g * stride + key]
                                if key >= candidates:
                                    assert_true(
                                        got == fill,
                                        String(
                                            "gfx950 wrote row ", g, " key ", key
                                        ),
                                    )
                                    continue
                                var page, off = divmod(
                                    key * pool_row_tokens, page_size
                                )
                                var row = (
                                    Int(lut_host[b * pages_per_seq + page])
                                    * page_size
                                    + off
                                )
                                var want = (
                                    _host_index_score[num_heads, depth](
                                        q_rows,
                                        qs_rows,
                                        g,
                                        k_rows,
                                        row // pool_row_tokens,
                                    )
                                    * ks_host[row]
                                )
                                assert_almost_equal(
                                    got,
                                    want,
                                    atol=1e-2,
                                    rtol=1e-3,
                                    msg=String(
                                        "gfx950 scores, row ", g, " key ", key
                                    ),
                                )
                                if abs(want) > 1e-6:
                                    amd_rel = max(
                                        amd_rel, abs(got - want) / abs(want)
                                    )
                            g += 1
        print(
            "    gfx950 scores vs host f32 reference: max_rel=", amd_rel, sep=""
        )
        _ = amd_buf

    print("  Test passed!")

    # Cleanup
    _ = k_block_device
    _ = k_lut_device
    _ = cache_lengths_device
    _ = ks_block_device
    _ = q_device
    _ = qs_device
    _ = input_row_offsets_device
    _ = o_device


struct _SelStats(Copyable, Movable):
    """Accumulated top-k selection quality against an exact host reference."""

    var rows: Int
    var slots: Int
    var below: Int
    var rows_below: Int
    var count_mismatch: Int
    var deficit_sum: Float64
    var deficit_max: Float32
    var gap_max: Float32
    var spread_min: Float32
    var fp_a: Int
    var fp_b: Int

    def __init__(out self):
        self.rows = 0
        self.slots = 0
        self.below = 0
        self.rows_below = 0
        self.count_mismatch = 0
        self.deficit_sum = 0.0
        self.deficit_max = 0.0
        self.gap_max = 0.0
        self.spread_min = Float32.max
        self.fp_a = 0
        self.fp_b = 0

    def report(
        self,
        num_heads: Int,
        total_seq_len: Int,
        top_k: Int,
        exp_score_tail: Bool,
        score_max_rel: Float32,
    ) raises:
        """Print one machine-readable line per cell.

        `score_max_rel` is the fold witness, not a result: a cell whose scores
        are unmoved by `FP8_INDEX_FOLD_DTYPE` (the K-resident scorer does not
        fold) reports ~2e-7 here, and its selection numbers then say nothing
        about the fold. `spread_min` is the stimulus witness: the tighter the
        selected scores sit against the peak, the less any disagreement means.
        """
        print(
            t"SELGATE"
            t" fold={_FOLD_DTYPE} nh={num_heads} rows={total_seq_len} top_k={top_k} exp_tail={exp_score_tail} score_max_rel={score_max_rel} slots={self.slots} below={self.below} rows_below={self.rows_below} count_mismatch={self.count_mismatch} deficit_mean={self.deficit_sum / Float64(max(self.rows, 1))} deficit_max={self.deficit_max} gap_max={self.gap_max} spread_min={self.spread_min} fp={self.fp_a}:{self.fp_b}"
        )
        # A wall, not an expectation: the limit sits two orders of magnitude
        # above what either fold arm forfeits, so it fires only on a broken
        # selection. Drift shows up in the printed numbers, not in this assert.
        assert_true(
            self.deficit_max <= 0.01,
            String(
                "top-k selection forfeited ",
                self.deficit_max,
                " of the ideal score mass on one row (limit 0.01) at fold ",
                _FOLD_DTYPE,
            ),
        )


def _grade_selection_row(
    host_scores: List[Float32],
    selected: HostBuffer[.int32],
    row: Int,
    top_k: Int,
    mut stats: _SelStats,
) raises:
    """Grade one token row's selection against an exact host top-k.

    Set equality is the wrong assertion here: fp8 inputs make exact score ties
    routine, so two selectors disagree on membership while forfeiting nothing.
    The metrics are therefore threshold- and mass-based. `below` counts picks
    STRICTLY under the true k-th score, so a tie at the threshold is not a
    finding; `deficit` is the fraction of ideal score mass the selection gave
    up, which is what actually propagates into attention; `gap` measures how
    far the worst pick fell below the threshold as a fraction of the selected
    range, which catches one bad key that a mass average would dilute away.
    """
    var nk = len(host_scores)
    var eff = min(top_k, nk)

    def _desc(lhs: Float32, rhs: Float32) -> Bool:
        return lhs > rhs

    var ranked = List[Float32](capacity=nk)
    for i in range(nk):
        ranked.append(host_scores[i])
    sort(ranked, _desc)

    var s_top = ranked[0]
    var thresh = ranked[eff - 1]
    var mass_ideal = Float64(0)
    for i in range(eff):
        mass_ideal += Float64(ranked[i])

    var picked = Set[Int]()
    for k in range(top_k):
        var v = Int(selected[row * top_k + k])
        if v >= 0:
            picked.add(v)

    var mass_got = Float64(0)
    var below = 0
    var min_taken = thresh
    for idx in picked:
        var s = host_scores[idx]
        mass_got += Float64(s)
        min_taken = min(min_taken, s)
        if s < thresh:
            below += 1
        # Order-independent fingerprint: unchanged by tie ORDER, changed by any
        # change to the selected SET. Two fold arms reporting the same value
        # picked the same keys everywhere.
        stats.fp_a += idx + 1
        stats.fp_b += (idx + 1) * (idx + 1)

    stats.rows += 1
    stats.slots += eff
    stats.below += below
    if below > 0:
        stats.rows_below += 1
    if len(picked) != eff:
        stats.count_mismatch += 1

    var deficit = Float32(
        (mass_ideal - mass_got) / max(mass_ideal, Float64(1e-12))
    )
    stats.deficit_sum += Float64(deficit)
    stats.deficit_max = max(stats.deficit_max, deficit)

    var sel_range = max(s_top - thresh, Float32(1e-12))
    stats.gap_max = max(stats.gap_max, (thresh - min_taken) / sel_range)
    stats.spread_min = min(
        stats.spread_min, (s_top - thresh) / max(s_top, Float32(1e-12))
    )


def _assert_same_selection(
    expected: HostBuffer[.int32],
    actual: HostBuffer[.int32],
    total_seq_len: Int,
    top_k: Int,
    changed_by: StaticString,
) raises:
    """Assert two runs of the op selected the same keys for every token.

    Compares the count of valid (non -1) slots and the SET of selected indices.
    Order is deliberately not compared: tie order among equal scores is a
    per-kernel implementation detail (the bitonic sort and the histogram-select
    rank ties differently) and fp8 inputs make exact score ties routine.

    Args:
        expected: Output of the reference run, `[total_seq_len, top_k]` int32.
        actual: Output of the run under test, same shape.
        total_seq_len: Number of token rows.
        top_k: Row stride of both buffers.
        changed_by: What differed between the runs, for the failure message.
    """
    for token in range(total_seq_len):
        var ref_set = Set[Int]()
        var other_set = Set[Int]()
        var ref_valid = 0
        var other_valid = 0
        for k in range(top_k):
            var e = Int(expected[token * top_k + k])
            var a = Int(actual[token * top_k + k])
            if e >= 0:
                ref_valid += 1
                ref_set.add(e)
            if a >= 0:
                other_valid += 1
                other_set.add(a)
        assert_true(
            ref_valid == other_valid,
            String(
                changed_by,
                " changed the valid-slot count at token ",
                token,
                ": ref=",
                ref_valid,
                " other=",
                other_valid,
            ),
        )
        for idx in ref_set:
            assert_true(
                idx in other_set,
                String(
                    changed_by,
                    " changed the selection at token ",
                    token,
                    ": ref selected ",
                    idx,
                    ", the other run did not",
                ),
            )
        for idx in other_set:
            assert_true(
                idx in ref_set,
                String(
                    changed_by,
                    " changed the selection at token ",
                    token,
                    ": the other run selected ",
                    idx,
                    ", ref did not",
                ),
            )


def test_mla_index_frozen_metadata_equivalence[
    num_heads: Int,
    depth: Int,
    page_size: Int,
    top_k: Int,
    mask_name: StaticString,
](
    seq_lens: List[Int],
    cache_lens: List[Int],
    frozen_cache_len: Int,
    ctx: DeviceContext,
) raises:
    """The metadata bound must not change which indices are selected.

    This is the central invariant of the bounded-top-k / no-fill / streaming-
    scorer stack: the `max_cache_length` metadata (which a captured decode
    graph bakes at its capture-time upper bound) may only affect cost, never
    results. Chosen shapes make the two runs take different dispatch routes
    (K-resident scorer + one top-k variant at the runtime-length bound; the
    K-streaming scorer + another top-k variant at the frozen bound), so
    equality also cross-checks the routes' numerics against each other —
    include rows with more valid keys than `top_k` (real sparsity) so a score
    divergence near the selection boundary would change the set.

    Compared per token: the count of valid (non -1) slots, and the SET of
    selected indices. Order is not compared: tie order among equal scores is
    a per-kernel implementation detail (the bitonic sort and the
    histogram-select rank ties differently), and fp8 inputs make exact score
    ties routine.
    """
    var batch_size = len(seq_lens)
    assert len(cache_lens) == batch_size

    var total_seq_len = 0
    var max_seq_len = 0
    var max_cache_len = 0
    for i in range(batch_size):
        total_seq_len += seq_lens[i]
        max_seq_len = max(max_seq_len, seq_lens[i])
        max_cache_len = max(max_cache_len, cache_lens[i])
    assert frozen_cache_len >= max_cache_len

    print(
        t"test_mla_index_frozen_metadata_equivalence with params: num_heads:"
        t" {num_heads} mask: {mask_name} batch_size:"
        t" {batch_size} max_cache_len: {max_cache_len} frozen_cache_len:"
        t" {frozen_cache_len} top_k: {top_k}"
    )

    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=depth, is_mla=True
    )
    comptime num_layers = 1

    # One shared LUT, wide enough for the frozen metadata; the reference run only
    # dereferences the real-page prefix. Tail slots point at block 0.
    var real_pages_per_seq = ceildiv(max_cache_len + max_seq_len, page_size)
    var lut_pages_per_seq = (
        frozen_cache_len + max_seq_len + page_size - 1
    ) // page_size
    var num_blocks = batch_size * real_pages_per_seq + 1

    var q_size = total_seq_len * num_heads * depth
    var q_device = ctx.enqueue_create_buffer[.float8_e4m3fn](q_size)
    with q_device.map_to_host() as q_host:
        rand(q_host.as_span())

    var qs_size = total_seq_len * num_heads
    var qs_device = ctx.enqueue_create_buffer[.float32](qs_size)
    with qs_device.map_to_host() as qs_host:
        rand(qs_host.as_span())

    var input_row_offsets_device = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    with input_row_offsets_device.map_to_host() as iro_host:
        iro_host[0] = UInt32(0)
        for i in range(batch_size):
            iro_host[i + 1] = iro_host[i] + UInt32(seq_lens[i])

    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    with cache_lengths_device.map_to_host() as cl_host:
        for i in range(batch_size):
            cl_host[i] = UInt32(cache_lens[i])

    var k_shape = Index(
        num_blocks,
        1,
        num_layers,
        page_size,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var k_block_device = ctx.enqueue_create_buffer[.float8_e4m3fn](
        k_shape.flattened_length()
    )
    with k_block_device.map_to_host() as k_block_host:
        rand(k_block_host.as_span())

    comptime head_dim_granularity = 1
    var ks_shape = Index(
        num_blocks,
        1,
        num_layers,
        page_size,
        kv_params.num_heads,
        head_dim_granularity,
    )
    var ks_block_device = ctx.enqueue_create_buffer[.float32](
        ks_shape.flattened_length()
    )
    with ks_block_device.map_to_host() as ks_block_host:
        rand(ks_block_host.as_span())

    var paged_lut_shape = Index(batch_size, lut_pages_per_seq)
    var k_lut_device = ctx.enqueue_create_buffer[.uint32](
        paged_lut_shape.flattened_length()
    )
    with k_lut_device.map_to_host() as k_lut_host:
        for bs in range(batch_size):
            for page_idx in range(lut_pages_per_seq):
                var block_idx = 0
                if page_idx < real_pages_per_seq:
                    block_idx = 1 + bs * real_pages_per_seq + page_idx
                k_lut_host[bs * lut_pages_per_seq + page_idx] = UInt32(
                    block_idx
                )

    var cache_lengths_shape = IndexList[1](batch_size)

    var total_output_size = total_seq_len * top_k
    var o_ref_device = ctx.enqueue_create_buffer[.int32](total_output_size)
    var o_frozen_device = ctx.enqueue_create_buffer[.int32](total_output_size)

    var q_tile = TileTensor(
        q_device, row_major(total_seq_len, num_heads, depth)
    )
    var qs_tile = TileTensor(qs_device, row_major(total_seq_len, num_heads))
    var input_row_offsets_tile = TileTensor(
        input_row_offsets_device, row_major(batch_size + 1)
    )

    for run in range(2):
        var metadata_cache = max_cache_len if run == 0 else frozen_cache_len
        comptime Collection = PagedKVCacheCollection[
            DType.float8_e4m3fn,
            kv_params,
            page_size,
            MutAnyOrigin,
            ImmAnyOrigin,
            ImmAnyOrigin,
            MutAnyOrigin,
            scale_dtype_=DType.float32,
            quantization_granularity_=128,
        ]
        var k_collection = Collection(
            rebind[Collection.blocks_tt_type](
                TileTensor(
                    k_block_device,
                    row_major(
                        Int64(num_blocks),
                        Idx[1],
                        Int64(num_layers),
                        Idx[page_size],
                        Idx[kv_params.num_heads],
                        Idx[kv_params.head_size],
                    ),
                ).as_unsafe_any_origin()
            ),
            TileTensor(cache_lengths_device, row_major(Int64(batch_size)))
            .as_imm()
            .as_unsafe_any_origin(),
            TileTensor(
                k_lut_device,
                row_major(Int64(batch_size), Int64(paged_lut_shape[1])),
            )
            .as_imm()
            .as_unsafe_any_origin(),
            UInt32(max_seq_len),
            UInt32(metadata_cache),
            rebind[Collection.scales_tt_type](
                TileTensor(
                    ks_block_device,
                    row_major(
                        Int64(num_blocks),
                        Idx[1],
                        Int64(num_layers),
                        Idx[page_size],
                        Idx[kv_params.num_heads],
                        Idx[head_dim_granularity],
                    ),
                ).as_unsafe_any_origin()
            ),
        )
        var o_tile = TileTensor(
            o_ref_device if run == 0 else o_frozen_device,
            row_major(total_seq_len, top_k),
        )
        mla_indexer_ragged_float8_paged[
            DType.float8_e4m3fn,
            type_of(k_collection),
            num_heads,
            depth,
            top_k,
            mask_name,
        ](
            o_tile,
            q_tile,
            qs_tile,
            input_row_offsets_tile,
            k_collection,
            UInt32(0),
            ctx,
        )
        ctx.synchronize()

    var o_ref_host = ctx.enqueue_create_host_buffer[.int32](total_output_size)
    var o_frozen_host = ctx.enqueue_create_host_buffer[.int32](
        total_output_size
    )
    ctx.enqueue_copy(o_ref_host, o_ref_device)
    ctx.enqueue_copy(o_frozen_host, o_frozen_device)
    ctx.synchronize()

    _assert_same_selection(
        o_ref_host, o_frozen_host, total_seq_len, top_k, "metadata"
    )

    print("  Test passed!")

    _ = q_device
    _ = qs_device
    _ = input_row_offsets_device
    _ = cache_lengths_device
    _ = k_block_device
    _ = ks_block_device
    _ = k_lut_device
    _ = o_ref_device
    _ = o_frozen_device


def test_mla_index_chunked_equivalence[
    num_heads: Int,
    depth: Int,
    page_size: Int,
    top_k: Int,
    mask_name: StaticString,
    scores_dtype: DType = DType.float32,
    kpool: Int = 1,
](
    seq_lens: List[Int],
    cache_lens: List[Int],
    ctx: DeviceContext,
    budget_bytes: Int,
) raises:
    """Chunking the score matrix must not change which indices are selected.

    The op materializes `total_seq_len x max_num_keys` scores, which is what
    caps `--max-batch-input-tokens`; past a byte budget it scores one row window
    at a time into a single reused buffer. That is a cost change only, so the
    unchunked run IS the oracle here: same inputs, same dispatch route (routing
    reads `max_seq_len`, which the window deliberately does not touch), and every
    row keeps the scores and live-key bound it had.

    Compared per token: the count of valid (non -1) slots and the SET of selected
    indices. On gfx950 the ordered top-k indices are compared too.

    The chunk count is ASSERTED, not assumed. `budget_bytes` interacts with
    `max_num_keys`, so a budget that happens to admit every row would leave this
    test passing while exercising nothing -- the failure mode a chunking test is
    least able to notice.
    """
    # Only the SM100 and gfx950 scorers take a row window, so a scalar
    # fallback runs as one chunk however small the budget is, and every
    # assertion below then compares an unchunked run against itself. `page_size`
    # is the clause that is easy to get wrong -- 64 is a legal paged size the
    # rest of this file uses everywhere, and it fails `% _BM_KEY`. Mirrors
    # `use_sm100_scorer` and `use_amd_scorer` in `mla_index_fp8.mojo`.
    comptime assert (
        depth == 128
        and num_heads in (64, 32, 8, 4)
        and (page_size == 0 or page_size % _BM_KEY == 0)
    ) or (
        _has_gfx950_accelerator()
        and num_heads % 32 == 0
        and depth % 64 == 0
        and page_size % kpool == 0
    ), (
        "this shape routes to the scalar scorer, which"
        " takes no row window, so the comparison would be vacuous"
    )

    var batch_size = len(seq_lens)
    assert len(cache_lens) == batch_size

    var total_seq_len = 0
    var max_seq_len = 0
    var max_cache_len = 0
    for i in range(batch_size):
        total_seq_len += seq_lens[i]
        max_seq_len = max(max_seq_len, seq_lens[i])
        max_cache_len = max(max_cache_len, cache_lens[i])

    # Mirrors the launcher's own sizing, so the assert below sees what it sees.
    # The row stride follows the score dtype, so a budget that chunks at f32
    # may admit every row at bf16; that is what the `num_chunks >= 2` assert
    # below catches.
    var max_num_keys = align_up(
        (max_cache_len + max_seq_len) // kpool,
        _elems_per_16b[scores_dtype](),
    )
    var rows_per_chunk = clamp(
        budget_bytes // (max_num_keys * size_of[scores_dtype]()),
        1,
        total_seq_len,
    )
    var num_chunks = ceildiv(total_seq_len, rows_per_chunk)

    print(
        t"test_mla_index_chunked_equivalence with params: num_heads:"
        t" {num_heads} mask: {mask_name} batch_size:"
        t" {batch_size} total_seq_len: {total_seq_len} max_seq_len:"
        t" {max_seq_len} max_cache_len: {max_cache_len} top_k:"
        t" {top_k} scores_dtype: {scores_dtype} rows_per_chunk:"
        t" {rows_per_chunk} chunks: {num_chunks}"
    )

    assert_true(
        num_chunks >= 2,
        String(
            "budget_bytes ",
            budget_bytes,
            " admits all ",
            total_seq_len,
            " rows at max_num_keys ",
            max_num_keys,
            ": this case would compare an unchunked run against itself",
        ),
    )

    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=depth, is_mla=True
    )
    comptime num_layers = 1

    var pages_per_seq = ceildiv(max_cache_len + max_seq_len, page_size)
    var num_blocks = batch_size * pages_per_seq + 1

    var q_size = total_seq_len * num_heads * depth
    var q_device = ctx.enqueue_create_buffer[.float8_e4m3fn](q_size)
    with q_device.map_to_host() as q_host:
        rand(q_host.as_span())

    var qs_size = total_seq_len * num_heads
    var qs_device = ctx.enqueue_create_buffer[.float32](qs_size)
    with qs_device.map_to_host() as qs_host:
        rand(qs_host.as_span())

    var input_row_offsets_device = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    with input_row_offsets_device.map_to_host() as iro_host:
        iro_host[0] = UInt32(0)
        for i in range(batch_size):
            iro_host[i + 1] = iro_host[i] + UInt32(seq_lens[i])

    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    with cache_lengths_device.map_to_host() as cl_host:
        for i in range(batch_size):
            cl_host[i] = UInt32(cache_lens[i])

    var k_shape = Index(
        num_blocks,
        1,
        num_layers,
        page_size,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var k_block_device = ctx.enqueue_create_buffer[.float8_e4m3fn](
        k_shape.flattened_length()
    )
    with k_block_device.map_to_host() as k_block_host:
        rand(k_block_host.as_span())

    comptime head_dim_granularity = 1
    var ks_shape = Index(
        num_blocks,
        1,
        num_layers,
        page_size,
        kv_params.num_heads,
        head_dim_granularity,
    )
    var ks_block_device = ctx.enqueue_create_buffer[.float32](
        ks_shape.flattened_length()
    )
    with ks_block_device.map_to_host() as ks_block_host:
        rand(ks_block_host.as_span())

    var paged_lut_shape = Index(batch_size, pages_per_seq)
    var k_lut_device = ctx.enqueue_create_buffer[.uint32](
        paged_lut_shape.flattened_length()
    )
    with k_lut_device.map_to_host() as k_lut_host:
        for bs in range(batch_size):
            for page_idx in range(pages_per_seq):
                k_lut_host[bs * pages_per_seq + page_idx] = UInt32(
                    1 + bs * pages_per_seq + page_idx
                )

    var cache_lengths_shape = IndexList[1](batch_size)

    var total_output_size = total_seq_len * top_k
    var o_ref_device = ctx.enqueue_create_buffer[.int32](total_output_size)
    var o_chunked_device = ctx.enqueue_create_buffer[.int32](total_output_size)

    var q_tile = TileTensor(
        q_device, row_major(total_seq_len, num_heads, depth)
    )
    var qs_tile = TileTensor(qs_device, row_major(total_seq_len, num_heads))
    var input_row_offsets_tile = TileTensor(
        input_row_offsets_device, row_major(batch_size + 1)
    )

    comptime Collection = PagedKVCacheCollection[
        DType.float8_e4m3fn,
        kv_params,
        page_size,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
        scale_dtype_=DType.float32,
        quantization_granularity_=128,
    ]

    var k_collection = Collection(
        rebind[Collection.blocks_tt_type](
            TileTensor(
                k_block_device,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(num_layers),
                    Idx[page_size],
                    Idx[kv_params.num_heads],
                    Idx[kv_params.head_size],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths_device, row_major(Int64(batch_size)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(
            k_lut_device,
            row_major(Int64(batch_size), Int64(paged_lut_shape[1])),
        )
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_seq_len),
        UInt32(max_cache_len),
        rebind[Collection.scales_tt_type](
            TileTensor(
                ks_block_device,
                row_major(
                    Int64(num_blocks),
                    Idx[1],
                    Int64(num_layers),
                    Idx[page_size],
                    Idx[kv_params.num_heads],
                    Idx[head_dim_granularity],
                ),
            ).as_unsafe_any_origin()
        ),
    )

    var o_ref_tile = TileTensor(o_ref_device, row_major(total_seq_len, top_k))
    mla_indexer_ragged_float8_paged[
        DType.float8_e4m3fn,
        type_of(k_collection),
        num_heads,
        depth,
        top_k,
        mask_name,
        scores_dtype,
        kpool=kpool,
    ](
        o_ref_tile,
        q_tile,
        qs_tile,
        input_row_offsets_tile,
        k_collection,
        UInt32(0),
        ctx,
    )
    ctx.synchronize()

    var o_chunked_tile = TileTensor(
        o_chunked_device, row_major(total_seq_len, top_k)
    )
    mla_indexer_ragged_float8_paged[
        DType.float8_e4m3fn,
        type_of(k_collection),
        num_heads,
        depth,
        top_k,
        mask_name,
        scores_dtype,
        kpool=kpool,
    ](
        o_chunked_tile,
        q_tile,
        qs_tile,
        input_row_offsets_tile,
        k_collection,
        UInt32(0),
        ctx,
        budget_bytes,
    )
    ctx.synchronize()

    var o_ref_host = ctx.enqueue_create_host_buffer[.int32](total_output_size)
    var o_chunked_host = ctx.enqueue_create_host_buffer[.int32](
        total_output_size
    )
    ctx.enqueue_copy(o_ref_host, o_ref_device)
    ctx.enqueue_copy(o_chunked_host, o_chunked_device)
    ctx.synchronize()

    _assert_same_selection(
        o_ref_host, o_chunked_host, total_seq_len, top_k, "chunking"
    )
    comptime if _has_gfx950_accelerator():
        for i in range(total_output_size):
            assert_true(
                o_ref_host[i] == o_chunked_host[i],
                String("chunking changed top-k index at offset ", i),
            )

    print("  Test passed!")

    _ = q_device
    _ = qs_device
    _ = input_row_offsets_device
    _ = cache_lengths_device
    _ = k_block_device
    _ = ks_block_device
    _ = k_lut_device
    _ = o_ref_device
    _ = o_chunked_device


def main() raises:
    with DeviceContext() as ctx:
        print("Testing mla_indexer_ragged_float8_paged...")

        # ===== Tests with NULL mask (no causal masking) =====
        print("\n--- NULL mask tests ---")

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=16,
            mask_name=MaskName.NULL.name,
        ](
            seq_lens=[16, 32, 8, 64],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
        )

        # Fused physical-row remap: the top-k writes each selection's row in a
        # second cache's block-id space. Rows shorter than `top_k` exercise the
        # `-1` tails, the deep caches span several pages, and the 64-head
        # cases take the SM100 scorer while the 128-head one takes the scalar
        # fallback; the remap lives in the top-k either way.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=16,
            mask_name=MaskName.NULL.name,
            check_remap=True,
        ](
            seq_lens=[16, 32, 8, 64],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
        )
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=128,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[300, 64, 500, 50],
            ctx=ctx,
        )
        # Several score row windows, so the remap's output is advanced past
        # row 0 for every window but the first.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=128,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
            check_physical_only=True,
        ](
            seq_lens=[40, 33, 24, 17],
            cache_lens=[128, 192, 256, 320],
            ctx=ctx,
            scores_budget_bytes=23040,
        )
        # NVFP4 MLA cache: each row of physical rows is followed by the rows
        # in the separately paged scale pool. Several row windows again, so the
        # wide output is advanced a whole row per slot offset.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=128,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
            check_scale_remap=True,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[300, 64, 500, 50],
            ctx=ctx,
        )
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=128,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
            check_scale_remap=True,
        ](
            seq_lens=[40, 33, 24, 17],
            cache_lens=[128, 192, 256, 320],
            ctx=ctx,
            scores_budget_bytes=23040,
        )

        # Hy4's prefill on a cached history: 32 heads, top-k 2048 and rows
        # past 2048 keys, so the top-k is the radix select. The budget splits
        # the rows into a window of 200, which fills a B200 and takes the
        # occupancy arm, and a tail of 120, which takes the prefetch arm. No
        # second run to compare against: at bf16 scores the threshold ties
        # often, and this top-k picks among tied columns in a different order
        # from one launch to the next.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
        ](
            seq_lens=[320],
            cache_lens=[6000],
            ctx=ctx,
            scores_budget_bytes=200 * 6320 * 2,
        )
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[160],
            cache_lens=[3000],
            ctx=ctx,
        )
        # The same prefill on a 32K history with the filtered top-k Hy4's op
        # runs: 320 rows in one window fill a B200 and each holds more than
        # four times top-k keys, so they take the filtered launches and write
        # physical rows through the remap. A filtered row's set is
        # deterministic, so the physical-only rerun must select the same keys;
        # at random scores no row's bound fails (its margin is five standard
        # deviations), so no row takes the full select's tie order.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
            check_physical_only=True,
            Topk=FilteredTopk,
        ](
            seq_lens=[320],
            cache_lens=[32768],
            ctx=ctx,
        )

        # Test with very short sequences (edge case: some num_keys < top_k)
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=64,
            page_size=32,
            top_k=32,
            mask_name=MaskName.NULL.name,
        ](
            seq_lens=[4, 8, 2],
            cache_lens=[4, 8, 2],
            ctx=ctx,
        )

        # ===== GLM indexer geometry (num_heads=64, depth=128): routes through
        # the SM100 tensor-core scorer (fp8_index_score_sm100) =====
        print("\n--- SM100 tensor-core scorer (num_heads=64, depth=128) ---")

        # Dense NULL + strict_complete: the full valid set must be selected, so
        # this asserts the tensor-core scores rank correctly vs the scalar ref.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=256,
            mask_name=MaskName.NULL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 4, 2, 1],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
        )

        # CAUSAL MTP decode: SM100 scorer + the separate causal mask launch.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[128, 64, 200, 50],
            ctx=ctx,
        )

        # strict_complete guard on the grid.z-split + causal path: max_seq_len=6
        # keeps out of the prefill gate (ceildiv(6, 2) = 3 < 16) and base_ctas=8
        # < sm_count forces num_slices=2 (split kernel), while top_k=256 covers
        # every token's causal key set (max 204) so the full set must be
        # selected. strict_complete on split otherwise only runs under NULL, and
        # on causal only via the prefill kernel.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=256,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[128, 64, 200, 50],
            ctx=ctx,
        )

        # page_size == BM_key exactly (one K tile per page): must stay on the
        # SM100 tensor-core path.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=256,
            mask_name=MaskName.NULL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 4, 2, 1],
            cache_lens=[192, 128, 200, 96],
            ctx=ctx,
        )

        # Paged score check (B200 only): the SM100 scorer's TMA row mapping is
        # compared logit-by-logit against a host reference, for both a
        # single-tile page (128 == BM_key) and a multi-tile page (256).  Both
        # carry caches deep enough to span several pages, so a wrong
        # `key // page_size` -> LUT step cannot pass.  On H100 these run the
        # scalar fallback + index checks only.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[4, 2],
            cache_lens=[300, 160],
            ctx=ctx,
        )

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=256,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[3, 2],
            cache_lens=[600, 300],
            ctx=ctx,
        )

        # The cases above stay under nh=64's prefill gate (16 token blocks), so
        # this is the one that holds the prefill kernel's bf16 output to the
        # f32 one rounded: max_seq_len 40 is 20 two-token blocks, and the
        # 9-token entry ends on a partial block.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[40, 9],
            cache_lens=[300, 160],
            ctx=ctx,
        )

        # page_size=32 (not a multiple of BM_key): the dispatch guard must
        # fall back to the scalar kernel, which must still rank correctly.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=32,
            top_k=256,
            mask_name=MaskName.NULL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 4, 2, 1],
            cache_lens=[64, 96, 32, 128],
            ctx=ctx,
        )

        # ===== TP-head-sharded indexer geometry (num_heads=8, depth=128):
        # SM100 scorer with N_TOKENS = 16 tokens per tile. Sharded head
        # counts (< 16) exist only on the tensor-core path — the scalar
        # fallback's [16, 8] copier thread layout silently stages nothing
        # below 16 heads — so these are compile-gated to Blackwell. =====
        comptime if ctx.target._has_blackwell_tcgen05():
            print("\n--- SM100 tensor-core scorer (num_heads=8, depth=128) ---")

            # Dense NULL + strict_complete across the 16-token tile boundary
            # (seq_len 17 -> two tiles with a 1-token partial; 16 -> one).
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=8,
                depth=128,
                page_size=128,
                top_k=256,
                mask_name=MaskName.NULL.name,
                strict_complete=True,
            ](
                seq_lens=[17, 16, 6, 1],
                cache_lens=[64, 128, 32, 96],
                ctx=ctx,
            )

            # CAUSAL MTP decode at the sharded-head count.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=8,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[6, 1, 4, 1],
                cache_lens=[128, 64, 200, 50],
                ctx=ctx,
            )

            # Paged score check: logit-by-logit vs the host reference,
            # exercising both Q buffers (seq_len 18 -> 2 tiles) at N_TOKENS=16.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=8,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.NULL.name,
                check_scores=True,
            ](
                seq_lens=[18, 2],
                cache_lens=[300, 160],
                ctx=ctx,
            )

        # ===== GLM 5.x replicated indexer geometry (num_heads=32,
        # depth=128): SM100 scorer with N_TOKENS = 4 tokens per tile =====
        print("\n--- SM100 tensor-core scorer (num_heads=32, depth=128) ---")

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=256,
            mask_name=MaskName.NULL.name,
            strict_complete=True,
        ](
            seq_lens=[5, 4, 2, 1],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
        )

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[128, 64, 200, 50],
            ctx=ctx,
        )

        # Score check across the 4-token tile boundary (5 -> 2 tiles).
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[5, 2],
            cache_lens=[300, 160],
            ctx=ctx,
        )

        # ===== Key-split route: few token blocks over a deep cache, so
        # `_KEYSPLIT_MAX_TOKEN_TILES`/`_KEYSPLIT_MIN_KEY_TILES` send these to the
        # K-streaming kernel with grid.z splitting the key range. This is the
        # decode/MTP geometry, and it is the ONLY value-level coverage of a
        # split key window -- the two long-prefill cases below check top-k
        # indices only. Each case targets a different window shape; the counts
        # assume B200 (sm_count=148) and `_ctas_per_sm() == 2`. =====

        # 94 key tiles over 74 parts: ~1 tile per CTA, so the load warp runs its
        # prologue only and never reaches the k_empty refill loop.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 12000],
            ctx=ctx,
        )

        # Same split, ragged cache: entry 1 has only 2 key tiles against 74
        # parts, so its trailing parts get empty windows and must take the
        # `n_tiles_local <= 0` bail while entry 0 runs a full window alongside.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 200],
            ctx=ctx,
        )

        # Ragged, and TILE-ALIGNED on purpose. `_MIN_TILES_PER_PART` narrows the
        # launcher's 74 parts per entry: entry 0 (94 tiles) to 24, entry 1 (1
        # tile) to 1, so 73 of its 74 grid.z CTAs must take the new
        # `block_idx.z >= p_eff` bail. Both entries have `cache_len + seq_len` an
        # exact multiple of BM_key (12032 = 94*128, 128 = 1*128), so a window
        # that drops or double-counts a tile moves 128 whole key columns instead
        # of hiding in a partial tail that the score tolerance would absorb.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12026, 124],
            ctx=ctx,
        )

        # 260 key tiles over 37 parts: ~7 tiles per CTA, which is past the
        # `_k_ring_stages` prologue, so the refill loop issues K TMAs at a
        # NON-ZERO tile offset. Windowing the load warp's two loops
        # inconsistently with the MMA/consumer trip counts hangs rather than
        # returning wrong values, so this case is the deadlock net.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_scores=True,
        ](
            seq_lens=[6, 4, 6, 2],
            cache_lens=[33200, 33200, 33200, 33200],
            ctx=ctx,
        )

        # ===== Top-k SELECTION gate: a 0.5-0.8% score drift is a RANKING
        # decision, which `check_scores`' tolerance cannot judge. These grade
        # `output_indices` against an exact host top-k. Each shape appears at
        # both stimuli because a uniform key scale packs the selected scores
        # inside the fold's own drift; `spread_min` reports how much room the
        # stimulus left, and `score_max_rel` whether the fold reached this
        # route at all. =====
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_selection=True,
        ](
            seq_lens=[32, 32],
            cache_lens=[2048, 2048],
            ctx=ctx,
        )

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_selection=True,
            exp_score_tail=True,
        ](
            seq_lens=[32, 32],
            cache_lens=[2048, 2048],
            ctx=ctx,
        )

        # Same gate on the decode geometry (few tokens, deep cache). nh=32 is
        # unified onto the folded kernel (`UNIFY` in `fp8_index_score_sm100`),
        # so both shapes fold; what differs is the key split, and with it the
        # accumulation order the fold rounds.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_selection=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 12000],
            ctx=ctx,
        )

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=64,
            mask_name=MaskName.NULL.name,
            check_selection=True,
            exp_score_tail=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 12000],
            ctx=ctx,
        )

        # The shipped `top_k`. The `top_k=64` cases above are more sensitive
        # (threshold far out in the tail) but are not what production runs.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.NULL.name,
            check_selection=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 12000],
            ctx=ctx,
        )

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.NULL.name,
            check_selection=True,
            exp_score_tail=True,
        ](
            seq_lens=[6, 4],
            cache_lens=[12000, 12000],
            ctx=ctx,
        )

        # The V4.1 indexer's top_k=512 at decode, 32 rows and up -- the shapes
        # the cooperative pick (registered privately, on SM100 builds)
        # targets. This build runs them through the default bitonic select.
        # Some rows hold fewer keys than top_k.
        comptime if ctx.target._has_blackwell_tcgen05():
            var short_lens = List[Int]()
            var deep_lens = List[Int]()
            var ones = List[Int]()
            for i in range(32):
                short_lens.append(300 if i % 7 == 3 else 4095 - 13 * i)
                deep_lens.append(20000 - 11 * i)
                ones.append(1)
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.NULL.name,
                check_selection=True,
            ](
                seq_lens=ones,
                cache_lens=short_lens,
                ctx=ctx,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.NULL.name,
            ](
                seq_lens=ones,
                cache_lens=deep_lens,
                ctx=ctx,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[4, 4, 4, 4, 4, 4, 4, 4],
                cache_lens=[12000, 9000, 400, 12000, 7000, 12000, 3000, 11000],
                ctx=ctx,
            )

        # Causal over a split key range. `check_scores` cannot cover this: it
        # scores through `_score_paged_sm100`, which passes causal=False.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[12000, 12000, 12000, 12000],
            ctx=ctx,
        )

        # Long nh=32 pure-prefill routes to the K-streaming prefill kernel:
        # seq=1792 (ceildiv(1792, 4) = 448 tiles >= _PREFILL_MIN_TOKEN_TILES_NH32)
        # with causal + cache=0 clears the prefill gate. strict_complete asserts
        # the prefill kernel selects every token's full causal key set.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=32,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[1792],
            cache_lens=[0],
            ctx=ctx,
        )

        # ===== GLM 32 heads sharded over 8 ranks (num_heads=4, depth=128):
        # N_TOKENS = 32. The scalar fallback tiles heads by 8, so this count
        # only compiles where the SM100 tensor-core path is taken. =====
        comptime if ctx.target._has_blackwell_tcgen05():
            print("\n--- SM100 tensor-core scorer (num_heads=4, depth=128) ---")

            test_mla_index_fp8_paged_variable_lengths[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=256,
                mask_name=MaskName.NULL.name,
                strict_complete=True,
            ](
                seq_lens=[33, 32, 6, 1],
                cache_lens=[64, 128, 32, 96],
                ctx=ctx,
            )

            test_mla_index_fp8_paged_variable_lengths[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[6, 1, 4, 1],
                cache_lens=[128, 64, 200, 50],
                ctx=ctx,
            )

            # Score check across the 32-token tile boundary (34 -> 2 tiles).
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.NULL.name,
                check_scores=True,
            ](
                seq_lens=[34, 2],
                cache_lens=[300, 160],
                ctx=ctx,
            )

        # ===== Tests with CAUSAL mask =====
        print("\n--- CAUSAL mask tests ---")

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=16,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[16, 32, 8, 64],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
        )

        # Test with mixed prefill/decode (some seq_len=1, some larger)
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=16,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[1, 1, 32, 1],  # Mix of decode (1) and prefill
            cache_lens=[100, 50, 0, 200],  # Varied cache sizes
            ctx=ctx,
        )

        # Test causal mask with very short sequences
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=64,
            page_size=32,
            top_k=32,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[4, 8, 2],
            cache_lens=[4, 8, 2],
            ctx=ctx,
        )

        # ===== Regression: large top_k (2048) + long context =====
        # These cover two bugs that only appear at production scale:
        #   (A) topk_gpu stage-2 dynamic shared memory exceeded the device
        #       per-block limit once max_k = min(top_k, ctx) reached ~2000,
        #       crashing the launch with CUDA_ERROR_INVALID_VALUE.
        #   (B) the -1 padding only covered the first 1024 output columns,
        #       leaving columns [1024, top_k) as garbage when top_k > 1024.
        # Each case mixes a long sequence (drives max_num_keys past the old
        # smem cliff -> exercises A) with a short sequence whose token needs
        # -1 padding spanning columns >1024 (-> exercises B).
        print("\n--- regression: top_k=2048, long context ---")

        # Decode, causal: long seq (cache 2100) + short seq (cache 50, so its
        # token needs -1 across columns [51, 2048), including the >1024 range).
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[1, 1, 1, 1],
            cache_lens=[2100, 1990, 1500, 50],
            ctx=ctx,
        )

        # Decode, NULL mask: long + short seq.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.NULL.name,
        ](
            seq_lens=[1, 1],
            cache_lens=[2100, 100],
            ctx=ctx,
        )

        # Prefill, causal: 200 new tokens over a 1900-token cache
        # (max_num_keys=2100, past the old cliff; early tokens need -1 padding).
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[200],
            cache_lens=[1900],
            ctx=ctx,
        )

        # Long-context (16000-token cache) exercises the N > 2048
        # streaming top-k path end-to-end.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[1],
            cache_lens=[16000],
            ctx=ctx,
        )

        # ===== GLM-5.3 MTP decode shape, through the cluster-cooperative
        # top-k =====
        # Batch 4 x 6 speculative tokens (24 query rows) over a ~107K cache,
        # top_k=2048: the M0 baseline shape. 24 rows under-fill the GPU, so on
        # SM90+ `persistent_topk_block_split`'s cluster gate routes these
        # launches' top-k to `nn/attention/gpu/nvidia/topk_cluster.mojo`
        # (each row spread over a thread-block cluster); the checks below are
        # contract-level, so the same cases also cover the histogram selects
        # on targets without clusters. `check_remap` runs the whole selection
        # through the indexer's fused sink, so the cluster path's slot
        # placement is exercised in the op it serves, not only in isolation.
        print("\n--- GLM MTP decode shape (cluster-cooperative top-k) ---")

        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            check_remap=True,
        ](
            seq_lens=[6, 6, 6, 6],
            cache_lens=[107226, 107226, 107226, 107226],
            ctx=ctx,
        )

        # Same shape under capture-frozen metadata: the stride frozen at
        # 131072 sits far above every row's live length, and the cluster
        # top-k's per-row bound must keep the selection valid while its scan
        # tracks the real lengths.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 6, 6, 6],
            cache_lens=[107226, 107226, 107226, 107226],
            ctx=ctx,
            metadata_cache_len=131072,
        )

        # ===== Regression: topk out_vals/out_idxs row-stride desync =====
        # GLM-5.1 / DSv3.2 prefix-cached prefill: a multi-token chunk on top of
        # a cached prefix where max_num_keys < top_k, so effective_k =
        # min(top_k, max_num_keys) < top_k.  topk_gpu indexes both of its
        # outputs by effective_k, so out_vals (effective_k stride) and out_idxs
        # MUST share that stride; aliasing out_idxs onto the top_k-strided
        # output desynced them, scattering each query row's indices r*(top_k -
        # effective_k) elements off -> higher rows collapsed to all -1.  Row 0
        # always looked fine (offset 0), so the lenient check missed it; the
        # earlier top_k=2048 cases had max_num_keys>=2048 (effective_k==top_k)
        # so they never triggered it.  These cases force max_num_keys < top_k
        # AND use strict_complete to require every token's full causal set.
        print("\n--- regression: topk stride desync (max_num_keys < top_k) ---")

        # GLM geometry: 64 heads, depth 128, top_k=2048, ~900-token cached
        # prefix + 179 fresh tokens => max_num_keys=1075 < 2048.  Last fresh
        # token must still select all 1075 causal keys.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=128,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[179],
            cache_lens=[896],
            ctx=ctx,
        )

        # Multi-batch mix of cached prefixes + multi-token chunks, all with
        # max_num_keys < top_k.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=128,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[64, 200, 32],
            cache_lens=[300, 500, 100],
            ctx=ctx,
        )

        # ===== Capture-frozen metadata (max_cache_length >> real lengths) ====
        # Captured decode graphs bake `max_cache_length` at capture time, far
        # above every row's real length at replay; the op must produce the
        # same indices while touching only live score slots.
        print("\n--- capture-frozen metadata tests ---")

        # Decode/MTP shape, causal, strict: every token must still select its
        # complete causal key set with the stride frozen at 65536. Covers both
        # bounded-histsel select rows (num_keys > 2048 impossible here — all
        # <= 2048, so every row takes the select-all path) and the -1 tails.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[500, 2000, 128, 64],
            ctx=ctx,
            metadata_cache_len=65536,
        )

        # Same shape under NULL mask (bounds = cache + seq for every row).
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.NULL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[500, 2000, 128, 64],
            ctx=ctx,
            metadata_cache_len=65536,
        )

        # Rows above and below K with a frozen stride: long rows exercise the
        # bounded threshold rounds, the 50-token row the select-all + -1 tail.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[1, 1, 1, 1],
            cache_lens=[4000, 2500, 1500, 50],
            ctx=ctx,
            metadata_cache_len=65536,
        )

        # Small frozen stride (4102) lands in the register-resident histsel;
        # top_k=256 keeps strict_complete applicable.
        test_mla_index_fp8_paged_variable_lengths[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=256,
            mask_name=MaskName.CAUSAL.name,
            strict_complete=True,
        ](
            seq_lens=[6, 4, 2, 1],
            cache_lens=[64, 128, 32, 96],
            ctx=ctx,
            metadata_cache_len=4096,
        )

        # GLM 5.2 TP8 decode geometry (4 local heads) with the frozen stride;
        # Blackwell-only, as the scalar fallback does not compile at 4 heads.
        comptime if ctx.target._has_blackwell_tcgen05():
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
                strict_complete=True,
            ](
                seq_lens=[6, 6, 6, 1],
                cache_lens=[500, 2000, 128, 64],
                ctx=ctx,
                metadata_cache_len=65536,
            )

            # Deep rows route the scorer through the
            # decode-streaming (key-split) kernel; check its logits against
            # the host reference — the small-shape check_scores cases above
            # all stay on the K-resident path.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.NULL.name,
                check_scores=True,
            ](
                seq_lens=[1, 1, 1, 1, 1, 1, 1, 1],
                cache_lens=[
                    32800,
                    32800,
                    32800,
                    32800,
                    32800,
                    32800,
                    32800,
                    32800,
                ],
                ctx=ctx,
            )

        # ===== Metadata must not change results =====
        # Rationale and comparison semantics live on
        # `test_mla_index_frozen_metadata_equivalence`.
        print("\n--- frozen-metadata equivalence tests ---")

        test_mla_index_frozen_metadata_equivalence[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[4000, 2500, 1500, 50],
            frozen_cache_len=65536,
            ctx=ctx,
        )

        test_mla_index_frozen_metadata_equivalence[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.NULL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[4000, 2500, 1500, 50],
            frozen_cache_len=65536,
            ctx=ctx,
        )

        # Frozen stride in the register-resident histsel range (N <= 8192).
        test_mla_index_frozen_metadata_equivalence[
            num_heads=64,
            depth=128,
            page_size=64,
            top_k=2048,
            mask_name=MaskName.CAUSAL.name,
        ](
            seq_lens=[6, 1, 4, 1],
            cache_lens=[4000, 2500, 1500, 50],
            frozen_cache_len=8000,
            ctx=ctx,
        )

        # ===== gfx950 score check: causal key bound, pooled keys and row
        # windows, each logit against the host reference and every column past
        # a row's candidates left at the fill =====
        comptime if _has_gfx950_accelerator():
            print("\n--- gfx950 paged scorer: scores vs host reference ---")
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[17, 9],
                cache_lens=[383, 259],
                ctx=ctx,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
                kpool=4,
            ](
                seq_lens=[19, 7],
                cache_lens=[521, 259],
                ctx=ctx,
            )
            # A long request beside one with an empty cache.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[257, 130],
                cache_lens=[1000, 0],
                ctx=ctx,
            )
            # One row whose keys run past 2^16.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[1],
                cache_lens=[65537],
                ctx=ctx,
            )
            # Windows that start and end mid-request, and windows of
            # single-token requests on either side of the 64- and 128-key
            # edges.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[1, 3, 63, 65, 127],
                cache_lens=[0, 1, 0, 64, 2],
                ctx=ctx,
                score_window_rows=3,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[129],
                cache_lens=[0],
                ctx=ctx,
                score_window_rows=65,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[1, 1, 1, 1, 1],
                cache_lens=[63, 64, 127, 128, 129],
                ctx=ctx,
                score_window_rows=2,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.NULL.name,
                check_scores=True,
            ](
                seq_lens=[3, 1],
                cache_lens=[65, 127],
                ctx=ctx,
                score_window_rows=1,
            )
            # Past 8192 keys a row's keys split across CTAs: empty requests
            # beside a row that ends on 65536 keys, and windows that cut
            # split rows.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[1, 1, 1, 1, 1, 3],
                cache_lens=[0, 0, 0, 0, 0, 65533],
                ctx=ctx,
            )
            # More requests than one wave scans at a time: the scorer finds a
            # row group's request 64 requests per step, carrying the count
            # across steps, and a row window restarts that count mid-batch.
            var many_seq_lens = List[Int]()
            var many_cache_lens = List[Int]()
            for i in range(130):
                many_seq_lens.append(2 if i % 3 == 0 else 1)
                many_cache_lens.append(0 if i % 5 == 0 else (i * 37) % 900)
            for window_rows in range(0, 100, 50):
                test_mla_index_fp8_paged_variable_lengths[
                    num_heads=32,
                    depth=128,
                    page_size=128,
                    top_k=64,
                    mask_name=MaskName.CAUSAL.name,
                    check_scores=True,
                ](
                    seq_lens=many_seq_lens.copy(),
                    cache_lens=many_cache_lens.copy(),
                    ctx=ctx,
                    score_window_rows=window_rows,
                )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[3, 1],
                cache_lens=[16382, 32768],
                ctx=ctx,
                score_window_rows=3,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[1, 3],
                cache_lens=[0, 32768],
                ctx=ctx,
                score_window_rows=2,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
            ](
                seq_lens=[129, 1],
                cache_lens=[8320, 0],
                ctx=ctx,
                score_window_rows=128,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
                kpool=4,
            ](
                seq_lens=[3, 5, 1],
                cache_lens=[509, 511, 1023],
                ctx=ctx,
                score_window_rows=2,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
                kpool=4,
            ](
                seq_lens=[1, 5],
                cache_lens=[0, 511],
                ctx=ctx,
                score_window_rows=3,
            )
            # GLM-5.3-Flash's layout: each pool's key spreads over its tokens'
            # 32-wide rows, so the scorer stages the Q tail through LDS.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
                kpool=4,
                pool_row_tokens=4,
            ](
                seq_lens=[19, 7, 1],
                cache_lens=[521, 259, 1023],
                ctx=ctx,
            )
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=512,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                check_scores=True,
                kpool=4,
                pool_row_tokens=4,
            ](
                seq_lens=[3, 5, 1],
                cache_lens=[509, 2047, 0],
                ctx=ctx,
                score_window_rows=2,
            )

        # ===== Chunked score matrix (SM100 and gfx950 -- the scalar fallback
        # and its mask pass do not take a row window, so there the op is always
        # one chunk and these cases would compare a run against itself) =====
        comptime if _has_gfx950_accelerator():
            test_mla_index_chunked_equivalence[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=32,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[40, 33, 24, 17],
                cache_lens=[128, 192, 256, 320],
                ctx=ctx,
                budget_bytes=23040,
            )
            test_mla_index_chunked_equivalence[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=32,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[40, 33, 24, 17],
                cache_lens=[128, 192, 256, 320],
                ctx=ctx,
                budget_bytes=5760,
            )

        comptime if ctx.target._has_blackwell_tcgen05():
            print("\n--- chunked score-matrix equivalence tests ---")

            # K-streaming prefill route (token_tiles = 20 >= 16), chunk
            # boundaries falling mid-request. top_k below the key count so the
            # selection is genuinely sparse and a score divergence would move
            # it.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=128,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[40, 33, 24, 17],
                cache_lens=[128, 192, 256, 320],
                ctx=ctx,
                budget_bytes=23040,
            )

            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=128,
                mask_name=MaskName.NULL.name,
            ](
                seq_lens=[40, 33, 24, 17],
                cache_lens=[128, 192, 256, 320],
                ctx=ctx,
                budget_bytes=23040,
            )

            # Key-split prefill route: few token blocks (3 <= 4) against a cache
            # deep enough to open the split (65 key tiles >= 64).
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[6, 5, 4, 3],
                cache_lens=[8192, 8192, 8192, 8192],
                ctx=ctx,
                budget_bytes=131168,
            )

            # K-resident route: 7 token tiles is above the key-split ceiling and
            # below the prefill floor, and the cache is too shallow to split.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[13, 11, 9, 7],
                cache_lens=[128, 256, 128, 256],
                ctx=ctx,
                budget_bytes=5380,
            )

            # Degenerate window: one row per chunk, so every chunk starts inside
            # a request and no token block is ever full.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[13, 11, 9, 7],
                cache_lens=[128, 256, 128, 256],
                ctx=ctx,
                budget_bytes=16,
            )

            # A single request whose rows alone exceed the budget -- the case a
            # request-grouped chunker could not split at all.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=32,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[64],
                cache_lens=[128],
                ctx=ctx,
                budget_bytes=6144,
            )

            # ---- Production scale. Everything above is a toy shape whose
            # chunking is forced by an artificially small budget; these are the
            # shapes the ticket is about, and the first one runs at the SHIPPED
            # default so the path production takes is the path under test.
            #
            # They also cross a structural boundary the toy cases cannot: at
            # small sizes `max_seq_len` is the binding term in
            # `min(max_seq_len, chunk_rows)` (which sizes grid.y), while here
            # `chunk_rows` binds -- the other side of that branch.

            # 2048 prefill tokens over KERN-3467's context distribution, at the
            # real 512 MB budget: 2 chunks of ~1754 rows.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[512, 512, 512, 512],
                cache_lens=[76000, 60000, 45000, 30000],
                ctx=ctx,
                budget_bytes=_SCORES_BUDGET_BYTES,
            )

            # One long sequence: every chunk boundary falls deep inside a single
            # request, at a scale where a chunk spans hundreds of token blocks.
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[2048],
                cache_lens=[32768],
                ctx=ctx,
                budget_bytes=64 * 1024 * 1024,
            )

            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
                scores_dtype=DType.bfloat16,
            ](
                seq_lens=[2048],
                cache_lens=[32768],
                ctx=ctx,
                budget_bytes=32 * 1024 * 1024,
            )

            # nh=32 PREFILL route, unreachable at toy sizes: its gate wants
            # `token_tiles >= 448` (seq >= 1792) plus causal and no cached
            # prefix, so this is the only case that chunks it.
            test_mla_index_chunked_equivalence[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[2048],
                cache_lens=[0],
                ctx=ctx,
                budget_bytes=4 * 1024 * 1024,
            )

            test_mla_index_chunked_equivalence[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
                scores_dtype=DType.bfloat16,
            ](
                seq_lens=[2048],
                cache_lens=[0],
                ctx=ctx,
                budget_bytes=2 * 1024 * 1024,
            )

            # 2048 requests of one token: the ragged metadata at batch scale,
            # where the top-k's row bound scans 2048 offsets per token.
            var many_lens = List[Int]()
            var many_cache = List[Int]()
            for i in range(2048):
                many_lens.append(1)
                many_cache.append(512 + (i % 4) * 512)
            test_mla_index_chunked_equivalence[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=2048,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=many_lens,
                cache_lens=many_cache,
                ctx=ctx,
                budget_bytes=8 * 1024 * 1024,
            )

            # Head-sharded indexer: N_TOKENS is 32 here, so a 4-row window is a
            # fraction of one token block.
            test_mla_index_chunked_equivalence[
                num_heads=4,
                depth=128,
                page_size=128,
                top_k=1024,
                mask_name=MaskName.CAUSAL.name,
            ](
                seq_lens=[6, 5, 4, 3],
                cache_lens=[2000, 2000, 2000, 2000],
                ctx=ctx,
                budget_bytes=32096,
            )

        # ===== Pooled candidates (kpool > 1) =====
        # A cache row is one pooled key per `kpool` tokens, so each token's
        # candidate count is its visible-token count floored by `kpool`.
        # kpool > 1 requires a tensor-core scorer: SM100 or gfx950.
        comptime if ctx.target._has_blackwell_tcgen05() or _has_gfx950_accelerator():
            print("\n--- pooled candidates (kpool=4) ---")

            # GLM indexer geometry. `nh=32` routes to the warp-specialized
            # prefill scorer. Every pool count here is under `top_k`, so each
            # token must select its whole pool set.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.NULL.name,
                strict_complete=True,
                kpool=4,
            ](
                seq_lens=[6, 4, 2, 1],
                cache_lens=[64, 128, 32, 96],
                ctx=ctx,
            )

            # Same geometry under causality. The bound moves per token, so a
            # token whose visible count is not a multiple of 4 must not see the
            # pool its tail sits in.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                strict_complete=True,
                kpool=4,
            ](
                seq_lens=[7, 5, 3, 1],
                cache_lens=[64, 130, 33, 97],
                ctx=ctx,
            )

            # `nh=64` takes the resident-key scorer, which is the other
            # epilogue carrying the pooled store guard.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=64,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                strict_complete=True,
                kpool=4,
            ](
                seq_lens=[6, 1, 4, 1],
                cache_lens=[128, 64, 200, 50],
                ctx=ctx,
            )

            # Fewer tokens than one pool: no candidate exists, so every
            # output slot must be the invalid sentinel rather than garbage.
            # Every row bound is 0 on this path, which no other case reaches.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[2, 1, 3],
                cache_lens=[0, 0, 0],
                ctx=ctx,
            )

            # Sparse: 2048 tokens of context is 512 pools, well above top_k, so
            # the selection is a real top-k over pools rather than everything.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[4, 2],
                cache_lens=[2048, 1024],
                ctx=ctx,
            )

            # ===== GLM-5.3-Flash serve geometry =====
            # What the running model actually launches, which no case above
            # reaches: `top_k` is 512 (the served indexer's output row stride),
            # the cache is empty, and the prompt is long enough to span several
            # pools. `nh=32` sets UNIFY, so every one of these takes the
            # warp-specialized prefill scorer regardless of length.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[48],
                cache_lens=[0],
                ctx=ctx,
            )

            # Same, at the 16-token prompt the failing probe sent.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[16],
                cache_lens=[0],
                ctx=ctx,
            )

            # Isolates `top_k`: identical shape, the tested-above 64.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=64,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[48],
                cache_lens=[0],
                ctx=ctx,
            )

            # A prompt spanning many pages, still against an empty cache.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
            ](
                seq_lens=[2048],
                cache_lens=[0],
                ctx=ctx,
            )

            # The served indexer's parent tensor holds 11 layers, and every
            # case above holds one. That is not cosmetic here: the scale pool's
            # block stride is `num_layers * page_size`, so at one layer it
            # equals `page_size` and the flat scale TMA descriptor degenerates
            # to the contiguous case. Eleven layers is what the model launches.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
                num_layers=11,
            ](
                seq_lens=[48],
                cache_lens=[0],
                ctx=ctx,
            )

            # A layer off the base, where the scale window starts mid-block.
            test_mla_index_fp8_paged_variable_lengths[
                num_heads=32,
                depth=128,
                page_size=128,
                top_k=512,
                mask_name=MaskName.CAUSAL.name,
                kpool=4,
                num_layers=11,
                layer_idx=5,
            ](
                seq_lens=[48],
                cache_lens=[0],
                ctx=ctx,
            )

        print("\nAll tests passed!")
