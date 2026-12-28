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
"""AMD sparse MLA on Kimi-K3.1 Pro's per-rank shapes.

K3.1 Pro's full-attention layers are no-RoPE MLA behind a top-k selection: 12
query heads per rank at TP8, a 512-wide latent with no rotary tail, a
2048-slot selection over an 8k-128k cache, and a 96-row verify step -- shapes
the pre-K3.1 AMD coverage (8 heads over a 576-wide rotary row) never ran on
gfx950. Decode and verify compositions are each checked against an fp32
reference computed in this file, over cache rows no entry selects poisoned
saturated; a RED control recomputes the reference over a corrupted selection
and asserts the comparison rejects it.
"""

from std.collections import List
from std.math import ceildiv, exp
from std.sys import size_of
from std.testing import assert_true
from std.utils.numerics import isfinite

from internal_utils.fp8_utils import cast_saturating
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, TileTensor, row_major
from layout.layout import Layout
from max.gpu.host import (
    DeviceAttribute,
    DeviceBuffer,
    DeviceContext,
    HostBuffer,
    default_accelerator,
)
from nn.attention.gpu.mha_decode_partition_heuristic import (
    amd_sparse_mla_decode_num_partitions,
    amd_sparse_mla_inplace_decode_num_partitions,
)
from nn.attention.gpu.mla import (
    AMDMLA,
    flare_mla_decoding,
    flare_mla_decoding_rows,
)
from nn.attention.gpu.mla_graph import (
    AMDMLAGraph,
    _AMD_SPARSE_MLA_GATHER_VEC,
    _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS,
    _amd_sparse_mla_bf16_rows,
    _amd_sparse_mla_gather_kv_rows_and_lengths,
    _amd_sparse_mla_row_valid_lengths,
    mla_decode_branch_bf16,
)
from nn.attention.mha_mask import PaddingMask, SparseRowsDecodeMask
from nn.attention.mha_operand import KVCacheMHAOperand, SparseRowsMHAOperand
from nn.attention.mha_utils import MHAConfig, NonNullPointer

# K3.1 Pro at TP8: 96 query heads / 8 ranks, 512-wide latent, no rotary tail.
comptime NUM_HEADS = 12
comptime KV_LATENT_DIM = 512
comptime K_CACHE_DIM = KV_LATENT_DIM
comptime PAGE_SIZE = 128
comptime TOPK = 2048
comptime GATHER_ROWS_PER_BLOCK = 7
comptime SCALE = Float32(0.0625)

comptime MLA_KV_PARAMS = KVCacheStaticParams(
    num_heads=1, head_size=K_CACHE_DIM, is_mla=True
)

comptime MlaKCache[dtype: DType] = PagedKVCacheCollection[
    dtype,
    MLA_KV_PARAMS,
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
]

# The kernels read fp8 cache rows and write a bf16 output whose softmax runs
# in fp32; the reference below is fp32 throughout, so the bound has to hold the
# fp8 rounding of both operands plus the bf16 store.
comptime ATOL = Float64(0.02)
comptime RTOL = Float64(0.02)

# Amplifies the real-row pattern (then saturates to the fp8 e4m3 maximum) to
# poison the rows no entry selects. A flat constant is not reliable: its dot
# product with Q can land near zero by cancellation.
comptime POISON_SCALE = Float32(1000.0)


@always_inline
def _real_value(row: Int, d: Int) -> Float32:
    """Deterministic, in-range value for a selected cache row.

    The row term is taken modulo a prime wider than the widest pool, and the
    two multipliers are coprime to it, so no two pool rows hold the same
    values: a kernel that reads the wrong row cannot agree with the reference
    by coincidence. (A short row period -- say 61 -- would make most rows
    duplicates of each other and hide exactly that bug.)
    """
    return Float32(((row * 65537 + d * 7919) % 1000003) - 500001) * 2.0e-6


@always_inline
def _q_value(i: Int) -> Float32:
    return Float32((i % 97) - 48) * 0.05


def _fill_pool[
    dtype: DType
](mut blocks_host: HostBuffer[dtype], num_rows: Int, selected: List[Bool],):
    """Fills the row pool: the real pattern where selected, poison elsewhere."""
    for r in range(num_rows):
        var poisoned = not selected[r]
        for d in range(K_CACHE_DIM):
            var v = _real_value(r, d)
            if poisoned:
                v = v * POISON_SCALE
            blocks_host[r * K_CACHE_DIM + d] = cast_saturating[dtype](v)


def _make_collection[
    dtype: DType
](
    ctx: DeviceContext,
    blocks: DeviceBuffer[dtype],
    cache_lengths: DeviceBuffer[DType.uint32],
    lut: DeviceBuffer[DType.uint32],
    num_entries: Int,
    num_pages: Int,
    max_cache_len: Int,
    max_prompt_len: Int,
) raises -> MlaKCache[dtype]:
    """Views the row pool as one paged MLA cache shared by every entry.

    The lookup table is the identity and entry `b`'s row `r` is the pool's row
    `r`, which `get_tma_row` composes back into `r`, so the encoded indices the
    kernels read are plain pool rows. The buffers stay owned by the caller: the
    collection holds raw views of them.
    """
    var blocks_tt = TileTensor(
        blocks,
        row_major(
            Int64(num_pages),
            Idx[1],
            Int64(1),
            Idx[PAGE_SIZE],
            Idx[1],
            Idx[K_CACHE_DIM],
        ),
    )
    var lut_tt = TileTensor(
        lut, row_major(Int64(num_entries), Int64(num_pages))
    )
    return MlaKCache[dtype](
        rebind[MlaKCache[dtype].blocks_tt_type](
            blocks_tt.as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths, row_major(Int64(num_entries)))
        .as_imm()
        .as_unsafe_any_origin(),
        lut_tt.as_imm().as_unsafe_any_origin(),
        UInt32(max_prompt_len),
        UInt32(max_cache_len),
    )


def _upload_cache_lengths(
    ctx: DeviceContext, cache_lens: List[Int]
) raises -> DeviceBuffer[DType.uint32]:
    var num_entries = len(cache_lens)
    var host = ctx.enqueue_create_host_buffer[DType.uint32](num_entries)
    for b in range(num_entries):
        host[b] = UInt32(cache_lens[b])
    var device = ctx.enqueue_create_buffer[DType.uint32](num_entries)
    ctx.enqueue_copy(device, host)
    return device^


def _identity_lut(
    ctx: DeviceContext, num_entries: Int, num_pages: Int
) raises -> DeviceBuffer[DType.uint32]:
    var host = ctx.enqueue_create_host_buffer[DType.uint32](
        num_entries * num_pages
    )
    for b in range(num_entries):
        for p in range(num_pages):
            host[b * num_pages + p] = UInt32(p)
    var device = ctx.enqueue_create_buffer[DType.uint32](
        num_entries * num_pages
    )
    ctx.enqueue_copy(device, host)
    return device^


def _reference_row[
    dtype: DType
](
    mut expected: HostBuffer[DType.float32],
    expected_base: Int,
    q: HostBuffer[dtype],
    blocks: HostBuffer[dtype],
    indices: HostBuffer[DType.int32],
    indices_base: Int,
    num_valid: Int,
    q_base: Int,
    mut scores: HostBuffer[DType.float32],
    mut acc: HostBuffer[DType.float32],
    override_last: Int = -1,
):
    """Writes one (token, head)'s fp32 attention over its selected rows.

    The selection is read as the kernels read it: the first `num_valid` slots,
    each naming a cache row. Scoring is `exp(scale * q . k)` accumulated in
    fp32, as the kernel's softmax does, so the only differences left are the
    kernel's own fp8 rounding and its split-K reduction order.

    `override_last` replaces the row named by the last valid slot, which is how
    the RED control builds a reference over a corrupt selection.
    """
    for d in range(K_CACHE_DIM):
        acc[d] = 0
    if num_valid == 0:
        # An entry with no visible key attends nothing: zeros.
        for d in range(K_CACHE_DIM):
            expected[expected_base + d] = 0
        return
    var max_score = Float32(-1e30)
    for j in range(num_valid):
        var row = override_last if (
            override_last >= 0 and j == num_valid - 1
        ) else Int(indices[indices_base + j])
        var base = row * K_CACHE_DIM
        var dot = Float32(0)
        for d in range(K_CACHE_DIM):
            dot += (
                q[q_base + d].cast[DType.float32]()
                * blocks[base + d].cast[DType.float32]()
            )
        var score = dot * SCALE
        scores[j] = score
        max_score = max(max_score, score)
    var denom = Float32(0)
    for j in range(num_valid):
        var p = exp(scores[j] - max_score)
        denom += p
        var row = override_last if (
            override_last >= 0 and j == num_valid - 1
        ) else Int(indices[indices_base + j])
        var base = row * K_CACHE_DIM
        for d in range(K_CACHE_DIM):
            acc[d] += p * blocks[base + d].cast[DType.float32]()
    for d in range(K_CACHE_DIM):
        expected[expected_base + d] = acc[d] / denom


def _build_reference[
    dtype: DType
](
    mut expected: HostBuffer[DType.float32],
    q: HostBuffer[dtype],
    blocks: HostBuffer[dtype],
    indices: HostBuffer[DType.int32],
    valid: List[Int],
    ctx: DeviceContext,
) raises:
    """Fills `expected` with `[rows, num_heads, 512]` fp32 attention outputs."""
    var scores = ctx.enqueue_create_host_buffer[DType.float32](TOPK)
    var acc = ctx.enqueue_create_host_buffer[DType.float32](K_CACHE_DIM)
    for t in range(len(valid)):
        for h in range(NUM_HEADS):
            _reference_row[dtype](
                expected,
                (t * NUM_HEADS + h) * K_CACHE_DIM,
                q,
                blocks,
                indices,
                t * TOPK,
                valid[t],
                (t * NUM_HEADS + h) * K_CACHE_DIM,
                scores,
                acc,
            )


def _compare[
    dtype: DType
](
    name: String,
    got: HostBuffer[DType.bfloat16],
    expected: HostBuffer[DType.float32],
    rows: Int,
) raises -> Tuple[Float64, Int]:
    """Returns the largest |got - reference| and the mismatch count."""
    var max_err = Float64(0)
    var peak = Float64(0)
    var bad = 0
    var elems = rows * NUM_HEADS * K_CACHE_DIM
    for i in range(elems):
        var want = Float64(expected[i])
        var have = Float64(got[i].cast[DType.float64]())
        peak = max(peak, abs(want))
        var err = abs(have - want)
        # NaN fails every comparison, so test the passing condition.
        if not (err <= ATOL + RTOL * abs(want)):
            bad += 1
        # NaN must fail, and NaN compares false.
        max_err = max(max_err, err) if err == err else Float64(1e300)
    print(t"{name}: max_abs_err={max_err} peak={peak} mismatches={bad}/{elems}")
    assert_true(peak > 0.01, "reference output is degenerate")
    return (max_err, bad)


def _check_red_control[
    dtype: DType
](
    name: String,
    expected: HostBuffer[DType.float32],
    q: HostBuffer[dtype],
    blocks: HostBuffer[dtype],
    indices: HostBuffer[DType.int32],
    valid: List[Int],
    poison_row: Int,
    ctx: DeviceContext,
) raises:
    """Asserts a reference built over a corrupt selection is rejected.

    The same tolerance that the kernel outputs are held to must reject the
    reference computed with the last valid slot pointing at a poison row --
    otherwise this file could not fail on a wrong selection at all.
    """
    var corrupted = ctx.enqueue_create_host_buffer[DType.float32](
        NUM_HEADS * K_CACHE_DIM
    )
    var scores = ctx.enqueue_create_host_buffer[DType.float32](TOPK)
    var acc = ctx.enqueue_create_host_buffer[DType.float32](K_CACHE_DIM)
    for h in range(NUM_HEADS):
        _reference_row[dtype](
            corrupted,
            h * K_CACHE_DIM,
            q,
            blocks,
            indices,
            0,
            valid[0],
            h * K_CACHE_DIM,
            scores,
            acc,
            override_last=poison_row,
        )
    var rejected = 0
    for i in range(NUM_HEADS * K_CACHE_DIM):
        var want = Float64(expected[i])
        var broken = Float64(corrupted[i])
        if not (abs(broken - want) <= ATOL + RTOL * abs(want)):
            rejected += 1
    print(t"{name}: RED control rejects {rejected} elements")
    assert_true(rejected > 0, "the checker cannot reject a corrupted selection")


def _upper_unselected(
    indices: HostBuffer[DType.int32], num_valid: Int, num_rows: Int
) -> Int:
    """Returns the highest pool row `indices`' first row does not select.

    The RED control needs a key the reference's own selection excludes: an
    already-selected row would only shift weight between equal keys.
    """
    var in_row = List[Bool](length=num_rows, fill=False)
    for j in range(num_valid):
        in_row[Int(indices[j])] = True
    var r = num_rows - 1
    while r >= 0:
        if not in_row[r]:
            return r
        r -= 1
    return -1


def _run_decode_case(
    name: String,
    cache_lens: List[Int],
    topk_lens: List[Int],
    has_topk_lengths: Bool,
    ctx: DeviceContext,
) raises:
    """One-query-token-per-entry decode: gather arm and in-place arm.

    Each entry selects `min(top_k, cache_len + 1)` pool rows -- the leading
    slots a top-k over the visible prefix produces -- and the rest are `-1`.
    """
    comptime dtype = DType.float8_e4m3fn
    comptime out_dtype = DType.bfloat16
    var num_entries = len(cache_lens)
    var max_cache_len = 0
    for b in range(num_entries):
        max_cache_len = max(max_cache_len, cache_lens[b])
    # One spare page: rows past the visible prefix that no selection can name,
    # kept saturated so reading one is unmistakable.
    var num_rows = ceildiv(max_cache_len + 1, PAGE_SIZE) * PAGE_SIZE + PAGE_SIZE
    var num_pages = num_rows // PAGE_SIZE

    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](
        num_entries * TOPK
    )
    var selected = List[Bool](length=num_rows, fill=False)
    var valid = List[Int]()
    for b in range(num_entries):
        var visible = cache_lens[b] + 1
        var topk_len = TOPK
        if has_topk_lengths:
            topk_len = min(topk_lens[b], TOPK)
        var n = min(topk_len, visible)
        valid.append(n)
        for j in range(TOPK):
            var v = Int32(-1)
            if j < n:
                var row = (j * 7919 + b * 131 + 17) % visible
                selected[row] = True
                v = Int32(row)
            idx_host[b * TOPK + j] = v

    var blocks_host = ctx.enqueue_create_host_buffer[dtype](
        num_rows * K_CACHE_DIM
    )
    _fill_pool[dtype](blocks_host, num_rows, selected)
    var blocks = ctx.enqueue_create_buffer[dtype](num_rows * K_CACHE_DIM)
    ctx.enqueue_copy(blocks, blocks_host)

    var cache_lengths = _upload_cache_lengths(ctx, cache_lens)
    var lut = _identity_lut(ctx, num_entries, num_pages)
    var kv_collection = _make_collection[dtype](
        ctx,
        blocks,
        cache_lengths,
        lut,
        num_entries,
        num_pages,
        max_cache_len,
        1,
    )
    var k_cache = kv_collection.get_key_cache(0)
    var blocks_base = k_cache.blocks_raw_ptr()

    var idx_device = ctx.enqueue_create_buffer[DType.int32](num_entries * TOPK)
    ctx.enqueue_copy(idx_device, idx_host)
    var topk_host = ctx.enqueue_create_host_buffer[DType.int32](num_entries)
    for b in range(num_entries):
        topk_host[b] = Int32(topk_lens[b] if has_topk_lengths else TOPK)
    var topk_device = ctx.enqueue_create_buffer[DType.int32](num_entries)
    ctx.enqueue_copy(topk_device, topk_host)

    var q_elems = num_entries * NUM_HEADS * K_CACHE_DIM
    var q_host = ctx.enqueue_create_host_buffer[dtype](q_elems)
    for i in range(q_elems):
        q_host[i] = cast_saturating[dtype](_q_value(i))
    var q_device = ctx.enqueue_create_buffer[dtype](q_elems)
    ctx.enqueue_copy(q_device, q_host)
    var q_layout = Layout(
        (num_entries, Idx[1], Idx[NUM_HEADS], Idx[K_CACHE_DIM]),
        (
            Idx[NUM_HEADS * K_CACHE_DIM],
            Idx[NUM_HEADS * K_CACHE_DIM],
            Idx[K_CACHE_DIM],
            Idx[1],
        ),
    )
    var q_tt = TileTensor(q_device.unsafe_ptr(), q_layout)
    var out_layout = Layout(
        (num_entries, Idx[1], Idx[NUM_HEADS], Idx[KV_LATENT_DIM]),
        (
            Idx[NUM_HEADS * KV_LATENT_DIM],
            Idx[NUM_HEADS * KV_LATENT_DIM],
            Idx[KV_LATENT_DIM],
            Idx[1],
        ),
    )

    var out_elems = num_entries * NUM_HEADS * KV_LATENT_DIM
    var out = ctx.enqueue_create_buffer[out_dtype](out_elems)
    var scalar_args = ctx.enqueue_create_buffer[DType.int64](3)
    ctx.enqueue_memset(scalar_args, 0)
    var scalar_args_tt = TileTensor(scalar_args.unsafe_ptr(), row_major[3]())

    var expected = ctx.enqueue_create_host_buffer[DType.float32](out_elems)
    _build_reference[dtype](expected, q_host, blocks_host, idx_host, valid, ctx)
    var poison_row = _upper_unselected(idx_host, valid[0], num_rows)
    assert_true(
        poison_row >= 0, "no unselected row to corrupt the reference with"
    )
    _check_red_control[dtype](
        name, expected, q_host, blocks_host, idx_host, valid, poison_row, ctx
    )

    # Arm 1: the production fallback, gather into scratch then dense decode.
    comptime gather_kernel = _amd_sparse_mla_gather_kv_rows_and_lengths[
        type_of(k_cache), K_CACHE_DIM, GATHER_ROWS_PER_BLOCK
    ]
    comptime gather_kernel_no_topk = (
        _amd_sparse_mla_gather_kv_rows_and_lengths[
            type_of(k_cache),
            K_CACHE_DIM,
            GATHER_ROWS_PER_BLOCK,
            has_topk_lengths=False,
        ]
    )
    var scratch = ctx.enqueue_create_buffer[dtype](
        num_entries * TOPK * K_CACHE_DIM
    )
    var gather_lengths = ctx.enqueue_create_buffer[DType.uint32](num_entries)
    var gather_grid = (ceildiv(TOPK, GATHER_ROWS_PER_BLOCK), num_entries, 1)
    var gather_block = (
        K_CACHE_DIM // _AMD_SPARSE_MLA_GATHER_VEC,
        GATHER_ROWS_PER_BLOCK,
        1,
    )
    if has_topk_lengths:
        ctx.enqueue_function[gather_kernel](
            k_cache,
            blocks_base,
            idx_device.unsafe_ptr(),
            topk_device.unsafe_ptr(),
            scratch.unsafe_ptr(),
            gather_lengths.unsafe_ptr(),
            Int32(TOPK),
            Int32(0),
            grid_dim=gather_grid,
            block_dim=gather_block,
        )
    else:
        ctx.enqueue_function[gather_kernel_no_topk](
            k_cache,
            blocks_base,
            idx_device.unsafe_ptr(),
            topk_device.unsafe_ptr(),
            scratch.unsafe_ptr(),
            gather_lengths.unsafe_ptr(),
            Int32(TOPK),
            Int32(0),
            grid_dim=gather_grid,
            block_dim=gather_block,
        )
    var gather_host = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
    flare_mla_decoding[
        config=MHAConfig[dtype](NUM_HEADS, K_CACHE_DIM),
        decoding_warp_split_k=False,
        kernels=AMDMLA,
    ](
        TileTensor(out.unsafe_ptr(), out_layout),
        q_tt,
        TileTensor(
            scratch, row_major(num_entries, TOPK, Idx[1], Idx[K_CACHE_DIM])
        ),
        PaddingMask(
            TileTensor(gather_lengths.unsafe_ptr(), row_major(num_entries))
        ),
        SCALE,
        ctx,
        scalar_args_tt,
    )
    ctx.enqueue_copy(gather_host, out)
    ctx.synchronize()
    var _, bad = _compare[dtype](
        String(t"{name} gather"), gather_host, expected, num_entries
    )
    assert_true(bad == 0, "gather arm disagrees with the fp32 reference")

    # Arm 2: read the selected rows in place, at the partition count production
    # derives for a one-token decode over an FP8 latent cache plus every count
    # the reduce ladder has a distinct kernel for.
    var sm_count = ctx.device().get_attribute(
        DeviceAttribute.MULTIPROCESSOR_COUNT
    )
    var production_np = amd_sparse_mla_inplace_decode_num_partitions(
        num_entries, TOPK, NUM_HEADS, sm_count
    )
    var gather_np = amd_sparse_mla_decode_num_partitions(
        num_entries, TOPK, NUM_HEADS, sm_count
    )
    print(
        t"{name}: sm_count={sm_count} inplace_np={production_np}"
        t" gather_np={gather_np}"
    )
    var parts = List[Int]()
    for np in [1, 16, 32, 64, 128, 256]:
        parts.append(np)
    var listed = False
    for i in range(len(parts)):
        if parts[i] == production_np:
            listed = True
    if not listed:
        parts.append(production_np)
    var k_rows = SparseRowsMHAOperand[row_width=K_CACHE_DIM, predicated=True](
        KVCacheMHAOperand(k_cache),
        blocks_base,
        idx_device.unsafe_ptr(),
        TOPK,
        topk_device.unsafe_ptr(),
        has_topk_lengths,
        0,
    )
    var rows_host = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
    for i in range(len(parts)):
        var num_partitions = parts[i]
        # A sentinel, so an output row the kernel never writes fails.
        ctx.enqueue_memset(out, -12345.0)
        flare_mla_decoding_rows[
            config=MHAConfig[dtype](NUM_HEADS, K_CACHE_DIM)
        ](
            TileTensor(out.unsafe_ptr(), out_layout),
            q_tt,
            k_rows,
            TOPK,
            SparseRowsDecodeMask(k_rows),
            SCALE,
            ctx,
            scalar_args_tt,
            num_partitions=num_partitions,
        )
        ctx.enqueue_copy(rows_host, out)
        ctx.synchronize()
        var _, bad_rows = _compare[dtype](
            String(t"{name} inplace np={num_partitions}"),
            rows_host,
            expected,
            num_entries,
        )
        assert_true(bad_rows == 0, "in-place arm disagrees with the reference")

    _ = blocks^
    _ = cache_lengths^
    _ = lut^
    _ = idx_device^
    _ = topk_device^
    _ = q_device^
    _ = out^
    _ = scratch^
    _ = gather_lengths^
    _ = scalar_args^


def _run_rows_case(
    name: String,
    num_requests: Int,
    rows_per_request: Int,
    cache_len: Int,
    ctx: DeviceContext,
) raises:
    """A 96-row verify step through the AMD sparse prefill composition.

    Every query row carries its own selection (the op the indexer feeds is per
    query token, not per sequence), so the arm is exactly
    `mla_prefill_branch_sparse_fp8`'s: derive each row's valid length from the
    `-1` suffix, then decode the selected rows in place.
    """
    comptime dtype = DType.float8_e4m3fn
    comptime out_dtype = DType.bfloat16
    var rows = num_requests * rows_per_request
    var visible = cache_len + 1
    # One spare page past the visible prefix: rows no selection can name, kept
    # saturated so reading one is unmistakable.
    var num_rows = ceildiv(visible, PAGE_SIZE) * PAGE_SIZE + PAGE_SIZE
    var num_pages = num_rows // PAGE_SIZE

    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](rows * TOPK)
    var selected = List[Bool](length=num_rows, fill=False)
    var valid = List[Int](length=rows, fill=0)
    var n = min(TOPK, visible)
    for t in range(rows):
        valid[t] = n
        for j in range(TOPK):
            var v = Int32(-1)
            if j < n:
                var row = (t * 7919 + j * 104729 + 3) % visible
                selected[row] = True
                v = Int32(row)
            idx_host[t * TOPK + j] = v

    var blocks_host = ctx.enqueue_create_host_buffer[dtype](
        num_rows * K_CACHE_DIM
    )
    _fill_pool[dtype](blocks_host, num_rows, selected)
    var blocks = ctx.enqueue_create_buffer[dtype](num_rows * K_CACHE_DIM)
    ctx.enqueue_copy(blocks, blocks_host)

    var cache_lens = List[Int](length=rows, fill=cache_len)
    var cache_lengths = _upload_cache_lengths(ctx, cache_lens)
    var lut = _identity_lut(ctx, rows, num_pages)
    var kv_collection = _make_collection[dtype](
        ctx, blocks, cache_lengths, lut, rows, num_pages, cache_len, 1
    )
    var k_cache = kv_collection.get_key_cache(0)
    var blocks_base = k_cache.blocks_raw_ptr()

    var idx_device = ctx.enqueue_create_buffer[DType.int32](rows * TOPK)
    ctx.enqueue_copy(idx_device, idx_host)
    # The op hands the constant index_topk; the AMD arm derives the real count
    # from each row's `-1` suffix.
    var topk_device = ctx.enqueue_create_buffer[DType.int32](rows)
    topk_device.enqueue_fill(Int32(TOPK))

    var q_elems = rows * NUM_HEADS * K_CACHE_DIM
    var q_host = ctx.enqueue_create_host_buffer[dtype](q_elems)
    for i in range(q_elems):
        q_host[i] = cast_saturating[dtype](_q_value(i))
    var q_device = ctx.enqueue_create_buffer[dtype](q_elems)
    ctx.enqueue_copy(q_device, q_host)
    var q_layout = Layout(
        (rows, Idx[1], Idx[NUM_HEADS], Idx[K_CACHE_DIM]),
        (
            Idx[NUM_HEADS * K_CACHE_DIM],
            Idx[NUM_HEADS * K_CACHE_DIM],
            Idx[K_CACHE_DIM],
            Idx[1],
        ),
    )
    var q_tt = TileTensor(q_device.unsafe_ptr(), q_layout)
    var out_layout = Layout(
        (rows, Idx[1], Idx[NUM_HEADS], Idx[KV_LATENT_DIM]),
        (
            Idx[NUM_HEADS * KV_LATENT_DIM],
            Idx[NUM_HEADS * KV_LATENT_DIM],
            Idx[KV_LATENT_DIM],
            Idx[1],
        ),
    )

    var out_elems = rows * NUM_HEADS * KV_LATENT_DIM
    var out = ctx.enqueue_create_buffer[out_dtype](out_elems)
    var scalar_args = ctx.enqueue_create_buffer[DType.int64](3)
    ctx.enqueue_memset(scalar_args, 0)
    var scalar_args_tt = TileTensor(scalar_args.unsafe_ptr(), row_major[3]())

    var expected = ctx.enqueue_create_host_buffer[DType.float32](out_elems)
    _build_reference[dtype](expected, q_host, blocks_host, idx_host, valid, ctx)

    var valid_lengths = ctx.enqueue_create_buffer[DType.uint32](rows)
    var zero_row = ctx.enqueue_create_buffer[dtype](K_CACHE_DIM)
    ctx.enqueue_function[
        _amd_sparse_mla_row_valid_lengths[
            _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS
        ]
    ](
        idx_device.unsafe_ptr(),
        topk_device.unsafe_ptr(),
        valid_lengths.unsafe_ptr(),
        Int32(TOPK),
        zero_row.unsafe_ptr().unsafe_bitcast[UInt8](),
        Int32(K_CACHE_DIM * size_of[dtype]()),
        grid_dim=(rows, 1, 1),
        block_dim=(_AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS, 1, 1),
    )
    var k_rows = SparseRowsMHAOperand[row_width=K_CACHE_DIM](
        KVCacheMHAOperand(k_cache),
        blocks_base,
        zero_row.unsafe_ptr(),
        idx_device.unsafe_ptr(),
        valid_lengths.unsafe_ptr(),
        TOPK,
    )
    var rows_host = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
    # The arm's own default count (None, resolved by the decode heuristic), then
    # two fixed splits that land in different reduce buckets.
    for i in range(3):
        var partition_count = -1
        if i == 1:
            partition_count = 8
        elif i == 2:
            partition_count = 32
        var num_partitions = Optional[Int](None)
        if partition_count > 0:
            num_partitions = Optional[Int](partition_count)
        # A sentinel, so an output row the kernel never writes fails.
        ctx.enqueue_memset(out, -12345.0)
        flare_mla_decoding_rows[
            config=MHAConfig[dtype](NUM_HEADS, K_CACHE_DIM)
        ](
            TileTensor(out.unsafe_ptr(), out_layout),
            q_tt,
            k_rows,
            TOPK,
            PaddingMask(
                TileTensor(valid_lengths.unsafe_ptr(), row_major(rows))
            ),
            SCALE,
            ctx,
            scalar_args_tt,
            num_partitions=num_partitions,
        )
        ctx.enqueue_copy(rows_host, out)
        ctx.synchronize()
        var _, bad = _compare[dtype](
            String(t"{name} rows np={partition_count}"),
            rows_host,
            expected,
            rows,
        )
        assert_true(bad == 0, "96-row arm disagrees with the reference")

    _ = blocks^
    _ = cache_lengths^
    _ = lut^
    _ = idx_device^
    _ = topk_device^
    _ = q_device^
    _ = out^
    _ = valid_lengths^
    _ = zero_row^
    _ = scalar_args^


# K3.1's served cache row is the published 512 latent + 64 rope-shaped columns
# (identity-rotated), unlike this file's no-RoPE 512-wide cases.
comptime BRANCH_K_CACHE_DIM = 576
comptime BRANCH_ROPE_DIM = 64
comptime BRANCH_Q_HEAD_DIM = 128 + BRANCH_ROPE_DIM
comptime BRANCH_V_HEAD_DIM = 128


comptime BranchCache[dtype: DType] = PagedKVCacheCollection[
    dtype,
    KVCacheStaticParams(num_heads=1, head_size=BRANCH_K_CACHE_DIM, is_mla=True),
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
]


def _branch_call[
    cache_dtype: DType
](
    ctx: DeviceContext,
    num_entries: Int,
    rows_per_request: Int,
    blocks: DeviceBuffer[cache_dtype],
    cache_lengths: DeviceBuffer[DType.uint32],
    lut: DeviceBuffer[DType.uint32],
    mut d_indices: DeviceBuffer[DType.int32],
    mut out_buf: DeviceBuffer[DType.bfloat16],
    cache_len: Int,
    num_pages: Int,
    lut_pages: Int,
) raises:
    """Runs `mla_decode_branch_bf16` at K3.1's production latent shape.

    BF16 MLA absorb weights over a `cache_dtype` latent leaf: the fused latent
    store, the RMSNorm/RoPE prologue, the absorbed-Q up-projection, the sparse
    rows arm (converting Q to FP8 when the leaf is FP8), and the `w_uv`
    down-projection. `rows_per_request` is a verify step's 1 + draft width.
    """
    comptime dtype = DType.bfloat16
    comptime Collection = BranchCache[cache_dtype]
    var rows = num_entries * rows_per_request
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](
            TileTensor(
                blocks,
                row_major(
                    Int64(num_pages),
                    Idx[1],
                    Int64(1),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[BRANCH_K_CACHE_DIM],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths, row_major(Int64(num_entries)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut, row_major(Int64(num_entries), Int64(lut_pages)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(rows_per_request),
        UInt32(cache_len),
    )

    var q_host = ctx.enqueue_create_host_buffer[dtype](
        rows * NUM_HEADS * BRANCH_Q_HEAD_DIM
    )
    for i in range(rows * NUM_HEADS * BRANCH_Q_HEAD_DIM):
        q_host[i] = BFloat16(_q_value(i))
    var q_device = ctx.enqueue_create_buffer[dtype](
        rows * NUM_HEADS * BRANCH_Q_HEAD_DIM
    )
    ctx.enqueue_copy(q_device, q_host)
    var kv_in_host = ctx.enqueue_create_host_buffer[dtype](
        rows * BRANCH_K_CACHE_DIM
    )
    for i in range(rows * BRANCH_K_CACHE_DIM):
        kv_in_host[i] = BFloat16(Float32((i % 61) - 30) * 0.03)
    var kv_in_device = ctx.enqueue_create_buffer[dtype](
        rows * BRANCH_K_CACHE_DIM
    )
    ctx.enqueue_copy(kv_in_device, kv_in_host)

    var gamma = ctx.enqueue_create_buffer[dtype](KV_LATENT_DIM)
    gamma.enqueue_fill(BFloat16(1.0))
    # K3.1 is NoPE: the rope-shaped slice is carried but never rotated, so the
    # identity (cos, sin) = (1, 0) table makes the fused prologue exact. The
    # prologue indexes the table by each row's absolute position, so it spans
    # every position up to the last row this step appends to the cache.
    var freq_rows = cache_len + rows_per_request
    var freqs_host = ctx.enqueue_create_host_buffer[DType.float32](
        freq_rows * BRANCH_ROPE_DIM
    )
    for r in range(freq_rows):
        for d in range(BRANCH_ROPE_DIM):
            freqs_host[r * BRANCH_ROPE_DIM + d] = Float32(
                1.0
            ) if d % 2 == 0 else Float32(0.0)
    var freqs = ctx.enqueue_create_buffer[DType.float32](
        freq_rows * BRANCH_ROPE_DIM
    )
    ctx.enqueue_copy(freqs, freqs_host)

    var w_uk_host = ctx.enqueue_create_host_buffer[dtype](
        NUM_HEADS * KV_LATENT_DIM * 128
    )
    for i in range(NUM_HEADS * KV_LATENT_DIM * 128):
        w_uk_host[i] = BFloat16(Float32((i % 29) - 14) * 0.02)
    var w_uk = ctx.enqueue_create_buffer[dtype](NUM_HEADS * KV_LATENT_DIM * 128)
    ctx.enqueue_copy(w_uk, w_uk_host)
    var w_uv_host = ctx.enqueue_create_host_buffer[dtype](
        NUM_HEADS * BRANCH_V_HEAD_DIM * KV_LATENT_DIM
    )
    for i in range(NUM_HEADS * BRANCH_V_HEAD_DIM * KV_LATENT_DIM):
        w_uv_host[i] = BFloat16(Float32((i % 23) - 11) * 0.02)
    var w_uv = ctx.enqueue_create_buffer[dtype](
        NUM_HEADS * BRANCH_V_HEAD_DIM * KV_LATENT_DIM
    )
    ctx.enqueue_copy(w_uv, w_uv_host)

    var row_offsets_host = ctx.enqueue_create_host_buffer[DType.uint32](
        num_entries + 1
    )
    for b in range(num_entries + 1):
        row_offsets_host[b] = UInt32(b * rows_per_request)
    var row_offsets = ctx.enqueue_create_buffer[DType.uint32](num_entries + 1)
    ctx.enqueue_copy(row_offsets, row_offsets_host)
    var topk_host = ctx.enqueue_create_host_buffer[DType.int32](rows)
    for t in range(rows):
        topk_host[t] = Int32(TOPK)
    var topk = ctx.enqueue_create_buffer[DType.int32](rows)
    ctx.enqueue_copy(topk, topk_host)
    var scalar_args = ctx.enqueue_create_buffer[DType.int64](3)
    ctx.enqueue_memset(scalar_args, 0)

    var q_tt = TileTensor(
        q_device.unsafe_ptr(),
        row_major((rows, Idx[NUM_HEADS], Idx[BRANCH_Q_HEAD_DIM])),
    )
    var out_tt = TileTensor(
        out_buf.unsafe_ptr(),
        row_major((rows, Idx[NUM_HEADS], Idx[BRANCH_V_HEAD_DIM])),
    )
    var kv_in_tt = TileTensor(
        kv_in_device.unsafe_ptr(), row_major((rows, Idx[BRANCH_K_CACHE_DIM]))
    )
    var freqs_tt = TileTensor(
        freqs.unsafe_ptr(), row_major((freq_rows, Idx[BRANCH_ROPE_DIM]))
    )
    var gamma_tt = TileTensor(gamma.unsafe_ptr(), row_major(Idx[KV_LATENT_DIM]))
    var w_uk_tt = TileTensor(
        w_uk.unsafe_ptr(),
        row_major((Idx[NUM_HEADS], Idx[KV_LATENT_DIM], Idx[128])),
    )
    var w_uv_tt = TileTensor(
        w_uv.unsafe_ptr(),
        row_major((Idx[NUM_HEADS], Idx[BRANCH_V_HEAD_DIM], Idx[KV_LATENT_DIM])),
    )
    var row_offsets_tt = TileTensor(
        row_offsets.unsafe_ptr(), row_major(num_entries + 1)
    )
    var scalar_args_tt = TileTensor(scalar_args.unsafe_ptr(), row_major[3]())

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[dtype, width]:
        return kv_in_tt.load[width=width](coords)

    mla_decode_branch_bf16[
        mask_str="causal",
        sparse_mla=True,
        physical_indices=True,
        kernels=AMDMLAGraph,
    ](
        out_tt,
        q_tt,
        row_offsets_tt,
        freqs_tt,
        gamma_tt,
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        w_uk_tt,
        w_uv_tt,
        scalar_args_tt,
        kv_input_fn,
        ctx,
        d_indices.unsafe_ptr().as_unsafe_any_origin(),
        TOPK,
        NonNullPointer[DType.int32](
            topk.unsafe_ptr().as_imm().as_unsafe_any_origin()
        ),
    )
    ctx.synchronize()

    _ = q_device^
    _ = kv_in_device^
    _ = gamma^
    _ = freqs^
    _ = w_uk^
    _ = w_uv^
    _ = row_offsets^
    _ = topk^
    _ = scalar_args^
    _ = kv_collection^


def _run_branch_fp8_case(ctx: DeviceContext) raises:
    """K3.1's served sparse branch over an FP8 latent, 1 and 8 rows/request.

    The production cell: BF16 absorb weights, an FP8 latent cache, 12 heads and
    the 576-wide row, over a one-row decode step and an 8-row DSpark verify.
    Held to what a branch-level run can see without modelling the absorb
    matmuls: both row widths run, the fused store lands FP8 rows, identical
    inputs are bit-identical, and changing the selection moves the output.
    """
    comptime dtype = DType.float8_e4m3fn
    comptime out_dtype = DType.bfloat16
    comptime num_entries = 2
    comptime pages_per_entry = 8
    comptime num_rows = num_entries * pages_per_entry * PAGE_SIZE
    comptime cache_len = 900

    var blocks_host = ctx.enqueue_create_host_buffer[dtype](
        num_rows * BRANCH_K_CACHE_DIM
    )
    for r in range(num_rows):
        for d in range(BRANCH_K_CACHE_DIM):
            blocks_host[r * BRANCH_K_CACHE_DIM + d] = cast_saturating[dtype](
                _real_value(r % 4096, d)
            )
    var blocks = ctx.enqueue_create_buffer[dtype](num_rows * BRANCH_K_CACHE_DIM)
    ctx.enqueue_copy(blocks, blocks_host)

    var cache_lens = List[Int](length=num_entries, fill=cache_len)
    var cache_lengths = _upload_cache_lengths(ctx, cache_lens)
    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        num_entries * pages_per_entry
    )
    for b in range(num_entries):
        for p in range(pages_per_entry):
            lut_host[b * pages_per_entry + p] = UInt32(b * pages_per_entry + p)
    var lut = ctx.enqueue_create_buffer[DType.uint32](
        num_entries * pages_per_entry
    )
    ctx.enqueue_copy(lut, lut_host)

    for rows_per_request in [1, 8]:
        var rows = num_entries * rows_per_request
        var d_idx_host = ctx.enqueue_create_host_buffer[DType.int32](
            rows * TOPK
        )
        for t in range(rows):
            for j in range(TOPK):
                # Selections stay strictly inside the visible prefix: the
                # fused store writes cache row `cache_len`, so a selection
                # naming it would depend on the store's launch timing.
                d_idx_host[t * TOPK + j] = Int32(
                    (t % num_entries) * pages_per_entry * PAGE_SIZE
                    + (j * 7919 + t * 131 + 17) % cache_len
                )
        var d_indices = ctx.enqueue_create_buffer[DType.int32](rows * TOPK)
        ctx.enqueue_copy(d_indices, d_idx_host)
        var out_elems = rows * NUM_HEADS * BRANCH_V_HEAD_DIM
        var out = ctx.enqueue_create_buffer[out_dtype](out_elems)

        var first = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
        var again = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
        var other = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
        var changed_rows = 0
        for variant in range(3):
            if variant == 2:
                for t in range(rows):
                    for j in range(TOPK):
                        d_idx_host[t * TOPK + j] = Int32(
                            (t % num_entries) * pages_per_entry * PAGE_SIZE
                            + (j * 6151 + t * 7 + 3) % cache_len
                        )
                ctx.enqueue_copy(d_indices, d_idx_host)
            var blocks_after = ctx.enqueue_create_host_buffer[dtype](
                num_rows * BRANCH_K_CACHE_DIM
            )
            ctx.enqueue_memset(out, -12345.0)
            _branch_call[dtype](
                ctx,
                num_entries,
                rows_per_request,
                blocks,
                cache_lengths,
                lut,
                d_indices,
                out,
                cache_len,
                num_entries * pages_per_entry,
                pages_per_entry,
            )
            if variant == 0:
                ctx.enqueue_copy(first, out)
                # Kept before the store of the next variant so only this
                # variant's writes are attributed.
                ctx.enqueue_copy(blocks_after, blocks)
                ctx.synchronize()
                for r in range(num_rows):
                    for d in range(BRANCH_K_CACHE_DIM):
                        if blocks_host[
                            r * BRANCH_K_CACHE_DIM + d
                        ].to_bits() != (
                            blocks_after[r * BRANCH_K_CACHE_DIM + d].to_bits()
                        ):
                            changed_rows += 1
                            break
                _ = blocks_after^
            elif variant == 1:
                ctx.enqueue_copy(again, out)
                _ = blocks_after^
            else:
                ctx.enqueue_copy(other, out)
                _ = blocks_after^
        ctx.synchronize()

        var peak = Float64(0)
        var nonfinite = 0
        var det_diff = 0
        var sel_diff = 0
        for i in range(out_elems):
            var a = Float64(first[i])
            var b = Float64(again[i])
            var c = Float64(other[i])
            if not isfinite(a) or not isfinite(b):
                nonfinite += 1
            else:
                peak = max(peak, abs(a))
            if a.to_bits() != b.to_bits():
                det_diff += 1
            if abs(a - c) > Float64(1e-3) * max(abs(a), Float64(1.0)):
                sel_diff += 1
        print(
            t"k31_branch_fp8_rows{rows_per_request}: peak={peak}"
            t" nonfinite={nonfinite} rerun_diffs={det_diff}"
            t" selection_diffs={sel_diff}/{out_elems}"
            t" store_rows={changed_rows}"
        )
        assert_true(
            nonfinite == 0, "the FP8-latent sparse branch went non-finite"
        )
        assert_true(peak > Float64(1e-3), "the branch output is degenerate")
        assert_true(det_diff == 0, "identical inputs gave different output")
        assert_true(sel_diff > 0, "the selection did not move the output")
        if rows_per_request == 1:
            # The fused store wrote the FP8 latent rows, not BF16-looking ones.
            assert_true(
                changed_rows > 0,
                "the fused latent store did not write the FP8 cache",
            )

        _ = d_indices^
        _ = out^
        _ = first^
        _ = again^
        _ = other^

    _ = blocks^
    _ = cache_lengths^
    _ = lut^


# The production row: 512 latent columns plus the 64-wide rope-shaped tail
# (identity-rotated under K3.1's NoPE), which the decode kernel attends over
# but does not write out. Numeric checks at this width complement the 512-wide
# cases above.
comptime PROD_K_CACHE_DIM = BRANCH_K_CACHE_DIM
comptime PROD_KV_LATENT_DIM = 512
comptime PROD_ROPE_DIM = PROD_K_CACHE_DIM - PROD_KV_LATENT_DIM
comptime ProdKVCache[dtype: DType] = PagedKVCacheCollection[
    dtype,
    KVCacheStaticParams(num_heads=1, head_size=PROD_K_CACHE_DIM, is_mla=True),
    PAGE_SIZE,
    MutAnyOrigin,
    ImmAnyOrigin,
    ImmAnyOrigin,
    MutAnyOrigin,
]


def _prod_reference_row[
    cache_dtype: DType, q_dtype: DType
](
    mut expected: HostBuffer[DType.float32],
    expected_base: Int,
    q: HostBuffer[q_dtype],
    blocks: HostBuffer[cache_dtype],
    indices: HostBuffer[DType.int32],
    indices_base: Int,
    num_valid: Int,
    q_base: Int,
    mut scores: HostBuffer[DType.float32],
    mut acc: HostBuffer[DType.float32],
):
    """One (token, head)'s attention over its selected rows, at 576/512."""
    for d in range(PROD_KV_LATENT_DIM):
        acc[d] = 0
    if num_valid == 0:
        for d in range(PROD_KV_LATENT_DIM):
            expected[expected_base + d] = 0
        return
    var max_score = Float32(-1e30)
    for j in range(num_valid):
        var base = Int(indices[indices_base + j]) * PROD_K_CACHE_DIM
        var dot = Float32(0)
        for d in range(PROD_K_CACHE_DIM):
            dot += (
                q[q_base + d].cast[DType.float32]()
                * blocks[base + d].cast[DType.float32]()
            )
        scores[j] = dot * SCALE
        max_score = max(max_score, scores[j])
    var denom = Float32(0)
    for j in range(num_valid):
        var p = exp(scores[j] - max_score)
        denom += p
        var base = Int(indices[indices_base + j]) * PROD_K_CACHE_DIM
        for d in range(PROD_KV_LATENT_DIM):
            acc[d] += p * blocks[base + d].cast[DType.float32]()
    for d in range(PROD_KV_LATENT_DIM):
        expected[expected_base + d] = acc[d] / denom


def _run_prod_leaf_case[
    cache_dtype: DType, q_dtype: DType
](name: String, ctx: DeviceContext) raises:
    """12 heads, the 576-wide served row, one token per entry.

    Compact the selection, then read the selected rows in place, at K3.1's
    production row width, against an fp32 reference built from the same cache
    bytes. `q_dtype` and `cache_dtype` must match:
    gfx950's MFMA has no mixed BF16 x FP8 form (the AMD decode kernel would
    fail to instantiate `mma` for `a=fp8, b=bf16`), so the served FP8 cell
    stages Q in FP8 rather than feeding BF16 Q to an FP8 leaf.
    """
    comptime out_dtype = DType.bfloat16
    comptime num_entries = 2
    var cache_lens: List[Int] = [900, 100]
    var max_cache_len = 0
    for b in range(num_entries):
        max_cache_len = max(max_cache_len, cache_lens[b])
    var num_rows = ceildiv(max_cache_len + 1, PAGE_SIZE) * PAGE_SIZE + PAGE_SIZE
    var num_pages = num_rows // PAGE_SIZE

    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](
        num_entries * TOPK
    )
    var selected = List[Bool](length=num_rows, fill=False)
    var valid = List[Int]()
    for b in range(num_entries):
        var visible = cache_lens[b] + 1
        var n = min(TOPK, visible)
        valid.append(n)
        for j in range(TOPK):
            var v = Int32(-1)
            if j < n:
                var row = (j * 7919 + b * 131 + 17) % visible
                selected[row] = True
                v = Int32(row)
            idx_host[b * TOPK + j] = v

    var blocks_host = ctx.enqueue_create_host_buffer[cache_dtype](
        num_rows * PROD_K_CACHE_DIM
    )
    for r in range(num_rows):
        var poisoned = not selected[r]
        for d in range(PROD_K_CACHE_DIM):
            var v = _real_value(r, d)
            if poisoned:
                v = v * POISON_SCALE
            blocks_host[r * PROD_K_CACHE_DIM + d] = cast_saturating[
                cache_dtype
            ](v)
    var blocks = ctx.enqueue_create_buffer[cache_dtype](
        num_rows * PROD_K_CACHE_DIM
    )
    ctx.enqueue_copy(blocks, blocks_host)

    var cache_lengths = _upload_cache_lengths(ctx, cache_lens)
    var lut = _identity_lut(ctx, num_entries, num_pages)
    var blocks_tt = TileTensor(
        blocks,
        row_major(
            Int64(num_pages),
            Idx[1],
            Int64(1),
            Idx[PAGE_SIZE],
            Idx[1],
            Idx[PROD_K_CACHE_DIM],
        ),
    )
    var kv_collection = ProdKVCache[cache_dtype](
        rebind[ProdKVCache[cache_dtype].blocks_tt_type](
            blocks_tt.as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths, row_major(Int64(num_entries)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut, row_major(Int64(num_entries), Int64(num_pages)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(1),
        UInt32(max_cache_len),
    )
    var k_cache = kv_collection.get_key_cache(0)

    var idx_device = ctx.enqueue_create_buffer[DType.int32](num_entries * TOPK)
    ctx.enqueue_copy(idx_device, idx_host)
    var topk_device = ctx.enqueue_create_buffer[DType.int32](num_entries)
    topk_device.enqueue_fill(Int32(TOPK))

    var q_elems = num_entries * NUM_HEADS * PROD_K_CACHE_DIM
    var q_host = ctx.enqueue_create_host_buffer[q_dtype](q_elems)
    for i in range(q_elems):
        q_host[i] = cast_saturating[q_dtype](_q_value(i))
    var q_device = ctx.enqueue_create_buffer[q_dtype](q_elems)
    ctx.enqueue_copy(q_device, q_host)
    var q_tt = TileTensor(
        q_device.unsafe_ptr(),
        row_major((num_entries, Idx[NUM_HEADS], Idx[PROD_K_CACHE_DIM])),
    )

    var out_elems = num_entries * NUM_HEADS * PROD_KV_LATENT_DIM
    var out = ctx.enqueue_create_buffer[out_dtype](out_elems)
    var out_tt = TileTensor(
        out.unsafe_ptr(),
        row_major((num_entries, Idx[NUM_HEADS], Idx[PROD_KV_LATENT_DIM])),
    )
    var scalar_args = ctx.enqueue_create_buffer[DType.int64](3)
    ctx.enqueue_memset(scalar_args, 0)
    var scalar_args_tt = TileTensor(scalar_args.unsafe_ptr(), row_major[3]())

    var expected = ctx.enqueue_create_host_buffer[DType.float32](out_elems)
    var scores = ctx.enqueue_create_host_buffer[DType.float32](TOPK)
    var acc = ctx.enqueue_create_host_buffer[DType.float32](PROD_KV_LATENT_DIM)
    for t in range(num_entries):
        for h in range(NUM_HEADS):
            _prod_reference_row[cache_dtype, q_dtype](
                expected,
                (t * NUM_HEADS + h) * PROD_KV_LATENT_DIM,
                q_host,
                blocks_host,
                idx_host,
                t * TOPK,
                valid[t],
                (t * NUM_HEADS + h) * PROD_K_CACHE_DIM,
                scores,
                acc,
            )

    var compact = ctx.enqueue_create_buffer[DType.int32](num_entries * TOPK)
    var valid_lengths = ctx.enqueue_create_buffer[DType.uint32](num_entries)
    var zero_row = ctx.enqueue_create_buffer[cache_dtype](PROD_K_CACHE_DIM)
    ctx.enqueue_memset(out, -12345.0)
    _amd_sparse_mla_bf16_rows[NUM_HEADS, PROD_K_CACHE_DIM, PROD_KV_LATENT_DIM](
        out_tt,
        q_tt,
        k_cache,
        idx_device.unsafe_ptr(),
        topk_device.unsafe_ptr(),
        TOPK,
        compact.unsafe_ptr().as_unsafe_any_origin(),
        valid_lengths.unsafe_ptr().as_unsafe_any_origin(),
        zero_row.unsafe_ptr().as_unsafe_any_origin(),
        SCALE,
        ctx,
        scalar_args_tt,
    )
    var out_host = ctx.enqueue_create_host_buffer[out_dtype](out_elems)
    ctx.enqueue_copy(out_host, out)
    ctx.synchronize()

    var max_err = Float64(0)
    var peak = Float64(0)
    var bad = 0
    for i in range(out_elems):
        var want = Float64(expected[i])
        var have = Float64(out_host[i].cast[DType.float64]())
        peak = max(peak, abs(want))
        var err = abs(have - want)
        if not (err <= ATOL + RTOL * abs(want)):
            bad += 1
        max_err = max(max_err, err) if err == err else Float64(1e300)
    print(
        t"{name}:"
        t" max_abs_err={max_err} peak={peak} mismatches={bad}/{out_elems}"
    )
    assert_true(peak > 0.01, "reference output is degenerate")
    assert_true(bad == 0, "the 576-wide arm disagrees with the reference")

    _ = blocks^
    _ = cache_lengths^
    _ = lut^
    _ = idx_device^
    _ = topk_device^
    _ = q_device^
    _ = out^
    _ = compact^
    _ = valid_lengths^
    _ = zero_row^
    _ = scalar_args^
    _ = scores^
    _ = acc^
    _ = kv_collection^


def main() raises:
    comptime if default_accelerator().is_amd_gpu():
        with DeviceContext() as ctx:
            # K3.1 decode, one token per sequence, 12 heads over a 512-wide
            # no-RoPE latent: an 8k, 32k and 128k cache plus a row shorter
            # than the selection.
            var cache_lens: List[Int] = [8191, 32767, 127999, 100]
            var full_topk = List[Int](length=4, fill=TOPK)
            _run_decode_case(
                "k31_decode_b4_topk2048", cache_lens, full_topk, False, ctx
            )
            # The same batch with per-token top-k counts shorter than the
            # stride: the slots past each count name poison rows and must stay
            # masked.
            var short_topk: List[Int] = [1500, 2048, 33, 1]
            _run_decode_case(
                "k31_decode_b4_short_topk", cache_lens, short_topk, True, ctx
            )
            # A batch of one at 128k: the single-request decode shape.
            _run_decode_case(
                "k31_decode_b1_topk2048", [127999], [TOPK], False, ctx
            )
            # Verify width: 96 query rows (4 requests x 24) over an 8k cache
            # and over a 128k one.
            _run_rows_case("k31_verify96_8k", 4, 24, 8191, ctx)
            _run_rows_case("k31_verify96_128k", 4, 24, 127999, ctx)
            # The cell K3.1 serves: BF16 absorb weights over a unit-scale FP8
            # latent, end to end through the branch.
            _run_branch_fp8_case(ctx)
            # The production 576-wide row, both cells: an all-FP8 QKV leaf
            # and the BF16 leaf. BF16 Q over an FP8 leaf is not a cell the AMD
            # MMA has (see the note above `_run_prod_leaf_case`).
            _run_prod_leaf_case[DType.float8_e4m3fn, DType.float8_e4m3fn](
                "k31_prod576_fp8", ctx
            )
            _run_prod_leaf_case[DType.bfloat16, DType.bfloat16](
                "k31_prod576_bf16", ctx
            )
            print("test_mla_k31_sparse_shapes_amd: ALL PASSED")
