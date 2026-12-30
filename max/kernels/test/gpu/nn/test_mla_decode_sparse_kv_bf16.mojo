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

"""Correctness tests for sparse MLA decode with BF16 Q and cache, which
run MLA_SM100_Decode_Sparse_QKV_FP8 (Layout G at up to 32 heads).

Covers bit-exact comparison against dense BF16 (`topk == cache_len`,
sequential page table); real sparse selection with NullMask and
CausalMask; multi-token Q (`q_max_seq_len > 1`); per-batch variable topk;
attention sinks; extra (always-attend) KV; and topk clamping when
`topk > cache_length + seq_len`.
"""

from std.math import ceildiv, exp
from std.random import randn, seed
from std.collections import OptionalReg
from std.sys import get_defined_int

from max.gpu.host import DeviceContext
from max.gpu.host.info import _is_sm10x_gpu
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from nn.attention.mha_mask import CausalMask, MHAMask, NullMask
from nn.attention.mha_utils import MHAConfig, NonNullPointer
from nn.attention.gpu.mla import SM100MLA, flare_mla_decoding
from nn.attention.gpu.nvidia.sm100.mla_decode_dispatch import (
    MLADispatchScalarArgs,
    compute_mla_dispatch_scalars,
)
from std.testing import assert_almost_equal, assert_equal
from std.utils.index import IndexList
from std.utils.numerics import isnan, min_or_neg_inf


# DeepSeek V3 MLA dims.
comptime Q_DEPTH = 576
comptime V_DEPTH = 512
comptime PAGE_SIZE = 128
comptime NUM_LAYERS = 1
comptime KV_NUM_HEADS = 1
comptime KV_HEAD_SIZE = Q_DEPTH


def run_bit_exact_vs_dense[
    q_type: DType,
    num_heads: Int,
](ctx: DeviceContext, batch_size: Int, cache_len: Int) raises:
    """Bit-exact comparison: sparse BF16 KV vs dense BF16 KV.

    Sparse `d_indices` enumerates rows 0..cache_len-1 in the same logical
    order dense reads them (the page table is sequential, so logical row i
    maps to physical row i, and `kv_lut.get_tma_row(i) == i`).
    """
    comptime q_max_seq_len = 1
    var num_keys = cache_len + q_max_seq_len
    var topk = num_keys  # full sparse fan-out (= cache_len + 1 token)

    print(
        t"BF16 sparse vs dense bit-exact: batch_size= {batch_size}  cache_len="
        t" {cache_len}  topk= {topk}  num_heads= {num_heads}"
    )

    seed(0xC0FFEE)
    comptime scale = Float32(0.125)

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    comptime kv_dim2 = 1

    var pages_per_batch = ceildiv(num_keys, PAGE_SIZE)
    var total_pages = batch_size * pages_per_batch
    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    randn(
        blocks_host.as_span(),
        mean=0.0,
        standard_deviation=0.5,
    )

    # Sequential page table: lookup[b * pages_per_batch + p] = b * pages_per_batch + p.
    # With this, dense `kv_lut.populate(batch_idx, base_row)` produces
    # physical_block = base_row // PAGE_SIZE + b * pages_per_batch, i.e. rows
    # 0..num_keys-1 in order. The sparse encoded index for token t is
    # `physical_block * PAGE_SIZE + tok_in_page`, so the sparse TMA row sequence
    # is the same.
    var lut_size = batch_size * pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for bi in range(batch_size):
        for p in range(pages_per_batch):
            lookup_table_host[bi * pages_per_batch + p] = UInt32(
                bi * pages_per_batch + p
            )

    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_len)

    # Q: [batch_size * q_max_seq_len, num_heads, Q_DEPTH] (ragged with
    # row_offsets = i * q_max_seq_len).
    var q_size = batch_size * q_max_seq_len * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)

    # Sparse indices enumerate rows 0..num_keys-1 in order.
    # `physical_block * PAGE_SIZE + tok_in_page` with the identity page table
    # collapses to just `t` (since physical_block == logical_block).
    var total_indices = batch_size * topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for bi in range(batch_size):
        for i in range(topk):
            # logical token i; identity page table -> physical_block == logical_block.
            var page_idx, tok_in_page = divmod(i, PAGE_SIZE)
            var block_id = Int(
                lookup_table_host[bi * pages_per_batch + page_idx]
            )
            h_indices[bi * topk + i] = Int32(block_id * PAGE_SIZE + tok_in_page)

    # Device buffers (KV blocks are shared between the two runs).
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)

    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)

    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)

    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)

    var out_dense = ctx.enqueue_create_buffer[q_type](
        batch_size * q_max_seq_len * num_heads * V_DEPTH
    )
    var out_sparse = ctx.enqueue_create_buffer[q_type](
        batch_size * q_max_seq_len * num_heads * V_DEPTH
    )

    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)

    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )

    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )

    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(pages_per_batch)),
    )

    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(cache_len),
    )

    var kv_cache = kv_collection.get_key_cache(0)

    var total_q_tokens = batch_size * q_max_seq_len
    var q_tt = TileTensor(
        q_device, row_major(total_q_tokens, Idx[num_heads], Idx[Q_DEPTH])
    )
    var out_dense_tt = TileTensor(
        out_dense,
        row_major(total_q_tokens, Idx[num_heads], Idx[V_DEPTH]),
    )
    var out_sparse_tt = TileTensor(
        out_sparse,
        row_major(total_q_tokens, Idx[num_heads], Idx[V_DEPTH]),
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i * q_max_seq_len)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args_dense = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](batch_size, cache_len, q_max_seq_len, ctx)
    var scalar_args_dense_tt = mla_args_dense.gpu_tile_tensor()

    # sparse_max_topk shrink is now derived inside mla_decode_sm100_dispatch
    # from indices_stride, so it's no longer passed at host-side projection.
    var mla_args_sparse = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](batch_size, cache_len, q_max_seq_len, ctx)
    var scalar_args_sparse_tt = mla_args_sparse.gpu_tile_tensor()

    # Sparse picks its split from its own cost record; bit-exactness needs
    # the dense split, since the reduction order follows it.
    comptime sm_count = ctx.default_device_info.sm_count
    var num_partitions = compute_mla_dispatch_scalars[
        num_heads=num_heads, is_fp8_kv=False, half_sms=sm_count // 2
    ](batch_size, cache_len, q_max_seq_len, sm_count)[2]

    print("  Launching dense BF16 MLA decode (reference)...")
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        kernels=SM100MLA,
    ](
        out_dense_tt,
        q_tt,
        kv_cache,
        NullMask(),
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_dense_tt,
    )
    ctx.synchronize()

    print("  Launching sparse BF16 MLA decode...")
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        sparse=True,
        kernels=SM100MLA,
    ](
        out_sparse_tt,
        q_tt,
        kv_cache,
        NullMask(),
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_sparse_tt,
        num_partitions_in=num_partitions,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            d_indices_device.unsafe_ptr()
        ),
        indices_stride=topk,
    )
    ctx.synchronize()

    var out_dense_host = ctx.enqueue_create_host_buffer[q_type](
        batch_size * q_max_seq_len * num_heads * V_DEPTH
    )
    var out_sparse_host = ctx.enqueue_create_host_buffer[q_type](
        batch_size * q_max_seq_len * num_heads * V_DEPTH
    )
    ctx.enqueue_copy(out_dense_host, out_dense)
    ctx.enqueue_copy(out_sparse_host, out_sparse)
    ctx.synchronize()

    var mismatches = 0
    for i in range(batch_size * q_max_seq_len * num_heads * V_DEPTH):
        var d = out_dense_host[i]
        var s = out_sparse_host[i]
        if d != s:
            mismatches += 1
            if mismatches <= 5:
                print(t"  mismatch idx= {i}  dense= {d}  sparse= {s}")

    if mismatches > 0:
        print("  FAILED: ", mismatches, "bit-exact mismatches")
        raise Error("sparse BF16 KV output does not match dense BF16")
    # Defensive assert (mismatch count would already have raised).
    assert_equal(mismatches, 0)
    print("  PASSED: outputs are bit-exact")

    _ = mla_args_dense
    _ = mla_args_sparse
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_dense
    _ = out_sparse
    _ = d_indices_device
    _ = row_offsets_device


# ===-----------------------------------------------------------------------===#
# Helpers for sparse-with-tolerance tests
# ===-----------------------------------------------------------------------===#


def _gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:
        var t = y
        y = x % y
        x = t
    return x


def _coprime_multiplier(n: Int) -> Int:
    if n <= 1:
        return 1
    if _gcd(3, n) == 1:
        return 3
    if _gcd(5, n) == 1:
        return 5
    if _gcd(7, n) == 1:
        return 7
    if _gcd(11, n) == 1:
        return 11
    return 13


def host_reference_varkeys[
    q_type: DType,
](
    q_ptr: Pointer[Scalar[q_type], _],
    k_ptr: Pointer[Scalar[q_type], _],
    output_ptr: MutPointer[Scalar[q_type], _],
    batch_size: Int,
    num_heads: Int,
    num_keys_per_batch: List[Int],
    depth: Int,
    v_depth: Int,
    scale: Float32,
):
    """CPU reference for variable-length per-batch sparse attention."""
    var k_offsets = List(length=batch_size, fill=Int(0))
    var running = 0
    for b in range(batch_size):
        k_offsets[b] = running
        running += num_keys_per_batch[b] * depth

    for b in range(batch_size):
        var num_keys = num_keys_per_batch[b]
        var k_base_offset = k_offsets[b]
        for h in range(num_heads):
            var q_base = b * num_heads * depth + h * depth
            var max_s = Float64(min_or_neg_inf[.float32]())
            var s_buf = List(length=num_keys, fill=Float64(0))
            for k in range(num_keys):
                var k_base = k_base_offset + k * depth
                var dot = Float64(0)
                for d in range(depth):
                    dot += (
                        q_ptr.unsafe_offset(q_base + d)[].cast[.float64]()
                        * k_ptr.unsafe_offset(k_base + d)[].cast[.float64]()
                    )
                s_buf[k] = dot * Float64(scale)
                if s_buf[k] > max_s:
                    max_s = s_buf[k]

            var sum_exp = Float64(0)
            for k in range(num_keys):
                s_buf[k] = exp(s_buf[k] - max_s)
                sum_exp += s_buf[k]
            for k in range(num_keys):
                s_buf[k] = s_buf[k] / sum_exp

            var o_base = b * num_heads * v_depth + h * v_depth
            for d in range(v_depth):
                var acc = Float64(0)
                for k in range(num_keys):
                    var k_base = k_base_offset + k * depth
                    acc += (
                        s_buf[k]
                        * k_ptr.unsafe_offset(k_base + d)[].cast[.float64]()
                    )
                output_ptr.unsafe_offset(o_base + d)[] = acc.cast[q_type]()
            _ = s_buf^
    _ = k_offsets^


def host_reference_with_attn_sink[
    q_type: DType,
](
    q_ptr: Pointer[Scalar[q_type], _],
    k_ptr: Pointer[Scalar[q_type], _],
    output_ptr: MutPointer[Scalar[q_type], _],
    attn_sink_host: Pointer[Float32, _],
    batch_size: Int,
    num_heads: Int,
    num_keys: Int,
    depth: Int,
    v_depth: Int,
    scale: Float32,
):
    """CPU reference with attn_sink correction (natural log domain)."""
    for b in range(batch_size):
        for h in range(num_heads):
            var q_base = b * num_heads * depth + h * depth
            var max_s = Float64(min_or_neg_inf[.float32]())
            var s_buf = List(length=num_keys, fill=Float64(0))
            for k in range(num_keys):
                var k_base = b * num_keys * depth + k * depth
                var dot = Float64(0)
                for d in range(depth):
                    dot += (
                        q_ptr.unsafe_offset(q_base + d)[].cast[.float64]()
                        * k_ptr.unsafe_offset(k_base + d)[].cast[.float64]()
                    )
                s_buf[k] = dot * Float64(scale)
                if s_buf[k] > max_s:
                    max_s = s_buf[k]

            var attn_sink_val = Float64(attn_sink_host.unsafe_offset(h)[])
            if attn_sink_val > max_s:
                max_s = attn_sink_val

            var sum_exp = Float64(0)
            for k in range(num_keys):
                s_buf[k] = exp(s_buf[k] - max_s)
                sum_exp += s_buf[k]
            sum_exp += exp(attn_sink_val - max_s)

            for k in range(num_keys):
                s_buf[k] = s_buf[k] / sum_exp

            var o_base = b * num_heads * v_depth + h * v_depth
            for d in range(v_depth):
                var acc = Float64(0)
                for k in range(num_keys):
                    var k_base = b * num_keys * depth + k * depth
                    acc += (
                        s_buf[k]
                        * k_ptr.unsafe_offset(k_base + d)[].cast[.float64]()
                    )
                output_ptr.unsafe_offset(o_base + d)[] = acc.cast[q_type]()
            _ = s_buf^


# ===-----------------------------------------------------------------------===#
# Sparse selection (topk < cache_len), NullMask / CausalMask, spec decode.
# ===-----------------------------------------------------------------------===#


comptime BREAK_MUST_PASS = 0
comptime BREAK_MUST_FAIL = 1
# Pair tile of the BF16 h=128 CTA pair: the leader's keys are slots [0, 32)
# of every 64-slot tile, the follower's [32, 64).
comptime PAIR_TILE = 64


def _is_pad_slot(slot: Int, logical_pad: Int, logical_pad_half: Int) -> Bool:
    """Whether a logical cell's slot carries the -1 padding index."""
    return (
        logical_pad != 0
        and slot % logical_pad == logical_pad - 1
        and (
            logical_pad_half < 0
            or (slot % PAIR_TILE) // (PAIR_TILE // 2) == logical_pad_half
        )
    )


def _check_outcome(
    name: StringLiteral,
    bad: Int,
    nan_count: Int,
    max_err: Float64,
    total_checked: Int,
    break_expect: Int,
) raises:
    """Raises unless the cell's outcome is the one `break_expect` names.

    A negative-control cell (`BREAK_MUST_FAIL`) must see an element outside
    tolerance; every other cell must see none.
    """
    if break_expect == BREAK_MUST_FAIL:
        if bad == 0:
            print("  UNEXPECTED_PASS:", name, " max_err=", max_err)
            raise Error("negative-control cell passed")
        print("  EXPECTED_FAIL:", name, " bad=", bad, " max_err=", max_err)
        return
    if nan_count > 0:
        print("  FAILED: ", nan_count, "NaN values in output")
        raise Error("NaN in kernel output")
    if bad > 0:
        print("  FAILED:", name, " bad=", bad, " max_err=", max_err)
        raise Error("sparse BF16 decode mismatch")
    print(
        "  PASSED: max_err=",
        max_err,
        " checked=",
        total_checked,
        " elements",
    )


def run_test_sparse_kv_bf16[
    q_type: DType,
    num_heads: Int,
    use_causal: Bool = False,
    # Pass token positions and let the kernel decode them through the page
    # table (the graph-op path) instead of precomputed physical rows.
    logical: Bool = False,
    # Width of the KV row and the absorbed Q as the model stores them: 576
    # with the rotary tail, 512 for a NoPE model.
    row_depth: Int = Q_DEPTH,
](
    name: StringLiteral,
    batch_size: Int,
    cache_len: Int,
    ctx: DeviceContext,
    topk: Int,
    q_max_seq_len: Int = 1,
    forced_np: Int = 0,
    # Causal logical cells only: every `logical_pad`-th slot's logical index
    # is -1 (padding), which the kernel must mask.
    logical_pad: Int = 0,
    # Restricts that padding to one half of every pair tile
    # (`_is_pad_slot`); -1 pads both.
    logical_pad_half: Int = -1,
    break_expect: Int = BREAK_MUST_PASS,
) raises:
    print(
        t"test: {name}  batch_size: {batch_size}  cache_len: {cache_len} "
        t" num_heads: {num_heads}  topk: {topk}  q_max_seq_len:"
        t" {q_max_seq_len}  causal: {use_causal}"
    )

    if logical_pad != 0 and not (logical and use_causal):
        raise Error("logical_pad needs a causal logical cell")
    var num_keys = cache_len + q_max_seq_len
    var total_q_tokens = batch_size * q_max_seq_len
    comptime scale = Float32(0.125)

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=row_depth, is_mla=True
    )
    comptime kv_dim2 = 1

    var total_pages = batch_size * ceildiv(num_keys, PAGE_SIZE)
    var max_pages_per_batch = ceildiv(num_keys, PAGE_SIZE)

    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    for i in range(block_elems):
        blocks_host[i] = Scalar[q_type](0)

    var k_total = batch_size * num_keys * row_depth
    var k_host = ctx.enqueue_create_host_buffer[q_type](k_total)
    randn(
        k_host.as_span(),
        mean=0.0,
        standard_deviation=0.5,
    )

    var tok_stride = kv_params.head_size

    # Build shuffled page table so gather4 exercises scatter.
    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for i in range(lut_size):
        lookup_table_host[i] = UInt32(0)
    var page_offset = 0
    for bi in range(batch_size):
        var np = ceildiv(num_keys, PAGE_SIZE)
        var mult = _coprime_multiplier(np)
        for p in range(np):
            var shuffled_p = (p * mult + 1) % np
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                page_offset + shuffled_p
            )
        page_offset += np

    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_len)

    # Fill KV cache from k_host (BF16 — no quantization).
    var page_stride_elems = (
        kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )
    for bi in range(batch_size):
        for t in range(num_keys):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var block_id = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            var base = block_id * page_stride_elems + tok_in_page * tok_stride
            var k_base = bi * num_keys * row_depth + t * row_depth
            for d in range(row_depth):
                blocks_host[base + d] = k_host[k_base + d]

    # Select topk unique tokens PER QUERY TOKEN via deterministic permutation.
    #
    # The sparse decode kernel gathers d_indices per query token, keyed by the
    # global query-token index g = batch * q_max_seq_len + s. To actually
    # exercise that (and catch a regression to per-batch gather), give each
    # query token a DISTINCT top-k set: a per-token rotation `+ s` shifts the
    # selected positions per query token. Because `mult` is coprime to
    # num_keys and topk <= num_keys, each token's set stays internally unique
    # while differing across query tokens, so a kernel that read the wrong
    # token's indices would pick different keys and fail.
    var selected_tokens = List(length=total_q_tokens * topk, fill=Int(0))
    var mult = _coprime_multiplier(num_keys)
    for bi in range(batch_size):
        for s in range(q_max_seq_len):
            var g = bi * q_max_seq_len + s
            for i in range(topk):
                selected_tokens[g * topk + i] = (i * mult + 1 + s) % num_keys

    # Build sparse reference K buffer [total_q_tokens, topk, row_depth] — one
    # selected-key set per query token.
    var k_sparse_ref_size = total_q_tokens * topk * row_depth
    var k_sparse_ref = ctx.enqueue_create_host_buffer[q_type](k_sparse_ref_size)
    for bi in range(batch_size):
        for s in range(q_max_seq_len):
            var g = bi * q_max_seq_len + s
            for i in range(topk):
                var t = selected_tokens[g * topk + i]
                var src_base = bi * num_keys * row_depth + t * row_depth
                var dst_base = g * topk * row_depth + i * row_depth
                for d in range(row_depth):
                    k_sparse_ref[dst_base + d] = k_host[src_base + d]

    var q_size = batch_size * q_max_seq_len * num_heads * row_depth
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)

    var out_size = batch_size * q_max_seq_len * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)

    if use_causal:
        # Causal sparse reference: per (q_token s) only attend to selected
        # tokens whose logical position < cache_len + s + 1.
        for b in range(batch_size):
            for s in range(q_max_seq_len):
                var g = b * q_max_seq_len + s
                var causal_limit = cache_len + s + 1
                for h in range(num_heads):
                    var q_base = (
                        b * q_max_seq_len * num_heads * row_depth
                        + s * num_heads * row_depth
                        + h * row_depth
                    )
                    var max_s = Float64(min_or_neg_inf[.float32]())
                    var s_buf = List(length=topk, fill=Float64(0))
                    var valid = List(length=topk, fill=False)
                    for i in range(topk):
                        var tok = selected_tokens[g * topk + i]
                        if tok >= causal_limit or _is_pad_slot(
                            i, logical_pad, logical_pad_half
                        ):
                            valid[i] = False
                            s_buf[i] = Float64(min_or_neg_inf[.float32]())
                            continue
                        valid[i] = True
                        var k_base = g * topk * row_depth + i * row_depth
                        var dot = Float64(0)
                        for d in range(row_depth):
                            dot += (
                                q_host[q_base + d].cast[.float64]()
                                * k_sparse_ref[k_base + d].cast[.float64]()
                            )
                        s_buf[i] = dot * Float64(scale)
                        if s_buf[i] > max_s:
                            max_s = s_buf[i]

                    var sum_exp = Float64(0)
                    for i in range(topk):
                        if not valid[i]:
                            s_buf[i] = Float64(0)
                            continue
                        s_buf[i] = exp(s_buf[i] - max_s)
                        sum_exp += s_buf[i]
                    if sum_exp > Float64(0):
                        for i in range(topk):
                            if valid[i]:
                                s_buf[i] = s_buf[i] / sum_exp

                    var o_base = (
                        b * q_max_seq_len * num_heads * V_DEPTH
                        + s * num_heads * V_DEPTH
                        + h * V_DEPTH
                    )
                    for d in range(V_DEPTH):
                        var acc = Float64(0)
                        for i in range(topk):
                            if not valid[i]:
                                continue
                            var k_base = g * topk * row_depth + i * row_depth
                            acc += (
                                s_buf[i]
                                * k_sparse_ref[k_base + d].cast[.float64]()
                            )
                        ref_host[o_base + d] = acc.cast[q_type]()
                    _ = valid^
                    _ = s_buf^
    else:
        # Non-causal reference. Each query token attends to its OWN top-k set
        # (k_sparse_ref is laid out [total_q_tokens, topk, row_depth]), so we
        # cannot use the shared-key host_reference helper here.
        for b in range(batch_size):
            for s in range(q_max_seq_len):
                var g = b * q_max_seq_len + s
                for h in range(num_heads):
                    var q_base = (
                        b * q_max_seq_len * num_heads * row_depth
                        + s * num_heads * row_depth
                        + h * row_depth
                    )
                    var max_s = Float64(min_or_neg_inf[.float32]())
                    var s_buf = List(length=topk, fill=Float64(0))
                    for i in range(topk):
                        var k_base = g * topk * row_depth + i * row_depth
                        var dot = Float64(0)
                        for d in range(row_depth):
                            dot += (
                                q_host[q_base + d].cast[.float64]()
                                * k_sparse_ref[k_base + d].cast[.float64]()
                            )
                        s_buf[i] = dot * Float64(scale)
                        if s_buf[i] > max_s:
                            max_s = s_buf[i]

                    var sum_exp = Float64(0)
                    for i in range(topk):
                        s_buf[i] = exp(s_buf[i] - max_s)
                        sum_exp += s_buf[i]
                    for i in range(topk):
                        s_buf[i] = s_buf[i] / sum_exp

                    var o_base = (
                        b * q_max_seq_len * num_heads * V_DEPTH
                        + s * num_heads * V_DEPTH
                        + h * V_DEPTH
                    )
                    for d in range(V_DEPTH):
                        var acc = Float64(0)
                        for i in range(topk):
                            var k_base = g * topk * row_depth + i * row_depth
                            acc += (
                                s_buf[i]
                                * k_sparse_ref[k_base + d].cast[.float64]()
                            )
                        ref_host[o_base + d] = acc.cast[q_type]()
                    _ = s_buf^

    # Device uploads.
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)

    # Build d_indices, laid out [total_q_tokens, topk]. The sparse decode
    # kernel gathers per query token (global index g = batch * q_max_seq_len
    # + s), each row using that token's own selected_tokens set.
    var total_indices = total_q_tokens * topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for bi in range(batch_size):
        for s in range(q_max_seq_len):
            var g = bi * q_max_seq_len + s
            for i in range(topk):
                var t = selected_tokens[g * topk + i]
                comptime if logical:
                    h_indices[g * topk + i] = Int32(t)
                else:
                    var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
                    var block_id = Int(
                        lookup_table_host[bi * max_pages_per_batch + page_idx]
                    )
                    h_indices[g * topk + i] = Int32(
                        block_id * PAGE_SIZE + tok_in_page
                    )
    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)
    # Logical positions for the causal mask, with -1 at the padding slots.
    var h_logical = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for idx in range(total_indices):
        h_logical[idx] = Int32(selected_tokens[idx])
        if _is_pad_slot(idx % topk, logical_pad, logical_pad_half):
            h_logical[idx] = -1
    var logical_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(logical_device, h_logical)

    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )

    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)

    var q_tt = TileTensor(
        q_device, row_major(total_q_tokens, Idx[num_heads], Idx[row_depth])
    )
    var out_tt = TileTensor(
        out_device,
        row_major(total_q_tokens, Idx[num_heads], Idx[V_DEPTH]),
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i * q_max_seq_len)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](batch_size, cache_len, q_max_seq_len, ctx)
    var scalar_args_buf_tt = mla_args.gpu_tile_tensor()

    var indices_stride = topk
    var np_ovr = Optional[Int](forced_np) if forced_np > 0 else Optional[Int](
        None
    )
    var logical_ptr: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None
    if logical_pad != 0:
        logical_ptr = rebind[MutPointer[Int32, MutAnyOrigin]](
            logical_device.unsafe_ptr()
        )
    print(
        "  Launching MLA sparse KV_BF16 decode... topk=",
        topk,
        " num_keys=",
        num_keys,
    )

    comptime if use_causal:
        flare_mla_decoding[
            rank=3,
            config=MHAConfig[q_type](num_heads, row_depth),
            ragged=True,
            sparse=True,
            physical_indices=not logical,
            kernels=SM100MLA,
        ](
            out_tt,
            q_tt,
            kv_cache,
            CausalMask(),
            row_offsets_tt,
            scale,
            ctx,
            scalar_args_buf_tt,
            d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
                d_indices_device.unsafe_ptr()
            ),
            indices_stride=indices_stride,
            num_partitions_in=np_ovr,
            logical_indices=logical_ptr,
        )
    else:
        flare_mla_decoding[
            rank=3,
            config=MHAConfig[q_type](num_heads, row_depth),
            ragged=True,
            sparse=True,
            physical_indices=not logical,
            kernels=SM100MLA,
        ](
            out_tt,
            q_tt,
            kv_cache,
            NullMask(),
            row_offsets_tt,
            scale,
            ctx,
            scalar_args_buf_tt,
            d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
                d_indices_device.unsafe_ptr()
            ),
            indices_stride=indices_stride,
            num_partitions_in=np_ovr,
            logical_indices=logical_ptr,
        )
    ctx.synchronize()

    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    var rtol = Float64(5e-3)
    var atol = Float64(5e-3)
    var max_err = Float64(0)
    var nan_count = 0
    var total_checked = 0
    var large_errs = 0
    for b in range(batch_size):
        for s in range(q_max_seq_len):
            for h in range(num_heads):
                for d in range(V_DEPTH):
                    var idx = (
                        b * q_max_seq_len * num_heads * V_DEPTH
                        + s * num_heads * V_DEPTH
                        + h * V_DEPTH
                        + d
                    )
                    var ref_val = ref_host[idx].cast[.float64]()
                    var actual_val = out_host[idx].cast[.float64]()
                    if isnan(actual_val):
                        nan_count += 1
                        if nan_count <= 5:
                            print(t"  NaN at b= {b}  s= {s}  h= {h}  d= {d}")
                        continue
                    var err = abs(actual_val - ref_val)
                    if err > max_err:
                        max_err = err
                    total_checked += 1
                    if err > 1e-2:
                        large_errs += 1
                    if err > 1e-2 and large_errs <= 5:
                        print(
                            t"  large err b= {b}  s= {s}  h= {h}  d= {d}  got="
                            t" {actual_val}  ref= {ref_val}  err= {err}"
                        )

    var bad = nan_count
    for b in range(batch_size):
        for s in range(q_max_seq_len):
            for h in range(num_heads):
                for d in range(V_DEPTH):
                    var idx = (
                        b * q_max_seq_len * num_heads * V_DEPTH
                        + s * num_heads * V_DEPTH
                        + h * V_DEPTH
                        + d
                    )
                    var ref_val = ref_host[idx].cast[.float64]()
                    var actual_val = out_host[idx].cast[.float64]()
                    if not isnan(actual_val) and abs(
                        actual_val - ref_val
                    ) > atol + rtol * abs(ref_val):
                        bad += 1
    _check_outcome(name, bad, nan_count, max_err, total_checked, break_expect)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = logical_device
    _ = row_offsets_device
    _ = selected_tokens^


# ===-----------------------------------------------------------------------===#
# -1 slots inside a row's causal read range (a top-k plus appended keys).
# ===-----------------------------------------------------------------------===#


def run_test_sparse_kv_bf16_row_padding[
    num_heads: Int,
    stated_lengths: Bool = False,
    break_expect: Int = BREAK_MUST_PASS,
](
    name: StringLiteral,
    batch_size: Int,
    cache_len: Int,
    ctx: DeviceContext,
    topk: Int,
    indices_stride: Int,
    q_max_seq_len: Int,
) raises:
    """Row `s` holds a top-k of the cache, then keys `cache_len .. + s`, then
    `-1` up to a stride wider than the top-k.

    A drafter extending the target's top-k with its own block writes such
    rows. Past `topk` tokens of context the causal horizon covers every slot,
    so the `-1` slots lie inside the read range and must be masked: a `-1`
    gathers a zero row, which would score as a key. `stated_lengths` passes
    each sequence's last-row length, which the decode branch applies to every
    row of the sequence, so the earlier rows still read `-1` slots.
    """
    comptime q_type = DType.bfloat16
    comptime scale = Float32(0.125)
    print(
        t"test: {name}  batch_size: {batch_size}  cache_len: {cache_len} "
        t" num_heads: {num_heads}  topk: {topk}  stride: {indices_stride} "
        t" q_max_seq_len: {q_max_seq_len}"
    )
    var num_keys = cache_len + q_max_seq_len
    var total_q_tokens = batch_size * q_max_seq_len
    var hist = min(topk, cache_len)
    if hist + q_max_seq_len > indices_stride:
        raise Error("rows overflow the stride")

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    var max_pages_per_batch = ceildiv(num_keys, PAGE_SIZE)
    var total_pages = batch_size * max_pages_per_batch
    var page_stride_elems = PAGE_SIZE * KV_HEAD_SIZE
    var block_elems = total_pages * page_stride_elems

    var k_host = ctx.enqueue_create_host_buffer[q_type](
        batch_size * num_keys * KV_HEAD_SIZE
    )
    # Keys of mean 1 make the output about 1, so a scored zero row shows as
    # a uniform shrink of each row rather than noise below the tolerance.
    randn(k_host.as_span(), mean=1.0, standard_deviation=0.5)
    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    var mult = _coprime_multiplier(max_pages_per_batch)
    for bi in range(batch_size):
        for p in range(max_pages_per_batch):
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                bi * max_pages_per_batch + (p * mult + 1) % max_pages_per_batch
            )
        for t in range(num_keys):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var base = (
                Int(lookup_table_host[bi * max_pages_per_batch + page_idx])
                * page_stride_elems
                + tok_in_page * KV_HEAD_SIZE
            )
            for d in range(KV_HEAD_SIZE):
                blocks_host[base + d] = k_host[
                    (bi * num_keys + t) * KV_HEAD_SIZE + d
                ]
    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_len)

    # Logical keys of each row, then its physical indices padded with -1.
    var sel_mult = _coprime_multiplier(cache_len)
    var row_keys = List[List[Int]]()
    var h_indices = ctx.enqueue_create_host_buffer[.int32](
        total_q_tokens * indices_stride
    )
    for bi in range(batch_size):
        for s in range(q_max_seq_len):
            var keys = List[Int]()
            for i in range(hist):
                keys.append((i * sel_mult + 1 + bi) % cache_len)
            for j in range(s + 1):
                keys.append(cache_len + j)
            var g = bi * q_max_seq_len + s
            for i in range(indices_stride):
                var idx = Int32(-1)
                if i < len(keys):
                    var page_idx, tok_in_page = divmod(keys[i], PAGE_SIZE)
                    idx = Int32(
                        Int(
                            lookup_table_host[
                                bi * max_pages_per_batch + page_idx
                            ]
                        )
                        * PAGE_SIZE
                        + tok_in_page
                    )
                h_indices[g * indices_stride + i] = idx
            row_keys.append(keys^)

    var q_size = total_q_tokens * num_heads * KV_HEAD_SIZE
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.2)

    var out_size = total_q_tokens * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    for bi in range(batch_size):
        for s in range(q_max_seq_len):
            var g = bi * q_max_seq_len + s
            var n = len(row_keys[g])
            for h in range(num_heads):
                var q_base = (g * num_heads + h) * KV_HEAD_SIZE
                var p = List(length=n, fill=Float64(0))
                var max_s = Float64(min_or_neg_inf[.float32]())
                for i in range(n):
                    var k_base = (bi * num_keys + row_keys[g][i]) * KV_HEAD_SIZE
                    var dot = Float64(0)
                    for d in range(KV_HEAD_SIZE):
                        dot += (
                            q_host[q_base + d].cast[.float64]()
                            * k_host[k_base + d].cast[.float64]()
                        )
                    p[i] = dot * Float64(scale)
                    max_s = max(max_s, p[i])
                var sum_exp = Float64(0)
                for i in range(n):
                    p[i] = exp(p[i] - max_s)
                    sum_exp += p[i]
                var o_base = (g * num_heads + h) * V_DEPTH
                for d in range(V_DEPTH):
                    var acc = Float64(0)
                    for i in range(n):
                        acc += (
                            p[i]
                            * k_host[
                                (bi * num_keys + row_keys[g][i]) * KV_HEAD_SIZE
                                + d
                            ].cast[.float64]()
                        )
                    ref_host[o_base + d] = (acc / sum_exp).cast[q_type]()

    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)
    var d_indices_device = ctx.enqueue_create_buffer[.int32](
        total_q_tokens * indices_stride
    )
    ctx.enqueue_copy(d_indices_device, h_indices)
    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i * q_max_seq_len)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    var lengths_host = ctx.enqueue_create_host_buffer[.int32](batch_size)
    for i in range(batch_size):
        lengths_host[i] = Int32(hist + q_max_seq_len)
    var lengths_device = ctx.enqueue_create_buffer[.int32](batch_size)
    ctx.enqueue_copy(lengths_device, lengths_host)
    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(total_pages),
            Idx[1],
            Int64(NUM_LAYERS),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )
    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(cache_len),
    )
    var q_tt = TileTensor(
        q_device, row_major(total_q_tokens, Idx[num_heads], Idx[KV_HEAD_SIZE])
    )
    var out_tt = TileTensor(
        out_device, row_major(total_q_tokens, Idx[num_heads], Idx[V_DEPTH])
    )
    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )
    var mla_args = MLADispatchScalarArgs[num_heads=num_heads, is_fp8_kv=False](
        batch_size, cache_len, q_max_seq_len, ctx
    )
    var d_indices = rebind[MutPointer[Int32, MutAnyOrigin]](
        d_indices_device.unsafe_ptr()
    )
    comptime config = MHAConfig[q_type](num_heads, KV_HEAD_SIZE)
    comptime if stated_lengths:
        flare_mla_decoding[
            rank=3, config=config, ragged=True, sparse=True, kernels=SM100MLA
        ](
            out_tt,
            q_tt,
            kv_collection.get_key_cache(0),
            CausalMask(),
            row_offsets_tt,
            scale,
            ctx,
            mla_args.gpu_tile_tensor(),
            d_indices=d_indices,
            indices_stride=indices_stride,
            topk_lengths=NonNullPointer[DType.int32](lengths_device),
        )
    else:
        flare_mla_decoding[
            rank=3, config=config, ragged=True, sparse=True, kernels=SM100MLA
        ](
            out_tt,
            q_tt,
            kv_collection.get_key_cache(0),
            CausalMask(),
            row_offsets_tt,
            scale,
            ctx,
            mla_args.gpu_tile_tensor(),
            d_indices=d_indices,
            indices_stride=indices_stride,
        )
    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    # Each scored zero row shrinks a row by ~4e-4: below a BF16 element's
    # rounding, but three of them pass the row mean's bound.
    var max_err = Float64(0)
    var max_shrink = Float64(0)
    var nan_count = 0
    var bad = 0
    for r in range(total_q_tokens * num_heads):
        var out_sum = Float64(0)
        var ref_sum = Float64(0)
        for d in range(V_DEPTH):
            var ref_val = ref_host[r * V_DEPTH + d].cast[.float64]()
            var actual_val = out_host[r * V_DEPTH + d].cast[.float64]()
            if isnan(actual_val):
                nan_count += 1
                continue
            var err = abs(actual_val - ref_val)
            max_err = max(max_err, err)
            if err > 5e-3 + 5e-3 * abs(ref_val):
                bad += 1
            out_sum += actual_val
            ref_sum += ref_val
        var shrink = abs(out_sum / ref_sum - 1)
        max_shrink = max(max_shrink, shrink)
        if shrink > 1e-3:
            bad += 1
    print("  max row-mean deviation:", max_shrink)
    _check_outcome(name, bad, nan_count, max_err, out_size, break_expect)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = row_offsets_device
    _ = lengths_device
    _ = row_keys^


# ===-----------------------------------------------------------------------===#
# Variable per-batch topk (has_variable_topk).
# ===-----------------------------------------------------------------------===#


def run_test_sparse_kv_bf16_variable_topk[
    q_type: DType,
    num_heads: Int,
](
    name: StringLiteral,
    cache_lengths: List[Int],
    topk_per_batch: List[Int],
    ctx: DeviceContext,
) raises:
    var batch_size = len(cache_lengths)
    comptime q_max_seq_len = 1
    comptime scale = Float32(0.125)

    var max_topk = 0
    for bi in range(batch_size):
        if topk_per_batch[bi] > max_topk:
            max_topk = topk_per_batch[bi]

    print(t"test: {name}  batch_size: {batch_size}  num_heads: {num_heads}")
    for i in range(batch_size):
        print(
            t"  batch {i} : cache_len= {cache_lengths[i]}  topk="
            t" {topk_per_batch[i]}"
        )

    var max_cache_len = 0
    var total_pages = 0
    var num_keys_list = List[Int]()
    for i in range(batch_size):
        var cl = cache_lengths[i]
        if cl > max_cache_len:
            max_cache_len = cl
        var nk = cl + q_max_seq_len
        num_keys_list.append(nk)
        total_pages += ceildiv(nk, PAGE_SIZE)

    var max_num_keys = max_cache_len + q_max_seq_len
    var max_pages_per_batch = ceildiv(max_num_keys, PAGE_SIZE)

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    comptime kv_dim2 = 1

    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )
    var tok_stride = kv_params.head_size

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    for i in range(block_elems):
        blocks_host[i] = Scalar[q_type](0)
    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for i in range(lut_size):
        lookup_table_host[i] = UInt32(0)
    var page_offset = 0
    for bi in range(batch_size):
        var np_bi = ceildiv(num_keys_list[bi], PAGE_SIZE)
        var mult_bi = _coprime_multiplier(np_bi)
        for p in range(np_bi):
            var shuffled_p = (p * mult_bi + 1) % np_bi
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                page_offset + shuffled_p
            )
        page_offset += np_bi

    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_lengths[i])

    var page_stride_elems = (
        kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var total_k_elems = 0
    for bi in range(batch_size):
        total_k_elems += num_keys_list[bi] * Q_DEPTH

    var k_host = ctx.enqueue_create_host_buffer[q_type](total_k_elems)
    randn(k_host.as_span(), mean=0.0, standard_deviation=0.5)

    var k_offset = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        for t in range(nk):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            var base = (
                physical_page * page_stride_elems + tok_in_page * tok_stride
            )
            var k_base = k_offset + t * Q_DEPTH
            for d in range(Q_DEPTH):
                blocks_host[base + d] = k_host[k_base + d]
        k_offset += nk * Q_DEPTH

    var q_size = batch_size * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)

    # d_indices: padded to max_topk per batch.
    var total_indices = batch_size * max_topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for i in range(total_indices):
        h_indices[i] = Int32(0)

    var total_sparse_ref_elems = 0
    for bi in range(batch_size):
        total_sparse_ref_elems += topk_per_batch[bi] * Q_DEPTH
    var k_sparse_ref = ctx.enqueue_create_host_buffer[q_type](
        total_sparse_ref_elems
    )

    var sparse_ref_offset = 0
    var k_offset_src = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        var topk_bi = topk_per_batch[bi]
        var mult = _coprime_multiplier(nk)
        for i in range(topk_bi):
            var t = (i * mult + 1) % nk
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            h_indices[bi * max_topk + i] = Int32(
                physical_page * PAGE_SIZE + tok_in_page
            )
            var src_base = k_offset_src + t * Q_DEPTH
            var dst_base = sparse_ref_offset + i * Q_DEPTH
            for d in range(Q_DEPTH):
                k_sparse_ref[dst_base + d] = k_host[src_base + d]
        sparse_ref_offset += topk_bi * Q_DEPTH
        k_offset_src += nk * Q_DEPTH

    var sparse_num_keys_list = List[Int]()
    for bi in range(batch_size):
        sparse_num_keys_list.append(topk_per_batch[bi])

    var out_size = batch_size * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    host_reference_varkeys[q_type](
        q_host.unsafe_ptr(),
        k_sparse_ref.unsafe_ptr(),
        ref_host.unsafe_ptr(),
        batch_size,
        num_heads,
        sparse_num_keys_list,
        Q_DEPTH,
        V_DEPTH,
        scale,
    )

    # Device uploads.
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)
    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)

    var topk_lengths_host = ctx.enqueue_create_host_buffer[.int32](batch_size)
    for bi in range(batch_size):
        topk_lengths_host[bi] = Int32(topk_per_batch[bi])
    var topk_lengths_device = ctx.enqueue_create_buffer[.int32](batch_size)
    ctx.enqueue_copy(topk_lengths_device, topk_lengths_host)

    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )
    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(max_cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)

    var q_tt = TileTensor(
        q_device, row_major(batch_size, Idx[num_heads], Idx[Q_DEPTH])
    )
    var out_tt = TileTensor(
        out_device, row_major(batch_size, Idx[num_heads], Idx[V_DEPTH])
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](batch_size, max_cache_len, q_max_seq_len, ctx)
    var scalar_args_buf_tt = mla_args.gpu_tile_tensor()

    print("  Launching MLA sparse KV_BF16 (variable topk)...")
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        sparse=True,
        kernels=SM100MLA,
    ](
        out_tt,
        q_tt,
        kv_cache,
        NullMask(),
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_buf_tt,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            d_indices_device.unsafe_ptr()
        ),
        indices_stride=max_topk,
        topk_lengths=NonNullPointer[DType.int32](topk_lengths_device),
    )
    ctx.synchronize()

    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    var rtol = Float64(5e-3)
    var atol = Float64(5e-3)
    var max_err = Float64(0)
    for b in range(batch_size):
        for h in range(num_heads):
            for d in range(V_DEPTH):
                var ref_val = ref_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var actual_val = out_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var err = abs(actual_val - ref_val)
                if err > max_err:
                    max_err = err
                if err > 1e-2:
                    print(b, h, d, actual_val, ref_val, err)
                assert_almost_equal(actual_val, ref_val, atol=atol, rtol=rtol)

    print("  PASSED: max_err=", max_err)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = topk_lengths_device
    _ = row_offsets_device


# ===-----------------------------------------------------------------------===#
# Attention sink (has_attn_sink).
# ===-----------------------------------------------------------------------===#


def run_test_sparse_kv_bf16_attn_sink[
    q_type: DType,
    num_heads: Int,
](
    name: StringLiteral,
    batch_size: Int,
    cache_len: Int,
    ctx: DeviceContext,
    topk: Int,
) raises:
    print(
        t"test: {name}  batch_size: {batch_size}  cache_len: {cache_len} "
        t" num_heads: {num_heads}  topk: {topk}"
    )

    comptime q_max_seq_len = 1
    var num_keys = cache_len + q_max_seq_len
    comptime scale = Float32(0.125)

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    comptime kv_dim2 = 1

    var total_pages = batch_size * ceildiv(num_keys, PAGE_SIZE)
    var max_pages_per_batch = ceildiv(num_keys, PAGE_SIZE)

    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    for i in range(block_elems):
        blocks_host[i] = Scalar[q_type](0)
    var k_total = batch_size * num_keys * Q_DEPTH
    var k_host = ctx.enqueue_create_host_buffer[q_type](k_total)
    randn(k_host.as_span(), mean=0.0, standard_deviation=0.5)

    var tok_stride = kv_params.head_size

    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for i in range(lut_size):
        lookup_table_host[i] = UInt32(0)
    var page_offset = 0
    for bi in range(batch_size):
        var np = ceildiv(num_keys, PAGE_SIZE)
        var mult = _coprime_multiplier(np)
        for p in range(np):
            var shuffled_p = (p * mult + 1) % np
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                page_offset + shuffled_p
            )
        page_offset += np

    var page_stride_elems = (
        kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )
    for bi in range(batch_size):
        for t in range(num_keys):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var block_id = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            var base = block_id * page_stride_elems + tok_in_page * tok_stride
            var k_base = bi * num_keys * Q_DEPTH + t * Q_DEPTH
            for d in range(Q_DEPTH):
                blocks_host[base + d] = k_host[k_base + d]

    # Select topk tokens via deterministic permutation.
    var selected_tokens = List(length=batch_size * topk, fill=Int(0))
    for bi in range(batch_size):
        var mult = _coprime_multiplier(num_keys)
        for i in range(topk):
            selected_tokens[bi * topk + i] = (i * mult + 1) % num_keys

    var k_sparse_ref = ctx.enqueue_create_host_buffer[q_type](
        batch_size * topk * Q_DEPTH
    )
    for bi in range(batch_size):
        for i in range(topk):
            var t = selected_tokens[bi * topk + i]
            var src = bi * num_keys * Q_DEPTH + t * Q_DEPTH
            var dst = bi * topk * Q_DEPTH + i * Q_DEPTH
            for d in range(Q_DEPTH):
                k_sparse_ref[dst + d] = k_host[src + d]

    # attn_sink per head (natural log domain).
    var attn_sink_host = ctx.enqueue_create_host_buffer[.float32](num_heads)
    for h in range(num_heads):
        attn_sink_host[h] = Float32(
            -1.0 + 3.0 * Float32(h) / Float32(num_heads)
        )

    var q_size = batch_size * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.3)

    var out_size = batch_size * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    host_reference_with_attn_sink[q_type](
        q_host.unsafe_ptr(),
        k_sparse_ref.unsafe_ptr(),
        ref_host.unsafe_ptr(),
        attn_sink_host.unsafe_ptr(),
        batch_size,
        num_heads,
        topk,
        Q_DEPTH,
        V_DEPTH,
        scale,
    )

    # Device uploads.
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_len)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)
    var attn_sink_device = ctx.enqueue_create_buffer[.float32](num_heads)
    ctx.enqueue_copy(attn_sink_device, attn_sink_host)
    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )
    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)

    # Build d_indices.
    var total_indices = batch_size * topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for bi in range(batch_size):
        for i in range(topk):
            var t = selected_tokens[bi * topk + i]
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var block_id = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            h_indices[bi * topk + i] = Int32(block_id * PAGE_SIZE + tok_in_page)
    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)
    ctx.synchronize()

    var q_tt = TileTensor(
        q_device, row_major(batch_size, Idx[num_heads], Idx[Q_DEPTH])
    )
    var out_tt = TileTensor(
        out_device, row_major(batch_size, Idx[num_heads], Idx[V_DEPTH])
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](batch_size, cache_len, q_max_seq_len, ctx)
    var scalar_args_buf_tt = mla_args.gpu_tile_tensor()

    print("  Launching MLA sparse KV_BF16 (attn_sink)...")
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        sparse=True,
        kernels=SM100MLA,
    ](
        out_tt,
        q_tt,
        kv_cache,
        NullMask(),
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_buf_tt,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            d_indices_device.unsafe_ptr()
        ),
        indices_stride=topk,
        attn_sink_ptr=NonNullPointer[DType.float32](attn_sink_device),
    )
    ctx.synchronize()

    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    # attn_sink injects an extra exp(attn_sink - max_s) into the denominator;
    # BF16 quantization of Q and K combined with this extra non-linear term
    # produces ~1-1.5e-2 scatter at attn_sink magnitudes near +2.0.
    var max_err = Float64(0)
    for b in range(batch_size):
        for h in range(num_heads):
            for d in range(V_DEPTH):
                var ref_val = ref_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var actual_val = out_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var err = abs(actual_val - ref_val)
                if err > max_err:
                    max_err = err
                if err > 3e-2:
                    print(b, h, d, actual_val, ref_val, err)
                assert_almost_equal(actual_val, ref_val, atol=2e-2, rtol=2e-2)

    print("  PASSED: max_err=", max_err)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = row_offsets_device
    _ = attn_sink_device
    _ = selected_tokens^


# ===-----------------------------------------------------------------------===#
# Extra (always-attend) KV (has_extra_kv).
# Two paged KV caches (main + extra), both BF16, SWIZZLE_128B.
# ===-----------------------------------------------------------------------===#


def run_test_sparse_kv_bf16_extra_kv[
    q_type: DType,
    num_heads: Int,
](
    name: StringLiteral,
    cache_lengths: List[Int],
    topk_per_batch: List[Int],
    extra_cache_lengths: List[Int],
    extra_topk_per_batch: List[Int],
    ctx: DeviceContext,
    mask: Some[MHAMask],
) raises:
    var batch_size = len(cache_lengths)
    comptime q_max_seq_len = 1
    comptime scale = Float32(0.125)

    var max_topk = 0
    var max_extra_topk = 0
    for bi in range(batch_size):
        if topk_per_batch[bi] > max_topk:
            max_topk = topk_per_batch[bi]
        if extra_topk_per_batch[bi] > max_extra_topk:
            max_extra_topk = extra_topk_per_batch[bi]

    print(t"test: {name}  batch_size: {batch_size}  num_heads: {num_heads}")
    for i in range(batch_size):
        print(
            t"  batch {i} : cache_len= {cache_lengths[i]}  topk="
            t" {topk_per_batch[i]}  extra_cache_len= {extra_cache_lengths[i]} "
            t" extra_topk= {extra_topk_per_batch[i]}"
        )

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    comptime kv_dim2 = 1
    var tok_stride = kv_params.head_size
    var page_stride_elems = (
        kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    # --- ORIGINAL cache ---
    var max_cache_len = 0
    var total_pages = 0
    var num_keys_list = List[Int]()
    for i in range(batch_size):
        var cl = cache_lengths[i]
        if cl > max_cache_len:
            max_cache_len = cl
        var nk = cl + q_max_seq_len
        num_keys_list.append(nk)
        total_pages += ceildiv(nk, PAGE_SIZE)
    var max_num_keys = max_cache_len + q_max_seq_len
    var max_pages_per_batch = ceildiv(max_num_keys, PAGE_SIZE)

    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    for i in range(block_elems):
        blocks_host[i] = Scalar[q_type](0)
    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for i in range(lut_size):
        lookup_table_host[i] = UInt32(0)
    var page_offset = 0
    for bi in range(batch_size):
        var np_bi = ceildiv(num_keys_list[bi], PAGE_SIZE)
        var mult_bi = _coprime_multiplier(np_bi)
        for p in range(np_bi):
            var shuffled_p = (p * mult_bi + 1) % np_bi
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                page_offset + shuffled_p
            )
        page_offset += np_bi

    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_lengths[i])

    var total_k_elems = 0
    for bi in range(batch_size):
        total_k_elems += num_keys_list[bi] * Q_DEPTH
    var k_host = ctx.enqueue_create_host_buffer[q_type](total_k_elems)
    randn(k_host.as_span(), mean=0.0, standard_deviation=0.5)

    var k_offset = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        for t in range(nk):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            var base = (
                physical_page * page_stride_elems + tok_in_page * tok_stride
            )
            var k_base = k_offset + t * Q_DEPTH
            for d in range(Q_DEPTH):
                blocks_host[base + d] = k_host[k_base + d]
        k_offset += nk * Q_DEPTH

    # Build the EXTRA cache state first — its lookup table is needed to
    # interleave [orig, extra] per batch into k_combined_ref below.
    # --- EXTRA cache ---
    var max_extra_cache_len = 0
    var extra_total_pages = 0
    var extra_num_keys_list = List[Int]()
    for i in range(batch_size):
        var cl = extra_cache_lengths[i]
        if cl > max_extra_cache_len:
            max_extra_cache_len = cl
        var nk = cl + q_max_seq_len
        extra_num_keys_list.append(nk)
        extra_total_pages += ceildiv(nk, PAGE_SIZE)
    var max_extra_num_keys = max_extra_cache_len + q_max_seq_len
    var max_extra_pages_per_batch = ceildiv(max_extra_num_keys, PAGE_SIZE)

    var extra_block_shape = (
        extra_total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var extra_block_elems = (
        extra_total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var extra_blocks_host = ctx.enqueue_create_host_buffer[q_type](
        extra_block_elems
    )
    for i in range(extra_block_elems):
        extra_blocks_host[i] = Scalar[q_type](0)
    var extra_lut_size = batch_size * max_extra_pages_per_batch
    var extra_lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](
        extra_lut_size
    )
    for i in range(extra_lut_size):
        extra_lookup_table_host[i] = UInt32(0)
    var extra_page_offset = 0
    for bi in range(batch_size):
        var np_bi = ceildiv(extra_num_keys_list[bi], PAGE_SIZE)
        var mult_bi = _coprime_multiplier(np_bi)
        for p in range(np_bi):
            var shuffled_p = (p * mult_bi + 1) % np_bi
            extra_lookup_table_host[
                bi * max_extra_pages_per_batch + p
            ] = UInt32(extra_page_offset + shuffled_p)
        extra_page_offset += np_bi

    var extra_cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size
    )
    for i in range(batch_size):
        extra_cache_lengths_host[i] = UInt32(extra_cache_lengths[i])

    var extra_total_k_elems = 0
    for bi in range(batch_size):
        extra_total_k_elems += extra_num_keys_list[bi] * Q_DEPTH
    var extra_k_host = ctx.enqueue_create_host_buffer[q_type](
        extra_total_k_elems
    )
    randn(extra_k_host.as_span(), mean=0.0, standard_deviation=0.5)

    var ek_offset = 0
    for bi in range(batch_size):
        var enk = extra_num_keys_list[bi]
        for t in range(enk):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                extra_lookup_table_host[
                    bi * max_extra_pages_per_batch + page_idx
                ]
            )
            var base = (
                physical_page * page_stride_elems + tok_in_page * tok_stride
            )
            var k_base = ek_offset + t * Q_DEPTH
            for d in range(Q_DEPTH):
                extra_blocks_host[base + d] = extra_k_host[k_base + d]
        ek_offset += enk * Q_DEPTH

    # Build d_indices, extra_d_indices, and k_combined_ref together,
    # interleaving [orig | extra] per batch so the host reference layout
    # matches what the kernel sees (orig tokens first, then extras, per
    # batch).
    var total_indices = batch_size * max_topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for i in range(total_indices):
        h_indices[i] = Int32(0)
    var extra_total_indices = batch_size * max_extra_topk
    var extra_h_indices = ctx.enqueue_create_host_buffer[.int32](
        extra_total_indices
    )
    for i in range(extra_total_indices):
        extra_h_indices[i] = Int32(0)

    var combined_ref_elems = 0
    for bi in range(batch_size):
        combined_ref_elems += (
            topk_per_batch[bi] + extra_topk_per_batch[bi]
        ) * Q_DEPTH
    var k_combined_ref = ctx.enqueue_create_host_buffer[q_type](
        combined_ref_elems
    )

    var combined_ref_offset = 0
    var k_offset_src = 0
    var ek_offset_src = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        var topk_bi = topk_per_batch[bi]
        var mult = _coprime_multiplier(nk)
        for i in range(topk_bi):
            var t = (i * mult + 1) % nk
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            h_indices[bi * max_topk + i] = Int32(
                physical_page * PAGE_SIZE + tok_in_page
            )
            var src_base = k_offset_src + t * Q_DEPTH
            var dst_base = combined_ref_offset + i * Q_DEPTH
            for d in range(Q_DEPTH):
                k_combined_ref[dst_base + d] = k_host[src_base + d]
        combined_ref_offset += topk_bi * Q_DEPTH
        k_offset_src += nk * Q_DEPTH

        var enk = extra_num_keys_list[bi]
        var extra_topk_bi = extra_topk_per_batch[bi]
        var mult_e = _coprime_multiplier(enk)
        for i in range(extra_topk_bi):
            var t = (i * mult_e + 1) % enk
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                extra_lookup_table_host[
                    bi * max_extra_pages_per_batch + page_idx
                ]
            )
            extra_h_indices[bi * max_extra_topk + i] = Int32(
                physical_page * PAGE_SIZE + tok_in_page
            )
            var src_base = ek_offset_src + t * Q_DEPTH
            var dst_base = combined_ref_offset + i * Q_DEPTH
            for d in range(Q_DEPTH):
                k_combined_ref[dst_base + d] = extra_k_host[src_base + d]
        combined_ref_offset += extra_topk_bi * Q_DEPTH
        ek_offset_src += enk * Q_DEPTH

    var combined_num_keys_list = List[Int]()
    for bi in range(batch_size):
        combined_num_keys_list.append(
            topk_per_batch[bi] + extra_topk_per_batch[bi]
        )

    var q_size = batch_size * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)

    var out_size = batch_size * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    host_reference_varkeys[q_type](
        q_host.unsafe_ptr(),
        k_combined_ref.unsafe_ptr(),
        ref_host.unsafe_ptr(),
        batch_size,
        num_heads,
        combined_num_keys_list,
        Q_DEPTH,
        V_DEPTH,
        scale,
    )

    # Device uploads.
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var extra_blocks_device = ctx.enqueue_create_buffer[q_type](
        extra_block_elems
    )
    ctx.enqueue_copy(extra_blocks_device, extra_blocks_host)
    var extra_cache_lengths_device = ctx.enqueue_create_buffer[.uint32](
        batch_size
    )
    ctx.enqueue_copy(extra_cache_lengths_device, extra_cache_lengths_host)
    var extra_lookup_table_device = ctx.enqueue_create_buffer[.uint32](
        extra_lut_size
    )
    ctx.enqueue_copy(extra_lookup_table_device, extra_lookup_table_host)

    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)

    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)
    var extra_d_indices_device = ctx.enqueue_create_buffer[.int32](
        extra_total_indices
    )
    ctx.enqueue_copy(extra_d_indices_device, extra_h_indices)

    var topk_lengths_host = ctx.enqueue_create_host_buffer[.int32](batch_size)
    for bi in range(batch_size):
        topk_lengths_host[bi] = Int32(topk_per_batch[bi])
    var topk_lengths_device = ctx.enqueue_create_buffer[.int32](batch_size)
    ctx.enqueue_copy(topk_lengths_device, topk_lengths_host)

    var extra_topk_lengths_host = ctx.enqueue_create_host_buffer[.int32](
        batch_size
    )
    for bi in range(batch_size):
        extra_topk_lengths_host[bi] = Int32(extra_topk_per_batch[bi])
    var extra_topk_lengths_device = ctx.enqueue_create_buffer[.int32](
        batch_size
    )
    ctx.enqueue_copy(extra_topk_lengths_device, extra_topk_lengths_host)

    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )
    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(max_cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)

    var extra_blocks_tt = TileTensor(
        extra_blocks_device,
        row_major(
            Int64(extra_block_shape[0]),
            Idx[1],
            Int64(extra_block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var extra_cache_lengths_tt = TileTensor(
        extra_cache_lengths_device, row_major(Int64(batch_size))
    )
    var extra_lookup_table_tt = TileTensor(
        extra_lookup_table_device,
        row_major(Int64(batch_size), Int64(max_extra_pages_per_batch)),
    )
    var extra_kv_collection = Collection(
        rebind[Collection.blocks_tt_type](
            extra_blocks_tt.as_unsafe_any_origin()
        ),
        extra_cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        extra_lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(max_extra_cache_len),
    )
    var extra_kv_cache = extra_kv_collection.get_key_cache(0)

    var q_tt = TileTensor(
        q_device, row_major(batch_size, Idx[num_heads], Idx[Q_DEPTH])
    )
    var out_tt = TileTensor(
        out_device, row_major(batch_size, Idx[num_heads], Idx[V_DEPTH])
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](
        batch_size,
        max_cache_len,
        q_max_seq_len,
        ctx,
    )
    var scalar_args_buf_tt = mla_args.gpu_tile_tensor()

    print("  Launching MLA sparse KV_BF16 (extra KV)...")
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        sparse=True,
        has_extra_k=True,
        kernels=SM100MLA,
    ](
        out_tt,
        q_tt,
        kv_cache,
        mask,
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_buf_tt,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            d_indices_device.unsafe_ptr()
        ),
        indices_stride=max_topk,
        topk_lengths=NonNullPointer[DType.int32](topk_lengths_device),
        extra_k=extra_kv_cache,
        extra_d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            extra_d_indices_device.unsafe_ptr()
        ),
        extra_indices_stride=max_extra_topk,
        extra_topk_lengths=NonNullPointer[DType.int32](
            extra_topk_lengths_device
        ),
    )
    ctx.synchronize()

    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    var max_err = Float64(0)
    for b in range(batch_size):
        for h in range(num_heads):
            for d in range(V_DEPTH):
                var ref_val = ref_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var actual_val = out_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var err = abs(actual_val - ref_val)
                if err > max_err:
                    max_err = err
                if err > 1e-2:
                    print(b, h, d, actual_val, ref_val, err)
                assert_almost_equal(actual_val, ref_val, atol=5e-3, rtol=5e-3)

    print("  PASSED: max_err=", max_err)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = extra_blocks_device
    _ = extra_cache_lengths_device
    _ = extra_lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = extra_d_indices_device
    _ = topk_lengths_device
    _ = extra_topk_lengths_device
    _ = row_offsets_device


# ===-----------------------------------------------------------------------===#
# Topk clamping: cover the case where topk_per_batch[b] > actual_tokens[b].
# `topk_lengths` carries the UNCLAMPED user-supplied topk; the kernel clamps
# to `min(topk, cache_length + seq_len)` and reads only that many valid
# indices.  Indices beyond `effective_topk` are filled with -1 to catch OOB
# reads.
# ===-----------------------------------------------------------------------===#


def run_test_sparse_kv_bf16_topk_clamping[
    q_type: DType,
    num_heads: Int,
](
    name: StringLiteral,
    cache_lengths: List[Int],
    topk_per_batch: List[Int],
    ctx: DeviceContext,
    # One BF16 ulp is 0.0078 in [1, 2); a few-key softmax puts outputs there.
    rtol: Float64 = 5e-3,
) raises:
    """Topk clamping with BF16 KV layout.

    When topk_per_batch[b] > actual_tokens[b] (= cache_length + seq_len),
    the kernel should clamp to actual_tokens. Indices beyond effective_topk
    are filled with -1 to catch OOB reads.
    """
    var batch_size = len(cache_lengths)
    comptime q_max_seq_len = 1
    comptime scale = Float32(0.125)

    var max_topk = 0
    var effective_topk_list = List[Int]()
    for bi in range(batch_size):
        if topk_per_batch[bi] > max_topk:
            max_topk = topk_per_batch[bi]
        var actual_tokens = cache_lengths[bi] + q_max_seq_len
        var eff_topk = topk_per_batch[bi]
        if eff_topk > actual_tokens:
            eff_topk = actual_tokens
        effective_topk_list.append(eff_topk)

    print(t"test: {name}  batch_size: {batch_size}  num_heads: {num_heads}")
    for i in range(batch_size):
        print(
            t"  batch {i} : cache_len= {cache_lengths[i]}  topk="
            t" {topk_per_batch[i]}  actual_tokens="
            t" {cache_lengths[i] + q_max_seq_len}  effective_topk="
            t" {effective_topk_list[i]}"
        )

    var max_cache_len = 0
    var total_pages = 0
    var num_keys_list = List[Int]()
    for i in range(batch_size):
        var cl = cache_lengths[i]
        if cl > max_cache_len:
            max_cache_len = cl
        var nk = cl + q_max_seq_len
        num_keys_list.append(nk)
        total_pages += ceildiv(nk, PAGE_SIZE)

    var max_num_keys = max_cache_len + q_max_seq_len
    var max_pages_per_batch = ceildiv(max_num_keys, PAGE_SIZE)

    comptime kv_params = KVCacheStaticParams(
        num_heads=KV_NUM_HEADS, head_size=KV_HEAD_SIZE, is_mla=True
    )
    comptime kv_dim2 = 1

    var block_shape = (
        total_pages,
        kv_dim2,
        NUM_LAYERS,
        PAGE_SIZE,
        kv_params.num_heads,
        kv_params.head_size,
    )
    var block_elems = (
        total_pages
        * kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )
    var tok_stride = kv_params.head_size

    var blocks_host = ctx.enqueue_create_host_buffer[q_type](block_elems)
    for i in range(block_elems):
        blocks_host[i] = Scalar[q_type](0)
    var lut_size = batch_size * max_pages_per_batch
    var lookup_table_host = ctx.enqueue_create_host_buffer[.uint32](lut_size)
    for i in range(lut_size):
        lookup_table_host[i] = UInt32(0)
    var page_offset = 0
    for bi in range(batch_size):
        var np_bi = ceildiv(num_keys_list[bi], PAGE_SIZE)
        var mult_bi = _coprime_multiplier(np_bi)
        for p in range(np_bi):
            var shuffled_p = (p * mult_bi + 1) % np_bi
            lookup_table_host[bi * max_pages_per_batch + p] = UInt32(
                page_offset + shuffled_p
            )
        page_offset += np_bi

    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for i in range(batch_size):
        cache_lengths_host[i] = UInt32(cache_lengths[i])

    var page_stride_elems = (
        kv_dim2
        * NUM_LAYERS
        * PAGE_SIZE
        * kv_params.num_heads
        * kv_params.head_size
    )

    var total_k_elems = 0
    for bi in range(batch_size):
        total_k_elems += num_keys_list[bi] * Q_DEPTH
    var k_host = ctx.enqueue_create_host_buffer[q_type](total_k_elems)
    randn(
        k_host.as_span(),
        mean=0.0,
        standard_deviation=0.5,
    )

    # Fill KV cache from k_host (BF16 — no quantization).
    var k_offset = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        for t in range(nk):
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            var base = (
                physical_page * page_stride_elems + tok_in_page * tok_stride
            )
            var k_base = k_offset + t * Q_DEPTH
            for d in range(Q_DEPTH):
                blocks_host[base + d] = k_host[k_base + d]
        k_offset += nk * Q_DEPTH

    var q_size = batch_size * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_size)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)

    # d_indices: first effective_topk entries valid; rest are -1 sentinel.
    var total_indices = batch_size * max_topk
    var h_indices = ctx.enqueue_create_host_buffer[.int32](total_indices)
    for i in range(total_indices):
        h_indices[i] = Int32(-1)

    var total_sparse_ref_elems = 0
    for bi in range(batch_size):
        total_sparse_ref_elems += effective_topk_list[bi] * Q_DEPTH
    var k_sparse_ref = ctx.enqueue_create_host_buffer[q_type](
        total_sparse_ref_elems
    )

    var sparse_ref_offset = 0
    var k_offset_src = 0
    for bi in range(batch_size):
        var nk = num_keys_list[bi]
        var eff_topk = effective_topk_list[bi]
        var mult = _coprime_multiplier(nk) if nk > 1 else 1
        for i in range(eff_topk):
            var t: Int
            if nk == 1:
                t = 0
            else:
                t = (i * mult + 1) % nk
            var page_idx, tok_in_page = divmod(t, PAGE_SIZE)
            var physical_page = Int(
                lookup_table_host[bi * max_pages_per_batch + page_idx]
            )
            h_indices[bi * max_topk + i] = Int32(
                physical_page * PAGE_SIZE + tok_in_page
            )
            var src_base = k_offset_src + t * Q_DEPTH
            var dst_base = sparse_ref_offset + i * Q_DEPTH
            for d in range(Q_DEPTH):
                k_sparse_ref[dst_base + d] = k_host[src_base + d]
        sparse_ref_offset += eff_topk * Q_DEPTH
        k_offset_src += nk * Q_DEPTH

    var sparse_num_keys_list = List[Int]()
    for bi in range(batch_size):
        sparse_num_keys_list.append(effective_topk_list[bi])

    var out_size = batch_size * num_heads * V_DEPTH
    var ref_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    host_reference_varkeys[q_type](
        q_host.unsafe_ptr(),
        k_sparse_ref.unsafe_ptr(),
        ref_host.unsafe_ptr(),
        batch_size,
        num_heads,
        sparse_num_keys_list,
        Q_DEPTH,
        V_DEPTH,
        scale,
    )

    # Uploads.
    var blocks_device = ctx.enqueue_create_buffer[q_type](block_elems)
    ctx.enqueue_copy(blocks_device, blocks_host)
    var cache_lengths_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_device, cache_lengths_host)
    var lookup_table_device = ctx.enqueue_create_buffer[.uint32](lut_size)
    ctx.enqueue_copy(lookup_table_device, lookup_table_host)
    var q_device = ctx.enqueue_create_buffer[q_type](q_size)
    ctx.enqueue_copy(q_device, q_host)
    var out_device = ctx.enqueue_create_buffer[q_type](out_size)
    var d_indices_device = ctx.enqueue_create_buffer[.int32](total_indices)
    ctx.enqueue_copy(d_indices_device, h_indices)

    var topk_lengths_host = ctx.enqueue_create_host_buffer[.int32](batch_size)
    for bi in range(batch_size):
        topk_lengths_host[bi] = Int32(topk_per_batch[bi])  # UNCLAMPED
    var topk_lengths_device = ctx.enqueue_create_buffer[.int32](batch_size)
    ctx.enqueue_copy(topk_lengths_device, topk_lengths_host)

    ctx.synchronize()

    var blocks_tt = TileTensor(
        blocks_device,
        row_major(
            Int64(block_shape[0]),
            Idx[1],
            Int64(block_shape[2]),
            Idx[PAGE_SIZE],
            Idx[kv_params.num_heads],
            Idx[kv_params.head_size],
        ),
    )
    var cache_lengths_tt = TileTensor(
        cache_lengths_device, row_major(Int64(batch_size))
    )
    var lookup_table_tt = TileTensor(
        lookup_table_device,
        row_major(Int64(batch_size), Int64(max_pages_per_batch)),
    )

    comptime Collection = PagedKVCacheCollection[
        q_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        cache_lengths_tt.as_imm().as_unsafe_any_origin(),
        lookup_table_tt.as_imm().as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(max_cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)

    var q_tt = TileTensor(
        q_device, row_major(batch_size, Idx[num_heads], Idx[Q_DEPTH])
    )
    var out_tt = TileTensor(
        out_device, row_major(batch_size, Idx[num_heads], Idx[V_DEPTH])
    )

    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    for i in range(batch_size + 1):
        row_offsets_host[i] = UInt32(i)
    var row_offsets_device = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    ctx.enqueue_copy(row_offsets_device, row_offsets_host)
    ctx.synchronize()

    var row_offsets_tt = TileTensor(
        row_offsets_device, row_major(batch_size + 1)
    )

    var mla_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=False,
    ](
        batch_size,
        max_cache_len,
        q_max_seq_len,
        ctx,
    )
    var scalar_args_buf_tt = mla_args.gpu_tile_tensor()

    comptime sm_count = ctx.default_device_info.sm_count
    var dispatch_scalars = compute_mla_dispatch_scalars[
        num_heads=num_heads, is_fp8_kv=False, half_sms=sm_count // 2
    ](
        batch_size,
        max_cache_len,
        q_max_seq_len,
        sm_count,
    )
    var num_partitions = dispatch_scalars[2]
    print(
        t"  num_partitions= {num_partitions}  (split-K"
        t""" {"ACTIVE" if num_partitions > 1 else "OFF"} )"""
    )

    var indices_stride = max_topk
    print("  Launching MLA sparse KV_BF16 (topk clamping)...")

    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](num_heads, Q_DEPTH),
        ragged=True,
        sparse=True,
        kernels=SM100MLA,
    ](
        out_tt,
        q_tt,
        kv_cache,
        NullMask(),
        row_offsets_tt,
        scale,
        ctx,
        scalar_args_buf_tt,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            d_indices_device.unsafe_ptr()
        ),
        indices_stride=indices_stride,
        topk_lengths=NonNullPointer[DType.int32](topk_lengths_device),
    )
    ctx.synchronize()

    var out_host = ctx.enqueue_create_host_buffer[q_type](out_size)
    ctx.enqueue_copy(out_host, out_device)
    ctx.synchronize()

    var atol = Float64(5e-3)
    var max_err = Float64(0)
    var nan_count = 0
    var total_checked = 0
    for b in range(batch_size):
        for h in range(num_heads):
            for d in range(V_DEPTH):
                var ref_val = ref_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var actual_val = out_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                if isnan(actual_val):
                    nan_count += 1
                    if nan_count <= 5:
                        print(t"  NaN at b= {b}  h= {h}  d= {d}")
                    continue
                var err = abs(actual_val - ref_val)
                if err > max_err:
                    max_err = err
                total_checked += 1
                if err > 1e-2:
                    print(b, h, d, actual_val, ref_val, err)

    if nan_count > 0:
        print(
            t"  FAILED:  {nan_count} NaN values in output (max_err over"
            t" non-NaN: {max_err} )"
        )
        raise Error("NaN in kernel output")

    for b in range(batch_size):
        for h in range(num_heads):
            for d in range(V_DEPTH):
                var ref_val = ref_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                var actual_val = out_host[
                    b * num_heads * V_DEPTH + h * V_DEPTH + d
                ].cast[.float64]()
                assert_almost_equal(actual_val, ref_val, atol=atol, rtol=rtol)

    print("  PASSED: max_err=", max_err, " checked=", total_checked)

    _ = mla_args
    _ = blocks_device
    _ = cache_lengths_device
    _ = lookup_table_device
    _ = q_device
    _ = out_device
    _ = d_indices_device
    _ = topk_lengths_device
    _ = row_offsets_device


# The BF16 h=128 CTA pair (`MLA_SPARSE_CG2_BF16`): the pair cells below run
# beside the rest. `MLA_CG2_SLICE_BREAK` (1: the follower gathers the
# leader's V depth slice; 2: its Z gathers the leader's key half) runs only
# the negative control, whose pair cells must fail.
comptime CG2_BF16 = get_defined_int["MLA_SPARSE_CG2_BF16", 1]()
comptime CG2_SLICE_BREAK = get_defined_int["MLA_CG2_SLICE_BREAK", 0]()
comptime DECODE_SENTINEL_BREAK = get_defined_int[
    "MLA_DECODE_SENTINEL_BREAK", 0
]()


def _run_pair_cells(ctx: DeviceContext) raises:
    """The BF16 h=128 CTA pair's edge cases.

    The pair splits every 64-key tile into the leader's keys (slots
    [0, 32)) and the follower's ([32, 64)), so each family below lands its
    last tile with the follower half partial, empty, or holding a single
    key, alone or under split-K, extra KV, padding and logical indices.
    """
    comptime bf16 = DType.bfloat16
    # Ragged tails: follower half partial (100 = 64 + 32 + 4, 127), empty
    # (150 = 2 * 64 + 22, 95 = 64 + 31), a single leader key past whole
    # tiles (65), and a lone partial leader half (20).
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_h128_cl1024_topk100", 1, 1024, ctx, topk=100
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_h128_cl1024_topk127", 1, 1024, ctx, topk=127
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_h128_cl1024_topk150", 1, 1024, ctx, topk=150
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_b2_h128_cl1024_topk95", 2, 1024, ctx, topk=95
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_h128_cl512_topk65", 1, 512, ctx, topk=65
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_tail_h128_cl256_topk20", 1, 256, ctx, topk=20
    )
    # Whole tiles: 1, 2, 3 and 16 per CTA.
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_n1_h128_cl1024_topk64", 1, 1024, ctx, topk=64
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_n2_h128_cl1024_topk128", 1, 1024, ctx, topk=128
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_n3_h128_cl1024_topk192", 1, 1024, ctx, topk=192, forced_np=1
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_n16_h128_cl2048_topk1024", 1, 2048, ctx, topk=1024, forced_np=1
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True](
        "pair_causal_b3_h128_cl509_topk73_seq3",
        3,
        509,
        ctx,
        topk=73,
        q_max_seq_len=3,
    )
    # Split-K: whole tiles per split, a ragged last split, and splits whose
    # follower halves are partial or empty.
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_np2_h128_cl4096_topk2048", 1, 4096, ctx, topk=2048, forced_np=2
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_np3_b2_h128_cl4096_topk1000",
        2,
        4096,
        ctx,
        topk=1000,
        forced_np=3,
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_np4_h128_cl2048_topk300", 1, 2048, ctx, topk=300, forced_np=4
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_np8_h128_cl4096_topk2048", 1, 4096, ctx, topk=2048, forced_np=8
    )
    # -1 logical indices in both halves, the leader's only and the
    # follower's only, then with split-K and two query tokens.
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_logical_pad3_b2_h128_cl2048_topk203",
        2,
        2048,
        ctx,
        topk=203,
        logical_pad=3,
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_logical_pad2_leader_b2_h128_cl2048_topk203",
        2,
        2048,
        ctx,
        topk=203,
        logical_pad=2,
        logical_pad_half=0,
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_logical_pad2_follower_b2_h128_cl2048_topk203",
        2,
        2048,
        ctx,
        topk=203,
        logical_pad=2,
        logical_pad_half=1,
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_logical_pad3_np3_h128_cl4096_topk1000",
        1,
        4096,
        ctx,
        topk=1000,
        forced_np=3,
        logical_pad=3,
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_logical_pad3_b2_h128_cl2048_topk512_seq2",
        2,
        2048,
        ctx,
        topk=512,
        q_max_seq_len=2,
        logical_pad=3,
    )
    run_test_sparse_kv_bf16[bf16, 128, logical=True](
        "pair_logical_b2_h128_cl1024_topk300", 2, 1024, ctx, topk=300
    )
    # Extra KV: tile-aligned, a long main segment that splits, and short
    # unaligned lists.
    var ek_cls_a: List[Int] = [256, 384]
    var ek_topk_a: List[Int] = [64, 64]
    var ek_ecls_a: List[Int] = [64, 128]
    var ek_etopk_a: List[Int] = [64, 64]
    run_test_sparse_kv_bf16_extra_kv[bf16, 128](
        "pair_extra_kv_b2_h128_variable",
        ek_cls_a,
        ek_topk_a,
        ek_ecls_a,
        ek_etopk_a,
        ctx,
        NullMask(),
    )
    var ek_cls_b: List[Int] = [2048]
    var ek_topk_b: List[Int] = [1300]
    var ek_ecls_b: List[Int] = [256]
    var ek_etopk_b: List[Int] = [200]
    run_test_sparse_kv_bf16_extra_kv[bf16, 128](
        "pair_extra_kv_h128_topk1300_extra200",
        ek_cls_b,
        ek_topk_b,
        ek_ecls_b,
        ek_etopk_b,
        ctx,
        NullMask(),
    )
    var ek_cls_c: List[Int] = [64, 256]
    var ek_topk_c: List[Int] = [37, 45]
    var ek_ecls_c: List[Int] = [64, 128]
    var ek_etopk_c: List[Int] = [20, 24]
    run_test_sparse_kv_bf16_extra_kv[bf16, 128](
        "pair_extra_kv_b2_h128_topk_unaligned",
        ek_cls_c,
        ek_topk_c,
        ek_ecls_c,
        ek_etopk_c,
        ctx,
        NullMask(),
    )
    var ek_cls_d: List[Int] = [59]
    var ek_topk_d: List[Int] = [10]
    var ek_ecls_d: List[Int] = [64]
    var ek_etopk_d: List[Int] = [10]
    run_test_sparse_kv_bf16_extra_kv[bf16, 128](
        "pair_extra_kv_h128_causal_padded",
        ek_cls_d,
        ek_topk_d,
        ek_ecls_d,
        ek_etopk_d,
        ctx,
        CausalMask(),
    )
    # Per-batch top-k and clamped near-empty caches.
    var vt_cls: List[Int] = [1024, 300, 128, 2048]
    var vt_topk: List[Int] = [200, 70, 32, 1000]
    run_test_sparse_kv_bf16_variable_topk[bf16, 128](
        "pair_variable_topk_b4_h128", vt_cls, vt_topk, ctx
    )
    var tc_cls_a: List[Int] = [5]
    var tc_topk_a: List[Int] = [64]
    run_test_sparse_kv_bf16_topk_clamping[bf16, 128](
        "pair_topk_clamp_small_cache_h128", tc_cls_a, tc_topk_a, ctx, rtol=1e-2
    )
    var tc_cls_b: List[Int] = [0, 256]
    var tc_topk_b: List[Int] = [64, 64]
    run_test_sparse_kv_bf16_topk_clamping[bf16, 128](
        "pair_topk_clamp_mixed_b2_h128", tc_cls_b, tc_topk_b, ctx, rtol=1e-2
    )
    # Sinks: the follower's heads are rank * 64 + row.
    run_test_sparse_kv_bf16_attn_sink[bf16, 128](
        "pair_attn_sink_b2_h128_cl1024_topk200", 2, 1024, ctx, topk=200
    )
    # The NoPE row (DeepSeek V4's 512-wide latent) on the pair and, as its
    # reference form, unpaired at 64 heads.
    run_test_sparse_kv_bf16[bf16, 128, row_depth=512](
        "pair_nope512_b2_h128_cl1024_topk300", 2, 1024, ctx, topk=300
    )
    run_test_sparse_kv_bf16[bf16, 64, row_depth=512](
        "nope512_b2_h64_cl1024_topk300", 2, 1024, ctx, topk=300
    )
    run_test_sparse_kv_bf16[bf16, 128, row_depth=512, use_causal=True](
        "pair_nope512_causal_b2_h128_cl1024_topk300_seq2",
        2,
        1024,
        ctx,
        topk=300,
        q_max_seq_len=2,
    )


def _run_pair_negative_control(ctx: DeviceContext) raises:
    """`MLA_CG2_SLICE_BREAK`: the pair cells must fail, an unpaired one pass.

    Every pair cell's follower half holds keys, so both kinds reach it.
    """
    comptime bf16 = DType.bfloat16
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_break_h128_cl2048_topk2048",
        1,
        2048,
        ctx,
        topk=2048,
        break_expect=BREAK_MUST_FAIL,
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_break_tail_h128_cl1024_topk100",
        1,
        1024,
        ctx,
        topk=100,
        break_expect=BREAK_MUST_FAIL,
    )
    run_test_sparse_kv_bf16[bf16, 128](
        "pair_break_np3_b2_h128_cl4096_topk1000",
        2,
        4096,
        ctx,
        topk=1000,
        forced_np=3,
        break_expect=BREAK_MUST_FAIL,
    )
    run_test_sparse_kv_bf16[bf16, 128, use_causal=True, logical=True](
        "pair_break_logical_pad3_b2_h128_cl2048_topk203",
        2,
        2048,
        ctx,
        topk=203,
        logical_pad=3,
        break_expect=BREAK_MUST_FAIL,
    )
    run_test_sparse_kv_bf16[bf16, 64](
        "pair_break_unpaired_h64_cl2048_topk512",
        1,
        2048,
        ctx,
        topk=512,
    )


def main() raises:
    with DeviceContext() as ctx:
        comptime if ctx.target.is_nvidia_gpu() and _is_sm10x_gpu(
            ctx.default_device_info
        ):
            seed(42)

            comptime if CG2_SLICE_BREAK != 0:
                _run_pair_negative_control(ctx)
                return
            comptime if DECODE_SENTINEL_BREAK != 0:
                # The planted fault scores the -1 slots as zero keys.
                run_test_sparse_kv_bf16_row_padding[
                    8, break_expect=BREAK_MUST_FAIL
                ](
                    "row_padding_break_b2_h8_cl4276_topk2048_stride2176_seq6",
                    2,
                    4276,
                    ctx,
                    topk=2048,
                    indices_stride=2176,
                    q_max_seq_len=6,
                )
                run_test_sparse_kv_bf16_row_padding[
                    128, break_expect=BREAK_MUST_FAIL
                ](
                    "row_padding_break_b1_h128_cl4276_topk2048_stride2176_seq2",
                    1,
                    4276,
                    ctx,
                    topk=2048,
                    indices_stride=2176,
                    q_max_seq_len=2,
                )
                return
            comptime if CG2_BF16 != 0:
                _run_pair_cells(ctx)

            # Bit-exact vs dense (topk == cache_len).
            run_bit_exact_vs_dense[.bfloat16, 128](
                ctx, batch_size=1, cache_len=2048
            )

            # Sparse selection (topk < cache_len).
            # bs=1, h=64, cl=256, topk=16.
            run_test_sparse_kv_bf16[.bfloat16, 64](
                "sparse_kv_bf16_b1_h64_cl256_topk16",
                1,
                256,
                ctx,
                topk=16,
            )
            # bs=1, h=128, cl=512, topk=64.
            run_test_sparse_kv_bf16[.bfloat16, 128](
                "sparse_kv_bf16_b1_h128_cl512_topk64",
                1,
                512,
                ctx,
                topk=64,
            )
            # bs=4, h=64, cl=2048, topk=128 (split-K likely).
            run_test_sparse_kv_bf16[.bfloat16, 64](
                "sparse_kv_bf16_b4_h64_cl2048_topk128",
                4,
                2048,
                ctx,
                topk=128,
            )

            # At most 32 heads run Layout G: half-row softmax at 8 and 16,
            # full rows at 32, split-K at a long top-k.
            run_test_sparse_kv_bf16[.bfloat16, 8](
                "sparse_kv_bf16_b2_h8_cl4096_topk2048",
                2,
                4096,
                ctx,
                topk=2048,
            )
            run_test_sparse_kv_bf16[.bfloat16, 16](
                "sparse_kv_bf16_b3_h16_cl509_topk73",
                3,
                509,
                ctx,
                topk=73,
            )
            run_test_sparse_kv_bf16[.bfloat16, 32](
                "sparse_kv_bf16_b1_h32_cl4096_topk2048",
                1,
                4096,
                ctx,
                topk=2048,
            )
            run_test_sparse_kv_bf16[.bfloat16, 8, use_causal=True](
                "sparse_kv_bf16_causal_b1_h8_cl256_topk64_seq4",
                1,
                256,
                ctx,
                topk=64,
                q_max_seq_len=4,
            )
            # Rows of a top-k plus 1..6 appended keys, padded with -1 to a
            # wider stride. Past the top-k's context the -1 slots lie inside
            # the causal read range; below it the causal horizon cuts them.
            run_test_sparse_kv_bf16_row_padding[8](
                "row_padding_b2_h8_cl4276_topk2048_stride2176_seq6",
                2,
                4276,
                ctx,
                topk=2048,
                indices_stride=2176,
                q_max_seq_len=6,
            )
            run_test_sparse_kv_bf16_row_padding[8, stated_lengths=True](
                "row_padding_lengths_b2_h8_cl4276_topk2048_stride2176_seq6",
                2,
                4276,
                ctx,
                topk=2048,
                indices_stride=2176,
                q_max_seq_len=6,
            )
            run_test_sparse_kv_bf16_row_padding[8](
                "row_padding_b1_h8_cl1000_topk2048_stride2176_seq6",
                1,
                1000,
                ctx,
                topk=2048,
                indices_stride=2176,
                q_max_seq_len=6,
            )
            run_test_sparse_kv_bf16_row_padding[32](
                "row_padding_b1_h32_cl2111_topk2048_stride2176_seq3",
                1,
                2111,
                ctx,
                topk=2048,
                indices_stride=2176,
                q_max_seq_len=3,
            )
            # 128 heads take the CTA pair, whose mask-free fast path stops at
            # the same row bound.
            run_test_sparse_kv_bf16_row_padding[128](
                "row_padding_b1_h128_cl4276_topk2048_stride2176_seq2",
                1,
                4276,
                ctx,
                topk=2048,
                indices_stride=2176,
                q_max_seq_len=2,
            )
            run_test_sparse_kv_bf16[.bfloat16, 16, logical=True](
                "logical_b3_h16_cl509_topk73_seq6",
                3,
                509,
                ctx,
                topk=73,
                q_max_seq_len=6,
            )

            # CausalMask.
            run_test_sparse_kv_bf16[.bfloat16, 64, use_causal=True](
                "sparse_kv_bf16_causal_b1_h64_cl256_topk64",
                1,
                256,
                ctx,
                topk=64,
            )

            # Speculative decode (q_max_seq_len > 1).
            run_test_sparse_kv_bf16[.bfloat16, 64](
                "sparse_kv_bf16_b1_h64_cl256_topk64_seq4",
                1,
                256,
                ctx,
                topk=64,
                q_max_seq_len=4,
            )
            run_test_sparse_kv_bf16[.bfloat16, 64](
                "sparse_kv_bf16_b1_h64_cl256_topk64_seq2",
                1,
                256,
                ctx,
                topk=64,
                q_max_seq_len=2,
            )
            run_test_sparse_kv_bf16[.bfloat16, 64](
                "sparse_kv_bf16_b2_h64_cl256_topk64_seq8",
                2,
                256,
                ctx,
                topk=64,
                q_max_seq_len=8,
            )

            # Logical token positions, decoded through the shuffled per-batch
            # page table inside the kernel (the graph-op path).
            run_test_sparse_kv_bf16[.bfloat16, 64, logical=True](
                "logical_b4_h64_cl2048_topk128",
                4,
                2048,
                ctx,
                topk=128,
            )
            run_test_sparse_kv_bf16[.bfloat16, 64, logical=True](
                "logical_b3_h64_cl509_topk73_seq6",
                3,
                509,
                ctx,
                topk=73,
                q_max_seq_len=6,
            )

            # Variable per-batch topk.
            var vt_cls: List[Int] = [256, 384, 128, 512]
            var vt_topk: List[Int] = [64, 128, 32, 64]
            run_test_sparse_kv_bf16_variable_topk[.bfloat16, 64](
                "sparse_kv_bf16_variable_topk_b4_h64",
                vt_cls,
                vt_topk,
                ctx,
            )

            # Attention sink.
            run_test_sparse_kv_bf16_attn_sink[.bfloat16, 64](
                "sparse_kv_bf16_attn_sink_b1_h64_cl256_topk64",
                1,
                256,
                ctx,
                topk=64,
            )
            run_test_sparse_kv_bf16_attn_sink[.bfloat16, 16](
                "sparse_kv_bf16_attn_sink_b1_h16_cl512_topk64",
                1,
                512,
                ctx,
                topk=64,
            )
            run_test_sparse_kv_bf16_attn_sink[.bfloat16, 128](
                "sparse_kv_bf16_attn_sink_b1_h128_cl512_topk64",
                1,
                512,
                ctx,
                topk=64,
            )

            # Extra (always-attend) KV.
            var ek_cls_1: List[Int] = [256]
            var ek_topk_1: List[Int] = [64]
            var ek_ecls_1: List[Int] = [64]
            var ek_etopk_1: List[Int] = [64]
            run_test_sparse_kv_bf16_extra_kv[.bfloat16, 64](
                "sparse_kv_bf16_extra_kv_b1_h64_topk64_extra64",
                ek_cls_1,
                ek_topk_1,
                ek_ecls_1,
                ek_etopk_1,
                ctx,
                NullMask(),
            )

            var ek_cls_2: List[Int] = [256, 384]
            var ek_topk_2: List[Int] = [64, 64]
            var ek_ecls_2: List[Int] = [64, 128]
            var ek_etopk_2: List[Int] = [64, 64]
            run_test_sparse_kv_bf16_extra_kv[.bfloat16, 64](
                "sparse_kv_bf16_extra_kv_b2_h64_variable",
                ek_cls_2,
                ek_topk_2,
                ek_ecls_2,
                ek_etopk_2,
                ctx,
                NullMask(),
            )

            # DeepSeek V4's shape at TP2: 32 heads, Layout G.
            run_test_sparse_kv_bf16_extra_kv[.bfloat16, 32](
                "sparse_kv_bf16_extra_kv_b2_h32_variable",
                ek_cls_2,
                ek_topk_2,
                ek_ecls_2,
                ek_etopk_2,
                ctx,
                NullMask(),
            )

            # A main top-k that is not a tile multiple pads the main
            # segment, so the extra keys start at slot 128, not 100.
            var ek_cls_3: List[Int] = [256, 384]
            var ek_topk_3: List[Int] = [100, 37]
            var ek_ecls_3: List[Int] = [64, 128]
            var ek_etopk_3: List[Int] = [64, 100]
            run_test_sparse_kv_bf16_extra_kv[.bfloat16, 64](
                "sparse_kv_bf16_extra_kv_b2_h64_topk_unaligned",
                ek_cls_3,
                ek_topk_3,
                ek_ecls_3,
                ek_etopk_3,
                ctx,
                NullMask(),
            )

            # Causal mask over a padded main segment: the causal horizon
            # (cache 59 + 1) still covers all 20 keys, so the padded extra
            # slots 64-73 must count as keys 10-19 and stay visible.
            var ek_cls_4: List[Int] = [59]
            var ek_topk_4: List[Int] = [10]
            var ek_ecls_4: List[Int] = [64]
            var ek_etopk_4: List[Int] = [10]
            run_test_sparse_kv_bf16_extra_kv[.bfloat16, 64](
                "sparse_kv_bf16_extra_kv_b1_h64_causal_padded",
                ek_cls_4,
                ek_topk_4,
                ek_ecls_4,
                ek_etopk_4,
                ctx,
                CausalMask(),
            )

            # =====================================================
            # Topk clamping (small caches).
            # =====================================================

            # First decode: cache_length=0, actual=1, topk=64 -> clamp to 1.
            var tc_cls_1: List[Int] = [0]
            var tc_topk_1: List[Int] = [64]
            run_test_sparse_kv_bf16_topk_clamping[.bfloat16, 64](
                "sparse_kv_bf16_topk_clamp_first_exec_b1_h64",
                tc_cls_1,
                tc_topk_1,
                ctx,
            )

            # Small cache: cache_length=5, actual=6, topk=64 -> clamp to 6.
            var tc_cls_2: List[Int] = [5]
            var tc_topk_2: List[Int] = [64]
            run_test_sparse_kv_bf16_topk_clamping[.bfloat16, 64](
                "sparse_kv_bf16_topk_clamp_small_cache_b1_h64",
                tc_cls_2,
                tc_topk_2,
                ctx,
            )

            # Mixed batch: cl=0 and cl=256.
            var tc_cls_3: List[Int] = [0, 256]
            var tc_topk_3: List[Int] = [64, 64]
            run_test_sparse_kv_bf16_topk_clamping[.bfloat16, 64](
                "sparse_kv_bf16_topk_clamp_mixed_b2_h64",
                tc_cls_3,
                tc_topk_3,
                ctx,
            )
