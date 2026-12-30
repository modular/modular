# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

# Synthetic correctness test for the ragged + paged FA kernel.
# Q is "new tokens this step"; KV lives in rank-6 paged blocks reached via
# `kv_lookup_table`. cache_lengths is pre-step (matches rope_split_store +
# the GPU paged MHA); the harness fills K/V at
# [0, cache_lens_prior + q_len) before calling the kernel.

from max.gpu.host import DeviceContext
from std.math import ceildiv, exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    FA_DEBUG_QK_ONLY,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    FA_NUM_HVX_TOTAL,
    FA_THREAD_MASK_SB,
)
from builtin_kernels.qaic.softmax.exp import exp_approx_fp16
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from sparse_test_utils import (
    Rng,
    SELECT_ALL,
    SELECT_EMPTY_ROWS,
    SELECT_HOLES,
    SELECT_ROW_SUBSETS,
    fill_indexer_lists,
    sparse_reference_fp32,
)


comptime DTYPE = DType.float16


def fa_ragged_paged_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    max_batch: Int = 32,
    max_lut_pages_per_seq: Int = 1024,
    local_window: Int = 0,
    fa_decode_hmx_kv_split: Bool = False,
    has_sink: Bool = False,
    hmx_dec_bn: Int = 64,
    selected_block_count: Int = 0,
    hmx_dec_unit_cores: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    sinks: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=max_batch,
        max_lut_pages_per_seq=max_lut_pages_per_seq,
        local_window=local_window,
        fa_decode_hmx_kv_split=fa_decode_hmx_kv_split,
        has_sink=has_sink,
        hmx_dec_bn=hmx_dec_bn,
        selected_block_count=selected_block_count,
        hmx_dec_unit_cores=hmx_dec_unit_cores,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        sinks=sinks,
        selected_blocks=selected_blocks,
    )


def fa_paged_reference_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: Int,
    batch_size: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    sinks: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    has_sink: Bool = False,
):
    var group_size = n_heads // n_kv_heads
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    # Rank-6 strides for kv_blocks: [num_blocks, 2, num_layers, page_size,
    # n_kv_heads, head_dim].
    var row_stride = Hkv * D
    var layer_stride = page_size * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride = 2 * dim1_stride
    # K is dim-1 index 0, V is dim-1 index 1.
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride

    for b in range(batch_size):
        var q_seq_start = Int(q_offsets.unsafe_offset(b)[])
        var q_len_b = Int(q_offsets.unsafe_offset(b + 1)[]) - q_seq_start
        var cache_len_b = Int(cache_lengths.unsafe_offset(b)[])
        var kv_len_b = cache_len_b + q_len_b
        if q_len_b <= 0:
            continue
        var q_global_first = cache_len_b

        var scores = List(length=kv_len_b, fill=Float32(0))
        for h in range(H):
            var kv_h = h // group_size
            for qr in range(q_len_b):
                # Global cache position of this Q row.
                var q_global = q_global_first + qr
                var lower_excl = -1
                if local_window > 0:
                    lower_excl = q_global - local_window
                var max_s = Float32(-1.0e30)
                for c in range(kv_len_b):
                    if c > q_global or c <= lower_excl:
                        scores[c] = Float32(-1.0e30)
                    else:
                        var page_idx, row_in_page = divmod(c, page_size)
                        var block_id = Int(
                            kv_lookup_table.unsafe_offset(
                                b * max_pages_per_seq + page_idx
                            )[]
                        )
                        var acc = Float32(0.0)
                        for d in range(D):
                            var qv = q.unsafe_offset(
                                (q_seq_start + qr) * H * D + h * D + d
                            )[].cast[.float32]()
                            var k_off = (
                                block_id * block_stride
                                + k_layer_off
                                + row_in_page * row_stride
                                + kv_h * D
                                + d
                            )
                            var kv = kv_blocks.unsafe_offset(k_off)[].cast[
                                .float32
                            ]()
                            acc += qv * kv
                        scores[c] = acc * inv_sqrt_d
                        if scores[c] > max_s:
                            max_s = scores[c]

                var ssum = Float32(0.0)
                for c in range(kv_len_b):
                    if c > q_global or c <= lower_excl:
                        scores[c] = Float32(0.0)
                    else:
                        scores[c] = std_exp(scores[c] - max_s)
                        ssum += scores[c]
                if has_sink:
                    ssum += std_exp(
                        sinks.unsafe_offset(h)[].cast[.float32]() - max_s
                    )
                var inv_sum = Float32(1.0) / ssum
                for c in range(kv_len_b):
                    scores[c] = scores[c] * inv_sum

                for d in range(D):
                    var acc = Float32(0.0)
                    for c in range(kv_len_b):
                        var page_idx, row_in_page = divmod(c, page_size)
                        var block_id = Int(
                            kv_lookup_table.unsafe_offset(
                                b * max_pages_per_seq + page_idx
                            )[]
                        )
                        var v_off = (
                            block_id * block_stride
                            + v_layer_off
                            + row_in_page * row_stride
                            + kv_h * D
                            + d
                        )
                        var vv = kv_blocks.unsafe_offset(v_off)[].cast[
                            .float32
                        ]()
                        acc += scores[c] * vv
                    o_ref.unsafe_offset(
                        (q_seq_start + qr) * H * D + h * D + d
                    )[] = acc


def max_abs_err(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float32, MutUnsafeAnyOrigin],
    total_q_S: Int,
    n_heads: Int,
    head_dim: Int,
) -> Float32:
    # Bare `if e > max_err` quietly swallows NaN (IEEE: NaN > anything = false),
    # masking real NaN bugs as max_err=0. Check g != g explicitly.
    var max_err = Float32(0.0)
    var H = n_heads
    var D = head_dim
    for s in range(total_q_S):
        for h in range(H):
            for d in range(D):
                var off = s * H * D + h * D + d
                var g = got.unsafe_offset(off)[].cast[.float32]()
                var w = want.unsafe_offset(off)[]
                if g != g:
                    return Float32(1.0e30)
                var e = abs(g - w)
                if e > max_err:
                    max_err = e
    return max_err


def run_paged_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    # Run the EXPERIMENTAL M=8 key-range-split decode kernel version of the same
    # kernel (all-decode GLOBAL only); the fp32 reference is unchanged.
    fa_decode_hmx_kv_split: Bool = False,
    has_sink: Bool = False,
    hmx_dec_bn: Int = 64,
    # Block-sparse run (see `fill_indexer_lists`): all blocks must equal the
    # dense kernel bit for bit (no window); any selection must match the
    # sparse reference. The page table is reversed within each request so
    # logical and physical block ids cannot be confused.
    selected_block_count: Int = 0,
    selection: Int = SELECT_ALL,
    hmx_dec_unit_cores: Int = 0,
    # Fill `o` with a sentinel instead of zero, for the cases whose
    # reference is near zero: a zero-filled buffer cannot tell a row the
    # kernel wrote from one it skipped.
    o_fill_sentinel: Bool = False,
](
    ctx: DeviceContext,
    q_lens: List[Int],
    cache_lens_prior: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Constructs a paged-block layout from random K/V, runs the kernel + an
    fp32 reference computed over the paged layout, compares.

    `cache_lens_prior[b]` is the pre-step length for seq `b`. Harness fills
    K/V at `[0, cache_lens_prior + q_len)` and passes
    `cache_lengths = cache_lens_prior`; the kernel adds `q_len` internally.
    Block IDs are assigned sequentially per seq.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    # A unit spanning every core is the default distribution: the same device
    # code as `0`, which the compiler cannot instantiate twice in one module.
    comptime unit_cores_effective = (
        0 if hmx_dec_unit_cores == num_cores else hmx_dec_unit_cores
    )
    comptime PS = page_size
    comptime group_size = H // Hkv
    comptime num_layers = 1
    comptime layer_idx = 0
    # The launch mask follows the body the kernel's comptime params select, so
    # derive it rather than hardcoding the FA_NUM_HVX-wide FA_THREAD_MASK: the
    # split-barrier prefill body needs both HVX teams launched.
    comptime FA_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=Hkv
    ]()
    comptime if FA_DEBUG_QK_ONLY:
        comptime assert FA_NUM_HVX_TOTAL == 8, "QK probe requires 8 HVX threads"
        comptime assert (
            FA_MASK == FA_THREAD_MASK_SB
        ), "QK probe must launch the split-body thread mask"
        comptime assert FA_MASK == UInt32(
            0x1FF
        ), "QK probe must launch T0-T7 plus T8"

    var batch_size = len(q_lens)
    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])
        cache_lengths_host[b] = UInt32(cache_lens_prior[b])
    var total_q_S = Int(q_offsets_host[batch_size])

    # Pages cover the post-store cache (prior + this step's writes);
    # `max_pages_per_seq` is the worst case across the batch.
    var max_pages_per_seq = 0
    for b in range(batch_size):
        var pages_b = (cache_lens_prior[b] + q_lens[b] + PS - 1) // PS
        if pages_b > max_pages_per_seq:
            max_pages_per_seq = pages_b
    if max_pages_per_seq == 0:
        max_pages_per_seq = 1
    var total_blocks = 0
    for b in range(batch_size):
        total_blocks += (cache_lens_prior[b] + q_lens[b] + PS - 1) // PS
    if total_blocks == 0:
        total_blocks = 1

    # Build sequential lookup table. lookup_table[b, p] = block_id assigned
    # to this seq's page `p`.
    var kv_lookup_host = List(
        length=batch_size * max_pages_per_seq, fill=UInt32(0)
    )
    var next_block = 0
    for b in range(batch_size):
        var pages_b = (cache_lens_prior[b] + q_lens[b] + PS - 1) // PS
        var first_block = next_block
        for p in range(pages_b):
            kv_lookup_host[b * max_pages_per_seq + p] = UInt32(
                first_block
                + (pages_b - 1 - p if selected_block_count > 0 else p)
            )
            next_block += 1

    # Allocate flat K/V (per-batch per-position) then scatter into paged
    # blocks. This double-buffer keeps the reference straightforward.
    var q_elems = total_q_S * H * D
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = total_q_S * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    # A sentinel, not zero, for the sparse cases: an empty row's reference
    # is 0, so a zero-filled buffer cannot tell a row the kernel wrote from
    # one it skipped.
    var fill = Float16(
        -7.0
    ) if selected_block_count > 0 or o_fill_sentinel else Float16(0.0)
    comptime if FA_DEBUG_QK_ONLY:
        fill = Float16(-7.0)
    var o_host = List(
        length=o_elems,
        fill=fill,
    )
    var o_ref = List(length=o_elems, fill=Float32(0))

    var rng = Rng(s=seed)
    # Sink logits in [3, 9]: exp(sink) is comparable to the number of keys
    # these cases attend over, so each head's sink takes a large, varied share
    # of its weight.
    var sinks_host = List(length=H, fill=Float16(0))
    for h in range(H):
        sinks_host[h] = Float16(3.0 + rng.next_unit() * 6.0)
    for i in range(q_elems):
        comptime if FA_DEBUG_QK_ONLY:
            q_host[i] = Float16(8.0) if i % D == 0 else Float16(0.0)
        else:
            q_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)

    # Fill K/V at the valid (block_id, row_in_page) positions for each seq.
    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride_elems = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for b in range(batch_size):
        var kv_len_b = cache_lens_prior[b] + q_lens[b]
        for c in range(kv_len_b):
            var page_idx, row_in_page = divmod(c, PS)
            var block_id = Int(kv_lookup_host[b * max_pages_per_seq + page_idx])
            for kh in range(Hkv):
                for d in range(D):
                    var k_off = (
                        block_id * block_stride_elems
                        + k_layer_off
                        + row_in_page * row_stride
                        + kh * D
                        + d
                    )
                    var v_off = (
                        block_id * block_stride_elems
                        + v_layer_off
                        + row_in_page * row_stride
                        + kh * D
                        + d
                    )
                    comptime if FA_DEBUG_QK_ONLY:
                        kv_blocks_host[k_off] = Float16(
                            12.0
                        ) if c >= 128 and d == 0 else (
                            Float16(6.0) if c >= 64 and d == 0 else Float16(0.0)
                        )
                        kv_blocks_host[v_off] = Float16(100.0) * Float16(
                            kh + 1
                        ) if c < 64 else Float16(0.0)
                    else:
                        kv_blocks_host[k_off] = Float16(
                            (rng.next_unit() - 0.5) * 1.0
                        )
                        kv_blocks_host[v_off] = Float16(
                            (rng.next_unit() - 0.5) * 1.0
                        )

    var sel_host = List(
        length=Hkv * total_q_S * max(selected_block_count, 1), fill=Int32(0)
    )
    comptime if selected_block_count > 0:
        fill_indexer_lists(
            sel_host.unsafe_ptr(),
            Hkv,
            batch_size,
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            selected_block_count,
            PS,
            selection,
            rng,
        )
        sparse_reference_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            kv_lookup_host.unsafe_ptr(),
            sel_host.unsafe_ptr(),
            selected_block_count,
            max_pages_per_seq,
            batch_size,
            H,
            Hkv,
            D,
            PS,
            local_window,
        )
    else:
        fa_paged_reference_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            kv_lookup_host.unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            H,
            Hkv,
            D,
            PS,
            local_window,
            sinks_host.unsafe_ptr(),
            has_sink,
        )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var sinks_dev = ctx.enqueue_create_buffer[.float16](H)
    ctx.enqueue_copy(sinks_dev, sinks_host)
    var kv_blocks_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_blocks_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    var sel_dev = ctx.enqueue_create_buffer[.int32](
        Hkv * total_q_S * max(selected_block_count, 1)
    )
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.synchronize()

    comptime kernel_func = fa_ragged_paged_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        fa_decode_hmx_kv_split=fa_decode_hmx_kv_split,
        has_sink=has_sink,
        hmx_dec_bn=hmx_dec_bn,
        selected_block_count=selected_block_count,
        hmx_dec_unit_cores=unit_cores_effective,
    ]
    var compiled = ctx.compile_function[kernel_func]()
    comptime if FA_DEBUG_QK_ONLY:
        print("  QK-only launch mask =", Int(FA_MASK))
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        compiled,
        q_dev,
        kv_blocks_dev,
        o_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        sinks_dev,
        sel_dev,
    )
    ctx.synchronize()
    comptime if FA_DEBUG_QK_ONLY:
        ctx.enqueue_copy(o_host, o_dev)
        ctx.synchronize()
        var qk_row0_abs_sum = Float32(0.0)
        for i in range(D):
            qk_row0_abs_sum += abs(o_host[i].cast[.float32]())
        var qk_probe_err = max_abs_err(
            o_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            total_q_S,
            H,
            D,
        )
        # Match the kernel arithmetic, including its fp16 exp approximation.
        # Tile logits grow 0 -> 6 -> 12. Only tile 0 has nonzero V, so the
        # output requires two correction factors: one in `_deferred_phase_c`
        # and one in `_finalize_hvx`. The four causal Q rows see 61, 62, 63,
        # and 64 entries from tile 2.
        var qk_corr = exp_approx_fp16(Float16(Float16(-6.0)))[0]
        var qk_exact_corr = std_exp(Float32(-6.0))
        var qk_exact_row0 = (
            Float32(6400.0) * qk_exact_corr * qk_exact_corr
        ) / (
            Float32(64.0) * qk_exact_corr * qk_exact_corr
            + Float32(64.0) * qk_exact_corr
            + Float32(61.0)
        )
        var qk_prev_sum = Float16(64.0) * qk_corr + Float16(64.0)
        var qk_expected_err = Float32(0.0)
        for i in range(o_elems):
            var qr = i // (H * D)
            var h = (i // D) % H
            var tile2_count = 61 + qr
            var qk_sum = qk_prev_sum * qk_corr + Float16(tile2_count)
            var qk_head_pv = Float16(6400.0) * Float16(h + 1)
            var qk_after_deferred = qk_head_pv * qk_corr
            var qk_numerator = qk_after_deferred * qk_corr
            var qk_expected = qk_numerator / qk_sum
            var e = abs(
                o_host[i].cast[.float32]() - qk_expected.cast[.float32]()
            )
            if e > qk_expected_err:
                qk_expected_err = e
        print("  QK-only probe row0 abs-sum =", qk_row0_abs_sum)
        print("  QK-only probe max-abs-err =", qk_probe_err)
        for qr in range(total_q_S):
            for h in range(H):
                var tile2_count = 61 + qr
                var qk_sum = qk_prev_sum * qk_corr + Float16(tile2_count)
                var qk_head_pv = Float16(6400.0) * Float16(h + 1)
                var qk_after_deferred = qk_head_pv * qk_corr
                var qk_numerator = qk_after_deferred * qk_corr
                var qk_expected = qk_numerator / qk_sum
                print(
                    "  QK-only row ",
                    qr,
                    " head ",
                    h,
                    " got=",
                    o_host[(qr * H + h) * D],
                    " expected-fp16=",
                    qk_expected,
                )
        print("  QK-only exact-fp32 row0 =", qk_exact_row0)
        print("  QK-only probe correction err =", qk_expected_err)
        return qk_expected_err <= Float32(2.0e-6)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    var err = max_abs_err(
        o_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        total_q_S,
        H,
        D,
    )
    # 2e-3 matches the model's `rms_norm fp16` atol — same fp16-precision
    # floor.
    var tol = Float32(2.0e-3)
    var passed = err <= tol

    # Negative control: without its sinks the reference must be far from the
    # output, or the sink cases could pass with the sinks ignored.
    if has_sink:
        fa_paged_reference_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            kv_lookup_host.unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            H,
            Hkv,
            D,
            PS,
            local_window,
        )
        var err_no_sink = max_abs_err(
            o_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            total_q_S,
            H,
            D,
        )
        print("    err vs no-sink reference =", err_no_sink)
        passed = passed and err_no_sink > 10 * err

    # Determinism: re-run the same kernel into a fresh buffer and require
    # byte-identical output. Fp32-ref comparison can't catch sub-ULP drift
    # from VTCM-scratch contamination, but it's enough to flip a greedy
    # argmax once compounded across layers.
    var o_host_2 = List(length=o_elems, fill=Float16(0))
    var o_dev_2 = ctx.enqueue_create_buffer[.float16](o_elems)
    ctx.enqueue_copy(o_dev_2, o_host_2)
    ctx.synchronize()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        compiled,
        q_dev,
        kv_blocks_dev,
        o_dev_2,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        sinks_dev,
        sel_dev,
    )
    ctx.synchronize()
    ctx.enqueue_copy(o_host_2, o_dev_2)
    ctx.synchronize()

    var det_ok = True
    for i in range(o_elems):
        if o_host[i].cast[.float32]() != o_host_2[i].cast[.float32]():
            det_ok = False
            break
    passed = passed and det_ok

    comptime if selected_block_count > 0:
        # The dense HMX decode kernel walks decode only: given a request with
        # more than one query row it returns without writing (`hmx_dec_all_decode`
        # in `flash_attention_ragged_paged`), so a launch with draft tokens has
        # no dense kernel output and its dense side is the fp32 reference.
        var all_decode = True
        for b in range(batch_size):
            if q_lens[b] != 1:
                all_decode = False
        var mismatches = 0
        var vs_dense = Float32(0)
        # Dense values that are NaN, Inf, or still the sentinel (unwritten).
        var dense_bad = 0
        if all_decode:
            # The dense kernel over the same cache.
            comptime dense_func = fa_ragged_paged_kernel[
                num_cores=num_cores,
                n_heads=H,
                n_kv_heads=Hkv,
                head_dim=D,
                page_size=PS,
                local_window=local_window,
                fa_decode_hmx_kv_split=fa_decode_hmx_kv_split,
                hmx_dec_bn=hmx_dec_bn,
                hmx_dec_unit_cores=unit_cores_effective,
            ]
            var dense_compiled = ctx.compile_function[dense_func]()
            # A fresh device buffer is not zeroed: it can hold an earlier
            # buffer's contents (NaN included), so a row the dense kernel
            # skipped would compare against whatever was there.
            var o_dense = List(length=o_elems, fill=Float16(-7.0))
            var o_dev_dense = ctx.enqueue_create_buffer[.float16](o_elems)
            ctx.enqueue_copy(o_dev_dense, o_dense)
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
                ),
                dense_compiled,
                q_dev,
                kv_blocks_dev,
                o_dev_dense,
                qoffs_dev,
                clens_dev,
                lut_dev,
                max_pages_per_seq,
                num_layers,
                UInt32(layer_idx),
                batch_size,
                sinks_dev,
                Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
            )
            ctx.enqueue_copy(o_dense, o_dev_dense)
            ctx.synchronize()
            for i in range(o_elems):
                var sparse_v = o_host[i].cast[.float32]()
                var dense_v = o_dense[i].cast[.float32]()
                if o_host[i].to_bits() != o_dense[i].to_bits():
                    mismatches += 1
                if dense_v == Float32(-7.0) or dense_v - dense_v != Float32(0):
                    dense_bad += 1
                else:
                    vs_dense = max(vs_dense, abs(sparse_v - dense_v))
        else:
            var o_ref_dense = List(length=o_elems, fill=Float32(0))
            fa_paged_reference_fp32(
                q_host.unsafe_ptr(),
                kv_blocks_host.unsafe_ptr(),
                o_ref_dense.unsafe_ptr(),
                q_offsets_host.unsafe_ptr(),
                cache_lengths_host.unsafe_ptr(),
                kv_lookup_host.unsafe_ptr(),
                max_pages_per_seq,
                num_layers,
                layer_idx,
                batch_size,
                H,
                Hkv,
                D,
                PS,
                local_window,
            )
            for i in range(o_elems):
                var dense_v = o_ref_dense[i]
                if dense_v - dense_v != Float32(0):
                    dense_bad += 1
                else:
                    vs_dense = max(vs_dense, abs(o_ref[i] - dense_v))
        passed = passed and dense_bad == 0
        # All blocks equal the dense walk bit for bit (a window bounds the dense
        # walk, so only the reference applies there); a subset must differ from
        # dense by more than the error.
        if selection == SELECT_ALL and local_window == 0:
            passed = passed and all_decode and mismatches == 0
        elif selection != SELECT_ALL:
            passed = passed and vs_dense > err
        print(
            "    sparse k=",
            selected_block_count,
            " dense=",
            "kernel" if all_decode else "reference",
            " bit_mismatches=",
            mismatches,
            " dense_bad=",
            dense_bad,
            " vs_dense=",
            vs_dense,
        )

    print(
        "  ",
        label,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " group=",
        group_size,
        " D=",
        D,
        " PS=",
        PS,
        " B=",
        batch_size,
        " total_q_S=",
        total_q_S,
        " blocks=",
        total_blocks,
        " window=",
        local_window,
        " max_err=",
        err,
        " det=",
        "yes" if det_ok else "no",
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = sel_host^
    _ = sinks_host^
    return passed


def _det_val(idx: Int, salt: Int) -> Float16:
    # Position-deterministic pseudo-random value (depends only on idx+salt, NOT
    # on fill order), so row-0's attended inputs ([0,cache_len] K/V + Q[0]) are
    # byte-identical across different q_len runs.
    var s = UInt32(idx & 0x7FFFFFFF) ^ (UInt32(salt) << 20)
    if s == 0:
        s = UInt32(1)
    s ^= s << 13
    s ^= s >> 17
    s ^= s << 5
    return Float16(Float32(Int(s & 0xFFFF)) / Float32(65536.0) - 0.5)


def _fa_row0[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    ctx: DeviceContext,
    q_len: Int,
    cache_len: Int,
    row0_out: Pointer[Float16, MutAnyOrigin],
) raises:
    """Run the paged FA kernel for one seq (batch=1) at `q_len` over a
    position-deterministic cache, and copy back row 0's [H,D] output. Row 0
    (position cache_len) attends [0,cache_len]; those keys/values + Q[0] are
    filled by absolute index, so they are identical for any q_len.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime num_layers = 1
    comptime layer_idx = 0
    comptime FA_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=Hkv
    ]()

    var kv_len = cache_len + q_len
    var max_pages = ceildiv(kv_len, PS)
    if max_pages == 0:
        max_pages = 1

    var q_elems = q_len * H * D
    var kv_elems = max_pages * 2 * num_layers * PS * Hkv * D
    var o_elems = q_len * H * D

    var q_h = List(length=q_elems, fill=Float16(0))
    var kv_h = List(length=kv_elems, fill=Float16(0))
    var o_h = List(length=o_elems, fill=Float16(0))

    for qr in range(q_len):
        for h in range(H):
            for d in range(D):
                q_h[qr * H * D + h * D + d] = _det_val(
                    qr * 1000003 + h * 1009 + d, 1
                )

    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for c in range(kv_len):
        var page_idx, row_in_page = divmod(c, PS)
        var block_id = page_idx  # identity lut
        for kh in range(Hkv):
            for d in range(D):
                var k_off = (
                    block_id * block_stride
                    + k_layer_off
                    + row_in_page * row_stride
                    + kh * D
                    + d
                )
                var v_off = (
                    block_id * block_stride
                    + v_layer_off
                    + row_in_page * row_stride
                    + kh * D
                    + d
                )
                kv_h[k_off] = _det_val(c * 1000003 + kh * 1009 + d, 7)
                kv_h[v_off] = _det_val(c * 1000003 + kh * 1009 + d, 13)

    var qoffs_h: List[UInt32] = [0, UInt32(q_len)]
    var clens_h: List[UInt32] = [UInt32(cache_len)]
    var lut_h = List(
        length=max_pages, fill_with=lambda (p: Int) -> UInt32: UInt32(p)
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](2)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](1)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](max_pages)
    ctx.enqueue_copy(q_dev, q_h)
    ctx.enqueue_copy(kv_dev, kv_h)
    ctx.enqueue_copy(o_dev, o_h)
    ctx.enqueue_copy(qoffs_dev, qoffs_h)
    ctx.enqueue_copy(clens_dev, clens_h)
    ctx.enqueue_copy(lut_dev, lut_h)
    ctx.synchronize()

    comptime kernel_func = fa_ragged_paged_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
    ]
    var compiled = ctx.compile_function[kernel_func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        compiled,
        q_dev,
        kv_dev,
        o_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages,
        num_layers,
        UInt32(layer_idx),
        1,
        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
    )
    ctx.synchronize()
    ctx.enqueue_copy(o_h, o_dev)
    ctx.synchronize()

    for i in range(H * D):
        row0_out.unsafe_offset(i)[] = o_h[i]

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv_h^
    _ = qoffs_h^
    _ = clens_h^
    _ = lut_h^


def row0_qlen_compare[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
](
    ctx: DeviceContext, cache_len: Int, qa: Int, qb: Int, label: String
) raises -> Bool:
    """Row 0 output at q_len=qa vs q_len=qb over an identical cache. Same kernel
    + same row-0 data must be bit-identical. Any diff => the kernel's row-0
    output depends on q_len (the spec-decode greedy-vs-verify residual).
    """
    comptime HD = n_heads * head_dim
    var ra = List(length=HD, fill=Float16(0))
    var rb = List(length=HD, fill=Float16(0))
    _fa_row0[num_cores, n_heads, n_kv_heads, head_dim, page_size, local_window](
        ctx, qa, cache_len, ra.unsafe_ptr()
    )
    _fa_row0[num_cores, n_heads, n_kv_heads, head_dim, page_size, local_window](
        ctx, qb, cache_len, rb.unsafe_ptr()
    )
    var ndiff = 0
    var maxdiff = Float32(0.0)
    for i in range(HD):
        var a = ra[i].cast[.float32]()
        var b = rb[i].cast[.float32]()
        if a != b:
            ndiff += 1
        var e = abs(a - b)
        if e > maxdiff:
            maxdiff = e
    var ok = ndiff == 0
    print(
        "   ",
        label,
        " c=",
        cache_len,
        " q",
        qa,
        "-vs-q",
        qb,
        " bit-identical=",
        "YES" if ok else "NO",
        " ndiff=",
        ndiff,
        "/",
        HD,
        " maxdiff=",
        maxdiff,
    )
    return ok


def main() raises:
    print("== test_fa_ragged_paged: ragged FA with paged KV cache ==")

    comptime num_cores = 1 if FA_DEBUG_QK_ONLY else DRAGONFLY_NUM_CORES

    with DeviceContext.qaic() as ctx:
        # --- pure prefill (cache_lens_prior == 0) ---
        var ql_prefill = List[Int]()
        ql_prefill.append(64)
        ql_prefill.append(128)
        var cl_prefill = List[Int]()
        cl_prefill.append(0)
        cl_prefill.append(0)
        var t_prefill = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_prefill,
            cl_prefill,
            UInt32(0xBA66ED10),
            String("paged prefill   "),
        )
        comptime if FA_DEBUG_QK_ONLY:
            if not t_prefill:
                exit(1)
            return

        # --- pure decode (q=1, cl_prior varied) ---
        var ql_dec = List[Int]()
        ql_dec.append(1)
        ql_dec.append(1)
        ql_dec.append(1)
        ql_dec.append(1)
        var cl_dec = List[Int]()
        cl_dec.append(31)
        cl_dec.append(63)
        cl_dec.append(127)
        cl_dec.append(255)
        var t_dec = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_dec,
            cl_dec,
            UInt32(0xBA66ED11),
            String("paged decode B=4"),
        )

        # --- long-context decode ---
        var ql_long = List[Int]()
        ql_long.append(1)
        var cl_long = List[Int]()
        cl_long.append(1023)
        var t_long = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_long,
            cl_long,
            UInt32(0xBA66ED12),
            String("paged decode 1k "),
        )

        # --- chunked prefill (q mid-size, cl_prior > 0) ---
        var ql_chunk = List[Int]()
        ql_chunk.append(32)
        ql_chunk.append(64)
        var cl_chunk = List[Int]()
        cl_chunk.append(64)
        cl_chunk.append(96)
        var t_chunk = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_chunk,
            cl_chunk,
            UInt32(0xBA66ED13),
            String("paged chunked   "),
        )

        # --- GQA group=8, D=128 (Gemma 4 proxy) — decode at depth ---
        var ql_gemma = List[Int]()
        ql_gemma.append(1)
        ql_gemma.append(1)
        ql_gemma.append(1)
        var cl_gemma = List[Int]()
        cl_gemma.append(511)
        cl_gemma.append(383)
        cl_gemma.append(255)
        var t_gemma = run_paged_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
        ](
            ctx,
            ql_gemma,
            cl_gemma,
            UInt32(0xBA66ED14),
            String("paged gemma dec "),
        )

        # --- sliding-window + decode (Gemma 4 local-attn) ---
        var ql_sw_d = List[Int]()
        ql_sw_d.append(1)
        ql_sw_d.append(1)
        var cl_sw_d = List[Int]()
        cl_sw_d.append(199)
        cl_sw_d.append(99)
        var t_sw_d = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=64,
        ](
            ctx,
            ql_sw_d,
            cl_sw_d,
            UInt32(0xBA66ED15),
            String("paged sw decode "),
        )

        # --- sliding-window + chunked prefill ---
        var ql_sw_c = List[Int]()
        ql_sw_c.append(32)
        var cl_sw_c = List[Int]()
        cl_sw_c.append(128)
        var t_sw_c = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=32,
        ](
            ctx,
            ql_sw_c,
            cl_sw_c,
            UInt32(0xBA66ED16),
            String("paged sw chunk  "),
        )

        # --- partial Q-tile, full causal (q_len % BM != 0) ---
        # Exercises the mask-loop padding path in _fa_per_tile_body for a
        # non-decode partial tile.
        var ql_partial = List[Int]()
        ql_partial.append(17)
        var cl_partial = List[Int]()
        cl_partial.append(0)
        var t_partial = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_partial,
            cl_partial,
            UInt32(0xBA66ED18),
            String("paged partial17 "),
        )

        # --- full tile + 1-row partial in one launch (q_len=33) ---
        # Two q_tiles per (b, h): full then 1-row partial reusing the same
        # VTCM scratch. The hardest cross-work-unit padding case in a
        # single launch.
        var ql_full_p = List[Int]()
        ql_full_p.append(33)
        var cl_full_p = List[Int]()
        cl_full_p.append(0)
        var t_full_p = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
        ](
            ctx,
            ql_full_p,
            cl_full_p,
            UInt32(0xBA66ED19),
            String("paged 33=32+1   "),
        )

        # --- page_size > BN check (page_size=256, BN=64) ---
        var ql_ps256 = List[Int]()
        ql_ps256.append(64)
        var cl_ps256 = List[Int]()
        cl_ps256.append(192)
        var t_ps256 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=256,
        ](
            ctx,
            ql_ps256,
            cl_ps256,
            UInt32(0xBA66ED17),
            String("paged ps=256    "),
        )

        # --- Gemma 4 global D=512 tile-path (bulk budget overflow) ---
        # Exercises the tile-path branch of the paged FA kernel: with
        # head_dim=512, kv_len=4096, bulk_kv_bytes = 64*64*512*2 = 4 MiB
        # per array, which exceeds the 2 MiB BULK_PER_ARRAY_BUDGET →
        # bulk_fits=False → kv_pre_converted=False → per-tile DMA + convert
        # ring runs. This is the path production Gemma 4 hits for long
        # context; without this case the tile-path has zero unit-test
        # coverage.
        var ql_d512 = List[Int]()
        ql_d512.append(64)
        var cl_d512 = List[Int]()
        cl_d512.append(4032)
        var t_d512 = run_paged_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
        ](
            ctx,
            ql_d512,
            cl_d512,
            UInt32(0xBA66ED1A),
            String("paged D=512 tile"),
        )

        # --- Gemma 4 global D=512 tile-path with PARTIAL last KV tile ---
        # kv_len=4093 (not a multiple of BN=64): last tile has kv_rows=61,
        # triggering the tile-path zero-pad. Exercises the pre-convert
        # rendezvous under its data-hazard role -- each HVX thread zeros
        # its slice of the trailing rows, then the multi-thread crouton
        # convert reads across all rows. Without the pre-convert barrier
        # (5-thread team barrier before Stage 2.1, 4-thread intra-HVX
        # named barrier after), convert could read still-uninitialized
        # rows and propagate garbage into Q·K^T. The bulk-path caller
        # skips zero-pad (relies on softmax mask), but tile-path zero-pads
        # so partial-tile behavior gets a distinct code path.
        var ql_d512_p = List[Int]()
        ql_d512_p.append(61)
        var cl_d512_p = List[Int]()
        cl_d512_p.append(4032)
        var t_d512_p = run_paged_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
        ](
            ctx,
            ql_d512_p,
            cl_d512_p,
            UInt32(0xBA66ED1B),
            String("paged D=512 partl"),
        )

        # --- one sequence past 1024 pages per row ---
        # 1100 pages x 128 tokens: the VTCM table copy holds 32 x 1024
        # entries in total, so a single sequence this deep fits only under
        # the total bound. Few query rows against the long cache, one KV
        # head, Gemma 4's global head dim.
        var ql_deep = List[Int]()
        ql_deep.append(4)
        var cl_deep = List[Int]()
        cl_deep.append(140796)
        var t_deep = run_paged_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            o_fill_sentinel=True,
        ](
            ctx,
            ql_deep,
            cl_deep,
            UInt32(0xBA66ED50),
            String("paged deep 1100pg"),
        )

        print()
        print(
            "== EXPERIMENTAL decode version: heads-as-rows M-tile + kv split =="
        )
        # Same kernel, `fa_decode_hmx_kv_split=True`: every (batch, kv_head) is
        # one M-tile whose rows are the group's q heads, the KV range is split
        # across all cores and tree-reduced. Same fp32 reference + tolerance +
        # determinism gate as every case above. Per-device TP=4 GLOBAL shard
        # (8q/1kv/D512): 2 tiles => 14 empty slices; 16 tiles => exactly one per
        # core; 17 => ragged remainder.
        var ql_hmx_1 = List[Int]()
        ql_hmx_1.append(1)
        var cl_hmx_128 = List[Int]()
        cl_hmx_128.append(127)
        var t_hmx_128 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_hmx_1,
            cl_hmx_128,
            UInt32(0xBA66ED30),
            String("hmx glob kv=128  "),
        )
        var cl_hmx_1024 = List[Int]()
        cl_hmx_1024.append(1023)
        var t_hmx_1024 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_hmx_1,
            cl_hmx_1024,
            UInt32(0xBA66ED31),
            String("hmx glob kv=1024 "),
        )
        var cl_hmx_1025 = List[Int]()
        cl_hmx_1025.append(1024)
        var t_hmx_1025 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_hmx_1,
            cl_hmx_1025,
            UInt32(0xBA66ED32),
            String("hmx glob kv=1025 "),
        )
        # Deep enough that a per-core slice spans more than one CR chunk
        # (chunk_cap_tiles=16 at D=512 => > 16*16*64 keys).
        var cl_hmx_20k = List[Int]()
        cl_hmx_20k.append(20000)
        var t_hmx_20k = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_hmx_1,
            cl_hmx_20k,
            UInt32(0xBA66ED33),
            String("hmx glob kv=20001"),
        )
        # Mixed-depth batch: each batch is its own split + reduce.
        var ql_hmx_4 = List[Int]()
        ql_hmx_4.append(1)
        ql_hmx_4.append(1)
        ql_hmx_4.append(1)
        ql_hmx_4.append(1)
        var cl_hmx_mix = List[Int]()
        cl_hmx_mix.append(31)
        cl_hmx_mix.append(1000)
        cl_hmx_mix.append(2047)
        cl_hmx_mix.append(5000)
        var t_hmx_mix = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_hmx_4,
            cl_hmx_mix,
            UInt32(0xBA66ED34),
            String("hmx glob B=4 mix "),
        )
        # Several kv heads (the per-(batch, kv_head) loop) and a group of 8 at
        # D=128; and group_size == 1 (one real row per tile) at D=64.
        var t_hmx_gemma = run_paged_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](
            ctx,
            ql_gemma,
            cl_gemma,
            UInt32(0xBA66ED35),
            String("hmx gemma proxy  "),
        )
        var t_hmx_g1 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            fa_decode_hmx_kv_split=True,
        ](ctx, ql_dec, cl_dec, UInt32(0xBA66ED36), String("hmx group=1 B=4  "))
        var t_hmx = (
            t_hmx_128
            and t_hmx_1024
            and t_hmx_1025
            and t_hmx_20k
            and t_hmx_mix
            and t_hmx_gemma
            and t_hmx_g1
        )

        print()
        print("== HMX key-split decode, 128-key tiles (hmx_dec_bn=128) ==")
        # Same kernel and reference as the 64-key cases above, with a 128-row
        # K/V ring slot and a 128-column S/P tile. Gemma-4 TP=4 global shard
        # (8q/1kv/D512), the unsharded global layer (32q/4kv/D512) and a
        # MiniMax M3 shard (16q/1kv/D128). Depths cover a lone partial tile,
        # exact multiples, a one-key tail and a slice spanning several chunks.
        var ql_bn_1 = List[Int]()
        ql_bn_1.append(1)
        var cl_bn_127 = List[Int]()
        cl_bn_127.append(127)
        var t_bn_g8_127 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_127,
            UInt32(0xBA66ED40),
            String("bn128 g8 kv=128   "),
        )
        var cl_bn_1024 = List[Int]()
        cl_bn_1024.append(1023)
        var t_bn_g8_1024 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_1024,
            UInt32(0xBA66ED41),
            String("bn128 g8 kv=1024  "),
        )
        var cl_bn_1025 = List[Int]()
        cl_bn_1025.append(1024)
        var t_bn_g8_1025 = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_1025,
            UInt32(0xBA66ED42),
            String("bn128 g8 kv=1025  "),
        )
        var cl_bn_20k = List[Int]()
        cl_bn_20k.append(20000)
        var t_bn_g8_20k = run_paged_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_20k,
            UInt32(0xBA66ED43),
            String("bn128 g8 kv=20001 "),
        )
        var t_bn_g32 = run_paged_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_1025,
            UInt32(0xBA66ED44),
            String("bn128 H32/4 D512  "),
        )
        var t_bn_m3 = run_paged_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            fa_decode_hmx_kv_split=True,
            hmx_dec_bn=128,
        ](
            ctx,
            ql_bn_1,
            cl_bn_1025,
            UInt32(0xBA66ED45),
            String("bn128 M3 H16 D128 "),
        )
        var t_hmx_bn128 = (
            t_bn_g8_127
            and t_bn_g8_1024
            and t_bn_g8_1025
            and t_bn_g8_20k
            and t_bn_g32
            and t_bn_m3
        )

        print()
        print("== row-0 q_len invariance (spec greedy-vs-verify root cause) ==")
        # Global per-device (8q/1kv/D512), pure split-barrier prefill: this
        # harness calls flash_attention_ragged_paged directly, so EVERY q_len
        # runs the SAME kernel (no decode fast-path). Row 0 attends the same
        # keys at any q_len, so its output MUST be bit-identical across q_len --
        # any diff is a real kernel bug. Regression (now fixed): q_rows==1 +
        # num_chunks>=2 (cache >= 16*64 = 1024) tripped the per-chunk
        # convert->QK gate a chunk early, so the lone last chunk's QK read a
        # stale CR slot. Every case below must be bit-identical.
        var t_r0_c1024_q1 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 1024, 1, 5, String("glob c1024 q1 vs q5 (nchunks>=2)"))
        var t_r0_c1024_q2 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 1024, 2, 5, String("glob c1024 q2 vs q5 (nchunks>=2)"))
        # c=1025: like c1024 (num_chunks>=2, tile 16 alone in chunk 1) but the
        # lone last-chunk tile has kv_rows==2, confirming the fix is not
        # specific to a kv_rows==1 last tile.
        var t_r0_c1025_q1 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 1025, 1, 5, String("glob c1025 q1 vs q5 (kvrows==2)"))
        var t_r0_c4096_q2 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 4096, 2, 5, String("glob c4096 q2 vs q5 (deep)"))
        # num_chunks==1 controls (cache < 1024): chunk 0's convert->QK gate is
        # always correct, so these pass before and after the fix.
        var t_r0_c1000_q1 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 1000, 1, 5, String("glob c1000 q1 vs q5 (1 chunk)"))
        var t_r0_c1000_q2 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 1000, 2, 5, String("glob c1000 q2 vs q5 (1 chunk)"))
        var t_r0_c896_q1 = row0_qlen_compare[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
        ](ctx, 896, 1, 5, String("glob c896 q1 vs q5 (1 chunk)"))
        var t_r0 = (
            t_r0_c1024_q1
            and t_r0_c1024_q2
            and t_r0_c1025_q1
            and t_r0_c4096_q2
            and t_r0_c1000_q1
            and t_r0_c1000_q2
            and t_r0_c896_q1
        )

        # --- attention sinks, gpt-oss per-device shape (TP=4) ---
        var t_sink_p = run_paged_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            has_sink=True,
        ](
            ctx,
            [72, 200],
            [0, 0],
            UInt32(0xBA66ED40),
            String("sinks prefill   "),
        )
        var t_sink_c = run_paged_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            has_sink=True,
        ](
            ctx,
            [37, 1, 130],
            [0, 50, 300],
            UInt32(0xBA66ED41),
            String("sinks chunked   "),
        )
        var t_sink_sw = run_paged_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            local_window=128,
            has_sink=True,
        ](
            ctx,
            [300, 1],
            [0, 400],
            UInt32(0xBA66ED42),
            String("sinks sw=128    "),
        )
        var t_sink = t_sink_p and t_sink_c and t_sink_sw

        # --- block-sparse HMX decode (heads-as-rows, key range split): each
        # (token, KV head) is a unit with its own score-ordered list, and the
        # cores split the list slots. M3 shapes, one 128-key tile per block. ---
        var t_hmx_sparse = True
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ALL,
            ](
                ctx,
                [1],
                [2047],
                UInt32(1526726657),
                String("hmx M3 shard all kv=2k"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](
                ctx,
                [1],
                [32767],
                UInt32(1526726658),
                String("hmx M3 shard rows kv=32k"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](
                ctx,
                [1],
                [299],
                UInt32(1526726659),
                String("hmx M3 shard rows kv=300 pad"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1526726660),
                String("hmx M3 shard rows b8 mixed"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ALL,
            ](
                ctx,
                [1],
                [2047],
                UInt32(1526726661),
                String("hmx M3 full all kv=2k"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1526726662),
                String("hmx M3 full rows b4 mixed"),
            )
            and t_hmx_sparse
        )
        # --- Unit slots: `hmx_dec_unit_cores` cores per (token, KV head) unit,
        # the other cores on other units. Draft tokens are units of their own
        # (own list, own position); -1 sits inside the lists in the HOLES cases.
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503873),
                String("hmx M3 shard rows b8 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=2,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503874),
                String("hmx M3 shard rows b8 g=2"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503875),
                String("hmx M3 shard rows b8 g=4"),
            )
            and t_hmx_sparse
        )
        # A unit of 8 cores needs 8 cores: not on aic200 (4).
        comptime if num_cores >= 8:
            t_hmx_sparse = (
                run_paged_shape[
                    num_cores=num_cores,
                    n_heads=16,
                    n_kv_heads=1,
                    head_dim=128,
                    page_size=128,
                    fa_decode_hmx_kv_split=True,
                    selected_block_count=16,
                    selection=SELECT_ROW_SUBSETS,
                    hmx_dec_unit_cores=8,
                ](
                    ctx,
                    [1, 1, 1, 1, 1, 1, 1, 1],
                    [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                    UInt32(1543503876),
                    String("hmx M3 shard rows b8 g=8"),
                )
                and t_hmx_sparse
            )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503877),
                String("hmx M3 shard holes b8 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503878),
                String("hmx M3 shard holes b8 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=0,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1543503879),
                String("hmx M3 shard holes b8 g=16"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1543503880),
                String("hmx M3 full rows b4 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1],
                [2047, 4095],
                UInt32(1543503881),
                String("hmx M3 full holes b2 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1543503882),
                String("hmx M3 full rows b4 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1],
                [2047, 4095],
                UInt32(1543503883),
                String("hmx M3 full holes b2 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [2, 3, 4, 5],
                [2046, 8190, 4093, 32760],
                UInt32(1543503884),
                String("hmx M3 shard spec 2..5 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [2, 3, 4, 5],
                [2046, 8190, 4093, 32760],
                UInt32(1543503885),
                String("hmx M3 shard spec 2..5 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=0,
            ](
                ctx,
                [2, 3, 4, 5],
                [2046, 8190, 4093, 32760],
                UInt32(1543503886),
                String("hmx M3 shard spec 2..5 g=16"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [2, 5],
                [8190, 4093],
                UInt32(1543503887),
                String("hmx M3 full spec 2,5 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=32,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1],
                [2047, 4095, 299],
                UInt32(1543503888),
                String("hmx dense gemma proxy g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=32,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1],
                [2047, 4095, 299],
                UInt32(1543503889),
                String("hmx dense gemma proxy g=4"),
            )
            and t_hmx_sparse
        )
        # GLM-5.3 at TP1 spans two full row blocks over one KV head,
        # which unit slots take as one head group, not one per block.
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1543503890),
                String("hmx M3 two blocks rows b4 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=2,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1543503891),
                String("hmx M3 two blocks holes b4 g=2"),
            )
            and t_hmx_sparse
        )
        # -1 at every core count, with draft tokens, and rows with nothing
        # selected (the output row must be 0).
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=2,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1250001),
                String("hmx M3 shard holes b8 g=2"),
            )
            and t_hmx_sparse
        )
        # A unit of 8 cores needs 8 cores: not on aic200 (4).
        comptime if num_cores >= 8:
            t_hmx_sparse = (
                run_paged_shape[
                    num_cores=num_cores,
                    n_heads=16,
                    n_kv_heads=1,
                    head_dim=128,
                    page_size=128,
                    fa_decode_hmx_kv_split=True,
                    selected_block_count=16,
                    selection=SELECT_HOLES,
                    hmx_dec_unit_cores=8,
                ](
                    ctx,
                    [1, 1, 1, 1, 1, 1, 1, 1],
                    [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                    UInt32(1250002),
                    String("hmx M3 shard holes b8 g=8"),
                )
                and t_hmx_sparse
            )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_HOLES,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [2, 3, 4, 5],
                [2046, 8190, 4093, 32760],
                UInt32(1250003),
                String("hmx M3 shard holes spec 2..5 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                hmx_dec_unit_cores=0,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1250004),
                String("hmx M3 shard empty rows b8 g=0"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                hmx_dec_unit_cores=1,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1250005),
                String("hmx M3 shard empty rows b8 g=1"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1, 1, 1, 1, 1, 1],
                [2047, 8191, 299, 127, 4095, 16383, 999, 2499],
                UInt32(1250006),
                String("hmx M3 shard empty rows b8 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [2, 3, 4, 5],
                [2046, 8190, 4093, 32760],
                UInt32(1250007),
                String("hmx M3 shard empty rows spec 2..5 g=4"),
            )
            and t_hmx_sparse
        )
        t_hmx_sparse = (
            run_paged_shape[
                num_cores=num_cores,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                fa_decode_hmx_kv_split=True,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                hmx_dec_unit_cores=4,
            ](
                ctx,
                [1, 1, 1, 1],
                [8191, 2047, 299, 4095],
                UInt32(1250008),
                String("hmx M3 full empty rows b4 g=4"),
            )
            and t_hmx_sparse
        )
        print("  hmx block-sparse : ", "PASS" if t_hmx_sparse else "FAIL")

        print()
        print("==== summary ====")
        print("  paged prefill    : ", "PASS" if t_prefill else "FAIL")
        print("  paged decode B=4 : ", "PASS" if t_dec else "FAIL")
        print("  paged decode 1k  : ", "PASS" if t_long else "FAIL")
        print("  paged chunked    : ", "PASS" if t_chunk else "FAIL")
        print("  paged gemma dec  : ", "PASS" if t_gemma else "FAIL")
        print("  paged sw decode  : ", "PASS" if t_sw_d else "FAIL")
        print("  paged sw chunk   : ", "PASS" if t_sw_c else "FAIL")
        print("  paged partial17  : ", "PASS" if t_partial else "FAIL")
        print("  paged 33=32+1    : ", "PASS" if t_full_p else "FAIL")
        print("  paged ps=256     : ", "PASS" if t_ps256 else "FAIL")
        print("  paged D=512 tile : ", "PASS" if t_d512 else "FAIL")
        print("  paged D=512 partl: ", "PASS" if t_d512_p else "FAIL")
        print("  paged deep 1100pg: ", "PASS" if t_deep else "FAIL")
        print("  row0 q_len inv   : ", "PASS" if t_r0 else "FAIL")
        print("  hmx kvsplit version   : ", "PASS" if t_hmx else "FAIL")
        print("  hmx kvsplit bn=128    : ", "PASS" if t_hmx_bn128 else "FAIL")
        print("  attention sinks  : ", "PASS" if t_sink else "FAIL")

        var all_pass = (
            t_prefill
            and t_dec
            and t_long
            and t_chunk
            and t_gemma
            and t_sw_d
            and t_sw_c
            and t_partial
            and t_full_p
            and t_ps256
            and t_d512
            and t_d512_p
            and t_deep
            and t_r0
            and t_hmx
            and t_hmx_bn128
            and t_sink
            and t_hmx_sparse
        )
        if not all_pass:
            exit(1)
