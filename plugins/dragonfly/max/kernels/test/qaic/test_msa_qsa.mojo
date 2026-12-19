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

from std.math import abs, ceildiv, exp, isfinite, max, sqrt
from std.testing import assert_equal, assert_raises, assert_true
from std.utils.numerics import nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.msa_prefill import (
    MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    _msa_selected_launch,
    msa_selected_attention_dispatch,
    msa_selected_attention_mxint8_dispatch,
)
from builtin_kernels.qaic.rope_split_store import (
    mxint8_block,
    mxint8_row_stride,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

# Selected-attention tests. The int8 cases cover split scale pages and fused
# rows (codes then scales); the fused read must match the split one bit for bit.

# 64 full 32-key tiles plus a 3-key tail tile.
comptime WIDE_SELECTION: Int = 2051


def _sample(index: Int, salt: UInt32) -> Float16:
    var bits = UInt32(index) + salt
    bits ^= bits >> 16
    bits *= 0x7FEB352D
    bits ^= bits >> 15
    bits *= 0x846CA68B
    bits ^= bits >> 16
    return (Float32(Int(bits & 1023)) / 1024 - 0.5).cast[.float16]()


def _mxint8_scale(
    batch: Int, token: Int, head: Int, block: Int, kind: Int
) -> Float16:
    var code = (batch * 11 + token * 3 + head * 5 + block * 7 + kind * 13) % 17
    return (Float32(25 + 8 * code) / 16384).cast[.float16]()


def _run_selected[
    D: Int,
    G: Int,
    HKV: Int,
    block_selection: Bool = False,
    kv_dtype: DType = .float16,
    pv_overflow: Bool = False,
    numerics: StaticString = "",
    max_width: Int = WIDE_SELECTION,
    fused: Bool = False,
    key_split_max_items: Int = DRAGONFLY_NUM_CORES,
    key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
](
    ctx: DeviceContext,
    q_lengths: List[Int],
    context_lengths: List[Int],
    row_counts: List[Int],
    selection_width: Int,
    page_size: Int,
) raises -> List[Float16]:
    """Checks one selected-attention launch against the f64 oracle and
    returns its output. `fused` packs the int8 codes and scales into the
    fused rows the rope store writes, instead of separate scale pages."""
    comptime assert kv_dtype == .float16 or kv_dtype == .int8
    comptime assert not fused or (kv_dtype == .int8 and D % 128 == 0)
    comptime HQ = G * HKV
    comptime MXB = mxint8_block[D]()
    comptime SCALE_BLOCKS = D // MXB
    comptime NUM_LAYERS = 2
    comptime LAYER = 1
    comptime GUARD = 32 * D
    comptime ROW_STRIDE = mxint8_row_stride[D]() if fused else 0
    comptime SENTINEL = Float16(-123)
    comptime SCALE = Float32(0) if numerics == "zero_scale" else Float32(
        1
    ) / sqrt(Float32(D))
    var batch = len(q_lengths)
    assert_equal(len(context_lengths), batch)
    var offsets = List[UInt32](length=batch + 1, fill=0)
    var source_offsets = List[Int](length=batch + 1, fill=0)
    var num_pages = 0
    var lut_stride = 0
    for b in range(batch):
        offsets[b + 1] = offsets[b] + UInt32(q_lengths[b])
        source_offsets[b + 1] = source_offsets[b] + context_lengths[b]
        var pages = ceildiv(context_lengths[b], page_size)
        num_pages += pages
        lut_stride = max(lut_stride, pages)
    # Poison stride padding as well as unused tokens and layers in the cache.
    lut_stride += 2
    var total_q = Int(offsets[batch])
    assert_equal(len(row_counts), total_q)
    var q_elems = total_q * HQ * D
    var source_elems = source_offsets[batch] * HKV * D
    var kv_elems = num_pages * 2 * NUM_LAYERS * page_size * HKV * D
    var scales_lut_stride = lut_stride + 3
    var scale_elems = 0
    var scales_lookup_elems = 0
    comptime if kv_dtype == .int8:
        scale_elems = (
            num_pages * 2 * NUM_LAYERS * page_size * HKV * SCALE_BLOCKS
        )
        scales_lookup_elems = batch * scales_lut_stride
    var fused_elems = 0
    comptime if fused:
        fused_elems = num_pages * 2 * NUM_LAYERS * page_size * HKV * ROW_STRIDE
    var q = List[Float16](length=q_elems, fill=0)
    var keys = List[Float16](length=source_elems, fill=0)
    var values = List[Float16](length=source_elems, fill=0)
    var kv_fill: Scalar[kv_dtype]
    comptime if kv_dtype == .float16:
        kv_fill = nan[DType.float16]().cast[kv_dtype]()
    else:
        kv_fill = Int8(-128).cast[kv_dtype]()
    var kv = List[Scalar[kv_dtype]](length=kv_elems, fill=kv_fill)
    var scales = List[Float16](length=scale_elems, fill=nan[DType.float16]())
    # Every fused row starts as -128 codes, NaN scales and -128 padding.
    var fused_kv = List[Int8](length=fused_elems, fill=-128)
    var fused_ptr = fused_kv.unsafe_ptr()
    comptime if fused:
        for row in range(fused_elems // ROW_STRIDE):
            for block in range(SCALE_BLOCKS):
                fused_ptr.unsafe_offset(
                    row * ROW_STRIDE + D + 2 * block
                ).unsafe_bitcast[Float16]().unsafe_write(nan[DType.float16]())
    var lookup = List[UInt32](length=batch * lut_stride, fill=0xFFFFFFFF)
    var scales_lookup = List[UInt32](
        length=scales_lookup_elems, fill=0xFFFFFFFF
    )
    var selections = List[Int32](
        length=total_q * selection_width, fill=0x7FFFFFFF
    )
    var counts = List[Int32](length=total_q, fill=0)
    for i in range(q_elems):
        comptime if numerics == "tail":
            q[i] = Float16(1) if i % D == 0 else Float16(0)
        elif numerics == "inf_scores":
            q[i] = Float16(256) if i % D == 0 else Float16(0)
        elif pv_overflow or numerics != "":
            q[i] = 0
        elif kv_dtype == .int8:
            # Binary scaling is exact before QK, isolating dequantization.
            q[i] = Float16(0.5) if _sample(i, 17) >= 0 else Float16(-0.5)
        else:
            q[i] = _sample(i, 17)

    var next_page = 0
    for b in range(batch):
        var context = context_lengths[b]
        for page in range(ceildiv(context, page_size)):
            lookup[b * lut_stride + page] = UInt32(num_pages - 1 - next_page)
            comptime if kv_dtype == .int8:
                scales_lookup[b * scales_lut_stride + page] = UInt32(
                    (next_page + 1) % num_pages
                )
            next_page += 1
        for token in range(context):
            var physical_page = Int(lookup[b * lut_stride + token // page_size])
            var k_base = (
                (
                    ((physical_page * 2) * NUM_LAYERS + LAYER) * page_size
                    + token % page_size
                )
                * HKV
                * D
            )
            var v_base = k_base + NUM_LAYERS * page_size * HKV * D
            var source_base = (source_offsets[b] + token) * HKV * D
            comptime if kv_dtype == .int8:
                var scale_page = Int(
                    scales_lookup[b * scales_lut_stride + token // page_size]
                )
                var k_scale_base = (
                    (
                        ((scale_page * 2) * NUM_LAYERS + LAYER) * page_size
                        + token % page_size
                    )
                    * HKV
                    * SCALE_BLOCKS
                )
                var v_scale_base = (
                    k_scale_base + NUM_LAYERS * page_size * HKV * SCALE_BLOCKS
                )
                for head in range(HKV):
                    # The fused row of this head: codes, then scales.
                    var fused_k = (
                        (
                            ((physical_page * 2) * NUM_LAYERS + LAYER)
                            * page_size
                            + token % page_size
                        )
                        * HKV
                        + head
                    ) * ROW_STRIDE
                    var fused_v = fused_k + (
                        NUM_LAYERS * page_size * HKV * ROW_STRIDE
                    )
                    for block in range(SCALE_BLOCKS):
                        var k_scale = _mxint8_scale(b, token, head, block, 0)
                        var v_scale = _mxint8_scale(b, token, head, block, 1)
                        comptime if pv_overflow:
                            k_scale = 1
                            v_scale = 64
                        var scale_offset = head * SCALE_BLOCKS + block
                        scales[k_scale_base + scale_offset] = k_scale
                        scales[v_scale_base + scale_offset] = v_scale
                        comptime if fused:
                            fused_ptr.unsafe_offset(
                                fused_k + D + 2 * block
                            ).unsafe_bitcast[Float16]().unsafe_write(k_scale)
                            fused_ptr.unsafe_offset(
                                fused_v + D + 2 * block
                            ).unsafe_bitcast[Float16]().unsafe_write(v_scale)
                        for d in range(MXB):
                            var hd = head * D + block * MXB + d
                            var source = source_base + hd
                            var k_code = Int8(
                                Int(Float32(_sample(source, 101)) * 254)
                            )
                            var v_code = Int8(
                                Int(Float32(_sample(source, 307)) * 254)
                            )
                            comptime if pv_overflow:
                                k_code = 0
                                v_code = 64
                            kv[k_base + hd] = k_code.cast[kv_dtype]()
                            kv[v_base + hd] = v_code.cast[kv_dtype]()
                            comptime if fused:
                                fused_ptr.unsafe_offset(
                                    fused_k + block * MXB + d
                                ).unsafe_write(k_code)
                                fused_ptr.unsafe_offset(
                                    fused_v + block * MXB + d
                                ).unsafe_write(v_code)
                            # Widen the stored codes and known FP16 scales on
                            # the CPU, then round once to the kernel's FP16 KV.
                            keys[source] = (
                                Float64(k_code) * Float64(k_scale)
                            ).cast[.float16]()
                            values[source] = (
                                Float64(v_code) * Float64(v_scale)
                            ).cast[.float16]()
            else:
                for hd in range(HKV * D):
                    var source = source_base + hd
                    comptime if numerics == "tail":
                        keys[source] = Float16(
                            -176
                        ) if token == 1 and hd % D == 0 else Float16(0)
                        values[source] = Float16(
                            1024
                        ) if token == 1 else Float16(0)
                    elif numerics == "inf_scores":
                        keys[source] = Float16(256) if hd % D == 0 else Float16(
                            0
                        )
                        values[source] = _sample(source, 307)
                    elif numerics == "tiny" or numerics == "zero_scale":
                        keys[source] = 0
                        values[source] = Float16(
                            1.0 / (1 << 21)
                        ) if numerics == "tiny" else Float16(1)
                    elif pv_overflow:
                        keys[source] = 0
                        values[source] = 4096
                    else:
                        keys[source] = _sample(source, 101)
                        values[source] = _sample(source, 307)
                        # Make losing the final entries of the last tile
                        # visible.
                        if context > selection_width and token == context - 2:
                            values[source] += 16
                    kv[k_base + hd] = keys[source].cast[kv_dtype]()
                    kv[v_base + hd] = values[source].cast[kv_dtype]()

        for row in range(Int(offsets[b]), Int(offsets[b + 1])):
            var count = row_counts[row]
            assert_true(0 <= count and count <= selection_width)
            counts[row] = Int32(count)
            for j in range(count):
                var token: Int
                comptime if numerics != "":
                    token = j
                elif block_selection:
                    # Mix coalescible runs with runs crossing reversed pages,
                    # including pages near the end of a long lookup table.
                    var block = (j // 4) % 3
                    var base = page_size - 2
                    if block == 1:
                        base = page_size + 4
                    elif block == 2:
                        base = (context // page_size - 1) * page_size - 2
                    token = base + j % 4
                else:
                    token = (j * 37 + row * 13 + 7) % context
                    # Unequal multiplicities expose deduplication. These indices
                    # exceed the query-row position: selection is already causal.
                    if j % 4 == 0:
                        token = context - 1
                    if count > 1 and j >= max(1, count - 3):
                        token = context - 2
                selections[row * selection_width + j] = Int32(token)

    # The oracle reads logical source K/V, never the packed cache or page LUT.
    # Its work is proportional to selected tokens, not context squared.
    var expected = List[Float64](length=q_elems, fill=0)
    var weights = List[Float64](length=selection_width, fill=0)
    for b in range(batch):
        for row in range(Int(offsets[b]), Int(offsets[b + 1])):
            var count = row_counts[row]
            if count == 0:
                continue
            for head in range(HQ):
                var q_base = (row * HQ + head) * D
                var kv_head = head // G
                var max_score = Float64(-1.0e300)
                for j in range(count):
                    var token = Int(selections[row * selection_width + j])
                    var source_base = (
                        (source_offsets[b] + token) * HKV + kv_head
                    ) * D
                    var score = Float64(0)
                    for d in range(D):
                        score += Float64(q[q_base + d]) * Float64(
                            keys[source_base + d]
                        )
                    weights[j] = score * Float64(SCALE)
                    max_score = max(max_score, weights[j])
                var denom = Float64(0)
                for j in range(count):
                    weights[j] = exp(weights[j] - max_score)
                    denom += weights[j]
                for j in range(count):
                    var token = Int(selections[row * selection_width + j])
                    var source_base = (
                        (source_offsets[b] + token) * HKV + kv_head
                    ) * D
                    var weight = weights[j] / denom
                    for d in range(D):
                        expected[q_base + d] += weight * Float64(
                            values[source_base + d]
                        )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var offsets_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var selections_dev = ctx.enqueue_create_buffer[.int32](len(selections))
    var counts_dev = ctx.enqueue_create_buffer[.int32](total_q)
    var kv_dev = ctx.enqueue_create_buffer[kv_dtype](kv_elems)
    var lookup_dev = ctx.enqueue_create_buffer[.uint32](len(lookup))
    var output_dev = ctx.enqueue_create_buffer[.float16](q_elems + 2 * GUARD)
    ctx.enqueue_copy(q_dev, q.unsafe_ptr())
    ctx.enqueue_copy(offsets_dev, offsets.unsafe_ptr())
    ctx.enqueue_copy(selections_dev, selections.unsafe_ptr())
    ctx.enqueue_copy(counts_dev, counts.unsafe_ptr())
    ctx.enqueue_copy(kv_dev, kv.unsafe_ptr())
    ctx.enqueue_copy(lookup_dev, lookup.unsafe_ptr())
    output_dev.enqueue_fill(SENTINEL)
    comptime if fused:
        var fused_dev = ctx.enqueue_create_buffer[.int8](fused_elems)
        ctx.enqueue_copy(fused_dev, fused_ptr)
        _msa_selected_launch[G, HKV, D, max_width, 0, 0, False, kv_dtype=.int8](
            output_dev.unsafe_ptr().unsafe_offset(GUARD),
            q_dev.unsafe_ptr(),
            offsets_dev.unsafe_ptr(),
            selections_dev.unsafe_ptr(),
            counts_dev.unsafe_ptr(),
            fused_dev.unsafe_ptr(),
            lookup_dev.unsafe_ptr(),
            total_q,
            batch,
            selection_width,
            page_size,
            lut_stride,
            NUM_LAYERS,
            LAYER,
            SCALE,
            ctx,
        )
        ctx.synchronize()
    elif kv_dtype == .int8:
        var scales_dev = ctx.enqueue_create_buffer[.float16](scale_elems)
        var scales_lookup_dev = ctx.enqueue_create_buffer[.uint32](
            scales_lookup_elems
        )
        ctx.enqueue_copy(scales_dev, scales.unsafe_ptr())
        ctx.enqueue_copy(scales_lookup_dev, scales_lookup.unsafe_ptr())
        msa_selected_attention_mxint8_dispatch[HQ, HKV, D, G, max_width](
            output_dev.unsafe_ptr().unsafe_offset(GUARD),
            q_dev.unsafe_ptr(),
            offsets_dev.unsafe_ptr(),
            selections_dev.unsafe_ptr(),
            counts_dev.unsafe_ptr(),
            kv_dev.unsafe_ptr().unsafe_bitcast[Int8](),
            lookup_dev.unsafe_ptr(),
            scales_dev.unsafe_ptr(),
            scales_lookup_dev.unsafe_ptr(),
            total_q,
            batch,
            selection_width,
            page_size,
            lut_stride,
            scales_lut_stride,
            NUM_LAYERS,
            LAYER,
            SCALE,
            ctx,
        )
        ctx.synchronize()
    else:
        msa_selected_attention_dispatch[
            HQ,
            HKV,
            D,
            G,
            max_width,
            key_split_max_items,
            key_split_item_blocks,
        ](
            output_dev.unsafe_ptr().unsafe_offset(GUARD),
            q_dev.unsafe_ptr(),
            offsets_dev.unsafe_ptr(),
            selections_dev.unsafe_ptr(),
            counts_dev.unsafe_ptr(),
            kv_dev.unsafe_ptr().unsafe_bitcast[Float16](),
            lookup_dev.unsafe_ptr(),
            total_q,
            batch,
            selection_width,
            page_size,
            lut_stride,
            NUM_LAYERS,
            LAYER,
            SCALE,
            ctx,
        )
    var got = List[Float16](length=q_elems + 2 * GUARD, fill=0)
    ctx.enqueue_copy(got.unsafe_ptr(), output_dev)
    ctx.synchronize()

    for i in range(GUARD):
        assert_equal(got[i], SENTINEL, "output prefix guard overwritten")
        assert_equal(
            got[GUARD + q_elems + i],
            SENTINEL,
            "output suffix guard overwritten",
        )
    var max_error = Float64(0)
    for row in range(total_q):
        for head in range(HQ):
            var head_error = Float64(0)
            var ref_max = Float64(0)
            for d in range(D):
                var i = (row * HQ + head) * D + d
                var actual = Float64(got[GUARD + i])
                assert_true(
                    isfinite(actual), "nonfinite selected attention output"
                )
                if row_counts[row] == 0:
                    assert_equal(
                        actual, Float64(0), "empty selection must write zero"
                    )
                comptime if pv_overflow:
                    if row_counts[row] > 0:
                        assert_equal(
                            actual,
                            Float64(4096),
                            "PV overflow with uniform attention",
                        )
                head_error = max(head_error, abs(actual - expected[i]))
                ref_max = max(ref_max, abs(expected[i]))
            max_error = max(max_error, head_error)
            # Match the MSA absolute/relative gate, applied per query head so
            # a large output in another row cannot hide a near-zero failure.
            assert_true(
                head_error <= 0.01 and head_error <= 0.1 * ref_max,
                String(
                    "selected attention mismatch: D=",
                    D,
                    " KV=",
                    kv_dtype,
                    " G=",
                    G,
                    " page=",
                    page_size,
                    " width=",
                    selection_width,
                    " row=",
                    row,
                    " head=",
                    head,
                    " max_abs=",
                    head_error,
                    " ref_max=",
                    ref_max,
                ),
            )
    print(
        "MSA selected attention: D=",
        D,
        " KV=",
        kv_dtype,
        " fused=",
        fused,
        " numerics=",
        numerics,
        " PV overflow=",
        pv_overflow,
        " G=",
        G,
        " Hkv=",
        HKV,
        " page=",
        page_size,
        " width=",
        selection_width,
        " max_abs=",
        max_error,
    )
    return got^


def _run_case[
    D: Int,
    G: Int,
    HKV: Int,
    block_selection: Bool = False,
    kv_dtype: DType = .float16,
    pv_overflow: Bool = False,
    numerics: StaticString = "",
    max_width: Int = WIDE_SELECTION,
](
    ctx: DeviceContext,
    q_lengths: List[Int],
    context_lengths: List[Int],
    row_counts: List[Int],
    selection_width: Int,
    page_size: Int,
) raises:
    _ = _run_selected[
        D, G, HKV, block_selection, kv_dtype, pv_overflow, numerics, max_width
    ](
        ctx,
        q_lengths,
        context_lengths,
        row_counts,
        selection_width,
        page_size,
    )


def _check_key_split_pinned[
    D: Int, G: Int, HKV: Int
](
    ctx: DeviceContext,
    q_lengths: List[Int],
    context_lengths: List[Int],
    row_counts: List[Int],
) raises:
    """Runs a launch with the decode key split forced on (zero exchange
    cost) and forced off (zero reach); both must match the oracle and,
    reducing in different orders, differ from each other."""
    var split = _run_selected[D, G, HKV, key_split_item_blocks=0](
        ctx, q_lengths, context_lengths, row_counts, WIDE_SELECTION, 32
    )
    var unsplit = _run_selected[D, G, HKV, key_split_max_items=0](
        ctx, q_lengths, context_lengths, row_counts, WIDE_SELECTION, 32
    )
    var differ = 0
    for i in range(len(split)):
        if split[i] != unsplit[i]:
            differ += 1
    assert_true(differ > 0, "the forced split ran the item partition")


def _check_fused_matches_split[
    D: Int, G: Int, HKV: Int, block_selection: Bool = False
](
    ctx: DeviceContext,
    q_lengths: List[Int],
    context_lengths: List[Int],
    row_counts: List[Int],
    selection_width: Int,
    page_size: Int,
) raises:
    """Runs the same codes and scales as fused rows and as split scale pages.
    Each matches the oracle; the two outputs, with guards, are bit-equal."""
    var fused = _run_selected[
        D, G, HKV, block_selection, kv_dtype=.int8, fused=True
    ](ctx, q_lengths, context_lengths, row_counts, selection_width, page_size)
    var split = _run_selected[D, G, HKV, block_selection, kv_dtype=.int8](
        ctx, q_lengths, context_lengths, row_counts, selection_width, page_size
    )
    assert_equal(len(fused), len(split))
    for i in range(len(fused)):
        assert_true(
            fused[i] == split[i],
            String("fused and split outputs differ at ", i),
        )


def main() raises:
    with DeviceContext.qaic() as ctx:
        # D=256 at two kv heads: an empty ragged segment, a full-width
        # selection, and contexts longer than the selection.
        _run_case[256, 12, 2](
            ctx,
            [2, 0, 1, 2],
            [4099, 37, 3001, 2117],
            [WIDE_SELECTION, 33, 0, 65, 1],
            WIDE_SELECTION,
            32,
        )
        # The kernel sized for exactly the launch's selection width.
        _run_case[256, 12, 2, max_width=65](
            ctx,
            [1, 2],
            [259, 389],
            [65, 32, 0],
            65,
            128,
        )
        # One kv head: full, short and mixed selections over a batch of
        # single-token sequences.
        _run_case[256, 6, 1](
            ctx,
            [2, 0, 1, 2],
            [4099, 37, 3001, 2117],
            [WIDE_SELECTION, 33, 0, 65, 1],
            WIDE_SELECTION,
            32,
        )
        _run_case[256, 6, 1](
            ctx,
            [1, 2],
            [259, 389],
            [65, 32, 0],
            65,
            128,
        )
        _run_case[256, 6, 1](
            ctx,
            [1, 1, 1, 1, 1, 1, 1, 1],
            [512, 128, 4099, 32, 256, 1024, 64, 768],
            [128, 32, WIDE_SELECTION, 16, 64, 256, 24, 192],
            WIDE_SELECTION,
            32,
        )
        with assert_raises(contains="selection width"):
            _run_case[128, 3, 2, max_width=32](ctx, [1], [77], [7], 33, 24)
        _run_case[128, 3, 2](
            ctx,
            [2, 1],
            [77, 53],
            [7, 1, 0],
            7,
            24,
        )
        _run_case[64, 1, 2](
            ctx,
            [2, 1],
            [77, 53],
            [33, 0, 31],
            33,
            24,
        )
        # Four-token runs start at 22, 28, and 25966 in the long sequence.
        # Its lookup stride is 1086; the high run crosses pages 1081/1082.
        _run_case[64, 4, 2, block_selection=True](
            ctx,
            [1, 2],
            [101, 26003],
            [36, 69, 0],
            69,
            24,
        )
        var q_lengths = List[Int](length=32, fill=1)
        var contexts = List[Int](length=32, fill=131)
        var counts = List[Int](length=32, fill=1)
        counts[0] = 0
        counts[31] = 0
        _run_case[64, 32, 1](ctx, q_lengths, contexts, counts, 1, 128)
        # More query rows than cores exercise repeated scheduler items and
        # boundaries on both sides of row 32.
        _run_case[64, 1, 1](
            ctx, [65], [257], List[Int](length=65, fill=1), 1, 128
        )
        # Uniform attention over large values would overflow MSA's FP16 PV
        # intermediate without the selected-token probability rescaling.
        _run_case[64, 1, 1, pv_overflow=True](ctx, [1], [40], [32], 32, 24)
        # MXINT8 cache: two and one FP16 scale blocks per token/head, with a
        # distinct physical scale-page mapping.
        _run_case[256, 12, 2, kv_dtype=.int8](
            ctx, [2, 1], [83, 131], [33, 7, 0], 33, 24
        )
        _run_case[128, 4, 2, kv_dtype=.int8](
            ctx, [1, 2], [190, 61], [70, 3, 61], 70, 32
        )
        # Fused MXINT8 rows (D % 128 == 0): ragged batches, partial last
        # pages, and a 32-key tail tile (33, 70, 65 or 40 selected).
        _check_fused_matches_split[256, 12, 2](
            ctx, [2, 1], [83, 131], [33, 7, 0], 33, 24
        )
        _check_fused_matches_split[128, 4, 2](
            ctx, [1, 2], [190, 61], [70, 3, 61], 70, 32
        )
        _check_fused_matches_split[256, 6, 1](
            ctx, [1, 2], [100, 61], [65, 2, 0], 65, 32
        )
        _check_fused_matches_split[128, 4, 1](
            ctx, [2, 1], [131, 77], [40, 33, 5], 40, 32
        )
        # Four-token runs coalesce into one DMA, one crossing a page edge.
        _check_fused_matches_split[128, 4, 2, block_selection=True](
            ctx, [1, 2], [101, 203], [36, 69, 0], 69, 24
        )
        _run_case[256, 12, 2, numerics="tail"](ctx, [1], [2], [2], 2, 32)
        _run_case[256, 12, 2, numerics="tiny"](ctx, [1], [1], [1], 1, 32)
        _run_case[256, 12, 2, numerics="zero_scale"](ctx, [1], [1], [1], 1, 32)
        _check_key_split_pinned[256, 6, 1](
            ctx, [1, 1], [4099, 2117], [WIDE_SELECTION, 65]
        )
        _check_key_split_pinned[256, 12, 2](ctx, [1], [3001], [WIDE_SELECTION])
        # Every score is 256 * 256, past the fp16 maximum, so the row max
        # sits at the overflow boundary; the weights must stay uniform.
        _run_case[64, 4, 1, numerics="inf_scores"](ctx, [1], [40], [37], 37, 24)
