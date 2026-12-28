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
"""Numerically validates QSA key compression, block scoring, and selection.

Importing the package is intentional: the extensibility decorators are emitted
only when the registration module is reachable from the QAIC package.
"""

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.qsa import *
from max.gpu.host import DeviceBuffer
from std.math import abs, cos, isfinite, isinf, max, min, sin, sqrt
from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.attention.qsa.compress_keys import (
    qsa_compress_keys_npu_dispatch,
)
from builtin_kernels.qaic.attention.qsa.block_score import (
    qsa_block_score_npu_dispatch,
)
from builtin_kernels.qaic.topk import topk


comptime HEAD_DIM: Int = 128
comptime ROTARY_DIM: Int = 64
comptime RATIO: Int = 4
comptime PAGE_SIZE: Int = 64
comptime PAGES_PER_SEQUENCE: Int = 3
comptime NUM_LAYERS: Int = 1
comptime MAX_TOKENS: Int = PAGE_SIZE * PAGES_PER_SEQUENCE
comptime EPS: Float32 = 1.0e-6
comptime SENTINEL: Float16 = -7.0
comptime TOLERANCE: Float32 = 0.08


def _raw_value(batch: Int, token: Int, channel: Int) -> Float16:
    var phase = Float32(
        Float32(batch + 1) * Float32(0.17)
        + Float32(token + 1) * Float32(0.031)
        + Float32(channel + 1) * Float32(0.007)
    )
    return (sin(phase) * Float32(0.7)).cast[.float16]()


def _gamma_value(channel: Int) -> Float16:
    var phase = Float32(channel + 1) * Float32(0.037)
    return (sin(phase) * Float32(0.25)).cast[.float16]()


def _fill_freqs[rotary_dim: Int](freqs: MutPointer[Float32, _], positions: Int):
    """Writes interleaved `(cos, sin)` pairs, one row of `rotary_dim` per
    position."""
    for p in range(positions):
        for f in range(rotary_dim // 2):
            var phase = Float32(p + 1) * Float32(f + 1) * Float32(0.003)
            freqs.unsafe_offset(p * rotary_dim + 2 * f)[] = cos(phase)
            freqs.unsafe_offset(p * rotary_dim + 2 * f + 1)[] = sin(phase)


def _reference_block[
    head_dim: Int, rotary_dim: Int, ratio: Int
](
    raw_rows: ImmPointer[Float16, _],
    gamma: ImmPointer[Float16, _],
    freq_row: ImmPointer[Float32, _],
    out_: MutPointer[Float32, _],
    round_freq_to_fp16: Bool,
):
    """Pools `ratio` raw rows, applies RMSNorm with `1 + gamma`, and rotates
    the first `rotary_dim` channels by NeoX rotate-half.

    `round_freq_to_fp16` rounds cos/sin through fp16 before the rotation, the
    precision an fp16 frequency table would give.
    """
    comptime half = rotary_dim // 2
    var sumsq = Float32(0)
    var pooled = List(length=head_dim, fill=Float32(0))
    for d in range(head_dim):
        var total = Float32(0)
        for r in range(ratio):
            total += raw_rows.unsafe_offset(r * head_dim + d)[].cast[.float32]()
        var mean = (total / Float32(ratio)).cast[.float16]()
        pooled[d] = mean.cast[.float32]()
        sumsq += pooled[d] * pooled[d]

    var inv_rms = Float32(1) / sqrt(sumsq / Float32(head_dim) + EPS)
    var normalized = List(length=head_dim, fill=Float32(0))
    for d in range(head_dim):
        var value = pooled[d] * inv_rms
        value *= Float32(1) + gamma.unsafe_offset(d)[].cast[.float32]()
        normalized[d] = value.cast[.float16]().cast[.float32]()

    for d in range(head_dim):
        var value = normalized[d]
        if d < rotary_dim:
            var frequency = d % half
            var c = freq_row.unsafe_offset(2 * frequency)[]
            var s = freq_row.unsafe_offset(2 * frequency + 1)[]
            if round_freq_to_fp16:
                c = c.cast[.float16]().cast[.float32]()
                s = s.cast[.float16]().cast[.float32]()
            if d < half:
                value = value * c - normalized[d + half] * s
            else:
                value = value * c + normalized[d - half] * s
        out_.unsafe_offset(d)[] = value.cast[.float16]().cast[.float32]()


def _run_compress_case[
    head_dim: Int, rotary_dim: Int, ratio: Int
](counts: List[Int]) raises:
    """Compresses one batch, each sequence's pages in reverse physical
    order, and checks every complete block against `_reference_block` and
    that padding rows stay untouched."""
    comptime max_blocks = MAX_TOKENS // ratio
    var batch = len(counts)
    var num_pages = batch * PAGES_PER_SEQUENCE
    var kv_elems = num_pages * 2 * NUM_LAYERS * PAGE_SIZE * head_dim
    var output_elems = batch * max_blocks * head_dim

    var raw_host = List(length=batch * MAX_TOKENS * head_dim, fill=Float16(0))
    for b in range(batch):
        for t in range(MAX_TOKENS):
            for d in range(head_dim):
                raw_host[(b * MAX_TOKENS + t) * head_dim + d] = _raw_value(
                    b, t, d
                )
    var gamma_host = List(length=head_dim, fill_with=_gamma_value)
    var freqs_host = List(length=MAX_TOKENS * rotary_dim, fill=Float32(0))
    _fill_freqs[rotary_dim](freqs_host.unsafe_ptr(), MAX_TOKENS)
    var counts_host = List(length=batch, fill=Int32(0))
    for b in range(batch):
        counts_host[b] = Int32(counts[b])

    # Reverse each sequence's page table so physical page order cannot be
    # inferred from the logical page number.
    var lookup_host = List(length=batch * PAGES_PER_SEQUENCE, fill=UInt32(0))
    for b in range(batch):
        for page in range(PAGES_PER_SEQUENCE):
            lookup_host[b * PAGES_PER_SEQUENCE + page] = UInt32(
                b * PAGES_PER_SEQUENCE + PAGES_PER_SEQUENCE - 1 - page
            )
    var kv_host = List(length=kv_elems, fill=Float16(0))
    for b in range(batch):
        for t in range(counts[b]):
            var physical_page = Int(
                lookup_host[b * PAGES_PER_SEQUENCE + t // PAGE_SIZE]
            )
            var row = (
                (physical_page * 2 * NUM_LAYERS) * PAGE_SIZE + t % PAGE_SIZE
            ) * head_dim
            for d in range(head_dim):
                kv_host[row + d] = raw_host[(b * MAX_TOKENS + t) * head_dim + d]

    var expected = List(length=output_elems, fill=Float32(0))
    for b in range(batch):
        for block in range(min(counts[b] // ratio, max_blocks)):
            _reference_block[head_dim, rotary_dim, ratio](
                raw_host.unsafe_ptr().unsafe_offset(
                    (b * MAX_TOKENS + block * ratio) * head_dim
                ),
                gamma_host.unsafe_ptr(),
                freqs_host.unsafe_ptr().unsafe_offset(
                    block * ratio * rotary_dim
                ),
                expected.unsafe_ptr().unsafe_offset(
                    (b * max_blocks + block) * head_dim
                ),
                round_freq_to_fp16=False,
            )

    var got = List(length=output_elems, fill=Float16(0))
    with DeviceContext.qaic() as ctx:
        var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
        var lookup_dev = ctx.enqueue_create_buffer[.uint32](
            batch * PAGES_PER_SEQUENCE
        )
        var gamma_dev = ctx.enqueue_create_buffer[.float16](head_dim)
        var freqs_dev = ctx.enqueue_create_buffer[.float32](
            MAX_TOKENS * rotary_dim
        )
        var counts_dev = ctx.enqueue_create_buffer[.int32](batch)
        var output_dev = ctx.enqueue_create_buffer[.float16](output_elems)
        output_dev.enqueue_fill(SENTINEL)
        ctx.enqueue_copy(kv_dev, kv_host)
        ctx.enqueue_copy(lookup_dev, lookup_host)
        ctx.enqueue_copy(gamma_dev, gamma_host)
        ctx.enqueue_copy(freqs_dev, freqs_host)
        ctx.enqueue_copy(counts_dev, counts_host)
        qsa_compress_keys_npu_dispatch[
            .float16, .float32, head_dim, rotary_dim, ratio
        ](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
            freqs_dev.unsafe_ptr().as_unsafe_any_origin(),
            counts_dev.unsafe_ptr().as_unsafe_any_origin(),
            kv_dev.unsafe_ptr().as_unsafe_any_origin(),
            lookup_dev.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_blocks,
            PAGE_SIZE,
            PAGES_PER_SEQUENCE,
            NUM_LAYERS,
            0,
            EPS,
            ctx,
        )
        ctx.enqueue_copy(got, output_dev)
        ctx.synchronize()

    var max_error = Float32(0)
    var padding_errors = 0
    for i in range(output_elems):
        var row = i // head_dim
        var b = row // max_blocks
        if row % max_blocks >= counts[b] // ratio:
            if got[i] != SENTINEL:
                padding_errors += 1
            continue
        assert_true(isfinite(got[i]), "nonfinite QSA compressed key")
        max_error = max(
            max_error,
            abs(got[i].cast[.float32]() - expected[i]),
        )
    assert_equal(
        padding_errors,
        0,
        "QSA compression wrote incomplete-block or padding output",
    )
    assert_true(
        max_error <= TOLERANCE,
        "QSA compression max error exceeded tolerance: " + String(max_error),
    )
    print(
        "QSA compression head_dim=",
        head_dim,
        " rotary_dim=",
        rotary_dim,
        " ratio=",
        ratio,
        " passed; max absolute error = ",
        max_error,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = gamma_host^
    _ = freqs_host^
    _ = counts_host^
    _ = lookup_host^
    _ = kv_host^


# Not a multiple of `RATIO`, so block 1's tokens `[4, 8)` straddle the
# page-0/page-1 boundary at token 6.
comptime STRADDLE_PAGE_SIZE: Int = 6
comptime STRADDLE_KEY_COUNT: Int = 12
comptime STRADDLE_MAX_BLOCKS: Int = STRADDLE_KEY_COUNT // RATIO
comptime STRADDLE_PAGES: Int = 2
comptime STRADDLE_MAX_TOKENS: Int = STRADDLE_PAGE_SIZE * STRADDLE_PAGES
comptime STRADDLE_KV_ELEMS: Int = (
    STRADDLE_PAGES * 2 * NUM_LAYERS * STRADDLE_PAGE_SIZE * HEAD_DIM
)
comptime STRADDLE_OUTPUT_ELEMS: Int = STRADDLE_MAX_BLOCKS * HEAD_DIM


def _straddle_raw_host() -> List[Float16]:
    var raw_host = List(length=STRADDLE_MAX_TOKENS * HEAD_DIM, fill=Float16(0))
    for t in range(STRADDLE_MAX_TOKENS):
        for d in range(HEAD_DIM):
            raw_host[t * HEAD_DIM + d] = _raw_value(0, t, d)
    return raw_host^


def _straddle_reference(
    round_freq_to_fp16: Bool,
) -> List[Float32]:
    var raw_host = _straddle_raw_host()
    var gamma_host = List(length=HEAD_DIM, fill_with=_gamma_value)
    var freqs_host = List(
        length=STRADDLE_MAX_TOKENS * ROTARY_DIM, fill=Float32(0)
    )
    _fill_freqs[ROTARY_DIM](freqs_host.unsafe_ptr(), STRADDLE_MAX_TOKENS)
    var expected = List(length=STRADDLE_OUTPUT_ELEMS, fill=Float32(0))
    for block in range(STRADDLE_MAX_BLOCKS):
        _reference_block[HEAD_DIM, ROTARY_DIM, RATIO](
            raw_host.unsafe_ptr().unsafe_offset(block * RATIO * HEAD_DIM),
            gamma_host.unsafe_ptr(),
            freqs_host.unsafe_ptr().unsafe_offset(block * RATIO * ROTARY_DIM),
            expected.unsafe_ptr().unsafe_offset(block * HEAD_DIM),
            round_freq_to_fp16,
        )
    return expected^


def _run_page_straddle_case(
    perturb_token: Int, perturb_delta: Float32
) raises -> List[Float16]:
    """Runs one compression with page 1 physically ahead of page 0, so a
    straddling block's two DMA regions cannot read as one contiguous span,
    and with one raw key nudged by `perturb_delta` when
    `perturb_token >= 0`. The caller owns the returned buffer."""
    var raw_host = _straddle_raw_host()
    if perturb_token >= 0:
        for d in range(HEAD_DIM):
            var i = perturb_token * HEAD_DIM + d
            raw_host[i] = (raw_host[i].cast[.float32]() + perturb_delta).cast[
                .float16
            ]()
    var gamma_host = List(length=HEAD_DIM, fill_with=_gamma_value)
    var freqs_host = List(
        length=STRADDLE_MAX_TOKENS * ROTARY_DIM, fill=Float32(0)
    )
    _fill_freqs[ROTARY_DIM](freqs_host.unsafe_ptr(), STRADDLE_MAX_TOKENS)

    var lookup_host: List[UInt32] = [UInt32(1), UInt32(0)]
    var kv_host = List(length=STRADDLE_KV_ELEMS, fill=Float16(0))
    for t in range(STRADDLE_KEY_COUNT):
        var physical_page = Int(lookup_host[t // STRADDLE_PAGE_SIZE])
        var row = (
            (physical_page * 2 * NUM_LAYERS) * STRADDLE_PAGE_SIZE
            + t % STRADDLE_PAGE_SIZE
        ) * HEAD_DIM
        for d in range(HEAD_DIM):
            kv_host[row + d] = raw_host[t * HEAD_DIM + d]
    var counts: List[Int32] = [Int32(STRADDLE_KEY_COUNT)]

    var got = List(length=STRADDLE_OUTPUT_ELEMS, fill=Float16(0))
    with DeviceContext.qaic() as ctx:
        var kv_dev = ctx.enqueue_create_buffer[.float16](STRADDLE_KV_ELEMS)
        var lookup_dev = ctx.enqueue_create_buffer[.uint32](STRADDLE_PAGES)
        var gamma_dev = ctx.enqueue_create_buffer[.float16](HEAD_DIM)
        var freqs_dev = ctx.enqueue_create_buffer[.float32](
            STRADDLE_MAX_TOKENS * ROTARY_DIM
        )
        var counts_dev = ctx.enqueue_create_buffer[.int32](1)
        var output_dev = ctx.enqueue_create_buffer[.float16](
            STRADDLE_OUTPUT_ELEMS
        )
        output_dev.enqueue_fill(SENTINEL)
        ctx.enqueue_copy(kv_dev, kv_host)
        ctx.enqueue_copy(lookup_dev, lookup_host)
        ctx.enqueue_copy(gamma_dev, gamma_host)
        ctx.enqueue_copy(freqs_dev, freqs_host)
        ctx.enqueue_copy(counts_dev, counts)
        qsa_compress_keys_npu_dispatch[
            .float16, .float32, HEAD_DIM, ROTARY_DIM, RATIO
        ](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
            freqs_dev.unsafe_ptr().as_unsafe_any_origin(),
            counts_dev.unsafe_ptr().as_unsafe_any_origin(),
            kv_dev.unsafe_ptr().as_unsafe_any_origin(),
            lookup_dev.unsafe_ptr().as_unsafe_any_origin(),
            1,
            STRADDLE_MAX_BLOCKS,
            STRADDLE_PAGE_SIZE,
            STRADDLE_PAGES,
            NUM_LAYERS,
            0,
            EPS,
            ctx,
        )
        ctx.enqueue_copy(got, output_dev)
        ctx.synchronize()

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = gamma_host^
    _ = freqs_host^
    _ = lookup_host^
    _ = kv_host^
    _ = counts^
    return got^


def _run_page_straddle_test() raises:
    """Checks a block that straddles a page boundary against the oracle, and
    that perturbing a raw key on its second page moves only that block, so
    the second DMA region is really read."""
    var expected = _straddle_reference(round_freq_to_fp16=False)
    var got = _run_page_straddle_case(-1, Float32(0))
    var max_error = Float32(0)
    for i in range(STRADDLE_OUTPUT_ELEMS):
        assert_true(isfinite(got[i]), "nonfinite straddled key")
        max_error = max(
            max_error,
            abs(got[i].cast[.float32]() - expected[i]),
        )
    assert_true(
        max_error <= TOLERANCE,
        "QSA page-straddle compression max error exceeded tolerance: "
        + String(max_error),
    )

    # Token 7 sits on page 1 (page 0 holds tokens 0-5) and in block 1.
    var perturbed = _run_page_straddle_case(7, Float32(10.0))
    var moved = False
    for d in range(HEAD_DIM):
        if got[HEAD_DIM + d] != perturbed[HEAD_DIM + d]:
            moved = True
    assert_true(
        moved,
        (
            "perturbing a raw key on a straddling block's second page did not"
            " move that block's output"
        ),
    )
    for block in [0, 2]:
        for d in range(HEAD_DIM):
            assert_equal(
                got[block * HEAD_DIM + d],
                perturbed[block * HEAD_DIM + d],
                "perturbing block 1's page moved a neighboring block",
            )
    print(
        "QSA page-straddle compression test passed; max absolute error = ",
        max_error,
    )


# Isolates RoPE cos/sin precision: both references share the pooled and
# normalized values, so they differ only in whether cos/sin round through
# fp16, which moves outputs of this magnitude by one fp16 ULP (2^-10). The
# tolerance sits well inside that gap.
comptime FREQ_PRECISION_TOLERANCE: Float32 = 0.0001


def _run_fp32_freq_precision_test() raises:
    """Checks that an fp32 frequency table rotates at fp32 precision: the
    kernel matches the fp32 reference within `FREQ_PRECISION_TOLERANCE`, and
    the fp16-rounded reference misses it, so the test can tell them apart.
    """
    var expected_fp32 = _straddle_reference(round_freq_to_fp16=False)
    var expected_fp16_rounded = _straddle_reference(round_freq_to_fp16=True)
    var rounding_error = Float32(0)
    for i in range(STRADDLE_OUTPUT_ELEMS):
        rounding_error = max(
            rounding_error,
            abs(expected_fp16_rounded[i] - expected_fp32[i]),
        )

    var got = _run_page_straddle_case(-1, Float32(0))
    var kernel_error = Float32(0)
    for i in range(STRADDLE_OUTPUT_ELEMS):
        assert_true(isfinite(got[i]), "nonfinite fp32-freq compressed key")
        kernel_error = max(
            kernel_error,
            abs(got[i].cast[.float32]() - expected_fp32[i]),
        )
    assert_true(
        kernel_error <= FREQ_PRECISION_TOLERANCE,
        "fp32-freq RoPE rotation does not match the full-precision reference: "
        + String(kernel_error),
    )
    assert_true(
        rounding_error > FREQ_PRECISION_TOLERANCE,
        "the fp16-rounded reference stayed within FREQ_PRECISION_TOLERANCE"
        " of the fp32 one, so this test cannot tell the precisions apart: "
        + String(rounding_error),
    )
    print(
        "QSA fp32-freq precision test passed; kernel error = ",
        kernel_error,
        ", fp16-rounded reference error = ",
        rounding_error,
    )


# Three HMX key tiles and twelve HVX key tiles at ratio 4, so the 2-stage key
# DMA ring overlaps submit with score across more than two tiles.
comptime SCORE_MAX_BLOCKS: Int = 96
comptime SCORE_OUT_COLS: Int = 100
# Sequence 2 has no rows (`row_offsets[3] == row_offsets[2]`), so the work
# tiling must give it zero tiles.
comptime SCORE_BATCH: Int = 3
comptime SCORE_ROWS: Int = 8
comptime SCORE_TOLERANCE: Float32 = 0.08
comptime SCORE_BLOCK_TOPK: Int = 4


def _check_selection[
    ratio: Int
](
    ctx: DeviceContext,
    mut scores_dev: DeviceBuffer[DType.float32],
    scores: ImmPointer[Float32, _],
    positions: ImmPointer[Int32, _],
) raises:
    """Feeds the dense block scores to the generic top-k op, as the graph
    does, and checks the block selection and its token expansion."""
    comptime selection_width = SCORE_BLOCK_TOPK * ratio + ratio - 1
    var values_dev = ctx.enqueue_create_buffer[.float32](
        SCORE_ROWS * SCORE_BLOCK_TOPK
    )
    var indices_dev = ctx.enqueue_create_buffer[.int64](
        SCORE_ROWS * SCORE_BLOCK_TOPK
    )
    topk[.float32](
        scores_dev.unsafe_ptr().as_unsafe_any_origin(),
        values_dev.unsafe_ptr().as_unsafe_any_origin(),
        indices_dev.unsafe_ptr().as_unsafe_any_origin(),
        SCORE_ROWS,
        SCORE_OUT_COLS,
        SCORE_BLOCK_TOPK,
        ctx,
    )
    var values = List(length=SCORE_ROWS * SCORE_BLOCK_TOPK, fill=Float32(0))
    var indices = List(length=SCORE_ROWS * SCORE_BLOCK_TOPK, fill=Int64(0))
    ctx.enqueue_copy(values, values_dev)
    ctx.enqueue_copy(indices, indices_dev)
    ctx.synchronize()

    var chosen = List(length=SCORE_OUT_COLS, fill=False)
    for row in range(SCORE_ROWS):
        for block in range(SCORE_OUT_COLS):
            chosen[block] = False
        # A stable descending top-k on the host checks both the ordering and
        # the lowest-index tie rule. Only live causal blocks have meaningful
        # indices; top-k may repeat an index among -inf padding.
        var visible = min(
            (Int(positions.unsafe_offset(row)[]) + 1) // ratio, SCORE_MAX_BLOCKS
        )
        var live_topk = min(visible, SCORE_BLOCK_TOPK)
        for slot in range(SCORE_BLOCK_TOPK):
            var offset = row * SCORE_BLOCK_TOPK + slot
            if slot >= live_topk:
                assert_true(
                    isinf(values[offset]),
                    "QSA top-k padding score is not -inf",
                )
                continue
            var best_index = -1
            var best_value = Float32(0)
            for block in range(SCORE_OUT_COLS):
                if chosen[block]:
                    continue
                var candidate = scores.unsafe_offset(
                    row * SCORE_OUT_COLS + block
                )[]
                if (
                    best_index < 0
                    or candidate > best_value
                    or (candidate == best_value and block < best_index)
                ):
                    best_index = block
                    best_value = candidate
            chosen[best_index] = True
            assert_equal(
                indices[offset],
                Int64(best_index),
                "QSA top-k returned an unexpected block index",
            )
            assert_true(
                abs(values[offset] - best_value) <= Float32(1.0e-6),
                "QSA top-k returned an unexpected score",
            )

    # Row 2's first two blocks have identical keys, so the tie must keep
    # the lower block first.
    var tie_row = 2
    assert_true(
        abs(
            scores.unsafe_offset(tie_row * SCORE_OUT_COLS)[]
            - scores.unsafe_offset(tie_row * SCORE_OUT_COLS + 1)[]
        )
        <= Float32(1.0e-6),
        "QSA tie fixture did not produce equal block scores",
    )
    var tie_zero_slot = -1
    var tie_one_slot = -1
    for slot in range(SCORE_BLOCK_TOPK):
        var block = Int(indices[tie_row * SCORE_BLOCK_TOPK + slot])
        if block == 0 and tie_zero_slot < 0:
            tie_zero_slot = slot
        if block == 1 and tie_one_slot < 0:
            tie_one_slot = slot
    assert_true(
        tie_zero_slot >= 0
        and tie_one_slot >= 0
        and tie_zero_slot < tie_one_slot,
        "QSA top-k did not keep the lowest index first for a tie",
    )

    var expanded = List(length=SCORE_ROWS * selection_width, fill=Int32(-1))
    for row in range(SCORE_ROWS):
        var sequence_length = Int(positions.unsafe_offset(row)[]) + 1
        var complete_blocks = min(sequence_length // ratio, SCORE_MAX_BLOCKS)
        var write = 0
        for slot in range(SCORE_BLOCK_TOPK):
            var offset = row * SCORE_BLOCK_TOPK + slot
            if isinf(values[offset]):
                continue
            var block = Int(indices[offset])
            assert_true(
                block >= 0 and block < complete_blocks,
                "QSA top-k selected a block outside the causal sequence",
            )
            for r in range(ratio):
                expanded[row * selection_width + write] = Int32(
                    block * ratio + r
                )
                write += 1
        # A final partial block has no block key; the consumer appends its
        # raw token range after the selected blocks.
        var tail_start = complete_blocks * ratio
        for token in range(tail_start, sequence_length):
            expanded[row * selection_width + write] = Int32(token)
            write += 1
        assert_equal(
            write,
            min(complete_blocks, SCORE_BLOCK_TOPK) * ratio
            + sequence_length
            - tail_start,
            "QSA selection count disagrees with block and tail expansion",
        )
        for col in range(selection_width):
            var token = expanded[row * selection_width + col]
            if col >= write:
                assert_equal(
                    token, Int32(-1), "QSA selection padding is not -1"
                )
                continue
            assert_true(
                Int(token) >= 0 and Int(token) < sequence_length,
                "QSA selection emitted a non-causal token",
            )
            for previous in range(col):
                assert_true(
                    token != expanded[row * selection_width + previous],
                    "QSA selection emitted a duplicate token",
                )
    print(
        "QSA score-to-top-k selection contract passed; width = ",
        selection_width,
    )


def _run_block_score_case[
    num_heads: Int, head_dim: Int, ratio: Int, check_selection: Bool = False
]() raises:
    """Scores one ragged batch on the HMX and HVX paths and checks both
    against an fp32 reference and each other."""
    comptime q_elems = SCORE_ROWS * num_heads * head_dim
    comptime key_elems = SCORE_BATCH * SCORE_MAX_BLOCKS * head_dim
    var q_host = List(
        length=q_elems,
        fill_with=lambda (i: Int) -> Float16: (
            sin(Float32(i + 3) * Float32(0.017)) * Float32(0.75)
        ).cast[.float16](),
    )
    var keys_host = List(
        length=key_elems,
        fill_with=lambda (i: Int) -> Float16: (
            cos(Float32(i + 11) * Float32(0.013)) * Float32(0.65)
        ).cast[.float16](),
    )
    var positions = List(length=SCORE_ROWS, fill=Int32(0))
    var row_offsets = List(length=SCORE_BATCH + 1, fill=UInt32(0))
    for d in range(head_dim):
        keys_host[head_dim + d] = keys_host[d]

    # Sequence 0 mixes single-tile rows with position 383, whose visible
    # blocks span several key tiles on both scorers; sequence 1 checks that
    # its key base is sequence-local, and position 159 leaves a partial
    # vector of keys in the last HMX tile.
    var position_values: List[Int] = [3, 7, 10, 15, 383, 7, 159, 31]
    for row in range(SCORE_ROWS):
        positions[row] = Int32(position_values[row])
    row_offsets[0] = UInt32(0)
    row_offsets[1] = UInt32(5)
    row_offsets[2] = UInt32(8)
    row_offsets[3] = UInt32(8)
    var inv_scale = Float32(1.0) / sqrt(Float32(head_dim))

    var got_hmx = List(length=SCORE_ROWS * SCORE_OUT_COLS, fill=Float32(0))
    var got_hvx = List(length=SCORE_ROWS * SCORE_OUT_COLS, fill=Float32(0))
    with DeviceContext.qaic() as ctx:
        var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
        var keys_dev = ctx.enqueue_create_buffer[.float16](key_elems)
        var positions_dev = ctx.enqueue_create_buffer[.int32](SCORE_ROWS)
        var row_offsets_dev = ctx.enqueue_create_buffer[.uint32](
            SCORE_BATCH + 1
        )
        var scores_dev = ctx.enqueue_create_buffer[.float32](
            SCORE_ROWS * SCORE_OUT_COLS
        )
        ctx.enqueue_copy(q_dev, q_host)
        ctx.enqueue_copy(keys_dev, keys_host)
        ctx.enqueue_copy(positions_dev, positions)
        ctx.enqueue_copy(row_offsets_dev, row_offsets)

        comptime for path in range(2):
            comptime use_hmx = path == 0
            scores_dev.enqueue_fill(Float32(1234.0))
            qsa_block_score_npu_dispatch[num_heads, head_dim, ratio, use_hmx](
                scores_dev.unsafe_ptr().as_unsafe_any_origin(),
                q_dev.unsafe_ptr().as_unsafe_any_origin(),
                keys_dev.unsafe_ptr().as_unsafe_any_origin(),
                positions_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_offsets_dev.unsafe_ptr().as_unsafe_any_origin(),
                SCORE_OUT_COLS,
                SCORE_BATCH,
                SCORE_MAX_BLOCKS,
                inv_scale,
                ctx,
            )
            comptime if use_hmx:
                ctx.enqueue_copy(got_hmx, scores_dev)
            else:
                ctx.enqueue_copy(got_hvx, scores_dev)
            ctx.synchronize()
            comptime if use_hmx and check_selection:
                _check_selection[ratio](
                    ctx,
                    scores_dev,
                    got_hmx.unsafe_ptr(),
                    positions.unsafe_ptr(),
                )

    var max_hmx_error = Float32(0)
    var max_hvx_error = Float32(0)
    var max_path_delta = Float32(0)
    for row in range(SCORE_ROWS):
        var seq = 0 if row < 5 else 1
        var visible = min((Int(positions[row]) + 1) // ratio, SCORE_MAX_BLOCKS)
        for block in range(SCORE_OUT_COLS):
            var offset = row * SCORE_OUT_COLS + block
            var hmx_value = got_hmx[offset]
            var hvx_value = got_hvx[offset]
            if block >= visible:
                assert_true(
                    isinf(hmx_value) and hmx_value < Float32(0),
                    "QSA HMX block score causal/pad mask mismatch",
                )
                assert_true(
                    isinf(hvx_value) and hvx_value < Float32(0),
                    "QSA HVX block score causal/pad mask mismatch",
                )
                continue
            var total = Float32(0)
            for head in range(num_heads):
                var dot = Float32(0)
                for d in range(head_dim):
                    dot += (
                        q_host[(row * num_heads + head) * head_dim + d].cast[
                            .float32
                        ]()
                        * keys_host[
                            (seq * SCORE_MAX_BLOCKS + block) * head_dim + d
                        ].cast[.float32]()
                    )
                if dot > Float32(0):
                    total += dot
            assert_true(
                isfinite(hmx_value) and isfinite(hvx_value),
                "nonfinite QSA block score",
            )
            var want = total * inv_scale
            max_hmx_error = max(max_hmx_error, abs(hmx_value - want))
            max_hvx_error = max(max_hvx_error, abs(hvx_value - want))
            max_path_delta = max(max_path_delta, abs(hmx_value - hvx_value))

    assert_true(
        max_hmx_error <= SCORE_TOLERANCE,
        "QSA HMX block score max error exceeded tolerance: "
        + String(max_hmx_error),
    )
    assert_true(
        max_hvx_error <= SCORE_TOLERANCE,
        "QSA HVX block score max error exceeded tolerance: "
        + String(max_hvx_error),
    )
    assert_true(
        max_path_delta <= SCORE_TOLERANCE,
        "QSA HMX/HVX block score disagreement exceeded tolerance: "
        + String(max_path_delta),
    )
    print(
        "QSA block score heads=",
        num_heads,
        " head_dim=",
        head_dim,
        " ratio=",
        ratio,
        " passed; max HMX error = ",
        max_hmx_error,
        ", max HVX error = ",
        max_hvx_error,
    )
    # This list's last use is an async copy; keep it alive past the sync.
    _ = row_offsets^


def main() raises:
    _run_compress_case[HEAD_DIM, ROTARY_DIM, RATIO]([10, 7])
    # Rotary across the whole head.
    _run_compress_case[128, 128, 4]([150, 37, 0])
    # Small head, ratio 2: one vector per key, many blocks per sequence.
    _run_compress_case[64, 32, 2]([130, 5])
    # A rotary half that is not a whole fp32 vector, so the rotation runs a
    # scalar tail and partners land in different HVX vectors.
    _run_compress_case[256, 96, 8]([190, 64, 9])
    _run_page_straddle_test()
    _run_fp32_freq_precision_test()

    _run_block_score_case[4, HEAD_DIM, RATIO, check_selection=True]()
    # Head counts that do not divide the 32-row HMX tile, and one that fills
    # it with a single query row.
    _run_block_score_case[3, 128, 4]()
    _run_block_score_case[12, 64, 4]()
    _run_block_score_case[32, 128, 8]()
    _run_block_score_case[4, 256, 4]()
    print("QSA registrations, compression, scoring, and selection validated")
