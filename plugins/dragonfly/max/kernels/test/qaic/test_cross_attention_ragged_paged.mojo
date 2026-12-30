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
# `cross_attention_ragged_paged`, the body of `attention.cross.ragged.paged` on
# Dragonfly, against an fp32 host reference that follows the stock GPU kernel
# (`mha.mojo` in `nn/attention/gpu/`): sequence `b` holds
# `cache_len_b + kv_len_b` keys, and its query `t` sits at `cache_len_b + t`,
# as on the CPU, except that when `q_max_seq_len` is 1 and the cache holds keys,
# each lone query sits at its last key. The cases cover the Gemma 4 assistant's
# prefill windows (`q_len == kv_len`), its draft steps (`q_len == 1 < kv_len`),
# a draft step over an empty cache, an empty sequence and a skipped draft step
# with no queries. Each case runs on the launch the registration makes and on
# one core. Nothing outside the output may change, the KV cache included.
#
# Run:
#   ./bazelw test --config=remote-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_cross_attention_ragged_paged.mojo.test

from layout import Idx, MixedLayout, TileTensor, row_major
from std.math import ceildiv, exp, isnan, sqrt
from std.testing import TestSuite, assert_equal, assert_raises
from std.utils.numerics import nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention._mha_per_tile import FA_NUM_CORES
from builtin_kernels.qaic.attention.cross_attention_ragged_paged import (
    cross_attention_ragged_paged,
)


comptime DTYPE = DType.float16
comptime PAGE_SIZE = 128
# Two layers, attending over the second, so a wrong layer offset shows.
comptime NUM_LAYERS = 2
comptime LAYER = 1
# The tolerance for fp16 attention over values in [-0.5, 0.5).
comptime ATOL = Float32(4e-3)
# Elements on each side of the output that a launch must leave unwritten.
comptime GUARD = 256


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_signed(mut self) -> Float32:
        """Returns a value in [-0.5, 0.5)."""
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return Float32(Int(self.s & 0xFFFF)) / 65536.0 - 0.5


@fieldwise_init
struct Case(Copyable, Movable):
    var label: String
    # One entry per query sequence; may be shorter than the KV side, as in a
    # skipped draft step.
    var q_lens: List[Int]
    # One entry per sequence of the cache.
    var kv_lens: List[Int]
    var cache_lens: List[Int]
    var seed: UInt32


@fieldwise_init
struct Batch(Movable):
    """The host operands of one case."""

    var q: List[Scalar[DTYPE]]
    var kv: List[Scalar[DTYPE]]
    var q_offsets: List[UInt32]
    var kv_offsets: List[UInt32]
    var cache_lengths: List[UInt32]
    var lut: List[UInt32]
    var pages_per_seq: Int
    var total_blocks: Int
    var total_q: Int


def _kv_index[
    n_kv_heads: Int, head_dim: Int
](batch: Batch, seq: Int, pos: Int, kv_head: Int, is_v: Bool) -> Int:
    var block = Int(batch.lut[seq * batch.pages_per_seq + pos // PAGE_SIZE])
    var row = pos % PAGE_SIZE
    return (
        (((block * 2 + Int(is_v)) * NUM_LAYERS + LAYER) * PAGE_SIZE + row)
        * n_kv_heads
        + kv_head
    ) * head_dim


def _make_batch[
    n_heads: Int, n_kv_heads: Int, head_dim: Int
](tc: Case) -> Batch:
    var batch_q = len(tc.q_lens)
    var batch_kv = len(tc.kv_lens)
    var total_q = 0
    var q_offsets: List[UInt32] = [0]
    for b in range(batch_q):
        total_q += tc.q_lens[b]
        q_offsets.append(UInt32(total_q))
    var kv_offsets: List[UInt32] = [0]
    var cache_lengths = List[UInt32]()
    var pages_per_seq = 1
    for b in range(batch_kv):
        kv_offsets.append(kv_offsets[b] + UInt32(tc.kv_lens[b]))
        cache_lengths.append(UInt32(tc.cache_lens[b]))
        pages_per_seq = max(
            pages_per_seq,
            ceildiv(tc.cache_lens[b] + tc.kv_lens[b], PAGE_SIZE),
        )
    var total_blocks = batch_kv * pages_per_seq
    # Pages in reverse block order, so a wrong lookup reads other keys.
    var lut = List[UInt32]()
    for i in range(total_blocks):
        lut.append(UInt32(total_blocks - 1 - i))

    var rng = Rng(tc.seed)
    var q = List[Scalar[DTYPE]](length=total_q * n_heads * head_dim, fill=0)
    for i in range(len(q)):
        q[i] = Scalar[DTYPE](rng.next_signed())
    var kv_elems = (
        total_blocks * 2 * NUM_LAYERS * PAGE_SIZE * n_kv_heads * head_dim
    )
    var kv = List[Scalar[DTYPE]](length=kv_elems, fill=0)
    for i in range(kv_elems):
        kv[i] = Scalar[DTYPE](rng.next_signed())
    return Batch(
        q^,
        kv^,
        q_offsets^,
        kv_offsets^,
        cache_lengths^,
        lut^,
        pages_per_seq,
        total_blocks,
        total_q,
    )


def _reference[
    n_heads: Int, n_kv_heads: Int, head_dim: Int, local_window: Int
](batch: Batch, scale: Float32, last_key: Bool) -> List[Float32]:
    """Returns the stock GPU kernel's result, in fp32, with each query at its
    sequence's last key when `last_key` holds."""
    comptime group = n_heads // n_kv_heads
    var out = List[Float32](length=batch.total_q * n_heads * head_dim, fill=0)
    var scores = List[Float32]()
    for b in range(len(batch.q_offsets) - 1):
        var q_start = Int(batch.q_offsets[b])
        var q_len = Int(batch.q_offsets[b + 1]) - q_start
        var cache_len = Int(batch.cache_lengths[b])
        var kv_len = Int(batch.kv_offsets[b + 1] - batch.kv_offsets[b])
        for t in range(q_len):
            var q_pos = cache_len + kv_len - 1 if last_key else cache_len + t
            var hi = min(cache_len + kv_len, q_pos + 1)
            var lo = 0
            comptime if local_window > 0:
                lo = max(0, q_pos - local_window + 1)
            for h in range(n_heads):
                var kv_head = h // group
                var q_base = ((q_start + t) * n_heads + h) * head_dim
                scores.clear()
                var row_max = Float32(-1e30)
                for k in range(lo, hi):
                    var k_base = _kv_index[n_kv_heads, head_dim](
                        batch, b, k, kv_head, False
                    )
                    var dot: Float32 = 0
                    for d in range(head_dim):
                        dot += Float32(batch.q[q_base + d]) * Float32(
                            batch.kv[k_base + d]
                        )
                    scores.append(dot * scale)
                    row_max = max(row_max, dot * scale)
                var total: Float32 = 0
                for i in range(len(scores)):
                    scores[i] = exp(scores[i] - row_max)
                    total += scores[i]
                for k in range(lo, hi):
                    var v_base = _kv_index[n_kv_heads, head_dim](
                        batch, b, k, kv_head, True
                    )
                    var p = scores[k - lo] / total
                    for d in range(head_dim):
                        out[q_base + d] += p * Float32(batch.kv[v_base + d])
    return out^


def run_case[
    n_heads: Int, n_kv_heads: Int, head_dim: Int, local_window: Int
](ctx: DeviceContext, tc: Case) raises:
    """Attends one step of `tc` on two launch shapes and compares each with
    the reference."""
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    var batch = _make_batch[H, Hkv, D](tc)
    var batch_q = len(tc.q_lens)
    var batch_kv = len(tc.kv_lens)
    var total_q = batch.total_q
    var q_max = 0
    for b in range(batch_q):
        q_max = max(q_max, tc.q_lens[b])
    var max_cache = 0
    for b in range(batch_kv):
        max_cache = max(max_cache, tc.cache_lens[b])
    var q_elems = total_q * H * D
    comptime scale = Float32(1.0) / sqrt(Float32(D))
    var want = _reference[H, Hkv, D, local_window](
        batch, scale, last_key=q_max == 1 and max_cache != 0
    )

    # A device buffer can't be empty, so a launch with no queries still
    # allocates one row.
    var q_d = ctx.enqueue_create_buffer[DTYPE](max(q_elems, H * D))
    var kv_d = ctx.enqueue_create_buffer[DTYPE](len(batch.kv))
    var out_d = ctx.enqueue_create_buffer[DTYPE](q_elems + 2 * GUARD)
    var q_off_d = ctx.enqueue_create_buffer[.uint32](batch_q + 1)
    var kv_off_d = ctx.enqueue_create_buffer[.uint32](batch_kv + 1)
    var cl_d = ctx.enqueue_create_buffer[.uint32](batch_kv)
    var lut_d = ctx.enqueue_create_buffer[.uint32](len(batch.lut))
    if q_elems > 0:
        ctx.enqueue_copy(q_d, batch.q.unsafe_ptr())
    ctx.enqueue_copy(kv_d, batch.kv.unsafe_ptr())
    ctx.enqueue_copy(q_off_d, batch.q_offsets.unsafe_ptr())
    ctx.enqueue_copy(kv_off_d, batch.kv_offsets.unsafe_ptr())
    ctx.enqueue_copy(cl_d, batch.cache_lengths.unsafe_ptr())
    ctx.enqueue_copy(lut_d, batch.lut.unsafe_ptr())
    var unwritten = List[Scalar[DTYPE]](
        length=q_elems + 2 * GUARD, fill=nan[DTYPE]()
    )

    var got = List[Scalar[DTYPE]](length=q_elems + 2 * GUARD, fill=0)
    var kv_after = List[Scalar[DTYPE]](length=len(batch.kv), fill=0)
    for launch in range(2):
        ctx.enqueue_copy(out_d, unwritten.unsafe_ptr())
        ctx.synchronize()
        var out_tile = TileTensor(
            out_d.unsafe_ptr().unsafe_offset(GUARD),
            row_major((total_q, Idx[H], Idx[D])),
        )
        var q_tile = TileTensor(
            q_d.unsafe_ptr(), row_major((total_q, Idx[H], Idx[D]))
        ).as_imm()
        var kv_tile = TileTensor(
            kv_d.unsafe_ptr(),
            row_major(
                (
                    batch.total_blocks,
                    Idx[2],
                    Idx[NUM_LAYERS],
                    Idx[PAGE_SIZE],
                    Idx[Hkv],
                    Idx[D],
                )
            ),
        ).as_imm()
        var q_off_tile = TileTensor(
            q_off_d.unsafe_ptr(), row_major((batch_q + 1,))
        ).as_imm()
        var kv_off_tile = TileTensor(
            kv_off_d.unsafe_ptr(), row_major((batch_kv + 1,))
        ).as_imm()
        var cl_tile = TileTensor(
            cl_d.unsafe_ptr(), row_major((batch_kv,))
        ).as_imm()
        var lut_tile = TileTensor(
            lut_d.unsafe_ptr(), row_major((batch_kv, batch.pages_per_seq))
        ).as_imm()
        var name: String
        if launch == 0:
            name = "every core"
            cross_attention_ragged_paged[
                num_cores=FA_NUM_CORES, local_window=local_window
            ](
                out_tile,
                q_tile,
                q_off_tile,
                q_max,
                kv_off_tile,
                kv_tile,
                cl_tile,
                lut_tile,
                max_cache,
                UInt32(LAYER),
                scale,
                ctx,
            )
        else:
            name = "1 core"
            cross_attention_ragged_paged[
                num_cores=1, local_window=local_window
            ](
                out_tile,
                q_tile,
                q_off_tile,
                q_max,
                kv_off_tile,
                kv_tile,
                cl_tile,
                lut_tile,
                max_cache,
                UInt32(LAYER),
                scale,
                ctx,
            )
        ctx.enqueue_copy(got.unsafe_ptr(), out_d)
        ctx.enqueue_copy(kv_after.unsafe_ptr(), kv_d)
        ctx.synchronize()

        var outside_written = 0
        for i in range(GUARD):
            if not isnan(got[i]):
                outside_written += 1
            if not isnan(got[GUARD + q_elems + i]):
                outside_written += 1
        var kv_changed = 0
        for i in range(len(batch.kv)):
            if kv_after[i].to_bits() != batch.kv[i].to_bits():
                kv_changed += 1
        var max_error: Float32 = 0
        var bad = 0
        for i in range(q_elems):
            var value = Float32(got[GUARD + i])
            var error = abs(value - want[i])
            if isnan(value) or not error <= ATOL:
                bad += 1
            if error > max_error:
                max_error = error
        var summary = String(tc.label, ", ", name, ": max_error=", max_error)
        assert_equal(bad, 0, msg=String(summary, ", mismatches"))
        assert_equal(
            outside_written, 0, msg=String(summary, ", writes past the output")
        )
        assert_equal(kv_changed, 0, msg=String(summary, ", KV cache changes"))

    # The copies and launches hold raw pointers: keep the host lists and the
    # buffers alive past them.
    _ = batch^
    _ = q_d^
    _ = kv_d^
    _ = out_d^
    _ = q_off_d^
    _ = kv_off_d^
    _ = cl_d^
    _ = lut_d^


def run_cases[
    n_heads: Int, n_kv_heads: Int, head_dim: Int, local_window: Int
](cases: List[Case]) raises:
    with DeviceContext.qaic() as ctx:
        for tc in cases:
            run_case[n_heads, n_kv_heads, head_dim, local_window](ctx, tc)


def test_host_rejections() raises:
    """Checks the host-side rejections, none of which reaches the device."""
    with DeviceContext.qaic() as ctx:
        _check_rejections(ctx)


def _check_rejections(ctx: DeviceContext) raises:
    comptime H = 8
    comptime Hkv = 1
    comptime D = 512
    var q_d = ctx.enqueue_create_buffer[DTYPE](2 * H * D)
    var out_d = ctx.enqueue_create_buffer[DTYPE](2 * H * D)
    var kv_d = ctx.enqueue_create_buffer[DTYPE](
        2 * NUM_LAYERS * PAGE_SIZE * Hkv * D
    )
    # Zeros: a launch past a missing check finds no work to do.
    var idx_d = ctx.enqueue_create_buffer[.uint32](8)
    var zeros = List[UInt32](length=8, fill=0)
    ctx.enqueue_copy(idx_d, zeros.unsafe_ptr())
    ctx.synchronize()
    # The copy reads `zeros` through a raw pointer: keep it alive past the sync.
    _ = zeros^
    var q = TileTensor(
        q_d.unsafe_ptr(), row_major((2, Idx[H], Idx[D]))
    ).as_imm()
    var out = TileTensor(out_d.unsafe_ptr(), row_major((2, Idx[H], Idx[D])))
    var kv = TileTensor(
        kv_d.unsafe_ptr(),
        row_major(
            (1, Idx[2], Idx[NUM_LAYERS], Idx[PAGE_SIZE], Idx[Hkv], Idx[D])
        ),
    ).as_imm()
    # Only the shapes and strides of these are read.
    var offsets = TileTensor(idx_d.unsafe_ptr(), row_major((3,))).as_imm()
    var lengths = TileTensor(idx_d.unsafe_ptr(), row_major((2,))).as_imm()
    var short_lengths = TileTensor(idx_d.unsafe_ptr(), row_major((1,))).as_imm()
    var lut = TileTensor(idx_d.unsafe_ptr(), row_major((2, 1))).as_imm()
    var strided_offsets = TileTensor(
        idx_d.unsafe_ptr(), MixedLayout((3,), (2,))
    ).as_imm()
    var padded_lut = TileTensor(
        idx_d.unsafe_ptr(), MixedLayout((2, 1), (3, 1))
    ).as_imm()
    var layer = UInt32(LAYER)
    var scale = Float32(1.0)

    # Two queries over two sequences, but not one each: lengths [2, 0].
    with assert_raises(contains="must be one per sequence"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out, q, offsets, 2, offsets, kv, lengths, lut, 0, layer, scale, ctx
        )
    with assert_raises(contains="must cover all"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out,
            q,
            offsets,
            1,
            offsets,
            kv,
            short_lengths,
            lut,
            0,
            layer,
            scale,
            ctx,
        )
    with assert_raises(contains="past the cache's"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out,
            q,
            offsets,
            1,
            offsets,
            kv,
            lengths,
            lut,
            0,
            UInt32(NUM_LAYERS),
            scale,
            ctx,
        )
    with assert_raises(contains="q_input_row_offsets must be packed"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out,
            q,
            strided_offsets,
            1,
            offsets,
            kv,
            lengths,
            lut,
            0,
            layer,
            scale,
            ctx,
        )
    with assert_raises(contains="kv_input_row_offsets must be packed"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out,
            q,
            offsets,
            1,
            strided_offsets,
            kv,
            lengths,
            lut,
            0,
            layer,
            scale,
            ctx,
        )
    with assert_raises(contains="kv_lookup_table must be packed"):
        cross_attention_ragged_paged[num_cores=FA_NUM_CORES, local_window=0](
            out,
            q,
            offsets,
            1,
            offsets,
            kv,
            lengths,
            padded_lut,
            0,
            layer,
            scale,
            ctx,
        )
    _ = q_d^
    _ = out_d^
    _ = kv_d^
    _ = idx_d^


def test_sliding_window() raises:
    # The assistant's sliding-window layers at TP=4: 8 query heads and 4 KV
    # heads of 256, a 1024-token window, and caches past the window.
    var cases: List[Case] = [
        Case(
            "sliding: prefill windows q=kv=[4,1,7] after [1100,0,1030]",
            [4, 1, 7],
            [4, 1, 7],
            [1100, 0, 1030],
            0x1A2B3C4D,
        ),
        Case(
            "sliding: draft step kv=[4,2,8] after [1100,37,1500]",
            [1, 1, 1],
            [4, 2, 8],
            [1100, 37, 1500],
            0x5E6F7081,
        ),
        Case(
            "sliding: an empty sequence, q=kv=[3,0,2] after [50,9,1030]",
            [3, 0, 2],
            [3, 0, 2],
            [50, 9, 1030],
            0x92A3B4C5,
        ),
        Case(
            "sliding: a skipped draft step, no queries over kv=[4,6]",
            [],
            [4, 6],
            [10, 20],
            0xD6E7F809,
        ),
    ]
    run_cases[8, 4, 256, 1024](cases)


def test_narrow_window() raises:
    # A 16-token window, so one key in or out of it moves the output.
    var cases: List[Case] = [
        Case(
            "narrow window: draft step kv=[8,3] after [40,3]",
            [1, 1],
            [8, 3],
            [40, 3],
            0x1B2C3D4E,
        ),
        Case(
            "narrow window: prefill q=kv=[20,5] after [30,0]",
            [20, 5],
            [20, 5],
            [30, 0],
            0x2C3D4E5F,
        ),
    ]
    run_cases[8, 4, 256, 16](cases)


def test_causal() raises:
    # The assistant's global layers at TP=4: 8 query heads over one KV head
    # of 512, causal.
    var cases: List[Case] = [
        Case(
            "causal: prefill windows q=kv=[4,7] after [300,0]",
            [4, 7],
            [4, 7],
            [300, 0],
            0x3D4E5F60,
        ),
        Case(
            "causal: draft step kv=[4,3] after [2,700]",
            [1, 1],
            [4, 3],
            [2, 700],
            0x4E5F6071,
        ),
        Case(
            "causal: one-token windows q=kv=[1,1,1] after [5,0,130]",
            [1, 1, 1],
            [1, 1, 1],
            [5, 0, 130],
            0x5F607182,
        ),
    ]
    run_cases[8, 1, 512, 0](cases)


def test_draft_step_over_empty_cache() raises:
    # With nothing cached, the stock GPU kernel keeps each lone query at its
    # first key, so each sees one key.
    var cases: List[Case] = [
        Case(
            "causal: draft step kv=[4,3] over an empty cache",
            [1, 1],
            [4, 3],
            [0, 0],
            0x60718293,
        ),
    ]
    run_cases[8, 1, 512, 0](cases)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
