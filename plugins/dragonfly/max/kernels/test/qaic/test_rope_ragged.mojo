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
# `rope_ragged_device`, the body of `mo.composite.rope.ragged` on Dragonfly,
# against an fp32 host reference that follows `nn.rope.rope_ragged`. Each case
# runs on the launch a graph blob makes (every core, every thread) and on one
# core's HVX threads, where each thread crosses token boundaries. Channels that
# don't rotate must stay bit-identical, and nothing outside the output view may
# change. The view cases place the operands inside wider buffers, on both the
# HVX and the scalar path.
#
# Run:
#   ./bazelw test --config=remote-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_rope_ragged.mojo.test

from max.gpu.host import DeviceContext
from std.math import cos, isnan, sin
from std.testing import TestSuite, assert_equal
from std.utils.numerics import nan

from builtin_kernels.qaic.rope_ragged import rope_ragged_device
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max import NPUExecutionConfiguration
from qaic_max.target import NPU_ALL_THREADS
from qaic_std.target import hvx_mask


comptime DTYPE = DType.float16
comptime DataPtr = Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin]
comptime IdxPtr = Pointer[UInt32, MutUnsafeAnyOrigin]
# One fp16 rounding of values below 2.
comptime ATOL = Float32(2e-3)
# Elements past the output that a launch must leave unwritten.
comptime GUARD = 64


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_signed(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / 32768.0 - 1.0


@fieldwise_init
struct Strides(Copyable, Movable):
    """The element strides the kernel reads its operands through."""

    var input_token: Int
    var input_head: Int
    var input_channel: Int
    var output_token: Int
    var output_head: Int
    var output_channel: Int
    var freqs_row: Int
    var freqs_column: Int
    var row_offsets: Int
    var start_pos: Int


@fieldwise_init
struct View(Copyable, Movable):
    """Where a case's operands sit inside wider buffers."""

    var input_heads_before: Int
    """Input heads of each token before the rotated ones."""
    var input_heads_after: Int
    """Input heads of each token after the rotated ones."""
    var output_heads_after: Int
    """Output heads of each token after the written ones."""
    var channel_stride: Int
    """The element stride between channels, and between table columns."""
    var freqs_padding: Int
    """Elements after each table row."""
    var index_stride: Int
    """The element stride of the row offsets and the start positions."""


def packed() -> View:
    """Returns the view of operands that fill their buffers."""
    return View(0, 0, 0, 1, 0, 1)


@fieldwise_init
struct Case(Copyable, Movable):
    """One step to rotate: its shapes, sequences, inputs and layout."""

    var label: String
    var num_heads: Int
    var head_dim: Int
    var rope_dim: Int
    var seq_lens: List[Int]
    var start_pos: List[Int]
    var seed: UInt32
    var view: View


def _launch[
    freq_dtype: DType,
    //,
    num_cores: Int,
    interleaved: Bool,
    rope_first: Bool,
](
    ctx: DeviceContext,
    x: DataPtr,
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    row_offsets: IdxPtr,
    start_pos: IdxPtr,
    output: DataPtr,
    total_tokens: Int,
    batch_size: Int,
    num_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    strides: Strides,
    thread_mask: Int,
) raises:
    comptime kernel = rope_ragged_device[
        dtype=DTYPE,
        freq_dtype=freq_dtype,
        num_cores=num_cores,
        interleaved=interleaved,
        rope_first=rope_first,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(thread_mask)
        ),
        compiled,
        x,
        freqs,
        row_offsets,
        start_pos,
        output,
        total_tokens,
        batch_size,
        num_heads,
        head_dim,
        rope_dim,
        strides.input_token,
        strides.input_head,
        strides.input_channel,
        strides.output_token,
        strides.output_head,
        strides.output_channel,
        strides.freqs_row,
        strides.freqs_column,
        strides.row_offsets,
        strides.start_pos,
    )


def _reference[
    freq_dtype: DType, //, interleaved: Bool, rope_first: Bool
](
    x: List[Scalar[DTYPE]],
    freqs: List[Scalar[freq_dtype]],
    seq_lens: List[Int],
    start_pos: List[Int],
    num_heads: Int,
    head_dim: Int,
    rope_dim: Int,
) -> List[Float32]:
    """Returns the rotation `nn.rope.rope_ragged` computes, in fp32.

    Pair `p` of the rotated region is channels `(2p, 2p + 1)` when interleaved
    and `(p, p + rope_dim / 2)` otherwise, and `freqs` row `pos` holds its
    (cos, sin) at `2p` and `2p + 1`.
    """
    var want = List[Float32](length=len(x), fill=0.0)
    for i in range(len(x)):
        want[i] = Float32(x[i])
    var rope_col = 0 if rope_first else head_dim - rope_dim
    var half = rope_dim // 2
    var token = 0
    for b in range(len(seq_lens)):
        for i in range(seq_lens[b]):
            var row = (start_pos[b] + i) * rope_dim
            for h in range(num_heads):
                var base = (token * num_heads + h) * head_dim + rope_col
                for p in range(half):
                    var re_idx: Int
                    var im_idx: Int
                    comptime if interleaved:
                        re_idx = base + 2 * p
                        im_idx = re_idx + 1
                    else:
                        re_idx = base + p
                        im_idx = re_idx + half
                    var c = Float32(freqs[row + 2 * p])
                    var s = Float32(freqs[row + 2 * p + 1])
                    var re = Float32(x[re_idx])
                    var im = Float32(x[im_idx])
                    want[re_idx] = re * c - im * s
                    want[im_idx] = re * s + im * c
            token += 1
    return want^


def run_case[
    interleaved: Bool, rope_first: Bool, freq_dtype: DType
](ctx: DeviceContext, tc: Case) raises:
    """Rotates one step of sequences of `tc.seq_lens` new tokens after
    `tc.start_pos` cached ones, placed in buffers as `tc.view` says, on two
    launch shapes."""
    var num_heads = tc.num_heads
    var head_dim = tc.head_dim
    var rope_dim = tc.rope_dim
    var batch_size = len(tc.seq_lens)
    var total_tokens = 0
    var max_pos = 1
    for b in range(batch_size):
        total_tokens += tc.seq_lens[b]
        max_pos = max(max_pos, tc.start_pos[b] + tc.seq_lens[b])
    var elems = total_tokens * num_heads * head_dim

    var rng = Rng(tc.seed)
    var x_h = List[Scalar[DTYPE]](length=elems, fill=0)
    for i in range(elems):
        x_h[i] = Scalar[DTYPE](rng.next_signed())
    # Real rotations at distinct angles, so a wrong position or pairing shows.
    var freqs_h = List[Scalar[freq_dtype]](length=max_pos * rope_dim, fill=0)
    for pos in range(max_pos):
        for p in range(rope_dim // 2):
            var angle = Float32(pos * (p + 1)) * 0.037
            freqs_h[pos * rope_dim + 2 * p] = Scalar[freq_dtype](cos(angle))
            freqs_h[pos * rope_dim + 2 * p + 1] = Scalar[freq_dtype](sin(angle))
    var want = _reference[interleaved, rope_first](
        x_h, freqs_h, tc.seq_lens, tc.start_pos, num_heads, head_dim, rope_dim
    )

    var view = tc.view.copy()
    var cs = view.channel_stride
    var input_heads = (
        view.input_heads_before + num_heads + view.input_heads_after
    )
    var output_heads = num_heads + view.output_heads_after
    var strides = Strides(
        input_heads * head_dim * cs,
        head_dim * cs,
        cs,
        output_heads * head_dim * cs,
        head_dim * cs,
        cs,
        rope_dim * cs + view.freqs_padding,
        cs,
        view.index_stride,
        view.index_stride,
    )
    var input_base = view.input_heads_before * strides.input_head
    var input_len = total_tokens * strides.input_token + GUARD
    var output_len = total_tokens * strides.output_token + GUARD
    var freqs_len = max_pos * strides.freqs_row

    # Elements outside the views hold values the kernel must not use.
    var input_h = List[Scalar[DTYPE]](length=input_len, fill=0)
    for i in range(input_len):
        input_h[i] = Scalar[DTYPE](rng.next_signed())
    var in_view = List[Bool](length=output_len, fill=False)
    for t in range(total_tokens):
        for h in range(num_heads):
            for c in range(head_dim):
                input_h[
                    input_base
                    + t * strides.input_token
                    + h * strides.input_head
                    + c * cs
                ] = x_h[(t * num_heads + h) * head_dim + c]
                in_view[
                    t * strides.output_token + h * strides.output_head + c * cs
                ] = True
    var freqs_wide = List[Scalar[freq_dtype]](length=freqs_len, fill=7.0)
    for pos in range(max_pos):
        for j in range(rope_dim):
            freqs_wide[pos * strides.freqs_row + j * cs] = freqs_h[
                pos * rope_dim + j
            ]
    var row_offsets_h = List[UInt32](
        length=(batch_size + 1) * view.index_stride, fill=0
    )
    var start_pos_h = List[UInt32](
        length=batch_size * view.index_stride, fill=0
    )
    var offset = 0
    for b in range(batch_size):
        row_offsets_h[b * view.index_stride] = UInt32(offset)
        start_pos_h[b * view.index_stride] = UInt32(tc.start_pos[b])
        offset += tc.seq_lens[b]
    row_offsets_h[batch_size * view.index_stride] = UInt32(offset)
    var unwritten = List[Scalar[DTYPE]](length=output_len, fill=nan[DTYPE]())

    var input_d = ctx.enqueue_create_buffer[DTYPE](input_len)
    var freqs_d = ctx.enqueue_create_buffer[freq_dtype](freqs_len)
    var row_offsets_d = ctx.enqueue_create_buffer[.uint32](len(row_offsets_h))
    var start_pos_d = ctx.enqueue_create_buffer[.uint32](len(start_pos_h))
    var out_d = ctx.enqueue_create_buffer[DTYPE](output_len)
    ctx.enqueue_copy(input_d, input_h.unsafe_ptr())
    ctx.enqueue_copy(freqs_d, freqs_wide.unsafe_ptr())
    ctx.enqueue_copy(row_offsets_d, row_offsets_h.unsafe_ptr())
    ctx.enqueue_copy(start_pos_d, start_pos_h.unsafe_ptr())
    ctx.synchronize()
    # The copies read through raw pointers: keep their sources alive past them.
    _ = input_h^
    _ = freqs_wide^
    _ = row_offsets_h^
    _ = start_pos_h^

    var input_p = (
        input_d.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(input_base)
    )
    var freqs_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
    var row_offsets_p = row_offsets_d.unsafe_ptr().as_unsafe_any_origin()
    var start_pos_p = start_pos_d.unsafe_ptr().as_unsafe_any_origin()
    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()
    var got = List[Scalar[DTYPE]](length=output_len, fill=0)
    var rope_col = 0 if rope_first else head_dim - rope_dim
    for launch in range(2):
        ctx.enqueue_copy(out_d, unwritten.unsafe_ptr())
        var name: String
        if launch == 0:
            name = "every core, every thread"
            _launch[DRAGONFLY_NUM_CORES, interleaved, rope_first](
                ctx,
                input_p,
                freqs_p,
                row_offsets_p,
                start_pos_p,
                out_p,
                total_tokens,
                batch_size,
                num_heads,
                head_dim,
                rope_dim,
                strides,
                NPU_ALL_THREADS,
            )
        else:
            name = "1 core, HVX threads"
            _launch[1, interleaved, rope_first](
                ctx,
                input_p,
                freqs_p,
                row_offsets_p,
                start_pos_p,
                out_p,
                total_tokens,
                batch_size,
                num_heads,
                head_dim,
                rope_dim,
                strides,
                hvx_mask(),
            )
        ctx.enqueue_copy(got.unsafe_ptr(), out_d)
        ctx.synchronize()

        var max_error: Float32 = 0
        var bad = 0
        var outside_written = 0
        for i in range(output_len):
            if not in_view[i] and not isnan(Float32(got[i])):
                outside_written += 1
        for t in range(total_tokens):
            for h in range(num_heads):
                for c in range(head_dim):
                    var logical = (t * num_heads + h) * head_dim + c
                    var value = got[
                        t * strides.output_token
                        + h * strides.output_head
                        + c * cs
                    ]
                    if c < rope_col or c >= rope_col + rope_dim:
                        if value.to_bits() != x_h[logical].to_bits():
                            bad += 1
                        continue
                    var error = abs(Float32(value) - want[logical])
                    if isnan(Float32(value)) or not error <= ATOL:
                        bad += 1
                    if error > max_error:
                        max_error = error
        var summary = String(tc.label, ", ", name, ": max_error=", max_error)
        assert_equal(bad, 0, msg=String(summary, ", mismatches"))
        assert_equal(
            outside_written, 0, msg=String(summary, ", writes outside the view")
        )

    # The launches hold raw pointers: keep the buffers alive past them.
    _ = input_d^
    _ = freqs_d^
    _ = row_offsets_d^
    _ = start_pos_d^
    _ = out_d^
    _ = unwritten^


def run_cases[
    interleaved: Bool, rope_first: Bool, freq_dtype: DType = DTYPE
](cases: List[Case]) raises:
    with DeviceContext.qaic() as ctx:
        for tc in cases:
            run_case[interleaved, rope_first, freq_dtype](ctx, tc)


def test_non_interleaved() raises:
    # The Gemma 4 assistant's layers: non-interleaved, full width, heads of
    # 256 (sliding) and 512 (global), decode and prefill mixed.
    var cases: List[Case] = [
        Case(
            "d=256 decode B=3", 8, 256, 256, [1, 1, 1], [10, 0, 37], 1, packed()
        ),
        Case(
            "d=512 mixed B=4 with an empty sequence",
            4,
            512,
            512,
            [1, 3, 0, 2],
            [10, 0, 7, 5],
            2,
            packed(),
        ),
        # Half a head narrower than an HVX vector: the scalar tail.
        Case("d=72 prefill B=2", 3, 72, 72, [2, 5], [0, 4], 3, packed()),
        # A step with no tokens must launch and write nothing.
        Case("empty step", 2, 128, 128, [0], [5], 4, packed()),
        # Heads 1-2 of 4, a table cut from wider rows, gaps between the output
        # heads and strided index arrays, on the HVX path.
        Case(
            "view: 2 of 4 heads, padded table rows, strided indices",
            2,
            128,
            128,
            [2, 3],
            [4, 0],
            5,
            View(1, 1, 1, 1, 32, 2),
        ),
        # Channels two elements apart take the scalar path.
        Case(
            "view: channel stride 2 and every other stride, d=256",
            2,
            256,
            256,
            [1, 3, 0, 2],
            [10, 0, 7, 5],
            6,
            View(1, 0, 1, 2, 8, 3),
        ),
    ]
    run_cases[False, False](cases)


def test_fp32_freqs() raises:
    var cases: List[Case] = [
        Case("d=256 fp32 freqs B=2", 2, 256, 256, [3, 1], [1, 20], 7, packed()),
    ]
    run_cases[False, False, DType.float32](cases)


def test_interleaved_trailing() raises:
    var cases: List[Case] = [
        Case("interleaved d=128 B=2", 4, 128, 128, [4, 1], [0, 9], 8, packed()),
        Case(
            "interleaved d=192 trailing 64 rotate",
            2,
            192,
            64,
            [3, 2],
            [2, 0],
            9,
            packed(),
        ),
        Case(
            "view: channel stride 2, trailing 64 of 128 rotate",
            2,
            128,
            64,
            [3, 2],
            [2, 0],
            10,
            View(0, 0, 0, 2, 0, 1),
        ),
    ]
    run_cases[True, False](cases)


def test_interleaved_leading() raises:
    var cases: List[Case] = [
        Case(
            "interleaved d=192 leading 64 rotate",
            2,
            192,
            64,
            [3, 2],
            [2, 0],
            11,
            packed(),
        ),
        Case(
            "view: channel stride 2, leading 64 of 128 rotate",
            2,
            128,
            64,
            [3, 2],
            [2, 0],
            12,
            View(0, 0, 0, 2, 0, 1),
        ),
    ]
    run_cases[True, True](cases)


def test_full_width_rope_first() raises:
    # At full width, `rope_first` changes nothing.
    var cases: List[Case] = [
        Case(
            "d=128 full width with rope_first",
            2,
            128,
            128,
            [2, 3],
            [6, 0],
            13,
            packed(),
        ),
    ]
    run_cases[False, True](cases)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
