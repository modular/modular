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
"""Dragonfly device body of `mo.composite.rope.ragged`: RoPE over a ragged batch at
each token's cache position, with no KV-cache store."""

from std.math import ceildiv

from qaic_max.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)

from .rope_split_store import VW, _copy_vec, _rope_one_head


@fieldwise_init
struct _Strides(TrivialRegisterPassable):
    """The element strides of a `[tokens, heads, channels]` tensor."""

    var token: Int
    var head: Int
    var channel: Int

    @inline(.always)
    def head_offset(self, token: Int, head: Int) -> Int:
        """Returns the offset of the first channel of a token's head."""
        return token * self.token + head * self.head


def rope_ragged_device[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    num_cores: Int,
    interleaved: Bool,
    rope_first: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    start_pos: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    total_tokens: Int,
    batch_size: Int,
    num_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    input_token_stride: Int,
    input_head_stride: Int,
    input_channel_stride: Int,
    output_token_stride: Int,
    output_head_stride: Int,
    output_channel_stride: Int,
    freqs_row_stride: Int,
    freqs_column_stride: Int,
    row_offsets_stride: Int,
    start_pos_stride: Int,
):
    """Applies RoPE to every head of a ragged batch, as a launch on
    `num_cores` cores.

    Token `t` of sequence `b` rotates by `freqs` row
    `start_pos[b] + t - row_offsets[b]`. When `rope_dim < head_dim`, only
    `rope_dim` channels of each head rotate: the leading ones with
    `rope_first`, the trailing ones otherwise. The other channels copy
    through unchanged.

    Every operand is read and written through its strides, so any view
    works. When the channels of a head, and of a `freqs` row, are contiguous,
    the heads rotate with HVX vectors; otherwise they rotate one element at
    a time.

    The (token, head) work-items go to the HVX threads in contiguous ranges,
    core by core. The launch must include every HVX thread of each core it
    uses; the DMA thread returns at once.

    Constraints:
        `head_dim` and `rope_dim` are even, and
        `0 < rope_dim <= head_dim`. A partial rotation
        (`rope_dim < head_dim`) needs `interleaved`: the stock
        non-interleaved partial RoPE pairs channels across the whole head,
        which this kernel does not do. At full width, `rope_first` changes
        nothing.

    Parameters:
        dtype: The element type of `input` and `output`.
        freq_dtype: The element type of `freqs`.
        num_cores: The number of cores the launch asks for. The work goes to
            this many cores, or to every core the device has if that is
            fewer.
        interleaved: Whether RoPE pairs neighbouring channels, rather than
            channel `j` with channel `j + rope_dim / 2`.
        rope_first: Whether the leading channels of a head rotate, rather
            than the trailing ones.

    Args:
        input: The `[total_tokens, num_heads, head_dim]` rows to rotate.
        freqs: The cos/sin table: one row of `rope_dim / 2` interleaved
            (cos, sin) pairs per position.
        row_offsets: The `batch_size + 1` token offsets of the sequences.
        start_pos: The cached tokens of each sequence before this step.
        output: The `[total_tokens, num_heads, head_dim]` rotated rows.
        total_tokens: The number of tokens in this step.
        batch_size: The number of sequences.
        num_heads: The number of heads of a token.
        head_dim: The width of a head.
        rope_dim: The number of channels of a head that rotate.
        input_token_stride: The element stride between tokens of `input`.
        input_head_stride: The element stride between heads of `input`.
        input_channel_stride: The element stride between channels of `input`.
        output_token_stride: The element stride between tokens of `output`.
        output_head_stride: The element stride between heads of `output`.
        output_channel_stride: The element stride between channels of
            `output`.
        freqs_row_stride: The element stride between rows of `freqs`.
        freqs_column_stride: The element stride between columns of `freqs`.
        row_offsets_stride: The element stride of `row_offsets`.
        start_pos_stride: The element stride of `start_pos`.
    """
    comptime num_threads = num_hvx_threads()
    var thread = npu_thread_idx()
    var cores = min(num_cores, npu_num_cores())
    var core = npu_core_idx()
    if thread >= num_threads or core >= cores:
        return

    # Not `npu_work_range`: it would also give work to the DMA thread, which a
    # declarative launch runs too.
    var num_items = total_tokens * num_heads
    var chunk = ceildiv(num_items, cores * num_threads)
    var first = (core * num_threads + thread) * chunk
    var last = min(first + chunk, num_items)
    if first >= last:
        return

    var input_strides = _Strides(
        input_token_stride, input_head_stride, input_channel_stride
    )
    var output_strides = _Strides(
        output_token_stride, output_head_stride, output_channel_stride
    )
    if (
        input_channel_stride == 1
        and output_channel_stride == 1
        and freqs_column_stride == 1
    ):
        _rope_ragged_items[interleaved=interleaved, rope_first=rope_first](
            input,
            freqs,
            row_offsets,
            start_pos,
            output,
            first,
            last,
            batch_size,
            num_heads,
            head_dim,
            rope_dim,
            input_strides,
            output_strides,
            freqs_row_stride,
            row_offsets_stride,
            start_pos_stride,
        )
    else:
        _rope_ragged_items_strided[
            interleaved=interleaved, rope_first=rope_first
        ](
            input,
            freqs,
            row_offsets,
            start_pos,
            output,
            first,
            last,
            batch_size,
            num_heads,
            head_dim,
            rope_dim,
            input_strides,
            output_strides,
            freqs_row_stride,
            freqs_column_stride,
            row_offsets_stride,
            start_pos_stride,
        )


# Out of line with HVX metadata: inlined under the thread test of
# `rope_ragged_device`, its vector code could be hoisted onto the DMA thread,
# which has no vector unit.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _rope_ragged_items[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
    rope_first: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    start_pos: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    batch_size: Int,
    num_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    input_strides: _Strides,
    output_strides: _Strides,
    freqs_row_stride: Int,
    row_offsets_stride: Int,
    start_pos_stride: Int,
):
    """Rotates the heads of work-items `[first, last)` with HVX vectors,
    where item `i` is head `i % num_heads` of token `i // num_heads`. The
    channels of each head and of each `freqs` row are contiguous."""
    var rope_col = 0 if rope_first else head_dim - rope_dim
    var token, head = divmod(first, num_heads)
    var seq = 0
    var freq_row = _freq_row(
        row_offsets,
        start_pos,
        batch_size,
        token,
        seq,
        freqs_row_stride,
        row_offsets_stride,
        start_pos_stride,
    )
    for _ in range(first, last):
        if head == num_heads:
            head = 0
            token += 1
            freq_row = _freq_row(
                row_offsets,
                start_pos,
                batch_size,
                token,
                seq,
                freqs_row_stride,
                row_offsets_stride,
                start_pos_stride,
            )
        var src = input_strides.head_offset(token, head)
        var dst = output_strides.head_offset(token, head)
        _copy_vec[W=VW](input, src, output, dst, rope_col)
        _rope_one_head[interleaved=interleaved, W=VW](
            input,
            src + rope_col,
            output,
            dst + rope_col,
            freqs,
            freq_row,
            rope_dim,
            head_dim - rope_col,
        )
        head += 1


def _rope_ragged_items_strided[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
    rope_first: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    start_pos: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    batch_size: Int,
    num_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    input_strides: _Strides,
    output_strides: _Strides,
    freqs_row_stride: Int,
    freqs_column_stride: Int,
    row_offsets_stride: Int,
    start_pos_stride: Int,
):
    """Rotates the heads of work-items `[first, last)` one element at a time,
    with the same pairing and fp32 math as `_rope_one_head`, for operands
    whose channels or `freqs` columns aren't contiguous."""
    var rope_col = 0 if rope_first else head_dim - rope_dim
    var half = rope_dim // 2
    var token, head = divmod(first, num_heads)
    var seq = 0
    var freq_row = _freq_row(
        row_offsets,
        start_pos,
        batch_size,
        token,
        seq,
        freqs_row_stride,
        row_offsets_stride,
        start_pos_stride,
    )
    for _ in range(first, last):
        if head == num_heads:
            head = 0
            token += 1
            freq_row = _freq_row(
                row_offsets,
                start_pos,
                batch_size,
                token,
                seq,
                freqs_row_stride,
                row_offsets_stride,
                start_pos_stride,
            )
        var src = input_strides.head_offset(token, head)
        var dst = output_strides.head_offset(token, head)
        for c in range(head_dim):
            if c >= rope_col and c < rope_col + rope_dim:
                continue
            output.unsafe_offset(
                dst + c * output_strides.channel
            )[] = input.unsafe_offset(src + c * input_strides.channel)[]
        for p in range(half):
            var re_col: Int
            var im_col: Int
            comptime if interleaved:
                re_col = rope_col + 2 * p
                im_col = re_col + 1
            else:
                re_col = rope_col + p
                im_col = re_col + half
            var cos = Float32(
                freqs.unsafe_offset(freq_row + 2 * p * freqs_column_stride)[]
            )
            var sin = Float32(
                freqs.unsafe_offset(
                    freq_row + (2 * p + 1) * freqs_column_stride
                )[]
            )
            var re = Float32(
                input.unsafe_offset(src + re_col * input_strides.channel)[]
            )
            var im = Float32(
                input.unsafe_offset(src + im_col * input_strides.channel)[]
            )
            output.unsafe_offset(
                dst + re_col * output_strides.channel
            )[] = Scalar[dtype](re * cos - im * sin)
            output.unsafe_offset(
                dst + im_col * output_strides.channel
            )[] = Scalar[dtype](re * sin + im * cos)
        head += 1


@inline(.always)
def _freq_row(
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    start_pos: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    token: Int,
    mut seq: Int,
    freqs_row_stride: Int,
    row_offsets_stride: Int,
    start_pos_stride: Int,
) -> Int:
    """Returns the offset of the `freqs` row at token `token`'s position, and
    moves `seq` forward to the token's sequence.

    A thread's tokens only move forward, so the scan resumes from the
    previous token's sequence. An empty sequence's offsets are equal, so the
    scan passes over it.
    """
    while (
        seq + 1 < batch_size
        and Int(row_offsets.unsafe_offset((seq + 1) * row_offsets_stride)[])
        <= token
    ):
        seq += 1
    var pos = (
        Int(start_pos.unsafe_offset(seq * start_pos_stride)[])
        + token
        - Int(row_offsets.unsafe_offset(seq * row_offsets_stride)[])
    )
    return pos * freqs_row_stride
