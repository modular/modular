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
"""Depthwise causal short convolution over a ring of past inputs.

A request's conv state is a ring indexed by absolute position: the input at
position `p` lives at `ring[p % R]`. One launch computes `x + conv(x)` and
commits the chunk:

- Output: a tap at `p - j` reads `x` when it is inside the chunk, the ring
  when it is before the chunk, and zero before position zero.
- Commit: each sequence's last `R` inputs are written into their entries.

Only the first `width - 1` tokens of a chunk read the ring, and the commit
overwrites entries they read. One thread therefore computes those tokens
and then commits, so every read of an old entry precedes the write of its
replacement in program order. Every other token reads only `x`.

One code path covers decode, prefill, mixed batches and speculative verify.
A rejected draft token's entry is overwritten once the sequence passes its
position again, so `R` must be `width - 1` plus the largest rollback.

In-forward checkpoints: with `checkpoint`, each requested row also gets its
state as of after its first `t` tokens in this launch written into a fresh
ring slot, the slot a forward that ended there would have left. That is the
inputs at positions `P + t - R .. P + t - 1`, `P` the chunk's first
position, each at its own index `p % R`: those inside the chunk come from
`x`, those before it from the row's ring, read by the commit's own thread
before the commit replaces them. Entries below position zero are left
alone, since every reader masks them. The operands are those of
`max.nn._graph_ops.state_space.checkpoints`: per row `b` and slot `c`, `t =
tokens[b, c]` (-1 for none) and the ring slot `rows[layer_row, b, c]`, the
leaf's whole table read at the launch's layer row as the slot table is. A row's
used slots come first and ascend, each `0 < t < len_b`; any other request
traps on the device, so a stale checkpoint is never published. One thread of
each row's first token checks the row (and the empty rows beside it) after
its own outputs, so no other block of the launch waits on a check.
"""

from std.math import ceildiv
from std.os import abort
from std.sys.info import align_of, simd_width_of
from std.utils.numerics import get_accum_type

from max.gpu import WARP_SIZE, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext, default_accelerator
from max.gpu.host.info import is_gpu
from max.gpu.memory import AddressSpace
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_attributes,
)
from kv_cache.types import (
    KVCacheStaticParams,
    KVCacheT,
    PagedKVCacheCollection,
)
from layout import TileTensor
from layout.coord import Coord
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id

from nn._ragged_utils import get_batch_and_token_idx_from_row_offsets
from nn.normalization import _rms_norm_warp_tiling_subkernel

comptime _BLOCK = 256
"""Threads per block."""

comptime CheckpointTokens = ImmPointer[Int32, ImmUnsafeUntrackedOrigin]
"""Device pointer to `[batch, slots]` int32 checkpoint offsets."""
comptime CheckpointRows = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin]
"""Device pointer to `[batch, slots]` uint32 checkpoint ring slots."""


@fieldwise_init
struct ConvRingCheckpoints(TrivialRegisterPassable):
    """One ring's in-forward checkpoint operands, as a launch takes them:
    `tokens` and this layer's `rows`, `[batch, slots]` each and dense."""

    var tokens: CheckpointTokens
    var rows: CheckpointRows
    var slots: Int
    """Checkpoints a row can take: both operands' inner extent."""

    @staticmethod
    def none() -> Self:
        """No checkpoint operands, for a launch that writes none."""
        return Self(
            CheckpointTokens.unsafe_dangling(),
            CheckpointRows.unsafe_dangling(),
            0,
        )


def ring_checkpoints(
    op_name: StaticString,
    tokens: TileTensor[.int32, address_space=.generic, ...],
    rows: TileTensor[.uint32, address_space=.generic, ...],
    layer_row: UInt32,
    batch_size: Int,
) raises -> ConvRingCheckpoints:
    """Checks an op's checkpoint operands and returns this layer's by
    address: int32 `tokens` of `[batch_size, C]` and the leaf's whole uint32
    `rows` table of `[num_layers, batch_size, C]`, both dense, read at
    `layer_row` as the slot table is, so no per-layer slice is
    materialized."""
    comptime assert tokens.flat_rank == 2, "checkpoint_tokens is [batch, C]"
    comptime assert (
        rows.flat_rank == 3
    ), "checkpoint_rows is [num_layers, batch, C]"
    var slots = Int(tokens.dim[1]())
    if (
        Int(tokens.dim[0]()) != batch_size
        or Int(rows.dim[1]()) != batch_size
        or Int(rows.dim[2]()) != slots
        or Int(layer_row) >= Int(rows.dim[0]())
    ):
        raise Error(
            op_name,
            ": checkpoint_tokens must be [",
            batch_size,
            ", C] and checkpoint_rows [num_layers, ",
            batch_size,
            ", C] with layer row ",
            layer_row,
            " in range, got [",
            Int(tokens.dim[0]()),
            ", ",
            slots,
            "] and [",
            Int(rows.dim[0]()),
            ", ",
            Int(rows.dim[1]()),
            ", ",
            Int(rows.dim[2]()),
            "]",
        )
    if (
        batch_size > 0
        and slots > 0
        and not (
            Int(tokens.dynamic_stride(1)) == 1
            and Int(tokens.dynamic_stride(0)) == slots
            and Int(rows.dynamic_stride(2)) == 1
            and Int(rows.dynamic_stride(1)) == slots
            and Int(rows.dynamic_stride(0)) == batch_size * slots
        )
    ):
        raise Error(
            op_name, ": checkpoint_tokens and checkpoint_rows must be dense"
        )
    return ConvRingCheckpoints(
        tokens.as_imm()
        .unsafe_ptr()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        rows.as_imm()
        .unsafe_ptr()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        .unsafe_offset(Int(layer_row) * batch_size * slots),
        slots,
    )


@always_inline
def checkpoint_tokens_ok(
    tokens: CheckpointTokens, row: Int, slots: Int, length: Int
) -> Bool:
    """Returns whether row `row`'s checkpoint tokens are well formed for a
    row of `length` tokens: each used slot `0 < t < length` and after the
    previous one, unused slots (-1) last."""
    var prev = 0
    var ended = False
    for c in range(slots):
        var t = Int(tokens.unsafe_offset(row * slots + c)[])
        if t == -1:
            ended = True
            continue
        if ended or t <= prev or t >= length:
            return False
        prev = t
    return True


@no_inline
def checkpoint_trap(
    op: StaticString,
    tokens: CheckpointTokens,
    row: Int,
    slots: Int,
    length: Int,
) -> Never:
    """Reports row `row`'s malformed checkpoint request and traps. Every
    rejecting thread prints, since `abort` prints only from the grid's first
    thread."""
    print(
        op,
        ": row ",
        row,
        " of ",
        length,
        " tokens asks for a checkpoint it cannot take (each t: 0 < t < ",
        length,
        ", ascending, -1 trailing); first t = ",
        tokens.unsafe_offset(row * slots)[],
        sep="",
    )
    abort()


@always_inline
def check_checkpoint_row[
    origin: ImmOrigin, address_space: AddressSpace, //
](
    op: StaticString,
    tokens: CheckpointTokens,
    slots: Int,
    row_offsets: Pointer[UInt32, origin, address_space=address_space],
    batch_size: Int,
    total_tokens: Int,
    row: Int,
):
    """Traps when row `row` or an empty row next to it asks for a malformed
    checkpoint.

    One thread of each non-empty row's first token calls this: it checks
    the row, the empty rows right before it and, from the batch's last
    non-empty row, the empty rows after it. Every row is checked once, by a
    thread that already reads the row's requests, so a launch's other blocks
    carry no check. (A launch with no tokens checks in
    `enqueue_checkpoints_none`.)
    """
    var start = Int(row_offsets.unsafe_offset(row)[])
    var end = Int(row_offsets.unsafe_offset(row + 1)[])
    if not checkpoint_tokens_ok(tokens, row, slots, end - start):
        checkpoint_trap(op, tokens, row, slots, end - start)
    var k = row - 1
    while k >= 0 and Int(row_offsets.unsafe_offset(k)[]) == start:
        if not checkpoint_tokens_ok(tokens, k, slots, 0):
            checkpoint_trap(op, tokens, k, slots, 0)
        k -= 1
    if end == total_tokens:
        for k in range(row + 1, batch_size):
            if not checkpoint_tokens_ok(tokens, k, slots, 0):
                checkpoint_trap(op, tokens, k, slots, 0)


def _checkpoints_none_kernel[
    op: StaticString
](tokens: CheckpointTokens, count: Int32):
    """Traps when any of the first `count` checkpoint tokens asks for a
    checkpoint: the launch of `op` for a batch of no tokens, which writes
    none."""
    var i = block_idx.x * block_dim.x + thread_idx.x
    while i < Int(count):
        if tokens.unsafe_offset(i)[] != -1:
            print(
                op,
                ": checkpoint entry ",
                i,
                " asks for t = ",
                tokens.unsafe_offset(i)[],
                " in a batch of no tokens",
                sep="",
            )
            abort()
        i += grid_dim.x * block_dim.x


def enqueue_checkpoints_none[
    op: StaticString
](
    checkpoints: ConvRingCheckpoints, batch_size: Int, context: DeviceContext
) raises:
    """Traps on the device, naming `op`, when a launch of it with no tokens
    is asked for a checkpoint, which it cannot write."""
    var count = batch_size * checkpoints.slots
    if count == 0:
        return
    context.enqueue_function[_checkpoints_none_kernel[op]](
        checkpoints.tokens,
        Int32(count),
        grid_dim=1,
        block_dim=WARP_SIZE,
    )


def _vector_width[dtype: DType, a: Int, b: Int]() -> Int:
    """The GPU vector width when `a` and `b` are static and divide by it,
    else 1."""
    comptime simd_width = simd_width_of[dtype, target=default_accelerator()]()
    if a == -1 or b == -1 or a % simd_width != 0 or b % simd_width != 0:
        return 1
    return simd_width


@inline(.always)
def _ring_slot(
    conv_rows: TileTensor[mut=False, .uint32, ...],
    layer_row: UInt32,
    batch_idx: Int,
) -> Int:
    """Returns the ring slot `batch_idx` occupies in row `layer_row` of
    `conv_rows`."""
    return Int(conv_rows[Int(layer_row), batch_idx][0])


@inline(.always)
def _short_conv_ring_step[
    x_dtype: DType,
    ring_dtype: DType,
    //,
    width: Int,
    accum_dtype: DType,
    simd_width: Int = 1,
](
    x: TileTensor[mut=False, x_dtype, ...],
    weight: TileTensor[mut=False, x_dtype, ...],
    ring: TileTensor[ring_dtype, ...],
    token_idx: Int,
    col: Int,
    channel: Int,
    slot: Int,
    position: Int,
    chunk_start: Int,
) -> SIMD[accum_dtype, simd_width]:
    """`x + conv(x)` for one token of `simd_width` adjacent channels.

    `x[token_idx, col]` is the token's input. Tap `j` reads position
    `position - j` from `x` when it is at or after `chunk_start`, from
    `ring[slot, (position - j) % R, channel]` when it is before the chunk,
    else zero. `weight[channel, width - 1]` multiplies the current input,
    `weight[channel, width - 1 - j]` the input `j` back, as in
    `causal_conv1d`.
    """
    comptime ring_len = ring.static_shape[1]
    comptime assert ring_len != -1, "the conv ring needs a static length"
    comptime assert (
        ring_len >= width - 1
    ), "the conv ring must hold at least width - 1 positions of history"

    # weight is [channels, width], so this thread's taps are one contiguous
    # run; load it once and transpose into one vector per tap.
    var taps = Array[SIMD[accum_dtype, simd_width], width](fill=0)
    comptime if width & (width - 1) == 0:
        var run = weight.load[
            width=simd_width * width,
            alignment=align_of[SIMD[x_dtype, simd_width]](),
        ](Coord(channel, 0)).cast[accum_dtype]()
        comptime for i in range(simd_width):
            comptime for w in range(width):
                taps[w][i] = run[i * width + w]
    else:
        comptime for w in range(width):
            comptime for i in range(simd_width):
                taps[w][i] = weight[channel + i, w].cast[accum_dtype]()[0]

    var x_cur = x.load[width=simd_width]((token_idx, col)).cast[accum_dtype]()
    var acc = x_cur + x_cur * taps[width - 1]
    comptime for j in range(1, width):
        var tap_pos = position - j
        var value = SIMD[accum_dtype, simd_width](0)
        if tap_pos >= chunk_start:
            value = x.load[width=simd_width]((token_idx - j, col)).cast[
                accum_dtype
            ]()
        elif tap_pos >= 0:
            value = ring.load[width=simd_width](
                (slot, tap_pos % ring_len, channel)
            ).cast[accum_dtype]()
        acc += value * taps[width - 1 - j]
    return acc


@inline(.always)
def _commit_sequence_tail[
    x_dtype: DType,
    //,
    simd_width: Int,
](
    x: TileTensor[mut=False, x_dtype, ...],
    ring: TileTensor[mut=True, ...],
    positions: TileTensor[mut=False, .uint32, ...],
    slot: Int,
    first_token: Int,
    end: Int,
    col: Int,
    channel: Int,
):
    """Writes `simd_width` channels of a sequence's last `R` inputs into its
    slot.

    `first_token` and `end` bound the sequence's rows. Earlier inputs share
    entries with later ones, so only the tail is written and every entry has
    one writer.
    """
    comptime ring_len = ring.static_shape[1]
    comptime assert ring_len != -1, "the conv ring needs a static length"

    for token_idx in range(max(first_token, end - ring_len), end):
        var position = Int(positions[token_idx][0])
        ring.store(
            (slot, position % ring_len, channel),
            x.load[width=simd_width]((token_idx, col)).cast[ring.dtype](),
        )


@always_inline
def _write_sequence_checkpoints[
    x_dtype: DType,
    //,
    simd_width: Int,
](
    x: TileTensor[mut=False, x_dtype, ...],
    ring: TileTensor[mut=True, ...],
    tokens: CheckpointTokens,
    rows: CheckpointRows,
    slots: Int,
    batch_idx: Int,
    slot: Int,
    first_token: Int,
    end: Int,
    chunk_start: Int,
    col: Int,
    channel: Int,
):
    """Writes `simd_width` channels of each of the sequence's requested
    checkpoints into its slot.

    The checkpoint at `t` is the ring a forward ending after the
    sequence's first `t` tokens would leave: positions `chunk_start + t - R`
    up to `chunk_start + t`, from `x` inside the chunk and from `slot`
    before it. The caller runs this before it commits, in the thread that
    commits these channels, so every ring read sees the old entry. A
    malformed `t` is skipped here; the launch's check traps on it.
    """
    comptime ring_len = ring.static_shape[1]
    comptime assert ring_len != -1, "the conv ring needs a static length"

    var length = end - first_token
    for c in range(slots):
        var t = Int(tokens.unsafe_offset(batch_idx * slots + c)[])
        if t <= 0 or t >= length:
            continue
        var dst = Int(rows.unsafe_offset(batch_idx * slots + c)[])
        var stop = chunk_start + t
        for position in range(max(0, stop - ring_len), stop):
            var value: SIMD[ring.dtype, simd_width]
            if position >= chunk_start:
                value = x.load[width=simd_width](
                    (first_token + position - chunk_start, col)
                ).cast[ring.dtype]()
            else:
                value = ring.load[width=simd_width](
                    (slot, position % ring_len, channel)
                )
            ring.store((dst, position % ring_len, channel), value)


def short_conv_ring[
    dtype: DType,
    ring_dtype: DType,
    //,
    commit: Bool,
    out_divisor: Float32 = 1.0,
    checkpoint: Bool = False,
](
    x: TileTensor[mut=False, dtype, ...],
    weight: TileTensor[mut=False, dtype, ...],
    ring: TileTensor[mut=True, ring_dtype, ...],
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    positions: TileTensor[mut=False, .uint32, ...],
    conv_rows: TileTensor[mut=False, .uint32, ...],
    layer_row: UInt32,
    output: TileTensor[mut=True, dtype, ...],
    context: DeviceContext,
    checkpoints: ConvRingCheckpoints = ConvRingCheckpoints.none(),
) raises:
    """`x + conv(x)` over a ragged batch, committing each sequence's last `R`
    inputs into the ring when `commit` is set. A non-unit `out_divisor` divides
    the float32 sum before it rounds to `dtype`, so a scaled residual conv
    rounds once. With `checkpoint`, also writes the in-forward checkpoints
    `checkpoints` asks for (see the module docs); without it they are unread.

    `x`, `output`: `[total_seq_len, channels]`. `weight`: `[channels,
    width]`. `ring`: `[slots, R, channels]`. `positions` is per token.
    `conv_rows`: `[num_layers, batch]` ring slot per sequence; `layer_row`
    picks this layer's row. Without `commit` the ring is only read, but for
    the checkpoint slots.
    """
    comptime assert context.target.is_gpu(), "short_conv_ring is GPU-only"
    comptime assert x.flat_rank == 2, "x must be [total_seq_len, channels]"
    comptime assert output.flat_rank == 2, "output must match x"
    comptime assert weight.flat_rank == 2, "weight must be [channels, width]"
    comptime assert ring.flat_rank == 3, "ring must be [slots, R, channels]"
    comptime width = weight.static_shape[1]
    comptime assert width != -1, "Need static shape for weight"
    comptime accum_dtype = get_accum_type[dtype]()
    comptime vec = _vector_width[
        dtype, x.static_shape[1], ring.static_shape[2]
    ]()

    var total_seq_len = Int(x.dim[0]())
    var channels = Int(x.dim[1]())
    var batch_size = Int(input_row_offsets.dim[0]()) - 1
    if total_seq_len == 0:
        comptime if checkpoint:
            enqueue_checkpoints_none["short_conv_ring"](
                checkpoints, batch_size, context
            )
        return
    # Kernel captures must be fixed-width; Int is not device-passable.
    var channel_blocks = Int32(ceildiv(channels, _BLOCK * vec))
    var channels_dev = Int32(channels)
    var total_seq_len_dev = Int32(total_seq_len)
    var batch_dev = Int32(batch_size)
    var ckpt_tokens = checkpoints.tokens
    var ckpt_rows = checkpoints.rows
    var ckpt_slots = Int32(checkpoints.slots)

    def kernel() {
        var x,
        var weight,
        var ring,
        var input_row_offsets,
        var positions,
        var conv_rows,
        var layer_row,
        var output,
        var channel_blocks,
        var channels_dev,
        var total_seq_len_dev,
        var batch_dev,
        var ckpt_tokens,
        var ckpt_rows,
        var ckpt_slots,
    }:
        var token_idx = block_idx.x // Int(channel_blocks)
        var channel = (
            (block_idx.x % Int(channel_blocks)) * block_dim.x + thread_idx.x
        ) * vec

        if channel >= Int(channels_dev):
            return

        with PDL():
            var batch_idx, idx_in_seq = (
                get_batch_and_token_idx_from_row_offsets(
                    input_row_offsets, token_idx
                )
            )
            var slot = _ring_slot(conv_rows, layer_row, batch_idx)
            var end = Int(input_row_offsets[batch_idx + 1][0])
            var steps = 1
            comptime if commit:
                # Tokens 1 .. width - 2 read entries the commit overwrites, so
                # the chunk's first token computes them too.
                if idx_in_seq > 0 and idx_in_seq < width - 1:
                    return
                if idx_in_seq == 0:
                    steps = max(1, min(end - token_idx, width - 1))
            for step in range(steps):
                var token = token_idx + step
                var position = Int(positions[token][0])
                var value = _short_conv_ring_step[width, accum_dtype, vec](
                    x,
                    weight,
                    ring,
                    token,
                    channel,
                    channel,
                    slot,
                    position,
                    position - (idx_in_seq + step),
                )
                comptime if out_divisor != 1.0:
                    value = value / out_divisor.cast[accum_dtype]()
                output.store((token, channel), value.cast[dtype]())
            comptime if checkpoint:
                # After the row's outputs, so no block waits on the check;
                # before the commit, since a checkpoint reads the entries it
                # replaces.
                if idx_in_seq == 0 and channel == 0:
                    check_checkpoint_row(
                        "short_conv_ring",
                        ckpt_tokens,
                        Int(ckpt_slots),
                        input_row_offsets.unsafe_ptr(),
                        Int(batch_dev),
                        Int(total_seq_len_dev),
                        batch_idx,
                    )
                # A row of one token has no `t` with `0 < t < 1`.
                if idx_in_seq == 0 and end - token_idx > 1:
                    _write_sequence_checkpoints[vec](
                        x,
                        ring,
                        ckpt_tokens,
                        ckpt_rows,
                        Int(ckpt_slots),
                        batch_idx,
                        slot,
                        token_idx,
                        end,
                        Int(positions[token_idx][0]),
                        channel,
                        channel,
                    )
            comptime if commit:
                if idx_in_seq == 0:
                    _commit_sequence_tail[vec](
                        x,
                        ring,
                        positions,
                        slot,
                        token_idx,
                        end,
                        channel,
                        channel,
                    )

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        String(t"short_conv_ring.channels_{channels}"),
        task_id=get_safe_task_id(context),
    ):
        context.enqueue_closure(
            kernel,
            grid_dim=total_seq_len * Int(channel_blocks),
            block_dim=_BLOCK,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )


def _launch_fused_qk_rms_norm_short_conv[
    dtype: DType,
    ring_dtype: DType,
    cache_t: KVCacheT,
    //,
    head_dim: Int,
    width: Int,
    multiply_before_cast: Bool,
    apply_log_scaling: Bool,
    commit: Bool,
    checkpoint: Bool,
](
    qkvr: TileTensor[mut=False, dtype, ...],
    k_cache: cache_t,
    v_cache: cache_t,
    q_gamma: TileTensor[mut=False, dtype, ...],
    k_gamma: TileTensor[mut=False, dtype, ...],
    k_weight: TileTensor[mut=False, dtype, ...],
    v_weight: TileTensor[mut=False, dtype, ...],
    k_conv_ring: TileTensor[mut=True, ring_dtype, ...],
    v_conv_ring: TileTensor[mut=True, ring_dtype, ...],
    epsilon: Float32,
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    positions: TileTensor[mut=False, .uint32, ...],
    k_conv_rows: TileTensor[mut=False, .uint32, ...],
    v_conv_rows: TileTensor[mut=False, .uint32, ...],
    k_layer_row: UInt32,
    v_layer_row: UInt32,
    log_scaling: TileTensor[mut=False, .float32, ...],
    q_output: TileTensor[mut=True, dtype, ...],
    context: DeviceContext,
    k_checkpoints: ConvRingCheckpoints,
    v_checkpoints: ConvRingCheckpoints,
) raises:
    comptime kv_num_heads = cache_t.kv_params.num_heads
    comptime accum_dtype = get_accum_type[dtype]()
    comptime vec = _vector_width[dtype, head_dim, qkvr.static_shape[1]]()
    comptime warps_per_block = ceildiv(head_dim // vec, WARP_SIZE)
    comptime assert (
        warps_per_block
        <= context.default_device_info.max_thread_block_size // WARP_SIZE
    ), "fused short-conv prologue block size exceeds device max warps per block"

    # Captured scalars must be device-passable, hence `Int32` rather than `Int`.
    var total_seq_len = Int(qkvr.dim[0]())
    var q_num_heads = Int32(q_output.dim[1]())
    var q_rows = Int32(total_seq_len) * q_num_heads
    var kv_rows = Int32(total_seq_len * kv_num_heads)
    var total_seq_len_dev = Int32(total_seq_len)
    var batch_dev = Int32(Int(input_row_offsets.dim[0]()) - 1)
    # K's and V's requests are one table; only their slots differ.
    var ckpt_tokens = k_checkpoints.tokens
    var ckpt_slots = Int32(k_checkpoints.slots)
    var k_ckpt_rows = k_checkpoints.rows
    var v_ckpt_rows = v_checkpoints.rows

    # One block per (token, head) row, Q rows first, then K, then V; one
    # thread per `vec` elements of the head. Q and K are normed, V is not.
    def kernel() {
        var qkvr,
        var q_output,
        var k_cache,
        var v_cache,
        var q_gamma,
        var k_gamma,
        var k_weight,
        var v_weight,
        var k_conv_ring,
        var v_conv_ring,
        var input_row_offsets,
        var positions,
        var k_conv_rows,
        var v_conv_rows,
        var k_layer_row,
        var v_layer_row,
        var log_scaling,
        var epsilon,
        var q_num_heads,
        var q_rows,
        var kv_rows,
        var total_seq_len_dev,
        var batch_dev,
        var ckpt_tokens,
        var ckpt_slots,
        var k_ckpt_rows,
        var v_ckpt_rows,
    }:
        var n_q_rows = Int(q_rows)
        var n_kv_rows = Int(kv_rows)
        var row = block_idx.x
        var idx = thread_idx.x * vec
        var in_head = idx < head_dim
        var is_q = row < n_q_rows
        var is_k = not is_q and row < n_q_rows + n_kv_rows

        var token_idx: Int
        var head_idx: Int
        if is_q:
            token_idx = row // Int(q_num_heads)
            head_idx = row % Int(q_num_heads)
        else:
            var kv_row = row - n_q_rows - (0 if is_k else n_kv_rows)
            token_idx = kv_row // kv_num_heads
            head_idx = kv_row % kv_num_heads

        var batch_idx = 0
        var tok_in_seq = 0
        var end = 0
        var steps = 1
        var channel = head_idx * head_dim + idx
        var col = (Int(q_num_heads) + (0 if is_k else kv_num_heads)) * (
            head_dim
        ) + channel
        var slot = 0

        with PDL():
            if not is_q:
                batch_idx, tok_in_seq = (
                    get_batch_and_token_idx_from_row_offsets(
                        input_row_offsets, token_idx
                    )
                )
                end = Int(input_row_offsets[batch_idx + 1][0])
                slot = _ring_slot(
                    k_conv_rows, k_layer_row, batch_idx
                ) if is_k else (_ring_slot(v_conv_rows, v_layer_row, batch_idx))
                comptime if commit:
                    # Tokens 1 .. width - 2 read entries the commit overwrites,
                    # so the chunk's first token's block handles them too.
                    if tok_in_seq > 0 and tok_in_seq < width - 1:
                        return
                    if tok_in_seq == 0:
                        steps = max(1, min(end - token_idx, width - 1))

            for step in range(steps):
                var token = token_idx + step
                var token_in_seq = tok_in_seq + step
                var value = SIMD[accum_dtype, vec](0)
                var gamma_val = SIMD[dtype, vec](0)
                if is_q:
                    if in_head:
                        value = qkvr.load[width=vec](
                            (token, head_idx * head_dim + idx)
                        ).cast[accum_dtype]()
                        gamma_val = q_gamma.load[width=vec]((idx,))
                else:
                    var position = Int(positions[token][0])
                    var chunk_start = position - token_in_seq
                    # Distinct operands never share a TileTensor type, so no
                    # select.
                    if in_head and is_k:
                        value = _short_conv_ring_step[width, accum_dtype, vec](
                            qkvr,
                            k_weight,
                            k_conv_ring,
                            token,
                            col,
                            channel,
                            slot,
                            position,
                            chunk_start,
                        )
                        gamma_val = k_gamma.load[width=vec]((idx,))
                    elif in_head:
                        value = _short_conv_ring_step[width, accum_dtype, vec](
                            qkvr,
                            v_weight,
                            v_conv_ring,
                            token,
                            col,
                            channel,
                            slot,
                            position,
                            chunk_start,
                        )

                var out_val: SIMD[dtype, vec]
                if is_q or is_k:
                    out_val = _rms_norm_warp_tiling_subkernel[
                        warps_per_block, multiply_before_cast
                    ](
                        row,
                        idx,
                        value,
                        gamma_val,
                        epsilon,
                        Scalar[accum_dtype](0),
                        head_dim,
                    )
                else:
                    out_val = value.cast[dtype]()

                # Every thread takes the next iteration's norm reduction.
                if not in_head:
                    continue
                if is_q:
                    comptime if apply_log_scaling:
                        # Rounds to dtype before scaling, as the unfused graph
                        # did.
                        var factor = log_scaling.load[width=1]((token,))
                        out_val = (out_val.cast[DType.float32]() * factor).cast[
                            dtype
                        ]()
                    q_output.store((token, head_idx, idx), out_val)
                else:
                    var cache = k_cache if is_k else v_cache
                    cache.store(
                        bs=batch_idx,
                        head_idx=head_idx,
                        tok_idx=token_in_seq + cache.cache_length(batch_idx),
                        head_dim_idx=idx,
                        val=out_val.cast[cache_t.dtype](),
                    )

            comptime if checkpoint:
                # After the row's stores, so no block waits on the check;
                # before the commit, since a checkpoint reads the entries it
                # replaces.
                if is_k and head_idx == 0 and idx == 0 and tok_in_seq == 0:
                    check_checkpoint_row(
                        "fused_qk_rms_norm_short_conv",
                        ckpt_tokens,
                        Int(ckpt_slots),
                        input_row_offsets.unsafe_ptr(),
                        Int(batch_dev),
                        Int(total_seq_len_dev),
                        batch_idx,
                    )
                # A row of one token has no `t` with `0 < t < 1`.
                if (
                    not is_q
                    and in_head
                    and tok_in_seq == 0
                    and end - token_idx > 1
                ):
                    var chunk_start = Int(positions[token_idx][0])
                    if is_k:
                        _write_sequence_checkpoints[vec](
                            qkvr,
                            k_conv_ring,
                            ckpt_tokens,
                            k_ckpt_rows,
                            Int(ckpt_slots),
                            batch_idx,
                            slot,
                            token_idx,
                            end,
                            chunk_start,
                            col,
                            channel,
                        )
                    else:
                        _write_sequence_checkpoints[vec](
                            qkvr,
                            v_conv_ring,
                            ckpt_tokens,
                            v_ckpt_rows,
                            Int(ckpt_slots),
                            batch_idx,
                            slot,
                            token_idx,
                            end,
                            chunk_start,
                            col,
                            channel,
                        )
            comptime if commit:
                if not is_q and in_head and tok_in_seq == 0:
                    if is_k:
                        _commit_sequence_tail[vec](
                            qkvr,
                            k_conv_ring,
                            positions,
                            slot,
                            token_idx,
                            end,
                            col,
                            channel,
                        )
                    else:
                        _commit_sequence_tail[vec](
                            qkvr,
                            v_conv_ring,
                            positions,
                            slot,
                            token_idx,
                            end,
                            col,
                            channel,
                        )

    context.enqueue_closure(
        kernel,
        grid_dim=Int(q_rows + 2 * kv_rows),
        block_dim=warps_per_block * WARP_SIZE,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )


def fused_qk_rms_norm_short_conv_ragged_paged[
    dtype: DType,
    ring_dtype: DType,
    params: KVCacheStaticParams,
    page_size: Int,
    cache_dtype: DType,
    //,
    multiply_before_cast: Bool,
    apply_log_scaling: Bool,
    commit: Bool,
    checkpoint: Bool = False,
](
    qkvr: TileTensor[mut=False, dtype, ...],
    kv_collection: PagedKVCacheCollection[
        cache_dtype,
        params,
        page_size,
        ...,
    ],
    q_gamma: TileTensor[mut=False, dtype, ...],
    k_gamma: TileTensor[mut=False, dtype, ...],
    k_weight: TileTensor[mut=False, dtype, ...],
    v_weight: TileTensor[mut=False, dtype, ...],
    k_conv_ring: TileTensor[mut=True, ring_dtype, ...],
    v_conv_ring: TileTensor[mut=True, ring_dtype, ...],
    epsilon: Float32,
    layer_idx: UInt32,
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    positions: TileTensor[mut=False, .uint32, ...],
    k_conv_rows: TileTensor[mut=False, .uint32, ...],
    v_conv_rows: TileTensor[mut=False, .uint32, ...],
    k_layer_row: UInt32,
    v_layer_row: UInt32,
    log_scaling: TileTensor[mut=False, .float32, ...],
    q_output: TileTensor[mut=True, dtype, ...],
    context: DeviceContext,
    k_checkpoints: ConvRingCheckpoints = ConvRingCheckpoints.none(),
    v_checkpoints: ConvRingCheckpoints = ConvRingCheckpoints.none(),
) raises:
    """A short-conv attention block's prologue in one GPU launch.

    Reads Q, K and V by column offset from `qkvr` `[total_seq_len, q_dim +
    k_dim + v_dim + ...]`. Q: per-head RMSNorm into `q_output`. K, V:
    depthwise causal conv with residual, taps before the chunk from the conv
    rings; K is then RMSNormed; both are stored into the paged cache for
    `layer_idx`. With `apply_log_scaling`, each token's Q is then scaled by
    `log_scaling[token]`. `k_conv_rows` and `v_conv_rows` are `[num_layers,
    batch]` slot tables indexed at `k_layer_row` and `v_layer_row`.

    Exact for any chunk length. With `commit`, the K and V inputs of each
    sequence's last `R` tokens are also written into the rings; without it
    the rings are only read. With `checkpoint`, the K and V rings also take
    the in-forward checkpoints `k_checkpoints` and `v_checkpoints` ask for,
    one request table with a slot table each, as `short_conv_ring` writes
    them; without it they are unread.
    """
    comptime assert (
        context.target.is_gpu()
    ), "fused_qk_rms_norm_short_conv_ragged_paged is GPU-only"
    comptime assert qkvr.flat_rank == 2, "qkvr must be rank 2"
    comptime assert q_output.flat_rank == 3, "q_output must be rank 3"
    comptime head_dim = params.head_size
    comptime assert (
        q_gamma.static_shape[0] == head_dim
        and k_gamma.static_shape[0] == head_dim
    ), "fused short-conv prologue requires full per-head normalization"
    comptime width = k_weight.static_shape[1]
    comptime assert width != -1, "Need static shape for k_weight"
    comptime assert (
        v_weight.static_shape[1] == width
    ), "k_weight and v_weight must have the same conv width"

    if qkvr.dim[0]() == 0:
        comptime if checkpoint:
            enqueue_checkpoints_none["fused_qk_rms_norm_short_conv"](
                k_checkpoints, Int(input_row_offsets.dim[0]()) - 1, context
            )
        return

    # FIXME: K/V are disjoint planes of one allocation, but origin tracking
    # cannot express that fact.
    var k_cache = kv_collection.get_key_cache(
        Int(layer_idx)
    ).unsafe_origin_cast()
    var v_cache = kv_collection.get_value_cache(
        Int(layer_idx)
    ).unsafe_origin_cast()

    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        String(
            t"fused_qk_rms_norm_short_conv_ragged_paged.kv_nhead_{params.num_heads}.hdim_{head_dim}"
        ),
        task_id=get_safe_task_id(context),
    ):
        _launch_fused_qk_rms_norm_short_conv[
            head_dim=head_dim,
            width=width,
            multiply_before_cast=multiply_before_cast,
            apply_log_scaling=apply_log_scaling,
            commit=commit,
            checkpoint=checkpoint,
        ](
            qkvr,
            k_cache,
            v_cache,
            q_gamma,
            k_gamma,
            k_weight,
            v_weight,
            k_conv_ring,
            v_conv_ring,
            epsilon,
            input_row_offsets,
            positions,
            k_conv_rows,
            v_conv_rows,
            k_layer_row,
            v_layer_row,
            log_scaling,
            q_output,
            context,
            k_checkpoints,
            v_checkpoints,
        )
