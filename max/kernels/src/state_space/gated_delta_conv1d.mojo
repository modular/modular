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
"""Causal depthwise conv1d for the Gated DeltaNet two-pass prefill.

This is Pass 1 of the two-pass gated delta rule prefill path.  It computes
the causal 1-D convolution over a ragged (variable-length) batch of sequences
and updates the per-sequence sliding-window conv state.

Unlike the existing causal_conv1d_varlen_fwd (which uses [dim, total_seqlen]
layout for Mamba compatibility), this kernel uses [total_seqlen, conv_dim]
layout to match the gated_deltanet.py convention where all per-token tensors
are seqlen-first.

Tensor shapes
-------------
Inputs:
  qkv_input_ragged   : [total_seq_len, conv_dim]              float32
      Flat projected QKV input, all sequences concatenated.
  conv_weight        : [conv_dim, kernel_size]                float32
      Depthwise conv weights (one weight per channel per time offset).
  conv_state         : [max_slots, conv_dim, kernel_size-1]
      Mutable sliding-window conv state pool.  The kernel reads/writes
      slot `slot_idx[batch_item]` in place; all other slots are
      untouched.  Slots within a single pool entry are ordered
      oldest-to-newest: window slot 0 is the token at position -(K-1)
      relative to the current sequence start.  Pool dtype is independent
      of the working dtype.
  slot_idx           : [batch_size]                           uint32
      Pool slot index for each batch item.
  input_row_offsets  : [batch_size + 1]                       uint32
      Exclusive prefix sums of sequence lengths.  Sequence b spans
      token indices [input_row_offsets[b], input_row_offsets[b+1]).

Outputs:
  conv_output_ragged : [total_seq_len, conv_dim]              float32
      Causal conv output in the same ragged layout as the input.
  qkv_window         : [batch_size * window_row_len, conv_dim] float32
      Under CAPTURE_INPUT, a copy of every row of at most window_row_len
      tokens, row b at window row b * window_row_len; untouched otherwise.
  (conv_state is mutated in place; there is no separate state-out
   tensor.  Window slot j ends up holding the raw input at position
   seq_len - (kernel_size-1) + j within the sequence, carrying forward
   from the old window when seq_len is shorter.  Under
   WRITE_STATE = False the window is left alone and the only result is
   the conv output, except that under CAPTURE_INPUT a row longer than
   window_row_len writes the window ending at its last real token, before
   its num_draft_tokens drafts.)

Thread mapping (GPU)
--------------------
  Grid  : (ceildiv(total_seq_len, tokens_per_block),
          ceildiv(conv_dim, CONV1D_BLOCK_DIM))
  Block : (CONV1D_BLOCK_DIM,)
  One thread per (token tile, conv_channel).  The conv is parallel over
  tokens, so long prefill rows spread across the whole GPU.
"""

from std.bit import count_leading_zeros, next_power_of_two
from std.os import abort
from std.sys.info import is_nvidia_gpu

import max.gpu.primitives.warp as warp
from max.gpu import (
    WARP_SIZE,
    block_idx,
    grid_dim,
    lane_id,
    thread_idx,
)
from algorithm.bisect import bisect_right
from layout import Coord, TensorEngine, TensorLayout, TileTensor, row_major
from nn.activations import silu
from state_space.gated_delta import (
    _I32Ptr,
    _U32Ptr,
    _checkpoint_tokens_ok,
    pdl_enter,
    pdl_exit,
)


# Upper bound on the runtime `tokens_per_block`; the host shrinks it to the
# average row length so short rows do not serialize on one thread.
comptime CONV1D_TOKENS_PER_BLOCK: Int = 8

# ===----------------------------------------------------------------------=== #
# GPU Kernel
# ===----------------------------------------------------------------------=== #


@always_inline
def _activate[apply_silu: Bool](conv_sum: Float32) -> Float32:
    comptime if apply_silu:
        return silu(conv_sum)
    else:
        return conv_sum


@always_inline
def _row_of_token[
    LT: TensorLayout, Engine: TensorEngine
](
    input_row_offsets: TileTensor[
        .uint32, LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    batch_size: Int,
    flat_token_idx: Int,
) -> Int:
    """Returns the rightmost row `b` with `input_row_offsets[b] <=
    flat_token_idx`, which skips zero-length rows.

    Every lane of the warp must pass the same token: the lookup is one ballot
    over the warp.
    """
    if batch_size == 1:
        return 0
    # The 32-bit ballot does not lower on 64-lane AMD wavefronts.
    comptime if is_nvidia_gpu():
        comptime assert WARP_SIZE == 32, "ballot is 32 bits wide"
        if batch_size <= WARP_SIZE:
            # One parallel load instead of a dependent-load chain.
            var lane = lane_id()
            var found = False
            if lane < batch_size:
                found = (
                    Int(input_row_offsets.load[width=1]((lane,)))
                    <= flat_token_idx
                )
            var ballot = warp.vote[.uint32](found)
            return max(0, WARP_SIZE - 1 - Int(count_leading_zeros(ballot)))
    return max(
        bisect_right(
            batch_size,
            flat_token_idx,
            lambda i {input_row_offsets}: Int(
                input_row_offsets.load[width=1]((i,))
            ),
        )
        - 1,
        0,
    )


@always_inline
def _checkpoint_length[
    CAPTURE_INPUT: Bool
](length: Int, window_row_len: Int, num_draft_tokens: Int) -> Int:
    """The tokens of a row a checkpoint may land inside. In a verify's
    forward launch a row the window copy holds (a token and its drafts)
    takes none, and a longer row (a prompt chunk) ends in
    `num_draft_tokens` tokens no state keeps."""
    comptime if not CAPTURE_INPUT:
        return length
    return length - num_draft_tokens if length > window_row_len else 0


comptime CHECKPOINTS_NONE_THREADS = 32
"""Block size of `gated_delta_conv1d_checkpoints_none_gpu`."""


def gated_delta_conv1d_checkpoints_none_gpu(tokens: _I32Ptr, count: Int32):
    """Traps when any of the first `count` checkpoint tokens asks for a
    checkpoint: the launch for a batch of no tokens, which writes none."""
    var i = block_idx.x * CHECKPOINTS_NONE_THREADS + thread_idx.x
    while i < Int(count):
        if tokens.unsafe_load(i) != -1:
            print(
                "gated_delta_conv1d_fwd: checkpoint entry ",
                i,
                " asks for t = ",
                tokens.unsafe_load(i),
                " in a batch of no tokens",
                sep="",
            )
            abort()
        i += grid_dim.x * CHECKPOINTS_NONE_THREADS


@always_inline
def _gated_delta_conv1d_fwd_body[
    work_dtype: DType,  # for qkv_input_ragged / conv_weight / conv_output_ragged
    state_dtype: DType,  # for the conv_state pool (typically bf16)
    KERNEL_SIZE: Int,
    CONV1D_BLOCK_DIM: Int,
    WRITE_STATE: Bool,
    qkv_input_ragged_LT: TensorLayout,
    conv_weight_LT: TensorLayout,
    conv_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    conv_output_ragged_LT: TensorLayout,
    Engine: TensorEngine,
    CAPTURE_INPUT: Bool = False,
    qkv_window_LT: TensorLayout = conv_output_ragged_LT,
    APPLY_SILU: Bool = False,
    CHECKPOINT: Bool = False,
](
    batch_size: Int32,
    total_seq_len: Int32,
    conv_dim: Int32,
    tokens_per_block: Int32,
    window_row_len: Int32,
    num_draft_tokens: Int32,
    qkv_input_ragged: TileTensor[
        work_dtype, qkv_input_ragged_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_weight: TileTensor[
        work_dtype, conv_weight_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_state: TileTensor[
        state_dtype, conv_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_output_ragged: TileTensor[
        work_dtype,
        conv_output_ragged_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    qkv_window: TileTensor[
        work_dtype, qkv_window_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    checkpoint_slots: Int32,
    checkpoint_rows: Optional[_U32Ptr],
    checkpoint_tokens: Optional[_I32Ptr],
):
    """The body of `gated_delta_conv1d_fwd_gpu` and
    `gated_delta_conv1d_fwd_checkpoint_gpu`; the checkpoint operands are
    read only under `CHECKPOINT`."""
    pdl_enter()

    comptime if CHECKPOINT:
        # The first column of blocks checks every row, the empty ones too,
        # since a requested checkpoint must never go unwritten silently.
        if block_idx.y == 0:
            var row = block_idx.x * CONV1D_BLOCK_DIM + thread_idx.x
            while row < Int(batch_size):
                var length = _checkpoint_length[CAPTURE_INPUT](
                    Int(input_row_offsets.load[width=1]((row + 1,)))
                    - Int(input_row_offsets.load[width=1]((row,))),
                    Int(window_row_len),
                    Int(num_draft_tokens),
                )
                if not _checkpoint_tokens_ok(
                    checkpoint_tokens.value(),
                    row,
                    Int(checkpoint_slots),
                    length,
                ):
                    # Every rejecting thread reports: `abort` prints only
                    # from the grid's first thread.
                    print(
                        "gated_delta_conv1d_fwd: row ",
                        row,
                        " of ",
                        length,
                        (
                            " tokens asks for a checkpoint outside it, or out"
                            " of order; first t = "
                        ),
                        checkpoint_tokens.value().unsafe_load(
                            row * Int(checkpoint_slots)
                        ),
                        sep="",
                    )
                    abort()
                row += grid_dim.x * CONV1D_BLOCK_DIM

    comptime KERNEL_SIZE_MINUS_ONE = KERNEL_SIZE - 1

    var _total_seq_len = Int(total_seq_len)
    var _batch_size = Int(batch_size)
    var _tokens_per_block = Int(tokens_per_block)
    var conv_channel_idx = block_idx.y * CONV1D_BLOCK_DIM + thread_idx.x

    # Out-of-range threads must stay converged for the warp-wide batch lookup,
    # so their reads are clamped and only their stores are suppressed.
    var active = conv_channel_idx < Int(conv_dim)
    var channel_read_idx = min(conv_channel_idx, Int(conv_dim) - 1)

    var weight_register = SIMD[work_dtype, KERNEL_SIZE](0)
    comptime for kernel_offset_k in range(KERNEL_SIZE):
        weight_register[kernel_offset_k] = conv_weight.load[width=1](
            (channel_read_idx, kernel_offset_k)
        )

    # The ragged input and output are addressed as row * stride + channel in
    # 32 bits, instead of resolving a full 64-bit coordinate per access, so
    # their linear offsets must stay below 2**32 (the host launcher checks
    # this). The state pool uses coordinate access, which is 64-bit.
    # TODO(bez): return to coordinate access for the ragged tensors once
    # TileTensor coordinate loads/stores stop costing extra registers here.
    var input_row_stride = UInt32(
        qkv_input_ragged.layout[
            linear_idx_type=qkv_input_ragged.linear_idx_type
        ](Coord(1, 0))
    )
    var input_channel_offset = UInt32(
        qkv_input_ragged.layout[
            linear_idx_type=qkv_input_ragged.linear_idx_type
        ](Coord(0, channel_read_idx))
    )
    var output_row_stride = UInt32(
        conv_output_ragged.layout[
            linear_idx_type=conv_output_ragged.linear_idx_type
        ](Coord(1, 0))
    )
    var output_channel_offset = UInt32(
        conv_output_ragged.layout[
            linear_idx_type=conv_output_ragged.linear_idx_type
        ](Coord(0, conv_channel_idx))
    )
    var window_row_stride = UInt32(
        qkv_window.layout[linear_idx_type=qkv_window.linear_idx_type](
            Coord(1, 0)
        )
    )
    var window_channel_offset = UInt32(
        qkv_window.layout[linear_idx_type=qkv_window.linear_idx_type](
            Coord(0, conv_channel_idx)
        )
    )
    var qkv_input_flat = qkv_input_ragged.reshape(
        row_major(
            Int(qkv_input_ragged.layout(qkv_input_ragged.layout.product() - 1))
            + 1
        )
    )
    var conv_output_flat = conv_output_ragged.reshape(
        row_major(
            Int(
                conv_output_ragged.layout(
                    conv_output_ragged.layout.product() - 1
                )
            )
            + 1
        )
    )
    var qkv_window_flat = qkv_window.reshape(
        row_major(Int(qkv_window.layout(qkv_window.layout.product() - 1)) + 1)
    )

    var first_flat_token_idx = block_idx.x * _tokens_per_block

    # Cached across the consecutive tokens this thread owns.
    var batch_item_idx = _row_of_token(
        input_row_offsets, _batch_size, first_flat_token_idx
    )
    var sequence_start_flat_idx = Int(
        input_row_offsets.load[width=1]((batch_item_idx,))
    )
    var sequence_end_flat_idx = Int(
        input_row_offsets.load[width=1]((batch_item_idx + 1,))
    )

    # A full tile inside one row, past the row's first KERNEL_SIZE - 1
    # tokens, reads only the ragged input, so it issues all of its loads
    # before its first store. In the per-token loop each token's loads wait
    # behind the previous token's store, which keeps one token's loads in
    # flight per thread.
    var whole_tile_in_row = (
        _tokens_per_block == CONV1D_TOKENS_PER_BLOCK
        and first_flat_token_idx - sequence_start_flat_idx
        >= KERNEL_SIZE_MINUS_ONE
        and first_flat_token_idx + CONV1D_TOKENS_PER_BLOCK
        <= sequence_end_flat_idx
    )
    comptime if CAPTURE_INPUT:
        # Rows of at most window_row_len tokens also copy their input.
        whole_tile_in_row = whole_tile_in_row and (
            sequence_end_flat_idx - sequence_start_flat_idx
            > Int(window_row_len)
        )
    var per_token_end_flat_idx = min(
        first_flat_token_idx + _tokens_per_block, _total_seq_len
    )
    if whole_tile_in_row:
        comptime TILE_TAPS = CONV1D_TOKENS_PER_BLOCK + KERNEL_SIZE_MINUS_ONE
        var taps = SIMD[DType.float32, Int(next_power_of_two(TILE_TAPS))](0)
        comptime for tap in range(TILE_TAPS):
            taps[tap] = Float32(
                rebind[Scalar[work_dtype]](
                    qkv_input_flat.load(
                        Coord(
                            UInt32(
                                first_flat_token_idx
                                - KERNEL_SIZE_MINUS_ONE
                                + tap
                            )
                            * input_row_stride
                            + input_channel_offset
                        )
                    )
                )
            )
        comptime for token in range(CONV1D_TOKENS_PER_BLOCK):
            var conv_sum = Float32(0.0)
            comptime for kernel_offset_k in range(KERNEL_SIZE):
                conv_sum += taps[token + kernel_offset_k] * Float32(
                    weight_register[kernel_offset_k]
                )
            if active:
                conv_output_flat.store(
                    (
                        UInt32(first_flat_token_idx + token) * output_row_stride
                        + output_channel_offset,
                    ),
                    Scalar[work_dtype](_activate[APPLY_SILU](conv_sum)),
                )
        per_token_end_flat_idx = first_flat_token_idx

    for flat_token_idx in range(first_flat_token_idx, per_token_end_flat_idx):
        if flat_token_idx >= sequence_end_flat_idx:
            batch_item_idx = _row_of_token(
                input_row_offsets, _batch_size, flat_token_idx
            )
            sequence_start_flat_idx = Int(
                input_row_offsets.load[width=1]((batch_item_idx,))
            )
            sequence_end_flat_idx = Int(
                input_row_offsets.load[width=1]((batch_item_idx + 1,))
            )

        var sequence_length = sequence_end_flat_idx - sequence_start_flat_idx
        var token_position_in_sequence = (
            flat_token_idx - sequence_start_flat_idx
        )

        comptime if CAPTURE_INPUT:
            if active and sequence_length <= Int(window_row_len):
                qkv_window_flat.store(
                    (
                        UInt32(
                            batch_item_idx * Int(window_row_len)
                            + token_position_in_sequence
                        )
                        * window_row_stride
                        + window_channel_offset,
                    ),
                    rebind[Scalar[work_dtype]](
                        qkv_input_flat.load(
                            (
                                UInt32(flat_token_idx) * input_row_stride
                                + input_channel_offset,
                            )
                        )
                    ),
                )

        if token_position_in_sequence >= KERNEL_SIZE_MINUS_ONE:
            # All K taps come from the ragged input; conv_state is untouched.
            var conv_sum = Float32(0.0)
            comptime for kernel_offset_k in range(KERNEL_SIZE):
                var lookback_position = token_position_in_sequence - (
                    KERNEL_SIZE_MINUS_ONE - kernel_offset_k
                )
                var tap_offset = (
                    UInt32(sequence_start_flat_idx + lookback_position)
                    * input_row_stride
                    + input_channel_offset
                )
                conv_sum += Float32(
                    rebind[Scalar[work_dtype]](
                        qkv_input_flat.load(Coord(tap_offset))
                    )
                ) * Float32(weight_register[kernel_offset_k])

            if active:
                conv_output_flat.store(
                    (
                        UInt32(flat_token_idx) * output_row_stride
                        + output_channel_offset,
                    ),
                    Scalar[work_dtype](_activate[APPLY_SILU](conv_sum)),
                )
            continue

        if token_position_in_sequence >= 1:
            # The head thread already computed this output.
            continue

        var slot = Int(slot_idx.load[width=1]((batch_item_idx,)))
        debug_assert(
            0 <= slot < Int(conv_state.dim[0]()), "conv state slot out of range"
        )

        for head_position in range(min(KERNEL_SIZE_MINUS_ONE, sequence_length)):
            var conv_sum = Float32(0.0)

            comptime for kernel_offset_k in range(KERNEL_SIZE):
                var lookback_position = head_position - (
                    KERNEL_SIZE_MINUS_ONE - kernel_offset_k
                )

                # Cast on read so the work-dtype qkv input and the state-dtype
                # pool produce the same Float32 conv_sum accumulator.
                var input_value: Float32 = 0

                if lookback_position >= 0:
                    input_value = Float32(
                        rebind[Scalar[work_dtype]](
                            qkv_input_flat.load(
                                (
                                    UInt32(
                                        sequence_start_flat_idx
                                        + lookback_position
                                    )
                                    * input_row_stride
                                    + input_channel_offset,
                                )
                            )
                        )
                    )
                else:
                    # Window index 0 is the oldest entry.
                    var window_idx = KERNEL_SIZE_MINUS_ONE + lookback_position
                    if window_idx >= 0:
                        input_value = Float32(
                            conv_state.load[width=1](
                                (slot, channel_read_idx, window_idx)
                            )
                        )

                conv_sum += input_value * Float32(
                    weight_register[kernel_offset_k]
                )

            if active:
                conv_output_flat.store(
                    (
                        UInt32(sequence_start_flat_idx + head_position)
                        * output_row_stride
                        + output_channel_offset,
                    ),
                    Scalar[work_dtype](_activate[APPLY_SILU](conv_sum)),
                )

        comptime if CHECKPOINT:
            # Each window the row would leave had it ended at a checkpoint
            # token: written before the row's own window, whose old entries
            # it may read.
            var slots = Int(checkpoint_slots)
            for checkpoint_c in range(slots):
                var checkpoint_end = Int(
                    checkpoint_tokens.value().unsafe_load(
                        batch_item_idx * slots + checkpoint_c
                    )
                )
                # The check above traps on any other token; this keeps such
                # a token from addressing memory before the trap lands.
                if checkpoint_end <= 0 or checkpoint_end >= _checkpoint_length[
                    CAPTURE_INPUT
                ](
                    sequence_length,
                    Int(window_row_len),
                    Int(num_draft_tokens),
                ):
                    continue
                var checkpoint_row = Int(
                    checkpoint_rows.value().unsafe_load(
                        batch_item_idx * slots + checkpoint_c
                    )
                )
                comptime for state_slot_j in range(KERNEL_SIZE_MINUS_ONE):
                    var source_position_in_sequence = (
                        checkpoint_end - KERNEL_SIZE_MINUS_ONE + state_slot_j
                    )
                    var state_value: Scalar[state_dtype] = 0
                    if source_position_in_sequence >= 0:
                        state_value = Scalar[state_dtype](
                            rebind[Scalar[work_dtype]](
                                qkv_input_flat.load(
                                    (
                                        UInt32(
                                            sequence_start_flat_idx
                                            + source_position_in_sequence
                                        )
                                        * input_row_stride
                                        + input_channel_offset,
                                    )
                                )
                            )
                        )
                    else:
                        var old_window_idx = (
                            KERNEL_SIZE_MINUS_ONE + source_position_in_sequence
                        )
                        if old_window_idx >= 0:
                            state_value = conv_state.load[width=1](
                                (slot, channel_read_idx, old_window_idx)
                            )
                    if active:
                        conv_state.store(
                            (checkpoint_row, conv_channel_idx, state_slot_j),
                            state_value,
                        )

        var writes_state = WRITE_STATE
        var state_end = sequence_length
        comptime if CAPTURE_INPUT:
            if sequence_length > Int(window_row_len):
                writes_state = True
                state_end = sequence_length - Int(num_draft_tokens)

        # Safe in place: every old-window read precedes the write to its slot.
        # Never return here; this thread may own more tokens in its tile.
        if writes_state:
            comptime for state_slot_j in range(KERNEL_SIZE_MINUS_ONE):
                var source_position_in_sequence = (
                    state_end - KERNEL_SIZE_MINUS_ONE + state_slot_j
                )

                var state_value: Scalar[state_dtype] = 0
                if source_position_in_sequence >= 0:
                    state_value = Scalar[state_dtype](
                        rebind[Scalar[work_dtype]](
                            qkv_input_flat.load(
                                (
                                    UInt32(
                                        sequence_start_flat_idx
                                        + source_position_in_sequence
                                    )
                                    * input_row_stride
                                    + input_channel_offset,
                                )
                            )
                        )
                    )
                else:
                    var old_window_idx = (
                        KERNEL_SIZE_MINUS_ONE + source_position_in_sequence
                    )
                    if old_window_idx >= 0:
                        state_value = conv_state.load[width=1](
                            (slot, channel_read_idx, old_window_idx)
                        )

                if active:
                    conv_state.store(
                        (slot, conv_channel_idx, state_slot_j), state_value
                    )

    pdl_exit()


def gated_delta_conv1d_fwd_gpu[
    work_dtype: DType,  # for qkv_input_ragged / conv_weight / conv_output_ragged
    state_dtype: DType,  # for the conv_state pool (typically bf16)
    KERNEL_SIZE: Int,
    CONV1D_BLOCK_DIM: Int,
    WRITE_STATE: Bool,
    qkv_input_ragged_LT: TensorLayout,
    conv_weight_LT: TensorLayout,
    conv_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    conv_output_ragged_LT: TensorLayout,
    Engine: TensorEngine,
    CAPTURE_INPUT: Bool = False,
    qkv_window_LT: TensorLayout = conv_output_ragged_LT,
    APPLY_SILU: Bool = False,
](
    batch_size: Int32,
    total_seq_len: Int32,
    conv_dim: Int32,
    tokens_per_block: Int32,
    window_row_len: Int32,
    num_draft_tokens: Int32,
    qkv_input_ragged: TileTensor[
        work_dtype, qkv_input_ragged_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_weight: TileTensor[
        work_dtype, conv_weight_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_state: TileTensor[
        state_dtype, conv_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_output_ragged: TileTensor[
        work_dtype,
        conv_output_ragged_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    qkv_window: TileTensor[
        work_dtype, qkv_window_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """Slot-indexed causal depthwise conv1d over a ragged batch.

    The thread owning a sequence's first token computes the outputs that
    see the old conv window and then rewrites the window; later tokens read
    only the ragged input. With `WRITE_STATE` False the window is left
    unchanged.

    With `CAPTURE_INPUT` (a verify's forward launch) every thread of a row
    of at most `window_row_len` tokens also copies the input it owns to that
    row's slot of `qkv_window`, for the rollback to replay. A longer row is
    not copied: its head thread writes the window ending at the row's last
    real token, before the `num_draft_tokens` drafts every verify row ends
    with, so the rollback replays none of it. Both arguments are read only
    under `CAPTURE_INPUT`.

    With `APPLY_SILU` every output is `silu(conv_sum)`, the graph's SiLU on
    the fp32 sum, before the store rounds it to `work_dtype`.

    Every thread waits for the preceding grid before it reads any operand,
    since each of them (the input, the weight, the offsets) can be that
    grid's output. The launch must carry `pdl_launch_attributes`; the grid
    releases its dependent after the last store.
    """
    _gated_delta_conv1d_fwd_body[
        work_dtype,
        state_dtype,
        KERNEL_SIZE,
        CONV1D_BLOCK_DIM,
        WRITE_STATE,
        qkv_input_ragged_LT,
        conv_weight_LT,
        conv_state_LT,
        slot_idx_LT,
        input_row_offsets_LT,
        conv_output_ragged_LT,
        Engine,
        CAPTURE_INPUT,
        qkv_window_LT,
        APPLY_SILU,
        CHECKPOINT=False,
    ](
        batch_size,
        total_seq_len,
        conv_dim,
        tokens_per_block,
        window_row_len,
        num_draft_tokens,
        qkv_input_ragged,
        conv_weight,
        conv_state,
        slot_idx,
        input_row_offsets,
        conv_output_ragged,
        qkv_window,
        0,
        None,
        None,
    )


def gated_delta_conv1d_fwd_checkpoint_gpu[
    work_dtype: DType,  # for qkv_input_ragged / conv_weight / conv_output_ragged
    state_dtype: DType,  # for the conv_state pool (typically bf16)
    KERNEL_SIZE: Int,
    CONV1D_BLOCK_DIM: Int,
    WRITE_STATE: Bool,
    qkv_input_ragged_LT: TensorLayout,
    conv_weight_LT: TensorLayout,
    conv_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    conv_output_ragged_LT: TensorLayout,
    Engine: TensorEngine,
    CAPTURE_INPUT: Bool = False,
    qkv_window_LT: TensorLayout = conv_output_ragged_LT,
    APPLY_SILU: Bool = False,
](
    batch_size: Int32,
    total_seq_len: Int32,
    conv_dim: Int32,
    tokens_per_block: Int32,
    window_row_len: Int32,
    num_draft_tokens: Int32,
    qkv_input_ragged: TileTensor[
        work_dtype, qkv_input_ragged_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_weight: TileTensor[
        work_dtype, conv_weight_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_state: TileTensor[
        state_dtype, conv_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    conv_output_ragged: TileTensor[
        work_dtype,
        conv_output_ragged_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    qkv_window: TileTensor[
        work_dtype, qkv_window_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    checkpoint_slots: Int32,
    checkpoint_rows: _U32Ptr,
    checkpoint_tokens: _I32Ptr,
):
    """`gated_delta_conv1d_fwd_gpu` that also writes checkpoint windows.

    For each of row b's `checkpoint_slots` slots c with `t =
    checkpoint_tokens[b, c]` not -1, pool slot `checkpoint_rows[b, c]` gets
    the window the row would leave had it ended at token `t`: the
    `KERNEL_SIZE - 1` inputs before it, oldest first, carrying the old
    window forward when `t < KERNEL_SIZE - 1`. Used slots come first, in
    ascending `t`, each `0 < t < len_b`; the kernel traps otherwise. The
    row's own window and the outputs are those of
    `gated_delta_conv1d_fwd_gpu`. A checkpoint slot must be no row's
    `slot_idx` slot, nor another checkpoint's slot. Both operands are
    `[batch_size, checkpoint_slots]`, dense.
    """
    _gated_delta_conv1d_fwd_body[
        work_dtype,
        state_dtype,
        KERNEL_SIZE,
        CONV1D_BLOCK_DIM,
        WRITE_STATE,
        qkv_input_ragged_LT,
        conv_weight_LT,
        conv_state_LT,
        slot_idx_LT,
        input_row_offsets_LT,
        conv_output_ragged_LT,
        Engine,
        CAPTURE_INPUT,
        qkv_window_LT,
        APPLY_SILU,
        CHECKPOINT=True,
    ](
        batch_size,
        total_seq_len,
        conv_dim,
        tokens_per_block,
        window_row_len,
        num_draft_tokens,
        qkv_input_ragged,
        conv_weight,
        conv_state,
        slot_idx,
        input_row_offsets,
        conv_output_ragged,
        qkv_window,
        checkpoint_slots,
        checkpoint_rows,
        checkpoint_tokens,
    )
