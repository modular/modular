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

from std.math import ceildiv, exp

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import (
    Coord,
    TensorEngine,
    TensorLayout,
    TileTensor,
    row_major,
)
from layout.layout import Layout
from nn.activations import silu
from std.random import rand
from state_space.gated_delta_conv1d import (
    CONV1D_TOKENS_PER_BLOCK,
    gated_delta_conv1d_fwd_checkpoint_gpu,
    gated_delta_conv1d_fwd_gpu,
)
from std.testing import TestSuite, assert_almost_equal, assert_equal
from std.utils.index import Index, IndexList


def gated_delta_conv1d_sequential_reference[
    work_dtype: DType,  # for qkv_input_ragged / conv_weight / conv_output_ragged
    state_dtype: DType,  # for the conv_state pool (typically bf16)
    KERNEL_SIZE: Int,
    CONV1D_BLOCK_DIM: Int,
    qkv_input_ragged_LT: TensorLayout,
    conv_weight_LT: TensorLayout,
    conv_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    conv_output_ragged_LT: TensorLayout,
    Engine: TensorEngine,
](
    batch_size: Int32,
    total_seq_len: Int32,
    conv_dim: Int32,
    qkv_input_ragged: TileTensor[
        work_dtype, qkv_input_ragged_LT, MutUntrackedOrigin, Engine=Engine
    ],
    conv_weight: TileTensor[
        work_dtype, conv_weight_LT, MutUntrackedOrigin, Engine=Engine
    ],
    conv_state: TileTensor[
        state_dtype, conv_state_LT, MutUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, MutUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, MutUntrackedOrigin, Engine=Engine
    ],
    conv_output_ragged: TileTensor[
        work_dtype, conv_output_ragged_LT, MutUntrackedOrigin, Engine=Engine
    ],
    # Strides for [total_seq_len, conv_dim] tensors
    qkv_input_seqlen_stride: UInt32,  # stride along total_seq_len axis
    qkv_input_channel_stride: UInt32,  # stride along conv_dim axis (usually 1)
    conv_weight_channel_stride: UInt32,  # stride along conv_dim axis
    conv_weight_offset_stride: UInt32,  # stride along kernel_size axis
    # Output strides (match input strides for conv_output_ragged)
    conv_output_seqlen_stride: UInt32,
    conv_output_channel_stride: UInt32,
):
    """Retired sequential kernel, kept as the FMA-tolerance reference."""
    var batch_item_idx = block_idx.x
    var conv_channel_idx = block_idx.y * CONV1D_BLOCK_DIM + thread_idx.x

    if batch_item_idx >= Int(batch_size) or conv_channel_idx >= Int(conv_dim):
        return

    var slot = Int(rebind[UInt32](slot_idx.load((batch_item_idx,))))
    var sequence_start_flat_idx = Int(
        rebind[UInt32](input_row_offsets.load((batch_item_idx,)))
    )
    var sequence_end_flat_idx = Int(
        rebind[UInt32](input_row_offsets.load((batch_item_idx + 1,)))
    )
    var sequence_length = sequence_end_flat_idx - sequence_start_flat_idx

    var qkv_input_view = qkv_input_ragged.reshape(
        Layout(
            Coord(Int(total_seq_len), Int(conv_dim)),
            Coord(Int(qkv_input_seqlen_stride), Int(qkv_input_channel_stride)),
        )
    )
    var conv_weight_view = conv_weight.reshape(
        Layout(
            Coord(Int(conv_dim), KERNEL_SIZE),
            Coord(
                Int(conv_weight_channel_stride), Int(conv_weight_offset_stride)
            ),
        )
    )
    var conv_output_view = conv_output_ragged.reshape(
        Layout(
            Coord(Int(total_seq_len), Int(conv_dim)),
            Coord(
                Int(conv_output_seqlen_stride), Int(conv_output_channel_stride)
            ),
        )
    )

    var weight_register = SIMD[work_dtype, KERNEL_SIZE](0)
    comptime for kernel_offset_k in range(KERNEL_SIZE):
        weight_register[kernel_offset_k] = rebind[Scalar[work_dtype]](
            conv_weight_view.load((conv_channel_idx, kernel_offset_k))
        )

    comptime KERNEL_SIZE_MINUS_ONE = KERNEL_SIZE - 1

    for token_position_in_sequence in range(sequence_length):
        var flat_token_idx = (
            sequence_start_flat_idx + token_position_in_sequence
        )
        var conv_sum = Float32(0.0)

        comptime for kernel_offset_k in range(KERNEL_SIZE):
            var lookback_position = token_position_in_sequence - (
                KERNEL_SIZE_MINUS_ONE - kernel_offset_k
            )

            var input_value: Float32 = 0

            if lookback_position >= 0:
                input_value = Float32(
                    rebind[Scalar[work_dtype]](
                        qkv_input_view.load(
                            (
                                sequence_start_flat_idx + lookback_position,
                                conv_channel_idx,
                            )
                        )
                    )
                )
            else:
                var window_idx = KERNEL_SIZE_MINUS_ONE + lookback_position
                if window_idx >= 0:
                    input_value = Float32(
                        conv_state.load((slot, conv_channel_idx, window_idx))[0]
                    )

            conv_sum += input_value * Float32(weight_register[kernel_offset_k])

        conv_output_view.store(
            (flat_token_idx, conv_channel_idx),
            Scalar[work_dtype](conv_sum),
        )

    comptime for state_slot_j in range(KERNEL_SIZE_MINUS_ONE):
        var source_position_in_sequence = (
            sequence_length - KERNEL_SIZE_MINUS_ONE + state_slot_j
        )

        var state_value: Scalar[state_dtype] = 0
        if source_position_in_sequence >= 0:
            state_value = Scalar[state_dtype](
                rebind[Scalar[work_dtype]](
                    qkv_input_view.load(
                        (
                            sequence_start_flat_idx
                            + source_position_in_sequence,
                            conv_channel_idx,
                        )
                    )
                )
            )
        else:
            var old_window_idx = (
                KERNEL_SIZE_MINUS_ONE + source_position_in_sequence
            )
            if old_window_idx >= 0:
                state_value = conv_state.load(
                    (slot, conv_channel_idx, old_window_idx)
                )[0]

        conv_state.store((slot, conv_channel_idx, state_slot_j), state_value)


def run_slot_indexed_gpu[
    work_dtype: DType,
    state_dtype: DType,
    KERNEL_SIZE: Int,
    WRITE_STATE: Bool = True,
](
    batch_size: Int,
    total_seq_len: Int,
    conv_dim: Int,
    max_slots: Int,
    seq_lengths: IndexList,
    slot_assignments: IndexList,  # [batch_size] slot indices into the pool
    ctx: DeviceContext,
    tokens_per_block: Int = CONV1D_TOKENS_PER_BLOCK,
    rtol: Float64 = 0.01,
    # Host reference is too slow at production sizes; the sequential-kernel
    # comparison (matches within FMA contraction tolerance) still runs.
    cpu_reference: Bool = True,
) raises:
    """Run the slot-indexed conv1d kernel and check it against a CPU reference.

    Differences from the old gather/scatter path that this exercises:
      - The conv-state pool has shape [max_slots, conv_dim, K-1] and the
        kernel reads/writes slot ``slot_assignments[b]`` for batch item b,
        so slots not referenced by ``slot_assignments`` must remain
        untouched.
      - In-place mutation: there is no conv_state_out tensor.

    With ``WRITE_STATE = False`` the reference pool is left unchanged, so
    the pool comparison checks the kernel wrote nothing.
    """
    comptime CONV1D_BLOCK_DIM = 128

    var state_len = KERNEL_SIZE - 1

    # ── Host tensors ────────────────────────────────────────────────────────
    # qkv_input_ragged: [total_seq_len, conv_dim]
    var qkv_input_heap = ctx.enqueue_create_host_buffer[work_dtype](
        total_seq_len * conv_dim
    )

    # conv_weight: [conv_dim, KERNEL_SIZE]
    var conv_weight_heap = ctx.enqueue_create_host_buffer[work_dtype](
        conv_dim * KERNEL_SIZE
    )

    # Pool: [max_slots, conv_dim, K-1]. Filled with a recognisable pattern so
    # that any unintended write to the wrong slot is caught by the equality
    # check at the end.
    var pool_size = max_slots * conv_dim * state_len
    var conv_state_initial_h_heap = ctx.enqueue_create_host_buffer[state_dtype](
        pool_size
    )
    rand[state_dtype](conv_state_initial_h_heap.unsafe_ptr(), pool_size)

    # Slot assignments device buffer.
    var slot_idx_heap = ctx.enqueue_create_host_buffer[.uint32](batch_size)
    for b in range(batch_size):
        slot_idx_heap[b] = UInt32(slot_assignments[b])

    # input_row_offsets: [batch_size + 1]
    var input_row_offsets_heap = ctx.enqueue_create_host_buffer[.uint32](
        batch_size + 1
    )
    var cumsum = 0
    input_row_offsets_heap[0] = UInt32(0)
    for b in range(batch_size):
        cumsum += seq_lengths[b]
        input_row_offsets_heap[b + 1] = UInt32(cumsum)

    var conv_output_gpu_heap = ctx.enqueue_create_host_buffer[work_dtype](
        total_seq_len * conv_dim
    )

    var pool_after_gpu_heap = ctx.enqueue_create_host_buffer[state_dtype](
        pool_size
    )

    var conv_output_ref_gpu_heap = ctx.enqueue_create_host_buffer[work_dtype](
        total_seq_len * conv_dim
    )
    var pool_after_ref_gpu_heap = ctx.enqueue_create_host_buffer[state_dtype](
        pool_size
    )

    rand[work_dtype](qkv_input_heap.unsafe_ptr(), len(qkv_input_heap))
    rand[work_dtype](conv_weight_heap.unsafe_ptr(), len(conv_weight_heap))

    # ── Device buffers ──────────────────────────────────────────────────────
    var qkv_input_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )
    var conv_weight_device = ctx.enqueue_create_buffer[work_dtype](
        conv_dim * KERNEL_SIZE
    )
    var conv_state_device = ctx.enqueue_create_buffer[state_dtype](pool_size)
    var slot_idx_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    var input_row_offsets_device = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    var conv_output_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )
    var conv_state_ref_device = ctx.enqueue_create_buffer[state_dtype](
        pool_size
    )
    var conv_output_ref_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )

    with ctx.push_context():
        ctx.enqueue_copy(qkv_input_device, qkv_input_heap)
        ctx.enqueue_copy(conv_weight_device, conv_weight_heap)
        ctx.enqueue_copy(conv_state_device, conv_state_initial_h_heap)
        ctx.enqueue_copy(conv_state_ref_device, conv_state_initial_h_heap)
        ctx.enqueue_copy(slot_idx_device, slot_idx_heap)
        ctx.enqueue_copy(input_row_offsets_device, input_row_offsets_heap)

    var qkv_input_tt = TileTensor(
        qkv_input_device, row_major(total_seq_len, conv_dim)
    )
    var conv_weight_tt = TileTensor(
        conv_weight_device, row_major(conv_dim, KERNEL_SIZE)
    )
    var conv_state_tt = TileTensor(
        conv_state_device,
        row_major(max_slots, conv_dim, state_len),
    )
    var slot_idx_tt = TileTensor(slot_idx_device, row_major(batch_size))
    var input_row_offsets_tt = TileTensor(
        input_row_offsets_device, row_major(batch_size + 1)
    )
    var conv_output_tt = TileTensor(
        conv_output_device, row_major(total_seq_len, conv_dim)
    )
    var conv_state_ref_tt = TileTensor(
        conv_state_ref_device,
        row_major(max_slots, conv_dim, state_len),
    )
    var conv_output_ref_tt = TileTensor(
        conv_output_ref_device, row_major(total_seq_len, conv_dim)
    )

    var qkv_input_seqlen_stride: UInt32 = UInt32(conv_dim)
    var qkv_input_channel_stride: UInt32 = 1
    var conv_weight_channel_stride: UInt32 = UInt32(KERNEL_SIZE)
    var conv_weight_offset_stride: UInt32 = 1
    # Not passed to the kernel (it indexes `conv_state_tt` via `Coord`), but
    # the CPU reference below still addresses `pool_ref_heap` by hand.
    var conv_state_pool_stride: UInt32 = UInt32(conv_dim * state_len)
    var conv_state_channel_stride: UInt32 = UInt32(state_len)
    var conv_state_window_stride: UInt32 = 1
    var conv_output_seqlen_stride: UInt32 = UInt32(conv_dim)
    var conv_output_channel_stride: UInt32 = 1

    var compiled_func = ctx.compile_function[
        gated_delta_conv1d_fwd_gpu[
            work_dtype,
            state_dtype,
            KERNEL_SIZE,
            CONV1D_BLOCK_DIM,
            WRITE_STATE,
            qkv_input_tt.LayoutType,
            conv_weight_tt.LayoutType,
            conv_state_tt.LayoutType,
            slot_idx_tt.LayoutType,
            input_row_offsets_tt.LayoutType,
            conv_output_tt.LayoutType,
            qkv_input_tt.Engine,
        ]
    ]()
    var compiled_ref = ctx.compile_function[
        gated_delta_conv1d_sequential_reference[
            work_dtype,
            state_dtype,
            KERNEL_SIZE,
            CONV1D_BLOCK_DIM,
            qkv_input_tt.LayoutType,
            conv_weight_tt.LayoutType,
            conv_state_tt.LayoutType,
            slot_idx_tt.LayoutType,
            input_row_offsets_tt.LayoutType,
            conv_output_tt.LayoutType,
            qkv_input_tt.Engine,
        ]
    ]()

    with ctx.push_context():
        ctx.enqueue_function(
            compiled_func,
            Int32(batch_size),
            Int32(total_seq_len),
            Int32(conv_dim),
            Int32(tokens_per_block),
            # Read only under CAPTURE_INPUT.
            Int32(0),
            Int32(0),
            qkv_input_tt,
            conv_weight_tt,
            conv_state_tt,
            slot_idx_tt,
            input_row_offsets_tt,
            conv_output_tt,
            # Never written without CAPTURE_INPUT.
            conv_output_ref_tt,
            grid_dim=(
                ceildiv(total_seq_len, tokens_per_block),
                ceildiv(conv_dim, CONV1D_BLOCK_DIM),
            ),
            block_dim=(CONV1D_BLOCK_DIM,),
        )

        ctx.enqueue_function(
            compiled_ref,
            Int32(batch_size),
            Int32(total_seq_len),
            Int32(conv_dim),
            qkv_input_tt,
            conv_weight_tt,
            conv_state_ref_tt,
            slot_idx_tt,
            input_row_offsets_tt,
            conv_output_ref_tt,
            qkv_input_seqlen_stride,
            qkv_input_channel_stride,
            conv_weight_channel_stride,
            conv_weight_offset_stride,
            conv_output_seqlen_stride,
            conv_output_channel_stride,
            grid_dim=(batch_size, ceildiv(conv_dim, CONV1D_BLOCK_DIM)),
            block_dim=(CONV1D_BLOCK_DIM,),
        )

    with ctx.push_context():
        ctx.enqueue_copy(conv_output_gpu_heap, conv_output_device)
        ctx.enqueue_copy(pool_after_gpu_heap, conv_state_device)
        ctx.enqueue_copy(conv_output_ref_gpu_heap, conv_output_ref_device)
        ctx.enqueue_copy(pool_after_ref_gpu_heap, conv_state_ref_device)
    ctx.synchronize()

    for i in range(total_seq_len * conv_dim):
        assert_almost_equal(
            conv_output_gpu_heap[i],
            conv_output_ref_gpu_heap[i],
            rtol=1e-5,
        )

    for i in range(pool_size):
        comptime if WRITE_STATE:
            assert_equal(pool_after_gpu_heap[i], pool_after_ref_gpu_heap[i])
        else:
            # The reference always writes the window; here the pool must be
            # unchanged.
            assert_equal(pool_after_gpu_heap[i], conv_state_initial_h_heap[i])

    if not cpu_reference:
        return

    # ── CPU reference: scalar gather/scatter to the same pool. ───────────────
    # Only the slots referenced by slot_assignments should change.
    var pool_ref_heap = ctx.enqueue_create_host_buffer[state_dtype](pool_size)
    for i in range(pool_size):
        pool_ref_heap[i] = conv_state_initial_h_heap[i]

    var conv_output_ref_heap = ctx.enqueue_create_host_buffer[work_dtype](
        total_seq_len * conv_dim
    )

    comptime KERNEL_SIZE_MINUS_ONE = KERNEL_SIZE - 1

    for b in range(batch_size):
        var slot = slot_assignments[b]
        var seq_start = Int(input_row_offsets_heap[b])
        var seq_end = Int(input_row_offsets_heap[b + 1])
        var seq_len = seq_end - seq_start

        for c in range(conv_dim):
            for t in range(seq_len):
                var conv_sum = Float32(0.0)
                comptime for k in range(KERNEL_SIZE):
                    var lookback = t - (KERNEL_SIZE_MINUS_ONE - k)
                    var input_value = Float32(0.0)
                    if lookback >= 0:
                        input_value = Float32(
                            qkv_input_heap.unsafe_ptr()[
                                UInt32(seq_start + lookback)
                                * qkv_input_seqlen_stride
                                + UInt32(c) * qkv_input_channel_stride
                            ]
                        )
                    else:
                        var slot_pos = KERNEL_SIZE_MINUS_ONE + lookback
                        if slot_pos >= 0:
                            input_value = Float32(
                                pool_ref_heap.unsafe_ptr()[
                                    UInt32(slot) * conv_state_pool_stride
                                    + UInt32(c) * conv_state_channel_stride
                                    + UInt32(slot_pos)
                                    * conv_state_window_stride
                                ]
                            )
                    var w = Float32(
                        conv_weight_heap.unsafe_ptr()[
                            UInt32(c) * conv_weight_channel_stride
                            + UInt32(k) * conv_weight_offset_stride
                        ]
                    )
                    conv_sum = conv_sum + input_value * w

                conv_output_ref_heap.unsafe_ptr().unsafe_store(
                    UInt32(seq_start + t) * conv_output_seqlen_stride
                    + UInt32(c) * conv_output_channel_stride,
                    Scalar[work_dtype](conv_sum),
                )

            # Update the slot's window with the last K-1 raw inputs (or
            # carry-forward if seq_len < K-1). Reads of the old window
            # complete before any write because the write loop runs after the
            # token loop.
            comptime if WRITE_STATE:
                var old_window = Array[
                    Scalar[state_dtype], KERNEL_SIZE_MINUS_ONE
                ](fill=0)
                comptime for j in range(KERNEL_SIZE_MINUS_ONE):
                    old_window[j] = pool_ref_heap.unsafe_ptr()[
                        UInt32(slot) * conv_state_pool_stride
                        + UInt32(c) * conv_state_channel_stride
                        + UInt32(j) * conv_state_window_stride
                    ]

                comptime for j in range(KERNEL_SIZE_MINUS_ONE):
                    var src = seq_len - KERNEL_SIZE_MINUS_ONE + j
                    var v: Scalar[state_dtype] = 0
                    if src >= 0:
                        v = Scalar[state_dtype](
                            qkv_input_heap.unsafe_ptr()[
                                UInt32(seq_start + src)
                                * qkv_input_seqlen_stride
                                + UInt32(c) * qkv_input_channel_stride
                            ]
                        )
                    else:
                        var old_slot = KERNEL_SIZE_MINUS_ONE + src
                        if old_slot >= 0:
                            v = old_window[old_slot]
                    pool_ref_heap.unsafe_ptr().unsafe_store(
                        UInt32(slot) * conv_state_pool_stride
                        + UInt32(c) * conv_state_channel_stride
                        + UInt32(j) * conv_state_window_stride,
                        v,
                    )

    # ── Compare ──────────────────────────────────────────────────────────────
    for i in range(total_seq_len * conv_dim):
        assert_almost_equal(
            conv_output_gpu_heap[i],
            conv_output_ref_heap[i],
            rtol=rtol,
        )

    for i in range(pool_size):
        assert_almost_equal(
            pool_after_gpu_heap[i],
            pool_ref_heap[i],
            rtol=rtol,
        )


def test_slot_indexed_single_sequence_targets_chosen_slot() raises:
    """One-sequence smoke test: writes only to the slot named in slot_idx."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .float32, 4](
        batch_size=1,
        total_seq_len=5,
        conv_dim=8,
        max_slots=3,
        seq_lengths=Index(5),
        slot_assignments=Index(2),
        ctx=ctx,
    )


def test_slot_indexed_two_sequences_disjoint_slots() raises:
    """Two sequences hitting non-adjacent slots; bf16 pool, fp32 work."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4](
        batch_size=2,
        total_seq_len=7,
        conv_dim=8,
        max_slots=4,
        seq_lengths=Index(4, 3),
        slot_assignments=Index(3, 0),
        ctx=ctx,
        rtol=0.05,
    )


def test_slot_indexed_short_sequence_carries_state_forward() raises:
    """When seq_len < K-1: window must carry forward from existing pool entry.
    """
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .float32, 4](
        batch_size=1,
        total_seq_len=2,
        conv_dim=8,
        max_slots=2,
        seq_lengths=Index(2),
        slot_assignments=Index(1),
        ctx=ctx,
    )


def test_suppressing_the_window_write_leaves_the_pool_alone() raises:
    """Checks ``WRITE_STATE = False`` leaves the pool unchanged."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4, WRITE_STATE=False](
        batch_size=2,
        total_seq_len=7,
        conv_dim=8,
        max_slots=4,
        seq_lengths=Index(4, 3),
        slot_assignments=Index(3, 0),
        ctx=ctx,
        rtol=0.05,
    )


def test_suppressing_the_window_write_spares_a_carry_forward_row() raises:
    """Checks the same for a row shorter than the window."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .float32, 4, WRITE_STATE=False](
        batch_size=1,
        total_seq_len=2,
        conv_dim=8,
        max_slots=2,
        seq_lengths=Index(2),
        slot_assignments=Index(1),
        ctx=ctx,
    )


def _launch_conv[
    WRITE_STATE: Bool, CAPTURE_INPUT: Bool = False, APPLY_SILU: Bool = False
](
    ctx: DeviceContext,
    qkv: DeviceBuffer[.float32],
    weight: DeviceBuffer[.float32],
    pool: DeviceBuffer[.float32],
    slot: DeviceBuffer[.uint32],
    offsets: DeviceBuffer[.uint32],
    conv_out: DeviceBuffer[.float32],
    seq_len: Int,
    qkv_window: DeviceBuffer[.float32],
    window_row_len: Int,
    num_draft_tokens: Int = 0,
    batch: Int = 1,
    max_slots: Int = 2,
) raises:
    """Runs one kernel-size-4 conv launch over `batch` rows of `seq_len`
    tokens in all, with a `window_row_len`-token slot of `qkv_window` per row.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 8
    comptime CONV1D_BLOCK_DIM = 128
    var qkv_tt = TileTensor(qkv, row_major(seq_len, CONV_DIM))
    var weight_tt = TileTensor(weight, row_major(CONV_DIM, KERNEL_SIZE))
    var pool_tt = TileTensor(
        pool, row_major(max_slots, CONV_DIM, KERNEL_SIZE - 1)
    )
    var slot_tt = TileTensor(slot, row_major(batch))
    var offsets_tt = TileTensor(offsets, row_major(batch + 1))
    var out_tt = TileTensor(conv_out, row_major(seq_len, CONV_DIM))
    var window_tt = TileTensor(
        qkv_window, row_major(batch * window_row_len, CONV_DIM)
    )
    var kernel = ctx.compile_function[
        gated_delta_conv1d_fwd_gpu[
            DType.float32,
            DType.float32,
            KERNEL_SIZE,
            CONV1D_BLOCK_DIM,
            WRITE_STATE,
            qkv_tt.LayoutType,
            weight_tt.LayoutType,
            pool_tt.LayoutType,
            slot_tt.LayoutType,
            offsets_tt.LayoutType,
            out_tt.LayoutType,
            qkv_tt.Engine,
            CAPTURE_INPUT,
            window_tt.LayoutType,
            APPLY_SILU,
        ]
    ]()
    comptime tokens_per_block = 1
    ctx.enqueue_function(
        kernel,
        Int32(batch),
        Int32(seq_len),
        Int32(CONV_DIM),
        Int32(tokens_per_block),
        Int32(window_row_len),
        Int32(num_draft_tokens),
        qkv_tt,
        weight_tt,
        pool_tt,
        slot_tt,
        offsets_tt,
        out_tt,
        window_tt,
        grid_dim=(
            ceildiv(seq_len, tokens_per_block),
            ceildiv(CONV_DIM, CONV1D_BLOCK_DIM),
        ),
        block_dim=(CONV1D_BLOCK_DIM,),
    )
    ctx.synchronize()


def _graph_silu_kernel[
    LT: TensorLayout, Engine: TensorEngine, block_size: Int
](
    x: TileTensor[.float32, LT, MutUntrackedOrigin, Engine=Engine],
    y: TileTensor[.float32, LT, MutUntrackedOrigin, Engine=Engine],
    n: Int32,
):
    """Applies the SiLU `mo.silu` lowers to, one element per thread."""
    var i = Int(block_idx.x) * block_size + Int(thread_idx.x)
    if i < Int(n):
        y.store((i,), silu(rebind[Scalar[.float32]](x.load[width=1]((i,)))))


def test_the_fused_silu_matches_the_graph_silu() raises:
    """Checks `APPLY_SILU` stores what the graph's SiLU makes of the plain
    output: bit for bit against `mo.silu`'s function on the GPU, and within
    fp32 rounding of an fp64 SiLU. Two rows cover both the window and the
    in-row taps.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 8
    comptime SEQ = 9
    comptime N = SEQ * CONV_DIM
    comptime POOL_ELEMS = 2 * CONV_DIM * (KERNEL_SIZE - 1)
    var ctx = DeviceContext()
    var qkv_h = ctx.enqueue_create_host_buffer[.float32](N)
    rand[.float32](qkv_h.unsafe_ptr(), N, min=-4, max=4)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE, min=-1, max=1)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    rand[.float32](pool_h.unsafe_ptr(), POOL_ELEMS, min=-4, max=4)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](2)
    slot_h[0] = 1
    slot_h[1] = 0
    var offsets_h = ctx.enqueue_create_host_buffer[.uint32](3)
    offsets_h[0] = 0
    offsets_h[1] = 2
    offsets_h[2] = UInt32(SEQ)

    var qkv = ctx.enqueue_create_buffer[.float32](N)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var slot = ctx.enqueue_create_buffer[.uint32](2)
    var offsets = ctx.enqueue_create_buffer[.uint32](3)
    var plain = ctx.enqueue_create_buffer[.float32](N)
    var fused = ctx.enqueue_create_buffer[.float32](N)
    var graph = ctx.enqueue_create_buffer[.float32](N)
    var unused_window = ctx.enqueue_create_buffer[.float32](N)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(offsets, offsets_h)
    ctx.synchronize()

    # Neither launch writes the window, so both read the same pool.
    _launch_conv[False](
        ctx,
        qkv,
        weight,
        pool,
        slot,
        offsets,
        plain,
        SEQ,
        unused_window,
        window_row_len=1,
        batch=2,
    )
    _launch_conv[False, APPLY_SILU=True](
        ctx,
        qkv,
        weight,
        pool,
        slot,
        offsets,
        fused,
        SEQ,
        unused_window,
        window_row_len=1,
        batch=2,
    )
    var plain_tt = TileTensor(plain, row_major(N))
    var graph_tt = TileTensor(graph, row_major(N))
    comptime block_size = 128
    var silu_kernel = ctx.compile_function[
        _graph_silu_kernel[plain_tt.LayoutType, plain_tt.Engine, block_size]
    ]()
    ctx.enqueue_function(
        silu_kernel,
        plain_tt,
        graph_tt,
        Int32(N),
        grid_dim=(ceildiv(N, block_size),),
        block_dim=(block_size,),
    )
    var plain_h = ctx.enqueue_create_host_buffer[.float32](N)
    var fused_h = ctx.enqueue_create_host_buffer[.float32](N)
    var graph_h = ctx.enqueue_create_host_buffer[.float32](N)
    ctx.enqueue_copy(plain_h, plain)
    ctx.enqueue_copy(fused_h, fused)
    ctx.enqueue_copy(graph_h, graph)
    ctx.synchronize()
    for i in range(N):
        assert_equal(fused_h[i], graph_h[i], "output " + String(i))
        var x = Float64(plain_h[i])
        assert_almost_equal(
            Float64(fused_h[i]),
            x / (1 + exp(-x)),
            rtol=1e-6,
            atol=1e-30,
            msg="output " + String(i),
        )


def run_deferred_window_write(accepted: Int) raises:
    """Checks a deferred window, written at `accepted` tokens, is the forward's.

    One launch covers a four-token window with the write suppressed and
    captures its input, and a second writes the window over the first
    `accepted` captured tokens. The pool must match a single launch over
    those tokens from the same starting window, which below
    `KERNEL_SIZE - 1` carries slots of that window forward.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 8
    comptime WINDOW = 4
    comptime POOL_ELEMS = 2 * CONV_DIM * (KERNEL_SIZE - 1)
    var ctx = DeviceContext()

    var qkv_h = ctx.enqueue_create_host_buffer[.float32](WINDOW * CONV_DIM)
    rand[.float32](qkv_h.unsafe_ptr(), WINDOW * CONV_DIM)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    rand[.float32](pool_h.unsafe_ptr(), POOL_ELEMS)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](1)
    slot_h[0] = 1
    var window_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
    window_offsets_h[0] = 0
    window_offsets_h[1] = UInt32(WINDOW)
    var accepted_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
    accepted_offsets_h[0] = 0
    accepted_offsets_h[1] = UInt32(accepted)

    var qkv = ctx.enqueue_create_buffer[.float32](WINDOW * CONV_DIM)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var reference_pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var slot = ctx.enqueue_create_buffer[.uint32](1)
    var window_offsets = ctx.enqueue_create_buffer[.uint32](2)
    var accepted_offsets = ctx.enqueue_create_buffer[.uint32](2)
    var conv_out = ctx.enqueue_create_buffer[.float32](WINDOW * CONV_DIM)
    var qkv_window = ctx.enqueue_create_buffer[.float32](WINDOW * CONV_DIM)
    var unused_window = ctx.enqueue_create_buffer[.float32](WINDOW * CONV_DIM)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool, pool_h)
    ctx.enqueue_copy(reference_pool, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(window_offsets, window_offsets_h)
    ctx.enqueue_copy(accepted_offsets, accepted_offsets_h)
    ctx.synchronize()

    _launch_conv[False, CAPTURE_INPUT=True](
        ctx,
        qkv,
        weight,
        pool,
        slot,
        window_offsets,
        conv_out,
        WINDOW,
        qkv_window,
        WINDOW,
    )
    _launch_conv[True](
        ctx,
        qkv_window,
        weight,
        pool,
        slot,
        accepted_offsets,
        conv_out,
        WINDOW,
        unused_window,
        WINDOW,
    )
    _launch_conv[True](
        ctx,
        qkv,
        weight,
        reference_pool,
        slot,
        accepted_offsets,
        conv_out,
        WINDOW,
        unused_window,
        WINDOW,
    )

    var pool_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    var reference_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    ctx.enqueue_copy(pool_after, pool)
    ctx.enqueue_copy(reference_after, reference_pool)
    ctx.synchronize()
    for i in range(POOL_ELEMS):
        assert_equal(
            pool_after[i],
            reference_after[i],
            "the deferred window diverged at element " + String(i),
        )


def test_a_deferred_window_carries_the_old_window_forward() raises:
    run_deferred_window_write(1)
    run_deferred_window_write(2)


def run_long_row_commit(seq_len: Int, drafts: Int) raises:
    """Checks a captured row longer than its slot commits at its last real token.

    One capturing launch runs a `seq_len`-token row, the last `drafts` of them
    drafts, against a 4-token slot. The pool must match a writing launch over
    the row's real tokens alone, and the slot must stay unwritten.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 8
    comptime SLOT = 4
    comptime POOL_ELEMS = 2 * CONV_DIM * (KERNEL_SIZE - 1)
    comptime SENTINEL: Float32 = 7.0
    var ctx = DeviceContext()

    var qkv_h = ctx.enqueue_create_host_buffer[.float32](seq_len * CONV_DIM)
    rand[.float32](qkv_h.unsafe_ptr(), seq_len * CONV_DIM)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    rand[.float32](pool_h.unsafe_ptr(), POOL_ELEMS)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](1)
    slot_h[0] = 1
    var row_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
    row_offsets_h[0] = 0
    row_offsets_h[1] = UInt32(seq_len)
    var real_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
    real_offsets_h[0] = 0
    real_offsets_h[1] = UInt32(seq_len - drafts)
    var window_h = ctx.enqueue_create_host_buffer[.float32](SLOT * CONV_DIM)
    for i in range(SLOT * CONV_DIM):
        window_h[i] = SENTINEL

    var qkv = ctx.enqueue_create_buffer[.float32](seq_len * CONV_DIM)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var reference_pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var slot = ctx.enqueue_create_buffer[.uint32](1)
    var row_offsets = ctx.enqueue_create_buffer[.uint32](2)
    var real_offsets = ctx.enqueue_create_buffer[.uint32](2)
    var conv_out = ctx.enqueue_create_buffer[.float32](seq_len * CONV_DIM)
    var reference_out = ctx.enqueue_create_buffer[.float32](seq_len * CONV_DIM)
    var qkv_window = ctx.enqueue_create_buffer[.float32](SLOT * CONV_DIM)
    var unused_window = ctx.enqueue_create_buffer[.float32](SLOT * CONV_DIM)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool, pool_h)
    ctx.enqueue_copy(reference_pool, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(row_offsets, row_offsets_h)
    ctx.enqueue_copy(real_offsets, real_offsets_h)
    ctx.enqueue_copy(qkv_window, window_h)
    ctx.synchronize()

    _launch_conv[False, CAPTURE_INPUT=True](
        ctx,
        qkv,
        weight,
        pool,
        slot,
        row_offsets,
        conv_out,
        seq_len,
        qkv_window,
        SLOT,
        drafts,
    )
    _launch_conv[True](
        ctx,
        qkv,
        weight,
        reference_pool,
        slot,
        real_offsets,
        reference_out,
        seq_len,
        unused_window,
        SLOT,
    )

    var pool_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    var reference_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    var window_after = ctx.enqueue_create_host_buffer[.float32](SLOT * CONV_DIM)
    ctx.enqueue_copy(pool_after, pool)
    ctx.enqueue_copy(reference_after, reference_pool)
    ctx.enqueue_copy(window_after, qkv_window)
    var out_after = ctx.enqueue_create_host_buffer[.float32](seq_len * CONV_DIM)
    var reference_out_after = ctx.enqueue_create_host_buffer[.float32](
        seq_len * CONV_DIM
    )
    ctx.enqueue_copy(out_after, conv_out)
    ctx.enqueue_copy(reference_out_after, reference_out)
    ctx.synchronize()
    for i in range((seq_len - drafts) * CONV_DIM):
        assert_equal(
            out_after[i],
            reference_out_after[i],
            "a real token's conv output diverged at element " + String(i),
        )
    for i in range(POOL_ELEMS):
        assert_equal(
            pool_after[i],
            reference_after[i],
            "the committed window diverged at element " + String(i),
        )
    for i in range(SLOT * CONV_DIM):
        assert_equal(window_after[i], SENTINEL, "a long row was copied")


def test_each_row_takes_its_own_slot_and_a_long_row_commits_alone() raises:
    """Checks slot copies and the long-row commit in one mixed launch.

    Rows of 4, 9 and 2 tokens at 3 drafts and 4-token slots: the short rows
    copy into their own slots and keep their pool slots, and the long row
    copies nothing and writes its pool slot at its last real token.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 8
    comptime SLOT = 4
    comptime BATCH = 3
    comptime TOTAL = 15
    comptime DRAFTS = 3
    comptime SLOT_ELEMS = CONV_DIM * (KERNEL_SIZE - 1)
    comptime POOL_ELEMS = BATCH * SLOT_ELEMS
    comptime WINDOW_ELEMS = BATCH * SLOT * CONV_DIM
    comptime SENTINEL: Float32 = 7.0
    var ctx = DeviceContext()

    var qkv_h = ctx.enqueue_create_host_buffer[.float32](TOTAL * CONV_DIM)
    rand[.float32](qkv_h.unsafe_ptr(), TOTAL * CONV_DIM)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    rand[.float32](pool_h.unsafe_ptr(), POOL_ELEMS)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](BATCH)
    var row_offsets_h = ctx.enqueue_create_host_buffer[.uint32](BATCH + 1)
    var real_offsets_h = ctx.enqueue_create_host_buffer[.uint32](BATCH + 1)
    for b in range(BATCH):
        slot_h[b] = UInt32(b)
    row_offsets_h[0] = 0
    row_offsets_h[1] = 4
    row_offsets_h[2] = 13
    row_offsets_h[3] = 15
    # The long row's real tokens alone, for the reference write.
    real_offsets_h[0] = 0
    real_offsets_h[1] = 4
    real_offsets_h[2] = 10
    real_offsets_h[3] = 15
    var window_h = ctx.enqueue_create_host_buffer[.float32](WINDOW_ELEMS)
    for i in range(WINDOW_ELEMS):
        window_h[i] = SENTINEL

    var qkv = ctx.enqueue_create_buffer[.float32](TOTAL * CONV_DIM)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var reference_pool = ctx.enqueue_create_buffer[.float32](POOL_ELEMS)
    var slot = ctx.enqueue_create_buffer[.uint32](BATCH)
    var row_offsets = ctx.enqueue_create_buffer[.uint32](BATCH + 1)
    var real_offsets = ctx.enqueue_create_buffer[.uint32](BATCH + 1)
    var conv_out = ctx.enqueue_create_buffer[.float32](TOTAL * CONV_DIM)
    var qkv_window = ctx.enqueue_create_buffer[.float32](WINDOW_ELEMS)
    var unused_window = ctx.enqueue_create_buffer[.float32](WINDOW_ELEMS)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool, pool_h)
    ctx.enqueue_copy(reference_pool, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(row_offsets, row_offsets_h)
    ctx.enqueue_copy(real_offsets, real_offsets_h)
    ctx.enqueue_copy(qkv_window, window_h)
    ctx.synchronize()

    _launch_conv[False, CAPTURE_INPUT=True](
        ctx,
        qkv,
        weight,
        pool,
        slot,
        row_offsets,
        conv_out,
        TOTAL,
        qkv_window,
        SLOT,
        DRAFTS,
        BATCH,
        BATCH,
    )
    _launch_conv[True](
        ctx,
        qkv,
        weight,
        reference_pool,
        slot,
        real_offsets,
        conv_out,
        TOTAL,
        unused_window,
        SLOT,
        0,
        BATCH,
        BATCH,
    )

    var pool_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    var reference_after = ctx.enqueue_create_host_buffer[.float32](POOL_ELEMS)
    var window_after = ctx.enqueue_create_host_buffer[.float32](WINDOW_ELEMS)
    ctx.enqueue_copy(pool_after, pool)
    ctx.enqueue_copy(reference_after, reference_pool)
    ctx.enqueue_copy(window_after, qkv_window)
    ctx.synchronize()
    for i in range(POOL_ELEMS):
        var expected = reference_after[i] if i // SLOT_ELEMS == 1 else pool_h[i]
        assert_equal(pool_after[i], expected, "pool element " + String(i))
    # Window slot rows: row 0's 4 tokens, nothing for row 1, row 2's 2.
    for slot_row in range(BATCH * SLOT):
        var source = -1
        if slot_row < 4:
            source = slot_row
        elif slot_row >= 8 and slot_row < 10:
            source = 13 + slot_row - 8
        for c in range(CONV_DIM):
            var expected: Float32 = SENTINEL
            if source >= 0:
                expected = qkv_h[source * CONV_DIM + c]
            assert_equal(
                window_after[slot_row * CONV_DIM + c],
                expected,
                "window slot row " + String(slot_row),
            )


def test_a_row_longer_than_its_slot_commits_its_window_itself() raises:
    # Two real tokens: the window keeps one slot of the old window.
    run_long_row_commit(5, 3)
    run_long_row_commit(6, 3)
    run_long_row_commit(12, 7)


def test_a_deferred_window_rebuilt_from_inputs() raises:
    run_deferred_window_write(3)


# =============================================================================
# Regression test: a `conv_state` row past a 32-bit offset
# =============================================================================


def test_gated_delta_conv1d_gpu_deep_slot_no_alias() raises:
    """A `conv_state` slot past 2**32 elements must not alias onto the front
    of the pool.

    The row is kept tiny (`conv_dim=4`, `KERNEL_SIZE=2`, `UInt8`) so that
    `slot_deep * row_elements` lands on 2**32 with a ~4 GiB pool. Only
    the two sentinel bytes are touched from the host.
    """
    var ctx = DeviceContext()
    if not ctx.is_compatible():
        return

    comptime state_dtype = DType.uint8
    comptime work_dtype = DType.float32
    comptime KERNEL_SIZE = 2
    comptime state_len = KERNEL_SIZE - 1  # 1
    comptime conv_dim = 4
    comptime row_elements = conv_dim * state_len  # 4, a power of two
    comptime batch_size = 1
    comptime total_seq_len = 1
    comptime CONV1D_BLOCK_DIM = 128

    # slot_deep * row_elements == 2**32 exactly: one past UInt32.max.
    var slot_deep = 1 << 30
    var num_slots = slot_deep + 1
    var deep_offset = slot_deep * row_elements

    var front_sentinel = Scalar[state_dtype](111)
    var deep_sentinel = Scalar[state_dtype](222)
    var x_val = Float32(5)

    var qkv_input_heap = List(length=conv_dim * total_seq_len, fill=x_val)
    var qkv_input_h = TileTensor(
        qkv_input_heap, row_major(total_seq_len, conv_dim)
    )
    var conv_weight_heap = List(length=conv_dim * KERNEL_SIZE, fill=Float32(0))
    var conv_weight_h = TileTensor(
        conv_weight_heap, row_major(conv_dim, KERNEL_SIZE)
    )
    for c in range(conv_dim):
        conv_weight_h[c, 0] = Float32(1)
    var slot_idx_heap = List(length=batch_size, fill=UInt32(slot_deep))
    var slot_idx_h = TileTensor(slot_idx_heap, row_major(batch_size))
    var input_row_offsets_heap = List(length=batch_size + 1, fill=UInt32(0))
    var input_row_offsets_h = TileTensor(
        input_row_offsets_heap, row_major(batch_size + 1)
    )
    input_row_offsets_h[1] = UInt32(total_seq_len)

    var qkv_input_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )
    ctx.enqueue_copy(qkv_input_device, qkv_input_h._storage)
    var conv_weight_device = ctx.enqueue_create_buffer[work_dtype](
        conv_dim * KERNEL_SIZE
    )
    ctx.enqueue_copy(conv_weight_device, conv_weight_h._storage)
    var slot_idx_device = ctx.enqueue_create_buffer[.uint32](batch_size)
    ctx.enqueue_copy(slot_idx_device, slot_idx_h._storage)
    var input_row_offsets_device = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1
    )
    ctx.enqueue_copy(input_row_offsets_device, input_row_offsets_h._storage)
    var conv_output_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )

    var qkv_input_tt = TileTensor(
        qkv_input_device, row_major(total_seq_len, conv_dim)
    )
    var conv_weight_tt = TileTensor(
        conv_weight_device, row_major(conv_dim, KERNEL_SIZE)
    )
    var slot_idx_tt = TileTensor(slot_idx_device, row_major(batch_size))
    var input_row_offsets_tt = TileTensor(
        input_row_offsets_device, row_major(batch_size + 1)
    )
    var conv_output_tt = TileTensor(
        conv_output_device, row_major(total_seq_len, conv_dim)
    )
    var unused_window_device = ctx.enqueue_create_buffer[work_dtype](
        total_seq_len * conv_dim
    )
    var unused_window_tt = TileTensor(
        unused_window_device, row_major(total_seq_len, conv_dim)
    )

    var conv_state_device = ctx.enqueue_create_buffer[state_dtype](
        num_slots * row_elements
    )
    var conv_state_tt = TileTensor(
        conv_state_device, row_major(num_slots, conv_dim, state_len)
    )

    var front_sub = conv_state_device.create_sub_buffer[state_dtype](0, 1)
    var deep_sub = conv_state_device.create_sub_buffer[state_dtype](
        deep_offset, 1
    )
    var front_seed_heap = List(length=1, fill=front_sentinel)
    var front_seed_h = TileTensor(front_seed_heap, row_major(1))
    var deep_seed_heap = List(length=1, fill=deep_sentinel)
    var deep_seed_h = TileTensor(deep_seed_heap, row_major(1))
    ctx.enqueue_copy(front_sub, front_seed_h._storage)
    ctx.enqueue_copy(deep_sub, deep_seed_h._storage)
    ctx.synchronize()

    var compiled_func = ctx.compile_function[
        gated_delta_conv1d_fwd_gpu[
            work_dtype,
            state_dtype,
            KERNEL_SIZE,
            CONV1D_BLOCK_DIM,
            True,
            qkv_input_tt.LayoutType,
            conv_weight_tt.LayoutType,
            conv_state_tt.LayoutType,
            slot_idx_tt.LayoutType,
            input_row_offsets_tt.LayoutType,
            conv_output_tt.LayoutType,
            qkv_input_tt.Engine,
        ]
    ]()
    ctx.enqueue_function(
        compiled_func,
        Int32(batch_size),
        Int32(total_seq_len),
        Int32(conv_dim),
        Int32(1),
        # Read only under CAPTURE_INPUT.
        Int32(0),
        Int32(0),
        qkv_input_tt,
        conv_weight_tt,
        conv_state_tt,
        slot_idx_tt,
        input_row_offsets_tt,
        conv_output_tt,
        unused_window_tt,
        grid_dim=(
            ceildiv(total_seq_len, CONV1D_TOKENS_PER_BLOCK),
            ceildiv(conv_dim, CONV1D_BLOCK_DIM),
        ),
        block_dim=(CONV1D_BLOCK_DIM,),
    )

    var output_readback_heap = List(
        length=total_seq_len * conv_dim, fill=Float32(0)
    )
    var output_h = TileTensor(
        output_readback_heap, row_major(total_seq_len, conv_dim)
    )
    var front_readback_heap = List(length=1, fill=Scalar[state_dtype](0))
    var front_readback_h = TileTensor(front_readback_heap, row_major(1))
    var deep_readback_heap = List(length=1, fill=Scalar[state_dtype](0))
    var deep_readback_h = TileTensor(deep_readback_heap, row_major(1))
    ctx.enqueue_copy(output_h._storage, conv_output_device)
    ctx.enqueue_copy(front_readback_h._storage, front_sub)
    ctx.enqueue_copy(deep_readback_h._storage, deep_sub)
    ctx.synchronize()

    # The deep sentinel, not the front row it would alias onto.
    assert_equal(output_h[0, 0], Scalar[work_dtype](deep_sentinel))

    # The front of the pool must be untouched.
    assert_equal(front_readback_h[0], front_sentinel)

    # The deep slot itself must carry the write.
    assert_equal(deep_readback_h[0], Scalar[state_dtype](x_val))


def test_slot_indexed_ragged_short_sequences() raises:
    """Ragged batch of 5 sequences with lengths 1..5 (the K-1 boundary cases);
    bf16 work and state; conv_dim not a multiple of the block size."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.bfloat16, .bfloat16, 4](
        batch_size=5,
        total_seq_len=15,
        conv_dim=264,
        max_slots=5,
        seq_lengths=Index(1, 2, 3, 4, 5),
        slot_assignments=Index(4, 2, 0, 3, 1),
        ctx=ctx,
    )


def test_slot_indexed_seq4_seq5_boundary() raises:
    """Lengths equal to K and K+1: every head-thread output plus the first
    fast-path output at position K-1."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.bfloat16, .float32, 4](
        batch_size=3,
        total_seq_len=13,
        conv_dim=130,
        max_slots=3,
        seq_lengths=Index(4, 5, 4),
        slot_assignments=Index(1, 2, 0),
        ctx=ctx,
        tokens_per_block=1,
    )


def test_slot_indexed_ragged_mixed_lengths() raises:
    """Ragged batch of 8 sequences mixing decode-length rows with a 2048-token
    prefill row, out-of-order slots."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4](
        batch_size=8,
        total_seq_len=2188,
        conv_dim=512,
        max_slots=8,
        seq_lengths=Index(64, 1, 2048, 3, 2, 64, 1, 5),
        slot_assignments=Index(7, 6, 5, 4, 3, 2, 1, 0),
        ctx=ctx,
    )


def test_slot_indexed_ragged_40_rows_binary_search() raises:
    """40 rows (> warp size, so the binary-search lookup) mixing zero-length,
    short and one long row."""
    comptime BATCH = 40
    var lengths = IndexList[BATCH]()
    var slots = IndexList[BATCH]()
    var total = 0
    for b in range(BATCH):
        var length = 1 + (b * 5) % 6
        if b % 9 == 0:
            length = 0
        if b == 17:
            length = 700
        lengths[b] = length
        slots[b] = (b * 7) % BATCH
        total += length
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4](
        batch_size=BATCH,
        total_seq_len=total,
        conv_dim=264,
        max_slots=BATCH,
        seq_lengths=lengths,
        slot_assignments=slots,
        ctx=ctx,
    )


def test_slot_indexed_production_prefill_2048() raises:
    """Single 2048-token prefill chunk at the production TP2 shard width
    (conv_dim = (key_dim*2 + value_dim)/2 = 5120 for Qwen3.8-27B)."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4](
        batch_size=1,
        total_seq_len=2048,
        conv_dim=5120,
        max_slots=1,
        seq_lengths=Index(2048),
        slot_assignments=Index(0),
        ctx=ctx,
        cpu_reference=False,
    )


def test_slot_indexed_production_prefill_16384() raises:
    """16384-token sequence with conv_dim 10200 (not a multiple of the block
    size); exercises the 32-bit flat-offset arithmetic at scale."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .float32, 4](
        batch_size=1,
        total_seq_len=16384,
        conv_dim=10200,
        max_slots=1,
        seq_lengths=Index(16384),
        slot_assignments=Index(0),
        ctx=ctx,
        cpu_reference=False,
    )


def test_slot_indexed_decode_20_rows() raises:
    """Decode shape: 20 rows x 1 token, every thread is a head thread."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.bfloat16, .float32, 4](
        batch_size=20,
        total_seq_len=20,
        conv_dim=5120,
        max_slots=20,
        seq_lengths=Index(
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
        ),
        slot_assignments=Index(
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
        ),
        ctx=ctx,
        tokens_per_block=1,
    )


def test_slot_indexed_spec_decode_20_rows() raises:
    """Spec-decode shape: 20 rows x 4 tokens (== K) at the unsharded
    conv_dim 10240, a multiple of the block size."""
    var ctx = DeviceContext()
    run_slot_indexed_gpu[.float32, .bfloat16, 4](
        batch_size=20,
        total_seq_len=80,
        conv_dim=10240,
        max_slots=20,
        seq_lengths=Index(
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
        ),
        slot_assignments=Index(
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
        ),
        ctx=ctx,
        tokens_per_block=1,
    )


def _launch_checkpoint_conv[
    CHECKPOINT: Bool, CONV_DIM: Int
](
    ctx: DeviceContext,
    qkv: DeviceBuffer[.float32],
    weight: DeviceBuffer[.float32],
    pool: DeviceBuffer[.float32],
    slot: DeviceBuffer[.uint32],
    offsets: DeviceBuffer[.uint32],
    conv_out: DeviceBuffer[.float32],
    ck_rows: DeviceBuffer[.uint32],
    ck_tokens: DeviceBuffer[.int32],
    ck_slots: Int,
    seq_len: Int,
    batch: Int,
    max_slots: Int,
    tokens_per_block: Int,
) raises:
    """One kernel-size-4 conv over `batch` rows of `seq_len` tokens in all,
    by the checkpoint kernel or, without `CHECKPOINT`, the plain one, with
    the window written and SiLU applied as GLM-5.3-Flash's prefill runs it.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV1D_BLOCK_DIM = 128
    var qkv_tt = TileTensor(qkv, row_major(seq_len, CONV_DIM))
    var weight_tt = TileTensor(weight, row_major(CONV_DIM, KERNEL_SIZE))
    var pool_tt = TileTensor(
        pool, row_major(max_slots, CONV_DIM, KERNEL_SIZE - 1)
    )
    var slot_tt = TileTensor(slot, row_major(batch))
    var offsets_tt = TileTensor(offsets, row_major(batch + 1))
    var out_tt = TileTensor(conv_out, row_major(seq_len, CONV_DIM))
    var grid = (
        ceildiv(seq_len, tokens_per_block),
        ceildiv(CONV_DIM, CONV1D_BLOCK_DIM),
    )
    comptime if CHECKPOINT:
        var kernel = ctx.compile_function[
            gated_delta_conv1d_fwd_checkpoint_gpu[
                DType.float32,
                DType.float32,
                KERNEL_SIZE,
                CONV1D_BLOCK_DIM,
                True,
                qkv_tt.LayoutType,
                weight_tt.LayoutType,
                pool_tt.LayoutType,
                slot_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.LayoutType,
                qkv_tt.Engine,
                False,
                out_tt.LayoutType,
                True,
            ]
        ]()
        ctx.enqueue_function(
            kernel,
            Int32(batch),
            Int32(seq_len),
            Int32(CONV_DIM),
            Int32(tokens_per_block),
            Int32(0),
            Int32(0),
            qkv_tt,
            weight_tt,
            pool_tt,
            slot_tt,
            offsets_tt,
            out_tt,
            out_tt,
            Int32(ck_slots),
            ck_rows.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            ck_tokens.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            grid_dim=grid,
            block_dim=(CONV1D_BLOCK_DIM,),
        )
    else:
        var kernel = ctx.compile_function[
            gated_delta_conv1d_fwd_gpu[
                DType.float32,
                DType.float32,
                KERNEL_SIZE,
                CONV1D_BLOCK_DIM,
                True,
                qkv_tt.LayoutType,
                weight_tt.LayoutType,
                pool_tt.LayoutType,
                slot_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.LayoutType,
                qkv_tt.Engine,
                False,
                out_tt.LayoutType,
                True,
            ]
        ]()
        ctx.enqueue_function(
            kernel,
            Int32(batch),
            Int32(seq_len),
            Int32(CONV_DIM),
            Int32(tokens_per_block),
            Int32(0),
            Int32(0),
            qkv_tt,
            weight_tt,
            pool_tt,
            slot_tt,
            offsets_tt,
            out_tt,
            out_tt,
            grid_dim=grid,
            block_dim=(CONV1D_BLOCK_DIM,),
        )
    ctx.synchronize()


def _run_checkpoint_case(
    lens: List[Int], tokens: List[Int], tokens_per_block: Int
) raises:
    """Checks the checkpoint conv against the plain conv on one batch.

    `tokens` is the row-major `[batch, C]` checkpoint table, -1 for none.
    Rows sit in pool slots 0..B-1 and checkpoint (b, c) in slot
    B + b * C + c. The output and every row's own window must be the plain
    conv's bit for bit; each checkpoint slot must hold, bit for bit, the
    window a plain conv over only row b's first t tokens leaves, and an
    unused slot must stay untouched.
    """
    comptime KERNEL_SIZE = 4
    # Past one 128-channel block, so a block's tail lanes stay inactive.
    comptime CONV_DIM = 136
    comptime W = KERNEL_SIZE - 1
    var batch = len(lens)
    var ck_slots = len(tokens) // batch
    var max_slots = batch * (1 + ck_slots)
    var seq_len = 0
    for n in lens:
        seq_len += n
    var n_in = seq_len * CONV_DIM
    var n_pool = max_slots * CONV_DIM * W
    var slot_elems = CONV_DIM * W
    var n_ck = batch * ck_slots
    var ctx = DeviceContext()
    var qkv_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    rand[.float32](qkv_h.unsafe_ptr(), n_in, min=-4, max=4)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE, min=-1, max=1)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    rand[.float32](pool_h.unsafe_ptr(), n_pool, min=-4, max=4)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    var offsets_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var ck_rows_h = ctx.enqueue_create_host_buffer[.uint32](n_ck)
    var ck_tokens_h = ctx.enqueue_create_host_buffer[.int32](n_ck)
    offsets_h[0] = 0
    for b in range(batch):
        slot_h[b] = UInt32(b)
        offsets_h[b + 1] = offsets_h[b] + UInt32(lens[b])
    for i in range(n_ck):
        ck_rows_h[i] = UInt32(batch + i)
        ck_tokens_h[i] = Int32(tokens[i])

    var qkv = ctx.enqueue_create_buffer[.float32](n_in)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool_plain = ctx.enqueue_create_buffer[.float32](n_pool)
    var pool_ckpt = ctx.enqueue_create_buffer[.float32](n_pool)
    var slot = ctx.enqueue_create_buffer[.uint32](batch)
    var offsets = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var ck_rows = ctx.enqueue_create_buffer[.uint32](n_ck)
    var ck_tokens = ctx.enqueue_create_buffer[.int32](n_ck)
    var out_plain = ctx.enqueue_create_buffer[.float32](n_in)
    var out_ckpt = ctx.enqueue_create_buffer[.float32](n_in)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool_plain, pool_h)
    ctx.enqueue_copy(pool_ckpt, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(offsets, offsets_h)
    ctx.enqueue_copy(ck_rows, ck_rows_h)
    ctx.enqueue_copy(ck_tokens, ck_tokens_h)
    ctx.synchronize()

    _launch_checkpoint_conv[False, CONV_DIM](
        ctx,
        qkv,
        weight,
        pool_plain,
        slot,
        offsets,
        out_plain,
        ck_rows,
        ck_tokens,
        ck_slots,
        seq_len,
        batch,
        max_slots,
        tokens_per_block,
    )
    _launch_checkpoint_conv[True, CONV_DIM](
        ctx,
        qkv,
        weight,
        pool_ckpt,
        slot,
        offsets,
        out_ckpt,
        ck_rows,
        ck_tokens,
        ck_slots,
        seq_len,
        batch,
        max_slots,
        tokens_per_block,
    )
    var out_plain_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    var out_ckpt_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    var pool_plain_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    var pool_ckpt_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    ctx.enqueue_copy(out_plain_h, out_plain)
    ctx.enqueue_copy(out_ckpt_h, out_ckpt)
    ctx.enqueue_copy(pool_plain_h, pool_plain)
    ctx.enqueue_copy(pool_ckpt_h, pool_ckpt)
    ctx.synchronize()

    for i in range(n_in):
        assert_equal(out_ckpt_h[i], out_plain_h[i], "output " + String(i))
    # The rows' own windows and the unused checkpoint slots match the plain
    # conv's pool.
    for s in range(max_slots):
        if s >= batch and tokens[s - batch] != -1:
            continue
        for i in range(s * slot_elems, (s + 1) * slot_elems):
            assert_equal(
                pool_ckpt_h[i], pool_plain_h[i], String("pool slot ", s)
            )
    # Each checkpoint against a plain conv over the row's first t tokens.
    var row_start = 0
    for b in range(batch):
        for c in range(ck_slots):
            var t = tokens[b * ck_slots + c]
            if t == -1:
                continue
            var ref_qkv = ctx.enqueue_create_buffer[.float32](t * CONV_DIM)
            var ref_pool = ctx.enqueue_create_buffer[.float32](slot_elems)
            var ref_slot = ctx.enqueue_create_buffer[.uint32](1)
            var ref_offsets = ctx.enqueue_create_buffer[.uint32](2)
            var ref_out = ctx.enqueue_create_buffer[.float32](t * CONV_DIM)
            var ref_slot_h = ctx.enqueue_create_host_buffer[.uint32](1)
            var ref_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
            ref_slot_h[0] = 0
            ref_offsets_h[0] = 0
            ref_offsets_h[1] = UInt32(t)
            ctx.enqueue_copy(ref_slot, ref_slot_h)
            ctx.enqueue_copy(ref_offsets, ref_offsets_h)
            var ref_qkv_h = ctx.enqueue_create_host_buffer[.float32](
                t * CONV_DIM
            )
            for i in range(t * CONV_DIM):
                ref_qkv_h[i] = qkv_h[row_start * CONV_DIM + i]
            ctx.enqueue_copy(ref_qkv, ref_qkv_h)
            var init_h = ctx.enqueue_create_host_buffer[.float32](slot_elems)
            for i in range(slot_elems):
                init_h[i] = pool_h[b * slot_elems + i]
            ctx.enqueue_copy(ref_pool, init_h)
            ctx.synchronize()
            _launch_checkpoint_conv[False, CONV_DIM](
                ctx,
                ref_qkv,
                weight,
                ref_pool,
                ref_slot,
                ref_offsets,
                ref_out,
                ck_rows,
                ck_tokens,
                ck_slots,
                t,
                1,
                1,
                tokens_per_block,
            )
            var ref_pool_h = ctx.enqueue_create_host_buffer[.float32](
                slot_elems
            )
            ctx.enqueue_copy(ref_pool_h, ref_pool)
            ctx.synchronize()
            var off = (batch + b * ck_slots + c) * slot_elems
            for i in range(slot_elems):
                assert_equal(
                    pool_ckpt_h[off + i],
                    ref_pool_h[i],
                    String("row ", b, " checkpoint at ", t, ", element ", i),
                )
        row_start += lens[b]


def test_the_checkpoint_window_is_a_prefix_runs_window() raises:
    """One slot: checkpoints before the window fills (t < 3), past it, and
    none, in short rows the per-token walk and the full-tile path take."""
    var lens: List[Int] = [2, 9, 6, 20, 1, 0]
    for tpb in [1, 4, CONV1D_TOKENS_PER_BLOCK]:
        _run_checkpoint_case(lens, [1, 5, 2, -1, -1, -1], tpb)
        _run_checkpoint_case(lens, [-1, 8, 5, 17, -1, -1], tpb)


def test_two_checkpoints_per_row_in_a_mixed_batch() raises:
    """Two slots: rows with none, one and two checkpoints, of lengths 300
    and 700 with checkpoints at 128 and 256, next to short rows."""
    var lens: List[Int] = [300, 5, 700, 700, 40, 300]
    var tokens: List[Int] = [128, 256, 1, 3, 128, -1, -1, -1, 2, 39, 256, -1]
    for tpb in [4, CONV1D_TOKENS_PER_BLOCK]:
        _run_checkpoint_case(lens, tokens, tpb)
    _run_checkpoint_case(
        [300, 700], [128, 256, 128, 256], CONV1D_TOKENS_PER_BLOCK
    )


def _launch_verify_conv[
    CHECKPOINT: Bool, CONV_DIM: Int
](
    ctx: DeviceContext,
    qkv: DeviceBuffer[.float32],
    weight: DeviceBuffer[.float32],
    pool: DeviceBuffer[.float32],
    slot: DeviceBuffer[.uint32],
    offsets: DeviceBuffer[.uint32],
    conv_out: DeviceBuffer[.float32],
    window: DeviceBuffer[.float32],
    ck_rows: DeviceBuffer[.uint32],
    ck_tokens: DeviceBuffer[.int32],
    ck_slots: Int,
    seq_len: Int,
    batch: Int,
    max_slots: Int,
    num_drafts: Int,
    tokens_per_block: Int,
) raises:
    """A verify's forward conv launch (`CAPTURE_INPUT`, the window write
    deferred, SiLU applied) with `num_drafts` drafts a row, by the
    checkpoint kernel or, without `CHECKPOINT`, the plain one."""
    comptime KERNEL_SIZE = 4
    comptime CONV1D_BLOCK_DIM = 128
    var window_row_len = num_drafts + 1
    var qkv_tt = TileTensor(qkv, row_major(seq_len, CONV_DIM))
    var weight_tt = TileTensor(weight, row_major(CONV_DIM, KERNEL_SIZE))
    var pool_tt = TileTensor(
        pool, row_major(max_slots, CONV_DIM, KERNEL_SIZE - 1)
    )
    var slot_tt = TileTensor(slot, row_major(batch))
    var offsets_tt = TileTensor(offsets, row_major(batch + 1))
    var out_tt = TileTensor(conv_out, row_major(seq_len, CONV_DIM))
    var window_tt = TileTensor(
        window, row_major(batch * window_row_len, CONV_DIM)
    )
    var grid = (
        ceildiv(seq_len, tokens_per_block),
        ceildiv(CONV_DIM, CONV1D_BLOCK_DIM),
    )
    comptime if CHECKPOINT:
        var kernel = ctx.compile_function[
            gated_delta_conv1d_fwd_checkpoint_gpu[
                DType.float32,
                DType.float32,
                KERNEL_SIZE,
                CONV1D_BLOCK_DIM,
                False,
                qkv_tt.LayoutType,
                weight_tt.LayoutType,
                pool_tt.LayoutType,
                slot_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.LayoutType,
                qkv_tt.Engine,
                True,
                window_tt.LayoutType,
                True,
            ]
        ]()
        ctx.enqueue_function(
            kernel,
            Int32(batch),
            Int32(seq_len),
            Int32(CONV_DIM),
            Int32(tokens_per_block),
            Int32(window_row_len),
            Int32(num_drafts),
            qkv_tt,
            weight_tt,
            pool_tt,
            slot_tt,
            offsets_tt,
            out_tt,
            window_tt,
            Int32(ck_slots),
            ck_rows.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            ck_tokens.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            grid_dim=grid,
            block_dim=(CONV1D_BLOCK_DIM,),
        )
    else:
        var kernel = ctx.compile_function[
            gated_delta_conv1d_fwd_gpu[
                DType.float32,
                DType.float32,
                KERNEL_SIZE,
                CONV1D_BLOCK_DIM,
                False,
                qkv_tt.LayoutType,
                weight_tt.LayoutType,
                pool_tt.LayoutType,
                slot_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.LayoutType,
                qkv_tt.Engine,
                True,
                window_tt.LayoutType,
                True,
            ]
        ]()
        ctx.enqueue_function(
            kernel,
            Int32(batch),
            Int32(seq_len),
            Int32(CONV_DIM),
            Int32(tokens_per_block),
            Int32(window_row_len),
            Int32(num_drafts),
            qkv_tt,
            weight_tt,
            pool_tt,
            slot_tt,
            offsets_tt,
            out_tt,
            window_tt,
            grid_dim=grid,
            block_dim=(CONV1D_BLOCK_DIM,),
        )
    ctx.synchronize()


def _run_verify_checkpoint_case(
    lens: List[Int], tokens: List[Int], num_drafts: Int, tokens_per_block: Int
) raises:
    """Checks the verify's checkpoint conv against its plain conv.

    As `_run_checkpoint_case`, for the forward launch of a verify with
    `num_drafts` drafts a row: a row of at most `num_drafts + 1` tokens
    takes no checkpoint, and a longer one takes them only in its first
    `len - num_drafts` tokens. The output, the window copy and every slot
    but the used checkpoint slots must be the plain launch's bit for bit;
    each checkpoint slot must hold the window a plain conv over only row
    b's first t tokens leaves.
    """
    comptime KERNEL_SIZE = 4
    comptime CONV_DIM = 136
    comptime W = KERNEL_SIZE - 1
    var batch = len(lens)
    var ck_slots = len(tokens) // batch
    var max_slots = batch * (1 + ck_slots)
    var window_row_len = num_drafts + 1
    var seq_len = 0
    for n in lens:
        seq_len += n
    var n_in = seq_len * CONV_DIM
    var n_win = batch * window_row_len * CONV_DIM
    var n_pool = max_slots * CONV_DIM * W
    var slot_elems = CONV_DIM * W
    var n_ck = batch * ck_slots
    var ctx = DeviceContext()
    var qkv_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    rand[.float32](qkv_h.unsafe_ptr(), n_in, min=-4, max=4)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_DIM * KERNEL_SIZE
    )
    rand[.float32](weight_h.unsafe_ptr(), CONV_DIM * KERNEL_SIZE, min=-1, max=1)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    rand[.float32](pool_h.unsafe_ptr(), n_pool, min=-4, max=4)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    var offsets_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var ck_rows_h = ctx.enqueue_create_host_buffer[.uint32](n_ck)
    var ck_tokens_h = ctx.enqueue_create_host_buffer[.int32](n_ck)
    offsets_h[0] = 0
    for b in range(batch):
        slot_h[b] = UInt32(b)
        offsets_h[b + 1] = offsets_h[b] + UInt32(lens[b])
    for i in range(n_ck):
        ck_rows_h[i] = UInt32(batch + i)
        ck_tokens_h[i] = Int32(tokens[i])

    var qkv = ctx.enqueue_create_buffer[.float32](n_in)
    var weight = ctx.enqueue_create_buffer[.float32](CONV_DIM * KERNEL_SIZE)
    var pool_plain = ctx.enqueue_create_buffer[.float32](n_pool)
    var pool_ckpt = ctx.enqueue_create_buffer[.float32](n_pool)
    var slot = ctx.enqueue_create_buffer[.uint32](batch)
    var offsets = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var ck_rows = ctx.enqueue_create_buffer[.uint32](n_ck)
    var ck_tokens = ctx.enqueue_create_buffer[.int32](n_ck)
    var out_plain = ctx.enqueue_create_buffer[.float32](n_in)
    var out_ckpt = ctx.enqueue_create_buffer[.float32](n_in)
    var win_plain = ctx.enqueue_create_buffer[.float32](n_win)
    var win_ckpt = ctx.enqueue_create_buffer[.float32](n_win)
    ctx.enqueue_copy(qkv, qkv_h)
    ctx.enqueue_copy(weight, weight_h)
    ctx.enqueue_copy(pool_plain, pool_h)
    ctx.enqueue_copy(pool_ckpt, pool_h)
    ctx.enqueue_copy(slot, slot_h)
    ctx.enqueue_copy(offsets, offsets_h)
    ctx.enqueue_copy(ck_rows, ck_rows_h)
    ctx.enqueue_copy(ck_tokens, ck_tokens_h)
    win_plain.enqueue_fill(0)
    win_ckpt.enqueue_fill(0)
    ctx.synchronize()

    _launch_verify_conv[False, CONV_DIM](
        ctx,
        qkv,
        weight,
        pool_plain,
        slot,
        offsets,
        out_plain,
        win_plain,
        ck_rows,
        ck_tokens,
        ck_slots,
        seq_len,
        batch,
        max_slots,
        num_drafts,
        tokens_per_block,
    )
    _launch_verify_conv[True, CONV_DIM](
        ctx,
        qkv,
        weight,
        pool_ckpt,
        slot,
        offsets,
        out_ckpt,
        win_ckpt,
        ck_rows,
        ck_tokens,
        ck_slots,
        seq_len,
        batch,
        max_slots,
        num_drafts,
        tokens_per_block,
    )
    var out_plain_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    var out_ckpt_h = ctx.enqueue_create_host_buffer[.float32](n_in)
    var win_plain_h = ctx.enqueue_create_host_buffer[.float32](n_win)
    var win_ckpt_h = ctx.enqueue_create_host_buffer[.float32](n_win)
    var pool_plain_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    var pool_ckpt_h = ctx.enqueue_create_host_buffer[.float32](n_pool)
    ctx.enqueue_copy(out_plain_h, out_plain)
    ctx.enqueue_copy(out_ckpt_h, out_ckpt)
    ctx.enqueue_copy(win_plain_h, win_plain)
    ctx.enqueue_copy(win_ckpt_h, win_ckpt)
    ctx.enqueue_copy(pool_plain_h, pool_plain)
    ctx.enqueue_copy(pool_ckpt_h, pool_ckpt)
    ctx.synchronize()

    for i in range(n_in):
        assert_equal(out_ckpt_h[i], out_plain_h[i], "output " + String(i))
    for i in range(n_win):
        assert_equal(win_ckpt_h[i], win_plain_h[i], "window " + String(i))
    for s in range(max_slots):
        if s >= batch and tokens[s - batch] != -1:
            continue
        for i in range(s * slot_elems, (s + 1) * slot_elems):
            assert_equal(
                pool_ckpt_h[i], pool_plain_h[i], String("pool slot ", s)
            )
    var row_start = 0
    for b in range(batch):
        for c in range(ck_slots):
            var t = tokens[b * ck_slots + c]
            if t == -1:
                continue
            var ref_qkv = ctx.enqueue_create_buffer[.float32](t * CONV_DIM)
            var ref_pool = ctx.enqueue_create_buffer[.float32](slot_elems)
            var ref_slot = ctx.enqueue_create_buffer[.uint32](1)
            var ref_offsets = ctx.enqueue_create_buffer[.uint32](2)
            var ref_out = ctx.enqueue_create_buffer[.float32](t * CONV_DIM)
            var ref_slot_h = ctx.enqueue_create_host_buffer[.uint32](1)
            var ref_offsets_h = ctx.enqueue_create_host_buffer[.uint32](2)
            ref_slot_h[0] = 0
            ref_offsets_h[0] = 0
            ref_offsets_h[1] = UInt32(t)
            ctx.enqueue_copy(ref_slot, ref_slot_h)
            ctx.enqueue_copy(ref_offsets, ref_offsets_h)
            var ref_qkv_h = ctx.enqueue_create_host_buffer[.float32](
                t * CONV_DIM
            )
            for i in range(t * CONV_DIM):
                ref_qkv_h[i] = qkv_h[row_start * CONV_DIM + i]
            ctx.enqueue_copy(ref_qkv, ref_qkv_h)
            var init_h = ctx.enqueue_create_host_buffer[.float32](slot_elems)
            for i in range(slot_elems):
                init_h[i] = pool_h[b * slot_elems + i]
            ctx.enqueue_copy(ref_pool, init_h)
            ctx.synchronize()
            _launch_checkpoint_conv[False, CONV_DIM](
                ctx,
                ref_qkv,
                weight,
                ref_pool,
                ref_slot,
                ref_offsets,
                ref_out,
                ck_rows,
                ck_tokens,
                ck_slots,
                t,
                1,
                1,
                tokens_per_block,
            )
            var ref_pool_h = ctx.enqueue_create_host_buffer[.float32](
                slot_elems
            )
            ctx.enqueue_copy(ref_pool_h, ref_pool)
            ctx.synchronize()
            var off = (batch + b * ck_slots + c) * slot_elems
            for i in range(slot_elems):
                assert_equal(
                    pool_ckpt_h[off + i],
                    ref_pool_h[i],
                    String("row ", b, " checkpoint at ", t, ", element ", i),
                )
        row_start += lens[b]


def test_a_verify_checkpoints_only_its_prompt_rows() raises:
    """Three drafts: rows of the window length (4 tokens) take none; a row
    of 5 takes one only at its first token; a long row takes them up to
    `len - 3 - 1`, the last token a state keeps."""
    comptime K = 3
    var lens: List[Int] = [K + 1, K + 2, 40, K + 1, 300]
    var tokens: List[Int] = [
        -1,
        -1,
        1,
        -1,
        2,
        40 - K - 1,
        -1,
        -1,
        128,
        300 - K - 1,
    ]
    for tpb in [1, 4, CONV1D_TOKENS_PER_BLOCK]:
        _run_verify_checkpoint_case(lens, tokens, K, tpb)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
