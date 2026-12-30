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
"""Gated DeltaNet recurrence kernel for Qwen3.5: Pass 2 of two-pass prefill.

Implements the gated delta rule recurrence over a ragged (variable-length)
batch of sequences. This is Pass 2 of the prefill path; it consumes the
conv1d output produced by Pass 1 (gated_delta_conv1d_fwd).

The five steps of the gated delta rule at each token t for value-dim element
vd_i and value head h are:

  1. Apply per-head scalar decay to the entire state column:
       state_col[k]  ←  decay[t,h] * state_col[k]    for k in [0, KD)

  2. Compute kv_memory by taking the dot product of the decayed state column
     with the L2-normalised key vector (summing over the key_dim axis):
       kv_memory_vd_i  =  Σ_k  state_col[k] * key_normalised[t,h,k]

  3. Compute the delta correction using beta and the value residual:
       delta_correction_vd_i  =  beta[t,h] * (value[t,h,vd_i] - kv_memory_vd_i)

  4. Outer-product update of the state column with the key and delta:
       state_col[k]  ←  state_col[k]  +  key_normalised[t,h,k] * delta_correction_vd_i

  5. Read out the output by dotting the updated state with the scaled,
     L2-normalised query vector:
       output[t, h*VD + vd_i]  =  Σ_k  state_col[k] * query_scaled[t,h,k]

Thread mapping (GPU)
--------------------
One CTA owns one (batch_item, value_head); the block has VALUE_HEAD_DIM
threads. Thread `tid == vd_element` owns the KD-element state column

    state_col[k] = recurrent_state[slot_idx[batch_item], value_head, k, tid]

in registers as a `SIMD[.float32, KEY_HEAD_DIM]` and iterates over its
sequence sequentially. KEY_HEAD_DIM is a compile-time constant, so the state
column stays in registers across the whole sequence.

  Grid  : (batch_size * num_value_heads,) 1-D
  Block : (VALUE_HEAD_DIM,) 1-D

The per-token raw Q and K vectors for this value head's key head are loaded
once per block into shared memory (one element per thread, coalesced). Each
L2 norm is a warp shuffle plus a cross-warp combine through shared memory.
L2 normalisation and the 1/sqrt(KD) query scale are folded in as scalars
factored out of the KD reductions, so no normalised Q/K array is
materialised.

GQA (grouped query attention) is handled by computing the key head index as:
  key_head_idx = value_head_idx // heads_expansion_ratio

where heads_expansion_ratio = num_value_heads / num_key_heads is a runtime
integer, so no compile-time specialisation per model is required.

Tensor shapes
-------------
Inputs:
  qkv_conv_output    : [total_seq_len, conv_dim]              float32
      Conv1d output from Pass 1. Channel layout:
        Q: channels [0, key_dim)
        K: channels [key_dim, 2*key_dim)
        V: channels [2*key_dim, 2*key_dim + value_dim)
      where key_dim  = num_key_heads  * key_head_dim
            value_dim = num_value_heads * value_head_dim
            conv_dim  = key_dim * 2 + value_dim
  decay_per_token    : [total_seq_len, num_value_heads]        float32
      Per-token, per-head scalar decay factor (exp(-softplus) pre-applied).
  beta_per_token     : [total_seq_len, num_value_heads]        float32
      Per-token, per-head beta gate (sigmoid pre-applied).
  recurrent_state    : [max_slots, num_value_heads, key_head_dim, value_head_dim]
      Mutable recurrent-state pool. The kernel reads/writes slot
      `slot_idx[batch_item]` in place; all other slots are untouched.
      Pool dtype is independent of the working dtype, so the caller can
      keep per-token tensors at float32 while storing the pool at the
      model's native dtype (bfloat16).
  slot_idx           : [batch_size]                            uint32
      Pool slot index for each batch item.
  input_row_offsets  : [batch_size + 1]                        uint32
      Ragged offsets: sequence b spans flat indices
      [input_row_offsets[b], input_row_offsets[b+1]).

Outputs:
  recurrence_output  : [total_seq_len, value_dim]              float32
      Flat output for all tokens. Indexed as
      output[flat_t, value_head_idx * value_head_dim + vd_element_idx].
  (recurrent_state is mutated in place; there is no separate state-out
   tensor.)
"""

import std.math
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.primitives import warp
from max.gpu.primitives.grid_controls import (
    launch_dependent_grids,
    wait_on_dependent_grids,
)
from max.gpu.sync import barrier
from std.math import ceildiv, fma, rsqrt
from std.os import abort
from std.memory import unsafe_stack_allocation
from std.utils.static_tuple import StaticTuple
from layout import Idx, TensorEngine, TensorLayout, TileTensor, row_major
from state_space.mamba2_replay_fold import _layer_pointer


comptime _SharedF32 = Pointer[
    Float32, MutUnsafeUntrackedOrigin, address_space=.shared
]


@always_inline
def pdl_enter():
    """Waits for the grid before this one, before the kernel reads any operand.

    Every operand of these kernels (the conv output, the decay and beta, the
    offsets, the slot indices) can be the preceding grid's output, so nothing
    is read ahead of the wait. The launch carries `pdl_launch_attributes`.
    """
    wait_on_dependent_grids()


@always_inline
def pdl_exit():
    """Releases the dependent grid once this thread has issued its stores."""
    launch_dependent_grids()


@always_inline
def _gated_delta_token_step[
    KEY_HEAD_DIM: Int
](
    mut state_col: SIMD[.float32, KEY_HEAD_DIM],
    q_raw_s: _SharedF32,
    k_raw_s: _SharedF32,
    q_warp_sumsq_s: _SharedF32,
    k_warp_sumsq_s: _SharedF32,
    q_value: Float32,
    k_value: Float32,
    value_element: Float32,
    decay_value: Float32,
    beta_value: Float32,
    mut key_update_factor: Float32,
) -> Float32:
    """Advances one thread's state column over one token and returns its readout.

    Every thread of the block calls this once per token with its own element of
    the raw Q and K rows. Both recurrence kernels advance their state through
    this one function, which is what keeps them bit-identical.

    Parameters:
        KEY_HEAD_DIM: Compile-time key head dimension.

    Args:
        state_col: This thread's `KEY_HEAD_DIM`-element state column.
        q_raw_s: `KEY_HEAD_DIM` shared floats for the raw query row.
        k_raw_s: `KEY_HEAD_DIM` shared floats for the raw key row.
        q_warp_sumsq_s: One shared partial sum of squares per warp.
        k_warp_sumsq_s: One shared partial sum of squares per warp.
        q_value: This thread's raw query element.
        k_value: This thread's raw key element.
        value_element: This thread's value element.
        decay_value: The token's decay for this value head.
        beta_value: The token's beta gate for this value head.
        key_update_factor: Set to the factor the key row is scaled by in the
            state update, `beta * (v - kv_memory) / ||k||`.

    Returns:
        The readout for this thread's value element.
    """
    # TODO(bez): fold this inline sumsq block into `_gated_delta_norms`
    # next, so the decode and verify steps cannot drift apart.
    var tid = thread_idx.x
    q_raw_s.unsafe_offset(tid)[] = q_value
    k_raw_s.unsafe_offset(tid)[] = k_value

    comptime NUM_WARPS = ceildiv(KEY_HEAD_DIM, WARP_SIZE)
    # A head narrower than a warp leaves lanes unlaunched, which must not
    # join the shuffle.
    comptime REDUCE_LANES = min(KEY_HEAD_DIM, WARP_SIZE)
    var warp_q_sum = warp.lane_group_sum[num_lanes=REDUCE_LANES](
        q_value * q_value
    )
    var warp_k_sum = warp.lane_group_sum[num_lanes=REDUCE_LANES](
        k_value * k_value
    )
    if lane_id() == 0:
        q_warp_sumsq_s.unsafe_offset(warp_id())[] = warp_q_sum
        k_warp_sumsq_s.unsafe_offset(warp_id())[] = warp_k_sum
    barrier()
    var q_squared_sum = Float32(0.0)
    var key_squared_sum = Float32(0.0)
    comptime for w in range(NUM_WARPS):
        q_squared_sum = q_squared_sum + q_warp_sumsq_s.unsafe_offset(w)[]
        key_squared_sum = key_squared_sum + k_warp_sumsq_s.unsafe_offset(w)[]
    # Fold the 1/sqrt(KD) query scale into the query inverse-norm scalar.
    var query_scale = Float32(1.0) / std.math.sqrt(Float32(KEY_HEAD_DIM))
    var query_factor = rsqrt(q_squared_sum + Float32(1e-6)) * query_scale
    var key_inv_norm = rsqrt(key_squared_sum + Float32(1e-6))

    # Steps 1+2: kv_memory = key_inv_norm * Σ_k (decay·state_col[k]) · k_raw[k].
    # Scalar on purpose, since a full-width `k_raw` vector spills at the
    # 255-register cap.
    var kv_raw = Float32(0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        state_col[kd] = state_col[kd] * decay_value
        kv_raw = kv_raw + state_col[kd] * Float32(k_raw_s.unsafe_offset(kd)[])

    # Step 3: k_normalised[k]·delta = k_raw[k] · (key_inv_norm·delta).
    key_update_factor = (
        beta_value * (value_element - kv_raw * key_inv_norm) * key_inv_norm
    )

    # Steps 4+5: outer-product update, query readout. The `fma` pins the
    # rounding `gated_delta_state_fold_gpu` reproduces.
    var out_raw = Float32(0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        state_col[kd] = fma(
            Float32(k_raw_s.unsafe_offset(kd)[]),
            key_update_factor,
            state_col[kd],
        )
        out_raw = out_raw + state_col[kd] * Float32(q_raw_s.unsafe_offset(kd)[])

    # WAR: all reads of q_raw_s/k_raw_s must finish before the next token's
    # cooperative load overwrites them.
    barrier()
    return out_raw * query_factor


# ===----------------------------------------------------------------------=== #
# GPU Kernel
# ===----------------------------------------------------------------------=== #


comptime _I32Ptr = ImmPointer[Scalar[DType.int32], ImmAnyOrigin]
"""Device pointer to `[batch_size, C]` int32 checkpoint tokens."""
comptime _U32Ptr = ImmPointer[Scalar[DType.uint32], ImmAnyOrigin]
"""Device pointer to `[batch_size, C]` uint32 checkpoint rows."""


@always_inline
def _checkpoint_tokens_ok(
    tokens: _I32Ptr, row: Int, slots: Int, length: Int
) -> Bool:
    """Returns whether row `row`'s checkpoint tokens are well formed: each
    used slot `0 < t < length` and after the previous one, unused slots
    (-1) last."""
    var prev = 0
    var ended = False
    for c in range(slots):
        var t = Int(tokens.unsafe_load(row * slots + c))
        if t == -1:
            ended = True
            continue
        if ended or t <= prev or t >= length:
            return False
        prev = t
    return True


@always_inline
def _gated_delta_recurrence_fwd_body[
    work_dtype: DType,  # for qkv/decay/beta/recurrence_output (fp32)
    state_dtype: DType,  # for the recurrent_state pool (bf16)
    KEY_HEAD_DIM: Int,  # key_head_dim, compile-time (e.g. 128 for Qwen3.5)
    VALUE_HEAD_DIM: Int,  # value_head_dim, compile-time (e.g. 128 for Qwen3.5)
    recurrence_output_LT: TensorLayout,
    qkv_conv_output_LT: TensorLayout,
    decay_per_token_LT: TensorLayout,
    beta_per_token_LT: TensorLayout,
    recurrent_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    Engine: TensorEngine,
    CHECKPOINT: Bool,
](
    batch_size: Int32,
    num_value_heads: Int32,  # nv
    num_key_heads: Int32,  # nk; heads_expansion_ratio = nv / nk
    key_dim: Int32,  # num_key_heads * key_head_dim
    recurrence_output: TileTensor[
        work_dtype,
        recurrence_output_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    qkv_conv_output: TileTensor[
        work_dtype, qkv_conv_output_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    decay_per_token: TileTensor[
        work_dtype, decay_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    beta_per_token: TileTensor[
        work_dtype, beta_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    checkpoint_slots: Int32,
    checkpoint_rows: Optional[_U32Ptr],
    checkpoint_tokens: Optional[_I32Ptr],
):
    """The body of `gated_delta_recurrence_fwd_gpu` and
    `gated_delta_recurrence_fwd_checkpoint_gpu`; the checkpoint operands are
    read only under `CHECKPOINT`.

    GPU kernel: slot-indexed gated delta rule recurrence, one CTA per head.

    One CTA owns one (batch_item, value_head); thread `tid == vd_element` owns
    the KD-element state column ``recurrent_state[slot, value_head, :, tid]`` in
    registers for the whole sequence. The per-token raw Q/K for this value
    head's key head are staged once per block in shared memory (one element per
    thread, coalesced) so the KD reductions read them from shared memory rather
    than every vd-thread re-reading the same KD elements from global memory;
    L2 normalisation and the 1/sqrt(KD) query scale are folded in as scalars
    factored out of the reductions.

    Parameters:
        work_dtype: `DType` for the per-token input and output tensors
            (`qkv_conv_output`, `decay_per_token`, `beta_per_token`,
            `recurrence_output`), `float32`.
        state_dtype: `DType` for the `recurrent_state` pool (`bfloat16`).
        KEY_HEAD_DIM: Compile-time key head dimension (e.g. 128 for
            Qwen3.5).
        VALUE_HEAD_DIM: Compile-time value head dimension; must equal
            `KEY_HEAD_DIM`.
        recurrence_output_LT: `TensorLayout` for `recurrence_output`.
        qkv_conv_output_LT: `TensorLayout` for `qkv_conv_output`.
        decay_per_token_LT: `TensorLayout` for `decay_per_token`.
        beta_per_token_LT: `TensorLayout` for `beta_per_token`.
        recurrent_state_LT: `TensorLayout` for `recurrent_state`.
        slot_idx_LT: `TensorLayout` for `slot_idx`.
        input_row_offsets_LT: `TensorLayout` for
            `input_row_offsets`.
        Engine: Engine shared by all tile operands.
        CHECKPOINT: Whether to write the checkpoint states.

    Args:
        batch_size: Number of sequences in the ragged batch.
        num_value_heads: Number of value heads (`nv`).
        num_key_heads: Number of key heads (`nk`); the GQA expansion
            ratio is `num_value_heads / num_key_heads`.
        key_dim: Total key dimension, equal to
            `num_key_heads * KEY_HEAD_DIM`.
        recurrence_output: Flat output of shape
            `[total_seq_len, value_dim]` holding the recurrence result
            for every token.
        recurrent_state: Mutable state pool of shape
            `[max_slots, num_value_heads, KEY_HEAD_DIM, VALUE_HEAD_DIM]`;
            the kernel reads and writes slot `slot_idx[batch_item]` in
            place.
        slot_idx: Pool slot index for each batch item, shape
            `[batch_size]`, `uint32`.
        qkv_conv_output: Conv1d output from Pass 1, shape
            `[total_seq_len, conv_dim]`, with Q in channels
            `[0, key_dim)`, K in `[key_dim, 2*key_dim)`, V in
            `[2*key_dim, 2*key_dim + value_dim)`.
        decay_per_token: Per-token per-head scalar decay factor, shape
            `[total_seq_len, num_value_heads]`.
        beta_per_token: Per-token per-head beta gate, shape
            `[total_seq_len, num_value_heads]`.
        input_row_offsets: Ragged offsets of shape `[batch_size + 1]`;
            sequence `b` spans flat indices
            `[input_row_offsets[b], input_row_offsets[b+1])`.
        checkpoint_slots: Checkpoints a row can take, `C`.
        checkpoint_rows: `[batch_size, C]` pool rows that take them;
            read only under `CHECKPOINT`.
        checkpoint_tokens: `[batch_size, C]` token offsets, -1 for none;
            read only under `CHECKPOINT`.
    """
    var _num_value_heads = Int(num_value_heads)
    var _key_dim = Int(key_dim)
    comptime assert (
        KEY_HEAD_DIM == VALUE_HEAD_DIM
    ), "gated_delta_recurrence_fwd_gpu requires KEY_HEAD_DIM == VALUE_HEAD_DIM"

    pdl_enter()

    var tid = thread_idx.x
    var block = block_idx.x

    # ── block -> (batch_item, value_head) ───────────────────────────────────
    var batch_item_idx, value_head_idx = divmod(block, _num_value_heads)
    if batch_item_idx >= Int(batch_size):
        return

    var _checkpoint_slots = Int(checkpoint_slots)
    var checkpoint_index = 0
    var checkpoint_next = -1
    comptime if CHECKPOINT:
        var length = Int(input_row_offsets[batch_item_idx + 1]) - Int(
            input_row_offsets[batch_item_idx]
        )
        # Every head of the row checks it, so no requested checkpoint goes
        # unwritten silently, whichever block runs first.
        if not _checkpoint_tokens_ok(
            checkpoint_tokens.value(),
            batch_item_idx,
            _checkpoint_slots,
            length,
        ):
            if thread_idx.x == 0:
                print(
                    "gated_delta_recurrence_fwd: row ",
                    batch_item_idx,
                    " of ",
                    length,
                    (
                        " tokens asks for a checkpoint outside it, or out"
                        " of order; first t = "
                    ),
                    checkpoint_tokens.value().unsafe_load(
                        batch_item_idx * _checkpoint_slots
                    ),
                    sep="",
                )
            abort()
        if _checkpoint_slots > 0:
            checkpoint_next = Int(
                checkpoint_tokens.value().unsafe_load(
                    batch_item_idx * _checkpoint_slots
                )
            )

    # GQA: map value head to key head.
    var key_head_idx = value_head_idx // (
        _num_value_heads // Int(num_key_heads)
    )

    # Read the pool slot for this batch item exactly once. The caller
    # (`GatedDeltaNetStateCache.claim`) guarantees `slot < max_slots`.
    var slot = Int(slot_idx[batch_item_idx])

    @__address_space(.shared)
    var q_raw_s_storage = Array[Float32, KEY_HEAD_DIM](uninitialized=True)
    var q_raw_s = q_raw_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    @__address_space(.shared)
    var k_raw_s_storage = Array[Float32, KEY_HEAD_DIM](uninitialized=True)
    var k_raw_s = k_raw_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    comptime NUM_WARPS = ceildiv(KEY_HEAD_DIM, WARP_SIZE)
    @__address_space(.shared)
    var q_warp_sumsq_s_storage = Array[Float32, NUM_WARPS](uninitialized=True)
    var q_warp_sumsq_s = q_warp_sumsq_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    @__address_space(.shared)
    var k_warp_sumsq_s_storage = Array[Float32, NUM_WARPS](uninitialized=True)
    var k_warp_sumsq_s = k_warp_sumsq_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # ── Load this thread's KD-element state column from pool[slot, ...] ──────
    var state_col = SIMD[.float32, KEY_HEAD_DIM](0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        state_col[kd] = Float32(
            recurrent_state.load[width=1]((slot, value_head_idx, kd, tid))
        )

    var sequence_start_flat_idx = Int(input_row_offsets[batch_item_idx])
    var sequence_end_flat_idx = Int(input_row_offsets[batch_item_idx + 1])

    var query_channel = key_head_idx * KEY_HEAD_DIM + tid
    var key_channel = _key_dim + key_head_idx * KEY_HEAD_DIM + tid
    var value_channel = 2 * _key_dim + value_head_idx * VALUE_HEAD_DIM + tid

    for flat_token_idx in range(sequence_start_flat_idx, sequence_end_flat_idx):
        var key_update_factor = Float32(0.0)
        var output_value = _gated_delta_token_step(
            state_col,
            q_raw_s,
            k_raw_s,
            q_warp_sumsq_s,
            k_warp_sumsq_s,
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, query_channel))
            ),
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, key_channel))
            ),
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, value_channel))
            ),
            Float32(
                decay_per_token.load[width=1]((flat_token_idx, value_head_idx))
            ),
            Float32(
                beta_per_token.load[width=1]((flat_token_idx, value_head_idx))
            ),
            key_update_factor,
        )
        recurrence_output.store(
            (flat_token_idx, value_head_idx * VALUE_HEAD_DIM + tid),
            Scalar[work_dtype](output_value),
        )
        comptime if CHECKPOINT:
            # The state after the row's first `t` tokens, rounded to the
            # pool dtype as the final write below rounds it.
            if flat_token_idx + 1 - sequence_start_flat_idx == checkpoint_next:
                var checkpoint_row = Int(
                    checkpoint_rows.value().unsafe_load(
                        batch_item_idx * _checkpoint_slots + checkpoint_index
                    )
                )
                # The walk goes on from what a call resumed from the
                # checkpoint loads, so it reproduces a call cut here.
                comptime for kd in range(KEY_HEAD_DIM):
                    var stored = Scalar[state_dtype](state_col[kd])
                    recurrent_state.store(
                        (checkpoint_row, value_head_idx, kd, tid), stored
                    )
                    state_col[kd] = Float32(stored)
                checkpoint_index += 1
                checkpoint_next = -1
                if checkpoint_index < _checkpoint_slots:
                    checkpoint_next = Int(
                        checkpoint_tokens.value().unsafe_load(
                            batch_item_idx * _checkpoint_slots
                            + checkpoint_index
                        )
                    )

    # ── Write final state column back into pool[slot, ...] ──────────────────
    # Reread the slot, so the compiler cannot reuse the load-time address of
    # each state row and keep all KEY_HEAD_DIM of them live across the loop.
    var final_slot = Int(slot_idx[batch_item_idx])
    comptime for kd in range(KEY_HEAD_DIM):
        recurrent_state.store(
            (final_slot, value_head_idx, kd, tid),
            Scalar[state_dtype](state_col[kd]),
        )

    pdl_exit()


# Without a declared block size, the AMD backend assumes 1024 threads and
# spills the 128-float state column to scratch.
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(VALUE_HEAD_DIM))
)
def gated_delta_recurrence_fwd_gpu[
    work_dtype: DType,
    state_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    recurrence_output_LT: TensorLayout,
    qkv_conv_output_LT: TensorLayout,
    decay_per_token_LT: TensorLayout,
    beta_per_token_LT: TensorLayout,
    recurrent_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    Engine: TensorEngine,
](
    batch_size: Int32,
    num_value_heads: Int32,
    num_key_heads: Int32,
    key_dim: Int32,
    recurrence_output: TileTensor[
        work_dtype,
        recurrence_output_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    qkv_conv_output: TileTensor[
        work_dtype, qkv_conv_output_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    decay_per_token: TileTensor[
        work_dtype, decay_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    beta_per_token: TileTensor[
        work_dtype, beta_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """GPU kernel: slot-indexed gated delta rule recurrence, one CTA per
    `(batch_item, value_head)`; see `_gated_delta_recurrence_fwd_body`."""
    _gated_delta_recurrence_fwd_body[
        work_dtype,
        state_dtype,
        KEY_HEAD_DIM,
        VALUE_HEAD_DIM,
        recurrence_output_LT,
        qkv_conv_output_LT,
        decay_per_token_LT,
        beta_per_token_LT,
        recurrent_state_LT,
        slot_idx_LT,
        input_row_offsets_LT,
        Engine,
        False,
    ](
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        recurrence_output,
        recurrent_state,
        slot_idx,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        input_row_offsets,
        0,
        None,
        None,
    )


# Without a declared block size, the AMD backend assumes 1024 threads and
# spills the 128-float state column to scratch.
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(VALUE_HEAD_DIM))
)
def gated_delta_recurrence_fwd_checkpoint_gpu[
    work_dtype: DType,
    state_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    recurrence_output_LT: TensorLayout,
    qkv_conv_output_LT: TensorLayout,
    decay_per_token_LT: TensorLayout,
    beta_per_token_LT: TensorLayout,
    recurrent_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    Engine: TensorEngine,
](
    batch_size: Int32,
    num_value_heads: Int32,
    num_key_heads: Int32,
    key_dim: Int32,
    recurrence_output: TileTensor[
        work_dtype,
        recurrence_output_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    qkv_conv_output: TileTensor[
        work_dtype, qkv_conv_output_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    decay_per_token: TileTensor[
        work_dtype, decay_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    beta_per_token: TileTensor[
        work_dtype, beta_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    checkpoint_slots: Int32,
    checkpoint_rows: _U32Ptr,
    checkpoint_tokens: _I32Ptr,
):
    """`gated_delta_recurrence_fwd_gpu` that also writes checkpoint states.

    For each of row b's `checkpoint_slots` slots c with `t =
    checkpoint_tokens[b, c]` not -1, pool slot `checkpoint_rows[b, c]` gets
    the row's state after its first `t` tokens in this call, rounded to the
    pool dtype as the final state is: what a call that ended at `t` would
    leave. Used slots come first, in ascending `t`, each `0 < t < len_b`;
    the kernel traps otherwise. The walk goes on from the rounded state, so
    past a checkpoint the outputs and the row's final state are those of a
    call cut there and resumed from it; before it, and for rows that take
    none, they are `gated_delta_recurrence_fwd_gpu`'s. A checkpoint slot
    must be no row's `slot_idx` slot, nor another checkpoint's slot. Both
    operands are `[batch_size, checkpoint_slots]`, dense.
    """
    _gated_delta_recurrence_fwd_body[
        work_dtype,
        state_dtype,
        KEY_HEAD_DIM,
        VALUE_HEAD_DIM,
        recurrence_output_LT,
        qkv_conv_output_LT,
        decay_per_token_LT,
        beta_per_token_LT,
        recurrent_state_LT,
        slot_idx_LT,
        input_row_offsets_LT,
        Engine,
        True,
    ](
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        recurrence_output,
        recurrent_state,
        slot_idx,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        input_row_offsets,
        checkpoint_slots,
        checkpoint_rows,
        checkpoint_tokens,
    )


# ===----------------------------------------------------------------------=== #
# Speculative verify: ring capture + commit-time fold
# ===----------------------------------------------------------------------=== #
#
# A verify advances the recurrence over every drafted position, but only the
# accepted prefix may be kept. `gated_delta_recurrence_verify_ring_gpu` runs
# the verify from the live pool and records, per token of a row the ring
# holds, the decay, the raw key and the delta factor its update consumed.
# `gated_delta_state_fold_gpu` then applies the accepted records to the live
# pool, for every layer in one launch. A row longer than one token and its
# drafts records nothing; the verify commits its state at the row's last real
# token, so the caller plans no fold for it.
#
# The ring is addressed like the state pool, a `[rows, ...]` buffer plus a
# per-request row index. A ring row is `[num_key_heads, RING_LEN,
# record_stride]`, one record per key head and window position, laid out by
# `gated_delta_ring_record_elements`. A record is written at the token's position in the
# window, so a ring holds one window and the caller must fold after every
# verify.


@always_inline
def gated_delta_ring_record_elements[
    KEY_HEAD_DIM: Int, VALUE_HEAD_DIM: Int
](group_size: Int) -> Int:
    """Returns the elements one ring record holds, before any padding.

    The record for a key head at one window position holds, in order, the
    token's raw key, one `VALUE_HEAD_DIM` row of delta factors per value head
    of the key head's GQA group, and one decay per value head of the group.
    A ring's `record_stride` is at least this.

    Parameters:
        KEY_HEAD_DIM: Compile-time key head dimension.
        VALUE_HEAD_DIM: Compile-time value head dimension.

    Args:
        group_size: Value heads per key head.

    Returns:
        The record's element count.
    """
    return KEY_HEAD_DIM + group_size * (VALUE_HEAD_DIM + 1)


@always_inline
def _ring_delta_offset[
    KEY_HEAD_DIM: Int, VALUE_HEAD_DIM: Int
](group_head: Int) -> Int:
    return KEY_HEAD_DIM + group_head * VALUE_HEAD_DIM


@always_inline
def _ring_decay_offset[
    KEY_HEAD_DIM: Int, VALUE_HEAD_DIM: Int
](group_size: Int, group_head: Int) -> Int:
    return KEY_HEAD_DIM + group_size * VALUE_HEAD_DIM + group_head


def gated_delta_recurrence_verify_ring_gpu[
    work_dtype: DType,
    state_dtype: DType,
    ring_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    RING_LEN: Int,
    recurrence_output_LT: TensorLayout,
    qkv_conv_output_LT: TensorLayout,
    decay_per_token_LT: TensorLayout,
    beta_per_token_LT: TensorLayout,
    recurrent_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    ring_LT: TensorLayout,
    ring_slot_idx_LT: TensorLayout,
    Engine: TensorEngine,
    RECORDS_ONLY: Bool = False,
    SKIP_LONG_ROWS: Bool = False,
](
    batch_size: Int32,
    num_value_heads: Int32,
    num_key_heads: Int32,
    key_dim: Int32,
    num_draft_tokens: Int32,
    recurrence_output: TileTensor[
        work_dtype,
        recurrence_output_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    qkv_conv_output: TileTensor[
        work_dtype, qkv_conv_output_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    decay_per_token: TileTensor[
        work_dtype, decay_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    beta_per_token: TileTensor[
        work_dtype, beta_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring: TileTensor[
        ring_dtype, ring_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring_slot_idx: TileTensor[
        .uint32, ring_slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """GPU kernel: runs the gated delta recurrence over a verify window,
    recording a ring for the rows the window holds.

    Produces the same `recurrence_output` as `gated_delta_recurrence_fwd_gpu`
    and leaves `recurrent_state` unchanged. Each token of a recorded row
    writes the record `gated_delta_state_fold_gpu` needs to advance the state
    over it.

    A row longer than one token and its drafts records nothing and commits
    itself: the walk stores the state it holds at the row's last real token,
    the one before the `num_draft_tokens` drafts every verify window ends
    with, so the fold the caller plans for such a row is zero. The op
    rejects a draft width of `RING_LEN` or more, so a long row always has
    that token. Committing inside the walk leaves the state column live no
    further than the loop carries it; an exit writeback held it to the exit
    and cost the recording path about 30% of its time in spills
    (MXSERV-555).

    With `RECORDS_ONLY` the commit is compiled out and a longer row trips
    the kernel's safe assert instead. The op launches it when every row is
    one token and its drafts, which keeps the commit's conditional store off
    the decode verify's hot loop.

    With `SKIP_LONG_ROWS` a longer row writes zeros over its outputs and
    nothing else, and the other rows run the `RECORDS_ONLY` code. A caller
    that runs the long rows through a chunked forward launches it, so no
    state is written.

    Parameters:
        work_dtype: `DType` of the per-token input and output tensors.
        state_dtype: `DType` of the `recurrent_state` pool.
        ring_dtype: `DType` of the ring pool. The fold is bit-exact against a
            forward over the accepted prefix only for `float32`.
        KEY_HEAD_DIM: Compile-time key head dimension.
        VALUE_HEAD_DIM: Compile-time value head dimension, equal to
            `KEY_HEAD_DIM`.
        RING_LEN: Compile-time record capacity of one ring row.
        recurrence_output_LT: `TensorLayout` for `recurrence_output`.
        qkv_conv_output_LT: `TensorLayout` for `qkv_conv_output`.
        decay_per_token_LT: `TensorLayout` for `decay_per_token`.
        beta_per_token_LT: `TensorLayout` for `beta_per_token`.
        recurrent_state_LT: `TensorLayout` for `recurrent_state`.
        slot_idx_LT: `TensorLayout` for `slot_idx`.
        input_row_offsets_LT: `TensorLayout` for `input_row_offsets`.
        ring_LT: `TensorLayout` for `ring`.
        ring_slot_idx_LT: `TensorLayout` for `ring_slot_idx`.
        Engine: Engine shared by all tile operands.
        RECORDS_ONLY: Compile-time contract that every row is one token and
            its drafts; the long-row commit is compiled out.
        SKIP_LONG_ROWS: Compile-time: a longer row is the caller's; its
            outputs are zeroed and its state is left alone.
    Args:
        batch_size: Number of sequences in the ragged batch.
        num_value_heads: Number of value heads (`nv`).
        num_key_heads: Number of key heads (`nk`).
        key_dim: `num_key_heads * key_head_dim`.
        num_draft_tokens: Draft width `K` the verify rides every row with;
            only a longer row reads it.
        recurrence_output: `[total_seq_len, value_dim]` readout, written for
            every token of the window.
        recurrent_state: `[max_slots, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM]` dense
            live pool, written once for a longer row, at that row's last real
            token.
        slot_idx: `[batch_size]` live pool row per batch item.
        qkv_conv_output: `[total_seq_len, conv_dim]` conv output.
        decay_per_token: `[total_seq_len, nv]` per-token decay.
        beta_per_token: `[total_seq_len, nv]` per-token beta gate.
        input_row_offsets: `[batch_size + 1]` ragged offsets.
        ring: `[ring_rows, nk, RING_LEN, record_stride]` ring pool, where
            `record_stride` is at least
            `gated_delta_ring_record_elements(nv // nk)`.
        ring_slot_idx: `[batch_size]` ring row per batch item.
    """
    var _num_value_heads = Int(num_value_heads)
    var _key_dim = Int(key_dim)
    comptime assert KEY_HEAD_DIM == VALUE_HEAD_DIM, (
        "gated_delta_recurrence_verify_ring_gpu requires KEY_HEAD_DIM =="
        " VALUE_HEAD_DIM"
    )

    pdl_enter()

    var tid = thread_idx.x
    var block = block_idx.x

    var batch_item_idx, value_head_idx = divmod(block, _num_value_heads)
    if batch_item_idx >= Int(batch_size):
        return

    var group_size = _num_value_heads // Int(num_key_heads)
    var key_head_idx = value_head_idx // group_size
    var group_head = value_head_idx % group_size
    # One value head per GQA group writes the shared raw key.
    var writes_ring_key = group_head == 0

    comptime if SKIP_LONG_ROWS:
        var row_start = Int(input_row_offsets[batch_item_idx])
        var row_length = Int(input_row_offsets[batch_item_idx + 1]) - row_start
        if row_length > Int(num_draft_tokens) + 1:
            # Zeros keep a quantized consumer's scales finite; the chunk op
            # writes the long rows over them.
            for position in range(row_length):
                recurrence_output.store(
                    (
                        row_start + position,
                        value_head_idx * VALUE_HEAD_DIM + tid,
                    ),
                    Scalar[work_dtype](0),
                )
            return
    comptime records_only = RECORDS_ONLY or SKIP_LONG_ROWS

    var slot = Int(slot_idx[batch_item_idx])
    var ring_row = Int(ring_slot_idx[batch_item_idx])

    @__address_space(.shared)
    var q_raw_s_storage = Array[Float32, KEY_HEAD_DIM](uninitialized=True)
    var q_raw_s = q_raw_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    @__address_space(.shared)
    var k_raw_s_storage = Array[Float32, KEY_HEAD_DIM](uninitialized=True)
    var k_raw_s = k_raw_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    comptime NUM_WARPS = ceildiv(KEY_HEAD_DIM, WARP_SIZE)
    @__address_space(.shared)
    var q_warp_sumsq_s_storage = Array[Float32, NUM_WARPS](uninitialized=True)
    var q_warp_sumsq_s = q_warp_sumsq_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    @__address_space(.shared)
    var k_warp_sumsq_s_storage = Array[Float32, NUM_WARPS](uninitialized=True)
    var k_warp_sumsq_s = k_warp_sumsq_s_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var state_col = SIMD[.float32, KEY_HEAD_DIM](0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        state_col[kd] = Float32(
            recurrent_state.load[width=1]((slot, value_head_idx, kd, tid))
        )

    var ring_delta_offset = (
        _ring_delta_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](group_head) + tid
    )
    var ring_decay_offset = _ring_decay_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](
        group_size, group_head
    )

    var sequence_start_flat_idx = Int(input_row_offsets[batch_item_idx])
    var sequence_length = (
        Int(input_row_offsets[batch_item_idx + 1]) - sequence_start_flat_idx
    )
    # Block-uniform, since a CTA covers one batch item.
    var records = sequence_length <= Int(num_draft_tokens) + 1
    # A row the window cannot hold commits at its last real token, the one
    # before the drafts every verify window ends with.
    var commit_position = sequence_length - Int(num_draft_tokens) - 1
    comptime if records_only:
        debug_assert[assert_mode="safe"](
            records,
            "gated_delta_recurrence_verify_ring_gpu[RECORDS_ONLY]: row ",
            batch_item_idx,
            " has ",
            sequence_length,
            " tokens, exceeding the window of ",
            Int(num_draft_tokens) + 1,
        )
    else:
        if not records:
            debug_assert[assert_mode="safe"](
                commit_position >= 0,
                "gated_delta_recurrence_verify_ring_gpu: row ",
                batch_item_idx,
                " has ",
                sequence_length,
                " tokens but carries ",
                Int(num_draft_tokens),
                " drafts, so it has no real token to commit before them",
            )

    var query_channel = key_head_idx * KEY_HEAD_DIM + tid
    var key_channel = _key_dim + key_head_idx * KEY_HEAD_DIM + tid
    var value_channel = 2 * _key_dim + value_head_idx * VALUE_HEAD_DIM + tid

    for position in range(sequence_length):
        var flat_token_idx = sequence_start_flat_idx + position
        var k_value = Float32(
            qkv_conv_output.load[width=1]((flat_token_idx, key_channel))
        )
        var decay_value = Float32(
            decay_per_token.load[width=1]((flat_token_idx, value_head_idx))
        )
        var key_update_factor = Float32(0.0)
        var output_value = _gated_delta_token_step(
            state_col,
            q_raw_s,
            k_raw_s,
            q_warp_sumsq_s,
            k_warp_sumsq_s,
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, query_channel))
            ),
            k_value,
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, value_channel))
            ),
            decay_value,
            Float32(
                beta_per_token.load[width=1]((flat_token_idx, value_head_idx))
            ),
            key_update_factor,
        )
        recurrence_output.store(
            (flat_token_idx, value_head_idx * VALUE_HEAD_DIM + tid),
            Scalar[work_dtype](output_value),
        )

        comptime if not records_only:
            if not records and position == commit_position:
                comptime for kd in range(KEY_HEAD_DIM):
                    recurrent_state.store(
                        (slot, value_head_idx, kd, tid),
                        Scalar[state_dtype](state_col[kd]),
                    )

        if records:
            ring.store(
                (ring_row, key_head_idx, position, ring_delta_offset),
                Scalar[ring_dtype](key_update_factor),
            )
            if tid == 0:
                ring.store(
                    (ring_row, key_head_idx, position, ring_decay_offset),
                    Scalar[ring_dtype](decay_value),
                )
            if writes_ring_key:
                ring.store(
                    (ring_row, key_head_idx, position, tid),
                    Scalar[ring_dtype](k_value),
                )

    pdl_exit()


@always_inline
def _gated_delta_norms[
    KEY_HEAD_DIM: Int
](
    q_raw_s: _SharedF32,
    k_raw_s: _SharedF32,
    q_warp_sumsq_s: _SharedF32,
    k_warp_sumsq_s: _SharedF32,
    q_value: Float32,
    k_value: Float32,
) -> Tuple[Float32, Float32]:
    """Stages the raw Q/K rows and returns the query and key inverse norms.

    The sum-of-squares reduction order is pinned: the v2 step shares this
    one reduction, and the v1 step's inline copy is the recorded fold-in.

    Parameters:
        KEY_HEAD_DIM: Compile-time key head dimension.

    Args:
        q_raw_s: `KEY_HEAD_DIM` shared floats for the raw query row.
        k_raw_s: `KEY_HEAD_DIM` shared floats for the raw key row.
        q_warp_sumsq_s: One shared partial sum of squares per warp.
        k_warp_sumsq_s: One shared partial sum of squares per warp.
        q_value: This thread's raw query element.
        k_value: This thread's raw key element.

    Returns:
        The query factor (inverse norm with the 1/sqrt(KD) scale folded
        in) and the key inverse norm.
    """
    var tid = thread_idx.x
    q_raw_s.unsafe_offset(tid)[] = q_value
    k_raw_s.unsafe_offset(tid)[] = k_value

    comptime NUM_WARPS = ceildiv(KEY_HEAD_DIM, WARP_SIZE)
    # A head narrower than a warp leaves lanes unlaunched, which must not
    # join the shuffle.
    comptime REDUCE_LANES = min(KEY_HEAD_DIM, WARP_SIZE)
    var warp_q_sum = warp.lane_group_sum[num_lanes=REDUCE_LANES](
        q_value * q_value
    )
    var warp_k_sum = warp.lane_group_sum[num_lanes=REDUCE_LANES](
        k_value * k_value
    )
    if lane_id() == 0:
        q_warp_sumsq_s.unsafe_offset(warp_id())[] = warp_q_sum
        k_warp_sumsq_s.unsafe_offset(warp_id())[] = warp_k_sum
    barrier()
    var q_squared_sum = Float32(0.0)
    var key_squared_sum = Float32(0.0)
    comptime for w in range(NUM_WARPS):
        q_squared_sum = q_squared_sum + q_warp_sumsq_s.unsafe_offset(w)[]
        key_squared_sum = key_squared_sum + k_warp_sumsq_s.unsafe_offset(w)[]
    # Fold the 1/sqrt(KD) query scale into the query inverse-norm scalar.
    var query_scale = Float32(1.0) / std.math.sqrt(Float32(KEY_HEAD_DIM))
    var query_factor = rsqrt(q_squared_sum + Float32(1e-6)) * query_scale
    var key_inv_norm = rsqrt(key_squared_sum + Float32(1e-6))
    return (query_factor, key_inv_norm)


@always_inline
def _gated_delta_token_step_v2[
    KEY_HEAD_DIM: Int,
    STATE_TILE: Int,
](
    mut state_col: SIMD[.float32, KEY_HEAD_DIM],
    q_raw_s: _SharedF32,
    k_raw_s: _SharedF32,
    q_warp_sumsq_s: _SharedF32,
    k_warp_sumsq_s: _SharedF32,
    q_value: Float32,
    k_value: Float32,
    value_element: Float32,
    decay_value: Float32,
    beta_value: Float32,
    mut key_update_factor: Float32,
) -> Float32:
    """Advances one thread's state column over one token, elementwise part
    vectorized.

    Same bits as `_gated_delta_token_step`: the decay multiply and the
    `fma` update run per lane with the scalar form's rounding, and the
    two serial reductions stay scalar in key-dim order.

    Parameters:
        KEY_HEAD_DIM: Compile-time key head dimension.
        STATE_TILE: Key-dim elements per vectorized `fma`.

    Args:
        state_col: This thread's `KEY_HEAD_DIM`-element state column, in
            registers.
        q_raw_s: `KEY_HEAD_DIM` shared floats for the raw query row.
        k_raw_s: `KEY_HEAD_DIM` shared floats for the raw key row.
        q_warp_sumsq_s: One shared partial sum of squares per warp.
        k_warp_sumsq_s: One shared partial sum of squares per warp.
        q_value: This thread's raw query element.
        k_value: This thread's raw key element.
        value_element: This thread's value element.
        decay_value: The token's decay for this value head.
        beta_value: The token's beta gate for this value head.
        key_update_factor: Set to the factor the key row is scaled by in
            the state update, `beta * (v - kv_memory) / ||k||`.

    Returns:
        The readout for this thread's value element.
    """
    var query_factor, key_inv_norm = _gated_delta_norms[KEY_HEAD_DIM](
        q_raw_s, k_raw_s, q_warp_sumsq_s, k_warp_sumsq_s, q_value, k_value
    )

    # Steps 1+2: kv_memory = key_inv_norm * sum_k (decay*state_col[k]) * k_raw[k].
    # Volatile shared reads stop the row hoist that capped v1 at 255 regs.
    state_col = state_col * decay_value
    var kv_raw = Float32(0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        kv_raw = kv_raw + state_col[kd] * _shared_volatile_load[kd](k_raw_s)

    # Step 3: k_normalised[k]·delta = k_raw[k] · (key_inv_norm·delta).
    key_update_factor = (
        beta_value * (value_element - kv_raw * key_inv_norm) * key_inv_norm
    )

    # Steps 4+5: outer-product update, query readout. The `fma` pins the
    # rounding `gated_delta_state_fold_gpu` reproduces.
    var out_raw = Float32(0.0)
    comptime for tile in range(KEY_HEAD_DIM // STATE_TILE):
        comptime base = tile * STATE_TILE
        var state_tile = state_col.slice[STATE_TILE, offset=base]()
        state_tile = fma(
            _shared_row_slice[STATE_TILE, base](k_raw_s),
            SIMD[.float32, STATE_TILE](key_update_factor),
            state_tile,
        )
        state_col = state_col.insert[offset=base](state_tile)
        comptime for i in range(STATE_TILE):
            out_raw = out_raw + state_tile[i] * _shared_volatile_load[base + i](
                q_raw_s
            )

    # WAR: all reads of q_raw_s/k_raw_s must finish before the next token's
    # cooperative load overwrites them.
    barrier()
    return out_raw * query_factor


@always_inline
def _shared_row_slice[
    WIDTH: Int, OFFSET: Int
](row_s: _SharedF32) -> SIMD[.float32, WIDTH]:
    """Assembles `WIDTH` contiguous shared floats into one vector, each
    element loaded `volatile` so the compiler cannot hoist the row into
    registers."""
    var result = SIMD[.float32, WIDTH](0.0)
    comptime for i in range(WIDTH):
        result[i] = _shared_volatile_load[OFFSET + i](row_s)
    return result


@always_inline
def _shared_volatile_load[OFFSET: Int](row_s: _SharedF32) -> Float32:
    """Loads one shared float, kept in shared memory by `volatile`.

    A normal load lets the compiler hoist the whole row into registers,
    which is what caps the ring kernels at 255 registers.
    """
    return row_s.unsafe_offset(OFFSET).unsafe_load[
        volatile=True, invariant=False
    ]()


# Without a declared block size, the AMD backend assumes 1024 threads and
# spills the 128-float state column to scratch.
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(VALUE_HEAD_DIM))
)
def gated_delta_recurrence_verify_ring_v2_gpu[
    work_dtype: DType,
    state_dtype: DType,
    ring_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    RING_LEN: Int,
    recurrence_output_LT: TensorLayout,
    qkv_conv_output_LT: TensorLayout,
    decay_per_token_LT: TensorLayout,
    beta_per_token_LT: TensorLayout,
    recurrent_state_LT: TensorLayout,
    slot_idx_LT: TensorLayout,
    input_row_offsets_LT: TensorLayout,
    ring_LT: TensorLayout,
    ring_slot_idx_LT: TensorLayout,
    Engine: TensorEngine,
    RECORDS_ONLY: Bool = False,
    SKIP_LONG_ROWS: Bool = False,
](
    batch_size: Int32,
    num_value_heads: Int32,
    num_key_heads: Int32,
    key_dim: Int32,
    num_draft_tokens: Int32,
    recurrence_output: TileTensor[
        work_dtype,
        recurrence_output_LT,
        MutUnsafeUntrackedOrigin,
        Engine=Engine,
    ],
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    slot_idx: TileTensor[
        .uint32, slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    qkv_conv_output: TileTensor[
        work_dtype, qkv_conv_output_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    decay_per_token: TileTensor[
        work_dtype, decay_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    beta_per_token: TileTensor[
        work_dtype, beta_per_token_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    input_row_offsets: TileTensor[
        .uint32, input_row_offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring: TileTensor[
        ring_dtype, ring_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring_slot_idx: TileTensor[
        .uint32, ring_slot_idx_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """GPU kernel: the verify ring recurrence, restructured for occupancy.

    Same contract and same bits as `gated_delta_recurrence_verify_ring_gpu`.
    The pool is addressed through a reshape with compile-time strides and
    the shared Q/K rows are read with volatile loads, so the compiler
    cannot hoist a whole row into registers; the v1 kernel's 255 registers
    capped it at 2 CTAs per SM, and this one fits 3.

    Parameters:
        work_dtype: `DType` of the per-token input and output tensors.
        state_dtype: `DType` of the `recurrent_state` pool.
        ring_dtype: `DType` of the ring pool.
        KEY_HEAD_DIM: Compile-time key head dimension.
        VALUE_HEAD_DIM: Compile-time value head dimension, equal to
            `KEY_HEAD_DIM`.
        RING_LEN: Compile-time record capacity of one ring row.
        recurrence_output_LT: `TensorLayout` for `recurrence_output`.
        qkv_conv_output_LT: `TensorLayout` for `qkv_conv_output`.
        decay_per_token_LT: `TensorLayout` for `decay_per_token`.
        beta_per_token_LT: `TensorLayout` for `beta_per_token`.
        recurrent_state_LT: `TensorLayout` for `recurrent_state`.
        slot_idx_LT: `TensorLayout` for `slot_idx`.
        input_row_offsets_LT: `TensorLayout` for `input_row_offsets`.
        ring_LT: `TensorLayout` for `ring`.
        ring_slot_idx_LT: `TensorLayout` for `ring_slot_idx`.
        Engine: Engine shared by all tile operands.
        RECORDS_ONLY: Compile-time contract that every row is one token and
            its drafts; the long-row commit is compiled out.
        SKIP_LONG_ROWS: Compile-time: a longer row is the caller's; its
            outputs are zeroed and its state is left alone.
    Args:
        batch_size: Number of sequences in the ragged batch.
        num_value_heads: Number of value heads (`nv`).
        num_key_heads: Number of key heads (`nk`).
        key_dim: `num_key_heads * key_head_dim`.
        num_draft_tokens: Draft width `K` the verify rides every row with;
            only a longer row reads it.
        recurrence_output: `[total_seq_len, value_dim]` readout, written for
            every token of the window.
        recurrent_state: `[max_slots, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM]` dense
            live pool, written once for a longer row, at that row's last real
            token.
        slot_idx: `[batch_size]` live pool row per batch item.
        qkv_conv_output: `[total_seq_len, conv_dim]` conv output.
        decay_per_token: `[total_seq_len, nv]` per-token decay.
        beta_per_token: `[total_seq_len, nv]` per-token beta gate.
        input_row_offsets: `[batch_size + 1]` ragged offsets.
        ring: `[ring_rows, nk, RING_LEN, record_stride]` ring pool, where
            `record_stride` is at least
            `gated_delta_ring_record_elements(nv // nk)`.
        ring_slot_idx: `[batch_size]` ring row per batch item.
    """
    var _num_value_heads = Int(num_value_heads)
    var _key_dim = Int(key_dim)
    comptime assert KEY_HEAD_DIM == VALUE_HEAD_DIM, (
        "gated_delta_recurrence_verify_ring_v2_gpu requires KEY_HEAD_DIM =="
        " VALUE_HEAD_DIM"
    )
    # STATE_TILE must divide KEY_HEAD_DIM; the dispatch admits only 128.
    comptime STATE_TILE = 4
    comptime assert (
        KEY_HEAD_DIM % STATE_TILE == 0
    ), "gated_delta_recurrence_verify_ring_v2_gpu tiles the key dim by 4"

    pdl_enter()

    var tid = thread_idx.x
    var block = block_idx.x

    var batch_item_idx, value_head_idx = divmod(block, _num_value_heads)
    if batch_item_idx >= Int(batch_size):
        return

    var group_size = _num_value_heads // Int(num_key_heads)
    var key_head_idx = value_head_idx // group_size
    var group_head = value_head_idx % group_size
    # One value head per GQA group writes the shared raw key.
    var writes_ring_key = group_head == 0

    comptime if SKIP_LONG_ROWS:
        var row_start = Int(input_row_offsets[batch_item_idx])
        var row_length = Int(input_row_offsets[batch_item_idx + 1]) - row_start
        if row_length > Int(num_draft_tokens) + 1:
            # Zeros keep a quantized consumer's scales finite; the chunk op
            # writes the long rows over them.
            for position in range(row_length):
                recurrence_output.store(
                    (
                        row_start + position,
                        value_head_idx * VALUE_HEAD_DIM + tid,
                    ),
                    Scalar[work_dtype](0),
                )
            return
    comptime records_only = RECORDS_ONLY or SKIP_LONG_ROWS

    var slot = Int(slot_idx[batch_item_idx])
    var ring_row = Int(ring_slot_idx[batch_item_idx])

    var q_raw_s = unsafe_stack_allocation[
        KEY_HEAD_DIM, Float32, address_space=.shared
    ]()
    var k_raw_s = unsafe_stack_allocation[
        KEY_HEAD_DIM, Float32, address_space=.shared
    ]()
    comptime NUM_WARPS = ceildiv(KEY_HEAD_DIM, WARP_SIZE)
    var q_warp_sumsq_s = unsafe_stack_allocation[
        NUM_WARPS, Float32, address_space=.shared
    ]()
    var k_warp_sumsq_s = unsafe_stack_allocation[
        NUM_WARPS, Float32, address_space=.shared
    ]()

    # The pool is contiguous row-major, so a head's state is a runtime
    # base plus compile-time strides per key-dim row, as in the fold.
    var pool_heads = recurrent_state.reshape(
        row_major(
            Int(recurrent_state.dim[0]()) * _num_value_heads,
            Idx[KEY_HEAD_DIM],
            Idx[VALUE_HEAD_DIM],
        )
    )
    var pool_head = slot * _num_value_heads + value_head_idx

    var state_col = SIMD[.float32, KEY_HEAD_DIM](0.0)
    comptime for kd in range(KEY_HEAD_DIM):
        state_col[kd] = Float32(
            rebind[Scalar[state_dtype]](
                pool_heads.load((pool_head, Idx[kd], tid))
            )
        )

    var ring_delta_offset = (
        _ring_delta_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](group_head) + tid
    )
    var ring_decay_offset = _ring_decay_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](
        group_size, group_head
    )

    var sequence_start_flat_idx = Int(input_row_offsets[batch_item_idx])
    var sequence_length = (
        Int(input_row_offsets[batch_item_idx + 1]) - sequence_start_flat_idx
    )
    # Block-uniform, since a CTA covers one batch item.
    var records = sequence_length <= Int(num_draft_tokens) + 1
    # A row the window cannot hold commits at its last real token, the one
    # before the drafts every verify window ends with.
    var commit_position = sequence_length - Int(num_draft_tokens) - 1
    comptime if records_only:
        debug_assert[assert_mode="safe"](
            records,
            "gated_delta_recurrence_verify_ring_v2_gpu[RECORDS_ONLY]: row ",
            batch_item_idx,
            " has ",
            sequence_length,
            " tokens, exceeding the window of ",
            Int(num_draft_tokens) + 1,
        )
    else:
        if not records:
            debug_assert[assert_mode="safe"](
                commit_position >= 0,
                "gated_delta_recurrence_verify_ring_v2_gpu: row ",
                batch_item_idx,
                " has ",
                sequence_length,
                " tokens but carries ",
                Int(num_draft_tokens),
                " drafts, so it has no real token to commit before them",
            )

    var query_channel = key_head_idx * KEY_HEAD_DIM + tid
    var key_channel = _key_dim + key_head_idx * KEY_HEAD_DIM + tid
    var value_channel = 2 * _key_dim + value_head_idx * VALUE_HEAD_DIM + tid

    for position in range(sequence_length):
        var flat_token_idx = sequence_start_flat_idx + position
        var k_value = Float32(
            qkv_conv_output.load[width=1]((flat_token_idx, key_channel))
        )
        var decay_value = Float32(
            decay_per_token.load[width=1]((flat_token_idx, value_head_idx))
        )
        var key_update_factor = Float32(0.0)
        var output_value = _gated_delta_token_step_v2[KEY_HEAD_DIM, STATE_TILE](
            state_col,
            q_raw_s,
            k_raw_s,
            q_warp_sumsq_s,
            k_warp_sumsq_s,
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, query_channel))
            ),
            k_value,
            Float32(
                qkv_conv_output.load[width=1]((flat_token_idx, value_channel))
            ),
            decay_value,
            Float32(
                beta_per_token.load[width=1]((flat_token_idx, value_head_idx))
            ),
            key_update_factor,
        )
        recurrence_output.store(
            (flat_token_idx, value_head_idx * VALUE_HEAD_DIM + tid),
            Scalar[work_dtype](output_value),
        )

        comptime if not records_only:
            if not records and position == commit_position:
                comptime for kd in range(KEY_HEAD_DIM):
                    pool_heads.store(
                        (pool_head, Idx[kd], tid),
                        Scalar[state_dtype](state_col[kd]),
                    )

        if records:
            ring.store(
                (ring_row, key_head_idx, position, ring_delta_offset),
                Scalar[ring_dtype](key_update_factor),
            )
            if tid == 0:
                ring.store(
                    (ring_row, key_head_idx, position, ring_decay_offset),
                    Scalar[ring_dtype](decay_value),
                )
            if writes_ring_key:
                ring.store(
                    (ring_row, key_head_idx, position, tid),
                    Scalar[ring_dtype](k_value),
                )

    pdl_exit()


def gated_delta_state_fold_gpu[
    state_dtype: DType,
    ring_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    RING_LEN: Int,
    recurrent_state_LT: TensorLayout,
    row_ids_LT: TensorLayout,
    ring_LT: TensorLayout,
    ring_row_ids_LT: TensorLayout,
    num_accepted_LT: TensorLayout,
    Engine: TensorEngine,
    KEY_DIM_TILE: Int = 8,
](
    batch_size: Int32,
    num_layers: Int32,
    num_value_heads: Int32,
    num_key_heads: Int32,
    recurrent_state: TileTensor[
        state_dtype, recurrent_state_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    row_ids: TileTensor[
        .uint32, row_ids_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring: TileTensor[
        ring_dtype, ring_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    ring_row_ids: TileTensor[
        .uint32, ring_row_ids_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    num_accepted: TileTensor[
        .uint32, num_accepted_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """GPU kernel: applies a verify's accepted records to the state pool.

    Advances `recurrent_state` over the first `num_accepted[b]` records
    written by `gated_delta_recurrence_verify_ring_gpu`. The result is
    bit-exact against running `gated_delta_recurrence_fwd_gpu` over the
    accepted tokens. One launch covers every layer, with the layer as a grid
    coordinate.

    A row is not read or written when `num_accepted[b]` is zero, or when it
    exceeds `RING_LEN`: a count past `RING_LEN` cannot be folded (the ring
    holds no more) and is skipped. Rows that alias, as padding requests do
    on the null block, race, and nothing reads such a row.

    Parameters:
        state_dtype: `DType` of the `recurrent_state` pool.
        ring_dtype: `DType` of the ring pool.
        KEY_HEAD_DIM: Compile-time key head dimension.
        VALUE_HEAD_DIM: Compile-time value head dimension, equal to
            `KEY_HEAD_DIM`.
        RING_LEN: Compile-time record capacity of one ring row.
        recurrent_state_LT: `TensorLayout` for `recurrent_state`.
        row_ids_LT: `TensorLayout` for `row_ids`.
        ring_LT: `TensorLayout` for `ring`.
        ring_row_ids_LT: `TensorLayout` for `ring_row_ids`.
        num_accepted_LT: `TensorLayout` for `num_accepted`.
        Engine: Engine shared by all tile operands.
        KEY_DIM_TILE: Key-dim elements a thread holds in registers at once.
            Must divide `KEY_HEAD_DIM`.
    Args:
        batch_size: Number of sequences the verify covered.
        num_layers: Number of layers, each with its own pool row.
        num_value_heads: Number of value heads (`nv`).
        num_key_heads: Number of key heads (`nk`).
        recurrent_state: `[rows, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM]` dense live
            pool, folded in place.
        row_ids: `[num_layers, batch_size]` live pool row per (layer, request).
        ring: `[ring_rows, nk, RING_LEN, record_stride]` ring pool.
        ring_row_ids: `[num_layers, batch_size]` ring row per (layer,
            request).
        num_accepted: `[batch_size]` records to fold.
    """
    var _batch_size = Int(batch_size)
    var _num_layers = Int(num_layers)
    var _num_value_heads = Int(num_value_heads)
    comptime assert (
        KEY_HEAD_DIM == VALUE_HEAD_DIM
    ), "gated_delta_state_fold_gpu requires KEY_HEAD_DIM == VALUE_HEAD_DIM"
    comptime assert (
        KEY_HEAD_DIM % KEY_DIM_TILE == 0
    ), "gated_delta_state_fold_gpu requires KEY_DIM_TILE to divide KEY_HEAD_DIM"

    pdl_enter()

    var tid = thread_idx.x
    var block = block_idx.x

    # block -> (batch_item, layer, value_head), value head fastest.
    var layer_and_batch, value_head_idx = divmod(block, _num_value_heads)
    var batch_item_idx, layer_idx = divmod(layer_and_batch, _num_layers)
    if batch_item_idx >= _batch_size:
        return

    var accepted = Int(num_accepted[batch_item_idx])
    if accepted <= 0 or accepted > RING_LEN:
        return

    var group_size = _num_value_heads // Int(num_key_heads)
    var key_head_idx = value_head_idx // group_size
    var group_head = value_head_idx % group_size

    var slot = Int(row_ids[layer_idx, batch_item_idx])
    var ring_row = Int(ring_row_ids[layer_idx, batch_item_idx])
    var ring_delta_offset = (
        _ring_delta_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](group_head) + tid
    )
    var ring_decay_offset = _ring_decay_offset[KEY_HEAD_DIM, VALUE_HEAD_DIM](
        group_size, group_head
    )

    # Every thread of the block reads every key, so stage them once.
    @__address_space(.shared)
    var k_raw_s_storage = Array[Float32, RING_LEN * KEY_HEAD_DIM](
        uninitialized=True
    )
    var k_raw_s = k_raw_s_storage.unsafe_ptr()
    comptime for record_idx in range(RING_LEN):
        if record_idx < accepted:
            k_raw_s.unsafe_offset(record_idx * KEY_HEAD_DIM + tid)[] = Float32(
                ring.load[width=1]((ring_row, key_head_idx, record_idx, tid))
            )
    barrier()

    # Compile-time indices keep these in registers.
    var decays = SIMD[.float32, RING_LEN](1.0)
    var update_factors = SIMD[.float32, RING_LEN](0.0)
    comptime for record_idx in range(RING_LEN):
        if record_idx < accepted:
            decays[record_idx] = Float32(
                ring.load[width=1](
                    (ring_row, key_head_idx, record_idx, ring_decay_offset)
                )
            )
            update_factors[record_idx] = Float32(
                ring.load[width=1](
                    (ring_row, key_head_idx, record_idx, ring_delta_offset)
                )
            )

    # The pool is dense, so a head's state is a runtime base plus
    # compile-time strides per key-dim row. Indexing through the pool's own
    # layout instead multiplies each row by a runtime stride and costs
    # registers.
    var pool_heads = recurrent_state.reshape(
        row_major(
            Int(recurrent_state.dim[0]()) * _num_value_heads,
            Idx[KEY_HEAD_DIM],
            Idx[VALUE_HEAD_DIM],
        )
    )
    var pool_head = slot * _num_value_heads + value_head_idx

    # The update is elementwise in the key dim, so the column is processed
    # in register-sized tiles. Each tile applies every record, so the state
    # is still read and written once.
    comptime NUM_TILES = KEY_HEAD_DIM // KEY_DIM_TILE
    comptime for tile_idx in range(NUM_TILES):
        comptime tile_base = tile_idx * KEY_DIM_TILE
        var state_tile = SIMD[.float32, KEY_DIM_TILE](0.0)
        comptime for i in range(KEY_DIM_TILE):
            state_tile[i] = Float32(
                rebind[Scalar[state_dtype]](
                    pool_heads.load((pool_head, Idx[tile_base + i], tid))
                )
            )

        comptime for record_idx in range(RING_LEN):
            if record_idx < accepted:
                # Steps 1 and 4 of `_gated_delta_token_step`, with the same
                # rounding.
                comptime for i in range(KEY_DIM_TILE):
                    state_tile[i] = fma(
                        Float32(
                            k_raw_s.unsafe_offset(
                                record_idx * KEY_HEAD_DIM + tile_base + i
                            )[]
                        ),
                        update_factors[record_idx],
                        state_tile[i] * decays[record_idx],
                    )

        comptime for i in range(KEY_DIM_TILE):
            pool_heads.store(
                (pool_head, Idx[tile_base + i], tid),
                Scalar[state_dtype](state_tile[i]),
            )

    pdl_exit()


def gated_delta_conv_replay_gpu[
    work_dtype: DType,
    state_dtype: DType,
    NUM_LAYERS: Int,
    STATE_LEN: Int,
    BLOCK_DIM: Int,
    conv_pool_LT: TensorLayout,
    row_ids_LT: TensorLayout,
    row_indices_LT: TensorLayout,
    offsets_LT: TensorLayout,
    Engine: TensorEngine,
](
    batch_size: Int32,
    conv_dim: Int32,
    plan_rows: Int32,
    windows: StaticTuple[
        ImmPointer[Scalar[work_dtype], ImmAnyOrigin], NUM_LAYERS
    ],
    conv_pool: TileTensor[
        state_dtype, conv_pool_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    row_ids: TileTensor[
        .uint32, row_ids_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    row_indices: TileTensor[
        .uint32, row_indices_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    replay_offsets: TileTensor[
        .uint32, offsets_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
):
    """GPU kernel: lands every layer's conv window at the accepted length.

    One launch covers every layer and request. Each block owns one
    (layer, request) pair; grid y tiles the conv channels ``BLOCK_DIM``
    at a time, as the conv kernel's launcher does.
    The window a request keeps is the last ``kernel_size - 1`` rows of
    its accepted prefix of the verify's window copy, carrying the stored
    window when the prefix is shorter, exactly the write the conv
    kernel's rollback launch makes.

    Parameters:
        work_dtype: Element type of the window copies.
        state_dtype: Storage dtype of the conv pool.
        NUM_LAYERS: Number of layers, one window copy each.
        STATE_LEN: Window length the pool stores, ``kernel_size - 1``.
        BLOCK_DIM: Threads per block, one conv channel each.
        conv_pool_LT: Tensor layout of ``conv_pool``.
        row_ids_LT: Tensor layout of ``row_ids``.
        row_indices_LT: Tensor layout of ``row_indices``.
        offsets_LT: Tensor layout of ``replay_offsets``.
        Engine: Engine shared by every tile operand.

    Args:
        batch_size: Requests the verify covered.
        conv_dim: Channels of each window row.
        plan_rows: Row count of ``row_indices``, the load's bound.
        windows: Each layer's window copy, row-major
            ``[window_rows, conv_dim]``, the rows the plan indexes.
        conv_pool: ``[max_slots, conv_dim, kernel_size - 1]`` pool,
            written in place.
        row_ids: ``[num_layers, batch_size]`` pool rows.
        row_indices: Rows of the window copy each replay row reads.
        replay_offsets: ``[batch + 1]`` ragged offsets over those rows.
    """
    pdl_enter()

    var _batch_size = Int(batch_size)
    var _conv_dim = Int(conv_dim)
    var layer, b = divmod(Int(block_idx.x), _batch_size)
    var channel = Int(block_idx.y) * BLOCK_DIM + Int(thread_idx.x)

    var start = Int(replay_offsets.load[width=1]((b,)))
    var accepted = Int(replay_offsets.load[width=1]((b + 1,))) - start
    if accepted <= 0:
        return

    var slot = Int(row_ids.load[width=1]((layer, b)))
    var window = _layer_pointer[work_dtype, NUM_LAYERS](windows, layer)
    var channel_read_idx = min(channel, _conv_dim - 1)

    comptime for j in range(STATE_LEN):
        var pos = accepted - STATE_LEN + j
        var value: Scalar[state_dtype] = 0
        if pos >= 0:
            # A bad offset must not read past the plan: the uint32 cast
            # upstream turns a negative count into a huge index.
            var src = Int(row_indices.load[width=1]((start + pos,)))
            if src < 0 or src >= Int(plan_rows):
                return
            value = Scalar[state_dtype](
                window.unsafe_offset(src * _conv_dim + channel_read_idx)[].cast[
                    state_dtype
                ]()
            )
        else:
            value = conv_pool.load[width=1](
                (slot, channel_read_idx, accepted + j)
            )
        if channel < _conv_dim:
            conv_pool.store((slot, channel, j), value)

    pdl_exit()
