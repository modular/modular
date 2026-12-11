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
"""Bit-identity of the reworked verify ring kernel against the current one.

Both arms run the same seeded window through
`gated_delta_recurrence_verify_ring_gpu` and
`gated_delta_recurrence_verify_ring_v2_gpu` under the same flag variant,
then `gated_delta_state_fold_gpu` over the same acceptance. The readouts,
the ring records and the folded pools must match bit for bit.

Per-arm invariants are asserted before the fold: a decode row records the
ring positions it holds and writes no state, a long row commits in-walk
and records nothing, a skipped long row writes zeros and leaves its ring
row untouched, and no arm touches an unowned pool or ring row. The fold's
zero and past-ring acceptance skips must leave
their rows unchanged. A pinned golden holds the current kernel's first-token
readout bits, so a change that moved both arms together still fails.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from layout import TileTensor, row_major
from state_space.gated_delta import (
    gated_delta_recurrence_verify_ring_gpu,
    gated_delta_recurrence_verify_ring_v2_gpu,
    gated_delta_ring_record_elements,
    gated_delta_state_fold_gpu,
)
from std.random import rand, seed
from std.testing import TestSuite, assert_equal, assert_not_equal

comptime WORK_DTYPE = DType.float32
comptime STATE_DTYPE = DType.bfloat16
comptime RING_DTYPE = DType.float32

comptime POISON = Float32(-7.75e18)
"""Fill value for ring entries no request writes."""


def _upload_table(
    ctx: DeviceContext, values: List[Int]
) raises -> DeviceBuffer[.uint32]:
    """Copies `values` into a new device buffer of uint32."""
    var host = ctx.enqueue_create_host_buffer[.uint32](len(values))
    for i in range(len(values)):
        host[i] = UInt32(values[i])
    var device = ctx.enqueue_create_buffer[.uint32](len(values))
    ctx.enqueue_copy(device, host.unsafe_ptr())
    ctx.synchronize()
    return device^


def _row_is_long(row_length: Int, num_draft_tokens: Int) -> Bool:
    """Whether a row is longer than one token and its drafts."""
    return row_length > num_draft_tokens + 1


def _check_verify_invariants(
    arm_pool: HostBuffer[STATE_DTYPE],
    arm_out: HostBuffer[WORK_DTYPE],
    arm_ring: HostBuffer[RING_DTYPE],
    arm_name: String,
    pool_h: HostBuffer[STATE_DTYPE],
    seq_lengths: List[Int],
    offsets: List[Int],
    batch_size: Int,
    row_elems: Int,
    ring_row_elems: Int,
    ring_len: Int,
    record_stride: Int,
    value_dim: Int,
    num_draft_tokens: Int,
    skip_long_rows: Bool,
) raises:
    """Asserts one arm's row-kind and ownership invariants after the verify.

    A decode row records the ring positions it holds and writes no state,
    a long row commits in-walk and records nothing, a skipped long row
    writes zeros and leaves its ring row untouched, and no arm touches an
    unowned pool or ring row.
    """
    for b in range(batch_size):
        var row_changed = False
        for e in range(row_elems):
            if Float64(arm_pool[b * row_elems + e]) != Float64(
                pool_h[b * row_elems + e]
            ):
                row_changed = True
        var row_is_long = _row_is_long(seq_lengths[b], num_draft_tokens)
        if skip_long_rows and row_is_long:
            # The caller owns the long row: zeros out, no state write.
            for e in range(seq_lengths[b] * value_dim):
                assert_equal(
                    Float64(arm_out[offsets[b] * value_dim + e]),
                    0.0,
                    arm_name + " arm: a skipped long row's readout is not zero",
                )
            assert_equal(
                row_changed,
                False,
                arm_name + " arm: a skipped long row wrote the pool",
            )
        elif row_is_long:
            assert_equal(
                row_changed,
                True,
                arm_name + " arm: the long row did not commit in-walk",
            )
        else:
            assert_equal(
                row_changed,
                False,
                arm_name + " arm: a decode row wrote the pool",
            )
        if row_is_long and not (skip_long_rows and row_is_long):
            for e in range(ring_row_elems):
                assert_equal(
                    Float64(arm_ring[b * ring_row_elems + e]),
                    Float64(POISON),
                    arm_name + " arm: the long row recorded a ring entry",
                )
        elif skip_long_rows and row_is_long:
            for e in range(ring_row_elems):
                assert_equal(
                    Float64(arm_ring[b * ring_row_elems + e]),
                    Float64(POISON),
                    arm_name
                    + " arm: the skipped long row's ring row was touched",
                )
        else:
            # A recording row fills the positions it holds; the rest of
            # the ring row stays POISON.
            for e in range(ring_row_elems):
                var position = (e // record_stride) % ring_len
                if position < seq_lengths[b]:
                    assert_not_equal(
                        Float64(arm_ring[b * ring_row_elems + e]),
                        Float64(POISON),
                        arm_name
                        + " arm: a recording row left ring position "
                        + String(position)
                        + " unwritten",
                    )
                else:
                    assert_equal(
                        Float64(arm_ring[b * ring_row_elems + e]),
                        Float64(POISON),
                        arm_name
                        + " arm: a recording row wrote ring position "
                        + String(position)
                        + " past its length",
                    )

    # Rows no request owns stay untouched, pool and ring alike.
    for e in range(row_elems):
        assert_equal(
            Float64(arm_pool[batch_size * row_elems + e]),
            Float64(pool_h[batch_size * row_elems + e]),
            arm_name + " arm: an unowned pool row was written",
        )
    for e in range(ring_row_elems):
        assert_equal(
            Float64(arm_ring[batch_size * ring_row_elems + e]),
            Float64(POISON),
            arm_name + " arm: an unowned ring row was written",
        )


def run_v2_bit_identity[
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    RING_LEN: Int,
    RECORDS_ONLY: Bool,
    SKIP_LONG_ROWS: Bool,
](
    seq_lengths: List[Int],
    accepted: List[Int],
    num_draft_tokens: Int,
    nv: Int,
    nk: Int,
    ctx: DeviceContext,
    *,
    fold_accepted_override: List[Int] = List[Int](),
) raises:
    """Runs both ring kernels over one window and compares every output.

    Both arms run the same flag variant and the same acceptance. The
    readouts, the ring records and the folded pools must be bit-identical,
    and each arm's row-kind invariants must hold on their own.

    Args:
        seq_lengths: Tokens per row, every row at least one real token.
        accepted: Acceptance per row, clamped to zero for a long row.
        num_draft_tokens: Draft width K every row carries.
        nv: Value heads.
        nk: Key heads.
        ctx: Device to run on.
        fold_accepted_override: Counts passed to the fold as-is, past the
            zero a long row otherwise takes.
    """
    # B200 compiles as sm_100a, so the gate ORs both spellings; this
    # assert reds if a future arch-string change disables v2 again.
    comptime assert (
        ctx.target.is_nvidia_gpu["sm_100"]()
        or ctx.target.is_nvidia_gpu["sm_100a"]()
    ), "the v2 gate predicate is False on this target"
    var batch_size = len(seq_lengths)
    var key_dim = nk * KEY_HEAD_DIM
    var value_dim = nv * VALUE_HEAD_DIM
    var conv_dim = key_dim * 2 + value_dim
    var window_rows = 0
    for b in range(batch_size):
        window_rows += seq_lengths[b]

    var state_rows = batch_size + 1
    var ring_rows = batch_size + 1
    var state_elems = state_rows * nv * KEY_HEAD_DIM * VALUE_HEAD_DIM
    var row_elems = nv * KEY_HEAD_DIM * VALUE_HEAD_DIM

    seed(0x5EED)
    var qkv_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](
        window_rows * conv_dim
    )
    rand[WORK_DTYPE](
        qkv_h.unsafe_ptr(), window_rows * conv_dim, min=-1.0, max=1.0
    )
    var decay_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](window_rows * nv)
    rand[WORK_DTYPE](decay_h.unsafe_ptr(), window_rows * nv, min=0.05, max=0.99)
    var beta_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](window_rows * nv)
    rand[WORK_DTYPE](beta_h.unsafe_ptr(), window_rows * nv, min=0.05, max=0.99)
    var pool_seed_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](state_elems)
    rand[WORK_DTYPE](pool_seed_h.unsafe_ptr(), state_elems, min=-1.0, max=1.0)
    var pool_h = ctx.enqueue_create_host_buffer[STATE_DTYPE](state_elems)
    for i in range(state_elems):
        pool_h[i] = Scalar[STATE_DTYPE](pool_seed_h[i])

    var offsets = List[Int]()
    offsets.append(0)
    for b in range(batch_size):
        offsets.append(offsets[b] + seq_lengths[b])

    # Device buffers, seeded once and shared by both arms.
    var qkv_dev = ctx.enqueue_create_buffer[WORK_DTYPE](window_rows * conv_dim)
    var decay_dev = ctx.enqueue_create_buffer[WORK_DTYPE](window_rows * nv)
    var beta_dev = ctx.enqueue_create_buffer[WORK_DTYPE](window_rows * nv)
    var pool_old_dev = ctx.enqueue_create_buffer[STATE_DTYPE](state_elems)
    var pool_v2_dev = ctx.enqueue_create_buffer[STATE_DTYPE](state_elems)
    var out_old_dev = ctx.enqueue_create_buffer[WORK_DTYPE](
        window_rows * value_dim
    )
    var out_v2_dev = ctx.enqueue_create_buffer[WORK_DTYPE](
        window_rows * value_dim
    )
    var record_stride = gated_delta_ring_record_elements[
        KEY_HEAD_DIM, VALUE_HEAD_DIM
    ](nv // nk)
    var ring_row_elems = nk * RING_LEN * record_stride
    var ring_elems = ring_rows * ring_row_elems
    var ring_old_dev = ctx.enqueue_create_buffer[RING_DTYPE](ring_elems)
    var ring_v2_dev = ctx.enqueue_create_buffer[RING_DTYPE](ring_elems)

    with ctx.push_context():
        ctx.enqueue_copy(qkv_dev, qkv_h.unsafe_ptr())
        ctx.enqueue_copy(decay_dev, decay_h.unsafe_ptr())
        ctx.enqueue_copy(beta_dev, beta_h.unsafe_ptr())
        ctx.enqueue_copy(pool_old_dev, pool_h.unsafe_ptr())
        ctx.enqueue_copy(pool_v2_dev, pool_h.unsafe_ptr())
    ctx.synchronize()
    ctx.enqueue_memset(ring_old_dev, Scalar[RING_DTYPE](POISON))
    ctx.enqueue_memset(ring_v2_dev, Scalar[RING_DTYPE](POISON))
    ctx.synchronize()

    var offsets_dev = _upload_table(ctx, offsets)
    var slots = List[Int]()
    var ring_slots = List[Int]()
    for b in range(batch_size):
        slots.append(b)
        ring_slots.append(b)
    var slot_dev = _upload_table(ctx, slots)
    var ring_slot_dev = _upload_table(ctx, ring_slots)

    var qkv_tt = TileTensor(qkv_dev, row_major(window_rows, conv_dim))
    var decay_tt = TileTensor(decay_dev, row_major(window_rows, nv))
    var beta_tt = TileTensor(beta_dev, row_major(window_rows, nv))
    var offsets_tt = TileTensor(offsets_dev, row_major(batch_size + 1))
    var slot_tt = TileTensor(slot_dev, row_major(batch_size))
    var ring_slot_tt = TileTensor(ring_slot_dev, row_major(batch_size))
    var pool_old_tt = TileTensor(
        pool_old_dev, row_major(state_rows, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM)
    )
    var pool_v2_tt = TileTensor(
        pool_v2_dev, row_major(state_rows, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM)
    )
    var out_old_tt = TileTensor(out_old_dev, row_major(window_rows, value_dim))
    var out_v2_tt = TileTensor(out_v2_dev, row_major(window_rows, value_dim))
    var ring_old_tt = TileTensor(
        ring_old_dev, row_major(ring_rows, nk, RING_LEN, record_stride)
    )
    var ring_v2_tt = TileTensor(
        ring_v2_dev, row_major(ring_rows, nk, RING_LEN, record_stride)
    )

    var old_kernel = ctx.compile_function[
        gated_delta_recurrence_verify_ring_gpu[
            WORK_DTYPE,
            STATE_DTYPE,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            out_old_tt.LayoutType,
            qkv_tt.LayoutType,
            decay_tt.LayoutType,
            beta_tt.LayoutType,
            pool_old_tt.LayoutType,
            slot_tt.LayoutType,
            offsets_tt.LayoutType,
            ring_old_tt.LayoutType,
            ring_slot_tt.LayoutType,
            out_old_tt.Engine,
            RECORDS_ONLY,
            SKIP_LONG_ROWS,
        ]
    ]()
    var v2_kernel = ctx.compile_function[
        gated_delta_recurrence_verify_ring_v2_gpu[
            WORK_DTYPE,
            STATE_DTYPE,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            out_v2_tt.LayoutType,
            qkv_tt.LayoutType,
            decay_tt.LayoutType,
            beta_tt.LayoutType,
            pool_v2_tt.LayoutType,
            slot_tt.LayoutType,
            offsets_tt.LayoutType,
            ring_v2_tt.LayoutType,
            ring_slot_tt.LayoutType,
            out_v2_tt.Engine,
            RECORDS_ONLY,
            SKIP_LONG_ROWS,
        ]
    ]()

    with ctx.push_context():
        ctx.enqueue_function(
            old_kernel,
            Int32(batch_size),
            Int32(nv),
            Int32(nk),
            Int32(key_dim),
            Int32(num_draft_tokens),
            out_old_tt,
            pool_old_tt,
            slot_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            offsets_tt,
            ring_old_tt,
            ring_slot_tt,
            grid_dim=(batch_size * nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )
        ctx.enqueue_function(
            v2_kernel,
            Int32(batch_size),
            Int32(nv),
            Int32(nk),
            Int32(key_dim),
            Int32(num_draft_tokens),
            out_v2_tt,
            pool_v2_tt,
            slot_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            offsets_tt,
            ring_v2_tt,
            ring_slot_tt,
            grid_dim=(batch_size * nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )

    # Per-arm invariants, checked before the fold overwrites the pools.
    var pool_old_verify_h = ctx.enqueue_create_host_buffer[STATE_DTYPE](
        state_elems
    )
    var pool_v2_verify_h = ctx.enqueue_create_host_buffer[STATE_DTYPE](
        state_elems
    )
    var out_old_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](
        window_rows * value_dim
    )
    var out_v2_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](
        window_rows * value_dim
    )
    var ring_old_h = ctx.enqueue_create_host_buffer[RING_DTYPE](ring_elems)
    var ring_v2_h = ctx.enqueue_create_host_buffer[RING_DTYPE](ring_elems)
    with ctx.push_context():
        ctx.enqueue_copy(pool_old_verify_h.unsafe_ptr(), pool_old_dev)
        ctx.enqueue_copy(pool_v2_verify_h.unsafe_ptr(), pool_v2_dev)
        ctx.enqueue_copy(out_old_h.unsafe_ptr(), out_old_dev)
        ctx.enqueue_copy(out_v2_h.unsafe_ptr(), out_v2_dev)
        ctx.enqueue_copy(ring_old_h.unsafe_ptr(), ring_old_dev)
        ctx.enqueue_copy(ring_v2_h.unsafe_ptr(), ring_v2_dev)
    ctx.synchronize()

    _check_verify_invariants(
        pool_old_verify_h,
        out_old_h,
        ring_old_h,
        "current",
        pool_h,
        seq_lengths,
        offsets,
        batch_size,
        row_elems,
        ring_row_elems,
        RING_LEN,
        record_stride,
        value_dim,
        num_draft_tokens,
        SKIP_LONG_ROWS,
    )
    _check_verify_invariants(
        pool_v2_verify_h,
        out_v2_h,
        ring_v2_h,
        "v2",
        pool_h,
        seq_lengths,
        offsets,
        batch_size,
        row_elems,
        ring_row_elems,
        RING_LEN,
        record_stride,
        value_dim,
        num_draft_tokens,
        SKIP_LONG_ROWS,
    )

    # The verify readouts and ring records must match bit for bit.
    for i in range(window_rows * value_dim):
        assert_equal(
            Float64(out_old_h[i]),
            Float64(out_v2_h[i]),
            "readout diverged between the ring kernels at element " + String(i),
        )
    for i in range(ring_elems):
        assert_equal(
            Float64(ring_old_h[i]),
            Float64(ring_v2_h[i]),
            "ring record diverged between the ring kernels at element "
            + String(i),
        )

    # Fold both pools over the same acceptance to compare the end state.
    var fold_accepted = List[Int]()
    for b in range(batch_size):
        var count = (
            0 if _row_is_long(seq_lengths[b], num_draft_tokens) else accepted[b]
        )
        if len(fold_accepted_override) > 0:
            count = fold_accepted_override[b]
        fold_accepted.append(count)
    var accepted_dev = _upload_table(ctx, fold_accepted)
    var accepted_tt = TileTensor(accepted_dev, row_major(batch_size))
    var table_dev = _upload_table(ctx, slots)
    var table_tt = TileTensor(table_dev, row_major(1, batch_size))
    var ring_table_dev = _upload_table(ctx, ring_slots)
    var ring_table_tt = TileTensor(ring_table_dev, row_major(1, batch_size))

    var fold_old_kernel = ctx.compile_function[
        gated_delta_state_fold_gpu[
            STATE_DTYPE,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            pool_old_tt.LayoutType,
            table_tt.LayoutType,
            ring_old_tt.LayoutType,
            table_tt.LayoutType,
            accepted_tt.LayoutType,
            pool_old_tt.Engine,
        ]
    ]()
    var fold_v2_kernel = ctx.compile_function[
        gated_delta_state_fold_gpu[
            STATE_DTYPE,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            pool_v2_tt.LayoutType,
            table_tt.LayoutType,
            ring_v2_tt.LayoutType,
            table_tt.LayoutType,
            accepted_tt.LayoutType,
            pool_v2_tt.Engine,
        ]
    ]()
    with ctx.push_context():
        ctx.enqueue_function(
            fold_old_kernel,
            Int32(batch_size),
            Int32(1),
            Int32(nv),
            Int32(nk),
            pool_old_tt,
            table_tt,
            ring_old_tt,
            ring_table_tt,
            accepted_tt,
            grid_dim=(batch_size * nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )
        ctx.enqueue_function(
            fold_v2_kernel,
            Int32(batch_size),
            Int32(1),
            Int32(nv),
            Int32(nk),
            pool_v2_tt,
            table_tt,
            ring_v2_tt,
            ring_table_tt,
            accepted_tt,
            grid_dim=(batch_size * nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )

    var pool_old_h = ctx.enqueue_create_host_buffer[STATE_DTYPE](state_elems)
    var pool_v2_h = ctx.enqueue_create_host_buffer[STATE_DTYPE](state_elems)
    with ctx.push_context():
        ctx.enqueue_copy(pool_old_h.unsafe_ptr(), pool_old_dev)
        ctx.enqueue_copy(pool_v2_h.unsafe_ptr(), pool_v2_dev)
    ctx.synchronize()

    # The folded pools must match bit for bit.
    for i in range(state_elems):
        assert_equal(
            Float64(pool_old_h[i]),
            Float64(pool_v2_h[i]),
            "folded pool diverged between the ring kernels at element "
            + String(i),
        )

    # A zero or past-ring acceptance must leave its row's pool unchanged.
    for b in range(batch_size):
        var count = fold_accepted[b]
        if count == 0 or count > RING_LEN:
            for e in range(row_elems):
                assert_equal(
                    Float64(pool_old_h[b * row_elems + e]),
                    Float64(pool_old_verify_h[b * row_elems + e]),
                    "the current arm's fold wrote a skipped row",
                )
                assert_equal(
                    Float64(pool_v2_h[b * row_elems + e]),
                    Float64(pool_v2_verify_h[b * row_elems + e]),
                    "the v2 arm's fold wrote a skipped row",
                )

    # Pinned golden: the greedy case's first token, from the current kernel.
    # The warp sumsq is a hardware reduction, so the bits are pinned.
    if RECORDS_ONLY and batch_size == 2 and seq_lengths[0] == 16 and nv == 4:
        comptime if (
            ctx.target.is_nvidia_gpu["sm_100"]()
            or ctx.target.is_nvidia_gpu["sm_100a"]()
        ):
            # Pinned from the current kernel on B200; the seed and geometry
            # fix the inputs, so any fma-order change moves these bits.
            var golden_readout = List[Float32](
                [
                    Float32(-0.026274939998984337),
                    Float32(0.004663331434130669),
                    Float32(0.056596867740154266),
                    Float32(0.006660272367298603),
                ]
            )
            for h in range(nv):
                assert_equal(
                    Float64(out_old_h[h * VALUE_HEAD_DIM]),
                    Float64(golden_readout[h]),
                    "the current kernel's readout diverged from the pinned"
                    " golden at head "
                    + String(h),
                )


def test_v2_bit_identity_records_only_greedy() raises:
    """The production decode-verify shape: full acceptance, records only."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 16, True, False](
            [16, 16], [16, 16], 15, 4, 2, ctx
        )


def test_v2_bit_identity_sampled() raises:
    """Mixed acceptance across the batch, including an accepted count of
    zero, on the plain variant a mixed batch takes."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 16, False, False](
            [16, 16, 16], [3, 0, 16], 15, 4, 2, ctx
        )


def test_v2_bit_identity_long_row_commits_in_walk() raises:
    """A prefill row commits at its last real token and records nothing."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 16, False, False](
            [20], [0], 15, 4, 2, ctx
        )


def test_v2_bit_identity_skip_long_rows() raises:
    """A skipped long row writes zeros and records nothing beside a
    recording decode row."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 16, False, True](
            [20, 16], [0, 16], 15, 4, 2, ctx
        )


def test_v2_bit_identity_shortest_ring() raises:
    """The shortest compiled ring, one real token and one draft."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 2, False, False](
            [2, 2], [1, 2], 1, 4, 2, ctx
        )


def test_v2_bit_identity_ragged() raises:
    """Ragged decode rows of mixed lengths in one plain launch."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 8, False, False](
            [8, 5, 8], [8, 0, 3], 7, 4, 2, ctx
        )


def test_v2_bit_identity_fold_skips_past_the_ring() raises:
    """An acceptance past RING_LEN folds nothing, on both arms."""
    with DeviceContext() as ctx:
        run_v2_bit_identity[128, 128, 16, False, False](
            [16, 20],
            [16, 0],
            15,
            4,
            2,
            ctx,
            fold_accepted_override=[17, 0],
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
