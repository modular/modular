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
"""Bit-identity of the key-dim-tiled state fold against the base tiling.

Both arms are the real `gated_delta_state_fold_gpu`: the base tiling at
`KEY_DIM_TILE=8`, the kernel's default, against the served dispatch's
`KEY_DIM_TILE=16`, at the same 128-thread block. Both arms fold the same
seeded pool over the same ring records, then run one more token through
`gated_delta_recurrence_fwd_gpu`; the folded states and the readouts must
match bit for bit. A pinned first-token readout golden guards the tile 8
arm against both arms moving together.

Cases: the served geometry at the served pool dtype float32 (bfloat16 is
the model's native pool dtype, not served), acceptance zero, acceptance
past RING_LEN, and a non-default ring length. A zero or past-ring
acceptance must leave its row unchanged on both arms.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from layout import TileTensor, row_major
from state_space.gated_delta import (
    gated_delta_recurrence_fwd_gpu,
    gated_delta_ring_record_elements,
    gated_delta_state_fold_gpu,
)
from std.memory import bitcast
from std.random import rand, seed
from std.testing import TestSuite, assert_equal

comptime WORK_DTYPE = DType.float32
comptime RING_DTYPE = DType.float32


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


def run_fold_tiling_bit_identity[
    state_dtype: DType,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
    RING_LEN: Int,
    KEY_DIM_TILE: Int,
](
    accepted_counts: List[Int],
    num_layers: Int,
    nv: Int,
    nk: Int,
    ctx: DeviceContext,
) raises:
    """Folds one seeded pool with both tilings and compares every bit.

    Args:
        accepted_counts: Acceptance per row, as the dispatch would pass it.
        num_layers: Pool rows per request; the fold covers all in one
            launch.
        nv: Value heads.
        nk: Key heads.
        ctx: Device to run on.
    """
    comptime assert (
        ctx.target.is_nvidia_gpu["sm_100"]()
        or ctx.target.is_nvidia_gpu["sm_100a"]()
    ), "the tiling test is pinned to the measured B200 target"
    var batch_size = len(accepted_counts)
    var value_dim = nv * VALUE_HEAD_DIM
    var state_rows = num_layers * batch_size + 1
    var state_elems = state_rows * nv * KEY_HEAD_DIM * VALUE_HEAD_DIM
    var row_elems = nv * KEY_HEAD_DIM * VALUE_HEAD_DIM

    seed(0x5EED)
    var pool_seed_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](state_elems)
    rand[WORK_DTYPE](pool_seed_h.unsafe_ptr(), state_elems, min=-1.0, max=1.0)
    var pool_h = ctx.enqueue_create_host_buffer[state_dtype](state_elems)
    for i in range(state_elems):
        pool_h[i] = Scalar[state_dtype](pool_seed_h[i])

    # Ring records: raw key, delta row per group head, one decay per head.
    var record_stride = gated_delta_ring_record_elements[
        KEY_HEAD_DIM, VALUE_HEAD_DIM
    ](nv // nk)
    var ring_rows = num_layers * batch_size + 1
    var ring_row_elems = nk * RING_LEN * record_stride
    var ring_elems = ring_rows * ring_row_elems
    var ring_h = ctx.enqueue_create_host_buffer[RING_DTYPE](ring_elems)
    rand[RING_DTYPE](ring_h.unsafe_ptr(), ring_elems, min=-1.0, max=1.0)

    var pool_ref_dev = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var pool_new_dev = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var ring_dev = ctx.enqueue_create_buffer[RING_DTYPE](ring_elems)
    with ctx.push_context():
        ctx.enqueue_copy(pool_ref_dev, pool_h.unsafe_ptr())
        ctx.enqueue_copy(pool_new_dev, pool_h.unsafe_ptr())
        ctx.enqueue_copy(ring_dev, ring_h.unsafe_ptr())
    ctx.synchronize()

    var slots = List[Int]()
    var ring_slots = List[Int]()
    for l in range(num_layers):
        for b in range(batch_size):
            slots.append(l * batch_size + b)
            ring_slots.append(l * batch_size + b)
    var table_dev = _upload_table(ctx, slots)
    var ring_table_dev = _upload_table(ctx, ring_slots)
    var accepted_dev = _upload_table(ctx, accepted_counts)

    var pool_ref_tt = TileTensor(
        pool_ref_dev, row_major(state_rows, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM)
    )
    var pool_new_tt = TileTensor(
        pool_new_dev, row_major(state_rows, nv, KEY_HEAD_DIM, VALUE_HEAD_DIM)
    )
    var table_tt = TileTensor(table_dev, row_major(num_layers, batch_size))
    var ring_table_tt = TileTensor(
        ring_table_dev, row_major(num_layers, batch_size)
    )
    var ring_tt = TileTensor(
        ring_dev, row_major(ring_rows, nk, RING_LEN, record_stride)
    )
    var accepted_tt = TileTensor(accepted_dev, row_major(batch_size))

    var ref_kernel = ctx.compile_function[
        gated_delta_state_fold_gpu[
            state_dtype,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            pool_ref_tt.LayoutType,
            table_tt.LayoutType,
            ring_tt.LayoutType,
            ring_table_tt.LayoutType,
            accepted_tt.LayoutType,
            pool_ref_tt.Engine,
            KEY_DIM_TILE=8,
        ]
    ]()
    var new_kernel = ctx.compile_function[
        gated_delta_state_fold_gpu[
            state_dtype,
            RING_DTYPE,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            RING_LEN,
            pool_new_tt.LayoutType,
            table_tt.LayoutType,
            ring_tt.LayoutType,
            ring_table_tt.LayoutType,
            accepted_tt.LayoutType,
            pool_new_tt.Engine,
            KEY_DIM_TILE=KEY_DIM_TILE,
        ]
    ]()
    comptime ref_block = VALUE_HEAD_DIM
    comptime new_block = VALUE_HEAD_DIM
    with ctx.push_context():
        ctx.enqueue_function(
            ref_kernel,
            Int32(batch_size),
            Int32(num_layers),
            Int32(nv),
            Int32(nk),
            pool_ref_tt,
            table_tt,
            ring_tt,
            ring_table_tt,
            accepted_tt,
            grid_dim=(batch_size * num_layers * nv,),
            block_dim=(ref_block,),
        )
        ctx.enqueue_function(
            new_kernel,
            Int32(batch_size),
            Int32(num_layers),
            Int32(nv),
            Int32(nk),
            pool_new_tt,
            table_tt,
            ring_tt,
            ring_table_tt,
            accepted_tt,
            grid_dim=(batch_size * num_layers * nv,),
            block_dim=(new_block,),
        )

    var pool_ref_h = ctx.enqueue_create_host_buffer[state_dtype](state_elems)
    var pool_new_h = ctx.enqueue_create_host_buffer[state_dtype](state_elems)
    with ctx.push_context():
        ctx.enqueue_copy(pool_ref_h.unsafe_ptr(), pool_ref_dev)
        ctx.enqueue_copy(pool_new_h.unsafe_ptr(), pool_new_dev)
    ctx.synchronize()

    for i in range(state_elems):
        assert_equal(
            pool_ref_h[i].to_bits(),
            pool_new_h[i].to_bits(),
            "folded state diverged between the tilings at element " + String(i),
        )

    # A zero or past-ring acceptance must leave its row unchanged.
    for b in range(batch_size):
        var count = accepted_counts[b]
        if count == 0 or count > RING_LEN:
            for l in range(num_layers):
                var row = l * batch_size + b
                for e in range(row_elems):
                    assert_equal(
                        pool_ref_h[row * row_elems + e].to_bits(),
                        pool_h[row * row_elems + e].to_bits(),
                        "the tile 8 arm wrote a skipped row",
                    )
                    assert_equal(
                        pool_new_h[row * row_elems + e].to_bits(),
                        pool_h[row * row_elems + e].to_bits(),
                        "the tile 16 arm wrote a skipped row",
                    )

    # Readout bit-identity: one more token through the fwd kernel on
    # both folded pools.
    var key_dim = nk * KEY_HEAD_DIM
    var conv_dim = key_dim * 2 + value_dim
    var qkv_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](conv_dim)
    rand[WORK_DTYPE](qkv_h.unsafe_ptr(), conv_dim, min=-1.0, max=1.0)
    var decay_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](nv)
    rand[WORK_DTYPE](decay_h.unsafe_ptr(), nv, min=0.05, max=0.99)
    var beta_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](nv)
    rand[WORK_DTYPE](beta_h.unsafe_ptr(), nv, min=0.05, max=0.99)
    var qkv_dev = ctx.enqueue_create_buffer[WORK_DTYPE](conv_dim)
    var decay_dev = ctx.enqueue_create_buffer[WORK_DTYPE](nv)
    var beta_dev = ctx.enqueue_create_buffer[WORK_DTYPE](nv)
    with ctx.push_context():
        ctx.enqueue_copy(qkv_dev, qkv_h.unsafe_ptr())
        ctx.enqueue_copy(decay_dev, decay_h.unsafe_ptr())
        ctx.enqueue_copy(beta_dev, beta_h.unsafe_ptr())
    ctx.synchronize()
    var one_offsets_dev = _upload_table(ctx, [0, 1])
    var one_slot_dev = _upload_table(ctx, [0])
    var out_ref_dev = ctx.enqueue_create_buffer[WORK_DTYPE](value_dim)
    var out_new_dev = ctx.enqueue_create_buffer[WORK_DTYPE](value_dim)

    var qkv_tt = TileTensor(qkv_dev, row_major(1, conv_dim))
    var decay_tt = TileTensor(decay_dev, row_major(1, nv))
    var beta_tt = TileTensor(beta_dev, row_major(1, nv))
    var one_offsets_tt = TileTensor(one_offsets_dev, row_major(2))
    var one_slot_tt = TileTensor(one_slot_dev, row_major(1))
    var out_ref_tt = TileTensor(out_ref_dev, row_major(1, value_dim))
    var out_new_tt = TileTensor(out_new_dev, row_major(1, value_dim))

    var fwd_ref_kernel = ctx.compile_function[
        gated_delta_recurrence_fwd_gpu[
            WORK_DTYPE,
            state_dtype,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            out_ref_tt.LayoutType,
            qkv_tt.LayoutType,
            decay_tt.LayoutType,
            beta_tt.LayoutType,
            pool_ref_tt.LayoutType,
            one_slot_tt.LayoutType,
            one_offsets_tt.LayoutType,
            out_ref_tt.Engine,
        ]
    ]()
    var fwd_new_kernel = ctx.compile_function[
        gated_delta_recurrence_fwd_gpu[
            WORK_DTYPE,
            state_dtype,
            KEY_HEAD_DIM,
            VALUE_HEAD_DIM,
            out_new_tt.LayoutType,
            qkv_tt.LayoutType,
            decay_tt.LayoutType,
            beta_tt.LayoutType,
            pool_new_tt.LayoutType,
            one_slot_tt.LayoutType,
            one_offsets_tt.LayoutType,
            out_new_tt.Engine,
        ]
    ]()
    with ctx.push_context():
        ctx.enqueue_function(
            fwd_ref_kernel,
            Int32(1),
            Int32(nv),
            Int32(nk),
            Int32(key_dim),
            out_ref_tt,
            pool_ref_tt,
            one_slot_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            one_offsets_tt,
            grid_dim=(nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )
        ctx.enqueue_function(
            fwd_new_kernel,
            Int32(1),
            Int32(nv),
            Int32(nk),
            Int32(key_dim),
            out_new_tt,
            pool_new_tt,
            one_slot_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            one_offsets_tt,
            grid_dim=(nv,),
            block_dim=(VALUE_HEAD_DIM,),
        )

    var out_ref_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](value_dim)
    var out_new_h = ctx.enqueue_create_host_buffer[WORK_DTYPE](value_dim)
    with ctx.push_context():
        ctx.enqueue_copy(out_ref_h.unsafe_ptr(), out_ref_dev)
        ctx.enqueue_copy(out_new_h.unsafe_ptr(), out_new_dev)
    ctx.synchronize()
    for i in range(value_dim):
        assert_equal(
            out_ref_h[i].to_bits(),
            out_new_h[i].to_bits(),
            "readout diverged between the tilings at element " + String(i),
        )

    # Pinned golden: the tile 8 arm's first-token readout, pinned from the current kernel on B200; the seed and geometry fix the inputs, so any fma-order change moves these raw bit patterns, which round-trip exactly through the capture run, unlike decimal literals.
    if (
        state_dtype == DType.float32
        and RING_LEN == 8
        and batch_size == 3
        and num_layers == 2
        and nv == 4
        and accepted_counts[0] == 8
    ):
        comptime if (
            ctx.target.is_nvidia_gpu["sm_100"]()
            or ctx.target.is_nvidia_gpu["sm_100a"]()
        ):
            var golden_readout = List[UInt32](
                [
                    UInt32(0xBA431891),
                    UInt32(0xBCF713C9),
                    UInt32(0xBA381685),
                    UInt32(0xBB7041AE),
                ]
            )
            for h in range(nv):
                var got = bitcast[.uint32](out_ref_h[h * VALUE_HEAD_DIM])
                assert_equal(
                    got,
                    golden_readout[h],
                    "the tile 8 arm's readout diverged from the pinned"
                    " golden at head "
                    + String(h)
                    + ", computed bits "
                    + hex(got),
                )


def test_fold_tiling_served_geometry() raises:
    """The served shape at the served pool dtype, float32: 64 rows, 48
    layers, 48 value heads, acceptance above zero."""
    with DeviceContext() as ctx:
        var accepted = List[Int]()
        for _ in range(64):
            accepted.append(6)
        run_fold_tiling_bit_identity[DType.float32, 128, 128, 16, 16](
            accepted, 48, 48, 16, ctx
        )


def test_fold_tiling_served_geometry_bfloat16() raises:
    """The served shape at the model's native pool dtype, bfloat16; the
    served configuration stores float32."""
    with DeviceContext() as ctx:
        var accepted = List[Int]()
        for _ in range(64):
            accepted.append(6)
        run_fold_tiling_bit_identity[DType.bfloat16, 128, 128, 16, 16](
            accepted, 48, 48, 16, ctx
        )


def test_fold_tiling_acceptance_zero() raises:
    """A zero acceptance leaves every row unchanged on both arms."""
    with DeviceContext() as ctx:
        var accepted = List[Int]()
        for _ in range(4):
            accepted.append(0)
        run_fold_tiling_bit_identity[DType.float32, 128, 128, 16, 16](
            accepted, 2, 4, 2, ctx
        )


def test_fold_tiling_acceptance_past_ring() raises:
    """An acceptance past RING_LEN folds nothing, on both arms."""
    with DeviceContext() as ctx:
        run_fold_tiling_bit_identity[DType.float32, 128, 128, 16, 16](
            [17, 0, 16], 2, 4, 2, ctx
        )


def test_fold_tiling_short_ring() raises:
    """A non-default ring length the dispatch also compiles."""
    with DeviceContext() as ctx:
        run_fold_tiling_bit_identity[DType.float32, 128, 128, 8, 16](
            [8, 3, 0], 2, 4, 2, ctx
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
