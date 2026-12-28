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

The pool and the ring are seeded on the device by `_fill_value`, a pure
function of the flat index, so the host never holds a pool-sized buffer.
The folded pools are bit-compared on the device by `_compare_pool_kernel`,
which reports the mismatch count, the first mismatching flat index and the
element count it scanned; the test asserts the scan covered the whole pool.

Cases: the served geometry at the served pool dtype float32 (bfloat16 is
the model's native pool dtype, not served), acceptance zero, acceptance
past RING_LEN, and a non-default ring length. A zero or past-ring
acceptance must leave its row unchanged on both arms.
"""

from max.gpu import block_dim, block_idx, global_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import TileTensor, row_major
from state_space.gated_delta import (
    gated_delta_recurrence_fwd_gpu,
    gated_delta_ring_record_elements,
    gated_delta_state_fold_gpu,
)
from std.atomic import Atomic
from std.math import ceildiv, min
from std.memory import bitcast
from std.random import rand, seed
from std.testing import TestSuite, assert_equal, assert_true

comptime WORK_DTYPE = DType.float32
comptime RING_DTYPE = DType.float32

comptime FILL_SEED = UInt64(0x5EED)
comptime ELEM_BLOCK = 256
comptime ELEM_GRID_CAP = 8192


@inline(.always)
def _fill_value(flat_index: Int) -> Float32:
    """A deterministic value in [-1, 1) from the flat index alone.

    SplitMix64's finalizer over the golden-ratio-mixed index; the top 24
    bits map onto [-1, 1). Pure integer-and-IEEE arithmetic, so the host
    and the device evaluate the same element to the same bits.
    """
    var z = UInt64(flat_index) * 0x9E3779B97F4A7C15 + FILL_SEED
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    z ^= z >> 31
    return Float32(Float64(z >> 40) * (2.0 / 16777216.0) - 1.0)


def _elementwise_grid(num_elems: Int) -> Int:
    """Caps the elementwise grid; the kernels grid-stride over the rest."""
    return min(ceildiv(num_elems, ELEM_BLOCK), ELEM_GRID_CAP)


def _fill_kernel[
    dtype: DType
](buf: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin], num_elems: Int64,):
    """Fills `buf` with `_fill_value`, cast from its fp32 value."""
    var i = Int64(global_idx.x)
    var stride = Int64(grid_dim.x) * Int64(block_dim.x)
    while i < num_elems:
        buf.unsafe_offset(Int(i)).unsafe_store(
            Scalar[dtype](_fill_value(Int(i)))
        )
        i += stride


def _compare_pool_kernel[
    state_dtype: DType
](
    pool_ref: ImmPointer[Scalar[state_dtype], ImmUnsafeUntrackedOrigin],
    pool_new: ImmPointer[Scalar[state_dtype], ImmUnsafeUntrackedOrigin],
    state_elems: Int64,
    stats: MutPointer[Int64, MutUnsafeUntrackedOrigin],
):
    """Bit-compares the two folded pools into `stats`.

    Writes `[mismatch count, first mismatching flat index, elements
    scanned]`. The grid-stride loop walks a 64-bit index, so every
    element is visited exactly once, including past 2**31; the scanned
    count lets the test assert full coverage.
    """
    var i = Int64(global_idx.x)
    var stride = Int64(grid_dim.x) * Int64(block_dim.x)
    var my_count = Int64(0)
    var my_first = Int64(state_elems)
    var my_scanned = Int64(0)
    while i < state_elems:
        var ref_bits = pool_ref.unsafe_offset(Int(i)).unsafe_load().to_bits()
        var new_bits = pool_new.unsafe_offset(Int(i)).unsafe_load().to_bits()
        if ref_bits != new_bits:
            my_count += 1
            my_first = min(my_first, i)
        my_scanned += 1
        i += stride

    # One global atomic triple per block, not per element.
    @__address_space(.shared)
    var reduce_s = Array[Int64, 3 * ELEM_BLOCK](uninitialized=True)
    var base = Int(thread_idx.x) * 3
    reduce_s[base] = my_count
    reduce_s[base + 1] = my_first
    reduce_s[base + 2] = my_scanned
    barrier()
    if thread_idx.x == 0:
        var block_count = Int64(0)
        var block_first = Int64(state_elems)
        var block_scanned = Int64(0)
        for t in range(ELEM_BLOCK):
            block_count += reduce_s[t * 3]
            block_first = min(block_first, reduce_s[t * 3 + 1])
            block_scanned += reduce_s[t * 3 + 2]
        _ = Atomic.fetch_add(stats.unsafe_offset(0), block_count)
        Atomic.min(stats.unsafe_offset(1), block_first)
        _ = Atomic.fetch_add(stats.unsafe_offset(2), block_scanned)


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


def _read_elements[
    dtype: DType
](
    ctx: DeviceContext, buf: DeviceBuffer[dtype], start: Int, count: Int
) raises -> List[Scalar[dtype]]:
    """Downloads `count` elements of `buf` starting at flat index `start`."""
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.enqueue_copy(
        host.unsafe_ptr(), buf.unsafe_ptr().unsafe_offset(start), count
    )
    ctx.synchronize()
    var values = List[Scalar[dtype]]()
    for i in range(count):
        values.append(host[i])
    return values^


def _assert_fill_varies[
    dtype: DType
](ctx: DeviceContext, buf: DeviceBuffer[dtype], num_elems: Int) raises:
    """Asserts the device fill wrote real, distinct values.

    Samples past 2**31 flat elements where the buffer is that deep, the
    index range the served cases exist to cover.
    """
    var indices: List[Int] = [0, num_elems // 2, num_elems - 1]
    if num_elems > 1 << 31:
        indices.append((1 << 31) + 12345)
    var first = _read_elements(ctx, buf, indices[0], 1)[0]
    var saw_nonzero = False
    var saw_distinct = False
    for idx in indices:
        var element = _read_elements(ctx, buf, idx, 1)[0]
        if element != Scalar[dtype](0):
            saw_nonzero = True
        if element != first:
            saw_distinct = True
    assert_true(saw_nonzero, "the device fill wrote all zeros")
    assert_true(saw_distinct, "the device fill wrote one repeated value")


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

    # Ring records: raw key, delta row per group head, one decay per head.
    var record_stride = gated_delta_ring_record_elements[
        KEY_HEAD_DIM, VALUE_HEAD_DIM
    ](nv // nk)
    var ring_rows = num_layers * batch_size + 1
    var ring_row_elems = nk * RING_LEN * record_stride
    var ring_elems = ring_rows * ring_row_elems

    var pool_ref_dev = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var pool_new_dev = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var ring_dev = ctx.enqueue_create_buffer[RING_DTYPE](ring_elems)
    with ctx.push_context():
        ctx.enqueue_function[_fill_kernel[state_dtype]](
            pool_ref_dev.unsafe_ptr(),
            Int64(state_elems),
            grid_dim=(_elementwise_grid(state_elems),),
            block_dim=(ELEM_BLOCK,),
        )
        ctx.enqueue_function[_fill_kernel[RING_DTYPE]](
            ring_dev.unsafe_ptr(),
            Int64(ring_elems),
            grid_dim=(_elementwise_grid(ring_elems),),
            block_dim=(ELEM_BLOCK,),
        )
        ctx.enqueue_copy(pool_new_dev, pool_ref_dev)
    ctx.synchronize()
    _assert_fill_varies(ctx, pool_ref_dev, state_elems)
    _assert_fill_varies(ctx, ring_dev, ring_elems)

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

    # Bit-identity of the folded pools, compared on the device: only the
    # three counters cross back to the host.
    var stats_init_h = ctx.enqueue_create_host_buffer[.int64](3)
    stats_init_h[0] = Int64(0)
    stats_init_h[1] = Int64(state_elems)
    stats_init_h[2] = Int64(0)
    var stats_dev = ctx.enqueue_create_buffer[.int64](3)
    ctx.enqueue_copy(stats_dev, stats_init_h.unsafe_ptr())
    with ctx.push_context():
        ctx.enqueue_function[_compare_pool_kernel[state_dtype]](
            pool_ref_dev.unsafe_ptr().as_imm(),
            pool_new_dev.unsafe_ptr().as_imm(),
            Int64(state_elems),
            stats_dev.unsafe_ptr(),
            grid_dim=(_elementwise_grid(state_elems),),
            block_dim=(ELEM_BLOCK,),
        )
    var stats = _read_elements(ctx, stats_dev, 0, 3)
    if Int(stats[2]) != state_elems:
        raise Error(
            "the pool compare scanned "
            + String(Int(stats[2]))
            + " of "
            + String(state_elems)
            + " elements"
        )
    if Int(stats[0]) != 0:
        raise Error(
            "folded state diverged between the tilings at element "
            + String(Int(stats[1]))
            + " ("
            + String(Int(stats[0]))
            + " mismatches)"
        )

    # A zero or past-ring acceptance must leave its row unchanged; only
    # the small cases have skipped rows, the served cases pass 6 of 16.
    for b in range(batch_size):
        var count = accepted_counts[b]
        if count == 0 or count > RING_LEN:
            for l in range(num_layers):
                var row = l * batch_size + b
                var ref_row = _read_elements(
                    ctx, pool_ref_dev, row * row_elems, row_elems
                )
                var new_row = _read_elements(
                    ctx, pool_new_dev, row * row_elems, row_elems
                )
                for e in range(row_elems):
                    var want = Scalar[state_dtype](
                        _fill_value(row * row_elems + e)
                    )
                    assert_equal(
                        ref_row[e].to_bits(),
                        want.to_bits(),
                        "the tile 8 arm wrote a skipped row",
                    )
                    assert_equal(
                        new_row[e].to_bits(),
                        want.to_bits(),
                        "the tile 16 arm wrote a skipped row",
                    )

    # Readout bit-identity: one more token through the fwd kernel on
    # both folded pools.
    seed(0x5EED)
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
        if out_ref_h[i].to_bits() != out_new_h[i].to_bits():
            raise Error(
                "readout diverged between the tilings at element " + String(i)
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
                    UInt32(0xBC2D7B81),
                    UInt32(0x3BE9BF97),
                    UInt32(0x3C757579),
                    UInt32(0x3D2A4EEF),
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
