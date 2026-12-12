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
"""Tests the P2P all-to-all against a host reference built from coordinates.

The reference never uses the kernel's run arithmetic: for every output
coordinate it finds the source rank from the concat axis and reads that
rank's input at the coordinate the split axis maps it to. Inputs carry
their device and flat index, exactly representable in float32, and outputs
start poisoned, so a misplaced or unwritten element fails.
"""

from std.collections import Array
from std.math.uutils import ualign_down
from std.sys import size_of

from comm import Signal
from comm.alltoall import all_to_all
from comm.sync import enable_p2p, init_signal_buffer
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.testing import assert_equal, assert_true


def _product(shape: List[Int], start: Int = 0) -> Int:
    var n = 1
    for d in range(start, len(shape)):
        n *= shape[d]
    return n


def _flat(coord: List[Int], shape: List[Int]) -> Int:
    var f = 0
    for d in range(len(shape)):
        f = f * shape[d] + coord[d]
    return f


def _coord(flat: Int, shape: List[Int]) -> List[Int]:
    var coord = List[Int](length=len(shape), fill=0)
    var rest = flat
    for d in reversed(range(len(shape))):
        coord[d] = rest % shape[d]
        rest //= shape[d]
    return coord^


def _value[dtype: DType](device: Int, index: Int) -> Scalar[dtype]:
    comptime if dtype == .bfloat16:
        # bfloat16 holds integers up to 256 exactly.
        return Scalar[dtype]((device * 37 + index * 11) % 251)
    else:
        # Unique and exact in float32 up to 2M elements per device.
        return Scalar[dtype](index * 8 + device)


def all_to_all_test[
    dtype: DType, ngpus: Int, group_size: Int = ngpus
](
    list_of_ctx: List[DeviceContext[]],
    in_shape: List[Int],
    split_axis: Int,
    concat_axis: Int,
    sizes: List[Int] = List[Int](),
) raises -> None:
    print(
        t"  all_to_all {dtype} ngpus={ngpus} group={group_size}"
        t" split={split_axis} concat={concat_axis} shape={in_shape}"
        t" sizes={sizes}"
    )
    var n = group_size
    # Every group splits the same way, into equal chunks unless `sizes` says.
    var chunks = sizes.copy()
    if len(chunks) == 0:
        chunks = List[Int](length=n, fill=in_shape[split_axis] // n)
    var starts = List[Int](length=n, fill=0)
    for r in range(1, n):
        starts[r] = starts[r - 1] + chunks[r - 1]
    var num_elements = _product(in_shape)
    var inner = _product(in_shape, split_axis + 1)
    var outer = 1
    for d in range(split_axis):
        outer *= in_shape[d]
    var max_chunk = 0
    for r in range(n):
        max_chunk = max(max_chunk, outer * chunks[r] * inner)
    var out_shapes = List[List[Int]](capacity=ngpus)
    for i in range(ngpus):
        var out_shape = in_shape.copy()
        out_shape[split_axis] = chunks[i % n]
        out_shape[concat_axis] *= n
        out_shapes.append(out_shape^)

    var in_bufs = List[DeviceBuffer[dtype]](capacity=ngpus)
    var out_bufs = List[DeviceBuffer[dtype]](capacity=ngpus)
    var signal_buffers = List[DeviceBuffer[.uint8]](capacity=ngpus)
    var host_inputs = List[HostBuffer[dtype]](capacity=ngpus)

    for i in range(ngpus):
        ref ctx = list_of_ctx[i]
        var alloc = max(num_elements, 1)
        in_bufs.append(ctx.create_buffer_sync[dtype](alloc))
        out_bufs.append(
            ctx.create_buffer_sync[dtype](max(_product(out_shapes[i]), 1))
        )
        var host = ctx.enqueue_create_host_buffer[dtype](alloc)
        ctx.synchronize()
        for j in range(num_elements):
            host[j] = _value[dtype](i, j)
        ctx.enqueue_copy(in_bufs[i], host)
        ctx.enqueue_memset[dtype](out_bufs[i], val=Scalar[dtype](-1))
        signal_buffers.append(ctx.create_buffer_sync[.uint8](size_of[Signal]()))
        init_signal_buffer(signal_buffers[i], ctx)
        host_inputs.append(host^)
    for i in range(ngpus):
        list_of_ctx[i].synchronize()

    var rank_sigs = Array[MutPointer[Signal, MutAnyOrigin], ngpus](
        fill_with=lambda i {ref}: Signal.unsafe_ptr_from(signal_buffers[i])
    )
    var in_ptrs = Array[ImmPointer[Scalar[dtype], ImmAnyOrigin], ngpus](
        fill_with=lambda i {ref}: rebind[
            ImmPointer[Scalar[dtype], ImmAnyOrigin]
        ](in_bufs[i].unsafe_ptr())
    )

    for i in range(ngpus):
        all_to_all[ngpus=ngpus, group_size=group_size](
            in_ptrs,
            out_bufs[i].unsafe_ptr().as_unsafe_any_origin(),
            num_elements,
            chunks[i % n] * inner,
            starts[i % n] * inner,
            in_shape[split_axis] * inner,
            _product(out_shapes[i], concat_axis) // n,
            max_chunk,
            rank_sigs,
            list_of_ctx[i],
            i,
        )
    for i in range(ngpus):
        list_of_ctx[i].synchronize()

    for i in range(ngpus):
        ref ctx = list_of_ctx[i]
        var group_start = ualign_down(i, group_size)
        var loc_rank = i - group_start
        ref out_shape = out_shapes[i]
        var out_elements = _product(out_shape)
        var chunk_concat = out_shape[concat_axis] // n
        var host_out = ctx.enqueue_create_host_buffer[dtype](
            max(out_elements, 1)
        )
        ctx.enqueue_copy(host_out, out_bufs[i])
        ctx.synchronize()
        for f in range(out_elements):
            var coord = _coord(f, out_shape)
            var source = coord[concat_axis] // chunk_concat
            coord[concat_axis] %= chunk_concat
            coord[split_axis] += starts[loc_rank]
            var src_index = _flat(coord, in_shape)
            var expected = _value[dtype](group_start + source, src_index)
            if host_out[f] != expected:
                print(
                    t"    mismatch on device {i} at output {f}: got"
                    t" {host_out[f]}, expected {expected} (source"
                    t" {group_start + source}, index {src_index})"
                )
                assert_equal(host_out[f], expected)
    _ = host_inputs^


def _ctxs(count: Int) raises -> List[DeviceContext[]]:
    var ctx = List[DeviceContext[]]()
    for i in range(count):
        ctx.append(DeviceContext(device_id=i))
    return ctx^


def main() raises -> None:
    assert_true(
        DeviceContext.number_of_devices() > 1, "must have multiple GPUs"
    )
    assert_true(enable_p2p(), "failed to enable P2P access between GPUs")

    var ctx2 = _ctxs(2)
    # all_to_all_single: split and concatenate the leading axis.
    all_to_all_test[.float32, ngpus=2](ctx2, [6, 5, 8], 0, 0)
    # The DCP merge: heads split and gathered on the same axis.
    all_to_all_test[.float32, ngpus=2](ctx2, [3, 8, 12], 1, 1)
    # A sharding transpose: split heads, gather tokens.
    all_to_all_test[.float32, ngpus=2](ctx2, [3, 8, 12], 1, 0)
    # The innermost axis, with runs too short to vectorize.
    all_to_all_test[.float32, ngpus=2](ctx2, [4, 3, 10], 2, 0)
    # Odd runs on both sides take the scalar path.
    all_to_all_test[.bfloat16, ngpus=2](ctx2, [3, 2, 515], 1, 1)
    all_to_all_test[.bfloat16, ngpus=2](ctx2, [7, 16, 516], 1, 1)
    # No tokens: every rank returns without a barrier.
    all_to_all_test[.bfloat16, ngpus=2](ctx2, [0, 16, 516], 1, 1)
    # Uneven chunks: vocab-sharded logits for every row go back to the
    # replica that owns each row.
    all_to_all_test[.bfloat16, ngpus=2](ctx2, [7, 512], 0, 1, [3, 4])
    # An empty chunk still meets its peer at the barriers.
    all_to_all_test[.bfloat16, ngpus=2](ctx2, [5, 516], 0, 1, [5, 0])
    all_to_all_test[.float32, ngpus=2](ctx2, [6, 8], 0, 0, [4, 2])

    if DeviceContext.number_of_devices() >= 4:
        var ctx4 = _ctxs(4)
        all_to_all_test[.float32, ngpus=4](ctx4, [5, 8, 64], 1, 1)
        all_to_all_test[.float32, ngpus=4](ctx4, [8, 4, 6], 0, 2)
        all_to_all_test[.bfloat16, ngpus=4](ctx4, [33, 64, 515], 1, 1)
        # Two independent groups of two.
        all_to_all_test[.float32, ngpus=4, group_size=2](ctx4, [5, 8, 64], 1, 1)
        all_to_all_test[.bfloat16, ngpus=4](ctx4, [9, 64], 0, 1, [2, 0, 6, 1])
        # Ranks 0 and 3 copy vectors and ranks 1 and 2 copy scalars, and all
        # four still meet at the barriers.
        all_to_all_test[.bfloat16, ngpus=4](ctx4, [24, 3], 0, 0, [8, 5, 3, 8])
        all_to_all_test[.float32, ngpus=4, group_size=2](
            ctx4, [4, 8, 6], 1, 0, [5, 3]
        )

    if DeviceContext.number_of_devices() >= 8:
        var ctx8 = _ctxs(8)
        # GLM-5.3 under DCP8 at batch 32: 64 heads, 512 latent + 3 LSE lanes.
        all_to_all_test[.bfloat16, ngpus=8](ctx8, [32, 64, 515], 1, 1)
        all_to_all_test[.float32, ngpus=8](ctx8, [16, 64, 520], 1, 1)
        all_to_all_test[.float32, ngpus=8](ctx8, [64, 9, 7], 0, 0)
        # Two groups of four, as a (dp, tp) mesh runs it.
        all_to_all_test[.float32, ngpus=8, group_size=4](
            ctx8, [6, 16, 40], 1, 1
        )
