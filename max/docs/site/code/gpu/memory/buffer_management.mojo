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
# DOC: gpu/memory-management.mdx

"""Computes `out = a * x + y` with the inputs and output packed into one
device allocation.

`create_sub_buffer` splits the allocation into three views without copying.
The host data lives in `List`s and moves through `Span` copies, `enqueue_fill`
initializes one input on the device, and the kernel sees each view as a
`TileTensor`. No step uses a raw pointer.
"""

from std.math import ceildiv
from std.sys import has_accelerator
from std.testing import assert_equal

from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime dtype = DType.float32
comptime SIZE = 4096
comptime BLOCK_SIZE = 256
comptime layout = row_major[SIZE]()
comptime A: Scalar[dtype] = 2.0
comptime Y_VALUE: Scalar[dtype] = 1.5


def axpy(
    x: ImmTileTensor[dtype, type_of(layout), ImmUnsafeUntrackedOrigin],
    y: ImmTileTensor[dtype, type_of(layout), ImmUnsafeUntrackedOrigin],
    output: MutTileTensor[dtype, type_of(layout), MutUnsafeUntrackedOrigin],
):
    comptime assert (
        x.flat_rank == 1 and y.flat_rank == 1 and output.flat_rank == 1
    )
    var i = global_idx.x
    if i < SIZE:
        output[i] = A * x[i] + y[i]


def main() raises:
    comptime assert has_accelerator(), "This example requires a GPU"

    var ctx = DeviceContext()
    print("Device:", ctx.device().get_name())

    # Some backends can't measure free memory and raise instead.
    try:
        var info = ctx.get_memory_info()
        print("Free device memory (MiB):", Int(info[0]) // (1 << 20))
        print("Total device memory (MiB):", Int(info[1]) // (1 << 20))
    except e:
        print("Device memory info unavailable:", e)

    # One allocation holds x, y and the output, back to back.
    var storage = ctx.enqueue_create_buffer[dtype](3 * SIZE)
    # Offsets and sizes count elements, not bytes. Each view shares the
    # allocation and keeps it alive.
    var x_dev = storage.create_sub_buffer[dtype](0, SIZE)
    var y_dev = storage.create_sub_buffer[dtype](SIZE, SIZE)
    var out_dev = storage.create_sub_buffer[dtype](2 * SIZE, SIZE)

    var x_host = List[Scalar[dtype]](capacity=SIZE)
    for i in range(SIZE):
        x_host.append(Scalar[dtype](i % 64))
    var out_host = List[Scalar[dtype]](length=SIZE, fill=0)

    # The copy length comes from the device buffer, so the span must hold
    # at least that many elements.
    ctx.enqueue_copy(x_dev, Span(x_host))
    y_dev.enqueue_fill(Y_VALUE)
    ctx.enqueue_function[axpy](
        TileTensor(x_dev, layout).as_imm(),
        TileTensor(y_dev, layout).as_imm(),
        TileTensor(out_dev, layout),
        grid_dim=ceildiv(SIZE, BLOCK_SIZE),
        block_dim=BLOCK_SIZE,
    )
    ctx.enqueue_copy(Span(out_host), out_dev)
    # The copies are asynchronous: don't read `out_host` until the queued
    # work finishes.
    ctx.synchronize()
    # Mojo destroys a value after its last use. Using `storage` here keeps
    # the allocation alive until the queued work no longer needs it.
    _ = storage^

    for i in range(SIZE):
        assert_equal(out_host[i], A * x_host[i] + Y_VALUE)
    print("All", SIZE, "values match")
