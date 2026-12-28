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

# Code examples from the mojolang.org landing page.

from std.algorithm import vectorize
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from std.math import ceildiv
from std.python import Python, PythonObject
from std.python.numpy import copy_to_numpy_array
from std.random import rand
from std.reflection import reflect
from std.sys import has_accelerator, simd_width_of
from std.testing import assert_equal, assert_true, assert_false


from layout import TileTensor, ImmTileTensor, MutTileTensor
from layout.layout import Layout, row_major


comptime dtype = DType.float32

comptime size = 8

comptime layout = row_major[size]()

# GPU programming example
# The homepage example shows only the vector_add kernel.
# we use a.layout.size() instead of the comptime size because
# there's no explanation of where "size" comes from.

# Vector addition kernel


def vector_add(
    a: ImmTileTensor[dtype, type_of(layout), ImmUnsafeUntrackedOrigin],
    b: ImmTileTensor[dtype, type_of(layout), ImmUnsafeUntrackedOrigin],
    result: MutTileTensor[dtype, type_of(layout), MutUnsafeUntrackedOrigin],
):
    var i = global_idx.x
    if i < a.layout.size():
        result[i] = a[i] + b[i]


def run_gpu_programming_example() raises:
    comptime assert (
        has_accelerator()
    ), "This example requires a supported accelerator"

    var ctx = DeviceContext()
    var a_buffer = ctx.enqueue_create_buffer[dtype](size)
    var b_buffer = ctx.enqueue_create_buffer[dtype](size)
    var result_buffer = ctx.enqueue_create_buffer[dtype](size)

    # Map input buffers to host to fill with values from CPU
    with a_buffer.map_to_host() as host_buffer:
        var a_tensor = TileTensor(host_buffer, layout)
        for i in range(size):
            a_tensor[i] = Float32(i)

    with b_buffer.map_to_host() as host_buffer:
        var b_tensor = TileTensor(host_buffer, layout)
        for i in range(size):
            b_tensor[i] = Float32(i)

    # Wrap device buffers in `TileTensor`
    var a_tensor = TileTensor(a_buffer, layout)
    var b_tensor = TileTensor(b_buffer, layout)
    var result_tensor = TileTensor(result_buffer, layout)

    # The grid is divided up into blocks, making sure there's an extra
    # full block for any remainder. This hasn't been tuned for any specific
    # GPU.
    comptime BLOCK_SIZE = 16
    comptime num_blocks = ceildiv(size, BLOCK_SIZE)

    # Launch the compiled function on the GPU. The last two named parameters
    # are the dimensions of the grid in blocks, and the block dimensions.
    ctx.enqueue_function[vector_add](
        a_tensor.as_imm(),
        b_tensor.as_imm(),
        result_tensor,
        grid_dim=num_blocks,
        block_dim=BLOCK_SIZE,
    )

    # Move the output tensor back onto the CPU so that we can read the results.
    with result_buffer.map_to_host() as host_buffer:
        var host_tensor = TileTensor(host_buffer, layout)
        for i in range(size):
            assert_equal(host_tensor[i], Float32(i) * 2)

    # Mojo destroys a value after its last use. Using the input buffers
    # here keeps them alive until the queued work no longer needs them.
    _ = a_buffer
    _ = b_buffer


# Using matplotlib to plot Mojo data.


def make_plot() raises:
    var values = List[Float64](length=40, fill=0.0)
    rand(values, max=200)
    var np_values = copy_to_numpy_array(values)
    var pyplot = Python.import_module("matplotlib.pyplot")
    pyplot.plot(np_values)
    pyplot.xlabel("Sample")
    pyplot.ylabel("Value")
    pyplot.savefig("plot.png")


def run_python_interop_example() raises:
    make_plot()
    from std.pathlib import Path

    var p = Path("plot.png")
    assert_true(p.exists())


# Metaprogramming example


trait FauxEquatable(Deinitable):
    # Generic struct equality using compile-time reflection
    def __eq__(self, other: Self) -> Bool:
        comptime r = reflect[Self]

        comptime for i in range(r.field_names().length):
            comptime assert conforms_to(r.field_types()[i], Equatable)
            if r.field_ref[i](self) != r.field_ref[i](other):
                return False
        return True


@fieldwise_init
struct EqTest(Copyable, FauxEquatable):
    var i: Int
    var s: String


def run_metaprogramming_example() raises:
    var v1 = EqTest(1, "Lucy")
    var v2 = EqTest(1, "Lucy")
    var v3 = EqTest(2, "Linus")
    assert_true(v1 == v2)
    assert_false(v1 == v3)


def main() raises:
    run_gpu_programming_example()
    run_python_interop_example()
    run_metaprogramming_example()
