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

"""Writes past the end of a device buffer, so you can see what each GPU
debugging tool reports.

The kernel writes one element per thread and checks the index against the
count it's given, not against the buffer's size. By default it writes one
element past the end. Pass a larger overrun as the first argument, for example
100000000, to write far enough past the end that the GPU faults.
"""

from std.math import ceildiv
from std.sys import argv, has_accelerator

from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime SIZE = 1024
comptime BLOCK_SIZE = 256


def fill(output: MutPointer[Float32, MutUnsafeUntrackedOrigin], count: Int32):
    var i = global_idx.x
    # The bug: this checks the requested count, not the buffer's size.
    if i < Int(count):
        output.unsafe_offset(i)[] = Float32(i)


def main() raises:
    comptime assert has_accelerator(), "This example requires a supported GPU"

    var args = argv()
    var overrun = Int(String(args[1])) if len(args) > 1 else 1
    var count = SIZE + overrun

    var ctx = DeviceContext()
    var buffer = ctx.enqueue_create_buffer[DType.float32](SIZE)
    ctx.enqueue_function[fill](
        buffer.unsafe_ptr(),
        Int32(count),
        grid_dim=ceildiv(count, BLOCK_SIZE),
        block_dim=BLOCK_SIZE,
    )
    ctx.synchronize()
    print("Wrote", count, "elements to a", SIZE, "element buffer")
