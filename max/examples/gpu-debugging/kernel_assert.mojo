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

"""Stops a kernel with a failed `debug_assert()` or an `abort()`, so you can
see what each one reports.

Pass `assert` or `abort` as the first argument to choose which one thread 3
calls. Build with `-D ASSERT=all` to compile the `debug_assert()` check in.
"""

from std.os import abort
from std.sys import argv, has_accelerator

from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime SIZE = 8


def check[use_abort: Bool](data: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    var i = global_idx.x
    if i == 3:
        comptime if use_abort:
            abort("element 3 is bad")
        else:
            debug_assert(
                data.unsafe_offset(i)[] < 0, "element 3 is not negative"
            )
    data.unsafe_offset(i)[] = Float32(i)


def main() raises:
    comptime assert has_accelerator(), "This example requires a supported GPU"

    var args = argv()
    var use_abort = len(args) > 1 and String(args[1]) == "abort"

    var ctx = DeviceContext()
    var buffer = ctx.enqueue_create_buffer[DType.float32](SIZE)
    buffer.enqueue_fill(1.0)
    if use_abort:
        ctx.enqueue_function[check[True]](
            buffer.unsafe_ptr(), grid_dim=1, block_dim=SIZE
        )
    else:
        ctx.enqueue_function[check[False]](
            buffer.unsafe_ptr(), grid_dim=1, block_dim=SIZE
        )
    ctx.synchronize()
    print("The kernel finished")
