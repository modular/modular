# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Runs a vector add on the OpenCL device through the HAL DeviceContext.

The grid has more threads than elements, so the kernel's bounds check runs.
The output starts as -1, so an element the kernel never writes fails.
"""

from std.math import ceildiv
from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]

comptime _N = 1000
comptime _BLOCK = 32


# `Int` is not device-passable, so the length crosses as `Int32`.
def vadd(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int32):
    var i = global_idx.x
    if i < Int(n):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def main() raises:
    comptime if not has_accelerator():
        # The BUILD file makes this incompatible outside
        # `--config=opencl-<dev>`, which supplies the accelerator name.
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with"
            " --config=opencl-<dev>."
        )
    else:
        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error("no OpenCL device visible")

        var ctx = DeviceContext()
        var a = ctx.enqueue_create_buffer[DType.float32](_N)
        var b = ctx.enqueue_create_buffer[DType.float32](_N)
        # The last block has 24 threads past N; a guard tail catches a write
        # from any of them.
        var c = ctx.enqueue_create_buffer[DType.float32](_N + _BLOCK)
        with a.map_to_host() as a_host, b.map_to_host() as b_host:
            for i in range(_N):
                a_host[i] = Float32(i + 1)
                b_host[i] = Float32(2 * (i + 1))
        c.enqueue_fill(-1.0)

        var compiled = ctx.compile_function[vadd]()
        ctx.enqueue_function(
            compiled,
            a,
            b,
            c,
            Int32(_N),
            grid_dim=ceildiv(_N, _BLOCK),
            block_dim=_BLOCK,
        )

        with c.map_to_host() as c_host:
            for i in range(_N):
                assert_equal(
                    c_host[i], Float32(3 * (i + 1)), String("element ", i)
                )
            for i in range(_N, _N + _BLOCK):
                assert_equal(c_host[i], Float32(-1.0), String("guard ", i))
        print("vector add: all", _N, "elements match")
