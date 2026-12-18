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
"""Runs a shared-memory tree reduction on the OpenCL device through the HAL
DeviceContext.

Each block sums its slice of the input in a static workgroup-local buffer,
with a barrier between tree steps. The inputs are distinct, so a block that
reads another block's slice, or a step that reads a stale partial sum, gives a
wrong total.
"""

from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu import block_dim, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]

comptime _BLOCKS = 8
comptime _THREADS = 32
comptime _N = _BLOCKS * _THREADS


def block_sum(inp: _F32Ptr, sums: _F32Ptr):
    @__address_space(.shared)
    var smem_storage = Array[Float32, _THREADS](uninitialized=True)
    var smem = smem_storage.unsafe_ptr()
    var t = thread_idx.x
    smem.unsafe_offset(t)[] = inp.unsafe_offset(global_idx.x)[]
    barrier()
    var stride = block_dim.x // 2
    while stride > 0:
        if t < stride:
            smem.unsafe_offset(t)[] += smem.unsafe_offset(t + stride)[]
        barrier()
        stride //= 2
    if t == 0:
        sums.unsafe_offset(block_idx.x)[] = smem.unsafe_offset(0)[]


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
        var x = ctx.enqueue_create_buffer[DType.float32](_N)
        var sums = ctx.enqueue_create_buffer[DType.float32](_BLOCKS)
        with x.map_to_host() as x_host:
            for i in range(_N):
                x_host[i] = Float32(i * 3 + 1)
        sums.enqueue_fill(-1.0)

        var compiled = ctx.compile_function[block_sum]()
        ctx.enqueue_function(
            compiled, x, sums, grid_dim=_BLOCKS, block_dim=_THREADS
        )

        with sums.map_to_host() as sums_host:
            for blk in range(_BLOCKS):
                # Every partial sum is an integer below 2**24, so Float32 adds
                # it exactly in any order.
                var expected = 0
                for i in range(blk * _THREADS, (blk + 1) * _THREADS):
                    expected += i * 3 + 1
                print("block", blk, "sum", sums_host[blk])
                assert_equal(
                    sums_host[blk], Float32(expected), String("block ", blk)
                )
