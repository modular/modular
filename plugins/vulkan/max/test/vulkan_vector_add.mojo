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
"""Runs a vector add on the Vulkan device through the HAL DeviceContext.

Run with `--config=vulkan-rdna` or `--config=vulkan-lavapipe` and a matching
Vulkan device (or `VK_ICD_FILENAMES` selecting one).
"""

from std.math import ceildiv
from std.sys import has_accelerator
from std.testing import assert_equal

from std._gpu.host.info import TargetAccelerator
from std.sys.info import _accelerator_arch
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max._plugin._overlay import TARGETS

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]

comptime _N = 1000
# A block size divisible by both target warp sizes (64 for rdna, 8 for
# lavapipe).
comptime _BLOCK = 64


def vadd(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int32):
    var i = global_idx.x
    if i < Int(n):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def main() raises:
    comptime if not has_accelerator():
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with"
            " --config=vulkan-rdna or --config=vulkan-lavapipe."
        )
    else:
        comptime expected_arch = TargetAccelerator.FromArch[
            _accelerator_arch(), TARGETS
        ].gpu_info.arch_name
        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error(
                "no Vulkan device visible; check the loader, VK_ICD_FILENAMES,"
                " and that the driver's arch matches the build target"
                " (" + String(expected_arch) + ")"
            )

        var ctx = DeviceContext()
        var a = ctx.enqueue_create_buffer[DType.float32](_N)
        var b = ctx.enqueue_create_buffer[DType.float32](_N)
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
