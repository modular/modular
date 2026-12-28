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
"""Checks that an empty HAL DeviceContext opens, synchronizes and reports memory.

`DeviceContext()` creates a driver context and one queue, and asks whether the
queue is a stream; `synchronize()` drains that queue. `get_memory_info()`
raises when the driver reports unknown free memory, so the driver must report
an estimate instead.
"""

from std.sys import has_accelerator
from std.testing import assert_true

from max.gpu.host import DeviceContext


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
        # Every load failure reads as 0 devices, and `DeviceContext()` would
        # then fail with a less specific error.
        if num_devices < 1:
            raise Error(
                "no OpenCL device visible. Likely causes: the driver .so did"
                " not load; the OpenCL runtime did not load"
                " (MODULAR_OPENCL_LIBRARY unset, or not a loadable OpenCL"
                " library); the runtime reports no device the plugin can"
                " name; or GPUInfo.api does not match the name@ prefix of"
                " MODULAR_DRIVER_PLUGINS."
            )

        var ctx = DeviceContext()
        ctx.synchronize()

        var free, total = ctx.get_memory_info()
        print("total:", total)
        print("free:", free)
        assert_true(total > 0, "the device reports no memory")
        assert_true(free > 0, "the device reports no free memory")
        assert_true(free <= total, "free memory exceeds total memory")
