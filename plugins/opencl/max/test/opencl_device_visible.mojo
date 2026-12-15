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
"""Checks that the HAL DeviceContext sees an OpenCL device with the build's arch.

The only test here that loads the driver through the HAL DeviceContext. The
others test a piece in isolation: the `dlopen` fixture resolves the driver's
entry points directly, and the lit test only checks the compiler plugin
announces itself.

The links that have to hold, each failing differently:

1. The toolchain sets `MODULAR_DRIVER_PLUGINS=opencl@<path>`. The HAL loads
   the first entry whose `name@` prefix is not `cpu`, and refuses the `.so`
   if any required `M_driver_*` symbol is missing.
2. The driver opens the OpenCL runtime named by `MODULAR_OPENCL_LIBRARY`.
   A path that fails to open gives 0 devices.
3. `number_of_devices(api=...)` matches the API case-insensitively against
   the `name@` prefix; its default is `GPUInfo.api` of the target that
   `--target-accelerator` resolves through `TARGETS`.
4. The arch is the driver's `"arch"` device property, and must equal the arch
   this build compiles for.

Every one of these failures reads as 0 devices, so the count must be at least
one.
"""

from std.sys import has_accelerator
from std.sys.info import _accelerator_arch
from std.testing import assert_equal

from std._gpu.host.info import TargetAccelerator
from max.gpu.host import DeviceContext
from max._driver.max_license.device_context_dispatch.device_context import (
    _accelerator_api_and_arch,
)
from max._plugin._overlay import TARGETS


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
        # The target `--target-accelerator` selected for this build, resolved
        # the way `DeviceContext` resolves its default device info.
        comptime expected_arch = TargetAccelerator.FromArch[
            _accelerator_arch(), TARGETS
        ].gpu_info.arch_name

        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error(
                "no OpenCL device visible. Likely causes: the driver .so did"
                " not load; the OpenCL runtime did not load"
                " (MODULAR_OPENCL_LIBRARY unset, or not a loadable OpenCL"
                " library); the runtime reports no device the plugin can"
                " name; or GPUInfo.api does not match the name@ prefix of"
                " MODULAR_DRIVER_PLUGINS."
            )
        assert_equal(
            DeviceContext.number_of_devices(api="opencl"),
            num_devices,
            "api=opencl: the name@ prefix is not `opencl`",
        )

        var api_and_arch = _accelerator_api_and_arch(0)
        print("arch:", api_and_arch[1])
        assert_equal(api_and_arch[0], "opencl")
        assert_equal(
            api_and_arch[1],
            String(expected_arch),
            "device 0 is not the arch this build targets",
        )
