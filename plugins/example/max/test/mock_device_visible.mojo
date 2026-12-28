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
"""Drives this template's whole chain, from driver plugin to Mojo.

The only test here that loads the driver through the HAL DeviceContext. The
others test a piece in isolation: the `dlopen` fixture resolves the driver's
entry points directly, and the lit test only checks the compiler plugin
announces itself.

The links that have to hold, each failing differently:

1. The toolchain sets `MODULAR_DRIVER_PLUGINS=template@<path>`. The HAL loads
   the first entry whose `name@` prefix is not `cpu`.
2. The HAL resolves the driver's 57 required `M_driver_*` symbols and refuses
   the `.so` if any is missing.
3. `M_driver_create` and then `M_driver_device_count` return `SUCCESS`.
4. `number_of_devices(api=...)` matches the API case-insensitively against
   the `name@` prefix; its default is `GPUInfo.api` of the target that
   `--target-accelerator=template:templateisa` resolves through `TARGETS`.
5. The arch is the driver's `"arch"` device property.

The device is synthetic, so the answers are exact on every machine.
"""

from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu.host import DeviceContext
from max._driver.max_license.device_context_dispatch.device_context import (
    _accelerator_api_and_arch,
)

# The synthetic device list in `Target/lib/TemplateDriver/`.
comptime EXPECTED_DEVICE_COUNT = 1


def main() raises:
    comptime if not has_accelerator():
        # The BUILD file makes this incompatible outside
        # `--config=example`, which supplies the accelerator name.
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with --config=example."
        )
    else:
        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        assert_equal(
            num_devices,
            EXPECTED_DEVICE_COUNT,
            (
                "default API: the driver did not load, or GPUInfo.api does not"
                " match the name@ prefix"
            ),
        )
        assert_equal(
            DeviceContext.number_of_devices(api="template"),
            EXPECTED_DEVICE_COUNT,
            "api=template: the name@ prefix is not `template`",
        )
        var api_and_arch = _accelerator_api_and_arch(0)
        assert_equal(api_and_arch[0], "template")
        assert_equal(api_and_arch[1], "templateisa")
