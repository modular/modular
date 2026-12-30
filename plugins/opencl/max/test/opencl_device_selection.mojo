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
"""Checks that a build exposes exactly the one device it targets.

A host can carry runtimes for several devices this plugin names, such as the
B580 and the Intel CPU. The build selects one with `--config=opencl-<dev>`,
and the driver exposes only that device (`Target/BUILD.bazel`,
`Target/lib/OpenCLDriver/DeviceFilter.h`). Run this test under
`--config=opencl-b580` and under `--config=opencl-intel-cpu` on a host with
both runtimes: each run sees its own device and not the other one.

The driver keeps every device of the build's arch, so the count check assumes
one device per arch, which holds for the hosts this plugin runs on.
"""

from std.sys import has_accelerator
from std.sys.info import _accelerator_arch
from std.testing import assert_equal, assert_false, assert_true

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
        comptime expected_arch = TargetAccelerator.FromArch[
            _accelerator_arch(), TARGETS
        ].gpu_info.arch_name

        var num_devices = DeviceContext.number_of_devices(api="opencl")
        print("Total available devices:", num_devices)
        assert_equal(
            num_devices,
            1,
            String(
                "the build targets ",
                expected_arch,
                ", so the driver must expose exactly one device",
            ),
        )

        # The driver's `arch` property, not the compile-time target.
        var api_and_arch = _accelerator_api_and_arch(0)
        var name = DeviceContext().name()
        print("arch:", api_and_arch[1])
        print("name:", name)
        assert_equal(api_and_arch[0], "opencl")
        assert_equal(
            api_and_arch[1],
            String(expected_arch),
            "the exposed device is not the one this build targets",
        )

        # The name tells the two Intel devices apart independently of the arch
        # property: the GPU runtime names its device "... Graphics".
        var is_graphics = "Graphics" in name
        comptime if expected_arch == "bmg-g21":
            assert_true(is_graphics, String("not the B580: ", name))
        elif expected_arch == "cfl":
            assert_true("630" in name, String("not the UHD 630: ", name))
        elif expected_arch == "intel-cpu":
            assert_false(is_graphics, String("not the CPU: ", name))
        print("selected", expected_arch, "only")
