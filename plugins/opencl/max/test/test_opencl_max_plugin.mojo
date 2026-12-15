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
"""Tests that the OpenCL targets select the OpenCL MAX plugin."""

from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal

from std._gpu.host.info import TargetAccelerator
from max._plugin import MaxPluginForTarget
from max._plugin._overlay import TARGETS
from max._plugin.opencl import OpenCLMaxPluginHooks
from max._plugin.opencl.targets import (
    _bmg_g21_target,
    _intel_cpu_target,
    _pocl_cpu_target,
)


def test_targets_select_opencl_max_plugin() raises:
    comptime bmg = _bmg_g21_target
    comptime assert MaxPluginForTarget[bmg] == OpenCLMaxPluginHooks[bmg]
    comptime pocl = _pocl_cpu_target
    comptime assert MaxPluginForTarget[pocl] == OpenCLMaxPluginHooks[pocl]
    comptime intel_cpu = _intel_cpu_target
    comptime assert (
        MaxPluginForTarget[intel_cpu] == OpenCLMaxPluginHooks[intel_cpu]
    )


def test_warp_size_per_target() raises:
    assert_equal(OpenCLMaxPluginHooks[_bmg_g21_target].warp_size, 32)
    assert_equal(OpenCLMaxPluginHooks[_pocl_cpu_target].warp_size, 1)
    assert_equal(OpenCLMaxPluginHooks[_intel_cpu_target].warp_size, 16)


def test_warp_size_of_built_target() raises:
    # The target `--target-accelerator` selected for this build, resolved the
    # way `DeviceContext` resolves its default device info.
    comptime selected = TargetAccelerator.FromArch[_accelerator_arch(), TARGETS]
    comptime arch = selected.gpu_info.arch_name
    comptime warp_size = MaxPluginForTarget[selected.target].warp_size
    print("arch:", arch)
    print("warp_size:", warp_size)
    comptime if arch == "pocl-cpu":
        assert_equal(warp_size, 1)
    elif arch == "bmg-g21":
        assert_equal(warp_size, 32)
    elif arch == "intel-cpu":
        assert_equal(warp_size, 16)
    else:
        raise Error(t"unexpected OpenCL arch: {arch}")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
