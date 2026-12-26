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
"""Tests the OpenCL MAX plugin's target selection and launch config checks."""

from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal, assert_raises

from std._gpu.host.info import TargetAccelerator
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED, HALError
from max._plugin import MaxPluginForTarget
from max._plugin._overlay import TARGETS
from max._plugin.opencl import OpenCLMaxPluginHooks
from max._plugin.opencl.targets import (
    INTEL_ARC_B580,
    INTEL_UHD_630,
    INTEL_CPU,
    POCL_CPU,
)
from max.gpu.host import (
    Dim,
    GridBlockLaunchConfig,
    LaunchAttribute,
    SharedMemoryMode,
)
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig


def test_targets_select_opencl_max_plugin() raises:
    comptime bmg = INTEL_ARC_B580
    comptime assert MaxPluginForTarget[bmg] == OpenCLMaxPluginHooks[bmg]
    comptime cfl = INTEL_UHD_630
    comptime assert MaxPluginForTarget[cfl] == OpenCLMaxPluginHooks[cfl]
    comptime pocl = POCL_CPU
    comptime assert MaxPluginForTarget[pocl] == OpenCLMaxPluginHooks[pocl]
    comptime intel_cpu = INTEL_CPU
    comptime assert (
        MaxPluginForTarget[intel_cpu] == OpenCLMaxPluginHooks[intel_cpu]
    )


def test_warp_size_per_target() raises:
    assert_equal(OpenCLMaxPluginHooks[INTEL_ARC_B580].warp_size, 32)
    assert_equal(OpenCLMaxPluginHooks[INTEL_UHD_630].warp_size, 32)
    assert_equal(OpenCLMaxPluginHooks[POCL_CPU].warp_size, 1)
    assert_equal(OpenCLMaxPluginHooks[INTEL_CPU].warp_size, 16)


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
    elif arch == "bmg-g21" or arch == "cfl":
        assert_equal(warp_size, 32)
    elif arch == "intel-cpu":
        assert_equal(warp_size, 16)
    else:
        raise Error(t"unexpected OpenCL arch: {arch}")


def _is_unsupported(e: HALError) -> Bool:
    return e.status == STATUS_UNSUPPORTED


def test_normalize_to_rejects_unsupported_launches() raises:
    comptime Hooks = OpenCLMaxPluginHooks[POCL_CPU]

    var grid_block = GridBlockLaunchConfig(grid_dim=Dim(4), block_dim=Dim(8))
    _ = grid_block.normalize_to[Hooks.ExecutionConfigType]()

    var with_attributes = GridBlockAttributeLaunchConfig(
        grid_dim=Dim(4),
        block_dim=Dim(8),
        attributes=[
            LaunchAttribute.from_shared_memory_mode(
                SharedMemoryMode.allow_oversized
            )
        ],
    )
    with assert_raises(check=_is_unsupported):
        _ = with_attributes.normalize_to[Hooks.ExecutionConfigType]()

    var shared_mem = GridBlockLaunchConfig(
        grid_dim=Dim(4), block_dim=Dim(8), shared_mem_bytes=64
    )
    with assert_raises(check=_is_unsupported):
        _ = shared_mem.normalize_to[Hooks.ExecutionConfigType]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
