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
"""Tests the Vulkan MAX plugin's target selection and launch config."""

from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal, assert_raises

from std._gpu.host.info import TargetAccelerator
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED, HALError
from max._plugin import MaxPluginForTarget
from max._plugin._overlay import TARGETS
from max._plugin.vulkan import VulkanMaxPluginHooks
from max._plugin.vulkan.targets import LAVAPIPE, RDNA
from max.gpu.host import Dim, GridBlockLaunchConfig


def test_targets_select_vulkan_max_plugin() raises:
    comptime rdna = RDNA
    comptime assert MaxPluginForTarget[rdna] == VulkanMaxPluginHooks[rdna]
    comptime lavapipe = LAVAPIPE
    comptime assert (
        MaxPluginForTarget[lavapipe] == VulkanMaxPluginHooks[lavapipe]
    )


def test_warp_size_per_target() raises:
    assert_equal(VulkanMaxPluginHooks[RDNA].warp_size, 64)
    assert_equal(VulkanMaxPluginHooks[LAVAPIPE].warp_size, 8)


def test_warp_size_of_built_target() raises:
    comptime selected = TargetAccelerator.FromArch[_accelerator_arch(), TARGETS]
    comptime arch = selected.gpu_info.arch_name
    comptime warp_size = MaxPluginForTarget[selected.target].warp_size
    print("arch:", arch)
    print("warp_size:", warp_size)
    comptime if arch == "rdna":
        assert_equal(warp_size, 64)
    elif arch == "lavapipe":
        assert_equal(warp_size, 8)
    else:
        raise Error(t"unexpected Vulkan arch: {arch}")


def _is_unsupported(e: HALError) -> Bool:
    return e.status == STATUS_UNSUPPORTED


def test_normalize_to_rejects_dynamic_shared_memory() raises:
    comptime Hooks = VulkanMaxPluginHooks[LAVAPIPE]

    var grid_block = GridBlockLaunchConfig(grid_dim=Dim(4), block_dim=Dim(64))
    _ = grid_block.normalize_to[Hooks.ExecutionConfigType]()

    var shared_mem = GridBlockLaunchConfig(
        grid_dim=Dim(4), block_dim=Dim(64), shared_mem_bytes=64
    )
    with assert_raises(check=_is_unsupported):
        _ = shared_mem.normalize_to[Hooks.ExecutionConfigType]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
