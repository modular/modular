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
"""Tests the Vulkan targets, their names and their stdlib plugin."""

from std.sys.info import stdlib_plugin
from std.testing import TestSuite, assert_equal

from std._gpu.host.info import TargetAccelerator
from max._plugin._overlay import TARGETS
from max._plugin.vulkan.std_plugin import VulkanPlugin, VulkanPluginHooks
from max._plugin.vulkan.targets import (
    LAVAPIPE,
    RDNA,
    VulkanTargetCollection,
)


def test_targets_name_vulkan_plugin() raises:
    assert_equal(
        stdlib_plugin[RDNA._mlir_value](),
        StringLiteral[VulkanPlugin.name]().as_string_slice(),
    )
    assert_equal(
        stdlib_plugin[LAVAPIPE._mlir_value](),
        StringLiteral[VulkanPlugin.name]().as_string_slice(),
    )


def test_targets_select_vulkan_plugin_hooks() raises:
    comptime rdna = RDNA
    comptime assert rdna.stdlib_plugin == VulkanPluginHooks[rdna]
    comptime lavapipe = LAVAPIPE
    comptime assert lavapipe.stdlib_plugin == VulkanPluginHooks[lavapipe]


def test_targets_are_gpus() raises:
    comptime assert RDNA.is_gpu()
    comptime assert LAVAPIPE.is_gpu()


def test_normalize_target_arch() raises:
    assert_equal(
        VulkanTargetCollection.normalize_target_arch("vulkan:rdna"), "rdna"
    )
    assert_equal(VulkanTargetCollection.normalize_target_arch("rdna"), "rdna")
    assert_equal(
        VulkanTargetCollection.normalize_target_arch("vulkan:lavapipe"),
        "lavapipe",
    )
    assert_equal(
        VulkanTargetCollection.normalize_target_arch("lavapipe"), "lavapipe"
    )


def test_from_arch_resolves_names() raises:
    comptime assert (
        TargetAccelerator.FromArch["rdna", TARGETS].gpu_info
        == RDNA.gpu_info()
    )
    comptime assert (
        TargetAccelerator.FromArch["lavapipe", TARGETS].gpu_info
        == LAVAPIPE.gpu_info()
    )
    comptime info = TargetAccelerator.FromArch["vulkan:rdna", TARGETS].gpu_info
    assert_equal(info.api, "vulkan")
    assert_equal(info.arch_name, "rdna")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
