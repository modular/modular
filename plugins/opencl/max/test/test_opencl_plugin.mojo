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
"""Tests the OpenCL targets, their names and their stdlib plugin."""

from std.sys.info import stdlib_plugin
from std.testing import TestSuite, assert_equal

from std._gpu.host.info import TargetAccelerator
from max._plugin._overlay import TARGETS
from max._plugin.opencl.std_plugin import (
    OpenCLPlugin,
    OpenCLPluginHooks,
)
from max._plugin.opencl.targets import (
    INTEL_ARC_B580,
    INTEL_CPU,
    OpenCLTargetCollection,
    POCL_CPU,
    _bmg_g21_target,
    _intel_cpu_target,
    _pocl_cpu_target,
)


def test_targets_name_opencl_plugin() raises:
    assert_equal(
        stdlib_plugin[_bmg_g21_target._mlir_value](),
        StringLiteral[OpenCLPlugin.name]().as_string_slice(),
    )
    assert_equal(
        stdlib_plugin[_pocl_cpu_target._mlir_value](),
        StringLiteral[OpenCLPlugin.name]().as_string_slice(),
    )
    assert_equal(
        stdlib_plugin[_intel_cpu_target._mlir_value](),
        StringLiteral[OpenCLPlugin.name]().as_string_slice(),
    )


def test_targets_select_opencl_plugin_hooks() raises:
    comptime bmg = _bmg_g21_target
    comptime assert bmg.stdlib_plugin == OpenCLPluginHooks[bmg]
    comptime pocl = _pocl_cpu_target
    comptime assert pocl.stdlib_plugin == OpenCLPluginHooks[pocl]
    comptime intel_cpu = _intel_cpu_target
    comptime assert intel_cpu.stdlib_plugin == OpenCLPluginHooks[intel_cpu]


def test_targets_are_gpus() raises:
    # `.gpu` routes the stdlib's GPU primitives (ids, barriers, shared memory)
    # through this plugin's hooks.
    comptime assert _bmg_g21_target.is_gpu()
    comptime assert _pocl_cpu_target.is_gpu()
    comptime assert _intel_cpu_target.is_gpu()


def test_normalize_target_arch() raises:
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("opencl:bmg-g21"),
        "bmg-g21",
    )
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("bmg-g21"), "bmg-g21"
    )
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("opencl:pocl-cpu"),
        "pocl-cpu",
    )
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("pocl-cpu"), "pocl-cpu"
    )
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("opencl:intel-cpu"),
        "intel-cpu",
    )
    assert_equal(
        OpenCLTargetCollection.normalize_target_arch("intel-cpu"), "intel-cpu"
    )


def _assert_resolves[name: StaticString, expected_arch: StaticString]() raises:
    # The lookup runs over every collection, so this also proves no other
    # collection claims the name.
    comptime info = TargetAccelerator.FromArch[name, TARGETS].gpu_info
    assert_equal(info.api, "opencl")
    assert_equal(info.arch_name, expected_arch)


def test_from_arch_resolves_names() raises:
    comptime assert (
        TargetAccelerator.FromArch["b580", TARGETS].gpu_info
        == INTEL_ARC_B580.gpu_info
    )
    comptime assert (
        TargetAccelerator.FromArch["pocl-cpu", TARGETS].gpu_info
        == POCL_CPU.gpu_info
    )
    comptime assert (
        TargetAccelerator.FromArch["intel-cpu", TARGETS].gpu_info
        == INTEL_CPU.gpu_info
    )
    _assert_resolves["bmg-g21", "bmg-g21"]()
    _assert_resolves["b580", "bmg-g21"]()
    _assert_resolves["arc-b580", "bmg-g21"]()
    _assert_resolves["opencl:bmg-g21", "bmg-g21"]()
    _assert_resolves["pocl-cpu", "pocl-cpu"]()
    _assert_resolves["opencl:pocl-cpu", "pocl-cpu"]()
    _assert_resolves["intel-cpu", "intel-cpu"]()
    _assert_resolves["opencl:intel-cpu", "intel-cpu"]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
