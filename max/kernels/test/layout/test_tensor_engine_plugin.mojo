# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests for the `layout._plugin` `TensorEngine` hooks.

`LayoutPluginHooks.TensorEngineFor` answers "which engine backs a tile in this
address space on this backend". A target picks its backend from its
`opaque_plugin` payload, else from the `LAYOUT_PLUGINS` registry. The backend
and the address space together pick out exactly one engine: some targets want
one engine for every space, others a different one per space.

In the default build every combination answers `DefaultEngine`, so these tests
are a guard: they pin that inertness, so an accidental arm cannot silently
retype every graph-compiler tensor argument, and they cover each
`stdlib_plugin` value an in-tree target actually sets as well as each address
space a tile is realistically placed in.
"""

from std._gpu.host.info import TargetAccelerator, TargetAcceleratorCollection
from std._plugin import CurrentPlugin, DefaultPluginHooks
from std.builtin.variadics import TypeList
from std.collections.string.string_span import _get_kgen_string
from std.memory import AddressSpace
from std.sys.info import CompilationTarget
from std.testing import assert_equal, TestSuite

from max._plugin.cuda.targets import CudaTargets
from max._plugin.hip.targets import HipTargets
from max._plugin.metal.targets import MetalTargets

from layout import (
    CurrentLayoutPlugin,
    CurrentTensorEngine,
    DefaultEngine,
    DefaultLayoutPlugin,
    GlobalAddressSpaceForTarget,
    LayoutPluginForTarget,
    LayoutPluginHooks,
    TensorEngine,
    TensorEngineForTarget,
    TensorLayout,
    row_major,
)

comptime _DEFAULT = DefaultEngine[element_width=1]

# An engine and a global space that no in-tree backend picks, so a test that
# sees them knows the payload's plugin was selected.
comptime _PAYLOAD_ENGINE = DefaultEngine[element_width=2]
comptime _PAYLOAD_GLOBAL_SPACE = AddressSpace.global


struct PayloadLayoutPlugin(LayoutPluginHooks):
    """A layout plugin that reaches a target only through its payload."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["payload"]()

    comptime TensorEngineFor[
        L: TensorLayout, A: AddressSpace
    ]: TensorEngine = _PAYLOAD_ENGINE

    comptime global_address_space: AddressSpace = _PAYLOAD_GLOBAL_SPACE


# A payload naming a layout plugin, as a target table shipped with a backend
# would write it: `LAYOUT_PLUGINS` does not have to list the backend.
comptime _payload_target = __mlir_attr[
    `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
    `opaque_plugin = `,
    TypeList.Of[PayloadLayoutPlugin]().values,
    `, `,
    `arch = "sm_80", `,
    `features = "+ptx81", `,
    `data_layout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
    `simd_bit_width = 128,`,
    `index_bit_width = 64`,
    `> : !kgen.target`,
]

comptime _LAYOUT = type_of(row_major[4, 8]())

comptime _TARGETS = TypeList.Of[
    Trait=TargetAcceleratorCollection, CudaTargets, HipTargets, MetalTargets
]()

comptime _target[arch: StaticString] = TargetAccelerator.FromArch[
    arch, _TARGETS
].mlir_target

# The spaces a tile actually lands in: graph-compiler arguments and device
# globals are GENERIC, on-chip staging is SHARED, and per-thread scratch is
# LOCAL. An accelerator is most likely to want a distinct engine across exactly
# this split, so all three are pinned rather than just the default.
comptime _SPACES = [
    AddressSpace.generic,
    AddressSpace.global,
    AddressSpace.shared,
    AddressSpace.local,
]


def test_current_target_resolves_to_default_engine() raises:
    """The host build has no `stdlib_plugin`, so it takes the defaults."""
    comptime assert (
        CurrentPlugin == DefaultPluginHooks[CompilationTarget.current()]
    ), "the host build should select DefaultPluginHooks"
    comptime assert (
        CurrentLayoutPlugin == DefaultLayoutPlugin
    ), "the host build should select DefaultLayoutPlugin"
    comptime assert (
        CurrentTensorEngine[_LAYOUT, AddressSpace.generic] == _DEFAULT
    ), (
        "the default build must resolve to DefaultEngine; an arm has changed"
        " what every unannotated tile is backed by"
    )
    assert_equal(
        CurrentTensorEngine[_LAYOUT, AddressSpace.generic]._BASE_TYPE_NAME,
        "DefaultEngine",
    )
    assert_equal(
        CurrentTensorEngine[_LAYOUT, AddressSpace.generic].element_size, 1
    )


def test_every_address_space_resolves_to_default_engine() raises:
    """No in-tree backend splits its engine by address space."""
    comptime for space in _SPACES:
        comptime assert CurrentTensorEngine[_LAYOUT, space] == _DEFAULT, (
            "an address space has acquired its own engine; every in-tree"
            " backend is pointer-addressable in all of them"
        )


def test_dynamic_layout_resolves_to_default_engine() raises:
    """`DefaultEngine` does not read the layout, so a dynamic one is fine.

    A backend whose engine bakes in the tile's extents rejects a dynamic layout
    instead; the Trainium plugin's test pins that error.
    """
    comptime Dynamic = type_of(row_major((4, 8)))
    comptime assert not Dynamic.all_dims_known
    comptime for space in _SPACES:
        comptime assert (
            CurrentTensorEngine[Dynamic, space] == _DEFAULT
        ), "a dynamic layout must resolve to DefaultEngine in the default build"


def test_unregistered_backends_fall_back_to_default_plugin() raises:
    """In-tree backends have no `LAYOUT_PLUGINS` entry of their own."""
    comptime assert (
        LayoutPluginForTarget[_target["sm_100a"]] == DefaultLayoutPlugin
    ), "an unregistered stdlib_plugin must take DefaultLayoutPlugin"


def test_payload_plugin_is_selected() raises:
    """A layout plugin in the target's payload wins over `LAYOUT_PLUGINS`."""
    comptime assert (
        LayoutPluginForTarget[_payload_target] == PayloadLayoutPlugin
    ), "a target must take the layout plugin its payload names"
    comptime assert (
        TensorEngineForTarget[_payload_target, _LAYOUT] == _PAYLOAD_ENGINE
    ), "the payload plugin must pick the engine"
    comptime assert (
        GlobalAddressSpaceForTarget[_payload_target] == _PAYLOAD_GLOBAL_SPACE
    ), "the payload plugin must pick the global address space"


def test_payload_without_layout_plugin_falls_back() raises:
    """A payload that names only other plugins keeps the registry fallback."""
    comptime assert (
        GlobalAddressSpaceForTarget[_target["sm_100a"]] == AddressSpace.generic
    ), "a CUDA target must keep the default global address space"


def test_cuda_targets_resolve_to_default_engine() raises:
    """`stdlib_plugin = "cuda"`, covering every NVIDIA target."""
    comptime assert (
        TensorEngineForTarget[_target["sm_100a"], _LAYOUT] == _DEFAULT
    ), "B200 must resolve to DefaultEngine"
    comptime assert (
        TensorEngineForTarget[_target["sm_80"], _LAYOUT] == _DEFAULT
    ), "A100 must resolve to DefaultEngine"


def test_hip_target_resolves_to_default_engine() raises:
    """`stdlib_plugin = "hip"`, covering every AMD target."""
    comptime assert (
        TensorEngineForTarget[_target["gfx942"], _LAYOUT] == _DEFAULT
    ), "MI300X must resolve to DefaultEngine"


def test_metal_target_resolves_to_default_engine() raises:
    """`stdlib_plugin = "metal"`, covering every Apple target."""
    comptime assert (
        TensorEngineForTarget[_target["apple-m3"], _LAYOUT] == _DEFAULT
    ), "Apple M3 must resolve to DefaultEngine"


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
