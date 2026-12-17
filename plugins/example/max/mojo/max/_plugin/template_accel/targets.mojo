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
"""Registers this template's mock accelerator as a target accelerator.

**There is no such hardware.** Every value here is invented, and the numbers
are deliberately round and small so nobody mistakes them for a real part's
specifications. What is real is the *wiring*.

## Why a plugin needs this

`--target-accelerator=template:templateisa`, which this plugin's copts
toolchain supplies, makes `has_accelerator()` true. `DeviceContext` then
resolves `default_device_info` with `TargetAccelerator.FromArch` over the
collections in `TARGETS` (`max/_plugin/_overlay.mojo`). The lookup requires
exactly one matching entry, or host code stops compiling. The plugin's max
overlay appends `TemplateTargets` to `TARGETS`.

## Constraints on the strings

1. **`GPUInfo.api` must equal the `name@` prefix of the plugin's
   `MODULAR_DRIVER_PLUGINS` entry** (`driver_plugin_name` in
   `bazel/toolchain/BUILD.bazel`). `number_of_devices()` defaults to this API,
   and the HAL DeviceContext matches it case-insensitively against that
   name. A mismatch reports zero devices and no error.

2. **The API name must not be `cpu` or `gpu`.** The HAL skips a driver named
   `cpu` when it loads the accelerator plugin, and `gpu` is the wildcard
   that matches any accelerator driver.

3. **`arch_name` must equal the driver's `"arch"` device property.** The HAL
   reports that property as the device's arch.

4. **No other collection's normalizer may turn the architecture into one of
   that collection's values.** The lookup runs every collection's own
   `normalize_target_arch` over the raw string and requires exactly one entry
   to match. `template:templateisa` matches nothing outside this collection.
"""

from std.sys import CompilationTarget

from std._gpu.host.info import (
    AcceleratorArchitectureFamily,
    GPUInfo,
    TargetAccelerator,
    TargetAcceleratorCollection,
    TargetAcceleratorType,
    TargetInfo,
)

from .max_plugin import TemplateMaxPlugin
from .std_plugin import TemplateStdPlugin

comptime TEMPLATE_PLUGINS = TypeList.Of[
    Trait=AnyType, TemplateStdPlugin, TemplateMaxPlugin
]().values
"""The `opaque_plugin` payload of the template target."""

comptime _template_plugins_with[info: GPUInfo] = TypeList._Concat[
    TEMPLATE_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


struct TemplateTargets(TargetAcceleratorCollection):
    comptime vendor_name: String = "Template"

    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        TargetAccelerator[_templateisa_target.gpu_info(), _templateisa_target, ["templateisa"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # Strips the `<api>:` prefix, turning `"template:templateisa"` into the
        # `"templateisa"` CLI value above. Must stay idempotent.
        return target_arch0.replace("template:", "")


# Invented. A real backend replaces every number here with one it can point at
# a datasheet or a runtime query for.
comptime TemplateAccelFamily = AcceleratorArchitectureFamily(
    # The lanes that execute in lockstep, like a warp or wavefront.
    warp_size=8,
    threads_per_multiprocessor=32,
    shared_memory_per_multiprocessor=16 * 1024,
    # Left at zero rather than invented: it feeds occupancy math.
    max_registers_per_block=0,
    max_thread_block_size=64,
)
"""Fictional architecture family for this template's mock accelerator."""


# The triple names no real backend. That is safe only because this template
# compiles no kernels: the triple reaches LLVM only on the offload paths.
# `data_layout` is empty on purpose; an empty layout is valid, invented text
# is not.
comptime _templateisa_target = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "templateisa-unknown-unknown", `,
        `arch = "templateisa", `,
        `stdlib_plugin = "template", `,
        `features = "", `,
        `data_layout = "", `,
        `index_bit_width = 64, `,
        `simd_bit_width = 64, `,
        `accelerator_arch = "template",`,
        `opaque_plugin = `,
        _template_plugins_with[
            GPUInfo.from_family(
                family=TemplateAccelFamily,
                name="Template Accelerator",
                # See constraints 1 and 2 in the module docstring.
                api="template",
                # See constraint 3 in the module docstring.
                arch_name="templateisa",
                # A device version number; 1.0 is a placeholder.
                compute=1.0,
                version="templateisa",
                sm_count=4,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Fictional target configuration for this template's mock accelerator."""
