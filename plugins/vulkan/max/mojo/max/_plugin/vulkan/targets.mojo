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
"""Registers the Vulkan target accelerators this plugin drives.

Two archs: `rdna` for AMD RDNA/RDNA2 Vulkan devices (Mesa RADV, including the
Steam Deck's VanGogh APU, pinned to 64-lane subgroups) and `lavapipe` for Mesa
Lavapipe software Vulkan (8-lane subgroups). Every GPUInfo number comes from
`vkGetPhysicalDeviceProperties` / `vkGetPhysicalDeviceProperties2`, recorded in
docs/driver-plugin.md.

Constraints on the strings, as in the other hardware plugins:
- `GPUInfo.api` ("vulkan") equals the `name@` prefix of
  `MODULAR_DRIVER_PLUGINS`, and is neither `cpu` nor `gpu`.
- `GPUInfo.arch_name` equals the driver's `"arch"` device property, computed by
  the driver from the Vulkan device name and vendor ID.
- No name contains `sm` or starts with `mi`, which CUDA/HIP normalizers claim.
"""

from std.sys import CompilationTarget

from std._gpu.host.info import (
    AcceleratorArchitectureFamily,
    GPUInfo,
    TargetAccelerator,
    TargetAcceleratorCollection,
    TargetAcceleratorType,
    TargetInfo,
    _kb,
)

from . import VulkanMaxPlugin
from .std_plugin import VulkanPlugin

comptime VULKAN_PLUGINS = TypeList.Of[
    Trait=AnyType, VulkanPlugin, VulkanMaxPlugin
]().values
"""The `opaque_plugin` payload of every Vulkan target."""

comptime _vulkan_plugins_with[info: GPUInfo] = TypeList._Concat[
    VULKAN_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


struct VulkanTargetCollection(TargetAcceleratorCollection):
    """Vulkan compute devices that this plugin contributes."""

    comptime vendor_name: String = "Vulkan"

    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        TargetAccelerator[RDNA,     ["rdna"]],
        TargetAccelerator[LAVAPIPE, ["lavapipe"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # "vulkan:rdna" -> "rdna"; idempotent.
        return target_arch0.replace("vulkan:", "")


# Both targets use SPIR-V 1.6 logical addressing in the Vulkan 1.3
# environment. The data layout is LLVM's logical SPIR-V layout with the `ve`
# component (vector alignment) omitted, which KGEN's parser accepts; the
# backend restores the target machine's exact layout before codegen.

comptime RdnaFamily = AcceleratorArchitectureFamily(
    # Required subgroup size, pinned by the driver pipeline.
    warp_size=64,
    # maxComputeWorkGroupInvocations on RADV (VanGogh).
    threads_per_multiprocessor=1024,
    # maxComputeSharedMemorySize on RADV (VanGogh).
    shared_memory_per_multiprocessor=64 * _kb,
    # Vulkan cannot report the register-file size.
    max_registers_per_block=0,
    # maxComputeWorkGroupSize.
    max_thread_block_size=1024,
)
"""RDNA-family Vulkan devices seen through Mesa RADV."""

comptime RDNA = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv1.6-unknown-vulkan1.3-compute", `,
        `stdlib_plugin = "vulkan", `,
        `opaque_plugin = `,
        _vulkan_plugins_with[
            GPUInfo.from_family(
                family=RdnaFamily,
                name="Vulkan RDNA (64-lane subgroup)",
                api="vulkan",
                arch_name="rdna",
                compute=1.3,
                version="vulkan_1_3",
                # Steam Deck VanGogh has 8 RDNA2 compute units; Vulkan exposes
                # no portable compute-unit count.
                sm_count=8,
            )
        ],
        `,`,
        `arch = "rdna", `,
        `features = "", `,
        `data_layout = "e-i64:64-n8:16:32:64-G10", `,
        `simd_bit_width = 128`,
        `> : !kgen.target`,
    ]
]()
"""Vulkan 1.3 target for RDNA-family devices such as the Steam Deck APU."""

comptime LavapipeFamily = AcceleratorArchitectureFamily(
    # Lavapipe's subgroup size (minSubgroupSize == maxSubgroupSize == 8).
    warp_size=8,
    # maxComputeWorkGroupInvocations.
    threads_per_multiprocessor=1024,
    # maxComputeSharedMemorySize on Lavapipe.
    shared_memory_per_multiprocessor=32 * _kb,
    max_registers_per_block=0,
    max_thread_block_size=1024,
)
"""Mesa Lavapipe, the CPU Vulkan implementation used for CI and correctness."""

comptime LAVAPIPE = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv1.6-unknown-vulkan1.3-compute", `,
        `stdlib_plugin = "vulkan", `,
        `opaque_plugin = `,
        _vulkan_plugins_with[
            GPUInfo.from_family(
                family=LavapipeFamily,
                name="Mesa Lavapipe (8-lane subgroup)",
                api="vulkan",
                arch_name="lavapipe",
                compute=1.3,
                version="vulkan_1_3",
                # Lavapipe runs on the host CPU; no fixed SM count.
                sm_count=8,
            )
        ],
        `,`,
        `arch = "lavapipe", `,
        `features = "", `,
        `data_layout = "e-i64:64-n8:16:32:64-G10", `,
        `simd_bit_width = 128`,
        `> : !kgen.target`,
    ]
]()
"""Vulkan 1.3 target for Mesa Lavapipe software Vulkan."""
