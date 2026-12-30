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
"""Registers the OpenCL devices this plugin drives as target accelerators.

Four devices: the Intel Arc B580 (`bmg-g21`) and the Intel UHD Graphics 630
(`cfl`) through the Intel OpenCL GPU runtime, the host CPU (`intel-cpu`)
through the Intel oneAPI OpenCL CPU runtime, and the PoCL CPU device
(`pocl-cpu`). Every `GPUInfo` number comes from an OpenCL device query; the
plugin's `docs/driver-plugin.md` records the readings, and each number names
its query.

## Why a plugin needs this

`--target-accelerator=opencl:<arch>`, which this plugin's copts toolchain
supplies per device, makes `has_accelerator()` true. `DeviceContext` then
resolves `default_device_info` with `TargetAccelerator.FromArch` over the
collections in `TARGETS` (`max/_plugin/_overlay.mojo`). The lookup requires
exactly one matching entry, or host code stops compiling. The plugin's max
overlay appends `OpenCLTargetCollection` to `TARGETS`.

## Constraints on the strings

1. **`GPUInfo.api` must equal the `name@` prefix of the plugin's
   `MODULAR_DRIVER_PLUGINS` entry** (`driver_plugins` in
   `bazel/toolchain/BUILD.bazel`). `number_of_devices()` defaults to this API,
   and the HAL DeviceContext matches it case-insensitively against that
   name. A mismatch reports zero devices and no error.

2. **The API name must not be `cpu` or `gpu`.** The HAL skips a driver named
   `cpu` when it loads the accelerator plugin, and `gpu` is the wildcard
   that matches any accelerator driver.

3. **`arch_name` must equal the driver's `"arch"` device property.** The HAL
   reports that property as the device's arch.

4. **No other collection's normalizer may turn an architecture into one of
   that collection's values.** The lookup runs every collection's own
   `normalize_target_arch` over the raw string and requires exactly one entry
   to match. Arch names are global: `CudaTargets` rewrites any `sm` substring
   and `HipTargets` owns `mi*` names, so no name here contains `sm` or starts
   with `mi`.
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

from . import OpenCLMaxPlugin
from .std_plugin import OpenCLPlugin

comptime OPENCL_PLUGINS = TypeList.Of[
    Trait=AnyType, OpenCLPlugin, OpenCLMaxPlugin
]().values
"""The `opaque_plugin` payload of every OpenCL target."""

comptime _opencl_plugins_with[info: GPUInfo] = TypeList._Concat[
    OPENCL_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


struct OpenCLTargetCollection(TargetAcceleratorCollection):
    """OpenCL devices that this plugin contributes."""

    comptime vendor_name: String = "OpenCL"

    # An alias is only another name for the same die, never a family name.
    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        TargetAccelerator[INTEL_ARC_B580, ["bmg-g21", "b580", "arc-b580"]],
        TargetAccelerator[INTEL_UHD_630,  ["cfl", "uhd630"]],
        TargetAccelerator[POCL_CPU,       ["pocl-cpu"]],
        TargetAccelerator[INTEL_CPU,      ["intel-cpu"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # "opencl:bmg-g21" -> "bmg-g21". Idempotent: a canonical name has no
        # "opencl:" substring to rewrite.
        return target_arch0.replace("opencl:", "")


# Every target is SPIR-V: only `spirv*` triples have an LLVM backend, not
# `spir64`. The data layout is the one clang uses for `spirv64`; `G1` puts
# globals in address space 1 (CrossWorkgroup).


# ===-----------------------------------------------------------------------===#
# Intel Arc B580 (bmg-g21)
# ===-----------------------------------------------------------------------===#

comptime BmgG21Family = AcceleratorArchitectureFamily(
    # Largest of CL_DEVICE_SUB_GROUP_SIZES_INTEL (16 32).
    warp_size=32,
    # OpenCL reports no per-compute-unit thread limit, so this repeats
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    threads_per_multiprocessor=1024,
    # CL_DEVICE_LOCAL_MEM_SIZE.
    shared_memory_per_multiprocessor=128 * _kb,
    # OpenCL cannot report the register-file size; zero rather than a guess,
    # because it feeds occupancy math.
    max_registers_per_block=0,
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    max_thread_block_size=1024,
)
"""Architecture family of the Intel Arc B580."""


comptime INTEL_ARC_B580 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv64-unknown-unknown", `,
        `arch = "bmg-g21", `,
        `stdlib_plugin = "opencl", `,
        `features = "", `,
        `data_layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1", `,
        `index_bit_width = 64, `,
        `simd_bit_width = 64, `,
        `accelerator_arch = "opencl",`,
        `opaque_plugin = `,
        _opencl_plugins_with[
            GPUInfo.from_family(
                family=BmgG21Family,
                name="Intel Arc B580",
                # See constraints 1 and 2 in the module docstring.
                api="opencl",
                # See constraint 3 in the module docstring.
                arch_name="bmg-g21",
                # CL_DEVICE_IP_VERSION_INTEL 0x05004000, decoded as
                # major.minor.revision with the cl_version packing.
                compute=20.4,
                version="20.4.0",
                # CL_DEVICE_MAX_COMPUTE_UNITS.
                sm_count=160,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for the Intel Arc B580."""


# ===-----------------------------------------------------------------------===#
# Intel UHD Graphics 630 (cfl)
# ===-----------------------------------------------------------------------===#

comptime CflFamily = AcceleratorArchitectureFamily(
    # Largest of CL_DEVICE_SUB_GROUP_SIZES_INTEL (8 16 32).
    warp_size=32,
    # OpenCL reports no per-compute-unit thread limit, so this repeats
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    threads_per_multiprocessor=256,
    # CL_DEVICE_LOCAL_MEM_SIZE.
    shared_memory_per_multiprocessor=64 * _kb,
    # OpenCL cannot report the register-file size; zero rather than a guess,
    # because it feeds occupancy math.
    max_registers_per_block=0,
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    max_thread_block_size=256,
)
"""Architecture family of the Intel UHD Graphics 630."""


comptime INTEL_UHD_630 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv64-unknown-unknown", `,
        `arch = "cfl", `,
        `stdlib_plugin = "opencl", `,
        `features = "", `,
        `data_layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1", `,
        `index_bit_width = 64, `,
        `simd_bit_width = 64, `,
        `accelerator_arch = "opencl",`,
        `opaque_plugin = `,
        _opencl_plugins_with[
            GPUInfo.from_family(
                family=CflFamily,
                name="Intel UHD Graphics 630",
                # See constraints 1 and 2 in the module docstring.
                api="opencl",
                # See constraint 3 in the module docstring.
                arch_name="cfl",
                # CL_DEVICE_IP_VERSION_INTEL 0x02408009, decoded as
                # major.minor.revision with the cl_version packing.
                compute=9.8,
                version="9.8.9",
                # CL_DEVICE_MAX_COMPUTE_UNITS.
                sm_count=24,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for the Intel UHD Graphics 630."""


# ===-----------------------------------------------------------------------===#
# PoCL CPU device (pocl-cpu)
# ===-----------------------------------------------------------------------===#

# PoCL's CPU device reports the host, so these numbers are those of the machine
# the printout came from (a 14-core macOS laptop). They feed only heuristics.
comptime PoclCpuFamily = AcceleratorArchitectureFamily(
    # A CPU device has no lanes that execute in lockstep, so a sub-group is
    # one work-item.
    warp_size=1,
    # OpenCL reports no per-compute-unit thread limit, so this repeats
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    threads_per_multiprocessor=4096,
    # CL_DEVICE_LOCAL_MEM_SIZE.
    shared_memory_per_multiprocessor=64 * _kb,
    # OpenCL cannot report the register-file size; zero rather than a guess,
    # because it feeds occupancy math.
    max_registers_per_block=0,
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    max_thread_block_size=4096,
)
"""Architecture family of the PoCL CPU device."""


comptime POCL_CPU = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv64-unknown-unknown", `,
        `arch = "pocl-cpu", `,
        `stdlib_plugin = "opencl", `,
        `features = "", `,
        `data_layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1", `,
        `index_bit_width = 64, `,
        `simd_bit_width = 64, `,
        `accelerator_arch = "opencl",`,
        `opaque_plugin = `,
        _opencl_plugins_with[
            GPUInfo.from_family(
                family=PoclCpuFamily,
                name="PoCL CPU",
                # See constraints 1 and 2 in the module docstring.
                api="opencl",
                # See constraint 3 in the module docstring.
                arch_name="pocl-cpu",
                # A CPU device has no IP version; CL_DEVICE_VERSION ("OpenCL 3.0
                # PoCL ...") gives the OpenCL version it implements.
                compute=3.0,
                version="opencl_3.0",
                # CL_DEVICE_MAX_COMPUTE_UNITS.
                sm_count=14,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for the PoCL CPU device."""


# ===-----------------------------------------------------------------------===#
# Intel oneAPI OpenCL CPU device (intel-cpu)
# ===-----------------------------------------------------------------------===#

# The Intel CPU runtime reports the host, so these numbers are those of the
# machine the printout came from (a 32-thread desktop). They feed only
# heuristics.
comptime IntelCpuFamily = AcceleratorArchitectureFamily(
    # One of CL_DEVICE_SUB_GROUP_SIZES_INTEL (4 8 16 32 64). A kernel that
    # depends on the width pins it with `intel_reqd_sub_group_size`.
    # TODO(opencl): an unpinned kernel gets the width the runtime
    # picks, which can differ from 16. Pin every kernel, or read the width,
    # before MAX gets warp shuffle or `lane_id` hooks for OpenCL.
    warp_size=16,
    # OpenCL reports no per-compute-unit thread limit, so this repeats
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    threads_per_multiprocessor=8192,
    # CL_DEVICE_LOCAL_MEM_SIZE.
    shared_memory_per_multiprocessor=256 * _kb,
    # OpenCL cannot report the register-file size; zero rather than a guess,
    # because it feeds occupancy math.
    max_registers_per_block=0,
    # CL_DEVICE_MAX_WORK_GROUP_SIZE.
    max_thread_block_size=8192,
)
"""Architecture family of the Intel oneAPI OpenCL CPU device."""


comptime INTEL_CPU = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "spirv64-unknown-unknown", `,
        `arch = "intel-cpu", `,
        `stdlib_plugin = "opencl", `,
        `features = "", `,
        `data_layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1", `,
        `index_bit_width = 64, `,
        `simd_bit_width = 64, `,
        `accelerator_arch = "opencl",`,
        `opaque_plugin = `,
        _opencl_plugins_with[
            GPUInfo.from_family(
                family=IntelCpuFamily,
                name="Intel OpenCL CPU",
                # See constraints 1 and 2 in the module docstring.
                api="opencl",
                # See constraint 3 in the module docstring.
                arch_name="intel-cpu",
                # A CPU device has no IP version; CL_DEVICE_VERSION ("OpenCL 3.1
                # (Build 0)") gives the OpenCL version it implements.
                compute=3.1,
                version="opencl_3.1",
                # CL_DEVICE_MAX_COMPUTE_UNITS.
                sm_count=32,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for the Intel oneAPI OpenCL CPU device."""
