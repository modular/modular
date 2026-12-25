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

"""Apple GPU targets, each carrying the Metal stdlib and MAX plugins."""

from std.sys import CompilationTarget

from std._gpu.host.info import (
    AcceleratorArchitectureFamily,
    GPUInfo,
    TargetAccelerator,
    TargetAcceleratorCollection,
    TargetAcceleratorType,
    TargetInfo,
    _k,
    _kb,
    _supported_archs_line,
)
from std._plugin.metal import MetalPlugin

from . import MetalMaxPlugin

comptime METAL_PLUGINS = TypeList.Of[
    Trait=AnyType, MetalPlugin, MetalMaxPlugin
]().values
"""The `opaque_plugin` payload of every Apple target."""

comptime _metal_plugins_with[info: GPUInfo] = TypeList._Concat[
    METAL_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


struct MetalTargets(TargetAcceleratorCollection):
    """Apple GPU targets that the Metal plugins contribute."""

    comptime vendor_name: String = "Apple"

    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        TargetAccelerator[MetalM1,       ["apple-m1"       ]],
        TargetAccelerator[MetalM1Metal4, ["apple-m1-metal4"]],
        TargetAccelerator[MetalM2,       ["apple-m2"       ]],
        TargetAccelerator[MetalM2Metal4, ["apple-m2-metal4"]],
        TargetAccelerator[MetalM3,       ["apple-m3"       ]],
        TargetAccelerator[MetalM3Metal4, ["apple-m3-metal4"]],
        TargetAccelerator[MetalM4,       ["apple-m4"       ]],
        TargetAccelerator[MetalM4Metal4, ["apple-m4-metal4"]],
        TargetAccelerator[MetalM5,       ["apple-m5"       ]],
        TargetAccelerator[MetalM5Metal4, ["apple-m5-metal4"]],
        TargetAccelerator[MetalM6,       ["apple-m6"       ]],
        TargetAccelerator[MetalM6Metal4, ["apple-m6-metal4"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # "metal:4" -> "apple-m4". Idempotent: a canonical "apple-m4" has no
        # "metal:" substring to rewrite.
        return target_arch0.replace("metal:", "apple-m")

    @staticmethod
    def supported_archs_message() -> String:
        return String(
            "  ",
            _supported_archs_line[Self](),
            "\n  See:",
            " https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf",
            "\n\n",
        )


# ===-----------------------------------------------------------------------===#
# Apple Architecture Families
# ===-----------------------------------------------------------------------===#

comptime AppleMetalFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=32 * 32,
    shared_memory_per_multiprocessor=32 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""Apple Metal GPU architecture family."""


# ===-----------------------------------------------------------------------===#
# Apple Silicon
# ===-----------------------------------------------------------------------===#


comptime MetalM1 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m1", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M1",
                api="metal",
                arch_name="apple-m1",
                compute=3.0,  # Metal version 3.0
                version="metal_3",
                sm_count=8,  # M1 has 8 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M1 Metal GPU."""


comptime MetalM2 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m2", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M2",
                api="metal",
                arch_name="apple-m2",
                compute=3.0,  # Metal version 3.0
                version="metal_3",
                sm_count=10,  # M2 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M2 Metal GPU."""


comptime MetalM3 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m3", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M3",
                api="metal",
                arch_name="apple-m3",
                compute=3.0,  # Metal version 3.0 for M3
                version="metal_3",
                sm_count=10,  # M3 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M3 Metal GPU."""


comptime MetalM4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m4", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M4",
                api="metal",
                arch_name="apple-m4",
                compute=3.0,  # Metal version 3.0 for M4
                version="metal_3",
                sm_count=10,  # M4 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M4 Metal GPU."""


comptime MetalM5 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m5", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M5",
                api="metal",
                arch_name="apple-m5",
                compute=3.0,  # Metal version 3.0 for M5
                version="metal_3",
                sm_count=10,  # M5 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M5 Metal GPU."""


comptime MetalM6 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m6", `,
        `features = "+metal3_2,+air2_7_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M6",
                api="metal",
                arch_name="apple-m6",
                compute=3.0,  # Metal version 3.0 for M6
                version="metal_3",
                sm_count=12,  # M6 has 12 GPU cores (verified on Apple M6)
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M6 Metal GPU."""


comptime MetalM1Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m1", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M1 Metal4",
                api="metal",
                arch_name="apple-m1-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=8,  # M1 has 8 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M1 Metal GPU with Metal 4.0."""


comptime MetalM2Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m2", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M2 Metal4",
                api="metal",
                arch_name="apple-m2-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=10,  # M2 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M2 Metal GPU with Metal 4.0."""


comptime MetalM3Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m3", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M3 Metal4",
                api="metal",
                arch_name="apple-m3-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=10,  # M3 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M3 Metal GPU with Metal 4.0."""


comptime MetalM4Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m4", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M4 Metal4",
                api="metal",
                arch_name="apple-m4-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=10,  # M4 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M4 Metal GPU with Metal 4.0."""


comptime MetalM5Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m5", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M5 Metal4",
                api="metal",
                arch_name="apple-m5-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=10,  # M5 has 10 GPU cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M5 Metal GPU with Metal 4.0."""


comptime MetalM6Metal4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "air64-apple-macosx", `,
        `stdlib_plugin = "metal", `,
        `arch = "apple-m6", `,
        `features = "+metal4_0,+air2_8_0", `,
        `data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _metal_plugins_with[
            GPUInfo.from_family(
                family=AppleMetalFamily,
                name="M6 Metal4",
                api="metal",
                arch_name="apple-m6-metal4",
                compute=4.0,  # Metal 4.0, requires macOS 26
                version="metal_4",
                sm_count=12,  # M6 has 12 GPU cores (verified on Apple M6)
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for M6 Metal GPU with Metal 4.0."""
