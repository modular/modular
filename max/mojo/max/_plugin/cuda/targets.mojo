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
"""NVIDIA GPU targets, each carrying the CUDA stdlib and MAX plugins."""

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
)
from std._plugin.cuda import CUDAPlugin

from . import CudaMaxPlugin

comptime CUDA_PLUGINS = TypeList.Of[
    Trait=AnyType, CUDAPlugin, CudaMaxPlugin
]().values
"""The `opaque_plugin` payload of every NVIDIA target."""

comptime _cuda_plugins_with[info: GPUInfo] = TypeList._Concat[
    CUDA_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


struct CudaTargets(TargetAcceleratorCollection):
    """NVIDIA GPU targets that the CUDA plugins contribute."""

    comptime vendor_name: String = "NVIDIA"

    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        # FIXME: GTX1060 and GTX1080Ti share `sm_61` but have different
        # `sm_count`; target resolution should differentiate them at compile time.
        TargetAccelerator[GTX1060,      []], # Could be ["sm_61"], but `sm_61` resolves to GTX1080Ti.
        TargetAccelerator[GTX1080Ti,    ["sm_61"]],
        TargetAccelerator[TeslaP100,    ["sm_60"]],
        TargetAccelerator[GTX970,       ["sm_52"]],
        TargetAccelerator[RTX2060,      ["sm_75"]],
        # Note: `sm_86` is ambiguous; it resolves to A10 rather than RTX3090.
        TargetAccelerator[RTX3090,      []], # Could be ["sm_86"], but `sm_86` resolves to A10.
        TargetAccelerator[A10,          ["sm_86"]],
        TargetAccelerator[A100,         ["sm_80"]],
        TargetAccelerator[OrinNano,     ["sm_87"]],
        TargetAccelerator[L4,           ["sm_89"]],
        TargetAccelerator[RTX4080SUPER, []], # Could be ["sm_89"], but `sm_89` resolves to L4.
        TargetAccelerator[RTX4090m,     []], # Could be ["sm_89"], but `sm_89` resolves to L4.
        TargetAccelerator[RTX4090,      []], # Could be ["sm_89"], but `sm_89` resolves to L4.
        # FIXME (KERN-1814): Unlike H100 and H200, blackwell devices (B100 vs B200)
        # architecture wise are different. We need to differentiate between them here.
        TargetAccelerator[B100,         []], # Could be ["sm_100", "sm_100a"], but both resolve to B200.
        TargetAccelerator[B200,         ["sm_100", "sm_100a"]],
        TargetAccelerator[H100,         ["sm_90", "sm_90a"]],
        TargetAccelerator[B300,         ["sm_103", "sm_103a"]],
        TargetAccelerator[Rubin,        ["sm_107", "sm_107a"]],
        TargetAccelerator[JetsonThor,   ["sm_110", "sm_110a"]],
        TargetAccelerator[RTX5090,      ["sm_120", "sm_120a"]],
        TargetAccelerator[DGXSpark,     ["sm_121", "sm_121a"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # "nvidia:sm_90a" -> "sm_90a", "nvidia:sm90" -> "sm_90",
        # "nvidia:80" -> "sm_80", "sm80" -> "sm_80".
        #
        # Keep normalization idempotent: applying it to an already normalized
        # target must not change it.
        #
        # These substring replacements must be ordered carefully, as a pattern
        # that is a prefix of an already canonical name corrupts it.
        return (
            target_arch0.replace("nvidia:sm_", "sm_")
            .replace("nvidia:sm", "sm_")
            .replace("nvidia:", "sm_")
            .replace("sm", "sm_")
            .replace("sm__", "sm_")
        )

    @staticmethod
    def supported_archs_message() -> String:
        comptime nvidia_archs = (
            "sm_52 (Maxwell), sm_60/sm_61 (Pascal), sm_75 (Turing), sm_80"
            " (Ampere A100), sm_86 (Ampere A10), sm_87 (Orin), sm_89 (Ada"
            " L4/RTX4090), sm_90/sm_90a (Hopper H100), sm_100/sm_100a"
            " (Blackwell B100/B200), sm_103/sm_103a (Blackwell B300),"
            " sm_107/sm_107a (Rubin), sm_110 (Jetson Thor),"
            " sm_120/sm_120a"
            " (Blackwell RTX5090), sm_121 (DGX Spark)"
        )
        return String(
            "  NVIDIA: ",
            nvidia_archs,
            "\n  See: https://developer.nvidia.com/cuda-gpus\n\n",
        )


# ===----------------------------------------------------------------------=== #
# Nvidia Architecture Families
# ===----------------------------------------------------------------------=== #

# NVIDIA Architecture Families
comptime NvidiaMaxwellFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=96 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Maxwell architecture family (sm_50-sm_53)."""

comptime NvidiaPascalFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=64 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Pascal architecture family (sm_60-sm_62)."""

comptime NvidiaTuringFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=64 * _kb,
    max_registers_per_block=32 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Turing architecture family (sm_75)."""

# Ampere architecture has three distinct variants based on compute capability:
# - sm_80: High-end datacenter (A100)
# - sm_86: Workstation/cloud (A10, RTX A-series)
# - sm_87: Embedded/edge (Jetson Orin)

comptime NvidiaAmpereDatacenterFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=164 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Ampere datacenter architecture family (sm_80)."""

comptime NvidiaAmpereWorkstationFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=48 * 32,
    shared_memory_per_multiprocessor=100 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Ampere workstation architecture family (sm_86)."""

comptime NvidiaAmpereEmbeddedFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=48 * 32,
    shared_memory_per_multiprocessor=164 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Ampere embedded architecture family (sm_87)."""

comptime NvidiaAdaFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=48 * 32,
    shared_memory_per_multiprocessor=100 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Ada Lovelace architecture family (sm_89)."""

comptime NvidiaHopperFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=228 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Hopper architecture family (sm_90)."""

comptime NvidiaBlackwellFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    shared_memory_per_multiprocessor=228 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Blackwell datacenter architecture family (sm_100)."""

comptime NvidiaRubinFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=64 * 32,
    # Default mode. The oversized mode gives 328 KiB per SM, but only to a
    # launch that requests it, and MAX does not request it yet. See HWABS-597.
    shared_memory_per_multiprocessor=228 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Rubin architecture family (sm_107)."""

comptime NvidiaBlackwellConsumerFamily = AcceleratorArchitectureFamily(
    warp_size=32,
    threads_per_multiprocessor=48 * 32,
    shared_memory_per_multiprocessor=100 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""NVIDIA Blackwell consumer architecture family (sm_120)."""


# ===-----------------------------------------------------------------------===#
# A100
# ===-----------------------------------------------------------------------===#

# Note: features = "+ptx81" means that the kernel should be compiled using
# PTX version 8.1. This must be less than or equal to the installed CUDA
# driver's maximum supported PTX version. Currently we hardcode this to
# PTX version 8.1 which means that you need to have a CUDA driver included with
# CUDA 12.5 toolkit. The mapping from CUDA Driver to PTX version can be found by
# looking at the PTX ISA in the versioned docs
# https://developer.nvidia.com/cuda-toolkit-archive.


comptime A100 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_80", `,
        `features = "+ptx81,+sm_80", `,
        `tune_cpu = "sm_80", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAmpereDatacenterFamily,
                name="A100",
                api="cuda",
                arch_name="ampere",
                compute=8.0,
                version="sm_80",
                sm_count=108,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA A100 GPU."""


# ===-----------------------------------------------------------------------===#
# A10
# ===-----------------------------------------------------------------------===#


comptime A10 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_86", `,
        `features = "+ptx81,+sm_86", `,
        `tune_cpu = "sm_86", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAmpereWorkstationFamily,
                name="A10",
                api="cuda",
                arch_name="ampere",
                compute=8.6,
                version="sm_86",
                sm_count=72,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA A10 GPU."""


# ===-----------------------------------------------------------------------===#
# Jetson Orin Nano
# ===-----------------------------------------------------------------------===#


comptime OrinNano = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_87", `,
        `features = "+ptx81,+sm_87", `,
        `tune_cpu = "sm_87", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAmpereEmbeddedFamily,
                name="Orin Nano",
                api="cuda",
                arch_name="ampere",
                compute=8.7,
                version="sm_87",
                sm_count=8,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA Jetson Orin Nano GPU."""


# ===-----------------------------------------------------------------------===#
# Jetson Thor
# ===-----------------------------------------------------------------------===#


comptime JetsonThor = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_110", `,
        `features = "+ptx90,+sm_110", `,
        `tune_cpu = "sm_110", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `simd_bit_width = 128,`,
        `index_bit_width = 64,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaBlackwellFamily,
                name="Jetson Thor",
                api="cuda",
                arch_name="blackwell",
                compute=11.0,
                version="sm_110",
                sm_count=20,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA Jetson Thor."""


# ===-----------------------------------------------------------------------===#
# DGX Spark
# ===-----------------------------------------------------------------------===#


comptime DGXSpark = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_121a", `,
        `features = "+ptx88,+sm_121a", `,
        `tune_cpu = "sm_121a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaBlackwellConsumerFamily,
                name="DGX Spark",
                api="cuda",
                arch_name="blackwell",
                compute=12.1,
                version="sm_121",
                sm_count=48,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA DGX Spark."""


# ===-----------------------------------------------------------------------===#
# L4
# ===-----------------------------------------------------------------------===#


comptime L4 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_89", `,
        `features = "+ptx81,+sm_89", `,
        `tune_cpu = "sm_89", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAdaFamily,
                name="L4",
                api="cuda",
                arch_name="ada",
                compute=8.9,
                version="sm_89",
                sm_count=58,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA L4 GPU."""


# ===-----------------------------------------------------------------------===#
# RTX 4080 SUPER
# ===-----------------------------------------------------------------------===#


comptime RTX4080SUPER = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_89", `,
        `features = "+ptx81,+sm_89", `,
        `tune_cpu = "sm_90a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAdaFamily,
                name="RTX4080SUPER",
                api="cuda",
                arch_name="ada lovelace",
                compute=8.9,
                version="sm_89",
                sm_count=80,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA RTX 4080 SUPER."""


# ===-----------------------------------------------------------------------===#
# RTX 4090 M
# ===-----------------------------------------------------------------------===#


comptime RTX4090m = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_89", `,
        `features = "+ptx81,+sm_89", `,
        `tune_cpu = "sm_90a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAdaFamily,
                name="RTX4090m",
                api="cuda",
                arch_name="ada lovelace",
                compute=8.9,
                version="sm_89",
                sm_count=76,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA RTX 4090 Mobile GPU."""


# ===-----------------------------------------------------------------------===#
# RTX 4090
# ===-----------------------------------------------------------------------===#


comptime RTX4090 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_89", `,
        `features = "+ptx81,+sm_89", `,
        `tune_cpu = "sm_90a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAdaFamily,
                name="RTX4090",
                api="cuda",
                arch_name="ada lovelace",
                compute=8.9,
                version="sm_89",
                sm_count=128,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA RTX 4090."""


# ===-----------------------------------------------------------------------===#
# H100
# ===-----------------------------------------------------------------------===#


comptime H100 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_90a", `,
        `features = "+ptx85,+sm_90a", `,
        `tune_cpu = "sm_90a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaHopperFamily,
                name="H100",
                api="cuda",
                arch_name="hopper",
                compute=9.0,
                version="sm_90a",
                sm_count=132,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA H100 GPU."""


# https://resources.nvidia.com/en-us-tensor-core/gtc22-whitepaper-hopper
# ===-----------------------------------------------------------------------===#
# B100 and B200
# ===-----------------------------------------------------------------------===#


comptime B200 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_100a", `,
        `features = "+ptx88,+sm_100a", `,
        `tune_cpu = "sm_100a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaBlackwellFamily,
                name="B200",
                api="cuda",
                arch_name="blackwell",
                compute=10.0,
                version="sm_100a",
                sm_count=148,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA B200 GPU."""


# https://resources.nvidia.com/en-us-blackwell-architecture
# TODO: Update once we have B100 access.
# FIXME (KERN-1814): Unlike H100 and H200, blackwell devices (B100 vs B200)
# architecture wise are different. We need to differentiate between them here.
comptime B100 = B200
"""NVIDIA B100 GPU, which shares the B200 target for now."""

# ===-----------------------------------------------------------------------===#
# B300
# ===-----------------------------------------------------------------------===#


comptime B300 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_103a", `,
        `features = "+ptx88,+sm_103a", `,
        `tune_cpu = "sm_103a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaBlackwellFamily,
                name="B300",
                api="cuda",
                arch_name="blackwell",
                compute=10.3,
                version="sm_103a",
                sm_count=160,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA B300 GPU."""


# ===-----------------------------------------------------------------------===#
# Rubin
# ===-----------------------------------------------------------------------===#


comptime Rubin = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_107a", `,
        `features = "+ptx94,+sm_107a", `,
        `tune_cpu = "sm_107a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            # Rubin is in the sm_10x family. NVIDIA lists 224 SMs, but
            # shipped boards enable 204 to 216; ours have 212. Kernels that
            # need exact residency read the SM count at run time.
            GPUInfo.from_family(
                family=NvidiaRubinFamily,
                name="Rubin",
                api="cuda",
                arch_name="rubin",
                compute=10.7,
                version="sm_107a",
                sm_count=212,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA Rubin GPU."""


def _is_sm10x_gpu(info: GPUInfo) -> Bool:
    """Returns True for any sm_10x datacenter GPU (B100, B200, B300, Rubin).

    Use this to check if the GPU supports SM100-class features. For
    architecture-specific tuning, compare against individual GPUInfo
    constants (e.g., `ctx.default_device_info == B300`).

    Args:
        info: GPU info to check.

    Returns:
        True if the GPU is an sm_10x datacenter GPU.
    """
    return (
        info == B100.gpu_info()
        or info == B200.gpu_info()
        or info == B300.gpu_info()
        or info == Rubin.gpu_info()
    )


def _is_sm12x_gpu(info: GPUInfo) -> Bool:
    """Returns True for any Blackwell consumer GPU (sm_120 / sm_121).

    Covers the RTX 50-series / RTX PRO (sm_120) and GB10 / DGX Spark (sm_121),
    which have no SM100 warp-specialized path and route block-scaled / NVFP4
    work to the cuBLASLt vendor kernels. Mirrors `_is_sm10x_gpu`.

    Args:
        info: GPU info to check.

    Returns:
        True if the GPU is a Blackwell consumer (sm_12x) GPU.
    """
    return info.compute >= 12.0 and info.compute < 13.0


def _gpc_sm_counts(info: GPUInfo) -> List[Int]:
    """Returns the SM count of each GPC on `info`, or an empty list when the
    layout is not known.

    The driver does not report the layout, so it is listed here per GPU.
    A GPU with no entry has no cluster occupancy model, and kernels that
    size clusters from it must use a launch that does not need one.

    Args:
        info: GPU info to look up.

    Returns:
        The SM count of each GPC, or an empty list.
    """
    if info == B200.gpu_info():
        return [20, 20, 20, 18, 18, 18, 18, 10, 2, 2, 2]
    # TODO(HWABS-543): Confirm the B300 layout with
    # `cuOccupancyMaxActiveClusters` on a B300.
    if info == B300.gpu_info():
        return [20, 20, 20, 20, 20, 20, 20, 20]
    return []


def _gpc_layout_sm_total(info: GPUInfo) -> Int:
    var total = 0
    for sms in _gpc_sm_counts(info):
        total += sms
    return total


def _max_resident_clusters[info: GPUInfo](cluster_size: Int) -> Optional[Int]:
    """Returns how many clusters of `cluster_size` CTAs, one CTA per SM, can
    be resident on `info` at once.

    A cluster cannot span GPCs, so each GPC holds `gpc_sms // cluster_size`
    clusters, which can be fewer than `sm_count // cluster_size`.

    Parameters:
        info: GPU info to look up.

    Args:
        cluster_size: The number of CTAs in each cluster.

    Returns:
        The resident cluster count, or None when the GPC layout of `info`
        is not known.
    """
    comptime gpcs = _gpc_sm_counts(info)
    comptime if not gpcs:
        return None
    else:
        comptime assert (
            _gpc_layout_sm_total(info) == info.sm_count
        ), t"the GPC layout of {info.name} does not sum to its SM count"
        var total = 0
        for sms in materialize[gpcs]():
            total += sms // cluster_size
        return total


# ===-----------------------------------------------------------------------===#
# RTX5090
# ===-----------------------------------------------------------------------===#


comptime RTX5090 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_120a", `,
        `features = "+ptx87,+sm_120a", `,
        `tune_cpu = "sm_120a", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaBlackwellConsumerFamily,
                name="RTX5090",
                api="cuda",
                arch_name="blackwell",
                compute=12.0,
                version="sm_120a",
                sm_count=170,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA RTX5090 GPU."""


# https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/

# ===-----------------------------------------------------------------------===#
# RTX3090
# ===-----------------------------------------------------------------------===#


comptime RTX3090 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_86", `,
        `features = "+ptx63,+sm_86", `,
        `tune_cpu = "sm_86", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaAmpereWorkstationFamily,
                name="NVIDIA GeForce RTX 3090",
                api="cuda",
                arch_name="ampere",
                compute=8.6,
                version="sm_86",
                sm_count=82,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA GeForce RTX 3090."""


# https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/

# ===-----------------------------------------------------------------------===#
# GTX1080Ti
# ===-----------------------------------------------------------------------===#


comptime GTX1080Ti = CompilationTarget[
    _mlir_value=
    # Note: GTX 1080 Ti doesn't specify tune_cpu, data_layout, or index_bit_width
    __mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_61", `,
        `features = "+ptx63,+sm_61", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaPascalFamily,
                name="NVIDIA GeForce GTX 1080 Ti",
                api="cuda",
                arch_name="pascal",
                compute=6.1,
                version="sm_61",
                sm_count=28,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA GTX 1080 Ti GPU."""


# ===-----------------------------------------------------------------------===#
# GTX1060
# ===-----------------------------------------------------------------------===#


comptime GTX1060 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_61", `,
        `features = "+ptx63,+sm_61", `,
        `tune_cpu = "sm_61", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaPascalFamily,
                name="NVIDIA GeForce GTX 1060",
                api="cuda",
                arch_name="pascal",
                compute=6.1,
                version="sm_61",
                sm_count=10,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA GTX 1060 GPU."""


# ===-----------------------------------------------------------------------===#
# GTX970
# ===-----------------------------------------------------------------------===#


comptime GTX970 = CompilationTarget[
    _mlir_value=
    # Note: GTX 970 doesn't specify tune_cpu, data_layout, or index_bit_width
    __mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_52", `,
        `features = "+ptx63,+sm_52", `,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaMaxwellFamily,
                name="NVIDIA GeForce GTX 970",
                api="cuda",
                arch_name="maxwell",
                compute=5.2,
                version="sm_52",
                sm_count=13,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA GTX 970 GPU."""


# ===-----------------------------------------------------------------------===#
# Tesla P100
# ===-----------------------------------------------------------------------===#


comptime TeslaP100 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_60", `,
        `features = "+ptx63,+sm_60", `,
        `tune_cpu = "sm_60", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaPascalFamily,
                name="NVIDIA Tesla P100",
                api="cuda",
                arch_name="pascal",
                compute=6.0,
                version="sm_60",
                sm_count=56,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA Tesla P100 GPU."""


# ===-----------------------------------------------------------------------===#
# RTX2060
# ===-----------------------------------------------------------------------===#


comptime RTX2060 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
        `stdlib_plugin = "cuda", `,
        `arch = "sm_75", `,
        `features = "+ptx63,+sm_75", `,
        `tune_cpu = "sm_75", `,
        `data_layout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
        `index_bit_width = 64,`,
        `simd_bit_width = 128,`,
        `opaque_plugin = `,
        _cuda_plugins_with[
            GPUInfo.from_family(
                family=NvidiaTuringFamily,
                name="RTX2060",
                api="cuda",
                arch_name="turing",
                compute=7.5,
                version="sm_75",
                sm_count=30,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for NVIDIA RTX 2060 GPU."""
