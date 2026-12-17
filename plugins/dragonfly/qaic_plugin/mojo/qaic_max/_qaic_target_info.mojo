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

from std.sys import CompilationTarget

from std._gpu.host.info import (
    GPUInfo,
    AcceleratorArchitectureFamily,
    _TargetType,
    TargetAcceleratorCollection,
    TargetAcceleratorType,
    TargetInfo,
    TargetAccelerator,
)

from std._gpu.host.info import _kb, _k
from std._gpu.host.info import _LookupTargetAccelerator

from std.sys.info import _accelerator_arch

from qaic_max.backend import QAICBackend

from .max_plugin import QAICMaxPlugin


comptime _default_qaic_accelerator = _LookupTargetAccelerator[
    _, TypeList.Of[QualcommTargetCollection]()
].ByTargetArch[_accelerator_arch()].single_result


# Note: This function should only be called within `qaic_max`.
#   Everywhere else, just use `max.gpu.info.default_accelerator()`.
@always_inline("builtin")
def default_qaic_accelerator() -> (
    CompilationTarget[_mlir_value=_qaic_mlir_target()]
):
    return {}


def default_qaic_gpu_info() -> GPUInfo:
    return materialize[_default_qaic_accelerator.gpu_info]()


# Note: This function is intentionally opaque to folding, to avoid large
#   unfolded target expressions in parameters.
def _qaic_mlir_target() -> _TargetType:
    return _default_qaic_accelerator.mlir_target


# ===-----------------------------------------------------------------------===#
# Qualcomm QAIC (Cloud AI 100)
# ===-----------------------------------------------------------------------===#


struct QualcommTargetCollection(TargetAcceleratorCollection):
    comptime vendor_name: String = "Qualcomm"

    # fmt: off
    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        # The Hexagon arch names are listed too because `get_gpu_target`
        # looks up by the target's `arch` field. AIC080 shares its target with
        # AIC100, so a target alone resolves to AIC100.
        TargetAccelerator[QAIC_AIC080, _qaic_aic100_target, ["aic080"]],
        TargetAccelerator[_qaic_aic100_target.gpu_info(), _qaic_aic100_target, ["aic100", "hexagonv68"]],
        TargetAccelerator[_qaic_aic200_target.gpu_info(), _qaic_aic200_target, ["aic200", "hexagonv81"]],
    ]().values
    # fmt: on

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # Normalize the target architecture to canonical form.
        #
        # Keep normalization idempotent: applying it to an already normalized
        # target must not change it.
        #
        # These substring replacements must be ordered carefully, as a pattern
        # that is a prefix of an already canonical name corrupts it.
        var target_arch = (
            # Qualcomm QAIC normalization
            # E.g. "qaic:aic100" -> "aic100"
            target_arch0.replace("qaic:", "")
        )

        return target_arch


# QAIC uses Hexagon DSPs with HVX (Hexagon Vector Extensions).
# The target uses the hexagon-unknown-linux-musl triple with HVX features.
# Data layout is for 32-bit Hexagon architecture with 1024-bit HVX vectors.

comptime QAIC_PLUGINS = TypeList.Of[
    Trait=AnyType, QAICBackend, QAICMaxPlugin
]().values

comptime _qaic_plugins_with[info: GPUInfo] = TypeList._Concat[
    QAIC_PLUGINS, TypeList.Of[TargetInfo[info]]().values
]().values
"""The `opaque_plugin` payload of a target that carries `info`."""


comptime _qaic_aic100_target = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "hexagon-unknown-linux-musl", `,
        `stdlib_plugin = "qaic", `,
        `arch = "hexagonv68", `,
        `features = "+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,+hmx,-small-data,-long-calls", `,
        `data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", `,
        `simd_bit_width = 1024, `,
        `index_bit_width = 32, `,
        `relocation_model = "pic", `,
        `accelerator_arch = "qaic",`,
        `opaque_plugin = `,
        _qaic_plugins_with[
            GPUInfo.from_family(
                family=QualcommQAIC100Family,
                name="QAIC AIC100",
                api="qaic",
                arch_name="aic100",
                compute=1.0,  # Version 1.0 for Cloud AI 100
                version="hexagonv68",
                sm_count=16,  # Up to 16 NSP cores
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for Qualcomm Cloud AI 100."""


comptime _qaic_aic200_target = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<`,
        `triple = "hexagon-unknown-linux-musl", `,
        `stdlib_plugin = "qaic", `,
        `arch = "hexagonv81", `,
        `features = "+hvx,+hvx-length128b,+hvx-qfloat,+hvxv81,+v81,+hmx,-small-data,-long-calls", `,
        `data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", `,
        `simd_bit_width = 1024, `,
        `index_bit_width = 32, `,
        `relocation_model = "pic", `,
        `accelerator_arch = "qaic",`,
        `opaque_plugin = `,
        _qaic_plugins_with[
            GPUInfo.from_family(
                family=QualcommQAIC200Family,
                name="QAIC AIC200",
                api="qaic",
                arch_name="aic200",
                compute=1.0,
                version="hexagonv81",
                sm_count=4,
            )
        ],
        `> : !kgen.target`,
    ]
]()
"""Target configuration for Qualcomm Cloud AI 200."""


# Qualcomm QAIC uses Hexagon DSPs with HVX (Hexagon Vector Extensions).
# HVX vectors are 128 bytes (1024 bits).
comptime QualcommQAIC100Family = AcceleratorArchitectureFamily(
    warp_size=1,  # QAIC doesn't use warps; HVX threads execute independently
    threads_per_multiprocessor=5,  # 4 HVX, 1 HMX/DMA
    shared_memory_per_multiprocessor=8192 * _kb,  # 8 MiB VTCM per NSP
    max_registers_per_block=32 * _k,  # HVX register file
    max_thread_block_size=80,  # 16 cores * 5 threads
)
"""Qualcomm Cloud AI 100 architecture family."""


comptime QualcommQAIC200Family = AcceleratorArchitectureFamily(
    warp_size=1,  # QAIC doesn't use warps; HVX threads execute independently
    threads_per_multiprocessor=10,
    shared_memory_per_multiprocessor=16384 * _kb,
    max_registers_per_block=32 * _k,  # HVX register file
    max_thread_block_size=40,
)
"""Qualcomm Cloud AI 200 architecture family."""


comptime QAIC_AIC080 = GPUInfo.from_family(
    family=QualcommQAIC100Family,
    name="QAIC AIC080",
    api="qaic",
    arch_name="aic080",
    compute=1.0,
    version="hexagonv68",
    sm_count=8,
)
"""Qualcomm A080 accelerator configuration."""
