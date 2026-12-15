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
from max.gpu.host import ExecutionConfig
from std._gpu.host.info import TargetAccelerator
from std.sys.info import CompilationTarget
from qaic_max._qaic_target_info import (
    QualcommTargetCollection,
    default_qaic_gpu_info,
)
from qaic_std.target import is_aic100, is_aic200
from .ai100 import (
    AI100ExecutionConfiguration,
    AI200ExecutionConfiguration,
    DragonflyExecutionConfiguration,
)


def _max_core_count[arch: StaticString]() -> Int:
    # aic080 and aic100 share the v68 target; aic080 enables fewer cores.
    comptime if is_aic100[arch]():
        return AI100ExecutionConfiguration.MAX_CORE_COUNT
    elif is_aic200[arch]():
        return AI200ExecutionConfiguration.MAX_CORE_COUNT
    else:
        CompilationTarget.unsupported_target_error[
            operation=__get_current_function_name(),
            note="QAIC core count for unknown target",
        ]()


def _max_threads_per_core[arch: StaticString]() -> Int:
    comptime if is_aic100[arch]():
        return AI100ExecutionConfiguration.MAX_THREADS_PER_CORE
    elif is_aic200[arch]():
        return AI200ExecutionConfiguration.MAX_THREADS_PER_CORE
    else:
        CompilationTarget.unsupported_target_error[
            operation=__get_current_function_name(),
            note="QAIC threads per core for unknown target",
        ]()


comptime _ExecutionConfigForArch[arch: StaticString] = (
    DragonflyExecutionConfiguration[
        max_core_count=_max_core_count[arch](),
        max_threads_per_core=_max_threads_per_core[arch](),
    ]
)

# `target._arch()` is the Hexagon arch; the collection maps it to the
# accelerator name the `is_aic*` checks expect.
comptime ExecutionConfigForTarget[target: CompilationTarget] = (
    _ExecutionConfigForArch[
        TargetAccelerator.FromArch[
            target._arch(), TypeList.Of[QualcommTargetCollection]()
        ].gpu_info.arch_name
    ]
)

comptime NPUExecutionConfiguration = _ExecutionConfigForArch[
    default_qaic_gpu_info().arch_name
]
"""The execution configuration of the accelerator the build targets."""


trait OptionalVectorUnitExecutionConfig(ExecutionConfig):
    """An `ExecutionConfig` which has the ability to specify whether to enable
    vector units (e.g. HVX) as part of kernel launch.

    HVX is unique in that it can be disabled for power savings, unlike most
    vector units, so this is a Dragonfly-specific capability.
    """

    def get_vector_unit_usage(self) -> Bool:
        """Gets the vector unit usage configuration.

        Returns:
            Whether to use vector units.
        """
        ...

    def set_vector_unit_usage(mut self, var usage: Bool):
        """Sets the vector unit usage configuration.

        Args:
            usage: Whether to use vector units.
        """
        ...
