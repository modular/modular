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
"""MAX plugin hooks for the OpenCL targets.

Besides the two members the trait leaves undefined, only `barrier_fn` and the
two launch hooks are set; every other hook keeps its `MaxPluginHooks` default.
"""

from std.collections import OptionalReg
from std.ffi import external_call
from std.sys.info import CompilationTarget

from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
    _to_gpu_execution_config,
)
from max._driver.max_license.hal.kernel_args import (
    HalKernelArgs,
    UntypedKernelArgsSpan,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED, HALError
from max.gpu.host import (
    ExecutionConfig,
    GridBlockExecutionConfig,
    LaunchAttribute,
)
from max.gpu.sync.sync import _BarrierPluginHookFnType

from .._trait import MaxPlugin, MaxPluginHooks
from .std_plugin import OpenCLPlugin
from .targets import BmgG21Family, IntelCpuFamily, PoclCpuFamily


@inline(.always)
def _barrier():
    # OpenCL C `barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)`: a
    # work-group barrier that also orders global memory, as `barrier()` does
    # on the other GPUs. The compiler plugin marks the call convergent.
    external_call["_Z7barrierj", NoneType](UInt32(3))


struct OpenCLMaxPlugin(MaxPlugin):
    """Provides MAX behavior for the OpenCL targets.

    Each OpenCL target carries this plugin in its `opaque_plugin` payload, so
    MAX selects it from the payload, not by name.
    """

    comptime name: __mlir_type.`!kgen.string` = OpenCLPlugin.name
    comptime HookFor[target: CompilationTarget] = OpenCLMaxPluginHooks[target]


struct OpenCLMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    # Chosen from this target's own arch, not `_accelerator_warp_size()`,
    # which reads whichever device the build targets.
    comptime warp_size = (
        BmgG21Family.warp_size if Self.hooks_target._arch()
        == "bmg-g21" else IntelCpuFamily.warp_size if Self.hooks_target._arch()
        == "intel-cpu" else PoclCpuFamily.warp_size
    )
    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier

    # OpenCL has no clusters, launch attributes or constant memory mappings, so
    # the config holds only a grid, a block and the scratchpad usage.
    comptime ExecutionConfigType = GPUExecutionConfiguration[]

    @inline(.always)
    @staticmethod
    def _normalize_config[
        ExecutionConfigType: ExecutionConfig,
        o: ImmOrigin,
        //,
    ](
        config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError -> Self.ExecutionConfigType:
        """Converts a grid/block config to this target's config type.

        Raises for launch attributes and for dynamic shared memory, which the
        driver can't launch.
        """
        comptime assert conforms_to(
            ExecutionConfigType, GridBlockExecutionConfig
        ), "this target only launches grid/block configs"
        var result = _to_gpu_execution_config(
            config, attributes=Optional(attributes)
        )
        if result.get_near_compute_scratchpad_usage() > 0:
            raise HALError(
                STATUS_UNSUPPORTED,
                message="this target doesn't support dynamic shared memory",
            )
        return result^

    @staticmethod
    def enqueue[
        target: CompilationTarget,
        Args: HalKernelArgs,
        //,
    ](
        queue: Queue[target],
        func: FunctionHandle,
        args: Args,
        execution_config: Self.ExecutionConfigType,
    ) raises HALError:
        """Launches `func` as a grid/block kernel."""
        var slots = args.slots()
        queue.execute_grid_block(
            func,
            execution_config,
            args=UntypedKernelArgsSpan(
                slots.addrs.unsafe_ptr(),
                slots.sizes.unsafe_ptr(),
                UInt32(args.num_slots()),
            ),
        )
