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

Besides the two members the trait leaves undefined, only `barrier_fn` is set;
every other hook keeps its `MaxPluginHooks` default.
"""

from std.collections import OptionalReg
from std.ffi import external_call
from std.sys.info import CompilationTarget

from max.gpu.sync.sync import _BarrierPluginHookFnType

from .._trait import DefaultMaxPluginHooks, MaxPlugin, MaxPluginHooks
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

    # OpenCL launches pass `grid_dim` and `block_dim`, which don't read this
    # config. It's the CPU's thread-mask config, so generic code that builds a
    # `DeviceContext.ContextExecutionConfigType` doesn't launch here yet.
    comptime ExecutionConfigType = DefaultMaxPluginHooks.ExecutionConfigType
