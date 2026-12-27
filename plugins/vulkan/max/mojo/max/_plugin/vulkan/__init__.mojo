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
"""MAX hooks for Vulkan compute (SPIR-V) targets.

A Mojo warp is one hardware subgroup. The target arch sets the warp size: 64
lanes for `rdna` (the driver pins the pipeline to 64-lane subgroups) and 8 for
Mesa Lavapipe. `shuffle_idx_fn` lowers to `OpGroupNonUniformShuffle`
(`llvm.spv.wave.readlane`) within that subgroup.
"""

from std.atomic import Ordering, fence
from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget

from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.kernel_args import (
    HalKernelArgs,
    UntypedKernelArgsSpan,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import HALError
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from .._trait import MaxPlugin, MaxPluginHooks
from .std_plugin import VulkanPlugin
from .targets import LavapipeFamily, RdnaFamily


@inline(.always)
def _barrier():
    # OpControlBarrier at workgroup scope, AcquireRelease on Workgroup memory:
    # GLSL's `barrier()`, ordering shared memory across the workgroup.
    llvm_intrinsic[
        "llvm.spv.group.memory.barrier.with.group.sync", NoneType
    ]()


@inline(.always)
def _syncwarp(mask: Int):
    # OpMemoryBarrier at subgroup scope, AcquireRelease: orders the warp's
    # memory accesses. Compute shaders have no subgroup execution barrier.
    fence[Ordering.ACQUIRE_RELEASE, scope="subgroup"]()


struct VulkanMaxPlugin(MaxPlugin):
    """Provides MAX behavior for Vulkan compute (SPIR-V) targets."""

    comptime name: __mlir_type.`!kgen.string` = VulkanPlugin.name
    comptime HookFor[target: CompilationTarget] = VulkanMaxPluginHooks[target]


struct VulkanMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    # Chosen from this target's own arch, not `_accelerator_warp_size()`.
    comptime warp_size = (
        RdnaFamily.warp_size if Self.hooks_target._arch() == "rdna" else
        LavapipeFamily.warp_size
    )

    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp

    # The kernel ABI has no dynamic shared memory argument; static Workgroup
    # arrays are compiled in. MAX launches carry only a grid and a block.
    comptime ExecutionConfigType = GPUExecutionConfiguration[
        has_shared_memory=False
    ]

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
        """Launches `func` as a grid/block compute shader."""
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

    @inline(.always)
    @staticmethod
    def shuffle_idx_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        # Offsets are within the warp, which is exactly one hardware subgroup,
        # so the subgroup-local source lane is the warp lane.
        return llvm_intrinsic["llvm.spv.wave.readlane", SIMD[dtype, simd_width]](
            val, offset
        )
