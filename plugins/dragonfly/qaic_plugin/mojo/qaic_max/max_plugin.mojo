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
"""QAIC MAX plugin hooks."""

from max.gpu.primitives.grid_controls import PDLLevel
from qaic_std.backend import QAICBackend
from .sync import sync_threads_across_nsps
from .target import NPU_ALL_THREADS, NPU_NUM_CORES
from qaic_std.target import (
    NpuGridConfig,
    hvx_mask,
    make_npu_wrapper_closure,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from std.builtin.device_passable import DevicePassable
from std.builtin.rebind import downcast
from std.collections.optional import OptionalReg
from std.math import ceildiv
from std.reflection import SourceLocation
from std.sys.info import CompilationTarget
from std.utils.coord import Coord

from max.gpu.host import (
    ConstantMemoryMapping,
    DeviceContext,
    DeviceFunction,
    Dim,
    ExecutionConfig,
    GridBlockExecutionConfig,
    GridBlockLaunchConfig,
    LaunchAttribute,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
)

from max.algorithm.backend.elementwise_range import elementwise_range
from .hal.extensions import (
    DragonflyHALExtensions,
    DragonflyLaunch,
)
from .hal.execution_config import (
    ExecutionConfigForTarget,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from .hal.closure import (
    enqueue_closure as _hal_enqueue_closure,
)
from .hal.launch import (
    NpuWrapper,
    DragonflyArgPacker,
    DragonflyThreadMasks,
    default_core_count,
    execute_packed,
)
from max._driver.max_license.hal.kernel_args import HalKernelArgs
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import (
    STATUS_UNSUPPORTED,
    HALError,
)
from max._plugin._trait import MaxPlugin, MaxPluginHooks, _accelerator_warp_size


# TODO(HWONB-1319): The loop stays out of line,
# since a graph blob's kernel entry runs on the DMA thread too,
# and vector code inlined there can hang it.
@inline(.never)
def _elementwise_thread_range[
    simd_width: Int
](
    func: Some[def[width: Int, alignment: Int = 1](Coord) -> None],
    extents: Coord,
    thread: Int,
):
    """Runs the share of `extents` that HVX thread `thread` takes."""
    comptime hvx_threads = num_hvx_threads()
    var total = Int(extents.product())
    var chunk = ceildiv(total, npu_num_cores() * hvx_threads)
    var start = min((npu_core_idx() * hvx_threads + thread) * chunk, total)
    elementwise_range[simd_width](
        func, extents, start, min(start + chunk, total)
    )


struct QAICMaxPlugin(MaxPlugin):
    """Provides QAIC-specific MAX behavior."""

    comptime name: __mlir_type.`!kgen.string` = QAICBackend.name
    comptime HookFor[target: CompilationTarget] = QAICMaxPluginHooks[target]


struct QAICMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    comptime warp_size = _accelerator_warp_size()

    comptime FunctionWrapper = NpuWrapper

    comptime ExecutionConfigType: ExecutionConfig & Deinitable = (
        ExecutionConfigForTarget[Self.hooks_target]
    )
    comptime extensions = DragonflyHALExtensions
    comptime ArgPacker = DragonflyArgPacker

    @staticmethod
    def _normalize_config[
        ExecutionConfigType: ExecutionConfig,
        o: ImmOrigin,
        //,
    ](
        config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError -> Self.ExecutionConfigType:
        """Converts a launch to dragonfly's thread-mask config.

        A `DragonflyExecutionConfiguration` runs each enabled core with the
        threads the config enables on it. A grid/block launch takes `grid_dim.x`
        cores each running the threads set in `block_dim.x`. A launch with no
        cores or no threads becomes a config that enables nothing.
        """
        if len(attributes) != 0:
            raise HALError(
                STATUS_UNSUPPORTED,
                message=(
                    "a dragonfly launch doesn't take cluster dims or launch"
                    " attributes"
                ),
            )

        comptime Config = ExecutionConfigForTarget[Self.hooks_target]
        var result: Config
        comptime if ExecutionConfigType == Config:
            result = rebind[Config](config).copy()
            # Scratchpad is reserved, and the vector and matrix units enabled,
            # when the kernel is compiled, so a launch can't change either;
            # refuse a request rather than drop it.
            if result.get_near_compute_scratchpad_usage() != 0:
                raise HALError(
                    STATUS_UNSUPPORTED,
                    message="a dragonfly launch doesn't take scratchpad usage",
                )
            if not result.get_vector_unit_usage():
                raise HALError(
                    STATUS_UNSUPPORTED,
                    message="a dragonfly launch can't disable the vector units",
                )
            if not result.get_matrix_unit_usage():
                raise HALError(
                    STATUS_UNSUPPORTED,
                    message="a dragonfly launch can't disable the matrix units",
                )
        elif conforms_to(ExecutionConfigType, GridBlockExecutionConfig):
            # The named-kernel form reads only `grid_dim.x`, the core count,
            # and `block_dim.x`, the per-core thread mask, so refuse shared
            # memory rather than drop it.
            comptime if conforms_to(
                ExecutionConfigType,
                NearComputeGeneralPurposeScratchpadExecutionConfig,
            ):
                if config.get_near_compute_scratchpad_usage() != 0:
                    raise HALError(
                        STATUS_UNSUPPORTED,
                        message="a dragonfly launch doesn't take shared memory",
                    )
            var grid_dim = config.get_grid_dim()
            var block_dim = config.get_block_dim()
            if grid_dim.x() == 0 or block_dim.x() == 0:
                return Config(num_threads=0)
            result = Config(
                num_cores=grid_dim.x(),
                core_thread_mask=UInt32(block_dim.x()),
            )
        else:
            comptime assert False, (
                "a dragonfly launch takes the target's"
                " `DragonflyExecutionConfiguration` or a grid/block config"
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
        """Launches dragonfly kernels as thread-mask dispatches.

        A launch with no cores or no threads launches nothing. Arguments arrive
        packed by `DragonflyArgPacker`.
        """
        var threads = DragonflyThreadMasks(execution_config)
        execute_packed(queue, func, args, threads.launch())

    @staticmethod
    def elementwise_fn[
        rank: Int,
        simd_width: Int,
        *,
        pdl_level: PDLLevel = PDLLevel.ON,
    ](
        func: Some[
            ImplicitlyCopyable
            & RegisterPassable
            & (def[width: Int, alignment: Int = 1](Coord) -> None)
        ],
        shape: Coord,
        ctx: DeviceContext,
    ) raises:
        _ = pdl_level
        # The device rejects a launch whose operand is an empty buffer, and an
        # empty output has nothing to compute.
        if Int(shape.product()) == 0:
            return

        def body() {var func, var shape}:
            QAICMaxPluginHooks[Self.hooks_target].elementwise_device_fn[
                simd_width
            ](func, shape)

        # Keep the DMA thread out of vector work to avoid contention with
        # memory operations emitted by the elementwise body.
        var compiled = ctx.compile_closure[type_of(body)]()
        ctx.enqueue_closure(
            compiled, body, grid_dim=1, block_dim=1, thread_mask=hvx_mask()
        )

    comptime _handles_elementwise: Bool = True

    @staticmethod
    def enqueue_function_fn[
        ctx_target: CompilationTarget,
        //,
        *Ts: DevicePassable,
    ](
        ctx: DeviceContext[ctx_target],
        f: DeviceFunction[target=ctx_target, ...],
        *args: *Ts,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: OptionalReg[Dim],
        shared_mem_bytes: OptionalReg[Int],
        var attributes: List[LaunchAttribute],
        var constant_memory: List[ConstantMemoryMapping],
        location: SourceLocation,
    ) raises:
        comptime assert (
            False
        ), "dragonfly function launches are not supported on the legacy backend"

    comptime _handles_enqueue_function: Bool = True

    # NPU launches take arguments packed by `DragonflyArgPacker`, which needs a
    # `DeviceFunction`.
    comptime _supports_external_function: Bool = False

    comptime ClosureKernel[
        ClosureType: RegisterPassable & def() -> None,
        closure_target: CompilationTarget,
    ] = DeviceFunction[
        make_npu_wrapper_closure[ClosureType],
        target=closure_target,
    ]

    @staticmethod
    def compile_closure_fn[
        ctx_target: CompilationTarget,
        //,
        ClosureType: RegisterPassable & def() -> None,
    ](ctx: DeviceContext[ctx_target]) raises -> Self.ClosureKernel[
        ClosureType, ctx_target
    ]:
        # `make_npu_wrapper_closure` lets the device side rebuild the closure
        # from the FAM blob that `enqueue_closure_fn` uploads and then call it.
        return Self.ClosureKernel[ClosureType, ctx_target](ctx)

    @staticmethod
    def enqueue_closure_fn[
        ctx_target: CompilationTarget,
        //,
        ClosureType: RegisterPassable & def() -> None,
    ](
        ctx: DeviceContext[ctx_target],
        kernel: Self.ClosureKernel[ClosureType, ctx_target],
        closure: ClosureType,
        grid_dim: Dim,
        block_dim: Dim,
        num_cores: OptionalReg[Int],
        thread_mask: OptionalReg[Int],
        location: SourceLocation,
    ) raises:
        comptime assert (
            not use_legacy_backend()
        ), "dragonfly closure launches are not supported on the legacy backend"

        # The closure goes into a device buffer at FAM slot 1; slot 0 holds the
        # `NpuGridConfig` this launch injects. Pointer and tensor captures go
        # to the later FAM slots, which `make_npu_wrapper_closure` patches on
        # the device. A closure always launches in grid-config mode:
        # `grid_dim` and `block_dim` are logical dims, and the runtime splits
        # the work across `num_cores` cores and the threads in `thread_mask`.
        # `num_cores` defaults to `MULTIPROCESSOR_COUNT` and `thread_mask` to
        # `0x1F`. The closure body cannot read the `NpuGridConfig`, so most
        # callers pass 1 for both dims.
        if block_dim.x() <= 0:
            raise Error(
                "enqueue_function on NPU closure: block_dim.x must be > 0"
            )
        var num_blocks = (grid_dim.x() + block_dim.x() - 1) // block_dim.x()
        var grid_config = NpuGridConfig(
            UInt32(grid_dim.x()),
            UInt32(block_dim.x()),
            UInt32(num_blocks),
        )

        var cores = num_cores.or_else(default_core_count(ctx._impl._stream[]))
        var threads = thread_mask.or_else(NPU_ALL_THREADS)

        var launch = DragonflyLaunch[](
            num_cores=cores if threads != 0 else 0,
            thread_mask=UInt32(threads),
        )

        _hal_enqueue_closure(
            ctx._hal_stream()[],
            kernel._impl._inner[]._func_handle,
            closure,
            grid_config,
            launch^,
        )

    comptime _handles_closure_kernels: Bool = True

    @staticmethod
    def whole_device_launch_config() -> GridBlockLaunchConfig:
        # The cores of the accelerator the build targets, not the most any Dragonfly
        # part has: the driver rejects a launch on more cores than the device
        # has. Dragonfly's block dims are the mask of the threads each core runs.
        return GridBlockLaunchConfig(
            grid_dim=Dim(NPU_NUM_CORES), block_dim=Dim(NPU_ALL_THREADS)
        )

    @staticmethod
    def elementwise_device_fn[
        simd_width: Int
    ](
        func: Some[def[width: Int, alignment: Int = 1](Coord) -> None],
        extents: Coord,
    ):
        # Each HVX thread of every core takes one contiguous range; the DMA
        # and HMX threads take none, as vector work would contend with their
        # memory operations. A launch on every thread splits the loop the same
        # way as one on the HVX threads alone.
        comptime hvx_threads = num_hvx_threads()
        var thread = npu_thread_idx()
        if thread >= hvx_threads:
            return
        _elementwise_thread_range[simd_width](func, extents, thread)

    @staticmethod
    def graph_blob_is_thread_active(active: Int32) -> Bool:
        return npu_core_idx() < Int(active)

    @staticmethod
    def graph_blob_barrier():
        sync_threads_across_nsps(UInt32(npu_thread_idx()), npu_num_cores())

    comptime _handles_graph_blobs: Bool = True
