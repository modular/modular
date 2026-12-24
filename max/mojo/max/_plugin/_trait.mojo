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

from std.bit import count_trailing_zeros
from std.builtin.device_passable import DevicePassable
from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.builtin.rebind import downcast
from std.pathlib import Path
from std.reflection import SourceLocation
from std.utils.coord import Coord
from std._gpu import lane_id
from std._plugin.selector import Plugin
from std.sys.info import CompilationTarget, _accelerator_arch

from max.gpu import PDLLevel
from max.gpu.globals import WARP_SIZE
from max.gpu.host import (
    ConstantMemoryMapping,
    DeviceContext,
    DeviceFunction,
    Dim,
    ExecutionConfig,
    GridBlockLaunchConfig,
    LaunchAttribute,
)

from max.gpu.host._launch_args import DeviceFunctionWrapper, _IdentityWrapper
from max.gpu.host.compile import _compile_code
from ._dumper import _dump_llvm, _no_dump_code, _write_dump
from max.gpu.host.info import default_accelerator
from max.gpu.memory.memory import (
    _AsyncCopyGroupPluginHookFnType,
    _AsyncCopyWaitGroupPluginHookFnType,
)
from max.gpu.primitives.grid_controls import _GridDependencyPluginHookFnType
from max.gpu.primitives.warp import _FULL_MASK
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)
from max._driver.max_license.hal.kernel_args import (
    DenseArgPacker,
    HalArgPacker,
    HalKernelArgs,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import HALError, STATUS_UNSUPPORTED
from max._driver.max_license.hal.execution_config.cpu_execution_config import (
    CPUExecutionConfiguration,
)
from max._driver.max_license.hal.extensions.cpu import CPUHALExtensions
from max._driver.max_license.hal.extensions.traits import (
    DefaultHALExtensions,
    HALExtensions,
)


trait MaxPlugin(Plugin):
    """Names the `MaxPluginHooks` a backend uses for each target.

    A target selects its MAX plugin from its `opaque_plugin` payload: the
    first type there that conforms to this trait. See `_impl.mojo` for the
    fallbacks when the payload names none.
    """

    comptime HookFor[target: CompilationTarget]: MaxPluginHooks
    """The hooks this plugin uses for `target`."""


trait MaxPluginHooks:
    """Defines compile-time hooks for target-specific MAX behavior."""

    comptime extensions: HALExtensions = DefaultHALExtensions
    """The extensions the HAL driver exposes on this target's devices,
    contexts and queues."""

    # ===-------------------------------------------------------------------===#
    # Kernel Offload Hooks
    # ===-------------------------------------------------------------------===#

    comptime FunctionWrapper: DeviceFunctionWrapper = _IdentityWrapper
    """Selects the function `compile_function` compiles for a user kernel,
    such as a generated entry point the plugin's runtime launches.

    Both backends read this one member: the legacy `DeviceContext` through its
    own `FunctionWrapper`, and the HAL one through its plugin hooks.
    """

    comptime ClosureKernel[
        ClosureType: RegisterPassable & def() -> None,
        closure_target: CompilationTarget,
    ]: ImplicitlyCopyable & Deinitable = NoneType
    """The compiled form of a closure kernel, from `compile_closure_fn`."""

    @staticmethod
    def compile_closure_fn[
        ctx_target: CompilationTarget,
        //,
        ClosureType: RegisterPassable & def() -> None,
    ](ctx: DeviceContext[ctx_target]) raises -> Self.ClosureKernel[
        ClosureType, ctx_target
    ]:
        """Per-target plugin hook for `DeviceContext.compile_closure`.

        Parameters:
            ClosureType: The closure's type.

        Args:
            ctx: The device context to compile for.

        Returns:
            The compiled kernel.

        Raises:
            If compilation fails, or always when `_handles_closure_kernels` is
            `False`.
        """
        raise Error("closure kernels are not supported on this target")

    # ===-------------------------------------------------------------------===#
    # Kernel Dump Hooks
    # ===-------------------------------------------------------------------===#

    comptime dump_form_names: StaticString = "asm,llvm"
    """The kernel dump forms this target has, as a comma-separated list.

    It names the shared forms the target has, out of `asm`, `vendor_ir` and
    `llvm`, and the plugin's own forms as `<plugin>.<name>`, where `<plugin>`
    is the `name` of its `MaxPlugin`. Of the forms `DUMP_ACCEL_FORMS` selects,
    a dump writes the ones this list names and skips the rest. A form with
    this plugin's prefix that the list doesn't name fails the build, and so
    does a listed form that `dump_form` has no code for.
    """

    @staticmethod
    def dump_form[
        func_type: TrivialRegisterPassable,
        //,
        func: func_type,
        *,
        form: StaticString,
        target: CompilationTarget,
        compile_options: StaticString,
        link_options: StaticString,
    ](stem: Optional[Path]) raises:
        """Dumps one form of `func`, one that `dump_form_names` lists.

        By default, `asm` writes what the compiler emits as assembly to
        `<stem>.s`, unchanged, such as SPIR-V assembly on OpenCL targets, and
        `llvm` writes the optimized LLVM IR to `<stem>.ll`.

        Parameters:
            func_type: The type of `func` (inferred).
            func: The function to dump, as a launch compiles it.
            form: The form to dump.
            target: The target `func` is compiled for.
            compile_options: The compile options `func` is compiled with.
            link_options: The link options `func` is compiled with.

        Args:
            stem: The path to write the form to, with its file extension
                appended; with none, the form prints.

        Raises:
            If the dump can't be written.
        """
        comptime if form == "asm":
            var asm = _compile_code[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ]().asm
            _write_dump(asm, stem, ".s")
        else:
            comptime assert form == "llvm", _no_dump_code(form)
            _dump_llvm[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ](stem)

    # ===-------------------------------------------------------------------===#
    # Kernel Launch Hooks
    # ===-------------------------------------------------------------------===#

    comptime ExecutionConfigType: ExecutionConfig & Deinitable & Movable
    """The type of execution configuration a launch on this target takes.

    Every plugin names one: a default would give an accelerator the CPU's
    thread-mask config, and generic launch code would then fail to compile
    far from the missing member.
    """

    comptime ArgPacker: HalArgPacker = DenseArgPacker
    """Packs a launch's arguments into the slots the plugin's runtime reads,
    before `enqueue` launches them."""

    @staticmethod
    def _normalize_config[
        ExecutionConfigType: ExecutionConfig,
        o: ImmOrigin,
        //,
    ](
        config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError -> Self.ExecutionConfigType:
        """Converts the config of a launch to this target's config type.

        The default implementation calls `normalize_to()` on `config` with the
        target's type, and refuses any launch attributes.

        The default implementation will fail to compile if the config type has
        no default constructor.

        Parameters:
            ExecutionConfigType: The type of the config the caller passed.
            o: The origin of `attributes`.

        Args:
            config: The config the caller passed.
            attributes: Launch attributes to apply.

        Returns:
            The same launch, as this target's config type.

        Raises:
            If the target can't launch `config` or `attributes`.
        """
        comptime if conforms_to(Self.ExecutionConfigType, Defaultable):
            if len(attributes) != 0:
                raise HALError(
                    STATUS_UNSUPPORTED,
                    message="this target doesn't take launch attributes",
                )
            return config.normalize_to[Self.ExecutionConfigType]()
        else:
            comptime assert False, (
                "this plugin's `MaxPluginHooks` doesn't implement"
                " `_normalize_config`"
            )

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
        """Launches `func` on `queue` with the packed `args` as
        `execution_config` describes.

        A plugin that launches typed kernels implements this for its own
        launch ABI. The default fails to compile, so a plugin that doesn't
        launch typed kernels needs no implementation. `execution_config` comes
        from `_normalize_config`, whose conversion has already rejected grid
        and block dimensions outside `[1, Int32.max]`, so `enqueue` need not
        check them again.

        The caller keeps the packed arguments alive until `enqueue` returns.

        Parameters:
            target: The queue's target.
            Args: The packed arguments, from the plugin's `ArgPacker`.

        Args:
            queue: The queue to launch on.
            func: The loaded function.
            args: The packed arguments.
            execution_config: How to launch it.

        Raises:
            If the launch fails.
        """
        comptime assert (
            False
        ), "this plugin's `MaxPluginHooks` doesn't implement `enqueue`"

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
        cluster_dim: Optional[Dim],
        shared_mem_bytes: OptionalReg[Int],
        var attributes: List[LaunchAttribute],
        var constant_memory: List[ConstantMemoryMapping],
        location: SourceLocation,
    ) raises:
        """Per-target plugin hook for launching a compiled `DeviceFunction`.

        Parameters:
            ctx_target: The target of the device context.
            Ts: The argument types.

        Args:
            ctx: The device context to launch on.
            f: The compiled function, whose target selects this plugin.
            args: The arguments to pass to `f`.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: Per-block memory shared between blocks.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            location: Source location of the launch.

        Only invoked when `_handles_enqueue_function` is `True`. The default
        fails to compile, so a plugin that sets the flag overrides this.

        Raises:
            If the launch fails.
        """
        comptime assert False, (
            "this plugin's `MaxPluginHooks` doesn't implement"
            " `enqueue_function_fn`"
        )

    comptime _handles_enqueue_function: Bool = False
    """Whether this plugin overrides launching a compiled `DeviceFunction`."""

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
        """Per-target plugin hook for launching a closure kernel.

        Parameters:
            ctx_target: The target of the device context.
            ClosureType: The closure's type.

        Args:
            ctx: The device context to launch on.
            kernel: The kernel `compile_closure_fn` compiled for `ClosureType`.
            closure: The closure whose captures to launch with.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            num_cores: A core count that only some targets support.
            thread_mask: A thread mask that only some targets support.
            location: Source location of the launch.

        Only invoked when `_handles_closure_kernels` is `True`; the default
        is never called and is a no-op.
        """
        pass

    comptime _handles_closure_kernels: Bool = False
    """Whether this plugin compiles and launches closure kernels."""

    comptime _supports_external_function: Bool = True
    """Whether a `DeviceExternalFunction` can launch on this target."""

    # ===-------------------------------------------------------------------===#
    # Algorithms Hooks
    # ===-------------------------------------------------------------------===#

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
        """Per-target plugin hook for `elementwise[...]`.

        Parameters:
            rank: The rank of the work domain.
            simd_width: The SIMD lane count for bulk invocations.
            pdl_level: PDL level for overlap control.

        Args:
            func: The body closure to invoke per index.
            shape: The shape of the work domain.
            ctx: The device context to dispatch on.

        Only invoked when `_handles_elementwise` is `True`; the default
        is never called and is a no-op.
        """
        pass

    comptime _handles_elementwise: Bool = False
    """Whether this plugin overrides MAX elementwise dispatch."""

    # ===-------------------------------------------------------------------===#
    # Device: Properties Hooks
    # ===-------------------------------------------------------------------===#

    comptime warp_size: Int
    """The number of lanes in a warp on the target, which `WARP_SIZE` reads.

    It has no default: the trait's warp primitives are sized by it, so a GPU
    plugin that left it out would still compile, with the warp size of
    whatever accelerator the build targets, and be wrong. A plugin whose
    targets have no warps of their own uses `_accelerator_warp_size()`.
    """

    # ===-------------------------------------------------------------------===#
    # Device: Synchronization Hooks
    # ===-------------------------------------------------------------------===#

    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = None
    """Lowers `barrier()`, which synchronizes the threads of a block and
    makes their shared-memory writes visible to each other.

    A GPU target that leaves this `None` rejects `barrier()` at compile time.
    """

    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = None
    """Lowers `syncwarp()`, which synchronizes the lanes of a warp.

    A GPU target that leaves this `None` rejects `syncwarp()` at compile time.

    Args:
        mask: The lanes taking part; a target without lane masks ignores it.
    """

    # ===-------------------------------------------------------------------===#
    # Device: Programmatic Dependent Launch Hooks
    # ===-------------------------------------------------------------------===#

    comptime launch_dependent_grids_fn: OptionalReg[
        _GridDependencyPluginHookFnType
    ] = None
    """Lowers `launch_dependent_grids()`, which lets the grids launched
    behind this one with programmatic dependent launch (PDL) start.

    A target without PDL leaves this and `wait_on_dependent_grids_fn`
    `None`. Both calls then compile to nothing, and `pdl_launch_config()`
    launches without the PDL attribute. A target sets both or neither: with
    one of them `None`, the target is taken to have no PDL. A target that
    sets them accepts a `GridBlockAttributeLaunchConfig` that carries the
    PDL launch attribute.
    """

    comptime wait_on_dependent_grids_fn: OptionalReg[
        _GridDependencyPluginHookFnType
    ] = None
    """Lowers `wait_on_dependent_grids()`, which blocks until the grids this
    one was launched behind have completed and their memory is visible; see
    `launch_dependent_grids_fn`.
    """

    # ===-------------------------------------------------------------------===#
    # Device: Async Copy Hooks
    # ===-------------------------------------------------------------------===#

    comptime async_copy_commit_group_fn: OptionalReg[
        _AsyncCopyGroupPluginHookFnType
    ] = None
    """Lowers `async_copy_commit_group()`.

    A target without asynchronous copy groups leaves this and the two wait
    hooks `None`: its `async_copy()` completes before returning, so there is
    nothing to commit or wait for, and the calls compile to nothing.
    """

    comptime async_copy_wait_group_fn: OptionalReg[
        _AsyncCopyWaitGroupPluginHookFnType
    ] = None
    """Lowers `async_copy_wait_group()`; see `async_copy_commit_group_fn`.

    Args:
        n: The number of committed groups that may still be pending.
    """

    comptime async_copy_wait_all_fn: OptionalReg[
        _AsyncCopyGroupPluginHookFnType
    ] = None
    """Lowers `async_copy_wait_all()`; see `async_copy_commit_group_fn`."""

    # ===-------------------------------------------------------------------===#
    # Device: Warp Intrinsic Hooks
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def shuffle_idx_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        """Lowers `shuffle_idx()`, which copies `val` from lane `offset`.

        This is the one shuffle a GPU plugin has to provide: the up, down and
        XOR hooks default to reading their source lane through it. A target
        that doesn't override it rejects every shuffle at compile time. A
        plugin whose hardware only shuffles 32-bit words implements it with
        `_shuffle.shuffle_words`, which legalizes every other width onto that.

        Parameters:
            dtype: The element type of `val`.
            simd_width: The number of elements in `val`.

        Args:
            mask: The lanes taking part; a target without lane masks ignores it.
            val: The value each lane contributes.
            offset: The source lane.

        Returns:
            The value read from the source lane.
        """
        CompilationTarget.unsupported_target_error[operation="shuffle_idx"]()

    @inline(.always)
    @staticmethod
    def shuffle_up_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        """Lowers `shuffle_up()`, which copies `val` from the lane `offset`
        below the caller.

        The default reads that lane through `shuffle_idx_fn`; a lane whose
        source would fall below the first lane of the warp keeps its own
        value. A plugin with a native instruction overrides it.

        Parameters:
            dtype: The element type of `val`.
            simd_width: The number of elements in `val`.

        Args:
            mask: The lanes taking part; a target without lane masks ignores it.
            val: The value each lane contributes.
            offset: The number of lanes to look down.

        Returns:
            The value read from the source lane.
        """
        var lane = Int32(lane_id())
        var src_lane = lane - offset.cast[.int32]()
        return Self.shuffle_idx_fn(
            mask, val, UInt32(src_lane.lt(0).select(lane, src_lane))
        )

    @inline(.always)
    @staticmethod
    def shuffle_down_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        """Lowers `shuffle_down()`, which copies `val` from the lane `offset`
        above the caller.

        The default reads that lane through `shuffle_idx_fn`; a lane whose
        source would fall past the last lane of the warp keeps its own value.
        A plugin with a native instruction overrides it.

        Parameters:
            dtype: The element type of `val`.
            simd_width: The number of elements in `val`.

        Args:
            mask: The lanes taking part; a target without lane masks ignores it.
            val: The value each lane contributes.
            offset: The number of lanes to look up.

        Returns:
            The value read from the source lane.
        """
        var lane = UInt32(lane_id())
        return Self.shuffle_idx_fn(
            mask,
            val,
            (lane + offset).le(UInt32(WARP_SIZE - 1)).select(offset, 0) + lane,
        )

    @inline(.always)
    @staticmethod
    def shuffle_xor_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        """Lowers `shuffle_xor()`, which copies `val` from the lane whose ID is
        the caller's XOR `offset`.

        The default reads that lane through `shuffle_idx_fn`; a lane whose
        source would fall outside the warp keeps its own value. A plugin with
        a native instruction overrides it.

        Parameters:
            dtype: The element type of `val`.
            simd_width: The number of elements in `val`.

        Args:
            mask: The lanes taking part; a target without lane masks ignores it.
            val: The value each lane contributes.
            offset: The value XORed with the caller's lane ID.

        Returns:
            The value read from the source lane.
        """
        var lane = UInt32(lane_id())
        var src_lane = lane ^ offset
        return Self.shuffle_idx_fn(
            mask, val, src_lane.lt(UInt32(WARP_SIZE)).select(src_lane, lane)
        )

    @staticmethod
    def vote_fn[ret_type: DType](val: Bool) -> Scalar[ret_type]:
        """Lowers `vote()`, which returns the mask of warp lanes that voted
        `True`.

        A GPU plugin has to provide this. A target that doesn't override it
        rejects `vote()` at compile time.

        Parameters:
            ret_type: The mask type, `DType.uint32` or `DType.uint64`.

        Args:
            val: The calling lane's vote.

        Returns:
            The mask with bit `l` set for each lane `l` that voted `True`.
        """
        CompilationTarget.unsupported_target_error[operation="vote"]()

    @inline(.always)
    @staticmethod
    def match_any_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        """Lowers `match_any()`, which returns the mask of warp lanes whose
        bits equal the caller's.

        The default finds one group per round: the lowest lane not yet in a
        group broadcasts its bits through `shuffle_idx_fn`, and `vote_fn`
        collects the lanes holding them. That is one shuffle and one ballot
        per distinct value in the warp. A plugin with a match instruction, or
        a cheaper broadcast, overrides it.

        Parameters:
            dtype: The bits' type, `DType.uint32` or `DType.uint64`.
            mask_type: The mask type, `DType.uint32` or `DType.uint64`.

        Args:
            bits: The bits of the calling lane's value.

        Returns:
            The mask with bit `l` set for each lane `l` holding equal bits.
        """
        # `pending` is a ballot, so it's the same on every lane and the warp
        # runs each round converged, as the shuffle requires.
        var pending = Self.vote_fn[mask_type](True)
        var result = Scalar[mask_type](0)
        while pending != 0:
            var leader = UInt32(count_trailing_zeros(pending))
            var matches = Self.shuffle_idx_fn(_FULL_MASK, bits, leader) == bits
            var group = Self.vote_fn[mask_type](matches)
            if matches:
                result = group
            pending &= ~group
        return result

    @inline(.always)
    @staticmethod
    def match_all_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        """Lowers `match_all()`, which returns the mask of warp lanes if they
        all hold the caller's bits, and 0 otherwise.

        The default broadcasts the first lane's bits through `shuffle_idx_fn`
        and checks, through `vote_fn`, that the lanes holding them are all the
        active lanes. A plugin with a match instruction, or a cheaper
        broadcast, overrides it.

        Parameters:
            dtype: The bits' type, `DType.uint32` or `DType.uint64`.
            mask_type: The mask type, `DType.uint32` or `DType.uint64`.

        Args:
            bits: The bits of the calling lane's value.

        Returns:
            The mask of all lanes if they hold equal bits, otherwise 0.
        """
        var chosen = Self.shuffle_idx_fn(_FULL_MASK, bits, 0)
        var matched = Self.vote_fn[mask_type](bits == chosen)
        var active = Self.vote_fn[mask_type](True)
        return matched if matched == active else Scalar[mask_type](0)

    # ===-------------------------------------------------------------------===#
    # Graph Blob Hooks
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def whole_device_launch_config() -> GridBlockLaunchConfig:
        """Per-target plugin hook for the graph blob primitive
        `_graph_blob_launch_config`.

        It runs on the host, so the primitive reaches it through the plugin of
        the device context's target rather than `CurrentMaxPlugin`.

        Returns:
            A launch on every thread of every core of the device.

        Only invoked when `_handles_graph_blobs` is `True`; the default is
        never called.
        """
        return GridBlockLaunchConfig(grid_dim=Dim(1), block_dim=Dim(1))

    @staticmethod
    def elementwise_device_fn[
        simd_width: Int
    ](
        func: Some[def[width: Int, alignment: Int = 1](Coord) -> None],
        extents: Coord,
    ):
        """Per-target plugin hook for the graph blob loop primitive,
        `_graph_blob_foreach`: runs the calling thread's share of an
        elementwise loop over `extents`, in a launch whose every thread calls
        it.

        Parameters:
            simd_width: The width of a full-width call to `func`.

        Args:
            func: The body, called with the index of the first element it
                covers, at `width` elements of one row.
            extents: The shape of the loop.

        Only invoked when `_handles_graph_blobs` is `True`; the default is
        never called.
        """
        pass

    @staticmethod
    def graph_blob_is_thread_active(active: Int32) -> Bool:
        """Per-target plugin hook for the graph blob primitive
        `_graph_blob_is_thread_active`.

        Args:
            active: The number of blocks a call runs on, from the start of
                the launch's grid.

        Returns:
            Whether the calling thread's block is one of those.

        Only invoked when `_handles_graph_blobs` is `True`; the default is
        never called.
        """
        return False

    @staticmethod
    def graph_blob_barrier():
        """Per-target plugin hook for the graph blob primitive
        `_graph_blob_barrier`.

        Only invoked when `_handles_graph_blobs` is `True`; the default is
        never called and is a no-op.
        """
        pass

    comptime _handles_graph_blobs: Bool = False
    """Whether this plugin implements the hooks a graph blob's kernel calls."""


# ===-----------------------------------------------------------------------===#
# Plugin Default Structs
# ===-----------------------------------------------------------------------===#


struct DefaultMaxPlugin(MaxPlugin):
    """Provides the default MAX plugin behavior."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["default"]()
    # No plugin claims the host CPU, so the default names its hooks.
    comptime HookFor[target: CompilationTarget] = (
        _CPUMaxPluginHooks if target.is_cpu() else DefaultMaxPluginHooks
    )


struct DefaultMaxPluginHooks(MaxPluginHooks):
    comptime warp_size = _accelerator_warp_size()

    comptime ExecutionConfigType = CPUExecutionConfiguration


struct _CPUMaxPluginHooks(MaxPluginHooks):
    comptime warp_size = _accelerator_warp_size()

    comptime ExecutionConfigType = CPUExecutionConfiguration

    comptime extensions: HALExtensions = CPUHALExtensions


def _accelerator_warp_size() -> Int:
    """Returns the warp size of the build's `--target-accelerator`.

    Host code sizes its launches with it, and it is 0 when the build targets
    no accelerator.

    Returns:
        The accelerator's warp size, or 0 without an accelerator.
    """
    comptime if _accelerator_arch() == "":
        return 0
    else:
        return default_accelerator().gpu_info().warp_size
