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

from std.sys.info import CompilationTarget
from std.collections import OptionalReg
from max.gpu.host._launch_args import (
    DenseArgs,
    DeviceFunctionWrapper,
    _IdentityWrapper,
)
from max.gpu.host._legacy.dim import Dim
from max.gpu.host._legacy.launch_attribute import LaunchAttribute

from ..context import Context
from ..kernel_args import DenseArgPacker, KernelArgSlotKind
from ..plugins import FunctionHandle
from ..status import STATUS_INVALID_ARG, HALError
from ..queue import Queue

from std.builtin.rebind import downcast
from max.gpu.host import ExecutionConfig, GridBlockExecutionConfig
from ..execution_config.cpu_execution_config import CPUExecutionConfiguration
from ..extensions.cpu import CPUHALExtensions
from ..extensions.traits import DefaultHALExtensions, HALExtensions


trait HalPluginHooks:
    """Compile-time hook interface for pluggable HAL behavior."""

    comptime ExecutionConfigType: ExecutionConfig

    comptime extensions: HALExtensions = DefaultHALExtensions

    comptime Launcher: HalLauncher = DefaultHalLauncher
    """Launches every typed launch once its arguments are packed."""

    comptime ArgPacker: HalArgPacker = DenseArgPacker
    """Packs a launch's arguments into the slots the plugin's runtime reads,
    before the `Launcher` launches them."""


trait HalLauncher:
    """Launches a kernel with arguments packed by the plugin's `ArgPacker`.

    `DefaultHalLauncher` launches grid/block configs. A plugin with its own
    launch ABI supplies a launcher that launches the configs it supports, can
    forward grid/block configs to `DefaultHalLauncher.enqueue`, and rejects
    any other config. The launcher also decides which grid and block
    dimensions are valid.

    The caller keeps the packed arguments alive until `enqueue` returns.
    """

    @staticmethod
    def enqueue[
        target: CompilationTarget,
        ExecutionConfigType: ExecutionConfig,
        Args: HalKernelArgs,
        o: ImmOrigin,
        //,
    ](
        queue: Queue[target],
        func: FunctionHandle,
        args: Args,
        execution_config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError:
        """Launches `func` on `queue` with the packed `args` as
        `execution_config` describes, applying the caller's launch
        `attributes`, such as a cluster dimension or programmatic dependent
        launch. A launcher that can't apply them raises."""
        ...


trait HalArgPacker:
    """Packs a launch's arguments into the slots the plugin's runtime reads.

    The default suits devices whose runtime takes an array of argument
    addresses; a plugin with its own argument ABI overrides it.
    """

    comptime Packed[
        target: CompilationTarget,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        Ts: TypeList[Trait=AnyType, ...],
        HostArgs: TypeList[Trait=RegisterPassable, ...],
    ]: HalKernelArgs
    """The packed arguments of a launch on `target`'s device of a kernel
    compiled behind `Wrapper`, declaring `declared_arg_types`, with arguments
    of types `Ts` followed by host-layout arguments of types `HostArgs`."""

    @staticmethod
    def pack[
        target: CompilationTarget,
        Ts: TypeList[Trait=AnyType, ...],
        HostArgs: TypeList[Trait=RegisterPassable, ...],
        //,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
    ](
        context: Context[target],
        *args: *Ts,
        host_args: Tuple[*HostArgs] = (),
    ) raises HALError -> Self.Packed[
        target, Wrapper, declared_arg_types, Ts, HostArgs
    ]:
        """Packs `args` for a launch on `context`'s device.

        Parameters:
            target: The device the launch runs on.
            Ts: The argument types.
            HostArgs: The types of the host-layout arguments.
            Wrapper: The wrapper the kernel was compiled behind.
            declared_arg_types: The kernel's declared argument types.

        Args:
            context: The context of the queue the launch runs on.
            args: The arguments.
            host_args: Arguments that follow `args`, passed with their host
                layout, such as a capturing closure.

        Returns:
            The packed arguments.

        Raises:
            If a handle's device address can't be resolved.
        """
        ...


trait HalKernelArgs(Deinitable, Movable):
    """The packed arguments of one launch, as the plugin's runtime reads them.

    Holds the bytes its slots point at, so it must outlive the enqueue that
    reads them. The core packs the arguments with the plugin's `ArgPacker`
    and hands them to the plugin's launcher, or to the queue's raw `execute`.
    """

    comptime max_slots: Int
    """The capacity of the slot arrays `slots` and `slot_kinds` return."""

    def num_slots(self) -> Int:
        """Returns the number of slots the launch reads."""
        ...

    def slots[
        origin: ImmOrigin
    ](ref[origin] self, out result: DenseArgs[origin, Self.max_slots]):
        """Returns the address and size of each slot.

        Parameters:
            origin: The origin of `self`, which the slot addresses point into.

        Returns:
            The first `num_slots()` addresses and sizes, in the order the
            kernel reads them.
        """
        ...

    def slot_kinds(self) -> Array[KernelArgSlotKind, Self.max_slots]:
        """Returns how the launch reads each slot.

        Returns:
            The kind of each of the first `num_slots()` slots; by default
            every slot is a `VALUE`.
        """
        return Array[KernelArgSlotKind, Self.max_slots](
            fill=KernelArgSlotKind.VALUE
        )


# ===-----------------------------------------------------------------------===#
# Plugin Default Structs
# ===-----------------------------------------------------------------------===#


struct DefaultHalLauncher(HalLauncher):
    """Launches grid/block configs with the packed argument slots.

    A launch whose grid or block has a component outside `[1, Int32.max]`
    raises. Any other kind of config fails to compile.
    """

    @staticmethod
    def enqueue[
        target: CompilationTarget,
        ExecutionConfigType: ExecutionConfig,
        Args: HalKernelArgs,
        o: ImmOrigin,
        //,
    ](
        queue: Queue[target],
        func: FunctionHandle,
        args: Args,
        execution_config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError:
        comptime assert conforms_to(
            ExecutionConfigType, GridBlockExecutionConfig
        ), "the active HAL plugin's launcher only takes grid/block configs"
        ref config = rebind[
            downcast[ExecutionConfigType, GridBlockExecutionConfig]
        ](execution_config)
        _check_dims_in_range(config.get_grid_dim(), "grid_dim")
        _check_dims_in_range(config.get_block_dim(), "block_dim")
        var slots = args.slots()
        var attribute_ptr = OptionalReg[OpaquePointer[MutUntrackedOrigin]](None)
        if len(attributes) != 0:
            attribute_ptr = (
                attributes.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
        queue.execute(
            func,
            config,
            args=slots.addrs.unsafe_ptr(),
            arg_sizes=slots.sizes.unsafe_ptr(),
            num_args=UInt32(args.num_slots()),
            attributes=attribute_ptr,
            num_attributes=UInt32(len(attributes)),
        )
        _ = slots^


struct DefaultHalPluginHooks(HalPluginHooks):
    comptime ExecutionConfigType = CPUExecutionConfiguration

    comptime extensions = DefaultHALExtensions


struct CPUHalPluginHooks(HalPluginHooks):
    """The host CPU's HAL hooks: the default ones plus its own extensions."""

    comptime ExecutionConfigType = CPUExecutionConfiguration

    comptime extensions: HALExtensions = CPUHALExtensions


# ===-----------------------------------------------------------------------===#
# Helpers
# ===-----------------------------------------------------------------------===#


def _check_dims_in_range(dim: Dim, name: StaticString) raises HALError:
    # Drivers take launch dims as 32-bit values, so a larger one would be
    # truncated.
    _check_dim_in_range(dim.x(), name, "x")
    _check_dim_in_range(dim.y(), name, "y")
    _check_dim_in_range(dim.z(), name, "z")


def _check_dim_in_range(
    value: Int, name: StaticString, axis: StaticString
) raises HALError:
    if value <= 0 or value > Int(Int32.max):
        raise HALError(
            STATUS_INVALID_ARG,
            message=String(
                name, ".", axis, " must be in [1, Int32.max], but it is ", value
            ),
        )
