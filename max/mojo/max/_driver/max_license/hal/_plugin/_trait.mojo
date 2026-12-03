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
from max.gpu.host._launch_args import (
    DenseArgs,
    DeviceFunctionWrapper,
    _IdentityWrapper,
)

from ..context import Context
from ..kernel_args import DenseArgPacker, KernelArgSlotKind
from ..status import HALError


trait HalPluginHooks:
    """Compile-time hook interface for pluggable HAL behavior."""

    comptime ArgPacker: HalArgPacker = DenseArgPacker
    """Packs a launch's arguments into the slots the plugin's runtime reads,
    before the MAX plugin's `enqueue` launches them."""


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


struct DefaultHalPluginHooks(HalPluginHooks):
    """The HAL hooks of a plugin that overrides none of them."""

    pass
