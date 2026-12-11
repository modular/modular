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
"""Kernel arguments for a typed `Queue.execute`.

Defines the device memory handles a launch takes, the packed arguments the
MAX plugin's `enqueue` reads, and the `ArgPacker` traits that pack them.
"""

from std.builtin.device_passable import (
    DevicePassable,
    DevicePointerLike,
    DeviceTypeEncoder,
)
from std.builtin.rebind import downcast
from std.math import align_up
from std.memory import MutOpaquePointer, OpaquePointer, unsafe_memcpy
from std.reflection import reflect
from std.sys import align_of, size_of
from std.sys.info import CompilationTarget, _TargetType, _current_target

from max.gpu.host._launch_args import (
    DenseArgs,
    DeviceFunctionWrapper,
    SlotLayout,
    _encoded_arg_slot,
    check_encodable_argument,
)

from .context import Context
from .plugin import M_driver_memory_view
from .status import HALError


trait DeviceMemoryHandle:
    """A handle to device memory that a kernel's pointer argument can take.

    Kernels declare pointers, but a HAL allocation is a handle that only its
    plugin can turn into a kernel argument, so a launch takes the memory view
    the handle names and the plugin's packer encodes it. Device pointers and
    `TileTensor`s already carry their address and are passed as
    `DevicePassable` values.
    """

    def memory_view[
        context_target: CompilationTarget
    ](
        self, context: Context[context_target]
    ) raises HALError -> M_driver_memory_view:
        """Returns the memory handle and byte range this handle refers to.

        Parameters:
            context_target: The device the launch runs on.

        Args:
            context: The context of the queue the launch runs on.

        Returns:
            The view a kernel's pointer argument reads through.

        Raises:
            If the memory isn't `context`'s.
        """
        ...


def view_device_address[
    target: CompilationTarget
](
    context: Context[target], view: M_driver_memory_view
) raises HALError -> UInt64:
    """Returns the device address a kernel reads `view` at.

    Parameters:
        target: The device the launch runs on.

    Args:
        context: The context the viewed memory belongs to.
        view: The memory and byte range to resolve.

    Returns:
        The allocation's device address plus the view's offset.

    Raises:
        If the plugin can't report the allocation's address.
    """
    return (
        context._core[]
        ._raw[]
        .get_memory_property["address", UInt64](view.memory)
        + view.offset
    )


def _is_kernel_arg[T: AnyType]() -> Bool:
    """Returns whether a typed `Queue.execute` can pass a `T` argument."""
    return conforms_to(T, DeviceMemoryHandle) or conforms_to(T, DevicePassable)


def encode_target[target: CompilationTarget]() -> _TargetType:
    """Returns the target whose data layout a launch on `target`'s device
    encodes its arguments with.

    Parameters:
        target: The device the launch runs on.

    Returns:
        The device's target, or the host's for a device without one.
    """
    comptime if target.is_accelerator():
        return target._mlir_value
    else:
        return _current_target()


@fieldwise_init
struct _SpecDeviceTypeEncoder[device_target: CompilationTarget](
    DeviceTypeEncoder
):
    """Encodes `DevicePassable` values for `device_target`'s device, whichever device
    the build defaults to."""

    comptime _raw_mlir_target = encode_target[Self.device_target]()

    def encode_device_ptr[
        DevicePointerType: DevicePointerLike
    ](mut self, value: DevicePointerType, dst: MutOpaquePointer[_]):
        value.unsafe_ptr()._to_device_type(self, dst)


@fieldwise_init
struct KernelArgSlotKind(Equatable, TrivialRegisterPassable):
    """How a launch reads the bytes an argument slot points at."""

    var _value: UInt8

    comptime VALUE = Self(_value=0)
    """The slot points at the argument's encoded bytes, which the launch
    copies."""

    comptime DEVICE_ADDRESS = Self(_value=1)
    """The slot points at the 64-bit device address of memory the kernel
    reads through."""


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
    reads them. The core packs the arguments with the MAX plugin's `ArgPacker`
    and hands them to its `enqueue`, or to the queue's raw `execute`.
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


@align(alignment)
struct _AlignedBytes[size: Int, alignment: Int](Movable):
    """Zeroed bytes whose first byte is `alignment`-aligned."""

    var bytes: Array[Byte, Self.size]

    def __init__(out self):
        self.bytes = Array[Byte, Self.size](fill=0)


struct DenseKernelArgs[
    target: CompilationTarget,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    Ts: TypeList[Trait=AnyType, ...],
    HostArgs: TypeList[Trait=RegisterPassable, ...],
](HalKernelArgs):
    """Arguments packed in order, each encoded as the kernel declares it.

    Every argument takes one slot holding its device encoding, in the slot
    layout `DeviceContext.enqueue_function` launches with, and a device memory
    handle takes one slot holding its device address. Each host-layout
    argument then takes one slot holding a copy of its bytes. Zero-sized
    arguments take no slot.

    Parameters:
        target: The device the arguments are encoded for.
        declared_arg_types: The kernel's declared argument types.
        Ts: The argument types, each a `DeviceMemoryHandle` or
            `DevicePassable`.
        HostArgs: The types of the host-layout arguments that follow them.
    """

    comptime _Encoder = _SpecDeviceTypeEncoder[Self.target]
    comptime _encoder_target = Self._Encoder.target()

    @staticmethod
    def _encoded_slot[T: AnyType]() -> SlotLayout:
        comptime if conforms_to(T, DeviceMemoryHandle):
            return SlotLayout(size_of[UInt64](), align_of[UInt64]())
        elif conforms_to(T, DevicePassable):
            return _encoded_arg_slot[
                downcast[T, DevicePassable], Self._encoder_target
            ]()
        else:
            return SlotLayout(0, 1)

    @staticmethod
    def _encoded_size[T: AnyType]() -> Int:
        return Self._encoded_slot[T]().size

    @staticmethod
    def _encoded_end[count: Int]() -> Int:
        """Returns the end offset of the slots of the first `count`
        arguments."""
        var end = 0
        comptime for i in range(count):
            comptime slot = Self._encoded_slot[Self.Ts[i]]()
            comptime if slot.size != 0:
                end = align_up(end, slot.align) + slot.size
        return end

    @staticmethod
    def _offset[index: Int]() -> Int:
        return align_up(
            Self._encoded_end[index](),
            Self._encoded_slot[Self.Ts[index]]().align,
        )

    @staticmethod
    def _buffer_align() -> Int:
        var align = 8
        comptime for i in range(Self.Ts.length):
            align = max(align, Self._encoded_slot[Self.Ts[i]]().align)
        return align

    @staticmethod
    def _slot_count[index: Int]() -> Int:
        var count = 0
        comptime for i in range(index):
            comptime if Self._encoded_size[Self.Ts[i]]() != 0:
                count += 1
        return count

    @staticmethod
    def _host_offset[index: Int]() -> Int:
        var offset = align_up(Self._encoded_end[Self.Ts.length](), 8)
        comptime for i in range(index):
            offset += align_up(size_of[Self.HostArgs[i]](), 8)
        return offset

    @staticmethod
    def _host_slot_count[index: Int]() -> Int:
        var count = Self._slot_count[Self.Ts.length]()
        comptime for i in range(index):
            comptime if size_of[Self.HostArgs[i]]() != 0:
                count += 1
        return count

    comptime _num_slots = Self._host_slot_count[Self.HostArgs.length]()
    comptime max_slots = max(Self._num_slots, 1)
    comptime _Buffer = _AlignedBytes[
        max(Self._host_offset[Self.HostArgs.length](), 1),
        Self._buffer_align(),
    ]

    var _buffer: Self._Buffer

    def __init__[
        *ArgTs: AnyType
    ](
        out self,
        context: Context[Self.target],
        *args: *ArgTs,
        host_args: Tuple[*Self.HostArgs],
    ) raises HALError:
        """Encodes `args` as `declared_arg_types` declares them, and copies
        `host_args` after them.

        Parameters:
            ArgTs: The argument types, which must be `Ts`.

        Args:
            context: The context of the queue the launch runs on.
            args: The arguments.
            host_args: The host-layout arguments.

        Raises:
            If a handle's device address can't be resolved.
        """
        comptime assert ArgTs.length == Self.Ts.length
        comptime for i in range(ArgTs.length):
            comptime assert ArgTs[i] == Self.Ts[i]
        comptime assert (
            Self.Ts.length + Self.HostArgs.length
            == Self.declared_arg_types.length
        ), String(
            "the kernel takes ",
            Self.declared_arg_types.length,
            " arguments but the launch passes ",
            Self.Ts.length + Self.HostArgs.length,
        )
        self._buffer = Self._Buffer()
        var encoder = Self._Encoder()

        comptime for i in range(ArgTs.length):
            comptime T = ArgTs[i]
            comptime assert T == Self.Ts[i]
            comptime declared = Self.declared_arg_types[i]
            var dst = (
                self._buffer.bytes.unsafe_ptr()
                .unsafe_offset(Self._offset[i]())
                .unsafe_bitcast[NoneType]()
            )
            comptime if conforms_to(T, DeviceMemoryHandle):
                comptime assert (
                    size_of[declared, target=Self._encoder_target]()
                    == size_of[UInt64]()
                ), String(
                    "argument #",
                    i,
                    (
                        " is a device memory handle, which fills a pointer, but"
                        " the kernel declares it as '"
                    ),
                    reflect[declared].name(),
                    "'",
                )
                ref handle = rebind[downcast[T, DeviceMemoryHandle]](args[i])
                dst.unsafe_bitcast[UInt64]()[] = view_device_address(
                    context, handle.memory_view(context)
                )
            else:
                comptime DevT = downcast[T, DevicePassable]
                check_encodable_argument[
                    Self._encoder_target,
                    index=i,
                    declared_arg_type=declared,
                    actual_arg_type=DevT,
                ]()
                rebind[DevT](args[i])._to_device_type(encoder, dst)

        comptime for i in range(Self.HostArgs.length):
            comptime size = size_of[Self.HostArgs[i]]()
            comptime if size != 0:
                unsafe_memcpy(
                    dest=self._buffer.bytes.unsafe_ptr().unsafe_offset(
                        Self._host_offset[i]()
                    ),
                    src=Pointer(to=host_args[i]).unsafe_bitcast[UInt8](),
                    count=size,
                )

    def num_slots(self) -> Int:
        return Self._num_slots

    def slots[
        origin: ImmOrigin
    ](ref[origin] self, out result: DenseArgs[origin, Self.max_slots]):
        result = DenseArgs[origin, Self.max_slots]()
        var base = self._buffer.bytes.unsafe_ptr().unsafe_origin_cast[origin]()
        comptime for i in range(Self.Ts.length):
            comptime size = Self._encoded_size[Self.Ts[i]]()
            comptime if size != 0:
                comptime slot = Self._slot_count[i]()
                result.addrs.unsafe_get(slot) = base.unsafe_offset(
                    Self._offset[i]()
                ).unsafe_bitcast[NoneType]()
                result.sizes.unsafe_get(slot) = UInt64(size)
        comptime for i in range(Self.HostArgs.length):
            comptime size = size_of[Self.HostArgs[i]]()
            comptime if size != 0:
                comptime slot = Self._host_slot_count[i]()
                result.addrs.unsafe_get(slot) = base.unsafe_offset(
                    Self._host_offset[i]()
                ).unsafe_bitcast[NoneType]()
                result.sizes.unsafe_get(slot) = UInt64(size)


struct DenseArgPacker(HalArgPacker):
    """Packs arguments as `DenseKernelArgs`, for devices whose runtime takes
    an array of argument addresses."""

    comptime Packed[
        target: CompilationTarget,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        Ts: TypeList[Trait=AnyType, ...],
        HostArgs: TypeList[Trait=RegisterPassable, ...],
    ] = DenseKernelArgs[target, declared_arg_types, Ts, HostArgs]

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
        return DenseKernelArgs[target, declared_arg_types, Ts, HostArgs](
            context, *args, host_args=host_args
        )


# ===-------------------------------------------------------------------===#
# Untyped kernel args span
# ===-------------------------------------------------------------------===#


@fieldwise_init
struct UntypedKernelArgsSpan[
    args_origin: ImmOrigin,
    addrs_origin: ImmOrigin,
    sizes_origin: ImmOrigin,
](TrivialRegisterPassable):
    """A view of the packed argument slots of a launch, as the plugin's
    `execute` entry point takes them.

    Slot `i` of `addrs` points at the bytes of the `i`-th argument, and slot
    `i` of `sizes` is that argument's size in bytes. The span doesn't own
    either array.

    Parameters:
        args_origin: The origin the argument address pointers borrow from.
        addrs_origin: The origin of the array of argument addresses.
        sizes_origin: The origin of the array of argument sizes.
    """

    var addrs: Pointer[OpaquePointer[Self.args_origin], Self.addrs_origin]
    """The address of each argument's bytes."""
    var sizes: ImmPointer[UInt64, Self.sizes_origin]
    """The size in bytes of each argument."""
    var num_args: UInt32
    """The number of arguments, the length of `addrs` and `sizes`."""
