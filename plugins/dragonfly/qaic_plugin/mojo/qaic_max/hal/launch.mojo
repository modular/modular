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
"""NPU kernel launches for the dragonfly HAL plugin.

Every launch packs its arguments into FAM slots and goes to the dragonfly launch
extension (`M_driver_dragonfly_queue_execute`) on a queue, with inline host data
passed as `INLINE` slots and device addresses as `BUFFER` slots.
"""

from std.sys.info import CompilationTarget
from std.sys import size_of

from std.builtin.device_passable import DevicePassable
from std.builtin.rebind import downcast
from std.math import align_up
from std.memory import ImmOpaquePointer

from qaic_max.dma import DMAAddress
from qaic_max.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    NpuArgKind,
    NpuCaptureLeafVisitor,
    looks_like_deferred_buffer,
    looks_like_dma_pointer,
    looks_like_pointer,
    make_npu_wrapper,
    npu_arg_kind,
    _npu_capture_leaf_count,
    _serialize_npu_struct,
    _walk_npu_capture_leaves,
)

from max.gpu.host._launch_args import (
    DenseArgs,
    DeviceFunctionWrapper,
    check_encodable_argument,
)
from max.gpu.host._legacy.device_attribute import DeviceAttribute

from max._driver.max_license.hal.context import Context
from max._driver.max_license.hal.extensions.traits import extension
from .execution_config.ai100 import (
    AI100ExecutionConfiguration,
    AI200ExecutionConfiguration,
    DragonflyExecutionConfiguration,
)
from .extensions import DragonflyArgKind, DragonflyLaunch, DragonflyLauncher
from max._driver.max_license.hal.kernel_args import (
    DeviceMemoryHandle,
    HalArgPacker,
    HalKernelArgs,
    KernelArgSlotKind,
    UntypedKernelArgsSpan,
    view_device_address,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import (
    STATUS_ARGUMENT_OUT_OF_RANGE,
    STATUS_INVALID_ARG,
    STATUS_UNSUPPORTED,
    HALError,
)
from max._driver.max_license.hal.stream import Stream

from qaic_sdk.host.qaic_api_jit import QAicBufferDescriptor
from qaic_sdk.host.qaic_runtime_types import QAicBuf


def _is_descriptor_list[T: AnyType]() -> Bool:
    """Whether `T` is a `List[QAicBufferDescriptor]` (one SDK descriptor per
    core) passed in place of a pointer argument."""
    return T == List[QAicBufferDescriptor]


def _declares_immutable[T: AnyType]() -> Bool:
    """Whether `T`, a `Pointer` or `TileTensor`, is immutable.

    Both types take `mut` as their first parameter, so the reflected name
    starts its parameter list with it, as in `Pointer[False, ...]`. A name in
    any other form reads as mutable, which is always safe.
    """
    # TODO(MSTDL-3513): Read a stdlib mutability trait instead of the name.
    # `layout.MutabilityKnown` would make a dependency cycle, and `Pointer`
    # doesn't conform to it.
    comptime name = reflect[T].name()
    guard case .some(open) = name.find("[") else:
        return False
    return name.find("[False,").or_else(-1) == open


trait _NpuTypedEntry:
    """Marks a `DeviceFunctionWrapper` whose kernel declares typed arguments
    that `enqueue_function` packs into FAM slots."""

    pass


struct NpuWrapper(DeviceFunctionWrapper, _NpuTypedEntry):
    """Wraps a user kernel in the `(entry_config, pointer_array) -> UInt32`
    entry point that the NPU runtime launches."""

    comptime Entry[
        ret_type: AnyType,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        //,
        f: def(*args: *declared_arg_types) thin -> ret_type,
    ] = def(
        Pointer[AicJitEntryPointConfig, MutAnyOrigin],
        Pointer[AicJitPointerArray, MutAnyOrigin],
    ) thin -> UInt32

    comptime wrap[
        ret_type: AnyType,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        //,
        f: def(*args: *declared_arg_types) thin -> ret_type,
    ]: Self.Entry[f] = make_npu_wrapper[f]


comptime Slot = ImmOpaquePointer[ImmUnsafeUntrackedOrigin]


@inline(.always)
def slot_to[T: AnyType](ref value: T) -> Slot:
    """Returns a FAM slot pointing at `value`."""
    return (
        Pointer(to=value)
        .unsafe_bitcast[NoneType]()
        .as_imm()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )


@fieldwise_init
struct PointerLeafFiller(NpuCaptureLeafVisitor):
    """Points one FAM slot at each pointer-like leaf's host field bytes."""

    var host_ptr: Pointer[UInt8, ImmUnsafeUntrackedOrigin]
    # Caller-owned Array storage, valid for the synchronous walk.
    var slots: Pointer[Slot, MutUnsafeUntrackedOrigin]
    var sizes: Pointer[UInt64, MutUnsafeUntrackedOrigin]
    var fam_idx: Int

    def visit_leaf(mut self, field_off: Int):
        self.slots.unsafe_offset(self.fam_idx)[] = self.host_ptr.unsafe_offset(
            field_off
        ).unsafe_bitcast[NoneType]()
        self.sizes.unsafe_offset(self.fam_idx)[] = 8
        self.fam_idx += 1


struct DragonflyThreadMasks(Movable):
    """The cores a `DragonflyExecutionConfiguration` enables and the threads
    each one runs."""

    comptime MAX_CORE_COUNT = max(
        AI100ExecutionConfiguration.MAX_CORE_COUNT,
        AI200ExecutionConfiguration.MAX_CORE_COUNT,
    )

    var thread_masks: Array[UInt32, Self.MAX_CORE_COUNT]
    """The threads of each core to launch, in ascending core order; the
    first `num_cores` are set to non-0 values."""

    var num_cores: Int
    """The number of cores to launch."""

    def __init__[
        max_core_count: Int, max_threads_per_core: Int, //
    ](
        out self,
        config: DragonflyExecutionConfiguration[
            max_core_count, max_threads_per_core
        ],
    ) raises HALError:
        """Reads the cores and threads that `config` enables.

        Args:
            config: The execution configuration to read.

        Raises:
            `STATUS_INVALID_ARG` if the enabled cores are not core 0, 1, 2, ...
            with no holes.
        """
        self.num_cores = 0
        comptime assert max_core_count <= Self.MAX_CORE_COUNT
        self.thread_masks = Array[UInt32, Self.MAX_CORE_COUNT](fill=0)

        for core in range(max_core_count):
            var mask = config.get_core_thread_mask(core)

            # The set of cores with launched threads must be contiguous,
            # starting at core 0. Once we've seen one empty thread `mask`, all
            # subsequent thread `mask` values must also be 0. A core set with
            # gaps is not supported.
            #
            # We `continue` instead of `break` to keep iterating to validate
            # that all remaining thread masks are 0.
            if mask == 0:
                continue

            # The mask is non-zero, so raise an error if we skipped incrementing
            # the core count due to seeing a 0 mask on a previous iteration.
            if core != self.num_cores:
                raise HALError(
                    STATUS_INVALID_ARG,
                    message=(
                        "a dragonfly launch must run on cores counted up from"
                        " core 0, without gaps"
                    ),
                )

            self.thread_masks[self.num_cores] = mask
            self.num_cores += 1

    def is_uniform(self) -> Bool:
        """Returns whether every enabled core runs the same threads."""
        for i in range(1, self.num_cores):
            if self.thread_masks[i] != self.thread_masks[0]:
                return False
        return True

    def launch(self) -> DragonflyLaunch[origin_of(self.thread_masks)]:
        """Returns a launch on these cores and threads.

        A launch whose cores run different threads points at
        `thread_masks`, so `self` must outlive it.
        """
        if self.is_uniform():
            return DragonflyLaunch[origin_of(self.thread_masks)](
                num_cores=self.num_cores,
                thread_mask=self.thread_masks[0],
            )
        return DragonflyLaunch[](
            num_cores=self.num_cores, thread_mask=0
        ).with_core_thread_masks(self.thread_masks.unsafe_ptr())


def dragonfly_execute[
    target: CompilationTarget, //
](
    queue: Queue[target],
    func: FunctionHandle,
    launch: DragonflyLaunch,
    args: UntypedKernelArgsSpan,
) raises HALError:
    """Enqueues `func` on `queue` through the dragonfly launch extension."""
    comptime Ext = type_of(queue.extensions())
    comptime if Ext.has[DragonflyLauncher]():
        extension[DragonflyLauncher](queue.extensions()).execute(
            queue._raw[],
            queue._handle,
            func,
            launch,
            args,
        )
    else:
        raise HALError(
            STATUS_UNSUPPORTED,
            message="thread-mask launches need the dragonfly HAL plugin",
        )


def dragonfly_execute[
    target: CompilationTarget, //
](
    mut stream: Stream[target],
    func: FunctionHandle,
    launch: DragonflyLaunch,
    args: UntypedKernelArgsSpan,
) raises HALError:
    """Enqueues `func` on `stream` through the dragonfly launch extension, after
    every earlier operation on `stream`."""
    stream._chain_wait()
    dragonfly_execute(stream._queue, func, launch, args)
    stream._chain_signal()


def execute_fam[
    target: CompilationTarget, //, total_slots: Int
](
    mut stream: Stream[target],
    func: FunctionHandle,
    mut slots: Array[Slot, total_slots],
    mut sizes: Array[UInt64, total_slots],
    is_inline: Array[Bool, total_slots],
    count: Int,
    var launch: DragonflyLaunch,
) raises:
    """Launches `func` with the first `count` FAM slots as `launch` describes,
    after every earlier operation on `stream`."""
    stream._chain_wait()
    execute_fam(
        stream._queue,
        func,
        slots,
        sizes,
        is_inline,
        count,
        launch^,
    )
    stream._chain_signal()


def execute_fam[
    target: CompilationTarget, //, total_slots: Int
](
    queue: Queue[target],
    func: FunctionHandle,
    mut slots: Array[Slot, total_slots],
    mut sizes: Array[UInt64, total_slots],
    is_inline: Array[Bool, total_slots],
    count: Int,
    var launch: DragonflyLaunch,
) raises:
    """Launches `func` with the first `count` FAM slots as `launch` describes;
    a launch on no cores launches nothing.

    An inline slot's bytes are copied at launch, a descriptor slot holds one SDK
    buffer descriptor per core, and any other slot points at a 64-bit device
    address.
    """
    if launch.core_mask == 0:
        return

    var kinds = List[DragonflyArgKind](capacity=count)
    for i in range(count):
        if is_inline[i]:
            kinds.append(DragonflyArgKind.INLINE)
        else:
            kinds.append(DragonflyArgKind.BUFFER)
            sizes[i] = 8
    dragonfly_execute(
        queue,
        func,
        launch^.with_arg_kinds(kinds.unsafe_ptr()),
        UntypedKernelArgsSpan(
            slots.unsafe_ptr(), sizes.unsafe_ptr(), UInt32(count)
        ),
    )


@fieldwise_init
struct _LeafAddressCopier(NpuCaptureLeafVisitor):
    """Copies the address in each pointer-like leaf of a host value into
    consecutive 8-byte address slots."""

    var src: Pointer[UInt8, ImmUnsafeUntrackedOrigin]
    var dst: Pointer[UInt8, MutUnsafeUntrackedOrigin]
    var count: Int

    def visit_leaf(mut self, field_off: Int):
        for b in range(8):
            self.dst.unsafe_offset(
                8 * self.count + b
            )[] = self.src.unsafe_offset(field_off + b)[]
        self.count += 1


trait _DragonflySlots:
    """Packed arguments whose address slots can hold SDK buffer descriptors,
    point at memory the kernel only reads, or name a buffer the kernel maps
    itself."""

    def is_descriptor_slot(self, slot: Int) -> Bool:
        """Returns whether `slot` holds SDK buffer descriptors rather than a
        device address."""
        ...

    def is_deferred_slot(self, slot: Int) -> Bool:
        """Returns whether `slot` names a buffer the launch does not map and
        the kernel maps regions of itself."""
        ...

    @staticmethod
    def is_read_only_slot(slot: Int) -> Bool:
        """Returns whether the kernel only reads the memory at the device
        address in `slot`."""
        ...

    @staticmethod
    def is_dma_slot(slot: Int) -> Bool:
        """Returns whether the kernel takes the device address in `slot` as
        a 64-bit DMA address."""
        ...


struct DragonflyKernelArgs[
    target: CompilationTarget,
    Wrapper: DeviceFunctionWrapper,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    Ts: TypeList[Trait=AnyType, ...],
](HalKernelArgs, _DragonflySlots):
    """A dragonfly launch's FAM slots, with the bytes each one points at.

    A kernel compiled behind a typed wrapper packs by its declared types, as
    `npu_arg_kind` classifies them: a static `TileTensor` or a `Pointer` takes
    one slot holding its device address, a dynamic `TileTensor` two (its
    data address, then its device-layout metadata inline), a
    `DeferredBuffer` two (its device address, which the launch records as a
    deferred-map descriptor, then its bytes inline, which the device wrapper
    patches with the buffer handle), and a scalar or struct
    one inline slot holding its device layout, as wide as the kernel declares
    it, then one address slot per nested `Pointer` or `TileTensor`. A
    `List[QAicBufferDescriptor]` in place of a pointer takes one slot holding
    one SDK buffer descriptor per core. Any other kernel takes one address
    slot per argument. A `DeviceMemoryHandle` fills an address slot with the
    device address of its memory view. For a typed kernel, a `DevicePassable`
    argument must encode as the type the kernel declares, as
    `DenseKernelArgs` requires. The address slot of a `Pointer` or `TileTensor`
    a typed kernel declares immutable is read-only, so a deferred copy from
    its memory to the host can overlap the launch.

    Parameters:
        target: The device the arguments are encoded for.
        Wrapper: The wrapper the kernel was compiled behind.
        declared_arg_types: The kernel's declared argument types.
        Ts: The argument types.
    """

    comptime _target = Self.target
    comptime _typed = conforms_to(Self.Wrapper, _NpuTypedEntry)

    @staticmethod
    def _kind[i: Int]() -> NpuArgKind:
        comptime if Self._typed:
            return npu_arg_kind[Self.declared_arg_types[i]]()
        else:
            comptime assert not looks_like_deferred_buffer[Self.Ts[i]](), (
                "a DeferredBuffer must be a typed kernel parameter; an"
                " untyped launch would pack it as a plain address and"
                " silently drop its deferred-map descriptor"
            )
            return .pointer_like

    @staticmethod
    def _inline_size[i: Int]() -> Int:
        """Returns the size of argument `i`'s inline slot, or 0 if it has
        none."""
        comptime match Self._kind[i]():
            case .dynamic_tensor:
                return size_of[Self.Ts[i], target=Self._target]()
            case .deferred_buffer:
                return size_of[
                    Self.declared_arg_types[i], target=Self._target
                ]()
            case .scalar:
                return size_of[
                    Self.declared_arg_types[i], target=Self._target
                ]()
            case .static_tensor | .pointer_like:
                return 0

    @staticmethod
    def _has_inline[i: Int]() -> Bool:
        """Returns whether argument `i` has an inline slot. A zero-sized
        scalar still has one, since the device wrapper reads a slot for every
        scalar."""
        comptime match Self._kind[i]():
            case .scalar | .dynamic_tensor | .deferred_buffer:
                return True
            case .static_tensor | .pointer_like:
                return False

    @staticmethod
    def _slot_size[i: Int]() -> Int:
        """Returns the size argument `i`'s inline slot reports to the runtime,
        or 0 if it has none. A zero-sized scalar reports 1 byte, because the
        runtime refuses an empty inline slot; the device wrapper reads none of
        it."""
        comptime if Self._has_inline[i]():
            return max(Self._inline_size[i](), 1)
        return 0

    @staticmethod
    def _has_address[i: Int]() -> Bool:
        comptime match Self._kind[i]():
            case .scalar:
                return False
            case (
                .static_tensor
                | .dynamic_tensor
                | .deferred_buffer
                | .pointer_like
            ):
                return True

    @staticmethod
    def _is_descriptors[i: Int]() -> Bool:
        """Returns whether argument `i` is a `List[QAicBufferDescriptor]`
        passed in place of a pointer. Its address slot points at the
        descriptors, whose byte length the word after it holds."""
        comptime if Self._typed:
            return Self._kind[i]() == NpuArgKind.pointer_like and (
                _is_descriptor_list[Self.Ts[i]]()
            )
        return False

    @staticmethod
    def _is_dma[i: Int]() -> Bool:
        """Returns whether a typed kernel declares argument `i` as a
        `DMAPointer`."""
        comptime if Self._typed:
            return looks_like_dma_pointer[Self.declared_arg_types[i]]()
        return False

    @staticmethod
    def _is_deferred[i: Int]() -> Bool:
        """Returns whether argument `i` is a `DeferredBuffer` the launch does
        not map, so the kernel maps regions of it itself."""
        comptime if Self._typed:
            return Self._kind[i]() == NpuArgKind.deferred_buffer
        return False

    @staticmethod
    def _leaf_count[i: Int]() -> Int:
        """Returns how many address slots follow argument `i`'s inline slot:
        one per `Pointer` or TileTensor nested in a struct passed by value."""
        comptime if Self._kind[i]() == NpuArgKind.scalar:
            return _npu_capture_leaf_count[Self.declared_arg_types[i]]()
        return 0

    @staticmethod
    def _offset[index: Int]() -> Int:
        """Returns the byte offset of argument `index`'s first slot."""
        var offset = 0
        comptime for i in range(index):
            comptime if Self._has_address[i]():
                offset += 8
            comptime if Self._is_descriptors[i]():
                offset += 8
            offset += align_up(Self._slot_size[i](), 8)
            offset += 8 * Self._leaf_count[i]()
        return offset

    @staticmethod
    def _first_slot[index: Int]() -> Int:
        var slot = 0
        comptime for i in range(index):
            slot += (
                Int(Self._has_address[i]())
                + Int(Self._has_inline[i]())
                + Self._leaf_count[i]()
            )
        return slot

    @staticmethod
    def _fills_dma_pointer[i: Int, T: AnyType]() -> Bool:
        """Returns whether argument `i`, a `T` that encodes as a device
        `Pointer` such as a `DeviceBuffer`, fills a `DMAPointer` the kernel
        declares. The address slot then holds the buffer's device address."""
        comptime if not looks_like_dma_pointer[Self.declared_arg_types[i]]():
            return False
        elif conforms_to(T, DevicePassable):
            return looks_like_pointer[downcast[T, DevicePassable].device_type]()
        return False

    @staticmethod
    def _check_typed_arg[i: Int, T: AnyType]():
        """Fails to compile if argument `i`, a `T`, can't fill the parameter a
        typed kernel declares. The launch copies a `DevicePassable` value's
        bytes as the declared type, so it must encode as that type."""
        comptime declared = Self.declared_arg_types[i]
        comptime if conforms_to(declared, DMAAddress):
            comptime assert (
                downcast[declared, DMAAddress].pointer_source == .jit_ptr
            ), (
                "a kernel parameter takes a `DMAPointer` with source"
                " `.jit_ptr`, not `.pointer`"
            )
        comptime if conforms_to(T, DeviceMemoryHandle):
            # Packing checks that the parameter takes a device address.
            pass
        elif Self._fills_dma_pointer[i, T]():
            pass
        elif conforms_to(T, DevicePassable):
            check_encodable_argument[
                Self._target,
                index=i,
                declared_arg_type=declared,
                actual_arg_type=downcast[T, DevicePassable],
            ]()

    comptime _num_slots = Self._first_slot[Self.Ts.length]()
    comptime max_slots = max(Self._num_slots, 1)
    comptime _num_words = max(Self._offset[Self.Ts.length]() // 8, 1)

    var _words: Array[UInt64, Self._num_words]

    def __init__[
        *ArgTs: AnyType
    ](out self, context: Context[Self.target], *args: *ArgTs) raises HALError:
        """Packs `args` into FAM slots.

        Parameters:
            ArgTs: The argument types, which must be `Ts`.

        Args:
            context: The context of the queue the launch runs on.
            args: The arguments.

        Raises:
            If a handle's device address can't be resolved, or a dynamic
            TileTensor's metadata can't be serialized.
        """
        comptime assert ArgTs.length == Self.Ts.length
        comptime for i in range(ArgTs.length):
            comptime assert ArgTs[i] == Self.Ts[i]
        # A raw kernel declares its entry point's parameters, not one per
        # argument, so only a typed kernel's count can be checked.
        comptime if Self._typed:
            comptime assert (
                Self.Ts.length == Self.declared_arg_types.length
            ), String(
                "the kernel takes ",
                Self.declared_arg_types.length,
                " arguments but the launch passes ",
                Self.Ts.length,
            )
        # Zeroed, so an address slot narrower than 8 bytes reads as zero
        # extended, and serialized metadata starts from a clean blob.
        self._words = Array[UInt64, Self._num_words](fill=0)

        comptime for i in range(ArgTs.length):
            comptime T = ArgTs[i]
            comptime declared = Self.declared_arg_types[i]
            comptime assert T == Self.Ts[i]
            var dst = (
                self._words.unsafe_ptr()
                .unsafe_bitcast[UInt8]()
                .unsafe_offset(Self._offset[i]())
            )
            ref arg = args[i]
            var src = Pointer(to=arg).unsafe_bitcast[UInt8]()

            comptime if Self._typed:
                Self._check_typed_arg[i, T]()
            comptime if conforms_to(T, DeviceMemoryHandle):
                comptime assert Self._kind[i]() == NpuArgKind.pointer_like or (
                    Self._kind[i]() == NpuArgKind.static_tensor
                ), String(
                    "argument #",
                    i,
                    (
                        " is a device memory handle, which fills a pointer or a"
                        " static TileTensor, but the kernel declares it as '"
                    ),
                    reflect[declared].name(),
                    "'",
                )
                dst.unsafe_bitcast[UInt64]()[] = view_device_address(
                    context, arg.memory_view(context)
                )
            elif Self._is_descriptors[i]():
                ref descs = rebind[List[QAicBufferDescriptor]](arg)
                dst.unsafe_bitcast[UInt64]()[] = UInt64(Int(descs.unsafe_ptr()))
                dst.unsafe_offset(8).unsafe_bitcast[UInt64]()[] = UInt64(
                    len(descs) * size_of[QAicBufferDescriptor]()
                )
            elif Self._has_address[i]():
                # A device pointer, or a TileTensor's data pointer, is the
                # first word of the host value.
                comptime n = min(size_of[T](), 8)
                for b in range(n):
                    dst.unsafe_offset(b)[] = src.unsafe_offset(b)[]

            comptime match Self._kind[i]():
                case .dynamic_tensor:
                    # Host and device layouts differ (host `Int` dims are 8
                    # bytes, device dims 4), so serialize rather than copy.
                    try:
                        _serialize_npu_struct[T, Self._target](
                            src, dst.unsafe_offset(8)
                        )
                    except e:
                        raise HALError(
                            STATUS_ARGUMENT_OUT_OF_RANGE, message=String(e)
                        )
                case .deferred_buffer:
                    # The struct's bytes follow its address slot. Its fields
                    # are 32-bit words, so the host bytes are the device
                    # bytes; the device wrapper replaces the first two
                    # words with the buffer handle. The declared type is
                    # the buffer's, so a mismatched dtype fails here rather
                    # than mapping the wrong element size.
                    comptime assert T == Self.declared_arg_types[i], String(
                        "argument #",
                        i,
                        " is a DeferredBuffer of '",
                        reflect[T].name(),
                        "', but the kernel declares '",
                        reflect[Self.declared_arg_types[i]].name(),
                        "'",
                    )
                    comptime size = Self._inline_size[i]()
                    comptime assert size == size_of[T](), String(
                        "argument #",
                        i,
                        " of type '",
                        reflect[T].name(),
                        "' is ",
                        size_of[T](),
                        " bytes on the host but ",
                        size,
                        " bytes on the device",
                    )
                    for b in range(size):
                        dst.unsafe_offset(8 + b)[] = src.unsafe_offset(b)[]
                case .scalar:
                    # The slot holds the value in its device layout, which
                    # the kernel reads as `declared`.
                    comptime size = Self._inline_size[i]()
                    comptime dev_size = size_of[T, target=Self._target]()
                    comptime assert dev_size == size, String(
                        "argument #",
                        i,
                        " of type '",
                        reflect[T].name(),
                        "' is ",
                        dev_size,
                        " bytes on the device but the kernel declares '",
                        reflect[declared].name(),
                        "', which is ",
                        size,
                        " bytes on the device",
                    )
                    try:
                        _serialize_npu_struct[T, Self._target](src, dst)
                    except e:
                        raise HALError(
                            STATUS_ARGUMENT_OUT_OF_RANGE, message=String(e)
                        )
                    # The device wrapper writes each nested pointer's
                    # address, from the slots after this one, into its copy.
                    comptime assert _npu_capture_leaf_count[T]() == (
                        Self._leaf_count[i]()
                    )
                    var copier = _LeafAddressCopier(
                        src.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                        dst.unsafe_offset(
                            align_up(Self._slot_size[i](), 8)
                        ).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                        0,
                    )
                    _walk_npu_capture_leaves[T, _LeafAddressCopier](copier, 0)
                case .static_tensor | .pointer_like:
                    pass

    def num_slots(self) -> Int:
        return Self._num_slots

    def slots[
        origin: ImmOrigin
    ](ref[origin] self, out result: DenseArgs[origin, Self.max_slots]):
        result = DenseArgs[origin, Self.max_slots]()
        var base = (
            self._words.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .unsafe_origin_cast[origin]()
        )
        comptime for i in range(Self.Ts.length):
            var slot = Self._first_slot[i]()
            var offset = Self._offset[i]()
            comptime if Self._is_descriptors[i]():
                var words = base.unsafe_offset(offset).unsafe_bitcast[UInt64]()
                result.addrs.unsafe_get(slot) = Pointer[NoneType, origin](
                    unsafe_from_address=Int(words[])
                )
                result.sizes.unsafe_get(slot) = words.unsafe_offset(1)[]
            elif Self._has_address[i]():
                result.addrs.unsafe_get(slot) = base.unsafe_offset(
                    offset
                ).unsafe_bitcast[NoneType]()
                result.sizes.unsafe_get(slot) = 8
                slot += 1
                offset += 8
            comptime if Self._has_inline[i]():
                result.addrs.unsafe_get(slot) = base.unsafe_offset(
                    offset
                ).unsafe_bitcast[NoneType]()
                result.sizes.unsafe_get(slot) = UInt64(Self._slot_size[i]())
                slot += 1
                offset += align_up(Self._slot_size[i](), 8)
            comptime for _ in range(Self._leaf_count[i]()):
                result.addrs.unsafe_get(slot) = base.unsafe_offset(
                    offset
                ).unsafe_bitcast[NoneType]()
                result.sizes.unsafe_get(slot) = 8
                slot += 1
                offset += 8

    def slot_kinds(self) -> Array[KernelArgSlotKind, Self.max_slots]:
        """Returns how the launch reads each slot: an address slot holds a
        device address, and an inline slot the bytes the launch copies."""
        var kinds = Array[KernelArgSlotKind, Self.max_slots](
            fill=KernelArgSlotKind.DEVICE_ADDRESS
        )
        comptime for i in range(Self.Ts.length):
            comptime if Self._has_inline[i]():
                kinds[
                    Self._first_slot[i]() + Int(Self._has_address[i]())
                ] = KernelArgSlotKind.VALUE
        return kinds^

    def is_descriptor_slot(self, slot: Int) -> Bool:
        """Returns whether `slot` holds SDK buffer descriptors rather than a
        device address."""
        comptime for i in range(Self.Ts.length):
            comptime if Self._is_descriptors[i]():
                if slot == Self._first_slot[i]():
                    return True
        return False

    def is_deferred_slot(self, slot: Int) -> Bool:
        """Returns whether `slot` names a buffer the launch does not map and
        the kernel maps regions of itself."""
        comptime for i in range(Self.Ts.length):
            comptime if Self._is_deferred[i]():
                if slot == Self._first_slot[i]():
                    return True
        return False

    @staticmethod
    def _is_read_only[i: Int]() -> Bool:
        """Returns whether a typed kernel declares argument `i` as an
        immutable `Pointer` or `TileTensor`, so it only reads the memory its
        address slot points at."""
        comptime if not Self._typed or Self._is_descriptors[i]():
            return False
        elif Self._kind[i]() == NpuArgKind.scalar:
            return False
        elif Self._kind[i]() == NpuArgKind.deferred_buffer:
            # A kernel can store through a mapping, so a deferred buffer is
            # written.
            return False
        else:
            return _declares_immutable[Self.declared_arg_types[i]]()

    @staticmethod
    def is_read_only_slot(slot: Int) -> Bool:
        """Returns whether the kernel only reads the memory at the device
        address in `slot`, as its declared argument types say."""
        comptime for i in range(Self.Ts.length):
            comptime if Self._is_read_only[i]():
                if slot == Self._first_slot[i]():
                    return True
        return False

    @staticmethod
    def is_dma_slot(slot: Int) -> Bool:
        """Returns whether the kernel takes the device address in `slot` as
        a 64-bit DMA address, as its declared argument types say."""
        comptime for i in range(Self.Ts.length):
            comptime if Self._is_dma[i]():
                if slot == Self._first_slot[i]():
                    return True
        return False


struct DragonflyArgPacker(HalArgPacker):
    """Packs a dragonfly launch's arguments as `DragonflyKernelArgs`."""

    comptime Packed[
        target: CompilationTarget,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        Ts: TypeList[Trait=AnyType, ...],
        HostArgs: TypeList[Trait=RegisterPassable, ...],
    ] = DragonflyKernelArgs[target, Wrapper, declared_arg_types, Ts]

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
        comptime assert (
            HostArgs.length == 0
        ), "a dragonfly launch doesn't take host-layout arguments"
        return DragonflyKernelArgs[target, Wrapper, declared_arg_types, Ts](
            context, *args
        )


def execute_packed[
    target: CompilationTarget, Args: HalKernelArgs, //
](
    queue: Queue[target],
    func: FunctionHandle,
    args: Args,
    var launch: DragonflyLaunch,
) raises HALError:
    """Launches `func` with the packed `args` as `launch` describes; a launch
    on no cores launches nothing.

    The caller keeps `args` alive until this returns, by which point the
    launch has copied its inline slots.
    """
    if launch.core_mask == 0:
        return
    var slots = args.slots()
    var kinds = Array[DragonflyArgKind, Args.max_slots](
        fill=DragonflyArgKind.INLINE
    )
    var slot_kinds = args.slot_kinds()
    for i in range(args.num_slots()):
        if slot_kinds[i] != KernelArgSlotKind.DEVICE_ADDRESS:
            continue
        comptime if conforms_to(Args, _DragonflySlots):
            if args.is_descriptor_slot(i):
                kinds[i] = DragonflyArgKind.DESCRIPTORS
                continue
            if args.is_dma_slot(i):
                kinds[i] = DragonflyArgKind.DMA_BUFFER
                continue
            if args.is_deferred_slot(i):
                kinds[i] = DragonflyArgKind.BUFFER_DEFERRED
                continue
            if args.is_read_only_slot(i):
                kinds[i] = DragonflyArgKind.BUFFER_READ_ONLY
                continue
        kinds[i] = DragonflyArgKind.BUFFER
    dragonfly_execute(
        queue,
        func,
        launch^.with_arg_kinds(kinds.unsafe_ptr()),
        UntypedKernelArgsSpan(
            slots.addrs.unsafe_ptr().unsafe_bitcast[Slot](),
            slots.sizes.unsafe_ptr(),
            UInt32(args.num_slots()),
        ),
    )
    _ = slots^


def default_core_count[
    target: CompilationTarget
](stream: Stream[target]) raises -> Int:
    """Returns how many cores a launch that doesn't name a count runs on:
    every core of `stream`'s device."""
    return Int(
        stream._queue._context[]
        .device()
        .get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT._value)
    )
