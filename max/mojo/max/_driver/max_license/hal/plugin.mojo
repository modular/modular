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
"""HAL plugin loader.

Loads a HAL plugin shared library and resolves all required function pointers
from the M_driver_* C API.
"""

from std.atomic import Atomic
from std.collections import OptionalReg

from std.ffi import (
    OwnedDLHandle,
    RTLD,
    CStringSpan,
    UnsafeUnion,
    c_char,
)

from std.memory import (
    alloc,
    Allocation,
    dealloc,
    ImmPointer,
    Layout,
    MutPointer,
    OpaquePointer,
    OwnedPointer,
    Pointer,
    MaybeUninit,
    ThinAllocation,
)
from std.os import abort
from std.reflection import reflect
from std.utils.lock import BlockingScopedLock, BlockingSpinLock

from .status import (
    STATUS_SUCCESS,
    STATUS_UNKNOWN_ERROR,
    STATUS_UNKNOWN_PROPERTY_NAME,
    STATUS_UNKNOWN_SYMBOL,
    HALError,
)

from .plugins import *
from .plugin_spec import DriverPluginEntry
from .kernel_args import UntypedKernelArgsSpan
from max.gpu.host import LaunchAttribute


def raise_on_error(
    driver: RawDriver, status: PluginResultCode, what: StaticString
) raises HALError:
    """Raises the driver's message for `status` unless it is a success.

    Args:
        driver: The driver that returned `status`.
        status: The status of a plugin call.
        what: The action that failed, to complete "failed to ...".

    Raises:
        If `status` is not `STATUS_SUCCESS`.
    """
    if status != STATUS_SUCCESS:
        var err = driver.get_status_message(status)
        raise HALError(
            err.status, message=String(t"failed to {what}: {err.message}")
        )


struct _ExtensionEntry(Movable):
    """One extension set a driver built, with its type erased."""

    var name: StaticString
    var storage: ThinAllocation[NoneType]
    var destroy: def(var storage: ThinAllocation[NoneType]) thin -> None

    def __init__[
        E: HALPluginConstructable
    ](out self, var allocation: Allocation[E, alignment=_]):
        """Takes ownership of an allocation that holds an extension set.

        Parameters:
            E: The extension set type.

        Args:
            allocation: Storage holding an initialized `E`, which this entry
                destroys and frees.
        """

        def destroy(var storage: ThinAllocation[NoneType]):
            var typed = ThinAllocation[E](
                unsafe_owned_ptr=storage^.unsafe_leak().unsafe_bitcast[E]()
            )
            typed.unsafe_ptr().unsafe_deinit_pointee()
            dealloc(typed^.unsafe_with_layout(Layout[E].single()))

        self.name = reflect[E].name()
        self.storage = ThinAllocation[NoneType](
            unsafe_owned_ptr=allocation
            ^.into_thin().unsafe_leak().unsafe_bitcast[NoneType]()
        )
        self.destroy = destroy

    def __deinit__(deinit self):
        self.destroy(self.storage^)


comptime _EXTENSION_CAPACITY = 8


struct _ExtensionCache(Movable):
    """The extension sets built for one loaded plugin, at most one per type.

    A driver's sets all come from its own library, so the cache lives on the
    driver, not in the `Device` and `Context` values that need a set.

    Readers take no lock. Entries are only appended, into storage that never
    moves, and `count` publishes each one after it is written. Builders hold
    `lock`.
    """

    var lock: BlockingSpinLock
    var count: Atomic[Int64]
    var entries: List[_ExtensionEntry]

    def __init__(out self):
        self.lock = BlockingSpinLock()
        self.count = Atomic[Int64](0)
        # TODO(MSTDL-3299): A driver builds a few sets at most. A driver that
        # needs more than `_EXTENSION_CAPACITY` needs a larger capacity.
        self.entries = List[_ExtensionEntry](capacity=_EXTENSION_CAPACITY)

    def _index_of(ref self, name: StaticString) -> Int:
        """Returns the index of the published set named `name`, or -1."""
        var published = Int(self.count.load[ordering=.acquire]())
        var entries = self.entries.unsafe_ptr()
        for i in range(published):
            if entries.unsafe_offset(i)[].name == name:
                return i
        return -1

    def _set[
        origin: MutOrigin, //, E: HALPluginConstructable
    ](ref[origin] self, index: Int) -> ref[ImmOrigin(origin)] E:
        """Returns the published set at `index`, as an `E`."""
        return (
            self.entries.unsafe_ptr()
            .unsafe_offset(index)[]
            .storage.unsafe_ptr()
            .unsafe_bitcast[E]()
            .as_imm()
            .unsafe_origin_cast[ImmOrigin(origin)]()[]
        )

    def get[
        origin: MutOrigin, //, E: HALPluginConstructable
    ](ref[origin] self) -> ref[ImmOrigin(origin)] E:
        """Returns the set of type `E`, which must have been built.

        Parameters:
            origin: The origin of the borrow of `self`, inferred at the call
                site.
            E: The extension set type.

        Returns:
            The set.
        """
        comptime name = reflect[E].name()
        var index = self._index_of(name)
        if index < 0:
            abort(t"the extension set {name} was never built for this driver")
        return self._set[E](index)

    def get_or_build[
        origin: MutOrigin, //, E: HALPluginConstructable
    ](
        ref[origin] self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> ref[ImmOrigin(origin)] E:
        """Returns the set of type `E`, building it from `lib` if needed.

        Parameters:
            origin: The origin of the borrow of `self`, inferred at the call
                site.
            E: The extension set type.

        Args:
            lib: The plugin library.
            so_path: The plugin's path, for error messages.

        Returns:
            The set.

        Raises:
            If the plugin exports only part of a capability group.
        """
        comptime name = reflect[E].name()
        var index = self._index_of(name)
        if index < 0:
            with BlockingScopedLock(self.lock):
                # Another thread may have built it while this one waited.
                index = self._index_of(name)
                if index < 0:
                    if len(self.entries) == _EXTENSION_CAPACITY:
                        abort(
                            t"a driver built more than {_EXTENSION_CAPACITY}"
                            t" extension sets"
                        )
                    var box = alloc(Layout[E].single())
                    try:
                        box.unsafe_ptr().unsafe_write(E(lib, so_path))
                    except e:
                        dealloc(box^)
                        raise e^
                    self.entries.append(_ExtensionEntry(box^))
                    index = len(self.entries) - 1
                    self.count.store[ordering=.release](
                        Int64(len(self.entries))
                    )
        return self._set[E](index)


@fieldwise_init
struct RawDriver(Movable):
    var _raw: RawPlugin

    # Set by `Driver.create` after `M_driver_create` succeeds.
    # None until the driver handle is bound.
    # Used to avoid every HAL struct needing to carry around
    # a DriverHandle or indirect through the ownership hierarchy
    # to obtain it.
    var _driver_handle: DriverHandle

    # Built lazily, through the pointer, because a `RawDriver` is shared
    # immutably.
    var _extension_cache: OwnedPointer[_ExtensionCache]

    # Nonzero once a device of this plugin has passed `check_plugin_groups`.
    # Devices may open on several threads, so access it atomically.
    var _groups_checked: UInt8

    @staticmethod
    def load(entry: DriverPluginEntry) raises HALError -> Self:
        """Loads a plugin and creates its driver.

        A bare path's name is its path. A failure keeps the status the plugin
        or the loader reported.
        """
        var lib: OwnedDLHandle
        try:
            lib = OwnedDLHandle(entry.path, RTLD.NOW)
        except e:
            raise HALError(
                STATUS_UNKNOWN_ERROR,
                message=String(t"failed to open plugin '{entry.path}': {e}"),
            )
        var raw = RawPlugin(
            lib^,
            name=entry.name if entry.name else entry.path,
            so_path=entry.path,
        )
        var driver_handle = raw._create_init_driver()
        return RawDriver(
            raw^,
            driver_handle,
            OwnedPointer(_ExtensionCache()),
            _groups_checked=0,
        )

    def __deinit__(deinit self):
        # Move `_plugin` into a local so its `OwnedDLHandle` stays alive
        # until after the `destroy` call returns — ASAP destruction would
        # otherwise `dlclose` the `.so` (unmapping the code page) before
        # we call through the function pointer.
        var plugin = self._raw^
        var status = plugin.base.destroy.get()(self._driver_handle)
        if status != STATUS_SUCCESS:
            print("warning: driver destroy failed with status:", status)
        _ = plugin^

    def _unsafe_mut_extension_cache(
        imm self,
    ) -> ref[
        origin_of(self._extension_cache).unsafe_mut_cast[True]()
    ] _ExtensionCache:
        """Returns the extension cache, mutably.

        SAFETY: The cache is the one mutable part of a driver that is
        otherwise shared immutably. Its methods hold `lock` for every access.
        """
        return (
            self._extension_cache.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[
                origin_of(self._extension_cache).unsafe_mut_cast[True]()
            ]()[]
        )

    # TODO: `HALFunction` should, eventually, be able to
    # do the vast majority of this automagically with a _partially_ bound
    # thin fn type that can ensure safety at call site, and a rebind
    # to some concrete type internally.
    # See DRIV-6, MOCO-3661

    def device_count(mut self) raises HALError -> Int64:
        var num_devices = MaybeUninit(Int64(0))
        var status = self._raw.base.device_count.get()(
            self._driver_handle, OutParam[Int64](to=num_devices)
        )

        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise err^

        return num_devices.unsafe_assume_init()

    def get_device_attribute(
        self, device: DeviceHandle, attribute: Int32
    ) raises HALError -> Int32:
        var value = MaybeUninit[Int32]()
        var status = self._raw.base.device_attribute.get()(
            device, attribute, OutParam[Int32](to=value)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get device attribute {attribute}: {err.message}"
                ),
            )
        return value.unsafe_assume_init()

    # ===-------------------------------------------------------------------===#
    # Queue operations
    # ===-------------------------------------------------------------------===#

    def create_queue(
        self, context: ContextHandle, *, priority_hint: Int32 = 0
    ) raises HALError -> QueueHandle:
        var queue = MaybeUninit[QueueHandle]()
        var status = STATUS_SUCCESS
        var created_with_priority = False
        if priority_hint != 0:
            if case .some(group) = self._raw.queue_priority:
                status = group.queue_create_with_priority.get()(
                    context, priority_hint, OutParam[QueueHandle](to=queue)
                )
                created_with_priority = True
        if not created_with_priority:
            status = self._raw.base.queue_create.get()(
                context, OutParam[QueueHandle](to=queue)
            )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to create queue: {err.message}"),
            )
        return queue.unsafe_assume_init()

    def context_queue_priority_range(
        self, context: ContextHandle
    ) raises HALError -> Tuple[Int32, Int32]:
        if case .some(group) = self._raw.queue_priority:
            var least = MaybeUninit[Int32]()
            var greatest = MaybeUninit[Int32]()
            var status = group.context_queue_priority_range.get()(
                context,
                OutParam[Int32](to=least),
                OutParam[Int32](to=greatest),
            )
            if status != STATUS_SUCCESS:
                var err = self.get_status_message(status)
                raise HALError(
                    err.status,
                    message=String(
                        t"failed to query queue priority range: {err.message}"
                    ),
                )
            return (least.unsafe_assume_init(), greatest.unsafe_assume_init())
        return (Int32(0), Int32(0))

    def destroy_queue[
        ctx_origin: Origin, //
    ](
        self,
        context: Pointer[ContextHandle.T, ctx_origin],
        queue: QueueHandle,
    ) raises HALError:
        var status = self._raw.base.queue_destroy.get()(
            rebind[ContextHandle](context), queue
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to destroy queue: {err.message}"),
            )

    # ===-------------------------------------------------------------------===#
    # Context lifecycle
    # ===-------------------------------------------------------------------===#

    def destroy_context(self, context: ContextHandle) raises HALError:
        var status = self._raw.base.context_destroy.get()(context)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to destroy context: {err.message}"),
            )

    def _current_context(self) raises HALError -> RawPluginCurrentContext:
        if case .some(group) = self._raw.current_context:
            return group
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message=String(
                t"plugin {self._raw.name} does not export the current_context"
                t" group"
            ),
        )

    def set_context_current(self, context: ContextHandle) raises HALError:
        var status = self._current_context().context_set_current.get()(context)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to set context current: {err.message}"),
            )

    def get_current_driver_context(
        self, context: ContextHandle
    ) raises HALError -> Int:
        var driver_context = MaybeUninit[Int]()
        var status = (
            self._current_context().context_get_current_driver_context.get()(
                context, OutParam[Int](to=driver_context)
            )
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get current driver context: {err.message}"
                ),
            )
        return driver_context.unsafe_assume_init()

    def set_current_driver_context(
        self, context: ContextHandle, driver_context: Int
    ) raises HALError:
        var status = (
            self._current_context().context_set_current_driver_context.get()(
                context, driver_context
            )
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to set current driver context: {err.message}"
                ),
            )

    def get_context_memory_info(
        self, context: ContextHandle
    ) raises HALError -> Tuple[UInt64, UInt64]:
        var free = MaybeUninit[UInt64]()
        var total = MaybeUninit[UInt64]()
        var status = self._raw.base.context_memory_info.get()(
            context, OutParam[UInt64](to=free), OutParam[UInt64](to=total)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to get memory info: {err.message}"),
            )
        return (
            free.unsafe_assume_init(),
            total.unsafe_assume_init(),
        )

    # ===-------------------------------------------------------------------===#
    # Bundle lifecycle
    # ===-------------------------------------------------------------------===#

    def unload_bundle(
        self, context: ContextHandle, bundle: RuntimeBundleHandle
    ) raises HALError:
        var status = self._raw.base.bundle_unload.get()(context, bundle)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to unload bundle: {err.message}"),
            )

    # ===-------------------------------------------------------------------===#
    # Memory operations
    # ===-------------------------------------------------------------------===#

    def alloc_sync(
        self, context: ContextHandle, byte_size: UInt64
    ) raises HALError -> MemoryHandle:
        var mem = MaybeUninit[MemoryHandle]()
        var status = self._raw.base.memory_alloc_sync.get()(
            context, byte_size, OutParam[MemoryHandle](to=mem)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to alloc_sync: {err.message}"),
            )
        return mem.unsafe_assume_init()

    def free_sync(
        self,
        context: ContextHandle,
        mem: MemoryHandle,
    ) raises HALError:
        var status = self._raw.base.memory_free_sync.get()(context, mem)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to free_sync: {err.message}"),
            )

    def wrap_memory(
        self,
        context: ContextHandle,
        address: UInt64,
        byte_size: UInt64,
        owning: Bool,
    ) raises HALError -> MemoryHandle:
        var mem = MaybeUninit[MemoryHandle]()
        var status = self._raw.base.memory_wrap.get()(
            context, address, byte_size, owning, OutParam[MemoryHandle](to=mem)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to wrap memory: {err.message}"),
            )
        return mem.unsafe_assume_init()

    def unwrap_memory(
        self, context: ContextHandle, mem: MemoryHandle
    ) raises HALError -> UInt64:
        var address = MaybeUninit[UInt64]()
        var status = self._raw.base.memory_unwrap.get()(
            context, mem, OutParam[UInt64](to=address)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to unwrap memory: {err.message}"),
            )
        return address.unsafe_assume_init()

    def alloc_pinned(
        self, context: ContextHandle, byte_size: UInt64
    ) raises HALError -> MemoryHandle:
        var mem = MaybeUninit[MemoryHandle]()
        var status = self._raw.base.memory_alloc_pinned.get()(
            context, byte_size, OutParam[MemoryHandle](to=mem)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to alloc_pinned: {err.message}"),
            )
        return mem.unsafe_assume_init()

    def free_pinned(
        self,
        context: ContextHandle,
        mem: MemoryHandle,
    ) raises HALError:
        var status = self._raw.base.memory_free_pinned.get()(context, mem)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to free_pinned: {err.message}"),
            )

    def get_memory_property[
        name: StringLiteral, T: TrivialRegisterPassable
    ](self, mem: MemoryHandle) raises HALError -> T:
        """Queries a named property of a device memory allocation."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.memory_property.get()(
            mem,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get memory property '{name}': {err.message}"
                ),
            )
        return value.unsafe_assume_init()

    def get_queue_property[
        name: StringLiteral, T: TrivialRegisterPassable
    ](self, queue: QueueHandle) raises HALError -> T:
        """Queries a named property of a queue."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.queue_property.get()(
            queue,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get queue property '{name}': {err.message}"
                ),
            )
        return value.unsafe_assume_init()

    def get_optional_queue_property[
        name: StringLiteral, T: TrivialRegisterPassable
    ](self, queue: QueueHandle) raises HALError -> OptionalReg[T]:
        """Queries a queue property, returning None if the plugin does not
        expose it (`UNKNOWN_PROPERTY_NAME`) instead of raising. Any other
        failure still raises."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.queue_property.get()(
            queue,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status == STATUS_UNKNOWN_PROPERTY_NAME:
            return OptionalReg[T]()
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get queue property '{name}': {err.message}"
                ),
            )
        return OptionalReg[T](value.unsafe_assume_init())

    def get_device_property[
        name: StringLiteral, T: TrivialRegisterPassable
    ](self, device: DeviceHandle) raises HALError -> T:
        """Queries a named property of a device."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.device_property.get()(
            device,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get device property '{name}': {err.message}"
                ),
            )
        return value.unsafe_assume_init()

    def get_optional_device_property[
        name: StaticString, T: TrivialRegisterPassable
    ](self, device: DeviceHandle) raises HALError -> OptionalReg[T]:
        """Like `get_device_property`, but returns None when the plugin does
        not expose `name`."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.device_property.get()(
            device,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status == STATUS_UNKNOWN_PROPERTY_NAME:
            return OptionalReg[T]()
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get device property '{name}': {err.message}"
                ),
            )
        return OptionalReg[T](value.unsafe_assume_init())

    def get_device_property_string[
        origin: MutOrigin, //, name: StringLiteral
    ](self, device: DeviceHandle, buf: MutSpan[c_char, origin]) raises HALError:
        """Queries a string-valued device property into a caller-supplied
        buffer of at least 256 bytes."""
        debug_assert(len(buf) >= 256)
        var status = self._raw.base.device_property.get()(
            device,
            name.as_c_string_span(),
            buf.unsafe_ptr().unsafe_bitcast[NoneType](),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get device property '{name}': {err.message}"
                ),
            )

    # ===-------------------------------------------------------------------===#
    # Copy operations
    # ===-------------------------------------------------------------------===#

    def copy_to_device(
        self,
        queue: QueueHandle,
        dst: M_driver_memory_view,
        src: Pointer[mut=False, UInt8, _],
    ) raises HALError:
        var status = self._raw.base.queue_copy_to_device.get()(
            queue,
            ImmPointer(to=dst),
            src,
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to copy to device: {err.message}"),
            )

    def copy_from_device(
        self,
        queue: QueueHandle,
        dst: Pointer[mut=True, UInt8, _],
        src: M_driver_memory_view,
    ) raises HALError:
        var status = self._raw.base.queue_copy_from_device.get()(
            queue,
            dst,
            ImmPointer(to=src),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to copy from device: {err.message}"),
            )

    def copy_intra_device(
        self,
        queue: QueueHandle,
        dst: M_driver_memory_view,
        src: M_driver_memory_view,
    ) raises HALError:
        var status = self._raw.base.queue_copy_intra_device.get()(
            queue,
            ImmPointer(to=dst),
            ImmPointer(to=src),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to copy intra-device: {err.message}"),
            )

    def copy_inter_device(
        self,
        queue: QueueHandle,
        dst: M_driver_memory_view,
        src: M_driver_memory_view,
        src_context: ContextHandle,
    ) raises HALError:
        var status = self._raw.base.queue_copy_inter_device.get()(
            queue,
            ImmPointer(to=dst),
            ImmPointer(to=src),
            src_context,
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to copy inter-device: {err.message}"),
            )

    def copy_to_device_sync(
        self,
        context: ContextHandle,
        dst: M_driver_memory_view,
        src: Pointer[mut=False, UInt8, _],
    ) raises HALError:
        var status = self._raw.base.copy_to_device_sync.get()(
            context, ImmPointer(to=dst), src
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to copy to device (sync): {err.message}"
                ),
            )

    def copy_from_device_sync(
        self,
        context: ContextHandle,
        dst: Pointer[mut=True, UInt8, _],
        src: M_driver_memory_view,
    ) raises HALError:
        var status = self._raw.base.copy_from_device_sync.get()(
            context, dst, ImmPointer(to=src)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to copy from device (sync): {err.message}"
                ),
            )

    def copy_intra_device_sync(
        self,
        context: ContextHandle,
        dst: M_driver_memory_view,
        src: M_driver_memory_view,
    ) raises HALError:
        var status = self._raw.base.copy_intra_device_sync.get()(
            context, ImmPointer(to=dst), ImmPointer(to=src)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to copy intra-device (sync): {err.message}"
                ),
            )

    def copy_inter_device_sync(
        self,
        context: ContextHandle,
        dst: M_driver_memory_view,
        src: M_driver_memory_view,
        src_context: ContextHandle,
    ) raises HALError:
        var status = self._raw.base.copy_inter_device_sync.get()(
            context, ImmPointer(to=dst), ImmPointer(to=src), src_context
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to copy inter-device (sync): {err.message}"
                ),
            )

    def set_memory_sync(
        self,
        context: ContextHandle,
        dst: M_driver_memory_view,
        value: UInt8,
    ) raises HALError:
        var status = self._raw.base.set_memory_sync.get()(
            context, ImmPointer(to=dst), value
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to set memory (sync): {err.message}"),
            )

    def fill_sync(
        self,
        context: ContextHandle,
        dst: M_driver_memory_view,
        value: UInt64,
        value_size: UInt64,
    ) raises HALError:
        var status = self._raw.base.fill_sync.get()(
            context, ImmPointer(to=dst), value, value_size
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to fill memory (sync): {err.message}"),
            )

    def set_memory(
        self,
        queue: QueueHandle,
        dst: M_driver_memory_view,
        value: UInt8,
    ) raises HALError:
        var status = self._raw.base.queue_set_memory.get()(
            queue,
            ImmPointer(to=dst),
            value,
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to set memory: {err.message}"),
            )

    def fill(
        self,
        queue: QueueHandle,
        dst: M_driver_memory_view,
        value: UInt64,
        value_size: UInt64,
    ) raises HALError:
        var status = self._raw.base.queue_fill.get()(
            queue,
            ImmPointer(to=dst),
            value,
            value_size,
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to fill memory: {err.message}"),
            )

    def _host_func(self) raises HALError -> RawPluginHostFunc:
        if case .some(group) = self._raw.host_func:
            return group
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message=String(
                t"plugin {self._raw.name} does not export the host_func group"
            ),
        )

    def queue_launch_host_func[
        origin: MutOrigin
    ](
        self,
        queue: QueueHandle,
        func: def(OpaquePointer[origin]) thin -> None,
        user_data: OpaquePointer[origin],
    ) raises HALError:
        """Enqueues a host function callback on the queue (e.g.
        cuLaunchHostFunc)."""
        var status = self._host_func().queue_launch_host_func.get()(
            queue, func, user_data
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to enqueue host function: {err.message}"
                ),
            )

    def synchronize_queue(self, queue: QueueHandle) raises HALError:
        var status = self._raw.base.queue_synchronize.get()(queue)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to synchronize queue: {err.message}"),
            )

    # ===-------------------------------------------------------------------===#
    # Event operations
    # ===-------------------------------------------------------------------===#

    def create_event(
        self, context: ContextHandle, flags: UInt32
    ) raises HALError -> EventHandle:
        var event = MaybeUninit[EventHandle]()
        var status = self._raw.base.event_create.get()(
            context, flags, OutParam[EventHandle](to=event)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to create event: {err.message}"),
            )
        return event.unsafe_assume_init()

    def destroy_event(
        self, context: ContextHandle, event: EventHandle
    ) raises HALError:
        var status = self._raw.base.event_destroy.get()(context, event)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to destroy event: {err.message}"),
            )

    def synchronize_event(
        self, context: ContextHandle, event: EventHandle
    ) raises HALError:
        var status = self._raw.base.event_synchronize.get()(context, event)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to synchronize event: {err.message}"),
            )

    def is_event_ready(
        self, context: ContextHandle, event: EventHandle
    ) raises HALError -> Bool:
        var result = MaybeUninit[Bool]()
        var status = self._raw.base.is_event_ready.get()(
            context, event, OutParam[Bool](to=result)
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to query event readiness: {err.message}"
                ),
            )
        return result.unsafe_assume_init()

    def record_event(
        self, queue: QueueHandle, event: EventHandle
    ) raises HALError:
        var status = self._raw.base.queue_record_event.get()(queue, event)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to record event: {err.message}"),
            )

    def wait_for_events(
        self,
        queue: QueueHandle,
        handles: Pointer[mut=True, EventHandle, _],
        num_events: UInt32,
    ) raises HALError:
        var status = self._raw.base.queue_wait_for_events.get()(
            queue, handles, num_events
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to wait for events on queue: {err.message}"
                ),
            )

    # ===-------------------------------------------------------------------===#
    # Function execution
    # ===-------------------------------------------------------------------===#

    def load_function(
        self,
        context: ContextHandle,
        bundle: RuntimeBundleHandle,
        mut name: String,
    ) raises HALError -> FunctionHandle:
        var func = MaybeUninit[FunctionHandle]()
        var status = self._raw.base.function_load.get()(
            context,
            bundle,
            name.as_c_string_span(),
            UInt64(name.byte_length()),
            OutParam[FunctionHandle](to=func),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to load function '{name}': {err.message}"
                ),
            )
        return func.unsafe_assume_init()

    def set_function_attribute(
        self,
        context: ContextHandle,
        function: FunctionHandle,
        attribute: Int32,
        value: Int32,
    ) raises HALError:
        """Sets a backend function attribute (e.g. the dynamic shared-memory
        cap) on a loaded function."""
        var status = self._raw.base.function_set_attribute.get()(
            context, function, attribute, value
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to set function attribute: {err.message}"
                ),
            )

    def get_optional_function_property[
        name: StringLiteral, T: TrivialRegisterPassable
    ](
        self, context: ContextHandle, function: FunctionHandle
    ) raises HALError -> OptionalReg[T]:
        """Queries a property of a loaded function, returning None when the
        plugin does not expose it (`UNKNOWN_PROPERTY_NAME`). Any other failure
        raises."""
        var value = MaybeUninit[T]()
        var status = self._raw.base.function_property.get()(
            context,
            function,
            name.as_c_string_span(),
            OutParam[T](to=value).unsafe_bitcast[NoneType](),
        )
        if status == STATUS_UNKNOWN_PROPERTY_NAME:
            return OptionalReg[T]()
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get function property '{name}': {err.message}"
                ),
            )
        return OptionalReg[T](value.unsafe_assume_init())

    def unload_function(
        self,
        context: ContextHandle,
        func: FunctionHandle,
    ) raises HALError:
        var status = self._raw.base.function_unload.get()(context, func)
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to unload function: {err.message}"),
            )

    def execute_function[
        attributes_origin: ImmOrigin
    ](
        self,
        queue: QueueHandle,
        func: FunctionHandle,
        gpu_config: M_driver_queue_execute_config_gpu[attributes_origin],
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        var config = M_driver_queue_execute_config(
            mode=M_driver_queue_execute_mode.GPU,
            config=UnsafeUnion[
                M_driver_queue_execute_config_gpu[attributes_origin]
            ](gpu_config),
        )
        var status = self._raw.base.queue_execute.get()(
            queue,
            func,
            Pointer(to=config),
            args.addrs,
            args.sizes,
            args.num_args,
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to execute function: {err.message}"),
            )

    def api_name(self) raises HALError -> String:
        """Retrieves the plugin-reported API name (e.g. "CUDA", "Metal")."""
        var value = MaybeUninit[OpaquePointer[ImmUnsafeUntrackedOrigin]]()
        var status = self._raw.base.property.get()(
            self._driver_handle,
            "api".as_c_string_span(),
            OutParam[OpaquePointer[ImmUnsafeUntrackedOrigin]](to=value),
        )
        if status != STATUS_SUCCESS:
            var err = self.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to get driver 'api' property: {err.message}"
                ),
            )
        return String(
            CStringSpan(
                unsafe_from_ptr=value.unsafe_assume_init().unsafe_bitcast[
                    c_char
                ]()
            )
        )

    # ===-------------------------------------------------------------------===#
    # Status
    # ===-------------------------------------------------------------------===#

    def get_status_message(self, status: Int64) raises HALError -> HALError:
        """Retrieves the human-readable message associated with a status
        code."""
        return self._raw.status_message(self._driver_handle, status)
