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
"""HAL Context — per-device context for memory and queue operations."""

from . import Device, Queue
from .device import _DeviceCore
from .plugin import (
    RawDriver,
    OutParam,
    ContextHandle,
    FunctionHandle,
    RuntimeBundleHandle,
    M_driver_static_bundle,
    M_driver_slice,
    M_driver_bundle_compilation_options,
    M_driver_dlpack_device,
)
from max._plugin import MaxPluginForTarget

from .buffer import Buffer, BufferView, _BufferCore
from .stream import Stream

from .status import STATUS_SUCCESS, HALError

from std.atomic import Atomic
from std.collections import Dict, Set
from std.collections.optional import OptionalReg
from std.memory import (
    ImmPointer,
    ArcPointer,
    Layout,
    ThinAllocation,
    Pointer,
    MaybeUninit,
    alloc,
    dealloc,
)
from std.utils.lock import SpinWaiter

from std.compile import CompiledFunctionInfo, compile_info

from std.sys.info import CompilationTarget
from std.os import abort
from max.gpu.host._dump import _any_dump_requested, _dump_forms, _KernelDumps
from std.reflection import get_linkage_name


#
def _bundle_file_type[target: CompilationTarget]() -> StaticString:
    """Returns the file_type string each HAL plugin expects for bundle_load."""
    comptime _Target = CompilationTarget[_mlir_value=target._mlir_value]
    if _Target._is_triple_arch["amdgpu"]():
        return "hsaco"
    if target.is_triple["nvptx64-nvidia-cuda"]():
        return "cubin"
    return "object"


def _comptime_assert_known_static_target[target: CompilationTarget]():
    comptime assert not target._eq_triple_and_arch[
        CompilationTarget._unknown()
    ](), "this needs a static target, and this one is unknown"


@fieldwise_init
struct _CachedFunction(Movable):
    """One cached loaded function: the handle and the bundle that defines it.
    The bundle must outlive the handle, so the entry keeps both and both are
    released together at context teardown."""

    var handle: FunctionHandle
    var bundle: RuntimeBundle


@fieldwise_init
struct _FunctionAlias(Equatable, Hashable, TrivialRegisterPassable):
    """Names a loaded function by where its static code and linkage name live,
    so a launch finds it without building or hashing a string."""

    var asm_addr: Int
    var asm_len: Int
    var name_addr: Int
    var name_len: Int


def _code_digest[origin: ImmOrigin](code: StringSpan[origin=origin]) -> UInt64:
    """Hashes `code`'s bytes, identifying a code image by content."""
    return hash_bytes(code.as_bytes())


comptime MEMORY_UNKNOWN = UInt64.max
"""The free byte count `Context.get_memory_info` reports when the device can't
measure its free memory; mirrors `M_DRIVER_MEMORY_UNKNOWN`."""


@fieldwise_init
struct _ContextCore(Movable):
    """The state of a `Context` that does not depend on a static
    `CompilationTarget`."""

    var _handle: ContextHandle
    var _device: ArcPointer[_DeviceCore]
    var _raw: ArcPointer[RawDriver]

    # Loaded functions keyed by code content, so byte-identical code dedupes
    # across the separate buffers it arrives in (one per MEF kernel archive).
    # Entries own their handle and bundle, released at context teardown.
    var _function_cache: Dict[String, _CachedFunction]
    # Address-keyed aliases to `_function_cache` handles, keeping the per-launch
    # path off the content hash and off building a key. Sound only because the
    # code and name are static and a cached handle stays loaded until teardown,
    # so an address cannot come to name another function.
    var _function_alias: Dict[_FunctionAlias, FunctionHandle]
    # The dump keys `_dump_once` has seen, so each kernel dumps once per
    # context rather than on every launch.
    var _dump_keys: Set[String]
    var _function_cache_lock: Pointer[Int64, MutUnsafeUntrackedOrigin]

    def __deinit__(deinit self):
        while len(self._function_cache) > 0:
            try:
                var entry = self._function_cache.popitem()
                try:
                    self._raw[].unload_function(
                        self._handle, entry.value.handle
                    )
                except e:
                    print("warning: unload_function failed:", e)
                _ = entry^
            except e:
                break
        dealloc(
            ThinAllocation(
                unsafe_owned_ptr=self._function_cache_lock
            ).unsafe_with_layout({length = 1})
        )
        try:
            self._raw[].destroy_context(self._handle)
        except e:
            print("warning: destroy_context failed:", e)


@fieldwise_init
struct Context[target: CompilationTarget](
    Deinitable, ImplicitlyCopyable, RegisterPassable
):
    """A context loaded on a specific device.

    Represents a runtime handle to an initialized
    and usable device.

    This type is potentially expensive to construct,
    so information gathering for device selection
    should ideally be done on Device before creating
    a Context.

    Parameters:
        target: The compilation target this context is set up for.
    """

    # ===-------------------------------------------------------------------===#
    # Comptime members
    # ===-------------------------------------------------------------------===#

    comptime MaxPlugin = MaxPluginForTarget[Self.target]

    comptime HALExtensions = Self.MaxPlugin.extensions

    comptime Unknown = Context[CompilationTarget._unknown()]
    """`Context` type whose static target is erased."""

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _core: ArcPointer[_ContextCore]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(
        out self: Self,
        ref device: Device[Self.target],
    ) raises HALError:
        ref raw = device._core[]._raw[]

        var context_handle_uninit = MaybeUninit[ContextHandle]()
        var status = raw._raw.base.context_create.get()(
            device._core[]._handle,
            OutParam[ContextHandle](to=context_handle_uninit),
        )

        if status != STATUS_SUCCESS:
            var err = raw.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to create context from device: {err.message}"
                ),
            )

        var function_cache_lock = alloc(Layout[Int64](length=1)).unsafe_leak()
        function_cache_lock[] = 0
        self._core = ArcPointer(
            _ContextCore(
                _handle=context_handle_uninit.unsafe_assume_init(),
                _device=device._core,
                _raw=device._core[]._raw,
                # `{}` would use the dict-literal constructor, which brings in
                # the insert and resize code for every module that makes a
                # context.
                _function_cache=Dict[String, _CachedFunction](),
                _function_alias=Dict[_FunctionAlias, FunctionHandle](),
                _dump_keys=Set[String](),
                _function_cache_lock=function_cache_lock,
            )
        )

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    # TODO(DRIV-820): Remove once callers drop the `[]` they used when they
    # held an `ArcPointer[Context]`.
    def __getitem__(ref self) -> ref[self] Self:
        """Returns this context.

        Returns:
            A reference to `self`.
        """
        return self

    def into_unknown_target(deinit self) -> Self.Unknown:
        """Consumes this context and returns it with its static target erased.

        The erased context shares this context's state, and has an empty
        extension set. Copy the context first to keep using the original.

        Returns:
            This context, with an unknown target.
        """
        try:
            ref raw = self._core[]._raw[]
            _ = raw._unsafe_mut_extension_cache().get_or_build[
                Self.Unknown.HALExtensions
            ](raw._raw._lib, raw._raw.so_path)
            return Self.Unknown(self._core^)
        except e:
            abort(t"Context.into_unknown_target: {e}")

    def device(self) -> Device[Self.target]:
        """Returns the device this context was created on.

        Returns:
            The device.
        """
        try:
            return Device[Self.target](unchecked_from_core=self._core[]._device)
        except e:
            abort(t"Context.device: {e}")

    def extensions[
        origin: ImmOrigin, //
    ](ref[origin] self) -> ref[origin] Self.HALExtensions:
        """Returns a ref to the HAL extension carrier object of the driver
        this context belongs to.

        Returns:
            An immutable ref to the extension carrier.
        """
        comptime assert not Self.target._eq_triple_and_arch[
            CompilationTarget._unknown()
        ](), (
            "extensions() needs a static target, and this one is unknown;"
            " recover the target first"
        )

        return (
            self._core[]
            ._raw[]
            ._unsafe_mut_extension_cache()
            .get[Self.HALExtensions]()
        )

    def handle[
        origin: Origin, //
    ](ref[origin] self) -> Pointer[ContextHandle.T, origin]:
        """Returns the raw context handle, tying its origin back to `self`.

        Accessing `self._core[]._handle` directly hands out a `ContextHandle`
        whose origin is `MutUnsafeUntrackedOrigin`, so it keeps nothing alive.

        Parameters:
            origin: The origin of the borrow of `self`, inferred at the call
                site.

        Returns:
            The context handle carrying `self`'s origin.
        """
        return (
            self._core[]
            ._handle.unsafe_mut_cast[origin.mut]()
            .unsafe_origin_cast[origin]()
        )

    # ===-------------------------------------------------------------------===#
    # Queries
    # ===-------------------------------------------------------------------===#

    def driver_name(self) raises HALError -> String:
        """Returns the API name reported by the plugin backing this context.

        This is the plugin's own identity (e.g. "CUDA", "Metal", "HIP"),
        not the loader label from the plugin spec, so it is stable however
        the plugin was loaded.
        """
        return self._core[]._raw[].api_name()

    def device_id(self) -> Int64:
        """Returns the id of the device this context is bound to."""
        return self._core[]._device[].id

    def raw_driver(self) -> ArcPointer[RawDriver]:
        """Returns the raw driver backing this context, for extension calls."""
        return self._core[]._raw

    def get_dlpack_device(
        self, pinned: Bool
    ) raises HALError -> M_driver_dlpack_device:
        """Returns the DLPack `(device_type, device_id)` for this context."""
        return self.device().get_dlpack_device(pinned)

    # ===-------------------------------------------------------------------===#
    # Synchronous copies
    # ===-------------------------------------------------------------------===#

    def copy_to_device(
        self,
        dst: BufferView,
        src: Pointer[mut=False, UInt8, _],
    ) raises HALError:
        """Copies `dst.byte_size` bytes from host memory into `dst`, blocking
        until complete."""
        # As in `Queue.copy_to_device`.
        if dst.byte_size() == 0:
            return
        self._core[]._raw[].copy_to_device_sync(
            self._core[]._handle, dst._view, src
        )

    def copy_from_device(
        self,
        dst: Pointer[mut=True, UInt8, _],
        src: BufferView,
    ) raises HALError:
        """Copies `src.byte_size` bytes from `src` into host memory, blocking
        until complete."""
        if src.byte_size() == 0:
            return
        self._core[]._raw[].copy_from_device_sync(
            self._core[]._handle, dst, src._view
        )

    def copy_intra_device(
        self,
        dst: BufferView,
        src: BufferView,
    ) raises HALError:
        """Copies `dst.byte_size` bytes from `src` into `dst`, blocking until
        complete."""
        debug_assert(
            src.byte_size() >= dst.byte_size(),
            "copy_intra_device source view smaller than destination",
        )
        if dst.byte_size() == 0:
            return
        self._core[]._raw[].copy_intra_device_sync(
            self._core[]._handle, dst._view, src._view
        )

    def set_memory(self, dst: BufferView, value: UInt8) raises HALError:
        """Sets every byte of `dst` to `value`, blocking until complete."""
        if dst.byte_size() == 0:
            return
        self._core[]._raw[].set_memory_sync(
            self._core[]._handle, dst._view, value
        )

    def fill(
        self, dst: BufferView, value: UInt64, value_size: UInt64
    ) raises HALError:
        """Fills `dst` with a repeated `value_size`-byte `value`, blocking until
        complete. `value_size` must be one of 1, 2, 4, or 8."""
        if dst.byte_size() == 0:
            return
        self._core[]._raw[].fill_sync(
            self._core[]._handle, dst._view, value, value_size
        )

    @inline(.always)
    def _compile_inner[
        fn_type: TrivialRegisterPassable,
        func: fn_type,
        *,
        compile_options: StaticString = (Self.target.default_compile_options()),
        link_options: StaticString = "",
    ](self) -> CompiledFunctionInfo[fn_type, func, Self.target,]:
        return compile_info[
            func,
            emission_kind=.object,
            target=Self.target,
            compile_options=compile_options,
            link_options=link_options,
        ]()

    @inline(.always)
    def compile[
        fn_type: TrivialRegisterPassable,
        func: fn_type,
    ](self) raises HALError -> Tuple[
        RuntimeBundle,
        CompiledFunctionInfo[
            fn_type,
            func,
            Self.target,
        ],
    ]:
        var compiled_info = self._compile_inner[fn_type, func]()
        var bundle = self.load_bundle(compiled_info.asm)
        return (bundle^, compiled_info)

    def load_bundle[
        asm_origin: ImmOrigin
    ](
        self, asm: StringSpan[origin=asm_origin]
    ) raises HALError -> RuntimeBundle:
        """Loads a runtime bundle from pre-compiled binary bytes."""
        # Each plugin expects a specific file_type string. PTX text is
        # accepted by `cuModuleLoadDataEx` even when file_type="cubin".
        comptime file_type = _bundle_file_type[Self.target]()

        var static_bundle = M_driver_static_bundle(
            mapped_data=M_driver_slice(
                data=Pointer(to=asm.unsafe_ptr()[]),
                size=UInt64(asm.byte_length()),
            ),
            file_type=Pointer(
                to=file_type.unsafe_ptr().unsafe_bitcast[Int8]()[]
            ),
            file_type_len=UInt64(file_type.byte_length()),
        )

        var opts = M_driver_bundle_compilation_options(
            debug_level=rebind[ImmPointer[Int8, ImmUnsafeUntrackedOrigin]](
                "".ptr()
            ),
            debug_level_len=UInt64(0),
            optimization_level=Int32(-1),
        )

        ref raw = self._core[]._raw[]
        var runtime_bundle = MaybeUninit[RuntimeBundleHandle]()
        var status = raw._raw.base.bundle_load.get()(
            self._core[]._handle,
            Pointer(to=static_bundle),
            Pointer(to=opts),
            OutParam[RuntimeBundleHandle](to=runtime_bundle),
        )
        if status != STATUS_SUCCESS:
            var err = raw.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to load bundle: {err.message}"),
            )

        return RuntimeBundle(
            _handle=runtime_bundle.unsafe_assume_init(),
            _context_handle=self._core[]._handle,
            _raw=self._core[]._raw,
        )

    # ===-------------------------------------------------------------------===#
    # Queue operations
    # ===-------------------------------------------------------------------===#

    def create_queue(
        self,
    ) raises HALError -> Queue[Self.target]:
        return Queue[Self.target](self)

    # ===-------------------------------------------------------------------===#
    # Stream operations
    # ===-------------------------------------------------------------------===#

    def create_stream(
        self,
        *,
        priority_hint: Int32 = 0,
    ) raises HALError -> Stream[Self.target]:
        """Creates a stream on this context's device.

        A plugin without the optional `queue_priority` group ignores the
        hint and creates a default queue, as `DriverCAPI.h` documents for
        the C API. `stream_priority_range()` reports `(0, 0)` for such a
        plugin, so callers can tell whether a priority takes effect.

        Args:
            priority_hint: Requested stream priority (0 for default).

        Returns:
            The new stream.

        Raises:
            If the plugin fails to create the queue.
        """
        return Stream[Self.target](self, priority_hint=priority_hint)

    def stream_priority_range(self) raises HALError -> Tuple[Int32, Int32]:
        """Returns the stream priority range of this context's device.

        Returns:
            `(least, greatest)` priorities, or `(0, 0)` when the plugin has
            no `queue_priority` group.

        Raises:
            If the plugin fails to report the range.
        """
        return (
            self._core[]
            ._raw[]
            .context_queue_priority_range(self._core[]._handle)
        )

    # ===-------------------------------------------------------------------===#
    # Memory operations
    # ===-------------------------------------------------------------------===#

    def alloc_sync(
        self, byte_size: UInt64
    ) raises HALError -> Buffer[Self.target]:
        return Buffer[Self.target](
            _core=_BufferCore(
                _handle=self._core[]
                ._raw[]
                .alloc_sync(self._core[]._handle, byte_size),
                byte_size=byte_size,
                is_host_pinned=False,
            ),
            _context=self,
        )

    def free_sync(self, var mem: Buffer[Self.target]) raises HALError:
        self._core[]._raw[].free_sync(self._core[]._handle, mem._core._handle)

    def alloc_host_pinned(
        self, byte_size: UInt64
    ) raises HALError -> Buffer[Self.target]:
        return Buffer[Self.target](
            _core=_BufferCore(
                _handle=self._core[]
                ._raw[]
                .alloc_pinned(self._core[]._handle, byte_size),
                byte_size=byte_size,
                is_host_pinned=True,
            ),
            _context=self,
        )

    def free_host_pinned(self, var mem: Buffer[Self.target]) raises HALError:
        self._core[]._raw[].free_pinned(self._core[]._handle, mem._core._handle)

    def wrap_memory(
        self, address: UInt64, byte_size: UInt64, owning: Bool = False
    ) raises HALError -> Buffer[Self.target]:
        """Wraps an existing device memory region in a Buffer.

        With `owning=False` (the default) the region is externally owned:
        the plugin never frees it, freeing the buffer releases only the
        plugin's bookkeeping, and the caller must keep the underlying
        allocation alive for the buffer's lifetime. With `owning=True`
        the buffer frees the region through the plugin's normal path,
        which is only valid for an address that came from this plugin's
        own allocator (e.g. one released with `unwrap_memory`).
        """
        return Buffer[Self.target](
            _core=_BufferCore(
                _handle=self._core[]
                ._raw[]
                .wrap_memory(self._core[]._handle, address, byte_size, owning),
                byte_size=byte_size,
                is_host_pinned=False,
            ),
            _context=self,
        )

    def unwrap_memory(self, mem: Buffer[Self.target]) raises HALError -> UInt64:
        """Releases ownership of the region under `mem`, returning its address.

        After this call the buffer is non-owning — freeing it releases
        only the plugin's bookkeeping — and the caller is responsible for
        the region at the returned address.
        """
        return (
            self._core[]
            ._raw[]
            .unwrap_memory(self._core[]._handle, mem._core._handle)
        )

    def memory_get_address(
        self, mem: Buffer[Self.target]
    ) raises HALError -> UInt64:
        """Gets the GPU address of a device memory allocation."""
        return (
            self._core[]
            ._raw[]
            .get_memory_property["address", UInt64](mem._core._handle)
        )

    def memory_get_host_address[
        mut: Bool, //, origin: Origin[mut=mut]
    ](self, mem: Buffer[Self.target]) raises HALError -> Pointer[UInt8, origin]:
        """Gets a host-dereferenceable pointer to a host-accessible allocation.

        Host-accessible memory is any allocation on a host (CPU) device and
        pinned GPU allocations (`alloc_host_pinned`); on unified-memory GPUs
        every allocation qualifies. The plugin is the authority on residency:
        """
        return Pointer[UInt8, origin](
            unsafe_from_address=Int(
                self._core[]
                ._raw[]
                .get_memory_property["host_address", UInt64](mem._core._handle)
            )
        )

    # ===-------------------------------------------------------------------===#
    # Current-context state
    # ===-------------------------------------------------------------------===#

    def set_current(self) raises HALError:
        """Sets this context as the calling thread's current context."""
        self._core[]._raw[].set_context_current(self._core[]._handle)

    def get_current_driver_context(self) raises HALError -> Int:
        """Returns the calling thread's active driver-level context as an
        opaque handle."""
        return (
            self._core[]._raw[].get_current_driver_context(self._core[]._handle)
        )

    def set_current_driver_context(self, driver_context: Int) raises HALError:
        """Installs a handle previously obtained from
        `get_current_driver_context` as the calling thread's current context.
        """
        self._core[]._raw[].set_current_driver_context(
            self._core[]._handle, driver_context
        )

    def get_memory_info(self) raises HALError -> Tuple[UInt64, UInt64]:
        """Returns the free and total device memory, in bytes. Free is
        `MEMORY_UNKNOWN` when the device can't measure it."""
        return self._core[]._raw[].get_context_memory_info(self._core[]._handle)

    # ===-------------------------------------------------------------------===#
    # Function execution
    # ===-------------------------------------------------------------------===#

    def load_function(
        self, bundle: RuntimeBundle, var name: String
    ) raises HALError -> FunctionHandle:
        return (
            self._core[]
            ._raw[]
            .load_function(self._core[]._handle, bundle._handle, name)
        )

    def set_function_attribute(
        self, func: FunctionHandle, attribute: Int32, value: Int32
    ) raises HALError:
        """Sets a backend function attribute (e.g. the dynamic shared-memory
        cap) on a loaded function."""
        self._core[]._raw[].set_function_attribute(
            self._core[]._handle, func, attribute, value
        )

    def _function_cache_lock_acquire(self):
        var expected = Int64(0)
        var waiter = SpinWaiter()
        while not Atomic.compare_exchange(
            self._core[]._function_cache_lock, expected, 1
        ):
            waiter.wait()
            expected = 0

    def _function_cache_lock_release(self):
        Atomic.store(self._core[]._function_cache_lock, 0)

    @staticmethod
    def _function_cache_key(
        discriminator: UInt64,
        byte_length: Int,
        name: String,
    ) -> String:
        """Builds a cache key from a code discriminator -- a content hash for
        `_function_cache`, the buffer address for `_function_alias` -- plus the
        code length and the linkage name. The length pairs with the hash so a
        64-bit collision alone cannot alias two different code images."""
        return String(t"{discriminator}:{byte_length}:{name}")

    def _function_cache_find(self, key: String) -> OptionalReg[FunctionHandle]:
        """Content-key lookup; acquires and releases the cache lock.

        The key fully identifies the loaded function (see
        `get_or_load_function`), so this is a plain 1:1 lookup."""
        self._function_cache_lock_acquire()
        var result = OptionalReg[FunctionHandle]()
        try:
            result = self._core[]._function_cache._find_ref(key).handle
        except e:
            pass
        self._function_cache_lock_release()
        return result

    def _function_alias_find(
        self, alias: _FunctionAlias
    ) -> OptionalReg[FunctionHandle]:
        """Hot-path lookup; acquires and releases the cache lock."""
        self._function_cache_lock_acquire()
        var result = OptionalReg[FunctionHandle]()
        try:
            result = self._core[]._function_alias._find_ref(alias)
        except e:
            pass
        self._function_cache_lock_release()
        return result

    def _function_alias_insert(
        self, alias: _FunctionAlias, func: FunctionHandle
    ):
        """Points `alias` at a `_function_cache` entry's handle so later
        launches from the same buffer skip hashing the code."""
        self._function_cache_lock_acquire()
        self._core[]._function_alias[alias] = func
        self._function_cache_lock_release()

    def _function_cache_insert(
        self,
        var key: String,
        var entry: _CachedFunction,
    ) -> OptionalReg[FunctionHandle]:
        """Inserts `entry` under `key`, re-checking for a load race; acquires
        and releases the cache lock.

        If another thread cached `key` while the caller was loading, discards
        the duplicate, unloading its function BEFORE its `entry` (and so
        the bundle that defines the function) is destroyed, and returns the
        cached entry's handle. Otherwise inserts `entry` and returns None."""
        self._function_cache_lock_acquire()
        var raced = OptionalReg[FunctionHandle]()
        try:
            raced = self._core[]._function_cache._find_ref(key).handle
        except e:
            pass
        if raced:
            self._function_cache_lock_release()
            # The duplicate's function must be unloaded before `entry` --
            # and with it the `RuntimeBundle` defining that function -- is
            # destroyed; destroying the bundle first invalidates the
            # handle.
            try:
                self.unload_function(entry.handle)
            except e:
                print("warning: unload_function failed:", e)
            _ = entry^
            return raced
        self._core[]._function_cache[key^] = entry^
        self._function_cache_lock_release()
        return None

    def _get_or_load_function_keyed[
        asm_origin: ImmOrigin
    ](
        self,
        asm: StringSpan[origin=asm_origin],
        name: String,
        content_key: String,
    ) raises HALError -> FunctionHandle:
        """Returns the cached function for `content_key`, loading `asm` on first
        use."""
        var found = self._function_cache_find(content_key)
        if case .some(found) = found:
            return found

        # Load outside the lock so concurrent first-launches don't serialize.
        var bundle = self.load_bundle(asm)
        var func = self.load_function(bundle, name.copy())

        var raced = self._function_cache_insert(
            content_key.copy(),
            _CachedFunction(func, bundle^),
        )
        if case .some(raced) = raced:
            # Another thread cached this function while we were loading;
            # the insert discarded our duplicate load. Use the cached one.
            return raced
        return func

    def get_or_load_function(
        self,
        asm: StaticString,
        name: StaticString,
    ) raises HALError -> FunctionHandle:
        """Returns the loaded function for `name`, loading `asm` on first use.

        The per-launch entry point: looks `asm` and `name` up by address and
        only hashes the code image on a miss. Both must be `StaticString` for
        that alias to be sound. Callers holding code or a name with a narrower
        lifetime want `get_or_load_function_dynamic`.
        """
        var alias = _FunctionAlias(
            asm_addr=Int(asm.unsafe_ptr()),
            asm_len=asm.byte_length(),
            name_addr=Int(name.unsafe_ptr()),
            name_len=name.byte_length(),
        )
        var found = self._function_alias_find(alias)
        if case .some(found) = found:
            return found

        var owned_name = String(name)
        var content_key = Self._function_cache_key(
            _code_digest(asm), asm.byte_length(), owned_name
        )
        var func = self._get_or_load_function_keyed(
            asm, owned_name, content_key
        )
        self._function_alias_insert(alias, func)
        return func

    def get_or_load_function_dynamic[
        asm_origin: ImmOrigin
    ](
        self,
        asm: StringSpan[origin=asm_origin],
        name: String,
    ) raises HALError -> FunctionHandle:
        """Returns the loaded function for `name`, loading `asm` on first use.

        Keyed purely on code content, so `asm` may have any lifetime; it records
        no address alias and therefore hashes the code image on every call.
        """
        var content_key = Self._function_cache_key(
            _code_digest(asm), asm.byte_length(), name
        )
        return self._get_or_load_function_keyed(asm, name, content_key)

    def compile_function_inline[
        func: Some[TrivialRegisterPassable]
    ](self) raises HALError -> FunctionHandle:
        """Returns the loaded function that is passed as parameter, loading the
        corresponding asm on first use.
        """
        var info = self._compile_inner[type_of(func), func]()
        return self.get_or_load_function(info.asm, info.function_name)

    @inline(.always)
    def _dump_once[
        func: Some[TrivialRegisterPassable],
        *,
        compile_options: StaticString,
        link_options: StaticString,
        dumps: _KernelDumps,
    ](self) raises:
        """Dumps the forms of `func` that `dumps` and the `DUMP_GPU_*` defines
        request, the first time this context is asked to.

        Every launch of a kernel asks again, and would write the same output.
        A request for other dumps of the same kernel is a separate first time,
        and a dump that raises is tried again by the next launch.

        Parameters:
            func: The kernel to dump.
            compile_options: The compile options `func` is compiled with.
            link_options: The link options `func` is compiled with.
            dumps: Where to dump each form, and whether to print the `ptxas -v`
                output.

        Raises:
            If a dump file can't be written, or a CUDA toolkit tool fails.
        """
        comptime dump = _dump_forms[
            func,
            target=Self.target,
            compile_options=compile_options,
            link_options=link_options,
            dumps=dumps,
        ]
        comptime if _any_dump_requested[Self.target, dumps]():
            # The symbol of `dump` names both the kernel and the dumps it asks
            # for.
            comptime key = get_linkage_name[dump]()
            self._function_cache_lock_acquire()
            var first = key not in self._core[]._dump_keys
            if first:
                self._core[]._dump_keys.add(String(key))
            self._function_cache_lock_release()
            if first:
                try:
                    dump()
                except e:
                    # A failed dump wrote nothing, so a later launch tries again.
                    self._function_cache_lock_acquire()
                    self._core[]._dump_keys.discard(String(key))
                    self._function_cache_lock_release()
                    raise e^

    def unload_function(self, func: FunctionHandle) raises HALError:
        self._core[]._raw[].unload_function(self._core[]._handle, func)

    def function_native_handle(
        self, func: FunctionHandle
    ) raises HALError -> OptionalReg[UInt64]:
        """Returns the driver-level module handle `func` was loaded from (for
        example a `CUmodule`), or None when the plugin exposes none."""
        return (
            self._core[]
            ._raw[]
            .get_optional_function_property["native_handle", UInt64](
                self._core[]._handle, func
            )
        )


@fieldwise_init
struct RuntimeBundle(Movable):
    var _handle: RuntimeBundleHandle
    var _context_handle: ContextHandle
    var _raw: ArcPointer[RawDriver]

    def __deinit__(deinit self):
        try:
            self._raw[].unload_bundle(self._context_handle, self._handle)
        except e:
            print("warning: unload_bundle failed:", e)
