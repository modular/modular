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
from std.builtin.rebind import downcast
from std.collections import OptionalReg
from std.collections.string.string_span import get_static_string
from std.reflection import SourceLocation, reflect

from std.ffi import (
    __fn_type_is_cabi,
    OwnedDLHandle,
    RTLD,
    CStringSpan,
    UnsafeUnion,
    c_uchar,
    c_char,
    c_uint,
    c_int,
)

from std.memory import (
    alloc,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    OpaquePointer,
    Pointer,
    MaybeUninit,
)

from max.gpu.host import Dim, LaunchAttribute
from max.gpu.host._driver_common import _check_dim_in_range

from ..status import (
    STATUS_SUCCESS,
    STATUS_BAD_DRIVER,
    STATUS_INCOMPATIBLE,
    STATUS_INCOMPATIBLE_VERSION,
    STATUS_UNKNOWN_ERROR,
    STATUS_UNKNOWN_PROPERTY_NAME,
    STATUS_UNKNOWN_SYMBOL,
    HALError,
)

from .base import (
    RawPluginBase,
    RawPluginCurrentContext,
    RawPluginHostFunc,
    RawPluginQueuePriority,
)

# ===-----------------------------------------------------------------------===#
# Shared plugin structs across FFI
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct M_driver_slice[origin: ImmOrigin](TrivialRegisterPassable):
    var data: ImmPointer[UInt8, Self.origin]
    var size: UInt64


@fieldwise_init
struct M_driver_static_bundle[origin: ImmOrigin](TrivialRegisterPassable):
    var mapped_data: M_driver_slice[Self.origin]
    var file_type: ImmPointer[Int8, ImmStaticOrigin]
    var file_type_len: UInt64


@fieldwise_init
struct M_driver_dim(TrivialRegisterPassable):
    var x: UInt32
    var y: UInt32
    var z: UInt32

    def __init__(out self, *, unchecked: Dim):
        """Creates the extents of a `Dim`, without checking their range.

        Each extent is truncated to 32 bits, as `UInt32(Int)` does, so a
        caller checks the `Dim` first.

        Args:
            unchecked: The dimensions to convert.
        """
        self.x = UInt32(unchecked.x())
        self.y = UInt32(unchecked.y())
        self.z = UInt32(unchecked.z())

    @staticmethod
    def checked[
        func_name: StringLiteral, dim_name: StringLiteral
    ](dim: Dim, *, location: SourceLocation) raises -> Self:
        """Creates the extents of a `Dim`, after checking their range.

        Parameters:
            func_name: The name of the calling API, for the error message.
            dim_name: The name of the argument, for the error message.

        Args:
            dim: The dimensions to convert.
            location: The source location of the call, for the error message.

        Returns:
            The extents of `dim`.

        Raises:
            If an extent is outside `[1, Int32.max]`.
        """
        _check_dim_in_range[func_name, dim_name](dim, location=location)
        return Self(unchecked=dim)


@fieldwise_init
struct M_driver_dlpack_device(TrivialRegisterPassable):
    var device_type: Int32
    var device_id: Int32


@fieldwise_init
struct M_driver_queue_execute_config_gpu[attr_origin: ImmOrigin](
    TrivialRegisterPassable
):
    var grid: M_driver_dim
    var block: M_driver_dim
    var shared_mem_bytes: UInt32
    var attributes: OptionalReg[Pointer[LaunchAttribute, Self.attr_origin]]
    var num_attributes: UInt32

    def __init__(
        out self,
        *,
        grid: M_driver_dim,
        block: M_driver_dim,
        shared_mem_bytes: UInt32 = 0,
        attributes: Optional[
            ImmSpan[LaunchAttribute, Self.attr_origin]
        ] = Optional[ImmSpan[LaunchAttribute, ImmUnsafeUntrackedOrigin]](),
    ):
        """Creates a config from grid and block extents and a span of attributes.

        Args:
            grid: The grid extents.
            block: The block extents.
            shared_mem_bytes: The dynamic shared memory size, in bytes.
            attributes: The launch attributes, which the config only borrows.
        """
        self.grid = grid
        self.block = block
        self.shared_mem_bytes = shared_mem_bytes
        self.attributes = None
        self.num_attributes = 0
        if case .some(span) = attributes:
            self.attributes = span.unsafe_ptr()
            self.num_attributes = UInt32(len(span))

    def __init__(
        out self,
        *,
        grid: Tuple[UInt32, UInt32, UInt32],
        block: Tuple[UInt32, UInt32, UInt32],
        shared_mem_bytes: UInt32 = 0,
        attributes: Optional[
            ImmSpan[LaunchAttribute, Self.attr_origin]
        ] = Optional[ImmSpan[LaunchAttribute, ImmUnsafeUntrackedOrigin]](),
    ):
        """Creates a config from grid and block extents and a span of attributes.

        Args:
            grid: The grid extents.
            block: The block extents.
            shared_mem_bytes: The dynamic shared memory size, in bytes.
            attributes: The launch attributes, which the config only borrows.
        """
        self = Self(
            grid=M_driver_dim(x=grid[0], y=grid[1], z=grid[2]),
            block=M_driver_dim(x=block[0], y=block[1], z=block[2]),
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes,
        )

    def __init__(
        *,
        grid: M_driver_dim,
        block: M_driver_dim,
        shared_mem_bytes: UInt32 = 0,
        mut attributes_list: List[LaunchAttribute],
        cluster_dim: Optional[Dim] = None,
        out self: M_driver_queue_execute_config_gpu[
            ImmOrigin(origin_of(attributes_list))
        ],
    ):
        """Creates a config from grid and block extents and a list of attributes.

        A cluster dimension becomes one more launch attribute, which this
        appends to `attributes_list`.

        Args:
            grid: The grid extents.
            block: The block extents.
            shared_mem_bytes: The dynamic shared memory size, in bytes.
            attributes_list: The launch attributes, which the config only
                borrows, so the list must outlive the config.
            cluster_dim: The cluster dimension, if the launch has one.
        """
        if case .some(cluster_dim) = cluster_dim:
            attributes_list.append(
                LaunchAttribute.from_cluster_dim(cluster_dim)
            )
        self.grid = grid
        self.block = block
        self.shared_mem_bytes = shared_mem_bytes
        self.attributes = OptionalReg(
            attributes_list.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmOrigin(origin_of(attributes_list))]()
        )
        self.num_attributes = UInt32(len(attributes_list))


@fieldwise_init
struct M_driver_queue_execute_mode(TrivialRegisterPassable):
    var value: Int32

    comptime GPU = Self(value=0)


@fieldwise_init
struct M_driver_queue_execute_config[attr_origin: ImmOrigin]:
    var mode: M_driver_queue_execute_mode
    var config: UnsafeUnion[M_driver_queue_execute_config_gpu[Self.attr_origin]]


@fieldwise_init
struct M_driver_bundle_compilation_options(TrivialRegisterPassable):
    var debug_level: ImmPointer[Int8, ImmUnsafeUntrackedOrigin]
    var debug_level_len: UInt64
    var optimization_level: Int32


# ===-----------------------------------------------------------------------===#
# Opaque plugin structs for handles.
# ===-----------------------------------------------------------------------===#


struct M_driver_driver:
    pass


struct M_driver_device:
    pass


struct M_driver_context:
    pass


struct M_driver_queue:
    pass


struct M_driver_event:
    pass


struct M_driver_function:
    pass


struct M_driver_memory:
    pass


struct M_driver_runtime_bundle:
    pass


struct M_driver_flag:
    pass


struct M_driver_physical:
    pass


# ===-----------------------------------------------------------------------===#
# Version negotiation struct — must match C layout of M_driver_version.
# ===-----------------------------------------------------------------------===#

comptime M_DRIVER_INTERFACE_VERSION_MAJOR: UInt32 = 0
comptime M_DRIVER_INTERFACE_VERSION_MINOR: UInt32 = 1
comptime M_DRIVER_INTERFACE_VERSION_PATCH: UInt32 = 0


@fieldwise_init
struct DriverVersion(TrivialRegisterPassable, Writable):
    """Mirrors C `M_driver_version { uint32_t major, minor, patch; }`."""

    var major: UInt32
    var minor: UInt32
    var patch: UInt32

    def accepts(self, plugin: Self) -> Bool:
        """Reports whether a host at this version may use a plugin at `plugin`.

        The rule is the one `M_driver_version` documents in
        `SDK/include/HAL/M_driver_common.h`: equal major versions, and a plugin
        minor version at least the host's.

        Args:
            plugin: The version the plugin implements.

        Returns:
            True if the plugin's version is compatible with this one.
        """
        return plugin.major == self.major and plugin.minor >= self.minor

    def write_to(self, mut writer: Some[Writer]):
        """Writes the version as `major.minor.patch`.

        Args:
            writer: The writer to write to.
        """
        writer.write(self.major, ".", self.minor, ".", self.patch)


comptime HOST_DRIVER_VERSION = DriverVersion(
    major=M_DRIVER_INTERFACE_VERSION_MAJOR,
    minor=M_DRIVER_INTERFACE_VERSION_MINOR,
    patch=M_DRIVER_INTERFACE_VERSION_PATCH,
)
"""The driver interface version this build implements."""


comptime DriverHandle = ExternalHandle[M_driver_driver]
comptime DeviceHandle = ExternalHandle[M_driver_device]
comptime ContextHandle = ExternalHandle[M_driver_context]
comptime QueueHandle = ExternalHandle[M_driver_queue]
comptime EventHandle = ExternalHandle[M_driver_event]
comptime FunctionHandle = ExternalHandle[M_driver_function]
comptime MemoryHandle = ExternalHandle[M_driver_memory]
comptime RuntimeBundleHandle = ExternalHandle[M_driver_runtime_bundle]
comptime FlagHandle = ExternalHandle[M_driver_flag]
comptime PhysicalHandle = ExternalHandle[M_driver_physical]


@fieldwise_init
struct M_driver_memory_view(Copyable, Movable):
    var memory: MemoryHandle
    var offset: UInt64
    var size: UInt64


comptime MemoryViewHandle = ImmPointer[M_driver_memory_view, _]

# ===-----------------------------------------------------------------------===#
# C API function pointer types
# ===-----------------------------------------------------------------------===#

# A handle to memory the raw HAL plugin owns. This means ownership
# lives outside of Mojo, so leans on UnsafeUntrackedOrigin.
comptime ExternalHandle[mut: Bool = False, //, T: AnyType] = Pointer[
    T, UnsafeUntrackedOrigin[mut=mut]
]

# A handle to a Mojo-owned value passed by pointer into a plugin FFI call.
comptime InternalHandle[
    mut: Bool = False, //, T: AnyType, origin: Origin[mut=mut]
] = Pointer[T, origin]

comptime OutParam[T: TrivialRegisterPassable, origin: MutOrigin] = Pointer[
    MaybeUninit[T], origin
]

comptime PluginResultCode = Int64


trait HALPluginConstructable(Deinitable, TrivialRegisterPassable):
    def __init__(
        out self, handle: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self = Self(handle, so_path, use_reflection=())

    def __init__(
        out self,
        handle: OwnedDLHandle,
        so_path: StringSpan,
        *,
        use_reflection: Tuple[],
    ) raises HALError:
        # This looks very weird, but is indeed sound here.
        # All HALFunction are TrivialRegisterPassable,
        # so can not have any deinit or move action.
        # This is all here to make sure we don't have `undef` or `poison`
        # bits surviving the constructor.

        # We first mark this entire struct as initialized, inheriting
        # those undef values. We don't _use_ any of those values
        # before a write, though.
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))

        # We then pun a ref to each field into a
        # MaybeUninit[FieldTy] so that we can write into it
        # with something that should reliably actually initialize the type.
        # A Pointer and unsafe_write may be fine here now, but
        # MaybeUninit should continue to guarantee a `write` will
        # properly initialize the backing storage.
        comptime r = reflect[Self]
        comptime for i in range(r.field_count()):
            comptime field = r.FieldAt[i]
            # A field that doesn't load itself would keep the undef bits.
            comptime assert conforms_to(field.T, HALPluginConstructable), (
                "every field of a reflection-constructed HAL plugin struct"
                " must conform to HALPluginConstructable; give the struct its"
                " own __init__ otherwise"
            )
            var uninit = Pointer(to=r.field_ref[i](self)).unsafe_bitcast[
                MaybeUninit[field.T]
            ]()
            uninit[].write(field.T(handle, so_path))

            # TODO: ideally something like this would work, and be less gross:
            # r.field_ref[i](self) = field.T(handle, so_path)


trait HALSymbol:
    """A field that binds one `M_driver_*` symbol of a plugin."""

    comptime symbol: StaticString
    """The symbol name, with its `M_driver_` prefix."""


trait HALSymbolGroup(RawPluginComponent):
    """Binds one capability group of `SDK/include/HAL/M_driver_hal_symbols.inc`.

    Each `HALSymbol` field of the struct is one symbol of the group, and the
    group's manifest entry lists exactly those symbols. A test holds the two to
    each other.
    """

    comptime manifest_group: StaticString
    """The group's name in the manifest."""

    comptime manifest_required: Bool
    """Whether the manifest marks the group required. A plugin loads only
    with every required group; an optional group loads through
    `load_optional`."""


trait OptionalGroupSlot:
    """A field of an extension set that holds one optional group."""

    comptime Group: HALSymbolGroup
    """The group the field holds."""


struct OptionalGroup[G: HALSymbolGroup](
    Copyable,
    HALPluginConstructable,
    Movable,
    OptionalGroupSlot,
    TrivialRegisterPassable,
):
    """One optional capability group of an extension set.

    A field of this type states that the set's target can have the group `G`.
    The field holds the group's symbols when the loaded plugin exports them.
    Read it through `extension` or `try_extension`, after checking `has`.

    Parameters:
        G: The group.
    """

    comptime Group = Self.G
    var _group: OptionalReg[Self.G]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._group = load_optional[Self.G](lib, so_path)

    def get(self) -> OptionalReg[Self.G]:
        """Returns the group, or None when the plugin does not export it.

        Returns:
            The loaded group, or None.
        """
        return self._group


# Every plugin entry point is a `HALFunction` field, and each module that loads
# a plugin inlines all of their constructors. Keeping the lookup and its error
# path in one shared function, rather than in each constructor, keeps that
# per-module code small.
@no_inline
def _resolve_hal_symbol(
    lib: OwnedDLHandle, name: StaticString, so_path: StringSpan, required: Bool
) raises HALError -> Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]]:
    """Looks up a plugin symbol, raising if a required one is missing.

    Args:
        lib: The loaded plugin library.
        name: The symbol name. Must be nul-terminated.
        so_path: The plugin path, for the error message.
        required: Whether a missing symbol is an error.

    Returns:
        The symbol's address, or `None` if it is optional and missing.

    Raises:
        `STATUS_UNKNOWN_SYMBOL` if `required` is set and the symbol is missing.
    """
    var symbol = lib.borrow().get_symbol[NoneType](
        cstr_name=name.as_c_string_span()
    )
    if not symbol and required:
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message=String(
                t"required symbol {name} was not present in plugin .so"
                t" {so_path}"
            ),
        )
    return symbol


struct HALFunction[
    name: StaticString, fn_type: TrivialRegisterPassable, required: Bool = True
](
    Boolable,
    Copyable,
    HALPluginConstructable,
    HALSymbol,
    Movable,
    TrivialRegisterPassable,
):
    """
    HALFunction handles loading of a HAL function symbol from a HAL plugin.

    Parameters:
        name: The symbol name of the function to be loaded from the HAL plugin.
        fn_type: The function type of the function to be loaded from the HAL plugin.
        required: If True, loading the provided HAL plugin will fail if the symbol is not present.
                  If False, loading will continue but accessing the symbol becomes fallible.
                  This should be used for symbols that are only optionally implemented rather
                  than being part of the base capability set.
    """

    comptime symbol = Self.name

    var _f: OptionalReg[Self.fn_type]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        comptime assert __fn_type_is_cabi[Self.fn_type](), (
            "fn_type must conform to C ABI; declare the RawPlugin field"
            " as `def(...) thin abi(.c) -> PluginResultCode`"
        )

        var symbol = _resolve_hal_symbol(
            lib, get_static_string[Self.name](), so_path, Self.required
        )
        if case .some(address) = symbol:
            self._f = Pointer(to=address).unsafe_bitcast[Self.fn_type]()[]
        else:
            self._f = None

    def __bool__(self) -> Bool:
        comptime if Self.required:
            return True
        else:
            return Bool(self._f)

    def get(self) -> Self.fn_type where Self.required:
        return self._f.unsafe_value()

    def try_get(self) -> Optional[Self.fn_type]:
        return self._f

    # TODO: figure out if we can do fn type reflection to be able to do
    # typewise variadic call through to the fn ptr
    # @always_inline
    # def __call__(self, *args: *_) -> _:
    #    return self.f(*args)


struct RawPlugin(Movable):
    """Loaded HAL plugin with resolved function pointers.

    Owns the dlopen'd shared library handle and all resolved symbols.
    Dropping this struct dlcloses the library.
    """

    var _lib: OwnedDLHandle
    var name: String
    var so_path: String

    var base: RawPluginBase
    var current_context: OptionalReg[RawPluginCurrentContext]
    var host_func: OptionalReg[RawPluginHostFunc]
    var queue_priority: OptionalReg[RawPluginQueuePriority]

    def __init__(
        out self, var lib: OwnedDLHandle, *, name: String, so_path: String
    ) raises HALError:
        self._lib = lib^
        self.name = name
        self.so_path = so_path

        comptime assert type_of(
            self.base
        ).manifest_required, "the plugin's base group must be required"
        self.base = type_of(self.base)(self._lib, so_path)
        self.current_context = load_optional[RawPluginCurrentContext](
            self._lib, so_path
        )
        self.host_func = load_optional[RawPluginHostFunc](self._lib, so_path)
        self.queue_priority = load_optional[RawPluginQueuePriority](
            self._lib, so_path
        )

    def _create_init_driver(mut self) raises HALError -> DriverHandle:
        """Creates the plugin's driver, following the `M_driver_create`
        contract in `SDK/include/HAL/M_driver_driver.h`.
        """
        var version = HOST_DRIVER_VERSION
        var handle = MaybeUninit(OptionalReg[DriverHandle]())
        var status = self.base.create.get()(
            MutPointer(to=version),
            OutParam[OptionalReg[DriverHandle]](to=handle),
        )
        var driver = handle.unsafe_assume_init()

        if status == STATUS_INCOMPATIBLE_VERSION or (
            status == STATUS_SUCCESS
            and not HOST_DRIVER_VERSION.accepts(version)
        ):
            if case .some(d) = driver:
                _ = self.base.destroy.get()(d)
            # A plugin built before the header required the write-back refuses
            # without one, which would otherwise read as the host's own
            # version.
            if (
                status == STATUS_INCOMPATIBLE_VERSION
                and version.major == HOST_DRIVER_VERSION.major
                and version.minor == HOST_DRIVER_VERSION.minor
                and version.patch == HOST_DRIVER_VERSION.patch
            ):
                raise HALError(
                    STATUS_INCOMPATIBLE_VERSION,
                    message=String(
                        t"driver plugin '{self.so_path}' rejected this build's"
                        t" driver interface {HOST_DRIVER_VERSION} without"
                        t" reporting the version it implements"
                    ),
                )
            raise HALError(
                STATUS_INCOMPATIBLE_VERSION,
                message=String(
                    t"driver plugin '{self.so_path}' implements driver"
                    t" interface {version}, which is incompatible with this"
                    t" build's {HOST_DRIVER_VERSION}: the major versions must"
                    t" match and the plugin's minor version must be at least"
                    t" this build's"
                ),
            )

        if status != STATUS_SUCCESS:
            var detail = String("the plugin returned no handle to describe it")
            if case .some(d) = driver:
                detail = self.status_message(d, status).message
                _ = self.base.destroy.get()(d)
            raise HALError(
                status,
                message=String(
                    t"driver plugin '{self.so_path}' failed to create its"
                    t" driver: {detail}"
                ),
            )

        if case .some(d) = driver:
            return d
        raise HALError(
            STATUS_BAD_DRIVER,
            message=String(
                t"driver plugin '{self.so_path}' reported success from"
                t" M_driver_create without a driver"
            ),
        )

    def status_message(self, driver: DriverHandle, status: Int64) -> HALError:
        """Retrieves the plugin's message for `status` through `driver`.

        `driver` may be a handle that a failed `M_driver_create` returned only
        to describe its failure.
        """
        var buf = List[Int8](length=1024, fill=0)
        var ret = self.base.status_message.get()(
            driver,
            status,
            MutPointer(to=buf.unsafe_ptr()[]),
            Int64(len(buf)),
        )
        if ret != STATUS_SUCCESS:
            return HALError(
                status, message="(problem retrieving status message)"
            )
        try:
            return HALError(
                status,
                message=CStringSpan(
                    unsafe_from_ptr=Pointer(to=buf[0]).unsafe_bitcast[c_char]()
                ),
            )
        except:
            return HALError(status, message="(failed to decode status message)")


trait RawPluginComponent(Deinitable, HALPluginConstructable, Movable):
    pass


def load_optional[
    T: RawPluginComponent
](lib: OwnedDLHandle, so_path: StringSpan) raises HALError -> OptionalReg[T]:
    """Resolves a capability group, or None when `lib` exports none of it.

    Parameters:
        T: The group.

    Args:
        lib: The plugin library.
        so_path: The plugin's path, for error messages.

    Returns:
        The group, or None.

    Raises:
        If `lib` exports only part of the group, or loading fails for a
        reason other than a missing symbol.
    """
    comptime if conforms_to(T, HALSymbolGroup):
        comptime assert not downcast[T, HALSymbolGroup].manifest_required, (
            "a required symbol group loads with the plugin, not through"
            " load_optional"
        )
    try:
        return T(lib, so_path)
    except e:
        if e.status != STATUS_UNKNOWN_SYMBOL:
            raise e^
    comptime if conforms_to(T, HALSymbolGroup):
        _require_group_absent[downcast[T, HALSymbolGroup]](lib, so_path)
    return None


def _require_group_absent[
    G: HALSymbolGroup
](lib: OwnedDLHandle, so_path: StringSpan) raises HALError:
    """Raises if `lib` exports some symbols of `G`, after the caller found
    that it does not export all of them.

    A plugin exports all of an optional group or none of it, so part of one is
    a plugin bug. Treating it as absent would hide the bug as a missing
    capability.
    """
    var exported = String()
    var missing = String()
    comptime r = reflect[G]
    comptime for i in range(r.field_count()):
        comptime T = r.FieldAt[i].T
        comptime assert conforms_to(
            T, HALSymbol
        ), "every field of a symbol group binds one symbol"
        comptime name = downcast[T, HALSymbol].symbol
        var found = lib.get_symbol[NoneType](
            cstr_name=get_static_string[name]().as_c_string_span()
        )
        if found:
            exported += ", " if exported else ""
            exported += name
        else:
            missing += ", " if missing else ""
            missing += name
    if exported:
        raise HALError(
            STATUS_INCOMPATIBLE,
            message=String(
                t"plugin .so {so_path} exports {exported} of the"
                t" '{G.manifest_group}' group but not {missing}; a plugin"
                t" exports all of an optional group or none of it"
            ),
        )
