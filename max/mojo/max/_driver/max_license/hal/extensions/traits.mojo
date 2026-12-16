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
from std.sys.info import CompilationTarget
from std.collections import OptionalReg
from std.ffi import OwnedDLHandle
from std.memory import MutOpaquePointer

from ..buffer import Buffer
from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    DeviceHandle,
    FlagHandle,
    FunctionHandle,
    HALPluginConstructable,
    HALSymbolGroup,
    OptionalGroup,
    OptionalGroupSlot,
)
from ..status import STATUS_INVALID_ARG, STATUS_UNKNOWN_SYMBOL, HALError
from .completion_flag import (
    CompletionFlagAddressV1,
    CompletionFlagResetV1,
    CompletionFlagV1,
    FlagConditionSet,
)
from .tensor_map import TensorMapV1
from .host_register import HostRegisterV1


trait HALExtensions(Deinitable, HALPluginConstructable, Movable):
    """Compile-time interface for a vendor's HAL extension set.

    Each backend provides a struct conforming to this trait to expose its
    surface of HAL extension functions. A plugin advertises its extension set
    via the `comptime extensions` member on `MaxPluginHooks`, and each
    `Device` holds one behind its `extensions()` accessor.

    A set lists an optional group of the symbol manifest with an
    `OptionalGroup[G]` field. Callers branch on `has` and read the group with
    `get`:

    ```mojo
    comptime Ext = type_of(context.extensions())
    comptime if Ext.has[RawPluginOccupancy]():
        var blocks = context.extensions().get[
            RawPluginOccupancy
        ]().max_active_blocks(
            context.raw_driver()[], context.handle(), function, 256, 0
        )
    ```

    The other capabilities are still `Supports<Name>V<N>` traits; the vendor
    set holds their symbols as a `RawPluginComponent` field resolved in
    `__init__`. Callers branch on a literal `conforms_to`, which refines
    `Ext` so the call type-checks:

    ```mojo
    comptime Ext = type_of(device.extensions())
    comptime if conforms_to(Ext, SupportsPeerAccessV1):
        var ok = device.extensions().can_access_peer(
            device.raw_driver()[], device.handle(), peer.handle()
        )
    ```
    """

    pass

    @staticmethod
    def has[G: HALSymbolGroup]() -> Bool:
        """Reports whether this set lists the optional group `G`.

        A set lists a group with an `OptionalGroup[G]` field. The answer is
        the same for every plugin of the target, so use it in a `comptime if`
        to compile out code for a group the target never has.

        Parameters:
            G: The group to look for.

        Returns:
            True if the set has an `OptionalGroup[G]` field.
        """
        return Self._field_of[G]() >= 0

    def try_get[G: HALSymbolGroup](self) -> OptionalReg[G]:
        """Returns the group `G`, or None when the plugin does not export it.

        Parameters:
            G: A group this set lists. A group it does not list is a compile
                error.

        Returns:
            The loaded group, or None.
        """
        comptime i = Self._field_of[G]()
        comptime assert (
            i >= 0
        ), "this target's extension set does not list the group"
        ref slot = rebind[OptionalGroup[G]](reflect[Self].field_ref[i](self))
        return slot.get()

    @staticmethod
    def _field_of[G: HALSymbolGroup]() -> Int:
        """Returns the index of the set's `OptionalGroup[G]` field, or -1."""
        comptime r = reflect[Self]
        comptime for i in range(r.field_count()):
            comptime T = r.FieldAt[i].T
            comptime if conforms_to(T, OptionalGroupSlot):
                comptime if downcast[T, OptionalGroupSlot].Group == G:
                    return i
        return -1

    def get[G: HALSymbolGroup](self) raises HALError -> G:
        """Returns the group `G`.

        Parameters:
            G: A group this set lists. A group it does not list is a compile
                error.

        Returns:
            The loaded group.

        Raises:
            `STATUS_UNKNOWN_SYMBOL` if the plugin does not export the group.
        """
        if case .some(group) = self.try_get[G]():
            return group
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message=String(
                t"plugin does not export the '{G.manifest_group}' group"
            ),
        )


trait SupportsGraphCaptureV1(Deinitable, Movable):
    comptime GraphCaptureTy: GraphCaptureV1

    def graph_capture(ref self) -> ref[self] Self.GraphCaptureTy:
        ...


trait GraphCaptureV1:
    def start_capture(mut self) raises:
        ...

    def end_capture(mut self) raises:
        ...


trait SupportsPeerAccessV1(Deinitable, Movable):
    """Capability: device-to-device memory access (`M_driver_peer.h`).

    Vendors set `PeerGroup` and implement only `peer_group()`, as
    `CUDAHALExtensions` does. It is None for plugins without peer support,
    such as `CPUPlugin.so` in a CUDA build.
    """

    comptime PeerGroup: PeerAccessV1

    def peer_group(self) -> OptionalReg[Self.PeerGroup]:
        """Returns the loaded peer symbols, or None when the plugin has none."""
        ...

    def supports_peer_access(self) -> Bool:
        return Bool(self.peer_group())

    def can_access_peer[
        device_origin: ImmOrigin, peer_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
        peer: Pointer[DeviceHandle.T, peer_origin],
    ) raises HALError -> Bool:
        if case .some(group) = self.peer_group():
            return group.can_access_peer(
                driver,
                rebind[DeviceHandle](device),
                rebind[DeviceHandle](peer),
            )
        return False

    def enable_peer_access[
        context_origin: ImmOrigin, peer_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        peer: Pointer[ContextHandle.T, peer_origin],
    ) raises HALError:
        if case .some(group) = self.peer_group():
            group.enable_peer_access(
                driver,
                rebind[ContextHandle](context),
                rebind[ContextHandle](peer),
            )
        else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="plugin does not export peer access",
            )


trait SupportsHostPointerV1(Deinitable, Movable):
    """Capability: the host may map some of this backend's memory.

    A host pointer to host-reachable memory is legitimate, as `vkMapMemory`
    is; a host-side device address is not, because kernels get memory through
    the plugin's argument encoding.

    A backend that can never map memory does not conform, which compiles
    host access out. Reachability is per allocation, from the plugin's
    `"host_reachable"` memory property.

    Take the extension set from the device or context, not from the buffer:
    `buf.extensions()` borrows `buf`, which then cannot be mapped mutably.

    ```mojo
    comptime Ext = type_of(device.extensions())
    comptime if conforms_to(Ext, SupportsHostPointerV1):
        ref ext = device.extensions()
        if ext.host_reachable(buf):
            var hp = ext.unsafe_host_ptr(buf)
    ```
    """

    def host_reachable[
        target: CompilationTarget, //
    ](self, buffer: Buffer[target]) raises HALError -> Bool:
        """Reports whether the host may dereference `buffer`'s memory.

        Parameters:
            target: The device the buffer lives on.

        Args:
            buffer: The allocation to ask about.

        Returns:
            True if `unsafe_host_ptr` can map `buffer`. False for an empty
            buffer.

        Raises:
            If the plugin fails to answer for this allocation.
        """
        return buffer_host_reachable(buffer)

    def unsafe_host_ptr[
        target: CompilationTarget, mut: Bool, //, origin: Origin[mut=mut]
    ](self, ref[origin] buffer: Buffer[target]) raises HALError -> Pointer[
        UInt8, origin
    ]:
        """Returns a host pointer to `buffer`'s memory.

        This maps host-reachable memory; it is not the buffer's device
        address. Reads are valid only after the device work that wrote the
        buffer completes, and host writes must not race device work on the
        same memory. Mappings of device memory may be write-combined, so use
        a queue copy for bulk transfers.

        Parameters:
            target: The device the buffer lives on.
            mut: Whether the borrow of `buffer` is mutable.
            origin: The origin of the borrow of `buffer`.

        Args:
            buffer: The allocation to map.

        Returns:
            A host pointer to the first byte of `buffer`.

        Raises:
            If `host_reachable(buffer)` is False, or the plugin fails to map
            the memory.
        """
        return buffer_unsafe_host_ptr(buffer)


def buffer_host_reachable[
    target: CompilationTarget, //
](buffer: Buffer[target]) raises HALError -> Bool:
    """Reports whether the host may dereference `buffer`'s memory.

    This needs only the base HAL memory calls, so it serves a buffer whose
    context has its target erased and so carries no extension set.
    `SupportsHostPointerV1.host_reachable` documents the contract.

    Parameters:
        target: The device the buffer lives on.

    Args:
        buffer: The allocation to ask about.

    Returns:
        True if `buffer_unsafe_host_ptr` can map `buffer`. False for an empty
        buffer.

    Raises:
        If the plugin fails to answer for this allocation.
    """
    # An empty allocation has a null handle, which plugins may not accept.
    if buffer._core.byte_size == 0:
        return False
    return (
        buffer._context[]
        .raw_driver()[]
        .get_memory_property["host_reachable", Bool](buffer._core._handle)
    )


def buffer_unsafe_host_ptr[
    target: CompilationTarget, mut: Bool, //, origin: Origin[mut=mut]
](ref[origin] buffer: Buffer[target]) raises HALError -> Pointer[UInt8, origin]:
    """Returns a host pointer to `buffer`'s memory.

    Like `buffer_host_reachable`, this serves a buffer whose context has its
    target erased. `SupportsHostPointerV1.unsafe_host_ptr` documents the
    contract.

    Parameters:
        target: The device the buffer lives on.
        mut: Whether the borrow of `buffer` is mutable.
        origin: The origin of the borrow of `buffer`.

    Args:
        buffer: The allocation to map.

    Returns:
        A host pointer to the first byte of `buffer`.

    Raises:
        If `buffer_host_reachable(buffer)` is False, or the plugin fails to
        map the memory.
    """
    if not buffer_host_reachable(buffer):
        raise HALError(
            STATUS_INVALID_ARG,
            message=(
                "the host cannot reach this memory; copy it with a queue"
                " transfer instead"
            ),
        )
    return buffer._context[].memory_get_host_address[origin](buffer)


trait PeerAccessV1(TrivialRegisterPassable):
    # Status messages are driver-scoped, hence the `RawDriver` argument.
    def can_access_peer(
        self, driver: RawDriver, device: DeviceHandle, peer: DeviceHandle
    ) raises HALError -> Bool:
        ...

    def enable_peer_access(
        self, driver: RawDriver, context: ContextHandle, peer: ContextHandle
    ) raises HALError:
        ...


trait SupportsTraceCaptureV1(Deinitable, Movable):
    """Capability: vendor GPU trace capture (`M_driver_trace_capture.h`).

    The trace format is the vendor's: Metal writes a `.gputrace` document,
    and a CUDA plugin could map the pair to `cuProfilerStart` and
    `cuProfilerStop`.

    Vendors set `TraceCaptureGroup` and implement only `trace_capture_group()`,
    as `MetalHALExtensions` does. It is None for a plugin without the group,
    in which case starting or stopping a capture raises `STATUS_UNKNOWN_SYMBOL`.
    """

    comptime TraceCaptureGroup: TraceCaptureV1

    def trace_capture_group(self) -> OptionalReg[Self.TraceCaptureGroup]:
        """Returns the loaded capture symbols, or None when the plugin has
        none."""
        ...

    def supports_trace_capture(self) -> Bool:
        return Bool(self.trace_capture_group())

    def start_trace_capture[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        var path: String,
    ) raises HALError:
        if case .some(group) = self.trace_capture_group():
            group.start_capture(driver, rebind[ContextHandle](context), path^)
        else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="plugin does not export trace capture",
            )

    def stop_trace_capture[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
    ) raises HALError:
        if case .some(group) = self.trace_capture_group():
            group.stop_capture(driver, rebind[ContextHandle](context))
        else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="plugin does not export trace capture",
            )


trait TraceCaptureV1(TrivialRegisterPassable):
    def start_capture(
        self, driver: RawDriver, context: ContextHandle, var path: String
    ) raises HALError:
        ...

    def stop_capture(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError:
        ...


trait SupportsHostRegisterV1(Deinitable, Movable):
    """Capability: host memory registration (`M_driver_host_register.h`)."""

    comptime HostRegisterGroup: HostRegisterV1

    def host_register(self) -> OptionalReg[Self.HostRegisterGroup]:
        """Returns the loaded symbols, or None when the plugin has none."""
        ...


trait SupportsDevicePrintV1(Deinitable, Movable):
    """Capability: toggling kernel `print` output (`M_driver_device_print.h`).

    Vendors set `DevicePrintGroup` and implement only `device_print_group()`,
    as `MetalHALExtensions` does. It is None for a plugin without the group,
    in which case toggling or querying print raises `STATUS_UNKNOWN_SYMBOL`.
    """

    comptime DevicePrintGroup: DevicePrintV1

    def device_print_group(self) -> OptionalReg[Self.DevicePrintGroup]:
        """Returns the loaded device-print symbols, or None when the plugin
        has none."""
        ...

    def supports_device_print(self) -> Bool:
        return Bool(self.device_print_group())

    def set_device_print_enabled[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        enabled: Bool,
    ) raises HALError:
        if case .some(group) = self.device_print_group():
            group.set_enabled(driver, rebind[ContextHandle](context), enabled)
        else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="plugin does not export device print",
            )

    def device_print_enabled[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
    ) raises HALError -> Bool:
        if case .some(group) = self.device_print_group():
            return group.is_enabled(driver, rebind[ContextHandle](context))
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message="plugin does not export device print",
        )


trait DevicePrintV1(TrivialRegisterPassable):
    def set_enabled(
        self, driver: RawDriver, context: ContextHandle, enabled: Bool
    ) raises HALError:
        ...

    def is_enabled(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        ...


trait SupportsCompletionFlagV1(Deinitable, Movable):
    """Capability: host-signaled flags a queue waits on (`M_driver_flag.h`).

    `FlagConditions` is the in-tree vendor's set (GEQ at minimum), for
    `comptime assert` checks. `M_driver_flag_conditions` reports the loaded
    plugin's fixed set, which can differ for an out-of-tree plugin.
    `completion_flag()` is None for plugins without flags, such as
    `CPUPlugin.so` in a CUDA build.
    """

    comptime FlagGroup: CompletionFlagV1
    comptime FlagConditions: FlagConditionSet

    def completion_flag(self) -> OptionalReg[Self.FlagGroup]:
        """Returns the loaded flag symbols, or None when the plugin has none."""
        ...

    # These take origin-carrying handles, as peer access does, so the context
    # that owns a flag's memory stays alive across each call.
    def create_flag[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
    ) raises HALError -> FlagHandle:
        return _flag_group(self).create(driver, rebind[ContextHandle](context))

    def destroy_flag[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        flag: FlagHandle,
    ) raises HALError:
        _flag_group(self).destroy(driver, rebind[ContextHandle](context), flag)

    def flag_conditions[
        device_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
    ) raises HALError -> FlagConditionSet:
        return _flag_group(self).conditions(
            driver, rebind[DeviceHandle](device)
        )


def _flag_group[
    Ext: SupportsCompletionFlagV1
](ext: Ext) raises HALError -> Ext.FlagGroup:
    if case .some(group) = ext.completion_flag():
        return group
    raise HALError(
        STATUS_UNKNOWN_SYMBOL, message="plugin does not export completion flags"
    )


trait SupportsCompletionFlagResetV1(SupportsCompletionFlagV1):
    """Capability: reset a flag to 0, keeping its handle."""

    comptime ResetGroup: CompletionFlagResetV1

    def completion_flag_reset(self) -> OptionalReg[Self.ResetGroup]:
        """Returns the loaded reset symbol, or None when the plugin lacks it."""
        ...


trait SupportsCompletionFlagAddressV1(SupportsCompletionFlagV1):
    """Capability: a flag's device-visible 64-bit slot (CUDA, HIP)."""

    comptime AddressGroup: CompletionFlagAddressV1

    def completion_flag_address(self) -> OptionalReg[Self.AddressGroup]:
        """Returns the loaded address symbol, or None if absent."""
        ...


trait SupportsTensorMapV1(Deinitable, Movable):
    """Capability: Tensor Memory Accelerator descriptors (`M_driver_tma.h`).

    Vendors set `TensorMapGroup` and implement only `tensor_map()`, as
    `CUDAHALExtensions` does. It is None for plugins without a TMA engine,
    such as `CPUPlugin.so` in a CUDA build.
    """

    comptime TensorMapGroup: TensorMapV1

    def tensor_map(self) -> OptionalReg[Self.TensorMapGroup]:
        """Returns the loaded encoders, or None when the plugin has none."""
        ...

    def encode_tensor_map_tiled[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        box_dim: Pointer[mut=False, UInt32, _],
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        _tensor_map_group(self).encode_tiled(
            driver,
            rebind[ContextHandle](context),
            tensor_map,
            data_type,
            rank,
            global_device_address,
            global_dim,
            global_strides,
            box_dim,
            element_strides,
            interleave,
            swizzle,
            l2_promotion,
            oob_fill,
        )

    def encode_tensor_map_im2col[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        tensor_map: MutOpaquePointer[_],
        data_type: Int32,
        rank: Int32,
        global_device_address: UInt64,
        global_dim: Pointer[mut=False, UInt64, _],
        global_strides: Pointer[mut=False, UInt64, _],
        pixel_box_lower_corner: Pointer[mut=False, Int32, _],
        pixel_box_upper_corner: Pointer[mut=False, Int32, _],
        channels_per_pixel: Int32,
        pixels_per_column: Int32,
        element_strides: Pointer[mut=False, UInt32, _],
        interleave: Int32,
        swizzle: Int32,
        l2_promotion: Int32,
        oob_fill: Int32,
    ) raises HALError:
        _tensor_map_group(self).encode_im2col(
            driver,
            rebind[ContextHandle](context),
            tensor_map,
            data_type,
            rank,
            global_device_address,
            global_dim,
            global_strides,
            pixel_box_lower_corner,
            pixel_box_upper_corner,
            channels_per_pixel,
            pixels_per_column,
            element_strides,
            interleave,
            swizzle,
            l2_promotion,
            oob_fill,
        )


def _tensor_map_group[
    Ext: SupportsTensorMapV1
](ext: Ext) raises HALError -> Ext.TensorMapGroup:
    if case .some(group) = ext.tensor_map():
        return group
    raise HALError(
        STATUS_UNKNOWN_SYMBOL, message="plugin does not export tensor maps"
    )


struct DefaultHALExtensions(HALExtensions):
    """`HALExtensions` implementation for targets no plugin claims."""

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        pass
