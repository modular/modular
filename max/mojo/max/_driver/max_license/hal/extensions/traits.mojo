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

from ..buffer import Buffer
from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    FunctionHandle,
    HALPluginConstructable,
    HALSymbolGroup,
    OptionalGroup,
    OptionalGroupSlot,
)
from ..status import STATUS_INVALID_ARG, STATUS_UNKNOWN_SYMBOL, HALError
from .completion_flag import FlagConditionSet


enum GroupState(Equatable, ImplicitlyCopyable):
    """The state of an optional group for one loaded plugin."""

    case unlisted
    """The target's extension set does not list the group."""
    case absent
    """The set lists the group and the plugin does not export it."""
    case loaded
    """The plugin exports the group."""


trait HALExtensions(Deinitable, HALPluginConstructable, Movable):
    """Compile-time interface for a vendor's HAL extension set.

    Each backend provides a struct conforming to this trait to expose its
    surface of HAL extension functions. A plugin advertises its extension set
    via the `comptime extensions` member on `MaxPluginHooks`, and each
    `Device` holds one behind its `extensions()` accessor.

    A set lists an optional group of the symbol manifest with an
    `OptionalGroup[G]` field. Callers branch on `has` and read the group with
    `extension`:

    ```mojo
    comptime Ext = type_of(context.extensions())
    comptime if Ext.has[RawPluginOccupancy]():
        var blocks = extension[RawPluginOccupancy](
            context.extensions()
        ).max_active_blocks(
            context.raw_driver()[], context.handle(), function, 256, 0
        )
    ```

    `extension` and `try_extension` require that `has` was checked, so a
    call outside the `comptime if` fails to compile for every target, not
    only for a target that lacks the group.

    The set's fields are all it needs: the plugin loader builds it by
    constructing each field from the loaded library. A capability that reads a
    property instead of binding symbols, such as `SupportsHostPointerV1`, is a
    trait the set conforms to, and a caller tests it with `conforms_to`.
    """

    comptime FlagConditions: FlagConditionSet = FlagConditionSet(mask=0)
    """The wait conditions this vendor's completion flags support.

    A set that lists `RawPluginCompletionFlag` declares its own (GEQ at
    minimum), for `comptime assert` checks. The loaded plugin reports its fixed
    set through the group's `conditions`, which can differ for an out-of-tree
    plugin.
    """

    comptime HostRegisterFlags: UInt32 = 0
    """The registration flags this vendor's host registration supports.

    A set that lists `RawPluginHostRegister` declares its own, for checks
    before the call. The loaded plugin reports its fixed set through the
    group's `supported_flags`, which can differ for an out-of-tree plugin.
    """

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

    def _try_get[G: HALSymbolGroup](self) -> OptionalReg[G]:
        """Returns the group `G`, or None when the plugin does not export it.

        Call `try_extension`, which requires the caller to check `has`.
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

    def group_state(self, name: StringSpan) -> GroupState:
        """Returns the state of the optional group called `name`.

        Use `has` and `try_extension` where the group's type is known. This
        is the run-time lookup by manifest name, for a deployment's list of
        required groups.

        Args:
            name: The group's name in the symbol manifest.

        Returns:
            Whether this set lists the group, and whether the plugin exports
            it.
        """
        for group in self._listed_groups():
            if name == group[0]:
                return GroupState.loaded if group[1] else GroupState.absent
        return GroupState.unlisted

    def describe_groups(self) -> String:
        """Lists the groups of this set by manifest name, each marked absent
        if the plugin does not export it.

        Returns:
            A line such as `peer_access, occupancy, tensor_map (absent)`, or
            `none` for a set that lists no group.
        """
        var text = String()
        for group in self._listed_groups():
            text += ", " if text else ""
            text += group[0]
            if not group[1]:
                text += " (absent)"
        return text if text else "none"

    def _listed_groups(self) -> List[Tuple[StaticString, Bool]]:
        """Returns the manifest name of each group this set lists, in field
        order, with whether the plugin exports it."""
        var groups = List[Tuple[StaticString, Bool]]()
        comptime r = reflect[Self]
        comptime for i in range(r.field_count()):
            comptime T = r.FieldAt[i].T
            comptime if conforms_to(T, OptionalGroupSlot):
                comptime G = downcast[T, OptionalGroupSlot].Group
                ref slot = rebind[OptionalGroup[G]](r.field_ref[i](self))
                groups.append((G.manifest_group, Bool(slot.get())))
        return groups^


def try_extension[
    G: HALSymbolGroup, E: HALExtensions
](ext: E) -> OptionalReg[G] where E.has[G]():
    """Returns the group `G` of `ext`, or None when the plugin does not export
    it.

    The `where` clause needs evidence that `ext` lists `G`: call it inside
    `comptime if E.has[G]():` or after `comptime assert E.has[G]()`.

    Parameters:
        G: A group the set lists.
        E: The extension set.

    Args:
        ext: The extension set of a device or context.

    Returns:
        The loaded group, or None.
    """
    return ext._try_get[G]()


def extension[
    G: HALSymbolGroup, E: HALExtensions
](ext: E) raises HALError -> G where E.has[G]():
    """Returns the group `G` of `ext`.

    The `where` clause needs evidence that `ext` lists `G`: call it inside
    `comptime if E.has[G]():` or after `comptime assert E.has[G]()`.

    Parameters:
        G: A group the set lists.
        E: The extension set.

    Args:
        ext: The extension set of a device or context.

    Returns:
        The loaded group.

    Raises:
        `STATUS_UNKNOWN_SYMBOL` if the plugin does not export the group.
    """
    if case .some(group) = ext._try_get[G]():
        return group
    raise HALError(
        STATUS_UNKNOWN_SYMBOL,
        message=String(
            t"plugin does not export the '{G.manifest_group}' group"
        ),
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


struct DefaultHALExtensions(HALExtensions):
    """`HALExtensions` implementation for targets no plugin claims."""

    pass
