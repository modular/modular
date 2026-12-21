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
"""Provides owning handles to uninitialized heap memory.

Most code doesn't need this module. `List` and `OwnedPointer` allocate heap
memory and also manage the values in it: they initialize each value when they
store it and deinitialize it when they discard it. Use this module only to
implement a type like `List` or `OwnedPointer` yourself, or to allocate memory
with a custom alignment.

Heap memory has two lifecycles, and this module keeps them separate:

- The memory: `alloc` allocates it, and `dealloc` deallocates it.
- The values in the memory: every element starts uninitialized, and the caller
  initializes it, uses it, and deinitializes it.

The handles in this module manage only the memory. They never initialize,
copy, move, or deinitialize a `T`, and they don't record which elements hold a
live value. Your code tracks that, the same way `List` tracks its length. The
compiler checks the handles themselves: it rejects a leaked `Allocation`, a
double-free, and a use-after-free, as shown below.

The module defines these types:

- `Layout[T, alignment=_]`: the size and alignment of an allocation. It holds
  the element count at runtime and the `Alignment` as a compile-time
  parameter.
- `Allocation[T, alignment=_]`: the handle that `alloc` returns. It owns the
  memory and carries its `Layout`. It isn't `Deinitable`, so the compiler
  requires you to consume it on every path, usually by passing it to
  `dealloc`.
- `ThinAllocation[T]`: an `Allocation` without its `Layout`, the size of a
  single pointer. Use it as the storage field of a type that can rebuild its
  `Layout` without storing it, such as `OwnedPointer`, which always holds one
  element. Restore the `Layout` with `unsafe_with_layout()` to deallocate.
- `ManagedAllocation[T, alignment=_]`: an `Allocation` that deallocates the
  memory in its destructor. It never deinitializes the elements, so it
  requires a `T` that is trivially deinitializable.

To work with the elements, call `storage()` on an `Allocation`. It returns a
`Span[MaybeUninit[T]]` over the memory. Its `unsafe_init_with()`,
`unsafe_init_copy_from()`, and `unsafe_init_move_from()` methods initialize
the elements and return a `Span[T]` over them. For elements initialized some
other way, `unsafe_assume_init()` returns a `Span[T]` over them. To work on
only some of the elements, slice the span first, for example
`allocation.storage()[0:count]`.

Before you deallocate, deinitialize the live elements with
`unsafe_deinit_elements()` on a `Span[T]` over them. For a `T` that isn't
`Deinitable`, use `unsafe_deinit_elements_with()` instead.

The compiler rejects three common allocation bugs.

A leak is rejected. `Allocation` isn't `Deinitable`, so the compiler requires
every `Allocation` to be consumed on every path, including error paths. If an
operation between `alloc` and `dealloc` can raise, the error path skips the
`dealloc`, and the compiler reports an error. The message includes the
guidance from the `not Deinitable else ...` conformance:

```mojo
from std.memory import alloc, dealloc, Layout

def process() raises:
    var allocation = alloc(Layout[Int].single())
    might_raise()  # ERROR: 'allocation' abandoned without being explicitly destroyed: ...
    dealloc(allocation^)
```

A double-free is rejected. `dealloc` consumes the handle, so a second `dealloc`
uses an uninitialized value:

```mojo
from std.memory import alloc, dealloc, Layout

def main():
    var allocation = alloc(Layout[Int].single())
    dealloc(allocation^)
    dealloc(allocation^)  # ERROR: use of uninitialized value 'allocation'
```

A use-after-free is rejected. The span that `storage()` returns borrows from
the `Allocation`, so the span can't be used after the `Allocation` is consumed:

```mojo
from std.memory import alloc, dealloc, Layout

def main():
    var allocation = alloc(Layout[Int].single())
    var elements = allocation.storage()
    dealloc(allocation^)
    elements[0].write(1)  # ERROR: use of uninitialized value 'allocation'
```

Examples:

Allocate memory for three `String` values, initialize and use them, then
deinitialize them and deallocate the memory:

```mojo
from std.memory import alloc, dealloc, Layout

var allocation = alloc(Layout[String](length=3))

var names = allocation.storage().unsafe_init_with(
    lambda (i: Int) -> String: String("name ", i)
)
print(names[1])  # name 1

# `dealloc` deallocates only the memory, so deinitialize the elements first.
names.unsafe_deinit_elements()
dealloc(allocation^)
```

Drop the `Layout` with `into_thin()` to keep only the bare `ThinAllocation`
handle, then restore the `Layout` with `unsafe_with_layout()` to deallocate:

```mojo
from std.memory import alloc, dealloc, Layout

var layout = Layout[Int64].single()
var thin = alloc(layout).into_thin()
dealloc(thin^.unsafe_with_layout(layout))
```
"""

from std.format._utils import FormatStruct, Named
from std.memory import MaybeUninit
from std.memory.memory import _free, _malloc
from std.os import abort
from std.sys import align_of, size_of
from std.sys.intrinsics import unlikely
from std.traits import is_trivially_deinitable
from std.utils._nicheable import (
    NicheIndex,
    UnsafeNicheable,
    _FieldNicheable,
    _NonNegativeScalarNiche,
)


struct Alignment(TrivialRegisterPassable, Writable):
    """The byte alignment of a memory allocation."""

    var _value: Int

    @doc_hidden
    def __init__(out self, *, _unsafe_alignment: Int):
        self._value = _unsafe_alignment

    @inline(.always)
    @staticmethod
    def of[T: AnyType, /]() -> Self:
        """Returns the natural alignment of `T`.

        Parameters:
            T: The type whose `align_of` to use.

        Returns:
            An `Alignment` of `align_of[T]()` bytes.
        """
        return {_unsafe_alignment = align_of[T]()}

    @inline(.always)
    @staticmethod
    def of_bytes[n: Int, /]() -> Self:
        """Returns an alignment of exactly `n` bytes.

        Parameters:
            n: The byte alignment.

        Returns:
            An `Alignment` of `n` bytes.

        Constraints:
            `n` must be a power of two.
        """
        comptime assert n.is_power_of_two(), "alignment must be a power of two"
        return {_unsafe_alignment = n}

    @inline(.always)
    def bytes(self) -> Int:
        """Returns the byte alignment.

        Returns:
            The byte alignment.
        """
        return self._value

    def write_to(self, mut writer: Some[Writer]):
        """Writes a human-readable representation of this alignment to `writer`.

        Args:
            writer: The writer to write to.
        """
        writer.write(self._value)


struct Allocation[T: AnyType, *, alignment: Alignment = .of[T]()](
    not Deinitable else (
        "An `Allocation` owns heap storage and must be consumed before it goes"
        " out of scope. Deallocate it with `dealloc(allocation^)`, or call"
        " `unsafe_leak()` to take ownership of the underlying pointer."
    ),
    RegisterPassable,
    Sized,
    Writable,
    _FieldNicheable,
):
    """Owns heap memory for elements of `T`, along with its `Layout`.

    `alloc` returns an `Allocation`. It pairs a `ThinAllocation`, the owning
    pointer, with the `Layout` that the memory was allocated with, so the
    `Layout` stays with the pointer until `dealloc`.

    An `Allocation` manages the memory, not the values in it. It never
    initializes, copies, moves, or deinitializes a `T`, and it doesn't record
    which elements hold a live value. This is how it differs from `List`, which
    tracks its length, initializes each element it adds, and deinitializes its
    elements when it is destroyed. With an `Allocation`, your code does that
    work. Initialize elements through the `Span[MaybeUninit[T]]` that
    `storage()` returns, track which elements are live, and deinitialize each
    live element before you deallocate the memory. `dealloc` doesn't
    deinitialize anything in the memory, so an element that is still live leaks
    whatever it owns.

    `Allocation` is an explicitly destroyed type: it is never deallocated
    automatically, and the compiler requires every value to be consumed on all
    paths. This prevents accidental leaks. Consume one in one of these ways:

    - Pass it to `dealloc` to deallocate the memory.
    - Call `into_managed()` to get a `ManagedAllocation`, which deallocates the
      memory in its destructor.
    - Call `into_thin()` to drop the `Layout` and keep the owning
      `ThinAllocation`.
    - Call `unsafe_leak()` to take ownership of the raw pointer. The caller
      then becomes responsible for deallocating the memory.

    Parameters:
        T: The type of the elements stored in the allocation.
        alignment: Byte alignment of the storage, matching the `Layout` it
            was allocated with.

    Examples:

    ```mojo
    from std.memory import alloc, dealloc, Layout

    var allocation = alloc(Layout[Int](length=4))
    var squares = allocation.storage().unsafe_init_with(
        lambda (i: Int) -> Int: i * i
    )
    print(squares)  # [0, 1, 4, 9]

    # `Int` has nothing to deinitialize, so deallocate the memory directly.
    dealloc(allocation^)
    ```
    """

    comptime _InteriorOrigin[origin: Origin] = origin._get_owned_interior[
        "element"
    ]

    var _alloc: ThinAllocation[Self.T]
    """The owning pointer to the allocated storage."""
    var _layout: Layout[Self.T, alignment=Self.alignment]
    """The layout (the element count) the storage was allocated with."""

    @doc_hidden
    def __init__(
        out self,
        *,
        var _alloc: ThinAllocation[Self.T],
        _layout: Layout[Self.T, alignment=Self.alignment],
    ):
        self._alloc = _alloc^
        self._layout = _layout

    @implicit
    def __init__(
        out self,
        var managed: ManagedAllocation[Self.T, alignment=Self.alignment],
    ):
        """Implicitly convert a `ManagedAllocation` into an `Allocation`.

        Args:
            managed: The `ManagedAllocation` to convert.
        """
        self = managed^._into_allocation()

    def __init__(
        out self,
        *,
        unsafe_owned_ptr: Pointer[Self.T, MutUnsafeUntrackedOrigin],
        layout: Layout[Self.T, alignment=Self.alignment],
    ):
        """Initializes a `Allocation` that takes ownership of a raw pointer.

        Args:
            unsafe_owned_ptr: The raw pointer to take ownership of. The
                new `Allocation` assumes responsibility for deallocating
                this storage.
            layout: The associated layout.

        Safety:

        - The pointer must own storage that was previously created though
        `alloc`, and no other value may own it.
        - The provided `layout` must also exactly match the layout initially
        passed to `alloc` which created this `Allocation`.

        """
        self._alloc = ThinAllocation(unsafe_owned_ptr=unsafe_owned_ptr)
        self._layout = layout

    def unsafe_leak(
        deinit self,
    ) -> Pointer[Self.T, MutUnsafeUntrackedOrigin]:
        """Consumes the `Allocation` and returns its raw owning pointer.

        `Allocation` is an explicitly destroyed type: it is never deallocated
        automatically, and the compiler requires every value to be destroyed
        manually. This method is one such destructor — it consumes the handle
        and returns the raw pointer, which the compiler no longer tracks. The
        caller then owns the storage and must deallocate it manually by wrapping
        the pointer in a `ThinAllocation`, pairing it with its `Layout`, and
        passing the result to `dealloc`.

        Returns:
            The raw pointer to the allocated storage.

        Safety:

        Leaking hands manual responsibility for the storage to the caller.
        Because the compiler no longer tracks the returned pointer, forgetting
        to deallocate it leaks the memory.
        """
        return self._alloc^.unsafe_leak()

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def unsafe_ptr(
        ref self,
    ) -> Pointer[Self.T, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a pointer to the allocated storage without consuming `self`.

        The returned pointer borrows from `self`, so the `Allocation` retains
        ownership of the storage and remains responsible for deallocating it.

        Returns:
            A pointer to the allocated storage.

        Safety:

        `alloc` returns uninitialized storage, so the returned pointer may point
        to uninitialized memory. Initialize an element (for example with
        `unsafe_write`) before reading it.
        """
        return Pointer(
            to=self._alloc.unsafe_ptr()._get_ref_with_unsafe_interior_origin[
                "element", origin_of(self)
            ]()
        )

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def unsafe_span(
        ref self,
    ) -> Span[Self.T, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a span over the allocated storage without consuming `self`.

        The returned span borrows from `self`, so the `Allocation` retains
        ownership of the storage. The span covers `len(self)` elements.

        Returns:
            A span over the allocated storage.

        Safety:

        `alloc` returns uninitialized storage, so the returned span may cover
        uninitialized memory. Initialize the elements before reading them.
        """
        return {unsafe_ptr = self.unsafe_ptr(), length = len(self._layout)}

    def layout(self) -> Layout[Self.T, alignment=Self.alignment]:
        """Returns the `Layout` the storage was allocated with.

        The returned `Layout` carries the element count used to allocate the
        storage — the same information needed to deallocate it.

        Returns:
            The `Layout` this allocation was created with.
        """
        return self._layout

    def __len__(self) -> Int:
        """Returns the number of elements the storage was allocated for.

        Returns:
            `len(self.layout())`, the element count this allocation was created
            with.
        """
        return len(self._layout)

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def storage(
        ref self,
    ) -> Span[MaybeUninit[Self.T], Self._InteriorOrigin[origin_of(self)]]:
        """Returns a span over the allocated storage as possibly uninitialized
        elements.

        Use this span to initialize and deinitialize the elements. Its
        `unsafe_init_with()`, `unsafe_init_copy_from()`, and
        `unsafe_init_move_from()` methods initialize the elements and return a
        `Span[T]` over them. `unsafe_assume_init()` returns a `Span[T]` over
        elements that are already initialized. To work on only some of the
        elements, slice the span first.

        The span borrows from `self`, so it can't be used after the
        `Allocation` is consumed.

        Returns:
            A span of `MaybeUninit[T]` over the allocated storage.

        Examples:

        ```mojo
        from std.memory import alloc, dealloc, Layout

        var allocation = alloc(Layout[String](length=4))

        # Initialize only the first two elements.
        var live = allocation.storage()[0:2].unsafe_init_with(
            lambda (i: Int) -> String: String(i)
        )
        print(live)  # [0, 1]

        live.unsafe_deinit_elements()
        dealloc(allocation^)
        ```
        """
        return {
            unsafe_ptr = self.unsafe_ptr().unsafe_bitcast[
                MaybeUninit[Self.T]
            ](),
            length = len(self),
        }

    def into_thin(
        deinit self,
    ) -> ThinAllocation[Self.T]:
        """Consumes the `Allocation` and returns its associated `ThinAllocation`.

        This drops the `Layout` and keeps only the owning handle. The returned
        `ThinAllocation` must be consumed in turn.

        Returns:
            The `ThinAllocation` that owns the storage.
        """
        return self._alloc^

    def into_managed(
        deinit self,
    ) -> ManagedAllocation[Self.T, alignment=Self.alignment] where (
        is_trivially_deinitable[Self.T]
    ) else (
        "T must be trivially deinitable, since a `ManagedAllocation` deallocs"
        " its storage without ever running T's `__deinit__`, which would"
        " leak resources owned by any initialized elements"
    ):
        """Consumes the `Allocation` and wraps it in a `ManagedAllocation`.

        This converts the explicitly destroyed handle into a self-freeing
        one. The returned `ManagedAllocation` deallocates the storage in
        its destructor, which Mojo runs automatically after the value's last use
        (ASAP destruction), so — unlike `Allocation` — it does not need to be
        passed to `dealloc`. Use this when you want automatic deallocation
        instead of explicit destruction.

        Constraints:
            `T` must be `is_trivially_deinitable`. Because a `ManagedAllocation`
            never runs `T`'s `__deinit__`, allowing a non-trivial `T` here would
            let its deinitializer be silently skipped, potentially leaking
            resources.

        Returns:
            A `ManagedAllocation` owning this storage.

        Examples:

        ```mojo
        from std.memory import alloc, Layout

        var managed = alloc(Layout[Int](length=4)).into_managed()
        print(len(managed))  # 4

        # No `dealloc` needed: `managed` deallocates its memory after its last
        # use.
        ```
        """
        return {self^}

    def write_to(self, mut writer: Some[Writer]):
        """Writes a human-readable representation of this allocation to `writer`.

        Args:
            writer: The writer to write to.
        """
        FormatStruct(writer, "Allocation").params(
            reflect[Self.T].name(), Named("alignment", Self.alignment)
        ).fields(
            Named("pointer", self._alloc.unsafe_ptr()),
            Named("layout", self._layout),
        )

    def write_repr_to(self, mut writer: Some[Writer]):
        """Writes a debug representation of this allocation to `writer`.

        Args:
            writer: The writer to write to.
        """
        self.write_to(writer)

    comptime _kgen_niched_field_name = "_layout".value


struct ManagedAllocation[T: AnyType, *, alignment: Alignment = .of[T]()](
    RegisterPassable, Sized, Writable, _FieldNicheable
):
    """Owns heap memory for elements of `T` and deallocates it automatically.

    A `ManagedAllocation` wraps an `Allocation` and passes it to `dealloc` in
    its destructor. It is the self-freeing counterpart to `Allocation`: where
    `Allocation` is non-`Deinitable` and must be passed to `dealloc` on
    every path, a `ManagedAllocation` deallocates its memory automatically.
    Mojo runs the destructor after the value's last use, following its "as soon
    as possible" (ASAP) destruction policy, including on error paths.

    This trades the compile-time leak-proofing of `Allocation` for ergonomics:
    there is no need to thread an explicit `dealloc` through every control-flow
    path. Create one from an `Allocation` with `into_managed()`, or by passing
    the `Allocation` to the constructor. To take back manual responsibility for
    deallocation, convert it to an `Allocation`. The conversion is implicit.

    Like `Allocation`, a `ManagedAllocation` manages the memory, not the values
    in it: its destructor deallocates the memory without deinitializing any
    element. For that reason, it requires `T` to be `is_trivially_deinitable`,
    so that skipping element deinitialization can't leak a resource. To store
    elements that need to be deinitialized, use an `Allocation` and
    deinitialize them before you pass it to `dealloc`.

    Parameters:
        T: The type of the elements stored in the allocation.
        alignment: Byte alignment of the storage, matching the `Layout` it
            was allocated with.

    Examples:

    ```mojo
    from std.memory import alloc, Layout

    var allocation = alloc(Layout[Int](length=4))
    _ = allocation.storage().unsafe_init_with(lambda (i: Int) -> Int: i)

    var managed = allocation^.into_managed()
    print(len(managed))  # 4
    # `managed` deallocates its memory after its last use.
    ```
    """

    comptime _InteriorOrigin[origin: Origin] = origin._get_owned_interior[
        "element"
    ]

    var _alloc: Allocation[Self.T, alignment=Self.alignment]
    """The wrapped `Allocation` that owns the storage."""

    def __init__(
        out self,
        var allocation: Allocation[Self.T, alignment=Self.alignment],
        /,
    ) where is_trivially_deinitable[Self.T] else (
        "T must be trivially deinitable, since a `ManagedAllocation` deallocs"
        " its storage without ever running T's `__deinit__`, which would"
        " leak resources owned by any initialized elements"
    ):
        """Initializes a `ManagedAllocation` that owns `allocation`.

        This is the constructor form of `Allocation.into_managed()`. The new
        `ManagedAllocation` assumes responsibility for the storage and
        deallocates it automatically when it is destroyed, after its last use.

        Constraints:
            `T` must be `is_trivially_deinitable`. Because a `ManagedAllocation`
            never runs `T`'s deinitializer, allowing a non-trivial `T` here would
            let its deinitializer be silently skipped, leaking any resources
            (heap memory, file handles, and so on) `T`'s elements own.

        Args:
            allocation: The `Allocation` to take ownership of. It is consumed by
                this call.
        """
        self._alloc = allocation^

    def __deinit__(deinit self):
        """Deallocates the owned storage.

        Releases the storage owned by the wrapped `Allocation` by passing it to
        `dealloc`. Like `dealloc`, this deallocates the storage but does not
        deinitialize any elements written into it. `T` is trivially
        deinitializable, so the elements need no deinitialization.
        """
        dealloc(self._alloc^)

    def _into_allocation(
        deinit self,
    ) -> Allocation[Self.T, alignment=Self.alignment]:
        """Returns the underlying `Allocation`."""
        return self._alloc^

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def unsafe_ptr(
        ref self,
    ) -> Pointer[Self.T, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a pointer to the allocated storage without consuming `self`.

        The returned pointer borrows from `self`, so the `ManagedAllocation`
        retains ownership of the storage and frees it automatically when it is
        destroyed.

        Returns:
            A pointer to the allocated storage.

        Safety:

        `alloc` returns uninitialized storage, so the returned pointer may point
        to uninitialized memory. Initialize an element (for example with
        `unsafe_write`) before reading it.
        """
        return Pointer(
            to=self._alloc.unsafe_ptr()._get_ref_with_unsafe_interior_origin[
                "element", origin_of(self)
            ]()
        )

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def unsafe_span(
        ref self,
    ) -> Span[Self.T, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a span over the allocated storage without consuming `self`.

        The returned span borrows from `self`, so the `ManagedAllocation`
        retains ownership of the storage. The span covers `len(self)` elements.

        Returns:
            A span over the allocated storage.

        Safety:

        `alloc` returns uninitialized storage, so the returned span may cover
        uninitialized memory. Initialize the elements before reading them.
        """
        return {unsafe_ptr = self.unsafe_ptr(), length = len(self)}

    def layout(self) -> Layout[Self.T, alignment=Self.alignment]:
        """Returns the `Layout` the storage was allocated with.

        The returned `Layout` carries the element count used to allocate the
        storage — the same information needed to deallocate it.

        Returns:
            The `Layout` this allocation was created with.
        """
        return self._alloc.layout()

    def __len__(self) -> Int:
        """Returns the number of elements the storage was allocated for.

        Returns:
            `len(self.layout())`, the element count this allocation was created
            with.
        """
        return len(self._alloc)

    comptime _kgen_niched_field_name = "_alloc".value


struct ThinAllocation[T: AnyType](
    not Deinitable else (
        "A `ThinAllocation` owns heap storage and must be consumed before it"
        " goes out of scope. It carries no `Layout`, so deallocate it by"
        " pairing it with its layout:"
        " `dealloc(allocation^.unsafe_with_layout(layout))`, or call"
        " `unsafe_leak()` to take ownership of the underlying pointer."
    ),
    RegisterPassable,
    Writable,
    _FieldNicheable,
):
    """Owns heap memory for elements of `T`, without recording its `Layout`.

    A `ThinAllocation` is the minimal owning handle to allocated storage: only
    the pointer, with no record of the element count or alignment. Because it
    does not carry a `Layout`, the layout must be supplied again to deallocate
    the storage. This makes `ThinAllocation` a good storage field for a type
    that can rebuild its `Layout` without storing it, such as `OwnedPointer`,
    which always holds one element.

    Like `Allocation`, a `ThinAllocation` manages the memory, not the values in
    it. It never initializes or deinitializes a `T`, so the type that holds it
    must deinitialize its live elements before deallocating.

    `ThinAllocation` is an explicitly destroyed (`not Deinitable`) type: it
    is never deallocated automatically, and the compiler requires every value to
    be destroyed manually on all paths. Destroy one by either:

    - wrapping it in an `Allocation` with its `Layout` and passing that to
      `dealloc` (`dealloc(allocation^.unsafe_with_layout(layout))`), or
    - calling `unsafe_leak()` to take ownership of the raw pointer (the caller
      then becomes responsible for deallocating it).

    Parameters:
        T: The type of the elements stored in the allocation.
    """

    comptime _InteriorOrigin[origin: Origin] = origin._get_owned_interior[
        "element"
    ]

    var _ptr: Pointer[Self.T, MutUnsafeUntrackedOrigin]
    """The owning pointer to the allocated storage."""

    def __init__(
        out self,
        *,
        unsafe_owned_ptr: Pointer[Self.T, MutUnsafeUntrackedOrigin],
    ):
        """Initializes a `ThinAllocation` that takes ownership of a raw pointer.

        Args:
            unsafe_owned_ptr: The raw pointer to take ownership of. The
                new `ThinAllocation` assumes responsibility for deallocating
                this storage.

        Safety:

        The pointer must own storage that can be released through `dealloc`
        (typically obtained from `alloc`), and no other value may own it.
        Otherwise, destroying the `ThinAllocation` causes a double-free.
        """
        self._ptr = unsafe_owned_ptr

    def unsafe_with_layout[
        alignment: Alignment, //
    ](var self, layout: Layout[Self.T, alignment=alignment]) -> Allocation[
        Self.T, alignment=alignment
    ]:
        """Pairs this `ThinAllocation` with a `Layout` to form an `Allocation`.

        Consumes `self` and bundles it with `layout`, producing an `Allocation`
        that can be passed to `dealloc`.

        Parameters:
            alignment: Byte alignment of the storage, taken from `layout`.

        Args:
            layout: The `Layout` the storage was allocated with.

        Returns:
            An `Allocation` owning this storage together with `layout`.

        Safety:

        The `layout` must exactly match the `Layout` that was passed to `alloc`
        when this storage was originally allocated — both its element count and
        its alignment. A `ThinAllocation` records neither, so nothing checks
        this for you.
        """
        return {_alloc = self^, _layout = layout}

    def unsafe_leak(
        deinit self,
    ) -> Pointer[Self.T, MutUnsafeUntrackedOrigin]:
        """Consumes the `ThinAllocation` and returns its raw owning pointer.

        `ThinAllocation` is an explicitly destroyed type: it is never
        deallocated automatically, and the compiler requires every value to be
        destroyed manually. This method is one such destructor — it consumes the
        handle and returns the raw pointer, which the compiler no longer tracks.
        The caller then owns the storage and must deallocate it manually by
        wrapping the pointer in a `ThinAllocation` with its `Layout` and passing
        that to `dealloc`. Nothing enforces this once the pointer is leaked,
        so failing to do so leaks memory.

        Returns:
            The raw pointer to the allocated storage.
        """
        return self._ptr

    # Forming a view does not change the allocation, so a call through a
    # mutable `ref self` must not invalidate views that already exist.
    def unsafe_ptr[
        origin: Origin,
        address_space: AddressSpace,
        //,
    ](ref[origin, address_space] self) -> Pointer[
        Self.T, Self._InteriorOrigin[origin], address_space=address_space
    ]:
        """Returns a pointer to the allocated storage without consuming `self`.

        The returned pointer borrows from `self` and is in the same address
        space as `self`, so the `ThinAllocation` retains ownership of the
        storage.

        Parameters:
            origin: The origin of `self`. The returned pointer carries an
                interior origin derived from it.
            address_space: The address space of `self`, propagated to the
                returned pointer.

        Returns:
            A pointer to the allocated storage in the given address space.
        """
        return Pointer(
            to=self._ptr.unsafe_address_space_cast[
                address_space
            ]()._get_ref_with_unsafe_interior_origin["element", origin]()
        )

    def write_to(self, mut writer: Some[Writer]):
        """Writes a human-readable representation of this allocation to `writer`.

        Args:
            writer: The writer to write to.
        """
        FormatStruct(writer, "ThinAllocation").params(
            reflect[Self.T].name()
        ).fields(Named("pointer", self._ptr))

    def write_repr_to(self, mut writer: Some[Writer]):
        """Writes a debug representation of this allocation to `writer`.

        Args:
            writer: The writer to write to.
        """
        self.write_to(writer)

    comptime _kgen_niched_field_name = "_ptr".value


def _alloc_bytes(
    layout: Layout[Byte, alignment=_]
) -> Pointer[Byte, MutUnsafeUntrackedOrigin]:
    var pointer = _malloc[Byte](len(layout), alignment=layout.alignment.bytes())
    if unlikely(not pointer):
        abort("alloc failed: returned a null pointer")
    return pointer.unsafe_value()


@inline(.always)
def unsafe_alloc[
    T: AnyType, /
](count: Int, *, alignment: Int = align_of[T]()) -> Pointer[
    T, MutUnsafeUntrackedOrigin
]:
    """Allocates contiguous storage for `count` elements of `T` with
    alignment `alignment`.

    Parameters:
        T: The type of the elements to allocate storage for.

    Args:
        count: Number of elements to allocate.
        alignment: The alignment of the allocation.

    Returns:
        A pointer to the newly allocated uninitialized array.

    Constraints:
        `count` must be positive and `size_of[T]()` must be > 0.

    Safety:

    - The returned memory is uninitialized; reading before writing is undefined.
    - The returned pointer has an empty mutable origin; you must call
      `unsafe_free()` to release it. Do not pass it to `dealloc()`.

    Example:

    ```mojo
    from std.memory.alloc import unsafe_alloc

    var ptr = unsafe_alloc[Int32](4)
    ptr.unsafe_store(0, Int32(42))
    ptr.unsafe_store(1, Int32(7))
    ptr.unsafe_store(2, Int32(9))
    print(ptr.unsafe_load(0), ptr.unsafe_load(1), ptr.unsafe_load(2))
    ptr.unsafe_free()
    ```
    """
    comptime size_of_t = size_of[T]()
    comptime type_name = reflect[T].name()
    debug_assert(
        count >= 0,
        "alloc[",
        type_name,
        "]() count must be non-negative: ",
        Int(count),
    )
    var pointer = _malloc[T](size_of_t * count, alignment=alignment)
    if unlikely(not pointer):
        abort("alloc failed: returned a null pointer")
    return pointer.unsafe_value()


def alloc[
    T: AnyType, /, *, alignment: Alignment = .of[T]()
](layout: Layout[T, alignment=alignment], /) -> Allocation[
    T, alignment=alignment
]:
    """Allocates owned storage for `len(layout)` elements of `T`.

    Returns an `Allocation`, an explicitly destroyed handle that bundles the
    newly allocated storage with its `Layout`. The compiler then enforces that
    the `Allocation` is destroyed on every path — by passing it to `dealloc`,
    or by explicitly leaking it with `unsafe_leak()`.

    The storage is uninitialized: `alloc` doesn't construct any `T`. Initialize
    elements through the `Span[MaybeUninit[T]]` that `Allocation.storage()`
    returns before you read them.

    When `size_of[T]() == 0`, this function returns a sentinel value.

    Parameters:
        T: The type of the elements to allocate storage for.
        alignment: Byte alignment of the allocation, taken from `layout`.

    Args:
        layout: Describes the number of elements in the allocation.

    Returns:
        An `Allocation` owning the newly allocated, uninitialized storage.

    Examples:

    ```mojo
    from std.memory import alloc, dealloc, Layout

    var allocation = alloc(Layout[Int32](length=4))
    var values = allocation.storage().unsafe_init_with(
        lambda (i: Int) -> Int32: Int32(i)
    )
    print(values)  # [0, 1, 2, 3]
    dealloc(allocation^)
    ```
    """
    comptime size_of_t = size_of[T]()

    comptime if size_of_t == 0:
        return ThinAllocation[T](
            unsafe_owned_ptr=Pointer[
                T, MutUnsafeUntrackedOrigin
            ].unsafe_dangling()
        ).unsafe_with_layout(layout)
    else:
        return ThinAllocation[T](
            unsafe_owned_ptr=_alloc_bytes(
                layout.as_byte_layout()
            ).unsafe_bitcast[T]()
        ).unsafe_with_layout(layout)


def dealloc[T: AnyType, /](var allocation: Allocation[T, alignment=_], /):
    """Deallocates the storage owned by an `Allocation`.

    Consumes `allocation` and deallocates its memory. This is the primary way to
    dispose of an `Allocation` produced by `alloc`. To deallocate a bare
    `ThinAllocation`, wrap it in an `Allocation` with its original `Layout`
    first: `dealloc(thin^.unsafe_with_layout(layout))`.

    `dealloc` doesn't deinitialize the elements in the memory. Deinitialize
    every live element first, for example with `unsafe_deinit_elements()` on a
    span over them. Otherwise, each live element leaks whatever it owns.

    Parameters:
        T: The type of the elements in the allocation.

    Args:
        allocation: The `Allocation` to deallocate. It is consumed by this
            call.

    Example:

    ```mojo
    from std.memory import alloc, dealloc, Layout

    var allocation = alloc(Layout[Int64].single())
    dealloc(allocation^)
    ```
    """
    comptime if size_of[T]() == 0:
        _ = allocation^.unsafe_leak()
    else:
        _free(allocation^.unsafe_leak())


struct Layout[T: AnyType, *, alignment: Alignment = .of[T]()](
    Sized, TrivialRegisterPassable, UnsafeNicheable, Writable
):
    """Describes the shape of a memory allocation for elements of type `T`.

    A `Layout` pairs the *length* (element count), held at runtime, with the
    *alignment* of the allocation, carried as a compile-time parameter. Pass a
    `Layout` to `alloc`. The `Allocation` that `alloc` returns keeps the
    `Layout`, so the size and alignment stay with the memory until `dealloc`.

    Parameters:
        T: The element type the layout describes.
        alignment: Byte alignment of the allocation.

    Example:

    ```mojo
    from std.memory import alloc, dealloc, Layout

    # Allocate room for 8 Int32 values with `Int32`'s natural alignment.
    var layout = Layout[Int32](length=8)
    var allocation = alloc(layout)
    # ... use allocation ...
    dealloc(allocation^)

    # Over-align the same storage to a 64-byte boundary.
    var over_aligned = alloc(
        Layout[Int32, alignment = .of_bytes[64]()](length=8)
    )
    dealloc(over_aligned^)
    ```
    """

    var _length: Int

    @inline(.always)
    def __init__(out self, *, length: Int):
        """Initializes a `Layout` describing `length` elements of type `T`.

        Aborts if `length` is negative.

        Args:
            length: Number of elements of type `T` to describe.

        Constraints:
            `alignment` must be no smaller than `align_of[T]()`. `Alignment`
            itself enforces the power-of-two requirement.
        """
        if length < 0:
            abort("Layout: `length` must be >= 0")
        self = Self(_unsafe_unchecked_length=length)

    @inline(.always)
    @doc_hidden
    def __init__(out self, *, _unsafe_unchecked_length: Int):
        """Initializes a `Layout` describing `_unsafe_unchecked_length` elements
        of type `T`, without checking that the length is non-negative.

        Args:
            _unsafe_unchecked_length: Number of elements of type `T` to
                describe.

        Safety:

        `unsafe_unchecked_length` must be non-negative.
        """
        comptime assert (
            Self.alignment.bytes() >= align_of[Self.T]()
        ), "`Layout` alignment must be at least `align_of[T]()`"
        self._length = _unsafe_unchecked_length

    @deprecated("use `Layout(length=...)` instead")
    @inline(.always)
    def __init__(out self, *, count: Int):
        """Initializes a `Layout` describing `count` elements of type `T`.

        Args:
            count: Number of elements of type `T` to describe.
        """
        self = Self(length=count)

    @inline(.always)
    @staticmethod
    def single() -> Self:
        """Creates a `Layout` for exactly one element of type `T`.

        Returns:
            A `Layout` with `length` equal to 1.

        Example:

        ```mojo
        from std.memory import alloc, dealloc, Layout

        var layout = Layout[Int64].single()
        var allocation = alloc(layout)
        allocation.storage()[0].write(0)
        dealloc(allocation^)
        ```
        """
        return Self(length=1)

    @inline(.always)
    def as_byte_layout(self) -> Layout[Byte, alignment=Self.alignment]:
        """Converts this layout to an equivalent byte-level layout.

        Multiplies the element count by `size_of[T]()` to express the same
        allocation in terms of raw bytes, preserving the alignment.

        Returns:
            A `Layout[Byte, alignment=_]` whose `length` is
            `len(self) * size_of[T]()`.
        """
        return {length = self._length * size_of[Self.T]()}

    @inline(.always)
    def __len__(self) -> Int:
        """Returns the number of elements described by this layout.

        Returns:
            The element count passed at construction time.
        """
        return self._length

    @deprecated("use `len(layout)` instead")
    @inline(.always)
    def count(self) -> Int:
        """Returns the number of elements described by this layout.

        Returns:
            The element count passed at construction time.
        """
        return self._length

    def write_to(self, mut writer: Some[Writer]):
        """Writes a human-readable representation of this layout to `writer`.

        Args:
            writer: The writer to write to.
        """
        FormatStruct(writer, "Layout").params(
            reflect[Self.T].name(), Named("alignment", Self.alignment)
        ).fields(Named("length", self._length))

    def write_repr_to(self, mut writer: Some[Writer]):
        """Writes a debug representation of this layout to `writer`.

        Args:
            writer: The writer to write to.
        """
        self.write_to(writer)

    comptime _Niche = _NonNegativeScalarNiche[Self, "_length"]

    @staticmethod
    @inline(.always)
    @doc_hidden
    def niche_count() -> Int:
        return Self._Niche.niche_count()

    @staticmethod
    @inline(.always)
    @doc_hidden
    def write_niche[index: Int](memory: MutPointer[MaybeUninit[Self], _]):
        Self._Niche.write_niche[index](memory)

    @staticmethod
    @inline(.always)
    @doc_hidden
    def classify_niche(memory: ImmPointer[MaybeUninit[Self], _]) -> NicheIndex:
        return Self._Niche.classify_niche(memory)
