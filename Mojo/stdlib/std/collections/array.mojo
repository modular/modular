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
"""Provides a fixed-size array implementation with compile-time size checking.

The `Array` type represents a fixed-size sequence of homogeneous elements
where the size is determined at compile time. It provides efficient memory
layout and bounds checking while maintaining type safety.  The `Array`
type is part of the `prelude` module and therefore does not need to be imported
in order to use it.

Examples:

```mojo
# Create an array of 3 integers
var arr = [1, 2, 3]

# Access elements
print(arr[0])  # Prints 1

# Fill with a value
var filled = Array[Int, 5](fill=42)
```
"""


from std.math import max, min, align_down
import std.memory
from std.memory import MutOpaquePointer
from std.builtin.builtin_slice import ContiguousSlice
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.rebind import downcast
from std.collections import check_bounds, check_slice_bounds
import std.format._utils as fmt
from std.reflection import reflect
from std.hash.hasher import Hasher
from std.sys import size_of
from std.memory import (
    MaybeUninit,
    unsafe_forget_deinit,
    unsafe_destroy_n,
    unsafe_uninit_move_n,
    unsafe_uninit_copy_n,
)
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)

# ===-----------------------------------------------------------------------===#
# Array
# ===-----------------------------------------------------------------------===#


def _array_construction_checks[length: Int]():
    """Checks if the properties in `Array` are valid.

    Validity right now is just ensuring the number of elements is > 0.

    Parameters:
        length: The number of elements.
    """
    comptime assert length >= 0, "number of elements in `Array` must be >= 0"


@fieldwise_init
struct _ArrayIter[
    mut: Bool,
    //,
    T: Copyable,
    length: Int,
    origin: Origin[mut=mut],
    forward: Bool = True,
](Copyable, Iterable, IterableOwned, Iterator):
    """Iterator for `Array`.

    Parameters:
        mut: A boolean to indicate if the iterator is mutable.
        T: The type of the elements in the iterator.
        length: The number of elements in the array.
        origin: The origin of the iterator.
        forward: A boolean to indicate if the iterator is forward.
    """

    comptime Element = Self.T

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self

    var index: Int
    var src: Pointer[Array[Self.T, Self.length], Self.origin]

    @inline(.always)
    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        return self.copy()

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(
        mut self,
    ) raises StopIteration -> ref[Self.origin] Self.Element:
        comptime if Self.forward:
            if self.index >= Self.length:
                raise StopIteration()
            self.index += 1
            return self.src[][self.index - 1]
        else:
            if self.index <= 0:
                raise StopIteration()
            self.index -= 1
            return self.src[][self.index]

    @inline(.always)
    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var iter_len: Int

        comptime if Self.forward:
            iter_len = Self.length - self.index
        else:
            iter_len = self.index

        return (iter_len, {iter_len})


struct _ArrayIterOwned[T: Movable & Deinitable, length: Int](
    IterableOwned, Iterator, Movable
):
    """An owning iterator for Array.

    Parameters:
        T: The type of the elements in the array.
        length: The number of elements in the array.
    """

    comptime Element = Self.T
    comptime IteratorOwnedType = Self

    var _array: Array[MaybeUninit[Self.T], Self.length]
    """The array's elements. `__next__` moves out each element it returns, so
    only the slots from `_index` on hold a live `T`."""
    var _index: Int

    def __init__(out self, var array: Array[Self.T, Self.length]):
        """Consume an array and create an iterator over its elements.

        Args:
            array: The array to consume.
        """
        self._array = Array[Self.T, Self.length].uninitialized()
        self._index = 0
        unsafe_uninit_move_n[overlapping=False](
            dest=self._array.unsafe_ptr().unsafe_assume_init(),
            src=array.unsafe_ptr(),
            count=Self.length,
        )

        # SAFETY: Every element was moved out above, so `Array.__deinit__`
        # must not run on `array`.
        unsafe_forget_deinit(array^)

    def __init__(out self, *, deinit move: Self):
        """Moves the elements of `move` that have not been consumed yet.

        Args:
            move: The iterator to move from.
        """
        self._array = Array[Self.T, Self.length].uninitialized()
        self._index = move._index
        unsafe_uninit_move_n[overlapping=False](
            dest=self._array.unsafe_ptr()
            .unsafe_offset(self._index)
            .unsafe_assume_init(),
            src=move._array.unsafe_ptr()
            .unsafe_offset(self._index)
            .unsafe_assume_init(),
            count=Self.length - self._index,
        )

        # SAFETY: The live elements were moved out above, so no slot of
        # `move._array` holds a live `T`.
        unsafe_forget_deinit(move._array^)

    @inline(.always)
    def __deinit__(deinit self):
        # SAFETY: The slots from `_index` on hold the elements that `__next__`
        # has not returned.
        unsafe_destroy_n(
            self._array.unsafe_ptr()
            .unsafe_offset(self._index)
            .unsafe_assume_init(),
            Self.length - self._index,
        )

        # SAFETY: No slot holds a live `T` after the destroy above.
        unsafe_forget_deinit(self._array^)

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        if self._index >= Self.length:
            raise StopIteration()
        self._index += 1
        # SAFETY: The slot at `_index - 1` holds a live `T`, and advancing
        # `_index` past it records that it was moved out.
        return self._array[self._index - 1].unsafe_ptr().unsafe_take_pointee()

    @inline(.always)
    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var remaining = Self.length - self._index
        return (remaining, {remaining})


@stable(since="1.0")
struct Array[T: AnyType, length: Int](
    Comparable where conforms_to(T, Comparable),
    Copyable where conforms_to(T, Copyable),
    Defaultable where conforms_to(T, Defaultable),
    Deinitable where conforms_to(T, Deinitable) else (
        "Use `deinit_with()` to explicitly destroy an `Array` of"
        " non-`Deinitable` elements"
    ),
    DevicePassable where conforms_to(T, DevicePassable) and conforms_to(
        T, Copyable
    ),
    Equatable where conforms_to(T, Equatable),
    Hashable where conforms_to(T, Hashable),
    Iterable,
    # TODO(MOCO-4308): Remove redundant 'Movable' constraint
    IterableOwned where conforms_to(T, Movable & Deinitable),
    Movable where conforms_to(T, Movable),
    Sized,
    Writable where conforms_to(T, Writable),
):
    """A fixed-size sequence of homogeneous elements where size is a constant
    expression.

    Array provides a fixed-size array implementation with compile-time
    size checking. The array size is determined at compile time and cannot be
    changed.

    Parameters:
        T: The type of the elements in the array. May be any type (`AnyType`).
            Move construction (including list-literal construction) requires
            `Movable`; copy and `fill=` construction and iteration additionally
            require `Copyable`; these are enforced via conditional `where`
            clauses.
        length: The number of elements in the array. Must be a positive integer
            constant.

    Examples:

    ```mojo
    # Create array of 3 integers
    var arr = [1, 2, 3]

    # Create array filled with value
    var filled = Array[Int, 5](fill=42)

    # Create array of defaulted elements
    var defaulted = Array[Int, 5]()  # [0, 0, 0, 0, 0]

    # Access elements
    print(arr[0])  # Prints 1
    ```

    Notes:
        When the element type is `Comparable`, `Array` is too and orders
        **lexicographically**: elements compare pairwise and the first differing
        pair decides the result.
    """

    # Exposes the generic parameters so `test_utils.cabi_check` can recover
    # an array field's element type and length from a reflected field type,
    # see `_ArrayMarker` there.
    comptime _CABIElementType: AnyType = Self.T
    comptime _cabi_length: Int = Self.length

    comptime __unsafe_is_trivially_deinitable: Bool = is_trivially_deinitable[
        Self.T
    ]
    comptime __unsafe_is_trivially_copyable: Bool = is_trivially_copyable[
        Self.T
    ]
    comptime __unsafe_is_trivially_movable: Bool = is_trivially_movable[Self.T]

    # Fields
    comptime type = __mlir_type[
        `!pop.array<`, Self.length.__mlir_index__(), `, `, Self.T, `>`
    ]
    """The underlying MLIR array type."""

    var _array: Self.type
    """The underlying storage for the array."""

    comptime _DeviceElementType: AnyType = downcast[
        Self.T.device_type, Movable
    ] if conforms_to(Self.T, DevicePassable) else Self.T
    """The device-side element type: the element's `device_type` when it is
    `DevicePassable`, otherwise the element type itself."""

    comptime device_type: AnyType = Array[Self._DeviceElementType, Self.length]
    """The device-side type for this array.

    Parametric over the elements' device types, so an array of a `DevicePassable`
    element type encodes to the array of converted elements (and collapses to
    `Self` for identity elements)."""

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _ArrayIter[
        downcast[Self.T, Copyable],
        Self.length,
        iterable_origin,
        True,
    ]
    """The iterator type for this array.

    Parameters:
        iterable_mut: Whether the iterable is mutable.
        iterable_origin: The origin of the iterable.
    """

    # TODO(MOCO-4308): Remove redundant 'Movable' constraint
    comptime IteratorOwnedType: Iterator where conforms_to(
        Self.T, Movable & Deinitable
    ) = _ArrayIterOwned[Self.T, Self.length]
    """The owned iterator type for this array."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where conforms_to(Self.T, DevicePassable) and conforms_to(
        Self.T, Copyable
    ):
        """Convert the host type object to a device_type and store it at the
        target address.

        Args:
            encoder: Target specific device type encoder.
            target: The target address to store the device type.
        """
        # Encode element-wise so a `DevicePassable` element runs its own
        # `_to_device_type` conversion rather than being byte-copied wholesale.
        encoder.encode_array(self, target)

    @staticmethod
    def get_type_name() -> String:
        """Gets the name of the host type (the one implementing this trait).

        Returns:
            The host type's name.
        """
        return String(
            "Array[",
            reflect[Self.T].name(),
            ", ",
            Self.length,
            "]",
        )

    # ===------------------------------------------------------------------===#
    # Life cycle methods
    # ===------------------------------------------------------------------===#

    @staticmethod
    @inline(.always)
    def uninitialized[
        address_space: AddressSpace, //
    ](out[address_space] result: Array[MaybeUninit[Self.T], Self.length]):
        """Creates an array of `length` uninitialized `MaybeUninit[T]`
        elements.

        Initialize the elements through a `Span` over the returned array or
        through each `MaybeUninit`, then use `unsafe_assume_init()` on the
        array, a span of it, or a pointer to it, to read them as `T`.

        Parameters:
            address_space: The address space of the array, inferred from the
                variable that receives it.

        Returns:
            An array whose elements are all uninitialized.

        Examples:

        ```mojo
        var storage = Array[Int, 4].uninitialized()
        var squares = Span(storage).unsafe_init_with(
            lambda (i: Int) -> Int: i * i
        )
        print(squares)  # [0, 1, 4, 9]
        ```

        Declare the variable in another address space to put the array there:

        ```mojo
        @__address_space(.shared)
        var scratch = Array[Float32, 256].uninitialized()
        ```
        """
        _array_construction_checks[Self.length]()
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(result)
        )

    @inline(.always)
    def __init__[
        address_space: AddressSpace, //
    ](out[address_space] self, *, uninitialized: Bool):
        """Creates an Array with uninitialized memory.

        Parameters:
            address_space: The address space of the array.

        Args:
            uninitialized: A boolean to indicate if the array should be
                initialized. Always set to `True` (it's not actually used inside
                the constructor).

        Examples:

        ```mojo
        var uninitialized_array = Array[Int, 10](uninitialized=True)
        ```

        Notes:
            This constructor is unsafe and should be used with caution. The
            array elements will be uninitialized and accessing them before
            initialization is undefined behavior.
        """
        _array_construction_checks[Self.length]()
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))

    def __init__(
        out self,
        *,
        var unsafe_assume_initialized: Array[MaybeUninit[Self.T], Self.length],
    ) where conforms_to(Self.T, Movable):
        """Constructs an `Array` from an `Array` of
        `MaybeUninit`.

        Args:
            unsafe_assume_initialized: The array of `MaybeUninit`
                elements. All elements must be initialized.

        Warning:
            This is an unsafe constructor. Only use it if you are certain all
            elements are properly initialized.

        Notes:
            This constructor assumes all elements in the input array are
            initialized. Using uninitialized elements results in undefined
            behavior, even for types that are valid for any bit pattern
            (e.g. `Int` or `Float`).
        """

        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        for i in range(Self.length):
            self.unsafe_ptr().unsafe_offset(i).unsafe_write_move_from(
                unsafe_assume_initialized[i].unsafe_ptr()
            )
        std.memory.unsafe_forget_deinit(unsafe_assume_initialized^)

    @inline(.always)
    def __init__(
        out self,
    ) where conforms_to(Self.T, Defaultable):
        """Constructs an array with each element set to its default value.

        Examples:

        ```mojo
        var arr = Array[Int, 5]()  # [0, 0, 0, 0, 0]
        ```
        """
        _array_construction_checks[Self.length]()
        self = Self(uninitialized=True)
        var ptr = self.unsafe_ptr()
        for i in range(Self.length):
            ptr.unsafe_offset(i).unsafe_write(init_with=lambda (): Self.T())

    @inline(.always)
    def __init__(out self, *, fill: Self.T) where conforms_to(Self.T, Copyable):
        """Constructs an array where each element is initialized to the supplied
        value.

        Args:
            fill: The element value to fill each index with.

        Examples:

        ```mojo
        var filled = Array[Int, 5](fill=42)  # [42, 42, 42, 42, 42]
        ```
        """
        self = Self(fill_with=lambda _i: fill.copy())

    @inline(.always)
    def __init__(out self, *, fill_with_unrolled: Some[def[Int]() -> Self.T]):
        """Constructs an array by calling `fill_with_unrolled[i]()` for each
        index `i`.

        Usually prefer the `fill_with` initializer. `fill_with_unrolled` unrolls
        the entire initialization loop, which on a large array hurts compile
        time and doesn't always lead to the best runtime performance.

        Args:
            fill_with_unrolled: A function parameterized on each index in
                `[0, length)`, whose result is written to that position.

        Examples:

        ```mojo
        var simd = SIMD[.uint32, 4](10, 20, 30, 40)
        var extracted = Array[UInt32, 4](
            fill_with_unrolled=lambda[i: Int]() -> UInt32: simd[i]
        )
        # [10, 20, 30, 40]
        ```
        """
        self = {uninitialized = True}
        var ptr = self.unsafe_ptr()

        comptime for i in range(Self.length):
            ptr.unsafe_offset(i).unsafe_write(
                init_with=lambda () {ref}: fill_with_unrolled[i]()
            )

    @inline(.always)
    def __init__(out self, *, fill_with: Some[def(Int) -> Self.T]):
        """Constructs an array by calling `fill_with(i)` for each index `i`.

        Args:
            fill_with: A function called with each index in `[0, length)`,
                whose result is written to that position.

        Examples:

        ```mojo
        var squares = Array[Int, 5](fill_with=lambda (i: Int) -> Int: i * i)
        # [0, 1, 4, 9, 16]
        ```
        """
        comptime elem_bytes = max(1, size_of[Self.T]())

        # Unrolled stores stop buying throughput past ~256 bytes per batch
        # Sizing in bytes stops a fixed element count from over-unrolling wide
        # elements into LLVM's superlinear loop passes for no gain.
        # The element cap bounds compile time, which scales with count rather
        # than bytes.
        comptime UNROLL_BYTES = 256
        comptime MAX_UNROLL_ELEMENTS = 64
        comptime batch_size = min(
            MAX_UNROLL_ELEMENTS, max(1, UNROLL_BYTES // elem_bytes)
        )
        # A 1 or 2 iteration loop does not earn its setup.
        comptime full_unroll_max = min(MAX_UNROLL_ELEMENTS, 2 * batch_size)

        comptime if Self.length <= full_unroll_max:
            self = {fill_with_unrolled = lambda [i]() {ref}: fill_with(i)}
        else:
            comptime unroll_end = align_down(Self.length, batch_size)

            self = {uninitialized = True}
            var ptr = self.unsafe_ptr()

            # Emitting the loop for `unroll_end == 0` leaves the inlined
            # iterator's line-table marker behind as an irremovable barrier,
            # even though the loop is dead.
            comptime if unroll_end > 0:
                for batch_start in range(0, unroll_end, batch_size):
                    comptime for i in range(batch_size):
                        var idx = batch_start + i
                        ptr.unsafe_write(
                            init_with=lambda () {ref}: fill_with(idx)
                        )
                        ptr = ptr.unsafe_offset(1)

            # Fill the remainder
            comptime for i in range(unroll_end, Self.length):
                ptr.unsafe_write(init_with=lambda () {ref}: fill_with(i))
                ptr = ptr.unsafe_offset(1)

    # TODO: Merge into the non-raising overload above once a call that
    # `raises Never` counts as non-raising. Until then, a merged overload
    # can't run in a comptime initializer, which the `SIMD` shuffles need,
    # and its cleanup on error requires `T: Deinitable` even when `E` is
    # `Never`.
    @inline(.always)
    def __init__[
        E: Movable, //
    ](
        out self, *, fill_with: Some[def(Int) raises E -> Self.T]
    ) raises E where conforms_to(Self.T, Deinitable):
        """Constructs an array by calling `fill_with(i)` for each index `i`,
        where `fill_with` can raise.

        `T` does not need to be `Movable`. If `fill_with` raises, the array
        destroys the elements it already holds and propagates the error.

        Parameters:
            E: The type of error that `fill_with` raises.

        Args:
            fill_with: A function called with each index in `[0, length)`,
                whose result is written to that position.

        Raises:
            E: If `fill_with` raises for any index.

        Examples:

        ```mojo
        def num(i: Int) raises -> Int:
            raise "error"

        try:
            var numbers = Array[Int, 3](fill_with=num)
        except e:
            print(e)  # error
        ```
        """
        self = {uninitialized = True}
        var ptr = self.unsafe_ptr()
        var initialized = 0
        try:
            for i in range(Self.length):
                ptr.unsafe_offset(i).unsafe_write(
                    init_with=lambda () raises E {ref}: fill_with(i)
                )
                initialized += 1
        except e:
            unsafe_destroy_n(ptr, initialized)
            unsafe_forget_deinit(self^)
            raise e^

    def __init__[
        *, __literal_size__: Int
    ](
        out self: Array[Self.T, __literal_size__],
        var *elems: Self.T,
        __list_literal__: NoneType,
    ) where conforms_to(Self.T, Movable):
        """Constructs an array from a variadic list of elements.

        Parameters:
            __literal_size__: Infer the literal size from the list-literal.

        Args:
            elems: The elements to initialize the array with. Must match the
                array size.
            __list_literal__: Tell Mojo to use this method for list literals.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        ```
        """
        self = {uninitialized = True}
        var ptr = self.unsafe_ptr()

        def init_elt(idx: Int, var elt: Self.T) {ptr}:
            ptr.unsafe_offset(idx).unsafe_write(elt^)

        elems^.consume_elements(init_elt)

    @staticmethod
    def _byte_size_favors_field_copy() -> Bool:
        """Returns whether `Self`'s total byte size favors a direct field
        copy over `unsafe_uninit_{copy,move}_n`.

        A field copy wins below ~1024 bytes. Above that, `unsafe_uninit_*_n`
        wins by a growing margin, since it scales with bytes while a field
        copy scales closer to element count once too large for registers.

        Returns:
            `True` if size alone favors a direct field copy.
        """
        comptime TRIVIAL_FAST_PATH_MAX_BYTES = 1024
        return size_of[Self.T]() * Self.length <= TRIVIAL_FAST_PATH_MAX_BYTES

    @stable(since="1.0")
    def __init__(out self, *, copy: Self) where conforms_to(Self.T, Copyable):
        """Copy constructs the array from another array.

        Args:
            copy: The array to copy from.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        var copy = arr.copy()  # Creates new array [1, 2, 3]
        ```
        """
        comptime if is_trivially_copyable[
            Self.T
        ] and Self._byte_size_favors_field_copy():
            self._array = copy._array
        else:
            self = Self(uninitialized=True)
            unsafe_uninit_copy_n[overlapping=False](
                dest=self.unsafe_ptr(), src=copy.unsafe_ptr(), count=Self.length
            )

    @stable(since="1.0")
    def __init__(
        out self, *, deinit move: Self
    ) where conforms_to(Self.T, Movable):
        """Move constructs the array from another array.

        Args:
            move: The array to move from.

        Notes:
            Moves the elements from the source array into this array.
        """
        comptime if is_trivially_movable[
            Self.T
        ] and Self._byte_size_favors_field_copy():
            self._array = move._array
        else:
            self = Self(uninitialized=True)
            unsafe_uninit_move_n[overlapping=False](
                dest=self.unsafe_ptr(),
                src=move.unsafe_ptr(),
                count=Self.length,
            )

    @stable(since="1.0")
    def __deinit__(
        deinit self,
    ) where conforms_to(Self.T, Deinitable):
        """Destroys the array's elements."""
        Span(self).unsafe_deinit_elements()

    def deinit_with(deinit self, deinit_func: Some[def(var Self.T)], /):
        """Consumes this array and deinitializes its elements using the provided
        closure.

        This can be used to deinitialize an `Array` of
        non-`Deinitable` values.

        Args:
            deinit_func: The deinitializing closure called on each array
                element.
        """
        for idx in range(Self.length):
            # TODO(MOCO-4111): `deinit_func` cannot convert to
            # `Pointer.unsafe_deinit_pointee_with` since `Pointer` is
            # bound on `T: AnyType` but `Array` has `T: Movable`.
            deinit_func(
                __unsafe_assume_referent_lifetime[
                    __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
                ](self.unsafe_ptr().unsafe_offset(idx)._mlir_value)
            )

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_assume_init[
        U: Movable
    ](
        deinit self: Array[MaybeUninit[U], Self.length],
        out result: Array[U, Self.length],
    ):
        """Consumes this array of `MaybeUninit[U]` and returns its elements as
        an array of `U`.

        The array moves as a whole, so for a trivially movable `U` this is a
        single copy of its bytes.

        Parameters:
            U: The type held by this array's `MaybeUninit` elements.

        Returns:
            An array of `U` holding the elements of this array.

        Safety:

        - Every element must hold a live `U`. Using an element that was never
          initialized is undefined behavior.

        Examples:

        ```mojo
        var storage = Array[String, 2].uninitialized()
        storage[0].unsafe_write("hello")
        storage[1].unsafe_write("world")

        # SAFETY: both elements were written above.
        var words = storage^.unsafe_assume_init()
        print(words[0], words[1])  # hello world
        ```
        """
        # SAFETY: `MaybeUninit[U]` has the layout of `U`, and the caller
        # guarantees every element holds a live `U`. `self` is `deinit`, so
        # nothing destroys the elements again after the take.
        result = (
            Pointer(to=self)
            .unsafe_bitcast[Array[U, Self.length]]()
            .unsafe_take_pointee()
        )

    # ===------------------------------------------------------------------===#
    # Operator dunders
    # ===------------------------------------------------------------------===#

    @stable(since="1.0")
    @inline(.always)
    def __getitem__[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self, idx: Int, /) -> ref[
        origin, address_space
    ] Self.T:
        """Gets a reference to the element at the given index.

        Subscripting calls this method: `arr[3]` invokes `arr.__getitem__(3)`.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.

        Args:
            idx: The index to access (0 to len-1).

        Returns:
            A reference to the element at the specified index.

        Examples:

        ```mojo
        var arr = [10, 20, 30]
        var total = 0
        # The index can be computed at run time.
        for i in range(len(arr)):
            total += arr[i]
        print(total)  # 60
        ```

        Notes:
            This method provides array-style indexing access to elements in the
            Array. The index is bounds-checked at runtime.
        """
        check_bounds(idx, length=Self.length)
        return self._unchecked_get(idx)

    @inline(.always)
    def __getitem__[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self, idx: Some[Indexer]) -> ref[
        origin, address_space
    ] Self.T:
        """Gets a reference to the element at the given index.

        Subscripting calls this method: `arr[3]` invokes `arr.__getitem__(3)`.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.

        Args:
            idx: The index to access (0 to len-1).

        Returns:
            A reference to the element at the specified index.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(arr[0])            # Prints 1 - first element
        print(arr[1])            # Prints 2 - second element
        print(arr[len(arr) - 1]) # Prints 3 - last element
        ```

        Notes:
            This method provides array-style indexing access to elements in the
            Array. The index is bounds-checked at runtime.
        """
        check_bounds(index(idx), length=Self.length)
        return self._unchecked_get(idx)

    @inline(.always)
    def __getitem__(
        ref self, slice: ContiguousSlice, /
    ) -> Span[Self.T, origin_of(self)]:
        """Gets a span over the elements at the specified slice positions.

        Subscripting calls this method: `arr[1:5]` is `arr.__getitem__()`.

        Aborts if `slice`'s start or end index is out of bounds (valid range is
        `0` to `len(self)`, inclusive). Negative indices are not supported:
        they abort when bounds checking is enabled (the default on CPU) and
        cause undefined behavior otherwise.

        Args:
            slice: The slice specifying the range of elements.

        Returns:
            A span over the specified slice of the array.

        Examples:

        ```mojo
        var arr = [1, 2, 3, 4]
        var middle = arr[1:3]
        print(middle[0], middle[1])  # Prints 2 3
        ```
        """
        var start, end = check_slice_bounds(slice, len(self))
        return {
            unsafe_ptr = self.unsafe_ptr().unsafe_offset(start),
            length = end - start,
        }

    @stable(since="1.0")
    @inline(.always)
    def __getitem_param__[
        origin: Origin, address_space: AddressSpace, //, idx: Int, /
    ](ref[origin, address_space] self) -> ref[
        origin._get_element[idx], address_space
    ] Self.T:
        """Gets a reference to the element at the given index with compile-time
        bounds checking.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.
            idx: The compile-time constant index to access (0 to len-1).

        Returns:
            A reference to the element at the specified index.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(arr[0])            # Prints 1 - first element
        print(arr[1])            # Prints 2 - second element
        print(arr[len(arr) - 1]) # Prints 3 - last element
        ```

        Notes:
            This overload provides array-style indexing with compile-time bounds
            checking. The index must be a compile-time constant value.
        """
        comptime assert (
            index(idx) >= 0
        ), "negative indexing is not supported, use e.g. `x[len(x) - 1]`"
        comptime assert index(idx) < Self.length, "index is out of bounds"
        return Pointer(to=self._unchecked_get(idx)).unsafe_origin_cast[
            origin._get_element[idx]
        ]()[]

    @inline(.always)
    def __getitem_param__[
        origin: Origin,
        address_space: AddressSpace,
        //,
        idx: Some[Indexer & Deinitable],
    ](ref[origin, address_space] self) -> ref[
        origin._get_element[index(idx)], address_space
    ] Self.T:
        """Gets a reference to the element at the given index with compile-time
        bounds checking.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.
            idx: The compile-time constant index to access (0 to len-1).

        Returns:
            A reference to the element at the specified index.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(arr[0])            # Prints 1 - first element
        print(arr[1])            # Prints 2 - second element
        print(arr[len(arr) - 1]) # Prints 3 - last element
        ```

        Notes:
            This overload provides array-style indexing with compile-time bounds
            checking. The index must be a compile-time constant value.
        """
        # Can't construct a String here with the index for the error message, as
        # it causes infinite cycles in gpu compilation tests
        comptime assert (
            index(idx) >= 0
        ), "negative indexing is not supported, use e.g. `x[len(x) - 1]`"
        comptime assert index(idx) < Self.length, "index is out of bounds"
        return Pointer(
            to=self._unchecked_get(materialize[idx]())
        ).unsafe_origin_cast[origin._get_element[index(idx)]]()[]

    @inline(.always)
    def _unchecked_get[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self, idx: Some[Indexer]) -> ref[
        origin, address_space
    ] Self.T:
        var ptr = Pointer(to=self._array).unsafe_bitcast[Self.T]()
        return ptr.unsafe_offset(index(idx))[]

    @inline(.always)
    def concat(
        deinit self,
        deinit rhs: Array[Self.T, _],
        out result: Array[Self.T, Self.length + rhs.length],
    ) where conforms_to(Self.T, Movable):
        """Concatenates this array with another array.

        Both arrays are consumed and their elements are moved into the
        result.

        Args:
            rhs: The array whose elements follow this array's elements in
                the result.

        Returns:
            An array of length `Self.length + rhs.length` containing the
            elements of `self` followed by the elements of `rhs`.

        Examples:

        ```mojo
        var a = [1, 2]
        var b = [3, 4, 5]
        var c = a^.concat(b^)  # [1, 2, 3, 4, 5]
        ```
        """
        result = {uninitialized = True}
        unsafe_uninit_move_n[overlapping=False](
            dest=result.unsafe_ptr(), src=self.unsafe_ptr(), count=Self.length
        )
        unsafe_uninit_move_n[overlapping=False](
            dest=result.unsafe_ptr().unsafe_offset(Self.length),
            src=rhs.unsafe_ptr(),
            count=rhs.length,
        )

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __len__(self) -> Int:
        """Returns the length of the array.

        Returns:
            The size of the array as an Int.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(len(arr))  # Prints 3
        ```

        Notes:
            The length is a compile-time constant value determined by the
            `length` parameter used when creating the array.
        """
        return Self.length

    @stable(since="1.0")
    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T, Equatable):
        """Compares two arrays for equality.

        Args:
            other: The other array to compare against.

        Returns:
            True if all elements are equal, False otherwise.
        """
        # Not a `comptime for` as we can just rely on LLVM unrolling to its
        # own budget. `comptime for` forces large arrays to be fully
        # unrolled, which can be a performance hit.
        for i in range(Self.length):
            if self.unsafe_get(i) != other.unsafe_get(i):
                return False
        return True

    @stable(since="1.0")
    def __ne__(self, other: Self) -> Bool where conforms_to(Self.T, Equatable):
        """Compares two arrays for inequality.

        Args:
            other: The other array to compare against.

        Returns:
            True if any elements are not equal, False otherwise.
        """
        for i in range(Self.length):
            if self.unsafe_get(i) != other.unsafe_get(i):
                return True
        return False

    @inline(.always)
    def _compare(
        self, other: Self
    ) -> Int where conforms_to(Self.T, Comparable):
        """Lexicographically three-way compares this array to another.

        Both arrays share the same compile-time `length`, so the comparison
        walks the elements pairwise and the first differing pair decides the
        result.

        Args:
            other: The other array to compare against.

        Returns:
            A negative value if `self` sorts before `other`, zero if they are
            equal, and a positive value if `self` sorts after `other`.
        """
        for i in range(Self.length):
            if self.unsafe_get(i) < other.unsafe_get(i):
                return -1
            if other.unsafe_get(i) < self.unsafe_get(i):
                return 1
        return 0

    @inline(.always)
    def __lt__(self, other: Self) -> Bool where conforms_to(Self.T, Comparable):
        """Compares two arrays lexicographically for less-than ordering.

        Args:
            other: The other array to compare against.

        Returns:
            True if `self` sorts before `other` lexicographically, comparing
            elements pairwise so the first differing pair decides the result.
        """
        return self._compare(other) < 0

    @inline(.always)
    def __le__(self, other: Self) -> Bool where conforms_to(Self.T, Comparable):
        """Compares two arrays lexicographically for less-than-or-equal
        ordering.

        Args:
            other: The other array to compare against.

        Returns:
            True if `self` sorts before or equal to `other` lexicographically.
        """
        return self._compare(other) <= 0

    @inline(.always)
    def __gt__(self, other: Self) -> Bool where conforms_to(Self.T, Comparable):
        """Compares two arrays lexicographically for greater-than ordering.

        Args:
            other: The other array to compare against.

        Returns:
            True if `self` sorts after `other` lexicographically, comparing
            elements pairwise so the first differing pair decides the result.
        """
        return self._compare(other) > 0

    @inline(.always)
    def __ge__(self, other: Self) -> Bool where conforms_to(Self.T, Comparable):
        """Compares two arrays lexicographically for greater-than-or-equal
        ordering.

        Args:
            other: The other array to compare against.

        Returns:
            True if `self` sorts after or equal to `other` lexicographically.
        """
        return self._compare(other) >= 0

    @stable(since="1.3")
    def __hash__[
        H: Hasher
    ](self, mut hasher: H) where conforms_to(Self.T, Hashable):
        """Hashes the elements of the array using the given hasher.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        for i in range(Self.length):
            self.unsafe_get(i).__hash__(hasher)

    # ===------------------------------------------------------------------===#
    # Methods
    # ===------------------------------------------------------------------===#

    @inline(.always)
    def unsafe_get[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self, idx: Some[Indexer]) -> ref[
        origin, address_space
    ] Self.T:
        """Gets a reference to an element without bounds checking.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.

        Args:
            idx: The index of the element to get. Must be non-negative and in
                bounds. Using an invalid index will cause undefined behavior.

        Returns:
            A reference to the element at the given index.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(arr.unsafe_get(0))  # Prints 1
        ```

        Warning:
            This is an unsafe method. No bounds checking is performed.
            Using an invalid index will cause undefined behavior.
            Negative indices are not supported.

        Notes:
            This is an unsafe method that skips bounds checking for performance.
            Users should prefer `__getitem__` instead for safety.
        """
        check_bounds[cpu_default=False](index(idx), length=Self.length)
        return self._unchecked_get(idx)

    @inline(.always)
    @stable(since="1.0")
    def unsafe_ptr[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self) -> Pointer[
        Self.T, origin, address_space=address_space
    ]:
        """Gets an unsafe pointer to the underlying array storage.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.

        Returns:
            A `Pointer` to the underlying array storage. The pointer's
            mutability matches that of the array reference.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        var ptr = arr.unsafe_ptr()
        print(ptr[0])  # Prints 1
        ```

        Warning:
            This is an unsafe method. The returned pointer:
            - Becomes invalid if the array is moved
            - Must not be used to access memory outside array bounds
            - Must be refreshed after any operation that could move the array

        Notes:
            Returns a raw pointer to the array's memory that can be used for
            direct memory access. The pointer inherits mutability from the array
            reference.
        """
        return (
            Pointer(to=self._array)
            .unsafe_bitcast[Self.T]()
            .unsafe_origin_cast[origin]()
        )

    @inline(.always)
    def ptr[
        origin: Origin, address_space: AddressSpace, //
    ](ref[origin, address_space] self) -> Pointer[
        Self.T, origin, address_space=address_space
    ] where (Self.length > 0) else "`ptr()` requires a non-empty `Array`":
        """Gets a pointer to the first element of the array.

        Unlike `unsafe_ptr()`, this requires the array to have at least one
        element, so the returned pointer always points to a live element and
        dereferencing it is safe.

        Parameters:
            origin: The origin of the reference to self.
            address_space: The address space of the array.

        Returns:
            A `Pointer` to the first element, in the same address space as the
            array. The pointer's mutability matches that of the array
            reference.

        Constraints:
            The array must have at least one element.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        var ptr = arr.ptr()
        ptr[] = 10
        print(arr[0])  # Prints 10
        ```
        """
        return self.unsafe_ptr()

    @inline(.always)
    @stable(since="1.0")
    def __contains__(
        self, value: Self.T
    ) -> Bool where conforms_to(Self.T, Equatable):
        """Tests if a value is present in the array using the `in` operator.

        Args:
            value: The value to search for.

        Returns:
            True if the value is found in any position in the array, False
            otherwise.

        Examples:

        ```mojo
        var arr = [1, 2, 3]
        print(3 in arr)  # Prints True - value exists
        print(4 in arr)  # Prints False - value not found
        ```

        Notes:
            This method enables using the `in` operator to check if a value
            exists in the array. It performs a linear search comparing each
            element for equality with the given value. The element type must
            implement the `Equatable` trait to support equality comparison.
        """
        for i in range(Self.length):
            if self[i] == value:
                return True
        return False

    @inline(.always)
    @stable(since="1.0")
    @__allow_legacy_custom_self_type
    def __contains__[
        dtype: DType, //
    ](self: Array[Scalar[dtype], Self.length], value: Scalar[dtype]) -> Bool:
        """Tests if a value is present in the array using the `in` operator.

        Parameters:
            dtype: The DType of the array's scalars.

        Args:
            value: The value to search for.

        Returns:
            True if the value is found in any position in the array, False
            otherwise.

        Examples:

        ```mojo
        var arr: Array[Int32, 3] = [1, 2, 3]
        print(Int32(3) in arr)  # Prints True
        ```
        """
        return value in Span(self)

    # ===-------------------------------------------------------------------===#
    # String representation
    # ===-------------------------------------------------------------------===#

    def _write_self_to[
        f: def(Self.T, mut Some[Writer]) thin
    ](self, mut writer: Some[Writer]) where conforms_to(Self.T, Writable):
        var index = 0

        var self_ptr = Pointer(to=self)

        def iterate(
            mut w: Some[Writer],
        ) raises StopIteration {mut index, self_ptr}:
            if index >= Self.length:
                raise StopIteration()
            f(self_ptr[].unsafe_get(index), w)
            index += 1

        fmt.write_sequence_to(writer, iterate)
        _ = index

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the Array representation to a Writer.

        Args:
            writer: The object to write to.
        """
        self._write_self_to[f=fmt.write_to[Self.T]](writer)

    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the repr representation of this Array to a Writer.

        Args:
            writer: The object to write to.
        """

        var self_ptr = Pointer(to=self)

        def write_fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_self_to[f=fmt.write_repr_to[Self.T]](w)

        fmt.FormatStruct(writer, "Array").params(
            fmt.TypeNames[Self.T](),
            Self.length,
        ).fields(write_fields)

    # TODO(MOCO-4308): Remove redundant 'Movable' constraint
    def __iter__(
        var self,
    ) -> Self.IteratorOwnedType where conforms_to(Self.T, Movable & Deinitable):
        """Consume the array and return an iterator over its elements.

        Returns:
            An iterator that owns the array's elements.
        """
        return Self.IteratorOwnedType(self^)

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        """Iterates over elements of the array, returning immutable references.

        Returns:
            An iterator of immutable references to the array elements.
        """
        # TODO(MSTDL-2390): Remove `Copyable` constraint once we have better iter traits.
        comptime assert conforms_to(
            Self.T, Copyable
        ), "Array iteration requires the element to be `Copyable`."
        return {0, Pointer(to=self)}

    # TODO(MSTDL-2390): Remove `Copyable` constraint once we have better iter traits.
    def __reversed__(
        ref self,
    ) -> _ArrayIter[
        Self.T,
        Self.length,
        origin_of(self),
        False,
    ] where conforms_to(Self.T, Copyable):
        """Iterates over elements of the array in reverse order, returning
        immutable references.

        Returns:
            An iterator of immutable references to the array elements in reverse
            order.
        """
        return _ArrayIter[forward=False](
            Self.length,
            Pointer(to=self),
        )

    @inline(.always)
    def repeat[
        n: Int
    ](
        deinit self,
        out result: Array[Self.T, Self.length * n],
    ) where (
        conforms_to(Self.T, Copyable) and (n > 0)
    ) else "`Array * n` requires n > 0":
        """Repeats this array's elements the given number of times.


        Parameters:
            n: The number of repetitions. Must be greater than 0.

        Returns:
            An array of length `Self.length * rhs` containing the elements
            of `self` repeated `rhs` times.

        Examples:

        ```mojo
        var a = [1, 2].repeat[3]()  # Array[Int, 6](1, 2, 1, 2, 1, 2)
        ```
        """
        result = {uninitialized = True}
        for rep in range(n - 1):
            unsafe_uninit_copy_n[overlapping=False](
                dest=result.unsafe_ptr().unsafe_offset(rep * Self.length),
                src=self.unsafe_ptr(),
                count=Self.length,
            )
        unsafe_uninit_move_n[overlapping=False](
            dest=result.unsafe_ptr().unsafe_offset((n - 1) * Self.length),
            src=self.unsafe_ptr(),
            count=Self.length,
        )
