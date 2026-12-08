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
"""Implements the Tuple type.

These are Mojo built-ins, so you don't need to import them.
"""

from std.format._utils import (
    write_sequence_to,
    TypeNames,
    FormatStruct,
)
from std.hash.hasher import Hasher
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)

from std.builtin.rebind import downcast
from std.builtin.variadics import TypeList, _MLIR
from std.memory import MaybeUninit
from std.utils._nicheable import (
    NicheIndex,
    NicheStorageTraits,
    UnsafeCustomNicheStorage,
    UnsafeNicheable,
)
from std.utils._visualizers import lldb_formatter_wrapping_type

# ===-----------------------------------------------------------------------===#
# Tuple
# ===-----------------------------------------------------------------------===#

comptime _is_nicheable[T: AnyType]: Bool = conforms_to(T, UnsafeNicheable)
"""True if `T` conforms to `UnsafeNicheable`."""


trait __TupleLike:
    """A fixed sequence of elements, each reached by a compile-time index."""

    comptime __element_types: _MLIR.KGENParamListType[AnyType]
    """The element types, in order."""

    def __getitem_param__[
        idx: Int
    ](ref self) -> ref[origin_of(self)._get_element[idx]] TypeList[
        Trait=AnyType, Self.__element_types
    ]()[idx]:
        """Returns a reference to an element.

        Parameters:
            idx: The element to return.

        Returns:
            A reference to the specified element.
        """
        ...


@lldb_formatter_wrapping_type
struct Tuple[*Ts: AnyType](
    Comparable where Ts.all_conforms_to[Comparable](),
    Copyable where Ts.all_conforms_to[Copyable](),
    Defaultable where Ts.all_conforms_to[Defaultable](),
    Deinitable where Ts.all_conforms_to[Deinitable]() else (
        "Use `deinit_with()` to explicitly destroy a `Tuple` with"
        " non-`Deinitable` elements"
    ),
    Equatable where Ts.all_conforms_to[Equatable](),
    Hashable where Ts.all_conforms_to[Hashable](),
    ImplicitlyCopyable where Ts.all_conforms_to[ImplicitlyCopyable](),
    Movable where Ts.all_conforms_to[Movable](),
    RegisterPassable where Ts.all_conforms_to[RegisterPassable](),
    Sized,
    UnsafeCustomNicheStorage where Ts.length == 1 and conforms_to(
        Ts[0], UnsafeCustomNicheStorage
    ),
    UnsafeNicheable where Ts.any[_is_nicheable](),
    Writable where Ts.all_conforms_to[Writable](),
    __TupleLike,
):
    """The type of a literal tuple expression.

    A tuple consists of zero or more values, separated by commas.

    Parameters:
        Ts: The elements type.
    """

    comptime __unsafe_is_trivially_deinitable = Self.Ts.all[
        is_trivially_deinitable
    ]()
    comptime __unsafe_is_trivially_copyable = Self.Ts.all[
        is_trivially_copyable
    ]()
    comptime __unsafe_is_trivially_movable = Self.Ts.all[is_trivially_movable]()

    @doc_hidden
    comptime __element_types = Self.Ts.values
    """The element types, in order."""

    comptime _mlir_type = __mlir_type[
        `!kgen.struct<:`,
        type_of(Self.Ts.values),
        Self.Ts.values,
        `>`,
    ]

    var _mlir_value: Self._mlir_type
    """The underlying storage for the tuple."""

    @inline(.nodebug)
    def __init__(
        out self,
    ) where Self.Ts.all_conforms_to[Defaultable]():
        """Construct a tuple with default-initialized elements.

        Each element is constructed directly into the tuple's storage, so
        the element types do not need to be `Movable`.

        Constraints:
            All `Ts` must conform to `Defaultable`.
        """
        self = Self(init_with=lambda [i: Int]() -> Self.Ts[i]: Self.Ts[i]())

    @inline(.nodebug)
    def __init__(
        out self, var *args: *Self.Ts
    ) where Self.Ts.all_conforms_to[Movable]():
        """Construct the tuple.

        Args:
            args: Initial values.

        Constraints:
            All `Ts` must be `Movable`, since each argument is moved into the
            tuple's storage. To construct a tuple of non-`Movable` elements,
            use the `init_with` initializer instead.
        """
        # Mark 'self._mlir_value' as being initialized so we can work on it.
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._mlir_value)
        )

        # Move each element into the tuple storage.
        def init_elt[idx: Int](var elt: Self.Ts[idx]) {mut self}:
            Pointer(to=self[idx]).unsafe_write(elt^)

        args^.consume_elements(init_elt)

    @inline(.nodebug)
    def __init__[F: def[idx: Int]() -> Self.Ts[idx]](out self, *, init_with: F):
        """Construct the tuple by initializing each element in place.

        The value returned by `init_with[i]()` is constructed directly into
        the tuple's storage for element `i`, rather than being constructed
        elsewhere and then moved, so the element types do not need to be
        `Movable`. Elements are initialized in index order.

        Parameters:
            F: The type of the initializer closure.

        Args:
            init_with: A function parameterized on each index in
                `[0, len(Ts))`, whose result initializes the element at that
                index.

        Example:

        ```mojo
        struct Pinned(not Movable):
            var value: Int

            def __init__(out self, value: Int):
                self.value = value

        comptime T = Tuple[Pinned, Pinned]
        var t = T(init_with=lambda [i: Int]() -> T.Ts[i]: Pinned(i * 10))
        print(t[0].value, t[1].value)  # 0 10
        ```
        """
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._mlir_value)
        )

        comptime for i in range(Self.__len__()):
            # TODO: We should be able to write this as such once the compile
            # supports these closure conversions:
            # Pointer(to=self[i]).unsafe_write(init_with=Self.Ts[i].__init__)
            __get_address_as_uninit_lvalue(
                Pointer(to=self[i])._get_kgen_pointer()
            ) = init_with[i]()

    def __deinit__(
        deinit self,
    ) where Self.Ts.all_conforms_to[Deinitable]():
        """Destructor that destroys all of the elements.

        Constraints:
            All `Ts` must be `Deinitable`. When any element
            is not, the tuple has no implicit destructor and must be torn down
            with `deinit_with()`.
        """
        # Run the destructor on each member, the destructor of !kgen.struct is
        # trivial and won't do anything.
        comptime for i in range(Self.__len__()):
            Pointer(to=self[i]).unsafe_deinit_pointee()

    def deinit_with[
        F: def[idx: Int](var elt: Self.Ts[idx])
    ](deinit self, deinit_func: F, /):
        """Consume the tuple, deinitializing each element with a closure.

        Use this to tear down a `Tuple` whose elements are not
        `Deinitable`. Elements are visited in index order.

        Parameters:
            F: The type of the deinitializing closure.

        Args:
            deinit_func: A closure called once per element, receiving ownership
                of the element at that index so it can destroy it.
        """
        self^.consume_elements(deinit_func)

    @inline(.nodebug)
    def __init__(
        out self, *, copy: Self
    ) where Self.Ts.all_conforms_to[Copyable]():
        """Copy construct the tuple.

        Args:
            copy: The value to copy from.
        """
        comptime if Self.__unsafe_is_trivially_copyable:
            self._mlir_value = copy._mlir_value
        else:
            self = Self(
                init_with=lambda [i: Int]() -> Self.Ts[i]: copy[i].copy()
            )

    @inline(.nodebug)
    def __init__(
        out self, *, deinit move: Self
    ) where Self.Ts.all_conforms_to[Movable]():
        """Move construct the tuple.

        Args:
            move: The value to move from.
        """
        comptime if Self.__unsafe_is_trivially_movable:
            self._mlir_value = move._mlir_value
        else:
            # Mark '_mlir_value' as being initialized so we can work on it.
            __mlir_op.`lit.ownership.mark_initialized`(
                __get_mvalue_as_litref(self._mlir_value)
            )

            comptime for i in range(Self.__len__()):
                # TODO: We should not use self[i] as this returns a reference
                # to uninitialized memory.
                Pointer(to=self[i]).unsafe_write_move_from(Pointer(to=move[i]))
        # Note: The destructor on `move` is auto-disabled in a moveinit.

    # ===-------------------------------------------------------------------===#
    # UnsafeNicheable
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    comptime NicheStorage: NicheStorageTraits where (
        Self.Ts.length == 1
        and conforms_to(Self.Ts[0], UnsafeCustomNicheStorage)
    ) = downcast[
        Self.Ts[0], UnsafeCustomNicheStorage
    ].NicheStorage
    """The custom niche storage of the tuple's only element.

    A one-element tuple has its element's size and alignment, so a
    niche-optimized container can store it the way it stores the element.

    Constraints:
        The tuple has exactly one element, and that element conforms to
        `UnsafeCustomNicheStorage`.
    """

    @staticmethod
    def _niche_element() -> Int:
        """Returns the index of the element whose niches the tuple uses: the
        element with the most niches, the first one on a tie, or -1 when no
        element is `UnsafeNicheable`."""
        var best = -1
        var best_count = -1
        comptime for i in range(Self.__len__()):
            comptime if conforms_to(Self.Ts[i], UnsafeNicheable):
                var count = downcast[Self.Ts[i], UnsafeNicheable].niche_count()
                if count > best_count:
                    best = i
                    best_count = count
        return best

    @staticmethod
    @inline(.always)
    def _element_memory[
        mut: Bool, origin: Origin[mut=mut], //, idx: Int
    ](memory: Pointer[MaybeUninit[Self], origin]) -> Pointer[
        MaybeUninit[downcast[Self.Ts[idx], UnsafeNicheable]], origin
    ]:
        var storage_kgen_ptr = Pointer(
            to=memory[].unsafe_ptr()[]._mlir_value
        )._get_kgen_pointer()
        var elt_kgen_ptr = __mlir_op.`kgen.struct.gep`[
            index=idx.__mlir_index__(),
            _type=Pointer[Self.Ts[idx]]._mlir_kgen_pointer_type,
        ](storage_kgen_ptr)
        return Pointer[Self.Ts[idx], origin](
            _mlir_value=elt_kgen_ptr
        ).unsafe_bitcast[MaybeUninit[downcast[Self.Ts[idx], UnsafeNicheable]]]()

    @staticmethod
    @inline(.always)
    @doc_hidden
    def niche_count() -> Int where Self.Ts.any[_is_nicheable]():
        """Returns the number of niches of the element with the most niches.

        A tuple uses the niches of one element: the one with the most niches,
        the first one on a tie. The other elements' bytes are left as they
        are.

        Returns:
            The niche count of that element.

        Constraints:
            At least one element conforms to `UnsafeNicheable`.
        """
        comptime idx = Self._niche_element()
        return downcast[Self.Ts[idx], UnsafeNicheable].niche_count()

    @staticmethod
    @inline(.always)
    @doc_hidden
    def write_niche[
        index: Int
    ](memory: MutPointer[MaybeUninit[Self], _]) where Self.Ts.any[
        _is_nicheable
    ]():
        """Writes niche `index` of the element with the most niches.

        Parameters:
            index: The niche to write, in `[0, niche_count())`.

        Args:
            memory: Uninitialized storage for a tuple.

        Constraints:
            At least one element conforms to `UnsafeNicheable`.
        """
        comptime idx = Self._niche_element()
        downcast[Self.Ts[idx], UnsafeNicheable].write_niche[index](
            Self._element_memory[idx](memory)
        )

    @staticmethod
    @inline(.always)
    @doc_hidden
    def classify_niche(
        memory: ImmPointer[MaybeUninit[Self], _]
    ) -> NicheIndex where Self.Ts.any[_is_nicheable]():
        """Classifies the bytes of the element with the most niches.

        Args:
            memory: Storage holding a tuple or one of its niches.

        Returns:
            The niche the element holds, or `NicheIndex.not_a_niche` when the
            storage holds a tuple.

        Constraints:
            At least one element conforms to `UnsafeNicheable`.
        """
        comptime idx = Self._niche_element()
        return downcast[Self.Ts[idx], UnsafeNicheable].classify_niche(
            Self._element_memory[idx](memory)
        )

    @always_inline("builtin")
    @staticmethod
    def __len__() -> Int:
        """Return the number of elements in the tuple.

        Returns:
            The tuple length.
        """
        return Self.Ts.length

    @inline(.nodebug)
    def __len__(self) -> Int:
        """Get the number of elements in the tuple.

        Returns:
            The tuple length.
        """
        return Self.__len__()

    @inline(.nodebug)
    def __getitem_param__[
        idx: Int
    ](ref self) -> ref[origin_of(self)._get_element[idx]] Self.Ts[idx]:
        """Get a reference to an element in the tuple.

        Parameters:
            idx: The element to return.

        Returns:
            A reference to the specified element.
        """
        comptime assert (
            idx >= 0
        ), "negative indexing is not supported, use e.g. `x[len(x) - 1]`"
        comptime assert idx < Self.__len__(), "index is out of bounds"
        # Return a reference to an element at the specified index, propagating
        # mutability of self.
        var storage_kgen_ptr = Pointer(to=self._mlir_value)._get_kgen_pointer()

        # KGenPointer to the element.
        var elt_kgen_ptr = __mlir_op.`kgen.struct.gep`[
            index=idx.__mlir_index__(),
            _type=Pointer[Self.Ts[idx]]._mlir_kgen_pointer_type,
        ](storage_kgen_ptr)
        return Pointer[_, origin_of(self)._get_element[idx]](
            _mlir_value=elt_kgen_ptr
        )[]

    @inline(.nodebug)
    def __contains__[
        T: Equatable
    ](self, value: T) -> Bool where Self.Ts.contains[T]():
        """Return whether the tuple contains the specified value.

        For example:

        ```mojo
        var t = Tuple(True, 1, 2.5)
        if 1 in t:
            print("t contains 1")
        ```

        Args:
            value: The value to search for.

        Parameters:
            T: The type of the value.

        Returns:
            True if the value is in the tuple, False otherwise.

        Constraints:
            `T` must be one of the tuple's element types. A value of any
            other type is never compared against the elements, so the
            result would always be False.
        """

        comptime for i in range(type_of(self).__len__()):
            comptime if Self.Ts[i] == T:
                if rebind[T](self[i]) == value:
                    return True

        return False

    @staticmethod
    def _first_index_of[T: AnyType]() -> Int:
        comptime for i in range(Self.Ts.length):
            comptime if Self.Ts[i] == T:
                return i
        return -1

    @inline(.nodebug)
    def first_of[
        T: AnyType
    ](ref self) -> ref[
        origin_of(self)._get_element[Self._first_index_of[T]()]
    ] T:
        """Get a reference to the first element whose type is `T`.

        The lookup is resolved at compile time, and it is a compile-time error
        if the tuple has no element of type `T`. For example:

        ```mojo
        var t = (String("one"), 2, String("three"))
        t.first_of[String]() += "!"
        print(t.first_of[String]())  # one!
        ```

        Parameters:
            T: The element type to look up.

        Returns:
            A reference to the first element of type `T`, propagating the
            mutability of `self`.
        """
        comptime idx = Self._first_index_of[T]()
        comptime assert idx >= 0, String(
            "the tuple has no element of type: ", reflect[T].name()
        )
        return rebind[T](self[idx])

    @inline(.always)
    def __eq__(
        self, other: Self
    ) -> Bool where Self.Ts.all_conforms_to[Equatable]():
        """Compare this tuple to another tuple using equality comparison.

        Args:
            other: The other tuple to compare against.

        Returns:
            True if this tuple is equal to the other tuple, False otherwise.
        """
        comptime for i in range(type_of(self).__len__()):
            if self[i] != other[i]:
                return False
        return True

    def __hash__[
        H: Hasher
    ](self, mut hasher: H) where Self.Ts.all_conforms_to[Hashable]():
        """Hashes the tuple using the given hasher.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        comptime for i in range(type_of(self).__len__()):
            self[i].__hash__(hasher)

    @inline(.never)
    def _write_tuple_to[
        *, is_repr: Bool
    ](self, mut writer: Some[Writer]) where Self.Ts.all_conforms_to[Writable]():
        """Write this tuple's elements to a writer.

        Parameters:
            is_repr: Whether to use repr formatting for elements.

        Args:
            writer: The writer to write to.
        """

        var self_ptr = Pointer(to=self)

        def elements[i: Int](mut writer: Some[Writer]) {self_ptr}:
            comptime if is_repr:
                self_ptr[][i].write_repr_to(writer)
            else:
                self_ptr[][i].write_to(writer)

        write_sequence_to[size=Self.__len__()](
            writer, elements, open="", close=""
        )

        comptime if Self.__len__() == 1:
            writer.write_string(",")

    @inline(.never)
    def write_to(
        self, mut writer: Some[Writer]
    ) where Self.Ts.all_conforms_to[Writable]():
        """Write this tuple's text representation to a writer.

        Elements are formatted using their `write_to()` representation.
        Single-element tuples include a trailing comma: `(1,)`.

        Args:
            writer: The writer to write to.
        """
        writer.write_string("(")
        self._write_tuple_to[is_repr=False](writer)
        writer.write_string(")")

    @inline(.never)
    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where Self.Ts.all_conforms_to[Writable]():
        """Write this tuple's debug representation to a writer.

        Outputs the type name and parameters followed by elements formatted
        using their `write_repr_to()` representation. For example,
        `Tuple[Int, String](Int(0), 'hello')`.

        Args:
            writer: The writer to write to.
        """

        var self_ptr = Pointer(to=self)

        def fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_tuple_to[is_repr=True](w)

        FormatStruct(writer, "Tuple").params(TypeNames[*Self.Ts]()).fields(
            fields
        )

    @inline(.always)
    def _compare(
        self, other: Self
    ) -> Int where Self.Ts.all_conforms_to[Comparable]():
        comptime for i in range(Self.__len__()):
            if self[i] < other[i]:
                return -1
            if other[i] < self[i]:
                return 1
        return 0

    @inline(.always)
    def __lt__(
        self, other: Self, /
    ) -> Bool where Self.Ts.all_conforms_to[Comparable]():
        """Compare this tuple to another tuple using less than comparison.

        Args:
            other: The other tuple to compare against.

        Returns:
            True if this tuple is less than the other tuple, False otherwise.
        """
        return self._compare(other) < 0

    @inline(.always)
    def __le__(
        self, other: Self, /
    ) -> Bool where Self.Ts.all_conforms_to[Comparable]():
        """Compare this tuple to another tuple using less than or equal to comparison.

        Args:
            other: The other tuple to compare against.

        Returns:
            True if this tuple is less than or equal to the other tuple, False otherwise.
        """
        return self._compare(other) <= 0

    @inline(.always)
    def __gt__(
        self, other: Self, /
    ) -> Bool where Self.Ts.all_conforms_to[Comparable]():
        """Compare this tuple to another tuple using greater than comparison.

        Args:
            other: The other tuple to compare against.

        Returns:
            True if this tuple is greater than the other tuple, False otherwise.
        """

        return self._compare(other) > 0

    @inline(.always)
    def __ge__(
        self, other: Self, /
    ) -> Bool where Self.Ts.all_conforms_to[Comparable]():
        """Compare this tuple to another tuple using greater than or equal to comparison.

        Args:
            other: The other tuple to compare against.

        Returns:
            True if this tuple is greater than or equal to the other tuple, False otherwise.
        """

        return self._compare(other) >= 0

    @inline(.nodebug)
    def reverse(
        deinit self, out result: Tuple[*Self.Ts.reverse()]
    ) where Self.Ts.all_conforms_to[Movable]():
        """Return a new tuple with the elements in reverse order.

        Returns:
            A new tuple with the elements in reverse order.

        Usage:

        ```mojo
        image_coords = Tuple[Int, Int](100, 200) # row-major indexing
        screen_coords = image_coords.reverse() # (col, row) for x,y display
        print(screen_coords[0], screen_coords[1]) # output: 200, 100
        ```
        """
        # Mark 'result' as being initialized so we can work on it.
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(result)
        )

        comptime for i in range(type_of(result).__len__()):
            comptime src_idx = Self.Ts.length - 1 - i
            # Rebind the pointer since the compiler cannot prove the
            # type_of(result[i]) == type_of(self[src_idx])
            rebind[Pointer[type_of(self[src_idx]), origin_of(result)]](
                Pointer(to=result[i])
            ).unsafe_write_move_from(Pointer(to=self[src_idx]))

    @inline(.nodebug)
    def concat[
        *OtherTs: AnyType
    ](
        deinit self,
        deinit other: Tuple[*OtherTs],
        out result: Tuple[*TypeList._Concat[Self.Ts.values, OtherTs.values]()],
    ) where (
        Self.Ts.all_conforms_to[Movable]()
        and OtherTs.all_conforms_to[Movable]()
    ):
        """Return a new tuple that concatenates this tuple with another.

        Args:
            other: The other tuple to concatenate.

        Parameters:
            OtherTs: The types of the elements contained in the other Tuple.

        Returns:
            A new tuple with the concatenated elements.

        Usage:

        ```mojo
        var rgb = Tuple[Int, Int, Int](0xFF, 0xF0, 0x0)
        var rgba = rgb.concat(Tuple[Int](0xFF)) # Adds alpha channel
        print(rgba[0], rgba[1], rgba[2], rgba[3]) # 255 240 0 255
        ```
        """
        # Mark 'result' as being initialized so we can work on it.
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(result)
        )

        comptime self_len = Self.__len__()

        # Destination pointers are rebound for the same reason as in `reverse()`.
        comptime for i in range(self_len):
            rebind[Pointer[type_of(self[i]), origin_of(result)]](
                Pointer(to=result[i])
            ).unsafe_write_move_from(Pointer(to=self[i]))

        comptime for i in range(type_of(other).__len__()):
            rebind[Pointer[type_of(other[i]), origin_of(result)]](
                Pointer(to=result[self_len + i])
            ).unsafe_write_move_from(Pointer(to=other[i]))

    @inline(.nodebug)
    def consume_elements[
        F: def[idx: Int](var elt: Self.Ts[idx])
    ](deinit self, elt_handler: F, /):
        """Consume the tuple by transferring ownership of each element into the
        provided closure one at a time.

        Destructuring assignment such as `a, b = t^` desugars to
        reference-returning subscripts, so it copies each element and cannot
        extract elements whose type is `Movable` but not `ImplicitlyCopyable`.
        `consume_elements` hands each element to `elt_handler` by value instead,
        so a tuple of move-only elements can still be taken apart. Elements are
        visited in index order.

        Parameters:
            F: The type of the element handler closure.

        Args:
            elt_handler: A function called once for each element of the tuple,
                receiving ownership of the element at that index.

        Example:

        `List` is `Movable` but not `ImplicitlyCopyable`, so its elements can
        be moved out of a tuple but not copied out:

        ```mojo
        # Each `List` is moved out of the tuple, one at a time.
        var t = ([1, 2, 3], [4, 5, 6])

        def handler[idx: Int](var elt: t.Ts[idx]):
            print(len(elt))  # prints 3, then 3

        t^.consume_elements(handler)
        ```
        """
        # `deinit self` disables `Tuple.__deinit__`; the underlying `!kgen.struct`
        # destructor is trivial, so moving every element out and letting `self`
        # die leaks nothing.
        comptime for i in range(Self.__len__()):
            var ptr = Pointer(to=self[i])
            elt_handler[i](
                __get_address_as_owned_value(ptr._get_kgen_pointer())
            )
