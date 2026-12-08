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
"""Implements StaticTuple, a statically-sized uniform container.

You can import these APIs from the `utils` package. For example:

```mojo
from std.utils import StaticTuple
```
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.rebind import downcast
import std.format._utils as fmt
from std.reflection import reflect
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)

# ===-----------------------------------------------------------------------===#
# StaticTuple
# ===-----------------------------------------------------------------------===#

comptime _StaticTupleTraits = ImplicitlyCopyable & Deinitable & RegisterPassable
"""The required trait conformances for a StaticTuple's element type."""


def _static_tuple_construction_checks[T: _StaticTupleTraits, size: Int]():
    """Checks if the properties in `StaticTuple` are valid.

    Validity right now is just ensuring the number of elements is > 0.

    Parameters:
      T: The StaticTuple's element type.
      size: The number of elements.
    """
    comptime assert (
        is_trivially_movable[T]
        and is_trivially_copyable[T]
        and is_trivially_deinitable[T]
    ), String(
        (
            "`StaticTuple` element type must have a trivial move/copy"
            " constructor and destructor: "
        ),
        reflect[T].name(),
    )
    comptime assert (
        size >= 0
    ), "number of elements in `StaticTuple` must be >= 0"


@__transparent_wrapper
struct StaticTuple[T: _StaticTupleTraits, size: Int](
    Defaultable,
    DevicePassable,
    Sized,
    TrivialRegisterPassable,
    Writable where conforms_to(T, Writable),
):
    """A statically sized tuple type which contains elements of homogeneous types.

    Parameters:
        T: The type of the elements in the tuple.
        size: The size of the tuple.
    """

    @doc_hidden
    @deprecated(use=T)
    comptime element_type = Self.T
    """Alias for `T`."""

    comptime _mlir_type = __mlir_type[
        `!pop.array<`, Self.size.__mlir_index__(), `, `, Self.T, `>`
    ]

    comptime _DeviceElementType: _StaticTupleTraits = downcast[
        Self.T.device_type,
        _StaticTupleTraits,
    ] if conforms_to(Self.T, DevicePassable) else Self.T
    """The device-side element type: the element's `device_type` when it is
    `DevicePassable`, otherwise the element type itself."""

    comptime device_type: AnyType = StaticTuple[
        Self._DeviceElementType, Self.size
    ]
    """The device-side type for this `StaticTuple`.

    Parametric over the elements' device types, so a tuple of a `DevicePassable`
    element type encodes to the array of converted elements (and collapses to
    `Self` for identity elements)."""

    var _mlir_value: Self._mlir_type
    """The underlying storage for the static tuple."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        # Encode element-wise so a `DevicePassable` element runs its own
        # `_to_device_type` conversion rather than being byte-copied wholesale.
        encoder.encode_static_tuple(self, target)

    @staticmethod
    def get_type_name() -> String:
        """Get the human-readable type name for this `StaticTuple`.

        Returns:
            A string representation of the type, e.g. "StaticTuple[Int, 3]".
        """
        return String(
            "StaticTuple[",
            reflect[Self.T].name(),
            ", ",
            Self.size,
            "]",
        )

    @inline(.always)
    def __init__(out self):
        """Constructs an empty (undefined) tuple."""
        _static_tuple_construction_checks[Self.T, Self.size]()
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))

    @inline(.always)
    def __init__(out self, *, mlir_value: Self._mlir_type):
        """Constructs from an array type.

        Args:
            mlir_value: Underlying MLIR array type.
        """
        _static_tuple_construction_checks[Self.T, Self.size]()
        self._mlir_value = mlir_value

    @inline(.always)
    def __init__(out self, *, fill: Self.T):
        """Constructs a static tuple given a fill value.

        Args:
            fill: The value to fill the tuple with.
        """
        _static_tuple_construction_checks[Self.T, Self.size]()
        self._mlir_value = __mlir_op.`pop.array.repeat`[
            _type=__mlir_type[
                `!pop.array<`,
                Self.size.__mlir_index__(),
                `, `,
                Self.T,
                `>`,
            ]
        ](fill)

    @inline(.always)
    def __init__(out self, *elems: Self.T):
        """Constructs a static tuple given a set of arguments.

        Args:
            elems: The element types.
        """
        _static_tuple_construction_checks[Self.T, Self.size]()
        if len(elems) == 1:
            return Self(fill=elems[0])

        assert Self.size == len(elems), "mismatch in the number of elements"
        self = Self()
        comptime for idx in range(Self.size):
            self[idx] = elems[idx]

    @inline(.always)
    def __init__[*values: Self.T](out self):
        """Creates a tuple constant using the specified values.

        Parameters:
            values: The list of values.
        """
        _static_tuple_construction_checks[Self.T, Self.size]()

        comptime num_values = values.length
        if num_values == 1:
            return Self(fill=values[0])

        comptime assert (
            Self.size == num_values
        ), "mismatch in the number of elements"
        self = Self()
        comptime for idx in range(Self.size):
            self[idx] = values[idx]

    @inline(.nodebug)
    def __len__(self) -> Int:
        """Returns the length of the array. This is a known constant value.

        Returns:
            The size of the list.
        """
        return Self.size

    @inline(.nodebug)
    def __getitem__[I: Indexer, //](self, idx: I) -> Self.T:
        """Returns the value of the tuple at the given dynamic index.

        Parameters:
            I: A type that can be used as an index.

        Args:
            idx: The index into the tuple.

        Returns:
            The value at the specified position.
        """
        assert Self.size > index(idx), "index must be within bounds"
        return self._unsafe_ref(index(idx))

    @inline(.nodebug)
    def __setitem__[I: Indexer, //](mut self, idx: I, val: Self.T):
        """Stores a single value into the tuple at the specified dynamic index.

        Parameters:
            I: A type that can be used as an index.

        Args:
            idx: The index into the tuple.
            val: The value to store.
        """
        assert Self.size > index(idx), "index must be within bounds"
        self._unsafe_ref(index(idx)) = val

    @inline(.nodebug)
    def get[index: Int](self) -> Self.T:
        """Returns the value of the tuple at the given index.

        Parameters:
            index: The index into the tuple.

        Returns:
            The value at the specified position.
        """
        comptime assert index < Self.size
        var val = __mlir_op.`pop.array.get`[
            _type=Self.T,
            index=index.__mlir_index__(),
        ](self._mlir_value)
        return val

    @inline(.nodebug)
    def _unsafe_ref(ref self, idx: Int) -> ref[self] Self.T:
        var ptr = __mlir_op.`pop.array.gep`(
            Pointer(to=self._mlir_value)._get_kgen_pointer(),
            idx._mlir_value,
        )
        return Pointer[origin=origin_of(self)](kgen_pointer=ptr)[]

    @inline(.nodebug)
    def _replace[idx: Int](self, val: Self.T) -> Self:
        """Replaces the value at the specified index.

        Parameters:
            idx: The index into the tuple.

        Args:
            val: The value to store.

        Returns:
            A new tuple with the specified element value replaced.
        """
        comptime assert idx < Self.size

        var array = __mlir_op.`pop.array.replace`[
            _type=__mlir_type[
                `!pop.array<`,
                Self.size.__mlir_index__(),
                `, `,
                Self.T,
                `>`,
            ],
            index=idx.__mlir_index__(),
        ](val, self._mlir_value)

        return Self(mlir_value=array)

    @inline(.always)
    def __eq__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Equatable & TrivialRegisterPassable):
        """Returns `True` if all elements are equal.

        Args:
            other: The tuple to compare with.

        Returns:
            True if all corresponding elements are equal.
        """
        # TODO(MOCO-4667): Compare `self[i] != other[i]` directly once a
        # subscript result used as an operand keeps the `where` refinement.
        comptime for i in range(Self.size):
            var lhs = self[i]
            var rhs = other[i]
            if lhs != rhs:
                return False
        return True

    @inline(.always)
    def __ne__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Equatable & TrivialRegisterPassable):
        """Returns `True` if any element differs.

        Args:
            other: The tuple to compare with.

        Returns:
            True if any corresponding elements differ.
        """
        return not (self == other)

    @inline(.always)
    def __lt__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Comparable & TrivialRegisterPassable):
        """Returns `True` if `self` is lexicographically less than `other`.

        Args:
            other: The tuple to compare with.

        Returns:
            True if `self` is lexicographically less than `other`.
        """
        # TODO(MOCO-4667): Compare `self[i] < other[i]` directly once a
        # subscript result used as an operand keeps the `where` refinement.
        comptime for i in range(Self.size):
            var lhs = self[i]
            var rhs = other[i]
            if lhs < rhs:
                return True
            if lhs != rhs:
                return False
        return False

    @inline(.always)
    def __le__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Comparable & TrivialRegisterPassable):
        """Returns `True` if `self` is lexicographically less than or equal to
        `other`.

        Args:
            other: The tuple to compare with.

        Returns:
            True if `self` is lexicographically less than or equal to `other`.
        """
        return not (other < self)

    @inline(.always)
    def __gt__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Comparable & TrivialRegisterPassable):
        """Returns `True` if `self` is lexicographically greater than `other`.

        Args:
            other: The tuple to compare with.

        Returns:
            True if `self` is lexicographically greater than `other`.
        """
        return other < self

    @inline(.always)
    def __ge__(
        self, other: Self
    ) -> Bool where conforms_to(Self.T, Comparable & TrivialRegisterPassable):
        """Returns `True` if `self` is lexicographically greater than or equal
        to `other`.

        Args:
            other: The tuple to compare with.

        Returns:
            True if `self` is lexicographically greater than or equal to
            `other`.
        """
        return not (self < other)

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the elements in parentheses, such as `(1, 2, 3)`.

        Args:
            writer: The writer to write to.
        """
        self._write_elements_to[f=fmt.write_to[Self.T]](
            writer, open="(", close=")"
        )

    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the type and the elements' representations, such as
        `StaticTuple[SIMD[DType.int, 1], 2](Int(1), Int(2))`.

        Args:
            writer: The writer to write to.
        """
        var self_ptr = Pointer(to=self)

        def write_fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_elements_to[f=fmt.write_repr_to[Self.T]](
                w, open="", close=""
            )

        fmt.FormatStruct(writer, "StaticTuple").params(
            fmt.TypeNames[Self.T](),
            Self.size,
        ).fields(write_fields)

    def _write_elements_to[
        f: def(Self.T, mut Some[Writer]) thin
    ](
        self,
        mut writer: Some[Writer],
        *,
        open: StaticString,
        close: StaticString,
    ) where conforms_to(Self.T, Writable):
        var self_ptr = Pointer(to=self)

        def write_element[i: Int](mut w: Some[Writer]) {self_ptr}:
            f(self_ptr[].get[i](), w)

        fmt.write_sequence_to[size=Self.size](
            writer, write_element, open=open, close=close
        )
