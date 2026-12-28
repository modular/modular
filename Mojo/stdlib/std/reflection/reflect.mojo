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
"""Provides the unified `reflect[T]` / `Reflected[T]` reflection API.

`reflect[T]` is a `comptime` alias for the `Reflected[T]` handle type, which
exposes type introspection through static methods and compile-time members.
The handle has no runtime state; `T` is carried entirely in the compile-time
parameter.

- `is_struct()` - whether `T` is a Mojo struct type.
- `field_count()` - number of fields.
- `field_names()` - `Array[StaticString, N]` of field names.
- `field_types()` - a `TypeList` of field types.
- `field_index[name]()` - index of the named field.
- `Field[name]` - `Reflected[FieldT]` for the named field's type.
- `FieldAt[idx]` - `Reflected[FieldT]` for the field at index `idx`.
- `field_default[idx]` - declared default at index `idx`, if any.
- `field_offset[name=...]()` / `field_offset[index=...]()` - byte offset.
- `field_ref[idx](s)` - reference to field at index `idx` in value `s`.
- `annotations()` - the struct's `@__annotation` values as a `Tuple`.
- `field_annotations[field_idx]()` - a field's `@__annotation` values as a
  `Tuple`.

`reflect` is auto-imported via the prelude, so it is available without
an explicit import. `Reflected[T]` must be imported from `std.reflection`
when named in signatures.

Example:

```mojo
struct Point:
    var x: Int
    var y: Float64

def print_fields[T: AnyType]():
    comptime names = reflect[T].field_names()
    comptime for i in range(reflect[T].field_count()):
        print(materialize[names[i]]())

def main():
    print_fields[Point]()
```

The wrapped type is exposed as the `T` parameter, so the result of
`Field[name]` can be used as a type directly:

```mojo
def main():
    comptime y_type = reflect[Point].Field["y"]
    var v: y_type.T = 3.14  # y_type.T is Float64
```
"""

from std.builtin.rebind import downcast
from std.builtin.variadics import ParameterList, TypeList
from std.sys import CompilationTarget


# ===----------------------------------------------------------------------=== #
# Implementation primitives
# ===----------------------------------------------------------------------=== #
#
# These KGEN attributes implement `ContextuallyEvaluatedAttrInterface`, which
# allows them to be evaluated during elaboration after generic type parameters
# have been specialized to concrete types. This is what lets reflection work in
# generic code:
#
#   def foo[T: AnyType]():
#       comptime count = reflect[T].field_count()
# ===----------------------------------------------------------------------=== #


comptime _field_types_of[T: AnyType] = TypeList[
    __mlir_attr[
        `#kgen.struct_field_types<`, T, `> : !kgen.param_list<`, AnyType, `>`
    ]
]

comptime _field_names_of[T: AnyType] = ParameterList[
    __mlir_attr[
        `#kgen.struct_field_names<`, T, `> : !kgen.param_list<!kgen.string>`
    ]
]

# `#kgen.get_num_annotations` and its siblings read the struct's own list
# when no field index is given, so struct and field reads are spelled
# separately. `@__annotation` stores each type at `AnyType`, so a type is
# downcast to the bound `Tuple` needs, and a value is rebound onto its tuple
# element once the read folds; both hold while `T` is still generic.
comptime _struct_annotation_count[T: AnyType] = Int(
    Scalar[DType.int](
        mlir_value=__mlir_attr[`#kgen.get_num_annotations<`, T, `>`]
    )
)

comptime _field_annotation_count[T: AnyType, field_index: Int] = Int(
    Scalar[DType.int](
        mlir_value=__mlir_attr[
            `#kgen.get_num_annotations<`,
            T,
            `, `,
            field_index._mlir_value,
            `>`,
        ]
    )
)

comptime _StructAnnotationType[
    T: AnyType, index: Int
]: Movable & Deinitable = downcast[
    __mlir_attr[
        `#kgen.get_annotation_type<`,
        T,
        `, `,
        index._mlir_value,
        `> : `,
        AnyType,
    ],
    Movable & Deinitable,
]

comptime _FieldAnnotationType[
    T: AnyType, field_index: Int, index: Int
]: Movable & Deinitable = downcast[
    __mlir_attr[
        `#kgen.get_annotation_type<`,
        T,
        `, `,
        index._mlir_value,
        `, `,
        field_index._mlir_value,
        `> : `,
        AnyType,
    ],
    Movable & Deinitable,
]

comptime _struct_annotation_types_of[T: AnyType] = TypeList.Tabulate[
    _struct_annotation_count[T], _StructAnnotationType[T, _]
]

comptime _field_annotation_types_of[
    T: AnyType, field_index: Int
] = TypeList.Tabulate[
    _field_annotation_count[T, field_index],
    _FieldAnnotationType[T, field_index, _],
]


# The read's type is the matching `#kgen.get_annotation_type`, so no `: type`
# suffix is spelled here.
comptime _struct_annotation_of[T: AnyType, index: Int] = __mlir_attr[
    `#kgen.get_annotation_value<`,
    T,
    `, `,
    AnyType,
    `, `,
    index._mlir_value,
    `>`,
]

comptime _field_annotation_of[
    T: AnyType, field_index: Int, index: Int
] = __mlir_attr[
    `#kgen.get_annotation_value<`,
    T,
    `, `,
    AnyType,
    `, `,
    index._mlir_value,
    `, `,
    field_index._mlir_value,
    `>`,
]


# Builds the runtime tuple of one annotation list. `Tuple` has no constructor
# that takes a per-index generator, so this mirrors how `Tuple.__init__`
# itself fills its storage.
@inline(.nodebug)
def _struct_annotations_tuple[
    T: AnyType
](out result: Tuple[*_struct_annotation_types_of[T]()]):
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(result))
    comptime for i in range(_struct_annotation_count[T]):
        comptime value = _struct_annotation_of[T, i]
        comptime assert conforms_to(type_of(value), Movable)
        Pointer(to=result[i]).unsafe_write(
            rebind_var[type_of(result[i])](materialize[value]())
        )


@inline(.nodebug)
def _field_annotations_tuple[
    T: AnyType, field_index: Int
](out result: Tuple[*_field_annotation_types_of[T, field_index]()]):
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(result))
    comptime for i in range(_field_annotation_count[T, field_index]):
        comptime value = _field_annotation_of[T, field_index, i]
        comptime assert conforms_to(type_of(value), Movable)
        Pointer(to=result[i]).unsafe_write(
            rebind_var[type_of(result[i])](materialize[value]())
        )


# ===----------------------------------------------------------------------=== #
# `reflect` / `Reflected[T]`
# ===----------------------------------------------------------------------=== #
#
# `reflect[T]` is a `comptime` alias for `Reflected[T]`, not a function. The
# handle type has no runtime fields — only the compile-time parameter `T` —
# so all introspection answers come from the parameter alone. Every method is
# `@staticmethod`. Spelling access as `reflect[T].method()` (no parens after
# `[T]`) keeps the elaboration-time work elaboration-time and removes the
# zero-sized-instance ceremony the previous instance form required.
# ===----------------------------------------------------------------------=== #


comptime reflect = Reflected[_]
"""A compile-time alias for the reflection handle type of `T`.

Resolves to `Reflected[T]`, whose static methods expose introspection of `T`.
Use it as `reflect[T].method()` rather than constructing an instance.

`reflect` is auto-imported via the prelude.

Parameters:
    T: The type to introspect.

Example:
    ```mojo
    struct Point:
        var x: Int
        var y: Float64

    def main():
        print(reflect[Point].field_count())  # 2
    ```
"""


struct Reflected[T: AnyType]:
    """A compile-time reflection handle type for a Mojo type.

    `Reflected[T]` exposes compile-time introspection of `T` through static
    methods. It has no runtime fields — `T` lives entirely in the compile-time
    parameter — and is not constructible. Spell access as `reflect[T].method()`
    (preferred) or `Reflected[T].method()`.

    Member shape — when to use `@staticmethod` vs a `comptime` alias:

    - A member that returns a **type** (e.g. `Reflected[FieldT]`) is a
      `comptime` member alias and is spelled without `()`. This keeps it
      composable in type position: `reflect[T].Field["x"].T` reads as a
      type. `Field[name]` and `FieldAt[idx]` are the type-returning
      members today.
    - A member that returns a **value** (an `Int`, `StaticString`,
      `Array`, a `TypeList`, a typed `ref`, etc.) is an
      `@staticmethod` and is spelled with `()` — e.g.
      `reflect[T].field_count()`, `reflect[T].field_names()`,
      `reflect[T].field_index["x"]()`. The `()` at the call site signals
      "evaluate this comptime expression to a value." `field_types`
      returns a `TypeList` value (not a type) and so is a static method.

    When adding a new member: pick a `comptime` alias if the result will be
    used in type position, `@staticmethod` if it will be assigned to a
    `comptime` variable or compared at the call site.

    For best performance, assign the result of static methods that return
    type-level values (such as `field_names`, `field_types`, `field_count`)
    to `comptime` variables so the work happens at compile time.

    Parameters:
        T: The type being introspected. The wrapped type is exposed via this
            parameter, so `reflect[T].T` is `T`.

    Example:
        ```mojo
        struct Point:
            var x: Int
            var y: Float64

        def main():
            comptime if reflect[Point].is_struct():
                comptime names = reflect[Point].field_names()
                comptime for i in range(reflect[Point].field_count()):
                    print(materialize[names[i]]())
        ```
    """

    @staticmethod
    @always_inline("builtin")
    def is_struct() -> Bool:
        """Returns `True` if `T` is a Mojo struct type, `False` otherwise.

        This distinguishes Mojo struct types from MLIR primitive types (such as
        `__mlir_type.index` or `__mlir_type.i64`). The other reflection methods
        produce a compile error on non-struct types, so `is_struct` is useful
        as a `comptime if` guard when iterating over field types that may
        contain MLIR primitives.

        Returns:
            `True` if `T` is a Mojo struct type, `False` if it is an MLIR type.

        Example:
            ```mojo
            def process_type[T: AnyType]():
                comptime if reflect[T].is_struct():
                    print("struct with", reflect[T].field_count(), "fields")
                else:
                    print("non-struct:", reflect[T].name())
            ```
        """
        return __mlir_attr[`#kgen.is_struct_type<`, Self.T, `> : i1`]

    @staticmethod
    def name[*, qualified_builtins: Bool = False]() -> StaticString:
        """Returns the struct name of `T`.

        Parameters:
            qualified_builtins: Whether to print fully qualified builtin type
                names (e.g. `std.builtin.int.Int`) or shorten them
                (e.g. `Int`).

        Returns:
            Type name.

        Example:
            ```mojo
            struct Point:
                var x: Int
                var y: Float64

            def main():
                print(reflect[Point].name())  # "Point" (or module-qualified if defined)
            ```
        """
        comptime name = __mlir_attr[
            `#kgen.get_type_name<`,
            Self.T,
            `, `,
            qualified_builtins._mlir_value,
            `> : !kgen.string`,
        ]
        return StringLiteral[name]().as_string_slice()

    @staticmethod
    def base_name() -> StaticString:
        """Returns the name of the base type of a parameterized type.

        For parameterized types like `List[Int]`, this returns `"List"`.
        For non-parameterized types, it returns the type's simple name.

        Unlike `name`, this method strips type parameters and returns only the
        unqualified base type name.

        Returns:
            The unqualified name of the base type as a `StaticString`.

        Example:
            ```mojo
            from std.collections import List, Dict

            def main():
                print(reflect[List[Int]].base_name())          # "List"
                print(reflect[Dict[String, Int]].base_name())  # "Dict"
                print(reflect[Int].base_name())                # "Int"
            ```
        """
        comptime name = __mlir_attr[
            `#kgen.get_base_type_name<`, Self.T, `> : !kgen.string`
        ]
        return StringLiteral[name]().as_string_slice()

    @staticmethod
    @always_inline("builtin")
    def field_count() -> Int:
        """Returns the number of fields in struct `T`.

        Constraints:
            `T` must be a struct type.

        Returns:
            The number of fields in the struct.
        """
        return _field_types_of[Self.T]().length

    @staticmethod
    def field_types() -> _field_types_of[Self.T]:
        """Returns the types of all fields in struct `T` as a `TypeList`.

        For nested structs this returns the struct type itself, not its
        flattened fields.

        Constraints:
            `T` must be a struct type.

        Returns:
            A `TypeList` with one entry per field in the struct.

        Example:
            ```mojo
            struct Point:
                var x: Int
                var y: Float64

            def main():
                comptime types = reflect[Point].field_types()
                comptime for i in range(reflect[Point].field_count()):
                    print(reflect[types[i]].name())
            ```
        """
        return {}

    @staticmethod
    def field_names() -> Array[StaticString, _field_types_of[Self.T]().length]:
        """Returns the names of all fields in struct `T`.

        Constraints:
            `T` must be a struct type.

        Returns:
            An `Array` of `StaticString`, one entry per field.
        """
        comptime count = _field_types_of[Self.T]().length
        comptime raw = _field_names_of[Self.T]()

        var result = Array[StaticString, count](
            fill_with_unrolled=lambda [i](): comptime (
                StringLiteral[raw[i]]().as_string_slice()
            )
        )

        return result^

    @staticmethod
    def field_index[name: StringLiteral]() -> Int:
        """Returns the index of the field with the given name in struct `T`.

        Note: `T` must be a concrete type, not a generic type parameter, when
        looking up by name.

        Parameters:
            name: The name of the field to look up.

        Returns:
            The zero-based index of the field.
        """
        comptime str_value = name.value
        return Int(
            mlir_value=__mlir_attr[
                `#kgen.struct_field_index_by_name<`,
                Self.T,
                `, `,
                str_value,
                `> : index`,
            ]
        )

    # `Field` is a parametric `comptime` member alias rather than a
    # static method, so callers spell `reflect[T].Field["y"]` (no
    # parens) and get back `Reflected[FieldT]` directly. The result is
    # itself a reflection handle type — fully composable.
    comptime Field[name: StringLiteral] = Reflected[
        __mlir_attr[
            `#kgen.struct_field_type_by_name<`,
            Self.T,
            `, `,
            name.value,
            `> : `,
            AnyType,
        ]
    ]
    """A reflection handle type for the named field's type.

    The result is `Reflected[FieldT]`, so `reflect[T].Field["x"].T` can
    be used in type position and `.name()`, `.field_count()`, etc. compose
    directly without an additional `()`.

    Note: `T` must be a concrete type, not a generic type parameter, when
    looking up by name.

    Parameters:
        name: The name of the field.

    Example:
        ```mojo
        struct Point:
            var x: Int
            var y: Float64

        def main():
            comptime y_type = reflect[Point].Field["y"]
            var v: y_type.T = 3.14  # y_type.T is Float64
        ```
    """

    # A separate name (not an overload of `Field`) because `comptime`
    # member aliases cannot be overloaded on parameter type.
    comptime FieldAt[idx: Int] = Reflected[_field_types_of[Self.T]()[idx]]
    """A reflection handle type for the type of the field at the given index.

    The by-index dual of `Field[name]`. Unlike the by-name form, it works
    when only the field index is available, such as inside a `comptime for` over
    a struct's fields, and `T` may be a generic type parameter. The result is
    `Reflected[FieldT]`, so `reflect[T].FieldAt[idx].T` reads as a type.

    Parameters:
        idx: The zero-based index of the field.

    Constraints:
        `T` must be a struct type. `idx` must be in range `[0, field_count())`.

    Example:
        ```mojo
        struct Point:
            var x: Int
            var y: Float64

        def main():
            comptime y_type = reflect[Point].FieldAt[1]
            var v: y_type.T = 3.14  # y_type.T is Float64
        ```
    """

    comptime _has_field_default[idx: Int]: Bool = __mlir_attr[
        `#kgen.struct_field_has_default<`,
        Self.T,
        `, `,
        idx.__mlir_index__(),
        `> : i1`,
    ]

    comptime _field_default_value[idx: Int]: Self.FieldAt[idx].T = __mlir_attr[
        `#kgen.struct_field_default<`,
        Self.T,
        `, `,
        idx.__mlir_index__(),
        `> : `,
        +Self.FieldAt[idx].T,
    ]

    comptime field_default[idx: Int]: Optional[Self.FieldAt[idx].T] = (
        Optional[Self.FieldAt[idx].T](
            init_with=materialize[Self._field_default_value[idx]]
        ) if Self._has_field_default[idx] else Optional[Self.FieldAt[idx].T]()
    )
    """The declared default of the field at the given index, if any.

    For a parameterized struct, the default uses the parameter values of `T`.
    An explicit `None` default is present even though its value is `None`.

    Parameters:
        idx: The zero-based index of the field.

    Constraints:
        `T` must be a struct type. `idx` must be in range `[0, field_count())`.
    """

    # `nodebug` (not `builtin`) because the body emits a `lit.ref.struct.ger`
    # MLIR op, which is not legal inside a `@always_inline("builtin")` function.
    @staticmethod
    @inline(.nodebug)
    def field_ref[
        idx: Int
    ](ref s: Self.T) -> ref[s] _field_types_of[Self.T]()[idx]:
        """Returns a reference to the field at the given index in `s`.

        Returns a reference rather than a copy, so this works with
        non-copyable field types and supports mutation through the result.

        Parameters:
            idx: The zero-based index of the field.

        Args:
            s: The struct value to access.

        Constraints:
            `T` must be a struct type. `idx` must be in range
            `[0, field_count())`.

        Returns:
            A reference to the field at the specified index, with the same
            mutability as `s`.

        Example:
            ```mojo
            @fieldwise_init
            struct Container:
                var id: Int
                var name: String

            def main():
                var c = Container(id=1, name="test")
                reflect[Container].field_ref[0](c) = 42  # mutates c.id
            ```
        """
        # Emit `lit.ref.struct.ger` with index-access form. The op accepts
        # StructType, ParamType, and ClosureType element types, so this works
        # for concrete structs, generic type parameters, and closures alike.
        return __get_litref_as_mvalue(
            __mlir_op.`lit.ref.struct.ger`[
                index=idx.__mlir_index__(),
                _type=__mlir_type[
                    `!lit.ref<`,
                    _field_types_of[Self.T]()[idx],
                    `, `,
                    origin_of(s)._mlir_origin,
                    `>`,
                ],
            ](__get_mvalue_as_litref(s))
        )

    @staticmethod
    def field_offset[
        *,
        name: StringLiteral,
        target: CompilationTarget = CompilationTarget.current(),
    ]() -> Int:
        """Returns the byte offset of the named field within struct `T`.

        Accounts for alignment padding between fields. Computed using the
        target's data layout.

        Parameters:
            name: The name of the field.
            target: The target architecture (defaults to the current target).

        Constraints:
            `T` must be a struct type with a field of the given name.

        Returns:
            The byte offset of the field from the start of the struct.

        Example:
            ```mojo
            struct Point:
                var x: Int      # offset 0
                var y: Float64  # offset 8

            def main():
                comptime x_off = reflect[Point].field_offset[name="x"]()  # 0
                comptime y_off = reflect[Point].field_offset[name="y"]()  # 8
            ```
        """
        comptime str_value = name.value
        return Int(
            mlir_value=__mlir_attr[
                `#kgen.struct_field_offset_by_name<`,
                Self.T,
                `, `,
                str_value,
                `, `,
                target._mlir_value,
                `> : index`,
            ]
        )

    @staticmethod
    def field_offset[
        *,
        index: Int,
        target: CompilationTarget = CompilationTarget.current(),
    ]() -> Int:
        """Returns the byte offset of the field at the given index.

        Accounts for alignment padding between fields. Computed using the
        target's data layout.

        Parameters:
            index: The zero-based index of the field.
            target: The target architecture (defaults to the current target).

        Constraints:
            `T` must be a struct type. `index` must be in range
            `[0, field_count())`.

        Returns:
            The byte offset of the field from the start of the struct.
        """
        return Int(
            mlir_value=__mlir_attr[
                `#kgen.struct_field_offset_by_index<`,
                Self.T,
                `, `,
                index.__mlir_index__(),
                `, `,
                target._mlir_value,
                `> : index`,
            ]
        )

    @staticmethod
    def annotations() -> Tuple[*_struct_annotation_types_of[Self.T]()]:
        """Returns the `@__annotation` values on struct `T` as a `Tuple`.

        Repeated decorators accumulate into one list in source order. Each
        value is materialized from its compile-time form, so the result is an
        ordinary runtime tuple. Its `Ts` parameter lists the annotation types,
        and `len()` gives their count; a struct with no annotations yields an
        empty tuple. A literal is stored in its materialized form, so
        `@__annotation(9)` reads back as an `Int` and `@__annotation("x")` as
        a `String`.

        Constraints:
            `T` must be a struct type.

        Returns:
            A `Tuple` with one element per annotation value, in source order.

        Example:
            ```mojo
            @__annotation("a", 2)
            struct Target:
                var value: String

            def main():
                var values = reflect[Target].annotations()
                print(len(values), values[0], values[1])  # 2 a 2
                comptime assert type_of(values).Ts[1] == Int
            ```
        """
        return _struct_annotations_tuple[Self.T]()

    @staticmethod
    def field_annotations[
        field_index: Int
    ]() -> Tuple[*_field_annotation_types_of[Self.T, field_index]()]:
        """Returns the `@__annotation` values on a field of `T` as a `Tuple`.

        Each value is materialized from its compile-time form, so the result
        is an ordinary runtime tuple. Its `Ts` parameter lists the annotation
        types, and `len()` gives their count; an undecorated field yields an
        empty tuple.

        Parameters:
            field_index: The zero-based index of the field.

        Constraints:
            `T` must be a struct type. `field_index` must be in range
            `[0, field_count())`.

        Returns:
            A `Tuple` with one element per annotation value, in source order.

        Example:
            ```mojo
            struct Target:
                @__annotation(3, "tag")
                var value: String

            def main():
                var values = reflect[Target].field_annotations[0]()
                print(values[0], values[1])  # 3 tag
            ```
        """
        return _field_annotations_tuple[Self.T, field_index]()
