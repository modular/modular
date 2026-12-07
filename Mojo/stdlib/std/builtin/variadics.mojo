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
"""Implements the VariadicList, ParameterList and VariadicPack types.

These are Mojo built-ins, so you don't need to import them.
"""

from std.builtin.constrained import _constrained_conforms_to
from std.builtin.rebind import downcast
from std.format._utils import FormatStruct, TypeNames
from std.builtin.globals import global_constant


struct _MLIR:
    comptime KGENTypeType = __mlir_type.`!kgen.type`

    comptime POPArrayType[size: __mlir_type.index, T: AnyType] = __mlir_type[
        `!pop.array<`, size, `, `, T, `>`
    ]

    comptime KGENParamListType[elt_type: Self.KGENTypeType] = __mlir_type[
        `!kgen.param_list<`, elt_type, `>`
    ]


# ===-----------------------------------------------------------------------===#
# TypeList
# ===-----------------------------------------------------------------------===#


struct TypeList[
    Trait: type_of(AnyType), //, values: _MLIR.KGENParamListType[Trait]
](Sized, TrivialRegisterPassable):
    """A compile-time list of types conforming to a common trait.

    `TypeList` provides type-level operations on variadic sequences of types,
    such as reversing, slicing, mapping, and membership testing.

    Parameters:
        Trait: The trait that all types in the list must conform to.
        values: The types in the list.

    Examples:

    ```mojo
    from std.builtin.variadics import TypeList
    from std.testing import assert_equal

    # Create a type list
    comptime tl = TypeList.Of[Trait=AnyType, Int, String, Float64]()

    def main() raises:
        # Query length
        assert_equal(tl.length, 3)

        # Check membership
        comptime assert tl.contains[Int]()
        comptime assert not tl.contains[Bool]()

        # Index into the list
        comptime assert tl[0] == Int
    ```
    """

    comptime _mlir_type = _MLIR.KGENParamListType[Self.Trait]
    """The low-level MLIR type of the type list."""

    # Raw MLIR value for stdlib bootstrap users that cannot construct `Int` or
    # `SIMDLength` yet.
    comptime _raw_length: __mlir_type.index = __mlir_attr[
        `#kgen.param_list.size<:`,
        Self._mlir_type,
        ` `,
        +Self.values,
        `> : index`,
    ]
    """The number of types as a raw `!kgen.index`."""

    comptime length = Int(mlir_value=Self._raw_length)
    """The number of types in the list."""

    comptime __getitem_param__[idx: SIMDLength] = __mlir_attr[
        `#kgen.param_list.get<:`,
        Self._mlir_type,
        ` `,
        +Self.values,
        `, `,
        idx._mlir_value,
        `> : `,
        +Self.Trait,
    ]
    """Gets a type at the given index.

    Parameters:
        idx: The index of the type to access.
    """

    comptime _GetTypeAtIndex[idx: __mlir_type.index] = __mlir_attr[
        `#kgen.param_list.get<:`,
        Self._mlir_type,
        ` `,
        +Self.values,
        `, `,
        idx,
        `> : `,
        +Self.Trait,
    ]
    """Gets a type at the given raw `index`.

    Unlike `__getitem_param__`, this accepts a raw `!kgen.index` so callers can
    index without constructing a `SIMDLength` (and thus without pulling in
    `SIMDLength` comparison machinery). Used by the stdlib plugin router during
    bootstrap.

    Parameters:
        idx: The raw `index` of the type to access.
    """

    @implicit
    @always_inline("builtin")
    def __init__(
        existing: TypeList[...],
        out self: TypeList[
            Trait=Self.Trait,
            __mlir_attr[
                `#kgen.upcast<`,
                existing.values,
                `> : `,
                _MLIR.KGENParamListType[Self.Trait],
            ],
        ],
    ) where __mlir_attr[
        `#kgen.is_refined_type<`, existing.Trait, `, `, Self.Trait, `>`
    ]:
        """Upcasts a TypeList to a base trait.

        Args:
            existing: The TypeList to upcast from.

        Constraints:
            The existing.Trait is more refined than Self.Trait.
        """
        pass

    # ===-------------------------------------------------------------------===#
    # Constructors
    # ===-------------------------------------------------------------------===#

    @always_inline("builtin")
    def __init__(out self):
        """Constructs a TypeList."""
        pass

    comptime Of[Trait: type_of(AnyType), //, *Ts: Trait] = TypeList[
        Trait=Trait, Ts.values
    ]
    """Form a compile-time list of types with some elements, uninstantiated.

    Parameters:
        Trait: The type of the elements in the list.
        Ts: The types in the list.

    Examples:
        ```mojo
        comptime Ts = TypeList.Of[Trait=AnyType, Int, String, Float64, Bool]
        comptime Ms = TypeList.Of[Trait=Movable, Int, String, Float64, Bool]
        ```
    """

    @doc_hidden
    @deprecated(use=Of)
    comptime of[Trait: type_of(AnyType), //, *Ts: Trait] = Self.Of[*Ts]
    """Alias for `Of`."""

    comptime _IndexToIntTypeTabulateWrap[
        Trait: type_of(AnyType),
        //,
        ToWrap: __generator_type[Idx: Int] Trait,
        idx: __mlir_type.index,
    ] = ToWrap[Int(mlir_value=idx)]

    comptime Tabulate[
        Trait: type_of(AnyType),
        //,
        count: Int,
        Mapper: __generator_type[Idx: Int] Trait,
    ] = TypeList[
        Trait=Trait,
        __mlir_attr[
            `#kgen.param_list.tabulate<`,
            count.__mlir_index__(),
            `,`,
            Self._IndexToIntTypeTabulateWrap[Trait=Trait, Mapper, ...],
            `> : `,
            _MLIR.KGENParamListType[Trait],
        ],
    ]
    """Builds a type list by applying an index-to-type mapper `count` times.

    Parameters:
        Trait: The trait of the generated TypeList.
        count: The number of times to apply the generator, the length of the result..
        Mapper: The generator to apply, mapping from Int to ToT.
    """

    @doc_hidden
    @deprecated(use=Tabulate)
    comptime tabulate[
        Trait: type_of(AnyType),
        //,
        count: Int,
        Mapper: __generator_type[Idx: Int] Trait,
    ] = Self.Tabulate[count, Mapper]
    """Alias for `Tabulate`."""

    comptime _SplatTypeTabulator[
        Trait: type_of(AnyType), T: Trait, index: Int
    ]: Trait = T

    comptime Splat[
        Trait: type_of(AnyType), //, count: Int, T: Trait
    ] = TypeList.Tabulate[count, Self._SplatTypeTabulator[Trait, T, _]]
    """Splats a type a given number of times.

    Parameters:
        Trait: The trait that the types conform to.
        count: The number of times to splat the type.
        T: The type to splat.
    """

    @doc_hidden
    @deprecated(use=Splat)
    comptime splat[
        Trait: type_of(AnyType), //, count: Int, T: Trait
    ] = Self.Splat[count, T]
    """Alias for `Splat`."""

    # Note: this is _Concat instead of Concat because it takes MLIR typelists
    comptime _Concat[
        Trait: type_of(AnyType), //, *Ts: _MLIR.KGENParamListType[Trait]
    ] = TypeList[
        __mlir_attr[
            `#kgen.param_list.concat<`,
            Ts.values,
            `> :`,
            _MLIR.KGENParamListType[Trait],
        ]
    ]
    """Form a TypeList from the concatenation of multiple MLIR type lists.

    Parameters:
        Trait: The trait that types in the variadic sequences must conform to.
        Ts: The variadic sequences to concatenate.
    """

    # ===-------------------------------------------------------------------===#
    # Reductions
    # ===-------------------------------------------------------------------===#

    comptime _discard_index_wrapper[
        FromAndTo: AnyType,
        to_wrap: __generator_type[Prev: FromAndTo, From: Self.Trait] FromAndTo,
        prev: FromAndTo,
        VA: _MLIR.KGENParamListType[Self.Trait],
        idx: Int,
    ] = to_wrap[prev, TypeList[VA].__getitem_param__[idx]]
    """Adapts a (prev, element) reducer to the variadic reduce index signature."""

    comptime _index_to_int_wrap[
        ReduceT: AnyType,
        to_wrap: __generator_type[
            Prev: ReduceT, From: _MLIR.KGENParamListType[Self.Trait], Idx: Int
        ] ReduceT,
        prev: ReduceT,
        VA: _MLIR.KGENParamListType[Self.Trait],
        idx: __mlir_type.index,
    ] = to_wrap[prev, VA, Int(mlir_value=idx)]
    """Wrapper for type -> value."""

    comptime reduce[
        FromAndTo: AnyType,
        //,
        initial: FromAndTo,
        reducer: __generator_type[Prev: FromAndTo, From: Self.Trait] FromAndTo,
    ] = __mlir_attr[
        `#kgen.param_list.reduce<`,
        initial,
        `,`,
        Self.values,
        `,`,
        Self._index_to_int_wrap[
            FromAndTo,
            Self._discard_index_wrapper[FromAndTo, reducer, ...],
            ...,
        ],
        `> : `,
        +FromAndTo,
    ]
    """Folds this type list to a single value using an associative step function.

    Parameters:
        FromAndTo: The type of the accumulator and the final result.
        initial: The initial accumulator value.
        reducer: A compile-time generator
            `[prev: FromAndTo, element: Self.Trait] -> FromAndTo`.
    """

    comptime _pass_index_reducer_wrapper[
        FromAndTo: AnyType,
        to_wrap: __generator_type[
            Prev: FromAndTo, From: Self.Trait, Idx: Int
        ] FromAndTo,
        prev: FromAndTo,
        VA: _MLIR.KGENParamListType[Self.Trait],
        list_idx: Int,
    ] = to_wrap[
        prev,
        TypeList[VA].__getitem_param__[list_idx],
        list_idx,
    ]
    """Adapts a (prev, element, index) reducer to the variadic reduce index signature."""

    comptime reduce_idx[
        FromAndTo: AnyType,
        //,
        initial: FromAndTo,
        reducer: __generator_type[
            Prev: FromAndTo, From: Self.Trait, Idx: Int
        ] FromAndTo,
    ] = __mlir_attr[
        `#kgen.param_list.reduce<`,
        initial,
        `,`,
        Self.values,
        `,`,
        Self._index_to_int_wrap[
            FromAndTo,
            Self._pass_index_reducer_wrapper[FromAndTo, reducer, ...],
            ...,
        ],
        `> : `,
        +FromAndTo,
    ]
    """Folds this type list to a single value using a step function of position.

    Like `reduce`, but the reducer receives each element's index in this list,
    from `0` through `length - 1`, as a third compile-time argument.

    Parameters:
        FromAndTo: The type of the accumulator and the final result.
        initial: The initial accumulator value.
        reducer: A compile-time generator
            `[prev: FromAndTo, element: Self.Trait, idx: Int] -> FromAndTo`.
    """

    comptime _any_satisfies_reducer[
        predicate: __generator_type[Type: Self.Trait] Bool,
        last_value: Bool,
        Element: Self.Trait,
    ] = last_value or predicate[Element]

    @always_inline("builtin")
    @staticmethod
    def any[
        predicate: __generator_type[Type: Self.Trait] Bool,
    ]() -> Bool:
        """Returns true if `predicate` holds for at least one type in this list.

        Parameters:
            predicate: A compile-time generator `[T: Self.Trait] -> Bool`.

        Returns:
            True if `predicate` holds for at least one type in this list, False otherwise.
        """

        return Self.reduce[
            False,
            Self._any_satisfies_reducer[predicate, ...],
        ]

    comptime _all_satisfies_reducer[
        predicate: __generator_type[Type: Self.Trait] Bool,
        last_value: Bool,
        Element: Self.Trait,
    ] = last_value and predicate[Element]

    @always_inline("builtin")
    @staticmethod
    def all_conforms_to[_trait: type_of(AnyType)]() -> Bool:
        """Returns true if all types in this list conform to `Trait`.

        Parameters:
            _trait: The trait to check for conformance to.

        Returns:
            True if all types in this list conform to `Trait`, False otherwise.
        """
        return conforms_to(Self.values, _trait)

    @always_inline("builtin")
    @staticmethod
    def all[
        predicate: __generator_type[Type: Self.Trait] Bool,
    ]() -> Bool:
        """Returns true if `predicate` holds for every type in this list.

        For an empty list, returns true.

        Parameters:
            predicate: A compile-time generator `[T: Self.Trait] -> Bool`.

        Returns:
            True if `predicate` holds for every type in this list, False otherwise.
        """
        return Self.reduce[
            True,
            Self._all_satisfies_reducer[predicate, ...],
        ]

    comptime _contains_type_predicate[
        Search: AnyType,
        Element: Self.Trait,
    ] = Element == Search

    @always_inline("builtin")
    @staticmethod
    def contains[T: AnyType]() -> Bool:
        """Checks if a type is contained in this type list.

        Parameters:
            T: The type to check for.

        Returns:
            True if the type is contained in this type list, False otherwise.
        """
        return Self.any[Self._contains_type_predicate[T, ...],]()

    # ===-------------------------------------------------------------------===#
    # Mappings
    # ===-------------------------------------------------------------------===#

    comptime _MapTabulator[
        ToTrait: type_of(AnyType),
        Mapper: __generator_type[From: Self.Trait] ToTrait,
        idx: Int,
    ]: ToTrait = Mapper[Self.__getitem_param__[idx]]

    comptime Map[
        ToTrait: type_of(AnyType),
        //,
        Mapper: __generator_type[From: Self.Trait] ToTrait,
    ] = TypeList.Tabulate[
        Trait=ToTrait,
        Self.length,
        Self._MapTabulator[ToTrait, Mapper, idx=_],
    ]
    """Maps types to new types using a mapper.

    Returns a new TypeList resulting from applying `Mapper[T]` to each element
    in this list.

    Parameters:
        ToTrait: The trait that the output types conform to.
        Mapper: A generator that maps a type to another type.
            The generator type is `[T: Trait] -> To`.
    """

    @doc_hidden
    @deprecated(use=Map)
    comptime map[
        ToTrait: type_of(AnyType),
        //,
        Mapper: __generator_type[From: Self.Trait] ToTrait,
    ] = Self.Map[Mapper]
    """Alias for `Map`."""

    comptime _FilterIdxTabulator[
        predicate: __generator_type[Elt: Self.Trait, Idx: Int] Bool,
        idx: Int,
    ]: _MLIR.KGENParamListType[Self.Trait] = TypeList.Of[
        Trait=Self.Trait, Self.__getitem_param__[idx]
    ]().values if predicate[
        Self.__getitem_param__[idx], idx
    ] else TypeList.Of[
        Trait=Self.Trait
    ]().values

    comptime FilterIdx[
        predicate: __generator_type[Elt: Self.Trait, Idx: Int] Bool,
    ] = TypeList._Concat[
        *ParameterList.Tabulate[
            Self.length,
            Self._FilterIdxTabulator[predicate, _],
        ]()
    ]
    """Returns a new `TypeList` containing only elements selected by a predicate.

    The predicate is evaluated at compile time for each `(element, index)` pair.
    Indices are the positions in this list, from `0` through `length - 1`.

    Parameters:
        predicate: A compile-time generator
            `[element: Self.Trait, idx: Int] -> Bool`. When it returns `True`,
            `element` is kept in order; when `False`, the element is dropped.

    Returns:
        A `TypeList` of the same trait containing the kept elements in order.
    """

    @doc_hidden
    @deprecated(use=FilterIdx)
    comptime filter_idx[
        predicate: __generator_type[Elt: Self.Trait, Idx: Int] Bool,
    ] = Self.FilterIdx[predicate]
    """Alias for `FilterIdx`."""

    comptime _map_to_values_int_tabulator[
        ValueType: AnyType,
        //,
        mapper: __generator_type[Elt: Self.Trait] ValueType,
        idx: Int,
    ]: ValueType = mapper[Self.__getitem_param__[idx]]

    comptime MapToValues[
        ValueType: AnyType,
        //,
        mapper: __generator_type[Elt: Self.Trait] ValueType,
    ] = ParameterList.Tabulate[
        T=ValueType,
        Self.length,
        Self._map_to_values_int_tabulator[
            ValueType=ValueType, mapper=mapper, idx=_
        ],
    ]
    """Convert each type in this list to a value, forming a ParameterList.

    This is the value analogue of `ParameterList.MapToType`: each element
    type is passed to `mapper`, and the resulting values share the homogeneous
    element type `ValueType`.

    Parameters:
        ValueType: The element type of the resulting `ParameterList`.
        mapper: A compile-time generator that maps an element type to a value.
            The generator type is `[T: Self.Trait] -> ValueType`.
    """

    @doc_hidden
    @deprecated(use=MapToValues)
    comptime map_to_values[
        ValueType: AnyType,
        //,
        mapper: __generator_type[Elt: Self.Trait] ValueType,
    ] = Self.MapToValues[mapper]
    """Alias for `MapToValues`."""

    # ===-------------------------------------------------------------------===#
    # Other
    # ===-------------------------------------------------------------------===#

    comptime _ReverseTabulator[idx: Int]: Self.Trait = Self.__getitem_param__[
        Self.length - 1 - idx
    ]
    comptime reverse = TypeList.Tabulate[Self.length, Self._ReverseTabulator[_]]
    """Returns this type list in reverse order."""

    comptime _SliceTabulator[
        start: Int,
        idx: Int,
    ]: Self.Trait = Self.__getitem_param__[start + idx]

    comptime Slice[
        start: Int = 0,
        end: Int = Self.length,
    ] = TypeList.Tabulate[
        max(end - start, 0),
        Self._SliceTabulator[start, _],
    ]
    """Extracts a contiguous subsequence from the type list.

    Returns a new variadic containing elements from index `start` (inclusive)
    to index `end` (exclusive). Similar to Python's slice notation [start:end].

    Parameters:
        start: The starting index (inclusive). Defaults to 0.
        end: The ending index (exclusive). Defaults to the list length.

    Constraints:
        0 <= start <= end <= length.
    """

    @doc_hidden
    @deprecated(use=Slice)
    comptime slice[
        start: Int = 0,
        end: Int = Self.length,
    ] = Self.Slice[start, end]
    """Alias for `Slice`."""

    @inline(.always)
    def __len__(self) -> Int:
        """Gets the number of elements in the TypeList.

        Returns:
            The number of elements on the TypeList.
        """
        return Self.length


# ===-----------------------------------------------------------------------===#
# ParameterList
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _ParameterListIter[T: Copyable, //, *values: T](
    ImplicitlyCopyable, Iterable, Iterator, TrivialRegisterPassable
):
    """Const Iterator for ParameterList.

    Parameters:
        T: The type of the elements in the list.
        values: The values in the list.
    """

    comptime Element = Self.T
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self

    var index: Int

    @inline(.always)
    def __next__(
        mut self,
    ) raises StopIteration -> ref[ImmStaticOrigin] Self.T:
        var index = self.index

        if index >= Self.values.length:
            raise StopIteration()
        self.index = index + 1
        return Self.values[index]

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        return self

    @inline(.always)
    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var len = Self.values.length - self.index
        return (len, {len})


# TODO: Make this conform to Iterable when IteratorType can be conditionally
# defined only when 'T' is Copyable.
struct ParameterList[T: AnyType, //, values: _MLIR.KGENParamListType[T]](
    Sized,
    TrivialRegisterPassable,
    Writable where conforms_to(T, Writable),
):
    """A utility class to access homogeneous variadic parameters.

    `ParameterList` is used by homogenous variadic parameter lists. Unlike
    `VariadicPack` (which is heterogeneous), `ParameterList` requires all
    elements to have the same type.

    `ParameterList` is only used for parameter lists, `VariadicList` is
    used for function arguments.

    For example, in the following function signature, `*args: Int` creates a
    `ParameterList` because it uses a single type `Int` instead of a variadic type
    parameter. The `*` before `args` indicates that `args` is a variadic argument,
    which means that the function can accept any number of arguments, but all
    arguments must have the same type `Int`.

    ```mojo
    def sum_values[*args: Int]():

        # Iterate over elements at compile time
        comptime for i in range(args.length):  # can also use len() at comptime

            # print() below is a run-time call, so placing args[i] directly inside
            # it will invoke run-time access and not compile-time access; both share
            # the same syntax. For illustration, we place comptime access in a separate
            # step here.
            comptime arg = args[i]
            print(arg, end=" ")

        print()

        # Iterate over elements at run-time
        var total = 0
        for i in range(len(args)): # can also use the comptime args.length
            total += args[i]

        print(total)

    def main():
        sum_values[1, 2, 3, 4, 5]()

        # Output:
        #  1 2 3 4 5
        #  15
    ```

    Parameters:
        T: The type of the elements in the list.
        values: The values in the list.
    """

    @doc_hidden
    @deprecated(use=T)
    comptime type = Self.T
    """Alias for `T`."""

    comptime _mlir_type = _MLIR.KGENParamListType[Self.T]
    """The low-level MLIR type of the parameter list."""

    comptime length: Int = Int(
        mlir_value=__mlir_attr[
            `#kgen.param_list.size<:`,
            Self._mlir_type,
            ` `,
            +Self.values,
            `> : index`,
        ]
    )
    """The number of elements in the list."""

    # ===-------------------------------------------------------------------===#
    # Accessors
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __len__(self) -> Int:
        """Gets the size of the list.

        Returns:
            The number of elements on the variadic list.
        """
        return Self.length

    @staticmethod
    def get_span() -> Span[Self.T, ImmStaticOrigin]:
        """Gets a span of the elements on the variadic list.

        Returns:
            A span of the elements on the variadic list.
        """

        # Convert 'values' to use a flat array representation.
        comptime array = __mlir_attr[
            `#pop.variadic_to_array<:`,
            Self._mlir_type,
            ` `,
            +Self.values,
            `>`,
        ]
        # Map it into a runtime constant.
        ref static_array = global_constant[array]()
        # Get a pointer to the first element, not the whole array.
        var first_elt = Pointer(to=static_array).unsafe_bitcast[Self.T]()
        return Span(unsafe_ptr=first_elt, length=Self.length)

    @inline(.always)
    def __getitem__(self, idx: Int) -> ref[ImmStaticOrigin] Self.T:
        """Gets a single element on the variadic list.

        Args:
            idx: The index of the element to access on the list.

        Returns:
            The element on the list corresponding to the given index.
        """
        return self.get_span()[idx]

    comptime __getitem_param__[idx: SIMDLength]: Self.T = __mlir_attr[
        `#kgen.param_list.get<:`,
        Self._mlir_type,
        ` `,
        +Self.values,
        `, `,
        idx._mlir_value,
        `> : `,
        +Self.T,
    ]
    """Gets a single element on the variadic list."""

    # ===-------------------------------------------------------------------===#
    # Constructors
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __init__(out self):
        """Constructs a ParameterList."""
        pass

    comptime EmptyOf[T: AnyType] = Self.Of[T=T]
    """Form an empty compile-time list of values some element type.

    Parameters:
        T: The type of the elements in the list.

    Examples:
        ```mojo
        comptime Ints = ParameterList.EmptyOf[Int]()
        ```
    """

    @doc_hidden
    @deprecated(use=EmptyOf)
    comptime empty_of[T: AnyType] = Self.EmptyOf[T]
    """Alias for `EmptyOf`."""

    comptime Of[T: AnyType, //, *values: T] = ParameterList[T=T, values.values]
    """Form a compile-time list of values with some elements, uninstantiated.

    Parameters:
        T: The type of the elements in the list.
        values: The values in the list.

    Examples:
        ```mojo
        comptime Ints = ParameterList.Of[4, 5, 6]
        comptime Strings = ParameterList.Of["foo", "bar", "baz"]
        ```
    """

    @doc_hidden
    @deprecated(use=Of)
    comptime of[T: AnyType, //, *values: T] = Self.Of[*values]
    """Alias for `Of`."""

    comptime _index_to_int_tabulate_wrap[
        ToT: AnyType,
        //,
        to_wrap: __generator_type[Idx: Int] ToT,
        idx: __mlir_type.index,
    ]: ToT = to_wrap[Int(mlir_value=idx)]

    comptime Tabulate[
        T: AnyType,
        //,
        count: Int,
        mapper: __generator_type[Idx: Int] T,
    ] = ParameterList[
        T=T,
        __mlir_attr[
            `#kgen.param_list.tabulate<`,
            count.__mlir_index__(),
            `,`,
            Self._index_to_int_tabulate_wrap[mapper, ...],
            `> : `,
            _MLIR.KGENParamListType[T],
        ],
    ]
    """Builds a parameter list by applying an index-to-value mapper `count` times.

    Parameters:
        T: The element type of the resulting list.
        count: The length of the result; the mapper is invoked for each index in
            `0..<count`.
        mapper: Compile-time generator mapping `Int` index to a value of `T`.
    """

    @doc_hidden
    @deprecated(use=Tabulate)
    comptime tabulate[
        T: AnyType,
        //,
        count: Int,
        mapper: __generator_type[Idx: Int] T,
    ] = Self.Tabulate[count, mapper]
    """Alias for `Tabulate`."""

    comptime _splat_tabulator[value: Some[AnyType], idx: Int] = value
    comptime Splat[T: AnyType, //, count: Int, value: T] = Self.Tabulate[
        count, Self._splat_tabulator[value, _]
    ]
    """Builds a homogeneous parameter list by repeating `value` `count` times.

    Parameters:
        T: The element type.
        count: The number of copies of `value` in the result.
        value: The value to repeat at every index.
    """

    @doc_hidden
    @deprecated(use=Splat)
    comptime splat[T: AnyType, //, count: Int, value: T] = Self.Splat[
        count, value
    ]
    """Alias for `Splat`."""

    comptime _concat[
        T: AnyType, //, *values: _MLIR.KGENParamListType[T]
    ] = __mlir_attr[
        `#kgen.param_list.concat<`,
        values.values,
        `> :`,
        _MLIR.KGENParamListType[T],
    ]
    """Represents the concatenation of multiple variadic sequences of values.

    Parameters:
        T: The types of the values in the variadic sequences.
        values: The variadic sequences to concatenate.
    """

    # ===-------------------------------------------------------------------===#
    # Reductions
    # ===-------------------------------------------------------------------===#

    comptime _discard_index_wrapper[
        FromAndTo: AnyType,
        to_wrap: __generator_type[Prev: FromAndTo, From: Self.T] FromAndTo,
        prev: FromAndTo,
        VA: Self._mlir_type,
        idx: __mlir_type.index,
    ] = to_wrap[prev, Self.__getitem_param__[SIMDLength(mlir_value=idx)]]
    """Takes an index because kgen.variadic.reduce passes it but we don't want it"""

    # TODO: This isn't returning a ParamList, so it should really be a 'def' so
    # we get parens on the caller side. However, that requires the type to be
    # materializable from parameter space to runtime.  We could split this into
    # reduce_param and reduce() where the later does materialization, or we
    # could just always use materialize?
    comptime reduce[
        FromAndTo: AnyType,
        //,
        initial: FromAndTo,
        reducer: __generator_type[Prev: FromAndTo, From: Self.T] FromAndTo,
    ] = __mlir_attr[
        `#kgen.param_list.reduce<`,
        initial,
        `,`,
        Self.values,
        `,`,
        Self._discard_index_wrapper[FromAndTo, reducer, ...],
        `> : `,
        +FromAndTo,
    ]
    """Form a value by applying a function that merges each element into a
    starting value, then return the result.

    Parameters:
        FromAndTo: The type of the input and output result.
        initial: The initial value to reduce on.
        reducer: A compile-time generator
            `[prev: FromAndTo, element: Self.T] -> FromAndTo` that does the
            reduction.
    """

    comptime _any_satisfies_reducer[
        predicate: __generator_type[Elt: Self.T] Bool,
        last_value: Bool,
        this_element: Self.T,
    ]: Bool = last_value or predicate[this_element]

    @always_inline("builtin")
    @staticmethod
    def any[predicate: __generator_type[Elt: Self.T] Bool]() -> Bool:
        """'any' applies a function to each element and returns true if
        the function returns True for any element.

        Parameters:
            predicate: A `[elt: Self.Type] -> Bool` comptime expression to apply.

        Returns:
            True if the predicate returns True for any element, False otherwise.
        """
        return Self.reduce[
            False,
            Self._any_satisfies_reducer[predicate, ...],
        ]

    comptime _all_satisfies_reducer[
        predicate: __generator_type[Elt: Self.T] Bool,
        last_value: Bool,
        this_element: Self.T,
    ]: Bool = last_value and predicate[this_element]

    @always_inline("builtin")
    @staticmethod
    def all[predicate: __generator_type[Elt: Self.T] Bool]() -> Bool:
        """'all' applies a function to each element and returns true if
        the function returns True for all elements.

        Parameters:
            predicate: A `[elt: Self.Type] -> Bool` comptime expression to apply.

        Returns:
            True if the predicate returns True for all elements, False otherwise.
        """
        return Self.reduce[
            True,
            Self._all_satisfies_reducer[predicate, ...],
        ]

    # TODO(MOCO-3531): Remove downcasts here.
    comptime _contains_value_predicate[
        search_value: Self.T,
        element_value: Self.T,
    ] where conforms_to(Self.T, Equatable) = rebind[
        downcast[Self.T, Equatable]
    ](
        search_value
    ) == rebind[
        downcast[Self.T, Equatable]
    ](
        element_value
    )

    @always_inline("builtin")
    @staticmethod
    def contains[
        value: Self.T,
    ]() -> Bool where conforms_to(Self.T, Equatable):
        """
        Check if a value is contained in a variadic sequence of values.

        Parameters:
            value: The value to search for.

        Returns:
            True if the value is contained in the list, False otherwise.
        """
        return Self.any[Self._contains_value_predicate[value, ...]]()

    # ===-------------------------------------------------------------------===#
    # Mappings
    # ===-------------------------------------------------------------------===#

    comptime _MapToTypeTabulator[
        Trait: type_of(AnyType),
        //,
        Mapper: __generator_type[Elt: Self.T] Trait,
        idx: Int,
    ]: Trait = Mapper[Self.__getitem_param__[idx]]

    comptime MapToType[
        Trait: type_of(AnyType),
        //,
        Mapper: __generator_type[Elt: Self.T] Trait,
    ] = TypeList.Tabulate[
        Trait=Trait,
        Self.length,
        Self._MapToTypeTabulator[Trait=Trait, Mapper=Mapper, idx=_],
    ]
    """Convert each element of this list into a type, forming a TypeList with
    the result.

    Parameters:
        Trait: The trait of the resulting TypeList.
        Mapper: A generator that maps an element of this list to a type.
    """

    @doc_hidden
    @deprecated(use=MapToType)
    comptime map_to_type[
        Trait: type_of(AnyType),
        //,
        Mapper: __generator_type[Elt: Self.T] Trait,
    ] = Self.MapToType[Mapper]
    """Alias for `MapToType`."""

    # ===-------------------------------------------------------------------===#
    # Other
    # ===-------------------------------------------------------------------===#

    def _write_elements[
        is_repr: Bool = False
    ](self, mut writer: Some[Writer]) where conforms_to(Self.T, Writable):
        writer.write_string("(")
        for i in range(len(self)):
            if i > 0:
                writer.write_string(", ")

            comptime if is_repr:
                self[i].write_repr_to(writer)
            else:
                self[i].write_to(writer)
        writer.write_string(")")

    @inline(.never)
    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the elements of this variadic list to a writer.

        Constraints:
            `T` must conform to `Writable`.

        Args:
            writer: The object to write to.
        """
        self._write_elements(writer)

    @inline(.never)
    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the repr of this variadic list to a writer.

        Constraints:
            `T` must conform to `Writable`.

        Args:
            writer: The object to write to.
        """

        var self_ptr = Pointer(to=self)

        def write_fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_elements[is_repr=True](w)

        FormatStruct(writer, "ParameterList").params(
            TypeNames[Self.T](),
        ).fields(write_fields)

    # We can only support iteration when the elements are Copyable, because
    # iterators currently need to return the elements by value.
    @inline(.always)
    def __iter__(
        ref self,
    ) -> _ParameterListIter[
        *ParameterList[
            rebind[_MLIR.KGENParamListType[downcast[Self.T, Copyable]]](
                Self.values
            )
        ]()
    ] where conforms_to(Self.T, Copyable):
        """Iterate over the list.

        Returns:
            An iterator to the start of the list.
        """
        return {0}


# ===-----------------------------------------------------------------------===#
# VariadicList
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _VariadicListIter[
    elt_is_mutable: Bool,
    //,
    T: AnyType,
    elt_origin: Origin[mut=elt_is_mutable],
    list_origin: ImmOrigin,
    is_owned: Bool,
](RegisterPassable):
    """Iterator for VariadicList.

    Parameters:
        elt_is_mutable: Whether the elements in the list are mutable.
        T: The type of the elements in the list.
        elt_origin: The origin of the elements.
        list_origin: The origin of the VariadicList.
        is_owned: Whether the elements are owned by the list because they are
                  passed as an 'var' argument.
    """

    comptime variadic_list_type = VariadicList[
        origin=Self.elt_origin,
        Self.T,
        Self.is_owned,
    ]

    comptime Element = Self.T

    var index: Int
    var src: Pointer[Self.variadic_list_type, Self.list_origin]

    def __init__(
        out self,
        index: Int,
        ref[Self.list_origin] list: Self.variadic_list_type,
    ):
        self.index = index
        self.src = Pointer(to=list)

    @inline(.always)
    def __next__(
        mut self,
    ) raises StopIteration -> ref[self.src[][0]] Self.T:
        var index = self.index
        if index == len(self.src[]):
            raise StopIteration()
        self.index = index + 1
        return self.src[][index]


struct VariadicList[
    elt_is_mutable: Bool,
    origin: Origin[mut=elt_is_mutable],
    //,
    T: AnyType,
    is_owned: Bool,
](
    RegisterPassable,
    Sized,
    Writable where conforms_to(T, Writable),
):
    """A utility class to access variadic function arguments of memory-only
    types that may have ownership. It exposes references to the elements in a
    way that can be enumerated.  Each element may be accessed with `elt[]`.

    Parameters:
        elt_is_mutable: True if the elements of the list are mutable for an
                        mut or owned argument.
        origin: The origin of the underlying elements.
        T: The type of the elements in the list.
        is_owned: Whether the elements are owned by the list because they are
                  passed as an 'var' argument.
    """

    @doc_hidden
    @deprecated(use=T)
    comptime element_type = Self.T
    """Alias for `T`."""

    comptime _EltPointerType = Pointer[Self.T, Self.origin]
    # FIXME: This should be the origin of the container, not UntrackedOrigin.
    var _value: Span[Self._EltPointerType, ImmUntrackedOrigin]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    @inline(.always)
    @implicit
    def __init__[
        size: __mlir_type.index, container_origin: ImmOrigin
    ](
        out self,
        value: Pointer[
            _MLIR.POPArrayType[size, Self._EltPointerType._mlir_lit_ref],
            container_origin,
        ]._mlir_lit_ref,
    ):
        """Constructs a VariadicList from a compiler-generated array of element
        pointers.

        Parameters:
            size: The number of elements in the variadic list.
            container_origin: The origin of the container.

        Args:
            value: The raw reference to the array of element pointers.
        """
        # Convert the !lit.ref to a pointer, then cast to a pointer to
        # the first element.
        var array_up = Pointer(to=Pointer(_mlir_value=value)[])
        var elt_ptr = Pointer[_, ImmUntrackedOrigin](
            _mlir_value=__mlir_op.`pop.array.gep`(
                array_up._get_kgen_pointer(),
                Int(0)._mlir_value,
            )
        ).unsafe_bitcast[Self._EltPointerType]()
        self._value = Span(unsafe_ptr=elt_ptr, length=Int(mlir_value=size))

    # The destructor for this type is trivial if not an "owned" list.
    comptime __unsafe_is_trivially_deinitable: Bool = not Self.is_owned

    @inline(.always)
    def __deinit__(deinit self):
        """Destructor that releases elements if owned."""

        # Destroy each element if this variadic has owned elements, destroy
        # them.  We destroy in backwards order to match how arguments are
        # normally torn down when CheckLifetimes is left to its own devices.
        comptime if Self.is_owned:
            _constrained_conforms_to[
                conforms_to(Self.T, Deinitable),
                Parent=Self,
                Element=Self.T,
                parent_conforms_to="Deinitable",
            ]()
            comptime assert conforms_to(Self.T, Deinitable)

            for i in reversed(range(len(self))):
                # Safety: We own the elements in this list.
                Pointer(to=self[i]).unsafe_mut_cast[
                    True
                ]().unsafe_deinit_pointee()

    def consume_elements(
        deinit self,
        elt_handler: Some[def(idx: Int, var elt: Self.T)],
    ) where (
        Self.is_owned
    ) else "consume_elements may only be called on owned variadic lists":
        """Consume the variadic list by transferring ownership of each element
        into the provided closure one at a time.  This is only valid on 'owned'
        variadic lists.

        Args:
            elt_handler: A function that will be called for each element of the
                         list.
        """

        for i in range(len(self)):
            var ptr = Pointer(to=self[i])
            # TODO: Cannot use Pointer.unsafe_take_pointee because it requires
            # the element to be Movable, which is not required here.
            elt_handler(
                i, __get_address_as_owned_value(ptr._get_kgen_pointer())
            )

    # FIXME: This is a hack to work around a miscompile, do not use.
    def _annihilate(deinit self):
        pass

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __len__(self) -> Int:
        """Gets the size of the list.

        Returns:
            The number of elements on the variadic list.
        """
        return len(self._value)

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __getitem__[
        self_origin: ImmOrigin
    ](ref[self_origin] self, idx: Int) -> ref[
        # cast mutability of self to match the mutability of the element,
        # since that is what we want to use in the ultimate reference and
        # the union overall doesn't matter.
        origin_of(Self.origin, self_origin).unsafe_mut_cast[
            Self.elt_is_mutable
        ]()
    ] Self.T:
        """Gets a single element on the variadic list.

        Parameters:
            self_origin: The origin of the list.

        Args:
            idx: The index of the element to access on the list.

        Returns:
            A low-level pointer to the element on the list corresponding to the
            given index.
        """
        return self._value.unsafe_ptr()[unsafe_offset=idx][]

    def _write_elements[
        is_repr: Bool = False
    ](self, mut writer: Some[Writer]) where conforms_to(Self.T, Writable):
        writer.write_string("(")
        for i in range(len(self)):
            if i > 0:
                writer.write_string(", ")

            comptime if is_repr:
                self[i].write_repr_to(writer)
            else:
                self[i].write_to(writer)
        writer.write_string(")")

    @inline(.never)
    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the elements of this variadic list to a writer.

        Constraints:
            `T` must conform to `Writable`.

        Args:
            writer: The object to write to.
        """
        self._write_elements(writer)

    @inline(.never)
    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes the repr of this variadic list to a writer.

        Constraints:
            `T` must conform to `Writable`.

        Args:
            writer: The object to write to.
        """

        var self_ptr = Pointer(to=self)

        def write_fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_elements[is_repr=True](w)

        FormatStruct(writer, "VariadicList").params(
            TypeNames[Self.T](),
        ).fields(write_fields)

    def __iter__[
        self_origin: ImmOrigin
    ](
        ref[self_origin] self,
    ) -> _VariadicListIter[
        Self.T, Self.origin, self_origin, Self.is_owned
    ]:
        """Iterate over the list.

        Parameters:
            self_origin: The origin of the list.

        Returns:
            An iterator to the start of the list.
        """
        return {0, self}


# ===-----------------------------------------------------------------------===#
# VariadicPack
# ===-----------------------------------------------------------------------===#


@__transparent_wrapper
struct VariadicPack[
    elt_is_mutable: Bool,
    origin: Origin[mut=elt_is_mutable],
    element_trait: type_of(AnyType),
    //,
    is_owned: Bool,
    *Ts: element_trait,
](
    Copyable where not is_owned else "Cannot copy an owned variadic pack.",
    RegisterPassable,
    Sized,
    Writable where Ts.all_conforms_to[Writable](),
):
    """A utility class to access heterogeneous variadic function arguments.

    `VariadicPack` is used when you need to accept variadic arguments where each
    argument can have a different type, but all types conform to a common trait.
    Unlike `ParameterList` (which is homogeneous), `VariadicPack` allows each
    element to have a different concrete type.

    `VariadicPack` is essentially a heterogeneous tuple that gets lowered to a
    struct at runtime. Because `VariadicPack` is a heterogeneous tuple (not an
    array), each element can have a different size and memory layout, which
    means the compiler needs to know the exact type of each element at compile
    time to generate the correct memory layout and access code.

    Therefore, indexing into `VariadicPack` requires compile-time indices using
    `comptime for` loops, whereas indexing into `ParameterList` uses runtime
    indices.

    For example, in the following function signature, `*args: *ArgTypes` creates a
    `VariadicPack` because it uses a variadic type parameter `*ArgTypes` instead
    of a single type. The `*` before `ArgTypes` indicates that `ArgTypes` is a
    variadic type parameter, which means that the function can accept any number
    of arguments, and each argument can have a different type. This allows each
    argument to have a different type while all types must conform to the
    `Intable` trait.

    ```mojo
    def count_many_things[*ArgTypes: Intable](*args: *ArgTypes) -> Int:
        var total = 0

        # Must use comptime for loop because args is a VariadicPack
        comptime for i in range(args.__len__()):
            # Each args[i] has a different concrete type from *ArgTypes
            # The compiler generates specific code for each iteration
            total += Int(args[i])

        return total

    def main():
        print(count_many_things(Int8(5), UInt32(11), Int(12)))  # Prints: 28
    ```

    Parameters:
        elt_is_mutable: True if the elements of the list are mutable for an
                        mut or owned argument pack.
        origin: The origin of the underlying elements.
        element_trait: The trait that each element of the pack conforms to.
        is_owned: Whether the elements are owned by the pack. If so, the pack
                  will release the elements when it is destroyed.
        Ts: The list of types held by the argument pack.
    """

    comptime _mlir_type = __mlir_type[
        `!lit.ref.pack<:param_list<`,
        Self.element_trait,
        `> `,
        Self.Ts.values,
        `, `,
        Self.origin._mlir_origin,
        `>`,
    ]

    var _value: Self._mlir_type

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    @inline(.nodebug)
    # The raw pack carries origins, but initialization does not access them.
    def __init__(out self, value: Self._mlir_type) __accesses(none Self.origin):
        """Constructs a VariadicPack from the internal representation.

        Args:
            value: The argument to construct the pack with.
        """
        self._value = value

    @inline(.nodebug)
    def __init__(
        out self, *, copy: Self
    ) where not Self.is_owned else "Cannot copy an owned variadic pack.":
        """Copy construct the variadic pack.

        Args:
            copy: The pack to copy from.

        Constraints:
            The variadic pack must not be owned.
        """

        self._value = copy._value

    # The destructor for this type is trivial if not an "owned" pack.
    comptime __unsafe_is_trivially_deinitable: Bool = not Self.is_owned

    @inline(.nodebug)
    def __deinit__(deinit self):
        """Destructor that releases elements if owned."""

        comptime if Self.is_owned:
            comptime for i in reversed(range(Self.__len__())):
                comptime ElementType = Self.Ts[i]
                _constrained_conforms_to[
                    conforms_to(ElementType, Deinitable),
                    Parent=Self,
                    Element=ElementType,
                    parent_conforms_to="Deinitable",
                ]()
                comptime assert conforms_to(ElementType, Deinitable)

                # Safety: We own the elements in this pack.
                Pointer(to=self[i]).unsafe_mut_cast[
                    True
                ]().unsafe_deinit_pointee()

    def consume_elements[
        F: def[idx: Int](var elt: Self.Ts[idx])
    ](deinit self, elt_handler: F, /) where (
        Self.is_owned
    ) else "consume_elements may only be called on owned variadic packs":
        """Consume the variadic pack by transferring ownership of each element
        into the provided closure one at a time.  This is only valid on 'owned'
        variadic packs.

        Parameters:
            F: The type of the element handler closure.

        Args:
            elt_handler: A function that will be called for each element of the
                         pack.
        """

        comptime for i in range(Self.__len__()):
            var ptr = Pointer(to=self[i])
            # TODO: Cannot use Pointer.unsafe_take_pointee because it requires
            # the element to be Movable, which is not required here.
            elt_handler[i](
                __get_address_as_owned_value(ptr._get_kgen_pointer())
            )

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    @always_inline("builtin")
    @staticmethod
    def __len__() -> Int:
        """Return the VariadicPack length.

        Returns:
            The number of elements in the variadic pack.
        """
        return Self.Ts.length

    @inline(.always)
    def __len__(self) -> Int:
        """Return the VariadicPack length.

        Returns:
            The number of elements in the variadic pack.
        """
        return Self.__len__()

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __getitem_param__[
        index: Int
    ](self) -> ref[Self.origin._get_element[index]] Self.Ts[index]:
        """Return a reference to an element of the pack.

        Parameters:
            index: The element of the pack to return.

        Returns:
            A reference to the element.  The Pointer's mutability follows the
            mutability of the pack argument convention.
        """
        var litref_elt = __mlir_op.`lit.ref.pack.extract`[
            index=index.__mlir_index__()
        ](self._value)
        return __get_litref_as_mvalue(litref_elt)

    # ===-------------------------------------------------------------------===#
    # C Pack Utilities
    # ===-------------------------------------------------------------------===#

    # FIXME: bound by AnyType
    comptime _kgen_element_types = rebind[
        _MLIR.KGENParamListType[__mlir_type.`!kgen.type`]
    ](Self.Ts.values)
    """This is the element_types list lowered to `variadic<type>` type for kgen.
    """

    # FIXME: bound by AnyType
    comptime _variadic_pointer_types = __mlir_attr[
        `#kgen.param.expr<variadic_ptr_map, `,
        Self._kgen_element_types,
        `, 0: index>: `,
        _MLIR.KGENParamListType[__mlir_type.`!kgen.type`],
    ]
    """Use variadic_ptr_map to construct the type list of the !kgen.struct that
    the !lit.ref.pack will lower to.  It exposes the pointers introduced by the
    references.
    """
    comptime _kgen_pack_with_pointer_type = __mlir_type[
        `!kgen.struct<:param_list<type> `,
        Self._variadic_pointer_types,
        `>`,
    ]
    """This is the !kgen.struct type with pointer elements."""

    @doc_hidden
    @inline(.nodebug)
    def get_as_kgen_pack(self) -> Self._kgen_pack_with_pointer_type:
        """This rebinds `in_pack` to the equivalent `!kgen.struct` with kgen
        pointers."""
        return rebind[Self._kgen_pack_with_pointer_type](self._value)

    # FIXME: bound by AnyType
    comptime _variadic_with_pointers_removed = __mlir_attr[
        `#kgen.param.expr<variadic_ptrremove_map, `,
        Self._variadic_pointer_types,
        `>: `,
        _MLIR.KGENParamListType[__mlir_type.`!kgen.type`],
    ]
    comptime _loaded_kgen_pack_type = __mlir_type[
        `!kgen.struct<:param_list<type> `,
        Self._variadic_with_pointers_removed,
        `>`,
    ]
    """This is the `!kgen.struct` type that happens if one loads all the elements
    of the pack.
    """

    # Returns all the elements in a kgen.pack.
    # Useful for FFI, such as calling printf. Otherwise, avoid this if possible.
    @doc_hidden
    @inline(.nodebug)
    def get_loaded_kgen_pack(self) -> Self._loaded_kgen_pack_type:
        """This returns the stored KGEN pack after loading all of the elements.
        """
        return __mlir_op.`kgen.struct.load_indirect`(self.get_as_kgen_pack())

    def _write_to[
        start_origin: ImmOrigin,
        end_origin: ImmOrigin,
        sep_origin: ImmOrigin,
        *,
        is_repr: Bool = False,
    ](
        self,
        mut writer: Some[Writer],
        start: StringSpan[start_origin] = StaticString(""),
        end: StringSpan[end_origin] = StaticString(""),
        sep: StringSpan[sep_origin] = StaticString(", "),
    ) where Self.Ts.all_conforms_to[Writable]():
        """Writes a sequence of writable values from a pack to a writer with
        delimiters.

        This function formats a variadic pack of writable values as a delimited
        sequence, writing each element separated by the specified separator and
        enclosed by start and end delimiters.

        Parameters:
            start_origin: The origin of the open `StringSpan`.
            end_origin: The origin of the close `StringSpan`.
            sep_origin: The origin of the separator `StringSpan`.
            is_repr: Whether to use repr formatting for elements.

        Args:
            writer: The writer to write to.
            start: The starting delimiter.
            end: The ending delimiter.
            sep: The separator between items.
        """
        writer.write_string(start)

        comptime for i in range(self.__len__()):
            comptime if i != 0:
                writer.write_string(sep)

            comptime if is_repr:
                self[i].write_repr_to(writer)
            else:
                self[i].write_to(writer)
        writer.write_string(end)

    @inline(.never)
    def write_to(
        self,
        mut writer: Some[Writer],
    ) where Self.Ts.all_conforms_to[Writable]():
        """Writes the elements of this pack to a writer.

        Args:
            writer: The object to write to.
        """
        self._write_to(
            writer,
            start=StaticString("("),
            end=StaticString(")"),
        )

    @inline(.never)
    def write_repr_to(
        self,
        mut writer: Some[Writer],
    ) where Self.Ts.all_conforms_to[Writable]():
        """Writes the repr of the elements of this pack to a writer.

        Args:
            writer: The object to write to.
        """

        def fields(mut w: Some[Writer]) {imm}:
            self._write_to[is_repr=True](
                w,
                start=StaticString(""),
                end=StaticString(""),
            )

        FormatStruct(writer, "VariadicPack").params(
            TypeNames[*Self.Ts]()
        ).fields(fields)


@inline(.always)
def _call_with_dynamic_pack_pointers[
    ArgTrait: type_of(AnyType),
    Args: TypeList[Trait=ArgTrait, ...],
    RetType: AnyType,
    RaiseType: AnyType,
    MakeElemPtr: def[idx: Int]() -> Pointer[Args[idx], MutUnsafeAnyOrigin],
    //,
    user_func: def(*args: *Args) thin raises RaiseType -> RetType,
](make_elem_ptr: MakeElemPtr) raises RaiseType -> RetType:
    """Call `user_func` using a `VariadicPack` whose elements are initialized
    by per-index calls to `make_elem_ptr`.

    Ordinarily, the compiler constructs `VariadicPack` values automatically and
    implicitly from the syntax of argument sequences when calling a function
    that takes a `*args: *Ts` argument pack. This is a language feature, and
    not directly exposed programmatically.

    However, in some uncommon situations, it is useful to be able to initialize
    the elements in such a pack from dynamic data at runtime.

    The `make_elem_ptr` closure will be invoked exactly once for each type in
    `Args`, with `idx` values in ascending order.

    Parameters:
        Args: The argument types accepted by `user_func`.
        RetType: Type returned by the closure to be called.
        MakeElemPtr: Element initialization function.
        user_func: The user function to call with the dynamically initialized
            argument pack.

    Args:
        make_elem_ptr: Closure returning a pointer to the pack argument value
            for a given index. The pointer origin must be valid for the duration
            of the call to `user_func`.
    """
    var borrowed = _create_dynamic_pack[Args](make_elem_ptr)
    return user_func(*borrowed)


# TODO(MSTDL-3177): Take a caller specified origin instead of MutUnsafeAnyOrigin
@inline(.always)
def _create_dynamic_pack[
    ArgTrait: type_of(AnyType),
    //,
    Args: TypeList[Trait=ArgTrait, ...],
](
    init_element_func: Some[
        def[idx: Int]() -> Pointer[Args[idx], MutUnsafeAnyOrigin]
    ],
) -> VariadicPack[
    origin=MutUnsafeAnyOrigin,
    element_trait=ArgTrait,
    False,
    *Args,
]:
    """Constructs a borrowed `VariadicPack` from per-element pointers.

    The closure is invoked exactly once for each type in `Args`, in ascending
    index order.

    Parameters:
        Args: The pack element types.

    Args:
        init_element_func: Returns the pointer for a given pack element. Each
            pointer must remain valid while the returned pack is used.

    Returns:
        The dynamically constructed borrowed pack.
    """
    comptime ToPointer[T: ArgTrait]: ImplicitlyCopyable & Deinitable = Pointer[
        T, MutUnsafeAnyOrigin
    ]

    # The tuple cannot be default constructed because `Pointer` is not default
    # constructible. The tuple however is initialized in the loop below.
    var pointers: Tuple[*Args.Map[ToPointer]()]
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(pointers))

    # Get a pointer to each pack element value. It's up to the caller
    # to ensure that these pointers are valid for the duration of this function.
    comptime for i in range(Args.length):
        var element = init_element_func[i]()
        # FIXME(MOCO-4635): This rebind is needed to work around a type folding bug
        pointers[i] = rebind[type_of(pointers[i])](element)

    # Construct a pack from the initialized locals
    comptime BorrowedPack = VariadicPack[
        origin=MutUnsafeAnyOrigin,
        element_trait=ArgTrait,
        False,
        *Args,
    ]
    var pack = BorrowedPack(
        __mlir_op.`lit.ref.pack.from_pointer_pack`[
            _type=BorrowedPack._mlir_type
        ](pointers._mlir_value)
    )

    return pack^
