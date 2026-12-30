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
"""Iteration traits and utilities: Iterable, IterableOwned, Iterator,
enumerate, zip, map, filter.

This package defines the core iteration protocol for Mojo through the
`Iterable`, `IterableOwned`, and `Iterator` traits. Types that conform to
these traits can be used with `for` loops and iteration utilities like
`enumerate()`, `zip()`, `map()`, and `filter()`.

The iteration protocol consists of three key traits:

- `Iterable`: Types that can produce an iterator by borrowing (`ref self`).
  The iterator borrows the collection and yields references or copies of
  elements without consuming the source.
- `IterableOwned`: Types that can produce an iterator by taking ownership
  (`var self`). The iterator consumes the collection, taking ownership of
  its elements.
- `Iterator`: Types that can produce a sequence of values one at a time.

Examples:

```mojo
from std.iter import enumerate, zip, map

# Enumerate with index
var items = ["a", "b", "c"]
for index, value in enumerate(items):
    print(index, value)

# Zip multiple iterables
var numbers = [1, 2, 3]
var letters = ["x", "y", "z"]
for num, letter in zip(numbers, letters):
    print(num, letter)

# Map a function over an iterable
var values = [1, 2, 3, 4]
for squared in map(values, lambda (x: Int) -> Int: x * x):
    print(squared)
```
"""

import std.memory
from std.builtin.rebind import downcast


from std.builtin.variadics import TypeList
from std.os import abort


# ===-----------------------------------------------------------------------===#
# Iterable
# ===-----------------------------------------------------------------------===#


trait Iterable:
    """Describes a type that can produce an iterator by borrowing.

    Conforming types implement `__iter__(ref self)`, which borrows the
    collection (immutably or mutably, depending on the call-site origin) and
    returns an iterator whose elements may reference the source data. The
    collection remains usable after iteration.
    """

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator
    """The iterator type returned when borrowing this collection.

    Parameterized on the mutability and origin so the iterator
    can yield references tied to the source collection's origin.
    """

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        """Borrows the collection and returns an iterator over its elements.

        Returns:
            An iterator over the elements.
        """
        ...


trait IterableOwned:
    """Describes a type that can produce an iterator by giving up ownership.

    Conforming types implement `__iter__(var self)`, which takes the collection
    by value and returns an iterator that owns the underlying data.

    Use `IterableOwned` when the caller no longer needs the collection after
    iteration, or when yielding owned elements is more natural (e.g. draining
    a temporary result).
    """

    comptime IteratorOwnedType: Iterator
    """The iterator type returned when the collection is consumed."""

    def __iter__(var self) -> Self.IteratorOwnedType:
        """Consumes the collection and returns an iterator over its elements.

        Returns:
            An iterator that owns the collection's elements.
        """
        ...


# ===-----------------------------------------------------------------------===#
# Iterator
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct StopIteration(TrivialRegisterPassable, Writable):
    """A custom error type for Iterator's that run out of elements."""

    def write_to(self, mut writer: Some[Writer]):
        """This always writes "StopIteration".

        Args:
            writer: The writer to write to.
        """
        writer.write("StopIteration")


trait Iterator(Deinitable, Movable):
    """The `Iterator` trait describes a type that can be used as an
    iterator, e.g. in a `for` loop.
    """

    comptime Element: Movable

    def __iter__(var self) -> Self:
        """Returns the iterator.

        Returns:
            An iterator.
        """
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        """Returns the next element from the iterator.

        Raises:
            StopIteration if there are no more elements.

        Returns:
            The next element.
        """
        ...

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        """Returns bounds `[lower, upper]` for the remaining iterator length.

        This helps collections pre-allocate memory when constructed from iterators.
        The default implementation returns `(0, None)`.

        Returns:
            A tuple where the first element is the lower bound and the second
            is an optional upper bound (`None` means unknown or `upper > Int.max`).

        Safety:

        If the upper bound is not None, implementations must ensure that `lower <= upper`.
        The bounds are hints only - iterators may not comply with them. Never omit safety
        checks when using `bounds` to build collections.

        Examples:

        ```mojo
        from std.iter import Iterator

        def preallocate[I: Iterator](mut iter: I) -> List[Int]:
            var lower, _upper = iter.bounds()
            # Pre-allocate based on estimated iterator length
            return List[Int](capacity=lower)
        ```
        """
        return (0, None)

    def nth(var self, n: Int) -> Optional[Self.Element]:
        """Advances the iterator by `n` elements (destroying them) and returns
        the next element, or `None` if the iterator is exhausted first.

        Args:
            n: The 0-indexed position of the element to return. Must be
                non-negative.

        Returns:
            The element at index `n`, or `None` if the iterator has fewer than
            `n + 1` remaining elements.

        Constraints:
            `Self.Element` must conform to `Deinitable` so the
            intermediate elements can be discarded.

        Examples:

        ```mojo
        var l = [10, 20, 30, 40]
        print(iter(l).nth(0).value())   # 10
        print(iter(l).nth(3).value())   # 40
        var missing = iter(l).nth(10)   # None
        ```
        """
        # `Self.Element` is only declared `Movable` on the trait, so a
        # bare `_ = self.__next__()` won't type-check without this assertion.
        # Drop this workaround once MOCO-3947 lets us put the bound in a
        # `where` clause on the method.
        comptime assert conforms_to(Self.Element, Deinitable)

        debug_assert[assert_mode="safe"](n.ge(0), "nth: n must be non-negative")
        try:
            for _ in range(n):
                _ = self.__next__()
            return self.__next__()
        except StopIteration:
            return None

    def count(var self) -> Int:
        """Consumes the iterator and returns how many elements it yielded.

        Each element is advanced past and destroyed, so the iterator is
        exhausted afterwards. Unlike `len()`, which is O(1), this walks the
        whole iterator. An iterator that can compute its remaining length
        cheaply can override this method.

        Returns:
            The number of elements the iterator yielded before it stopped.

        Preconditions:
            The iterator must yield at most `Int.max` elements.

        Constraints:
            `Self.Element` must conform to `Deinitable` so the elements can
            be discarded.

        Performance:
            O(n), where n is the number of remaining elements.

        Examples:

        ```mojo
        var nums = [10, 20, 30]
        print(iter(nums).count())  # 3
        ```
        """
        # Same workaround as `nth`: drop it once MOCO-3947 lets us put the
        # bound in a `where` clause on the method.
        comptime assert conforms_to(Self.Element, Deinitable)
        comptime if conforms_to(Self, Sized):
            return len(self)

        var n = 0
        try:
            while True:
                _ = self.__next__()
                # TODO: Figure out if this should be a debug or safe check
                assert n != Int.max, "Iterator.count: overflow encountered"
                n += 1
        except StopIteration:
            pass
        return n

    def last(var self) -> Optional[Self.Element]:
        """Consumes the iterator and returns its last element.

        Each element before the last is advanced past and destroyed, so the
        iterator is exhausted afterwards. An iterator that can reach its last
        element directly, such as one over a contiguous buffer, can override
        this method.

        Returns:
            The last element, or `None` if the iterator is empty.

        Constraints:
            `Self.Element` must conform to `Deinitable` so the earlier
            elements can be discarded.

        Performance:
            O(n), where n is the number of remaining elements.

        Examples:

        ```mojo
        var nums = [10, 20, 30]
        if case .some(value) = iter(nums).last():
            print(value)  # 30
        ```
        """
        # Same workaround as `nth`: drop it once MOCO-3947 lets us put the
        # bound in a `where` clause on the method.
        comptime assert conforms_to(Self.Element, Deinitable)

        # TODO(MOCO-2664): Pass a closure written here once a default trait
        # method can define one over `Self.Element`.
        return _last(self^)

    def fold[
        E: AnyType, //, Accumulator: Movable
    ](
        var self,
        var initial: Accumulator,
        folder: Some[
            def(var Accumulator, var Self.Element) raises E -> Accumulator
        ],
    ) raises E -> Accumulator:
        """Combines the elements into one value, starting from `initial`.

        Consumes the iterator. Calls `folder(accumulator, element)` once per
        element, in order, and uses each result as the accumulator for the
        next call. If `folder` raises, `fold()` stops and propagates the
        error. If `folder` doesn't raise, neither does `fold()`.

        Parameters:
            E: The type of error that `folder` raises, inferred from
                `folder`.
            Accumulator: The type of the accumulated value.

        Args:
            initial: The starting value of the accumulator.
            folder: The function that combines the accumulator with the next
                element and returns the new accumulator.

        Returns:
            The final accumulator, or `initial` if the iterator is empty.

        Raises:
            E: If `folder` raises for any element.

        Examples:

        ```mojo
        var nums = [1, 2, 3, 4]
        var product = iter(nums).fold(1, Int.__mul__)
        print(product)  # 24
        ```
        """
        var acc = initial^
        while True:
            var element: Self.Element
            try:
                element = self.__next__()
            except StopIteration:
                return acc^
            acc = folder(acc^, element^)

    def reduce[
        E: AnyType, //
    ](
        var self,
        reducer: Some[
            def(var Self.Element, var Self.Element) raises E -> Self.Element
        ],
    ) raises E -> Optional[Self.Element]:
        """Combines the elements into one value, starting from the first one.

        Consumes the iterator. Behaves like `fold()` with the first element
        as the initial accumulator. If `reducer` raises, `reduce()` stops and
        propagates the error. If `reducer` doesn't raise, neither does
        `reduce()`.

        Parameters:
            E: The type of error that `reducer` raises, inferred from
                `reducer`.

        Args:
            reducer: The function that combines the accumulator with the next
                element and returns the new accumulator.

        Returns:
            The final accumulator, or `None` if the iterator is empty.

        Raises:
            E: If `reducer` raises for any element.

        Examples:

        ```mojo
        var nums = [3, 1, 4, 1, 5]
        var largest = iter(nums).reduce(
            lambda (a: Int, b: Int) -> Int: max(a, b)
        )
        if case .Some(value) = largest:
            print(value)  # 5
        ```
        """
        var first: Self.Element
        try:
            first = self.__next__()
        except StopIteration:
            return None
        return self^.fold(first^, reducer)


@inline(.always)
def _last[
    I: Iterator
](var iterator: I) -> Optional[I.Element] where conforms_to(
    I.Element, Deinitable
):
    return iterator^.reduce(_keep_newer[I.Element])


@inline(.always)
def _keep_newer[T: Movable & Deinitable](var _older: T, var newer: T) -> T:
    return newer^


@inline(.always)
def iter(
    var iterable: Some[IterableOwned],
) -> type_of(iterable).IteratorOwnedType:
    """Constructs an owned iterator from an iterable.

    Args:
        iterable: The iterable to construct the iterator from.

    Returns:
        An owned iterator for the given iterable.
    """
    return iterable^.__iter__()


@inline(.always)
def iter[
    IterableType: Iterable
](ref iterable: IterableType) -> IterableType.IteratorType[origin_of(iterable)]:
    """Constructs a borrowed iterator from an iterable.

    Parameters:
        IterableType: The type of the iterable.

    Args:
        iterable: The iterable to construct the iterator from.

    Returns:
        A borrowed iterator for the given iterable.
    """
    return iterable.__iter__()


@inline(.always)
def next[
    IteratorType: Iterator
](mut iterator: IteratorType) raises StopIteration -> IteratorType.Element:
    """Advances the iterator and returns the next element.

    Parameters:
        IteratorType: The type of the iterator.

    Args:
        iterator: The iterator to advance.

    Returns:
        The next element from the iterator.

    Raises:
        StopIteration: If the iterator is exhausted.
    """
    return iterator.__next__()


# ===-----------------------------------------------------------------------===#
# empty
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _Empty[T: Movable](
    Copyable,
    Iterable,
    IterableOwned,
    Iterator,
):
    """Iterator that yields nothing."""

    comptime Element = Self.T

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self

    comptime IteratorOwnedType: Iterator = Self

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        raise StopIteration()

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return Tuple(0, Optional(0))


@inline(.always)
def empty[T: Movable]() -> _Empty[T]:
    """Creates an iterator that yields nothing.

    Parameters:
        T: Type of the iterator's notional elements.

    Returns:
        An iterator that yields nothing.
    """
    return _Empty[T]()


# ===-----------------------------------------------------------------------===#
# once
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _Once[T: Movable & Deinitable](
    Copyable where conforms_to(T, Copyable),
    Iterable where conforms_to(T, Copyable),
    IterableOwned,
    Iterator,
    Movable,
):
    """An iterator that yields an element exactly once."""

    comptime Element = Self.T

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self

    comptime IteratorOwnedType: Iterator = Self

    var _inner: Optional[Self.T]

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.Element, Copyable
    ):
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        if not self._inner:
            raise StopIteration()
        return self._inner.unsafe_take()

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return self._inner.bounds()


@inline(.always)
def once[T: Movable & Deinitable, //](var element: T, /) -> _Once[T]:
    """Creates an iterator that yields an element exactly once.

    Parameters:
        T: The type of the element to be yielded exactly once.

    Args:
        element: The element to be yielded exactly once.

    Returns:
        An iterator that yields the specified element exactly once.
    """
    return _Once(Optional(element^))


# ===-----------------------------------------------------------------------===#
# enumerate
# ===-----------------------------------------------------------------------===#


struct _Enumerate[InnerIteratorType: Iterator](
    Copyable where conforms_to(InnerIteratorType, Copyable),
    Iterable where conforms_to(InnerIteratorType, Copyable),
    IterableOwned,
    Iterator,
):
    """An iterator that yields tuples of the index and the element of the
    original iterator.
    """

    comptime Element = Tuple[Int, Self.InnerIteratorType.Element]
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self
    var _inner: Self.InnerIteratorType
    var _count: Int

    def __init__(
        out self, var iterator: Self.InnerIteratorType, *, start: Int = 0
    ):
        self._inner = iterator^
        self._count = start

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.InnerIteratorType, Copyable
    ):
        return self.copy()

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    # Inlined so an `enumerate` loop compiles like an index loop. Otherwise the
    # loop can call `__next__` per element or keep testing a `StopIteration`
    # flag. `.nodebug` because `.always` keeps that flag with debug info.
    @inline(.nodebug)
    def __next__(mut self) raises StopIteration -> Self.Element:
        # This raises on error.
        var elt = next(self._inner)
        var count = self._count
        self._count += 1
        return count, elt^

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return self._inner.bounds()


@inline(.always)
def enumerate[
    IterableType: Iterable
](ref iterable: IterableType, *, start: Int = 0) -> _Enumerate[
    IterableType.IteratorType[origin_of(iterable)]
]:
    """Returns an iterator that yields tuples of the index and the element of
    the original iterator.

    Parameters:
        IterableType: The type of the iterable.

    Args:
        iterable: An iterable object (e.g., list, string, etc.).
        start: The starting index for enumeration (default is 0).

    Returns:
        An enumerate iterator that yields tuples of `(index, element)`.

    Examples:

    ```mojo
    var l = ["hey", "hi", "hello"]
    for i, elem in enumerate(l):
        print(i, elem)
    ```
    """
    return _Enumerate(iter(iterable), start=start)


@inline(.always)
def enumerate(
    var iterable: Some[IterableOwned], *, start: Int = 0
) -> _Enumerate[type_of(iterable).IteratorOwnedType]:
    """Returns an iterator that yields tuples of the index and the element of
    the original iterator, consuming the iterable.

    Args:
        iterable: An iterable object to consume and enumerate.
        start: The starting index for enumeration (default is 0).

    Returns:
        An enumerate iterator that yields tuples of `(index, element)`.
    """
    return _Enumerate(iter(iterable^), start=start)


# ===-----------------------------------------------------------------------===#
# zip
# ===-----------------------------------------------------------------------===#


struct _ZipIterator[origin: Origin, *Ts: Iterator](
    Copyable where conforms_to(Tuple[*Ts], Copyable),
    Iterable where conforms_to(Tuple[*Ts], Copyable),
    IterableOwned,
    Iterator,
):
    """Yields tuples of elements drawn in lockstep from its inner iterators.

    Iteration stops as soon as any inner iterator raises `StopIteration`.
    When that happens mid-tuple, any elements already produced for the
    current tuple are destroyed before propagating the exception, which is
    why each element type in `Ts` must be `Deinitable`.

    Parameters:
        origin: The origin from which the inner iterators were produced.
            Used by the `zip()` factory overloads to thread lifetime info
            into the borrowed iterator types in `Ts`, and set to
            `MutUnsafeUntrackedOrigin` by the owning overload since its iterators
            own their data.
        Ts: The inner iterator types being zipped. Each must conform to
            `Iterator` and its `Element` must be `Deinitable`.
    """

    comptime _InjectedValues = Tuple[*Self.Ts]
    var _values: Self._InjectedValues

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self
    comptime _Mapper[T: Iterator] = T.Element
    comptime Element = Tuple[
        *TypeList[Trait=Iterator, Self.Ts.values]().Map[Self._Mapper]()
    ]

    @inline(.always)
    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Tuple[*Self.Ts], Copyable
    ):
        return self.copy()

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        var initialized = 0
        var res: Self.Element
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))
        try:
            comptime for i in range(Self._InjectedValues.__len__()):
                Pointer(to=res[i]).unsafe_write(
                    rebind_var[type_of(res[i])](next(self._values[i]))
                )
                initialized += 1
            return res^
        except StopIteration:
            comptime for i in range(Self._InjectedValues.__len__()):
                comptime assert conforms_to(type_of(res[i]), Deinitable)
                if i < initialized:
                    Pointer(to=res[i]).unsafe_deinit_pointee()

            std.memory.unsafe_forget_deinit(res^)
            raise

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var res_lower = Int.max
        var res_upper = Optional[Int](None)
        comptime for i in range(Self._InjectedValues.__len__()):
            var lower, upper = self._values[i].bounds()
            res_lower = min(res_lower, lower)
            if case .some(upper) = upper:
                res_upper = min(res_upper.or_else(Int.max), upper)

        return (res_lower, res_upper)


def zip[
    *Ts: Iterable
](
    *iterables: *Ts,
    out res: _ZipIterator[
        iterables.origin, *_iterable_to_iterator[iterables.origin, *Ts]
    ],
) where res.Ts.all_conforms_to[Deinitable]():
    """Returns an iterator that yields tuples of the elements of the original
    iterables.

    Parameters:
        Ts: The type of the iterables.

    Args:
        iterables: The iterables.

    Returns:
        A zip iterator that yields tuples of elements from all iterables.

    Examples:

    ```mojo
    var l = ["hey", "hi", "hello"]
    var l2 = [10, 20, 30]
    for a, b in zip(l, l2):
        print(a, b)
    ```
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))

    comptime for i in range(res._InjectedValues.__len__()):
        Pointer(to=res._values[i]).unsafe_write(
            rebind_var[type_of(res._values[i])](iter(iterables[i]))
        )


def zip[
    *Ts: IterableOwned
](
    var *iterables: *Ts,
    out res: _ZipIterator[
        MutUnsafeUntrackedOrigin, *_iterable_owned_to_iterator[*Ts]
    ],
) where res.Ts.all_conforms_to[Deinitable]():
    """Returns an iterator that yields tuples of the elements of the original
    iterables.

    Parameters:
        Ts: The type of the iterables.

    Args:
        iterables: The iterables.

    Returns:
        A zip iterator that yields tuples of elements from all iterables.

    Examples:

    ```mojo
    for a, b in zip(["hey", "hi", "hello"], [10, 20, 30]):
        print(a, b)
    ```
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))

    def init_elt[idx: Int](var elt: iterables.Ts[idx]) {mut res}:
        Pointer(to=res._values[idx]).unsafe_write(
            rebind_var[type_of(res._values[idx])](iter(elt^))
        )

    iterables^.consume_elements(init_elt)


# ===-----------------------------------------------------------------------===#
# map
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _MapIterator[
    OutputType: Copyable,
    InnerIteratorType: Iterator,
    //,
    Function: def(var InnerIteratorType.Element) -> OutputType,
](
    Copyable where conforms_to(InnerIteratorType, Copyable) and conforms_to(
        Function, Copyable
    ),
    Iterable where conforms_to(InnerIteratorType, Copyable) and conforms_to(
        Function, Copyable
    ),
    IterableOwned,
    Iterator,
):
    comptime Element = Self.OutputType
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self

    var _inner: Self.InnerIteratorType
    var _function: Self.Function

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.InnerIteratorType, Copyable
    ) and conforms_to(Self.Function, Copyable):
        return self.copy()

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        return self._function(next(self._inner))

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return self._inner.bounds()


@inline(.always)
def map[
    origin: ImmOrigin,
    IterableType: Iterable,
    ResultType: Copyable,
    //,
    Function: def(var IterableType.IteratorType[origin].Element) -> ResultType,
](ref[origin] iterable: IterableType, var function: Function) -> _MapIterator[
    Function
]:
    """Returns an iterator that applies `function` to each element of the input
    iterable.

    Parameters:
        origin: The origin of the iterable.
        IterableType: The type of the iterable.
        ResultType: The return type of the function.
        Function: The type of the function to apply to each element.

    Args:
        iterable: The iterable to map over.
        function: The function to apply to each element.

    Returns:
        A map iterator that yields the results of applying `function` to each
        element.

    Examples:

    ```mojo
    var l = [1, 2, 3]
    var m = map(l, lambda (x: Int) -> Int: x + 1)

    # outputs:
    # 2
    # 3
    # 4
    for elem in m:
        print(elem)
    ```
    """
    return {
        iter(iterable),
        function^,
    }


@inline(.always)
def map[
    IterableType: IterableOwned,
    ResultType: Copyable,
    //,
    Function: def(var IterableType.IteratorOwnedType.Element) -> ResultType,
](var iterable: IterableType, var function: Function) -> _MapIterator[Function]:
    """Returns an iterator that applies `function` to each element of the input
    iterable, consuming the iterable.

    Parameters:
        IterableType: The type of the iterable.
        ResultType: The return type of the function.
        Function: The type of the function to apply to each element.

    Args:
        iterable: The iterable to consume and map over.
        function: The function to apply to each element.

    Returns:
        A map iterator that yields the results of applying `function` to each
        element.
    """
    return {iter(iterable^), function^}


# ===-----------------------------------------------------------------------===#
# filter
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _FilterIterator[
    InnerIteratorType: Iterator,
    //,
    Function: def(InnerIteratorType.Element) -> Bool,
](
    Copyable where conforms_to(InnerIteratorType, Copyable) and conforms_to(
        Function, Copyable
    ),
    Iterable where conforms_to(InnerIteratorType, Copyable) and conforms_to(
        Function, Copyable
    ),
    IterableOwned,
    Iterator,
) where conforms_to(
    InnerIteratorType.Element, Deinitable
):
    comptime Element = Self.InnerIteratorType.Element
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self

    var _inner: Self.InnerIteratorType
    var _function: Self.Function

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.InnerIteratorType, Copyable
    ) and conforms_to(Self.Function, Copyable):
        return self.copy()

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        while True:
            var element = next(self._inner)
            if self._function(element):
                return element^

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return (0, self._inner.bounds()[1])


@inline(.always)
def filter[
    origin: ImmOrigin,
    IterableType: Iterable,
    //,
    Function: def(IterableType.IteratorType[origin].Element) -> Bool,
](
    ref[origin] iterable: IterableType, var function: Function
) -> _FilterIterator[Function] where conforms_to(
    IterableType.IteratorType[origin].Element, Deinitable
):
    """Returns an iterator that yields the elements of the input iterable for
    which `function` returns `True`.

    Parameters:
        origin: The origin of the iterable.
        IterableType: The type of the iterable.
        Function: The type of the predicate.

    Args:
        iterable: The iterable to filter.
        function: The predicate that decides whether to keep each element.

    Returns:
        A filter iterator that yields the elements `function` accepts.

    Examples:

    ```mojo
    var l = [1, 2, 3, 4]

    # outputs:
    # 2
    # 4
    for elem in filter(l, lambda (x: Int) -> Bool: x % 2 == 0):
        print(elem)
    ```
    """
    return {
        iter(iterable),
        function^,
    }


@inline(.always)
def filter[
    IterableType: IterableOwned,
    //,
    Function: def(IterableType.IteratorOwnedType.Element) -> Bool,
](var iterable: IterableType, var function: Function) -> _FilterIterator[
    Function
] where conforms_to(IterableType.IteratorOwnedType.Element, Deinitable):
    """Returns an iterator that yields the elements of the input iterable for
    which `function` returns `True`, consuming the iterable.

    Parameters:
        IterableType: The type of the iterable.
        Function: The type of the predicate.

    Args:
        iterable: The iterable to consume and filter.
        function: The predicate that decides whether to keep each element.

    Returns:
        A filter iterator that yields the elements `function` accepts.
    """
    return {iter(iterable^), function^}


# ===-----------------------------------------------------------------------===#
# peekable
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _PeekableIterator[InnerIterator: Iterator](
    Copyable where conforms_to(InnerIterator, Copyable) and conforms_to(
        InnerIterator.Element, Copyable
    ),
    Iterable where conforms_to(InnerIterator, Copyable) and conforms_to(
        InnerIterator.Element, Copyable
    ),
    IterableOwned,
    Iterator,
) where conforms_to(InnerIterator.Element, Deinitable):
    comptime Element = Self.InnerIterator.Element
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self

    var _inner: Self.InnerIterator
    var _next: Optional[Self.Element]

    def __init__(out self, var inner: Self.InnerIterator):
        self._inner = inner^
        self._next = None

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.InnerIterator, Copyable
    ) and conforms_to(Self.InnerIterator.Element, Copyable):
        return self.copy()

    @inline(.always)
    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Self.Element:
        if self._next:
            return self._next.unsafe_take()
        return next(self._inner)

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var peek_len = 1 if self._next else 0
        var lower, upper = self._inner.bounds()
        if case .some(upper) = upper:
            return (lower + peek_len, upper + peek_len)
        else:
            return (lower + peek_len, None)

    def peek(
        mut self,
    ) -> Optional[Pointer[Self.Element, ImmOrigin(origin_of(self._next[]))]]:
        if not self._next:
            try:
                self._next = next(self._inner)
            except:
                return None
        return ImmPointer[Self.Element](to=self._next.unsafe_value())


def peekable(
    ref iterable: Some[Iterable],
) -> _PeekableIterator[
    type_of(iterable).IteratorType[origin_of(iterable)]
] where conforms_to(
    type_of(iterable).IteratorType[origin_of(iterable)].Element,
    Deinitable,
):
    """Returns a peekable iterator that can use the `peek` method to look ahead
    at the next element without advancing the iterator.

    Args:
        iterable: The iterable to create a peekable iterator from.

    Returns:
        A peekable iterator.
    """
    return {iter(iterable)}


def peekable(
    var iterable: Some[IterableOwned],
) -> _PeekableIterator[type_of(iterable).IteratorOwnedType] where conforms_to(
    type_of(iterable).IteratorOwnedType.Element,
    Deinitable,
):
    """Returns a peekable iterator that can use the `peek` method to look ahead
    at the next element without advancing the iterator, consuming the iterable.

    Args:
        iterable: The iterable to consume and create a peekable iterator from.

    Returns:
        A peekable iterator.
    """
    return {iter(iterable^)}


# ===-----------------------------------------------------------------------===#
# chain
# ===-----------------------------------------------------------------------===#

comptime _all_yield_same_ref_condition[
    T0: Movable, origin: Origin, T: Iterable
] = T.IteratorType[origin].Element == T0

comptime _all_yield_same_ref[origin: Origin, *Ts: Iterable]: Bool = Ts.all[
    _all_yield_same_ref_condition[Ts[0].IteratorType[origin].Element, origin, _]
]()

comptime _all_yield_same_owned_condition[
    T0: Movable, T: IterableOwned
] = T.IteratorOwnedType.Element == T0

comptime _all_yield_same_owned[*Ts: IterableOwned]: Bool = Ts.all[
    _all_yield_same_owned_condition[Ts[0].IteratorOwnedType.Element, _]
]()


struct _ChainedIterator[*Ts: Iterator](
    Copyable where conforms_to(Tuple[*Ts], Copyable),
    Iterable where conforms_to(Tuple[*Ts], Copyable),
    IterableOwned,
    Iterator,
):
    comptime _Iterators = Tuple[*Self.Ts]
    var _idx: Int
    var _iterators: Self._Iterators

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    comptime IteratorOwnedType: Iterator = Self
    comptime Element = Self.Ts[0].Element

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Tuple[*Self.Ts], Copyable
    ):
        return self.copy()

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    @inline(.always)
    def __next__(mut self) raises StopIteration -> Self.Element:
        comptime for i in range(Self._Iterators.__len__()):
            if self._idx <= i:
                try:
                    return rebind_var[Self.Element](next(self._iterators[i]))
                except:
                    self._idx += 1
        raise StopIteration()

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var final_lb = 0
        var final_ub = Optional(0)
        comptime for i in range(Self._Iterators.__len__()):
            if self._idx > i:
                continue

            var lb, ub = self._iterators[i].bounds()
            final_lb = final_lb + min(lb, Int.max - final_lb)
            match (final_ub, ub):
                case (.some(total), .some(upper)):
                    final_ub = total + min(upper, Int.max - total)
                case _:
                    final_ub = None
        return final_lb, final_ub


def chain[
    *Ts: Iterable
](
    *iterables: *Ts,
    out res: _ChainedIterator[*_iterable_to_iterator[iterables.origin, *Ts]],
) where _all_yield_same_ref[iterables.origin, *Ts]:
    """Chains multiple iterables that return the same type.

    Parameters:
        Ts: The iterator types.

    Args:
        iterables: The iterables.

    Returns:
        The chained iterator.
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))
    res._idx = 0

    comptime for i in range(res._Iterators.__len__()):
        Pointer(to=res._iterators[i]).unsafe_write(
            rebind_var[type_of(res._iterators[i])](iter(iterables[i]))
        )


def chain[
    *Ts: IterableOwned
](
    var *iterables: *Ts,
    out res: _ChainedIterator[*_iterable_owned_to_iterator[*Ts]],
) where _all_yield_same_owned[*Ts]:
    """Chains multiple iterables that return the same type.

    Parameters:
        Ts: The iterator types.

    Args:
        iterables: The iterables.

    Returns:
        The chained iterator.
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))
    res._idx = 0

    def init_elt[idx: Int](var elt: iterables.Ts[idx]) {mut res}:
        Pointer(to=res._iterators[idx]).unsafe_write(
            rebind_var[type_of(res._iterators[idx])](iter(elt^))
        )

    iterables^.consume_elements(init_elt)


# ===-----------------------------------------------------------------------===#
# utilities
# ===-----------------------------------------------------------------------===#


comptime _MapIterableIterator[origin: Origin, T: Iterable] = T.IteratorType[
    origin
]
comptime _iterable_to_iterator[origin: Origin, *Ts: Iterable] = TypeList[
    Trait=Iterable, Ts.values
]().Map[_MapIterableIterator[origin, ...]]()

comptime _MapIterableOwnedIterator[T: IterableOwned] = T.IteratorOwnedType
comptime _iterable_owned_to_iterator[*Ts: IterableOwned] = TypeList[
    Trait=IterableOwned, Ts.values
]().Map[_MapIterableOwnedIterator]()
