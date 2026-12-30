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
"""Implements various testing utils.

You can import these APIs from the `testing` package. For example:

```mojo
from std.testing import assert_true

def main() raises:
    x = 1
    y = 2
    try:
        assert_true(x==1)
        assert_true(y==2)
        assert_true((x+y)==3)
        print("All assertions succeeded")
    except e:
        print("At least one assertion failed:")
        print(e)
```
"""

from std.math import isclose

from std.reflection import call_location, SourceLocation
from std.python import PythonObject
from std.utils._ansi import Color, Text

# ===----------------------------------------------------------------------=== #
# Assertions
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _assert_error[T: Writable](msg: T, loc: SourceLocation) -> Error:
    return Error(loc.prefix(t"AssertionError: {msg}"))


@inline(.always)
def assert_true[
    T: Boolable, //
](
    val: T,
    msg: String = "condition was unexpectedly False",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input value is True and raises an Error if it's not.

    Parameters:
        T: The type of the value argument.

    Args:
        val: The value to assert to be True.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if not val:
        raise _assert_error(msg, location.or_else(call_location()))


@inline(.always)
def assert_false[
    T: Boolable, //
](
    val: T,
    msg: String = "condition was unexpectedly True",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input value is False and raises an Error if it's not.

    Parameters:
        T: The type of the value argument.

    Args:
        val: The value to assert to be False.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if val:
        raise _assert_error(msg, location.or_else(call_location()))


@inline(.always)
def assert_equal[
    T: Equatable & Writable,
    //,
](
    lhs: T,
    rhs: T,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input values are equal. If it is not then an Error
    is raised.

    Parameters:
        T: The type of the input values.

    Args:
        lhs: The lhs of the equality.
        rhs: The rhs of the equality.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if lhs != rhs:
        raise _assert_cmp_error["`left == right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_equal[
    T: Equatable & Writable,
    //,
](
    lhs: Optional[T],
    rhs: T,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that an `Optional` holds a value equal to `rhs`. If it is empty
    or holds a different value, an Error is raised.

    Parameters:
        T: The type of the value the `Optional` holds.

    Args:
        lhs: The `Optional` to check.
        rhs: The value `lhs` must hold.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if case .some(value) = lhs:
        if value == rhs:
            return
    raise _assert_cmp_error["`left == right` comparison"](
        String(lhs),
        String(rhs),
        msg=msg,
        loc=location.or_else(call_location()),
    )


# TODO: Remove the PythonObject, String and List overloads once we have
# more powerful traits.


# TODO(MSTDL-1071):
#   Once Mojo supports parametric traits, implement Equatable for
#   StringSpan such that string slices with different origin types can be
#   compared, then drop this overload.
@inline(.always)
def assert_equal[
    lhs_origin: ImmOrigin, rhs_origin: ImmOrigin
](
    lhs: List[StringSpan[lhs_origin]],
    rhs: List[StringSpan[rhs_origin]],
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that two lists are equal.

    Parameters:
        lhs_origin: The origin of lhs.
        rhs_origin: The origin of rhs.

    Args:
        lhs: The left-hand side list.
        rhs: The right-hand side list.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """

    # Cast `rhs` to have the same origin as `lhs`, so that we can delegate to
    # `List.__ne__`.
    var rhs_origin_casted = rebind[List[StringSpan[lhs_origin]]](rhs).copy()

    if lhs != rhs_origin_casted:
        raise _assert_cmp_error["`left == right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_equal[
    T: Equatable & Writable
](lhs: ImmSpan[T, _], rhs: ImmSpan[T, _], msg: String = "") raises:
    """Asserts that two spans are equal.

    Parameters:
        T: The element type of both spans.

    Args:
        lhs: The left-hand side span.
        rhs: The right-hand side span.
        msg: The message to be printed if the assertion fails.

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if lhs != rhs:
        raise _assert_cmp_error["`left == right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=call_location(),
        )


@inline(.always)
def assert_equal(
    lhs: StringSpan,
    rhs: StringSpan,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that a `StringSpan` is equal to a `String`.

    Args:
        lhs: The left-hand side value.
        rhs: The right-hand side value.
        msg: An optional custom error message.
        location: The source location of the assertion (defaults to caller location).

    Raises:
        If the values are not equal.
    """
    if lhs != rhs:
        raise _assert_cmp_error["`left == right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_equal_pyobj(
    lhs: PythonObject,
    rhs: PythonObject,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the `PythonObject`s are equal. If it is not then an Error
    is raised.

    Args:
        lhs: The lhs of the equality.
        rhs: The rhs of the equality.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (default to the `call_location`).

    Raises:
        An Error with the provided message if assert fails.
    """
    if lhs != rhs:
        raise _assert_cmp_error["`left == right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_not_equal[
    T: Equatable & Writable,
    //,
](
    lhs: T,
    rhs: T,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input values are not equal. If it is not then an
    Error is raised.

    Parameters:
        T: The type of the input values.

    Args:
        lhs: The lhs of the inequality.
        rhs: The rhs of the inequality.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if lhs == rhs:
        raise _assert_cmp_error["`left != right` comparison"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_almost_equal[
    dtype: DType, size: SIMDLength
](
    lhs: SIMD[dtype, size],
    rhs: SIMD[dtype, size],
    msg: String = "",
    *,
    atol: Float64 = 1e-08,
    rtol: Float64 = 1e-05,
    equal_nan: Bool = False,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input values are equal up to a tolerance. If it is
    not then an Error is raised.

    When the type is boolean or integral, then equality is checked. When the
    type is floating-point, then this checks if the two input values are
    numerically the close using the $abs(lhs - rhs) <= max(rtol * max(abs(lhs),
    abs(rhs)), atol)$ formula.

    Constraints:
        The type must be boolean, integral, or floating-point.

    Parameters:
        dtype: The dtype of the left- and right-hand-side SIMD vectors.
        size: The width of the left- and right-hand-side SIMD vectors.

    Args:
        lhs: The lhs of the equality.
        rhs: The rhs of the equality.
        msg: The message to print.
        atol: The absolute tolerance.
        rtol: The relative tolerance.
        equal_nan: Whether to treat nans as equal.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    comptime assert (
        dtype == .bool or dtype.is_integral() or dtype.is_floating_point()
    ), "type must be boolean, integral, or floating-point"

    var almost_equal = isclose(
        lhs, rhs, atol=atol, rtol=rtol, equal_nan=equal_nan
    )

    if not all(almost_equal):
        var err = String(lhs, " is not close to ", rhs)

        comptime if dtype.is_integral() or dtype.is_floating_point():
            err += String(" with a diff of ", abs(lhs - rhs))

        if msg:
            err += String(" (", msg, ")")

        raise _assert_error(err, location.or_else(call_location()))


@inline(.always)
def assert_is[
    T: Identifiable & Writable, //
](
    lhs: T,
    rhs: T,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input values have the same identity. If they do not
    then an Error is raised.

    Parameters:
        T: A Writable and Identifiable type.

    Args:
        lhs: The lhs of the `is` statement.
        rhs: The rhs of the `is` statement.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if lhs is not rhs:
        raise _assert_cmp_error["`left is right` identification"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


@inline(.always)
def assert_is_not[
    T: Identifiable & Writable, //
](
    lhs: T,
    rhs: T,
    msg: String = "",
    *,
    location: Optional[SourceLocation] = None,
) raises:
    """Asserts that the input values have different identities. If they do not
    then an Error is raised.

    Parameters:
        T: A Writable and Identifiable type.

    Args:
        lhs: The lhs of the `is not` statement.
        rhs: The rhs of the `is not` statement.
        msg: The message to be printed if the assertion fails.
        location: The location of the error (defaults to `call_location`).

    Raises:
        An Error with the provided message if assert fails and `None` otherwise.
    """
    if lhs is rhs:
        raise _assert_cmp_error["`left is not right` identification"](
            String(lhs),
            String(rhs),
            msg=msg,
            loc=location.or_else(call_location()),
        )


def _colorize_diff_string[color: Color](s: String, other: String) -> String:
    """Colorizes a string by highlighting codepoints that differ from another string.

    Parameters:
        color: The color to use for highlighting differences.

    Args:
        s: The string to colorize.
        other: The string to compare against.

    Returns:
        A string with differences highlighted in the specified color.
    """
    var result = String()
    var other_codepoints = other.codepoints()
    for s_codepoint in s.codepoints():
        var other_codepoint = other_codepoints.next()
        if other_codepoint == Optional(s_codepoint):
            # Codepoints match - no color
            result.append(s_codepoint)
        else:
            # Codepoint differs or other string is shorter - apply color
            result += String(Text[color](s_codepoint))
    return result


def _create_colored_diff(lhs: String, rhs: String) -> String:
    """Creates a colored character-by-character diff of two strings.

    Highlights differences in red for the left string and green for the right string.

    Args:
        lhs: The left-hand side string.
        rhs: The right-hand side string.

    Returns:
        A string containing the colored diff output.
    """
    return String(
        "\n   left: ",
        _colorize_diff_string[.red](lhs, rhs),
        "\n  right: ",
        _colorize_diff_string[.green](rhs, lhs),
    )


def _assert_cmp_error[
    cmp: String
](lhs: String, rhs: String, *, msg: String, loc: SourceLocation) -> Error:
    var err = cmp + " failed:"

    # For string comparisons, show colored diff
    err += _create_colored_diff(lhs, rhs)

    if msg:
        err += "\n  reason: " + msg
    return _assert_error(err, loc)


@inline(.always)
def assert_raises(*, location: Optional[SourceLocation] = None) -> AssertRaises:
    """Asserts that the `with` block raises an error of any type.

    Args:
        location: The source location reported when the block doesn't raise
            (defaults to the call location).

    Returns:
        An `AssertRaises` context manager.

    Examples:

    ```mojo
    from std.testing import assert_raises

    with assert_raises():
        raise Error("SomeError")
    ```
    """
    return AssertRaises(location.or_else(call_location()))


@inline(.always)
def assert_raises(
    *, contains: String, location: Optional[SourceLocation] = None
) -> AssertRaisesWithMessage:
    """Asserts that the `with` block raises an error with a matching message.

    The raised error must be `Writable`. An error whose message doesn't contain
    `contains` propagates out of the `with` block.

    Args:
        contains: The text the error message must contain.
        location: The source location reported when the block doesn't raise
            (defaults to the call location).

    Returns:
        An `AssertRaisesWithMessage` context manager.

    Examples:

    ```mojo
    from std.testing import assert_raises

    with assert_raises(contains="Some"):
        raise Error("SomeError")
    ```
    """
    return AssertRaisesWithMessage(contains, location.or_else(call_location()))


@inline(.always)
def assert_raises[
    T: AnyType
](*, location: Optional[SourceLocation] = None) -> AssertRaisesWithType[T]:
    """Asserts that the `with` block raises an error of type `T`.

    Only the error type is checked, not its contents. An error of any other
    type propagates out of the `with` block.

    The check uses the block's static error type. A function declared with
    plain `raises` raises `Error`, so an error of type `T` that it raises
    reaches the block as `Error` and doesn't match.

    Parameters:
        T: The expected error type.

    Args:
        location: The source location reported when the block doesn't raise
            (defaults to the call location).

    Returns:
        An `AssertRaisesWithType` context manager.

    Examples:

    ```mojo
    from std.testing import assert_raises

    @fieldwise_init
    struct MyError(Copyable, Writable):
        var message: String

    with assert_raises[MyError]():
        raise MyError("something broke")
    ```
    """
    return AssertRaisesWithType[T](location.or_else(call_location()))


@inline(.always)
def assert_raises[
    E: Equatable, origin: ImmOrigin, //
](
    *, ref[origin] error: E, location: Optional[SourceLocation] = None
) -> AssertRaisesWithCheckedError[E, _ErrorEquals[E, origin]]:
    """Asserts that the `with` block raises an error equal to `error`.

    The raised error must have type `E` and compare equal to `error`. Any other
    error propagates out of the `with` block. For an error type that isn't
    `Equatable`, use `assert_raises(check=...)`.

    The check uses the block's static error type. A function declared with
    plain `raises` raises `Error`, so an error of type `E` that it raises
    reaches the block as `Error` and doesn't match.

    Parameters:
        E: The expected error type.
        origin: The origin of `error`.

    Args:
        error: The error the raised error must equal.
        location: The source location reported when the block doesn't raise
            (defaults to the call location).

    Returns:
        An `AssertRaisesWithCheckedError` context manager.

    Examples:

    ```mojo
    from std.testing import assert_raises

    @fieldwise_init
    struct MyError(Copyable, Equatable, Writable):
        var code: Int

    with assert_raises(error=MyError(42)):
        raise MyError(42)
    ```
    """
    return assert_raises(
        check=_ErrorEquals(error), location=location.or_else(call_location())
    )


@inline(.always)
def assert_raises[
    E: AnyType, F: def(E) -> Bool
](
    *, var check: F, location: Optional[SourceLocation] = None
) -> AssertRaisesWithCheckedError[E, F]:
    """Asserts that the `with` block raises an error that passes `check`.

    The raised error must have type `E`, and `check` must return `True` for it.
    Any other error propagates out of the `with` block. Use it to check the
    fields of an error, including one whose type isn't `Equatable`.

    The check uses the block's static error type. A function declared with
    plain `raises` raises `Error`, so an error of type `E` that it raises
    reaches the block as `Error` and doesn't match.

    Parameters:
        E: The expected error type, inferred from the argument type of `check`.
        F: The type of `check`.

    Args:
        check: A function that returns `True` when the raised error is the
            expected one.
        location: The source location reported when the block doesn't raise
            (defaults to the call location).

    Returns:
        An `AssertRaisesWithCheckedError` context manager.

    Examples:

    ```mojo
    from std.testing import assert_raises

    @fieldwise_init
    struct MyError(Copyable, Writable):
        var code: Int

    with assert_raises(check=lambda (e: MyError) -> Bool: e.code == 42):
        raise MyError(42)
    ```
    """
    return {check^, location.or_else(call_location())}


def _no_raise_error(location: SourceLocation) -> Error:
    return Error(t"AssertionError: Didn't raise at {location}")


struct AssertRaises:
    """Asserts that the `with` block raises an error of any type.

    Construct it with `assert_raises()`.
    """

    var _call_location: SourceLocation

    def __init__(out self, location: SourceLocation):
        """Constructs a context manager that matches any error.

        Args:
            location: The location reported when the block doesn't raise.
        """
        self._call_location = location

    def __enter__(self):
        """Enters the context manager."""
        pass

    def __exit__(self) raises:
        """Raises an assertion error because the block didn't raise.

        Raises:
            Error: Always, because the block must raise.
        """
        raise _no_raise_error(self._call_location)

    @inline(.always)
    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        """Suppresses the error the block raised.

        Parameters:
            CaughtError: The error type.

        Args:
            error: The error raised.

        Returns:
            Always `True`.
        """
        return True


struct AssertRaisesWithMessage:
    """Asserts that the `with` block raises an error with a matching message.

    Construct it with `assert_raises(contains=...)`.
    """

    var _call_location: SourceLocation
    var _message_contains: String

    def __init__(out self, message_contains: String, location: SourceLocation):
        """Constructs a context manager that matches on the error message.

        Args:
            message_contains: The literal text the error message must contain.
            location: The location reported when the block doesn't raise.
        """
        self._call_location = location
        self._message_contains = message_contains

    def __enter__(self):
        """Enters the context manager."""
        pass

    def __exit__(self) raises:
        """Raises an assertion error because the block didn't raise.

        Raises:
            Error: Always, because the block must raise.
        """
        raise _no_raise_error(self._call_location)

    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        """Checks whether the error message contains `message_contains`.

        Parameters:
            CaughtError: The error type.

        Args:
            error: The error raised.

        Returns:
            `True` if the error message contains `message_contains`. `False`
            lets the error propagate.

        Constraints:
            `CaughtError` must be `Writable`.
        """
        comptime assert conforms_to(
            CaughtError, Writable
        ), "assert_raises(contains=...) requires a Writable error type"

        return self._message_contains in String(error)


struct AssertRaisesWithType[T: AnyType]:
    """Asserts that the `with` block raises an error of type `T`.

    Construct it with `assert_raises[T]()`.

    Parameters:
        T: The expected error type.
    """

    var _call_location: SourceLocation

    def __init__(out self, location: SourceLocation):
        """Constructs a context manager that matches on the error type.

        Args:
            location: The location reported when the block doesn't raise.
        """
        self._call_location = location

    def __enter__(self):
        """Enters the context manager."""
        pass

    def __exit__(self) raises:
        """Raises an assertion error because the block didn't raise.

        Raises:
            Error: Always, because the block must raise.
        """
        raise _no_raise_error(self._call_location)

    @inline(.always)
    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        """Checks whether the error has type `T`.

        Parameters:
            CaughtError: The error type.

        Args:
            error: The error raised.

        Returns:
            `True` if the error has type `T`. `False` lets the error
            propagate.
        """
        return Self.T == CaughtError


struct AssertRaisesWithCheckedError[T: AnyType, F: def(T) -> Bool]:
    """Asserts that the `with` block raises an error that passes a check.

    Construct it with `assert_raises(check=...)`.

    Parameters:
        T: The expected error type.
        F: The type of the check function.
    """

    var _check: Self.F
    var _call_location: SourceLocation

    def __init__(out self, var check: Self.F, location: SourceLocation):
        """Constructs a context manager that matches errors that pass `check`.

        Args:
            check: A function that returns `True` when the raised error is the
                expected one.
            location: The location reported when the block doesn't raise.
        """
        self._check = check^
        self._call_location = location

    def __enter__(self):
        """Enters the context manager."""
        pass

    def __exit__(self) raises:
        """Raises an assertion error because the block didn't raise.

        Raises:
            Error: Always, because the block must raise.
        """
        raise _no_raise_error(self._call_location)

    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        """Checks whether the error has type `T` and passes the check.

        Parameters:
            CaughtError: The error type.

        Args:
            error: The error raised.

        Returns:
            `True` if the error has type `T` and the check returns `True` for
            it. `False` lets the error propagate.
        """
        comptime if Self.T == CaughtError:
            return self._check(rebind[Self.T](error))
        else:
            return False


struct _ErrorEquals[E: Equatable, origin: ImmOrigin](def(E) -> Bool, Movable):
    """Checks that an error equals the expected error it points to.

    `assert_raises(error=...)` must name its check's type in its return type,
    and a lambda's type has no name, so this struct stands in for one.
    """

    var _expected: Pointer[Self.E, Self.origin]

    def __init__(out self, ref[Self.origin] expected: Self.E):
        self._expected = Pointer(to=expected)

    def __call__(self, error: Self.E) -> Bool:
        return error == self._expected[]
