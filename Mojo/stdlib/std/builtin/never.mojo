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
"""Defines the builtin `Never` type.

These are Mojo built-ins, so you don't need to import them.
"""

from std.hash.hasher import Hasher
from std.os import abort


union Never(Comparable, Hashable, TrivialRegisterPassable, Writable):
    """The type of a value that can't exist.

    `Never` has no values, and there is no way to create one. A type like
    this is called *uninhabited*. Mojo uses it to mark code that can't be
    reached: the code after a call that doesn't return, and the error
    handling for a call that can't raise.

    A function that returns `Never` doesn't return to its caller. It can
    abort the program, exit the process, or loop forever. `abort()` is such
    a function. Code after the call can't run, so a function that returns a
    value can end with the call instead of a `return`:

    ```mojo
    def bit_value(bit: StringSpan) -> Int:
        if bit == "0":
            return 0
        if bit == "1":
            return 1
        abort(t"not a bit: {bit}")
    ```

    A function that `raises Never` doesn't raise. Its callers don't need a
    `try`, and they don't need to be marked `raises` themselves. This
    matters most in generic code, where the error type is a parameter. When
    that parameter is `Never`, a call to the generic function can't raise,
    so the caller needs neither. For example, a trait's associated error
    type can be `Never` for a type whose operation can't fail:

    ```mojo
    trait Parseable:
        comptime ParseError: Movable & Writable

        @staticmethod
        def parse(text: StringSpan) raises Self.ParseError -> Self:
            ...


    @fieldwise_init
    struct Name(Parseable):
        comptime ParseError = Never  # Any text is a valid name.

        var text: String

        @staticmethod
        def parse(text: StringSpan) -> Self:
            return Self(String(text))


    def parse_as[T: Parseable](text: StringSpan) raises T.ParseError -> T:
        return T.parse(text)


    def greet(text: StringSpan):  # Not `raises`.
        var name = parse_as[Name](text)  # No `try`: this can't raise.
        print("Hello,", name.text)
    ```

    When you pass a function that doesn't raise to a parameter of type
    `def() raises E`, the compiler infers `E` as `Never`.
    pass it where a raising function is expected, as in the example below.

    A method of `Never` can never run, because there is no `Never` value to
    call it on. So at first, conforming `Never` to a trait looks pointless.
    But generic code puts bounds on its type parameters, and `Never` has to
    meet them to fill those parameters. `Parseable` above requires a
    `Writable` error type, so `Name` can use `Never` only because `Never` is
    `Writable`.

    As a rule, `Never` can conform to any trait whose methods all take a
    `Never` value, such as `self`, since none of those methods can run. A
    trait that creates a value is the exception. `Never` isn't
    `Defaultable`: it has no values, so it has no default value either.
    """

    def __eq__(self, other: Self) -> Bool:
        """Aborts, because no `Never` value exists to compare.

        Args:
            other: The value to compare with.

        Returns:
            Doesn't return.
        """
        abort()

    def __lt__(self, rhs: Self) -> Bool:
        """Aborts, because no `Never` value exists to compare.

        Args:
            rhs: The value to compare with.

        Returns:
            Doesn't return.
        """
        abort()

    def __hash__(self, mut hasher: Some[Hasher]):
        """Aborts, because no `Never` value exists to hash.

        Args:
            hasher: The hasher instance.
        """
        abort()

    def write_to(self, mut writer: Some[Writer]):
        """Aborts, because no `Never` value exists to write.

        Args:
            writer: The destination for formatted output.
        """
        abort()

    def write_repr_to(self, mut writer: Some[Writer]):
        """Aborts, because no `Never` value exists to write.

        Args:
            writer: The destination for formatted output.
        """
        abort()
