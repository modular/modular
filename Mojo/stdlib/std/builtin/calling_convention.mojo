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
"""Provides the calling conventions the `abi()` function effect accepts.

These are in the prelude, so they need no import.
"""


struct CallingConvention(
    Equatable, ImplicitlyCopyable, TrivialRegisterPassable
):
    """Names the calling conventions the `abi()` function effect accepts.

    The calling convention is part of a function's type, so the argument to
    `abi()` must fold to a concrete value where the signature is written. The
    string literals `"C"`, `"c"`, `"Mojo"` and `"mojo"` convert implicitly, so
    older code keeps compiling:

    ```mojo
    def add_one(x: Int32) abi(.c) -> Int32:
        return x + 1

    def call_c(f: def(Int32) thin abi(.c) -> Int32) -> Int32:
        return f(41)

    def main():
        print(call_c(add_one))
    ```
    """

    var _value: Int
    """The compiler's own calling convention, which `abi()` reads directly."""

    @doc_hidden
    @always_inline("builtin")
    def __init__(out self, *, value: Int):
        """Constructs a `CallingConvention` from the compiler's own value.

        Args:
            value: The compiler's calling convention.
        """
        self._value = value

    @doc_hidden
    @implicit
    @always_inline("builtin")
    def __init__(out self, _literal: StringLiteral["C".value]):
        """Converts the string literal `"C"` to `CallingConvention.c`.

        Args:
            _literal: The string literal `"C"`.
        """
        self = .c

    @doc_hidden
    @implicit
    @always_inline("builtin")
    def __init__(out self, _literal: StringLiteral["Mojo".value]):
        """Converts the string literal `"Mojo"` to `CallingConvention.mojo`.

        Args:
            _literal: The string literal `"Mojo"`.
        """
        self = .mojo

    @doc_hidden
    @implicit
    @always_inline("builtin")
    def __init__(out self, _literal: StringLiteral["c".value]):
        """Converts the string literal `"c"` to `CallingConvention.c`.

        Args:
            _literal: The string literal `"c"`.
        """
        self = .c

    @doc_hidden
    @implicit
    @always_inline("builtin")
    def __init__(out self, _literal: StringLiteral["mojo".value]):
        """Converts the string literal `"mojo"` to `CallingConvention.mojo`.

        Args:
            _literal: The string literal `"mojo"`.
        """
        self = .mojo

    @always_inline("builtin")
    def __eq__(self, rhs: Self) -> Bool:
        """Compares two calling conventions.

        Args:
            rhs: The calling convention to compare against.

        Returns:
            True if the calling conventions are the same.
        """
        return self._value == rhs._value

    comptime mojo = Self(value=0)
    """The default Mojo calling convention."""

    comptime c = Self(value=1)
    """The platform C calling convention.

    A function with this convention cannot raise or capture variables.
    """
