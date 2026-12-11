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
"""Defines `Movable`, the trait for types whose value can be moved.

This is a Mojo built-in, so you don't need to import it.
"""

from std.builtin.rebind import downcast


@stable(since="1.0")
trait Movable:
    """The Movable trait denotes a type whose value can be moved.

    Implement the `Movable` trait on `Foo` which requires the
    `def __init__(out self, *, deinit move: Self)` method:

    ```mojo
    struct Foo(Movable):
        def __init__(out self):
            pass

        def __init__(out self, *, deinit move: Self):
            print("moving")
    ```

    You can now use the ^ suffix to transfer owned values instead of copying:

    ```mojo
    def return_foo[T: Movable](var foo: T) -> T:
        return foo^

    var foo = Foo()
    var res = return_foo(foo^)
    ```

    ```plaintext
    moving
    ```
    """

    @stable(since="1.0")
    def __init__(out self, *, deinit move: Self):
        """Create a new instance of the value by moving the value of another.

        Args:
            move: The value to move.
        """
        ...

    comptime __unsafe_is_trivially_movable: Bool
    """Indicates whether the move constructor is trivial.

    The compiler generates this flag. It is `True` when the struct uses the
    compiler-generated move constructor and all of its fields are trivially
    movable. A trivial move copies the value's bits to a new location, with no
    other side effects. Read it through `is_trivially_movable`.

    Safety:

    - Overriding this flag is unsafe. When it is `True`, the compiler and the
      standard library can move the value's bits instead of calling its move
      constructor. A move constructor with side effects, such as updating a
      pointer to the value itself, then does not run.
    """


comptime is_trivially_movable[T: AnyType]: Bool = (
    True
    if conforms_to(T, TrivialRegisterPassable)
    else (
        downcast[T, Movable].__unsafe_is_trivially_movable
        if conforms_to(T, Movable)
        else False
    )
)
"""Indicates whether `T` is `Movable` with a trivial move initializer.

A move initializer is trivial when the compiler generates it and all of
`T`'s fields are themselves trivially movable — the value can be moved by
copying its bits to a new location with no additional side effects.
Evaluates to `False` for non-`Movable` types.

Parameters:
    T: The type to check.
"""


@doc_hidden
@deprecated(use=is_trivially_movable)
comptime IsTriviallyMovable[T: AnyType] = is_trivially_movable[T]
"""Alias for `is_trivially_movable`."""
