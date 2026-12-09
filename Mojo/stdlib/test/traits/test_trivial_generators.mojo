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
"""Tests for `is_trivially_movable` / `is_trivially_copyable` / `is_trivially_deinitable`."""

from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from test_utils import ConfigureTrivial


@fieldwise_init
struct AllTrivial(Copyable):
    """A struct whose move/copy/deinit are all trivial."""

    var value: Int


struct NoneTrivial(Copyable):
    """A struct whose move/copy/deinit are all non-trivial because of user-defined
    lifecycle methods."""

    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def __init__(out self, *, copy: Self):
        self.value = copy.value

    def __init__(out self, *, deinit move: Self):
        self.value = move.value

    def __deinit__(deinit self):
        pass


struct NonMovable(not Movable):
    pass


struct NonCopyable(Movable):
    pass


struct NonDeinitable(not Deinitable, Movable):
    pass


def test_builtin_scalar_types() raises:
    assert_true(is_trivially_movable[Int])
    assert_true(is_trivially_copyable[Int])
    assert_true(is_trivially_deinitable[Int])

    assert_true(is_trivially_movable[Bool])
    assert_true(is_trivially_copyable[Bool])
    assert_true(is_trivially_deinitable[Bool])

    assert_true(is_trivially_movable[Float64])
    assert_true(is_trivially_copyable[Float64])
    assert_true(is_trivially_deinitable[Float64])


def test_string_is_non_trivial_copy_and_del() raises:
    # `String` owns a heap buffer, so copy and destruction are not trivial.
    assert_false(is_trivially_copyable[String])
    assert_false(is_trivially_deinitable[String])
    # Moves remain a bit-copy though.
    assert_true(is_trivially_movable[String])


def test_struct_with_only_trivial_fields() raises:
    assert_true(is_trivially_movable[AllTrivial])
    assert_true(is_trivially_copyable[AllTrivial])
    assert_true(is_trivially_deinitable[AllTrivial])


def test_struct_with_user_defined_lifecycle() raises:
    assert_false(is_trivially_movable[NoneTrivial])
    assert_false(is_trivially_copyable[NoneTrivial])
    assert_false(is_trivially_deinitable[NoneTrivial])


def test_non_movable_type_is_never_trivial() raises:
    assert_false(is_trivially_movable[NonMovable])
    assert_false(is_trivially_copyable[NonMovable])


def test_non_copyable_type_is_trivially_movable_but_not_copyable() raises:
    assert_true(is_trivially_movable[NonCopyable])
    assert_false(is_trivially_copyable[NonCopyable])


def test_non_deinitable_type_is_never_trivially_deletable() raises:
    assert_false(is_trivially_deinitable[NonDeinitable])
    assert_true(is_trivially_movable[NonDeinitable])


def test_configure_trivial_flags() raises:
    # Each flag can be toggled independently.
    comptime AllOn = ConfigureTrivial[
        del_is_trivial=True,
        copyinit_is_trivial=True,
        moveinit_is_trivial=True,
    ]
    assert_true(is_trivially_movable[AllOn])
    assert_true(is_trivially_copyable[AllOn])
    assert_true(is_trivially_deinitable[AllOn])

    comptime OnlyMove = ConfigureTrivial[
        del_is_trivial=False,
        copyinit_is_trivial=False,
        moveinit_is_trivial=True,
    ]
    assert_true(is_trivially_movable[OnlyMove])
    assert_false(is_trivially_copyable[OnlyMove])
    assert_false(is_trivially_deinitable[OnlyMove])

    comptime OnlyCopy = ConfigureTrivial[
        del_is_trivial=False,
        copyinit_is_trivial=True,
        moveinit_is_trivial=False,
    ]
    assert_false(is_trivially_movable[OnlyCopy])
    assert_true(is_trivially_copyable[OnlyCopy])
    assert_false(is_trivially_deinitable[OnlyCopy])

    comptime OnlyDel = ConfigureTrivial[
        del_is_trivial=True,
        copyinit_is_trivial=False,
        moveinit_is_trivial=False,
    ]
    assert_false(is_trivially_movable[OnlyDel])
    assert_false(is_trivially_copyable[OnlyDel])
    assert_true(is_trivially_deinitable[OnlyDel])


def test_helpers_match_underlying_flags() raises:
    # The helpers must agree with the raw trait fields they wrap.
    assert_equal(is_trivially_movable[Int], Int.__unsafe_is_trivially_movable)
    assert_equal(is_trivially_copyable[Int], Int.__unsafe_is_trivially_copyable)
    assert_equal(
        is_trivially_deinitable[Int], Int.__unsafe_is_trivially_deinitable
    )
    assert_equal(
        is_trivially_movable[String], String.__unsafe_is_trivially_movable
    )
    assert_equal(
        is_trivially_copyable[String], String.__unsafe_is_trivially_copyable
    )
    assert_equal(
        is_trivially_deinitable[String], String.__unsafe_is_trivially_deinitable
    )


def has_trivial_where_clauses[
    T: AnyType
]() where (
    is_trivially_deinitable[T]
    and is_trivially_movable[T]
    and is_trivially_copyable[T]
):
    pass


# NOTE: We don't actually need to call this function to test.
# We only need to make sure the passing `T` to `has_trivial_where_clauses` compiles successfully.
# As this proves the `T` conforming to `TrivialRegisterPassable` is enough evidence to conclude
# that the deinit/move/copy are trivial.
def takes_TRP_type[T: TrivialRegisterPassable]():
    has_trivial_where_clauses[T]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
