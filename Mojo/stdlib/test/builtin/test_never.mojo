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
# The helpers that call a `raises Never` function don't raise, so this file
# doesn't compile if `raises Never` stops meaning "doesn't raise".

from std.testing import TestSuite, assert_equal, assert_true


trait Parseable:
    comptime ParseError: Movable

    @staticmethod
    def parse(text: StringSpan) raises Self.ParseError -> Self:
        ...


@fieldwise_init
struct Name(Parseable):
    comptime ParseError = Never

    var text: String

    @staticmethod
    def parse(text: StringSpan) -> Self:
        return Self(String(text))


def parse_as[T: Parseable](text: StringSpan) raises T.ParseError -> T:
    return T.parse(text)


def parse_name(text: StringSpan) -> String:
    return parse_as[Name](text).text


def call_with_error[E: Movable, F: def() raises E](f: F) raises E -> Bool:
    f()
    return True


def does_nothing():
    pass


def call_without_error() -> Bool:
    return call_with_error(does_nothing)


def test_never_fills_an_associated_error_type() raises:
    assert_equal(parse_name("Mojo"), "Mojo")


def test_never_is_inferred_for_a_function_that_does_not_raise() raises:
    assert_true(call_without_error())


def test_never_is_trivially_register_passable() raises:
    comptime assert conforms_to(Never, TrivialRegisterPassable)


def test_never_is_comparable_hashable_and_writable() raises:
    comptime assert conforms_to(Never, Comparable)
    comptime assert conforms_to(Never, Equatable)
    comptime assert conforms_to(Never, Hashable)
    comptime assert conforms_to(Never, Writable)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
