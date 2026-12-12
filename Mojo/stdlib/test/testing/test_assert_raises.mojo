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

from std.reflection import source_location
from std.testing import assert_equal, assert_raises, assert_true, TestSuite


@fieldwise_init
struct CustomError(Copyable, Equatable, Writable):
    var message: String

    def write_to(self, mut writer: Some[Writer]):
        writer.write(t"CustomError: {self.message}")


@fieldwise_init
struct NonEquatableError(Movable, Writable):
    var message: String


def missing_raise_prefix() -> String:
    return String(
        t"AssertionError: Didn't raise at {source_location().file_name()}:"
    )


def test_assert_raises_catches_any_error() raises:
    with assert_raises():
        raise Error("something broke")
    with assert_raises():
        raise CustomError("something broke")


# Most tests below check what escapes an inner `assert_raises` with an outer
# `assert_raises(contains=...)`. The `contains=` tests check it without that
# harness, so the harness can be trusted.


def test_assert_raises_contains_catches_matching_message() raises:
    with assert_raises(contains="broke"):
        raise Error("something broke")
    # The message is the error's written form.
    with assert_raises(contains="CustomError: something"):
        raise CustomError("something broke")


def test_assert_raises_contains_propagates_other_messages() raises:
    try:
        with assert_raises(contains="other"):
            raise CustomError("something broke")
    except e:
        assert_equal(String(e), "CustomError: something broke")
    else:
        raise Error("assert_raises swallowed an error that didn't match")


def test_assert_raises_contains_reports_missing_raise() raises:
    try:
        with assert_raises(contains="something broke"):
            pass
    except e:
        assert_true(String(e).startswith(missing_raise_prefix()))
    else:
        raise Error("assert_raises didn't report the missing raise")


def test_assert_raises_reports_missing_raise_at_call_site() raises:
    # Each overload resolves its default location itself, so each must report
    # this file rather than `testing.mojo`.
    var prefix = missing_raise_prefix()
    with assert_raises(contains=prefix):
        with assert_raises():
            pass
    with assert_raises(contains=prefix):
        with assert_raises[CustomError]():
            pass
    with assert_raises(contains=prefix):
        with assert_raises(error=CustomError("something broke")):
            pass
    with assert_raises(contains=prefix):
        with assert_raises(check=lambda (e: CustomError) -> Bool: True):
            pass


def test_assert_raises_typed_propagates_other_error_types() raises:
    with assert_raises(contains="something broke"):
        with assert_raises[CustomError]():
            raise Error("something broke")
    with assert_raises(contains="something broke"):
        with assert_raises(error=CustomError("something broke")):
            raise Error("something broke")
    with assert_raises(contains="something broke"):
        with assert_raises(check=lambda (e: CustomError) -> Bool: True):
            raise Error("something broke")


def test_assert_raises_type_catches_matching_type() raises:
    with assert_raises[CustomError]():
        raise CustomError("something broke")


def test_assert_raises_error_catches_equal_error() raises:
    with assert_raises(error=CustomError("something broke")):
        raise CustomError("something broke")


def test_assert_raises_error_propagates_unequal_error() raises:
    with assert_raises(contains="CustomError: another error"):
        with assert_raises(error=CustomError("something broke")):
            raise CustomError("another error")


def test_assert_raises_error_borrows_expected() raises:
    var expected = CustomError("something broke")
    with assert_raises(error=expected):
        raise CustomError("something broke")
    # Compiles only because `error=` borrows `expected` instead of taking it.
    with assert_raises(error=expected):
        raise CustomError("something broke")


def test_assert_raises_check_catches_passing_error() raises:
    with assert_raises(
        check=lambda (e: NonEquatableError) -> Bool: e.message == "broke"
    ):
        raise NonEquatableError("broke")


def test_assert_raises_check_propagates_failing_error() raises:
    with assert_raises(contains="CustomError: something broke"):
        with assert_raises(check=lambda (e: CustomError) -> Bool: False):
            raise CustomError("something broke")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
