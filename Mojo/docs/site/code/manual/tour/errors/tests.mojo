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
# tests.mojo
# Tests for errors.mdx prose claims and for the examples that aren't
# complete programs. Each complete example is a `stepN_*.mojo` file whose
# output is checked against `# CHECK:` lines.
#
# Page claims, and where each is verified:
#   1. `raise` ends the function and passes the error to the caller;
#      `Error(...)` produces the message `insufficient funds`.
#      -> test_withdraw_raises
#   2. With `try`/`except`, a raising call is skipped and the loop
#      continues; `except e` binds the error.
#      -> test_try_except_continues
#   3. `else` runs only on success and `finally` runs every time.
#      -> test_else_and_finally
#   4. Errors raised inside `else` go to the caller, not this statement's
#      `except`.
#      -> test_else_errors_go_to_caller
#   5. The page's `overdraft_limit()` returns `None` for an account
#      without overdraft protection.
#      -> test_overdraft_limit_returns_optional
#   6. Test yourself: the corrected programs and the "Trace" answer.
#      -> test_add_the_missing_raises, test_trace_else_finally_continue,
#         test_choose_optional
#
# Not tested (the page shows these as compile errors, so a passing build
# can't contain them; each is hand-verified with `mojo build`):
#   - removing `raises` from `submit_debit()` (fails at the call to
#     `withdraw()`)
#   - a variable declared inside `try` used after it (unknown declaration)
#
# Not tested (process-level behavior: exit status, abort, or stderr; each
# is hand-verified with `mojo` and `mojo build`):
#   - an unhandled error prints `Unhandled exception caught during
#     execution: insufficient funds` on stderr and exits with status 1
#     (`step1_raise.mojo` is compiled, not FileChecked; the raise is
#     also covered by `test_withdraw_raises`)
#
# Not tested (guidance):
#   - "Limit `try` to calls whose errors you must handle"
#   - when to choose `Optional` over raising
from std.reflection import reflect
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


def withdraw(balance: UInt8, amount: UInt8) raises -> UInt8:
    if amount > balance:
        raise Error("insufficient funds")
    return balance - amount


def submit_debit(balance: UInt8, amount: UInt8) raises -> UInt8:
    return withdraw(balance, amount)


def overdraft_limit(has_overdraft_protection: Bool) -> Optional[UInt8]:
    if has_overdraft_protection:
        return UInt8(100)
    return None


# --- Raise an error ---


def test_withdraw_raises() raises:
    assert_equal(withdraw(100, 80), 20)
    with assert_raises(contains="insufficient funds"):
        _ = withdraw(30, 50)


# --- Handle an error with `try` and `except` ---


def test_try_except_continues() raises:
    var output = List[String]()
    var balance: UInt8 = 100
    var amounts: List[UInt8] = [80, 50, 20]
    for amount in amounts:
        try:
            balance = withdraw(balance, amount)
            output.append(String(t"Withdrawn: {amount}"))
        except e:
            output.append(String(t"Declined withdrawal of {amount}: {e}"))
    assert_equal(
        output,
        [
            "Withdrawn: 80",
            "Declined withdrawal of 50: insufficient funds",
            "Withdrawn: 20",
        ],
    )


# --- Run code after success or failure ---


def test_else_and_finally() raises:
    var output = List[String]()
    var balance: UInt8 = 100
    var amounts: List[UInt8] = [80, 50]
    for amount in amounts:
        var new_balance: UInt8
        try:
            new_balance = withdraw(balance, amount)
        except e:
            output.append(String(t"Declined withdrawal of {amount}: {e}"))
        else:
            balance = new_balance
            output.append(String(t"Withdrawn: {amount}"))
        finally:
            output.append(String(t"Balance: {balance}"))
    assert_equal(
        output,
        [
            "Withdrawn: 80",
            "Balance: 20",
            "Declined withdrawal of 50: insufficient funds",
            "Balance: 20",
        ],
    )


def withdraw_then_charge_fee(amount: UInt8, mut handled: Bool) raises:
    var new_balance: UInt8
    try:
        new_balance = withdraw(100, amount)
    except:
        handled = True
    else:
        _ = withdraw(new_balance, 30)


def test_else_errors_go_to_caller() raises:
    var handled = False
    with assert_raises(contains="insufficient funds"):
        withdraw_then_charge_fee(80, handled)
    assert_false(handled)
    withdraw_then_charge_fee(150, handled)
    assert_true(handled)


# --- Choose between `Optional` and an error ---


def test_overdraft_limit_returns_optional() raises:
    var limit = overdraft_limit(True)
    assert_true(same_type[type_of(limit), Optional[UInt8]]())
    assert_true(limit)
    assert_equal(limit.value(), 100)
    assert_false(Bool(overdraft_limit(False)))


# --- Add the missing `raises` ---


def test_add_the_missing_raises() raises:
    assert_equal(submit_debit(100, 80), 20)
    with assert_raises(contains="insufficient funds"):
        _ = submit_debit(30, 50)


# --- Trace `else`, `finally`, and `continue` ---


def test_trace_else_finally_continue() raises:
    var output = List[String]()
    var balance: UInt8 = 100
    var amounts: List[UInt8] = [80, 50]
    for amount in amounts:
        var new_balance: UInt8
        try:
            new_balance = withdraw(balance, amount)
        except e:
            output.append(String(t"Declined {amount}: {e}"))
            continue
        else:
            balance = new_balance
            output.append(String(t"Balance {balance}"))
        finally:
            output.append(String(t"Logged {amount}"))
        output.append("Next")
    assert_equal(
        output,
        [
            "Balance 20",
            "Logged 80",
            "Next",
            "Declined 50: insufficient funds",
            "Logged 50",
        ],
    )


# --- Choose `Optional` or an error ---


def test_choose_optional() raises:
    assert_false(Bool(overdraft_limit(False)))
    assert_equal(overdraft_limit(True).value(), 100)


def main() raises:
    test_withdraw_raises()
    test_try_except_continues()
    test_else_and_finally()
    test_else_errors_go_to_caller()
    test_overdraft_limit_returns_optional()
    test_add_the_missing_raises()
    test_trace_else_finally_continue()
    test_choose_optional()
