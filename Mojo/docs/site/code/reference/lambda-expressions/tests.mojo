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
# Tests for the lambda-expressions.mdx claims.
#
# Compiler verified: 2026-12-14, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-14 (1.3 rewrite of the page)
#
# Page claims, and where each is verified
#
#   1. A lambda's body is one expression, and its value is the result.
#      -> test_fully_typed
#   2. With a contextual type, a lambda can leave out every type.
#      -> test_untyped_with_context
#   3. Without an argument list, a lambda takes no arguments.
#      -> test_no_arguments
#   4. An unparenthesized argument list ends at `:`, `->`, or `{`, and allows
#      a trailing comma. -> test_unparenthesized_arguments
#   5. A fully typed lambda without `->` takes its return type from the body.
#      -> test_result_from_body
#   6. Each form in the inference table works with a contextual type.
#      -> test_inference_forms
#   7. Arguments, parameters, default values, returns, and annotations supply
#      a contextual type. -> test_contextual_types
#   8. Context supplies variadic forms, conventions, parameter kinds, error
#      types, and `abi(.c)`. -> test_context_supplies
#   9. An open return type, as in `map`, needs `->`; `filter` needs no
#      types. -> test_open_result_types
#  10. Inside a generic function, an untyped lambda takes its types from the
#      context. -> test_lambdas_in_generic_code
#  11. A lambda can declare type parameters or use `Some[Trait]`; a result
#      that depends on them is written out. -> test_generic_lambdas
#  12. Without a capture list, a lambda captures what it uses by `imm`; a
#      capture list can say `mut`. -> test_captures
#  13. A thin lambda binds to `comptime` and runs at compile time, passes as
#      a `thin` parameter, goes in a field, returns from a function, and uses
#      `abi(.c)`; a struct's `comptime` lambda uses the struct's parameters.
#      -> test_thin_lambdas
#  14. A parametric lambda can be thin; once bound, it converts to a plain
#      `thin` type. -> test_parametric_thin_lambda
#  15. A capturing lambda passes to a type parameter bounded by a function
#      type. -> test_capturing_lambda_bounds
#  16. A lambda can contain another lambda and can be called in place.
#      -> test_nested_and_in_place
#  17. A `raises` lambda raises by calling a function that raises.
#      -> test_raising_lambda
#
# Not tested (each is a compile error, so there's no runtime behavior to
# assert; each was confirmed against the compiler on the build above):
#   - effects after an unparenthesized argument list
#   - an untyped lambda with no contextual type, including one called in place
#   - an argument count that doesn't match the context
#   - a fully typed lambda without `abi(.c)` assigned to an `abi(.c)` type
#   - an explicit `-> None` with a body that produces a value
#   - `map` with an untyped result
#   - a generic lambda whose result depends on its own type parameter, with
#     no `->`
#   - mutation through an implicit `imm` capture
#   - an outer value used under `{}` or in a `thin` context
#   - `{imm}` with no names making a lambda non-thin
#   - a capturing lambda bound to `comptime` or passed as a `thin` type
#   - `thin` in a lambda signature; a statement such as `raise` in the body
#
# Headings with no banner: Inference edge cases (every claim is a compile
# error listed above), Nested `def` versus `lambda` (a summary table; its
# rows are tested here and in the closure-declarations suite), and Errors.
from std.testing import assert_equal

# --- Lambda expressions ---


def area(measure: Some[def(Int, Int) -> Int]) -> Int:
    return measure(4, 5)


def test_fully_typed() raises:
    var next_count = lambda (count: Int) -> Int: count + 1
    assert_equal(next_count(41), 42)


def test_untyped_with_context() raises:
    assert_equal(area(lambda width, height: width * height), 20)


# --- Syntax ---


def apply_one(step: Some[def(Int) -> Int]) -> Int:
    return step(20)


def test_no_arguments() raises:
    var answer = lambda: 42
    assert_equal(answer(), 42)


def test_unparenthesized_arguments() raises:
    var offset = 1
    assert_equal(apply_one(lambda reading: reading + 1), 21)  # ends at :
    assert_equal(apply_one(lambda reading -> Int: reading * 2), 40)  # at ->
    assert_equal(apply_one(lambda reading {imm offset}: reading + offset), 21)
    assert_equal(apply_one(lambda reading,: reading + 2), 22)  # trailing comma


# --- Type inference ---


def test_result_from_body() raises:
    var double = lambda (reading: Int): reading * 2
    var doubled: Int = double(21)
    assert_equal(doubled, 42)


def test_inference_forms() raises:
    assert_equal(
        area(lambda (width: Int, height: Int) -> Int: width * height), 20
    )
    assert_equal(area(lambda (width: Int, height): width * height), 20)
    assert_equal(area(lambda (width, height): width * height), 20)
    assert_equal(area(lambda width, height: width * height), 20)
    assert_equal(apply_one(lambda width -> Int: width * 2), 40)


# --- Contextual types ---


def apply_thin[step: def(Int) thin -> Int]() -> Int:
    return step(41)


def combine[
    F: def(Int, Int) -> Int, //
](value: Int, merge: F = lambda left, right: left + right) -> Int:
    return merge(value, value)


def pick(negate: Bool) -> def(Int) thin -> Int:
    if negate:
        return lambda value: -value
    return lambda value: value


def test_contextual_types() raises:
    assert_equal(area(lambda width, height: width * height), 20)
    assert_equal(apply_thin[lambda count: count + 1](), 42)
    assert_equal(combine(4), 8)
    assert_equal(combine(4, lambda left, right: left * right), 16)
    assert_equal(pick(True)(5), -5)
    assert_equal(pick(False)(5), 5)

    var halve: def(Int) thin -> Float64 = lambda total: Float64(total) / 2
    assert_equal(halve(3), 1.5)


# --- What context supplies ---


def run_all(step: Some[def(*x: Int) -> Int]) -> Int:
    return step(120, 45, 300)


def exclaim(step: Some[def(var x: String) -> String]) -> String:
    return step("ready")


def count_fields(step: Some[def[*Ts: AnyType](*x: *Ts) -> Int]) -> Int:
    return step("shoulder", 1.57, 5500)


def checked(count: Int) raises -> Int:
    if count < 0:
        raise Error("negative count")
    return count


def run_checked[
    E: AnyType
](step: Some[def(Int) raises E -> Int]) raises E -> Int:
    return step(2)


def test_context_supplies() raises:
    assert_equal(run_all(lambda (*readings): len(readings)), 3)
    assert_equal(exclaim(lambda (var name): name + "!"), "ready!")
    assert_equal(count_fields(lambda [*Ts](*fields): fields.__len__()), 3)
    assert_equal(run_checked(lambda (count) raises: checked(count)), 2)
    assert_equal(run_checked(lambda count: count * 3), 6)

    var c_add: def(Int32, Int32) thin abi(.c) -> Int32 = lambda lhs, rhs: (
        lhs + rhs
    )
    assert_equal(c_add(40, 2), 42)


# --- Open return types ---


def test_open_result_types() raises:
    var sides: List[Int] = [1, 2, 3, 4]
    assert_equal(
        List(map(sides, lambda side -> Int: side * side)), [1, 4, 9, 16]
    )

    var readings: List[Int] = [5500, -1, 5480, -1]
    assert_equal(
        List(filter(readings, lambda reading: reading > 0)), [5500, 5480]
    )


# --- Generic lambdas ---

# --- Lambdas in generic code ---


def sort_descending[T: Comparable & Copyable](mut items: List[T]):
    sort(items, lambda lhs, rhs: lhs > rhs)


def test_lambdas_in_generic_code() raises:
    var readings: List[Int] = [5480, 5530, 5500]
    sort_descending(readings)
    assert_equal(readings, [5530, 5500, 5480])

    var joints: List[String] = ["elbow", "wrist", "shoulder"]
    sort_descending(joints)
    assert_equal(joints, ["wrist", "shoulder", "elbow"])


# --- Lambdas with their own type parameters ---


def test_generic_lambdas() raises:
    var to_count = lambda (value: Some[Intable]): Int(value) + 1
    assert_equal(to_count(41), 42)
    assert_equal(to_count(Float64(2.5)), 3)

    var same = lambda [T: Writable & ImplicitlyCopyable, //](value: T) -> T: (
        value
    )
    assert_equal(same(5500), 5500)
    assert_equal(same("shoulder"), "shoulder")


# --- Captures ---


def test_captures() raises:
    var offset = 10
    var shift = lambda (reading: Int): reading + offset  # imm capture
    assert_equal(shift(5), 15)

    var log: List[Int] = [5500]
    var record = lambda (reading: Int) {mut log}: log.append(reading)
    record(5480)
    assert_equal(log, [5500, 5480])


# --- Thin lambdas ---


@fieldwise_init
struct Transform(Copyable):
    var apply: def(Int) thin -> Int


struct Grid[columns: Int]:
    comptime index = lambda (row: Int, column: Int): row * Self.columns + column


def test_thin_lambdas() raises:
    comptime twice = lambda (value: Int): value * 2
    comptime answer = twice(21)
    assert_equal(answer, 42)

    assert_equal(apply_thin[lambda (count: Int): count + 1](), 42)

    var scale = Transform(lambda (value: Int): value * 10)
    assert_equal(scale.apply(4), 40)
    assert_equal(Grid[4].index(2, 3), 11)

    var c_add = lambda (lhs: Int32, rhs: Int32) abi(.c) -> Int32: lhs + rhs
    assert_equal(c_add(40, 2), 42)


def test_parametric_thin_lambda() raises:
    comptime round_to = lambda [step: Int](value: Int): value // step * step
    var to_tens: def(Int) thin -> Int = round_to[10]
    assert_equal(to_tens(5487), 5480)


def scale_all[F: def(Int) -> Int, //](scale: F, value: Int) -> Int:
    return scale(value)


def test_capturing_lambda_bounds() raises:
    var factor = 3
    assert_equal(scale_all(lambda reading: reading * factor, 5), 15)


# --- Body rules ---


def test_nested_and_in_place() raises:
    assert_equal((lambda (side: Int): side * side)(7), 49)

    var add_after = lambda (base: Int) {}: (
        lambda (step: Int) {imm base}: step + base
    )(3)
    assert_equal(add_after(6), 9)


def test_raising_lambda() raises:
    var check = lambda (count: Int) raises -> Int: checked(count)
    assert_equal(check(2), 2)
    var message = String()
    try:
        _ = check(-1)
    except e:
        message = String(e)
    assert_equal(message, "negative count")


def main() raises:
    test_fully_typed()
    test_untyped_with_context()
    test_no_arguments()
    test_unparenthesized_arguments()
    test_result_from_body()
    test_inference_forms()
    test_contextual_types()
    test_context_supplies()
    test_open_result_types()
    test_lambdas_in_generic_code()
    test_generic_lambdas()
    test_captures()
    test_thin_lambdas()
    test_parametric_thin_lambda()
    test_capturing_lambda_bounds()
    test_nested_and_in_place()
    test_raising_lambda()
