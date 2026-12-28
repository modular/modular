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
# Tests for the closure-declarations.mdx claims.
#
# Compiler verified: 2026-12-14, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-14 (1.3 rewrite of the page)
#
# Page claims, and where each is verified
#
#   1. A capture list gives a nested `def` access to enclosing-scope values.
#      -> test_capture_list
#   2. Without captures, a nested `def` still uses the enclosing function's
#      parameters. -> test_parameters_substitute
#   3. Capture-list grammar: a bare name captures by `imm`, entry order
#      doesn't matter, a trailing comma is allowed, a named entry needn't be
#      used, and a named entry overrides the default.
#      -> test_capture_list_grammar
#   4. `imm` reads the outer value at each call. -> test_imm_capture
#   5. `mut` writes through to the outer value. -> test_mut_capture
#   6. `var` copies at the declaration; each call starts from that copy.
#      -> test_var_capture
#   7. `var name^` and `name^` transfer, and the name is usable again once
#      reassigned. -> test_transfer_capture
#   8. `ref` keeps the outer binding's mutability. -> test_ref_capture
#   9. A convention with no name is the default for unnamed values.
#      -> test_default_convention
#  10. Closures copy implicitly when their captures do; copies of a `mut`
#      closure share the reference; `type_of(c)(copy=c)` copies explicitly,
#      including a closure that transferred in a `List`.
#      -> test_copying_closures
#  11. A closure can declare parameters and effects.
#      -> test_parametric_closure, test_raising_closure
#  12. A capture list can name another closure. -> test_capture_closure
#  13. A method's closure can capture `self`. -> test_capture_self
#  14. A closure that captures nothing is thin; a parametric thin closure
#      matches a parametric thin type, or a plain one once bound.
#      -> test_thin_closures
#  15. A thin closure can be stored in a field, reassigned, returned, passed
#      as a compile-time parameter, and handed to C with `abi(.c)`.
#      -> test_thin_closure_uses
#  16. A struct with a function-type parameter stores a closure.
#      -> test_store_closure_in_struct
#
# Not tested (each is a compile error, so there's no runtime behavior to
# assert; each was confirmed against the compiler on the build above):
#   - using an enclosing-scope value without capturing it
#   - a capture list before the effects
#   - `^` after `imm`, `mut`, or `ref`
#   - two default entries in one capture list
#   - naming a value that isn't in scope
#   - a missing comma, a missing `}`, or a literal in a capture list
#   - writing through an `imm` or bare-name capture
#   - using a name after a transfer capture
#   - a `var` capture of a `List`, or implicitly copying a closure that
#     transferred one in
#   - calling `.copy()` on a closure
#   - `{imm}` with no names making a closure non-thin
#   - returning a capturing closure; passing one as a `thin` type
from std.testing import assert_equal

# --- Closure declarations ---


def test_capture_list() raises:
    var multiplier = 3

    def scale(reading: Int) {imm multiplier} -> Int:
        return reading * multiplier

    assert_equal(scale(14), 42)


# --- Syntax ---


def scaled[factor: Int](reading: Int) -> Int:
    def apply(value: Int) {} -> Int:
        return value * factor

    return apply(reading)


def test_parameters_substitute() raises:
    assert_equal(scaled[3](14), 42)


# --- Capture list grammar ---


def test_capture_list_grammar() raises:
    var limit = 10
    var total = 0
    var label = "batch-1"

    def within(reading: Int) {limit} -> Bool:  # bare name: imm
        return reading < limit

    def record(
        amount: Int,
    ) {mut total, limit,}:  # trailing comma
        if amount < limit:
            total += amount

    def unused() {imm label} -> Int:  # named, never used
        return 0

    def overridden() {var label, mut} -> String:  # order, override
        total += 1
        return label

    assert_equal(within(5), True)
    record(4)
    assert_equal(total, 4)
    assert_equal(unused(), 0)
    label = "batch-2"
    assert_equal(overridden(), "batch-1")  # label copied, not mut
    assert_equal(label, "batch-2")
    assert_equal(total, 5)  # default mut reached total


# --- Capture conventions ---

# --- `imm` ---


def test_imm_capture() raises:
    var limit = 10

    def within(reading: Int) {imm limit} -> Bool:
        return reading < limit

    assert_equal(within(5), True)
    limit = 3
    assert_equal(within(5), False)


# --- `mut` ---


def test_mut_capture() raises:
    var total = 0

    def record(amount: Int) {mut total}:
        total += amount

    record(120)
    record(45)
    assert_equal(total, 165)


# --- `var` ---


def test_var_capture() raises:
    var start = 1

    def next_id() {var start} -> Int:
        start += 1
        return start

    assert_equal(next_id(), 2)
    assert_equal(next_id(), 2)  # each call starts from the copy
    assert_equal(start, 1)  # the outer value is untouched
    start = 50
    assert_equal(next_id(), 2)  # the copy was made at the declaration
    assert_equal(start, 50)


# --- `var name^` ---


def test_transfer_capture() raises:
    var samples: List[Int] = [5500, 5480, 5530]

    def count_samples() {var samples^} -> Int:
        return len(samples)

    assert_equal(count_samples(), 3)
    samples = [5500]  # reassigning makes the name usable again
    assert_equal(len(samples), 1)

    var joints: List[String] = ["shoulder", "elbow"]

    def count_joints() {joints^} -> Int:  # same as var joints^
        return len(joints)

    assert_equal(count_joints(), 2)


# --- `ref` ---


def describe(ref readings: List[Int]) -> String:
    def mutability() {ref readings} -> String:
        comptime if origin_of(readings).mut:
            return "mutable"
        else:
            return "immutable"

    return mutability()


def from_imm(readings: List[Int]) -> String:
    return describe(readings)


def from_mut(mut readings: List[Int]) -> String:
    return describe(readings)


def test_ref_capture() raises:
    var readings: List[Int] = [5500]
    assert_equal(from_imm(readings), "immutable")
    assert_equal(from_mut(readings), "mutable")


# --- Default convention ---


def test_default_convention() raises:
    var processed = 0
    var label = "batch-1"

    def step() {mut, var label} -> String:
        processed += 1
        return label + " " + String(processed)

    assert_equal(step(), "batch-1 1")
    label = "batch-2"
    assert_equal(step(), "batch-1 2")  # label was copied
    assert_equal(label, "batch-2")
    assert_equal(processed, 2)


# --- Copying closures ---


def test_copying_closures() raises:
    var hits = 0

    def bump() {mut hits}:
        hits += 1

    var other = bump  # implicit copy; both copies reference hits
    other()
    bump()
    assert_equal(hits, 2)

    var label = "sensor-1"

    def tag() {var^} -> String:
        return label

    var clone = type_of(tag)(copy=tag)
    assert_equal(clone(), "sensor-1")
    assert_equal(tag(), "sensor-1")

    var count = 5

    def get_count() {var count} -> Int:
        return count

    var count_copy = get_count  # an Int capture copies implicitly
    assert_equal(count_copy(), 5)

    var samples: List[Int] = [5500, 5480, 5530]

    def report() {var samples^} -> Int:
        return len(samples)

    var report_copy = type_of(report)(copy=report)
    assert_equal(report_copy(), 3)
    assert_equal(report(), 3)


# --- Parameters, effects, and nesting ---


def test_parametric_closure() raises:
    var base = 100

    def offset[T: Intable](value: T) {imm base} -> Int:
        return Int(value) + base

    assert_equal(offset(5), 105)
    assert_equal(offset[Float64](3.7), 103)


def test_raising_closure() raises:
    var limit = 3

    def check(count: Int) raises {var limit} -> Int:
        if count > limit:
            raise Error("over limit")
        return count

    assert_equal(check(2), 2)
    var message = String()
    try:
        _ = check(4)
    except e:
        message = String(e)
    assert_equal(message, "over limit")


def test_capture_closure() raises:
    var step = 3

    def advance(position: Int) {var step} -> Int:
        return position + step

    def advance_twice(position: Int) {var advance} -> Int:
        return advance(advance(position))

    assert_equal(advance_twice(5), 11)


@fieldwise_init
struct Tally:
    var count: Int

    def add_twice(mut self):
        def bump() {mut self}:
            self.count += 1

        bump()
        bump()


def test_capture_self() raises:
    var tally = Tally(0)
    tally.add_twice()
    assert_equal(tally.count, 2)


# --- Thin closures and lifetime ---

comptime Rounding = def[step: Int](Int) thin -> Int


def round_to_hundreds[F: Rounding](value: Int) -> Int:
    return F[100](value)


def test_thin_closures() raises:
    def square(value: Int) -> Int:  # no capture list
        return value * value

    def cube(value: Int) {} -> Int:
        return value * value * value

    var op: def(Int) thin -> Int = square
    assert_equal(op(4), 16)
    op = cube
    assert_equal(op(2), 8)

    def round_to[step: Int](value: Int) {} -> Int:
        return value // step * step

    # parametric thin type
    assert_equal(round_to_hundreds[round_to](5487), 5400)
    # plain thin type once bound
    var to_tens: def(Int) thin -> Int = round_to[10]
    assert_equal(to_tens(5487), 5480)


@fieldwise_init
struct Transform(Copyable):
    var apply: def(Int) thin -> Int


def run_step[step: def(Int) thin -> Int](value: Int) -> Int:
    return step(value)


def pick_rounding() -> def(Int) thin -> Int:
    def round_to_ten(value: Int) {} -> Int:
        return (value + 5) // 10 * 10

    return round_to_ten


def test_thin_closure_uses() raises:
    def to_tenths(value: Int) {} -> Int:
        return value * 10

    def round_down(value: Int) {} -> Int:
        return value // 10 * 10

    var step = Transform(to_tenths)  # field
    assert_equal(step.apply(4), 40)

    var rounding: def(Int) thin -> Int = round_down
    assert_equal(rounding(5487), 5480)
    rounding = pick_rounding()  # returned from a function
    assert_equal(rounding(5487), 5490)

    assert_equal(run_step[to_tenths](4), 40)  # compile-time parameter

    def add(lhs: Int32, rhs: Int32) abi(.c) {} -> Int32:
        return lhs + rhs

    var callback: def(Int32, Int32) thin abi(.c) -> Int32 = add
    assert_equal(callback(40, 2), 42)


struct Calibrator[F: def(Int) -> Int](Movable):
    var adjust: Self.F

    def __init__(out self, var adjust: Self.F):
        self.adjust = adjust^

    def calibrate(self, reading: Int) -> Int:
        return self.adjust(reading)


def test_store_closure_in_struct() raises:
    var gain = 4

    def apply_gain(reading: Int) {var gain} -> Int:
        return reading * gain

    var calibrator = Calibrator(apply_gain)
    assert_equal(calibrator.calibrate(5), 20)


def main() raises:
    test_capture_list()
    test_parameters_substitute()
    test_capture_list_grammar()
    test_imm_capture()
    test_mut_capture()
    test_var_capture()
    test_transfer_capture()
    test_ref_capture()
    test_default_convention()
    test_copying_closures()
    test_parametric_closure()
    test_raising_closure()
    test_capture_closure()
    test_capture_self()
    test_thin_closures()
    test_thin_closure_uses()
    test_store_closure_in_struct()
