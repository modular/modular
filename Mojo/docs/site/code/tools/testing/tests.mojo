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
# Tests for testing.mdx claims that hold inside one process: the example
# code, assertion behavior, test doubles, and random seeding.
#
# Not tested here (process behavior; see test_testing.sh):
#   - Discovery rules, the report, output streams, exit status, flags,
#     aborts, the shell loop, colors, and compile errors.
from std.random import random_si64, seed
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)
from std.time import perf_counter_ns


# ===-------------------------------------------------------------------=== #
# Example code: src/netutil/port.mojo
# ===-------------------------------------------------------------------=== #


def parse_port(text: StringSpan) raises -> Int:
    if text.byte_length() == 0:
        raise Error("empty port")
    var port = 0
    for byte in text.as_bytes():
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            raise Error(t"not a digit in port: {text}")
        port = port * 10 + Int(byte) - ord("0")
        if port > 65535:
            raise Error(t"port out of range: {text}")
    if port == 0:
        raise Error(t"port out of range: {text}")
    return port


def test_parse_port_accepts_range_ends() raises:
    assert_equal(parse_port("1"), 1)
    assert_equal(parse_port("65535"), 65535)


def test_parse_port_rejects_bad_input() raises:
    with assert_raises(contains="empty port"):
        _ = parse_port("")
    with assert_raises(contains="out of range"):
        _ = parse_port("65536")
    with assert_raises(contains="not a digit"):
        _ = parse_port("-1")


# ===-------------------------------------------------------------------=== #
# Check values
# ===-------------------------------------------------------------------=== #


def test_assert_true_fragment() raises:
    assert_true(parse_port("443") == 443, "HTTPS port")


def test_message_is_the_failure_reason() raises:
    try:
        assert_equal(parse_port("80"), 81, "HTTP port")
    except e:
        assert_true("reason: HTTP port" in String(e))
        return
    raise Error("assert_equal didn't raise")


def test_almost_equal_checks_every_lane() raises:
    var measured = SIMD[DType.float64, 2](0.1 + 0.2, 1.0)
    assert_almost_equal(measured, SIMD[DType.float64, 2](0.3, 1.0))
    with assert_raises(contains="is not close to"):
        assert_almost_equal(measured, SIMD[DType.float64, 2](0.3, 1.5))


def test_almost_equal_tolerances() raises:
    assert_almost_equal(100.0, 100.4, atol=0.5)
    assert_almost_equal(100.0, 101.0, rtol=0.02)
    with assert_raises():
        assert_almost_equal(100.0, 100.4, atol=0.1)


# ===-------------------------------------------------------------------=== #
# Test errors
# ===-------------------------------------------------------------------=== #


@fieldwise_init
struct ParseError(Equatable, Writable):
    var line: Int

    def write_to(self, mut writer: Some[Writer]):
        writer.write("parse error on line ", self.line)


def parse_config() raises ParseError:
    raise ParseError(3)


def test_assert_raises_fails_without_an_error() raises:
    try:
        with assert_raises():
            _ = parse_port("8080")
    except e:
        assert_true("Didn't raise" in String(e))
        return
    raise Error("assert_raises passed without an error")


def test_assert_raises_propagates_a_mismatch() raises:
    try:
        with assert_raises(contains="out of range"):
            _ = parse_port("80a")
    except e:
        assert_true("not a digit" in String(e))
        return
    raise Error("assert_raises swallowed a mismatched error")


def test_assert_raises_accepts_typed_errors() raises:
    with assert_raises():
        parse_config()
    with assert_raises(contains="line 3"):
        parse_config()


def parse_config_untyped() raises:
    raise ParseError(3)


def test_assert_raises_checks_type_value_and_fields() raises:
    with assert_raises[ParseError]():
        parse_config()
    with assert_raises(error=ParseError(3)):
        parse_config()
    with assert_raises(check=lambda (e: ParseError) -> Bool: e.line == 3):
        parse_config()


def test_assert_raises_propagates_a_value_mismatch() raises:
    try:
        with assert_raises(error=ParseError(4)):
            parse_config()
    except e:
        assert_true("line 3" in String(e))
        return
    raise Error("assert_raises swallowed an unequal error")


def test_assert_raises_matches_the_static_type() raises:
    try:
        with assert_raises[ParseError]():
            parse_config_untyped()
    except e:
        assert_true("line 3" in String(e))
        return
    raise Error("assert_raises matched an error raised through plain raises")


# ===-------------------------------------------------------------------=== #
# Test doubles
# ===-------------------------------------------------------------------=== #


trait Clock:
    def now_seconds(self) -> Int:
        ...


struct MonotonicClock(Clock):
    def __init__(out self):
        pass

    def now_seconds(self) -> Int:
        return Int(perf_counter_ns() // 1_000_000_000)


struct FixedClock(Clock):
    var seconds: Int

    def __init__(out self, seconds: Int):
        self.seconds = seconds

    def now_seconds(self) -> Int:
        return self.seconds


def is_expired(clock: Some[Clock], expires_at: Int) -> Bool:
    return clock.now_seconds() >= expires_at


def test_fake_clock_controls_expiry() raises:
    assert_true(is_expired(FixedClock(1_800), expires_at=1_800))
    assert_false(is_expired(FixedClock(1_799), expires_at=1_800))


def test_real_clock_conforms() raises:
    assert_true(is_expired(MonotonicClock(), expires_at=0))


# ===-------------------------------------------------------------------=== #
# Count copies and destructions
# ===-------------------------------------------------------------------=== #


struct CopyCounter[origin: MutOrigin](Copyable):
    var copies: Pointer[Int, Self.origin]

    def __init__(out self, copies: MutPointer[Int, Self.origin]):
        self.copies = copies

    def __init__(out self, *, copy: Self):
        self.copies = copy.copies
        self.copies[] += 1


struct DestroyCounter[origin: MutOrigin](Movable):
    var destroyed: Pointer[Int, Self.origin]

    def __init__(out self, destroyed: Pointer[Int, Self.origin]):
        self.destroyed = destroyed

    def __deinit__(deinit self):
        self.destroyed[] += 1


def reverse_queue[T: Movable & Deinitable](var queue: List[T]) -> List[T]:
    var reversed = List[T](capacity=len(queue))
    while len(queue) > 0:
        reversed.append(queue.pop())
    return reversed^


def reverse_by_copying[T: Copyable & Deinitable](queue: List[T]) -> List[T]:
    var reversed = List[T](capacity=len(queue))
    for i in range(len(queue) - 1, -1, -1):
        reversed.append(queue[i].copy())
    return reversed^


def test_counter_sees_no_copies_in_reverse_queue() raises:
    var copies = 0
    var queue = List[CopyCounter[origin_of(copies)]]()
    queue.append(CopyCounter(Pointer(to=copies)))
    queue.append(CopyCounter(Pointer(to=copies)))
    var reversed = reverse_queue(queue^)
    assert_equal(copies, 0)
    assert_equal(len(reversed), 2)


def test_counter_sees_copies() raises:
    var copies = 0
    var queue = List[CopyCounter[origin_of(copies)]]()
    queue.append(CopyCounter(Pointer(to=copies)))
    queue.append(CopyCounter(Pointer(to=copies)))
    var reversed = reverse_by_copying(queue)
    assert_equal(copies, 2)
    assert_equal(len(reversed), 2)


def test_counter_sees_each_destruction_once() raises:
    var destroyed = 0
    var queue = List[DestroyCounter[origin_of(destroyed)]]()
    queue.append(DestroyCounter(Pointer(to=destroyed)))
    queue.append(DestroyCounter(Pointer(to=destroyed)))
    var reversed = reverse_queue(queue^)
    assert_equal(destroyed, 0)
    _ = reversed^
    assert_equal(destroyed, 2)


# ===-------------------------------------------------------------------=== #
# Use random inputs
# ===-------------------------------------------------------------------=== #


def test_round_trips_random_ports() raises:
    seed(20261124)
    for _ in range(1000):
        var port = Int(random_si64(1, 65535))
        assert_equal(parse_port(String(port)), port)


def test_seed_repeats_the_sequence() raises:
    seed(20261124)
    var first = random_si64(1, 65535)
    seed(20261124)
    assert_equal(random_si64(1, 65535), first)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
