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
"""Benchmarks comparing bytes with `unsafe_memcmp` and `StringSpan` `==` and
`<` on the CPU.

Every case compares two distinct buffers that agree up to their last byte,
so the comparison reads the whole length, which is the cost of a hash table
key check that succeeds. The lengths sit on both sides of each power of two
up to 64 bytes, since a comparison picks its strategy by length. Every call
passes its spans through `black_box`, so no case is specialized for its
length.
"""

from std.benchmark import (
    Bench,
    BenchConfig,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
    black_box,
    keep,
)
from std.memory import unsafe_memcmp

comptime MAX_LENGTH = 256


def make_bytes() -> List[Byte]:
    var bytes = List[Byte](capacity=MAX_LENGTH)
    for i in range(MAX_LENGTH):
        bytes.append(Byte(ord("a") + i % 26))
    return bytes^


@inline(.never)
def run_memcmp(lhs: ImmSpan[Byte, _], rhs: ImmSpan[Byte, _]):
    keep(unsafe_memcmp(lhs.unsafe_ptr(), rhs.unsafe_ptr(), len(lhs)))


@inline(.never)
def run_eq(lhs: StringSpan, rhs: StringSpan):
    keep(lhs == rhs)


@inline(.never)
def run_lt(lhs: StringSpan, rhs: StringSpan):
    keep(lhs < rhs)


def add_length[length: Int](mut m: Bench, bytes: List[Byte]) raises:
    var equal = bytes.copy()
    var differ = bytes.copy()
    differ[length - 1] += 1

    var lhs = Span(bytes).unsafe_subspan(offset=0, length=length)
    var rhs_equal = Span(equal).unsafe_subspan(offset=0, length=length)
    var rhs_differ = Span(differ).unsafe_subspan(offset=0, length=length)
    var lhs_str = StringSpan(unsafe_from_utf8=lhs)
    var rhs_equal_str = StringSpan(unsafe_from_utf8=rhs_equal)
    var rhs_differ_str = StringSpan(unsafe_from_utf8=rhs_differ)
    var measures: List[ThroughputMeasure] = [
        ThroughputMeasure(BenchMetric.bytes, length)
    ]

    def memcmp_equal() {imm lhs, imm rhs_equal}:
        run_memcmp(black_box(lhs), black_box(rhs_equal))

    def memcmp_differ() {imm lhs, imm rhs_differ}:
        run_memcmp(black_box(lhs), black_box(rhs_differ))

    def eq_equal() {imm lhs_str, imm rhs_equal_str}:
        run_eq(black_box(lhs_str), black_box(rhs_equal_str))

    def eq_differ() {imm lhs_str, imm rhs_differ_str}:
        run_eq(black_box(lhs_str), black_box(rhs_differ_str))

    def lt_differ() {imm lhs_str, imm rhs_differ_str}:
        run_lt(black_box(lhs_str), black_box(rhs_differ_str))

    var input_id = String(length)
    m.bench_function(memcmp_equal, BenchId("memcmp_equal", input_id), measures)
    m.bench_function(
        memcmp_differ, BenchId("memcmp_differ_last", input_id), measures
    )
    m.bench_function(eq_equal, BenchId("eq_equal", input_id), measures)
    m.bench_function(eq_differ, BenchId("eq_differ_last", input_id), measures)
    m.bench_function(lt_differ, BenchId("lt_differ_last", input_id), measures)


def main() raises:
    # A comparison takes nanoseconds, so without a floor on the runtime a
    # sample is too short for the timer to resolve.
    var m = Bench(BenchConfig(num_repetitions=3, min_runtime_secs=0.1))
    var bytes = make_bytes()
    comptime for length in [1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 100, 256]:
        add_length[length](m, bytes)
    m.dump_report()
