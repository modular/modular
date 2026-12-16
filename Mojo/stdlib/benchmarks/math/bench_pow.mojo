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
"""Benchmarks floating point `SIMD` `**` on the CPU.

Each case runs with one of three kinds of exponent, because they compile
differently:

- `const`: a compile-time constant, which the compiler can specialize on.
- `invariant`: a runtime value that is the same for the whole loop.
- `elementwise`: read from memory with each vector.

Exponents 2 and 3 are integral, and 2.5 takes the `exp(y * log(x))` path.
"""

from std.benchmark import (
    Bench,
    BenchConfig,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
    black_box,
)
from std.random import random_float64, seed
from std.sys import simd_width_of
from std.time import perf_counter_ns

comptime COUNT = 1 << 14


def make_inputs[dtype: DType](seed_value: Int) -> List[Scalar[dtype]]:
    seed(seed_value)
    var inputs = List[Scalar[dtype]](capacity=COUNT)
    for _ in range(COUNT):
        inputs.append(random_float64(0.5, 4.0).cast[dtype]())
    return inputs^


@inline(.never)
def pow_const[
    dtype: DType, //, exponent: Scalar[dtype]
](src: ImmSpan[Scalar[dtype], _], dst: MutSpan[Scalar[dtype], _]):
    comptime width = simd_width_of[dtype]()
    var x = src.unsafe_ptr()
    var y = dst.unsafe_ptr()
    for i in range(0, COUNT, width):
        var v = x.unsafe_load[width=width](i)
        y.unsafe_store(i, v ** SIMD[dtype, width](exponent))


@inline(.never)
def pow_invariant[
    dtype: DType
](
    src: ImmSpan[Scalar[dtype], _],
    dst: MutSpan[Scalar[dtype], _],
    exponent: Scalar[dtype],
):
    comptime width = simd_width_of[dtype]()
    var e = SIMD[dtype, width](black_box(exponent))
    var x = src.unsafe_ptr()
    var y = dst.unsafe_ptr()
    for i in range(0, COUNT, width):
        y.unsafe_store(i, x.unsafe_load[width=width](i) ** e)


@inline(.never)
def pow_elementwise[
    dtype: DType
](
    src: ImmSpan[Scalar[dtype], _],
    exponents: ImmSpan[Scalar[dtype], _],
    dst: MutSpan[Scalar[dtype], _],
):
    comptime width = simd_width_of[dtype]()
    var x = src.unsafe_ptr()
    var e = exponents.unsafe_ptr()
    var y = dst.unsafe_ptr()
    for i in range(0, COUNT, width):
        var v = x.unsafe_load[width=width](i)
        y.unsafe_store(i, v ** e.unsafe_load[width=width](i))


def add_dtype[dtype: DType](mut m: Bench) raises:
    var src = make_inputs[dtype](0xC0FFEE)
    var dst = List[Scalar[dtype]](length=COUNT, fill=0)
    var measures: List[ThroughputMeasure] = [
        ThroughputMeasure(BenchMetric.elements, COUNT)
    ]

    comptime for value in [2.0, 3.0, 2.5]:
        comptime exponent = value.cast[dtype]()
        var exponents = List[Scalar[dtype]](length=COUNT, fill=exponent)

        def run_const() {imm src, mut dst}:
            pow_const[exponent](src, dst)

        def run_invariant() {imm src, mut dst}:
            pow_invariant(src, dst, exponent)

        def run_elementwise() {imm src, imm exponents, mut dst}:
            pow_elementwise(src, exponents, dst)

        var input_id = String(dtype, "/", value)
        m.bench_function(run_const, BenchId("pow_const", input_id), measures)
        m.bench_function(
            run_invariant, BenchId("pow_invariant", input_id), measures
        )
        m.bench_function(
            run_elementwise, BenchId("pow_elementwise", input_id), measures
        )


def main() raises:
    # A pass takes microseconds, so the floor runs each case long enough for
    # a stable mean.
    var m = Bench(BenchConfig(num_repetitions=3, min_runtime_secs=0.1))
    if m.mode == .benchmark:
        # Brings the core to its full clock before the first case is timed.
        var warmup_src = make_inputs[DType.float32](0)
        var warmup_dst = List[Float32](length=COUNT, fill=0)
        var start = perf_counter_ns()
        while perf_counter_ns() - start < 500_000_000:
            pow_invariant(warmup_src, warmup_dst, 2.5)
    add_dtype[DType.float32](m)
    add_dtype[DType.float64](m)
    m.dump_report()
