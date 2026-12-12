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

from std.collections import Counter

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, black_box, keep


# ===-----------------------------------------------------------------------===#
# Benchmark Data
# ===-----------------------------------------------------------------------===#
def make_counter(num_keys: Int, count: Int) -> Counter[Int]:
    var c = Counter[Int]()
    for i in range(num_keys):
        c[i] = count
    return c^


# ===-----------------------------------------------------------------------===#
# Benchmark Counter.elements()
# ===-----------------------------------------------------------------------===#
def bench_elements_unique[size: Int](mut b: Bencher) raises:
    """Benchmark `elements()` with `size` keys, each with a count of 1."""
    var c = make_counter(size, 1)

    @inline(.always)
    def call_fn() {imm}:
        keep(len(black_box(c).elements()))

    b.iter(call_fn)


def bench_elements_repeated[size: Int](mut b: Bencher) raises:
    """Benchmark `elements()` with 10 keys, each with a count of `size / 10`."""
    var c = make_counter(10, size // 10)

    @inline(.always)
    def call_fn() {imm}:
        keep(len(black_box(c).elements()))

    b.iter(call_fn)


def main() raises:
    var m = Bench(BenchConfig(num_repetitions=10))
    comptime sizes = (10, 1000, 1_000_000)

    comptime for i in range(len(sizes)):
        comptime size = sizes[i]
        m.bench_function(
            bench_elements_unique[size],
            BenchId(String("bench_counter_elements_unique[", size, "]")),
        )
        m.bench_function(
            bench_elements_repeated[size],
            BenchId(String("bench_counter_elements_repeated[", size, "]")),
        )

    print(m)
