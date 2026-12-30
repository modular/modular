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

# Measures `Span[Scalar[dtype]].__contains__` when the value is absent, so
# every call scans the whole span. The element types cover each SIMD width the
# search can use, including 64-bit types, whose native vector holds only 2 or 4
# lanes.

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, black_box, keep

comptime SIZES = [16, 256, 4096, 65536]
comptime DTYPES = [DType.uint8, DType.int32, DType.int64, DType.float64]


def bench_span_contains[dtype: DType, size: Int](mut b: Bencher) raises:
    var data = List(length=size, fill=Scalar[dtype](1))

    @inline(.always)
    def call_fn() {imm data}:
        var found = black_box(Scalar[dtype](0)) in Span(black_box(data))
        keep(found)

    b.iter(call_fn)
    _ = data^


def main() raises:
    # Small spans take a few nanoseconds, so let the harness batch until a run
    # is long enough to time.
    var m = Bench(BenchConfig(min_runtime_secs=0.01, max_iters=10_000_000))
    comptime for dtype in DTYPES:
        comptime for size in SIZES:
            m.bench_function(
                bench_span_contains[dtype, size],
                BenchId(String(t"span_contains/{dtype}/{size}")),
            )
    m.dump_report()
