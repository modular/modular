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
"""`join.lanes`, `join.workers` and the GPU reducers built on them.

Every thread of one block writes what its reducer returned; the host checks
each against the join of the right participants: a whole warp, an aligned
group of 8 lanes, or the block. A five-field monoid takes the shared-memory
paths; the others take the register shuffle.
"""

from algorithm.mapreduce.gpu.join import BlockReducer, WarpReducer
from algorithm.mapreduce.monoids import (
    ArgMax,
    OnlineLogSumExp,
    ReduceMax,
    Welford,
)
from algorithm.mapreduce.reduce_op import ReduceOp
from max.gpu import WARP_SIZE, thread_idx
from max.gpu.host import DeviceContext
from std.math import exp, iota
from std.testing import assert_almost_equal, assert_equal


struct Five[W: Int = 1](ReduceOp):
    """A sum over five fields, too many for the register shuffle."""

    comptime accumulation_dtype = DType.float32
    comptime width = Self.W
    comptime Lanes[n: Int] = Five[n]
    var a: SIMD[DType.float32, Self.W]
    var b: SIMD[DType.float32, Self.W]
    var c: SIMD[DType.float32, Self.W]
    var d: SIMD[DType.float32, Self.W]
    var e: SIMD[DType.float32, Self.W]

    def __init__(out self):
        self.a = 0
        self.b = 0
        self.c = 0
        self.d = 0
        self.e = 0

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        var v = values
        self.a += v
        self.b += 2 * v
        self.c += 3 * v
        self.d += 4 * v
        self.e += 5 * v

    def join(mut self, other: Self):
        self.a += other.a
        self.b += other.b
        self.c += other.c
        self.d += other.d
        self.e += other.e


comptime THREADS = 256
comptime WIDTH = 4
comptime GROUP = 8
comptime COLUMNS = 14


def _value(thread: Int, lane: Int) -> Int:
    return (thread * 5 + lane * 3) % 13


# Metal has no f64, so the kernel reports in the f32 it accumulates in.
def kernel[origin: MutOrigin](results: MutPointer[Float32, origin]):
    var thread = Int(thread_idx.x)
    var values = SIMD[DType.float32, WIDTH]()
    comptime for j in range(WIDTH):
        values[j] = Float32(_value(thread, j))
    var positions = iota[DType.int64, WIDTH](Int64(thread * WIDTH))

    var arg = ArgMax[DType.float32, DType.int64, WIDTH]()
    arg.accumulate(values, positions)
    var by_warp = arg.join_all(WarpReducer[THREADS // WARP_SIZE]())
    var by_group = arg.join_all(WarpReducer[THREADS // WARP_SIZE, GROUP]())

    var stats = Welford[DType.float32, WIDTH]()
    stats.accumulate(values, positions)
    var by_block = stats.join_all(BlockReducer[THREADS]())

    var five = Five[WIDTH]()
    five.accumulate(values, positions)
    var five_by_block = five.join_all(BlockReducer[THREADS]())
    var five_by_group = five.join_all(
        WarpReducer[THREADS // WARP_SIZE, GROUP]()
    )

    var flag = SIMD[DType.bool, 2](thread % 37 == 0, False)
    var any = WarpReducer[THREADS // WARP_SIZE]().max(flag)
    var small = SIMD[DType.int8, 2](Int8(thread % 3 - 1), 0)
    var small_sum = BlockReducer[THREADS]().sum(small)

    # `fold` skips the monoids' `join_all`, so these take the shuffle:
    # 2-byte values and 8-byte positions, and a 1-byte bool.
    var narrow = ArgMax[DType.bfloat16, DType.int64, WIDTH]()
    narrow.accumulate(values.cast[DType.bfloat16](), positions)
    var narrow_by_group = WarpReducer[THREADS // WARP_SIZE, GROUP]().fold(
        narrow
    )
    var narrow_by_block = BlockReducer[THREADS]().fold(narrow)
    var bits = ReduceMax[DType.bool, WIDTH]()
    bits.acc[1] = thread % 11 == 0
    var bits_by_group = WarpReducer[THREADS // WARP_SIZE, GROUP]().fold(bits)

    var softmax = OnlineLogSumExp[DType.float32, WIDTH]()
    softmax.accumulate(values, positions)
    var softmax_by_block = softmax.join_all(BlockReducer[THREADS]())

    var row = results.unsafe_offset(thread * COLUMNS)
    row.unsafe_offset(0).unsafe_write(Float32(by_warp.acc_values[0]))
    row.unsafe_offset(1).unsafe_write(Float32(by_warp.acc_indices[0]))
    row.unsafe_offset(2).unsafe_write(Float32(by_group.acc_indices[0]))
    row.unsafe_offset(3).unsafe_write(Float32(by_block.mean[0]))
    row.unsafe_offset(4).unsafe_write(Float32(by_block.M2[0]))
    row.unsafe_offset(5).unsafe_write(Float32(five_by_block.e[0]))
    row.unsafe_offset(6).unsafe_write(Float32(five_by_group.c[0]))
    row.unsafe_offset(7).unsafe_write(Float32(Int(any)))
    row.unsafe_offset(8).unsafe_write(Float32(Int(small_sum)))
    row.unsafe_offset(9).unsafe_write(Float32(narrow_by_group.acc_indices[0]))
    row.unsafe_offset(10).unsafe_write(Float32(narrow_by_block.acc_indices[0]))
    row.unsafe_offset(11).unsafe_write(Float32(Int(bits_by_group.acc[0])))
    row.unsafe_offset(12).unsafe_write(Float32(softmax_by_block.m[0]))
    row.unsafe_offset(13).unsafe_write(Float32(softmax_by_block.l[0]))


def _arg_max(first: Int, last: Int) -> Tuple[Int, Int]:
    """Returns the max value of threads `[first, last)` and its lowest
    position."""
    var best = -1
    var position = 0
    for thread in range(first, last):
        for j in range(WIDTH):
            if _value(thread, j) > best:
                best = _value(thread, j)
                position = thread * WIDTH + j
    return (best, position)


def main() raises:
    with DeviceContext() as ctx:
        comptime warp = ctx.default_device_info.warp_size
        var out = ctx.enqueue_create_buffer[DType.float32](THREADS * COLUMNS)
        ctx.enqueue_function[kernel[origin_of(out)]](
            out, grid_dim=1, block_dim=THREADS
        )
        var host = ctx.enqueue_create_host_buffer[DType.float32](
            THREADS * COLUMNS
        )
        ctx.enqueue_copy(host, out)
        ctx.synchronize()

        var count = Float64(THREADS * WIDTH)
        var total = Float64(0)
        for thread in range(THREADS):
            for j in range(WIDTH):
                total += Float64(_value(thread, j))
        var mean = total / count
        var m2 = Float64(0)
        for thread in range(THREADS):
            for j in range(WIDTH):
                m2 += (Float64(_value(thread, j)) - mean) ** 2
        var exp_total = Float64(0)
        for thread in range(THREADS):
            for j in range(WIDTH):
                exp_total += exp(Float64(_value(thread, j) - 12))
        var small_total = 0
        for thread in range(THREADS):
            small_total += thread % 3 - 1

        for thread in range(THREADS):
            var row = thread * COLUMNS
            var warp_first = thread // warp * warp
            var group_first = thread // GROUP * GROUP
            var by_warp = _arg_max(warp_first, warp_first + warp)
            var by_group = _arg_max(group_first, group_first + GROUP)
            assert_equal(Float64(host[row + 0]), Float64(by_warp[0]))
            assert_equal(Float64(host[row + 1]), Float64(by_warp[1]))
            assert_equal(Float64(host[row + 2]), Float64(by_group[1]))
            assert_almost_equal(Float64(host[row + 3]), mean, rtol=1e-4)
            assert_almost_equal(Float64(host[row + 4]), m2, rtol=1e-3)
            assert_almost_equal(Float64(host[row + 5]), 5 * total, rtol=1e-5)
            var group_total = Float64(0)
            for t in range(group_first, group_first + GROUP):
                for j in range(WIDTH):
                    group_total += Float64(_value(t, j))
            assert_almost_equal(
                Float64(host[row + 6]), 3 * group_total, rtol=1e-5
            )
            var any = False
            for t in range(warp_first, warp_first + warp):
                any = any or t % 37 == 0
            assert_equal(Float64(host[row + 7]), Float64(Int(any)))
            assert_equal(Float64(host[row + 8]), Float64(small_total))
            assert_equal(Float64(host[row + 9]), Float64(by_group[1]))
            assert_equal(
                Float64(host[row + 10]), Float64(_arg_max(0, THREADS)[1])
            )
            var group_any = False
            for t in range(group_first, group_first + GROUP):
                group_any = group_any or t % 11 == 0
            assert_equal(Float64(host[row + 11]), Float64(Int(group_any)))
            assert_equal(Float64(host[row + 12]), 12)
            assert_almost_equal(Float64(host[row + 13]), exp_total, rtol=1e-4)
