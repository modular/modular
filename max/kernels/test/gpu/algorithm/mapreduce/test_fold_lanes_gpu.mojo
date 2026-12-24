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
"""`fold.lanes` and `join_all` on a GPU, where the fold takes the pairwise tree.

Each thread folds its own state, so the result checks the tree, not a
cross-thread join: a bf16 argmax with ties (two fields of different sizes)
and a bool "any" (its lanes are bits).
"""

from algorithm.mapreduce import fold
from algorithm.mapreduce.join import SingleParticipant
from algorithm.mapreduce.reduce_op import ReduceOp, Reducer
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.testing import assert_equal


struct ArgMax[dtype: DType, W: Int](ReduceOp):
    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ArgMax[Self.dtype, n]
    var values: SIMD[Self.dtype, Self.W]
    var indices: SIMD[DType.int64, Self.W]

    def __init__(out self):
        self.values = SIMD[Self.dtype, Self.W](Scalar[Self.dtype].min)
        self.indices = SIMD[DType.int64, Self.W](Int64.max)

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        var other = Self()
        other.values = values
        other.indices = indices
        self.join(other)

    def join(mut self, other: Self):
        var keep = self.values.gt(other.values) | (
            self.values.eq(other.values) & self.indices.lt(other.indices)
        )
        self.values = keep.select(self.values, other.values)
        self.indices = keep.select(self.indices, other.indices)

    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        var result = Self.Lanes[1]()
        result.values = reducer.max(self.values)
        result.indices = reducer.min(
            self.values.eq(SIMD[Self.dtype, Self.W](result.values[0])).select(
                self.indices, SIMD[DType.int64, Self.W](Int64.max)
            )
        )
        return result


struct AnyTrue[W: Int](ReduceOp):
    comptime accumulation_dtype = DType.bool
    comptime width = Self.W
    comptime Lanes[n: Int] = AnyTrue[n]
    var acc: SIMD[DType.bool, Self.W]

    def __init__(out self):
        self.acc = SIMD[DType.bool, Self.W](fill=False)

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        self.acc |= values

    def join(mut self, other: Self):
        self.acc |= other.acc


comptime WIDTH = 8
comptime THREADS = 64


def _value(thread: Int, j: Int) -> Int:
    return (thread * 7 + j * 3) % 5


def kernel[
    values_origin: MutOrigin, indices_origin: MutOrigin, any_origin: MutOrigin
](
    values: MutPointer[Float32, values_origin],
    indices: MutPointer[Int64, indices_origin],
    any_true: MutPointer[Int32, any_origin],
):
    var thread = Int(global_idx.x)
    var state = ArgMax[DType.bfloat16, WIDTH]()
    var flags = AnyTrue[16]()
    comptime for j in range(WIDTH):
        state.values[j] = BFloat16(_value(thread, j))
        state.indices[j] = Int64(WIDTH - j)
    if thread % 3 == 0:
        flags.acc[thread % 16] = True
    var folded = fold.lanes(state)
    var joined = state.join_all(SingleParticipant())
    values.unsafe_offset(2 * thread)[] = folded.values[0].cast[DType.float32]()
    values.unsafe_offset(2 * thread + 1)[] = joined.values[0].cast[
        DType.float32
    ]()
    indices.unsafe_offset(2 * thread)[] = folded.indices[0]
    indices.unsafe_offset(2 * thread + 1)[] = joined.indices[0]
    any_true.unsafe_offset(thread)[] = Int32(fold.lanes(flags).acc[0])


def main() raises:
    with DeviceContext() as ctx:
        var values = ctx.enqueue_create_buffer[DType.float32](2 * THREADS)
        var indices = ctx.enqueue_create_buffer[DType.int64](2 * THREADS)
        var any_true = ctx.enqueue_create_buffer[DType.int32](THREADS)
        ctx.enqueue_function[
            kernel[origin_of(values), origin_of(indices), origin_of(any_true)]
        ](
            values,
            indices,
            any_true,
            grid_dim=1,
            block_dim=THREADS,
        )
        var values_host = ctx.enqueue_create_host_buffer[DType.float32](
            2 * THREADS
        )
        var indices_host = ctx.enqueue_create_host_buffer[DType.int64](
            2 * THREADS
        )
        var any_true_host = ctx.enqueue_create_host_buffer[DType.int32](THREADS)
        ctx.enqueue_copy(values_host, values)
        ctx.enqueue_copy(indices_host, indices)
        ctx.enqueue_copy(any_true_host, any_true)
        ctx.synchronize()

        for thread in range(THREADS):
            var best = -1
            var best_index = Int64.max
            for j in range(WIDTH):
                var v = _value(thread, j)
                var i = Int64(WIDTH - j)
                if v > best or (v == best and i < best_index):
                    best = v
                    best_index = i
            for k in range(2):
                assert_equal(values_host[2 * thread + k], Float32(best))
                assert_equal(indices_host[2 * thread + k], best_index)
            assert_equal(any_true_host[thread], Int32(thread % 3 == 0))
