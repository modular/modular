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
"""The `ReduceOp` contract and the building blocks that move its lanes.

The monoids here are small test monoids: a sum and a boolean "any" use the
default `join_all`; a maximum and an argmax give their own.
"""

from algorithm.mapreduce import fields, fold
from algorithm.mapreduce.join import SingleParticipant
from algorithm.mapreduce.reduce_op import ReduceOp, Reducer
from std.testing import TestSuite, assert_equal, assert_false, assert_true


struct Sum[dtype: DType, W: Int](ReduceOp):
    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = Sum[Self.dtype, n]
    var acc: SIMD[Self.dtype, Self.W]

    def __init__(out self):
        self.acc = SIMD[Self.dtype, Self.W](0)

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        self.acc += values

    def join(mut self, other: Self):
        self.acc += other.acc


struct Max[dtype: DType, W: Int](ReduceOp):
    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = Max[Self.dtype, n]
    var acc: SIMD[Self.dtype, Self.W]

    def __init__(out self):
        self.acc = SIMD[Self.dtype, Self.W](Scalar[Self.dtype].min)

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        self.acc = max(self.acc, values)

    def join(mut self, other: Self):
        self.acc = max(self.acc, other.acc)

    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        var result = Self.Lanes[1]()
        result.acc = reducer.max(self.acc)
        return result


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


def test_lane_round_trip() raises:
    var state = ArgMax[DType.bfloat16, 8]()
    state.values = SIMD[DType.bfloat16, 8](-3, 1, 4, -1, 5, 9, -2, 6)
    state.indices = SIMD[DType.int64, 8](70, 71, 72, 73, 74, 75, 76, 77)
    var copy = ArgMax[DType.bfloat16, 8]()
    comptime for j in range(8):
        var one = fields.lane(state, j)
        assert_equal(one.values[0], state.values[j])
        assert_equal(one.indices[0], state.indices[j])
        fields.set_lane(copy, j, one)
    assert_equal(copy.values, state.values)
    assert_equal(copy.indices, state.indices)


def test_bool_lanes_are_bits() raises:
    var state = AnyTrue[16]()
    state.acc[3] = True
    state.acc[12] = True
    var copy = AnyTrue[16]()
    comptime for j in range(16):
        assert_equal(fields.lane(state, j).acc[0], j == 3 or j == 12)
        fields.set_lane(copy, j, fields.lane(state, j))
    assert_equal(copy.acc, state.acc)
    assert_true(fold.lanes(state).acc[0])
    assert_false(fold.lanes(AnyTrue[16]()).acc[0])
    assert_true(SingleParticipant().max(state.acc))
    assert_false(SingleParticipant().min(state.acc))


def test_rotated_left() raises:
    var state = ArgMax[DType.float32, 8]()
    state.values = SIMD[DType.float32, 8](0, 1, 2, 3, 4, 5, 6, 7)
    state.indices = SIMD[DType.int64, 8](10, 11, 12, 13, 14, 15, 16, 17)
    var rotated = fields.rotated_left[ArgMax[DType.float32, 8], 3](state)
    comptime for j in range(8):
        assert_equal(rotated.values[j], Float32((j + 3) % 8))
        assert_equal(rotated.indices[j], Int64(10 + (j + 3) % 8))


def _check_sum_fold[width: Int]() raises:
    var state = Sum[DType.float32, width]()
    var expected = Float32(0)
    comptime for j in range(width):
        state.acc[j] = Float32(j * j + 1)
        expected += Float32(j * j + 1)
    assert_equal(fold.lanes(state).acc[0], expected)
    assert_equal(state.join_all(SingleParticipant()).acc[0], expected)


def test_fold_matches_the_sum() raises:
    _check_sum_fold[1]()
    _check_sum_fold[2]()
    _check_sum_fold[4]()
    _check_sum_fold[8]()
    _check_sum_fold[16]()


def test_argmax_takes_the_lowest_index_on_a_tie() raises:
    var state = ArgMax[DType.float32, 8]()
    state.values = SIMD[DType.float32, 8](2, 7, 1, 7, 0, 7, 3, 7)
    state.indices = SIMD[DType.int64, 8](40, 15, 2, 9, 0, 33, 1, 12)
    var by_join = fold.lanes(state)
    var by_algebra = state.join_all(SingleParticipant())
    assert_equal(by_join.values[0], 7)
    assert_equal(by_join.indices[0], 9)
    assert_equal(by_algebra.values[0], by_join.values[0])
    assert_equal(by_algebra.indices[0], by_join.indices[0])


def test_join_all_override_matches_the_default() raises:
    var state = Max[DType.int32, 8]()
    state.acc = SIMD[DType.int32, 8](-5, 3, -8, 12, 0, 11, -1, 4)
    assert_equal(state.join_all(SingleParticipant()).acc[0], 12)
    assert_equal(SingleParticipant().fold(state).acc[0], 12)


def test_accumulate_then_fold() raises:
    var state = ArgMax[DType.float32, 4]()
    state.accumulate(
        SIMD[DType.float32, 4](1, 8, 3, 8), SIMD[DType.int64, 4](0, 1, 2, 3)
    )
    state.accumulate(
        SIMD[DType.float32, 4](8, 2, 9, 4), SIMD[DType.int64, 4](4, 5, 6, 7)
    )
    var result = state.join_all(SingleParticipant())
    assert_equal(result.values[0], 9)
    assert_equal(result.indices[0], 6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
