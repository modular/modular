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
"""The tile walks and the masked fold of a row's last tile."""

from algorithm.mapreduce import fold, walk
from algorithm.mapreduce.monoids import ArgMax, ReduceMax, ReduceSum
from std.math import iota
from std.memory import Layout, alloc, dealloc
from std.testing import TestSuite, assert_equal


def _value(position: Int) -> Float32:
    return Float32((position * 7) % 11 - 5)


def _tile[width: Int](column: Int) -> SIMD[DType.float32, width]:
    var tile = SIMD[DType.float32, width]()
    comptime for j in range(width):
        tile[j] = _value(column + j)
    return tile


def _positions[width: Int](column: Int) -> SIMD[DType.int64, width]:
    return iota[DType.int64, width](Int64(column))


def test_tiles_visits_full_tiles_then_the_last_one() raises:
    def full(mut visits: List[Int], column: Int) {}:
        visits.append(column)

    def last(mut visits: List[Int], column: Int, count: Int) {}:
        visits.append(column)
        visits.append(-count)

    for length in [0, 3, 8, 13]:
        var visits = List[Int]()
        walk.tiles[4](length, visits, full, last)
        var expected = List[Int]()
        for column in range(0, length - length % 4, 4):
            expected.append(column)
        if length % 4:
            expected.append(length - length % 4)
            expected.append(-(length % 4))
        assert_equal(visits, expected)


def test_stateless_tiles() raises:
    var full_allocation = alloc(Layout[Int](length=1))
    var last_allocation = alloc(Layout[Int](length=2))
    var full_calls = full_allocation.unsafe_ptr()
    var last_call = last_allocation.unsafe_ptr()
    full_calls.unsafe_write(0)

    def full(column: Int) {var full_calls}:
        full_calls.unsafe_write(full_calls.unsafe_load() + 1)

    def last(column: Int, count: Int) {var last_call}:
        last_call.unsafe_write(column)
        last_call.unsafe_offset(1).unsafe_write(count)

    walk.tiles[8](21, full, last)
    var calls = full_calls.unsafe_load()
    var last_column = last_call.unsafe_load()
    var last_count = last_call.unsafe_offset(1).unsafe_load()
    dealloc(full_allocation^)
    dealloc(last_allocation^)
    assert_equal(calls, 2)
    assert_equal(last_column, 16)
    assert_equal(last_count, 5)


def _sum_by_chains[count: Int](length: Int) -> Float32:
    def full(mut state: ReduceSum[DType.float32, 4], column: Int) {}:
        state.accumulate(_tile[4](column), _positions[4](column))

    def last(
        mut state: ReduceSum[DType.float32, 4], column: Int, count: Int
    ) {}:
        fold.last_tile(state, _tile[4](column), _positions[4](column), count)

    var state = ReduceSum[DType.float32, 4]()
    walk.chains[4, count](length, state, full, last)
    return fold.lanes(state).acc[0]


def test_chains_match_a_plain_sum() raises:
    for length in [0, 3, 4, 13, 37, 64]:
        var expected = Float32(0)
        for position in range(length):
            expected += _value(position)
        assert_equal(_sum_by_chains[1](length), expected)
        assert_equal(_sum_by_chains[2](length), expected)
        assert_equal(_sum_by_chains[4](length), expected)


def test_chains_keep_the_lowest_position_of_a_tie() raises:
    comptime State = ArgMax[DType.float32, DType.int64, 4]

    def full(mut state: State, column: Int) {}:
        state.accumulate(_tile[4](column), _positions[4](column))

    def last(mut state: State, column: Int, count: Int) {}:
        fold.last_tile(state, _tile[4](column), _positions[4](column), count)

    var state = State()
    walk.chains[4, 4](45, state, full, last)
    var result = fold.lanes(state)
    # _value is 5 at positions 3, 14, 25 and 36, in different chains.
    assert_equal(result.acc_values[0], 5)
    assert_equal(result.acc_indices[0], 3)


def test_masked_lanes_and_the_last_tile() raises:
    var state = ReduceMax[DType.float32, 8]()
    state.acc = SIMD[DType.float32, 8](4, 9, 2, 30, 31, 32, 33, 34)
    var masked = fold.masked_lanes(state, 3)
    assert_equal(fold.lanes(masked).acc[0], 9)
    assert_equal(masked.acc[5], ReduceMax[DType.float32, 8]().acc[5])

    var sum = ReduceSum[DType.float32, 8]()
    sum.acc = SIMD[DType.float32, 8](1)
    fold.last_tile(
        sum,
        SIMD[DType.float32, 8](2, 2, 1000, 1000, 1000, 1000, 1000, 1000),
        _positions[8](0),
        2,
    )
    assert_equal(fold.lanes(sum).acc[0], 12)


def test_chain_count() raises:
    assert_equal(walk.chain_count[ReduceSum[DType.float32, 1]](), 2)
    assert_equal(walk.chain_count[ReduceSum[DType.float32, 64]](), 4)
    assert_equal(walk.chain_count[ReduceSum[DType.float64, 64]](), 2)
    assert_equal(walk.chain_count[ReduceSum[DType.float64, 128]](), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
