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
"""Bodies written against `Row`, `Tile` and the handles, run by a small
serial tier on the host and checked against plain loops.

`HostTier` is a test tier: one row per call, tiles of 4 positions, operands
in host buffers (a row stride of 0 broadcasts a row, as `gamma` needs), and
kept rows in a scratch buffer.
"""

from algorithm.mapreduce import fold, walk
from algorithm.mapreduce.join import SingleParticipant
from algorithm.mapreduce.monoids import (
    ArgMax,
    OnlineLogSumExp,
    ReduceMax,
    ReduceSum,
)
from algorithm.mapreduce.operands import HarnessInput, Input, Output
from algorithm.mapreduce.reduce_op import ReduceOp
from algorithm.mapreduce.row import Row, RowCache, Tile
from algorithm.mapreduce.tier import Tier, TileExpression, TileStatement
from std.math import exp, iota, log, rsqrt
from std.memory import Layout, alloc, dealloc
from std.testing import TestSuite, assert_almost_equal, assert_equal

comptime Buffer = MutPointer[Float32, MutUnsafeUntrackedOrigin]

comptime ROWS = 3
comptime CAPACITY = 32
"""Positions a buffer holds per row: the longest row plus a padded tile."""


struct HostTier(Tier):
    comptime rows_per_call = 1
    comptime lanes = 4
    comptime Cache[dtype: DType] = Int

    var row: Int
    var inputs: Buffer
    var input_strides: SIMD[DType.int, 4]
    var harness: Buffer
    var outputs: Buffer
    var scratch: Buffer
    var next_slot: MutPointer[Int, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        row: Int,
        inputs: Buffer,
        input_strides: SIMD[DType.int, 4],
        harness: Buffer,
        outputs: Buffer,
        scratch: Buffer,
        next_slot: MutPointer[Int, MutUnsafeUntrackedOrigin],
    ):
        self.row = row
        self.inputs = inputs
        self.input_strides = input_strides
        self.harness = harness
        self.outputs = outputs
        self.scratch = scratch
        self.next_slot = next_slot

    def _input(self, index: Int) -> Buffer:
        return self.inputs.unsafe_offset(
            index * ROWS * CAPACITY + self.row * Int(self.input_strides[index])
        )

    def _output(self, index: Int) -> Buffer:
        return self.outputs.unsafe_offset((index * ROWS + self.row) * CAPACITY)

    def load[
        index: Int, dtype: DType, width: Int
    ](self, column: Int) -> SIMD[dtype, width]:
        return (
            self._input(index)
            .unsafe_offset(column)
            .unsafe_load[width=width]()
            .cast[dtype]()
        )

    def load_row[
        index: Int, dtype: DType
    ](self) -> SIMD[dtype, Self.rows_per_call]:
        return rebind[SIMD[dtype, Self.rows_per_call]](
            self._input(index).unsafe_load().cast[dtype]()
        )

    def load_harness[
        index: Int, dtype: DType, width: Int
    ](self, column: Int) -> SIMD[dtype, width]:
        return (
            self.harness.unsafe_offset(self.row * CAPACITY + column)
            .unsafe_load[width=width]()
            .cast[dtype]()
        )

    def store[
        index: Int, dtype: DType, width: Int
    ](self, column: Int, value: SIMD[dtype, width]):
        self._output(index).unsafe_offset(column).unsafe_store(
            value.cast[DType.float32]()
        )

    def store_row[
        index: Int, dtype: DType
    ](self, value: SIMD[dtype, Self.rows_per_call]):
        self._output(index).unsafe_store(value.cast[DType.float32]())

    def broadcast[
        dtype: DType, width: Int
    ](self, value: SIMD[dtype, Self.rows_per_call], column: Int) -> SIMD[
        dtype, width
    ]:
        return SIMD[dtype, width](value[0])

    def reduce[
        dtype: DType, E: TileExpression[Self, dtype], //, R: ReduceOp
    ](self, length: Int, expression: E) -> R.Lanes[Self.rows_per_call]:
        comptime State = R.Lanes[Self.lanes]
        var state = State()

        def full(mut s: State, column: Int) {var expression, var self}:
            s.accumulate(
                rebind[SIMD[State.accumulation_dtype, State.width]](
                    expression[Self.lanes](Tile[Self, Self.lanes](self, column))
                ),
                rebind[SIMD[DType.int64, State.width]](
                    iota[DType.int64, Self.lanes](Int64(column))
                ),
            )

        def last(
            mut s: State, column: Int, count: Int
        ) {var expression, var self}:
            fold.last_tile(
                s,
                rebind[SIMD[State.accumulation_dtype, State.width]](
                    expression[Self.lanes](Tile[Self, Self.lanes](self, column))
                ),
                rebind[SIMD[DType.int64, State.width]](
                    iota[DType.int64, Self.lanes](Int64(column))
                ),
                count,
            )

        walk.tiles[Self.lanes](length, state, full, last)
        return rebind[R.Lanes[Self.rows_per_call]](
            state.join_all(SingleParticipant())
        )

    def apply[S: TileStatement[Self], //](self, length: Int, statement: S):
        def full(column: Int) {var statement, var self}:
            statement[Self.lanes](Tile[Self, Self.lanes](self, column))

        def last(column: Int, count: Int) {var statement, var self}:
            for position in range(column, column + count):
                statement[1](Tile[Self, 1](self, position))

        walk.tiles[Self.lanes](length, full, last)

    def cache[
        dtype: DType, E: TileExpression[Self, dtype], //
    ](self, length: Int, expression: E) -> RowCache[Self, dtype]:
        var slot = self.next_slot.unsafe_load()
        self.next_slot.unsafe_store(slot + 1)
        var kept = self.scratch.unsafe_offset(slot * CAPACITY)

        def full(column: Int) {var expression, var self, var kept}:
            kept.unsafe_offset(column).unsafe_store(
                expression[Self.lanes](
                    Tile[Self, Self.lanes](self, column)
                ).cast[DType.float32]()
            )

        def last(column: Int, count: Int) {var expression, var self, var kept}:
            for position in range(column, column + count):
                kept.unsafe_offset(position).unsafe_store(
                    expression[1](Tile[Self, 1](self, position)).cast[
                        DType.float32
                    ]()
                )

        walk.tiles[Self.lanes](length, full, last)
        return RowCache[Self, dtype](slot)

    def cached[
        dtype: DType, width: Int
    ](self, slot: Self.Cache[dtype], column: Int) -> SIMD[dtype, width]:
        return (
            self.scratch.unsafe_offset(slot * CAPACITY + column)
            .unsafe_load[width=width]()
            .cast[dtype]()
        )


comptime x = Input[0, DType.float32]()
comptime gamma = Input[1, DType.float32]()
comptime residual = Input[2, DType.float32]()
comptime peers = HarnessInput[0, DType.float32]()
comptime y = Output[0, DType.float32]()
comptime second = Output[1, DType.float32]()
comptime indices = Output[0, DType.int64]()
comptime epsilon = Float32(1e-6)


def row_sum[T: Tier](row: Row[T]):
    def value[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile]

    y[row] = row.reduce[ReduceSum[DType.float32]](value).acc


def softmax[T: Tier](row: Row[T]):
    def value[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile]

    var x_row = row.cache(value)

    def cached[
        width: Int
    ](tile: Tile[T, width]) {var x_row} -> SIMD[DType.float32, width]:
        return x_row[tile]

    var largest = row.reduce[ReduceMax[DType.float32]](cached).acc

    def exponential[
        width: Int
    ](tile: Tile[T, width]) {var x_row, var largest} -> SIMD[
        DType.float32, width
    ]:
        return exp(x_row[tile] - largest[tile])

    var inverse_total = (
        1 / row.reduce[ReduceSum[DType.float32]](exponential).acc
    )

    def normalize[
        width: Int
    ](tile: Tile[T, width]) {var x_row, var largest, var inverse_total}:
        y[tile] = exp(x_row[tile] - largest[tile]) * inverse_total[tile]

    row.apply(normalize)


def row_argmax[T: Tier](row: Row[T]):
    def value[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile]

    indices[row] = row.reduce[ArgMax[DType.float32]](value).acc_indices


def logsumexp[T: Tier](row: Row[T]):
    def value[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile]

    var state = row.reduce[OnlineLogSumExp[DType.float32]](value)
    y[row] = state.m + log(state.l)


def rms_norm[T: Tier](row: Row[T]):
    def square[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        var value = x[tile]
        return value * value

    var squares = row.reduce[ReduceSum[DType.float32]](square).acc
    var inverse_rms = rsqrt(squares / Float32(row.length) + epsilon)

    def normalize[width: Int](tile: Tile[T, width]) {var inverse_rms}:
        y[tile] = x[tile] * inverse_rms[tile] * gamma[tile]

    row.apply(normalize)


def residual_rms_norm[T: Tier](row: Row[T]):
    def add[width: Int](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile] + residual[tile]

    var summed = row.cache(add)

    def square[
        width: Int
    ](tile: Tile[T, width]) {var summed} -> SIMD[DType.float32, width]:
        var value = summed[tile]
        return value * value

    var squares = row.reduce[ReduceSum[DType.float32]](square).acc
    var inverse_rms = rsqrt(squares / Float32(row.length) + epsilon)

    def write[width: Int](tile: Tile[T, width]) {var summed, var inverse_rms}:
        second[tile] = summed[tile]
        y[tile] = summed[tile] * inverse_rms[tile] * gamma[tile]

    row.apply(write)


def peer_sum[T: Tier](row: Row[T]):
    def value[
        width: Int
    ](tile: Tile[T, width]) {} -> SIMD[DType.float32, width]:
        return x[tile] + peers[tile]

    y[row] = row.reduce[ReduceSum[DType.float32]](value).acc


comptime row_scale = Input[2, DType.float32]()


def scale_rows[T: Tier](row: Row[T]):
    # Input 2's first position of each row is that row's scale.
    var scale = row_scale[row]

    def write[width: Int](tile: Tile[T, width]) {var scale}:
        y[tile] = x[tile] * scale[tile]

    row.apply(write)


def _value(operand: Int, row: Int, position: Int) -> Float32:
    return Float32((operand * 7 + row * 5 + position * 3) % 11) * 0.25 - 1


struct Run:
    """The buffers of one run: inputs, the harness's input, outputs and the
    tier's scratch, all host memory."""

    var inputs: List[Float32]
    var harness: List[Float32]
    var outputs: List[Float32]
    var scratch: List[Float32]
    var next_slot: List[Int]

    def __init__(out self):
        self.inputs = List[Float32](length=3 * ROWS * CAPACITY, fill=0)
        self.harness = List[Float32](length=ROWS * CAPACITY, fill=0)
        self.outputs = List[Float32](length=2 * ROWS * CAPACITY, fill=0)
        self.scratch = List[Float32](length=4 * CAPACITY, fill=0)
        self.next_slot = List[Int](length=1, fill=0)
        for operand in range(3):
            for row in range(ROWS):
                for position in range(CAPACITY):
                    self.inputs[
                        (operand * ROWS + row) * CAPACITY + position
                    ] = _value(operand, row, position)
        for row in range(ROWS):
            for position in range(CAPACITY):
                self.harness[row * CAPACITY + position] = _value(
                    3, row, position
                )

    def tier(mut self, row: Int) -> HostTier:
        self.next_slot[0] = 0
        # gamma (input 1) is one row for every row: its stride is 0.
        return HostTier(
            row,
            self.inputs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            SIMD[DType.int, 4](CAPACITY, 0, CAPACITY, 0),
            self.harness.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            self.outputs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            self.scratch.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            self.next_slot.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
        )

    def output(self, index: Int, row: Int, position: Int) -> Float32:
        return self.outputs[(index * ROWS + row) * CAPACITY + position]

    def gamma(self, position: Int) -> Float32:
        return _value(1, 0, position)


def test_row_values() raises:
    for length in [10, 16]:
        var run = Run()
        for row in range(ROWS):
            row_sum(Row(run.tier(row), length))
            var total = Float32(0)
            var best = Float32(-100)
            var best_position = 0
            var with_peers = Float32(0)
            for position in range(length):
                var v = _value(0, row, position)
                total += v
                with_peers += v + _value(3, row, position)
                if v > best:
                    best = v
                    best_position = position
            assert_almost_equal(run.output(0, row, 0), total, rtol=1e-5)

            row_argmax(Row(run.tier(row), length))
            assert_equal(run.output(0, row, 0), Float32(best_position))

            peer_sum(Row(run.tier(row), length))
            assert_almost_equal(run.output(0, row, 0), with_peers, rtol=1e-5)

            logsumexp(Row(run.tier(row), length))
            var shifted = Float32(0)
            for position in range(length):
                shifted += exp(_value(0, row, position) - best)
            assert_almost_equal(
                run.output(0, row, 0), best + log(shifted), rtol=1e-5
            )


def test_row_writes() raises:
    for length in [10, 16]:
        var run = Run()
        for row in range(ROWS):
            var best = Float32(-100)
            var squares = Float32(0)
            var summed_squares = Float32(0)
            for position in range(length):
                var v = _value(0, row, position)
                best = max(best, v)
                squares += v * v
                var s = v + _value(2, row, position)
                summed_squares += s * s
            var total = Float32(0)
            for position in range(length):
                total += exp(_value(0, row, position) - best)

            softmax(Row(run.tier(row), length))
            for position in range(length):
                assert_almost_equal(
                    run.output(0, row, position),
                    exp(_value(0, row, position) - best) / total,
                    rtol=1e-5,
                )

            rms_norm(Row(run.tier(row), length))
            var inverse_rms = rsqrt(squares / Float32(length) + epsilon)
            for position in range(length):
                assert_almost_equal(
                    run.output(0, row, position),
                    _value(0, row, position)
                    * inverse_rms
                    * run.gamma(position),
                    rtol=1e-5,
                )

            scale_rows(Row(run.tier(row), length))
            for position in range(length):
                assert_almost_equal(
                    run.output(0, row, position),
                    _value(0, row, position) * _value(2, row, 0),
                    rtol=1e-6,
                )

            residual_rms_norm(Row(run.tier(row), length))
            var summed_inverse = rsqrt(
                summed_squares / Float32(length) + epsilon
            )
            for position in range(length):
                var s = _value(0, row, position) + _value(2, row, position)
                assert_almost_equal(run.output(1, row, position), s, rtol=1e-6)
                assert_almost_equal(
                    run.output(0, row, position),
                    s * summed_inverse * run.gamma(position),
                    rtol=1e-5,
                )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
