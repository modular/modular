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
"""The `mapreduce` monoids against the ones the rowwise library uses today.

Both fold the same tiles; each finishes its own way (`join_all` for the new
one, `reduce` then `join_parallel` for the old one). Floats agree to a
tolerance, since the two fold the lanes in different orders; integers,
booleans and positions agree exactly.
"""

from algorithm.cpu.rowwise import SerialReducer
from algorithm.mapreduce.join import SingleParticipant
from algorithm.mapreduce.monoids import (
    ArgMax,
    ArgMin,
    OnlineLogSumExp,
    ReduceMax,
    ReduceMin,
    ReduceProduct,
    ReduceSum,
    TopTokenLogit,
    Welford,
)
from algorithm.mapreduce.reduce_op import ReduceOp
from algorithm.reduce_op import ReduceOp as OldReduceOp
from builtin_kernels import monoids as old
from std.builtin.rebind import downcast
from std.testing import TestSuite, assert_almost_equal, assert_equal
from std.utils.coord import CoordLike
from std.math import iota
from std.utils.numerics import min_finite, neg_inf


def _values[dtype: DType](count: Int, seed: Int) -> List[Scalar[dtype]]:
    """Returns `count` small values with repeats (ties for arg reductions)."""
    var values = List[Scalar[dtype]]()
    var state = seed
    for _ in range(count):
        state = (state * 1103515245 + 12345) % 2147483648
        var v = (state >> 16) % 23
        comptime if dtype == DType.bool:
            values.append(rebind[Scalar[dtype]](Scalar[DType.bool](v % 5 == 0)))
        elif dtype.is_floating_point():
            values.append(Scalar[dtype](Float32(v - 11) * 0.25))
        else:
            values.append(Scalar[dtype](v - 11))
    return values^


def _compare[
    New: ReduceOp, Old: OldReduceOp, dtype: DType
](values: List[Scalar[dtype]]) raises:
    comptime width = New.width
    comptime assert width == Old.width, "compare equal widths"
    var new_state = New()
    var old_state = Old()
    for tile_index in range(len(values) // width):
        var tile = SIMD[dtype, width]()
        var indices = SIMD[DType.int64, width]()
        comptime for j in range(width):
            tile[j] = values[tile_index * width + j]
            indices[j] = Int64(tile_index * width + j)
        new_state.accumulate(
            rebind[SIMD[New.accumulation_dtype, New.width]](tile),
            rebind[SIMD[DType.int64, New.width]](indices),
        )
        old_state.accumulate(tile, indices)
    var got = new_state.join_all(SingleParticipant())
    var want = old_state.reduce()
    want.join_parallel(SerialReducer())

    comptime count = reflect[New.Lanes[1]].field_count()
    comptime assert count == reflect[Old.Single].field_count()
    comptime for i in range(count):
        comptime field_dtype = downcast[
            reflect[New.Lanes[1]].field_types()[i], CoordLike
        ].DTYPE
        var a = rebind[Scalar[field_dtype]](
            reflect[New.Lanes[1]].field_ref[i](got)
        )
        var b = rebind[Scalar[field_dtype]](
            reflect[Old.Single].field_ref[i](want)
        )
        comptime if field_dtype.is_floating_point():
            assert_almost_equal(
                a.cast[DType.float64](), b.cast[DType.float64](), rtol=1e-3
            )
        else:
            assert_equal(a, b)


def test_sum_and_product() raises:
    _compare[ReduceSum[DType.float32, 8], old.ReduceSum[DType.float32, 8]](
        _values[DType.float32](8 * 37, 1)
    )
    _compare[ReduceSum[DType.int32, 8], old.ReduceSum[DType.int32, 8]](
        _values[DType.int32](8 * 37, 2)
    )
    var near_one = List[Float32]()
    for v in _values[DType.float32](8 * 9, 3):
        near_one.append(1 + v * 0.01)
    _compare[
        ReduceProduct[DType.float32, 8], old.ReduceProduct[DType.float32, 8]
    ](near_one)


def test_max_and_min() raises:
    _compare[ReduceMax[DType.bfloat16, 8], old.ReduceMax[DType.bfloat16, 8]](
        _values[DType.bfloat16](8 * 37, 4)
    )
    _compare[ReduceMin[DType.int32, 8], old.ReduceMin[DType.int32, 8]](
        _values[DType.int32](8 * 37, 5)
    )
    _compare[ReduceMax[DType.bool, 16], old.ReduceMax[DType.bool, 16]](
        _values[DType.bool](16 * 11, 6)
    )
    _compare[ReduceMin[DType.bool, 16], old.ReduceMin[DType.bool, 16]](
        _values[DType.bool](16 * 11, 7)
    )


def test_arg_reductions_pick_the_lowest_position_on_ties() raises:
    _compare[
        ArgMax[DType.float32, DType.int64, 8],
        old.ArgMax[DType.float32, DType.int64, 8],
    ](_values[DType.float32](8 * 37, 8))
    _compare[
        ArgMin[DType.bfloat16, DType.int32, 8],
        old.ArgMin[DType.bfloat16, DType.int32, 8],
    ](_values[DType.bfloat16](8 * 37, 9))
    _compare[
        ArgMax[DType.int32, DType.int64, 4],
        old.ArgMax[DType.int32, DType.int64, 4],
    ](_values[DType.int32](4 * 50, 10))


def _check_log_sum_exp_edges() raises:
    """Rows the rowwise monoid gets wrong, checked directly: a row of -inf
    holds no value, and a row of the lowest finite value counts every one."""
    comptime State = OnlineLogSumExp[DType.float32, 8]
    var empty = State()
    var lowest = State()
    for column in range(0, 40, 8):
        var positions = iota[DType.int64, 8](Int64(column))
        empty.accumulate(
            SIMD[DType.float32, 8](neg_inf[DType.float32]()), positions
        )
        lowest.accumulate(
            SIMD[DType.float32, 8](min_finite[DType.float32]()), positions
        )
    var none = empty.join_all(SingleParticipant())
    assert_equal(none.m[0], neg_inf[DType.float32]())
    assert_equal(none.l[0], 0)
    var all = lowest.join_all(SingleParticipant())
    assert_equal(all.m[0], min_finite[DType.float32]())
    assert_equal(all.l[0], 40)


def test_log_sum_exp_and_welford() raises:
    _compare[
        OnlineLogSumExp[DType.float32, 8], old.OnlineLogSumExp[DType.float32, 8]
    ](_values[DType.float32](8 * 37, 11))
    # -inf values, and lane 0 that only ever sees -inf (an identity lane).
    var masked = _values[DType.float32](8 * 37, 14)
    for i in range(len(masked)):
        if i % 8 == 0 or i % 5 == 0:
            masked[i] = neg_inf[DType.float32]()
    _compare[
        OnlineLogSumExp[DType.float32, 8], old.OnlineLogSumExp[DType.float32, 8]
    ](masked)
    _check_log_sum_exp_edges()
    _compare[Welford[DType.float32, 8], old.Welford[DType.float32, 8]](
        _values[DType.float32](8 * 37, 12)
    )


def test_top_token_logit_ignores_minus_infinity() raises:
    var values = _values[DType.float32](8 * 21, 13)
    for i in range(0, len(values), 5):
        values[i] = neg_inf[DType.float32]()
    _compare[
        TopTokenLogit[DType.float32, 8], old.TopTokenLogit[DType.float32, 8]
    ](values)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
