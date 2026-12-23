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
"""The library's reductions, as `ReduceOp` monoids.

Each one is the math only: an identity, a fold of one full tile, and a
`join`. `accumulate` sees full tiles only; the lanes past the end of a row
are reset to the identity before a join. Five monoids override `join_all`
to say how the join of many states splits into sums, maxima and minima.
"""

from std.math import exp
from std.utils.numerics import (
    isfinite,
    max_finite,
    max_or_inf,
    min_finite,
    min_or_neg_inf,
    neg_inf,
)

from .reduce_op import ReduceOp, Reducer


struct ReduceSum[dtype: DType, W: Int = 1](ReduceOp):
    """The sum.

    Parameters:
        dtype: The accumulator type.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ReduceSum[Self.dtype, n]

    var acc: SIMD[Self.dtype, Self.W]
    """The running sum of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, 0."""
        self.acc = SIMD[Self.dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Adds a tile.

        Args:
            values: The tile.
            indices: Unused.
        """
        self.acc += values

    @inline(.always)
    def join(mut self, other: Self):
        """Adds another sum.

        Args:
            other: The sum to add.
        """
        self.acc += other.acc


struct ReduceProduct[dtype: DType, W: Int = 1](
    ReduceOp
) where dtype.is_numeric():
    """The product.

    Parameters:
        dtype: The accumulator type.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ReduceProduct[Self.dtype, n]

    var acc: SIMD[Self.dtype, Self.W]
    """The running product of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, 1."""
        self.acc = SIMD[Self.dtype, Self.W](1)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Multiplies in a tile.

        Args:
            values: The tile.
            indices: Unused.
        """
        self.acc *= values

    @inline(.always)
    def join(mut self, other: Self):
        """Multiplies in another product.

        Args:
            other: The product to multiply in.
        """
        self.acc *= other.acc


struct ReduceMax[dtype: DType, W: Int = 1](ReduceOp) where (
    dtype.is_numeric() or dtype == DType.bool
):
    """The maximum. For `bool`, a logical or.

    Parameters:
        dtype: The accumulator type.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ReduceMax[Self.dtype, n]

    var acc: SIMD[Self.dtype, Self.W]
    """The running maximum of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, the lowest finite value (`False`)."""
        self.acc = SIMD[Self.dtype, Self.W](min_finite[Self.dtype]())

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile.

        Args:
            values: The tile.
            indices: Unused.
        """
        self.acc = max(self.acc, values)

    @inline(.always)
    def join(mut self, other: Self):
        """Takes the larger of two maxima, lane by lane.

        Args:
            other: The maximum to compare with.
        """
        self.acc = max(self.acc, other.acc)

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the maximum of every lane on every participant.

        Parameters:
            R: The tier's reducer.

        Args:
            reducer: The tier's reducer for this row.

        Returns:
            The maximum.
        """
        var result = Self.Lanes[1]()
        result.acc = reducer.max(self.acc)
        return result


struct ReduceMin[dtype: DType, W: Int = 1](ReduceOp) where (
    dtype.is_numeric() or dtype == DType.bool
):
    """The minimum. For `bool`, a logical and.

    Parameters:
        dtype: The accumulator type.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ReduceMin[Self.dtype, n]

    var acc: SIMD[Self.dtype, Self.W]
    """The running minimum of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, the highest finite value (`True`)."""
        self.acc = SIMD[Self.dtype, Self.W](max_finite[Self.dtype]())

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile.

        Args:
            values: The tile.
            indices: Unused.
        """
        self.acc = min(self.acc, values)

    @inline(.always)
    def join(mut self, other: Self):
        """Takes the smaller of two minima, lane by lane.

        Args:
            other: The minimum to compare with.
        """
        self.acc = min(self.acc, other.acc)

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the minimum of every lane on every participant.

        Parameters:
            R: The tier's reducer.

        Args:
            reducer: The tier's reducer for this row.

        Returns:
            The minimum.
        """
        var result = Self.Lanes[1]()
        result.acc = reducer.min(self.acc)
        return result


struct ArgMax[dtype: DType, index_dtype: DType = .int64, W: Int = 1](
    ReduceOp
) where (dtype.is_numeric() and index_dtype.is_integral()):
    """The maximum and its position. On a tie, the lowest position wins.

    The identity is the lowest value of `dtype` (`-inf` where it has one)
    at position 0. A value replaces it only when strictly greater, so a row
    of identity values keeps position 0: the row's first position, the
    right answer.

    Parameters:
        dtype: The value type.
        index_dtype: The integer type of the positions.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ArgMax[Self.dtype, Self.index_dtype, n]

    var acc_values: SIMD[Self.dtype, Self.W]
    """The running maximum of each lane."""

    var acc_indices: SIMD[Self.index_dtype, Self.W]
    """The position of each lane's maximum."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity: the lowest value, at position 0."""
        self.acc_values = SIMD[Self.dtype, Self.W](min_or_neg_inf[Self.dtype]())
        self.acc_indices = SIMD[Self.index_dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile. Tiles come in increasing positions, so a strict
        comparison keeps the lowest position of a tie.

        Args:
            values: The tile.
            indices: The position of each value.
        """
        var tile = values
        var take = tile.gt(self.acc_values)
        self.acc_values = take.select(tile, self.acc_values)
        self.acc_indices = take.select(
            indices.cast[Self.index_dtype](), self.acc_indices
        )

    @inline(.always)
    def join(mut self, other: Self):
        """Keeps the larger value of each lane; on a tie, the lower position.

        Args:
            other: The state to combine.
        """
        var keep = self.acc_values.gt(other.acc_values) | (
            self.acc_values.eq(other.acc_values)
            & self.acc_indices.lt(other.acc_indices)
        )
        self.acc_values = keep.select(self.acc_values, other.acc_values)
        self.acc_indices = keep.select(self.acc_indices, other.acc_indices)

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the maximum, then the lowest position that holds it.

        Parameters:
            R: The tier's reducer.

        Args:
            reducer: The tier's reducer for this row.

        Returns:
            The maximum and its position.
        """
        var result = Self.Lanes[1]()
        result.acc_values = reducer.max(self.acc_values)
        result.acc_indices = reducer.min(
            self.acc_values.eq(
                SIMD[Self.dtype, Self.W](result.acc_values[0])
            ).select(
                self.acc_indices,
                SIMD[Self.index_dtype, Self.W](Scalar[Self.index_dtype].max),
            )
        )
        return result


struct ArgMin[dtype: DType, index_dtype: DType = .int64, W: Int = 1](
    ReduceOp
) where (dtype.is_numeric() and index_dtype.is_integral()):
    """The minimum and its position. On a tie, the lowest position wins.

    The identity is the highest value of `dtype` (`+inf` where it has one)
    at position 0; see `ArgMax`.

    Parameters:
        dtype: The value type.
        index_dtype: The integer type of the positions.
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = ArgMin[Self.dtype, Self.index_dtype, n]

    var acc_values: SIMD[Self.dtype, Self.W]
    """The running minimum of each lane."""

    var acc_indices: SIMD[Self.index_dtype, Self.W]
    """The position of each lane's minimum."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity: the highest value, at position 0."""
        self.acc_values = SIMD[Self.dtype, Self.W](max_or_inf[Self.dtype]())
        self.acc_indices = SIMD[Self.index_dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile; see `ArgMax.accumulate`.

        Args:
            values: The tile.
            indices: The position of each value.
        """
        var tile = values
        var take = tile.lt(self.acc_values)
        self.acc_values = take.select(tile, self.acc_values)
        self.acc_indices = take.select(
            indices.cast[Self.index_dtype](), self.acc_indices
        )

    @inline(.always)
    def join(mut self, other: Self):
        """Keeps the smaller value of each lane; on a tie, the lower position.

        Args:
            other: The state to combine.
        """
        var keep = self.acc_values.lt(other.acc_values) | (
            self.acc_values.eq(other.acc_values)
            & self.acc_indices.lt(other.acc_indices)
        )
        self.acc_values = keep.select(self.acc_values, other.acc_values)
        self.acc_indices = keep.select(self.acc_indices, other.acc_indices)

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the minimum, then the lowest position that holds it.

        Parameters:
            R: The tier's reducer.

        Args:
            reducer: The tier's reducer for this row.

        Returns:
            The minimum and its position.
        """
        var result = Self.Lanes[1]()
        result.acc_values = reducer.min(self.acc_values)
        result.acc_indices = reducer.min(
            self.acc_values.eq(
                SIMD[Self.dtype, Self.W](result.acc_values[0])
            ).select(
                self.acc_indices,
                SIMD[Self.index_dtype, Self.W](Scalar[Self.index_dtype].max),
            )
        )
        return result


struct OnlineLogSumExp[dtype: DType, W: Int = 1](
    ReduceOp
) where dtype.is_floating_point():
    """The log-sum-exp of a row, `m + log(l)`, the reduction half of softmax.

    `m` is the running maximum and `l` the sum of `exp(x - m)`
    (Milakov and Gimelshein, 2018). A body reads both after the walk. The
    identity's `m` is -inf, so every finite value counts, the lowest finite
    one too: a row of them has `l` equal to its length.

    Parameters:
        dtype: The accumulator type (floating point).
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = OnlineLogSumExp[Self.dtype, n]

    var m: SIMD[Self.dtype, Self.W]
    """The running maximum of each lane."""

    var l: SIMD[Self.dtype, Self.W]
    """The running sum of `exp(x - m)` of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, `(-inf, 0)`."""
        self.m = SIMD[Self.dtype, Self.W](min_or_neg_inf[Self.dtype]())
        self.l = SIMD[Self.dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile with one `exp` per lane.

        Of `self.m - new_m` and `value - new_m`, one is 0, so only the other
        one needs an `exp`.

        Args:
            values: The tile.
            indices: Unused.
        """
        comptime lowest = min_or_neg_inf[Self.dtype]()
        var tile = values
        var new_m = max(self.m, tile)
        # Where both sides are -inf, `min - new_m` is NaN: such a lane holds
        # no value yet, so its `exp` must add 0.
        var active = new_m.gt(SIMD[Self.dtype, Self.W](lowest))
        var loser = active.select(
            min(self.m, tile) - new_m, SIMD[Self.dtype, Self.W](lowest)
        )
        var e = exp(loser)
        self.l = self.m.ge(tile).select(
            self.l + e, self.l * e + SIMD[Self.dtype, Self.W](1)
        )
        self.m = new_m

    @inline(.always)
    def join(mut self, other: Self):
        """Combines two states with one `exp` per lane.

        Args:
            other: The state to combine.
        """
        comptime lowest = min_or_neg_inf[Self.dtype]()
        var new_m = max(self.m, other.m)
        var active = new_m.gt(SIMD[Self.dtype, Self.W](lowest))
        var loser = active.select(
            min(self.m, other.m) - new_m, SIMD[Self.dtype, Self.W](lowest)
        )
        var e = exp(loser)
        self.l = self.m.ge(other.m).select(
            self.l + other.l * e, self.l * e + other.l
        )
        self.m = new_m

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the largest maximum, then every sum rescaled to it.

        Each participant first folds its own lanes, so the lanes' `exp`s
        run before the participants wait on each other.

        Parameters:
            R: The tier's reducer.

        Args:
            reducer: The tier's reducer for this row.

        Returns:
            The joined `(m, l)`.
        """
        comptime lowest = min_or_neg_inf[Self.dtype]()
        var m = self.m.reduce_max()
        # A lane or participant still at -inf holds no value: it adds 0,
        # not 0 * exp(-inf - -inf).
        var l = (
            self.m.gt(SIMD[Self.dtype, Self.W](lowest))
            .select(
                self.l * exp(self.m - SIMD[Self.dtype, Self.W](m)),
                SIMD[Self.dtype, Self.W](0),
            )
            .reduce_add()
        )
        var result = Self.Lanes[1]()
        result.m = reducer.max(m)
        result.l = reducer.sum(
            m.gt(lowest).select(l * exp(m - result.m[0]), Scalar[Self.dtype](0))
        )
        return result


struct Welford[dtype: DType, W: Int = 1](
    ReduceOp
) where dtype.is_floating_point():
    """The count, mean and sum of squared deviations (`M2`) of a row.

    The variance is `M2 / count`. Two states combine by Chan's formula:

    ```
    n  = na + nb        delta = mean_b - mean_a
    mean = mean_a + delta * nb / n
    M2   = M2_a + M2_b + delta^2 * na * nb / n
    ```

    Parameters:
        dtype: The accumulator type (floating point).
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = Welford[Self.dtype, n]

    var count: SIMD[Self.dtype, Self.W]
    """The number of values in each lane."""

    var mean: SIMD[Self.dtype, Self.W]
    """The running mean of each lane."""

    var M2: SIMD[Self.dtype, Self.W]
    """The running sum of squared deviations from the mean of each lane."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, `(0, 0, 0)`."""
        self.count = SIMD[Self.dtype, Self.W](0)
        self.mean = SIMD[Self.dtype, Self.W](0)
        self.M2 = SIMD[Self.dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in one value per lane.

        Every lane holds the same count (a tier never accumulates after a
        join; see `ReduceOp.accumulate`), so `1 / count` is one scalar
        reciprocal, not a divide per lane.

        Args:
            values: The tile.
            indices: Unused.
        """
        var count = self.count + 1
        var delta = values - self.mean
        var inverse = SIMD[Self.dtype, Self.W](Scalar[Self.dtype](1) / count[0])
        self.mean = self.mean + delta * inverse
        self.M2 = self.M2 + delta * delta * self.count * inverse
        self.count = count

    @inline(.always)
    def join(mut self, other: Self):
        """Combines two states by Chan's formula, lane by lane.

        Args:
            other: The state to combine.
        """
        var count = self.count + other.count
        var delta = other.mean - self.mean
        var ratio = other.count / max(count, SIMD[Self.dtype, Self.W](1))
        self.M2 = self.M2 + other.M2 + delta * delta * self.count * ratio
        self.mean = self.mean + delta * ratio
        self.count = count


struct TopTokenLogit[dtype: DType, W: Int = 1](
    ReduceOp
) where dtype.is_floating_point():
    """The statistics of a row's excluded mass, the reduction half of the
    head-free draft score.

    `excluded_mass = sum over j != top of exp(l_j - l_max) + (ties - 1)`.
    `m` is the running maximum, `b` the sum of `exp(x - m)` over the values
    strictly below `m`, and `t` the number of values equal to `m`. `-inf`
    values add nothing. The body emits `-log(b + t - 1)`.

    Parameters:
        dtype: The accumulator type (floating point).
        W: The number of lanes.
    """

    comptime accumulation_dtype = Self.dtype
    comptime width = Self.W
    comptime Lanes[n: Int] = TopTokenLogit[Self.dtype, n]

    var m: SIMD[Self.dtype, Self.W]
    """The running maximum of each lane."""

    var b: SIMD[Self.dtype, Self.W]
    """The sum of `exp(x - m)` over the values below `m`, per lane."""

    var t: SIMD[Self.dtype, Self.W]
    """The number of values equal to `m`, per lane; exact below 2**24."""

    @inline(.always)
    def __init__(out self):
        """Returns the identity, `(-inf, 0, 0)`."""
        self.m = SIMD[Self.dtype, Self.W](neg_inf[Self.dtype]())
        self.b = SIMD[Self.dtype, Self.W](0)
        self.t = SIMD[Self.dtype, Self.W](0)

    @inline(.always)
    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds in a tile.

        Args:
            values: The tile.
            indices: Unused.
        """
        comptime empty = neg_inf[Self.dtype]()
        comptime zero = SIMD[Self.dtype, Self.W](0)
        comptime one = SIMD[Self.dtype, Self.W](1)
        var real = isfinite(values)
        var v_real = real.select(values, SIMD[Self.dtype, Self.W](empty))
        var new_m = max(self.m, v_real)
        var raised = v_real.gt(self.m)
        var tied = v_real.eq(self.m) & real
        var below = v_real.lt(self.m) & real
        # An empty lane needs a finite scale before the subtraction.
        var safe_new_m = new_m.gt(SIMD[Self.dtype, Self.W](empty)).select(
            new_m, zero
        )
        var safe_m = below.select(self.m, zero)
        var b_raised = (self.b + self.t) * exp(self.m - safe_new_m)
        # A masked lane must add zero, not a clamped subnormal exp.
        var b_below = below.select(
            exp(below.select(v_real, zero) - safe_m), zero
        )
        self.b = raised.select(b_raised, self.b + b_below)
        self.t = raised.select(one, self.t + tied.select(one, zero))
        self.m = new_m

    @inline(.always)
    def join(mut self, other: Self):
        """Combines two states, lane by lane.

        Args:
            other: The state to combine.
        """
        comptime empty = neg_inf[Self.dtype]()
        comptime zero = SIMD[Self.dtype, Self.W](0)
        var new_m = max(self.m, other.m)
        var self_is_max = self.m.ge(other.m)
        var tied = self.m.eq(other.m) & self.m.gt(
            SIMD[Self.dtype, Self.W](empty)
        )
        var b_lo = self_is_max.select(other.b, self.b)
        var t_lo = self_is_max.select(other.t, self.t)
        var b_hi = self_is_max.select(self.b, other.b)
        var t_hi = self_is_max.select(self.t, other.t)
        var safe_max = new_m.gt(SIMD[Self.dtype, Self.W](empty)).select(
            new_m, zero
        )
        var rescale = exp(min(self.m, other.m) - safe_max)
        self.b = tied.select(b_hi + b_lo, b_hi + (b_lo + t_lo) * rescale)
        self.t = tied.select(t_hi + t_lo, t_hi)
        self.m = new_m
