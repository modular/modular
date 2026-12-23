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
are reset to the identity before a join. The maxima and minima override `join_all`
to say how the join of many states splits into maxima and minima.
"""

from std.utils.numerics import (
    max_finite,
    max_or_inf,
    min_finite,
    min_or_neg_inf,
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
