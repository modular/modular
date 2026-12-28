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
"""The monoid of a reduction.

A reduction is a monoid over a state of `width` lanes: an identity, a fold of
one tile into the state, and a `join` of two states. The building blocks do
every lane movement through reflection, so a monoid writes no fold code.

One optional function, `join_all`, gives the join of every lane on every
participant as sums, maxima and minima, which a `Reducer` may compute faster
than one `join` at a time.
"""


trait Reducer:
    """Reduces values over every lane and every participant of one row.

    The participants are the states that share the row; every participant
    gets the result.
    """

    def sum[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the sum of every lane of `value` on every participant.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This participant's lanes.

        Returns:
            The sum, on every participant.
        """
        ...

    def max[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the maximum of every lane of `value` on every participant.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This participant's lanes.

        Returns:
            The maximum, on every participant.
        """
        ...

    def min[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the minimum of every lane of `value` on every participant.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This participant's lanes.

        Returns:
            The minimum, on every participant.
        """
        ...

    def fold[S: ReduceOp](self, state: S) -> S.Lanes[1]:
        """Joins every lane of `state` on every participant with `S.join` only.

        This is the default of `ReduceOp.join_all`.

        Parameters:
            S: The monoid.

        Args:
            state: This participant's state.

        Returns:
            The joined state, on every participant.
        """
        ...


trait ReduceOp(TrivialRegisterPassable):
    """An associative, commutative monoid over a state of `width` lanes.

    Every field of the state is a `SIMD` of `width` lanes, and `Lanes[n]` is
    the same monoid at `n` lanes, with its fields in the same order. The
    building blocks rely on both to move lanes by reflection.
    """

    comptime accumulation_dtype: DType
    """The element type of the values `accumulate` folds."""

    comptime width: Int
    """The number of lanes of each field."""

    comptime Lanes[n: Int]: ReduceOp
    """This monoid with `n` lanes per field."""

    def __init__(out self):
        """Returns the identity."""
        ...

    def accumulate(
        mut self,
        values: SIMD[Self.accumulation_dtype, Self.width],
        indices: SIMD[DType.int64, Self.width],
    ):
        """Folds one tile into the state, lane by lane.

        Only whole tiles reach `accumulate`, into a state that started at the
        identity. A state is never accumulated after a `join`, so a monoid
        may rely on every lane having seen the same number of tiles.

        Args:
            values: The tile: lane `j` folds into lane `j` of the state.
            indices: The position of each value on the reduced axis; a monoid
                that ignores positions ignores them.
        """
        ...

    def join(mut self, other: Self):
        """Combines `other` into the state, lane by lane.

        Args:
            other: The state to combine.
        """
        ...

    @inline(.always)
    def join_all[R: Reducer](self, reducer: R) -> Self.Lanes[1]:
        """Returns the join of every lane of the state on every participant.

        Override it only to give algebra that `join` alone does not show:
        how the join of many states splits into sums, maxima and minima. The
        default folds with `join`.

        Parameters:
            R: The reducer.

        Args:
            reducer: The reducer for this row.

        Returns:
            The joined state, on every participant.
        """
        return reducer.fold(self)
