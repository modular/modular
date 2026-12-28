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
"""Joins states across the participants of a row.

`SingleParticipant` is the row that one participant owns: only its own lanes
take part. A target's own joins live with that target, such as `gpu.join`.
"""

from . import fold
from .reduce_op import ReduceOp, Reducer


struct SingleParticipant(Reducer, TrivialRegisterPassable):
    """A `Reducer` for a row that one participant owns.

    A `bool` reduces through `uint8`, since not every target has a
    horizontal minimum or maximum of bits.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the reducer."""
        pass

    @inline(.always)
    def sum[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the sum of the lanes of `value`.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: The lanes.

        Returns:
            The sum.
        """
        comptime if dtype == DType.bool:
            return rebind[Scalar[dtype]](
                self.max(value.cast[DType.uint8]()).cast[DType.bool]()
            )
        else:
            return value.reduce_add()

    @inline(.always)
    def max[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the maximum of the lanes of `value`.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: The lanes.

        Returns:
            The maximum.
        """
        comptime if dtype == DType.bool:
            return rebind[Scalar[dtype]](
                self.max(value.cast[DType.uint8]()).cast[DType.bool]()
            )
        else:
            return value.reduce_max()

    @inline(.always)
    def min[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the minimum of the lanes of `value`.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: The lanes.

        Returns:
            The minimum.
        """
        comptime if dtype == DType.bool:
            return rebind[Scalar[dtype]](
                self.min(value.cast[DType.uint8]()).cast[DType.bool]()
            )
        else:
            return value.reduce_min()

    @inline(.always)
    def fold[S: ReduceOp](self, state: S) -> S.Lanes[1]:
        """Joins the lanes of `state` with `S.join`.

        Parameters:
            S: The monoid.

        Args:
            state: The state.

        Returns:
            The join of its lanes.
        """
        return fold.lanes(state)
