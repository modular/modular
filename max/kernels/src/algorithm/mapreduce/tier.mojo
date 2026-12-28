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
"""The `Tier` trait: one way to walk the rows of a call on one target.

A body says what to compute for a row; its tier decides how: which lanes or
threads hold the row, how a tile is loaded and stored, and where a cached row
lives. The body reaches its tier only through `Row`, `Tile` and the handles.
"""

from .reduce_op import ReduceOp
from .row import RowCache, Tile

comptime TileExpression[T: Tier, dtype: DType] = ImplicitlyCopyable & (
    def[width: Int](Tile[T, width]) -> SIMD[dtype, width]
)
"""A body's value at a tile: `def value[width: Int](tile: Tile[T, width])`."""

comptime TileStatement[T: Tier] = ImplicitlyCopyable & (
    def[width: Int](Tile[T, width]) -> None
)
"""A body's statement at a tile: it writes outputs, returns nothing."""


trait Tier(Deinitable, ImplicitlyCopyable, RegisterPassable):
    """One way to walk the rows of a call on one target.

    A per-row value is a `SIMD` of `rows_per_call` lanes: one lane per row
    the call holds. Most tiers hold one row per call; a rows-across-lanes
    tier holds one row per lane.
    """

    comptime rows_per_call: Int
    """The rows one call of the body covers."""

    comptime Cache[
        dtype: DType
    ]: Deinitable & ImplicitlyCopyable & RegisterPassable
    """What a `RowCache` holds: the kept values themselves (in registers), or
    where the tier keeps them (a slot in shared or local memory)."""

    def load[
        index: Int, dtype: DType, width: Int
    ](self, column: Int) -> SIMD[dtype, width]:
        """Returns input `index` at the tile that starts at `column`.

        Parameters:
            index: The input's position in the call's inputs.
            dtype: The element type the body reads.
            width: The tile's width.

        Args:
            column: The tile's first position on the reduced axis.

        Returns:
            The tile's values.
        """
        ...

    def load_row[
        index: Int, dtype: DType
    ](self) -> SIMD[dtype, Self.rows_per_call]:
        """Returns input `index`'s one value per row of the call.

        Parameters:
            index: The input's position in the call's inputs.
            dtype: The element type the body reads.

        Returns:
            One value per row.
        """
        ...

    def load_harness[
        index: Int, dtype: DType, width: Int
    ](self, column: Int) -> SIMD[dtype, width]:
        """Returns the harness's input `index` at the tile that starts at
        `column`.

        Parameters:
            index: The input's position in the harness's inputs.
            dtype: The element type the body reads.
            width: The tile's width.

        Args:
            column: The tile's first position on the reduced axis.

        Returns:
            The tile's values.
        """
        ...

    def store[
        index: Int, dtype: DType, width: Int
    ](self, column: Int, value: SIMD[dtype, width]):
        """Writes output `index` at the tile that starts at `column`.

        Parameters:
            index: The output's position in the call's outputs.
            dtype: The element type of the values.
            width: The tile's width.

        Args:
            column: The tile's first position on the reduced axis.
            value: The tile's values.
        """
        ...

    def store_row[
        index: Int, dtype: DType
    ](self, value: SIMD[dtype, Self.rows_per_call]):
        """Writes output `index`'s value of each row of the call.

        Parameters:
            index: The output's position in the call's outputs.
            dtype: The element type of the values.

        Args:
            value: One value per row of the call.
        """
        ...

    def broadcast[
        dtype: DType, width: Int
    ](self, value: SIMD[dtype, Self.rows_per_call], column: Int) -> SIMD[
        dtype, width
    ]:
        """Returns a per-row value at each position of a tile.

        Parameters:
            dtype: The element type.
            width: The tile's width.

        Args:
            value: One value per row of the call.
            column: The tile's first position on the reduced axis.

        Returns:
            The value of each position's row.
        """
        ...

    def reduce[
        dtype: DType, E: TileExpression[Self, dtype], //, R: ReduceOp
    ](self, length: Int, expression: E) -> R.Lanes[Self.rows_per_call]:
        """Folds `expression` over the row's tiles with monoid `R`.

        Parameters:
            dtype: The element type of the values.
            E: The type of `expression`.
            R: The monoid.

        Args:
            length: The row's length.
            expression: The value to fold at each tile.

        Returns:
            The row's state, joined over every participant.
        """
        ...

    def apply[S: TileStatement[Self], //](self, length: Int, statement: S):
        """Runs `statement` at every tile of the row.

        Parameters:
            S: The type of `statement`.

        Args:
            length: The row's length.
            statement: The statement to run.
        """
        ...

    def cache[
        dtype: DType, E: TileExpression[Self, dtype], //
    ](self, length: Int, expression: E) -> RowCache[Self, dtype]:
        """Computes `expression` over the row once and keeps the result.

        Parameters:
            dtype: The element type of the values.
            E: The type of `expression`.

        Args:
            length: The row's length.
            expression: The value to keep at each tile.

        Returns:
            A handle the body reads the kept row through.
        """
        ...

    def cached[
        dtype: DType, width: Int
    ](self, cache: Self.Cache[dtype], column: Int) -> SIMD[dtype, width]:
        """Returns a kept row's values at the tile that starts at `column`.

        Parameters:
            dtype: The element type of the values.
            width: The tile's width.

        Args:
            cache: What `cache` returned for the kept row.
            column: The tile's first position on the reduced axis.

        Returns:
            The tile's kept values.
        """
        ...
