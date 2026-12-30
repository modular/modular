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
"""What a body sees: its `Row`, the `Tile`s it computes at, and the rows it
keeps in a `RowCache`.

```mojo
def rms_norm[T: Tier](row: Row[T]):
    def square[width: Int](tile: Tile[T, width]) -> SIMD[DType.float32, width]:
        var value = x[tile]
        return value * value

    var squares = row.reduce[ReduceSum[DType.float32]](square).acc
    var inverse_rms = rsqrt(squares / Float32(row.length) + epsilon)

    def normalize[width: Int](tile: Tile[T, width]) {var inverse_rms}:
        y[tile] = x[tile] * inverse_rms[tile] * gamma[tile]

    row.apply(normalize)
```

A per-row value, such as `inverse_rms`, is a plain `SIMD`. This module
extends `SIMD` to read one at a tile, so the extension applies in every file
that imports from `algorithm.mapreduce` with a `from` import.
"""

from .reduce_op import ReduceOp
from .tier import Tier, TileExpression, TileStatement


struct Tile[T: Tier, width: Int](ImplicitlyCopyable, RegisterPassable):
    """The positions `[column, column + width)` of the row, on tier `T`.

    Parameters:
        T: The tier.
        width: The number of positions.
    """

    var tier: Self.T
    """The tier the body runs on."""

    var column: Int
    """The tile's first position on the reduced axis."""

    @inline(.always)
    def __init__(out self, tier: Self.T, column: Int):
        """Returns the tile at `column`.

        Args:
            tier: The tier the body runs on.
            column: The tile's first position on the reduced axis.
        """
        self.tier = tier
        self.column = column


struct Row[T: Tier](ImplicitlyCopyable, RegisterPassable):
    """The row (or rows) one call of a body covers.

    Parameters:
        T: The tier.
    """

    var tier: Self.T
    """The tier the body runs on."""

    var length: Int
    """The number of positions on the reduced axis."""

    @inline(.always)
    def __init__(out self, tier: Self.T, length: Int):
        """Returns the row a tier calls a body on.

        Args:
            tier: The tier the body runs on.
            length: The number of positions on the reduced axis.
        """
        self.tier = tier
        self.length = length

    @inline(.always)
    def reduce[
        dtype: DType, E: TileExpression[Self.T, dtype], //, R: ReduceOp
    ](self, expression: E) -> R.Lanes[Self.T.rows_per_call] where (
        dtype == R.accumulation_dtype
    ):
        """Folds `expression` over the row with monoid `R`.

        Parameters:
            dtype: The element type of the values: the monoid's
                `accumulation_dtype`.
            E: The type of `expression`.
            R: The monoid.

        Args:
            expression: The value to fold at each tile.

        Returns:
            The row's state: read its fields, such as `.acc`.
        """
        return self.tier.reduce[R](self.length, expression)

    @inline(.always)
    def apply[S: TileStatement[Self.T], //](self, statement: S):
        """Runs `statement` at every tile of the row.

        Parameters:
            S: The type of `statement`.

        Args:
            statement: The statement; it writes outputs.
        """
        self.tier.apply(self.length, statement)

    @inline(.always)
    def cache[
        dtype: DType, E: TileExpression[Self.T, dtype], //
    ](self, expression: E) -> RowCache[Self.T, dtype]:
        """Computes `expression` over the row once and keeps the result.

        Parameters:
            dtype: The element type of the values.
            E: The type of `expression`.

        Args:
            expression: The value to keep at each tile.

        Returns:
            The kept row; read it at a tile: `x_row[tile]`.
        """
        return self.tier.cache(self.length, expression)


struct RowCache[T: Tier, dtype: DType](ImplicitlyCopyable, RegisterPassable):
    """A row a body computed once and reads at every tile after.

    It holds what the tier's `Cache` is: the kept values themselves, for a
    tier that keeps the row in registers, or where the tier put them.

    Parameters:
        T: The tier.
        dtype: The element type of the values.
    """

    var cache: Self.T.Cache[Self.dtype]
    """The kept values, or where the tier keeps them."""

    @inline(.always)
    def __init__(out self, cache: Self.T.Cache[Self.dtype]):
        """Returns the handle to a kept row.

        Args:
            cache: The kept values, or where the tier keeps them.
        """
        self.cache = cache

    @inline(.always)
    def __getitem__[
        width: Int, //
    ](self, tile: Tile[Self.T, width]) -> SIMD[Self.dtype, width]:
        """Returns the kept values at `tile`.

        Parameters:
            width: The tile's width.

        Args:
            tile: The tile.

        Returns:
            The kept values.
        """
        return tile.tier.cached[Self.dtype, width](self.cache, tile.column)


__extension SIMD:
    @inline(.always)
    def __getitem__[
        T: Tier, width: Int, //
    ](self, tile: Tile[T, width]) -> SIMD[Self.dtype, width]:
        """Returns a per-row value at each position of `tile`.

        Parameters:
            T: The tier.
            width: The tile's width.

        Args:
            tile: The tile.

        Returns:
            The value of each position's row.
        """
        comptime assert (
            Self.length == T.rows_per_call
        ), "a per-row value has one lane per row of the call"
        return tile.tier.broadcast[Self.dtype, width](
            rebind[SIMD[Self.dtype, T.rows_per_call]](self), tile.column
        )
