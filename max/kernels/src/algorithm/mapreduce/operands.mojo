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
"""The handles a body reads and writes its operands through.

A handle names an operand by its position in the call:

```mojo
comptime x = Input[0, DType.float32]()     # x[tile], x[row]
comptime y = Output[0, DType.float32]()    # y[tile] = ..., y[row] = ...
comptime peers = HarnessInput[0, DType.float32]()   # what a harness adds
```

The tier behind the tile or row does the access, so the same body reads a
tensor, a local copy of it, or a peer's buffer.
"""

from .row import Row, Tile
from .tier import Tier


struct Input[index: Int, dtype: DType](ImplicitlyCopyable, RegisterPassable):
    """Input `index` of the call, read as `dtype`.

    Parameters:
        index: The input's position in the call's inputs.
        dtype: The element type the body reads.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the handle."""
        pass

    @inline(.always)
    def __getitem__[
        T: Tier, width: Int, //
    ](self, tile: Tile[T, width]) -> SIMD[Self.dtype, width]:
        """Returns the input at `tile`.

        Parameters:
            T: The tier.
            width: The tile's width.

        Args:
            tile: The tile.

        Returns:
            The tile's values.
        """
        return tile.tier.load[Self.index, Self.dtype, width](tile.column)

    @inline(.always)
    def __getitem__[
        T: Tier, //
    ](self, row: Row[T]) -> SIMD[Self.dtype, T.rows_per_call]:
        """Returns the input's one value per row: its value at position 0
        of the reduced axis, for an input whose reduced axis has length 1.

        Parameters:
            T: The tier.

        Args:
            row: The row.

        Returns:
            One value per row of the call.
        """
        return row.tier.load_row[Self.index, Self.dtype]()


struct HarnessInput[index: Int, dtype: DType](
    ImplicitlyCopyable, RegisterPassable
):
    """Input `index` that the harness supplies on top of the call's own,
    such as the sum of the peers' rows in an allreduce.

    Parameters:
        index: The input's position in the harness's inputs.
        dtype: The element type the body reads.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the handle."""
        pass

    @inline(.always)
    def __getitem__[
        T: Tier, width: Int, //
    ](self, tile: Tile[T, width]) -> SIMD[Self.dtype, width]:
        """Returns the harness's input at `tile`.

        Parameters:
            T: The tier.
            width: The tile's width.

        Args:
            tile: The tile.

        Returns:
            The tile's values.
        """
        return tile.tier.load_harness[Self.index, Self.dtype, width](
            tile.column
        )


struct Output[index: Int, dtype: DType](ImplicitlyCopyable, RegisterPassable):
    """Output `index` of the call, written as `dtype`. A body writes it,
    never reads it.

    It names its type like an `Input` does: `y[tile] = value` type-checks
    `value` against the type of `y[tile]`.

    Parameters:
        index: The output's position in the call's outputs.
        dtype: The element type the body writes.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the handle."""
        pass

    @inline(.always)
    def __getitem__[
        T: Tier, width: Int, //
    ](self, tile: Tile[T, width]) -> SIMD[Self.dtype, width]:
        """Fails to compile if called: an output is written, never read. It
        exists so that `y[tile] = value` type-checks.
        """
        comptime assert False, "a body writes an Output, never reads it"

    @inline(.always)
    def __setitem__[
        T: Tier, width: Int, //
    ](self, tile: Tile[T, width], value: SIMD[Self.dtype, width]):
        """Writes the output at `tile`.

        Parameters:
            T: The tier.
            width: The tile's width.

        Args:
            tile: The tile.
            value: The tile's values.
        """
        tile.tier.store[Self.index, Self.dtype, width](tile.column, value)

    @inline(.always)
    def __getitem__[
        T: Tier, //
    ](self, row: Row[T]) -> SIMD[Self.dtype, T.rows_per_call]:
        """Fails to compile if called: an output is written, never read. It
        exists so that `y[row] = value` type-checks.
        """
        comptime assert False, "a body writes an Output, never reads it"

    @inline(.always)
    def __setitem__[
        T: Tier, //
    ](self, row: Row[T], value: SIMD[Self.dtype, T.rows_per_call]):
        """Writes the output's value of each row of the call.

        Parameters:
            T: The tier.

        Args:
            row: The row.
            value: One value per row of the call.
        """
        row.tier.store_row[Self.index, Self.dtype](value)
