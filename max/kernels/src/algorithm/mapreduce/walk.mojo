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
"""Walks the positions of a row, one tile of `width` positions at a time.

`tiles` visits the full tiles in order, then the last, partial tile once.
`chains` folds the full tiles into `count` independent states, so a fold
does not wait for the one before it:

```
count = 2:  state  <- tiles 0, 2, 4, ...   the tiles left over and the
            chain1 <- tiles 1, 3, 5, ...   last tile go to `state`,
                                           then state.join(chain1)
```

A tile function takes the walk's state as a `mut` argument: a value closure
cannot mutate what it captures.
"""

from std.sys import size_of
from std.sys.info import simd_byte_width

from .reduce_op import ReduceOp


@inline(.always)
def tiles[
    State: AnyType,
    //,
    width: Int,
](
    length: Int,
    mut state: State,
    full_tile: Some[ImplicitlyCopyable & (def(mut State, Int) -> None)],
    last_tile: Some[ImplicitlyCopyable & (def(mut State, Int, Int) -> None)],
):
    """Calls `full_tile(state, column)` for each full tile, in order, then
    `last_tile(state, column, count)` for the partial tile, if any.

    Parameters:
        State: The type of the walk's state.
        width: The number of positions in a tile.

    Args:
        length: The number of positions in the row.
        state: The walk's state, passed to every call.
        full_tile: Called with the first position of each full tile.
        last_tile: Called with the first position of the partial tile and
            its number of positions, in `[1, width)`.
    """
    var end = length - length % width
    for column in range(0, end, width):
        full_tile(state, column)
    if end < length:
        last_tile(state, end, length - end)


@inline(.always)
def tiles[
    width: Int
](
    length: Int,
    full_tile: Some[ImplicitlyCopyable & (def(Int) -> None)],
    last_tile: Some[ImplicitlyCopyable & (def(Int, Int) -> None)],
):
    """Calls `full_tile(column)` for each full tile, in order, then
    `last_tile(column, count)` for the partial tile, if any.

    Parameters:
        width: The number of positions in a tile.

    Args:
        length: The number of positions in the row.
        full_tile: Called with the first position of each full tile.
        last_tile: Called with the first position of the partial tile and
            its number of positions, in `[1, width)`.
    """
    var end = length - length % width
    for column in range(0, end, width):
        full_tile(column)
    if end < length:
        last_tile(end, length - end)


@inline(.always)
def chain_count[S: ReduceOp]() -> Int:
    """Returns the default number of independent chains for a state of `S`.

    A small state chains cheaply; a large one runs out of registers. The
    rule was measured on the rows-across-lanes tier: 2 chains for a state
    that fits one vector register, 4 up to 256 bytes, 2 up to 512, else 1.
    A target may pass its own count to `chains`.

    Parameters:
        S: The monoid.

    Returns:
        1, 2 or 4.
    """
    comptime bytes = size_of[S]()
    comptime if bytes <= simd_byte_width():
        return 2
    elif bytes <= 256:
        return 4
    elif bytes <= 512:
        return 2
    else:
        return 1


@inline(.always)
def chains[
    S: ReduceOp,
    //,
    width: Int,
    count: Int,
](
    length: Int,
    mut state: S,
    full_tile: Some[ImplicitlyCopyable & (def(mut S, Int) -> None)],
    last_tile: Some[ImplicitlyCopyable & (def(mut S, Int, Int) -> None)],
):
    """Folds the row's tiles into `count` independent states, joined at the
    end into `state`.

    Parameters:
        S: The monoid.
        width: The number of positions in a tile.
        count: The number of chains: 1, 2 or 4.

    Args:
        length: The number of positions in the row.
        state: The row's state; it gets every chain's fold.
        full_tile: Folds the full tile at a position into a state.
        last_tile: Folds the partial tile at a position, with its number of
            positions, into a state.
    """
    comptime assert (
        count == 1 or count == 2 or count == 4
    ), "chains takes 1, 2 or 4 chains"
    var chain1 = S()
    var chain2 = S()
    var chain3 = S()
    var full = length // width
    var column = 0
    for _ in range(full // count):
        full_tile(state, column)
        comptime if count >= 2:
            full_tile(chain1, column + width)
        comptime if count == 4:
            full_tile(chain2, column + 2 * width)
            full_tile(chain3, column + 3 * width)
        column += count * width
    for _ in range(full % count):
        full_tile(state, column)
        column += width
    if column < length:
        last_tile(state, column, length - column)
    comptime if count == 4:
        chain2.join(chain3)
        chain1.join(chain2)
    comptime if count >= 2:
        state.join(chain1)
