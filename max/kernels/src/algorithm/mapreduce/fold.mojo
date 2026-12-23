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
"""Folds the lanes of a monoid's state, through `join` and the identity only.

The fold's shape depends on the target:

```
GPU (a lane is a register)       CPU (a state is a vector register)
  a b c d e f g h                  a b c d e f g h
  ae  bf  cg  dh                   join with itself rotated by 4
  aecg    bfdh                     join with itself rotated by 2
  abcdefgh  (width - 1 joins)      join with itself rotated by 1
                                   (log2(width) vector joins)
lane j joins lane j + width / 2, then j + width / 4, ...
```
"""

from std.math import iota
from std.sys.info import is_gpu

from . import fields
from .reduce_op import ReduceOp


@inline(.always)
def lanes[S: ReduceOp](state: S) -> S.Lanes[1]:
    """Joins the `width` lanes of `state` into one lane.

    Parameters:
        S: The monoid.

    Args:
        state: The state to fold.

    Returns:
        A one-lane state: the join of every lane of `state`.
    """
    comptime width = S.width
    comptime if is_gpu():
        var tree = state
        comptime for level in range(1, 32):
            comptime half = width >> level
            comptime if half > 0:
                comptime for j in range(half):
                    var left = fields.lane(tree, j)
                    left.join(
                        rebind[type_of(left)](fields.lane(tree, j + half))
                    )
                    fields.set_lane(tree, j, left)
        return fields.lane(tree, 0)
    else:
        var halves = state
        comptime for level in range(1, 32):
            comptime if width >> level > 0:
                halves.join(fields.rotated_left[S, width >> level](halves))
        return fields.lane(halves, 0)


@inline(.always)
def masked_lanes[S: ReduceOp](state: S, count: Int) -> S:
    """Returns `state` with every lane from `count` on set to the identity.

    Parameters:
        S: The monoid.

    Args:
        state: The state.
        count: The number of lanes to keep, in `[0, S.width]`.

    Returns:
        The masked state: its lanes past `count` no longer change a fold.
    """
    return fields.selected(
        iota[DType.int, S.width]().lt(SIMD[DType.int, S.width](count)),
        state,
        S(),
    )


@inline(.always)
def last_tile[
    S: ReduceOp, //
](
    mut state: S,
    values: SIMD[S.accumulation_dtype, S.width],
    indices: SIMD[DType.int64, S.width],
    count: Int,
):
    """Folds the last, partial tile of a row into `state`.

    The tile folds into a fresh identity; its lanes past `count` are reset
    to the identity, and the result joins `state`. So `accumulate` only ever
    sees whole tiles, and the lanes past the row's end, whatever they hold,
    change nothing.

    Parameters:
        S: The monoid.

    Args:
        state: The row's state.
        values: The tile; lanes from `count` on may hold anything.
        indices: The position of each value.
        count: The number of real values, in `[1, S.width)`.
    """
    var tail = S()
    tail.accumulate(values, indices)
    state.join(masked_lanes(tail, count))
