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
"""Folds the lanes of a monoid's state into one, through `join` only.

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
