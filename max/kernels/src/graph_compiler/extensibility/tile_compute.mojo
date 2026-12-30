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
"""Defines the contract between a standalone element-wise tile fusion and the
fusion loop that runs it.

The graph compiler emits one `TileCompute` function for each fusion, and calls
the fusion loop with that function, the output view and the operand views. The
loop stages one tile of each operand, calls the function with a staged `dst`,
and stores the staged tile that holds the result.
"""

from layout import (
    Coord,
    TileTensor,
)
from layout.tile_tensor import _TileTensorLike
from std.builtin.device_passable import DevicePassable

comptime TileOperand = (
    _TileTensorLike
    & DevicePassable
    & ImplicitlyCopyable
    & RegisterPassable
    & Deinitable
)
"""An operand view or a staged tile of a standalone tile fusion."""


comptime TileCompute = def[out_dtype: DType, //, *StagedTypes: _TileTensorLike](
    index: Coord,
    dst: TileTensor[mut=True, out_dtype, ...],
    operands: Tuple[*StagedTypes],
) thin -> None
"""A generated element-wise expression over staged tiles.

It writes the expression's value for the tile at `index` into `dst`, whose
value on entry is undefined, or leaves it in the staged tile that the fusion
loop's `result_slot` parameter names. `index` is the tile's coordinate in the
grid of output tiles, not an element coordinate. `operands` holds one staged
tile for each operand, in capture order and in the operand's dtype, then one
scratch tile for each dtype in the fusion loop's `scratch_dtypes` parameter.
The expression may overwrite any of them.
"""
