# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Accesses fp16 activation Croutons of a batch, in 32-row tiles.

A batch grid of `rows` rows and `cols` columns is `batch_crouton_tiles(rows)`
spatial-major Crouton tiles of `BATCH_CROUTON_ROWS` rows, one after another:
`[tile][cols / 32][row pair][64 interleaved elements]`. Row `r` is row
`r % BATCH_CROUTON_ROWS` of tile `r // BATCH_CROUTON_ROWS`, and the rows past
the last live one are padding. A tile is the HMX activation operand, so a
k-slice of the grid is one contiguous run per tile.
"""

from std.math import ceildiv, iota
from std.sys import masked_store
from .crouton_layout import CROUTON_DEPTH
from .crouton_packing import crouton_pack, crouton_unpack

comptime BATCH_CROUTON_ROWS: Int = 32
"""The rows of one tile of a batch grid."""


@inline(.always)
def batch_crouton_tiles(rows: Int) -> Int:
    """The tiles a batch grid of `rows` rows holds."""
    return ceildiv(rows, BATCH_CROUTON_ROWS)


@inline(.always)
def batch_crouton_grid_rows(rows: Int) -> Int:
    """The rows, padding included, of a batch grid of `rows` rows: a grid
    `cols` columns wide holds `batch_crouton_grid_rows(rows) * cols`
    elements."""
    return batch_crouton_tiles(rows) * BATCH_CROUTON_ROWS


@inline(.always)
def batch_crouton_offset(row: Int, col: Int, cols: Int) -> Int:
    """Maps an element of a batch grid `cols` columns wide."""
    var tile, tile_row = divmod(row, BATCH_CROUTON_ROWS)
    return (
        tile * (BATCH_CROUTON_ROWS * cols)
        + (col // CROUTON_DEPTH) * (BATCH_CROUTON_ROWS * CROUTON_DEPTH)
        + (tile_row // 2) * (CROUTON_DEPTH * 2)
        + (col % CROUTON_DEPTH) * 2
        + tile_row % 2
    )


@inline(.always)
def batch_crouton_load_row[
    dtype: DType, //
](packed: ImmPointer[Scalar[dtype], _], row: Int, col: Int, cols: Int) -> SIMD[
    dtype, 64
]:
    """Loads 64 features of one row of a grid `cols` columns wide into
    registers; col must be 64-aligned."""
    var off = batch_crouton_offset(row - row % 2, col, cols)
    var even, odd = crouton_unpack(
        packed.unsafe_load[width=64](off + BATCH_CROUTON_ROWS * CROUTON_DEPTH),
        packed.unsafe_load[width=64](off),
    )
    return even if row % 2 == 0 else odd


@inline(.always)
def batch_crouton_store_row[
    dtype: DType, //
](
    packed: MutPointer[Scalar[dtype], _],
    row: Int,
    col: Int,
    cols: Int,
    value: SIMD[dtype, 64],
):
    """Stores one row of a grid `cols` columns wide using byte enables,
    preserving the adjacent row.

    Different heads/requests can write the two rows concurrently; an ordinary
    read/modify/write of their interleaved vector would lose the other write.
    """
    var off = batch_crouton_offset(row - row % 2, col, cols)
    var lo, hi = crouton_pack(value, value)
    var mask = (iota[.int32, 64]() % 2).eq(SIMD[.int32, 64](Int32(row % 2)))
    masked_store[size=64, alignment=2](
        value=lo,
        addr=packed.unsafe_offset(off),
        mask=mask,
    )
    masked_store[size=64, alignment=2](
        value=hi,
        addr=packed.unsafe_offset(off + BATCH_CROUTON_ROWS * CROUTON_DEPTH),
        mask=mask,
    )
