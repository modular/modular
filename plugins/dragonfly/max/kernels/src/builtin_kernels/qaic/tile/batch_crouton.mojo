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
"""Accesses fp16 activation Croutons with one BATCH_CROUTON_ROWS-row tile."""

from std.math import iota
from std.sys import masked_store
from .crouton_layout import CROUTON_DEPTH
from .crouton_packing import crouton_pack, crouton_unpack

comptime BATCH_CROUTON_ROWS: Int = 32


@inline(.always)
def batch_crouton_offset(row: Int, col: Int) -> Int:
    """Maps an element of one spatial-major Crouton grid."""
    return (
        (col // CROUTON_DEPTH) * (BATCH_CROUTON_ROWS * CROUTON_DEPTH)
        + (row // 2) * (CROUTON_DEPTH * 2)
        + (col % CROUTON_DEPTH) * 2
        + row % 2
    )


@inline(.always)
def batch_crouton_load_row[
    dtype: DType, //
](packed: ImmPointer[Scalar[dtype], _], row: Int, col: Int) -> SIMD[dtype, 64]:
    """Loads 64 features of one row into registers; col must be 64-aligned."""
    var off = batch_crouton_offset(row - row % 2, col)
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
    value: SIMD[dtype, 64],
):
    """Stores one row using byte enables, preserving the adjacent row.

    Different heads/requests can write the two rows concurrently; an ordinary
    read/modify/write of their interleaved vector would lose the other write.
    """
    var off = batch_crouton_offset(row - row % 2, col)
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
