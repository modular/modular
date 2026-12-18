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
"""Converts 16-bit HMX matmul operands to and from croutons.

Each function takes the byte pointers and `QAicHMXDims` that the HMX kernels
pass, and converts shard `thread_id` of `num_hvx_threads()` shards through
`to_crouton` and `from_crouton`. A caller converts the whole matrix by
calling every shard and then synchronizing its threads; no shard waits on
the others.

The operands hold 16-bit elements. A conversion only moves bits, so fp16
and bf16 operands take the same path. A source matrix must be readable up to
128 bytes past its last element, as `to_crouton` requires.

A weight whose K is a whole number of croutons uses `crouton_layout`. For
any other K, `hmx_crouton_matmul_16b` reads each 32-column block over K
rounded up to `_K_DENSE_ROW_ALIGN` rows, with no padding croutons between
blocks, so the weight converters pack that layout instead.
"""

from std.math import align_up, ceildiv
from std.utils.coord import ComptimeInt, Coord

from layout import TensorLayout, TileTensor, col_major, row_major
from layout.layout import Layout
from qaic_max.hmx import QAicHMXDims, hmx_crouton_dims_from_flat
from qaic_max.target import num_hvx_threads

from .crouton_convert import from_crouton, to_crouton
from .crouton_layout import (
    CROUTON_DEPTH,
    CroutonGridOrder,
    CroutonOrder,
    crouton_layout,
)

comptime _Element = Float16
"""The bit container for a 16-bit operand."""

comptime _K_DENSE_ROW_ALIGN = 4
"""Rows of a K-dense weight block are padded to this multiple."""


@always_inline
def _dims(dims: ImmPointer[UInt8, _]) -> QAicHMXDims:
    return dims.unsafe_bitcast[QAicHMXDims]()[]


@always_inline
def _check_shard(thread_id: Int32):
    assert (
        thread_id >= 0 and Int(thread_id) < num_hvx_threads()
    ), "thread_id must name one of the num_hvx_threads() shards"


@always_inline
def _check_matrix(crouton: QAicHMXDims, flat: QAicHMXDims):
    var expected = hmx_crouton_dims_from_flat(flat)
    assert (
        flat.n_dim == 1 and flat.x_dim == 1 and flat.elem_size == 2
    ), "only one 16-bit [rows, cols] matrix per call is supported"
    assert (
        crouton.y_dim == expected.y_dim and crouton.d_dim == expected.d_dim
    ), "crouton dims must be the flat dims rounded up to whole croutons"


@always_inline
def hmx_rm_matmul_lhs_to_crouton_16b(
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    crouton_dims: ImmPointer[UInt8, _],
    flat_dims: ImmPointer[UInt8, _],
    thread_id: Int32,
) -> UInt32:
    """Converts shard `thread_id` of a row-major LHS matrix to croutons.

    Args:
        dst: The crouton storage, spatial-major with a row-major tile grid.
        src: The row-major `[y_dim, d_dim]` matrix.
        crouton_dims: The crouton dims of the matrix.
        flat_dims: The flat dims of the matrix.
        thread_id: The shard to convert.

    Returns:
        0, for callers that check a status.
    """
    _check_shard(thread_id)
    var flat = _dims(flat_dims)
    _check_matrix(_dims(crouton_dims), flat)
    var rows = Int(flat.y_dim)
    var cols = Int(flat.d_dim)
    to_crouton(
        TileTensor(
            ptr=dst.unsafe_bitcast[_Element](),
            layout=crouton_layout[
                DType.float16,
                CroutonOrder.SPATIAL_MAJOR,
                CroutonGridOrder.ROW_MAJOR,
            ](rows, cols),
        ),
        TileTensor(
            ptr=src.unsafe_bitcast[_Element](), layout=row_major(rows, cols)
        ),
        Int(thread_id),
        num_hvx_threads(),
    )
    return 0


@always_inline
def _pack_k_dense[
    src_layout: TensorLayout, //
](
    packed: TileTensor[mut=True, DType.float16, ...],
    src: TileTensor[mut=False, DType.float16, src_layout, ...],
    thread_id: Int32,
):
    var k = Int(src.dim[0]())
    var n = Int(src.dim[1]())
    var cols = Int(packed.dim[1]())
    var elements = Int(packed.dim[0]()) * cols
    for index in range(Int(thread_id), elements, num_hvx_threads()):
        var row, col = divmod(index, cols)
        var coord = Coord(row, col)
        if row < k and col < n:
            packed.store(coord, src.load(coord))
        else:
            packed.store(coord, _Element(0))


@always_inline
def _rhs_to_k_dense[
    transposed: Bool
](
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    k: Int,
    n: Int,
    thread_id: Int32,
):
    # TODO(gsethara): this scalar loop is far slower than `to_crouton`; no kernel
    # passes a K-dense weight today. Vectorize it if one starts to.
    var rows = align_up(k, _K_DENSE_ROW_ALIGN)
    var blocks = ceildiv(n, CROUTON_DEPTH)
    var packed = TileTensor(
        ptr=dst.unsafe_bitcast[_Element](),
        layout=Layout(
            Coord(
                Coord(ComptimeInt[2](), rows // 2),
                Coord(ComptimeInt[CROUTON_DEPTH](), blocks),
            ),
            Coord(
                Coord(ComptimeInt[1](), ComptimeInt[2 * CROUTON_DEPTH]()),
                Coord(ComptimeInt[2](), rows * CROUTON_DEPTH),
            ),
        ),
    )
    var source = src.unsafe_bitcast[_Element]()
    comptime if transposed:
        _pack_k_dense(
            packed, TileTensor(ptr=source, layout=col_major(k, n)), thread_id
        )
    else:
        _pack_k_dense(
            packed, TileTensor(ptr=source, layout=row_major(k, n)), thread_id
        )


@always_inline
def _rhs_to_crouton[
    transposed: Bool
](
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    dims3: ImmPointer[UInt8, _],
    thread_id: Int32,
):
    _check_shard(thread_id)
    var weight = _dims(dims3)
    assert weight.n_dim == 1, "only one weight matrix per call is supported"
    var k = Int(weight.x_dim)
    var n = Int(weight.y_dim)
    if k % CROUTON_DEPTH != 0:
        _rhs_to_k_dense[transposed](dst, src, k, n, thread_id)
        return
    var croutons = TileTensor(
        ptr=dst.unsafe_bitcast[_Element](),
        layout=crouton_layout[
            DType.float16,
            CroutonOrder.SPATIAL_MAJOR,
            CroutonGridOrder.COLUMN_MAJOR,
        ](k, n),
    )
    var source = src.unsafe_bitcast[_Element]()
    comptime if transposed:
        to_crouton(
            croutons,
            TileTensor(ptr=source, layout=col_major(k, n)),
            Int(thread_id),
            num_hvx_threads(),
        )
    else:
        to_crouton(
            croutons,
            TileTensor(ptr=source, layout=row_major(k, n)),
            Int(thread_id),
            num_hvx_threads(),
        )


@always_inline
def hmx_rm_matmul_rhs_to_crouton_16b(
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    dims3: ImmPointer[UInt8, _],
    thread_id: Int32,
) -> UInt32:
    """Converts shard `thread_id` of a row-major `[K, N]` weight to croutons.

    Args:
        dst: The crouton storage, spatial-major with a column-major tile grid.
        src: The row-major `[K, N]` weight.
        dims3: The weight dims: `x_dim` is K and `y_dim` is N.
        thread_id: The shard to convert.

    Returns:
        0, for callers that check a status.
    """
    _rhs_to_crouton[False](dst, src, dims3, thread_id)
    return 0


@always_inline
def hmx_cm_matmul_rhs_to_crouton_16b(
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    dims3: ImmPointer[UInt8, _],
    thread_id: Int32,
) -> UInt32:
    """Converts shard `thread_id` of a `[K, N]` weight stored as `[N, K]`.

    Args:
        dst: The crouton storage, spatial-major with a column-major tile grid.
        src: The row-major `[N, K]` storage of the weight.
        dims3: The weight dims: `x_dim` is K and `y_dim` is N.
        thread_id: The shard to convert.

    Returns:
        0, for callers that check a status.
    """
    _rhs_to_crouton[True](dst, src, dims3, thread_id)
    return 0


@always_inline
def hmx_matmul_crouton_to_rm_16b(
    dst: MutPointer[UInt8, _],
    src: ImmPointer[UInt8, _],
    flat_dims: ImmPointer[UInt8, _],
    crouton_dims: ImmPointer[UInt8, _],
    thread_id: Int32,
) -> UInt32:
    """Converts shard `thread_id` of a crouton output back to row-major.

    Args:
        dst: The row-major `[y_dim, d_dim]` matrix.
        src: The crouton storage, spatial-major with a row-major tile grid.
        flat_dims: The flat dims of the matrix.
        crouton_dims: The crouton dims of the matrix.
        thread_id: The shard to convert.

    Returns:
        0, for callers that check a status.
    """
    _check_shard(thread_id)
    var flat = _dims(flat_dims)
    _check_matrix(_dims(crouton_dims), flat)
    var rows = Int(flat.y_dim)
    var cols = Int(flat.d_dim)
    from_crouton(
        TileTensor(
            ptr=dst.unsafe_bitcast[_Element](), layout=row_major(rows, cols)
        ),
        TileTensor(
            ptr=src.unsafe_bitcast[_Element](),
            layout=crouton_layout[
                DType.float16,
                CroutonOrder.SPATIAL_MAJOR,
                CroutonGridOrder.ROW_MAJOR,
            ](rows, cols),
        ),
        Int(thread_id),
        num_hvx_threads(),
    )
    return 0
