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
"""Dragonfly `attention.mha.ragged.no_cache` registration, for unmasked attention.

A vision tower attends over the patches of each image with no mask and no KV
cache. Each image is a dense sequence, so this op runs the dense
`flash_attention` kernel once for each image. The row offsets stay on the
device: each launch gets an image index and reads its own row range.

`flash_attention` takes a head dimension that is a multiple of 32. For another
head dimension, the op pads Q, K and V with zeros to the next multiple, which
changes no dot product, and drops the padding from the result.

`flash_attention_ragged_device` runs the same work in one launch, for the
declarative op that can join a graph blob: it loops over the images on the
device, and pads in a workspace the graph compiler plans.
"""

import extensibility
from qaic_max import NPUExecutionConfiguration
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator
from extensibility import (
    Fused,
    Input,
    LoadAccess,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)
from layout import (
    Coord,
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TensorLayout,
    TileTensor,
    row_major,
)
from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext
from std.math import align_up, ceildiv
from std.sys import align_of, simd_width_of, size_of

from .._device import DRAGONFLY
from ..resize import _MAX_OUT_ELEMENTS
from ..utils import DMAOps, global_barrier, pointer_tile
from ._mha_per_tile import FA_NUM_CORES
from .mha import _fa_dispatch_bn, _fa_q_tile_for, flash_attention

# The column step of `flash_attention`.
comptime _head_dim_step = 32

# The longest sequence whose K and V stay resident at a head dimension of 96
# and a Q pack of 2.
comptime _d96_bulk_max_rows = 16384

# The byte alignment of each padded buffer in the workspace.
comptime _workspace_align = 256

# The rows of the VTCM block of zeros that fills the padding columns.
comptime _zero_rows = 256


def _flash_attention_image[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    n_q_tile: Int,
    bn_override: Int,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    image: Int,
    scale: Scalar[dtype],
):
    """Runs unmasked attention over the rows of one image.

    Parameters:
        dtype: The element type of Q, K, V and the output.
        num_cores: The number of cores in the launch.
        n_heads: The number of query heads.
        head_dim: The head dimension, a multiple of 32.
        n_kv_heads: The number of key and value heads.
        n_q_tile: The Q pack size of `flash_attention`.
        bn_override: The K/V tile rows of `flash_attention`.

    Args:
        q: The queries of all images, `[rows, n_heads, head_dim]`.
        k: The keys of all images, `[rows, n_kv_heads, head_dim]`.
        v: The values of all images, `[rows, n_kv_heads, head_dim]`.
        output: The result for all images, `[rows, n_heads, head_dim]`.
        row_offsets: The first row of each image, then the row count.
        image: The image to attend over.
        scale: The factor applied to the attention scores.
    """
    # SAFETY: `row_offsets` holds one entry for each image and one more, and
    # the host launches only the images below that count.
    var first_row = Int(row_offsets.unsafe_offset(image)[])
    var rows = Int(row_offsets.unsafe_offset(image + 1)[]) - first_row
    var q_start = first_row * n_heads * head_dim
    var kv_start = first_row * n_kv_heads * head_dim
    # SAFETY: The offsets do not decrease and end at the row count of Q, K, V
    # and the output, so the rows of this image lie inside each buffer.
    flash_attention[
        dtype=dtype,
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        seq_len=128,
        n_kv_heads=n_kv_heads,
        causal=False,
        interleaved_softmax=True,
        n_q_tile=n_q_tile,
        bn_override=bn_override,
    ](
        q.unsafe_offset(q_start),
        k.unsafe_offset(kv_start),
        v.unsafe_offset(kv_start),
        output.unsafe_offset(q_start),
        rows,
        rows,
        0,
        scale,
    )


def _enqueue_images[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    n_q_tile: Int,
    bn: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_images: Int,
    scale: Float16,
    ctx: DeviceContext,
) raises:
    """Enqueues one `_flash_attention_image` launch for each image.

    Parameters:
        num_cores: The number of cores in each launch.
        n_heads: The number of query heads.
        head_dim: The head dimension, a multiple of 32.
        n_kv_heads: The number of key and value heads.
        n_q_tile: The Q pack size of `flash_attention`.
        bn: The K/V tile rows of `flash_attention`.

    Args:
        q: The queries of all images.
        k: The keys of all images.
        v: The values of all images.
        output: The result for all images.
        row_offsets: The first row of each image, then the row count.
        num_images: The number of images.
        scale: The factor applied to the attention scores.
        ctx: The device context that runs the launches.

    Raises:
        Error: If a kernel does not compile or a launch fails.
    """
    comptime kernel = _flash_attention_image[
        dtype=DType.float16,
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        n_q_tile=n_q_tile,
        bn_override=bn,
    ]
    var compiled = ctx.compile_function[kernel]()
    for image in range(num_images):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            q,
            k,
            v,
            output,
            row_offsets,
            image,
            scale,
        )


def _enqueue_ragged[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    num_images: Int,
    scale: Float16,
    ctx: DeviceContext,
) raises:
    """Selects the `flash_attention` tiling and enqueues every image.

    Parameters:
        num_cores: The number of cores in each launch.
        n_heads: The number of query heads.
        head_dim: The head dimension, a multiple of 32.
        n_kv_heads: The number of key and value heads.

    Args:
        q: The queries of all images.
        k: The keys of all images.
        v: The values of all images.
        output: The result for all images.
        row_offsets: The first row of each image, then the row count.
        rows: The row count of all images.
        num_images: The number of images.
        scale: The factor applied to the attention scores.
        ctx: The device context that runs the launches.

    Raises:
        Error: If no K/V tile fits the device at this head dimension, or if a
            launch fails.
    """
    comptime BN = _fa_dispatch_bn[DType.float16, head_dim, False]()
    comptime if BN == 0:
        raise Error(
            t"ragged attention on Dragonfly: no K/V tile fits VTCM at a head"
            t" dimension of {head_dim}"
        )
    else:
        comptime NQ = _fa_q_tile_for[DType.float16, head_dim, BN]()
        # The row offsets are on the device, so the host cannot choose a
        # kernel from the length of each image. The row count of the batch is
        # an upper bound for all of them.
        comptime if head_dim == 96:
            if rows <= _d96_bulk_max_rows:
                _enqueue_images[
                    num_cores, n_heads, head_dim, n_kv_heads, n_q_tile=2, bn=BN
                ](q, k, v, output, row_offsets, num_images, scale, ctx)
                return
        _enqueue_images[
            num_cores, n_heads, head_dim, n_kv_heads, n_q_tile=NQ, bn=BN
        ](q, k, v, output, row_offsets, num_images, scale, ctx)


def _attend_images[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    num_images: Int,
    scale: Float16,
):
    """Runs `_flash_attention_image` for each image, on the device, with the
    tiling `_enqueue_ragged` selects.

    The images write disjoint output rows, and `flash_attention` keeps its
    state in the VTCM of each core, so one image can start on a core while
    another core still works on the previous image.

    Parameters:
        num_cores: The number of cores in the launch.
        n_heads: The number of query heads.
        head_dim: The head dimension, a multiple of 32.
        n_kv_heads: The number of key and value heads.

    Args:
        q: The queries of all images.
        k: The keys of all images.
        v: The values of all images.
        output: The result for all images.
        row_offsets: The first row of each image, then the row count.
        rows: The row count of all images.
        num_images: The number of images.
        scale: The factor applied to the attention scores.
    """
    comptime BN = _fa_dispatch_bn[DType.float16, head_dim, False]()
    comptime assert (
        BN > 0
    ), "ragged attention on Dragonfly: no K/V tile fits VTCM at this head_dim"
    comptime NQ = _fa_q_tile_for[DType.float16, head_dim, BN]()
    comptime if head_dim == 96:
        if rows <= _d96_bulk_max_rows:
            for image in range(num_images):
                _flash_attention_image[
                    num_cores=num_cores,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    n_kv_heads=n_kv_heads,
                    n_q_tile=2,
                    bn_override=BN,
                ](q, k, v, output, row_offsets, image, scale)
            return
    for image in range(num_images):
        _flash_attention_image[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            n_q_tile=NQ,
            bn_override=BN,
        ](q, k, v, output, row_offsets, image, scale)


def _workspace_segment_bytes(elements: Int) -> Int:
    """Returns the bytes of one padded fp16 buffer in the workspace."""
    return align_up(elements * size_of[Float16](), _workspace_align)


def ragged_no_cache_workspace_bytes(
    rows: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int
) -> Int:
    """Returns the workspace bytes `flash_attention_ragged_device` takes.

    Args:
        rows: The row count of all images.
        n_heads: The number of query heads.
        n_kv_heads: The number of key and value heads.
        head_dim: The head dimension of Q, K and V.

    Returns:
        The bytes of the padded Q, K, V and output. It is at least 1, since a
        launch rejects a buffer at address 0.
    """
    if head_dim % _head_dim_step == 0:
        return 1
    var padded_d = align_up(head_dim, _head_dim_step)
    # The extra bytes let the device align the first buffer, since the
    # workspace itself has no alignment guarantee.
    return (
        2 * _workspace_segment_bytes(rows * n_heads * padded_d)
        + 2 * _workspace_segment_bytes(rows * n_kv_heads * padded_d)
        + _workspace_align
    )


def _pad_rows[
    width: Int, padded_width: Int, num_cores: Int
](
    src: ImmPointer[Float16, _],
    dst: MutPointer[Float16, _],
    zeros: ImmPointer[Float16, _],
    num_rows: Int,
):
    """Copies the rows of this core's share to rows of `padded_width`, and
    writes zeros after each row.

    Each core takes a contiguous range of rows. Only the DMA thread calls it.
    Both writes go through the DMA engine, so no cached store shares a line
    with a DMA write.

    Parameters:
        width: The elements of each `src` row.
        padded_width: The elements of each `dst` row.
        num_cores: The number of cores in the launch.

    Args:
        src: The rows to pad, `[num_rows, width]`.
        dst: The padded rows, `[num_rows, padded_width]`.
        zeros: A VTCM block of `_zero_rows` rows of `padded_width - width`
            zeros.
        num_rows: The row count of `src`.
    """
    comptime pad = padded_width - width
    comptime esize = size_of[Float16]()
    var thread_id = UInt32(npu_thread_idx())
    var chunk = ceildiv(num_rows, num_cores)
    var first = Int(npu_core_idx()) * chunk
    var count = min(chunk, num_rows - first)
    if count <= 0:
        return
    var dst_rows = dst.unsafe_offset(first * padded_width).unsafe_bitcast[
        UInt8
    ]()
    _ = DMAOps.wait(
        DMAOps.submit_2d(
            thread_id,
            src.unsafe_offset(first * width).unsafe_bitcast[UInt8](),
            dst_rows,
            UInt32(count),
            UInt32(width * esize),
            UInt32(padded_width * esize),
            UInt32(width * esize),
            0,
        )
    )
    for row in range(0, count, _zero_rows):
        _ = DMAOps.wait(
            DMAOps.submit_2d(
                thread_id,
                zeros.unsafe_bitcast[UInt8](),
                dst_rows.unsafe_offset((row * padded_width + width) * esize),
                UInt32(min(_zero_rows, count - row)),
                UInt32(pad * esize),
                UInt32(padded_width * esize),
                UInt32(pad * esize),
                0,
            )
        )


def _unpad_rows[
    width: Int, padded_width: Int, num_cores: Int
](src: ImmPointer[Float16, _], dst: MutPointer[Float16, _], num_rows: Int,):
    """Copies the first `width` elements of each row of this core's share.

    Each core takes a contiguous range of rows. Only the DMA thread calls it.

    Parameters:
        width: The elements of each `dst` row.
        padded_width: The elements of each `src` row.
        num_cores: The number of cores in the launch.

    Args:
        src: The padded rows, `[num_rows, padded_width]`.
        dst: The rows to write, `[num_rows, width]`.
        num_rows: The row count of `src`.
    """
    comptime esize = size_of[Float16]()
    var chunk = ceildiv(num_rows, num_cores)
    var first = Int(npu_core_idx()) * chunk
    var count = min(chunk, num_rows - first)
    if count <= 0:
        return
    _ = DMAOps.wait(
        DMAOps.submit_2d(
            UInt32(npu_thread_idx()),
            src.unsafe_offset(first * padded_width).unsafe_bitcast[UInt8](),
            dst.unsafe_offset(first * width).unsafe_bitcast[UInt8](),
            UInt32(count),
            UInt32(width * esize),
            UInt32(width * esize),
            UInt32(padded_width * esize),
            0,
        )
    )


def flash_attention_ragged_device[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    num_images: Int,
    scale: Float16,
    workspace: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Runs unmasked attention over each image of a ragged batch, in one
    launch on every thread of `num_cores` cores.

    For a head dimension that is not a multiple of 32, the cores pad Q, K and
    V into `workspace`, attend over the padded rows, and copy the result back
    without its padding. A barrier on every core separates the three steps,
    so every thread must call this function.

    Parameters:
        num_cores: The number of cores in the launch, all of the device's.
        n_heads: The number of query heads.
        head_dim: The head dimension.
        n_kv_heads: The number of key and value heads.

    Args:
        q: The queries, `[rows, n_heads, head_dim]`.
        k: The keys, `[rows, n_kv_heads, head_dim]`.
        v: The values, `[rows, n_kv_heads, head_dim]`.
        output: The result, `[rows, n_heads, head_dim]`.
        row_offsets: The first row of each image, then the row count.
        rows: The row count of all images.
        num_images: The number of images.
        scale: The factor applied to the attention scores.
        workspace: At least `ragged_no_cache_workspace_bytes` bytes. Not read
            when `head_dim` is a multiple of 32.
    """
    if rows == 0 or num_images <= 0:
        return
    comptime PADDED_D = align_up(head_dim, _head_dim_step)
    comptime if PADDED_D == head_dim:
        _attend_images[num_cores, n_heads, head_dim, n_kv_heads](
            q, k, v, output, row_offsets, rows, num_images, scale
        )
    else:
        var q_bytes = _workspace_segment_bytes(rows * n_heads * PADDED_D)
        var kv_bytes = _workspace_segment_bytes(rows * n_kv_heads * PADDED_D)
        var base = workspace.unsafe_offset(
            align_up(Int(workspace), _workspace_align) - Int(workspace)
        )
        var q_padded = base.unsafe_bitcast[Float16]()
        var k_padded = base.unsafe_offset(q_bytes).unsafe_bitcast[Float16]()
        var v_padded = base.unsafe_offset(q_bytes + kv_bytes).unsafe_bitcast[
            Float16
        ]()
        var out_padded = base.unsafe_offset(
            q_bytes + 2 * kv_bytes
        ).unsafe_bitcast[Float16]()
        var is_dma = UInt32(npu_thread_idx()) == UInt32(dma_thread_id())

        if is_dma:
            comptime zero_elems = _zero_rows * (PADDED_D - head_dim)
            comptime vector = 64
            comptime assert zero_elems % vector == 0
            # `flash_attention` takes the VTCM after the barrier, once the
            # zeros are no longer read.
            var vtcm = VTCMAllocator[Float16]()
            var zeros = vtcm.alloc(zero_elems)
            for i in range(0, zero_elems, vector):
                zeros.unsafe_offset(i).unsafe_store[
                    width=vector, alignment=HVX_VECTOR_SIZE
                ](SIMD[DType.float16, vector](0))
            # V's padding reaches only the output columns that `_unpad_rows`
            # drops. It gets zeros anyway, so that no NaN or Inf from an
            # earlier use of the workspace enters the HMX accumulators.
            _pad_rows[head_dim, PADDED_D, num_cores](
                q, q_padded, zeros, rows * n_heads
            )
            _pad_rows[head_dim, PADDED_D, num_cores](
                k, k_padded, zeros, rows * n_kv_heads
            )
            _pad_rows[head_dim, PADDED_D, num_cores](
                v, v_padded, zeros, rows * n_kv_heads
            )
        global_barrier[num_cores]()

        _attend_images[num_cores, n_heads, PADDED_D, n_kv_heads](
            q_padded,
            k_padded,
            v_padded,
            out_padded,
            row_offsets,
            rows,
            num_images,
            scale,
        )
        global_barrier[num_cores]()

        if is_dma:
            _unpad_rows[head_dim, PADDED_D, num_cores](
                out_padded, output, rows * n_heads
            )


def _copy_columns[
    dtype: DType
](
    src: ImmTileTensor[dtype, ...],
    dst: MutTileTensor[dtype, ...],
    cols: Int,
    ctx: DeviceContext,
) raises:
    """Copies the first `cols` columns of each row of `src` to `dst`.

    Parameters:
        dtype: The element type of both tensors.

    Args:
        src: The rows to read, `[rows, src_cols]`.
        dst: The rows to write, `[rows, dst_cols]`.
        cols: The number of columns to copy, at most the columns of either
            tensor.
        ctx: The device context that runs the copy.

    Raises:
        Error: If the copy does not launch.
    """
    comptime assert src.flat_rank == 2 and dst.flat_rank == 2

    @inline(.always)
    def copy_columns[width: Int, alignment: Int = 1](idx: Coord) {var}:
        dst.store[alignment=align_of[dtype]()](
            idx, src.load[width=width, alignment=align_of[dtype]()](idx)
        )

    elementwise[simd_width_of[dtype, target=default_qaic_accelerator()]()](
        copy_columns, Coord(Int(src.dim[0]()), cols), ctx
    )


def _zero_columns[
    dtype: DType
](dst: MutTileTensor[dtype, ...], first_col: Int, ctx: DeviceContext) raises:
    """Writes zeros to the columns of each row of `dst` from `first_col`.

    Parameters:
        dtype: The element type of the tensor.

    Args:
        dst: The rows to write, `[rows, cols]`.
        first_col: The first column to clear, below the columns of `dst`.
        ctx: The device context that runs the fill.

    Raises:
        Error: If the fill does not launch.
    """
    comptime assert dst.flat_rank == 2

    @inline(.always)
    def zero_columns[width: Int, alignment: Int = 1](idx: Coord) {var}:
        dst.store[alignment=align_of[dtype]()](
            Coord(Int(idx[0]), first_col + Int(idx[1])), SIMD[dtype, width](0)
        )

    elementwise[simd_width_of[dtype, target=default_qaic_accelerator()]()](
        zero_columns,
        Coord(Int(dst.dim[0]()), Int(dst.dim[1]()) - first_col),
        ctx,
    )


def flash_attention_ragged_dispatch[
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    k_layout: TensorLayout,
    v_layout: TensorLayout,
    row_offsets_layout: TensorLayout,
    //,
    num_cores: Int,
](
    output: TileTensor[.float16, output_layout, origin=MutUnsafeAnyOrigin],
    q: TileTensor[.float16, q_layout, origin=MutUnsafeAnyOrigin],
    k: TileTensor[.float16, k_layout, origin=MutUnsafeAnyOrigin],
    v: TileTensor[.float16, v_layout, origin=MutUnsafeAnyOrigin],
    row_offsets: TileTensor[
        .uint32, row_offsets_layout, origin=MutUnsafeAnyOrigin
    ],
    scale: Float16,
    ctx: DeviceContext,
) raises:
    """Runs unmasked attention over each sequence of a ragged batch.

    Parameters:
        output_layout: The layout of `output`.
        q_layout: The layout of `q`.
        k_layout: The layout of `k`.
        v_layout: The layout of `v`.
        row_offsets_layout: The layout of `row_offsets`.
        num_cores: The number of cores in each launch.

    Args:
        output: The result, `[rows, heads, head_dim]`.
        q: The queries, `[rows, heads, head_dim]`.
        k: The keys, `[rows, kv_heads, head_dim]`.
        v: The values, `[rows, kv_heads, head_dim]`.
        row_offsets: The first row of each sequence, then the row count.
        scale: The factor applied to the attention scores.
        ctx: The device context that runs the kernels.

    Raises:
        Error: If the padded tensors hold more elements than the device can
            index, or if `_enqueue_ragged` raises.
    """
    comptime H = q.static_shape[1]
    comptime Hkv = k.static_shape[1]
    comptime D = q.static_shape[2]
    comptime assert (
        H > 0 and Hkv > 0 and D > 0
    ), "ragged attention on Dragonfly: heads and head_dim must be static"
    comptime assert (
        H % Hkv == 0
    ), "ragged attention on Dragonfly: kv heads must divide the query heads"
    comptime PADDED_D = align_up(D, _head_dim_step)

    var rows = Int(q.dim[0]())
    var num_images = Int(row_offsets.dim[0]()) - 1
    if rows == 0 or num_images <= 0:
        return
    if rows * H * PADDED_D > _MAX_OUT_ELEMENTS:
        raise Error(
            t"ragged attention on Dragonfly: the queries must hold at most"
            t" {_MAX_OUT_ELEMENTS} elements at a head dimension of {PADDED_D}"
        )

    comptime if PADDED_D == D:
        _enqueue_ragged[num_cores, H, D, Hkv](
            q.unsafe_ptr(),
            k.unsafe_ptr(),
            v.unsafe_ptr(),
            output.unsafe_ptr(),
            row_offsets.unsafe_ptr(),
            rows,
            num_images,
            scale,
            ctx,
        )
    else:
        var q_padded = ctx.enqueue_create_buffer[.float16](rows * H * PADDED_D)
        var k_padded = ctx.enqueue_create_buffer[.float16](
            rows * Hkv * PADDED_D
        )
        var v_padded = ctx.enqueue_create_buffer[.float16](
            rows * Hkv * PADDED_D
        )
        var out_padded = ctx.enqueue_create_buffer[.float16](
            rows * H * PADDED_D
        )
        var q_rows = TileTensor(q_padded, row_major((rows * H, Idx[PADDED_D])))
        var k_rows = TileTensor(
            k_padded, row_major((rows * Hkv, Idx[PADDED_D]))
        )
        var v_rows = TileTensor(
            v_padded, row_major((rows * Hkv, Idx[PADDED_D]))
        )
        var out_rows = TileTensor(
            out_padded, row_major((rows * H, Idx[PADDED_D]))
        )
        _copy_columns(q.reshape(row_major((rows * H, Idx[D]))), q_rows, D, ctx)
        _copy_columns(
            k.reshape(row_major((rows * Hkv, Idx[D]))), k_rows, D, ctx
        )
        _copy_columns(
            v.reshape(row_major((rows * Hkv, Idx[D]))), v_rows, D, ctx
        )
        _zero_columns(q_rows, D, ctx)
        _zero_columns(k_rows, D, ctx)
        _zero_columns(v_rows, D, ctx)
        # `flash_attention` takes its buffers as untracked pointers. The
        # padded buffers stay alive until the launches are recorded.
        _enqueue_ragged[num_cores, H, PADDED_D, Hkv](
            q_padded.unsafe_ptr().as_unsafe_any_origin(),
            k_padded.unsafe_ptr().as_unsafe_any_origin(),
            v_padded.unsafe_ptr().as_unsafe_any_origin(),
            out_padded.unsafe_ptr().as_unsafe_any_origin(),
            row_offsets.unsafe_ptr(),
            rows,
            num_images,
            scale,
            ctx,
        )
        _copy_columns(
            out_rows,
            output.reshape(row_major((rows * H, Idx[D]))),
            D,
            ctx,
        )
        _ = q_padded^
        _ = k_padded^
        _ = v_padded^
        _ = out_padded^


@extensibility.register("attention.mha.ragged.no_cache", DRAGONFLY)
struct QaicMhaRaggedNoCache:
    """Registers `attention.mha.ragged.no_cache` for Dragonfly devices.

    It runs unmasked attention only, which is what a vision tower uses. Text
    attention on Dragonfly goes through `attention.mha.ragged.paged`.
    """

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        q_max_seq_len: Some[Input & Tensor],
        scale: Float32,
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        """Computes unmasked attention for each sequence of a ragged batch.

        Parameters:
            MaskIns: The mask operand types. The null mask has none.
            mask_str: The attention mask. Only `null` is supported.
            local_window_size: The sliding window size. Only the default of
                -1, for no window, is supported.

        Args:
            output: The result, with the shape of `q`.
            q: The queries, `[total_seq_len, num_heads, head_dim]`.
            k: The keys, `[total_seq_len, num_kv_heads, head_dim]`.
            v: The values, `[total_seq_len, num_kv_heads, head_dim]`.
            input_row_offsets: The first row of each sequence, then the row
                count, `[batch_size + 1]`.
            q_max_seq_len: The longest sequence in the batch. Not read: each
                launch gets its row range from `input_row_offsets`.
            scale: The factor applied to the attention scores.
            mask_operands: The operands of the mask.
            ctx: The device context that runs the kernels.

        Raises:
            Error: If the target is not an accelerator, or if
                `flash_attention_ragged_dispatch` raises.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                t"attention.mha.ragged.no_cache on Dragonfly: unsupported"
                t" target {ctx.target.device_kind_label()}"
            )
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(q).dtype == .float16
            and type_of(k).dtype == .float16
            and type_of(v).dtype == .float16
        ), "attention.mha.ragged.no_cache on Dragonfly: fp16 only"
        comptime assert (
            mask_str == "null" and local_window_size <= 0
        ), "attention.mha.ragged.no_cache on Dragonfly: only the null mask"

        _ = q_max_seq_len
        _ = mask_operands

        flash_attention_ragged_dispatch[num_cores=FA_NUM_CORES](
            pointer_tile(output.to_tile_tensor[.float16]()),
            pointer_tile(q.to_tile_tensor[.float16]()),
            pointer_tile(k.to_tile_tensor[.float16]()),
            pointer_tile(v.to_tile_tensor[.float16]()),
            pointer_tile(input_row_offsets.to_tile_tensor[.uint32]()),
            scale.cast[.float16](),
            ctx,
        )
