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
"""Transposes the last two dimensions of an fp16 tensor: `dragonfly.transpose`.

`output[b, c, r] = input[b, r, c]`. The graph compiler runs a transpose as an
elementwise region whose innermost read is strided, and on Dragonfly each strided
element costs one DDR round trip, so the region runs far below DDR bandwidth.
This kernel moves 64 x 64 tiles instead. A thread copies the rows of a tile
into its VTCM with aligned vector loads, builds each output row with one
`vgathermhw`, and writes the row with a vector store. DDR sees only whole
vectors.

A dimension shorter than a tile gives tiles that span whole rows, so their data
is contiguous in DDR and moves as one run. A dimension longer than a tile but
not a multiple of it ends in a tile that overlaps its neighbor; both tiles
write the same values to the overlap.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import ImmTileTensor
from max.gpu.host import DeviceContext, Dim
from qaic_max.target import (
    NPU_ALL_THREADS,
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator
from std.math import ceildiv, iota
from std.sys import masked_store
from std.sys.intrinsics import llvm_intrinsic

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES


comptime _BLOCK = HVX_VECTOR_SIZE
comptime _LANES = HVX_VECTOR_SIZE // 2
comptime _TILE = _LANES
# A row of one vector at any alignment covers at most two aligned blocks.
comptime _ROW_PITCH = 2 * _BLOCK
comptime _STAGE_BYTES = _TILE * _ROW_PITCH
# Gathers in flight before the thread reads the first result back.
comptime _GATHERS = 8
comptime _THREAD_VTCM = _STAGE_BYTES + _GATHERS * _BLOCK
# `(k * magic) >> _DIV_SHIFT` with `magic = ceil(2**_DIV_SHIFT / d)` equals
# `k // d` for `k < _TILE * _TILE` and `d <= _TILE`, and stays in 32 bits.
comptime _DIV_SHIFT = 18

comptime _Offsets = SIMD[DType.int32, _LANES]


@inline(.always)
def _gather(
    dst: MutPointer[Float16, _],
    src: MutPointer[Float16, _],
    region_bytes: Int,
    offsets: _Offsets,
):
    """Gathers one vector of halfwords from the VTCM region at `src`.

    `vgathermhw` takes its offsets as a vector pair: lane `l` of `offsets`
    fills output halfword `2 * (l % 32) + l // 32`.
    """
    llvm_intrinsic[
        "llvm.hexagon.V6.vgathermhw.128B", NoneType, has_side_effect=True
    ](dst, Int32(Int(src)), Int32(region_bytes), offsets)


@inline(.always)
def _copy_blocks(dst: MutPointer[Float16, _], src_addr: Int, num_bytes: Int):
    """Copies the aligned DDR blocks that hold `num_bytes` from `src_addr`.

    The byte at `src_addr` lands at `dst + src_addr % _BLOCK`. Aligned loads
    never leave the blocks that hold the data, so they stay inside its pages.
    """
    var addr = src_addr - src_addr % _BLOCK
    # Device addresses are signed 32-bit `Int`s, so a range that reaches 2**31
    # ends below where it starts. Count the blocks; don't compare addresses.
    var num_blocks = ceildiv(src_addr % _BLOCK + num_bytes, _BLOCK)
    for i in range(num_blocks):
        var block = ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=addr + i * _BLOCK
        ).unsafe_load[width=_LANES, alignment=_BLOCK]()
        dst.unsafe_store[alignment=_BLOCK](i * _LANES, block)


@inline(.always)
def _row_base(
    i: _Offsets, input_run: Bool, shift: Int32, row_bytes: Int, row_step: Int32
) -> _Offsets:
    """Returns the VTCM byte offset of each staged element `(i, 0)`.

    A run lands as one block-aligned copy; otherwise row `i` lands in its own
    `_ROW_PITCH` slot, at the alignment it has in DDR.
    """
    if input_run:
        return shift + i * Int32(row_bytes)
    return i * Int32(_ROW_PITCH) + ((shift + i * row_step) & Int32(_BLOCK - 1))


@__llvm_metadata(`llvm.hexagon_hvx`)
def transpose_tiles(
    output: MutPointer[Float16, _],
    input: ImmPointer[Float16, _],
    batch: Int,
    rows: Int,
    cols: Int,
    num_cores: Int,
):
    """Writes `output[b, c, r] = input[b, r, c]` for this thread's tiles.

    Args:
        output: The `[batch, cols, rows]` result, row-major.
        input: The `[batch, rows, cols]` operand, row-major.
        batch: The leading dimension.
        rows: The input's middle dimension.
        cols: The input's last dimension.
        num_cores: The cores to spread the tiles over.
    """
    comptime num_threads = num_hvx_threads()
    var thread_id = npu_thread_idx()
    if thread_id >= num_threads:
        return
    var cores = min(num_cores, npu_num_cores())

    var vtcm = VTCMAllocator()
    var slot = vtcm.alloc[UInt8](num_threads * _THREAD_VTCM).unsafe_offset(
        thread_id * _THREAD_VTCM
    )
    var stage = slot.unsafe_bitcast[Float16]()
    var scratch = slot.unsafe_offset(_STAGE_BYTES).unsafe_bitcast[Float16]()

    var tile_rows = min(_TILE, rows)
    var tile_cols = min(_TILE, cols)
    # A tile spanning whole input rows is one contiguous run in the input; one
    # spanning whole input columns is one contiguous run in the output.
    var input_run = tile_cols == cols
    var output_run = tile_rows == rows
    var row_tiles = ceildiv(rows, _TILE)
    var col_tiles = ceildiv(cols, _TILE)
    var tiles_per_batch = row_tiles * col_tiles

    var lanes = iota[DType.int32, _LANES]()
    var pair_lanes = ((lanes & 31) << 1) | (lanes >> 5)
    var magic = Int32(ceildiv(1 << _DIV_SHIFT, rows))
    var row_bytes = cols * 2
    var row_step = Int32(row_bytes % _BLOCK)
    var input_addr = Int(input)
    var output_addr = Int(output)

    for tile in range(
        npu_core_idx() + cores * thread_id,
        batch * tiles_per_batch,
        cores * num_threads,
    ):
        var b = tile // tiles_per_batch
        var in_batch = tile % tiles_per_batch
        var r0 = min((in_batch // col_tiles) * _TILE, rows - tile_rows)
        var c0 = min((in_batch % col_tiles) * _TILE, cols - tile_cols)

        var src = input_addr + ((b * rows + r0) * cols + c0) * 2
        var shift = Int32(src % _BLOCK)
        var region: Int
        if input_run:
            region = Int(shift) + tile_rows * row_bytes
            _copy_blocks(stage, src, tile_rows * row_bytes)
        else:
            region = tile_rows * _ROW_PITCH
            for i in range(tile_rows):
                _copy_blocks(
                    stage.unsafe_offset(i * (_ROW_PITCH // 2)),
                    src + i * row_bytes,
                    tile_cols * 2,
                )

        if not output_run:
            # Here `tile_rows == _TILE`: each output row is one whole vector.
            var offsets = _row_base(
                pair_lanes, input_run, shift, row_bytes, row_step
            )
            for j0 in range(0, tile_cols, _GATHERS):
                var count = min(_GATHERS, tile_cols - j0)
                for g in range(count):
                    _gather(
                        scratch.unsafe_offset(g * _LANES),
                        stage,
                        region,
                        offsets + Int32(2 * (j0 + g)),
                    )
                for g in range(count):
                    var row = scratch.unsafe_load[
                        width=_LANES, alignment=_BLOCK
                    ](g * _LANES)
                    var dst = (
                        output_addr + ((b * cols + c0 + j0 + g) * rows + r0) * 2
                    )
                    MutPointer[Float16, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=dst
                    ).unsafe_store[alignment=2](row)
        else:
            # The tile's output is `tile_cols * rows` contiguous elements;
            # write it as aligned blocks, masking the lanes outside it.
            var count_out = tile_cols * rows
            var dst = output_addr + (b * cols + c0) * rows * 2
            var lead = (dst % _BLOCK) // 2
            var first = dst - dst % _BLOCK
            var num_blocks = ceildiv(lead + count_out, _LANES)
            for q0 in range(0, num_blocks, _GATHERS):
                var count = min(_GATHERS, num_blocks - q0)
                for g in range(count):
                    var k = pair_lanes + Int32((q0 + g) * _LANES - lead)
                    k = (k.ge(Int32(0)) & k.lt(Int32(count_out))).select(k, 0)
                    var j = (k * magic) >> Int32(_DIV_SHIFT)
                    var i = k - j * Int32(rows)
                    _gather(
                        scratch.unsafe_offset(g * _LANES),
                        stage,
                        region,
                        _row_base(i, input_run, shift, row_bytes, row_step)
                        + 2 * j,
                    )
                for g in range(count):
                    var block = scratch.unsafe_load[
                        width=_LANES, alignment=_BLOCK
                    ](g * _LANES)
                    var k = lanes + Int32((q0 + g) * _LANES - lead)
                    masked_store[size=_LANES, alignment=_BLOCK](
                        value=block,
                        addr=MutPointer[Float16, MutUnsafeUntrackedOrigin](
                            unsafe_from_address=first + (q0 + g) * _BLOCK
                        ),
                        mask=k.ge(Int32(0)) & k.lt(Int32(count_out)),
                    )


def transpose_kernel(
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    input: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    batch: Int,
    rows: Int,
    cols: Int,
    num_cores: Int,
):
    """Launches `transpose_tiles`; the entry must not carry the HVX mark."""
    transpose_tiles(output, input, batch, rows, cols, num_cores)


def _is_row_major(tile: ImmTileTensor[...]) -> Bool:
    var stride = 1
    comptime for i in reversed(range(tile.rank)):
        var dim = Int(tile.dim(i))
        if dim > 1 and Int(tile.dynamic_stride(i)) != stride:
            return False
        stride *= dim
    return True


@extensibility.register("dragonfly.transpose", DRAGONFLY)
struct Transpose:
    """Swaps the last two dimensions of a rank-3 fp16 tensor.

    Operands:
      output: (batch, cols, rows) fp16.
      input:  (batch, rows, cols) fp16.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(input).dtype == DType.float16
        comptime assert type_of(output).rank == 3
        comptime assert type_of(input).rank == 3

        var out_tile = output.to_tile_tensor[DType.float16]()
        var in_tile = input.to_tile_tensor[DType.float16]()
        var batch = Int(in_tile.dim(0))
        var rows = Int(in_tile.dim(1))
        var cols = Int(in_tile.dim(2))
        if (
            Int(out_tile.dim(0)) != batch
            or Int(out_tile.dim(1)) != cols
            or Int(out_tile.dim(2)) != rows
        ):
            raise Error(
                "dragonfly.transpose: output must be [batch, cols, rows] of an"
                " input [batch, rows, cols]"
            )
        if not (_is_row_major(out_tile) and _is_row_major(in_tile)):
            raise Error(
                "dragonfly.transpose: only row-major tensors are supported"
            )
        if batch * rows * cols == 0:
            return

        ctx.enqueue_function(
            ctx.compile_function[transpose_kernel](),
            out_tile.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            in_tile.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            batch,
            rows,
            cols,
            DRAGONFLY_NUM_CORES,
            grid_dim=Dim(DRAGONFLY_NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
