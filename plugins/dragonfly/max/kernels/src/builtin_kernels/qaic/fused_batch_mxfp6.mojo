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
"""Crouton stages for fused MXFP6 projections over a batch of rows.

Every intermediate matrix is a batch grid of `batch_crouton_tiles(rows)`
tiles (`tile/batch_crouton.mojo`), and a stage walks only those tiles; the
rows of the last tile past `rows` are padding. Feature dimensions are
multiples of 64. A stage's caller fences DDR writes with a global barrier
before another stage reuses its VTCM allocation. The Crouton tensor view is
`[tile * column_tiles + column_tile, row_pair, 64 interleaved elements]`.
"""

from std.math import ceildiv, iota
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from layout import TileTensor, row_major
from qaic_max.sync import sync_threads
from qaic_max.dma import DMAPointer
from qaic_max.qshim import (
    QShimUdmaDescCommonAttrs,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    to_aic_jit_ptr,
)
from .elemwise import gate_up_act_type, gelu_tanh_gate_up
from .matmul.matmul_hmx import get_matmul_params_generic
from .matmul.matmul_smem_alloc import MatmulGenericVtcm, generic_batch_size
from .matmul.matmul_universal_impl import run_matmul_generic_batch
from .qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR_NUM_COMPUTE_THREADS,
    qshmem_allreduce_1stage_body,
    qshmem_allreduce_1stage_kernel,
)
from .tile.batch_crouton import BATCH_CROUTON_ROWS, batch_crouton_tiles
from .tile.crouton_packing import crouton_pack, crouton_unpack
from .utils import global_barrier

comptime NUM_HVX_THREADS: Int = num_hvx_threads()
comptime _ROW_PAIRS: Int = BATCH_CROUTON_ROWS // 2
"""The row pairs of one tile."""


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def batch_crouton_pack[
    num_cores: Int
](
    packed: MutPointer[Float16, _],
    rm: ImmPointer[Float16, _],
    rows: Int,
    cols: Int,
    core_start: Int = 0,
    core_count: Int = num_cores,
):
    """Packs live row-major rows and zeroes the last tile's padding rows.

    Whole 64-column loads avoid masked-load overreads at the tensor boundary.
    Each worker owns both rows of a pair, including an odd batch's last row.
    """
    var tiles = batch_crouton_tiles(rows)
    var rm_tensor = TileTensor(rm, row_major((rows, cols)))
    var packed_vectors = TileTensor(
        packed, row_major((tiles * (cols // 32), _ROW_PAIRS, 64))
    )
    var tid = npu_thread_idx()
    if tid >= NUM_HVX_THREADS:
        return
    var core = npu_core_idx()
    if core < core_start or core >= core_start + core_count:
        return
    var worker = (core - core_start) * NUM_HVX_THREADS + tid
    var blocks = cols // 64
    for item in range(
        worker, tiles * _ROW_PAIRS * blocks, core_count * NUM_HVX_THREADS
    ):
        var pair, block = divmod(item, blocks)
        var tile, row_pair = divmod(pair, _ROW_PAIRS)
        var row = pair * 2
        var col = block * 64
        var even = SIMD[.float16, 64](0)
        var odd = SIMD[.float16, 64](0)
        if row < rows:
            even = rm_tensor.load[width=64]((row, col))
        if row + 1 < rows:
            odd = rm_tensor.load[width=64]((row + 1, col))
        var lo, hi = crouton_pack(odd, even)
        var tile_block = tile * (cols // 32) + block * 2
        packed_vectors.store[width=64]((tile_block, row_pair, 0), lo)
        packed_vectors.store[width=64]((tile_block + 1, row_pair, 0), hi)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def batch_crouton_unpack[
    num_cores: Int
](
    packed: ImmPointer[Float16, _],
    rm: MutPointer[Float16, _],
    rows: Int,
    cols: Int,
    core_start: Int = 0,
    core_count: Int = num_cores,
):
    """Unpacks live Crouton rows into row-major storage."""
    var rm_tensor = TileTensor(rm, row_major((rows, cols)))
    var packed_vectors = TileTensor(
        packed,
        row_major((batch_crouton_tiles(rows) * (cols // 32), _ROW_PAIRS, 64)),
    )
    var tid = npu_thread_idx()
    if tid >= NUM_HVX_THREADS:
        return
    var core = npu_core_idx()
    if core < core_start or core >= core_start + core_count:
        return
    var worker = (core - core_start) * NUM_HVX_THREADS + tid
    var blocks = cols // 64
    for item in range(
        worker, ceildiv(rows, 2) * blocks, core_count * NUM_HVX_THREADS
    ):
        var pair, block = divmod(item, blocks)
        var tile, row_pair = divmod(pair, _ROW_PAIRS)
        var row = pair * 2
        var col = block * 64
        var tile_block = tile * (cols // 32) + block * 2
        var even, odd = crouton_unpack(
            packed_vectors.load[width=64]((tile_block + 1, row_pair, 0)),
            packed_vectors.load[width=64]((tile_block, row_pair, 0)),
        )
        rm_tensor.store[width=64]((row, col), even)
        if row + 1 < rows:
            rm_tensor.store[width=64]((row + 1, col), odd)


@inline(.never)
def batch_crouton_matmul[
    num_cores: Int,
](
    output: MutPointer[Float16, _],
    input: ImmPointer[Float16, _],
    weights: DMAPointer[UInt8, _],
    rows: Int,
    k: Int,
    n: Int,
    core_start: Int = 0,
    core_count: Int = num_cores,
):
    """Runs HMX with Crouton activations on both sides of an MXFP6 GEMM.

    Each HMX m-tile takes consecutive 32-row tiles of the batch grid as its
    32-row chunks, so each weight tile is decompressed once per m-tile; the
    Gemma 4 shapes fit every row of a batch in one m-tile."""
    var m = batch_crouton_tiles(rows) * BATCH_CROUTON_ROWS
    var params = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        m, n, k
    )
    var mc = params.MC
    var kc = params.KC
    var nc = params.NC
    var num_n = ceildiv(n, nc)
    var core = npu_core_idx()
    if core < core_start or core >= core_start + core_count:
        return
    var local_core = core - core_start
    var per_core = ceildiv(num_n, core_count)
    var first = local_core * per_core
    var end = min(first + per_core, num_n)
    if first >= end:
        return
    var cap = min(generic_batch_size(mc, kc, nc), per_core)
    var vtcm = MatmulGenericVtcm(mc, kc, nc, cap)
    var tid = UInt32(npu_thread_idx())
    var is_hmx = tid == UInt32(hmx_thread_id())
    # SAFETY: The HMX A operand consumes the caller's contiguous `tiles`-tile
    # FP16 batch grid, `k` columns wide, as bytes.
    var input_bytes = input.unsafe_bitcast[UInt8]()
    for m_idx in range(ceildiv(m, mc)):
        var first_tile = m_idx * (mc // BATCH_CROUTON_ROWS)
        var tiles = min(mc, m - m_idx * mc) // BATCH_CROUTON_ROWS
        for start in range(first, end, cap):
            var count = min(cap, end - start)
            run_matmul_generic_batch[
                .float16,
                b_transposed=True,
                b_mxfp6=True,
                b_mxfp6_fixed_grid=True,
                a_crouton=True,
            ](
                vtcm,
                input_bytes,
                weights,
                m_idx,
                start,
                count,
                mc,
                kc,
                nc,
                k // kc,
                m,
                k,
                n,
                m,
                n,
                tid,
                is_hmx,
                weights,
                num_n,
            )
            if is_hmx:
                var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
                var status: UInt32 = 0
                for slot in range(count):
                    var col = (start + slot) * nc
                    var width = min(nc, n - col)
                    var tile_bytes = BATCH_CROUTON_ROWS * width * 2
                    # HMX leaves the slot as one `width`-column run per
                    # 32-row chunk, and chunk `t` lands in tile
                    # `first_tile + t` of the output grid.
                    for t in range(tiles):
                        # SAFETY: `col` is a valid output tile start and
                        # `width` is clamped to the remaining columns, so this
                        # DMA writes only within one tile of the `n`-column
                        # grid.
                        var output_bytes = output.unsafe_offset(
                            (first_tile + t) * BATCH_CROUTON_ROWS * n
                            + col * BATCH_CROUTON_ROWS
                        ).unsafe_bitcast[UInt8]()
                        var handle = qshim_linear_udma_submit(
                            tid,
                            to_aic_jit_ptr(
                                vtcm.cc_out(slot).unsafe_offset(t * tile_bytes)
                            ),
                            UInt32(tile_bytes),
                            to_aic_jit_ptr(output_bytes),
                            Pointer(to=attrs),
                            True,
                            Pointer(to=status),
                        )
                        _ = qshim_udma_wait(handle)
            sync_threads(tid)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def batch_crouton_gelu[
    num_cores: Int, scale: Float64
](
    product: MutPointer[Float16, _],
    gate_up: ImmPointer[Float16, _],
    rows: Int,
    ffl: Int,
):
    """Applies GELU(gate) times scaled up without changing the layout."""
    var tiles = batch_crouton_tiles(rows)
    var product_vectors = TileTensor(
        product, row_major((tiles * (ffl // 32), _ROW_PAIRS, 64))
    )
    var gate_up_vectors = TileTensor(
        gate_up, row_major((tiles * (2 * ffl // 32), _ROW_PAIRS, 64))
    )
    var tid = npu_thread_idx()
    if tid >= NUM_HVX_THREADS:
        return
    var worker = npu_core_idx() * NUM_HVX_THREADS + tid
    for i in range(
        worker,
        tiles * _ROW_PAIRS * (ffl // 32),
        num_cores * NUM_HVX_THREADS,
    ):
        var tile, rest = divmod(i, _ROW_PAIRS * (ffl // 32))
        var col_tile, row_pair = divmod(rest, _ROW_PAIRS)
        var gate = tile * (2 * ffl // 32) + col_tile
        product_vectors.store[width=64](
            (tile * (ffl // 32) + col_tile, row_pair, 0),
            gelu_tanh_gate_up(
                gate_up_vectors.load[width=64]((gate, row_pair, 0)),
                gate_up_vectors.load[width=64]((gate + ffl // 32, row_pair, 0)),
                SIMD[.float16, 64](Float16(scale)),
            ),
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def batch_crouton_activate[
    num_cores: Int,
    gelu_scale: Float64,
    act: gate_up_act_type = gelu_tanh_gate_up,
](
    product: MutPointer[Float16, _],
    gate_up: ImmPointer[Float16, _],
    rows: Int,
    ffl: Int,
    valid_ffl: Int,
    core_start: Int = 0,
    core_count: Int = num_cores,
):
    """Applies a gated activation and zeros the padded feature tail."""
    var tiles = batch_crouton_tiles(rows)
    var product_vectors = TileTensor(
        product, row_major((tiles * (ffl // 32), _ROW_PAIRS, 64))
    )
    var gate_up_vectors = TileTensor(
        gate_up, row_major((tiles * (2 * ffl // 32), _ROW_PAIRS, 64))
    )
    var tid = npu_thread_idx()
    if tid >= NUM_HVX_THREADS:
        return
    var core = npu_core_idx()
    if core < core_start or core >= core_start + core_count:
        return
    var worker = (core - core_start) * NUM_HVX_THREADS + tid
    var scale = SIMD[.float16, 64](Float16(gelu_scale))
    var lane_feature = iota[.int32, 64]() // 2
    for i in range(
        worker,
        tiles * _ROW_PAIRS * (ffl // 32),
        core_count * NUM_HVX_THREADS,
    ):
        var tile, rest = divmod(i, _ROW_PAIRS * (ffl // 32))
        var col_tile, row_pair = divmod(rest, _ROW_PAIRS)
        var gate = tile * (2 * ffl // 32) + col_tile
        var value = act[64](
            gate_up_vectors.load[width=64]((gate, row_pair, 0)),
            gate_up_vectors.load[width=64]((gate + ffl // 32, row_pair, 0)),
            scale,
        )
        var valid_cols = (valid_ffl - col_tile * 32).clamp(0, 32)
        var live = lane_feature.lt(SIMD[.int32, 64](Int32(valid_cols)))
        product_vectors.store[width=64](
            (tile * (ffl // 32) + col_tile, row_pair, 0),
            live.select(value, SIMD[.float16, 64](0)),
        )


@inline(.never)
def batch_rm_allreduce[
    num_cores: Int,
](
    values: MutPointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
    cols: Int,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Uses the standard 1-stage kernel or chunks a row-major payload."""
    global_barrier[num_cores]()
    if npu_core_idx() == 0 and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS:
        var elements = rows * cols
        if elements <= QSHMEM_ALLREDUCE_MAX_ELEMS:
            qshmem_allreduce_1stage_kernel[.float16](
                values, values, data, tcm, signals
            )
        else:
            for off in range(0, elements, QSHMEM_ALLREDUCE_MAX_ELEMS):
                var count = min(QSHMEM_ALLREDUCE_MAX_ELEMS, elements - off)
                # SAFETY: The caller provides `rows * cols` elements, and
                # this loop keeps each chunk within that payload.
                var ptr = values.unsafe_offset(off)
                qshmem_allreduce_1stage_body[.float16](
                    ptr,
                    ptr,
                    data,
                    tcm,
                    signals,
                    UInt32(count * 2),
                )
    global_barrier[num_cores]()


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def batch_crouton_clear[
    num_cores: Int
](dst: MutPointer[Float16, _], rows: Int, cols: Int):
    """Zeros a grid before masked head stores leave its inactive rows alone."""
    var column_tiles = batch_crouton_tiles(rows) * (cols // 32)
    var dst_vectors = TileTensor(dst, row_major((column_tiles, _ROW_PAIRS, 64)))
    var tid = npu_thread_idx()
    if tid >= NUM_HVX_THREADS:
        return
    for i in range(
        npu_core_idx() * NUM_HVX_THREADS + tid,
        _ROW_PAIRS * column_tiles,
        num_cores * NUM_HVX_THREADS,
    ):
        var col_tile, row_pair = divmod(i, _ROW_PAIRS)
        dst_vectors.store[width=64](
            (col_tile, row_pair, 0), SIMD[.float16, 64](0)
        )
